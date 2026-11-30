#!/usr/bin/env python3
# encoding: utf-8

"""
Unit tests for arc.job.ssh_gate, and for the gate as SSHClient.connect runs it.
"""

import datetime
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import paramiko

import arc.job.ssh as ssh
import arc.job.ssh_gate as ssh_gate
from arc.exceptions import ServerError
from arc.job.ssh_pool import SSHConnectionPool


FAKE_GATE = """
import pathlib
import sys

log = pathlib.Path(sys.argv[1])
codes = sys.argv[2].split(',')
calls = len(log.read_text().splitlines()) if log.exists() else 0
with log.open('a') as f:
    f.write('call\\n')
if len(sys.argv) > 3:
    print(sys.argv[3])
sys.exit(int(codes[min(calls, len(codes) - 1)]))
"""


class GateTestCase(unittest.TestCase):
    """Fake gate commands: a script that logs one line per call and exits with a scripted code."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.script = os.path.join(self.tmp, 'gate.py')
        with open(self.script, 'w') as f:
            f.write(FAKE_GATE)

    def command(self, name, codes, output=None):
        """
        Build a fake gate argv.

        Args:
            name (str): The name of the file that logs the calls.
            codes (str): Comma-separated exit codes, one per call; the last one repeats.
            output (str, optional): A line the gate prints on stdout.

        Returns: list[str]
            The argv.
        """
        argv = [sys.executable, self.script, os.path.join(self.tmp, name), codes]
        return argv + [output] if output is not None else argv

    def calls(self, name):
        """
        Count the calls a fake gate logged.

        Args:
            name (str): The name of the file that logs the calls.

        Returns: int
            The number of calls.
        """
        path = os.path.join(self.tmp, name)
        if not os.path.isfile(path):
            return 0
        with open(path) as f:
            return len(f.read().splitlines())


class TestGateModule(GateTestCase):
    """The gate module on its own."""

    def test_deferred_exit_code_is_75(self):
        self.assertEqual(ssh_gate.GATE_DEFERRED_EXIT_CODE, 75)

    def test_acquire_exit_0_returns(self):
        ssh_gate.acquire('srv', self.command('gate', '0'))
        self.assertEqual(self.calls('gate'), 1)

    def test_acquire_exit_75_defers(self):
        with self.assertRaises(ssh_gate.ConnectGateDeferred) as cm:
            ssh_gate.acquire('srv', self.command('gate', '75'))
        self.assertIsNone(cm.exception.retry_after)

    def test_acquire_exit_75_carries_a_printed_refill_time(self):
        with self.assertRaises(ssh_gate.ConnectGateDeferred) as cm:
            ssh_gate.acquire('srv', self.command('gate', '75', 'retry_after=300'))
        self.assertEqual(cm.exception.retry_after, 300)

    def test_acquire_other_exit_fails_closed(self):
        with self.assertRaises(ssh_gate.ConnectGateError) as cm:
            ssh_gate.acquire('srv', self.command('gate', '2'))
        self.assertIsInstance(cm.exception, ServerError)
        self.assertIn('gate.py', str(cm.exception))
        self.assertIn('2', str(cm.exception))

    def test_acquire_missing_command_fails_closed(self):
        missing = os.path.join(self.tmp, 'no-such-gate')
        with self.assertRaises(ssh_gate.ConnectGateError) as cm:
            ssh_gate.acquire('srv', [missing, 'acquire'])
        self.assertIn(missing, str(cm.exception))

    def test_acquire_timeout_fails_closed(self):
        with patch.object(ssh_gate.subprocess, 'run',
                          side_effect=subprocess.TimeoutExpired(['gate'], ssh_gate.GATE_TIMEOUT_SECONDS)):
            with self.assertRaises(ssh_gate.ConnectGateError):
                ssh_gate.acquire('srv', ['gate'])

    def test_acquire_runs_an_argv_without_a_shell(self):
        run = MagicMock(return_value=subprocess.CompletedProcess(['gate'], 0, '', ''))
        with patch.object(ssh_gate.subprocess, 'run', run):
            ssh_gate.acquire('srv', ['gate', 'acquire', '--host', 'h'])
        args, kwargs = run.call_args
        self.assertEqual(args[0], ['gate', 'acquire', '--host', 'h'])
        self.assertFalse(kwargs.get('shell', False))
        self.assertEqual(kwargs['timeout'], ssh_gate.GATE_TIMEOUT_SECONDS)

    def test_parse_refill_seconds(self):
        now = datetime.datetime(2026, 11, 30, 12, 0, 0).timestamp()
        self.assertEqual(ssh_gate.parse_refill_seconds('retry_after=300', now=now), 300)
        self.assertEqual(ssh_gate.parse_refill_seconds('x\nretry_after=12.5\n', now=now), 12.5)
        self.assertEqual(ssh_gate.parse_refill_seconds(
            'Zeus connection budget empty; one token refills at 2026-11-30 12:10:00', now=now), 600)
        self.assertEqual(ssh_gate.parse_refill_seconds('refills at 2026-11-30 11:00:00', now=now), 0)
        self.assertEqual(ssh_gate.parse_refill_seconds('retry_after=99999', now=now),
                         ssh_gate.MAX_REFILL_WAIT_SECONDS)
        self.assertIsNone(ssh_gate.parse_refill_seconds('', now=now))
        self.assertIsNone(ssh_gate.parse_refill_seconds('no tokens', now=now))

    def test_get_gate_commands_absent(self):
        self.assertEqual(ssh_gate.get_gate_commands({'address': 'a'}), (None, None, None))
        self.assertEqual(ssh_gate.get_gate_commands({'connect_gate': None}), (None, None, None))

    def test_get_gate_commands_present(self):
        cfg = {'connect_gate': ['g', 'acquire'], 'connect_gate_success': ['g', 'ok'],
               'connect_gate_failure': ['g', 'fail']}
        self.assertEqual(ssh_gate.get_gate_commands(cfg), (['g', 'acquire'], ['g', 'ok'], ['g', 'fail']))

    def test_get_gate_commands_malformed_gate_fails_closed(self):
        for bad in ('g acquire', [], ['g', 3], [''], 5):
            with self.subTest(bad=bad):
                with self.assertRaises(ssh_gate.ConnectGateError):
                    ssh_gate.get_gate_commands({'connect_gate': bad})

    def test_get_gate_commands_malformed_report_is_dropped(self):
        cfg = {'connect_gate': ['g'], 'connect_gate_success': 'g ok', 'connect_gate_failure': []}
        with self.assertLogs(ssh_gate.logger, level='ERROR'):
            self.assertEqual(ssh_gate.get_gate_commands(cfg), (['g'], None, None))

    def test_report_never_raises(self):
        with self.assertLogs(ssh_gate.logger, level='WARNING'):
            ssh_gate.report('srv', self.command('rep', '1'), 'success')
        with self.assertLogs(ssh_gate.logger, level='WARNING'):
            ssh_gate.report('srv', [os.path.join(self.tmp, 'missing')], 'failure')
        with patch.object(ssh_gate.subprocess, 'run',
                          side_effect=subprocess.TimeoutExpired(['r'], ssh_gate.GATE_TIMEOUT_SECONDS)):
            with self.assertLogs(ssh_gate.logger, level='WARNING'):
                ssh_gate.report('srv', ['r'], 'failure')
        self.assertEqual(self.calls('rep'), 1)

    def test_report_with_no_command_runs_nothing(self):
        with patch.object(ssh_gate.subprocess, 'run') as run:
            ssh_gate.report('srv', None, 'success')
        run.assert_not_called()


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
