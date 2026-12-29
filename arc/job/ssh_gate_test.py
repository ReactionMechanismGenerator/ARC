#!/usr/bin/env python3
# encoding: utf-8

"""
Unit tests for arc.job.ssh_gate, and for the gate as SSHClient.connect runs it.
"""

import datetime
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import paramiko

import arc.job.queue_status as queue_status
import arc.job.ssh as ssh
import arc.job.ssh_gate as ssh_gate
from arc.exceptions import ServerError
from arc.job.ssh_pool import SSHConnectionPool
from arc.job.ssh_test import StandInClock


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


class TestGateInConnect(GateTestCase):
    """The gate as SSHClient.connect runs it, with paramiko and the clock of arc.job.ssh patched."""

    SERVER = {'address': 'host.example.edu', 'un': 'user', 'cluster_soft': 'PBS'}

    def setUp(self):
        """
        Stand in for paramiko and for the clock of arc.job.ssh alone, with neither connect setting set.

        The real ``time`` module stays as it is, since ``subprocess`` may sleep while it waits for a gate.
        """
        super().setUp()
        self.paramiko_client = MagicMock()
        self.clock = StandInClock()
        self.sleep = MagicMock(side_effect=self.clock.sleep)
        self.clock.sleep = self.sleep
        for patcher in (patch.object(ssh.paramiko, 'SSHClient', return_value=self.paramiko_client),
                        patch.object(ssh, 'time', self.clock),
                        patch.dict('arc.job.queue_status._resolved_query_timeout', clear=True),
                        patch.dict('arc.job.queue_status.settings')):
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in ('ssh_connect_limit_hrs', 'ssh_connect_max_wait_min'):
            queue_status.settings.pop(name, None)

    def configure(self, **settings):
        """
        Set the server's settings for the rest of the test.

        Args:
            settings: Entries added to the base server settings.
        """
        patcher = patch.object(ssh, 'servers', {'srv': dict(self.SERVER, **settings)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def gated(self, codes='0', output=None, report_codes='0'):
        """
        Configure a fake gate and fake success and failure reports.

        Args:
            codes (str): The gate's exit codes, one per call.
            output (str, optional): A line the gate prints.
            report_codes (str): The reports' exit codes.
        """
        self.configure(connect_gate=self.command('gate', codes, output),
                       connect_gate_success=self.command('success', report_codes),
                       connect_gate_failure=self.command('failure', report_codes))

    def connects(self):
        """
        Count the paramiko connects made.

        Returns: int
            The number of ``paramiko.SSHClient.connect`` calls.
        """
        return self.paramiko_client.connect.call_count

    def test_no_gate_runs_no_subprocess(self):
        self.configure()
        with patch.object(ssh_gate.subprocess, 'run') as run:
            ssh.SSHClient('srv', connection_attempts=3).connect()
        run.assert_not_called()
        self.assertEqual(self.connects(), 1)

    def test_no_gate_keeps_the_inner_immediate_retry(self):
        self.configure()
        self.paramiko_client.connect.side_effect = [paramiko.SSHException('banner'), None]
        with patch.object(ssh_gate.subprocess, 'run') as run:
            ssh.SSHClient('srv', connection_attempts=1).connect()
        run.assert_not_called()
        self.assertEqual(self.connects(), 2)

    def test_gate_exit_0_is_called_once_per_connect(self):
        self.gated('0')
        ssh.SSHClient('srv', connection_attempts=3).connect()
        self.assertEqual(self.calls('gate'), 1)
        self.assertEqual(self.connects(), 1)
        self.assertEqual(self.calls('success'), 1)
        self.assertEqual(self.calls('failure'), 0)
        self.sleep.assert_not_called()

    def test_gate_exit_75_then_0_waits_the_retry_interval(self):
        self.gated('75,0')
        ssh.SSHClient('srv', connection_attempts=3).connect()
        self.assertEqual(self.calls('gate'), 2)
        self.assertEqual(self.connects(), 1)
        self.sleep.assert_called_once_with(60)
        self.assertEqual(self.calls('failure'), 0)

    def test_gate_exit_75_waits_a_longer_printed_refill_time(self):
        self.gated('75,0', output='retry_after=300')
        ssh.SSHClient('srv', connection_attempts=3).connect()
        self.sleep.assert_called_once_with(300)
        self.assertEqual(self.connects(), 1)

    def test_gate_exit_75_waits_the_interval_over_a_shorter_refill_time(self):
        self.gated('75,0', output='retry_after=5')
        ssh.SSHClient('srv', connection_attempts=3).connect()
        self.sleep.assert_called_once_with(60)

    def test_gate_exit_75_counts_as_a_failed_attempt(self):
        self.gated('75')
        with self.assertRaises(ServerError):
            ssh.SSHClient('srv', connection_attempts=3).connect()
        self.assertEqual(self.calls('gate'), 3)
        self.assertEqual(self.connects(), 0)
        self.assertEqual(self.sleep.call_count, 2)

    def test_every_retry_takes_a_token_and_reports_its_failure(self):
        self.gated('0')
        self.paramiko_client.connect.side_effect = paramiko.SSHException('banner')
        with self.assertRaises(ServerError):
            ssh.SSHClient('srv', connection_attempts=3).connect()
        self.assertEqual(self.calls('gate'), 3)
        self.assertEqual(self.connects(), 3)
        self.assertEqual(self.calls('failure'), 3)
        self.assertEqual(self.calls('success'), 0)

    def test_gated_transport_failure_makes_one_connect_per_attempt(self):
        self.gated('0')
        self.paramiko_client.connect.side_effect = [paramiko.SSHException('banner'), None]
        ssh.SSHClient('srv', connection_attempts=3).connect()
        self.assertEqual(self.connects(), 2)
        self.assertEqual(self.calls('gate'), 2)
        self.assertEqual(self.calls('failure'), 1)
        self.assertEqual(self.calls('success'), 1)
        self.sleep.assert_called_once_with(60)

    def test_gate_exit_2_refuses_without_connecting(self):
        self.gated('2')
        with self.assertRaises(ssh_gate.ConnectGateError):
            ssh.SSHClient('srv', connection_attempts=3).connect()
        self.assertEqual(self.calls('gate'), 1)
        self.assertEqual(self.connects(), 0)
        self.sleep.assert_not_called()

    def test_missing_gate_refuses_without_connecting(self):
        self.configure(connect_gate=[os.path.join(self.tmp, 'no-such-gate')])
        with self.assertRaises(ssh_gate.ConnectGateError):
            ssh.SSHClient('srv', connection_attempts=3).connect()
        self.assertEqual(self.connects(), 0)
        self.sleep.assert_not_called()

    def test_malformed_gate_refuses_without_connecting(self):
        self.configure(connect_gate='gate acquire')
        with patch.object(ssh_gate.subprocess, 'run') as run:
            with self.assertRaises(ssh_gate.ConnectGateError):
                ssh.SSHClient('srv', connection_attempts=3).connect()
        run.assert_not_called()
        self.assertEqual(self.connects(), 0)

    def test_failing_reports_do_not_stop_a_connect(self):
        self.gated('0', report_codes='1')
        with self.assertLogs(ssh_gate.logger, level='WARNING'):
            ssh.SSHClient('srv', connection_attempts=1).connect()
        self.assertEqual(self.connects(), 1)
        self.assertEqual(self.calls('success'), 1)

    def test_permanent_error_is_not_retried_or_reported(self):
        self.gated('0')
        self.paramiko_client.connect.side_effect = paramiko.AuthenticationException('denied')
        with self.assertRaises(ServerError):
            ssh.SSHClient('srv', connection_attempts=3).connect()
        self.assertEqual(self.calls('gate'), 1)
        self.assertEqual(self.connects(), 1)
        self.assertEqual(self.calls('failure'), 0)
        self.sleep.assert_not_called()

    def test_pooled_reuse_takes_no_token(self):
        self.gated('0')

        def factory(server):
            client = ssh.SSHClient(server, connection_attempts=1)
            client.connect()
            return client

        pool = SSHConnectionPool(factory=factory)
        for _ in range(3):
            with pool.borrow('srv'):
                pass
        self.assertEqual(pool.opens, 1)
        self.assertEqual(self.calls('gate'), 1)
        self.assertEqual(self.connects(), 1)

    def give_up(self, **settings):
        """
        Connect until ARC gives up on the server.

        Args:
            settings: The connect settings to use, by their names in ARC's settings.

        Returns: list[float]
            The seconds of each wait.
        """
        with patch.dict('arc.job.queue_status.settings', settings), self.assertRaises(ServerError):
            ssh.SSHClient('srv').connect()
        return self.clock.slept

    def test_a_gate_that_always_defers_is_asked_after_a_growing_wait_until_the_limit(self):
        self.gated('75')
        waits = self.give_up(ssh_connect_limit_hrs=1)
        self.assertEqual(self.calls('gate'), 8)
        self.assertEqual(self.connects(), 0)
        self.assertEqual(self.calls('failure'), 0)
        self.assertEqual(waits, [60, 120, 240, 480, 900, 900, 900])

    def test_a_refusing_server_takes_one_gate_call_for_each_connect_until_the_limit(self):
        self.gated('0')
        self.paramiko_client.connect.side_effect = paramiko.SSHException('refused')
        waits = self.give_up(ssh_connect_limit_hrs=1, ssh_connect_max_wait_min=30)
        self.assertEqual(self.calls('gate'), 7)
        self.assertEqual(self.connects(), 7)
        self.assertEqual(self.calls('failure'), 7)
        self.assertEqual(waits, [60, 120, 240, 480, 1800, 900])

    def test_a_refill_time_beyond_the_limit_is_cut_to_what_is_left(self):
        self.gated('75', output='retry_after=3600')
        waits = self.give_up(ssh_connect_limit_hrs=0.5)
        self.assertEqual(self.calls('gate'), 2)
        self.assertEqual(waits, [1800])

    def test_the_words_of_a_deferring_gate_are_in_the_record_of_the_round(self):
        words = 'the budget file is missing'
        self.gated('75,0', output=words)
        with self.assertLogs('arc', level=logging.INFO) as logged:
            ssh.SSHClient('srv', connection_attempts=3).connect()
        messages = [record.getMessage() for record in logged.records if record.levelno == logging.INFO]
        self.assertEqual(len([message for message in messages if words in message and 'srv' in message]), 1)
        self.assertEqual(self.connects(), 1)

    def test_the_gate_is_the_last_step_before_the_connect(self):
        self.gated('0')
        steps = MagicMock()
        steps.attach_mock(self.paramiko_client, 'client')
        with patch.object(ssh, 'acquire', steps.gate):
            ssh.SSHClient('srv').connect()
        self.assertEqual([step[0] for step in steps.mock_calls][:4],
                         ['client.load_system_host_keys', 'client.set_missing_host_key_policy',
                          'gate', 'client.connect'])


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
