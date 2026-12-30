#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.local module
"""

import datetime
import errno
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import arc.job.local as local
from arc.common import ARC_PATH
from arc.exceptions import QueueQueryError, ServerError


SOCKET_TIMEOUT = ['squeue: error: slurm_receive_msg: Socket timed out on send/recv operation',
                  'slurm_load_jobs error: Socket timed out on send/recv operation']
SLURM_LISTING = ['             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)',
                 '              4242     short      a42     user  R       0:01      1 node01']

REAL_SLEEP = time.sleep


STAND_IN_FOR_ARC = '''
import json, os, signal, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

watched, during, communicate = signal.SIGTERM, list(), subprocess.Popen.communicate


def own_handler(signum, frame):
    raise SystemExit(5)


def handler():
    current = signal.getsignal(watched)
    return getattr(current, 'name', None) or current.__name__


def watched_communicate(process, *args, **kwargs):
    during.append(handler())
    return communicate(process, *args, **kwargs)


def run(*arguments, timeout=30, capture=True):
    try:
        return run_with_timeout([sys.executable, *arguments], shell=False, executable=None, timeout=timeout,
                                capture=capture).returncode
    except TimeoutError:
        return 'TimeoutError'


{setup}
from arc.job.local import execute_command, run_with_timeout
subprocess.Popen.communicate = watched_communicate
before = handler()
result = {call}
print(json.dumps(dict(before=before, during=during, after=handler(), result=result)))
'''


def write_program_with_a_child(folder: str, ending: str | None = None) -> str:
    """
    Write a Python program that starts a second program and waits for it.
    The second program locks the file ``lock`` and writes its process number into it, then makes the file ``ready``,
    then sleeps for 60 seconds.

    Args:
        folder (str): The existing folder for the program and for the two files.
        ending (str, optional): A statement that the program runs once ``ready`` is there, in place of the wait
                                for the second program.

    Returns:
        str: The path to the program.
    """
    ready = os.path.join(folder, 'ready')
    child = '\n'.join(['import fcntl, os, time',
                       f'lock = open({os.path.join(folder, "lock")!r}, "w")',
                       'fcntl.flock(lock, fcntl.LOCK_EX)',
                       'print(os.getpid(), file=lock, flush=True)',
                       f'open({ready!r}, "w").close()',
                       'time.sleep(60)'])
    lines = ['import os, signal, subprocess, sys, time', f'child = subprocess.Popen([sys.executable, "-c", {child!r}])']
    if ending is None:
        lines.append('child.wait()')
    else:
        lines.extend([f'while not os.path.isfile({ready!r}):', '    time.sleep(0.1)', ending])
    path = os.path.join(folder, 'program_with_a_child.py')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return path


def child_has_ended(folder: str) -> bool:
    """
    Check whether the second program of ``write_program_with_a_child()`` ends within 10 seconds.
    The system frees the lock of a program that is gone.

    Args:
        folder (str): The folder that the program was written into.

    Returns:
        bool: Whether the lock is free.
    """
    deadline = time.monotonic() + 10
    with open(os.path.join(folder, 'lock')) as lock:
        while time.monotonic() < deadline:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                REAL_SLEEP(0.1)
    return False


class TestLocal(unittest.TestCase):
    """
    Contains unit tests for the local module
    """

    def test_execute_command(self):
        """Test executing a local command"""
        command1 = 'ls'
        out1 = local.execute_command(command1)
        self.assertIsInstance(out1, tuple)
        self.assertIsInstance(out1[0], list)
        self.assertIsInstance(out1[0][0], str)
        self.assertEqual(out1[1], [])
        if 'arc' in out1[0]:
            # Running from root
            self.assertIn('ARC.py', out1[0])
            self.assertIn('environment.yml', out1[0])
        else:
            # Running directly
            self.assertIn('adapter.py', out1[0])
            self.assertIn('ssh.py', out1[0])

    def test_determine_job_id(self):
        """Test determining a job ID from the stdout of a job submission command."""
        # Slurm
        stdout_1 = ['Submitted batch job 17670585']
        job_id = local._determine_job_id(stdout_1, cluster_soft='slurm')
        self.assertEqual(job_id, '17670585')

        # HTCondor
        stdout_2 = ['Submitting job(s).', '1 job(s) submitted to cluster 5263.']
        job_id = local._determine_job_id(stdout_2)
        self.assertEqual(job_id, '5263')

        # Wrong server name
        with self.assertRaises(ValueError):
            local._determine_job_id(stdout_2, cluster_soft='wrong')

    def test_get_last_modified_time(self):
        """Test the get_last_modified_time() function"""
        path = os.path.join(ARC_PATH, 'ARC.py')
        t = local.get_last_modified_time(path)
        self.assertIsInstance(t, datetime.datetime)
        t = local.get_last_modified_time('no file', path)
        self.assertIsInstance(t, datetime.datetime)

    def test_rename_output(self):
        """Test the rename_output() function"""
        path1 = os.path.join(ARC_PATH, 'scratch', 'input.log')
        path2 = os.path.join(ARC_PATH, 'scratch', 'output.out')
        if not os.path.exists(os.path.join(ARC_PATH, 'scratch')):
            os.makedirs(os.path.join(ARC_PATH, 'scratch'))
        with open(path1, 'w'):
            pass
        local.rename_output(local_file_path=path2, software='gaussian')
        self.assertFalse(os.path.isfile(path1))
        self.assertTrue(os.path.isfile(path2))
        shutil.rmtree(os.path.join(ARC_PATH, 'scratch'), ignore_errors=True)

    def test_parse_running_jobs_ids(self):
        """Test the parse_running_jobs_ids() function"""
        # Slurm:
        stdout = ['             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)',
                  '          10990729    normal     a207   alongd PD       0:00      1 (None)',
                  '          10990728   xeon-p8  xa1001d   alongd  R       0:05      1 d-19-14-2',
                  ]
        running_job_ids = local.parse_running_jobs_ids(stdout, cluster_soft='slurm')
        self.assertEqual(running_job_ids, ['10990729', '10990728'])

        # HTCondor:
        stdout = ['11224.0 R 8 6759 a2495 7',
                  '11225.0 R 8 6759 a2496 6',
                  '11226.0 R 8 6759 a2497 7',
                  '11227.0 R 8 6759 a2498 7',
                  '11228.0 R 8 6759 a2499 7',
                  '11229.0 P 8 6759 a2500 14',
                  '11230.0 P 8 6759 a2501 13',
                  '11231.0 P 8 6759 a2502 13',
                  ]
        running_job_ids = local.parse_running_jobs_ids(stdout, cluster_soft='htcondor')
        self.assertEqual(running_job_ids, ['11224', '11225', '11226', '11227', '11228', '11229', '11230', '11231'])

    def test_submit_job_pbs_compute_node_error(self):
        """Test submit_job() error handling for PBS compute node submissions."""
        stderr = ['qsub: Unauthorized Request: Please do NOT submit jobs on compute nodes!',
                  'Jobs should be submitted on login server, i.e. ZEUS.']
        with patch('arc.job.local.execute_command', side_effect=[([], stderr), ([], stderr)]):
            with patch('time.sleep', return_value=None):
                with self.assertRaises(ValueError) as cm:
                    local.submit_job(path='.', cluster_soft='pbs', submit_cmd='qsub', submit_filename='submit.sh')
        self.assertIn('compute node', str(cm.exception))

    def test_execute_command_return_code(self):
        """Test that execute_command() reports the exit status only when asked to"""
        self.assertEqual(len(local.execute_command('echo hello')), 2)
        stdout, stderr, exit_status = local.execute_command('echo hello', return_exit_status=True)
        self.assertEqual(stdout, ['hello'])
        self.assertEqual(exit_status, 0)
        stdout, stderr, exit_status = local.execute_command('exit 3', return_exit_status=True)
        self.assertEqual(exit_status, 3)
        stdout, stderr, exit_status = local.execute_command('a_command_that_does_not_exist', return_exit_status=True)
        self.assertEqual(exit_status, 127)
        self.assertEqual(stdout, [])
        self.assertTrue(len(stderr))

    def test_execute_command_retries_a_process_spawn_failure(self):
        """Test that a command whose process could not be spawned is retried instead of raising"""
        completed_process = subprocess.CompletedProcess(args=['echo hello'], returncode=0, stdout=b'hello\n', stderr=b'')
        side_effect = [OSError(errno.ENOMEM, 'Cannot allocate memory', '/bin/sh'),
                       OSError(errno.EAGAIN, 'Resource temporarily unavailable', '/bin/sh'),
                       completed_process]
        with patch('arc.job.local.subprocess.run', side_effect=side_effect) as run_mock:
            with patch('time.sleep', return_value=None) as sleep_mock:
                stdout, stderr = local.execute_command('echo hello')
        self.assertEqual(stdout, ['hello'])
        self.assertEqual(stderr, [])
        self.assertEqual(run_mock.call_count, 3)
        self.assertEqual(sleep_mock.call_count, 2)

    def test_execute_command_returns_the_exit_status_after_a_process_spawn_failure(self):
        """Test that a retried command still reports its exit status when asked to"""
        completed_process = subprocess.CompletedProcess(args=['echo hello'], returncode=3, stdout=b'hello\n', stderr=b'')
        side_effect = [OSError(errno.ENOMEM, 'Cannot allocate memory', '/bin/sh'), completed_process]
        with patch('arc.job.local.subprocess.run', side_effect=side_effect):
            with patch('time.sleep', return_value=None):
                result = local.execute_command('echo hello', return_exit_status=True)
        self.assertEqual(result, (['hello'], [], 3))

    def test_execute_command_gives_up_on_a_persistent_process_spawn_failure(self):
        """Test that a command whose process can never be spawned fails with an actionable error"""
        error = OSError(errno.ENOMEM, 'Cannot allocate memory', '/bin/sh')
        with patch('arc.job.local.subprocess.run', side_effect=error) as run_mock:
            with patch('time.sleep', return_value=None):
                with self.assertRaises(ServerError) as cm:
                    local.execute_command('echo hello')
        self.assertEqual(run_mock.call_count, 10)
        self.assertIn('too many processes', str(cm.exception))
        self.assertIn('ran out of memory', str(cm.exception))

    def test_execute_command_does_not_crash_a_no_fail_call_on_a_process_spawn_failure(self):
        """Test that a no_fail command whose process can never be spawned returns the expected arity"""
        error = OSError(errno.ENOMEM, 'Cannot allocate memory', '/bin/sh')
        with patch('arc.job.local.subprocess.run', side_effect=error):
            with patch('time.sleep', return_value=None):
                self.assertEqual(local.execute_command('echo hello', no_fail=True), (None, None))
                self.assertEqual(local.execute_command('echo hello', no_fail=True, return_exit_status=True),
                                 (None, None, None))

    def test_execute_command_with_a_timeout_raises_a_process_spawn_failure(self):
        """Test that a command with a timeout, e.g., a queue query, raises a spawn failure without retrying"""
        error = OSError(errno.ENOMEM, 'Cannot allocate memory', '/bin/sh')
        with patch('arc.job.local.run_with_timeout', side_effect=error) as run_mock:
            with patch('time.sleep', return_value=None) as sleep_mock:
                with self.assertRaises(OSError):
                    local.execute_command('echo hello', timeout=5)
        self.assertEqual(run_mock.call_count, 1)
        sleep_mock.assert_not_called()

    def test_execute_command_does_not_retry_a_non_transient_spawn_failure(self):
        """Test that an error which retrying cannot resolve is raised without retrying"""
        error = FileNotFoundError(errno.ENOENT, 'No such file or directory', '/bin/no_such_shell')
        with patch('arc.job.local.subprocess.run', side_effect=error) as run_mock:
            with patch('time.sleep', return_value=None):
                with self.assertRaises(FileNotFoundError):
                    local.execute_command('echo hello', executable='/bin/no_such_shell')
        self.assertEqual(run_mock.call_count, 1)

    def _submit_with_cap(self, cluster_soft, cap_stderr, success_stdout, n_refusals):
        """Submit through a scheduler that refuses ``n_refusals`` times, then accepts."""
        responses = [([], list(cap_stderr))] * n_refusals + [(success_stdout, [])]
        with patch('arc.job.local.execute_command', side_effect=responses) as mock_execute:
            with patch('time.sleep', return_value=None) as mock_sleep:
                result = local.submit_job(path='.', cluster_soft=cluster_soft, submit_cmd='sub',
                                          submit_filename='submit.sh')
        return result, mock_execute, mock_sleep

    def test_submit_job_pbs_cap_retries_until_accepted(self):
        """Test that a PBS per-user cap keeps retrying and then tracks the job that finally got submitted"""
        for cap_line in ('qsub: would exceed queue generic per-user limit of 40 jobs',
                         'qsub: Maximum number of jobs already in queue'):
            with self.subTest(cap_line=cap_line):
                result, mock_execute, mock_sleep = self._submit_with_cap(
                    'pbs', [cap_line], ['12345.zeus'], n_refusals=3)
                self.assertEqual(result, ('running', '12345'))
                self.assertEqual(mock_execute.call_count, 4)
                cap_sleeps = [call.args[0] for call in mock_sleep.call_args_list
                              if call.args[0] == local.SUBMISSION_CAP_WAIT_SECONDS]
                self.assertEqual(len(cap_sleeps), 3)

    def test_submit_job_slurm_cap_retries_until_accepted(self):
        """Test that a Slurm per-user cap keeps retrying and then tracks the job that finally got submitted"""
        result, mock_execute, mock_sleep = self._submit_with_cap(
            'slurm', ['sbatch: error: AssocMaxSubmitJobLimit'], ['Submitted batch job 777'], n_refusals=2)
        self.assertEqual(result, ('running', '777'))
        self.assertEqual(mock_execute.call_count, 3)
        cap_sleeps = [call.args[0] for call in mock_sleep.call_args_list
                      if call.args[0] == local.SUBMISSION_CAP_WAIT_SECONDS]
        self.assertEqual(len(cap_sleeps), 2)

    def test_submit_job_returns_the_cap_refusal_when_not_waiting(self):
        """Test that wait_on_cap=False hands a per-user cap refusal back at once, for every scheduler"""
        for cluster_soft, cap_line in (('pbs', "qsub: would exceed queue generic's per-user limit"),
                                       ('slurm', 'sbatch: error: AssocMaxSubmitJobLimit')):
            with self.subTest(cluster_soft=cluster_soft):
                with patch('arc.job.local.execute_command', return_value=([], [cap_line])) as mock_execute, \
                        patch('arc.job.local.time.sleep') as mock_sleep:
                    result = local.submit_job(path='.', cluster_soft=cluster_soft, submit_cmd='sub',
                                              submit_filename='submit.sh', wait_on_cap=False)
                self.assertEqual(result, (local.SUBMISSION_CAP_REACHED, None))
                self.assertEqual(mock_execute.call_count, 1)
                mock_sleep.assert_not_called()

    def test_submit_job_wait_on_cap_false_still_accepts_a_submission(self):
        """Test that wait_on_cap=False does not change an accepted submission"""
        with patch('arc.job.local.execute_command', return_value=(['999.zeus'], [])):
            result = local.submit_job(path='.', cluster_soft='pbs', submit_cmd='qsub',
                                      submit_filename='submit.sh', wait_on_cap=False)
        self.assertEqual(result, ('running', '999'))

    def test_submit_job_without_cap_does_not_wait(self):
        """Test that an accepted submission neither waits for the cap nor retries"""
        result, mock_execute, mock_sleep = self._submit_with_cap('pbs', [], ['999.zeus'], n_refusals=0)
        self.assertEqual(result, ('running', '999'))
        self.assertEqual(mock_execute.call_count, 1)
        mock_sleep.assert_not_called()

    def test_submit_job_pbs_illegal_attribute_error(self):
        """Test that an illegal PBS attribute is still reported as an error"""
        stderr = ['qsub: Illegal attribute or resource value']
        with patch('arc.job.local.execute_command', return_value=(['x'], stderr)):
            with self.assertRaises(ValueError) as cm:
                local.submit_job(path='.', cluster_soft='pbs', submit_cmd='qsub', submit_filename='submit.sh')
        self.assertIn('check your submit script', str(cm.exception))

    def test_submit_job_empty_stdout_without_cap_returns_nothing(self):
        """Test that an empty stdout without a cap error retries once after 10 s and then gives up"""
        with patch('arc.job.local.execute_command', return_value=([], [])) as mock_execute:
            with patch('time.sleep', return_value=None) as mock_sleep:
                result = local.submit_job(path='.', cluster_soft='pbs', submit_cmd='qsub',
                                          submit_filename='submit.sh')
        self.assertEqual(result, (None, None))
        self.assertEqual(mock_execute.call_count, 2)
        mock_sleep.assert_called_once_with(10)

    def test_check_running_jobs_ids_without_a_queueing_system(self):
        """Test that a machine with no queueing system reports no queue job IDs"""
        for cluster_soft in ['local', 'Local']:
            with patch.dict(local.servers, {'local': {'cluster_soft': cluster_soft}}):
                with patch('arc.job.local.execute_command') as mock_execute:
                    self.assertEqual(local.check_running_jobs_ids(), list())
                mock_execute.assert_not_called()

    def test_check_running_jobs_ids_unsupported_cluster_software(self):
        """Test that an unrecognized cluster software is still rejected, naming the server"""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'no_such_scheduler'}}):
            with self.assertRaises(ValueError) as cm:
                local.check_running_jobs_ids()
        self.assertIn('local', str(cm.exception))
        self.assertIn('no_such_scheduler', str(cm.exception))


class TestClusterSoftNormalisation(unittest.TestCase):
    """``check_running_jobs_ids()`` and ``submit_job()`` must resolve a non-canonical
    ``cluster_soft`` spelling via their real ``get_canonical_cluster_soft('local')`` fallback call
    sites, alias SGE to OGE, refuse an unsupported value naming the server, and leave a canonical
    spelling working unchanged."""

    STATUS_STDOUT = {
        'slurm': ['header', '10990729 rest of line'],
        'oge': ['h0', 'h1', '540420 rest of line'],
        'pbs': ['h0', 'h1', 'h2', 'h3', 'h4', '2016614.zeldo.local rest of line'],
        'htcondor': ['3261.0 R 10 28161 a2719 56'],
    }
    STATUS_EXPECTED_FIRST_ID = {'slurm': '10990729', 'oge': '540420', 'pbs': '2016614', 'htcondor': '3261'}

    def test_check_running_jobs_ids_resolves_non_canonical_spelling_per_software(self):
        """The status path resolves a non-canonical spelling for every supported cluster software."""
        non_canonical = {'slurm': 'SLURM', 'oge': 'Oge', 'pbs': 'Pbs', 'htcondor': 'HTCONDOR'}
        for canonical_lower, raw in non_canonical.items():
            with self.subTest(raw=raw):
                with patch.dict(local.servers, {'local': {'cluster_soft': raw}}):
                    with patch('arc.job.local.execute_command',
                               return_value=(self.STATUS_STDOUT[canonical_lower], [], 0)):
                        job_ids = local.check_running_jobs_ids()
                self.assertEqual(job_ids[0], self.STATUS_EXPECTED_FIRST_ID[canonical_lower])

    def test_check_running_jobs_ids_aliases_sge_to_oge(self):
        """The status path treats SGE as OGE."""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'sge'}}):
            with patch('arc.job.local.execute_command', return_value=(self.STATUS_STDOUT['oge'], [], 0)):
                job_ids = local.check_running_jobs_ids()
        self.assertEqual(job_ids[0], self.STATUS_EXPECTED_FIRST_ID['oge'])

    def test_check_running_jobs_ids_canonical_value_still_works(self):
        """A canonical spelling on the status path still resolves and parses as before."""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'PBS'}}):
            with patch('arc.job.local.execute_command', return_value=(self.STATUS_STDOUT['pbs'], [], 0)):
                job_ids = local.check_running_jobs_ids()
        self.assertEqual(job_ids[0], self.STATUS_EXPECTED_FIRST_ID['pbs'])

    SUBMIT_STDOUT = {
        'slurm': (['Submitted batch job 17670585'], []),
        'oge': (['Your job 540420 ("job") has been submitted'], []),
        'pbs': (['2016614.zeldo.local'], []),
        'htcondor': (['Submitting job(s).', '1 job(s) submitted to cluster 5263.'], []),
    }
    SUBMIT_EXPECTED_ID = {'slurm': '17670585', 'oge': '540420', 'pbs': '2016614', 'htcondor': '5263'}

    def test_submit_job_resolves_non_canonical_spelling_per_software(self):
        """The submission path resolves a non-canonical spelling for every supported cluster software."""
        non_canonical = {'slurm': 'SLURM', 'oge': 'Oge', 'pbs': 'Pbs', 'htcondor': 'HTCONDOR'}
        for canonical_lower, raw in non_canonical.items():
            with self.subTest(raw=raw):
                with patch.dict(local.servers, {'local': {'cluster_soft': raw}}):
                    with patch('arc.job.local.execute_command',
                               return_value=self.SUBMIT_STDOUT[canonical_lower]):
                        status, job_id = local.submit_job(path='.')
                self.assertEqual(status, 'running')
                self.assertEqual(job_id, self.SUBMIT_EXPECTED_ID[canonical_lower])

    def test_submit_job_aliases_sge_to_oge(self):
        """The submission path treats SGE as OGE."""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'sge'}}):
            with patch('arc.job.local.execute_command', return_value=self.SUBMIT_STDOUT['oge']):
                status, job_id = local.submit_job(path='.')
        self.assertEqual(status, 'running')
        self.assertEqual(job_id, self.SUBMIT_EXPECTED_ID['oge'])

    def test_submit_job_rejects_unsupported_value_naming_the_server(self):
        """The submission path refuses an unrecognised cluster_soft, naming the actual server."""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'sun grid engine'}}):
            with self.assertRaises(ValueError) as cm:
                local.submit_job(path='.')
        self.assertIn('local', str(cm.exception))
        self.assertIn('sun grid engine', str(cm.exception))

    def test_submit_job_canonical_value_still_works(self):
        """A canonical spelling on the submission path still resolves and parses as before."""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}):
            with patch('arc.job.local.execute_command', return_value=self.SUBMIT_STDOUT['slurm']):
                status, job_id = local.submit_job(path='.')
        self.assertEqual(status, 'running')
        self.assertEqual(job_id, self.SUBMIT_EXPECTED_ID['slurm'])

    def test_check_job_status_does_not_read_a_socket_timeout_as_done(self):
        """A queue that cannot be read leaves a running job's status unknown, not finished"""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command', return_value=([], SOCKET_TIMEOUT, 1)), \
                patch('time.sleep'):
            with self.assertRaises(ServerError):
                local.check_job_status(4242)

    def test_check_running_jobs_ids_does_not_read_a_socket_timeout_as_no_jobs(self):
        """A queue that cannot be read raises QueueQueryError, not an empty job list"""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command', return_value=([], SOCKET_TIMEOUT, 1)), \
                patch('time.sleep'):
            with self.assertRaises(ServerError):
                local.check_running_jobs_ids()

    def test_check_running_jobs_ids_retries_a_failed_query(self):
        """A query that fails once and then succeeds gives the true running list"""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command',
                      side_effect=[([], SOCKET_TIMEOUT, 1), (SLURM_LISTING, [], 0)]) as mock_execute, \
                patch('time.sleep'):
            self.assertEqual(local.check_running_jobs_ids(), ['4242'])
        self.assertEqual(mock_execute.call_count, 2)

    def test_a_missing_queue_command_still_reads_as_no_jobs(self):
        """A queue command that is not installed is not a transient failure, and is not retried"""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command',
                      return_value=([], ['/bin/sh: 1: /usr/bin/squeue: not found'], 127)), \
                patch('time.sleep') as mock_sleep:
            self.assertEqual(local.check_running_jobs_ids(), list())
        mock_sleep.assert_not_called()

    def test_a_missing_queue_command_is_a_failure_when_asked(self):
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command', return_value=([], ['squeue: not found'], 127)):
            with self.assertRaises(QueueQueryError):
                local.check_running_jobs_ids(missing_command_reads_empty=False)

    def test_a_missing_queue_command_does_not_end_a_job_on_the_local_queue(self):
        """A vanished queue command leaves the status of a job submitted with that queue unknown"""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command',
                      return_value=([], ['/bin/sh: 1: /usr/bin/squeue: not found'], 127)), \
                patch('time.sleep'):
            with self.assertRaises(QueueQueryError) as cm:
                local.check_job_status(4242)
        self.assertEqual(cm.exception.exit_status, 127)

    def test_delete_job_does_not_claim_a_job_ended_when_the_queue_cannot_be_read(self):
        """A failed deletion followed by an unreadable queue is reported as unknown, not as ended"""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command',
                      side_effect=[([], ['scancel: error: Socket timed out'])] + [([], SOCKET_TIMEOUT, 1)] * 3), \
                patch('time.sleep'):
            with self.assertLogs('arc', level='WARNING') as logs:
                local.delete_job(4242)
        self.assertTrue(any('could not verify' in line for line in logs.output))

    def test_delete_job_does_not_claim_a_job_ended_when_the_queue_command_is_missing(self):
        """A failed deletion is not confirmed by a missing queue command (exit 127)"""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command',
                      side_effect=[([], ['scancel: error: Socket timed out'])]
                      + [([], ['/bin/sh: 1: squeue: not found'], 127)] * 3), \
                patch('time.sleep'):
            with self.assertLogs('arc', level='INFO') as logs:
                local.delete_job(4242)
        self.assertTrue(any('could not verify' in line for line in logs.output))
        self.assertFalse(any('no longer running' in line for line in logs.output))

    def test_delete_all_local_arc_jobs_does_not_read_a_socket_timeout_as_an_empty_queue(self):
        """Deleting every ARC job raises QueueQueryError when the queue could not be listed"""
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command', return_value=([], SOCKET_TIMEOUT, 1)), \
                patch('time.sleep'):
            with self.assertRaises(ServerError):
                local.delete_all_local_arc_jobs()


class TestLocalQueueQueryExitStatus(unittest.TestCase):
    """The local queue query is judged by the real exit status of the command, as ARC runs it."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.own_sleeps = list()
        test_thread = threading.get_ident()

        def sleep(*args):
            caller = sys._getframe(1)
            while caller.f_globals.get('__name__') == 'unittest.mock':
                caller = caller.f_back
            if threading.get_ident() == test_thread and caller.f_globals.get('__name__', '').startswith('arc.'):
                self.own_sleeps.append(args)
            else:
                REAL_SLEEP(*args)

        patcher = patch('time.sleep', side_effect=sleep)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _stub(self, stdout: str = '', stderr: str = '', exit_status: int = 0) -> str:
        """Write a stand-in queue command and return the status command that runs it."""
        path = os.path.join(self.tmp, 'squeue')
        with open(path, 'w') as f:
            f.write(f"#!/bin/sh\nprintf '{stdout}'\nprintf '{stderr}' >&2\nexit {exit_status}\n")
        os.chmod(path, 0o700)
        return f'{path} -u $USER'

    def _query(self, cmd: str):
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}), \
                patch.dict(local.check_status_command, {'Slurm': cmd}):
            return local.check_running_jobs_ids()

    def test_execute_command_returns_the_exit_status_when_asked(self):
        self.assertEqual(local.execute_command(self._stub(stderr='warn\\n', exit_status=3), return_exit_status=True),
                         ([], ['warn'], 3))
        self.assertEqual(len(local.execute_command('true')), 2)

    def test_an_empty_queue_with_a_banner_on_stderr_reads_as_no_jobs(self):
        cmd = self._stub(stderr='lmod: warning: module foo is deprecated\\n', exit_status=0)
        self.assertEqual(self._query(cmd), list())
        self.assertEqual(self.own_sleeps, list())

    def test_a_listing_with_a_banner_on_stderr_is_parsed(self):
        cmd = self._stub(stdout='JOBID PARTITION NAME USER ST\\n  4242 short a42 user R\\n',
                         stderr='Welcome to the cluster\\n', exit_status=0)
        self.assertEqual(self._query(cmd), ['4242'])

    def test_a_non_zero_exit_is_a_failure(self):
        cmd = self._stub(stderr='slurm_load_jobs error: Socket timed out on send/recv operation\\n', exit_status=1)
        with self.assertRaises(QueueQueryError) as cm:
            self._query(cmd)
        self.assertEqual(cm.exception.exit_status, 1)

    def test_a_non_zero_exit_without_any_output_is_a_failure(self):
        with self.assertRaises(QueueQueryError):
            self._query(self._stub(exit_status=2))

    def test_a_status_command_that_never_answers_is_a_failed_query(self):
        """Each attempt is stopped after queue_query_timeout seconds"""
        path = os.path.join(self.tmp, 'squeue')
        with open(path, 'w') as f:
            f.write('#!/bin/sh\ntrue\nsleep 60\n')
        os.chmod(path, 0o700)
        start = datetime.datetime.now()
        with patch('arc.job.local.configured_queue_query_timeout', return_value=0.3):
            with self.assertRaises(QueueQueryError) as cm:
                self._query(f'{path} -u $USER')
        self.assertLess((datetime.datetime.now() - start).total_seconds(), 10)
        self.assertIn('0.3 seconds', cm.exception.output)

    def test_execute_command_kills_a_command_that_runs_too_long(self):
        marker = os.path.join(self.tmp, 'still_running')
        with self.assertRaises(TimeoutError):
            local.execute_command(f'true; sleep 1.5; touch {marker}', timeout=0.3)
        REAL_SLEEP(2)
        self.assertFalse(os.path.exists(marker))

    def test_run_with_timeout_ends_the_group_when_it_is_interrupted(self):
        """An interrupt ends every program of the command, and is raised again"""
        ready, communicate, calls = os.path.join(self.tmp, 'ready'), local.subprocess.Popen.communicate, list()

        def interrupted_communicate(process, *args, **kwargs):
            calls.append(process)
            if len(calls) > 1:
                return communicate(process, *args, **kwargs)
            deadline = time.monotonic() + 10
            while not os.path.isfile(ready) and time.monotonic() < deadline:
                REAL_SLEEP(0.1)
            raise KeyboardInterrupt

        command = [sys.executable, write_program_with_a_child(self.tmp)]
        with patch('arc.job.local.subprocess.Popen.communicate', new=interrupted_communicate):
            with self.assertRaises(KeyboardInterrupt):
                local.run_with_timeout(command, shell=False, executable=None, timeout=30)
        self.assertTrue(os.path.isfile(ready))
        self.assertTrue(child_has_ended(self.tmp))

    def test_run_with_timeout_leaves_the_output_alone_when_asked(self):
        """The output of the command is not kept when capture is False"""
        completed = local.run_with_timeout([sys.executable, '-c', 'raise SystemExit(3)'], shell=False,
                                           executable=None, timeout=30, capture=False)
        self.assertEqual((completed.returncode, completed.stdout, completed.stderr), (3, None, None))

    def test_every_local_status_query_passes_the_timeout(self):
        with patch.dict(local.servers, {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.configured_queue_query_timeout', return_value=42), \
                patch('arc.job.local.execute_command', return_value=(SLURM_LISTING, [], 0)) as execute:
            local.check_running_jobs_ids()
            local.check_job_status(4242)
            local.delete_all_local_arc_jobs(jobs=list())
        self.assertEqual([c.kwargs.get('timeout') for c in execute.call_args_list], [42, 42, 42])

    def test_other_commands_keep_no_timeout(self):
        with patch('arc.job.local.subprocess.run') as run:
            run.return_value.stdout, run.return_value.stderr, run.return_value.returncode = b'', b'', 0
            local.execute_command('true')
        self.assertNotIn('timeout', run.call_args.kwargs)

    def test_a_missing_command_reads_as_no_jobs_by_its_exit_status(self):
        """The shell's 127 decides; the message is not read"""
        self.assertEqual(self._query(os.path.join(self.tmp, 'no_such_squeue') + ' -u $USER'), list())
        self.assertEqual(self._query(self._stub(stderr='squeue: introuvable\\n', exit_status=127)), list())
        self.assertEqual(self.own_sleeps, list())


class TestRunWithTimeoutAndSignals(unittest.TestCase):
    """What a signal to ARC, or to the command, leaves behind. A stand-in for ARC gets the signals."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _start_stand_in(self, call: str, setup: str = '', **kwargs) -> subprocess.Popen:
        """Start a program in a group of its own that runs ``setup``, imports ARC and evaluates ``call``."""
        path = os.path.join(self.tmp, 'stand_in.py')
        with open(path, 'w') as f:
            f.write(STAND_IN_FOR_ARC.format(setup=setup, call=call))
        stand_in = subprocess.Popen([sys.executable, path], start_new_session=True,
                                    env={**os.environ, 'PYTHONPATH': ARC_PATH}, **kwargs)
        self.addCleanup(stand_in.wait)
        self.addCleanup(stand_in.kill)
        return stand_in

    def _output_of_stand_in(self, call: str, setup: str = '') -> tuple[list[str], dict]:
        """Get the lines that the stand-in and its command print, and the results in its last line."""
        stand_in = self._start_stand_in(call, setup, stdout=subprocess.PIPE, text=True)
        lines = stand_in.communicate(timeout=120)[0].splitlines()
        self.assertEqual(stand_in.returncode, 0)
        return lines[:-1], json.loads(lines[-1])

    def test_a_signal_that_ends_arc_ends_the_programs_of_the_command(self):
        """ARC ends by the signal, and no program of the command runs on"""
        setup = 'signal.signal(signal.SIGTERM, signal.SIG_DFL)\nsignal.signal(signal.SIGHUP, signal.SIG_DFL)'
        for name, signum, send in (('TERM to the group', signal.SIGTERM, os.killpg),
                                   ('HUP to the group', signal.SIGHUP, os.killpg),
                                   ('TERM to ARC alone', signal.SIGTERM, os.kill)):
            with self.subTest(name):
                folder = tempfile.mkdtemp(dir=self.tmp)
                program = write_program_with_a_child(folder)
                stand_in = self._start_stand_in(f'run({program!r}, timeout=50, capture=False)', setup,
                                                stdout=subprocess.DEVNULL)
                deadline = time.monotonic() + 60
                while not os.path.isfile(os.path.join(folder, 'ready')) and time.monotonic() < deadline:
                    time.sleep(0.1)
                self.assertTrue(os.path.isfile(os.path.join(folder, 'ready')))
                send(stand_in.pid, signum)
                self.assertEqual(stand_in.wait(timeout=30), -signum)
                self.assertTrue(child_has_ended(folder))

    def test_an_ignored_signal_stays_ignored(self):
        """A HUP that is ignored, as under nohup, is ignored during the wait and after it"""
        setup = 'watched = signal.SIGHUP\nsignal.signal(watched, signal.SIG_IGN)'
        results = self._output_of_stand_in('run("-c", "pass")', setup)[1]
        self.assertEqual(results, {'before': 'SIG_IGN', 'during': ['SIG_IGN'], 'after': 'SIG_IGN', 'result': 0})

    def test_the_old_handler_is_back_after_the_call(self):
        """A handler that ARC's user set is replaced during the wait only"""
        for name, call, result in (('ends by itself', 'run("-c", "pass")', 0),
                                   ('over its limit', 'run("-c", "import time; time.sleep(30)", timeout=1)',
                                    'TimeoutError'),
                                   ('a queue query', 'execute_command("echo listed", timeout=30)[0]', ['listed'])):
            with self.subTest(name):
                results = self._output_of_stand_in(call, 'signal.signal(watched, own_handler)')[1]
                self.assertEqual((results['before'], results['after'], results['result']),
                                 ('own_handler', 'own_handler', result))
                self.assertTrue(results['during'])
                self.assertNotIn('own_handler', results['during'])

    def test_a_call_in_another_thread_sets_no_handler(self):
        """Only the main thread can set a handler, and a call in another one works without"""
        results = self._output_of_stand_in('ThreadPoolExecutor().submit(run, "-c", "pass").result()',
                                           'signal.signal(watched, own_handler)')[1]
        self.assertEqual(results, {'before': 'own_handler', 'during': ['own_handler'], 'after': 'own_handler',
                                   'result': 0})

    def test_the_output_goes_where_the_output_of_arc_goes(self):
        """The line that the command prints is in ARC's own output when capture is False"""
        lines, results = self._output_of_stand_in('run("-c", "print(6 * 7)", capture=False)')
        self.assertIn('42', lines)
        self.assertEqual(results['result'], 0)

    def test_a_command_that_a_signal_ended_leaves_no_program(self):
        """The rest of the group is ended when the command is killed"""
        command = [sys.executable, write_program_with_a_child(self.tmp, 'os.kill(os.getpid(), signal.SIGKILL)')]
        completed = local.run_with_timeout(command, shell=False, executable=None, timeout=50, capture=False)
        self.assertEqual(completed.returncode, -signal.SIGKILL)
        self.assertTrue(child_has_ended(self.tmp))

    def test_a_command_that_ended_by_itself_may_leave_a_program(self):
        """The rest of the group runs on when the command ended with an exit code"""
        command = [sys.executable, write_program_with_a_child(self.tmp, 'sys.exit()')]
        completed = local.run_with_timeout(command, shell=False, executable=None, timeout=50, capture=False)
        self.assertEqual(completed.returncode, 0)
        self.assertFalse(child_has_ended(self.tmp))
        with open(os.path.join(self.tmp, 'lock')) as f:
            os.kill(int(f.read()), signal.SIGKILL)
        self.assertTrue(child_has_ended(self.tmp))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
