#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.local module
"""

import datetime
import errno
import os
import shutil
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


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
