#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.scripts.pipe_worker module
"""

import json
import os
import shutil
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arc.job.pipe.pipe_state import (
    TaskState,
    TaskSpec,
    generate_claim_token,
    get_task_attempt_dir,
    initialize_task,
    read_task_state,
    update_task_state,
)
from arc.scripts.pipe_worker import (claim_task, run_task, main, logger as worker_logger,
                                     _get_family_extra_kwargs)
from arc.species import ARCSpecies
from arc.species.converter import str_to_xyz


def _make_h2o_spec(task_id='sp_h2o', task_family='conf_opt'):
    """Helper to create a TaskSpec for H2O using the mockter adapter."""
    spc = ARCSpecies(label='H2O', smiles='O')
    return TaskSpec(
        task_id=task_id,
        task_family=task_family,
        owner_type='species',
        owner_key='H2O',
        input_fingerprint=f'{task_id}_fp',
        engine='mockter',
        level={'method': 'mock', 'basis': 'mock'},
        required_cores=1,
        required_memory_mb=512,
        input_payload={'species_dicts': [spc.as_dict()]},
        ingestion_metadata={'conformer_index': 0},
    )


class TestClaimTask(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_claim_test_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_claims_pending_task(self):
        initialize_task(self.tmpdir, _make_h2o_spec('task_a'))
        task_id, state, token = claim_task(self.tmpdir, 'worker-1')
        self.assertEqual(task_id, 'task_a')
        self.assertEqual(state.status, 'CLAIMED')
        self.assertEqual(state.claimed_by, 'worker-1')
        self.assertIsNotNone(token)
        self.assertEqual(state.claim_token, token)

    def test_skips_completed_and_running(self):
        initialize_task(self.tmpdir, _make_h2o_spec('task_01'))
        now = time.time()
        update_task_state(self.tmpdir, 'task_01', new_status=TaskState.CLAIMED,
                          claimed_by='w0', claim_token='t', claimed_at=now, lease_expires_at=now + 300)
        update_task_state(self.tmpdir, 'task_01', new_status=TaskState.RUNNING, started_at=now)
        update_task_state(self.tmpdir, 'task_01', new_status=TaskState.COMPLETED, ended_at=now)

        initialize_task(self.tmpdir, _make_h2o_spec('task_02'))
        update_task_state(self.tmpdir, 'task_02', new_status=TaskState.CLAIMED,
                          claimed_by='w0', claim_token='t', claimed_at=now, lease_expires_at=now + 300)
        update_task_state(self.tmpdir, 'task_02', new_status=TaskState.RUNNING, started_at=now)

        initialize_task(self.tmpdir, _make_h2o_spec('task_03'))
        task_id, state, token = claim_task(self.tmpdir, 'worker-5')
        self.assertEqual(task_id, 'task_03')

    def test_returns_none_when_no_tasks(self):
        task_id, state, token = claim_task(self.tmpdir, 'worker-1')
        self.assertIsNone(task_id)
        self.assertIsNone(token)

    def test_ignores_orphaned_tasks(self):
        initialize_task(self.tmpdir, _make_h2o_spec('task_orphan'))
        now = time.time()
        update_task_state(self.tmpdir, 'task_orphan', new_status=TaskState.CLAIMED,
                          claimed_by='dead', claim_token='t', claimed_at=now, lease_expires_at=now + 300)
        update_task_state(self.tmpdir, 'task_orphan', new_status=TaskState.ORPHANED)
        task_id, state, token = claim_task(self.tmpdir, 'worker-rescue')
        self.assertIsNone(task_id)


class TestRunTask(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_run_test_')
        # MockAdapter's output.yml is not a real ESS log, so _parse_ess_error
        # would falsely report convergence failure. Skip it for these tests.
        patcher = patch('arc.scripts.pipe_worker._parse_ess_error', return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _claim(self, task_id, worker_id='test-worker'):
        now = time.time()
        token = generate_claim_token()
        state = update_task_state(
            self.tmpdir, task_id, new_status=TaskState.CLAIMED,
            claimed_by=worker_id, claim_token=token,
            claimed_at=now, lease_expires_at=now + 86400)
        return state, token

    def test_successful_execution(self):
        spec = _make_h2o_spec('sp_h2o')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('sp_h2o')
        run_task(self.tmpdir, 'sp_h2o', state, 'test-worker', token)
        final = read_task_state(self.tmpdir, 'sp_h2o')
        self.assertEqual(final.status, 'COMPLETED')

    def test_result_json_written_on_success(self):
        spec = _make_h2o_spec('sp_result')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('sp_result')
        run_task(self.tmpdir, 'sp_result', state, 'test-worker', token)
        attempt_dir = get_task_attempt_dir(self.tmpdir, 'sp_result', 0)
        result_path = os.path.join(attempt_dir, 'result.json')
        self.assertTrue(os.path.isfile(result_path))
        with open(result_path) as f:
            result = json.load(f)
        self.assertEqual(result['task_id'], 'sp_result')
        self.assertEqual(result['status'], 'COMPLETED')
        self.assertIsNotNone(result['started_at'])
        self.assertIsNotNone(result['ended_at'])
        for key in ('canonical_output_path', 'exit_code', 'failure_class',
                     'parser_summary', 'result_fields'):
            self.assertIn(key, result)

    def test_result_json_written_on_failure(self):
        """A failing task still produces result.json with status=FAILED."""
        # Create a valid spec, then corrupt the task_family on disk to trigger failure.
        spec = _make_h2o_spec('bad_job')
        initialize_task(self.tmpdir, spec)
        spec_path = os.path.join(self.tmpdir, 'tasks', 'bad_job', 'spec.json')
        with open(spec_path) as f:
            data = json.load(f)
        data['task_family'] = 'nonexistent_type'
        with open(spec_path, 'w') as f:
            json.dump(data, f)
        state, token = self._claim('bad_job')
        run_task(self.tmpdir, 'bad_job', state, 'test-worker', token)
        attempt_dir = get_task_attempt_dir(self.tmpdir, 'bad_job', 0)
        result_path = os.path.join(attempt_dir, 'result.json')
        self.assertTrue(os.path.isfile(result_path))
        with open(result_path) as f:
            result = json.load(f)
        self.assertEqual(result['status'], 'FAILED')
        self.assertIsNotNone(result['failure_class'])

    def test_output_preservation(self):
        spec = _make_h2o_spec('sp_h2o_out')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('sp_h2o_out')
        run_task(self.tmpdir, 'sp_h2o_out', state, 'test-worker', token)
        attempt_dir = get_task_attempt_dir(self.tmpdir, 'sp_h2o_out', 0)
        calcs_dir = os.path.join(attempt_dir, 'calcs')
        self.assertTrue(os.path.isdir(calcs_dir))

    def test_ownership_with_token(self):
        """If claim_token changes, worker does not overwrite terminal state."""
        spec = _make_h2o_spec('sp_stolen')
        initialize_task(self.tmpdir, spec)
        now = time.time()
        token_a = generate_claim_token()
        update_task_state(self.tmpdir, 'sp_stolen', new_status=TaskState.CLAIMED,
                          claimed_by='worker-A', claim_token=token_a,
                          claimed_at=now, lease_expires_at=now + 86400)
        # Simulate reassignment
        update_task_state(self.tmpdir, 'sp_stolen', new_status=TaskState.ORPHANED)
        update_task_state(self.tmpdir, 'sp_stolen', new_status=TaskState.PENDING,
                          attempt_index=1, claimed_by=None, claim_token=None,
                          claimed_at=None, lease_expires_at=None,
                          started_at=None, ended_at=None,
                          failure_class=None, retry_disposition=None)
        token_b = generate_claim_token()
        update_task_state(self.tmpdir, 'sp_stolen', new_status=TaskState.CLAIMED,
                          claimed_by='worker-B', claim_token=token_b,
                          claimed_at=now + 1, lease_expires_at=now + 86401)
        from arc.scripts.pipe_worker import _verify_ownership
        self.assertFalse(_verify_ownership(self.tmpdir, 'sp_stolen', 'worker-A', token_a))
        self.assertTrue(_verify_ownership(self.tmpdir, 'sp_stolen', 'worker-B', token_b))

    def test_scratch_cleanup(self):
        spec = _make_h2o_spec('sp_clean')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('sp_clean')
        run_task(self.tmpdir, 'sp_clean', state, 'test-worker', token)
        import glob
        leftover = glob.glob(os.path.join(tempfile.gettempdir(), 'pipe_sp_clean_*'))
        self.assertEqual(len(leftover), 0)

    def test_conf_sp_dispatch(self):
        """conf_sp task family dispatches correctly and produces result.json."""
        spec = _make_h2o_spec('conf_sp_task', task_family='conf_sp')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('conf_sp_task')
        run_task(self.tmpdir, 'conf_sp_task', state, 'test-worker', token)
        final = read_task_state(self.tmpdir, 'conf_sp_task')
        self.assertEqual(final.status, 'COMPLETED')
        attempt_dir = get_task_attempt_dir(self.tmpdir, 'conf_sp_task', 0)
        result_path = os.path.join(attempt_dir, 'result.json')
        self.assertTrue(os.path.isfile(result_path))
        with open(result_path) as f:
            result = json.load(f)
        self.assertEqual(result['status'], 'COMPLETED')

    def test_conf_opt_dispatch(self):
        """conf_opt task family dispatches correctly."""
        spec = _make_h2o_spec('conf_opt_task', task_family='conf_opt')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('conf_opt_task')
        run_task(self.tmpdir, 'conf_opt_task', state, 'test-worker', token)
        final = read_task_state(self.tmpdir, 'conf_opt_task')
        self.assertEqual(final.status, 'COMPLETED')

    def test_ts_opt_dispatch(self):
        """ts_opt task family dispatches via opt job_type and produces result.json."""
        spec = _make_h2o_spec('ts_opt_task', task_family='ts_opt')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('ts_opt_task')
        run_task(self.tmpdir, 'ts_opt_task', state, 'test-worker', token)
        final = read_task_state(self.tmpdir, 'ts_opt_task')
        self.assertEqual(final.status, 'COMPLETED')
        attempt_dir = get_task_attempt_dir(self.tmpdir, 'ts_opt_task', 0)
        self.assertTrue(os.path.isfile(os.path.join(attempt_dir, 'result.json')))

    def test_ts_guess_batch_dispatch(self):
        """ts_guess_batch_method dispatches via tsg job_type. May fail at adapter
        level (mockter doesn't natively support tsg without reactions), but the
        dispatch path itself should route correctly and write result.json."""
        spec = _make_h2o_spec('tsg_task', task_family='ts_guess_batch_method')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('tsg_task')
        run_task(self.tmpdir, 'tsg_task', state, 'test-worker', token)
        # The task should at least have written result.json (even on failure)
        attempt_dir = get_task_attempt_dir(self.tmpdir, 'tsg_task', 0)
        self.assertTrue(os.path.isfile(os.path.join(attempt_dir, 'result.json')))
        final = read_task_state(self.tmpdir, 'tsg_task')
        # Either COMPLETED (if mockter handled it) or FAILED_* (if adapter rejected tsg)
        self.assertIn(final.status, ('COMPLETED', 'FAILED_RETRYABLE', 'FAILED_TERMINAL'))

    def test_species_sp_dispatch(self):
        """species_sp task family dispatches via sp job_type."""
        spec = _make_h2o_spec('sp_task', task_family='species_sp')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('sp_task')
        run_task(self.tmpdir, 'sp_task', state, 'test-worker', token)
        final = read_task_state(self.tmpdir, 'sp_task')
        self.assertEqual(final.status, 'COMPLETED')
        attempt_dir = get_task_attempt_dir(self.tmpdir, 'sp_task', 0)
        self.assertTrue(os.path.isfile(os.path.join(attempt_dir, 'result.json')))

    def test_species_freq_dispatch(self):
        """species_freq task family dispatches via freq job_type."""
        spec = _make_h2o_spec('freq_task', task_family='species_freq')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('freq_task')
        run_task(self.tmpdir, 'freq_task', state, 'test-worker', token)
        final = read_task_state(self.tmpdir, 'freq_task')
        self.assertEqual(final.status, 'COMPLETED')

    def test_irc_dispatch(self):
        """irc task family dispatches via irc job_type."""
        spec = _make_h2o_spec('irc_task', task_family='irc')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('irc_task')
        run_task(self.tmpdir, 'irc_task', state, 'test-worker', token)
        # IRC may fail at adapter level (mockter may not handle irc natively),
        # but the dispatch route should work and result.json should be written.
        attempt_dir = get_task_attempt_dir(self.tmpdir, 'irc_task', 0)
        self.assertTrue(os.path.isfile(os.path.join(attempt_dir, 'result.json')))

    def test_rotor_scan_1d_dispatch(self):
        """rotor_scan_1d task family dispatches via scan job_type and writes result.json."""
        spec = _make_h2o_spec('scan_task', task_family='rotor_scan_1d')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('scan_task')
        run_task(self.tmpdir, 'scan_task', state, 'test-worker', token)
        attempt_dir = get_task_attempt_dir(self.tmpdir, 'scan_task', 0)
        self.assertTrue(os.path.isfile(os.path.join(attempt_dir, 'result.json')))

    def test_unsupported_family_fails(self):
        """An unsupported task_family causes FAILED_RETRYABLE."""
        spec = _make_h2o_spec('bad_family')
        initialize_task(self.tmpdir, spec)
        spec_path = os.path.join(self.tmpdir, 'tasks', 'bad_family', 'spec.json')
        with open(spec_path) as f:
            data = json.load(f)
        data['task_family'] = 'unsupported_scan'
        with open(spec_path, 'w') as f:
            json.dump(data, f)
        state, token = self._claim('bad_family')
        run_task(self.tmpdir, 'bad_family', state, 'test-worker', token)
        final = read_task_state(self.tmpdir, 'bad_family')
        self.assertIn(final.status, ('FAILED_RETRYABLE', 'FAILED_TERMINAL'))

    def test_scratch_creation_failure_marks_failed(self):
        """If tempfile.mkdtemp fails (e.g., I/O error), the task is properly
        marked FAILED_RETRYABLE instead of being left stuck in RUNNING."""
        spec = _make_h2o_spec('io_fail')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('io_fail')
        with patch('arc.scripts.pipe_worker.tempfile.mkdtemp',
                   side_effect=OSError(5, 'Input/output error')):
            run_task(self.tmpdir, 'io_fail', state, 'test-worker', token)
        final = read_task_state(self.tmpdir, 'io_fail')
        self.assertIn(final.status, ('FAILED_RETRYABLE', 'FAILED_TERMINAL'))


class TestIncoreJobStatus(unittest.TestCase):
    """The status that the adapter gave its incore job decides, beside the output file, how the task ends."""

    ERROR = 'Missing or non-finite energy'
    ERRORED = {'status': 'errored', 'keywords': ['Incore'], 'error': ERROR, 'line': ERROR}

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_incore_status_test_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        patcher = patch('arc.job.adapter.local_arc_path', self.tmpdir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_worker(self, task_id, engine='openbabel'):
        """
        Claim and run one single-point task.

        Args:
            task_id (str): The task ID.
            engine (str, optional): The job adapter.

        Returns: tuple[TaskStateRecord, dict, str]
            The final state record, the content of result.json, and the content of worker.log.
        """
        spec = _make_h2o_spec(task_id, task_family='species_sp')
        spec.engine, spec.level = engine, {'method': 'mmff94s', 'software': engine}
        initialize_task(self.tmpdir, spec)
        claimed_id, state, token = claim_task(self.tmpdir, 'test-worker')
        self.assertEqual(claimed_id, task_id)
        run_task(self.tmpdir, task_id, state, 'test-worker', token)
        attempt_dir = get_task_attempt_dir(self.tmpdir, task_id, 0)
        with open(os.path.join(attempt_dir, 'result.json')) as f:
            result = json.load(f)
        with open(os.path.join(attempt_dir, 'worker.log')) as f:
            log = f.read()
        return read_task_state(self.tmpdir, task_id), result, log

    def run_stand_in(self, task_id, ess_status, output, engine='openbabel', file_name='output.yml'):
        """
        Run a task whose adapter is a stand-in that writes an output and leaves a job status.

        Args:
            task_id (str): The task ID.
            ess_status (dict): What the adapter leaves in ``job_status[1]``.
            output (str): The content of the output file, ``None`` for no file.
            engine (str, optional): The job adapter to stand in for.
            file_name (str, optional): The name of the output file.

        Returns: tuple[TaskStateRecord, dict, str]
            The final state record, the content of result.json, and the content of worker.log.
        """
        def factory(project_directory, **kwargs):
            local_path = os.path.join(project_directory, 'calcs', 'Species', 'H2O', 'sp_a1')
            os.makedirs(local_path)
            job = SimpleNamespace(local_path=local_path,
                                  local_path_to_output_file=os.path.join(local_path, file_name),
                                  job_status=['initializing', {}])

            def execute():
                if output is not None:
                    with open(job.local_path_to_output_file, 'w') as f:
                        f.write(output)
                job.job_status = ['done', dict(ess_status)]

            job.execute = execute
            return job

        with patch('arc.scripts.pipe_worker.job_factory', new=factory):
            return self.run_worker(task_id, engine=engine)

    def test_errored_job_is_not_completed(self):
        """An output file that exists does not hide that the adapter marked the job errored."""
        state, result, log = self.run_stand_in('errored', self.ERRORED, 'sp: .nan\n')
        self.assertNotEqual(state.status, 'COMPLETED')
        self.assertEqual(state.status, 'FAILED_ESS')
        self.assertEqual(result['status'], 'FAILED')
        self.assertEqual(result['failure_class'], 'ess_error')
        self.assertEqual(result['parser_summary'], self.ERRORED)
        self.assertIn(self.ERROR, log)

    def test_errored_job_without_a_result_is_retried(self):
        """An empty or a missing output can be a fault of the node, so another attempt follows."""
        for task_id, output in (('empty', ''), ('missing', None)):
            with self.subTest(output=output):
                state, result, log = self.run_stand_in(task_id, self.ERRORED, output, engine='xtb',
                                                       file_name='output.out')
                self.assertEqual(state.status, 'FAILED_RETRYABLE')
                self.assertEqual(result['status'], 'FAILED')
                self.assertIn(self.ERROR if output is not None else 'produced no output file', log)

    def test_job_that_is_not_errored_is_completed(self):
        """A job that is done, and one whose adapter never states how it ended, are not refused."""
        for task_id, ess_status in (('done', {'status': 'done', 'keywords': [], 'error': '', 'line': ''}),
                                    ('initial', {'status': 'initializing', 'keywords': [], 'error': '', 'line': ''}),
                                    ('silent', {})):
            with self.subTest(ess_status=ess_status):
                state, result, _ = self.run_stand_in(task_id, ess_status, 'sp: 1.5\n')
                self.assertEqual(state.status, 'COMPLETED')
                self.assertEqual(result['status'], 'COMPLETED')

    def test_open_babel_adapter(self):
        """The real Open Babel adapter, with only its program replaced: a finite energy passes and a nan does not."""
        for task_id, output, expected in (('good', 'sp: 1.5\n', 'COMPLETED'), ('nan', 'sp: .nan\n', 'FAILED_ESS')):
            def program(command, output=output):
                with open(os.path.join(command[-1], 'output.yml'), 'w') as f:
                    f.write(output)
                return SimpleNamespace(returncode=0, stdout='', stderr='')

            with self.subTest(output=output), \
                    patch('arc.job.adapters.obabel.subprocess', new=SimpleNamespace(run=program)):
                state, result, log = self.run_worker(task_id)
                self.assertEqual(state.status, expected)
                if expected != 'COMPLETED':
                    self.assertEqual(result['parser_summary']['error'], self.ERROR)
                    self.assertIn(self.ERROR, log)

    def test_a_ts_optimization_with_a_failed_exit_code_is_not_completed(self):
        """The real xTB adapter, with only its TS runner replaced: a whole output.yml does not hide the exit code."""
        xyz = str_to_xyz('O 0.0 0.0 0.0\nH 0.76 0.59 0.0\nH -0.76 0.59 0.0')
        ts = ARCSpecies(label='H2O', is_ts=True, xyz=xyz, multiplicity=1, charge=0)
        for task_id, exit_code in (('good', 0), ('failed', 1)):
            def runner(command, exit_code=exit_code, **kwargs):
                with open(os.path.join(command[0][len('cd '):], 'output.yml'), 'w') as f:
                    json.dump({'coords': xyz['coords'], 'sp': -137.97}, f)
                    f.write('\n')
                return [], [], exit_code

            with self.subTest(exit_code=exit_code), patch('arc.job.adapters.xtb_adapter.execute_command', new=runner):
                spec = _make_h2o_spec(task_id, task_family='ts_opt')
                spec.engine, spec.level = 'xtb', {'method': 'gfn2', 'software': 'xtb'}
                spec.input_payload = {'species_dicts': [ts.as_dict()], 'xyz': xyz}
                initialize_task(self.tmpdir, spec)
                claimed_id, state, token = claim_task(self.tmpdir, 'test-worker')
                self.assertEqual(claimed_id, task_id)
                run_task(self.tmpdir, task_id, state, 'test-worker', token)
                self.assertEqual(read_task_state(self.tmpdir, task_id).status == 'COMPLETED', exit_code == 0)
                with open(os.path.join(get_task_attempt_dir(self.tmpdir, task_id, 0), 'worker.log')) as f:
                    self.assertEqual('Program exited with code 1' in f.read(), exit_code == 1)


class TestWorkerLoop(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_loop_test_')
        patcher = patch('arc.scripts.pipe_worker._parse_ess_error', return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_main_processes_multiple_tasks(self):
        for i in range(3):
            initialize_task(self.tmpdir, _make_h2o_spec(f'task_{i}'))
        main(['--pipe_root', self.tmpdir, '--worker_id', 'worker-loop'])
        for i in range(3):
            state = read_task_state(self.tmpdir, f'task_{i}')
            self.assertEqual(state.status, 'COMPLETED')

    def test_main_no_tasks(self):
        main(['--pipe_root', self.tmpdir, '--worker_id', 'worker-1'])

    def test_no_duplicate_log_handlers(self):
        for i in range(3):
            initialize_task(self.tmpdir, _make_h2o_spec(f'task_log_{i}'))
        main(['--pipe_root', self.tmpdir, '--worker_id', 'worker-log'])
        self.assertLessEqual(len(worker_logger.handlers), 2)


class TestFamilyExtraKwargs(unittest.TestCase):
    """Unit tests for _get_family_extra_kwargs, which maps a task payload to adapter kwargs."""

    def _rotor_spec(self, payload):
        spc = ARCSpecies(label='ethane', smiles='CC')
        return TaskSpec(
            task_id='ethane_scan_r0', task_family='rotor_scan_1d', owner_type='species',
            owner_key='ethane', input_fingerprint='fp', engine='ase',
            level={'method': 'uma-s-1p2'}, required_cores=1, required_memory_mb=512,
            input_payload={'species_dicts': [spc.as_dict()], **payload},
            ingestion_metadata={'rotor_index': 0})

    def test_rotor_scan_forwards_torsions_and_rotor_index(self):
        kwargs = _get_family_extra_kwargs(self._rotor_spec({'torsions': [[2, 0, 1, 5]], 'rotor_index': 0}))
        self.assertEqual(kwargs['torsions'], [[2, 0, 1, 5]])
        self.assertEqual(kwargs['rotor_index'], 0)
        self.assertNotIn('args', kwargs)

    def test_rotor_scan_forwards_scan_res_as_trsh_args(self):
        kwargs = _get_family_extra_kwargs(self._rotor_spec(
            {'torsions': [[2, 0, 1, 5]], 'rotor_index': 0, 'scan_res': 8.0}))
        self.assertEqual(kwargs['args'], {'trsh': {'scan_res': 8.0}})

    def test_rotor_scan_omits_args_when_scan_res_absent(self):
        kwargs = _get_family_extra_kwargs(self._rotor_spec({'torsions': [[2, 0, 1, 5]], 'rotor_index': 0}))
        self.assertNotIn('args', kwargs)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
