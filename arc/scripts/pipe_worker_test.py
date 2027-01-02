#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.scripts.pipe_worker module
"""

import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arc.common import read_arc_release
from arc.job.pipe.pipe_run import PipeRun
from arc.job.pipe.pipe_state import (
    TaskOwnershipError,
    TaskState,
    TaskSpec,
    generate_claim_token,
    get_task_attempt_dir,
    initialize_task,
    read_task_state,
    update_task_state,
)
from arc.scripts.pipe_worker import (LeaseHeartbeat, claim_task, lease_duration_seconds, run_task, main,
                                     logger as worker_logger, _dispatch_execution, _get_family_extra_kwargs)
from arc.species import ARCSpecies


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

    def test_default_lease_duration(self):
        with patch.dict('arc.scripts.pipe_worker.pipe_settings', {}, clear=True):
            self.assertEqual(lease_duration_seconds(), 3600)

    def test_claim_sets_lease_from_setting(self):
        initialize_task(self.tmpdir, _make_h2o_spec('task_l'))
        with patch.dict('arc.scripts.pipe_worker.pipe_settings', {}, clear=True):
            _, state, _ = claim_task(self.tmpdir, 'worker-1')
        self.assertAlmostEqual(state.lease_expires_at - state.claimed_at, 3600, places=3)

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

    def test_the_worker_records_its_own_arc_release_beside_the_output(self):
        """The attempt's output folder names the ARC that the worker ran, which wrote the task's input."""
        spec = _make_h2o_spec('sp_release')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('sp_release')
        release = {'arc_version': '1.1.0', 'arc_git_commit': 'c' * 40}
        with patch('arc.job.adapter.get_arc_release', return_value=release):
            run_task(self.tmpdir, 'sp_release', state, 'test-worker', token)
        with open(os.path.join(get_task_attempt_dir(self.tmpdir, 'sp_release', 0), 'result.json')) as f:
            output_path = json.load(f)['canonical_output_path']
        self.assertEqual(read_arc_release(output_path), release)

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
        with self.assertRaises(TaskOwnershipError):
            update_task_state(self.tmpdir, 'sp_stolen', new_status=TaskState.RUNNING, started_at=now + 2,
                              expected_claimed_by='worker-A', expected_claim_token=token_a)
        update_task_state(self.tmpdir, 'sp_stolen', new_status=TaskState.RUNNING, started_at=now + 2,
                          expected_claimed_by='worker-B', expected_claim_token=token_b)
        self.assertEqual(read_task_state(self.tmpdir, 'sp_stolen').claimed_by, 'worker-B')

    def _check_reassignment_is_kept(self, task_id, write, new_attempt_status):
        """
        Run a task as worker-A, reassign it to worker-B just before worker-A writes a status, and check that
        the attempt of worker-B is kept.

        Args:
            task_id (str): The task identifier.
            write (TaskState): The status whose write by worker-A comes too late.
            new_attempt_status (TaskState): The status of worker-B's attempt then, ``CLAIMED`` or ``RUNNING``.
        """
        initialize_task(self.tmpdir, _make_h2o_spec(task_id))
        state, token = self._claim(task_id, worker_id='worker-A')
        token_b = generate_claim_token()
        writes = list()

        def reassign_then_write(pipe_root, task_id, new_status=None, **kwargs):
            writes.append(new_status)
            if new_status == write:
                now = time.time()
                update_task_state(pipe_root, task_id, new_status=TaskState.ORPHANED, claimed_by=None,
                                  claim_token=None, claimed_at=None, lease_expires_at=None)
                update_task_state(pipe_root, task_id, new_status=TaskState.PENDING, attempt_index=1,
                                  started_at=None)
                update_task_state(pipe_root, task_id, new_status=TaskState.CLAIMED, claimed_by='worker-B',
                                  claim_token=token_b, claimed_at=now, lease_expires_at=now + 86400)
                if new_attempt_status == TaskState.RUNNING:
                    update_task_state(pipe_root, task_id, new_status=TaskState.RUNNING, started_at=now)
            return update_task_state(pipe_root, task_id, new_status=new_status, **kwargs)

        with patch('arc.scripts.pipe_worker.update_task_state', side_effect=reassign_then_write):
            run_task(self.tmpdir, task_id, state, 'worker-A', token)
        final = read_task_state(self.tmpdir, task_id)
        self.assertEqual((final.status, final.claimed_by, final.claim_token, final.attempt_index),
                         (new_attempt_status.value, 'worker-B', token_b, 1))
        self.assertEqual(writes[-1], write)

    def test_reassignment_just_before_the_terminal_write_is_not_overwritten(self):
        """A task reassigned between the worker's ownership check and its terminal write keeps the new attempt."""
        self._check_reassignment_is_kept('sp_race', TaskState.COMPLETED, TaskState.RUNNING)

    def test_reassignment_just_before_the_running_write_is_not_overwritten(self):
        """A task reassigned just before the worker marks it RUNNING keeps the new claim."""
        self._check_reassignment_is_kept('sp_race_running', TaskState.RUNNING, TaskState.CLAIMED)

    def test_reassignment_just_before_the_ess_failure_write_is_not_overwritten(self):
        """A task reassigned just before the worker marks an ESS failure keeps the new attempt."""
        ess_info = {'status': 'errored', 'keywords': ['SCF'], 'error': 'no SCF convergence', 'line': ''}
        with patch('arc.scripts.pipe_worker._parse_ess_error', return_value=ess_info):
            self._check_reassignment_is_kept('sp_race_ess', TaskState.FAILED_ESS, TaskState.RUNNING)

    def test_reassignment_just_before_the_exception_failure_write_is_not_overwritten(self):
        """A task reassigned just before the worker marks a failure of its execution keeps the new attempt."""
        with patch('arc.scripts.pipe_worker._dispatch_execution', side_effect=RuntimeError('execution failed')):
            self._check_reassignment_is_kept('sp_race_exception', TaskState.FAILED_RETRYABLE, TaskState.RUNNING)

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

    def _result(self, task_id):
        """Read the result.json of a task's first attempt."""
        with open(os.path.join(get_task_attempt_dir(self.tmpdir, task_id, 0), 'result.json')) as f:
            return json.load(f)

    def test_result_json_carries_the_input_options_the_job_wrote(self):
        """The options the job captured when it wrote its deck are stored in result.json for ingestion"""
        spec = _make_h2o_spec('sp_options', task_family='species_freq')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('sp_options')
        with patch('arc.scripts.pipe_worker._dispatch_execution', return_value={'H2O': '#P freq b3lyp/6-31g'}):
            run_task(self.tmpdir, 'sp_options', state, 'test-worker', token)
        self.assertEqual(read_task_state(self.tmpdir, 'sp_options').status, 'COMPLETED')
        self.assertEqual(self._result('sp_options')['input_options'], {'H2O': '#P freq b3lyp/6-31g'})

    def test_result_json_states_no_input_options_for_an_adapter_that_writes_no_deck(self):
        """The mock adapter writes no ESS deck, so the result states null options"""
        spec = _make_h2o_spec('sp_no_options')
        initialize_task(self.tmpdir, spec)
        state, token = self._claim('sp_no_options')
        run_task(self.tmpdir, 'sp_no_options', state, 'test-worker', token)
        self.assertIn('input_options', self._result('sp_no_options'))
        self.assertIsNone(self._result('sp_no_options')['input_options'])

    def test_the_dispatched_job_returns_its_input_options(self):
        """_dispatch_execution returns the options the reconstructed job recorded, as an independent dict"""
        spec = _make_h2o_spec('freq_dispatch', task_family='species_freq')
        options = {'H2O': '#P freq b3lyp/6-31g'}
        for job_options, expected in ((options, options), (None, None)):
            with self.subTest(job_options=job_options):
                job = SimpleNamespace(local_path=self.tmpdir, local_path_to_output_file=None,
                                      input_options=job_options, execute=lambda: None)
                with patch('arc.scripts.pipe_worker.job_factory', return_value=job):
                    returned = _dispatch_execution(spec, self.tmpdir)
                self.assertEqual(returned, expected)
                if expected is not None:
                    self.assertIsNot(returned, job_options)


class TestLeaseHeartbeat(unittest.TestCase):
    """The worker keeps renewing its lease while its task runs."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_heartbeat_test_')
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        patcher = patch('arc.scripts.pipe_worker._parse_ess_error', return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _claim(self, task_id, lease_seconds):
        initialize_task(self.tmpdir, _make_h2o_spec(task_id))
        now = time.time()
        token = generate_claim_token()
        state = update_task_state(self.tmpdir, task_id, new_status=TaskState.CLAIMED, claimed_by='worker-A',
                                  claim_token=token, claimed_at=now, lease_expires_at=now + lease_seconds)
        return state, token

    def test_heartbeat_renews_until_stopped(self):
        _, token = self._claim('hb_renew', lease_seconds=1)
        first = read_task_state(self.tmpdir, 'hb_renew').lease_expires_at
        with LeaseHeartbeat(self.tmpdir, 'hb_renew', 'worker-A', token, lease_seconds=60, interval=0.05) as beat:
            time.sleep(0.3)
            renewed = read_task_state(self.tmpdir, 'hb_renew').lease_expires_at
            self.assertGreater(renewed, first + 50)
            self.assertFalse(beat.lost)
        self.assertFalse(beat.is_alive())
        stopped_at = read_task_state(self.tmpdir, 'hb_renew').lease_expires_at
        time.sleep(0.2)
        self.assertEqual(read_task_state(self.tmpdir, 'hb_renew').lease_expires_at, stopped_at)

    def test_default_interval_is_capped(self):
        """The default interval is a third of the lease, at most 5 min, so several failed renewals fit in a lease."""
        for lease_seconds, expected in ((0.9, 0.3), (60, 20), (3600, 300), (86400, 300)):
            with self.subTest(lease_seconds=lease_seconds):
                beat = LeaseHeartbeat(self.tmpdir, 'hb', 'w', 't', lease_seconds=lease_seconds)
                self.assertAlmostEqual(beat.interval, expected)

    def test_heartbeat_stops_when_ownership_is_lost(self):
        _, token = self._claim('hb_lost', lease_seconds=60)
        with LeaseHeartbeat(self.tmpdir, 'hb_lost', 'worker-A', token, lease_seconds=60, interval=0.05) as beat:
            update_task_state(self.tmpdir, 'hb_lost', new_status=TaskState.ORPHANED, claimed_by=None,
                              claim_token=None, claimed_at=None, lease_expires_at=None)
            beat.join(timeout=2)
            self.assertFalse(beat.is_alive())
            self.assertTrue(beat.lost)
        state = read_task_state(self.tmpdir, 'hb_lost')
        self.assertEqual((state.status, state.lease_expires_at), ('ORPHANED', None))

    def test_a_task_longer_than_its_lease_keeps_an_unexpired_lease(self):
        """run_task() renews the lease, so a task outliving the claim-time lease is not orphaned mid-run."""
        state, token = self._claim('hb_long', lease_seconds=0.6)
        seen = list()

        def slow_dispatch(spec, scratch_dir):
            for _ in range(6):
                time.sleep(0.25)
                current = read_task_state(self.tmpdir, 'hb_long')
                seen.append(current.lease_expires_at - time.time())

        with patch('arc.scripts.pipe_worker._dispatch_execution', side_effect=slow_dispatch), \
                patch.dict('arc.scripts.pipe_worker.pipe_settings', {'lease_duration_hrs': 0.6 / 3600}):
            run_task(self.tmpdir, 'hb_long', state, 'worker-A', token)
        self.assertEqual(len(seen), 6)
        for remaining in seen:
            self.assertGreater(remaining, 0)
        self.assertEqual(read_task_state(self.tmpdir, 'hb_long').status, 'COMPLETED')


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

    def test_main_with_a_relative_root_renews_the_lease_while_the_task_runs(self):
        """The lease renewal finds the task although the task's execution changes the working directory."""
        lease_seconds, renewals_to_see, limit = 0.3, 3, 10
        initialize_task(self.tmpdir, _make_h2o_spec('task_rel'))
        start_dir = os.path.dirname(self.tmpdir)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(start_dir)
        leases, run_dirs = list(), list()

        def execute():
            run_dirs.append(os.getcwd())
            deadline = time.monotonic() + limit
            while len(leases) <= renewals_to_see and time.monotonic() < deadline:
                lease = read_task_state(self.tmpdir, 'task_rel').lease_expires_at
                if lease not in leases:
                    leases.append(lease)
                time.sleep(0.01)

        def make_job(**kwargs):
            return SimpleNamespace(local_path=kwargs['project_directory'], execute=execute)

        with patch('arc.scripts.pipe_worker.job_factory', side_effect=make_job), \
                patch.dict('arc.scripts.pipe_worker.pipe_settings', {'lease_duration_hrs': lease_seconds / 3600}):
            main(['--pipe_root', os.path.relpath(self.tmpdir), '--worker_id', 'worker-rel'])
        self.assertEqual(len(run_dirs), 1)
        self.assertNotEqual(os.path.realpath(run_dirs[0]), os.path.realpath(start_dir))
        self.assertGreater(len(leases), renewals_to_see, 'the lease on disk was not renewed while the task ran')
        self.assertEqual(leases, sorted(leases))
        self.assertEqual(read_task_state(self.tmpdir, 'task_rel').status, 'COMPLETED')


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

    def test_rotor_scan_forwards_constraints(self):
        payload = {'torsions': [[2, 0, 1, 5]], 'rotor_index': 0}
        self.assertNotIn('constraints', _get_family_extra_kwargs(self._rotor_spec(payload)))
        kwargs = _get_family_extra_kwargs(self._rotor_spec({**payload, 'constraints': [[[1, 2], 1.38]]}))
        self.assertEqual(kwargs['constraints'], [[[1, 2], 1.38]])


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
