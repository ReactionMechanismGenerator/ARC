#!/usr/bin/env python3
"""
Pipe-mode worker script.

A lightweight consumer that runs inside a single slot of a SLURM/PBS/OGE/HTCondor
job array. It scans the task directory for claimable work, executes tasks
using an ARC job adapter in ``incore`` mode, and records the outcome.
The worker loops until no more PENDING tasks are available.

Usage::

    python -m arc.scripts.pipe_worker --pipe_root /path/to/pipe_run --worker_id 7
"""

import argparse
import logging
import os
import shutil
import tempfile
import threading
import time

from arc.imports import settings
from arc.job.factory import job_factory
from arc.job.pipe.pipe_run import worker_cpu_cores
from arc.job.pipe.pipe_state import (
    TASK_FAMILY_TO_JOB_TYPE,
    TaskOwnershipError,
    TaskState,
    TaskSpec,
    TaskStateRecord,
    generate_claim_token,
    get_task_attempt_dir,
    read_task_spec,
    read_task_state,
    update_task_state,
    write_result_json,
)
from arc.level import Level
from arc.reaction import ARCReaction
from arc.species import ARCSpecies


pipe_settings, output_filenames = settings['pipe_settings'], settings.get('output_filenames', {})

logger = logging.getLogger('pipe_worker')

_diagnostics_logged = False


def _log_node_diagnostics() -> None:
    """Dump hostname, PBS/Slurm array context, PATH, PYTHONPATH, TMPDIR, and
    group membership on first task failure. A dead compute node otherwise
    leaves no trace of *which* node it was — the PBS `.e` file records the
    array index but not the hostname, and ``tracejob`` is admin-only on
    many sites. Logging once per worker process keeps the volume bounded
    when one bad node drains many tasks.
    """
    global _diagnostics_logged
    if _diagnostics_logged:
        return
    _diagnostics_logged = True
    import socket
    import subprocess
    try:
        host = socket.gethostname()
    except Exception:
        host = 'unknown'
    logger.error('--- NODE DIAGNOSTICS (first task failure on this worker) ---')
    logger.error(f'hostname={host}')
    for k in ('PBS_JOBID', 'PBS_ARRAY_INDEX', 'PBS_O_WORKDIR',
              'SLURM_JOB_ID', 'SLURM_ARRAY_TASK_ID', 'SLURM_NODELIST'):
        v = os.environ.get(k)
        if v is not None:
            logger.error(f'{k}={v}')
    logger.error(f'PATH={os.environ.get("PATH", "")}')
    logger.error(f'PYTHONPATH={os.environ.get("PYTHONPATH", "")}')
    logger.error(f'TMPDIR={os.environ.get("TMPDIR", "")}')
    try:
        id_out = subprocess.run(['id'], capture_output=True, text=True, timeout=5).stdout.strip()
        logger.error(f'id={id_out}')
    except Exception as exc:
        logger.error(f'id=<failed: {exc}>')
    logger.error('--- END NODE DIAGNOSTICS ---')


def setup_logging(log_path: str) -> None:
    """Configure logging. Safe to call multiple times."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)
    handler = logging.FileHandler(log_path)
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(handler)
    stderr_handler = logging.StreamHandler()
    stderr_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(stderr_handler)
    logger.setLevel(logging.INFO)


LEASE_RENEWALS_PER_LEASE = 3
MAX_RENEWAL_INTERVAL_S = 300.0
RENEWAL_LOCK_TIMEOUT_S = 30.0


def get_lease_duration_s() -> float:
    """Return the worker lease duration in seconds (``lease_duration_hrs`` setting, default 1 h)."""
    return pipe_settings.get('lease_duration_hrs', 1) * 3600


class LeaseHeartbeat:
    """
    Daemon thread that keeps a claimed task's lease alive while the worker computes.

    Every ``interval`` seconds it moves ``lease_expires_at`` to ``now + lease_duration`` through a
    field-only, ownership-guarded ``update_task_state`` call. It stops, logging once, when the task is
    no longer held by this claim. A worker that dies stops renewing, so the lease still expires.

    Args:
        pipe_root (str): Root directory of the pipe run.
        task_id (str): The task identifier.
        worker_id (str): This worker's id.
        claim_token (str): The claim token of this worker's claim.
        lease_duration (float, optional): Lease length in seconds. Defaults to the setting.
        interval (float, optional): Seconds between renewals. Defaults to ``min(lease_duration / 3, 300)``.
    """

    def __init__(self, pipe_root: str, task_id: str, worker_id: str, claim_token: str,
                 lease_duration: float | None = None, interval: float | None = None):
        self.pipe_root = os.path.abspath(pipe_root)
        self.task_id = task_id
        self.worker_id = worker_id
        self.claim_token = claim_token
        self.lease_duration = get_lease_duration_s() if lease_duration is None else lease_duration
        self.interval = min(self.lease_duration / LEASE_RENEWALS_PER_LEASE, MAX_RENEWAL_INTERVAL_S) \
            if interval is None else interval
        self.lock_timeout = min(RENEWAL_LOCK_TIMEOUT_S, self.interval)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f'lease-heartbeat-{task_id}', daemon=True)

    def start(self) -> 'LeaseHeartbeat':
        """Start the renewal thread and return this heartbeat."""
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop renewing and wait for the thread to exit."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=self.lock_timeout + 5)

    def _run(self) -> None:
        failing = False
        while not self._stop.wait(self.interval):
            try:
                update_task_state(self.pipe_root, self.task_id,
                                  lock_timeout=self.lock_timeout,
                                  require_owner=(self.worker_id, self.claim_token),
                                  lease_expires_at=time.time() + self.lease_duration)
                failing = False
            except TaskOwnershipError as e:
                logger.warning(f'Task {self.task_id}: lease heartbeat stopping, {e}')
                return
            except (ValueError, TimeoutError, OSError) as e:
                if not failing:
                    logger.warning(f'Task {self.task_id}: lease renewal failed ({type(e).__name__}: {e}); retrying.')
                failing = True


def claim_task(pipe_root: str, worker_id: str):
    """
    Scan for a PENDING task and attempt to claim it.
    Returns ``(task_id, TaskStateRecord, claim_token)`` on success,
    or ``(None, None, None)`` if no tasks are available.
    """
    tasks_dir = os.path.join(pipe_root, 'tasks')
    if not os.path.isdir(tasks_dir):
        return None, None, None
    for task_id in sorted(os.listdir(tasks_dir)):
        if not os.path.isdir(os.path.join(tasks_dir, task_id)):
            continue
        try:
            state = read_task_state(pipe_root, task_id)
            current_status = TaskState(state.status)
        except (FileNotFoundError, ValueError, KeyError):
            continue  # Skip tasks with unreadable or corrupted state.
        if current_status != TaskState.PENDING:
            continue
        try:
            now = time.time()
            token = generate_claim_token()
            updated = update_task_state(pipe_root, task_id,
                                        new_status=TaskState.CLAIMED,
                                        claimed_by=worker_id,
                                        claim_token=token,
                                        claimed_at=now,
                                        lease_expires_at=now + get_lease_duration_s())
            logger.info(f'Claimed task {task_id}')
            return task_id, updated, token
        except (ValueError, TimeoutError):
            continue
    return None, None, None


# ESS error keywords that are transient/infrastructure-related and worth retrying
# with identical input (e.g., on a different node). All other ESS errors are
# deterministic and should be ejected to the Scheduler for troubleshooting.
_TRANSIENT_ESS_KEYWORDS = {'NoOutput', 'ServerTimeLimit', 'DiskSpace'}

def _is_deterministic_ess_error(ess_info: dict) -> bool:
    """Return True if the ESS error is deterministic (same input will always fail)."""
    if not ess_info or ess_info['status'] == 'done':
        return False
    keywords = set(ess_info.get('keywords', []))
    return not keywords.issubset(_TRANSIENT_ESS_KEYWORDS)


def _parse_ess_error(attempt_dir: str, spec) -> dict | None:
    """
    Parse ESS error info from the output file in an attempt directory.
    Returns a dict with 'status', 'keywords', 'error', 'line', or None.
    """
    from arc.job.trsh import determine_ess_status
    from arc.job.pipe.pipe_state import TASK_FAMILY_TO_JOB_TYPE
    try:
        output_file = _find_canonical_output(attempt_dir, spec.engine)
        if output_file is None or not os.path.isfile(output_file):
            return None
        job_type = TASK_FAMILY_TO_JOB_TYPE.get(spec.task_family, 'opt')
        status, keywords, error, line = determine_ess_status(
            output_path=output_file, species_label=spec.owner_key,
            job_type=job_type, software=spec.engine)
        return {'status': status, 'keywords': keywords, 'error': error, 'line': line}
    except Exception:
        return None


def run_task(pipe_root: str, task_id: str, state: TaskStateRecord,
             worker_id: str, claim_token: str) -> None:
    """
    Execute a claimed task: transition to RUNNING, dispatch by task_family,
    copy outputs, write result.json, and mark COMPLETED or FAILED.

    Detects ESS-level errors (non-convergence) even when the adapter returns
    without exception. Saves ESS error diagnostics into result.json for
    downstream troubleshooting decisions.
    """
    attempt_dir = get_task_attempt_dir(pipe_root, task_id, state.attempt_index)
    os.makedirs(attempt_dir, exist_ok=True)
    setup_logging(os.path.join(attempt_dir, 'worker.log'))

    started_at = time.time()
    try:
        update_task_state(pipe_root, task_id, new_status=TaskState.RUNNING, started_at=started_at)
    except (ValueError, TimeoutError) as e:
        logger.warning(f'Task {task_id}: could not transition to RUNNING ({e}), skipping.')
        return

    heartbeat = LeaseHeartbeat(pipe_root, task_id, worker_id, claim_token).start()
    scratch_dir = None
    try:
        spec = read_task_spec(pipe_root, task_id)
        scratch_dir = tempfile.mkdtemp(prefix=f'pipe_{task_id}_')
        result = _make_result_template(task_id, state.attempt_index, started_at)
        try:
            input_options = _dispatch_execution(spec, scratch_dir)
        finally:
            heartbeat.stop()
        result['input_options'] = input_options if isinstance(input_options, dict) else None
        _copy_outputs(scratch_dir, attempt_dir)
        ended_at = time.time()
        result['ended_at'] = ended_at
        result['canonical_output_path'] = _find_canonical_output(attempt_dir, spec.engine)

        # Check ESS convergence even when no Python exception was raised.
        ess_info = _parse_ess_error(attempt_dir, spec)
        if ess_info and ess_info['status'] != 'done':
            is_deterministic = _is_deterministic_ess_error(ess_info)
            result['status'] = 'FAILED'
            result['failure_class'] = 'ess_error' if is_deterministic else 'transient'
            result['parser_summary'] = ess_info
            write_result_json(attempt_dir, result)
            logger.warning(f'Task {task_id}: ESS did not converge '
                           f'(keywords={ess_info["keywords"]}, '
                           f'{"deterministic" if is_deterministic else "transient"})')
            if not _verify_ownership(pipe_root, task_id, worker_id, claim_token):
                return
            try:
                if is_deterministic:
                    target = TaskState.FAILED_ESS
                else:
                    current_state = read_task_state(pipe_root, task_id)
                    target = TaskState.FAILED_RETRYABLE \
                        if current_state.attempt_index + 1 < current_state.max_attempts \
                        else TaskState.FAILED_TERMINAL
                update_task_state(pipe_root, task_id, new_status=target,
                                  ended_at=ended_at, failure_class=result['failure_class'])
            except (ValueError, TimeoutError) as exc:
                logger.warning(f'Task {task_id}: could not mark failed ({exc}).')
            return

        result['status'] = 'COMPLETED'
        write_result_json(attempt_dir, result)
        if not _verify_ownership(pipe_root, task_id, worker_id, claim_token):
            return
        try:
            update_task_state(pipe_root, task_id, new_status=TaskState.COMPLETED, ended_at=ended_at)
        except (ValueError, TimeoutError) as e:
            logger.warning(f'Task {task_id}: could not mark COMPLETED ({e}). '
                           f'Task may have been orphaned concurrently.')
            return
        logger.info(f'Task {task_id} completed successfully')
    except Exception as e:
        failure_class = type(e).__name__
        ended_at = time.time()
        logger.error(f'Task {task_id} failed: {failure_class}: {e}')
        _log_node_diagnostics()
        if scratch_dir:
            _copy_outputs(scratch_dir, attempt_dir)
        result = locals().get('result') or _make_result_template(task_id, state.attempt_index, started_at)
        result['ended_at'] = ended_at
        result['status'] = 'FAILED'
        result['failure_class'] = failure_class
        # Try to parse ESS error info even on exception path.
        is_deterministic_ess = False
        if 'spec' in locals():
            ess_info = _parse_ess_error(attempt_dir, spec)
            if ess_info:
                result['parser_summary'] = ess_info
                if ess_info['status'] != 'done' and _is_deterministic_ess_error(ess_info):
                    result['failure_class'] = 'ess_error'
                    is_deterministic_ess = True
        write_result_json(attempt_dir, result)
        if not _verify_ownership(pipe_root, task_id, worker_id, claim_token):
            return
        try:
            if is_deterministic_ess:
                target = TaskState.FAILED_ESS
            else:
                current_state = read_task_state(pipe_root, task_id)
                target = TaskState.FAILED_RETRYABLE if current_state.attempt_index + 1 < current_state.max_attempts \
                    else TaskState.FAILED_TERMINAL
            update_task_state(pipe_root, task_id, new_status=target,
                              ended_at=ended_at, failure_class=failure_class)
        except (ValueError, TimeoutError) as e:
            logger.warning(f'Task {task_id}: could not mark failed ({e}). '
                           f'Task may have been orphaned concurrently.')
    finally:
        heartbeat.stop()
        if scratch_dir:
            shutil.rmtree(scratch_dir, ignore_errors=True)


def _make_result_template(task_id: str, attempt_index: int, started_at: float) -> dict:
    return {
        'task_id': task_id,
        'attempt_index': attempt_index,
        'started_at': started_at,
        'ended_at': None,
        'status': None,
        'canonical_output_path': None,
        'exit_code': None,
        'failure_class': None,
        'parser_summary': None,
        'result_fields': {},
        'input_options': None,
    }

# ---------------------------------------------------------------------------
# Task-family execution dispatch
# ---------------------------------------------------------------------------


def _get_family_extra_kwargs(spec: TaskSpec) -> dict:
    """
    Extract family-specific kwargs needed by the adapter beyond the base job_type.

    The adapter-facing job_type comes from TASK_FAMILY_TO_JOB_TYPE (the central
    mapping in pipe_state.py). This helper supplies only the extra parameters
    that certain families need (e.g. irc_direction, torsions, rotor_index).
    """
    kwargs = {}
    payload = spec.input_payload or {}
    meta = spec.ingestion_metadata or {}

    if spec.task_family == 'irc':
        irc_direction = meta.get('irc_direction')
        if irc_direction:
            kwargs['irc_direction'] = irc_direction
    elif spec.task_family == 'rotor_scan_1d':
        torsions = payload.get('torsions')
        rotor_index = payload.get('rotor_index')
        scan_res = payload.get('scan_res')
        if torsions is not None:
            kwargs['torsions'] = torsions
        if rotor_index is not None:
            kwargs['rotor_index'] = rotor_index
        if scan_res is not None:
            # Carry the staging-time resolution into the reconstructed job the way trsh does, so the
            # ASE scan runs ARC's intended resolution and not the worker node's settings default.
            kwargs['args'] = {'trsh': {'scan_res': scan_res}}

    return kwargs


def _dispatch_execution(spec: TaskSpec, scratch_dir: str) -> dict | None:
    """
    Dispatch execution by task_family.

    The adapter-facing job_type is derived from the central
    ``TASK_FAMILY_TO_JOB_TYPE`` mapping in ``pipe_state.py``.
    Family-specific extra kwargs (e.g. irc_direction, torsions)
    are extracted by ``_get_family_extra_kwargs``.

    Returns:
        dict | None: The options the job wrote into its input deck, see ``_run_adapter``.
    """
    job_type = TASK_FAMILY_TO_JOB_TYPE.get(spec.task_family)
    if job_type is None:
        raise ValueError(f'Unsupported task_family for execution: {spec.task_family}')
    extra = _get_family_extra_kwargs(spec)
    return _run_adapter(spec, scratch_dir, job_type=job_type, **extra)


def _run_adapter(spec: TaskSpec, scratch_dir: str, job_type: str, **extra_kwargs) -> dict | None:
    """
    Reconstruct ARC objects and run the adapter incore with the given job_type.

    Args:
        spec: The task specification.
        scratch_dir: Temporary working directory for the adapter.
        job_type: The adapter-facing job type (e.g. 'sp', 'freq', 'irc').
        **extra_kwargs: Additional keyword arguments passed to job_factory
                        (e.g. ``irc_direction`` for IRC jobs).

    Returns:
        dict | None: The options the job wrote into its input deck, keyed by species label
                     (``job.input_options``), or ``None`` when the job recorded none.
    """
    species_list = None
    reactions_list = None
    payload = spec.input_payload or {}
    species_dicts = payload.get('species_dicts')
    reactions_dicts = payload.get('reactions_dicts')
    if species_dicts:
        species_list = [ARCSpecies(species_dict=_fix_int_keys(d)) for d in species_dicts]
    if reactions_dicts:
        reactions_list = [ARCReaction(reaction_dict=_fix_int_keys(d)) for d in reactions_dicts]
    level_info = spec.level
    if not level_info:
        raise ValueError(f'Task {spec.task_id}: missing level information')
    level = Level(repr=level_info)
    # Pass per-task xyz and conformer/tsg index from input_payload so
    # each task operates on its specific geometry, not the species default.
    xyz = payload.get('xyz')
    conformer = payload.get('conformer')
    tsg = payload.get('tsg')
    job = job_factory(
        job_adapter=spec.engine,
        execution_type='incore',
        project='pipe_run',
        project_directory=scratch_dir,
        job_type=job_type,
        level=level,
        species=species_list,
        reactions=reactions_list,
        xyz=xyz,
        conformer=conformer,
        tsg=tsg,
        cpu_cores=worker_cpu_cores(),
        testing=False,
        **extra_kwargs,
    )
    original_dir = os.getcwd()
    try:
        os.chdir(job.local_path)
        job.execute()
    finally:
        os.chdir(original_dir)
    output_file = getattr(job, 'local_path_to_output_file', None)
    if output_file and not os.path.isfile(output_file):
        raise RuntimeError(f'{spec.engine} produced no output file at {output_file}. '
                           f'The engine may not be installed or configured on this node.')
    input_options = getattr(job, 'input_options', None)
    return dict(input_options) if isinstance(input_options, dict) else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _verify_ownership(pipe_root: str, task_id: str,
                      worker_id: str, claim_token: str) -> bool:
    """
    Verify this worker still owns the task.

    Checks claimed_by, claim_token, AND that the current status is still
    RUNNING or CLAIMED (not ORPHANED by the coordinator due to lease expiry).
    """
    try:
        current = read_task_state(pipe_root, task_id)
    except (FileNotFoundError, ValueError, KeyError):
        logger.warning(f'Task {task_id}: could not read state for ownership check')
        return False
    if current.claimed_by != worker_id or current.claim_token != claim_token:
        logger.warning(f'Task {task_id}: ownership lost '
                       f'(claimed_by={current.claimed_by}, token={current.claim_token}, '
                       f'expected={worker_id}/{claim_token}). Not writing terminal state.')
        return False
    current_status = TaskState(current.status)
    if current_status not in (TaskState.RUNNING, TaskState.CLAIMED):
        logger.warning(f'Task {task_id}: status is {current_status.value} (expected RUNNING/CLAIMED). '
                       f'Task may have been orphaned. Not writing terminal state.')
        return False
    return True


def _find_canonical_output(attempt_dir: str, engine: str) -> str | None:
    """Try to find the canonical output file path within the attempt calcs tree."""
    target = output_filenames.get(engine, 'output.out')
    calcs_dir = os.path.join(attempt_dir, 'calcs')
    if os.path.isdir(calcs_dir):
        for root, dirs, files in os.walk(calcs_dir):
            if target in files:
                return os.path.join(root, target)
    return None


def _fix_int_keys(obj):
    """Recursively convert string dict keys that represent integers back to int."""
    if isinstance(obj, dict):
        new = {}
        for k, v in obj.items():
            try:
                k = int(k)
            except (ValueError, TypeError):
                pass  # Key is not numeric; keep it as a string.
            new[k] = _fix_int_keys(v)
        return new
    elif isinstance(obj, list):
        return [_fix_int_keys(x) for x in obj]
    return obj


def _copy_outputs(src_dir: str, dst_dir: str) -> None:
    calcs_dir = os.path.join(src_dir, 'calcs')
    if not os.path.isdir(calcs_dir):
        return
    shutil.copytree(calcs_dir, os.path.join(dst_dir, 'calcs'), dirs_exist_ok=True)


def main(argv=None):
    """Entry point. Loops claiming and executing PENDING tasks until none remain."""
    parser = argparse.ArgumentParser(description='Pipe-mode worker: claim and execute tasks.')
    parser.add_argument('--pipe_root', required=True, help='Root directory of the pipe run.')
    parser.add_argument('--worker_id', required=True, help='Worker identifier.')
    args = parser.parse_args(argv)

    tasks_completed = 0
    while True:
        task_id, state, token = claim_task(args.pipe_root, args.worker_id)
        if task_id is None:
            break
        run_task(args.pipe_root, task_id, state, args.worker_id, token)
        tasks_completed += 1

    if tasks_completed == 0:
        print('No claimable tasks found. Exiting.')
    else:
        print(f'Worker {args.worker_id} completed {tasks_completed} task(s). No more work remaining.')


if __name__ == '__main__':
    main()
