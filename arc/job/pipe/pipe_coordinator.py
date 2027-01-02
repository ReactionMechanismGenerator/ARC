"""
Pipe run lifecycle coordinator.

Manages the active pipe run registry, eligibility checks, submission,
reconstruction, polling, resubmission, and ingestion dispatch.

This module owns the lifecycle of pipe runs once they are created.
Family-specific task planning lives in ``pipe_planner.py``.
"""

import json
import os
import time
from typing import TYPE_CHECKING, Dict, List, Optional

import arc.parser.parser as parser
from arc.common import get_logger
from arc.imports import settings
from arc.job.adapters.common import resolve_job_server
from arc.level import Level

from arc.job.factory import job_factory
from arc.job.pipe.pipe_run import (
    PipeRun, SCHEDULER_JOB_GONE, SCHEDULER_VISIBILITY_GRACE, check_ess_convergence, find_output_file,
    get_task_attempt_dir, ingest_completed_task, is_stale_ts_task, task_input_options,
)
from arc.job.pipe.pipe_state import (
    ROTOR_SCAN_1D_TASK_FAMILY, TASK_FAMILY_TO_JOB_TYPE, PipeRunState, TaskState, TaskSpec,
    TaskStateRecord, read_task_state, update_task_state,
)

if TYPE_CHECKING:
    from arc.scheduler import Scheduler

logger = get_logger()

pipe_settings, rotor_scan_resolution = settings['pipe_settings'], settings['rotor_scan_resolution']

SPECIES_LEAF_FAMILIES = ('species_sp', 'species_freq', ROTOR_SCAN_1D_TASK_FAMILY)
UNFINISHED_STATUSES = (TaskState.PENDING.value, TaskState.CLAIMED.value, TaskState.RUNNING.value)
SUBMIT_FALLBACK_DELAY = 600


class PipedJobView:
    """
    A minimal job-like view of a completed pipe task.

    ``Scheduler.post_freq_actions()`` and the checks it calls read only
    ``local_path_to_output_file`` from the job they are handed, so a piped task can be validated
    by the very same code path as an individually submitted job without materializing a full
    ``JobAdapter``. ``level`` and ``job_status`` are provided so the view stays usable if those
    checks grow to consult them. ``troubleshoot_ess()`` is not reachable through this
    view, which is why ``post_freq_actions()`` and not ``check_freq_job()`` is the shared entry
    point: the former is the whole success path, the latter also owns the failure path.
    ``input_options`` are the options the task's job wrote into its input deck, keyed by species
    label as on a ``JobAdapter``, so the scheduler records them as it does for any job.

    Given a task specification, the view also carries the attributes that
    ``Scheduler.check_scan_job()`` and ``Scheduler.troubleshoot_scan_job()`` read from a scan job.
    ``torsions`` are 0-indexed, and ``xyz`` is the geometry the scan started from.

    Args:
        output_file (str): Path to the task's canonical output file.
        level (Level, optional): The level of theory the task ran at.
        input_options (dict, optional): The options the task's job wrote into its input deck, by species label.
        spec (TaskSpec, optional): The specification of a ``rotor_scan_1d`` task.
        is_ts (bool, optional): Whether the task's species is a TS.
    """

    def __init__(self,
                 output_file: str,
                 level: Level | None = None,
                 input_options: dict | None = None,
                 spec: TaskSpec | None = None,
                 is_ts: bool = False,
                 ):
        self.local_path_to_output_file = output_file
        self.level = level
        self.input_options = input_options
        self.job_status = ['done', {'status': 'done'}]
        if spec is not None:
            payload = spec.input_payload
            self.job_name = spec.task_id
            self.job_type = TASK_FAMILY_TO_JOB_TYPE[spec.task_family]
            self.job_adapter = spec.engine
            self.species_label = spec.owner_key
            self.is_ts = is_ts
            self.rotor_index = spec.ingestion_metadata['rotor_index']
            self.torsions = payload['torsions']
            self.xyz = payload['xyz']
            self.scan_res = payload.get('scan_res', rotor_scan_resolution)


class PipeCoordinator:
    """
    Manages the lifecycle of active pipe runs for a Scheduler instance.

    ``active_pipes`` is keyed by each run's ``pipe_root``, which is unique per batch, so several
    concurrently active runs may share one logical ``run_id``.

    Owns:
      - pipe eligibility checks
      - run creation / submission / reconstruction
      - polling / resubmission
      - terminal ingestion dispatch

    Args:
        sched: The owning Scheduler instance, providing ``project_directory``,
               ``species_dict``, and ``output``.
    """

    def __init__(self, sched: 'Scheduler'):
        self.sched = sched
        self.active_pipes: dict[str, PipeRun] = {}
        self._pipe_poll_failures: dict[str, int] = {}
        self._last_pipe_summary: dict[str, str] = {}
        self._submit_failures: dict[str, tuple[int, float]] = {}
        self._handed_tasks: dict[str, set[str]] = {}
        self._abandoned_scan_pipes: set[str] = set()

    def should_use_pipe(self, tasks: list[TaskSpec]) -> bool:
        """
        Determine whether a list of tasks is eligible for pipe-mode execution.

        Returns ``True`` only if:
          1. Pipe mode is enabled.
          2. There are at least ``min_tasks`` tasks.
          3. The tasks' server resolves to this machine
             (:meth:`_pipe_server_is_this_machine`).
          4. All tasks are homogeneous in engine, task_family, owner_type,
             level, required_cores, and required_memory_mb.
        """
        if not pipe_settings.get('enabled', True):
            return False
        if not tasks:
            return False
        min_tasks = pipe_settings.get('min_tasks', 10)
        if len(tasks) < min_tasks:
            return False
        if not self._pipe_server_is_this_machine(tasks[0]):
            return False
        ref = tasks[0]
        return all(t.engine == ref.engine
                   and t.task_family == ref.task_family
                   and t.owner_type == ref.owner_type
                   and t.level == ref.level
                   and t.required_cores == ref.required_cores
                   and t.required_memory_mb == ref.required_memory_mb
                   for t in tasks[1:])

    def _pipe_server_is_this_machine(self, task: TaskSpec) -> bool:
        """
        Determine whether a task's server is the machine ARC is running on.

        ``PipeRun.submit_to_scheduler`` invokes qsub/sbatch on the orchestrator machine, and the
        worker (``python -m arc.scripts.pipe_worker``) reads ``pipe_root`` from the local
        filesystem. A pipe therefore only works when the tasks would have gone to the local
        server; sent anywhere else the submission errors and the run deadlocks waiting for
        results that are never produced.

        An engine the ESS settings do not name at all is not sent to a server. It is a TS-guess
        method or another adapter that runs in this process, which is why
        :func:`arc.job.adapters.common._initialize_adapter` resolves a server only for an engine
        the ESS settings do name and leaves every other one with none. In process is this
        machine, so those tasks may be piped.

        An engine the ESS settings do name is resolved the same way the job adapter resolves its
        own (:func:`arc.job.adapters.common.resolve_job_server`), so the answer is about the
        server the tasks would actually be sent to. It is compared case-insensitively, because a
        server name is a settings key the user chose the casing of, while ``'local'`` is spelled
        in lower case throughout ARC.

        Such an engine that resolves to nothing, or to a server that is not configured, is not
        known to run on this machine and so refuses the pipe. Refusing costs the run only the
        bundling: the planner falls back to submitting the tasks as individual queue jobs, which
        works for a local and for a remote server alike.

        Args:
            task (TaskSpec): The task whose server decides the whole bundle's, the bundle being
                             homogeneous in engine.

        Returns: bool
            Whether the pipe may be used for this task's server.
        """
        ess_settings = getattr(self.sched, 'ess_settings', None) or dict()
        if task.engine not in ess_settings:
            return True
        server = resolve_job_server(ess_settings=ess_settings,
                                    job_adapter=task.engine,
                                    args=getattr(task, 'args', None))
        fallback = 'Falling back to per-job queue submission.'
        if not server:
            logger.info(f'Not using the pipe for {task.engine} jobs: the ESS settings name '
                        f'{task.engine} but no server for it, so the tasks cannot be shown to '
                        f'run on this machine, which is the only place a pipe worker can read '
                        f'its payload from. {fallback}')
            return False
        if server.casefold() not in {name.casefold() for name in settings['servers']}:
            logger.info(f'Not using the pipe for {task.engine} jobs: the resolved server '
                        f'{server!r} is not among the configured servers, so it cannot be shown '
                        f'to be this machine. {fallback}')
            return False
        if server.casefold() != 'local':
            logger.info(f'Not using the pipe for {task.engine} jobs: server {server!r} is '
                        f'remote, and the pipe worker reads its job payload from the '
                        f'orchestrator\'s local filesystem. {fallback}')
            return False
        return True

    def _compute_pipe_root(self, run_id: str, tasks: list[TaskSpec]) -> str:
        """
        Compute the pipe_root path under ``calcs/``, following ARC's directory convention.

        Per-species runs: ``calcs/{TSs|Species}/<label>/pipe_<family>_<N>/``
        Cross-species batches: ``calcs/batches/pipe_<run_id>_<N>/``
        The index ``<N>`` auto-increments if a previous run directory exists.
        """
        calcs_dir = os.path.join(self.sched.project_directory, 'calcs')
        owner_keys = {t.owner_key for t in tasks} if tasks else set()
        if len(owner_keys) == 1:
            label = owner_keys.pop()
            species = self.sched.species_dict.get(label)
            if species is not None:
                folder = 'TSs' if species.is_ts else 'Species'
            else:
                folder = 'Species'
            base_dir = os.path.join(calcs_dir, folder, label)
            prefix = f'pipe_{tasks[0].task_family}'
        else:
            base_dir = os.path.join(calcs_dir, 'batches')
            prefix = f'pipe_{run_id}'
        return self._next_indexed_dir(base_dir, prefix)

    @staticmethod
    def _next_indexed_dir(base_dir: str, prefix: str) -> str:
        """Find the next available auto-incremented directory name."""
        if not os.path.isdir(base_dir):
            return os.path.join(base_dir, f'{prefix}_0')
        max_idx = -1
        for entry in os.listdir(base_dir):
            if entry.startswith(prefix + '_') and os.path.isdir(os.path.join(base_dir, entry)):
                suffix = entry[len(prefix) + 1:]
                if suffix.isdigit():
                    max_idx = max(max_idx, int(suffix))
        return os.path.join(base_dir, f'{prefix}_{max_idx + 1}')

    @staticmethod
    def _write_task_summary(pipe: PipeRun) -> None:
        """Write a task_summary.txt mapping each task to its worker and outcome."""
        tasks_dir = os.path.join(pipe.pipe_root, 'tasks')
        if not os.path.isdir(tasks_dir):
            return
        lines = [f'{"Task":<30} {"Worker":<8} {"Status":<20} {"Failure Class"}']
        lines.append('-' * 80)
        for task_id in sorted(os.listdir(tasks_dir)):
            try:
                state = read_task_state(pipe.pipe_root, task_id)
                worker = state.claimed_by or '?'
                status = state.status
                fc = state.failure_class or ''
            except (OSError, ValueError, KeyError):
                worker, status, fc = '?', '?', ''
            lines.append(f'{task_id:<30} {worker:<8} {status:<20} {fc}')
        try:
            with open(os.path.join(pipe.pipe_root, 'task_summary.txt'), 'w') as f:
                f.write('\n'.join(lines) + '\n')
        except OSError as e:
            logger.warning(f'Could not write task_summary.txt for {pipe.run_id}: {e}')

    def submit_pipe_run(self, run_id: str, tasks: list[TaskSpec],
                        cluster_software: str = 'slurm') -> PipeRun:
        """
        Create, stage, and register a new pipe run.

        The pipe_root is placed under ``calcs/`` alongside regular job output,
        with auto-incrementing index to avoid collisions with prior runs.

        Returns:
            PipeRun: The created pipe run.
        """
        pipe_root = self._compute_pipe_root(run_id, tasks)
        pipe = PipeRun(
            project_directory=self.sched.project_directory,
            run_id=run_id,
            tasks=tasks,
            cluster_software=cluster_software,
            max_workers=pipe_settings.get('max_workers', 100),
            max_attempts=max(1, pipe_settings.get('max_attempts', 3)),
            pipe_root=pipe_root,
        )
        pipe.stage()
        try:
            pipe.write_submit_script()
        except NotImplementedError:
            logger.warning(f'Pipe run {run_id}: submit script generation not yet implemented '
                           f'for {cluster_software}. Tasks are staged but must be submitted manually.')
            self.active_pipes[pipe.pipe_root] = pipe
            return pipe
        self.active_pipes[pipe.pipe_root] = pipe
        self._submit(pipe)
        return pipe

    def _submit(self, pipe: PipeRun) -> bool:
        """
        Submit a pipe run's job array and record the job. A failure counts towards handing
        the run to the Scheduler only while the run has no scheduler job.

        Returns:
            bool: Whether the job was submitted.
        """
        submitted = False
        try:
            job_status, job_id = pipe.submit_to_scheduler()
            if job_id and job_status in ('submitted', 'running'):
                pipe.scheduler_job_id = job_id
                pipe.status = PipeRunState.SUBMITTED
                pipe.submitted_at = time.time()
                self.sched.server_job_ids.append(job_id)
                if 'local' not in self.sched.servers:
                    self.sched.servers.append('local')
                self._submit_failures.pop(pipe.pipe_root, None)
                logger.info(f'Pipe run {pipe.run_id} submitted as job {job_id}.')
                submitted = True
            else:
                logger.warning(f'Pipe run {pipe.run_id}: submission returned status={job_status}. '
                               f'Tasks are staged at {pipe.pipe_root}.')
        except Exception as e:
            logger.warning(f'Pipe run {pipe.run_id}: submission failed ({e}). '
                           f'Tasks are staged at {pipe.pipe_root} but not running.')
        if submitted:
            try:
                pipe._save_run_metadata()
            except Exception as e:
                logger.warning(f'Pipe run {pipe.run_id}: submitted as job {pipe.scheduler_job_id}, '
                               f'but its metadata could not be saved ({e}).')
            return True
        if pipe.scheduler_job_id is None:
            count, first = self._submit_failures.get(pipe.pipe_root, (0, time.time()))
            self._submit_failures[pipe.pipe_root] = (count + 1, first)
        return False

    def _hand_to_scheduler(self, pipe_key: str) -> None:
        """
        Hand the PENDING tasks of a run whose job array could not be submitted to the Scheduler
        as individual jobs and mark each handed task CANCELLED. A task the Scheduler did not take
        stays PENDING and the run is kept for another pass, up to ``2 * max_attempts`` passes,
        after which the run is forgotten and marked FAILED. A task handed over is never handed
        again, even if marking it CANCELLED failed.
        """
        pipe = self.active_pipes[pipe_key]
        attempts = self._submit_failures[pipe_key][0]
        handed = self._handed_tasks.setdefault(pipe_key, set())
        pending = []
        for spec in pipe.tasks:
            if spec.task_id in handed or is_stale_ts_task(spec, self.sched.species_dict):
                continue
            try:
                state = read_task_state(pipe.pipe_root, spec.task_id)
            except (FileNotFoundError, ValueError, KeyError):
                logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: could not read state, skipping.')
                continue
            if state.status == TaskState.PENDING.value:
                pending.append((spec, state))
        logger.error(f'Pipe run {pipe.run_id}: the job array was not submitted. '
                     f'Handing {len(pending)} task(s) to the Scheduler as individual jobs.')
        left = len(pending)
        for spec, state in pending:
            try:
                if self._eject_to_scheduler(pipe, spec, state):
                    handed.add(spec.task_id)
                    left -= 1
                    update_task_state(pipe.pipe_root, spec.task_id, TaskState.CANCELLED, ended_at=time.time())
            except Exception as e:
                logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: hand-off to the Scheduler failed: {e}')
        attempts += 1
        max_attempts = max(1, pipe_settings.get('max_attempts', 3))
        if left and attempts < 3 * max_attempts:
            self._submit_failures[pipe_key] = (attempts, self._submit_failures[pipe_key][1])
            return
        for spec, _ in pending:
            if spec.task_id not in handed and spec.task_family == ROTOR_SCAN_1D_TASK_FAMILY:
                self._invalidate_rotor(pipe, spec, 'The scan could not be started as a standalone job')
        self._forget_pipe(pipe_key)
        try:
            pipe.status = PipeRunState.FAILED
            pipe._save_run_metadata()
        except Exception as e:
            logger.debug(f'Pipe run {pipe.run_id}: best-effort FAILED persist failed: {e}')

    def register_pipe_run_from_dir(self, pipe_root: str) -> PipeRun:
        """Reconstruct and register an existing pipe run from disk."""
        pipe = PipeRun.from_dir(pipe_root)
        self.active_pipes[pipe.pipe_root] = pipe
        return pipe

    @staticmethod
    def _is_scheduler_job_alive(pipe: PipeRun,
                                server_job_ids: Optional[List[str]],
                                ) -> bool:
        """
        Check whether a pipe run's scheduler job is still in the cluster queue.

        For PBS/Slurm array jobs the stored ``scheduler_job_id`` is the base
        ID (e.g. ``'4018898[]'`` for PBS, ``'12345'`` for Slurm), while the
        queue lists individual elements (``'4018898[0]'`` for PBS,
        ``'12345_7'`` for Slurm).  We match on the numeric prefix with both
        ``[`` and ``_`` array separators so both formats are recognised.

        A job submitted less than ``SCHEDULER_VISIBILITY_GRACE`` seconds ago is
        taken to be alive, since the queue may not list it yet.

        Returns True (optimistic) when *server_job_ids* is unavailable, or when the pipe runs on a local
        worker pool, whose PID is not a queue job ID.
        """
        if server_job_ids is None or pipe.scheduler_job_id is None or pipe.cluster_software == 'local':
            return True
        base = pipe.scheduler_job_id.rstrip('[]')
        if any(jid == base or jid.startswith(base + '[') or jid.startswith(base + '_') for jid in server_job_ids):
            return True
        return pipe.submitted_at is not None and time.time() - pipe.submitted_at < SCHEDULER_VISIBILITY_GRACE

    def poll_pipes(self, server_job_ids: Optional[List[str]] = None) -> None:
        """
        Reconcile all active pipe runs.

        Detects orphans, schedules retries, resubmits if needed, ingests
        terminal runs, and removes completed/failed runs from the registry.

        Tolerates up to 3 consecutive reconciliation failures per run before
        marking it as FAILED and removing it.

        Args:
            server_job_ids: Job IDs currently present in the cluster queue
                (from ``check_running_jobs_ids``).  Used to detect when a
                pipe's scheduler job has left the queue so that orphaned
                tasks can be cleaned up immediately.
        """
        max_consecutive_failures = 3
        for pipe_key in list(self.active_pipes.keys()):
            pipe = self.active_pipes[pipe_key]
            if pipe_key in self._abandoned_scan_pipes:
                logger.info(f'Pipe run {pipe.run_id}: its rotor scans belong to a previous geometry, '
                            f'removing it from active pipes.')
                self._forget_pipe(pipe_key)
                continue
            if pipe_key in self._submit_failures:
                attempts, first_failure = self._submit_failures[pipe_key]
                max_attempts = max(1, pipe_settings.get('max_attempts', 3))
                elapsed = time.time() - first_failure
                if elapsed < attempts * SUBMIT_FALLBACK_DELAY / max_attempts:
                    continue
                if attempts >= max_attempts:
                    self._hand_to_scheduler(pipe_key)
                    continue
                if not self._submit(pipe):
                    continue
            run_id = pipe.run_id
            job_alive = self._is_scheduler_job_alive(pipe, server_job_ids)
            try:
                counts = pipe.reconcile(scheduler_job_alive=job_alive)
            except Exception:
                n_failures = self._pipe_poll_failures.get(pipe_key, 0) + 1
                self._pipe_poll_failures[pipe_key] = n_failures
                logger.error(f'Pipe run {run_id}: reconciliation failed '
                             f'({n_failures}/{max_consecutive_failures})', exc_info=True)
                if n_failures >= max_consecutive_failures:
                    logger.error(f'Pipe run {run_id}: {max_consecutive_failures} consecutive polling failures. '
                                 f'Marking as FAILED and removing from active pipes.')
                    try:
                        pipe.status = PipeRunState.FAILED
                        pipe._save_run_metadata()
                    except Exception as e:
                        logger.debug(f'Pipe run {run_id}: best-effort FAILED persist failed: {e}')
                    if any(task.task_family == ROTOR_SCAN_1D_TASK_FAMILY for task in pipe.tasks):
                        try:
                            self.ingest_pipe_results(pipe)
                        except Exception as e:
                            logger.error(f'Pipe run {run_id}: could not recover its rotor scans: '
                                         f'{type(e).__name__}: {e}')
                    self._forget_pipe(pipe_key)
                continue
            self._pipe_poll_failures.pop(pipe_key, None)
            summary = ', '.join(f'{state}: {n}' for state, n in sorted(counts.items()) if n > 0)
            if summary != self._last_pipe_summary.get(pipe_key):
                logger.info(f'Pipe run {run_id}: {summary}')
                self._last_pipe_summary[pipe_key] = summary
            if pipe.needs_resubmission:
                logger.info(f'Pipe run {run_id}: resubmitting to pick up retried tasks.')
                self._submit(pipe)
            if pipe.status in (PipeRunState.COMPLETED, PipeRunState.COMPLETED_PARTIAL):
                self.ingest_pipe_results(pipe)
                self._forget_pipe(pipe_key)
            elif pipe.status == PipeRunState.FAILED:
                logger.error(f'Pipe run {run_id} has FAILED status. '
                             f'Ingesting any available results and removing from active pipes.')
                self.ingest_pipe_results(pipe)
                self._forget_pipe(pipe_key)

    def cancel_stale_ts_tasks(self, label: str) -> None:
        """
        Stop the tasks of a TS that were created for a guess it no longer uses.

        Called after the TS' ``chosen_ts`` changed. In every active run, each task of ``label``
        stamped with another guess is moved out of the schedulable states: PENDING, CLAIMED and
        RUNNING become CANCELLED, FAILED_RETRYABLE and ORPHANED become FAILED_TERMINAL so they are
        not retried. COMPLETED, FAILED_ESS, FAILED_TERMINAL and CANCELLED tasks are left as they
        are. Tasks of other owners in the same run are not touched. The job of a RUNNING task is not
        killed and runs to completion. A worker that finishes a cancelled task still writes its
        ``result.json`` and outputs, but finds it no longer owns the task and writes no task state.
        If a task's state keeps changing under the update, three attempts are made and a warning
        is logged.

        Args:
            label (str): The TS label.
        """
        cancel_to = {TaskState.PENDING: TaskState.CANCELLED, TaskState.CLAIMED: TaskState.CANCELLED,
                     TaskState.RUNNING: TaskState.CANCELLED, TaskState.FAILED_RETRYABLE: TaskState.FAILED_TERMINAL,
                     TaskState.ORPHANED: TaskState.FAILED_TERMINAL}
        for pipe in self.active_pipes.values():
            for spec in pipe.tasks:
                if spec.owner_key != label or not is_stale_ts_task(spec, self.sched.species_dict):
                    continue
                for attempt in range(3):
                    try:
                        target = cancel_to.get(TaskState(read_task_state(pipe.pipe_root, spec.task_id).status))
                        if target is None:
                            break
                        update_task_state(pipe.pipe_root, spec.task_id, target, ended_at=time.time())
                        logger.info(f'Pipe run {pipe.run_id}, task {spec.task_id}: {target.value}, '
                                    f'created for an abandoned TS guess of {label}.')
                        break
                    except (FileNotFoundError, KeyError):
                        break
                    except (ValueError, TimeoutError) as e:
                        if attempt == 2:
                            logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: could not cancel the '
                                           f'task of an abandoned TS guess of {label}: {e}')
                        else:
                            logger.debug(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                                         f'state changed while cancelling, re-reading: {e}')

    def _forget_pipe(self, pipe_key: str) -> None:
        """
        Remove a pipe run from the registry together with its poll-failure count and its last
        logged summary.

        Args:
            pipe_key: The run's key in ``active_pipes`` (its ``pipe_root``).
        """
        del self.active_pipes[pipe_key]
        self._submit_failures.pop(pipe_key, None)
        self._handed_tasks.pop(pipe_key, None)
        self._pipe_poll_failures.pop(pipe_key, None)
        self._last_pipe_summary.pop(pipe_key, None)

    def abandon_rotor_scans(self, label: str) -> None:
        """
        Disown the active rotor scan runs of a species whose jobs are being deleted.

        The remaining tasks of such a run are neither ingested nor handed to the Scheduler, and the
        run is removed from ``active_pipes`` on the next poll. Its pending, claimed and running tasks are
        marked CANCELLED on disk, so no worker claims them and, also after a restart, they do not hold
        the rotor. Its queue workers are not deleted: a scan that already runs ends unused.

        Args:
            label (str): The species label.
        """
        for pipe_key, pipe in self.active_pipes.items():
            if pipe_key in self._abandoned_scan_pipes or not any(
                    task.task_family == ROTOR_SCAN_1D_TASK_FAMILY and task.owner_key == label for task in pipe.tasks):
                continue
            self._abandoned_scan_pipes.add(pipe_key)
            for spec in pipe.tasks:
                try:
                    if read_task_state(pipe.pipe_root, spec.task_id).status in UNFINISHED_STATUSES:
                        update_task_state(pipe.pipe_root, spec.task_id, TaskState.CANCELLED, ended_at=time.time())
                except (OSError, ValueError, KeyError) as e:
                    logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: could not cancel the scan: {e}')

    def ingest_pipe_results(self, pipe: PipeRun) -> None:
        """
        Ingest results from a terminal pipe run.

        Dispatches by task_family. One broken task does not abort
        ingestion of remaining tasks. After all per-task ingestion,
        triggers family-specific post-processing (e.g., selecting
        the best conformer and spawning the next job) — but only if
        no tasks were ejected to the Scheduler for troubleshooting.
        Ejected tasks will complete through the Scheduler's normal
        pipeline, and the Scheduler's main loop will trigger the
        next workflow steps when all conformer jobs are done.
        A rotor scan that did not complete for any reason but a
        cancellation is run again once as a standalone job.
        """
        # Write a task summary mapping tasks to workers and outcomes.
        self._write_task_summary(pipe)
        ejected_count = 0
        for spec in pipe.tasks:
            if is_stale_ts_task(spec, self.sched.species_dict):
                logger.info(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                            f'created for an abandoned TS guess of {spec.owner_key}, not ingested.')
                continue
            is_scan = spec.task_family == ROTOR_SCAN_1D_TASK_FAMILY
            if pipe.pipe_root in self._abandoned_scan_pipes:
                logger.info(f'Pipe run {pipe.run_id}: not using the remaining rotor scans, '
                            f'since the jobs of {spec.owner_key} were deleted.')
                break
            try:
                state = read_task_state(pipe.pipe_root, spec.task_id)
            except (OSError, ValueError, KeyError):
                logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                             f'could not read state, skipping.')
                if is_scan:
                    self._log_scan_left_for_restart(pipe, spec, 'its task state could not be read')
                continue
            self._record_pipe_task_cost(pipe=pipe, spec=spec, state=state)
            if state.status == TaskState.COMPLETED.value:
                ingest_completed_task(pipe.run_id, pipe.pipe_root, spec, state,
                                      self.sched.species_dict, self.sched.output)
                if spec.task_family in SPECIES_LEAF_FAMILIES:
                    self._finalize_species_leaf_task(pipe, spec, state)
            elif is_scan and state.status != TaskState.CANCELLED.value:
                self._rerun_scan(pipe, spec, state)
                ejected_count += 1
            elif state.status == TaskState.FAILED_ESS.value or state.failure_class == SCHEDULER_JOB_GONE:
                self._eject_to_scheduler(pipe, spec, state)
                ejected_count += 1
            elif state.status == TaskState.FAILED_TERMINAL.value:
                logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                             f'failed terminally (failure_class={state.failure_class}). '
                             f'Manual troubleshooting required.')
            elif state.status == TaskState.CANCELLED.value:
                logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                               f'was cancelled.')
        if ejected_count > 0:
            logger.info(f'Pipe run {pipe.run_id}: {ejected_count} task(s) ejected to Scheduler '
                        f'for troubleshooting. Deferring post-ingestion workflow.')
        else:
            self._post_ingest_pipe_run(pipe)

    def _record_pipe_task_cost(self, pipe: PipeRun, spec: TaskSpec, state: TaskStateRecord) -> None:
        """
        Record a per-task cost entry for a terminal pipe task, matching the shape of
        ``Scheduler._record_completed_job`` records so the output.yml cost metrics
        aggregate pipe tasks and Scheduler jobs uniformly.

        Timing covers the task's last attempt (``started_at``..``ended_at`` from the
        task state); tasks that never ran are counted with a missing run time rather
        than dropped. Ingestion may be re-entered for a pipe run after a restart, so
        records are deduplicated by job name.

        Args:
            pipe (PipeRun): The pipe run being ingested.
            spec (TaskSpec): The task's specification (engine, cores, family, owner).
            state (TaskStateRecord): The task's terminal state record.
        """
        terminal_statuses = (TaskState.COMPLETED.value, TaskState.FAILED_ESS.value,
                             TaskState.FAILED_TERMINAL.value, TaskState.CANCELLED.value)
        if state.status not in terminal_statuses:
            return
        records = getattr(self.sched, 'completed_job_records', None)
        if records is None:
            return
        job_name = f'pipe_{pipe.run_id}/{spec.task_id}'
        if any(record.get('job_name') == job_name for record in records):
            return
        run_time_sec = state.ended_at - state.started_at \
            if state.started_at is not None and state.ended_at is not None else None
        records.append({
            'job_name': job_name,
            'label': spec.owner_key,
            'job_type': spec.task_family,
            'job_adapter': spec.engine,
            'server': 'pipe',
            'cpu_cores': spec.required_cores,
            'run_time_sec': run_time_sec,
            'job_status': state.status,
        })

    def _finalize_species_leaf_task(self, pipe: PipeRun, spec: TaskSpec, state: TaskStateRecord) -> None:
        """
        Run the Scheduler's post-job checks for a completed ``species_sp`` / ``species_freq`` /
        ``rotor_scan_1d`` task.

        Per-task ingestion records the parsed results, but the ``output[label]['job_types']``
        success flags are owned by the Scheduler's post-job logic, which also performs the QA that
        those flags stand for and produces the artifacts that other parts of ARC then read: for a
        freq job the imaginary-frequency check (exactly zero for a stable species, exactly one for
        a TS), ``species.freqs``, the ``freq.out`` copy in the species output folder, the
        polarizability and the TS normal mode displacement check; for an sp job the T1 diagnostic,
        the solvation-scheme follow-ups and the reaction-E0 check. Routing piped tasks through the
        same methods keeps piped and individually submitted jobs judged identically and equally
        well equipped, instead of duplicating any of it here where the two could drift apart.

        This runs per task rather than in ``_post_ingest_pipe_run`` because a cross-species batch
        carries one species per task, and because ``_post_ingest_pipe_run`` is skipped entirely
        when any sibling task is ejected for troubleshooting.

        A task can reach ``COMPLETED`` and still hold a non-converged ESS output, so the same
        convergence gate the ingestion helpers apply is repeated here before any success flag
        can be set.

        A rotor scan goes through ``Scheduler.check_scan_job()``, which judges the rotor and spawns
        any troubleshooting as a standalone job. A scan without a converged output is run again as a
        standalone job. A rotor whose scan raised before it was judged is invalidated.

        Args:
            pipe (PipeRun): The owning pipe run.
            spec (TaskSpec): The completed task's specification.
            state (TaskStateRecord): The completed task's state record.
        """
        label = spec.owner_key
        if not label or label not in self.sched.species_dict:
            logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                           f'species "{label}" not in species_dict, not finalizing.')
            return
        is_scan = spec.task_family == ROTOR_SCAN_1D_TASK_FAMILY
        rotor = self._get_scanned_rotor(pipe, spec) if is_scan else None
        if is_scan and rotor is None:
            return
        output_file = self._find_converged_output(pipe, spec, state)
        if output_file is None:
            if is_scan:
                self._rerun_scan(pipe, spec, state)
            return
        attempt_dir = get_task_attempt_dir(pipe.pipe_root, spec.task_id, state.attempt_index)
        input_options = task_input_options(attempt_dir, label)
        try:
            level = Level(repr=spec.level) if spec.level else None
            if spec.task_family == 'species_sp':
                self.sched.post_sp_actions(label=label, sp_path=output_file, level=level,
                                           input_options=input_options)
            elif spec.task_family == 'species_freq':
                vibfreqs = parser.parse_frequencies(log_file_path=str(output_file))
                self.sched.post_freq_actions(label=label,
                                             job=PipedJobView(output_file, level, {label: input_options}),
                                             vibfreqs=vibfreqs)
            elif is_scan:
                self.sched.check_scan_job(label=label,
                                          job=PipedJobView(output_file, level, {label: input_options}, spec=spec,
                                                           is_ts=self.sched.species_dict[label].is_ts))
        except Exception as e:
            logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                         f'could not finalize {spec.task_family} for {label}: {type(e).__name__}: {e}')
            if is_scan and rotor['scan_path'] != output_file and pipe.pipe_root not in self._abandoned_scan_pipes:
                rotor['scan_path'] = output_file
                self._invalidate_rotor(pipe, spec, f'Could not process the scan ({type(e).__name__}: {e})')

    def _get_scanned_rotor(self, pipe: PipeRun, spec: TaskSpec) -> dict | None:
        """
        Get the ``rotors_dict`` entry that a ``rotor_scan_1d`` task scans.

        Args:
            pipe (PipeRun): The owning pipe run.
            spec (TaskSpec): The task's specification.

        Returns:
            dict | None: The rotor, or ``None`` (logged) if the species does not have it.
        """
        rotor_index = (spec.ingestion_metadata or dict()).get('rotor_index')
        species = self.sched.species_dict.get(spec.owner_key)
        rotor = (getattr(species, 'rotors_dict', None) or dict()).get(rotor_index)
        if rotor is None:
            logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: rotor_index={rotor_index} '
                           f'not found in the rotors_dict of species "{spec.owner_key}", skipping.')
        return rotor

    def _invalidate_rotor(self, pipe: PipeRun, spec: TaskSpec, reason: str) -> None:
        """
        Mark the rotor of a ``rotor_scan_1d`` task as unsuccessful.

        Args:
            pipe (PipeRun): The owning pipe run.
            spec (TaskSpec): The task's specification.
            reason (str): The reason to add to the rotor's ``invalidation_reason``.
        """
        rotor = self._get_scanned_rotor(pipe, spec)
        if rotor is not None:
            logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: not using the rotor: {reason}.')
            rotor['success'] = False
            rotor['invalidation_reason'] += f'{reason}; '

    def _rerun_scan(self, pipe: PipeRun, spec: TaskSpec, state: TaskStateRecord) -> None:
        """
        Run the scan of a ``rotor_scan_1d`` task again as a standalone job.

        An unfinished task is first marked CANCELLED, which fails while a worker holds it under a live
        lease. If it fails, no job is started: the scan is used if it completed in the meantime, and
        otherwise the rotor is left as it is for a restart.
        If the standalone job could not be started, the rotor is invalidated.

        Args:
            pipe (PipeRun): The owning pipe run.
            spec (TaskSpec): The task's specification.
            state (TaskStateRecord): The task's state record.
        """
        if self._get_scanned_rotor(pipe, spec) is None:
            return
        if state.status in UNFINISHED_STATUSES:
            now = time.time()
            try:
                update_task_state(pipe.pipe_root, spec.task_id, TaskState.CANCELLED, ended_at=now,
                                  lease_expired_before=None if state.status == TaskState.PENDING.value else now)
            except (OSError, ValueError, KeyError) as e:
                try:
                    state = read_task_state(pipe.pipe_root, spec.task_id)
                except (OSError, ValueError, KeyError) as read_error:
                    logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: could not read state: {read_error}')
                if state.status == TaskState.COMPLETED.value:
                    self._finalize_species_leaf_task(pipe, spec, state)
                else:
                    self._log_scan_left_for_restart(pipe, spec, f'its task could not be cancelled ({e})')
                return
        if not self._eject_to_scheduler(pipe, spec, state):
            self._invalidate_rotor(pipe, spec, 'The scan could not be started as a standalone job')

    def _log_scan_left_for_restart(self, pipe: PipeRun, spec: TaskSpec, reason: str) -> None:
        """
        Log that the rotor of a ``rotor_scan_1d`` task has no result and is left for a restart.

        Args:
            pipe (PipeRun): The owning pipe run.
            spec (TaskSpec): The task's specification.
            reason (str): Why the scan was neither used nor run again.
        """
        rotor = self._get_scanned_rotor(pipe, spec)
        if rotor is not None:
            logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: the scan of rotor {rotor.get("pivots")} of '
                         f'{spec.owner_key} was neither used nor run again, since {reason}. '
                         f'A restart will pick it up once no worker holds it.')

    @staticmethod
    def _find_converged_output(pipe: PipeRun, spec: TaskSpec, state: TaskStateRecord) -> str | None:
        """
        Get the output file of a completed task if its ESS job converged.

        Args:
            pipe (PipeRun): The owning pipe run.
            spec (TaskSpec): The completed task's specification.
            state (TaskStateRecord): The completed task's state record.

        Returns:
            str | None: The output file path, or ``None`` (logged) if it is missing or did not converge.
        """
        label = spec.owner_key
        attempt_dir = get_task_attempt_dir(pipe.pipe_root, spec.task_id, state.attempt_index)
        try:
            output_file = find_output_file(attempt_dir, spec.engine, spec.task_id)
        except Exception as e:
            logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                         f'output lookup failed while finalizing: {type(e).__name__}: {e}')
            return None
        if output_file is None:
            logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                           f'no output file found, not finalizing {spec.task_family} for {label}.')
            return None
        return output_file if check_ess_convergence(pipe.run_id, spec, output_file, label) else None

    def _post_ingest_pipe_run(self, pipe: PipeRun) -> None:
        """
        Trigger family-specific post-processing after all tasks in a pipe run
        have been individually ingested.

        Families requiring post-processing:
          - ts_opt: determine best TS conformer, then run opt job
          - conf_opt: determine most stable conformer, then run opt job
          - conf_sp: determine most stable conformer (sp_flag), then run opt job

        Other families (species_sp, species_freq, irc, rotor_scan_1d) are
        leaf jobs with no batch-level post-processing. The species_sp,
        species_freq and rotor_scan_1d families are finalized per task instead, in
        ``_finalize_species_leaf_task``.
        """
        if not pipe.tasks:
            return
        task_family = pipe.tasks[0].task_family
        label = pipe.tasks[0].owner_key
        if not label or label not in self.sched.species_dict:
            return
        if task_family == 'ts_opt':
            self._post_ingest_ts_opt(label)
        elif task_family == 'conf_opt':
            self._post_ingest_conf_opt(label)
        elif task_family == 'conf_sp':
            self._post_ingest_conf_sp(label)

    def _post_ingest_ts_opt(self, label: str) -> None:
        """After all TS opt tasks, pick the best conformer and run proper opt."""
        ts_species = self.sched.species_dict[label]
        if not ts_species.is_ts:
            logger.warning(f'_post_ingest_ts_opt called for non-TS species {label}, skipping.')
            return
        if all(tsg.energy is None for tsg in ts_species.ts_guesses):
            logger.error(f'No ts_opt task converged for TS {label}.')
            return
        logger.info(f'\nConformer jobs for {label} successfully terminated (pipe mode).\n')
        try:
            self.sched.determine_most_likely_ts_conformer(label)
        except Exception:
            logger.error(f'Failed to determine most likely TS conformer for {label}.', exc_info=True)
            return
        if ts_species.initial_xyz is not None:
            if not self.sched.composite_method:
                self.sched.run_opt_job(label, fine=self.sched.fine_only)
            else:
                self.sched.run_composite_job(label)

    def _post_ingest_conf_opt(self, label: str) -> None:
        """After all conformer opt tasks, pick the best conformer and run opt."""
        logger.info(f'\nConformer opt jobs for {label} successfully terminated (pipe mode).\n')
        try:
            if self.sched.species_dict[label].is_ts:
                self.sched.determine_most_likely_ts_conformer(label)
            else:
                self.sched.determine_most_stable_conformer(label, sp_flag=False)
        except Exception:
            logger.error(f'Failed to determine most stable conformer for {label}.', exc_info=True)
            return
        if self.sched.species_dict[label].initial_xyz is not None:
            if not self.sched.composite_method:
                self.sched.run_opt_job(label, fine=self.sched.fine_only)
            else:
                self.sched.run_composite_job(label)

    def _post_ingest_conf_sp(self, label: str) -> None:
        """After all conformer SP tasks, pick the best conformer and run opt."""
        logger.info(f'\nConformer SP jobs for {label} successfully terminated (pipe mode).\n')
        try:
            self.sched.determine_most_stable_conformer(label, sp_flag=True)
        except Exception:
            logger.error(f'Failed to determine most stable conformer for {label}.', exc_info=True)
            return
        if self.sched.species_dict[label].initial_xyz is not None:
            if not self.sched.composite_method:
                self.sched.run_opt_job(label, fine=self.sched.fine_only)
            else:
                self.sched.run_composite_job(label)

    def _read_task_parser_summary(self, pipe_root: str, task_id: str, attempt_index: int) -> Dict:
        """Read parser_summary from a worker-written result.json for a failed task attempt."""
        result_path = os.path.join(get_task_attempt_dir(pipe_root, task_id, attempt_index), 'result.json')
        if not os.path.isfile(result_path):
            return {}
        try:
            with open(result_path, 'r') as f:
                result_data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}
        parser_summary = result_data.get('parser_summary')
        return parser_summary if isinstance(parser_summary, dict) else {}

    def _eject_to_scheduler(self, pipe: 'PipeRun', spec: TaskSpec,
                            state: 'TaskStateRecord') -> bool:
        """
        Eject a failed pipe task to the Scheduler as an individual job.

        Translates the TaskSpec back into a ``Scheduler.run_job()`` call so that
        the Scheduler's existing ``troubleshoot_ess()`` pipeline handles it.

        Returns:
            bool: Whether the Scheduler owns the task, i.e. ``run_job()`` returned or the job
                  was registered in ``running_jobs`` before it raised.
        """
        label = spec.owner_key
        if label not in self.sched.species_dict:
            logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                           f'species "{label}" not in species_dict, cannot eject.')
            return False
        # Map task_family to the Scheduler's job_type. Note: ts_opt pipe tasks
        # are TS conformer optimizations (at the guess level), not proper-level
        # optimizations. The Scheduler uses 'conf_opt' for these, not 'opt'.
        family_to_sched_job_type = {
            'ts_opt': 'conf_opt',
            'conf_opt': 'conf_opt',
            'conf_sp': 'conf_sp',
            'species_sp': 'sp',
            'species_freq': 'freq',
            'irc': 'irc',
            'rotor_scan_1d': 'scan',
        }
        job_type = family_to_sched_job_type.get(spec.task_family)
        if job_type is None:
            logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                           f'unknown task_family "{spec.task_family}", cannot eject.')
            return False
        payload = spec.input_payload or {}
        meta = spec.ingestion_metadata or {}
        parser_summary = self._read_task_parser_summary(pipe.pipe_root, spec.task_id, state.attempt_index)
        kwargs = {
            'job_type': job_type,
            'label': label,
            'level_of_theory': spec.level,
            'job_adapter': spec.engine,
            'xyz': payload.get('xyz'),
            'conformer': meta.get('conformer_index'),
            'cpu_cores': spec.required_cores,
            'memory': spec.required_memory_mb / 1024.0,
        }
        if spec.task_family == 'irc':
            kwargs['irc_direction'] = meta.get('irc_direction')
        elif spec.task_family == 'rotor_scan_1d':
            kwargs['rotor_index'] = meta.get('rotor_index')
            kwargs['torsions'] = payload.get('torsions')
        owned = len(self.sched.running_jobs.get(label, []))
        try:
            if parser_summary:
                job = job_factory(
                    job_adapter=spec.engine,
                    project=self.sched.project,
                    project_directory=self.sched.project_directory,
                    job_type=job_type,
                    level=Level(repr=spec.level),
                    ess_settings=self.sched.ess_settings,
                    species=[self.sched.species_dict[label]],
                    xyz=payload.get('xyz'),
                    conformer=meta.get('conformer_index'),
                    cpu_cores=spec.required_cores,
                    job_memory_gb=spec.required_memory_mb / 1024.0,
                    ess_trsh_methods=list(),
                    execution_type='queue',
                    irc_direction=meta.get('irc_direction'),
                    rotor_index=meta.get('rotor_index'),
                    torsions=payload.get('torsions'),
                    args=spec.args,
                    testing=getattr(self.sched, 'testing', False),
                )
                parser_summary.setdefault('status', 'errored')
                parser_summary.setdefault('keywords', list())
                parser_summary.setdefault('error', '')
                parser_summary.setdefault('line', '')
                job.job_status = ['done', parser_summary]
                logger.info(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                            f'ejecting to Scheduler for immediate troubleshooting as individual '
                            f'{job_type} job for {label}.')
                self.sched.troubleshoot_ess(
                    label=label,
                    job=job,
                    level_of_theory=Level(repr=spec.level),
                    conformer=meta.get('conformer_index'),
                )
            else:
                logger.info(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                            f'ejecting to Scheduler as individual {job_type} job for {label}.')
                self.sched.run_job(**kwargs)
        except Exception:
            logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                         f'failed to eject to Scheduler.', exc_info=True)
            return len(self.sched.running_jobs.get(label, [])) > owned
        return True
