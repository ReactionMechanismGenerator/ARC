"""
Pipe run lifecycle coordinator.

Manages the active pipe run registry, eligibility checks, submission,
reconstruction, polling, resubmission, and ingestion dispatch.

This module owns the lifecycle of pipe runs once they are created.
Family-specific task planning lives in ``pipe_planner.py``.
"""

import os
import time
from typing import TYPE_CHECKING

import arc.parser.parser as parser
from arc.common import get_logger
from arc.imports import settings
from arc.job.adapters.common import resolve_job_server
from arc.level import Level

from arc.job.pipe.pipe_run import (
    PipeRun, check_ess_convergence, find_output_file, get_task_attempt_dir,
    ingest_completed_task,
)
from arc.job.pipe.pipe_state import (
    TASK_FAMILY_TO_JOB_TYPE, PipeRunState, TaskState, TaskSpec,
    TaskStateRecord, read_task_state, update_task_state,
)

if TYPE_CHECKING:
    from arc.scheduler import Scheduler

logger = get_logger()

pipe_settings = settings['pipe_settings']

SPECIES_LEAF_FAMILIES = ('species_sp', 'species_freq')
CONFORMER_FAMILIES = ('conf_opt', 'conf_sp')
SUBMIT_FALLBACK_DELAY = 600


class PipedJobView:
    """
    A minimal job-like view of a completed pipe task.

    ``Scheduler.post_freq_actions()`` and the checks it calls read only
    ``local_path_to_output_file`` from the job they are handed, so a piped task can be validated
    by the very same code path as an individually submitted job without materializing a full
    ``JobAdapter``. ``level`` and ``job_status`` are provided so the view stays usable if those
    checks grow to consult them. Job-resubmitting troubleshooting is not reachable through this
    view, which is why ``post_freq_actions()`` and not ``check_freq_job()`` is the shared entry
    point: the former is the whole success path, the latter also owns the failure path.

    Args:
        output_file (str): Path to the task's canonical output file.
        level (Level, optional): The level of theory the task ran at.
    """

    def __init__(self, output_file: str, level: Level | None = None):
        self.local_path_to_output_file = output_file
        self.level = level
        self.job_status = ['done', {'status': 'done'}]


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
            except (FileNotFoundError, ValueError, KeyError):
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
        again, even if marking it CANCELLED failed. The entry of a conformer whose task was not handed
        is cleared, and if no conformer task was handed, no job is left to end the species, so the
        post-ingestion step does.
        """
        pipe = self.active_pipes[pipe_key]
        attempts = self._submit_failures[pipe_key][0]
        handed = self._handed_tasks.setdefault(pipe_key, set())
        pending = []
        for spec in pipe.tasks:
            if spec.task_id in handed:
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
                owned = self._eject_to_scheduler(pipe, spec, state)
                if owned:
                    handed.add(spec.task_id)
                if owned is not False:
                    left -= 1
                    update_task_state(pipe.pipe_root, spec.task_id, TaskState.CANCELLED, ended_at=time.time())
            except Exception as e:
                logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: hand-off to the Scheduler failed: {e}')
        attempts += 1
        max_attempts = max(1, pipe_settings.get('max_attempts', 3))
        if left and attempts < 3 * max_attempts:
            self._submit_failures[pipe_key] = (attempts, self._submit_failures[pipe_key][1])
            return
        self._forget_pipe(pipe_key)
        try:
            pipe.status = PipeRunState.FAILED
            pipe._save_run_metadata()
        except Exception as e:
            logger.debug(f'Pipe run {pipe.run_id}: best-effort FAILED persist failed: {e}')
        for spec in pipe.tasks:
            if spec.task_id not in handed:
                self._clear_conformer_entry(pipe, spec, no_answer=spec.task_family != 'conf_sp' or
                    self.sched.may_run_conformer_sp(spec.owner_key, spec.ingestion_metadata['conformer_index'], check_busy=False))
        if not handed and pipe.tasks[0].task_family in CONFORMER_FAMILIES:
            self._post_ingest_pipe_run(pipe)
        elif pipe.tasks[0].owner_key in self.sched._conformers_without_answer:
            self.sched.report_conformers_without_answer(pipe.tasks[0].owner_key)

    def register_pipe_run_from_dir(self, pipe_root: str) -> PipeRun:
        """Reconstruct and register an existing pipe run from disk."""
        pipe = PipeRun.from_dir(pipe_root)
        self.active_pipes[pipe.pipe_root] = pipe
        return pipe

    def poll_pipes(self) -> None:
        """
        Reconcile all active pipe runs.

        Detects orphans, schedules retries, resubmits if needed, ingests
        terminal runs, and removes completed/failed runs from the registry.

        Tolerates up to 3 consecutive reconciliation failures per run before
        marking it as FAILED and removing it. A run that the ingestion of another run emptied is skipped.
        """
        max_consecutive_failures = 3
        for pipe_key in list(self.active_pipes.keys()):
            if pipe_key not in self.active_pipes:
                continue
            pipe = self.active_pipes[pipe_key]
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
            try:
                counts = pipe.reconcile()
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
                    self._forget_pipe(pipe_key)
                    for spec in pipe.tasks:
                        self._clear_conformer_entry(pipe, spec, no_answer=True)
                    if pipe.tasks[0].task_family in CONFORMER_FAMILIES:
                        logger.error(f'Species {pipe.tasks[0].owner_key}: its conformer run was lost; '
                                     f'no conformer is selected.')
                    if pipe.tasks[0].owner_key in self.sched._conformers_without_answer:
                        self.sched.report_conformers_without_answer(pipe.tasks[0].owner_key)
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

    def _forget_pipe(self, pipe_key: str) -> None:
        """
        Remove a pipe run from the registry together with its poll-failure count and its last
        logged summary. A run that is already forgotten is accepted.

        Args:
            pipe_key: The run's key in ``active_pipes`` (its ``pipe_root``).
        """
        self.active_pipes.pop(pipe_key, None)
        self._submit_failures.pop(pipe_key, None)
        self._handed_tasks.pop(pipe_key, None)
        self._pipe_poll_failures.pop(pipe_key, None)
        self._last_pipe_summary.pop(pipe_key, None)

    def drop_species_tasks(self, label: str) -> None:
        """
        Take the tasks of a species whose jobs are deleted out of every active run, so that no result of them is read.
        The job array and the state files are left as they are. A run with no task left is forgotten.

        Args:
            label (str): The species label.
        """
        for pipe_key, pipe in list(self.active_pipes.items()):
            kept = [spec for spec in pipe.tasks if spec.owner_key != label]
            if len(kept) == len(pipe.tasks):
                continue
            logger.warning(f'Pipe run {pipe.run_id} (job {pipe.scheduler_job_id}): not taking the results of '
                           f'{len(pipe.tasks) - len(kept)} task(s) of {label}, whose jobs were deleted.')
            pipe.tasks = kept
            if not kept:
                self._forget_pipe(pipe_key)

    def _clear_conformer_entry(self, pipe: PipeRun, spec: TaskSpec, no_answer: bool = False) -> None:
        """
        Clear the energy of the conformer of a conf_opt or conf_sp task that ended with no value, as a failed single
        job does. The expected energy of a conf_sp is not the failed task's, and it is kept.

        Args:
            pipe (PipeRun): The owning pipe run.
            spec (TaskSpec): The task's specification.
            no_answer (bool, optional): ``True``, which blocks the selection, if the task was given up and not handed over,
                its state or its run could not be read, or it did not end. ``False`` if it failed for good, gave no output
                or did not converge, its hand-over from FAILED_ESS was refused, or it is not owed: these have an answer.
        """
        species, i = self.sched.species_dict.get(spec.owner_key), (spec.ingestion_metadata or {}).get('conformer_index')
        if spec.task_family not in CONFORMER_FAMILIES or species is None or i is None or spec.task_family == 'conf_sp' \
                and species.conformer_records[i:i + 1] == [self.sched.expected_energy(spec.owner_key)]:
            return
        species.set_conformer_energy(i, None)
        if no_answer:
            self.sched._conformers_without_answer.setdefault(spec.owner_key, set()).add(i)
        logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: {spec.owner_key} conformer {i} is not part of '
                       f'the selection because its {spec.task_family} task gave no {"answer" if no_answer else "result"}.')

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
        A task is skipped if an earlier task of the run led to the deletion of the jobs of its species. The conformer
        of a CANCELLED task is not cleared: ``_hand_to_scheduler()`` cancelled the task, so a single job owns it.
        """
        # Write a task summary mapping tasks to workers and outcomes.
        self._write_task_summary(pipe)
        ejected_count = 0
        for spec in pipe.tasks:
            if spec not in pipe.tasks:
                continue
            try:
                state = read_task_state(pipe.pipe_root, spec.task_id)
            except (FileNotFoundError, ValueError, KeyError):
                logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                             f'could not read state, skipping.')
                self._clear_conformer_entry(pipe, spec, no_answer=True)
                continue
            if state.status == TaskState.COMPLETED.value:
                ingest_completed_task(pipe.run_id, pipe.pipe_root, spec, state,
                                      self.sched.species_dict, self.sched.output)
                if spec.task_family in SPECIES_LEAF_FAMILIES:
                    self._finalize_species_leaf_task(pipe, spec, state)
            elif state.status == TaskState.FAILED_ESS.value:
                if self._eject_to_scheduler(pipe, spec, state):
                    ejected_count += 1
                else:
                    self._clear_conformer_entry(pipe, spec)
            elif state.status == TaskState.FAILED_TERMINAL.value:
                logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                             f'failed terminally (failure_class={state.failure_class}). '
                             f'Manual troubleshooting required.')
                self._clear_conformer_entry(pipe, spec)
            elif state.status == TaskState.CANCELLED.value:
                logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                               f'was cancelled.')
            else:
                logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: did not end (status={state.status}).')
                self._clear_conformer_entry(pipe, spec, no_answer=True)
        if ejected_count > 0:
            logger.info(f'Pipe run {pipe.run_id}: {ejected_count} task(s) ejected to Scheduler '
                        f'for troubleshooting. Deferring post-ingestion workflow.')
        else:
            self._post_ingest_pipe_run(pipe)

    def _finalize_species_leaf_task(self, pipe: PipeRun, spec: TaskSpec, state: TaskStateRecord) -> None:
        """
        Run the Scheduler's post-job checks for a completed ``species_sp`` / ``species_freq`` task.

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
        attempt_dir = get_task_attempt_dir(pipe.pipe_root, spec.task_id, state.attempt_index)
        try:
            output_file = find_output_file(attempt_dir, spec.engine, spec.task_id)
        except Exception as e:
            logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                         f'output lookup failed while finalizing: {type(e).__name__}: {e}')
            return
        if output_file is None:
            logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                           f'no output file found, not finalizing {spec.task_family} for {label}.')
            return
        if not check_ess_convergence(pipe.run_id, spec, output_file, label):
            return
        level = Level(repr=spec.level) if spec.level else None
        try:
            if spec.task_family == 'species_sp':
                self.sched.post_sp_actions(label=label, sp_path=output_file, level=level)
            elif spec.task_family == 'species_freq':
                vibfreqs = parser.parse_frequencies(log_file_path=str(output_file))
                self.sched.post_freq_actions(label=label,
                                             job=PipedJobView(output_file, level),
                                             vibfreqs=vibfreqs)
        except Exception as e:
            logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                         f'could not finalize {spec.task_family} for {label}: {type(e).__name__}: {e}')

    def _post_ingest_pipe_run(self, pipe: PipeRun) -> None:
        """
        Trigger family-specific post-processing after all tasks in a pipe run
        have been individually ingested.

        Families requiring post-processing:
          - ts_opt: determine best TS conformer, then run opt job
          - conf_opt: determine most stable conformer, then run opt job
          - conf_sp: determine most stable conformer (sp_flag), then run opt job

        Other families (species_sp, species_freq, irc, rotor_scan_1d) are
        leaf jobs with no batch-level post-processing. The species_sp and
        species_freq families are finalized per task instead, in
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
        """After all conformer opt tasks, queue the conf_sp jobs, if any, or pick the best conformer and run opt."""
        logger.info(f'\nConformer opt jobs for {label} successfully terminated (pipe mode).\n')
        species = self.sched.species_dict[label]
        is_ts = species.is_ts
        owed_conf_sp = {i for i in range(len(species.conformers)) if self.sched.may_run_conformer_sp(label, i)}
        if owed_conf_sp:
            self.sched._pending_pipe_conf_sp.setdefault(label, set()).update(owed_conf_sp)
            return
        try:
            if is_ts:
                self.sched.determine_most_likely_ts_conformer(label)
            elif not self.sched.conformer_is_busy(label):
                self.sched.determine_most_stable_conformer(label, sp_flag=False)
        except Exception:
            logger.error(f'Failed to determine most stable conformer for {label}.', exc_info=True)
            return
        if self.sched.species_dict[label].initial_xyz is not None \
                and (is_ts or self.sched.may_select_conformer(label)):
            if not self.sched.composite_method:
                self.sched.run_opt_job(label, fine=self.sched.fine_only)
            else:
                self.sched.run_composite_job(label)

    def _post_ingest_conf_sp(self, label: str) -> None:
        """After all conformer SP tasks, pick the best conformer and run opt."""
        logger.info(f'\nConformer SP jobs for {label} successfully terminated (pipe mode).\n')
        if self.sched.conformer_is_busy(label):
            return
        try:
            self.sched.determine_most_stable_conformer(label, sp_flag=True)
        except Exception:
            logger.error(f'Failed to determine most stable conformer for {label}.', exc_info=True)
            return
        if self.sched.species_dict[label].initial_xyz is not None and self.sched.may_select_conformer(label):
            if not self.sched.composite_method:
                self.sched.run_opt_job(label, fine=self.sched.fine_only)
            else:
                self.sched.run_composite_job(label)

    def _eject_to_scheduler(self, pipe: 'PipeRun', spec: TaskSpec,
                            state: 'TaskStateRecord') -> bool | None:
        """
        Eject a failed pipe task to the Scheduler as an individual job.

        Translates the TaskSpec back into a ``Scheduler.run_job()`` call so that
        the Scheduler's existing ``troubleshoot_ess()`` pipeline handles it.

        Returns:
            bool | None: Whether the Scheduler owns the task, i.e. ``run_job()`` returned or the job
                         was registered in ``running_jobs`` before it raised. ``None`` if no job is needed.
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
        if job_type == 'conf_sp' \
                and not self.sched.may_run_conformer_sp(label, meta.get('conformer_index'), check_busy=False):
            logger.warning(f'Pipe run {pipe.run_id}, task {spec.task_id}: not running it as an individual job, '
                           f'the conformer is not owed a single point.')
            return None
        kwargs = {
            'job_type': job_type,
            'label': label,
            'level_of_theory': spec.level,
            'job_adapter': spec.engine,
            'xyz': payload.get('xyz'),
            'conformer': meta.get('conformer_index'),
        }
        if spec.task_family == 'irc':
            kwargs['irc_direction'] = meta.get('irc_direction')
        elif spec.task_family == 'rotor_scan_1d':
            kwargs['rotor_index'] = meta.get('rotor_index')
            kwargs['torsions'] = payload.get('torsions')
        owned = len(self.sched.running_jobs.get(label, []))
        try:
            logger.info(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                        f'ejecting to Scheduler as individual {job_type} job for {label}.')
            self.sched.run_job(**kwargs)
        except Exception:
            logger.error(f'Pipe run {pipe.run_id}, task {spec.task_id}: '
                         f'failed to eject to Scheduler.', exc_info=True)
            return len(self.sched.running_jobs.get(label, [])) > owned
        return True
