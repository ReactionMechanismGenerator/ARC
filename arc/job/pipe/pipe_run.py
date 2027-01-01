"""
A module for the PipeRun orchestrator, task-spec routing, and result ingestion.

Contains:
  - ``PipeRun``: manages the lifecycle of a pipe run (staging, submit-script
    generation, reconciliation with orphan detection and retry scheduling).
  - Ingestion helpers: dispatch completed pipe task results back into ARC's
    species/output state by task family.
  - Routing helpers: build ``TaskSpec`` objects and decide whether to submit
    a pipe run for various task families.

All QA, troubleshooting, and downstream branching remain in mother ARC.
"""

import json
import os
import shlex
import stat
import subprocess
import sys
import time

try:
    import psutil
except ImportError:
    psutil = None

import arc.parser.parser as parser
from arc.common import ARC_PATH, get_logger
from arc.imports import pipe_submit, settings

from arc.job.local import SUBMISSION_CAP_REACHED
from arc.job.pipe.queue_limit import discover_job_allowance, next_array_size
from arc.job.ssh import SUBMISSION_CAP_WAIT_SECONDS
from arc.job.input_options import set_recorded_input_options
from arc.level import (Level, append_irc_log_entry, set_recorded_irc_level, set_recorded_irc_log_level,
                       set_recorded_level)
from arc.species.species import CONFORMER_ENERGY_KIND_ELECTRONIC

from arc.job.local import SUBMISSION_CAP_REACHED
from arc.job.pipe.queue_limit import discover_job_allowance, next_array_size
from arc.job.ssh import SUBMISSION_CAP_WAIT_SECONDS
from arc.job.pipe.pipe_state import (
    PipeRunState,
    ROTOR_SCAN_1D_TASK_FAMILY,
    TASK_FAMILY_TO_JOB_TYPE,
    TaskState,
    TaskSpec,
    get_task_attempt_dir,
    initialize_task,
    read_task_state,
    update_task_state,
)

logger = get_logger()

_warned_template_keys = set()

RESUBMIT_GRACE = 120  # seconds – grace period after resubmission before flagging again
SCHEDULER_VISIBILITY_GRACE = 60
SCHEDULER_JOB_GONE = 'scheduler_job_gone'
TS_GUESS_KEY = 'ts_guess'

pipe_settings = settings['pipe_settings']
default_job_settings = settings['default_job_settings']
servers_dict = settings['servers']


class PipeRun:
    """
    Orchestrator for a pipe run.

    Args:
        project_directory (str): Path to the ARC project directory.
        run_id (str): Unique identifier for this pipe run.
        tasks (list[TaskSpec]): Task specifications to execute.
        cluster_software (str): Cluster scheduler type.
        max_workers (int): Maximum number of concurrent array workers.
        array_size (int, optional): The number of array workers the run was last submitted with, which is
                                    smaller than the number of tasks when the queue's per-user job limit
                                    forced a smaller array. Workers claim tasks until none remain, so a
                                    smaller array still completes every task.
        max_attempts (int): Maximum retry attempts per task.
    """

    def __init__(self,
                 project_directory: str,
                 run_id: str,
                 tasks: list[TaskSpec],
                 cluster_software: str,
                 max_workers: int = 100,
                 max_attempts: int = 3,
                 pipe_root: str | None = None,
                 array_size: int | None = None,
                 ):
        self.project_directory = project_directory
        self.run_id = run_id
        self.tasks = tasks
        self.cluster_software = cluster_software
        self.max_workers = max_workers
        self.array_size = array_size
        self.max_attempts = max_attempts
        self.pipe_root = pipe_root if pipe_root is not None \
            else os.path.join(project_directory, 'calcs', 'pipe_' + run_id)
        self.status = PipeRunState.CREATED
        self.created_at = time.time()
        self.submitted_at = None
        self.completed_at = None
        self.scheduler_job_id = None

    def _save_run_metadata(self) -> None:
        """Write run-level metadata to ``run.json`` under ``self.pipe_root``."""
        os.makedirs(self.pipe_root, exist_ok=True)
        run_path = os.path.join(self.pipe_root, 'run.json')
        # Derive homogeneous fields from tasks when all tasks agree.
        task_family = None
        engine = None
        level = None
        if self.tasks:
            families = {t.task_family for t in self.tasks}
            if len(families) == 1:
                task_family = families.pop()
            engines = {t.engine for t in self.tasks}
            if len(engines) == 1:
                engine = engines.pop()
            levels = [t.level for t in self.tasks]
            if levels and all(l == levels[0] for l in levels):
                level = levels[0]
        data = {
            'run_id': self.run_id,
            'project_directory': self.project_directory,
            'pipe_root': self.pipe_root,
            'status': self.status.value,
            'cluster_software': self.cluster_software,
            'max_workers': self.max_workers,
            'array_size': self.array_size,
            'max_attempts': self.max_attempts,
            'task_family': task_family,
            'engine': engine,
            'level': level,
            'created_at': self.created_at,
            'submitted_at': self.submitted_at,
            'completed_at': self.completed_at,
            'scheduler_job_id': self.scheduler_job_id,
        }
        tmp_path = run_path + '.tmp'
        with open(tmp_path, 'w') as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, run_path)

    @classmethod
    def from_dir(cls, pipe_root: str) -> PipeRun:
        """
        Reconstruct a PipeRun from an existing run directory.

        Args:
            pipe_root: Path to the pipe run root directory.

        Returns:
            PipeRun: The reconstructed run object.
        """
        run_path = os.path.join(pipe_root, 'run.json')
        with open(run_path, 'r') as f:
            data = json.load(f)
        tasks = []
        tasks_dir = os.path.join(pipe_root, 'tasks')
        if os.path.isdir(tasks_dir):
            for task_id in sorted(os.listdir(tasks_dir)):
                spec_path = os.path.join(tasks_dir, task_id, 'spec.json')
                if os.path.isfile(spec_path):
                    with open(spec_path, 'r') as f:
                        tasks.append(TaskSpec.from_dict(json.load(f)))
        project_directory = data['project_directory']
        run = cls(
            project_directory=project_directory,
            run_id=data['run_id'],
            tasks=tasks,
            cluster_software=data['cluster_software'],
            max_workers=data.get('max_workers', 100),
            max_attempts=data.get('max_attempts', 3),
            pipe_root=pipe_root,
            array_size=data.get('array_size'),
        )
        run.status = PipeRunState(data['status'])
        run.created_at = data.get('created_at', 0)
        run.submitted_at = data.get('submitted_at')
        run.completed_at = data.get('completed_at')
        run.scheduler_job_id = data.get('scheduler_job_id')
        return run

    def stage(self) -> None:
        """
        Create the pipe_root directory tree and initialize all tasks on disk.

        Validates that all tasks are homogeneous in ``task_family``, ``engine``,
        and ``level`` before staging. Mixed conformer runs are rejected early.
        """
        if len(self.tasks) > 1:
            ref = self.tasks[0]
            for t in self.tasks[1:]:
                if t.task_family != ref.task_family:
                    raise ValueError(f'PipeRun tasks must be homogeneous in task_family: '
                                     f'{ref.task_family} vs {t.task_family}')
                if t.engine != ref.engine:
                    raise ValueError(f'PipeRun tasks must be homogeneous in engine: '
                                     f'{ref.engine} vs {t.engine}')
                if t.level != ref.level:
                    raise ValueError(f'PipeRun tasks must be homogeneous in level: '
                                     f'{ref.level} vs {t.level}')
                if t.required_cores != ref.required_cores:
                    raise ValueError(f'PipeRun tasks must be homogeneous in required_cores: '
                                     f'{ref.required_cores} vs {t.required_cores}')
                if t.required_memory_mb != ref.required_memory_mb:
                    raise ValueError(f'PipeRun tasks must be homogeneous in required_memory_mb: '
                                     f'{ref.required_memory_mb} vs {t.required_memory_mb}')
        os.makedirs(os.path.join(self.pipe_root, 'tasks'), exist_ok=True)
        for spec in self.tasks:
            initialize_task(self.pipe_root, spec, max_attempts=self.max_attempts)
        self.status = PipeRunState.STAGED
        self._save_run_metadata()

    def _natural_array_size(self) -> int:
        """
        The array size the tasks call for, before any queue limit is considered.

        Returns:
            int: One worker per task, at most ``max_workers``.
        """
        return min(self.max_workers, len(self.tasks)) if self.tasks else self.max_workers

    def _submission_resources(self):
        """
        Derive resource settings from the homogeneous task list.

        Returns:
            Tuple[int, int, int]: ``(cpus, memory_mb, array_size)``
        """
        cpus = self.tasks[0].required_cores if self.tasks else 1
        memory_mb = self.tasks[0].required_memory_mb if self.tasks else 4096
        array_size = self.array_size if self.array_size is not None else self._natural_array_size()
        if self.cluster_software == 'local':
            # Cap each worker's cores at the local CPU budget so a single worker cannot exceed it
            # (the submit script exports these as OMP/MKL/OPENBLAS_NUM_THREADS and ARC_PIPE_LOCAL_CPUS),
            # then size the pool from the capped value so workers x cores stays within the budget.
            cpus = max(1, min(cpus, local_cpu_budget()))
            array_size = min(array_size, local_worker_limit(cpus, memory_mb))
        return cpus, memory_mb, array_size

    def _build_env_preamble(self) -> str:
        """
        Build the shell preamble injected into ``{env_setup}`` in submit templates.

        Combines (in order):
          1. Auto-detected ``CONDA_PREFIX`` and ``LD_LIBRARY_PATH`` exports
             (needed because pipe workers invoke Python directly, bypassing
             conda activation hooks that normally set these).
          2. User-configured ``pre_cmd`` from ``pipe_settings``.
          3. Engine-specific ``env_setup`` from ``pipe_settings``.
          4. Scratch directory setup from ``pipe_settings``.
          5. The root of the ``arc`` package running this driver, put first on ``PYTHONPATH``
             (any existing value follows it), so that the worker imports the driver's ARC
             whatever ``PYTHONPATH`` its shell provides. This step comes last, after
             ``pre_cmd`` and ``env_setup``.
        """
        lines = []
        prefix_lib = os.path.join(sys.prefix, 'lib')
        if os.path.isdir(prefix_lib):
            lines.append(f'export CONDA_PREFIX="{sys.prefix}"')
            lines.append(
                f'export LD_LIBRARY_PATH="{prefix_lib}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"'
            )
        pre_cmd = pipe_settings.get('pre_cmd', '')
        if pre_cmd:
            lines.append(pre_cmd)
        engine = self.tasks[0].engine if self.tasks else ''
        engine_setup = pipe_settings.get('env_setup', {}).get(engine, '')
        if engine_setup:
            lines.append(engine_setup)
        scratch_base = pipe_settings.get('scratch_base', '')
        if scratch_base:
            if self.cluster_software == 'local':
                rel_root = os.path.relpath(self.pipe_root, os.path.join(self.project_directory, 'calcs'))
                if rel_root == os.pardir or rel_root.startswith(os.pardir + os.sep) or os.path.isabs(rel_root):
                    rel_root = self.run_id
                subdir = f'{rel_root}/$WORKER_ID'
            else:
                subdir = '${PBS_JOBID%%[*}/$PBS_ARRAY_INDEX'
            lines.append(f'export TMPDIR="{scratch_base}/{subdir}"\nmkdir -p "$TMPDIR"')
        arc_root = shlex.quote(ARC_PATH)
        lines.append(f'export PYTHONPATH={arc_root}"${{PYTHONPATH:+:$PYTHONPATH}}"')
        return '\n'.join(lines)

    def write_submit_script(self) -> str:
        """
        Generate an array submission script for the configured cluster scheduler.

        Formats a template from ``arc/settings/submit.py`` (the ``pipe_submit``
        dict, keyed by cluster scheduler type) and writes it under
        ``self.pipe_root``. Rerunning safely overwrites the file.

        Returns:
            str: Absolute path to the generated submit script.
        """
        template_key = 'sge' if self.cluster_software == 'oge' else self.cluster_software
        if template_key not in pipe_submit:
            raise NotImplementedError(
                f'No pipe submit template for cluster software: {self.cluster_software}. '
                f'Available templates: {list(pipe_submit.keys())}')
        cpus, memory_mb, array_size = self._submission_resources()
        server = servers_dict.get('local', {})
        queue, _ = next(iter(server.get('queues', {}).items()), ('', None))
        env_setup = self._build_env_preamble()
        template = pipe_submit[template_key]
        carrier = '{arc_root}' if template_key == 'htcondor' else '{env_setup}'
        if carrier not in template and template_key not in _warned_template_keys:
            _warned_template_keys.add(template_key)
            logger.warning(f'The pipe submit template "{template_key}" has no {carrier} placeholder, so its workers '
                           f'are not pinned to the ARC checkout of this driver ({ARC_PATH}) and may import another one.')
        content = template.format(
            name=f'pipe_{self.run_id}',
            max_task_num=array_size,
            pipe_root=self.pipe_root,
            python_exe=sys.executable,
            cpus=cpus,
            memory=memory_mb,
            queue=queue,
            env_setup=env_setup,
            arc_root=ARC_PATH.replace("'", "''").replace('"', '""'),
        )
        filename = 'submit.sub' if self.cluster_software == 'htcondor' else 'submit.sh'
        submit_path = os.path.join(self.pipe_root, filename)
        tmp_path = submit_path + '.tmp'
        with open(tmp_path, 'w') as f:
            f.write(content)
        os.replace(tmp_path, submit_path)
        # Make shell scripts executable (not HTCondor .sub files).
        if self.cluster_software != 'htcondor':
            st = os.stat(submit_path)
            os.chmod(submit_path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP)
        return submit_path

    def submit_to_scheduler(self):
        """
        Submit the generated array script to the cluster scheduler.

        Uses ``arc.job.local.submit_job`` with the cluster software mapped
        to the canonical casing expected by ``submit_command`` in settings.

        Returns:
            Tuple[str, str]: ``(job_status, job_id)`` — ``'submitted'`` on
                success, ``'errored'`` on failure.
        """
        if self.cluster_software == 'local':
            return self.submit_locally()
        import shutil as _shutil
        from arc.imports import settings as _settings
        submit_command = _settings['submit_command']
        # Map lowercase cluster_software to the casing used in settings.submit_command
        cs_map = {'slurm': 'Slurm', 'pbs': 'PBS', 'sge': 'OGE', 'oge': 'OGE', 'htcondor': 'HTCondor'}
        canonical_cs = cs_map.get(self.cluster_software.lower(), self.cluster_software)
        if canonical_cs not in submit_command:
            logger.warning(f'No submit command configured for {canonical_cs}. Cannot submit.')
            return 'errored', None
        cmd_path = submit_command[canonical_cs].split()[0]
        if not os.path.isfile(cmd_path) and _shutil.which(os.path.basename(cmd_path)) is None:
            logger.warning(f'Submit command {cmd_path} not found. Cannot submit pipe run.')
            return 'errored', None
        from arc.job.local import submit_job as local_submit_job
        filename = 'submit.sub' if self.cluster_software == 'htcondor' else 'submit.sh'
        size = self._initial_array_size(canonical_cs)
        while True:
            self.array_size = size
            self.write_submit_script()
            job_status, job_id = local_submit_job(
                path=self.pipe_root,
                cluster_soft=canonical_cs,
                submit_filename=filename,
                wait_on_cap=False,
            )
            if job_status != SUBMISSION_CAP_REACHED:
                return job_status, job_id
            if size > 1:
                size = next_array_size(size)
                logger.warning(f'Pipe run {self.run_id}: the queue refused the job array, '
                               f'retrying with {size} workers for {len(self.tasks)} tasks.')
                continue
            logger.warning(f'Pipe run {self.run_id}: even a 1-worker job array was refused because of the per-user '
                           f'job cap. Waiting {SUBMISSION_CAP_WAIT_SECONDS} s for the queue to free up.')
            time.sleep(SUBMISSION_CAP_WAIT_SECONDS)
            size = self._initial_array_size(canonical_cs)

    def _initial_array_size(self, canonical_cs: str) -> int:
        """
        The array size to try first: what the tasks call for, limited by the job allowance the
        scheduler reports for the user in the queue, if it reports one.

        Args:
            canonical_cs (str): The cluster software as spelled in ``settings['submit_command']``.

        Returns:
            int: The array size, at least 1.
        """
        size = self._natural_array_size()
        queue, _ = next(iter(servers_dict.get('local', dict()).get('queues', dict()).items()), ('', None))
        allowance = discover_job_allowance(cluster_software=canonical_cs,
                                           queue=queue,
                                           limit_override=pipe_settings.get('max_queued_jobs'))
        if allowance is not None and allowance < size:
            logger.info(f'Pipe run {self.run_id}: limiting the job array to {max(allowance, 1)} workers '
                        f'for {len(self.tasks)} tasks, the per-user job allowance in queue "{queue}".')
            size = max(allowance, 1)
        return size

    def submit_locally(self):
        """
        Launch the worker pool locally, without a queueing system.

        Runs the generated ``submit.sh`` in a detached session so the pool keeps running
        independently of ARC's own process. Completion is detected the same way as for a
        queued pipe run, by reconciling the per-task state files under ``pipe_root``, so
        the returned identifier is only used for bookkeeping.

        Returns:
            Tuple[str, str]: ``(job_status, job_id)`` — ``('running', <pid>)`` on success,
                ``('errored', None)`` on failure.
        """
        submit_path = os.path.join(self.pipe_root, 'submit.sh')
        if not os.path.isfile(submit_path):
            logger.error(f'Cannot launch a local pipe run, {submit_path} does not exist.')
            return 'errored', None
        try:
            process = subprocess.Popen(['bash', submit_path],
                                       stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL,
                                       cwd=self.pipe_root,
                                       start_new_session=True)
        except Exception as e:
            logger.error(f'Could not launch the local pipe worker pool: {e}')
            return 'errored', None
        logger.info(f'Launched a local pipe worker pool for {self.run_id} (pid {process.pid}).')
        return 'running', str(process.pid)

    def reconcile(self, scheduler_job_alive: bool = True) -> dict[str, int]:
        """
        Poll all tasks, detect orphans, schedule retries, and check for completion.
        Does not regress an already-terminal run status. A task state is read without the task's lock, so
        an expired lease is checked again under the lock: its worker may have renewed it in between.

        Args:
            scheduler_job_alive: Whether the scheduler (PBS/Slurm) job for this
                pipe run is still present in the queue.  When False, any
                CLAIMED/RUNNING tasks are still orphaned only when their lease
                has expired, orphaned tasks are not retried, and unreachable
                PENDING tasks are failed terminally.
                Tasks failed this way that still had attempts left carry
                ``failure_class=SCHEDULER_JOB_GONE``.

        Returns:
            dict[str, int]: Counts of tasks in each state.
        """
        if self.status in (PipeRunState.COMPLETED, PipeRunState.COMPLETED_PARTIAL, PipeRunState.FAILED):
            return self._count_task_states()

        self.status = PipeRunState.RECONCILING
        self._save_run_metadata()
        tasks_dir = os.path.join(self.pipe_root, 'tasks')
        if not os.path.isdir(tasks_dir):
            return {}

        now = time.time()
        counts: dict[str, int] = {s.value: 0 for s in TaskState}
        retried_pending = 0  # PENDING tasks with attempt_index > 0 (genuinely retried)
        fresh_pending = 0    # PENDING tasks with attempt_index == 0 (awaiting initial workers)
        task_ids = sorted(os.listdir(tasks_dir))

        for task_id in task_ids:
            if not os.path.isdir(os.path.join(tasks_dir, task_id)):
                continue
            try:
                state = read_task_state(self.pipe_root, task_id)
            except (FileNotFoundError, ValueError, KeyError):
                continue
            current = TaskState(state.status)
            if current in (TaskState.CLAIMED, TaskState.RUNNING) \
                    and state.lease_expires_at is not None \
                    and now > state.lease_expires_at:
                try:
                    update_task_state(self.pipe_root, task_id,
                                     new_status=TaskState.ORPHANED,
                                     lease_expired_before=now,
                                     claimed_by=None, claim_token=None,
                                     claimed_at=None, lease_expires_at=None)
                    current = TaskState.ORPHANED
                except (ValueError, TimeoutError) as e:
                    logger.debug(f'Could not mark task {task_id} as ORPHANED '
                                 f'(another process may be handling it): {e}')
            if current == TaskState.PENDING:
                if state.attempt_index > 0:
                    retried_pending += 1
                else:
                    fresh_pending += 1
            counts[current.value] += 1

        active_workers = counts[TaskState.CLAIMED.value] + counts[TaskState.RUNNING.value]
        retryable = counts[TaskState.FAILED_RETRYABLE.value] + counts[TaskState.ORPHANED.value]
        total = sum(counts.values())

        if active_workers == 0 and retryable > 0:
            for task_id in task_ids:
                if not os.path.isdir(os.path.join(tasks_dir, task_id)):
                    continue
                try:
                    state = read_task_state(self.pipe_root, task_id)
                except (FileNotFoundError, ValueError, KeyError):
                    continue
                current = TaskState(state.status)
                if current not in (TaskState.FAILED_RETRYABLE, TaskState.ORPHANED):
                    continue
                try:
                    # FAILED_ESS tasks are handled separately (ejected to Scheduler).
                    # Only FAILED_RETRYABLE and ORPHANED reach here.
                    if state.attempt_index + 1 < state.max_attempts and scheduler_job_alive:
                        update_task_state(self.pipe_root, task_id,
                                          new_status=TaskState.PENDING,
                                          attempt_index=state.attempt_index + 1,
                                          claimed_by=None, claim_token=None,
                                          claimed_at=None, lease_expires_at=None,
                                          started_at=None, ended_at=None,
                                          failure_class=None, retry_disposition=None)
                        counts[current.value] -= 1
                        counts[TaskState.PENDING.value] += 1
                        retried_pending += 1
                    else:
                        ended = state.ended_at or now
                        gone = not scheduler_job_alive and state.attempt_index + 1 < state.max_attempts
                        update_task_state(self.pipe_root, task_id,
                                          new_status=TaskState.FAILED_TERMINAL,
                                          ended_at=ended,
                                          failure_class=SCHEDULER_JOB_GONE if gone else state.failure_class)
                        counts[current.value] -= 1
                        counts[TaskState.FAILED_TERMINAL.value] += 1
                except (ValueError, TimeoutError) as e:
                    logger.debug(f'Could not promote task {task_id} to FAILED_TERMINAL '
                                 f'(lock contention or concurrent state change): {e}')

        # Only flag resubmission for genuinely retried tasks (attempt_index > 0).
        # Fresh PENDING tasks (attempt_index == 0) are waiting for the initial
        # submission's workers to start — don't resubmit for those.
        # Crucially: if fresh_pending > 0, scheduler workers are still queued
        # (PBS Q state) and will claim retried tasks when they start.
        # After a resubmission, allow a grace period for workers to start before
        # flagging again (prevents duplicate submissions).
        time_since_submit = (now - self.submitted_at) if self.submitted_at else float('inf')
        if retried_pending > 0 and active_workers == 0 \
                and fresh_pending == 0 and time_since_submit > RESUBMIT_GRACE:
            self._needs_resubmission = True
            logger.info(f'Pipe run {self.run_id}: {retried_pending} retried tasks '
                        f'need workers. Resubmission needed.')
        else:
            if retried_pending > 0 and fresh_pending > 0:
                logger.debug(f'Pipe run {self.run_id}: {retried_pending} retried tasks '
                             f'waiting, but {fresh_pending} fresh tasks still pending — '
                             f'scheduler workers still starting, skipping resubmission.')
            self._needs_resubmission = False

        if not scheduler_job_alive and counts[TaskState.PENDING.value] > 0:
            for task_id in task_ids:
                if not os.path.isdir(os.path.join(tasks_dir, task_id)):
                    continue
                try:
                    state = read_task_state(self.pipe_root, task_id)
                except (FileNotFoundError, ValueError, KeyError):
                    continue
                if TaskState(state.status) != TaskState.PENDING:
                    continue
                try:
                    update_task_state(self.pipe_root, task_id,
                                     new_status=TaskState.FAILED_TERMINAL,
                                     ended_at=now, failure_class=SCHEDULER_JOB_GONE)
                    counts[TaskState.PENDING.value] -= 1
                    counts[TaskState.FAILED_TERMINAL.value] += 1
                    logger.info(f'Task {task_id}: no workers remain '
                                f'(scheduler job gone). Marked FAILED_TERMINAL.')
                except (ValueError, TimeoutError) as e:
                    logger.warning(f'Task {task_id}: failed to mark stranded pending task '
                                   f'during reconciliation: {e}')

        terminal = (counts[TaskState.COMPLETED.value]
                    + counts[TaskState.FAILED_ESS.value]
                    + counts[TaskState.FAILED_TERMINAL.value]
                    + counts[TaskState.CANCELLED.value])

        if total > 0 and terminal == total:
            failed = (counts[TaskState.FAILED_ESS.value]
                      + counts[TaskState.FAILED_TERMINAL.value]
                      + counts[TaskState.CANCELLED.value])
            if failed > 0:
                self.status = PipeRunState.COMPLETED_PARTIAL
            else:
                self.status = PipeRunState.COMPLETED
            self.completed_at = time.time()
            self._save_run_metadata()

        return counts

    @property
    def needs_resubmission(self) -> bool:
        """Whether the run has PENDING retried tasks but no active workers."""
        return getattr(self, '_needs_resubmission', False)

    def _count_task_states(self) -> dict[str, int]:
        """Read all task states and return counts without modifying anything."""
        counts: dict[str, int] = {s.value: 0 for s in TaskState}
        tasks_dir = os.path.join(self.pipe_root, 'tasks')
        if not os.path.isdir(tasks_dir):
            return counts
        for task_id in sorted(os.listdir(tasks_dir)):
            if not os.path.isdir(os.path.join(tasks_dir, task_id)):
                continue
            try:
                state = read_task_state(self.pipe_root, task_id)
                counts[state.status] += 1
            except (FileNotFoundError, ValueError, KeyError):
                continue
        return counts

# ===========================================================================
# Ingestion helpers
# ===========================================================================


def find_output_file(attempt_dir: str, engine: str, task_id: str = '') -> str | None:
    """
    Find the output file for a completed task.

    Prefers the ``canonical_output_path`` stored in ``result.json`` (written
    by the worker) before falling back to a filesystem walk through the
    ``calcs/`` tree.  This keeps ingestion fast and consistent with the
    worker's own output discovery.

    Returns:
        Path to the output file, or ``None`` if not found.
    """
    # 1. Prefer result.json canonical path (written by worker)
    result_path = os.path.join(attempt_dir, 'result.json')
    if os.path.isfile(result_path):
        try:
            with open(result_path) as f:
                result_data = json.load(f)
            canonical = result_data.get('canonical_output_path')
            if canonical and os.path.isfile(canonical):
                return canonical
        except (json.JSONDecodeError, OSError):
            pass  # Fall through to filesystem walk.

    # 2. Fallback: walk calcs/ tree for engine-specific output filename
    output_filenames = settings.get('output_filenames', {})
    target_name = output_filenames.get(engine, 'output.out')
    calcs_dir = os.path.join(attempt_dir, 'calcs')
    if not os.path.isdir(calcs_dir):
        logger.warning(f'Task {task_id}: no calcs/ directory in {attempt_dir} '
                       f'(engine={engine}, expected={target_name})')
        return None
    for root, dirs, files in os.walk(calcs_dir):
        if target_name in files:
            return os.path.join(root, target_name)
    logger.warning(f'Task {task_id}: {target_name} not found under {calcs_dir} '
                   f'(engine={engine})')
    return None


def check_ess_convergence(pipe_run_id: str, spec: TaskSpec, output_file: str, label: str) -> bool:
    """
    Check whether an ESS job converged by inspecting the output file.

    Returns ``True`` if the job converged (status == 'done'), ``False`` otherwise.
    Families that don't run ESS (e.g., ts_guess_batch_method) should skip this check.
    The status is determined for the job type of the task's family. A task family with no job type is reported
    as not converged.
    """
    from arc.job.trsh import determine_ess_status
    job_type = TASK_FAMILY_TO_JOB_TYPE.get(spec.task_family)
    if job_type is None:
        logger.warning(f'Pipe run {pipe_run_id}, task {spec.task_id}: '
                       f'task family {spec.task_family} has no job type, cannot determine the ESS status.')
        return False
    try:
        status, keywords, error, line = determine_ess_status(
            output_path=output_file, species_label=label,
            job_type=job_type, software=spec.engine)
    except Exception as e:
        logger.warning(f'Pipe run {pipe_run_id}, task {spec.task_id}: '
                       f'could not determine ESS status: {type(e).__name__}: {e}')
        return False
    if status != 'done':
        logger.warning(f'Pipe run {pipe_run_id}, task {spec.task_id}: '
                       f'ESS job did not converge (status={status}, keywords={keywords}). Skipping.')
        return False
    return True


def ts_guess_stamp(species) -> dict:
    """
    The ``ingestion_metadata`` entry that ties a task to the TS guess its species is currently
    using.

    Args:
        species (ARCSpecies): The species the task is built for.

    Returns:
        dict: ``{'ts_guess': <chosen_ts>}`` for a TS with a chosen guess, otherwise ``{}``.
    """
    if getattr(species, 'is_ts', False) and getattr(species, 'chosen_ts', None) is not None:
        return {TS_GUESS_KEY: species.chosen_ts}
    return {}


def is_stale_ts_task(spec: TaskSpec, species_dict: dict) -> bool:
    """
    Whether a task was created for a TS guess other than the one its species uses now.

    A task without a ``ts_guess`` stamp, or whose species is unknown, is never stale.

    Args:
        spec (TaskSpec): The task.
        species_dict (dict): The Scheduler's species, keyed by label.

    Returns:
        bool: ``True`` if the stamped guess differs from the species' current ``chosen_ts``.
    """
    meta = spec.ingestion_metadata or {}
    if TS_GUESS_KEY not in meta:
        return False
    species = species_dict.get(spec.owner_key)
    if species is None:
        return False
    return meta[TS_GUESS_KEY] != species.chosen_ts


def ingest_completed_task(pipe_run_id: str, pipe_root: str, spec: TaskSpec,
                          state: 'TaskStateRecord', species_dict: dict,
                          output: dict) -> None:
    """
    Ingest a single completed task, dispatched by ``task_family``.

    Called from ``Scheduler.ingest_pipe_results()`` for each completed task.
    Mutates ``species_dict`` and ``output`` in place.
    """
    label = spec.owner_key
    if not label:
        logger.warning(f'Pipe run {pipe_run_id}, task {spec.task_id}: '
                       f'missing owner_key, skipping.')
        return

    if spec.task_family in ('conf_opt', 'conf_sp'):
        if label not in species_dict:
            logger.warning(f'Pipe run {pipe_run_id}, task {spec.task_id}: '
                           f'species "{label}" not in species_dict, skipping.')
            return
        meta = spec.ingestion_metadata or {}
        conformer_index = meta.get('conformer_index')
        if conformer_index is None:
            logger.warning(f'Pipe run {pipe_run_id}, task {spec.task_id}: '
                           f'missing conformer_index in ingestion_metadata, skipping.')
            return
        if spec.task_family == 'conf_opt':
            _ingest_conf_opt(pipe_run_id, pipe_root, spec, state, species_dict, label, conformer_index)
        else:
            _ingest_conf_sp(pipe_run_id, pipe_root, spec, state, species_dict, label, conformer_index)
    elif spec.task_family == 'ts_guess_batch_method':
        _ingest_ts_guess_batch(pipe_run_id, pipe_root, spec, state, species_dict, label)
    elif spec.task_family == 'ts_opt':
        _ingest_ts_opt(pipe_run_id, pipe_root, spec, state, species_dict, label)
    elif spec.task_family == 'species_sp':
        _ingest_species_sp(pipe_run_id, pipe_root, spec, state, species_dict, label)
    elif spec.task_family == 'species_freq':
        _ingest_species_freq(pipe_run_id, pipe_root, spec, state, species_dict, label, output)
    elif spec.task_family == 'irc':
        _ingest_irc(pipe_run_id, pipe_root, spec, state, species_dict, label, output)
    elif spec.task_family == 'rotor_scan_1d':
        _ingest_rotor_scan_1d(pipe_run_id, pipe_root, spec, state, species_dict, label)


def _task_level(spec) -> Level | None:
    """The level a pipe task requested, as a ``Level``, or ``None`` if the task states none."""
    return Level(repr=spec.level) if spec.level else None


def task_input_options(attempt_dir: str, label: str) -> str | None:
    """
    The options a pipe task's job wrote into the input deck of a species, as the worker stored them in the
    attempt's ``result.json`` (``input_options``, keyed by species label). ``None`` when the file is missing or
    unreadable, or states no options for the species (e.g., a result written before the worker stored them).
    """
    result_path = os.path.join(attempt_dir, 'result.json')
    if not os.path.isfile(result_path):
        return None
    try:
        with open(result_path) as f:
            result_data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f'Could not read the input options in {result_path}: {type(e).__name__}: {e}')
        return None
    options = result_data.get('input_options') if isinstance(result_data, dict) else None
    value = options.get(label) if isinstance(options, dict) else None
    return value if isinstance(value, str) and value else None


def _ingest_conf_opt(run_id, pipe_root, spec, state, species_dict, label, conformer_index):
    """
    Ingest a completed conf_opt task: update the geometry and the opt-level energy, and record the task's level, log
    and the input options its worker reported.
    Where the optimized geometry parses but the energy does not, the energy is ``None`` with no recorded kind.
    """
    attempt_dir = get_task_attempt_dir(pipe_root, spec.task_id, state.attempt_index)
    species = species_dict[label]
    try:
        output_file = find_output_file(attempt_dir, spec.engine, spec.task_id)
        if output_file is None:
            return
        if not check_ess_convergence(run_id, spec, output_file, label):
            return
        xyz = parser.parse_geometry(log_file_path=output_file)
        e_elect = parser.parse_e_elect(log_file_path=output_file)
    except Exception as e:
        logger.error(f'Pipe run {run_id}, task {spec.task_id}: '
                     f'parsing failed for {attempt_dir}: {type(e).__name__}: {e}')
        return
    if conformer_index < len(species.conformers) and xyz is not None:
        input_options = task_input_options(attempt_dir, label)
        species.conformers[conformer_index] = xyz
        species.record_conformer_geometry_level(conformer_index, _task_level(spec), log_path=str(output_file),
                                                input_options=input_options)
        if conformer_index < len(species.conformer_energies):
            species.conformer_energies[conformer_index] = e_elect
            species.record_conformer_energy_source(
                conformer_index, CONFORMER_ENERGY_KIND_ELECTRONIC if e_elect is not None else None,
                _task_level(spec), input_options=input_options if e_elect is not None else None)


def _ingest_conf_sp(run_id, pipe_root, spec, state, species_dict, label, conformer_index):
    """
    Ingest a completed conf_sp task: update the energy and record the task's level and the input options its worker
    reported as its source.
    """
    attempt_dir = get_task_attempt_dir(pipe_root, spec.task_id, state.attempt_index)
    species = species_dict[label]
    try:
        output_file = find_output_file(attempt_dir, spec.engine, spec.task_id)
        if output_file is None:
            return
        if not check_ess_convergence(run_id, spec, output_file, label):
            return
        e_elect = parser.parse_e_elect(log_file_path=output_file)
    except Exception as e:
        logger.error(f'Pipe run {run_id}, task {spec.task_id}: '
                     f'parsing failed for {attempt_dir}: {type(e).__name__}: {e}')
        return
    if conformer_index < len(species.conformer_energies) and e_elect is not None:
        species.conformer_energies[conformer_index] = e_elect
        species.record_conformer_energy_source(conformer_index, CONFORMER_ENERGY_KIND_ELECTRONIC, _task_level(spec),
                                               input_options=task_input_options(attempt_dir, label))


def _ingest_ts_guess_batch(run_id, pipe_root, spec, state, species_dict, label):
    if label not in species_dict:
        logger.warning(f'Pipe run {run_id}, task {spec.task_id}: '
                       f'TS species "{label}" not in species_dict, skipping.')
        return
    attempt_dir = get_task_attempt_dir(pipe_root, spec.task_id, state.attempt_index)
    try:
        output_file = find_output_file(attempt_dir, spec.engine, spec.task_id)
    except Exception as e:
        logger.error(f'Pipe run {run_id}, task {spec.task_id}: '
                     f'output lookup failed: {type(e).__name__}: {e}')
        return
    ts_species = species_dict[label]
    if output_file is not None and hasattr(ts_species, 'process_completed_tsg_queue_jobs'):
        try:
            method = (spec.ingestion_metadata or dict()).get('method') or spec.engine
            ts_species.process_completed_tsg_queue_jobs(path=output_file, method=method)
        except Exception as e:
            logger.error(f'Pipe run {run_id}, task {spec.task_id}: '
                         f'TSG processing failed: {type(e).__name__}: {e}')


def _ingest_ts_opt(run_id, pipe_root, spec, state, species_dict, label):
    """Ingest a completed ts_opt task: update the matching TSGuess's opt_xyz and energy."""
    if label not in species_dict:
        logger.warning(f'Pipe run {run_id}, task {spec.task_id}: '
                       f'TS species "{label}" not in species_dict, skipping.')
        return
    meta = spec.ingestion_metadata or {}
    conformer_index = meta.get('conformer_index')
    if conformer_index is None:
        logger.warning(f'Pipe run {run_id}, task {spec.task_id}: '
                       f'missing conformer_index in ingestion_metadata, skipping.')
        return
    attempt_dir = get_task_attempt_dir(pipe_root, spec.task_id, state.attempt_index)
    ts_species = species_dict[label]
    try:
        output_file = find_output_file(attempt_dir, spec.engine, spec.task_id)
        if output_file is None:
            return
        if not check_ess_convergence(run_id, spec, output_file, label):
            return
        xyz = parser.parse_geometry(log_file_path=output_file)
        e_elect = parser.parse_e_elect(log_file_path=output_file)
    except Exception as e:
        logger.error(f'Pipe run {run_id}, task {spec.task_id}: '
                     f'parsing failed for {attempt_dir}: {type(e).__name__}: {e}')
        return
    for tsg in ts_species.ts_guesses:
        if getattr(tsg, 'conformer_index', None) == conformer_index:
            if xyz is not None:
                tsg.opt_xyz = xyz
            if e_elect is not None:
                tsg.energy = e_elect
            break
    else:
        logger.warning(f'Pipe run {run_id}, task {spec.task_id}: '
                       f'no TSGuess with conformer_index={conformer_index} for {label}.')


def _ingest_species_sp(run_id, pipe_root, spec, state, species_dict, label):
    if label not in species_dict:
        logger.warning(f'Pipe run {run_id}, task {spec.task_id}: '
                       f'species "{label}" not in species_dict, skipping.')
        return
    attempt_dir = get_task_attempt_dir(pipe_root, spec.task_id, state.attempt_index)
    species = species_dict[label]
    try:
        output_file = find_output_file(attempt_dir, spec.engine, spec.task_id)
        if output_file is None:
            return
        if not check_ess_convergence(run_id, spec, output_file, label):
            return
        e_elect = parser.parse_e_elect(log_file_path=output_file)
    except Exception as e:
        logger.error(f'Pipe run {run_id}, task {spec.task_id}: '
                     f'parsing failed for {attempt_dir}: {type(e).__name__}: {e}')
        return
    if e_elect is not None:
        species.e_elect = e_elect


def _ingest_species_freq(run_id, pipe_root, spec, state, species_dict, label, output):
    if label not in species_dict:
        logger.warning(f'Pipe run {run_id}, task {spec.task_id}: '
                       f'species "{label}" not in species_dict, skipping.')
        return
    attempt_dir = get_task_attempt_dir(pipe_root, spec.task_id, state.attempt_index)
    try:
        output_file = find_output_file(attempt_dir, spec.engine, spec.task_id)
    except Exception as e:
        logger.error(f'Pipe run {run_id}, task {spec.task_id}: '
                     f'output lookup failed: {type(e).__name__}: {e}')
        return
    if output_file is not None and check_ess_convergence(run_id, spec, output_file, label):
        if label not in output:
            output[label] = {'paths': {}}
        elif 'paths' not in output[label]:
            output[label]['paths'] = {}
        output[label]['paths']['freq'] = output_file
        set_recorded_level(output[label].setdefault('levels', dict()), 'freq', _task_level(spec))
        set_recorded_input_options(output[label], 'freq', task_input_options(attempt_dir, label))


def _ingest_irc(run_id, pipe_root, spec, state, species_dict, label, output):
    if label not in species_dict:
        logger.warning(f'Pipe run {run_id}, task {spec.task_id}: '
                       f'TS species "{label}" not in species_dict, skipping.')
        return
    attempt_dir = get_task_attempt_dir(pipe_root, spec.task_id, state.attempt_index)
    try:
        output_file = find_output_file(attempt_dir, spec.engine, spec.task_id)
    except Exception as e:
        logger.error(f'Pipe run {run_id}, task {spec.task_id}: '
                     f'output lookup failed: {type(e).__name__}: {e}')
        return
    if output_file is not None and check_ess_convergence(run_id, spec, output_file, label):
        if label not in output:
            output[label] = {'paths': {'irc': []}}
        elif 'paths' not in output[label]:
            output[label]['paths'] = {'irc': []}
        irc_paths = output[label]['paths'].get('irc', [])
        irc_paths.append(output_file)
        output[label]['paths']['irc'] = irc_paths
        append_irc_log_entry(output[label]['paths'], 'irc_directions',
                             (spec.ingestion_metadata or dict()).get('irc_direction'))
        set_recorded_irc_level(output[label].setdefault('levels', dict()), _task_level(spec), len(irc_paths))
        set_recorded_irc_log_level(output[label]['paths'], _task_level(spec))
        append_irc_log_entry(output[label]['paths'], 'irc_input_options', task_input_options(attempt_dir, label))


def _ingest_rotor_scan_1d(run_id, pipe_root, spec, state, species_dict, label):
    if label not in species_dict:
        logger.warning(f'Pipe run {run_id}, task {spec.task_id}: '
                       f'species "{label}" not in species_dict, skipping.')
        return
    attempt_dir = get_task_attempt_dir(pipe_root, spec.task_id, state.attempt_index)
    try:
        output_file = find_output_file(attempt_dir, spec.engine, spec.task_id)
    except Exception as e:
        logger.error(f'Pipe run {run_id}, task {spec.task_id}: '
                     f'output lookup failed: {type(e).__name__}: {e}')
        return
    if output_file is None:
        return
    if not check_ess_convergence(run_id, spec, output_file, label):
        return
    meta = spec.ingestion_metadata or {}
    rotor_index = meta.get('rotor_index')
    if rotor_index is None:
        logger.warning(f'Pipe run {run_id}, task {spec.task_id}: '
                       f'missing rotor_index in ingestion_metadata for species "{label}", skipping.')
        return
    species = species_dict[label]
    if not hasattr(species, 'rotors_dict') or not isinstance(species.rotors_dict, dict):
        logger.warning(f'Pipe run {run_id}, task {spec.task_id}: '
                       f'species "{label}" has no valid rotors_dict, skipping rotor_index={rotor_index}.')
        return
    if rotor_index not in species.rotors_dict:
        logger.warning(f'Pipe run {run_id}, task {spec.task_id}: '
                       f'rotor_index={rotor_index} not found in rotors_dict for species "{label}", skipping.')
        return
    species.rotors_dict[rotor_index]['scan_path'] = output_file
    species.rotors_dict[rotor_index]['scan_software'] = spec.engine

# ===========================================================================
# Routing helpers
# ===========================================================================


def local_cpu_budget() -> int:
    """
    Determine the total number of CPU cores ARC may use for local (queueless) execution.

    This is the single global CPU limit for a machine with no queueing system: the ``cpus`` field
    of the local server. It is the same ceiling the in-core ESS path already applies per job (see
    ``JobAdapter.set_cpu_and_mem``), so one number bounds both the in-core jobs and the local worker
    pool. The server named ``'local'`` is preferred (matching how the submit script resolves it);
    otherwise the first server whose ``cluster_soft`` is ``'local'`` is used. When no such server is
    configured, or its ``cpus`` is missing or not a positive integer, fall back to the machine's
    physical core count.

    Returns:
        int: The core budget for local execution (at least 1).
    """
    def _is_local(server: dict) -> bool:
        return isinstance(server, dict) and str(server.get('cluster_soft', '')).strip().lower() == 'local'

    server = servers_dict.get('local')
    if not _is_local(server):
        server = next((s for s in servers_dict.values() if _is_local(s)), None)
    if isinstance(server, dict):
        try:
            cpus = int(server.get('cpus'))
        except (TypeError, ValueError):
            cpus = 0
        if cpus > 0:
            return cpus
    return max(1, os.cpu_count() or 1)


def worker_cpu_cores(env: dict | None = None) -> int | None:
    """
    Resolve the CPU-core count a local pipe worker should pin its reconstructed job to.

    The local submit script exports the budget-capped per-worker cores (see ``_submission_resources``)
    as ``ARC_PIPE_LOCAL_CPUS``. A worker reconstructs its in-core job in a fresh process with no server
    context, so ``set_cpu_and_mem`` would otherwise fall back to the default ``job_cpu_cores`` and an
    engine that pins its own threads (e.g. PySCF's ``lib.num_threads``) could exceed the local CPU
    budget. Reading the capped value back from the environment carries it into the reconstructed job,
    so the same one number bounds the worker's actual thread count.

    A dedicated variable is used rather than ``OMP_NUM_THREADS`` so that only local pipe workers are
    affected: queue submit templates do not set it, so a queued worker keeps ARC's default allocation
    and never picks up an ambient ``OMP_NUM_THREADS`` from the login shell.

    Args:
        env (dict, optional): Environment mapping to read (defaults to ``os.environ``).

    Returns:
        int | None: The capped core count, or ``None`` if unset/unparseable (the caller then falls
        back to ARC's default core allocation).
    """
    env = os.environ if env is None else env
    raw = env.get('ARC_PIPE_LOCAL_CPUS')
    if not raw:
        return None
    try:
        cores = int(str(raw).split(',')[0])
    except (ValueError, IndexError):
        return None
    return cores if cores > 0 else None


def local_worker_limit(cpus_per_worker: int, memory_mb_per_worker: int) -> int:
    """
    Determine how many pipe workers may run concurrently on this machine.

    Without a queueing system nothing else throttles the pool, so the worker count is bounded by
    both the CPU budget (see ``local_cpu_budget``) and the available memory.
    ``pipe_settings['local_max_workers']`` overrides the derived value when set.

    Args:
        cpus_per_worker (int): Cores each worker is allowed to use.
        memory_mb_per_worker (int): Memory each worker is expected to need, in MB.

    Returns:
        int: The maximum number of concurrent local workers (at least 1).
    """
    configured = (settings.get('pipe_settings') or dict()).get('local_max_workers')
    if configured:
        return max(1, int(configured))
    by_cores = local_cpu_budget() // max(1, int(cpus_per_worker))
    limit = by_cores
    if memory_mb_per_worker and psutil is not None:
        by_memory = int(psutil.virtual_memory().available / (1024 ** 2) // memory_mb_per_worker)
        limit = min(limit, by_memory)
    return max(1, limit)


def derive_cluster_software(ess_settings: dict, job_adapter: str) -> str:
    """
    Heuristic: derive cluster software from the first server configured
    for this engine in ess_settings. Mirrors how run_job() picks its server.

    Returns a lowercase identifier matching the ``pipe_submit`` template keys
    (e.g., ``'slurm'``, ``'pbs'``, ``'sge'``, ``'htcondor'``, ``'local'``).
    Maps ``'oge'`` to ``'sge'`` for template compatibility.

    ``pipe_settings['run_locally']`` forces the ``'local'`` backend, which runs the array as a
    pool of background worker processes on this machine instead of submitting it to a queue.
    """
    if (settings.get('pipe_settings') or dict()).get('run_locally'):
        return 'local'
    cs_alias = {'oge': 'sge'}
    for server_name in ess_settings.get(job_adapter, []):
        if server_name in servers_dict and 'cluster_soft' in servers_dict[server_name]:
            raw = servers_dict[server_name]['cluster_soft'].lower()
            return cs_alias.get(raw, raw)
    return 'slurm'


def build_conformer_pipe_tasks(species, label: str, task_family: str,
                               level_dict: dict, job_adapter: str,
                               memory_mb: int,
                               conformer_indices: list[int] | None = None,
                               ) -> list[TaskSpec]:
    """
    Build TaskSpec objects for conformer pipe tasks (conf_opt or conf_sp).

    Args:
        conformer_indices: If given, build tasks only for these indices.
            If ``None``, build tasks for all conformers.
    """
    cores = default_job_settings.get('job_cpu_cores', 8)
    species_dict_payload = species.as_dict()
    indices = conformer_indices if conformer_indices is not None else list(range(len(species.conformers)))
    tasks = []
    for i in indices:
        tasks.append(TaskSpec(
            task_id=f'{label}_{task_family}_{i}',
            task_family=task_family,
            owner_type='species',
            owner_key=label,
            input_fingerprint=f'{label}_{task_family}_{i}',
            engine=job_adapter,
            level=level_dict,
            required_cores=cores,
            required_memory_mb=memory_mb,
            input_payload={
                'species_dicts': [species_dict_payload],
                'xyz': species.conformers[i],
                'conformer': i,
            },
            ingestion_metadata={'conformer_index': i},
        ))
    return tasks


def build_species_leaf_task(species, label: str, task_family: str,
                            level_dict: dict, job_adapter: str,
                            memory_mb: int,
                            extra_ingestion: dict | None = None) -> TaskSpec:
    """Build a single TaskSpec for a species-side leaf job (sp, freq, irc)."""
    cores = default_job_settings.get('job_cpu_cores', 8)
    meta = {**ts_guess_stamp(species), **(extra_ingestion or {})}
    return TaskSpec(
        task_id=f'{label}_{task_family}',
        task_family=task_family,
        owner_type='species',
        owner_key=label,
        input_fingerprint=f'{label}_{task_family}',
        engine=job_adapter,
        level=level_dict,
        required_cores=cores,
        required_memory_mb=memory_mb,
        input_payload={'species_dicts': [species.as_dict()]},
        ingestion_metadata=meta,
    )


def build_tsg_tasks(ts_label: str, method: str, count: int,
                    rxn_dict: dict, memory_mb: int) -> list[TaskSpec]:
    """
    Build TaskSpec objects for one TSG method batch.

    Contract:
      - ``engine`` is set to ``method`` (the TSG method name, e.g. 'heuristics'),
        which is a registered ARC adapter — not a computational engine like 'gaussian'.
      - ``level`` is ``{'method': method}`` by convention for TSG tasks.
      - ``owner_key`` is the TS species label (not a reaction key), consistent
        with the species-ownership model used throughout the pipe system.
      - Each task represents one method-batch member for one TS species/method group.
    """
    cores = default_job_settings.get('job_cpu_cores', 8)
    tasks = []
    for i in range(count):
        tasks.append(TaskSpec(
            task_id=f'{ts_label}_tsg_{method}_{i}',
            task_family='ts_guess_batch_method',
            owner_type='species',
            owner_key=ts_label,
            input_fingerprint=f'{ts_label}_tsg_{method}_{i}',
            engine=method,
            level={'method': method},
            required_cores=cores,
            required_memory_mb=memory_mb,
            input_payload={'reactions_dicts': [rxn_dict]},
            ingestion_metadata={'tsg_index': i, 'method': method},
        ))
    return tasks


def build_ts_opt_tasks(species, label: str, xyzs: list[dict],
                       level_dict: dict, job_adapter: str,
                       memory_mb: int) -> list[TaskSpec]:
    """Build TaskSpec objects for TS optimization tasks."""
    cores = default_job_settings.get('job_cpu_cores', 8)
    species_dict_payload = species.as_dict()
    tasks = []
    for i, xyz in enumerate(xyzs):
        tasks.append(TaskSpec(
            task_id=f'{label}_ts_opt_{i}',
            task_family='ts_opt',
            owner_type='species',
            owner_key=label,
            input_fingerprint=f'{label}_ts_opt_{i}',
            engine=job_adapter,
            level=level_dict,
            required_cores=cores,
            required_memory_mb=memory_mb,
            input_payload={
                'species_dicts': [species_dict_payload],
                'xyz': xyz,
                'conformer': i,
            },
            ingestion_metadata={'conformer_index': i},
        ))
    return tasks


def rotor_scan_1d_task_id(label: str, rotor_index: int) -> str:
    """
    The task_id of a 1D rotor scan pipe task.

    Args:
        label (str): The species label.
        rotor_index (int): The rotor's index in the species' ``rotors_dict``.

    Returns:
        str: The task identifier.
    """
    return f'{label}_scan_r{rotor_index}'


def build_rotor_scan_1d_tasks(species, label: str, rotor_indices: list[int],
                              level_dict: dict, job_adapter: str,
                              memory_mb: int, scan_res: float | None = None,
                              constraints: list[tuple[list[int], float]] | None = None) -> list[TaskSpec]:
    """
    Build TaskSpec objects for 1D rotor scan tasks.

    The scan resolution is captured here, at staging time on the ARC host, and carried in each
    task's payload so the worker runs the resolution ARC intended rather than re-reading whatever
    ``rotor_scan_resolution`` the worker node's settings happen to hold. When ``scan_res`` is
    ``None`` the payload omits it and the worker falls back to its own settings default.
    The ``constraints`` are applied to all of the scans, and are omitted from the payload if there are none.
    """
    cores = default_job_settings.get('job_cpu_cores', 8)
    species_dict_payload = species.as_dict()
    tasks = []
    for ri in rotor_indices:
        rotor = species.rotors_dict[ri]
        torsions = rotor['torsion']
        if isinstance(torsions[0], int):
            torsions = [torsions]
        input_payload = {
            'species_dicts': [species_dict_payload],
            'torsions': torsions,
            'rotor_index': ri,
        }
        if scan_res is not None:
            input_payload['scan_res'] = scan_res
        if constraints:
            input_payload['constraints'] = constraints
        task_id = rotor_scan_1d_task_id(label, ri)
        tasks.append(TaskSpec(
            task_id=task_id,
            task_family=ROTOR_SCAN_1D_TASK_FAMILY,
            owner_type='species',
            owner_key=label,
            input_fingerprint=task_id,
            engine=job_adapter,
            level=level_dict,
            required_cores=cores,
            required_memory_mb=memory_mb,
            input_payload=input_payload,
            ingestion_metadata={'rotor_index': ri, **ts_guess_stamp(species)},
        ))
    return tasks
