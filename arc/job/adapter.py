"""
A module for the abstract JobAdapter class

A job execution type could be either "incore" (run on the calling machine) or "queue" (submitted to a cluster)
A job could (independently) consist a single process (e.g., optimizing a single well)
or have multiple processes (an array) executed by several "workers" on a server.
A single process job could run "incore" or be submitted to the queue.
A multiprocess job could be executed "incore" (taking no advantage of potential server parallelization)
or be submitted to the queue, in which case a powerful "pipe" (similar to job arrays) will be created.
"""

import csv
import datetime
import glob
import itertools
import math
import os
import re
import shutil
import time
from abc import ABC, abstractmethod
from contextlib import nullcontext
from enum import Enum
from typing import TYPE_CHECKING, ContextManager

import numpy as np

from arc.checks.common import get_conformer_job_name
from arc.common import ARC_PATH, get_logger, read_yaml_file, save_yaml_file, torsions_to_scans, convert_to_hours
from arc.exceptions import JobError, QueueQueryError, ServerError
from arc.imports import local_arc_path, settings, submit_scripts
from arc.job.local import (change_mode,
                           check_job_status,
                           delete_job,
                           get_last_modified_time,
                           recover_submission,
                           rename_output,
                           submit_job,
                           )
from arc.job.lost_submission import DIALECTS, SUBMISSION_UNKNOWN
from arc.job.trsh import trsh_job_on_server, trsh_job_queue
from arc.job.ssh import SSHClient, queue_query_connection
from arc.job.ssh_pool import borrow_ssh_client, get_default_pool
from arc.job.trsh import determine_ess_status
from arc.species.vectors import calculate_dihedral_angle

if TYPE_CHECKING:
    from arc.species import ARCSpecies

logger = get_logger()

_SERVERS_WARNED_ABOUT_A_RELATIVE_REMOTE_PATH = set()

default_job_settings, servers, submit_filenames, t_max_format, input_filenames, output_filenames = \
    settings['default_job_settings'], settings['servers'], settings['submit_filenames'], settings['t_max_format'], \
    settings['input_filenames'], settings['output_filenames']

constraint_type_dict = {2: 'B', 3: 'A', 4: 'D'}

# ARC keeps job-memory math in base-2 units internally. In other words, ARC's
# "GB" behaves as GiB and is converted using 1 GiB = 1024 MiB. This is
# deliberate: many chemistry codes and cluster templates ultimately consume an
# integer "MB"-style value, and using a consistent binary convention avoids
# mixing 1000- and 1024-based conversions in different parts of the pipeline.
# Human-facing decimal capacities are smaller when expressed in base-2, e.g.
# 10 GB (decimal) ~= 9.31 GiB. ARC therefore interprets job_memory_gb=10 as
# 10 GiB, not 10 decimal GB.
MEMORY_GB_TO_MIB = 1024
DEFAULT_JOB_MEMORY_OVERHEAD = 1.10
CAPPED_JOB_MEMORY_OVERHEAD = 1.05

SUBMISSIONS_FILE_NAME = 'submissions.txt'
highest_job_numbers = dict()


def raise_highest_job_number(project_directory: str, names: list[str]) -> int:
    """
    Raise the highest number known for a project in this session to the numbers in some job, folder or queue names.

    Args:
        project_directory (str): The project directory.
        names (list[str]): Names such as ``'opt_a12'`` or ``'a12'``. A name without a number is skipped.

    Returns:
        int: The highest number known by now, ``0`` if there is none.
    """
    numbers = [int(match.group(1)) for match in (re.search(r'(?:^|_)a(\d+)$', name) for name in names) if match]
    highest_job_numbers[project_directory] = max(numbers + [highest_job_numbers.get(project_directory, 0)])
    return highest_job_numbers[project_directory]


class JobEnum(str, Enum):
    """
    The supported job software adapters.
    The available adapters are a finite set.

    Consider adding the following adapters:
        - ESS:
            - cosmo
            - TS opt via pysisyphus (https://pysisyphus.readthedocs.io/en/dev/tsoptimization.html)
            - onedmin
            - openbabel
            - rdkit
            - terachem
            - AIMNet (https://github.com/aiqm/aimnet)
            - turbomol
            - xtb
        - TS search:
            - gsm   # Double ended growing string method (DE-GSM), [10.1021/ct400319w, 10.1063/1.4804162]
            - pygsm  # Double ended growing string method (DE-GSM): pyGSM: https://github.com/ZimmermanGroup/molecularGSM/wiki
            - neb_ase  # NEB in ASE: https://www.scm.com/doc/Tutorials/ADF/Transition_State_with_ASE.html, https://wiki.fysik.dtu.dk/ase/ase/neb.html, https://wiki.fysik.dtu.dk/ase/tutorials/neb/idpp.html#idpp-tutorial., ASE autoNEB: https://wiki.fysik.dtu.dk/ase/dev/_modules/ase/autoneb.html
            - neb_terachem  # NEB in TeraChem, [10.1063/1.1329672, 10.1063/1.1323224]
            - neb_gpr  # NEB GPR:  https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.122.156001
            - neb_terpolation  # NEBTERPOLATION using MD to find TSs: https://pubs.acs.org/doi/full/10.1021/acs.jctc.5b00830?src=recsys
            - qst2  # Synchronous Transit-Guided Quasi-Newton (STQN) implemented in Gaussian, https://onlinelibrary.wiley.com/doi/epdf/10.1002/ijch.199300051
            - readuct  # ReaDuct: https://doi.org/10.1021/acs.jctc.8b00169
            - copenhagen  # Copenhagen: https://chemrxiv.org/articles/Fast_and_Automatic_Estimation_of_Transition_State_Structures_Using_Tight_Binding_Quantum_Chemical_Calculations/12600443/1
            - fsm  # FSM in QChem: http://www.q-chem.com/qchem-website/manual/qchem43_manual/sect-approx_hess.html, 10.1021/acs.jctc.5b00407, 10.1063/1.3664901
            - gan  # Generative adversarial networks, https://doi.org/10.1063/5.0055094
    """
    # ESS
    ase = 'ase'
    cfour = 'cfour'
    gaussian = 'gaussian'
    mockter = 'mockter'
    molpro = 'molpro'
    orca = 'orca'
    psi4 = 'psi4'
    pyscf = 'pyscf'
    qchem = 'qchem'
    terachem = 'terachem'
    torchani = 'torchani'
    xtb = 'xtb'
    openbabel = 'openbabel'

    # TS search methods
    autotst = 'autotst'  # AutoTST, 10.1021/acs.jpca.7b07361, 10.26434/chemrxiv.13277870.v2
    gcn = 'gcn'  # Graph neural network for isomerization, https://doi.org/10.1021/acs.jpclett.0c00500
    heuristics = 'heuristics'  # ARC's heuristics
    crest = 'crest'  # CREST conformer/TS search
    kinbot = 'kinbot'  # KinBot, 10.1016/j.cpc.2019.106947
    linear = 'linear'  # ARC's linear TS search
    goflow = 'goflow'  # GoFlow, flow-matching E(3)-equivariant TS generator (Galustian et al., Digital Discovery 2025, 10.1039/D5DD00283D); https://github.com/heid-lab/goflow_lean
    rits = 'rits'  # Right into the Saddle, flow-matching TS generator, https://github.com/isayevlab/RitS, 10.26434/chemrxiv.15001681/v1
    user = 'user'  # user guesses
    xtb_gsm = 'xtb_gsm'   # Double ended growing string method (DE-GSM), [10.1021/ct400319w, 10.1063/1.4804162] via xTB
    orca_neb = 'orca_neb'


class JobTypeEnum(str, Enum):
    """
    The supported job types.
    The available jon types are a finite set.
    """
    composite = 'composite'
    conf_opt = 'conf_opt'  # conformer optimization (not generation)
    conf_sp = 'conf_sp'  # conformer single point
    freq = 'freq'
    gen_confs = 'gen_confs'  # conformer generation
    irc = 'irc'
    onedmin = 'onedmin'
    opt = 'opt'
    optfreq = 'optfreq'
    orbitals = 'orbitals'
    scan = 'scan'
    directed_scan = 'directed_scan'
    sp = 'sp'
    stability = 'stability'
    tsg = 'tsg'  # TS search (TS guess)


class JobExecutionTypeEnum(str, Enum):
    """
    The supported job execution types.
    The available job execution types are a finite set.
    """
    incore = 'incore'
    queue = 'queue'
    pipe = 'pipe'


class JobAdapter(ABC):
    """
    An abstract class for job adapters.

    ``check_file_name`` is the name of the file the ESS writes its converged orbitals to, the
    name that file is downloaded under and the name ``local_path_to_check_file`` points at.
    ``guess_file_name`` is the name a previous job's orbitals are uploaded under to serve as
    this job's initial guess; the two are equal for an ESS that reads and writes one file, as
    Gaussian does with its checkfile. A subclass whose ESS names these files differently
    overrides them, as ``OrcaAdapter`` does.
    """

    check_file_name = 'check.chk'
    guess_file_name = 'check.chk'

    @abstractmethod
    def write_input_file(self) -> None:
        """
        Write the input file to execute the job on the server.
        """
        pass

    @abstractmethod
    def set_files(self) -> None:
        """
        Set files to be uploaded and downloaded. Writes the files if needed.
        Modifies the self.files_to_upload and self.files_to_download attributes.

        self.files_to_download is a list of remote paths.

        self.files_to_upload is a list of dictionaries, each with the following keys:
        ``'name'``, ``'source'``, ``'make_x'``, ``'local'``, and ``'remote'``.
        If ``'source'`` = ``'path'``, then the value in ``'local'`` is treated as a file path.
        Else if ``'source'`` = ``'input_files'``, then the value in ``'local'`` will be taken
        from the respective entry in inputs.py
        If ``'make_x'`` is ``True``, the file will be made executable.
        """
        pass

    @abstractmethod
    def set_additional_file_paths(self) -> None:
        """
        Set additional file paths specific for the adapter.
        Called from set_file_paths() and extends it.
        """
        pass

    @abstractmethod
    def set_input_file_memory(self) -> None:
        """
        Set the input_file_memory attribute.
        """
        pass

    @abstractmethod
    def execute_incore(self):
        """
        Execute a job incore.
        """
        pass

    @abstractmethod
    def execute_queue(self):
        """
        Execute a job to the server's queue.
        """
        pass

    def execute(self) -> None:
        """
        Execute a job.
        The execution type could be 'incore', 'queue', or 'pipe'.

        An 'incore' execution type assumes a single job (if more are given, only the first one will be executed),
        and executes the job in the same CPU process as ARC (i.e., Python waits for the response).

        A 'queue' execution type assumes a single job (if more are given, only the first one will be executed),
        and submits that single job to the server queue. The server could be either remote (accessed via SSH) or local.
        The scheduler saves its restart file first, except for an adapter whose queue method runs the job locally.

        A 'pipe' execution type assumes an array of jobs and submits several ARC instances (workers)
        with an HDF5 file that contains specific directions.
        The output is returned within the HDF5 file.
        The new ARC instance, representing a single worker, will run all of its jobs incore.

        Connection sharing: for remote-queue jobs we lease one
        :class:`SSHClient` from the process-global pool
        (:mod:`arc.job.ssh_pool`) and reuse it for both file upload and
        qsub/sbatch submission within this call. Across an entire ARC
        run, every remote job for a given server reuses the *same*
        pooled client — 100 TS guess opts share one paramiko Transport
        instead of opening 200. Pipe mode currently can't bundle these
        (``should_use_pipe`` refuses non-``local`` servers, see
        ``arc/job/pipe/pipe_coordinator.py:77``); the pool is the
        leverage available short of full remote-pipe support.
        """
        execution_type = JobExecutionTypeEnum(self.execution_type)
        submits = self.submits_to_queue()
        if submits:
            ignored_ids = tuple(getattr(self, '_submission_ignored_job_ids', ())) + self.read_submissions()
            self._submission_ignored_job_ids = tuple(dict.fromkeys(ignored_ids))
            checkpoint = getattr(self, '_before_queue_submit', None)
            if checkpoint is not None:
                checkpoint()
        use_shared_ssh = (
            execution_type == JobExecutionTypeEnum.queue
            and self.server is not None
            and self.server != 'local'
            and not self.testing
        )
        if use_shared_ssh:
            with get_default_pool().borrow(self.server) as ssh:
                self._shared_ssh = ssh
                try:
                    self._dispatch_execution(execution_type)
                finally:
                    # Pool retains the SSHClient; clearing the attr
                    # just prevents a later code path on this adapter
                    # from grabbing a stale reference if the pool
                    # subsequently reaps and reopens the connection.
                    self._shared_ssh = None
        else:
            self._dispatch_execution(execution_type)
        if submits and self.job_id:
            self.record_submission()
        if self.job_status[0] != SUBMISSION_UNKNOWN:
            self._submission_ignored_job_ids = ()
        if not self.restarted:
            self.write_initiated_job_to_csv_file()

    def submits_to_queue(self) -> bool:
        """Whether this job goes to a queue. The queue methods of the adapters listed here run locally instead."""
        return JobExecutionTypeEnum(self.execution_type) == JobExecutionTypeEnum.queue and self.job_adapter not in (
            'autotst', 'heuristics', 'kinbot', 'linear', 'openbabel', 'pyscf', 'torchani')

    def read_submissions(self) -> tuple[str, ...]:
        """
        Read the IDs of the earlier jobs that were submitted from this job's folder to its server.

        ``recover_submission()`` must not use them: the ID of the job it looks for may be among them.

        Returns:
            tuple[str, ...]: The IDs, without this job's present one and without a line that was cut.
        """
        path = os.path.join(self.local_path, SUBMISSIONS_FILE_NAME)
        try:
            with open(path, errors='replace') as f:
                job_ids = [line.split('\t')[0] for line in f if line.endswith(f'\t{self.server}\n')]
        except FileNotFoundError:
            return ()
        except OSError as e:
            logger.warning(f'Could not read the earlier submissions of {self.job_name} in {path}: {e}')
            return ()
        return tuple(job_id for job_id in job_ids if job_id != str(self.job_id))

    def record_submission(self) -> None:
        """Add this submission to the file in the job's folder that ``read_submissions()`` reads."""
        path = os.path.join(self.local_path, SUBMISSIONS_FILE_NAME)
        try:
            with open(path, 'a+', errors='replace') as f:
                f.seek(0)
                content = f.read()
                line_end = '\n' if content and not content.endswith('\n') else ''
                line = f'{self.job_id}\t{self.server}'
                f.write(line_end if line in content.splitlines() else f'{line_end}{line}\n')
        except OSError as e:
            logger.warning(f'Could not record job ID {self.job_id} of {self.job_name} in {path}: {e}')

    def _open_or_borrow_ssh(self) -> ContextManager[SSHClient]:
        """Return a context manager yielding an :class:`SSHClient` for ``self.server``,
        in priority order:

        1. ``self._shared_ssh`` if set — the per-call client :meth:`execute` leased.
           Available within the upload+submit window.
        2. The process-global pool, through
           :func:`arc.job.ssh_pool.borrow_ssh_client` — the single borrow path every
           SSH caller in ARC shares, which keeps one client alive across jobs for the
           run's lifetime so the hot status-poll loop reuses connections, and which
           falls back to a one-shot client when the lease itself fails.

        Exiting the context does not close a client obtained either way; the pool
        retains ownership, and the fallback closes only the client it opened itself.

        Returns: ContextManager[SSHClient]
            A context manager yielding a connected client for ``self.server``.
        """
        shared = getattr(self, '_shared_ssh', None)
        if shared is not None:
            return nullcontext(shared)
        return borrow_ssh_client(self.server)

    def set_aside_old_results(self) -> bool:
        """
        Rename the result files that an earlier job left in the folder of this job, just before the submission.
        Else a job that writes no output is judged by the old file, and its energy and geometry are taken as new.

        These are the files that ARC downloads, the output file, and the stdout, stderr and log files of the queue.
        A file that was uploaded for this job (its input, a checkfile, ``data.hdf5``) stays, and so does a local file
        that it was copied from, which a second start of the job copies again. Nothing is deleted: the new name is
        ``old_<time>_<name>``. For a checkfile it still ends with ``.chk``, so that the clean-up finds it.
        A job with no server has no folder to look in. Its queue method reports the missing server.

        Returns:
            bool: Whether no old result is left. If ``False``, the job must not be submitted.
        """
        if self.server is None:
            return True
        names = {dl_file['file_name'] for dl_file in self.files_to_download} | {'out.txt', 'err.txt', 'job.log'}
        names |= {output_filenames[self.job_adapter]} if self.job_adapter in output_filenames else set()
        names = sorted(names - {up_file['file_name'] for up_file in self.files_to_upload})
        prefix = f'old_{datetime.datetime.now():%y%m%d_%H%M%S_%f}_'
        folder = self.local_path if self.server == 'local' else self.remote_path
        try:
            if self.server == 'local':
                sources = [os.path.realpath(up_file['local']) for up_file in self.files_to_upload]
                moved = [name for name in names if os.path.isfile(os.path.join(folder, name))
                         and os.path.realpath(os.path.join(folder, name)) not in sources]
                for name in moved:
                    os.rename(os.path.join(folder, name), os.path.join(folder, prefix + name))
            else:
                with self._open_or_borrow_ssh() as ssh:
                    moved = ssh.rename_files(remote_path=folder, file_names=names, prefix=prefix)
        except (OSError, ServerError) as e:
            logger.error(f'Not submitting job {self.job_name} of {self.species_label}: an old result in {folder} on '
                         f'{self.server} could not be set aside. Got: {e}')
            return False
        if moved:
            logger.info(f'The folder {folder} of job {self.job_name} on {self.server} held results of an earlier job. '
                        f'Renamed {", ".join(moved)} to {prefix}*.')
        return True

    def _dispatch_execution(self, execution_type: JobExecutionTypeEnum) -> None:
        """Inner body of :meth:`execute`, factored out so the SSH-share
        wrapper around it stays small and readable."""
        self.upload_files()
        if execution_type == JobExecutionTypeEnum.incore:
            self.initial_time = datetime.datetime.now()
            self.job_status[0] = 'running'
            self.execute_incore()
            self.job_status[0] = 'done'
            self.job_status[1]['status'] = 'done'
            self.final_time = datetime.datetime.now()
            self.determine_run_time()
        elif execution_type == JobExecutionTypeEnum.queue:
            if self.submits_to_queue() and not self.set_aside_old_results():
                self.job_status[0], self.job_id = 'errored', 0
            else:
                self.execute_queue()
        elif execution_type == JobExecutionTypeEnum.pipe:
            raise ValueError('Pipe execution is handled at the Scheduler level. '
                             'JobAdapters inside a pipe must be executed by the worker '
                             "with execution_type='incore'.")

    def legacy_queue_execution(self, ssh: SSHClient | None = None) -> None:
        """
        Execute a job to the server's queue.
        The server could be either "local" or remote.
        A job that is submitted again has the ID of its deleted copy, which is ignored: the queue may still list it.

        ``ssh`` is an explicitly-passed shared connection. When ``None``
        we route through :meth:`_open_or_borrow_ssh` which prefers
        ``self._shared_ssh`` (set by :meth:`execute`), then the
        process-global pool, then opens fresh.
        """
        self._log_job_execution()
        ignored_ids = tuple(getattr(self, '_submission_ignored_job_ids', ())) + ((str(self.job_id),) if self.job_id else ())
        earlier = {'ignored_job_ids': ignored_ids} if ignored_ids else dict()
        # Submit to queue, differentiate between local (same machine using its queue) and remote servers.
        if self.server != 'local':
            if ssh is not None:
                self.job_status[0], self.job_id = ssh.submit_job(remote_path=self.remote_path, **earlier)
            else:
                with self._open_or_borrow_ssh() as borrowed:
                    self.job_status[0], self.job_id = borrowed.submit_job(remote_path=self.remote_path, **earlier)
        else:
            # submit to the local queue
            self.job_status[0], self.job_id = submit_job(path=self.local_path, **earlier)

    def recover_submission(self) -> None:
        """
        Look in the queue for this job, whose submission gave no job ID and no usable answer from the queue.

        Sets the job's status to ``'running'`` with its job ID if it is in the queue, to ``'initializing'`` if it is
        not, so that it may be submitted again, and leaves it as ``SUBMISSION_UNKNOWN`` if there is still no answer.
        """
        cluster_soft = servers[self.server]['cluster_soft']
        try:
            with open(os.path.join(self.local_path, submit_filenames[cluster_soft])) as script:
                names = set(re.findall(DIALECTS[cluster_soft.lower()].directive, script.read(), re.MULTILINE))
            expected_name = names.pop().strip('"\'') if len(names) == 1 else None
        except OSError as e:
            expected_name = self.job_server_name
            logger.warning(f'Using saved queue name {expected_name} for {self.job_name}: {e}')
        earlier = {'ignored_job_ids': tuple(getattr(self, '_submission_ignored_job_ids', ()))}
        try:
            if self.server != 'local':
                with queue_query_connection(self.server), self._open_or_borrow_ssh() as ssh:
                    recovered = ssh.recover_submission(remote_path=self.remote_path, expected_name=expected_name, **earlier)
            else:
                recovered = recover_submission(path=self.local_path, expected_name=expected_name, **earlier)
        except QueueQueryError as e:
            logger.warning(f'Could not look for job {self.job_name} on {self.server}. Got: {e}')
            recovered = SUBMISSION_UNKNOWN, None
        self.job_status[0], self.job_id = recovered or ('initializing', None)
        if self.job_id:
            self.record_submission()

    def set_job_shell_file_to_upload(self) -> dict:
        """
        The HTCondor cluster software does not allow, to the best of our understanding,
        to include sell commands in its submit script. As a result, often an additional
        ``job.sh`` file is required. This method generalizes such cases for all cluster software
        and will search within ARC's ``submit_scripts`` dictionary for a respective server and a
        respective ESS to see whether an additional ``<ess>_job`` key is available, where ``<ess>`` is
        the actual ESS name, e.g., ``gaussian_job``.
        This file will be uploaded to the server simply as ``job.sh`` and will be set as executable.

        Returns:
            dict: A file representation.
        """
        file_name, script_key = 'job.sh', f'{self.job_adapter}_job'
        if self.server in submit_scripts.keys() and script_key in submit_scripts[self.server].keys():
            file_content = submit_scripts[self.server][script_key].format(un='$USER', cpus=self.cpu_cores)
            with open(os.path.join(self.local_path, file_name), 'w') as f:
                f.write(file_content)
                if self.server == 'local':
                    change_mode(mode='+x', file_name=file_name, path=self.local_path)
            return self.get_file_property_dictionary(file_name=file_name, make_x=True)

    def write_submit_script(self) -> None:
        """
        Write a submit script to execute the job.
        """
        if self.server is None:
            return
        if self.max_job_time > 9999 or self.max_job_time <= 0:
            self.max_job_time = 120
        architecture = ''
        if self.server.lower() == 'pharos':
            # here we're hard-coding ARC for Pharos, a Green Group server at MIT.
            # If your server has different node architectures, implement something similar here.
            architecture = '\n#$ -l harpertown' if self.cpu_cores <= 8 else '\n#$ -l magnycours'

        # Extract the 'queue' dictionary from servers[self.server], defaulting to an empty dictionary if 'queue' is not a key
        default_queue, _ = next(iter(servers[self.server].get('queues', {}).items()), (None, None))
        if default_queue and default_queue not in self.attempted_queues:
            self.attempted_queues.append(default_queue)

        submit_script = submit_scripts[self.server][self.job_adapter]

        queue = self.queue if self.queue is not None else default_queue

        format_params = {
            "name": self.job_server_name,
            "un": servers[self.server]['un'],
            "queue": queue,
            "t_max": self.format_max_job_time(time_format=t_max_format[servers[self.server]['cluster_soft']]),
            "memory": int(self.submit_script_memory) if isinstance(self.submit_script_memory, (int, float)) else self.submit_script_memory,
            "cpus": self.cpu_cores,
            "architecture": architecture,
            "max_task_num": self.workers,
            "arc_path": ARC_PATH,
            "hdf5_path": os.path.join(self.remote_path, 'data.hdf5'),
            "pwd": self.remote_path if self.server.lower() != 'local' else self.local_path,
        }

        if queue is None:
            logger.debug(f'Queue not defined for server {self.server}. '
                         f'Assuming the queue name is defined in your submit.py script.')
            del format_params['queue']

        try:
            submit_script = submit_script.format(**format_params)
        except KeyError:
            submit_scripts_for_printing = {server: [software for software in values.keys()]
                                           for server, values in submit_scripts.items()}
            logger.error(f'Could not find submit script for server {self.server} and software {self.job_adapter}.'
                         f'\nMake sure your submit scripts (under arc/job/submit.py) are updated with the servers '
                         f'and software defined in arc/settings.py\n'
                         f'Alternatively, It is possible that you defined parameters in curly braces (e.g., {{PARAM}}) '
                         f'in your submit script/s. To avoid error, replace them with double curly braces (e.g., '
                         f'{{{{PARAM}}}} instead of {{PARAM}}.\nIdentified the following submit scripts:\n'
                         f'{submit_scripts_for_printing}')
            raise

        with open(os.path.join(self.local_path, submit_filenames[servers[self.server]['cluster_soft']]), 'w') as f:
            f.write(submit_script)

    def readable_checkfile(self, checkfile: str | None) -> str | None:
        """
        Report the checkfile this adapter may read as an initial guess, or ``None`` for one it may not.

        ``Scheduler`` hands every job the checkfile its species holds, whichever ESS wrote it, so a
        species optimized in one ESS reaches an adapter of another carrying orbitals that adapter
        cannot read: an ORCA ``input.gbw`` uploaded to Gaussian as ``check.chk`` and read with
        ``guess=read`` is not a Gaussian checkpoint file. Each ESS names its orbitals file, so the
        base name identifies the ESS that wrote it: a checkfile whose base name is neither this
        adapter's ``check_file_name`` nor the ``<prefix>_<check_file_name>`` form ARC itself writes
        when it keeps a directed rotor's orbitals aside is refused here and logged, and the job runs
        from its own initial guess.

        A path that names no file, and one naming an empty file, are refused for the same reason:
        ``SSHClient.download_file`` leaves a zero-byte file behind where the download failed, and
        an SCF handed one either errors or starts from the guess it would have started from
        anyway, while the job's input claims to read orbitals it does not have.

        This is a test of what the file is, not of where it is: the base name says which ESS wrote
        it and the size says whether it holds anything, and neither the directory the path points
        into nor the path's relation to the project directory is examined here.

        Args:
            checkfile (str, optional): The path of the checkfile offered to this job.

        Returns: str | None
            The checkfile path when this adapter's ESS wrote it and it holds orbitals, else ``None``.
        """
        if checkfile is None:
            return None
        base_name = os.path.basename(checkfile)
        if base_name != self.check_file_name and not base_name.endswith(f'_{self.check_file_name}'):
            logger.info(f'Not reading {checkfile} as an initial guess for a {self.job_adapter} job: '
                        f'{self.job_adapter} reads a {self.check_file_name} file.')
            return None
        if not os.path.isfile(checkfile):
            logger.info(f'Not reading {checkfile} as an initial guess for a {self.job_adapter} job: '
                        f'the path names no file.')
            return None
        if not os.path.getsize(checkfile):
            logger.info(f'Not reading {checkfile} as an initial guess for a {self.job_adapter} job: '
                        f'the file is empty, which is what a failed download leaves behind.')
            return None
        return checkfile

    def set_file_paths(self) -> None:
        """
        Set local and remote job file paths.

        The remote path is rooted at the server's ``path`` setting, joined with the user name,
        and is used verbatim: a path is a path on the server, and the case it is written in is
        the case it has there. A server with no ``path`` gets a path relative to the SSH login
        directory, which is where both the remote shell and SFTP resolve it, and which
        :meth:`_warn_about_a_relative_remote_path` reports once per server.
        """
        folder_name = 'TS_guesses' if self.reactions is not None else 'TSs' if self.species[0].is_ts else 'Species'
        if self.run_multi_species == False:
            self.local_path = os.path.join(self.project_directory, 'calcs', folder_name, self.species_label, self.job_name)
        else:
            self.local_path = os.path.join(self.project_directory, 'calcs', folder_name, self.species[0].multi_species, self.job_name)
        self.local_path_to_output_file = os.path.join(self.local_path, settings['output_filenames'][self.job_adapter]) \
            if self.job_adapter in settings['output_filenames'] else 'output.out'
        self.local_path_to_orbitals_file = os.path.join(self.local_path, 'orbitals.fchk')
        self.local_path_to_check_file = os.path.join(self.local_path, self.check_file_name)
        self.local_path_to_hess_file = os.path.join(self.local_path, 'input.hess')
        self.local_path_to_xyz = None

        # exist_ok rather than a prior isdir() check: another job being set up concurrently can create
        # this directory between the check and the call, which raised FileExistsError.
        os.makedirs(self.local_path, exist_ok=True)

        if self.server is not None:
            # Parentheses don't play well in folder names:
            species_name_remote = self.species_label if isinstance(self.species_label, str) else self.species[0].multi_species
            species_name_remote = species_name_remote.replace('(', '_').replace(')', '_')
            path = servers[self.server].get('path') or ''
            if path:
                path = os.path.join(path, servers[self.server]['un'])
            elif self.server != 'local':
                self._warn_about_a_relative_remote_path(self.server)
            self.remote_project_path = os.path.join(path, 'runs', 'ARC_Projects', self.project)
            self.remote_path = os.path.join(self.remote_project_path, species_name_remote, self.job_name)

        self.set_additional_file_paths()

    @staticmethod
    def _warn_about_a_relative_remote_path(server: str) -> None:
        """
        Report, once per server per run, that the server's remote job paths are not absolute.

        Args:
            server (str): The server name.
        """
        if server in _SERVERS_WARNED_ABOUT_A_RELATIVE_REMOTE_PATH:
            return
        _SERVERS_WARNED_ABOUT_A_RELATIVE_REMOTE_PATH.add(server)
        logger.warning(f'Server "{server}" has no "path" entry in the settings, so its remote job '
                       f'directories are relative to the SSH login directory. Jobs whose input '
                       f'file must name a path on the server, such as Orca NEB, cannot run that '
                       f'way and will refuse. Set "path" for this server to the directory holding '
                       f'the user directories, e.g. "/home".')

    def upload_files(self, ssh: SSHClient | None = None) -> None:
        """
        Upload the relevant files for the job.

        ``ssh`` is an explicitly-passed shared connection. When ``None``
        we route through :meth:`_open_or_borrow_ssh` which prefers
        ``self._shared_ssh`` (set by :meth:`execute`), then the
        process-global pool, then opens fresh.
        """
        if not self.testing:
            if self.execution_type != 'incore' and self.server != 'local':
                # If the job execution type is incore, then no need to upload any files.
                # Also, even if the job is submitted to the que, no need to upload files if the server is local.
                if ssh is not None:
                    self._upload_with_ssh(ssh)
                else:
                    with self._open_or_borrow_ssh() as borrowed:
                        self._upload_with_ssh(borrowed)
            else:
                # running locally, just copy the check file, if exists, to the job folder
                for up_file in self.files_to_upload:
                    if up_file['file_name'] in [self.check_file_name, self.guess_file_name]:
                        try:
                            shutil.copyfile(src=up_file['local'],
                                            dst=os.path.join(self.local_path, up_file['file_name']))
                        except shutil.SameFileError:
                            pass
            self.initial_time = datetime.datetime.now()

    def _upload_with_ssh(self, ssh: SSHClient) -> None:
        """SFTP-put every entry in ``self.files_to_upload`` over an open client.

        Factored out of :meth:`upload_files` so the with-shared vs.
        with-new code paths share one body — adding a future per-file
        knob (compression, retry, throttle) lands in one place.
        """
        for up_file in self.files_to_upload:
            logger.debug(f"Uploading {up_file['file_name']} source {up_file['source']} to {self.server}")
            if up_file['source'] == 'path':
                ssh.upload_file(remote_file_path=up_file['remote'], local_file_path=up_file['local'])
            elif up_file['source'] == 'input_files':
                ssh.upload_file(remote_file_path=up_file['remote'], file_string=up_file['local'])
            else:
                raise ValueError(f"Unclear file source for {up_file['file_name']}. Should either be 'path' or "
                                 f"'input_files', got: {up_file['source']}")
            if up_file['make_x']:
                ssh.change_mode(mode='+x', file_name=up_file['file_name'], remote_path=self.remote_path)

    def download_files(self) -> None:
        """
        Download the relevant files.
        """
        if not self.testing:
            if self.execution_type != 'incore' and self.server != 'local':
                # If the job execution type is incore, then no need to download any files.
                # Also, even if the job is submitted to the que, no need to download files if the server is local.
                with self._open_or_borrow_ssh() as ssh:
                    for dl_file in self.files_to_download:
                        ssh.download_file(remote_file_path=dl_file['remote'], local_file_path=dl_file['local'])
                    self.set_initial_and_final_times(ssh=ssh)
            elif self.server == 'local':
                self.set_initial_and_final_times()
        self.final_time = self.final_time or datetime.datetime.now()

    def remove_remote_files(self) -> None:
        """
        Remove the job's remote work directory, to keep cluster quota in check.

        This is the remote-cleanup entry point for a job. ARC's own job flow does not call it:
        no job removes its remote work directory today, and the caller that will is added
        separately, which is why a run still leaves its remote directories behind.

        Does nothing for a local server or when no remote path has been set.
        """
        if self.server is None or self.server == 'local' or not self.remote_path:
            return
        with self._open_or_borrow_ssh() as ssh:
            ssh.remove_dir(remote_path=self.remote_path)

    def set_initial_and_final_times(self, ssh: SSHClient | None = None):
        """
        Set the end time of the job.

        Args:
            ssh (SSHClient, optional): The SSHClient object instance.
        """
        # filenames_dict = input_filenames if initial else output_filenames
        # touched_file_name = 'initial_time' if initial else 'final_time'
        initial_time, final_time = None, None
        if ssh is not None:
            initial_time = ssh.get_last_modified_time(remote_file_path_1=os.path.join(self.remote_path,
                                                                                      'initial_time'))
            for dl_file in self.files_to_download:
                if dl_file['file_name'] == output_filenames[self.job_adapter]:
                    final_time = ssh.get_last_modified_time(
                        remote_file_path_1=os.path.join(self.remote_path, 'final_time'),
                        remote_file_path_2=dl_file['remote'],
                    )
                    break
        elif self.server == 'local':
            initial_time = get_last_modified_time(file_path_1=os.path.join(self.local_path, 'initial_time'))
            final_time = get_last_modified_time(
                file_path_1=os.path.join(self.local_path, 'final_time'),
                file_path_2=os.path.join(self.local_path, output_filenames[self.job_adapter]),
            )
        self.initial_time = initial_time or self.initial_time
        self.final_time = final_time or datetime.datetime.now()

    def determine_run_time(self):
        """
        Determine the run time. Update self.run_time and round to seconds.
        """
        if self.initial_time is not None and self.final_time is not None:
            time_delta = self.final_time - self.initial_time
            remainder = time_delta.microseconds > 5e5
            self.run_time = datetime.timedelta(seconds=time_delta.seconds + remainder)
        else:
            self.run_time = None

    @staticmethod
    def _rotate_csv_if_needed(csv_path: str, max_lines: int = 10000, line_count: int | None = None) -> None:
        """
        Rotate a CSV file if it reaches or exceeds ``max_lines`` lines (including the header).
        The archived file is renamed with a timestamp suffix in the same directory.
        A fresh file (with headers) will be created by the caller as needed.

        Args:
            csv_path (str): The path to the CSV file.
            max_lines (int): The maximum number of lines before rotation is triggered.
            line_count (int, optional): Pre-computed line count to avoid re-reading the file.
        """
        if not os.path.isfile(csv_path):
            return
        if line_count is None:
            with open(csv_path, 'r') as f:
                line_count = sum(1 for _ in f)
        if line_count >= max_lines:
            local_time = datetime.datetime.now().strftime("%d_%m_%y")
            base, ext = os.path.splitext(csv_path)
            archive_path = f"{base}.old.{local_time}{ext}"
            try:
                os.rename(csv_path, archive_path)
            except FileNotFoundError:
                pass  # Another process already rotated the file.

    def make_job_list(self) -> str:
        """Make initiated_jobs.csv with its header if it is missing or of a very old version, and return its path."""
        local_arc_path_ = local_arc_path if os.path.isdir(local_arc_path) else ARC_PATH
        csv_path = os.path.join(local_arc_path_, 'initiated_jobs.csv')
        if os.path.isfile(csv_path):
            # Check that this is the updated version.
            with open(csv_path, 'r') as f:
                d_reader = csv.DictReader(f)
                headers = d_reader.fieldnames
            if 'comments' in headers:
                os.remove(csv_path)
        if not os.path.isfile(csv_path):
            with open(csv_path, 'w') as f:
                writer = csv.writer(f, dialect='excel')
                row = ['job_num', 'project', 'species_label', 'job_type', 'is_ts', 'charge', 'multiplicity',
                       'job_name', 'job_id', 'server', 'job_adapter', 'memory', 'level']
                writer.writerow(row)
        return csv_path

    def _set_job_number(self):
        """
        Used as the entry number in the database, as well as the job name on the server.
        Also sets other attributes: job_name, job_server_id.
        This is not an abstract method and should not be overwritten.
        The count of initiated_jobs.csv starts again when it is archived or deleted, the numbers of a project must not.
        """
        csv_path = self.make_job_list()
        with open(csv_path, 'r') as f:
            reader = csv.reader(f, dialect='excel')
            line_count = 0
            job_num = 0
            for _ in reader:
                line_count += 1
                job_num += 1
                if job_num == 100000:
                    job_num = 0
        folders = glob.glob(os.path.join('*', '*', '*_a*'), root_dir=os.path.join(self.project_directory, 'calcs'),
                            include_hidden=True)
        self.job_num = max(job_num, raise_highest_job_number(self.project_directory, folders) + 1)
        raise_highest_job_number(self.project_directory, [f'a{self.job_num}'])
        # Rotate after counting to avoid a second full read of the file.
        self._rotate_csv_if_needed(csv_path, max_lines=10000, line_count=line_count)
        # 2. Set other related attributes job_name and job_server_name.
        self.job_server_name = self.job_server_name or 'a' + str(self.job_num)
        if self.conformer is not None and self.job_name is None:
            self.job_name = get_conformer_job_name(self.job_type, self.conformer)
        elif self.tsg is not None and (self.job_name is None or 'tsg_a' in self.job_name):
            if self.job_name is not None:
                logger.warning(f'Replacing job name {self.job_name} with tsg{self.conformer}')
            self.job_name = f'tsg{self.tsg}'
        elif self.job_name is None:
            self.job_name = f'{self.job_type}_{self.job_server_name}'
        # 3. Set job_id.
        self.job_id = self.job_num if self.execution_type == 'incore' and self.job_id is None else self.job_id

    def write_initiated_job_to_csv_file(self):
        """
        Write an initiated ARC job into the initiated_jobs.csv file.
        """
        if not self.testing:
            with open(self.make_job_list(), 'a') as f:
                writer = csv.writer(f, dialect='excel')
                row = [self.job_num, self.project, self.species_label, self.job_type, self.is_ts, self.charge,
                       self.multiplicity, self.job_name, self.job_id, self.server, self.job_adapter,
                       self.job_memory_gb, str(self.level)]
                writer.writerow(row)

    def write_completed_job_to_csv_file(self):
        """
        Write a completed ARCJob into the completed_jobs.csv file.
        """
        if not self.testing:
            if self.job_status[0] != 'done' or self.job_status[1]['status'] != 'done':
                self.determine_job_status()
            local_arc_path_ = local_arc_path if os.path.isdir(local_arc_path) else ARC_PATH
            csv_path = os.path.join(local_arc_path_, 'completed_jobs.csv')
            self._rotate_csv_if_needed(csv_path)
            if os.path.isfile(csv_path):
                # check that this is the updated version
                with open(csv_path, 'r') as f:
                    d_reader = csv.DictReader(f)
                    headers = d_reader.fieldnames
                if 'comments' in headers:
                    os.remove(csv_path)
            if not os.path.isfile(csv_path):
                # Check file, make index file and write headers if file doesn't exist.
                with open(csv_path, 'w') as f:
                    writer = csv.writer(f, dialect='excel')
                    row = ['job_num', 'project', 'species_label', 'job_type', 'is_ts', 'charge', 'multiplicity',
                           'job_name', 'job_id', 'server', 'job_adapter', 'memory', 'level', 'initial_time',
                           'final_time', 'run_time', 'job_status_(server)', 'job_status_(ESS)',
                           'ESS troubleshooting methods used']
                    writer.writerow(row)
            csv_path = os.path.join(local_arc_path_, 'completed_jobs.csv')
            with open(csv_path, 'a') as f:
                writer = csv.writer(f, dialect='excel')
                job_type = self.job_type
                if self.fine:
                    job_type += ' (fine)'
                row = [self.job_num, self.project, self.species_label, job_type, self.is_ts, self.charge,
                       self.multiplicity, self.job_name, self.job_id, self.server, self.job_adapter,
                       self.job_memory_gb, str(self.level), self.initial_time, self.final_time,
                       self.run_time, self.job_status[0], self.job_status[1]['status'], self.ess_trsh_methods]
                writer.writerow(row)

    def set_cpu_and_mem(self):
        """
        Set cpu and memory based on ESS and cluster software.
        This is not an abstract method and should not be overwritten.
        """
        max_cpu = servers[self.server].get('cpus', None) if self.server is not None else 8  # Max cpus per node on server
        # Set to 8 if user did not specify cpu in settings and in ARC input file.
        job_cpu_cores = default_job_settings.get('job_cpu_cores', 8)
        if max_cpu is not None and job_cpu_cores > max_cpu:
            job_cpu_cores = max_cpu
        self.cpu_cores = self.cpu_cores or job_cpu_cores
        max_mem = servers[self.server].get('memory', None) if self.server is not None else 32.0  # Max memory per node in GB.
        job_max_server_node_memory_allocation = default_job_settings.get('job_max_server_node_memory_allocation', 0.95)
        if max_mem is not None and self.job_memory_gb > max_mem * job_max_server_node_memory_allocation:
            logger.warning(f'The memory for job {self.job_name} using {self.job_adapter} ({self.job_memory_gb} GB) '
                           f'exceeds {100 * job_max_server_node_memory_allocation}% of the the maximum node memory on '
                           f'{self.server}. Setting it to {job_max_server_node_memory_allocation * max_mem:.2f} GB.')
            self.job_memory_gb = job_max_server_node_memory_allocation * max_mem
            total_submit_script_memory_mib = math.ceil(self.job_memory_gb * MEMORY_GB_TO_MIB * CAPPED_JOB_MEMORY_OVERHEAD)
            self.job_status[1]['keywords'].append('max_total_job_memory')  # Useful info when troubleshooting.
        else:
            total_submit_script_memory_mib = math.ceil(self.job_memory_gb * MEMORY_GB_TO_MIB * DEFAULT_JOB_MEMORY_OVERHEAD)
        self.submit_script_memory_mib = total_submit_script_memory_mib
        # Determine amount of memory in submit script based on cluster job scheduling system.
        cluster_software = servers[self.server].get('cluster_soft').lower() if self.server is not None else None
        if cluster_software in ['oge', 'sge', 'htcondor']:
            # ARC uses MiB internally and passes that integer consistently to scheduler templates.
            self.submit_script_memory = total_submit_script_memory_mib
        if cluster_software in ['pbs']:
            # ARC keeps the PBS request in MiB as well. The template still uses
            # an "mb" suffix, but the integer is derived from the same base-2
            # MiB count used everywhere else in ARC.
            self.submit_script_memory = total_submit_script_memory_mib
        elif cluster_software in ['slurm']:
            # In Slurm, "#SBATCH --mem-per-cpu=2000" is a per-core request, so
            # we divide ARC's total MiB budget across the requested cores.
            self.submit_script_memory = math.ceil(total_submit_script_memory_mib / self.cpu_cores)
        self.set_input_file_memory()

    def args_with_scan_res(self) -> dict:
        """
        Get the job args, with the scan resolution if the job was given one: its initializer moves it out of them.

        Returns:
            dict: The args, or a copy of them that has ``scan_res`` under ``'trsh'``.
        """
        if self.job_type != 'scan' or not getattr(self, 'scan_res_from_args', False):
            return self.args
        return {**self.args, 'trsh': {**self.args['trsh'], 'scan_res': self.scan_res}}

    def as_dict(self) -> dict:
        """
        A helper function for dumping this object as a dictionary, used for saving in the restart file.

        ``restricted_used``, the SCF reference this job's input declared, is included when the job
        composed an input file. It is the one entry that cannot be recomputed on restore: rebuilding
        the adapter re-composes the input from the species' current state, so a job queued before a
        reference decision changed would otherwise come back describing a reference it never ran.
        """
        job_dict = dict()
        job_dict['job_adapter'] = self.job_adapter
        job_dict['project'] = self.project
        job_dict['project_directory'] = self.project_directory
        job_dict['job_type'] = self.job_type
        job_dict['args'] = self.args_with_scan_res()
        if self.bath_gas is not None:
            job_dict['bath_gas'] = self.bath_gas
        if self.checkfile is not None:
            job_dict['checkfile'] = self.checkfile
        if self.conformer is not None:
            job_dict['conformer'] = self.conformer
        if self.constraints is not None:
            job_dict['constraints'] = self.constraints
        job_dict['cpu_cores'] = self.cpu_cores
        if self.dihedrals is not None:
            job_dict['dihedrals'] = self.dihedrals
        if getattr(self, 'directed_scan_type', None) is not None:
            job_dict['directed_scan_type'] = self.directed_scan_type
        job_dict['ess_settings'] = self.ess_settings
        if isinstance(self.ess_trsh_methods, list) and self.ess_trsh_methods:
            job_dict['ess_trsh_methods'] = self.ess_trsh_methods
        job_dict['execution_type'] = self.execution_type
        if self.fine:
            job_dict['fine'] = self.fine
        if self.initial_time is not None:
            job_dict['initial_time'] = str(self.initial_time)
        if self.irc_direction is not None:
            job_dict['irc_direction'] = self.irc_direction
        job_dict['job_id'] = self.job_id
        job_dict['job_memory_gb'] = float(self.job_memory_gb)
        job_dict['job_name'] = self.job_name
        job_dict['job_num'] = self.job_num
        job_dict['job_server_name'] = self.job_server_name
        job_dict['job_status'] = self.job_status
        if getattr(self, '_submission_ignored_job_ids', ()):
            job_dict['submission_ignored_job_ids'] = list(self._submission_ignored_job_ids)
        job_dict['level'] = self.level.as_dict() if self.level is not None else None
        job_dict['max_job_time'] = self.max_job_time
        if self.queue is not None:
            job_dict['queue'] = self.queue
        if self.attempted_queues:
            job_dict['attempted_queues'] = list(self.attempted_queues)
        if self.reactions is not None:
            job_dict['reaction_indices'] = [reaction.index for reaction in self.reactions]
        if self.rotor_index is not None:
            job_dict['rotor_index'] = self.rotor_index
        if self.server is not None:
            job_dict['server'] = self.server
        if isinstance(self.server_nodes, dict) and self.server_nodes:
            job_dict['server_nodes'] = self.server_nodes
        restricted_used = getattr(self, 'restricted_used', None)
        if isinstance(restricted_used, (bool, list)):
            job_dict['restricted_used'] = restricted_used
        if self.species is not None:
            job_dict['species_labels'] = [species.label for species in self.species]
        job_dict['times_rerun'] = self.times_rerun
        if self.torsions is not None:
            job_dict['torsions'] = self.torsions
        if self.tsg is not None:
            job_dict['tsg'] = self.tsg
        if self.xyz is not None:
            job_dict['xyz'] = self.xyz
        return job_dict

    def format_max_job_time(self, time_format: str) -> str:
        """
        Convert the max_job_time attribute into a format supported by the server cluster software.

        Args:
            time_format (str): Either ``'days'`` (e.g., 5-0:00:00) or ``'hours'`` (e.g., 120:00:00).

        Returns: str
            The formatted maximum job time string.
        """
        t_delta = datetime.timedelta(hours=self.max_job_time)
        if time_format == 'days':
            # e.g., 5-0:00:00
            t_max = f'{t_delta.days}-{datetime.timedelta(seconds=t_delta.seconds)}'
        elif time_format == 'hours':
            # e.g., 120:00:00
            h, s = divmod(t_delta.seconds, 3600)
            h += t_delta.days * 24
            t_max = f"{h}:{':'.join(str(datetime.timedelta(seconds=s)).split(':')[1:])}"
        else:
            raise JobError(f"Could not determine a format for maximal job time.\n Format is determined by "
                           f"{t_max_format}, but got {servers[self.server]['cluster_soft']} for {self.server}")
        return t_max

    def delete(self):
        """
        Delete a running Job.
        """
        logger.debug(f'Deleting job {self.job_name} for {self.species_label}')
        if self.server != 'local':
            logger.debug(f'deleting job on {self.server}...')
            with self._open_or_borrow_ssh() as ssh:
                ssh.delete_job(self.job_id)
        else:
            logger.debug('deleting job locally...')
            delete_job(job_id=self.job_id)

    def determine_job_status(self) -> bool:
        """
        Determine the Job's status. Updates self.job_status.

        When the server's queue cannot be read, the job keeps the status it had, so the next poll checks it again,
        and the error is kept in ``last_queue_query_error`` for the scheduler's outage record.

        Returns:
            bool: ``False`` if the queue could not be read and the status is unknown, ``True`` otherwise.
        """
        cluster_soft = servers[self.server]['cluster_soft'].lower()
        if self.job_status[0] == 'errored':
            return True
        try:
            self.job_status[0] = self._check_job_server_status() if self.execution_type != 'incore' else 'done'
        except QueueQueryError as e:
            self.last_queue_query_error = e
            logger.warning(f'Could not read the status of job {self.job_name} ({self.job_id}) on {self.server}, '
                           f'keeping it as {self.job_status[0]} until the next check. Got: {e}')
            return False
        if self.job_status[0] == 'done':
            try:
                self._check_job_ess_status()  # Populates self.job_status[1], and downloads the output file.
            except IOError:
                logger.error(f'Got an IOError when trying to download output file for job {self.job_name}.')
            self._get_additional_job_info()
            if self.additional_job_info:
                logger.debug(f'Got the following information from the server:\n{self.additional_job_info}')
                for line in self.additional_job_info.splitlines():
                    # Example:
                    # slurmstepd: *** JOB 7752164 CANCELLED AT 2019-03-27T00:30:50 DUE TO TIME LIMIT on node096 ***
                    if 'cancelled' in line and 'due to time limit' in line:
                        logger.warning(f'Looks like the job was cancelled on {self.server} due to time limit. '
                                       f'Got: {line}')
                        new_max_job_time = self.max_job_time - 24 if self.max_job_time > 25 else 1
                        logger.warning(f'Setting max job time to {new_max_job_time} (was {self.max_job_time})')
                        self.max_job_time = new_max_job_time
                        self.job_status[1]['status'] = 'errored'
                        self.job_status[1]['keywords'] = ['ServerTimeLimit']
                        self.job_status[1]['error'] = 'Job cancelled by the server since it reached the maximal ' \
                                                      'time limit.'
                        self.job_status[1]['line'] = line
                        break
                    elif 'job killed' in line and 'exceeded limit' in line and cluster_soft == 'pbs':
                        # =>> PBS: job killed: walltime 10837 exceeded limit 10800
                        logger.warning(f'Looks like the job was killed on {self.server} due to time limit. '
                                       f'Got: {line}')
                        time_limit = int(line.split('limit')[1].split()[0])/3600
                        new_max_job_time = self.max_job_time - time_limit if self.max_job_time > time_limit else 1
                        logger.warning(f'Setting max job time to {new_max_job_time} (was {time_limit})')
                        self.max_job_time = new_max_job_time
                        self.job_status[1]['status'] = 'errored'
                        self.job_status[1]['keywords'] = ['ServerTimeLimit']
                        self.job_status[1]['error'] = 'Job killed by the server since it reached the maximal ' \
                                                      'time limit.'
                        self.job_status[1]['line'] = line
                        break
        elif self.job_status[0] == 'running':
            self.job_status[1]['status'] = 'running'
        return True

    def _get_additional_job_info(self):
        """
        Download the additional information of stdout and stderr from the server.
        stdout and stderr are named out.txt and err.txt respectively.
        Submission script in submit.py should contain the -o and -e flags.
        """
        content = ''
        cluster_soft = servers[self.server]['cluster_soft'].lower()
        if cluster_soft == 'local':
            # No queueing system, so there are no scheduler stdout/stderr files to collect.
            return
        if cluster_soft in ['oge', 'sge', 'slurm', 'pbs', 'htcondor']:
            # job.log is HTCondor's native event log; other clusters don't produce one.
            include_job_log = cluster_soft == 'htcondor'
            local_file_path_1 = os.path.join(self.local_path, 'out.txt')
            local_file_path_2 = os.path.join(self.local_path, 'err.txt')
            local_file_path_3 = os.path.join(self.local_path, 'job.log') if include_job_log else None
            if self.server != 'local' and self.remote_path is not None and not self.testing:
                remote_paths = [os.path.join(self.remote_path, 'out.txt'),
                                os.path.join(self.remote_path, 'err.txt')]
                local_paths = [local_file_path_1, local_file_path_2]
                if include_job_log:
                    remote_paths.append(os.path.join(self.remote_path, 'job.log'))
                    local_paths.append(local_file_path_3)
                with self._open_or_borrow_ssh() as ssh:
                    for local_file_path, remote_file_path in zip(local_paths, remote_paths):
                        try:
                            ssh.download_file(remote_file_path=remote_file_path,
                                              local_file_path=local_file_path)
                        except (TypeError, IOError) as e:
                            logger.warning(f'Got the following error when trying to download {remote_file_path} for '
                                           f'{self.job_name}. Please check that the submission script contains -o and -e '
                                           f'flags with stdout and stderr of out.txt and err.txt, respectively '
                                           f'(e.g., "#SBATCH -o out.txt"). Error message:')
                            logger.warning(e)
            for local_file_path in filter(None, [local_file_path_1, local_file_path_2, local_file_path_3]):
                if os.path.isfile(local_file_path):
                    with open(local_file_path, 'r') as f:
                        lines = f.readlines()
                    content += ''.join([line for line in lines])
                    content += '\n'
        else:
            raise ValueError(f'Unrecognized cluster software: {cluster_soft}')
        if content:
            self.additional_job_info = content.lower()

    def _check_job_server_status(self) -> str:
        """
        Possible statuses: ``initializing``, ``running``, ``errored on node xx``, ``done``.

        A queue job with no job ID was submitted without an acknowledgement. It reads as ``done`` without a queue
        query, and its output decides the rest.
        """
        if self.job_id is None and self.execution_type != 'incore':
            logger.warning(f'Job {self.job_name} of {self.species_label} has no job ID: its submission to '
                           f'{self.server} was not acknowledged. Checking its output instead of the queue.')
            return 'done'
        if self.server != 'local' and not self.testing:
            with queue_query_connection(self.server), self._open_or_borrow_ssh() as ssh:
                return ssh.check_job_status(self.job_id)
        else:
            return check_job_status(self.job_id)

    def _check_job_ess_status(self):
        """
        Check the status of the job ran by the electronic structure software (ESS).
        Possible statuses: ``initializing``, ``running``, ``errored: {error type / message}``, ``unconverged``, ``done``.

        Raises:
            IOError: If the output file and any additional server information cannot be found.
        """
        if self.server != 'local' and self.execution_type != 'incore':
            if os.path.exists(self.local_path_to_output_file):
                os.remove(self.local_path_to_output_file)
            if os.path.exists(self.local_path_to_orbitals_file):
                os.remove(self.local_path_to_orbitals_file)
            if os.path.exists(self.local_path_to_check_file):
                os.remove(self.local_path_to_check_file)
            self.download_files()  # Also sets initial and final times.
        else:
            # If running locally (local queue or incore),
            # just rename the output file to "output.out" for consistency between software.
            if self.final_time is None or self.initial_time is None:
                if self.server == 'local':
                    self.set_initial_and_final_times()
        self.rename_output_file()
        xyz_path = os.path.join(self.local_path, 'scr', 'optim.xyz')
        if os.path.isfile(xyz_path):
            self.local_path_to_xyz = xyz_path
        self.determine_run_time()
        if os.path.isfile(self.local_path_to_output_file):
            status, keywords, error, line = determine_ess_status(output_path=self.local_path_to_output_file,
                                                                 species_label=self.species_label,
                                                                 job_type=self.job_type,
                                                                 job_log=self.additional_job_info,
                                                                 software=self.job_adapter,
                                                                 )
            if status != 'done' and self.final_time is not None \
                    and datetime.datetime.now() - self.final_time < datetime.timedelta(seconds=30):
                # The head node might be busy, allow it some time to process, and check the status again.
                time.sleep(30)
                status, keywords, error, line = determine_ess_status(output_path=self.local_path_to_output_file,
                                                                     species_label=self.species_label,
                                                                     job_type=self.job_type,
                                                                     job_log=self.additional_job_info,
                                                                     software=self.job_adapter,
                                                                     )
        else:
            status, keywords, error, line = '', '', '', ''
        self.job_status[1]['status'] = status
        self.job_status[1]['keywords'] = keywords
        self.job_status[1]['error'] = error
        self.job_status[1]['line'] = line.rstrip()
        if 'Syntax' in self.job_status[1]['keywords']:
            logger.error(error)
            raise JobError(f'Got a syntax error in {self.job_adapter}.\n'
                           f'Check the level of theory ({self.level}), its compatibility, and any other keywords.')

    def rename_output_file(self):
        """
        A helper function for renaming the job output file as 'output.out'.
        The renaming should happen automatically, this method functions to troubleshoot
        cases where renaming wasn't successful the first time.
        """
        if not os.path.isfile(self.local_path_to_output_file) and not self.local_path_to_output_file.endswith('.yml'):
            rename_output(local_file_path=self.local_path_to_output_file, software=self.job_adapter)

    def add_to_args(self,
                    val: str,
                    key1: str = 'keyword',
                    key2: str = 'general',
                    separator: str | None = None,
                    check_val_exists: bool = True,
                    ):
        """
        Add arguments to self.args in a nested dictionary under self.args[key1][key2].

        Args:
            val (str): The value to add.
            key1 (str, optional): Either 'keyword' or 'block'.
            key2 (str, optional): Key2.
            separator (str, optional): A separator (e.g., ``' '``  or ``'\\n'``)
                                       to apply between existing values and new values.
            check_val_exists (bool, optional): Only append ``val`` if it doesn't exist in the dictionary.
        """
        separator = separator if separator is not None else '\n\n' if key1 == 'block' else ' '
        if key1 not in list(self.args.keys()):
            self.args[key1] = dict()
        val_exists = self.args[key1] and key2 in self.args[key1] and val in self.args[key1][key2]
        if not (check_val_exists and val_exists):
            separator = separator if key2 in list(self.args[key1].keys()) else ''
            self.args[key1][key2] = val if key2 not in self.args[key1] else self.args[key1][key2] + separator + val

    def _log_job_execution(self):
        """
        Log executing this job.
        """
        info = ''
        if self.fine:
            info += ' (fine opt)'
        if self.job_type == 'scan':
            constraints = list()
            for constraint_tuple in self.constraints:
                constraints.append(f'{constraint_type_dict[len(constraint_tuple[0])]} '
                                   f'{constraint_tuple[0]} {constraint_tuple[1]}:.2f')
            constraints = constraints[0] if len(constraints) == 1 else constraints
            info += f' constraints: {constraints})' if constraints else ''
        local, server, job_server_name = '', '', ''
        if self.execution_type != 'incore':
            if self.server == 'local':
                local = 'local '
            else:
                server = f' on {self.server}'
        if 'conf_opt' in self.job_name or 'tsg' in self.job_name:
            job_server_name = f' ({self.job_server_name})'
        execution_type = {'incore': 'incore job', 'queue': 'queue job', 'pipe': 'job array (pipe)'}[self.execution_type]
        pivots = f' for pivots {[[tor[1] + 1, tor[2] + 1] for tor in self.torsions]}' if self.torsions is not None else ''
        dihedrals = f' for dihedrals {self.dihedrals}' if self.dihedrals is not None else ''
        tsconf = f' (conformer {self.species[0].chosen_ts})' if self.species is not None \
            and len(self.species) == 1 and self.species[0].is_ts and self.species[0].chosen_ts is not None \
            and 'opt' in self.job_type else ''
        logger.info(f'Running {local}{execution_type}{server} {self.job_name}{job_server_name}{pivots}{dihedrals} '
                    f'using {self.job_adapter} for {self.species_label}{info}{tsconf}')

    def get_file_property_dictionary(self,
                                     file_name: str,
                                     local: str = '',
                                     remote: str = '',
                                     source: str = 'path',
                                     make_x: bool = False,
                                     ) -> dict:
        """
        Get a dictionary that represents a file to be uploaded or downloaded to/from a server via SSH.

        Args:
            file_name (str): The file name.
            local (str, optional): The full local path.
            remote (str, optional): The full remote path.
            source (str, optional): Either ``'path'`` to treat the ``'local'`` attribute as a file path,
                                    or ``'input_files'`` to take the respective entry from inputs.py.
            make_x (bool, optional): Whether to make the file executable, default: ``False``.

        Returns:
            dict: A file representation.
        """
        if not file_name:
            raise ValueError('file_name cannot be empty')
        if source not in ['path', 'input_files']:
            raise ValueError(f'The source argument must be either "path" or "input_files", got {source}.')
        local = local or os.path.join(self.local_path, file_name)
        remote = remote or os.path.join(self.remote_path, file_name) if self.remote_path is not None else None
        return {'file_name': file_name,
                'local': local,
                'remote': remote,
                'source': source,
                'make_x': make_x,
                }

    def troubleshoot_server(self) -> bool:
        """
        Troubleshoot server errors and return whether a submission is confirmed running.
        """
        if self.execution_type == 'incore':
            self.execute()
            self.determine_job_status()
            return self.job_status[1]['status'] == 'done'
        node, run_job = trsh_job_on_server(server=self.server,
                                           job_name=self.job_name,
                                           job_id=self.job_id,
                                           job_server_status=self.job_status[0],
                                           remote_path=self.remote_path,
                                           server_nodes=self.server_nodes,
                                           )
        if node is not None:
            self.server_nodes.append(node)
        if run_job:
            # resubmit job
            self.execute()
            return self.job_status[0] == 'running'
        return False

    def troubleshoot_queue(self) -> bool:
        """Troubleshoot queue errors.

        Returns:
            Boolean: Whether to run the job again.
        """
        queues, run_job = trsh_job_queue(job_name=self.job_name,
                                         server=self.server,
                                         max_time=24,
                                         attempted_queues = self.attempted_queues,
                                        )
        
        if queues is not None:
            # We use self.max_job_time to determine which queues to troubleshoot.
            #filtered_queues = {queue_name: walltime for queue_name, walltime in queues.items() if convert_to_hours(walltime) >= self.max_job_time}
            
            sorted_queues = sorted(queues.items(), key=lambda x: convert_to_hours(x[1]), reverse=False)

            self.queue = sorted_queues[0][0]
            if self.queue not in self.attempted_queues:
                self.attempted_queues.append(self.queue)
        return run_job

    def save_output_file(self,
                         key: str | None = None,
                         val: float | dict | np.ndarray | None = None,
                         content_dict: dict | None = None,
                         ):
        """
        Save the output of a job to the YAML output file.

        Args:
            key (str, optional): The key for the YAML output file.
            val (float | dict | np.ndarray, optional): The value to be stored.
            content_dict (dict, optional): A dictionary to store.

        """
        yml_out_path = os.path.join(self.local_path, 'output.yml')
        content = read_yaml_file(yml_out_path) if os.path.isfile(yml_out_path) else dict()
        if content_dict is not None:
            content.update(content_dict)
        if key is not None:
            content[key] = val
        save_yaml_file(path=yml_out_path, content=content)
