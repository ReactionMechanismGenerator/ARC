"""
Utilities for running CREST within ARC.

Separated from heuristics so CREST can be conditionally imported and reused.

CREST runs as one Scheduler-tracked queue job of the local server per reaction. The Scheduler submits the job
through :meth:`CrestAdapter.execute_queue`, which builds the TS seeds in-process, writes one ``crest_<k>`` directory
per seed together with the manifest ``CREST_MANIFEST_FILENAME``, the runner ``CREST_RUNNER_FILENAME`` and a submit
script, submits them, and returns. The runner starts one CREST process per seed, all of them at once, each under
``timeout``, and splits the local server's cpus evenly across them. When the queue reports the job as done,
:meth:`CrestAdapter.ingest_crest_results` reads the manifest, validates the ``crest_best.xyz`` of every seed
against the seed's geometry and constraints, and writes the accepted geometries to ``output.yml`` as a list of
``TSGuess`` dictionaries, which is empty if none was accepted. The Scheduler then appends them to the TS species,
which clusters equivalent guesses and credits ``'crest'`` to the ``method_sources`` of a guess it duplicates.
Rebuilding the adapter from a restart file does not execute it, so a restored job is neither relaunched nor
rewritten, and is ingested like any other job once it is done.

``MAX_CREST_SEEDS`` is the largest number of seeds a single reaction runs; each seed becomes one metadynamics
process of the job. ``MAX_CREST_WALL_TIME_SECONDS`` is the ``timeout`` of every CREST process, and
``CREST_WALL_TIME_MARGIN_SECONDS`` is added to it to get the walltime the job requests from the queue, which
bounds the ``max_job_time`` of the adapter. A job the queue kills at its walltime is not rerun: the geometries
that CREST had written by then are ingested.

``CREST_REACTIVE_CORE_SIZES`` is the number of atoms CREST holds rigid for each family it supports: the
A--H--B triad of an H-abstraction, the *1/*2/*3/*4 ring of a four-centre XY addition, and the a/b/o/h1
tetrahedron of a hydrolysis. A family that is absent is never gated off by
:func:`_crest_reactive_core_covers_molecule`.

``MAX_RESTRAINED_DISTANCE_DEVIATION`` (Angstrom) is the largest deviation from the seed geometry a
completed CREST geometry may show in a restrained distance before it is rejected.

``DEFAULT_SUBMIT_TEMPLATES`` holds the built-in submit scripts, keyed by the lower-cased cluster software of the
local server: PBS and HTCondor. ``SUPPORTED_CLUSTER_SOFTWARE`` lists its keys. A site that defines
``submit_scripts['local']['crest']`` gets that template for any cluster software that has a submit file name in
``settings['submit_filenames']``; the template has to change into the job directory and run ``./crest_seeds.sh``.

``CREST_PATH``, ``CREST_ENV_PATH`` and ``CREST_STANDALONE_DIR`` are read from the settings; when neither
of the first two is configured the executable is located on first use, see :func:`resolve_crest_paths`.
"""

import datetime
import os
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import numpy as np
import yaml

from arc.common import calc_rmsd, get_logger, read_yaml_file, save_yaml_file
from arc.exceptions import ConverterError, DependencyError, InputError, JobError, VectorsError
from arc.imports import settings, submit_scripts
from arc.job.adapter import JobAdapter
from arc.job.adapters.common import _initialize_adapter, ts_adapters_by_rmg_family
from arc.job.adapters.ts.heuristics import DIHEDRAL_INCREMENT
from arc.job.adapters.ts.seed_hub import get_backup_ts_seeds, get_ts_seeds, get_wrapper_constraints
from arc.job.factory import register_job_adapter
from arc.settings.crest import find_xtb_executable, get_crest_paths, get_path_activation_line
from arc.species.converter import str_to_xyz, xyz_file_format_to_xyz, xyz_to_dmat, xyz_to_str, xyz_to_turbomol_format
from arc.species.species import TSGuess, colliding_atoms
from arc.species.vectors import calculate_distance

if TYPE_CHECKING:
    from arc.level import Level
    from arc.reaction import ARCReaction
    from arc.species.species import ARCSpecies

logger = get_logger()

MAX_CREST_WALL_TIME_SECONDS = 2 * 60 * 60
CREST_WALL_TIME_MARGIN_SECONDS = 10 * 60
MIN_CREST_WALL_TIME_SECONDS = 60
MAX_CREST_SEEDS = 8
MAX_RESTRAINED_DISTANCE_DEVIATION = 0.15
CREST_MANIFEST_FILENAME = 'crest_seeds.yml'
CREST_RUNNER_FILENAME = 'crest_seeds.sh'

PBS_SUBMIT_TEMPLATE = (
    '#!/bin/bash -l\n'
    '{queue_directive}#PBS -N {name}\n'
    '#PBS -l select=1:ncpus={cpus}:mem={memory}mb\n'
    '#PBS -l walltime={t_max}\n'
    '#PBS -o out.txt\n'
    '#PBS -e err.txt\n'
    '\n'
    'cd "{path}"\n'
    f'./{CREST_RUNNER_FILENAME}\n'
)
CONDOR_SUBMIT_TEMPLATE = (
    'universe = vanilla\n'
    'executable = job.sh\n'
    'output = out.txt\n'
    'error = err.txt\n'
    'log = job.log\n'
    'request_cpus = {cpus}\n'
    'request_memory = {memory}\n'
    'JobBatchName = {name}\n'
    'queue\n'
)
CONDOR_JOB_TEMPLATE = (
    '#!/bin/bash -l\n'
    'cd "{path}"\n'
    f'./{CREST_RUNNER_FILENAME}\n'
)
DEFAULT_SUBMIT_TEMPLATES = {'pbs': (PBS_SUBMIT_TEMPLATE, None),
                            'htcondor': (CONDOR_SUBMIT_TEMPLATE, CONDOR_JOB_TEMPLATE),
                            }
SUPPORTED_CLUSTER_SOFTWARE = tuple(DEFAULT_SUBMIT_TEMPLATES)

CREST_REACTIVE_CORE_SIZES = {'H_Abstraction': 3,
                             'XY_Addition_MultipleBond': 4,
                             'carbonyl_based_hydrolysis': 4,
                             'ether_hydrolysis': 4,
                             'nitrile_hydrolysis': 4,
                             }

CREST_PATH = settings.get("CREST_PATH", None)
CREST_ENV_PATH = settings.get("CREST_ENV_PATH", None)
CREST_STANDALONE_DIR = settings.get("CREST_STANDALONE_DIR", None)
SERVERS = settings.get("servers", {})


def resolve_crest_paths() -> Tuple[Optional[str], Optional[str]]:
    """
    Return the CREST executable path and the shell line activating its environment.

    The configured ``CREST_PATH`` and ``CREST_ENV_PATH`` are returned as they are when either is set.
    Otherwise the filesystem is searched on the first call, under ``CREST_STANDALONE_DIR``, the common
    conda/mamba ``crest_env`` locations and ``PATH``, and the result is cached by
    :func:`arc.settings.crest.get_crest_paths`.

    Returns:
        Tuple[Optional[str], Optional[str]]: The executable path and the activation line,
                                             ``(None, None)`` if CREST could not be located.
    """
    if CREST_PATH or CREST_ENV_PATH:
        return CREST_PATH, CREST_ENV_PATH
    return get_crest_paths(standalone_dir=CREST_STANDALONE_DIR)


def setting_unavailable_reason() -> Optional[str]:
    """
    Return which server setting keeps CREST from being used, or ``None`` if the settings allow it.

    CREST needs a ``'local'`` server whose ``cluster_soft`` has an entry in ``settings['submit_filenames']`` and
    either a built-in submit script (``SUPPORTED_CLUSTER_SOFTWARE``) or a site ``submit_scripts['local']['crest']``
    template. Installing CREST does not repair any of these.

    Returns:
        Optional[str]: The reason the settings rule CREST out, ``None`` if they do not.
    """
    local_server = SERVERS.get("local")
    if not local_server:
        return "no 'local' server is defined in the servers setting, and CREST runs on the local server only"
    cluster_soft = local_server.get("cluster_soft")
    submit_filenames = settings.get("submit_filenames") or dict()
    site_template = (submit_scripts.get("local") or dict()).get("crest")
    if (not isinstance(cluster_soft, str)
            or cluster_soft not in submit_filenames
            or (cluster_soft.lower() not in SUPPORTED_CLUSTER_SOFTWARE and not site_template)):
        return (f"the cluster_soft of the local server is {cluster_soft!r}, and CREST needs it to have an entry in "
                f"settings['submit_filenames'] and either to be one of {SUPPORTED_CLUSTER_SOFTWARE} or to have a "
                f"submit_scripts['local']['crest'] template")
    return None


def engine_unavailable_reason() -> Optional[str]:
    """
    Return why CREST cannot be used, or ``None`` if it can.

    CREST needs server settings that allow it, see :func:`setting_unavailable_reason`, and an executable path or an
    environment activation line from :func:`resolve_crest_paths`. A crest executable that is run without an
    environment activation line also needs an xtb executable, next to it or on ``PATH``, see
    :func:`arc.settings.crest.find_xtb_executable`. When both ``CREST_PATH`` and ``CREST_ENV_PATH`` are set, that
    ``CREST_ENV_PATH`` is used is logged.

    Returns:
        Optional[str]: The reason CREST is not usable, ``None`` if it is usable.
    """
    setting_reason = setting_unavailable_reason()
    if setting_reason is not None:
        return setting_reason
    crest_path, crest_env_path = resolve_crest_paths()
    if not crest_path and not crest_env_path:
        return "no CREST executable was found: set CREST_PATH or CREST_ENV_PATH, or install CREST"
    if CREST_PATH and CREST_ENV_PATH:
        logger.info(f"Both CREST_PATH ({CREST_PATH}) and CREST_ENV_PATH ({CREST_ENV_PATH}) are set. CREST jobs "
                    f"activate CREST_ENV_PATH and run the crest it provides; CREST_PATH is not used.")
    if not crest_env_path and find_xtb_executable(crest_path) is None:
        return f"no xtb executable was found next to {crest_path} or on PATH, and CREST calls xtb"
    return None


class CrestAdapter(JobAdapter):
    """
    A class for executing CREST TS conformer searches based on heuristics-generated guesses.
    """

    def __init__(self,
                 project: str,
                 project_directory: str,
                 job_type: Union[List[str], str],
                 args: Optional[dict] = None,
                 bath_gas: Optional[str] = None,
                 checkfile: Optional[str] = None,
                 conformer: Optional[int] = None,
                 constraints: Optional[List] = None,
                 cpu_cores: Optional[str] = None,
                 dihedral_increment: Optional[float] = None,
                 dihedrals: Optional[List[float]] = None,
                 directed_scan_type: Optional[str] = None,
                 ess_settings: Optional[dict] = None,
                 ess_trsh_methods: Optional[List[str]] = None,
                 execution_type: Optional[str] = None,
                 fine: bool = False,
                 initial_time: Optional[Union['datetime.datetime', str]] = None,
                 irc_direction: Optional[str] = None,
                 job_id: Optional[int] = None,
                 job_memory_gb: float = 14.0,
                 job_name: Optional[str] = None,
                 job_num: Optional[int] = None,
                 job_server_name: Optional[str] = None,
                 job_status: Optional[List[Union[dict, str]]] = None,
                 level: Optional['Level'] = None,
                 max_job_time: Optional[float] = None,
                 run_multi_species: bool = False,
                 reactions: Optional[List['ARCReaction']] = None,
                 rotor_index: Optional[int] = None,
                 server: Optional[str] = None,
                 server_nodes: Optional[list] = None,
                 queue: Optional[str] = None,
                 attempted_queues: Optional[List[str]] = None,
                 species: Optional[List['ARCSpecies']] = None,
                 testing: bool = False,
                 times_rerun: int = 0,
                 torsions: Optional[List[List[int]]] = None,
                 tsg: Optional[int] = None,
                 xyz: Optional[dict] = None,
                 ):

        self.incore_capacity = 50
        self.job_adapter = 'crest'
        self.command = None
        self.execution_type = execution_type or 'queue'

        if reactions is None:
            raise ValueError('Cannot execute TS CREST without ARCReaction object(s).')

        dihedral_increment = dihedral_increment or DIHEDRAL_INCREMENT
        server = server or ('local' if 'local' in SERVERS else None)
        cpu_cores = cpu_cores or (SERVERS.get('local') or dict()).get('cpus')
        wall_limit_hours = (MAX_CREST_WALL_TIME_SECONDS + CREST_WALL_TIME_MARGIN_SECONDS) / 3600
        max_job_time = min(max_job_time or wall_limit_hours, wall_limit_hours)

        _initialize_adapter(obj=self,
                            is_ts=True,
                            project=project,
                            project_directory=project_directory,
                            job_type=job_type,
                            args=args,
                            bath_gas=bath_gas,
                            checkfile=checkfile,
                            conformer=conformer,
                            constraints=constraints,
                            cpu_cores=cpu_cores,
                            dihedral_increment=dihedral_increment,
                            dihedrals=dihedrals,
                            directed_scan_type=directed_scan_type,
                            ess_settings=ess_settings,
                            ess_trsh_methods=ess_trsh_methods,
                            fine=fine,
                            initial_time=initial_time,
                            irc_direction=irc_direction,
                            job_id=job_id,
                            job_memory_gb=job_memory_gb,
                            job_name=job_name,
                            job_num=job_num,
                            job_server_name=job_server_name,
                            job_status=job_status,
                            level=level,
                            max_job_time=max_job_time,
                            run_multi_species=run_multi_species,
                            reactions=reactions,
                            rotor_index=rotor_index,
                            server=server,
                            server_nodes=server_nodes,
                            queue=queue,
                            attempted_queues=attempted_queues,
                            species=species,
                            testing=testing,
                            times_rerun=times_rerun,
                            torsions=torsions,
                            tsg=tsg,
                            xyz=xyz,
                            )

    def write_input_file(self) -> None:
        pass

    def set_files(self) -> None:
        pass

    def upload_files(self, ssh=None) -> None:
        """
        Upload nothing: CREST runs on the local server only, from the files its own job directory holds.

        Args:
            ssh (SSHClient, optional): Ignored.
        """
        pass

    def set_additional_file_paths(self) -> None:
        """
        Set the paths of the seed manifest and of the runner script of the job.
        """
        self.local_path_to_manifest = os.path.join(self.local_path, CREST_MANIFEST_FILENAME)
        self.local_path_to_runner = os.path.join(self.local_path, CREST_RUNNER_FILENAME)

    def set_input_file_memory(self) -> None:
        pass

    def execute_incore(self):
        """
        CREST runs only as a queue job.

        Raises:
            JobError: Always.
        """
        raise JobError('CREST runs only as a queue job of the local server, not in-core.')

    def execute_queue(self):
        """
        Submit the CREST TS conformer search of the reaction as one queue job.

        The seed list is built from the heuristics adapter, or, when that yields nothing, from the successful TS
        guesses other adapters already appended to ``rxn.ts_species.ts_guesses``, see
        :func:`arc.job.adapters.ts.seed_hub.get_backup_ts_seeds`; guesses whose method contains ``crest`` are
        excluded. The list is truncated to ``MAX_CREST_SEEDS`` entries, keeping the most geometrically distinct
        ones, and the number of dropped seeds is logged. The inputs of every seed, the seed manifest, the runner and
        the submit script are written into the job directory after a result, a ``crest_best.xyz`` or times of an
        earlier run there are removed, and the job is submitted. CREST is run without an explicit method flag,
        i.e., at its GFN2-xTB default.

        A reaction with no usable seed has nothing to run: an empty ``output.yml`` is written, the job is marked
        done, and nothing is submitted.

        Raises:
            DependencyError: If CREST cannot be used, see :func:`engine_unavailable_reason`.
            JobError: If the submission returned no job id. The job id is then cleared, so the job is not
                      treated as submitted.
        """
        reason = engine_unavailable_reason()
        if reason is not None:
            raise DependencyError(f'CREST cannot be used: {reason}.')
        self.reactions = [self.reactions] if not isinstance(self.reactions, list) else self.reactions
        if len(self.reactions) > 1:
            logger.warning(f'The CREST job {self.job_name} runs one reaction, ignoring the other '
                           f'{len(self.reactions) - 1}.')
        rxn = self.reactions[0]
        for path in (self.local_path_to_output_file,
                     os.path.join(self.local_path, 'initial_time'),
                     os.path.join(self.local_path, 'final_time')):
            remove_stale_file(path)

        seeds = self.get_seeds(rxn)
        entries = list()
        for index, seed in enumerate(seeds):
            directory = f'crest_{index}'
            if write_crest_seed_inputs(xyz_guess=seed['xyz'],
                                       constraints=seed['constraints'],
                                       path=os.path.join(self.local_path, directory)) is None:
                continue
            entries.append({'directory': directory,
                            'seed_xyz': xyz_to_str(seed['xyz']),
                            'constraints': constraints_to_lists(seed['constraints']),
                            'family': seed['family'],
                            'source_method': seed['source_method'],
                            })
        if not entries:
            logger.warning(f'CREST TS search failed to prepare any seed for {rxn.label}.')
            self.finish_without_a_job()
            return

        threads_per_seed = max(1, int(self.cpu_cores or 1) // len(entries))
        wall_time_seconds = self.get_crest_wall_time_seconds()
        save_yaml_file(path=self.local_path_to_manifest,
                       content={'reaction_label': rxn.label,
                                'charge': rxn.charge if rxn.charge is not None else 0,
                                'multiplicity': rxn.multiplicity if rxn.multiplicity is not None else 1,
                                'threads_per_seed': threads_per_seed,
                                'wall_time_seconds': wall_time_seconds,
                                'seeds': entries,
                                })
        self.write_runner(directories=[entry['directory'] for entry in entries],
                          threads_per_seed=threads_per_seed,
                          wall_time_seconds=wall_time_seconds,
                          charge=rxn.charge if rxn.charge is not None else 0,
                          multiplicity=rxn.multiplicity if rxn.multiplicity is not None else 1)
        self.write_submit_script()
        self.legacy_queue_execution()
        if not self.job_id:
            received_job_id = self.job_id
            self.job_id = None
            raise JobError(f'Could not submit the CREST job {self.job_name} (got job id {received_job_id!r} and '
                           f'status {self.job_status[0]!r}).')

    def get_seeds(self, rxn: 'ARCReaction') -> List[dict]:
        """
        Build the CREST seeds of a reaction.

        The reaction's family has to be one CREST supports, its species need 3D coordinates, and the reactive core
        must not span essentially the whole molecule. A seed whose constraints cannot be determined is skipped.

        Args:
            rxn (ARCReaction): The reaction.

        Returns:
            List[dict]: The seeds, each with the keys ``'xyz'``, ``'constraints'``, ``'family'`` and
                        ``'source_method'``. The list is empty if the reaction has no usable seed.
        """
        supported_families = [key for key, val in ts_adapters_by_rmg_family.items() if 'crest' in val]
        if rxn.family not in supported_families:
            logger.warning(f'The CREST TS search adapter does not support the {rxn.family} reaction family.')
            return list()
        if any(spc.get_xyz() is None for spc in rxn.r_species + rxn.p_species):
            logger.warning(f'The CREST TS search adapter cannot process a reaction if 3D coordinates of '
                           f'some/all of its reactants/products are missing.\nNot processing {rxn}.')
            return list()
        if _crest_reactive_core_covers_molecule(rxn):
            logger.info(
                f'Skipping CREST TS search for {rxn.label}: the reactive core spans essentially '
                f'the entire molecule (<=1 spectator atom), so CREST has no conformational degrees '
                f'of freedom to sample. Deferring to the other TS-search methods.'
            )
            return list()

        xyz_guesses = get_ts_seeds(
            reaction=rxn,
            base_adapter='heuristics',
            dihedral_increment=self.dihedral_increment,
        )
        if not xyz_guesses:
            xyz_guesses = get_backup_ts_seeds(rxn, exclude_method='crest')
            if xyz_guesses:
                logger.info(
                    f'CREST heuristic seed construction failed for {rxn.label}; falling back to '
                    f'{len(xyz_guesses)} external TS guess(es) as CREST seed(s).'
                )
        if not xyz_guesses:
            logger.warning(f'CREST TS search failed to generate any seed guesses for {rxn.label}.')
            return list()

        if len(xyz_guesses) > MAX_CREST_SEEDS:
            logger.info(
                f'The CREST seed generation produced {len(xyz_guesses)} seeds for {rxn.label}. '
                f'Running only the {MAX_CREST_SEEDS} most geometrically distinct of them and '
                f'dropping the other {len(xyz_guesses) - MAX_CREST_SEEDS}, so that a single reaction '
                f'cannot occupy a node with an unbounded number of concurrent CREST processes. Raise '
                f'MAX_CREST_SEEDS to sample more of them.'
            )
            xyz_guesses = _select_diverse_seeds(seeds=xyz_guesses, max_seeds=MAX_CREST_SEEDS)

        seeds = list()
        for iteration, xyz_entry in enumerate(xyz_guesses):
            xyz_guess = xyz_entry.get("xyz")
            family = xyz_entry.get("family", rxn.family)
            if xyz_guess is None:
                continue
            crest_constraints = get_wrapper_constraints(
                wrapper='crest',
                reaction=rxn,
                seed=xyz_entry,
            )
            if not crest_constraints:
                logger.warning(
                    f"Could not determine CREST constraint atoms for {rxn.label} crest seed {iteration} "
                    f"(family: {family}). Skipping this CREST seed."
                )
                continue
            seeds.append({'xyz': xyz_guess,
                          'constraints': crest_constraints,
                          'family': family,
                          'source_method': xyz_entry.get('method') or xyz_entry.get('source_adapter'),
                          })
        return seeds

    def finish_without_a_job(self) -> None:
        """
        End the job without submitting anything: an empty ``output.yml`` is written and the job is marked done.
        """
        self.initial_time = self.final_time = datetime.datetime.now()
        self.determine_run_time()
        save_yaml_file(path=self.local_path_to_output_file, content=list())
        self.job_status[0] = 'done'
        self.job_status[1].update({'status': 'done', 'keywords': list(), 'error': '', 'line': ''})

    def write_runner(self,
                     directories: List[str],
                     threads_per_seed: int,
                     wall_time_seconds: int,
                     charge: int = 0,
                     multiplicity: int = 1,
                     ) -> None:
        """
        Write the script that runs the CREST process of every seed, all of them at once, each under ``timeout``.

        When :func:`resolve_crest_paths` gives an environment activation line, the script runs it and calls
        ``crest`` from that environment. Otherwise it puts the directory of the crest executable first on ``PATH``,
        see :func:`arc.settings.crest.get_path_activation_line`, so that the xtb next to it is the one CREST calls,
        and runs the executable by its path. The script expects the job directory to be the working directory.

        Args:
            directories (List[str]): The seed directories, relative to the job directory.
            threads_per_seed (int): The number of threads of each CREST process.
            wall_time_seconds (int): The ``timeout`` of each CREST process.
            charge (int, optional): The net charge of the system.
            multiplicity (int, optional): The spin multiplicity of the system.
        """
        crest_path, env_activation_line = resolve_crest_paths()
        activation_line = env_activation_line or get_path_activation_line(crest_path)
        crest_exe = "crest" if env_activation_line or crest_path is None else crest_path
        command = crest_command(crest_exe=crest_exe, threads=threads_per_seed, charge=charge,
                                multiplicity=multiplicity)
        lines = ['#!/bin/bash -l']
        if activation_line:
            lines.append(activation_line)
        lines.append('touch initial_time')
        for directory in directories:
            lines.append(f'(cd {directory} && timeout {wall_time_seconds} {command} > crest.out 2>&1) &')
        lines.extend(['wait', 'touch final_time', ''])
        with open(self.local_path_to_runner, 'w') as f:
            f.write('\n'.join(lines))
        os.chmod(self.local_path_to_runner, 0o700)

    def write_submit_script(self) -> None:
        """
        Write the submit script of the job.

        A site ``submit_scripts['local']['crest']`` template is formatted as for any other adapter. Otherwise the
        built-in script of the local server's cluster software is written, see ``DEFAULT_SUBMIT_TEMPLATES``: it
        requests the cpus, the memory in MiB (as set by :meth:`set_cpu_and_mem`) and, for PBS, the walltime, and runs
        the runner from the job directory. HTCondor has no walltime directive, so the ``timeout`` of each CREST
        process is the only bound there. The first of the local server's queues is requested unless ``queue`` was
        given; none is requested when the server has none.
        """
        if (submit_scripts.get('local') or dict()).get('crest') is not None:
            super().write_submit_script()
            return
        local_server = SERVERS['local']
        cluster_soft = local_server['cluster_soft']
        submit_template, job_template = DEFAULT_SUBMIT_TEMPLATES[cluster_soft.lower()]
        default_queue = next(iter(local_server.get('queues', dict())), None)
        queue = self.queue if self.queue is not None else default_queue
        if queue and queue not in self.attempted_queues:
            self.attempted_queues.append(queue)
        time_format = (settings.get('t_max_format') or dict()).get(cluster_soft, 'hours')
        format_params = {'name': self.job_server_name,
                         'queue_directive': f'#PBS -q {queue}\n' if queue and cluster_soft.lower() == 'pbs' else '',
                         'cpus': self.cpu_cores,
                         'memory': int(self.submit_script_memory),
                         't_max': self.format_max_job_time(time_format=time_format),
                         'path': self.local_path,
                         }
        submit_path = os.path.join(self.local_path, settings['submit_filenames'][cluster_soft])
        with open(submit_path, 'w') as f:
            f.write(submit_template.format(**format_params))
        os.chmod(submit_path, 0o700)
        if job_template is not None:
            job_path = os.path.join(self.local_path, 'job.sh')
            with open(job_path, 'w') as f:
                f.write(job_template.format(**format_params))
            os.chmod(job_path, 0o700)

    def get_crest_wall_time_seconds(self) -> int:
        """
        Return the ``timeout``, in seconds, of every CREST process of the job.

        This is the smaller of ``MAX_CREST_WALL_TIME_SECONDS`` and the adapter's ``max_job_time`` (which is given in
        hours) less ``CREST_WALL_TIME_MARGIN_SECONDS``, but at least ``MIN_CREST_WALL_TIME_SECONDS``.

        Returns:
            int: The wall time in seconds.
        """
        job_time_seconds = int(round(self.max_job_time * 3600))
        return max(MIN_CREST_WALL_TIME_SECONDS,
                   min(MAX_CREST_WALL_TIME_SECONDS, job_time_seconds - CREST_WALL_TIME_MARGIN_SECONDS))

    def determine_job_status(self):
        """
        Determine the job's status, see :meth:`arc.job.adapter.JobAdapter.determine_job_status`.

        The geometries a job wrote are ingested before the queue's time-limit message is read, so a job the queue
        killed at its walltime is a finished one: the time limit is neither lowered nor reported as an error that
        would have the Scheduler rerun the job.
        """
        max_job_time = self.max_job_time
        result = super().determine_job_status()
        if self.job_status[1]['keywords'] == ['ServerTimeLimit']:
            logger.warning(f'The CREST job {self.job_name} reached the walltime of its queue. The geometries it '
                           f'had written were already ingested, so it is not rerun.')
            self.max_job_time = max_job_time
            self.job_status[1].update({'status': 'done', 'keywords': list(), 'error': '', 'line': ''})
        return result

    def _check_job_ess_status(self):
        """
        Ingest the results of a job the queue reports as done, see :meth:`ingest_crest_results`.

        The job's run time is determined from the times its runner touched. The job's ESS status is always
        ``'done'``, with no keywords: a job that produced no geometry has an empty ``output.yml``.
        """
        if self.server == 'local' and (self.final_time is None or self.initial_time is None):
            self.set_initial_and_final_times()
        self.determine_run_time()
        self.ingest_crest_results()
        self.job_status[1].update({'status': 'done', 'keywords': list(), 'error': '', 'line': ''})

    def read_manifest_seeds(self) -> List[dict]:
        """
        Read the seed entries of the job's seed manifest.

        A manifest that is missing, cannot be parsed, is not a mapping, or has no list of seeds is logged as an
        error and yields no seeds.

        Returns:
            List[dict]: The seed entries of the manifest.
        """
        path = self.local_path_to_manifest
        if not os.path.isfile(path):
            logger.error(f'The CREST seed manifest {path} of job {self.job_name} was not found, '
                         f'no geometry is taken from it.')
            return list()
        try:
            manifest = read_yaml_file(path)
        except (yaml.YAMLError, InputError, OSError) as e:
            logger.error(f'Could not read the CREST seed manifest {path} of job {self.job_name}, no geometry is '
                         f'taken from it: {e.__class__.__name__}: {e}')
            return list()
        seeds = manifest.get('seeds') if isinstance(manifest, dict) else None
        if not isinstance(seeds, list):
            logger.error(f'The CREST seed manifest {path} of job {self.job_name} has no list of seeds, '
                         f'no geometry is taken from it.')
            return list()
        return seeds

    def ingest_crest_results(self) -> List[TSGuess]:
        """
        Collect the geometries of the completed seeds into ``output.yml``.

        The manifest gives each seed's geometry and constraints. The ``crest_best.xyz`` of a seed is accepted if it
        can be parsed, is not empty, holds only finite coordinates, has no colliding atoms, and preserves the
        seed's reactive constraints, see :func:`_preserves_reactive_constraints`. ``output.yml`` is written
        whether or not a geometry was accepted, and holds the list of the accepted guesses' dictionaries. A manifest
        that is missing, unreadable or malformed, see :meth:`read_manifest_seeds`, yields no guess, and a seed
        entry that lacks its directory, geometry or constraints is skipped; each is logged as an error.

        Returns:
            List[TSGuess]: The accepted TS guesses, a ``TSGuess`` per accepted geometry.
        """
        guesses = list()
        seeds = self.read_manifest_seeds()
        for method_index, seed in enumerate(seeds):
            try:
                directory = seed['directory']
                reference_xyz = str_to_xyz(seed['seed_xyz'])
                constraints = seed['constraints']
            except (KeyError, TypeError, ConverterError, ValueError) as e:
                logger.error(f'Skipping malformed entry {method_index} of the CREST seed manifest '
                             f'{self.local_path_to_manifest}: {e.__class__.__name__}: {e}')
                continue
            crest_path = os.path.join(self.local_path, directory)
            xyz = load_valid_crest_geometry(crest_path=crest_path,
                                            reference_xyz=reference_xyz,
                                            constraints=constraints)
            if xyz is None:
                continue
            guesses.append(TSGuess(method='CREST',
                                   method_index=method_index,
                                   t0=self.initial_time,
                                   execution_time=self.run_time,
                                   success=True,
                                   family=seed.get('family'),
                                   xyz=xyz,
                                   log_path=os.path.join(crest_path, 'crest_best.xyz'),
                                   level={'method': 'gfn2-xtb', 'software': 'crest'},
                                   ))
        save_yaml_file(path=self.local_path_to_output_file, content=[guess.as_dict() for guess in guesses])
        logger.info(f'The CREST job {self.job_name} yielded {len(guesses)} of its {len(seeds)} seeds.')
        return guesses


def remove_stale_file(path: str, description: str = 'file') -> bool:
    """
    Remove a file an earlier run left behind.

    Args:
        path (str): The file path.
        description (str, optional): What the file is, for the log.

    Returns:
        bool: Whether the file no longer exists. The failure to remove it is logged as an error.
    """
    if not os.path.isfile(path):
        return True
    try:
        os.remove(path)
    except OSError as e:
        logger.error(f"Could not remove the stale CREST {description} at {path}: {e.__class__.__name__}: {e}")
        return False
    return True


def constraints_to_lists(constraints: dict) -> dict:
    """
    Return the constraint specification of a seed with plain lists of integers, as it is stored in the manifest.

    Args:
        constraints (dict): The CREST constraint specification, see :func:`write_crest_seed_inputs`.

    Returns:
        dict: The ``'atoms'``, ``'distance_pairs'`` and, if present, ``'angle_atoms'`` entries.
    """
    as_lists = {'atoms': [int(atom) for atom in constraints['atoms']],
                'distance_pairs': [[int(atom) for atom in pair] for pair in constraints['distance_pairs']]}
    if constraints.get('angle_atoms') is not None:
        as_lists['angle_atoms'] = [int(atom) for atom in constraints['angle_atoms']]
    return as_lists


def load_valid_crest_geometry(crest_path: str, reference_xyz: dict, constraints: dict) -> Optional[dict]:
    """
    Read the ``crest_best.xyz`` of a seed directory and return it if it is a valid result for its seed.

    A geometry is rejected, with a warning, if it cannot be parsed (CREST killed mid-write leaves a truncated
    file, which must not abort ARC), is empty, holds a non-finite coordinate, has colliding atoms, or no
    longer preserves the seed's constrained reactive zone. A missing file is logged as an error.

    Args:
        crest_path (str): The seed directory.
        reference_xyz (dict): The seed geometry.
        constraints (dict): The constraint specification the seed was run with.

    Returns:
        Optional[dict]: The geometry, ``None`` if there is none or it was rejected.
    """
    crest_best_path = os.path.join(crest_path, "crest_best.xyz")
    if not os.path.isfile(crest_best_path):
        logger.error(f"crest_best.xyz not found in {crest_path}")
        return None
    with open(crest_best_path, "r") as f:
        content = f.read()
    try:
        xyz_guess = xyz_file_format_to_xyz(content)
    except (ConverterError, IndexError, ValueError) as e:
        logger.warning(f"Could not parse the CREST geometry at {crest_best_path}, skipping it: "
                       f"{e.__class__.__name__}: {e}")
        return None
    if xyz_guess is None or not xyz_guess.get('symbols'):
        logger.warning(f"The CREST geometry at {crest_best_path} is empty, skipping it.")
        return None
    if any(not np.isfinite(coord) for xyz_row in xyz_guess['coords'] for coord in xyz_row):
        logger.warning(f"The CREST geometry at {crest_best_path} contains non-finite coordinates, skipping it.")
        return None
    if colliding_atoms(xyz_guess):
        logger.warning(f"Rejecting the CREST geometry from {crest_path}: it has colliding atoms.")
        return None
    if not _preserves_reactive_constraints(xyz=xyz_guess, reference_xyz=reference_xyz, constraints=constraints):
        logger.warning(f"Rejecting CREST geometry from {crest_path}: it does not preserve the reactive constraints.")
        return None
    return xyz_guess


def _crest_reactive_core_covers_molecule(rxn: 'ARCReaction') -> bool:
    """
    Return whether the CREST reactive core spans essentially the whole molecule.

    The reactive core is the set of atoms CREST constrains: the three-center A--H--B triad of an
    H_Abstraction, the four-center *1/*2/*3/*4 ring of an XY_Addition_MultipleBond, and the
    four-center a/b/o/h1 tetrahedron of a hydrolysis. When the TS has at most one atom outside that
    core there are no meaningful spectator conformational degrees of freedom for CREST metadynamics
    to sample, so CREST cannot improve on the heuristic seed and should be skipped (the other
    TS-search methods still cover the case).

    This is intentionally conservative: it only returns ``True`` for a family listed in
    ``CREST_REACTIVE_CORE_SIZES`` that has <=1 spectator atom, never for a system that retains
    real spectator degrees of freedom, and never for a family whose core size is unknown.

    Args:
        rxn (ARCReaction): The reaction to check.

    Returns:
        bool: Whether CREST should be skipped for this reaction.
    """
    reactive_core_size = CREST_REACTIVE_CORE_SIZES.get(getattr(rxn, 'family', None))
    if reactive_core_size is None:
        return False
    reactant_species = getattr(rxn, 'r_species', None) or []
    atom_counts = [getattr(spc, 'number_of_atoms', None) for spc in reactant_species]
    if not atom_counts or any(count is None for count in atom_counts):
        return False
    return (sum(atom_counts) - reactive_core_size) <= 1


def _select_diverse_seeds(seeds: List[dict], max_seeds: int) -> List[dict]:
    """
    Return at most ``max_seeds`` seed entries, preferring geometrically distinct ones.

    Seeds are compared through their interatomic distance matrices, so that a rigid translation or
    rotation of a geometry does not count as a distinct seed. The first entry is always kept, and
    every further entry is the one whose smallest distance-matrix RMSD to the already selected
    entries is the largest, so that near-duplicate seeds are dropped first. The selected entries are
    returned in their original order. If the seed geometries cannot be compared (a missing
    coordinate array or a different number of atoms), the first ``max_seeds`` entries are returned
    instead.

    Args:
        seeds (List[dict]): Seed entries in the schema returned by ``get_ts_seeds()``.
        max_seeds (int): The maximum number of seed entries to return.

    Returns:
        List[dict]: The selected seed entries.
    """
    if max_seeds is None or max_seeds <= 0 or len(seeds) <= max_seeds:
        return list(seeds)
    dmats = list()
    for seed in seeds:
        xyz = seed.get('xyz') if isinstance(seed, dict) else None
        dmat = xyz_to_dmat(xyz) if isinstance(xyz, dict) and xyz.get('coords') else None
        dmats.append(dmat)
    if any(dmat is None or dmat.shape != dmats[0].shape for dmat in dmats):
        logger.debug('Could not compare the CREST seed geometries, keeping the first '
                     f'{max_seeds} seeds.')
        return list(seeds[:max_seeds])
    selected = [0]
    remaining = list(range(1, len(seeds)))
    while len(selected) < max_seeds and remaining:
        best_index, best_distance = remaining[0], -1.0
        for index in remaining:
            distance = min(calc_rmsd(dmats[index], dmats[chosen]) for chosen in selected)
            if distance > best_distance:
                best_index, best_distance = index, distance
        selected.append(best_index)
        remaining.remove(best_index)
    return [seeds[index] for index in sorted(selected)]


def crest_command(crest_exe: str,
                  threads: int,
                  charge: int = 0,
                  multiplicity: int = 1,
                  ) -> str:
    """
    Return the CREST command line of a seed directory.

    ``--chrg`` with the net charge is appended for a charged system, and ``--uhf`` with the number of unpaired
    electrons (``multiplicity - 1``) for an open-shell one.

    Args:
        crest_exe (str): The crest executable, a path or a name.
        threads (int): The number of threads.
        charge (int, optional): The net charge of the system.
        multiplicity (int, optional): The spin multiplicity of the system.

    Returns:
        str: The command, to be run from a directory holding ``coords.ref`` and ``constraints.inp``.
    """
    commands = [crest_exe,
                "coords.ref",
                "--cinp constraints.inp",
                "--noreftopo",
                f"-T {threads}",
                ]
    if charge:
        commands.append(f"--chrg {charge}")
    if multiplicity and multiplicity > 1:
        commands.append(f"--uhf {multiplicity - 1}")
    return " ".join(commands)


def write_crest_seed_inputs(xyz_guess: dict,
                            constraints: dict,
                            path: str,
                            ) -> Optional[str]:
    """
    Write the inputs of a CREST TS conformer search of one seed into a directory.

    Writes ``coords.ref`` (TURBOMOLE ``$coord`` format in Bohr, see
    :func:`arc.species.converter.xyz_to_turbomol_format`) and ``constraints.inp`` into ``path``, which is created if
    needed. A ``crest_best.xyz`` left behind by an earlier run in the same directory is removed first, so a run that
    dies on launch cannot have the previous run's geometry ingested as its own result. If such a file exists and
    cannot be removed, ``None`` is returned and nothing is written: the ingestion only tests whether ``crest_best.xyz``
    exists, so leaving the stale file in place would let it be reported as this run's result.

    ``constraints`` holds zero-based ``atoms`` and ``distance_pairs``, and, for the three-center
    H-abstraction and ``intra_NO2_ONO_conversion`` cases, ``angle_atoms``. Every pair in ``distance_pairs`` is
    written as a ``distance`` restraint; the separation of the two outer ``angle_atoms`` is written as well
    unless it already is one of the ``distance_pairs`` (as the forming C--O bond of
    ``intra_NO2_ONO_conversion`` is), and no angle restraint is emitted. These three distances do
    not hold a near-linear A--H--B triad rigidly: at 180 degrees the A--B distance is stationary in
    the angle, so a small change of it allows a large bend. Within the
    ``MAX_RESTRAINED_DISTANCE_DEVIATION`` acceptance tolerance of :func:`_preserves_reactive_constraints`,
    a seed with a linear C/N/O triad admits a bend to about 140 degrees with A--H and H--B at their seed
    lengths, and to about 115 degrees when they also stretch within the tolerance. The four-center
    hydrolysis and XY-addition cases supply all six pairwise distances among their reactive atoms in
    ``distance_pairs`` and no ``angle_atoms``. Atoms outside the reactive zone form the ``$metadyn``
    atom list; when the reactive zone covers every atom no ``$metadyn`` block is written.

    The restraint stiffness is written as ``force constant=0.5``, in the ``key=value`` form xtb reads in
    this block.

    Args:
        xyz_guess (dict): The seed geometry.
        constraints (dict): The CREST constraint specification.
        path (str): The seed directory.

    Returns:
        Optional[str]: The seed directory, or ``None`` if a stale ``crest_best.xyz`` could not be removed.
    """
    os.makedirs(path, exist_ok=True)
    if not remove_stale_file(os.path.join(path, "crest_best.xyz"), description='file'):
        logger.error(f"Skipping the CREST seed in {path} so that the previous run's geometry cannot be ingested "
                     f"as its own result.")
        return None

    symbols = xyz_guess["symbols"]
    coords_ref_path = os.path.join(path, "coords.ref")
    with open(coords_ref_path, "w") as f:
        f.write(xyz_to_turbomol_format(xyz_guess, units="bohr"))

    num_atoms = len(symbols)
    participating_atoms = tuple(atom + 1 for atom in constraints['atoms'])
    distance_pairs = tuple((atom_1 + 1, atom_2 + 1)
                           for atom_1, atom_2 in constraints['distance_pairs'])

    angle_atoms = constraints.get('angle_atoms')
    heavy_heavy_pair = None
    if angle_atoms is not None:
        terminal_pair = (angle_atoms[0] + 1, angle_atoms[2] + 1)
        if not any(set(pair) == set(terminal_pair) for pair in distance_pairs):
            heavy_heavy_pair = terminal_pair

    list_of_atoms_numbers_not_participating_in_reaction = [
        i for i in range(1, num_atoms + 1) if i not in participating_atoms
    ]
    if not list_of_atoms_numbers_not_participating_in_reaction:
        logger.warning(f"All {num_atoms} atoms are in the CREST reactive zone, so no $metadyn atom list "
                       f"is written and CREST will bias every atom by default.")

    constraints_path = os.path.join(path, "constraints.inp")
    with open(constraints_path, "w") as f:
        f.write("$constrain\n")
        f.write(f"  atoms: {', '.join(map(str, participating_atoms))}\n")
        f.write("  force constant=0.5\n")
        f.write("  reference=coords.ref\n")
        for atom_1, atom_2 in distance_pairs:
            f.write(f"  distance: {atom_1}, {atom_2}, auto\n")
        if heavy_heavy_pair is not None:
            f.write(f"  distance: {heavy_heavy_pair[0]}, {heavy_heavy_pair[1]}, auto\n")
        if list_of_atoms_numbers_not_participating_in_reaction:
            f.write("$metadyn\n")
            f.write(
                f'  atoms: {", ".join(map(str, list_of_atoms_numbers_not_participating_in_reaction))}\n'
            )
        f.write("$end\n")
    return path


def _preserves_reactive_constraints(xyz: dict, reference_xyz: dict, constraints: dict) -> bool:
    """
    Return whether a CREST geometry preserves the seed's constrained reactive zone.

    Every restrained distance has to stay within ``MAX_RESTRAINED_DISTANCE_DEVIATION`` of its value
    in the seed. The restrained distances are the ``distance_pairs`` and, when ``angle_atoms`` is
    given, the separation of its two outer atoms, which :func:`write_crest_seed_inputs` restrains
    as well. The angle itself is not restrained and is not checked.

    Args:
        xyz (dict): The completed CREST geometry.
        reference_xyz (dict): The seed geometry.
        constraints (dict): The constraint specification the job was run with.

    Returns:
        bool: Whether the reactive zone is preserved.
    """
    symbols = xyz.get('symbols') if isinstance(xyz, dict) else None
    reference_symbols = reference_xyz.get('symbols') if isinstance(reference_xyz, dict) else None
    if not symbols or symbols != reference_symbols or not isinstance(constraints, dict):
        return False
    try:
        atoms = tuple(constraints['atoms'])
        distance_pairs = tuple(tuple(pair) for pair in constraints['distance_pairs'])
        angle_atoms = constraints.get('angle_atoms')
        if angle_atoms is not None:
            distance_pairs += ((angle_atoms[0], angle_atoms[2]),)
        if (not atoms or len(set(atoms)) != len(atoms)
                or any(not isinstance(atom, int) or not 0 <= atom < len(symbols) for atom in atoms)
                or any(len(pair) != 2 or pair[0] not in atoms or pair[1] not in atoms
                       for pair in distance_pairs)):
            return False
        for atom_1, atom_2 in distance_pairs:
            distance = calculate_distance(coords=xyz, atoms=[atom_1, atom_2])
            reference_distance = calculate_distance(coords=reference_xyz, atoms=[atom_1, atom_2])
            if abs(distance - reference_distance) > MAX_RESTRAINED_DISTANCE_DEVIATION:
                return False
    except (IndexError, KeyError, TypeError, ValueError, VectorsError):
        return False
    return True


register_job_adapter('crest', CrestAdapter)
