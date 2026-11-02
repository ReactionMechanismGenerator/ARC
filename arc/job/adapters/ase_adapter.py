"""
An adapter for executing ASE (Atomic Simulation Environment) jobs
"""

import datetime
import os
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

from arc.common import get_logger, read_yaml_file, save_yaml_file, torsions_to_scans
from arc.job.adapter import JobAdapter
from arc.job.adapters.common import _initialize_adapter
from arc.job.adapters.scripts.ase_script import (finish_ticket, get_ticket_status, live_tickets, live_workers,
                                                 submit_ticket, ticket_is_live, withdraw_ticket)
from arc.job.factory import register_job_adapter
from arc.level import Level
from arc.imports import ase_submit, settings
from arc.settings.settings import ARC_PYTHON, UMA_LATEST_MODEL, find_executable
from arc.species.converter import get_element_mass_from_xyz, get_most_common_isotope_for_element

servers = settings['servers']
submit_filenames = settings['submit_filenames']
t_max_format = settings['t_max_format']

if TYPE_CHECKING:
    from arc.species.species import ARCSpecies
    from arc.reaction import ARCReaction

logger = get_logger()

# Default mapping if not yet fully defined in settings.py
DEFAULT_ASE_ENV = {
    'torchani': 'TANI_PYTHON',
    'xtb': 'XTB_PYTHON',
    'uma': 'UMA_PYTHON',
}

# Level methods that select the UMA calculator. 'uma' resolves to UMA_LATEST_MODEL; specific checkpoints named explicitly.
UMA_METHODS = ('uma', 'uma-s-1', 'uma-s-1p1', 'uma-s-1p2', 'uma-m-1p1')

# Cluster schedulers this adapter carries an ``ase_submit`` template for, spelled exactly as the
# keys of ``submit_filenames``/``submit_command`` in arc/settings/settings.py. ``submit_job()``
# looks those dicts up verbatim with the server's ``cluster_soft`` value, so a job's submit script
# is only found if this adapter resolves the very same key - matching case-insensitively here would
# name a file that the submission then fails to invoke.
QUEUE_CLUSTER_SOFT = ('PBS', 'Slurm')

_spools_reported_dead = set()


def active_worker_tickets() -> List[str]:
    """
    The IDs of the live tickets on the persistent ASE workers' spools (``ASE_WORKERS``): queued or running
    tickets that a live worker can still finish before their deadline (see ``ticket_is_live()`` in ase_script.py).
    The job of a ticket missing from this list is checked by ``ASEAdapter._check_job_server_status()``.

    Returns:
        List[str]: The ticket IDs.
    """
    tickets = list()
    for spool in sorted(set(filter(None, (settings.get('ASE_WORKERS') or dict()).values()))):
        tickets.extend(live_tickets(spool))
    return tickets


class ASEAdapter(JobAdapter):
    """
    A generic adapter for ASE (Atomic Simulation Environment) jobs.
    Supports multiple calculators and environments.
    """
    def __init__(self,
                 project: str,
                 project_directory: str,
                 job_type: Union[List[str], str],
                 args: Optional[dict] = None,
                 bath_gas: Optional[str] = None,
                 checkfile: Optional[str] = None,
                 conformer: Optional[int] = None,
                 constraints: Optional[List[Tuple[List[int], float]]] = None,
                 cpu_cores: Optional[str] = None,
                 dihedral_increment: Optional[float] = None,
                 dihedrals: Optional[List[float]] = None,
                 directed_scan_type: Optional[str] = None,
                 ess_settings: Optional[dict] = None,
                 ess_trsh_methods: Optional[List[str]] = None,
                 execution_type: Optional[str] = None,
                 fine: bool = False,
                 initial_time: Optional[Union[datetime.datetime, str]] = None,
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
        
        self.job_adapter = 'ase'
        self.incore_capacity = 100

        self.sp = None
        self.opt_xyz = None
        self.freqs = None

        self.args = args or dict()
        self.level = Level(repr=level) if level is not None and not isinstance(level, Level) else level
        self.python_executable = self.get_python_executable()
        self.script_path = os.path.join(os.path.dirname(__file__), 'scripts', 'ase_script.py')
        self.worker_spool = self.resolve_worker_spool(execution_type=execution_type, job_id=job_id, job_name=job_name)
        self.execution_type = 'queue' if self.worker_spool else execution_type or 'incore'

        _initialize_adapter(obj=self,
                            is_ts=False,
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
                            level=self.level,
                            max_job_time=max_job_time,
                            run_multi_species=run_multi_species,
                            reactions=reactions,
                            rotor_index=rotor_index,
                            server='local' if self.worker_spool else server,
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

    def determine_calculator_name(self) -> str:
        """
        Determine the ASE calculator name, from ``args['keyword']['calculator']`` if given,
        otherwise inferred from the level method (e.g., a 'uma' method selects the UMA calculator).

        Returns:
            str: The lowercased calculator name (empty string if undetermined).
        """
        calc = (self.args or dict()).get('keyword', dict()).get('calculator', '')
        if not calc and self.level is not None and getattr(self.level, 'method', None) \
                and self.level.method.lower() in UMA_METHODS:
            calc = 'uma'
        return calc.lower()

    def determine_settings(self) -> dict:
        """
        Build the ``settings`` block passed to ase_script.py: the user's ``args['keyword']`` plus
        a resolved ``calculator`` and, for UMA, default ``model`` (the level method, with 'uma'
        resolving to the latest model), ``task``, and ``device``.

        Run keys a level can set in its ``keyword`` block include ``fmax`` (the force criterion in eV/Angstrom),
        ``steps`` and ``optimizer``. IRC jobs read ``irc_fmax`` (eV/Angstrom, 0.01 by default) and ``irc_steps``
        (1000 by default) in place of ``fmax`` and ``steps``.

        Returns:
            dict: The resolved ASE run settings.
        """
        settings_dict = dict((self.args or dict()).get('keyword', dict()))
        calc = self.determine_calculator_name()
        if calc:
            settings_dict.setdefault('calculator', calc)
        if calc == 'uma':
            if 'model' not in settings_dict:
                method = self.level.method.lower() if self.level is not None and self.level.method else 'uma'
                settings_dict['model'] = UMA_LATEST_MODEL if method == 'uma' else method
            settings_dict.setdefault('task', 'omol')
            settings_dict.setdefault('device', 'cpu')
        return settings_dict

    def resolve_worker_spool(self,
                             execution_type: Optional[str] = None,
                             job_id: Optional[Union[int, str]] = None,
                             job_name: Optional[str] = None,
                             ) -> Optional[str]:
        """
        Determine the worker spool a job runs through. A job requested as ``'incore'`` runs without a worker.
        A restored job (one with a ``job_id``) keeps the spool configured for its calculator if its ID is a
        ticket of this job (named ``<job_name>_<hex>``, see ``submit_ticket()``), whether or not a worker is
        live, and otherwise runs without one. A new job runs through a live worker (``determine_worker_spool()``).

        Args:
            execution_type (str, optional): The requested execution type.
            job_id (Union[int, str], optional): The job ID of a restored job.
            job_name (str, optional): The job name of a restored job.

        Returns:
            Optional[str]: The spool directory, or ``None`` to run without a worker.
        """
        if execution_type == 'incore':
            return None
        if job_id is not None:
            if isinstance(job_id, str) and job_name and job_id.startswith(f'{job_name}_'):
                return (settings.get('ASE_WORKERS') or dict()).get(self.determine_calculator_name()) or None
            return None
        return self.determine_worker_spool()

    def determine_worker_spool(self) -> Optional[str]:
        """
        Determine the spool directory of a live persistent ASE worker for this job's calculator.
        Workers are set per calculator in the ``ASE_WORKERS`` setting. A worker is only used if the ``local``
        server, which worker jobs run on, is defined.

        Returns:
            Optional[str]: The spool directory, or ``None`` if no worker is configured or alive.
        """
        calc = self.determine_calculator_name()
        spool = (settings.get('ASE_WORKERS') or dict()).get(calc)
        if not spool:
            return None
        if 'local' not in servers:
            if spool not in _spools_reported_dead:
                _spools_reported_dead.add(spool)
                logger.warning(f"ASE_WORKERS sets a worker spool for {calc}, but no 'local' server is defined, "
                               f"which worker jobs run on; running {calc} jobs without a worker.")
            return None
        if live_workers(spool):
            return spool
        if spool not in _spools_reported_dead:
            _spools_reported_dead.add(spool)
            logger.warning(f'No live ASE worker on {spool}; running {calc} jobs without a worker.')
        return None

    def get_python_executable(self) -> str:
        """
        Identify the correct Python executable based on the calculator.
        """
        calc = self.determine_calculator_name()
        env_mapping = settings.get('ASE_CALCULATORS_ENV', DEFAULT_ASE_ENV)
        env_var_name = env_mapping.get(calc)
        
        if env_var_name and env_var_name in settings:
            exe = settings[env_var_name]
            if exe:
                return exe
        
        # Fallback to calculator-specific env if it exists
        found_exe = find_executable(f'{calc}_env')
        if found_exe:
            return found_exe
            
        return ARC_PYTHON or 'python'

    def set_scan_torsions(self) -> None:
        """
        Resolve the torsion(s) a 'scan' job should sweep, and store them in ``self.torsions``.

        A scan job may be given either an explicit ``torsions`` list (the pipe path) or a species
        ``rotors_dict`` together with a ``rotor_index`` (the scheduler path, which leaves
        ``torsions`` None). This resolves whichever was supplied, mirroring the other ESS adapters,
        so that ``self.torsions`` is always populated for both the input file and the scheduler,
        which reads ``job.torsions[0]`` when the job returns.

        Raises:
            ValueError: If neither a rotor nor a torsion was supplied.
        """
        if self.torsions is not None and len(self.torsions):
            return
        if self.rotor_index is not None and self.species[0].rotors_dict:
            scans = self.species[0].rotors_dict[self.rotor_index]['scan']
            scans = [scans] if not isinstance(scans[0], list) else scans
            self.torsions = torsions_to_scans(scans, direction=-1)
            return
        raise ValueError(f'Could not determine scan parameters for scan job {self.job_name}')

    def determine_constraints(self) -> List[Tuple[List[int], float]]:
        """
        Determine the internal coordinate constraints to apply.

        A directed rotor scan is spawned by the Scheduler as one constrained optimization per
        dihedral point, but ``Scheduler.run_job()`` always passes ``constraints=None`` and hands the
        adapter ``torsions`` + ``dihedrals`` instead. Without translating those into a constraint the
        "scan" is an unconstrained optimization repeated at every point, and every point relaxes back
        to the same minimum, giving a flat V(phi). Torsions are 0-indexed; ARC constraints are
        1-indexed (as in the xTB and Gaussian adapters).

        Returns:
            List[Tuple[List[int], float]]: The constraints, as (1-indexed atom indices, value) pairs.
        """
        if self.constraints or self.job_type != 'directed_scan' or not self.torsions or not self.dihedrals:
            return self.constraints
        return [([index + 1 for index in torsion], dihedral)
                for torsion, dihedral in zip(self.torsions, self.dihedrals)]

    def isotope_masses(self) -> Optional[List[float]]:
        """
        The atomic masses (amu) of the job's atoms: the mass of each atom's isotope, and of its element's most common
        isotope for an atom without one.

        Returns:
            Optional[List[float]]: The masses, or ``None`` if the job has no geometry.
        """
        if not self.xyz:
            return None
        symbols = self.xyz['symbols']
        isotopes = tuple(isotope if isotope is not None else get_most_common_isotope_for_element(symbol)
                         for symbol, isotope in zip(symbols, self.xyz.get('isotopes') or (None,) * len(symbols)))
        return [float(mass) for mass in get_element_mass_from_xyz(dict(self.xyz, isotopes=isotopes))]

    def write_input_file(self) -> None:
        """
        Write the input file for ase_script.py.
        """
        input_dict = {
            'job_type': self.job_type,
            'xyz': self.xyz,
            'charge': self.charge,
            'multiplicity': self.multiplicity,
            'is_ts': self.species[0].is_ts if self.species else False,
            'constraints': self.determine_constraints(),
            'irc_direction': self.irc_direction,
            'settings': self.determine_settings(),
        }
        masses = self.isotope_masses()
        if masses:
            input_dict['masses'] = masses
        if self.job_type == 'scan':
            # A 'scan' job sweeps a whole rotor in one process: pass the torsion(s) and the
            # scan resolution so ase_script.py can run the relaxed torsional scan itself.
            # The scheduler dispatches a rotor with rotors_dict + rotor_index and leaves torsions
            # None, so resolve the scan the same way Gaussian/QChem/TeraChem/Psi4 do and back-fill
            # self.torsions, which the scheduler later reads directly (as job.torsions[0]).
            self.set_scan_torsions()
            input_dict['torsions'] = self.torsions
            input_dict['scan_res'] = self.scan_res
            if self.rotor_index is not None and self.species and self.species[0].rotors_dict \
                    and self.species[0].rotors_dict[self.rotor_index].get('top'):
                # The rotating group from the species graph (0-indexed, on either side of the pivots). ase_script.py
                # would otherwise rebuild it from distances, which miss a TS's partial bonds and cut the group short.
                input_dict['top'] = [index - 1 for index in self.species[0].rotors_dict[self.rotor_index]['top']]
            partial_bonds = getattr(self.species[0], 'scan_partial_bonds', None) if self.species else None
            if partial_bonds:
                # A TS's forming and breaking bonds (0-indexed), set by the Scheduler, for the rotating group.
                input_dict['partial_bonds'] = [[bond[0] - 1, bond[1] - 1] for bond in partial_bonds]
        save_yaml_file(os.path.join(self.local_path, 'input.yml'), input_dict)

    def warn_if_unreliable_uma_sp(self) -> bool:
        """
        Warn if this is a UMA single point on a species whose absolute UMA energy is unreliable
        (an isolated atom or triplet O2). UMA's geometries/frequencies are fine; only the absolute
        energy of these under-represented species is off, so a DFT single point is preferable.

        Reference: This is a known issue for general machine learning interatomic potentials (MLIPs)
        such as UMA (https://arxiv.org/abs/2405.20235), where atomic energy offsets do not accurately
        model isolated non-bonded atoms or highly specific spin states like triplet O2.
        """
        if self.job_type not in ['sp', 'conf_sp'] or self.determine_calculator_name() != 'uma':
            return False
        symbols = self.xyz['symbols'] if self.xyz is not None else tuple()
        is_atom = len(symbols) == 1
        is_triplet_o2 = len(symbols) == 2 and all(s == 'O' for s in symbols) and self.multiplicity == 3
        if is_atom or is_triplet_o2:
            label = self.species[0].label if self.species else 'species'
            logger.warning(f'Computing a UMA single point for {label} (an isolated atom or triplet O2). '
                           f'UMA absolute energies are unreliable for these under-represented species; '
                           f'consider using a DFT single point instead.')
            return True
        return False

    def execute_incore(self) -> None:
        """
        Execute the job incore, in a new process.
        """
        self.warn_if_unreliable_uma_sp()
        self.write_input_file()
        self.run_directly()
        self.parse_results()

    def run_directly(self) -> None:
        """
        Run ase_script.py on this job in a new process, and wait for it.
        """
        cmd = [self.python_executable, self.script_path, '--yml_path', self.local_path]
        process = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if process.returncode != 0:
            logger.error(f"ASE job failed incore:\n{process.stderr}")

    def execute_queue(self) -> None:
        """
        Submit the job to its persistent worker's spool if it has one, otherwise to the server's queue.
        """
        if self.worker_spool:
            self.submit_to_worker()
        else:
            self.legacy_queue_execution()

    def submit_to_worker(self) -> None:
        """
        Submit the job to the persistent worker on ``self.worker_spool`` without waiting for it.

        The ticket ID becomes the job ID. The Scheduler then tracks the job as it does a queue job: the job
        stays running while its ticket is among ``active_worker_tickets()``, and ``_check_job_server_status()``
        reports how it ended. Several workers on one spool run its tickets in parallel.
        """
        self.warn_if_unreliable_uma_sp()
        if os.path.isfile(self.local_path_to_output_file):
            os.remove(self.local_path_to_output_file)
        self.write_input_file()
        self._log_job_execution()
        self.job_id = submit_ticket(self.worker_spool, os.path.abspath(os.path.join(self.local_path, 'input.yml')),
                                    label=self.job_name, max_run_time=self.max_job_time * 3600)
        self.job_status[0] = 'running'

    def is_worker_ticket(self) -> bool:
        """
        Whether the job ID is a ticket of this job on the worker spool, named ``<job_name>_<hex>`` (see
        ``submit_ticket()``).

        Returns:
            bool: Whether the job ID is a worker ticket.
        """
        return bool(self.worker_spool) and isinstance(self.job_id, str) and self.job_id.startswith(f'{self.job_name}_')

    def _check_job_server_status(self) -> str:
        """
        The job's server status: ``initializing``, ``running``, ``errored on node xx``, ``done`` or ``errored``.

        A job submitted to a persistent worker is checked through its ticket. A job whose ticket no live worker is left
        to claim, whose worker is no longer live, or whose ticket is missing is run directly here, and its ticket is
        marked done. A job whose ticket is past its deadline is ``errored``: the ticket is withdrawn if still queued, kept
        running if a live worker runs it, and marked errored otherwise.

        Returns:
            str: The job's server status.
        """
        if not self.is_worker_ticket():
            return super()._check_job_server_status()
        spool, ticket = self.worker_spool, self.job_id
        state, content = get_ticket_status(spool, ticket)
        if state in ('done', 'errored'):
            if state == 'errored':
                logger.error(f"ASE job {self.job_name} failed in the worker:\n{content.get('error')}")
            if content.get('started') and content.get('finished'):
                self.initial_time = datetime.datetime.fromtimestamp(content['started'])
                self.final_time = datetime.datetime.fromtimestamp(content['finished'])
            self.replace_foreign_output(content)
            return 'done'
        if state == 'missing':
            logger.warning(f'The ticket of {self.job_name} vanished from {spool}; running it directly.')
            return self.run_instead_of_worker()
        workers = live_workers(spool)
        if content.get('deadline') is not None and time.time() > content['deadline']:
            if withdraw_ticket(spool, ticket) or not ticket_is_live(state, dict(content, deadline=None), workers):
                finish_ticket(spool, ticket, {**content, 'status': 'errored', 'error': 'The deadline passed.'})
            logger.error(f'ASE job {self.job_name} did not finish in the worker within {self.max_job_time} hours.')
            return 'errored'
        if ticket_is_live(state, content, workers):
            return 'running'
        if state == 'queued':
            if not withdraw_ticket(spool, ticket):
                return 'running'
            logger.warning(f'No live ASE worker on {spool}; running {self.job_name} directly.')
        else:
            finish_ticket(spool, ticket, {**content, 'status': 'errored', 'error': 'The worker died.'})
            logger.warning(f"ASE worker {content.get('worker')} died while running {self.job_name}; "
                           f"running it directly.")
        return self.run_instead_of_worker()

    def replace_foreign_output(self, content: dict) -> None:
        """
        Replace the job's output.yml with one that reports the ticket's error, unless this job's ticket wrote it or
        the job was run directly.

        Args:
            content (dict): The content of the job's finished ticket.
        """
        if content.get('ran_directly'):
            return
        output = read_yaml_file(self.local_path_to_output_file) if os.path.isfile(self.local_path_to_output_file) \
            else None
        if isinstance(output, dict) and output.get('ticket') == self.job_id:
            return
        if output is not None:
            logger.warning(f'The output of ASE job {self.job_name} was written by another worker ticket; ignoring it.')
        save_yaml_file(self.local_path_to_output_file,
                       {'ticket': self.job_id, 'error': content.get('error') or 'The worker wrote no output.'})

    def run_instead_of_worker(self) -> str:
        """
        Run a job directly that was submitted to a worker but cannot finish there, and mark its ticket as done.

        Returns:
            str: The job's server status, ``done``.
        """
        self.initial_time = datetime.datetime.now()
        self.run_directly()
        self.final_time = datetime.datetime.now()
        finish_ticket(self.worker_spool, self.job_id,
                      {'status': 'done', 'ran_directly': True,
                       'started': self.initial_time.timestamp(), 'finished': self.final_time.timestamp()})
        return 'done'

    def delete(self) -> None:
        """
        Delete the job. A queued worker ticket is withdrawn; a ticket a worker is running is left to finish there,
        and is no longer tracked. A job without a worker ticket is deleted from its server's queue.
        """
        if not self.is_worker_ticket():
            super().delete()
            return
        if withdraw_ticket(self.worker_spool, self.job_id):
            logger.debug(f'Withdrew the worker ticket of {self.job_name}.')
            return
        state, content = get_ticket_status(self.worker_spool, self.job_id)
        if state == 'running':
            logger.warning(f"ASE job {self.job_name} is running in worker {content.get('worker')} and cannot be "
                           f"deleted; it will finish there.")

    def set_files(self) -> None:
        """
        Set files to be uploaded and downloaded. Writes the files if needed.
        """
        # 1. Upload
        if self.execution_type != 'incore' and not self.worker_spool:
            # ``JobAdapter.execute()`` calls ``upload_files()`` *before* ``execute_queue()``, and
            # ``_initialize_adapter()`` calls this method while the job is being constructed, so a
            # queue job's files have to be written here - as the Gaussian, Orca and xTB adapters do
            # - or the upload raises "InputError: Cannot upload a non-existing file".
            # An incore job is not uploaded and writes its input in ``execute_incore()``.
            self.write_submit_script()
            self.files_to_upload.append(self.get_file_property_dictionary(file_name=self.determine_submit_filename()))
            self.write_input_file()
            self.files_to_upload.append(self.get_file_property_dictionary(file_name='input.yml'))
            self.files_to_upload.append(self.get_file_property_dictionary(file_name='ase_script.py',
                                                                         local=self.script_path))
            if self.server == 'local':
                shutil.copyfile(self.script_path, os.path.join(self.local_path, 'ase_script.py'))
        # 2. Download
        self.files_to_download.append(self.get_file_property_dictionary(file_name='output.yml'))

    def set_additional_file_paths(self) -> None:
        """
        Set additional file paths specific for the adapter.
        """
        pass

    def set_input_file_memory(self) -> None:
        """
        Set the input_file_memory attribute.
        """
        pass

    def determine_submit_config(self) -> dict:
        """
        Determine the cluster submission knobs for this job, taken from the level's ``args['block']``.

        Recognized keys (all optional):

        - ``env_setup``: shell lines to run on the compute node before the ASE script, e.g.
          ``module load CUDA/12.1; conda activate UMA_env``. Its case is preserved (see
          ``CASE_SENSITIVE_BLOCK_ARGS`` in ``arc/level.py``), so module and env names survive intact.
        - ``gpu_resource``: a scheduler GPU request, appended to the PBS ``select`` statement
          (e.g. ``ngpus=1``) or used as the Slurm ``--gres`` value (e.g. ``gpu:1``).
        - ``python``: the python executable **on the server**. ``self.python_executable`` is
          resolved against the ARC host's conda envs and generally does not exist on a remote server.
        - ``queue``: the queue to submit to, if not already set on the job or in the server settings.

        Returns:
            dict: The resolved submit configuration.
        """
        block = (self.args or dict()).get('block', dict()) or dict()
        default_queue, _ = next(iter(servers.get(self.server, dict()).get('queues', dict()).items()), (None, None))
        return {'queue': self.queue or block.get('queue') or default_queue,
                'env_setup': block.get('env_setup', ''),
                'gpu_resource': block.get('gpu_resource', ''),
                'python': block.get('python', ''),
                }

    def determine_submit_filename(self) -> str:
        """
        Return the filename ARC will submit for this job.

        A queue-executed PBS/Slurm job must be written under the scheduler-specific name that
        ``submit_job()`` invokes (``submit_filenames``, e.g. ``submit.sl`` for Slurm), or the
        submission fails because the file it names is not on disk. Everything else uses the plain
        ``submit.sh`` the bare script is written to.

        Returns:
            str: The submit-script filename.
        """
        cluster_soft = servers.get(self.server, dict()).get('cluster_soft', '') if self.server is not None else ''
        if self.execution_type != 'incore' and cluster_soft in QUEUE_CLUSTER_SOFT:
            return submit_filenames[cluster_soft]
        return 'submit.sh'

    def get_queue_submit_script(self, command: str, config: dict, cluster_soft: str) -> str:
        """
        Compose a cluster submit script for a queue-executed ASE job.

        Formats the server-independent ``ase_submit`` template (in ``arc/settings/submit.py``,
        keyed by cluster software) with this job's resources and submit config. The thread-pool
        exports pin the numerical libraries (torch, NumPy) to the cores the scheduler granted, so a
        shared node is not oversubscribed.

        Args:
            command (str): The command running the ASE script on the compute node.
            config (dict): The output of ``determine_submit_config()``.
            cluster_soft (str): The lowercased cluster software name ('pbs' or 'slurm').

        Returns:
            str: The submit script content.
        """
        if cluster_soft not in ase_submit:
            raise NotImplementedError(f"No ASE submit template for cluster software '{cluster_soft}'. "
                                      f"Available templates: {list(ase_submit.keys())}")
        memory = int(self.submit_script_memory) if isinstance(self.submit_script_memory, (int, float)) \
            else self.submit_script_memory
        time_format = next((v for k, v in t_max_format.items() if k.lower() == cluster_soft), 'hours')
        pwd = self.local_path if self.server is None or str(self.server).lower() == 'local' else self.remote_path
        queue, gpu_resource = config['queue'], config['gpu_resource']
        format_kwargs = {'name': self.job_server_name, 'cpus': self.cpu_cores, 'memory': memory,
                         't_max': self.format_max_job_time(time_format=time_format), 'pwd': pwd,
                         'env_setup': config['env_setup'], 'command': command}
        if cluster_soft == 'pbs':
            format_kwargs['queue_directive'] = f'#PBS -q {queue}\n' if queue else ''
            format_kwargs['gpu_select'] = f':{gpu_resource}' if gpu_resource else ''
        else:
            format_kwargs['queue_directive'] = f'#SBATCH -p {queue}\n' if queue else ''
            format_kwargs['gpu_directive'] = f'#SBATCH --gres={gpu_resource}\n' if gpu_resource else ''
        return ase_submit[cluster_soft].format(**format_kwargs)

    def write_submit_script(self) -> None:
        """
        Write the submission script.

        An incore job only has to invoke the ASE script. A queue job additionally needs cluster
        scheduler directives, an environment setup preamble (``conda activate uma_env`` for UMA), a
        server-side python executable, and - for a GPU run - a GPU resource request; a bare
        ``#!/bin/bash`` script carries none of those and lands on the queue's defaults with a python
        path that only exists on the ARC host. See ``determine_submit_config()`` for the knobs.
        """
        config = self.determine_submit_config()
        cluster_soft = servers.get(self.server, dict()).get('cluster_soft', '') if self.server is not None else ''
        queue_job = self.execution_type != 'incore' and cluster_soft in QUEUE_CLUSTER_SOFT
        if self.execution_type != 'incore' and cluster_soft and not queue_job:
            logger.warning(f"Job {self.job_name} is queued on {self.server}, whose cluster software is "
                           f"'{cluster_soft}'; ASE submit templates exist only for {QUEUE_CLUSTER_SOFT}. "
                           f"Writing a bare shell script with no scheduler directives.")
        if queue_job and not config['python']:
            logger.warning(f"Job {self.job_name} is submitted to {self.server}, but no server-side python "
                           f"was given in args['block']['python']; falling back to {self.python_executable}, "
                           f"which was resolved on this machine and may not exist there.")
        python_executable = config['python'] or self.python_executable
        if queue_job:
            # trsh_job_queue() skips queues already in attempted_queues; record the one we submit to
            # here, as JobAdapter.write_submit_script() does, so a failed submission moves on.
            if config['queue'] and config['queue'] not in self.attempted_queues:
                self.attempted_queues.append(config['queue'])
            # The script cd's into the job directory, so address the ASE script relative to it.
            command = f'{python_executable} "$JOB_DIR/ase_script.py" --yml_path "$JOB_DIR"'
            # ``ase_submit`` is ARC's own dict and is keyed in lower case, unlike settings' scheduler dicts.
            content = self.get_queue_submit_script(command=command, config=config,
                                                   cluster_soft=cluster_soft.lower())
        else:
            # A job with no server (and hence no remote path) runs out of its local directory.
            path = self.remote_path or self.local_path
            remote_script_path = os.path.join(path, 'ase_script.py')
            command = f"{python_executable} {remote_script_path} --yml_path {path}"
            content = f"#!/bin/bash\n\n{command}\n"
        with open(os.path.join(self.local_path, self.determine_submit_filename()), 'w') as f:
            f.write(content)

    def parse_results(self) -> None:
        """
        Parse the output.yml generated by ase_script.py.
        """
        out_path = os.path.join(self.local_path, 'output.yml')
        if os.path.isfile(out_path):
            results = read_yaml_file(out_path)
            self.electronic_energy = results.get('sp')
            self.xyz_out = results.get('opt_xyz') or results.get('xyz')
            self.frequencies = results.get('freqs')
            self.hessian = results.get('hessian')
            self.normal_modes = results.get('modes')
            self.reduced_masses = results.get('reduced_masses')
            self.force_constants = results.get('force_constants')
            for warning in results.get('warnings') or list():
                logger.warning(f"ASE job warning: {warning}")
            if 'error' in results:
                logger.error(f"ASE job error: {results['error']}")

register_job_adapter('ase', ASEAdapter)
