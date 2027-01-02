"""
ARC's main module.
To run ARC through its API, first make an instance of the ARC class, then call the .execute() method. For example::

  arc = ARC(project='ArcDemo', species=[spc0, spc1, spc2])
  arc.execute()

Where ``spc0``, ``spc1``, and ``spc2`` in the above example are :ref:`ARCSpecies <species>` objects.
"""

import copy
import datetime
import logging
import os
import shutil
import time
from collections.abc import Callable, Iterator

from IPython.display import display

from arc.common import (ARC_INPUT_SCHEMA_VERSION,
                        VERSION,
                        ARC_PATH,
                        absolute_project_directory,
                        check_ess_settings,
                        delete_check_files,
                        get_logger,
                        get_temperature_tuple,
                        initialize_job_types,
                        initialize_log,
                        log_footer,
                        replace_left_path,
                        save_yaml_file,
                        time_lapse,
                        warn_of_replaced_paths,
                        )
from arc.exceptions import InputError, SettingsError, SpeciesError
from arc.imports import settings
from arc.level import (IRC_ESS_BESIDES_GAUSSIAN, Level, adaptive_levels_as_list, assign_frequency_scale_factor,
                       get_freq_level_for_composite_method)
from arc.job.adapters.common import default_incore_adapters, get_available_ess, ts_adapters_used_by_the_map
from arc.job.adapters.orca import get_reserved_irc_settings, orca_can_follow_irc
from arc.job.factory import get_registered_job_adapters
from arc.job.ssh import check_servers_known_hosts, delete_check_files_on_servers
from arc.job.ssh_pool import borrow_ssh_client, reset_default_pool
from arc.output import _match_arkane_correction_keys, write_output_yml
from arc.processor import process_arc_project, resolve_neb_level
from arc.reaction import ARCReaction
from arc.scheduler import Scheduler, get_level_name
from arc.species.converter import str_to_xyz
from arc.species.species import ARCSpecies
from arc.statmech.adapter import StatmechEnum
from arc.statmech.arkane import (_parse_lot_params, check_arkane_aec, check_arkane_bacs, normalized_method_and_basis,
                               record_harmonic_fallback_warnings)
from arc.utils.scale import determine_scaling_factors


logger = get_logger()

default_levels_of_theory, servers, valid_chars, default_job_types, default_job_settings, global_ess_settings = \
    settings['default_levels_of_theory'], settings['servers'], settings['valid_chars'], settings['default_job_types'], \
    settings['default_job_settings'], settings['global_ess_settings']


class ARC(object):
    """
    The main ARC class.

    Args:
        project (str, optional): The project's name. Used for naming the working directory.
        species (list, optional): Entries are :ref:`ARCSpecies <species>` objects.
        reactions (list, optional): A list of :ref:`ARCReaction <reaction>` objects.
        level_of_theory (str, optional): A shortcut representing either sp//geometry levels or a composite method.
                                         e.g., 'CBS-QB3', 'CCSD(T)-F12a/aug-cc-pVTZ//B3LYP/6-311++G(3df,3pd)'...
                                         Notice that this argument does NOT support levels with slashes in the name.
                                         e.g., 'ZINDO/2', 'DLPNO-MP2-F12/D'
                                         For these cases, use the dictionary-type job-specific level of theory arguments
                                         instead (e.g., ``opt_level``).
        composite_method (str, dict, Level, optional): Composite method.
        conformer_level (str, dict, Level, optional): Level of theory for conformer searches.
        conformer_opt_level (str, dict, Level, optional): Level of theory for conformer searches, interchangable with `conformer_level`.
        conformer_sp_level (str, dict, Level, optional): Level of theory for conformer sp jobs after opt.
        opt_level (str, dict, Level, optional): Level of theory for geometry optimization.
        freq_level (str, dict, Level, optional): Level of theory for frequency calculations.
        sp_level (str, dict, Level, optional): Level of theory for single point calculations.
        scan_level (str, dict, Level, optional): Level of theory for rotor scans.
        ts_guess_level (str, dict, Level, optional): Level of theory for comparisons of TS guesses between different methods.
        irc_level (str, dict, Level, optional): The level of theory to use for IRC calculations.
        orbitals_level (str, dict, Level, optional): Level of theory for molecular orbitals calculations.
        bac_type (str, optional): The bond additivity correction type. 'p' for Petersson- or 'm' for Melius-type BAC.
                                  Default: 'p'. ``None`` to not use BAC.
        job_types (dict, optional): A dictionary of job types to execute. Keys are job types, values are boolean.
        arkane_level_of_theory (dict | Level | str, optional):
            The Arkane level of theory to use for AEC and BAC.

            Note:
                This argument is a ``Level`` type, not a ``LevelOfTheory`` type.
                This argument will only affect AEC/BAC, not the frequency scaling factor.

        T_min (tuple, optional): The minimum temperature for kinetics computations, e.g., ``(500, 'K')``.
        T_max (tuple, optional): The maximum temperature for kinetics computations, e.g., ``(3000, 'K')``.
        T_count (int, optional): The number of temperature points between ``T_min`` and ``T_max``.
        verbose (int, optional): The logging level to use.
        project_directory (str, optional): The path to the project directory.
        max_job_time (float, optional): The maximal allowed job time on the server in hours (can be fractional).
        allow_nonisomorphic_2d (bool, optional): Whether to optimize species even if they do not have a 3D conformer
                                                 that is isomorphic to the 2D graph representation.
        job_memory (int, optional): The total allocated job memory in GB (14 by default to be lower than 90% * 16 GB).
        ess_settings (dict, optional): A dictionary of available ESS (keys) and a corresponding server list (values).
        bath_gas (str, optional): A bath gas. Currently used in OneDMin to calc L-J parameters.
                                  Allowed values are He, Ne, Ar, Kr, H2, N2, O2.
        adaptive_levels (list, optional): A list of levels of theory for ranges of the number of heavy atoms in the
            molecule. Each entry is a dictionary with an ``atom_range`` 2-list (min_num_atoms, max_num_atoms; the upper
            bound may be ``'inf'``) and a ``levels`` mapping from job type to level of theory (str, dict or Level).
            Job types sharing a level may be given as a whitespace- or comma-separated key (e.g. ``'opt freq'``).
            Job types not defined in adaptive levels will have non-adaptive (regular) levels.
            Example::

                adaptive_levels = [{'atom_range': [1, 5],
                                    'levels': {'opt freq': 'wb97xd/6-311+g(2d,2p)',
                                               'sp': 'ccsd(t)-f12/aug-cc-pvtz-f12'}},
                                   {'atom_range': [6, 15],
                                    'levels': {'opt freq': 'b3lyp/cbsb7',
                                               'sp': 'dlpno-ccsd(t)/def2-tzvp'}},
                                   {'atom_range': [16, 'inf'],
                                    'levels': {'opt freq': 'b3lyp/6-31g(d,p)',
                                               'sp': 'wb97xd/6-311+g(2d,2p)'}}]

        freq_scale_factor (float, optional): The harmonic frequencies scaling factor. Could be automatically determined
                                             if not available in Arkane and not provided by the user.
        calc_freq_factor (bool, optional): Whether to calculate the frequencies scaling factor using Truhlar's method if
                                           it was not given by the user and could not be determined by Arkane. True to
                                           calculate, False to use user input / Arkane's value / Arkane's default.
        n_confs (int, optional): The number of lowest force field conformers to consider.
        e_confs (float, optional): The energy threshold in kJ/mol above the lowest energy conformer below which
                                   force field conformers are considered.
        keep_checks (bool, optional): Whether to keep ESS checkfiles when ARC terminates. ``True`` to keep,
                                      default is ``False``.
        dont_gen_confs (list, optional): A list of species labels for which conformer generation should be avoided
                                         if xyz is given.
        compare_to_rmg (bool, optional): If ``True`` data calculated from the RMG-database will be calculated and
                                         included on the parity plot.
        completed_job_records (list, optional): Per-job cost records accumulated by the Scheduler. Only used for
                                                restarting, so that a restarted run keeps its cost history.
        compute_thermo (bool, optional): Whether to compute thermodynamic properties for converged species.
        compute_rates (bool, optional): Whether to compute rate coefficients for converged reactions.
        compute_transport (bool, optional): Whether to compute transport properties for converged species.
        specific_job_type (str, optional): A specific job type to execute.
                                           Legal strings are job types (keys of job_types dict).
        thermo_adapter (str, optional): The statmech software to use for thermodynamic property calculations.
                                        Default: 'Arkane'.
        kinetics_adapter (str, optional): The statmech software to use for kinetic rate coefficient calculations.
                                          Default: 'Arkane'.
        trsh_ess_jobs (bool, optional): Whether to attempt troubleshooting failed ESS jobs. Default is ``True``.
        trsh_rotors (bool, optional): Whether to attempt troubleshooting failed rotor scan jobs. Default is ``True``.
        output (dict, optional): Output dictionary with status and final QM file paths for all species.
                                 Only used for restarting.
        output_multi_spc (dict, optional): Output dictionary with status and final QM file paths for the multi species. 
                                           Only used for restarting.
        running_jobs (dict, optional): A dictionary of jobs submitted in a precious ARC instance, used for restarting.
        ts_adapters (list, optional): Entries represent different TS adapters.
        report_e_elect (bool, optional): Whether to report electronic energy. Default is ``False``.
        skip_nmd (bool, optional): Whether to skip normal mode displacement check. Default is ``False``.
        allow_not_verified_in_libraries (bool, optional): Whether to write not verified species and reactions
                                                          (e.g., ``conformer_verified`` is ``False``) to the RMG
                                                          libraries, with the cause in their comment.
                                                          Default is ``False``.
        schema_version (int, optional): The input schema version read from a restart file.
                                        Accepted for restart compatibility and ignored.
        arc_version (str, optional): The ARC version that wrote a restart file.
                                     Accepted for restart compatibility and ignored.

    Attributes:
        project (str): The project's name. Used for naming the working directory.
        project_directory (str): The path to the project directory.
        species (list): A list of :ref:`ARCSpecies <species>` objects.
        reactions (list): A list of :ref:`ARCReaction <reaction>` objects.
        level_of_theory (str): A shortcut representing either sp//geometry levels or a composite method.
        composite_method (Level): Composite method.
        conformer_opt_level (Level): Level of theory for conformer searches.
        conformer_sp_level (Level): Level of theory for conformer sp jobs after opt.
        opt_level (Level): Level of theory for geometry optimization.
        freq_level (Level): Level of theory for frequency calculations.
        sp_level (Level): Level of theory for single point calculations.
        scan_level (Level): Level of theory for rotor scans.
        ts_guess_level (Level): Level of theory for comparisons of TS guesses between different methods.
        irc_level (Level): The level of theory to use for IRC calculations.
        orbitals_level (Level): Level of theory for molecular orbitals calculations.
        adaptive_levels (dict): The processed adaptive levels, keyed by (min_num_atoms, max_num_atoms) tuples, each
            mapping job-type tuples to ``Level`` objects (built from the user-facing ``adaptive_levels`` list).
            Job types not defined in adaptive levels will have non-adaptive (regular) levels.
        output (dict): Output dictionary with status and final QM file paths for all species. Only used for restarting,
                       the actual object used is in the Scheduler class.
        output_multi_spc (dict): Output dictionary with status and final QM file paths for the multi species. 
                                 Only used for restarting, the actual object used is in the Scheduler class.
        bac_type (str): The bond additivity correction type. 'p' for Petersson- or 'm' for Melius-type BAC.
                        ``None`` to not use BAC.
        arkane_level_of_theory (Level): The Arkane level of theory to use for AEC and BAC.
        freq_scale_factor (float): The harmonic frequencies scaling factor. Could be automatically determined if not
                                   available in Arkane and not provided by the user.
        calc_freq_factor (bool): Whether to calculate the frequencies scaling factor using Truhlar's method if it was
                                 not given by the user and could not be determined by Arkane. True to calculate, False
                                 to use user input / Arkane's value / Arkane's default.
        ess_settings (dict): A dictionary of available ESS (keys) and a corresponding server list (values).
        available_ess (list[str] | None): The programs the run can use, from which the software of a level that does
                                          not state one is chosen.
        t0 (float): Initial time when the project was spawned.
        n_confs (int): The number of lowest force field conformers to consider.
        e_confs (float): The energy threshold in kJ/mol above the lowest energy conformer below which
                         force field conformers are considered.
        execution_time (str): Overall execution time.
        lib_long_desc (str): A multiline description of levels of theory for the outputted RMG libraries.
        running_jobs (dict): A dictionary of jobs submitted in a precious ARC instance, used for restarting.
        T_min (tuple): The minimum temperature for kinetics computations, e.g., (500, 'K').
        T_max (tuple): The maximum temperature for kinetics computations, e.g., (3000, 'K').
        T_count (int): The number of temperature points between ``T_min`` and ``T_max``.
        max_job_time (float): The maximal allowed job time on the server in hours (can be fractional).
        allow_nonisomorphic_2d (bool): Whether to optimize species even if they do not have a 3D conformer that is
                                       isomorphic to the 2D graph representation.
        memory (int): The total allocated job memory in GB (14 by default to be lower than 90% * 16 GB).
        job_types (dict): A dictionary of job types to execute. Keys are job types, values are boolean.
        specific_job_type (str): A specific job type to execute. Legal strings are job types (keys of job_types dict).
        bath_gas (str): A bath gas. Currently used in OneDMin to calc L-J parameters.
                        Allowed values are He, Ne, Ar, Kr, H2, N2, O2.
        keep_checks (bool): Whether to keep all Gaussian checkfiles when ARC terminates. True to keep, default is False.
        dont_gen_confs (list): A list of species labels for which conformer generation should be avoided
                               if xyz is given.
        compare_to_rmg (bool): If ``True`` data calculated from the RMG-database will be calculated and included on the
                               parity plot.
        completed_job_records (list): Per-job cost records accumulated by the Scheduler, carried across a restart.
        compute_thermo (bool): Whether to compute thermodynamic properties for converged species.
        compute_rates (bool): Whether to compute rate coefficients for converged reactions.
        compute_transport (bool): Whether to compute transport properties for converged species.
        thermo_adapter (str): The statmech software to use for thermodynamic property calculations.
        kinetics_adapter (str): The statmech software to use for kinetic rate coefficient calculations.
        fine_only (bool): If ``self.job_types['fine'] and not self.job_types['opt']`` ARC will not run optimization
                          jobs without fine=True
        trsh_ess_jobs (bool): Whether to attempt troubleshooting failed ESS jobs. Default is ``True``.
        trsh_rotors (bool): Whether to attempt troubleshooting failed rotor scan jobs. Default is ``True``.
        ts_adapters (list): Entries represent different TS adapters.
        report_e_elect (bool): Whether to report electronic energy.
        skip_nmd (bool): Whether to skip normal mode displacement check.
        allow_not_verified_in_libraries (bool): Whether to write not verified entries to the RMG libraries.

    """

    def __init__(self,
                 adaptive_levels: dict | None = None,
                 allow_nonisomorphic_2d: bool = False,
                 arkane_level_of_theory: dict | Level | str | None = None,
                 bac_type: str | None = 'p',
                 bath_gas: str | None = None,
                 calc_freq_factor: bool = True,
                 compare_to_rmg: bool = True,
                 completed_job_records: list | None = None,
                 composite_method: str | dict | Level | None = None,
                 compute_rates: bool = True,
                 compute_thermo: bool = True,
                 compute_transport: bool = False,
                 conformer_level: str | dict | Level | None = None,
                 conformer_opt_level: str | dict | Level | None = None,
                 conformer_sp_level: str | dict | Level | None = None,
                 dont_gen_confs: list[str] = None,
                 e_confs: float = 5.0,
                 ess_settings: dict[str, str | list[str]] = None,
                 freq_level: str | dict | Level | None = None,
                 freq_scale_factor: float | None = None,
                 irc_level: str | dict | Level | None = None,
                 keep_checks: bool = False,
                 kinetics_adapter: str = 'Arkane',
                 job_memory: int | None = None,
                 job_types: dict[str, bool] | None = None,
                 level_of_theory: str = '',
                 max_job_time: float | None = None,
                 n_confs: int = 10,
                 opt_level: str | dict | Level | None = None,
                 orbitals_level: str | dict | Level | None = None,
                 output: dict | None = None,
                 output_multi_spc: dict | None = None,
                 project: str | None = None,
                 project_directory: str | None = None,
                 reactions: list[ARCReaction] | None = None,
                 rotor_scan_resolution: float | None = None,
                 running_jobs: dict | None = None,
                 scan_level: str | dict | Level | None = None,
                 sp_level: str | dict | Level | None = None,
                 species: list[ARCSpecies] | None = None,
                 specific_job_type: str = '',
                 T_min: tuple[float, str] | None = None,
                 T_max: tuple[float, str] | None = None,
                 T_count: int = 50,
                 thermo_adapter: str = 'Arkane',
                 trsh_ess_jobs: bool = True,
                 trsh_rotors: bool = True,
                 ts_adapters: list[str] = None,
                 ts_guess_level: str | dict | Level | None = None,
                 verbose=logging.INFO,
                 report_e_elect: bool | None = False,
                 skip_nmd: bool | None = False,
                 allow_not_verified_in_libraries: bool = False,
                 schema_version: int | None = None,
                 arc_version: str | None = None,
                 ):

        if project is None:
            raise ValueError('A project name must be provided for a new project')
        self.project = project
        self.check_project_name()

        self.__version__ = VERSION
        self.verbose = verbose
        self.project_directory = absolute_project_directory(project_directory, base=os.getcwd()) if project_directory \
            else os.path.join(ARC_PATH, 'Projects', self.project)
        os.makedirs(self.project_directory, exist_ok=True)
        self.output = output
        self.output_multi_spc = output_multi_spc
        self.standardize_output_paths()  # depends on self.project_directory
        self.running_jobs = running_jobs or dict()
        for jobs in self.running_jobs.values():
            for job in jobs:
                if 'xyz' in job.keys():
                    job['xyz'] = str_to_xyz(job['xyz'])
        self.lib_long_desc = ''
        self.unique_species_labels = list()
        self.max_job_time = max_job_time or default_job_settings.get('job_time_limit_hrs', 120)
        self.allow_nonisomorphic_2d = allow_nonisomorphic_2d
        self.memory = job_memory or default_job_settings.get('job_total_memory_gb', 14)
        self.calc_freq_factor = calc_freq_factor
        self.keep_checks = keep_checks
        self.compare_to_rmg = compare_to_rmg
        self.completed_job_records = completed_job_records or list()
        self.compute_thermo = compute_thermo
        self.compute_rates = compute_rates
        self.trsh_ess_jobs = trsh_ess_jobs
        self.trsh_rotors = trsh_rotors
        self.compute_transport = compute_transport
        self.thermo_adapter = StatmechEnum(thermo_adapter.lower()).value
        self.kinetics_adapter = StatmechEnum(kinetics_adapter.lower()).value
        lowest_T, _ = get_temperature_tuple(T_min, name='T_min') or (300, 'K')
        highest_T, _ = get_temperature_tuple(T_max, name='T_max') or (3000, 'K')
        if lowest_T >= highest_T:
            raise InputError(f'T_min must be lower than T_max. Got: T_min = {lowest_T} K, T_max = {highest_T} K.')
        self.T_min = T_min
        self.T_max = T_max
        self.T_count = T_count
        self.specific_job_type = specific_job_type
        self.job_types = job_types or default_job_types
        self.job_types = initialize_job_types(job_types, specific_job_type=self.specific_job_type)
        self.bath_gas = bath_gas
        self.rotor_scan_resolution = check_rotor_scan_resolution(rotor_scan_resolution)
        self.n_confs = n_confs
        self.e_confs = e_confs
        initialize_log(log_file=os.path.join(self.project_directory, 'arc.log'), project=self.project,
                       project_directory=self.project_directory, verbose=self.verbose)
        check_servers_known_hosts()
        self.dont_gen_confs = dont_gen_confs or list()
        self.t0 = time.time()  # init time
        self.execution_time = None
        self.bac_type = bac_type
        self.freq_scale_factor = freq_scale_factor
        self.ts_adapters = ts_adapters
        self.report_e_elect = report_e_elect
        self.skip_nmd = skip_nmd
        if not isinstance(allow_not_verified_in_libraries, bool):
            raise InputError(f'allow_not_verified_in_libraries must be true or false, '
                             f'got {allow_not_verified_in_libraries!r}')
        self.allow_not_verified_in_libraries = allow_not_verified_in_libraries
        registered_job_adapters = get_registered_job_adapters()
        mapped_ts_adapters = ts_adapters_used_by_the_map(registered=None)
        for ts_adapter in self.ts_adapters or list():
            if ts_adapter.lower() not in registered_job_adapters.keys() and ts_adapter.lower() not in mapped_ts_adapters:
                raise InputError(f'Unknown TS adapter: "{ts_adapter}"')

        # attributes related to level of theory specifications
        self.level_of_theory = level_of_theory
        self.composite_method = composite_method or None
        self.conformer_opt_level = conformer_level or conformer_opt_level or None
        self.conformer_sp_level = conformer_sp_level or None
        self.opt_level = opt_level or None
        self.freq_level = freq_level or None
        self.sp_level = sp_level or None
        self.scan_level = scan_level or None
        self.ts_guess_level = ts_guess_level or None
        self.irc_level = irc_level or None
        self.orbitals_level = orbitals_level or None

        # species
        self.species = species or list()
        converted_species, indices_to_pop = list(), list()
        for i, spc in enumerate(self.species):
            if isinstance(spc, dict):
                # dict representation for ARCSpecies
                indices_to_pop.append(i)
                converted_species.append(ARCSpecies(species_dict=spc))
            elif not isinstance(spc, ARCSpecies):
                raise ValueError(f'A species should either be an RMG Species object, an ARCSpecies object, '
                                 f'or a dictionary representation of the later.\nGot: {type(spc)} for {spc}')
        for i in reversed(range(len(self.species))):  # pop from the end, so other indices won't change
            if i in indices_to_pop:
                self.species.pop(i)
        self.species.extend(converted_species)
        for spc in self.species:
            if spc.rotors_dict is not None:
                for rotor_num, rotor_dict in spc.rotors_dict.items():
                    if rotor_dict['scan_path'] and not os.path.isfile(rotor_dict['scan_path']) and rotor_dict['success']:
                        # try correcting relative paths
                        if os.path.isfile(os.path.join(ARC_PATH, rotor_dict['scan_path'])):
                            spc.rotors_dict[rotor_num]['scan_path'] = os.path.join(ARC_PATH, rotor_dict['scan_path'])
                        elif os.path.isfile(os.path.join(ARC_PATH, 'Projects', rotor_dict['scan_path'])):
                            spc.rotors_dict[rotor_num]['scan_path'] = \
                                os.path.join(ARC_PATH, 'Projects', rotor_dict['scan_path'])
                        else:
                            raise SpeciesError(f'Could not find rotor scan output file for rotor {rotor_num} of '
                                               f'species {spc.label}: {rotor_dict["scan_path"]}')
        if self.job_types['bde']:
            self.add_hydrogen_for_bde()
        self.determine_unique_species_labels()

        # reactions
        self.reactions = reactions or list()
        converted_reactions, indices_to_pop = list(), list()
        for i, rxn in enumerate(self.reactions):
            if isinstance(rxn, dict):
                # dict representation for ARCReaction as in a YAML input file
                indices_to_pop.append(i)
                converted_reactions.append(ARCReaction(reaction_dict=rxn, species_list=self.species))
            elif not isinstance(rxn, ARCReaction):
                raise ValueError(f'An input reaction should be an `ARCReaction` object. Got:\n{type(rxn)} for {rxn}')
        for i in reversed(range(len(self.reactions))):  # pop from the end, so other indices won't change
            if i in indices_to_pop:
                self.reactions.pop(i)
        self.reactions.extend(converted_reactions)
        for rxn_index, arc_rxn in enumerate(self.reactions):
            arc_rxn.index = rxn_index

        self.ess_settings = check_ess_settings(ess_settings or global_ess_settings,
                                               ts_adapters=self.ts_adapters)
        if not self.ess_settings:
            # Use the "radar" feature if ess_settings are still unavailable.
            self.determine_ess_settings()
        self.available_ess = get_available_ess(self.ess_settings)
        self._needs_ess_settings_to_start, self._irc_levels_of_ess_settings = False, list()
        self.adaptive_levels = process_adaptive_levels(adaptive_levels, get_level=self.get_level,
                                                       get_irc_level=self.get_irc_level)
        self.arkane_level_of_theory = self.get_arkane_level(arkane_level_of_theory) \
            if arkane_level_of_theory is not None else None
        if self.adaptive_levels is not None:
            logger.info(f'Using the following adaptive levels of theory:\n{self.adaptive_levels}')

        # Determine if fine-only behavior is requested before determining chemistry for job types.
        self.fine_only = False
        if self.job_types['fine'] and not self.job_types['opt']:
            self.fine_only = True
            self.job_types['opt'] = True  # Run the optimizations, self.fine_only will make sure that they are fine.

        self.set_levels_of_theory()  # All level of theories should be Level types after this call.
        self._warn_year_on_non_arkane_levels()
        self.check_irc_level()
        self._check_levels_that_need_ess_settings()
        self._warn_levels_without_an_available_ess()
        if self.thermo_adapter == 'arkane':
            self.check_arkane_level_of_theory()
            if self.compute_thermo:
                warn_if_arkane_level_differs(arkane_level=self.arkane_level_of_theory,
                                             energy_level=self.composite_method or self.sp_level,
                                             adaptive_levels=self.adaptive_levels)

        if self.job_types['freq'] or self.composite_method is not None:
            self.check_freq_scaling_factor()

        if not self.trsh_ess_jobs:
            logger.info('\n')
            logger.warning('Not troubleshooting ESS jobs!')
            logger.info('\n')
        elif not self.trsh_rotors:
            logger.info('\n')
            logger.warning('Not troubleshooting rotor scan jobs!')
            logger.info('\n')

        self.scheduler = None
        self.restart_dict = self.as_dict()
        self.backup_restart()

    def as_dict(self) -> dict:
        """
        A helper function for dumping this object as a dictionary in a YAML file for restarting ARC.
        """
        restart_dict = dict()
        restart_dict['schema_version'] = ARC_INPUT_SCHEMA_VERSION
        restart_dict['arc_version'] = VERSION
        if self.adaptive_levels is not None:
            restart_dict['adaptive_levels'] = adaptive_levels_as_list(self.adaptive_levels)
        if self.allow_nonisomorphic_2d:
            restart_dict['allow_nonisomorphic_2d'] = self.allow_nonisomorphic_2d
        if self.arkane_level_of_theory is not None:
            restart_dict['arkane_level_of_theory'] = self.arkane_level_of_theory.as_dict() \
                if isinstance(self.arkane_level_of_theory, Level) else self.arkane_level_of_theory
        if self.bac_type != 'p':
            restart_dict['bac_type'] = self.bac_type
        if self.bath_gas is not None:
            restart_dict['bath_gas'] = self.bath_gas
        if not self.calc_freq_factor:
            restart_dict['calc_freq_factor'] = self.calc_freq_factor
        if not self.compare_to_rmg:
            restart_dict['compare_to_rmg'] = self.compare_to_rmg
        if self.completed_job_records:
            restart_dict['completed_job_records'] = self.completed_job_records
        if self.composite_method is not None:
            restart_dict['composite_method'] = self.composite_method.as_dict()
        if not self.compute_rates:
            restart_dict['compute_rates'] = self.compute_rates
        if not self.compute_thermo:
            restart_dict['compute_thermo'] = self.compute_thermo
        if self.compute_transport:
            restart_dict['compute_transport'] = self.compute_transport
        if self.conformer_opt_level is not None:
            restart_dict['conformer_opt_level'] = self.conformer_opt_level.as_dict()
        if self.conformer_sp_level is not None:
            restart_dict['conformer_sp_level'] = self.conformer_sp_level.as_dict()
        if self.dont_gen_confs:
            restart_dict['dont_gen_confs'] = self.dont_gen_confs
        if self.ts_adapters is not None:
            restart_dict['ts_adapters'] = self.ts_adapters
        if self.e_confs != 5.0:
            restart_dict['e_confs'] = self.e_confs
        restart_dict['ess_settings'] = self.ess_settings
        if self.freq_level is not None and str(self.freq_level).split()[0] != default_levels_of_theory['freq']:
            restart_dict['freq_level'] = self.freq_level.as_dict() \
                if not isinstance(self.freq_level, (dict, str)) else self.freq_level
        if self.freq_scale_factor is not None:
            restart_dict['freq_scale_factor'] = self.freq_scale_factor
        if self.irc_level is not None and len(self.irc_level.method) \
                and str(self.irc_level).split()[0] != default_levels_of_theory['irc']:
            restart_dict['irc_level'] = self.irc_level.as_dict() \
                if not isinstance(self.irc_level, (dict, str)) else self.irc_level
        if self.keep_checks:
            restart_dict['keep_checks'] = self.keep_checks
        if self.kinetics_adapter != 'arkane':
            restart_dict['kinetics_adapter'] = self.kinetics_adapter
        restart_dict['job_memory'] = self.memory
        restart_dict['job_types'] = self.job_types
        if self.level_of_theory:
            restart_dict['level_of_theory'] = self.level_of_theory
        restart_dict['max_job_time'] = self.max_job_time
        if self.n_confs != 10:
            restart_dict['n_confs'] = self.n_confs
        if self.opt_level is not None and str(self.opt_level).split()[0] != default_levels_of_theory['opt']:
            restart_dict['opt_level'] = self.opt_level.as_dict() \
                if not isinstance(self.opt_level, (dict, str)) else self.opt_level
        if self.orbitals_level is not None and len(self.orbitals_level.method) \
                and str(self.orbitals_level).split()[0] != default_levels_of_theory['orbitals']:
            restart_dict['orbitals_level'] = self.orbitals_level.as_dict() \
                if not isinstance(self.orbitals_level, (dict, str)) else self.orbitals_level
        if self.output:
            restart_dict['output'] = self.output
        if self.output_multi_spc:
            restart_dict['output_multi_spc'] = self.output_multi_spc if self.output_multi_spc else dict()
        restart_dict['project'] = self.project
        if len(self.reactions):
            restart_dict['reactions'] = [rxn.as_dict() for rxn in self.reactions]
        if self.running_jobs:
            restart_dict['running_jobs'] = self.running_jobs
        if self.rotor_scan_resolution is not None:
            restart_dict['rotor_scan_resolution'] = self.rotor_scan_resolution
        if self.scan_level is not None and len(self.scan_level.method) \
                and str(self.scan_level).split()[0] != default_levels_of_theory['scan']:
            restart_dict['scan_level'] = self.scan_level.as_dict() \
                if not isinstance(self.scan_level, (dict, str)) else self.scan_level
        if self.sp_level is not None and len(self.sp_level.method) \
                and str(self.sp_level).split()[0] != default_levels_of_theory['sp']:
            restart_dict['sp_level'] = self.sp_level.as_dict() \
                if not isinstance(self.sp_level, (dict, str)) else self.sp_level
        restart_dict['species'] = [spc.as_dict() for spc in self.species]
        if self.specific_job_type:
            restart_dict['specific_job_type'] = self.specific_job_type
        for name, temperature in (('T_min', self.T_min), ('T_max', self.T_max)):
            if temperature is not None:
                value, unit = get_temperature_tuple(temperature, name=name)
                restart_dict[name] = [value, unit] if isinstance(temperature, (list, tuple)) else value
        if self.T_count != 50:
            restart_dict['T_count'] = self.T_count
        if self.thermo_adapter != 'arkane':
            restart_dict['thermo_adapter'] = self.thermo_adapter
        if not self.trsh_ess_jobs:
            restart_dict['trsh_ess_jobs'] = self.trsh_ess_jobs
        if not self.trsh_rotors:
            restart_dict['trsh_rotors'] = self.trsh_rotors
        if self.ts_guess_level is not None and str(self.ts_guess_level).split()[0] != default_levels_of_theory['ts_guesses']:
            restart_dict['ts_guess_level'] = self.ts_guess_level.as_dict() \
                if not isinstance(self.ts_guess_level, (dict, str)) else self.ts_guess_level
        if self.verbose != logging.INFO:
            restart_dict['verbose'] = int(self.verbose)
        if self.report_e_elect:
            restart_dict['report_e_elect'] = self.report_e_elect
        if self.skip_nmd:
            restart_dict['skip_nmd'] = self.skip_nmd
        if self.allow_not_verified_in_libraries:
            restart_dict['allow_not_verified_in_libraries'] = self.allow_not_verified_in_libraries
        return restart_dict

    def write_input_file(self, path=None):
        """
        Save the current attributes as an ARC input file.

        Args:
             path (str, optional): The full path for the generated input file.
        """
        if path is None:
            path = os.path.join(self.project_directory, 'input.yml')
        base_path = os.path.dirname(path)
        if not os.path.isdir(base_path):
            os.makedirs(base_path)
        logger.info(f'\n\nWriting input file to {path}')
        save_yaml_file(path=path, content=self.restart_dict)

    def execute(self) -> dict:
        """
        Execute ARC, releasing the SSH connections the run opened once it ends.

        The pooled connections (:mod:`arc.job.ssh_pool`) are held open for the lifetime of the
        run and closed here, in a ``finally``, so they are also released when the run raises or
        is interrupted, and so a consumer that drives ARC in-process rather than through
        ``ARC.py`` -- a library caller, a test, a pipe worker -- releases them too.

        Returns: dict
            Status dictionary indicating which species converged successfully.
        """
        try:
            return self._execute()
        finally:
            reset_default_pool()

    def _execute(self) -> dict:
        """
        Run the project: schedule every job, process the results and write the output.

        Returns: dict
            Status dictionary indicating which species converged successfully.
        """
        logger.info('\n')
        for species in self.species:
            if not isinstance(species, ARCSpecies):
                raise ValueError(f'All species must be ARCSpecies objects. Got {type(species)}')
            if species.is_ts:
                logger.info(f'Considering transition state: {species.label}')
            else:
                logger.info(f'Considering species: {species.label}')
                if species.mol is not None:
                    display(species.mol.copy(deep=True))
        logger.info('\n')
        for rxn in self.reactions:
            if not isinstance(rxn, ARCReaction):
                raise ValueError(f'All reactions be ARCReaction objects. Got {type(rxn)}')
        self.scheduler = Scheduler(project=self.project,
                                   species_list=self.species,
                                   rxn_list=self.reactions,
                                   composite_method=self.composite_method,
                                   conformer_opt_level=self.conformer_opt_level,
                                   conformer_sp_level=self.conformer_sp_level,
                                   opt_level=self.opt_level,
                                   freq_level=self.freq_level,
                                   sp_level=self.sp_level,
                                   scan_level=self.scan_level,
                                   ts_guess_level=self.ts_guess_level,
                                   irc_level=self.irc_level,
                                   orbitals_level=self.orbitals_level,
                                   ess_settings=self.ess_settings,
                                   job_types=self.job_types,
                                   bath_gas=self.bath_gas,
                                   restart_dict=self.restart_dict,
                                   project_directory=self.project_directory,
                                   max_job_time=self.max_job_time,
                                   allow_nonisomorphic_2d=self.allow_nonisomorphic_2d,
                                   memory=self.memory,
                                   adaptive_levels=self.adaptive_levels,
                                   n_confs=self.n_confs,
                                   e_confs=self.e_confs,
                                   dont_gen_confs=self.dont_gen_confs,
                                   trsh_ess_jobs=self.trsh_ess_jobs,
                                   trsh_rotors=self.trsh_rotors,
                                   rotor_scan_resolution=self.rotor_scan_resolution,
                                   fine_only=self.fine_only,
                                   ts_adapters=self.ts_adapters,
                                   report_e_elect=self.report_e_elect,
                                   skip_nmd=self.skip_nmd,
                                   output=self.output,
                                   )

        self.output = self.scheduler.output
        record_harmonic_fallback_warnings(self.output, self.scheduler.species_dict)
        save_yaml_file(path=os.path.join(self.project_directory, 'output', 'status.yml'), content=self.output)

        self.clean_check_files(remote_project_paths=self.scheduler.cleanable_remote_project_paths(),
                               keep_local=self.scheduler.keeps_local_check_files())
        self.delete_leftovers()

        self.save_project_info_file()

        aec_yml_sha256s = process_arc_project(thermo_adapter=self.thermo_adapter.lower(),
                                              kinetics_adapter=self.kinetics_adapter.lower(),
                                              project=self.project,
                                              project_directory=self.project_directory,
                                              species_dict=self.scheduler.species_dict,
                                              reactions=self.scheduler.rxn_list,
                                              output_dict=self.output,
                                              bac_type=self.bac_type,
                                              freq_scale_factor=self.freq_scale_factor,
                                              compute_thermo=self.compute_thermo,
                                              compute_rates=self.compute_rates,
                                              compute_transport=self.compute_transport,
                                              T_min=self.T_min,
                                              T_max=self.T_max,
                                              T_count=self.T_count or 50,
                                              lib_long_desc=self.lib_long_desc,
                                              compare_to_rmg=self.compare_to_rmg,
                                              sp_level=self.arkane_level_of_theory,
                                              freq_level=self.freq_level,
                                              skip_nmd=self.skip_nmd,
                                              allow_not_verified_in_libraries=self.allow_not_verified_in_libraries,
                                              )

        # Determine whether the user supplied the scale factor explicitly, or ARC looked it up.
        _freq_level_for_lookup = self.composite_method if self.composite_method is not None else self.freq_level
        _yml_scale = assign_frequency_scale_factor(level=_freq_level_for_lookup) if _freq_level_for_lookup is not None else None
        _user_provided_scale = (_yml_scale is None or _yml_scale != self.freq_scale_factor)

        try:
            has_ts_or_reaction = bool(self.scheduler.rxn_list) \
                or any(spc.is_ts for spc in self.scheduler.species_dict.values())
            neb_level = resolve_neb_level(self.scheduler.ts_adapters) if has_ts_or_reaction else None
            requested_levels = self.get_requested_levels_for_output()
            write_output_yml(
                project=self.project,
                project_directory=self.project_directory,
                species_dict=self.scheduler.species_dict,
                reactions=self.scheduler.rxn_list,
                output_dict=self.output,
                opt_level=self.get_performed_opt_level(),
                freq_level=self.freq_level,
                sp_level=self.sp_level,
                neb_level=neb_level,
                scan_level=requested_levels['scan_level'],
                irc_level=requested_levels['irc_level'],
                conformer_opt_level=requested_levels['conformer_opt_level'],
                conformer_sp_level=requested_levels['conformer_sp_level'],
                ts_guess_level=requested_levels['ts_guess_level'],
                composite_method=self.composite_method,
                freq_scale_factor=self.freq_scale_factor,
                freq_scale_factor_user_provided=_user_provided_scale,
                bac_type=self.bac_type,
                compute_thermo=self.compute_thermo,
                arkane_level_of_theory=self.arkane_level_of_theory,
                irc_requested=self.job_types.get('irc', True),
                rotors_requested=self.job_types.get('rotors'),
                t0=self.t0,
                completed_job_records=self.scheduler.completed_job_records,
                adaptive_levels=self.adaptive_levels,
                arc_aec_yml_sha256s=aec_yml_sha256s,
                ts_adapters=self.scheduler.ts_adapters,
                ts_adapters_source=self.scheduler.ts_adapters_source,
            )
        except Exception as e:
            logger.error(f'Could not write output.yml: {e}')

        status_dict = self.summary()
        log_footer(execution_time=self.execution_time)
        return status_dict

    def get_performed_opt_level(self) -> Level | None:
        """
        Get the configured opt level if all recorded optimizations ran at it, or if one is requested and none recorded.
        A warning names the levels that ran if one of them is another level.

        Returns:
            Level | None: The level, or ``None`` if it is not known. It is always ``None`` for a composite method.
        """
        if self.composite_method is not None or self.opt_level is None:
            return None
        ran = {species.opt_level for species in self.scheduler.species_dict.values()} - {None}
        if {get_level_name(level) for level in ran} - {get_level_name(self.opt_level.simple())}:
            logger.warning(f'The configured opt level is {self.opt_level.simple()}, but the optimizations ran at '
                           f'{", ".join(sorted(ran))}. The output file names no opt level.')
            return None
        return self.opt_level if ran or self.job_types['opt'] else None

    def save_project_info_file(self):
        """
        Save a project info file.

        Species that are absent from ``self.output`` (e.g., an IRC species deleted mid-run)
        are logged and are not listed in the info file nor in the accompanying YAML file.
        """
        self.execution_time = time_lapse(t0=self.t0)
        path = os.path.join(self.project_directory, f'{self.project}.info')
        if os.path.exists(path):
            os.remove(path)
        if self.job_types['fine']:
            fine_txt = '(using a fine grid)'
        else:
            fine_txt = '(NOT using a fine grid)'

        txt = ''
        txt += f'ARC v{self.__version__}\n'
        txt += f'ARC project {self.project}\n\nLevels of theory used:\n\n'
        txt += f'Conformer optimization:       {self.conformer_opt_level}\n'
        txt += f'Conformer single point:       {self.conformer_sp_level}\n'
        txt += f'TS guesses:       {self.ts_guess_level}\n'
        if self.composite_method is not None:
            txt += f'Composite method: {self.composite_method} {fine_txt}\n'
            txt += f'Frequencies:      {self.freq_level}\n'
        else:
            txt += f'Optimization:     {self.opt_level} {fine_txt}\n'
            txt += f'Frequencies:      {self.freq_level}\n'
            txt += f'Single point:     {self.sp_level}\n'
        if 'rotors' in self.job_types:
            txt += f'Rotor scans:      {self.scan_level}\n'
        else:
            txt += 'Not scanning rotors\n'
        if self.bac_type is not None:
            txt += f'Using {self.bac_type}-type bond additivity corrections for thermo\n'
        else:
            txt += 'NOT using bond additivity corrections for thermo\n'
        txt += f'\nUsing the following ESS settings: {self.ess_settings}\n'
        txt += '\nConsidered the following species and TSs:\n'
        unreported_labels = [species.label for species in self.species if species.label not in self.output]
        if unreported_labels:
            logger.warning(f'The following species are missing from the output dictionary and will not be '
                           f'reported in {self.project}.info nor in {self.project}_info.yml: {unreported_labels}')
        for species in self.species:
            if species.label not in self.output:
                continue
            descriptor = 'TS' if species.is_ts else 'Species'
            failed = '' if self.output[species.label]['convergence'] else ' (Failed!)'
            txt += f'{descriptor} {species.label}{failed} (run time: {species.run_time})\n'
        if self.reactions:
            for rxn in self.reactions:
                txt += f'Considered reaction: {rxn.label}\n'
        txt += f'\nOverall time since project initiation: {self.execution_time}'
        txt += '\n'

        with open(path, 'w') as f:
            f.write(str(txt))
        self.lib_long_desc = txt

        # Save a YAML file to be used by T3.
        content = dict()
        content['species'], content['reactions'] = list(), list()
        path = os.path.join(self.project_directory, f'{self.project}_info.yml')
        if os.path.exists(path):
            os.remove(path)
        for species in self.species:
            if not species.is_ts and species.label in self.output:
                spc_dict = dict()
                spc_dict['label'] = species.label
                spc_dict['success'] = self.output[species.label]['convergence']
                spc_dict['smiles'] = species.mol.copy(deep=True).to_smiles() if species.mol is not None else None
                spc_dict['adj'] = species.mol.copy(deep=True).to_adjacency_list() if species.mol is not None else None
                content['species'].append(spc_dict)
        for reaction in self.reactions:
            rxn_dict = dict()
            rxn_dict['label'] = reaction.label
            rxn_dict['success'] = self.output[reaction.ts_species.label]['convergence']
            content['reactions'].append(rxn_dict)
        save_yaml_file(path=path, content=content)

    def summary(self) -> dict:
        """
        Report status and data of all species / reactions.

        A converged species reports its warnings alongside its wavefunction stability verdict,
        as a species that failed reports them. A warning raised about a species that converged
        describes the number the run reports rather than the reason it has none: a mixed SCF
        reference, an analytic Hessian outside the range in which it is defined and a
        spin-contaminated wavefunction are all raised on a species that converges.

        Returns: dict
            Status dictionary indicating which species converged successfully.
        """
        status_dict = {}
        logger.info(f'\n\n\nAll jobs terminated. Summary for project {self.project}:\n')
        for label, output in self.output.items():
            if output['convergence']:
                status_dict[label] = True
                logger.info(f'Species {label} converged successfully')
                if output.get('wavefunction_stability'):
                    logger.info(f'  Wavefunction stability: {output["wavefunction_stability"]}')
                if output.get('warnings'):
                    logger.info(f'  with warnings: {output["warnings"]}')
                logger.info('\n')
            elif not label.startswith('IRC_'):
                status_dict[label] = False
                job_type_status = {key: val for key, val in self.output[label]['job_types'].items()
                                   if key in self.job_types and self.job_types[key]}
                logger.info(f'  Species {label} failed with status:\n  {job_type_status}')
                keys = ['conformers', 'isomorphism', 'info']
                for key in keys:
                    if key in output and output[key]:
                        logger.info(output[key])
                if 'warnings' in output and output['warnings']:
                    logger.info(f'  and warnings: {output["warnings"]}')
                if 'errors' in output and output['errors']:
                    logger.info(f'  and errors: {output["errors"]}')
                logger.info('\n')
        failure_lines = ts_adapter_failure_lines(self.reactions)
        if failure_lines:
            logger.error('TS search adapters raised an exception (tracebacks are logged above):\n  '
                         + '\n  '.join(failure_lines) + '\n')
        unknown = getattr(self.scheduler, 'labels_with_unknown_sp_level', None)
        if unknown:
            logger.warning(f'The level of the stored sp energy of these species is not known: {", ".join(unknown)}.')
        no_sp = getattr(self.scheduler, 'labels_with_no_sp', None)
        if no_sp:
            logger.warning(f'These species had converged with no sp, and this run asked for it: {", ".join(no_sp)}.')
        return status_dict

    def determine_ess_settings(self, diagnostics=False):
        """
        Determine where each ESS is available, locally (in running on a server) and/or on remote servers.
        if `diagnostics` is True, this method will not raise errors, and will print its findings.
        """
        if self.ess_settings and not diagnostics:
            self.ess_settings = check_ess_settings(self.ess_settings, ts_adapters=self.ts_adapters)
            return

        if diagnostics:
            t0 = time.time()
            logger.info('\n\n\n ***** Running ESS diagnostics: *****\n')

        for software in ['gaussian', 'molpro', 'onedmin', 'orca', 'qchem', 'terachem']:
            self.ess_settings[software] = list()

        # first look for ESS locally (e.g., when running ARC itself on a server)
        if 'SSH_CONNECTION' in os.environ and diagnostics:
            logger.info('Found "SSH_CONNECTION" in the os.environ dictionary, '
                        'using shutil.which() to find ESS')
        if 'local' in servers:
            g03 = shutil.which('g03')
            g09 = shutil.which('g09')
            g16 = shutil.which('g16')
            if g03 or g09 or g16:
                if diagnostics:
                    logger.info(f'Found Gaussian: g03={g03}, g09={g09}, g16={g16}')
                self.ess_settings['gaussian'] = ['local']
            qchem = shutil.which('qchem')
            if qchem:
                self.ess_settings['qchem'] = ['local']
            orca = shutil.which('orca')
            if orca:
                self.ess_settings['orca'] = ['local']
            molpro = shutil.which('molpro')
            if molpro:
                self.ess_settings['molpro'] = ['local']
            terachem = shutil.which('terachem')
            if terachem:
                self.ess_settings['terachem'] = ['local']
            if any([val for val in self.ess_settings.values()]):
                if diagnostics:
                    logger.info('Found the following ESS on the local machine:')
                    logger.info([software for software, val in self.ess_settings.items() if val])
                    logger.info('\n')
            else:
                logger.info('Did not find ESS on the local machine\n\n')
        else:
            logger.info("\nNot searching for ESS locally ('local' wasn't specified in the servers dictionary)\n")

        # look for ESS on remote servers ARC has access to
        logger.info('\n\nMapping servers...\n')
        for server in servers.keys():
            if server == 'local':
                continue
            if diagnostics:
                logger.info('\nTrying {0}'.format(server))
            with borrow_ssh_client(server) as ssh:

                g03 = ssh.find_package('g03')
                g09 = ssh.find_package('g09')
                g16 = ssh.find_package('g16')
                if g03 or g09 or g16:
                    if diagnostics:
                        logger.info(f'  Found Gaussian on {server}: g03={g03}, g09={g09}, g16={g16}')
                    self.ess_settings['gaussian'].append(server)
                elif diagnostics:
                    logger.info(f'  Did NOT find Gaussian on {server}')

                qchem = ssh.find_package('qchem')
                if qchem:
                    if diagnostics:
                        logger.info(f'  Found QChem on {server}')
                    self.ess_settings['qchem'].append(server)
                elif diagnostics:
                    logger.info(f'  Did NOT find QChem on {server}')

                orca = ssh.find_package('orca')
                if orca:
                    if diagnostics:
                        logger.info(f'  Found Orca on {server}')
                    self.ess_settings['orca'].append(server)
                elif diagnostics:
                    logger.info(f'  Did NOT find Orca on {server}')

                terachem = ssh.find_package('terachem')
                if terachem:
                    if diagnostics:
                        logger.info(f'  Found TeraChem on {server}')
                    self.ess_settings['terachem'].append(server)
                elif diagnostics:
                    logger.info(f'  Did NOT find TeraChem on {server}')

                molpro = ssh.find_package('molpro')
                if molpro:
                    if diagnostics:
                        logger.info(f'  Found Molpro on {server}')
                    self.ess_settings['molpro'].append(server)
                elif diagnostics:
                    logger.info(f'  Did NOT find Molpro on {server}')
        if diagnostics:
            logger.info('\n\n')
        if 'gaussian' in self.ess_settings.keys() and self.ess_settings["gaussian"]:
            logger.info(f'Using Gaussian on {self.ess_settings["gaussian"]}')
        if 'qchem' in self.ess_settings.keys() and self.ess_settings["qchem"]:
            logger.info(f'Using QChem on {self.ess_settings["qchem"]}')
        if 'orca' in self.ess_settings.keys() and self.ess_settings["orca"]:
            logger.info(f'Using Orca on {self.ess_settings["orca"]}')
        if 'molpro' in self.ess_settings.keys() and self.ess_settings["molpro"]:
            logger.info(f'Using Molpro on {self.ess_settings["molpro"]}')
        logger.info('\n')

        if 'gaussian' not in self.ess_settings.keys() and 'qchem' not in self.ess_settings.keys() \
                and 'orca' not in self.ess_settings.keys() and 'molpro' not in self.ess_settings.keys()\
                and 'onedmin' not in self.ess_settings.keys() and not diagnostics:
            raise SettingsError('Could not find any ESS. Check your .bashrc definitions on the server.\n'
                                'Alternatively, you could pass a software-server dictionary to arc as `ess_settings`')
        elif diagnostics:
            logger.info(f'ESS diagnostics completed (elapsed time: {time_lapse(t0)})')

    def check_project_name(self):
        """
        Check the validity of the project name.
        """
        for char in self.project:
            if char not in valid_chars:
                raise InputError(f'A project name (used to naming folders) must contain only valid characters. '
                                 f'Got "{char}" in {self.project}.')

    def check_freq_scaling_factor(self):
        """
        Check that the harmonic frequencies scaling factor is known,
        otherwise, and if ``calc_freq_factor`` is set to ``True``, spawn a calculation for it using Truhlar's method.
        """
        factor_source = 'user input'
        if self.freq_scale_factor is None:
            factor_source = 'database (ARC/data/freq_scale_factors.yml)'
            # The user did not specify a scaling factor, see if Arkane has it.
            freq_level = self.composite_method if self.composite_method is not None \
                else self.freq_level if self.freq_level is not None else None
            if freq_level is not None:
                self.freq_scale_factor = assign_frequency_scale_factor(level=freq_level)
                if self.freq_scale_factor is None:
                    logger.info(f'Could not determine the harmonic frequencies scaling factor for {freq_level}.')
                    if self.calc_freq_factor:
                        factor_source = "Truhlar's method"
                        logger.info("Calculating it using Truhlar's method.")
                        logger.warning("This procedure normally spawns QM jobs for various small species "
                                       "not directly asked for by the user.\n\n")
                        self.freq_scale_factor = determine_scaling_factors(levels=[freq_level],
                                                                           ess_settings=self.ess_settings,
                                                                           init_log=False)[0]
                    else:
                        factor_source = 'fallback default'
                        logger.info('Not calculating it, assuming a frequencies scaling factor of 1.')
                        self.freq_scale_factor = 1
            else:
                factor_source = 'not set (no composite/frequency level provided)'

        logger.info(f'Using harmonic frequencies scaling factor: {self.freq_scale_factor} '
                    f'(source: {factor_source}).')

    def clean_check_files(self, remote_project_paths: dict | None = None, keep_local: bool = False) -> None:
        """
        Delete ESS checkfiles, both locally and on the servers this project ran jobs on.
        Pass ``True`` to the ``keep_checks`` flag in ARC to avoid deleting check files.

        Args:
            remote_project_paths (dict, optional): Keys are server names, values are the respective remote
                                                   paths of the project's directory on that server.
            keep_local (bool, optional): Whether to keep the local check files, e.g., while jobs are left on an
                                         unreadable queue or held back from one for a restart.
        """
        if self.keep_checks:
            return
        if not keep_local:
            delete_check_files(self.project_directory)
        delete_check_files_on_servers(remote_project_paths or dict())

    def delete_leftovers(self):
        """
        Delete leftover files, e.g., files created by the Symmetry program.
        """
        files_to_delete = ['nul', 'timer.dat', 'run.out']
        for (root, _, files) in os.walk(self.project_directory):
            for file_ in files:
                if file_ in files_to_delete and os.path.isfile(os.path.join(root, file_)):
                    os.remove(os.path.join(root, file_))
            break

    def determine_unique_species_labels(self):
        """
        Determine unique species labels.

        Raises:
            ValueError: If a non-unique species is found.
        """
        for species in self.species:
            if species.label not in self.unique_species_labels:
                self.unique_species_labels.append(species.label)
            else:
                raise ValueError(f'Species label {species.label} is not unique')

    def add_hydrogen_for_bde(self):
        """
        Make sure ARC has a hydrogen species labeled as 'H' for the final processing of bde jobs (if not, create one).
        """
        if any([spc.bdes is not None for spc in self.species]):
            for species in self.species:
                if species.label == 'H':
                    if species.number_of_atoms == 1 and species.get_xyz(generate=True)['symbols'][0] == 'H':
                        break
                    else:
                        raise SpeciesError(f'A species with label "H" was defined, but does not seem to be '
                                           f'the hydrogen atom species. Cannot calculate bond dissociation energies.\n'
                                           f'Got the following species: {[spc.label for spc in self.species]}')
            else:
                # no H species defined, make one
                h = ARCSpecies(label='H', smiles='[H]', compute_thermo=False, e0_only=True)
                self.species.append(h)

    def get_requested_levels_for_output(self) -> dict[str, Level | None]:
        """
        Get the run-level requested levels of the job types that output.yml states in its header.

        A level is returned only if a job of that type could have run in this run and no adaptive level
        replaces it, otherwise ``None``. ``scan_level`` needs rotor scans to be requested (``job_types['rotors']``)
        and no adaptive ``scan`` entry; ``irc_level`` needs IRC to be requested, the run to have a TS, and no
        adaptive ``irc`` entry; ``conformer_opt_level`` needs a non-TS, non-monoatomic species without an Arkane
        yml file, either ``job_types['conf_opt']`` or a conformer that was actually optimized, and no adaptive
        ``conf_opt`` entry; ``conformer_sp_level`` needs the same species, ``job_types['conf_sp']``, a level that
        differs from ``conformer_opt_level``, and no adaptive ``conf_sp`` entry; ``ts_guess_level`` needs a TS
        species and no adaptive ``conf_opt`` entry, the job type of the TS guess optimizations.

        Returns:
            dict: ``scan_level``, ``irc_level``, ``conformer_opt_level``, ``conformer_sp_level`` and
                  ``ts_guess_level`` mapped to a ``Level`` or ``None``.
        """
        species = list(self.scheduler.species_dict.values()) if self.scheduler is not None else list(self.species)
        adaptive_job_types = {job_type for levels_by_job_type in (self.adaptive_levels or dict()).values()
                              for job_types in levels_by_job_type for job_type in job_types}
        has_ts = any(spc.is_ts for spc in species)
        conformer_species = [spc for spc in species
                             if not spc.is_ts and spc.yml_path is None and spc.is_monoatomic() is not True]
        conformers_optimized = any(level for spc in conformer_species
                                   for level in (getattr(spc, 'conformer_levels', None) or list()))
        conf_opt_ran = bool(conformer_species) and (bool(self.job_types.get('conf_opt')) or conformers_optimized)
        conformer_opt_level = self.conformer_opt_level if conf_opt_ran and 'conf_opt' not in adaptive_job_types \
            else None
        conformer_sp_level = self.conformer_sp_level \
            if conf_opt_ran and self.job_types.get('conf_sp') and 'conf_sp' not in adaptive_job_types \
            and self.conformer_sp_level is not None and self.conformer_sp_level != self.conformer_opt_level else None
        return {'scan_level': self.scan_level
                if self.job_types.get('rotors') and 'scan' not in adaptive_job_types else None,
                'irc_level': self.irc_level
                if self.job_types.get('irc') and has_ts and 'irc' not in adaptive_job_types else None,
                'conformer_opt_level': conformer_opt_level,
                'conformer_sp_level': conformer_sp_level,
                'ts_guess_level': self.ts_guess_level if has_ts and 'conf_opt' not in adaptive_job_types else None,
                }

    def set_levels_of_theory(self):
        """
        Set all levels of theory by job type to be :ref:`Level <level>` types.
        """
        self.process_level_of_theory()

        logger.info('\n\nUsing the following levels of theory:\n')

        if self.conformer_opt_level is None:
            self.conformer_opt_level = default_levels_of_theory['conformer']
            default_flag = ' (default)'
        else:
            default_flag = ''
        self.conformer_opt_level = self.get_level(self.conformer_opt_level)
        logger.info(f'Conformers opt:{default_flag} {self.conformer_opt_level}')

        if self.conformer_sp_level is not None:
            self.conformer_sp_level = self.get_level(self.conformer_sp_level)
            logger.info(f'Conformers sp: {self.conformer_sp_level}')

        if self.reactions or any([spc.is_ts for spc in self.species]):
            if not self.ts_guess_level:
                self.ts_guess_level = default_levels_of_theory['ts_guesses']
                default_flag = ' (default)'
            else:
                default_flag = ''
            self.ts_guess_level = self.get_level(self.ts_guess_level)
            logger.info(f'TS guesses:{default_flag} {self.ts_guess_level}')

        if self.composite_method is not None:
            self.composite_method = self.get_level(self.composite_method)
            if self.composite_method.method_type != "composite":
                raise InputError(f'The composite method {self.composite_method} was not recognized by ARC.')
            logger.info(f'Composite method: {self.composite_method}')
            self.opt_level, self.sp_level = None, None

            if self.job_types['freq'] or self.job_types['irc']:
                if not self.freq_level:
                    # Prescribed by the composite protocol, not a global default: the scale factor
                    # stored for a composite is that protocol's own ZPE factor (see level.py). Asked for
                    # only where this level is actually used, since a composite ARC has no level for must
                    # not abort a run that never reaches a job it could mispair. Beyond freq jobs that is
                    # the IRC path: opt_level is None for a composite run, so spawn_post_irc_jobs() opts
                    # its endpoint species at freq_level.
                    self.freq_level = get_freq_level_for_composite_method(self.composite_method)
                    default_flag = ' (composite default)'
                else:
                    default_flag = ''
                logger.info(f'Frequencies:{default_flag} {self.freq_level}')
            else:
                logger.warning('Not performing frequency calculation, since it was not requested by the user.')
            if self.freq_level:
                self.freq_level = self.get_level(self.freq_level)

            if self.job_types['rotors']:
                if not self.scan_level:
                    self.scan_level = default_levels_of_theory['scan_for_composite']
                    default_flag = ' (composite default)'
                else:
                    default_flag = ''
                self.scan_level = self.get_level(self.scan_level)
                logger.info(f'Rotor scans:{default_flag} {self.scan_level}')
            else:
                logger.warning("Not performing rotor scans, since it was not requested by the user. This might "
                               "compromise finding the best conformer, as dihedral angles won't be corrected. "
                               "Also, the calculated thermodynamic properties and rate coefficients "
                               "will be less accurate.")

            if self.job_types['irc']:
                if not self.irc_level:
                    self.irc_level = default_levels_of_theory['irc_for_composite']
                    default_flag = ' (composite default)'
                else:
                    default_flag = ''
                self.irc_level = self.get_irc_level(self.irc_level)
                self.opt_level = self.opt_level or self.irc_level
                logger.info(f'IRC:{default_flag} {self.irc_level}')

            if self.job_types['orbitals']:
                if not self.orbitals_level:
                    self.orbitals_level = default_levels_of_theory['orbitals_for_composite']
                    default_flag = ' (composite default)'
                else:
                    default_flag = ''
                self.orbitals_level = self.get_level(self.orbitals_level)
                logger.info(f'Orbitals:{default_flag} {self.orbitals_level}')

        else:
            # NOT a composite method
            if self.job_types['opt']:
                if not self.opt_level:
                    self.opt_level = default_levels_of_theory['opt']
                    default_flag = ' (default)'
                else:
                    default_flag = ''
                logger.info(f'Geometry optimization:{default_flag} {self.opt_level}')
            else:
                logger.warning("Not performing geometry optimization, since it was not requested by the user.")
            if self.opt_level:
                self.opt_level = self.get_level(self.opt_level)

            if self.job_types['freq']:
                if not self.freq_level:
                    if self.opt_level:
                        self.freq_level = self.opt_level
                        info = ' (user-defined opt)'
                    else:
                        self.freq_level = default_levels_of_theory['freq']
                        info = ' (default)'
                else:
                    info = ''
                logger.info(f'Frequencies:{info} {self.freq_level}')
            else:
                logger.warning("Not performing frequency calculation, since it was not requested by the user.")
            if self.freq_level:
                self.freq_level = self.get_level(self.freq_level)

            if self.job_types['sp']:
                if not self.sp_level:
                    self.sp_level = default_levels_of_theory['sp']
                    default_flag = ' (default)'
                else:
                    default_flag = ''
                logger.info(f'Energy:{default_flag} {self.sp_level}')
            else:
                logger.warning("Not performing single point energy calculation, since it was not requested by the user.")
            if self.sp_level:
                self.sp_level = self.get_level(self.sp_level)

            if self.job_types['rotors']:
                if not self.scan_level:
                    if self.opt_level:
                        self.scan_level = self.opt_level
                        info = ' (user-defined opt)'
                    else:
                        self.scan_level = default_levels_of_theory['scan']
                        info = ' (default)'
                else:
                    info = ''
                logger.info(f'Rotor scans:{info} {self.scan_level}')
            else:
                logger.warning("Not performing rotor scans, since it was not requested by the user. This might "
                               "compromise finding the best conformer, as dihedral angles won't be corrected. "
                               "Also, the calculated thermodynamic properties and rate coefficients "
                               "will be less accurate.")
            if self.scan_level:
                self.scan_level = self.get_level(self.scan_level)

            if self.job_types['irc']:
                if not self.irc_level:
                    self.irc_level = default_levels_of_theory['irc']
                    default_flag = ' (default)'
                else:
                    default_flag = ''
                logger.info(f'IRC:{default_flag} {self.irc_level}')
            else:
                logger.warning("Not running IRC computations, since it was not requested by the user.")
            if self.irc_level:
                self.irc_level = self.get_irc_level(self.irc_level)

            if self.job_types['orbitals']:
                if not self.orbitals_level:
                    self.orbitals_level = default_levels_of_theory['orbitals']
                    default_flag = ' (default)'
                else:
                    default_flag = ''
                logger.info(f'Orbitals:{default_flag} {self.orbitals_level}')
            else:
                logger.debug("Not running molecular orbitals visualization, since it was not requested by the user.")
            if self.orbitals_level:
                self.orbitals_level = self.get_level(self.orbitals_level)

        if not self.job_types['fine'] and (self.opt_level is not None and self.opt_level.method_type == 'dft'
                                           or self.composite_method is not None):
            logger.info('\n')
            logger.warning('Not using a fine DFT grid for geometry optimization jobs')
            logger.info('\n')

    def _run_lacks(self, software: str | None) -> bool:
        """
        Determine whether a program neither runs in-core nor has a server in ``ess_settings``.

        Args:
            software (str | None): The program. The run lacks nothing if it is ``None``.

        Returns:
            bool: Whether the run lacks the program.
        """
        return software is not None and software not in default_incore_adapters and not self.ess_settings.get(software)

    def get_level(self, level_of_theory: str | dict | Level) -> Level:
        """
        Get the ``Level`` of a level of theory, with its software chosen from the programs of the run if it states none.

        Args:
            level_of_theory (str | dict | Level): The level of theory.

        Returns:
            Level: The level of theory.
        """
        level = Level(repr=level_of_theory, available_ess=self.available_ess)
        try:
            Level(repr=level_of_theory)
        except ValueError:
            self._needs_ess_settings_to_start = True
        return level

    def get_irc_level(self, irc_level: str | dict | Level) -> Level:
        """
        Get the ``Level`` of an IRC level of theory. If it states no software, the software is chosen from the
        programs of the run that can run an IRC at its method. If there is none, it is chosen as if the programs of
        the run were not known.

        Args:
            irc_level (str | dict | Level): The IRC level of theory.

        Returns:
            Level: The level of theory.
        """
        if self.available_ess is None:
            return Level(repr=irc_level)
        irc_ess = [ess for ess in self.available_ess if ess in ('gaussian', *IRC_ESS_BESIDES_GAUSSIAN)]
        level = Level(repr=irc_level, available_ess=irc_ess)
        if level.software == 'orca' and (not orca_can_follow_irc(level, restricted=not self._has_open_shell_ts())
                                         or get_reserved_irc_settings(level.args)):
            level = Level(repr=irc_level, available_ess=[ess for ess in irc_ess if ess != 'orca'])
        try:
            level_without_ess_settings = Level(repr=irc_level)
        except ValueError:
            self._needs_ess_settings_to_start = True
        else:
            try:
                level_without_ess_settings.deduce_software(job_type='irc')
                lacks_program = self._run_lacks(level_without_ess_settings.software)
            except ValueError:
                lacks_program = True
            if lacks_program:
                self._irc_levels_of_ess_settings.append(level)
        return level

    def _get_used_irc_levels(self) -> list[Level]:
        """
        Get the levels of theory that the IRC jobs of this run may use: ``irc_level``, unless ``adaptive_levels`` sets
        an IRC level for every atom range, and each IRC level of ``adaptive_levels``.

        Returns:
            list[Level]: The levels of theory. Empty for a run with no IRC requested, or with no reaction or TS species.
        """
        if not self.job_types['irc'] or not (self.reactions or any(spc.is_ts for spc in self.species)):
            return list()
        levels, use_irc_level = list(), self.adaptive_levels is None
        for range_levels in (self.adaptive_levels or dict()).values():
            range_irc_levels = [level for job_types, level in range_levels.items() if 'irc' in job_types]
            levels.extend(range_irc_levels[:1])
            use_irc_level = use_irc_level or not range_irc_levels
        if use_irc_level and self.irc_level is not None:
            levels.append(self.irc_level)
        return levels

    def _check_levels_that_need_ess_settings(self):
        """
        Check that the run has the program of each level of a requested job type, if a level of the run can only be
        given a program because ``ess_settings`` is known: a level for which ARC otherwise knows no supported program,
        or an IRC level which otherwise gets a program that the run lacks. Other runs only get a warning,
        see ``_warn_levels_without_an_available_ess()``.

        Raises:
            InputError: If the run lacks the program of a level.
        """
        used_irc_levels = self._get_used_irc_levels()
        if not self._needs_ess_settings_to_start \
                and not any(level in used_irc_levels for level in self._irc_levels_of_ess_settings):
            return
        for name, level, _, _ in self._iterate_requested_levels():
            if self._run_lacks(level.software) and level.software != 'pyscf':
                raise InputError(f'The {name} {level.simple()} needs {level.software}, which is not in the ess_settings '
                                 f'of this run ({", ".join(self.ess_settings)}). Add it, or give a level of an '
                                 f'available ESS.')

    def check_irc_level(self):
        """
        Check that the IRC jobs of a run with a reaction or a TS species can be run at every level of theory
        they may use: ``irc_level``, unless ``adaptive_levels`` sets an IRC level for every atom range,
        and each IRC level of ``adaptive_levels``. A level that resolves to an adapter which runs in-core
        (see ``default_incore_adapters``) needs no server and no entry in ``ess_settings``.

        Raises:
            InputError: If a level resolves to an ESS that does not run in-core and is not in ``ess_settings``,
                        or to ORCA with a method whose gradient ORCA lacks (see ``orca_can_follow_irc()``),
                        or with ``%irc`` settings that only ARC may set.
        """
        example = 'irc_level: {method: wb97x-d3, basis: def2-tzvp, software: orca}'
        for irc_level in self._get_used_irc_levels():
            level = Level(repr=irc_level)
            level.deduce_software(job_type='irc')
            if self._run_lacks(level.software):
                raise InputError(f'IRC jobs at the level of theory {irc_level} need {level.software}, which is not '
                                 f'in ess_settings. Set irc_level (or the irc level in adaptive_levels) to a level '
                                 f'of an available ESS, for example\n'
                                 f'{example}\n'
                                 f'or turn IRC off with job_types: {{irc: False}}.')
            if level.software != 'orca':
                continue
            if not orca_can_follow_irc(level, restricted=not self._has_open_shell_ts()):
                raise InputError(f'ORCA cannot follow an IRC path at the level of theory {irc_level}. Set irc_level '
                                 f'(or the irc level in adaptive_levels) to HF, DFT, MP2 or restricted DLPNO-MP2, '
                                 f'for example\n'
                                 f'{example}\n'
                                 f'or turn IRC off with job_types: {{irc: False}}.')
            reserved = get_reserved_irc_settings(level.args)
            if reserved:
                raise InputError(f'ARC sets {" and ".join(reserved)} of the ORCA %irc block itself, remove '
                                 f'{"them" if len(reserved) > 1 else "it"} from the args of the IRC level {irc_level}.')

    def _has_open_shell_ts(self) -> bool:
        """
        Determine whether the input holds a TS species or a reaction whose TS is known to be open shell:
        a multiplicity above 1, or a TS species with more than one radical.
        The species of a reaction that are not attached to it yet are taken by label from the species of ARC.

        Returns:
            bool: Whether an open shell TS was found.
        """
        if any(spc.is_ts and ((spc.multiplicity or 1) > 1 or (spc.number_of_radicals or 0) > 1)
               for spc in self.species):
            return True
        for rxn in self.reactions:
            if not rxn.r_species or not rxn.p_species:
                rxn = copy.copy(rxn)
                rxn.r_species = [spc for spc in self.species if spc.label in rxn.reactants]
                rxn.p_species = [spc for spc in self.species if spc.label in rxn.products]
            if (rxn.multiplicity or 1) > 1:
                return True
        return False

    def process_level_of_theory(self):
        """
        Process the ``level_of_theory`` argument, and populate respective job level of theory arguments as needed.
        """
        if self.level_of_theory:
            if self.opt_level is not None:
                raise InputError(f'Got both level_of_theory and opt_level arguments. Choose the correct one:\n'
                                 f'level_of_theory: {self.level_of_theory}\n'
                                 f'opt_level: {self.opt_level}')
            if self.sp_level is not None:
                raise InputError(f'Got both level_of_theory and sp_level arguments. Choose the correct one:\n'
                                 f'level_of_theory: {self.level_of_theory}\n'
                                 f'sp_level: {self.sp_level}')
            if self.composite_method is not None:
                raise InputError(f'Got both level_of_theory and composite_method arguments. Choose the correct one:\n'
                                 f'level_of_theory: {self.level_of_theory}\n'
                                 f'composite_method: {self.composite_method}')
            if not isinstance(self.level_of_theory, str):
                raise InputError(f'level_of_theory must be a string.\n'
                                 f'Got {self.level_of_theory} which is a {type(self.level_of_theory)}.')
            if self.level_of_theory.count('//') > 1:
                raise InputError(f'level_of_theory seems wrong. It should either be a composite method (like CBS-QB3) '
                                 f'or be of the form sp//opt, e.g., CCSD(T)-F12/pvtz//wB97x-D3/6-311++g**.\n'
                                 f'Got: {self.level_of_theory}')
            irc_level = self.level_of_theory.split('//')[-1]
            if '//' in self.level_of_theory:
                sp, opt = self.level_of_theory.split('//')
            else:
                self.level_of_theory = self.get_level(self.level_of_theory)
                sp = opt = self.level_of_theory
            sp = self.get_level(sp)
            opt = self.get_level(opt)
            if sp.method_type == 'composite':
                self.composite_method = sp
            else:
                self.sp_level = sp
                self.opt_level = opt
                if self.irc_level is None and self.job_types['irc']:
                    self.irc_level = self.get_irc_level(irc_level)
                if self.scan_level is None and self.job_types['rotors']:
                    self.scan_level = opt

        self.level_of_theory = ''  # Reset the level_of_theory argument to avoid conflicts upon restarting ARC.

    def _iterate_requested_levels(self) -> Iterator[tuple[str, Level, str, bool]]:
        """
        Iterate over the levels that the jobs of this run may use, each with the software that runs its job type.

        Each requested role is given with its job type and, if its jobs may be of a TS, as a TS job. Conformer jobs
        at ``conformer_opt_level`` are never of a TS. With adaptive levels, the level that each atom range gives the
        job type is given, or the configured level if the range gives none.
        The ``solvation_scheme_level`` is given with the solvation model of the ``sp_level``, as it is run.
        A level whose job type no supported ESS can run is left out.

        Yields:
            tuple[str, Level, str, bool]: The name of the level, a copy of it, its job type, and whether it may be
                                          used for a TS.
        """
        composite = self.composite_method is not None
        has_ts = bool(self.reactions) or any(spc.is_ts for spc in self.species)
        sp_requested = self.job_types['sp'] and not composite
        scheme_level = self.sp_level.solvation_scheme_level if self.sp_level is not None else None
        if scheme_level is not None:
            scheme_level = scheme_level.copy()
            scheme_level.solvation_method, scheme_level.solvent = self.sp_level.solvation_method, self.sp_level.solvent
        for role, level, job_type, is_ts, requested in [
                ('conformer_opt_level', self.conformer_opt_level, 'conf_opt', False, self.job_types['conf_opt']),
                ('conformer_sp_level', self.conformer_sp_level, 'conf_sp', has_ts, self.job_types['conf_sp']),
                ('ts_guess_level', self.ts_guess_level, 'conf_opt', has_ts, has_ts),
                ('composite_method', self.composite_method, 'composite', has_ts, composite),
                ('opt_level', self.opt_level, 'opt', has_ts, self.job_types['opt'] and not composite),
                ('freq_level', self.freq_level, 'freq', has_ts, self.job_types['freq']),
                ('sp_level', self.sp_level, 'sp', has_ts, sp_requested),
                ('solvation_scheme_level', scheme_level, 'sp', has_ts, sp_requested),
                ('scan_level', self.scan_level, 'scan', has_ts, self.job_types['rotors']),
                ('irc_level', self.irc_level, 'irc', has_ts, self.job_types['irc'] and has_ts),
                ('orbitals_level', self.orbitals_level, 'orbitals', has_ts, self.job_types['orbitals'])]:
            if not requested or level is None:
                continue
            for atom_range, adaptive_levels in (self.adaptive_levels or {None: dict()}).items():
                name, used_level = role, level
                for job_types, adaptive_level in adaptive_levels.items():
                    if job_type in job_types:
                        name, used_level = f'{job_type} level of the adaptive_levels for {atom_range}', adaptive_level
                        break
                used_level = used_level.copy()
                try:
                    used_level.deduce_software(job_type=job_type, available_ess=self.available_ess)
                except ValueError:
                    continue
                yield name, used_level, job_type, is_ts

    def _warn_levels_without_an_available_ess(self):
        """
        Warn about each level of a requested job type whose jobs run in a program that the run does not have,
        or for which ARC knows no program. PySCF jobs run in-core if ``ess_settings`` lacks PySCF, and are not
        warned about.
        """
        if self.available_ess is None:
            return
        messages = list()
        for name, level, job_type, _ in self._iterate_requested_levels():
            if level.software in self.available_ess or level.software == 'pyscf':
                continue
            if level.software is None:
                message = f'ARC does not know which program can run the {name} {level.simple()}, and will try one in ' \
                          f'the ess_settings of this run. State the software of this level.'
            else:
                message = f'The {name} {level.simple()} is set to run in {level.software}, which is not in the ' \
                          f'ess_settings of this run ({", ".join(self.ess_settings)}). Its jobs cannot run. '
                message += f'ARC runs {job_type} jobs only in {level.software}.' \
                    if job_type in ('composite', 'orbitals') \
                    else 'Give a level that one of these programs can run, and state its software.'
            if message not in messages:
                messages.append(message)
                logger.warning(message)

    def _warn_year_on_non_arkane_levels(self):
        """
        Warn if ``year`` was specified on any Level other than ``arkane_level_of_theory``.
        The ``year`` attribute only affects Arkane database matching and is ignored elsewhere.
        """
        for attr_name in ('sp_level', 'opt_level', 'freq_level', 'scan_level', 'irc_level',
                          'conformer_opt_level', 'conformer_sp_level', 'orbitals_level'):
            level = getattr(self, attr_name, None)
            if isinstance(level, Level):
                level.warn_if_year_set(attr_name)

    def get_arkane_level(self, arkane_level: str | dict | Level) -> Level:
        """
        Get the ``Level`` of a given Arkane level of theory. No job runs at this level. If it states no software, it
        gets a program of the run for which Arkane has the energy corrections. If there is none, its software is
        chosen as if the programs of the run were not known, and a warning names the program whose corrections are used.

        Args:
            arkane_level (str | dict | Level): The Arkane level of theory.

        Returns:
            Level: The level of theory.
        """
        programs = self.available_ess or list()
        for available_ess in [programs] + [[ess] for ess in programs]:
            level = Level(repr=arkane_level, check_levels_ess=False, available_ess=available_ess)
            if level.software in programs and self._has_arkane_corrections(level):
                return level
        level = Level(repr=arkane_level, check_levels_ess=False)
        is_stated = bool(arkane_level.get('software') if isinstance(arkane_level, dict)
                         else getattr(arkane_level, 'software', None))
        if programs and not is_stated and level.software not in programs and self._has_arkane_corrections(level):
            aec_key = _match_arkane_correction_keys(level, None)[0]
            program = level.software or _parse_lot_params(aec_key)['software']
            logger.warning(f'The ess_settings of this run have no program for which Arkane has energy corrections at '
                           f'the arkane_level_of_theory {level.simple()}. Using the corrections '
                           f'{f"for {program}" if program else "that Arkane has for this level"}.')
        return level

    def _has_arkane_corrections(self, level: Level) -> bool:
        """
        Determine whether Arkane has the energy corrections that the run uses for a level of theory.

        Args:
            level (Level): The level of theory.

        Returns:
            bool: Whether Arkane has atom energy corrections and, unless ``bac_type`` is ``None``, bond additivity
                  corrections.
        """
        bac_type = self.bac_type.lower() if self.bac_type is not None else None
        aec_key, bac_key = _match_arkane_correction_keys(level, bac_type)
        return aec_key is not None and (bac_type is None or bac_key is not None)

    def check_arkane_level_of_theory(self):
        """
        Check that the level of theory has AEC in Arkane.
        """
        explicitly_set = self.arkane_level_of_theory is not None
        if self.arkane_level_of_theory is None:
            self.arkane_level_of_theory = self.composite_method if self.composite_method is not None \
                else self.sp_level if self.sp_level is not None else None
        if self.arkane_level_of_theory is None:
            logger.warning('Could not determine a level of theory to be used for Arkane!')
        else:
            if explicitly_set:
                source = ''
            elif self.composite_method is not None:
                source = ' (from composite method)'
            else:
                source = ' (from sp level)'
            logger.info(f'Arkane level of theory:{source} {self.arkane_level_of_theory}')
            if self.bac_type is not None:
                check_arkane_bacs(sp_level=self.arkane_level_of_theory, bac_type=self.bac_type,
                                  raise_error=self.compute_thermo)
            else:
                check_arkane_aec(sp_level=self.arkane_level_of_theory,
                                 raise_error=self.compute_thermo)

    def backup_restart(self):
        """
        Make a backup copy of the restart file if it exists (but don't save an updated one just yet)
        """
        if os.path.isfile(os.path.join(self.project_directory, 'restart.yml')):
            if not os.path.isdir(os.path.join(self.project_directory, 'log_and_restart_archive')):
                os.mkdir(os.path.join(self.project_directory, 'log_and_restart_archive'))
            local_time = datetime.datetime.now().strftime("%H%M%S_%b%d_%Y")
            restart_backup_name = 'restart.old.' + local_time + '.yml'
            shutil.copy(os.path.join(self.project_directory, 'restart.yml'),
                        os.path.join(self.project_directory, 'log_and_restart_archive', restart_backup_name))

    def standardize_output_paths(self):
        """
        Standardize the paths in the output dictionary.
        """
        if self.output is not None and self.output:
            replaced = list()
            for label, spc_output in self.output.items():
                if 'paths' in spc_output:
                    for key, val in spc_output['paths'].items():
                        if key in ['geo', 'freq', 'sp', 'composite']:
                            if val and not os.path.isfile(val):
                                # try correcting relative paths
                                if os.path.isfile(os.path.join(ARC_PATH, val)):
                                    self.output[label]['paths'][key] = os.path.join(ARC_PATH, val)
                                elif os.path.isfile(os.path.join(ARC_PATH, 'Projects', val)):
                                    self.output[label]['paths'][key] = os.path.join(ARC_PATH, 'Projects', val)
                                else:
                                    self.output[label]['paths'][key] = replace_left_path(
                                        path=val, project_directory=self.project_directory, replaced=replaced)
            warn_of_replaced_paths(replaced=replaced, project_directory=self.project_directory)
            logger.debug(f'output dictionary successfully parsed:\n{self.output}')
        elif self.output is None:
            self.output = dict()


def check_rotor_scan_resolution(rotor_scan_resolution: float | None) -> float | None:
    """
    Validate the user-facing ``rotor_scan_resolution`` input key (a 1D rotor scan degree increment).

    A resolution coarser than 20 degrees is refused rather than warned: it yields fewer than 18
    points per rotor, below which RMG-Py's Fourier fitter never runs and ``get_potential()`` reads
    an uninitialised C double, so a coarse value is not a preference but a silent wrong answer.

    Args:
        rotor_scan_resolution (float | None): The requested rotor scan resolution in degrees,
                                              or ``None`` to fall back to the settings default.

    Returns: float | None
        The validated resolution, or ``None`` if none was provided.
    """
    if rotor_scan_resolution is None:
        return None
    if isinstance(rotor_scan_resolution, bool) or not isinstance(rotor_scan_resolution, (int, float)):
        raise InputError(f'The rotor_scan_resolution must be a number (e.g., 4.0), '
                         f'got {rotor_scan_resolution} which is a {type(rotor_scan_resolution)}.')
    if rotor_scan_resolution <= 0 or rotor_scan_resolution > 20:
        raise InputError(f'The rotor_scan_resolution must be a positive value no coarser than 20 degrees '
                         f'(coarser resolutions give fewer than 18 points per rotor, below which the '
                         f'Fourier fit is invalid and returns a silent wrong answer). Got: {rotor_scan_resolution}')
    if divmod(360, rotor_scan_resolution)[1]:
        raise InputError(f'The rotor_scan_resolution must divide 360 evenly so a full rotor is an integer '
                         f'number of steps. Got: {rotor_scan_resolution}, which leaves a remainder of '
                         f'{divmod(360, rotor_scan_resolution)[1]}.')
    return rotor_scan_resolution


def ts_adapter_failure_lines(reactions: list) -> list[str]:
    """
    List every TS search adapter exception the Scheduler caught, one line per failure, for the run summary.

    Args:
        reactions (list): The ARCReaction objects of the run.

    Returns:
        list[str]: Lines naming the reaction, the adapter, the exception type and its message.
    """
    lines = list()
    for rxn in reactions:
        for failure in getattr(getattr(rxn, 'ts_species', None), 'ts_adapter_failures', None) or []:
            lines.append(f"{rxn.label}: TS adapter {failure['adapter']!r} raised "
                         f"{failure['exception_type']}: {failure['message']}")
    return lines


def _level_label(level: Level) -> str:
    """
    Name a level in a warning by its method and basis (``Level.simple()``) plus the dispersion and solvation
    fields, which ``simple()`` omits, so two levels that differ only in those fields read differently.

    Args:
        level (Level): The level of theory.

    Returns:
        str: The label, e.g., ``'b3lyp/def2tzvp, dispersion: gd3bj'``.
    """
    label = level.simple()
    if level.dispersion is not None:
        label += f', dispersion: {level.dispersion}'
    if level.solvation_method is not None:
        label += f', solvation_method: {level.solvation_method}'
        if level.solvent is not None:
            label += f', solvent: {level.solvent}'
    return label


def warn_if_arkane_level_differs(arkane_level: Level | None,
                                 energy_level: Level | None,
                                 adaptive_levels: dict | None = None,
                                 ) -> bool:
    """
    Warn when Arkane will subtract the atom energies of a level other than the one the species' energies were
    computed at. Arkane still applies the correction, but the resulting H298 and NASA polynomials then mix two
    levels and are not formation enthalpies. A dummy ``arkane_level_of_theory`` (for a project whose level Arkane
    does not know, e.g., when only differences such as bond dissociation energies are of interest) triggers the
    warning and does not stop the run.

    Levels are compared on their method (with the dispersion correction folded in) and basis, normalized as in
    Arkane database matching, so spelling variants (``def2-TZVP`` vs. ``def2tzvp``) and refit years are not
    differences.

    Arkane has energy corrections for gas-phase levels only, so ARC matches no corrections for a solvated Arkane
    level (and the startup check treats it as a level without corrections). A gas-phase Arkane level set for
    solvated energy levels does match, and Arkane then subtracts gas-phase atom energies from solvated energies:
    this function also warns about that, since the two levels compare equal on method and basis.

    Args:
        arkane_level (Level | None): The level ARC hands Arkane (``arkane_level_of_theory``).
        energy_level (Level | None): The level the species' energies were computed at (the composite method or
                                     the sp level).
        adaptive_levels (dict, optional): The processed adaptive levels. Every sp or composite level in them is
                                          the energy level of the species in its heavy-atom range, and is checked
                                          as well.

    Returns:
        bool: Whether a warning was issued.
    """
    if arkane_level is None:
        return False
    energy_levels = [energy_level] if energy_level is not None else list()
    for levels_by_job_type in (adaptive_levels or dict()).values():
        for job_types, level in levels_by_job_type.items():
            if 'sp' in job_types or 'composite' in job_types:
                energy_levels.append(level)
    arkane_key = normalized_method_and_basis(arkane_level)
    differing, solvated = list(), list()
    for level in energy_levels:
        if normalized_method_and_basis(level) != arkane_key and _level_label(level) not in differing:
            differing.append(_level_label(level))
        if level.solvation_method is not None and _level_label(level) not in solvated:
            solvated.append(_level_label(level))
    warned = False
    if differing:
        logger.warning(f'The Arkane level of theory ({_level_label(arkane_level)}) differs from the level some '
                       f'species energies are computed at ({"; ".join(differing)}). Arkane will subtract '
                       f'{_level_label(arkane_level)} atom energies from energies at another level, so the computed '
                       f'H298 and NASA polynomials of those species are not formation enthalpies.')
        warned = True
    if solvated and arkane_level.solvation_method is None:
        logger.warning(f'Species energies are computed with a solvation method ({"; ".join(solvated)}), but the '
                       f'Arkane level of theory ({_level_label(arkane_level)}) is a gas-phase level: Arkane will '
                       f'subtract its gas-phase atom energies from solvated energies (Arkane has no energy '
                       f'corrections for solvated levels), so the computed H298 and NASA polynomials of those species '
                       f'are not formation enthalpies.')
        warned = True
    return warned


def process_adaptive_levels(adaptive_levels: list | None,
                            get_level: Callable[[str | dict | Level], Level] | None = None,
                            get_irc_level: Callable[[str | dict | Level], Level] | None = None,
                            ) -> dict | None:
    """
    Process the ``adaptive_levels`` argument.

    The user-facing form is a YAML-friendly list of entries, each a dictionary with an
    ``atom_range`` 2-list (the heavy-atom count range, the upper bound may be the string
    ``'inf'`` or ``float('inf')``) and a ``levels`` mapping of job types to levels of theory.
    Job types that share a level may be given as a single whitespace- or comma-separated key
    (e.g. ``'opt freq'``). A level value may be a string or a ``Level`` dictionary. For example::

        adaptive_levels = [{'atom_range': [1, 6],
                            'levels': {'opt freq': 'wb97xd/def2tzvp',
                                       'sp': 'ccsd(t)-f12/cc-pvtz-f12'}},
                           {'atom_range': [7, 'inf'],
                            'levels': {'opt freq': 'b3lyp/6-31g(d,p)',
                                       'sp': 'dlpno-ccsd(t)/def2-tzvp'}}]

    Args:
        adaptive_levels (list): The adaptive levels specification (a list of entries).
        get_level (Callable, optional): Gets the ``Level`` of a level of theory. By default, ``Level`` is used.
        get_irc_level (Callable, optional): Gets the ``Level`` of an IRC level. If it differs from the level of the
                                            other job types of the same key, ``'irc'`` gets its own key. As for other
                                            keys, a job type gets the level of the first key that has it.

    Returns: dict | None
        The processed adaptive levels keyed by ``(min_heavy_atoms, max_heavy_atoms)`` tuples,
        each mapping job-type tuples to ``Level`` objects, or ``None`` if the input is ``None``.
    """
    if adaptive_levels is None:
        return None
    if not isinstance(adaptive_levels, list):
        raise InputError(f'The adaptive levels argument must be a list of entries, '
                         f'got {adaptive_levels} which is a {type(adaptive_levels)}')
    processed = dict()
    for entry in adaptive_levels:
        if not isinstance(entry, dict) or 'atom_range' not in entry or 'levels' not in entry:
            raise InputError(f'Each adaptive levels entry must be a dictionary with "atom_range" and "levels" '
                             f'keys, got {entry} which is a {type(entry)} in:\n{adaptive_levels}')
        atom_range = entry['atom_range']
        if not isinstance(atom_range, (list, tuple)) or len(atom_range) != 2 \
                or not isinstance(atom_range[0], int) \
                or not (isinstance(atom_range[1], int) or atom_range[1] in ('inf', float('inf'))):
            raise InputError(f'The "atom_range" of each adaptive levels entry must be a 2-length list of an integer '
                             f'lower bound and an integer or "inf" upper bound, got {atom_range} '
                             f'in:\n{adaptive_levels}')
        atom_range = (atom_range[0], 'inf' if atom_range[1] in ('inf', float('inf')) else atom_range[1])
        levels = entry['levels']
        if not isinstance(levels, dict):
            raise InputError(f'The "levels" of each adaptive levels entry must be a dictionary, '
                             f'got {levels} which is a {type(levels)} in:\n{adaptive_levels}')
        processed[atom_range] = dict()
        levels = {tuple(job_types.replace(',', ' ').split()): level for job_types, level in levels.items()}
        for job_type_tuple, level in levels.items():
            processed_level = get_level(level) if get_level is not None else Level(repr=level)
            irc_level = get_irc_level(level) if get_irc_level is not None and 'irc' in job_type_tuple \
                else processed_level
            if irc_level != processed_level:
                processed[atom_range].setdefault(('irc',), irc_level)
                job_type_tuple = tuple(job_type for job_type in job_type_tuple if job_type != 'irc')
            if job_type_tuple:
                processed[atom_range].setdefault(job_type_tuple, processed_level)
    atom_ranges = sorted(processed.keys(), key=lambda x: x[0])
    for i, atom_range in enumerate(atom_ranges):
        if i and atom_ranges[i-1][1] + 1 != atom_ranges[i][0]:
            raise InputError(f'Atom ranges of adaptive levels must be consecutive. Got:\n{atom_ranges}')
    if atom_ranges[0][0] != 1:
        raise InputError(f'The first atom range must start at 1, got {atom_ranges[0][0]} in {atom_ranges}')
    if atom_ranges[-1][1] != 'inf':
        raise InputError(f'The last atom range must be "inf", got {atom_ranges[-1][1]} in {atom_ranges}')
    return processed
