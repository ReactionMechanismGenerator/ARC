"""
Processor module for computing thermodynamic properties and rate coefficients using statistical mechanics.
"""

import datetime
import os
import shutil
from typing import Callable

import arc.plotter as plotter
from arc.checks.common import get_ts_validation_comment
from arc.common import ARC_PATH, get_logger, read_yaml_file, save_yaml_file
from arc.imports import settings
from arc.level import Level
from arc.job.env_run import rmg_env_command
from arc.job.local import execute_command
from arc.reaction import ARCReaction
from arc.statmech.factory import statmech_factory


logger = get_logger()

THERMO_SCRIPT_PATH = os.path.join(ARC_PATH, 'arc', 'scripts', 'rmg_thermo.py')
KINETICS_SCRIPT_PATH = os.path.join(ARC_PATH, 'arc', 'scripts', 'rmg_kinetics.py')
DATABASE_FOLDER_SCRIPT_PATH = os.path.join(ARC_PATH, 'arc', 'scripts', 'rmg_database_folder.py')
EA_UNIT_CONVERSION = {'J/mol': 1, 'kJ/mol': 1e+3, 'cal/mol': 4.184, 'kcal/mol': 4.184e+3}


def resolve_neb_level(ts_adapters: list) -> Level | None:
    """Determine the NEB level of theory if NEB was a configured TS adapter."""
    if ts_adapters and 'orca_neb' in (a.lower() for a in ts_adapters):
        orca_neb_settings = settings.get('orca_neb_settings', {})
        neb_level_repr = orca_neb_settings.get('level')
        if neb_level_repr:
            return Level(repr=neb_level_repr)
    return None


def check_rmg_database_folder() -> str:
    """
    Check whether the settings of RMG's environment hold the database folder that ARC reads.
    The root of a database and its ``input`` folder count as one folder. A check that fails never stops the run.

    Returns:
        str: ``'same'``, ``'different'`` or ``'not known'``. The last two come with one warning.
    """
    arc_folder = settings.get('RMG_DB_PATH')
    rmg_folder, cause = None, 'RMG_DB_PATH is not set'
    if arc_folder:
        command = rmg_env_command(py_args=[DATABASE_FOLDER_SCRIPT_PATH],
                                  env_vars={'RMG_DB_PATH': arc_folder, 'RMG_DATABASE': arc_folder})
        try:
            stdout, _, status = execute_command(command=command, shell=True, no_fail=True, executable='/bin/bash',
                                                return_exit_status=True, timeout=120)
        except TimeoutError:
            cause = "RMG's environment gave no answer in 120 s"
        except (OSError, ValueError) as e:
            cause = f"the question to RMG's environment failed with {type(e).__name__}"
        else:
            lines = [line.strip() for line in stdout or list() if line.strip()]
            if status != 0:
                cause = f"the script in RMG's environment ended with the exit status {status}"
            elif not lines or not os.path.isabs(lines[-1]):
                cause = "RMG's environment gave no absolute path"
            else:
                rmg_folder = lines[-1]
    if rmg_folder is None:
        logger.warning(f"Could not compare the database folder of ARC with the one of RMG's environment: {cause}.")
        return 'not known'
    arc_paths, rmg_paths = ({os.path.realpath(folder), os.path.realpath(os.path.join(folder, 'input'))}
                            for folder in (arc_folder, rmg_folder))
    if arc_paths & rmg_paths:
        return 'same'
    logger.warning(f"ARC and RMG's environment use two database folders, so the results come from both:\n"
                   f"The reaction families and the choice of the energy corrections come from ARC's: {arc_folder}\n"
                   f"What RMG's environment gives (RMG's thermo and rates, and Arkane) comes from: {rmg_folder}")
    return 'different'


def _thermo_lib_has_isomorph(spc: 'ARCSpecies', species_list: list) -> bool:
    """
    Whether ``species_list`` already contains a species with the same molecular identity as ``spc``.

    Arkane keys thermo-library entries by adjacency list + multiplicity and rejects duplicates, so a
    reaction with identical participants (e.g. OH + OH) must contribute each unique species only once.

    Args:
        spc (ARCSpecies): The candidate species.
        species_list (list): Species already collected for the thermo library.

    Returns:
        bool: ``True`` if an isomorphic, same-multiplicity species is already present.
    """
    if spc.mol is None:
        return False
    for existing in species_list:
        if existing.mol is not None \
                and existing.multiplicity == spc.multiplicity \
                and existing.mol.copy(deep=True).is_isomorphic(spc.mol.copy(deep=True)):
            return True
    return False


def not_verified_causes(label: str, output_dict: dict) -> list[str]:
    """
    Get the reasons a species or TS result is excluded from the RMG libraries as not verified.

    Args:
        label (str): The species or TS label.
        output_dict (dict): The Scheduler output dictionary.

    Returns:
        list[str]: The causes, empty if nothing marks the result as not verified.
    """
    entry = output_dict.get(label) or dict()
    causes = list()
    if entry.get('conformer_verified') is False:
        causes.append(entry.get('conformer_verified_cause')
                      or f'{label} is not verified to be at the lowest conformer found')
    if entry.get('conformer_change_pending'):
        causes.append(f'{label}: conformer change not judged')
    return causes


def gate_not_verified_library_entries(items: list,
                                      output_dict: dict,
                                      allow_not_verified: bool = False,
                                      ) -> tuple[list, dict[str, str]]:
    """
    Gate species or reactions before they are written to an RMG library.
    A species is not verified if ``not_verified_causes`` returns any cause for it. A reaction is not verified if any
    of its reactants, products, or its TS is not verified.

    Args:
        items (list): ARCSpecies or ARCReaction objects.
        output_dict (dict): The Scheduler output dictionary.
        allow_not_verified (bool, optional): Whether to keep not verified entries (with their causes).

    Returns:
        tuple[list, dict[str, str]]:
            - The items to write.
            - Keys are labels of not verified items that are written, values are the text for their library comment.
    """
    kept, comments = list(), dict()
    for item in items:
        if isinstance(item, ARCReaction):
            labels = [item.ts_label] + [spc.label for spc in item.r_species + item.p_species]
        else:
            labels = [item.label]
        causes = [cause for label in labels for cause in not_verified_causes(label, output_dict)]
        if not causes:
            kept.append(item)
        elif allow_not_verified:
            kept.append(item)
            comments[item.label] = 'NOT VERIFIED: ' + ' '.join(causes)
            logger.warning(f'Writing {item.label} to the RMG library although it is not verified '
                           f'(allow_not_verified_in_libraries is True): {" ".join(causes)}')
        else:
            logger.warning(f'Not writing {item.label} to the RMG library, it is not verified: {" ".join(causes)} '
                           f'Set allow_not_verified_in_libraries to True to write it with this comment.')
    return kept, comments


def select_thermo_lib_species(species: list,
                              output_dict: dict,
                              allow_not_verified: bool = False,
                              aec_mismatches: dict[str, dict | None] | None = None,
                              ) -> tuple[list, dict[str, str]]:
    """
    Select the species to write to the RMG thermo library: species with thermo that pass the not-verified gate and
    have atom energies of the method of their energy, one per molecular identity.
    A species with no comment is preferred over an isomorphic one with a comment.

    Args:
        species (list): ARCSpecies objects with computed thermo.
        output_dict (dict): The Scheduler output dictionary.
        allow_not_verified (bool, optional): Whether to keep the species that are left out otherwise, with a comment.
        aec_mismatches (dict, optional): Keys are labels, values are as ``get_aec_method_mismatch()`` returns them.

    Returns:
        tuple[list, dict[str, str]]:
            - The species to write.
            - Keys are labels of written species that need a comment, values are the text for it.
    """
    items, marks = list(), dict()
    for spc in species:
        if spc.thermo is None or not spc.thermo.data or not spc.include_in_thermo_lib:
            continue
        mismatch = (aec_mismatches or dict()).get(spc.label)
        if mismatch is not None:
            text = f'The energy is of {mismatch["sp_method"]}, the atom energies are of {mismatch["aec_method"]}: ' \
                   f'H298 is not an enthalpy of formation.'
            if not allow_not_verified:
                logger.warning(f'Not writing {spc.label} to the RMG thermo library. {text} '
                               f'Set allow_not_verified_in_libraries to True to write it with this comment.')
                continue
            logger.warning(f'Writing {spc.label} to the RMG thermo library '
                           f'(allow_not_verified_in_libraries is True). {text}')
            marks[spc.label] = f'ATOM ENERGIES OF ANOTHER METHOD: {text}'
        items.append(spc)
    candidates, comments = gate_not_verified_library_entries(
        items=items, output_dict=output_dict, allow_not_verified=allow_not_verified)
    comments.update({label: f'{mark} {comments.get(label, "")}'.strip() for label, mark in marks.items()})
    selected = list()
    for spc in sorted(candidates, key=lambda candidate: candidate.label in comments):
        if not _thermo_lib_has_isomorph(spc, selected):
            selected.append(spc)
    return selected, {label: text for label, text in comments.items()
                      if label in [spc.label for spc in selected]}


def remove_gated_out_library(libraries_path: str, library: str, gated_out: bool) -> None:
    """
    Remove a library left from an earlier run, with a warning, when this run computed entries for it but can write none:
    the computation gave no result, or all results were left out.

    Args:
        libraries_path (str): The path of the RMG libraries directory.
        library (str): The library directory name, 'thermo' or 'kinetics'.
        gated_out (bool): Whether this run computed entries meant for the library, none of which can be written.
    """
    if gated_out and os.path.isdir(os.path.join(libraries_path, library)):
        logger.warning(f'No entry to write; removing the {library} library of a previous session.')
        remove_stale_library(libraries_path=libraries_path, library=library)


def remove_stale_library(libraries_path: str, library: str) -> None:
    """
    Remove a library a previous session left at the path readers such as T3 copy from.
    If the removal fails, move what is left to a ``<library>.stale-<UTC time>`` folder, which no reader matches.
    If the move fails as well, the error propagates and the run fails.

    Args:
        libraries_path (str): The path of the RMG libraries directory.
        library (str): The library directory name, 'thermo' or 'kinetics'.
    """
    lib_path = os.path.join(libraries_path, library)
    if not os.path.isdir(lib_path):
        return
    try:
        shutil.rmtree(lib_path)
    except OSError as e:
        timestamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        stale_path = os.path.join(libraries_path, f'{library}.stale-{timestamp}')
        logger.error(f'Could not remove the stale {library} library at {lib_path}: {e}\n'
                     f'Moving it to {stale_path}; it may hold results that this session discarded, do not use it.')
        os.rename(lib_path, stale_path)


def process_arc_project(thermo_adapter: str,
                        kinetics_adapter: str,
                        project: str,
                        project_directory: str,
                        species_dict: dict,
                        reactions: list,
                        output_dict: dict,
                        bac_type: str | None = None,
                        sp_level: Level | None = None,
                        freq_level: Level | None = None,
                        freq_scale_factor: float = 1.0,
                        compute_thermo: bool = True,
                        compute_rates: bool = True,
                        compute_transport: bool = False,
                        T_min: tuple = None,
                        T_max: tuple = None,
                        T_count: int = 50,
                        lib_long_desc: str = '',
                        compare_to_rmg: bool = True,
                        skip_nmd: bool = False,
                        allow_not_verified_in_libraries: bool = False,
                        get_aec_mismatch: Callable | None = None,
                        ) -> None:
    """
    Process an ARC project, generate thermo and rate coefficients using statistical mechanics (statmech).

    Args:
        thermo_adapter (str): The software to use for calculating thermodynamic data.
        kinetics_adapter (str): The software to use for calculating rate coefficients.
        project (str): The ARC project name.
        project_directory (str): The path to the ARC project directory.
        species_dict (dict): Keys are labels, values are ARCSpecies objects.
        reactions (list): Entries are ARCReaction objects.
        output_dict (dict): Keys are labels, values are output file paths.
                            See Scheduler for a description of this dictionary.
        bac_type (str, optional): The bond additivity correction type. 'p' for Petersson- or 'm' for Melius-type BAC.
                                  ``None`` to not use BAC.
        sp_level (Level, optional): The level of theory used for energy corrections.
        freq_level (Level, optional): The level of theory used for frequency calculations.
        freq_scale_factor (float, optional): The harmonic frequencies scaling factor.
        compute_thermo (bool, optional): Whether to compute thermodynamic properties for the provided species.
        compute_rates (bool, optional): Whether to compute high pressure limit rate coefficients.
        compute_transport (bool, optional): Whether to compute transport properties.
        T_min (tuple, optional): The minimum temperature for kinetics computations, e.g., (500, 'K').
        T_max (tuple, optional): The maximum temperature for kinetics computations, e.g., (3000, 'K').
        T_count (int, optional): The number of temperature points between ``T_min`` and ``T_max``.
        lib_long_desc (str, optional): A multiline description of levels of theory for the resulting RMG libraries.
        compare_to_rmg (bool, optional): If ``True``, ARC's calculations will be compared against estimations
                                         from RMG's database.
        skip_nmd (bool, optional): Whether to skip the normal mode displacement check analysis. Defaults to ``False``.
        allow_not_verified_in_libraries (bool, optional): Whether to write not verified species and reactions to the
                                                          RMG libraries, with the cause in their comment.
                                                          Defaults to ``False``.
        get_aec_mismatch (Callable, optional): Takes a species with computed thermo, returns its mismatch or ``None``.
                                               A mismatch is treated as not verified, in the thermo library only.
    """
    T_min = T_min or (300, 'K')
    T_max = T_max or (3000, 'K')
    if isinstance(T_min, (int, float)):
        T_min = (T_min, 'K')
    if isinstance(T_max, (int, float)):
        T_max = (T_max, 'K')
    T_count = T_count or 50

    species_for_thermo_lib, converged_species, converged_e0_only_species, unconverged_species = list(), list(), list(), list()
    rxns_for_kinetics_lib, converged_rxns, unconverged_rxns = list(), list(), list()
    species_for_transport_lib = list()
    bde_report = dict()

    output_directory = os.path.join(project_directory, 'output')
    calcs_directory = os.path.join(project_directory, 'calcs')
    libraries_path = os.path.join(output_directory, 'RMG libraries')
    if not os.path.isdir(output_directory):
        os.makedirs(output_directory)

    # 1. Rates
    if compute_rates:
        for reaction in reactions:
            unconverged_ts, unconverged_rxn_species = list(), list()
            if not output_dict[reaction.ts_label]['convergence']:
                unconverged_ts.append(reaction.ts_label)
            for species in reaction.r_species + reaction.p_species:
                if not output_dict[species.label]['convergence']:
                    unconverged_rxn_species.append(species.label)
            if unconverged_ts or unconverged_rxn_species:
                message = f'Cannot compute a rate coefficient for {reaction.label}.'
                if unconverged_ts:
                    message += f' TS {unconverged_ts} did not converge.'
                if unconverged_rxn_species:
                    message += f' Species {unconverged_rxn_species} did not converge.'
                logger.info('\n\n')
                logger.error(message)
                unconverged_rxns.append(reaction)
            else:
                converged_rxns.append(reaction)
        if converged_rxns:
            statmech_adapter = statmech_factory(statmech_adapter_label=kinetics_adapter,
                                                output_directory=output_directory,
                                                calcs_directory=calcs_directory,
                                                output_dict=output_dict,
                                                species=list({s for rxn in converged_rxns for s in rxn.r_species + rxn.p_species}),
                                                reactions=converged_rxns,
                                                bac_type=None,
                                                sp_level=sp_level,
                                                freq_level=freq_level,
                                                freq_scale_factor=freq_scale_factor,
                                                species_dict=species_dict,
                                                T_min=T_min,
                                                T_max=T_max,
                                                T_count=T_count,
                                                skip_nmd=skip_nmd,
                                                )
            statmech_adapter.compute_high_p_rate_coefficient()
        for reaction in converged_rxns:
            if reaction.kinetics is not None:
                rxns_for_kinetics_lib.append(reaction)
            else:
                unconverged_rxns.append(reaction)
                logger.error(f'Could not compute a rate coefficient for {reaction.label}.')
        kinetics_lib_rxns, rxn_not_verified = gate_not_verified_library_entries(
            items=rxns_for_kinetics_lib, output_dict=output_dict, allow_not_verified=allow_not_verified_in_libraries)
        if kinetics_lib_rxns:
            plotter.save_kinetics_lib(rxn_list=kinetics_lib_rxns,
                                      path=libraries_path,
                                      name=project,
                                      lib_long_desc=lib_long_desc,
                                      T_min=T_min[0],
                                      T_max=T_max[0],
                                      not_verified=rxn_not_verified,
                                      )
        elif reactions and os.path.isdir(os.path.join(libraries_path, 'kinetics')):
            # A previous session's library may hold rates this session discarded.
            logger.warning('No rate coefficient survived; removing the kinetics library of a previous session.')
            remove_stale_library(libraries_path=libraries_path, library='kinetics')

    # 2. Thermo
    if compute_thermo:
        for spc in species_dict.values():
            if spc.is_ts:
                continue
            if (spc.compute_thermo or spc.e0_only) and output_dict[spc.label]['convergence']:
                if spc.e0_only:
                    converged_e0_only_species.append(spc)
                else:
                    converged_species.append(spc)
            else:
                unconverged_species.append(spc)
    if unconverged_species:
        logger.info('\n\n')
        logger.error(f'The following species did not converge:\n{", ".join([spc.label for spc in unconverged_species])}.\n'
                     f'Cannot compute thermo for these species.')
    if converged_species:
        statmech_adapter = statmech_factory(statmech_adapter_label=thermo_adapter,
                                            output_directory=output_directory,
                                            calcs_directory=calcs_directory,
                                            output_dict=output_dict,
                                            species=converged_species,
                                            bac_type=bac_type,
                                            sp_level=sp_level,
                                            freq_level=freq_level,
                                            freq_scale_factor=freq_scale_factor,
                                            species_dict=species_dict,
                                            )
        statmech_adapter.compute_thermo()
    if converged_e0_only_species:
        statmech_adapter = statmech_factory(statmech_adapter_label=thermo_adapter,
                                            output_directory=output_directory,
                                            calcs_directory=calcs_directory,
                                            output_dict=output_dict,
                                            species=converged_e0_only_species,
                                            bac_type=bac_type,
                                            sp_level=sp_level,
                                            freq_level=freq_level,
                                            freq_scale_factor=freq_scale_factor,
                                            species_dict=species_dict,
                                            )
        statmech_adapter.compute_thermo(e0_only=True)
    for spc in converged_species:
        if spc.thermo is not None and not _thermo_lib_has_isomorph(spc, species_for_thermo_lib):
            species_for_thermo_lib.append(spc)
        plotter.augment_arkane_yml_file_with_mol_repr(spc, output_directory)
    thermo_lib_species, spc_not_verified = select_thermo_lib_species(
        species=converged_species, output_dict=output_dict, allow_not_verified=allow_not_verified_in_libraries,
        aec_mismatches={spc.label: get_aec_mismatch(spc) for spc in converged_species} if get_aec_mismatch else None)
    if thermo_lib_species:
        plotter.save_thermo_lib(species_list=thermo_lib_species,
                                path=libraries_path,
                                name=project,
                                lib_long_desc=lib_long_desc,
                                not_verified=spc_not_verified)
    else:
        remove_gated_out_library(libraries_path=libraries_path, library='thermo',
                                 gated_out=any(spc.include_in_thermo_lib for spc in converged_species))

    # 3. Transport
    if compute_transport:
        for species in species_dict.values():
            if output_dict[species.label]['job_types']['onedmin'] and output_dict[species.label]['convergence']:
                pass
                # todo
        if species_for_transport_lib:
            plotter.save_transport_lib(species_list=species_for_thermo_lib,
                                       path=libraries_path,
                                       name=project,
                                       lib_long_desc=lib_long_desc)

    # 4. BDE
    for species in species_dict.values():
        # looping again to make sure all relevant Species.e0 attributes were set
        if species.bdes is not None:
            bde_report[species.label] = process_bdes(label=species.label, species_dict=species_dict)
    if bde_report:
        bde_path = os.path.join(project_directory, 'output', 'BDE_report.txt')
        plotter.log_bde_report(path=bde_path, bde_report=bde_report, spc_dict=species_dict)

    # Comparisons
    if compare_to_rmg:
        compare_thermo(species_for_thermo_lib=species_for_thermo_lib,
                       output_directory=output_directory)
        compare_rates(rxns_for_kinetics_lib=rxns_for_kinetics_lib,
                      output_directory=output_directory,
                      T_min=T_min,
                      T_max=T_max,
                      T_count=T_count)
        compare_transport(species_for_transport_lib,
                          output_directory=output_directory)

    write_unconverged_log(unconverged_species=unconverged_species,
                          unconverged_rxns=unconverged_rxns,
                          log_file_path=os.path.join(output_directory, 'unconverged_species.log'))
    clean_output_directory(project_directory)


def compare_thermo(species_for_thermo_lib: list,
                   output_directory: str,
                   ) -> None:
    """
    Compare the calculated thermo with RMG's estimations or libraries.

    Args:
        species_for_thermo_lib (list): Species for which thermochemical properties were computed.
        output_directory (str): The path to the project's output folder.
    """
    species_to_compare = list()  # species for which thermo was both calculated and estimated.
    species_thermo_path = os.path.join(output_directory, 'RMG_thermo.yml')
    save_yaml_file(path=species_thermo_path,
                   content=[{'label': spc.label, 'adjlist': spc.mol.copy(deep=True).to_adjacency_list()} for spc in species_for_thermo_lib])
    rmg_db_path = settings.get('RMG_DB_PATH') or ""
    command = rmg_env_command(py_args=[THERMO_SCRIPT_PATH, species_thermo_path],
                              env_vars={'RMG_DB_PATH': rmg_db_path, 'RMG_DATABASE': rmg_db_path})
    stdout, stderr = execute_command(command=command, shell=True, no_fail=True, executable='/bin/bash')
    if len(stderr):
        logger.error(f'Error while running RMG thermo script: {stderr}')
    species_list = read_yaml_file(path=species_thermo_path)
    for original_spc, rmg_spc in zip(species_for_thermo_lib, species_list):
        h298, s298, comment = rmg_spc.get('h298', None), rmg_spc.get('s298', None), rmg_spc.get('comment', None)
        if h298 is not None and s298 is not None:
            original_spc.rmg_thermo.H298 = h298
            original_spc.rmg_thermo.S298 = s298
            original_spc.rmg_thermo.comment = comment
        species_to_compare.append(original_spc)
    if len(species_to_compare):
        plotter.draw_thermo_parity_plots(species_list=species_to_compare, path=output_directory)


def compare_rates(rxns_for_kinetics_lib: list,
                  output_directory: str,
                  T_min: tuple = None,
                  T_max: tuple = None,
                  T_count: int = 50,
                  ) -> list:
    """
    Compare the calculated rates with RMG's estimations or libraries.

    Args:
        rxns_for_kinetics_lib (list): Reactions for which rate coefficients were computed.
        output_directory (str): The path to the project's output folder.
        T_min (tuple, optional): The minimum temperature for kinetics computations, e.g., (500, 'K').
        T_max (tuple, optional): The maximum temperature for kinetics computations, e.g., (3000, 'K').
        T_count (int, optional): The number of temperature points between ``T_min`` and ``T_max``.

    Returns:
        list: Reactions for which a rate was both calculated and estimated.
              Returning this list for testing purposes.
    """
    reactions_to_compare = list()  # reactions for which a rate was both calculated and estimated.
    reactions_kinetics_path = os.path.join(output_directory, 'RMG_kinetics.yml')
    content = list()
    for rxn in rxns_for_kinetics_lib:
        rxn_content = {'label': rxn.label,
                       'reactants': [spc.mol.to_adjacency_list() for spc in rxn.r_species],
                       'products': [spc.mol.to_adjacency_list() for spc in rxn.p_species],
                       'dh_rxn298': rxn.dh_rxn298,
                       'family': rxn.family,
                       }
        ts_validation = get_ts_validation_comment(rxn.ts_species)
        if ts_validation is not None:
            rxn_content['ts_validation'] = ts_validation
            logger.error(f'Reporting a rate coefficient for reaction {rxn.label} although its TS failed the IRC '
                         f'check. {ts_validation}')
        content.append(rxn_content)
    save_yaml_file(path=reactions_kinetics_path, content=content)
    rmg_db_path = settings.get('RMG_DB_PATH') or ""
    log_suffix = ' > >(tee -a stdout.log) 2> >(tee -a stderr.log >&2)'
    shell_script = rmg_env_command(py_args=[KINETICS_SCRIPT_PATH, reactions_kinetics_path],
                                   env_vars={'RMG_DB_PATH': rmg_db_path, 'RMG_DATABASE': rmg_db_path},
                                   suffix=log_suffix)
    _, _, status = execute_command(command=shell_script,
                                   shell=True,
                                   no_fail=True,
                                   executable='/bin/bash',
                                   return_exit_status=True)
    reactions_list_w_rmg_kinetics = read_yaml_file(path=reactions_kinetics_path)
    if status != 0 or any('kinetics' not in rxn for rxn in reactions_list_w_rmg_kinetics):
        logger.error(f'The RMG script that gives rate coefficients for comparison failed (exit status: {status}). '
                     f'Its error text is in {os.path.abspath("stderr.log")}')
    elif reactions_list_w_rmg_kinetics and not any(rxn['kinetics'] for rxn in reactions_list_w_rmg_kinetics):
        logger.info('RMG has no rate coefficient for the reactions of this project, nothing to compare with.')
    for original_rxn, rxn_w_rmg_kinetics in zip(rxns_for_kinetics_lib, reactions_list_w_rmg_kinetics):
        original_rxn.rmg_kinetics = original_rxn.rmg_kinetics or list()
        if 'kinetics' not in rxn_w_rmg_kinetics:
            continue
        for kinetics_entry in rxn_w_rmg_kinetics['kinetics']:
            if 'A' in kinetics_entry and 'n' in kinetics_entry and 'Ea' in kinetics_entry:
                original_rxn.rmg_kinetics.append({'A': kinetics_entry['A'],
                                                  'n': kinetics_entry['n'],
                                                  'Ea': kinetics_entry['Ea'],
                                                  'comment': kinetics_entry['comment'],
                                                  })
        reactions_to_compare.append(original_rxn)
    if reactions_to_compare:
        plotter.draw_kinetics_plots(reactions_to_compare,
                                    T_min=T_min,
                                    T_max=T_max,
                                    T_count=T_count,
                                    path=output_directory)
    return reactions_to_compare


def compare_transport(species_for_transport_lib: list,
                      output_directory: str,
                      ) -> None:
    """
    Compare the calculates transport data with RMG's estimations.

    Args:
        species_for_transport_lib (list): Species for which thermochemical properties were computed.
        output_directory (str): The path to the project's output folder.
    """
    pass


def process_bdes(label: str,
                 species_dict: dict,
                 ) -> dict:
    """
    Process bond dissociation energies for a single parent species represented by `label`.

    Args:
        label (str): The species label.
        species_dict (dict): Keys are labels, values are ARCSpecies objects.

    Returns:
        dict: The BDE report for a single species. Keys are pivots, values are energies in kJ/mol.
    """
    source = species_dict[label]
    bde_report = dict()
    if source.e0 is None:
        logger.error(f'Cannot calculate BDEs without E0 for {label}. Make sure freq and sp jobs ran successfully '
                     f'for this species.')
        return bde_report
    for bde_indices in source.bdes:
        found_a_label, cyclic = False, False
        # Index 0 of the tuple:
        if source.mol.atoms[bde_indices[0] - 1].is_hydrogen():
            e1 = species_dict['H'].e0
        else:
            bde_label = f'{label}_BDE_{bde_indices[0]}_{bde_indices[1]}_A'
            bde_cyclic_label = f'{label}_BDE_{bde_indices[0]}_{bde_indices[1]}_cyclic'
            cyclic = bde_cyclic_label in species_dict.keys()
            if not cyclic and bde_label not in species_dict.keys():
                logger.error(f'Could not find BDE species {bde_label} for generating a BDE report for {label}. '
                             f'Not generating a BDE report for this species.')
                return dict()
            found_a_label = True
            e1 = species_dict[bde_cyclic_label if cyclic else bde_label].e0
        # Index 1 of the tuple:
        if cyclic:
            e2 = 0
        elif source.mol.atoms[bde_indices[1] - 1].is_hydrogen():
            e2 = species_dict['H'].e0
        else:
            letter = 'B' if found_a_label else 'A'
            bde_label = f'{label}_BDE_{bde_indices[0]}_{bde_indices[1]}_{letter}'
            if bde_label not in species_dict.keys():
                logger.error(f'Could not find BDE species {bde_label} for generating a BDE report for {label}. '
                             f'Not generating a BDE report for this species.')
                return dict()
            e2 = species_dict[bde_label].e0
        if e1 is not None and e2 is not None:
            bde_report[bde_indices] = e1 + e2 - source.e0  # products - reactant
        else:
            bde_report[bde_indices] = 'N/A'
            logger.error(f'Could not calculate BDE for {label} between atoms '
                         f'{bde_indices[0]} ({source.mol.atoms[bde_indices[0] - 1].element.symbol}) '
                         f'and {bde_indices[1]} ({source.mol.atoms[bde_indices[1] - 1].element.symbol})')
    return bde_report


def write_unconverged_log(unconverged_species: list,
                          unconverged_rxns: list,
                          log_file_path: str,
                          ) -> None:
    """
    Write a log file of unconverged species and reactions.

    Args:
        unconverged_species (list): List of unconverged species to report.
        unconverged_rxns (list): List of unconverged reactions to report.
        log_file_path (str): The path to the log file to write.
    """
    if unconverged_species or unconverged_rxns:
        with open(log_file_path, 'w') as f:
            if unconverged_species:
                f.write('Species:')
                for species in unconverged_species:
                    f.write(species.label)
                    if species.is_ts:
                        f.write(f' rxn: {species.rxn_label}')
                    elif species.mol is not None:
                        f.write(f' SMILES: {species.mol.copy(deep=True).to_smiles()}')
                    f.write('\n')
            if unconverged_rxns:
                f.write('Reactions:')
                for reaction in unconverged_rxns:
                    f.write(reaction.label)


def clean_output_directory(project_directory: str) -> None:
    """
    A helper function to organize the output directory.
        - remove redundant rotor.txt files (from kinetics jobs)
        - move remaining rotor files to the rotor directory
        - move the Arkane YAML file from the `species` directory to the base directory, and delete `species`

    Args:
        project_directory (str): The path to the ARC project directory.
    """
    for base_folder in ['Species', 'rxns']:
        base_path = os.path.join(project_directory, 'output', base_folder)
        dir_names = list()
        for (_, dirs, _) in os.walk(base_path):
            dir_names.extend(dirs)
            break  # don't continue to explore subdirectories
        for species_label in dir_names:
            species_path = os.path.join(base_path, species_label)
            file_names = list()
            for (_, _, files) in os.walk(species_path):
                file_names.extend(files)
                break  # don't continue to explore subdirectories
            if any(['rotor' in file_name for file_name in file_names]) \
                    and not os.path.exists(os.path.join(species_path, 'rotors')):
                os.makedirs(os.path.join(species_path, 'rotors'))
            for file_name in file_names:
                if '_rotor' in file_name:  # move to the rotor directory
                    shutil.move(src=os.path.join(species_path, file_name),
                                dst=os.path.join(species_path, 'rotors', file_name))
