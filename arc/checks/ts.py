"""
A module for checking the quality of TS-related calculations, contains helper functions for Scheduler.
"""

from collections import Counter
from collections.abc import Callable
from functools import cache
from itertools import chain, combinations, product
import math
import os

import networkx as nx
import numpy as np
from typing import TYPE_CHECKING

from arc.parser import parser
from arc.checks.common import get_index_of_abs_largest_neg_freq, is_ts_check_exempt, record_ts_check_warning
from arc.checks.nmd import (DEFAULT_AMPLITUDE,
                            analyze_ts_normal_mode_displacement,
                            find_equivalent_atoms,
                            get_eq_formed_and_broken_bonds,
                            )
from arc.common import (ARC_PATH,
                        convert_list_index_0_to_1,
                        extremum_list,
                        get_logger,
                        get_bonds_from_dmat,
                        read_yaml_file,
                        sum_list_entries,
                        )
from arc.imports import settings
from arc.species.conformers import (TS_PARTIAL_BOND_RATIO,
                                    TS_PARTIAL_BOND_RATIO_H,
                                    TS_STRETCHED_BOND_RATIO,
                                    get_distance_ratio,
                                    get_reactant_order_mismatch,
                                    get_reaction_bonds,
                                    )
from arc.species.converter import (check_isomorphism,
                                   check_xyz_dict,
                                   order_xyz_by_atom_map,
                                   xyz_from_data,
                                   xyz_to_dmat,
                                   )
from arc.species.perceive import perceive_molecule_from_xyz
from arc.statmech.factory import statmech_factory

if TYPE_CHECKING:
    from arc.job.adapter import JobAdapter
    from arc.level import Level
    from arc.molecule.molecule import Molecule
    from arc.species.species import ARCSpecies, TSGuess
    from arc.reaction import ARCReaction

logger = get_logger()

MAX_IRC_FRAGMENTS_FOR_CHARGE_SEARCH = 4
MAX_INTACT_BOND_STRETCH = 1.04
MAX_TS_BOND_COMBINATIONS = 1000
MAX_TS_ATOM_ORDERS = 200
MIN_BROKEN_BOND_STRETCH = 1.06
LOWEST_MAJOR_TS_FREQ, HIGHEST_MAJOR_TS_FREQ = settings['LOWEST_MAJOR_TS_FREQ'], settings['HIGHEST_MAJOR_TS_FREQ']


def check_ts(reaction: ARCReaction,
             job: JobAdapter | None = None,
             checks: list[str] | None = None,
             rxn_zone_atom_indices: list[int] | None = None,
             species_dict: dict | None = None,
             project_directory: str | None = None,
             kinetics_adapter: str | None = None,
             output: dict | None = None,
             sp_level: Level | None = None,
             freq_scale_factor: float = 1.0,
             skip_nmd: bool = False,
             verbose: bool = True,
             ):
    """
    Check the TS in terms of energy, normal mode displacement, and IRC.
    Populates the ``TS.ts_checks`` dictionary.
    Note that the 'freq' check is done in Scheduler.check_negative_freq() and not here,
    and that the 'IRC' check is done in check_irc_species_and_rxn() and not here.

    Args:
        reaction (ARCReaction): The reaction for which the TS is checked.
        job (JobAdapter, optional): The frequency job object instance.
        checks (list[str], optional): Specific checks to run. Optional values: 'energy', 'NMD', 'IRC', 'rotors'.
        rxn_zone_atom_indices (list[int], optional): The 0-indices of atoms identified by the normal mode displacement
                                                     as the reaction zone. Automatically determined if not given.
        species_dict (dict, optional): The Scheduler species dictionary.
        project_directory (str, optional): The path to ARC's project directory.
        kinetics_adapter (str, optional): The statmech software to use for kinetic rate coefficient calculations.
        output (dict, optional): The Scheduler output dictionary.
        sp_level (Level, optional): The single-point energy level of theory.
        freq_scale_factor (float, optional): The frequency scaling factor.
        skip_nmd (bool, optional): Whether to skip the normal mode displacement check.
        verbose (bool, optional): Whether to print logging messages.
    """
    checks = checks or list()
    for entry in checks:
        if entry not in ['energy', 'NMD', 'IRC', 'rotors']:
            raise ValueError(f"Requested checks could be 'energy', 'IRC', 'NMD', or 'rotors', got:\n{checks}")

    if 'energy' in checks:
        if not reaction.ts_species.ts_checks['E0']:
            rxn_copy = compute_rxn_e0(reaction=reaction,
                                      species_dict=species_dict,
                                      project_directory=project_directory,
                                      kinetics_adapter=kinetics_adapter,
                                      output=output,
                                      sp_level=sp_level,
                                      freq_scale_factor=freq_scale_factor)
            if rxn_copy is not None:
                reaction.copy_e0_values(rxn_copy)
                if rxn_copy.ts_species.e0 is not None:
                    reaction.ts_species.e0 = rxn_copy.ts_species.e0
                check_rxn_e0(reaction=rxn_copy, verbose=verbose)
                reaction.ts_species.ts_checks['E0'] = rxn_copy.ts_species.ts_checks['E0']
                if reaction.ts_species.ts_checks['E0'] is None:
                    missing = list(dict.fromkeys(spc.label for spc in
                                                 rxn_copy.r_species + rxn_copy.p_species + [rxn_copy.ts_species]
                                                 if spc.e0 is None))
                    logger.warning(f'Could not compute E0 values for all species of reaction {reaction.label}, '
                                   f'E0 is missing for: {", ".join(missing)}. '
                                   f'The E0 check of TS {reaction.ts_species.label} is left undetermined.')
            else:
                reaction.ts_species.ts_checks['E0'] = None
                logger.warning(f'Could not compute E0 values under the same settings for all species of reaction '
                               f'{reaction.label}, e.g., because a freq calculation is not done, a species E0 is '
                               f'taken from a yml file, or the statmech inputs are missing. '
                               f'The E0 check of TS {reaction.ts_species.label} is left undetermined.')
        if reaction.ts_species.ts_checks['E0'] is None and not reaction.ts_species.ts_checks['e_elect']:
            check_rxn_e_elect(reaction=reaction, verbose=verbose, check_e0=False)

    if 'NMD' in checks and not reaction.ts_species.ts_checks['NMD']:
        check_normal_mode_displacement(reaction, job=job)
        if skip_nmd and reaction.ts_species.ts_checks['NMD'] is False:
            logger.warning(f'Skipping failed normal mode displacement check for TS {reaction.ts_species.label}')
            reaction.ts_species.ts_checks['NMD'] = True

    if 'rotors' in checks or (ts_passed_checks(species=reaction.ts_species, exemptions=['E0', 'warnings'])
                              and job is not None):
        invalidate_rotors_with_both_pivots_in_a_reactive_zone(reaction, job,
                                                              rxn_zone_atom_indices=rxn_zone_atom_indices)


def ts_passed_checks(species: ARCSpecies,
                     exemptions: list[str] | None = None,
                     verbose: bool = False,
                     ) -> bool:
    """
    Check whether the TS species passes all checks other than ones specified in ``exemptions``.

    The 'IRC' and 'NMD' checks are three-valued: ``True`` means the check was performed and passed,
    ``False`` means it was performed and positively failed, and ``None`` means it was not performed
    (IRC jobs were not requested; the ESS reported no normal mode displacements; the TS atom order does
    not follow the reactant order). Only a ``False`` verdict is considered a failure for those two, so
    that a check which could not run does not silently withhold the actions a passing TS receives.

    A failed 'e_elect' check is excused once 'E0' passed, as determined by
    ``checks.common.is_ts_check_exempt()``.

    Args:
        species (ARCSpecies): The TS species.
        exemptions (list[str], optional): Keys of the TS.ts_checks dict to pass.
        verbose (bool, optional): Whether to log findings.

    Returns:
        bool: Whether the TS species passed all checks.
    """
    exemptions = exemptions or list()
    for check, value in species.ts_checks.items():
        if check in exemptions or (check in ['IRC', 'NMD'] and value is None):
            continue
        if not value and not is_ts_check_exempt(check, species.ts_checks):
            if verbose:
                logger.warning(f'TS {species.label} did not pass the all checks, status is:\n{species.ts_checks}')
            return False
    return True


def check_rxn_e_elect(reaction: ARCReaction,
                      verbose: bool = True,
                      check_e0: bool = True,
                      ) -> None:
    """
    Check that the TS electronic energy is above both reactant and product wells in a ``reaction``.
    Sets the respective energy parameter 'e_elect' in the ``TS.ts_checks`` dictionary.

    Args:
        reaction (ARCReaction): The reaction for which the TS is checked.
        verbose (bool, optional): Whether to print logging messages.
        check_e0 (bool, optional): Whether to run the E0 check first, and skip this check if the E0 check passed.
    """
    if check_e0:
        check_rxn_e0(reaction=reaction, verbose=verbose)
        if reaction.ts_species.ts_checks['E0']:
            return
    r_ee = sum_list_entries([r.e_elect for r in reaction.r_species],
                            multipliers=[reaction.get_species_count(species=r, well=0) for r in reaction.r_species])
    p_ee = sum_list_entries([p.e_elect for p in reaction.p_species],
                            multipliers=[reaction.get_species_count(species=p, well=1) for p in reaction.p_species])
    ts_ee = reaction.ts_species.e_elect
    if verbose:
        report_ts_and_wells_energy(r_e=r_ee, p_e=p_ee, ts_e=ts_ee, rxn_label=reaction.label,
                                   ts_label=reaction.ts_label, chosen_ts=reaction.ts_species.chosen_ts,
                                   energy_type='electronic energy')
    if all([val is not None for val in [r_ee, p_ee, ts_ee]]):
        if ts_ee > r_ee + 1.0 and ts_ee > p_ee + 1.0:
            reaction.ts_species.ts_checks['e_elect'] = True
            return
        if verbose:
            logger.error(f'TS of reaction {reaction.label} has a lower electronic energy value than expected.')
        reaction.ts_species.ts_checks['e_elect'] = False
        return
    if verbose:
        logger.info('\n')
        logger.warning(f"Could not get electronic energy for all species in reaction {reaction.label}.\n")
    reaction.ts_species.ts_checks['e_elect'] = None
    record_ts_check_warning(species=reaction.ts_species,
                            warning='Could not determine TS e_elect relative to the wells; ')


def compute_rxn_e0(reaction: ARCReaction,
                   species_dict: dict,
                   project_directory: str,
                   kinetics_adapter: str,
                   output: dict,
                   sp_level: Level,
                   freq_scale_factor: float = 1.0,
                   ) -> ARCReaction | None:
    """
    Checking the E0 values between wells and a TS in a ``reaction`` using ZPE from statmech.
    This function computes the E0 values of the wells and of the TS in a single statmech run, without bond
    additivity corrections, and populates them in a copy of the given reaction instance.
    E0 values already set on the given reaction are ignored and left unchanged.
    The E0 of a species with a ``yml_path`` is taken from that file as is.

    Args:
        reaction (ARCReaction): The reaction for which the TS is checked.
        species_dict (dict): The Scheduler species dictionary.
        project_directory (str): The path to ARC's project directory.
        kinetics_adapter (str): The statmech software to use for kinetic rate coefficient calculations.
        output (dict): The Scheduler output dictionary.
        sp_level (Level): The single-point energy level of theory.
        freq_scale_factor (float, optional): The frequency scaling factor.

    Returns:
        ARCReaction | None: A copy of the reaction object with E0 values populated.
    """
    if any(val is None for val in [species_dict, project_directory, kinetics_adapter,
                                   output, sp_level, freq_scale_factor]):
        return None
    for spc in reaction.r_species + reaction.p_species + [reaction.ts_species]:
        folder = 'rxns' if species_dict[spc.label].is_ts else 'Species'
        freq_path = os.path.join(project_directory, 'output', folder, spc.label, 'geometry', 'freq.out')
        if not spc.yml_path and not os.path.isfile(freq_path) and not species_dict[spc.label].is_monoatomic():
            return None
    rxn_copy = reaction.copy()
    species_list = rxn_copy.r_species + rxn_copy.p_species + [rxn_copy.ts_species]
    unique_species = dict()
    for species in species_list:
        species.e0 = None
        unique_species.setdefault(species.label, species)
        if species.yml_path:
            logger.warning(f'The E0 of {species.label} is taken from its yml file as is, '
                           f'and may include bond additivity corrections.')
    statmech_adapter = statmech_factory(statmech_adapter_label=kinetics_adapter,
                                        output_directory=os.path.join(project_directory, 'output'),
                                        calcs_directory=os.path.join(project_directory, 'calcs'),
                                        output_dict=output,
                                        species=list(unique_species.values()),
                                        bac_type=None,
                                        sp_level=sp_level,
                                        freq_scale_factor=freq_scale_factor,
                                        )
    statmech_adapter.compute_thermo(e0_only=True, skip_rotors=True)
    for species in species_list:
        species.e0 = unique_species[species.label].e0
    return rxn_copy


def check_rxn_e0(reaction: ARCReaction,
                 verbose: bool = True,
                 ):
    """
    Check the E0 values between wells and a TS in a ``reaction``, assuming that E0 values are available.

    Args:
        reaction (ARCReaction): The reaction to consider.
        verbose (bool, optional): Whether to print logging messages.
    """
    if reaction.ts_species.ts_checks['E0']:
        return
    r_e0 = sum_list_entries([r.e0 for r in reaction.r_species],
                            multipliers=[reaction.get_species_count(species=r, well=0) for r in reaction.r_species])
    p_e0 = sum_list_entries([p.e0 for p in reaction.p_species],
                            multipliers=[reaction.get_species_count(species=p, well=1) for p in reaction.p_species])
    ts_e0 = reaction.ts_species.e0
    if any(e0 is None for e0 in [r_e0, p_e0, ts_e0]):
        reaction.ts_species.ts_checks['E0'] = None
    else:
        if verbose:
            report_ts_and_wells_energy(r_e=r_e0, p_e=p_e0, ts_e=ts_e0, rxn_label=reaction.label, ts_label=reaction.ts_label,
                                       chosen_ts=reaction.ts_species.chosen_ts, energy_type='E0')
        if r_e0 >= ts_e0 or p_e0 >= ts_e0:
            reaction.ts_species.ts_checks['E0'] = False
        if r_e0 + 1 >= ts_e0 or p_e0 + 1 >= ts_e0:
            logger.warning('TS energy gas relative to one fo the wells is lower than 1 kJ/mol, skipping this TS')
            reaction.ts_species.ts_checks['E0'] = False
        else:
            reaction.ts_species.ts_checks['E0'] = True


def report_ts_and_wells_energy(r_e: float,
                               p_e: float,
                               ts_e: float,
                               rxn_label: str,
                               ts_label: str,
                               chosen_ts: int,
                               energy_type: str = 'electronic energy',
                               ):
    """
    Report the relative R/TS/P energies.

    Args:
        r_e (float): The reactant energy.
        p_e (float): The product energy.
        ts_e (float): The TS energy.
        rxn_label (str): The reaction label.
        ts_label (str): The TS label.
        chosen_ts (int): The TSG number.
        energy_type (str): The energy type: 'electronic energy' or 'E0'.
    """
    if all([val is not None for val in [r_e, p_e, ts_e]]):
        min_e = extremum_list(lst=[r_e, p_e, ts_e], return_min=True)
        r_text = f'{r_e - min_e:.2f} kJ/mol'
        ts_text = f'{ts_e - min_e:.2f} kJ/mol'
        p_text = f'{p_e - min_e:.2f} kJ/mol'
        logger.info(
            f'\nReaction {rxn_label} (TS {ts_label}, TSG {chosen_ts}) has the following {energy_type} values:\n'
            f'Reactants: {r_text}\n'
            f'TS: {ts_text}\n'
            f'Products: {p_text}')


def check_normal_mode_displacement(reaction: ARCReaction,
                                   job: JobAdapter | None,
                                   amplitude: float | list | None = None,
                                   ) -> None:
    """
    Check the normal mode displacement by identifying bonds that break and form
    and comparing them to the expected RMG template, if available.

    Args:
        reaction (ARCReaction): The reaction for which the TS is checked.
        job (JobAdapter): The frequency job object instance.
        amplitude (float | list | None): The amplitude of the normal mode displacement motion to check.
                                        If a list, each amplitude is tried in order, and the check passes
                                        if the displacement at any one of them passes.
                                        ``None`` selects ``DEFAULT_AMPLITUDE``; any other value is passed
                                        through as given, including ``0`` and an empty list, which both
                                        leave no amplitude to probe.
    """
    amplitude = DEFAULT_AMPLITUDE if amplitude is None else amplitude
    reaction.ts_species.ts_checks['NMD'] = analyze_ts_normal_mode_displacement(reaction=reaction,
                                                                               job=job,
                                                                               amplitude=amplitude,
                                                                               )


def determine_changing_bond(bond: tuple[int, ...],
                            dmat_bonds_1: list[tuple[int, int]],
                            dmat_bonds_2: list[tuple[int, int]],
                            ) -> str | None:
    """
    Determine whether a bond breaks or forms in a TS.
    Note that ``bond`` and all bond entries in `dmat_bonds_1/2`` must be already sorted from small to large indices.

    Args:
        bond (tuple[int]): The atom indices describing the bond.
        dmat_bonds_1 (list[tuple[int, int]]): The bonds perceived from dmat_1.
        dmat_bonds_2 (list[tuple[int, int]]): The bonds perceived from dmat_2.

    Returns:
        bool | None:
            'forming' if the bond indeed forms between ``dmat_1`` and ``dmat_2``, 'breaking' if it indeed breaks,
            ``None`` if it does not change significantly.
    """
    if len(bond) != 2 or any(not isinstance(entry, int) for entry in bond):
        raise ValueError(f'Expected a bond to be represented by a list of length 2 with int entries, got {bond} '
                         f'of length {len(bond) if isinstance(bond, list) else None} with {type(bond[0]), type(bond[1])}')
    if bond not in dmat_bonds_1 and bond in dmat_bonds_2:
        return 'forming'
    if bond in dmat_bonds_1 and bond not in dmat_bonds_2:
        return 'breaking'
    return None


def invalidate_rotors_with_both_pivots_in_a_reactive_zone(reaction: ARCReaction,
                                                          job: JobAdapter,
                                                          rxn_zone_atom_indices: list[int] | None = None,
                                                          ):
    """
    Invalidate rotors in which both pivots are included in the reactive zone.

    Args:
        reaction (ARCReaction): The respective reaction object instance.
        job (JobAdapter): The frequency job object instance.
        rxn_zone_atom_indices (list[int], optional): The 0-indices of atoms identified by the normal mode displacement
                                                     as the reaction zone. Automatically determined if not given.
    """
    rxn_zone_atom_indices = rxn_zone_atom_indices or get_rxn_zone_atom_indices(reaction, job)
    if not rxn_zone_atom_indices:
        logger.warning(f'No reaction zone could be determined for TS {reaction.ts_species.label}, so no rotor of '
                       f'it was invalidated for having both pivots in the reaction zone. A rotor along the '
                       f'reaction coordinate, if there is one, is treated as an ordinary hindered rotor.')
        return
    if not reaction.ts_species.rotors_dict:
        reaction.ts_species.determine_rotors(reaction=reaction)
    rxn_zone_atom_indices_1 = convert_list_index_0_to_1(rxn_zone_atom_indices)
    for key, rotor in reaction.ts_species.rotors_dict.items():
        if rotor['pivots'][0] in rxn_zone_atom_indices_1 and rotor['pivots'][1] in rxn_zone_atom_indices_1:
            rotor['success'] = False
            if 'pivTS' not in rotor['invalidation_reason']:
                rotor['invalidation_reason'] += 'Pivots participate in the TS reaction zone (code: pivTS). '
                logger.info(f"\nNot considering rotor {key} with pivots {rotor['pivots']} in TS {reaction.ts_species.label}\n")


def get_ts_reacting_bonds(reaction: ARCReaction,
                          ts_xyz: dict,
                          ) -> list[tuple[int, int]] | None:
    """
    Get the bonds that a reaction forms and breaks, as atom indices of a given TS geometry.
    Bonds that only change their order are not included.

    The bonds are taken from the recipe of the RMG family, applied to each set of equivalent reactant atoms,
    or from the atom map and the atoms equivalent to the mapped ones if the recipe gives no bonds.
    The indices of both sources refer to the concatenated reactants. If the TS has another element sequence,
    or if a reactant bond is longer than ``TS_STRETCHED_BOND_RATIO`` times its single bond length in it, the bonds are
    searched for in each of the orders given by ``get_reactant_orders_of_ts()``, and are only given if all of
    the orders in which they are found lead to the same TS bonds.

    Args:
        reaction (ARCReaction): The reaction of the TS.
        ts_xyz (dict): The TS coordinates.

    Returns:
        list[tuple[int, int]] | None: The formed and broken bonds, each a sorted tuple of 0-indexed atom indices
                                      in the atom order of ``ts_xyz``.
                                      ``None`` if they could not be determined with certainty for this TS geometry.
    """
    if not get_reactant_order_mismatch(reaction=reaction, symbols=list(ts_xyz['symbols'])) \
            and all(get_distance_ratio(ts_xyz, *bond) <= TS_STRETCHED_BOND_RATIO
                    for bond in reaction.get_bonds(r_bonds_only=True)[0]):
        return get_reacting_bonds_in_reactant_order(reaction=reaction, ts_xyz=ts_xyz)
    ts_bonds, get_sources = set(), cache(get_reacting_bond_sources)
    for order in get_reactant_orders_of_ts(reaction=reaction, ts_xyz=ts_xyz):
        bonds = get_reacting_bonds_in_reactant_order(reaction=reaction,
                                                     ts_xyz=order_xyz_by_atom_map(xyz=ts_xyz, atom_map=order),
                                                     get_sources=get_sources)
        if bonds is not None:
            ts_bonds.add(tuple(sorted(tuple(sorted((order[i], order[j]))) for i, j in bonds)))
    return list(ts_bonds.pop()) if len(ts_bonds) == 1 else None


def get_reactant_orders_of_ts(reaction: ARCReaction,
                              ts_xyz: dict,
                              ) -> list[list[int]]:
    """
    Get the ways to order the atoms of a TS geometry as the atoms of the concatenated reactants.

    A graph of the TS that has the connectivity of the reactants is searched for, regardless of bond orders. All pairs
    of atoms within ``MAX_INTACT_BOND_STRETCH`` times their single bond length are bonded in it. Each combination of
    the other pairs within ``TS_STRETCHED_BOND_RATIO`` that completes the number of reactant bonds between
    each two elements is tried.

    Hydrogen atoms on the same heavy atom are interchangeable, only one of their permutations is given.

    Args:
        reaction (ARCReaction): The reaction of the TS.
        ts_xyz (dict): The TS coordinates.

    Returns:
        list[list[int]]: The atom orders. Entry ``i`` of an order is the index in ``ts_xyz`` of reactant atom ``i``.
                         Empty if there are none, or if there are more than ``MAX_TS_ATOM_ORDERS`` orders or
                         ``MAX_TS_BOND_COMBINATIONS`` combinations.
    """
    reactants = reaction.get_reactants_and_products(return_copies=False)[0]
    if any(reactant.mol is None for reactant in reactants):
        return list()
    ts_symbols = ts_xyz['symbols']
    r_symbols = [atom.element.symbol for reactant in reactants for atom in reactant.mol.atoms]
    if Counter(ts_symbols) != Counter(r_symbols):
        return list()

    def get_elements(symbols: list[str] | tuple[str, ...], bond: tuple[int, int]) -> tuple[str, ...]:
        """Get the sorted elements of a pair of atoms."""
        return tuple(sorted(symbols[i] for i in bond))

    r_bonds = reaction.get_bonds(r_bonds_only=True)[0]
    ratios = {bond: get_distance_ratio(ts_xyz, *bond) for bond in combinations(range(len(ts_symbols)), 2)}
    intact_bonds = [bond for bond, ratio in ratios.items() if ratio <= MAX_INTACT_BOND_STRETCH]
    missing = Counter(get_elements(r_symbols, bond) for bond in r_bonds)
    missing.subtract(get_elements(ts_symbols, bond) for bond in intact_bonds)
    partial_bonds = {elements: list() for elements in missing}
    for bond, ratio in ratios.items():
        if MAX_INTACT_BOND_STRETCH < ratio <= TS_STRETCHED_BOND_RATIO and get_elements(ts_symbols, bond) in missing:
            partial_bonds[get_elements(ts_symbols, bond)].append(bond)
    if any(count < 0 for count in missing.values()) \
            or math.prod(math.comb(len(partial_bonds[elements]), count)
                         for elements, count in missing.items()) > MAX_TS_BOND_COMBINATIONS:
        return list()
    r_graph, orders = get_heavy_atom_graph(symbols=r_symbols, bonds=r_bonds), list()
    for added_bonds in product(*(combinations(partial_bonds[elements], count) for elements, count in missing.items())):
        ts_graph = get_heavy_atom_graph(symbols=ts_symbols, bonds=intact_bonds + list(chain(*added_bonds)))
        matcher = nx.isomorphism.GraphMatcher(
            r_graph, ts_graph, node_match=lambda r_node, ts_node: r_node['symbol'] == ts_node['symbol']
            and len(r_node['hydrogens']) == len(ts_node['hydrogens']))
        for mapping in matcher.isomorphisms_iter():
            if len(orders) == MAX_TS_ATOM_ORDERS:
                return list()
            order = [0] * len(r_symbols)
            for r_index, ts_index in mapping.items():
                order[r_index] = ts_index
                for r_hydrogen, ts_hydrogen in zip(r_graph.nodes[r_index]['hydrogens'],
                                                   ts_graph.nodes[ts_index]['hydrogens']):
                    order[r_hydrogen] = ts_hydrogen
            orders.append(order)
    return orders


def get_heavy_atom_graph(symbols: list[str] | tuple[str, ...],
                         bonds: list[tuple[int, int]],
                         ) -> nx.Graph:
    """
    Get a connectivity graph in which a hydrogen atom with a single bond, to a heavy atom, is listed on that atom.
    Other hydrogen atoms are nodes.

    Args:
        symbols (list[str] | tuple[str, ...]): The element symbols.
        bonds (list[tuple[int, int]]): The bonds, as 0-indexed atom indices.

    Returns:
        nx.Graph: The graph. Nodes are atom indices with a ``symbol`` and a list of their ``hydrogens``.
    """
    graph = nx.Graph()
    for i, symbol in enumerate(symbols):
        graph.add_node(i, symbol=symbol, hydrogens=list())
    graph.add_edges_from(bonds)
    parents = {i: next(iter(graph[i])) for i, symbol in enumerate(symbols) if symbol == 'H' and graph.degree[i] == 1}
    for i, parent in parents.items():
        if symbols[parent] != 'H':
            graph.nodes[parent]['hydrogens'].append(i)
            graph.remove_node(i)
    return graph


def get_reacting_bond_sources(reaction: ARCReaction,
                              ) -> tuple[list[tuple[list[tuple[int, int]], list[tuple[int, int]]]],
                                         list[list[int]]] | None:
    """
    Get the sets of bonds that a reaction may form and break, regardless of a TS geometry.

    Args:
        reaction (ARCReaction): The reaction.

    Returns:
        tuple[list[tuple[list[tuple[int, int]], list[tuple[int, int]]]], list[list[int]]] | None:
            The formed and broken bonds of each set of atoms that the recipe of the RMG family applies to, and an
            empty list. If the recipe gives no bonds, the formed and broken bonds of the atom map as a single set, and
            the lists of equivalent reactant atoms. ``None`` if the bonds could not be determined.
    """
    recipe_bonds = [bonds[:2] for bonds in (reaction.get_reactive_bonds_from_family(product_dict=product_dict)
                                            for product_dict in reaction.product_dicts or list()) if bonds is not None]
    if recipe_bonds:
        return recipe_bonds, list()
    formed_bonds, broken_bonds, failure = get_reaction_bonds(reaction)
    if failure:
        logger.debug(f'Could not find the reacting bonds of reaction {reaction}: {failure}')
        return None
    return [(formed_bonds, broken_bonds)], find_equivalent_atoms(reaction=reaction)[0]


def get_reacting_bonds_in_reactant_order(reaction: ARCReaction,
                                         ts_xyz: dict,
                                         get_sources: Callable = get_reacting_bond_sources,
                                         ) -> list[tuple[int, int]] | None:
    """
    Get the bonds that a reaction forms and breaks in a TS geometry that is in the atom order of the reactants.
    See ``get_ts_reacting_bonds()`` for the sources of the bonds.
    A set of bonds is only used if the TS geometry shows the same reaction:

    - The stretched reactant bonds are exactly the broken bonds. See ``get_stretched_reactant_bonds()``.
    - No other pair of atoms, except for two atoms bonded to the same atom, is partially bonded or is relatively
      closer than a formed or broken bond.
    - A formed or broken bond is relatively shorter than any other such pair, bonded to the same atom or not, that
      shares one of its atoms.
    - All of the formed and broken bonds are within ``TS_STRETCHED_BOND_RATIO`` times their single bond length.
      Therefore, no bonds are given for a loose TS with a longer formed or broken bond.

    Args:
        reaction (ARCReaction): The reaction of the TS.
        ts_xyz (dict): The TS coordinates, in the atom order of the reactants.
        get_sources (Callable, optional): The function that gives the bonds and the equivalent atoms of the reaction.
                                          See ``get_reacting_bond_sources()``.

    Returns:
        list[tuple[int, int]] | None: The formed and broken bonds, each a sorted tuple of 0-indexed atom indices.
                                      ``None`` if they could not be determined with certainty for this TS geometry.
    """
    symbols = ts_xyz['symbols']
    stretched_bonds = get_stretched_reactant_bonds(reaction=reaction, ts_xyz=ts_xyz)
    if stretched_bonds is None:
        return None
    reactant_bonds = set(reaction.get_bonds(r_bonds_only=True)[0])
    ratios = {(i, j): get_distance_ratio(ts_xyz, i, j)
              for i in range(len(symbols)) for j in range(i + 1, len(symbols))}
    close_pairs = {pair for pair, ratio in ratios.items()
                   if ratio <= TS_STRETCHED_BOND_RATIO and pair not in reactant_bonds}

    def fits_ts(formed: set[tuple[int, int]], broken: set[tuple[int, int]]) -> bool:
        """
        Check whether the TS geometry shows the given formed and broken bonds and no other ones.

        Args:
            formed (set[tuple[int, int]]): The formed bonds.
            broken (set[tuple[int, int]]): The broken bonds.

        Returns:
            bool: Whether the bonds agree with the TS geometry.
        """
        if not formed | broken or broken != stretched_bonds or not formed <= close_pairs \
                or any(ratios[bond] > TS_STRETCHED_BOND_RATIO for bond in broken):
            return False
        if any(ratios[pair] <= ratios[bond] for bond in formed | broken for pair in close_pairs - formed
               if set(pair) & set(bond)):
            return False
        neighbors = {i: set() for i in range(len(symbols))}
        for i, j in reactant_bonds | formed:
            neighbors[i].add(j)
            neighbors[j].add(i)
        longest = max(ratios[bond] for bond in formed | broken)
        return not any(ratios[(i, j)] <= max(longest, TS_PARTIAL_BOND_RATIO_H if 'H' in (symbols[i], symbols[j])
                                             else TS_PARTIAL_BOND_RATIO)
                       for i, j in close_pairs - formed if not neighbors[i] & neighbors[j])

    sources = get_sources(reaction)
    if sources is None:
        return None
    candidates, equivalent_atoms = sources
    if equivalent_atoms:
        formed_bonds, broken_bonds = candidates[0]
        nearby_atoms = set(chain(*formed_bonds, *broken_bonds, *close_pairs, *stretched_bonds))
        candidates = [bonds[:2] for bonds in get_eq_formed_and_broken_bonds(
            formed_bonds=formed_bonds, broken_bonds=broken_bonds, changed_bonds=list(),
            r_eq_atoms=[[atom for atom in atoms if atom in nearby_atoms] for atoms in equivalent_atoms])]
    fitting_bonds = {tuple(sorted(formed | broken)) for formed, broken
                     in ((set(tuple(sorted(bond)) for bond in formed), set(tuple(sorted(bond)) for bond in broken))
                         for formed, broken in candidates) if fits_ts(formed=formed, broken=broken)}
    return list(fitting_bonds.pop()) if len(fitting_bonds) == 1 else None


def get_stretched_reactant_bonds(reaction: ARCReaction,
                                 ts_xyz: dict,
                                 ) -> set[tuple[int, int]] | None:
    """
    Get the reactant bonds that are stretched in a TS geometry.

    The stretch of a bond is its length in the TS relative to its length in the reactant or to its single bond length,
    whichever gives the smaller stretch. The length in the reactant is only considered if the reactant has an optimized
    or an initial geometry, conformers are not used. A bond is stretched from ``MIN_BROKEN_BOND_STRETCH``
    and intact up to ``MAX_INTACT_BOND_STRETCH``.

    Args:
        reaction (ARCReaction): The reaction of the TS.
        ts_xyz (dict): The TS coordinates, in the atom order of the reactants.

    Returns:
        set[tuple[int, int]] | None: The stretched bonds, each a sorted tuple of 0-indexed atom indices.
                                     ``None`` if a bond is neither clearly stretched nor clearly intact, or if a
                                     reactant geometry does not agree with the bonds of the reactant.
    """
    references = list()
    for reactant in reaction.get_reactants_and_products(return_copies=False)[0]:
        references.extend([(reactant.final_xyz or reactant.initial_xyz, len(references))] * len(reactant.mol.atoms))
    stretched_bonds = set()
    for i, j in reaction.get_bonds(r_bonds_only=True)[0]:
        stretch = get_distance_ratio(ts_xyz, i, j)
        reactant_xyz, offset = references[i]
        if reactant_xyz:
            reference_ratio = get_distance_ratio(reactant_xyz, i - offset, j - offset)
            if reference_ratio > TS_STRETCHED_BOND_RATIO:
                return None
            stretch = min(stretch, stretch / reference_ratio)
        if stretch >= MIN_BROKEN_BOND_STRETCH:
            stretched_bonds.add((i, j))
        elif stretch > MAX_INTACT_BOND_STRETCH:
            return None
    return stretched_bonds


def get_rxn_zone_atom_indices(reaction: ARCReaction,
                              job: JobAdapter,
                              ) -> list[int]:
    """
    Get the reaction zone atom indices by parsing normal mode displacement.

    Args:
        reaction (ARCReaction): The respective reaction object instance.
        job (JobAdapter): The frequency job object instance.

    Returns:
        list[int]: The indices of the atoms participating in the reaction.
                   The indices are 0-indexed and sorted in an increasing order.
                   An empty list is returned when the output file yields no normal mode displacements,
                   since the reaction zone is derived from them alone.
    """
    parsed_modes = parser.get_normal_mode_displacement(log_file_path=job.local_path_to_output_file,
                                                       label=reaction.ts_species.label)
    if parsed_modes is None:
        return list()
    freqs, normal_mode_disp = parsed_modes
    normal_mode_disp_rms = get_rms_from_normal_mode_disp(normal_mode_disp, freqs, reaction=reaction)
    num_of_atoms = get_expected_num_atoms_with_largest_normal_mode_disp(normal_mode_disp_rms=normal_mode_disp_rms,
                                                                        ts_guesses=reaction.ts_species.ts_guesses,
                                                                        reaction=reaction) \
                   + round(reaction.ts_species.number_of_atoms ** 0.25)  # Peripheral atoms might get in the way
    indices = sorted(range(len(normal_mode_disp_rms)), key=lambda i: normal_mode_disp_rms[i], reverse=True)[:num_of_atoms]
    return indices


def get_rms_from_normal_mode_disp(normal_mode_disp: np.ndarray,
                                  freqs: np.ndarray,
                                  reaction: ARCReaction | None = None,
                                  ) -> list[float]:
    """
    Get the root mean squares of the normal mode displacements.
    Use atom mass weights if ``reaction`` is given.

    Args:
        normal_mode_disp (np.ndarray): The normal mode displacement array.
        freqs (np.ndarray): Entries are frequency values.
        reaction (ARCReaction): The respective reaction object instance.

    Returns:
        list[float]: The RMS of the normal mode displacements.
    """
    mode_index = get_index_of_abs_largest_neg_freq(freqs)
    nmd = normal_mode_disp[mode_index]
    masses = reaction.get_element_mass() if reaction is not None else [1] * len(nmd)
    rms = list()
    for i, entry in enumerate(nmd):
        rms.append(((entry[0] ** 2 + entry[1] ** 2 + entry[2] ** 2) ** 0.5) * masses[i] ** 0.55)
    return rms


def get_expected_num_atoms_with_largest_normal_mode_disp(normal_mode_disp_rms: list[float],
                                                         ts_guesses: list[TSGuess],
                                                         reaction: ARCReaction | None = None,
                                                         ) -> int:
    """
    Get the number of atoms that are expected to have the largest normal mode displacement for the TS
    (considering all families). This is a wrapper for ``get_rxn_normal_mode_disp_atom_number()``.
    It is theoretically possible that TSGuesses of the same species will belong to different families.

    Args:
        normal_mode_disp_rms (list[float]): The RMS of the normal mode displacements.
        ts_guesses (list[TSGuess]): The TSGuess objects of a TS species.
        reaction (ARCReaction): The respective reaction object instance.

    Returns:
        int: The number of atoms to consider that have a significant motions in the normal mode displacement.
    """
    num_of_atoms = reaction.get_number_of_atoms_in_reaction_zone() if reaction is not None else None
    if num_of_atoms is not None:
        return num_of_atoms
    families = list(set([tsg.family for tsg in ts_guesses]))
    num_of_atoms = max([get_rxn_normal_mode_disp_atom_number(rxn_family=family,
                                                             reaction=reaction,
                                                             rms_list=normal_mode_disp_rms,
                                                             )
                        for family in families])
    return num_of_atoms


def get_rxn_normal_mode_disp_atom_number(rxn_family: str | None = None,
                                         reaction: ARCReaction | None = None,
                                         rms_list: list[float] | None = None,
                                         ) -> int:
    """
    Get the number of atoms expected to have the largest normal mode displacement per family.
    If ``rms_list`` is given, also include atoms with an RMS value close to the lowest RMS still considered.

    Args:
        rxn_family (str, optional): The reaction family label.
        reaction (ARCReaction, optional): The reaction object instance.
        rms_list (list[float], optional): The root mean squares of the normal mode displacements.

    Raises:
        TypeError: If ``rms_list`` is not ``None`` and is either not a list or does not contain floats.

    Returns:
        int: The respective number of atoms.
    """
    if rxn_family is None and reaction is None:
        raise ValueError('Either `rxn_family` or `reaction` must be given.')
    default = 3
    if rms_list is not None \
            and (not isinstance(rms_list, list) or not all(isinstance(entry, float) for entry in rms_list)):
        raise TypeError(f'rms_list must be a non empty list, got {rms_list} of type {type(rms_list)}.')
    if reaction is not None and reaction.family is None:
        logger.warning(f'Cannot deduce a reaction family for {reaction}, assuming {default} atoms in the reaction zone.')
        return default
    content = read_yaml_file(os.path.join(ARC_PATH, 'data', 'rxn_normal_mode_disp.yml'))
    number_by_family = content.get(rxn_family or reaction.family, default)
    if rms_list is None or not len(rms_list):
        return number_by_family
    entry = None
    rms_list = rms_list.copy()
    for i in range(number_by_family):
        entry = max(rms_list)
        rms_list.pop(rms_list.index(entry))
    if entry is not None:
        for rms in rms_list:
            if (entry - rms) / entry < 0.12:
                number_by_family += 1
    return number_by_family


def check_irc_species_and_rxn(xyz_1: dict,
                              xyz_2: dict,
                              rxn: ARCReaction | None,
                              ):
    """
    Check that the two species that result from optimizing the outputs of two IRC runs
    correspond to the desired reactants and products of the corresponding reaction.

    Uses molecular graph isomorphism (including bond orders and resonance structures)
    when molecule perception succeeds for both endpoints. Falls back to distance-matrix-based
    bond-list comparison if perception fails for either endpoint or if the expected
    reactant/product ``Molecule`` objects are unavailable.

    Sets ``rxn.ts_species.ts_checks['IRC']`` to ``True`` if the endpoints match the reactants
    and products, to ``False`` only if a comparison was actually performed and the endpoints
    did not match, and leaves it as ``None`` (unknown) if no comparison could be performed
    (e.g., the expected connectivity of the reaction is unavailable). ``False`` means
    "checked and failed", never "could not check".

    A negative isomorphism result alone does not set ``False``: it is treated as inconclusive
    and the bond-list comparison decides. The verdict remains ``None`` if that comparison
    cannot be carried out.

    The bond-list comparison perceives bonds without assuming that an endpoint is a single
    connected molecule, so a dissociated fragment stays dissociated instead of being bonded
    to its nearest neighbour regardless of distance.

    Args:
        xyz_1 (dict): The coordinates of IRC species 1.
        xyz_2 (dict): The coordinates of IRC species 2.
        rxn (ARCReaction): The corresponding reaction object instance.
    """
    if rxn is None:
        return None
    rxn.ts_species.ts_checks['IRC'] = None
    xyz_1, xyz_2 = check_xyz_dict(xyz_1), check_xyz_dict(xyz_2)

    # Primary check: molecular graph isomorphism
    reactants, products = rxn.get_reactants_and_products(return_copies=True)
    r_mols = [r.mol for r in reactants]
    p_mols = [p.mol for p in products]

    if not any(m is None for m in r_mols + p_mols):
        charge = rxn.charge or 0
        frags_1 = _perceive_irc_fragments(xyz_1, charge=charge)
        frags_2 = _perceive_irc_fragments(xyz_2, charge=charge)
        if frags_1 is not None and frags_2 is not None:
            if (_match_fragments_to_species(frags_1, r_mols)
                    and _match_fragments_to_species(frags_2, p_mols)) \
                    or (_match_fragments_to_species(frags_1, p_mols)
                        and _match_fragments_to_species(frags_2, r_mols)):
                rxn.ts_species.ts_checks['IRC'] = True
                return
            logger.debug('IRC isomorphism check failed, falling back to bond-list comparison.')
        else:
            logger.debug('IRC molecule perception failed for one or both endpoints, '
                         'falling back to bond-list comparison.')

    # Fallback: bond-list connectivity comparison
    try:
        r_bonds, p_bonds = rxn.get_bonds()
    except Exception as e:
        logger.warning(f'Could not get the reaction bonds of {rxn} for the IRC fallback check, '
                       f'got:\n{e.__class__.__name__}: {e}\n'
                       f'The IRC check of {rxn.ts_species.label} is therefore left undetermined.')
        return
    dmat_1, dmat_2 = xyz_to_dmat(xyz_1), xyz_to_dmat(xyz_2)
    dmat_bonds_1 = get_bonds_from_dmat(dmat=dmat_1, elements=xyz_1['symbols'], n_fragments=0)
    dmat_bonds_2 = get_bonds_from_dmat(dmat=dmat_2, elements=xyz_2['symbols'], n_fragments=0)
    if _check_equal_bonds_list(dmat_bonds_1, r_bonds) and _check_equal_bonds_list(dmat_bonds_2, p_bonds) \
            or _check_equal_bonds_list(dmat_bonds_2, r_bonds) and _check_equal_bonds_list(dmat_bonds_1, p_bonds):
        rxn.ts_species.ts_checks['IRC'] = True
    else:
        rxn.ts_species.ts_checks['IRC'] = False


def _perceive_irc_fragments(xyz: dict,
                            charge: int = 0,
                            ) -> list[Molecule] | None:
    """
    Perceive individual molecular fragments from an IRC endpoint geometry.

    Detects connected components from the distance-matrix-based bond list,
    then perceives fragments as ``Molecule`` objects. For multi-fragment systems,
    charge distribution across fragments is handled by brute-force search over
    charge splits that sum to the total charge, preferring minimal total absolute charge.

    Args:
        xyz (dict): The Cartesian coordinates of the IRC endpoint.
        charge (int): The net charge of the full system.

    Returns:
        list[Molecule] | None: A list of perceived ``Molecule`` objects (one per fragment),
                                  or ``None`` if perception fails for any fragment.
    """
    symbols = xyz['symbols']
    coords = xyz['coords']
    n_atoms = len(symbols)

    dmat = xyz_to_dmat(xyz)
    # Pass n_fragments != 1 to skip the heavy-atom bridging heuristic in get_bonds_from_dmat.
    bonds = get_bonds_from_dmat(dmat=dmat, elements=symbols, n_fragments=0)

    adj = {i: set() for i in range(n_atoms)}
    for a, b in bonds:
        adj[a].add(b)
        adj[b].add(a)

    visited = set()
    fragment_indices = []
    for start in range(n_atoms):
        if start in visited:
            continue
        component = []
        stack = [start]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            component.append(node)
            for neighbor in adj[node]:
                if neighbor not in visited:
                    stack.append(neighbor)
        fragment_indices.append(sorted(component))

    n_frags = len(fragment_indices)
    frag_xyzs = []
    for frag_idx in fragment_indices:
        frag_symbols = tuple(symbols[i] for i in frag_idx)
        frag_coords = tuple(coords[i] for i in frag_idx)
        frag_xyzs.append(xyz_from_data(coords=frag_coords, symbols=frag_symbols))

    if n_frags == 1:
        mol = perceive_molecule_from_xyz(frag_xyzs[0], charge=charge, n_fragments=1)
        return [mol] if mol is not None else None

    # Prefer splits that minimize the total absolute charge (e.g., 0,0 over +1,-1).
    if n_frags > MAX_IRC_FRAGMENTS_FOR_CHARGE_SEARCH:
        return None
    max_abs_charge = max(2, abs(charge) + 1)
    charge_range = range(-max_abs_charge, max_abs_charge + 1)
    best_mols = None
    best_sep = float('inf')
    for charges in product(charge_range, repeat=n_frags):
        if sum(charges) != charge:
            continue
        sep = sum(abs(c) for c in charges)
        if sep >= best_sep:
            continue
        mols = []
        ok = True
        for frag_xyz, frag_charge in zip(frag_xyzs, charges):
            mol = perceive_molecule_from_xyz(frag_xyz, charge=frag_charge, n_fragments=1)
            if mol is None or mol.get_net_charge() != frag_charge:
                ok = False
                break
            mols.append(mol)
        if ok:
            best_mols, best_sep = mols, sep
            if sep == 0:
                break
    return best_mols


def _match_fragments_to_species(fragments: list[Molecule],
                                expected_mols: list[Molecule],
                                ) -> bool:
    """
    Check whether a list of perceived molecular fragments matches a list of expected species
    via graph isomorphism. Handles multi-species reactions (e.g., A + B) by finding a
    one-to-one matching between fragments and expected species using backtracking with pruning.

    Args:
        fragments (list[Molecule]): Perceived fragment molecules from an IRC endpoint.
        expected_mols (list[Molecule]): Expected species molecules from the reaction.

    Returns:
        bool: Whether a valid one-to-one isomorphic matching exists.
    """
    n = len(fragments)
    if n != len(expected_mols):
        return False
    if n == 0:
        return True
    frag_formulas = sorted(frag.get_formula() for frag in fragments)
    expected_formulas = sorted(mol.get_formula() for mol in expected_mols)
    if frag_formulas != expected_formulas:
        return False
    if n == 1:
        return check_isomorphism(fragments[0], expected_mols[0])
    iso_matrix = [[check_isomorphism(fragments[i], expected_mols[j]) for j in range(n)] for i in range(n)]
    used = [False] * n

    def _backtrack(i: int) -> bool:
        if i == n:
            return True
        for j in range(n):
            if not used[j] and iso_matrix[i][j]:
                used[j] = True
                if _backtrack(i + 1):
                    return True
                used[j] = False
        return False

    return _backtrack(0)


def _check_equal_bonds_list(bonds_1: list[tuple[int, int]],
                            bonds_2: list[tuple[int, int]],
                            ) -> bool:
    """
    Check whether two lists of bonds are equal.

    Args:
        bonds_1 (list[tuple[int, int]]): List 1 of bonds.
        bonds_2 (list[tuple[int, int]]): List 2 of bonds.

    Returns:
        bool: Whether the two lists of bonds are equal.
    """
    if len(bonds_1) != len(bonds_2):
        return False
    if all(bond in bonds_2 for bond in bonds_1):
        return True
    return False


def check_imaginary_frequencies(imaginary_freqs: list[float] | None) -> bool:
    """
    Check that the number of imaginary frequencies make sense.
    Theoretically, a TS should only have one "large" imaginary frequency,
    however additional imaginary frequency are allowed if they are very small in magnitude.
    This method does not consider the normal mode displacement check.

    Args:
        imaginary_freqs (list[float]): The imaginary frequencies of the TS guess after optimization.

    Returns:
        bool: Whether the imaginary frequencies make sense.
    """
    if imaginary_freqs is None:
        # Freqs haven't been calculated for this TS guess, do consider it as an optional candidate.
        return True
    if len(imaginary_freqs) == 0:
        return False
    if len(imaginary_freqs) == 1 \
            and LOWEST_MAJOR_TS_FREQ < abs(imaginary_freqs[0]) < HIGHEST_MAJOR_TS_FREQ:
        return True
    else:
        return len([im_freq for im_freq in imaginary_freqs if LOWEST_MAJOR_TS_FREQ < abs(im_freq) < HIGHEST_MAJOR_TS_FREQ]) == 1
