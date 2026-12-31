"""
This is the engine part of the atom mapping module.
Here, the core function for calculation the atom map are located.
Strategy:
    1) The wrapper function map_rxn is called by the driver.
    2) The wrapper calls the relevant functions, in order. The algorithm is specified on each of the functions.
    3) The atom map is returned to the driver.
"""

import math
import numpy as np
from collections import deque
from itertools import product
from typing import TYPE_CHECKING

from arc.common import extremum_list, get_angle_in_180_range, is_angle_linear, logger, signed_angular_diff
from arc.exceptions import AtomTypeError, ConformerError, InputError, SpeciesError, VectorsError
from arc.molecule import Molecule
from arc.molecule.resonance import generate_resonance_structures_safely
from arc.species import ARCSpecies
from arc.species.conformers import determine_chirality
from arc.species.converter import compare_confs, sort_xyz_using_indices, xyz_from_data
from arc.species.vectors import (apply_rodrigues_rotation, calculate_angle, calculate_dihedral_angle, get_angle,
                                 get_delta_angle, get_perpendicular_axes, get_vector, get_vector_length,
                                 unit_vector)
from arc.species.zmat import TOL_180

if TYPE_CHECKING:
    from arc.molecule.molecule import Atom
    from arc.reaction import ARCReaction

RESERVED_FINGERPRINT_KEYS = ['self', 'chirality', 'label']
RMSD_TIE_TOLERANCE = 1e-6


def map_two_species(spc_1: ARCSpecies | Molecule,
                    spc_2: ARCSpecies | Molecule,
                    map_type: str = 'list',
                    backend: str = 'ARC',
                    consider_chirality: bool = True,
                    inc_vals: int | None = None,
                    constraint: dict[int, int] | None = None,
                    verbose: bool = False,
                    ) -> list[int] | dict[int, int] | None:
    """
    Map the atoms in spc_1 to the atoms in spc_2.
    All indices are 0-indexed.
    If a dict type atom map is returned, it could conveniently be used to map ``spc_2`` -> ``spc_1`` by doing::
        ordered_spc1.atoms = [spc_2.atoms[atom_map[i]] for i in range(len(spc_2.atoms))]

    A ``ValueError`` is raised if the resulting map is not a permutation of the atoms of the two
    species.

    When several superimposable backbone candidates are identified, each is scored by the RMSD
    between the two backbone distance matrices, so candidates tie within ``RMSD_TIE_TOLERANCE``
    when the permutation leaves every backbone interatomic distance unchanged. That score covers
    the backbone only, so the tied candidates are further scored by the Kabsch RMSD of the full
    atom map each of them yields, and the last candidate that also ties on that displacement is
    used. Both the backbone map and the dihedral-corrected geometries of that same candidate are
    used to map the hydrogen atoms.

    Args:
        spc_1 (ARCSpecies | Molecule): Species 1.
        spc_2 (ARCSpecies | Molecule): Species 2.
        map_type (str, optional): Whether to return a 'list' or a 'dict' map type.
        backend (str, optional): Currently only ``ARC``'s method is implemented as the backend.
        consider_chirality (bool, optional): Whether to consider chirality when fingerprinting.
        inc_vals (int, optional): An optional integer by which all values in the atom map list will be incremented.
        constraint (dict[int, int], optional): Atom correspondences the map must satisfy, as ``spc_1`` index
                                               -> ``spc_2`` index. Lets a reaction family's labeled-atom
                                               assignment be honored while the candidates are still being
                                               chosen, rather than patched into the assembled map afterwards.
        verbose (bool, optional): Whether to use logging.

    Returns:
        list[int] | dict[int, int] | None:
            The atom map. By default, a list is returned.
            If the map is of ``list`` type, entry indices are atom indices of ``spc_1``, entry values are atom indices of ``spc_2``.
            If the map is of ``dict`` type, keys are atom indices of ``spc_1``, values are atom indices of ``spc_2``.
    """
    spc_1, spc_2 = get_arc_species(spc_1), get_arc_species(spc_2)
    if not check_species_before_mapping(spc_1, spc_2, verbose=verbose):
        if verbose:
            logger.warning(f'Could not map species {spc_1} and {spc_2}.')
        return None

    trivial_map = trivial_atom_map(spc_1, spc_2, map_type=map_type)
    if trivial_map is not None:
        return trivial_map

    if backend.lower() not in ['arc']:
        raise ValueError(f'The backend {backend} is not supported for 3DAM.')
    atom_map = None

    if backend.lower() == 'arc':
        candidates = identify_backbone_candidates(spc_1, spc_2, consider_chirality=consider_chirality,
                                                  constraint=constraint)
        if not candidates:
            return None
        candidates = filter_candidates_by_constraint(candidates=candidates,
                                                     constraint=constraint,
                                                     label=f'{spc_1.label} -> {spc_2.label}',
                                                     )
        rmsds, fixed_spcs = list(), list()
        for candidate in candidates:
            rmsd, fixed_spc_1, fixed_spc_2 = score_backbone_candidate(spc_1, spc_2, candidate)
            rmsds.append(rmsd)
            fixed_spcs.append((fixed_spc_1, fixed_spc_2))
        lowest_rmsd = min(rmsds)
        tied_indices = [i for i, rmsd in enumerate(rmsds) if rmsd - lowest_rmsd <= RMSD_TIE_TOLERANCE]
        atom_maps = dict()
        for i in tied_indices:
            atom_maps[i] = map_hydrogens(fixed_spcs[i][0], fixed_spcs[i][1], candidates[i])
            check_atom_map_is_a_permutation(atom_maps[i], spc_1, spc_2)
        if len(tied_indices) > 1:
            displacements = {i: fixed_spcs[i][0].kabsch(fixed_spcs[i][1],
                                                        [v for k, v in sorted(atom_maps[i].items(),
                                                                              key=lambda item: item[0])])
                             for i in tied_indices}
            lowest_displacement = min(displacements.values())
            tied_indices = [i for i in tied_indices
                            if displacements[i] - lowest_displacement <= RMSD_TIE_TOLERANCE]
        chosen_candidate_index = max(tied_indices)
        atom_map = atom_maps[chosen_candidate_index]
        if map_type == 'list':
            atom_map = [v for k, v in sorted(atom_map.items(), key=lambda item: item[0])]

    if inc_vals is not None:
        # Iterating a dict yields its keys, so the dict branch has to be explicit: incrementing keys would
        # return a map with a shifted domain instead of shifted values, silently violating map_type='dict'.
        if isinstance(atom_map, dict):
            atom_map = {key: value + inc_vals for key, value in atom_map.items()}
        else:
            atom_map = [value + inc_vals for value in atom_map]
    return atom_map


def map_two_species_all(spc_1: ARCSpecies | Molecule,
                        spc_2: ARCSpecies | Molecule,
                        map_type: str = 'list',
                        backend: str = 'ARC',
                        consider_chirality: bool = True,
                        inc_vals: int | None = None,
                        verbose: bool = False,
                        ) -> list[tuple[list[int] | dict[int, int], float]] | None:
    """
    Map the atoms in ``spc_1`` to the atoms in ``spc_2``, returning *every* superimposable candidate map
    rather than only the best-scoring one.

    This is the multiplicity-preserving counterpart of :func:`map_two_species`. Where ``map_two_species``
    collapses the candidate list produced by :func:`identify_superimposable_candidates` down to a single
    map (lowest backbone RMSD, ties broken by the all-atom Kabsch displacement and then by taking the last
    tied candidate), this function scores and returns all of them. It is intended for callers that need to
    enumerate distinct reaction channels, see ``arc.mapping.cluster``.

    Note that the first entry of the returned list is not necessarily the map returned by
    ``map_two_species``: entries are ordered by ascending backbone RMSD, whereas ``map_two_species``
    resolves a tie by choosing the *last* tied candidate.

    Candidates whose hydrogen mapping fails (a ``ValueError`` raised by :func:`map_hydrogens`, e.g. an
    H-count mismatch at a mapped heavy atom) are skipped rather than aborting the whole enumeration.

    Args:
        spc_1 (ARCSpecies | Molecule): Species 1.
        spc_2 (ARCSpecies | Molecule): Species 2.
        map_type (str, optional): Whether to return 'list' or 'dict' type maps.
        backend (str, optional): Currently only ``ARC``'s method is implemented as the backend.
        consider_chirality (bool, optional): Whether to consider chirality when fingerprinting.
        inc_vals (int, optional): An optional integer by which all values in the atom map lists will be incremented.
        verbose (bool, optional): Whether to use logging.

    Returns:
        list[tuple[list[int] | dict[int, int], float]] | None:
            Entries are ``(atom_map, backbone_rmsd)`` tuples ordered by ascending ``backbone_rmsd``.
            ``None`` if the two species could not be mapped at all.
    """
    spc_1, spc_2 = get_arc_species(spc_1), get_arc_species(spc_2)
    if not check_species_before_mapping(spc_1, spc_2, verbose=verbose):
        if verbose:
            logger.warning(f'Could not map species {spc_1} and {spc_2}.')
        return None

    trivial_map = trivial_atom_map(spc_1, spc_2, map_type=map_type)
    if trivial_map is not None:
        # A trivial map is unique by construction, so the enumeration holds exactly one entry.
        return [(trivial_map, 0.0)]

    if backend.lower() not in ['arc']:
        raise ValueError(f'The backend {backend} is not supported for 3DAM.')

    candidates = identify_backbone_candidates(spc_1, spc_2, consider_chirality=consider_chirality)
    if not candidates:
        return None

    scored: list[tuple[list[int] | dict[int, int], float]] = list()
    for candidate in candidates:
        rmsd, fixed_spc_1, fixed_spc_2 = score_backbone_candidate(spc_1, spc_2, candidate)
        try:
            atom_map = map_hydrogens(fixed_spc_1, fixed_spc_2, candidate)
            # A candidate that does not yield a permutation is discarded rather than raised on, since
            # unlike map_two_species this function is enumerating and other candidates may still be good.
            check_atom_map_is_a_permutation(atom_map, spc_1, spc_2)
        except ValueError as e:
            if verbose:
                logger.warning(f'Could not map hydrogens for a backbone candidate of '
                               f'{spc_1} and {spc_2}, skipping it. Got:\n{e}')
            continue
        if map_type == 'list':
            atom_map = [v for k, v in sorted(atom_map.items(), key=lambda item: item[0])]
            if inc_vals is not None:
                atom_map = [value + inc_vals for value in atom_map]
        elif inc_vals is not None:
            atom_map = {k: v + inc_vals for k, v in atom_map.items()}
        scored.append((atom_map, rmsd))
    if not scored:
        logger.warning(f'Could not map hydrogens for any backbone candidate of {spc_1} and {spc_2}.')
        return None
    scored.sort(key=lambda entry: entry[1])
    return scored


def trivial_atom_map(spc_1: ARCSpecies,
                     spc_2: ARCSpecies,
                     map_type: str = 'list',
                     ) -> list[int] | dict[int, int] | None:
    """
    Return the atom map for the trivial cases that do not require the fingerprint/DFS/RMSD pipeline:
    mono-atomic species, homonuclear diatomic species, and species in which every atom is a different element.

    Note: Historically these shortcuts returned directly from ``map_two_species`` before the ``inc_vals``
    increment was applied, so a trivial map is *not* incremented by ``inc_vals``. That behaviour is preserved
    here. ``inc_vals`` is only exercised by the test suite, it is not used anywhere in the production pipeline.

    Args:
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        map_type (str, optional): Whether to return a 'list' or a 'dict' map type.

    Returns:
        list[int] | dict[int, int] | None: The trivial atom map, or ``None`` if no shortcut applies.
    """
    # A shortcut for mono-atomic species.
    if spc_1.number_of_atoms == spc_2.number_of_atoms == 1:
        if map_type == 'dict':
            return {0: 0}
        return [0]

    # A shortcut for homonuclear diatomic species.
    if spc_1.number_of_atoms == spc_2.number_of_atoms == 2 \
            and len(set([atom.element.symbol for atom in spc_1.mol.atoms])) == 1:
        if map_type == 'dict':
            return {0: 0, 1: 1}
        return [0, 1]

    # A shortcut for species with all different elements:
    if len(set([atom.element.symbol for atom in spc_1.mol.atoms])) == spc_1.number_of_atoms:
        atom_map = {}
        for i, atom_1 in enumerate(spc_1.mol.atoms):
            for j, atom_2 in enumerate(spc_2.mol.atoms):
                if atom_1.element.symbol == atom_2.element.symbol:
                    atom_map[i] = j
                    break
        if map_type == 'list':
            atom_map = [v for k, v in sorted(atom_map.items(), key=lambda item: item[0])]
        return atom_map

    return None


def identify_backbone_candidates(spc_1: ARCSpecies,
                                 spc_2: ARCSpecies,
                                 consider_chirality: bool = True,
                                 constraint: dict[int, int] | None = None,
                                 ) -> list[dict[int, int]] | None:
    """
    Fingerprint both species and identify all superimposable heavy-atom backbone candidates.
    If no candidate is found, the search is retried with the opposite ``consider_chirality`` setting.

    Args:
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        consider_chirality (bool, optional): Whether to consider chirality when fingerprinting.
        constraint (dict[int, int], optional): Correspondences the candidates must contain, in species indices.

    Returns:
        list[dict[int, int]] | None: The backbone candidates, or ``None`` if none could be identified.
    """
    fingerprint_1 = fingerprint(spc_1, consider_chirality=consider_chirality)
    fingerprint_2 = fingerprint(spc_2, consider_chirality=consider_chirality)
    candidates = identify_superimposable_candidates(fingerprint_1, fingerprint_2, constraint=constraint)
    if candidates is None or len(candidates) == 0:
        consider_chirality = not consider_chirality
        fingerprint_1 = fingerprint(spc_1, consider_chirality=consider_chirality)
        fingerprint_2 = fingerprint(spc_2, consider_chirality=consider_chirality)
        candidates = identify_superimposable_candidates(fingerprint_1, fingerprint_2, constraint=constraint)
        if candidates is None or len(candidates) == 0:
            logger.warning(f'Could not identify superimposable candidates {spc_1} and {spc_2}.')
            return None
    return candidates


def filter_candidates_by_constraint(candidates: list[dict[int, int]],
                                    constraint: dict[int, int] | None,
                                    label: str = '',
                                    ) -> list[dict[int, int]]:
    """
    Keep only the backbone candidates that honor a required set of atom correspondences.

    A reaction family's labeled atoms fix part of the correspondence up front. Honoring that while the
    candidates are still being chosen keeps a symmetric species from being mapped onto an orientation the
    template then has to overrule in :func:`glue_maps`, which would transpose the labeled atoms without
    carrying their hydrogens along. Constraints on atoms outside the backbone (a labeled hydrogen, say)
    cannot be expressed here and are skipped.

    Args:
        candidates (list[dict[int, int]]): The superimposable backbone candidates.
        constraint (dict[int, int] | None): Required species-1 index -> species-2 index correspondences.
        label (str, optional): A label used for logging.

    Returns:
        list[dict[int, int]]: The candidates satisfying the constraint, or all of them if none does.
    """
    if not constraint or not candidates:
        return candidates
    backbone_constraint = {k: v for k, v in constraint.items() if any(k in c for c in candidates)}
    if not backbone_constraint:
        return candidates
    filtered = [c for c in candidates if all(c.get(k) == v for k, v in backbone_constraint.items())]
    if not filtered:
        # Falling back to the unconstrained list keeps this from turning a suboptimal map into no map at all.
        logger.debug(f'No superimposable candidate for {label} satisfies the template constraint '
                     f'{backbone_constraint}, using all {len(candidates)} candidates.')
        return candidates
    return filtered


def check_atom_map_is_a_permutation(atom_map: dict[int, int],
                                    spc_1: ARCSpecies,
                                    spc_2: ARCSpecies,
                                    ) -> None:
    """
    Verify that a mapped species pair yields a genuine permutation of both species' atoms.

    Args:
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        atom_map (dict[int, int]): The candidate atom map.

    Raises:
        ValueError: If the map does not cover every atom of both species exactly once.
    """
    if sorted(atom_map.keys()) != list(range(spc_1.number_of_atoms)) \
            or sorted(atom_map.values()) != list(range(spc_2.number_of_atoms)):
        raise ValueError(f'The atom map of {spc_1.label} and {spc_2.label} is not a permutation of their '
                         f'{spc_1.number_of_atoms} and {spc_2.number_of_atoms} atoms, '
                         f'got:\n{atom_map}')


def score_backbone_candidate(spc_1: ARCSpecies,
                             spc_2: ARCSpecies,
                             candidate: dict[int, int],
                             ) -> tuple[float, ARCSpecies, ARCSpecies]:
    """
    Score a single backbone candidate by the RMSD between the two dihedral-corrected backbone geometries.

    Args:
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        candidate (dict[int, int]): The candidate backbone map.

    Returns:
        tuple[float, ARCSpecies, ARCSpecies]:
            The backbone RMSD, and the two dihedral-corrected species this candidate implies.
    """
    fixed_spc_1, fixed_spc_2 = fix_dihedrals_by_backbone_mapping(spc_1, spc_2, backbone_map=candidate)
    backbone_1, backbone_2 = set(list(candidate.keys())), set(list(candidate.values()))
    xyz1, xyz2 = fixed_spc_1.get_xyz(), fixed_spc_2.get_xyz()
    xyz1 = xyz_from_data(coords=[xyz1['coords'][i] for i in range(fixed_spc_1.number_of_atoms) if i in backbone_1],
                         symbols=[xyz1['symbols'][i] for i in range(fixed_spc_1.number_of_atoms) if i in backbone_1],
                         isotopes=[xyz1['isotopes'][i] for i in range(fixed_spc_1.number_of_atoms) if i in backbone_1])
    xyz2 = xyz_from_data(coords=[xyz2['coords'][i] for i in range(fixed_spc_2.number_of_atoms) if i in backbone_2],
                         symbols=[xyz2['symbols'][i] for i in range(fixed_spc_2.number_of_atoms) if i in backbone_2],
                         isotopes=[xyz2['isotopes'][i] for i in range(fixed_spc_2.number_of_atoms) if i in backbone_2])
    no_gap_candidate = remove_gaps_from_values(candidate)
    xyz2 = sort_xyz_using_indices(xyz2, indices=[v for k, v in sorted(no_gap_candidate.items(),
                                                                     key=lambda item: item[0])])
    return compare_confs(xyz1=xyz1, xyz2=xyz2, rmsd_score=True), fixed_spc_1, fixed_spc_2


def get_arc_species(spc: ARCSpecies | Molecule) -> ARCSpecies:
    """
    Convert an object to an ARCSpecies object.

    Args:
        spc (ARCSpecies | Molecule): An input object.

    Returns:
        ARCSpecies: The corresponding ARCSpecies object.
    """
    if isinstance(spc, ARCSpecies):
        return spc
    if isinstance(spc, Molecule):
        return ARCSpecies(label='S', mol=spc)
    raise ValueError(f'Species entries may only be ARCSpecies or RMG Molecule.\nGot {spc} which is a {type(spc)}.')


def check_species_before_mapping(spc_1: ARCSpecies,
                                 spc_2: ARCSpecies,
                                 verbose: bool = False,
                                 ) -> bool:
    """
    Perform general checks before mapping two species.

    Args:
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        verbose (bool, optional): Whether to use logging.

    Returns:
        bool: ``True`` if all checks passed, ``False`` otherwise.
    """
    if spc_1.mol is None or spc_2.mol is None:
        return False
    if spc_1.mol.fingerprint != spc_2.mol.fingerprint:
        raise ValueError(f'The two species sent for mapping have different molecular formula. Got:\n{spc_1.mol.to_smiles()}\n{spc_2.mol.to_smiles()}')
    # Check number of atoms > 0.
    if spc_1.number_of_atoms == 0 or spc_2.number_of_atoms == 0:
        if verbose:
            logger.warning(f'The number of atoms must be larger than 0, '
                           f'got {spc_1.number_of_atoms} and {spc_2.number_of_atoms}.')
        return False
    # Check the same number of atoms.
    if spc_1.number_of_atoms != spc_2.number_of_atoms:
        if verbose:
            logger.warning(f'The number of atoms must be identical between the two species, '
                           f'got {spc_1.number_of_atoms} and {spc_2.number_of_atoms}.')
        return False
    # Check the same number of each element.
    element_dict_1, element_dict_2 = dict(), dict()
    for atom in spc_1.mol.vertices:
        element_dict_1[atom.element.symbol] = element_dict_1.get(atom.element.symbol, 0) + 1
    for atom in spc_2.mol.vertices:
        element_dict_2[atom.element.symbol] = element_dict_2.get(atom.element.symbol, 0) + 1
    for key, val in element_dict_1.items():
        if val != element_dict_2[key]:
            if verbose:
                logger.warning(f'The chemical formula of the two species is not identical, got the following elements:\n'
                               f'{element_dict_1}\n{element_dict_2}')
            return False
    # Check the same number of bonds between similar elements (ignore bond order).
    bonds_dict_1, bonds_dict_2 = get_bonds_dict(spc_1), get_bonds_dict(spc_2)
    for key, val in bonds_dict_1.items():
        if key not in bonds_dict_2.keys() or val != bonds_dict_2[key]:
            if verbose:
                logger.warning(f'The chemical bonds in the two species are not identical, got the following bonds:\n'
                               f'{bonds_dict_1}\n{bonds_dict_2}')
            return False
    # Check whether both species are cyclic.
    if spc_1.mol.is_cyclic() != spc_2.mol.is_cyclic():
        if verbose:
            logger.warning(f'Both species should be either linear or non-linear, got:\n'
                           f'linear = {spc_1.mol.is_linear()} and linear = {spc_2.mol.is_linear()}.')
        return False
    return True


def get_bonds_dict(spc: ARCSpecies) -> dict[str, int]:
    """
    Get a dictionary of bonds by elements in the species ignoring bond orders.

    Args:
        spc (ARCSpecies): The species to examine.

    Returns:
        dict[str, int]: Keys are 'A-B' strings of element symbols sorted alphabetically (e.g., 'C-H' or 'H-O'),
                        values are the number of such bonds (ignoring bond order).
    """
    bond_dict = dict()
    bonds = spc.mol.get_all_edges()
    for bond in bonds:
        key = '-'.join(sorted([bond.atom1.element.symbol, bond.atom2.element.symbol]))
        bond_dict[key] = bond_dict.get(key, 0) + 1
    return bond_dict


def fingerprint(spc: ARCSpecies,
                consider_chirality: bool = True
                ) -> dict[int, dict[str, str | list[int]]]:
    """
    Determine the species fingerprint.
    For any heavy atom in the ``spc`` its element (``self``) will be determined,
    the element types and numbers of adjacent atoms are determined,
    and any chirality information will be determined if relevant.

    Args:
        spc (ARCSpecies): The input species.
        consider_chirality (bool, optional): Whether to consider chirality when fingerprinting.

    Returns:
        dict[int, dict[str, list[int]]]: Keys are indices of heavy atoms, values are dicts. keys are element symbols,
                                         values are indices of adjacent atoms corresponding to this element.
    """
    fingerprint_dict = dict()
    chirality_dict = determine_chirality(conformers=[{'xyz': spc.get_xyz()}],
                                         label=spc.label,
                                         mol=spc.mol)[0]['chirality'] if consider_chirality else {}
    for i, atom_1 in enumerate(spc.mol.atoms):
        if atom_1.is_non_hydrogen():
            atom_fingerprint = {'self': atom_1.element.symbol}
            if consider_chirality:
                for key, val in chirality_dict.items():
                    if i in key:
                        atom_fingerprint['chirality'] = val
            for atom_2 in atom_1.edges.keys():
                if atom_2.element.symbol not in atom_fingerprint .keys():
                    atom_fingerprint[atom_2.element.symbol] = list()
                atom_fingerprint[atom_2.element.symbol] = sorted(atom_fingerprint[atom_2.element.symbol]
                                                                 + [spc.mol.atoms.index(atom_2)])
            fingerprint_dict[i] = atom_fingerprint
    return fingerprint_dict


def identify_superimposable_candidates(fingerprint_1: dict[int, dict[str, str | list[int]]],
                                       fingerprint_2: dict[int, dict[str, str | list[int]]],
                                       constraint: dict[int, int] | None = None,
                                       ) -> list[dict[int, int]]:
    """
    Identify candidate ordering of heavy atoms (only) that could potentially be superimposed.

    Args:
        fingerprint_1 (dict[int, dict[str, str | list[int]]]): Adjacent element dict for species 1.
        fingerprint_2 (dict[int, dict[str, str | list[int]]]): Adjacent element dict for species 2.
        constraint (dict[int, int], optional): Correspondences the candidates must contain. Enforced during the
                                               search and additionally used to re-anchor it, so that a compatible
                                               map the unconstrained enumeration cannot reach is still found.

    Returns:
        list[dict[int, int]]: Entries are superimposable candidate dicts. Keys are atom indices of heavy atoms
                              of species 1, values are potentially mapped atom indices of species 2.
    """
    if not fingerprint_1:
        return []
    key_1 = list(fingerprint_1.keys())[0]
    # Deduplicated inline rather than by a prune_identical_dicts() post-pass. The list is
    # deliberately not truncated: the number of distinct candidates is bounded by the
    # molecule's symmetry order (at most 6 across the aromatics, rings and cages tested),
    # and dropping the tail discards the best-RMSD map for symmetric species -- for jittered
    # benzene it lost the best candidate in half of the trials, by up to 0.04 A.
    candidates: list[dict[int, int]] = []
    for key_2 in fingerprint_2.keys():
        result = iterative_dfs(fingerprint_1, fingerprint_2, key_1, key_2, constraint=constraint)
        if result is not None and result not in candidates:
            candidates.append(result)
    if constraint:
        # One completion is returned per anchor image, so a constraint-compatible map reachable only by a
        # different branch choice is never generated -- benzene has 12 automorphisms but yields 6 candidates.
        # Re-anchoring on a constrained pair puts that correspondence in the seed instead of leaving it to
        # the search, which surfaces the compatible map when the unconstrained enumeration misses it.
        for c_1, c_2 in constraint.items():
            if c_1 not in fingerprint_1 or c_2 not in fingerprint_2:
                continue
            result = iterative_dfs(fingerprint_1, fingerprint_2, c_1, c_2, constraint=constraint)
            if result is not None and result not in candidates:
                candidates.append(result)
    return candidates


def are_adj_elements_in_agreement(fingerprint_1: dict[str, str | list[int]],
                                  fingerprint_2: dict[str, str | list[int]],
                                  ) -> bool:
    """
    Check whether two dictionaries representing adjacent elements are in agreement
    w.r.t. the type and number of adjacent elements.
    Also checks the identity of the parent ("self") element.

    Args:
          fingerprint_1 (dict[str, list[int]]): Adjacent elements dictionary 1.
          fingerprint_2 (dict[str, list[int]]): Adjacent elements dictionary 2.

    Returns:
        bool: ``True`` if the two dicts represent identical adjacent elements, ``False`` otherwise.
    """
    if len(fingerprint_1) != len(fingerprint_2):
        return False
    for token in RESERVED_FINGERPRINT_KEYS:
        if token in fingerprint_1 and token in fingerprint_2 and fingerprint_1[token] != fingerprint_2[token]:
            return False
    for key, val in fingerprint_1.items():
        if key not in RESERVED_FINGERPRINT_KEYS and (key not in fingerprint_2 or len(val) != len(fingerprint_2[key])):
            return False
    return True


def is_assignment_consistent(fingerprint_1: dict[int, dict[str, list[int]]],
                             fingerprint_2: dict[int, dict[str, list[int]]],
                             mapping: dict[int, int],
                             k_1: int,
                             k_2: int,
                             ) -> bool:
    """
    Check that mapping ``k_1`` onto ``k_2`` agrees with the correspondences already fixed.

    Every heavy-atom neighbour of ``k_1`` that is already mapped must land on a neighbour of ``k_2``,
    and the two atoms' adjacent elements must agree.

    Args:
        fingerprint_1 (dict[int, dict[str, list[int]]]): Adjacent elements dictionary 1 (graph 1).
        fingerprint_2 (dict[int, dict[str, list[int]]]): Adjacent elements dictionary 2 (graph 2).
        mapping (dict[int, int]): The correspondences fixed so far.
        k_1 (int): The graph 1 atom index being assigned.
        k_2 (int): The graph 2 atom index it would be assigned to.

    Returns:
        bool: Whether the assignment is consistent.
    """
    if not are_adj_elements_in_agreement(fingerprint_1[k_1], fingerprint_2[k_2]):
        return False
    for symbol in fingerprint_1[k_1].keys():
        if symbol in RESERVED_FINGERPRINT_KEYS + ['H']:
            continue
        for nbr_1 in fingerprint_1[k_1][symbol]:
            if nbr_1 in mapping and mapping[nbr_1] not in fingerprint_2[k_2].get(symbol, []):
                return False
    return True


def iterative_dfs(fingerprint_1: dict[int, dict[str, list[int]]],
                  fingerprint_2: dict[int, dict[str, list[int]]],
                  key_1: int,
                  key_2: int,
                  allow_first_key_pair_to_disagree: bool = False,
                  constraint: dict[int, int] | None = None,
                  ) -> dict[int, int] | None:
    """
    A depth first search (DFS) graph traversal algorithm to determine possible superimposable ordering of heavy atoms.
    Implemented as a backtracking search to guarantee correctness.

    Args:
        fingerprint_1 (dict[int, dict[str, list[int]]]): Adjacent elements dictionary 1 (graph 1).
        fingerprint_2 (dict[int, dict[str, list[int]]]): Adjacent elements dictionary 2 (graph 2).
        key_1 (int): The starting index for graph 1.
        key_2 (int): The starting index for graph 2.
        allow_first_key_pair_to_disagree (bool, optional): ``True`` to not enforce agreement between the fingerprint
                                                           of ``key_1`` and ``key_2``.
        constraint (dict[int, int], optional): Correspondences the mapping must contain. They are seeded into the
                                               mapping before the search starts and enforced at every step, so the
                                               backtracking returns a completion consistent with all of them rather
                                               than whichever completion it happens to reach first.

    Returns:
        dict[int, int] | None: ``None`` if this is an invalid superimposable candidate. Keys are atom indices of
                                  heavy atoms of species 1, values are potentially mapped atom indices of species 2.
    """
    keys_1 = list(fingerprint_1.keys())
    keys_2 = list(fingerprint_2.keys())
    if len(keys_1) != len(keys_2):
        return None

    if not allow_first_key_pair_to_disagree:
        if not are_adj_elements_in_agreement(fingerprint_1[key_1], fingerprint_2[key_2]):
            return None

    mapping = {key_1: key_2}
    mapped_2 = {key_2}
    constraint = constraint or dict()
    if constraint.get(key_1, key_2) != key_2:
        return None
    for c_1, c_2 in constraint.items():
        if c_1 in mapping:
            continue
        if c_2 in mapped_2:
            return None
        mapping[c_1] = c_2
        mapped_2.add(c_2)

    traversal_order = []
    visited = set()

    def dfs_order(k):
        visited.add(k)
        traversal_order.append(k)
        for symbol in fingerprint_1[k].keys():
            if symbol not in RESERVED_FINGERPRINT_KEYS + ['H']:
                for nbr in fingerprint_1[k][symbol]:
                    if nbr not in visited:
                        dfs_order(nbr)

    dfs_order(key_1)
    for k in keys_1:
        if k not in visited:
            dfs_order(k)

    def backtrack(idx_1):
        if idx_1 == len(traversal_order):
            return True
        k1 = traversal_order[idx_1]
        if k1 in mapping:
            # Seeded by the constraint: its value is fixed, but it still has to hold up as a mapping.
            if not is_assignment_consistent(fingerprint_1, fingerprint_2, mapping, k1, mapping[k1]):
                return False
            return backtrack(idx_1 + 1)
        for k2 in keys_2:
            if k2 in mapped_2:
                continue
            if constraint.get(k1, k2) != k2:
                continue
            if not are_adj_elements_in_agreement(fingerprint_1[k1], fingerprint_2[k2]):
                continue
            if not is_assignment_consistent(fingerprint_1, fingerprint_2, mapping, k1, k2):
                continue
            mapping[k1] = k2
            mapped_2.add(k2)
            if backtrack(idx_1 + 1):
                return True
            del mapping[k1]
            mapped_2.remove(k2)
        return False

    if backtrack(1):
        return mapping
    return None


def remove_gaps_from_values(data: dict[int, int]) -> dict[int, int]:
    """
    Return a dictionary of integer keys and values with consecutive values starting at 0.

    Args:
        data (dict[int, int]): A dictionary of integers as keys and values.

    Returns:
        dict[int, int]: A dictionary of integers as keys and values with consecutive values starting at 0.
    """
    new_data = dict()
    val = 0
    for key, _ in sorted(data.items(), key=lambda item: item[1]):
        new_data[key] = val
        val += 1
    return new_data


def _build_adj(mol: Molecule) -> tuple:
    """Build adjacency as tuple-of-tuples[int] from mol, 0-indexed. O(N+E)."""
    atom_to_idx = {atom: i for i, atom in enumerate(mol.atoms)}
    return tuple(tuple(atom_to_idx[nb] for nb in atom.edges) for atom in mol.atoms)


def _downstream_atoms_adj(adj: tuple, pivot_i: int, pivot_j: int) -> list[int]:
    """
    BFS from pivot_j without crossing to pivot_i, using pre-built adjacency.
    Returns all atom indices reachable from pivot_j when the pivot_i–pivot_j bond is cut.

    Returns an empty list if the pivot_i–pivot_j bond lies in a ring, since cutting a ring
    bond leaves the graph connected: the BFS wraps around and reaches everything except
    pivot_i itself, and rotating that set about the pivot axis would tear the ring apart.
    Rotor torsions never contain ring bonds (``find_internal_rotors`` filters on
    ``not mol.is_bond_in_cycle(bond)``), so this is a guard for direct callers.
    """
    visited = {pivot_i}
    queue = deque([pivot_j])
    downstream = []
    while queue:
        atom = queue.popleft()
        if atom in visited:
            continue
        visited.add(atom)
        downstream.append(atom)
        for nb in adj[atom]:
            if nb not in visited:
                queue.append(nb)
    if any(nb in visited for nb in adj[pivot_i] if nb != pivot_j):
        return []  # the pivot bond is in a ring, there is no well-defined downstream group
    return downstream


def _build_torsion_pairs(spc_1: ARCSpecies,
                          spc_2: ARCSpecies,
                          backbone_map: dict[int, int],
                          ) -> list[tuple[list[int], list[int]]]:
    """
    Pre-compute torsion pairs (torsion_1, torsion_2) for use in the fast inner loop.
    Filters out terminal torsions (where first or last atom is hydrogen in spc_1).
    Returns list of (torsion_1_0idx, torsion_2_0idx) tuples.
    """
    pairs = []
    if not spc_1.rotors_dict or not spc_2.rotors_dict:
        return pairs
    if spc_1.mol is None or spc_2.mol is None:
        return pairs
    for rotor_dict_1 in spc_1.rotors_dict.values():
        torsion_1 = rotor_dict_1['torsion']
        if not (spc_1.mol.atoms[torsion_1[0]].is_non_hydrogen()
                and spc_1.mol.atoms[torsion_1[3]].is_non_hydrogen()):
            continue
        pi, pj = torsion_1[1], torsion_1[2]
        if pi not in backbone_map or pj not in backbone_map:
            continue
        mapped_pi, mapped_pj = backbone_map[pi], backbone_map[pj]
        for rotor_dict_2 in spc_2.rotors_dict.values():
            t2 = rotor_dict_2['torsion']
            if (t2[1] == mapped_pi and t2[2] == mapped_pj) or \
               (t2[2] == mapped_pi and t2[1] == mapped_pj):
                pairs.append((torsion_1, t2))
                break
    return pairs


def _dihedral_deviation(coords_1: list, coords_2: list,
                         torsion_pairs: list[tuple[list[int], list[int]]]) -> float:
    """Sum of absolute dihedral differences (degrees) over all torsion pairs."""
    total = 0.0
    for t1, t2 in torsion_pairs:
        a1 = calculate_dihedral_angle(coords=coords_1, torsion=t1, units='degs')
        a2 = calculate_dihedral_angle(coords=coords_2, torsion=t2, units='degs')
        if a1 is not None and a2 is not None:
            total += abs(get_delta_angle(a1, a2))
    return total


def fix_dihedrals_by_backbone_mapping(spc_1: ARCSpecies,
                                      spc_2: ARCSpecies,
                                      backbone_map: dict[int, int],
                                      ) -> tuple[ARCSpecies, ARCSpecies]:
    """
    Fix the dihedral angles of two mapped species to align them.

    Args:
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        backbone_map (dict[int, int]): The backbone map.

    Returns:
        tuple[ARCSpecies, ARCSpecies]: The corresponding species with aligned dihedral angles.
    """
    if not spc_1.rotors_dict or not spc_2.rotors_dict:
        spc_1.determine_rotors()
        spc_2.determine_rotors()

    torsion_pairs = _build_torsion_pairs(spc_1, spc_2, backbone_map)
    if not torsion_pairs:
        # No backbone torsions to align — return cheap copies without the full ARCSpecies copy overhead.
        spc_1_copy, spc_2_copy = spc_1.copy(), spc_2.copy()
        return spc_1_copy, spc_2_copy

    # Pre-build adjacency once (O(N), microseconds)
    adj_1 = _build_adj(spc_1.mol)
    adj_2 = _build_adj(spc_2.mol)

    xyz_1 = spc_1.get_xyz()
    xyz_2 = spc_2.get_xyz()
    if xyz_1 is None or xyz_2 is None:
        spc_1_copy, spc_2_copy = spc_1.copy(), spc_2.copy()
        return spc_1_copy, spc_2_copy
    coords_1 = list(xyz_1['coords'])
    coords_2 = list(xyz_2['coords'])

    # Cache downstream sets to avoid BFS per iteration
    ds_cache_1: dict[tuple, list] = {}
    ds_cache_2: dict[tuple, list] = {}

    _MAX_ITER = 50
    prev_dev = _dihedral_deviation(coords_1, coords_2, torsion_pairs)
    for _iter in range(_MAX_ITER):
        for t1, t2 in torsion_pairs:
            a1 = calculate_dihedral_angle(coords=coords_1, torsion=t1, units='degs')
            a2 = calculate_dihedral_angle(coords=coords_2, torsion=t2, units='degs')
            if a1 is None or a2 is None:
                continue
            # Circular midpoint: rotate each species half-way *along the shorter arc*.
            # A plain 0.5 * (a1 + a2) is wrong across the 0/360 wrap (350 and 10 would
            # average to 180 instead of 0), which rotates both torsions the wrong way.
            # Note: signed_angular_diff() is not used here because it rounds to 2 decimals,
            # which would quantize every rotation to 0.01 deg and accumulate over iterations.
            half = 0.5 * get_angle_in_180_range(a2 - a1, round_to=None)

            # Rodrigues on coords_1
            delta = math.radians(half)
            pi, pj = t1[1], t1[2]
            key1 = (pi, pj)
            if key1 not in ds_cache_1:
                ds_cache_1[key1] = _downstream_atoms_adj(adj_1, pi, pj)
            pi_c = coords_1[pi]; pj_c = coords_1[pj]
            dx = pj_c[0]-pi_c[0]; dy = pj_c[1]-pi_c[1]; dz = pj_c[2]-pi_c[2]
            bl = math.sqrt(dx*dx+dy*dy+dz*dz)
            if bl > 1e-8:
                inv = 1.0/bl
                apply_rodrigues_rotation(coords_1, pi_c, (dx*inv, dy*inv, dz*inv), delta, ds_cache_1[key1])

            # Rodrigues on coords_2 (meets coords_1 at the midpoint from the other side)
            delta2 = math.radians(-half)
            pi2, pj2 = t2[1], t2[2]
            key2 = (pi2, pj2)
            if key2 not in ds_cache_2:
                ds_cache_2[key2] = _downstream_atoms_adj(adj_2, pi2, pj2)
            pi2_c = coords_2[pi2]; pj2_c = coords_2[pj2]
            dx2 = pj2_c[0]-pi2_c[0]; dy2 = pj2_c[1]-pi2_c[1]; dz2 = pj2_c[2]-pi2_c[2]
            bl2 = math.sqrt(dx2*dx2+dy2*dy2+dz2*dz2)
            if bl2 > 1e-8:
                inv2 = 1.0/bl2
                apply_rodrigues_rotation(coords_2, pi2_c, (dx2*inv2, dy2*inv2, dz2*inv2), delta2, ds_cache_2[key2])

        curr_dev = _dihedral_deviation(coords_1, coords_2, torsion_pairs)
        if curr_dev >= prev_dev - 1.0:
            break
        prev_dev = curr_dev

    # Build output ARCSpecies ONCE at the very end (one spc.copy() each)
    spc_1_copy, spc_2_copy = spc_1.copy(), spc_2.copy()
    spc_1_copy.initial_xyz = {**xyz_1, 'coords': tuple(coords_1)}
    spc_1_copy.final_xyz = spc_1_copy.initial_xyz
    spc_2_copy.initial_xyz = {**xyz_2, 'coords': tuple(coords_2)}
    spc_2_copy.final_xyz = spc_2_copy.initial_xyz
    return spc_1_copy, spc_2_copy


def get_backbone_dihedral_deviation_score(spc_1: ARCSpecies,
                                          spc_2: ARCSpecies,
                                          backbone_map: dict[int, int],
                                          torsions: list[dict[str, float | list[int]]] | None = None
                                          ) -> float:
    """
    Determine a deviation score for dihedral angles of torsions.
    We don't consider here "terminal" torsions, just pure backbone torsions.

    Args:
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        backbone_map (dict[int, int]): The backbone map.
        torsions (list[dict[str, float | list[int]]] | None, optional): The backbone dihedral angles.

    Returns:
        Float: The dihedral deviation score.
    """
    torsions = torsions or get_backbone_dihedral_angles(spc_1, spc_2, backbone_map)
    return sum([abs(torsion_dict['angle 1'] - torsion_dict['angle 2']) for torsion_dict in torsions])


def get_backbone_dihedral_angles(spc_1: ARCSpecies,
                                 spc_2: ARCSpecies,
                                 backbone_map: dict[int, int],
                                 ) -> list[dict[str, float | list[int]]]:
    """
    Determine the dihedral angles of the backbone torsions of two backbone mapped species.
    The output has the following format::

        torsions = [{'torsion 1': [0, 1, 2, 3],  # The first torsion in terms of species 1's indices.
                     'torsion 2': [5, 7, 2, 4],  # The first torsion in terms of species 2's indices.
                     'angle 1': 60.0,  # The corresponding dihedral angle to 'torsion 1'.
                     'angle 2': 125.1,  # The corresponding dihedral angle to 'torsion 2'.
                    },
                    {}, ...  # The second torsion, and so on.
                   ]

    Args:
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        backbone_map (dict[int, int]): The backbone map.

    Returns:
        list[dict[str, float | list[int]]]: The corresponding species with aligned dihedral angles.
    """
    torsions = list()
    if not spc_1.rotors_dict or not spc_2.rotors_dict:
        spc_1.determine_rotors()
        spc_2.determine_rotors()
    if spc_1.rotors_dict is not None and spc_2.rotors_dict is not None:
        for rotor_dict_1 in spc_1.rotors_dict.values():
            torsion_1 = rotor_dict_1['torsion']
            if spc_1.mol.atoms[torsion_1[0]].is_non_hydrogen() \
                    and spc_1.mol.atoms[torsion_1[3]].is_non_hydrogen():
                # This is not a "terminal" torsion.
                torsion_2 = [backbone_map[t_1] for t_1 in torsion_1]
                # Skip torsions that span a linear segment (e.g. a cumulene/ketene O=C=C backbone):
                # their dihedral is geometrically undefined and ARCSpecies.set_dihedral() no-ops on them,
                # so feeding them into the backbone-alignment loop only generates repeated log noise.
                if is_torsion_linear(spc_1.get_xyz(), torsion_1) or is_torsion_linear(spc_2.get_xyz(), torsion_2):
                    continue
                for rotor_dict_2 in spc_2.rotors_dict.values():
                    if all(pivot_2 in [torsion_2[1], torsion_2[2]]
                           for pivot_2 in [rotor_dict_2['torsion'][1], rotor_dict_2['torsion'][2]]):
                        torsions.append({'torsion 1': torsion_1,
                                         'torsion 2': torsion_2,
                                         'angle 1': calculate_dihedral_angle(coords=spc_1.get_xyz(), torsion=torsion_1),
                                         'angle 2': calculate_dihedral_angle(coords=spc_2.get_xyz(), torsion=torsion_2)})
    return torsions


def is_torsion_linear(xyz: dict,
                      torsion: list[int],
                      ) -> bool:
    """
    Determine whether a torsion spans a linear segment (a ~180 degree angle over either of its
    two constituent atom triplets), in which case its dihedral angle is geometrically undefined.
    This mirrors the guard in ``ARCSpecies.set_dihedral()``.

    Args:
        xyz (dict): The 3D coordinates.
        torsion (list[int]): The 0-indexed torsion atom indices.

    Returns:
        bool: Whether the torsion contains a linear segment.
    """
    return is_angle_linear(calculate_angle(coords=xyz, atoms=torsion[:3], index=0)) \
        or is_angle_linear(calculate_angle(coords=xyz, atoms=torsion[1:], index=0))


def map_lists(list_1: list[float],
              list_2: list[float],
              ) -> dict[int, int]:
    """
    Map two lists with equal lengths of floats by proximity of entries.
    Assuming no two entries in a list are identical.
    Note: values are treated as cyclic in a 0-360 range (i.e., 1 is closer to 259 than to 5)!

    Args:
        list_1 (list[float]): List 1.
        list_2 (list[float]): List 2.

    Returns:
        dict[int, int]: The lists map. Keys correspond to entry indices in ``list_1``,
                        Values correspond to respective entry indices in ``list_2``.
    """
    if len(list_1) != len(list_2):
        raise ValueError(f'Lists must be of the same length, got:\n{list_1}\n{list_2}\n'
                         f'with lengths {len(list_1)} and {len(list_2)}.')
    list_map = dict()
    dict_1, dict_2 = {k: True for k in list_1}, {k: True for k in list_2}
    while any(dict_1.values()):
        min_1_index = list_1.index(min([k for k, v in dict_1.items() if v]))
        angle_deltas = [get_delta_angle(list_1[min_1_index], angle_2) if dict_2[angle_2] else None for angle_2 in list_2]
        min_2_index = angle_deltas.index(extremum_list(angle_deltas, return_min=True))
        dict_1[list_1[min_1_index]], dict_2[list_2[min_2_index]] = False, False
        list_map[min_1_index] = min_2_index
    return list_map


def _find_hydrogen_neighbors(heavy_index: int, atoms: list[Atom]) -> list[int]:
    """
    Return the indices of all hydrogen atoms bonded to the specified heavy atom.

    Args:
        heavy_index (int): Index of the heavy atom in the atoms list.
        atoms (list[Atom]): List of Atom objects comprising the molecule.

    Returns:
        list[int]: Sorted list of indices of hydrogen atoms bonded to the heavy atom.

    Raises:
        IndexError: If heavy_index is out of range.
    """
    if heavy_index < 0 or heavy_index >= len(atoms):
        raise IndexError(f"heavy_index {heavy_index} is out of range for atoms list of length {len(atoms)}")
    heavy = atoms[heavy_index]
    neighbors = [i for i, atom in enumerate(atoms) if atom.is_hydrogen() and heavy in atom.bonds]
    return sorted(neighbors)


def _find_preferably_heavy_neighbor(heavy_index: int,
                                    spc: ARCSpecies,
                                    partial_atom_map: dict[int, int] | None = None,
                                    exclude_index: int | None = None,
                                    ) -> int | None:
    """
    Return the indices of a non-hydrogen atoms bonded to the specified heavy atom.
    If no heavy atom neighbors are found, it will return a hydrogen neighbor.
    Anyway, the returned atom is verified to be in the partial_atom_map.

    Args:
        heavy_index (int): Index of the heavy atom in the atoms list.
        spc (ARCSpecies): ARCSpecies object containing the molecule.
        exclude_index (int | None): Index of an atom to exclude from the result.
        partial_atom_map (dict[int, int] | None): A mapping of atom indices to indices in the product species.

    Returns:
        int | None: An integer atom index, or None if no neighbor qualifies.

    Raises:
        IndexError: If heavy_index is out of range.
    """
    atoms = spc.mol.atoms
    if heavy_index < 0 or heavy_index >= len(atoms):
        raise IndexError(f"heavy_index {heavy_index} is out of range for atoms list of length {len(atoms)}")
    partial_atom_map = partial_atom_map or {}

    # 1) Try rotors_dict first
    if spc.rotors_dict:
        for rotor_dict in spc.rotors_dict.values():
            if heavy_index == rotor_dict['torsion'][1] and exclude_index != rotor_dict['torsion'][2]:
                return rotor_dict['torsion'][2]
            elif heavy_index == rotor_dict['torsion'][2] and exclude_index != rotor_dict['torsion'][1]:
                return rotor_dict['torsion'][1]

    # 2) Fall back to any non-H neighbor
    neighbors = [i for i, atom in enumerate(atoms) if not atom.is_hydrogen()
                 and atoms[heavy_index] in atom.bonds and i != exclude_index]
    if not neighbors:
        # 3) If no non-H neighbors, try to find a hydrogen neighbor
        neighbors = [i for i, atom in enumerate(atoms) if atom.is_hydrogen()
                     and atoms[heavy_index] in atom.bonds and i != exclude_index and i in partial_atom_map]
    if len(neighbors):
        for neighbor in neighbors:
            if neighbor in partial_atom_map:
                return neighbor
    return None


def _anchors_define_a_plane(center_index: int,
                            anchor_1_index: int,
                            anchor_2_index: int,
                            coords: list[tuple[float, float, float]],
                            ) -> bool:
    """
    Check whether two anchors span a well-defined plane through a central atom.

    The A-X-B angle must not be linear within ``TOL_180``, and the pair must additionally pass
    the cross-product test that ``_construct_local_axes`` applies internally, so an anchor pair
    accepted here can never make ``_construct_local_axes`` raise.

    Args:
        center_index (int): Index of the central atom X.
        anchor_1_index (int): Index of the primary anchor A.
        anchor_2_index (int): Index of the secondary anchor B.
        coords (list[tuple[float, float, float]]): 3D coordinates for all atoms.

    Returns: bool
        Whether the X->A and X->B vectors are both non-degenerate and span a plane.
        ``False`` is returned if any index is ``None``, negative, or out of range for ``coords``.
    """
    if center_index is None or anchor_1_index is None or anchor_2_index is None:
        return False
    if any(index < 0 or index >= len(coords) for index in [center_index, anchor_1_index, anchor_2_index]):
        return False
    if anchor_1_index == anchor_2_index or center_index in [anchor_1_index, anchor_2_index]:
        return False
    xyz = {'coords': coords}
    v_xa = get_vector(pivot=center_index, anchor=anchor_1_index, xyz=xyz)
    v_xb = get_vector(pivot=center_index, anchor=anchor_2_index, xyz=xyz)
    if get_vector_length(v_xa) < 1e-8 or get_vector_length(v_xb) < 1e-8:
        return False
    if is_angle_linear(get_angle(v1=v_xa, v2=v_xb, units='degs'), tolerance=TOL_180):
        return False
    return bool(get_vector_length(np.cross(unit_vector(v_xa), v_xb)) >= 1e-8)


def _select_ch3_anchors(heavy_index: int,
                        spc: ARCSpecies,
                        backbone_map: dict[int, int],
                        ) -> tuple[int | None, int | None]:
    """
    Select two anchors A and B for a XH3 center X (usually X is C) so that:
      - A is the mapped heavy neighbor (X → A)
      - B is a second anchor forming a non-linear angle B-X-A

    Candidates for B are considered in the following priority order, and the first candidate
    that spans a plane with the X→A axis, as judged by ``_anchors_define_a_plane``, is returned:
      1) The preferably-heavy neighbor of A other than X.
      2) Any other neighbor of A other than X.
      3) Any atom bonded to X other than A, i.e., one of the XH3 hydrogens.

    A returned anchor pair can never make ``_construct_local_axes`` raise. A molecule with a
    linear heavy-atom skeleton (e.g., propyne) resolves to a tier-3 anchor, in which case the
    azimuthal phase of the resulting local frame is undetermined while the azimuthal cyclic
    order of the three hydrogens about the X→A axis is retained.

    Args:
        heavy_index: index of the XH3 carbon in spc.mol.atoms
        spc: ARCSpecies with rotors_dict and xyz
        backbone_map: heavy-atom map X→X' in product

    Returns:
        Tuple(A_index, B_index), or (None, None) if no valid anchors could be found.
    """
    A_index = _find_preferably_heavy_neighbor(heavy_index=heavy_index, spc=spc, partial_atom_map=backbone_map)
    if A_index is None:
        return None, None
    xyz = spc.get_xyz()
    if xyz is None:
        return None, None
    coords = xyz['coords']
    candidates = list()
    preferred = _find_preferably_heavy_neighbor(heavy_index=A_index, spc=spc,
                                                partial_atom_map=backbone_map, exclude_index=heavy_index)
    if preferred is not None:
        candidates.append(preferred)
    for atom in spc.mol.atoms[A_index].edges:
        atom_index = spc.mol.atoms.index(atom)
        if atom_index != heavy_index:
            candidates.append(atom_index)
    own_neighbors = set()
    for atom in spc.mol.atoms[heavy_index].edges:
        atom_index = spc.mol.atoms.index(atom)
        if atom_index != A_index:
            candidates.append(atom_index)
            own_neighbors.add(atom_index)
    seen = set()
    for B_index in candidates:
        if B_index in seen:
            continue
        seen.add(B_index)
        if _anchors_define_a_plane(center_index=heavy_index, anchor_1_index=A_index,
                                   anchor_2_index=B_index, coords=coords):
            if B_index in own_neighbors:
                logger.debug(f'Anchoring the XH3 center {heavy_index} of {spc.label} on its own hydrogen '
                             f'{B_index}, the azimuthal phase of this XH3 group is undetermined.')
            return A_index, B_index
    return None, None


def _construct_local_axes(center_idx: int,
                          anchor1_idx: int,
                          anchor2_idx: int,
                          coords: list[tuple[float, float, float]]
                          ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """
    Construct a right-handed local coordinate frame at a central atom C.

    The x-axis is defined along the vector from C to anchor1 (A).
    The y-axis lies in the plane defined by atoms (B, C, A), orthogonal to x.
    The z-axis is orthonormal to the plane (x × y).

    Args:
        center_idx (int): Index of the central atom C.
        anchor1_idx (int): Index of the primary anchor A.
        anchor2_idx (int): Index of the secondary anchor B.
        coords (list[tuple[float, float, float]]): List of 3D coordinates for all atoms.

    Returns: tuple[np.ndarray, np.ndarray, np.ndarray] | None
        Tuple of three numpy arrays (e_x, e_y, e_z), each shape (3,), forming an orthonormal basis.

    Raises:
        ValueError: if any two anchor vectors are co-linear or zero-length.
    """
    if center_idx is None or anchor1_idx is None or anchor2_idx is None:
        return None, None, None
    # Convert to numpy arrays
    c = np.array(coords[center_idx], dtype=float)
    a = np.array(coords[anchor1_idx], dtype=float)
    b = np.array(coords[anchor2_idx], dtype=float)

    # Primary axis: C->A
    v_ca = a - c
    norm_ca = np.linalg.norm(v_ca)
    if norm_ca < 1e-8:
        raise ValueError(f"Anchor1 at index {anchor1_idx} coincides with center {center_idx}.")
    e_x = v_ca / norm_ca

    # Secondary vector: C->B
    v_cb = b - c
    norm_cb = np.linalg.norm(v_cb)
    if norm_cb < 1e-8:
        raise ValueError(f"Anchor2 at index {anchor2_idx} coincides with center {center_idx}.")

    # z-axis: perpendicular to plane CA-CB
    e_z = np.cross(e_x, v_cb)
    norm_z = np.linalg.norm(e_z)
    if norm_z < 1e-8:
        raise ValueError("Anchors are colinear; cannot define unique plane.")
    e_z /= norm_z

    # y-axis: complete right-handed system
    e_y = np.cross(e_z, e_x)

    return e_x, e_y, e_z


def _compute_azimuthal_angles(center_idx: int,
                              hydrogen_indices: list[int],
                              coords: list[tuple[float, float, float]],
                              e_y: list[float] | np.ndarray,
                              e_z: list[float] | np.ndarray
                              ) -> dict[int, float]:
    """
    Compute the azimuthal angles (in degrees) of hydrogen atoms around a principal axis.

    For each hydrogen, project vector C->H onto the plane spanned by e_y and e_z,
    then calculate φ = atan2(dot(v, e_z), dot(v, e_y)) mod 360.

    Args:
        center_idx (int): Index of the central atom C.
        hydrogen_indices (list[int]): List of hydrogen atom indices.
        coords (list[tuple[float, float, float]]): 3D coordinates for all atoms.
        e_y (list, np.ndarray): Local unit y-axis.
        e_z (list, np.ndarray): Local unit z-axis.

    Returns:
        Dict mapping each hydrogen index to its azimuthal angle in [0, 360).
    """
    c = np.array(coords[center_idx], dtype=float)
    angles: dict[int, float] = dict()
    for h_idx in hydrogen_indices:
        v = np.array(coords[h_idx], dtype=float) - c
        proj_y = float(np.dot(v, e_y))
        proj_z = float(np.dot(v, e_z))
        angle = float(np.degrees(np.arctan2(proj_z, proj_y)) % 360)
        angles[h_idx] = angle
    return angles


def _determine_cyclic_shift(angles_1: dict[int, float],
                            angles_2: dict[int, float]
                            ) -> dict[int, int]:
    """
    Determine the optimal cyclic permutation mapping between two sets of azimuthal angles.

    Given two dictionaries of hydrogen indices to angles (in degrees),
    this finds the cyclic shift of the second angle-list that minimizes
    the total periodic angular difference to the first.

    Args:
        angles_1 (dict[int, float]): Mapping H-index → angle for species1.
        angles_2 (dict[int, float]): Mapping H-index → angle for species2.

    Returns:
        dict[int, int]: Mapping from each H-index in angles_1 to the best-matched H-index in angles_2.
    """
    # If no hydrogens, return empty mapping
    if not angles_1 or not angles_2:
        return {}
    # Sort by angle
    items1 = sorted(angles_1.items(), key=lambda x: x[1])  # List of (h_idx, angle)
    items2 = sorted(angles_2.items(), key=lambda x: x[1])
    idx1, ang1 = zip(*items1)
    idx2, ang2 = zip(*items2)
    n = len(idx1)
    best_cost = float('inf')
    best_shift = 0
    # Try all cyclic shifts
    for shift in range(n):
        cost = 0.0
        for i in range(n):
            a1 = ang1[i]
            a2 = ang2[(i + shift) % n]
            diff = abs(a1 - a2) % 360
            diff = min(diff, 360 - diff)
            cost += diff
        if cost < best_cost:
            best_cost = cost
            best_shift = shift
    # Build mapping using best shift
    mapping: dict[int, int] = dict()
    for i in range(n):
        mapping[idx1[i]] = idx2[(i + best_shift) % n]
    return mapping


def _map_xh3_group(heavy_idx_1: int,
                   heavy_index_2: int,
                   spc_1: ARCSpecies,
                   spc_2: ARCSpecies,
                   backbone_map: dict[int, int]
                   ) -> dict[int, int] | None:
    """
    Map hydrogens of a CH3 group between two species using local azimuthal angles.

    Args:
        heavy_idx_1 (int): Index of CH3 carbon atom in species 1.
        heavy_index_2 (int): Index of CH3 carbon atom in species 2.
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        backbone_map (dict[int, int]): Existing backbone atom mapping.

    Returns:
        dict[int, int] | None: Mapping from hydrogen indices in spc_1 to hydrogen indices in spc_2,
                               or None if no local frame could be constructed for either species.
    """
    anchors_1 = _select_ch3_anchors(heavy_idx_1, spc_1, backbone_map)
    anchors_2 = _select_ch3_anchors(heavy_index_2, spc_2, {val: key for key, val in backbone_map.items()})  # reverse map

    if not anchors_1 or not anchors_2 or any(anchor is None for anchor in list(anchors_1) + list(anchors_2)):
        return None

    coords_1, coords_2 = spc_1.get_xyz()['coords'], spc_2.get_xyz()['coords']

    try:
        e_x1, e_y1, e_z1 = _construct_local_axes(heavy_idx_1, anchors_1[0], anchors_1[1], coords_1)
        e_x2, e_y2, e_z2 = _construct_local_axes(heavy_index_2, anchors_2[0], anchors_2[1], coords_2)
    except ValueError as e:
        logger.debug(f"Could not construct a local frame for the XH3 group refinement: {e}")
        return None

    hydrogens_1 = _find_hydrogen_neighbors(heavy_idx_1, spc_1.mol.atoms)
    hydrogens_2 = _find_hydrogen_neighbors(heavy_index_2, spc_2.mol.atoms)

    angles_1 = _compute_azimuthal_angles(heavy_idx_1, hydrogens_1, coords_1, e_y1, e_z1)
    angles_2 = _compute_azimuthal_angles(heavy_index_2, hydrogens_2, coords_2, e_y2, e_z2)

    return _determine_cyclic_shift(angles_1, angles_2)


def _map_xh3_group_by_azimuthal_order(heavy_index_1: int,
                                      heavy_index_2: int,
                                      spc_1: ARCSpecies,
                                      spc_2: ARCSpecies,
                                      backbone_map: dict[int, int],
                                      ) -> dict[int, int]:
    """
    Map hydrogens of a XH3 group by their azimuthal cyclic order about the X->A axis.

    Only the bond from the XH3 center X to its mapped neighbor A is required. Each frame is
    built by ``vectors.get_perpendicular_axes()`` about the X->A axis, whose azimuthal origin
    is arbitrary, so the common phase of the returned mapping is undetermined while the cyclic
    order of the three hydrogens is retained.

    Args:
        heavy_index_1 (int): Index of the XH3 center in species 1.
        heavy_index_2 (int): Index of the XH3 center in species 2.
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        backbone_map (dict[int, int]): Existing backbone atom mapping.

    Returns:
        dict[int, int]: Mapping from hydrogen indices in ``spc_1`` to hydrogen indices in ``spc_2``,
                        or an empty dict if no mapped neighbor or no 3D coordinates are available,
                        or if X and A coincide in either species.
    """
    a_index_1 = _find_preferably_heavy_neighbor(heavy_index=heavy_index_1, spc=spc_1, partial_atom_map=backbone_map)
    a_index_2 = backbone_map.get(a_index_1, None) if a_index_1 is not None else None
    if a_index_1 is None or a_index_2 is None:
        return dict()
    xyz_1, xyz_2 = spc_1.get_xyz(), spc_2.get_xyz()
    if xyz_1 is None or xyz_2 is None:
        return dict()
    coords_1, coords_2 = xyz_1['coords'], xyz_2['coords']
    try:
        axes_1 = get_perpendicular_axes(get_vector(pivot=heavy_index_1, anchor=a_index_1, xyz=xyz_1))
        axes_2 = get_perpendicular_axes(get_vector(pivot=heavy_index_2, anchor=a_index_2, xyz=xyz_2))
    except VectorsError as e:
        logger.debug(f"Could not construct an azimuthal reference frame for the XH3 group refinement: {e}")
        return dict()
    angles_1 = _compute_azimuthal_angles(heavy_index_1, _find_hydrogen_neighbors(heavy_index_1, spc_1.mol.atoms),
                                         coords_1, axes_1[0], axes_1[1])
    angles_2 = _compute_azimuthal_angles(heavy_index_2, _find_hydrogen_neighbors(heavy_index_2, spc_2.mol.atoms),
                                         coords_2, axes_2[0], axes_2[1])
    return _determine_cyclic_shift(angles_1, angles_2)


def _map_xh3_hydrogens(heavy_index_1: int,
                       heavy_index_2: int,
                       spc_1: ARCSpecies,
                       spc_2: ARCSpecies,
                       backbone_map: dict[int, int],
                       h_indices_1: list[int],
                       h_indices_2: list[int],
                       ) -> dict[int, int]:
    """
    Map the three hydrogens of a XH3 group, always returning an assignment for all three.

    The anchored local frames of ``_map_xh3_group`` are used when a secondary anchor is available.
    Otherwise the hydrogens are matched by their azimuthal cyclic order about the X->A axis, which
    leaves only their common phase undetermined. Without a mapped neighbor or 3D coordinates the
    hydrogens are assigned in the order they appear in the two species.

    Args:
        heavy_index_1 (int): Index of the XH3 center in species 1.
        heavy_index_2 (int): Index of the XH3 center in species 2.
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        backbone_map (dict[int, int]): Existing backbone atom mapping.
        h_indices_1 (list[int]): The three hydrogen indices in species 1.
        h_indices_2 (list[int]): The three hydrogen indices in species 2.

    Returns:
        dict[int, int]: Mapping from the hydrogen indices in ``spc_1`` to those in ``spc_2``.
    """
    mapped = _map_xh3_group(heavy_index_1, heavy_index_2, spc_1, spc_2, backbone_map)
    if mapped:
        return mapped
    mapped = _map_xh3_group_by_azimuthal_order(heavy_index_1, heavy_index_2, spc_1, spc_2, backbone_map)
    if mapped:
        return mapped
    logger.debug(f'Assigning the hydrogens of the XH3 center {heavy_index_1} of {spc_1.label} by their order, '
                 f'no local frame could be constructed.')
    return dict(zip(h_indices_1, h_indices_2))


def _compute_ch2_pair_dihedrals(coords_1, coords_2,
                                heavy_index_1, heavy_index_2,
                                neighbor_A1, neighbor_A2, neighbor_B1, neighbor_B2,
                                h_a_1, h_b_1, h_a_2, h_b_2,
                                ) -> tuple[float, float, float, float]:
    """
    A helper function for _map_xh2_group.
    Return phi_1_a, phi_1_b, phi_2_a, phi_2_b all mapped into [-180,180).
    """
    phi_1_a = get_angle_in_180_range(
        calculate_dihedral_angle(coords=coords_1, torsion=[neighbor_B1, neighbor_A1, heavy_index_1, h_a_1]))
    phi_1_b = get_angle_in_180_range(
        calculate_dihedral_angle(coords=coords_1, torsion=[neighbor_B1, neighbor_A1, heavy_index_1, h_b_1]))
    phi_2_a = get_angle_in_180_range(
        calculate_dihedral_angle(coords=coords_2, torsion=[neighbor_B2, neighbor_A2, heavy_index_2, h_a_2]))
    phi_2_b = get_angle_in_180_range(
        calculate_dihedral_angle(coords=coords_2, torsion=[neighbor_B2, neighbor_A2, heavy_index_2, h_b_2]))
    return phi_1_a, phi_1_b, phi_2_a, phi_2_b


def _map_xh2_group(heavy_index_1: int,
                   heavy_index_2: int,
                   spc_1: ARCSpecies,
                   spc_2: ARCSpecies,
                   backbone_map: dict[int, int],
                   ) -> dict[int, int]:
    """
    Map the two hydrogens of a XH2 group (X is, e.g., C) by comparing signed dihedral angles.

    Strategy:
      1. Identify the two H's on X1 and X2.
      2. Find a non-H neighbor A1 of X1 and its mapped counterpart A2 in X2.
      3. Compute dihedral φ1 = dihedral(A1–X1–Ha1–Hb1) in species 1.
      4. Compute φ2_fwd = dihedral(A2–X2–Ha2–Hb2) and φ2_rev = dihedral(A2–X2–Hb2–Ha2).
      5. Assign Ha1→Ha2, Hb1→Hb2 if |φ1–φ2_fwd| < |φ1–φ2_rev|, else swap.

    Args:
        heavy_index_1: Index of the CH2 carbon in species 1.
        heavy_index_2: Index of the corresponding CH2 carbon in species 2.
        spc_1: ARCSpecies for species 1.
        spc_2: ARCSpecies for species 2.
        backbone_map: Existing heavy‐atom mapping X1→X2, etc.

    Returns:
        dict[int,int]: Mapping of the two H indices from spc_1 to spc_2, or {} if unable to apply dihedral strategy.
    """
    h_list_1 = _find_hydrogen_neighbors(heavy_index_1, spc_1.mol.atoms)
    h_list_2 = _find_hydrogen_neighbors(heavy_index_2, spc_2.mol.atoms)
    if len(h_list_1) != 2 or len(h_list_2) != 2:
        return {}

    neighbor_A1 = _find_preferably_heavy_neighbor(heavy_index_1, spc_1, partial_atom_map=backbone_map)
    neighbor_A2 = backbone_map.get(neighbor_A1, None)
    if neighbor_A2 is None:
        return {}

    coords_1, coords_2 = spc_1.get_xyz()['coords'], spc_2.get_xyz()['coords']
    h_a_1, h_b_1 = h_list_1
    h_a_2, h_b_2 = h_list_2

    heavy_atom_terminal = len([atom for atom in spc_1.mol.atoms[heavy_index_1].edges if not atom.is_hydrogen()
                           and spc_1.mol.atoms.index(atom) != neighbor_A1]) == 0
    if heavy_atom_terminal:
        neighbor_B1 = _find_preferably_heavy_neighbor(neighbor_A1, spc_1, partial_atom_map=backbone_map, exclude_index=heavy_index_1)
        neighbor_B2 = backbone_map.get(neighbor_B1, None)
        if neighbor_B2 is not None:
            phi_h_a_1, phi_h_b_1, phi_h_a_2, phi_h_b_2 = _compute_ch2_pair_dihedrals(
                coords_1, coords_2, heavy_index_1, heavy_index_2,
                neighbor_A1, neighbor_A2, neighbor_B1, neighbor_B2, h_a_1, h_b_1, h_a_2, h_b_2)
            diff_ha1_ha2, diff_hb1_hb2 = signed_angular_diff(phi_h_a_1, phi_h_a_2), signed_angular_diff(phi_h_b_1, phi_h_b_2)
            diff_ha1_hb2, diff_hb1_ha2 = signed_angular_diff(phi_h_a_1, phi_h_b_2), signed_angular_diff(phi_h_b_1, phi_h_a_2)
            fwd_diff, rev_diff = abs(diff_ha1_ha2) + abs(diff_hb1_hb2), abs(diff_ha1_hb2) + abs(diff_hb1_ha2)
            if fwd_diff < rev_diff:
                # prefer Ha1-Ha2, Hb1-Hb2 mapping
                return {h_a_1: h_a_2, h_b_1: h_b_2}
            # prefer Ha1-Hb2, Hb1-Ha2 mapping
            return {h_a_1: h_b_2, h_b_1: h_a_2}

    # compute reference dihedral in species 1
    phi_1 = calculate_dihedral_angle(coords=coords_1, torsion=[neighbor_A1, heavy_index_1, h_a_1, h_b_1])

    # compute two candidate dihedrals in species 2
    phi_2_fwd = calculate_dihedral_angle(coords=coords_2, torsion=[neighbor_A2, heavy_index_2, h_a_2, h_b_2])
    phi_2_rev = calculate_dihedral_angle(coords=coords_2, torsion=[neighbor_A2, heavy_index_2, h_b_2, h_a_2])

    # choose pairing minimizing angular separation
    diff_fwd = signed_angular_diff(phi_1, phi_2_fwd)
    diff_rev = signed_angular_diff(phi_1, phi_2_rev)

    forward_mapping = {h_a_1: h_a_2, h_b_1: h_b_2}
    reverse_mapping = {h_a_1: h_b_2, h_b_1: h_a_2}

    chosen_mapping = forward_mapping if abs(diff_fwd) < abs(diff_rev) else reverse_mapping

    if spc_1.mol.atoms[heavy_index_1].is_nitrogen():
        neighbor_B1 = _find_preferably_heavy_neighbor(neighbor_A1, spc_1, partial_atom_map=backbone_map, exclude_index=heavy_index_1)
        neighbor_B2 = backbone_map.get(neighbor_B1, None)
        if neighbor_B2 is not None:
            phi_h_a_1, phi_h_b_1, phi_h_a_2, phi_h_b_2 = _compute_ch2_pair_dihedrals(
                coords_1, coords_2, heavy_index_1, heavy_index_2,
                neighbor_A1, neighbor_A2, neighbor_B1, neighbor_B2, h_a_1, h_b_1, h_a_2, h_b_2)
            avg_abs_1, avg_abs_2 = (abs(phi_h_a_1) + abs(phi_h_b_1)) / 2, (abs(phi_h_a_2) + abs(phi_h_b_2)) / 2
            n_inversion_mode_1, n_inversion_mode_2 = avg_abs_1 < 90.0, avg_abs_2 < 90.0
            if n_inversion_mode_1 != n_inversion_mode_2:
                # identified an N inversion mode, swap the mapping
                chosen_mapping = reverse_mapping if chosen_mapping is forward_mapping else forward_mapping

    return chosen_mapping


def map_hydrogens(spc_1: ARCSpecies,
                  spc_2: ARCSpecies,
                  backbone_map: dict[int, int],
                  ) -> dict[int, int]:
    """
    Atom map hydrogen atoms between two species with a known mapped heavy atom backbone.
    If only a single hydrogen atom is bonded to a given heavy atom, it is straight-forwardly mapped.
    The three hydrogens of an XH3 group are always assigned, and their azimuthal cyclic order about
    the bond to the mapped heavy neighbor is retained whenever 3D coordinates are available.
    Every hydrogen of every heavy atom in ``backbone_map`` is assigned, falling back to the order in
    which the hydrogens appear in the two species when no geometric refinement applies to them.

    Args:
        spc_1 (ARCSpecies): Species 1.
        spc_2 (ARCSpecies): Species 2.
        backbone_map (dict[int, int]): The backbone map.

    Returns:
        dict[int, int]: The atom map. Keys are 0-indices in ``spc_1``, values are corresponding 0-indices in ``spc_2``.
    """
    atom_map = backbone_map.copy()
    atoms_1, atoms_2 = spc_1.mol.atoms, spc_2.mol.atoms
    for heavy_index_1, heavy_index_2 in backbone_map.items():
        h_indices_1 = [h for h in _find_hydrogen_neighbors(heavy_index_1, atoms_1) if h not in atom_map]
        if not h_indices_1:
            continue
        h_indices_2 = _find_hydrogen_neighbors(heavy_index_2, atoms_2)
        if len(h_indices_1) != len(h_indices_2):
            raise ValueError(f"Mismatch H‐counts at {heavy_index_1}: {len(h_indices_2)} vs {len(h_indices_2)}.\n"
                             f"Cannot atom map species {spc_1.mol.smiles} and {spc_2.mol.smiles}.")

        if all(atom.is_hydrogen() for atom in atoms_1[heavy_index_1].edges.keys()):
            # This is a heavy atom with only H atoms adjacent to it (e.g., CH4, NH3, H2).
            for atom_1, atom_2 in zip([atom for atom in atoms_1 if atom.is_hydrogen()],
                                      [atom for atom in atoms_2 if atom.is_hydrogen()]):
                atom_map[atoms_1.index(atom_1)] = atoms_2.index(atom_2)
        elif len(h_indices_1) == 1:
            atom_map[h_indices_1[0]] = h_indices_2[0]
            continue
        elif len(h_indices_1) == 2:
            mapped = _map_xh2_group(heavy_index_1, heavy_index_2, spc_1, spc_2, atom_map)
            if not mapped:
                logger.debug(f'Assigning the hydrogens of the XH2 center {heavy_index_1} of {spc_1.label} by '
                             f'their order, their dihedrals could not be compared.')
                mapped = dict(zip(h_indices_1, h_indices_2))
            atom_map.update(mapped)
        elif len(h_indices_1) == 3:
            atom_map.update(_map_xh3_hydrogens(heavy_index_1, heavy_index_2, spc_1, spc_2, atom_map,
                                               h_indices_1, h_indices_2))
        else:
            logger.debug(f'Assigning the {len(h_indices_1)} hydrogens of the heavy atom {heavy_index_1} of '
                         f'{spc_1.label} by their order, no geometric refinement is available for them.')
            atom_map.update(dict(zip(h_indices_1, h_indices_2)))
    return atom_map


def check_atom_map(rxn: ARCReaction) -> bool:
    """
    A helper function for testing a reaction atom map.
    Tests that element symbols are ordered correctly.
    Tests that the elements in the atom map are unique, so that the function is one to one.
    Note: These are necessary but not sufficient conditions.

    Args:
        rxn (ARCReaction): The reaction to examine.

    Returns: bool
        Whether the atom mapping makes sense.
    """
    if len(rxn.atom_map) != sum([spc.number_of_atoms for spc in rxn.r_species]):
        return False
    r_elements, p_elements = list(), list()
    for r_species in rxn.r_species:
        r_elements.extend(list(r_species.get_xyz()['symbols']))
    for p_species in rxn.p_species:
        p_elements.extend(list(p_species.get_xyz()['symbols']))
    for i, map_i in enumerate(rxn.atom_map):
        if r_elements[i] != p_elements[map_i]:
            break
    for i in range(len(np.unique(rxn.atom_map))):
        if np.unique(rxn.atom_map)[i] != i:
            return False
    return True


def add_adjacent_hydrogen_atoms_to_map_based_on_a_specific_torsion(spc_1: ARCSpecies,
                                                                   spc_2: ARCSpecies,
                                                                   heavy_atom_1: 'Atom',
                                                                   heavy_atom_2: 'Atom',
                                                                   torsion: list[int],
                                                                   atom_map: dict[int, int],
                                                                   find_torsion_end_to_map: bool = True,
                                                                   ) -> dict[int, int]:
    """
    Map hydrogen atoms around one end of a specific torsion (or pseudo-torsion) by matching dihedral angles.

    Args:
          spc_1 (ARCSpecies): Species 1.
          spc_2 (ARCSpecies): Species 2.
          heavy_atom_1 (Atom): The heavy atom from ``spc_1`` around which hydrogen atoms will be mapped.
          heavy_atom_2 (Atom): The heavy atom from ``spc_2`` around which hydrogen atoms will be mapped.
          torsion (list[int]): 0-indices of 4 consecutive atoms in ``spc_1``.
          atom_map (dict[int, int]): A partial atom map between ``spc_1`` and ``spc_2``.
          find_torsion_end_to_map (bool, optional): Whether to automatically identify the side of the torsion that
                                                    requires mapping. If ``False``, the last atom, ``torsion[-1]``
                                                    is assumed to be on the side that requires mapping.

    Returns:
        dict[int, int]: The updated atom map.
    """
    atoms_1, atoms_2 = spc_1.mol.atoms, spc_2.mol.atoms
    hydrogen_indices_1 = [atoms_1.index(atom)
                          for atom in heavy_atom_1.edges.keys() if atom.is_hydrogen()]
    hydrogen_indices_2 = [atoms_2.index(atom)
                          for atom in heavy_atom_2.edges.keys() if atom.is_hydrogen()]
    torsion_1_base = torsion[::-1][:-1] if torsion[-1] not in hydrogen_indices_1 and find_torsion_end_to_map else torsion[:-1]
    torsions_1 = [torsion_1_base + [h_index] for h_index in hydrogen_indices_1]
    if torsion_1_base[0] not in atom_map.keys():
        # There's an unmapped hydrogen atom in torsion_1_base. Randomly map it to a respective hydrogen.
        atom_map[torsion_1_base[0]] = [atoms_2.index(atom)
                                       for atom in atoms_2[atom_map[torsion_1_base[1]]].edges.keys()
                                       if atom.is_hydrogen()][0]
    torsions_2 = [[atom_map[t] for t in torsion_1_base] + [h_index] for h_index in hydrogen_indices_2]
    dihedrals_1 = [calculate_dihedral_angle(coords=spc_1.get_xyz(), torsion=torsion)
                   for torsion in torsions_1]
    dihedrals_2 = [calculate_dihedral_angle(coords=spc_2.get_xyz(), torsion=torsion)
                   for torsion in torsions_2]
    dihedral_map_dict = map_lists(dihedrals_1, dihedrals_2)
    for key, val in dihedral_map_dict.items():
        atom_map[hydrogen_indices_1[key]] = hydrogen_indices_2[val]
    return atom_map


def flip_map(atom_map: list[int] | None) -> list[int] | None:
    """
    Flip an atom map so that the products map to the reactants.

    Args:
        atom_map (list[int]): The atom map in a list format.

    Returns:
        list[int] | None: The flipped atom map.
    """
    if atom_map is None:
        return None
    flipped_map = [-1] * len(atom_map)
    for index, entry in enumerate(atom_map):
        flipped_map[entry] = index
    if any(entry < 0 for entry in flipped_map):
        raise ValueError(f'Cannot flip the atom map {atom_map}')
    return flipped_map


def make_bond_changes(rxn: ARCReaction, r_cuts: list[ARCSpecies], r_label_dict: dict) -> None:
    """
    Makes bond changes before matching the reactants and products.

    A charge-separating bond change is only applied if it leaves a valid electron count, i.e., if the
    donor atom has a lone pair to give and the accepting atom has the two radical electrons that the
    new bond consumes. Otherwise, that cut is left unchanged.

    Args:
        rxn (ARCReaction): An ARCReaction object
        r_cuts (list[ARCSpecies]): The cut products
        r_label_dict (dict): The dictionary of reactant atom labels for the family recipe.
    """
    family = rxn.get_reaction_family_object()
    if family is None:
        return
    for action in family.actions:
        if action[0].lower() == "change_bond":
            indices = r_label_dict[action[1]], r_label_dict[action[3]]
            for r_cut in r_cuts:
                r_cut_mol_copy = r_cut.mol.copy(deep=True)
                if indices[0] in [int(atom.label) for atom in r_cut.mol.atoms] and indices[1] in [int(atom.label) for atom in r_cut.mol.atoms]:
                    atom1, atom2 = 0, 0
                    for atom in r_cut.mol.atoms:
                        if int(atom.label) == indices[0]:
                            atom1 = atom
                        elif int(atom.label) == indices[1]:
                            atom2 = atom
                    if atom1.radical_electrons == 0 and atom2.radical_electrons == 0: # Both atoms do not have any radicals, but their bond is changing. There probably is resonance, so this will not affect the isomorphism check.
                        return
                    elif atom1.radical_electrons == 0 and atom2.radical_electrons != 0:
                        if atom1.lone_pairs < 1 or atom2.radical_electrons < 2:
                            logger.debug(f'Not applying a charge-separating {action} of the {rxn.family} family '
                                         f'to atoms {indices} of reaction {rxn.label}: '
                                         f'it would result in a negative electron count.')
                            continue
                        atom1.lone_pairs -= 1
                        atom2.lone_pairs += 1
                        atom1.charge += 1
                        atom2.charge -= 1
                        atom2.radical_electrons -= 2
                    elif atom2.radical_electrons == 0 and atom1.radical_electrons != 0:
                        if atom2.lone_pairs < 1 or atom1.radical_electrons < 2:
                            logger.debug(f'Not applying a charge-separating {action} of the {rxn.family} family '
                                         f'to atoms {indices} of reaction {rxn.label}: '
                                         f'it would result in a negative electron count.')
                            continue
                        atom2.lone_pairs -= 1
                        atom1.lone_pairs += 1
                        atom2.charge += 1
                        atom1.charge -= 1
                        atom1.radical_electrons -= 2
                    else:
                        atom1.decrement_radical()
                        atom2.decrement_radical()
                    r_cut.mol.get_bond(atom1, atom2).order += action[2]
                    try:
                        r_cut.mol.update(sort_atoms=False)
                    except AtomTypeError:
                        r_cut.mol = r_cut_mol_copy


def update_xyz(species: list[ARCSpecies]) -> list[ARCSpecies]:
    """
    Copy scissored species, keeping each one's own geometry. A geometry is generated from the 2D graph
    for a species that has none, or whose element symbols do not match the atom order of its ``mol``.

    Args:
        species (list[ARCSpecies]): The scission products.

    Returns:
        list[ARCSpecies]: New copies of the species, each with an xyz that follows the atom order of its ``mol``.
        The ``final_xyz`` of a copy is ``None`` if no geometry could be generated.
    """
    new = list()
    for spc in species:
        new_spc = ARCSpecies(label="copy", mol=spc.mol.copy(deep=True))
        xyz = spc.get_xyz(generate=False)
        if xyz is not None and xyz['symbols'] != tuple(atom.element.symbol for atom in new_spc.mol.atoms):
            logger.warning(f'The xyz of species {spc.label} does not follow the atom order of its 2D graph, '
                           f'generating a new geometry for atom mapping.')
            xyz = None
        if xyz is None:
            reason = 'no geometry was returned'
            try:
                xyz = new_spc.get_xyz()
            except (ConformerError, InputError, TypeError, ValueError) as e:
                reason = str(e)
            if xyz is None:
                logger.warning(f'Could not generate a geometry for species {spc.label}: {reason}')
        new_spc.final_xyz = xyz.copy() if xyz is not None else None
        new.append(new_spc)
    return new


def r_cut_p_cut_isomorphic(reactant: ARCSpecies, product_: ARCSpecies, strict: bool = False) -> bool:
    """
    A function for checking if the reactant and product are the same molecule.

    Args:
        reactant (ARCSpecies): An ARCSpecies. might be as a result of scissors()
        product_ (ARCSpecies): an ARCSpecies. might be as a result of scissors()
        strict (bool, optional): When ``True``, require full graph isomorphism. When ``False`` (default),
            accept either fingerprint (formula) match or graph isomorphism — the looser criterion lets
            downstream ``map_two_species`` recover atom correspondence in rearrangements whose cut
            fragments are not strictly isomorphic. Strict mode is used as a first pass in
            ``pairing_reactants_and_products_for_mapping`` to avoid pairing constitutional isomers
            that share a molecular formula but differ in graph structure.

    Returns:
        bool: ``True`` if they are isomorphic, ``False`` otherwise.
    """
    res1 = generate_resonance_structures_safely(reactant.mol, save_order=True) or [reactant.mol]
    for res in res1:
        if strict:
            if product_.mol.is_isomorphic(res, save_order=True):
                return True
        else:
            if res.fingerprint == product_.mol.fingerprint or product_.mol.is_isomorphic(res, save_order=True):
                return True
    return False


def tags_on_cut(cut: ARCSpecies, label_map: dict[str, int] | None) -> set:
    """
    Return the template tags whose atom lies in a scissored fragment.

    Args:
        cut (ARCSpecies): A scissored fragment, its atoms labeled with running indices of the whole complex.
        label_map (dict[str, int] | None): Template tag -> running atom index.

    Returns:
        set: The tags held by this fragment.
    """
    if not label_map:
        return set()
    indices = {int(atom.label) for atom in cut.mol.atoms if atom.label is not None}
    return {tag for tag, index in label_map.items() if index in indices}


def pairing_reactants_and_products_for_mapping(r_cuts: list[ARCSpecies],
                                               p_cuts: list[ARCSpecies],
                                               r_label_map: dict[str, int] | None = None,
                                               p_label_map: dict[str, int] | None = None,
                                               )-> list[tuple[ARCSpecies,ARCSpecies]]:
    """
    A function for matching reactants and products in scissored products.
    The matched species are removed from p_cuts.

    Greedy two-pass pairing:
        1) Strict graph isomorphism - avoids pairing constitutional isomers that merely share a
           molecular formula (e.g. alpha- vs beta-radical positional isomers in H-abstraction).
        2) Loose fingerprint-or-isomorphic fallback - for rearrangements whose cut fragments are
           not strictly isomorphic but can still be aligned by ``map_two_species``.

    When several product cuts match the same reactant cut in a pass - two identical fragments, as in a
    degenerate abstraction - the choice between them is arbitrary on structure alone. Passing the family's
    label maps breaks that tie in favor of the product cut sharing the most template tags with the reactant
    cut, so the pairing agrees with the template instead of leaving :func:`glue_maps` to transpose the
    labeled atoms afterwards and strand the hydrogens that hang off them. Without the label maps the first
    match wins, as before.

    Args:
        r_cuts (list[ARCSpecies]): A list of the scissored species in the reactants
        p_cuts (list[ARCSpecies]): A list of the scissored species in the reactants
        r_label_map (dict[str, int], optional): Template tag -> running reactant atom index.
        p_label_map (dict[str, int], optional): Template tag -> running product atom index.

    Returns:
        list[tuple[ARCSpecies,ARCSpecies]]: A list of paired reactant and products, to be sent to map_two_species.
    """
    pairs: list[tuple[ARCSpecies, ARCSpecies]] = list()
    unmatched_r: list[ARCSpecies] = list()
    for strict in (True, False):
        for react in (r_cuts if strict else unmatched_r):
            matches = [idx for idx, prod in enumerate(p_cuts)
                       if r_cut_p_cut_isomorphic(react, prod, strict=strict)]
            if not matches:
                if strict:
                    unmatched_r.append(react)
                continue
            react_tags = tags_on_cut(react, r_label_map)
            best = max(matches, key=lambda idx: len(react_tags & tags_on_cut(p_cuts[idx], p_label_map)))
            pairs.append((react, p_cuts[best]))
            p_cuts.pop(best)
    return pairs


def build_pair_constraints(pairs: list[tuple[ARCSpecies, ARCSpecies]],
                           r_label_map: dict[str, int],
                           p_label_map: dict[str, int],
                           ) -> list[dict[int, int]]:
    """
    Translate a family's labeled-atom assignment into a per-pair, fragment-local constraint.

    ``r_label_map`` and ``p_label_map`` are keyed by template tag ('*1', '*2', ...) and hold running atom
    indices of the whole reactant and product complexes, while the scissored fragments carry those running
    indices in ``atom.label``. A tag constrains a pair only when both of its atoms landed in that pair.

    Args:
        pairs (list[tuple[ARCSpecies, ARCSpecies]]): The paired reactant and product cuts.
        r_label_map (dict[str, int]): Template tag -> running reactant atom index.
        p_label_map (dict[str, int]): Template tag -> running product atom index.

    Returns:
        list[dict[int, int]]: Per pair, the required reactant-cut index -> product-cut index correspondences.
    """
    constraints = list()
    for r_cut, p_cut in pairs:
        r_local = {int(atom.label): i for i, atom in enumerate(r_cut.mol.atoms) if atom.label is not None}
        p_local = {int(atom.label): i for i, atom in enumerate(p_cut.mol.atoms) if atom.label is not None}
        constraint = dict()
        for tag, r_global in r_label_map.items():
            if tag not in p_label_map:
                continue
            p_global = p_label_map[tag]
            if r_global in r_local and p_global in p_local:
                constraint[r_local[r_global]] = p_local[p_global]
        constraints.append(constraint)
    return constraints


def map_pairs(pairs: list[tuple[ARCSpecies, ARCSpecies]],
              constraints: list[dict[int, int]] | None = None,
              ) -> list[list[int]]:
    """
    A function that maps the matched species together

    Args:
         pairs (list[tuple[ARCSpecies, ARCSpecies]]): A list of the pairs of reactants and species.
         constraints (list[dict[int, int]], optional): Per pair, atom correspondences the map must satisfy.

    Returns:
        list[list[int]]: A list of the mapped species
    """
    maps = list()
    for i, pair in enumerate(pairs):
        constraint = constraints[i] if constraints is not None and i < len(constraints) else None
        maps.append(map_two_species(pair[0], pair[1], constraint=constraint))
    return maps


def map_pairs_all(pairs: list[tuple[ARCSpecies, ARCSpecies]],
                  max_per_pair: int | None = None,
                  ) -> list[list[list[int]]] | None:
    """
    The multiplicity-preserving counterpart of :func:`map_pairs`: for every matched fragment pair, return
    *all* superimposable maps rather than only the best-scoring one.

    Args:
        pairs (list[tuple[ARCSpecies, ARCSpecies]]): The matched reactant/product fragment pairs.
        max_per_pair (int, optional): Keep at most this many maps per pair, best-scoring first.

    Returns:
        list[list[list[int]]] | None:
            Per pair, the list of candidate atom maps ordered by ascending backbone RMSD.
            ``None`` if any pair could not be mapped at all.
    """
    maps = list()
    for pair in pairs:
        scored = map_two_species_all(pair[0], pair[1])
        if not scored:
            return None
        candidates = [atom_map for atom_map, _ in scored]
        if max_per_pair is not None and len(candidates) > max_per_pair:
            logger.debug(f'map_pairs_all: keeping {max_per_pair} of {len(candidates)} maps for a fragment pair.')
            candidates = candidates[:max_per_pair]
        maps.append(candidates)
    return maps


def label_species_atoms(species: list[ARCSpecies]) -> None:
    """
    Adds the labels to the ``.mol.atoms`` properties of the species object.

    Args:
        species (list[ARCSpecies]): ARCSpecies object to be labeled.
    """
    index = 0
    for spc in species:
        for atom in spc.mol.atoms:
            atom.label = str(index)
            index += 1


def glue_maps(maps: list[list[int] | None],
              pairs: list[tuple[ARCSpecies, ARCSpecies]],
              r_label_map: dict[str, int],
              p_label_map: dict[str, int],
              total_atoms: int,
              ) -> list[int] | None:
    """
    Join the maps from the parts of a bimolecular reaction.

    Args:
        maps (list[list[int] | None]): The per-pair maps of the isomorphic cuts. An entry may
            be ``None`` when ``map_two_species`` could not produce a map for that pair; in that
            case ``glue_maps`` aborts and returns ``None`` so the caller can fall back.
        pairs (list[tuple[ARCSpecies, ARCSpecies]]): The pairs of the reactants and products.
        r_label_map (dict[str, int]): A dictionary mapping the reactant labels to their indices.
        p_label_map (dict[str, int]): A dictionary mapping the product labels to their indices.
        total_atoms (int): The total number of atoms across all reactants.

    Returns:
        list[int] | None: The complete atom map, or ``None`` if any per-pair map is ``None``.
    """
    # 1) Build base map
    am_dict: dict[int,int] = {}
    for map_list, (r_cut, p_cut) in zip(maps, pairs):
        if map_list is None:
            logger.warning(f'glue_maps: received a None per-pair map for '
                           f'{r_cut.mol.smiles} -> {p_cut.mol.smiles}; cannot build atom map.')
            return None
        for local_i, r_atom in enumerate(r_cut.mol.atoms):
            r_glob = int(r_atom.label)
            p_glob = int(p_cut.mol.atoms[map_list[local_i]].label)
            am_dict[r_glob] = p_glob

    # 2) Override via swap: any time we impose r_glob→target,
    #    if some other r2 already points at target, swap their values.
    for tag, r_glob in r_label_map.items():
        if tag not in p_label_map:
            continue
        target = p_label_map[tag]
        original = am_dict[r_glob]
        if original == target:
            continue
        # find any other reactant already pointing at `target`
        rival = next((r for r, p in am_dict.items() if p == target and r != r_glob), None)
        if rival is not None:
            # swap: rival takes `original`
            am_dict[rival] = original
        # now assign r_glob → target
        am_dict[r_glob] = target

    # 3) Build final list, error if missing any index
    final = []
    for i in range(total_atoms):
        if i not in am_dict:
            raise ValueError(f"Invalid atom_map: missing reactant index {i}")
        final.append(am_dict[i])
    return final


def determine_bdes_on_spc_based_on_atom_labels(spc: "ARCSpecies", bde: tuple[int, int]) -> bool:
    """
    A function for determining whether the species in question contains the bond specified by the bond dissociation indices.
    Also, assigns the correct BDE to the species.

    Args:
        spc (ARCSpecies): The species in question, with labels atom indices.
        bde (tuple[int, int]): The bde in question.

    Returns:
        bool: Whether the bde is based on the atom labels.
    """
    index1, index2 = bde[0], bde[1]
    new_bde, atoms = list(), list()
    for index, atom in enumerate(spc.mol.atoms):
        if atom.label == str(index1) or atom.label == str(index2):
            new_bde.append(index+1)
            atoms.append(atom)
        if len(new_bde) == 2:
            break
    if len(new_bde) == 2 and atoms[1] in atoms[0].bonds.keys():
        spc.bdes = [tuple(new_bde)]
        return True
    return False


def cut_species_based_on_atom_indices(species: list["ARCSpecies"],
                                      bdes: list[tuple[int, int]],
                                      ref_species: list["ARCSpecies"] | None = None,
                                      ) -> list["ARCSpecies"] | None:
    """
    A function for scissoring species based on their atom indices.

    Args:
        species (list[ARCSpecies]): The species list that requires scission.
        bdes (list[tuple[int, int]]): A list of the atoms between which the bond should be scissored.
                                      The atoms are described using the atom labels, and not the actual atom positions.
        ref_species (list[ARCSpecies] | None): A reference species list for which BDE indices are given.

    Returns:
        list["ARCSpecies"] | None: The species list input after the scission.
    """
    if ref_species is not None:
        bdes = translate_bdes_based_on_ref_species(species, ref_species, bdes)
    if not bdes:
        return species
    for bde in bdes:
        for index, spc in enumerate(species):
            if determine_bdes_on_spc_based_on_atom_labels(spc, bde):
                candidate = species.pop(index)
                candidate.final_xyz = candidate.get_xyz()
                if candidate.mol.copy(deep=True).smiles == "[H][H]":
                    labels = [atom.label for atom in candidate.mol.copy(deep=True).atoms]
                    try:
                        h1 = candidate.scissors(skip_conformers=True)[0]
                    except SpeciesError:
                        return None
                    h2 = h1.copy()
                    h2.mol.atoms[0].label = labels[0] if h1.mol.atoms[0].label != labels[0] else labels[1]
                    species += [h1, h2]
                else:
                    try:
                        species += candidate.scissors(skip_conformers=True)
                    except SpeciesError:
                        return None
                break
    return species


def translate_bdes_based_on_ref_species(species: list["ARCSpecies"],
                                        ref_species: list["ARCSpecies"],
                                        bdes: list[tuple[int, int]],
                                        ) -> list[tuple[int, int]] | None:
    """
    Translate a list of BDE indices based on a reference species list.
    The given BDE indices refer to `ref_species`, and they'll be translated to refer to `species`.

    Args:
        species (list[ARCSpecies]): The species list for which the indices should be translated.
        ref_species (list[ARCSpecies]): The reference species list.
        bdes (list[tuple[int, int]]): The BDE indices to be translated.

    Returns:
        list[tuple[int, int]] | None: The translated BDE indices, or None if translation fails.
    """
    if not bdes:
        return list()
    all_indices = set()
    for bde in bdes:
        all_indices.update(bde)
    sorted_indices = sorted(all_indices)
    translated_indices = translate_indices_based_on_ref_species(species=species,
                                                                ref_species=ref_species,
                                                                indices=sorted_indices)
    if translated_indices is None:
        return None
    index_translation_map = dict(zip(sorted_indices, translated_indices))
    new_bdes = list()
    for bde in bdes:
        a, b = bde
        translated_a = index_translation_map.get(a)
        translated_b = index_translation_map.get(b)
        if translated_a is not None and translated_b is not None:
            new_bdes.append(tuple(sorted([translated_a, translated_b])))
        else:
            return None
    return new_bdes


def translate_indices_based_on_ref_species(species: list["ARCSpecies"],
                                           ref_species: list["ARCSpecies"],
                                           indices: list[int],
                                           ) -> list[int] | None:
    """
    Translate a list of atom indices based on a reference species list.
    The given indices refer to `ref_species`, and they'll be translated to refer to `species`.

    Args:
        species (list[ARCSpecies]): The species list for which the indices should be translated.
        ref_species (list[ARCSpecies]): The reference species list.
        indices (list[int]): The list of atom indices to be translated.

    Returns:
        list[int] | None: The translated atom indices if all translations are successful; otherwise, None.
    """
    visited_ref_species = list()
    species_map = dict()  # maps ref species j to species i
    index_map = dict()  # keys are ref species j indices, values are atom maps between ref species j and species i
    for i, spc in enumerate(species):
        for j, ref_spc in enumerate(ref_species):
            if j not in visited_ref_species and spc.is_isomorphic(ref_spc):
                visited_ref_species.append(j)
                species_map[j] = i
                index_map[j] = map_two_species(ref_spc, spc)
                break
    ref_spcs_lengths = [ref_spc.number_of_atoms for ref_spc in ref_species]
    accum_sum_ref_spcs_lengths = [sum(ref_spcs_lengths[:i+1]) for i in range(len(ref_spcs_lengths))]
    spcs_lengths = [spc.number_of_atoms for spc in species]
    accum_sum_spcs_lengths = [sum(spcs_lengths[:i+1]) for i in range(len(spcs_lengths))]

    def translate_single_index(index: int) -> int | None:
        for ref_idx, ref_len in enumerate(accum_sum_ref_spcs_lengths):
            if index < ref_len:
                atom_map = index_map.get(ref_idx)
                species_i = species_map.get(ref_idx)
                if atom_map is None or species_i is None:
                    return None
                increment = accum_sum_spcs_lengths[species_i - 1] if species_i > 0 else 0
                ref_start = accum_sum_ref_spcs_lengths[ref_idx - 1] if ref_idx > 0 else 0
                translated_atom = atom_map[index - ref_start] + increment
                return translated_atom
        return None

    new_indices = list()
    for idx in indices:
        translated_idx = translate_single_index(idx)
        if translated_idx is not None:
            new_indices.append(translated_idx)
        else:
            return None
    return new_indices


def copy_species_list_for_mapping(species: list["ARCSpecies"]) -> list["ARCSpecies"]:
    """
    A helper function for copying the species list for mapping. Also keeps the atom indices when copying.

    Args:
        species (list[ARCSpecies]): The species list to be copied.

    Returns:
        list[ARCSpecies]: The copied species list.
    """
    copies = list()
    for spc in species:
        new_spc = ARCSpecies(label=spc.label, mol=spc.mol.copy(deep=True), xyz=spc.get_xyz(), keep_mol=True)
        copies.append(new_spc)
    for copy, spc in zip(copies, species):
        for atom1, atom2 in zip(copy.mol.atoms, spc.mol.atoms):
            atom1.label = atom2.label
    return copies


def find_all_breaking_bonds(rxn: "ARCReaction",
                            r_direction: bool,
                            pdi: int = 0,
                            ) -> list[tuple[int, int]] | None:
    """
    A function for finding all the broken (or formed of the direction to consider starts with the products)
    bonds during a chemical reaction, based on marked atom labels.

    Args:
        rxn (ARCReaction): The reaction in question.
        r_direction (bool): Whether to consider the reactants direction (``True``) or the products direction (``False``).
        pdi (int): The product dictionary index to consider. Defaults to 0.

    Returns:
        list[tuple[int, int]] | None: Entries are tuples of the form (atom_index1, atom_index2) for each
            broken bond (1-indexed), representing the atom indices to be cut.
            Returns ``None`` if ``rxn.family`` is not set or ``rxn.product_dicts`` is empty.
    """
    if rxn.family is None or not len(rxn.product_dicts):
        return None
    family = rxn.get_reaction_family_object()
    if family is None:
        return None
    label_dict = rxn.product_dicts[pdi][f'{"r" if r_direction else "p"}_label_map']
    breaking_bonds = list()
    for action in family.actions:
        if action[0].lower() == ("break_bond" if r_direction else "form_bond"):
            label_1, label_2 = action[1], action[3]
            if label_1 == label_2:
                # Same label on two atoms (e.g., R_Recombination: * + * → *-*).
                # The label_map disambiguates duplicates with suffixed keys
                # (e.g., '*' and '*_2'), so collect all matching keys.
                indices = sorted(v for k, v in label_dict.items()
                                 if k == label_1 or k.startswith(f'{label_1}_'))
                if len(indices) >= 2:
                    breaking_bonds.append(tuple(sorted((indices[0], indices[1]))))
            else:
                if label_1 in label_dict and label_2 in label_dict:
                    breaking_bonds.append(tuple(sorted((label_dict[label_1], label_dict[label_2]))))
    if not r_direction:
        breaking_bonds = translate_bdes_based_on_ref_species(
            species=rxn.get_reactants_and_products()[1],
            ref_species=[ARCSpecies(label=f'S{i}', mol=mol) for i, mol in enumerate(rxn.product_dicts[pdi]['products'])],
            bdes=breaking_bonds)
    return breaking_bonds


def get_template_product_order(rxn: ARCReaction,
                               template_products: list[Molecule]
                               ) -> list[int]:
    """
    Determine the order of the template products based on the reaction products.

    Args:
        rxn (ARCReaction): the reaction whose .p_species defines the desired order.
        template_products (list[Molecule]): the RMG‐template Molecule list (typically comes from product_dicts[0]['products']).

    Returns:
        list[int]: A list of indices such that for each template molecule index.
                   The corresponding position in the order list yields the index on the reaction product.
    """
    order: list[int] = list()
    used = set()
    for template_mol in template_products:
        for i, prod in enumerate(rxn.p_species):
            if i not in used and prod.is_isomorphic(template_mol):
                order.append(i)
                used.add(i)
                break
        else:
            raise ValueError(f"No template‐product match. Got the following templates:\n"
                             f"{[template_mol.to_smiles() for template_mol in template_products]}.")
    return order


def reorder_p_label_map(p_label_map: dict[str, int],
                        template_order: list[int],
                        template_products: list[Molecule],
                        actual_products: list[ARCSpecies],
                        ) -> dict[str, int]:
    """
    Re‐compute the global indices in p_label_map_tpl to account for a new ordering (template_order) of the template products.

    Args:
        p_label_map (dict[str,int]): Original template‐product‐label → global‐atom‐index map (in the order of template_products).
        template_order (list[int]): A permutation of range(len(template_products)) mapping new positions → old indices.
        template_products (list[Molecule]): List of template Molecule/ARCSpecies in RMG-generated order.
        actual_products (list[ARCSpecies]): List of ARCSpecies in the reaction’s true product order.

    Returns:
        dict[str,int]: A new product‐label → global‐atom‐index map consistent with the reordered product list.
    """
    arc_lengths = [len(spc.mol.atoms) for spc in actual_products]
    template_lengths = [len(mol.atoms) for mol in template_products]
    template_to_arc_maps = dict()
    for templet_i, template_product in enumerate(template_products):
        arc_mol_num = template_order[templet_i]
        atom_map_1 = map_two_species(template_product, actual_products[arc_mol_num])  # index is template, value is rxn
        arc_offset = sum(arc_lengths[:arc_mol_num])
        template_offset = sum(template_lengths[:templet_i])
        atom_map_1 = {i + template_offset: v + arc_offset for i, v in enumerate(atom_map_1)}
        template_to_arc_maps.update(atom_map_1)
    updated_p_label_map = dict()
    for label, template_index in p_label_map.items():
        updated_p_label_map[label] = template_to_arc_maps[template_index]
    return updated_p_label_map
