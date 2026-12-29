"""
Heuristic TS guesses for the QA (quaternary ammonium + OH_d1) reaction families:
qa_sn2, qa_ring_opening, and qa_hofmann.

The functions here are called by the heuristics TS search adapter (see heuristics.py)
via QA_TS_GUESS_FUNCTIONS, which maps each QA family label to its TS-guess function and
a family description used in log messages.
"""

import copy
import functools
import itertools
import json
import math
import os
import subprocess
import tempfile
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from arc.common import (determine_top_group_indices, get_angle_in_180_range, get_logger, is_angle_linear,
                        is_ring_bond)
from arc.family import get_reaction_family_products
from arc.imports import settings
from arc.job.adapters.ts.heuristics import (generate_dihedral_variants, get_matching_dihedrals,
                                            get_multiple_bond_pairs, get_neighbors_by_electronegativity,
                                            load_family_parameters, setup_zmat_indices)
from arc.molecule.element import get_element
from arc.molecule.molecule import Molecule
from arc.settings.settings import UMA_LATEST_MODEL
from arc.species.conformers import (embed_and_optimize_conformers,
                                    get_number_of_chiral_centers,
                                    get_rdkit_stereo_smiles,
                                    get_stereo_consistent_xyz)
from arc.species.converter import (add_atom_to_xyz_using_internal_coords, compare_zmats, rdkit_conf_from_mol,
                                   sort_xyz_using_indices, sorted_distances_of_atom, to_rdkit_mol,
                                   xyz_to_dmat, xyz_to_xyz_file_format, zmat_to_xyz)
from arc.species.species import ARCSpecies, colliding_atoms
from arc.species.vectors import (apply_rodrigues_rotation, calculate_angle, calculate_dihedral_angle,
                                 calculate_distance, get_signed_volume, unit_vector)
from arc.species.zmat import xyz_to_zmat

if TYPE_CHECKING:
    from arc.reaction import ARCReaction


logger = get_logger()


def qa_ts_guesses(reaction: 'ARCReaction',
                  family: str,
                  parameters_file: str,
                  no_products_message: str,
                  extract_indices: Callable[['ARCReaction', dict], tuple['ARCSpecies', 'ARCSpecies', dict]],
                  build_guesses: Callable[..., tuple[list[dict], list[dict]]],
                  site_filter: Callable[['ARCReaction', list[dict], dict], list[dict]] | None = None,
                  ) -> tuple[list[dict], list[str]]:
    """
    Generate TS guesses for a reaction of a QA (quaternary ammonium + OH_d1) TS-guess family.

    The family products of the reaction are generated, each product dictionary (a reactive site) is converted
    into atom indices, and the family builds the TS guesses of each site in turn.
    The QA reactant coordinates are made consistent with the stereochemistry of its SMILES first
    (see get_stereo_consistent_xyz). The Z-matrices of all accepted guesses are shared across the sites,
    and a guess duplicating an earlier one (of any site) is rejected. When UMA_TS_GUESS_PREFILTER is enabled,
    the guesses are finally pre-filtered by a UMA single point (see filter_ts_guesses_with_uma_sp).
    Product dictionaries already generated for this family on the reaction are reused, except for the QA-first
    copy of the reaction (see get_qa_first_reaction). Product dictionaries discovered in reverse are not used,
    since their atom maps index the products rather than the reactants.

    Args:
        reaction (ARCReaction): The reaction to process.
        family (str): The ARC family label.
        parameters_file (str): The family parameters YAML file name in ARC's data directory.
        no_products_message (str): The ValueError message raised if the reaction has no products of the family.
        extract_indices (Callable): ``(reaction, product_dict) -> (main_reactant, oh_d1, xyz_indices)``,
                                    the reactants and the atom indices of one reactive site.
        build_guesses (Callable): ``(parameters, main_reactant, oh_d1, initial_xyz, xyz_indices, zmats_total,
                                  threshold, multiple_bond_pairs) -> (xyz_guesses, zmats_total)``,
                                  the TS guesses of one reactive site.
        site_filter (Callable, optional): ``(reaction, product_dicts, qa_xyz) -> product_dicts``,
                                          removes equivalent reactive sites before the guesses are built.

    Returns:
        Tuple containing:
            - list[dict]: Cartesian coordinates of TS guesses.
            - list[str]: Reaction family label for each guess.
    """
    xyz_guesses_total, zmats_total, reaction_families = [], [], []
    user_reaction, reaction = reaction, get_qa_first_reaction(reaction)
    product_dicts = reaction._product_dicts
    if not product_dicts or any(pd.get('family') != family for pd in product_dicts):
        product_dicts = get_reaction_family_products(
            rxn=reaction,
            rmg_family_set="default",
            consider_rmg_families=False,
            consider_arc_families=True,
        )
    product_dicts = [pd for pd in product_dicts if pd.get('family') == family]
    if not product_dicts:
        raise ValueError(no_products_message)
    if all(pd.get('discovered_in_reverse', False) for pd in product_dicts):
        raise ValueError(f'Reaction {reaction.label} matches the {family} family only in reverse. QA TS guesses are '
                         f'generated for reactions written in the degradation direction '
                         f'(QA reactant + OH_d1 <=> products); please write the reaction in that direction.')
    product_dicts = [pd for pd in product_dicts if not pd.get('discovered_in_reverse', False)]

    parameters = load_family_parameters(parameters_file)

    qa_reactant, _ = get_qa_and_oh_d1(reaction)
    stereo_xyz = get_stereo_consistent_xyz(qa_reactant.stereo_smiles, qa_reactant.mol, qa_reactant.get_xyz(),
                                           label=qa_reactant.label)
    if site_filter is not None:
        product_dicts = site_filter(reaction, product_dicts, stereo_xyz)

    for product_dict in product_dicts:
        main_reactant, oh_d1, xyz_indices = extract_indices(reaction, product_dict)
        initial_xyz = stereo_xyz
        threshold = 0.8
        multiple_bond_pairs = get_multiple_bond_pairs(main_reactant)
        xyz_guesses, zmats_total = build_guesses(
            parameters, main_reactant, oh_d1, initial_xyz, xyz_indices, zmats_total,
            threshold, multiple_bond_pairs,
        )
        if xyz_guesses:
            xyz_guesses = [order_qa_guess_as_reactants(xyz, user_reaction, len(main_reactant.mol.atoms),
                                                       xyz_indices['atom_order'])
                           for xyz in xyz_guesses]
            xyz_guesses_total.extend(xyz_guesses)
            reaction_families.extend([family] * len(xyz_guesses))

    xyz_guesses_total, reaction_families = filter_ts_guesses_with_uma_sp(
        xyz_guesses_total, reaction_families,
        charge=reaction.charge, multiplicity=reaction.multiplicity,
    )

    return xyz_guesses_total, reaction_families


def get_qa_first_reaction(reaction: 'ARCReaction') -> 'ARCReaction':
    """
    Get a QA reaction with the QA reactant listed before the OH_d1 species.

    The family products (and their atom labels) of the QA TS guesses are generated from the returned reaction.
    The guesses are ordered back as the user's reaction by ``order_qa_guess_as_reactants()``.

    Args:
        reaction (ARCReaction): The QA reaction, with its reactants in any order.

    Returns:
        ARCReaction: The reaction itself if the QA reactant is already listed first, otherwise a copy of it with
                     the reactants listed QA first.
    """
    if len(reaction.r_species) != 2 or reaction.r_species[0].mol.get_net_charge() >= 0:
        return reaction
    qa_first = reaction.copy()
    qa_first.r_species = qa_first.r_species[::-1]
    qa_first.reactants = [spc.label for spc in qa_first.r_species]
    return qa_first


def order_qa_guess_as_reactants(xyz: dict,
                                reaction: 'ARCReaction',
                                n_qa: int,
                                atom_order: list[int],
                                ) -> dict:
    """
    Reorder a QA TS guess so its atoms follow the concatenated reactant order of the reaction,
    and give each atom the isotope of its reactant atom.

    A QA TS guess is built as the QA atoms (in the QA reactant's order) followed by the OH_d1 atoms
    in their placement order (``atom_order``). The returned guess lists its atoms in the concatenated reactant
    order (``reaction.r_species`` order), the atom order of the reaction's bond changes.
    The input guess has the most common isotopes; each atom is given the isotope of its reactant atom.

    Args:
        xyz (dict): The TS guess: QA atoms, then the OH_d1 atoms in placement order.
        reaction (ARCReaction): The QA reaction.
        n_qa (int): The number of atoms in the QA reactant.
        atom_order (list[int]): The OH_d1 atom index placed at each position after the QA atoms.

    Returns:
        dict: The TS guess with its atoms (and their isotopes) in the concatenated reactant order.
    """
    reactants, _ = reaction.get_reactants_and_products(return_copies=False)
    indices = list()
    for spc in reactants:
        if spc.mol.get_net_charge() < 0:
            indices.extend(n_qa + atom_order.index(i) for i in range(len(atom_order)))
        else:
            indices.extend(range(n_qa))
    if sorted(indices) != list(range(len(xyz['symbols']))):
        logger.warning(f'Could not order the TS guess of reaction {reaction.label} as its reactants; '
                       f'keeping the construction atom order.')
        return xyz
    ordered_xyz = sort_xyz_using_indices(xyz, indices)
    reactants_xyz = reaction.get_reactants_xyz(return_format='dict')
    if tuple(ordered_xyz['symbols']) == tuple(reactants_xyz['symbols']):
        ordered_xyz = {'symbols': ordered_xyz['symbols'],
                       'isotopes': tuple(reactants_xyz['isotopes']),
                       'coords': ordered_xyz['coords']}
    return ordered_xyz


def qa_sn2(reaction: 'ARCReaction',
           family: str = 'qa_sn2',
           ) -> tuple[list[dict], list[str]]:
    """
    Generate TS guesses for reactions of the ARC "qa_sn2" family,
    or of the "qa_ring_opening" family (a QA SN2 reaction with the Ca-N bond in a ring, with the same parameters).

    Args:
        reaction (ARCReaction): The reaction to process.
        family (str, optional): The ARC family label, 'qa_sn2' or 'qa_ring_opening'.

    Returns:
        Tuple containing:
            - list[dict]: Cartesian coordinates of TS guesses.
            - list[str]: Reaction family label for each guess.
    """
    return qa_ts_guesses(reaction,
                         family=family,
                         parameters_file='qa_sn2_parameters.yml',
                         no_products_message=f'No {family} family products found for this reaction.',
                         extract_indices=extract_sn2_reactant_and_indices,
                         build_guesses=build_sn2_site_guesses,
                         )


def build_sn2_site_guesses(sn2_parameters: dict,
                           main_reactant: 'ARCSpecies',
                           oh_d1: 'ARCSpecies',
                           initial_xyz: dict,
                           xyz_indices: dict,
                           zmats_total: list[dict],
                           threshold: float,
                           multiple_bond_pairs: set[tuple[int, int]],
                           ) -> tuple[list[dict], list[dict]]:
    """
    Build the QA SN2 TS guesses of one reactive site (see process_sn2_site).

    Args:
        sn2_parameters (dict): QA SN2 parameters loaded from YAML.
        main_reactant (ARCSpecies): The QA reactant.
        oh_d1 (ARCSpecies): The OH_d1 species.
        initial_xyz (dict): Cartesian coordinates of the QA reactant.
        xyz_indices (dict): Atom indices of the site.
        zmats_total (list[dict]): Accumulated Z-matrices (duplicate filter).
        threshold (float): Collision detection threshold.
        multiple_bond_pairs (set[tuple[int, int]]): QA reactant atom pairs bonded with an order above single.

    Returns:
        tuple[list[dict], list[dict]]: The TS guess XYZ dicts and the updated Z-matrices.
    """
    xyz_guesses, zmats_total = process_sn2_site(
        initial_xyz, xyz_indices, sn2_parameters, oh_d1, zmats_total, threshold=threshold,
        multiple_bond_pairs=multiple_bond_pairs, mol=main_reactant.mol,
    )
    return xyz_guesses, zmats_total


def get_qa_and_oh_d1(reaction: 'ARCReaction') -> tuple['ARCSpecies', 'ARCSpecies']:
    """
    Get the QA reactant and OH_d1 species from a QA reaction (of any QA TS-guess family).

    The OH_d1 species is the reactant with a negative net charge (a charge-separated resonance structure of the
    QA reactant, e.g., [O-]C=[O+] of an ester, may also have an atom with a -1 formal charge).
    The OH_d1 species must be exactly OH-.H2O (five atoms); isotope labels (e.g., [18OH-].O) are allowed.

    Args:
        reaction: An ARCReaction instance.

    Returns:
        Tuple containing:
            - ARCSpecies: The QA reactant
            - ARCSpecies: The OH_d1 species (contains a negatively charged O)

    Raises:
        ValueError: If the expected species cannot be identified, or if the OH_d1 species is not exactly OH-.H2O.
    """
    arc_reactants, _ = reaction.get_reactants_and_products()
    qa_reactant, oh_d1 = None, None
    for spc in arc_reactants:
        if spc.mol.get_net_charge() < 0:
            oh_d1 = spc
        else:
            qa_reactant = spc
    if qa_reactant is None or oh_d1 is None:
        raise ValueError("A QA reaction must include a QA reactant and an OH_d1 species (with charge -1 on O).")
    unlabeled = oh_d1.mol.copy(deep=True)
    for atom in unlabeled.atoms:
        atom.element = get_element(atom.element.symbol)
    if not unlabeled.is_isomorphic(Molecule(smiles='[OH-].O')):
        raise ValueError(f'The QA TS-guess heuristics support a hydroxide with exactly one water ([OH-].O), '
                         f'got {oh_d1.mol.to_smiles()} ({oh_d1.label}).')
    return qa_reactant, oh_d1


def extract_sn2_reactant_and_indices(reaction: 'ARCReaction',
                                      product_dict: dict,
                                      ) -> tuple['ARCSpecies', 'ARCSpecies', dict]:
    """
    Extract the reactant molecules and relevant atomic indices for the QA SN2 reaction.

    Atom scheme for the TS structure::

        R1
        |
        Ca — — N
        |
        O_r — H_r ··· O_w(H1_w, H2_w)

    Description:
        - Ca (*1): Electrophilic carbon, receives nucleophilic attack from O_r.
        - N (*2): Quaternary ammonium nitrogen, leaving group.
        - O_r (*3): Hydroxide oxygen, nucleophile.
        - H_r: Hydrogen on O_r.
        - O_w, H1_w, H2_w: Water molecule from OH_d1.
        - R1: Most electronegative neighbor of Ca (geometry reference).

    Args:
        reaction: An ARCReaction instance.
        product_dict: Dictionary containing reaction product information and atom mappings.

    Returns:
        Tuple containing:
            - ARCSpecies: The QA reactant
            - ARCSpecies: The OH_d1 species
            - dict: xyz_indices with keys Ca, N, R1, O_r, H_r, H1_w, O_w, atom_order
    """
    main_reactant, oh_d1 = get_qa_and_oh_d1(reaction)
    Ca_xyz = product_dict['r_label_map']['*1']
    N_xyz = product_dict['r_label_map']['*2']
    O_r_xyz = product_dict['r_label_map']['*3']

    R1_xyz, _ = get_neighbors_by_electronegativity(main_reactant, Ca_xyz, N_xyz, two_neighbors=False)

    n_qa = len(main_reactant.mol.atoms)
    O_r_seq  = n_qa
    H_r_seq  = n_qa + 1
    H1_w_seq = n_qa + 2
    O_w_seq  = n_qa + 3

    xyz_indices = {
        'Ca':   Ca_xyz,
        'N':    N_xyz,
        'R1':   R1_xyz,
        'O_r':  O_r_seq,
        'H_r':  H_r_seq,
        'H1_w': H1_w_seq,
        'O_w':  O_w_seq,
        'atom_order': get_oh_d1_atom_order(oh_d1, O_r_xyz - n_qa),
    }
    return main_reactant, oh_d1, xyz_indices


def get_oh_d1_atom_order(oh_d1: 'ARCSpecies', local_O_r_idx: int) -> list[int]:
    """
    Get the OH_d1 atom indices in the order the atoms are placed in a QA TS guess: O_r, H_r, H1_w, O_w, H2_w.

    Args:
        oh_d1 (ARCSpecies): The OH_d1 species.
        local_O_r_idx (int): The 0-index of the hydroxide oxygen (O_r) within the OH_d1 species.

    Returns:
        list[int]: The OH_d1 atom indices of O_r, H_r, H1_w, O_w, and H2_w.
    """
    O_r_atom = oh_d1.mol.atoms[local_O_r_idx]
    H_r_local = oh_d1.mol.atoms.index(list(O_r_atom.edges.keys())[0])
    O_w_local = next(
        oh_d1.mol.atoms.index(atom)
        for atom in oh_d1.mol.atoms
        if atom.element.symbol == 'O' and oh_d1.mol.atoms.index(atom) != local_O_r_idx
    )
    O_w_atom = oh_d1.mol.atoms[O_w_local]
    H_w_neighbors = [oh_d1.mol.atoms.index(n) for n in O_w_atom.edges.keys()]
    H1_w_local, H2_w_local = H_w_neighbors[0], H_w_neighbors[1]
    return [local_O_r_idx, H_r_local, H1_w_local, O_w_local, H2_w_local]


def process_sn2_site(initial_xyz: dict,
                     xyz_indices: dict,
                     sn2_parameters: dict,
                     oh_d1: 'ARCSpecies',
                     zmats_total: list[dict],
                     mol: Molecule,
                     threshold: float = 0.8,
                     multiple_bond_pairs: set[tuple[int, int]] | None = None,
                     ) -> tuple[list[dict], list[dict]]:
    """
    Stretch the Ca-N bond and place the five OH_d1 atoms to generate QA SN2 TS guesses.

    The Ca-N bond is stretched and Ca is made planar, as in an SN2 TS (see get_stretched_sn2_zmat).

    Strategy:
        1. Try the original (unmodified) Z-matrix after bond stretching.
        2. If no valid guesses are found, generate the staggered rotamers about each Ca-Y bond of the QA reactant,
           where Y is a heavy-atom neighbor of Ca other than N (via get_ca_staggered_rotamers), each placing
           a different substituent of Y anti to N, and retry Step 1 on each of them. Guesses from all rotamers
           are collected. A Y bonded to Ca within a ring is included, giving ring conformers with an exocyclic
           substituent of the ring Y anti to N (e.g., a cyclohexane ring flip placing N axial). A rotamer is
           discarded if stretching its Ca-N bond inverts an atom (see has_same_local_chirality).
        3. If still no valid guesses, search the QA reactant Z-matrix for backbone
           dihedral angles that involve all three of N, Ca, and R1.  Generate variants
           of those dihedrals using adjustment factors of ±15°, ±25°, ±35°, ±45°, ±55°
           (via generate_dihedral_variants) and retry placement on each variant.
        4. If still no valid guesses, retry with the same dihedrals flipped by 180°.

    Steps 3 and 4 are skipped for a ring Ca-N bond (ring-opening SN2).

    Note:
        For a quaternary Y (e.g., neopentyl), Step 2 does not clear the backside of Ca: every staggered
        rotamer places a Y substituent next to the attack path. A guess for such a site depends on the input
        conformer and may place O_r close to a hydrogen of that substituent.

    Args:
        initial_xyz (dict): Initial Cartesian coordinates of the QA reactant.
        xyz_indices (dict): Atom indices: Ca, N, R1, O_r, H_r, H1_w, O_w, atom_order.
        sn2_parameters (dict): QA SN2 parameters loaded from YAML.
        oh_d1 (ARCSpecies): The OH_d1 species.
        zmats_total (list[dict]): Accumulated Z-matrices to avoid duplicates.
        mol (Molecule): The QA reactant molecule, with the same atom order as ``initial_xyz``.
        threshold (float, optional): Collision detection threshold.
        multiple_bond_pairs (set[tuple[int, int]], optional): QA reactant atom pairs bonded with an order above single.

    Returns:
        tuple[list[dict], list[dict]]: The TS guess XYZ dicts and the updated Z-matrices.
    """
    infra_indices = {
        'a': xyz_indices['Ca'],
        'b': xyz_indices['N'],
        'e': xyz_indices['R1'],
        'd': None,
    }
    ring_ca_n = mol is not None and is_ring_bond(mol, mol.atoms[xyz_indices['Ca']], mol.atoms[xyz_indices['N']])
    current_zmat, zmat_indices = get_stretched_sn2_zmat(initial_xyz, infra_indices, sn2_parameters, mol)

    ts_guesses, zmats_total = process_sn2_adjustments(
        sn2_parameters, current_zmat, oh_d1, xyz_indices, zmats_total, threshold=threshold,
        multiple_bond_pairs=multiple_bond_pairs, xyz_isotopes=initial_xyz,
    )
    if ts_guesses:
        return ts_guesses, zmats_total

    rotamer_ts_guesses = []
    for rotamer_xyz in get_ca_staggered_rotamers(xyz=initial_xyz, mol=mol, ca=xyz_indices['Ca'],
                                                 n=xyz_indices['N'], threshold=threshold,
                                                 multiple_bond_pairs=multiple_bond_pairs,
                                                 include_ring_bonds=True):
        rotamer_zmat, _ = get_stretched_sn2_zmat(rotamer_xyz, infra_indices, sn2_parameters, mol)
        if not has_same_local_chirality(zmat_to_xyz(rotamer_zmat), rotamer_xyz, mol):
            logger.debug('Discarding a Ca-Y rotamer in which stretching the Ca-N bond inverted an atom.')
            continue
        ts_guesses, zmats_total = process_sn2_adjustments(
            sn2_parameters, rotamer_zmat, oh_d1, xyz_indices, zmats_total, threshold=threshold,
            multiple_bond_pairs=multiple_bond_pairs, xyz_isotopes=rotamer_xyz,
        )
        rotamer_ts_guesses.extend(ts_guesses)
    if rotamer_ts_guesses:
        return rotamer_ts_guesses, zmats_total

    matches = [] if ring_ca_n else get_matching_dihedrals(current_zmat, zmat_indices['a'], zmat_indices['b'],
                                                          zmat_indices['e'], zmat_indices['d'])
    adjustment_factors = [15, 25, 35, 45, 55]
    adjusted_zmats = []
    for indices in matches:
        adjusted_zmats.extend(generate_dihedral_variants(current_zmat, indices, adjustment_factors))

    for zmat_to_process in adjusted_zmats:
        ts_guesses, zmats_total = process_sn2_adjustments(
            sn2_parameters, zmat_to_process, oh_d1, xyz_indices, zmats_total, threshold=threshold,
            multiple_bond_pairs=multiple_bond_pairs, xyz_isotopes=initial_xyz,
        )
        if ts_guesses:
            return ts_guesses, zmats_total

    flipped_zmats = []
    for indices in matches:
        flipped_zmats.extend(generate_dihedral_variants(current_zmat, indices, adjustment_factors, flip=True))

    for zmat_to_process in flipped_zmats:
        ts_guesses, zmats_total = process_sn2_adjustments(
            sn2_parameters, zmat_to_process, oh_d1, xyz_indices, zmats_total, threshold=threshold,
            multiple_bond_pairs=multiple_bond_pairs, xyz_isotopes=initial_xyz,
        )
        if ts_guesses:
            return ts_guesses, zmats_total

    return [], zmats_total


SN2_TS_N_CA_X_ANGLE_RANGE = (90.0, 100.0)
RING_FLIP_STEPS = 12
RING_FLIP_FORCE_CONSTANT = 1.0
RING_FACE_MIN_HEIGHT = 0.2


def get_stretched_sn2_zmat(xyz: dict,
                           infra_indices: dict,
                           sn2_parameters: dict,
                           mol: Molecule,
                           ) -> tuple[dict, dict]:
    """
    Get the Z-matrix of a QA reactant with the Ca-N bond stretched towards the QA SN2 TS.

    The Ca-N bond is stretched in Cartesian coordinates before the Z-matrix is built (see stretch_xyz_bond).
    An open-chain Ca-N bond is stretched by moving the Ca side of the molecule along the N-Ca axis.
    A ring Ca-N bond (ring-opening SN2) is stretched by moving only Ca and its hydrogen atoms.
    The stretched reactant is then relaxed with MMFF94 while the Ca-N distance is held fixed and Ca is made
    planar, as in an SN2 TS, by holding each N-Ca-X angle within SN2_TS_N_CA_X_ANGLE_RANGE (90-100 degrees, i.e.,
    the Ca substituents roughly perpendicular to the N...Ca...O axis; see relax_with_fixed_distance).
    The relaxation also restores the usual lengths of the other Ca bonds changed by moving Ca.

    Args:
        xyz (dict): Cartesian coordinates of the QA reactant.
        infra_indices (dict): Atom indices: 'a' = Ca, 'b' = N, 'e' = R1, 'd' = None.
        sn2_parameters (dict): QA SN2 parameters loaded from YAML.
        mol (Molecule): The QA reactant molecule, with the same atom order as ``xyz``.

    Returns:
        tuple[dict, dict]: The stretched Z-matrix and its atom indices.
    """
    stretch = sn2_parameters['family_parameters']['qa_sn2']['stretch']
    xyz = stretch_xyz_bond(xyz, mol, infra_indices['b'], infra_indices['a'], stretch)
    xyz = relax_with_fixed_distance(xyz, mol, infra_indices['b'], infra_indices['a'],
                                    angle_range=SN2_TS_N_CA_X_ANGLE_RANGE)
    return setup_zmat_indices(xyz, infra_indices, mol=mol)


def relax_with_fixed_distance(xyz: dict,
                              mol: Molecule,
                              a: int,
                              b: int,
                              angle_range: tuple[float, float] | None = None,
                              ) -> dict:
    """
    Relax a geometry with the MMFF94 force field while holding the a-b distance fixed.

    Applied after a bond is stretched by moving one of its atoms: the other bonds of that atom return to their
    usual lengths and the surrounding atoms relax. If MMFF94 fails, the given geometry is returned unchanged.

    Args:
        xyz (dict): Cartesian coordinates.
        mol (Molecule): The molecule, with atoms ordered as in ``xyz``.
        a (int): The 0-index of the first atom.
        b (int): The 0-index of the second atom.
        angle_range (tuple[float, float], optional): If given, each a-b-X angle (X a neighbour of b not bonded to a)
                                                     is held within this range, in degrees.

    Returns:
        dict: The relaxed Cartesian coordinates.
    """
    distance = calculate_distance(coords=xyz, atoms=[a, b], index=0)

    def add_constraints(force_field):
        force_field.MMFFAddDistanceConstraint(a, b, False, distance, distance, 1.0e5)
        if angle_range is not None:
            for neighbor in mol.atoms[b].edges.keys():
                x = mol.atoms.index(neighbor)
                if x != a and not mol.has_bond(neighbor, mol.atoms[a]):
                    force_field.MMFFAddAngleConstraint(a, b, x, False, angle_range[0], angle_range[1], 1.0e3)

    try:
        return _constrained_mmff_relax(xyz, mol, add_constraints)
    except Exception as e:
        logger.debug(f'Could not relax the stretched geometry with MMFF94, keeping it as is: {e}')
        return xyz


def _constrained_mmff_relax(xyz: dict,
                            mol: Molecule,
                            add_constraints: Callable[[Any], None],
                            ) -> dict:
    """
    Relax a geometry with the MMFF94 force field under constraints, keeping the atom order.

    Args:
        xyz (dict): Cartesian coordinates.
        mol (Molecule): The molecule, with atoms ordered as in ``xyz``.
        add_constraints (Callable[[Any], None]): Adds the constraints to the RDKit MMFF94 force field it is given.

    Raises:
        ValueError: If MMFF94 atom typing fails or the optimization does not converge within 10 x 1000 iterations.

    Returns:
        dict: The relaxed Cartesian coordinates.
    """
    conf, rd_mol = rdkit_conf_from_mol(mol=mol, xyz=xyz)
    mmff_properties = AllChem.MMFFGetMoleculeProperties(rd_mol)
    if mmff_properties is None:
        raise ValueError('MMFF94 atom typing failed')
    force_field = AllChem.MMFFGetMoleculeForceField(rd_mol, mmff_properties, confId=conf.GetId())
    add_constraints(force_field)
    force_field.Initialize()
    not_converged = 1
    for _ in range(10):
        not_converged = force_field.Minimize(maxIts=1000)
        if not not_converged:
            break
    if not_converged:
        raise ValueError('MMFF94 optimization did not converge')
    positions = force_field.Positions()
    return {'symbols': xyz['symbols'], 'isotopes': xyz['isotopes'],
            'coords': tuple(tuple(positions[3 * i: 3 * i + 3]) for i in range(len(xyz['symbols'])))}


def get_ca_staggered_rotamers(xyz: dict,
                              mol: Molecule,
                              ca: int,
                              n: int,
                              threshold: float = 0.8,
                              multiple_bond_pairs: set[tuple[int, int]] | None = None,
                              tolerance: float = 5.0,
                              include_ring_bonds: bool = False,
                              screen_before_relax: bool = True,
                              ) -> list[dict]:
    """
    Generate staggered rotamers about the Ca-Y bond(s) of a QA reactant, each placing one Y substituent anti to N.

    Y is any heavy-atom neighbor of Ca other than N (not necessarily carbon). In each rotamer, a different
    substituent X of Y is anti to N (dihedral N-Ca-Y-X = 180°), the Y substituent position closest to the
    backside of Ca.

    A Y is skipped if the Ca-Y bond is in a ring (unless ``include_ring_bonds``) or if Y has no substituents other
    than Ca; a substituent X collinear with Ca-Y (e.g., an alkyne) is not considered. The Y side of each Ca-Y bond is
    rotated rigidly about the Ca-Y axis, the rest of the molecule is kept in place, and the atom order is preserved.
    If Ca has several such Y atoms, all combinations of their rotamers are generated. Combinations in which
    every chosen X is already anti to N (within ``tolerance``) reproduce the input conformer and are skipped.

    Each rotamer is relaxed with the MMFF94 force field while every chosen
    N-Ca-Y-X dihedral is constrained at 180°, keeping the atom order. If the force field cannot be set up
    or the optimization fails or does not converge, the rigid rotamer is kept.

    With ``include_ring_bonds``, a Y bonded to Ca within a ring is also considered, with its exocyclic substituents
    as X (e.g., the hydrogen of a ring CH(CH3) group). If N is not in a ring with Ca and Y, only an X trans to N is
    considered, since an X cis to N cannot be anti to N. For a ring Ca-Y bond, the conformer is obtained by constrained
    MMFF94 relaxations alone (a ring flip, e.g., equatorial to axial), moving the dihedral to 180° in RING_FLIP_STEPS
    steps, and is discarded if a relaxation fails. A ring flip uses a weak constraint (RING_FLIP_FORCE_CONSTANT), since
    a stiff one can distort the ring.

    A rotamer is discarded if the relaxation inverted an atom (see has_same_local_chirality) or if it fails the
    collision screen (colliding_atoms), which is applied to the relaxed rotamer and, with ``screen_before_relax``,
    also to the rigid one.

    Args:
        xyz (dict): The Cartesian coordinates of the QA reactant.
        mol (Molecule): The QA reactant molecule, with the same atom order as ``xyz``.
        ca (int): The 0-index of Ca, the carbon attacked by the nucleophile.
        n (int): The 0-index of the leaving N.
        threshold (float, optional): The collision threshold passed to colliding_atoms.
        multiple_bond_pairs (set[tuple[int, int]], optional): Atom pairs bonded with an order above single.
        tolerance (float, optional): The deviation in degrees from 180° within which X is considered already anti to N.
        include_ring_bonds (bool, optional): Whether to also consider a Y bonded to Ca within a ring.
        screen_before_relax (bool, optional): Whether to also apply the collision screen before the MMFF94 relaxation.

    Returns:
        list[dict]: The Cartesian coordinates of the non-colliding (relaxed) rotamers,
                    ordered by the Y and X atom indices.
    """
    ca_atom = mol.atoms[ca]
    y_options = list()
    for y_atom in sorted(ca_atom.edges.keys(), key=lambda atom: mol.atoms.index(atom)):
        y = mol.atoms.index(y_atom)
        ring_y = is_ring_bond(mol, ca_atom, y_atom)
        if y == n or y_atom.is_hydrogen() or (ring_y and not include_ring_bonds):
            continue
        x_indices = sorted(mol.atoms.index(atom) for atom in y_atom.edges.keys() if atom is not ca_atom
                           and not (ring_y and is_ring_bond(mol, y_atom, atom)))
        x_indices = [x for x in x_indices if not is_angle_linear(calculate_angle(xyz, [ca, y, x], index=0))]
        if ring_y:
            rings = [ring for ring in mol.get_smallest_set_of_smallest_rings() if ca_atom in ring and y_atom in ring]
            if not any(mol.atoms[n] in ring for ring in rings):
                ring = min(rings, key=len)
                x_indices = [x for x in x_indices if is_trans_on_ring(xyz, mol, ring, ca, n, y, x)]
        if not x_indices:
            continue
        y_side = None if ring_y else sorted(set(determine_top_group_indices(mol=mol, atom1=ca_atom, atom2=y_atom,
                                                                            index=0)[0]))
        options = list()
        for x in x_indices:
            rotation = (180.0 - calculate_dihedral_angle(xyz, [n, ca, y, x], index=0)) % 360.0
            if min(rotation, 360.0 - rotation) < tolerance:
                rotation = 0.0
            options.append((y, x, y_side, rotation))
        y_options.append(options)

    rotamers = list()
    for combination in itertools.product(*y_options):
        if all(rotation == 0.0 for _, _, _, rotation in combination):
            continue
        coords = [tuple(coord) for coord in xyz['coords']]
        for y, _, y_side, rotation in combination:
            if rotation != 0.0 and y_side is not None:
                axis = unit_vector([coords[y][i] - coords[ca][i] for i in range(3)])
                apply_rodrigues_rotation(coords=coords, axis_origin=coords[ca], axis_unit=axis,
                                         angle_rad=math.radians(rotation), indices=y_side)
        rotamer = {'symbols': xyz['symbols'], 'isotopes': xyz['isotopes'], 'coords': tuple(coords)}
        if screen_before_relax and colliding_atoms(rotamer, threshold=threshold,
                                                   multiple_bond_pairs=multiple_bond_pairs):
            continue

        ring_flip = any(y_side is None and rotation != 0.0 for _, _, y_side, rotation in combination)
        force_constant = RING_FLIP_FORCE_CONSTANT if ring_flip else 1.0e4

        def add_constraints(force_field, fraction=1.0):
            for y, x, y_side, rotation in combination:
                remaining = (1 - fraction) * get_angle_in_180_range(rotation) if y_side is None else 0.0
                angle = 180.0 - remaining if remaining >= 0 else -180.0 - remaining
                force_field.MMFFAddTorsionConstraint(n, ca, y, x, False, angle, angle, force_constant)

        try:
            for step in range(1, RING_FLIP_STEPS if ring_flip else 1):
                rotamer = _constrained_mmff_relax(rotamer, mol, functools.partial(add_constraints,
                                                                                  fraction=step / RING_FLIP_STEPS))
            rotamer = _constrained_mmff_relax(rotamer, mol, add_constraints)
        except Exception as e:
            if ring_flip:
                logger.debug(f'Could not relax a ring Ca-Y conformer with MMFF94, discarding it: {e}')
                continue
            logger.debug(f'Could not relax a Ca-Y rotamer with MMFF94, keeping the rigid rotamer: {e}')
        if not has_same_local_chirality(rotamer, xyz, mol):
            logger.debug('Discarding a Ca-Y rotamer in which the MMFF94 relaxation inverted an atom.')
            continue
        if colliding_atoms(rotamer, threshold=threshold, multiple_bond_pairs=multiple_bond_pairs):
            continue
        rotamers.append(rotamer)
    return rotamers


def is_trans_on_ring(xyz: dict,
                     mol: Molecule,
                     ring: list,
                     atom_1: int,
                     substituent_1: int,
                     atom_2: int,
                     substituent_2: int,
                     ) -> bool:
    """
    Check whether two exocyclic substituents of two ring atoms are on opposite faces of the ring.

    The face of a substituent is its position along the ring normal relative to the other exocyclic substituent
    of the same ring atom, or relative to the ring atom if it has no other. A substituent within RING_FACE_MIN_HEIGHT
    (in Angstrom) of this reference (e.g., the hydrogen of an sp2 ring atom) is on neither face.

    Args:
        xyz (dict): The Cartesian coordinates.
        mol (Molecule): The molecule, with the same atom order as ``xyz``.
        ring (list): The Atom objects of the ring.
        atom_1 (int): The 0-index of the first ring atom.
        substituent_1 (int): The 0-index of the substituent of the first ring atom.
        atom_2 (int): The 0-index of the second ring atom.
        substituent_2 (int): The 0-index of the substituent of the second ring atom.

    Returns:
        bool: Whether the substituents are trans.
    """
    coords = np.array(xyz['coords'], dtype=float)
    ring_coords = coords[[mol.atoms.index(atom) for atom in ring]]
    normal = np.linalg.svd(ring_coords - ring_coords.mean(axis=0))[2][-1]

    def get_height(atom: int, substituent: int) -> float:
        others = [mol.atoms.index(neighbor) for neighbor in mol.atoms[atom].edges.keys()
                  if neighbor not in ring and mol.atoms.index(neighbor) != substituent]
        return float(np.dot(coords[substituent] - coords[others[0] if others else atom], normal))

    height_1, height_2 = get_height(atom_1, substituent_1), get_height(atom_2, substituent_2)
    return height_1 * height_2 < 0 and min(abs(height_1), abs(height_2)) > RING_FACE_MIN_HEIGHT


def has_same_local_chirality(xyz_1: dict,
                             xyz_2: dict,
                             mol: Molecule,
                             ) -> bool:
    """
    Check whether every four-coordinate atom has the same arrangement of its neighbors in two geometries.
    An atom bonded to two hydrogens of the same isotope is not compared, since swapping them gives the same molecule.

    Args:
        xyz_1 (dict): The first Cartesian coordinates.
        xyz_2 (dict): The second Cartesian coordinates.
        mol (Molecule): The molecule, with the same atom order as both geometries.

    Returns:
        bool: Whether none of the compared atoms is inverted between the geometries.
    """
    for i, atom in enumerate(mol.atoms):
        h_isotopes = [neighbor.element.isotope for neighbor in atom.edges.keys() if neighbor.is_hydrogen()]
        if len(atom.edges) == 4 and len(h_isotopes) == len(set(h_isotopes)) \
                and get_local_chirality(xyz_1['coords'], mol, i) != get_local_chirality(xyz_2['coords'], mol, i):
            return False
    return True


def process_sn2_adjustments(sn2_parameters: dict,
                             initial_zmat: dict,
                             oh_d1: 'ARCSpecies',
                             xyz_indices: dict,
                             zmats_total: list[dict],
                             threshold: float = 0.8,
                             multiple_bond_pairs: set[tuple[int, int]] | None = None,
                             xyz_isotopes: dict | None = None,
                             ) -> tuple[list[dict], list[dict]]:
    """
    Build internal coordinate arrays and invoke TS guess generation for QA SN2.

    The five OH_d1 atoms (O_r, H_r, O_w, H1_w, H2_w) are placed sequentially
    using internal coordinates derived from the QA reactant geometry and YAML parameters.

    Internal coordinate definitions (L-M-N-X convention, X = new atom):
        - O_r:  r(Ca-O_r),    a(N-Ca-O_r),      d(R1-N-Ca-O_r)
        - H_r:  r(O_r-H_r),   a(Ca-O_r-H_r),    d(N-Ca-O_r-H_r)   [scanned over hr_dihedral_scan_values]
        - H1_w: r(O_r-H1_w),  a(H_r-O_r-H1_w),  d(Ca-H_r-O_r-H1_w)   [H-bond bridge: O_r accepts H1_w]
        - O_w:  r(H1_w-O_w),  a(O_r-H1_w-O_w),  d(H_r-O_r-H1_w-O_w)
        - H2_w: r(O_w-H2_w),  a(H1_w-O_w-H2_w), d(O_r-H1_w-O_w-H2_w)

    Args:
        sn2_parameters (dict): QA SN2 parameters loaded from YAML.
        initial_zmat (dict): Z-matrix of the QA reactant after Ca-N bond stretching.
        oh_d1 (ARCSpecies): The OH_d1 species.
        xyz_indices (dict): Dictionary of atom indices.
        zmats_total (list[dict]): Accumulated Z-matrices.
        multiple_bond_pairs (set[tuple[int, int]], optional): QA reactant atom pairs bonded with an order above single.
        xyz_isotopes (dict, optional): Coordinates of the QA reactant whose isotopes are given to the atoms of
                                       ``initial_zmat``, in the atom order used to create it.

    Returns:
        tuple[list[dict], list[dict]]: Generated TS guess XYZ dicts and updated Z-matrices.
    """
    Ca_xyz   = xyz_indices['Ca']
    N_xyz    = xyz_indices['N']
    R1_xyz   = xyz_indices['R1']
    O_r_seq  = xyz_indices['O_r']
    H_r_seq  = xyz_indices['H_r']
    H1_w_seq = xyz_indices['H1_w']
    O_w_seq  = xyz_indices['O_w']

    r_atoms = [Ca_xyz, O_r_seq, O_r_seq,  H1_w_seq, O_w_seq]
    a_atoms = [
        [N_xyz,   Ca_xyz ],
        [Ca_xyz,  O_r_seq],
        [H_r_seq, O_r_seq],
        [O_r_seq, H1_w_seq],
        [H1_w_seq, O_w_seq],
    ]
    d_atoms = [
        [R1_xyz,  N_xyz,    Ca_xyz  ],
        [N_xyz,   Ca_xyz,   O_r_seq ],
        [Ca_xyz,  H_r_seq,  O_r_seq ],
        [H_r_seq, O_r_seq,  H1_w_seq],
        [O_r_seq, H1_w_seq, O_w_seq ],
    ]

    params = sn2_parameters['family_parameters']['qa_sn2']
    r_value = params['r_value']
    a_value = params['a_value']
    d_values = params['d_values']

    return place_oh_d1_cluster(zmat_to_xyz(initial_zmat, xyz_isotopes=xyz_isotopes), oh_d1, r_atoms, a_atoms, d_atoms,
                               r_value, a_value, d_values, zmats_total, xyz_indices, threshold=threshold,
                               multiple_bond_pairs=multiple_bond_pairs,
                               scan_values={1: params['hr_dihedral_scan_values']})


def place_oh_d1_cluster(initial_xyz: dict,
                        oh_d1: 'ARCSpecies',
                        r_atoms: list[int],
                        a_atoms: list[list[int]],
                        d_atoms: list[list[int]],
                        r_value: list[float],
                        a_value: list[float],
                        d_values: list[list],
                        zmats_total: list[dict],
                        xyz_indices: dict,
                        threshold: float = 0.8,
                        multiple_bond_pairs: set[tuple[int, int]] | None = None,
                        scan_values: dict[int, list[float]] | None = None,
                        check_ts_bonds_func: Callable[[dict], bool] | None = None,
                        ) -> tuple[list[dict], list[dict]]:
    """
    Generate Cartesian TS guesses by sequentially placing the five OH_d1 atoms onto a QA reactant.
    Shared by the QA SN2 and the QA Hofmann elimination families.

    Each 'scan' entry of a d_values row is expanded by substituting each value from the respective
    ``scan_values`` list, so each YAML row produces a candidate geometry per combination of scanned values.
    A guess is a duplicate if its Z-matrix matches an existing one, including the isotope of each atom in
    Z-matrix atom order (e.g., abstracting the D or an H of a CH2D group gives two distinct guesses).

    Args:
        initial_xyz (dict): XYZ of the QA reactant after Ca-N bond stretching.
        oh_d1 (ARCSpecies): Provides element symbols for each atom to place.
        r_atoms (list[int]): Reference atom index for each of the 5 placements.
        a_atoms (list[list[int]]): Angle-defining atom pairs for each placement.
        d_atoms (list[list[int]]): Dihedral-defining atom triplets for each placement.
        r_value (list[float]): Bond distances for each placement.
        a_value (list[float]): Bond angles for each placement.
        d_values (list[list]): Dihedral rows from YAML; index 1 may be 'scan'.
        zmats_total (list[dict]): Existing Z-matrices (duplicate filter).
        xyz_indices (dict): Must contain O_r, H_r, H1_w, O_w, Ca, atom_order keys.
        threshold (float, optional): Collision detection threshold. Defaults to 0.8.
        multiple_bond_pairs (set[tuple[int, int]], optional): QA reactant atom pairs bonded with an order above single.
        scan_values (dict[int, list[float]], optional): Values to scan per 'scan' column of d_values,
                                                         keyed by the column index. Required if d_values has
                                                         'scan' entries.
        check_ts_bonds_func (Callable[[dict], bool], optional): Validates the bonding of a TS guess.
                                                                 Defaults to the QA SN2 bond check.

    Returns:
        tuple[list[dict], list[dict]]: Accepted TS guess XYZ dicts and updated Z-matrices.
    """
    xyz_guesses = []
    O_r_seq  = xyz_indices['O_r']
    H_r_seq  = xyz_indices['H_r']
    H1_w_seq = xyz_indices['H1_w']
    O_w_seq  = xyz_indices['O_w']
    Ca_xyz   = xyz_indices['Ca']
    atom_order = xyz_indices['atom_order']
    scan_values = scan_values or dict()
    if check_ts_bonds_func is None:
        check_ts_bonds_func = lambda xyz: check_sn2_ts_bonds(xyz, [O_r_seq, H_r_seq, Ca_xyz, H1_w_seq, O_w_seq])
    n_qa = len(initial_xyz['symbols'])

    for d_value_row in d_values:
        scan_columns = [i for i, d_val in enumerate(d_value_row) if d_val == 'scan']

        for scanned_dihedrals in itertools.product(*[scan_values[i] for i in scan_columns]):
            expanded_row = list(d_value_row)
            for i, dihedral in zip(scan_columns, scanned_dihedrals):
                expanded_row[i] = dihedral

            xyz_guess = copy.deepcopy(initial_xyz)
            failed = False
            for i in range(5):
                xyz_guess = add_atom_to_xyz_using_internal_coords(
                    xyz=xyz_guess,
                    element=oh_d1.mol.atoms[atom_order[i]].element.symbol,
                    r_index=r_atoms[i],
                    a_indices=a_atoms[i],
                    d_indices=d_atoms[i],
                    r_value=r_value[i],
                    a_value=a_value[i],
                    d_value=expanded_row[i],
                )
                if xyz_guess is None:
                    failed = True
                    break
            if failed:
                continue

            are_valid_bonds = check_ts_bonds_func(xyz_guess)
            colliding = colliding_atoms(xyz_guess, threshold=threshold, multiple_bond_pairs=multiple_bond_pairs) \
                or has_cluster_contact_clash(xyz_guess, n_qa=n_qa, o_r=O_r_seq)
            zmat_guess = xyz_to_zmat(xyz_guess)
            zmat_guess['isotopes'] = tuple(xyz_guess['isotopes'][zmat_guess['map'][i]]
                                           if isinstance(zmat_guess['map'][i], int) else None
                                           for i in range(len(zmat_guess['symbols'])))
            duplicate = any(existing.get('isotopes') == zmat_guess['isotopes'] and compare_zmats(existing, zmat_guess)
                            for existing in zmats_total)

            if not colliding and not duplicate and are_valid_bonds:
                xyz_guesses.append(xyz_guess)
                zmats_total.append(zmat_guess)

            else:
                logger.debug(f"Rejected TS guess with scanned dihedrals {scanned_dihedrals}°: "
                             f"{xyz_guess if colliding else ''}; ")

    return xyz_guesses, zmats_total


QA_CLUSTER_VDW_CONTACT_FRACTION = 0.6


def has_cluster_contact_clash(xyz: dict,
                              n_qa: int,
                              o_r: int,
                              fraction: float = QA_CLUSTER_VDW_CONTACT_FRACTION,
                              ) -> bool:
    """
    Check whether H_r or the water of the OH_d1 cluster in a QA TS guess is placed inside the QA reactant.

    The distance of each cluster atom except O_r to each QA atom is compared with ``fraction`` of the sum of their
    van der Waals radii. Contacts of O_r are not checked.

    Args:
        xyz (dict): The TS guess, with the QA reactant atoms first (indices below ``n_qa``) and the cluster after them.
        n_qa (int): The number of QA reactant atoms.
        o_r (int): The index of O_r in ``xyz``.
        fraction (float, optional): The fraction of the vdW radii sum below which a contact is a clash.

    Returns:
        bool: Whether H_r or a water atom clashes with a QA atom.
    """
    periodic_table = Chem.GetPeriodicTable()
    dmat, symbols = xyz_to_dmat(xyz), xyz['symbols']
    radii = [periodic_table.GetRvdw(symbol) for symbol in symbols]
    for i in range(n_qa, len(symbols)):
        if i == o_r:
            continue
        for j in range(n_qa):
            if dmat[i][j] < fraction * (radii[i] + radii[j]):
                return True
    return False


def check_sn2_ts_bonds(xyz_guess: dict, atom_indices: list[int]) -> bool:
    """
    Validate the bonding geometry of a QA SN2 TS guess.

    Checks:
        1. O_r's nearest heavy atom is Ca (forming C-O bond dominates).
        2. H_r's nearest atom is O_r (O-H bond intact).
        3. H1_w's nearest atom is O_w (covalent O_w-H1_w ~1.0 Å) and nearest heavy atom after O_w is O_r
           (H-bond ···O_r).
        4. H2_w's nearest atom is O_w (covalent O_w-H2_w bond ~0.96 Å).
        5. O_w's two nearest atoms are H1_w and H2_w (both covalent bonds intact).

    Args:
        xyz_guess (dict): The TS guess coordinates.
        atom_indices (list[int]): [O_r_seq, H_r_seq, Ca_xyz, H1_w_seq, O_w_seq].

    Returns:
        bool: True if all checks pass.
    """
    O_r_seq, H_r_seq, Ca_xyz, H1_w_seq, O_w_seq = atom_indices
    H2_w_seq = O_w_seq + 1

    o_r_bonds = sorted_distances_of_atom(xyz_guess, O_r_seq)
    for bond_idx, _ in o_r_bonds:
        if bond_idx == Ca_xyz:
            break
        if xyz_guess['symbols'][bond_idx] != 'H':
            return False

    h_r_bonds = sorted_distances_of_atom(xyz_guess, H_r_seq)
    if h_r_bonds[0][0] != O_r_seq:
        return False

    h1_w_bonds = sorted_distances_of_atom(xyz_guess, H1_w_seq)
    if h1_w_bonds[0][0] != O_w_seq:
        return False
    h1_w_heavy = [idx for idx, _ in h1_w_bonds if xyz_guess['symbols'][idx] != 'H']
    if len(h1_w_heavy) < 2 or h1_w_heavy[1] != O_r_seq:
        return False

    h2_w_bonds = sorted_distances_of_atom(xyz_guess, H2_w_seq)
    if h2_w_bonds[0][0] != O_w_seq:
        return False

    o_w_bonds = sorted_distances_of_atom(xyz_guess, O_w_seq)
    o_w_nearest_two = {o_w_bonds[0][0], o_w_bonds[1][0]}
    if o_w_nearest_two != {H1_w_seq, H2_w_seq}:
        return False

    return True


def qa_hofmann(reaction: 'ARCReaction') -> tuple[list[dict], list[str]]:
    """
    Generate TS guesses for reactions of the ARC "qa_hofmann" (QA Hofmann E2 elimination) family.

    Each product dictionary of the family corresponds to a single beta hydrogen (Hb) abstracted by the hydroxide.
    For each Hb, a QA reactant conformer with Hb anti-periplanar to the leaving N is used,
    the reaction-centre bonds are adjusted, and the OH_d1 atoms are placed onto Hb.

    Args:
        reaction (ARCReaction): The reaction to process.

    Returns:
        Tuple containing:
            - list[dict]: Cartesian coordinates of TS guesses.
            - list[str]: Reaction family label per guess.
    """
    return qa_ts_guesses(reaction,
                         family='qa_hofmann',
                         parameters_file='qa_hofmann_parameters.yml',
                         no_products_message='No qa_hofmann family products found for the reaction.',
                         extract_indices=extract_hofmann_reactant_and_indices,
                         build_guesses=build_hofmann_site_guesses,
                         site_filter=filter_unique_hofmann_sites,
                         )


def filter_unique_hofmann_sites(reaction: 'ARCReaction', product_dicts: list[dict], qa_xyz: dict) -> list[dict]:
    """
    Keep the QA Hofmann elimination product dictionaries that abstract a unique beta hydrogen
    (see get_unique_hofmann_product_dicts) and, for a ring Ca-Cb bond, can reach an anti-periplanar geometry
    when another beta hydrogen of the same Cb can (see get_ring_anti_periplanar_hofmann_sites).

    Args:
        reaction (ARCReaction): The reaction.
        product_dicts (list[dict]): The qa_hofmann family product dictionaries.
        qa_xyz (dict): The (stereo-consistent) Cartesian coordinates of the QA reactant.

    Returns:
        list[dict]: The product dictionaries with a unique abstracted Hb that can reach an E2 geometry.
    """
    main_reactant, _ = get_qa_and_oh_d1(reaction)
    product_dicts = get_unique_hofmann_product_dicts(product_dicts, main_reactant, xyz=qa_xyz)
    return get_ring_anti_periplanar_hofmann_sites(product_dicts, main_reactant.mol, qa_xyz)


def get_ring_anti_periplanar_hofmann_sites(product_dicts: list[dict],
                                           mol: Molecule,
                                           xyz: dict,
                                           tolerance: float = 30.0,
                                           ) -> list[dict]:
    """
    Remove the QA Hofmann sites whose beta hydrogen (Hb) on a ring Cb can never be anti-periplanar to the leaving N
    while another Hb of the same Cb can.

    For a ring Ca-Cb bond, an Hb can be anti if it is anti in the input conformer or in the ring conformer
    of get_ring_anti_periplanar_conformer (e.g., the Hb trans to N is trans-diaxial in a cyclohexane chair, while
    the Hb cis to N stays near gauche). When no Hb of a Cb can be anti (e.g., a strained or bridged ring),
    all its Hb are kept. An Hb is only compared with the Hb of the same Ca, Cb, and isotope.
    Sites with an open-chain Ca-Cb bond are kept.

    Args:
        product_dicts (list[dict]): The qa_hofmann family product dictionaries.
        mol (Molecule): The QA reactant molecule, with the same atom order as ``xyz``.
        xyz (dict): The Cartesian coordinates of the QA reactant.
        tolerance (float, optional): The deviation in degrees from 180 degrees within which Hb is considered anti to N.

    Returns:
        list[dict]: The product dictionaries without the Hb that cannot be anti when another Hb of its Cb can.
    """
    best_dihedrals = list()
    for product_dict in product_dicts:
        label_map = product_dict['r_label_map']
        ca, n, cb, hb = label_map['*1'], label_map['*2'], label_map['*3'], label_map['*4']
        if not is_ring_bond(mol, mol.atoms[ca], mol.atoms[cb]):
            best_dihedrals.append(None)
            continue
        dihedral_indices = [n, ca, cb, hb]
        dihedral = abs(get_angle_in_180_range(calculate_dihedral_angle(xyz, dihedral_indices, index=0)))
        if not is_anti_periplanar(dihedral, tolerance):
            ring_conformer = get_ring_anti_periplanar_conformer(xyz, mol, dihedral_indices)
            if ring_conformer is not None:
                dihedral = abs(get_angle_in_180_range(calculate_dihedral_angle(ring_conformer, dihedral_indices,
                                                                               index=0)))
        best_dihedrals.append(dihedral)
    def channel(product_dict: dict) -> tuple[int, int, int]:
        """The (Ca, Cb, Hb isotope) of a product dictionary."""
        label_map = product_dict['r_label_map']
        return label_map['*1'], label_map['*3'], xyz['isotopes'][label_map['*4']]

    anti_channels = {channel(product_dict) for product_dict, dihedral in zip(product_dicts, best_dihedrals)
                     if dihedral is not None and is_anti_periplanar(dihedral, tolerance)}
    return [product_dict for product_dict, dihedral in zip(product_dicts, best_dihedrals)
            if dihedral is None or is_anti_periplanar(dihedral, tolerance)
            or channel(product_dict) not in anti_channels]


def build_hofmann_site_guesses(hofmann_parameters: dict,
                               main_reactant: 'ARCSpecies',
                               oh_d1: 'ARCSpecies',
                               initial_xyz: dict,
                               xyz_indices: dict,
                               zmats_total: list[dict],
                               threshold: float,
                               multiple_bond_pairs: set[tuple[int, int]],
                               ) -> tuple[list[dict], list[dict]]:
    """
    Build the QA Hofmann elimination TS guesses of one abstracted beta hydrogen (Hb):
    the reaction centre of each QA reactant conformer with Hb anti-periplanar to N is adjusted
    and the OH_d1 atoms are placed onto Hb (see process_hofmann_adjustments).

    Args:
        hofmann_parameters (dict): QA Hofmann elimination parameters loaded from YAML.
        main_reactant (ARCSpecies): The QA reactant.
        oh_d1 (ARCSpecies): The OH_d1 species.
        initial_xyz (dict): Cartesian coordinates of the QA reactant.
        xyz_indices (dict): Atom indices of the site.
        zmats_total (list[dict]): Accumulated Z-matrices (duplicate filter).
        threshold (float): Collision detection threshold.
        multiple_bond_pairs (set[tuple[int, int]]): QA reactant atom pairs bonded with an order above single.

    Returns:
        tuple[list[dict], list[dict]]: The TS guess XYZ dicts and the updated Z-matrices.
    """
    site_guesses = list()
    pi_activated = is_pi_activated_beta_carbon(main_reactant.mol, xyz_indices['Cb'], xyz_indices['Ca'],
                                               multiple_bond_pairs)
    for conformer_xyz in get_hofmann_anti_periplanar_conformers(initial_xyz, main_reactant.mol, xyz_indices,
                                                                threshold=threshold,
                                                                multiple_bond_pairs=multiple_bond_pairs):
        xyz_guesses, zmats_total = process_hofmann_adjustments(
            hofmann_parameters, conformer_xyz, main_reactant.mol, oh_d1, xyz_indices, zmats_total,
            pi_activated=pi_activated, threshold=threshold, multiple_bond_pairs=multiple_bond_pairs,
        )
        site_guesses.extend(xyz_guesses)
    return site_guesses, zmats_total


def get_unique_hofmann_product_dicts(product_dicts: list[dict],
                                     spc: 'ARCSpecies',
                                     xyz: dict | None = None,
                                     ) -> list[dict]:
    """
    Remove QA Hofmann elimination product dictionaries that abstract an equivalent beta hydrogen.

    Two (Ca, Cb) pairs are equivalent if their atoms are constitutionally equivalent (same canonical rank
    without tie breaking), and only the first pair of each equivalence class is kept.
    If the QA reactant has a chiral centre, all pairs are kept (constitutionally equivalent pairs may be
    diastereotopic).
    A single Hb is kept for a methyl Cb. The hydrogens of a methylene or methine Cb (possibly diastereotopic,
    giving E/Z alkenes) are all kept.
    The equivalence ranks include the isotopes of the reactant coordinates, and a single Hb of each isotope
    is kept for a methyl Cb.

    Args:
        product_dicts (list[dict]): The qa_hofmann family product dictionaries.
        spc (ARCSpecies): The QA reactant (its atom indices are those of the r_label_map).
        xyz (dict, optional): The QA reactant coordinates (chirality and isotopes), ``spc.get_xyz()`` by default.

    Returns:
        list[dict]: The product dictionaries with a unique abstracted Hb.
    """
    mol = spc.mol
    xyz = xyz or spc.get_xyz()
    chiral = get_number_of_chiral_centers(spc.label, mol, xyz=xyz, just_get_the_number=True) > 0
    isotopes = xyz['isotopes']
    rd_mol = to_rdkit_mol(mol=mol, remove_h=False)
    for rd_atom, isotope in zip(rd_mol.GetAtoms(), isotopes):
        rd_atom.SetIsotope(isotope)
    ranks = list(Chem.CanonicalRankAtoms(rd_mol, breakTies=False))
    kept_pairs, kept_methyl_hbs, unique_product_dicts = dict(), set(), list()
    for product_dict in product_dicts:
        ca, cb = product_dict['r_label_map']['*1'], product_dict['r_label_map']['*3']
        pair_class = (ca, cb) if chiral else (ranks[ca], ranks[cb])
        if kept_pairs.setdefault(pair_class, (ca, cb)) != (ca, cb):
            continue
        if sum(atom.is_hydrogen() for atom in mol.atoms[cb].edges.keys()) == 3:
            methyl_hb = (cb, isotopes[product_dict['r_label_map']['*4']])
            if methyl_hb in kept_methyl_hbs:
                continue
            kept_methyl_hbs.add(methyl_hb)
        unique_product_dicts.append(product_dict)
    return unique_product_dicts


def extract_hofmann_reactant_and_indices(reaction: 'ARCReaction',
                                         product_dict: dict,
                                         ) -> tuple['ARCSpecies', 'ARCSpecies', dict]:
    """
    Extract reactant molecules and relevant atomic indices for a QA Hofmann elimination reaction.

    Atom map of the TS structure::

        N — Ca — Cb — Hb ··· O_r — H_r
                 |           ·
                 R1          H1_w — O_w — H2_w

    Description:
        - Ca (*1): Alpha carbon, loses the leaving N.
        - N (*2): Quaternary ammonium nitrogen, leaving group.
        - Cb (*3): Beta carbon, loses Hb and forms the C=C bond with Ca.
        - Hb (*4): Beta hydrogen, abstracted by O_r (anti-periplanar to N).
        - O_r (*5): Hydroxide oxygen, the base.
        - H_r: Hydrogen on O_r.
        - O_w, H1_w, H2_w: Water molecule of OH_d1, H1_w is H-bonded to O_r.
        - R1: Most electronegative neighbor of Cb other than Hb (geometry reference).

    Args:
        reaction: An ARCReaction instance.
        product_dict: Dictionary of reaction product information with atom mappings.

    Returns:
        Tuple containing:
            - ARCSpecies: The QA reactant
            - ARCSpecies: The OH_d1 species
            - dict: xyz_indices with keys Ca, N, Cb, Hb, R1, O_r, H_r, H1_w, O_w, atom_order
    """
    main_reactant, oh_d1 = get_qa_and_oh_d1(reaction)
    Ca_xyz = product_dict['r_label_map']['*1']
    N_xyz = product_dict['r_label_map']['*2']
    Cb_xyz = product_dict['r_label_map']['*3']
    Hb_xyz = product_dict['r_label_map']['*4']
    O_r_xyz = product_dict['r_label_map']['*5']

    R1_xyz, _ = get_neighbors_by_electronegativity(main_reactant, Cb_xyz, Hb_xyz, two_neighbors=False)

    n_qa = len(main_reactant.mol.atoms)
    xyz_indices = {
        'Ca':   Ca_xyz,
        'N':    N_xyz,
        'Cb':   Cb_xyz,
        'Hb':   Hb_xyz,
        'R1':   R1_xyz,
        'O_r':  n_qa,
        'H_r':  n_qa + 1,
        'H1_w': n_qa + 2,
        'O_w':  n_qa + 3,
        'atom_order': get_oh_d1_atom_order(oh_d1, O_r_xyz - n_qa),
    }
    return main_reactant, oh_d1, xyz_indices


def is_pi_activated_beta_carbon(mol: Molecule,
                                cb: int,
                                ca: int,
                                multiple_bond_pairs: set[tuple[int, int]],
                                ) -> bool:
    """
    Check whether a beta carbon is conjugated to a pi system, i.e., whether a neighbor of Cb (other than Ca)
    is in a multiple bond (e.g., an aryl, C=O, C=C, or C#N group).

    Args:
        mol (Molecule): The QA reactant molecule.
        cb (int): The 0-index of the beta carbon.
        ca (int): The 0-index of the alpha carbon.
        multiple_bond_pairs (set[tuple[int, int]]): Atom pairs bonded with an order above single.

    Returns:
        bool: Whether a neighbor of Cb other than Ca is in a multiple bond.
    """
    pi_atoms = {index for pair in multiple_bond_pairs for index in pair}
    return any(mol.atoms.index(neighbor) in pi_atoms
               for neighbor in mol.atoms[cb].edges.keys() if mol.atoms.index(neighbor) != ca)


def is_anti_periplanar(dihedral: float, tolerance: float = 30.0) -> bool:
    """
    Check whether a dihedral angle is anti-periplanar, i.e., within ``tolerance`` of 180 degrees
    (inclusive, at a precision of 0.1 degree).

    Args:
        dihedral (float): The dihedral angle in degrees.
        tolerance (float, optional): The largest deviation in degrees from 180 degrees.

    Returns:
        bool: Whether the dihedral is anti-periplanar.
    """
    return round(abs(get_angle_in_180_range(dihedral)), 1) >= 180.0 - tolerance


def get_hofmann_anti_periplanar_conformers(xyz: dict,
                                           mol: Molecule,
                                           xyz_indices: dict,
                                           threshold: float = 0.8,
                                           multiple_bond_pairs: set[tuple[int, int]] | None = None,
                                           tolerance: float = 30.0,
                                           ) -> list[dict]:
    """
    Get QA reactant conformers with the beta hydrogen (Hb) anti-periplanar to the leaving N
    (Hb-Cb-Ca-N dihedral = 180°), the geometry required for an E2 elimination.

    If Hb is already anti to N in the input conformer (within ``tolerance``), only the input conformer is returned.
    Otherwise, the staggered Ca-Cb rotamers (via get_ca_staggered_rotamers) that place Hb anti to N are returned.
    Each rotamer is relaxed with MMFF94 before the collision screen.
    If no such rotamer exists and the Ca-Cb bond is in a ring, the ring conformer
    with Hb closest to anti (e.g., the chair with N axial) is returned instead, if it improves on the input
    conformer (see get_ring_anti_periplanar_conformer). Otherwise, the input conformer is returned.

    Args:
        xyz (dict): Cartesian coordinates of the QA reactant.
        mol (Molecule): The QA reactant molecule, with the same atom order as ``xyz``.
        xyz_indices (dict): Atom indices, must contain Ca, N, Cb, and Hb.
        threshold (float, optional): The collision threshold passed to get_ca_staggered_rotamers.
        multiple_bond_pairs (set[tuple[int, int]], optional): Atom pairs bonded with an order above single.
        tolerance (float, optional): The deviation in degrees from 180° within which Hb is considered anti to N.

    Returns:
        list[dict]: Cartesian coordinates of the QA reactant conformers.
    """
    dihedral_indices = [xyz_indices['N'], xyz_indices['Ca'], xyz_indices['Cb'], xyz_indices['Hb']]

    def is_anti(conformer_xyz: dict) -> bool:
        """Whether Hb is anti-periplanar to N in the conformer."""
        dihedral = calculate_dihedral_angle(conformer_xyz, dihedral_indices, index=0)
        return is_anti_periplanar(dihedral, tolerance)

    if is_anti(xyz):
        return [xyz]
    rotamers = [rotamer for rotamer in get_ca_staggered_rotamers(xyz=xyz, mol=mol, ca=xyz_indices['Ca'],
                                                                 n=xyz_indices['N'], threshold=threshold,
                                                                 multiple_bond_pairs=multiple_bond_pairs,
                                                                 screen_before_relax=False)
                if is_anti(rotamer)]
    if rotamers:
        return rotamers
    ca_atom, cb_atom = mol.atoms[xyz_indices['Ca']], mol.atoms[xyz_indices['Cb']]
    if is_ring_bond(mol, ca_atom, cb_atom):
        ring_conformer = get_ring_anti_periplanar_conformer(xyz, mol, dihedral_indices)
        best_xyz = ring_conformer if ring_conformer is not None else xyz
        if not is_anti(best_xyz):
            dihedral = abs(get_angle_in_180_range(calculate_dihedral_angle(best_xyz, dihedral_indices, index=0)))
            logger.warning(f'No anti-periplanar beta hydrogen (atom {xyz_indices["Hb"]}) is reachable for the ring '
                           f'Ca-Cb bond (atoms {xyz_indices["Ca"]}, {xyz_indices["Cb"]}) of the QA reactant: '
                           f'the best conformer has an N-Ca-Cb-Hb dihedral of {dihedral:.1f} degrees.')
        return [best_xyz]
    return [xyz]


def get_ring_anti_periplanar_conformer(xyz: dict,
                                       mol: Molecule,
                                       dihedral_indices: list[int],
                                       num_conformers: int = 50,
                                       seed: int = 0xf00d,
                                       tolerance: float = 30.0,
                                       max_strain: float = 10.0,
                                       ) -> dict | None:
    """
    Get the QA reactant ring conformer with the beta hydrogen (Hb) closest to anti-periplanar to the leaving N,
    for a Ca-Cb bond in a ring.

    Ring conformers (e.g., the chair with N axial and the chair with N equatorial) are embedded with RDKit (ETKDGv3)
    and optimized with MMFF94, keeping the stereochemistry of the input conformer (the configuration of each
    stereocentre and double bond, and the local configuration of each tetrahedral atom, e.g., Hb is not
    swapped with another hydrogen on Cb) and the atom order. The conformer with the largest |N-Ca-Cb-Hb| dihedral
    is returned if it improves on the input conformer.
    If no embedded conformer has Hb anti to N (within ``tolerance``), each one is also relaxed with MMFF94 while
    |N-Ca-Cb-Hb| is held between 180 - ``tolerance`` and 180 degrees, and the least strained of these conformers
    is returned if its strain (its MMFF94 energy above the lowest embedded conformer) is at most ``max_strain``.

    Args:
        xyz (dict): Cartesian coordinates of the QA reactant.
        mol (Molecule): The QA reactant molecule, with the same atom order as ``xyz``.
        dihedral_indices (list[int]): The 0-indices of N, Ca, Cb, and Hb.
        num_conformers (int, optional): The number of conformers to embed.
        seed (int, optional): The random seed of the embedding.
        tolerance (float, optional): The deviation in degrees from 180 degrees within which Hb is considered anti to N.
        max_strain (float, optional): The largest strain in kcal/mol of a conformer with Hb held anti to N.

    Returns:
        dict | None: The Cartesian coordinates of the ring conformer, ``None`` if no conformer improves on the input.
    """
    input_dihedral = abs(get_angle_in_180_range(calculate_dihedral_angle(xyz, dihedral_indices, index=0)))
    ca, cb = dihedral_indices[1], dihedral_indices[2]
    try:
        _, rd_mol = rdkit_conf_from_mol(mol=mol, xyz=xyz)
        Chem.AssignStereochemistryFrom3D(rd_mol)
        reference_stereo = get_rdkit_stereo_smiles(rd_mol)
        reference_chirality = [get_local_chirality(xyz['coords'], mol, atom) for atom in (ca, cb)]
        Chem.AssignAtomChiralTagsFromStructure(rd_mol, replaceExistingTags=True)
        embedded = Chem.Mol(rd_mol)
        embedded.RemoveAllConformers()
        conf_ids, results = embed_and_optimize_conformers(embedded, num_conformers=num_conformers, seed=seed)
    except Exception as e:
        logger.debug(f'Could not embed ring conformers of the QA reactant: {e}')
        return None
    def get_valid_xyz(conformer_mol: Chem.Mol, conf_id: int) -> dict | None:
        """The conformer coordinates if it keeps the stereochemistry of the input conformer, else ``None``."""
        coords = [tuple(float(v) for v in position) for position in conformer_mol.GetConformer(conf_id).GetPositions()]
        if [get_local_chirality(coords, mol, atom) for atom in (ca, cb)] != reference_chirality:
            return None
        stereo_mol = Chem.Mol(conformer_mol, confId=conf_id)
        Chem.AssignStereochemistryFrom3D(stereo_mol)
        if get_rdkit_stereo_smiles(stereo_mol) != reference_stereo:
            return None
        return {'symbols': xyz['symbols'], 'isotopes': xyz['isotopes'], 'coords': tuple(coords)}

    def get_dihedral(conformer_xyz: dict) -> float:
        """The |N-Ca-Cb-Hb| dihedral of a conformer in degrees."""
        return abs(get_angle_in_180_range(calculate_dihedral_angle(conformer_xyz, dihedral_indices, index=0)))

    best, best_key, valid_ids = None, None, list()
    for conf_id, (_, energy) in zip(conf_ids, results):
        conformer_xyz = get_valid_xyz(embedded, conf_id)
        if conformer_xyz is None:
            continue
        valid_ids.append(conf_id)
        key = (round(get_dihedral(conformer_xyz), 1), -energy)
        if best_key is None or key > best_key:
            best, best_key = conformer_xyz, key
    properties = AllChem.MMFFGetMoleculeProperties(embedded) if valid_ids else None
    if best is not None and not is_anti_periplanar(best_key[0], tolerance) and properties is not None:
        reference_energy = min(results[conf_id][1] for conf_id in valid_ids)
        min_dihedral = 180.0 - tolerance
        held_best, held_strain = None, None
        for conf_id in valid_ids:
            dihedral = rdMolTransforms.GetDihedralDeg(embedded.GetConformer(conf_id), *dihedral_indices)
            low, high = (min_dihedral, 180.0) if dihedral >= 0 else (-180.0, -min_dihedral)
            force_field = AllChem.MMFFGetMoleculeForceField(embedded, properties, confId=conf_id)
            force_field.MMFFAddTorsionConstraint(*dihedral_indices, False, low, high, 1.0e4)
            force_field.Minimize(maxIts=2000)
            strain = AllChem.MMFFGetMoleculeForceField(embedded, properties, confId=conf_id).CalcEnergy() \
                - reference_energy
            if strain > max_strain or (held_strain is not None and strain >= held_strain):
                continue
            conformer_xyz = get_valid_xyz(embedded, conf_id)
            if conformer_xyz is not None and is_anti_periplanar(get_dihedral(conformer_xyz), tolerance):
                held_best, held_strain = conformer_xyz, strain
        if held_best is not None:
            return held_best
    if best is None or best_key[0] <= round(input_dihedral, 1):
        return None
    return best


def get_local_chirality(coords: list | tuple,
                        mol: Molecule,
                        atom_index: int,
                        ) -> int:
    """
    Get the sign of the signed volume spanned by the first three neighbors (by atom index) of an atom,
    which distinguishes the two mirror-image arrangements of its neighbors (e.g., which of two hydrogens is which).

    Args:
        coords (list | tuple): The Cartesian coordinates.
        mol (Molecule): The molecule, with the same atom order as ``coords``.
        atom_index (int): The 0-index of the atom.

    Returns:
        int: 1 or -1, 0 if the atom has fewer than three neighbors.
    """
    neighbors = sorted(mol.atoms.index(atom) for atom in mol.atoms[atom_index].edges.keys())
    if len(neighbors) < 3:
        return 0
    center = np.array(coords[atom_index], dtype=float)
    vectors = [np.array(coords[neighbor], dtype=float) - center for neighbor in neighbors[:3]]
    return int(np.sign(get_signed_volume(*vectors)))


def stretch_xyz_bond(xyz: dict,
                     mol: Molecule,
                     a: int,
                     b: int,
                     stretch: float,
                     ) -> dict:
    """
    Stretch (or shrink) the a-b bond in Cartesian coordinates by translating the atoms on the b side
    along the a-b bond vector, keeping the a side in place.
    If the a-b bond is in a ring, only b and its hydrogen atoms are translated.

    Args:
        xyz (dict): The Cartesian coordinates.
        mol (Molecule): The molecule, with the same atom order as ``xyz``.
        a (int): The 0-index of the atom kept in place.
        b (int): The 0-index of the atom translated.
        stretch (float): The factor by which to multiply the a-b bond length.

    Returns:
        dict: The modified Cartesian coordinates.
    """
    atom_a, atom_b = mol.atoms[a], mol.atoms[b]
    if is_ring_bond(mol, atom_a, atom_b):
        b_side = [b] + [mol.atoms.index(atom) for atom in atom_b.edges.keys() if atom.is_hydrogen()]
    else:
        b_side, _ = determine_top_group_indices(mol=mol, atom1=atom_a, atom2=atom_b, index=0)
    coords = [list(coord) for coord in xyz['coords']]
    shift = [(stretch - 1.0) * (coords[b][i] - coords[a][i]) for i in range(3)]
    for idx in b_side:
        coords[idx] = [coords[idx][i] + shift[i] for i in range(3)]
    return {'symbols': xyz['symbols'], 'isotopes': xyz['isotopes'], 'coords': tuple(tuple(c) for c in coords)}


def process_hofmann_adjustments(hofmann_parameters: dict,
                                initial_xyz: dict,
                                mol: Molecule,
                                oh_d1: 'ARCSpecies',
                                xyz_indices: dict,
                                zmats_total: list[dict],
                                pi_activated: bool = False,
                                threshold: float = 0.8,
                                multiple_bond_pairs: set[tuple[int, int]] | None = None,
                                ) -> tuple[list[dict], list[dict]]:
    """
    Adjust the reaction centre of the QA reactant and invoke TS guess generation for QA Hofmann elimination.

    The Ca-N, Ca-Cb, and Cb-Hb bonds are scaled by the YAML stretch factors (the pi-activated set if ``pi_activated``),
    then the five OH_d1 atoms (O_r, H_r, H1_w, O_w, H2_w) are placed sequentially.

    Internal coordinate definitions (L-M-N-X convention, X = new atom):
        - O_r:  r(Hb-O_r),    a(Cb-Hb-O_r),     d(R1-Cb-Hb-O_r)    [scanned over r1_dihedral_scan_values]
        - H_r:  r(O_r-H_r),   a(Hb-O_r-H_r),    d(Cb-Hb-O_r-H_r)   [scanned over hr_dihedral_scan_values]
        - H1_w: r(O_r-H1_w),  a(H_r-O_r-H1_w),  d(Hb-H_r-O_r-H1_w)   [H-bond bridge: O_r accepts H1_w]
        - O_w:  r(H1_w-O_w),  a(O_r-H1_w-O_w),  d(H_r-O_r-H1_w-O_w)
        - H2_w: r(O_w-H2_w),  a(H1_w-O_w-H2_w), d(O_r-H1_w-O_w-H2_w)

    Args:
        hofmann_parameters (dict): QA Hofmann elimination parameters loaded from YAML.
        initial_xyz (dict): Cartesian coordinates of the QA reactant conformer, Hb anti-periplanar to N.
        mol (Molecule): The QA reactant molecule, with the same atom order as ``initial_xyz``.
        oh_d1 (ARCSpecies): The OH_d1 species.
        xyz_indices (dict): Dictionary of atom indices.
        zmats_total (list[dict]): Accumulated Z-matrices.
        pi_activated (bool, optional): Whether Cb is conjugated to a pi system (activated beta hydrogen).
        threshold (float, optional): Collision detection threshold. Defaults to 0.8.
        multiple_bond_pairs (set[tuple[int, int]], optional): QA reactant atom pairs bonded with an order above single.

    Returns:
        tuple[list[dict], list[dict]]: Generated TS guess XYZ dicts and updated Z-matrices.
    """
    Ca_xyz   = xyz_indices['Ca']
    N_xyz    = xyz_indices['N']
    Cb_xyz   = xyz_indices['Cb']
    Hb_xyz   = xyz_indices['Hb']
    R1_xyz   = xyz_indices['R1']
    O_r_seq  = xyz_indices['O_r']
    H_r_seq  = xyz_indices['H_r']
    H1_w_seq = xyz_indices['H1_w']
    O_w_seq  = xyz_indices['O_w']

    params = hofmann_parameters['family_parameters']['qa_hofmann']
    r_value = list(params['r_value'])
    stretch = params['stretch']
    if pi_activated:
        r_value[0] = params['pi_activated']['r_Hb-Or']
        stretch = params['pi_activated']['stretch']

    stretched_xyz = stretch_xyz_bond(initial_xyz, mol, Ca_xyz, N_xyz, stretch['Ca-N'])
    stretched_xyz = stretch_xyz_bond(stretched_xyz, mol, Ca_xyz, Cb_xyz, stretch['Ca-Cb'])
    stretched_xyz = stretch_xyz_bond(stretched_xyz, mol, Cb_xyz, Hb_xyz, stretch['Cb-Hb'])

    r_atoms = [Hb_xyz, O_r_seq, O_r_seq,  H1_w_seq, O_w_seq]
    a_atoms = [
        [Cb_xyz,   Hb_xyz ],
        [Hb_xyz,   O_r_seq],
        [H_r_seq,  O_r_seq],
        [O_r_seq,  H1_w_seq],
        [H1_w_seq, O_w_seq],
    ]
    d_atoms = [
        [R1_xyz,  Cb_xyz,   Hb_xyz  ],
        [Cb_xyz,  Hb_xyz,   O_r_seq ],
        [Hb_xyz,  H_r_seq,  O_r_seq ],
        [H_r_seq, O_r_seq,  H1_w_seq],
        [O_r_seq, H1_w_seq, O_w_seq ],
    ]
    scan_values = {0: params['r1_dihedral_scan_values'], 1: params['hr_dihedral_scan_values']}

    return place_oh_d1_cluster(
        stretched_xyz, oh_d1, r_atoms, a_atoms, d_atoms, r_value, params['a_value'], params['d_values'],
        zmats_total, xyz_indices, threshold=threshold, multiple_bond_pairs=multiple_bond_pairs,
        scan_values=scan_values,
        check_ts_bonds_func=lambda xyz: check_hofmann_ts_bonds(xyz, [O_r_seq, H_r_seq, Cb_xyz, H1_w_seq,
                                                                     O_w_seq, Hb_xyz]),
    )


def check_hofmann_ts_bonds(xyz_guess: dict, atom_indices: list[int]) -> bool:
    """
    Validate the bonding geometry of a QA Hofmann elimination TS guess.

    Checks:
        1. The QA SN2 checks (check_sn2_ts_bonds) with Cb in place of Ca: O_r's nearest heavy atom is Cb,
           the O_r-H_r bond is intact, and the water is intact and H-bonded to O_r through H1_w.
        2. Hb's two nearest atoms are Cb and O_r (Hb is being transferred from Cb to O_r).

    Args:
        xyz_guess (dict): The TS guess coordinates.
        atom_indices (list[int]): [O_r_seq, H_r_seq, Cb_xyz, H1_w_seq, O_w_seq, Hb_xyz].

    Returns:
        bool: True if all checks pass.
    """
    O_r_seq, H_r_seq, Cb_xyz, H1_w_seq, O_w_seq, Hb_xyz = atom_indices
    if not check_sn2_ts_bonds(xyz_guess, [O_r_seq, H_r_seq, Cb_xyz, H1_w_seq, O_w_seq]):
        return False
    hb_bonds = sorted_distances_of_atom(xyz_guess, Hb_xyz)
    return {hb_bonds[0][0], hb_bonds[1][0]} == {Cb_xyz, O_r_seq}


QA_TS_GUESS_FUNCTIONS = {
    'qa_sn2': (qa_sn2, 'QA SN2'),
    'qa_ring_opening': (functools.partial(qa_sn2, family='qa_ring_opening'), 'QA SN2 ring opening'),
    'qa_hofmann': (qa_hofmann, 'QA Hofmann elimination'),
}


def get_distance_fingerprint(xyz: dict,
                             with_isotopes: bool = True,
                             ) -> dict[tuple, np.ndarray]:
    """
    Get the sorted interatomic distances of a geometry for each pair of atom types.
    The fingerprint does not depend on atom order, rotation, translation, or reflection.

    Args:
        xyz (dict): The geometry.
        with_isotopes (bool, optional): Whether an atom type is (element, isotope) rather than the element only.

    Returns:
        dict[tuple, np.ndarray]: Sorted distances (Angstrom) per sorted pair of atom types.
    """
    dmat = xyz_to_dmat(xyz)
    atoms = list(zip(xyz['symbols'], xyz['isotopes'])) if with_isotopes else list(xyz['symbols'])
    distances = dict()
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            pair = tuple(sorted((atoms[i], atoms[j])))
            distances.setdefault(pair, list()).append(float(dmat[i][j]))
    return {pair: np.sort(np.array(values)) for pair, values in distances.items()}


def is_same_fingerprint(fingerprint_1: dict[tuple, np.ndarray],
                        fingerprint_2: dict[tuple, np.ndarray],
                        tol: float = 0.01,
                        ) -> bool:
    """
    Check whether two distance fingerprints (see ``get_distance_fingerprint``) agree within ``tol``.

    Args:
        fingerprint_1 (dict[tuple, np.ndarray]): The first fingerprint.
        fingerprint_2 (dict[tuple, np.ndarray]): The second fingerprint.
        tol (float, optional): The distance tolerance in Angstrom.

    Returns:
        bool: Whether the fingerprints agree.
    """
    return fingerprint_1.keys() == fingerprint_2.keys() \
        and all(np.allclose(fingerprint_1[pair], fingerprint_2[pair], atol=tol) for pair in fingerprint_1)


def remove_duplicate_ts_guesses(xyzs: list[dict],
                                families: list[str],
                                tol: float = 0.01,
                                ) -> tuple[list[dict], list[str]]:
    """
    Remove TS guesses with the same geometry as an earlier guess, regardless of atom labels.
    Two guesses are the same if their sorted interatomic distances agree within ``tol`` for each pair of
    (element, isotope), e.g., guesses built at symmetry-equivalent reactive sites of a symmetric reactant.
    Guesses that differ in where an isotope label sits (e.g., attack at a CH2D or at a CH3) are different.
    Mirror images are also removed.

    Args:
        xyzs (list[dict]): The candidate TS-guess geometries.
        families (list[str]): The reaction-family label per guess (kept aligned with ``xyzs``).
        tol (float, optional): The distance tolerance in Angstrom.

    Returns:
        tuple[list[dict], list[str]]: The unique ``(xyzs, families)``, in their original order.
    """
    unique_xyzs, unique_families, unique_fingerprints = list(), list(), list()
    for xyz, family in zip(xyzs, families):
        fingerprint = get_distance_fingerprint(xyz)
        if any(is_same_fingerprint(fingerprint, other, tol) for other in unique_fingerprints):
            continue
        unique_xyzs.append(xyz)
        unique_families.append(family)
        unique_fingerprints.append(fingerprint)
    if len(unique_xyzs) < len(xyzs):
        logger.info(f'Removed {len(xyzs) - len(unique_xyzs)} duplicate TS guesses '
                    f'(same geometry up to atom labels), {len(unique_xyzs)} remain.')
    return unique_xyzs, unique_families


def group_isotope_variants(xyzs: list[dict],
                           tol: float = 0.01,
                           ) -> list[list[int]]:
    """
    Group geometries that are the same when isotopes are ignored, e.g., a guess that transfers a D and its
    twin that transfers an H. Such variants have the same electronic energy.

    Args:
        xyzs (list[dict]): The geometries.
        tol (float, optional): The distance tolerance in Angstrom.

    Returns:
        list[list[int]]: The indices of ``xyzs`` in each group, groups ordered by their first member.
    """
    groups, group_fingerprints = list(), list()
    for i, xyz in enumerate(xyzs):
        fingerprint = get_distance_fingerprint(xyz, with_isotopes=False)
        for group, other in zip(groups, group_fingerprints):
            if is_same_fingerprint(fingerprint, other, tol):
                group.append(i)
                break
        else:
            groups.append([i])
            group_fingerprints.append(fingerprint)
    return groups


def filter_ts_guesses_with_uma_sp(xyzs: list[dict],
                                  families: list[str],
                                  charge: int = 0,
                                  multiplicity: int = 1,
                                  top_k: int = 5,
                                  device: str = 'cpu',
                                  timeout: int = 1800,
                                  ) -> tuple[list[dict], list[str]]:
    """
    Remove duplicate TS guesses, then rank them by a UMA (fairchem-core) gas-phase single point and keep the top
    ``top_k`` geometries. The ranking only runs if the ``UMA_TS_GUESS_PREFILTER`` setting is ``True`` (it is off by
    default and can be set in ~/.arc/settings.py) and ``uma_env`` is installed.
    Guesses that differ only in where an isotope label sits are ranked as one geometry (see
    ``group_isotope_variants``), and all of them are kept if that geometry is kept.

    Args:
        xyzs (list[dict]): The candidate TS-guess geometries.
        families (list[str]): The reaction-family label per guess (kept aligned with ``xyzs``).
        charge (int, optional): Total charge, conditioned on the UMA (omol) calculation.
        multiplicity (int, optional): Spin multiplicity, conditioned on the UMA calculation.
        top_k (int, optional): The number of best-ranked geometries to keep.
        device (str, optional): The device the UMA worker runs on ('cpu' or 'cuda').
        timeout (int, optional): Seconds to wait for the UMA worker before forwarding all guesses.

    Returns:
        tuple[list[dict], list[str]]: The kept ``(xyzs, families)``, in their original order.
    """
    xyzs, families = remove_duplicate_ts_guesses(xyzs, families)
    groups = group_isotope_variants(xyzs)
    if len(groups) <= top_k:
        return xyzs, families
    if not settings['UMA_TS_GUESS_PREFILTER']:
        logger.warning(f'UMA SP pre-filter is off. Forwarding all {len(xyzs)} TS guesses unranked; set '
                       f'UMA_TS_GUESS_PREFILTER = True in ~/.arc/settings.py to keep only the {top_k} best-ranked ones.')
        return xyzs, families
    uma_python = settings.get('UMA_PYTHON')
    if uma_python is None:
        logger.warning(f"UMA SP pre-filter skipped: 'uma_env' not found. Forwarding all {len(xyzs)} TS guesses "
                       f"unranked; install UMA (devtools/install_uma.sh) to keep only the {top_k} best-ranked ones.")
        return xyzs, families

    worker = os.path.join(os.path.dirname(__file__), 'uma_sp_worker.py')
    try:
        with tempfile.TemporaryDirectory(prefix='uma_sp_filter_') as tmp_dir:
            for i, group in enumerate(groups):
                with open(os.path.join(tmp_dir, f'guess_{i}.xyz'), 'w') as fh:
                    fh.write(xyz_to_xyz_file_format(xyzs[group[0]]))
            proc = subprocess.run(
                [uma_python, worker, tmp_dir, str(charge), str(multiplicity),
                 UMA_LATEST_MODEL, device],
                capture_output=True, text=True, timeout=timeout,
            )
        if proc.returncode != 0:
            logger.warning(f'UMA SP pre-filter failed (exit {proc.returncode}); forwarding all '
                           f'TS guesses.\n{proc.stderr.strip()}')
            return xyzs, families
        energies = json.loads(proc.stdout.strip().splitlines()[-1])
        idx_energy = {i: energies[f'guess_{i}'] for i in range(len(groups)) if f'guess_{i}' in energies}
        if len(idx_energy) != len(groups):
            logger.warning('UMA SP pre-filter did not score every TS guess; forwarding all.')
            return xyzs, families
    except Exception as e:
        logger.warning(f'UMA SP pre-filter errored ({e.__class__.__name__}: {e}); forwarding all '
                       f'TS guesses.')
        return xyzs, families

    keep = sorted(i for group_index in sorted(idx_energy, key=idx_energy.get)[:top_k] for i in groups[group_index])
    logger.info(f'UMA SP pre-filter: kept {len(keep)}/{len(xyzs)} TS guesses '
                f'(indices {keep}) for the DFT pipeline.')
    return [xyzs[i] for i in keep], [families[i] for i in keep]
