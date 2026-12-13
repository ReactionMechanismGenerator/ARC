"""
A module for (non-TS) species conformer generation

Note:
    variables that contain atom indices such as torsions and tops are 1-indexed,
    while atoms in Molecules are 0-indexed.

Todo:
    * Consider boat-chair conformers (https://en.wikipedia.org/wiki/Cyclohexane_conformation)
    * finally, consider h-bonds
    * Does it take the scan energy into account when generating combinations??
    * The secretary problem - incorporate for stochastic searching
    * What's the confirmed bottleneck?

conformers is a list of dictionaries, each with the following keys::

    {'xyz': <dict>,
     'index': <int>,
     'FF energy': <float>,
     'source': <str>,
     'torsion_dihedrals': {<torsion tuple 0>: angle 0,
                           <torsion tuple 1>: angle 1,
     }

Module workflow::

    generate_conformers
        generate_force_field_conformers
            get_force_field_energies, rdkit_force_field or openbabel_force_field_on_rdkit_conformers,
            determine_dihedrals
        deduce_new_conformers
            get_torsion_angles, determine_torsion_symmetry, determine_torsion_sampling_points,
            change_dihedrals_and_force_field_it
        get_lowest_confs

"""

import copy
import functools
import logging
import sys
import time
import weakref
from itertools import product

import numpy as np
from openbabel import openbabel as ob
from openbabel import pybel as pyb
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import EditableMol as RDMol

import arc.molecule.group as gr
from arc.common import (convert_list_index_0_to_1,
                        determine_top_group_indices,
                        get_single_bond_length,
                        get_logger,
                        )
from arc.exceptions import ConformerError, InputError, ReactionError
from arc.molecule.converter import to_ob_mol
from arc.molecule.molecule import Atom, Bond, Molecule
from arc.molecule.element import C as C_ELEMENT, H as H_ELEMENT, F as F_ELEMENT, Cl as Cl_ELEMENT, I as I_ELEMENT
from arc.molecule.resonance import generate_resonance_structures_safely
import arc.plotter
from arc.species import converter, vectors
from arc.species.perceive import perceive_molecule_from_xyz


logger = get_logger()

# Distance / single bond length ratios for TS graphs: atom pairs up to the partial ratio (the H ratio for a pair with
# an H atom) are bonded in a TS geometry, and reaction bonds beyond the stretched ratio are absent from it.
TS_PARTIAL_BOND_RATIO = 1.3
TS_PARTIAL_BOND_RATIO_H = 1.5
TS_STRETCHED_BOND_RATIO = 1.6
# Distance / single bond length ratio beyond which a TS 2D-graph bond that the reaction neither forms nor breaks is
# dropped from the TS graph.
TS_CONTRADICTED_BOND_RATIO = 1.8

# The reactions whose formed and broken bonds could not be determined: reaction -> (geometries, reason).
REACTION_BOND_FAILURES = weakref.WeakKeyDictionary()

# The number of conformers to generate per range of heavy atoms in the molecule
# (will be increased if there are chiral centers)
CONFS_VS_HEAVY_ATOMS = {(0, 3): 75,
                        (4, 9): 500,
                        (10, 29): 1000,
                        (30, 59): 2500,
                        (60, 99): 5000,
                        (100, 'inf'): 7500,
                        }

# The number of conformers to generate per range of potential torsions in the molecule
# (will be increased if there are chiral centers)
CONFS_VS_TORSIONS = {(0, 1): 75,
                     (2, 5): 500,
                     (5, 19): 1000,
                     (20, 34): 2500,
                     (35, 49): 5000,
                     (50, 'inf'): 7500,
                     }

# The resolution (in degrees) for scanning smeared wells
SMEARED_SCAN_RESOLUTIONS = 30.0

# An energy threshold (in kcal/mol) above which wells in a torsion will not be considered (rel. to the most stable well)
DE_THRESHOLD = 5.

# The gap (in degrees) that defines different wells
WELL_GAP = 20

# The maximum number of times to iteratively search for the lowest conformer
MAX_COMBINATION_ITERATIONS = 25

# The maximum number of heavy atom matches to examine when looking for equivalent stereocentres
MAX_TOPOLOGICAL_MATCHES = 10000

# The force field energy improvement (in kcal/mol) below which the iterative base conformer descent has converged
BASE_CONFORMER_ENERGY_TOL = 0.01

# A threshold below which all combinations will be generated. Above it just samples of the entire search space.
COMBINATION_THRESHOLD = 1000

# Consolidation tolerances for Z matrices
CONSOLIDATION_TOLS = {'R': 1e-2, 'A': 1e-2, 'D': 1e-2}

CHEAT_SHEET = {'[H][H]': {'xyz': converter.str_to_xyz("""H  0.0  0.0  0.3715170
                                                         H  0.0  0.0 -0.3715170"""),
                          'index': 0,
                          'FF energy': 0,
                          'source': 'CHEAT_SHEET',
                          'torsion_dihedrals': {}},
               '[CH2]': {'xyz': converter.str_to_xyz("""C  0.0	0.000000  0.1051320
                                                        H  0.0  0.988263 -0.3153960
                                                        H  0.0 -0.988263 -0.3153960"""),
                         'index': 0,  # Singlet CH2 forms the same H-C-H angle as triplet CH2
                         'FF energy': 0,
                         'source': 'CHEAT_SHEET',
                         'torsion_dihedrals': {}},
               '[CH]=C': {'xyz': converter.str_to_xyz("""C  0.0513140  0.7351300  0.0000000
                                                         C  0.0513140 -0.5980320  0.0000000
                                                         H -0.7050560  1.5248940  0.0000000
                                                         H -0.8925320 -1.1684180  0.0000000
                                                         H  0.9818240 -1.1790600  0.0000000"""),
                          'index': 0,
                          'FF energy': 0,
                          'source': 'CHEAT_SHEET',
                          'torsion_dihedrals': {}}
               }


def cheat_sheet(mol_list: list[Molecule] | Molecule) -> list[dict] | None:
    """
    Check if the species is in the cheat sheet, and return its correct xyz if it is.

    Args:
        mol_list (list[Molecule] | Molecule): Molecule objects to consider (or Molecule, resonance structures will be generated).
    
    Returns: lis[Dict] | None
    """
    mol_list = [mol_list] if not isinstance(mol_list, list) else mol_list
    for smiles in CHEAT_SHEET.keys():
        cheat_mol = Molecule(smiles=smiles)
        for mol in mol_list:
            if cheat_mol.is_isomorphic(mol.copy(deep=True)):
                return [CHEAT_SHEET[smiles]]
    return None


def generate_conformers(mol_list: list[Molecule] | Molecule,
                        label,
                        xyzs=None,
                        torsions=None,
                        tops=None,
                        charge=0,
                        multiplicity=None,
                        num_confs_to_generate=None,
                        n_confs=10,
                        e_confs=5.0,
                        de_threshold=None,
                        smeared_scan_res=None,
                        combination_threshold=None,
                        force_field='MMFF94s',
                        max_combination_iterations=None,
                        diastereomers=None,
                        return_all_conformers=False,
                        plot_path=None,
                        print_logs=True,
                        economic_generation=False,
                        stereo_smiles=None,
                        ) -> list | tuple[list, list] | None:
    """
    Generate conformers for (non-TS) species starting from a list of RMG Molecules.
    (resonance structures are assumed to have already been generated and included in the molecule list)

    Args:
        mol_list (list[Molecule] | Molecule): Molecule objects to consider (or Molecule, resonance structures will be generated).
        label (str): The species' label.
        xyzs (list), optional: A list of user guess xyzs that will also be taken into account, each in a dict format.
        torsions (list, optional): A list of all possible torsions in the molecule. Will be determined if not given.
        tops (list, optional): A list of tops corresponding to torsions. Will be determined if not given.
        charge (int, optional): The species charge. Used to perceive a molecule from xyz.
        multiplicity (int, optional): The species multiplicity. Used to perceive a molecule from xyz.
        num_confs_to_generate (int, optional): The number of conformers to generate (can be determined automatically)
        n_confs (int, optional): The number of conformers to return.
        e_confs (float, optional): The energy threshold in kcal/mol above the lowest energy conformer
                                   below which all (unique) generated conformers will be returned.
        de_threshold (float, optional): Energy threshold (in kcal/mol) above which wells will not be considered.
        smeared_scan_res (float, optional): The resolution (in degrees) for scanning smeared wells.
        combination_threshold (int, optional): A threshold below which all combinations will be generated.
        force_field (str, optional): The type of force field to use (MMFF94, MMFF94s, UFF, GAFF).
        max_combination_iterations (int, optional): The maximum number of times to iteratively search
                                                    for the lowest conformer.
        diastereomers (list, optional): Entries are xyz's in a dictionary format or conformer structures
                                        representing specific diastereomers to keep.
        stereo_smiles (str, optional): A SMILES with stereo marks. If given, only conformers with the stereocentres
                                       and double bonds specified in it are kept (see filter_stereo_conformers);
                                       the other stereo elements are sampled as usual.
        return_all_conformers (bool, optional): Whether to return the full conformers list of conformer dictionaries
                                                In addition to the lowest conformers list. Tru to return it.
        plot_path (str, optional): A folder path in which the plot will be saved.
                                   If None, the plot will not be shown (nor saved).
        print_logs (bool, optional): Whether define a logger so logs are also printed to stdout.
                                     Useful when run outside of ARC. True to print.
        economic_generation (bool, optional): Use a scaled-down (but still n_rotors- / n_heavy-dependent)
                                              conformer count for cheap use-cases such as BDE scissors
                                              fragments and atom-mapping fingerprints. Ignored when
                                              ``num_confs_to_generate`` is given explicitly.

    Raises:
        ConformerError: If something goes wrong.
        TypeError: If xyzs has entries of a wrong type.

    Returns: list | tuple[list, list] | None
        - Lowest conformers
        - Lowest conformers and all new conformers.
    """
    cheat = cheat_sheet(mol_list) 
    if cheat is not None:
        return cheat
    if isinstance(mol_list, Molecule):
        # Try generating resonance structures, but strictly keep atom order.
        success = False
        mol_copy = mol_list.copy(deep=True)
        mol_copy.reactive = True
        new_mol_list = generate_resonance_structures_safely(mol_copy)
        try:
            success = converter.order_atoms_in_mol_list(ref_mol=mol_list.copy(deep=True), mol_list=new_mol_list)
        except TypeError:
            pass
        if success:
            mol_list = new_mol_list
        else:
            mol_list = [mol_list]
    if not isinstance(mol_list, list):
        logger.error(f'The `mol_list` argument must be a list, got {type(mol_list)}')
        return None
    if len(mol_list) == 0 or mol_list[0] is None:
        logger.error('Must get a non-empty `mol_list` argument.')
        return None
    for mol in mol_list:
        if not isinstance(mol, Molecule):
            raise ConformerError(f'Each entry in the `mol_list` argument must be an RMG Molecule object, '
                                 f'got {type(mol)}')
    mol_list = [update_mol(mol) for mol in mol_list]

    # A quick bypass for monoatomic and diatomic species:
    confs = None
    if len(mol_list[0].atoms) == 1:
        confs = [generate_monoatomic_conformer(symbol=mol_list[0].atoms[0].element.symbol)]
    elif len(mol_list[0].atoms) == 2:
        confs = [generate_diatomic_conformer(symbol_1=mol_list[0].atoms[0].element.symbol,
                                             symbol_2=mol_list[0].atoms[1].element.symbol,
                                             multiplicity=multiplicity,
                                             )]
    if confs is not None:
        if return_all_conformers:
            return confs, confs
        return confs

    if xyzs is not None and any([not isinstance(xyz, dict) for xyz in xyzs]):
        raise TypeError(f"xyz entries of xyzs must be dictionaries, e.g.:\n\n"
                        f"{{'symbols': ('O', 'C', 'H', 'H'),\n'isotopes': (16, 12, 1, 1),\n"
                        f"'coords': ((0.0, 0.0, 0.678514),\n           (0.0, 0.0, -0.532672),\n"
                        f"           (0.0, 0.935797, -1.116041),\n           (0.0, -0.935797, -1.116041))}}\n\n"
                        f"Got {[type(xyz) for xyz in xyzs]}")

    if print_logs:
        initialize_log()

    t0 = time.time()
    logger.info(f'Generating conformers for {label}')

    max_combination_iterations = max_combination_iterations or MAX_COMBINATION_ITERATIONS
    combination_threshold = combination_threshold or COMBINATION_THRESHOLD

    if torsions is None or tops is None:
        torsions, tops = determine_rotors(mol_list)
    conformers = generate_force_field_conformers(
        mol_list=mol_list, label=label, xyzs=xyzs, torsion_num=len(torsions), charge=charge, multiplicity=multiplicity,
        num_confs=num_confs_to_generate, force_field=force_field, economic_generation=economic_generation)

    lowest_confs = list()
    if len(conformers):
        if stereo_smiles is not None:
            conformers = filter_stereo_conformers(conformers, stereo_smiles, mol_list[0], label=label)
        conformers = determine_dihedrals(conformers, torsions)

        new_conformers, symmetries = deduce_new_conformers(
            label, conformers, torsions, tops, mol_list, smeared_scan_res, plot_path=plot_path,
            combination_threshold=combination_threshold, force_field=force_field,
            max_combination_iterations=max_combination_iterations, diastereomers=diastereomers,
            de_threshold=de_threshold)

        new_conformers = determine_chirality(conformers=new_conformers, label=label, mol=mol_list[0])
        if stereo_smiles is not None:
            new_conformers = filter_stereo_conformers(new_conformers, stereo_smiles, mol_list[0], label=label)

        if len(new_conformers):
            lowest_confs = get_lowest_confs(label, new_conformers, n=n_confs, e=e_confs)
            lowest_confs.sort(key=lambda x: x['FF energy'], reverse=False)  # Sort by output confs, lowest to highest energy.

        execution_time = time.time() - t0
        t, s = divmod(execution_time, 60)
        t, m = divmod(t, 60)
        d, h = divmod(t, 24)
        days = f'{int(d)} days and ' if d else ''
        if execution_time > 10:
            logger.info(f'Conformer execution time using {force_field}: {days}{int(h):02d}:{int(m):02d}:{int(s):02d}')

    else:
        logger.error(f'Could not generate conformers for {label}: {mol_list[0].copy(deep=True).to_smiles()}')
        lowest_confs, new_conformers = list(), list()

    if not return_all_conformers:
        return lowest_confs
    else:
        return lowest_confs, new_conformers


def deduce_new_conformers(label, conformers, torsions, tops, mol_list, smeared_scan_res=None, plot_path=None,
                          combination_threshold=1000, force_field='MMFF94s', max_combination_iterations=25,
                          diastereomers=None, de_threshold=None):
    """
    By knowing the existing torsion wells, get the geometries of all important conformers.
    Validate that atoms don't collide in the generated conformers (don't consider ones where they do).

    Args:
        label (str): The species' label.
        conformers (list): Entries are conformer dictionaries.
        torsions (list): A list of all possible torsion angles in the molecule, each torsion angles list is sorted.
        tops (list): A list of tops corresponding to torsions.
        mol_list (list): A list of RMG Molecule objects.
        smeared_scan_res (float, optional): The resolution (in degrees) for scanning smeared wells.
        plot_path (str, optional): A folder path in which the plot will be saved.
                                   If None, the plot will not be shown (nor saved).
        combination_threshold (int, optional): A threshold below which all combinations will be generated.
        force_field (str, optional): The type of force field to use.
        max_combination_iterations (int, optional): The max num of times to iteratively search for the lowest conformer.
        diastereomers (list, optional): Entries are xyz's in a dictionary format or conformer structures
                                        representing specific diastereomers to keep.
        de_threshold (float, optional): An energy threshold (in kcal/mol) above which wells in a torsion
                                        will not be considered.

    Returns:
        tuple[list, dict]:
            - The deduced conformers.
            - Keys are torsion tuples.
    """
    smeared_scan_res = smeared_scan_res or SMEARED_SCAN_RESOLUTIONS
    if not any(['torsion_dihedrals' in conformer for conformer in conformers]):
        conformers = determine_dihedrals(conformers, torsions)
    torsion_angles = get_torsion_angles(label, conformers, torsions, mol_list, tops)  # get all wells per torsion
    mol = mol_list[0]

    symmetries = dict()
    for torsion, top in zip(torsions, tops):
        # identify symmetric torsions so we don't bother considering them in the conformational combinations
        symmetry = determine_torsion_symmetry(label, top, mol_list, torsion_angles[tuple(torsion)])
        symmetries[tuple(torsion)] = symmetry
    logger.debug(f'Identified {len([s for s in symmetries.values() if s > 1])} symmetric wells for {label}')

    torsions_sampling_points, wells_dict = dict(), dict()
    for tor, tor_angles in torsion_angles.items():
        torsions_sampling_points[tor], wells_dict[tor] = \
            determine_torsion_sampling_points(label, tor_angles, smeared_scan_res=smeared_scan_res,
                                              symmetry=symmetries[tor])

    if plot_path is not None:
        arc.plotter.plot_torsion_angles(torsion_angles, torsions_sampling_points, wells_dict=wells_dict,
                                        plot_path=plot_path)

    hypothetical_num_comb = 1
    for points in torsions_sampling_points.values():
        hypothetical_num_comb *= len(points)
    number_of_chiral_centers = get_number_of_chiral_centers(label, mol, conformer=conformers[0],
                                                            just_get_the_number=True)
    hypothetical_num_comb *= 2 ** number_of_chiral_centers
    if hypothetical_num_comb > 1000:
        hypothetical_num_comb_str = '{0:.2E}'.format(hypothetical_num_comb)
    else:
        hypothetical_num_comb_str = str(hypothetical_num_comb)
    logger.info(f'\nHypothetical number of conformer combinations for {label}: {hypothetical_num_comb_str}')

    # split torsions_sampling_points into two lists, use combinations only for those with multiple sampling points
    single_tors, multiple_tors, single_sampling_point, multiple_sampling_points = list(), list(), list(), list()
    multiple_sampling_points_dict = dict()  # used for plotting an energy "scan"
    for tor, points in torsions_sampling_points.items():
        if len(points) == 1:
            single_tors.append(tor)
            single_sampling_point.append((points[0]))
        else:
            multiple_sampling_points_dict[tor] = points
            multiple_tors.append(tor)
            multiple_sampling_points.append(points)

    diastereomeric_conformers = get_lowest_diastereomers(label=label, mol=mol, conformers=conformers,
                                                         diastereomers=diastereomers)
    new_conformers = list()
    for diastereomeric_conformer in diastereomeric_conformers:
        # set symmetric (single well) torsions to the mean of the well
        if 'chirality' in diastereomeric_conformer and diastereomeric_conformer['chirality'] != dict():
            logger.info(f"Considering diastereomer {diastereomeric_conformer['chirality']}")
        base_xyz = diastereomeric_conformer['xyz']  # base_xyz is modified within the loop below
        for torsion, dihedral in zip(single_tors, single_sampling_point):
            torsion_0_indexed = [tor - 1 for tor in torsion]
            conf, rd_mol = converter.rdkit_conf_from_mol(mol, base_xyz)
            base_xyz = converter.set_rdkit_dihedrals(conf, rd_mol, torsion_0_indexed, deg_abs=dihedral)

        new_conformers.extend(generate_conformer_combinations(
            label=label, mol=mol_list[0], base_xyz=base_xyz, hypothetical_num_comb=hypothetical_num_comb,
            multiple_tors=multiple_tors, multiple_sampling_points=multiple_sampling_points,
            combination_threshold=combination_threshold, len_conformers=len(conformers), force_field=force_field,
            max_combination_iterations=max_combination_iterations, plot_path=plot_path, torsion_angles=torsion_angles,
            multiple_sampling_points_dict=multiple_sampling_points_dict, wells_dict=wells_dict,
            de_threshold=de_threshold, symmetries=symmetries))

    if plot_path is not None and len(new_conformers):
        lowest_conf = get_lowest_confs(label=label, confs=new_conformers, n=1)[0]
        lowest_conf = determine_chirality([lowest_conf], label, mol, force=False)[0]
        diastereomer = f" (diastereomer: {lowest_conf['chirality']})" if 'chirality' in lowest_conf \
                                                                         and lowest_conf['chirality'] else ''
        logger.info(f'Lowest force field conformer for {label}{diastereomer}:\n'
                    f'{converter.xyz_to_str(lowest_conf["xyz"])}\n')
        arc.plotter.draw_structure(xyz=lowest_conf['xyz'])

    return new_conformers, symmetries


def generate_conformer_combinations(label, mol, base_xyz, hypothetical_num_comb, multiple_tors,
                                    multiple_sampling_points, combination_threshold=1000, len_conformers=-1,
                                    force_field='MMFF94s', max_combination_iterations=25, plot_path=None,
                                    torsion_angles=None, multiple_sampling_points_dict=None, wells_dict=None,
                                    de_threshold=None, symmetries=None):
    """
    Call either conformers_combinations_by_lowest_conformer() or generate_all_combinations(),
    according to the hypothetical_num_comb.

    Args:
        label (str): The species' label.
        mol (Molecule): The RMG molecule with the connectivity information.
        base_xyz (dict): The base 3D geometry to be changed.
        hypothetical_num_comb (int): The number of combinations that could be generated by changing dihedrals,
                                     considering symmetry but not considering atom collisions.
        combination_threshold (int, optional): A threshold below which all combinations will be generated.
        multiple_tors (list): Entries are torsion tuples of non-symmetric torsions.
        multiple_sampling_points (list): Entries are lists of dihedral angles (sampling points), respectively correspond
                                         to torsions in multiple_tors.
        len_conformers (int, optional): The length of the existing conformers list (for consecutive numbering).
        de_threshold (float, optional): An energy threshold (in kcal/mol) above which wells in a torsion
                                        will not be considered.
        force_field (str, optional): The type of force field to use.
        max_combination_iterations (int, optional): The max num of times to iteratively search for the lowest conformer.
        torsion_angles (dict, optional): The torsion angles. Keys are torsion tuples, values are lists of all
                                         corresponding angles from conformers.
        multiple_sampling_points_dict (dict, optional): Keys are torsion tuples, values are respective sampling points.
        wells_dict (dict, optional): Keys are torsion tuples, values are well dictionaries.
        plot_path (str, optional): A folder path in which the plot will be saved.
                                            If None, the plot will not be shown (nor saved).
        symmetries (dict, optional): Keys are tuples scan indices (1-indexed), values are internal
                                     rotation symmetry numbers (sigma).

    Returns:
        list: New conformer combinations, entries are conformer dictionaries.
    """
    de_threshold = de_threshold or DE_THRESHOLD
    if hypothetical_num_comb > combination_threshold:
        # Don't generate all combinations, there are simply too many.
        # Iteratively modify the lowest conformer until it converges.
        logger.debug(f'hypothetical_num_comb for {label} is > {combination_threshold}')
        new_conformers = conformers_combinations_by_lowest_conformer(
            label, mol=mol, base_xyz=base_xyz, multiple_tors=multiple_tors,
            multiple_sampling_points=multiple_sampling_points, len_conformers=len_conformers, force_field=force_field,
            plot_path=plot_path, de_threshold=de_threshold, max_combination_iterations=max_combination_iterations,
            torsion_angles=torsion_angles, multiple_sampling_points_dict=multiple_sampling_points_dict,
            wells_dict=wells_dict, symmetries=symmetries)
    else:
        # Just generate all combinations and get their FF energies.
        logger.debug(f'hypothetical_num_comb for {label} is < {combination_threshold}')
        new_conformers = generate_all_combinations(label, mol, base_xyz, multiple_tors, multiple_sampling_points,
                                                   len_conformers=len_conformers, force_field=force_field,
                                                   torsions=list(torsion_angles.keys()))
    return new_conformers


def conformers_combinations_by_lowest_conformer(label, mol, base_xyz, multiple_tors, multiple_sampling_points,
                                                len_conformers=-1, force_field='MMFF94s', max_combination_iterations=25,
                                                torsion_angles=None, multiple_sampling_points_dict=None,
                                                wells_dict=None, de_threshold=None, plot_path=False, symmetries=None):
    """
    Iteratively modify dihedrals in the lowest conformer (each iteration deduces a new lowest conformer),
    until convergence.

    Args:
        label (str): The species' label.
        mol (Molecule): The RMG molecule with the connectivity information.
        base_xyz (dict): The base 3D geometry to be changed.
        multiple_tors (list): Entries are torsion tuples of non-symmetric torsions.
        multiple_sampling_points (list): Entries are lists of dihedral angles (sampling points), respectively correspond
                                         to torsions in multiple_tors.
        len_conformers (int, optional): The length of the existing conformers list (for consecutive numbering).
        de_threshold (float, optional): An energy threshold (in kcal/mol) above which wells in a torsion
                                        will not be considered.
        force_field (str, optional): The type of force field to use.
        max_combination_iterations (int, optional): The max num of times to iteratively search for the lowest conformer.
        torsion_angles (dict, optional): The torsion angles. Keys are torsion tuples, values are lists of all
                                         corresponding angles from conformers.
        multiple_sampling_points_dict (dict, optional): Keys are torsion tuples, values are respective sampling points.
        wells_dict (dict, optional): Keys are torsion tuples, values are well dictionaries.
        plot_path (str, optional): A folder path in which the plot will be saved.
                                            If None, the plot will not be shown (nor saved).
        symmetries (dict, optional): Keys are tuples scan indices (1-indexed), values are internal
                                     rotation symmetry numbers (sigma).

    Returns:
        list: New conformer combinations, entries are conformer dictionaries.
    """
    base_energy = get_force_field_energies(label, mol, num_confs=None, xyz=base_xyz,
                                           force_field=force_field, optimize=True, suppress_warning=True)[1]
    if len(base_energy) == 0:
        return list()
    else:
        base_energy = base_energy[0]
    new_conformers = list()
    new_conformers_no_energy = list()
    lowest_conf_i = None
    for i in range(max_combination_iterations):
        newest_conformers_dict, newest_conformer_list = dict(), list()  # Conformers from the current iteration.
        for tor, sampling_points in zip(multiple_tors, multiple_sampling_points):
            xyzs, energies = change_dihedrals_and_force_field_it(label, mol, xyz=base_xyz, torsions=[tor],
                                                                 new_dihedrals=[[sp] for sp in sampling_points],
                                                                 force_field=force_field)
            newest_conformers_dict[tor] = list()  # Keys are torsions for plotting.
            for xyz, energy, dihedral in zip(xyzs, energies, sampling_points):
                exists = False
                dmat1, fl_distance1 = None, None
                for conf in new_conformers + newest_conformer_list:
                    # compare_confs_fl() returns ``dmat1`` unchanged on the dissimilar path and a
                    # computed one on the similar path, so it is only ever None while it has not
                    # been needed yet.
                    fl_distance1, dmat1, conf, similar = converter.compare_confs_fl(
                        xyz, conf, fl_distance1=fl_distance1, dmat1=dmat1)
                    if not similar:
                        continue
                    if converter.compare_confs(xyz, conf['xyz'], skip_conversion=True, dmat1=dmat1, dmat2=conf['dmat']):
                        exists = True
                        break
                if xyz is not None and energy is not None:
                    conformer = {'index': len_conformers + len(new_conformers) + len(newest_conformer_list),
                                 'xyz': xyz,
                                 'FF energy': energy,
                                 'source': f'Changing dihedrals on most stable conformer, iteration {i}',
                                 'torsion': tor,
                                 # The seed angle this conformer was generated from, not a measurement
                                 # of 'xyz' (see change_dihedrals_and_force_field_it).
                                 'dihedral': round(dihedral, 2),
                                 'dmat': dmat1,
                                 'fl_distance': fl_distance1}
                    newest_conformers_dict[tor].append(conformer)
                    if not exists:
                        newest_conformer_list.append(conformer)
                elif xyz is None:
                    # If xyz is None, atoms have collided.
                    logger.debug(f'\n\natoms colliding in {label} for torsion {tor} and dihedral {dihedral}\n')
                elif energy is None:
                    new_conformers_no_energy.append(
                        {'index': len_conformers + len(new_conformers) + len(newest_conformer_list),
                         'xyz': xyz,
                         'FF energy': None,
                         'source': f'Changing dihedrals on most stable conformer, iteration {i}, but FF energy is None',
                         'torsion': tor,
                         'dihedral': round(dihedral, 2),
                         'dmat': dmat1,
                         'fl_distance': fl_distance1})
        new_conformers.extend(newest_conformer_list)
        if not newest_conformer_list:
            break
        lowest_conf_i = get_lowest_confs(label, newest_conformer_list, n=1)[0]
        if lowest_conf_i['FF energy'] < base_energy - BASE_CONFORMER_ENERGY_TOL:
            base_energy = lowest_conf_i['FF energy']
            base_xyz = lowest_conf_i['xyz']
        else:
            break
    if plot_path is not None and lowest_conf_i is not None:
        logger.info(converter.xyz_to_str(lowest_conf_i['xyz']))
        arc.plotter.draw_structure(xyz=lowest_conf_i['xyz'])
        num_comb = arc.plotter.plot_torsion_angles(torsion_angles, multiple_sampling_points_dict,
                                                   wells_dict=wells_dict, e_conformers=newest_conformers_dict,
                                                   de_threshold=de_threshold, plot_path=plot_path)
        if num_comb is not None:
            if num_comb > 1000:
                num_comb_str = f'{num_comb:.2E}'
            else:
                num_comb_str = str(num_comb)
            logger.info(f'Number of conformer combinations for {label} after reduction: {num_comb_str}')
    if de_threshold is not None and new_conformers:
        min_e = min(conf['FF energy'] for conf in new_conformers)
        new_conformers = [conf for conf in new_conformers if conf['FF energy'] - min_e < de_threshold]
    if len(new_conformers) == 0 and len(new_conformers_no_energy) > 0:
        return new_conformers_no_energy
    return new_conformers


def generate_all_combinations(label, mol, base_xyz, multiple_tors, multiple_sampling_points, len_conformers=-1,
                              torsions=None, force_field='MMFF94s'):
    """
    Generate all combinations of torsion wells from a base conformer.

    Args:
        label (str): The species' label.
        mol (Molecule): The RMG molecule with the connectivity information.
        base_xyz (dict): The base 3D geometry to be changed.
        multiple_tors (list): Entries are torsion tuples of non-symmetric torsions.
        multiple_sampling_points (list): Entries are lists of dihedral angles (sampling points), respectively correspond
                                         to torsions in multiple_tors.
        len_conformers (int, optional): The length of the existing conformers list (for consecutive numbering).
        force_field (str, optional): The type of force field to use.
        torsions (list, optional): A list of all possible torsions in the molecule. Will be determined if not given.

    Returns:
        list: New conformer combinations, entries are conformer dictionaries.
    """
    # Generate sampling points combinations.
    product_combinations = list(product(*multiple_sampling_points))
    new_conformers = list()

    if multiple_tors:
        xyzs, energies = change_dihedrals_and_force_field_it(label, mol, xyz=base_xyz, torsions=multiple_tors,
                                                             new_dihedrals=product_combinations,
                                                             force_field=force_field)
        for xyz, energy in zip(xyzs, energies):
            if xyz is not None:
                new_conformers.append({'index': len_conformers + len(new_conformers),
                                       'xyz': xyz,
                                       'FF energy': energy,
                                       'source': 'Generated all combinations from scan map'})
    else:
        # No multiple torsions (all torsions are symmetric or no torsions in the molecule), this is a trivial case.
        energy = get_force_field_energies(label, mol, num_confs=None, xyz=base_xyz, force_field=force_field,
                                          optimize=True, suppress_warning=True)[1]
        if energy is not None and len(energy):
            energy = energy[0]
        else:
            return list()
        new_conformers.append({'index': len_conformers + len(new_conformers),
                               'xyz': base_xyz,
                               'FF energy': energy,
                               'source': 'Generated all combinations from scan map (trivial case)'})
    if torsions is None:
        torsions = determine_rotors([mol])
    new_conformers = determine_dihedrals(new_conformers, torsions)
    return new_conformers


def generate_force_field_conformers(label,
                                    mol_list,
                                    torsion_num,
                                    charge,
                                    multiplicity,
                                    xyzs=None,
                                    num_confs=None,
                                    force_field='MMFF94s',
                                    economic_generation=False,
                                    ) -> list[dict]:
    """
    Generate conformers using RDKit and OpenBabel and optimize them using a force field
    Also consider user guesses in `xyzs`.

    Args:
        label (str): The species' label.
        mol_list (list): Entries are Molecule objects representing resonance structures of a chemical species.
        xyzs (list, optional): Entries are xyz coordinates in dict format, given as initial guesses.
        torsion_num (int): The number of torsions identified in the molecule.
        charge (int): The net charge of the species.
        multiplicity (int): The species spin multiplicity.
        num_confs (int, optional): The number of conformers to generate.
        force_field (str, optional): The type of force field to use.
        economic_generation (bool, optional): When ``num_confs`` is not given, scale the auto-determined
                                              conformer count down (still a function of n_rotors / n_heavy).

    Raises:
        ConformerError: If xyzs is given and it is not a list, or its entries are not strings.

    Returns:
        list: Entries are conformer dictionaries.
    """
    conformers = list()
    number_of_heavy_atoms = len([atom for atom in mol_list[0].atoms if atom.is_non_hydrogen()])
    if num_confs is None:
        num_confs, num_chiral_centers = determine_number_of_conformers_to_generate(
            label=label, heavy_atoms=number_of_heavy_atoms, torsion_num=torsion_num, mol=mol_list[0],
            xyz=xyzs[0] if xyzs is not None else None, minimalist=economic_generation)
    else:
        num_chiral_centers = ''
    chiral_centers = '' if not num_chiral_centers else f', {num_chiral_centers} chiral centers,'
    logger.info(f'Species {label} has {number_of_heavy_atoms} heavy atoms{chiral_centers} and {torsion_num} torsions. '
                f'Using {num_confs} random conformers.')
    for mol in mol_list:
        ff_xyzs, ff_energies = list(), list()
        try:
            ff_xyzs, ff_energies = get_force_field_energies(label,
                                                            mol,
                                                            num_confs=num_confs,
                                                            force_field=force_field,
                                                            )
        except ValueError as e:
            logger.warning(f'Could not generate conformers for {label}, failed with: {e}')
        if ff_xyzs:
            for xyz, energy in zip(ff_xyzs, ff_energies):
                conformers.append({'xyz': xyz,
                                   'index': len(conformers),
                                   'FF energy': energy,
                                   'source': force_field})
    # User guesses
    if xyzs is not None and xyzs:
        if not isinstance(xyzs, list):
            raise ConformerError(f'The xyzs argument must be a list, got {xyzs}')
        for xyz in xyzs:
            if not isinstance(xyz, dict):
                raise ConformerError(f'Each entry in xyzs must be a dictionary, got {xyz}')
            mol = perceive_molecule_from_xyz(xyz, charge=charge, multiplicity=multiplicity, n_radicals=None)
            conformers.append({'xyz': xyz,
                               'index': len(conformers),
                               'FF energy': get_force_field_energies(label, mol=mol, xyz=xyz,
                                                                     optimize=True, force_field=force_field)[1][0],
                               'source': 'User Guess'})
    return conformers


def change_dihedrals_and_force_field_it(label, mol, xyz, torsions, new_dihedrals, optimize=None,
                                        force_field='MMFF94s'):
    """
    Change dihedrals of specified torsions according to the new dihedrals specified, and get FF energies.

    Example::

        torsions = [(1, 2, 3, 4), (9, 4, 7, 1)]
        new_dihedrals = [[90, 120], [90, 300], [180, 270], [30, 270]]

    This will calculate the energy of the original conformer (defined using `xyz`).
    We iterate through new_dihedrals. The torsions are set accordingly and the energy and xyz of the newly
    generated conformer are kept.
    We assume that each list entry in new_dihedrals is of the length of the torsions list (2 in the example).

    Note that each requested dihedral is a *seed* for the force field minimization, not a constraint: the
    torsion is set rigidly and the resulting geometry is then relaxed, so the returned conformer's actual
    dihedral may differ from the requested one (the minimum of a torsional well does not generally sit on
    the sampling grid). The returned xyz and energy always describe the same relaxed structure.

    Args:
        label (str): The species' label.
        mol (Molecule): The RMG molecule with the connectivity information.
        xyz (dict): The base 3D geometry to be changed.
        torsions (list): Entries are torsion tuples for which the dihedral will be changed relative to xyz.
        new_dihedrals (list): Entries are same size lists of dihedral angles (floats) corresponding to the torsions.
        optimize (bool, optional): Deprecated and ignored. Kept only so that legacy positional calls
                                   (which used to bind this argument to the removed ``optimize`` parameter)
                                   do not silently corrupt ``force_field``. The returned geometry is always
                                   the FF-optimized one, matching the returned energy. If a caller passes a
                                   value explicitly, a deprecation warning is logged.
        force_field (str, optional): The type of force field to use.

    Returns:
        tuple[list, list]:
            - The conformer FF energies corresponding to the list of dihedrals.
            - The conformer xyz geometries corresponding to the list of dihedrals.
    """
    if optimize is not None:
        logger.warning('The "optimize" argument of change_dihedrals_and_force_field_it is deprecated and ignored; '
                       'the returned geometry is always FF-optimized to match the returned energy.')
    if isinstance(xyz, str):
        xyz = converter.str_to_xyz(xyz)

    if torsions is None or new_dihedrals is None:
        xyz, energy = get_force_field_energies(label, mol=mol, xyz=xyz, optimize=True,
                                               force_field=force_field, suppress_warning=True)
        return xyz, energy

    xyzs, energies = list(), list()
    # make sure new_dihedrals is a list of lists (or tuples):
    if isinstance(new_dihedrals, (int, float)):
        new_dihedrals = [[new_dihedrals]]
    if isinstance(new_dihedrals, list) and not isinstance(new_dihedrals[0], (list, tuple)):
        new_dihedrals = [new_dihedrals]

    for dihedrals in new_dihedrals:
        xyz_dihedrals = xyz
        for torsion, dihedral in zip(torsions, dihedrals):
            conf, rd_mol = converter.rdkit_conf_from_mol(mol, xyz_dihedrals)
            torsion_0_indexed = [tor - 1 for tor in torsion]
            xyz_dihedrals = converter.set_rdkit_dihedrals(conf, rd_mol, torsion_0_indexed, deg_abs=dihedral)
        xyz_, energy = get_force_field_energies(label, mol=mol, xyz=xyz_dihedrals, optimize=True,
                                                force_field=force_field, suppress_warning=True)
        if energy and xyz_:
            energies.append(energy[0])
            xyzs.append(xyz_[0])
        else:
            energies.append(None)
            xyzs.append(xyz_dihedrals)
    return xyzs, energies


def determine_rotors(mol_list):
    """
    Determine possible unique rotors in the species to be treated as hindered rotors.

    Args:
        mol_list (list): Localized structures (Molecule objects) by which all rotors will be determined.

    Returns:
        tuple[list, list]:
            - A list of indices of scan pivots.
            - A list of indices of top atoms (including one of the pivotal atoms) corresponding to the torsions.
    """
    torsions, tops = list(), list()
    for mol in mol_list:
        rotors = find_internal_rotors(mol)
        for new_rotor in rotors:
            for existing_torsion in torsions:
                if existing_torsion == new_rotor['scan']:
                    break
            else:
                torsions.append(new_rotor['scan'])
                tops.append(new_rotor['top'])
    return torsions, tops


def determine_number_of_conformers_to_generate(label: str,
                                               heavy_atoms: int,
                                               torsion_num: int,
                                               mol: Molecule | None = None,
                                               xyz: dict | None = None,
                                               minimalist: bool = False,
                                               ) -> tuple[int, int]:
    """
    Determine the number of conformers to generate using molecular mechanics.

    Args:
        label (str): The species' label.
        heavy_atoms (int): The number of heavy atoms in the molecule.
        torsion_num (int): The number of potential torsions in the molecule.
        mol (Molecule, optional): The RMG Molecule object.
        xyz (dict, optional): The xyz coordinates.
        minimalist (bool, optional): Whether to return a small number of conformers, useful when this is just a guess
                                     before fitting a force field. True to be minimalistic.

    Raises:
        ConformerError: If the number of conformers to generate cannot be determined.

    Returns:
        tuple[int, int]:
            - The number of conformers to generate.
            - The number of chiral centers.
    """
    if isinstance(torsion_num, list):
        torsion_num = len(torsion_num)

    for heavy_range, num_confs_1 in CONFS_VS_HEAVY_ATOMS.items():
        if heavy_range[1] == 'inf' and heavy_atoms >= heavy_range[0]:
            break
        elif heavy_range[1] >= heavy_atoms >= heavy_range[0]:
            break
    else:
        raise ConformerError(f'Could not determine the number of conformers to generate according to the number '
                             f'of heavy atoms ({heavy_atoms}) in {label}. The CONFS_VS_HEAVY_ATOMS dictionary might be '
                             f'corrupt, got:\n {CONFS_VS_HEAVY_ATOMS}')

    for torsion_range, num_confs_2 in CONFS_VS_TORSIONS.items():
        if torsion_range[1] == 'inf' and torsion_num >= torsion_range[0]:
            break
        elif torsion_range[1] >= torsion_num >= torsion_range[0]:
            break
    else:
        raise ConformerError(f'Could not determine the number of conformers to generate according to the number '
                             f'of torsions ({torsion_num}) in {label}. The CONFS_VS_TORSIONS dictionary might be '
                             f'corrupt, got:\n {CONFS_VS_TORSIONS}')

    if minimalist:
        num_confs = min(num_confs_1, num_confs_2, 250)
    else:
        num_confs = max(num_confs_1, num_confs_2)

    # increase the number of conformers if there are more than two chiral centers
    num_chiral_centers = 0
    if mol is None and xyz is not None:
        mol = perceive_molecule_from_xyz(xyz,
                                         charge=mol.get_net_charge() if mol is not None else 0,
                                         multiplicity=mol.multiplicity if mol is not None else None,
                                         n_radicals=None,
                                         )
    if mol is not None and xyz is None:
        xyzs = get_force_field_energies(label, mol, num_confs=1, suppress_warning=True)[0]
        xyz = xyzs[0] if len(xyzs) else None
    if mol is not None and xyz is not None:
        num_chiral_centers = get_number_of_chiral_centers(label, mol, xyz=xyz, just_get_the_number=True)
    if num_chiral_centers > 2:
        num_confs = int(num_confs * num_chiral_centers)

    return num_confs, num_chiral_centers


def determine_dihedrals(conformers, torsions):
    """
    For each conformer in `conformers` determine the respective dihedrals.

    Args:
        conformers (list): Entries are conformer dictionaries.
        torsions (list): All possible torsions in the molecule.

    Returns:
        list: Entries are conformer dictionaries.
    """
    for conformer in conformers:
        if isinstance(conformer['xyz'], str):
            xyz = converter.str_to_xyz(conformer['xyz'])
        else:
            xyz = conformer['xyz']
        if 'torsion_dihedrals' not in conformer or not conformer['torsion_dihedrals']:
            conformer['torsion_dihedrals'] = dict()
            for torsion in torsions:
                dihedral = vectors.calculate_dihedral_angle(coords=xyz['coords'], torsion=torsion, index=1)
                conformer['torsion_dihedrals'][tuple(torsion)] = dihedral
    return conformers


def determine_torsion_sampling_points(label, torsion_angles, smeared_scan_res=None, symmetry=1):
    """
    Determine how many points to consider in each well of a torsion for conformer combinations.

    Args:
        label (str): The species' label.
        torsion_angles (list): Well angles in the torsion.
        smeared_scan_res (float, optional): The resolution (in degrees) for scanning smeared wells.
        symmetry (int, optional): The torsion symmetry number.

    Returns:
        tuple[list, list]:
            - Sampling points for the torsion.
            - Each entry is a well dictionary with the keys
              ``start_idx``, ``end_idx``, ``start_angle``, ``end_angle``, ``angles``.
    """
    smeared_scan_res = smeared_scan_res or SMEARED_SCAN_RESOLUTIONS
    sampling_points = list()
    wells = get_wells(label, torsion_angles, blank=WELL_GAP)
    if symmetry % len(wells) == 0:
        symmetry = len(wells)
    for i, well in enumerate(wells):
        width = abs(well['end_angle'] - well['start_angle'])
        mean = sum(well['angles']) / len(well['angles'])
        if width <= 2 * smeared_scan_res:
            sampling_points.append(mean)
        else:
            num = int(width / smeared_scan_res)
            padding = abs(mean - well['start_angle'] - ((num - 1) * smeared_scan_res) / 2)
            sampling_points.extend([padding + well['angles'][0] + smeared_scan_res * j for j in range(int(num))])
        if symmetry > 1 and i == len(wells) / symmetry - 1:
            break
    return sampling_points, wells


def determine_torsion_symmetry(label, top1, mol_list, torsion_scan):
    """
    Check whether a torsion is symmetric.
    If a torsion well is "well-defined" and not smeared, it could be symmetric.
    Check the groups attached to the rotor pivots to determine whether it is indeed symmetric
    We don't care about the actual rotor symmetry number here, since we plan to just use the first well
    (they're all the same).

    Args:
        label (str): The species' label.
        top1 (list): A list of atom indices on one side of the torsion, including the pivotal atom.
        mol_list (list): A list of molecules.
        torsion_scan (list): The angles corresponding to this torsion from all conformers.

    Returns:
        int: The rotor symmetry number.
    """
    symmetry = 1
    check_tops = [1, 1]  # flags for checking top1 and top2
    mol = mol_list[0]
    top2 = [i + 1 for i in range(len(mol.atoms)) if i + 1 not in top1]
    for j, top in enumerate([top1, top2]):
        # A quick bypass for carbon rotors that have three equal elements with only one bond that is connected to the carbon atom
        if len(top) == 4 and mol.atoms[top[0] - 1].is_carbon() \
                and all(mol.atoms[top[1] - 1].symbol == mol.atoms[top[i] - 1].symbol for i in range(2, 4)) \
                    and all(len(mol.atoms[top[i] - 1].bonds) == 1 for i in range(1, 4)):
            symmetry *= 3
            check_tops[j] = 0
        # A quick bypass for methylene radicals:
        if len(top) == 3 and mol.atoms[top[0] - 1].is_carbon() and mol.atoms[top[0] - 1].radical_electrons == 1 \
                and all([mol.atoms[top[i] - 1].is_hydrogen() for i in range(1, 3)]):
            symmetry *= 2
            check_tops[j] = 0
        # A quick bypass for benzene rings:
        elif len(top) == 11 and sum([mol.atoms[top[i] - 1].is_carbon() for i in range(11)]) == 6 \
                and sum([mol.atoms[top[i] - 1].is_hydrogen() for i in range(11)]) == 5:
            symmetry *= 2
            check_tops[j] = 0
    # treat the torsion list as cyclic, search for at least two blank parts of at least 60 degrees each
    # if the means of all data parts of the scan are uniformly scattered, the torsion might be symmetric
    wells = get_wells(label=label, angles=torsion_scan, blank=60)

    distances, well_widths = list(), list()
    for i in range(len(wells)):
        well_widths.append(abs(wells[i]['end_angle'] - wells[i]['start_angle']))
        if i > 0:
            distances.append(int(round(abs(wells[i]['start_angle'] - wells[i - 1]['end_angle'])) / 10) * 10)
    mean_well_width = sum(well_widths) / len(well_widths)

    if len(wells) in [1, 2, 3, 4, 6, 9] and all([distance == distances[0] for distance in distances]) \
            and all([abs(width - mean_well_width) / mean_well_width < determine_well_width_tolerance(mean_well_width)
                     for width in well_widths]):
        # All well distances and widths are equal. The torsion scan might be symmetric, check the groups
        for j, top in enumerate([top1, top2]):
            if check_tops[j]:
                groups, grp_idx, groups_indices = list(), list(), list()
                sssr_list = mol.get_deterministic_sssr()
                sssr_index_list = [[mol.atoms.index(atom) for atom in ring] for ring in sssr_list]
                atom_in_ring = dict()
                for atom in mol.atoms[top[0] - 1].edges.keys():
                    atom_index = mol.atoms.index(atom)
                    for i, ring in enumerate(sssr_index_list):
                        if atom_index in ring:
                            if atom_index in atom_in_ring:
                                atom_in_ring[atom_index].append(i)
                            else:
                                atom_in_ring[atom_index] = [i]
                    if mol.vertices.index(atom) + 1 in top:
                        atom_indices = determine_top_group_indices(
                            mol=mol, atom1=mol.atoms[top[0] - 1], atom2=atom, index=0)[0]
                        groups.append(to_group(mol, atom_indices))
                        grp_idx.append(atom_indices)
                        groups_indices.append([g + 1 for g in atom_indices])
                flat_list = [num for sublist in atom_in_ring.values() for num in sublist]
                if len(flat_list) != len(set(flat_list)):
                    break
                # hard-coding for NO2/NS2 groups, since the two O or S atoms have different atom types in each localized
                # structure, hence are not isomorphic
                if len(top) == 3 and mol.atoms[top[0] - 1].atomtype.label == 'N5dc' \
                        and (all([mol.atoms[top[k] - 1].atomtype.label in ['O2d', 'O0sc'] for k in [1, 2]])
                             or all([mol.atoms[top[k] - 1].atomtype.label in ['S2d', 'S0sc'] for k in [1, 2]])):
                    symmetry *= 2
                # all other groups:
                elif not mol.atoms[top[0] - 1].lone_pairs > 0 and not mol.atoms[top[0] - 1].radical_electrons > 0 \
                        and all([groups[0].is_isomorphic(group, save_order=True) for group in groups[1:]]):
                    symmetry *= len(groups)
    return symmetry


def add_missing_symmetric_torsion_values(top1, mol_list, torsion_scan):
    """
    Add symmetry to a torsion scan in the rotor for efficient conformer generation.

    Args:
        top1 (list): A list of atom indices on one side of the torsion, including the pivotal atom.
        mol_list (list): A list of molecules.
        torsion_scan (list): The angles corresponding to this torsion from all conformers.

    Returns:
        torsion_scan (list): The modified torsion_scan with added symmetric angles.
    """
    mol = mol_list[0]
    top2 = [i + 1 for i in range(len(mol.atoms)) if i + 1 not in top1]
    for j, top in enumerate([top1, top2]):
        # A quick bypass for carbon rotors that have three equal elements (e.g., CH3 or CF3) with only one bond that is connected to the carbon atom
        # For such rotors, if a torsion angle difference of 60 degrees is found during the sampling, we would like to manually add this gap for the existing symmetries
        if len(top) == 4 and mol.atoms[top[0] - 1].is_carbon() \
                and all(mol.atoms[top[1] - 1].symbol == mol.atoms[top[i] - 1].symbol for i in range(2, 4)) \
                    and all(len(mol.atoms[top[i] - 1].bonds) == 1 for i in range(1, 4)):

            new_angles = []
            for angle in torsion_scan:
                test_angle = (angle + 60) % 360
                if any((test_angle - 5) % 360 <= existing_angle <= (test_angle + 5) % 360 for existing_angle in torsion_scan):
                    for angle_tba in torsion_scan:
                        new_angle = (angle_tba + 60) % 360  # Calculate new angle and ensure it wraps around at 360
                        # Check if the new angle, adjusted by ±30 degrees, overlaps with any existing angles
                        if not any((new_angle - 30) % 360 <= existing_angle <= (new_angle + 30) % 360 for existing_angle in torsion_scan + new_angles):
                            new_angles.append(new_angle)
                            break
    
            # Extend the original list with non-overlapping new angles
            torsion_scan.extend(new_angles)
            torsion_scan.sort()  # Sort the list to maintain order

    return torsion_scan


def determine_well_width_tolerance(mean_width):
    """
    Determine the tolerance by which well widths are determined to be nearly equal using a simple hyperbolic form.

    Args:
        mean_width (float): The mean well width in degrees.

    Returns:
        float: The tolerance.
    """
    if mean_width <= 0:
        raise ValueError("mean_width must be positive")
    baseline = 1.0
    scale = 2.0
    return baseline + scale / mean_width


def get_lowest_confs(label: str,
                     confs: dict | list,
                     n: int | None = 10,
                     e: float | None = 5.0,
                     energy: str = 'FF energy',
                     ) -> list:
    """
    Get the most stable conformer.

    Args:
        label (str): The species' label.
        confs (dict, list): Entries are either conformer dictionaries or a length two list of xyz coordinates and energy
        n (int, optional): Number of lowest conformers to return.
        e (float, optional): The energy threshold above the lowest energy conformer in kcal/mol
                             below which all conformers will be returned.
        energy (str, optional): The energy attribute to search by. Currently only 'FF energy' is supported.

    Raises:
        ConformerError: If n < 1, e < 0, both n and e are ``None``, or if no conformers are given.

    Returns:
        list: Conformer dictionaries.
    """
    if e is not None:
        if e < 0:
            raise ConformerError(f'e cannot be negative, got: {e}')
    elif n is not None:
        if n < 1:
            raise ConformerError(f'n cannot be lower than 1, got: {n}')
    else:
        raise ConformerError('Either `n` or `e` must be specified')
    if not confs or confs is None:
        raise ConformerError(f'get_lowest_confs() got no conformers for {label}')

    if isinstance(confs[0], list):
        conformer_list = list()
        for entry in confs:
            if entry[1] is not None:
                conformer_list.append({'xyz': entry[0], energy: entry[1]})
    elif isinstance(confs[0], dict):
        conformer_list = [conformer for conformer in confs if energy in conformer and conformer[energy] is not None]
    else:
        raise ConformerError(f'confs could either be a list of dictionaries or a list of lists. '
                             f'Got a list of {type(confs[0])}s for {label}')

    conformer_list.sort(key=lambda conformer: conformer[energy], reverse=False)
    if e is not None:
        min_e = min([conf[energy] for conf in conformer_list])
    lowest_confs = [conformer_list[0]]
    for index in range(len(conformer_list)):
        if (e is not None and conformer_list[index][energy] > min_e + e) or (n is not None and len(lowest_confs) >= n):
            break
        if index > 0:
            for lowest_conf in lowest_confs:
                _, dmat1, lowest_conf, similar = converter.compare_confs_fl(conformer_list[index]['xyz'],lowest_conf)
                if not similar or not converter.compare_confs(conformer_list[index]['xyz'], lowest_conf['xyz'],
                                                              skip_conversion=True,
                                                              dmat1=dmat1,dmat2=lowest_conf['dmat']):
                    lowest_confs.append(conformer_list[index]) if lowest_conf==lowest_confs[-1] else None
                else:
                    break
    return lowest_confs


def get_torsion_angles(label, conformers, torsions, mol_list=None, tops=None):
    """
    Populate each torsion pivots with all available angles from the generated conformers.

    Args:
        label (str): The species' label.
        conformers (list): The conformers from which to extract the angles.
        torsions (list): The torsions to consider.
        mol_list (list, optional): A list of Molecule objects.
        tops (list, optional): A list of tops corresponding to torsions.

    Returns:
        dict: The torsion angles. Keys are torsion tuples, values are lists of all corresponding angles from conformers.
    """
    torsion_angles = dict()
    if len(conformers) and not any(['torsion_dihedrals' in conformer for conformer in conformers]):
        raise ConformerError(f'Could not determine dihedral torsion angles for {label}. '
                             f'Consider calling `determine_dihedrals()` first.')
    for conformer in conformers:
        if 'torsion_dihedrals' in conformer and conformer['torsion_dihedrals']:
            for torsion in torsions:
                if tuple(torsion) not in torsion_angles:
                    torsion_angles[tuple(torsion)] = list()
                torsion_angles[tuple(torsion)].append(conformer['torsion_dihedrals'][tuple(torsion)])
    for tor in torsion_angles.keys():
        torsion_angles[tor].sort()
    if mol_list is not None and tops is not None:
        for torsion, top in zip(torsions, tops):
            torsion_angles[tuple(torsion)] = add_missing_symmetric_torsion_values(top, mol_list, torsion_angles[tuple(torsion)])
    return torsion_angles


def get_force_field_energies(label: str,
                             mol: Molecule,
                             num_confs: int = None,
                             xyz: dict = None,
                             force_field: str = 'MMFF94s',
                             try_uff: bool = True,
                             optimize: bool = True,
                             try_ob: bool = False,
                             suppress_warning: bool = False,
                             ) -> tuple[list, list]:
    """
    Determine force field energies using RDKit.
    If ``num_confs`` is given, random 3D geometries will be generated. If xyz is given, it will be directly used instead.
    The coordinates are returned in the order of atoms in mol.

    Args:
        label (str): The species' label.
        mol (Molecule): The RMG molecule object with connectivity and bond order information.
        num_confs (int, optional): The number of random 3D conformations to generate.
        xyz (dict, optional): The 3D coordinates guess.
        force_field (str, optional): The type of force field to use.
        try_uff (bool, optional): Whether to try UFF if MMFF94(s) fails. ``True`` by default.
        optimize (bool, optional): Whether to first optimize the conformer using FF. True to optimize.
        try_ob (bool, optional): Whether to try OpenBabel if RDKit fails. ``True`` to try, ``True`` by default.
        suppress_warning (bool, optional): Whether to suppress OpenBabel warnings. ``False`` by default.

    Raises:
        ConformerError: If conformers could not be generated.

    Returns:
        tuple[list, list]:
            - Entries are xyz coordinates, each in a dict format.
            - Entries are the FF energies (in kcal/mol).
    """
    xyzs, energies = list(), list()
    if force_field.lower() in ['mmff94', 'mmff94s', 'uff']:
        rd_mol = embed_rdkit(label, mol, num_confs=num_confs, xyz=xyz)
        if rd_mol is not None:
            xyzs, energies = rdkit_force_field(label,
                                               rd_mol,
                                               mol,
                                               force_field=force_field,
                                               try_uff=try_uff,
                                               optimize=optimize,
                                               )
    if not len(xyzs) and force_field.lower() in ['gaff', 'mmff94', 'mmff94s', 'uff', 'ghemical'] and try_ob:
        if not suppress_warning:
            logger.warning(f'Using OpenBabel (instead of RDKit) as a fall back method to generate conformers for {label}. '
                           f'This is often slower.')
        xyzs, energies = openbabel_force_field(label,
                                               mol,
                                               num_confs,
                                               xyz=xyz,
                                               force_field=force_field,
                                               )
    if not len(xyzs):
        if force_field.lower() not in ['mmff94', 'mmff94s', 'uff', 'gaff', 'ghemical']:
            raise ConformerError(f'Unrecognized force field for {label}. Should be either MMFF94, MMFF94s, UFF, '
                                 f'Ghemical, or GAFF. Got: {force_field}.')
    return xyzs, energies


def openbabel_force_field_on_rdkit_conformers(label, rd_mol, force_field='MMFF94s', optimize=True):
    """
    Optimize RDKit conformers by OpenBabel using a force field (MMFF94 or MMFF94s are recommended).
    This is a fallback method when RDKit fails to generate force field optimized conformers.

    Args:
        label (str): The species' label.
        rd_mol (RDKit RDMol): The RDKit molecule with embedded conformers to optimize.
        force_field (str, optional): The type of force field to use.
        optimize (bool, optional): Whether to first optimize the conformer using FF. True to optimize.

    Returns:
        tuple[list, list]:
            - Entries are optimized xyz's in a dictionary format.
            - Entries are float numbers representing the energies (in kcal/mol).
    """
    xyzs, energies = list(), list()
    if not rd_mol.GetNumConformers():
        logger.warning(f'Could not generate conformers for {label} via OpenBabel')
        return xyzs, energies
    # Set up Openbabel input and output format
    obconversion = ob.OBConversion()
    obconversion.SetInAndOutFormats('xyz', 'xyz')
    # Set up Openbabel force field
    ff = ob.OBForceField.FindForceField(force_field)
    symbols = [rd_atom.GetSymbol() for rd_atom in rd_mol.GetAtoms()]
    for i in range(rd_mol.GetNumConformers()):
        # Convert RDKit conformer to xyz string
        conf = rd_mol.GetConformer(i)
        xyz_str = f'{conf.GetNumAtoms()}\n\n'
        for j in range(conf.GetNumAtoms()):
            xyz_str += symbols[j] + '      '
            pt = conf.GetAtomPosition(j)
            xyz_str += '   '.join([str(pt.x), str(pt.y), str(pt.z)]) + '\n'
        # Build OpenBabel molecule from xyz string
        ob_mol = ob.OBMol()
        obconversion.ReadString(ob_mol, xyz_str)
        ff.Setup(ob_mol)
        # Optimize the molecule if needed
        if optimize:
            ff.ConjugateGradients(2000)
        # Export xyzs and energies
        ob_mol.GetCoordinates()
        ff.GetCoordinates(ob_mol)
        energies.append(ff.Energy())
        xyz_str = '\n'.join(obconversion.WriteString(ob_mol).splitlines()[2:])
        xyzs.append(converter.str_to_xyz(xyz_str))
    return xyzs, energies


def mix_rdkit_and_openbabel_force_field(label,
                                        mol,
                                        num_confs=None,
                                        xyz=None,
                                        force_field='GAFF',
                                        try_ob=False):
    """
    Optimize conformers using a force field (GAFF, MMFF94s, MMFF94, UFF, Ghemical)
    Use RDKit to generate the random conformers (OpenBabel isn't good enough),
    but use OpenBabel to optimize them (RDKit doesn't have GAFF).

    Args:
        label (str): The species' label.
        mol (Molecule, optional): The RMG molecule object with connectivity and bond order information.
        num_confs (int, optional): The number of random 3D conformations to generate.
        xyz (string or list, optional): The 3D coordinates in either a string or an array format.
        force_field (str, optional): The type of force field to use.
        try_ob (bool, optional): Whether to try OpenBabel if RDKit fails. ``True`` to try, ``False`` by default.

    Returns:
        tuple[list, list]:
            - Entries are optimized xyz's in a list format.
            - Entries are float numbers representing the energies in kcal/mol.
    """
    xyzs, energies = list(), list()
    rd_mol = embed_rdkit(label, mol, num_confs=num_confs, xyz=xyz)
    if rd_mol is None:
        return xyzs, energies
    unoptimized_xyzs = list()
    for i in range(rd_mol.GetNumConformers()):
        conf, xyz = rd_mol.GetConformer(i), list()
        for j in range(conf.GetNumAtoms()):
            pt = conf.GetAtomPosition(j)
            xyz.append([pt.x, pt.y, pt.z])
        xyz = [xyz[j] for j, _ in enumerate(xyz)]  # reorder
        unoptimized_xyzs.append(xyz)

    if try_ob:
        if not len(unoptimized_xyzs):
            # use OB as the fallback method
            logger.warning(f'Using OpenBabel (instead of RDKit) as a fall back method to generate conformers for {label}. '
                           f'This is often slower, and prohibits ARC from using all features of the conformers module.')
            xyzs, energies = openbabel_force_field(label, mol, num_confs, force_field=force_field)

        else:
            for xyz in unoptimized_xyzs:
                xyzs_, energies_ = openbabel_force_field(label, mol, num_confs, xyz=xyz, force_field=force_field)
                xyzs.extend(xyzs_)
                energies.extend(energies_)
    return xyzs, energies


def openbabel_force_field(label, mol, num_confs=None, xyz=None, force_field='GAFF', method='diverse'):
    """
    Optimize conformers using a force field (GAFF, MMFF94s, MMFF94, UFF, Ghemical).

    Args:
        label (str): The species' label.
        mol (Molecule, optional): The RMG molecule object with connectivity and bond order information.
        num_confs (int, optional): The number of random 3D conformations to generate.
        xyz (dict, optional): The 3D coordinates.
        force_field (str, optional): The type of force field to use.
        method (str, optional): The conformer searching method to use in OpenBabel.
                                For method description, see https://openbabel.org/dev-api/group__conformer.shtml

    Returns:
        tuple[list, list]:
            - Entries are optimized xyz's in a list format.
            - Entries are float numbers representing the energies in kcal/mol.
    """
    xyzs, energies = list(), list()
    ff = ob.OBForceField.FindForceField(force_field)

    if xyz is not None:
        obmol = ob.OBMol()
        atoms = mol.vertices
        ob_atom_ids = dict()
        for i, atom in enumerate(atoms):
            a = obmol.NewAtom()
            a.SetAtomicNum(atom.number)
            a.SetVector(xyz['coords'][i][0], xyz['coords'][i][1], xyz['coords'][i][2])
            if atom.element.isotope != -1:
                a.SetIsotope(atom.element.isotope)
            a.SetFormalCharge(atom.charge)
            ob_atom_ids[atom] = a.GetId()
        orders = {1: 1, 2: 2, 3: 3, 4: 4, 1.5: 5}
        for atom1 in mol.vertices:
            for atom2, bond in atom1.edges.items():
                if bond.is_hydrogen_bond():
                    continue
                index1 = atoms.index(atom1)
                index2 = atoms.index(atom2)
                if index1 < index2:
                    obmol.AddBond(index1 + 1, index2 + 1, orders[bond.order])

        # optimize
        ff.Setup(obmol)
        ff.SetLogLevel(0)
        ff.SetVDWCutOff(6.0)  # The VDW cut-off distance (default=6.0)
        ff.SetElectrostaticCutOff(10.0)  # The Electrostatic cut-off distance (default=10.0)
        ff.SetUpdateFrequency(10)  # The frequency to update the non-bonded pairs (default=10)
        ff.EnableCutOff(False)  # Use cut-off (default=don't use cut-off)
        ff.SteepestDescentInitialize()  # ConjugateGradientsInitialize
        v = 1
        while v:
            v = ff.SteepestDescentTakeNSteps(1)  # ConjugateGradientsTakeNSteps
            if ff.DetectExplosion():
                raise ConformerError(f'Force field {force_field} exploded with method SteepestDescent for {label}')
        ff.GetCoordinates(obmol)

    elif num_confs is not None:
        obmol, ob_atom_ids = to_ob_mol(mol, return_mapping=True)
        pybmol = pyb.Molecule(obmol)
        pybmol.make3D()
        obmol = pybmol.OBMol
        ff.Setup(obmol)

        if method.lower() == 'weighted':
            ff.WeightedRotorSearch(num_confs, 2000)
        elif method.lower() == 'random':
            ff.RandomRotorSearch(num_confs, 2000)
        elif method.lower() == 'diverse':
            rmsd_cutoff = 0.5
            energy_cutoff = 50.
            confab_verbose = False
            ff.DiverseConfGen(rmsd_cutoff, num_confs, energy_cutoff, confab_verbose)
        elif method.lower() == 'systematic':
            ff.SystematicRotorSearch(num_confs)
        else:
            raise ConformerError(f'Could not identify method {method} for {label}')
    else:
        raise ConformerError(f'Either num_confs or xyz should be given for {label}')

    ff.GetConformers(obmol)
    obconversion = ob.OBConversion()
    obconversion.SetOutFormat('xyz')

    for i in range(obmol.NumConformers()):
        obmol.SetConformer(i)
        ff.Setup(obmol)
        xyz_str = '\n'.join(obconversion.WriteString(obmol).splitlines()[2:])
        xyz_dict = converter.str_to_xyz(xyz_str)
        xyz_dict['coords'] = tuple(xyz_dict['coords'][ob_atom_ids[mol.atoms[j]]]
                                   for j in range(len(xyz_dict['coords'])))
        xyzs.append(xyz_dict)
        energies.append(ff.Energy())
    return xyzs, energies


def embed_rdkit(label, mol, num_confs=None, xyz=None):
    """
    Generate unoptimized conformers in RDKit. If ``xyz`` is not given, random conformers will be generated.

    Args:
        label (str): The species' label.
        mol (RMG Molecule or RDKit RDMol): The molecule object with connectivity and bond order information.
        num_confs (int, optional): The number of random 3D conformations to generate.
        xyz (dict, optional): The 3D coordinates.

    Returns:
        RDMol | None: An RDKIt molecule with embedded conformers.
    """
    if num_confs is None and xyz is None:
        raise ConformerError(f'Either num_confs or xyz must be set when calling embed_rdkit() for {label}')
    if isinstance(mol, RDMol):
        rd_mol = mol
    elif isinstance(mol, Molecule):
        rd_mol = converter.to_rdkit_mol(mol=mol, remove_h=False)
    else:
        raise ConformerError(f'Argument mol can be either an RMG Molecule or an RDKit RDMol object. '
                             f'Got {type(mol)} for {label}')
    if num_confs is not None:
        try:
            AllChem.EmbedMultipleConfs(rd_mol, numConfs=num_confs, randomSeed=1, enforceChirality=True)
        except Exception as e:
            logger.warning(f'Could not embed conformers using RDKit for {label}, failed with: {e}')
            return None
    elif xyz is not None:
        rd_conf = Chem.Conformer(rd_mol.GetNumAtoms())
        for i in range(rd_mol.GetNumAtoms()):
            rd_conf.SetAtomPosition(i, xyz['coords'][i])
        rd_mol.AddConformer(rd_conf)
    return rd_mol


def read_rdkit_embedded_conformers(label, rd_mol, i=None, rd_index_map=None):
    """
    Read coordinates from RDKit conformers.

    Args:
        label (str): The species' label.
        rd_mol (RDKit RDMol): The RDKit molecule with embedded conformers to optimize.
        i (int, optional): The conformer index from rd_mol to read. If None, all will be read,
        rd_index_map (list, optional): An atom map dictionary to reorder the xyz. Requires mol to not be ``None``.

    Returns:
        list: Entries are xyz coordinate dicts.
    """
    xyzs = list()
    if i is None:
        # read all conformers:
        for i in range(rd_mol.GetNumConformers()):
            xyzs.append(read_rdkit_embedded_conformer_i(rd_mol, i, rd_index_map=rd_index_map))
    elif isinstance(i, int) and i < rd_mol.GetNumConformers():
        # read only conformer i:
        xyzs.append(read_rdkit_embedded_conformer_i(rd_mol, i, rd_index_map=rd_index_map))
    else:
        raise ConformerError(f'Cannot read conformer number "{i}" out of {rd_mol.GetNumConformers()} RDKit '
                             f'conformers for {label}')
    return xyzs


def read_rdkit_embedded_conformer_i(rd_mol, i, rd_index_map=None):
    """
    Read coordinates from RDKit conformers.

    Args:
        rd_mol (RDKit RDMol): The RDKit molecule with embedded conformers to optimize.
        i (int): The conformer index from rd_mol to read.
        rd_index_map (list, optional): An atom map dictionary to reorder the xyz.
                                       Keys are rdkit atom indices, values are RMG mol atom indices.

    Returns:
        dict: xyz coordinates.
    """
    conf = rd_mol.GetConformer(i)
    coords = list()
    for j in range(conf.GetNumAtoms()):
        pt = conf.GetAtomPosition(j)
        coords.append((pt.x, pt.y, pt.z))
    symbols = [rd_atom.GetSymbol() for rd_atom in rd_mol.GetAtoms()]
    if rd_index_map is not None:
        # reorder
        coords = [coords[rd_index_map[j]] for j in range(len(coords))]
        symbols = [symbols[rd_index_map[j]] for j in range(len(symbols))]
    xyz_dict = converter.xyz_from_data(coords=coords, symbols=symbols)
    return xyz_dict


def rdkit_force_field(label: str,
                      rd_mol: RDMol | None,
                      mol: Molecule | None = None,
                      num_confs: int | None = None,
                      force_field: str = 'MMFF94s',
                      try_uff: bool = True,
                      optimize: bool = True,
                      try_ob: bool = False,
                      ) -> tuple[list, list]:
    """
    Optimize RDKit conformers using a force field (MMFF94 or MMFF94s are recommended).
    For UFF see: https://www.rdkit.org/docs/source/rdkit.Chem.rdForceFieldHelpers.html#rdkit.Chem.rdForceFieldHelpers.UFFOptimizeMoleculeConfs

    Args:
        label (str): The species' label.
        rd_mol (RDKit RDMol): The RDKit molecule with embedded conformers to optimize.
        mol (Molecule, optional): The RMG molecule object with connectivity and bond order information.
        num_confs (int, optional): The number of random 3D conformations to generate.
        force_field (str, optional): The type of force field to use.
        try_uff (bool, optional): Whether to try UFF if MMFF94(s) fails. ``True`` by default.
        optimize (bool, optional): Whether to first optimize the conformer using FF. True to optimize.
        try_ob (bool, optional): Whether to try OpenBabel if RDKit fails. ``True`` to try, ``False`` by default.

    Returns:
        tuple[list, list]:
            - Entries are optimized xyz's in a dictionary format.
            - Entries are float numbers representing the energies.
    """
    xyzs, energies = list(), list()
    if rd_mol is None:
        return xyzs, energies
    mol_properties = AllChem.MMFFGetMoleculeProperties(rd_mol, mmffVariant=force_field)
    for i in range(rd_mol.GetNumConformers()):
        optimization_failed = False
        if optimize:
            v, j = 1, 0
            while v == 1 and j < 200:  # v == 1: continue, v == 0: enough steps, v == -1: unable to set up
                try:
                    v = AllChem.MMFFOptimizeMolecule(rd_mol,
                                                     mmffVariant=force_field,
                                                     confId=i,
                                                     maxIters=500,
                                                     ignoreInterfragInteractions=False,
                                                     )
                except Exception as e:
                    logger.warning(f'Could not optimize conformer {i} of {label} using RDKit, failed with: {e}')
                    optimization_failed = True
                    break
                else:
                    j += 1
        if optimize and optimization_failed:
            # The FF optimization did not run to completion, skip this conformer so it does not get reported
            # as optimized; the UFF/OpenBabel fallback below may still pick it up if all conformers fail.
            continue
        if mol_properties is not None:
            ff = AllChem.MMFFGetMoleculeForceField(rd_mol, mol_properties, confId=i)
            if not optimize or ff is not None:
                if optimize:
                    energies.append(ff.CalcEnergy())
                xyzs.append(read_rdkit_embedded_conformer_i(rd_mol, i))
    if not len(xyzs) and 'MMFF' in force_field and try_uff:
        output = None
        if optimize:
            try:
                output = AllChem.UFFOptimizeMoleculeConfs(rd_mol,
                                                          maxIters=200,
                                                          ignoreInterfragInteractions=True,
                                                          )
            except (RuntimeError, ValueError):
                if try_ob:
                    logger.warning(f'Using OpenBabel (instead of RDKit) as a fall back method to generate conformers '
                                   f'for {label}. This is often slower.')
                    xyzs, energies = openbabel_force_field_on_rdkit_conformers(label,
                                                                               rd_mol,
                                                                               force_field=force_field,
                                                                               optimize=optimize,
                                                                               )
                    return xyzs, energies
                logger.warning(f'Both the MMFF and the UFF optimizations failed for {label} and the OpenBabel '
                               f'fall back is disabled, not reporting any conformers.')
                return xyzs, energies
        for i in range(rd_mol.GetNumConformers()):
            if output is None:
                # Optimization was not requested, so there are no energies to report;
                # keep all conformer geometries. A failed optimization returns above instead,
                # so that unoptimized geometries are never reported as optimized ones.
                xyzs.append(read_rdkit_embedded_conformer_i(rd_mol, i))
            elif output[i][0] == 0:  # The optimization converged.
                energies.append(output[i][1])
                xyzs.append(read_rdkit_embedded_conformer_i(rd_mol, i))
    return xyzs, energies


def get_wells(label, angles, blank=WELL_GAP):
    """
    Determine the distinct wells from a list of angles.

    Args:
        label (str): The species' label.
        angles (list): The angles in the torsion.
        blank (int, optional): The blank space between wells.

    Returns:
        list: Entry are well dicts with keys: ``start_idx``, ``end_idx``, ``start_angle``, ``end_angle``, ``angles``.
    """
    if not angles:
        raise ConformerError(f'Cannot determine wells without angles for {label}')
    new_angles = angles
    if angles[0] < 0 + blank and angles[-1] > 360 - blank:
        # relocate the first chunk of data at the end, the well seems to include the  +180/-180 degrees point
        for i, angle in enumerate(angles):
            if i > 0 and abs(angle - angles[i - 1]) > blank:
                part2 = angles[:i]
                for j, _ in enumerate(part2):
                    part2[j] += 360
                new_angles = angles[i:] + part2
                break
    wells = list()
    new_well = True
    for i in range(len(new_angles) - 1):
        if new_well:
            wells.append({'start_idx': i,
                          'end_idx': None,
                          'start_angle': new_angles[i],
                          'end_angle': None,
                          'angles': list()})
            new_well = False
        wells[-1]['angles'].append(new_angles[i])
        if abs(new_angles[i + 1] - new_angles[i]) > blank:
            # This is the last point in this well
            wells[-1]['end_idx'] = i
            wells[-1]['end_angle'] = new_angles[i]
            new_well = True
    if len(wells):
        wells[-1]['end_idx'] = len(new_angles) - 1
        wells[-1]['end_angle'] = new_angles[-1]
        wells[-1]['angles'].append(new_angles[-1])
    return wells


def check_special_non_rotor_cases(mol, top1, top2):
    """
    Check whether one of the tops correspond to a special case which does not have a torsional mode.
    Checking for ``R-[C,N]#[N,[CH],[C]]`` groups, such as: in cyano groups (`R-C#N``),
    C#C groups (``R-C#CH`` or ``R-C#[C]``), and azide groups: (``R-N#N``).

    Args:
        mol (Molecule): The RMG molecule.
        top1 (list): Entries are atom indices (1-indexed) on one side of the torsion, inc. one of the pivotal atoms.
        top2 (list): Entries are atom indices (1-indexed) on the other side of the torsion, inc. the other pivotal atom.

    Returns:
        bool: ``True`` if this is indeed a special case which should **not** be treated as a torsional mode.
    """
    for top in [top1, top2]:
        if mol.atoms[top[0] - 1].atomtype is not None and mol.atoms[top[0] - 1].atomtype.label in ['Ct', 'N5tc'] \
                and mol.atoms[top[1] - 1].atomtype.label in ['Ct', 'N3t'] and \
                (len(top) == 2 or (len(top) == 3 and mol.atoms[top[2] - 1].is_hydrogen())):
            return True
    return False


def find_internal_rotors(mol):
    """
    Locates the sets of indices corresponding to every internal rotor (1-indexed).

    Args:
        mol (Molecule): The molecule for which rotors will be determined.

    Returns:
        list: Entries are rotor dictionaries with the four-atom scan coordinates, the pivots, and the smallest top.
    """
    rotors = list()
    for atom1 in mol.vertices:
        if atom1.is_non_hydrogen():
            for atom2, bond in atom1.edges.items():
                if atom2.is_non_hydrogen() and mol.vertices.index(atom1) < mol.vertices.index(atom2) \
                        and bond.is_rotatable() and not mol.is_bond_in_cycle(bond):
                    if len(atom1.edges) > 1 and len(atom2.edges) > 1:  # None of the pivotal atoms are terminal.
                        rotor = dict()
                        # pivots:
                        rotor['pivots'] = [mol.vertices.index(atom1) + 1, mol.vertices.index(atom2) + 1]
                        # top:
                        top1, top1_has_heavy_atoms = determine_top_group_indices(mol, atom2, atom1, index=1)
                        top2, top2_has_heavy_atoms = determine_top_group_indices(mol, atom1, atom2, index=1)
                        non_rotor = check_special_non_rotor_cases(mol, top1, top2)
                        if non_rotor:
                            continue
                        if top1_has_heavy_atoms and not top2_has_heavy_atoms:
                            rotor['top'] = top2
                        elif top2_has_heavy_atoms and not top1_has_heavy_atoms:
                            rotor['top'] = top1
                        else:
                            rotor['top'] = top1 if len(top1) <= len(top2) else top2
                        # scan:
                        rotor['scan'] = [determine_smallest_atom_index_in_scan(atom1=atom1, atom2=atom2, mol=mol)]
                        rotor['scan'].extend([mol.vertices.index(atom1) + 1, mol.vertices.index(atom2) + 1])
                        rotor['scan'].append(determine_smallest_atom_index_in_scan(atom1=atom2, atom2=atom1, mol=mol))
                        rotor['torsion'] = convert_list_index_0_to_1(rotor['scan'], direction=-1)

                        # other keys:
                        rotor['number_of_running_jobs'] = 0
                        rotor['success'] = None
                        rotor['invalidation_reason'] = ''
                        rotor['times_dihedral_set'] = 0
                        rotor['trsh_counter'] = 0
                        rotor['trsh_methods'] = list()
                        rotor['scan_path'] = ''
                        rotor['directed_scan_type'] = 'ess'  # default to 'ess', changed in initialize_directed_rotors()
                        rotor['directed_scan'] = dict()
                        rotor['dimensions'] = 1
                        rotor['original_dihedrals'] = list()
                        rotor['cont_indices'] = list()
                        rotor['symmetry'] = None
                        rotor['max_e'] = None
                        rotors.append(rotor)
    return rotors


def get_ts_bonds(mol: Molecule | None,
                 xyz: dict | None = None,
                 reaction: 'ARCReaction | None' = None,
                 ) -> tuple[set[tuple[int, int]], list[str], str, list[tuple[int, int, float, float]]]:
    """
    Get the bonds of a TS graph: the bonds of the TS 2D graph plus the bonds the reaction forms and breaks.
    A TS 2D graph perceived from coordinates lacks the partial (forming and breaking) bonds, so a reactive ring
    (e.g., the 6-membered ring of a 1,5 H-shift) looks like a chain. Two sources add the reactive bonds, in order:
    the reaction (its atom map, or its RMG family recipe), trusted only if the TS is in the atom order of the
    reactants (same element sequence, and every reactant bond the reaction does not break is present in the TS
    geometry, or in the TS 2D graph if there is no geometry), and the TS geometry (atom pairs no farther apart than
    ``TS_PARTIAL_BOND_RATIO`` times their single bond length, ``TS_PARTIAL_BOND_RATIO_H`` for a pair with an H atom).
    The bonds the reaction forms or breaks are added only if they are within ``TS_STRETCHED_BOND_RATIO`` in the TS
    geometry. A reaction whose bonds could not be determined
    is not tried again until a reactant or product geometry changes.
    A TS 2D-graph bond that the TS geometry puts farther apart than ``TS_CONTRADICTED_BOND_RATIO`` times its single
    bond length is dropped, unless the reaction forms or breaks it.

    Args:
        mol (Molecule | None): The TS 2D graph.
        xyz (dict | None, optional): The TS coordinates, in the atom order of ``mol``.
        reaction (ARCReaction | None, optional): The reaction of the TS.

    Returns:
        tuple[set[tuple[int, int]], list[str], str, list[tuple[int, int, float, float]]]:
            The TS bonds, each a sorted tuple of 0-indexed atom indices;
            the sources of reactive bonds that were used ('reaction', 'geometry'), empty if neither was;
            why a source was not used (an empty string if both were);
            and the dropped TS 2D-graph bonds, each as 0-indexed atoms, distance in Angstrom, and distance ratio.
    """
    reasons = list()
    if mol is None and xyz is None:
        return set(), list(), 'no TS 2D graph and no TS geometry', list()
    bonds = set()
    if mol is not None:
        index = {atom: i for i, atom in enumerate(mol.atoms)}
        bonds = {tuple(sorted((index[atom_1], index[atom_2]))) for atom_1 in mol.atoms for atom_2 in atom_1.edges}
        if is_ts_graph_out_of_order(mol=mol, xyz=xyz):
            reasons.append('the TS geometry is not in the atom order of the TS 2D graph')
            xyz = None
    graph_bonds, named_bonds = set(bonds), set()
    symbols = list(xyz['symbols']) if xyz is not None else [atom.element.symbol for atom in mol.atoms]

    def distance_ratio(i: int, j: int) -> float:
        """
        Get the distance between two TS atoms relative to their single bond length.

        Args:
            i (int): The 0-indexed first atom.
            j (int): The 0-indexed second atom.

        Returns:
            float: The distance divided by the single bond length of the two elements.
        """
        return vectors.calculate_distance(xyz['coords'], [i, j]) / get_single_bond_length(symbols[i], symbols[j])

    sources = list()
    if reaction is None:
        reasons.append('no reaction')
    else:
        reactants = reaction.get_reactants_and_products(return_copies=False)[0]
        if any(spc.mol is None for spc in reactants):
            reasons.append('a reactant has no 2D graph')
        elif [atom.element.symbol for spc in reactants for atom in spc.mol.atoms] != symbols:
            reasons.append('the TS is not in the atom order of the reactants')
        else:
            geometries = tuple(str(spc.get_xyz(generate=False)) for spc in reaction.r_species + reaction.p_species)
            failure = REACTION_BOND_FAILURES.get(reaction)
            formed_bonds, broken_bonds = None, None
            if failure is not None and failure[0] == geometries:
                reasons.append(failure[1])
            else:
                try:
                    formed_bonds, broken_bonds = reaction.get_formed_and_broken_bonds()
                except (ReactionError, AttributeError, IndexError, KeyError, TypeError, ValueError) as e:
                    reasons.append(f'the reaction bonds could not be determined ({type(e).__name__}: {e})')
                    REACTION_BOND_FAILURES[reaction] = (geometries, reasons[-1])
            if formed_bonds is not None:
                r_bonds = {tuple(sorted(bond)) for bond in reaction.get_bonds(r_bonds_only=True)[0]}
                broken_bonds = {tuple(sorted(bond)) for bond in broken_bonds}
                mol_bonds = set(bonds)
                stretched_bonds = sorted(bond for bond in r_bonds - broken_bonds
                                         if (distance_ratio(*bond) > TS_STRETCHED_BOND_RATIO if xyz is not None
                                             else bond not in mol_bonds))
                if stretched_bonds:
                    reasons.append(f'the TS is not in the atom order of the reactants (reactant bonds '
                                   f'{stretched_bonds} that the reaction does not break are absent from the TS)')
                else:
                    named_bonds = {tuple(sorted(bond)) for bond in formed_bonds} | broken_bonds
                    bonds |= r_bonds - broken_bonds
                    bonds |= {tuple(sorted(bond)) for bond in set(formed_bonds) | broken_bonds
                              if xyz is None or distance_ratio(*bond) <= TS_STRETCHED_BOND_RATIO}
                    sources.append('reaction')
    dropped = list()
    if xyz is None:
        reasons.append('no TS geometry')
    else:
        geometry_bonds = {(i, j) for i in range(len(symbols)) for j in range(i + 1, len(symbols))
                          if distance_ratio(i, j) <= (TS_PARTIAL_BOND_RATIO_H if 'H' in (symbols[i], symbols[j])
                                                      else TS_PARTIAL_BOND_RATIO)}
        dropped = [(i, j, vectors.calculate_distance(xyz['coords'], [i, j]), distance_ratio(i, j))
                   for i, j in sorted(graph_bonds - named_bonds)
                   if distance_ratio(i, j) > TS_CONTRADICTED_BOND_RATIO]
        bonds -= {(i, j) for i, j, _, _ in dropped}
        bonds |= geometry_bonds
        sources.append('geometry')
    return bonds, sources, '; '.join(reasons), dropped


def is_ring_twist(bonds: set[tuple[int, int]],
                  pivots: tuple[int, int] | list[int],
                  ) -> bool:
    """
    Determine whether a torsion is a ring twist that no rotor can cover, i.e., whether its pivot bond lies on a ring.
    Pass the bonds of a TS graph (see ``get_ts_bonds``) to account for a reactive ring.

    Args:
        bonds (set[tuple[int, int]]): The bonds of the graph, each a tuple of 0-indexed atom indices.
        pivots (tuple[int, int] | list[int]): The 0-indexed atom indices of the torsion pivots.

    Returns:
        bool: Whether the pivot bond lies on a ring of the graph.
    """
    return pivots[1] in get_top_from_bonds(bonds=bonds, pivots=pivots)


def get_top_from_bonds(bonds: set[tuple[int, int]],
                       pivots: tuple[int, int] | list[int],
                       ) -> set[int]:
    """
    Get the atoms connected to the first pivot of a torsion once the pivot bond is removed, i.e., the top of the
    first pivot. If the pivot bond lies on a ring, the result also holds the second pivot.

    Args:
        bonds (set[tuple[int, int]]): The bonds of the graph, each a tuple of 0-indexed atom indices.
        pivots (tuple[int, int] | list[int]): The 0-indexed atom indices of the torsion pivots.

    Returns:
        set[int]: The 0-indexed atoms of the top, including the first pivot.
    """
    neighbors = get_neighbors(bonds, max(set(pivots).union(*bonds)) + 1)
    return get_reachable(neighbors, pivots[0], cut=(pivots[0], pivots[1]))


def get_neighbors(bonds: set[tuple[int, int]], n: int) -> dict[int, set[int]]:
    """
    Get the neighbors of each atom of a graph.

    Args:
        bonds (set[tuple[int, int]]): The bonds.
        n (int): The number of atoms.

    Returns:
        dict[int, set[int]]: The neighbors of each atom.
    """
    neighbors = {i: set() for i in range(n)}
    for i, j in bonds:
        neighbors[i].add(j)
        neighbors[j].add(i)
    return neighbors


def get_reachable(neighbors: dict[int, set[int]], start: int, cut: tuple[int, int] | None = None) -> set[int]:
    """
    Get the atoms reachable from an atom, optionally without crossing one bond.

    Args:
        neighbors (dict[int, set[int]]): The neighbors of each atom.
        start (int): The atom to start from.
        cut (tuple[int, int], optional): A bond that is not crossed.

    Returns:
        set[int]: The reachable atoms, including ``start``.
    """
    cut = set(cut) if cut is not None else set()
    reached, stack = {start}, [start]
    while stack:
        atom = stack.pop()
        for neighbor in neighbors[atom] - reached:
            if {atom, neighbor} != cut:
                reached.add(neighbor)
                stack.append(neighbor)
    return reached


def is_ts_graph_out_of_order(mol: Molecule | None, xyz: dict | None) -> bool:
    """
    Determine whether a TS 2D graph and the TS geometry are in different atom orders (different element sequences).

    Args:
        mol (Molecule | None): The TS 2D graph.
        xyz (dict | None): The TS coordinates.

    Returns:
        bool: Whether both exist and their element sequences differ.
    """
    return mol is not None and xyz is not None \
        and [atom.element.symbol for atom in mol.atoms] != list(xyz['symbols'])


def determine_smallest_atom_index_in_scan(atom1: Atom,
                                          atom2: Atom,
                                          mol: Molecule,
                                          ) -> int:
    """
    Determine the smallest atom index in ``mol`` connected to ``atom1`` which is not ``atom2``.
    Returns a heavy atom if available, otherwise a hydrogen atom.
    Useful for deterministically determining the indices of four atom in a scan.
    This function assumes there ARE additional atoms connected to ``atom1``, and that ``atom2`` is not a hydrogen atom.

    Args:
        atom1 (Atom): The atom whose neighbors will be searched.
        atom2 (Atom): An atom connected to ``atom1`` to exclude (a pivotal atom).
        mol (Molecule): The molecule to process.

    Returns:
        int: The smallest atom index (1-indexed) connected to ``atom1`` which is not ``atom2``.
    """
    heavy_atoms, hydrogens = list(), list()
    for atom3 in atom1.edges.keys():
        if atom3.is_hydrogen():
            hydrogens.append(mol.vertices.index(atom3))
        elif atom3 is not atom2:
            heavy_atoms.append(mol.vertices.index(atom3))
    smallest_index = len(mol.vertices)
    if len(heavy_atoms):
        for atom_index in heavy_atoms:
            if atom_index < smallest_index:
                smallest_index = atom_index
    else:
        for atom_index in hydrogens:
            if atom_index < smallest_index:
                smallest_index = atom_index
    return smallest_index + 1


def to_group(mol, atom_indices):
    """
    This method converts a defined part of a Molecule into a Group.

    Args:
        mol (Molecule): The base molecule.
        atom_indices (list): 0-indexed atom indices corresponding to atoms in mol to be included in the group.

    Returns:
        Group: A group consisting of the desired atoms in mol.
    """
    # Create GroupAtom object for each atom in the molecule
    group_atoms = list()
    index_map = dict()  # keys are Molecule atom indices, values are Group atom indices
    for i, atom_index in enumerate(atom_indices):
        atom = mol.atoms[atom_index]
        group_atoms.append(gr.GroupAtom(atomtype=[atom.atomtype], radical_electrons=[atom.radical_electrons],
                                        charge=[atom.charge], lone_pairs=[atom.lone_pairs]))
        index_map[atom_index] = i
    group = gr.Group(atoms=group_atoms, multiplicity=[mol.multiplicity])
    for atom in mol.atoms:
        # Create a GroupBond for each bond between desired atoms in the molecule
        if mol.atoms.index(atom) in atom_indices:
            for bonded_atom, bond in atom.edges.items():
                if mol.atoms.index(bonded_atom) in atom_indices:
                    group.add_bond(gr.GroupBond(atom1=group_atoms[index_map[mol.atoms.index(atom)]],
                                                atom2=group_atoms[index_map[mol.atoms.index(bonded_atom)]],
                                                order=[bond.order]))
    group.update()
    return group


def update_mol(mol):
    """
    Update atom types, multiplicity, and atom charges in the molecule.

    Args:
        mol (Molecule): The molecule to update.

    Returns:
        Molecule: the updated molecule.
    """
    for atom in mol.atoms:
        atom.update_charge()
    mol.update_atomtypes(log_species=False, raise_exception=False)
    mol.update_multiplicity()
    mol.identify_ring_membership()
    return mol


def generate_monoatomic_conformer(symbol: str) -> dict:
    """
    Generate a conformer for a monoatomic species.

    Args:
        symbol (str): The atomic symbol.

    Returns:
        dict: The monoatomic conformer.
    """
    conf = {'xyz': {'symbols': (symbol,),
                    'isotopes': (converter.get_most_common_isotope_for_element(symbol),),
                    'coords': ((0.0, 0.0, 0.0),)},
            'index': 0,
            'FF energy': 0.0,
            'chirality': None,
            'source': 'monoatomic species',
            'torsion_dihedrals': None,
            }
    return conf


def generate_diatomic_conformer(symbol_1: str,
                                symbol_2: str,
                                multiplicity: int | None = None,
                                ) -> dict:
    """
    Generate a conformer for a diatomic species.
    Data from CCCBDB.

    Args:
        symbol_1 (str): The atomic symbol of atom 1.
        symbol_2 (str): The atomic symbol of atom 2.
        multiplicity (int, optional): The diatomic species multiplicity

    Returns:
        dict: The diatomic conformer.
    """
    r = None
    if multiplicity is not None:
        if symbol_1 == symbol_2:
            if symbol_1 == 'H' and multiplicity == 1:
                r = 0.3710
            if symbol_1 == 'O' and multiplicity == 3:
                r = 0.6029
            elif symbol_1 == 'O' and multiplicity == 1:
                r = 0.6088
            elif symbol_1 == 'S' and multiplicity == 3:
                r = 0.9492
            elif symbol_1 == 'S' and multiplicity == 1:
                r = 0.9655
            elif symbol_1 == 'N' and multiplicity == 1:
                r = 0.5491
            elif symbol_1 == 'N' and multiplicity == 3:
                r = 0.6059
        else:
            symbols = [symbol_1, symbol_2]
            if 'O' in symbols and 'H' in symbols and multiplicity == 2:
                r = 0.6131
            elif 'N' in symbols and 'H' in symbols and multiplicity == 3:
                r = 0.5197
            elif 'N' in symbols and 'H' in symbols and multiplicity == 1:
                r = 0.5165
            elif 'C' in symbols and 'O' in symbols and multiplicity == 1:
                r = 0.5647
            elif 'C' in symbols and 'S' in symbols and multiplicity == 1:
                r = 0.7752
            elif 'C' in symbols and 'H' in symbols and multiplicity == 2:
                r = 0.5585
            elif 'C' in symbols and 'H' in symbols and multiplicity == 4:
                r = 0.5456
            elif 'N' in symbols and 'O' in symbols and multiplicity == 2:
                r = 0.5740
            elif 'S' in symbols and 'O' in symbols and multiplicity == 3:
                r = 0.7414
            elif 'S' in symbols and 'O' in symbols and multiplicity == 1:
                r = 0.7498
            elif 'S' in symbols and 'H' in symbols and multiplicity == 1:
                r = 0.6690
    if r is None:
        r = get_single_bond_length(symbol_1, symbol_2) * 0.5
    conf = {'xyz': {'symbols': (symbol_1, symbol_2),
                    'isotopes': (converter.get_most_common_isotope_for_element(symbol_1),
                                 converter.get_most_common_isotope_for_element(symbol_2)),
                    'coords': ((0.0, 0.0, r), (0.0, 0.0, -1 * r))},
            'index': 0,
            'FF energy': 0.0,
            'chirality': None,
            'source': 'diatomic species',
            'torsion_dihedrals': None,
            }
    return conf


def translate_groups(label, mol, xyz, pivot):
    """
    Exchange between two groups in a molecule. The groups cannot share a ring with the pivotal atom.
    The function does not change the atom order, just the coordinates of atoms.
    If the pivotal atom has exactly one lone pair, consider it as well as a dummy atom in translations.

    Args:
        label (str): The species' label.
        mol (Molecule): The 2D graph representation of the molecule.
        xyz (dict): A string-format 3d coordinates of the molecule with the same atom order as in mol.
        pivot (int): The 0-index of the pivotal atom around which groups are to be translated.

    Returns:
        dict: The translated coordinates.
    """
    mol.identify_ring_membership()  # populates the Atom.props['inRing'] attribute
    atom1 = mol.atoms[pivot]
    lp = atom1.lone_pairs
    if lp > 1:
        logger.warning(f'Cannot translate groups for {label} if the pivotal atom has more than one '
                       f'lone electron pair')
        return xyz
    groups, translate, dont_translate = list(), list(), list()
    for atom2 in mol.atoms[pivot].edges.keys():
        top = determine_top_group_indices(mol, atom1, atom2, index=0)[0]
        groups.append({'atom': atom2, 'protons': sum([mol.atoms[i].number for i in top])})  # a dict per top
        if 'inRing' in atom1.props and atom1.props['inRing'] and 'inRing' in atom2.props and atom2.props['inRing']:
            # check whether atom1 and atom2 belong to the same ring
            sssr = mol.get_deterministic_sssr()
            for ring in sssr:
                if atom1 in ring and atom2 in ring:
                    dont_translate.append(atom2)
                    break
    groups.sort(key=lambda x: x['protons'], reverse=False)  # sort by the size (sum of atomic numbers)
    i = 0
    while len(translate) < 2 - lp and i < len(groups):
        if groups[i]['atom'] not in dont_translate:
            translate.append(groups[i])
        i += 1
    if len(translate) == 1 and lp:
        vector = vectors.get_lp_vector(label, mol=mol, xyz=xyz, pivot=pivot)
        new_xyz = translate_group(mol=mol, xyz=xyz, pivot=pivot,
                                  anchor=mol.atoms.index(translate[0]['atom']), vector=vector)
    elif len(translate) == 2 and not lp:
        vector = vectors.get_vector(pivot=pivot, anchor=mol.atoms.index(translate[1]['atom']), xyz=xyz)
        new_xyz = translate_group(mol=mol, xyz=xyz, pivot=pivot,
                                  anchor=mol.atoms.index(translate[0]['atom']), vector=vector)
        # keep original xyz:
        vector = vectors.get_vector(pivot=pivot, anchor=mol.atoms.index(translate[0]['atom']), xyz=xyz)
        new_xyz = translate_group(mol=mol, xyz=new_xyz, pivot=pivot,
                                  anchor=mol.atoms.index(translate[1]['atom']), vector=vector)
    else:
        if lp:
            raise ConformerError(f'The number of groups to translate is {len(translate)}, expected 1 '
                                 f'(with a lone pair) for {label}.')
        else:
            raise ConformerError(f'The number of groups to translate is {len(translate)}, expected 2 for {label}.')
    return new_xyz


def translate_group(mol, xyz, pivot, anchor, vector):
    """
    Translate a group (a set of atoms from the pivot towards the anchor and onwards) by changing its
    pivot -> anchor vector to the desired new vector. Keep the relative distances between the group's atoms constant,
    as well as the distance between the anchor and the vector atoms.

    Args:
        mol (Molecule): The 2D graph representation of the molecule.
        xyz (dict): The 3D coordinates of the molecule with the same atom order as in mol.
        pivot (int): The 0-index of the pivotal atom around which groups are to be translated.
        anchor (int): The 0-index of an anchor atom. The group is defined from the pivot atom to the anchor atom,
                      including all other atoms in the molecule connected to the anchor. The pivot and anchor
                      atoms should not have another path connecting them such as a ring.
        vector (list): The new vector by which the group will be translated.

    Returns:
        dict: The translated coordinates.
    """
    # v1 = unit_vector([-vector[0], -vector[1], -vector[2]])  # reverse the direction to get the correct angle
    v1 = vectors.unit_vector(vector)
    v2 = vectors.unit_vector(vectors.get_vector(pivot=pivot, anchor=anchor, xyz=xyz))
    normal = vectors.get_normal(v2, v1)
    theta = vectors.get_angle(v1, v2)
    # print(theta * 180 / math.pi)  # print theta in degrees when troubleshooting
    # All atoms within the group will be rotated around the same normal vector by theta:
    group = determine_top_group_indices(mol=mol, atom1=mol.atoms[pivot], atom2=mol.atoms[anchor], index=0)[0]
    coords = converter.xyz_to_coords_list(xyz)
    for i in group:
        coords[i] = vectors.rotate_vector(point_a=coords[pivot], point_b=coords[i], normal=normal, theta=theta)
    new_xyz = converter.xyz_from_data(coords=coords, symbols=xyz['symbols'], isotopes=xyz['isotopes'])
    return new_xyz


def filter_stereo_conformers(conformers: list[dict],
                             smiles: str,
                             mol: Molecule,
                             label: str = '',
                             ) -> list[dict]:
    """
    Keep the conformers with the stereochemistry specified in a SMILES (see is_stereo_consistent).
    A conformer with the opposite configuration at every specified stereocentre and the same specified double bond
    configurations (an enantiomer) is replaced by its mirror image, which has the same force field energy.
    If no conformer has the specified stereochemistry, all conformers are returned with a warning.

    Args:
        conformers (list[dict]): Conformer dictionaries, with an ``'xyz'`` entry in the atom order of ``mol``.
        smiles (str): The SMILES, possibly with stereo marks.
        mol (Molecule): The molecule.
        label (str, optional): The species label, used in log messages.

    Returns:
        list[dict]: The conformers with the specified stereochemistry.
    """
    kept = list()
    for conformer in conformers:
        consistent = is_stereo_consistent(smiles, mol, conformer['xyz'], label=label)
        if consistent is None:
            return conformers
        if not consistent:
            xyz = conformer['xyz']
            mirror_xyz = converter.check_xyz_dict({'symbols': xyz['symbols'], 'isotopes': xyz['isotopes'],
                                                   'coords': tuple((-x, y, z) for x, y, z in xyz['coords'])})
            if not is_stereo_consistent(smiles, mol, mirror_xyz, label=label):
                continue
            conformer = dict(conformer, xyz=mirror_xyz)
            conformer = determine_chirality([conformer], label, mol, force=True)[0]
        kept.append(conformer)
    if not kept:
        logger.warning(f'No conformer of species {label} has the stereochemistry of its SMILES {smiles}; '
                       f'keeping all conformers.')
        return conformers
    return kept


def embed_and_optimize_conformers(rd_mol: Chem.Mol,
                                  num_conformers: int,
                                  seed: int,
                                  ) -> tuple[list[int], list[tuple[int, float]]]:
    """
    Embed conformers of an RDKit molecule with ETKDGv3, keeping the configuration of its atoms with a chiral tag,
    and optimize them with MMFF94. The conformers are added to ``rd_mol``.

    Args:
        rd_mol (Chem.Mol): The RDKit molecule, with explicit hydrogens.
        num_conformers (int): The number of conformers to embed.
        seed (int): The random seed of the embedding.

    Returns:
        tuple[list[int], list[tuple[int, float]]]: The conformer IDs, and per conformer, whether its optimization
                                                   did not converge (0 if it converged) and its MMFF94 energy
                                                   (``(-1, -1.0)`` if MMFF94 could not be set up).
    """
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    conf_ids = list(AllChem.EmbedMultipleConfs(rd_mol, numConfs=num_conformers, params=params))
    results = AllChem.MMFFOptimizeMoleculeConfs(rd_mol, numThreads=1, maxIters=2000)
    return conf_ids, results


def is_stereo_consistent(smiles: str | None,
                         mol: Molecule,
                         xyz: dict,
                         label: str = '',
                         ) -> bool | None:
    """
    Check whether coordinates have the stereochemistry given in a SMILES. Only the stereocentres and double bonds
    specified in the SMILES are compared. If the SMILES specifies some of several equivalent stereocentres or double
    bonds, the coordinates agree if any equivalent choice of them has the specified configuration.

    Args:
        smiles (str | None): The SMILES of the species, possibly with stereo marks.
        mol (Molecule): The species molecule, with the same atom order as ``xyz``.
        xyz (dict): The Cartesian coordinates of the species.
        label (str, optional): The species label, used in log messages.

    Returns:
        bool | None: Whether the stereochemistry agrees, ``None`` if the SMILES specifies none or cannot be mapped.
    """
    reference = Chem.MolFromSmiles(smiles) if converter.get_stereo_smiles(smiles) is not None else None
    if reference is None:
        return None
    has_stereo_atoms = any(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for atom in reference.GetAtoms())
    has_stereo_bonds = any(bond.GetStereo() != Chem.BondStereo.STEREONONE for bond in reference.GetBonds())
    if not has_stereo_atoms and not has_stereo_bonds:
        return None
    reference = Chem.AddHs(reference)
    match = get_topological_match(reference, mol)
    if match is None:
        logger.warning(f'Could not map the SMILES {smiles} of species {label} onto its atoms; '
                       f'its stereochemistry was not checked.')
        return None
    reference_stereo = get_specified_stereo_smiles(reference)
    return any(get_specified_stereo_smiles(reference,
                                           coords=[xyz['coords'][match[i]] for i in permutation]) == reference_stereo
               for permutation in get_equivalent_stereo_permutations(smiles))


def get_stereo_consistent_xyz(smiles: str | None,
                              mol: Molecule,
                              xyz: dict,
                              label: str = '',
                              num_conformers: int = 10,
                              seed: int = 0xf00d,
                              warn: bool = True,
                              ) -> dict:
    """
    Get coordinates of a species consistent with the stereochemistry (e.g., cis/trans ring substituents) given in
    its SMILES.

    If the SMILES has stereo marks and the stereochemistry perceived from ``xyz`` differs from them (only the
    stereocentres and double bonds specified in the SMILES are compared), the species is re-embedded from the
    SMILES with RDKit (ETKDGv3, then MMFF94 optimization), and the lowest-energy conformer with the SMILES
    stereochemistry is returned in the atom order of the species.

    Args:
        smiles (str | None): The SMILES of the species, possibly with stereo marks.
        mol (Molecule): The species molecule, with the same atom order as ``xyz``.
        xyz (dict): The Cartesian coordinates of the species.
        label (str, optional): The species label, used in log messages.
        num_conformers (int, optional): The number of conformers to embed.
        seed (int, optional): The random seed of the embedding.
        warn (bool, optional): Whether to log a warning if ``xyz`` is replaced. A warning is always logged if
                               ``xyz`` has a different stereochemistry and a conformer with the SMILES
                               stereochemistry could not be embedded.

    Returns:
        dict: The stereo-consistent coordinates, ``xyz`` itself if it is consistent, or if the SMILES has no stereo
              marks or could not be used.
    """
    if is_stereo_consistent(smiles, mol, xyz, label=label) is not False:
        return xyz
    reference = Chem.AddHs(Chem.MolFromSmiles(smiles))
    match = get_topological_match(reference, mol)
    reference_stereo = get_specified_stereo_smiles(reference)
    try:
        embedded = Chem.Mol(reference)
        conf_ids, results = embed_and_optimize_conformers(embedded, num_conformers=num_conformers, seed=seed)
    except Exception as e:
        conf_ids, results = list(), list()
        logger.debug(f'Could not embed species {label} from its SMILES: {e}')
    candidates = list()
    for conf_id, (_, energy) in zip(conf_ids, results):
        positions = embedded.GetConformer(conf_id).GetPositions()
        if get_specified_stereo_smiles(reference, coords=positions) == reference_stereo:
            candidates.append((energy, conf_id))
    if not candidates:
        logger.warning(f'The coordinates of species {label} do not have the stereochemistry of its SMILES '
                       f'{smiles}, and a conformer with it could not be embedded; using the original coordinates.')
        return xyz
    positions = embedded.GetConformer(min(candidates)[1]).GetPositions()
    coords = [None] * len(match)
    for reference_index, species_index in enumerate(match):
        coords[species_index] = tuple(float(v) for v in positions[reference_index])
    if warn:
        logger.warning(f'The coordinates of species {label} do not have the stereochemistry of its SMILES {smiles}; '
                       f'using a conformer embedded from the SMILES instead.')
    return {'symbols': xyz['symbols'], 'isotopes': xyz['isotopes'], 'coords': tuple(coords)}


@functools.lru_cache(maxsize=128)
def get_equivalent_stereo_permutations(smiles: str) -> tuple[tuple[int, ...], ...]:
    """
    Get the atom permutations of a molecule that place its specified stereocentres and stereo double bonds
    differently on equivalent atoms, by elements and connectivity (see get_topology).

    One permutation is given per placement, since the other atoms do not affect the specified stereochemistry.
    At most MAX_TOPOLOGICAL_MATCHES permutations of the heavy atoms are examined, with a warning if there may be more.

    Args:
        smiles (str): The SMILES with stereo marks.

    Returns:
        tuple[tuple[int, ...], ...]: The permutations, the first being the identity. The atom indices are those of the
                                     RDKit molecule of the SMILES with explicit hydrogens.
    """
    reference = Chem.AddHs(Chem.MolFromSmiles(smiles))
    topology = get_topology(reference)
    ranks = list(Chem.CanonicalRankAtoms(topology, breakTies=False))
    hydrogens = {atom.GetIdx(): sorted((neighbor.GetIdx() for neighbor in atom.GetNeighbors()
                                        if neighbor.GetAtomicNum() == 1 and neighbor.GetDegree() == 1),
                                       key=lambda index: (ranks[index], index))
                 for atom in topology.GetAtoms()}
    terminal_hydrogens = {index for indices in hydrogens.values() for index in indices}
    heavy_atoms = [i for i in range(topology.GetNumAtoms()) if i not in terminal_hydrogens]
    skeleton = Chem.RWMol(topology)
    for i in heavy_atoms:
        skeleton.GetAtomWithIdx(i).SetIsotope(ranks[i] + 1)
    for i in sorted(terminal_hydrogens, reverse=True):
        skeleton.RemoveAtom(i)

    stereo_atoms = [atom.GetIdx() for atom in reference.GetAtoms()
                    if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED]
    stereo_bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in reference.GetBonds()
                    if bond.GetStereo() != Chem.BondStereo.STEREONONE]
    identity = tuple(range(reference.GetNumAtoms()))
    permutations = {(tuple(stereo_atoms), tuple(frozenset(bond) for bond in stereo_bonds)): identity}
    skeleton_matches = skeleton.GetSubstructMatches(skeleton, uniquify=False, maxMatches=MAX_TOPOLOGICAL_MATCHES)
    if len(skeleton_matches) == MAX_TOPOLOGICAL_MATCHES:
        logger.warning(f'Not all equivalent placements of the stereochemistry of {smiles} may have been examined.')
    for skeleton_match in skeleton_matches:
        permutation = list(identity)
        for i, j in zip(heavy_atoms, [heavy_atoms[index] for index in skeleton_match]):
            permutation[i] = j
            for h_i, h_j in zip(hydrogens[i], hydrogens[j]):
                permutation[h_i] = h_j
        key = (tuple(permutation[i] for i in stereo_atoms),
               tuple(frozenset(permutation[i] for i in bond) for bond in stereo_bonds))
        permutations.setdefault(key, tuple(permutation))
    return tuple(permutations.values())


def get_topology(rd_mol: Chem.Mol) -> Chem.Mol:
    """
    Get a copy of an RDKit molecule with neutral, non-aromatic atoms and single bonds only, without stereochemistry.

    Args:
        rd_mol (Chem.Mol): The RDKit molecule, with explicit hydrogens.

    Returns:
        Chem.Mol: The copy, with the same atom order.
    """
    rw_mol = Chem.RWMol(rd_mol)
    for atom in rw_mol.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsAromatic(False)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in rw_mol.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
        bond.SetBondDir(Chem.BondDir.NONE)
    rw_mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(rw_mol)
    return rw_mol.GetMol()


def get_topological_match(rd_mol: Chem.Mol,
                          mol: Molecule,
                          ) -> tuple[int, ...] | None:
    """
    Map the atoms of an RDKit molecule onto the atoms of a Molecule with the same constitution,
    comparing elements and connectivity only (not bond orders, charges, or aromaticity).

    Args:
        rd_mol (Chem.Mol): The RDKit molecule, with explicit hydrogens.
        mol (Molecule): The Molecule.

    Returns:
        tuple[int, ...] | None: The index in ``mol`` of each atom of ``rd_mol``, ``None`` if they do not match.
    """
    try:
        species_rd_mol = converter.to_rdkit_mol(mol=mol, remove_h=False, sanitize=False)
        if species_rd_mol.GetNumAtoms() != rd_mol.GetNumAtoms():
            return None
        match = get_topology(species_rd_mol).GetSubstructMatch(get_topology(rd_mol))
    except Exception:
        return None
    return match if len(match) == rd_mol.GetNumAtoms() else None


def get_specified_stereo_smiles(reference: Chem.Mol,
                                coords: list | np.ndarray | None = None,
                                ) -> str:
    """
    Get the canonical isomeric SMILES of a molecule, keeping only the stereocentres and stereo double bonds
    specified in it (e.g., those given in its SMILES).

    Args:
        reference (Chem.Mol): The RDKit molecule, whose specified stereo elements are kept.
        coords (list | np.ndarray, optional): Coordinates in the atom order of ``reference``. If given, the
                                              configuration of the specified stereo elements is perceived from them
                                              instead of taken from ``reference``.

    Returns:
        str: The canonical isomeric SMILES, without explicit hydrogens.
    """
    rd_mol = Chem.Mol(reference)
    if coords is not None:
        conformer = Chem.Conformer(rd_mol.GetNumAtoms())
        conformer.Set3D(True)
        for i, coord in enumerate(coords):
            conformer.SetAtomPosition(i, [float(v) for v in coord])
        rd_mol.RemoveAllConformers()
        rd_mol.AddConformer(conformer, assignId=True)
        Chem.AssignStereochemistryFrom3D(rd_mol, replaceExistingTags=True)
    for atom, reference_atom in zip(rd_mol.GetAtoms(), reference.GetAtoms()):
        if reference_atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    Chem.AssignStereochemistry(rd_mol, cleanIt=True, force=True)
    for bond, reference_bond in zip(rd_mol.GetBonds(), reference.GetBonds()):
        if reference_bond.GetStereo() == Chem.BondStereo.STEREONONE:
            bond.SetStereo(Chem.BondStereo.STEREONONE)
        elif bond.GetStereo() == Chem.BondStereo.STEREOE:
            bond.SetStereo(Chem.BondStereo.STEREOTRANS)
        elif bond.GetStereo() == Chem.BondStereo.STEREOZ:
            bond.SetStereo(Chem.BondStereo.STEREOCIS)
        bond.SetBondDir(Chem.BondDir.NONE)
    Chem.SetDoubleBondNeighborDirections(rd_mol)
    return get_rdkit_stereo_smiles(rd_mol)


def get_rdkit_stereo_smiles(rd_mol: Chem.Mol) -> str:
    """
    Get the canonical isomeric SMILES (without explicit hydrogens) of an RDKit molecule,
    encoding its assigned stereochemistry.

    Args:
        rd_mol (Chem.Mol): The RDKit molecule.

    Returns:
        str: The canonical isomeric SMILES.
    """
    return Chem.MolToSmiles(Chem.RemoveHs(rd_mol, sanitize=False))


def get_number_of_chiral_centers(label, mol, conformer=None, xyz=None, just_get_the_number=True):
    """
    Determine the number of chiral centers by type. Either ``conformer`` or ``xyz`` must be given.

    Args:
        label (str): The species label.
        mol (Molecule): The RMG Molecule object.
        conformer (dict, optional): A conformer dictionary.
        xyz (dict, optional): The xyz coordinates.
        just_get_the_number (bool, optional): Return the number of chiral centers regardless of their type.

    Raises:
        InputError: If neither ``conformer`` nor ``xyz`` were given.

    Returns:
        dict, int | None:
            Keys are types of chiral sites ('C' for carbon, 'N' for nitrogen, 'D' for double bond),
            values are the number of chiral centers of each type. If ``just_get_the_number`` is ``True``,
            just returns the number of chiral centers (integer).
    """
    if conformer is None and xyz is None:
        raise InputError('Must get either conformer or xyz.')
    if conformer is None:
        conformer = {'xyz': xyz}
    conformer = determine_chirality(conformers=[conformer], label=label, mol=mol)[0]
    result = {'C': 0, 'N': 0, 'D': 0}
    for symbol in conformer['chirality'].values():
        if symbol in ['R', 'S']:
            result['C'] += 1
        elif symbol in ['NR', 'NS']:
            result['N'] += 1
        elif symbol in ['E', 'Z']:
            result['D'] += 1
        else:
            raise ConformerError(f"Chiral symbols must be either `R`, `S`, `NR`, `NS`, `E`, `Z`, got: {symbol}.")
    if just_get_the_number:
        return sum([val for val in result.values()])
    return result


def get_lowest_diastereomers(label, mol, conformers, diastereomers=None):
    """
    Get the 2^(n-1) diastereomers with the lowest energy (where n is the number of chiral centers in the molecule).
    We exclude enantiomers (mirror images where ALL chiral centers simultaneously invert).
    If a specific diastereomer is given (in an xyz dict form), then only the lowest conformer with the same chirality
    will be returned.

    Args:
        label (str): The species' label.
        mol (Molecule): The 2D graph representation of the molecule.
        conformers (list): Entries are conformer dictionaries.
        diastereomers (list, optional): Entries are xyz's in a dictionary format or conformer structures
                                        representing specific diastereomers to keep.

    Raises:
        ConformerError: If diastereomers is not None and is of wrong type,
                        or if conformers with the requested chirality combination could not be generated.

    Returns:
        list: Entries are lowest energy diastereomeric conformer dictionaries to consider.
    """
    # assign chirality properties to all conformers
    conformers = determine_chirality(conformers, label, mol)
    # initialize the enantiomeric dictionary (includes enantiomers and diastereomers)
    # keys are chiral combinations, values are lowest conformers
    enantiomers_dict = dict()
    for conformer in conformers:
        if conformer['FF energy'] is not None:
            chirality_tuple = chirality_dict_to_tuple(conformer['chirality'])
            if chirality_tuple not in list(enantiomers_dict.keys()):
                # this is a new enantiomer, consider it
                enantiomers_dict[chirality_tuple] = conformer
            elif conformer['FF energy'] < enantiomers_dict[chirality_tuple]['FF energy']:
                # found a lower energy conformer with the same chirality, replace
                enantiomers_dict[chirality_tuple] = conformer
    if diastereomers is None:
        # no specific diastereomers were requested
        pruned_enantiomers_dict = prune_enantiomers_dict(label, enantiomers_dict)
    else:
        if isinstance(diastereomers, list):
            # make sure entries are conformers, convert if needed
            modified_diastereomers = list()
            for diastereomer in diastereomers:
                if isinstance(diastereomer, str) or isinstance(diastereomer, dict) and 'coords' in diastereomer:
                    # we'll also accept string format xyz
                    modified_diastereomers.append({'xyz': converter.check_xyz_dict(diastereomer)})
                elif isinstance(diastereomer, dict) and 'xyz' in diastereomer:
                    modified_diastereomers.append(diastereomer)
                else:
                    raise ConformerError(f'diastereomers entries must be either xyz or conformer dictionaries, '
                                         f'got {type(diastereomer)} for {label}')
            diastereomer_confs = [{'xyz': converter.check_xyz_dict(diastereomer)} for diastereomer in diastereomers]
            diastereomer_confs = determine_chirality(diastereomer_confs, label, mol)
        else:
            raise ConformerError(f'diastereomers must be a list of xyz coordinates, got: {type(diastereomers)}')
        chirality_tuples = [chirality_dict_to_tuple(conformer['chirality']) for conformer in diastereomer_confs]
        new_enantiomers_dict = dict()
        for chirality_tuple, conformer in enantiomers_dict.items():
            if chirality_tuple in chirality_tuples:
                new_enantiomers_dict[chirality_tuple] = conformer
        if not new_enantiomers_dict:
            raise ConformerError(f'Could not generate conformers with chirality combination:\n{chirality_tuples}')
        pruned_enantiomers_dict = prune_enantiomers_dict(label, new_enantiomers_dict)
        if len(list(pruned_enantiomers_dict.keys())) and list(pruned_enantiomers_dict.keys())[0] != tuple():
            logger.info(f'Considering the following enantiomeric combinations for {label}:\n'
                        f'{list(pruned_enantiomers_dict.keys())}')
    return list(pruned_enantiomers_dict.values())


def prune_enantiomers_dict(label, enantiomers_dict):
    """
    A helper function for screening out enantiomers from the enantiomers_dict, leaving only diastereomers
    (so removing all exact mirror images). Note that double bond chiralities 'E' and 'Z' are not mirror images of each
    other, and are not pruned out.

    Args:
        label (str): The species' label.
        enantiomers_dict (dict): Keys are chirality tuples, values are conformer structures.

    Returns:
        dict: The pruned enantiomers_dict.
    """
    pruned_enantiomers_dict = dict()
    for chirality_tuples, conformer in enantiomers_dict.items():
        inversed_chirality_tuples = tuple([(chirality_tuple[0], inverse_chirality_symbol(chirality_tuple[1]))
                                           for chirality_tuple in chirality_tuples])
        if chirality_tuples not in pruned_enantiomers_dict and inversed_chirality_tuples not in pruned_enantiomers_dict:
            # this combination (or its exact mirror image) was not considered yet
            if inversed_chirality_tuples in list(enantiomers_dict.keys()):
                # the mirror image exists, check which has a lower energy
                inversed_conformer = enantiomers_dict[inversed_chirality_tuples]
                if inversed_conformer['FF energy'] is None and conformer['FF energy'] is None:
                    logger.warning(f'Could not get energies of enantiomers {chirality_tuples} '
                                   f'nor its mirror image {inversed_chirality_tuples} for species {label}')
                    continue
                elif inversed_conformer['FF energy'] is None:
                    pruned_enantiomers_dict[chirality_tuples] = conformer
                elif conformer['FF energy'] is None:
                    pruned_enantiomers_dict[inversed_chirality_tuples] = inversed_conformer
                elif conformer['FF energy'] <= inversed_conformer['FF energy']:
                    pruned_enantiomers_dict[chirality_tuples] = conformer
                else:
                    pruned_enantiomers_dict[inversed_chirality_tuples] = inversed_conformer
            else:
                # the mirror image does not exist
                pruned_enantiomers_dict[chirality_tuples] = conformer
    return pruned_enantiomers_dict


def inverse_chirality_symbol(symbol):
    """
    Inverses a chirality symbol, e.g., the 'R' character to 'S', or 'NS' to 'NR'.
    Note that chiral double bonds ('E' and 'Z') must not be inversed (they are not mirror images of each other).

    Args:
        symbol (str): The chirality symbol.

    Raises:
        InputError: If ``symbol`` could not be recognized.

    Returns:
        str: The inverse chirality symbol.
    """
    inversion_dict = {'R': 'S', 'S': 'R', 'NR': 'NS', 'NS': 'NR', 'E': 'E', 'Z': 'Z'}
    if symbol not in list(inversion_dict.keys()):
        raise InputError(f"Recognized chirality symbols are 'R', 'S', 'NR', 'NS', 'E', and 'Z', got {symbol}.")
    return inversion_dict[symbol]


def chirality_dict_to_tuple(chirality_dict):
    """
    A helper function for using the chirality dictionary of a conformer as a key in the enantiomers_dict
    by converting it to a tuple deterministically.

    Args:
        chirality_dict (dict): The chirality dictionary of a conformer.

    Raises:
        ConformerError: If the chirality values are wrong.

    Returns:
        tuple: A deterministic tuple representation of the chirality dictionary.
    """
    # extract carbon sites (values are either 'R' or 'S'), nitrogen sites (values are either 'NR' or 'NS')
    # and chiral double bonds (values are either 'E' or 'Z')
    c_sites, n_sites, bonds, result = list(), list(), list(), list()
    for site, chirality in chirality_dict.items():
        if chirality in ['R', 'S']:
            c_sites.append((site, chirality))
        elif chirality in ['NR', 'NS']:
            n_sites.append((site, chirality))
        elif chirality in ['E', 'Z']:
            bond_site = site if site[0] < site[1] else (site[1], site[0])
            bonds.append((bond_site, chirality))
        else:
            raise ConformerError(f'Chiralities could either be R, S, NR, NS, E, or Z. Got: {chirality}.')
    # sort the lists
    c_sites.sort(key=lambda entry: entry[0])
    n_sites.sort(key=lambda entry: entry[0])
    bonds.sort(key=lambda entry: entry[0])
    # combine by order
    for entry in c_sites + n_sites + bonds:
        result.append(entry)
    return tuple(result)


def determine_chirality(conformers, label, mol, force=False):
    """
    Determines the Cahn–Ingold–Prelog (CIP) chirality (R or S) of atoms in the conformer,
    as well as the CIP chirality of double bonds (E or Z).

    Args:
        conformers (list): Entries are conformer dictionaries.
        label (str): The species' label.
        mol (RMG Molecule or RDKit RDMol): The molecule object with connectivity and bond order information.
        force (bool, optional): Whether to override data, ``True`` to override, default is ``False``.

    Returns:
        list: Conformer dictionaries with updated with 'chirality'. ``conformer['chirality']`` is a dictionary.
              Keys are either a 1-length tuple of atom indices (for chiral atom centers) or a 2-length tuple of atom
              indices (for chiral double bonds), values are either 'R' or 'S' for chiral atom centers
              (or 'NR' or 'NS' for chiral nitrogen centers), or 'E' or 'Z' for chiral double bonds.
              All atom indices are 0-indexed.
    """
    chiral_nitrogen_centers = identify_chiral_nitrogen_centers(mol)
    new_mol, elements_to_insert = replace_n_with_c_in_mol(mol, chiral_nitrogen_centers)
    for conformer in conformers:
        if 'chirality' not in conformer:
            # keys are either 1-length atom indices (for chiral atom centers)
            # or 2-length atom indices (for chiral double bonds)
            # values are either 'R', 'S', 'NR', 'NS', 'E', or 'Z'
            conformer['chirality'] = dict()
        elif conformer['chirality'] != dict() and not force:
            # don't override data
            continue
        new_xyz = replace_n_with_c_in_xyz(label, mol, conformer['xyz'], chiral_nitrogen_centers, elements_to_insert)
        rd_mol = get_stereo_rd_mol(label, new_mol, new_xyz)
        if rd_mol is None:
            continue
        for i, rd_atom in enumerate(rd_mol.GetAtoms()):
            rd_atom_props_dict = rd_atom.GetPropsAsDict()
            if '_CIPCode' in list(rd_atom_props_dict.keys()):
                if mol.atoms[i].is_nitrogen():
                    # this is a nitrogen site in the original molecule, mark accordingly
                    conformer['chirality'][(i,)] = 'N' + rd_atom_props_dict['_CIPCode']
                else:
                    conformer['chirality'][(i,)] = rd_atom_props_dict['_CIPCode']
        for rd_bond in rd_mol.GetBonds():
            stereo = str(rd_bond.GetStereo())
            if stereo in ['STEREOE', 'STEREOZ']:
                # possible values are 'STEREOANY', 'STEREOCIS', 'STEREOE', 'STEREONONE', 'STEREOTRANS', and 'STEREOZ'
                rd_atoms = [rd_bond.GetBeginAtomIdx(), rd_bond.GetEndAtomIdx()]  # indices of atoms bonded by this bond
                conformer['chirality'][tuple(rd_atom for rd_atom in rd_atoms)] = stereo[-1]
    return conformers


def get_stereo_rd_mol(label: str,
                      mol: Molecule,
                      xyz: dict,
                      use_isotopes: bool = False,
                      ) -> Chem.rdchem.Mol | None:
    """
    Embed a molecule in RDKit at the given coordinates and assign its stereochemistry (CIP codes, E/Z) from them.

    Args:
        label (str): The species label.
        mol (Molecule): The molecule, with chiral nitrogen centers already replaced by carbon atoms.
        xyz (dict): The coordinates, in the atom order of ``mol``.
        use_isotopes (bool, optional): Whether to label the atoms with the isotopes of ``xyz`` (e.g., D vs. H).

    Returns:
        Chem.rdchem.Mol | None: The RDKit molecule with stereochemistry assigned, ``None`` if it could not be embedded.
    """
    rd_mol = embed_rdkit(label, mol, xyz=xyz)
    if rd_mol is None or not rd_mol.GetNumConformers():
        return None
    if use_isotopes and xyz.get('isotopes') and len(xyz['isotopes']) == rd_mol.GetNumAtoms():
        for rd_atom, isotope in zip(rd_mol.GetAtoms(), xyz['isotopes']):
            rd_atom.SetIsotope(int(isotope))
    rd_mol.UpdatePropertyCache(strict=False)
    Chem.rdmolops.AssignStereochemistryFrom3D(rd_mol, 0)
    return rd_mol


def mirror_xyz(xyz: dict) -> dict:
    """
    Get the mirror image of a geometry, reflected through the yz plane.

    Args:
        xyz (dict): The coordinates.

    Returns:
        dict: The mirrored coordinates.
    """
    return converter.xyz_from_data(coords=[(-x, y, z) for x, y, z in xyz['coords']],
                                   symbols=xyz['symbols'], isotopes=xyz.get('isotopes'))


def get_graph_stereocenters(label: str,
                            mol: Molecule | None,
                            xyz: dict | None,
                            ) -> tuple[bool | None, list[int], str]:
    """
    Determine whether the 2D graph of a well is chiral, and which atoms are its stereocenters.
    The configuration of each stereocenter is read from ``xyz``, and the graph is chiral if its stereo-perceived
    graph differs from that of its mirror image. Only graph stereocenters carry a configuration: conformational
    chirality of a single geometry (e.g., a gauche conformer of 1-propanol) does not count. Meso species
    and species whose only stereo elements are E/Z double bonds are not chiral.

    Args:
        label (str): The species label.
        mol (Molecule | None): The 2D graph.
        xyz (dict | None): The coordinates, in the atom order of ``mol``.

    Returns:
        tuple[bool | None, list[int], str]:
            Whether the graph is chiral (``None`` if it could not be determined);
            the 0-indexed stereocenters with a CIP label, if chiral;
            and the reason it could not be determined (an empty string otherwise).
    """
    if mol is None:
        return None, list(), 'no 2D graph'
    if xyz is None:
        return None, list(), 'no geometry'
    if is_ts_graph_out_of_order(mol=mol, xyz=xyz):
        return None, list(), 'the atom order of the 2D graph and the geometry differ'
    symbols = [atom.element.symbol for atom in mol.atoms]
    chiral_nitrogen_centers = identify_chiral_nitrogen_centers(mol)
    new_mol, elements_to_insert = replace_n_with_c_in_mol(mol, chiral_nitrogen_centers)
    stereo_smiles, centers = list(), list()
    for coords in [xyz, mirror_xyz(xyz)]:
        new_xyz = replace_n_with_c_in_xyz(label, mol, coords, chiral_nitrogen_centers, elements_to_insert)
        rd_mol = get_stereo_rd_mol(label, new_mol, new_xyz, use_isotopes=True)
        if rd_mol is None:
            return None, list(), 'RDKit could not embed the species to perceive its stereochemistry'
        stereo_smiles.append(Chem.MolToSmiles(rd_mol))
        if not centers:
            centers = [i for i, rd_atom in enumerate(rd_mol.GetAtoms())
                       if i < len(symbols) and rd_atom.HasProp('_CIPCode')]
    if stereo_smiles[0] == stereo_smiles[1]:
        return False, list(), ''
    return True, centers, ''


def identify_chiral_nitrogen_centers(mol):
    """
    Identify the atom indices corresponding to a chiral nitrogen centers in a molecule (umbrella modes).

    Args:
        mol (Molecule): The molecule to be analyzed.

    Raises:
        TypeError: If ``mol`` is of wrong type.

    Returns:
        list: Atom numbers (0-indexed) representing chiral nitrogen centers in the molecule (umbrella modes).
    """
    if not isinstance(mol, Molecule):
        raise TypeError(f'mol must be a Molecule instance, got: {type(mol)}')
    chiral_nitrogen_centers = list()
    for atom1 in mol.atoms:
        if atom1.is_nitrogen() and atom1.lone_pairs == 1 and atom1.radical_electrons == 0 \
                and (len(list(atom1.edges.keys())) == 3
                     or (atom1.radical_electrons == 1 and len(list(atom1.edges.keys())) == 2)):
            groups, tops, top_element_counts = list(), list(), list()
            for atom2 in atom1.edges.keys():
                top = determine_top_group_indices(mol, atom1, atom2, index=0)[0]
                tops.append(top)
                top_element_counts.append(get_top_element_count(mol, top))
                groups.append(to_group(mol, top))
            if (top_element_counts[0] != top_element_counts[1] and top_element_counts[1] != top_element_counts[2]) \
                    or all([not groups[0].is_isomorphic(group, save_order=True) for group in groups[1:]] +
                           [not groups[-1].is_isomorphic(group, save_order=True) for group in groups[:-1]]):
                # if we can say that TWO groups, each separately considered, isn't isomorphic to the others,
                # then this nitrogen has all different groups.
                chiral_nitrogen_centers.append(mol.atoms.index(atom1))
    return chiral_nitrogen_centers


def replace_n_with_c_in_mol(mol, chiral_nitrogen_centers):
    """
    Replace nitrogen atoms (pre-identified as chiral centers) with carbon atoms, replacing the lone electron pair
    (assuming just one exists) with a hydrogen or a halogen atom, preserving any radical electrons on the nitrogen atom.

    Args:
        mol (Molecule): The molecule to be analyzed.
        chiral_nitrogen_centers (list): The 0-index of chiral (umbrella mode) nitrogen atoms in the molecule.

    Raises:
        ConformerError: If any of the atoms indicated by ``chiral_nitrogen_centers`` could not be a chiral nitrogen atom.

    Returns:
        tuple[Molecule, list]:
            - A copy of the molecule with replaced N atoms.
            - Elements inserted in addition to the C atom, ordered as in ``chiral_nitrogen_centers``.
    """
    new_mol = mol.copy(deep=True)
    inserted_elements = list()
    for n_index in chiral_nitrogen_centers:
        if not mol.atoms[n_index].is_nitrogen():
            raise ConformerError(f'Cannot replace a nitrogen atom index {n_index} if it is not a nitrogen element.')
        if mol.atoms[n_index].lone_pairs != 1:
            raise ConformerError(f'Cannot replace a nitrogen atom index {n_index} with number of lone pairs '
                                 f'different than one (got: {mol.atoms[n_index].lone_pairs}).')
        if mol.atoms[n_index].radical_electrons > 1:
            raise ConformerError(f'Cannot replace a nitrogen atom index {n_index} if it has more than one radical '
                                 f'electrons (got: {mol.atoms[n_index].radical_electrons}).')
        if any([not bond.is_single() for bond in mol.atoms[n_index].edges.values()]):
            raise ConformerError(f'Cannot replace a nitrogen atom index {n_index} if not all of its bonds are single '
                                 f'(got: {[bond.order for bond in mol.atoms[n_index].edges.values()]}).')
        new_c_atom = Atom(element=C_ELEMENT, radical_electrons=mol.atoms[n_index].radical_electrons,
                          charge=mol.atoms[n_index].charge, lone_pairs=0, id=mol.atoms[n_index].id)
        new_c_atom.edges = dict()
        for atom2 in mol.atoms[n_index].edges.keys():
            # delete bonds from all other atoms connected to the atom represented by n_index
            del new_mol.atoms[mol.atoms.index(atom2)].edges[new_mol.atoms[n_index]]
        new_mol.vertices[n_index] = new_c_atom
        h, f, cl = False, False, False  # mark hydrogen, fluorine, and chlorine neighbors of the original atom
        for atom2 in mol.atoms[n_index].edges.keys():
            new_mol.add_bond(Bond(atom1=new_c_atom, atom2=new_mol.atoms[mol.atoms.index(atom2)], order=1))
            if atom2.is_hydrogen():
                h = True
            elif atom2.is_fluorine():
                f = True
            elif atom2.is_chlorine():
                cl = True
        if not h:
            additional_element = H_ELEMENT
            inserted_elements.append('H')
        elif not f:
            additional_element = F_ELEMENT
            inserted_elements.append('F')
        elif not cl:
            additional_element = Cl_ELEMENT
            inserted_elements.append('Cl')
        else:
            # this can only happen if the molecule is NHFCl (ammonia substituted with one F and one Cl), use iodine
            additional_element = I_ELEMENT
            inserted_elements.append('I')
        new_atom = Atom(element=additional_element, radical_electrons=0, charge=0,
                        lone_pairs=0 if additional_element.number == 1 else 3)
        new_atom.edges = dict()
        # new_mol.add_atom(new_atom)

        new_mol.vertices.append(new_atom)
        new_bond = Bond(atom1=new_c_atom, atom2=new_atom, order=1)
        new_mol.add_bond(new_bond)
    return new_mol, inserted_elements


def replace_n_with_c_in_xyz(label, mol, xyz, chiral_nitrogen_centers, elements_to_insert):
    """
    Replace nitrogen atoms (pre-identified as chiral centers) with carbon atoms, replacing the lone electron pair
    (assuming just one exists) with a hydrogen or a halogen atom.

    Args:
        label (str): The species label.
        mol (Molecule): The respective molecule object.
        xyz (dict): The 3D coordinates to process.
        chiral_nitrogen_centers (list): The 0-index of chiral (umbrella mode) nitrogen atoms in the molecule.
        elements_to_insert (list): The element (H/F/Cl/I) to insert in addition to C per nitrogen center.

    Returns:
        dict: The coordinates with replaced N atoms.
    """
    symbols = list(copy.copy(xyz['symbols']))
    isotopes = list(copy.copy(xyz['isotopes'])) if 'isotopes' in xyz else None
    coords = converter.xyz_to_coords_list(xyz)
    for n_index, element_to_insert in zip(chiral_nitrogen_centers, elements_to_insert):
        symbols[n_index] = 'C'
        if isotopes is not None:
            isotopes[n_index] = 12
        if element_to_insert == 'H':
            symbol, isotope, distance = 'H', 1, 1.1
        elif element_to_insert == 'F':
            symbol, isotope, distance = 'F', 19, 2.0
        elif element_to_insert == 'Cl':
            symbol, isotope, distance = 'Cl', 35, 1.77
        elif element_to_insert == 'I':
            symbol, isotope, distance = 'I', 127, 2.14
        else:
            raise ConformerError(f'Element to insert must be either H, F, Cl, or I. Got: {element_to_insert}')
        symbols.append(symbol)
        if isotopes is not None:
            isotopes.append(isotope)
        lp_vector = vectors.set_vector_length(vectors.get_lp_vector(label, mol, xyz, n_index), distance)
        lp_vector[0] += coords[n_index][0]
        lp_vector[1] += coords[n_index][1]
        lp_vector[2] += coords[n_index][2]
        coords.append(lp_vector)
    new_xyz = converter.xyz_from_data(coords=coords, symbols=symbols, isotopes=isotopes)
    return new_xyz


def get_top_element_count(mol, top):
    """
    Returns the element count for the molecule considering only the atom indices in ``top``.

    Args:
        mol (Molecule): The molecule to consider.
        top (list): The atom indices to consider.

    Returns:
        dict: The element count, keys are tuples of (element symbol, isotope number), values are counts.
    """
    if not isinstance(top, list):
        top = list(top)
    element_count = {}
    for i, atom in enumerate(mol.atoms):
        if i in top:
            key = (atom.element.symbol, atom.element.isotope)
            if key in element_count:
                element_count[key] += 1
            else:
                element_count[key] = 1
    return element_count


def initialize_log(verbose=logging.INFO):
    """
    Set up a simple logger for stdout printing (not saving into as log file).

    Args:
        verbose (int, optional): Specify the amount of log text seen.
    """
    logger.setLevel(verbose)
    logger.propagate = False

    # Use custom level names for cleaner log output
    logging.addLevelName(logging.CRITICAL, 'Critical: ')
    logging.addLevelName(logging.ERROR, 'Error: ')
    logging.addLevelName(logging.WARNING, 'Warning: ')
    logging.addLevelName(logging.INFO, '')
    logging.addLevelName(logging.DEBUG, '')
    logging.addLevelName(0, '')

    # Create formatter and add to handlers
    formatter = logging.Formatter('%(levelname)s%(message)s')

    # Remove old handlers before adding ours
    while logger.handlers:
        logger.removeHandler(logger.handlers[0])

    # Create console handler; send everything to stdout rather than stderr
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(verbose)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
