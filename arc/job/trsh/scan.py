"""
Troubleshooting and quality checks of rotor scans
"""

import numpy as np
import pandas as pd

from arc.common import check_torsion_change, get_logger, is_same_pivot, is_same_sequence_sublist
from arc.exceptions import InputError, TrshError
from arc.imports import settings
from arc.parser.parser import (determine_ess,
                               parse_1d_scan_coords,
                               parse_1d_scan_end_energies,
                               parse_scan_args,
                               parse_scan_conformers,
                               )
from arc.species import ARCSpecies
from arc.species.conformers import determine_smallest_atom_index_in_scan
from arc.species.converter import ics_to_scan_constraints
from arc.species.species import determine_rotor_symmetry
from arc.species.vectors import calculate_dihedral_angle, calculate_distance

logger = get_logger()

inconsistency_ab = settings['inconsistency_ab']
inconsistency_az = settings['inconsistency_az']
maximum_barrier = settings['maximum_barrier']
preserve_params_in_scan = settings['preserve_params_in_scan']
rotor_scan_resolution = settings['rotor_scan_resolution']


def trsh_scan_job(label: str,
                  scan_res: int | float,
                  scan: list,
                  scan_list: list,
                  methods: dict,
                  log_file: str | None = None,
                  ) -> tuple[str, int]:
    """
    Troubleshooting rotor scans.
    Using the following methods:

    1. freeze specific internal coordinates identified by scan_quality_check()
    2. freeze all torsions other than the rotor to be scanned
    3. increasing the scan resolution

    Args:
        label (str): The species label.
        scan_res (int, float): The scan resolution in degrees.
        scan (list): The four atom indices representing the torsion to be troubleshooted.
        scan_list (list): Entries are the four-atom scan lists (1-indexed) of all torsions
                          (without duplicate pivots) in this species.
        methods (dict): The troubleshooting method/s to try. Example::

                            {'inc_res': None,
                             'freeze': 'all' or [[1, 2, 3, 4], ...]}

        log_file (str, optional): The related output file path.

    Raises:
        TrshError:

            1. ``scan`` is not included in the ``scan_list``
            2. Freeze method includes an invalid internal coordinates.
            3. Freeze method does not provide any solution.

        InputError: Invalid `methods` input.

    Returns: tuple[str, int]
        - The scan troubleshooting keywords of the frozen internal coordinates, see ``ics_to_scan_constraints``.
          Empty if the freeze method is not used, or if it cannot be written for the ESS of the scan, which is logged
          and leaves the other methods to troubleshoot the scan. A Q-Chem scan cannot hold internal coordinates
          other than the scanned ones fixed, so the freeze method is never written for Q-Chem.
        - The new scan resolution in degrees.
    """
    if scan not in scan_list:
        raise TrshError(f'Could not find the scan to troubleshoot in the scan list of species {label}')
    if methods is None:
        raise InputError('Expected to get a dict of methods, got None.')

    # Method 1 and method 2
    if 'freeze' in methods:
        # 1. Freeze specific internal coordinates identified by scan_quality_check()
        if methods['freeze'] != 'all':
            try:
                scan_args = parse_scan_args(log_file)
            except Exception as e:
                # Cannot read scan arguments, fall back to freeze all torsions
                logger.debug(f'Could not use freeze method for troubleshooting scan '
                             f'job for {label} with the current ESS.\nGot:{e}')
                methods['freeze'] = 'all'
            else:
                # methods = {'freeze': [[1,2,3,4], ...]}
                if not methods['freeze']:
                    raise InputError(
                        f'Could not use freeze method for troubleshooting scan job '
                        f'for {label} as no information is given.')
                problematic_ic = methods['freeze']
                # Read internal coordinates already frozen from the previous job
                already_frozen = scan_args['freeze']
                to_freeze = []

                # 1.1 Extract to-be-frozen bonds and angles, no need to prune:
                for ic in problematic_ic:
                    if len(ic) == 2 or len(ic) == 3:
                        to_freeze.append(ic)
                    elif len(ic) != 4:
                        raise TrshError(
                            f'Could not use freeze method for troubleshooting scan job for '
                            f'{label} as invalid internal coordinate {ic} is given.')
                # Remove bonds and angles in the problematic_ic
                problematic_ic = [ic for ic in problematic_ic if len(ic) == 4]

                # 1.2 First treat torsions that share the same pivots as the scanned rotor.
                #     They cannot be frozen, so they need special treatments.
                to_freeze_tmp = trsh_special_rotor(special_rotor=scan,
                                                   problematic_ic=problematic_ic,
                                                   special_type='scan')
                to_freeze += to_freeze_tmp

                # 1.3 Treat torsions which are frozen in the previous run. For some torsions, although
                #     one of the dihedrals are frozen, other dihedrals could be still problematic.
                for frozen_ic in already_frozen:
                    if len(frozen_ic) == 4:
                        to_freeze_tmp = trsh_special_rotor(special_rotor=frozen_ic,
                                                           problematic_ic=problematic_ic,
                                                           special_type='frozen')
                        to_freeze += to_freeze_tmp

                # 1.4 For other dihedrals, if encountering torsions with the same pivots
                #     just freeze the one first seen.
                pruning = []
                for torsion in problematic_ic:
                    if torsion in pruning \
                            or torsion in to_freeze \
                            or torsion[::-1] in to_freeze:
                        continue
                    to_freeze.append(torsion)
                    pruning += [ic for ic in problematic_ic if is_same_pivot(torsion, ic)]

        # 2. Freeze all torsions other than the rotor to be scanned
        if methods['freeze'] == 'all':
            scan_list.pop(scan_list.index(scan))
            to_freeze = scan_list
            already_frozen = []

        # Check the solution quality, should not include already frozen ics
        if not len(to_freeze):
            # Start with problematic ICs, but cannot come up with a good solution.
            raise TrshError(f'Freeze method does not yield a solution for rotor '
                            f'scan on {scan} of {label}.')

        # Convert to_freeze into an input block str
        to_freeze += already_frozen
        software = None
        try:
            software = determine_ess(log_file_path=log_file)
            scan_trsh = ics_to_scan_constraints(ics=to_freeze, software=software)
        except (NotImplementedError, InputError) as e:
            reason = 'a Q-Chem scan cannot hold internal coordinates other than the scanned ones fixed' \
                if software == 'qchem' else f'they cannot be written for its ESS. Got:\n{e}'
            logger.warning(f'Not freezing internal coordinates to troubleshoot the rotor scan on {scan} of {label}, '
                           f'since {reason}.')
            scan_trsh = ''

    else:
        # If 'freeze' is not included in the method
        scan_trsh = ''

    # 3. Increasing the scan resolution
    if 'inc_res' in methods:
        scan_res = min(4, int(scan_res / 2))
        # make sure mod(360, scan res) is 0:
        if scan_res not in [4, 2, 1]:
            scan_res = min([4, 2, 1], key=lambda x: abs(x - scan_res))

    return scan_trsh, scan_res


def trsh_special_rotor(special_rotor: list,
                       problematic_ic: list,
                       special_type: str = 'scan',
                       ) -> list:
    """
    Troubleshoot special rotor cases given all problematic torsional internal
    coordinates. Special rotors include rotor to be scanned and rotor already frozen.
    For example: If scan = [1, 2, 3, 4], `scan_quality_check()` might find [1, 2, 3, 5]
    problematic. However, we cannot simply freeze [1, 2, 3, 5] which definitely makes
    the scan failed. `trsh_special_rotor()` helps figure out the internal coordinates
    we need to actually freeze to troubleshoot the scan.

    Args:
        special_rotor (list): A list of four atoms indicating the special torsion
        problematic_ic (list): A list of torsions identified as problematic by
                               check_scan_quality. This list will be pruned.
        special_type: Indicate the type of the special rotor. Either ``scan`` for
                      the rotor to be scanned or `frozen` for the rotor were frozen
                      in the previous job

    Returns: list
        A list of internal coordinates to be frozen
    """
    pruning = []
    same_pivots_torsions = []
    to_freeze = []
    # Find the torsion sharing three common atoms with the special_rotor
    for torsion in problematic_ic:
        if torsion[1:] == special_rotor[1:] or torsion[:-1] == special_rotor[:-1]:
            if torsion[1:] == special_rotor[1:]:
                # special_rotor = [1, 2, 3, 4],  torsion = [5, 2, 3, 4], freeze [5, 1, 2, 3] (top alignment)
                # to avoid flip
                to_freeze.append([torsion[0]] + special_rotor[:-1])
                # remove all [5, 2, 1, *] or [*, 1, 2, 5] or [1, 2, 5, *] or [*, 5, 2, 1]
                sublist = [torsion[0], special_rotor[1], special_rotor[0]]
            else:
                # special_rotor = [1, 2, 3, 4],  ic = [1, 2, 3, 5], freeze[2, 3, 4, 5] to avoid flip
                to_freeze.append(special_rotor[1:] + [torsion[-1]])
                # remove all [*, 4, 3, 5] or [4, 3, 5, *] or [*, 5, 3, 4] or [5, 3, 4, *]
                sublist = [torsion[-1], special_rotor[-2], special_rotor[-1]]
            pruning += [ic for ic in problematic_ic
                        if (is_same_pivot(ic, special_rotor)
                            or is_same_sequence_sublist(sublist, ic)
                            or is_same_sequence_sublist(sublist[::-1], ic))]
            break
        elif is_same_pivot(torsion, special_rotor):
            same_pivots_torsions.append(torsion)
    else:
        # The following block will be executed only when bond break
        # is not triggered and same_pivots_torsions is not empty.
        for torsion in same_pivots_torsions:
            pruning.append(torsion)
            if special_type == 'scan':
                # A rare case which might be due to a double flip of adjacent sp2 atoms.
                # Freeze alignments of both tops.
                to_freeze.append([torsion[0]] + special_rotor[:-1])
                to_freeze.append(special_rotor[1:] + [torsion[-1]])
            elif special_type == 'frozen':
                # If no better solution, just freeze all the torsions of the same pivots.
                to_freeze.append(torsion)
    # Remove pruned internal coordinates from the problematic_ic list.
    for torsion in pruning:
        if torsion in problematic_ic:
            problematic_ic.pop(problematic_ic.index(torsion))
    return to_freeze


def scan_quality_check(label: str,
                       pivots: list,
                       energies: list,
                       scan_res: float = rotor_scan_resolution,
                       used_methods: list | None = None,
                       log_file: str | None = None,
                       species: ARCSpecies | None = None,
                       preserve_params: list | None = None,
                       trajectory: list | None = None,
                       original_xyz: dict | None = None,
                       ) -> tuple[bool, str, str, dict]:
    """
    Checks the scan's quality:

    1. Based on intermediate conformers if available:

       - whether the initial and final points are consistent
       - whether it is relatively "smooth"

    2. Based on the PES curve (if intermediate conformers are unavailable):

       - whether the initial and final points are consistent
       - whether it is relatively "smooth"

    3. Common:

       - whether the optimized geometry indeed represents the minimum energy conformer (for a non-TS species)
       - whether the barrier height is reasonable

    4. Based on requested parameters to preserve:

       - whether specified atom distances to preserve criteria aren't violated

    Args:
        label (str): The species label.
        pivots (list): The rotor pivots.
        energies (list): The scan energies in kJ/mol.
        scan_res (float, optional): The scan resolution in degrees.
        used_methods (list, optional): Troubleshooting methods already tried out.
        log_file (str, optional): The path to the output file.
        species (ARCSpecies, optional): The ARCSpecies this scan is related to.
        preserve_params (list, optional): Entries are length 2 lists of atom indices (1-indexed) between which the
                                          distance as well as a torsion dihedral angle with these atoms as its pivots
                                          must be preserved throughout the scan to a tolerance.
        trajectory (list, optional): Entries are Cartesian coordinates along the scan trajectory.
        original_xyz (dict, optional): The optimized coordinated for the species.

    Returns: tuple[bool, str, str, dict]
        - Whether to invalidate this rotor, ``True`` to invalidate.
        - Reason for invalidating this rotor.
        - Error or warning message.
        - Troubleshooting methods to apply, including conformational changes.

    Todo:
        - adjust to ND
    """
    message, invalidation_reason = '', ''
    invalidate = False
    actions = dict()
    used_methods = used_methods or list()
    energies = np.array(energies, np.float64)

    if (energies.size == 0 or
            energies.ndim == 0 or
            (energies.size == 1 and np.isnan(energies.item())) or
            np.all(np.isnan(energies))):
        invalidate = True
        invalidation_reason = "No valid scan energies parsed."
        message = f"Could not parse scan energies for {label} between pivots {pivots}."
        logger.error(message)
        actions = {}
        return invalidate, invalidation_reason, message, actions

    scan_conformers = None

    if log_file:
        try:
            scan_conformers = parse_scan_conformers(log_file)
        except NotImplementedError:
            message = (f'Rotor scan quality check using conformer internal coordinates '
                       f'has not been implemented for current ESS. Using PES curve based '
                       f'check for rotor scan of {label} between pivots {pivots}.')
            logger.warning(message)

    if scan_conformers is not None and (species is None or not species.is_ts):
        bonds = scan_conformers[scan_conformers['type'] == 'R']
        angles = scan_conformers[scan_conformers['type'] == 'A']
        non_scan_rotor = scan_conformers[(scan_conformers['type'] == 'D') & (scan_conformers['scan'] == False)]
        scan_rotor = scan_conformers[scan_conformers['scan'] == True]

        expected_step_num = int(360 / scan_res)
        actual_step_num = scan_conformers.shape[1] - 5  # 5 for meta columns
        step_num = min(expected_step_num, actual_step_num)
        changed_ic_dict = {}

        for index_1 in range(step_num + 1):
            if index_1 != 0:
                index_2 = index_1 - 1
                delta = scan_res
            elif step_num == expected_step_num:
                index_2 = step_num
                delta = 0
            else:
                continue

            col1 = f'conformer_{index_1}'
            col2 = f'conformer_{index_2}'

            # Only check if both columns exist (robust to incomplete scans)
            if col1 not in bonds.columns or col2 not in bonds.columns:
                continue

            bond_change = (2 * (bonds[col1] - bonds[col2]) /
                           (bonds[col1] + bonds[col2])).abs() > preserve_params_in_scan['bond']
            angle_change = (angles[col1] - angles[col2]).abs() > preserve_params_in_scan['angle']
            non_scan_rotor_change = check_torsion_change(torsions=non_scan_rotor,
                                                         index_1=col1,
                                                         index_2=col2,
                                                         threshold=preserve_params_in_scan['dihedral'])
            scan_rotor_change = check_torsion_change(torsions=scan_rotor,
                                                     index_1=col1,
                                                     index_2=col2,
                                                     threshold=preserve_params_in_scan['dihedral'],
                                                     delta=delta)
            change_sum = pd.concat([bond_change,
                                    angle_change,
                                    non_scan_rotor_change,
                                    scan_rotor_change])
            changed_ics = change_sum[change_sum == True].index.to_list()
            if changed_ics:
                invalidate = True
                changed_ic_dict.update({index_1: changed_ics})

        for conf_index, ics in changed_ic_dict.items():
            broken_bonds = [ic for ic in ics if 'R' in ic]
            if broken_bonds and conf_index != 0:
                bonds_sub = scan_conformers.loc[broken_bonds, :]
                col1 = f'conformer_{conf_index}'
                col2 = f'conformer_{conf_index - 1}'
                if col1 not in bonds_sub.columns or col2 not in bonds_sub.columns:
                    continue
                bond_change = (2 * (bonds_sub[col1] - bonds_sub[col2]) /
                               (bonds_sub[col1] + bonds_sub[col2])).abs()
                broken_bond_label = bond_change.sort_values().index[-1]
                broken_bonds_atoms = scan_conformers.at[broken_bond_label, 'atoms']
                invalidate = True
                invalidation_reason = f'Bond ({broken_bonds_atoms}) broke during the scan.'
                message = (f'Rotor scan of {label} between pivots {pivots} has broken bonds: '
                           f'{broken_bonds_atoms}. ARC will attempt to troubleshoot this rotor scan.')
                logger.error(message)
                actions = {'freeze': [broken_bonds_atoms]}
                return invalidate, invalidation_reason, message, actions

        energy_diff = energies[0] - np.min(energies)
        if energy_diff >= 0.5 or energy_diff > 0.5 * (max(energies) - min(energies)) \
                and (species is None or not species.is_ts):
            invalidate = True
            invalidation_reason = (f'Another conformer for {label} exists which is '
                                   f'{energy_diff:.2f} kJ/mol lower.')
            message = (f'Species {label} is not oriented correctly around pivots {pivots}, '
                       f'searching for a better conformation...')
            logger.info(message)
            min_index = int(np.argmin(energies))
            conf_xyzs = parse_1d_scan_coords(log_file)
            if conf_xyzs and len(conf_xyzs) > min_index:
                actions = {'change conformer': conf_xyzs[min_index]}
                return invalidate, invalidation_reason, message, actions

        if 0 in changed_ic_dict.keys() and len(changed_ic_dict) == 1:
            invalidate = True
            invalidation_reason = 'Inconsistent initial and final conformers'
            message = (f'Rotor scan of {label} between pivots {pivots} has inconsistent initial '
                       f'and final conformers.\nInternal coordinates {changed_ic_dict[0]} are different. '
                       f'ARC will attempt to troubleshoot this rotor scan.')
            logger.error(message)
            actions = {'freeze': [scan_conformers.at[ic_label, 'atoms']
                                  for ic_label in changed_ic_dict[0]]}
            return invalidate, invalidation_reason, message, actions
        elif len(changed_ic_dict) > 0:
            invalidate = True
            invalidation_reason = 'Significant difference observed between consecutive conformers'
            message = (f'Rotor scan of {label} between pivots {pivots} is inconsistent between '
                       f'two consecutive conformers.\nInconsistent consecutive conformers and problematic '
                       f'internal coordinates:')
            changed_ic_label = []
            for index, ics in changed_ic_dict.items():
                if index > 0:
                    message += f'\nconformer #{index:>3d} / #{index+1:>3d}        '
                    message += ', '.join(ics)
                changed_ic_label += ics
            message += '\nARC will attempt to troubleshoot this rotor scan.'
            changed_ic_label = list(set(changed_ic_label))
            logger.error(message)
            actions = {'freeze': [scan_conformers.at[ic_label, 'atoms']
                                  for ic_label in changed_ic_label]}
            return invalidate, invalidation_reason, message, actions

    else:
        end_energies = parse_1d_scan_end_energies(log_file) if log_file else None
        initial_energy, final_energy = end_energies if end_energies is not None else (energies[0], energies[-1])
        if abs(final_energy - initial_energy) > inconsistency_az:
            invalidate = True
            invalidation_reason = (f'initial and final points are inconsistent by more than {inconsistency_az:.2f} kJ/mol')
            message = (f'Rotor scan of {label} between pivots {pivots} is inconsistent by more '
                       f'than {inconsistency_az:.2f} kJ/mol between initial and final positions. '
                       f'Initial energy = {initial_energy:.2f}, final energy = {final_energy:.2f}. ARC will '
                       f'attempt to troubleshoot this rotor scan.')
            logger.error(message)
            actions = {'inc_res': None, 'freeze': 'all'}
            return invalidate, invalidation_reason, message, actions

        for j in range(len(energies) - 1):
            if abs(energies[j] - energies[j + 1]) > inconsistency_ab * np.max(energies):
                invalidate = True
                invalidation_reason = (f'Two consecutive points are inconsistent by more than '
                                       f'{inconsistency_ab * max(energies):.2f} kJ/mol')
                message = (f'Rotor scan of {label} between pivots {pivots} is inconsistent by '
                           f'more than {inconsistency_ab * max(energies):.2f} kJ/mol between '
                           f'two consecutive points. ARC will attempt to troubleshoot this rotor scan.')
                logger.error(message)
                if any(['scan_res' in used_method for used_method in used_methods]):
                    if not any([used_method['scan_trsh'] != '' for used_method in used_methods]):
                        actions = {'inc_res': None, 'freeze': 'all'}
                    else:
                        pass
                else:
                    actions = {'inc_res': None}
                return invalidate, invalidation_reason, message, actions

        energy_diff = energies[0] - np.min(energies)
        if energy_diff >= 2 or energy_diff > 0.5 * (max(energies) - min(energies)) \
                and (species is None or not species.is_ts):
            invalidate = True
            invalidation_reason = f'Another conformer for {label} exists which is {energy_diff:.2f} kJ/mol lower.'
            message = (f'Species {label} is not oriented correctly around pivots {pivots}. '
                       f'Another conformer exists which is {energy_diff:.2f} kJ/mol lower. '
                       f'searching for a better conformation...')
            logger.info(message)
            min_index = int(np.argmin(energies))
            conf_xyzs = parse_1d_scan_coords(log_file)
            if conf_xyzs and len(conf_xyzs) > min_index:
                actions = {'change conformer': conf_xyzs[min_index]}
                return invalidate, invalidation_reason, message, actions

    if (np.max(energies) - np.min(energies)) > maximum_barrier:
        num_wells = determine_rotor_symmetry(label=label,
                                             pivots=pivots,
                                             rotor_path='',
                                             energies=energies,
                                             return_num_wells=True,
                                             log=False,
                                             )[-1]
        if num_wells == 1:
            invalidate = True
            invalidation_reason = (f'The rotor scan has a barrier of {np.max(energies) - np.min(energies):.2f} '
                                   f'kJ/mol, which is higher than the maximal barrier for rotation '
                                   f'({maximum_barrier:.2f} kJ/mol)')
            message = (f'Rotor scan of {label} between pivots {pivots} has a barrier '
                       f'larger than {maximum_barrier:.2f} kJ/mol. Invalidating rotor.')
            logger.warning(message)
            return invalidate, invalidation_reason, message, actions
        else:
            logger.warning(f'The maximal barrier for rotor {pivots} of {label} is '
                           f'{(np.max(energies) - np.min(energies)):.2f} kJ/mol, which is higher than the set threshold '
                           f'of {maximum_barrier} kJ/mol. Since this mode when treated as torsion has {num_wells}, '
                           f'this mode is not invalidated: treating it as a vibrational mode will be less accurate than '
                           f'the hindered rotor treatment, since the entropy contribution from the population of '
                           f'this species at the higher wells will not be taken into account. NOT invalidating this '
                           f'torsional mode.')

    if preserve_params is not None:
        success = True
        pivots = list()
        for atoms in preserve_params:
            for i, xyz in enumerate(trajectory):
                if i != 0:
                    current_distance = calculate_distance(coords=xyz, atoms=atoms, index=1)
                    previous_distance = calculate_distance(coords=trajectory[i - 1], atoms=atoms, index=1)
                    original_distance = calculate_distance(coords=original_xyz, atoms=atoms, index=1)
                    if previous_distance * (1.0 - preserve_params_in_scan['bond']) < \
                            current_distance < \
                            previous_distance * (1.0 + preserve_params_in_scan['bond']) \
                            or original_distance * (1.0 - preserve_params_in_scan['bond']) < \
                            current_distance < \
                            original_distance * (1.0 + preserve_params_in_scan['bond']):
                        success = False
                        pivots.append(atoms)
                        message = (f"The rotor breaks the TS around pivots {pivots}: In trajectory {i}, the distance "
                                   f"between pivots is {current_distance} Angstroms, which is "
                                   f"{current_distance / previous_distance:.2f} of the previous frame, and "
                                   f"{current_distance / original_distance:.2f} of the original geometry.")
                        break

                    if species.mol is not None:
                        scan = [determine_smallest_atom_index_in_scan(atom1=species.mol.atoms.index(atoms[0]),
                                                                      atom2=species.mol.atoms.index(atoms[1]),
                                                                      mol=species.mol)]
                        scan.extend(atoms)
                        scan.append(
                            determine_smallest_atom_index_in_scan(atom1=species.mol.atoms.index(atoms[1]),
                                                                  atom2=species.mol.atoms.index(atoms[0]),
                                                                  mol=species.mol))
                        current_dihedral = calculate_dihedral_angle(coords=xyz, torsion=scan, index=1)
                        previous_dihedral = calculate_dihedral_angle(coords=trajectory[i - 1], torsion=scan, index=1)
                        original_dihedral = calculate_dihedral_angle(coords=original_xyz, torsion=scan, index=1)
                        if abs(current_dihedral - previous_dihedral) < preserve_params_in_scan['dihedral'] \
                                or abs(current_dihedral - original_dihedral) < preserve_params_in_scan['dihedral']:
                            success = False
                            pivots.append(atoms)
                            message = (f"The rotor breaks the TS around pivots {pivots}: In trajectory {i}, the "
                                       f"dihedral angle is {current_dihedral} degrees, a "
                                       f"{abs(current_dihedral - previous_dihedral)} change relative to the previous "
                                       f"frame, and a {abs(current_dihedral - original_dihedral)} change relative to "
                                       f"the original geometry.")
                            break

        if species.mol is None:
            logger.warning(
                f'Cannot check that the dihedral angle of {species.label} is consistent throughout rotor '
                f'scans without a .mol attribute')
        if not success:
            invalidate = True
            invalidation_reason = message
            logger.info(message)
            actions = dict()
            return invalidate, invalidation_reason, message, actions

    return invalidate, invalidation_reason, message, actions
