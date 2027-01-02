"""
A module for representing stationary points (chemical species and transition states).
If the species is a transition state (TS), its ``ts_guesses`` attribute will have one or more ``TSGuess`` objects.
"""

import copy
import datetime
import numpy as np
import os
from math import isclose, isfinite
from scipy.sparse.csgraph import minimum_spanning_tree
from typing import Any

import arc.molecule.element as elements
from arc.common import (almost_equal_coords,
                        convert_list_index_0_to_1,
                        count_electrons,
                        dfs,
                        get_atom_radius,
                        get_logger,
                        get_single_bond_length,
                        is_angle_linear,
                        is_multiplicity_parity_valid,
                        is_xyz_linear,
                        read_yaml_file,
                        timedelta_from_str,
                        sort_atoms_in_descending_label_order,
                        )
from arc.exceptions import AtomTypeError, InputError, InvalidAdjacencyListError, RotorError, SpeciesError, TSError, \
    SanitizationError
from arc.imports import settings
from arc.level import Level, level_as_plain_dict
from arc.molecule.atomtype import ATOMTYPES
from arc.molecule.molecule import Atom, Bond, Molecule
from arc.molecule.resonance import generate_aromatic_resonance_structure, generate_kekule_structure, generate_resonance_structures_safely
from arc.parser.parser import (parse_1d_scan_energies,
                               parse_dipole_moment,
                               parse_geometry,
                               parse_neb_ts_failure,
                               parse_neb_ts_geometry,
                               parse_polarizability,
                               process_conformers_file,
                               )
from arc.species import conformers
from arc.species.converter import (check_isomorphism,
                                   check_xyz_dict,
                                   check_zmat_dict,
                                   compare_confs,
                                   get_xyz_radius,
                                   modify_coords,
                                   order_atoms,
                                   order_atoms_in_mol_list,
                                   remove_dummies,
                                   rmg_mol_from_inchi,
                                   sort_xyz_using_indices,
                                   str_to_xyz,
                                   translate_to_center_of_mass,
                                   xyz_from_data,
                                   xyz_to_dmat,
                                   xyz_to_str,
                                   kabsch,
                                   )
from arc.species.perceive import perceive_molecule_from_xyz, is_mol_valid
from arc.species.vectors import calculate_angle, calculate_distance, calculate_dihedral_angle

logger = get_logger()

valid_chars, minimum_barrier = settings['valid_chars'], settings['minimum_barrier']

# Frozen: keys T3 wrote flat into species dicts before it nested them under ``extensions['t3']``.
# Never add to this list; new downstream metadata belongs in ``extensions`` only.
LEGACY_FLAT_EXTENSION_KEYS = {'t3': ('key', 'qm_label', 'rmg_label', 'thermo_method', 'thermo_source',
                                     'thermo_comment', 't3_status', 'created_at_iteration', 'reasons')}

CONFORMER_ENERGY_KIND_FORCE_FIELD = 'force_field_kcal_mol'
CONFORMER_ENERGY_KIND_ELECTRONIC = 'electronic_kj_mol'

# Frozen: keys T3 wrote flat into species dicts before it nested them under ``extensions['t3']``.
# Never add to this list; new downstream metadata belongs in ``extensions`` only.
LEGACY_FLAT_EXTENSION_KEYS = {'t3': ('key', 'qm_label', 'rmg_label', 'thermo_method', 'thermo_source',
                                     'thermo_comment', 't3_status', 'created_at_iteration', 'reasons')}

# The optical_isomers_cause of a value the user gave (see arc.species.optical_isomers).
USER_OPTICAL_ISOMERS_CAUSE = 'given by the user'

REACTIVE_RING_INVALIDATION_REASON = 'Torsion lies in the TS reactive ring (code: reactive ring). '
TS_GRAPH_INVALIDATION_REASON = 'TS graph contradicts the geometry (code: ts graph). '


def is_reactive_ring_rejection(rotor: dict, sole_reason: bool = False) -> bool:
    """
    Determine whether a rotor was rejected by a TS rotor check (see ``ARCSpecies.check_reactive_ring_rotors``):
    its torsion lies in the reactive ring of its TS, or the TS graph contradicts the TS geometry.
    No scan of such a rotor is submitted, continued, or used.

    Args:
        rotor (dict): A ``rotors_dict`` entry.
        sole_reason (bool, optional): Whether a TS rotor check must be the only recorded invalidation reason.

    Returns:
        bool: Whether the rotor carries a TS rotor check rejection (as its only reason, if ``sole_reason``).
    """
    reason = rotor.get('invalidation_reason') or ''
    if rotor.get('success') is not False:
        return False
    reasons = (REACTIVE_RING_INVALIDATION_REASON, TS_GRAPH_INVALIDATION_REASON)
    return reason in reasons if sole_reason else any(check_reason in reason for check_reason in reasons)


class ARCSpecies(object):
    """
    A class for representing stationary points.

    Structures (rotors_dict is initialized in conformers.find_internal_rotors; pivots/scan/top values are 1-indexed)::

            rotors_dict: {0: {'pivots': ``list[int]``,  # 1-indexed
                              'top': ``list[int]``,  # 1-indexed
                              'scan': ``list[int]``,  # 1-indexed
                              'torsion': ``list[int]``,  # 0-indexed
                              'number_of_running_jobs': ``int``,
                              'success': ``bool`` | None,  # ``None`` by default
                              'invalidation_reason': ``str``,
                              'times_dihedral_set': ``int``,
                              'scan_path': <path to scan output file>,
                              'max_e': ``float``,  # relative to the minimum energy, in kJ/mol,
                              'trsh_counter': ``int``,
                              'trsh_methods': ``list[str]``,
                              'symmetry': ``int``,
                              'dimensions': ``int``,
                              'original_dihedrals': ``list``,
                              'cont_indices': ``list``,
                              'directed_scan_type': ``str``,
                              'directed_scan': ``dict``,  # keys: tuples of dihedrals as strings,
                                                          # values: dicts of energy, xyz, is_isomorphic, trsh
                              'ring_check': ``str`` (TSs only: the sources of the reactive ring check,
                                            or 'unverified: <reason>'),
                              'ring_check_dropped_bonds': ``list[dict]`` (TSs only: the TS 2D-graph bonds the
                                                          reactive ring check dropped, see ``get_ts_bonds``),
                             }
                          1: {}, ...
                         }

    Args:
        label (str, optional): The species label.
        is_ts (bool, optional): Whether the species represents a transition state.
        mol (Molecule, optional): An ``RMG Molecule``. Atom order corresponds to the order in .initial_xyz
        xyz (list, str, dict, optional): Entries are either string-format coordinates, file paths, or ARC's dict format.
                                         (If there's only one entry, it could be given directly, not in a list).
                                         The file paths could direct to either a .xyz file, ARC conformers
                                         (w/ or w/o energies), or an ESS log/input files.
        multiplicity (int, optional): The species' electron spin multiplicity. Can be determined from the
                                      adjlist/smiles/xyz (If unspecified, assumed to be either a singlet or a doublet).
                                      A TS of a reaction takes a missing value from its reaction.
        charge (int, optional): The species' net charge. Assumed to be 0 if unspecified.
                                A TS of a reaction takes a missing value from its reaction.
        smiles (str, optional): A `SMILES <https://en.wikipedia.org/wiki/Simplified_molecular-input_line-entry_system>`_
                                representation for the species 2D graph.
        adjlist (str, optional): An `RMG adjacency list
                                 <https://reactionmechanismgenerator.github.io/RMG-Py/reference/molecule/adjlist.html>`_
                                 representation for the species 2D graph.
        inchi (str, optional): An `InChI <https://www.inchi-trust.org/>`_ representation for the species 2D graph.
        bond_corrections (dict, optional): The bond additivity corrections (BAC) to be used. Determined from the
                                           structure if not directly given.
        compute_thermo (bool, optional): Whether to calculate thermodynamic properties for this species.
        thermo_at_own_level (bool, optional): Relevant only when ``adaptive_levels`` are used. If ``True``, the
            species' thermochemistry is computed at its own size-appropriate (granular) adaptive level even when it
            participates in a reaction; the reaction's energetics then use a separate relabeled copy of the species
            evaluated at the reaction-consistent level. If ``False`` (default), the species itself is evaluated at the
            reaction-consistent (coarser) level and no copy is made.
        include_in_thermo_lib (bool, optional): Whether to include in the output RMG library.
        e0_only (bool, optional): Whether to only run statmech (w/o thermo) to compute E0.
        extensions (dict, optional): Data owned by a downstream tool, keyed by the tool's name (e.g., ``'t3'``).
                                     ARC does not read it, and writes it back to the restart file verbatim.
        species_dict (dict, optional): A dictionary to create this object from (used when restarting ARC).
        yml_path (str, optional): Path to an Arkane YAML file representing a species (for loading the object).
        ts_number (int, optional): An auto-generated number associating the TS ARCSpecies object with the corresponding
                                   :ref:`ARCReaction <reaction>` object.
        rxn_label (str, optional): The reaction string (relevant for TSs).
        rxn_index (int, optional): The reaction index which is the respective key to the Scheduler rxn_dict.
        external_symmetry (int, optional): The external symmetry number of the species (not including rotor
                                           symmetries). When given it is passed to Arkane, otherwise Arkane derives it
                                           from the point group of the optimized conformer.
        optical_isomers (int, optional): The number of optical isomers (1 or 2) Arkane multiplies the partition
                                         function by. When given it is passed to Arkane, otherwise ARC decides it
                                         from the treated rotors (see ``arc.species.optical_isomers``), or, if it
                                         cannot, Arkane estimates it from the point group of the optimized conformer.
                                         A mirror-image conformer reached by a scanned hindered rotor is already
                                         counted by that rotor's full-period potential.
        run_time (timedelta | int | float, optional): Overall species execution time,
                                                     an ``int``/``float`` is interpreted as seconds.
        checkfile (str, optional): The local path to the latest checkfile by Gaussian for the species.
        number_of_radicals (int, optional): The number of radicals (inputted by the user, ARC won't attempt to determine
                                            it). Defaults to None. Important, e.g., if a Species is a bi-rad singlet,
                                            in which case the job should be unrestricted, but the multiplicity does not
                                            have the required information to make that decision (r vs. u).
        force_field (str, optional): The force field to be used for conformer screening. The default is MMFF94s.
                                     Other optional force fields are MMFF94, UFF, or GAFF (the latter is slow).
                                     If 'fit' is specified for this parameter, some initial MMFF94s conformers will be
                                     generated, then force field parameters will be fitted for this molecule and
                                     conformers will be re-run with the fitted force field (recommended for drug-like
                                     species and species with many heteroatoms). Another option is specifying 'cheap',
                                     and the "old" RDKit embedding method will be used.
        bdes (list | str, optional): Specifying for which bonds should bond dissociation energies be calculated.
                               Entries are bonded atom indices tuples (1-indexed). An 'all_h' string entry is also
                               allowed, triggering BDE calculations for all hydrogen atoms in the molecule.
                               The bare string 'all_h' is read as ['all_h'].
        directed_rotors (dict): Execute a directed internal rotation scan (i.e., a series of sp or constrained opt jobs)
                                for the pivots of interest. The optional primary keys are:
                                - 'brute_force_sp'
                                - 'brute_force_opt'
                                - 'cont_opt'
                                - 'ess'
                                The brute force methods will generate all the geometries in advance and submit all
                                relevant jobs simultaneously. The continuous method will wait for the previous job
                                to terminate, and use its geometry as the initial guess for the next job.
                                Another set of three keys is allowed, adding `_diagonal` to each of the above
                                keys. the secondary keys are therefore:
                                - 'brute_force_sp_diagonal'
                                - 'brute_force_opt_diagonal'
                                - 'cont_opt_diagonal'
                                Specifying '_diagonal' will increment all the respective dihedrals together,
                                resulting in a 1D scan instead of an ND scan.
                                Values are nested lists. Each value is a list where the entries are either pivot lists
                                (e.g., [1, 5]) or lists of pivot lists (e.g., [[1, 5], [6, 8]]), or a mix
                                (e.g., [[4, 8], [[6, 9], [3, 4]]]). The requested directed scan type will be executed
                                separately for each list entry in the value. A list entry that contains only two pivots
                                will result in a 1D scan, while a list entry with N pivots will consider all of them,
                                and will result in an ND scan if '_diagonal' is not specified.
                                ARC will generate geometries using the ``rotor_scan_resolution`` argument in settings.py
                                Note: An 'all' string entry is also allowed in the value list, triggering a directed
                                internal rotation scan for all torsions in the molecule. If 'all' is specified within
                                a second level list, then all the dihedrals will be considered together.
                                Currently, ARC does not automatically identify torsions to be treated as ND, and this
                                attribute must be specified by the user.
                                An additional supported key is 'ess', in which case ARC will allow the ESS to take care
                                of spawning the ND continuous constrained optimizations (not yet implemented).
        consider_all_diastereomers (bool, optional): Whether to consider all different chiralities (tetrahedral carbon
                                                     centers, nitrogen inversions, and cis/trans double bonds) when
                                                     generating conformers. ``True`` to consider all. If no 3D
                                                     coordinates are given for the species, all diastereomers will be
                                                     considered, otherwise the chirality specified by the given
                                                     coordinates will be preserved.
        preserve_param_in_scan (list, optional): Entries are length two iterables of atom indices (1-indexed)
                                                 between which distances and dihedrals of these pivots must be
                                                 preserved. Used for identification of rotors which break a TS.
        fragments (list[list[int]] | None):
            Fragments represented by this species, i.e., as in a VdW well or a TS.
            Entries are atom index lists of all atoms in a fragment, each list represents a different fragment.
        active (dict, optional): The active orbitals. Possible keys are:
                                 'occ' (list[int]): The occupied orbitals.
                                 'closed' (list[int]): The closed-shell orbitals.
                                 'frozen' (list[int]): The frozen orbitals.
                                 'core' (list[int]): The core orbitals.
                                 'e_o' (tuple[int, int]): The number of active electrons, determined by the total number
                                 of electrons minus the core electrons (2 e's per heavy atom), and the number of active
                                 orbitals, determined by the number of closed-shell orbitals and active orbitals
                                 (w/o core orbitals).
        irc_label (str, optional): The label of an original ``ARCSpecies`` object (a TS) for which an IRC job was spawned.
                                   The present species object instance represents a geometry optimization job of the IRC
                                   result in one direction.
        project_directory (str, optional): The path to the project directory.
        multi_species: (str, optional): The multi-species set this species belongs to. Used for running a set of species
                                        simultaneously in a single ESS input file. A species marked as multi_species
                                        will only have one conformer considered (n_confs set to 1).

    Attributes:
        label (str): The species' label.
        original_label (str): The species' label prior to modifications (removing forbidden characters).
        multiplicity (int): The species' electron spin multiplicity. Can be determined from the adjlist/smiles/xyz
                            (If unspecified, assumed to be either a singlet or a doublet).
                            A TS of a reaction takes a missing value from its reaction.
        charge (int): The species' net charge. Assumed to be 0 if unspecified.
                      A TS of a reaction takes a missing value from its reaction.
        deduced_state (list): Which of ``'charge'`` and ``'multiplicity'`` the user did not state for a TS, so that they
                              are taken from its reaction. Empty for a species that is not a TS. The restart file
                              holds a dictionary of these names and their values; a value that differs there from
                              the TS's own was edited, and counts as given. In the older form, a list of names,
                              every value that is present counts as given.
        edited_state (dict): The values that ARC took for a TS and that were then edited in the restart file.
                             Not written to the restart file.
        state_sources (dict): The label of the reaction that gave each value in ``deduced_state``. Keys are
                              ``'charge'`` and ``'multiplicity'``. Not written to the restart file.
        number_of_radicals (int): The number of radicals (inputted by the user, ARC won't attempt to determine it).
                                  Defaults to None. Important, e.g., if a Species is a bi-rad singlet, in which case
                                  the job should be unrestricted, but the multiplicity does not have the required
                                  information to make that decision (r vs. u).
        derived_stability_verdict (dict): The structured verdict of a wavefunction stability analysis, as parsed from
                                          the ESS log. Defaults to None. It is a measured property of one SCF
                                          solution, so it steers only the r vs. u reference decision and never the
                                          molecular graph perception that number_of_radicals feeds, and a declared
                                          number_of_radicals overrides it. It is written by the run that measures it
                                          and read back from a restart file like every other attribute, so a value
                                          placed there by hand is read the same way: number_of_radicals is the input
                                          that declares open-shell character.
        scf_references (dict): Which SCF reference each of this species' jobs declared in the input it ran, keyed by
                               job type ('sp', 'freq') with values 'restricted' or 'unrestricted'. Two different
                               values mean the electronic energy and the ZPE were computed on different surfaces.
        stability_analysis_ran (bool): Whether a wavefunction stability analysis was spawned for this species.
                                       Defaults to False. One analysis is run per species, and this attribute is
                                       what says so across a restart, when the job dictionary holds only the jobs
                                       that were still running.
        stability_pending_opt_job (str): The name of the optimization job whose frequency, single point and IRC are
                                         waiting for a wavefunction stability verdict. Defaults to None, and is
                                         cleared once that work is released or the geometry is abandoned.
        stability_reoptimized (bool): Whether an adopted wavefunction stability verdict has already re-optimized this
                                      species on an unrestricted reference. Defaults to False. At most one such
                                      re-optimization is run per species, and this attribute is what holds that
                                      across a restart.
        e_elect (float): The total electronic energy (without ZPE) at the chosen sp level, in kJ/mol.
        e0 (float): The 0 Kelvin energy (total electronic energy plus ZPE) at the chosen sp level, in kJ/mol.
        e0_atom_corrections_applied (bool | None): Whether the Arkane run that wrote ``e0`` had its atom energy
                                                   correction switched on. ``None`` when not known.
        e0_bond_corrections_applied (bool | None): Whether the Arkane run that wrote ``e0`` had its bond additivity
                                                   correction switched on. ``None`` when not known.
        e0_aec_yml_sha256 (str | None): The SHA-256 of ARC's ``data/AEC.yml`` that the Arkane run that wrote ``e0``
                                        rendered its atom energies from. ``None`` when not known, or when that run
                                        did not render atom energies from it.
        arkane_rotor_modes (list[str] | None): The rotor modes (``HinderedRotor``, ``FreeRotor``,
                                               ``HinderedRotor2D``, ``HinderedRotorClassicalND``, ``Mode``) of the
                                               conformer block of the last Arkane run, in order. ``None`` when that
                                               block was not parsed.
        is_ts (bool):  Whether the species represents a transition state. `True` if it does.
        number_of_rotors (int): The number of potential rotors to scan.
        rotors_dict (dict): A dictionary of rotors. structure given below.
        conformers (list): A list of selected conformers XYZs (dict format).
        conformer_energies (list): One absolute energy per conformer, in lockstep with ``conformers``. The unit is
                                   kcal/mol for a force-field energy and kJ/mol for a parsed electronic energy;
                                   ``conformer_energy_sources`` says which.
        conformer_levels (list): In lockstep with ``conformers``, the level (a plain dictionary) of the conformer
                                 optimization job that produced each geometry, or ``None`` for a geometry that
                                 was never optimized (a force-field geometry, or a user-supplied one).
        conformer_logs (list): In lockstep with ``conformers``, the path of the conformer optimization log that
                               produced each geometry, or ``None`` for a geometry that was not parsed from a
                               log (a force-field geometry, or a user-supplied one) and for a log that was not
                               recorded (an older restart).
        conformer_input_options (list): In lockstep with ``conformers``, the options the conformer optimization
                                        job that produced each geometry wrote into its input deck, or ``None``
                                        for a geometry that was not optimized and for options that were not
                                        recorded (an older restart, or an adapter that records none).
        conformer_arc_releases (list): In lockstep with ``conformers``, the version and git commit of the ARC that ran
                                       the conformer optimization job that produced each geometry, or ``None`` for
                                       a geometry that was not optimized and for an ARC that was not recorded.
        conformer_energy_sources (list): In lockstep with ``conformers``, ``{'kind': <kind or None>, 'level': <level
                                         dict or None>}`` describing where each entry of ``conformer_energies``
                                         came from (``kind`` is ``'force_field_kcal_mol'`` or
                                         ``'electronic_kj_mol'``), with a ``'force_field'`` key naming the force
                                         field and backend (e.g. ``'MMFF94s (rdkit)'``) of a force-field energy,
                                         and an ``'input_options'`` key holding the options the job that
                                         computed an electronic energy wrote into its input deck, when recorded,
                                         and an ``'arc_release'`` key holding the version and git commit of the ARC
                                         that ran that job, when recorded, or ``None`` for an energy of unknown origin.
        cheap_conformer (str): A string format xyz of a cheap conformer (not necessarily the best/lowest one).
        most_stable_conformer (int): The index of the best/lowest conformer in self.conformers.
        recent_md_conformer (list): A length three list containing the coordinates of the recent conformer
                                    generated by MD, the energy in kJ/mol, and the number of MD runs. Used to detect
                                    when the MD algorithm converges on a single structure.
        initial_xyz (dict): The initial geometry guess.
        final_xyz (dict): The optimized species geometry.
        _radius (float): The species radius in Angstrom.
        _is_linear (bool): Whether the species is linear. ``True`` if it is.
        opt_level (str): Level of theory for geometry optimization. Saved for archiving.
        sp_level (str): The level of theory of ``e_elect``, without the program. ``None`` if it is not known.
        _number_of_atoms (int): The number of atoms in the species/TS.
        mol (Molecule): An ``RMG Molecule`` object used for BAC determination.
                        Atom order corresponds to the order in .initial_xyz
        mol_list (list): A list of localized structures generated from 'mol', if possible.
        bond_corrections (dict): The bond additivity corrections (BAC) to be used. Determined from the structure
                                 if not directly given.
        run_time (timedelta): Overall species execution time.
        t1 (float): The T1 diagnostic parameter from Molpro.
        neg_freqs_trshed (list): A list of negative frequencies this species was troubleshooted for.
        compute_thermo (bool): Whether to calculate thermodynamic properties for this species.
        thermo_at_own_level (bool): Whether to compute this species' thermochemistry at its own granular adaptive
            level even when it participates in a reaction (see the constructor argument; relevant for ``adaptive_levels``).
        adaptive_lot_n_heavy (int): An internal override for adaptive-levels selection - the heavy-atom count to key the
            level by instead of this species' own count (set to the reaction-wide count for reaction participants).
            ``None`` means use the species' own heavy-atom count.
        include_in_thermo_lib (bool): Whether to include in the output RMG library.
        e0_only (bool): Whether to only run statmech (w/o thermo) to compute E0.
        extensions (dict): Data owned by a downstream tool, keyed by the tool's name, kept verbatim.
        thermo (ThermoData): The thermo data calculated by ARC with 'H298' in kJ/mol and 'S298' in J/mol*K.
        rmg_thermo (ThermoData): The thermo data estimated by RMG with 'H298' in kJ/mol and 'S298' in J/mol*K for comparison.
        long_thermo_description (str): A description for the species entry in the thermo library outputted.
        ts_guesses (list): A list of TSGuess objects for each of the specified methods.
        successful_methods (list): Methods used to generate a TS guess that successfully generated an XYZ guess.
        unsuccessful_methods (list): Methods used to generate a TS guess that were unsuccessfully.
        skipped_methods (dict): TS adapters that did not run because their engine is not available, keyed by
                                adapter, with the cause as value. Never also in ``unsuccessful_methods``.
        ts_adapter_failures (list[dict]): TS adapters that raised an exception for this TS, each recorded
                                          by its ``adapter``, ``exception_type`` and one-line ``message``.
        chosen_ts (int): The TSGuess index corresponding to the chosen TS conformer used for optimization.
        chosen_ts_list (list[int]): The TSGuess index corresponding to the TS guesses that were tried out.
        chosen_ts_method (str): The TS method that was actually used for optimization.
        ts_checks (dict[str, bool]): Checks that a TS species went through.
        nmd_record (dict): What the normal mode displacement check of a TS analysed: ``mode_index`` is the 0-based
                           position, in the list of frequencies and modes parsed from the frequency job's output
                           file, of the mode it analysed (the most negative frequency), ``n_modes`` is the length of
                           that list, ``freq_log_path`` is the output file it was parsed from, and ``forced`` is
                           whether a failed check was forced to pass (``skip_nmd``). Empty when the check has not
                           run.
        irc_participant_mapping (dict | None): Which atoms of each optimized IRC endpoint geometry belong to which
                                               participant species, recorded only when the IRC check established its
                                               verdict by graph isomorphism (see ``arc.checks.ts``). ``None`` otherwise.
        ts_atom_map (dict | None): The 0-based TS atom of every reactant atom and of every product atom of the reaction
                                   (``reactants``, ``products``), with the ``ts_label``, the ``method`` and
                                   ``ts_atom_order_follows_reactants``, recorded only when the IRC check established its
                                   verdict by graph isomorphism or by a bond-list fallback that matched the bonds of the
                                   reaction, and the reaction's atom map is consistent with the TS
                                   (see ``arc.checks.ts``). ``None`` otherwise.
        ts_atom_map_unavailable_reason (str | None): Why the IRC check recorded no ``ts_atom_map``, ``None`` when it
                                                     recorded one or has not run.
        rxn_zone_atom_indices (list[int]): 0-indexed atom indices of the active reaction zone.
        ts_conf_spawned (bool): Whether conformers were already spawned for the Species (representing a TS) based on its
                                TSGuess objects.
        tsg_spawned (bool): If this species is a TS, this attribute describes whether TS guess jobs were already spawned.
        ts_guesses_exhausted (bool): Whether all TS guesses were tried out with no luck
                                     (``True`` if no convergence achieved).
        ts_number (int): An auto-generated number associating the TS ARCSpecies object with the corresponding
                         :ref:`ARCReaction <reaction>` object.
        ts_report (str): A description of all methods used for guessing a TS and their ranking.
        rxn_label (str): The reaction string (relevant for TSs).
        rxn_index (int): The reaction index which is the respective key to the Scheduler rxn_dict.
        arkane_file (str): Path to the Arkane Species file.
        yml_path (str): Path to an Arkane YAML file representing a species (for loading the object).
        keep_mol (bool): Label to prevent the generation of a new Molecule object.
        checkfile (str): The local path to the latest checkfile by Gaussian for the species.
        external_symmetry (int): The external symmetry number of the species (not including rotor symmetries). When
                                 given it is passed to Arkane, otherwise Arkane derives it from the point group of the
                                 optimized conformer.
        optical_isomers (int): The number of optical isomers (1 or 2) Arkane multiplies the partition function by.
                               When given it is passed to Arkane, otherwise ARC decides it from the treated rotors
                               (see ``arc.species.optical_isomers``), or, if it cannot, Arkane estimates it from
                               the point group of the optimized conformer.
        optical_isomers_cause (str): Why ARC wrote its number of optical isomers into the Arkane file, if it did.
                                     An explanatory string only; ``statmech_derived`` records whether the value
                                     was given by the user.
        statmech_derived (set[str]): The names of the attributes among ``external_symmetry`` and
                                     ``optical_isomers`` whose current values were not given by the user: adopted
                                     from Arkane (its output, or the Arkane YAML file at ``yml_path``), or, for
                                     ``optical_isomers``, decided by ARC for the Arkane input. Such a value is
                                     replaced by every later Arkane run, is not treated as user-given, and is not
                                     saved by ``as_dict()``.
        transport_data (TransportData): A placeholder for updating transport properties after Lennard-Jones
                                        calculation (using OneDMin).
        force_field (str): The force field to be used for conformer screening. The default is MMFF94s.
                           Other optional force fields are MMFF94 and UFF.
                           If 'fit' is specified for this parameter, some initial MMFF94s conformers will be generated,
                           then force field parameters will be fitted for this molecule and conformers will be re-run
                           with the fitted force field (recommended for drug-like species and species with many
                           heteroatoms). Another option is specifying 'cheap', and the "old" RDKit embedding method
                           will be used.
        conf_is_isomorphic (bool): Whether the lowest conformer is isomorphic with the 2D graph representation
                                   of the species. ``True`` if it is. Defaults to ``None``. If ``True``, an isomorphism
                                   check will be strictly enforced for the final optimized coordinates.
        conformers_before_opt (tuple): Conformers XYZs of a species before optimization.
        bdes (list): Specifying for which bonds should bond dissociation energies be calculated.
                     Entries are bonded atom indices tuples (1-indexed). An 'all_h' string entry is also allowed,
                     triggering BDE calculations for all hydrogen atoms in the molecule.
        directed_rotors (dict): Execute a directed internal rotation scan (i.e., a series of constrained optimizations).
                                Data is in 3 levels of nested lists, converted from pivots to four-atom torsion indices.
        consider_all_diastereomers (bool, optional): Whether to consider all different chiralities (tetrahydral carbon
                                                     centers, nitrogen inversions, and cis/trans double bonds) when
                                                     generating conformers. ``True`` to consider all.
        zmat (dict): The species internal coordinates (Z Matrix).
        preserve_param_in_scan (list): Entries are length two iterables of atom indices (1-indexed) between which
                                       distances and dihedrals of these pivots must be preserved.
        fragments (list[list[int]] | None):
            Fragments represented by this species, i.e., as in a VdW well or a TS.
            Entries are atom index lists of all atoms in a fragment, each list represents a different fragment.
        active (dict): The active orbitals. See description in Args.
        irc_label (str): The label of an original ``ARCSpecies`` object (a TS)  for which an IRC job was spawned.
                         The present species object instance represents a geometry optimization job of the IRC
                         result in one direction. If a species is a transition state, then this attribute contains the
                         labels of the two corresponding "IRC species", separated by a blank space.
        project_directory (str): The path to the project directory.
        multi_species: (str): The multi-species set this species belongs to. Used for running a set of species
                              simultaneously in a single ESS input file.
        symmetry_number (int): The external symmetry number of the species, calculated from mol_list.
        index (int): An optional index for the species.
    """

    def __init__(self,
                 active: dict | None = None,
                 adjlist: str = '',
                 bdes: list | str | None = None,
                 bond_corrections: dict | None = None,
                 charge: int | None = None,
                 checkfile: str | None = None,
                 compute_thermo: bool | None = None,
                 thermo_at_own_level: bool = False,
                 adaptive_lot_n_heavy: int | None = None,
                 include_in_thermo_lib: bool | None = True,
                 consider_all_diastereomers: bool = True,
                 directed_rotors: dict | None = None,
                 e0_only: bool = False,
                 extensions: dict[str, dict] | None = None,
                 external_symmetry: int | None = None,
                 fragments: list[list[int]] | None = None,
                 force_field: str = 'MMFF94s',
                 inchi: str = '',
                 is_ts: bool = False,
                 irc_label: str | None = None,
                 label: str | None = None,
                 mol: Molecule | None = None,
                 multiplicity: int | None = None,
                 multi_species: str | None = None,
                 number_of_radicals: int | None = None,
                 optical_isomers: int | None = None,
                 preserve_param_in_scan: list | None = None,
                 run_time: datetime.timedelta | int | float | None = None,
                 rxn_label: str | None = None,
                 rxn_index: int | None = None,
                 smiles: str = '',
                 species_dict: dict | None = None,
                 ts_number: int | None = None,
                 xyz: list | dict | str | None = None,
                 yml_path: str | None = None,
                 keep_mol: bool = False,
                 project_directory: str | None = None,
                 ):
        self.t1 = None
        self.ts_number = ts_number
        self.conformers = list()
        self.conformers_before_opt = None
        self.ts_guesses = list()
        self.cheap_conformer = None
        self.most_stable_conformer = None
        self.recent_md_conformer = None
        self.conformer_energies = list()
        self.conformer_levels = list()
        self.conformer_logs = list()
        self.conformer_input_options = list()
        self.conformer_arc_releases = list()
        self.conformer_energy_sources = list()
        self.initial_xyz = None
        self.thermo = ThermoData()
        self.rmg_thermo = ThermoData()
        self.rmg_kinetics = None
        self._number_of_atoms = None
        self._number_of_heavy_atoms = None
        self._radius = None
        self._is_linear = None
        self.mol = mol
        self.mol_list = None
        self.adjlist = adjlist
        self.multiplicity = multiplicity
        self.multi_species = multi_species
        self.number_of_radicals = number_of_radicals
        self.external_symmetry = external_symmetry
        self.irc_label = irc_label
        self.active = active
        self.optical_isomers = optical_isomers
        self.optical_isomers_cause = None
        self.charge = charge
        self.deduced_state = list()
        self.edited_state = dict()
        self.state_sources = dict()
        self.run_time = process_run_time(run_time)
        self.checkfile = checkfile
        self.transport_data = TransportData()
        self.yml_path = yml_path
        self.extensions = check_extensions(extensions)
        self.keep_mol = keep_mol
        self.fragments = fragments
        self.original_label = None
        self.chosen_ts = None
        self.rxn_zone_atom_indices = None
        self.ts_checks = dict()
        self.nmd_record = dict()
        self.irc_participant_mapping = None
        self.ts_atom_map = None
        self.ts_atom_map_unavailable_reason = None
        self.derived_stability_verdict = None
        self.statmech_derived = set()
        self.scf_references = dict()
        self.stability_analysis_ran = False
        self.stability_pending_opt_job = None
        self.stability_reoptimized = False
        self.project_directory = project_directory
        self.label = label
        self.symmetry_number = None
        self.index = None
        check_smiles(smiles=smiles, label=label)

        if species_dict is not None:
            # Reading from a dictionary (it's possible that the dict contains only a 'yml_path' argument, check first)
            if 'yml_path' in species_dict:
                if 'label' in species_dict:
                    self.label = species_dict['label']
                self.yml_path = species_dict['yml_path']
            else:
                self.from_dict(species_dict=species_dict)

        if species_dict is None or self.yml_path is not None:
            # Not reading from a dictionary.
            self.force_field = force_field
            self.is_ts = is_ts
            self.ts_conf_spawned = False
            self.ts_guesses_exhausted = False
            self.e_elect = None
            self.e0 = None
            self.e0_atom_corrections_applied = None
            self.e0_bond_corrections_applied = None
            self.e0_aec_yml_sha256 = None
            self.arkane_rotor_modes = None
            self.arkane_file = None
            self.conf_is_isomorphic = None
            self.bdes = normalize_bdes(bdes)
            self.directed_rotors = directed_rotors if directed_rotors is not None else dict()
            self.consider_all_diastereomers = consider_all_diastereomers
            self.zmat = None
            self.preserve_param_in_scan = preserve_param_in_scan
            self.rxn_label = rxn_label
            self.rxn_index = rxn_index
            self.successful_methods = list()
            self.unsuccessful_methods = list()
            self.skipped_methods = dict()
            self.ts_adapter_failures = list()
            self.chosen_ts_method = None
            self.chosen_ts_list = list()
            self.compute_thermo = compute_thermo if compute_thermo is not None else not self.is_ts
            self.thermo_at_own_level = thermo_at_own_level
            self.adaptive_lot_n_heavy = adaptive_lot_n_heavy
            self.include_in_thermo_lib = include_in_thermo_lib
            self.e0_only = e0_only
            self.long_thermo_description = ''
            self.opt_level = None
            self.sp_level = None
            self.ts_report = ''
            self.yml_path = self.yml_path or yml_path
            if self.is_ts and self.yml_path is None:
                self.deduced_state = [name for name, value in (('charge', charge), ('multiplicity', multiplicity))
                                      if value is None]
            self.final_xyz = None
            self.number_of_rotors = 0
            self.rotors_dict = dict()
            self.tsg_spawned = False
            regen_mol = True
            if bond_corrections is None:
                self.bond_corrections = dict()
            else:
                self.bond_corrections = bond_corrections

            if self.yml_path is not None:
                # a YAML path was given
                regen_mol = self.from_yml_file(self.label)
                if regen_mol:
                    if adjlist:
                        self.mol = Molecule().from_adjacency_list(adjlist=adjlist,
                                                                  raise_atomtype_exception=False,
                                                                  raise_charge_exception=False,
                                                                  )
                        self.multiplicity = self.mol.multiplicity
                    elif inchi:
                        self.mol = rmg_mol_from_inchi(inchi)
                        self.multiplicity = self.mol.multiplicity
                    elif smiles:
                        self.mol = Molecule(smiles=smiles)
                        self.multiplicity = self.mol.multiplicity
                self.set_mol_list()

            self.process_xyz(xyz)
            if multiplicity is not None:
                self.multiplicity = multiplicity
            if charge is not None:
                self.charge = charge
            if self.mol is None:
                if adjlist:
                    self.mol = Molecule().from_adjacency_list(adjlist=adjlist,
                                                              raise_atomtype_exception=False,
                                                              raise_charge_exception=False,
                                                              )
                elif inchi:
                    self.mol = rmg_mol_from_inchi(inchi)
                elif smiles:
                    self.mol = Molecule(smiles=smiles)
                if self.mol is not None:
                    if self.multiplicity is None:
                        self.multiplicity = self.mol.multiplicity
                    if self.charge is None:
                        self.charge = self.mol.get_net_charge()
                    if multiplicity is not None and number_of_radicals is None and not adjlist \
                            and self.mol.multiplicity != multiplicity:
                        self.reconcile_mol_multiplicity()
            if regen_mol and not (self.mol is not None and self.keep_mol):
                # Perceive molecule from xyz coordinates. This also populates the .mol attribute of the Species.
                # It overrides self.mol generated from adjlist or smiles so xyz and mol will have the same atom order.
                if self.final_xyz or self.initial_xyz or self.most_stable_conformer or self.conformers or self.ts_guesses:
                    self.mol_from_xyz(get_cheap=False)
            if not self.is_ts:
                # We don't care about BACs in TSs
                if self.mol is None:
                    if self.compute_thermo:
                        logger.warning(f'No structure (SMILES, adjList, or Molecule) was given for '
                                       f'species {self.label}, NOT using bond additivity corrections (BAC) for thermo '
                                       f'computation.')
                else:
                    # Generate bond list for applying bond additivity corrections
                    if not self.bond_corrections and self.mol is not None:
                        self.bond_corrections = enumerate_bonds(self.mol)
                        if self.bond_corrections:
                            self.long_thermo_description += f'Bond corrections: {self.bond_corrections}\n'

            if not self.bond_corrections and self.compute_thermo \
                    and self.number_of_atoms is not None and self.number_of_atoms > 1:
                logger.warning(f'Cannot determine bond additivity corrections (BAC) for species {self.label} based on '
                               f'xyz coordinates only. For better thermodynamic properties, provide bond corrections.')

            self.neg_freqs_trshed = list()
            self.freqs = None  # harmonic vibrational frequencies in cm⁻¹, set after a successful freq job

        if self.charge is None:
            self.charge = 0
        if self.multiplicity is None or self.multiplicity < 1:
            self.determine_multiplicity(smiles, adjlist, self.mol)
        if not isinstance(self.multiplicity, int) and self.multiplicity is not None:
            raise SpeciesError(f'Multiplicity for species {self.label} is not an integer. '
                               f'Got {self.multiplicity} which is a {type(self.multiplicity)}.')
        if self.multiplicity is not None and self.multiplicity < 1:
            raise SpeciesError(f'Multiplicity for species {self.label} is lower than 1. Got: {self.multiplicity}')
        if not isinstance(self.charge, int):
            raise SpeciesError(f'Charge for species {self.label} is not an integer. '
                               f'Got {self.charge} which is a {type(self.charge)}.')
        if 'charge' not in self.deduced_state and not self.edited_state:
            self.check_multiplicity_parity()
        if not self.is_ts and self.initial_xyz is None and self.final_xyz is None and self.mol is None \
                and not self.conformers:
            raise SpeciesError(f'No structure (xyz, SMILES, adjList, or Molecule) '
                               f'was given for species {self.label}')
        if self.preserve_param_in_scan is not None:
            if not isinstance(self.preserve_param_in_scan, list):
                raise SpeciesError(f'preserve_param_in_scan must be a list, got {self.preserve_param_in_scan}, '
                                   f'which is a {type(self.preserve_param_in_scan)}')
            for entry in self.preserve_param_in_scan:
                if not isinstance(entry, list) or len(entry) != 2:
                    raise SpeciesError(f'Each entry in preserve_param_in_scan must be a length 2 list, got '
                                       f'{self.preserve_param_in_scan}')
                if 0 in entry:
                    raise SpeciesError(f'preserve_param_in_scan must be 1-indexed, got:\n{self.preserve_param_in_scan}')
        self.label, sanitized_from = check_label(label=self.label, is_ts=self.is_ts)
        if sanitized_from is not None:
            self.original_label = sanitized_from
        allowed_keys = ['brute_force_sp', 'brute_force_opt', 'cont_opt', 'ess',
                        'brute_force_sp_diagonal', 'brute_force_opt_diagonal', 'cont_opt_diagonal']
        for key in self.directed_rotors.keys():
            if key not in allowed_keys:
                raise SpeciesError(f'Allowed keys for directed_rotors are {allowed_keys}. Got {key} for {self.label}')
        if self.bdes is not None:
            if not isinstance(self.bdes, list):
                raise SpeciesError(f'The .bdes argument (of {self.label}) must be a list, '
                                   f'got {self.bdes} which is a {type(self.bdes)}')
            for bde in self.bdes:
                if not bde == 'all_h' and not (isinstance(bde, (list, tuple)) and len(bde) == 2
                                               and all(b and isinstance(b, int) for b in bde)):
                    raise SpeciesError(f'Something is wrong with the .bdes attribute of {label}. '
                                       f'Expected tuples of two 1-indexed atoms, got:\n{self.bdes}')

        self.set_mol_list()
        if self.is_ts and not any(value is not None for key, value in self.ts_checks.items() if key != 'warnings'):
            self.populate_ts_checks(keep_warnings=True)
        self._set_final_xyz_for_monoatomic()

    def __str__(self) -> str:
        """Return a string representation of the object"""
        str_representation = 'ARCSpecies('
        str_representation += f'label="{self.label}", '
        if self.mol is not None:
            str_representation += f'smiles="{self.mol.copy(deep=True).to_smiles()}", '
        str_representation += f'is_ts={self.is_ts}, '
        str_representation += f'multiplicity={self.multiplicity}, '
        str_representation += f'charge={self.charge})'
        return str_representation

    def __eq__(self, other):
        """
        Check if two ARCSpecies objects are equal based on their labels.
        Since ARCSpecies have unique labels during an ARC run, this is valid.
        """
        if not isinstance(other, ARCSpecies):
            return NotImplemented
        return self.label == other.label

    def __hash__(self):
        return hash(self.label)

    def _set_final_xyz_for_monoatomic(self) -> None:
        """
        Set ``final_xyz`` for a monoatomic species.

        An atom has nothing to optimize, so ARC never runs an opt job for it and
        ``final_xyz`` is simply the geometry it was given. Any geometry already on
        the species is used as-is; otherwise a conformer is generated, which also
        sets ``initial_xyz`` and ``cheap_conformer``. TSs and polyatomic species
        are left untouched.
        """
        if self.is_ts or self.final_xyz is not None or not self.is_monoatomic():
            return
        self.final_xyz = self.get_xyz(generate=True)

    @property
    def number_of_atoms(self):
        """The number of atoms in the species"""
        if self._number_of_atoms is None:
            if self.mol is not None:
                self._number_of_atoms = len(self.mol.atoms)
            else:
                xyz = self.get_xyz()
                if xyz is not None:
                    self._number_of_atoms = len(xyz['symbols'])
        return self._number_of_atoms

    @number_of_atoms.setter
    def number_of_atoms(self, value):
        """Allow setting number of atoms, e.g. a TS might not have Molecule or xyz when initialized"""
        self._number_of_atoms = value

    @property
    def number_of_heavy_atoms(self) -> int:
        """The number of heavy (non hydrogen) atoms in the species"""
        if self._number_of_heavy_atoms is None:
            if self.mol is not None:
                self._number_of_heavy_atoms = len([atom for atom in self.mol.atoms if atom.is_non_hydrogen()])
            elif self.final_xyz is not None or self.initial_xyz is not None:
                self._number_of_heavy_atoms = len([symbol for symbol in self.get_xyz()['symbols'] if symbol != 'H'])
            elif self.is_ts:
                for ts_guess in self.ts_guesses:
                    if ts_guess.get_xyz() is not None:
                        self._number_of_heavy_atoms = len([symbol for symbol in ts_guess.get_xyz()['symbols'] if symbol != 'H'])
        return self._number_of_heavy_atoms

    @number_of_heavy_atoms.setter
    def number_of_heavy_atoms(self, value):
        """Allow setting number of heavy atoms, e.g. a TS might not have Molecule or xyz when initialized"""
        self._number_of_heavy_atoms = value

    @property
    def radius(self) -> float:
        """
        Determine the largest distance from the coordinate system origin attributed to one of the molecule's
        atoms in 3D space.

        Returns:
            float: The radius in Angstrom.
        """
        if self._radius is None:
            self._radius = get_xyz_radius(self.get_xyz())
            logger.info(f'Determined a radius of {self._radius:.2f} Angstrom for {self.label}')
        return self._radius

    @radius.setter
    def radius(self, value):
        """Allow setting the radius"""
        self._radius = value

    @property
    def is_linear(self) -> float:
        """
        Determine whether the species is linear

        Returns:
            bool: ``True`` if the species is linear, ``False`` otherwise.
        """
        if self._is_linear is None:
            self._is_linear = is_xyz_linear(self.get_xyz())
        return self._is_linear

    @is_linear.setter
    def is_linear(self, value):
        """Allow setting the is_linear property"""
        self._is_linear = value

    def has_user_optical_isomers(self) -> bool:
        """
        Check whether the stored optical_isomers value came from the user rather than from ARC or Arkane.

        Returns:
            bool: Whether the value is set and is not listed in ``statmech_derived``.
        """
        return self.optical_isomers is not None and 'optical_isomers' not in self.statmech_derived

    def copy(self):
        """
        Get a copy of this object instance.

        Returns:
            ARCSpecies: A copy of this object instance.
        """
        species_dict = self.as_dict(reset_atom_ids=True)
        return ARCSpecies(species_dict=species_dict)

    def copy_e0_from(self, other: 'ARCSpecies') -> None:
        """
        Take the E0 of another species when this one has none, together with the correction switches and the
        ``AEC.yml`` digest of the Arkane run that wrote it. A species that already has an E0 is left untouched.

        Args:
            other (ARCSpecies): The species to take the E0, its correction switches and its ``AEC.yml`` digest from.
        """
        if self.e0 is None:
            self.e0 = other.e0
            self.e0_atom_corrections_applied = other.e0_atom_corrections_applied
            self.e0_bond_corrections_applied = other.e0_bond_corrections_applied
            self.e0_aec_yml_sha256 = other.e0_aec_yml_sha256

    def is_water(self) -> bool:
        """
        Check whether this species is a water molecule (H2O).
        """
        if self.mol is None:
            return False
        if len(self.mol.atoms) != 3:
            return False
        o_count, h_count = 0, 0
        for atom in self.mol.atoms:
            if atom.is_oxygen():
                o_count += 1
            elif atom.is_hydrogen():
                h_count += 1
        return o_count == 1 and h_count == 2

    def as_dict(self,
                reset_atom_ids: bool = False,
                ) -> dict:
        """
        A helper function for dumping this object as a dictionary in a YAML file for restarting ARC.

        Args:
            reset_atom_ids (bool, optional): Whether to reset the atom IDs in the .mol Molecule attribute.
                                             Useful when copying the object to avoid duplicate atom IDs between
                                             different object instances.

        Returns:
            dict: The dictionary representation of the object instance. An ``external_symmetry`` or
                  ``optical_isomers`` value adopted from Arkane (listed in ``statmech_derived``) is omitted.
        """
        species_dict = dict()
        if self.force_field != 'MMFF94s':
            species_dict['force_field'] = self.force_field
        if self.is_ts:
            species_dict['is_ts'] = self.is_ts
        if self.t1 is not None:
            species_dict['t1'] = self.t1
        species_dict['label'] = self.label
        if self.long_thermo_description:
            species_dict['long_thermo_description'] = self.long_thermo_description
        species_dict['multiplicity'] = self.multiplicity
        if self.multi_species is not None:
            species_dict['multi_species'] = self.multi_species
        if self.charge != 0 or self.is_ts and 'charge' not in self.deduced_state:
            species_dict['charge'] = self.charge
        if self.deduced_state:
            species_dict['deduced_state'] = {name: getattr(self, name) for name in self.deduced_state}
        if not self.compute_thermo and not self.is_ts:
            species_dict['compute_thermo'] = self.compute_thermo
        if self.thermo_at_own_level:
            species_dict['thermo_at_own_level'] = self.thermo_at_own_level
        if self.adaptive_lot_n_heavy is not None:
            species_dict['adaptive_lot_n_heavy'] = self.adaptive_lot_n_heavy
        if not self.include_in_thermo_lib:
            species_dict['include_in_thermo_lib'] = self.include_in_thermo_lib
        species_dict['number_of_rotors'] = self.number_of_rotors
        if self.external_symmetry is not None and 'external_symmetry' not in self.statmech_derived:
            species_dict['external_symmetry'] = self.external_symmetry
        if self.adjlist:
            species_dict['adjlist'] = '\n'.join(line.strip() for line in self.adjlist.splitlines() if line.strip())
        if self.irc_label is not None:
            species_dict['irc_label'] = self.irc_label
        if self.has_user_optical_isomers():
            species_dict['optical_isomers'] = self.optical_isomers
        if self.neg_freqs_trshed:
            species_dict['neg_freqs_trshed'] = self.neg_freqs_trshed.tolist() \
                if isinstance(self.neg_freqs_trshed, np.ndarray) else self.neg_freqs_trshed
        if self.arkane_file is not None:
            species_dict['arkane_file'] = self.arkane_file
        if not self.consider_all_diastereomers:
            species_dict['consider_all_diastereomers'] = self.consider_all_diastereomers
        if self.index is not None:
            species_dict['index'] = self.index
        if self.is_ts:
            if len(self.ts_guesses):
                species_dict['ts_guesses'] = [tsg.as_dict() for tsg in self.ts_guesses]
            if self.ts_conf_spawned:
                species_dict['ts_conf_spawned'] = self.ts_conf_spawned
            if self.ts_guesses_exhausted:
                species_dict['ts_guesses_exhausted'] = self.ts_guesses_exhausted
            if self.ts_number is not None:
                species_dict['ts_number'] = self.ts_number
            if self.ts_report:
                species_dict['ts_report'] = self.ts_report
            if self.rxn_label is not None:
                species_dict['rxn_label'] = self.rxn_label
            if self.rxn_index is not None:
                species_dict['rxn_index'] = self.rxn_index
            if len(self.successful_methods):
                species_dict['successful_methods'] = self.successful_methods
            if len(self.unsuccessful_methods):
                species_dict['unsuccessful_methods'] = self.unsuccessful_methods
            if self.skipped_methods:
                species_dict['skipped_methods'] = self.skipped_methods
            if len(self.ts_adapter_failures):
                species_dict['ts_adapter_failures'] = self.ts_adapter_failures
            if self.chosen_ts_method is not None:
                species_dict['chosen_ts_method'] = self.chosen_ts_method
            if self.chosen_ts is not None:
                species_dict['chosen_ts'] = self.chosen_ts
            if self.rxn_zone_atom_indices is not None:
                species_dict['rxn_zone_atom_indices'] = self.rxn_zone_atom_indices
            if len(self.chosen_ts_list):
                species_dict['chosen_ts_list'] = self.chosen_ts_list
            if self.ts_checks:
                species_dict['ts_checks'] = self.ts_checks
            if self.nmd_record:
                species_dict['nmd_record'] = self.nmd_record
            if self.irc_participant_mapping is not None:
                species_dict['irc_participant_mapping'] = self.irc_participant_mapping
            if self.ts_atom_map is not None:
                species_dict['ts_atom_map'] = self.ts_atom_map
            if self.ts_atom_map_unavailable_reason is not None:
                species_dict['ts_atom_map_unavailable_reason'] = self.ts_atom_map_unavailable_reason
        if self.original_label is not None:
            species_dict['original_label'] = self.original_label
        if self.e_elect is not None:
            species_dict['e_elect'] = self.e_elect
        if self.freqs is not None:
            species_dict['freqs'] = self.freqs
        if self.fragments is not None:
            species_dict['fragments'] = self.fragments
        if self.e0 is not None:
            species_dict['e0'] = self.e0
        if self.e0_atom_corrections_applied is not None:
            species_dict['e0_atom_corrections_applied'] = self.e0_atom_corrections_applied
        if self.e0_bond_corrections_applied is not None:
            species_dict['e0_bond_corrections_applied'] = self.e0_bond_corrections_applied
        if self.e0_aec_yml_sha256 is not None:
            species_dict['e0_aec_yml_sha256'] = self.e0_aec_yml_sha256
        if self.arkane_rotor_modes is not None:
            species_dict['arkane_rotor_modes'] = list(self.arkane_rotor_modes)
        if self.e0_only is not False:
            species_dict['e0_only'] = self.e0_only
        if self.tsg_spawned is not False:
            species_dict['tsg_spawned'] = self.tsg_spawned
        if self.yml_path is not None:
            species_dict['yml_path'] = self.yml_path
        if self.extensions:
            species_dict['extensions'] = copy.deepcopy(self.extensions)
        if self.run_time is not None:
            species_dict['run_time'] = self.run_time.total_seconds()
        if self.number_of_radicals is not None:
            species_dict['number_of_radicals'] = self.number_of_radicals
        if self.derived_stability_verdict is not None:
            species_dict['derived_stability_verdict'] = self.derived_stability_verdict
        if self.scf_references:
            species_dict['scf_references'] = self.scf_references
        if self.stability_analysis_ran:
            species_dict['stability_analysis_ran'] = self.stability_analysis_ran
        if self.stability_pending_opt_job is not None:
            species_dict['stability_pending_opt_job'] = self.stability_pending_opt_job
        if self.stability_reoptimized:
            species_dict['stability_reoptimized'] = self.stability_reoptimized
        if self.opt_level is not None:
            species_dict['opt_level'] = self.opt_level
        if self.sp_level is not None:
            species_dict['sp_level'] = self.sp_level
        if self.directed_rotors:
            species_dict['directed_rotors'] = self.directed_rotors
        if self.conf_is_isomorphic is not None:
            species_dict['conf_is_isomorphic'] = self.conf_is_isomorphic
        if self.bond_corrections is not None:
            species_dict['bond_corrections'] = self.bond_corrections
        if self.mol is not None:
            species_dict['mol'] = rmg_mol_to_dict_repr(self.mol, reset_atom_ids=reset_atom_ids)
        if self.mol_list is not None and len(self.mol_list) > 1:
            species_dict['mol_list'] = [m.copy(deep=True).to_smiles() for m in self.mol_list]
        if self.initial_xyz is not None:
            species_dict['initial_xyz'] = xyz_to_str(self.initial_xyz)
        if self.final_xyz is not None:
            species_dict['final_xyz'] = xyz_to_str(self.final_xyz)
        if self.zmat is not None:
            species_dict['zmat'] = self.zmat
        if self.checkfile is not None:
            species_dict['checkfile'] = self.checkfile
        if self.active is not None:
            species_dict['active'] = self.active
        if self.most_stable_conformer is not None:
            species_dict['most_stable_conformer'] = self.most_stable_conformer
        if self.cheap_conformer is not None:
            species_dict['cheap_conformer'] = xyz_to_str(self.cheap_conformer)
        if self.recent_md_conformer is not None:
            species_dict['recent_md_conformer'] = xyz_to_str(self.recent_md_conformer)
        if self._radius is not None:
            species_dict['radius'] = self._radius
        if self.conformers:
            species_dict['conformers'] = [xyz_to_str(conf) for conf in self.conformers]
            species_dict['conformer_energies'] = self.conformer_energies
            self.sync_conformer_provenance()
            species_dict['conformer_levels'] = list(self.conformer_levels)
            species_dict['conformer_logs'] = list(self.conformer_logs)
            species_dict['conformer_input_options'] = list(self.conformer_input_options)
            species_dict['conformer_arc_releases'] = list(self.conformer_arc_releases)
            species_dict['conformer_energy_sources'] = list(self.conformer_energy_sources)
        if self.conformers_before_opt is not None:
            species_dict['conformers_before_opt'] = [xyz_to_str(conf) for conf in self.conformers_before_opt]
        if self.bdes is not None:
            species_dict['bdes'] = self.bdes
        if self.preserve_param_in_scan is not None:
            species_dict['preserve_param_in_scan'] = self.preserve_param_in_scan
        if self.rotors_dict is not None and len(list(self.rotors_dict.keys())):
            rotors_dict = dict()
            for index, rotor_dict in self.rotors_dict.items():
                rotors_dict[index] = dict()
                for key, val in rotor_dict.items():
                    if key == 'directed_scan':
                        rotors_dict[index][key] = dict()
                        for dihedrals, result in val.items():
                            rotors_dict[index][key][dihedrals] = dict()
                            for result_key, result_val in result.items():
                                if result_key == 'energy':
                                    rotors_dict[index][key][dihedrals][result_key] = str(result_val)
                                elif result_key == 'xyz':
                                    rotors_dict[index][key][dihedrals][result_key] = xyz_to_str(result_val) \
                                        if isinstance(result_val, dict) else result_val
                                else:
                                    rotors_dict[index][key][dihedrals][result_key] = result_val
                    else:
                        rotors_dict[index][key] = val
            species_dict['rotors_dict'] = rotors_dict
        elif self.rotors_dict is None:
            # this marks the species to skip rotor scans (it is not an empty dict)
            # this is valuable information, store it in the restart file
            species_dict['rotors_dict'] = self.rotors_dict
        return species_dict

    def from_dict(self, species_dict):
        """
        A helper function for loading this object from a dictionary in a YAML file for restarting ARC.

        The 2D graph is taken from the dictionary as-is whenever it was serialized by ``as_dict()``
        (see ``dict_repr_is_authoritative()``), and is otherwise perceived from the coordinates.
        The graph of a SMILES or InChI takes a stated ``multiplicity`` if pairing electrons of one atom
        reaches it (see ``reconcile_mol_multiplicity()``). A missing ``charge`` is the net charge of the
        structure, but 0 beside a 'mol' key and for a TS.
        """
        species_dict = lift_legacy_extension_keys(species_dict)
        try:
            self.label = species_dict['label']
        except KeyError:
            raise InputError('All species must have a label')
        self.extensions = copy.deepcopy(check_extensions(species_dict.get('extensions'))) or None
        self.run_time = process_run_time(species_dict.get('run_time'))
        self.original_label = species_dict['original_label'] if 'original_label' in species_dict else None
        self.t1 = species_dict['t1'] if 't1' in species_dict else None
        self.e_elect = species_dict['e_elect'] if 'e_elect' in species_dict else None
        self.freqs = species_dict.get('freqs')
        self.e0 = species_dict['e0'] if 'e0' in species_dict else None
        self.e0_atom_corrections_applied = species_dict.get('e0_atom_corrections_applied')
        self.e0_bond_corrections_applied = species_dict.get('e0_bond_corrections_applied')
        self.e0_aec_yml_sha256 = species_dict.get('e0_aec_yml_sha256')
        self.arkane_rotor_modes = species_dict.get('arkane_rotor_modes')
        self.tsg_spawned = species_dict['tsg_spawned'] if 'tsg_spawned' in species_dict else False
        self.active = species_dict['active'] if 'active' in species_dict else None
        self.arkane_file = species_dict['arkane_file'] if 'arkane_file' in species_dict else None
        self.yml_path = species_dict['yml_path'] if 'yml_path' in species_dict else None
        self.rxn_label = species_dict['rxn_label'] if 'rxn_label' in species_dict else None
        self.rxn_index = species_dict['rxn_index'] if 'rxn_index' in species_dict else None
        self._radius = species_dict['radius'] if 'radius' in species_dict else None
        self.most_stable_conformer = species_dict['most_stable_conformer'] \
            if 'most_stable_conformer' in species_dict else None
        self.cheap_conformer = check_xyz_dict(species_dict['cheap_conformer']) if 'cheap_conformer' in species_dict else None
        self.recent_md_conformer = str_to_xyz(species_dict['recent_md_conformer']) \
            if 'recent_md_conformer' in species_dict else None
        self.fragments = species_dict['fragments'] if 'fragments' in species_dict else None
        self.force_field = species_dict['force_field'] if 'force_field' in species_dict else 'MMFF94s'
        self.long_thermo_description = species_dict['long_thermo_description'] \
            if 'long_thermo_description' in species_dict else ''
        self.initial_xyz = str_to_xyz(species_dict['initial_xyz']) if 'initial_xyz' in species_dict else None
        self.final_xyz = str_to_xyz(species_dict['final_xyz']) if 'final_xyz' in species_dict else None
        self.conf_is_isomorphic = species_dict['conf_is_isomorphic'] if 'conf_is_isomorphic' in species_dict else None
        self.zmat = check_zmat_dict(species_dict['zmat']) if 'zmat' in species_dict else None
        self.is_ts = species_dict['is_ts'] if 'is_ts' in species_dict else False
        self.ts_conf_spawned = species_dict['ts_conf_spawned'] if 'ts_conf_spawned' in species_dict \
            else False if self.is_ts else None
        self.adjlist = species_dict['adjlist'] if 'adjlist' in species_dict else None
        self.index = species_dict['index'] if 'index' in species_dict else None
        if self.is_ts:
            self.ts_number = species_dict['ts_number'] if 'ts_number' in species_dict else None
            self.ts_guesses_exhausted = species_dict['ts_guesses_exhausted'] if 'ts_guesses_exhausted' in species_dict else False
            self.ts_report = species_dict['ts_report'] if 'ts_report' in species_dict else ''
            self.ts_guesses = [TSGuess(ts_dict=tsg) for tsg in species_dict['ts_guesses']] \
                if 'ts_guesses' in species_dict else list()
            self.successful_methods = species_dict['successful_methods'] \
                if 'successful_methods' in species_dict else list()
            self.unsuccessful_methods = species_dict['unsuccessful_methods'] \
                if 'unsuccessful_methods' in species_dict else list()
            self.skipped_methods = dict(species_dict['skipped_methods']) \
                if isinstance(species_dict.get('skipped_methods'), dict) else dict()
            self.ts_adapter_failures = species_dict.get('ts_adapter_failures', list())
            self.chosen_ts_method = species_dict['chosen_ts_method'] if 'chosen_ts_method' in species_dict else None
            self.chosen_ts = species_dict['chosen_ts'] if 'chosen_ts' in species_dict else None
            self.rxn_zone_atom_indices = species_dict['rxn_zone_atom_indices'] \
                if 'rxn_zone_atom_indices' in species_dict else None
            self.ts_checks = species_dict['ts_checks'] if 'ts_checks' in species_dict else dict()
            self.nmd_record = species_dict['nmd_record'] if isinstance(species_dict.get('nmd_record'), dict) else dict()
            self.irc_participant_mapping = species_dict['irc_participant_mapping'] \
                if isinstance(species_dict.get('irc_participant_mapping'), dict) else None
            self.ts_atom_map = species_dict['ts_atom_map'] if isinstance(species_dict.get('ts_atom_map'), dict) else None
            self.ts_atom_map_unavailable_reason = species_dict['ts_atom_map_unavailable_reason'] \
                if isinstance(species_dict.get('ts_atom_map_unavailable_reason'), str) else None
            self.chosen_ts_list = species_dict['chosen_ts_list'] if 'chosen_ts_list' in species_dict else list()
            self.checkfile = species_dict['checkfile'] if 'checkfile' in species_dict else None
            self.renumber_ambiguous_ts_guesses()
        if 'xyz' in species_dict and self.initial_xyz is None and self.final_xyz is None:
            self.process_xyz(species_dict['xyz'])
        self.multiplicity = species_dict['multiplicity'] if 'multiplicity' in species_dict else None
        self.multi_species = species_dict['multi_species'] if 'multi_species' in species_dict else None
        self.charge = species_dict.get('charge', 0 if self.is_ts or 'mol' in species_dict else None)
        if self.is_ts:
            taken = species_dict.get('deduced_state')
            taken = taken if isinstance(taken, dict) else dict()
            self.deduced_state, self.edited_state = list(), dict()
            for name in ('charge', 'multiplicity'):
                value = species_dict.get(name)
                if value is None and taken.get(name) is not None:
                    setattr(self, name, taken[name])
                if value is None or name in taken and value == taken[name]:
                    self.deduced_state.append(name)
                elif name in taken:
                    self.edited_state[name] = taken[name]
        self.compute_thermo = species_dict['compute_thermo'] if 'compute_thermo' in species_dict else not self.is_ts
        self.thermo_at_own_level = species_dict['thermo_at_own_level'] if 'thermo_at_own_level' in species_dict else False
        self.adaptive_lot_n_heavy = species_dict['adaptive_lot_n_heavy'] if 'adaptive_lot_n_heavy' in species_dict else None
        self.include_in_thermo_lib = species_dict['include_in_thermo_lib'] if 'include_in_thermo_lib' in species_dict else True
        self.e0_only = species_dict['e0_only'] if 'e0_only' in species_dict else False
        self.number_of_radicals = species_dict['number_of_radicals'] if 'number_of_radicals' in species_dict else None
        self.derived_stability_verdict = species_dict['derived_stability_verdict'] \
            if 'derived_stability_verdict' in species_dict else None
        self.scf_references = species_dict['scf_references'] if 'scf_references' in species_dict else dict()
        self.stability_analysis_ran = species_dict['stability_analysis_ran'] \
            if 'stability_analysis_ran' in species_dict else False
        self.stability_pending_opt_job = species_dict['stability_pending_opt_job'] \
            if 'stability_pending_opt_job' in species_dict else None
        self.stability_reoptimized = species_dict['stability_reoptimized'] \
            if 'stability_reoptimized' in species_dict else False
        self.opt_level = species_dict['opt_level'] if 'opt_level' in species_dict else None
        self.sp_level = species_dict['sp_level'] if 'sp_level' in species_dict else None
        self.number_of_rotors = species_dict['number_of_rotors'] if 'number_of_rotors' in species_dict else 0
        self.external_symmetry = species_dict['external_symmetry'] if 'external_symmetry' in species_dict else None
        self.irc_label = species_dict['irc_label'] if 'irc_label' in species_dict else None
        self.optical_isomers = species_dict['optical_isomers'] if 'optical_isomers' in species_dict else None
        self.neg_freqs_trshed = species_dict['neg_freqs_trshed'] if 'neg_freqs_trshed' in species_dict else list()
        self.bond_corrections = species_dict['bond_corrections'] if 'bond_corrections' in species_dict else dict()
        if 'mol' in species_dict:
            if isinstance(species_dict['mol'], str):
                try:
                    self.mol = Molecule().from_adjacency_list(species_dict['mol'],
                                                              raise_atomtype_exception=False,
                                                              raise_charge_exception=False)
                except (ValueError, AtomTypeError, InvalidAdjacencyListError) as e:
                    logger.error(f"Could not read RMG adjacency list {species_dict['mol']}.\nGot:\n{e}")
            else:
                self.mol = rmg_mol_from_dict_repr(species_dict['mol'], is_ts=self.is_ts)
        else:
            self.mol = None
        smiles = species_dict['smiles'] if 'smiles' in species_dict else None
        check_smiles(smiles=smiles, label=self.label)
        inchi = species_dict['inchi'] if 'inchi' in species_dict else None
        adjlist = species_dict['adjlist'] if 'adjlist' in species_dict else None
        if self.mol is None:
            if adjlist is not None:
                self.mol = Molecule().from_adjacency_list(adjlist=adjlist, raise_atomtype_exception=False,
                                                          raise_charge_exception=False)
            elif inchi is not None:
                self.mol = rmg_mol_from_inchi(inchi)
            elif smiles is not None:
                self.mol = Molecule(smiles=smiles)
        if self.charge is None:
            self.charge = self.mol.get_net_charge() if self.mol is not None else 0
        if not dict_repr_is_authoritative(species_dict, mol=self.mol) \
                and (self.final_xyz or self.initial_xyz or self.most_stable_conformer
                     or self.conformers or self.ts_guesses):
            self.mol_from_xyz(get_cheap=False, strict='mol' not in species_dict)
        if self.mol is not None:
            if 'bond_corrections' not in species_dict and not self.is_ts:
                self.bond_corrections = enumerate_bonds(self.mol)
                if self.bond_corrections:
                    self.long_thermo_description += f'Bond corrections: {self.bond_corrections}\n'
            if self.multiplicity is None:
                if self.is_ts and self.get_xyz(generate=False):
                    self.determine_multiplicity_from_xyz()
                    logger.debug(f'TS species {self.label}: using xyz-based multiplicity '
                                 f'{self.multiplicity} (ignored mol.multiplicity)')
                else:
                    self.multiplicity = self.mol.multiplicity
            elif not self.is_ts and self.number_of_radicals is None and (smiles is not None or inchi is not None) \
                    and 'mol' not in species_dict and not adjlist and self.mol.multiplicity != self.multiplicity:
                self.reconcile_mol_multiplicity()
        if 'conformers' in species_dict:
            self.conformers = [str_to_xyz(conf) for conf in species_dict['conformers']]
            self.conformer_energies = species_dict['conformer_energies'] if 'conformer_energies' in species_dict \
                else [None] * len(self.conformers)
            self.conformer_levels = list(species_dict.get('conformer_levels') or list())
            self.conformer_logs = list(species_dict.get('conformer_logs') or list())
            self.conformer_input_options = list(species_dict.get('conformer_input_options') or list())
            self.conformer_arc_releases = list(species_dict.get('conformer_arc_releases') or list())
            self.conformer_energy_sources = list(species_dict.get('conformer_energy_sources') or list())
            self.sync_conformer_provenance()
        self.conformers_before_opt = [str_to_xyz(conf) for conf in species_dict['conformers_before_opt']] \
            if 'conformers_before_opt' in species_dict else None
        if self.mol is None and self.initial_xyz is None and self.final_xyz is None and not self.conformers \
                and not self.is_ts:
            # Only TS species are allowed to be loaded w/o a structure
            raise SpeciesError(f'Must have either mol or xyz for species {self.label}')
        self.directed_rotors = species_dict['directed_rotors'] if 'directed_rotors' in species_dict else dict()
        self.consider_all_diastereomers = species_dict['consider_all_diastereomers'] \
            if 'consider_all_diastereomers' in species_dict else True
        self.bdes = normalize_bdes(species_dict.get('bdes'))
        if self.bdes is not None and not isinstance(self.bdes, list):
            raise SpeciesError(f'The .bdes argument must be a list, got {self.bdes} which is a {type(self.bdes)}')
        self.rotors_dict = dict()
        if 'rotors_dict' in species_dict and species_dict['rotors_dict'] is None:
            self.rotors_dict = None
        self.preserve_param_in_scan = species_dict['preserve_param_in_scan'] \
            if 'preserve_param_in_scan' in species_dict else None
        if 'rotors_dict' in species_dict and self.rotors_dict is not None:
            for index, rotor_dict in species_dict['rotors_dict'].items():
                self.rotors_dict[index] = dict()
                for key, val in rotor_dict.items():
                    if key == 'directed_scan':
                        self.rotors_dict[index][key] = dict()
                        for dihedrals, result in val.items():
                            self.rotors_dict[index][key][dihedrals] = dict()
                            for directed_scan_key, directed_scan_val in result.items():
                                if directed_scan_key == 'energy':
                                    self.rotors_dict[index][key][dihedrals][directed_scan_key] = \
                                        float(directed_scan_val)
                                elif directed_scan_key == 'xyz':
                                    self.rotors_dict[index][key][dihedrals][directed_scan_key] = \
                                        str_to_xyz(directed_scan_val)
                                else:
                                    self.rotors_dict[index][key][dihedrals][directed_scan_key] = directed_scan_val
                    else:
                        self.rotors_dict[index][key] = val

    def from_yml_file(self, label: str = None) -> bool:
        """
        Load important species attributes such as label and final_xyz from an Arkane YAML file.
        Actual QM data parsing is done later when processing thermo and kinetics.

        Args:
            label (str, optional): The specie label.

        Raises:
            ValueError: If the adjlist cannot be read.

        Returns:
            bool: Whether self.mol should be regenerated
        """
        regen_mol = True
        yml_content = read_yaml_file(self.yml_path)
        self.label = label or self.label or yml_content['label']
        self.final_xyz = xyz_from_data(coords=yml_content['conformer']['coordinates']['value']['object'],
                                       numbers=yml_content['conformer']['number']['value']['object'])
        if 'mol' in yml_content:
            self.mol = rmg_mol_from_dict_repr(representation=yml_content['mol'], is_ts=yml_content['is_ts'])
            if self.mol is not None:
                regen_mol = False
        if regen_mol:
            if yml_content.get('adjacency_list', None):
                try:
                    self.mol = Molecule().from_adjacency_list(adjlist=yml_content['adjacency_list'],
                                                              raise_atomtype_exception=False)
                except ValueError as e:
                    print(f"Could not read adjlist:\n{yml_content['adjacency_list']}")  # should *not* be logging
                    raise e
            elif yml_content.get('inchi', None):
                self.mol = Molecule().from_inchi(inchistr=yml_content['inchi'], raise_atomtype_exception=False)
            elif yml_content.get('smiles', None):
                self.mol = Molecule().from_smiles(yml_content['smiles'], raise_atomtype_exception=False)
        if self.mol is not None:
            self.multiplicity = self.mol.multiplicity
            self.charge = self.mol.get_net_charge()
        if self.multiplicity is None:
            self.multiplicity = yml_content['conformer']['spin_multiplicity']
        source = f'the Arkane YAML file {self.yml_path}'
        for mode in yml_content['conformer'].get('modes', list()):
            if mode['class'] in ['NonlinearRotor', 'LinearRotor'] and mode.get('symmetry') is not None:
                adopt_arkane_statmech_value(self, 'external_symmetry', mode['symmetry'], source=source)
        if yml_content['conformer'].get('optical_isomers') is not None:
            adopt_arkane_statmech_value(self, 'optical_isomers', yml_content['conformer']['optical_isomers'],
                                        source=source)
        if self.initial_xyz is not None:
            self.mol_from_xyz(strict=False)
        if self.e0 is None:
            self.e0 = yml_content['conformer']['E0']['value'] # should already be in kJ/mol
            if yml_content['conformer']['E0']['units'] == 'J/mol':
                self.e0 *= 0.001  # convert to kJ/mol
            if yml_content['conformer']['E0']['units'] == 'cal/mol':
                self.e0 *= 4.184 * 0.001  # convert to kJ/mol
            if yml_content['conformer']['E0']['units'] == 'kcal/mol':
                self.e0 *= 4.184
        return regen_mol

    def set_mol_list(self, regenerate: bool = False):
        """
        Set the .mol_list attribute from self.mol by generating resonance structures, preserving atom order.
        The mol_list attribute is used for identifying rotors and generating conformers.

        Args:
            regenerate (bool, optional): Whether to regenerate the .mol_list attribute even if it already exists.
        """
        if self.mol is not None and (self.mol_list is None or regenerate):
            if all([atom.id == -1 for atom in self.mol.atoms]):
                self.mol.assign_atom_ids()
            if not self.is_ts:
                mol_copy = self.mol.copy(deep=True)
                mol_copy.reactive = True
                self.mol_list = generate_resonance_structures_safely(mol_copy, save_order=True)
                if self.mol_list is None:
                    self.mol_list = [self.mol]
            else:
                self.mol_list = [self.mol]
            success = order_atoms_in_mol_list(ref_mol=self.mol.copy(deep=True), mol_list=self.mol_list)
            if not success:
                self.mol_list = [self.mol]

    def has_net_charge(self) -> bool:
        """
        Determine whether the species has a nonzero net charge, by its ``charge`` or by its 2D graph.

        Returns:
            bool: Whether ``charge`` or the net charge of ``self.mol`` is nonzero.
        """
        return bool(self.charge) or self.mol is not None and bool(self.mol.get_net_charge())

    def get_resonance_multiple_bonds(self) -> set[tuple[int, int]] | None:
        """
        Get the bonds of the 2D graph whose order exceeds 1 in at least one resonance structure of the species.

        The resonance structures are generated from ``self.mol`` as :meth:`set_mol_list` generates them, except that
        structures isomorphic to another one are kept.

        Returns:
            set[tuple[int, int]] | None: The bonds as pairs of 1-indexed atom indices of ``self.mol``, the lower index
                first. ``None`` for a TS, for a species without a 2D graph, for a species whose ``charge`` or graph
                has a nonzero net charge, and when the resonance structures cannot be generated or do not keep the
                atom order of ``self.mol``.
        """
        if self.is_ts or self.mol is None or self.has_net_charge():
            return None
        mol_copy = self.mol.copy(deep=True)
        mol_copy.reactive = True
        structures = generate_resonance_structures_safely(mol_copy, keep_isomorphic=True, save_order=True)
        if not structures:
            return None
        ids_valid = mol_copy.atom_ids_valid()
        multiple_bonds = set()
        for structure in structures:
            if [atom.element.symbol for atom in structure.atoms] != [atom.element.symbol for atom in mol_copy.atoms] \
                    or ids_valid and [atom.id for atom in structure.atoms] != [atom.id for atom in mol_copy.atoms]:
                return None
            index_by_atom = {atom: index for index, atom in enumerate(structure.atoms, start=1)}
            for atom, index in index_by_atom.items():
                for neighbor, bond in atom.bonds.items():
                    if index < index_by_atom[neighbor] and bond.order > 1:
                        multiple_bonds.add((index, index_by_atom[neighbor]))
        return multiple_bonds

    def is_monoatomic(self) -> bool | None:
        """
        Determine whether the species is monoatomic.

        Returns:
            bool | None: Whether the species is monoatomic.
        """
        if self.mol is not None and len(self.mol.atoms):
            return len(self.mol.atoms) == 1
        if self.mol_list is not None and len(self.mol_list):
            return len(self.mol_list[0].atoms) == 1
        xyz = self.get_xyz(generate=False)
        if xyz is not None:
            return len(xyz['symbols']) == 1
        return None

    def is_diatomic(self) -> bool | None:
        """
        Determine whether the species is diatomic.

        Returns:
            bool | None: Whether the species is diatomic.
        """
        if self.mol is not None and len(self.mol.atoms):
            return len(self.mol.atoms) == 2
        if self.mol_list is not None and len(self.mol_list):
            return len(self.mol_list[0].atoms) == 2
        xyz = self.get_xyz(generate=False)
        if xyz is not None:
            return len(xyz['symbols']) == 2
        return None

    def is_isomorphic(self, other: ARCSpecies | Molecule) -> bool | None:
        """
        Determine whether the species is isomorphic with ``other``.

        Args:
            other (ARCSpecies | Molecule): An ARCSpecies, or Molecule object instance to compare isomorphism with.

        Returns:
            bool | None: Whether the species is isomorphic with ``other``.
        """
        if self.mol is None:
            return None
        if isinstance(other, ARCSpecies):
            if other.mol is None:
                return None
            other = other.mol
        other = other.copy(deep=True)
        other_aromatic = generate_aromatic_resonance_structure(mol=other, copy=False) if other.is_cyclic() else []
        other = other_aromatic[0] if len(other_aromatic) else other
        if isinstance(other, Molecule):
            if len(self.mol.atoms) != len(other.atoms):
                return False
            if self.mol_list is not None and len(self.mol_list):
                for mol_ in [self.mol] + self.mol_list:
                    if mol_.copy(deep=True).is_isomorphic(other):
                        return True
                return False
            else:
                return self.mol.copy(deep=True).is_isomorphic(other)
        raise SpeciesError(f'Can only compare isomorphism to other ARCSpecies or Molecule '
                           f'object instances, got {other} which is of type {type(other)}.')

    def generate_conformers(self,
                            n_confs: int = 10,
                            e_confs: float = 5,
                            plot_path: str = None,
                            economic_generation: bool = False,
                            ) -> None:
        """
        Generate conformers.

        Args:
            n_confs (int, optional): The max number of conformers to store in the .conformers attribute
                                     that will later be DFT'ed at the conformers_level.
            e_confs (float, optional): The energy threshold in kJ/mol above the lowest energy conformer below which all
                                       (unique) generated conformers will be stored in the .conformers attribute.
            plot_path (str, optional): A folder path in which the plot will be saved.
                                       If None, the plot will not be shown (nor saved).
            economic_generation (bool, optional): Use a scaled-down (but still n_rotors / n_heavy-dependent)
                                                  conformer count. Intended for cheap use-cases such as BDE
                                                  scissors fragments and atom-mapping fingerprints, where
                                                  full auto-scaling is wasteful.
        """
        if self.is_ts:
            return
        self.set_mol_list()
        if self.consider_all_diastereomers:
            diastereomers = None
        else:
            xyz = self.get_xyz(generate=False)
            diastereomers = [xyz] if xyz is not None else None
        lowest_confs = conformers.generate_conformers(mol_list=self.mol_list,
                                                      label=self.label,
                                                      charge=self.charge,
                                                      multiplicity=self.multiplicity,
                                                      force_field=self.force_field,
                                                      print_logs=False,
                                                      n_confs=n_confs,
                                                      e_confs=e_confs,
                                                      return_all_conformers=False,
                                                      plot_path=plot_path,
                                                      diastereomers=diastereomers,
                                                      economic_generation=economic_generation,
                                                      )
        if len(lowest_confs):
            self.sync_conformer_provenance()
            self.conformers.extend([conf['xyz'] for conf in lowest_confs])
            self.conformer_energies.extend([conf['FF energy'] for conf in lowest_confs])
            self.conformer_levels.extend([None] * len(lowest_confs))
            self.conformer_logs.extend([None] * len(lowest_confs))
            self.conformer_input_options.extend([None] * len(lowest_confs))
            self.conformer_arc_releases.extend([None] * len(lowest_confs))
            self.conformer_energy_sources.extend([self.get_force_field_energy_source(conf) for conf in lowest_confs])
        else:
            xyz = self.get_xyz(generate=False)
            if xyz is None or not xyz:
                logger.error(f'No 3D coordinates available for species {self.label}!')

    @staticmethod
    def get_force_field_energy_source(conf: dict) -> dict | None:
        """
        Get the energy source record of a generated conformer.

        Args:
            conf (dict): A conformer dictionary of ``conformers.generate_conformers``.

        Returns:
            dict | None: ``None`` for a conformer without a force field energy, and for a placeholder energy
                         (the cheat sheet, monoatomic and diatomic species) that no force field computed.
                         Otherwise the force field and backend, with a kind of ``'force_field_kcal_mol'`` only if
                         the energy unit is kcal/mol.
        """
        force_field = conf.get('force_field')
        if conf.get('FF energy') is None or force_field is None:
            return None
        kind = CONFORMER_ENERGY_KIND_FORCE_FIELD if conf.get('force_field_unit') == 'kcal/mol' else None
        return {'kind': kind, 'level': None, 'force_field': force_field}

    def sync_conformer_provenance(self):
        """
        Make ``conformer_levels``, ``conformer_logs``, ``conformer_input_options``, ``conformer_arc_releases`` and
        ``conformer_energy_sources`` the same length as ``conformers``.
        Missing entries (an older restart, or conformers added without a record) become ``None``,
        which stands for "not recorded"; entries beyond the last conformer are dropped.
        """
        n_conformers = len(self.conformers)
        for attr in ('conformer_levels', 'conformer_logs', 'conformer_input_options', 'conformer_arc_releases',
                     'conformer_energy_sources'):
            values = getattr(self, attr, None)
            values = list(values) if isinstance(values, (list, tuple)) else list()
            setattr(self, attr, (values + [None] * n_conformers)[:n_conformers])

    def reset_conformer_provenance(self):
        """
        Forget the provenance of every conformer: no optimization level, no log, no input options, no ARC release, no
        energy source.
        Call it when ``conformers`` is replaced wholesale.
        """
        self.conformer_levels = list()
        self.conformer_logs = list()
        self.conformer_input_options = list()
        self.conformer_arc_releases = list()
        self.conformer_energy_sources = list()
        self.sync_conformer_provenance()

    def record_conformer_geometry_level(self,
                                        index: int,
                                        level: Level | dict | None,
                                        log_path: str | None = None,
                                        input_options: str | None = None,
                                        arc_release: dict | None = None,
                                        ):
        """
        Record the level of the conformer optimization job that produced the geometry of a conformer,
        the log that geometry was parsed from, the options the job wrote into its input deck, and the ARC that ran it.

        Args:
            index (int): The conformer index.
            level (Level | dict, optional): The level of the job, or ``None`` if the geometry was not optimized.
            log_path (str, optional): The path of the optimization log, ``None`` if it is not known.
            input_options (str, optional): The options of the job's input deck, ``None`` if they are not known.
            arc_release (dict, optional): The version and git commit of the ARC that ran the job, ``None`` if they
                                          are not known.
        """
        self.sync_conformer_provenance()
        if 0 <= index < len(self.conformers):
            self.conformer_levels[index] = level_as_plain_dict(level)
            self.conformer_logs[index] = log_path if isinstance(log_path, str) and log_path else None
            self.conformer_input_options[index] = input_options \
                if isinstance(input_options, str) and input_options else None
            self.conformer_arc_releases[index] = arc_release

    def record_conformer_energy_source(self,
                                       index: int,
                                       kind: str | None,
                                       level: Level | dict | None = None,
                                       force_field: str | None = None,
                                       input_options: str | None = None,
                                       arc_release: dict | None = None,
                                       ):
        """
        Record where the energy of a conformer came from.

        Args:
            index (int): The conformer index.
            kind (str, optional): ``'force_field_kcal_mol'`` or ``'electronic_kj_mol'``; ``None`` if unknown.
            level (Level | dict, optional): The level of the job that computed an electronic energy.
            force_field (str, optional): The force field and backend that computed a force-field energy.
            input_options (str, optional): The options the job that computed an electronic energy wrote into its
                                           input deck, stored under ``'input_options'`` when given.
            arc_release (dict, optional): The version and git commit of the ARC that ran the job that computed an
                                          electronic energy, stored under ``'arc_release'`` when given.
        """
        self.sync_conformer_provenance()
        if 0 <= index < len(self.conformers):
            source = {'kind': kind, 'level': level_as_plain_dict(level)}
            if force_field is not None:
                source['force_field'] = force_field
            if isinstance(input_options, str) and input_options:
                source['input_options'] = input_options
            if arc_release is not None:
                source['arc_release'] = arc_release
            self.conformer_energy_sources[index] = source if kind is not None or force_field is not None else None

    def get_cheap_conformer(self):
        """
        Cheaply (limiting the number of possible conformers) get a reasonable conformer,
        this could very well not be the best (lowest energy) one.

        The 2D graph is taken from ``mol_list`` when ``mol`` is unset, which is the same fallback
        that ``is_monoatomic()``, ``is_diatomic()`` and the ``generate`` branch of ``get_xyz()``
        already make. Without it a polyatomic species holding only a ``mol_list`` raises an
        ``AttributeError`` here rather than getting a conformer.
        """
        mol = self.mol if self.mol is not None else (self.mol_list[0] if self.mol_list else None)
        if mol is None:
            logger.warning(f'Could not generate a cheap conformer for {self.label}, it has no 2D graph.')
            self.cheap_conformer = None
            return
        if self.is_monoatomic():
            self.cheap_conformer = \
                conformers.generate_monoatomic_conformer(symbol=mol.atoms[0].element.symbol)['xyz']
            self.initial_xyz = self.final_xyz = self.cheap_conformer
        elif self.is_diatomic():
            self.cheap_conformer = \
                conformers.generate_diatomic_conformer(symbol_1=mol.atoms[0].element.symbol,
                                                       symbol_2=mol.atoms[1].element.symbol,
                                                       multiplicity=self.multiplicity)['xyz']
        else:
            num_confs = min(500, max(50, len(mol.atoms) * 3))
            rd_mol = conformers.embed_rdkit(label=self.label, mol=mol, num_confs=num_confs)
            xyzs, energies = conformers.rdkit_force_field(label=self.label,
                                                          rd_mol=rd_mol,
                                                          mol=mol,
                                                          num_confs=num_confs,
                                                          force_field='MMFF94s',
                                                          )
            if energies:
                min_energy = min(energies)
                min_energy_index = energies.index(min_energy)
                self.cheap_conformer = xyzs[min_energy_index]
            elif xyzs:
                self.cheap_conformer = xyzs[0]
            else:
                logger.warning(f'Could not generate a cheap conformer for {self.label}')
                self.cheap_conformer = None

    def get_xyz(self,
                generate: bool = True,
                return_format: str = 'dict',
                ) -> dict | str | None:
        """
        Get the highest quality xyz the species has.
        If it doesn't have any 3D information, and if ``generate`` is ``True``, cheaply generate it.
        Returns ``None`` if no xyz can be retrieved nor generated.

        Args:
            generate (bool, optional): Whether to cheaply generate an FF conformer if no xyz is found.
                                       ``True`` to generate. If generate is ``False`` and the species has no xyz data,
                                       the method will return None.
            return_format (str, optional): Whether to output a 'dict' or a 'str' representation of the respective xyz.

        Return:
             dict | str | None: The xyz coordinates in the requested representation.
        """
        conf = self.conformers[0] if self.conformers else None
        xyz = self.final_xyz or self.initial_xyz or self.most_stable_conformer or conf or self.cheap_conformer
        if xyz is None:
            if self.is_ts:
                for ts_guess in self.ts_guesses:
                    if ts_guess.initial_xyz is not None:
                        xyz = ts_guess.opt_xyz or ts_guess.initial_xyz
                        return xyz
                return None
            elif generate and (self.mol is not None or self.mol_list is not None):
                self.get_cheap_conformer()
                if self.cheap_conformer is not None:
                    xyz = self.cheap_conformer
                else:
                    self.generate_conformers(n_confs=1)
                    if self.conformers is not None and len(self.conformers):
                        xyz = self.conformers[0]
        if return_format == 'str':
            xyz = xyz_to_str(xyz)
        return xyz

    def search_rotors(self) -> list[dict] | None:
        """
        Search the 2D graph for the rotors :meth:`determine_rotors` records, without recording them.

        Every localized structure in ``self.mol_list`` (``self.mol`` when there is none) is searched, and each pivot
        pair is kept once, with the rotor dictionary of the first structure it is found in.

        Returns:
            list[dict] | None: The rotor dictionaries, in the order found. ``None`` when there is no 2D graph.
        """
        mol_list = [mol for mol in self.mol_list or [self.mol] if mol is not None]
        if not mol_list:
            return None
        rotors = list()
        for mol in mol_list:
            for new_rotor in conformers.find_internal_rotors(mol.copy(deep=True)):
                if all(rotor['pivots'] != new_rotor['pivots'] for rotor in rotors):
                    rotors.append(new_rotor)
        return rotors

    def determine_rotors(self,
                         verbose: bool = False,
                         reaction: 'ARCReaction | None' = None,
                         ) -> None:
        """
        Determine possible unique rotors in the species to be treated as hindered rotors,
        taking into account all localized structures.
        The resulting rotors are saved in a ``{'pivots': [1, 3], 'top': [3, 7], 'scan': [2, 1, 3, 7]}`` format
        in ``self.rotors_dict``. Also updates ``self.number_of_rotors``.
        For a TS, rotors in the reactive ring are invalidated (see ``check_reactive_ring_rotors``),
        also when the rotors dictionary already exists.

        Args:
            verbose (bool, optional): Whether to log the rotors found.
            reaction (ARCReaction, optional): The reaction of a TS, used to find its reactive ring.
        """
        if self.rotors_dict != {}:
            # This species was marked to skip rotor scans (when ``rotors_dict`` is ``None``), or a rotors dictionary already exist.
            if self.rotors_dict is not None:
                self.check_reactive_ring_rotors(reaction=reaction)
            return
        rotors = self.search_rotors()
        if rotors is None:
            if not self.is_ts:
                logger.error(f'Could not determine rotors for {self.label} without a 2D graph structure')
        else:
            for rotor in rotors:
                self.rotors_dict[self.number_of_rotors] = rotor
                self.number_of_rotors += 1
        if verbose:
            if self.number_of_rotors == 1:
                logger.info(f'\nFound one possible rotor for {self.label}')
            elif self.number_of_rotors > 1:
                logger.info(f'\nFound {self.number_of_rotors} possible rotors for {self.label}')
            if self.number_of_rotors > 0:
                logger.info(f'Pivot list(s) for {self.label}: '
                            f'{[self.rotors_dict[i]["pivots"] for i in range(self.number_of_rotors)]}\n')
        self.initialize_directed_rotors()
        self.check_reactive_ring_rotors(reaction=reaction)

    def check_reactive_ring_rotors(self, reaction: 'ARCReaction | None' = None) -> None:
        """
        Invalidate the rotors of a TS whose pivot bond lies in a ring of the TS graph, e.g., the reactive ring of an
        intra-molecular H migration, which the TS 2D graph lacks.
        Also invalidate the rotors of a TS whose 2D graph the TS geometry contradicts: all rotors if the graph and the
        geometry are in different atom orders, and, if a graph bond was dropped (see ``conformers.get_ts_bonds``),
        each rotor whose top differs from its top in the TS bonds.
        Rotors that were not scanned yet are judged, and so are rotors that only this check invalidated (judged on an
        earlier geometry, e.g. a TS guess), which are restored if no longer invalid, and rotors with a successful
        scan (e.g., restored from a run before this check existed), which are rejected with a warning if invalid.
        Rotors with a failed scan are not judged.
        The sources used are recorded in each rotor's ``ring_check``.
        If neither the reaction nor the TS geometry is available, the rotors are kept, marked as unverified,
        and judged on the next call.

        Args:
            reaction (ARCReaction, optional): The reaction of the TS.
        """
        if not self.is_ts or not self.rotors_dict:
            return
        rotors = [rotor for rotor in self.rotors_dict.values()
                  if rotor.get('success') is None or rotor.get('success') is True
                  or (is_reactive_ring_rejection(rotor, sole_reason=True) and not rotor.get('scan_path'))]
        if not rotors:
            return
        xyz = self.get_xyz(generate=False)

        def reject(rotor: dict, reason: str, cause: str) -> None:
            """
            Invalidate a rotor by a TS rotor check, replacing an earlier verdict of these checks.

            Args:
                rotor (dict): The ``rotors_dict`` entry.
                reason (str): The invalidation reason to record.
                cause (str): Why the rotor is invalid, for the log.
            """
            if rotor.get('success') is True:
                logger.warning(f"Rejecting the hindered rotor with pivots {rotor['pivots']} of TS {self.label}, "
                               f"restored with a successful scan: {reason.strip()}")
            else:
                logger.info(f"Not considering rotor with pivots {rotor['pivots']} in TS {self.label}: {cause}.")
            invalidation_reason = '' if is_reactive_ring_rejection(rotor, sole_reason=True) \
                else rotor.get('invalidation_reason') or ''
            rotor['success'] = False
            if reason not in invalidation_reason:
                rotor['invalidation_reason'] = invalidation_reason + reason

        if conformers.is_ts_graph_out_of_order(mol=self.mol, xyz=xyz):
            logger.warning(f'The 2D graph of TS {self.label} is not in the atom order of its geometry, '
                           f'so none of its {len(rotors)} rotor(s) is scanned.')
            for rotor in rotors:
                rotor['ring_check'] = 'not run: the TS geometry is not in the atom order of the TS 2D graph'
                reject(rotor, TS_GRAPH_INVALIDATION_REASON,
                       'the TS 2D graph is not in the atom order of the TS geometry')
            return
        bonds, sources, reason, dropped = conformers.get_ts_bonds(mol=self.mol, xyz=xyz, reaction=reaction)
        if not sources:
            unjudged_rotors = [rotor for rotor in rotors if rotor.get('success') is None]
            if unjudged_rotors:
                logger.warning(f'Could not check whether {len(unjudged_rotors)} rotor(s) of TS {self.label} lie in '
                               f'its reactive ring ({reason}). They are kept as rotors, marked unverified, and will '
                               f'be checked again once a reaction or a TS geometry is available.')
            for rotor in unjudged_rotors:
                rotor['ring_check'] = f'unverified: {reason}'
            return
        if reaction is not None and 'reaction' not in sources:
            logger.warning(f'The reactive ring of TS {self.label} was found from its geometry alone, '
                           f'since its reaction could not be used: {reason}')
        dropped_bonds = [{'atoms': [i + 1, j + 1], 'distance_angstrom': round(distance, 3), 'ratio': round(ratio, 3)}
                         for i, j, distance, ratio in dropped]
        if dropped_bonds and any(rotor.get('ring_check_dropped_bonds') != dropped_bonds for rotor in rotors):
            described = ', '.join(f"{xyz['symbols'][i]}{i + 1}-{xyz['symbols'][j]}{j + 1} "
                                  f"({distance:.3f} A, {ratio:.2f} times the single bond)"
                                  for i, j, distance, ratio in dropped)
            logger.warning(f'The reactive ring check of TS {self.label} dropped 2D-graph bonds that its geometry '
                           f'contradicts: {described}')
        for rotor in rotors:
            rotor['ring_check'] = ', '.join(sources) + (f' ({reason})' if reason else '')
            rotor['ring_check_dropped_bonds'] = dropped_bonds
            nested = isinstance(rotor['pivots'][0], list)
            pivots_list = rotor['pivots'] if nested else [rotor['pivots']]
            if any(conformers.is_ring_twist(bonds=bonds, pivots=(pivots[0] - 1, pivots[1] - 1))
                   for pivots in pivots_list):
                reject(rotor, REACTIVE_RING_INVALIDATION_REASON, 'its torsion lies in the reactive ring')
                continue
            if dropped and rotor.get('top'):
                tops = rotor['top'] if nested else [rotor['top']]
                differing = list()
                for pivots, top in zip(pivots_list, tops):
                    start = (pivots[0] - 1, pivots[1] - 1) if pivots[0] in top else (pivots[1] - 1, pivots[0] - 1)
                    bond_top = conformers.get_top_from_bonds(bonds=bonds, pivots=start)
                    differing.append((top, sorted(i + 1 for i in bond_top)))
                differing = [(top, bond_top) for top, bond_top in differing if sorted(top) != bond_top]
                if differing:
                    reject(rotor, TS_GRAPH_INVALIDATION_REASON,
                           'its top in the TS 2D graph differs from its top in the TS geometry ('
                           + '; '.join(f'{sorted(top)} vs. {bond_top}' for top, bond_top in differing) + ')')
                    continue
            if rotor.get('success') is False:
                rotor['success'], rotor['invalidation_reason'] = None, ''
                logger.info(f"Considering rotor with pivots {rotor['pivots']} in TS {self.label} again: "
                            f"its torsion is no longer in a ring and its top agrees with the TS geometry.")

    def initialize_directed_rotors(self):
        """
        Initialize self.directed_rotors, correcting the input to nested lists and to torsions instead of pivots.
        Also modifies self.rotors_dict to remove respective 1D rotors dicts if appropriate and adds ND rotors dicts.
        Principally, from this point we don't really need self.directed_rotors, self.rotors_dict should have all
        relevant rotors info for the species, including directed and ND rotors.

        Raises:
            SpeciesError: If the pivots don't represent a dihedral in the species.
        """
        if self.directed_rotors:
            all_pivots = [rotor_dict['pivots'] for rotor_dict in self.rotors_dict.values()]
            directed_rotors, directed_rotors_scans = dict(), dict()
            for key, vals in self.directed_rotors.items():
                # Reformat as nested lists.
                directed_rotors[key] = list()
                for val1 in vals:
                    if len(val1) != 2 and val1 not in ['all', ['all']]:
                        raise SpeciesError(f'directed_scan pivots must be lists of length 2, got {val1}.')
                    if isinstance(val1, (tuple, list)) and isinstance(val1[0], int):
                        corrected_val = val1 if list(val1) in all_pivots else [val1[1], val1[0]]  # re-order if needed
                        directed_rotors[key].append([list(corrected_val)])
                    elif isinstance(val1, (tuple, list)) and isinstance(val1[0], (tuple, list)):
                        directed_rotors[key].append([list(val2 if list(val2) in all_pivots else [val2[1], val2[0]])
                                                     for val2 in val1])
                    elif val1 == 'all':
                        # 1st level all, add all pivots, they will be treated separately
                        for i in range(self.number_of_rotors):
                            if [self.rotors_dict[i]['pivots']] not in directed_rotors[key]:
                                directed_rotors[key].append([self.rotors_dict[i]['pivots']])
                    elif val1 == ['all']:
                        # 2nd level all, add all pivots, they will be treated together
                        directed_rotors[key].append(all_pivots)
                    elif len(val1) != 2:
                        raise SpeciesError(f'directed_scan pivots must be lists of length 2, got {val1}.')
                    elif isinstance(val1, (tuple, list)) and isinstance(val1[0], int):
                        corrected_val = val1 if list(val1) in all_pivots else [val1[1], val1[0]]
                        directed_rotors[key].append([list(corrected_val)])
                    elif isinstance(val1, (tuple, list)) and isinstance(val1[0], (tuple, list)):
                        directed_rotors[key].append([list(val2 if list(val2) in all_pivots else [val2[1], val2[0]])
                                                     for val2 in val1])
            for key, vals1 in directed_rotors.items():
                # check
                for vals2 in vals1:
                    for val in vals2:
                        if val not in all_pivots:
                            raise SpeciesError(f'The pivots {val} do not represent a rotor in species {self.label}. '
                                               f'Valid rotor pivots are: {all_pivots}\n\n'
                                               f'Species coordinates:\n{xyz_to_str(self.get_xyz())}')
            # Modify self.rotors_dict to remove respective 1D rotors dicts and add ND rotors dicts.
            rotor_indices_to_del = list()
            for key, vals in directed_rotors.items():
                # An independent loop, so 1D *directed* scans won't be deleted (treated above).
                for pivots_list in vals:
                    new_rotor = {'pivots': pivots_list,  # 1-indexed
                                 'top': list(),  # 1-indexed
                                 'scan': list(),  # 1-indexed
                                 'torsion': list(),  # 0-indexed
                                 'number_of_running_jobs': 0,
                                 'success': None,
                                 'invalidation_reason': '',
                                 'times_dihedral_set': 0,
                                 'trsh_counter': 0,
                                 'trsh_methods': list(),
                                 'scan_path': '',
                                 'scan_software': '',
                                 'directed_scan_type': key,
                                 'directed_scan': dict(),
                                 'dimensions': 0,
                                 'original_dihedrals': list(),
                                 'cont_indices': list(),
                                 }
                    for pivots in pivots_list:
                        for index, rotor_dict in self.rotors_dict.items():
                            if rotor_dict['pivots'] == pivots:
                                new_rotor['top'].append(rotor_dict['top'])
                                new_rotor['scan'].append(rotor_dict['scan'])
                                new_rotor['torsion'].append(rotor_dict['torsion'])
                                new_rotor['dimensions'] += 1
                                if rotor_dict['directed_scan_type'] == 'ess' and index not in rotor_indices_to_del:
                                    # Remove this rotor dict, an ND one will be created instead.
                                    rotor_indices_to_del.append(index)
                                break
                    if new_rotor['dimensions'] != 1:
                        pass  # Todo: consolidate top
                    self.rotors_dict[max(list(self.rotors_dict.keys())) + 1] = new_rotor
            for i in set(rotor_indices_to_del):
                del self.rotors_dict[i]

            # Renumber the keys so iterative looping will make sense.
            new_rotors_dict = dict()
            for i, rotor_dict in enumerate(list(self.rotors_dict.values())):
                new_rotors_dict[i] = rotor_dict
            self.rotors_dict = new_rotors_dict
            self.number_of_rotors = i + 1

            # Replace pivots with four-atom scans.
            for key, vals in directed_rotors.items():
                directed_rotors_scans[key] = list()
                for pivots_list in vals:
                    for rotors_dict in self.rotors_dict.values():
                        if rotors_dict['pivots'] == pivots_list:
                            directed_rotors_scans[key].append(rotors_dict['scan'])
                            break
            self.directed_rotors = directed_rotors_scans

    def set_dihedral(self,
                     scan: list,
                     index: int = 1,
                     deg_increment: float | None = None,
                     deg_abs: float | None = None,
                     count: bool = True,
                     xyz: dict | None = None,
                     chk_rotor_list: bool = True):
        """
        Set the dihedral angle value of the torsion ``scan``.
        Either increment by a given value or set to an absolute value.
        All bonded atoms are rotated as groups. The result is saved to ``self.initial_xyz``.

        Args:
            scan (list): The atom indices representing the dihedral.
            index (int, optional): Whether the atom indices are 1-indexed (pass ``1``) or 0-indexed (pass ``0``).
            deg_increment (float, optional): The dihedral angle increment in degrees.
            deg_abs (float, optional): The absolute desired dihedral angle in degrees.
            count (bool, optional): Whether to increment the rotor's times_dihedral_set parameter. `True` to increment.
            xyz (dict, optional): An alternative xyz to use instead of self.final_xyz.
            chk_rotor_list (bool, optional): Whether to check if the changing dihedral is in the rotor list.

        Raises:
            InputError: If both ``deg_increment`` and ``deg_abs`` are None.
            RotorError: If the rotor could not be identified based on the pivots.
            TypeError: If ``deg_increment`` or ``deg_abs`` are of wrong type.
        """
        if deg_increment is None and deg_abs is None:
            raise InputError('Either deg_increment or deg_abs must be specified.')
        if deg_increment is not None and not isinstance(deg_increment, (int, float)):
            raise TypeError(f'deg_increment must be a float, got {deg_increment} which is a {type(deg_increment)}')
        if deg_abs is not None and not isinstance(deg_abs, (int, float)):
            raise TypeError(f'deg_abs must be a float, got {deg_abs} which is a {type(deg_abs)}')
        pivots = scan[1:3]
        torsion = convert_list_index_0_to_1(scan, direction=-1) if index else scan
        rotor = None
        xyz = xyz or self.final_xyz
        if xyz is None:
            raise ValueError('Cannot set dihedral without xyz')
        if deg_increment is not None:
            deg_abs = calculate_dihedral_angle(coords=xyz, torsion=torsion) + deg_increment
        if is_angle_linear(calculate_angle(coords=xyz, atoms=torsion[:3], index=0)) \
                or is_angle_linear(calculate_angle(coords=xyz, atoms=torsion[1:], index=0)):
            logger.debug(f'Cannot change a dihedral that contains a linear segment. Got torsion:{torsion}, xyz:\n{xyz}')
            return None
        mol = self.mol
        if mol is None:
            mol = perceive_molecule_from_xyz(xyz=xyz,
                                             charge=self.charge,
                                             multiplicity=self.multiplicity,
                                             n_radicals=self.number_of_radicals,
                                             n_fragments=self.get_n_fragments(),
                                             is_ts=self.is_ts,
                                             )
        if chk_rotor_list:
            for rotor in self.rotors_dict.values():
                if rotor['pivots'] == pivots:
                    break
            if rotor is None:
                raise RotorError(f'Could not identify rotor based of pivots {pivots}:\n{list(self.rotors_dict.values())}')
            if count:
                if rotor['times_dihedral_set'] >= 10:
                    logger.info('\n\n')
                    for i, rotor in self.rotors_dict.items():
                        logger.error(f'Rotor {i} with pivots {rotor["pivots"]} was set '
                                     f'{rotor["times_dihedral_set"]} times')
                    rotor['success'] = False
                    rotor['invalidation_reason'] = f'rotor set too many ({rotor["times_dihedral_set"]}) times'
                    return
                rotor['times_dihedral_set'] += 1
        if deg_increment == 0 and deg_abs is None:
            logger.warning(f'set_dihedral was called with zero increment for {self.label} with pivots {pivots}')
        else:
            new_xyz = modify_coords(coords=xyz,
                                    indices=torsion,
                                    new_value=deg_abs,
                                    modification_type='groups',
                                    mol=mol,
                                    )
            self.initial_xyz = new_xyz

    def reconcile_mol_multiplicity(self):
        """
        Reconcile the ``.mol`` graph with a user-provided ``self.multiplicity`` that is lower than
        the spin state perceived from a spin-agnostic descriptor (SMILES or InChI), by pairing
        two radical electrons that sit on the *same* atom into a lone pair.

        SMILES and InChI do not encode electron spin, so RMG perceives a default spin state
        (e.g. ``[CH2]`` is perceived as triplet methylene, with two radicals on the carbon). When
        the user requests a lower multiplicity (e.g. the singlet carbene), those same-atom radicals
        are the ones meant to pair into a lone pair.

        This deliberately handles ONLY same-atom pairing. Radicals on *different* atoms that are
        overall spin-paired form an open-shell singlet (e.g. a singlet biradical) — a valid state
        that must NOT be collapsed; such species are declared with ``number_of_radicals`` and are
        filtered out before this method is called. If the requested multiplicity cannot be reached
        purely by same-atom pairing, the molecule is left untouched (the caller keeps the perceived
        structure, i.e. the pre-existing behavior).
        """
        perceived_multiplicity = self.mol.multiplicity
        needed_pairs = (self.mol.get_radical_count() - (self.multiplicity - 1)) / 2
        if needed_pairs <= 0 or needed_pairs != int(needed_pairs):
            return
        needed_pairs = int(needed_pairs)
        available_pairs = sum(atom.radical_electrons // 2 for atom in self.mol.atoms)
        if available_pairs < needed_pairs:
            return
        for atom in sorted(self.mol.atoms, key=lambda a: a.radical_electrons, reverse=True):
            while needed_pairs and atom.radical_electrons >= 2:
                atom.decrement_radical()
                atom.decrement_radical()
                atom.increment_lone_pairs()
                needed_pairs -= 1
        self.mol.multiplicity = self.multiplicity
        self.mol.update(log_species=False, raise_atomtype_exception=False, sort_atoms=False)
        if all(atom.id == -1 for atom in self.mol.atoms):
            self.mol.assign_atom_ids()
        resonance = generate_resonance_structures_safely(self.mol.copy(deep=True), save_order=True)
        if resonance and resonance[0].multiplicity == self.multiplicity:
            self.mol = resonance[0]
        logger.info(f'Reconciled species {self.label!r} to the requested multiplicity '
                    f'{self.multiplicity} (its SMILES/InChI was perceived as multiplicity '
                    f'{perceived_multiplicity}).')

    def determine_multiplicity(self,
                               smiles: str,
                               adjlist: str,
                               mol: Molecule | None,
                               ):
        """
        Determine the spin multiplicity of the species.

        Args:
            smiles (str): The SMILES descriptor .
            adjlist (str): The adjacency list descriptor.
            mol (Molecule): The respective RMG Molecule object.
        """
        if self.charge == 0 and not self.is_ts:
            self.determine_multiplicity_from_descriptors(smiles=smiles, adjlist=adjlist, mol=mol)
        if self.multiplicity is None or self.multiplicity < 1:
            self.determine_multiplicity_from_xyz()
        if self.multiplicity is None and not self.is_ts:
            raise SpeciesError(f'Could not determine multiplicity for species {self.label}')

    def determine_multiplicity_from_descriptors(self,
                                                smiles: str,
                                                adjlist: str,
                                                mol: Molecule | None):
        """
        Determine the spin multiplicity of the species from the chemical descriptors.

        Args:
            smiles (str): The SMILES descriptor .
            adjlist (str): The adjacency list descriptor.
            mol (Molecule): The respective RMG Molecule object.
        """
        if mol is not None and mol.multiplicity >= 1:
            self.multiplicity = mol.multiplicity
        elif adjlist:
            mol = Molecule().from_adjacency_list(adjlist,
                                                 raise_atomtype_exception=False,
                                                 raise_charge_exception=False,
                                                 )
            self.multiplicity = mol.multiplicity
        elif self.mol is not None and self.mol.multiplicity >= 1:
            self.multiplicity = self.mol.multiplicity
        elif smiles:
            mol = Molecule(smiles=smiles)
            self.multiplicity = mol.multiplicity

    def determine_multiplicity_from_xyz(self):
        """
        Determine the spin multiplicity of the species from the xyz.

        Counts electrons from the coordinates only, not from ``self.mol``.
        """
        xyz = self.get_xyz()
        if xyz is None or not xyz.get('symbols'):
            return
        electrons = count_electrons(symbols=xyz['symbols'], charge=self.charge or 0, label=self.label)
        if electrons % 2 == 1:
            self.multiplicity = 2
            logger.debug(f'\nMultiplicity not specified for {self.label}, assuming a value of 2')
        else:
            self.multiplicity = 1
            logger.debug(f'\nMultiplicity not specified for {self.label}, assuming a value of 1')

    def get_number_of_electrons(self) -> int | None:
        """
        Count the number of electrons of the species.

        Follows the convention of :func:`arc.common.count_electrons`. The composition is taken from
        ``self.mol`` if available, otherwise from the coordinates. No conformer is generated.

        Returns:
            Optional[int]: The number of electrons, or ``None`` if the composition
                           is not yet known (no Molecule and no xyz at this point).

        Raises:
            SpeciesError: If an xyz is present but contains an unrecognized atom symbol
                          (a genuinely invalid composition, e.g. a typo'd element).
        """
        charge = self.charge or 0
        if self.mol is not None:
            return sum(atom.element.number for atom in self.mol.atoms) - charge
        xyz = self.get_xyz(generate=False)
        if xyz and xyz.get('symbols'):
            return count_electrons(symbols=xyz['symbols'], charge=charge, label=self.label)
        return None

    def has_single_electron(self) -> bool:
        """
        Determine whether the species has exactly one electron, e.g., H, D, T, He+, H2+.

        Follows :meth:`get_number_of_electrons`, so the net charge is accounted for (H- has two electrons)
        and a species whose composition is not yet known has no single electron.

        Returns:
            bool: Whether the species has a single electron.
        """
        return self.get_number_of_electrons() == 1

    def check_multiplicity_parity(self, n_electrons: int | None = None):
        """
        Verify that the requested spin multiplicity is consistent with the electron count.

        Uses :func:`arc.common.is_multiplicity_parity_valid`. Does nothing when the multiplicity,
        the charge, or the electron count is not yet known.

        Args:
            n_electrons (int | None, optional): The number of electrons to use if the species has no atoms yet.

        Raises:
            SpeciesError: If the requested multiplicity is inconsistent with the electron count.
        """
        if self.multiplicity is None or self.charge is None:
            return
        own_n_electrons = self.get_number_of_electrons()
        n_electrons = n_electrons if own_n_electrons is None else own_n_electrons
        if n_electrons is None or is_multiplicity_parity_valid(n_electrons=n_electrons, multiplicity=self.multiplicity):
            return
        valid = [m for m in (self.multiplicity - 1, self.multiplicity + 1) if m >= 1]
        parity_word = 'odd' if n_electrons % 2 == 0 else 'even'
        count_phrase = f'has {n_electrons} electrons' if not self.charge else \
            f'has {n_electrons} electrons ({n_electrons + self.charge} in its neutral composition, ' \
            f'at a net charge of {self.charge})'
        raise SpeciesError(f'Impossible multiplicity for species {self.label}: the species {count_phrase}, '
                           f'which requires an {parity_word} multiplicity, but a multiplicity of '
                           f'{self.multiplicity} was requested. The nearest valid multiplicities are {valid}. '
                           f'Check the multiplicity (2S+1), the charge, and the composition of this species.')

    def get_way_to_clear_results(self) -> str:
        """Get the part of an error text that says how to clear the results of this TS"""
        return f"remove {self.label} from 'output' and 'running_jobs' in the restart file, and write its entry " \
               f"under 'species' there again as in the input file, with its 'xyz', or remove that entry too if " \
               f"the input file has none for {self.label}."

    def check_edited_state(self):
        """
        Check that no value that ARC took for this TS was edited in the restart file. Only for a TS with results.

        Raises:
            SpeciesError: If the charge or the multiplicity was edited.
        """
        if self.edited_state:
            old_state = ' and '.join(f'a {name} of {value}' for name, value in self.edited_state.items())
            new_state = ' and '.join(f'a {name} of {getattr(self, name)}' for name in self.edited_state)
            raise SpeciesError(f'{self.label} has results at {old_state}, but the restart file now gives it '
                               f'{new_state}. If the old state is right, put {old_state} back there. If the new one '
                               f'is right, clear the results: {self.get_way_to_clear_results()}')

    def take_state_of_reaction(self, charge: int | None, multiplicity: int | None, rxn_label: str,
                               n_electrons: int | None = None, has_results: bool = False):
        """
        Give this TS the charge and multiplicity of its reaction where the user did not state them.

        Args:
            charge (int | None): The reaction charge.
            multiplicity (int | None): The reaction multiplicity.
            rxn_label (str): The reaction label.
            n_electrons (int | None, optional): The number of electrons of the reactants, used if this TS has no atoms.
            has_results (bool, optional): Whether jobs of this TS have run, so that its state may not change.

        Raises:
            SpeciesError: If a stated charge differs, if another reaction gave this TS a different charge or
                          multiplicity, if the state of a TS with results would change, or if the multiplicity
                          does not fit the electron count.
        """
        given = {name: value for name, value in (('charge', charge), ('multiplicity', multiplicity))
                 if value is not None and name in self.deduced_state}
        for name, value in given.items():
            if name in self.state_sources and getattr(self, name) != value:
                raise SpeciesError(f'{self.label} is the TS of two reactions of a different {name}: '
                                   f'{self.state_sources[name]} has a {name} of {getattr(self, name)}, and '
                                   f'{rxn_label} has a {name} of {value}. Give each reaction a TS of its own, '
                                   f'by its ts_label.')
        old_state = f'charge {self.charge}, multiplicity {self.multiplicity}'
        new_state = f"charge {given.get('charge', self.charge)}, " \
                    f"multiplicity {given.get('multiplicity', self.multiplicity)}"
        if has_results and new_state != old_state:
            raise SpeciesError(f'{self.label} has results at {old_state}, but its reaction {rxn_label} gives it '
                               f'{new_state}. If the old state is right, correct the charge or the multiplicity of '
                               f'the reaction and of its species. If the new one is right, clear the results: '
                               f'{self.get_way_to_clear_results()}')
        self.state_sources = {**dict.fromkeys(given, rxn_label), **self.state_sources}
        if charge is not None and 'charge' in self.deduced_state:
            self.charge = charge
        elif charge is not None and self.charge != charge:
            raise SpeciesError(f'{self.label} was given a charge of {self.charge}, but its reaction {rxn_label} has a '
                               f'charge of {charge}. Correct the charge of {self.label} or of the reaction species.')
        if multiplicity is not None and 'multiplicity' in self.deduced_state:
            self.multiplicity = multiplicity
        elif multiplicity is not None and self.multiplicity != multiplicity:
            logger.warning(f'{self.label} was given a multiplicity of {self.multiplicity}, but its reaction '
                           f'{rxn_label} has a multiplicity of {multiplicity}. ARC uses the given {self.multiplicity}.')
        if new_state != old_state:
            logger.info(f'{self.label} takes the state of its reaction {rxn_label}: {new_state} (was {old_state}).')
        try:
            self.check_multiplicity_parity(n_electrons=n_electrons)
        except SpeciesError as e:
            if 'multiplicity' in self.deduced_state and 'multiplicity' not in self.state_sources:
                raise SpeciesError(f'The multiplicity of the reaction {rxn_label} cannot be determined, and the value '
                                   f'of {self.multiplicity} that ARC worked out from the coordinates of its TS '
                                   f'{self.label} does not fit a charge of {self.charge}. Give the multiplicity of '
                                   f'{self.label} or of the reaction.') from None
            raise SpeciesError(f"{e} Correct the 'charge' or the 'multiplicity' of {self.label} in the input or "
                               f"restart file (with no 'charge' there, it takes that of its reaction), and if "
                               f"{self.label} has run already, clear its results, which belong to another charge or "
                               f"multiplicity: {self.get_way_to_clear_results()}") from e

    def make_ts_report(self):
        """A helper function to write content into the .ts_report attribute"""
        self.ts_report = ''
        if self.chosen_ts_method is not None:
            self.ts_report += f'\nTS method summary for {self.label}'
            if self.rxn_label is not None:
                self.ts_report += f' in {self.rxn_label}'
            self.ts_report += ':\n'
            if self.successful_methods:
                self.ts_report += 'Methods that successfully generated a TS guess:\n'
                for successful_method in self.successful_methods:
                    self.ts_report += successful_method + ','
            if self.unsuccessful_methods:
                self.ts_report += '\nMethods that were unsuccessfully in generating a TS guess:\n'
                for unsuccessful_method in self.unsuccessful_methods:
                    self.ts_report += unsuccessful_method + ','
            if self.skipped_methods:
                self.ts_report += '\nMethods skipped because their engine is not available:\n'
                self.ts_report += ', '.join(f'{method} ({cause})' for method, cause in self.skipped_methods.items())
            if not self.ts_guesses_exhausted:
                self.ts_report += f'\nThe method that generated the best TS guess and its output used for the ' \
                                  f'optimization: {self.chosen_ts_method}\n'

    def next_ts_guess_index(self) -> int:
        """
        Get the next available ``TSGuess.index`` identity for this species.

        The returned index is one greater than the largest index in use by this species, counting
        both the indices its TS guesses hold and the indices recorded in their ``cluster`` lists,
        so an identity is never reused. It is deliberately not the length of the ``ts_guesses``
        list: ``cluster_tsgs()`` shrinks that list while the surviving guesses retain their
        original indices and record the indices they absorbed, so a length-based identity would
        collide with an index that is still spoken for.

        Returns:
            int: The next available TSGuess index.
        """
        used = [tsg.index for tsg in self.ts_guesses if tsg.index is not None]
        used += [index for tsg in self.ts_guesses for index in (tsg.cluster or []) if index is not None]
        return max(used, default=-1) + 1

    def append_ts_guess(self, tsg: 'TSGuess') -> 'TSGuess':
        """
        Append a TS guess to this species, assigning it a unique identity.

        ``tsg.index`` is set from ``next_ts_guess_index()`` whenever it is missing or already taken
        by another guess of this species, so that a caller cannot give two guesses the same
        identity. An index that is free is left as it is.

        Args:
            tsg (TSGuess): The TS guess to append.

        Returns:
            TSGuess: The appended TS guess.
        """
        if tsg.index is None or any(guess.index == tsg.index for guess in self.ts_guesses):
            tsg.index = self.next_ts_guess_index()
        self.ts_guesses.append(tsg)
        return tsg

    def renumber_ambiguous_ts_guesses(self) -> None:
        """
        Assign fresh identities to TS guesses whose ``index`` is missing or duplicated.

        A restart file written before TSGuess identities were allocated uniquely may hold guesses
        that share an index or that have none, which makes a lookup by identity ambiguous. Only the
        ambiguous guesses are re-indexed, so references to unambiguous identities remain valid.

        A contested index is kept by the successful guess that holds it, because ``chosen_ts`` and
        ``chosen_ts_list`` can only ever refer to a successful guess. An index contested by a single
        successful guess is therefore resolved without touching either attribute. Only an index held
        by several successful guesses stays ambiguous, and there ``chosen_ts`` is reset so that a TS
        conformer is selected again rather than paired arbitrarily, and the index is dropped from
        ``chosen_ts_list`` so that neither holder is barred from being selected.
        """
        if not self.is_ts or not len(self.ts_guesses):
            return None
        holders = dict()
        for tsg in self.ts_guesses:
            if tsg.index is not None:
                holders.setdefault(tsg.index, list()).append(tsg)
        ambiguous, unresolved = list(), list()
        for index, guesses in holders.items():
            if len(guesses) == 1:
                continue
            successful = [tsg for tsg in guesses if tsg.success]
            keeper = successful[0] if successful else guesses[0]
            ambiguous.extend(tsg for tsg in guesses if tsg is not keeper)
            if len(successful) > 1:
                unresolved.append(index)
        ambiguous.extend(tsg for tsg in self.ts_guesses if tsg.index is None)
        if not ambiguous:
            return None
        for tsg in ambiguous:
            tsg.index = self.next_ts_guess_index()
        logger.warning(f'{len(ambiguous)} TS guess(es) of {self.label} had a missing or a duplicated index '
                       f'(duplicated indices: {sorted(index for index, g in holders.items() if len(g) > 1)}), '
                       f'and were re-indexed to keep TS guess identities unique.')
        if not unresolved:
            return None
        if self.chosen_ts in unresolved:
            logger.warning(f'The chosen TS guess index {self.chosen_ts} of {self.label} was held by several '
                           f'successful guesses, a TS conformer will be selected again.')
            self.chosen_ts = None
        if any(index in unresolved for index in self.chosen_ts_list):
            self.chosen_ts_list = [index for index in self.chosen_ts_list if index not in unresolved]

    def cluster_tsgs(self):
        """
        Cluster near-duplicate TSGuesses, keeping one representative per cluster.

        The representative of each cluster is its lowest-``index`` member, and the guesses are
        traversed in ascending ``index`` order, so both the cluster memberships and the surviving
        representative are independent of the order in which the guesses were appended to
        ``self.ts_guesses``. This matters because the representative's geometry is what gets
        optimized downstream: with the previous first-seen rule, TS-search jobs completing in a
        different queue order could hand a different geometry to the optimizer for the very same
        input. ``index`` is used rather than energy because most guesses still have
        ``energy is None`` at clustering time.

        Guesses with no ``index`` (``None``) sort last and keep their relative order.
        Surviving guesses are NOT renumbered: their indices are provenance, so the resulting
        index sequence may have gaps.

        This method is called repeatedly as queue TS-search jobs report back, so a survivor's
        ``cluster`` list accumulates across passes instead of being reset to the survivor's own
        index each time -- otherwise every pass would discard the indices absorbed by the previous
        ones.
        """
        if not self.is_ts or not len(self.ts_guesses):
            return None
        ordered_tsgs = sorted(self.ts_guesses,
                              key=lambda tsg: (tsg.index is None, tsg.index if tsg.index is not None else 0))
        cluster_tsgs = list()
        for tsg in ordered_tsgs:
            for cluster_tsg in cluster_tsgs:
                if cluster_tsg.almost_equal_tsgs(tsg):
                    logger.debug(f"Similar TSGuesses found: {tsg.index} is similar to {cluster_tsg.index}")
                    for index in (tsg.cluster if tsg.cluster else [tsg.index]):
                        if index not in cluster_tsg.cluster:
                            cluster_tsg.cluster.append(index)
                    cluster_tsg.method_sources = TSGuess._normalize_method_sources(
                        (cluster_tsg.method_sources or []) + (tsg.method_sources or [])
                    )
                    if getattr(cluster_tsg, 'method_source_paths', None) is None:
                        cluster_tsg.method_source_paths = dict()
                    for source_tsg in (cluster_tsg, tsg):
                        for source, source_log in (
                            getattr(source_tsg, 'method_source_paths', None) or {}
                        ).items():
                            cluster_tsg.method_source_paths.setdefault(source, source_log)
                        source_method = getattr(source_tsg, 'method', None)
                        source_log = getattr(source_tsg, 'log_path', None)
                        if source_method and source_log:
                            cluster_tsg.method_source_paths.setdefault(source_method, source_log)
                    break
            else:
                if not tsg.cluster:
                    tsg.cluster = [tsg.index]
                elif tsg.index not in tsg.cluster:
                    tsg.cluster.append(tsg.index)
                cluster_tsgs.append(tsg)
        n_before = len(self.ts_guesses)
        self.ts_guesses = cluster_tsgs
        if len(cluster_tsgs) < n_before:
            absorbed = {tsg.index: sorted(index for index in (tsg.cluster or list())
                                          if index is not None and index != tsg.index)
                        for tsg in cluster_tsgs}
            absorbed_str = ', '.join(f'{", ".join(str(index) for index in indices)} into {kept}'
                                     for kept, indices in absorbed.items() if indices)
            logger.info(f'Clustered {n_before} TS guesses for {self.label} '
                        f'into {len(cluster_tsgs)} unique conformers'
                        f'{f" (absorbed duplicates: {absorbed_str})" if absorbed_str else ""}. '
                        f'Surviving guesses keep their original indices, so the numbering may have gaps.')

    def process_completed_tsg_queue_jobs(self, path: str, method: str = 'orca_neb'):
        """
        Process the output of a TS guess job that ran in the queue, and add the resulting TS guesses.

        A ``.yml``/``.yaml`` file holds a list of TSGuess dictionaries; each guess with a usable
        geometry is added. A ``.log`` file from an adapter other than ``orca_neb`` gives a guess from its
        last geometry. For an ORCA NEB-TS (``orca_neb``) ``.log`` file, if the NEB did not converge, a
        failed, coordinate-less ``orca_neb`` guess is added with the cause in ``errors``. After NEB
        convergence the last complete climbing-image or TS optimization geometry is retained as a
        successful guess, including an interrupted TS optimization. For any ``.log`` file, if no usable
        geometry exists, a failed, coordinate-less guess is added with the cause in ``errors``. The
        guesses are then clustered.

        Args:
            path (str): The path to the output file.
            method (str): The TS-search adapter that produced the output (e.g. ``'orca_neb'``,
                          ``'qst2'``). Used to correctly attribute the resulting TS guess; several
                          queue adapters emit a ``.log`` so this must not be hard-coded.
        """
        if not isinstance(path, str) or not os.path.isfile(path):
            return None
        if path.endswith('.log'):
            if method == 'orca_neb':
                failure = parse_neb_ts_failure(path)
                if parse_neb_ts_failure(path, require_finished=False) is not None:
                    tsg = TSGuess(method=method, success=False, log_path=path)
                    tsg.errors = failure
                    self.append_ts_guess(tsg)
                    logger.warning(f'The orca_neb TS-guess job at {path} is a failed guess: {failure}')
                    self.cluster_tsgs()
                    return None
                xyz = parse_neb_ts_geometry(path)
            else:
                failure, xyz = None, parse_geometry(path)
            usable = xyz is not None and not colliding_atoms(xyz)
            tsg = TSGuess(method=method,
                          success=usable,
                          xyz=xyz if usable else None,
                          log_path=path,
                          )
            tsg.errors = failure or ''
            if not usable:
                tsg.errors += ('; ' if tsg.errors else '') + 'no usable post-convergence geometry'
                logger.warning(f"The queue TS-guess job at {path} produced no usable geometry; "
                               f"marking this '{tsg.method}' guess as failed.")
            self.append_ts_guess(tsg)
        elif path.endswith('.yml') or path.endswith('.yaml'):
            yml_path = path
            tsg_list = read_yaml_file(yml_path)
            if not isinstance(tsg_list, list) or not all(isinstance(tsg, dict) for tsg in tsg_list):
                return None
            tsgs = [TSGuess(ts_dict=tsg_dict) for tsg_dict in tsg_list]
            for tsg in tsgs:
                if tsg.initial_xyz is not None and not colliding_atoms(tsg.initial_xyz):
                    self.append_ts_guess(tsg)
        self.cluster_tsgs()

    def mol_from_xyz(self,
                     xyz: dict | None = None,
                     get_cheap: bool = False,
                     strict: bool = True,
                     ) -> None:
        """
        Make sure atom order in self.mol corresponds to xyz.
        Important for TS searches and for identifying rotor indices.
        This works by generating a molecule from xyz and using the
        2D structure to confirm that the perceived molecule is correct.
        For TSs, the perceived molecule is accepted without enforcing
        2D-graph isomorphism, since TS connectivity is not strictly defined.
        For other species, the connectivity perceived from xyz must match the species' own 2D graph, otherwise a
        ``SpeciesError`` is raised. Differing bond orders or charge placement are tolerated.
        Bonds the perception adds between different user-declared ``fragments`` are not counted as connectivity.
        If ``keep_mol`` is set, the atoms of the 2D graph are reordered to follow xyz.
        If ``xyz`` is not given, the species xyz attribute will be used.
        When ``strict`` is False (ARC's own saved state), a connectivity mismatch logs a warning
        and leaves ``self.mol`` unchanged and unordered instead of raising.

        Args:
            xyz (dict, optional): Alternative coordinates to use.
            get_cheap (bool, optional): Whether to generate conformers if the species has no xyz data.
            strict (bool, optional): Whether a connectivity mismatch raises a ``SpeciesError``.
        """
        if xyz is None:
            xyz = self.get_xyz(generate=get_cheap, return_format='dict')
        if xyz is None:
            return None

        if self.mol is not None:
            if len(self.mol.atoms) != len(xyz['symbols']):
                raise SpeciesError(f'The number of atoms in the molecule and in the coordinates of {self.label} is different.'
                                   f'\nGot:\n{self.mol.copy(deep=True).to_adjacency_list()}\nand:\n{xyz}')
            # Use the mol's radical count as a perception hint only when
            # the user didn't specify n_radicals AND the mol's multiplicity
            # matches the species multiplicity (avoids e.g., forcing triplet
            # perception on a user-specified singlet O atom).
            _n_rad_for_perception = self.number_of_radicals
            if _n_rad_for_perception is None and self.multiplicity is not None:
                _mol_n_rad = sum(a.radical_electrons for a in self.mol.atoms)
                if _mol_n_rad and self.mol.multiplicity == self.multiplicity:
                    _n_rad_for_perception = _mol_n_rad
            perceived_mol = perceive_molecule_from_xyz(xyz,
                                                       charge=self.charge,
                                                       multiplicity=self.multiplicity,
                                                       n_radicals=_n_rad_for_perception,
                                                       n_fragments=self.get_n_fragments(),
                                                       is_ts=self.is_ts,
                                                       )
            if perceived_mol is not None:
                if self.is_ts:
                    if not self.keep_mol:
                        self.mol = perceived_mol
                else:
                    comparison_mol = self._without_interfragment_bonds(perceived_mol)
                    same_bond_orders = check_isomorphism(self.mol, comparison_mol)
                    same_connectivity = same_bond_orders or check_isomorphism(self.mol,
                                                                              comparison_mol,
                                                                              convert_to_single_bonds=True)
                    if not same_connectivity:
                        message = (f'The xyz given for {self.label} does not match its 2D graph. The graph is '
                                   f'{self.mol.copy(deep=True).to_smiles()}, but the coordinates correspond to '
                                   f'{perceived_mol.copy(deep=True).to_smiles()}.\n'
                                   f'Got xyz:\n{xyz}\n\nand graph:\n'
                                   f'{self.mol.copy(deep=True).to_adjacency_list()}\n\nperceived from xyz:\n'
                                   f'{perceived_mol.copy(deep=True).to_adjacency_list()}')
                        if strict:
                            raise SpeciesError(message)
                        logger.warning(f'{message}\n\nKeeping the 2D graph of {self.label} unchanged.')
                        return None
                    if not same_bond_orders:
                        logger.warning(f'The xyz of {self.label} has the connectivity of its 2D graph '
                                       f'{self.mol.copy(deep=True).to_smiles()} but a different bond order or charge '
                                       f'assignment: {perceived_mol.copy(deep=True).to_smiles()}.')
                    if self.keep_mol:
                        try:
                            order_atoms(ref_mol=perceived_mol, mol=self.mol)
                        except SanitizationError as e:
                            raise SpeciesError(f'Could not order the atoms of {self.label} '
                                               f'({self.mol.copy(deep=True).to_smiles()}) by its xyz: {e}') from e
                    else:
                        if is_mol_valid(perceived_mol, charge=self.charge, multiplicity=self.multiplicity, n_radicals=self.number_of_radicals):
                            self.mol = perceived_mol
                        else:
                            try:
                                order_atoms(ref_mol=perceived_mol, mol=self.mol)
                            except SanitizationError:
                                self.mol = perceived_mol
        else:
            perceived_mol = perceive_molecule_from_xyz(xyz,
                                                       charge=self.charge,
                                                       multiplicity=self.multiplicity,
                                                       n_radicals=self.number_of_radicals,
                                                       n_fragments=self.get_n_fragments(),
                                                       is_ts=self.is_ts,
                                                       )
            if perceived_mol is None and self.is_ts:
                perceived_mol = perceive_molecule_from_xyz(xyz,
                                                           charge=self.charge,
                                                           multiplicity=self.multiplicity,
                                                           n_radicals=self.number_of_radicals,
                                                           n_fragments=2,
                                                           is_ts=True,
                                                           )
            if perceived_mol is not None:
                self.mol = perceived_mol
            else:
                logger.warning(f'Could not perceive a 2D graph from the geometry of species {self.label}. '
                               f'Downstream checks which re-perceive the connectivity from the coordinates '
                               f'may still succeed.')

    def _without_interfragment_bonds(self, mol: Molecule) -> Molecule:
        """
        Get a copy of a molecule, whose atoms follow the xyz order, without the bonds
        that join atoms of different user-declared fragments.
        Returns the molecule itself if no fragments were declared.

        Args:
            mol (Molecule): The molecule perceived from xyz.

        Returns:
            Molecule: The molecule to compare against the species' own 2D graph.
        """
        if not self.fragments or len(self.fragments) < 2:
            return mol
        fragment_of = {index: i for i, fragment in enumerate(self.fragments) for index in fragment}
        mol = mol.copy(deep=True)
        for atom_1, atom_2 in [(bond.atom1, bond.atom2) for bond in mol.get_all_edges()
                               if bond.atom1 is not bond.atom2]:
            if fragment_of.get(mol.atoms.index(atom_1)) != fragment_of.get(mol.atoms.index(atom_2)):
                mol.remove_bond(mol.get_bond(atom_1, atom_2))
        return mol

    def process_xyz(self, xyz_list: list | str | dict):
        """
        Process the user's input and add either to the .conformers attribute or to .ts_guesses.

        For a TS, each user guess is given an explicit ``TSGuess.index`` allocated by
        ``next_ts_guess_index()``. ``TSGuess.index`` is the guess's stable identity: it is what
        ``cluster_tsgs()`` orders by, what ``ARCSpecies.chosen_ts`` / ``chosen_ts_list`` refer to,
        and what keys the TS guess report. Leaving it ``None`` (the ``TSGuess`` default) makes a
        user guess unselectable as the chosen TS.

        Args:
            xyz_list (list, str, dict): Entries are either string-format, dict-format coordinates or file paths.
                                        (If there's only one entry, it could be given directly, not in a list)
                                        The file paths could direct to either a .xyz file, ARC conformers (w/ or w/o
                                        energies), or an ESS log/input files, making this method extremely flexible.
                                        Internal coordinates (either string or dict) are also allowed and will be
                                        converted into cartesian coordinates.
        """
        if xyz_list is not None:
            if not isinstance(xyz_list, list):
                xyz_list = [xyz_list]
            xyzs, energies = list(), list()
            for xyz in xyz_list:
                xyz_ = ''
                if isinstance(xyz, str):
                    xyz_ = os.path.join(self.project_directory, xyz) \
                        if self.project_directory is not None \
                        and os.path.isfile(os.path.join(self.project_directory, xyz)) else xyz
                if not isinstance(xyz, (str, dict)):
                    raise InputError(f'Each xyz entry in xyz_list must be either a string or a dictionary. '
                                     f'Got:\n{xyz}\nwhich is a {type(xyz)}')
                if isinstance(xyz, dict):
                    xyzs.append(remove_dummies(check_xyz_dict(xyz)))
                    energies.append(None)  # dummy (lists should be the same length)
                elif os.path.isfile(xyz_):
                    file_extension = os.path.splitext(xyz_)[1]
                    if 'txt' in file_extension:
                        # assume this is an ARC conformer file
                        xyzs_, energies_ = process_conformers_file(conformers_path=xyz_)
                        xyzs.extend([remove_dummies(xyz_) for xyz_ in xyzs_])
                        energies.extend(energies_)
                    else:
                        # assume this is an ESS log file
                        xyzs.append(remove_dummies(parse_geometry(xyz_)))  # also calls standardize_xyz_string()
                        energies.append(None)  # dummy (lists should be the same length)
                elif isinstance(xyz, str):
                    # string which does not represent a (valid) path, treat as a string representation of xyz
                    xyzs.append(remove_dummies(str_to_xyz(xyz)))
                    energies.append(None)  # dummy (lists should be the same length)
            for i, xyz in enumerate(xyzs):
                if colliding_atoms(xyz):
                    raise SpeciesError(f'The following coordinates for species {self.label} have colliding atoms:\n'
                                       f'{xyz_to_str(xyz)}')
                if self.mol is not None:
                    check_atom_balance(xyz, self.mol)
                elif i:
                    check_atom_balance(xyz, xyzs[0])
            if not self.is_ts:
                self.sync_conformer_provenance()
                self.conformers.extend(xyzs)
                self.conformer_energies.extend(energies)
                self.conformer_levels.extend([None] * len(xyzs))
                self.conformer_logs.extend([None] * len(xyzs))
                self.conformer_input_options.extend([None] * len(xyzs))
                self.conformer_arc_releases.extend([None] * len(xyzs))
                self.conformer_energy_sources.extend([None] * len(xyzs))
            else:
                for xyz, energy in zip(xyzs, energies):
                    tsg_index = self.next_ts_guess_index()
                    self.append_ts_guess(TSGuess(index=tsg_index,
                                                 method=f'user guess {tsg_index}',
                                                 xyz=remove_dummies(xyz),
                                                 energy=energy,
                                                 success=True,
                                                 ))
            if self.multiplicity is not None and self.charge is not None:
                for xyz in xyzs:
                    consistent = check_xyz(xyz=xyz, multiplicity=self.multiplicity, charge=self.charge)
                    if not consistent:
                        raise SpeciesError(f'Inconsistent combination of number of electrons, multiplicity and charge '
                                           f'for {self.label}.')

    def set_transport_data(self,
                           lj_path: str,
                           opt_path: str,
                           bath_gas: str,
                           opt_level: Level,
                           freq_path: str | None = '',
                           freq_level: Level | None = None):
        """
        Set the species.transport_data attribute after a Lennard-Jones calculation (via OneDMin).

        Args:
            lj_path (str): The path to a oneDMin job output file.
            opt_path (str): The path to an opt job output file.
            bath_gas (str): The oneDMin job bath gas.
            opt_level (Level): The optimization level of theory.
            freq_path (str, optional): The path to a frequencies job output file.
            freq_level (Level, optional): The frequencies level of theory.
        """
        original_comment = self.transport_data.comment
        comment = 'L-J coefficients calculated by OneDMin using a DF-MP2/aug-cc-pVDZ potential energy surface ' \
                  'with {0} as the bath gas'.format(bath_gas)
        epsilon, sigma = None, None
        with open(lj_path, 'r') as f:
            lines = f.readlines()
        for line in lines:
            if 'Epsilons[1/cm]' in line:
                # Conversion of cm^-1 to J/mol (see https://cccbdb.nist.gov/wavenumber.asp)
                epsilon = (float(line.split()[-1]) * 11.96266, 'J/mol')
            elif 'Sigmas[angstrom]' in line:
                # Convert Angstroms to meters
                sigma = (float(line.split()[-1]) * 1e-10, 'm')
        if self.number_of_atoms == 1:
            shape_index = 0
            comment += '; The molecule is monoatomic'
        else:
            if is_xyz_linear(self.get_xyz()):
                shape_index = 1
                comment += '; The molecule is linear'
            else:
                shape_index = 2
        if self.number_of_atoms > 1:
            dipole_moment = parse_dipole_moment(opt_path) or 0
            if dipole_moment:
                comment += f'; Dipole moment was calculated at the {opt_level.simple()} level of theory'
        else:
            dipole_moment = 0
        polar = self.transport_data.polarizability or (0, 'angstroms^3')
        if freq_path:
            polar = (parse_polarizability(freq_path), 'angstroms^3')
            comment += f'; Polarizability was calculated at the {freq_level.simple()} level of theory'
        comment += '; Rotational Relaxation Collision Number was not determined, default value is 2'
        if original_comment:
            comment += '; ' + original_comment
        self.transport_data = TransportData(
            shapeIndex=shape_index,
            epsilon=epsilon,
            sigma=sigma,
            dipoleMoment=(dipole_moment, 'De'),
            polarizability=polar,
            rotrelaxcollnum=2,  # rotational relaxation collision number at 298 K
            comment=comment,
        )

    def check_xyz_isomorphism(self,
                              mol: Molecule | None = None,
                              xyz: dict | None = None,
                              allow_nonisomorphic_2d: bool | None = False,
                              verbose: bool | None = True,
                              ) -> bool:
        """
        Check whether the perception of self.final_xyz or ``xyz`` is isomorphic with self.mol.
        If it is not isomorphic, compliant coordinates will be checked (equivalent to checking isomorphism without
        bond order information, only does not necessitate a molecule object, directly checks bond lengths).

        Args:
            mol (Molecule, optional): A molecule to check instead of self.mol.
            xyz (dict, optional): The coordinates to check instead of self.final_xyz.
            allow_nonisomorphic_2d (bool, optional): Whether to allow non-isomorphic representations to pass this test.
            verbose (bool, optional): Whether to log isomorphism findings and errors.

        Returns: bool
            Whether the perception of self.final_xyz is isomorphic with self.mol, ``True`` if it is.
        """
        mol = mol or self.mol
        xyz = xyz or self.final_xyz
        isomorphic = False

        if mol is not None:

            # 1. Perceive
            perceived_mol = perceive_molecule_from_xyz(xyz,
                                                       charge=self.charge,
                                                       multiplicity=self.multiplicity,
                                                       n_radicals=self.number_of_radicals,
                                                       n_fragments=self.get_n_fragments(),
                                                       is_ts=self.is_ts,
                                                       )

            # 2. A. Check isomorphism with bond orders using b_mol
            if perceived_mol is not None:
                isomorphic = check_isomorphism(mol, perceived_mol)
                if not isomorphic and verbose:
                    logger.error(f'The Cartesian coordinates of species {self.label} are not isomorphic with the 2D '
                                 f'structure {mol.copy(deep=True).to_smiles()} when considering bond orders.')

            # 2. C. Check isomorphism without bond orders NOT using s_mol
            if not isomorphic:
                isomorphic = are_coords_compliant_with_graph(xyz=xyz, mol=mol)
                if not isomorphic and verbose:
                    logger.error(f'The Cartesian coordinates of species {self.label} are not compliant with the 2D '
                                 f'structure {mol.copy(deep=True).to_smiles()} even without considering bond orders.')

            # 3. Report and resolve
            if not isomorphic:
                if allow_nonisomorphic_2d:
                    if verbose:
                        logger.warning('Allowing nonisomorphic 2D')
                    isomorphic = True
                elif verbose:
                    if self.conf_is_isomorphic:
                        # conformer was isomorphic, we don't allow nonisomorphism, but the optimized structure isn't
                        logger.warning('Not allowing nonisomorphic 2D (the conformer WAS isomorphic with the 2D graph)')
                    else:
                        logger.warning('Not allowing nonisomorphic 2D')
        else:
            if verbose:
                logger.error(f'Cannot check isomorphism for species {self.label} '
                             f'without the 2D graph connectivity information.')
            if allow_nonisomorphic_2d:
                isomorphic = True
                if verbose:
                    logger.warning('Allowing nonisomorphic 2D')
        return isomorphic

    def label_atoms(self):
        """
        Labels atoms in order.
        The label is stored in the atom.label property.
        """
        for index, atom in enumerate(self.mol.atoms):
            atom.label = str(index)

    def scissors(self,
                 sort_atom_labels: bool = False,
                 skip_conformers: bool = False,
                 ) -> list:
        """
        Cut chemical bonds to create new species from the original one according to the .bdes attribute,
        preserving the 3D geometry other than the scissioned bond.
        If one of the scission-resulting species is a hydrogen atom, it will be returned last, labeled as 'H'.
        Other species labels will be <original species label>_BDE_index1_index2_X, where "X" is either "A" or "B",
        and the indices are 1-indexed.
        
        Args:
            sort_atom_labels (bool, optional): Boolean flag, determines whether sorting is required.

        Returns: list
            The scission-resulting species.
        """
        all_h = True if 'all_h' in self.bdes else False
        if all_h:
            self.bdes.pop(self.bdes.index('all_h'))
        for entry in self.bdes:
            if len(entry) != 2:
                raise SpeciesError(f'Could not interpret entry {entry} in {self.bdes} for BDEs calculations.')
            if not isinstance(entry, (tuple, list)):
                raise SpeciesError(f'`indices` entries must be tuples or lists, '
                                   f'got {entry} which is a {type(entry)} in {self.bdes}')
        self.bdes = [tuple(bde) for bde in self.bdes]
        if all_h:
            for atom1 in self.mol.atoms:
                if atom1.is_hydrogen():
                    for atom2, bond12 in atom1.edges.items():
                        if bond12.is_single():
                            atom_indices = (self.mol.atoms.index(atom2) + 1, self.mol.atoms.index(atom1) + 1)
                            atom_indices_reverse = (atom_indices[1], atom_indices[0])
                            if atom_indices not in self.bdes and atom_indices_reverse not in self.bdes:
                                self.bdes.append(atom_indices)
        if sort_atom_labels:
            self.label_atoms()
        resulting_species = list()
        for index_tuple in self.bdes:
            new_species_list = self._scissors(indices=index_tuple, sort_atom_labels=sort_atom_labels,
                                              skip_conformers=skip_conformers)
            for new_species in new_species_list:
                if new_species.label not in [existing_species.label for existing_species in resulting_species]:
                    # Mainly checks that the H species doesn't already exist.
                    resulting_species.append(new_species)
        return resulting_species

    def _scissors(self,
                  indices: tuple,
                  sort_atom_labels: bool = True,
                  skip_conformers: bool = False,
                  ) -> list:
        """
        Cut a chemical bond to create two new species from the original one, preserving the 3D geometry.

        Args:
            indices (tuple): The atom indices between which to cut (1-indexed, atoms must be bonded).
            sort_atom_labels (bool, optional): Boolean flag, determines whether sorting is required.

        Returns: list
            The scission-resulting species, a list of either one or two species, if the scissored location is linear,
            or one if the scission is in a cycle.
        """
        if any([i < 1 for i in indices]):
            raise SpeciesError(f'Scissors indices must be greater than 0 (1-indexed). Got: {indices}.')
        if not all([isinstance(i, int) for i in indices]):
            raise SpeciesError(f'Scissors indices must be integers. Got: {indices}.')
        if self.final_xyz is None:
            raise SpeciesError(f'Cannot use scissors without the .final_xyz attribute of species {self.label}')
        if len(indices) != 2:
            raise SpeciesError(f'Expected two indices, got {len(indices)}')
        indices = convert_list_index_0_to_1(indices, direction=-1)

        mol_copy = self.mol.copy(deep=True)
        # We are about to change the connectivity of the atoms in the molecule,
        # which invalidates any existing vertex connectivity information; thus we reset it.
        mol_copy.reset_connectivity_values()
        atom1 = mol_copy.atoms[indices[0]]
        atom2 = mol_copy.atoms[indices[1]]
        if not mol_copy.has_bond(atom1, atom2):
            raise SpeciesError('Attempted to remove a nonexistent bond.')
        bond = mol_copy.get_bond(atom1, atom2)
        if not bond.is_single():
            logger.warning(f'Scissors were requested to remove a non-single bond in {self.label}.')
        mol_copy.remove_bond(bond)
        mol_splits, fragment_indices = split_mol(mol_copy)
        if sort_atom_labels:
            for split in mol_splits:
                sort_atoms_in_descending_label_order(split)

        if len(mol_splits) == 1:  # If cutting leads to only one split, then the split is cyclic.
            mol1 = mol_splits[0]
            self._assign_radicals_after_scission(mol=mol1)
            mol1.update_multiplicity()
            spc1 = ARCSpecies(label=self.label + '_BDE_' + str(indices[0] + 1) + '_' + str(indices[1] + 1) + '_cyclic',
                              mol=mol1,
                              xyz=self.final_xyz,
                              multiplicity=mol1.multiplicity,
                              charge=mol1.get_net_charge(),
                              compute_thermo=False,
                              e0_only=True,
                              keep_mol=True)
            if not skip_conformers:
                spc1.generate_conformers(economic_generation=True)
            return [spc1]
        elif len(mol_splits) == 2:
            mol1, mol2 = mol_splits
        else:
            logger.warning(f'Could not split {self.label} between indices {indices}.')
            return []

        used_a_label = False
        if len(mol1.atoms) == 1 and mol1.atoms[0].is_hydrogen():
            label1 = 'H'
        else:
            label1 = self.label + '_BDE_' + str(indices[0] + 1) + '_' + str(indices[1] + 1) + '_A'
            used_a_label = True
        if len(mol2.atoms) == 1 and mol2.atoms[0].is_hydrogen():
            label2 = 'H'
        else:
            letter = 'B' if used_a_label else 'A'
            label2 = self.label + '_BDE_' + str(indices[0] + 1) + '_' + str(indices[1] + 1) + '_' + letter

        added_radical = list()
        for mol, label in zip([mol1, mol2], [label1, label2]):
            self._assign_radicals_after_scission(mol=mol, label=label, added_radical=added_radical)
        mol1.update(log_species=False, raise_atomtype_exception=False, sort_atoms=False)
        mol2.update(log_species=False, raise_atomtype_exception=False, sort_atoms=False)

        xyz1, xyz2 = dict(), dict()
        xyz1['symbols'] = tuple(symbol for i, symbol in enumerate(self.final_xyz['symbols']) if i in fragment_indices[0])
        xyz2['symbols'] = tuple(symbol for i, symbol in enumerate(self.final_xyz['symbols']) if i in fragment_indices[1])
        xyz1['isotopes'] = tuple(isotope for i, isotope in enumerate(self.final_xyz['isotopes']) if i in fragment_indices[0])
        xyz2['isotopes'] = tuple(isotope for i, isotope in enumerate(self.final_xyz['isotopes']) if i in fragment_indices[1])
        xyz1['coords'] = tuple(coord for i, coord in enumerate(self.final_xyz['coords']) if i in fragment_indices[0])
        xyz2['coords'] = tuple(coord for i, coord in enumerate(self.final_xyz['coords']) if i in fragment_indices[1])
        xyz1, xyz2 = translate_to_center_of_mass(xyz1), translate_to_center_of_mass(xyz2)

        spc1 = ARCSpecies(label=label1,
                          mol=mol1,
                          xyz=xyz1,
                          multiplicity=mol1.multiplicity,
                          charge=mol1.get_net_charge(),
                          compute_thermo=False,
                          e0_only=True,
                          keep_mol=True)
        if not skip_conformers:
            spc1.generate_conformers(economic_generation=True)
        spc1.rotors_dict = None
        spc2 = ARCSpecies(label=label2,
                          mol=mol2,
                          xyz=xyz2,
                          multiplicity=mol2.multiplicity,
                          charge=mol2.get_net_charge(),
                          compute_thermo=False,
                          e0_only=True,
                          keep_mol=True)
        if not skip_conformers:
            spc2.generate_conformers(economic_generation=True)
        spc2.rotors_dict = None

        return [spc1, spc2]

    def _assign_radicals_after_scission(self,
                                        mol: Molecule,
                                        label: str = None,
                                        added_radical: list = None):
        """
        A helper function to assign radical electrons to atoms after scission.

        Args:
            mol (Molecule): The molecule to update.
            label (str, optional): The label of the species.
            added_radical (list, optional): A list of labels for which a radical was already added.
        """
        for atom in mol.atoms:
            theoretical_charge = elements.PeriodicSystem.valence_electrons[atom.symbol] \
                                 - atom.get_total_bond_order() \
                                 - atom.radical_electrons - \
                                 2 * atom.lone_pairs
            if theoretical_charge == atom.charge + 1:
                # we're missing a radical electron on this atom
                if added_radical is None:
                    atom.radical_electrons += 1
                elif label not in added_radical or label == 'H':
                    atom.radical_electrons += 1
                    added_radical.append(label)
                else:
                    raise SpeciesError(f'Could not figure out which atom should gain a radical '
                                       f'due to scission in {self.label}')

    def populate_ts_checks(self, keep_warnings: bool = False):
        """
        Populate (or restart) the .ts_checks attribute with default (``None``) values.

        Args:
            keep_warnings (bool, optional): Whether to keep an existing ``warnings`` string, as when the TS is
                                            restored, instead of resetting it to an empty string, as when a new
                                            TS guess replaces the previous one. A restored TS also keeps its NMD
                                            record, IRC participant mapping and TS atom map.
        """
        if self.is_ts:
            warnings = self.ts_checks.get('warnings') if keep_warnings and isinstance(self.ts_checks, dict) else None
            keys = ['E0', 'e_elect', 'IRC', 'freq', 'NMD']
            self.ts_checks = {key: None for key in keys}
            self.ts_checks['warnings'] = warnings if isinstance(warnings, str) else ''
            if not keep_warnings:
                self.nmd_record = dict()
                self.irc_participant_mapping = None
                self.ts_atom_map = None
                self.ts_atom_map_unavailable_reason = None

    def get_symmetry_number(self):
        """
        Get the symmetry number for the species, which is the highest symmetry number amongst
        its resonance isomers and the resonance hybrid. This is different from the external symmetry alone.
        Populates the .symmetry_number attribute if it is not already set.

        Returns:
            int: The symmetry number of the species.
        """
        molecules = generate_resonance_structures_safely(self.mol, keep_isomorphic=True)
        if self.symmetry_number is None:
            if len(molecules):
                resonance_hybrid = self.get_resonance_hybrid()
                try:
                    self.symmetry_number = resonance_hybrid.get_symmetry_number()
                except KeyError:
                    logger.error('Wrong bond order generated by resonance hybrid.')
                    logger.error(f'Resonance Hybrid: {resonance_hybrid.to_adjacency_list()}')
                    for index, mol in enumerate(molecules):
                        logger.error(f"Resonance Structure {index}: {mol.to_adjacency_list()}")
                    raise
            else:
                self.symmetry_number = self.mol.get_symmetry_number()
        return self.symmetry_number

    def get_resonance_hybrid(self):
        """
        Generate a molecule object with bond orders that are the average of all the resonance structures.

        Returns:
            Molecule: A molecule object representing the resonance hybrid.
        """
        molecules = generate_resonance_structures_safely(self.mol, keep_isomorphic=True) or self.mol_list
        molecules = [mol for mol in molecules if mol.reactive]

        # return if no resonance
        if len(molecules) == 1:
            return molecules[0]

        atoms_from_structures = list()
        for new_mol in molecules:
            new_mol.atoms.sort(key=lambda atom_: atom_.id)
            atoms_from_structures.append(new_mol.atoms)
        num_resonance_structures = len(molecules)

        # make the original structure with no bonds
        new_mol = Molecule()
        original_atoms = atoms_from_structures[0]
        for atom1 in original_atoms:
            atom = new_mol.add_atom(Atom(atom1.element))
            atom.id = atom1.id

        new_atoms = new_mol.atoms

        # initialize bonds to zero order
        for index1, atom1 in enumerate(original_atoms):
            for atom2 in atom1.bonds:
                index2 = original_atoms.index(atom2)
                bond = Bond(new_atoms[index1], new_atoms[index2], 0)
                new_mol.add_bond(bond)

        # set bonds to the proper value
        for structureNum, oldMol in enumerate(molecules):
            old_atoms = atoms_from_structures[structureNum]

            for index1, atom1 in enumerate(old_atoms):
                # make bond orders average of resonance structures
                for atom2 in atom1.bonds:
                    index2 = old_atoms.index(atom2)

                    new_bond = new_mol.get_bond(new_atoms[index1], new_atoms[index2])
                    old_bond_order = oldMol.get_bond(old_atoms[index1], old_atoms[index2]).get_order_num()
                    new_bond.apply_action(('CHANGE_BOND', None, old_bond_order / num_resonance_structures / 2))
                # set radicals in resonance hybrid to the maximum of all structures
                if atom1.radical_electrons > 0:
                    new_atoms[index1].radical_electrons = max(atom1.radical_electrons,
                                                              new_atoms[index1].radical_electrons)
        new_mol.update_atomtypes(log_species=False, raise_exception=False)
        return new_mol

    def get_n_fragments(self) -> int:
        """
        Return the total number of fragments represented by this species.
        If self.fragments is None, assume a single fragment.
        """
        if self.is_ts:
            return 2 if self.fragments is None else len(self.fragments)
        else:
            return 1 if self.fragments is None else len(self.fragments)

    def get_bonds(self) -> list[tuple]:
        """
        Generate a list of length-2 tuples indicating the bonding atoms in the molecule.
        Returns:
            list: A list of length-2 tuples indicating the bonding atoms.
        """
        bonds = list()
        for atom1 in self.mol.atoms:
            for atom2, bond12 in atom1.edges.items():
                bonds.append(tuple(sorted((self.mol.atoms.index(atom1), self.mol.atoms.index(atom2)))))
        return list(set(bonds))
    
    def kabsch(self, other: ARCSpecies, map_: list) -> float:
        """
        Calculate the Kabsch RMSD between this species and another species.

        Args:
            other (ARCSpecies): The other species to compare to.
            map_ (list): A list of atom indices mapping atoms from this species to the other species. (i.e., if
                         this species has atoms [A, B, C] and the other species has atoms [C, A, B],
                         then ``map_`` would be [1, 2, 0])
        Returns:
            float: The Kabsch RMSD value.
        """
        if not isinstance(other, ARCSpecies):
            raise SpeciesError(f'Other must be an ARCSpecies instance, got {type(other)}.\n'
                               f'If you meant to use the XYZ coordinates directly, use arc.species.converter.kabsch.')

        if len(map_) != self.number_of_atoms:
            raise SpeciesError(f'The map_ list must have the same length as the number of atoms in {self.label} '
                               f'({self.number_of_atoms}), got {len(map_)}.')

        return kabsch(self.get_xyz(), sort_xyz_using_indices(other.get_xyz(), map_))


class TSGuess(object):
    """
    A class for representing TS a guess.

    Args:
        index (int, optional): A running index of all TSGuess objects belonging to an ARCSpecies object.
        method (str, optional): The method/source used for the xyz guess.
        method_index (int, optional): A subindex, used for cases where a single method generates several guesses.
                                      Counts separately for each direction, 'F' and 'R'.
        method_direction (str, optional): The reaction direction used for generating the guess ('F' or 'R').
        constraints (dict, optional): Any constraints to be used when first optimizing this guess
                                      (i.e., keeping bond lengths of the reactive site constant).
        family (str, optional): The RMG family that corresponds to the reaction, if applicable.
        success (bool, optional): Whether the TS guess method succeeded in generating an XYZ guess or not.
        xyz (dict, str, optional): The 3D coordinates guess.
        arc_reaction (ARCReaction, optional): An ARC Reaction object.
        ts_dict (dict, optional): A dictionary to create this object from (used when restarting ARC).
        energy (float, optional): Relative energy of all TS conformers in kJ/mol.
        t0 (datetime.datetime, optional): Initial time of spawning the guess job.
        execution_time (datetime.timedelta, optional): Overall execution time for the TS guess method.
        log_path (str, optional): The path to the ESS log file produced by the TS guess method (e.g., NEB output).
        level (dict, optional): A plain dictionary representation of the level of theory at which the guess-generating
                                adapter ran its electronic structure calculations (e.g., the NEB level for orca_neb,
                                GFN2-xTB for xtb_gsm). ``None`` for pure ML/template based guess methods.
        project_directory (str, optional): The path to the project directory.

    Attributes:
        initial_xyz (dict): The 3D coordinates guess.
        opt_xyz (dict): The 3D coordinates after optimization at the ts_guesses level.
        method (str): The method/source used for the xyz guess.
        method_sources (list[str]): All methods/sources that produced an equivalent xyz guess.
        method_index (int): A subindex, used for cases where a single method generates several guesses.
                            Counts separately for each direction, 'F' and 'R'.
        method_direction (str): The reaction direction used for generating the guess ('F' or 'R').
        family (str): The RMG family that corresponds to the reaction, if applicable.
        arc_reaction (ARCReaction): An ARC Reaction object.
        t0 (datetime.datetime, optional): Initial time of spawning the guess job.
        execution_time (str): Overall execution time for the TS guess method.
        success (bool): Whether the TS guess method succeeded in generating an XYZ guess or not.
        energy (float): Relative energy of all TS conformers in kJ/mol.
        index (int): A unique identity assigned to a TSGuess object when it is appended to an
                     ARCSpecies object. It is not a position in a list.
        imaginary_freqs (list[float]): The imaginary frequencies of the TS guess after optimization.
        conformer_index (int): An index corresponding to the conformer jobs spawned for each TSGuess object.
                               Assigned only if self.success is ``True``.
        successful_irc (bool): Whether the IRS run(s) identified this to be the correct TS by isomorphism of the wells.
        successful_normal_mode (bool): Whether a normal mode check was successful.
        errors (str): Problems experienced with this TSGuess. Used for logging.
        cluster (list[int]): Indices of TSGuess object instances clustered together.
        log_path (str): The path to the ESS log file produced by the TS guess method (e.g., NEB output).
        method_source_paths (dict[str, str]): Maps each method in ``method_sources`` to the ESS log path it produced,
                                              preserved across equivalent-guess clustering. Lets path-search provenance
                                              (per-node energies / points) survive dedup even when a geometry-only
                                              method is the primary (winning) source of the merged guess.
        level (dict): The level of theory the guess-generating adapter ran its electronic structure calculations at,
                      as a plain dictionary. ``None`` for pure ML/template based guess methods.
    """

    def __init__(self,
                 index: int | None = None,
                 method: str | None = None,
                 method_index: int | None = None,
                 method_direction: str | None = None,
                 constraints: dict[list[int], int] | None = None,
                 t0: datetime.datetime | None = None,
                 execution_time: str | datetime.timedelta | None = None,
                 success: bool | None = None,
                 family: str | None = None,
                 xyz: dict | str | None = None,
                 arc_reaction: 'ARCReaction | None' = None,
                 ts_dict: dict | None = None,
                 energy: float | None = None,
                 cluster: list[int] | None = None,
                 log_path: str | None = None,
                 level: dict | None = None,
                 project_directory: str | None = None,
                 ):

        if ts_dict is not None:
            # Reading from a dictionary
            self.from_dict(ts_dict=ts_dict)
        else:
            # Not reading from a dictionary
            self.index = index
            self.method = method.lower() if method is not None else 'user guess'
            self.method_sources = self._normalize_method_sources([self.method])
            self.method_index = method_index
            self.method_direction = method_direction
            self.constraints = constraints
            self.t0 = t0
            self.execution_time = execution_time if execution_time is not None else execution_time
            self._opt_xyz = None
            self._initial_xyz = None
            self.process_xyz(xyz, project_directory=project_directory)  # populates self.initial_xyz
            self.success = success
            self.energy = energy
            self.cluster = cluster
            self.log_path = log_path
            self.level = level
            self.method_source_paths = dict()
            if self.log_path is not None:
                self.method_source_paths[self.method] = self.log_path
            if 'user guess' in self.method:
                if self.initial_xyz is None:
                    raise TSError('If no method is specified, an xyz guess must be given')
                self.success = True
                self.execution_time = datetime.timedelta(seconds=0)
            self.arc_reaction = arc_reaction
            self.family = family
            self.imaginary_freqs = None
            self.conformer_index = None
            self.successful_irc = None
            self.successful_normal_mode = None
            self.errors = ''

    def __str__(self) -> str:
        """Return a string representation of the object"""
        str_representation = 'TSGuess('
        str_representation += f'index={self.index}, '
        str_representation += f'method="{self.method}", '
        str_representation += f'method_index={self.method_index}, '
        str_representation += f'method_direction="{self.method_direction}", '
        if self.cluster is not None:
            str_representation += f'cluster="{self.cluster}", '
        str_representation += f'success={self.success})'
        return str_representation

    @property
    def initial_xyz(self):
        """The initial coordinate guess"""
        return self._initial_xyz

    @initial_xyz.setter
    def initial_xyz(self, value):
        """Allow setting the initial coordinate guess"""
        self._initial_xyz = check_xyz_dict(value)

    @property
    def opt_xyz(self):
        """The optimized coordinates"""
        return self._opt_xyz

    @opt_xyz.setter
    def opt_xyz(self, value):
        """Allow setting the initial coordinate guess"""
        self._opt_xyz = check_xyz_dict(value)

    @staticmethod
    def _normalize_method_sources(method_sources: list[str] | None) -> list[str]:
        """
        Normalize method_sources to a unique, ordered, lowercase list.
        """
        if not method_sources:
            return []
        normalized = []
        for method in method_sources:
            if method is None:
                continue
            method = method.lower()
            if method not in normalized:
                normalized.append(method)
        return normalized

    def add_method_source(self, method: str) -> None:
        """
        Record that another method produced this guess's geometry.

        The method is added to ``method_sources`` in the normalized form (lowercase, unique, in order
        of addition) that ``ARCSpecies.cluster_tsgs`` uses when it folds two guesses.

        Args:
            method (str): The name of the method, e.g., ``'GoFlow'`` or ``'Linear (w=0.35, 1)'``.
        """
        self.method_sources = self._normalize_method_sources((self.method_sources or []) + [method])

    def other_method_sources(self) -> list[str]:
        """
        List the sources of this guess that its ``method`` name does not already name.

        A guess may carry other sources in its ``method`` name as ``'<method> and <Adapter>'``, so each part of
        ``method`` split on ``' and '`` counts as named. The comparison is case-insensitive.

        Returns:
            list[str]: The other sources, in ``method_sources`` order.
        """
        named = {part.strip().lower() for part in (self.method or '').split(' and ')}
        return [source for source in self.method_sources or [] if source.lower() not in named]

    def as_dict(self, for_report: bool = False) -> dict:
        """
        A helper function for dumping this object as a dictionary.

        Args:
            for_report (bool, optional): Whether to generate a concise dictionary representation
                                         for the final_ts_guess_report.

        Returns:
            dict: The dictionary representation.
        """
        ts_dict = dict()
        ts_dict['method'] = self.method
        if self.method_sources:
            ts_dict['method_sources'] = list(self.method_sources)
        ts_dict['method_index'] = self.method_index
        if self.method_direction is not None:
            ts_dict['method_direction'] = self.method_direction
        if self.execution_time is not None:
            ts_dict['execution_time'] = str(self.execution_time) if isinstance(self.execution_time, datetime.timedelta) \
                else self.execution_time
        ts_dict['success'] = self.success
        if self.energy is not None:
            ts_dict['energy'] = self.energy
        if self.level is not None:
            ts_dict['level'] = self.level
        ts_dict['index'] = self.index
        if self.imaginary_freqs is not None:
            ts_dict['imaginary_freqs'] = [float(f) for f in self.imaginary_freqs]
        ts_dict['conformer_index'] = self.conformer_index
        if self.successful_irc is not None:
            ts_dict['successful_irc'] = self.successful_irc
        if self.successful_normal_mode is not None:
            ts_dict['successful_normal_mode'] = self.successful_normal_mode
        if self.initial_xyz or for_report:
            ts_dict['initial_xyz'] = xyz_to_str(self.initial_xyz)
        if self.opt_xyz or for_report:
            ts_dict['opt_xyz'] = xyz_to_str(self.opt_xyz)
        if not for_report:
            ts_dict['t0'] = str(self.t0.isoformat()) if isinstance(self.t0, datetime.datetime) else self.t0
            if self.cluster is not None:
                ts_dict['cluster'] = self.cluster
            if self.family is not None:
                ts_dict['family'] = self.family
            if self.errors:
                ts_dict['errors'] = self.errors
            if self.log_path is not None:
                ts_dict['log_path'] = self.log_path
            if self.method_source_paths:
                ts_dict['method_source_paths'] = dict(self.method_source_paths)
        return ts_dict

    def from_dict(self, ts_dict: dict):
        """
        A helper function for loading this object from a dictionary in a YAML file for restarting ARC
        """
        self.t0 = datetime.datetime.fromisoformat(ts_dict['t0']) if 't0' in ts_dict and isinstance(ts_dict['t0'], str) \
            else ts_dict['t0'] if 't0' in ts_dict else None
        self.index = ts_dict['index'] if 'index' in ts_dict else None
        self.initial_xyz = ts_dict['initial_xyz'] if 'initial_xyz' in ts_dict else None
        self.process_xyz(self.initial_xyz)  # re-populates self.initial_xyz
        self.opt_xyz = ts_dict['opt_xyz'] if 'opt_xyz' in ts_dict else None
        self.success = ts_dict['success'] if 'success' in ts_dict else None
        self.energy = ts_dict['energy'] if 'energy' in ts_dict else None
        self.cluster = ts_dict['cluster'] if 'cluster' in ts_dict else None
        self.method = ts_dict['method'].lower() if 'method' in ts_dict else 'user guess'
        self.execution_time = None if 'user guess' in self.method \
            else timedelta_from_str(ts_dict['execution_time']) if 'execution_time' in ts_dict \
            and isinstance(ts_dict['execution_time'], str) \
            else ts_dict['execution_time'] if 'execution_time' in ts_dict else None
        if 'method_sources' in ts_dict and isinstance(ts_dict['method_sources'], list):
            self.method_sources = self._normalize_method_sources(ts_dict['method_sources'])
        else:
            self.method_sources = self._normalize_method_sources([self.method])
        self.method_index = ts_dict['method_index'] if 'method_index' in ts_dict else None
        self.method_direction = ts_dict['method_direction'] if 'method_direction' in ts_dict else None
        self.imaginary_freqs = ts_dict['imaginary_freqs'] if 'imaginary_freqs' in ts_dict else None
        self.conformer_index = ts_dict['conformer_index'] if 'conformer_index' in ts_dict else None
        self.successful_irc = ts_dict['successful_irc'] if 'successful_irc' in ts_dict else None
        self.successful_normal_mode = ts_dict['successful_normal_mode'] if 'successful_normal_mode' in ts_dict else None
        if 'user guess' in self.method:
            if self.initial_xyz is None:
                raise TSError('If no method is specified, an xyz guess must be given (initial_xyz).')
            self.success = self.success if self.success is not None else True
            self.execution_time = datetime.timedelta(seconds=0)
        self.family = ts_dict['family'] if 'family' in ts_dict else None
        self.log_path = ts_dict['log_path'] if 'log_path' in ts_dict else None
        if isinstance(ts_dict.get('method_source_paths'), dict):
            self.method_source_paths = {
                str(method).lower(): path
                for method, path in ts_dict['method_source_paths'].items()
            }
        else:
            self.method_source_paths = dict()
            if self.log_path is not None:
                self.method_source_paths[self.method] = self.log_path
        self.level = ts_dict['level'] if 'level' in ts_dict else None
        self.errors = ts_dict['errors'] if 'errors' in ts_dict else ''

    def process_xyz(self,
                    xyz: dict | str,
                    project_directory: str | None = None,
                    ):
        """
        Process the user's input. If ``xyz`` represents a file path, parse it.

        Args:
            xyz (dict, str): The coordinates in a dict/string form or a path to a file containing the coordinates.
            project_directory (str, optional): The path to the project directory.

        Raises:
            InputError: If xyz is of the wrong type.
        """
        if xyz is not None:
            if not isinstance(xyz, (dict, str)):
                raise InputError(f'xyz must be either a dictionary or string, got:\n{xyz}\nwhich is a {type(xyz)}')
            self.initial_xyz = check_xyz_dict(xyz, project_directory=project_directory)

    def get_xyz(self,
                return_format: str = 'dict',
                ) -> dict | str | None:
        """
        Get the highest quality xyz the TSGuess has.
        Returns ``None`` if no xyz can be retrieved.

        Args:
            return_format (str, optional): Whether to output a 'dict' or a 'str' representation of the respective xyz.

        Return:
             dict | str | None: The xyz coordinates in the requested representation.
        """
        xyz = self.opt_xyz or self.initial_xyz
        if return_format == 'str':
            xyz = xyz_to_str(xyz)
        return xyz

    def almost_equal_tsgs(self, other: TSGuess) -> bool:
        """
        Determine whether two TSGuess object instances represent the same geometry.

        Args:
            other (TSGuess): The other TSGuess object instance to compare to.

        Returns:
            bool: Whether the two TSGuess object instances represent the same geometry.
        """
        if self.success != other.success or \
                (self.energy is not None and other.energy is not None
                 and not isclose(self.energy, other.energy, abs_tol=0.1)) or \
                (self.imaginary_freqs is not None and other.imaginary_freqs is not None
                 and (len(self.imaginary_freqs) != len(other.imaginary_freqs)
                      or len(self.imaginary_freqs) == len(other.imaginary_freqs)
                      and any([not isclose(freq_1, freq_2, abs_tol=0.1)
                               for freq_1, freq_2 in zip(self.imaginary_freqs, other.imaginary_freqs)]))):
            return False
        self_xyz, other_xyz = self.get_xyz(), other.get_xyz()
        if self_xyz is None or other_xyz is None:
            # A coordinate-less guess (e.g. a failed queue/heuristic guess whose job produced no
            # parseable geometry) can never be a geometric duplicate. Comparing it would pass None
            # into almost_equal_coords and crash clustering (TypeError), so treat it as not-equal.
            return False
        if almost_equal_coords(xyz1=self_xyz, xyz2=other_xyz) \
                or compare_confs(xyz1=self_xyz, xyz2=other_xyz, rmsd_score=False):
            return True
        return False

    def tic(self):
        """
        Initialize self.t0.
        """
        self.t0 = datetime.datetime.now()

    def tok(self):
        """
        Assign the time difference between now and self.t0 into self.execution_time.
        """
        if self.t0 is not None:
            self.execution_time = datetime.datetime.now() - self.t0


class ThermoData(object):
    """
    A set of thermodynamic properties for a species.
    """

    def __init__(self,
                 H298=None,
                 S298=None,
                 Tdata=None,
                 Cpdata=None,
                 Cp0=None,
                 CpInf=None,
                 Tmin=None,
                 Tmax=None,
                 data=None,
                 comment='',
                 nasa_low=None,
                 nasa_high=None,
                 thermo_points=None,
                 ):
        """
        Args:
            H298 (tuple): Standard enthalpy at 298 K in kJ/mol.
            S298 (tuple): Standard entropy at 298 K in J/(mol*K).
            Tdata (tuple): Temperature data points as (list, units)
            Cpdata (tuple): Heat capacity data as (list, units)
            Cp0 (tuple): Heat capacity at 0 K as (value, units)
            CpInf (tuple): Heat capacity at infinite temperature as (value, units)
            Tmin (tuple): Minimum temperature as (value, units)
            Tmax (tuple): Maximum temperature as (value, units)
            data (str): the thermo data block from the RMG library
            comment (str): Additional comments or description
            nasa_low (dict): Low-temperature NASA polynomial: {tmin_k, tmax_k, coeffs}.
            nasa_high (dict): High-temperature NASA polynomial: {tmin_k, tmax_k, coeffs}.
            thermo_points (list): Tabulated per-temperature thermochemistry:
                list of dicts with ``temperature_k``, ``cp_j_mol_k``,
                ``h_kj_mol``, ``s_j_mol_k``, ``g_kj_mol``. Older field
                name was ``cp_data`` (Cp-only).
        """
        self.H298 = H298
        self.S298 = S298
        self.Tdata = Tdata
        self.Cpdata = Cpdata
        self.Cp0 = Cp0
        self.CpInf = CpInf
        self.Tmin = Tmin
        self.Tmax = Tmax
        self.data = data
        self.comment = comment
        self.nasa_low = nasa_low
        self.nasa_high = nasa_high
        self.thermo_points = thermo_points

    def __repr__(self):
        """
        Return a string representation that can be used to reconstruct the ThermoData object.
        """
        attributes = list()
        if self.H298 is not None:
            attributes.append(f'H298={self.H298!r}')
        if self.S298 is not None:
            attributes.append(f'S298={self.S298!r}')
        if self.Tdata is not None:
            attributes.append(f'Tdata={self.Tdata!r}')
        if self.Cpdata is not None:
            attributes.append(f'Cpdata={self.Cpdata!r}')
        if self.Cp0 is not None:
            attributes.append(f'Cp0={self.Cp0!r}')
        if self.CpInf is not None:
            attributes.append(f'CpInf={self.CpInf!r}')
        if self.Tmin is not None:
            attributes.append(f'Tmin={self.Tmin!r}')
        if self.Tmax is not None:
            attributes.append(f'Tmax={self.Tmax!r}')
        if self.comment:
            attributes.append(f'comment="""{self.comment}"""')
        return f"ThermoData({', '.join(attributes)})"

    def __reduce__(self):
        """
        A helper function used when pickling a ThermoData object.
        """
        return (ThermoData, (self.H298, self.S298, self.Tdata, self.Cpdata,
                             self.Cp0, self.CpInf, self.Tmin, self.Tmax,
                             self.data, self.comment,
                             self.nasa_low, self.nasa_high, self.thermo_points))

    def update(self, data: dict):
        """
        Update attributes from a dictionary.

        Handles both top-level keys (H298, S298, nasa_low, ...) and the nested
        'thermo_data' sub-dict produced by parse_thermo_block(), which carries
        Tdata, Cpdata, Tmin, Tmax, Cp0, CpInf.

        Args:
            data (dict): Mapping of attribute names to values.
        """
        for key, value in data.items():
            if key == 'thermo_data' and isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if hasattr(self, sub_key):
                        setattr(self, sub_key, sub_value)
            elif hasattr(self, key):
                setattr(self, key, value)


class TransportData(object):
    """
    A set of transport properties used in molecular simulations and kinetic models.
    """
    def __init__(self,
                 shapeIndex=None,
                 epsilon=None,
                 sigma=None,
                 dipoleMoment=None,
                 polarizability=None,
                 rotrelaxcollnum=None,
                 comment='',
                 ):
        """
        Args:
            shapeIndex (int): Index describing molecular geometry:
                - 0: Monoatomic
                - 1: Linear
                - 2: Nonlinear
            epsilon (float):  Lennard-Jones well depth in J/mol.
            sigma (float): Lennard-Jones collision diameter in Angstroms.
            dipoleMoment (float): Dipole moment in Debye.
            polarizability (float): Polarizability volume in cubic Angstroms.
            rotrelaxcollnum (float): Rotational relaxation collision number at 298 K.
       """
        self.shapeIndex = shapeIndex
        self.epsilon = epsilon
        self.sigma = sigma
        self.dipoleMoment = dipoleMoment
        self.polarizability = polarizability
        self.rotrelaxcollnum = rotrelaxcollnum
        self.comment = comment

    def __repr__(self):
        """
        Return a string representation that can be used to reconstruct the TransportData object.
        """
        attributes = list()
        if self.shapeIndex is not None:
            attributes.append('shapeIndex={0!r}'.format(self.shapeIndex))
        if self.epsilon is not None:
            attributes.append('epsilon={0!r}'.format(self.epsilon))
        if self.sigma is not None:
            attributes.append('sigma={0!r}'.format(self.sigma))
        if self.dipoleMoment is not None:
            attributes.append('dipoleMoment={0!r}'.format(self.dipoleMoment))
        if self.polarizability is not None:
            attributes.append('polarizability={0!r}'.format(self.polarizability))
        if self.rotrelaxcollnum is not None:
            attributes.append('rotrelaxcollnum={0!r}'.format(self.rotrelaxcollnum))
        if self.comment:
            attributes.append('comment="""{0!s}"""'.format(self.comment))
        return 'TransportData({0!s})'.format(', '.join(attributes))

    def __reduce__(self):
        """
        A helper function used when picking a TransportData object.
        """
        return (TransportData, (self.shapeIndex, self.epsilon, self.sigma, self.dipoleMoment,
                                self.polarizability, self.rotrelaxcollnum, self.comment))


def adopt_arkane_statmech_value(species: ARCSpecies,
                                attribute: str,
                                value: int,
                                source: str,
                                ) -> None:
    """
    Set a statmech attribute of a species to a value Arkane determined, unless the user gave it.

    A value the user gave is left unchanged, and a warning is logged if ``source`` reports a
    different one. Otherwise the attribute takes the value and is recorded in
    ``species.statmech_derived``, so it is not passed to a later Arkane run and is replaced by the
    next value adopted from Arkane.

    Args:
        species (ARCSpecies): The species to update.
        attribute (str): Either ``'external_symmetry'`` or ``'optical_isomers'``.
        value (int): The value Arkane determined.
        source (str): Where the value was read, used in the warning (e.g., ``"Arkane's output"``).
    """
    user_value = getattr(species, attribute)
    if user_value is not None and attribute not in species.statmech_derived:
        if user_value != value:
            logger.warning(f'Species {species.label} has a user-given {attribute} of {user_value}, but {source} '
                           f'reports {value}, so Arkane computed its statmech with {value}. '
                           f'The reported {attribute} remains the user-given {user_value}.')
        return
    setattr(species, attribute, value)
    species.statmech_derived.add(attribute)


def check_extensions(extensions: dict | None) -> dict | None:
    """
    Check that an ``extensions`` block maps tool names to dictionaries.

    Args:
        extensions (dict | None): The block to check.

    Raises:
        InputError: If the block is neither ``None`` nor a dict of string keys to dict values.

    Returns:
        dict | None: The block, unchanged.
    """
    if extensions is None:
        return None
    if not isinstance(extensions, dict) \
            or not all(isinstance(tool, str) and isinstance(block, dict) for tool, block in extensions.items()):
        raise InputError(f'extensions must map tool names to dictionaries, got: {extensions!r}')
    return extensions


def normalize_bdes(bdes: list | str | None) -> list | str | None:
    """
    Normalize the ``bdes`` shorthand ``'all_h'`` to its list form ``['all_h']``.

    Args:
        bdes (list | str | None): The ``bdes`` value as given.

    Returns:
        list | str | None: ``['all_h']`` for the bare string ``'all_h'``, otherwise ``bdes`` unchanged.
    """
    return ['all_h'] if bdes == 'all_h' else bdes


def lift_legacy_extension_keys(species_dict: dict) -> dict:
    """
    Move the flat legacy downstream keys listed in ``LEGACY_FLAT_EXTENSION_KEYS`` into ``extensions``.

    Args:
        species_dict (dict): A species dictionary. It is not modified.

    Raises:
        InputError: If a flat key and the same key in ``extensions`` carry different values.

    Returns:
        dict: A copy of the dictionary with the legacy keys moved, or the original if it has none.
    """
    if not any(key in species_dict for keys in LEGACY_FLAT_EXTENSION_KEYS.values() for key in keys):
        return species_dict
    species_dict = dict(species_dict)
    extensions = copy.deepcopy(check_extensions(species_dict.get('extensions')) or dict())
    for tool, keys in LEGACY_FLAT_EXTENSION_KEYS.items():
        for key in keys:
            if key not in species_dict:
                continue
            value = species_dict.pop(key)
            tool_block = extensions.setdefault(tool, dict())
            if key in tool_block and tool_block[key] != value:
                raise InputError(f"Species {species_dict.get('label')} carries '{key}' both flat ({value}) and in "
                                 f"extensions['{tool}'] ({tool_block[key]}) with different values.")
            tool_block[key] = value
    species_dict['extensions'] = extensions
    return species_dict


def process_run_time(run_time: datetime.timedelta | int | float | None,
                     ) -> datetime.timedelta | None:
    """
    Coerce a ``run_time`` value to a ``datetime.timedelta`` at the point it enters an ARCSpecies.

    Args:
        run_time (datetime.timedelta | int | float | None): The overall species execution time.
            ``None`` stays ``None``; a ``timedelta`` is returned unchanged; an ``int``/``float`` is
            interpreted as a number of seconds (the convention used by ``as_dict``/``from_dict``).

    Raises:
        SpeciesError: If ``run_time`` is a bool, a non-finite number, or any type other than the ones
                      above, so a caller mistake fails loudly at construction rather than silently at
                      serialization.

    Returns:
        datetime.timedelta | None: The normalized run time.
    """
    if run_time is None or isinstance(run_time, datetime.timedelta):
        return run_time
    if isinstance(run_time, bool) or not isinstance(run_time, (int, float)):
        raise SpeciesError(f'run_time must be a datetime.timedelta, an int/float number of seconds, '
                           f'or None, got {type(run_time).__name__}: {run_time!r}')
    if not isfinite(run_time):
        raise SpeciesError(f'run_time must be a finite number of seconds, got {run_time!r}')
    return datetime.timedelta(seconds=run_time)


def determine_occ(xyz, charge):
    """
    Determines the number of occupied orbitals for an MRCI calculation.

    Todo
    """
    electrons = 0
    for line in xyz.split('\n'):
        if line:
            atom = Atom(element=str(line.split()[0]))
            electrons += atom.number
    electrons -= charge


#: Below this barrier the second symmetry criterion (the 10%-of-the-highest-peak test) does not
#: apply -- a shallow scan's peak spread is noise, not asymmetry. In **kJ/mol**, which is what
#: ``parse_1d_scan_energies`` returns and what ``determine_rotor_symmetry`` is documented to take.
#: This was previously written inline as the bare literal ``2000``, i.e. 2 kJ/mol expressed in
#: J/mol, so ``max_e > 2000`` was false for every realistic torsional barrier and the criterion
#: never ran.
SYMMETRY_SECOND_CRITERION_MIN_BARRIER = 2.0  # kJ/mol

SYMMETRY_MIN_PROMINENCE_FRACTION = 0.1

SYMMETRY_MIN_RESOLUTION = 0.2

XH3_MAX_BOND_LENGTH_SPREAD = 0.02
XH3_MIN_PIVOT_MARGIN = 0.9
XH3_MIN_CONTACT_MARGIN = 1.35


def determine_rotor_symmetry(label: str,
                             pivots: list[int] | str,
                             rotor_path: str = '',
                             energies: list | np.ndarray | None = None,
                             return_num_wells: bool = False,
                             log: bool = True,
                             species: ARCSpecies | None = None,
                             ) -> tuple[int, float, int | None]:
    """
    Determine the rotor symmetry number from a potential energy scan.
    The *worst* resolution for each peak and valley is determined.
    The first criterion for a symmetric rotor is that the highest peak and the lowest peak must be within the
    worst peak resolution (and the same is checked for valleys). Both resolutions are taken to be at least
    ``SYMMETRY_MIN_RESOLUTION`` (in kJ/mol), or ``SYMMETRY_MIN_PROMINENCE_FRACTION`` of the scan's energy range if that
    is smaller, so peaks (or valleys) that differ by no more than this are equivalent even where the scan is flat.
    A second criterion for a symmetric rotor is that the highest and lowest peaks must be within 10% of
    the highest peak value. This is only applied if the highest peak is above 2 kJ/mol.
    Only peaks and valleys whose topographic prominence (on the cyclic scan) is at least
    ``SYMMETRY_MIN_PROMINENCE_FRACTION`` of the scan's energy range are counted, so ripples of a relaxed scan
    do not count as peaks or valleys.
    If ``species`` is given and one of the pivots is the heavy atom of an XH3 group with equivalent hydrogen atoms (see
    ``has_equivalent_xh3_top()``), the value determined from the scan is constrained by ``constrain_xh3_symmetry()``.
    The barrier and the number of wells are always those of the scan.

    Args:
        label (str): The species label (used for error messages).
        pivots (list): A list of two atom indices representing the pivots.
        rotor_path (str): The path to an ESS output rotor scan file.
        energies (list, optional): The list of energies in the scan in kJ/mol.
        return_num_wells (bool, optional): Whether to also return the number of wells, ``True`` to return,
                                           default is ``False``.
        log (bool, optional): Whether to log info, error, and warning messages.
        species (ARCSpecies, optional): The species the rotor belongs to. If not given, only the scan is considered.

    Raises:
        InputError: If both or none of the rotor_path and energy arguments are given,
        or if rotor_path does not point to an existing file.

    Returns:
        tuple[int, float, int]:
            int: The symmetry number
            float: The highest torsional energy barrier in kJ/mol.
            int (optional): The number of peaks, only returned if ``return_len_peaks`` is ``True``.
    """
    if not rotor_path and energies is None:
        raise InputError('Expected either rotor_path or energies, got neither')
    if rotor_path and energies is not None:
        raise InputError('Expected either rotor_path or energies, got both')

    if energies is None:
        if not os.path.isfile(rotor_path):
            raise InputError(f'Could not find the path to the rotor file for species {label} {rotor_path}')
        energies = parse_1d_scan_energies(log_file_path=rotor_path)[0]

    symmetry = None
    is_xh3 = species is not None and has_equivalent_xh3_top(species=species, pivots=pivots)
    max_e = max(energies)
    if max_e > SYMMETRY_SECOND_CRITERION_MIN_BARRIER:
        tol = 0.10 * max_e  # tolerance for the second criterion
    else:
        # The second criterion does not apply to a barrier this shallow, so make the tolerance
        # unreachable rather than let a tiny ripple decide the symmetry.
        tol = max_e
    min_e = energies[0]
    for i, e in enumerate(energies):
        # Sometimes the opt level and scan levels mismatch, causing the minimum to be close to 0 degrees, but not at 0.
        if e < min_e:
            min_e = e
    peak_indices, valley_indices = list(), list()
    neighbors = dict()
    for i, e in enumerate(energies):
        ip1 = cyclic_index_i_plus_1(i, len(energies))  # i Plus 1
        im1 = cyclic_index_i_minus_1(i)  # i Minus 1
        if i == 0 and energies[im1] == e:
            # If the first and last scan points have same energy, change im1
            im1 -= 1
            logger.debug(f'im1: {im1}, ip1: {ip1}, em1: {energies[im1]}, e: {e}, ep1: {energies[ip1]}')
        neighbors[i] = (energies[im1], energies[ip1])
        if e > energies[im1] and e > energies[ip1]:
            peak_indices.append(i)
        elif e < energies[im1] and e < energies[ip1]:
            valley_indices.append(i)
    min_prominence = SYMMETRY_MIN_PROMINENCE_FRACTION * (max_e - min_e)
    peak_indices = [i for i in peak_indices if cyclic_prominence(energies, i) >= min_prominence]
    negated = [-e for e in energies]
    valley_indices = [i for i in valley_indices if cyclic_prominence(negated, i) >= min_prominence]
    peaks = [energies[i] for i in peak_indices]
    valleys = [energies[i] for i in valley_indices]
    min_resolution = min(SYMMETRY_MIN_RESOLUTION, min_prominence)
    worst_peak_resolution = max([max(energies[i] - neighbors[i][0], energies[i] - neighbors[i][1])
                                 for i in peak_indices], default=0)
    worst_peak_resolution = max(worst_peak_resolution, min_resolution)
    worst_valley_resolution = max([max(neighbors[i][0] - energies[i], neighbors[i][1] - energies[i])
                                   for i in valley_indices], default=0)
    worst_valley_resolution = max(worst_valley_resolution, min_resolution)
    # The number of peaks and valley must always be the same (what goes up must come down), if it isn't then there's
    # something seriously wrong with the scan
    if len(peaks) != len(valleys):
        if log:
            logger.error(f'Rotor of species {label} in pivots {pivots} does not have the same number '
                         f'of peaks ({len(peaks)}) and valleys ({len(valleys)}).')
        symmetry = len(peaks)
        if is_xh3:
            symmetry = constrain_xh3_symmetry(symmetry, label=label, pivots=pivots, is_ts=species.is_ts, log=log)
        if return_num_wells:
            return symmetry, max_e, len(peaks)
        else:
            return symmetry, max_e, None
    min_peak = min(peaks)
    max_peak = max(peaks)
    min_valley = min(valleys)
    max_valley = max(valleys)
    # Criterion 1: worst resolution
    if max_peak - min_peak > worst_peak_resolution:
        # The rotor cannot be symmetric
        symmetry = 1
        reason = 'worst peak resolution criterion'
    elif max_valley - min_valley > worst_valley_resolution:
        # The rotor cannot be symmetric
        symmetry = 1
        reason = 'worst valley resolution criterion'
    # Criterion 2: 10% * max_peak
    elif max_peak - min_peak > tol:
        # The rotor cannot be symmetric
        symmetry = 1
        reason = '10% of the maximum peak criterion'
    else:
        # We declare this rotor as symmetric, and the symmetry number is the number of peaks (and valleys)
        symmetry = len(peaks)
        reason = 'number of peaks and valleys, all within the determined resolution criteria'
    scan_symmetry = symmetry
    if is_xh3:
        symmetry = constrain_xh3_symmetry(symmetry, label=label, pivots=pivots, is_ts=species.is_ts, log=log)
    if log and symmetry == scan_symmetry:
        if symmetry not in [1, 2, 3]:
            logger.info(f'Determined symmetry number {symmetry} for rotor of species {label} in pivots {pivots}; '
                        f'you should make sure this makes sense.')
        else:
            logger.info(f'Determined a symmetry number of {symmetry} for rotor of species {label} in pivots '
                        f'{pivots} based on the {reason}.')
    if return_num_wells:
        return symmetry, max_e, len(peaks)
    else:
        return symmetry, max_e, None


def constrain_xh3_symmetry(scan_symmetry: int,
                           label: str,
                           pivots: list[int] | str,
                           is_ts: bool = False,
                           log: bool = True,
                           ) -> int:
    """
    Constrain the symmetry number determined from a scan to the values possible for a rotating XH3 group with equivalent
    hydrogen atoms: 3, or a multiple of 6 if the other side of the rotor is symmetric as well. Other values give 3.

    Args:
        scan_symmetry (int): The symmetry number determined from the scan.
        label (str): The species label (used for logging).
        pivots (list): The two atom indices representing the pivots (used for logging).
        is_ts (bool, optional): Whether the species is a TS, for which replacing the value of the scan is a warning.
        log (bool, optional): Whether to log that the value of the scan was replaced.

    Returns:
        int: The symmetry number.
    """
    if scan_symmetry == 3 or scan_symmetry > 0 and scan_symmetry % 6 == 0:
        return scan_symmetry
    if log:
        log_function = logger.warning if is_ts else logger.info
        log_function(f'Using a symmetry number of 3 for the rotor of {"TS" if is_ts else "species"} {label} in pivots '
                     f'{pivots}, based on the three equivalent hydrogen atoms of its XH3 group. '
                     f'The scan alone gives {scan_symmetry}.')
    return 3


def has_equivalent_xh3_top(species: ARCSpecies,
                           pivots: list[int] | str,
                           ) -> bool:
    """
    Determine whether one of the pivots of a rotor is the heavy atom of an XH3 group with equivalent hydrogen atoms.
    Other than the second pivot, the heavy atom must be bonded to exactly three hydrogen atoms of the same isotope, and
    none of them may be bonded to another atom.

    In a TS, a hydrogen atom of the group might be reacting, so the geometry must also show that none is. The three X-H
    bond lengths must be within ``XH3_MAX_BOND_LENGTH_SPREAD`` of each other, and the distance of each of the hydrogen
    atoms from any atom outside the group must exceed the sum of their covalent radii by more than
    ``XH3_MIN_PIVOT_MARGIN`` for the second pivot, and by more than ``XH3_MIN_CONTACT_MARGIN`` for all other atoms
    (all in Angstrom).

    Args:
        species (ARCSpecies): The species the rotor belongs to.
        pivots (list): The two atom indices representing the pivots, 1-indexed.

    Returns:
        bool: Whether there is such a group. ``False`` if it cannot be determined, e.g., if the 2D graph is missing,
              if the geometry of a TS is missing, or if the geometry is incomplete.
    """
    mol, xyz = species.mol, species.final_xyz or species.initial_xyz
    if mol is None or len(pivots) != 2 \
            or not all(isinstance(pivot, (int, np.integer)) and 0 < pivot <= len(mol.atoms) for pivot in pivots):
        return False
    if xyz is None and species.is_ts or xyz is not None and not is_xyz_complete(xyz, len(mol.atoms)):
        return False
    dmat = xyz_to_dmat(xyz) if species.is_ts else None
    for x_index, other_index in [(pivots[0] - 1, pivots[1] - 1), (pivots[1] - 1, pivots[0] - 1)]:
        x_atom, other_atom = mol.atoms[x_index], mol.atoms[other_index]
        top_atoms = [atom for atom in x_atom.edges if atom is not other_atom]
        if other_atom not in x_atom.edges or x_atom.is_hydrogen() or len(top_atoms) != 3 \
                or not all(atom.is_hydrogen() and len(atom.edges) == 1 for atom in top_atoms):
            continue
        h_indices = [mol.atoms.index(atom) for atom in top_atoms]
        if len({atom.element.isotope for atom in top_atoms}) > 1 \
                or xyz is not None and len({xyz['isotopes'][h_index] for h_index in h_indices}) > 1:
            continue
        if dmat is None:
            return True
        bond_lengths = [dmat[x_index][h_index] for h_index in h_indices]
        if max(bond_lengths) - min(bond_lengths) > XH3_MAX_BOND_LENGTH_SPREAD:
            continue
        radii = [get_atom_radius(symbol) for symbol in xyz['symbols']]
        margins = {i: XH3_MIN_PIVOT_MARGIN if i == other_index else XH3_MIN_CONTACT_MARGIN
                   for i in range(len(mol.atoms)) if i not in h_indices + [x_index]}
        if all(radii[i] is not None and dmat[h_index][i] > radii[h_index] + radii[i] + margin
               for h_index in h_indices for i, margin in margins.items()):
            return True
    return False


def is_xyz_complete(xyz: dict,
                    number_of_atoms: int,
                    ) -> bool:
    """
    Check that an xyz dictionary has a symbol, an isotope, and three coordinates for each atom.

    Args:
        xyz (dict): The coordinates.
        number_of_atoms (int): The expected number of atoms.

    Returns:
        bool: Whether the xyz dictionary is complete.
    """
    return isinstance(xyz, dict) \
        and all(isinstance(xyz.get(key), (list, tuple)) and len(xyz[key]) == number_of_atoms
                for key in ('symbols', 'isotopes', 'coords')) \
        and all(isinstance(coord, (list, tuple)) and len(coord) == 3 for coord in xyz['coords'])


def cyclic_prominence(values: list | np.ndarray,
                      index: int,
                      ) -> float:
    """
    The topographic prominence of the local maximum at ``index`` of a cyclic list of values: how far one must descend
    from it, in the better of the two directions, before climbing to a higher value. For the highest value (or one of
    several equally high), it is its height above the lowest value. Pass the negated values for a local minimum.

    Args:
        values (list, np.ndarray): The values, e.g., the energies of a rotor scan, as a cyclic sequence.
        index (int): The index of a local maximum in ``values``.

    Returns:
        float: The prominence.
    """
    length, top = len(values), values[index]
    bases = list()
    for step in (-1, 1):
        lowest, j = top, index
        for _ in range(length - 1):
            j = (j + step) % length
            if values[j] > top:
                break
            lowest = min(lowest, values[j])
        bases.append(lowest)
    return top - max(bases)


def cyclic_index_i_plus_1(i: int,
                          length: int,
                          ) -> int:
    """A helper function for cyclic indexing rotor scans"""
    return i + 1 if i + 1 < length else 0


def cyclic_index_i_minus_1(i: int) -> int:
    """A helper function for cyclic indexing rotor scans

    ``i - 1`` is already the correct cyclic predecessor for every ``i >= 0``: at ``i = 0`` Python's
    negative indexing makes ``-1`` the last element, which is what a cyclic scan wants. The former
    ``i - 1 if i - 1 > 0 else -1`` used a strict ``>``, so ``i = 1`` also returned ``-1`` and
    element 1 was compared against the *last* scan point instead of element 0 -- which can invent a
    spurious peak or valley at the start of a scan and trip the "peaks != valleys" guard.
    """
    return i - 1


def determine_rotor_type(rotor_path: str) -> str:
    """
    Determine whether this rotor should be treated as a HinderedRotor of a FreeRotor
    according to its maximum peak.
    """
    energies = parse_1d_scan_energies(log_file_path=rotor_path)[0]
    max_val = max(energies)
    return 'FreeRotor' if max_val < minimum_barrier else 'HinderedRotor'


def enumerate_bonds(mol: Molecule) -> dict:
    """
    A helper function for calling Molecule.enumerate_bonds.
    First, get the Kekulized molecule (get the Kekule version with alternating single and double bonds if the molecule
    is aromatic), since we don't have implementation for aromatic bond additivity corrections.

    Args:
        mol (Molecule): The 2D graph representation of the molecule.

    Returns:
        dict: Keys are bond types (elements and bond order symbol), values are number of occurrences per bond type.
    """
    mol_list = generate_kekule_structure(mol)
    if mol_list:
        return mol_list[0].enumerate_bonds()
    else:
        return mol.enumerate_bonds()


def check_xyz(xyz: dict,
              multiplicity: int,
              charge: int,
              ) -> bool:
    """
    Checks xyz for electronic consistency with the spin multiplicity and charge.

    Args:
        xyz (dict): The species coordinates.
        multiplicity (int): The species spin multiplicity.
        charge (int): The species net charge.

    Returns:
        bool: Whether the input arguments are all in agreement. True if they are.

    Raises:
        SpeciesError: If the xyz contains an unrecognized atom symbol.
    """
    electrons = count_electrons(symbols=xyz['symbols'], charge=charge)
    return is_multiplicity_parity_valid(n_electrons=electrons, multiplicity=multiplicity)


def are_coords_compliant_with_graph(xyz: dict,
                                    mol: Molecule,
                                    ) -> bool:
    """
    Check whether the Cartesian coordinates represent the same 2D connectivity as the graph.
    Bond orders are not considered here, this function checks whether the coordinates represent a bond length
    below 120% of the single bond length of the respective elements.

    Args:
        xyz (dict): The Cartesian coordinates.
        mol (Molecule): The 2D graph connectivity information.

    Returns:
        bool: Whether the coordinates are compliant with the 2D connectivity graph. ``True`` if they are.
    """
    checked_atoms = list()
    for atom_index_1, atom1 in enumerate(mol.atoms):
        if atom1.element.symbol != xyz['symbols'][atom_index_1]:
            logger.warning(f'Element order in xyz ({xyz["symbols"]}) differs from mol '
                           f'({[atom.element.symbol for atom in mol.atoms]})')
            return False
        for atom2 in atom1.edges.keys():
            atom_index_2 = mol.atoms.index(atom2)
            if atom_index_2 not in checked_atoms:
                r = calculate_distance(coords=xyz['coords'], atoms=[atom_index_1, atom_index_2])
                single_bond_r = get_single_bond_length(atom1.element.symbol, atom2.element.symbol)
                if r > single_bond_r * 1.2:
                    return False
        checked_atoms.append(atom_index_1)
    return True


def colliding_atoms(xyz: dict,
                    mol: Molecule | None = None,
                    threshold: float = 0.60,
                    ) -> bool:
    """
    Check whether atoms are too close to each other.
    A default threshold of 60% the single-bond length of two atoms is used.
    For example:
    - C-O collide at 60% * 1.43 A = 0.858 A
    - N-N collide at 60% * 1.45 A = 0.870 A
    - C-N collide at 60% * 1.47 A = 0.882 A
    - C-H collide at 60% * 1.09 A = 0.654 A
    - H-H collide at 60% * 0.60 A = 0.36 A

    Args:
        xyz (dict): The Cartesian coordinates.
        mol (Molecule, optional): The corresponding Molecule object instance with formal charge information.
        threshold (float, optional): The collision threshold to use.

    Returns:
        bool: ``True`` if they are colliding, ``False`` otherwise.
    """
    if len(xyz['symbols']) == 1:
        # monoatomic
        return False
    for i in range(len(xyz['symbols']) - 1):
        for j in range(i + 1, len(xyz['symbols'])):
            actual_r = calculate_distance(coords=xyz['coords'], atoms=[i, j], index=0)
            charge_1 = mol.atoms[i].charge if mol is not None else 0
            charge_2 = mol.atoms[j].charge if mol is not None else 0
            single_bond_r = get_single_bond_length(xyz['symbols'][i], xyz['symbols'][j], charge_1, charge_2)
            if actual_r < single_bond_r * threshold:
                return True
    return False


def get_widest_gap(xyz: dict) -> tuple[float, float] | None:
    """
    Get the widest gap that has to be bridged to connect all atoms of a geometry: the longest edge of the minimum
    spanning tree of the atoms, with the distance of two atoms relative to the sum of their covalent radii as the length
    of an edge. Of all contacts between the two parts that the gap separates it is the one with the smallest ratio,
    which is not always the shortest one in Angstroms. The ratio is about 1 for a molecule, 1.2 to 1.5 for the partial
    bond of a typical transition state, and the separation of the closest fragments for a geometry that fell apart.

    Args:
        xyz (dict): The Cartesian coordinates, without atoms at the same position.

    Returns:
        tuple[float, float] | None: The gap relative to the sum of the covalent radii and in Angstroms, both 0 for a
                                    single atom, or ``None`` if the covalent radius of an atom is not known.
    """
    radii = [get_atom_radius(symbol) for symbol in xyz['symbols']]
    if any(radius is None for radius in radii):
        return None
    if len(radii) == 1:
        return 0.0, 0.0
    dmat = xyz_to_dmat(xyz)
    ratios = dmat / np.add.outer(radii, radii)
    tree = minimum_spanning_tree(ratios).tocoo()
    edge = int(np.argmax(tree.data))
    return float(tree.data[edge]), float(dmat[tree.row[edge], tree.col[edge]])


def is_held_together(xyz: dict,
                     reference_xyz: dict,
                     max_ratio: float = 2.0,
                     max_distance: float = 3.0,
                     ) -> bool:
    """
    Check whether a geometry of a transition state is still in one piece, judged by its widest gap (see
    ``get_widest_gap``), which is a pair of atoms. It is not in one piece if the distance of these two atoms relative to
    the sum of their covalent radii exceeds both ``max_ratio`` and the ratio of the widest gap of the reference
    geometry, and their distance in Angstroms exceeds ``max_distance``. The distance is that of the pair with the
    smallest ratio between the two parts, so another pair, such as one with a hydrogen atom, may be closer than
    ``max_distance`` in a geometry that is not in one piece.

    Args:
        xyz (dict): The Cartesian coordinates to check.
        reference_xyz (dict): The Cartesian coordinates to compare with, such as the original guess.
        max_ratio (float, optional): The largest gap relative to the sum of the covalent radii.
        max_distance (float, optional): The largest distance in Angstroms of the two atoms of the gap.

    Returns:
        bool: Whether the geometry is in one piece. ``False`` if the covalent radius of an atom is not known.
    """
    gap, reference_gap = get_widest_gap(xyz), get_widest_gap(reference_xyz)
    if gap is None or reference_gap is None:
        return False
    return gap[0] <= max_ratio or gap[1] <= max_distance or gap[0] <= reference_gap[0]


def check_smiles(smiles: Any,
                 label: str | None = None,
                 ) -> None:
    """
    Check that a SMILES descriptor is a string, and raise a descriptive error if it isn't.

    A bare SMILES that spells a YAML 1.1 boolean alias (e.g., ``NO`` for hydroxylamine) used to
    reach ARC as a bool, which cannot be translated into a molecule and eventually caused an
    uninformative RecursionError. Fail here instead, naming the species.

    Args:
        smiles (Any): The SMILES descriptor to check.
        label (str, optional): The species label, used in the error message.

    Raises:
        SpeciesError: If ``smiles`` is neither ``None`` nor a string.
    """
    if smiles is None or isinstance(smiles, str):
        return
    raise SpeciesError(f'The SMILES descriptor of species {label} must be a string, '
                       f'got {smiles}, type: {type(smiles)}.\n'
                       f'If entering through a YAML file, consider adding quotation marks before and after the '
                       f'SMILES value, e.g., "NO". A bare list is read by YAML as a list, and a bare NO, ON, '
                       f'YES, or OFF is read as a boolean.')


def check_label(label: str,
                is_ts: bool = False,
                verbose: bool = False,
                ) -> tuple[str, str | None]:
    """
    Check whether a species (or reaction) label is legal, modify it if needed.

    Args:
        label (str): A label.
        is_ts (bool, optional): Whether the species label belongs to a transition state.
        verbose (bool, optional): Whether to log errors.

    Raises:
        TypeError: If the label is not a string type.
        SpeciesError: If the label is illegal and cannot be automatically fixed.

    Returns: tuple[str, str | None]
        - A legal label.
        - The original label if the label was modified, else ``None``.
    """
    if not isinstance(label, str):
        raise TypeError(f'A species label must be a string type, got {label} which is a {type(label)}.')
    if label[:2] == 'TS' and all(char.isdigit() for char in label[2:]) and not is_ts:
        raise SpeciesError(f'A non-TS species cannot be named "TS" with a subsequent index, got {label}')

    char_replacement = {'#': 't',
                        '=': 'd',
                        '(': '[',
                        ')': ']',
                        ' ': '_',
                        '%': 'c',
                        '$': 'd',
                        '*': 's',
                        '@': 'a',
                        '+': 'p',
                        }
    modified = False
    original_label = label
    for char in original_label:
        if char not in valid_chars:
            if verbose:
                logger.error(f'Label {label} contains an invalid character: "{char}"')
            if char in char_replacement.keys():
                label = label.replace(char, char_replacement[char])
            else:
                label = label.replace(char, '_')
            modified = True
    if modified:
        if verbose:
            logger.warning(f'Replaced species label.\n'
                           f'Original label was: "{original_label}".\n'
                           f'New label is: "{label}"')
    else:
        original_label = None
    return label, original_label


def check_atom_balance(entry_1: dict | str | Molecule,
                       entry_2: dict | str | Molecule,
                       verbose: bool | None = True,
                       ) -> bool:
    """
    Check whether the two entries are in atom balance.

    Args:
        entry_1 (dict | str | Molecule): Either an xyz (dict or str) or an RMG Molecule object.
        entry_2 (dict | str | Molecule): Either an xyz (dict or str) or an RMG Molecule object.
        verbose (bool | None): Whether to log the differences if found.

    Raises:
        SpeciesError: If both entries are empty.

    Returns:
        bool: Whether ``entry1`` and ``entry2`` are in atomic balance. ``True`` id they are.
    """
    if not entry_1 or not entry_2:
        raise SpeciesError(f'Cannot compare entries. Got:\n{entry_1}\nand\n{entry_2}')
    element_dict_1, element_dict_2 = dict(), dict()
    result = True

    # Count the number of each element.
    for element_dict, entry in zip([element_dict_1, element_dict_2], [entry_1, entry_2]):
        if isinstance(entry, Molecule):
            for atom in entry.atoms:
                symbol = atom.element.symbol
                element_dict[symbol] = element_dict.get(symbol, 0) + 1
        else:
            xyz = check_xyz_dict(entry)
            for symbol in xyz['symbols']:
                element_dict[symbol] = element_dict.get(symbol, 0) + 1

    # Compare elements.
    if len(list(element_dict_1.keys())) != len(list(element_dict_1.keys())):
        result = False
    if result:
        for symbol in element_dict_1.keys():
            if symbol not in list(element_dict_2.keys()):
                result = False
                break
            num_1, num_2 = element_dict_1[symbol], element_dict_2[symbol]
            if num_1 != num_2:
                result = False
                break

    if not result:
        if verbose:
            logger.error(f'\nEntries have different types or numbers of elements, got:\n'
                         f'{element_dict_1}\nand\n{element_dict_2}\n')
        return False

    return result


def split_mol(mol: Molecule) -> tuple[list[Molecule], list[list[int]]]:
    """
    Split an RMG Molecule object by connectivity gaps while retaining the relative atom order.

    Args:
        mol (Molecule): The Molecule to split.

    Returns:
        tuple[list[Molecule], list[list[int]]]:
            - Entries are molecular fragments resulting from the split.
            - Entries are lists with indices that correspond to the original atoms that were assigned to each fragment.
    """
    fragments, molecules = list(), list()
    unvisited_indices = list(range(len(mol.atoms)))
    while len(unvisited_indices):
        start = unvisited_indices[0]
        frag_indices = dfs(mol=mol, start=start, sort_result=True)
        unvisited_indices = [index for index in unvisited_indices if index not in frag_indices]
        molecules.append(Molecule(atoms=[mol.atoms[index] for index in frag_indices]))
        fragments.append(frag_indices)
    return molecules, fragments


def dict_repr_is_authoritative(species_dict: dict,
                               mol: Molecule | None = None,
                               ) -> bool:
    """
    Check whether the 2D graph of a species dictionary supersedes a graph perceived from the coordinates.

    It does when the dictionary carries a ``rmg_mol_to_dict_repr()`` mapping under the 'mol' key,
    which is written by ``ARCSpecies.as_dict()`` and stores the connectivity, the bond orders,
    the formal charges, the radical counts and the atom order of an existing object instance.
    It does not for a structure given as SMILES, InChI, or an adjacency list (including an
    adjacency list stored under the 'mol' key). It also does not when the atom IDs of ``mol``
    are not unique, which is how a mapping that ``rmg_mol_from_dict_repr()`` could not decode
    into a molecule presents itself.

    Args:
        species_dict (dict): The dictionary representation of an ARCSpecies object instance.
        mol (Molecule, optional): The graph read from ``species_dict``, if any.

    Returns:
        bool: Whether the dictionary's 2D graph supersedes a graph perceived from the coordinates.
    """
    return isinstance(species_dict.get('mol'), dict) and mol is not None and mol.atom_ids_valid()


def rmg_mol_from_dict_repr(representation: dict,
                           is_ts: bool = False,
                           ) -> Molecule | None:
    """
    Generate a dict representation of an RMG ``Molecule`` object instance.

    Args:
        representation (dict): A dict representation of an RMG ``Molecule`` object instance.
        is_ts (bool, optional): Whether the ``Molecule`` represents a TS.

    Returns:
        ``Molecule``: The corresponding RMG ``Molecule`` object instance.

    """
    mol = Molecule(multiplicity=representation['multiplicity'],
                   props=representation['props'])
    atoms = {atom_dict['id']: Atom(element=elements.get_element(value=atom_dict['element']['number'],
                                                       isotope=atom_dict['element']['isotope']),
                                   radical_electrons=atom_dict['radical_electrons'],
                                   charge=atom_dict['charge'],
                                   lone_pairs=atom_dict['lone_pairs'],
                                   id=atom_dict['id'],
                                   props=atom_dict['props'],
                                   ) for atom_dict in representation['atoms']}
    for atom_dict in representation['atoms']:
        if atom_dict['atomtype']:
            atoms[atom_dict['id']].atomtype = ATOMTYPES[atom_dict['atomtype']]
    mol.atoms = list(atoms[atom_id] for atom_id in representation['atom_order'])
    for i, atom_1 in enumerate(atoms.values()):
        for atom_2_id, bond_order in representation['atoms'][i]['edges'].items():
            bond = Bond(atom_1, atoms[atom_2_id], bond_order)
            mol.add_bond(bond)
    mol.update_atomtypes(raise_exception=False)
    mol.update_multiplicity()
    if not is_ts:
        mol.identify_ring_membership()
        mol.update_connectivity_values()
    return mol


def rmg_mol_to_dict_repr(mol: Molecule,
                         reset_atom_ids: bool = False,
                         testing: bool = False,
                         ) -> dict:
    """
    Generate a dict representation of an RMG ``Molecule`` object instance.

    Args:
        mol (Molecule): The RMG ``Molecule`` object instance.
        reset_atom_ids (bool, optional): Whether to reset the atom IDs in the .mol Molecule attribute.
                                         Useful when copying the object to avoid duplicate atom IDs between
                                         different object instances.
        testing (bool, optional): Whether this is called during a test, in which case atom IDs should be deterministic.

    Returns:
        dict: The corresponding dict representation.
    """
    mol = mol.copy(deep=True)
    if testing:
        counter = 0
        for atom in mol.atoms:
            atom.id = counter
            counter += 1
    elif len(mol.atoms) > 1 and mol.atoms[0].id == mol.atoms[1].id or reset_atom_ids:
        mol.assign_atom_ids()
    mol.update(raise_atomtype_exception=False, sort_atoms=False)
    return {'atoms': [{'element': {'number': atom.element.number,
                                   'isotope': atom.element.isotope,
                                   },
                       'radical_electrons': atom.radical_electrons,
                       'charge': atom.charge,
                       'label': atom.label,
                       'lone_pairs': atom.lone_pairs,
                       'id': atom.id,
                       'props': atom.props,
                       'atomtype': atom.atomtype.label if atom.atomtype else None,
                       'edges': {atom_2.id: bond.order
                                 for atom_2, bond in atom.edges.items()},
                       } for atom in mol.atoms],
            'multiplicity': mol.multiplicity,
            'props': mol.props,
            'atom_order': [atom.id for atom in mol.atoms]
            }
