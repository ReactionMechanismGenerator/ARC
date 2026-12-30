#!/usr/bin/env python3
# encoding: utf-8

"""
Unit tests for arc.job.adapters.ts.crest
"""

import math
import os
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from arc import constants
from arc.common import read_yaml_file, save_yaml_file
from arc.exceptions import DependencyError, JobError
from arc.job.adapters.common import default_incore_adapters, ts_adapters_by_rmg_family
from arc.job.adapters.ts import crest as crest_mod
from arc.job.adapters.ts.crest import CrestAdapter
from arc.job.adapters.ts.seed_hub import get_ts_seeds, get_wrapper_constraints
from arc.job.factory import job_factory
from arc.level import Level
from arc.reaction import ARCReaction
from arc.settings.settings import output_filenames, ts_adapters
from arc.species.converter import str_to_xyz, xyz_to_str
from arc.species.species import ARCSpecies, TSGuess

WATER_XYZ = str_to_xyz("""O 0.0 0.0 0.0
                          H 0.0 0.0 0.96
                          H 0.9 0.0 0.0""")

OH_OH_XYZ = str_to_xyz("""O 0.00000000 -0.02752832 -1.20590500
                          H 0.00000000 -0.02752832 -0.03383145
                          O 0.00000000 -0.02752832  1.12142787
                          H 0.00000000  0.90131726  1.37454478""")

OH_OH_CONSTRAINTS = {'atoms': (0, 1, 2),
                     'distance_pairs': ((0, 1), (1, 2)),
                     'angle_atoms': (0, 1, 2),
                     }

CH4_OH_SEED_XYZ = str_to_xyz("""C  0.00000000  0.00000000  0.00000000
                                H  0.00000000  0.00000000  1.30000000
                                H  1.03000000  0.00000000 -0.36000000
                                H -0.51000000 -0.89000000 -0.36000000
                                H -0.51000000  0.89000000 -0.36000000
                                O  0.00000000  0.00000000  2.58000000
                                H  0.90000000  0.00000000  2.90000000""")

CH4_OH_RESULT_XYZ = str_to_xyz("""C  0.01000000  0.00000000  0.00000000
                                  H  0.00000000  0.01000000  1.31000000
                                  H  1.04000000  0.00000000 -0.36000000
                                  H -0.51000000 -0.90000000 -0.36000000
                                  H -0.51000000  0.90000000 -0.35000000
                                  O  0.00000000  0.01000000  2.59000000
                                  H  0.91000000  0.00000000  2.90000000""")

CH4_OH_SEED = {'xyz': CH4_OH_SEED_XYZ,
               'family': 'H_Abstraction',
               'method': 'Heuristics',
               'source_adapter': 'heuristics',
               'metadata': {'reactive_atoms': {'A': 0, 'H': 1, 'B': 5}},
               }


HYDROLYSIS_FAMILIES = ('carbonyl_based_hydrolysis', 'ether_hydrolysis', 'nitrile_hydrolysis')

HYDROLYSIS_SEED_XYZ = str_to_xyz("""C  0.14934638 -1.04077992 -1.29688828
                                    O  0.14934638 -1.04077992  0.13108654
                                    C  0.14934638  0.57218659  0.84211324
                                    O -0.41188584  1.56260964  0.40276657
                                    H -0.83434378 -0.75219743 -1.68052037
                                    H  0.36843817 -2.05708179 -1.63593228
                                    H  0.92676740 -0.37254154 -1.68052028
                                    H  0.14934645  0.47946490  1.93926498
                                    O  1.84045116 -0.06034836  1.24530570
                                    H  1.33683018 -0.95702439  0.60778079
                                    H  1.85273271 -0.25279783  2.19594358""")

HYDROLYSIS_POSITIONAL_INDICES = [2, 1, 3, 8, 9, 7]

HYDROLYSIS_REACTIVE_ATOMS = {'a': 2, 'b': 1, 'o': 8, 'h1': 9}

HYDROLYSIS_DISTANCE_PAIRS = ((2, 1), (2, 8), (2, 9), (1, 8), (1, 9), (8, 9))


def make_ch4_oh_reaction() -> ARCReaction:
    """Return a CH4 + OH <=> CH3 + H2O ARCReaction."""
    return ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'),
                                  ARCSpecies(label='OH', smiles='[OH]')],
                       p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                  ARCSpecies(label='H2O', smiles='O')],
                       )


def make_hydrolysis_seed(family: str = 'carbonyl_based_hydrolysis',
                         indices=None,
                         reactive_atoms: bool = True,
                         ) -> dict:
    """
    Return a hydrolysis seed entry in the schema that get_ts_seeds() produces.

    The geometry is a methyl formate + water four-center hydrolysis TS seed, as
    heuristics.hydrolysis() generates it. Its atom roles are a=2 (the carbonyl carbon), b=1 (the
    leaving ester oxygen), e=3, o=8 (the water oxygen), h1=9 (the transferring water hydrogen) and
    d=7; atom 10 is the spectator water hydrogen. ``HYDROLYSIS_DISTANCE_PAIRS`` are all six pairwise
    separations among a, b, o and h1, zero-based.

    Args:
        family (str, optional): The hydrolysis family to label the seed with.
        indices (optional): The raw ``indices`` metadata entry. Defaults to the positional
                            ``(a, b, e, o, h1, d)`` sequence that hydrolysis() emits.
        reactive_atoms (bool, optional): Whether to also carry the named ``reactive_atoms`` dict.

    Returns:
        dict: The seed entry.
    """
    metadata = {'indices': list(HYDROLYSIS_POSITIONAL_INDICES) if indices is None else indices}
    if reactive_atoms:
        metadata['reactive_atoms'] = dict(HYDROLYSIS_REACTIVE_ATOMS)
    return {'xyz': HYDROLYSIS_SEED_XYZ,
            'family': family,
            'method': 'Heuristics',
            'source_adapter': 'heuristics',
            'metadata': metadata,
            }


def make_methyl_formate_hydrolysis_reaction() -> ARCReaction:
    """Return a methyl formate + water <=> formic acid + methanol ARCReaction."""
    return ARCReaction(r_species=[ARCSpecies(label='ester', smiles='COC=O'),
                                  ARCSpecies(label='H2O', smiles='O')],
                       p_species=[ARCSpecies(label='formicacid', smiles='C(=O)O'),
                                  ARCSpecies(label='methanol', smiles='CO')],
                       family='carbonyl_based_hydrolysis',
                       )


class CrestTestCase(unittest.TestCase):
    """A base class providing a temporary directory and CREST module-global patching."""

    def setUp(self):
        """Create a temporary directory that is removed after the test."""
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)

    def patch_crest_module(self, **overrides):
        """
        Patch the CREST module globals for the duration of the test.

        Args:
            overrides: Module global names mapped to the values to patch them with. Any global that
                       is not overridden gets a local-PBS default suitable for input generation.

        Returns:
            module: The patched ``arc.job.adapters.ts.crest`` module.
        """
        values = {'settings': {'submit_filenames': {'PBS': 'submit.sh', 'HTCondor': 'submit.sub'}},
                  'submit_scripts': {'local': {}},
                  'CREST_PATH': '/usr/bin/crest',
                  'CREST_ENV_PATH': '',
                  'SERVERS': {'local': {'cluster_soft': 'pbs', 'cpus': 4, 'memory': 8,
                                        'queues': {'testq': '24:00:00'}}},
                  }
        values.update(overrides)
        for name, value in values.items():
            patcher = patch.object(crest_mod, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return crest_mod


class TestCrestInputGeneration(CrestTestCase):
    """Tests for CREST input generation."""

    def test_creates_valid_input_files(self):
        """Ensure CREST inputs are written with the expected content and format."""
        crest_dir = crest_mod.write_crest_seed_inputs(xyz_guess=WATER_XYZ,
                                                      constraints={'atoms': (0, 1, 2),
                                                                   'distance_pairs': ((0, 1), (1, 2)),
                                                                   'angle_atoms': (0, 1, 2)},
                                                      path=os.path.join(self.tmpdir.name, 'crest_0'),
                                                      )

        coords_path = os.path.join(crest_dir, 'coords.ref')
        constraints_path = os.path.join(crest_dir, 'constraints.inp')

        self.assertTrue(os.path.exists(coords_path))
        self.assertTrue(os.path.exists(constraints_path))

        with open(coords_path) as f:
            coords = f.read().strip().splitlines()
        self.assertEqual(coords[0].strip(), '$coord')
        self.assertEqual(coords[-1].strip(), '$end')
        self.assertEqual(len(coords) - 2, len(WATER_XYZ['symbols']))

        with open(constraints_path) as f:
            constraints = f.read()
        self.assertIn('atoms: 1, 2, 3', constraints)
        self.assertIn('force constant=0.5', constraints)
        self.assertIn('reference=coords.ref', constraints)
        self.assertIn('distance: 1, 2, auto', constraints)
        self.assertIn('distance: 2, 3, auto', constraints)
        self.assertTrue(constraints.strip().endswith('$end'))

    def test_coords_ref_is_in_bohr_with_turbomole_column_order(self):
        """coords.ref holds ``x y z symbol`` lines whose coordinates are in Bohr, not Angstrom."""
        crest_dir = crest_mod.write_crest_seed_inputs(xyz_guess=WATER_XYZ,
                                                      constraints={'atoms': (0, 1, 2),
                                                                   'distance_pairs': ((0, 1), (1, 2))},
                                                      path=os.path.join(self.tmpdir.name, 'crest_0'),
                                                      )
        with open(os.path.join(crest_dir, 'coords.ref')) as f:
            lines = f.read().strip().splitlines()
        atom_lines = lines[1:-1]
        self.assertEqual(len(atom_lines), 3)

        parsed = list()
        for line, symbol in zip(atom_lines, WATER_XYZ['symbols']):
            tokens = line.split()
            self.assertEqual(len(tokens), 4)
            self.assertEqual(tokens[3], symbol.lower())
            parsed.append(tuple(float(token) for token in tokens[:3]))

        for parsed_coords, expected_coords in zip(parsed, WATER_XYZ['coords']):
            for parsed_coord, expected_coord in zip(parsed_coords, expected_coords):
                self.assertAlmostEqual(parsed_coord, expected_coord * constants.angstrom_to_bohr, places=6)

        self.assertAlmostEqual(parsed[1][2], 0.96 * constants.angstrom_to_bohr, places=6)
        self.assertNotAlmostEqual(parsed[1][2], 0.96, places=3)

    def test_h_abstraction_pins_three_distances_and_writes_no_angle(self):
        """The H-abstraction $constrain block pins A--H, H--B and A--B, which fixes the triad."""
        crest_path = crest_mod.write_crest_seed_inputs(xyz_guess=OH_OH_XYZ,
                                                       constraints=OH_OH_CONSTRAINTS,
                                                       path=os.path.join(self.tmpdir.name, 'crest_3'),
                                                       )
        with open(os.path.join(crest_path, 'constraints.inp')) as f:
            constraints_text = f.read()
        self.assertIn('distance: 1, 2, auto', constraints_text)
        self.assertIn('distance: 2, 3, auto', constraints_text)
        self.assertIn('distance: 1, 3, auto', constraints_text)
        self.assertNotIn('angle:', constraints_text)
        self.assertIn('$metadyn\n  atoms: 4\n', constraints_text)

    def test_no_metadyn_block_when_every_atom_is_reactive(self):
        """An atom-less $metadyn block is not written; the reactive zone covering all atoms is logged."""
        with self.assertLogs('arc', level='WARNING') as log:
            crest_path = crest_mod.write_crest_seed_inputs(xyz_guess=WATER_XYZ,
                                                           constraints={'atoms': (0, 1, 2),
                                                                        'distance_pairs': ((0, 1), (1, 2))},
                                                           path=os.path.join(self.tmpdir.name, 'crest_0'),
                                                           )
        with open(os.path.join(crest_path, 'constraints.inp')) as f:
            constraints_text = f.read()
        self.assertNotIn('$metadyn', constraints_text)
        self.assertIn('$constrain', constraints_text)
        self.assertTrue(constraints_text.strip().endswith('$end'))
        self.assertTrue(any('$metadyn' in message for message in log.output))

    def test_stale_crest_best_is_removed_before_launching(self):
        """A crest_best.xyz left by an earlier run must not survive into a new run's directory."""
        stale_dir = os.path.join(self.tmpdir.name, 'crest_0')
        os.makedirs(stale_dir)
        stale_path = os.path.join(stale_dir, 'crest_best.xyz')
        with open(stale_path, 'w') as f:
            f.write(f"4\nstale geometry\n{xyz_to_str(OH_OH_XYZ)}\n")

        crest_path = crest_mod.write_crest_seed_inputs(xyz_guess=OH_OH_XYZ,
                                                       constraints=OH_OH_CONSTRAINTS,
                                                       path=stale_dir,
                                                       )
        self.assertEqual(crest_path, stale_dir)
        self.assertFalse(os.path.exists(stale_path))
        self.assertTrue(os.path.isfile(os.path.join(stale_dir, 'coords.ref')))

    def test_creates_xy_distance_constraints_and_validates_completed_geometry(self):
        """Write all six XY ring distances and reject a geometry that loses one."""
        reference_xyz = str_to_xyz("""C  0.0000 0.0000  0.6670
                                      C  0.0000 0.0000 -0.6670
                                      H  0.0000 0.9210  1.2320
                                      H  0.0000 -0.9210 1.2320
                                      H  0.0000 0.9210 -1.2320
                                      H  0.0000 -0.9210 -1.2320
                                      Cl 0.0000 2.1000 -0.6670
                                      H  0.0000 1.6000  0.6670""")
        constraints = get_wrapper_constraints(
            wrapper='crest',
            reaction=types.SimpleNamespace(family='XY_Addition_MultipleBond'),
            seed={'xyz': reference_xyz,
                  'family': 'XY_Addition_MultipleBond',
                  'metadata': {'reactive_atoms': {'*1': 1, '*2': 0, '*3': 7, '*4': 6}},
                  },
        )
        self.assertEqual(constraints['atoms'], (1, 0, 7, 6))
        crest_path = crest_mod.write_crest_seed_inputs(xyz_guess=reference_xyz,
                                                       constraints=constraints,
                                                       path=os.path.join(self.tmpdir.name, 'crest_2'),
                                                       )
        with open(os.path.join(crest_path, 'constraints.inp')) as f:
            constraints_text = f.read()
        self.assertIn('atoms: 2, 1, 8, 7', constraints_text)
        for atom_1, atom_2 in ((2, 1), (2, 8), (2, 7), (1, 8), (1, 7), (8, 7)):
            self.assertIn(f'distance: {atom_1}, {atom_2}, auto', constraints_text)
        self.assertIn('atoms: 3, 4, 5, 6', constraints_text)

        crest_best_path = os.path.join(crest_path, 'crest_best.xyz')
        with open(crest_best_path, 'w') as f:
            f.write(f"8\nCREST geometry\n{xyz_to_str(reference_xyz)}\n")
        self.assertEqual(crest_mod.load_valid_crest_geometry(crest_path, reference_xyz, constraints), reference_xyz)

        dissociated_xyz = dict(reference_xyz)
        dissociated_coords = list(reference_xyz['coords'])
        dissociated_coords[6] = (0.0, 8.0, -0.6670)
        dissociated_xyz['coords'] = tuple(dissociated_coords)
        with open(crest_best_path, 'w') as f:
            f.write(f"8\nCREST geometry\n{xyz_to_str(dissociated_xyz)}\n")
        self.assertIsNone(crest_mod.load_valid_crest_geometry(crest_path, reference_xyz, constraints))

    def test_a_drifted_xy_multiple_bond_is_rejected(self):
        """Stretching the *1--*2 multiple bond fails validation even though the three forming/breaking
        distances of the seed are preserved exactly."""
        reference_xyz = str_to_xyz("""C  0.0000 0.0000  0.6670
                                      C  0.0000 0.0000 -0.6670
                                      H  0.0000 0.9210  1.2320
                                      H  0.0000 -0.9210 1.2320
                                      H  0.0000 0.9210 -1.2320
                                      H  0.0000 -0.9210 -1.2320
                                      Cl 0.0000 2.1000 -0.6670
                                      H  0.0000 1.6000  0.6670""")
        constraints = get_wrapper_constraints(
            wrapper='crest',
            reaction=types.SimpleNamespace(family='XY_Addition_MultipleBond'),
            seed={'xyz': reference_xyz,
                  'family': 'XY_Addition_MultipleBond',
                  'metadata': {'reactive_atoms': {'*1': 1, '*2': 0, '*3': 7, '*4': 6}},
                  },
        )
        anchor = reference_xyz['coords'][7]
        radius = math.dist(reference_xyz['coords'][1], anchor)
        drifted_coords = list(reference_xyz['coords'])
        drifted_coords[1] = (anchor[0], anchor[1], anchor[2] - radius)
        drifted_xyz = dict(reference_xyz, coords=tuple(drifted_coords))

        self.assertFalse(crest_mod._preserves_reactive_constraints(xyz=drifted_xyz,
                                                                   reference_xyz=reference_xyz,
                                                                   constraints=constraints,
                                                                   ))
        forming_and_breaking_only = dict(constraints, distance_pairs=((1, 7), (0, 6), (7, 6)))
        self.assertTrue(crest_mod._preserves_reactive_constraints(xyz=drifted_xyz,
                                                                  reference_xyz=reference_xyz,
                                                                  constraints=forming_and_breaking_only,
                                                                  ))

    def test_constructor_requires_reactions(self):
        """The adapter rejects a missing reaction."""
        with self.assertRaises(ValueError):
            CrestAdapter(job_type='tsg',
                         reactions=None,
                         testing=True,
                         project='test_CrestAdapter',
                         project_directory=self.tmpdir.name,
                         )


class TestCrestBackupSeeds(CrestTestCase):
    """Tests for seeding CREST from TS guesses that other adapters produced."""

    def test_get_backup_ts_seeds_selects_successful_non_crest_guesses(self):
        """The backup seed picker skips CREST/failed guesses, prefers opt_xyz, and dedups."""
        from arc.job.adapters.ts.seed_hub import get_backup_ts_seeds

        seed_geom = OH_OH_XYZ
        other_geom = str_to_xyz("""O 0.10000000 -0.02752832 -1.20590500
                                   H 0.00000000 -0.02752832 -0.03383145
                                   O 0.00000000 -0.02752832  1.12142787
                                   H 0.00000000  0.90131726  1.37454478""")

        def make_tsg(method, success, initial_xyz, opt_xyz=None):
            return types.SimpleNamespace(method=method, success=success,
                                         initial_xyz=initial_xyz, opt_xyz=opt_xyz)

        ts_guesses = [
            make_tsg('crest', True, other_geom),
            make_tsg('autotst', False, other_geom),
            make_tsg('autotst', True, other_geom, opt_xyz=seed_geom),
            make_tsg('heuristics', True, seed_geom),
        ]
        reaction = types.SimpleNamespace(family='H_Abstraction',
                                         ts_species=types.SimpleNamespace(ts_guesses=ts_guesses),
                                         )

        seeds = get_backup_ts_seeds(reaction, exclude_method='crest')
        self.assertEqual(len(seeds), 1)
        seed = seeds[0]
        self.assertEqual(seed['xyz'], seed_geom)
        self.assertEqual(seed['source_adapter'], 'autotst')
        self.assertEqual(seed['family'], 'H_Abstraction')
        self.assertEqual(seed['metadata'], {})

        self.assertEqual(get_backup_ts_seeds(types.SimpleNamespace(family='H_Abstraction')), [])
        empty_rxn = types.SimpleNamespace(family='H_Abstraction',
                                          ts_species=types.SimpleNamespace(ts_guesses=[]))
        self.assertEqual(get_backup_ts_seeds(empty_rxn), [])

    def test_backup_seed_drives_constraint_derivation_and_input_generation(self):
        """An external TS guess seeds CREST: constraints are re-derived from its geometry."""
        from arc.job.adapters.ts.seed_hub import get_backup_ts_seeds, get_wrapper_constraints

        reaction = types.SimpleNamespace(
            family='H_Abstraction',
            ts_species=types.SimpleNamespace(ts_guesses=[
                types.SimpleNamespace(method='autotst', success=True,
                                      initial_xyz=OH_OH_XYZ, opt_xyz=None),
            ]),
        )

        seeds = get_backup_ts_seeds(reaction, exclude_method='crest')
        self.assertEqual(len(seeds), 1)
        constraints = get_wrapper_constraints(wrapper='crest', reaction=reaction, seed=seeds[0])
        self.assertIsNotNone(constraints)
        self.assertIn('atoms', constraints)
        self.assertIn('distance_pairs', constraints)
        self.assertIn('angle_atoms', constraints)

        crest_path = crest_mod.write_crest_seed_inputs(xyz_guess=seeds[0]['xyz'],
                                                       constraints=constraints,
                                                       path=os.path.join(self.tmpdir.name, 'crest_0'),
                                                       )
        self.assertTrue(os.path.exists(os.path.join(crest_path, 'coords.ref')))
        with open(os.path.join(crest_path, 'constraints.inp')) as f:
            constraints_text = f.read()
        self.assertIn('atoms:', constraints_text)
        self.assertIn('reference=coords.ref', constraints_text)
        self.assertIn('$metadyn', constraints_text)



class TestCrestGating(CrestTestCase):
    """Tests for the reactive-core gate and the seed cap."""

    @staticmethod
    def make_rxn(family, reactant_atom_counts):
        """Return a minimal reaction stand-in carrying a family and reactant atom counts."""
        return types.SimpleNamespace(
            family=family,
            r_species=[types.SimpleNamespace(number_of_atoms=n) for n in reactant_atom_counts],
        )

    def test_tiny_system_gate_skips_crest_only_for_whole_molecule_core(self):
        """CREST is gated off only when at most one atom sits outside the constrained reactive core.

        For an H-abstraction, 5 atoms (2 spectators) is the first case that must not be gated off.
        The XY-addition core is the four *1-*4 atoms CREST constrains, so a 4- or 5-atom system has
        no spectator to sample, while C2H4 + HCl (8 atoms) has four and must not be gated off.
        """
        self.assertTrue(crest_mod._crest_reactive_core_covers_molecule(self.make_rxn('H_Abstraction', [2, 2])))
        self.assertTrue(crest_mod._crest_reactive_core_covers_molecule(self.make_rxn('H_Abstraction', [1, 2])))
        self.assertFalse(crest_mod._crest_reactive_core_covers_molecule(self.make_rxn('H_Abstraction', [3, 2])))
        self.assertFalse(crest_mod._crest_reactive_core_covers_molecule(self.make_rxn('H_Abstraction', [5, 2])))
        self.assertFalse(crest_mod._crest_reactive_core_covers_molecule(self.make_rxn('H_Abstraction', [None, 2])))
        self.assertTrue(
            crest_mod._crest_reactive_core_covers_molecule(self.make_rxn('XY_Addition_MultipleBond', [2, 2]))
        )
        self.assertTrue(
            crest_mod._crest_reactive_core_covers_molecule(self.make_rxn('XY_Addition_MultipleBond', [3, 2]))
        )
        self.assertFalse(
            crest_mod._crest_reactive_core_covers_molecule(self.make_rxn('XY_Addition_MultipleBond', [6, 2]))
        )
        self.assertFalse(
            crest_mod._crest_reactive_core_covers_molecule(self.make_rxn('XY_Addition_MultipleBond', [None, 2]))
        )

    def test_tiny_system_gate_covers_the_four_center_hydrolysis_core(self):
        """A hydrolysis core of four atoms is gated off only when at most one spectator remains.

        5 atoms (1 spectator outside the a/b/o/h1 core) is gated off; 6 atoms, e.g. HCN + H2O, is
        the smallest real substrate and must not be gated off.
        """
        for family in HYDROLYSIS_FAMILIES:
            self.assertTrue(crest_mod._crest_reactive_core_covers_molecule(self.make_rxn(family, [2, 3])),
                            msg=f'{family} was not gated off at 5 atoms.')
            self.assertTrue(crest_mod._crest_reactive_core_covers_molecule(self.make_rxn(family, [1, 3])))
            self.assertFalse(crest_mod._crest_reactive_core_covers_molecule(self.make_rxn(family, [3, 3])),
                             msg=f'{family} was wrongly gated off at 6 atoms.')
            self.assertFalse(crest_mod._crest_reactive_core_covers_molecule(self.make_rxn(family, [8, 3])))
            self.assertFalse(crest_mod._crest_reactive_core_covers_molecule(self.make_rxn(family, [None, 3])))
        self.assertFalse(crest_mod._crest_reactive_core_covers_molecule(self.make_rxn('intra_H_migration', [2, 3])))

    def test_select_diverse_seeds_keeps_distinct_geometries(self):
        """The seed selector keeps geometrically distinct seeds and drops near-duplicates.

        A rigidly translated or rotated copy of a seed is a duplicate of it, not a distinct seed,
        so the survivors of a cap are the reference seed and the one whose internal geometry differs.
        """
        def make_seed(coords):
            return {'xyz': {'symbols': WATER_XYZ['symbols'], 'isotopes': WATER_XYZ['isotopes'],
                            'coords': tuple(tuple(float(value) for value in atom) for atom in coords)}}

        reference = np.array(WATER_XYZ['coords'])
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        bent = reference.copy()
        bent[2] = (0.0, 0.0, -0.9)
        seeds = [make_seed(reference),
                 make_seed(reference + 5.0),
                 make_seed(reference @ rotation.T),
                 make_seed(bent),
                 make_seed(reference + 0.001),
                 ]
        selected = crest_mod._select_diverse_seeds(seeds=seeds, max_seeds=2)
        self.assertEqual(selected, [seeds[0], seeds[3]])

        self.assertEqual(crest_mod._select_diverse_seeds(seeds=seeds, max_seeds=10), seeds)

        incomparable = [{'xyz': WATER_XYZ}, {'xyz': OH_OH_XYZ}, {'xyz': WATER_XYZ}]
        self.assertEqual(crest_mod._select_diverse_seeds(seeds=incomparable, max_seeds=2), incomparable[:2])


class TestCrestReactiveConstraints(CrestTestCase):
    """Tests for the check that a completed geometry preserves the reactive zone of its seed."""

    def test_a_dissociated_reactive_triad_is_rejected(self):
        """Do not accept a crest_best.xyz whose acceptor has separated from the transferring H."""
        dissociated_xyz = str_to_xyz("""O -1.1644 0.0000 0.0000
                                        H  0.0000 0.0000 0.0000
                                        O  4.9000 0.0000 0.0000
                                        H  5.8703 0.0000 0.0000""")
        zeus_bad_xyz = str_to_xyz("""O -0.71236464  0.03765902 -0.02937463
                                     H -0.60136223 -0.77534746  0.43444583
                                     O  0.69301187  0.05895500  0.02917997
                                     H  0.90856791 -0.75830305 -0.43135588""")
        crest_path = os.path.join(self.tmpdir.name, 'crest_0')
        os.makedirs(crest_path)
        crest_best_path = os.path.join(crest_path, 'crest_best.xyz')

        def load(xyz):
            with open(crest_best_path, 'w') as f:
                f.write(f"4\nCREST geometry\n{xyz_to_str(xyz)}\n")
            return crest_mod.load_valid_crest_geometry(crest_path, OH_OH_XYZ, OH_OH_CONSTRAINTS)

        self.assertIsNone(load(dissociated_xyz))
        self.assertIsNone(load(zeus_bad_xyz))
        self.assertEqual(load(OH_OH_XYZ), OH_OH_XYZ)

    def test_preserves_reactive_constraints_holds_the_restrained_distances_tightly(self):
        """A restrained distance may drift by less than 0.15 A; the unrestrained A--H--B angle is not checked.

        The A--B separation of an H-abstraction is restrained alongside A--H and H--B, so a triad bent
        to 160 degrees (which changes A--B by 0.04 A) is accepted while one folded to 120 degrees
        (0.31 A) is rejected.
        """
        def moved(index, position):
            coords = list(OH_OH_XYZ['coords'])
            coords[index] = position
            return dict(OH_OH_XYZ, coords=tuple(coords))

        def shifted(index, shift):
            return moved(index, tuple(coordinate + delta for coordinate, delta in zip(OH_OH_XYZ['coords'][index],
                                                                                        shift)))

        self.assertAlmostEqual(crest_mod.MAX_RESTRAINED_DISTANCE_DEVIATION, 0.15, delta=1e-9)
        for shift, expected in (((0.0, 0.0, -0.05), True),
                                ((0.0, 0.0, -0.10), True),
                                ((0.0, 0.0, -0.20), False),
                                ((0.0, 0.0, -0.30), False),
                                ):
            with self.subTest(shift=shift):
                self.assertEqual(crest_mod._preserves_reactive_constraints(xyz=shifted(0, shift),
                                                                           reference_xyz=OH_OH_XYZ,
                                                                           constraints=OH_OH_CONSTRAINTS),
                                 expected)
        hydrogen = OH_OH_XYZ['coords'][1]
        h_b_distance = OH_OH_XYZ['coords'][2][2] - hydrogen[2]
        for angle, expected in ((160.0, True), (120.0, False)):
            with self.subTest(angle=angle):
                bend = math.radians(180.0 - angle)
                acceptor = (hydrogen[0] + h_b_distance * math.sin(bend),
                            hydrogen[1],
                            hydrogen[2] + h_b_distance * math.cos(bend))
                self.assertEqual(crest_mod._preserves_reactive_constraints(xyz=moved(2, acceptor),
                                                                           reference_xyz=OH_OH_XYZ,
                                                                           constraints=OH_OH_CONSTRAINTS),
                                 expected)
        coincident = moved(2, OH_OH_XYZ['coords'][1])
        self.assertFalse(crest_mod._preserves_reactive_constraints(xyz=coincident,
                                                                   reference_xyz=OH_OH_XYZ,
                                                                   constraints={'atoms': (0, 1, 2),
                                                                                'distance_pairs': tuple(),
                                                                                'angle_atoms': (0, 1, 2)}))

    def test_preserves_reactive_constraints_validates_indices(self):
        """Malformed constraint indices are rejected rather than trusted."""
        valid = {'atoms': (0, 1, 2), 'distance_pairs': ((0, 1), (1, 2))}
        self.assertTrue(crest_mod._preserves_reactive_constraints(xyz=OH_OH_XYZ,
                                                                  reference_xyz=OH_OH_XYZ,
                                                                  constraints=valid))
        for constraints in [{'atoms': (0, 1, 1), 'distance_pairs': ((0, 1),)},
                            {'atoms': (0, 1, 9), 'distance_pairs': ((0, 1),)},
                            {'atoms': (0, 1, -1), 'distance_pairs': ((0, 1),)},
                            {'atoms': tuple(), 'distance_pairs': tuple()},
                            {'atoms': (0, 1, 2), 'distance_pairs': ((0, 3),)},
                            {'atoms': (0, 1, 2), 'distance_pairs': ((0, 1, 2),)},
                            ]:
            self.assertFalse(crest_mod._preserves_reactive_constraints(xyz=OH_OH_XYZ,
                                                                       reference_xyz=OH_OH_XYZ,
                                                                       constraints=constraints),
                             msg=f'{constraints} should have been rejected')



class TestCrestHydrolysisConstraints(CrestTestCase):
    """Tests for the four-center hydrolysis CREST constraint specification."""

    def test_six_distance_pairs_for_every_hydrolysis_family(self):
        """Each hydrolysis family pins all six pairwise distances among a, b, o and h1."""
        for family in HYDROLYSIS_FAMILIES:
            rxn = types.SimpleNamespace(family=family)
            constraints = get_wrapper_constraints(wrapper='crest',
                                                  reaction=rxn,
                                                  seed=make_hydrolysis_seed(family=family),
                                                  )
            self.assertIsNotNone(constraints, msg=f'No CREST constraints were built for {family}.')
            self.assertEqual(constraints['atoms'], (2, 1, 8, 9))
            self.assertEqual(len(constraints['distance_pairs']), 6)
            self.assertEqual({frozenset(pair) for pair in constraints['distance_pairs']},
                             {frozenset(pair) for pair in HYDROLYSIS_DISTANCE_PAIRS})
            self.assertNotIn('angle_atoms', constraints)

    def test_six_pairs_are_derived_from_the_positional_metadata_alone(self):
        """A seed carrying only the positional indices still yields the full six-distance core."""
        seed = make_hydrolysis_seed(reactive_atoms=False)
        self.assertNotIn('reactive_atoms', seed['metadata'])
        constraints = get_wrapper_constraints(wrapper='crest',
                                              reaction=types.SimpleNamespace(family='carbonyl_based_hydrolysis'),
                                              seed=seed,
                                              )
        self.assertEqual(constraints['atoms'], (2, 1, 8, 9))
        self.assertEqual({frozenset(pair) for pair in constraints['distance_pairs']},
                         {frozenset(pair) for pair in HYDROLYSIS_DISTANCE_PAIRS})

    def test_seed_metadata_gains_the_named_reactive_atom_dict(self):
        """get_ts_seeds() converts the positional hydrolysis indices into a named role dict."""
        rxn = types.SimpleNamespace(family='ether_hydrolysis')
        with patch('arc.job.adapters.ts.heuristics.hydrolysis',
                   return_value=([HYDROLYSIS_SEED_XYZ],
                                 ['ether_hydrolysis'],
                                 [list(HYDROLYSIS_POSITIONAL_INDICES)])):
            seeds = get_ts_seeds(reaction=rxn, base_adapter='heuristics')
        self.assertEqual(len(seeds), 1)
        self.assertEqual(seeds[0]['metadata']['reactive_atoms'], HYDROLYSIS_REACTIVE_ATOMS)
        self.assertEqual(seeds[0]['metadata']['indices'], HYDROLYSIS_POSITIONAL_INDICES)

    def test_seed_metadata_accepts_an_already_named_index_mapping(self):
        """A hydrolysis generator emitting a role-keyed mapping is honoured as-is."""
        named = {'a': 2, 'b': 1, 'e': 3, 'o': 8, 'h1': 9, 'd': 7}
        rxn = types.SimpleNamespace(family='nitrile_hydrolysis')
        with patch('arc.job.adapters.ts.heuristics.hydrolysis',
                   return_value=([HYDROLYSIS_SEED_XYZ], ['nitrile_hydrolysis'], [named])):
            seeds = get_ts_seeds(reaction=rxn, base_adapter='heuristics')
        self.assertEqual(seeds[0]['metadata']['reactive_atoms'], HYDROLYSIS_REACTIVE_ATOMS)
        constraints = get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seeds[0])
        self.assertEqual(constraints['atoms'], (2, 1, 8, 9))

    def test_constraints_are_none_for_missing_or_malformed_metadata(self):
        """A hydrolysis seed whose roles cannot be resolved yields no constraints, with a warning."""
        rxn = types.SimpleNamespace(family='carbonyl_based_hydrolysis')
        broken_metadata = [None,
                           {},
                           {'indices': None},
                           {'indices': [2, 1, 8]},
                           {'indices': {'a': 2, 'b': 1, 'o': 8}},
                           {'indices': [2, 1, 3, 8, 99, 7]},
                           {'indices': [2, 1, 3, 8, 8, 7]},
                           {'indices': [2, 1, 3, 9, 8, 7]},
                           {'reactive_atoms': {'a': 2, 'b': 1, 'o': 9, 'h1': 8}},
                           {'reactive_atoms': {'A': 2, 'H': 9, 'B': 1}},
                           ]
        for metadata in broken_metadata:
            seed = {'xyz': HYDROLYSIS_SEED_XYZ,
                    'family': 'carbonyl_based_hydrolysis',
                    'metadata': metadata,
                    }
            with self.assertLogs('arc', level='WARNING'):
                constraints = get_wrapper_constraints(wrapper='crest', reaction=rxn, seed=seed)
            self.assertIsNone(constraints, msg=f'Metadata {metadata!r} should not yield constraints.')

    def test_constraints_inp_holds_one_based_indices(self):
        """A hydrolysis seed round trips into a $constrain block of six one-based distances."""
        constraints = get_wrapper_constraints(wrapper='crest',
                                              reaction=types.SimpleNamespace(family='carbonyl_based_hydrolysis'),
                                              seed=make_hydrolysis_seed(),
                                              )
        crest_path = crest_mod.write_crest_seed_inputs(xyz_guess=HYDROLYSIS_SEED_XYZ,
                                                       constraints=constraints,
                                                       path=os.path.join(self.tmpdir.name, 'crest_hydro'),
                                                       )
        with open(os.path.join(crest_path, 'constraints.inp')) as f:
            constraints_text = f.read()

        self.assertIn('atoms: 3, 2, 9, 10\n', constraints_text)
        for atom_1, atom_2 in HYDROLYSIS_DISTANCE_PAIRS:
            self.assertIn(f'distance: {atom_1 + 1}, {atom_2 + 1}, auto', constraints_text,
                          msg=f'The {atom_1}--{atom_2} distance is missing from:\n{constraints_text}')
        self.assertEqual(constraints_text.count('distance:'), 6)
        self.assertNotIn('angle:', constraints_text)
        self.assertIn('$metadyn\n  atoms: 1, 4, 5, 6, 7, 8, 11\n', constraints_text)
        self.assertNotIn('distance: 2, 1,', constraints_text)
        self.assertNotIn('distance: 8, 9,', constraints_text)

    def test_a_hydrolysis_geometry_survives_the_reactive_constraint_check(self):
        """The six-distance core accepts the seed geometry and rejects a dissociated one."""
        constraints = get_wrapper_constraints(wrapper='crest',
                                              reaction=types.SimpleNamespace(family='nitrile_hydrolysis'),
                                              seed=make_hydrolysis_seed(family='nitrile_hydrolysis'),
                                              )
        self.assertTrue(crest_mod._preserves_reactive_constraints(xyz=HYDROLYSIS_SEED_XYZ,
                                                                  reference_xyz=HYDROLYSIS_SEED_XYZ,
                                                                  constraints=constraints,
                                                                  ))
        dissociated_coords = list(HYDROLYSIS_SEED_XYZ['coords'])
        dissociated_coords[8] = (9.0, -0.06034836, 1.24530570)
        dissociated_xyz = dict(HYDROLYSIS_SEED_XYZ, coords=tuple(dissociated_coords))
        self.assertFalse(crest_mod._preserves_reactive_constraints(xyz=dissociated_xyz,
                                                                   reference_xyz=HYDROLYSIS_SEED_XYZ,
                                                                   constraints=constraints,
                                                                   ))


LOCAL_SERVER = {'cluster_soft': 'PBS', 'un': 'tester', 'cpus': 8, 'memory': 64, 'queues': {'testq': '24:00:00'}}
SUBMIT_FILENAMES = {'PBS': 'submit.sh', 'HTCondor': 'submit.sub', 'Slurm': 'submit.sl'}
WALL_TIME_KILL_LINE = '=>> PBS: job killed: walltime 7800 exceeded limit 7200\n'


def make_distinct_seeds(count: int, step: float = 0.5, seed: dict = None) -> list:
    """
    Return ``count`` seed entries whose geometries differ from one another.

    Args:
        count (int): The number of seed entries.
        step (float, optional): The coordinate shift, in Angstrom, between successive seeds.
        seed (dict, optional): The seed entry to derive them from, the CH4 + OH seed by default.

    Returns:
        list: The seed entries.
    """
    seed = seed or CH4_OH_SEED
    seeds = list()
    for index in range(count):
        coords = tuple(tuple(coord + step * index for coord in atom_coords) for atom_coords in seed['xyz']['coords'])
        seeds.append(dict(seed, xyz={'symbols': seed['xyz']['symbols'],
                                     'isotopes': seed['xyz']['isotopes'],
                                     'coords': coords,
                                     }))
    return seeds


class CrestQueueTestCase(CrestTestCase):
    """A base class holding a CH4 + OH CREST adapter on a local PBS server that is never really contacted."""

    def setUp(self):
        """Build a CH4 + OH reaction with a TS species, a local PBS server, and a CREST adapter on them."""
        super().setUp()
        self.use_local_server(dict(LOCAL_SERVER))
        self.rxn = make_ch4_oh_reaction()
        self.rxn.ts_species = ARCSpecies(label='TS', is_ts=True, charge=0, multiplicity=2)
        self.adapter = self.make_adapter(self.rxn)

    def use_local_server(self, local_server: dict, **overrides) -> dict:
        """
        Make both the CREST module and the job adapter base class see the same local server.

        Args:
            local_server (dict): The ``servers['local']`` entry.
            overrides: Further CREST module globals to patch, see :meth:`patch_crest_module`.

        Returns:
            dict: The servers dictionary in effect.
        """
        servers = {'local': local_server}
        self.patch_crest_module(SERVERS=servers,
                                settings={'submit_filenames': dict(SUBMIT_FILENAMES),
                                          't_max_format': {'PBS': 'hours', 'HTCondor': 'hours', 'Slurm': 'days'}},
                                **overrides)
        for name, value in (('arc.job.adapter.servers', servers),
                            ('arc.job.adapter.submit_filenames', dict(SUBMIT_FILENAMES)),
                            ):
            patcher = patch(name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return servers

    def make_adapter(self, rxn: ARCReaction, **kwargs) -> CrestAdapter:
        """
        Build a CREST adapter writing into the temporary directory.

        Args:
            rxn (ARCReaction): The reaction.
            kwargs: Further constructor arguments.

        Returns:
            CrestAdapter: The adapter.
        """
        return CrestAdapter(job_type='tsg',
                            reactions=[rxn],
                            tsg=0,
                            testing=True,
                            project='test_CrestAdapter',
                            project_directory=self.tmpdir.name,
                            **kwargs)

    def execute(self, seeds=None, backup_seeds=None, adapter=None, job_id='4242'):
        """
        Execute the adapter with the seed builders and the submission patched.

        Args:
            seeds (list, optional): What ``get_ts_seeds()`` returns, the CH4 + OH seed by default.
            backup_seeds (list, optional): What ``get_backup_ts_seeds()`` returns, nothing by default.
            adapter (CrestAdapter, optional): The adapter, ``self.adapter`` by default.
            job_id (str, optional): The id the queue gives the submitted job.

        Returns:
            MagicMock: The patched ``submit_job``.
        """
        seeds = [CH4_OH_SEED] if seeds is None else seeds
        with patch.object(crest_mod, 'engine_unavailable_reason', return_value=None), \
                patch.object(crest_mod, 'get_ts_seeds', return_value=list(seeds)), \
                patch.object(crest_mod, 'get_backup_ts_seeds', return_value=list(backup_seeds or [])), \
                patch('arc.job.adapter.submit_job', return_value=('running', job_id)) as submit:
            (adapter or self.adapter).execute()
        return submit

    def read_manifest(self) -> dict:
        """Return the seed manifest the adapter wrote."""
        return read_yaml_file(os.path.join(self.adapter.local_path, 'crest_seeds.yml'))

    def read_output(self, adapter=None) -> list:
        """Return the content of the ``output.yml`` the adapter wrote."""
        return read_yaml_file((adapter or self.adapter).local_path_to_output_file)

    def write_crest_best(self, xyz: dict, directory: str = 'crest_0') -> str:
        """
        Write a ``crest_best.xyz`` into a seed directory.

        Args:
            xyz (dict): The geometry.
            directory (str, optional): The seed directory name.

        Returns:
            str: The path of the file.
        """
        path = os.path.join(self.adapter.local_path, directory, 'crest_best.xyz')
        with open(path, 'w') as f:
            f.write(f"{len(xyz['symbols'])}\nCREST geometry\n{xyz_to_str(xyz)}\n")
        return path

    def determine_status(self, adapter=None, server_status: str = 'done') -> None:
        """
        Run the adapter's status determination as the Scheduler does once the queue reports the job.

        Args:
            adapter (CrestAdapter, optional): The adapter, ``self.adapter`` by default.
            server_status (str, optional): What the queue reports for the job.
        """
        with patch.object(CrestAdapter, '_check_job_server_status', return_value=server_status):
            (adapter or self.adapter).determine_job_status()

    def snapshot(self, path: str) -> dict:
        """Return the size and modification time of every file under ``path``."""
        return {os.path.join(root, name): (os.stat(os.path.join(root, name)).st_mtime_ns,
                                           os.stat(os.path.join(root, name)).st_size)
                for root, _, names in os.walk(path) for name in names}


class TestCrestQueueJob(CrestQueueTestCase):
    """Tests for CREST as one Scheduler-tracked queue job per reaction."""

    def test_crest_is_a_queue_adapter(self):
        """CREST is not an in-core adapter, defaults to the local queue, and names its output output.yml."""
        self.assertNotIn('crest', default_incore_adapters)
        self.assertEqual(output_filenames['crest'], 'output.yml')
        self.assertEqual(self.adapter.execution_type, 'queue')
        self.assertEqual(self.adapter.server, 'local')
        self.assertEqual(self.adapter.cpu_cores, LOCAL_SERVER['cpus'])
        self.assertEqual(os.path.basename(self.adapter.local_path_to_output_file), 'output.yml')

    def test_a_solvated_level_warns_and_names_the_dropped_model(self):
        """CREST gives a guess refined later at the user's level, so a dropped solvation model warns, not raises."""
        with self.assertLogs('arc', level='WARNING') as cm:
            adapter = self.make_adapter(self.rxn, level=Level(method='gfn2', solvation_method='alpb',
                                                              solvent='water'))
        messages = [m for m in cm.output if 'alpb' in m]
        self.assertEqual(len(messages), 1)
        self.assertIn('CrestAdapter', messages[0])
        self.assertIn('water', messages[0])
        self.assertEqual(adapter.execution_type, 'queue')

    def test_the_job_time_limit_covers_the_wall_time_and_is_stable_across_restarts(self):
        """The queue walltime is the per-seed timeout plus a margin, and rebuilding the adapter keeps it."""
        limit = (crest_mod.MAX_CREST_WALL_TIME_SECONDS + crest_mod.CREST_WALL_TIME_MARGIN_SECONDS) / 3600
        self.assertAlmostEqual(self.make_adapter(self.rxn, max_job_time=120).max_job_time, limit)
        self.assertAlmostEqual(self.adapter.max_job_time, limit)
        self.assertAlmostEqual(self.make_adapter(self.rxn, max_job_time=0.5).max_job_time, 0.5)
        restored = self.make_adapter(self.rxn, max_job_time=self.adapter.max_job_time)
        self.assertAlmostEqual(restored.max_job_time, limit)
        self.assertEqual(self.adapter.get_crest_wall_time_seconds(), crest_mod.MAX_CREST_WALL_TIME_SECONDS)
        self.assertEqual(self.make_adapter(self.rxn, max_job_time=0.5).get_crest_wall_time_seconds(),
                         1800 - crest_mod.CREST_WALL_TIME_MARGIN_SECONDS)

    def test_execute_incore_raises(self):
        """CREST has no in-core mode."""
        with self.assertRaises(JobError):
            self.adapter.execute_incore()

    def test_execute_queue_submits_once_and_returns(self):
        """One queue job is submitted for the reaction and nothing waits for it or polls the queue."""
        seeds = make_distinct_seeds(2)
        with patch('time.sleep', side_effect=AssertionError('The adapter slept.')), \
                patch('arc.job.adapter.check_job_status', side_effect=AssertionError('The queue was polled.')), \
                patch('arc.job.local.check_job_status', side_effect=AssertionError('The queue was polled.')):
            submit = self.execute(seeds=seeds)
        submit.assert_called_once_with(path=self.adapter.local_path)
        self.assertEqual(self.adapter.job_id, '4242')
        self.assertEqual(self.adapter.job_status[0], 'running')
        self.assertFalse(os.path.exists(self.adapter.local_path_to_output_file))

        local_path = self.adapter.local_path
        for directory in ('crest_0', 'crest_1'):
            self.assertTrue(os.path.isfile(os.path.join(local_path, directory, 'coords.ref')))
            self.assertTrue(os.path.isfile(os.path.join(local_path, directory, 'constraints.inp')))
        self.assertFalse(os.path.exists(os.path.join(local_path, 'crest_2')))

        manifest = self.read_manifest()
        self.assertEqual(manifest['reaction_label'], self.rxn.label)
        self.assertEqual(manifest['charge'], 0)
        self.assertEqual(manifest['multiplicity'], 2)
        self.assertEqual(manifest['threads_per_seed'], 4)
        self.assertEqual(manifest['wall_time_seconds'], crest_mod.MAX_CREST_WALL_TIME_SECONDS)
        self.assertEqual([seed['directory'] for seed in manifest['seeds']], ['crest_0', 'crest_1'])
        self.assertEqual(manifest['seeds'][0]['family'], 'H_Abstraction')
        self.assertEqual(manifest['seeds'][0]['source_method'], 'Heuristics')
        self.assertEqual(manifest['seeds'][0]['constraints']['atoms'], [0, 1, 5])
        self.assertEqual(str_to_xyz(manifest['seeds'][0]['seed_xyz'])['symbols'], CH4_OH_SEED_XYZ['symbols'])

        with open(os.path.join(local_path, 'crest_seeds.sh')) as f:
            runner = f.read()
        timeout_lines = [line for line in runner.splitlines() if 'timeout' in line]
        self.assertEqual(len(timeout_lines), 2)
        for index, line in enumerate(timeout_lines):
            self.assertIn(f'cd crest_{index} && timeout 7200 /usr/bin/crest coords.ref --cinp constraints.inp '
                          f'--noreftopo -T 4 --uhf 1 > crest.out 2>&1', line)
            self.assertTrue(line.endswith('&'))
        self.assertNotIn('--chrg', runner)
        self.assertLess(runner.index('touch initial_time'), runner.index('timeout'))
        self.assertLess(runner.index('\nwait'), runner.index('touch final_time'))

        with open(os.path.join(local_path, 'submit.sh')) as f:
            submit_script = f.read()
        self.assertIn('#PBS -l walltime=2:10:00', submit_script)
        self.assertIn(f'ncpus=8:mem={self.adapter.submit_script_memory}mb', submit_script)
        self.assertIn('#PBS -q testq', submit_script)
        self.assertIn('./crest_seeds.sh', submit_script)

    def test_the_threads_are_split_evenly_across_the_seeds(self):
        """The local server's cpus are shared by the seeds, and no seed gets fewer than one thread."""
        for seeds_count, expected in ((1, 8), (3, 2), (8, 1)):
            with self.subTest(seeds=seeds_count):
                rxn = make_ch4_oh_reaction()
                rxn.ts_species = ARCSpecies(label=f'TS{seeds_count}', is_ts=True, charge=0, multiplicity=2)
                adapter = self.make_adapter(rxn)
                self.execute(seeds=make_distinct_seeds(seeds_count), adapter=adapter)
                manifest = read_yaml_file(os.path.join(adapter.local_path, 'crest_seeds.yml'))
                self.assertEqual(manifest['threads_per_seed'], expected)
                with open(os.path.join(adapter.local_path, 'crest_seeds.sh')) as f:
                    runner = f.read()
                self.assertEqual(runner.count(f'-T {expected} '), seeds_count)

    def test_the_command_carries_the_charge_and_the_unpaired_electrons(self):
        """--chrg and --uhf are written for a charged open-shell system and omitted otherwise."""
        self.assertEqual(crest_mod.crest_command(crest_exe='crest', threads=2),
                         'crest coords.ref --cinp constraints.inp --noreftopo -T 2')
        self.assertEqual(crest_mod.crest_command(crest_exe='/opt/crest', threads=3, charge=-1, multiplicity=2),
                         '/opt/crest coords.ref --cinp constraints.inp --noreftopo -T 3 --chrg -1 --uhf 1')

    def test_a_crest_with_an_environment_activates_it_in_the_runner(self):
        """An environment activation line is run before crest, which is then called by name."""
        self.use_local_server(dict(LOCAL_SERVER), CREST_PATH=None,
                              CREST_ENV_PATH='source /opt/conda.sh && conda activate crest_env')
        self.execute()
        with open(os.path.join(self.adapter.local_path, 'crest_seeds.sh')) as f:
            runner = f.read()
        self.assertIn('conda activate crest_env', runner)
        self.assertNotIn('export PATH=', runner)
        self.assertIn(' timeout 7200 crest coords.ref', runner)

    def test_a_discovered_crest_runs_with_its_own_directory_first_on_path(self):
        """A crest without an environment activation line runs with its own bin directory first on PATH."""
        crest_bin = '/home/u/.conda/envs/crest_env/bin'
        self.use_local_server(dict(LOCAL_SERVER), CREST_PATH=None, CREST_ENV_PATH=None)
        with patch.object(crest_mod, 'get_crest_paths', return_value=(f'{crest_bin}/crest', '')):
            self.execute()
        with open(os.path.join(self.adapter.local_path, 'crest_seeds.sh')) as f:
            runner = f.read()
        self.assertIn(f'export PATH="{crest_bin}:$PATH"', runner)
        self.assertLess(runner.index('export PATH='), runner.index(f'{crest_bin}/crest coords.ref'))

    def test_no_usable_seed_writes_an_empty_output_and_submits_nothing(self):
        """A reaction without a seed ends on its first poll with an empty guess list and no rerun."""
        with self.assertLogs('arc', level='WARNING') as log:
            submit = self.execute(seeds=[])
        submit.assert_not_called()
        self.assertIsNone(self.adapter.job_id)
        self.assertEqual(self.read_output(), list())
        self.assertEqual(self.adapter.job_status[0], 'done')
        self.assertEqual(self.adapter.job_status[1]['status'], 'done')
        self.assertFalse(os.path.exists(os.path.join(self.adapter.local_path, 'crest_seeds.sh')))
        self.assertTrue(any('failed to generate any seed' in message for message in log.output), msg=log.output)

    def test_unavailable_crest_raises_dependency_error_before_submitting(self):
        """An unusable CREST costs the adapter before anything is written or submitted."""
        with patch.object(crest_mod, 'engine_unavailable_reason', return_value='no crest was found'), \
                patch('arc.job.adapter.submit_job') as submit:
            with self.assertRaisesRegex(DependencyError, 'no crest was found'):
                self.adapter.execute()
        submit.assert_not_called()
        self.assertEqual(os.listdir(self.adapter.local_path), list())

    def test_the_seeds_are_capped_to_the_most_distinct_ones(self):
        """Only MAX_CREST_SEEDS seeds are written, and dropping the rest is logged."""
        seeds = make_distinct_seeds(crest_mod.MAX_CREST_SEEDS * 3, step=0.05)
        with self.assertLogs('arc', level='INFO') as log:
            self.execute(seeds=seeds)
        manifest = self.read_manifest()
        self.assertEqual(len(manifest['seeds']), crest_mod.MAX_CREST_SEEDS)
        self.assertEqual(len({seed['directory'] for seed in manifest['seeds']}), crest_mod.MAX_CREST_SEEDS)
        self.assertTrue(any(f'dropping the other {len(seeds) - crest_mod.MAX_CREST_SEEDS}' in message
                            for message in log.output), msg=log.output)

    def test_only_the_seed_that_could_not_be_prepared_is_skipped(self):
        """A seed whose inputs could not be written is dropped on its own."""
        calls = {'n': 0}
        real_write = crest_mod.write_crest_seed_inputs

        def fake_write(*args, **kwargs):
            calls['n'] += 1
            return None if calls['n'] == 1 else real_write(*args, **kwargs)

        with patch.object(crest_mod, 'write_crest_seed_inputs', fake_write):
            self.execute(seeds=make_distinct_seeds(2))
        self.assertEqual(calls['n'], 2)
        self.assertEqual([seed['directory'] for seed in self.read_manifest()['seeds']], ['crest_1'])

    def test_an_external_ts_guess_seeds_crest_when_there_is_no_heuristic_seed(self):
        """With no heuristic seed, CREST is seeded from another adapter's successful TS guess."""
        self.rxn.ts_species.append_ts_guess(
            TSGuess(method='autotst', success=True, family='H_Abstraction', xyz=CH4_OH_SEED_XYZ))
        self.execute(seeds=[], backup_seeds=[{'xyz': CH4_OH_SEED_XYZ, 'family': 'H_Abstraction',
                                              'method': 'autotst', 'source_adapter': 'autotst', 'metadata': {}}])
        seeds = self.read_manifest()['seeds']
        self.assertEqual(len(seeds), 1)
        self.assertEqual(seeds[0]['source_method'], 'autotst')
        self.assertEqual(set(seeds[0]['constraints']['atoms']), {0, 1, 5})
        self.assertEqual(seeds[0]['constraints']['angle_atoms'][1], 1)
        for pair in seeds[0]['constraints']['distance_pairs']:
            self.assertEqual(len(pair), 2)
            self.assertTrue(all(atom in seeds[0]['constraints']['atoms'] for atom in pair))

    def test_a_stale_result_of_an_earlier_run_is_removed_before_submitting(self):
        """Neither an earlier output.yml, nor crest_best.xyz, nor the times of an earlier run survive."""
        local_path = self.adapter.local_path
        os.makedirs(os.path.join(local_path, 'crest_0'))
        stale = [os.path.join(local_path, 'output.yml'),
                 os.path.join(local_path, 'initial_time'),
                 os.path.join(local_path, 'final_time'),
                 os.path.join(local_path, 'crest_0', 'crest_best.xyz')]
        for path in stale:
            with open(path, 'w') as f:
                f.write('[]\n')
        self.execute()
        for path in stale:
            self.assertFalse(os.path.exists(path), msg=path)

    def test_a_stale_crest_best_that_cannot_be_removed_skips_the_seed(self):
        """A surviving stale crest_best.xyz must not be run beside, or it would be ingested as the new result."""
        stale_dir = os.path.join(self.tmpdir.name, 'crest_0')
        os.makedirs(stale_dir)
        stale_path = os.path.join(stale_dir, 'crest_best.xyz')
        with open(stale_path, 'w') as f:
            f.write(f"4\nstale geometry\n{xyz_to_str(OH_OH_XYZ)}\n")
        with patch('os.remove', side_effect=OSError(13, 'Permission denied')), \
                self.assertLogs('arc', level='ERROR') as log:
            written = crest_mod.write_crest_seed_inputs(xyz_guess=OH_OH_XYZ,
                                                        constraints=OH_OH_CONSTRAINTS,
                                                        path=stale_dir)
        self.assertIsNone(written)
        self.assertTrue(os.path.exists(stale_path))
        self.assertFalse(os.path.exists(os.path.join(stale_dir, 'coords.ref')))
        self.assertFalse(os.path.exists(os.path.join(stale_dir, 'constraints.inp')))
        self.assertTrue(any('Could not remove the stale CREST file' in message for message in log.output))

    def test_ingestion_accepts_a_valid_geometry(self):
        """A completed job yields an output.yml holding a successful CREST TS guess at its crest_best.xyz."""
        self.execute()
        crest_best_path = self.write_crest_best(CH4_OH_RESULT_XYZ)
        self.determine_status()

        output = self.read_output()
        self.assertEqual(len(output), 1)
        ts_guess = TSGuess(ts_dict=output[0])
        self.assertEqual(ts_guess.method, 'crest')
        self.assertTrue(ts_guess.success)
        self.assertEqual(ts_guess.family, 'H_Abstraction')
        self.assertEqual(ts_guess.method_index, 0)
        self.assertEqual(ts_guess.log_path, crest_best_path)
        self.assertEqual(ts_guess.method_source_paths, {'crest': crest_best_path})
        self.assertEqual(ts_guess.initial_xyz['symbols'], CH4_OH_RESULT_XYZ['symbols'])
        for guess_coords, expected_coords in zip(ts_guess.initial_xyz['coords'], CH4_OH_RESULT_XYZ['coords']):
            for guess_coord, expected_coord in zip(guess_coords, expected_coords):
                self.assertAlmostEqual(guess_coord, expected_coord, places=6)
        self.assertEqual(self.adapter.job_status[0], 'done')
        self.assertEqual(self.adapter.job_status[1]['status'], 'done')
        self.assertEqual(self.adapter.job_status[1]['keywords'], list())

    def test_ingestion_collects_the_geometry_of_every_seed_that_finished(self):
        """A seed that wrote no geometry costs only itself."""
        self.execute(seeds=make_distinct_seeds(3))
        self.write_crest_best(CH4_OH_RESULT_XYZ, directory='crest_0')
        self.write_crest_best(CH4_OH_RESULT_XYZ, directory='crest_2')
        with self.assertLogs('arc', level='ERROR') as log:
            self.determine_status()
        self.assertEqual([entry['method_index'] for entry in self.read_output()], [0, 2])
        self.assertTrue(any('crest_best.xyz not found' in message for message in log.output), msg=log.output)

    def test_ingestion_rejects_a_constraint_breaking_geometry(self):
        """A geometry that lost a restrained distance of its seed is excluded."""
        self.execute()
        dissociated_coords = list(CH4_OH_RESULT_XYZ['coords'])
        dissociated_coords[5] = (0.0, 0.0, 9.0)
        dissociated_xyz = dict(CH4_OH_RESULT_XYZ, coords=tuple(dissociated_coords))
        self.write_crest_best(dissociated_xyz)
        with self.assertLogs('arc', level='WARNING') as log:
            self.determine_status()
        self.assertEqual(self.read_output(), list())
        self.assertTrue(any('does not preserve the reactive constraints' in message for message in log.output),
                        msg=log.output)

    def test_ingestion_rejects_bad_geometries(self):
        """Colliding, non-finite, truncated and empty geometries are rejected; a valid one is accepted."""
        self.execute()
        crest_best_path = os.path.join(self.adapter.local_path, 'crest_0', 'crest_best.xyz')

        def ingest(content):
            with open(crest_best_path, 'w') as f:
                f.write(content)
            return self.adapter.ingest_crest_results()

        colliding_coords = list(CH4_OH_RESULT_XYZ['coords'])
        colliding_coords[2] = (colliding_coords[1][0] + 0.3, colliding_coords[1][1], colliding_coords[1][2])
        colliding_xyz = dict(CH4_OH_RESULT_XYZ, coords=tuple(colliding_coords))
        self.assertEqual(ingest(f"7\nCREST geometry\n{xyz_to_str(colliding_xyz)}\n"), list())

        lines = xyz_to_str(CH4_OH_RESULT_XYZ).splitlines()
        lines[3] = 'H  0.00000000  nan  1.31000000'
        self.assertEqual(ingest('7\nCREST geometry\n' + '\n'.join(lines) + '\n'), list())

        self.assertEqual(ingest('7\nCREST geometry\nC 0.0 0.0 0.0\n'), list())

        with self.assertLogs('arc', level='WARNING') as log:
            self.assertEqual(ingest('0\nCREST geometry\n'), list())
        self.assertTrue(any('is empty' in message for message in log.output), msg=log.output)
        self.assertEqual(self.read_output(), list())

        accepted = ingest(f"7\nCREST geometry\n{xyz_to_str(CH4_OH_RESULT_XYZ)}\n")
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(self.read_output()), 1)

    def test_a_walltime_kill_does_not_request_a_rerun(self):
        """A job the queue killed at its walltime has already had its geometries ingested, so it is not rerun."""
        self.execute()
        self.write_crest_best(CH4_OH_RESULT_XYZ)
        with open(os.path.join(self.adapter.local_path, 'out.txt'), 'w') as f:
            f.write(WALL_TIME_KILL_LINE)
        max_job_time = self.adapter.max_job_time
        self.determine_status()

        self.assertEqual(self.adapter.job_status[1]['status'], 'done')
        self.assertEqual(self.adapter.job_status[1]['keywords'], list())
        self.assertEqual(self.adapter.job_status[1]['error'], '')
        self.assertEqual(self.adapter.max_job_time, max_job_time)
        self.assertEqual(len(self.read_output()), 1)

    def test_a_restored_adapter_rewrites_nothing_and_ingests_from_the_manifest(self):
        """Rebuilding the adapter from its saved description neither relaunches the job nor touches its directory."""
        self.execute()
        self.write_crest_best(CH4_OH_RESULT_XYZ)
        description = self.adapter.as_dict()
        self.assertEqual(description['execution_type'], 'queue')
        self.assertEqual(description['job_id'], '4242')
        description.pop('reaction_indices')
        before = self.snapshot(self.adapter.local_path)

        with patch('arc.job.adapter.submit_job', side_effect=AssertionError('Resubmitted.')):
            restored = job_factory(**description, reactions=[self.rxn], testing=True)
        self.assertIsInstance(restored, CrestAdapter)
        self.assertEqual(restored.job_id, '4242')
        self.assertEqual(restored.local_path, self.adapter.local_path)
        self.assertEqual(restored.job_name, self.adapter.job_name)
        self.assertEqual(self.snapshot(self.adapter.local_path), before)

        self.determine_status(adapter=restored)
        self.assertEqual(len(self.read_output(restored)), 1)

    def test_an_ingested_guess_is_appended_as_a_crest_ts_guess(self):
        """The Scheduler's ingestion of output.yml appends the CREST geometry as a successful TS guess."""
        self.execute()
        crest_best_path = self.write_crest_best(CH4_OH_RESULT_XYZ)
        self.determine_status()

        self.rxn.ts_species.process_completed_tsg_queue_jobs(path=self.adapter.local_path_to_output_file)
        self.assertEqual(len(self.rxn.ts_species.ts_guesses), 1)
        ts_guess = self.rxn.ts_species.ts_guesses[0]
        self.assertEqual(ts_guess.method, 'crest')
        self.assertTrue(ts_guess.success)
        self.assertEqual(ts_guess.family, 'H_Abstraction')
        self.assertEqual(ts_guess.log_path, crest_best_path)

    def test_an_ingested_duplicate_merges_method_sources(self):
        """A CREST geometry equal to an existing guess adds 'crest' to that guess instead of a new guess."""
        self.rxn.ts_species.append_ts_guess(
            TSGuess(method='autotst', success=True, family='H_Abstraction', xyz=CH4_OH_RESULT_XYZ))
        self.execute()
        crest_best_path = self.write_crest_best(CH4_OH_RESULT_XYZ)
        self.determine_status()

        self.rxn.ts_species.process_completed_tsg_queue_jobs(path=self.adapter.local_path_to_output_file)
        self.assertEqual(len(self.rxn.ts_species.ts_guesses), 1)
        merged = self.rxn.ts_species.ts_guesses[0]
        self.assertEqual(merged.method, 'autotst')
        self.assertIn('crest', merged.method_sources)
        self.assertEqual(merged.method_source_paths['crest'], crest_best_path)

    def test_the_submit_script_has_the_walltime_and_runs_the_seeds(self):
        """The built-in PBS and HTCondor scripts request the walltime and memory and run the runner."""
        for cluster_soft, filename in (('PBS', 'submit.sh'), ('HTCondor', 'submit.sub')):
            with self.subTest(cluster_soft=cluster_soft):
                self.use_local_server(dict(LOCAL_SERVER, cluster_soft=cluster_soft))
                rxn = make_ch4_oh_reaction()
                rxn.ts_species = ARCSpecies(label=f'TS_{cluster_soft}', is_ts=True, charge=0, multiplicity=2)
                adapter = self.make_adapter(rxn)
                adapter.write_submit_script()
                with open(os.path.join(adapter.local_path, filename)) as f:
                    script = f.read()
                if cluster_soft == 'PBS':
                    self.assertIn('#PBS -l walltime=2:10:00', script)
                    self.assertIn(f'#PBS -l select=1:ncpus=8:mem={adapter.submit_script_memory}mb', script)
                    self.assertIn('#PBS -q testq', script)
                    self.assertIn(f'cd "{adapter.local_path}"', script)
                    self.assertIn('./crest_seeds.sh', script)
                else:
                    self.assertIn('request_cpus = 8', script)
                    self.assertIn(f'request_memory = {adapter.submit_script_memory}', script)
                    self.assertIn('executable = job.sh', script)
                    with open(os.path.join(adapter.local_path, 'job.sh')) as f:
                        job_script = f.read()
                    self.assertIn(f'cd "{adapter.local_path}"', job_script)
                    self.assertIn('./crest_seeds.sh', job_script)

    def test_submit_script_memory_and_queue_follow_the_job_and_the_local_server(self):
        """The queue is the job's or the server's first, the memory is the job's capped at the server's.

        A server without a configured queue gets no ``#PBS -q`` directive at all.
        """
        def submit_script(adapter) -> str:
            adapter.write_submit_script()
            with open(os.path.join(adapter.local_path, 'submit.sh')) as f:
                return f.read()

        self.use_local_server(dict(LOCAL_SERVER, queues={'first_q': '24:00:00', 'second_q': '72:00:00'}))
        script = submit_script(self.make_adapter(self.rxn))
        self.assertIn('#PBS -q first_q', script)
        self.assertNotIn('second_q', script)

        script = submit_script(self.make_adapter(self.rxn, queue='chosen_q'))
        self.assertIn('#PBS -q chosen_q', script)

        adapter = self.make_adapter(self.rxn, job_memory_gb=100)
        script = submit_script(adapter)
        self.assertLess(adapter.submit_script_memory, 64 * 1024 * 1.05 + 1)
        self.assertIn(f'mem={adapter.submit_script_memory}mb', script)

        local_server = dict(LOCAL_SERVER)
        local_server.pop('queues')
        self.use_local_server(local_server)
        self.assertNotIn('#PBS -q', submit_script(self.make_adapter(self.rxn)))

    def test_a_site_template_is_used_when_the_site_has_a_crest_template(self):
        """A site's submit_scripts['local']['crest'] replaces the built-in script, on any cluster software."""
        template = '#!/bin/bash\n#SITE -N {name}\n#SITE -t {t_max}\n#SITE -n {cpus}\ncd "{pwd}"\n./crest_seeds.sh\n'
        for cluster_soft, filename in (('PBS', 'submit.sh'), ('Slurm', 'submit.sl')):
            with self.subTest(cluster_soft=cluster_soft):
                self.use_local_server(dict(LOCAL_SERVER, cluster_soft=cluster_soft),
                                      submit_scripts={'local': {'crest': template}})
                patcher = patch('arc.job.adapter.submit_scripts', {'local': {'crest': template}})
                patcher.start()
                self.addCleanup(patcher.stop)
                rxn = make_ch4_oh_reaction()
                rxn.ts_species = ARCSpecies(label=f'TS_{cluster_soft}', is_ts=True, charge=0, multiplicity=2)
                adapter = self.make_adapter(rxn)
                with patch.object(crest_mod, 'find_xtb_executable', return_value='/usr/bin/xtb'):
                    self.assertIsNone(crest_mod.engine_unavailable_reason())
                adapter.write_submit_script()
                with open(os.path.join(adapter.local_path, filename)) as f:
                    script = f.read()
                self.assertIn(f'#SITE -N {adapter.job_server_name}', script)
                self.assertIn('#SITE -n 8', script)
                self.assertIn(f'cd "{adapter.local_path}"', script)
                self.assertNotIn('#PBS', script)


    def write_manifest_text(self, text: str) -> None:
        """Replace the seed manifest of the executed adapter with raw text."""
        with open(self.adapter.local_path_to_manifest, 'w') as f:
            f.write(text)

    def test_ingestion_without_a_usable_manifest_yields_no_guess_and_does_not_raise(self):
        """A manifest that cannot be parsed, is not a mapping or has no list of seeds is logged, not raised."""
        self.execute()
        self.write_crest_best(CH4_OH_RESULT_XYZ)
        for description, text, expected in (('unparsable', 'seeds: [unclosed\n  - {', 'Could not read'),
                                            ('a list', '- a\n- b\n', 'has no list of seeds'),
                                            ('a scalar', 'just text\n', 'has no list of seeds'),
                                            ('no seeds key', 'reaction_label: x\n', 'has no list of seeds'),
                                            ('seeds not a list', 'seeds: 3\n', 'has no list of seeds'),
                                            ):
            with self.subTest(description=description):
                self.write_manifest_text(text)
                with self.assertLogs('arc', level='ERROR') as log:
                    self.determine_status()
                self.assertTrue(any(expected in message for message in log.output), msg=log.output)
                self.assertEqual(self.read_output(), list())
                self.assertEqual(self.adapter.job_status[1]['status'], 'done')

    def test_ingestion_skips_a_malformed_seed_entry_and_keeps_the_others(self):
        """A seed entry missing its directory, geometry or constraints costs only itself."""
        self.execute(seeds=make_distinct_seeds(3))
        self.write_crest_best(CH4_OH_RESULT_XYZ, directory='crest_2')
        manifest = self.read_manifest()
        del manifest['seeds'][0]['directory']
        del manifest['seeds'][1]['seed_xyz']
        save_yaml_file(path=self.adapter.local_path_to_manifest, content=manifest)
        with self.assertLogs('arc', level='ERROR') as log:
            self.determine_status()
        self.assertEqual([entry['method_index'] for entry in self.read_output()], [2])
        self.assertEqual(len([message for message in log.output if 'malformed entry' in message]), 2)

        manifest['seeds'][2]['constraints'] = None
        manifest['seeds'][1] = 'not a mapping'
        save_yaml_file(path=self.adapter.local_path_to_manifest, content=manifest)
        with self.assertLogs('arc', level='ERROR'):
            self.assertEqual(self.adapter.ingest_crest_results(), list())

    def test_a_submission_without_a_job_id_leaves_no_job_id(self):
        """A qsub that reports an error with no job id raises and leaves the adapter with no job id."""
        with patch.object(crest_mod, 'engine_unavailable_reason', return_value=None), \
                patch.object(crest_mod, 'get_ts_seeds', return_value=[CH4_OH_SEED]), \
                patch.object(crest_mod, 'get_backup_ts_seeds', return_value=list()), \
                patch('arc.job.adapter.submit_job', return_value=('errored', '')):
            with self.assertRaises(JobError) as context:
                self.adapter.execute()
        self.assertIn("got job id ''", str(context.exception))
        self.assertIsNone(self.adapter.job_id)

    def test_a_missing_local_server_raises_the_dependency_error_before_any_upload(self):
        """Without a local server the adapter reports it, instead of trying to reach a server named None."""
        self.use_local_server(dict(LOCAL_SERVER))
        self.patch_crest_module(SERVERS=dict())
        adapter = CrestAdapter(job_type='tsg',
                               reactions=[self.rxn],
                               tsg=0,
                               testing=False,
                               project='test_CrestAdapter',
                               project_directory=self.tmpdir.name,
                               )
        self.assertIsNone(adapter.server)
        with patch('arc.job.adapter.borrow_ssh_client', side_effect=AssertionError('An SSH client was borrowed.')), \
                self.assertRaisesRegex(DependencyError, "no 'local' server"):
            adapter.execute()


class TestCrestEngineAvailability(CrestTestCase):
    """Tests for engine_unavailable_reason()."""

    def reason(self, servers=None, crest_path='/usr/bin/crest', crest_env_path=None, xtb='/usr/bin/xtb',
               submit_scripts_=None, submit_filenames=None, function='engine_unavailable_reason'):
        """Return the reason the given function of the CREST module reports under the given settings."""
        settings_ = {'submit_filenames': submit_filenames or dict(SUBMIT_FILENAMES)}
        with patch.object(crest_mod, 'SERVERS', servers if servers is not None else {'local': dict(LOCAL_SERVER)}), \
                patch.object(crest_mod, 'settings', settings_), \
                patch.object(crest_mod, 'submit_scripts', submit_scripts_ or {'local': {}}), \
                patch.object(crest_mod, 'CREST_PATH', crest_path), \
                patch.object(crest_mod, 'CREST_ENV_PATH', crest_env_path), \
                patch.object(crest_mod, 'find_xtb_executable', return_value=xtb):
            return getattr(crest_mod, function)()

    def test_a_usable_crest_has_no_reason(self):
        """A local PBS or HTCondor server with a crest and its xtb leaves nothing to report."""
        for cluster_soft in ('PBS', 'HTCondor'):
            with self.subTest(cluster_soft=cluster_soft):
                self.assertIsNone(self.reason(servers={'local': dict(LOCAL_SERVER, cluster_soft=cluster_soft)}))
        self.assertIsNone(self.reason(crest_path=None, crest_env_path='conda activate crest_env', xtb=None))

    def test_a_missing_local_server_or_executable_is_reported(self):
        """CREST runs on the local server only, and needs an executable or an environment."""
        self.assertIn('local', self.reason(servers={}))
        with patch.object(crest_mod, 'get_crest_paths', return_value=(None, None)):
            self.assertIn('executable', self.reason(crest_path=None))

    def test_an_xtb_less_crest_is_reported(self):
        """A crest run by its path is unusable when no xtb is next to it or on PATH."""
        self.assertIn('xtb', self.reason(xtb=None))

    def test_unsupported_cluster_software_is_reported_unless_the_site_has_a_template(self):
        """Without a built-in script CREST needs the site's crest template and a submit file name."""
        for cluster_soft in ('Slurm', 'OGE', None, 'pbs', 'condor'):
            with self.subTest(cluster_soft=cluster_soft):
                servers = {'local': dict(LOCAL_SERVER, cluster_soft=cluster_soft)}
                self.assertIn('cluster_soft', self.reason(servers=servers))
        servers = {'local': dict(LOCAL_SERVER, cluster_soft='Slurm')}
        self.assertIsNone(self.reason(servers=servers, submit_scripts_={'local': {'crest': '#!/bin/bash\n'}}))
        self.assertIn('submit_filenames',
                      self.reason(servers=servers, submit_scripts_={'local': {'crest': '#!/bin/bash\n'}},
                                  submit_filenames={'PBS': 'submit.sh'}))
        self.assertIn('submit_filenames', self.reason(submit_filenames={'HTCondor': 'submit.sub'}))

    def test_only_a_wrong_server_setting_is_reported_as_a_setting(self):
        """A missing local server or an unusable cluster_soft is a setting; a missing executable is not."""
        slurm = {'local': dict(LOCAL_SERVER, cluster_soft='Slurm')}
        for kwargs, expected in (({'servers': dict()}, "'local' server"), ({'servers': slurm}, 'cluster_soft'),
                                 ({'crest_path': None}, None), ({'xtb': None}, None), (dict(), None)):
            with self.subTest(kwargs=kwargs), patch.object(crest_mod, 'get_crest_paths', return_value=(None, None)):
                reason = self.reason(function='setting_unavailable_reason', **kwargs)
                if expected is None:
                    self.assertIsNone(reason)
                else:
                    self.assertIn(expected, reason)

    def test_crest_is_located_lazily_when_not_configured(self):
        """Without configured paths the executable is looked up, under the configured standalone directory."""
        with patch.object(crest_mod, 'CREST_PATH', None), \
                patch.object(crest_mod, 'CREST_ENV_PATH', None), \
                patch.object(crest_mod, 'CREST_STANDALONE_DIR', '/opt/crest_builds'), \
                patch.object(crest_mod, 'get_crest_paths', return_value=('/opt/crest_builds/crest-3/crest', '')) \
                as mock_paths:
            self.assertEqual(crest_mod.resolve_crest_paths(), ('/opt/crest_builds/crest-3/crest', ''))
        mock_paths.assert_called_with(standalone_dir='/opt/crest_builds')

        with patch.object(crest_mod, 'CREST_PATH', '/usr/bin/crest'), \
                patch.object(crest_mod, 'CREST_ENV_PATH', None), \
                patch.object(crest_mod, 'get_crest_paths') as mock_paths:
            self.assertEqual(crest_mod.resolve_crest_paths(), ('/usr/bin/crest', None))
        mock_paths.assert_not_called()

    def test_both_crest_settings_log_that_the_environment_wins(self):
        """With CREST_PATH and CREST_ENV_PATH both set, the log says that CREST_ENV_PATH is used."""
        with self.assertLogs('arc', level='INFO') as captured:
            self.assertIsNone(self.reason(crest_path='/opt/crest/crest', crest_env_path='conda activate crest_env'))
        self.assertTrue(any('CREST_PATH is not used' in message for message in captured.output),
                        msg=captured.output)


class TestCrestHydrolysisExecution(CrestQueueTestCase):
    """Tests for driving execute_queue() with hydrolysis seeds."""

    def setUp(self):
        """Build a methyl formate hydrolysis reaction and a CREST adapter."""
        super().setUp()
        self.rxn = make_methyl_formate_hydrolysis_reaction()
        self.rxn.ts_species = ARCSpecies(label='TS_hydrolysis', is_ts=True, charge=0, multiplicity=1)
        self.adapter = self.make_adapter(self.rxn)

    def test_a_hydrolysis_seed_reaches_crest_with_six_distances(self):
        """CREST accepts the registered hydrolysis family and constrains the four-center core."""
        self.execute(seeds=[make_hydrolysis_seed()])
        seeds = self.read_manifest()['seeds']
        self.assertEqual(len(seeds), 1)
        self.assertEqual(seeds[0]['constraints']['atoms'], [2, 1, 8, 9])
        self.assertEqual(seeds[0]['family'], 'carbonyl_based_hydrolysis')
        self.assertEqual({frozenset(pair) for pair in seeds[0]['constraints']['distance_pairs']},
                         {frozenset(pair) for pair in HYDROLYSIS_DISTANCE_PAIRS})

    def test_a_malformed_hydrolysis_seed_is_skipped_cleanly(self):
        """A seed with unusable metadata is skipped and logged rather than aborting the run."""
        seed = make_hydrolysis_seed(indices=[2, 1, 8], reactive_atoms=False)
        with self.assertLogs('arc', level='WARNING') as log:
            submit = self.execute(seeds=[seed])
        submit.assert_not_called()
        self.assertEqual(self.read_output(), list())
        self.assertTrue(any('CREST hydrolysis reactive atoms' in message for message in log.output),
                        msg=f'The unusable hydrolysis metadata was not logged:\n{log.output}')
        self.assertTrue(any('Skipping this CREST seed' in message for message in log.output),
                        msg=f'The skipped seed was not logged:\n{log.output}')


class TestCrestHydrolysisRegistration(unittest.TestCase):
    """Tests for the CREST family registration of the hydrolysis families."""

    def test_crest_registered_for_every_hydrolysis_family(self):
        """CREST is an eligible TS adapter for all three hydrolysis families."""
        for family in HYDROLYSIS_FAMILIES:
            self.assertIn('crest', ts_adapters_by_rmg_family[family])

    def test_heuristics_stays_registered_for_every_hydrolysis_family(self):
        """Registering CREST must not displace the heuristics adapter."""
        for family in HYDROLYSIS_FAMILIES:
            self.assertIn('heuristics', ts_adapters_by_rmg_family[family])

    def test_hydrolysis_families_match_family_sets(self):
        """The hub resolves the hydrolysis families from heuristics.FAMILY_SETS."""
        from arc.job.adapters.ts.heuristics import FAMILY_SETS
        from arc.job.adapters.ts.seed_hub import get_hydrolysis_families

        from_family_sets = sorted(family for families in FAMILY_SETS.values() for family in families)
        self.assertEqual(sorted(get_hydrolysis_families()), from_family_sets)
        self.assertEqual(sorted(HYDROLYSIS_FAMILIES), from_family_sets)

    def test_crest_is_not_a_default_ts_adapter(self):
        """CREST stays opt-in: it is absent from the default ts_adapters list.

        An adapter runs only if it is both registered for the family and listed in ts_adapters,
        so registering the hydrolysis families does not change ARC's default behaviour.
        """
        self.assertNotIn('crest', [adapter.lower() for adapter in ts_adapters])

    def test_xy_addition_is_reached_only_through_crest(self):
        """The heuristics adapter is not registered for XY_Addition_MultipleBond, so its seed builder is opt-in."""
        registered = [adapter.lower() for adapter in ts_adapters_by_rmg_family['XY_Addition_MultipleBond']]
        self.assertEqual(registered, ['crest', 'goflow', 'rits', 'linear'])
        self.assertNotIn('heuristics', registered)


if __name__ == '__main__':
    unittest.main()
