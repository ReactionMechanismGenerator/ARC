#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.job.adapters.ts.ase_neb module.
"""

import os
import shutil
import tempfile
import unittest

import numpy as np

from arc.common import get_single_bond_length, read_yaml_file
from arc.exceptions import DependencyError
from arc.job.adapters.ts.ase_neb import (ASENEBAdapter,
                                         FRAGMENT_SEPARATION,
                                         candidate_endpoints,
                                         endpoint_structure,
                                         fold_is_sound,
                                         h_transfers,
                                         moved_h_product,
                                         kabsch_align,
                                         near_attack,
                                         neb_endpoints,
                                         resolve_level,
                                         rmsd,
                                         side_fragments,
                                         )
from arc.level import Level
from arc.reaction import ARCReaction
from arc.species import ARCSpecies
from arc.species.converter import xyz_to_dmat


ETHYL = """C      -0.79286713    0.00021434   -0.00488532
C       0.69009402   -0.00048893    0.01264458
H      -1.19389316    0.88538716    0.50369548
H      -1.15736023    0.00335563   -1.03735733
H      -1.19455587   -0.88746226    0.49685810
H       1.23960066    0.92705716   -0.01845001
H       1.23940418   -0.92770023   -0.01993618"""
ETHYLENE = """C       0.66546301    0.00000000    0.00000000
C      -0.66546301    0.00000000    0.00000000
H       1.23926316    0.92465700    0.00000000
H       1.23926316   -0.92465700    0.00000000
H      -1.23926316    0.92465700    0.00000000
H      -1.23926316   -0.92465700    0.00000000"""


def distances(coords: np.ndarray) -> np.ndarray:
    """
    The distance matrix of coordinates (see ``xyz_to_dmat()``).

    Args:
        coords (np.ndarray): N x 3 coordinates.

    Returns:
        np.ndarray: The N x N distance matrix.
    """
    return xyz_to_dmat({'symbols': ('H',) * len(coords), 'coords': tuple(map(tuple, np.asarray(coords, dtype=float)))})


class TestASENEB(unittest.TestCase):
    """
    Contains unit tests for the ASE NEB TS adapter.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.project_directory = tempfile.mkdtemp(prefix='test_ASENEBAdapter_')
        cls.addClassCleanup(shutil.rmtree, cls.project_directory, ignore_errors=True)
        cls.dissociation = ARCReaction(r_species=[ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=ETHYL)],
                                       p_species=[ARCSpecies(label='C2H4', smiles='C=C', xyz=ETHYLENE),
                                                  ARCSpecies(label='H', smiles='[H]')])
        cls.isomerization = ARCReaction(r_species=[ARCSpecies(label='nC3H7', smiles='CC[CH2]')],
                                        p_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C')])
        cls.abstraction = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='H', smiles='[H]')],
                                      p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                                 ARCSpecies(label='H2', smiles='[H][H]')])
        cls.uma = Level(method='uma-s-1p2')
        cls.ho2_elimination = ARCReaction(r_species=[ARCSpecies(label='C2H5O2', smiles='CCO[O]')],
                                          p_species=[ARCSpecies(label='C2H4', smiles='C=C'),
                                                     ARCSpecies(label='HO2', smiles='[O]O')])
        cls.h_shift = ARCReaction(r_species=[ARCSpecies(label='C2H5O2', smiles='CCO[O]')],
                                  p_species=[ARCSpecies(label='C2H4OOH', smiles='[CH2]COO')])

    def test_kabsch_align(self):
        """A rotated and translated copy is aligned back onto the original."""
        target = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.1, 0.3], [-0.4, -0.2, 1.0]])
        angle = 0.7
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        mobile = target @ rotation.T + np.array([3.0, -2.0, 1.0])
        np.testing.assert_allclose(kabsch_align(mobile, target), target, atol=1e-10)
        np.testing.assert_allclose(kabsch_align(np.array([[5.0, 5.0, 5.0]]), np.array([[1.0, 2.0, 3.0]])),
                                   [[1.0, 2.0, 3.0]])

    def test_an_abstraction_has_no_endpoints(self):
        """NEB endpoints are built from a one-molecule side, which an abstraction lacks."""
        with self.assertRaises(DependencyError):
            neb_endpoints(self.abstraction)

    def test_dissociation_endpoints(self):
        """C2H5 -> C2H4 + H: the products sit where they are in ethyl, rigidly, and FRAGMENT_SEPARATION apart."""
        r_xyz, p_xyz = neb_endpoints(self.dissociation)
        self.assertEqual(r_xyz['symbols'], p_xyz['symbols'])
        r, p = np.array(r_xyz['coords']), np.array(p_xyz['coords'])
        np.testing.assert_allclose(distances(r), distances(np.array(self.dissociation.get_reactants_xyz(
            return_format=dict)['coords'])), atol=1e-8)
        fragments = side_fragments(self.dissociation, well=1)
        self.assertEqual(sorted(len(f) for f in fragments), [1, 6])
        ethylene, hydrogen = sorted(fragments, key=len, reverse=True)
        self.assertEqual({r_xyz['symbols'][i] for i in hydrogen}, {'H'})
        np.testing.assert_allclose(np.sort(distances(p[ethylene]).ravel()),
                                   np.sort(distances(np.array(ETHYLENE_COORDS)).ravel()), atol=1e-6)
        self.assertLess(np.sqrt(((p[ethylene] - r[ethylene]) ** 2).sum(axis=1).mean()), 0.6)
        closest = np.min(np.linalg.norm(p[ethylene] - p[hydrogen][0], axis=1))
        self.assertGreaterEqual(closest, FRAGMENT_SEPARATION)
        self.assertLess(closest, FRAGMENT_SEPARATION + 0.2)
        carbons = [i for i, s in enumerate(r_xyz['symbols']) if s == 'C']
        nearest_carbon = min(carbons, key=lambda c: np.linalg.norm(r[c] - r[hydrogen[0]]))
        self.assertEqual(len([j for j in range(len(r)) if r_xyz['symbols'][j] == 'H'
                              and np.linalg.norm(r[j] - r[nearest_carbon]) < 1.2]), 3)

    def test_isomerization_endpoints(self):
        """n-C3H7 -> i-C3H7: the product is aligned onto the reactant in the reactant's atom order."""
        r_xyz, p_xyz = neb_endpoints(self.isomerization)
        self.assertEqual(r_xyz['symbols'], p_xyz['symbols'])
        r, p = np.array(r_xyz['coords']), np.array(p_xyz['coords'])
        unaligned = np.array(self.isomerization.get_products_xyz(return_format=dict)['coords'])
        self.assertLessEqual(rmsd(p, r), rmsd(unaligned, r) + 1e-8)
        np.testing.assert_allclose(distances(p), distances(unaligned), atol=1e-8)

    def test_ho2_elimination_endpoints(self):
        """C2H5O2 -> C2H4 + HO2: HO2, whose three atoms all change bonds, keeps its own geometry and leaves C2H4."""
        r_xyz, p_xyz = neb_endpoints(self.ho2_elimination)
        p = np.array(p_xyz['coords'])
        fragments = side_fragments(self.ho2_elimination, well=1)
        ho2 = next(f for f in fragments if len(f) == 3)
        ethylene = next(f for f in fragments if len(f) == 6)
        self.assertEqual(sorted(p_xyz['symbols'][i] for i in ho2), ['H', 'O', 'O'])
        h = next(i for i in ho2 if p_xyz['symbols'][i] == 'H')
        self.assertLess(min(np.linalg.norm(p[h] - p[i]) for i in ho2 if i != h), 1.05)
        self.assertGreaterEqual(np.min(np.linalg.norm(p[ho2][:, None] - p[ethylene][None], axis=2)),
                                FRAGMENT_SEPARATION)

    def test_near_attack_folding(self):
        """C2H5O2 -> CH2CH2OOH (1,4-H shift): the reactant endpoint is folded toward the H transfer."""
        r_xyz, p_xyz = neb_endpoints(self.h_shift)
        formed, _ = self.h_shift.get_formed_and_broken_bonds()
        (i, j), = formed
        folded = np.linalg.norm(np.array(r_xyz['coords'][i]) - np.array(r_xyz['coords'][j]))
        unfolded_xyz = self.h_shift.get_reactants_xyz(return_format=dict)
        unfolded = np.linalg.norm(np.array(unfolded_xyz['coords'][i]) - np.array(unfolded_xyz['coords'][j]))
        self.assertLessEqual(folded, unfolded + 1e-6)
        self.assertLess(folded, 3.0)
        self.assertEqual(r_xyz['symbols'], p_xyz['symbols'])

    def test_a_peroxy_15_h_shift_keeps_its_fold(self):
        """
        RO2 -> QOOH 1,5-H shifts (6-membered TSs) keep the fold that brings the migrating H to its acceptor O, at about
        the forming O-H distance of the TS, closer than the contact distance the fold otherwise keeps between atoms
        """
        for reactant, product in (('CCCO[O]', '[CH2]CCOO'), ('CCCCO[O]', 'C[CH]CCOO'), ('CC(C)CO[O]', '[CH2]C(C)COO')):
            with self.subTest(reactant=reactant):
                rxn = ARCReaction(r_species=[ARCSpecies(label='RO2', smiles=reactant)],
                                  p_species=[ARCSpecies(label='QOOH', smiles=product)])
                formed, _ = rxn.get_formed_and_broken_bonds()
                xyz = rxn.r_species[0].get_xyz()
                folded = near_attack(xyz, rxn.r_species[0], formed)
                (i, j), = formed
                self.assertNotEqual(folded, xyz)
                self.assertLess(np.linalg.norm(np.array(folded['coords'][i]) - np.array(folded['coords'][j])), 1.6)
                self.assertFalse(fold_is_sound(xyz, folded, rxn.r_species[0]))
                self.assertTrue(fold_is_sound(xyz, folded, rxn.r_species[0], formed))

    def test_a_fold_that_bends_a_bond_angle_is_not_used(self):
        """
        The fold of a cyclohexylperoxy 1,5-H shift from a ring C-H, which changes ring bond angles by more than 2
        degrees and keeps its bond lengths and contacts, leaves the reactant endpoint unfolded
        """
        spc = ARCSpecies(label='cC6H11O2', smiles='[O]OC1CCCCC1')
        mol, xyz = spc.mol, spc.get_xyz()
        index = {atom: i for i, atom in enumerate(mol.atoms)}
        radical = next(i for i, atom in enumerate(mol.atoms) if atom.radical_electrons)
        attachment = next(i for i, atom in enumerate(mol.atoms) if atom.is_carbon() and mol.is_atom_in_cycle(atom)
                          and any(not mol.is_atom_in_cycle(n) for n in atom.edges if not n.is_hydrogen()))
        donor = next(index[n] for n in mol.atoms[attachment].edges if n.is_carbon() and mol.is_atom_in_cycle(n))
        h_atom = next(index[n] for n in mol.atoms[donor].edges if n.is_hydrogen())
        self.assertEqual(near_attack(xyz, spc, [(radical, h_atom)]), xyz)

    def test_the_fragments_of_a_two_molecule_endpoint_keep_their_charge_and_multiplicity(self):
        """C2H5 -> C2H4 + H: the product endpoint's fragments are C2H4 (singlet) and H (doublet)"""
        fragments = endpoint_structure(self.dissociation, well=1)['fragments']
        p_xyz = neb_endpoints(self.dissociation)[1]
        by_formula = {''.join(sorted(p_xyz['symbols'][i] for i in f['atoms'])): (f['charge'], f['multiplicity'])
                      for f in fragments}
        self.assertEqual(by_formula, {'CCHHHH': (0, 1), 'H': (0, 2)})
        self.assertEqual(endpoint_structure(self.dissociation, well=0).keys(), {'bonds'})

    def test_a_reaction_without_a_ts_species_gets_one_of_all_its_atoms(self):
        """A reaction given without a TS species gets a placeholder of all its reactant molecules' atoms"""
        for reactants, product, n_atoms, multiplicity in ((('C=C', '[H]'), 'C[CH2]', 7, 2),
                                                          (('[CH3]', 'C=C'), 'CC[CH2]', 10, 2),
                                                          (('[CH3]', '[CH3]'), 'CC', 8, 1)):
            with self.subTest(reactants=reactants):
                species = {smiles: ARCSpecies(label=f'R{i}', smiles=smiles) for i, smiles in enumerate(reactants)}
                rxn = ARCReaction(label=' + '.join(species[smiles].label for smiles in reactants) + ' <=> P',
                                  r_species=list(species.values()), p_species=[ARCSpecies(label='P', smiles=product)])
                ASENEBAdapter(execution_type='incore', job_type='tsg', project='test_ase_neb',
                              project_directory=os.path.join(self.project_directory, 'test_ase_neb_placeholder'),
                              reactions=[rxn], level=self.uma, tsg=0, testing=True)
                self.assertTrue(rxn.ts_species.is_ts)
                self.assertEqual(rxn.ts_species.number_of_atoms, n_atoms)
                self.assertEqual(rxn.ts_species.multiplicity, multiplicity)

    def test_candidate_endpoints(self):
        """Several atom maps give distinct bands, shortest first, and the reaction keeps its own map."""
        original = list(self.dissociation.atom_map)
        bands = candidate_endpoints(self.dissociation, n_bands=3)
        self.assertGreaterEqual(len(bands), 2)
        self.assertLessEqual(len(bands), 3)
        self.assertEqual([b['path_rmsd'] for b in bands], sorted(b['path_rmsd'] for b in bands))
        self.assertEqual(len({tuple(b['atom_map']) for b in bands}), len(bands))
        for band in bands:
            self.assertEqual(band['xyz']['symbols'], band['product_xyz']['symbols'])
        self.assertEqual(list(self.dissociation.atom_map), original)
        self.assertEqual(len(candidate_endpoints(self.dissociation, n_bands=1)), 1)

    def test_moved_h_product(self):
        """A hydrogen transfer gets a product endpoint in which only the migrating H moved, onto its acceptor."""
        r_xyz, _ = neb_endpoints(self.h_shift)
        formed, broken = self.h_shift.get_formed_and_broken_bonds()
        transfers = h_transfers(self.h_shift, formed, broken, tuple(r_xyz['symbols']))
        self.assertEqual(len(transfers), 1)
        (h, acceptor), = transfers
        self.assertEqual((r_xyz['symbols'][h], r_xyz['symbols'][acceptor]), ('H', 'O'))
        mol = self.h_shift.r_species[0].mol
        neighbors = {i: {mol.atoms.index(n) for n in atom.edges} for i, atom in enumerate(mol.atoms)}
        moved = moved_h_product(r_xyz, transfers, neighbors)
        r, p = np.array(r_xyz['coords']), np.array(moved['coords'])
        oh_bond = get_single_bond_length('O', 'H')
        self.assertAlmostEqual(float(np.linalg.norm(p[h] - p[acceptor])), oh_bond, places=6)
        for n in neighbors[acceptor] - {h}:
            cosine = np.dot(p[h] - p[acceptor], p[n] - p[acceptor]) / oh_bond / np.linalg.norm(p[n] - p[acceptor])
            self.assertGreaterEqual(np.degrees(np.arccos(cosine)), 99.9)
        others = [i for i in range(len(r)) if i != h]
        np.testing.assert_allclose(p[others], r[others])
        formed, broken = self.dissociation.get_formed_and_broken_bonds()
        self.assertIsNone(h_transfers(self.dissociation, formed, broken, tuple(r_xyz['symbols'])))
        bands = candidate_endpoints(self.h_shift, n_bands=3)
        self.assertLessEqual(sum(b['moved_h'] for b in bands), 1)
        original = self.h_shift.atom_map
        for band in bands:
            self.h_shift.atom_map = band['atom_map']
            formed, broken = self.h_shift.get_formed_and_broken_bonds()
            self.h_shift.atom_map = original
            product_bonds = band['product_structure']['bonds']
            self.assertTrue(all(tuple(sorted(bond)) in product_bonds for bond in formed))
            self.assertFalse(any(tuple(sorted(bond)) in product_bonds for bond in broken))
            self.assertTrue(all(tuple(sorted(bond)) in band['reactant_structure']['bonds'] for bond in broken))

    def test_resolve_level(self):
        """The band runs at an ASE level, also given as the dict a restarted job restores; a DFT TS-guess level is not
        one."""
        self.assertEqual(resolve_level(self.uma).method, 'uma-s-1p2')
        self.assertEqual(resolve_level(self.uma.as_dict()).method, 'uma-s-1p2')
        with self.assertRaises(DependencyError):
            resolve_level(Level(method='wb97xd', basis='def2svp'))
        with self.assertRaises(DependencyError):
            resolve_level(None)

    def test_write_input_file(self):
        """The adapter writes a 'neb' job for ase_script.py with both endpoints and the band settings."""
        job = ASENEBAdapter(execution_type='incore',
                            job_type='tsg',
                            project='test_ase_neb',
                            project_directory=os.path.join(self.project_directory, 'test_ase_neb'),
                            reactions=[self.dissociation],
                            level=self.uma,
                            tsg=0,
                            testing=True,
                            )
        self.assertEqual(job.job_adapter, 'ase_neb')
        os.makedirs(job.local_path, exist_ok=True)
        job.write_input_file()
        content = read_yaml_file(os.path.join(job.local_path, 'input.yml'))
        self.assertEqual(content['job_type'], 'neb')
        self.assertEqual(tuple(content['xyz']['symbols']), tuple(content['product_xyz']['symbols']))
        self.assertEqual(content['multiplicity'], 2)
        self.assertEqual(content['settings']['calculator'], 'uma')
        self.assertEqual(content['settings']['model'], 'uma-s-1p2')
        self.assertIn('neb_images', content['settings'])
        self.assertNotIn('neb_bands', content['settings'])
        self.assertGreaterEqual(len(content['bands']), 1)
        self.assertEqual(content['bands'][0]['xyz']['coords'], content['xyz']['coords'])
        with self.assertRaises(DependencyError):
            ASENEBAdapter(execution_type='incore', job_type='tsg', project='test_ase_neb',
                          project_directory=os.path.join(self.project_directory, 'test_ase_neb'),
                          reactions=[self.abstraction], level=self.uma, tsg=0, testing=True)


ETHYLENE_COORDS = [[float(x) for x in line.split()[1:]] for line in ETHYLENE.splitlines()]


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
