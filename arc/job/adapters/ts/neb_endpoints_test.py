#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapters.ts.neb_endpoints module
"""

import unittest

import numpy as np

import arc.job.adapters.ts.neb_endpoints as ne
import arc.mapping.channel_geometry as cg
from arc.mapping.channel_geometry_test import MAP_H12, P_XYZ, R_XYZ
from arc.reaction import ARCReaction
from arc.species import ARCSpecies
from arc.species.converter import str_to_xyz


class TestNEBEndpoints(unittest.TestCase):
    """
    Contains unit tests for the reactive endpoints of a band.
    """

    @classmethod
    def setUpClass(cls):
        """A method that is run before all unit tests in this class."""
        cls.rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]C(C)CC', xyz=str_to_xyz(R_XYZ))],
                              p_species=[ARCSpecies(label='P', smiles='CC(C)[CH]C', xyz=str_to_xyz(P_XYZ))])
        cls.rxn.atom_map = list(MAP_H12)
        cls.r_xyz = cls.rxn.get_reactants_xyz(return_format=dict)
        cls.p_xyz = cls.rxn.get_products_xyz(return_format=dict)

    def test_reactive_endpoints_of_a_hydrogen_migration(self):
        """Test that R* and P* keep every bond of the reactant and of the product and are closer to each other than R
        and P."""
        r_star, p_star, report = ne.reactive_endpoints_xyz(self.rxn, self.r_xyz, self.p_xyz)
        self.assertTrue(report['applied'])
        self.assertEqual((report['hydrogen'], report['donor'], report['acceptor']), (12, 3, 0))
        self.assertLess(report['rmsd_after'], report['rmsd_before'])
        self.assertIn(report['stereo'], ('consistent', 'mirrored'))
        assert_bonds_kept(self, self.rxn, r_star, p_star)

    def test_anything_else_is_returned_unchanged(self):
        """Test that endpoints without an atom map, or with another element order, pass through."""
        swapped = {**self.p_xyz, 'symbols': tuple(reversed(self.p_xyz['symbols']))}
        r_star, p_star, report = ne.reactive_endpoints_xyz(self.rxn, self.r_xyz, swapped)
        self.assertEqual(report, {'applied': False, 'reason': 'element order differs'})
        self.assertIs(p_star, swapped)
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]C(C)CC', xyz=str_to_xyz(R_XYZ))],
                          p_species=[ARCSpecies(label='P', smiles='CC(C)[CH]C', xyz=str_to_xyz(P_XYZ))])
        rxn.atom_map = MAP_H12[:-1]
        r_star, _, report = ne.reactive_endpoints_xyz(rxn, self.r_xyz, self.p_xyz)
        self.assertFalse(report['applied'])
        self.assertIs(r_star, self.r_xyz)

    def test_elements_beyond_the_first_rows(self):
        """Test that hydrogens on phosphorus and silicon have their parent, and that bromine moves with its carbon,
        since connectivity comes from the species graphs."""
        for r_smiles, p_smiles in [('[CH2]CCCP', 'C[CH]CCP'), ('[CH2]CCC[SiH3]', 'C[CH]CC[SiH3]'),
                                   ('[CH2]CCC(C)Br', 'C[CH]CC(C)Br')]:
            rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles=r_smiles)],
                              p_species=[ARCSpecies(label='P', smiles=p_smiles)])
            r_xyz = rxn.get_reactants_xyz(return_format=dict)
            p_xyz = rxn.get_products_xyz(return_format=dict)
            r_star, p_star, report = ne.reactive_endpoints_xyz(rxn, r_xyz, p_xyz)
            self.assertTrue(report['applied'], r_smiles)
            assert_bonds_kept(self, rxn, r_star, p_star)

    def test_the_rotamer_does_not_depend_on_the_frame(self):
        """Test that an alkoxy acceptor, with one neighbor, gives the same R* rotation in any orientation."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='CCCC[O]')],
                          p_species=[ARCSpecies(label='P', smiles='C[CH]CCO')])
        r_xyz = rxn.get_reactants_xyz(return_format=dict)
        p_xyz = rxn.get_products_xyz(return_format=dict)
        rotations = set()
        for seed in range(4):
            rotation = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]
            turned = [{**xyz, 'coords': tuple(tuple(float(v) for v in np.array(row) @ rotation)
                                              for row in xyz['coords'])} for xyz in (r_xyz, p_xyz)]
            rotations.add(ne.reactive_endpoints_xyz(rxn, *turned)[2]['rotation_deg'])
        self.assertEqual(len(rotations), 1)

    def test_rotamer_angles(self):
        """Test that the pivot bond is rotated in a chain and not in a ring."""
        chain = cg.neighbor_sets(cg.build_complex_graph(self.rxn.r_species))
        self.assertEqual(len(ne.rotamer_angles(chain, donor=3, pivot=1)), 3)
        ring = cg.neighbor_sets(cg.build_complex_graph([ARCSpecies(label='cC6H11', smiles='[CH]1CCCCC1')]))
        self.assertEqual(ne.rotamer_angles(ring, donor=3, pivot=2), (0.0,))

    def test_ring_bonds_are_not_rotated(self):
        """Test that no angle at a heavy atom changes for a hydrogen moving across the ring of cyclohexyl, where the
        pivot bond and every heavy-atom bond are in the ring."""
        species = ARCSpecies(label='cC6H11', smiles='[CH]1CCCCC1')
        r_xyz = species.get_xyz()
        symbols, coords = list(r_xyz['symbols']), np.array(r_xyz['coords'])
        r_neighbors = cg.neighbor_sets(cg.build_complex_graph([species]))
        hydrogen = next(i for i in sorted(r_neighbors[3]) if symbols[i] == 'H')
        p_neighbors = {i: set(others) for i, others in r_neighbors.items()}
        p_neighbors[3].discard(hydrogen)
        p_neighbors[0].add(hydrogen)
        p_neighbors[hydrogen] = {0}
        p_coords = coords.copy()
        bond = coords[hydrogen] - coords[3]
        p_coords[hydrogen] = coords[0] + 1.09 * bond / np.linalg.norm(bond)
        p_coords[:6] += np.random.default_rng(0).normal(scale=0.03, size=(6, 3))
        r_star, p_star, report = ne.reactive_endpoints(symbols, coords, p_coords, r_neighbors, p_neighbors, [])
        self.assertTrue(report['applied'])
        heavy = [i for i, s in enumerate(symbols) if s != 'H']
        self.assertTrue(np.allclose(heavy_angles(r_star, heavy, r_neighbors, hydrogen),
                                    heavy_angles(coords, heavy, r_neighbors, hydrogen), atol=1e-6))
        self.assertTrue(np.allclose(heavy_angles(p_star, heavy, r_neighbors, hydrogen),
                                    heavy_angles(p_coords, heavy, r_neighbors, hydrogen), atol=1e-6))

    def test_spectators_are_stereocenters(self):
        """Test that an isopropyl CH is not a spectator, so that a product of the opposite configuration at C1 is
        mirrored however its methyls are numbered."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]C(C)CC(C)C')],
                          p_species=[ARCSpecies(label='P', smiles='CC(C)[CH]C(C)C')])
        graph = cg.build_complex_graph(rxn.r_species)
        self.assertEqual(cg.stereocenters(graph), [1])
        coords = np.array(rxn.r_species[0].get_xyz()['coords'])
        neighbors = cg.neighbor_sets(graph)
        product = coords * np.array([-1.0, 1.0, 1.0])
        _, status = ne.match_spectator_stereo(coords, product, [1], neighbors)
        self.assertEqual(status, 'mirrored')

    def test_rotation_and_dihedral(self):
        """Test that rotating the far side of a bond changes the dihedral angle about it by the rotation."""
        coords = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, -1.0, 0.3]])
        rotated = ne.rotate_about_bond(coords, 1, 2, {3}, 0.5)
        self.assertAlmostEqual((ne.dihedral(rotated, [0, 1, 2, 3]) - ne.dihedral(coords, [0, 1, 2, 3])) % (2 * np.pi),
                               0.5, places=4)
        self.assertTrue(np.allclose(ne.superimpose(coords, coords + 1.0), coords))


def heavy_angles(coords: np.ndarray, heavy: list[int], neighbors: dict[int, set[int]], hydrogen: int) -> list[float]:
    """Every bond angle at a heavy atom, in degrees, other than those involving the migrating hydrogen."""
    angles = list()
    for b in heavy:
        for a in neighbors[b]:
            for c in neighbors[b]:
                if a < c and hydrogen not in (a, c):
                    u, v = coords[a] - coords[b], coords[c] - coords[b]
                    angles.append(float(np.degrees(np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u)
                                                                     / np.linalg.norm(v), -1, 1)))))
    return angles


def assert_bonds_kept(test: unittest.TestCase, rxn: ARCReaction, r_star: dict, p_star: dict) -> None:
    """Assert that every reactant bond is a bond in R*, and every product bond, in reactant order, one in P*."""
    reactants, products = rxn.get_reactants_and_products(return_copies=True)
    r_graph, p_graph = cg.build_complex_graph(reactants), cg.build_complex_graph(products)
    inverse = {image: index for index, image in enumerate(rxn.atom_map)}
    for pair in r_graph.bonds:
        test.assertLess(cg.bond_ratio(r_star, *tuple(pair)), 1.3)
    for pair in p_graph.bonds:
        i, j = (inverse[k] for k in pair)
        test.assertLess(cg.bond_ratio(p_star, i, j), 1.3)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
