#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapters.ts.neb_endpoints module
"""

import unittest

import numpy as np

import arc.job.adapters.ts.neb_endpoints as ne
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
        cls.rxn.atom_map = MAP_H12
        cls.r_xyz = cls.rxn.get_reactants_xyz(return_format=dict)
        cls.p_xyz = cls.rxn.get_products_xyz(return_format=dict)

    def test_reactive_endpoints_of_a_hydrogen_migration(self):
        """Test that R* and P* keep the channel's bonds and are closer to each other than R and P."""
        r_star, p_star, report = ne.reactive_endpoints_xyz(self.r_xyz, self.p_xyz)
        self.assertTrue(report['applied'])
        self.assertEqual((report['hydrogen'], report['donor'], report['acceptor']), (12, 3, 0))
        self.assertLess(report['rmsd_after'], report['rmsd_before'])
        symbols = list(self.r_xyz['symbols'])
        for before, after in ((self.r_xyz, r_star), (self.p_xyz, p_star)):
            self.assertEqual(ne.bonds_of(symbols, np.array(before['coords'])),
                             ne.bonds_of(symbols, np.array(after['coords'])))
        self.assertIn(report['stereo'], ('consistent', 'mirrored'))

    def test_anything_else_is_returned_unchanged(self):
        """Test that endpoints which are not a single hydrogen migration, or whose elements differ, pass through."""
        r_star, p_star, report = ne.reactive_endpoints_xyz(self.r_xyz, self.r_xyz)
        self.assertFalse(report['applied'])
        self.assertIs(r_star, self.r_xyz)
        swapped = {**self.p_xyz, 'symbols': tuple(reversed(self.p_xyz['symbols']))}
        r_star, p_star, report = ne.reactive_endpoints_xyz(self.r_xyz, swapped)
        self.assertEqual(report, {'applied': False, 'reason': 'element order differs'})
        self.assertIs(p_star, swapped)

    def test_ring_bonds_are_not_rotated(self):
        """Test that no torsion about a ring bond is changed, here for a hydrogen moving across the ring of cyclohexyl,
        where the pivot bond and every heavy-atom bond are in the ring: a rotation about any of them would change the
        angles at the bond's first atom (between its hydrogens and the rest of the ring), not turn a free torsion."""
        r_xyz = ARCSpecies(label='cC6H11', smiles='[CH]1CCCCC1').get_xyz()
        symbols, coords = list(r_xyz['symbols']), np.array(r_xyz['coords'])
        bonds = ne.bonds_of(symbols, coords)
        hydrogen = next(i for i in sorted(bonds[3]) if symbols[i] == 'H')  # a hydrogen of C3, across the ring from C0
        p_coords = coords.copy()
        p_coords[hydrogen] = coords[0] + 1.09 * (coords[hydrogen] - coords[3]) / np.linalg.norm(coords[hydrogen] - coords[3])
        # A slightly different ring conformation in P, so that the ring torsions of R and P differ.
        p_coords[:6] += np.random.default_rng(0).normal(scale=0.03, size=(6, 3))
        r_star, p_star, report = ne.reactive_endpoints(symbols, coords, p_coords)
        self.assertTrue(report['applied'])
        heavy = [i for i, s in enumerate(symbols) if s != 'H']

        def angles(x):
            return [float(np.degrees(np.arccos(np.clip(np.dot(x[a] - x[b], x[c] - x[b])
                                                       / np.linalg.norm(x[a] - x[b]) / np.linalg.norm(x[c] - x[b]),
                                                       -1, 1))))
                    for b in heavy for a in bonds[b] for c in bonds[b] if a < c and hydrogen not in (a, c)]

        self.assertTrue(np.allclose(angles(r_star), angles(coords), atol=1e-6))
        self.assertTrue(np.allclose(angles(p_star), angles(p_coords), atol=1e-6))

    def test_signed_volume_and_dihedral(self):
        """Test the geometric helpers on a regular tetrahedron and a planar trans arrangement."""
        tetrahedron = np.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
        self.assertAlmostEqual(abs(ne.signed_volume(tetrahedron, 0, [1, 2, 3])), 4.0)
        mirrored = tetrahedron * np.array([-1.0, 1.0, 1.0])
        self.assertEqual(np.sign(ne.signed_volume(mirrored, 0, [1, 2, 3])),
                         -np.sign(ne.signed_volume(tetrahedron, 0, [1, 2, 3])))
        trans = np.array([[1, 1, 0], [0, 0, 0], [1, 0, 0], [0, -1, 0]], dtype=float)
        self.assertAlmostEqual(abs(np.degrees(ne.dihedral(trans, 0, 1, 2, 3))), 180.0)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
