#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.mapping.channel_geometry module
"""

import unittest

import numpy as np

import arc.mapping.channel_geometry as cg
from arc.reaction import ARCReaction
from arc.species import ARCSpecies
from arc.species.converter import str_to_xyz


# 2-methylbutyl, [CH2]C(C)CC: C0 is the radical center, C1 the stereocenter, C3 the CH2 whose hydrogens H11 and
# H12 are diastereotopic, so the 1,3 shifts C3 -> C0 of H11 and of H12 are two channels. The geometries here are
# ARC's force-field conformers generated from the SMILES (``ARCSpecies.generate_conformers``).
R_XYZ = """C      -1.04302937   -0.75471317    1.01961965
C      -0.50950363    0.33389656    0.13816478
C       0.80829260    0.85418916    0.71191483
C      -1.51124828    1.48823067   -0.03503604
C      -2.79497332    1.06854629   -0.74066431
H      -1.60978327   -0.51622801    1.91294139
H      -0.71741165   -1.77812401    0.86969746
H      -0.30438873   -0.10053195   -0.84830677
H       1.53964508    0.04470660    0.81605210
H       0.66549721    1.30772581    1.69944204
H       1.24525200    1.61256679    0.05326068
H      -1.76487953    1.92318464    0.94003741
H      -1.04291800    2.28706906   -0.62360787
H      -3.35596506    0.33513112   -0.15356724
H      -2.57846342    0.63394476   -1.72174962
H      -3.44156466    1.93894106   -0.89188141"""

P_XYZ = """C      -0.72556549   -1.48650350    0.05965390
C      -0.41160363   -0.02782528    0.38629960
C       0.65783145    0.51426227   -0.56138964
C       0.03826996    0.10999836    1.81287105
C      -0.96641640    0.27388927    2.89953944
H       0.15552302   -2.12582844    0.18662246
H      -1.51838431   -1.87433024    0.70879806
H      -1.06704126   -1.58632963   -0.97635649
H      -1.32151865    0.56711348    0.24039220
H       0.31932894    0.45419359   -1.60145491
H       1.59354262   -0.05053202   -0.47958788
H       0.87893943    1.56512013   -0.34334286
H       1.05441501   -0.16221971    2.08201628
H      -1.45816825   -0.67910977    3.11353424
H      -0.47433938    0.61933603    3.81360542
H      -1.72463014    1.01292818    2.62520390"""

# 4-fluoropentyl, [CH2]CCC(C)F: C2 is the donor of the 1,3 shift to C0 and C3 the spectator stereocenter, one of the
# donor's own substituents. ARC's force-field conformer from the SMILES.
FLUOROPENTYL_XYZ = """C       2.60609714    0.62000237   -0.24489112
C       1.46321181   -0.34012557   -0.23160092
C       0.12091441    0.37661510   -0.08646672
C      -1.03186716   -0.62119866   -0.03105088
C      -2.37286042    0.06960181    0.13647778
F      -1.06207702   -1.31747304   -1.20179736
H       3.58412313    0.29447075    0.09198597
H       2.53392878    1.55781602   -0.78467823
H       1.60221704   -1.03918228    0.60097209
H       1.48320854   -0.92486069   -1.15785438
H       0.12188435    0.99251623    0.82141989
H      -0.02141675    1.05022328   -0.94105518
H      -0.88195463   -1.34304571    0.77868919
H      -2.56698461    0.75019746   -0.69900425
H      -3.17932571   -0.67064117    0.13978518
H      -2.41531122    0.63731374    1.07072027"""

# The representative maps of the two channels, as arc.mapping.cluster gives them for these geometries.
MAP_H11 = [2, 1, 0, 3, 4, 10, 11, 8, 6, 7, 5, 9, 12, 14, 13, 15]
MAP_H12 = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 7, 13, 14, 15]


def bridged(xyz: dict, hydrogen: int, donor: int = 3, acceptor: int = 0, pivot: int = 1,
            distance: float = 1.5) -> dict:
    """
    The reactant with ``hydrogen`` moved to bridge the donor and the acceptor, across their axis from the pivot,
    as in the four-membered ring of a 1,3 shift.
    """
    coords = np.array(xyz['coords'], dtype=float)
    middle = (coords[donor] + coords[acceptor]) / 2
    axis = coords[acceptor] - coords[donor]
    axis /= np.linalg.norm(axis)
    offset = middle - coords[pivot]
    offset -= np.dot(offset, axis) * axis
    offset /= np.linalg.norm(offset)
    half = np.linalg.norm(coords[acceptor] - coords[donor]) / 2
    coords[hydrogen] = middle + offset * np.sqrt(distance ** 2 - half ** 2)
    return {**xyz, 'coords': tuple(tuple(float(v) for v in row) for row in coords)}


def mirrored(xyz: dict) -> dict:
    """The mirror image of a structure."""
    return {**xyz, 'coords': tuple((-x, y, z) for x, y, z in xyz['coords'])}


class TestChannelGeometry(unittest.TestCase):
    """
    Contains unit tests for the geometry of one reaction channel.
    """

    @classmethod
    def setUpClass(cls):
        """A method that is run before all unit tests in this class."""
        cls.maxDiff = None
        cls.r_xyz = str_to_xyz(R_XYZ)
        cls.rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]C(C)CC', xyz=cls.r_xyz)],
                              p_species=[ARCSpecies(label='P', smiles='CC(C)[CH]C', xyz=str_to_xyz(P_XYZ))])
        cls.h11 = cg.single_hydrogen_migration(cls.rxn, MAP_H11)
        cls.h12 = cg.single_hydrogen_migration(cls.rxn, MAP_H12)

    def test_single_hydrogen_migration(self):
        """Test that the migrating hydrogen, the donor and the acceptor are read from a channel's map."""
        self.assertEqual(self.h11, {'hydrogen': 11, 'donor': 3, 'acceptor': 0})
        self.assertEqual(self.h12, {'hydrogen': 12, 'donor': 3, 'acceptor': 0})
        self.assertIsNone(cg.single_hydrogen_migration(self.rxn, None))
        self.assertIsNone(cg.single_hydrogen_migration(self.rxn, MAP_H12[:-1]))
        self.assertIsNone(cg.single_hydrogen_migration(self.rxn, list(range(16))))  # Changes many bonds.

    def test_channel_bond_signature(self):
        """Test the bonds a channel breaks and forms."""
        self.assertEqual(cg.channel_bond_signature(self.rxn, MAP_H12), (((3, 12),), ((0, 12),)))
        self.assertEqual(cg.channel_bond_signature(self.rxn, MAP_H11), (((3, 11),), ((0, 11),)))
        self.assertIsNone(cg.channel_bond_signature(self.rxn, None))

    def test_stereocenters(self):
        """Test that only C1 is a stereocenter of 2-methylbutyl, and none of n-butyl or of isobutane."""
        graph = cg.build_complex_graph(self.rxn.r_species)
        self.assertEqual(cg.stereocenters(graph), [1])
        self.assertEqual(cg.stereocenters(graph, exclude={1}), [])
        self.assertEqual(cg.stereocenters(cg.build_complex_graph([ARCSpecies(label='nC4H9', smiles='[CH2]CCC')])), [])
        self.assertEqual(cg.stereocenters(cg.build_complex_graph([ARCSpecies(label='iC4H10', smiles='CC(C)C')])), [])

    def test_compare_configuration(self):
        """Test that a structure's face is compared with the reactant's, and a mirror image is the same face."""
        self.assertEqual(cg.compare_configuration(self.rxn, self.h12, self.r_xyz)['status'], 'consistent')
        ts_h12 = bridged(self.r_xyz, hydrogen=12)
        self.assertEqual(cg.compare_configuration(self.rxn, self.h12, ts_h12)['status'], 'consistent')
        self.assertEqual(cg.compare_configuration(self.rxn, self.h12, mirrored(ts_h12))['status'], 'consistent')
        other_face = cg.reflect_donor_substituents(self.rxn, self.h12, ts_h12)
        report = cg.compare_configuration(self.rxn, self.h12, other_face)
        self.assertEqual(report['status'], 'donor_inverted')
        self.assertEqual(report['donor'], -1)
        self.assertEqual(report['spectators'], {1: 1})
        self.assertEqual(cg.compare_configuration(self.rxn, None, ts_h12)['status'], 'not_applicable')

    def test_compare_configuration_without_a_spectator(self):
        """Test that the faces of a donor without a spectator stereocenter are not compared."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='nC4H9', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='sC4H9', smiles='C[CH]CC')])
        migration = {'hydrogen': 8, 'donor': 2, 'acceptor': 0}
        self.assertEqual(cg.compare_configuration(rxn, migration, rxn.r_species[0].get_xyz())['status'],
                         'no_spectator')

    def test_reflect_donor_substituents(self):
        """Test that the reflection inverts the donor and moves only its substituents outside the ring."""
        ts_h12 = bridged(self.r_xyz, hydrogen=12)
        other_face = cg.reflect_donor_substituents(self.rxn, self.h12, ts_h12)
        moved = [i for i, (a, b) in enumerate(zip(ts_h12['coords'], other_face['coords']))
                 if np.linalg.norm(np.array(a) - np.array(b)) > 1e-6]
        self.assertEqual(moved, [4, 11, 13, 14, 15])  # C4 with its hydrogens, and H11.
        repaired = cg.reflect_donor_substituents(self.rxn, self.h12, other_face)
        self.assertTrue(np.allclose(np.array(repaired['coords']), np.array(ts_h12['coords'])))
        self.assertIsNone(cg.reflect_donor_substituents(self.rxn, None, ts_h12))

    def test_reflect_donor_substituents_with_a_spectator_among_them(self):
        """
        Test that the ring side is reflected when a spectator stereocenter is one of the donor's substituents, as in
        4-fluoropentyl, where reflecting the substituents would invert C3 along with the donor.
        """
        r_xyz = str_to_xyz(FLUOROPENTYL_XYZ)
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC(C)F', xyz=r_xyz)],
                          p_species=[ARCSpecies(label='P', smiles='CC[CH]C(C)F')])
        migration = {'hydrogen': 10, 'donor': 2, 'acceptor': 0}
        ts_h10 = bridged(r_xyz, hydrogen=10, donor=2, acceptor=0, pivot=1)
        self.assertEqual(cg.compare_configuration(rxn, migration, ts_h10)['status'], 'consistent')
        other_face = cg.reflect_donor_substituents(rxn, migration, ts_h10)
        report = cg.compare_configuration(rxn, migration, other_face)
        self.assertEqual(report['status'], 'donor_inverted')
        self.assertEqual(report['spectators'], {3: 1})
        moved = [i for i, (a, b) in enumerate(zip(ts_h10['coords'], other_face['coords']))
                 if np.linalg.norm(np.array(a) - np.array(b)) > 1e-6]
        self.assertEqual(moved, [0, 1, 6, 7, 8, 9, 10])  # C0 and C1 with their hydrogens, and the bridging H10.
        repaired = cg.reflect_donor_substituents(rxn, migration, other_face)
        self.assertEqual(cg.compare_configuration(rxn, migration, repaired)['status'], 'consistent')
        self.assertTrue(np.allclose(np.array(repaired['coords']), np.array(ts_h10['coords'])))

    def test_bridging_hydrogens(self):
        """Test that the bridging hydrogen is found between the donor and the acceptor."""
        self.assertEqual(cg.bridging_hydrogens(bridged(self.r_xyz, hydrogen=12), donor=3, acceptor=0), [12])
        self.assertEqual(cg.bridging_hydrogens(self.r_xyz, donor=3, acceptor=0), [])

    def test_check_saddle_point_channel(self):
        """Test the channel check of a saddle point on the cases 2-methylbutyl presents."""
        ts_h12 = bridged(self.r_xyz, hydrogen=12)
        ts_h11 = bridged(self.r_xyz, hydrogen=11)
        mode = np.zeros((16, 3))
        mode[12] = (0.9, 0.1, 0.0)
        mode[3] = (0.1, 0.0, 0.0)
        # The requested face.
        passed, reason = cg.check_saddle_point_channel(self.rxn, self.h12, ts_h12, imaginary_mode=mode,
                                                       stereo_split=True)
        self.assertTrue(passed, reason)
        # The requested hydrogen bridges, but on the other face.
        passed, reason = cg.check_saddle_point_channel(
            self.rxn, self.h12, cg.reflect_donor_substituents(self.rxn, self.h12, ts_h12), stereo_split=True)
        self.assertFalse(passed)
        self.assertIn('donor inverted', reason)
        # The sibling channel: the other hydrogen bridges on its own face.
        passed, reason = cg.check_saddle_point_channel(self.rxn, self.h12, ts_h11, stereo_split=True)
        self.assertFalse(passed)
        self.assertIn('sibling', reason)
        # The requested face with the two hydrogens' labels exchanged, which is the mirror image.
        passed, reason = cg.check_saddle_point_channel(
            self.rxn, self.h12, cg.reflect_donor_substituents(self.rxn, self.h11, ts_h11), stereo_split=True)
        self.assertTrue(passed, reason)
        self.assertIn('mirror image', reason)
        # Without a separate sibling channel, any hydrogen of the donor may bridge.
        passed, _ = cg.check_saddle_point_channel(self.rxn, self.h12, ts_h11, stereo_split=False)
        self.assertTrue(passed)
        # No hydrogen bridges.
        passed, reason = cg.check_saddle_point_channel(self.rxn, self.h12, self.r_xyz)
        self.assertFalse(passed)
        self.assertIn('no hydrogen bridges', reason)
        # Another atom dominates the imaginary mode.
        mode[4] = (2.0, 0.0, 0.0)
        passed, reason = cg.check_saddle_point_channel(self.rxn, self.h12, ts_h12, imaginary_mode=mode)
        self.assertFalse(passed)
        self.assertIn('imaginary mode', reason)
        # Not a single hydrogen migration.
        self.assertIsNone(cg.check_saddle_point_channel(self.rxn, None, ts_h12)[0])


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
