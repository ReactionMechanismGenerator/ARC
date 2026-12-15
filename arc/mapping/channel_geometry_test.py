#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.mapping.channel_geometry module
"""

import unittest

import numpy as np

import arc.mapping.channel_geometry as cg
from arc.exceptions import InputError
from arc.reaction import ARCReaction
from arc.species import ARCSpecies
from arc.species.converter import str_to_xyz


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

MAP_H11 = [2, 1, 0, 3, 4, 10, 11, 8, 6, 7, 5, 9, 12, 14, 13, 15]
MAP_H12 = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 7, 13, 14, 15]


def bridged(xyz: dict, hydrogen: int, donor: int = 3, acceptor: int = 0, pivot: int = 1,
            distance: float = 1.5) -> dict:
    """
    The reactant with ``hydrogen`` moved to bridge the donor and the acceptor, across their axis from the pivot,
    as in the four-membered ring of a 1,3 shift.

    R_XYZ and P_XYZ are ARC's force-field conformers of 2-methylbutyl, [CH2]C(C)CC, and of 3-methylbutan-2-yl. C0 is
    the radical center, C1 the stereocenter and C3 the CH2 whose hydrogens H11 and H12 are diastereotopic, so the 1,3
    shifts C3 -> C0 of H11 and of H12 are two channels, with the representative maps MAP_H11 and MAP_H12.
    FLUOROPENTYL_XYZ is 4-fluoropentyl, [CH2]CCC(C)F, whose spectator stereocenter C3 is a substituent of the donor
    C2 of the 1,3 shift to C0.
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


def shifted(xyz: dict, hydrogen: int, donor: int, acceptor: int) -> dict:
    """The reactant with ``hydrogen`` moved halfway along the donor-acceptor bond, on its own face, as at the
    saddle point of a 1,2 shift."""
    coords = np.array(xyz['coords'], dtype=float)
    coords[hydrogen] += (coords[acceptor] - coords[donor]) / 2
    return {**xyz, 'coords': tuple(tuple(float(v) for v in row) for row in coords)}


def mirrored(xyz: dict) -> dict:
    """The mirror image of a structure."""
    return {**xyz, 'coords': tuple((-x, y, z) for x, y, z in xyz['coords'])}


def channel_records(rxn: ARCReaction) -> dict[int, dict]:
    """The channel records of a single hydrogen migration, keyed by the hydrogen each representative map moves."""
    clusters = rxn.atom_map_clusters
    return {cg.single_hydrogen_migration(rxn, cluster.representative)['hydrogen']:
            cg.channel_record(cluster, index=k, n_channels=len(clusters)) for k, cluster in enumerate(clusters)}


def migration(smiles_r: str, smiles_p: str) -> ARCReaction:
    """A unimolecular reaction whose reactant has a force-field geometry."""
    xyz = ARCSpecies(label='R', smiles=smiles_r).get_xyz()
    return ARCReaction(r_species=[ARCSpecies(label='R', smiles=smiles_r, xyz=xyz)],
                       p_species=[ARCSpecies(label='P', smiles=smiles_p)])


def hydrogens_of(rxn: ARCReaction, atom: int) -> list[int]:
    """The hydrogens bonded to an atom of the reactant."""
    neighbors = cg.neighbor_sets(cg.build_complex_graph(rxn.r_species))
    return sorted(n for n in neighbors[atom] if rxn.r_species[0].mol.atoms[n].is_hydrogen())


def on_channel(rxn: ARCReaction, record: dict, xyz: dict) -> bool | None:
    """Whether a structure is on a channel's face."""
    return cg.structure_on_channel(cg.channel_paths(rxn, record), xyz)[0]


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
        cls.records = channel_records(cls.rxn)
        cls.ts_h12 = bridged(cls.r_xyz, hydrogen=12)
        cls.ts_h11 = bridged(cls.r_xyz, hydrogen=11)

    def checked(self, record: dict, xyz: dict, imaginary_mode=None) -> tuple:
        """The channel check of a structure against a channel of 2-methylbutyl."""
        self.rxn.channel = record
        return cg.check_saddle_point_channel(self.rxn, xyz, imaginary_mode=imaginary_mode)

    def test_single_hydrogen_migration(self):
        """Test that the migrating hydrogen, the donor and the acceptor are read from a channel's map."""
        self.assertEqual(cg.single_hydrogen_migration(self.rxn, MAP_H11), {'hydrogen': 11, 'donor': 3, 'acceptor': 0})
        self.assertEqual(cg.single_hydrogen_migration(self.rxn, MAP_H12), {'hydrogen': 12, 'donor': 3, 'acceptor': 0})
        self.assertIsNone(cg.single_hydrogen_migration(self.rxn, None))
        self.assertIsNone(cg.single_hydrogen_migration(self.rxn, MAP_H12[:-1]))
        self.assertIsNone(cg.single_hydrogen_migration(self.rxn, list(range(16))))

    def test_channel_record_and_paths(self):
        """Test that each of 2-methylbutyl's two channels is recorded with its own label and has one path of two."""
        self.assertEqual(sorted(self.records), [11, 12])
        for hydrogen, record in self.records.items():
            self.assertEqual(set(record), set(cg.CHANNEL_KEYS))
            self.assertEqual((record['degeneracy'], record['stereo_split'], record['n_channels']), (1, True, 2))
            self.assertIs(cg.check_channel_record(record), record)
            paths = cg.channel_paths(self.rxn, record)
            self.assertEqual(len(paths.siblings), 2)
            self.assertEqual([cg.bond_signature(center) for center in paths.centers],
                             [(((3, hydrogen),), ((0, hydrogen),))])
        self.assertNotEqual(self.records[11]['label'], self.records[12]['label'])
        self.assertIsNone(cg.channel_paths(self.rxn, {**self.records[12], 'atom_map': MAP_H12[:-1]}))

    def test_check_channel_record(self):
        """Test that a channel record with a missing key or a value of the wrong type is rejected."""
        record = self.records[12]
        for bad in ({'atom_map': MAP_H12},
                    {**record, 'index': 2},
                    {**record, 'degeneracy': '1'},
                    {**record, 'label': 3},
                    {**record, 'extra': None}):
            with self.assertRaises(InputError):
                cg.check_channel_record(bad)

    def test_stereocenters(self):
        """Test that only C1 is a stereocenter of 2-methylbutyl, and none of n-butyl or of isobutane."""
        graph = cg.build_complex_graph(self.rxn.r_species)
        self.assertEqual(cg.stereocenters(graph), [1])
        self.assertEqual(cg.stereocenters(graph, exclude={1}), [])
        self.assertEqual(cg.stereocenters(cg.build_complex_graph([ARCSpecies(label='nC4H9', smiles='[CH2]CCC')])), [])
        self.assertEqual(cg.stereocenters(cg.build_complex_graph([ARCSpecies(label='iC4H10', smiles='CC(C)C')])), [])

    def test_structure_on_channel(self):
        """Test that a structure, or its mirror image, is on the face of the channel whose hydrogen bridges."""
        self.assertTrue(on_channel(self.rxn, self.records[12], self.ts_h12))
        self.assertTrue(on_channel(self.rxn, self.records[12], mirrored(self.ts_h12)))
        self.assertFalse(on_channel(self.rxn, self.records[11], self.ts_h12))
        self.assertTrue(on_channel(self.rxn, self.records[11], self.ts_h11))
        self.assertIsNone(on_channel(self.rxn, {**self.records[12], 'label': None}, self.ts_h11))

    def test_reflect_substituents_and_repair_face(self):
        """Test that the reflection inverts the donor, moving only its substituents outside the ring, and that the
        repair reflects a structure on the other face back."""
        graph = cg.build_complex_graph(self.rxn.r_species)
        other_face = cg.reflect_substituents(graph, self.ts_h12, atom=3, partner=0, hydrogen=12)
        moved = [i for i, (a, b) in enumerate(zip(self.ts_h12['coords'], other_face['coords']))
                 if np.linalg.norm(np.array(a) - np.array(b)) > 1e-6]
        self.assertEqual(moved, [4, 11, 13, 14, 15])
        self.assertFalse(on_channel(self.rxn, self.records[12], other_face))
        repaired = cg.repair_face(cg.channel_paths(self.rxn, self.records[12]), other_face)
        self.assertTrue(repaired)
        self.assertTrue(np.allclose(np.array(repaired[0]['coords']), np.array(self.ts_h12['coords'])))

    def test_repair_face_with_a_spectator_among_the_substituents(self):
        """Test that 4-fluoropentyl, whose spectator stereocenter C3 is a substituent of the donor, is repaired by
        reflecting the ring side, since reflecting the substituents would invert C3 along with the donor."""
        r_xyz = str_to_xyz(FLUOROPENTYL_XYZ)
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC(C)F', xyz=r_xyz)],
                          p_species=[ARCSpecies(label='P', smiles='CC[CH]C(C)F')])
        records = channel_records(rxn)
        hydrogen = 10 if 10 in records else 11
        ts = bridged(r_xyz, hydrogen=hydrogen, donor=2, acceptor=0, pivot=1)
        self.assertTrue(on_channel(rxn, records[hydrogen], ts))
        graph = cg.build_complex_graph(rxn.r_species)
        other_face = cg.reflect_substituents(graph, ts, atom=2, partner=0, hydrogen=hydrogen, ring_side=True)
        self.assertFalse(on_channel(rxn, records[hydrogen], other_face))
        repaired = cg.repair_face(cg.channel_paths(rxn, records[hydrogen]), other_face)
        self.assertTrue(repaired)
        self.assertTrue(on_channel(rxn, records[hydrogen], repaired[0]))

    def test_check_saddle_point_channel(self):
        """Test the channel check of a saddle point on the cases 2-methylbutyl presents."""
        mode = np.zeros((16, 3))
        mode[12] = (0.9, 0.1, 0.0)
        mode[3] = (0.1, 0.0, 0.0)
        passed, reason = self.checked(self.records[12], self.ts_h12, imaginary_mode=mode)
        self.assertTrue(passed, reason)
        graph = cg.build_complex_graph(self.rxn.r_species)
        passed, reason = self.checked(self.records[12], cg.reflect_substituents(graph, self.ts_h12, 3, 0, 12))
        self.assertFalse(passed)
        self.assertIn('face of another channel', reason)
        self.assertFalse(self.checked(self.records[12], self.ts_h11)[0])
        passed, reason = self.checked(self.records[12], cg.reflect_substituents(graph, self.ts_h11, 3, 0, 11))
        self.assertTrue(passed, reason)
        self.assertTrue(self.checked({**self.records[12], 'label': None, 'stereo_split': False}, self.ts_h11)[0])
        passed, reason = self.checked(self.records[12], self.r_xyz)
        self.assertFalse(passed)
        self.assertIn('bonding distance', reason)
        mode[4] = (2.0, 0.0, 0.0)
        passed, reason = self.checked(self.records[12], self.ts_h12, imaginary_mode=mode)
        self.assertFalse(passed)
        self.assertIn('imaginary mode', reason)

    def test_a_saddle_point_in_another_atom_order_is_not_checked(self):
        """Test that a saddle point whose carbons are listed in reverse, with the same element sequence, is not
        checked rather than failed."""
        order = [4, 3, 2, 1, 0] + list(range(5, 16))
        reordered = {**self.ts_h12, 'coords': tuple(self.ts_h12['coords'][i] for i in order)}
        passed, reason = self.checked(self.records[12], reordered)
        self.assertIsNone(passed)
        self.assertIn('reactant order', reason)
        self.assertIsNone(self.checked({**self.records[12], 'atom_map': MAP_H12[:-1]}, self.ts_h12)[0])

    def test_an_equivalent_donor_belongs_to_the_channel(self):
        """Test that in 3-pentoxy a hydrogen of either CH2 group bridging to the oxygen is a path of the channel
        whose representative names the other, and that the two diastereotopic hydrogens of one CH2 group, though
        3-pentoxy has no stereocenter, are told apart."""
        rxn = migration('CCC([O])CC', 'C[CH]C(O)CC')
        records = channel_records(rxn)
        self.assertEqual(sorted(record['degeneracy'] for record in records.values()), [2, 2])
        hydrogen, record = next(iter(sorted(records.items())))
        donor = cg.single_hydrogen_migration(rxn, record['atom_map'])['donor']
        other_donor = 4 if donor == 1 else 1
        paths = cg.channel_paths(rxn, record)
        xyz = rxn.r_species[0].get_xyz()
        on_its_face = [h for h in hydrogens_of(rxn, other_donor)
                       if cg.structure_on_channel(paths, bridged(xyz, h, donor=other_donor, acceptor=3, pivot=2))[0]]
        self.assertEqual(len(on_its_face), 1)
        sibling = next(h for h in hydrogens_of(rxn, donor) if h != hydrogen)
        self.assertFalse(cg.structure_on_channel(paths, bridged(xyz, sibling, donor=donor, acceptor=3, pivot=2))[0])

    def test_the_hydrogens_of_a_substituted_ring_are_told_apart(self):
        """Test that each channel of a 1,2 shift in 4-methylcyclohexyl rejects the other channel's hydrogen."""
        rxn = migration('CC1CC[CH]CC1', 'CC1C[CH]CCC1')
        records = channel_records(rxn)
        self.assertEqual(len(records), 2)
        xyz = rxn.r_species[0].get_xyz()
        for hydrogen, record in records.items():
            donor = cg.single_hydrogen_migration(rxn, record['atom_map'])['donor']
            sibling = next(h for h in hydrogens_of(rxn, donor) if h != hydrogen)
            paths = cg.channel_paths(rxn, record)
            self.assertTrue(cg.structure_on_channel(paths, shifted(xyz, hydrogen, donor=donor, acceptor=4))[0])
            self.assertFalse(cg.structure_on_channel(paths, shifted(xyz, sibling, donor=donor, acceptor=4))[0])

    def test_relabeled_methyl_hydrogens_pass(self):
        """Test that exchanging the labels of two hydrogens of a methyl donor that stay does not change the verdict,
        for a channel that is not separated from a sibling."""
        rxn = migration('[CH2]C(C)CC', '[CH2]CC(C)C')
        clusters = rxn.atom_map_clusters
        cluster = next(c for c in clusters if cg.single_hydrogen_migration(rxn, c.representative)['donor'] == 4)
        rxn.channel = cg.channel_record(cluster, index=0, n_channels=len(clusters))
        hydrogen = cg.single_hydrogen_migration(rxn, cluster.representative)['hydrogen']
        ts = bridged(rxn.r_species[0].get_xyz(), hydrogen, donor=4, acceptor=0, pivot=3, distance=1.4)
        stay = [h for h in hydrogens_of(rxn, 4) if h != hydrogen]
        coords = list(ts['coords'])
        coords[stay[0]], coords[stay[1]] = coords[stay[1]], coords[stay[0]]
        for xyz in (ts, {**ts, 'coords': tuple(coords)}):
            passed, reason = cg.check_saddle_point_channel(rxn, xyz)
            self.assertTrue(passed, reason)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
