#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.checks.freq module
"""

import os
import unittest

from arc.checks.freq import (BENT_GEOMETRY_THRESHOLD,
                             LINEAR_GEOMETRY_TOLERANCE,
                             SAME_LINEAR_GEOMETRY_TOLERANCE,
                             get_expected_number_of_vibrational_modes,
                             get_linear_mode_count_mismatch,
                             is_graph_linear,
                             is_same_linear_geometry,
                             )
from arc.common import ARC_TESTING_PATH
from arc.parser.parser import parse_frequencies, parse_geometry
from arc.species.converter import str_to_xyz, xyz_from_data
from arc.species.species import ARCSpecies
from arc.species.vectors import project_onto_best_fit_line


def bent_co2(offset: float) -> dict:
    """
    Get a CO2 geometry along z whose carbon is moved ``offset`` Angstrom off the O-O axis.

    Args:
        offset (float): The displacement of the carbon atom, in Angstrom.

    Returns:
        dict: The geometry.
    """
    return xyz_from_data(coords=[[offset, 0.0, 0.0], [0.0, 0.0, 1.16], [0.0, 0.0, -1.16]], symbols=['C', 'O', 'O'])


class TestFreqChecks(unittest.TestCase):
    """
    Contains unit tests for the arc.checks.freq module.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.hcch_path = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H2_freq_QChem_missing_mode.out')
        cls.co2_path = os.path.join(ARC_TESTING_PATH, 'freq', 'CO2_freq_QChem.out')
        cls.c2h6_path = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        cls.so2_xyz = str_to_xyz("""S       0.00000000    0.00000000    0.37090000
O       0.00000000    1.24310000   -0.37090000
O       0.00000000   -1.24310000   -0.37090000""")
        cls.co2_freqs = [667.0, 667.0, 1333.0, 2349.0]

    def test_get_expected_number_of_vibrational_modes(self):
        """Test the 3N-5 / 3N-6 vibrational mode count"""
        self.assertEqual(get_expected_number_of_vibrational_modes(1, is_linear=False), 0)
        self.assertEqual(get_expected_number_of_vibrational_modes(1, is_linear=True), 0)
        self.assertEqual(get_expected_number_of_vibrational_modes(2, is_linear=True), 1)
        self.assertEqual(get_expected_number_of_vibrational_modes(4, is_linear=True), 7)
        self.assertEqual(get_expected_number_of_vibrational_modes(4, is_linear=False), 6)
        self.assertEqual(get_expected_number_of_vibrational_modes(8, is_linear=False), 18)

    def test_is_graph_linear(self):
        """Test the verdict of the molecular graph, and that a species without a graph has none"""
        self.assertTrue(is_graph_linear(ARCSpecies(label='HCCH', smiles='C#C')))
        self.assertTrue(is_graph_linear(ARCSpecies(label='HCN', smiles='C#N')))
        self.assertFalse(is_graph_linear(ARCSpecies(label='C2H6', smiles='CC')))
        no_graph = ARCSpecies(label='HCCH', smiles='C#C')
        no_graph.mol = None
        self.assertIsNone(is_graph_linear(no_graph))

    def test_linear_species_missing_a_mode(self):
        """Test that the Q-Chem HCCH freq log with 3N-6 modes, 3.2e-5 Angstrom from linear, is a shortfall"""
        xyz = parse_geometry(self.hcch_path)
        freqs = parse_frequencies(self.hcch_path)
        self.assertEqual(len(freqs), 6)
        shortfall = get_linear_mode_count_mismatch(species=ARCSpecies(label='HCCH', smiles='C#C', xyz=xyz),
                                                   xyz=xyz, vibfreqs=freqs)
        self.assertEqual((shortfall.expected, shortfall.found), (7, 6))
        self.assertFalse(shortfall.graph_only)
        self.assertGreater(shortfall.max_distance, 1e-5)
        self.assertLess(shortfall.max_distance, 1e-4)
        self.assertEqual(shortfall.linear_xyz['symbols'], xyz['symbols'])
        self.assertLess(project_onto_best_fit_line(shortfall.linear_xyz['coords'])[1], 1e-12)

    def test_linear_species_with_all_modes(self):
        """Test that the Q-Chem CO2 freq log with 3N-5 modes passes, and is short without one of them"""
        xyz = parse_geometry(self.co2_path)
        freqs = parse_frequencies(self.co2_path)
        self.assertEqual(len(freqs), 4)
        spc = ARCSpecies(label='CO2', smiles='O=C=O', xyz=xyz)
        self.assertIsNone(get_linear_mode_count_mismatch(species=spc, xyz=xyz, vibfreqs=freqs))
        shortfall = get_linear_mode_count_mismatch(species=spc, xyz=xyz, vibfreqs=freqs[1:])
        self.assertEqual((shortfall.expected, shortfall.found), (4, 3))

    def test_a_surplus_is_not_a_shortfall(self):
        """Test that more frequencies than 3N-5 never flag a linear geometry"""
        xyz = parse_geometry(self.hcch_path)
        spc = ARCSpecies(label='HCCH', smiles='C#C', xyz=xyz)
        self.assertIsNone(get_linear_mode_count_mismatch(species=spc, xyz=xyz, vibfreqs=list(range(100, 900, 100))))
        oh = ARCSpecies(label='OH', smiles='[OH]')
        self.assertIsNone(get_linear_mode_count_mismatch(species=oh, xyz=oh.get_xyz(), vibfreqs=[3770.61, 100.0]))

    def test_non_linear_species(self):
        """Test that a non-linear species with or without all its 3N-6 modes is not flagged"""
        xyz = parse_geometry(self.c2h6_path)
        freqs = parse_frequencies(self.c2h6_path)
        spc = ARCSpecies(label='C2H6', smiles='CC', xyz=xyz)
        self.assertIsNone(get_linear_mode_count_mismatch(species=spc, xyz=xyz, vibfreqs=freqs))
        self.assertIsNone(get_linear_mode_count_mismatch(species=spc, xyz=xyz, vibfreqs=freqs[1:]))

    def test_a_linear_geometry_is_flagged_whatever_the_graph(self):
        """Test that a geometry within the linear tolerance is linear even if the graph is not, or is missing"""
        xyz = parse_geometry(self.hcch_path)
        freqs = parse_frequencies(self.hcch_path)
        non_linear_graph = ARCSpecies(label='C2H4', smiles='C=C')
        self.assertFalse(is_graph_linear(non_linear_graph))
        shortfall = get_linear_mode_count_mismatch(species=non_linear_graph, xyz=xyz, vibfreqs=freqs)
        self.assertEqual((shortfall.expected, shortfall.found, shortfall.graph_only), (7, 6, False))
        no_graph = ARCSpecies(label='HCCH', smiles='C#C')
        no_graph.mol = None
        self.assertIsNotNone(get_linear_mode_count_mismatch(species=no_graph, xyz=xyz, vibfreqs=freqs))

    def test_the_band_between_linear_and_bent(self):
        """Test that only a linear graph with 3N-6 frequencies is flagged between the linear and the bent cut"""
        spc = ARCSpecies(label='CO2', smiles='O=C=O')
        in_band = bent_co2(0.06)
        max_distance = project_onto_best_fit_line(in_band['coords'])[1]
        self.assertGreater(max_distance, LINEAR_GEOMETRY_TOLERANCE)
        self.assertLess(max_distance, BENT_GEOMETRY_THRESHOLD)
        shortfall = get_linear_mode_count_mismatch(species=spc, xyz=in_band, vibfreqs=self.co2_freqs[1:])
        self.assertEqual((shortfall.expected, shortfall.found, shortfall.graph_only), (4, 3, True))
        self.assertIsNone(get_linear_mode_count_mismatch(species=spc, xyz=in_band, vibfreqs=self.co2_freqs[2:]))
        no_graph = ARCSpecies(label='CO2', smiles='O=C=O')
        no_graph.mol = None
        self.assertIsNone(get_linear_mode_count_mismatch(species=no_graph, xyz=in_band, vibfreqs=self.co2_freqs[1:]))

        within = bent_co2(0.01)
        self.assertLessEqual(project_onto_best_fit_line(within['coords'])[1], LINEAR_GEOMETRY_TOLERANCE)
        self.assertFalse(get_linear_mode_count_mismatch(species=no_graph, xyz=within,
                                                        vibfreqs=self.co2_freqs[1:]).graph_only)

        beyond = bent_co2(0.4)
        self.assertGreater(project_onto_best_fit_line(beyond['coords'])[1], BENT_GEOMETRY_THRESHOLD)
        self.assertIsNone(get_linear_mode_count_mismatch(species=spc, xyz=beyond, vibfreqs=self.co2_freqs[1:]))

    def test_bent_so2_is_not_flagged(self):
        """Test that SO2, whose graph O=S=O is linear, is not flagged at its bent geometry"""
        self.assertGreater(project_onto_best_fit_line(self.so2_xyz['coords'])[1], BENT_GEOMETRY_THRESHOLD)
        spc = ARCSpecies(label='SO2', smiles='O=S=O', xyz=self.so2_xyz)
        self.assertIsNone(get_linear_mode_count_mismatch(species=spc, xyz=self.so2_xyz,
                                                         vibfreqs=[518.0, 1151.0, 1362.0]))

    def test_species_that_are_not_checked(self):
        """Test that a TS, a missing geometry, missing frequencies and a single atom are not checked"""
        xyz = parse_geometry(self.hcch_path)
        freqs = parse_frequencies(self.hcch_path)
        ts = ARCSpecies(label='TS', is_ts=True, xyz=xyz)
        self.assertIsNone(get_linear_mode_count_mismatch(species=ts, xyz=xyz, vibfreqs=freqs))
        spc = ARCSpecies(label='HCCH', smiles='C#C', xyz=xyz)
        self.assertIsNone(get_linear_mode_count_mismatch(species=spc, xyz=None, vibfreqs=freqs))
        self.assertIsNone(get_linear_mode_count_mismatch(species=spc, xyz=xyz, vibfreqs=None))
        h = ARCSpecies(label='H', smiles='[H]')
        self.assertIsNone(get_linear_mode_count_mismatch(species=h, xyz=h.get_xyz(), vibfreqs=[]))
        oh = ARCSpecies(label='OH', smiles='[OH]')
        self.assertIsNone(get_linear_mode_count_mismatch(species=oh, xyz=oh.get_xyz(), vibfreqs=[3770.61]))
        shortfall = get_linear_mode_count_mismatch(species=oh, xyz=oh.get_xyz(), vibfreqs=[])
        self.assertEqual((shortfall.expected, shortfall.found, shortfall.max_distance), (1, 0, 0.0))

    def test_is_same_linear_geometry(self):
        """Test comparing two geometries by their interatomic distances"""
        co2 = bent_co2(0.0)
        self.assertTrue(is_same_linear_geometry(co2, co2))
        shifted = xyz_from_data(coords=[[1.0, 2.0, 3.0], [1.0, 2.0, 4.16], [1.0, 2.0, 1.84]], symbols=['C', 'O', 'O'])
        self.assertTrue(is_same_linear_geometry(co2, shifted))
        stretched = xyz_from_data(coords=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.16 + 2 * SAME_LINEAR_GEOMETRY_TOLERANCE],
                                          [0.0, 0.0, -1.16]], symbols=['C', 'O', 'O'])
        self.assertFalse(is_same_linear_geometry(co2, stretched))
        ocs = xyz_from_data(coords=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.16], [0.0, 0.0, -1.16]], symbols=['C', 'O', 'S'])
        self.assertFalse(is_same_linear_geometry(co2, ocs))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
