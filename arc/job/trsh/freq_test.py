#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.trsh.freq module
"""

import numpy as np
import os
import unittest

import arc.job.trsh as trsh
from arc.common import ARC_TESTING_PATH
from arc.parser.parser import parse_geometry, parse_normal_mode_displacement


class TestTrsh(unittest.TestCase):
    """
    Contains unit tests for the arc.job.trsh.freq module
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None

    def test_trsh_negative_freq(self):
        """Test troubleshooting a negative frequency"""
        gaussian_neg_freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'Gaussian_neg_freq.out')
        current_neg_freqs_trshed, conformers, output_errors, output_warnings = \
            trsh.trsh_negative_freq(label='2-methoxy_n-methylaniline', log_file=gaussian_neg_freq_path)
        expected_current_neg_freqs_trshed = [-18.07]
        self.assertEqual(current_neg_freqs_trshed, expected_current_neg_freqs_trshed)

        xyz = parse_geometry(log_file_path=gaussian_neg_freq_path)
        freqs, modes = parse_normal_mode_displacement(log_file_path=gaussian_neg_freq_path)
        largest_neg_freq_idx = min(range(len(freqs)), key=lambda i: freqs[i])
        self.assertAlmostEqual(float(freqs[largest_neg_freq_idx]), -18.0696, places=4)
        coords = np.array(xyz['coords'], np.float64)
        mode = np.array(modes[largest_neg_freq_idx], np.float64)

        self.assertEqual(len(conformers), 2)
        steps = list()
        for conformer in conformers:
            self.assertEqual(conformer['symbols'], xyz['symbols'])
            self.assertEqual(conformer['isotopes'], xyz['isotopes'])
            steps.append(np.array(conformer['coords'], np.float64) - coords)
        np.testing.assert_allclose(steps[0], 0.25 * mode, atol=1e-10)
        np.testing.assert_allclose(steps[1], -0.25 * mode, atol=1e-10)

        self.assertEqual(output_errors, list())
        self.assertEqual(output_warnings, list())

    def test_trsh_negative_freq_orca(self):
        """Test troubleshooting a negative frequency using Orca normal-mode displacements."""
        log_file = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
        current_neg_freqs_trshed, conformers, output_errors, output_warnings = \
            trsh.trsh_negative_freq(label='orca_ts', log_file=log_file)

        self.assertEqual(current_neg_freqs_trshed, [-1271.62])
        self.assertEqual(len(conformers), 2)
        xyz = parse_geometry(log_file_path=log_file)
        freqs, modes = parse_normal_mode_displacement(log_file_path=log_file)
        mode_index = int(np.argmin(freqs))
        coords = np.array(xyz['coords'], np.float64)
        mode = np.array(modes[mode_index], np.float64)
        np.testing.assert_allclose(np.array(conformers[0]['coords']) - coords, 0.25 * mode, atol=1e-10)
        np.testing.assert_allclose(np.array(conformers[1]['coords']) - coords, -0.25 * mode, atol=1e-10)
        self.assertEqual(output_errors, list())
        self.assertEqual(output_warnings, list())

    def test_trsh_negative_freq_for_an_ess_without_normal_mode_displacements(self):
        """Test that an ESS output file reporting no normal mode displacements is reported, not indexed."""
        for file_name in ['orca6_example.out', 'CH2O_freq_molpro.out', 'CH2O_freq_terachem.dat']:
            log_file = os.path.join(ARC_TESTING_PATH, 'freq', file_name)
            self.assertEqual(parse_normal_mode_displacement(log_file_path=log_file), (None, None))
            current_neg_freqs_trshed, conformers, output_errors, output_warnings = \
                trsh.trsh_negative_freq(label='spc', log_file=log_file)
            self.assertEqual(current_neg_freqs_trshed, list())
            self.assertEqual(conformers, list())
            self.assertEqual(output_errors, list())
            self.assertEqual(output_warnings, list())

    def test_trsh_negative_freq_for_a_qchem_species_with_two_negative_frequencies(self):
        """Test that the normal modes of a Q-Chem output perturb the geometry along its largest negative frequency"""
        log_file = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'QChem_freq', 'output.out')
        current_neg_freqs_trshed, conformers, output_errors, output_warnings = \
            trsh.trsh_negative_freq(label='R1', log_file=log_file)
        self.assertEqual(current_neg_freqs_trshed, [-130.72])
        self.assertEqual(len(conformers), 2)
        self.assertEqual(len(conformers[0]['symbols']), 20)
        self.assertEqual(output_errors, list())
        self.assertEqual(output_warnings, list())


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
