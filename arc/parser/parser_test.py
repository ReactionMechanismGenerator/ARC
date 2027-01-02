#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the parser functions
"""

import math
import numpy as np
import os
import re
import shutil
import tempfile
import time
import unittest
import unittest.mock

import arc.parser.parser as parser
from ase.data import atomic_masses, atomic_numbers

from arc.common import ARC_TESTING_PATH, almost_equal_coords, get_element_mass, read_yaml_file, save_yaml_file
from arc.constants import E_h_kJmol
from arc.parser.adapters.gaussian import GaussianParser, parse_ic_info, parse_ic_values
from arc.parser.adapters.molpro import MolproParser
from arc.parser.adapters.qchem import QChemParser, read_last_opt_step
from arc.parser.adapters.orca import OrcaParser, SPIN_SYMMETRY_BREAKING_S_SQUARED
from arc.job.trsh.scan import scan_quality_check
from arc.parser.factory import ess_factory
from arc.species import ARCSpecies
from arc.species.species import determine_rotor_symmetry
from arc.species.converter import str_to_xyz, xyz_to_str
from arc.species.vectors import calculate_dihedral_angle, calculate_distance
from arc.testing.qchem_outputs import (QCHEM_CHAIN_SCAN, qchem_chain_failures, qchem_irc_truncations,
                                       qchem_scan_as_chain)


def read_molpro_sp_fixture(file_name: str) -> str:
    """
    Read a Molpro output file from the sp fixtures.

    Args:
        file_name (str): The fixture file name under ``ARC_TESTING_PATH/sp``.

    Returns: str
        The file content.
    """
    with open(os.path.join(ARC_TESTING_PATH, 'sp', file_name), 'r') as f:
        return f.read()


def get_molpro_block(content: str, header: str) -> str:
    """
    Get the part of a Molpro output that starts at the line containing a program header.

    Args:
        content (str): The output file content.
        header (str): The program header, e.g., ``'PROGRAM * CCSD'``.

    Returns: str
        The content from the start of the first line containing ``header`` to the end.
    """
    return content[content.rindex('\n', 0, content.index(header)) + 1:]


def remove_mrci_tables(content: str) -> str:
    """
    Remove every MRCI/MULTI/HF-SCF summary table header and the value line under it.

    Args:
        content (str): The output file content.

    Returns: str
        The content without the summary tables.
    """
    lines, kept = content.splitlines(keepends=True), list()
    skip_next = False
    for line in lines:
        if skip_next:
            skip_next = False
        elif 'MRCI' in line and 'MULTI' in line and 'HF-SCF' in line:
            skip_next = True
        else:
            kept.append(line)
    return ''.join(kept)


def write_molpro_log(directory: str, file_name: str, content: str) -> str:
    """
    Write a Molpro output file.

    Args:
        directory (str): The directory to write into.
        file_name (str): The file name.
        content (str): The content to write.

    Returns: str
        The path of the written file.
    """
    path = os.path.join(directory, file_name)
    with open(path, 'w') as f:
        f.write(content)
    return path


class TestParser(unittest.TestCase):
    """
    Contains unit tests for the parser functions
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None

    def test_determine_ess(self):
        """Test the determine_ess function"""
        gaussian_path = os.path.join(ARC_TESTING_PATH, 'composite', 'SO2OO_CBS-QB3.log')
        qchem_path = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        molpro_path = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        psi4_path = os.path.join(ARC_TESTING_PATH, 'sp', 'psi4_mrcc.dat')
        terachem_path = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_terachem.dat')
        xtb_path = os.path.join(ARC_TESTING_PATH, 'freq', 'CO2_xtb.out')
        orca_path = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_example_freq.log')

        self.assertEqual(parser.determine_ess(gaussian_path), 'gaussian')
        self.assertEqual(parser.determine_ess(qchem_path), 'qchem')
        self.assertEqual(parser.determine_ess(molpro_path), 'molpro')
        self.assertEqual(parser.determine_ess(psi4_path), 'psi4')
        self.assertEqual(parser.determine_ess(terachem_path), 'terachem')
        self.assertEqual(parser.determine_ess(xtb_path), 'xtb')
        self.assertEqual(parser.determine_ess(orca_path), 'orca')

    def test_parse_frequencies(self):
        """Test frequency parsing"""
        no3_path = os.path.join(ARC_TESTING_PATH, 'freq', 'NO3_freq_QChem_fails_on_cclib.out')
        c2h6_path = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        so2oo_path = os.path.join(ARC_TESTING_PATH, 'composite', 'SO2OO_CBS-QB3.log')
        ch2o_path_molpro = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        ch2o_path_terachem = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_terachem.dat')
        ch2o_path_terachem_output = os.path.join(ARC_TESTING_PATH, 'freq', 'formaldehyde_freq_terachem_output.out')
        ncc_path_terachem_output = os.path.join(ARC_TESTING_PATH, 'freq', 'ethylamine_freq_terachem_output.out')
        orca_path = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_example_freq.log')
        orca_ts_path = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
        dual_freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'dual_freq_output.out')
        co2_xtb_freqs_path = os.path.join(ARC_TESTING_PATH, 'freq', 'CO2_xtb.out')
        ts_xtb_freqs_path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH2+N2H3_xtb.out')
        ts_0_xtb_freqs_path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'TS_0', 'output.out')
        yml_freqs_path = os.path.join(ARC_TESTING_PATH, 'freq', 'output.yml')
        vibspectrum_path = os.path.join(ARC_TESTING_PATH, 'freq', 'vibspectrum')
        mock_path = os.path.join(ARC_TESTING_PATH, 'mockter.yml')
        empty_freqs_path = os.path.join(ARC_TESTING_PATH, 'freq', 'mockter_empty_freqs.yml')
        no_freqs_path = os.path.join(ARC_TESTING_PATH, 'freq', 'yml_no_freqs.yml')

        no3_freqs = parser.parse_frequencies(log_file_path=no3_path)  # Q-Chem
        c2h6_freqs = parser.parse_frequencies(log_file_path=c2h6_path)  # Q-Chem
        so2oo_freqs = parser.parse_frequencies(log_file_path=so2oo_path)  # Gaussian
        ch2o_molpro_freqs = parser.parse_frequencies(log_file_path=ch2o_path_molpro)  # Molpro
        ch2o_terachem_freqs = parser.parse_frequencies(log_file_path=ch2o_path_terachem)  # TeraChem
        ch2o_terachem_output_freqs = parser.parse_frequencies(log_file_path=ch2o_path_terachem_output)  # TeraChem
        ncc_terachem_output_freqs = parser.parse_frequencies(log_file_path=ncc_path_terachem_output)  # TeraChem
        orca_freqs = parser.parse_frequencies(log_file_path=orca_path)  # Orca
        orca_ts_freqs = parser.parse_frequencies(log_file_path=orca_ts_path)  # Orca TS (imaginary mode)
        dual_freqs = parser.parse_frequencies(log_file_path=dual_freq_path)  # Gaussian
        co2_xtb_freqs = parser.parse_frequencies(log_file_path=co2_xtb_freqs_path)
        ts_xtb_freqs = parser.parse_frequencies(log_file_path=ts_xtb_freqs_path)
        ts_0_xtb_freqs = parser.parse_frequencies(log_file_path=ts_0_xtb_freqs_path)
        yml_freqs = parser.parse_frequencies(log_file_path=yml_freqs_path)
        vibspectrum_freqs = parser.parse_frequencies(log_file_path=vibspectrum_path)  # xTB
        mock_freqs = parser.parse_frequencies(log_file_path=mock_path)  # Mockter
        empty_freqs = parser.parse_frequencies(log_file_path=empty_freqs_path)  # YAML with an empty freqs list
        no_freqs = parser.parse_frequencies(log_file_path=no_freqs_path)  # YAML with no freqs key

        np.testing.assert_almost_equal(no3_freqs,
                                       np.array([-390.08, -389.96, 822.75, 1113.23, 1115.24, 1195.35], np.float64))
        np.testing.assert_almost_equal(c2h6_freqs,
                                       np.array([352.37, 847.01, 861.68, 1023.23, 1232.66, 1235.04, 1425.48, 1455.31,
                                                 1513.67, 1518.02, 1526.18, 1526.56, 3049.78, 3053.32, 3111.61, 3114.2,
                                                 3134.14, 3136.8], np.float64))
        np.testing.assert_almost_equal(so2oo_freqs,
                                       np.array([302.51, 468.1488, 469.024, 484.198, 641.0067, 658.6316,
                                                 902.2888, 1236.9268, 1419.0826], np.float64))
        np.testing.assert_almost_equal(ch2o_molpro_freqs,
                                       np.array([1181.01, 1261.34, 1529.25, 1764.47, 2932.15, 3000.10], np.float64))
        np.testing.assert_almost_equal(ch2o_terachem_freqs,
                                       np.array([1198.228, 1271.913, 1562.435, 1900.334, 2918.771, 2966.569],
                                                np.float64))
        np.testing.assert_almost_equal(ch2o_terachem_output_freqs,
                                       np.array([1198.63520807, 1276.19910582, 1563.62759321, 1893.24407646,
                                                 2916.39175334, 2965.86839559], np.float64))
        np.testing.assert_almost_equal(ncc_terachem_output_freqs,
                                       np.array([170.56668709, 278.52007409, 406.49102131, 765.91960508, 861.6118189,
                                                 910.16404036, 1010.63529045, 1052.86795614, 1160.15911873,
                                                 1275.00946008, 1386.75755192, 1406.08828477, 1425.90872097,
                                                 1506.47789418, 1522.65901736, 1527.41841768, 1710.89393731,
                                                 3020.79869151, 3035.66348773, 3061.21808688, 3085.3062489,
                                                 3087.60678739, 3447.41720077, 3529.23879182], np.float64))
        np.testing.assert_almost_equal(orca_freqs,
                                       np.array([1151.03, 1250.19, 1526.12, 1846.4, 3010.49, 3070.82], np.float64))
        np.testing.assert_almost_equal(orca_ts_freqs,
                                       np.array([-1271.62, 9.95, 340.56, 351.84, 723.13, 895.07, 1159.62, 1269.11,
                                                 1377.92, 1448.9, 1461.05, 3090.01, 3217.06, 3220.87, 3812.33],
                                                np.float64))
        np.testing.assert_almost_equal(dual_freqs,
                                       np.array([-1617.8276, 56.9527, 76.681, 121.4038, 182.1572, 194.9796,
                                                 202.4056, 209.9621, 273.506, 342.468, 431.985, 464.0768,
                                                 577.758, 594.4119, 615.5216, 764.1286, 962.2969, 968.0013,
                                                 1004.7852, 1098.0136, 1129.3888, 1137.0454, 1150.7824, 1185.4531,
                                                 1249.0746, 1387.4803, 1401.5073, 1413.8079, 1420.6471, 1453.6296,
                                                 1481.9425, 1487.0125, 1496.0713, 1498.382, 1507.7379, 2280.9881,
                                                 3015.0638, 3018.8871, 3030.1281, 3074.8208, 3079.5256, 3103.8434,
                                                 3109.1728, 3156.4352, 3783.7315], np.float64))
        np.testing.assert_almost_equal(co2_xtb_freqs,
                                       np.array([600.7, 600.7, 1424.29, 2592.18], np.float64))
        np.testing.assert_almost_equal(ts_xtb_freqs,
                                       np.array([-781.89, 139.33, 236.79, 327.73, 471.51, 690.72, 827.09, 915.23,
                                                 1056.62, 1185.04, 1315.85, 1347.33, 1424.36, 1497.04, 3181.14,
                                                 3367.54, 3433.32, 3467.59], np.float64))
        np.testing.assert_almost_equal(ts_0_xtb_freqs,
                                       np.array([-1826.09, 142.8, 337.75, 364.51, 678.85, 704.72, 901.96, 952.3,
                                                 1028.93, 1140.18, 1169.54, 1198.95, 1321.18, 1387.65, 1411.73, 1487.66,
                                                 1498.66, 1966.2, 2911.71, 2997.47, 3022.63, 3079.08, 3116.33, 3159.6 ], np.float64))
        np.testing.assert_almost_equal(yml_freqs,
                                       np.array([2.4532480913713e-05, 204.48157765807244, 410.8720268963782,
                                                 811.6875778091901, 930.1054760588398, 1063.4363767201394,
                                                 1125.4142473593588, 1205.9470708729282, 1275.6731702161098,
                                                 1300.2253451543897, 1422.443746117271, 1472.318099536584,
                                                 1515.083361599387, 1528.8135856445965, 1553.9744435034322,
                                                 3085.8337759988153, 3128.1504569691283, 3135.666024988286,
                                                 3230.936983192379, 3235.2332367908975, 3922.9230982968807],
                                                np.float64))
        np.testing.assert_almost_equal(vibspectrum_freqs, np.array([4225.72], np.float64))

        np.testing.assert_almost_equal(mock_freqs, np.array([-500., 520., 540.], np.float64))
        # An empty freqs list must parse to an empty array (not None), so a diatomic/linear species
        # is not silently dropped and does not crash the scheduler's negative-frequency check.
        self.assertIsNotNone(empty_freqs)
        self.assertEqual(len(empty_freqs), 0)
        # A genuinely missing freqs key must still parse to None (a real parse failure).
        self.assertIsNone(no_freqs)

    def test_parse_normal_mode_displacement(self):
        """Test parsing frequencies and normal mode displacements"""
        freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'Gaussian_neg_freq.out')
        freqs, normal_modes_disp = parser.parse_normal_mode_displacement(log_file_path=freq_path)
        expected_freqs = np.array([-18.0696, 127.6948, 174.9499, 207.585, 228.8421, 281.2939, 292.4101,
                                   308.0345, 375.4493, 486.8396, 498.6986, 537.6196, 564.0223, 615.3762,
                                   741.8843, 749.3428, 777.1524, 855.3031, 871.055, 962.7075, 977.6181,
                                   1050.3147, 1051.8134, 1071.7234, 1082.0731, 1146.8729, 1170.0212, 1179.6722,
                                   1189.1581, 1206.0905, 1269.8371, 1313.4043, 1355.1081, 1380.155, 1429.7095,
                                   1464.5357, 1475.5996, 1493.6501, 1494.3533, 1500.9964, 1507.5851, 1532.7927,
                                   1587.7095, 1643.0702, 2992.7203, 3045.3662, 3068.6577, 3123.9646, 3158.2579,
                                   3159.3532, 3199.1684, 3211.4927, 3223.942, 3233.9201], np.float64)
        np.testing.assert_almost_equal(freqs, expected_freqs)
        expected_normal_modes_disp_0 = np.array(
            [[-0.0, 0.0, -0.09], [-0.0, 0.0, -0.1], [0.0, 0.0, -0.01], [0.0, 0.0, -0.07], [0.0, 0.0, -0.2],
             [-0.0, -0.0, 0.28], [0.0, -0.0, -0.08], [0.0, -0.0, 0.01], [0.0, -0.0, 0.12], [0.0, -0.0, 0.12],
             [0.08, -0.02, -0.04], [-0.08, 0.02, -0.04], [-0.0, 0.0, -0.18], [-0.3, -0.03, 0.41], [-0.0, -0.0, 0.4],
             [0.3, 0.03, 0.41], [0.0, 0.0, -0.15], [0.0, -0.0, 0.01], [0.0, -0.0, 0.21], [0.0, -0.0, 0.19]], np.float64)
        np.testing.assert_almost_equal(normal_modes_disp[0], expected_normal_modes_disp_0)

        freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'CHO_neg_freq.out')
        freqs, normal_modes_disp = parser.parse_normal_mode_displacement(log_file_path=freq_path)
        expected_freqs = np.array([-1612.8294, 840.8655, 1883.4822, 3498.091], np.float64)
        np.testing.assert_almost_equal(freqs, expected_freqs)
        expected_normal_modes_disp_1 = np.array(
            [[[0.05, 0.03, -0.0], [-0.13, -0.09, 0.0], [0.8, 0.57, -0.0]],
             [[-0.03, 0.05, -0.0], [0.09, -0.13, 0.0], [-0.57, 0.8, 0.0]],
             [[0.0, -0.0, -0.41], [-0.0, 0.0, 0.49], [0.0, -0.0, 0.77]],
             [[0.0, -0.0, 0.02], [-0.0, 0.0, -0.11], [0.0, -0.0, 0.99]]], np.float64)
        np.testing.assert_almost_equal(normal_modes_disp, expected_normal_modes_disp_1)

        freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'CH3OO_freq_gaussian.out')
        freqs, normal_modes_disp = parser.parse_normal_mode_displacement(log_file_path=freq_path)
        expected_freqs = np.array([136.4446, 494.1267, 915.7812, 1131.4603, 1159.9315, 1225.148, 1446.5652,
                                   1474.8065, 1485.6423, 3046.2186, 3134.8026, 3147.5619], np.float64)
        np.testing.assert_almost_equal(freqs, expected_freqs)
        expected_normal_modes_disp_2 = np.array(
            [[[-0.0, -0.0, 0.02], [0.0, 0.0, -0.11], [0.0, -0.0, 0.09],
              [0.32, 0.39, -0.23], [0.0, 0.0, 0.61], [-0.32, -0.39, -0.23]],
             [[-0.24, -0.06, -0.0], [-0.02, 0.22, 0.0], [0.26, -0.13, -0.0],
              [-0.54, -0.11, 0.01], [0.12, -0.43, -0.0], [-0.54, -0.11, -0.01]],
             [[0.41, -0.16, -0.0], [-0.25, 0.25, 0.0], [-0.1, -0.09, 0.0],
              [-0.03, -0.16, -0.0], [0.66, -0.42, -0.0], [-0.03, -0.16, 0.0]],
             [[0.0, 0.0, 0.13], [0.0, 0.0, -0.06], [-0.0, -0.0, -0.0],
              [-0.52, 0.38, -0.16], [-0.0, 0.0, -0.29], [0.52, -0.38, -0.16]],
             [[-0.01, 0.17, -0.0], [0.21, 0.02, 0.0], [-0.2, -0.12, 0.0],
              [-0.35, -0.01, 0.1], [0.62, -0.46, 0.0], [-0.35, -0.01, -0.1]],
             [[-0.07, -0.14, -0.0], [0.13, 0.2, 0.0], [-0.11, -0.12, -0.0],
              [0.52, 0.06, -0.1], [-0.48, 0.3, 0.0], [0.52, 0.06, 0.1]],
             [[-0.09, 0.05, 0.0], [-0.04, -0.0, 0.0], [0.02, 0.02, -0.0],
              [0.52, -0.16, 0.17], [0.39, -0.44, -0.0], [0.52, -0.16, -0.17]],
             [[-0.0, 0.0, -0.06], [-0.0, 0.0, -0.01], [0.0, -0.0, 0.0],
              [-0.44, -0.19, 0.07], [0.0, 0.0, 0.73], [0.44, 0.19, 0.07]],
             [[-0.03, -0.05, -0.0], [-0.01, -0.02, -0.0], [0.0, 0.01, 0.0],
              [0.06, 0.53, -0.37], [0.24, -0.29, 0.0], [0.06, 0.53, 0.37]],
             [[-0.03, 0.02, -0.0], [-0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
              [0.02, -0.33, -0.5], [0.37, 0.37, -0.0], [0.02, -0.33, 0.5]],
             [[0.0, 0.0, -0.1], [0.0, 0.0, 0.0], [-0.0, -0.0, 0.0],
              [-0.02, 0.4, 0.58], [-0.0, -0.0, -0.02], [0.02, -0.4, 0.58]],
             [[-0.05, -0.08, -0.0], [-0.0, -0.0, -0.0], [0.0, 0.0, 0.0],
              [-0.02, 0.19, 0.31], [0.61, 0.6, -0.0], [-0.02, 0.19, -0.31]]], np.float64)
        np.testing.assert_almost_equal(normal_modes_disp, expected_normal_modes_disp_2)

        freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH2+N2H3.out')
        freqs, normal_modes_disp = parser.parse_normal_mode_displacement(log_file_path=freq_path)
        expected_freqs = np.array([-1745.4843, 64.9973, 168.1583, 234.1226, 453.2505, 657.1672, 737.7965, 844.5179,
                                   1156.12, 1177.1321, 1390.4004, 1454.281, 1565.3214, 1680.0987, 3367.2838, 3512.739,
                                   3550.219, 3652.1575], np.float64)
        np.testing.assert_almost_equal(freqs, expected_freqs)
        expected_normal_modes_disp_2 = np.array(
            [[[-0.03, -0.02, -0.0], [0.04, -0.08, 0.05], [0.92, -0.34, 0.08], [0.0, 0.04, 0.0],
              [0.0, -0.05, 0.01], [0.09, -0.09, -0.04], [-0.05, 0.02, -0.01], [0.0, 0.03, -0.01]],
             [[0.0, -0.01, -0.05], [0.01, 0.05, -0.08], [0.02, 0.0, 0.03], [-0.01, 0.0, 0.03],
              [0.03, 0.04, 0.07], [-0.06, -0.02, 0.07], [0.03, 0.05, 0.06], [-0.28, -0.65, -0.68]],
             [[-0.05, 0.18, -0.0], [-0.15, 0.14, 0.02], [-0.0, 0.32, 0.01], [0.29, -0.07, 0.02],
              [0.19, -0.14, -0.06], [0.4, -0.29, -0.03], [-0.23, -0.1, -0.01], [-0.59, -0.07, -0.06]],
             [[-0.01, 0.01, 0.03], [-0.06, -0.02, 0.04], [-0.03, 0.01, 0.07], [-0.02, -0.01, 0.04],
              [-0.55, 0.43, -0.33], [0.46, -0.3, -0.24], [0.03, -0.0, -0.03], [0.09, -0.07, -0.09]],
             [[0.09, -0.04, -0.01], [0.55, -0.39, 0.18], [-0.04, -0.05, -0.42], [-0.0, -0.03, 0.01],
              [-0.14, 0.29, -0.07], [-0.04, 0.15, 0.01], [-0.08, 0.06, 0.02], [-0.4, 0.15, 0.03]],
             [[0.19, -0.12, 0.04], [-0.33, 0.48, -0.28], [-0.04, -0.03, 0.3], [0.03, -0.01, -0.01],
              [-0.08, 0.22, -0.07], [-0.04, 0.28, -0.01], [-0.22, 0.07, -0.01], [0.47, -0.14, -0.06]],
             [[-0.06, 0.1, -0.06], [0.29, -0.31, 0.17], [-0.06, -0.16, -0.0], [0.04, -0.06, 0.0],
              [0.01, 0.16, 0.0], [-0.14, 0.12, 0.09], [-0.05, -0.01, 0.04], [0.77, -0.28, -0.04]],
             [[0.03, -0.05, 0.0], [0.26, -0.09, 0.02], [-0.29, -0.08, -0.2], [-0.02, 0.13, 0.0],
              [0.17, -0.45, 0.08], [0.36, -0.56, -0.14], [-0.06, 0.02, 0.02], [0.25, -0.11, -0.03]],
             [[0.26, 0.24, -0.05], [-0.09, -0.12, 0.16], [0.2, 0.09, 0.36], [-0.23, -0.18, 0.01],
              [0.01, -0.42, 0.16], [-0.07, -0.59, -0.02], [-0.02, 0.01, -0.02], [-0.08, 0.06, 0.01]],
             [[-0.01, 0.04, 0.01], [0.33, 0.45, -0.2], [0.02, -0.2, -0.23], [-0.02, -0.05, 0.04],
              [-0.26, -0.47, -0.14], [0.21, 0.4, -0.16], [0.01, -0.0, 0.01], [0.02, -0.02, -0.01]],
             [[-0.01, 0.02, 0.08], [0.02, 0.38, -0.11], [0.24, 0.23, -0.68], [-0.03, -0.04, -0.06],
              [0.12, 0.27, 0.06], [-0.17, -0.32, 0.06], [0.01, -0.02, 0.02], [0.18, -0.08, -0.02]],
             [[0.01, -0.03, -0.05], [-0.19, -0.27, 0.06], [0.25, 0.76, -0.21], [-0.02, 0.02, 0.05],
              [-0.11, -0.22, -0.02], [0.16, 0.27, -0.08], [-0.01, -0.02, 0.01], [0.18, -0.06, -0.0]],
             [[-0.04, -0.03, 0.01], [0.66, 0.21, -0.1], [0.09, 0.45, 0.5], [-0.02, -0.01, -0.03],
              [0.1, 0.12, 0.06], [0.01, -0.09, -0.04], [-0.0, -0.0, -0.01], [0.01, 0.02, 0.02]],
             [[-0.01, 0.01, 0.0], [-0.08, -0.02, 0.01], [-0.04, -0.11, -0.05], [-0.05, -0.04, 0.0],
              [0.51, 0.3, 0.38], [0.51, 0.27, -0.38], [0.0, 0.0, 0.0], [-0.01, -0.0, -0.0]],
             [[-0.0, 0.0, 0.0], [-0.0, -0.0, -0.01], [0.02, 0.01, -0.01], [-0.0, -0.0, -0.0],
              [-0.0, -0.0, 0.0], [0.0, -0.0, 0.0], [0.01, 0.05, -0.05], [-0.16, -0.68, 0.71]],
             [[0.0, -0.03, -0.06], [-0.02, 0.45, 0.88], [-0.02, 0.01, -0.02], [-0.01, 0.0, 0.01],
              [0.08, 0.01, -0.12], [0.0, 0.0, 0.01], [0.0, 0.0, -0.0], [-0.0, -0.0, 0.01]],
             [[0.0, -0.0, -0.01], [-0.0, 0.04, 0.09], [-0.02, 0.01, -0.0], [0.05, 0.01, 0.01],
              [-0.35, -0.03, 0.54], [-0.39, -0.08, -0.65], [0.0, -0.0, 0.0], [0.0, -0.0, 0.0]],
             [[0.0, 0.0, 0.01], [0.0, -0.05, -0.09], [0.01, -0.0, 0.0], [-0.01, 0.0, 0.08],
              [0.43, 0.01, -0.61], [-0.36, -0.06, -0.54], [-0.0, 0.0, -0.0], [-0.0, -0.0, 0.0]]], np.float64)
        np.testing.assert_almost_equal(normal_modes_disp, expected_normal_modes_disp_2)

        path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'HO2', 'output.out')
        freqs, normal_modes_disp = parser.parse_normal_mode_displacement(log_file_path=path)
        expected_freqs = np.array([1224.9751, 1355.2709, 3158.763], np.float64)
        np.testing.assert_almost_equal(freqs, expected_freqs)
        expected_normal_modes_disp_3 = np.array(
            [[[0.350618, -0.252199, -0.], [-0.313711, 0.221443, 0.], [-0.612654, 0.539135, 0.]],
             [[-0.06171, -0.030855, 0.], [0.109396, -0.008415, -0.], [-0.759906, 0.63698, 0.]],
             [[0.038763, 0.0491, -0.], [0.005168, -0.002584, -0.], [-0.679502, -0.730979, 0.]]], np.float64)
        np.testing.assert_allclose(normal_modes_disp, expected_normal_modes_disp_3, atol=1e-6)

        path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'TS_0', 'output.out')
        freqs, normal_modes_disp = parser.parse_normal_mode_displacement(log_file_path=path)
        expected_freqs = np.array([-1826.092, 142.8037, 337.7482, 364.5099, 678.8473, 704.7199,
                                   901.9601, 952.2983, 1028.9283, 1140.1775, 1169.5438, 1198.9519,
                                   1321.179, 1387.6548, 1411.7322, 1487.6621, 1498.6573, 1966.2006,
                                   2911.7142, 2997.4744, 3022.6253, 3079.0819, 3116.3252, 3159.603], np.float64)
        np.testing.assert_almost_equal(freqs, expected_freqs)
        self.assertEqual(normal_modes_disp.shape, (24, 10, 3))
        expected_imaginary_mode = np.array(
            [[0.024452, -0.039734, -0.05196], [0.042791, 0.009169, 0.055017], [0., -0.003056, 0.],
             [-0.886261, 0.443131, -0.063304], [0.031652, 0., 0.010551], [0.021101, -0.010551, 0.021101],
             [0.010551, -0.031652, -0.010551], [0.021101, 0.021101, -0.], [0., 0., 0.],
             [-0.010551, -0., -0.]], np.float64)
        np.testing.assert_allclose(normal_modes_disp[0], expected_imaginary_mode, atol=1e-6)

        path = os.path.join(ARC_TESTING_PATH, 'freq', 'output.yml')
        freqs, normal_modes_disp = parser.parse_normal_mode_displacement(log_file_path=path)
        self.assertEqual(freqs[-1], 3922.9230982968807)
        stored_normal_mode_0 = np.array(
            [[0.008599578508578239, 0.01787645439208711, -0.04175706756233052],
             [-0.008909310426849138, -0.018556163013860285, 0.04330724268285693],
             [0.011241853539959802, 0.023478488708442366, -0.054747714680216726],
             [-0.05238385033814685, -0.019847498073382798, -0.15577070366458387],
             [-0.009756669586238532, -0.020314852256014822, 0.04741197775795493],
             [0.09823056279991693, 0.11520121377966115, -0.06694055318283264],
             [-0.1273765184024777, -0.09250300723936498, 0.07996788342871741],
             [0.07839541036186716, -0.009452306143447562, 0.15793005333991175],
             [-0.16184923713199378, -0.3376354950974596, 0.787886990928027]], np.float64)
        stored_norm = np.linalg.norm(stored_normal_mode_0)
        np.testing.assert_allclose(normal_modes_disp[0], stored_normal_mode_0 / stored_norm, atol=1e-10)

    def test_parse_qchem_normal_mode_displacement(self):
        """Test parsing the frequencies and the normal mode displacements of a Q-Chem 6.1 freq job (20 atoms)"""
        path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'QChem_freq', 'output.out')
        freqs, normal_modes_disp = parser.parse_normal_mode_displacement(log_file_path=path)
        self.assertEqual(freqs.shape, (54,))
        self.assertEqual(normal_modes_disp.shape, (54, 20, 3))
        np.testing.assert_allclose(freqs[:6], [-130.72, -98.07, 61.57, 99.45, 150.74, 170.44], atol=1e-6)
        np.testing.assert_allclose(freqs[-3:], [3025.67, 3027.44, 3742.15], atol=1e-6)
        self.assertEqual(int(np.sum(freqs < 0)), 2)
        np.testing.assert_allclose(parser.parse_frequencies(log_file_path=path), freqs, atol=1e-6)
        np.testing.assert_allclose(normal_modes_disp[0][4], [0.114, -0.526, -0.138], atol=1e-6)
        np.testing.assert_allclose(normal_modes_disp[1][7], [-0.327, -0.121, -0.039], atol=1e-6)
        np.testing.assert_allclose(normal_modes_disp[2][19], [0.350, 0.010, -0.495], atol=1e-6)
        np.testing.assert_allclose(normal_modes_disp[3][0], [-0.064, 0.237, 0.177], atol=1e-6)
        np.testing.assert_allclose(np.sum(normal_modes_disp ** 2, axis=(1, 2)), np.ones(54), atol=5e-3)

        path = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        freqs, normal_modes_disp = parser.parse_normal_mode_displacement(log_file_path=path)
        self.assertEqual(freqs.shape, (18,))
        self.assertEqual(normal_modes_disp.shape, (18, 8, 3))
        np.testing.assert_allclose(freqs[:3], [352.37, 847.01, 861.68], atol=1e-6)
        np.testing.assert_allclose(normal_modes_disp[0][2], [0.0, 0.396, 0.0], atol=1e-6)

    def test_parse_geometry_of_a_qchem_output_is_the_last_orientation(self):
        """Test that the geometry of a Q-Chem output with many orientation tables is the last one: the frequency
        job's, in the frame of its normal modes, in an output of two jobs, and the final geometry of an
        optimization"""
        path = os.path.join(ARC_TESTING_PATH, 'xyz', 'qchem_output.out')
        with open(path) as f:
            lines = f.read().splitlines()
        last = max(i for i, line in enumerate(lines) if 'Standard Nuclear Orientation' in line)
        self.assertGreater(last, next(i for i, line in enumerate(lines) if line.startswith('Running Job 2 of 2')))
        xyz = parser.parse_geometry(log_file_path=path)
        expected = [[float(value) for value in lines[i].split()[2:5]] for i in range(last + 3, last + 9)]
        np.testing.assert_allclose(xyz['coords'], expected, atol=1e-8)
        ts_path = os.path.join(ARC_TESTING_PATH, 'trsh', 'qchem', 'ts_converged.out')
        with open(ts_path) as f:
            lines = f.read().splitlines()
        last = max(i for i, line in enumerate(lines) if 'Standard Nuclear Orientation' in line)
        self.assertGreater(last, next(i for i, line in enumerate(lines) if 'TRANSITION STATE CONVERGED' in line))
        xyz = parser.parse_geometry(log_file_path=ts_path)
        np.testing.assert_allclose(xyz['coords'][0], [float(value) for value in lines[last + 3].split()[2:5]],
                                   atol=1e-8)

    def test_a_truncated_last_qchem_orientation_table_falls_back_to_the_previous_complete_one(self):
        """Test that an orientation table that is cut off before its closing dashed line is not parsed, and that the
        last complete table is, as the geometry of a Gaussian output that is cut off inside its last table is"""
        path = os.path.join(ARC_TESTING_PATH, 'N2H4_opt_QChem.out')
        with open(path) as f:
            lines = f.read().splitlines()
        tables = [i for i, line in enumerate(lines) if 'Standard Nuclear Orientation' in line]
        full = parser.parse_geometry(log_file_path=path)
        self.assertEqual(len(full['symbols']), 6)
        tmp = tempfile.mkdtemp(prefix='arc_test_qchem_geometry_')
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        previous = list()
        for cut_rows in (0, 2, 5, 6):
            truncated_path = os.path.join(tmp, f'truncated_{cut_rows}.out')
            with open(truncated_path, 'w') as f:
                f.write('\n'.join(lines[:tables[-1] + 3 + cut_rows]) + '\n')
            xyz = parser.parse_geometry(log_file_path=truncated_path)
            previous.append(xyz)
            self.assertEqual(len(xyz['symbols']), 6)
        with open(os.path.join(tmp, 'before_last.out'), 'w') as f:
            f.write('\n'.join(lines[:tables[-1]]) + '\n')
        expected = parser.parse_geometry(log_file_path=os.path.join(tmp, 'before_last.out'))
        for xyz in previous:
            self.assertEqual(xyz, expected)
        self.assertNotEqual(expected, full)

    def test_the_qchem_rpath_output_gives_the_path_that_q_chem_labels_with_the_direction_of_the_job(self):
        """Test that the trajectory of a Q-Chem reaction path job is, from the transition state outward, the path
        that the final printout labels FORWARD if the job has RPATH_DIRECTION -1 (irc_m1) and BACKWARD if it has
        RPATH_DIRECTION 1 (irc_p1), and that the geometry is its last point"""
        rpath = os.path.join(ARC_TESTING_PATH, 'irc', 'QChem_rpath')
        freq = parser.parse_geometry(log_file_path=os.path.join(ARC_TESTING_PATH, 'freq', 'QChem_hessian',
                                                                'freq_v4.out'))
        for name, n_points in (('irc_p1.out', 7), ('irc_m1.out', 12)):
            with self.subTest(name=name):
                path = os.path.join(rpath, name)
                traj = parser.parse_irc_traj(log_file_path=path)
                self.assertEqual(len(traj), n_points)
                self.assertEqual(traj[0]['symbols'], freq['symbols'])
                np.testing.assert_allclose(traj[0]['coords'], freq['coords'], atol=1e-5)
                self.assertEqual(parser.parse_geometry(log_file_path=path), traj[-1])
        forward = parser.parse_irc_traj(log_file_path=os.path.join(rpath, 'irc_m1.out'))
        backward = parser.parse_irc_traj(log_file_path=os.path.join(rpath, 'irc_p1.out'))
        self.assertGreater(calculate_distance(forward[-1], [0, 4], index=0), 1.9)
        self.assertLess(calculate_distance(forward[-1], [4, 5], index=0), 1.0)
        self.assertLess(calculate_distance(backward[-1], [0, 4], index=0), 1.2)
        self.assertGreater(calculate_distance(backward[-1], [4, 5], index=0), 1.6)

    def test_a_qchem_rpath_output_without_its_final_printout_gives_no_trajectory_and_no_geometry(self):
        """Test that a truncation of a real Q-Chem reaction path output that holds the echoed input of the rpath job
        but not both complete blocks of the final printout gives no trajectory, and raises ValueError for the
        geometry instead of returning an orientation table of the frequency job or the echoed input"""
        tmp = tempfile.mkdtemp(prefix='arc_test_qchem_rpath_')
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        truncations = qchem_irc_truncations(os.path.join(ARC_TESTING_PATH, 'irc', 'QChem_rpath', 'irc_m1.out'))
        for name in ('in the first direction', 'in the second direction', 'before the final printout',
                     'in the first block of the final printout', 'in the second block of the final printout'):
            cut = truncations[name]
            with self.subTest(name=name):
                path = os.path.join(tmp, 'output.out')
                with open(path, 'w') as f:
                    f.write(''.join(cut))
                self.assertIsNone(parser.parse_irc_traj(log_file_path=path))
                with self.assertRaisesRegex(ValueError, 'does not hold the complete final printout'):
                    parser.parse_geometry(log_file_path=path)

    def test_the_output_of_a_qchem_frequency_job_with_the_hessian_printout_is_parsed_as_before(self):
        """Test that the frequencies, the normal modes and the geometry of a job with VIBMAN_PRINT 4, which also
        prints the matrices of the Hessian, are those of the job"""
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'QChem_hessian', 'freq_v4.out')
        freqs, modes = parser.parse_normal_mode_displacement(log_file_path=path)
        self.assertEqual(len(freqs), 15)
        self.assertAlmostEqual(freqs[0], -1046.30, places=2)
        self.assertEqual(modes.shape, (15, 7, 3))
        np.testing.assert_allclose(parser.parse_frequencies(log_file_path=path), freqs)
        self.assertEqual(parser.parse_geometry(log_file_path=path)['symbols'], ('C', 'H', 'H', 'H', 'H', 'O', 'H'))

    def test_the_qchem_normal_modes_are_in_the_frame_of_the_parsed_geometry(self):
        """Test that the displacements of Q-Chem modes have no net translation and no net rotation in the frame of
        the geometry that is parsed from the same output, within the three decimals that the log file prints"""
        for path in (os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out'),
                     os.path.join(ARC_TESTING_PATH, 'normal_mode', 'QChem_freq', 'output.out')):
            freqs, normal_modes_disp = parser.parse_normal_mode_displacement(log_file_path=path)
            xyz = parser.parse_geometry(log_file_path=path)
            masses = np.array([get_element_mass(symbol)[0] for symbol in xyz['symbols']], np.float64)
            coords = np.array(xyz['coords'], np.float64)
            coords -= np.sum(masses[:, None] * coords, axis=0) / np.sum(masses)
            for mode in normal_modes_disp:
                self.assertLess(np.linalg.norm(np.sum(masses[:, None] * mode, axis=0)), 0.05)
                angular_momentum = np.sum(masses[:, None] * np.cross(coords, mode), axis=0)
                self.assertLess(np.linalg.norm(angular_momentum), 0.05 * np.linalg.norm(coords))

    def test_parse_qchem_normal_mode_displacement_of_a_log_that_stops_inside_a_block(self):
        """Test that a Q-Chem log file that stops before the displacements of the first block yields no modes"""
        with open(os.path.join(ARC_TESTING_PATH, 'normal_mode', 'QChem_freq', 'output.out')) as f:
            lines = f.read().splitlines()
        cut = next(i for i, line in enumerate(lines) if line.strip().startswith('Frequency:'))
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        truncated = os.path.join(tmp_dir, 'truncated.out')
        with open(truncated, 'w') as f:
            f.write('\n'.join(lines[:cut + 3]) + '\n')
        self.assertEqual(parser.parse_normal_mode_displacement(log_file_path=truncated), (None, None))

    def test_parse_normal_mode_displacement_normalizes_yaml_modes_to_a_unit_norm(self):
        """Test that YAML normal modes are rescaled to a unit norm without being rotated."""
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'output.yml')
        content = read_yaml_file(path)
        stored_modes = np.array(content['modes'], np.float64)
        stored_norms = np.linalg.norm(stored_modes.reshape(stored_modes.shape[0], -1), axis=1)
        self.assertLess(stored_norms.max(), 0.99)

        freqs, disp = parser.parse_normal_mode_displacement(log_file_path=path)
        self.assertEqual(disp.shape, stored_modes.shape)
        np.testing.assert_allclose((disp ** 2).sum(axis=(1, 2)), np.ones(disp.shape[0]), atol=1e-10)

        flat_stored = stored_modes.reshape(stored_modes.shape[0], -1)
        flat_parsed = disp.reshape(disp.shape[0], -1)
        cosines = (flat_stored * flat_parsed).sum(axis=1) \
            / (np.linalg.norm(flat_stored, axis=1) * np.linalg.norm(flat_parsed, axis=1))
        np.testing.assert_allclose(cosines, np.ones(disp.shape[0]), atol=1e-12)

        symbols = parser.parse_geometry(log_file_path=path)['symbols']
        masses = np.array([get_element_mass(symbol)[0] for symbol in symbols], np.float64)
        reduced_masses = (masses[None, :, None] * disp ** 2).sum(axis=(1, 2))
        np.testing.assert_allclose(reduced_masses, np.array(content['reduced_masses'], np.float64), rtol=1e-3)

    def test_parse_normal_mode_displacement_rescales_only_the_modes_that_need_it(self):
        """Test that a unit norm YAML mode is returned unchanged and a zero norm mode as zeros."""
        import shutil
        import tempfile
        from arc.common import save_yaml_file

        scratch_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        path = os.path.join(scratch_dir, 'output.yml')
        unit_norm_mode = [[0.0, 0.6, 0.0], [0.0, 0.0, 0.8]]
        zero_norm_mode = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        save_yaml_file(path=path, content={'freqs': [100.0, 200.0],
                                           'modes': [unit_norm_mode, zero_norm_mode]})

        _, disp = parser.parse_normal_mode_displacement(log_file_path=path)
        np.testing.assert_allclose(disp[0], np.array(unit_norm_mode, np.float64), atol=1e-14)
        np.testing.assert_allclose(disp[1], np.zeros((2, 3)), atol=1e-14)
        self.assertFalse(bool(np.isnan(disp).any()))

    def test_parse_normal_mode_displacement_records_the_convention_it_applied(self):
        """Test that the parser records whether it read a legacy file or a Cartesian one."""
        import shutil
        import tempfile
        from arc.common import save_yaml_file
        from arc.parser.adapters.yaml import (CARTESIAN_CONVENTION, CARTESIAN_NORMAL_MODE_SCHEMA_VERSION,
                                              LEGACY_CONVENTION, YAMLParser)

        legacy_path = os.path.join(ARC_TESTING_PATH, 'freq', 'output.yml')
        legacy_parser = YAMLParser(log_file_path=legacy_path)
        self.assertIsNone(legacy_parser.normal_mode_convention)
        legacy_parser.parse_normal_mode_displacement()
        self.assertEqual(legacy_parser.get_schema_version(), 0.0)
        self.assertEqual(legacy_parser.normal_mode_convention, LEGACY_CONVENTION)

        scratch_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        content = read_yaml_file(path=legacy_path)
        stamped_path = os.path.join(scratch_dir, 'output.yml')
        save_yaml_file(path=stamped_path,
                       content={'schema_version': CARTESIAN_NORMAL_MODE_SCHEMA_VERSION,
                                'xyz': content['xyz'],
                                'freqs': content['freqs'],
                                'modes': content['modes']})
        stamped_parser = YAMLParser(log_file_path=stamped_path)
        stamped_parser.parse_normal_mode_displacement()
        self.assertEqual(stamped_parser.get_schema_version(), float(CARTESIAN_NORMAL_MODE_SCHEMA_VERSION))
        self.assertEqual(stamped_parser.normal_mode_convention, CARTESIAN_CONVENTION)

    def test_parse_normal_mode_displacement_warns_when_the_modes_look_mass_weighted(self):
        """Test that mass weighted modes, which rescaling cannot correct, are reported rather than accepted."""
        import shutil
        import tempfile
        from arc.common import save_yaml_file
        from arc.parser.adapters.yaml import are_modes_mass_weighted

        content = read_yaml_file(path=os.path.join(ARC_TESTING_PATH, 'freq', 'output.yml'))
        symbols = content['xyz']['symbols']
        masses = np.array([get_element_mass(symbol)[0] for symbol in symbols], np.float64)
        cartesian = np.array(content['modes'], np.float64)
        mass_weighted = cartesian * np.sqrt(masses)[None, :, None]

        self.assertFalse(are_modes_mass_weighted(cartesian, symbols))
        self.assertTrue(are_modes_mass_weighted(mass_weighted, symbols))
        self.assertFalse(are_modes_mass_weighted(np.round(cartesian, 2), symbols))
        self.assertTrue(are_modes_mass_weighted(np.round(mass_weighted, 2), symbols))

        scratch_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        path = os.path.join(scratch_dir, 'output.yml')
        save_yaml_file(path=path, content={'schema_version': 2,
                                           'xyz': content['xyz'],
                                           'freqs': content['freqs'],
                                           'modes': mass_weighted.tolist()})
        with self.assertLogs('arc', level='WARNING') as captured:
            freqs, disp = parser.parse_normal_mode_displacement(log_file_path=path)
        self.assertIn('mass weighted', '\n'.join(captured.output))
        self.assertEqual(disp.shape, cartesian.shape)

    def test_parse_normal_mode_displacement_rejects_modes_of_an_unexpected_shape(self):
        """Test that modes that are not shaped (modes, atoms, 3) are refused, not normalized regardless."""
        import shutil
        import tempfile
        from arc.common import save_yaml_file
        from arc.parser.adapters.yaml import YAMLParser

        scratch_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        mode = [[[0.0, 0.6, 0.0], [0.0, 0.0, 0.8]], [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]]]

        batched_path = os.path.join(scratch_dir, 'batched.yml')
        save_yaml_file(path=batched_path, content={'freqs': [100.0, 200.0], 'modes': [mode]})
        _, batched_disp = YAMLParser(log_file_path=batched_path).parse_normal_mode_displacement()
        self.assertEqual(batched_disp.shape, (2, 2, 3))
        np.testing.assert_allclose((batched_disp ** 2).sum(axis=(1, 2)), np.ones(2), atol=1e-10)

        flat_path = os.path.join(scratch_dir, 'flat.yml')
        save_yaml_file(path=flat_path, content={'freqs': [100.0], 'modes': [[0.0, 0.6, 0.8]]})
        flat_freqs, flat_disp = YAMLParser(log_file_path=flat_path).parse_normal_mode_displacement()
        self.assertIsNone(flat_freqs)
        self.assertIsNone(flat_disp)

    def test_parse_normal_mode_displacement_converts_xtb_modes_to_cartesian_displacements(self):
        """Test that xTB's mass-weighted eigenvectors are returned in Gaussian's Cartesian convention."""
        for label in ['HO2', 'TS_0']:
            directory = os.path.join(ARC_TESTING_PATH, 'normal_mode', label)
            freqs, disp = parser.parse_normal_mode_displacement(
                log_file_path=os.path.join(directory, 'output.out'))
            symbols = parser.parse_geometry(log_file_path=os.path.join(directory, 'g98.out'))['symbols']
            masses = np.array([atomic_masses[atomic_numbers[symbol]] for symbol in symbols], np.float64)
            self.assertEqual(disp.shape, (len(freqs), len(symbols), 3))

            squared_norms = (disp ** 2).sum(axis=(1, 2))
            np.testing.assert_allclose(squared_norms, np.ones(len(freqs)), atol=1e-10)

            reduced_masses = (masses[None, :, None] * disp ** 2).sum(axis=(1, 2))
            self.assertGreaterEqual(reduced_masses.min(), masses.min())
            self.assertLessEqual(reduced_masses.max(), masses.max())

            momenta = np.linalg.norm((masses[None, :, None] * disp).sum(axis=1), axis=1)
            printing_noise = 0.005 * np.sqrt(3) * np.sqrt(masses).sum() * np.sqrt(reduced_masses)
            np.testing.assert_array_less(momenta, printing_noise)

    def test_parse_normal_mode_displacement_recovers_the_physical_reduced_mass_of_an_xtb_mode(self):
        """Test that the converted displacements yield the physical reduced mass, not xTB's printed value."""
        directory = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'HO2')
        freqs, disp = parser.parse_normal_mode_displacement(log_file_path=os.path.join(directory, 'output.out'))
        symbols = parser.parse_geometry(log_file_path=os.path.join(directory, 'g98.out'))['symbols']
        masses = np.array([atomic_masses[atomic_numbers[symbol]] for symbol in symbols], np.float64)

        oh_stretch = int(np.argmax(freqs))
        self.assertAlmostEqual(freqs[oh_stretch], 3158.763, places=3)
        reduced_mass = float((masses * (disp[oh_stretch] ** 2).sum(axis=1)).sum())
        self.assertAlmostEqual(reduced_mass, 1.067167, places=5)
        self.assertLess(reduced_mass, 1.8842)

        oxygen_amplitude = float(np.linalg.norm(disp[oh_stretch, 0]))
        hydrogen_amplitude = float(np.linalg.norm(disp[oh_stretch, 2]))
        self.assertAlmostEqual(oxygen_amplitude / hydrogen_amplitude, 1.0 / 16.0, places=2)

    def test_parse_normal_mode_displacement_reads_all_modes_of_a_linear_molecule_from_xtb(self):
        """Test that the last mode of a linear molecule, which stands alone in its block, is read as well."""
        path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'CO2', 'output.out')
        freqs, disp = parser.parse_normal_mode_displacement(log_file_path=path)
        self.assertEqual(len(freqs), 4)
        np.testing.assert_allclose(freqs, [599.47, 599.47, 1425.91, 2595.15], rtol=0, atol=0.01)
        self.assertEqual(disp.shape, (4, 3, 3))
        np.testing.assert_allclose(np.linalg.norm(disp.reshape(4, -1), axis=1), np.ones(4), rtol=0, atol=1e-10)

        oxygen_1, carbon, oxygen_2 = disp[int(np.argmax(freqs))]
        expected_ratio = 2 * atomic_masses[atomic_numbers['O']] / atomic_masses[atomic_numbers['C']]
        for oxygen in [oxygen_1, oxygen_2]:
            self.assertLess(np.dot(carbon, oxygen), 0)
            self.assertAlmostEqual(np.linalg.norm(carbon) / np.linalg.norm(oxygen), expected_ratio, delta=0.1)

    def test_get_normal_mode_displacement_returns_the_parsed_displacements(self):
        """Test that the frequencies and normal mode displacements are returned unchanged."""
        for log_file_path in [os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log'),
                              os.path.join(ARC_TESTING_PATH, 'freq', 'output.yml'),
                              os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out'),
                              os.path.join(ARC_TESTING_PATH, 'freq', 'orca_example_freq.log'),
                              os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out'),
                              os.path.join(ARC_TESTING_PATH, 'normal_mode', 'QChem_freq', 'output.out'),
                              os.path.join(ARC_TESTING_PATH, 'normal_mode', 'TS_0', 'output.out')]:
            expected_freqs, expected_disp = parser.parse_normal_mode_displacement(log_file_path=log_file_path)
            parsed_modes = parser.get_normal_mode_displacement(log_file_path=log_file_path, label='TS')
            self.assertIsNotNone(parsed_modes, msg=log_file_path)
            np.testing.assert_array_equal(parsed_modes[0], expected_freqs)
            np.testing.assert_array_equal(parsed_modes[1], expected_disp)

    def test_get_normal_mode_displacement_returns_none_when_no_modes_are_reported(self):
        """Test that an output file yielding no normal mode displacements returns None, not the (None, None) sentinel."""
        for file_name in ['orca6_example.out', 'CH2O_freq_molpro.out',
                          'CH2O_freq_terachem.dat',
                          'yml_no_freqs.yml']:
            log_file_path = os.path.join(ARC_TESTING_PATH, 'freq', file_name)
            self.assertEqual(parser.parse_normal_mode_displacement(log_file_path=log_file_path), (None, None))
            self.assertIsNone(parser.get_normal_mode_displacement(log_file_path=log_file_path), msg=file_name)
            self.assertIsNone(parser.get_normal_mode_displacement(log_file_path=log_file_path, label='TS'))

    def test_get_normal_mode_displacement_returns_none_for_a_file_it_cannot_read(self):
        """Test that a file that cannot be read at all is reported as no normal mode displacements."""
        missing_path = os.path.join(ARC_TESTING_PATH, 'freq', 'no_such_frequency_output.log')
        self.assertFalse(os.path.isfile(missing_path))
        with self.assertLogs('arc', level='WARNING') as captured:
            self.assertIsNone(parser.get_normal_mode_displacement(log_file_path=missing_path, label='TS'))
        warning = '\n'.join(captured.output)
        self.assertIn(missing_path, warning)
        self.assertIn('TS', warning)

    def test_parse_orca_normal_mode_displacement(self):
        """Test parsing Cartesian normal-mode displacements from an Orca output."""
        path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'n_cetane', 'output.log')
        freqs, normal_modes_disp = parser.parse_normal_mode_displacement(log_file_path=path)
        parsed_freqs = parser.parse_frequencies(log_file_path=path)
        np.testing.assert_array_equal(freqs, parsed_freqs)
        self.assertEqual(len(freqs), 144)
        expected_freqs = np.array(
            [-33.01, 16.27, 25.64, 39.59, 50.28, 52.63, 66.15, 89.35, 94.27, 102.74, 121.39, 131.04, 138.98,
             155.81, 162.43, 167.8, 168.41, 208.48, 242.09, 255.16, 263.76, 287.41, 336.12, 390.57, 403.27,
             436.59, 487.4, 510.61, 542.11, 730.2, 730.58, 732.5, 737.04, 745.58, 762.99, 787.24, 808.06,
             845.48, 889.76, 909.71, 911.43, 920.32, 945.29, 977.07, 1008.49, 1011.17, 1022.54, 1036.38,
             1046.72, 1059.6, 1063.73, 1076.99, 1082.5, 1089.15, 1093.37, 1094.52, 1095.7, 1104.51, 1113.18,
             1146.23, 1166.62, 1199.48, 1215.02, 1229.15, 1237.54, 1252.0, 1263.31, 1272.63, 1288.75, 1295.02,
             1305.13, 1320.15, 1322.62, 1330.36, 1333.47, 1336.2, 1339.65, 1341.72, 1344.52, 1348.68, 1351.22,
             1358.46, 1384.84, 1388.49, 1405.63, 1419.42, 1421.45, 1422.44, 1423.4, 1427.25, 1428.65, 1429.52,
             1487.35, 1487.85, 1489.0, 1490.45, 1491.13, 1492.08, 1493.54, 1494.23, 1496.62, 1501.11, 1503.69,
             1504.3, 1506.32, 1507.13, 1511.16, 1513.91, 1515.19, 1517.24, 3026.36, 3026.81, 3027.04, 3028.03,
             3028.11, 3029.63, 3030.28, 3031.6, 3032.76, 3034.73, 3037.88, 3040.87, 3042.59, 3043.94, 3049.39,
             3050.43, 3050.9, 3051.22, 3052.87, 3056.5, 3059.03, 3062.83, 3066.86, 3071.48, 3074.03, 3080.84,
             3087.03, 3090.54, 3092.04, 3095.14, 3121.2, 3121.22, 3129.34, 3130.0], np.float64)
        np.testing.assert_almost_equal(freqs, expected_freqs)
        self.assertEqual(normal_modes_disp.shape, (144, 50, 3))
        # freqs[0] (-33.01 cm^-1) is the sole imaginary mode; spot-check its displacement vectors.
        expected_r1_imaginary_mode_first_atom = np.array([0.020715, -0.025648, 0.103113], np.float64)
        expected_r1_imaginary_mode_last_atom = np.array([-0.000219, 0.135443, -0.044644], np.float64)
        np.testing.assert_almost_equal(normal_modes_disp[0][0], expected_r1_imaginary_mode_first_atom)
        np.testing.assert_almost_equal(normal_modes_disp[0][-1], expected_r1_imaginary_mode_last_atom)

        xyz = parser.parse_geometry(log_file_path=path)
        masses = np.array(
            [atomic_masses[atomic_numbers[symbol]] for symbol in xyz['symbols']],
            dtype=np.float64,
        )
        mass_weighted_sum = (masses[:, np.newaxis] * normal_modes_disp[0]).sum(axis=0)
        np.testing.assert_allclose(mass_weighted_sum, np.zeros(3), atol=1e-3)

    def test_parse_truncated_orca_normal_mode_displacement(self):
        """Test that a truncated Orca normal-mode block returns no modes instead of raising an IndexError."""
        import tempfile

        path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'n_cetane', 'output.log')
        with open(path, 'r') as f:
            lines = f.readlines()
        normal_modes_start = next(i for i, line in enumerate(lines) if line.strip() == 'NORMAL MODES')

        with tempfile.NamedTemporaryFile(mode='w', suffix='.log', delete=False) as f:
            truncated_path = f.name
            f.writelines(lines[:normal_modes_start + 10])
        try:
            self.assertEqual(
                parser.parse_normal_mode_displacement(log_file_path=truncated_path),
                (None, None),
            )
        finally:
            os.remove(truncated_path)

    def test_parse_xyz_from_file(self):
        """Test parsing xyz from a file"""
        path1 = os.path.join(ARC_TESTING_PATH, 'xyz', 'CH3C(O)O.gjf')
        path2 = os.path.join(ARC_TESTING_PATH, 'xyz', 'CH3C(O)O.xyz')
        path3 = os.path.join(ARC_TESTING_PATH, 'xyz', 'AIBN.gjf')
        path4 = os.path.join(ARC_TESTING_PATH, 'xyz', 'molpro.in')
        path5 = os.path.join(ARC_TESTING_PATH, 'xyz', 'qchem.in')
        path7 = os.path.join(ARC_TESTING_PATH, 'xyz', 'TS.gjf')
        path8 = os.path.join(ARC_TESTING_PATH, 'xyz', 'formaldehyde_coords.xyz')
        path9 = os.path.join(ARC_TESTING_PATH, 'xyz', 'optim_traj_terachem.xyz')  # test trajectories

        xyz1 = parser.parse_xyz_from_file(path1)
        xyz2 = parser.parse_xyz_from_file(path2)
        xyz3 = parser.parse_xyz_from_file(path3)
        xyz4 = parser.parse_xyz_from_file(path4)
        xyz5 = parser.parse_xyz_from_file(path5)
        xyz7 = parser.parse_xyz_from_file(path7)
        xyz8 = parser.parse_xyz_from_file(path8)
        xyz9 = parser.parse_xyz_from_file(path9)

        self.assertEqual(xyz1, xyz2)
        xyz1_str = xyz_to_str(xyz1)
        xyz2_str = xyz_to_str(xyz2)
        xyz3_str = xyz_to_str(xyz3)
        xyz4_str = xyz_to_str(xyz4)
        xyz5_str = xyz_to_str(xyz5)
        xyz9_str = xyz_to_str(xyz9)

        self.assertTrue('C       1.40511900    0.21728200    0.07675200' in xyz1_str)
        self.assertTrue('O      -0.79314200    1.04818800    0.18134200' in xyz1_str)
        self.assertTrue('H      -0.43701200   -1.34990600    0.92900600' in xyz2_str)
        self.assertTrue('C       2.12217963   -0.66843078    1.04808732' in xyz3_str)
        self.assertTrue('N       2.41731872   -1.07916417    2.08039935' in xyz3_str)
        spc3 = ARCSpecies(label='AIBN', xyz=xyz3)
        self.assertEqual(len(spc3.mol.atoms), 24)
        self.assertTrue('S      -0.42046822   -0.39099498    0.02453521' in xyz4_str)
        self.assertTrue('N      -1.99742564    0.38106573    0.09139807' in xyz5_str)
        self.assertEqual(len(xyz7['symbols']), 34)
        self.assertEqual(len(xyz8['symbols']), 4)
        expected_xyz_9 = """N      -0.67665958    0.74524340   -0.41319355
H      -1.26179357    1.52577220   -0.13687665
H       0.28392722    1.06723640   -0.44163375
N      -0.75345799   -0.33268278    0.51180786
H      -0.97153041   -0.02416219    1.45398654
H      -1.48669570   -0.95874053    0.20627423
N       2.28178508   -0.42455356    0.14404399
H       1.32677989   -0.80557411    0.33156013"""
        self.assertEqual(xyz9_str, expected_xyz_9)

    def test_parse_xyz_from_an_input_file_reads_every_atom(self):
        """Test a Molpro input whose brace closes on the last atom, an Orca input, and a negative charge"""
        scratch_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        atoms = 'O 0.0 0.0 0.1\nH 0.0 0.0 1.1'
        for name, content in [('molpro.in', f'***,OH\ngeometry={{angstrom;\n{atoms}}}\n\nbasis=vdz\n{{hf; a b c d}}\n'),
                              ('orca.in', f'! Opt\n%maxcore 100\n\n* xyz -1 1\n{atoms}\n*\n%scf\n a b c d\nend\n'),
                              ('input.gjf', f'#P opt hf/sto-3g\n\nOH\n\n-1 1\n{atoms}\n\n\n')]:
            with self.subTest(name=name):
                path = os.path.join(scratch_dir, name)
                with open(path, 'w') as f:
                    f.write(content)
                xyz = parser.parse_xyz_from_file(path)
                self.assertEqual(xyz['symbols'], ('O', 'H'))
                self.assertEqual(xyz['coords'], ((0.0, 0.0, 0.1), (0.0, 0.0, 1.1)))

    def test_parse_geometry_from_a_gaussian_log_cut_inside_an_orientation_table(self):
        """Test that a Gaussian log cut inside its last orientation table gives the last complete table"""
        scratch_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        cases = [('Input orientation:', os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out')),
                 ('Standard orientation:', os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2102.out'))]
        for header, source_path in cases:
            with open(source_path, 'r') as f:
                lines = f.readlines()
            last_table = max(i for i, line in enumerate(lines) if header in line)
            before_last_table_path = os.path.join(scratch_dir, 'before_last_table.out')
            with open(before_last_table_path, 'w') as f:
                f.writelines(lines[:last_table])
            expected_xyz = parser.parse_geometry(log_file_path=before_last_table_path)
            for extra_lines in [1, 5, 7]:
                with self.subTest(header=header, extra_lines=extra_lines):
                    cut_path = os.path.join(scratch_dir, 'cut.out')
                    with open(cut_path, 'w') as f:
                        f.writelines(lines[:last_table + extra_lines])
                    self.assertEqual(parser.parse_geometry(log_file_path=cut_path), expected_xyz)
            with self.subTest(header=header, cut='mid-row'):
                cut_path = os.path.join(scratch_dir, 'cut.out')
                with open(cut_path, 'w') as f:
                    f.writelines(lines[:last_table + 6])
                    f.write(lines[last_table + 6][:40])
                self.assertEqual(parser.parse_geometry(log_file_path=cut_path), expected_xyz)

    def test_parse_geometry_1(self):
        """Test parsing geometry"""
        path1 = os.path.join(ARC_TESTING_PATH, 'xyz', 'CH3C(O)O.gjf')
        path2 = os.path.join(ARC_TESTING_PATH, 'xyz', 'CH3C(O)O.xyz')
        path3 = os.path.join(ARC_TESTING_PATH, 'xyz', 'AIBN.gjf')
        path4 = os.path.join(ARC_TESTING_PATH, 'xyz', 'molpro.in')
        path5 = os.path.join(ARC_TESTING_PATH, 'xyz', 'qchem.in')
        path6 = os.path.join(ARC_TESTING_PATH, 'xyz', 'qchem_output.out')
        path7 = os.path.join(ARC_TESTING_PATH, 'xyz', 'TS.gjf')
        path8 = os.path.join(ARC_TESTING_PATH, 'xyz', 'formaldehyde_coords.xyz')
        path9 = os.path.join(ARC_TESTING_PATH, 'xyz', 'optim_traj_terachem.xyz')  # test trajectories
        path10 = os.path.join(ARC_TESTING_PATH, 'xyz', 'ethane_minimize_terachem_output.out')
        path11 = os.path.join(ARC_TESTING_PATH, 'orca_example_opt.log')
        path12 = os.path.join(ARC_TESTING_PATH, 'tani_output.yml')

        xyz1 = parser.parse_geometry(path1)
        xyz2 = parser.parse_geometry(path2)
        xyz3 = parser.parse_geometry(path3)
        xyz4 = parser.parse_geometry(path4)
        xyz5 = parser.parse_geometry(path5)
        xyz6 = parser.parse_geometry(path6)
        xyz7 = parser.parse_geometry(path7)
        xyz8 = parser.parse_geometry(path8)
        xyz9 = parser.parse_geometry(path9)
        xyz10 = parser.parse_geometry(path10)
        xyz11 = parser.parse_geometry(path11)
        xyz12 = parser.parse_geometry(path12)

        self.assertEqual(xyz1, xyz2)
        xyz1_str = xyz_to_str(xyz1)
        xyz2_str = xyz_to_str(xyz2)
        xyz3_str = xyz_to_str(xyz3)
        xyz4_str = xyz_to_str(xyz4)
        xyz5_str = xyz_to_str(xyz5)
        xyz6_str = xyz_to_str(xyz6)
        xyz9_str = xyz_to_str(xyz9)
        xyz11_str = xyz_to_str(xyz11)

        self.assertTrue('C       1.40511900    0.21728200    0.07675200' in xyz1_str)
        self.assertTrue('O      -0.79314200    1.04818800    0.18134200' in xyz1_str)
        self.assertTrue('H      -0.43701200   -1.34990600    0.92900600' in xyz2_str)
        self.assertTrue('C       2.12217963   -0.66843078    1.04808732' in xyz3_str)
        self.assertTrue('N       2.41731872   -1.07916417    2.08039935' in xyz3_str)
        spc3 = ARCSpecies(label='AIBN', xyz=xyz3)
        self.assertEqual(len(spc3.mol.atoms), 24)
        self.assertTrue('S      -0.42046822   -0.39099498    0.02453521' in xyz4_str)
        self.assertTrue('N      -1.99742564    0.38106573    0.09139807' in xyz5_str)
        self.assertIn('N       1.10731991    0.09882718   -0.12121550', xyz6_str)
        self.assertIn('N      -0.18056945   -0.41185713    0.06201488', xyz6_str)
        self.assertIn('N      -1.17538406    0.34366165    0.03265021', xyz6_str)
        self.assertEqual(len(xyz7['symbols']), 34)
        self.assertEqual(len(xyz8['symbols']), 4)
        expected_xyz_9 = """N      -0.67665958    0.74524340   -0.41319355
H      -1.26179357    1.52577220   -0.13687665
H       0.28392722    1.06723640   -0.44163375
N      -0.75345799   -0.33268278    0.51180786
H      -0.97153041   -0.02416219    1.45398654
H      -1.48669570   -0.95874053    0.20627423
N       2.28178508   -0.42455356    0.14404399
H       1.32677989   -0.80557411    0.33156013"""
        self.assertEqual(xyz9_str, expected_xyz_9)
        expected_xyz_10 = {'symbols': ('C', 'C', 'H', 'H', 'H', 'H'), 'isotopes': (12, 12, 1, 1, 1, 1),
                           'coords': ((0.66409651, 0.00395265, 0.07100793), (-0.66409647, -0.00395253, -0.0710079),
                                      (1.24675866, 0.88983869, -0.1613784), (1.19483972, -0.8753068, 0.42244414),
                                      (-1.19483975, 0.87530673, -0.42244421), (-1.24675868, -0.88983873, 0.16137844))}
        self.assertEqual(xyz10, expected_xyz_10)
        expected_xyz_11 = """C       0.00917900   -0.00000000   -0.00000000
O       1.20814900   -0.00000000    0.00000000
H      -0.59436200    0.94730400    0.00000000
H      -0.59436200   -0.94730400    0.00000000"""
        self.assertEqual(xyz11_str, expected_xyz_11)
        expected_xyz_12 = """
C       0.76543810    1.12187162    0.30492610
C       1.35782656   -0.27242561    0.13987256
O       0.40260198   -1.25859876    0.48175081
C      -0.76543825   -1.12187192   -0.30492599
C      -1.35782634    0.27242561   -0.13987266
O      -0.40260197    1.25859858   -0.48175076
H       1.46909034    1.88883246   -0.03480069
H       0.53541546    1.29972688    1.36777761
H       1.69381294   -0.40788846   -0.90078084
H       2.21458405   -0.41511654    0.80648738
H      -1.46909026   -1.88883253    0.03480063
H      -0.53541537   -1.29972706   -1.36777773
H      -2.21458420    0.41511639   -0.80648746
H      -1.69381305    0.40788834    0.90078104"""
        self.assertTrue(almost_equal_coords(xyz12, str_to_xyz(expected_xyz_12)))

    def test_parse_geometry_2(self):
        """Test parse_geometry()"""
        # Test parsing xyz from a Gaussina file with more than 50 atoms where the iop(2/9=2000) keyword is not specified
        path_1 = os.path.join(ARC_TESTING_PATH, 'xyz', 'Gaussian_large.log')
        xyz_1 = parser.parse_geometry(log_file_path=path_1)
        self.assertIsInstance(xyz_1, dict)
        self.assertEqual(len(xyz_1['symbols']), 53)

        path_2 = os.path.join(ARC_TESTING_PATH, 'opt', 'xtb_opt_1.out')  # Turbomol format ($coord is in Bohr)
        xyz_2 = parser.parse_geometry(log_file_path=path_2)
        expected_xyz_2 = {'symbols': ('C', 'C', 'C', 'O', 'H', 'H', 'H', 'H'),
                          'isotopes': (12, 12, 12, 16, 1, 1, 1, 1),
                          'coords': ((-1.1593401110647, -0.0463059268636, -0.3769637386362),
                                     (-0.0903113691106, -0.3815414223399, 0.3354725190107),
                                     (1.2020273599692, 0.2853324202958, 0.1617944684729),
                                     (2.2023562705124, 0.0241765516896, 0.7776708141903),
                                     (-1.1160689558722, 0.7370458647952, -1.1174094260626),
                                     (-2.110478992265, -0.5352668500015, -0.2508788280669),
                                     (-0.1221781347317, -1.1648685897309, 1.0800448842572),
                                     (1.1939939325626, 1.0814279521553, -0.6097306831655))}
        self.assertTrue(almost_equal_coords(xyz_2, expected_xyz_2))

        path_3 = os.path.join(ARC_TESTING_PATH, 'opt', 'xtb_opt_2.out')  # SDF format
        xyz_3 = parser.parse_geometry(log_file_path=path_3)
        expected_xyz_3 = {'symbols': ('C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                          'isotopes': (12, 12, 12, 1, 1, 1, 1, 1, 1, 1, 1),
                          'coords': ((1.2769, -0.0581, -0.1002), (-0.1342, -0.602, 0.0867), (-1.1766, 0.5082, 0.0354),
                                     (1.3672, 0.442, -1.0623), (2.008, -0.8624, -0.0611), (1.514, 0.6603, 0.6818),
                                     (-0.1997, -1.1163, 1.0482), (-0.3465, -1.3346, -0.6954),
                                     (-1.1394, 1.0205, -0.9237), (-0.9926, 1.2388, 0.8204), (-2.1772, 0.1036, 0.1703))}
        self.assertTrue(almost_equal_coords(xyz_3, expected_xyz_3))

        path_3 = os.path.join(ARC_TESTING_PATH, 'freq', 'output.yml')
        xyz_3 = parser.parse_geometry(log_file_path=path_3)
        expected_xyz_3 = {'symbols': ('C', 'C', 'O', 'H', 'H', 'H', 'H', 'H', 'H'),
                          'isotopes': (12, 12, 16, 1, 1, 1, 1, 1, 1),
                          'coords': ((-0.946290349145905, 0.26780700385778744, 0.09754742423589319),
                                     (0.42975981142499586, -0.353915094763013, 0.11437888547377144),
                                     (0.30820117912595224, -1.6514516474848426, -0.4667184698053586),
                                     (-1.6438832997484905, -0.34260791258158996, 0.6728214694472372),
                                     (-0.9219930220681609, 1.2701448632614325, 0.5318298475513369),
                                     (-1.3149024252390442, 0.34248035073781935, -0.9265204691350346),
                                     (0.8039042577310339, -0.4257131823561406, 1.140962515296026),
                                     (1.1332670535632363, 0.2595738062901037, -0.45809194757240435),
                                     (1.1691669229762556, -2.0726946137332924, -0.4703870247902347))}
        self.assertTrue(almost_equal_coords(xyz_3, expected_xyz_3))

        path_4 = os.path.join(ARC_TESTING_PATH, 'mockter.yml')
        xyz_4 = parser.parse_geometry(log_file_path=path_4)
        expected_xyz_4 = {'symbols': ('O', 'H', 'H'), 'isotopes': (16, 1, 1),
                          'coords': ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))}
        self.assertTrue(almost_equal_coords(xyz_4, expected_xyz_4))

        path_5 = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH3+H=NH2+H2.out')
        xyz_5 = parser.parse_geometry(log_file_path=path_5)
        expected_xyz_5 = {'symbols': ('N', 'H', 'H', 'H', 'H'), 'isotopes': (14, 1, 1, 1, 1),
                          'coords': ((-0.0, 0.317177, 0.0), (-0.624513, 0.203027, 0.807493),
                                     (-0.624513, 0.203027, -0.807493), (0.59, -0.871703, -0.0),
                                     (0.659027, -1.754591, -0.0))}
        self.assertTrue(almost_equal_coords(xyz_5, expected_xyz_5))

    def test_parse_geometry_molpro(self):
        """Test parse_geometry() of a Molpro log file"""
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        xyz = parser.parse_geometry(log_file_path=path)
        self.assertIsInstance(xyz, dict)
        self.assertEqual(xyz['symbols'], ('O', 'C', 'H', 'H'))
        self.assertEqual(len(xyz['coords']), 4)

    def test_parse_geometry_molpro_is_in_angstrom(self):
        """Test that parse_geometry() converts the Molpro Bohr coordinates to Angstrom"""
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        xyz = parser.parse_geometry(log_file_path=path)
        self.assertAlmostEqual(calculate_distance(coords=xyz, atoms=[0, 1]), 1.2116, places=3)
        self.assertAlmostEqual(calculate_distance(coords=xyz, atoms=[1, 2]), 1.1031, places=3)
        self.assertAlmostEqual(calculate_distance(coords=xyz, atoms=[1, 3]), 1.1031, places=3)

    def test_parse_geometry_for_ts(self):
        """Test parse_geometry() for Transition States"""
        path_1 = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C3_intraH_8.out')
        xyz_1 = parser.parse_geometry(log_file_path=path_1)
        self.assertIsInstance(xyz_1, dict)
        self.assertEqual(len(xyz_1['symbols']), 10)

        path_2 = os.path.join(ARC_TESTING_PATH, 'composite', 'TS_intra_H_migration_CBS-QB3.out')
        xyz_2 = parser.parse_geometry(log_file_path=path_2)
        self.assertEqual(len(xyz_2['symbols']), 10)

        path_3 = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH2+N2H3.out')
        xyz_3 = parser.parse_geometry(log_file_path=path_3)
        self.assertEqual(len(xyz_3['symbols']), 8)

        path_4 = os.path.join(ARC_TESTING_PATH, 'TS_confs', 'TS0_conf_9.out')
        xyz_4 = parser.parse_geometry(log_file_path=path_4)
        self.assertEqual(len(xyz_4['symbols']), 17)

    def test_parse_geometry_in_normal_mode_frame(self):
        """Test that the geometry is taken from the file the normal mode displacements are reported in."""
        gaussian_path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_CH4_OH.log')
        self.assertEqual(parser.parse_geometry_in_normal_mode_frame(log_file_path=gaussian_path),
                         parser.parse_geometry(log_file_path=gaussian_path))

        xtb_path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'TS_0', 'output.out')
        g98_path = os.path.join(ARC_TESTING_PATH, 'normal_mode', 'TS_0', 'g98.out')
        self.assertIsNone(parser.parse_geometry(log_file_path=xtb_path))
        self.assertEqual(parser.parse_geometry_in_normal_mode_frame(log_file_path=xtb_path),
                         parser.parse_geometry(log_file_path=g98_path))

        no_g98_path = os.path.join(ARC_TESTING_PATH, 'freq', 'CO2_xtb.out')
        self.assertEqual(len(parser.parse_geometry(log_file_path=no_g98_path)['symbols']), 3)
        self.assertIsNone(parser.parse_geometry_in_normal_mode_frame(log_file_path=no_g98_path))

    def test_parse_trajectory(self):
        """Test parsing trajectories"""
        path = os.path.join(ARC_TESTING_PATH, 'xyz', 'scan_optim.xyz')
        trajectory = parser.parse_trajectory(path)
        self.assertEqual(len(trajectory), 46)
        self.assertIsInstance(trajectory[0], dict)
        self.assertEqual(len(trajectory[0]['symbols']), 9)

        path = os.path.join(ARC_TESTING_PATH, 'irc', 'cyano_irc_1.out')
        trajectory = parser.parse_trajectory(path)
        self.assertEqual(len(trajectory), 51)
        self.assertIsInstance(trajectory[0], dict)
        self.assertEqual(len(trajectory[0]['symbols']), 16)
        trajectory = parser.parse_irc_traj(path)
        self.assertEqual(len(trajectory), 51)
        self.assertIsInstance(trajectory[0], dict)
        self.assertEqual(len(trajectory[0]['symbols']), 16)

        path = os.path.join(ARC_TESTING_PATH, 'irc', 'irc_failed.out')
        trajectory = parser.parse_trajectory(path)
        self.assertEqual(len(trajectory), 1)
        self.assertIsInstance(trajectory[0], dict)
        self.assertEqual(len(trajectory[0]['symbols']), 17)

        path = os.path.join(ARC_TESTING_PATH, 'stringfile.xyz0000')
        trajectory = parser.parse_trajectory(path)
        self.assertEqual(len(trajectory), 9)
        self.assertIsInstance(trajectory[0], dict)
        self.assertEqual(len(trajectory[0]['symbols']), 3)

    def test_parse_gsm_stringfile_energies(self):
        """Test parsing the per-frame comment-line energies of a GSM stringfile."""
        import tempfile

        # 1. The real fixture: ARC's molecularGSM build writes 0.000000 for
        #    every comment line (the "no energy emitted" case). The parser
        #    faithfully returns those zeros; the caller applies the sentinel.
        path = os.path.join(ARC_TESTING_PATH, 'stringfile.xyz0000')
        energies = parser.parse_gsm_stringfile_energies(path)
        self.assertEqual(energies, [0.0] * 9)

        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        # 2. An energy-bearing stringfile (relative kcal/mol, first node 0):
        #    the parser returns the per-frame floats in frame order.
        expected = [0.0, 3.5, 12.4, 8.1, 1.2]
        energetic = os.path.join(tmp_dir, 'stringfile.xyz0000')
        with open(energetic, 'w') as f:
            for e in expected:
                f.write(f' 1\n {e:.6f}\n C 0.0 0.0 0.0\n')
        parsed = parser.parse_gsm_stringfile_energies(energetic)
        self.assertEqual(len(parsed), len(expected))
        for got, exp in zip(parsed, expected):
            self.assertAlmostEqual(got, exp)

        # 3. A geometry-only trajectory (non-numeric comment line) is not an
        #    energy-bearing stringfile → None (never a partial list).
        geom_only = os.path.join(tmp_dir, 'geom.xyz')
        with open(geom_only, 'w') as f:
            f.write(' 1\n frame 0\n C 0.0 0.0 0.0\n 1\n frame 1\n C 0.0 0.0 0.1\n')
        self.assertIsNone(parser.parse_gsm_stringfile_energies(geom_only))

        # 4. A missing file → None.
        self.assertIsNone(parser.parse_gsm_stringfile_energies('/no/such/stringfile.xyz0000'))

    def test_parse_irc_path_gaussian_forward(self):
        """parse_irc_path emits per-point energy, RC, grads, direction, and xyz."""
        path = os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out')
        points = parser.parse_irc_path(log_file_path=path)
        self.assertIsNotNone(points)
        # Gaussian's Point Number: 0 has no CURRENT STRUCTURE block — the
        # rich parser correctly skips it; 50 stepped points remain.
        self.assertEqual(len(points), 50)
        first = points[0]
        self.assertEqual(first['point_number'], 1)
        self.assertEqual(first['direction'], 'forward')
        self.assertAlmostEqual(first['electronic_energy_hartree'], -303.578211343)
        self.assertAlmostEqual(first['reaction_coordinate'], 0.07236)
        self.assertAlmostEqual(first['max_gradient'], 0.007275026)
        self.assertAlmostEqual(first['rms_gradient'], 0.002502813)
        self.assertEqual(len(first['xyz']['symbols']), 8)
        self.assertEqual(
            [point['reaction_coordinate'] for point in points],
            sorted(point['reaction_coordinate'] for point in points),
        )
        self.assertEqual({point['direction'] for point in points}, {'forward'})
        # Reaction coordinate increases monotonically along a single
        # Gaussian IRC branch (cumulative path length).
        rcs = [p['reaction_coordinate'] for p in points]
        self.assertEqual(rcs, sorted(rcs))
        # Every emitted point inherits the FORWARD label.
        self.assertEqual(
            sorted({p['direction'] for p in points}),
            ['forward'],
        )

    def test_parse_irc_path_gaussian_reverse_direction(self):
        """The REVERSE branch fixture flips per-point direction labels."""
        path = os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_2.out')
        points = parser.parse_irc_path(log_file_path=path)
        self.assertIsNotNone(points)
        self.assertEqual(
            sorted({p['direction'] for p in points}),
            ['reverse'],
        )

    def test_parse_irc_path_reaction_coordinate_is_signed_about_the_ts(self):
        """The two branches of one reaction concatenate into a single coordinate.

        Gaussian prints NET REACTION COORDINATE as a per-branch cumulative arc
        length, so both branches leave the TS with positive values and cannot be
        plotted on one axis as printed. ARC negates the reverse branch, so the
        forward branch runs 0 -> +s, the reverse branch 0 -> -s, and the two
        magnitudes at equal step counts still agree with each other and with the
        raw log.
        """
        forward = parser.parse_irc_path(
            log_file_path=os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'))
        reverse = parser.parse_irc_path(
            log_file_path=os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_2.out'))

        for point in forward:
            self.assertGreater(point['reaction_coordinate'], 0.0)
        for point in reverse:
            self.assertLess(point['reaction_coordinate'], 0.0)

        self.assertAlmostEqual(forward[0]['reaction_coordinate'], 0.07236)
        self.assertAlmostEqual(reverse[0]['reaction_coordinate'], -0.07236)
        self.assertAlmostEqual(reverse[1]['reaction_coordinate'], -0.14469)

        forward_coordinates = [point['reaction_coordinate'] for point in forward]
        reverse_coordinates = [point['reaction_coordinate'] for point in reverse]
        self.assertEqual(forward_coordinates, sorted(forward_coordinates))
        self.assertEqual(reverse_coordinates, sorted(reverse_coordinates, reverse=True))
        self.assertEqual([round(abs(value), 5) for value in reverse_coordinates[:3]],
                         [0.07236, 0.14469, 0.21703])

    def test_parse_irc_path_drops_a_point_whose_geometry_table_is_truncated(self):
        """A log cut off mid-table must not export a point holding part of the molecule.

        The fixture's points each carry 8 atoms. Truncating the file inside the
        second point's CURRENT STRUCTURE table leaves 4 readable atom rows; the
        point is dropped rather than emitted as a 4-atom geometry, which nothing
        downstream could tell apart from a smaller molecule.
        """
        source = os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out')
        with open(source, 'r') as f:
            lines = f.readlines()
        full = parser.parse_irc_path(log_file_path=source)
        self.assertEqual(sorted({len(point['xyz']['symbols']) for point in full}), [8])

        tmp_dir = tempfile.mkdtemp(prefix='test_parse_irc_path_truncated_')
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        truncated_path = os.path.join(tmp_dir, 'truncated.out')
        with open(truncated_path, 'w') as f:
            f.writelines(lines[:2030])

        points = parser.parse_irc_path(log_file_path=truncated_path)
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0]['point_number'], 1)
        for point in points:
            self.assertEqual(len(point['xyz']['symbols']), 8)
        trajectory = parser.parse_irc_traj(log_file_path=truncated_path)
        self.assertEqual([len(xyz['symbols']) for xyz in trajectory], [8, 8])

    def test_parse_irc_path_prefers_a_correlated_total_over_the_scf_component(self):
        """On a post-SCF method the point energy is the total, not the SCF part.

        Gaussian prints ``SCF Done`` for every step whatever the method, so an MP2
        or double-hybrid IRC would otherwise export the HF component and lose the
        whole correlation contribution -- for the B2PLYPD3 numbers used here, 0.369
        Hartree, about 231 kcal/mol, and a quantity that varies along the path, so
        the shape of the profile is wrong too, not only its zero.
        """
        tmp_dir = tempfile.mkdtemp(prefix='test_parse_irc_path_post_scf_')
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        body = (
            " Entering Gaussian System\n"
            " Point Number  1 in FORWARD path direction\n"
            " SCF Done:  E(UB2PLYPD3) =  -316.439293079     A.U. after 1 cycles\n"
            " E2(B2PLYPD3) =    -0.3688321800D+00 E(B2PLYPD3) =    -0.31680812525887D+03\n"
            " Cartesian Forces:  Max     0.000100000 RMS     0.000010000\n"
            " Point Number:   1          Path Number:   1\n"
            "      CURRENT STRUCTURE\n"
            " -------------------------------------------------------------------\n"
            "         Center     Atomic                     Coordinates (Angstroms)\n"
            "         Number     Number       X           Y           Z\n"
            " -------------------------------------------------------------------\n"
            "           1          8        0.000000    0.000000    0.000000\n"
            "           2          1        0.000000    0.000000    0.960000\n"
            " -------------------------------------------------------------------\n"
            "    NET REACTION COORDINATE UP TO THIS POINT =    0.10000\n"
        )
        path = os.path.join(tmp_dir, 'mp2_irc.out')
        with open(path, 'w') as f:
            f.write(body)

        points = parser.parse_irc_path(log_file_path=path)
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0]['electronic_energy_hartree'], -316.80812525887)
        self.assertNotAlmostEqual(points[0]['electronic_energy_hartree'], -316.439293079)

    def test_parse_irc_ts_energy(self):
        """Test parsing the energy of the TS an IRC log started from, the last energy reported before point 0"""
        cases = {'rxn_1_irc_1.out': -303.577879721,
                 'cyano_irc_1.out': -363.100327672,
                 'irc_failed.out': -306.074250216}
        for name, expected in cases.items():
            with self.subTest(log=name):
                self.assertAlmostEqual(parser.parse_irc_ts_energy(
                    log_file_path=os.path.join(ARC_TESTING_PATH, 'irc', name)), expected)
        tmp_dir = tempfile.mkdtemp(prefix='test_parse_irc_ts_energy_')
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        with open(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'), 'r') as f:
            lines = f.readlines()
        point_0 = next(i for i, line in enumerate(lines) if 'Point Number:' in line and 'Path Number:' in line)
        contents = {'post-SCF': lines[:point_0] + [' E2(B2PLYPD3) =    -0.3688321800D+00 '
                                                   'E(B2PLYPD3) =    -0.31680812525887D+03\n'] + lines[point_0:],
                    'no energy before point 0': [line for line in lines[:point_0] if 'SCF Done' not in line]
                    + lines[point_0:],
                    'cut before point 0': lines[:point_0]}
        expected = {'post-SCF': -316.80812525887, 'no energy before point 0': None, 'cut before point 0': None}
        for case, content in contents.items():
            with self.subTest(case=case):
                path = os.path.join(tmp_dir, 'irc.out')
                with open(path, 'w') as f:
                    f.writelines(content)
                energy = parser.parse_irc_ts_energy(log_file_path=path)
                if expected[case] is None:
                    self.assertIsNone(energy)
                else:
                    self.assertAlmostEqual(energy, expected[case])

    def test_parse_1d_scan_full_result_never_raises(self):
        """The wrapper documents that it never raises; hold it to that.

        A missing path used to raise ``FileNotFoundError`` and a file no ESS
        adapter recognises used to raise ``TypeError`` out of the tuple unpack,
        which made its only caller's blanket ``try`` load-bearing.
        """
        tmp_dir = tempfile.mkdtemp(prefix='test_parse_1d_scan_full_result_')
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        empty_path = os.path.join(tmp_dir, 'empty.out')
        with open(empty_path, 'w'):
            pass
        expected_keys = {'angles_deg', 'relative_energies_kj_mol', 'absolute_energies_hartree',
                         'zero_energy_reference_hartree', 'geometries'}
        for log_file_path in (os.path.join(tmp_dir, 'absent.out'), empty_path, ''):
            with self.subTest(log_file_path=log_file_path):
                result = parser.parse_1d_scan_full_result(log_file_path=log_file_path)
                self.assertEqual(set(result), expected_keys)
                for key in expected_keys:
                    self.assertIsNone(result[key])

    def test_parse_1d_scan_full_result_still_parses_a_real_log(self):
        """The guards must not cost the happy path."""
        result = parser.parse_1d_scan_full_result(
            log_file_path=os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'H2O2.out'))
        self.assertEqual(len(result['angles_deg']), 37)
        self.assertEqual(len(result['relative_energies_kj_mol']), 37)
        self.assertIsNotNone(result['zero_energy_reference_hartree'])

    def test_parse_irc_path_geometries_match_parse_irc_traj(self):
        """Both Gaussian IRC walkers read the same geometry tables.

        ``parse_irc_traj`` additionally emits the ``Point Number: 0`` seed,
        which ``parse_irc_path`` omits, so the trajectory is one longer and
        its tail is the structured path's geometries.
        """
        from arc.parser.adapters.gaussian import GaussianParser
        for name in ('rxn_1_irc_1.out', 'rxn_1_irc_2.out'):
            with self.subTest(log=name):
                adapter = GaussianParser(os.path.join(ARC_TESTING_PATH, 'irc', name))
                traj = adapter.parse_irc_traj()
                points = adapter.parse_irc_path()
                self.assertEqual(len(traj), len(points) + 1)
                self.assertEqual(traj[1:], [point['xyz'] for point in points])

    def test_parse_irc_path_failed_log_returns_none(self):
        """A truncated/failed IRC log yields None — the upstream upload
        path interprets this as "no rich data" and falls back to the
        geometry-only parser without aborting the upload."""
        path = os.path.join(ARC_TESTING_PATH, 'irc', 'irc_failed.out')
        points = parser.parse_irc_path(log_file_path=path)
        self.assertIsNone(points)

    def test_parse_1d_scan_coords(self):
        """Test parsing the optimized coordinates of a torsion scan at each optimization point"""
        path_1 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'H2O2.out')
        traj_1 = parser.parse_1d_scan_coords(path_1)
        self.assertEqual(len(traj_1), 37)
        self.assertEqual(traj_1[10], {'coords': ((0.0, 0.729337, -0.035223),
                                                 (0.0, -0.729337, -0.035223),
                                                 (-0.898353, 0.893142, 0.281786),
                                                 (0.898353, -0.893142, 0.281786)),
                                      'isotopes': (16, 16, 1, 1),
                                      'symbols': ('O', 'O', 'H', 'H')})

        # Test that the function doesn't crush on an incomplete scan (errored during opt):
        path_2 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'TS_errored.out')
        traj_2 = parser.parse_1d_scan_coords(path_2)
        self.assertEqual(len(traj_2), 3)

        path_3 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'xtb_1', 'output.out')
        traj_3 = parser.parse_1d_scan_coords(path_3)
        self.assertEqual(len(traj_3), 45)
        self.assertEqual(traj_3[0]['symbols'], ('C', 'C', 'O', 'H', 'H', 'H', 'H', 'H', 'H'))

        path_4 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'TS_scan.out')
        traj_4 = parser.parse_1d_scan_coords(path_4)
        self.assertEqual(len(traj_4), 10)
        self.assertEqual(traj_4[0]['symbols'], ('C', 'C', 'H', 'H', 'H', 'H', 'H', 'C', 'C', 'C', 'C', 'C', 'C', 'C',
                                                'C', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H',
                                                'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'))
        
        path_negligible_forces = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'OOC1CCOCO1.out')
        traj_negligible_forces = parser.parse_1d_scan_coords(path_negligible_forces)
        self.assertEqual(len(traj_negligible_forces), len(parser.parse_1d_scan_energies(path_negligible_forces)[0]))
        for index, dihedral in {9: 19.44, 16: 99.44}.items():
            self.assertAlmostEqual(calculate_dihedral_angle(traj_negligible_forces[index], [6, 3, 4, 16], index=1),
                                   dihedral, places=1)

        path_5 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'orca', 'cc.txt')
        traj_5 = parser.parse_1d_scan_coords(path_5)
        self.assertEqual(len(traj_5), 45)
        self.assertEqual(traj_5[0]['symbols'], ('O', 'N', 'O', 'H'))
        self.assertEqual(traj_5[10]['coords'], ((-0.799556, -0.234171, 0.251428),
                                                (0.64986, -0.41193, -0.121131),
                                                (0.909042, 0.203539, -1.074932),
                                                (-0.759345, 0.442562, 0.944635)))
        
        path_6 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'orca', 'dft.txt')
        traj_6 = parser.parse_1d_scan_coords(path_6)
        self.assertEqual(len(traj_6), 40)
        self.assertEqual(traj_6[0]['symbols'], ('N', 'O', 'O', 'H'))
        self.assertEqual(traj_6[30]['coords'], ((0.002293, -0.673281, -0.26298),
                                                (-0.138634, 0.590201, -0.397709),
                                                (0.692562, 1.371759, 0.229642),
                                                (-0.574929, -1.150836, 0.427339)))

    def test_parse_t1(self):
        """Test T1 diagnostic parsing"""
        path = os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out')
        t1 = parser.parse_t1(path)
        self.assertEqual(t1, 0.0086766)

        path = os.path.join(ARC_TESTING_PATH, 'mockter.yml')
        t1 = parser.parse_t1(path)
        self.assertEqual(t1, 0.0002)

    def test_parse_t1_molpro_open_shell_skips_the_mp2_step(self):
        """Test that the UCCSD T1 diagnostic is parsed, not the RMP2 one printed before it"""
        for name, expected in (('TS_x118_sp_CCSD(T).out', 0.04469461),
                               ('ONHO(T)_sp_CCSD(T).out', 0.08392018),
                               ('N_CCSD.out', 0.00030073),
                               ('H_CCSD.out', 0.0)):
            with self.subTest(fixture=name):
                self.assertAlmostEqual(parser.parse_t1(os.path.join(ARC_TESTING_PATH, 'sp', name)), expected,
                                       places=7)

    def test_parse_t1_molpro_closed_shell(self):
        """Test that closed-shell Molpro T1 diagnostics are unchanged"""
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        self.assertAlmostEqual(parser.parse_t1(path), 0.01583694, places=7)

    def test_parse_s_squared_gaussian_doublet(self):
        """Test parsing the S**2 diagnostic of a Gaussian open-shell doublet"""
        path = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species', 'NH2_freq.out')
        sd = parser.parse_s_squared(path)
        self.assertIsNotNone(sd)
        self.assertAlmostEqual(sd['s_squared'], 0.7535)
        self.assertAlmostEqual(sd['s_squared_expected'], 0.75)
        self.assertAlmostEqual(sd['s_squared_annihilated'], 0.75)

    def test_parse_s_squared_gaussian_triplet(self):
        """Test parsing the S**2 diagnostic of a Gaussian open-shell triplet"""
        path = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'TSs', 'TS_freq.out')
        sd = parser.parse_s_squared(path)
        self.assertIsNotNone(sd)
        self.assertAlmostEqual(sd['s_squared'], 2.0153)
        self.assertAlmostEqual(sd['s_squared_expected'], 2.0)
        self.assertAlmostEqual(sd['s_squared_annihilated'], 2.0001)

    def test_parse_s_squared_gaussian_closed_shell(self):
        """Test that a restricted Gaussian log, which prints no <S**2>, yields None"""
        path = os.path.join(ARC_TESTING_PATH, 'composite', 'C2H5NO2__C2H5ONO.out')
        self.assertIsNone(parser.parse_s_squared(path))

    def test_parse_neb_ts_failure(self):
        """Test reading why an ORCA NEB-TS run did not finish, phase by phase"""
        cases = {'neb_killed_preopt_reactant.log': 'during the endpoint pre-optimization',
                 'neb_killed_preopt_product.log': 'during the endpoint pre-optimization',
                 'neb_killed_neb_iterations.log': 'during the NEB iterations',
                 'neb_killed_ts_opt.log': 'during the TS optimization',
                 'neb_killed_after_ts_opt.log': 'after the TS optimization',
                 }
        for file_name, phase in cases.items():
            with self.subTest(file_name=file_name):
                cause = parser.parse_neb_ts_failure(os.path.join(ARC_TESTING_PATH, 'neb', 'killed', file_name))
                self.assertTrue(cause.startswith('orca_neb did not finish:'))
                self.assertIn(phase, cause)
        self.assertIsNone(parser.parse_neb_ts_failure(os.path.join(ARC_TESTING_PATH, 'neb', 'killed', 'neb_finished.log')))
        self.assertIsNone(parser.parse_neb_ts_failure(os.path.join(ARC_TESTING_PATH, 'neb', 'neb_res.out')))

    def test_neb_guess_requires_neb_convergence(self):
        """Only the final run's NEB convergence admits an unfinished TS guess."""
        for name, usable in [('neb_killed_preopt_reactant.log', False),
                             ('neb_killed_preopt_product.log', False),
                             ('neb_killed_neb_iterations.log', False),
                             ('neb_killed_ts_opt.log', True),
                             ('neb_killed_after_ts_opt.log', True),
                             ('neb_finished.log', True)]:
            with self.subTest(name=name):
                path = os.path.join(ARC_TESTING_PATH, 'neb', 'killed', name)
                self.assertEqual(parser.parse_neb_ts_failure(path, require_finished=False) is None, usable)

    def test_parse_neb_ts_failure_needs_every_marker(self):
        """Test that normal termination alone, or convergence without it, is not a finished NEB-TS run"""
        with open(os.path.join(ARC_TESTING_PATH, 'neb', 'killed', 'neb_finished.log'), 'r') as f:
            finished = f.read()
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        cases = {'no_neb': ('THE NEB OPTIMIZATION HAS CONVERGED', 'the NEB did not converge'),
                 'no_ts': ('THE TS OPTIMIZATION HAS CONVERGED', 'the TS did not converge'),
                 'no_termination': ('ORCA TERMINATED NORMALLY', 'after the TS optimization'),
                 }
        for name, (marker, phase) in cases.items():
            with self.subTest(name=name):
                path = os.path.join(tmp_dir, f'{name}.log')
                with open(path, 'w') as f:
                    f.write(finished.replace(marker, 'X'))
                cause = parser.parse_neb_ts_failure(path)
                self.assertIn(phase, cause)
                if name in ('no_neb', 'no_ts'):
                    self.assertTrue(cause.startswith('orca_neb did not finish: ORCA terminated normally, but '))
        path = os.path.join(tmp_dir, 'error.log')
        with open(path, 'w') as f:
            f.write(finished.replace('****ORCA TERMINATED NORMALLY****',
                                     'ORCA finished by error termination in SCF gradient'))
        self.assertIn('ORCA finished by error termination in SCF gradient', parser.parse_neb_ts_failure(path))
        path = os.path.join(tmp_dir, 'empty.log')
        open(path, 'w').close()
        self.assertIn('before the NEB calculation started', parser.parse_neb_ts_failure(path))
        with open(os.path.join(ARC_TESTING_PATH, 'neb', 'killed', 'neb_killed_neb_iterations.log'), 'r') as f:
            killed = f.read()
        path = os.path.join(tmp_dir, 'finished_then_killed.log')
        with open(path, 'w') as f:
            f.write(finished + killed)
        self.assertIn('during the NEB iterations', parser.parse_neb_ts_failure(path))
        self.assertIn('during the NEB iterations', parser.parse_neb_ts_failure(path, require_finished=False))
        path = os.path.join(tmp_dir, 'killed_then_finished.log')
        with open(path, 'w') as f:
            f.write(killed + finished)
        self.assertIsNone(parser.parse_neb_ts_failure(path))

    def test_parse_s_squared_orca(self):
        """Test parsing the S**2 diagnostic of an ORCA open-shell doublet"""
        path = os.path.join(ARC_TESTING_PATH, 'neb', 'neb_res.out')
        sd = parser.parse_s_squared(path)
        self.assertIsNotNone(sd)
        self.assertAlmostEqual(sd['s_squared'], 0.762333)
        self.assertAlmostEqual(sd['s_squared_expected'], 0.75)
        self.assertIsNone(sd['s_squared_annihilated'])

    def test_parse_s_squared_orca_takes_the_last_scf_block(self):
        """Test that a multi-image ORCA log yields the final SCF's pair, not an earlier image's"""
        path = os.path.join(ARC_TESTING_PATH, 'neb', 'neb_res.out')
        with open(path, 'r') as f:
            values = [float(line.split(':')[1]) for line in f.readlines()
                      if 'Expectation value of <S**2>' in line]
        self.assertGreater(len(values), 1)
        self.assertNotAlmostEqual(values[0], values[-1])
        self.assertAlmostEqual(parser.parse_s_squared(path)['s_squared'], values[-1])

    def test_parse_s_squared_qchem(self):
        """Test parsing the S**2 diagnostic of a Q-Chem open-shell doublet"""
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'NO3_freq_QChem_fails_on_cclib.out')
        sd = parser.parse_s_squared(path)
        self.assertIsNotNone(sd)
        self.assertAlmostEqual(sd['s_squared'], 0.7572)
        self.assertAlmostEqual(sd['s_squared_expected'], 0.75)
        self.assertIsNone(sd['s_squared_annihilated'])

    def test_parse_s_squared_from_a_non_ess_file(self):
        """Test that a file holding no <S**2> yields None rather than raising"""
        path = os.path.join(ARC_TESTING_PATH, 'mockter.yml')
        self.assertIsNone(parser.parse_s_squared(path))

    def test_parse_s_squared_from_a_stability_log(self):
        """Test that a Stable job's eigenvector spins are not read as the wavefunction's S**2"""
        path = os.path.join(ARC_TESTING_PATH, 'stability', 'stable_unrestricted_doublet_ts.out')
        sd = parser.parse_s_squared(path)
        self.assertIsNotNone(sd)
        self.assertAlmostEqual(sd['s_squared'], 0.7536)
        self.assertAlmostEqual(sd['s_squared_expected'], 0.75)
        self.assertAlmostEqual(sd['s_squared_annihilated'], 0.75)
        with open(path, 'r') as f:
            eigenvector_spins = [float(line.split('<S**2>=')[1])
                                 for line in f.readlines() if 'Eigenvector' in line and '<S**2>=' in line]
        self.assertGreater(len(eigenvector_spins), 1)
        self.assertNotIn(round(sd['s_squared'], 3), [round(spin, 3) for spin in eigenvector_spins])

    def test_parse_s_squared_from_a_restricted_stability_log(self):
        """Test that a restricted Stable log, whose only <S**2>= lines are its roots, yields None"""
        path = os.path.join(ARC_TESTING_PATH, 'stability', 'stable_restricted_singlet_ts.out')
        self.assertIsNone(parser.parse_s_squared(path))
        path = os.path.join(ARC_TESTING_PATH, 'stability', 'rhf_uhf_instability_singlet_ts.out')
        self.assertIsNone(parser.parse_s_squared(path))

    def test_parse_s_squared_is_the_value_before_annihilation(self):
        """Test that the SCF <S**2> is read, not the value after annihilating the first contaminant"""
        path = os.path.join(ARC_TESTING_PATH, 'stability', 'stable_spin_contaminated_doublet_ts.out')
        sd = parser.parse_s_squared(path)
        self.assertIsNotNone(sd)
        with open(path, 'r') as f:
            lines = [line for line in f.readlines() if 'S**2 before annihilation' in line]
        self.assertEqual(len(lines), 1)
        before, after = lines[0].split()[3].rstrip(','), lines[0].split()[-1]
        self.assertAlmostEqual(sd['s_squared'], float(before), places=4)
        self.assertAlmostEqual(sd['s_squared_annihilated'], float(after), places=4)
        self.assertNotAlmostEqual(sd['s_squared'], float(after), places=4)

    def test_parse_s_squared_ignores_the_initial_guess_spin(self):
        """Test that a job that died before its first SCF cycle reports no <S**2> at all"""
        path = os.path.join(ARC_TESTING_PATH, 'spin', 'uhf_died_before_scf_septet.out')
        with open(path, 'r') as f:
            lines = [line for line in f.readlines() if '<Sx>=' in line]
        self.assertEqual(len(lines), 1)
        self.assertIn('Initial guess', lines[0])
        self.assertIn('<S**2>=12.0000', lines[0])
        self.assertIsNone(parser.parse_s_squared(path))

    def test_parse_s_squared_takes_the_first_multiplicity_line(self):
        """Test that a guess=fragment log's ideal value comes from the molecule, not from a fragment"""
        path = os.path.join(ARC_TESTING_PATH, 'spin', 'uhf_fragment_guess_doublet.out')
        with open(path, 'r') as f:
            multiplicities = [int(line.split('Multiplicity =')[1].split()[0])
                              for line in f.readlines() if 'Multiplicity =' in line]
        self.assertEqual(multiplicities, [2, 2, 1])
        sd = parser.parse_s_squared(path)
        self.assertIsNotNone(sd)
        self.assertAlmostEqual(sd['s_squared'], 0.7536)
        self.assertAlmostEqual(sd['s_squared_expected'], 0.75)

    def test_parse_s_squared_from_an_ordinary_unrestricted_freq_log(self):
        """Test that <S**2> is read from a log carrying no stability analysis"""
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'CH3OO_freq_gaussian.out')
        self.assertIsNone(parser.parse_wavefunction_stability(path))
        self.assertAlmostEqual(parser.parse_s_squared(path)['s_squared'], 0.7544, places=4)

    def test_s_squared_expected_from_multiplicity(self):
        """Test the ideal S(S+1) helper"""
        self.assertEqual(parser.s_squared_expected_from_multiplicity(2), 0.75)
        self.assertEqual(parser.s_squared_expected_from_multiplicity(3), 2.0)
        self.assertEqual(parser.s_squared_expected_from_multiplicity(1), 0.0)
        self.assertIsNone(parser.s_squared_expected_from_multiplicity(None))
        self.assertIsNone(parser.s_squared_expected_from_multiplicity(0))

    def test_parse_e_elect(self):
        """Test parsing the electronic energy from a single-point job output file"""
        path = os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -95.744622041865 * E_h_kJmol, delta=1e-6)

        path = os.path.join(ARC_TESTING_PATH, 'composite', 'SO2OO_CBS-QB3.log')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -1833127.0939478774)

        path = os.path.join(ARC_TESTING_PATH, 'sp', 'formaldehyde_sp_terachem_output.out')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -300621.95378630824)

        path = os.path.join(ARC_TESTING_PATH, 'sp', 'formaldehyde_sp_terachem_results.dat')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -300621.95378630824)

        path = os.path.join(ARC_TESTING_PATH, 'sp', 'NCC_xTB.out')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -28229.880775867754)

        path = os.path.join(ARC_TESTING_PATH, 'sp', 'NCC_xTB.out')
        e_elect = parser.parse_e_elect(path)  # not specifying software
        self.assertAlmostEqual(e_elect, -28229.880775867754)

        path = os.path.join(ARC_TESTING_PATH, 'sp', 'output.yml')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -40692.56663699465)

        path = os.path.join(ARC_TESTING_PATH, 'mockter.yml')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, 50)

    def _molpro_variant(self, source: str, change) -> str:
        """Write a copy of the real Molpro log ``source`` whose lines ``change`` maps, and return its path."""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        path = os.path.join(scratch, 'output.out')
        with open(source, 'r') as f:
            lines = f.readlines()
        with open(path, 'w') as f:
            f.writelines(change(lines))
        return path

    def _assert_molpro_energy_and_method(self, path: str, energy_hartree: float, method: str | None) -> None:
        """Assert the Molpro parser takes ``energy_hartree`` from ``path`` with ``method``, as parse_e_elect does."""
        energy, taken = MolproParser(log_file_path=path).parse_e_elect_and_method()
        self.assertEqual(taken, method)
        self.assertAlmostEqual(energy, energy_hartree * E_h_kJmol, places=6)
        self.assertEqual(MolproParser(log_file_path=path).parse_e_elect(), energy)

    def test_parse_e_elect_and_method_names_the_molpro_energy_taken(self):
        """Real logs: the Davidson relaxed-reference MRCI energy of a log whose summary is headed MRCI, CASSCF,
        RHF-SCF, and of one headed MRCI, MULTI, HF-SCF; the plain MRCI energy of a log without a Davidson line; the
        F12a and F12b total energy lines of logs without a closing energy line; the CCSD(T)-F12a or
        RHF-UCCSD(T)-F12a line of a VTZ-F12 log, not its closing line, which holds the F12b value; the unlettered
        RHF-UCCSD(T)-F12 line of the F12a section of a Molpro 2026 VTZ-F12 log; and the RS2C energy without a
        method."""
        cases = (('hydrazine_MRCI+Q_molpro_2022.out', -111.69430030, 'mrci+q'),
                 ('hydrazine_MRCI+Q_molpro_2015.out', -111.70597342, 'mrci+q'),
                 ('hydrazine_MRCI_molpro_2015.out', -111.68048252, 'mrci'),
                 ('ethylene_CCSD(T)-F12b_molpro.out', -78.472682755635, 'ccsd(t)-f12b'),
                 ('ethylene_CCSD(T)-F12a_molpro.out', -78.474353559604, 'ccsd(t)-f12a'),
                 ('mehylamine_CCSD(T).out', -95.744622041865, 'ccsd(t)-f12a'),
                 ('ONHO(T)_sp_CCSD(T).out', -205.400551635345, 'ccsd(t)-f12a'),
                 ('TS_x118_sp_CCSD(T).out', -280.532074216284, 'ccsd(t)-f12a'),
                 ('CH3_UCCSD(T)-F12_molpro_2026.out', -39.778648884742, 'ccsd(t)-f12a'),
                 ('HO2_RS2C_molpro.out', -150.700151809954, None))
        for file_name, energy_hartree, method in cases:
            with self.subTest(file_name=file_name):
                path = os.path.join(ARC_TESTING_PATH, 'sp', file_name)
                self._assert_molpro_energy_and_method(path, energy_hartree, method)
                self.assertEqual(parser.parse_e_elect(path), MolproParser(log_file_path=path).parse_e_elect())

    def test_the_closing_f12_line_is_named_by_the_variant_its_value_equals(self):
        """Synthetic copies of the real methylamine log given a geometry optimization header, so the energy is read
        from the last line up and the closing line is taken. With its basis lines renamed to VQZ-F12 the closing
        line is the F12b energy. With the closing line given the F12a value it is the F12a energy. An F12a line of
        an earlier calculation that holds the closing value is not compared, only the last F12a and F12b lines are.
        With the F12a and F12b lines removed, or with the F12a line given the F12b value, the closing line's variant
        is not stated; so it is not in a hand-edited real log whose closing value matches neither line. Without the
        optimization header, a log whose F12a section has no lettered or unlettered energy line gives no energy and
        no method, since the closing line holds the F12b value."""
        source = os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out')
        closing = -95.737963362222
        optimization = ' PROGRAM * OPT (Geometry optimization)     Authors: F. Eckert and H.-J. Werner\n'
        vqz = self._molpro_variant(source, lambda lines: [optimization] + [
            re.sub('vtz', 'vqz', line, flags=re.IGNORECASE) if 'basis' in line.lower() else line for line in lines])
        self._assert_molpro_energy_and_method(vqz, closing, 'ccsd(t)-f12b')
        as_f12a = self._molpro_variant(source, lambda lines: [optimization] + [
            line.replace('-95.737963362222', '-95.744622041865') if 'CCSD(T)-F12/' in line else line
            for line in lines])
        self._assert_molpro_energy_and_method(as_f12a, -95.744622041865, 'ccsd(t)-f12a')
        earlier = self._molpro_variant(source, lambda lines: [
            optimization, ' !CCSD(T)-F12a total energy           -95.737963362222\n'] + lines)
        self._assert_molpro_energy_and_method(earlier, closing, 'ccsd(t)-f12b')
        without_variants = self._molpro_variant(source, lambda lines: [optimization] + [
            line for line in lines if 'CCSD(T)-F12a' not in line and 'CCSD(T)-F12b' not in line])
        self._assert_molpro_energy_and_method(without_variants, closing, None)
        both = self._molpro_variant(source, lambda lines: [optimization] + [
            ' !CCSD(T)-F12a total energy           -95.737963362222\n' if '!CCSD(T)-F12a total energy' in line
            else line for line in lines])
        self._assert_molpro_energy_and_method(both, closing, None)
        neither = self._molpro_variant(os.path.join(ARC_TESTING_PATH, 'restart', '5_TS1', 'sp_a7003', 'output.out'),
                                       lambda lines: [optimization] + lines)
        self._assert_molpro_energy_and_method(neither, -310.579780947651, None)
        block_closing = self._molpro_variant(source, lambda lines: [
            line for line in lines if 'CCSD(T)-F12a' not in line and 'CCSD(T)-F12b' not in line])
        self.assertEqual(MolproParser(log_file_path=block_closing).parse_e_elect_and_method(), (None, None))
        self.assertIsNone(MolproParser(log_file_path=block_closing).parse_e_elect())

    def test_the_last_block_wins_over_the_closing_line_of_a_hand_edited_log(self):
        """The real restart log whose closing value was hand-edited to match neither variant line is read on the
        RHF-UCCSD(T)-F12a line of its F12a section."""
        path = os.path.join(ARC_TESTING_PATH, 'restart', '5_TS1', 'sp_a7003', 'output.out')
        self._assert_molpro_energy_and_method(path, -316.496194967601, 'ccsd(t)-f12a')

    def test_an_open_shell_f12a_line_is_named_f12a(self):
        """A synthetic copy of the real ONHO(T) log cut before its closing energy line: the VTZ-F12 log is read on
        its RHF-UCCSD(T)-F12a line."""
        source = os.path.join(ARC_TESTING_PATH, 'sp', 'ONHO(T)_sp_CCSD(T).out')

        def cut(lines):
            return lines[:next(index for index, line in enumerate(lines) if 'UCCSD(T)-F12/' in line)]

        self._assert_molpro_energy_and_method(self._molpro_variant(source, cut), -205.400551635345, 'ccsd(t)-f12a')

    def test_an_mrci_f12_log_states_no_method(self):
        """A synthetic copy of the real 2022 MRCI log whose input line requests MRCI-F12 keeps its energy and states
        no method."""
        source = os.path.join(ARC_TESTING_PATH, 'sp', 'hydrazine_MRCI+Q_molpro_2022.out')
        path = self._molpro_variant(source, lambda lines: [
            line.replace('{mrci;', '{mrci-f12;') for line in lines])
        self._assert_molpro_energy_and_method(path, -111.69430030, None)

    def test_parse_e_elect_and_method_states_no_method_the_line_does_not_name(self):
        """A closing energy line of a CCSD method other than CCSD(T)-F12 (real log), and synthetic logs holding only a
        two-space !RHF STATE line or only a Total energy line, give the energy without a method; a log without an
        energy gives neither."""
        self._assert_molpro_energy_and_method(os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out'),
                                              -114.342933637879, None)
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        banner = ' ***  PROGRAM SYSTEM MOLPRO  ***\n'
        for name, text in (('rhf.out', ' !RHF STATE  1.1 Energy             -78.068929700630\n'),
                           ('total.out', ' Total energy:   -78.068929700630\n')):
            with self.subTest(name=name):
                path = os.path.join(scratch, name)
                with open(path, 'w') as f:
                    f.write(banner + text)
                self._assert_molpro_energy_and_method(path, -78.068929700630, None)
        empty = os.path.join(scratch, 'empty.out')
        with open(empty, 'w') as f:
            f.write(banner)
        self.assertEqual(MolproParser(log_file_path=empty).parse_e_elect_and_method(), (None, None))


    def test_parse_e_elect_molpro_ccsd_t_f12(self):
        """Test that the CCSD(T)-F12a energy is parsed for a vdz/vtz basis and the CCSD(T)-F12b energy for vqz"""
        path = os.path.join(ARC_TESTING_PATH, 'sp', 'CH3_UCCSD(T)-F12_molpro_2026.out')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -39.778648884742 * E_h_kJmol, delta=1e-6)

        path = os.path.join(ARC_TESTING_PATH, 'sp', 'ethylene_CCSD(T)-F12b_molpro.out')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -78.472682755635 * E_h_kJmol, delta=1e-6)

    def test_parse_e_elect_molpro_mrci(self):
        """Test that the Davidson-corrected MRCI energy is parsed when present, and the MRCI energy otherwise"""
        path = os.path.join(ARC_TESTING_PATH, 'sp', 'hydrazine_MRCI+Q_molpro_2015.out')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -111.70597342 * E_h_kJmol, delta=1e-6)

        path = os.path.join(ARC_TESTING_PATH, 'sp', 'hydrazine_MRCI_molpro_2015.out')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -111.68048252 * E_h_kJmol, delta=1e-6)

    def test_parse_e_elect_molpro_first_block(self):
        """Test that the energy of the first CCSD(T)-F12 or MRCI block of a Molpro output file is parsed"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        content = read_molpro_sp_fixture('mehylamine_CCSD(T).out')
        second_block = get_molpro_block(content, 'PROGRAM * CCSD')
        second_block = second_block.replace('-95.744622041865', '-95.844622041865')
        second_block = second_block.replace('-95.737963362222', '-95.837963362222')
        path = write_molpro_log(tmp_dir, 'mehylamine_two_blocks.out', content + second_block)
        self.assertAlmostEqual(parser.parse_e_elect(path), -95.744622041865 * E_h_kJmol, delta=1e-6)

        content = read_molpro_sp_fixture('CH3_UCCSD(T)-F12_molpro_2026.out')
        second_block = get_molpro_block(content, 'PROGRAM * CCSD')
        second_block = second_block.replace('-39.778648884742', '-39.878648884742')
        second_block = second_block.replace('-39.775626640916', '-39.875626640916')
        path = write_molpro_log(tmp_dir, 'CH3_two_blocks.out', content + second_block)
        self.assertAlmostEqual(parser.parse_e_elect(path), -39.778648884742 * E_h_kJmol, delta=1e-6)

        content = read_molpro_sp_fixture('hydrazine_MRCI+Q_molpro_2015.out')
        second_block = get_molpro_block(content, 'PROGRAM * CI')
        second_block = second_block.replace('-111.70597342 (Davidson, relaxed reference)',
                                            '-111.80597342 (Davidson, relaxed reference)')
        path = write_molpro_log(tmp_dir, 'hydrazine_two_blocks.out', content + second_block)
        self.assertAlmostEqual(parser.parse_e_elect(path), -111.70597342 * E_h_kJmol, delta=1e-6)

    def test_parse_e_elect_molpro_basis_read_from_top_of_log(self):
        """Test that an unlettered CCSD(T)-F12 log is read as F12a or F12b by the basis named at its top"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        content = read_molpro_sp_fixture('mehylamine_CCSD(T).out')
        second_block = get_molpro_block(content, 'PROGRAM * CCSD')
        second_block = second_block.replace('-95.744622041865', '-95.844622041865')
        second_block = second_block.replace('-95.737963362222', '-95.837963362222')
        second_block = ' SETTING BASIS          =    CC-PVQZ-F12\n\n' + second_block
        path = write_molpro_log(tmp_dir, 'mehylamine_vtz_then_vqz.out', content + second_block)
        self.assertAlmostEqual(parser.parse_e_elect(path), -95.744622041865 * E_h_kJmol, delta=1e-6)
        echo = content.replace(' ccsd(t)-f12;\n', ' ccsd(t)-f12;\n basis=cc-pvqz-f12\n ccsd(t)-f12;\n', 1)
        path = write_molpro_log(tmp_dir, 'mehylamine_vtz_then_vqz_echo.out', echo + second_block)
        self.assertAlmostEqual(parser.parse_e_elect(path), -95.744622041865 * E_h_kJmol, delta=1e-6)

        content = read_molpro_sp_fixture('ethylene_CCSD(T)-F12b_molpro.out')
        second_block = get_molpro_block(content, 'PROGRAM * CCSD')
        second_block = second_block.replace('-78.476059457958', '-78.576059457958')
        second_block = second_block.replace('-78.472682755635', '-78.572682755635')
        second_block = ' SETTING BASIS          =    CC-PVTZ-F12\n\n' + second_block
        path = write_molpro_log(tmp_dir, 'ethylene_vqz_then_vtz.out', content + second_block)
        self.assertAlmostEqual(parser.parse_e_elect(path), -78.472682755635 * E_h_kJmol, delta=1e-6)
        ccsd_command = next(line for line in content.splitlines(keepends=True)
                            if 'ccsd' in line.lower() and 'f12' in line.lower())
        echo = content.replace(ccsd_command, ccsd_command + ' basis=cc-pvtz-f12\n' + ccsd_command, 1)
        path = write_molpro_log(tmp_dir, 'ethylene_vqz_then_vtz_echo.out', echo + second_block)
        self.assertAlmostEqual(parser.parse_e_elect(path), -78.476059457958 * E_h_kJmol, delta=1e-6)

    def test_parse_e_elect_molpro_mrci_first_davidson(self):
        """Test that the first Davidson-corrected MRCI energy is parsed, and else the first MRCI table value"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        davidson = read_molpro_sp_fixture('hydrazine_MRCI+Q_molpro_2015.out')
        plain = read_molpro_sp_fixture('hydrazine_MRCI_molpro_2015.out')
        plain_block = get_molpro_block(plain, 'PROGRAM * CI')
        plain_block = plain_block.replace('-111.680482516555', '-111.780482516555')
        plain_block = plain_block.replace('-111.68048252', '-111.78048252')
        davidson_block = get_molpro_block(davidson, 'PROGRAM * CI')
        davidson_block = davidson_block.replace('-111.70597342 (Davidson, relaxed reference)',
                                                '-111.80597342 (Davidson, relaxed reference)')
        davidson_block = davidson_block.replace('-111.680482516555', '-111.780482516555')
        davidson_block = davidson_block.replace('-111.68048252', '-111.78048252')

        for name, content in [('davidson_then_plain.out', davidson + plain_block),
                              ('davidson_then_plain_no_tables.out', remove_mrci_tables(davidson + plain_block)),
                              ('davidson_then_plain_first_table.out', davidson + remove_mrci_tables(plain_block))]:
            path = write_molpro_log(tmp_dir, name, content)
            self.assertAlmostEqual(parser.parse_e_elect(path), -111.70597342 * E_h_kJmol, delta=1e-6, msg=name)

        for name, content in [('plain_then_davidson.out', plain + davidson_block),
                              ('plain_then_davidson_no_tables.out', remove_mrci_tables(plain + davidson_block))]:
            path = write_molpro_log(tmp_dir, name, content)
            self.assertAlmostEqual(parser.parse_e_elect(path), -111.80597342 * E_h_kJmol, delta=1e-6, msg=name)

        path = write_molpro_log(tmp_dir, 'plain_then_plain.out', plain + plain_block)
        self.assertAlmostEqual(parser.parse_e_elect(path), -111.68048252 * E_h_kJmol, delta=1e-6)

        path = write_molpro_log(tmp_dir, 'plain_no_table.out', remove_mrci_tables(plain))
        self.assertIsNone(parser.parse_e_elect(path))

    def test_parse_e_elect_molpro_unparsable_energy(self):
        """Test that no energy is parsed when the selected F12 or MRCI energy is not a number or is missing"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        for fixture, energy in [('CH3_UCCSD(T)-F12_molpro_2026.out', '-39.778648884742'),
                                ('mehylamine_CCSD(T).out', '-95.744622041865'),
                                ('ethylene_CCSD(T)-F12b_molpro.out', '-78.472682755635'),
                                ('hydrazine_MRCI+Q_molpro_2015.out', '-111.70597342 (Davidson, relaxed')]:
            content = read_molpro_sp_fixture(fixture)
            self.assertEqual(content.count(energy), 1)
            value = energy.split()[0]
            content = content.replace(energy, energy.replace(value, '*' * len(value)))
            path = write_molpro_log(tmp_dir, f'stars_{fixture}', content)
            self.assertIsNone(parser.parse_e_elect(path), msg=fixture)

        content = read_molpro_sp_fixture('CH3_UCCSD(T)-F12_molpro_2026.out')
        f12a_line = ' !RHF-UCCSD(T)-F12 energy             -39.778648884742\n'
        self.assertEqual(content.count(f12a_line), 1)
        path = write_molpro_log(tmp_dir, 'CH3_without_f12a.out', content.replace(f12a_line, ''))
        self.assertIsNone(parser.parse_e_elect(path))

    def test_parse_e_elect_molpro_explicit_variant(self):
        """Test that a CCSD(T)-F12 command naming its variant selects that variant whatever the basis"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        lines = read_molpro_sp_fixture('CH3_UCCSD(T)-F12_molpro_2026.out').splitlines(keepends=True)
        self.assertIn('F12 corrections', lines[452])
        self.assertIn('F12 corrections', lines[465])
        f12b_only = ''.join(lines[:452] + lines[465:]).replace(' uccsd(t)-f12;\n', ' uccsd(t)-f12b;\n', 1)
        path = write_molpro_log(tmp_dir, 'CH3_f12b_vtz.out', f12b_only)
        self.assertAlmostEqual(parser.parse_e_elect(path), -39.775626640916 * E_h_kJmol, delta=1e-6)

        f12a_only = ''.join(lines[:465] + lines[478:]).replace(' uccsd(t)-f12;\n', ' uccsd(t)-f12a;\n', 1)
        f12a_only = f12a_only.replace('basis=cc-pvtz-f12', 'basis=cc-pvqz-f12', 1)
        f12a_only = f12a_only.replace('CC-PVTZ-F12\n', 'CC-PVQZ-F12\n', 1)
        path = write_molpro_log(tmp_dir, 'CH3_f12a_vqz.out', f12a_only)
        self.assertAlmostEqual(parser.parse_e_elect(path), -39.778648884742 * E_h_kJmol, delta=1e-6)

        content = read_molpro_sp_fixture('CH3_UCCSD(T)-F12_molpro_2026.out')
        for command in [' uccsd(t)-f12b;\n', ' hf;uccsd(t)-f12b\n', ' {hf};{uccsd(t)-f12b}\n',
                        ' uccsd(t)-f12b ! F12b only\n']:
            path = write_molpro_log(tmp_dir, 'CH3_both_sections_f12b.out',
                                    content.replace(' uccsd(t)-f12;\n', command, 1))
            self.assertAlmostEqual(parser.parse_e_elect(path), -39.775626640916 * E_h_kJmol, delta=1e-6, msg=command)

        content = read_molpro_sp_fixture('ethylene_CCSD(T)-F12b_molpro.out')
        self.assertEqual(content.count(' ccsd(t)-f12,scale_trip=1\n'), 1)
        path = write_molpro_log(tmp_dir, 'ethylene_both_sections_f12a.out',
                                content.replace(' ccsd(t)-f12,scale_trip=1\n', ' ccsd(t)-f12a,scale_trip=1\n'))
        self.assertAlmostEqual(parser.parse_e_elect(path), -78.476059457958 * E_h_kJmol, delta=1e-6)

        lines = read_molpro_sp_fixture('mehylamine_CCSD(T).out').splitlines(keepends=True)
        self.assertIn('F12a singlet correction', lines[415])
        self.assertIn('Timing summary', lines[447])
        f12c_section = [' F12c corrections for ansatz F12/3C(FIX) added to CCSD energy\n', '\n',
                        '  CCSD-F12c total energy              -95.731776615707\n',
                        ' !CCSD(T)-F12c total energy           -95.747537601621\n', '\n']
        for name, section in [('lettered', f12c_section), ('closing_line_only', list())]:
            content = ''.join(lines[:414] + section + lines[447:])
            content = content.replace(' ccsd(t)-f12;\n', ' ccsd(t)-f12c;\n', 1)
            content = content.replace('CCSD(T)-F12/cc-pVTZ-F12 energy=    -95.737963362222',
                                      'CCSD(T)-F12C/cc-pVTZ-F12 energy=    -95.747537601621')
            path = write_molpro_log(tmp_dir, f'mehylamine_f12c_{name}.out', content)
            self.assertAlmostEqual(parser.parse_e_elect(path), -95.747537601621 * E_h_kJmol, delta=1e-6, msg=name)

    def test_parse_e_elect_molpro_basis_from_later_lines(self):
        """Test that the F12 variant follows the first basis line of the log when the top names none"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        lines = read_molpro_sp_fixture('mehylamine_CCSD(T).out').splitlines(keepends=True)
        self.assertEqual(lines[31], ' basis=cc-pvtz-f12\n')
        self.assertIn('SETTING BASIS', lines[70])
        block = lines[:31] + [' basis={\n', ' default,cc-pvtz-f12\n', ' }\n'] + lines[32:70] + lines[71:]
        path = write_molpro_log(tmp_dir, 'mehylamine_basis_block.out', ''.join(block))
        self.assertAlmostEqual(parser.parse_e_elect(path), -95.744622041865 * E_h_kJmol, delta=1e-6)

        no_basis = [line for line in block if 'basis' not in line.lower() and 'pvtz' not in line.lower()]
        path = write_molpro_log(tmp_dir, 'mehylamine_no_basis.out', ''.join(no_basis))
        self.assertIsNone(parser.parse_e_elect(path))

    def test_parse_e_elect_molpro_lettered_line_after_other_marker(self):
        """Test that a CCSD(T)-F12 energy line carrying the selected letter counts outside its section"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        lines = read_molpro_sp_fixture('mehylamine_CCSD(T).out').splitlines(keepends=True)
        self.assertTrue(lines[431].startswith(' !CCSD(T)-F12a total energy'))
        self.assertIn('added to CCSD(T)-F12a energy', lines[433])
        self.assertTrue(lines[443].startswith('  CCSD[T]-F12b energy'))
        reordered = lines[:431] + lines[432:433] + lines[434:444] + [lines[431]] + lines[444:]
        path = write_molpro_log(tmp_dir, 'mehylamine_f12a_after_f12b_marker.out', ''.join(reordered))
        self.assertAlmostEqual(parser.parse_e_elect(path), -95.744622041865 * E_h_kJmol, delta=1e-6)

    def test_parse_e_elect_molpro_non_finite_energy(self):
        """Test that no energy is parsed when the selected F12 or MRCI energy is NaN or infinite"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        f12 = read_molpro_sp_fixture('CH3_UCCSD(T)-F12_molpro_2026.out')
        davidson = read_molpro_sp_fixture('hydrazine_MRCI+Q_molpro_2015.out')
        plain = read_molpro_sp_fixture('hydrazine_MRCI_molpro_2015.out')
        for token in ['NaN', '-inf', 'Infinity']:
            for name, content in [('f12', f12.replace('-39.778648884742', token)),
                                  ('davidson', davidson.replace('-111.70597342 (Davidson, relaxed',
                                                                f'{token} (Davidson, relaxed')),
                                  ('table', plain.replace('   -111.68048252   -111.36172907',
                                                          f'   {token}   -111.36172907'))]:
                path = write_molpro_log(tmp_dir, f'{name}_{token}.out', content)
                self.assertIsNone(parser.parse_e_elect(path), msg=f'{name} {token}')

    def test_parse_e_elect_molpro_ccsd_with_f12_basis(self):
        """Test that a CCSD job with an F12 basis is not read as a CCSD(T)-F12 job"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        content = read_molpro_sp_fixture('N_CCSD.out')
        content = re.sub('cc-pvdz', 'cc-pVTZ-F12', content, flags=re.IGNORECASE)
        self.assertIn('UCCSD/cc-pVTZ-F12 energy=', content)
        path = write_molpro_log(tmp_dir, 'N_CCSD_f12_basis.out', content)
        self.assertAlmostEqual(parser.parse_e_elect(path), -54.477748721781 * E_h_kJmol, delta=1e-6)

        self.assertEqual(content.count(' uccsd;\n'), 1)
        path = write_molpro_log(tmp_dir, 'N_MP2-F12_then_CCSD_f12_basis.out',
                                content.replace(' uccsd;\n', ' mp2-f12;\n uccsd;\n'))
        self.assertAlmostEqual(parser.parse_e_elect(path), -54.477748721781 * E_h_kJmol, delta=1e-6)

    def test_parse_e_elect_molpro_first_counted_line_decides(self):
        """Test that no energy is parsed when the first counted F12 energy line does not end with a number"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        content = read_molpro_sp_fixture('mehylamine_CCSD(T).out')
        second_block = get_molpro_block(content, 'PROGRAM * CCSD')
        second_block = second_block.replace('-95.744622041865', '-95.844622041865')
        first_block = content.replace('-95.744622041865\n', '-95.744622041865 Hartree\n', 1)
        path = write_molpro_log(tmp_dir, 'mehylamine_unit_then_second_block.out', first_block + second_block)
        self.assertIsNone(parser.parse_e_elect(path))

    def test_parse_e_elect_molpro_optimization(self):
        """Test that the final-geometry energy of a Molpro CCSD(T)-F12 geometry optimization is parsed"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

        with open(os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out'), 'r') as f:
            content = f.read()
        opt_section = (' PROGRAM * OPT (Geometry optimization)     Authors: F. Eckert and H.-J. Werner\n\n'
                       ' ITER.   ENERGY(OLD)    ENERGY(NEW)      DE          GRADMAX\n'
                       '   1   -95.73796336   -95.73796336     0.00000000  0.00010213\n\n'
                       ' END OF GEOMETRY OPTIMIZATION.\n\n')
        closing_line = ' CCSD(T)-F12/cc-pVTZ-F12 energy='
        index = content.index(closing_line)
        path = os.path.join(tmp_dir, 'mehylamine_optg.out')
        with open(path, 'w') as f:
            f.write(content[:index] + opt_section + content[index:])
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -95.737963362222 * E_h_kJmol, delta=1e-6)

    def test_parse_e_elect_molpro_rs2c(self):
        """Test parsing the RS2C energy from a Molpro output file"""
        path = os.path.join(ARC_TESTING_PATH, 'sp', 'HO2_RS2C_molpro.out')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -150.700151809954 * E_h_kJmol, delta=1e-6)

    def test_parse_zpe(self):
        """Test the parse_zpe() function for parsing zero point energies"""
        path1 = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        path2 = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        path3 = os.path.join(ARC_TESTING_PATH, 'freq', 'NO3_freq_QChem_fails_on_cclib.out')
        path4 = os.path.join(ARC_TESTING_PATH, 'composite', 'SO2OO_CBS-QB3.log')
        path5 = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH2+N2H3_xtb.out')
        zpe1, zpe2, zpe3, zpe4, zpe5 = (parser.parse_zpe_correction(path1), parser.parse_zpe_correction(path2),
                                        parser.parse_zpe_correction(path3), parser.parse_zpe_correction(path4),
                                        parser.parse_zpe_correction(path5))
        self.assertAlmostEqual(zpe1, 198.08311200000, 5)
        self.assertAlmostEqual(zpe2, 69.793662734869, 5)
        self.assertAlmostEqual(zpe3, 25.401064000000, 5)
        self.assertAlmostEqual(zpe4, 39.368057626223, 5)
        self.assertAlmostEqual(zpe5, 148.84068306427915, 5)

    def test_parse_1d_scan_energies(self):
        """Test parsing a 1D scan output file"""
        path1 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'sBuOH.out')
        energies, angles = parser.parse_1d_scan_energies(log_file_path=path1)
        expected_energies = np.array([1.57530564e-05, 3.98826556e-01, 1.60839959e+00, 3.49030801e+00,
                                      5.74358812e+00, 8.01124810e+00, 9.87649510e+00, 1.10079306e+01,
                                      1.11473788e+01, 1.02373175e+01, 8.49330826e+00, 6.23697731e+00,
                                      3.89294941e+00, 1.87096796e+00, 5.13009545e-01, 1.86410533e-04,
                                      4.16146979e-01, 1.66269755e+00, 3.59565619e+00, 5.90306099e+00,
                                      8.19668453e+00, 1.00329329e+01, 1.10759678e+01, 1.10923247e+01,
                                      1.00763770e+01, 8.28078980e+00, 6.04456755e+00, 3.77500671e+00,
                                      1.83344694e+00, 5.20014378e-01, 2.21067093e-03, 3.70723206e-01,
                                      1.56091218e+00, 3.44323279e+00, 5.73505787e+00, 8.04497265e+00,
                                      9.93330041e+00, 1.10426686e+01, 1.11168469e+01, 1.01271857e+01,
                                      8.32729265e+00, 6.06336876e+00, 3.76108631e+00, 1.80461632e+00,
                                      4.94715062e-01, 0.00000000e+00], np.float64)
        expected_angles = np.array([0., 8., 16., 24., 32., 40., 48., 56., 64., 72., 80., 88., 96., 104.,
                                    112., 120., 128., 136., 144., 152., 160., 168., 176., 184., 192., 200., 208., 216.,
                                    224., 232., 240., 248., 256., 264., 272., 280., 288., 296., 304., 312., 320., 328.,
                                    336., 344., 352., 360.], np.float64)
        np.testing.assert_almost_equal(energies, expected_energies)
        np.testing.assert_almost_equal(angles, expected_angles, 3)

        path2 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'scan_1d_curvilinear_error.out')
        energies_2, angles_2 = parser.parse_1d_scan_energies(log_file_path=path2)

        self.assertEqual(energies_2, [0.])
        self.assertEqual(angles_2, [0.])

        path3 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'xtb_1', 'output.out')
        energies_3, angles_3 = parser.parse_1d_scan_energies(log_file_path=path3)
        self.assertEqual(energies_3, [0.0, 0.8745195004994457, 1.9753079792717472, 3.4582150438800454, 5.22173872149142,
                                      7.077549351361085, 8.399645758847328, 8.289929721409862, 6.795009696419584,
                                      4.870396531005099, 3.0985762404634443, 1.6695971979715978, 0.670532179185102,
                                      0.11805329309936496, 0.017055424064892577, 0.37808534583018627,
                                      1.1885755583571154, 2.435098027865024, 4.0484503027000756, 5.945599311191472,
                                      7.739232228941546, 8.563762203546503, 7.732003073266242, 5.93749758647391,
                                      4.0434597215135, 2.4158601021044888, 1.1742906770159607, 0.3707172907234053,
                                      0.018443420693074586, 0.12250621397106443, 0.6827383920935972, 1.691525079371786,
                                      3.1014377646242792, 4.879968204695615, 6.803885147997789, 8.291454078615061,
                                      8.397974544321187, 7.071194090611243, 5.214457982623571, 3.4362612986915337,
                                      1.958199294316728, 0.8766536693692615, 0.22504856466548517,
                                      0.0004629911018128041])
        # Length-matched: 44 energies -> 44 angles (step = 360/(n+1) = 8 deg)
        self.assertEqual(len(angles_3), len(energies_3))
        self.assertEqual(angles_3, [0.0, 8.0, 16.0, 24.0, 32.0, 40.0, 48.0, 56.0, 64.0, 72.0, 80.0, 88.0, 96.0,
                                    104.0, 112.0, 120.0, 128.0, 136.0, 144.0, 152.0, 160.0, 168.0, 176.0, 184.0, 192.0,
                                    200.0, 208.0, 216.0, 224.0, 232.0, 240.0, 248.0, 256.0, 264.0, 272.0, 280.0, 288.0,
                                    296.0, 304.0, 312.0, 320.0, 328.0, 336.0, 344.0])
        
        # Orca reports the surface on its own -180..180 dihedral origin in absolute
        # Hartree; the adapter must publish the ARC-wide convention instead:
        # kJ/mol relative to the scan minimum, on a displacement-from-first-point
        # angle axis. The absolute Hartree values remain reachable through
        # parse_1d_scan_energies_hartree.
        path_4 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'orca', 'cc.txt')
        energies_4, angles_4 = parser.parse_1d_scan_energies(log_file_path=path_4)
        self.assertEqual(len(energies_4), 45)
        self.assertEqual(len(angles_4), 45)
        self.assertAlmostEqual(min(energies_4), 0.0, places=10)
        self.assertAlmostEqual(max(energies_4), 47.5363, places=3)
        self.assertAlmostEqual(angles_4[0], 0.0, places=10)
        self.assertAlmostEqual(angles_4[1], 8.18181818, places=6)
        self.assertAlmostEqual(angles_4[-1], 360.0, places=6)
        self.assertEqual(angles_4, sorted(angles_4))

        abs_energies_4, abs_angles_4 = parser.parse_1d_scan_energies_hartree(log_file_path=path_4)
        self.assertEqual(len(abs_energies_4), 45)
        self.assertAlmostEqual(min(abs_energies_4), -205.45224799, places=6)
        self.assertAlmostEqual(max(abs_energies_4), -205.43414239, places=6)
        self.assertEqual(abs_angles_4, angles_4)
        # The two views must agree: E_rel = (E_abs - min(E_abs)) * E_h_kJmol.
        lowest_4 = min(abs_energies_4)
        for absolute, relative in zip(abs_energies_4, energies_4):
            self.assertAlmostEqual((absolute - lowest_4) * E_h_kJmol, relative, places=6)

        path_5 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'orca', 'dft.txt')
        energies_5, angles_5 = parser.parse_1d_scan_energies(log_file_path=path_5)
        self.assertEqual(len(energies_5), 40)
        self.assertEqual(len(angles_5), 40)
        self.assertAlmostEqual(min(energies_5), 0.0, places=10)
        self.assertAlmostEqual(max(energies_5), 204.8064, places=3)
        self.assertAlmostEqual(angles_5[0], 0.0, places=10)
        self.assertAlmostEqual(angles_5[-1], 360.0, places=6)

    @staticmethod
    def rewrite_qchem_scan(path: str, drop_values: tuple = (), grid: str | None = None,
                           start_at: float | None = None, relabel: dict | None = None,
                           shift_energy: dict | None = None) -> list[str]:
        """
        Rewrite the lines of a Q-Chem scan output: drop the scan points with the given values, replace the grid of
        the echoed ``$scan`` line, start from the geometry of the scan point at ``start_at`` degrees by replacing the
        echoed ``$molecule`` with it, and relabel scan point values.
        """
        with open(path) as f:
            lines = f.read().splitlines()
        ends = [i for i, line in enumerate(lines) if line.startswith('PES scan, value:')]
        chunks, previous = list(), min(i for i, line in enumerate(lines) if line.startswith('Z-matrix') or
                                       'OPTIMIZATION CONVERGED' in line) - 2
        head = lines[:previous]
        for end in ends:
            chunks.append(lines[previous:end + 1])
            previous = end + 1
        tail = lines[previous:]
        kept = list()
        for chunk in chunks:
            value = float(chunk[-1].split()[3])
            if value in drop_values:
                continue
            if relabel and value in relabel:
                chunk = chunk[:-1] + [chunk[-1].replace(f'{value:.4f}', f'{relabel[value]:.4f}')]
            if shift_energy and value in shift_energy:
                tokens = chunk[-1].split()
                energy = float(tokens[5]) + shift_energy[value]
                chunk = chunk[:-1] + [f'PES scan, value: {value:9.4f} energy: {energy:.10f}']
            kept.append(chunk)
        if grid is not None:
            head = [f'tors 4 1 2 3 {grid}' if line.startswith('tors ') else line for line in head]
        if start_at is not None:
            chunk = next(chunk for chunk in chunks if float(chunk[-1].split()[3]) == start_at)
            block = next(i for i, line in enumerate(chunk) if 'Coordinates (Angstroms)' in line)
            rows = [line.split() for line in chunk[block + 2:block + 8]]
            first = next(i for i, line in enumerate(head) if line.strip() == '$molecule')
            head[first + 2:first + 8] = [f'{row[1]} {row[2]} {row[3]} {row[4]}' for row in rows]
        return head + [line for chunk in kept for line in chunk] + tail

    def test_parse_1d_scan_energies_qchem(self):
        """Test the contract of a Q-Chem 1D scan: kJ/mol relative to the minimum, angles as the displacement from the
        first point, and the full rotation that is closed by its last point"""
        path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'QChem_methanol', 'scan_nosym.out')
        energies, angles = parser.parse_1d_scan_energies(log_file_path=path)
        self.assertEqual(angles, [30.0 * i for i in range(13)])
        self.assertEqual(len(energies), 13)
        self.assertAlmostEqual(min(energies), 0.0, places=10)
        self.assertAlmostEqual(energies[0], 0.0, places=10)
        self.assertAlmostEqual(energies[6], (-115.6290350045 + 115.6311991954) * E_h_kJmol, places=6)
        self.assertEqual(energies[-1], energies[0])
        absolute, absolute_angles = parser.parse_1d_scan_energies_hartree(log_file_path=path)
        self.assertEqual(absolute_angles, angles)
        self.assertAlmostEqual(absolute[0], -115.6311991954, places=10)
        self.assertEqual(absolute[-1], absolute[0])
        coords = parser.parse_1d_scan_coords(log_file_path=path)
        self.assertEqual(len(coords), 13)
        self.assertEqual(coords[0]['symbols'], ('C', 'O', 'H', 'H', 'H', 'H'))

    def test_the_qchem_scan_starts_at_the_grid_point_nearest_to_its_starting_geometry(self):
        """Test that the scan is rotated to start at the grid point nearest to the dihedral of the starting
        geometry, and that the first point is repeated at the end"""
        path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'QChem_methanol', 'scan_nosym.out')
        reference, _ = parser.parse_1d_scan_energies_hartree(log_file_path=path)
        by_value = {30.0 * i - 180.0: reference[i] for i in range(13)}
        tmp = tempfile.mkdtemp(prefix='arc_test_qchem_scan_')
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        scan_path = os.path.join(tmp, 'scan.out')
        with open(scan_path, 'w') as f:
            f.write('\n'.join(self.rewrite_qchem_scan(path, start_at=-90.0)) + '\n')
        absolute, angles = parser.parse_1d_scan_energies_hartree(log_file_path=scan_path)
        self.assertEqual(angles, [30.0 * i for i in range(13)])
        expected_values = [-90.0 + 30.0 * i for i in range(12)]
        expected_values = [value - 360.0 if value > 150.0 else value for value in expected_values]
        self.assertEqual(absolute, [by_value[value] for value in expected_values] + [by_value[-90.0]])
        energies, _ = parser.parse_1d_scan_energies(log_file_path=scan_path)
        self.assertAlmostEqual(energies[0], (by_value[-90.0] - min(reference)) * E_h_kJmol, places=6)
        coords = parser.parse_1d_scan_coords(log_file_path=scan_path)
        self.assertEqual(len(coords), len(energies))
        self.assertEqual(coords[0], coords[-1])
        scan = QChemParser(scan_path)._read_scan_points()
        for dihedral, nearest in ((-80.0, -90.0), (-76.0, -90.0), (-74.0, -60.0), (179.0, 180.0 - 360.0),
                                  (-179.0, -180.0), (175.0, -180.0)):
            with self.subTest(dihedral=dihedral):
                with unittest.mock.patch.object(QChemParser, '_read_scan_points',
                                                return_value={**scan, 'd0': dihedral}):
                    absolute, _ = parser.parse_1d_scan_energies_hartree(log_file_path=scan_path)
                self.assertEqual(absolute[0], by_value[nearest if nearest >= -180.0 else nearest + 360.0])
                self.assertEqual(absolute[0], absolute[-1])

    def test_the_energies_of_the_qchem_scan_ends_are_a_computed_pair(self):
        """Test that the energies of the two ends of the grid, which are separate computations of one dihedral, are
        returned as they are and are what the start and end consistency check of a scan reads, so that a pair that
        disagrees invalidates the rotor, as the first and last point of a Gaussian scan do"""
        path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'QChem_methanol', 'scan_nosym.out')
        first, last = parser.parse_1d_scan_end_energies(log_file_path=path)
        self.assertAlmostEqual(first, 0.0, places=10)
        self.assertAlmostEqual(last, (-115.6311952164 + 115.6311991954) * E_h_kJmol, places=6)
        energies, _ = parser.parse_1d_scan_energies(log_file_path=path)
        reason = scan_quality_check(label='CH3OH', pivots=[1, 2], energies=energies, log_file=path)[1]
        self.assertNotIn('initial and final', reason)
        tmp = tempfile.mkdtemp(prefix='arc_test_qchem_scan_')
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        scan_path = os.path.join(tmp, 'scan.out')
        for start_at in (-180.0, -90.0, 60.0):
            with self.subTest(start_at=start_at):
                with open(scan_path, 'w') as f:
                    f.write('\n'.join(self.rewrite_qchem_scan(path, start_at=start_at, shift_energy={180.0: 0.003}))
                            + '\n')
                first, last = parser.parse_1d_scan_end_energies(log_file_path=scan_path)
                self.assertAlmostEqual(last - first, 0.003 * E_h_kJmol + (-115.6311952164 + 115.6311991954) * E_h_kJmol,
                                       places=6)
                energies, _ = parser.parse_1d_scan_energies(log_file_path=scan_path)
                self.assertEqual(energies[0], energies[-1])
                invalidate, reason, _, actions = scan_quality_check(label='CH3OH', pivots=[1, 2], energies=energies,
                                                                    log_file=scan_path)
                self.assertTrue(invalidate)
                self.assertIn('initial and final points are inconsistent', reason)
                self.assertEqual(actions, {'inc_res': None, 'freeze': 'all'})

    def test_an_incomplete_or_mislabeled_qchem_scan_is_not_parsed(self):
        """Test that a scan that stopped at its second point (the symmetric molecule without SYM_IGNORE), a scan
        that lacks a point, and a scan whose point is not at the value it reports, return None and not a short list"""
        scans = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'QChem_methanol')
        path = os.path.join(scans, 'scan_sym.out')
        self.assertEqual(parser.parse_1d_scan_energies(log_file_path=path), (None, None))
        self.assertEqual(parser.parse_1d_scan_energies_hartree(log_file_path=path), (None, None))
        self.assertIsNone(parser.parse_1d_scan_coords(log_file_path=path))
        tmp = tempfile.mkdtemp(prefix='arc_test_qchem_scan_')
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        scan_path = os.path.join(tmp, 'scan.out')
        path = os.path.join(scans, 'scan_nosym.out')
        for name, kwargs in (('a lacking point', {'drop_values': (60.0,)}),
                             ('a mislabeled point', {'relabel': {-150.0: -120.0}}),
                             ('a mislabeled point of the wrong turn', {'relabel': {60.0: -60.0}})):
            with self.subTest(name=name):
                with open(scan_path, 'w') as f:
                    f.write('\n'.join(self.rewrite_qchem_scan(path, **kwargs)) + '\n')
                self.assertEqual(parser.parse_1d_scan_energies(log_file_path=scan_path), (None, None))
                self.assertIsNone(parser.parse_1d_scan_coords(log_file_path=scan_path))

    def test_the_qchem_scan_of_the_symmetric_methyl_rotor(self):
        """Test that the rotor analysis of the scan is the one of a three-fold symmetric methyl rotor with a barrier
        of 1.36 kcal/mol, whose first point is the lowest one, so that it does not ask for another conformer"""
        path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'QChem_methanol', 'scan_nosym.out')
        energies, _ = parser.parse_1d_scan_energies(log_file_path=path)
        symmetry, barrier = determine_rotor_symmetry(label='CH3OH', pivots=[1, 2], rotor_path=path)[:2]
        self.assertEqual(symmetry, 3)
        self.assertAlmostEqual(barrier / 4.184, 1.36, places=2)
        self.assertEqual(energies.index(min(energies)), 0)
        invalidate, reason, _, actions = scan_quality_check(label='CH3OH', pivots=[1, 2], energies=energies,
                                                            log_file=path)
        self.assertNotIn('change conformer', actions)
        self.assertNotIn('Another conformer', reason)

    def test_a_qchem_scan_that_ran_as_a_chain_of_constrained_optimizations(self):
        """Test that the points of a real chain of two constrained optimizations of butane, which also froze the
        torsion 7-1-2-3 and the bond 1-2, are read with their dihedrals, energies and converged geometries, at which
        the frozen coordinates held, and that two points that are not a full rotation are not parsed as a scan"""
        scan = QChemParser(QCHEM_CHAIN_SCAN)._read_scan_points()
        self.assertEqual(scan['torsion'], [1, 2, 3, 4])
        self.assertEqual(scan['values'], [-120.0, -60.0])
        self.assertEqual((scan['start'], scan['end'], scan['step']), (-120.0, -60.0, 60.0))
        self.assertEqual(scan['energies'], [-158.447564452255, -158.451347097916])
        self.assertAlmostEqual(abs(scan['d0']), 180.0, places=2)
        self.assertEqual(len(scan['xyzs']), 2)
        for value, xyz in zip(scan['values'], scan['xyzs']):
            self.assertEqual(len(xyz['symbols']), 14)
            self.assertAlmostEqual(calculate_dihedral_angle(xyz, [1, 2, 3, 4], index=1), value % 360, places=3)
            self.assertAlmostEqual(calculate_dihedral_angle(xyz, [7, 1, 2, 3], index=1), 150.0, places=3)
            self.assertAlmostEqual(calculate_distance(xyz, [1, 2], index=1), 1.6, places=5)
        self.assertEqual(scan['xyzs'][0]['coords'][0], (-1.4716019958, -0.1092616988, 0.5384171425))
        self.assertEqual(parser.parse_1d_scan_energies(log_file_path=QCHEM_CHAIN_SCAN), (None, None))
        self.assertIsNone(parser.parse_1d_scan_coords(log_file_path=QCHEM_CHAIN_SCAN))

    def test_an_incomplete_qchem_chain_scan_is_not_parsed(self):
        """Test that a chain cut before its last job converged, and a chain whose first optimization failed and that
        Q-Chem ran on, are not read, with a warning, and not as a shorter scan"""
        tmp = tempfile.mkdtemp(prefix='arc_test_qchem_chain_')
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        scan_path = os.path.join(tmp, 'chain.out')
        for name, cut in qchem_chain_failures(QCHEM_CHAIN_SCAN).items():
            with self.subTest(name=name):
                with open(scan_path, 'w') as f:
                    f.writelines(cut)
                with self.assertLogs('arc', level='WARNING') as logs:
                    self.assertIsNone(QChemParser(scan_path)._read_scan_points())
                self.assertIn('converged points of its 2 points', '\n'.join(logs.output))

    def test_a_qchem_chain_of_another_torsion_is_not_parsed(self):
        """Test that a chain whose jobs constrain different torsions, or whose grid is not of one positive step, is not
        read as a scan"""
        with open(QCHEM_CHAIN_SCAN) as f:
            lines = f.readlines()
        second = [i for i, line in enumerate(lines) if line.startswith('tors 1 2 3 4 -60.00')]
        self.assertEqual(len(second), 1)
        tmp = tempfile.mkdtemp(prefix='arc_test_qchem_chain_')
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        scan_path = os.path.join(tmp, 'chain.out')
        for name, replacement, message in (('another torsion', 'tors 4 3 2 1 -60.00\n', 'not a constrained'),
                                           ('a decreasing grid', 'tors 1 2 3 4 -180.00\n', 'not a grid')):
            with self.subTest(name=name):
                with open(scan_path, 'w') as f:
                    f.writelines(lines[:second[0]] + [replacement] + lines[second[0] + 1:])
                with self.assertLogs('arc', level='WARNING') as logs:
                    self.assertIsNone(QChemParser(scan_path)._read_scan_points())
                self.assertIn(message, '\n'.join(logs.output))

    def test_a_qchem_chain_scan_parses_as_the_pes_scan_of_the_same_points(self):
        """Test that the points of a pes_scan job, written as a chain of constrained optimizations, parse to the same
        scan: the energies, angles, geometries and end energies, rotated to start at the grid point nearest to the
        starting geometry, and the same rotor analysis"""
        path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'QChem_methanol', 'scan_nosym.out')
        tmp = tempfile.mkdtemp(prefix='arc_test_qchem_chain_')
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        pes_path, chain_path = os.path.join(tmp, 'pes_scan.out'), os.path.join(tmp, 'chain.out')
        for start_at in (None, -90.0):
            with self.subTest(start_at=start_at):
                pes_lines = self.rewrite_qchem_scan(path, start_at=start_at)
                with open(pes_path, 'w') as f:
                    f.write('\n'.join(pes_lines) + '\n')
                with open(chain_path, 'w') as f:
                    f.write('\n'.join(qchem_scan_as_chain(pes_lines)) + '\n')
                for function in (parser.parse_1d_scan_energies, parser.parse_1d_scan_energies_hartree,
                                 parser.parse_1d_scan_coords, parser.parse_1d_scan_end_energies):
                    expected = function(log_file_path=pes_path)
                    self.assertIsNotNone(expected)
                    self.assertEqual(function(log_file_path=chain_path), expected)
                self.assertEqual(determine_rotor_symmetry(label='CH3OH', pivots=[1, 2], rotor_path=chain_path),
                                 determine_rotor_symmetry(label='CH3OH', pivots=[1, 2], rotor_path=pes_path))

    def test_parse_1d_scan_energies_gaussian_scan_direction(self):
        """Test that Gaussian 1D scan angles stay monotonic and keep the scan direction"""
        forward_wrapping_path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'H2O2.out')
        energies, angles = parser.parse_1d_scan_energies(log_file_path=forward_wrapping_path)
        self.assertEqual(len(angles), len(energies))
        self.assertEqual(len(angles), 37)
        np.testing.assert_almost_equal(angles, np.arange(0.0, 360.1, 10.0), 3)
        self.assertGreater(min(np.diff(angles)), 0)

        reverse_path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'H2O2_reverse_scan.out')
        energies_rev, angles_rev = parser.parse_1d_scan_energies(log_file_path=reverse_path)
        self.assertEqual(len(angles_rev), len(energies_rev))
        self.assertEqual(len(angles_rev), 37)
        np.testing.assert_almost_equal(angles_rev, np.arange(0.0, -360.1, -10.0), 3)
        self.assertLess(max(np.diff(angles_rev)), 0)
        self.assertAlmostEqual(angles_rev[-1], -360.0, 3)

        two_point_path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'H2O2_two_point_scan.out')
        energies_2, angles_2 = parser.parse_1d_scan_energies(log_file_path=two_point_path)
        self.assertEqual(len(angles_2), 2)
        np.testing.assert_almost_equal(angles_2, [0.0, 10.0], 3)

        short_forward_path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'TS_errored.out')
        energies_3, angles_3 = parser.parse_1d_scan_energies(log_file_path=short_forward_path)
        self.assertEqual(len(angles_3), 3)
        np.testing.assert_almost_equal(angles_3, [0.0, 30.0, 60.0], 3)

        non_uniform_path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'l103_err.out')
        energies_4, angles_4 = parser.parse_1d_scan_energies(log_file_path=non_uniform_path)
        self.assertEqual(len(angles_4), len(energies_4))
        np.testing.assert_almost_equal(angles_4, [0.0, 24.0, 32.0, 40.0], 3)
        self.assertGreater(min(np.diff(angles_4)), 0)

    def test_parse_nd_scan_energies(self):
        """Test parsing an ND scan output file"""
        path1 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'scan_2D_relaxed_OCdOO.log')
        results = parser.parse_nd_scan_energies(log_file_path=path1)
        self.assertEqual(results['directed_scan_type'], 'ess_gaussian')
        self.assertEqual(results['scans'], [(4, 1, 2, 5), (4, 1, 3, 6)])
        self.assertEqual(len(list(results.keys())), 3)
        self.assertEqual(len(list(results['directed_scan'].keys())), 36 * 36 + 1)  # 1297
        self.assertAlmostEqual(results['directed_scan']['170.00', '40.00']['energy'], 26.09747088)

        path2 = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'scan_2D_N3H5.out')
        results = parser.parse_nd_scan_energies(log_file_path=path2)
        self.assertEqual(results['directed_scan_type'], 'ess_gaussian')
        self.assertEqual(results['scans'], [(1, 2, 3, 7), (4, 1, 2, 3)])
        self.assertEqual(len(list(results.keys())), 3)
        self.assertEqual(len(list(results['directed_scan'].keys())), 45 * 45)  # 2025
        self.assertAlmostEqual(results['directed_scan']['-38.33', '-65.67']['energy'], 27.01639591)

    def test_parse_dipole_moment(self):
        """Test parsing the dipole moment from an opt job output file"""
        path1 = os.path.join(ARC_TESTING_PATH, 'composite', 'SO2OO_CBS-QB3.log')
        dm1 = parser.parse_dipole_moment(path1)
        self.assertEqual(dm1, 0.63)

        path2 = os.path.join(ARC_TESTING_PATH, 'N2H4_opt_QChem.out')
        dm2 = parser.parse_dipole_moment(path2)
        self.assertEqual(dm2, 2.0664)

        path3 = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        dm3 = parser.parse_dipole_moment(path3)
        self.assertAlmostEqual(dm3, 2.8840, 4)

        path4 = os.path.join(ARC_TESTING_PATH, 'orca_example_opt.log')
        dm4 = parser.parse_dipole_moment(path4)
        self.assertEqual(dm4, 2.11328)

        path5 = os.path.join(ARC_TESTING_PATH, 'xyz', 'ethane_minimize_terachem_output.out')
        dm5 = parser.parse_dipole_moment(path5)
        self.assertAlmostEqual(dm5, 0.000179036, 4)

    def test_parse_polarizability(self):
        """Test parsing the polarizability moment from a freq job output file"""
        path1 = os.path.join(ARC_TESTING_PATH, 'composite', 'SO2OO_CBS-QB3.log')
        polar1 = parser.parse_polarizability(path1)
        self.assertAlmostEqual(polar1, 3.99506, 4)

    def test_process_conformers_file(self):
        """Test processing ARC conformer files"""
        path1 = os.path.join(ARC_TESTING_PATH, 'xyz', 'conformers_before_optimization.txt')
        path2 = os.path.join(ARC_TESTING_PATH, 'xyz', 'conformers_after_optimization.txt')
        path3 = os.path.join(ARC_TESTING_PATH, 'xyz', 'conformers_file.txt')

        xyzs, energies = parser.process_conformers_file(path1)
        self.assertEqual(len(xyzs), 3)
        self.assertEqual(len(energies), 3)
        self.assertTrue(all([e is None for e in energies]))

        spc1 = ARCSpecies(label='tst1', xyz=xyzs[0])
        self.assertEqual(len(spc1.conformers), 1)

        xyzs, energies = parser.process_conformers_file(path2)
        self.assertEqual(len(xyzs), 3)
        self.assertEqual(len(energies), 3)
        self.assertEqual(energies, [0.0, 10.271, 10.288])

        spc2 = ARCSpecies(label='tst2', xyz=xyzs[:2])
        self.assertEqual(len(spc2.conformers), 2)
        self.assertEqual(len(spc2.conformer_energies), 2)

        xyzs, energies = parser.process_conformers_file(path3)
        self.assertEqual(len(xyzs), 4)
        self.assertEqual(len(energies), 4)
        self.assertEqual(energies, [0.0, 0.005, None, 0.005])

        spc3 = ARCSpecies(label='tst3', xyz=xyzs)
        self.assertEqual(len(spc3.conformers), 4)
        self.assertEqual(len(spc3.conformer_energies), 4)

        spc4 = ARCSpecies(label='tst4', xyz=path1)
        self.assertEqual(len(spc4.conformers), 3)
        self.assertTrue(all([e is None for e in spc4.conformer_energies]))
        spc5 = ARCSpecies(label='tst5', xyz=path2)
        self.assertEqual(len(spc5.conformers), 3)
        self.assertTrue(all([e is not None for e in spc5.conformer_energies]))
        spc6 = ARCSpecies(label='tst6', xyz=path3)
        self.assertEqual(len(spc6.conformers), 4)

    def test_parse_str_blocks(self):
        """Test parsing str blocks"""
        path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'H2O2.out')
        str_blks = parser.parse_str_blocks(
            path, 'Initial Parameters', '--------', regex=False, tail_count=3)
        desire_str_lists = [
            '                           !    Initial Parameters    !\n',
            '                           ! (Angstroms and Degrees)  !\n',
            ' --------------------------                            --------------------------\n',
            ' ! Name  Definition              Value          Derivative Info.                !\n',
            ' --------------------------------------------------------------------------------\n',
            ' ! R1    R(1,2)                  1.4252         calculate D2E/DX2 analytically  !\n',
            ' ! R2    R(1,3)                  0.9628         calculate D2E/DX2 analytically  !\n',
            ' ! R3    R(2,4)                  0.9628         calculate D2E/DX2 analytically  !\n',
            ' ! A1    A(2,1,3)              101.2687         calculate D2E/DX2 analytically  !\n',
            ' ! A2    A(1,2,4)              101.2687         calculate D2E/DX2 analytically  !\n',
            ' ! D1    D(3,1,2,4)            118.8736         Scan                            !\n',
            ' --------------------------------------------------------------------------------\n']
        self.assertEqual(len(str_blks), 1)
        self.assertEqual(str_blks[0], desire_str_lists)

    def test_parse_scan_args(self):
        """Test parsing scan arguments"""
        path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'CH2OOH.out')
        scan_args = parser.parse_scan_args(path)
        self.assertEqual(scan_args['scan'], [4, 1, 2, 3])
        self.assertEqual(scan_args['freeze'], [[1, 2, 3, 6], [2, 3]])
        self.assertEqual(scan_args['step'], 90)
        self.assertEqual(scan_args['step_size'], 4.0)
        self.assertEqual(scan_args['n_atom'], 6)

    def test_parse_conformers(self):
        """Test parsing internal coordinates of all intermediate conformers in a scan job"""
        path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'H2O2.out')
        scan_conformers = parser.parse_scan_conformers(path)
        expected_labels = ['R1', 'R2', 'R3', 'A1', 'A2', 'D1']
        expected_types = ['R', 'R', 'R', 'A', 'A', 'D']
        expected_atoms = [[1, 2], [1, 3], [2, 4], [2, 1, 3], [1, 2, 4], [3, 1, 2, 4]]
        expected_redundant = [False] * 6
        expected_scan = [False] * 5 + [True]
        expected_conf_0 = [1.4535, 0.9674, 0.9674, 100.563, 100.563, 118.8736]
        expected_conf_18 = [1.4512, 0.9688, 0.9688, 103.2599, 103.2599, -61.1264]
        expected_conf_36 = [1.4536, 0.9673, 0.9673, 100.5586, 100.5586, 118.8736]
        self.assertEqual(expected_labels, scan_conformers.index.to_list())
        self.assertEqual(expected_types, scan_conformers.type.to_list())
        self.assertEqual(expected_atoms, scan_conformers.atoms.to_list())
        self.assertEqual(expected_redundant, scan_conformers.redundant.to_list())
        self.assertEqual(expected_scan, scan_conformers.scan.to_list())
        self.assertEqual((6, 41), scan_conformers.shape)
        self.assertEqual(expected_conf_0, scan_conformers['conformer_0'].to_list())
        self.assertEqual(expected_conf_18, scan_conformers['conformer_18'].to_list())
        self.assertEqual(expected_conf_36, scan_conformers['conformer_36'].to_list())

    def test_parse_ic_info(self):
        """Test parsing internal coordinates information"""
        path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'CH2OOH.out')
        ic_info = parse_ic_info(path)
        expected_labels = ['R1', 'R2', 'R3', 'R4', 'R5', 'A1', 'A2',
                           'A3', 'A4', 'A5', 'D1', 'D2', 'D3', 'D4']
        expected_types = ['R', 'R', 'R', 'R', 'R', 'A',
                          'A', 'A', 'A', 'A', 'D', 'D', 'D', 'D']
        expected_atoms = [[1, 2], [1, 4], [1, 5], [2, 3], [3, 6], [2, 1, 4],
                          [2, 1, 5], [4, 1, 5], [1, 2, 3], [2, 3, 6], [4, 1, 2, 3],
                          [5, 1, 2, 3], [2, 1, 4, 5], [1, 2, 3, 6]]
        expected_redundant = [False] * 14
        expected_scan = [False, False, False, False, False, False, False,
                         False, False, False, True, True, False, False]
        self.assertEqual(expected_labels, ic_info.index.to_list())
        self.assertEqual(expected_types, ic_info.type.to_list())
        self.assertEqual(expected_atoms, ic_info.atoms.to_list())
        self.assertEqual(expected_redundant, ic_info.redundant.to_list())
        self.assertEqual(expected_scan, ic_info.scan.to_list())

    def test_parse_ic_values(self):
        """Test parsing internal coordinate values"""
        ic_blk = [
            ' ! R1    R(1,2)                  1.4535         -DE/DX =    0.0                 !\n',
            ' ! R2    R(1,3)                  0.9674         -DE/DX =    0.0                 !\n',
            ' ! R3    R(2,4)                  0.9674         -DE/DX =    0.0                 !\n',
            ' ! A1    A(2,1,3)              100.563          -DE/DX =    0.0                 !\n',
            ' ! A2    A(1,2,4)              100.563          -DE/DX =    0.0                 !\n',
            ' ! D1    D(3,1,2,4)            118.8736         -DE/DX =    0.0003              !\n']
        software = 'gaussian'
        ic_values = parse_ic_values(ic_blk)
        expected_labels = ['R1', 'R2', 'R3', 'A1', 'A2', 'D1']
        expected_values = [1.4535, 0.9674, 0.9674, 100.563, 100.563, 118.8736]
        self.assertEqual(expected_labels, ic_values.index.to_list())
        self.assertEqual(expected_values, ic_values.value.to_list())

    def test_parse_active_space(self):
        """Test parsing active space information"""
        path = os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out')
        active = parser.parse_active_space(sp_path=path,
                                           species=ARCSpecies(label='mehylamine', smiles='CN'))
        self.assertEqual(active, {'e_o': (14, 7), 'occ': [7, 2], 'closed': [5, 2]})

        path = os.path.join(ARC_TESTING_PATH, 'sp', 'H_CCSD.out')
        active = parser.parse_active_space(sp_path=path,
                                           species=ARCSpecies(label='H', smiles='[H]'))
        self.assertEqual(active, {'e_o': (1, 1)})

        path = os.path.join(ARC_TESTING_PATH, 'sp', 'ONHO(T)_sp_CCSD(T).out')
        active = parser.parse_active_space(sp_path=path,
                                           species=ARCSpecies(label='ONHO', smiles='[O]N[O]'))
        self.assertEqual(active, {'e_o': (18, 10), 'occ': [13], 'closed': [8]})

        path = os.path.join(ARC_TESTING_PATH, 'sp', 'TS_x118_sp_CCSD(T).out')
        active = parser.parse_active_space(sp_path=path,
                                           species=ARCSpecies(label='x118', is_ts=True,
                                                              xyz="""N      -0.0   -1.36720300    0.15499300
                                                                           O      -0.0   -1.10333100   -0.98685800
                                                                           H      -0.0   -0.28110100    0.76732400
                                                                           O       0.0    0.97476200    0.91364300
                                                                           O       0.0    1.44007500   -0.27062400"""))
        self.assertEqual(active, {'e_o': (24, 13), 'occ': [14, 3], 'closed': [9, 2]})

        path = os.path.join(ARC_TESTING_PATH, 'sp', 'N_CCSD.out')
        active = parser.parse_active_space(sp_path=path,
                                           species=ARCSpecies(label='N', is_ts=False,
                                                              xyz="""N      0.0   0.0    0.0"""))
        self.assertEqual(active, {'e_o': (5, 4), 'occ': [3, 1, 1, 0, 1, 0, 0, 0], 'closed': [1, 0, 0, 0, 0, 0, 0, 0]})

    # ----- xTB-specific improvements -----

    def test_xtb_logfile_contains_errors(self):
        """xTB error detection should return None for clean files."""
        from arc.parser.adapters.xtb import XTBParser
        clean_path = os.path.join(ARC_TESTING_PATH, 'sp', 'NCC_xTB.out')
        adapter = XTBParser(log_file_path=clean_path)
        self.assertIsNone(adapter.logfile_contains_errors())

    def test_xtb_parse_e_elect_avoids_false_match(self):
        """parse_e_elect should not match 'total energy gain' lines from optimization deltas.

        The CO2_xtb.out file contains both 'total energy gain : -0.1724555 Eh' (delta)
        and ':: total energy -10.308452243026 Eh' (final). The parser must return the
        final value, not the delta.
        """
        from arc.constants import E_h_kJmol
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'CO2_xtb.out')
        e_elect = parser.parse_e_elect(path)
        self.assertAlmostEqual(e_elect, -10.308452243026 * E_h_kJmol, places=3)
        # Make sure we did NOT pick up the delta value
        delta_value = -0.1724555 * E_h_kJmol  # ~-452 kJ/mol
        self.assertNotAlmostEqual(e_elect, delta_value, places=1)

    def test_xtb_parse_frequencies_takes_last_block(self):
        """parse_frequencies should return the LAST eigval block.

        TS_NH2+N2H3_xtb.out prints frequencies twice. Both blocks should be identical;
        if the parser stops after the first block, it would still get the right values,
        but using the last block is more robust against truncated/duplicate blocks.
        """
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH2+N2H3_xtb.out')
        freqs = parser.parse_frequencies(log_file_path=path)
        self.assertIsNotNone(freqs)
        # Imaginary frequency should be the first non-zero one
        self.assertAlmostEqual(freqs[0], -781.89, places=1)
        # Last frequency
        self.assertAlmostEqual(freqs[-1], 3467.59, places=1)
        # 24 modes total (3*8 - 6 = 18 + 6 zero = 24, but only 18 non-zero in TS)
        self.assertEqual(len(freqs), 18)

    def test_xtb_parse_zpe_correction_regex(self):
        """parse_zpe_correction uses regex to find ZPE in scientific notation safely."""
        from arc.constants import E_h_kJmol
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_NH2+N2H3_xtb.out')
        zpe = parser.parse_zpe_correction(log_file_path=path)
        self.assertIsNotNone(zpe)
        self.assertAlmostEqual(zpe, 0.056690417480 * E_h_kJmol, places=3)

    def test_xtb_parse_1d_scan_energies_length_match(self):
        """Energies and angles returned by parse_1d_scan_energies must have matching lengths."""
        path = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'xtb_1', 'output.out')
        energies, angles = parser.parse_1d_scan_energies(log_file_path=path)
        self.assertIsNotNone(energies)
        self.assertIsNotNone(angles)
        self.assertEqual(len(energies), len(angles))
        # First angle = 0, all angles strictly increasing
        self.assertEqual(angles[0], 0.0)
        for i in range(1, len(angles)):
            self.assertGreater(angles[i], angles[i - 1])
        # All angles should be in [0, 360)
        self.assertLess(angles[-1], 360.0)

    def test_xtb_parse_geometry_resets_on_new_block(self):
        """parse_geometry should not accumulate atoms across multiple geometry blocks.

        For CO2_xtb.out (Turbomol $coord with 3 atoms), the parser should return
        exactly 3 atoms, not 6 or more even if the file mentions multiple blocks.
        """
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'CO2_xtb.out')
        xyz = parser.parse_geometry(log_file_path=path)
        self.assertIsNotNone(xyz)
        self.assertEqual(len(xyz['symbols']), 3)
        self.assertEqual(xyz['symbols'], ('O', 'C', 'O'))


    def test_parse_opt_steps(self):
        """Test parsing the number of optimization steps from various ESS output files."""
        # Gaussian opt
        path1 = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        path2 = os.path.join(ARC_TESTING_PATH, 'opt', 'nC3H7.out')
        path3 = os.path.join(ARC_TESTING_PATH, 'opt', 'TS_nC3H7-iC3H7.out')
        self.assertEqual(parser.parse_opt_steps(path1), 4)
        self.assertEqual(parser.parse_opt_steps(path2), 3)
        self.assertEqual(parser.parse_opt_steps(path3), 4)

        # Gaussian freq files include a single verification opt step
        path4 = os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out')
        self.assertEqual(parser.parse_opt_steps(path4), 1)

    def test_parse_ess_version(self):
        """Test parsing the ESS software version string from various ESS output files."""
        # Gaussian
        path1 = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        self.assertEqual(parser.parse_ess_version(path1), 'Gaussian 09, Revision D.01')

        path2 = os.path.join(ARC_TESTING_PATH, 'opt', 'nC3H7.out')
        self.assertEqual(parser.parse_ess_version(path2), 'Gaussian 09, Revision D.01')

        # ORCA 5
        path3 = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
        self.assertEqual(parser.parse_ess_version(path3), 'ORCA 5.0.4')

        # ORCA 6
        path3b = os.path.join(ARC_TESTING_PATH, 'freq', 'orca6_example.out')
        self.assertEqual(parser.parse_ess_version(path3b), 'ORCA 6.0.0')

        # Q-Chem
        path4 = os.path.join(ARC_TESTING_PATH, 'N2H4_opt_QChem.out')
        self.assertEqual(parser.parse_ess_version(path4), 'Q-Chem 4.4')

        # Molpro
        path5 = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        self.assertEqual(parser.parse_ess_version(path5), 'Molpro 2015.1.37')

    def test_parse_ess_version_molpro(self):
        """Test parsing the Molpro version string from 2015, 2021, and 2022 output files."""
        path_2015_freq = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        self.assertEqual(parser.parse_ess_version(path_2015_freq), 'Molpro 2015.1.37')

        path_2015_sp = os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out')
        self.assertEqual(parser.parse_ess_version(path_2015_sp), 'Molpro 2015.1.37')

        path_2015_trsh = os.path.join(ARC_TESTING_PATH, 'trsh', 'molpro', 'insufficient_memory.out')
        self.assertEqual(parser.parse_ess_version(path_2015_trsh), 'Molpro 2015.1.11')

        path_2021_sp = os.path.join(ARC_TESTING_PATH, 'sp', 'ONHO(T)_sp_CCSD(T).out')
        self.assertEqual(parser.parse_ess_version(path_2021_sp), 'Molpro 2021.2')

        path_2021_trsh = os.path.join(ARC_TESTING_PATH, 'trsh', 'molpro', 'insufficient_memory_2.out')
        self.assertEqual(parser.parse_ess_version(path_2021_trsh), 'Molpro 2021.3')

        path_2022_h = os.path.join(ARC_TESTING_PATH, 'sp', 'H_CCSD.out')
        self.assertEqual(parser.parse_ess_version(path_2022_h), 'Molpro 2022.3')

        path_2022_n = os.path.join(ARC_TESTING_PATH, 'sp', 'N_CCSD.out')
        self.assertEqual(parser.parse_ess_version(path_2022_n), 'Molpro 2022.3')

        path_2022_ts = os.path.join(ARC_TESTING_PATH, 'sp', 'TS_x118_sp_CCSD(T).out')
        self.assertEqual(parser.parse_ess_version(path_2022_ts), 'Molpro 2022.3')

        path_2022_restart = os.path.join(ARC_TESTING_PATH, 'restart', '5_TS1', 'sp_a7003', 'output.out')
        self.assertEqual(parser.parse_ess_version(path_2022_restart), 'Molpro 2022.3')

    def test_parse_ess_version_molpro_without_a_version_line(self):
        """Test parsing a Molpro output file that carries no version line at all."""
        scratch_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        path = os.path.join(scratch_dir, 'no_version.out')
        with open(path, 'w') as f:
            f.write(' PROGRAM SYSTEM MOLPRO\n'
                    '\n'
                    ' SETTING BASIS = CC-PVTZ\n'
                    '\n'
                    ' Variable memory set to 100.0 MB\n')
        self.assertIsNone(parser.parse_ess_version(path))

    def test_determine_ess_software(self):
        """Test that a program's own log gives its ESS and an in-core handoff file the program it names."""
        self.assertEqual(parser.determine_ess_software(os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')),
                         'gaussian')
        self.assertEqual(parser.determine_ess_software(os.path.join(ARC_TESTING_PATH, 'orca_example_opt.log')),
                         'orca')
        scratch_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        named_path = os.path.join(scratch_dir, 'named.yml')
        save_yaml_file(path=named_path, content={'adapter': 'PySCF', 'sp': -3081.0})
        self.assertEqual(parser.determine_ess_software(named_path), 'pyscf')
        unnamed_path = os.path.join(scratch_dir, 'unnamed.yml')
        save_yaml_file(path=unnamed_path, content={'sp': -3081.0})
        self.assertEqual(parser.determine_ess_software(unnamed_path), 'yaml')
        unknown_path = os.path.join(scratch_dir, 'unknown.out')
        with open(unknown_path, 'w') as f:
            f.write('no program banner\n')
        self.assertIsNone(parser.determine_ess_software(unknown_path))

    def test_determine_ess_software_falls_back_where_determine_ess_did(self):
        """Test that a missing handoff file is yaml without being opened, and that one holding malformed YAML or a
        list is yaml with a logged warning."""
        scratch_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        with unittest.mock.patch('arc.parser.parser.ess_factory') as factory:
            self.assertEqual(parser.determine_ess_software(os.path.join(scratch_dir, 'missing.yml')), 'yaml')
        factory.assert_not_called()
        malformed_path = os.path.join(scratch_dir, 'malformed.yml')
        with open(malformed_path, 'w') as f:
            f.write('adapter: [pyscf\nsp: -3081.0\n')
        with self.assertLogs('arc', level='WARNING') as logs:
            self.assertEqual(parser.determine_ess_software(malformed_path), 'yaml')
        self.assertIn(malformed_path, logs.output[0])
        list_path = os.path.join(scratch_dir, 'list.yml')
        save_yaml_file(path=list_path, content=['pyscf', -3081.0])
        with self.assertLogs('arc', level='WARNING') as logs:
            self.assertEqual(parser.determine_ess_software(list_path), 'yaml')
        self.assertIn('mapping', logs.output[0])
        with self.assertLogs('arc', level='WARNING'):
            self.assertIsNone(parser.parse_ess_version(list_path))

    def test_parse_native_log(self):
        """Test that only a handoff file naming an existing log beside it gives a native log."""
        self.assertIsNone(parser.parse_native_log(os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')))
        scratch_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch_dir, ignore_errors=True)
        path = os.path.join(scratch_dir, 'output.yml')
        save_yaml_file(path=path, content={'adapter': 'pyscf', 'log_file': 'pyscf.log'})
        self.assertIsNone(parser.parse_native_log(path))
        with open(os.path.join(scratch_dir, 'pyscf.log'), 'w') as f:
            f.write('PySCF version 2.13.1\n')
        self.assertEqual(parser.parse_native_log(path), os.path.join(scratch_dir, 'pyscf.log'))
        save_yaml_file(path=path, content={'adapter': 'pyscf', 'log_file': os.path.join(scratch_dir, 'pyscf.log')})
        self.assertIsNone(parser.parse_native_log(path))

    def test_yaml_parser(self):
        """Test the YAMLParser adapter for all its parse methods."""
        from arc.parser.adapters.yaml import YAMLParser
        from arc.constants import E_h_kJmol, bohr_to_angstrom
        import yaml

        yaml_data = {
            'opt_xyz': {
                'symbols': ('C', 'H', 'H', 'H', 'H'),
                'coords': ((0.0, 0.0, 0.0), (0.0, 0.0, 1.09), (1.03, 0.0, -0.36), (-0.51, 0.89, -0.36), (-0.51, -0.89, -0.36))
            },
            'freqs': [1000.0, 1500.0, 3000.0],
            'normal_modes': [[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                             [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                             [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            'T1': 0.012,
            'sp': -100.5,
            'zpe': 50.2,
            'energies': [-40.0, -39.9],
            'angles': [0.0, 180.0],
            'scan_coords': [
                {'symbols': ('H', 'H'), 'coords': ((0.0, 0.0, 0.0), (0.0, 0.0, 0.74))},
                "H 0.0 0.0 0.0\nH 0.0 0.0 0.8"
            ],
            'irc_traj': [
                {'symbols': ('H', 'H'), 'coords': ((0.0, 0.0, 0.0), (0.0, 0.0, 0.75))},
                "H 0.0 0.0 0.0\nH 0.0 0.0 0.85"
            ],
            'dipole': [1.0, 2.0, 3.0],
            'polarizability': 1.5
        }

        with tempfile.NamedTemporaryFile(suffix='.yml', mode='w', delete=False) as f:
            yaml.dump(yaml_data, f)
            temp_path = f.name

        try:
            adapter = YAMLParser(log_file_path=temp_path)
            self.assertIsNone(adapter.logfile_contains_errors())

            # Test parse_geometry
            geom = adapter.parse_geometry()
            self.assertEqual(geom['symbols'], ('C', 'H', 'H', 'H', 'H'))
            self.assertEqual(geom['coords'][0], (0.0, 0.0, 0.0))

            # Test parse_frequencies
            freqs = adapter.parse_frequencies()
            np.testing.assert_array_almost_equal(freqs, np.array([1000.0, 1500.0, 3000.0]))

            # Test parse_normal_mode_displacement
            modes_f, modes_d = adapter.parse_normal_mode_displacement()
            np.testing.assert_array_almost_equal(modes_f, np.array([1000.0, 1500.0, 3000.0]))
            self.assertEqual(modes_d.shape, (3, 5, 3))
            np.testing.assert_array_almost_equal(modes_d, np.array(yaml_data['normal_modes'], np.float64))

            # Test parse_t1
            self.assertEqual(adapter.parse_t1(), 0.012)

            # Test parse_e_elect
            self.assertEqual(adapter.parse_e_elect(), -100.5)

            # Test parse_zpe_correction
            self.assertEqual(adapter.parse_zpe_correction(), 50.2)

            # Test parse_1d_scan_energies
            e_scan, a_scan = adapter.parse_1d_scan_energies()
            self.assertEqual(a_scan, [0.0, 180.0])
            self.assertAlmostEqual(e_scan[0], 0.0)
            self.assertAlmostEqual(e_scan[1], 0.1 * E_h_kJmol)

            # Test parse_1d_scan_coords
            coords = adapter.parse_1d_scan_coords()
            self.assertEqual(len(coords), 2)
            self.assertEqual(coords[0]['symbols'], ('H', 'H'))
            self.assertEqual(coords[1]['symbols'], ('H', 'H'))

            # Test parse_irc_traj
            traj = adapter.parse_irc_traj()
            self.assertEqual(len(traj), 2)
            self.assertEqual(traj[0]['symbols'], ('H', 'H'))
            self.assertEqual(traj[1]['symbols'], ('H', 'H'))

            # Test parse_dipole_moment
            self.assertAlmostEqual(adapter.parse_dipole_moment(), np.linalg.norm([1.0, 2.0, 3.0]))

            # Test parse_polarizability
            self.assertAlmostEqual(adapter.parse_polarizability(), 1.5 * (bohr_to_angstrom ** 3))

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestParseRealStabilityLogs(unittest.TestCase):
    """
    Contains unit tests for parsing real Gaussian stable=(rext,noopt) logs of campaign TSs.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.path = lambda name: os.path.join(ARC_TESTING_PATH, 'stability', name)

    def _parse(self, name: str) -> dict:
        """Parse a stability fixture by file name."""
        result = parser.parse_wavefunction_stability(os.path.join(ARC_TESTING_PATH, 'stability', name))
        self.assertIsNotNone(result, msg=f'no stability verdict parsed from {name}')
        return result

    def test_one_analysis_and_one_verdict_per_rext_run(self):
        """Test that a RExt run reports a single analysis with a single verdict line"""
        for name in ['rhf_uhf_instability_singlet_ts.out', 'stable_unrestricted_doublet_ts.out',
                     'stable_restricted_singlet_ts.out', 'stable_spin_contaminated_doublet_ts.out']:
            with open(os.path.join(ARC_TESTING_PATH, 'stability', name), 'r') as f:
                lines = f.readlines()
            headers = [line for line in lines if 'Stability analysis using' in line]
            verdicts = [line for line in lines
                        if 'wavefunction is stable' in line or 'wavefunction has an' in line]
            self.assertEqual(len(headers), 1, msg=f'{name} has {len(headers)} stability analyses')
            self.assertEqual(len(verdicts), 1, msg=f'{name} has {len(verdicts)} verdict lines')

    def test_restricted_singlet_ts_with_an_rhf_uhf_instability(self):
        """Test the verdict of a restricted singlet TS whose wavefunction is RHF -> UHF unstable"""
        result = self._parse('rhf_uhf_instability_singlet_ts.out')
        self.assertEqual(result['verdict'], 'external_instability')
        self.assertTrue(result['restricted'])
        self.assertTrue(result['external_instability'])
        self.assertEqual(result['relaxations'], ['RHF -> UHF'])
        self.assertAlmostEqual(result['lowest_eigenvalue'], -0.0642219, places=6)
        self.assertEqual([e['label'] for e in result['negative_eigenvectors']], ['Triplet-A'])
        self.assertAlmostEqual(result['negative_eigenvectors'][0]['eigenvalue'], -0.0642219, places=6)

    def test_restricted_external_instability_leaves_the_analytic_hessian_defined(self):
        """Test that the sole negative root of the unstable singlet TS is triplet, not singlet"""
        result = self._parse('rhf_uhf_instability_singlet_ts.out')
        self.assertNotIn('Singlet', [e['label'].split('-')[0] for e in result['negative_eigenvectors']])
        self.assertFalse(result['internal_instability'])
        self.assertFalse(result['invalidates_analytic_freq'])

    def test_stable_unrestricted_doublet_ts(self):
        """Test that an unrestricted stable verdict leaves the unanalysed spin-flip sector undecided"""
        result = self._parse('stable_unrestricted_doublet_ts.out')
        self.assertEqual(result['verdict'], 'stable')
        self.assertFalse(result['restricted'])
        self.assertFalse(result['internal_instability'])
        self.assertIsNone(result['external_instability'])
        self.assertFalse(result['invalidates_analytic_freq'])
        self.assertEqual(result['relaxations'], [])
        self.assertEqual(result['negative_eigenvectors'], [])
        self.assertAlmostEqual(result['lowest_eigenvalue'], 0.0024619, places=6)

    def test_an_unrestricted_analysis_holds_no_spin_flip_block(self):
        """Test that the unrestricted fixtures carry no <AB,BA matrix, so no external root was computed"""
        for name in ['stable_unrestricted_doublet_ts.out', 'stable_spin_contaminated_doublet_ts.out']:
            with open(os.path.join(ARC_TESTING_PATH, 'stability', name), 'r') as f:
                content = f.read()
            self.assertEqual(content.count('<AA,BB:AA,BB> singles matrix'), 1, msg=name)
            self.assertNotIn('<AB,BA', content, msg=name)

    def test_stable_restricted_singlet_ts(self):
        """Test that a restricted stable verdict covers both sectors of its single matrix"""
        result = self._parse('stable_restricted_singlet_ts.out')
        self.assertEqual(result['verdict'], 'stable')
        self.assertTrue(result['restricted'])
        self.assertFalse(result['internal_instability'])
        self.assertFalse(result['external_instability'])
        self.assertFalse(result['invalidates_analytic_freq'])
        self.assertEqual(result['negative_eigenvectors'], [])
        self.assertAlmostEqual(result['lowest_eigenvalue'], 0.0241461, places=6)

    def test_spin_contaminated_doublet_ts_is_stable(self):
        """Test that a spin-contaminated doublet TS is reported stable, with no relaxation left to find"""
        result = self._parse('stable_spin_contaminated_doublet_ts.out')
        self.assertEqual(result['verdict'], 'stable')
        self.assertFalse(result['restricted'])
        self.assertIsNone(result['external_instability'])
        self.assertFalse(result['invalidates_analytic_freq'])
        self.assertEqual(result['negative_eigenvectors'], [])
        self.assertAlmostEqual(result['lowest_eigenvalue'], 0.0005803, places=6)

    def test_unrestricted_eigenvector_labels_are_read(self):
        """Test that the numeric symmetry label of an unrestricted eigenvector is parsed"""
        adapter = GaussianParser(os.path.join(ARC_TESTING_PATH, 'stability',
                                              'stable_unrestricted_doublet_ts.out'))
        result = adapter.parse_wavefunction_stability()
        self.assertAlmostEqual(result['lowest_eigenvalue'], 0.0024619, places=6)
        self.assertFalse(result['restricted'])


class TestParseWavefunctionStability(unittest.TestCase):
    """
    Contains unit tests for parsing a Gaussian wavefunction stability analysis.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.header = ' Entering Gaussian System, Link 0=g16\n' \
                     ' #P stable=(rext,noopt) uwb97xd/def2tzvp guess=read\n'
        cls.stable_block = """ Stability analysis using <AA,BB:AA,BB> singles matrix:

 Eigenvector   1:  3.026-?Sym  Eigenvalue= 0.0219147  <S**2>=2.039
 Eigenvector   2:  3.026-?Sym  Eigenvalue= 0.0451128  <S**2>=2.041

 The wavefunction is stable under the perturbations considered.

 Normal termination of Gaussian 16.
"""
        cls.internal_block = """ Stability analysis using <AA,BB:AA,BB> singles matrix:

 Eigenvector   1:      Singlet-?Sym  Eigenvalue=-0.0731205  <S**2>=0.000

 The wavefunction has an internal instability.

 Normal termination of Gaussian 16.
"""
        cls.external_block = """ Stability analysis using <AA,BB:AA,BB> singles matrix:

 Eigenvector   1:      Triplet-?Sym  Eigenvalue=-0.1434007  <S**2>=2.000
 Eigenvector   3:      Singlet-?Sym  Eigenvalue= 0.0000259  <S**2>=0.000

 The wavefunction has an RHF -> UHF instability.

 Normal termination of Gaussian 16.
"""

    def _parse(self, block: str, scf_done: str = ''):
        """Write a Gaussian log holding the given block to a temporary file and parse its verdict."""
        with tempfile.NamedTemporaryFile(suffix='.log', mode='w', delete=False) as f:
            f.write(self.header + scf_done + block)
            temp_path = f.name
        try:
            return parser.parse_wavefunction_stability(temp_path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_stable_verdict(self):
        """Test parsing a stable wavefunction verdict whose reference the log never states"""
        result = self._parse(self.stable_block)
        self.assertEqual(result['verdict'], 'stable')
        self.assertIsNone(result['restricted'])
        self.assertFalse(result['internal_instability'])
        self.assertIsNone(result['external_instability'])
        self.assertEqual(result['relaxations'], [])
        self.assertAlmostEqual(result['lowest_eigenvalue'], 0.0219147, places=6)

    def test_a_restricted_stable_verdict_covers_the_spin_flip_sector(self):
        """Test that a stable restricted reference reports the external sector tested and clean"""
        result = self._parse(self.stable_block, scf_done=' SCF Done:  E(RwB97XD) =  -100.0     A.U.\n')
        self.assertTrue(result['restricted'])
        self.assertFalse(result['internal_instability'])
        self.assertFalse(result['external_instability'])

    def test_an_unrestricted_stable_verdict_leaves_the_spin_flip_sector_undecided(self):
        """Test that a stable unrestricted reference reports the untested external sector as undecided"""
        result = self._parse(self.stable_block, scf_done=' SCF Done:  E(UwB97XD) =  -100.0     A.U.\n')
        self.assertFalse(result['restricted'])
        self.assertFalse(result['internal_instability'])
        self.assertIsNone(result['external_instability'])

    def test_internal_instability_verdict(self):
        """Test parsing an internal instability verdict"""
        result = self._parse(self.internal_block)
        self.assertEqual(result['verdict'], 'internal_instability')
        self.assertTrue(result['internal_instability'])
        self.assertEqual(result['relaxations'], [])
        self.assertAlmostEqual(result['lowest_eigenvalue'], -0.0731205, places=6)

    def test_external_instability_verdict(self):
        """Test parsing an external instability verdict and the relaxed constraint"""
        result = self._parse(self.external_block)
        self.assertEqual(result['verdict'], 'external_instability')
        self.assertTrue(result['external_instability'])
        self.assertEqual(result['relaxations'], ['RHF -> UHF'])
        self.assertAlmostEqual(result['lowest_eigenvalue'], -0.1434007, places=6)

    def test_internal_takes_precedence_over_external(self):
        """Test that an internal instability outranks an external one in the same log"""
        result = self._parse(self.internal_block + self.external_block)
        self.assertEqual(result['verdict'], 'internal_instability')
        self.assertTrue(result['internal_instability'])
        self.assertTrue(result['external_instability'])
        self.assertEqual(result['relaxations'], ['RHF -> UHF'])

    def test_restricted_external_instability_does_not_invalidate_freq(self):
        """Test that an external instability of a restricted reference leaves the freq valid"""
        result = self._parse(' SCF Done:  E(RwB97XD) =  -78.5936     A.U.\n' + self.external_block)
        self.assertTrue(result['restricted'])
        self.assertEqual(result['verdict'], 'external_instability')
        self.assertFalse(result['invalidates_analytic_freq'])

    def test_unrestricted_external_instability_invalidates_freq(self):
        """Test that any instability of an unrestricted reference invalidates the freq"""
        result = self._parse(' SCF Done:  E(UwB97XD) =  -78.5936     A.U.\n' + self.external_block)
        self.assertFalse(result['restricted'])
        self.assertEqual(result['verdict'], 'external_instability')
        self.assertTrue(result['invalidates_analytic_freq'])

    def test_internal_instability_invalidates_either_reference(self):
        """Test that an internal instability invalidates the freq for both references"""
        for reference in ['R', 'U']:
            result = self._parse(f' SCF Done:  E({reference}wB97XD) =  -78.5936     A.U.\n' + self.internal_block)
            self.assertTrue(result['invalidates_analytic_freq'])
        stable = self._parse(' SCF Done:  E(UwB97XD) =  -78.5936     A.U.\n' + self.stable_block)
        self.assertFalse(stable['invalidates_analytic_freq'])

    def test_unknown_reference_leaves_freq_validity_undecided(self):
        """Test that an unreadable reference does not resolve an external verdict either way"""
        result = self._parse(self.external_block)
        self.assertIsNone(result['restricted'])
        self.assertIsNone(result['invalidates_analytic_freq'])

    def test_negative_unrestricted_eigenvector_label_is_read(self):
        """Test that a negative root carrying an unrestricted numeric label is recorded"""
        result = self._parse(' SCF Done:  E(UB3LYP) =  -614.0536     A.U.\n'
                             ' Stability analysis using <AA,BB:AA,BB> singles matrix:\n'
                             '\n'
                             ' Eigenvectors of the stability matrix:\n'
                             '\n'
                             ' Eigenvector   1:  2.012-A    Eigenvalue=-0.0311204  <S**2>=0.762\n'
                             ' Eigenvector   2:  2.041-A    Eigenvalue= 0.0744695  <S**2>=0.791\n'
                             '\n'
                             ' The wavefunction has an internal instability.\n')
        self.assertEqual(result['verdict'], 'internal_instability')
        self.assertFalse(result['restricted'])
        self.assertTrue(result['invalidates_analytic_freq'])
        self.assertEqual([e['label'] for e in result['negative_eigenvectors']], ['2.012-A'])
        self.assertAlmostEqual(result['lowest_eigenvalue'], -0.0311204, places=6)

    def test_unparsed_verdict_is_not_reported_as_stable(self):
        """Test that an analysis whose verdict line was not recognized yields 'unknown'"""
        result = self._parse(' Stability analysis using <AA,BB:AA,BB> singles matrix:\n'
                             ' Eigenvector   1:      Singlet-?Sym  Eigenvalue=-0.0731205  <S**2>=0.000\n'
                             ' The wavefunction has some phrasing ARC does not know.\n')
        self.assertEqual(result['verdict'], 'unknown')
        self.assertIsNone(result['internal_instability'])
        self.assertIsNone(result['external_instability'])

    def test_negative_eigenvector_labels_are_kept(self):
        """Test that the label of each negative stability-matrix eigenvalue is recorded"""
        result = self._parse(self.external_block)
        self.assertEqual([e['label'] for e in result['negative_eigenvectors']], ['Triplet-?Sym'])
        self.assertEqual(len(result['negative_eigenvectors']), 1)
        self.assertEqual(self._parse(self.stable_block)['negative_eigenvectors'], [])

    def test_fortran_double_exponent_eigenvalue(self):
        """Test that an eigenvalue in Fortran D notation is not read as its mantissa"""
        result = self._parse(' Stability analysis using <AA,BB:AA,BB> singles matrix:\n'
                             ' Eigenvector   1:      Singlet-?Sym  Eigenvalue=-0.53D-02  <S**2>=0.000\n'
                             ' The wavefunction has an internal instability.\n')
        self.assertAlmostEqual(result['lowest_eigenvalue'], -0.0053, places=6)

    def test_no_stability_analysis(self):
        """Test that a log with no stability analysis yields no verdict"""
        self.assertIsNone(self._parse(' SCF Done:  E(UB3LYP) =  -78.5936    A.U.\n'
                                      ' Normal termination of Gaussian 16.\n'))
        freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'CH3OO_freq_gaussian.out')
        self.assertIsNone(parser.parse_wavefunction_stability(freq_path))


class TestParseOrcaStabilityLogs(unittest.TestCase):
    """
    Contains unit tests for parsing real ORCA STABPerform logs of campaign TSs.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.scratch_dir = tempfile.mkdtemp(prefix='arc_test_orca_stability_')
        cls.addClassCleanup(shutil.rmtree, cls.scratch_dir, ignore_errors=True)

    def _parse(self, name: str) -> dict:
        """Parse an ORCA stability fixture by file name."""
        result = parser.parse_wavefunction_stability(os.path.join(ARC_TESTING_PATH, 'stability', name))
        self.assertIsNotNone(result, msg=f'no stability verdict parsed from {name}')
        return result

    def test_stable_restricted_singlet_ts(self):
        """Test the verdict of a stable restricted singlet TS"""
        result = self._parse('orca_stable_restricted_singlet_ts.out')
        self.assertEqual(result['verdict'], 'stable')
        self.assertTrue(result['restricted'])
        self.assertFalse(result['internal_instability'])
        self.assertFalse(result['external_instability'])
        self.assertFalse(result['invalidates_analytic_freq'])
        self.assertEqual(result['relaxations'], [])
        self.assertEqual(result['negative_eigenvectors'], [])
        self.assertAlmostEqual(result['lowest_eigenvalue'], 0.0245450, places=6)
        self.assertEqual(result['n_analyses'], 1)
        self.assertFalse(result['followed_to_stable'])

    def test_stable_unrestricted_doublet_ts(self):
        """Test that an unrestricted stable verdict leaves the unanalysed spin-flip sector undecided"""
        result = self._parse('orca_stable_unrestricted_doublet_ts.out')
        self.assertEqual(result['verdict'], 'stable')
        self.assertFalse(result['restricted'])
        self.assertFalse(result['internal_instability'])
        self.assertIsNone(result['external_instability'])
        self.assertFalse(result['invalidates_analytic_freq'])
        self.assertEqual(result['negative_eigenvectors'], [])
        self.assertAlmostEqual(result['lowest_eigenvalue'], 0.0024498, places=6)

    def test_spin_contaminated_doublet_ts_is_stable(self):
        """Test that a spin-contaminated doublet TS is reported stable by the spin-conserving analysis"""
        result = self._parse('orca_stable_spin_contaminated_doublet_ts.out')
        self.assertEqual(result['verdict'], 'stable')
        self.assertFalse(result['restricted'])
        self.assertEqual(result['negative_eigenvectors'], [])
        self.assertAlmostEqual(result['lowest_eigenvalue'], 0.0656010, places=6)

    def test_the_two_codes_agree_on_every_verdict(self):
        """Test that ORCA and Gaussian report the same verdict on each of the four measured systems"""
        for orca_name, gaussian_name in [('orca_stable_restricted_singlet_ts.out',
                                          'stable_restricted_singlet_ts.out'),
                                         ('orca_stable_unrestricted_doublet_ts.out',
                                          'stable_unrestricted_doublet_ts.out'),
                                         ('orca_stable_spin_contaminated_doublet_ts.out',
                                          'stable_spin_contaminated_doublet_ts.out'),
                                         ('orca_rhf_uhf_instability_singlet_ts.out',
                                          'rhf_uhf_instability_singlet_ts.out')]:
            orca = self._parse(orca_name)
            gaussian = parser.parse_wavefunction_stability(
                os.path.join(ARC_TESTING_PATH, 'stability', gaussian_name))
            self.assertEqual(orca['verdict'], gaussian['verdict'], msg=f'{orca_name} vs {gaussian_name}')
            self.assertEqual(orca['restricted'], gaussian['restricted'], msg=f'{orca_name} vs {gaussian_name}')
            self.assertEqual(orca['internal_instability'], gaussian['internal_instability'],
                             msg=f'{orca_name} vs {gaussian_name}')
            self.assertEqual(orca['external_instability'], gaussian['external_instability'],
                             msg=f'{orca_name} vs {gaussian_name}')

    def test_the_same_physical_situation_gets_the_same_analytic_freq_answer(self):
        """Test that both readers apply one rule to invalidates_analytic_freq"""
        for orca_name, gaussian_name in [('orca_stable_restricted_singlet_ts.out',
                                          'stable_restricted_singlet_ts.out'),
                                         ('orca_stable_unrestricted_doublet_ts.out',
                                          'stable_unrestricted_doublet_ts.out'),
                                         ('orca_rhf_uhf_instability_singlet_ts.out',
                                          'rhf_uhf_instability_singlet_ts.out')]:
            orca = self._parse(orca_name)
            gaussian = parser.parse_wavefunction_stability(
                os.path.join(ARC_TESTING_PATH, 'stability', gaussian_name))
            self.assertEqual(orca['invalidates_analytic_freq'], gaussian['invalidates_analytic_freq'],
                             msg=f'{orca_name} vs {gaussian_name}')

    def test_restricted_singlet_ts_with_an_rhf_uhf_instability(self):
        """Test that the verdict of a restarted log describes the first analysis, the one under test"""
        result = self._parse('orca_rhf_uhf_instability_singlet_ts.out')
        self.assertEqual(result['verdict'], 'external_instability')
        self.assertTrue(result['restricted'])
        self.assertTrue(result['external_instability'])
        self.assertIsNone(result['internal_instability'])
        self.assertFalse(result['invalidates_analytic_freq'])
        self.assertEqual(result['relaxations'], ['RHF -> UHF'])
        self.assertEqual(result['n_analyses'], 2)
        self.assertTrue(result['followed_to_stable'])
        self.assertEqual([eigenvector['label'] for eigenvector in result['negative_eigenvectors']], [None])
        self.assertAlmostEqual(result['negative_eigenvectors'][0]['eigenvalue'], -0.0646615, places=6)
        self.assertAlmostEqual(result['lowest_eigenvalue'], -0.0646615, places=6)

    def test_the_external_sector_is_measured_and_not_assumed(self):
        """Test that the RHF -> UHF label rests on the spin contamination of the followed solution"""
        result = self._parse('orca_rhf_uhf_instability_singlet_ts.out')
        self.assertAlmostEqual(result['s_squared_after_follow'], 0.864742, places=6)
        self.assertGreater(result['s_squared_after_follow'], SPIN_SYMMETRY_BREAKING_S_SQUARED)
        with open(os.path.join(ARC_TESTING_PATH, 'stability',
                               'orca_rhf_uhf_instability_singlet_ts.out'), 'r') as f:
            lines = f.readlines()
        spin_lines = [line for line in lines if 'Expectation value of <S**2>' in line]
        self.assertEqual(len(spin_lines), 1, msg='the restart fixture no longer holds one <S**2> block')
        self.assertGreater(lines.index(spin_lines[0]),
                           max(index for index, line in enumerate(lines)
                               if 'WAVEFUNCTION STABILITY ANALYSIS' in line),
                           msg='the <S**2> of record is no longer the followed solution\'s')
        self.assertEqual(result['verdict'], 'external_instability')

    def test_a_follow_that_ended_unstable_still_measures_the_sector(self):
        """Test that the sector is read off a followed solution the last analysis still calls unstable"""
        path = os.path.join(self.scratch_dir, 'follow_ended_unstable.out')
        with open(os.path.join(ARC_TESTING_PATH, 'stability',
                               'orca_rhf_uhf_instability_singlet_ts.out'), 'r') as f:
            content = f.read()
        with open(path, 'w') as f:
            f.write(content.replace('The stability analysis shows that the wavefunction is stable',
                                    'The stability analysis indicates that the wavefunction is unstable'))
        result = parser.parse_wavefunction_stability(path)
        self.assertEqual(result['n_analyses'], 2)
        self.assertFalse(result['followed_to_stable'])
        self.assertAlmostEqual(result['s_squared_after_follow'], 0.864742, places=5)
        self.assertEqual(result['verdict'], 'external_instability')
        self.assertTrue(result['external_instability'])
        self.assertEqual(result['relaxations'], ['RHF -> UHF'])
        self.assertFalse(result['invalidates_analytic_freq'])

    def test_a_follow_that_stayed_spin_symmetric_is_an_internal_instability(self):
        """Test that a followed solution still at zero <S**2> relaxed within the spin-conserving sector"""
        path = os.path.join(self.scratch_dir, 'follow_stayed_symmetric.out')
        with open(os.path.join(ARC_TESTING_PATH, 'stability',
                               'orca_rhf_uhf_instability_singlet_ts.out'), 'r') as f:
            content = f.read()
        with open(path, 'w') as f:
            f.write(content.replace('Expectation value of <S**2>     :     0.864742',
                                    'Expectation value of <S**2>     :     0.000000'))
        result = parser.parse_wavefunction_stability(path)
        self.assertEqual(result['verdict'], 'internal_instability')
        self.assertTrue(result['internal_instability'])
        self.assertTrue(result['invalidates_analytic_freq'])

    def test_a_log_opening_on_a_stable_analysis_reports_no_follow(self):
        """Test that concatenated stable analyses are not read as a followed instability"""
        path = os.path.join(self.scratch_dir, 'two_stable_analyses.out')
        with open(os.path.join(ARC_TESTING_PATH, 'stability',
                               'orca_stable_unrestricted_doublet_ts.out'), 'r') as f:
            content = f.read()
        with open(path, 'w') as f:
            f.write(content + content)
        result = parser.parse_wavefunction_stability(path)
        self.assertEqual(result['n_analyses'], 2)
        self.assertFalse(result['followed_to_stable'])
        self.assertIsNone(result['s_squared_after_follow'])
        self.assertEqual(result['verdict'], 'stable')

    def test_an_eigenvalue_line_of_any_length_is_read_without_backtracking(self):
        """Test that a malformed eigenvalue line is rejected in time linear in its length"""
        path = os.path.join(self.scratch_dir, 'long_eigenvalue_line.out')
        with open(path, 'w') as f:
            f.write('                               WAVEFUNCTION STABILITY ANALYSIS\n')
            f.write('The eigenvalues of the stability matrix:\n')
            f.write(f"   E( 0) = {'1' * 160000}\n")
            f.write('The stability analysis shows that the wavefunction is stable\n')
        start = time.time()
        result = OrcaParser(log_file_path=path).parse_wavefunction_stability()
        elapsed = time.time() - start
        self.assertEqual(result['verdict'], 'stable')
        self.assertEqual(result['negative_eigenvectors'], [])
        self.assertLess(elapsed, 15.0, msg=f'a 160k-character eigenvalue line took {elapsed} s to reject')

    def test_an_instability_whose_sector_was_not_measured_is_left_unattributed(self):
        """Test that a restricted instability the ESS never relaxed is neither internal nor external"""
        result = self._parse('orca_rhf_uhf_instability_no_restart_crash.out')
        self.assertEqual(result['verdict'], 'unattributed_instability')
        self.assertTrue(result['restricted'])
        self.assertIsNone(result['internal_instability'])
        self.assertIsNone(result['external_instability'])
        self.assertIsNone(result['invalidates_analytic_freq'])
        self.assertIsNone(result['s_squared_after_follow'])
        self.assertEqual(result['relaxations'], [])
        self.assertLess(result['lowest_eigenvalue'], 0)

    def test_an_ro_reference_is_neither_restricted_nor_unrestricted(self):
        """Test that an ROHF reference is not reported as restricted and gets no RHF -> UHF relaxation"""
        path = os.path.join(self.scratch_dir, 'rohf_instability.out')
        with open(os.path.join(ARC_TESTING_PATH, 'stability',
                               'orca_rhf_uhf_instability_singlet_ts.out'), 'r') as f:
            content = f.read()
        with open(path, 'w') as f:
            f.write(content.replace('HFTyp           .... RHF', 'HFTyp           .... ROHF'))
        result = parser.parse_wavefunction_stability(path)
        self.assertIsNone(result['restricted'])
        self.assertEqual(result['verdict'], 'unattributed_instability')
        self.assertEqual(result['relaxations'], [])
        self.assertIsNone(result['internal_instability'])
        self.assertIsNone(result['external_instability'])

    def test_a_negative_zero_root_counts_as_negative(self):
        """Test that a marginal root printed as -0.00000000 is not dropped from the root list"""
        path = os.path.join(self.scratch_dir, 'negative_zero_root.out')
        with open(os.path.join(ARC_TESTING_PATH, 'stability',
                               'orca_rhf_uhf_instability_singlet_ts.out'), 'r') as f:
            content = f.read()
        with open(path, 'w') as f:
            f.write(content.replace('-0.06466151', '-0.00000000'))
        result = parser.parse_wavefunction_stability(path)
        self.assertEqual(len(result['negative_eigenvectors']), 1)
        self.assertLess(math.copysign(1.0, result['negative_eigenvectors'][0]['eigenvalue']), 0)
        self.assertEqual(result['verdict'], 'external_instability')

    def test_the_relaxed_solution_does_not_overwrite_the_verdict(self):
        """Test that the stable second analysis of a restarted log is reported apart from the verdict"""
        with open(os.path.join(ARC_TESTING_PATH, 'stability',
                               'orca_rhf_uhf_instability_singlet_ts.out'), 'r') as f:
            lines = f.readlines()
        verdicts = [line for line in lines if 'stability analysis' in line and 'wavefunction is' in line]
        self.assertEqual(len(verdicts), 2, msg='the restart fixture no longer holds two verdicts')
        self.assertIn('unstable', verdicts[0])
        self.assertNotIn('unstable', verdicts[1])
        result = self._parse('orca_rhf_uhf_instability_singlet_ts.out')
        self.assertEqual(result['verdict'], 'external_instability')
        self.assertLess(result['lowest_eigenvalue'], 0)

    def test_the_parser_does_not_need_a_normal_termination(self):
        """Test parser robustness on a crashed log, which ARC itself never surfaces a verdict from"""
        path = os.path.join(ARC_TESTING_PATH, 'stability', 'orca_rhf_uhf_instability_no_restart_crash.out')
        with open(path, 'r') as f:
            content = f.read()
        self.assertIn('error termination in LEANSCF', content)
        self.assertNotIn('ORCA TERMINATED NORMALLY', content)
        result = self._parse('orca_rhf_uhf_instability_no_restart_crash.out')
        self.assertTrue(result['restricted'])
        self.assertEqual(result['n_analyses'], 1)
        self.assertFalse(result['followed_to_stable'])
        self.assertAlmostEqual(result['lowest_eigenvalue'], -0.0646615, places=6)

    def test_the_two_codes_agree_on_a_restricted_reference(self):
        """Test that the lowest root of a restricted reference agrees between ORCA and Gaussian"""
        for orca_name, gaussian_name in [('orca_rhf_uhf_instability_singlet_ts.out',
                                          'rhf_uhf_instability_singlet_ts.out'),
                                         ('orca_stable_restricted_singlet_ts.out',
                                          'stable_restricted_singlet_ts.out')]:
            orca = self._parse(orca_name)
            gaussian = parser.parse_wavefunction_stability(
                os.path.join(ARC_TESTING_PATH, 'stability', gaussian_name))
            self.assertEqual(orca['verdict'], gaussian['verdict'])
            self.assertAlmostEqual(orca['lowest_eigenvalue'], gaussian['lowest_eigenvalue'], places=2)

    def test_no_stability_analysis_in_a_plain_orca_log(self):
        """Test that an ORCA log holding no analysis yields no verdict"""
        self.assertIsNone(parser.parse_wavefunction_stability(
            os.path.join(ARC_TESTING_PATH, 'freq', 'orca_example_freq.log')))


class TestBaseParserStability(unittest.TestCase):
    """
    Contains unit tests for the base ESS adapter's wavefunction stability declaration.
    """

    def test_an_ess_with_no_reader_returns_none(self):
        """Test that an adapter that does not implement the analysis returns None rather than raising"""
        for path in [os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out'),
                     os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')]:
            ess_name = parser.determine_ess(log_file_path=path)
            adapter = ess_factory(log_file_path=path, ess_adapter=ess_name)
            self.assertIsNone(adapter.parse_wavefunction_stability())
            self.assertIsNone(parser.parse_wavefunction_stability(path))


class TestOrcaIRCParsing(unittest.TestCase):
    """
    Contains unit tests for parsing ORCA IRC outputs.
    """

    CASES = {'orca_hcn_irc_f': ('forward', 'F', 23, -93.355329805569),
             'orca_hcn_irc_b': ('reverse', 'B', 35, -93.355329805569),
             'orca_ohh2_irc_f': ('forward', 'F', 62, -76.912061115391),
             'orca_ohh2_irc_b': ('reverse', 'B', 27, -76.912061115391),
             'orca_hcn_irc_maxiter': ('forward', 'F', 3, -93.355329805569),
             'orca_hcn_irc_mp2_f': ('forward', 'F', 35, -93.000855425309),
             'orca_hcn_irc_smd_f': ('forward', 'F', 28, -93.354302986806),
             }

    @staticmethod
    def _log(name):
        """Return the path of an ORCA IRC log fixture."""
        return os.path.join(ARC_TESTING_PATH, 'irc', name, 'input.log')

    def _copy(self, name='orca_hcn_irc_f'):
        """Copy an ORCA IRC fixture to a scratch directory and return the log and trajectory paths."""
        directory = tempfile.mkdtemp(prefix='arc_test_orca_irc_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        shutil.copytree(os.path.dirname(self._log(name)), directory, dirs_exist_ok=True)
        return os.path.join(directory, 'input.log'), os.path.join(directory, 'input_IRC_F_trj.xyz')

    def test_parse_orca_irc_outputs(self):
        """Test the path, endpoint, TS geometry and TS energy of ORCA IRC outputs"""
        for name, (direction, letter, n_points, ts_energy) in self.CASES.items():
            with self.subTest(name=name):
                log = self._log(name)
                trj = os.path.join(os.path.dirname(log), f'input_IRC_{letter}_trj.xyz')
                frames = parser.parse_trajectory(trj)
                self.assertEqual(len(frames), n_points)
                endpoint = parser.parse_geometry(log)
                self.assertTrue(almost_equal_coords(endpoint, frames[-1]))
                traj = parser.parse_irc_traj(log)
                self.assertEqual(len(traj), n_points + 1)
                self.assertFalse(almost_equal_coords(endpoint, traj[0]))
                self.assertTrue(almost_equal_coords(traj[1], frames[0]))
                points = parser.parse_irc_path(log)
                self.assertEqual(len(points), n_points)
                self.assertEqual([point['point_number'] for point in points], list(range(1, n_points + 1)))
                self.assertEqual({point['direction'] for point in points}, {direction})
                self.assertEqual({point['reaction_coordinate'] for point in points}, {None})
                for point, frame in zip(points, frames):
                    self.assertEqual(point['xyz'], frame)
                self.assertAlmostEqual(parser.parse_irc_ts_energy(log), ts_energy, places=8)

    def test_parse_orca_irc_table_values(self):
        """Test the energies and gradients read from the ORCA IRC iteration table"""
        points = parser.parse_irc_path(self._log('orca_hcn_irc_f'))
        self.assertAlmostEqual(points[0]['electronic_energy_hartree'], -93.357303, places=6)
        self.assertAlmostEqual(points[0]['max_gradient'], 0.013690, places=6)
        self.assertAlmostEqual(points[0]['rms_gradient'], 0.008148, places=6)
        self.assertAlmostEqual(points[-1]['electronic_energy_hartree'], -93.429644, places=6)
        ts = parser.parse_irc_traj(self._log('orca_hcn_irc_f'))[0]
        self.assertAlmostEqual(ts['coords'][0][0], 0.012677, places=5)

    def test_parse_orca_irc_without_a_usable_trajectory(self):
        """Test that a missing, empty or truncated trajectory raises instead of giving the TS geometry"""
        with open(os.path.join(os.path.dirname(self._log('orca_hcn_irc_f')), 'input_IRC_F_trj.xyz')) as f:
            lines = f.readlines()
        contents = {'missing': None,
                    'empty': '',
                    'cut between frames': ''.join(lines[:10]),
                    'cut inside a frame': ''.join(lines[:-1])}
        for case, content in contents.items():
            with self.subTest(case=case):
                log, trj = self._copy()
                if content is None:
                    os.remove(trj)
                else:
                    with open(trj, 'w') as f:
                        f.write(content)
                with self.assertRaises(ValueError):
                    parser.parse_geometry(log)
                with self.assertRaises(ValueError):
                    parser.parse_irc_path(log)

    def test_parse_orca_irc_that_failed_before_its_first_point(self):
        """Test an ORCA IRC log that holds no path point"""
        log = self._log('orca_hcn_irc_scf_failed')
        with self.assertRaises(ValueError):
            parser.parse_geometry(log)
        self.assertIsNone(parser.parse_irc_path(log))

    def test_parse_orca_start_geometry(self):
        """Test that the starting geometry of an ORCA log is its first geometry, for an IRC and an optimization"""
        for name in self.CASES:
            with self.subTest(name=name):
                log = self._log(name)
                self.assertEqual(parser.parse_irc_start_geometry(log), parser.parse_irc_traj(log)[0])
        opt_log = os.path.join(ARC_TESTING_PATH, 'orca_example_opt.log')
        with open(opt_log, 'r') as f:
            lines = f.readlines()
        header = next(i for i, line in enumerate(lines) if 'CARTESIAN COORDINATES (ANGSTROEM)' in line)
        start = parser.parse_irc_start_geometry(opt_log)
        for symbol, coords, line in zip(start['symbols'], start['coords'], lines[header + 2:]):
            self.assertEqual([symbol, *coords], [line.split()[0], *map(float, line.split()[1:])])
        self.assertEqual(start['symbols'], parser.parse_geometry(opt_log)['symbols'])
        self.assertFalse(almost_equal_coords(start, parser.parse_geometry(opt_log)))
        log, _ = self._copy()
        with open(log, 'w') as f:
            f.write('O   R   C   A\n')
        self.assertIsNone(parser.parse_irc_start_geometry(log))

    def test_parse_orca_irc_log_is_not_a_scan(self):
        """Test that an ORCA IRC log is read as an IRC trajectory and not as a rotor scan"""
        log = self._log('orca_hcn_irc_f')
        self.assertIsNone(parser.parse_1d_scan_coords(log))
        self.assertEqual(len(parser.parse_trajectory(log)), 24)


class TestReadLastQChemOptStep(unittest.TestCase):
    """
    Contains unit tests for reading the last optimization step of a Q-Chem output
    """

    LOG = os.path.join(ARC_TESTING_PATH, 'trsh', 'qchem', 'ts_max_cycles_near_converged.out')

    def setUp(self):
        """Read the lines of the output and make a directory for changed copies of it."""
        self.scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.scratch, ignore_errors=True)
        with open(self.LOG) as f:
            self.lines = f.readlines()

    def read(self, lines):
        """Read the last step of an output of the given lines."""
        path = os.path.join(self.scratch, 'output.out')
        with open(path, 'w') as f:
            f.writelines(lines)
        return read_last_opt_step(path)

    def test_the_gradient_belongs_to_the_last_geometry(self):
        """Test reading the last step, whose geometry is the one the general geometry parser returns"""
        xyz, gradient, limit = read_last_opt_step(self.LOG)
        self.assertEqual(xyz, parser.parse_geometry(self.LOG))
        self.assertEqual(xyz['coords'][0], (-0.6801674913, -0.6939556696, -1.0374342906))
        self.assertAlmostEqual(gradient, 2.09195591e-03)
        self.assertAlmostEqual(limit, 3e-04)

    def test_a_geometry_without_a_gradient_is_not_read(self):
        """Test that a geometry that follows the last gradient does not replace the geometry of that gradient"""
        starts = [i for i, line in enumerate(self.lines) if 'Standard Nuclear Orientation' in line]
        later = self.read(self.lines + self.lines[starts[0]:starts[0] + 12])
        self.assertEqual(later, read_last_opt_step(self.LOG))

    def test_the_table_of_the_earlier_optimizer(self):
        """Test reading the convergence table that ends with YES or NO"""
        xyz, gradient, limit = read_last_opt_step(os.path.join(ARC_TESTING_PATH, 'trsh', 'qchem', 'H2_opt.out'))
        self.assertEqual(xyz['symbols'], ('H', 'H'))
        self.assertAlmostEqual(gradient, 0.000095)
        self.assertAlmostEqual(limit, 0.0003)

    def test_an_output_without_a_readable_step(self):
        """Test that an output without a step, without a geometry, or with an overflown gradient has no last step"""
        self.assertIsNone(self.read([line for line in self.lines if 'Gradient' not in line]))
        self.assertIsNone(self.read([line for line in self.lines if 'Nuclear Orientation' not in line]))
        self.assertIsNone(self.read([line.replace('2.09195591e-03', '**********') for line in self.lines]))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
