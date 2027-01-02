#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.trsh.scan module
"""

import math
import os
import unittest
import unittest.mock
from types import SimpleNamespace

import arc.job.trsh as trsh
from arc.common import ARC_TESTING_PATH
from arc.parser.parser import parse_1d_scan_energies
from arc.species.converter import str_to_xyz
from arc.species.vectors import calculate_dihedral_angle

QCHEM_SCAN_LOG = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'QChem_methanol', 'scan_nosym.out')
ORCA_SCAN_LOG = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'orca', 'dft.txt')


class TestTrsh(unittest.TestCase):
    """
    Contains unit tests for the arc.job.trsh.scan module
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None

    def test_scan_quality_check(self):
        """Test scan quality check for 1D rotor"""
        log_file = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'CH2OOH.out')
        # Case 1: non-smooth scan which troubleshot once
        case1 = {'label': 'CH2OOH',
                 'pivots': [1, 2],
                 'energies': parse_1d_scan_energies(log_file_path=log_file)[0],
                 'scan_res': 4.0,
                 'used_methods': None,
                 'log_file': log_file,
                 }
        invalidate, invalidation_reason, message, actions = trsh.scan_quality_check(**case1)
        self.assertTrue(invalidate)
        self.assertEqual(
            invalidation_reason, 'Significant difference observed between consecutive conformers')
        expect_message = 'Rotor scan of CH2OOH between pivots [1, 2] is inconsistent between ' \
                         'two consecutive conformers.\nInconsistent consecutive conformers and ' \
                         'problematic internal coordinates:\nconformer # 80 / # 81        D3, D2\n' \
                         'ARC will attempt to troubleshoot this rotor scan.'
        self.assertEqual(message, expect_message)
        self.assertEqual(len(actions.keys()), 1)
        self.assertIn('freeze', actions)
        self.assertIn([5, 1, 2, 3], actions['freeze'])
        self.assertIn([2, 1, 4, 5], actions['freeze'])

        # Case 2: Lower conformer
        log_file = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'COCCOO.out')
        case2 = {'label': 'COCCOO',
                 'pivots': [2, 5],
                 'energies': parse_1d_scan_energies(log_file_path=log_file)[0],
                 'scan_res': 8.0,
                 'used_methods': None,
                 'log_file': log_file,
                 }
        invalidate, invalidation_reason, message, actions = trsh.scan_quality_check(**case2)
        self.assertTrue(invalidate)
        self.assertEqual(
            invalidation_reason, 'Another conformer for COCCOO exists which is 4.60 kJ/mol lower.')
        expect_message = 'Species COCCOO is not oriented correctly around pivots [2, 5], ' \
                         'searching for a better conformation...'
        self.assertEqual(message, expect_message)
        xyz = {'symbols': ('O', 'O', 'O', 'C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
               'isotopes': (16, 16, 16, 12, 12, 12, 1, 1, 1, 1, 1, 1, 1, 1),
               'coords': ((-1.639663, -0.368391, -0.311199), (1.930494, -0.414242, 0.395362),
                          (2.336326, 0.860359, -0.182795), (-0.455544, 0.118546, 0.291877),
                          (0.685253, -0.766654, -0.191387), (-2.786077, 0.380303, 0.038396),
                          (-0.519751, 0.071124, 1.38908), (-0.265861, 1.161629, 0.004955),
                          (0.524003, -1.798434, 0.134335), (0.752145, -0.745698, -1.283946),
                          (-3.635246, -0.06902, -0.477369), (-2.971297, 0.353777, 1.121854),
                          (-2.692729, 1.430409, -0.273456), (3.12969, 0.581231, -0.659714))}
        self.assertEqual(actions, {'change conformer': xyz})

        # Case 3: Lower conformer of a TS, and a scan log whose geometries cannot be parsed
        log_file = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'OOC1CCOCO1.out')
        energies = parse_1d_scan_energies(log_file_path=log_file)[0]
        energies[0] += 3
        energies[-1] += 3
        case3 = {'label': 'OOC1CCOCO1',
                 'pivots': [3, 4],
                 'energies': energies,
                 'scan_res': 10.0,
                 'used_methods': None,
                 'log_file': log_file,
                 'species': SimpleNamespace(is_ts=True),
                 }
        _, _, _, actions = trsh.scan_quality_check(**case3)
        self.assertAlmostEqual(calculate_dihedral_angle(actions['change conformer'], [6, 3, 4, 16], index=1),
                               279.44, places=1)
        with unittest.mock.patch('arc.job.trsh.scan.parse_1d_scan_coords', return_value=None):
            invalidate, _, _, actions = trsh.scan_quality_check(**case3)
        self.assertTrue(invalidate)
        self.assertEqual(actions, {})

    def test_scan_quality_check_after_a_conformer_change(self):
        """Test that a rough scan is troubleshot if the rotor's earlier methods include a conformer change"""
        energies = [0.0, 1.0, 2.0, 9.0, 2.0, 1.0, 0.5, 1.0, 0.0]
        invalidate, _, _, actions = trsh.scan_quality_check(
            label='spc', pivots=[1, 2], energies=energies,
            used_methods=[{'change conformer': {'symbols': ('H',)}}, {'scan_trsh': '', 'scan_res': 4.0}])
        self.assertTrue(invalidate)
        self.assertEqual(actions, {'inc_res': None, 'freeze': 'all'})

    def test_trsh_scan_job(self):
        """Test troubleshooting problematic 1D rotor scan"""
        case = {
            "label": "CH2OOH",
            "scan_res": 4.0,
            "scan": [4, 1, 2, 3],
            "scan_list": [[4, 1, 2, 3], [1, 2, 3, 6]],
            "methods": {"freeze": [[5, 1, 2, 3], [2, 1, 4, 5]]},
            "log_file": os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'CH2OOH.out'),
        }
        scan_trsh, scan_res = trsh.trsh_scan_job(**case)
        self.assertEqual(scan_trsh, "D 5 4 1 2 F\nD 1 2 3 6 F\nB 2 3 F\n")
        self.assertEqual(scan_res, 4.0)

    @staticmethod
    def two_rotor_xyz() -> dict:
        """
        Get the xyz of a chain of five atoms with a rotor about the 2-3 bond, scanned by the torsion 1-2-3-4, and a
        rotor about the 3-4 bond, whose torsion 2-3-4-5 has a dihedral of 60 degrees.
        """
        phi = math.radians(60.0)
        return str_to_xyz(f'C 1.5 0.0 -1.5\nC 1.5 0.0 0.0\nC 0.0 0.0 0.0\nC 0.0 0.0 1.5\n'
                          f'C {1.5 * math.cos(phi):.6f} {1.5 * math.sin(phi):.6f} 1.5')

    def test_trsh_scan_job_freezes_the_other_torsions_of_a_qchem_scan(self):
        """Test that freezing all other torsions of a Q-Chem scan holds them at their values in the initial geometry
        of the scan, and that the scan resolution is still increased"""
        scan_trsh, scan_res = trsh.trsh_scan_job(label='spc', scan_res=8.0, scan=[1, 2, 3, 4],
                                                 scan_list=[[1, 2, 3, 4], [2, 3, 4, 5]],
                                                 methods={'inc_res': None, 'freeze': 'all'},
                                                 log_file=QCHEM_SCAN_LOG, xyz=self.two_rotor_xyz())
        self.assertEqual(scan_trsh, 'tors 2 3 4 5 60.00\n')
        self.assertEqual(scan_res, 4)

    def test_trsh_scan_job_does_not_freeze_what_the_ess_cannot_write(self):
        """Test that the freeze method of a scan whose constraints cannot be written, an ORCA scan, a Q-Chem scan
        without its geometry, and a Q-Chem scan whose other rotor is a multidimensional scan or has an atom index out of
        the geometry, is logged and not applied, does not raise, and leaves the resolution method"""
        cases = [(ORCA_SCAN_LOG, self.two_rotor_xyz(), [2, 3, 4, 5]),
                 (QCHEM_SCAN_LOG, None, [2, 3, 4, 5]),
                 (QCHEM_SCAN_LOG, self.two_rotor_xyz(), [[2, 3, 4, 5], [1, 2, 3, 4]]),
                 (QCHEM_SCAN_LOG, self.two_rotor_xyz(), [2, 3, 4, 9]),
                 ]
        for log_file, xyz, other_rotor in cases:
            for methods, expected_scan_res in (({'inc_res': None, 'freeze': 'all'}, 4), ({'freeze': 'all'}, 8.0)):
                with self.subTest(log_file=log_file, xyz=xyz, other_rotor=other_rotor, methods=methods):
                    with self.assertLogs('arc', level='WARNING') as logs:
                        scan_trsh, scan_res = trsh.trsh_scan_job(label='spc', scan_res=8.0, scan=[1, 2, 3, 4],
                                                                 scan_list=[[1, 2, 3, 4], other_rotor],
                                                                 methods=methods, log_file=log_file, xyz=xyz)
                    self.assertEqual(scan_trsh, '')
                    self.assertEqual(scan_res, expected_scan_res)
                    self.assertIn('Not freezing internal coordinates', '\n'.join(logs.output))


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
