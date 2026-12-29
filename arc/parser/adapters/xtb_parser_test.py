"""
Unit tests for the xTB parser's comparison of a job's mode list with its ``hessian`` file.
"""

import logging
import os
import shutil
import tempfile
import unittest

import numpy as np

from arc.common import ARC_TESTING_PATH, get_logger
from arc.job.trsh import trsh_ess_job, trsh_negative_freq
from arc.parser import parser
from arc.parser.adapters.xtb import XTBParser

XTB_MODES_PATH = os.path.join(ARC_TESTING_PATH, 'freq', 'xtb_modes')
CLHCL_LISTED = [56.10, 197.82, 594.92, 594.92]


class TestXTBParserLostImaginaryMode(unittest.TestCase):
    """
    Contains unit tests for xTB jobs whose mode list may have lost an imaginary mode.
    """

    def setUp(self):
        """
        A method that is run before each unit test in this class.
        """
        self.maxDiff = None
        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp_dir)

    @staticmethod
    def get_output_path(name: str) -> str:
        """
        Get the path of the output file of a stored job.

        Args:
            name (str): The folder name of the job.

        Returns: str
            The path.
        """
        return os.path.join(XTB_MODES_PATH, name, 'output.out')

    def copy_job(self, name: str, folder: str) -> str:
        """
        Copy the three files of a stored job into a folder of this test.

        Args:
            name (str): The folder name of the job.
            folder (str): The name of the new folder.

        Returns: str
            The path of the copied output file.
        """
        path = os.path.join(self.tmp_dir, folder)
        shutil.copytree(os.path.join(XTB_MODES_PATH, name), path)
        return os.path.join(path, 'output.out')

    def call_and_record(self, function, *args, **kwargs) -> tuple:
        """
        Call a function and collect the log records it makes.

        Args:
            function (Callable): The function to call.

        Returns: tuple
            The returned value, and the list of log records of all levels.
        """
        marker = 'start of the recorded call'
        with self.assertLogs(get_logger(), level=logging.DEBUG) as logs:
            get_logger().debug(marker)
            result = function(*args, **kwargs)
        return result, [record for record in logs.records if record.getMessage() != marker]

    def assert_refused(self, path: str, lowest: str, in_file: int, in_list: int):
        """
        Assert that a job has no frequencies, and that one error names the reason.

        Args:
            path (str): The path of the output file.
            lowest (str): The lowest lost mode, as it is written in the error.
            in_file (int): The number of imaginary modes in the ``hessian`` file.
            in_list (int): The number of imaginary modes in the list.
        """
        freqs, records = self.call_and_record(parser.parse_frequencies, path)
        self.assertIsNone(freqs)
        errors = [record.getMessage() for record in records if record.levelno == logging.ERROR]
        self.assertEqual(len(errors), 1)
        self.assertIn(path, errors[0])
        self.assertIn(f'{lowest} cm^-1', errors[0])
        self.assertIn(f'holds {in_file} imaginary', errors[0])
        self.assertIn(f'lists {in_list}', errors[0])

    def assert_listed(self, path: str, expected: list, level: int | None = None):
        """
        Assert that a job has its listed frequencies, and which log record says that they were not checked.

        Args:
            path (str): The path of the output file.
            expected (list): The listed frequencies.
            level (int, optional): The level of the only record that names the job's folder, ``None`` for no
                                   record of level WARNING or higher.
        """
        freqs, records = self.call_and_record(parser.parse_frequencies, path)
        self.assertIsNotNone(freqs)
        np.testing.assert_allclose(freqs, expected, atol=0.02)
        severe = [record.levelno for record in records if record.levelno >= logging.WARNING]
        self.assertEqual(severe, [level] if level is not None and level >= logging.WARNING else [])
        if level is not None:
            named = [record.levelno for record in records if os.path.dirname(path) in record.getMessage()]
            self.assertEqual(named, [level])

    def test_a_job_that_lost_an_imaginary_mode_has_no_frequencies(self):
        """Test that a linear geometry that is no minimum does not pass with a list of real modes"""
        self.assert_refused(self.get_output_path('ClHCl'), lowest='-1012.5', in_file=1, in_list=0)

    def test_a_job_that_lost_two_imaginary_modes_has_no_frequencies(self):
        """Test that both imaginary bends of a molecule held linear are counted"""
        self.assert_refused(self.get_output_path('H2O_linear'), lowest='-1886.8', in_file=2, in_list=0)

    def test_a_job_with_a_right_list_keeps_all_its_results(self):
        """Test that a minimum, a compressed linear molecule, and a listed imaginary mode are all accepted"""
        jobs = {'CO2': ([600.11, 600.11, 1425.06, 2593.59], (4, 3, 3)),
                'CO2_short': ([331.72, 331.94, 1657.46, 3019.16], (4, 3, 3)),
                'NH3_flat': ([-927.83, 1482.64, 1482.77, 3514.44, 3623.84, 3624.61], (6, 4, 3))}
        for name, (expected, shape) in jobs.items():
            with self.subTest(job=name):
                path = self.get_output_path(name)
                freqs, records = self.call_and_record(parser.parse_frequencies, path)
                (mode_freqs, modes), mode_records = self.call_and_record(parser.parse_normal_mode_displacement, path)
                zpe, zpe_records = self.call_and_record(parser.parse_zpe_correction, path)
                self.assertIsNotNone(freqs)
                np.testing.assert_allclose(freqs, expected, atol=0.02)
                self.assertIsNotNone(modes)
                np.testing.assert_allclose(mode_freqs, expected, atol=0.02)
                self.assertEqual(modes.shape, shape)
                self.assertIsNotNone(zpe)
                self.assertGreater(zpe, 0)
                self.assertEqual([record.getMessage() for record in records + mode_records + zpe_records
                                  if record.levelno >= logging.WARNING], [])

    def test_a_job_that_lost_an_imaginary_mode_has_no_modes_and_no_zero_point_energy(self):
        """Test that the modes and the zero-point energy are refused together with the frequencies"""
        for name in ['ClHCl', 'H2O_linear']:
            with self.subTest(job=name):
                path = self.get_output_path(name)
                modes, mode_records = self.call_and_record(parser.parse_normal_mode_displacement, path)
                zpe, zpe_records = self.call_and_record(parser.parse_zpe_correction, path)
                self.assertEqual([value is None for value in modes], [True, True])
                self.assertIsNone(zpe)
                for records in [mode_records, zpe_records]:
                    self.assertEqual([record.levelno for record in records if record.levelno >= logging.WARNING],
                                     [logging.ERROR])

    def test_a_job_with_no_list_beside_an_imaginary_mode_has_no_modes_and_no_zero_point_energy(self):
        """Test that an output with no mode list does not give the modes and the energy of a saddle point"""
        path = self.copy_job('NH3_flat', folder='no_list')
        with open(path, 'r') as f:
            lines = f.readlines()
        with open(path, 'w') as f:
            f.writelines([line for line in lines if 'eigval :' not in line])
        for function, expected in [(parser.parse_frequencies, None),
                                   (parser.parse_zpe_correction, None),
                                   (parser.parse_normal_mode_displacement, (None, None))]:
            result, records = self.call_and_record(function, path)
            if expected is None:
                self.assertIsNone(result)
            else:
                self.assertEqual([value is None for value in result], [True, True])
            errors = [record.getMessage() for record in records if record.levelno >= logging.WARNING]
            self.assertEqual(len(errors), 1)
            self.assertIn('holds 1 imaginary', errors[0])
            self.assertIn('lists 0', errors[0])

    def test_a_lost_mode_counts_only_when_it_is_under_the_noise_limit(self):
        """Test that a lost mode of -21 cm^-1 refuses the job, and one of -19 cm^-1 does not"""
        for lost, listed in [(21, ['1.16', '4.10', '12.34']), (19, ['1.05', '3.71', '11.16'])]:
            with self.subTest(lost_mode=-lost):
                path = self.copy_job('ClHCl', folder=f'scaled_{lost}')
                hessian_path = os.path.join(os.path.dirname(path), 'hessian')
                with open(hessian_path, 'r') as f:
                    header, *numbers = f.read().split()
                with open(hessian_path, 'w') as f:
                    f.write('\n'.join([header] + [repr(float(x) * (lost / 1012.5) ** 2) for x in numbers]) + '\n')
                with open(path, 'r') as f:
                    content = f.read()
                for old, new in zip(['56.10', '197.82', '594.92'], listed):
                    content = content.replace(old, new)
                with open(path, 'w') as f:
                    f.write(content)
                if lost == 21:
                    self.assert_refused(path, lowest='-21.0', in_file=1, in_list=0)
                else:
                    self.assert_listed(path, expected=[float(x) for x in listed + listed[-1:]])

    def test_a_job_without_a_whole_hessian_file_keeps_its_frequencies(self):
        """Test that an absent file is a debug record, and that a cut file is a warning"""
        path = self.copy_job('ClHCl', folder='absent')
        os.remove(os.path.join(os.path.dirname(path), 'hessian'))
        with self.subTest(hessian='absent'):
            self.assert_listed(path, expected=CLHCL_LISTED, level=logging.DEBUG)

        path = self.copy_job('ClHCl', folder='cut')
        hessian_path = os.path.join(os.path.dirname(path), 'hessian')
        with open(hessian_path, 'r') as f:
            lines = f.readlines()
        with open(hessian_path, 'w') as f:
            f.writelines(lines[:5])
        with self.subTest(hessian='cut'):
            self.assert_listed(path, expected=CLHCL_LISTED, level=logging.WARNING)

    def test_a_job_with_the_hessian_file_of_another_job_keeps_its_frequencies(self):
        """Test that a file that does not hold the listed modes is not used to judge them"""
        path = self.copy_job('ClHCl', folder='foreign')
        shutil.copyfile(os.path.join(XTB_MODES_PATH, 'CO2', 'hessian'),
                        os.path.join(os.path.dirname(path), 'hessian'))
        self.assert_listed(path, expected=CLHCL_LISTED, level=logging.WARNING)

    def test_troubleshooting_a_job_that_lost_an_imaginary_mode_does_not_end_the_run(self):
        """Test that troubleshooting the negative modes of a refused job gives nothing to do and raises nothing"""
        self.assertEqual(trsh_negative_freq(label='H2O', log_file=self.get_output_path('H2O_linear')),
                         ([], [], [], []))

    def test_a_refused_frequency_job_is_not_sent_again(self):
        """Test that an xTB frequency job that ended normally has no troubleshooting method left"""
        result = trsh_ess_job(label='H2O', level_of_theory='gfn2', server=None,
                              job_status={'status': 'done', 'keywords': list(), 'error': '', 'line': ''},
                              job_type='freq', software='xtb', fine=False, memory_gb=4, num_heavy_atoms=1,
                              cpu_cores=1, ess_trsh_methods=list())
        self.assertIs(result[-1], True)

    def test_the_modes_of_the_hessian_file_are_the_vibrations_of_the_molecule(self):
        """Test the units, the masses, and the projection on the minimum of a linear molecule"""
        xtb_parser = XTBParser(log_file_path=self.get_output_path('CO2'))
        _, modes = xtb_parser._get_hessian_file_modes(xyz=xtb_parser.parse_geometry_in_normal_mode_frame())
        modes = modes[np.argsort(np.abs(modes))]
        np.testing.assert_allclose(modes[:5], np.zeros(5), atol=0.1)
        np.testing.assert_allclose(modes[5:], [600.1, 600.1, 1425.1, 2593.6], atol=0.2)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
