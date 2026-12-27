#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for ARC's statmech.arkane_hessian module
"""

import os
import shutil
import tempfile
import unittest

from arc.common import ARC_TESTING_PATH, read_yaml_file
from arc.job.env_run import rmg_env_command
from arc.job.local import execute_command
from arc.statmech.arkane_hessian import check_arkane_hessian

FREQ_DIR = os.path.join(ARC_TESTING_PATH, 'freq')
H2O2_DIR = os.path.join(ARC_TESTING_PATH, 'restart', '1_restart_thermo', 'calcs')

PROGRAM_LINES = {'orca': '                              * O   R   C   A *\n',
                 'molpro': ' ***  PROGRAM SYSTEM MOLPRO  ***\n',
                 'psi4': 'Psi4: An Open-Source Package\n',
                 'qchem': 'Welcome to Q-Chem, QChem\n',
                 'terachem': 'TeraChem\n',
                 'xtb': 'x T B\n'}

GEOMETRY_LINES = {'orca': 'CARTESIAN COORDINATES (ANGSTROEM)\n---------------------------------\n'
                          ' O 0.0 0.0 0.0\n O 0.0 0.0 1.4\n\n',
                  'molpro': ' ATOMIC COORDINATES\n',
                  'psi4': '       Center              X                  Y                   Z               Mass\n',
                  'qchem': ' Standard Nuclear Orientation (Angstroms)\n',
                  'terachem': '****** *** Reference Geometry *** ******\n',
                  'xtb': '$coord\n 0.0 0.0 0.0 o\n 0.0 0.0 2.6 o\n$end\n'}

ZERO_POINT_LINES = {'orca': 'Zero point energy                ...      0.02640000 Eh      16.57 kcal/mol\n',
                    'molpro': ' Electronic Energy at 0 [K]:  -151.0  H\n',
                    'psi4': '  Correction ZPE      16.5 [kcal/mol]\n',
                    'qchem': ' Zero point vibrational energy:  16.5 kcal/mol\n',
                    'terachem': 'Vibrational zero-point energy (ZPE) = 69000.0 J/mol = 0.0264 AU\n',
                    'xtb': '         :: zero point energy           0.026400000000 Eh   ::\n'}

ARKANE_READER_SCRIPT = """
import sys

import yaml

from arkane.ess import ess_factory

results = dict()
for path in sys.argv[2:]:
    try:
        log = ess_factory(path)
    except Exception as e:
        results[path] = 'unidentified' if type(e).__name__ == 'InputError' else 'raises'
        continue
    try:
        log.load_conformer(symmetry=1, spin_multiplicity=1, optical_isomers=1)
        if len(log.load_geometry()[1]) > 1:
            log.load_zero_point_energy()
        results[path] = 'none' if log.load_force_constant_matrix() is None else 'matrix'
    except Exception:
        results[path] = 'raises'
with open(sys.argv[1], 'w') as f:
    yaml.safe_dump(results, f)
"""


def write_log_without_force_constants(source: str, directory: str) -> str:
    """
    Copy a Gaussian frequency log, renaming the header of its printed Cartesian force constant matrix.

    Args:
        source (str): The path of the log.
        directory (str): The directory to write the copy into.

    Returns:
        str: The path of the copy.
    """
    with open(source, 'r') as f:
        content = f.read()
    path = os.path.join(directory, f'no_fc_{os.path.basename(source)}')
    with open(path, 'w') as f:
        f.write(content.replace('Force constants in Cartesian coordinates', 'Hidden constants'))
    return path


def complete_log(program: str) -> str:
    """
    Make the content of a minimal log of a program that names it and holds a geometry and a zero-point energy.

    Args:
        program (str): A key of ``PROGRAM_LINES``.

    Returns:
        str: The content.
    """
    return PROGRAM_LINES[program] + GEOMETRY_LINES[program] + ZERO_POINT_LINES[program]


def write_xtb_log_with_zero_point_energy(directory: str) -> str:
    """
    Copy an xTB ``--ohess`` log, which holds a geometry, and append a zero-point energy.

    Args:
        directory (str): The directory to write the copy into.

    Returns:
        str: The path of the copy.
    """
    with open(os.path.join(FREQ_DIR, 'CO2_xtb.out'), 'r') as f:
        content = f.read()
    path = os.path.join(directory, 'ohess_xtb.out')
    with open(path, 'w') as f:
        f.write(content + ZERO_POINT_LINES['xtb'])
    return path


def write_gaussian_log(path: str, n_atoms: int, route: str, iop: bool = False, matrix: bool = True,
                       end: str | None = ' Normal termination of Gaussian 16', zpe: bool = True) -> str:
    """
    Write a minimal Gaussian log holding a route, a geometry, a zero-point energy, a force constant matrix header,
    and a last line.

    Args:
        path (str): The path to write.
        n_atoms (int): The number of atoms.
        route (str): The route section line.
        iop (bool, optional): Whether to print ``2/9=2000``.
        matrix (bool, optional): Whether to print the force constant matrix header.
        end (str | None, optional): The last line, none if ``None``.
        zpe (bool, optional): Whether to print the zero-point energy.

    Returns:
        str: The path.
    """
    dashes = ' ' + '-' * 69
    lines = [' Entering Gaussian System', f' {route}']
    if iop:
        lines.append(' 2/9=2000')
    lines += [' Input orientation:', dashes, ' Center Atomic Atomic Coordinates', ' Number Number Type X Y Z', dashes]
    lines += [f' {i + 1} 6 0 {float(i):.6f} 0.000000 0.000000' for i in range(n_atoms)]
    lines += [dashes]
    if zpe:
        lines.append(' Zero-point correction=                           0.026400 (Hartree/Particle)')
    if matrix:
        lines.append(' Force constants in Cartesian coordinates:')
    if end:
        lines.append(end)
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return path


class TestCheckArkaneHessian(unittest.TestCase):
    """
    Contains unit tests for telling whether Arkane reads a force constant matrix from a frequency log.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.tmpdir = tempfile.mkdtemp(prefix='test_arkane_hessian_')
        cls.addClassCleanup(shutil.rmtree, cls.tmpdir, ignore_errors=True)

    def write(self, name: str, content: str) -> str:
        """
        Write a file into a new subdirectory of the temporary directory.

        Args:
            name (str): The file name.
            content (str): The content.

        Returns:
            str: The path.
        """
        path = os.path.join(tempfile.mkdtemp(dir=self.tmpdir), name)
        with open(path, 'w') as f:
            f.write(content)
        return path

    def readable_logs(self) -> list[str]:
        """
        Get logs Arkane reads a matrix from.

        Returns:
            list[str]: The paths.
        """
        orca_dir = tempfile.mkdtemp(dir=self.tmpdir)
        shutil.copytree(os.path.join(FREQ_DIR, 'orca_hessian_h2o'), orca_dir, dirs_exist_ok=True)
        with open(os.path.join(orca_dir, 'output.out'), 'a') as f:
            f.write(ZERO_POINT_LINES['orca'])
        return [os.path.join(FREQ_DIR, name) for name in
                ('nC3H7.out', 'C2H6_freq_QChem.out', 'CH2O_freq_molpro.out', 'ethylamine_freq_terachem_output.out')] \
            + [os.path.join(orca_dir, 'output.out'),
               os.path.join(H2O2_DIR, 'freq_a19031.out'),
               write_gaussian_log(os.path.join(self.tmpdir, 'large_iop.out'), 14, '#P opt freq', iop=True),
               write_gaussian_log(os.path.join(self.tmpdir, 'large_freq_only.out'), 14, '#P freq'),
               write_gaussian_log(os.path.join(self.tmpdir, 'small_opt.out'), 13, '#P opt freq')]

    def unreadable_logs(self) -> list[str]:
        """
        Get logs Arkane gets no matrix from.

        Returns:
            list[str]: The paths.
        """
        return [write_log_without_force_constants(os.path.join(H2O2_DIR, 'freq_a19031.out'), self.tmpdir),
                write_xtb_log_with_zero_point_energy(self.tmpdir),
                write_gaussian_log(os.path.join(self.tmpdir, 'no_matrix.out'), 4, '#P freq', matrix=False)]

    def stopping_logs(self) -> list[str]:
        """
        Get logs Arkane stops with an error on.

        Returns:
            list[str]: The paths.
        """
        two_hess = self.write('freq.log', complete_log('orca'))
        for name in ('input.hess', 'other.hess'):
            with open(os.path.join(os.path.dirname(two_hess), name), 'w') as f:
                f.write('$hessian\n')
        return [os.path.join(FREQ_DIR, 'orca_example_freq.log'),
                two_hess,
                os.path.join(FREQ_DIR, 'orca_hessian_h2o', 'output.out'),
                os.path.join(H2O2_DIR, 'sp_a19032.out'),
                os.path.join(FREQ_DIR, 'CO2_xtb.out'),
                os.path.join(FREQ_DIR, 'TS_NH2+N2H3_xtb.out'),
                os.path.join(ARC_TESTING_PATH, 'statmech', 'iC3H7_xtb', 'freq_a1597', 'output.out'),
                os.path.join(FREQ_DIR, 'CH2O_freq_terachem.dat'),
                os.path.join(ARC_TESTING_PATH, 'sp', 'formaldehyde_sp_terachem_output.out'),
                os.path.join(ARC_TESTING_PATH, 'sp', 'formaldehyde_sp_terachem_results.dat'),
                os.path.join(ARC_TESTING_PATH, 'sp', 'psi4_mrcc.dat'),
                os.path.join(ARC_TESTING_PATH, 'trsh', 'gaussian', 'maxsteps.out'),
                os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'TS_errored.out'),
                os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'l103_err.out'),
                write_gaussian_log(os.path.join(self.tmpdir, 'no_zpe.out'), 4, '#P freq', zpe=False),
                write_gaussian_log(os.path.join(self.tmpdir, 'matrix_error.out'), 4, '#P freq',
                                   end=' Error termination via Lnk1e in /g16/l502.exe'),
                write_gaussian_log(os.path.join(self.tmpdir, 'matrix_unterminated.out'), 4, '#P freq', end=None),
                write_gaussian_log(os.path.join(self.tmpdir, 'large_opt.out'), 14, '#P opt freq'),
                write_gaussian_log(os.path.join(self.tmpdir, 'no_atoms.out'), 0, '#P freq'),
                write_gaussian_log(os.path.join(self.tmpdir, 'unterminated.out'), 4, '#P freq', matrix=False,
                                   end=None),
                write_gaussian_log(os.path.join(self.tmpdir, 'error.out'), 4, '#P freq', matrix=False,
                                   end=' Error termination via Lnk1e in /g16/l502.exe')]

    def test_readable_logs(self):
        """Test the logs of each program that Arkane reads a force constant matrix from"""
        for path in self.readable_logs():
            with self.subTest(path=path):
                result = check_arkane_hessian(path)
                self.assertIs(result.usable, True)
                self.assertIs(result.stops, False)

    def test_unreadable_logs(self):
        """Test the logs Arkane gets no force constant matrix from, with a reason that names no directory"""
        for path in self.unreadable_logs():
            with self.subTest(path=path):
                result = check_arkane_hessian(path)
                self.assertIs(result.usable, False)
                self.assertIs(result.stops, False)
                self.assertTrue(result.reason)
                self.assertNotIn(os.path.dirname(path), result.reason)

    def test_stopping_logs(self):
        """Test the logs Arkane stops with an error on, which are told apart from those it gets no matrix from"""
        for path in self.stopping_logs():
            with self.subTest(path=path):
                result = check_arkane_hessian(path)
                self.assertIs(result.stops, True)
                self.assertIsNone(result.usable)
                self.assertTrue(result.reason)
                self.assertNotIn(os.path.dirname(path), result.reason)

    def test_error_checks_of_each_program(self):
        """Test that Arkane stops on a log which fails its error check of the program"""
        orca, molpro, psi4, qchem, terachem, xtb = (complete_log(program) for program in
                                                    ('orca', 'molpro', 'psi4', 'qchem', 'terachem', 'xtb'))
        for name, content, stops in [
                ('orca', f'{orca}ORCA finished by error termination in SCF\n', True),
                ('orca', f'{orca}****ORCA TERMINATED NORMALLY****\n', False),
                ('molpro', f'{molpro} ? No convergence\n', True),
                ('molpro', f'{molpro} ? No convergence\n Variable memory released\n', False),
                ('psi4', psi4, True),
                ('psi4', f'{psi4}Fatal Error\n*** Psi4 exiting successfully.\n', True),
                ('psi4', f'{psi4}*** Psi4 exiting successfully.\n', False),
                ('qchem', f'{qchem} SCF failed to converge\n', True),
                ('qchem', f'{qchem} DIIS error below 1.0E-08\n', False),
                ('terachem', f'{terachem}ERROR: bad multiplicity\n', True),
                ('terachem', terachem, False),
                ('xtb', f'{xtb}abnormal termination of xtb\n', True),
                ('xtb', xtb, False)]:
            with self.subTest(name=name, content=content):
                path = self.write('freq.out', content)
                if name == 'orca':
                    with open(os.path.join(os.path.dirname(path), 'input.hess'), 'w') as f:
                        f.write('$orca_hessian_file\n')
                result = check_arkane_hessian(path)
                self.assertIs(result.stops, stops)
                self.assertIs(result.usable, None if stops else False)

    def test_logs_without_geometry_or_zero_point_energy(self):
        """Test that Arkane stops on a log of each program which lacks a geometry or a zero-point energy"""
        for program in PROGRAM_LINES:
            for content, why in [(PROGRAM_LINES[program] + ZERO_POINT_LINES[program], 'no geometry'),
                                 (PROGRAM_LINES[program] + GEOMETRY_LINES[program], 'no zero-point energy')]:
                with self.subTest(program=program, why=why):
                    if program == 'psi4':
                        content += '*** Psi4 exiting successfully.\n'
                    result = check_arkane_hessian(self.write('freq.out', content))
                    self.assertIs(result.stops, True)
                    self.assertIn(why, result.reason)

    def test_undetermined(self):
        """Test that a missing, unreadable or unidentified log gives None with a reason"""
        undecodable = os.path.join(self.tmpdir, 'binary.out')
        with open(undecodable, 'wb') as f:
            f.write(b'\xff\xfe\x00\x81')
        for path in ('', os.path.join(self.tmpdir, 'absent.out'), self.tmpdir, undecodable,
                     os.path.join(FREQ_DIR, 'output.yml')):
            with self.subTest(path=path):
                result = check_arkane_hessian(path)
                self.assertIsNone(result.usable)
                self.assertTrue(result.reason)

    def test_gaussian_without_input_orientation(self):
        """Test a Gaussian log without an input orientation, which Arkane stops on"""
        path = self.write('no_orientation.out', ' Entering Gaussian System\n #P freq\n'
                                                ' Force constants in Cartesian coordinates:\n')
        self.assertIs(check_arkane_hessian(path).stops, True)

    def test_psi4_and_qchem_headers(self):
        """Test the Psi4 and Q-Chem matrix headers"""
        for header, content, expected in [
                ('Psi4', f'{complete_log("psi4")}  Force constants in mass-weighted Cartesian coordinates\n', True),
                ('Psi4', complete_log('psi4'), False),
                ('QChem', f'{complete_log("qchem")} Hessian of the SCF Energy\n', True),
                ('QChem', f'{complete_log("qchem")} Final Hessian.\n', True),
                ('QChem', f'{complete_log("qchem")} VIBRATIONAL ANALYSIS\n', False)]:
            with self.subTest(header=header, content=content):
                if header == 'Psi4':
                    content += '*** Psi4 exiting successfully.\n'
                self.assertIs(check_arkane_hessian(self.write('freq.out', content)).usable, expected)

    def test_orca_hess_files(self):
        """Test that exactly one .hess file beside an ORCA log, holding $hessian, is needed"""
        log = complete_log('orca')
        for files, expected, stops in [({}, None, True),
                                       ({'input.hess': '$hessian\n'}, True, False),
                                       ({'input.hess': '$orca_hessian_file\n'}, False, False),
                                       ({'input.hess': '$hessian\n', 'freq.hess': '$hessian\n'}, None, True)]:
            with self.subTest(files=files):
                path = self.write('freq.log', log)
                for name, content in files.items():
                    with open(os.path.join(os.path.dirname(path), name), 'w') as f:
                        f.write(content)
                result = check_arkane_hessian(path)
                self.assertIs(result.usable, expected)
                self.assertIs(result.stops, stops)

    def test_agrees_with_arkane(self):
        """Test that ARC's answer matches what Arkane's own readers do on the same logs"""
        script = self.write('read.py', ARKANE_READER_SCRIPT)
        results_path = os.path.join(os.path.dirname(script), 'results.yml')
        undetermined = [os.path.join(FREQ_DIR, 'output.yml')]
        paths = self.readable_logs() + self.unreadable_logs() + self.stopping_logs() + undetermined
        command = rmg_env_command(py_args=[script, results_path] + paths, cwd=os.path.dirname(script))
        _, stderr = execute_command(command=command, shell=True, executable='/bin/bash', no_fail=True)
        self.assertTrue(os.path.isfile(results_path), stderr)
        results = read_yaml_file(results_path)
        for path in paths:
            with self.subTest(path=path):
                result = check_arkane_hessian(path)
                if result.stops:
                    allowed = ['raises']
                    if 'xtb' in path:
                        allowed.append('unidentified')
                    self.assertIn(results[path], allowed)
                elif result.usable is None:
                    self.assertEqual(results[path], 'unidentified')
                elif result.usable:
                    self.assertEqual(results[path], 'matrix')
                else:
                    allowed = ['none']
                    if path.endswith('_xtb.out'):
                        allowed.append('unidentified')
                    self.assertIn(results[path], allowed)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
