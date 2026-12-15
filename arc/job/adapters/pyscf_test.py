#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.job.adapters.pyscf_adapter module.

The adapter tests verify IO and logic without executing PySCF (the engine runs in the separate
``pyscf_env`` conda environment, which is absent from ARC's CI env). The engine script
(``pyscf_script.py``) is tested in ARC's environment with fake PySCF modules and mean-field
objects, and end to end through the interpreter at ``PYSCF_PYTHON`` when that one imports PySCF.
"""

import importlib.util
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from arc.common import read_yaml_file, save_yaml_file
from arc.constants import E_h_kJmol
from arc.job.adapters.pyscf_adapter import PYSCF_LOG_FILE_NAME, PYSCF_SCRIPT_PATH, PySCFAdapter
from arc.level import Level
from arc.parser.adapters.yaml import CARTESIAN_CONVENTION, YAMLParser
from arc.parser.parser import determine_ess_software
from arc.settings.settings import PYSCF_PYTHON
from arc.species.species import ARCSpecies

HAS_PYSCF = importlib.util.find_spec('pyscf') is not None

PYSCF_IMPORT_PROBE_TIMEOUT = 120


def pyscf_env_can_import() -> bool:
    """
    Determine whether the interpreter configured as ``PYSCF_PYTHON`` can import PySCF.

    ``PYSCF_PYTHON`` is a configured path, and a path being set does not mean that the
    environment it points at has PySCF installed, so the imports are attempted once rather
    than inferred from the setting. The modules probed are those ``pyscf_script`` imports
    at module level, which excludes the geometry optimization solver.

    Returns:
        bool: Whether that interpreter imports PySCF successfully.
    """
    if PYSCF_PYTHON is None:
        return False
    try:
        completed = subprocess.run([PYSCF_PYTHON, '-c',
                                    'from pyscf import dft, gto, lib; from pyscf.hessian import thermo'],
                                   capture_output=True,
                                   timeout=PYSCF_IMPORT_PROBE_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


PYSCF_ENV_AVAILABLE = pyscf_env_can_import()
PYSCF_SCHEMA_VERSION = 2
WATER_XYZ = {'symbols': ('O', 'H', 'H'),
             'isotopes': (16, 1, 1),
             'coords': ((0.0, 0.0, 0.1173),
                        (0.0, 0.7572, -0.4692),
                        (0.0, -0.7572, -0.4692))}
ANSI_ESCAPE = '\x1b['


def read_text(path: str) -> str:
    """
    Read a text file.

    Args:
        path (str): The path to the file.

    Returns:
        str: The file content.
    """
    with open(path, 'r') as f:
        return f.read()


def load_pyscf_script_with_fake_pyscf() -> types.ModuleType:
    """
    Load ``pyscf_script.py`` as a module of its own, with fake ``pyscf`` modules in place of PySCF and with
    gpu4pyscf absent. The fake modules supply only the names the script reads at import time and the logger
    levels; tests replace the parts of the script that would call into PySCF.

    Returns:
        types.ModuleType: The loaded script.
    """
    fake_logger = types.ModuleType('pyscf.lib.logger')
    fake_logger.QUIET, fake_logger.WARN, fake_logger.NOTE, fake_logger.INFO, fake_logger.DEBUG = 0, 2, 3, 4, 5
    fake_logger.warn = lambda *args, **kwargs: None
    fake_logger.info = lambda *args, **kwargs: None
    fake_lib = types.ModuleType('pyscf.lib')
    fake_lib.logger = fake_logger
    fake_lib.num_threads = lambda n: n
    fake_hessian = types.ModuleType('pyscf.hessian')
    fake_hessian.thermo = types.SimpleNamespace(
        harmonic_analysis=lambda mol, hess: {'freq_wavenumber': [], 'norm_mode': []})
    fake_pyscf = types.ModuleType('pyscf')
    fake_pyscf.__version__ = '2.13.1'
    fake_pyscf.dft = types.ModuleType('pyscf.dft')
    fake_pyscf.gto = types.ModuleType('pyscf.gto')
    fake_pyscf.lib = fake_lib
    fake_pyscf.hessian = fake_hessian
    fake_modules = {'pyscf': fake_pyscf, 'pyscf.dft': fake_pyscf.dft, 'pyscf.gto': fake_pyscf.gto,
                    'pyscf.lib': fake_lib, 'pyscf.lib.logger': fake_logger, 'pyscf.hessian': fake_hessian,
                    'gpu4pyscf': None}
    with patch.dict(sys.modules, fake_modules):
        spec = importlib.util.spec_from_file_location('pyscf_script_with_fake_pyscf', PYSCF_SCRIPT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class FakeMol(object):
    """A molecule with the attributes and methods pyscf_script reads from a ``gto.Mole``."""

    def __init__(self, coords=None, stdout=None):
        self.coords = np.array(coords if coords is not None else WATER_XYZ['coords'], dtype=float)
        self.basis = 'sto-3g'
        self.stdout = stdout

    def atom_coords(self, unit='Bohr'):
        """The coordinates, here in Angstrom whatever the unit."""
        return self.coords


class FakeMeanField(object):
    """A mean-field object whose SCF outcome is set rather than computed."""

    def __init__(self, mol=None, converged=True, e_tot=-75.0, cycles=7, xc='b3lyp'):
        self.mol = mol or FakeMol()
        self.converged = converged
        self.e_tot = e_tot
        self.cycles = cycles
        self.xc = xc
        self.grids = types.SimpleNamespace(level=3)
        self.nlcgrids = types.SimpleNamespace(level=1)
        self.kernel_calls = 0
        self.hessian_calls = 0

    def kernel(self):
        """Run the (fake) SCF."""
        self.kernel_calls += 1
        return self.e_tot

    def do_nlc(self):
        """No nonlocal correlation."""
        return False

    def dip_moment(self, unit='Debye', verbose=0):
        """A dipole of 1.5 Debye."""
        return np.array([0.0, 0.0, 1.5])

    def Hessian(self):
        """A Hessian object whose kernel returns zeros."""
        self.hessian_calls += 1
        n_atoms = len(self.mol.coords)
        return types.SimpleNamespace(kernel=lambda: np.zeros((n_atoms, n_atoms, 3, 3)))


def fake_geometric_solver(kernel) -> dict:
    """
    The ``sys.modules`` entries that make ``kernel`` pyscf's ``geometric_solver.kernel``.

    Args:
        kernel: The function to import as ``pyscf.geomopt.geometric_solver.kernel``.

    Returns:
        dict: The module entries.
    """
    solver = types.ModuleType('pyscf.geomopt.geometric_solver')
    solver.kernel = kernel
    geomopt = types.ModuleType('pyscf.geomopt')
    geomopt.geometric_solver = solver
    pyscf = sys.modules.get('pyscf') or types.ModuleType('pyscf')
    return {'pyscf': pyscf, 'pyscf.geomopt': geomopt, 'pyscf.geomopt.geometric_solver': solver}


class TestPySCFScriptWithFakePySCF(unittest.TestCase):
    """
    Tests of pyscf_script's job flow and logging with fake PySCF modules and mean-field objects, so they run
    where PySCF is not installed.
    """

    @classmethod
    def setUpClass(cls):
        """Load the script once with fake PySCF modules."""
        cls.script = load_pyscf_script_with_fake_pyscf()

    def setUp(self):
        """Give each test a work directory of its own."""
        self.work_dir = tempfile.mkdtemp(prefix='test_pyscf_script_')
        self.addCleanup(shutil.rmtree, self.work_dir, ignore_errors=True)

    def input_dict(self, job_type: str, **settings) -> dict:
        """An input.yml content for water at b3lyp/sto-3g."""
        return {'job_type': job_type, 'xyz': WATER_XYZ, 'charge': 0, 'multiplicity': 1,
                'settings': {'method': 'b3lyp', 'basis': 'sto-3g', **settings}}

    def run_opt_job(self, first_mf, opt_mf, opt_converged, **settings) -> dict:
        """Run an opt job whose first SCF gives ``first_mf``, whose optimization reports ``opt_converged``, and
        whose SCF at the last geometry gives ``opt_mf``."""
        solver_calls = list()

        def kernel(mf, maxsteps=None, **kwargs):
            solver_calls.append(dict(kwargs, maxsteps=maxsteps))
            return opt_converged, opt_mf.mol

        with patch.object(self.script, 'build_mol', return_value=first_mf.mol), \
                patch.object(self.script, 'make_mf', side_effect=[first_mf, opt_mf]), \
                patch.dict(sys.modules, fake_geometric_solver(kernel)):
            output = self.script.run_job(self.input_dict('opt', **settings), self.work_dir)
        self.solver_calls = solver_calls
        return output

    def test_an_optimization_that_did_not_converge_fails(self):
        """An optimization that stopped at maxsteps is a failed job that states it did not converge."""
        opt_mf = FakeMeanField(mol=FakeMol(coords=np.array(WATER_XYZ['coords']) * 1.01), e_tot=-75.2, cycles=4)
        output = self.run_opt_job(FakeMeanField(e_tot=-75.1), opt_mf, False, maxsteps=3)
        self.assertEqual(self.solver_calls[0]['maxsteps'], 3)
        self.assertFalse(output['success'])
        self.assertEqual(output['error'], 'Geometry optimization did not converge in 3 steps')
        self.assertIs(output['opt_converged'], False)
        self.assertEqual(output['opt_xyz']['symbols'], WATER_XYZ['symbols'])
        self.assertEqual(output['e_tot_hartree'], -75.2)
        self.assertNotIn('sp', output)

    def test_an_scf_at_the_optimized_geometry_that_did_not_converge_fails(self):
        """A converged optimization whose final SCF did not converge is a failed job that states that SCF."""
        opt_mf = FakeMeanField(converged=False, e_tot=-75.2, cycles=50)
        output = self.run_opt_job(FakeMeanField(e_tot=-75.1, cycles=6), opt_mf, True)
        self.assertFalse(output['success'])
        self.assertEqual(output['error'], 'SCF did not converge at the optimized geometry')
        self.assertIs(output['opt_converged'], True)
        self.assertIs(output['scf_converged'], False)
        self.assertEqual(output['scf_cycles'], 50)
        self.assertEqual(output['e_tot_hartree'], -75.2)
        self.assertNotIn('sp', output)

    def test_an_optimization_reports_the_energy_at_the_optimized_geometry(self):
        """e_tot_hartree, the SCF state and sp all describe the SCF at the optimized geometry."""
        opt_mf = FakeMeanField(e_tot=-75.3, cycles=5)
        output = self.run_opt_job(FakeMeanField(e_tot=-75.1, cycles=9), opt_mf, True)
        self.assertTrue(output['success'], msg=output['error'])
        self.assertIs(output['opt_converged'], True)
        self.assertEqual(output['e_tot_hartree'], -75.3)
        self.assertEqual(output['scf_cycles'], 5)
        self.assertAlmostEqual(output['sp'], -75.3 * self.script.HARTREE2KJMOL, places=6)
        self.assertEqual(output['device'], 'cpu')
        self.assertNotIn('logIni', self.solver_calls[0])
        self.assertEqual(self.solver_calls[0]['maxsteps'], self.script.DEFAULT_OPT_MAX_STEPS)

    def test_a_closed_shell_hessian_on_the_cpu_uses_the_scf_it_reports(self):
        """A closed-shell frequency job on the CPU computes its Hessian from its own SCF, on the CPU."""
        mf = FakeMeanField()
        with patch.object(self.script, 'build_mol', return_value=mf.mol), \
                patch.object(self.script, 'make_mf', side_effect=[mf]) as make_mf:
            output = self.script.run_job(self.input_dict('freq'), self.work_dir)
        self.assertTrue(output['success'], msg=output['error'])
        self.assertEqual(output['hessian_device'], 'cpu')
        self.assertEqual(make_mf.call_count, 1)
        self.assertEqual(mf.hessian_calls, 1)

    def test_a_closed_shell_hessian_after_a_gpu_scf_needs_a_converged_cpu_scf(self):
        """After an SCF on the GPU, the analytic Hessian reruns the SCF on the CPU, and fails the job if that
        SCF did not converge."""
        gpu_mf = FakeMeanField()
        cpu_mf = FakeMeanField()
        with patch.object(self.script, 'resolve_device', side_effect=lambda settings=None: (
                    'cpu' if (settings or dict()).get('device') == 'cpu' else 'gpu')), \
                patch.object(self.script, 'build_mol', return_value=gpu_mf.mol), \
                patch.object(self.script, 'make_mf', side_effect=[gpu_mf, cpu_mf]):
            output = self.script.run_job(self.input_dict('freq', device='gpu'), self.work_dir)
        self.assertTrue(output['success'], msg=output['error'])
        self.assertEqual(output['device'], 'gpu')
        self.assertEqual(output['hessian_device'], 'cpu')
        self.assertEqual((gpu_mf.hessian_calls, cpu_mf.hessian_calls), (0, 1))
        unconverged_cpu_mf = FakeMeanField(converged=False)
        with patch.object(self.script, 'resolve_device', side_effect=lambda settings=None: (
                    'cpu' if (settings or dict()).get('device') == 'cpu' else 'gpu')), \
                patch.object(self.script, 'build_mol', return_value=gpu_mf.mol), \
                patch.object(self.script, 'make_mf', side_effect=[FakeMeanField(), unconverged_cpu_mf]):
            output = self.script.run_job(self.input_dict('freq', device='gpu'), self.work_dir)
        self.assertFalse(output['success'])
        self.assertEqual(output['error'], 'SCF on the CPU for the analytic Hessian did not converge')
        self.assertNotIn('freqs', output)
        self.assertEqual(unconverged_cpu_mf.hessian_calls, 0)

    def test_geometric_logs_to_the_job_log_without_colour_codes_and_is_restored(self):
        """geomeTRIC logs to the job log without ANSI colour codes, once per record, the ini file it is given is
        a logging configuration that leaves the root logger only a null handler at INFO, and the handler and ini
        file are gone afterwards. The ini file is applied in a separate interpreter, since applying a logging
        configuration closes every handler of the process that applies it."""
        root = logging.getLogger()
        self.addCleanup(root.setLevel, root.level)
        root.setLevel(logging.INFO)
        sentinel_path = os.path.join(tempfile.mkdtemp(prefix='test_pyscf_script_sentinel_'), 'sentinel.log')
        self.addCleanup(shutil.rmtree, os.path.dirname(sentinel_path), ignore_errors=True)
        sentinel_handler = logging.FileHandler(sentinel_path, mode='w')
        sentinel_logger = logging.getLogger('test_pyscf_script.sentinel')
        sentinel_logger.addHandler(sentinel_handler)
        self.addCleanup(sentinel_handler.close)
        self.addCleanup(sentinel_logger.removeHandler, sentinel_handler)
        geometric_logger = logging.getLogger('geometric')
        handlers_before = list(geometric_logger.handlers)
        log_stream = io.StringIO()
        seen = dict()

        def kernel(mf, maxsteps=None, logIni=None, **kwargs):
            seen['ini_applied'] = subprocess.run(
                [sys.executable, '-c',
                 'import logging, logging.config, sys; '
                 'logging.config.fileConfig(sys.argv[1], disable_existing_loggers=False); '
                 'root = logging.getLogger(); '
                 'print([type(h).__name__ for h in root.handlers], logging.getLevelName(root.level))',
                 logIni],
                capture_output=True, text=True, timeout=60)
            logging.getLogger('geometric.nifty').info('\x1b[1;94m-=#  geomeTRIC started  #=-\x1b[0m\n')
            logging.getLogger('geometric.optimize').warning('\x1b[91mStep 1 rejected\x1b[0m\n')
            return True, mf.mol

        mf = FakeMeanField(mol=FakeMol(stdout=log_stream))
        with patch.object(self.script, 'make_mf', return_value=FakeMeanField()), \
                patch.dict(sys.modules, fake_geometric_solver(kernel)):
            self.script.run_opt(mf, WATER_XYZ, 1, work_dir=self.work_dir, log_stream=log_stream)
        self.assertEqual(seen['ini_applied'].returncode, 0, msg=seen['ini_applied'].stderr)
        self.assertEqual(seen['ini_applied'].stdout.strip(), "['NullHandler'] INFO")
        self.assertEqual(log_stream.getvalue(), '-=#  geomeTRIC started  #=-\nStep 1 rejected\n')
        self.assertNotIn(ANSI_ESCAPE, log_stream.getvalue())
        self.assertEqual(geometric_logger.handlers, handlers_before)
        self.assertEqual(os.listdir(self.work_dir), list())
        sentinel_logger.warning('still written')
        sentinel_handler.flush()
        self.assertEqual(read_text(sentinel_path), 'still written\n')

    def test_without_a_log_stream_geometric_keeps_its_own_logging(self):
        """Without a log stream no ini file is given to geomeTRIC and no handler is added."""
        geometric_logger = logging.getLogger('geometric')
        handlers_before = list(geometric_logger.handlers)
        with self.script.geometric_log(None, self.work_dir) as log_ini:
            self.assertIsNone(log_ini)
            self.assertEqual(geometric_logger.handlers, handlers_before)
        self.assertEqual(os.listdir(self.work_dir), list())

    def test_the_input_summary_omits_the_copy_of_the_script(self):
        """Mole.dump_input runs while __main__ has no __file__, which is restored afterwards."""
        main = sys.modules['__main__']
        seen = dict()
        mol = types.SimpleNamespace(dump_input=lambda: seen.update(has_file=hasattr(main, '__file__')))
        with patch.object(main, '__file__', '/path/to/pyscf_script.py', create=True):
            self.script.write_input_summary(mol)
            self.assertIs(seen['has_file'], False)
            self.assertEqual(main.__file__, '/path/to/pyscf_script.py')

    def test_a_job_that_raised_keeps_its_fields_and_ends_the_log_with_the_traceback(self):
        """A job that raised writes output.yml with the fields gathered before the exception, and pyscf.log ends
        with the traceback."""
        input_path = os.path.join(self.work_dir, 'input.yml')
        save_yaml_file(input_path, self.input_dict('sp'))

        def run_job_steps(input_dict, work_dir, log_stream, output):
            output['device'] = 'cpu'
            output['e_tot_hartree'] = -75.0
            log_stream.write('converged SCF energy = -75.0\n')
            raise RuntimeError('boom')

        with patch.object(self.script, 'run_job_steps', side_effect=run_job_steps), \
                patch.object(sys, 'argv', ['pyscf_script.py', '--yml_path', input_path]):
            self.script.main()
        output = read_yaml_file(os.path.join(self.work_dir, 'output.yml'))
        self.assertFalse(output['success'])
        self.assertEqual(output['error'], 'RuntimeError: boom')
        self.assertEqual(output['device'], 'cpu')
        self.assertEqual(output['e_tot_hartree'], -75.0)
        self.assertEqual(output['pyscf_version'], '2.13.1')
        self.assertEqual(output['log_file'], PYSCF_LOG_FILE_NAME)
        log_lines = read_text(os.path.join(self.work_dir, PYSCF_LOG_FILE_NAME)).splitlines()
        self.assertEqual(log_lines[0], 'converged SCF energy = -75.0')
        self.assertEqual(log_lines[1], 'Traceback (most recent call last):')
        self.assertEqual(log_lines[-1], 'RuntimeError: boom')


class TestPySCFAdapter(unittest.TestCase):
    """
    Contains unit tests for the PySCFAdapter class.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.project_directory = tempfile.mkdtemp(prefix='test_PySCFAdapter_')

        water_xyz = {'symbols': ('O', 'H', 'H'),
                     'isotopes': (16, 1, 1),
                     'coords': ((0.0, 0.0, 0.1173),
                                (0.0, 0.7572, -0.4692),
                                (0.0, -0.7572, -0.4692))}
        oh_xyz = {'symbols': ('O', 'H'),
                  'isotopes': (16, 1),
                  'coords': ((0.0, 0.0, 0.0),
                             (0.0, 0.0, 0.9738))}

        cls.job_1 = PySCFAdapter(execution_type='incore',
                                 job_type='sp',
                                 project='test_1',
                                 project_directory=os.path.join(cls.project_directory, 'test_1'),
                                 level=Level(repr='wb97m-v/def2tzvp'),
                                 species=[ARCSpecies(label='H2O', xyz=water_xyz)],
                                 testing=True)

        cls.job_2 = PySCFAdapter(execution_type='queue',
                                 job_type='optfreq',
                                 project='test_2',
                                 project_directory=os.path.join(cls.project_directory, 'test_2'),
                                 level=Level(repr='wb97m-v/def2tzvp'),
                                 species=[ARCSpecies(label='OH', xyz=oh_xyz, multiplicity=2)],
                                 testing=True)

        cls.job_1.local_path = os.path.join(cls.project_directory, 'test_1')
        cls.job_2.local_path = os.path.join(cls.project_directory, 'test_2')
        cls.job_2.remote_path = '/path/to/remote'
        os.makedirs(cls.job_1.local_path, exist_ok=True)
        os.makedirs(cls.job_2.local_path, exist_ok=True)

    def test_determine_settings(self):
        """Test resolving the method (xc functional) and basis from the level."""
        settings = self.job_1.determine_settings()
        self.assertEqual(settings['method'], 'wb97m-v')
        self.assertEqual(settings['basis'], 'def2tzvp')
        self.assertIn('memory_mb', settings)
        self.assertIn('device', settings)
        self.assertIn('fine', settings)

    def test_device_can_be_requested_per_job(self):
        """Test that an explicit device keyword overrides the default device."""
        job = PySCFAdapter(execution_type='incore',
                           job_type='sp',
                           project='test_gpu',
                           project_directory=os.path.join(self.project_directory, 'test_gpu'),
                           level=Level(repr='wb97m-v/def2tzvp'),
                           species=[ARCSpecies(label='H2O', xyz=self.job_1.xyz)],
                           args={'keyword': {'device': 'gpu'}},
                           testing=True)
        self.assertEqual(job.determine_settings()['device'], 'gpu')

    def test_level_takes_precedence_over_conflicting_keyword(self):
        """Test that the job's level, not a conflicting args keyword, sets method/basis.

        A user keyword must never silently override the level of theory: PySCF would then compute
        one method while ARC's level object (and restart.yml) records another. The level wins and a
        warning is logged naming the dropped keyword value.
        """
        water_xyz = {'symbols': ('O', 'H', 'H'), 'isotopes': (16, 1, 1),
                     'coords': ((0.0, 0.0, 0.1173), (0.0, 0.7572, -0.4692), (0.0, -0.7572, -0.4692))}
        job = PySCFAdapter(execution_type='incore',
                           job_type='sp',
                           project='test_conflict',
                           project_directory=os.path.join(self.project_directory, 'test_conflict'),
                           level=Level(repr='wb97m-v/def2tzvp'),
                           species=[ARCSpecies(label='H2O', xyz=water_xyz)],
                           args={'keyword': {'method': 'pbe', 'basis': 'sto-3g'}},
                           testing=True)
        with self.assertLogs('arc', level='WARNING') as cm:
            settings = job.determine_settings()
        self.assertEqual(settings['method'], 'wb97m-v')
        self.assertEqual(settings['basis'], 'def2tzvp')
        self.assertTrue(any('pbe' in msg for msg in cm.output))

    def test_matching_keyword_does_not_warn(self):
        """Test that a keyword matching the level is accepted silently (no divergence, no warning)."""
        water_xyz = {'symbols': ('O', 'H', 'H'), 'isotopes': (16, 1, 1),
                     'coords': ((0.0, 0.0, 0.1173), (0.0, 0.7572, -0.4692), (0.0, -0.7572, -0.4692))}
        job = PySCFAdapter(execution_type='incore',
                           job_type='sp',
                           project='test_match',
                           project_directory=os.path.join(self.project_directory, 'test_match'),
                           level=Level(repr='wb97m-v/def2tzvp'),
                           species=[ARCSpecies(label='H2O', xyz=water_xyz)],
                           args={'keyword': {'method': 'wb97m-v'}},
                           testing=True)
        with self.assertNoLogs('arc', level='WARNING'):
            settings = job.determine_settings()
        self.assertEqual(settings['method'], 'wb97m-v')

    def test_write_input_file(self):
        """Test writing the YAML input file for the PySCF script."""
        self.job_2.write_input_file()
        input_path = os.path.join(self.job_2.local_path, 'input.yml')
        self.assertTrue(os.path.isfile(input_path))
        data = read_yaml_file(input_path)
        self.assertEqual(data['job_type'], 'optfreq')
        self.assertEqual(data['multiplicity'], 2)
        self.assertEqual(data['settings']['method'], 'wb97m-v')
        self.assertEqual(data['settings']['basis'], 'def2tzvp')
        self.assertEqual(data['xyz']['symbols'], ('O', 'H'))

    def test_write_submit_script(self):
        """Test writing the submission script for the queue fallback path."""
        self.job_2.write_submit_script()
        submit_path = os.path.join(self.job_2.local_path, 'submit.sh')
        self.assertTrue(os.path.isfile(submit_path))
        with open(submit_path, 'r') as f:
            content = f.read()
        self.assertIn('--yml_path /path/to/remote', content)
        self.assertIn('pyscf_script.py', content)

    def test_set_files(self):
        """Test properly assigning upload and download files."""
        self.job_2.set_files()
        self.assertTrue(any('submit.sh' in f['local'] for f in self.job_2.files_to_upload))
        self.assertTrue(any('input.yml' in f['local'] for f in self.job_2.files_to_upload))
        self.assertTrue(any('pyscf_script.py' in f['local'] for f in self.job_2.files_to_upload))
        self.assertTrue(any('output.yml' in f['local'] for f in self.job_2.files_to_download))
        self.assertTrue(any(f['local'].endswith(PYSCF_LOG_FILE_NAME) for f in self.job_2.files_to_download))

    def test_parse_results(self):
        """Test parsing a dummy output YAML back into object attributes."""
        output_data = {
            'schema_version': 1, 'adapter': 'pyscf', 'success': True, 'error': None,
            'sp': -200665.9,
            'opt_xyz': {'symbols': ('O', 'H', 'H'),
                        'isotopes': (16, 1, 1),
                        'coords': ((0.0, 0.0, 0.116), (0.0, 0.763, -0.469), (0.0, -0.763, -0.469))},
            'freqs': [1617.5, 3823.7, 3927.5],
            'modes': [[[0.0, 0.0, 0.1]]],
            'zpe': 56.0,
        }
        save_yaml_file(os.path.join(self.job_1.local_path, 'output.yml'), output_data)
        self.job_1.parse_results()
        self.assertEqual(self.job_1.sp, -200665.9)
        self.assertEqual(self.job_1.freqs, [1617.5, 3823.7, 3927.5])
        self.assertIsNotNone(self.job_1.opt_xyz)
        self.assertAlmostEqual(self.job_1.opt_xyz['coords'][1][1], 0.763)

    def test_output_yaml_round_trips_through_yaml_parser(self):
        """Test that a PySCF output.yml round-trips through YAMLParser (energy, geom, freqs, zpe)."""
        output_data = {
            'schema_version': 1, 'adapter': 'pyscf', 'success': True, 'error': None,
            'sp': -200665.87676,
            'opt_xyz': {'symbols': ('O', 'H', 'H'),
                        'isotopes': (16, 1, 1),
                        'coords': ((0.0, 0.0, 0.116), (0.0, 0.763, -0.469), (0.0, -0.763, -0.469))},
            'freqs': [1617.5, 3823.7, 3927.5],
            'modes': [[[0.0, 0.0, 0.1], [0.0, 0.4, 0.5], [0.0, -0.4, 0.5]]],
            'zpe': 56.04,
            'dipole': 2.07,
        }
        out_path = os.path.join(self.job_1.local_path, 'output_rt.yml')
        save_yaml_file(out_path, output_data)
        parser = YAMLParser(log_file_path=out_path)
        self.assertAlmostEqual(parser.parse_e_elect(), -200665.87676, places=3)
        self.assertEqual(parser.parse_geometry()['symbols'], ('O', 'H', 'H'))
        self.assertAlmostEqual(parser.parse_frequencies()[0], 1617.5, places=1)
        self.assertAlmostEqual(parser.parse_zpe_correction(), 56.04, places=2)
        self.assertAlmostEqual(parser.parse_dipole_moment(), 2.07, places=2)
        self.assertIsNone(parser.logfile_contains_errors())

    def test_failed_job_is_surfaced_by_yaml_parser(self):
        """Test that a failed in-core job (success: false) is surfaced by logfile_contains_errors."""
        out_path = os.path.join(self.job_1.local_path, 'output_fail.yml')
        save_yaml_file(out_path, {'schema_version': 1, 'adapter': 'pyscf',
                                  'success': False, 'error': 'SCF did not converge'})
        parser = YAMLParser(log_file_path=out_path)
        self.assertEqual(parser.logfile_contains_errors(), 'SCF did not converge')

    def test_yaml_parser_reads_the_provenance_fields(self):
        """Test that YAMLParser reads the program, its version and its own log from a PySCF output.yml, and that
        the version is PySCF's alone, also for a GPU job whose file states a gpu4pyscf version."""
        job_dir = tempfile.mkdtemp(prefix='test_pyscf_provenance_')
        self.addCleanup(shutil.rmtree, job_dir, ignore_errors=True)
        out_path = os.path.join(job_dir, 'output.yml')
        save_yaml_file(out_path, {'schema_version': PYSCF_SCHEMA_VERSION, 'adapter': 'pyscf', 'success': True,
                                  'error': None, 'pyscf_version': '2.13.1', 'gpu4pyscf_version': '1.7.1',
                                  'device': 'gpu', 'hessian_device': 'cpu', 'log_file': PYSCF_LOG_FILE_NAME,
                                  'e_tot_hartree': -1.1734967936863163, 'scf_converged': True, 'scf_cycles': 5,
                                  'xc': 'b3lyp', 'basis': 'def2-svp', 'grids_level': 3, 'nlcgrids_level': None,
                                  'sp': -3081.0154087541546})
        parser = YAMLParser(log_file_path=out_path)
        self.assertEqual(parser.parse_ess_version(), 'PySCF 2.13.1')
        self.assertEqual(parser.parse_ess_software(), 'pyscf')
        self.assertEqual(determine_ess_software(out_path), 'pyscf')
        self.assertIsNone(parser.parse_native_log())
        with open(os.path.join(job_dir, PYSCF_LOG_FILE_NAME), 'w') as f:
            f.write('PySCF version 2.13.1\n')
        self.assertEqual(parser.parse_native_log(), os.path.join(job_dir, PYSCF_LOG_FILE_NAME))
        self.assertAlmostEqual(parser.parse_e_elect(), -3081.0154087541546, places=6)
        self.assertIsNone(parser.logfile_contains_errors())

    def test_schema_2_output_without_provenance_parses_unchanged(self):
        """Test that a schema 2 output.yml written before the provenance fields parses as it did."""
        job_dir = tempfile.mkdtemp(prefix='test_pyscf_schema_2_')
        self.addCleanup(shutil.rmtree, job_dir, ignore_errors=True)
        out_path = os.path.join(job_dir, 'output.yml')
        save_yaml_file(out_path, {'schema_version': 2, 'adapter': 'pyscf', 'success': True, 'error': None,
                                  'xyz': {'symbols': ('O', 'H'), 'isotopes': (16, 1),
                                          'coords': ((0.0, 0.0, 0.0), (0.0, 0.0, 0.9738))},
                                  'sp': -198589.52251324823, 'dipole': 1.72,
                                  'freqs': [3784.8], 'modes': [[[0.0, 0.0, -0.0595], [0.0, 0.0, 0.9982]]],
                                  'zpe': 22.638})
        parser = YAMLParser(log_file_path=out_path)
        self.assertAlmostEqual(parser.parse_e_elect(), -198589.52251324823, places=6)
        self.assertEqual(parser.parse_geometry()['symbols'], ('O', 'H'))
        self.assertAlmostEqual(parser.parse_zpe_correction(), 22.638, places=3)
        self.assertAlmostEqual(parser.parse_dipole_moment(), 1.72, places=2)
        freqs, displacements = parser.parse_normal_mode_displacement()
        self.assertAlmostEqual(freqs[0], 3784.8, places=1)
        self.assertEqual(parser.normal_mode_convention, CARTESIAN_CONVENTION)
        self.assertEqual(displacements.shape, (1, 2, 3))
        self.assertIsNone(parser.parse_ess_version())
        self.assertIsNone(parser.parse_native_log())
        self.assertEqual(parser.parse_ess_software(), 'pyscf')

    def test_execute_queue_reports_incore_execution(self):
        """Test that a queued PySCF job runs incore and updates its execution type accordingly.

        ARC only skips the queue status check when ``execution_type == 'incore'``, so leaving it
        as 'queue' makes ARC query a queueing system for a job that never reached one.
        """
        job = PySCFAdapter(execution_type='queue',
                           job_type='sp',
                           project='test_queue_fallback',
                           project_directory=os.path.join(self.project_directory, 'test_queue_fallback'),
                           level=Level(repr='wb97m-v/def2tzvp'),
                           species=[ARCSpecies(label='OH',
                                               xyz={'symbols': ('O', 'H'),
                                                    'isotopes': (16, 1),
                                                    'coords': ((0.0, 0.0, 0.0),
                                                               (0.0, 0.0, 0.9738))},
                                               multiplicity=2)],
                           testing=True)
        with patch.object(PySCFAdapter, 'execute_incore') as mock_execute_incore:
            job.execute_queue()
        mock_execute_incore.assert_called_once()
        self.assertEqual(job.execution_type, 'incore')

    @unittest.skipUnless(HAS_PYSCF, 'PySCF is not installed in this environment')
    def test_normalize_basis(self):
        """Test the basis-set normalization helper in pyscf_script."""
        from arc.job.adapters.scripts.pyscf_script import normalize_basis
        self.assertEqual(normalize_basis('def2tzvp'), 'def2-tzvp')
        self.assertEqual(normalize_basis('def2SVP'), 'def2-svp')
        self.assertEqual(normalize_basis('cc-pvtz'), 'cc-pvtz')

    @unittest.skipUnless(PYSCF_ENV_AVAILABLE, 'The interpreter at PYSCF_PYTHON cannot import PySCF')
    def test_run_freq_executes_in_the_pyscf_environment(self):
        """Test that a freq job really runs run_freq() and writes Cartesian unit norm modes.

        PySCF is absent from the environment ARC itself runs in, so the engine is exercised through
        the in-core subprocess that production uses rather than by importing it here.
        """
        job = PySCFAdapter(execution_type='incore',
                           job_type='freq',
                           project='test_run_freq',
                           project_directory=os.path.join(self.project_directory, 'test_run_freq'),
                           level=Level(repr='b3lyp/sto-3g'),
                           cpu_cores=2,
                           species=[ARCSpecies(label='H2O',
                                               xyz={'symbols': ('O', 'H', 'H'),
                                                    'isotopes': (16, 1, 1),
                                                    'coords': ((0.0, 0.0, 0.1173),
                                                               (0.0, 0.7572, -0.4692),
                                                               (0.0, -0.7572, -0.4692))})])
        job.execute()
        output = read_yaml_file(path=job.local_path_to_output_file)
        self.assertTrue(output['success'], msg=f"PySCF reported: {output.get('error')}")
        self.assertEqual(output['schema_version'], PYSCF_SCHEMA_VERSION)
        self.assertEqual(len(output['freqs']), 3)
        self.assertEqual(output['hessian_device'], 'cpu')
        modes = np.array(output['modes'], dtype=np.float64)
        self.assertEqual(modes.shape, (3, 3, 3))
        norms = np.linalg.norm(modes.reshape(modes.shape[0], -1), axis=1)
        self.assertTrue(np.allclose(norms, 1.0, rtol=0, atol=1e-8), msg=f'Got norms {norms}')
        parser = YAMLParser(log_file_path=job.local_path_to_output_file)
        freqs, displacements = parser.parse_normal_mode_displacement()
        self.assertEqual(parser.normal_mode_convention, CARTESIAN_CONVENTION)
        self.assertEqual(displacements.shape, (len(freqs), 3, 3))

    @unittest.skipUnless(PYSCF_ENV_AVAILABLE, 'The interpreter at PYSCF_PYTHON cannot import PySCF')
    def test_run_freq_of_a_monatomic_species(self):
        """Test that a freq job of a species with no vibrational modes reports none and does not fail."""
        job = PySCFAdapter(execution_type='incore',
                           job_type='freq',
                           project='test_run_freq_monatomic',
                           project_directory=os.path.join(self.project_directory, 'test_run_freq_monatomic'),
                           level=Level(repr='b3lyp/sto-3g'),
                           cpu_cores=2,
                           species=[ARCSpecies(label='Ne',
                                               xyz={'symbols': ('Ne',),
                                                    'isotopes': (20,),
                                                    'coords': ((0.0, 0.0, 0.0),)})])
        job.execute()
        output = read_yaml_file(path=job.local_path_to_output_file)
        self.assertTrue(output['success'], msg=f"PySCF reported: {output.get('error')}")
        self.assertEqual(output['freqs'], list())
        self.assertEqual(output['modes'], list())

    @unittest.skipUnless(PYSCF_ENV_AVAILABLE, 'The interpreter at PYSCF_PYTHON cannot import PySCF')
    def test_sp_writes_the_native_log_and_the_provenance_fields(self):
        """Test that a real sp job writes pyscf.log and states its PySCF version, SCF and level in output.yml."""
        job = PySCFAdapter(execution_type='incore',
                           job_type='sp',
                           project='test_sp_provenance',
                           project_directory=os.path.join(self.project_directory, 'test_sp_provenance'),
                           level=Level(repr='b3lyp/def2svp'),
                           cpu_cores=2,
                           species=[ARCSpecies(label='H2',
                                               xyz={'symbols': ('H', 'H'),
                                                    'isotopes': (1, 1),
                                                    'coords': ((0.0, 0.0, 0.0),
                                                               (0.0, 0.0, 0.74))})])
        job.execute()
        output = read_yaml_file(path=job.local_path_to_output_file)
        self.assertTrue(output['success'], msg=f"PySCF reported: {output.get('error')}")
        self.assertEqual(output['schema_version'], PYSCF_SCHEMA_VERSION)
        self.assertEqual(output['log_file'], PYSCF_LOG_FILE_NAME)
        self.assertIn(output['device'], ('cpu', 'gpu'))
        self.assertNotIn('gpu4pyscf_version', output)
        self.assertTrue(output['scf_converged'])
        self.assertIsInstance(output['scf_cycles'], int)
        self.assertGreater(output['scf_cycles'], 0)
        self.assertAlmostEqual(output['e_tot_hartree'] * E_h_kJmol, output['sp'], delta=1e-6 * abs(output['sp']))
        self.assertEqual(output['xc'], 'b3lyp')
        self.assertEqual(output['basis'], 'def2-svp')
        self.assertEqual(output['grids_level'], 3)
        self.assertIsNone(output['nlcgrids_level'])
        log_path = os.path.join(job.local_path, PYSCF_LOG_FILE_NAME)
        log = read_text(log_path)
        self.assertIn(f"PySCF version {output['pyscf_version']}", log)
        self.assertIn('[INPUT] num. atoms = 2', log)
        self.assertNotIn('input file', log)
        self.assertNotIn('pyscf_script', log)
        self.assertIn('converged SCF energy', log)
        self.assertNotIn('mo_energy =', log)
        self.assertNotIn('MO coefficients', log)
        parser = YAMLParser(log_file_path=job.local_path_to_output_file)
        self.assertEqual(parser.parse_ess_version(), f"PySCF {output['pyscf_version']}")
        self.assertEqual(parser.parse_native_log(), log_path)

    @unittest.skipUnless(PYSCF_ENV_AVAILABLE, 'The interpreter at PYSCF_PYTHON cannot import PySCF')
    def test_unconverged_scf_writes_the_log_and_its_state(self):
        """Test that a job whose SCF did not converge still writes pyscf.log and states the unconverged SCF."""
        job = PySCFAdapter(execution_type='incore',
                           job_type='opt',
                           project='test_unconverged_scf',
                           project_directory=os.path.join(self.project_directory, 'test_unconverged_scf'),
                           level=Level(repr='b3lyp/def2svp'),
                           args={'keyword': {'max_cycle': 1}},
                           cpu_cores=2,
                           species=[ARCSpecies(label='H2O',
                                               xyz={'symbols': ('O', 'H', 'H'),
                                                    'isotopes': (16, 1, 1),
                                                    'coords': ((0.0, 0.0, 0.1173),
                                                               (0.0, 0.7572, -0.4692),
                                                               (0.0, -0.7572, -0.4692))})])
        job.execute()
        output = read_yaml_file(path=job.local_path_to_output_file)
        self.assertFalse(output['success'])
        self.assertEqual(output['error'], 'SCF did not converge')
        self.assertFalse(output['scf_converged'])
        self.assertEqual(output['scf_cycles'], 1)
        self.assertIsInstance(output['e_tot_hartree'], float)
        self.assertIn('pyscf_version', output)
        self.assertIn('SCF not converged', read_text(os.path.join(job.local_path, PYSCF_LOG_FILE_NAME)))
        self.assertEqual(YAMLParser(log_file_path=job.local_path_to_output_file).logfile_contains_errors(),
                         'SCF did not converge')

    @unittest.skipUnless(PYSCF_ENV_AVAILABLE, 'The interpreter at PYSCF_PYTHON cannot import PySCF')
    def test_open_shell_freq_logs_one_line_per_displacement(self):
        """Test that the displaced SCFs of an open-shell numerical Hessian are summarized, not logged in full."""
        job = PySCFAdapter(execution_type='incore',
                           job_type='freq',
                           project='test_open_shell_freq_log',
                           project_directory=os.path.join(self.project_directory, 'test_open_shell_freq_log'),
                           level=Level(repr='b3lyp/sto-3g'),
                           cpu_cores=2,
                           species=[ARCSpecies(label='OH',
                                               xyz={'symbols': ('O', 'H'),
                                                    'isotopes': (16, 1),
                                                    'coords': ((0.0, 0.0, 0.0),
                                                               (0.0, 0.0, 0.9738))},
                                               multiplicity=2)])
        job.execute()
        output = read_yaml_file(path=job.local_path_to_output_file)
        self.assertTrue(output['success'], msg=f"PySCF reported: {output.get('error')}")
        self.assertEqual(output['hessian_device'], output['device'])
        lines = read_text(os.path.join(job.local_path, PYSCF_LOG_FILE_NAME)).splitlines()
        self.assertEqual(len([line for line in lines if re.match(r'Numerical Hessian: atom \d', line)]), 12)
        self.assertEqual(len([line for line in lines if line.startswith('converged SCF energy')]), 1)

    @unittest.skipUnless(PYSCF_ENV_AVAILABLE, 'The interpreter at PYSCF_PYTHON cannot import PySCF')
    def test_opt_logs_geometric_and_reports_the_optimized_energy(self):
        """Test that a real opt job logs geomeTRIC's steps once and without colour codes, leaves no logging ini
        file behind, and reports the energy of the optimized geometry."""
        job = PySCFAdapter(execution_type='incore',
                           job_type='opt',
                           project='test_opt_log',
                           project_directory=os.path.join(self.project_directory, 'test_opt_log'),
                           level=Level(repr='b3lyp/sto-3g'),
                           cpu_cores=2,
                           species=[ARCSpecies(label='H2O', xyz=WATER_XYZ)])
        job.execute()
        output = read_yaml_file(path=job.local_path_to_output_file)
        self.assertTrue(output['success'], msg=f"PySCF reported: {output.get('error')}")
        self.assertIs(output['opt_converged'], True)
        self.assertTrue(output['scf_converged'])
        self.assertAlmostEqual(output['e_tot_hartree'] * E_h_kJmol, output['sp'], delta=1e-6 * abs(output['sp']))
        log = read_text(os.path.join(job.local_path, PYSCF_LOG_FILE_NAME))
        self.assertEqual(log.count('geomeTRIC started'), 1)
        self.assertIn('Converged!', log)
        self.assertNotIn(ANSI_ESCAPE, log)
        self.assertEqual([name for name in os.listdir(job.local_path) if name.endswith('.ini')], list())

    @unittest.skipUnless(PYSCF_ENV_AVAILABLE, 'The interpreter at PYSCF_PYTHON cannot import PySCF')
    def test_opt_that_reaches_maxsteps_fails(self):
        """Test that a real opt job stopped by maxsteps before converging is a failed job."""
        job = PySCFAdapter(execution_type='incore',
                           job_type='opt',
                           project='test_opt_maxsteps',
                           project_directory=os.path.join(self.project_directory, 'test_opt_maxsteps'),
                           level=Level(repr='b3lyp/sto-3g'),
                           args={'keyword': {'maxsteps': 1}},
                           cpu_cores=2,
                           species=[ARCSpecies(label='H2O',
                                               xyz={'symbols': ('O', 'H', 'H'),
                                                    'isotopes': (16, 1, 1),
                                                    'coords': ((0.0, 0.0, 0.13),
                                                               (0.0, 0.77, -0.47),
                                                               (0.0, -0.77, -0.47))})])
        job.execute()
        output = read_yaml_file(path=job.local_path_to_output_file)
        self.assertFalse(output['success'])
        self.assertEqual(output['error'], 'Geometry optimization did not converge in 1 steps')
        self.assertIs(output['opt_converged'], False)
        self.assertEqual(YAMLParser(log_file_path=job.local_path_to_output_file).logfile_contains_errors(),
                         'Geometry optimization did not converge in 1 steps')

    @classmethod
    def tearDownClass(cls):
        """
        A function that is run ONCE after all unit tests in this class.
        Delete all project directories created during these unit tests.
        """
        shutil.rmtree(cls.project_directory, ignore_errors=True)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
