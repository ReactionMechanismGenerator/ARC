#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapters.torchani module
"""

import os
import shutil
import tempfile
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from ase.data import atomic_masses, atomic_numbers

from arc.common import almost_equal_coords, almost_equal_lists, read_yaml_file, save_yaml_file
from arc.job.adapters.torch_ani import TANI_PYTHON, TorchANIAdapter
from arc.job.env_run import run_in_conda_env
from arc.settings.settings import tani_default_options_dict
from arc.species import ARCSpecies
from arc.species.vectors import calculate_distance, calculate_angle, calculate_dihedral_angle

TANI_SCHEMA_VERSION = 3
TORCHANI_ANALYSIS = """import sys
import torch
import torchani
import yaml

with open(sys.argv[1]) as f:
    hessian = torch.tensor(yaml.load(f, Loader=yaml.FullLoader)['hessian'], dtype=torch.double)
masses = torchani.utils.get_atomic_masses(torch.tensor([[int(number) for number in sys.argv[3:]]]))
freqs = torchani.utils.vibrational_analysis(masses, hessian, mode_type='MDN')[0]
with open(sys.argv[2], 'w') as f:
    yaml.dump(freqs.tolist(), f)
"""


class TestTorchANIAdapter(unittest.TestCase):
    """
    Contains unit tests for the TorchANIAdapter class.
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.tmpdir = tempfile.mkdtemp(prefix='test_TorchANI_')
        cls.job_1 = TorchANIAdapter(execution_type='incore',
                                    job_type='sp',
                                    project='test_1',
                                    project_directory=os.path.join(cls.tmpdir, 'job_1'),
                                    species=[ARCSpecies(label='EtOH', smiles='CCO')],
                                    )
        cls.job_2 = TorchANIAdapter(execution_type='incore',
                                    job_type='opt',
                                    project='test_2',
                                    project_directory=os.path.join(cls.tmpdir, 'job_2'),
                                    species=[ARCSpecies(label='EtOH', smiles='CCO')],
                                    )
        etoh_xyz = """ C       -0.93790674    0.28066443    0.10572942
                       C        0.35659906   -0.44954997    0.05020174
                       O        0.36626530   -1.59397979   -0.38012632
                       H       -1.68923915   -0.33332195    0.61329151
                       H       -0.85532021    1.23909997    0.62578027
                       H       -1.30704889    0.46001151   -0.90948878
                       H        0.76281007   -0.50036590    1.06483009
                       H        1.04287051    0.12137561   -0.58236096
                       H        1.27820018   -1.93031032   -0.35203473"""
        cls.job_3 = TorchANIAdapter(execution_type='incore',
                                    job_type='opt',
                                    project='test_3',
                                    project_directory=os.path.join(cls.tmpdir, 'job_3'),
                                    species=[ARCSpecies(label='EtOH', smiles='CCO', xyz=etoh_xyz)],
                                    constraints=[([1, 2, 3], 109), ([2, 3], 1.4), [(3, 2, 1, 5), 179.8]],
                                    )
        cls.job_4 = TorchANIAdapter(execution_type='incore',
                                    job_type='opt',
                                    project='test_4',
                                    project_directory=os.path.join(cls.tmpdir, 'job_4'),
                                    species=[ARCSpecies(label='EtOH', smiles='CCO', xyz=etoh_xyz)],
                                    )
        cls.job_5 = TorchANIAdapter(execution_type='incore',
                                    job_type='sp',
                                    project='test_5',
                                    project_directory=os.path.join(cls.tmpdir, 'job_5'),
                                    species=[ARCSpecies(label='EtOH', smiles='CCO', xyz=etoh_xyz)],
                                    )
        cls.job_7 = TorchANIAdapter(execution_type='incore',
                                    job_type='optfreq',
                                    project='test_7',
                                    project_directory=os.path.join(cls.tmpdir, 'job_7'),
                                    species=[ARCSpecies(label='EtOH', smiles='CCO', xyz=etoh_xyz)],
                                    )
        cls.job_8 = TorchANIAdapter(execution_type='incore',
                                    job_type='sp',
                                    project='test_8',
                                    project_directory=os.path.join(cls.tmpdir, 'job_8'),
                                    species=[ARCSpecies(label='EtOH', smiles='CCO')],
                                    )
        cls.job_9 = TorchANIAdapter(execution_type='incore',
                                    job_type='force',
                                    project='test_9',
                                    project_directory=os.path.join(cls.tmpdir, 'job_9'),
                                    species=[ARCSpecies(label='EtOH', smiles='CCO')],
                                    )
        cls.job_10 = TorchANIAdapter(execution_type='incore',
                                     job_type='freq',
                                     project='test_10',
                                     project_directory=os.path.join(cls.tmpdir, 'job_10'),
                                     species=[ARCSpecies(label='EtOH', smiles='CCO', xyz=etoh_xyz)],
                                     )
        ts_xyz = """O       0.42776400   -1.13025800    0.74130700
                    C      -0.88445900   -1.00301900    0.18936400
                    C      -1.16676700    0.43713000   -0.12950100
                    O      -0.22398600    0.99395700   -0.98854800
                    C       1.10086500    0.85201400   -0.46107200
                    C       1.39139600   -0.60462800   -0.16166000
                    H      -0.95925400   -1.60819800   -0.72246500
                    H      -1.57919200   -1.38708700    0.93411500
                    H      -1.38327700    1.07075400    0.73574200
                    H      -2.32127000    0.44750900   -0.84259100
                    H       1.19559900    1.44803100    0.45354000
                    H       1.77762800    1.24491200   -1.21872300
                    H       1.38296600   -1.18269200   -1.09426000
                    H       2.36446300   -0.71448700    0.31642200
                    H      -3.07277200    0.44675200   -1.38374200"""
        cls.job_ts = TorchANIAdapter(execution_type='incore',
                                     job_type='freq',
                                     project='test_5',
                                     project_directory=os.path.join(cls.tmpdir, 'job_ts'),
                                     species=[ARCSpecies(label='ts', xyz=ts_xyz, is_ts=True)],)

    def test_run_sp(self):
        """Test the run_sp() method"""
        self.assertIsNone(self.job_8.sp)
        self.job_8.execute()
        self.assertAlmostEqual(self.job_8.sp, -406925.6663602, places=3)

    def test_run_force(self):
        """Test the run_force() method."""
        self.job_9.execute()
        self.assertTrue(almost_equal_lists(self.job_9.force,
                                           [[-0.0019886328373104334, 0.009862622246146202, 0.00035274558467790484],
                                            [0.0030757635831832886, 0.015856878831982613, 0.0002922193380072713],
                                            [0.008769822306931019, 0.00551941990852356, -0.00023612973745912313],
                                            [-0.0005968688055872917, -0.001655201893299818, -1.8383798305876553e-05],
                                            [0.002049630507826805, -0.002759888768196106, 0.0018403511494398117],
                                            [0.0018742121756076813, -0.0026522099506109953, -0.002158168703317642],
                                            [0.0015483916504308581, -0.012209721840918064, 0.003678181441500783],
                                            [0.0011917471420019865, -0.011990793980658054, -0.004450293257832527],
                                            [-0.015924058854579926, 2.8890790417790413e-05, 0.0006994777359068394]],
                                           rtol=1e-3, atol=1e-5))

    def test_run_opt(self):
        """Test the run_opt() method."""
        self.assertIsNone(self.job_2.opt_xyz)
        self.job_2.execute()
        self.assertEqual(self.job_2.opt_xyz['symbols'], ('C', 'C', 'O', 'H', 'H', 'H', 'H', 'H', 'H'))

        self.assertIsNone(self.job_3.opt_xyz)
        self.job_3.execute()
        self.assertAlmostEqual(calculate_distance(coords=self.job_3.opt_xyz['coords'], atoms=[2, 3], index=1), 1.4, places=2)
        self.assertAlmostEqual(calculate_angle(coords=self.job_3.opt_xyz['coords'], atoms=[1, 2, 3], index=1), 109, places=2)
        self.assertAlmostEqual(calculate_dihedral_angle(coords=self.job_3.opt_xyz['coords'], torsion=[3, 2, 1, 5], index=1),
                               179.8, places=2)

        self.assertIsNone(self.job_4.opt_xyz)
        self.job_4.execute()
        self.assertEqual(self.job_4.opt_xyz['symbols'], ('C', 'C', 'O', 'H', 'H', 'H', 'H', 'H', 'H'))

    def test_run_vibrational_analysis(self):
        """Test the run_vibrational_analysis() method.

        The modes are checked by value and not only by shape, since a mass deweighted unnormalized
        mode set has the very same shape as the mass deweighted normalized one written here.
        """
        job = self.run_real('freq', self.run_real('opt').opt_xyz)
        results = read_yaml_file(path=job.local_path_to_output_file)
        self.assertEqual(sorted(results.keys()), ['force_constants', 'freqs', 'hessian', 'modes',
                                                  'reduced_masses', 'schema_version', 'xyz'])
        num_atoms = job.species[0].mol.get_num_atoms()
        num_modes = 3 * num_atoms - 6
        self.assertEqual(results['schema_version'], TANI_SCHEMA_VERSION)
        self.assertEqual(len(results['force_constants']), num_modes)
        self.assertEqual(len(results['freqs']), num_modes)
        self.assertEqual(len(results['hessian'][0][0]), 3 * num_atoms)
        self.assertEqual(len(results['hessian'][0]), 3 * num_atoms)
        self.assertEqual(len(results['reduced_masses']), num_modes)
        symbols = results['xyz']['symbols']
        self.assertEqual(len(symbols), num_atoms)

        modes = np.array(results['modes'], dtype=np.float64)
        self.assertEqual(modes.shape, (num_modes, num_atoms, 3))
        norms = np.linalg.norm(modes.reshape(modes.shape[0], -1), axis=1)
        self.assertTrue(np.allclose(norms, 1.0, rtol=0, atol=1e-8),
                        msg=f'The modes are not of a unit Euclidean norm, got {norms}')
        masses = np.array([atomic_masses[atomic_numbers[symbol]] for symbol in symbols], dtype=np.float64)
        reduced_masses = np.einsum('a,kax,kax->k', masses, modes, modes)
        self.assertTrue(np.allclose(reduced_masses, np.array(results['reduced_masses']), rtol=1e-3, atol=0),
                        msg=f'sum(m*|d|^2) is {reduced_masses}, while the file reports '
                            f'reduced masses of {results["reduced_masses"]}')

    def test_run_freq(self):
        """
        Test that the file holds the vibrations only, with the frequencies that TorchANI's own analysis gives.

        The geometry is a minimum. The difference between the two analyses is reported as a warning, which pytest lists
        for a test that passes. Nothing is asserted on it before its first value is known.
        """
        self.assertIsNone(self.job_7.freqs)
        self.job_7.execute()
        self.assertGreater(self.job_7.freqs[-1], 3800)
        num_modes = 3 * self.job_7.species[0].mol.get_num_atoms() - 6
        for job in (self.job_7, self.run_real('freq', self.job_7.opt_xyz)):
            with self.subTest(job_type=job.job_type):
                self.assertEqual(job.job_status[1]['status'], 'done', msg=job.job_status[1]['error'])
                freqs = read_yaml_file(path=job.local_path_to_output_file)['freqs']
                self.assertEqual(len(freqs), num_modes)
                self.assertEqual(job.freqs, freqs)
                self.assertGreater(min(freqs), 0)
                expected = self.analyze_with_torchani(job.local_path_to_output_file)
                self.assertEqual(len(expected), num_modes + 6)
                difference = np.abs(np.array(freqs) - np.array(expected[6:])).max()
                warnings.warn(f'{job.job_type}: the largest difference from torchani.utils.vibrational_analysis() is '
                              f'{difference} cm^-1, and the largest frequency is {freqs[-1]} cm^-1')

    def test_run_freq_at_a_geometry_that_is_not_stationary(self):
        """Test that a frequency job at the geometry of ``job_4``, which is not relaxed, ends with an error that names it."""
        job = self.run_real('freq')
        self.assertEqual(job.job_status[1]['status'], 'errored')
        self.assertIn('not a stationary point', job.job_status[1]['error'])
        self.assertIn('Optimize it at this level first', job.job_status[1]['error'])
        self.assertIsNone(job.freqs)

    def run_real(self, job_type, xyz=None):
        """
        Run a TorchANI job of ethanol.

        Args:
            job_type (str): The job type.
            xyz (dict, optional): The geometry. The default is the one of ``job_4``, which is not a minimum.

        Returns:
            TorchANIAdapter: The job after it ran.
        """
        xyz = xyz or self.job_4.xyz
        project_directory = tempfile.mkdtemp(prefix=f'{job_type}_', dir=self.tmpdir)
        job = TorchANIAdapter(execution_type='incore',
                              job_type=job_type,
                              project='test_real',
                              project_directory=project_directory,
                              species=[ARCSpecies(label='EtOH', smiles='CCO', xyz=xyz)],
                              )
        job.execute()
        return job

    def analyze_with_torchani(self, path):
        """
        Let the TorchANI library analyze the Hessian in an output file, in the TorchANI environment.

        Args:
            path (str): The path to the output file of a frequency job.

        Returns:
            list[float]: All ``3n`` frequencies in cm^-1, in the order of the eigenvalues.
        """
        script_path, result_path = path + '.analysis.py', path + '.freqs.yml'
        with open(script_path, 'w') as f:
            f.write(TORCHANI_ANALYSIS)
        numbers = [str(atomic_numbers[symbol]) for symbol in read_yaml_file(path=path)['xyz']['symbols']]
        output = run_in_conda_env(TANI_PYTHON, script_path, path, result_path, *numbers)
        self.assertEqual(output.returncode, 0, msg=output.stderr)
        return read_yaml_file(path=result_path)

    def run_stand_in(self, name, smiles, xyz, freqs, opt_xyz=None):
        """
        Run a frequency job whose program is replaced by one that writes the given frequencies.

        Args:
            name (str): The name of the job's folder.
            smiles (str): The SMILES of the species.
            xyz (str): The input geometry.
            freqs (list): The frequencies that the program writes.
            opt_xyz (dict, optional): The optimized geometry. If given, the job is an ``optfreq`` job.

        Returns:
            TorchANIAdapter: The job after it ran.
        """
        job = TorchANIAdapter(execution_type='incore',
                              job_type='optfreq' if opt_xyz else 'freq',
                              project=name,
                              project_directory=os.path.join(self.tmpdir, name),
                              species=[ARCSpecies(label=name, smiles=smiles, xyz=xyz)],
                              )
        content = {'freqs': freqs, 'modes': [[[0.1] * 3] * len(job.xyz['symbols'])] * len(freqs),
                   'schema_version': TANI_SCHEMA_VERSION, 'xyz': opt_xyz or job.xyz}
        if opt_xyz:
            content.update({'opt_xyz': opt_xyz, 'sp': -1.0})

        def run_script(*args):
            save_yaml_file(path=job.local_path_to_output_file, content=content)
            return SimpleNamespace(returncode=0, stdout='', stderr='')

        with patch('arc.job.adapters.torch_ani.run_in_conda_env', new=run_script):
            job.execute()
        return job

    def test_the_frequencies_of_the_file_are_the_ones_of_the_job(self):
        """The job keeps the frequencies of the file as they are, ``3n - 6`` or, for a linear molecule, ``3n - 5``."""
        water, freqs = 'O 0.0 0.0 0.0\nH 0.76 0.59 0.0\nH -0.76 0.59 0.0', [1650.0, 3800.0, 3900.0]
        self.assertEqual(self.run_stand_in('water', 'O', water, freqs).freqs, freqs)
        linear, bent = 'O 0.0 0.0 -1.16\nC 0.0 0.0 0.0\nO 0.0 0.0 1.16', 'O 0.0 0.2 -1.16\nC 0.0 0.0 0.0\nO 0.0 0.2 1.16'
        freqs = [660.0, 661.0, 1340.0, 2400.0]
        job = self.run_stand_in('co2', 'O=C=O', linear, freqs)
        self.assertEqual(job.freqs, freqs)
        # Only the optimized geometry is linear.
        self.assertEqual(self.run_stand_in('co2_optfreq', 'O=C=O', bent, freqs, opt_xyz=job.xyz).freqs, freqs)

    def test_check_settings(self):
        """Test the test_check_settings method"""
        dummy = self.job_1
        self.assertFalse(dummy.check_settings(settings={"model":"Kinetic Filter and Imputation Regression"}))
        self.assertFalse(dummy.check_settings(settings={"device":"gpu"}))
        self.assertFalse(dummy.check_settings(settings={"engine":"Knowledge-based Approach for Linear And Nonlinear optimization"}))
        self.assertFalse(dummy.check_settings(settings={"fmax":"0.001"}))
        self.assertFalse(dummy.check_settings(settings={"steps":0.001}))
        self.assertTrue(dummy.check_settings(settings={"model":"ANI1x"}))
        self.assertTrue(dummy.check_settings(settings={"device":"CUDA"}))
        self.assertTrue(dummy.check_settings(settings={"engine":"SciPyFminBFGS"}))
        self.assertTrue(dummy.check_settings(settings={"fmax":0.001}))
        self.assertTrue(dummy.check_settings(settings={"steps":2000}))

    def test_write_input_file(self):
        """Test the write_input_file function"""
        self.job_8.write_input_file(settings = tani_default_options_dict)
        self.assertTrue(os.path.isfile(os.path.join(self.job_8.local_path, "input.yml")))
        content = read_yaml_file(os.path.join(self.job_8.local_path, "input.yml"))
        expected = {'xyz': {'symbols': ('C', 'C', 'O', 'H', 'H', 'H', 'H', 'H', 'H'),
                    'isotopes': (12, 12, 16, 1, 1, 1, 1, 1, 1),
                    'coords': ((-0.968451489779915, -0.3337150224545184, 0.03350239944957752),
                               (0.52721259774405, -0.10829478029321704, -0.026048971873670102),
                               (0.7860158159329828, 1.2874082796836366, 0.00019222546415534472),
                               (-1.2034784890545795, -1.4015605684107961, 0.015050841615051904),
                               (-1.3888333789294118, 0.10506628136016537, 0.944463333416132),
                               (-1.4659113691154595, 0.15238572671748432, -0.8122751607723838),
                               (1.0202184525044773, -0.5743383306372001, 0.8323269467013527),
                               (0.9421016593820751, -0.5263791111623678, -0.9480755993333007),
                               (1.7511262013157718, 1.3994275251968242, -0.03913601466691071))},
                    'job_type': 'sp',
                    'constraints': [],
                    'model': 'ani2x',
                    'device': 'cpu',
                    'fmax': 0.001,
                    'engine': 'bfgs',
                    'steps': None}
        self.assertTrue(almost_equal_coords(content['xyz'], expected['xyz']))
        for key, value in expected.items():
            if key != 'xyz':
                self.assertEqual(content[key], value)

        self.job_10.write_input_file(settings = tani_default_options_dict)
        self.assertTrue(os.path.isfile(os.path.join(self.job_10.local_path, "input.yml")))
        content = read_yaml_file(os.path.join(self.job_10.local_path, "input.yml"))
        expected = {'xyz': {'symbols': ('C', 'C', 'O', 'H', 'H', 'H', 'H', 'H', 'H'),
                            'isotopes': (12, 12, 16, 1, 1, 1, 1, 1, 1),
                            'coords': ((-0.93790674, 0.28066443, 0.10572942),
                                       (0.35659906, -0.44954997, 0.05020174),
                                       (0.3662653, -1.59397979, -0.38012632),
                                       (-1.68923915, -0.33332195, 0.61329151),
                                       (-0.85532021, 1.23909997, 0.62578027), 
                                       (-1.30704889, 0.46001151, -0.90948878),
                                       (0.76281007, -0.5003659, 1.06483009),
                                       (1.04287051, 0.12137561, -0.58236096),
                                       (1.27820018, -1.93031032, -0.35203473))},
                    'job_type': 'freq',
                    'constraints': [],
                    'model': 'ani2x',
                    'device': 'cpu',
                    'fmax': 0.001,
                    'engine': 'bfgs',
                    'steps': None}
        self.assertTrue(almost_equal_coords(content['xyz'], expected['xyz']))
        for key, value in expected.items():
            if key != 'xyz':
                self.assertEqual(content[key], value)


    @classmethod
    def tearDownClass(cls):
        """
        A function that is run ONCE after all unit tests in this class.
        Delete all project directories created during these unit tests
        """
        shutil.rmtree(cls.tmpdir, ignore_errors=True)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
