#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.job.adapters.ase module.
These tests verify IO and logic without executing the external ASE script in CI.

``ETHANE_BONDS`` is the real bond graph of ethane as 0-indexed pairs, in the atom order of ``ETHANE_XYZ``:
the C-C bond plus three C-H per carbon, with atoms 2-4 on carbon 0 and atoms 5-7 on carbon 1.
"""

import contextlib
import io
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from ase import Atoms
from ase.calculators.emt import EMT

from arc.common import read_yaml_file, save_yaml_file
from arc.exceptions import InputError
from arc.job.adapters.ase_adapter import ASEAdapter, servers, submit_filenames
from arc.level import Level
from arc.parser.parser import parse_1d_scan_coords, parse_1d_scan_energies
from arc.species.species import ARCSpecies
from arc.job.adapters.scripts.ase_script import (apply_constraints,
                                                 is_linear,
                                                 merge_scan_branches,
                                                 numpy_vibrational_analysis,
                                                 relaxed_torsion_scan,
                                                 rotor_top,
                                                 run_torsion_scan,
                                                 scan_convergence_warning,
                                                 to_kJmol)

ETHANE_XYZ = {'symbols': ('C', 'C', 'H', 'H', 'H', 'H', 'H', 'H'),
              'isotopes': (12, 12, 1, 1, 1, 1, 1, 1),
              'coords': ((0.0, 0.0, 0.761395),
                         (0.0, 0.0, -0.761395),
                         (0.0, 1.017111, 1.157241),
                         (0.880844, -0.508556, 1.157241),
                         (-0.880844, -0.508556, 1.157241),
                         (0.880844, 0.508556, -1.157241),
                         (-0.880844, 0.508556, -1.157241),
                         (0.0, -1.017111, -1.157241))}

ETHANE_BONDS = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 5], [1, 6], [1, 7]]


class TestASEAdapter(unittest.TestCase):
    """
    Contains unit tests for the ASEAdapter class and ase_script utility functions.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.project_directory = tempfile.mkdtemp(prefix='arc_test_ase_')
        cls.addClassCleanup(shutil.rmtree, cls.project_directory, ignore_errors=True)

        xyz = {'symbols': ('O', 'H', 'H'),
               'isotopes': (16, 1, 1),
               'coords': ((0.0, 0.0, 0.0),
                          (0.0, 0.75, 0.58),
                          (0.0, -0.75, 0.58))}
        
        cls.job_1 = ASEAdapter(execution_type='incore',
                               job_type='sp',
                               project='test_1',
                               project_directory=os.path.join(cls.project_directory, 'test_1'),
                               species=[ARCSpecies(label='H2O', xyz=xyz)],
                               args={'keyword': {'calculator': 'torchani', 'model': 'ANI2x'}},
                               testing=True)

        cls.job_2 = ASEAdapter(execution_type='queue',
                               job_type='opt',
                               project='test_2',
                               project_directory=os.path.join(cls.project_directory, 'test_2'),
                               species=[ARCSpecies(label='H2O', xyz=xyz)],
                               args={'keyword': {'calculator': 'xtb', 'method': 'GFN2-xTB'}},
                               testing=True)
                               
        # ``set_files()`` already ran inside the constructor, against the local_path the adapter
        # resolved for itself. The reassignment below repoints the other tests at a flat scratch
        # directory, so keep the constructed paths for assertions about what ``set_files()`` wrote.
        cls.job_1_constructed_local_path = cls.job_1.local_path
        cls.job_2_constructed_local_path = cls.job_2.local_path

        cls.job_1.local_path = os.path.join(cls.project_directory, 'test_1')
        cls.job_2.local_path = os.path.join(cls.project_directory, 'test_2')
        cls.job_2.remote_path = '/path/to/remote'
        os.makedirs(cls.job_1.local_path, exist_ok=True)
        os.makedirs(cls.job_2.local_path, exist_ok=True)

    def _solvated_ase_job(self, name: str, args: dict | None = None, method: str = 'gfn2') -> ASEAdapter:
        """
        Construct an ASE job at a solvated level.

        Args:
            name (str): A unique name for the job's project directory.
            args (dict, optional): The job's args, naming the calculator.
            method (str, optional): The level's method.

        Returns:
            ASEAdapter: The constructed job.
        """
        return ASEAdapter(execution_type='incore',
                          job_type='sp',
                          project='test_solv',
                          project_directory=os.path.join(self.project_directory, f'test_solv_{name}'),
                          species=[ARCSpecies(label='H2O', smiles='O')],
                          level=Level(method=method, solvation_method='smd', solvent='water'),
                          args=args,
                          testing=True)

    def test_an_electronic_calculator_refuses_a_solvated_level(self):
        """ase_script.py forwards no solvent, so xtb, mopac, a generic or an unnamed calculator raises."""
        for calculator in ['xtb', 'mopac', 'emt', None]:
            with self.subTest(calculator=calculator):
                args = {'keyword': {'calculator': calculator}} if calculator else None
                with self.assertRaises(InputError) as raised:
                    self._solvated_ase_job(name=str(calculator), args=args)
                self.assertIn('smd', str(raised.exception))
                self.assertIn('ASEAdapter', str(raised.exception))

    def test_a_machine_learned_calculator_refuses_a_solvated_level(self):
        """UMA, TorchANI and fairchem get no solvent either, so a solvated level raises."""
        for name, kwargs in {'uma': {'method': 'uma'},
                             'torchani': {'args': {'keyword': {'calculator': 'torchani'}}},
                             'fairchem': {'args': {'keyword': {'calculator': 'fairchem'}}}}.items():
            with self.subTest(calculator=name):
                with self.assertRaises(InputError) as raised:
                    self._solvated_ase_job(name=name, **kwargs)
                self.assertIn('ASEAdapter', str(raised.exception))

    def test_get_python_executable(self):
        """Test resolving the python executable environment"""
        with patch('arc.job.adapters.ase_adapter.settings', {'TANI_PYTHON': '/path/to/tani_python'}):
            exe = self.job_1.get_python_executable()
            self.assertEqual(exe, '/path/to/tani_python')

        with patch('arc.job.adapters.ase_adapter.settings', {'XTB_PYTHON': '/path/to/xtb_python'}):
            exe = self.job_2.get_python_executable()
            self.assertEqual(exe, '/path/to/xtb_python')

    def test_write_input_file(self):
        """Test writing the YAML input file for the ASE script"""
        self.job_1.write_input_file()
        input_path = os.path.join(self.job_1.local_path, 'input.yml')
        self.assertTrue(os.path.isfile(input_path))
        data = read_yaml_file(input_path)
        self.assertEqual(data['job_type'], 'sp')
        self.assertEqual(data['settings']['calculator'], 'torchani')
        self.assertEqual(data['settings']['model'], 'ANI2x')
        self.assertEqual(data['xyz']['symbols'], ('O', 'H', 'H'))

    def test_write_submit_script(self):
        """Test writing the submission script for queue execution"""
        self.job_2.python_executable = '/fake/python'
        self.job_2.write_submit_script()
        submit_path = os.path.join(self.job_2.local_path, 'submit.sh')
        self.assertTrue(os.path.isfile(submit_path))
        with open(submit_path, 'r') as f:
            content = f.read()
        self.assertIn('/fake/python', content)
        self.assertIn('--yml_path /path/to/remote', content)
        self.assertIn('ase_script.py', content)

    def test_set_files(self):
        """Test properly assigning upload and download files"""
        self.job_2.set_files()
        self.assertTrue(any('submit.sh' in f['local'] for f in self.job_2.files_to_upload))
        self.assertTrue(any('input.yml' in f['local'] for f in self.job_2.files_to_upload))
        self.assertTrue(any('ase_script.py' in f['local'] for f in self.job_2.files_to_upload))
        self.assertTrue(any('output.yml' in f['local'] for f in self.job_2.files_to_download))

    def test_set_files_writes_the_files_of_a_queue_job(self):
        """Test that constructing a queue job already writes its submit script and input file"""
        # JobAdapter.execute() calls upload_files() before execute_queue(), so the files must be on
        # disk once the job object exists, not when it is executed.
        xyz = {'symbols': ('O', 'H', 'H'),
               'isotopes': (16, 1, 1),
               'coords': ((0.0, 0.0, 0.0), (0.0, 0.75, 0.58), (0.0, -0.75, 0.58))}
        fake_server = {'test_server': {'cluster_soft': 'PBS', 'un': 'test_user'}}
        # arc.job.adapter and arc.job.adapters.ase_adapter share this one dict object.
        with patch.dict(servers, fake_server):
            job_3 = ASEAdapter(execution_type='queue',
                               job_type='directed_scan',
                               project='test_3',
                               project_directory=os.path.join(self.project_directory, 'test_3'),
                               species=[ARCSpecies(label='H2O', xyz=xyz)],
                               args={'keyword': {'calculator': 'xtb'},
                                     'block': {'queue': 'test_q',
                                               'env_setup': 'conda activate uma_env',
                                               'python': '/remote/python'}},
                               server='test_server',
                               testing=True)
        submit_path = os.path.join(job_3.local_path, 'submit.sh')
        self.assertTrue(os.path.isfile(submit_path))
        self.assertTrue(os.path.isfile(os.path.join(job_3.local_path, 'input.yml')))
        # Every file the job says it will upload must exist, or ssh.upload_file() raises an InputError.
        for file_dict in job_3.files_to_upload:
            self.assertTrue(os.path.isfile(file_dict['local']), msg=f"missing {file_dict['file_name']}")
        with open(submit_path, 'r') as f:
            content = f.read()
        self.assertIn('#PBS -q test_q', content)
        self.assertIn('conda activate uma_env', content)
        self.assertIn('/remote/python', content)

    def build_queue_job(self, cluster_soft, project, server='test_server', block=None, **kwargs):
        """
        Build a queue-executed ASE job against a fake server, and read back the submit script it
        wrote. Everything happens inside the ``servers`` patch, since the adapter re-reads
        ``servers[self.server]['cluster_soft']`` whenever it resolves the submit filename.

        Args:
            cluster_soft (str): The ``cluster_soft`` entry to give the fake server.
            project (str): The project name, used to keep the jobs' directories apart.
            server (str, optional): The server name to register the fake server under.
            block (dict, optional): The level's ``args['block']`` execution knobs.
            kwargs: Further keyword arguments for the ``ASEAdapter`` constructor.

        Returns:
            Tuple[ASEAdapter, str, str]: The job, its submit filename, and the script's content.
        """
        xyz = {'symbols': ('O', 'H', 'H'),
               'isotopes': (16, 1, 1),
               'coords': ((0.0, 0.0, 0.0), (0.0, 0.75, 0.58), (0.0, -0.75, 0.58))}
        fake_server = {server: {'cluster_soft': cluster_soft, 'un': 'test_user',
                                'queues': {'server_default_q': '24:00:00', 'other_q': '48:00:00'}}}
        with patch.dict(servers, fake_server):
            job = ASEAdapter(execution_type='queue',
                             job_type='opt',
                             project=project,
                             project_directory=os.path.join(self.project_directory, project),
                             species=[ARCSpecies(label='H2O', xyz=xyz)],
                             args={'keyword': {'calculator': 'xtb'}, 'block': block or dict()},
                             server=server,
                             testing=True,
                             **kwargs)
            submit_filename = job.determine_submit_filename()
        with open(os.path.join(job.local_path, submit_filename), 'r') as f:
            content = f.read()
        return job, submit_filename, content

    def test_submit_filename_is_the_one_the_submission_path_invokes(self):
        """Test that a queue job's script is written under the filename submit_job() invokes"""
        # local.submit_job()/ssh.submit_job() name the file to submit as submit_filenames[cluster_soft],
        # looked up verbatim, so writing 'submit.sh' on a Slurm server submits a file that is not there.
        for cluster_soft in ('PBS', 'Slurm'):
            with self.subTest(cluster_soft=cluster_soft):
                job, submit_filename, _ = self.build_queue_job(cluster_soft, f'test_fname_{cluster_soft}')
                self.assertEqual(submit_filename, submit_filenames[cluster_soft])
                self.assertTrue(os.path.isfile(os.path.join(job.local_path, submit_filenames[cluster_soft])))
                self.assertIn(submit_filenames[cluster_soft], [f['file_name'] for f in job.files_to_upload])

    def test_submit_filename_guard_admits_only_what_the_lookup_can_serve(self):
        """Test that a cluster_soft spelling settings does not carry falls back instead of raising"""
        # submit_filenames is keyed by the exact settings spelling ('PBS', 'Slurm'), so a guard that
        # accepts any casing hands the lookup a key it does not have and raises KeyError mid-construction.
        for cluster_soft in ('slurm', 'pbs', 'SLURM', 'HTCondor', 'OGE'):
            with self.subTest(cluster_soft=cluster_soft):
                job, submit_filename, _ = self.build_queue_job(cluster_soft, f'test_case_{cluster_soft}')
                self.assertEqual(submit_filename, 'submit.sh')

    def test_write_submit_script_warns_on_a_scheduler_with_no_template(self):
        """Test that a queue job on a scheduler ase_submit has no template for says so"""
        # ase_submit covers PBS and Slurm only; HTCondor's submit file is a condor description
        # file rather than a shell script, so the adapter writes the bare script and warns.
        with self.assertLogs('arc', level='WARNING') as captured:
            _, submit_filename, content = self.build_queue_job('HTCondor', 'test_no_template')
        self.assertEqual(submit_filename, 'submit.sh')
        self.assertNotIn('#PBS', content)
        self.assertNotIn('#SBATCH', content)
        self.assertTrue(any('ASE submit templates exist only for' in line for line in captured.output))

    def test_write_submit_script_enters_the_local_path_of_a_local_server(self):
        """Test that a queue job on the 'local' server cd's into its local path, not its remote path"""
        # The shared queue path submits a local job from local_path, while _initialize_adapter() still
        # constructs a remote_path; a script that cd's into the latter fails before ASE ever runs.
        job, _, content = self.build_queue_job('PBS', 'test_local_pwd', server='local')
        self.assertIn(f'cd "{job.local_path}"', content)
        self.assertNotIn(job.remote_path, content)

    def test_write_submit_script_records_the_resolved_queue(self):
        """Test that the queue a job is submitted to is recorded in attempted_queues"""
        # trsh_job_queue() moves a failed job to the next queue by filtering on attempted_queues,
        # so a queue that never lands there is retried forever.
        job, _, content = self.build_queue_job('PBS', 'test_queue_default')
        self.assertEqual(job.attempted_queues, ['server_default_q'])
        self.assertIn('#PBS -q server_default_q', content)

        job, _, content = self.build_queue_job('PBS', 'test_queue_block', block={'queue': 'block_q'})
        self.assertEqual(job.attempted_queues, ['block_q'])
        self.assertIn('#PBS -q block_q', content)

    def test_write_submit_script_requests_the_job_walltime(self):
        """Test that max_job_time reaches the submit script rather than the queue's own default"""
        _, _, pbs_content = self.build_queue_job('PBS', 'test_walltime_pbs', max_job_time=12.0)
        self.assertIn('#PBS -l walltime=12:00:00', pbs_content)

        _, _, slurm_content = self.build_queue_job('Slurm', 'test_walltime_slurm', max_job_time=48.0)
        self.assertIn('#SBATCH -t 2-0:00:00', slurm_content)  # Slurm's t_max_format is days

    def test_execute_queue_submits_through_the_shared_queue_path(self):
        """Test that a queue job is submitted through JobAdapter.legacy_queue_execution()"""
        # set_files() wrote the files and JobAdapter.execute() uploaded them, so an execute_queue()
        # that submits by itself bypasses the shared ssh pool and the 'local' server branch with it.
        job, _, _ = self.build_queue_job('PBS', 'test_execute_queue')
        with patch('arc.job.adapter.JobAdapter.legacy_queue_execution') as submission:
            job.execute_queue()
        submission.assert_called_once_with()

    def test_get_queue_submit_script_rejects_a_scheduler_with_no_template(self):
        """Test that composing a script for a cluster software ase_submit has no template for raises"""
        # Reachable only by adding a scheduler to QUEUE_CLUSTER_SOFT without giving ase_submit its
        # template, which would otherwise write a submit script with no scheduler directives at all.
        job, _, _ = self.build_queue_job('PBS', 'test_no_ase_template')
        with self.assertRaises(NotImplementedError):
            job.get_queue_submit_script(command='python ase_script.py',
                                        config=job.determine_submit_config(),
                                        cluster_soft='htcondor')

    def test_set_files_does_not_write_for_an_incore_job(self):
        """Test that an incore job writes no submit script (it writes its input when it executes)"""
        # Assert against the directory set_files() actually wrote to, not the scratch directory
        # setUpClass repoints local_path at afterwards - there, nothing is ever written and the
        # assertion cannot fail.
        self.assertTrue(os.path.isdir(self.job_1_constructed_local_path))
        self.assertEqual([entry for entry in os.listdir(self.job_1_constructed_local_path)
                          if entry.startswith('submit.')], list())
        self.assertTrue(all('submit.sh' not in f['local'] for f in self.job_1.files_to_upload))

    def test_determine_constraints(self):
        """Test that a directed scan derives a 1-indexed dihedral constraint from torsions/dihedrals"""
        xyz = {'symbols': ('O', 'H', 'H'),
               'isotopes': (16, 1, 1),
               'coords': ((0.0, 0.0, 0.0), (0.0, 0.75, 0.58), (0.0, -0.75, 0.58))}
        job = ASEAdapter(execution_type='incore',
                         job_type='directed_scan',
                         project='test_c',
                         project_directory=os.path.join(self.project_directory, 'test_c'),
                         species=[ARCSpecies(label='H2O', xyz=xyz)],
                         torsions=[[0, 1, 2, 3]],
                         dihedrals=[60.0],
                         args={'keyword': {'calculator': 'xtb'}},
                         testing=True)
        # torsions are 0-indexed; the returned constraint must be 1-indexed, as xTB/Gaussian expect.
        self.assertEqual(job.determine_constraints(), [([1, 2, 3, 4], 60.0)])

    def test_apply_constraints_converts_to_zero_indexed(self):
        """Test that apply_constraints translates ARC's 1-indexed dihedral to ASE's 0-indexed FixInternals"""
        atoms = Atoms('C4', positions=[(0.0, 0.0, 0.0), (1.5, 0.0, 0.0),
                                       (2.0, 1.4, 0.0), (3.5, 1.4, 0.0)])
        apply_constraints(atoms, [([1, 2, 3, 4], 90.0)])
        self.assertEqual(len(atoms.constraints), 1)
        dihedrals = atoms.constraints[0].todict()['kwargs']['dihedrals_deg']
        self.assertEqual(dihedrals, [[90.0, [0, 1, 2, 3]]])

    def test_parse_results(self):
        """Test parsing dummy output YAML back into object attributes"""
        output_data = {
            'sp': -76.0,
            'opt_xyz': {'symbols': ('O', 'H', 'H'), 'coords': ((0.0, 0.0, 0.0), (0.0, 0.76, 0.59), (0.0, -0.76, 0.59))},
            'freqs': [1500.0, 3600.0, 3700.0],
            'modes': [[[0.0, 0.0, 0.1]]],
            'reduced_masses': [1.0, 1.0, 1.0],
            'force_constants': [1.0, 2.0, 3.0]
        }
        save_yaml_file(os.path.join(self.job_1.local_path, 'output.yml'), output_data)
        self.job_1.parse_results()
        self.assertEqual(self.job_1.electronic_energy, -76.0)
        self.assertEqual(self.job_1.frequencies, [1500.0, 3600.0, 3700.0])
        self.assertEqual(self.job_1.force_constants, [1.0, 2.0, 3.0])
        self.assertIsNotNone(self.job_1.xyz_out)
        self.assertAlmostEqual(self.job_1.xyz_out['coords'][1][1], 0.76)

    def test_to_kJmol(self):
        """Test utility conversion function to_kJmol"""
        self.assertAlmostEqual(to_kJmol(1.0), 96.48534, places=5)
        self.assertAlmostEqual(to_kJmol(27.21138), 2625.49937, places=5)

    def test_is_linear(self):
        """Test the is_linear helper function in ase_script"""
        from ase import Atoms
        # 1. Monatomic (H)
        h = Atoms('H', positions=[(0.0, 0.0, 0.0)])
        self.assertFalse(is_linear(h))

        # 2. Diatomic (H2)
        h2 = Atoms('H2', positions=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.74)])
        self.assertTrue(is_linear(h2))

        # 3. Linear triatomic (CO2)
        co2 = Atoms('CO2', positions=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.16), (0.0, 0.0, -1.16)])
        self.assertTrue(is_linear(co2))

        # 4. Non-linear triatomic (H2O)
        h2o = Atoms('H2O', positions=[(0.0, 0.0, 0.0), (0.0, 0.75, 0.58), (0.0, -0.75, 0.58)])
        self.assertFalse(is_linear(h2o))

    def test_numpy_vibrational_analysis(self):
        """Test fallback numpy vibrational analysis directly"""
        masses = np.array([16.0, 1.0, 1.0])
        n_atoms = len(masses)
        # Create a hessian with some very small eigenvalues (for translations/rotations)
        # and some large ones.
        hessian = np.zeros((3 * n_atoms, 3 * n_atoms))
        for i in range(6, 9):
            hessian[i, i] = 10.0
        
        results = numpy_vibrational_analysis(masses, hessian)
        self.assertIn('freqs', results)
        self.assertIn('modes', results)
        self.assertIn('force_constants', results)
        self.assertIn('reduced_masses', results)
        print(results['freqs'])
        # nonlinear (len > 2), filters out first 6 modes
        self.assertEqual(len(results['freqs']), 3)
        self.assertEqual(len(results['modes']), 3)
        self.assertEqual(len(results['force_constants']), 3)
        self.assertEqual(len(results['reduced_masses']), 3)

        # 3 atom linear species, actual hessian from computation in Orca 6.0.0 r2scan-3c for O=C=O
        hessian = np.array(\
            [[ 1.47625806e-01,  2.29436182e-05,  1.34550341e-05, -7.38129035e-02,
            -7.97506445e-06, -4.70698398e-06, -7.38129030e-02, -7.97743334e-06,
            -4.70838645e-06],
            [ 2.29436182e-05,  1.49024440e+00,  7.76950445e-01, -1.49650473e-05,
            -7.45122209e-01, -3.88386820e-01, -1.49696914e-05, -7.45122187e-01,
            -3.88386839e-01],
            [ 1.34550341e-05,  7.76950445e-01,  5.96226997e-01, -8.74599081e-06,
            -3.88563609e-01, -2.98113486e-01, -8.74870706e-06, -3.88563621e-01,
            -2.98113511e-01],
            [-7.38129035e-02, -1.49650473e-05, -8.74599081e-06,  3.68163144e-02,
            9.08896394e-06,  5.35084314e-06,  3.69965890e-02,  2.38052672e-06,
            1.37531791e-06],
            [-7.97506445e-06, -7.45122209e-01, -3.88563609e-01,  9.08896394e-06,
            7.93484601e-01,  4.37753696e-01,  2.38165713e-06, -4.83623921e-02,
            -4.92784793e-02],
            [-4.70698398e-06, -3.88386820e-01, -2.98113486e-01,  5.35084314e-06,
            4.37753696e-01,  2.89551995e-01,  1.37597060e-06, -4.92784828e-02,
            8.56149142e-03],
            [-7.38129030e-02, -1.49696914e-05, -8.74870706e-06,  3.69965890e-02,
            2.38165713e-06,  1.37597060e-06,  3.68163139e-02,  9.09247043e-06,
            5.35290250e-06],
            [-7.97743334e-06, -7.45122187e-01, -3.88563621e-01,  2.38052672e-06,
            -4.83623921e-02, -4.92784828e-02,  9.09247043e-06,  7.93484579e-01,
            4.37753711e-01],
            [-4.70838645e-06, -3.88386839e-01, -2.98113511e-01,  1.37531791e-06,
            -4.92784793e-02,  8.56149142e-03,  5.35290250e-06,  4.37753711e-01,
            2.89552020e-01],])
        masses = np.array([12.0, 16.0, 16.0])
        freqs = np.array([0., 0., 0., 0., 0., 666.85873322, 668.56887375, 1362.1172728, 2423.3776014])

        conv_factor = 27.211386245988 / (0.529177210903 ** 2)
        results = numpy_vibrational_analysis(masses, hessian * conv_factor, is_linear=True)
        self.assertEqual(len(results['freqs']), 4)
        for i, val in enumerate(freqs[5:]):
            self.assertAlmostEqual(results['freqs'][i], val, delta=1e-3)

    def test_write_input_file_scan(self):
        """
        Test that a scan job writes torsions, scan resolution and the real bond graph into the input file.
        The script cannot import ARC or RMG-Py, so the graph has to travel in this file. Without it the script
        infers connectivity from the geometry and cannot tell a stretched bond from a close contact.
        """
        scan_dir = os.path.join(self.project_directory, 'scan_input')
        os.makedirs(scan_dir, exist_ok=True)
        job = ASEAdapter(execution_type='incore',
                         job_type='scan',
                         project='test_scan',
                         project_directory=scan_dir,
                         species=[ARCSpecies(label='ethane', xyz=ETHANE_XYZ)],
                         torsions=[[2, 0, 1, 5]],
                         args={'keyword': {'calculator': 'uma', 'model': 'uma-s-1p2'},
                               'trsh': {'scan_res': 8.0}},
                         testing=True)
        job.local_path = scan_dir
        job.write_input_file()
        data = read_yaml_file(os.path.join(scan_dir, 'input.yml'))
        self.assertEqual(data['job_type'], 'scan')
        self.assertEqual(data['torsions'], [[2, 0, 1, 5]])
        self.assertEqual(data['scan_res'], 8.0)
        self.assertEqual([sorted(bond) for bond in data['bonds']], ETHANE_BONDS)

    def test_determine_bonds_declines_a_graph_that_does_not_match_the_geometry(self):
        """A bond graph whose atom count disagrees with the xyz must be withheld, not sent.

        Its indices would address different atoms than the geometry does, so the script would
        rotate the wrong group -- strictly worse than inferring connectivity from the geometry.
        """
        job = ASEAdapter(execution_type='incore',
                         job_type='scan',
                         project='test_bonds',
                         project_directory=os.path.join(self.project_directory, 'bond_mismatch'),
                         species=[ARCSpecies(label='ethane', xyz=ETHANE_XYZ)],
                         torsions=[[2, 0, 1, 5]],
                         args={'keyword': {'calculator': 'uma', 'model': 'uma-s-1p2'}},
                         testing=True)
        self.assertEqual([sorted(bond) for bond in job.determine_bonds()], ETHANE_BONDS)
        job.species[0].mol.atoms = job.species[0].mol.atoms[:-1]
        self.assertIsNone(job.determine_bonds())
        job.species[0].mol = None
        self.assertIsNone(job.determine_bonds())

    def test_rotor_top(self):
        """Test resolving the rotating group across a pivot bond"""
        atoms = Atoms(symbols=ETHANE_XYZ['symbols'], positions=ETHANE_XYZ['coords'])
        # The dihedral is [2, 0, 1, 5]; pivots are atoms 0 and 1. The group on the atom-1 side is
        # that carbon and its three hydrogens (5, 6, 7).
        self.assertEqual(rotor_top(atoms, 0, 1), [1, 5, 6, 7])
        self.assertEqual(rotor_top(atoms, 1, 0), [0, 2, 3, 4])
        # A pivot bond inside a ring is ill-defined for a 1D rotor.
        cyclopropane = Atoms(symbols=('C', 'C', 'C'),
                             positions=((0.0, 0.87, 0.0), (0.75, -0.43, 0.0), (-0.75, -0.43, 0.0)))
        with self.assertRaises(ValueError):
            rotor_top(cyclopropane, 0, 1)
        # Pivots that are not bonded cannot define a rotating group.
        with self.assertRaises(ValueError):
            rotor_top(atoms, 2, 5)
        # A stretched pivot bond (the TS case) falls outside the default cutoff, but only the pivot
        # pair gets the looser allowance, so the top is still resolved and no spurious ring appears.
        stretched = ETHANE_XYZ['coords'][:1] + ((0.0, 0.0, -1.9),) + ETHANE_XYZ['coords'][2:]
        ts_like = Atoms(symbols=ETHANE_XYZ['symbols'], positions=stretched)
        self.assertEqual(rotor_top(ts_like, 0, 1), [1, 5, 6, 7])
        # Pulled far enough apart, they are no longer a bond at all.
        with self.assertRaises(ValueError):
            rotor_top(ts_like, 0, 1, pivot_mult=1.0)

    def test_rotor_top_does_not_invent_a_ring_from_1_3_neighbours(self):
        """A branched centre must not fuse its own substituents into a ring.

        1,1-dimethylhydrazine at its UMA geometry: three heavy atoms hang off the central N, and
        their mutual 1-3 distances are 2.33-2.38 A against covalent-radii sums of 1.47-1.52. ASE's
        default 0.3 A per-atom `skin` adds 0.6 A to the pair cutoff on top of `mult`, which is
        just enough to call every one of those pairs a bond -- fusing C-N-C into a triangle and
        rejecting EVERY rotor in the molecule as "part of a ring". Ethane above cannot catch this;
        it has no branched centre and so no 1-3 heavy-atom pair at all.

        Across the C-N pivot only that methyl rotates, and across the N-N pivot only the NH2 group.
        """
        dimethylhydrazine = Atoms(symbols=('C', 'N', 'C', 'N', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                                  positions=((-1.118847, -0.669646, -0.028393),
                                             (-0.009246, 0.167280, -0.447017),
                                             (1.247329, -0.422511, -0.022045),
                                             (-0.142324, 1.426467, 0.275443),
                                             (-1.185280, -0.789891, 1.055869),
                                             (-2.055637, -0.216790, -0.352617),
                                             (-1.038689, -1.652379, -0.494636),
                                             (1.377564, -1.399658, -0.494636),
                                             (2.086537, 0.213596, -0.334188),
                                             (1.293624, -0.549481, 1.069229),
                                             (0.602477, 2.019935, -0.081734),
                                             (-0.994088, 1.851965, -0.082191)))
        self.assertEqual(rotor_top(dimethylhydrazine, 1, 0), [0, 4, 5, 6])
        self.assertEqual(rotor_top(dimethylhydrazine, 1, 3), [3, 10, 11])

    def test_rotor_top_keeps_an_atom_whose_only_bond_is_stretched(self):
        """A stretched NON-pivot bond must not silently drop its atom from the top.

        With `skin=0.0` a graph from the geometry has a bond only where `d < mult * sum_r`. A bond
        stretched past that cutoff is absent, and an atom whose only bond is the stretched one leaves
        the graph altogether. Here, with the bond of atom 5 at 1.40 A, the top is then `[1, 6, 7]`: for
        the torsion `[2, 0, 1, 5]` atom 5 stands still while the rest of its own methyl turns. The C-H
        cutoff here is 1.2 * 1.07 = 1.284 A, so the loss starts at 1.29 A -- well inside the range
        a TS or a distorted scan point reaches. `pivot_mult` allows for this only in the pivot bond.

        So `bonds` is needed: distance alone cannot tell a stretched bond from a separate fragment,
        and with the real graph the stretch is irrelevant because the bond is simply known. Without
        `bonds` the atom is left out, but a warning names it.
        """
        atoms = Atoms(symbols=ETHANE_XYZ['symbols'], positions=ETHANE_XYZ['coords'])
        axis = atoms.positions[5] - atoms.positions[1]
        atoms.positions[5] = atoms.positions[1] + axis / np.linalg.norm(axis) * 1.40
        self.assertEqual(rotor_top(atoms, 0, 1, bonds=ETHANE_BONDS), [1, 5, 6, 7])
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            self.assertEqual(rotor_top(atoms, 0, 1), [1, 6, 7])
        self.assertIn('[5]', captured.getvalue())

    def test_rotor_top_does_not_bridge_separate_fragments(self):
        """Two molecules that merely sit close must not be fused into one rotating top.

        ARC scans rotors on multi-fragment geometries (a van der Waals complex, a bimolecular TS),
        where the second fragment is legitimately connected to neither pivot. A repair by distance,
        which joins the nearest cross-fragment pair under `pivot_mult` until one component remains,
        would silently rotate the other molecule along with the top, or raise if it cannot reach it.

        Two details make the test fail on such a repair:

        - The 3.6 A offset sits INSIDE the window where that repair fires. The closest
          cross-fragment pair is C-C at 1.37 x the covalent-radii sum: above `mult` (1.2, so the
          two are separate components to begin with) and below `pivot_mult` (1.8, so a
          distance-based repair would bridge them). At 5.0 A the ratio is 2.3, past the allowance,
          so nothing would be bridged.
        - The offset is NEGATIVE, putting the second fragment on the `pivot_2` side. Shifted the
          other way it approaches `pivot_1` instead, so a bridged fragment joins the FIXED side and
          never shows up in the returned top.
        """
        coords = list(ETHANE_XYZ['coords'])
        shifted = [(x, y, z - 3.6) for x, y, z in ETHANE_XYZ['coords']]
        atoms = Atoms(symbols=ETHANE_XYZ['symbols'] * 2, positions=coords + shifted)
        for bonds in (None, ETHANE_BONDS):
            with contextlib.redirect_stdout(io.StringIO()):
                top = rotor_top(atoms, 0, 1, bonds=bonds)
            self.assertEqual(top, [1, 5, 6, 7], msg=f'bonds={bonds is not None}')

    def test_rotor_top_trusts_the_bond_graph_over_the_geometry(self):
        """A close non-bonded contact must not become a bond when the real graph says otherwise.

        Atom 2 is a hydrogen on the fixed-side carbon, dragged to within C-H bonding distance of the
        rotating-side carbon. Geometrically that closes a 0-2-1 triangle, so the pivot bond reads as
        part of a ring and the scan is rejected outright -- a real rotor refused over a contact that
        is not a bond. The bond graph resolves the same geometry correctly.
        """
        atoms = Atoms(symbols=ETHANE_XYZ['symbols'], positions=ETHANE_XYZ['coords'])
        atoms.positions[2] = atoms.positions[1] + (0.0, 0.0, 1.05)
        self.assertEqual(rotor_top(atoms, 0, 1, bonds=ETHANE_BONDS), [1, 5, 6, 7])
        with self.assertRaises(ValueError):
            rotor_top(atoms, 0, 1)

    def test_relaxed_torsion_scan(self):
        """Test a full 1D relaxed torsional scan on the machinery (EMT keeps it hermetic)"""
        atoms = Atoms(symbols=ETHANE_XYZ['symbols'], positions=ETHANE_XYZ['coords'])
        atoms.calc = EMT()
        result = relaxed_torsion_scan(atoms, [2, 0, 1, 5], step_deg=8.0, nsteps=45,
                                      fmax=0.05, steps=100)
        # 8 deg over 360 deg is 46 points including the duplicated endpoint.
        self.assertEqual(len(result['energies']), 46)
        self.assertEqual(len(result['angles']), 46)
        self.assertEqual(result['angles'][0], 0.0)
        self.assertEqual(result['angles'][-1], 360.0)
        # The endpoint duplicates the start (a periodic grid).
        self.assertEqual(result['energies'][0], result['energies'][-1])
        self.assertTrue(all(np.isfinite(e) for e in result['energies']))
        self.assertEqual(result['top'], [1, 5, 6, 7])
        self.assertIn('fmax_worst', result)
        self.assertIn('branch_gap_max', result)
        # A non-positive resolution or a zero-length grid is rejected before any division.
        with self.assertRaises(ValueError):
            relaxed_torsion_scan(atoms, [2, 0, 1, 5], step_deg=8.0, nsteps=0)
        with self.assertRaises(ValueError):
            relaxed_torsion_scan(atoms, [2, 0, 1, 5], step_deg=0.0, nsteps=45)

    def test_run_torsion_scan_output_is_parseable(self):
        """Test that run_torsion_scan output is readable by ARC's YAML scan parser, in kJ/mol"""
        atoms = Atoms(symbols=ETHANE_XYZ['symbols'], positions=ETHANE_XYZ['coords'])
        atoms.calc = EMT()
        input_dict = {'torsions': [[2, 0, 1, 5]], 'scan_res': 8.0}
        result = run_torsion_scan(atoms, input_dict, settings={'fmax': 0.05, 'steps': 100})
        self.assertEqual(len(result['energies']), 46)
        scan_dir = os.path.join(self.project_directory, 'scan_output')
        os.makedirs(scan_dir, exist_ok=True)
        out_path = os.path.join(scan_dir, 'output.yml')
        save_yaml_file(out_path, {'energies': result['energies'], 'angles': result['angles']})
        energies, angles = parse_1d_scan_energies(log_file_path=out_path)
        self.assertIsNotNone(energies)
        self.assertIsNotNone(angles)
        self.assertEqual(len(energies), 46)
        self.assertEqual(len(angles), 46)
        self.assertAlmostEqual(min(energies), 0.0)  # parser zeroes the minimum, in kJ/mol
        self.assertGreaterEqual(min(energies), 0.0)

    def test_run_torsion_scan_rejects_multiple_torsions(self):
        """Test that a 1D scan refuses more than one torsion"""
        atoms = Atoms(symbols=ETHANE_XYZ['symbols'], positions=ETHANE_XYZ['coords'])
        atoms.calc = EMT()
        with self.assertRaises(ValueError):
            run_torsion_scan(atoms, {'torsions': [[2, 0, 1, 5], [3, 0, 1, 6]], 'scan_res': 8.0}, settings={})
        with self.assertRaises(ValueError):
            run_torsion_scan(atoms, {'torsions': None, 'scan_res': 8.0}, settings={})
        # A non-positive scan resolution is rejected before the 360/scan_res division.
        with self.assertRaises(ValueError):
            run_torsion_scan(atoms, {'torsions': [[2, 0, 1, 5]], 'scan_res': 0.0}, settings={})
        # A resolution that does not close the revolution would corrupt the periodic grid.
        with self.assertRaises(ValueError):
            run_torsion_scan(atoms, {'torsions': [[2, 0, 1, 5]], 'scan_res': 7.0}, settings={})

    def test_merge_scan_branches(self):
        """Test folding the forward and backward walks onto one grid and keeping the lower branch"""
        nsteps = 4
        # The forward walk is trapped high from its second point on; the backward walk (which
        # visits the grid in reverse) is the low branch there. The merge must take each pointwise.
        e_f = [0.0, 1.0, 9.0, 9.0, 0.0]
        e_b = [0.0, 5.0, 2.0, 3.0, 0.0]
        merged, grid_f, grid_b, coords = merge_scan_branches(e_f, e_b, nsteps)
        # Backward index n lands on grid point (-n) % 4, so e_b maps onto [0.0, 3.0, 2.0, 5.0].
        self.assertEqual(list(grid_f), [0.0, 1.0, 9.0, 9.0])
        self.assertEqual(list(grid_b), [0.0, 3.0, 2.0, 5.0])
        self.assertEqual(list(merged), [0.0, 1.0, 2.0, 5.0])
        self.assertIsNone(coords)  # no geometries supplied
        # The endpoint of each walk folds back onto grid point 0 and must not lose a lower value.
        merged, _, _, _ = merge_scan_branches([5.0, 1.0, 2.0, 3.0, 0.0], [5.0, 6.0, 7.0, 8.0, 9.0], nsteps)
        self.assertEqual(merged[0], 0.0)
        # Geometries follow whichever branch won at each grid point.
        coords_f = [('f', n) for n in range(nsteps + 1)]
        coords_b = [('b', n) for n in range(nsteps + 1)]
        merged, _, _, coords = merge_scan_branches(e_f, e_b, nsteps, coords_f, coords_b)
        self.assertEqual(coords[1], ('f', 1))  # forward won here (1.0 < 3.0)
        self.assertEqual(coords[2], ('b', 2))  # backward won here (2.0 < 9.0)
        self.assertEqual(coords[3], ('b', 1))  # backward index 1 folds onto grid point 3

    def test_scan_coords_are_parseable(self):
        """Test that the relaxed scan geometries round-trip through ARC's YAML coords parser"""
        atoms = Atoms(symbols=ETHANE_XYZ['symbols'], positions=ETHANE_XYZ['coords'])
        atoms.calc = EMT()
        input_dict = {'torsions': [[2, 0, 1, 5]], 'scan_res': 40.0, 'xyz': ETHANE_XYZ}
        result = run_torsion_scan(atoms, input_dict, settings={'fmax': 0.05, 'steps': 50})
        self.assertEqual(len(result['scan_coords']), 10)
        self.assertEqual(result['scan_coords'][0]['symbols'], ETHANE_XYZ['symbols'])
        self.assertEqual(result['scan_coords'][0]['isotopes'], ETHANE_XYZ['isotopes'])
        scan_dir = os.path.join(self.project_directory, 'scan_coords')
        os.makedirs(scan_dir, exist_ok=True)
        out_path = os.path.join(scan_dir, 'output.yml')
        save_yaml_file(out_path, {'energies': result['energies'], 'angles': result['angles'],
                                  'scan_coords': result['scan_coords']})
        traj = parse_1d_scan_coords(log_file_path=out_path)
        self.assertIsNotNone(traj)
        self.assertEqual(len(traj), 10)
        self.assertEqual(len(traj[0]['coords']), len(ETHANE_XYZ['symbols']))

    def test_scan_convergence_warning(self):
        """Test that only an untrustworthy scan is called out"""
        clean = {'converged': True, 'fmax_worst': 0.004, 'branch_gap_max': 0.001}
        self.assertIsNone(scan_convergence_warning(clean, fmax=0.005))
        loose = {'converged': False, 'fmax_worst': 0.9, 'branch_gap_max': 0.001}
        self.assertIn('0.9', scan_convergence_warning(loose, fmax=0.005))
        split = {'converged': True, 'fmax_worst': 0.004, 'branch_gap_max': 0.5}
        self.assertIn('different conformers', scan_convergence_warning(split, fmax=0.005))

    def test_set_scan_torsions_from_rotors_dict(self):
        """Test that a scheduler-dispatched rotor (rotors_dict + rotor_index, torsions None) resolves"""
        scan_dir = os.path.join(self.project_directory, 'scan_rotor_index')
        os.makedirs(scan_dir, exist_ok=True)
        spc = ARCSpecies(label='ethane', xyz=ETHANE_XYZ)
        spc.determine_rotors()
        job = ASEAdapter(execution_type='incore',
                         job_type='scan',
                         project='test_scan',
                         project_directory=scan_dir,
                         species=[spc],
                         rotor_index=0,
                         args={'keyword': {'calculator': 'uma', 'model': 'uma-s-1p2'}},
                         testing=True)
        self.assertIsNone(job.torsions)  # the scheduler leaves this unset
        job.local_path = scan_dir
        job.write_input_file()
        # The scan is resolved from rotors_dict and back-filled, since the scheduler later reads
        # job.torsions[0] directly when the job returns.
        expected = [[atom - 1 for atom in spc.rotors_dict[0]['scan']]]
        self.assertEqual(job.torsions, expected)
        data = read_yaml_file(os.path.join(scan_dir, 'input.yml'))
        self.assertEqual(data['torsions'], expected)
        self.assertIsNotNone(data['torsions'][0])


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
