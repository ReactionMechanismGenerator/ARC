#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.job.adapters.ts.orca_neb module.
"""

import math
import os
import shutil
import tempfile
import datetime
import unittest
import unittest.mock
import pytest

from arc.common import ARC_TESTING_PATH, almost_equal_coords
from arc.exceptions import SettingsError
from arc.job.adapters.ts.orca_neb import OrcaNEBAdapter
from arc.level import Level
from arc.output import _get_neb_succeeded
from arc.reaction import ARCReaction
from arc.species.converter import str_to_xyz
from arc.species.species import ARCSpecies


class TestOrcaNEB(unittest.TestCase):
    """
    Contains unit tests for the OrcaNEBAdapter class.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        
        cls.project_directory = tempfile.mkdtemp(prefix='test_OrcaNEBAdapter_')
        cls.addClassCleanup(shutil.rmtree, cls.project_directory, ignore_errors=True)

        # Mock objects for both orca_neb and orca/adapter modules
        mock_input_filenames = {'orca_neb': 'input.in', 'orca': 'input.in'}
        mock_output_filenames = {'orca_neb': 'input.log', 'orca': 'input.log'}
        mock_servers = {'local': {'cluster_soft': 'local', 'un': 'user', 'queues': {}},
                        'remote_server': {'cluster_soft': 'PBS', 'un': 'user', 'path': '/home/user',
                                          'address': 'remote.host.edu', 'queues': {'q': '24:00:00'}},
                        'server_without_a_path': {'cluster_soft': 'PBS', 'un': 'user',
                                                  'address': 'remote.host.edu', 'queues': {'q': '24:00:00'}}}
        mock_submit_filenames = {'local': 'submit.sub', 'PBS': 'submit.sub'}
        mock_orca_neb_settings = {'keyword': {'interpolation': 'IDPP', 'nnodes': 15, 'preopt': 'true'}}
        mock_default_job_settings = {'job_total_memory_gb': 14, 'job_cpu_cores': 8}
        mock_t_max_format = {'local': 'hours', 'PBS': 'hours'}
        mock_submit_scripts = {'local': {'orca': 'mock submit script content'},
                               'remote_server': {'orca': 'mock submit script content'},
                               'server_without_a_path': {'orca': 'mock submit script content'}}

        # 1. Mock settings in orca_neb module
        cls.settings_patcher = unittest.mock.patch('arc.job.adapters.ts.orca_neb.settings', {
            'input_filenames': mock_input_filenames,
            'output_filenames': mock_output_filenames,
            'servers': mock_servers,
            'submit_filenames': mock_submit_filenames,
            'orca_neb_settings': mock_orca_neb_settings,
            'default_job_settings': mock_default_job_settings
        })
        cls.mock_settings = cls.settings_patcher.start()

        # 2. Mock settings in orca module (it's imported as OrcaAdapter)
        cls.orca_settings_patcher = unittest.mock.patch('arc.job.adapters.orca.settings', {
            'input_filenames': mock_input_filenames,
            'output_filenames': mock_output_filenames,
            'servers': mock_servers,
            'submit_filenames': mock_submit_filenames,
            'default_job_settings': mock_default_job_settings,
            'global_ess_settings': {}
        })
        cls.mock_orca_settings = cls.orca_settings_patcher.start()

        # 3. Mock module-level variables in arc.job.adapter and arc.job.adapters.ts.orca_neb's global scope
        cls.adapter_servers_patcher = unittest.mock.patch('arc.job.adapter.servers', mock_servers)
        cls.mock_adapter_servers = cls.adapter_servers_patcher.start()

        cls.adapter_submit_filenames_patcher = unittest.mock.patch('arc.job.adapter.submit_filenames', mock_submit_filenames)
        cls.mock_adapter_submit_filenames = cls.adapter_submit_filenames_patcher.start()

        cls.adapter_submit_scripts_patcher = unittest.mock.patch('arc.job.adapter.submit_scripts', mock_submit_scripts)
        cls.mock_adapter_submit_scripts = cls.adapter_submit_scripts_patcher.start()

        cls.adapter_t_max_format_patcher = unittest.mock.patch('arc.job.adapter.t_max_format', mock_t_max_format)
        cls.mock_adapter_t_max_format = cls.adapter_t_max_format_patcher.start()

        cls.adapter_output_filenames_patcher = unittest.mock.patch('arc.job.adapter.output_filenames', mock_output_filenames)
        cls.mock_adapter_output_filenames = cls.adapter_output_filenames_patcher.start()

        # Also need to mock output_filenames in orca_neb global scope if it was imported as such
        cls.orca_neb_output_filenames_patcher = unittest.mock.patch('arc.job.adapters.ts.orca_neb.output_filenames', mock_output_filenames)
        cls.mock_orca_neb_output_filenames = cls.orca_neb_output_filenames_patcher.start()

        cls.orca_neb_servers_patcher = unittest.mock.patch('arc.job.adapters.ts.orca_neb.servers', mock_servers)
        cls.mock_orca_neb_servers = cls.orca_neb_servers_patcher.start()

        cls.orca_neb_submit_filenames_patcher = unittest.mock.patch('arc.job.adapters.ts.orca_neb.submit_filenames',
                                                                    mock_submit_filenames)
        cls.mock_orca_neb_submit_filenames = cls.orca_neb_submit_filenames_patcher.start()

        # 4. Setup species and reaction
        cls.r_species = ARCSpecies(label='i-C3H7', smiles='C[CH]C')
        cls.p_species = ARCSpecies(label='n-C3H7', smiles='CC[CH2]')
        cls.reaction = ARCReaction(r_species=[cls.r_species],
                                   p_species=[cls.p_species])
        
        cls.level = Level(method='b3lyp', basis='sto-3g',
                          args={'keyword': {'scf_convergence': 'tightscf'}})
        
        # Initialize the adapter
        cls.job = OrcaNEBAdapter(project='test_orca_neb',
                                 job_type='tsg',
                                 project_directory=cls.project_directory,
                                 reactions=[cls.reaction],
                                 level=cls.level,
                                 server='local')
        # Ensure remote_path is set for tests
        cls.job.remote_path = os.path.join('/some/remote/path', cls.job.project, cls.job.job_type[0], cls.job.job_name)

    def test_task_1_preparation(self):
        """
        Task 1: Creating the input files and setting all the files.
        """
        # 1. Test set_files
        self.job.files_to_upload = list()
        self.job.files_to_download = list()
        self.job.set_files()
        
        # Check that files were added to upload/download lists
        upload_names = [f['file_name'] for f in self.job.files_to_upload]
        self.assertIn('input.in', upload_names)
        self.assertIn('reactant.xyz', upload_names)
        self.assertIn('product.xyz', upload_names)
        
        download_names = [f['file_name'] for f in self.job.files_to_download]
        self.assertIn('input.log', download_names)

        # 2. Verify files exist on disk
        self.assertTrue(os.path.exists(os.path.join(self.job.local_path, 'input.in')))
        self.assertTrue(os.path.exists(os.path.join(self.job.local_path, 'reactant.xyz')))
        self.assertTrue(os.path.exists(os.path.join(self.job.local_path, 'product.xyz')))

        # Verify input file content partially
        with open(os.path.join(self.job.local_path, 'input.in'), 'r') as f:
            content = f.read()
            self.assertIn('NEB-TS', content)
            self.assertIn('reactant.xyz', content)
            self.assertIn('product.xyz', content)

    def test_task_1b_a_remote_server_resolves_the_endpoint_files_on_the_server(self):
        """Orca reads reactant.xyz and product.xyz on the machine the job runs on."""
        job = OrcaNEBAdapter(project='test_orca_neb',
                             job_type='tsg',
                             project_directory=self.project_directory,
                             reactions=[self.reaction],
                             level=self.level,
                             server='remote_server')
        abs_path = job._get_abs_path()
        self.assertEqual(abs_path, job.remote_path)
        self.assertNotEqual(abs_path, job.local_path)
        self.assertTrue(os.path.isabs(abs_path))
        job.write_input_file()
        with open(os.path.join(job.local_path, 'input.in'), 'r') as f:
            content = f.read()
        self.assertIn(f'{job.remote_path}/reactant.xyz', content)
        self.assertIn(f'{job.remote_path}/product.xyz', content)
        self.assertNotIn(job.local_path, content)

    def test_task_1c_a_relative_remote_path_is_refused(self):
        """A server without a configured path yields a relative remote path Orca cannot follow."""
        job = OrcaNEBAdapter(project='test_orca_neb',
                             job_type='tsg',
                             project_directory=self.project_directory,
                             reactions=[self.reaction],
                             level=self.level,
                             server='remote_server')
        job.remote_path = os.path.join('runs', 'ARC_Projects', 'test_orca_neb')
        with self.assertRaises(SettingsError):
            job.write_input_file()

    def test_task_1e_a_server_without_a_path_is_refused_at_construction(self):
        """
        The backstop for a server that startup validation did not see, such as one a job was
        moved to by troubleshooting. It reports the same condition as the startup check and with
        the same error type, so the two read as one settings problem rather than two faults.
        """
        with self.assertRaises(SettingsError):
            OrcaNEBAdapter(project='test_orca_neb',
                           job_type='tsg',
                           project_directory=self.project_directory,
                           reactions=[self.reaction],
                           level=self.level,
                           server='server_without_a_path')

    def test_task_1f_the_refusal_names_the_server_and_the_setting_to_fix(self):
        """A refusal the reader cannot act on costs a support round."""
        job = OrcaNEBAdapter(project='test_orca_neb',
                             job_type='tsg',
                             project_directory=self.project_directory,
                             reactions=[self.reaction],
                             level=self.level,
                             server='remote_server')
        job.remote_path = os.path.join('runs', 'ARC_Projects', 'test_orca_neb')
        with self.assertRaises(SettingsError) as raised:
            job.write_input_file()
        self.assertIn('remote_server', str(raised.exception))
        self.assertIn('path', str(raised.exception))

    def test_task_1d_the_local_server_still_resolves_locally(self):
        """A local job reads the endpoint files from the directory ARC wrote them to."""
        self.assertTrue(os.path.isabs(self.job.remote_path))
        self.assertEqual(self.job._get_abs_path(), self.job.local_path)

    def test_task_2_post_processing(self):
        """
        Task 2: Post processing parts.
        """
        # Path to the provided log file
        log_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
                                'testing', 'neb', 'neb_res.out')
        
        # Ensure the job's output path points to where we will copy the log
        output_path = self.job.local_path_to_output_file
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        shutil.copy(log_path, output_path)
        
        self.job.reactions[0].ts_species.ts_guesses = list()
        self.job.initial_time = datetime.datetime(2026, 2, 16, 10, 0, 0)
        self.job.final_time = datetime.datetime(2026, 2, 16, 10, 15, 42)
        
        self.job.process_run()
        
        self.assertEqual(len(self.job.reactions[0].ts_species.ts_guesses), 1)
        tsg = self.job.reactions[0].ts_species.ts_guesses[0]
        self.assertTrue(tsg.success)
        self.assertEqual(tsg.method, 'orca_neb')
        self.assertIsNotNone(tsg.initial_xyz)
        self.assertEqual(len(tsg.initial_xyz['symbols']), 10)
        
        # Verify coordinates match the last one in the log
        # C -1.406738 -0.055989 0.104836
        self.assertAlmostEqual(tsg.initial_xyz['coords'][0][0], -1.406738, places=5)

    def test_task_3_ess_status_of_a_normally_terminated_neb_log(self):
        """
        Task 3: Orca NEB keeps its adapter identity while using Orca's ESS status classification,
        so that a normally terminated run is marked 'done' and its guesses may be ingested.
        """
        # This test owns its fixture: a private project directory and a private adapter instance, so it
        # neither races the shared class-level project directory under xdist nor depends on the state
        # (initial_time / final_time / job_status) that the other tests in this class mutate in place.
        project_directory = os.path.join(ARC_TESTING_PATH, 'test_OrcaNEBAdapter_ess_status')
        if os.path.exists(project_directory):
            shutil.rmtree(project_directory, ignore_errors=True)
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job = OrcaNEBAdapter(project='test_orca_neb_ess_status',
                             job_type='tsg',
                             project_directory=project_directory,
                             reactions=[ARCReaction(r_species=[ARCSpecies(label='i-C3H7', smiles='C[CH]C')],
                                                    p_species=[ARCSpecies(label='n-C3H7', smiles='CC[CH2]')])],
                             level=self.level,
                             server='local')

        log_path = os.path.join(ARC_TESTING_PATH, 'neb', 'neb_res.out')
        output_path = job.local_path_to_output_file
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        shutil.copy(log_path, output_path)

        job.initial_time = datetime.datetime(2026, 2, 16, 10, 0, 0)
        job.final_time = datetime.datetime(2026, 2, 16, 10, 15, 42)
        with unittest.mock.patch.object(OrcaNEBAdapter, '_get_additional_job_info', return_value=None):
            job._check_job_ess_status()

        self.assertEqual(job.job_adapter, 'orca_neb')
        self.assertEqual(job.ess_software, 'orca')
        self.assertEqual(job.job_status[1]['status'], 'done')
        self.assertEqual(job.job_status[1]['keywords'], list())
        self.assertEqual(job.job_status[1]['error'], '')
        self.assertEqual(job.job_status[1]['line'], '')

    def test_task_3_neb_succeeded_follows_the_convergence_line_of_the_log(self):
        """
        Task 3: A converged NEB log is exported as a successful NEB and gives the in-core guess a geometry, and the
        same log cut before the convergence banner does neither.
        """
        converged_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
                                      'testing', 'neb', 'neb_res.out')
        with open(converged_path, 'r') as f:
            lines = f.readlines()
        cut = next(i for i, line in enumerate(lines) if 'THE NEB OPTIMIZATION HAS CONVERGED' in line)
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, ignore_errors=True)
        truncated_path = os.path.join(scratch, 'truncated.out')
        with open(truncated_path, 'w') as f:
            f.writelines(lines[:cut])
        ts_species = self.job.reactions[0].ts_species
        self.job.initial_time = datetime.datetime(2026, 2, 16, 10, 0, 0)
        self.job.final_time = datetime.datetime(2026, 2, 16, 10, 15, 42)
        for path, expected in ((converged_path, True), (truncated_path, False)):
            ts_species.ts_guesses = list()
            with unittest.mock.patch.object(self.job, 'local_path_to_output_file', path):
                self.job.process_run()
            self.assertEqual(len(ts_species.ts_guesses), 1)
            self.assertIs(ts_species.ts_guesses[0].success, expected)
            self.assertIs(ts_species.ts_guesses[0].initial_xyz is not None, expected)
            self.assertEqual(ts_species.ts_guesses[0].log_path, path)
            self.assertIs(_get_neb_succeeded(ts_species), expected)

    def test_neb_incore_interruption_before_first_ts_cycle(self):
        """Incore processing retains the climbing image rather than the product minimum."""
        path = os.path.join(ARC_TESTING_PATH, 'neb', 'killed', 'neb_killed_before_ts_cycle.log')
        shutil.copy(path, self.job.local_path_to_output_file)
        self.job.reactions[0].ts_species.ts_guesses = []
        self.job.initial_time = datetime.datetime(2026, 2, 16, 10)
        self.job.final_time = datetime.datetime(2026, 2, 16, 11)
        self.job.process_run()
        tsg, = self.job.reactions[0].ts_species.ts_guesses
        expected = str_to_xyz("""C -1.418476 -0.060465 0.002272
                                 C -0.021913 0.550356 -0.045914
                                 C 1.243473 -0.318881 -0.019816
                                 H -0.842487 0.646685 0.981788
                                 H -1.502985 -1.119285 0.256347
                                 H -2.222036 0.406717 -0.573499
                                 H 0.041176 1.524310 -0.543710
                                 H 1.439351 -0.747827 0.977821
                                 H 2.122621 0.278796 -0.304938
                                 H 1.161276 -1.160406 -0.730350""")
        self.assertTrue(tsg.success)
        self.assertTrue(almost_equal_coords(tsg.initial_xyz, expected))
        coords = tsg.initial_xyz['coords']
        self.assertAlmostEqual(math.dist(coords[0], coords[3]), 1.338, places=2)
        self.assertAlmostEqual(math.dist(coords[1], coords[3]), 1.319, places=2)
        self.assertGreater(abs(math.dist(coords[0], coords[3]) - 2.16), 0.5)
        self.assertIn('during the TS optimization', tsg.errors)
        self.assertEqual(tsg.execution_time, datetime.timedelta(hours=1))

    def test_neb_incore_without_post_convergence_geometry(self):
        """Incore processing records a failure when only endpoint or stale geometry exists."""
        path = os.path.join(ARC_TESTING_PATH, 'neb', 'killed', 'neb_killed_before_ts_cycle.log')
        with open(path) as f:
            log = f.read()
        before_saddle = log.split('  SADDLE POINT (ANGSTROEM)')[0]
        partial_saddle = before_saddle + '  SADDLE POINT (ANGSTROEM)\n-----\nC -1.418476 -0.060465 0.002272\n'
        no_coordinates = '* O   R   C   A *\nTHE NEB OPTIMIZATION HAS CONVERGED\n'
        for content in (before_saddle, partial_saddle, partial_saddle + '\n', log + before_saddle, no_coordinates):
            with self.subTest(tail=content[-80:]):
                with open(self.job.local_path_to_output_file, 'w') as f:
                    f.write(content)
                self.job.reactions[0].ts_species.ts_guesses = []
                self.job.initial_time = datetime.datetime(2026, 2, 16, 10)
                self.job.final_time = datetime.datetime(2026, 2, 16, 11)
                self.job.process_run()
                tsg, = self.job.reactions[0].ts_species.ts_guesses
                self.assertFalse(tsg.success)
                self.assertIsNone(tsg.initial_xyz)
                self.assertIn('geometry', tsg.errors)
                self.assertIn('during the TS optimization', tsg.errors)

    def test_process_killed_neb_runs(self):
        """Incore processing rejects endpoint minima and retains post-NEB TS guesses."""
        for name, usable in [('neb_killed_preopt_reactant.log', False),
                             ('neb_killed_preopt_product.log', False),
                             ('neb_killed_neb_iterations.log', False),
                             ('neb_killed_ts_opt.log', True),
                             ('neb_killed_after_ts_opt.log', True)]:
            with self.subTest(name=name):
                shutil.copy(os.path.join(ARC_TESTING_PATH, 'neb', 'killed', name),
                            self.job.local_path_to_output_file)
                self.job.reactions[0].ts_species.ts_guesses = []
                self.job.initial_time = datetime.datetime(2026, 2, 16, 10)
                self.job.final_time = datetime.datetime(2026, 2, 16, 11)
                self.job.process_run()
                tsg, = self.job.reactions[0].ts_species.ts_guesses
                self.assertIs(tsg.success, usable)
                self.assertEqual(tsg.initial_xyz is not None, usable)
                self.assertIn('orca_neb did not finish:', tsg.errors)
                self.assertEqual(tsg.execution_time, datetime.timedelta(hours=1))

    @classmethod
    def tearDownClass(cls):
        """
        A method that is run ONCE after all unit tests in this class.
        """
        cls.settings_patcher.stop()
        cls.orca_settings_patcher.stop()
        cls.adapter_servers_patcher.stop()
        cls.adapter_submit_filenames_patcher.stop()
        cls.adapter_submit_scripts_patcher.stop()
        cls.adapter_t_max_format_patcher.stop()
        cls.adapter_output_filenames_patcher.stop()
        cls.orca_neb_output_filenames_patcher.stop()
        cls.orca_neb_servers_patcher.stop()
        cls.orca_neb_submit_filenames_patcher.stop()


if __name__ == '__main__':
    pytest.main([__file__])
