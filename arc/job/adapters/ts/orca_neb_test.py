#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.job.adapters.ts.orca_neb module.
"""

import os
import shutil
import tempfile
import datetime
import json
import unittest
import unittest.mock
import pytest

from arc.exceptions import SettingsError
from arc.job.adapters.ts.orca_neb import OrcaNEBAdapter
from arc.level import Level
from arc.mapping.channel_geometry_test import MAP_H12, P_XYZ, R_XYZ, channel_records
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

    def neb_job(self, rxn: ARCReaction, settings: dict, project: str) -> OrcaNEBAdapter:
        """An NEB job for a reaction, with its input file written under the given NEB settings."""
        with unittest.mock.patch('arc.job.adapters.ts.orca_neb.orca_neb_settings', settings):
            job = OrcaNEBAdapter(project=project,
                                 job_type='tsg',
                                 project_directory=self.project_directory,
                                 reactions=[rxn],
                                 level=self.level,
                                 server='local')
            job.write_input_file()
        return job

    def test_task_1aa_a_channel_reaction_uses_reactive_endpoints(self):
        """A reaction searched per channel gets reactive endpoints; the NEB options come from the settings."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]C(C)CC', xyz=str_to_xyz(R_XYZ))],
                          p_species=[ARCSpecies(label='P', smiles='CC(C)[CH]C', xyz=str_to_xyz(P_XYZ))])
        rxn.channel = channel_records(rxn)[12]
        rxn.atom_map = list(rxn.channel['atom_map'])
        job = self.neb_job(rxn, {'keyword': {'neb_type': 'FAST-NEB-TS', 'maxiter': 60}}, 'test_orca_neb_channel')
        with open(os.path.join(job.local_path, 'input.in'), 'r') as f:
            content = f.read()
        self.assertIn('FAST-NEB-TS', content)
        self.assertIn('MaxIter          60', content)
        with open(os.path.join(job.local_path, 'endpoints.json'), 'r') as f:
            report = json.load(f)
        self.assertTrue(report['applied'])
        self.assertEqual((report['hydrogen'], report['donor'], report['acceptor']), (12, 3, 0))

    def test_task_1aaa_the_setting_asks_for_reactive_endpoints_without_a_channel(self):
        """The reactive_endpoints setting gives a reaction that is not searched per channel reactive endpoints."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]C(C)CC', xyz=str_to_xyz(R_XYZ))],
                          p_species=[ARCSpecies(label='P', smiles='CC(C)[CH]C', xyz=str_to_xyz(P_XYZ))])
        rxn.atom_map = list(MAP_H12)
        job = self.neb_job(rxn, {'keyword': {'reactive_endpoints': True}}, 'test_orca_neb_setting')
        with open(os.path.join(job.local_path, 'endpoints.json'), 'r') as f:
            self.assertTrue(json.load(f)['applied'])

    def test_task_1ab_a_reaction_without_a_channel_keeps_the_default_input(self):
        """Without a channel or a setting asking for them, the endpoints and the NEB keywords are unchanged."""
        self.job.write_input_file()
        with open(os.path.join(self.job.local_path, 'input.in'), 'r') as f:
            content = f.read()
        self.assertIn(' NEB-TS', content)
        self.assertNotIn('FAST-NEB-TS', content)
        self.assertNotIn('MaxIter', content)
        self.assertFalse(os.path.exists(os.path.join(self.job.local_path, 'endpoints.json')))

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
