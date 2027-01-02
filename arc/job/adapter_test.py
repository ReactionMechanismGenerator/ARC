#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapter module
"""

import datetime
import glob
import math
import os
import tempfile
import time
import shutil
import unittest
from unittest.mock import patch

import paramiko

from arc.common import ARC_TESTING_PATH
from arc.exceptions import InputError, QueueQueryError, ServerError
from arc.imports import settings
from arc.job.adapter import JobAdapter, JobEnum, JobTypeEnum, JobExecutionTypeEnum
from arc.job.adapters.cfour import CFourAdapter
from arc.job.adapters.gaussian import GaussianAdapter
from arc.job.adapters.molpro import MolproAdapter
from arc.job.adapters.orca import OrcaAdapter
from arc.job.adapters.psi_4 import Psi4Adapter
from arc.job.adapters.pyscf_adapter import PySCFAdapter
from arc.job.adapters.qchem import QChemAdapter
from arc.job.adapters.terachem import TeraChemAdapter
from arc.job.adapters.xtb_adapter import xTBAdapter
from arc.job.factory import get_registered_job_adapters
from arc.job.ssh_pool import (
    SSHConnectionPool,
    get_default_pool,
    reset_default_pool,
    set_default_pool,
)
from arc.level import Level
from arc.species import ARCSpecies

default_job_settings, servers, submit_filenames = \
    settings['default_job_settings'], settings['servers'], settings['submit_filenames']


class TestEnumerationClasses(unittest.TestCase):
    """
    Contains unit tests for various enumeration classes.
    """

    def test_job_enum(self):
        """Test the JobEnum class"""
        self.assertEqual(JobEnum('gaussian').value, 'gaussian')
        self.assertEqual(JobEnum('molpro').value, 'molpro')
        self.assertEqual(JobEnum('orca').value, 'orca')
        self.assertEqual(JobEnum('psi4').value, 'psi4')
        self.assertEqual(JobEnum('qchem').value, 'qchem')
        self.assertEqual(JobEnum('terachem').value, 'terachem')
        self.assertEqual(JobEnum('torchani').value, 'torchani')
        self.assertEqual(JobEnum('xtb').value, 'xtb')
        self.assertEqual(JobEnum('autotst').value, 'autotst')
        self.assertEqual(JobEnum('heuristics').value, 'heuristics')
        self.assertEqual(JobEnum('kinbot').value, 'kinbot')
        self.assertEqual(JobEnum('gcn').value, 'gcn')
        self.assertEqual(JobEnum('user').value, 'user')
        self.assertEqual(JobEnum('xtb_gsm').value, 'xtb_gsm')
        with self.assertRaises(ValueError):
            JobEnum('wrong')

    def test_job_type_enum(self):
        """Test the JobTypeEnum class"""
        self.assertEqual(JobTypeEnum('composite').value, 'composite')
        self.assertEqual(JobTypeEnum('conf_opt').value, 'conf_opt')
        self.assertEqual(JobTypeEnum('conf_sp').value, 'conf_sp')
        self.assertEqual(JobTypeEnum('freq').value, 'freq')
        self.assertEqual(JobTypeEnum('gen_confs').value, 'gen_confs')
        self.assertEqual(JobTypeEnum('irc').value, 'irc')
        self.assertEqual(JobTypeEnum('onedmin').value, 'onedmin')
        self.assertEqual(JobTypeEnum('opt').value, 'opt')
        self.assertEqual(JobTypeEnum('optfreq').value, 'optfreq')
        self.assertEqual(JobTypeEnum('orbitals').value, 'orbitals')
        self.assertEqual(JobTypeEnum('scan').value, 'scan')
        self.assertEqual(JobTypeEnum('directed_scan').value, 'directed_scan')
        self.assertEqual(JobTypeEnum('sp').value, 'sp')
        self.assertEqual(JobTypeEnum('tsg').value, 'tsg')
        with self.assertRaises(ValueError):
            JobTypeEnum('wrong')

    def test_job_execution_type_enum(self):
        """Test the JobExecutionTypeEnum class"""
        self.assertEqual(JobExecutionTypeEnum('incore').value, 'incore')
        self.assertEqual(JobExecutionTypeEnum('queue').value, 'queue')
        self.assertEqual(JobExecutionTypeEnum('pipe').value, 'pipe')
        with self.assertRaises(ValueError):
            JobExecutionTypeEnum('wrong')


class TestJobAdapter(unittest.TestCase):
    """
    Contains unit tests for the JobAdapter class.

    Here we use the GaussianAdapter class, but only test methods defined under the parent JobAdapter abstract class.
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.scratch_dir = tempfile.mkdtemp(prefix='arc_test_job_adapter_')
        cls.addClassCleanup(shutil.rmtree, cls.scratch_dir, ignore_errors=True)
        cls.job_1 = GaussianAdapter(execution_type='queue',
                                    job_type='conf_opt',
                                    level=Level(method='cbs-qb3'),
                                    project='test',
                                    project_directory=os.path.join(cls.scratch_dir, 'test_JobAdapter'),
                                    species=[ARCSpecies(label='spc1',
                                                        xyz=['O 0 0 1',
                                                             'O 0 0 2',
                                                             'O 0 0 3',
                                                             'O 0 0 4',
                                                             'O 0 0 5',
                                                             'O 0 0 6']),
                                             ARCSpecies(label='spc2',
                                                        xyz=['N 0 0 1',
                                                             'N 0 0 2',
                                                             'N 0 0 3',
                                                             'N 0 0 4',
                                                             'N 0 0 5',
                                                             'N 0 0 6']),
                                             ARCSpecies(label='spc3',
                                                        xyz=['S 0 0 1',
                                                             'S 0 0 2',
                                                             'S 0 0 3',
                                                             'S 0 0 4',
                                                             'S 0 0 5',
                                                             'S 0 0 6']),
                                             ],
                                    testing=True,
                                    )
        cls.job_2 = GaussianAdapter(execution_type='incore',
                                    job_type='opt',
                                    level=Level(method='cbs-qb3'),
                                    project='test',
                                    project_directory=os.path.join(cls.scratch_dir, 'test_JobAdapter'),
                                    species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'])],
                                    testing=True,
                                    )
        cls.spc_3a = ARCSpecies(label='methanol',
                                smiles='CO',
                                directed_rotors={'brute_force_sp': ['all']})
        cls.spc_3b = ARCSpecies(label='methanol',
                                smiles='CO',
                                directed_rotors={'brute_force_opt': ['all']})
        cls.spc_3c = ARCSpecies(label='methanol',
                                smiles='CO',
                                directed_rotors={'cont_opt': ['all']})
        cls.spc_3d = ARCSpecies(label='methanol',
                                smiles='CO',
                                directed_rotors={'brute_force_sp_diagonal': ['all']})
        cls.spc_3e = ARCSpecies(label='methanol',
                                smiles='CO',
                                directed_rotors={'brute_force_opt_diagonal': ['all']})
        cls.spc_3f = ARCSpecies(label='methanol',
                                smiles='CO',
                                directed_rotors={'cont_opt_diagonal': ['all']})
        cls.job_3 = GaussianAdapter(execution_type='incore',
                                    job_type='scan',
                                    torsions=[[1, 2, 3, 4]],
                                    level=Level(method='wb97xd', basis='def2-tzvp'),
                                    project='test_scans',
                                    project_directory=os.path.join(cls.scratch_dir, 'test_JobAdapter_scan'),
                                    species=[cls.spc_3a, cls.spc_3b, cls.spc_3c, cls.spc_3d, cls.spc_3e, cls.spc_3f],
                                    testing=True,
                                    )
        cls.job_4 = GaussianAdapter(execution_type='queue',
                                    job_type='opt',
                                    level=Level(method='cbs-qb3'),
                                    project='test',
                                    project_directory=os.path.join(cls.scratch_dir, 'test_JobAdapter'),
                                    species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'])],
                                    testing=True,
                                    )
        # Copy the PBS time limit fixture into the directory structure the adapter expects.
        stl_dir = os.path.join(cls.scratch_dir, 'test_JobAdapter_ServerTimeLimit')
        err_dest = os.path.join(stl_dir, 'calcs', 'Species', 'spc1', 'opt_101')
        os.makedirs(err_dest, exist_ok=True)
        shutil.copy(os.path.join(ARC_TESTING_PATH, 'server', 'pbs', 'timelimit', 'err.txt'),
                    os.path.join(err_dest, 'err.txt'))
        cls.job_5 = GaussianAdapter(execution_type='queue',
                                    job_name='opt_101',
                                    job_type='opt',
                                    job_id='123456',
                                    job_num=101,
                                    job_server_name='server3',
                                    level=Level(method='cbs-qb3'),
                                    project='test',
                                    project_directory=stl_dir,
                                    species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'])],
                                    server='server3',
                                    testing=True,
                                    )
        cls.job_6 = GaussianAdapter(execution_type='queue',
                                    job_name='opt_101',
                                    job_type='opt',
                                    job_id='123456',
                                    job_num=101,
                                    job_server_name='server1',
                                    level=Level(method='cbs-qb3'),
                                    project='test',
                                    project_directory=stl_dir,
                                    species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'])],
                                    testing=True,
                                    queue='short_queue',
                                    attempted_queues=['short_queue']
                                    )

    def test_write_queue_submit_script(self):
        """Test writing a queue submit script"""
        self.job_4.number_of_processes, self.job_4.workers = 1, None
        self.job_4.write_submit_script()
        with open(os.path.join(self.job_4.local_path, submit_filenames[servers[self.job_4.server]['cluster_soft']]),
                  'r') as f:
            lines = f.readlines()
        array, hdf5, g16 = False, False, False
        for line in lines:
            if '#SBATCH --array=1-5' in line:
                array = True
            if 'job/scripts/pipe.py' in line and 'data.hdf5' in line:
                hdf5 = True
            if 'g16 < input.gjf > input.log' in line:
                g16 = True
        self.assertFalse(array)
        self.assertFalse(hdf5)
        self.assertTrue(g16)

    def test_determine_run_time(self):
        """Test determining the job run time"""
        self.job_2.initial_time = datetime.datetime.now()
        time.sleep(1)
        self.job_2.final_time = datetime.datetime.now()
        self.job_2.determine_run_time()
        self.assertEqual(self.job_2.run_time, datetime.timedelta(seconds=1))

    def test_set_cpu_and_mem(self):
        """Test assigning number of cpu's and memory"""
        # HTCondor
        self.job_4.cpu_cores = None
        self.job_4.set_cpu_and_mem()
        self.assertEqual(self.job_4.cpu_cores, 8)
        expected_memory = math.ceil((14 * 1024 * 1.1))
        self.assertEqual(self.job_4.submit_script_memory, expected_memory)

        # Slurm
        self.job_4.server = 'server2'
        self.job_4.cpu_cores = None
        self.job_4.set_cpu_and_mem()
        self.assertEqual(self.job_4.cpu_cores, 8)
        expected_memory = math.ceil((14 * 1024 * 1.1) / self.job_4.cpu_cores)
        self.assertEqual(self.job_4.submit_script_memory, expected_memory)
        self.job_4.server = 'local'

        # PBS
        self.job_4.server = 'server3'
        self.job_4.cpu_cores = None
        self.job_4.set_cpu_and_mem()
        expected_memory = math.ceil(14 * 1024 * 1.1)
        self.assertEqual(self.job_4.submit_script_memory, expected_memory)
        self.job_4.server = 'local'

        capped_memory_gb = servers['server2']['memory'] \
            * default_job_settings['job_max_server_node_memory_allocation']
        original_job_memory_gb = self.job_4.job_memory_gb
        self.addCleanup(setattr, self.job_4, 'job_memory_gb', original_job_memory_gb)
        self.addCleanup(setattr, self.job_4, 'server', 'local')
        self.job_4.server = 'server2'
        self.job_4.cpu_cores = None
        self.job_4.job_memory_gb = capped_memory_gb
        self.job_4.set_cpu_and_mem()
        self.assertEqual(self.job_4.job_memory_gb, capped_memory_gb)
        self.assertEqual(self.job_4.submit_script_memory_mib, math.ceil(capped_memory_gb * 1024 * 1.05))
        self.assertLess(self.job_4.submit_script_memory_mib, servers['server2']['memory'] * 1024)
        self.assertIn('max_total_job_memory', self.job_4.job_status[1]['keywords'])
        self.job_4.job_status[1]['keywords'].remove('max_total_job_memory')
        self.job_4.job_memory_gb = original_job_memory_gb
        self.job_4.server = 'local'

    def test_set_file_paths(self):
        """Test setting up the job's paths"""
        self.assertEqual(self.job_1.local_path, os.path.join(self.job_1.project_directory, 'calcs', 'Species',
                                                             self.job_1.species_label, self.job_1.job_name))
        self.assertEqual(self.job_1.remote_path, os.path.join('runs', 'ARC_Projects', self.job_1.project,
                                                              self.job_1.species_label, self.job_1.job_name))
        # The project's remote path is the one the check file cleanup is scoped to, it must contain the job:
        self.assertEqual(self.job_1.remote_project_path, os.path.join('runs', 'ARC_Projects', self.job_1.project))
        self.assertTrue(self.job_1.remote_path.startswith(self.job_1.remote_project_path))

    def test_format_max_job_time(self):
        """Test that the maximum job time can be formatted properly, including days, minutes, and seconds"""
        test_job = GaussianAdapter.__new__(GaussianAdapter)
        test_job.max_job_time = 59.888
        self.assertEqual(test_job.format_max_job_time('days'), '2-11:53:16')
        self.assertEqual(test_job.format_max_job_time('hours'), '59:53:16')

    def test_add_to_args(self):
        """Test adding parameters to self.args"""
        self.assertEqual(self.job_1.args, {'block': {}, 'keyword': {}, 'trsh': {}})
        self.job_1.add_to_args(val='val_tst_1')
        self.job_1.add_to_args(val='val_tst_2')
        self.job_1.add_to_args(val='val_tst_3', separator='     ')
        self.job_1.add_to_args(val="""val_tst_4\nval_tst_5""", key1='block', key2='specific_key_2')
        expected_args = {'keyword': {'general': 'val_tst_1 val_tst_2     val_tst_3'},
                         'block': {'specific_key_2': 'val_tst_4\nval_tst_5'},
                         'trsh': {}}
        self.assertEqual(self.job_1.args, expected_args)
        self.job_1.write_input_file()
        new_expected_args = {'keyword': {'general': 'val_tst_1 val_tst_2     val_tst_3'}, 
                             'block': {'specific_key_2': 'val_tst_4\nval_tst_5'},
                             'trsh': {}}
        self.assertEqual(self.job_1.args, new_expected_args)

        job_with_args = GaussianAdapter(execution_type='queue',
                                        job_type='opt',
                                        level=Level(method='cbs-qb3'),
                                        project='test',
                                        project_directory=os.path.join(self.scratch_dir, 'test_JobAdapter'),
                                        species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'])],
                                        testing=True,
                                        args={'keyword': {'general': 'val_tst_1 val_tst_2     val_tst_3'},
                                              'block': {'specific_key_2': 'val_tst_4\nval_tst_5'},
                                              'trsh': {'no_xqc': 'no_xqc'},
                                              },
                                        )
        expected_args = {'keyword': {'general': 'val_tst_1 val_tst_2     val_tst_3'},
                         'block': {'specific_key_2': 'val_tst_4\nval_tst_5'},
                         'trsh': {'no_xqc': 'no_xqc'}}
        self.assertEqual(job_with_args.args, expected_args)

    def test_get_file_property_dictionary(self):
        """Test getting the file property dictionary"""
        file_dict_1 = self.job_1.get_file_property_dictionary(file_name='file.name')
        self.assertEqual(file_dict_1, {'file_name': 'file.name',
                                       'local': os.path.join(self.job_1.local_path, 'file.name'),
                                       'remote': os.path.join(self.job_1.remote_path, 'file.name'),
                                       'source': 'path',
                                       'make_x': False})
        file_dict_2 = self.job_1.get_file_property_dictionary(file_name='m.x',
                                                              local='onedmin.molpro.x',
                                                              source='input_files',
                                                              make_x=True)
        self.assertEqual(file_dict_2, {'file_name': 'm.x',
                                       'local': 'onedmin.molpro.x',
                                       'remote': os.path.join(self.job_1.remote_path, 'm.x'),
                                       'source': 'input_files',
                                       'make_x': True})

    def test_determine_job_status(self):
        """A job missing from an empty queue is read as ended, and its output gives the error keywords."""
        with patch('arc.job.local.execute_command', return_value=([], [], 0)):
            self.job_5.determine_job_status()
        self.assertEqual(self.job_5.job_status[0], 'done')
        self.assertEqual(self.job_5.job_status[1]['status'], 'errored')
        self.assertEqual(self.job_5.job_status[1]['keywords'], ['ServerTimeLimit'])

    @patch(
        "arc.job.trsh.servers",
        {
            "local": {
                "cluster_soft": "PBS",
                "un": "test_user",
                "queues": {"short_queue": "24:00:0","middle_queue": "48:00:00", "long_queue": "3600:00:00"},
            }
        },
    ) 
    def test_troubleshoot_queue(self):
        """Test troubleshooting a queue job"""
        self.job_6.troubleshoot_queue()
        self.assertEqual(self.job_6.queue, 'middle_queue')
        # Assert that 'middle_queue' and 'short_queue' were attempted
        # We do not do assert equal because a user may have different queues from the settings.py originally during cls
        self.assertIn('short_queue', self.job_6.attempted_queues)
        self.assertIn('middle_queue', self.job_6.attempted_queues)


class TestDirectedScanSurvivesTheRestartFile(unittest.TestCase):
    """A job rebuilt from restart.yml keeps what its resubmission or its end reads: scan type and queue."""

    def test_as_dict_round_trips_the_directed_scan_type(self):
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job = GaussianAdapter(execution_type='queue', job_type='directed_scan', directed_scan_type='brute_force_opt',
                              dihedrals=[[1, 2, 3, 4]], level=Level(method='b3lyp', basis='6-31g'),
                              project='test', project_directory=project_directory,
                              species=[ARCSpecies(label='spc1', smiles='CCO')], testing=True)
        job_dict = job.as_dict()
        self.assertEqual(job_dict['directed_scan_type'], 'brute_force_opt')
        job_dict.pop('species_labels', None)
        rebuilt = GaussianAdapter(species=[ARCSpecies(label='spc1', smiles='CCO')], testing=True,
                                  **{key: value for key, value in job_dict.items()
                                     if key in ('execution_type', 'job_type', 'directed_scan_type', 'dihedrals',
                                                'project', 'project_directory')},
                                  level=Level(method='b3lyp', basis='6-31g'))
        self.assertEqual(rebuilt.directed_scan_type, 'brute_force_opt')


    def test_as_dict_round_trips_the_queue_and_the_attempted_queues(self):
        """A held-back retry on a longer queue resumes on that queue after a restart, with its queue history"""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job = GaussianAdapter(execution_type='queue', job_type='opt', level=Level(method='b3lyp', basis='6-31g'),
                              project='test', project_directory=project_directory, queue='long_queue',
                              attempted_queues=['short_queue', 'long_queue'],
                              species=[ARCSpecies(label='spc1', smiles='CCO')], testing=True)
        job_dict = job.as_dict()
        rebuilt = GaussianAdapter(species=[ARCSpecies(label='spc1', smiles='CCO')], testing=True,
                                  **{key: value for key, value in job_dict.items()
                                     if key in ('execution_type', 'job_type', 'project', 'project_directory',
                                                'queue', 'attempted_queues')},
                                  level=Level(method='b3lyp', basis='6-31g'))
        self.assertEqual(rebuilt.queue, 'long_queue')
        self.assertEqual(rebuilt.attempted_queues, ['short_queue', 'long_queue'])

    def test_as_dict_omits_an_unset_queue(self):
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job = GaussianAdapter(execution_type='queue', job_type='opt', level=Level(method='b3lyp', basis='6-31g'),
                              project='test', project_directory=project_directory,
                              species=[ARCSpecies(label='spc1', smiles='CCO')], testing=True)
        self.assertNotIn('queue', job.as_dict())
        self.assertNotIn('attempted_queues', job.as_dict())


EXPECTED_SOLVATION_SUPPORT = {
    'orca': ('models', ('smd', 'cpcm')),
    'xtb': ('models', ('alpb', 'gbsa')),
    'cfour': ('models', ()),
    'molpro': ('models', ()),
    'psi4': ('models', ()),
    'pyscf': ('models', ()),
    'qchem': ('models', ()),
    'terachem': ('models', ()),
    'gaussian': ('pass_through', ()),
    'orca_neb': ('warn', ()),
    'xtb_gsm': ('warn', ()),
    'crest': ('warn', ()),
    'ase': ('models', ()),
    'autotst': ('exempt', ()),
    'gcn': ('exempt', ()),
    'goflow': ('exempt', ()),
    'heuristics': ('exempt', ()),
    'kinbot': ('exempt', ()),
    'linear': ('exempt', ()),
    'mockter': ('exempt', ()),
    'openbabel': ('models', ()),
    'rits': ('exempt', ()),
    'torchani': ('models', ()),
}


class TestSolvationSupport(unittest.TestCase):
    """
    Every job adapter declares which solvation models it applies, and refuses a solvated level it cannot apply.
    """

    @classmethod
    def setUpClass(cls):
        """Make a scratch project directory."""
        cls.scratch_dir = tempfile.mkdtemp(prefix='arc_test_solvation_support_')
        cls.addClassCleanup(shutil.rmtree, cls.scratch_dir, ignore_errors=True)

    def test_every_registered_adapter_declares_its_solvation_support(self):
        """An adapter added without a declaration fails here rather than dropping solvation at run time."""
        for label, adapter_class in get_registered_job_adapters().items():
            with self.subTest(adapter=label.value):
                self.assertIsNotNone(getattr(adapter_class, 'solvation_support', None))

    def test_the_declared_solvation_support_of_each_adapter(self):
        """Pin each adapter's declaration, so a change to one is a deliberate edit of this table."""
        registered = {label.value: adapter_class for label, adapter_class in get_registered_job_adapters().items()}
        self.assertEqual(set(registered), set(EXPECTED_SOLVATION_SUPPORT))
        for label, (support, models) in EXPECTED_SOLVATION_SUPPORT.items():
            with self.subTest(adapter=label):
                self.assertEqual(getattr(registered[label], 'solvation_support', None), support)
                self.assertEqual(tuple(getattr(registered[label], 'solvation_models', ())), models)

    def test_a_qm_adapter_without_solvation_refuses_a_solvated_level(self):
        """Q-Chem, Molpro, Psi4, PySCF, TeraChem and CFOUR raise instead of writing a gas-phase input."""
        for adapter_class in [CFourAdapter, MolproAdapter, Psi4Adapter, PySCFAdapter, QChemAdapter,
                              TeraChemAdapter]:
            with self.subTest(adapter=adapter_class.__name__):
                with self.assertRaises(InputError) as raised:
                    adapter_class(execution_type='queue',
                                  job_type='sp',
                                  level=Level(method='hf', basis='sto-3g', solvation_method='smd', solvent='water'),
                                  project='test_solv',
                                  project_directory=os.path.join(self.scratch_dir, adapter_class.__name__),
                                  species=[ARCSpecies(label='OH', smiles='[OH]')],
                                  ess_settings={'psi4': ['local']} if adapter_class is Psi4Adapter else None,
                                  testing=True,
                                  )
                self.assertIn('smd', str(raised.exception))
                self.assertIn(adapter_class.__name__, str(raised.exception))

    def test_an_adapter_with_no_declaration_refuses_a_solvated_level(self):
        """The base class default is undeclared, and undeclared refuses."""
        adapter = _MinimalAdapter(server='local')
        adapter.level = Level(method='hf', basis='sto-3g', solvation_method='smd', solvent='water')
        with self.assertRaises(InputError) as raised:
            adapter.check_solvation_support()
        self.assertIn('smd', str(raised.exception))
        self.assertIn('_MinimalAdapter', str(raised.exception))

    def test_a_gas_phase_level_passes_every_declaration(self):
        """A level with no solvation model is never checked, whatever the adapter declares."""
        adapter = _MinimalAdapter(server='local')
        adapter.level = Level(method='hf', basis='sto-3g')
        adapter.check_solvation_support()
        adapter.level = None
        adapter.check_solvation_support()

    def _scheme_sp_input(self, adapter_class: type, name: str, level: Level) -> str:
        """
        Write an sp input at a level and return its text.

        Args:
            adapter_class (type): The job adapter class.
            name (str): A unique name for the job's project directory.
            level (Level): The level of theory.

        Returns:
            str: The rendered input file.
        """
        job = adapter_class(execution_type='queue',
                            job_type='sp',
                            level=level,
                            project='test_scheme',
                            project_directory=os.path.join(self.scratch_dir, f'scheme_{name}'),
                            species=[ARCSpecies(label='OH', smiles='[OH]')],
                            testing=True,
                            )
        job.write_input_file()
        with open(os.path.join(job.local_path, settings['input_filenames'][job.job_adapter]), 'r') as f:
            return f.read()

    def _molpro_sp_input(self, name: str, level: Level) -> str:
        """
        Write a Molpro sp input at a level and return its text.

        Args:
            name (str): A unique name for the job's project directory.
            level (Level): The level of theory.

        Returns:
            str: The rendered input file.
        """
        return self._scheme_sp_input(adapter_class=MolproAdapter, name=name, level=level)

    def test_the_first_sp_of_a_solvation_scheme_is_refused_without_smd(self):
        """ARC reads the scheme's first sp as the species' energy, so an adapter without SMD refuses it."""
        scheme_level = Level(method='wb97xd', basis='def2-tzvp', software='gaussian')
        levels = {MolproAdapter: Level(method='ccsd(t)-f12', basis='cc-pvtz-f12', solvation_method='smd',
                                       solvent='water', solvation_scheme_level=scheme_level),
                  xTBAdapter: Level(method='gfn2', software='xtb', solvation_method='smd', solvent='water',
                                    solvation_scheme_level=scheme_level)}
        for adapter_class, level in levels.items():
            with self.subTest(adapter=adapter_class.__name__):
                with self.assertRaises(InputError) as raised:
                    self._scheme_sp_input(adapter_class=adapter_class, name=f'first_{adapter_class.__name__}',
                                          level=level)
                self.assertIn('smd', str(raised.exception))
                self.assertIn(adapter_class.__name__, str(raised.exception))

    def test_the_first_sp_of_a_solvation_scheme_is_written_solvated_with_smd(self):
        """ORCA applies SMD, so it accepts the scheme's first sp and writes the model into the input."""
        level = Level(method='wb97x-d3', basis='def2-tzvp', software='orca', solvation_method='smd',
                      solvent='water', solvation_scheme_level=Level(method='wb97xd', basis='def2-tzvp',
                                                                    software='gaussian'))
        input_text = self._scheme_sp_input(adapter_class=OrcaAdapter, name='first_orca', level=level)
        self.assertIn('SMD true', input_text)
        self.assertIn('water', input_text)

    def test_the_solvated_correction_sp_of_a_scheme_is_still_checked(self):
        """The solvated correction level, built as Scheduler.post_sp_actions() builds it, is refused by Molpro."""
        sp_level = Level(method='ccsd(t)-f12', basis='cc-pvtz-f12', solvation_method='smd', solvent='water',
                         solvation_scheme_level=Level(method='wb97xd', basis='def2-tzvp'))
        correction_level = sp_level.solvation_scheme_level.copy()
        correction_level.solvation_method = sp_level.solvation_method
        correction_level.solvent = sp_level.solvent
        with self.assertRaises(InputError) as raised:
            self._molpro_sp_input(name='correction', level=correction_level)
        self.assertIn('smd', str(raised.exception))
        self.assertIn('MolproAdapter', str(raised.exception))


class TestRotateCSV(unittest.TestCase):
    """
    Contains unit tests for the CSV rotation logic.
    """

    def _make_csv(self, path, num_lines):
        """Helper to create a CSV file with a header and ``num_lines - 1`` data rows."""
        with open(path, 'w') as f:
            f.write('col1,col2\n')
            for i in range(num_lines - 1):
                f.write(f'{i},data\n')

    def test_no_rotation_below_threshold(self):
        """Test that no rotation occurs when the file is below the threshold."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'jobs.csv')
            self._make_csv(csv_path, 10)
            JobAdapter._rotate_csv_if_needed(csv_path, max_lines=50)
            self.assertTrue(os.path.isfile(csv_path))
            self.assertEqual(glob.glob(os.path.join(tmp, 'jobs.old.*.csv')), [])

    def test_rotation_at_threshold(self):
        """Test that the file is rotated when it reaches the threshold."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'jobs.csv')
            self._make_csv(csv_path, 50)
            JobAdapter._rotate_csv_if_needed(csv_path, max_lines=50)
            self.assertFalse(os.path.isfile(csv_path))
            archives = glob.glob(os.path.join(tmp, 'jobs.old.*.csv'))
            self.assertEqual(len(archives), 1)

    def test_no_error_for_missing_file(self):
        """Test that rotation is a no-op when the file does not exist."""
        JobAdapter._rotate_csv_if_needed('/tmp/nonexistent_arc_test.csv')

    def test_multiple_rotations(self):
        """Test that multiple rotations produce distinct archive files."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'jobs.csv')
            # First rotation on "day 1"
            self._make_csv(csv_path, 50)
            with patch('arc.job.adapter.datetime') as mock_dt:
                mock_dt.datetime.now.return_value = datetime.datetime(2026, 1, 15)
                mock_dt.timedelta = datetime.timedelta
                JobAdapter._rotate_csv_if_needed(csv_path, max_lines=50)
            self.assertFalse(os.path.isfile(csv_path))
            # Second rotation on "day 2"
            self._make_csv(csv_path, 50)
            with patch('arc.job.adapter.datetime') as mock_dt:
                mock_dt.datetime.now.return_value = datetime.datetime(2026, 2, 20)
                mock_dt.timedelta = datetime.timedelta
                JobAdapter._rotate_csv_if_needed(csv_path, max_lines=50)
            self.assertFalse(os.path.isfile(csv_path))
            archives = glob.glob(os.path.join(tmp, 'jobs.old.*.csv'))
            self.assertEqual(len(archives), 2)


# ---------------------------------------------------------------------------
# SSH connection sharing & pooling (Options 1 + 2).
#
# Option 1 (per-job share): one SSHClient covers both upload and submit
# inside a single execute() call — collapses 2N connections to N.
# Option 2 (process-lifetime pool): the SSHClient for a given server is
# kept alive across jobs — collapses N to a small constant.
# ---------------------------------------------------------------------------


class _SSHClientStub:
    """In-memory SSHClient lookalike for the pool to hand out.

    Records every upload/submit so tests can assert which calls landed
    on which (shared) client. The pool calls ``connect()`` after
    instantiation; we no-op that since there's no real socket.
    """

    def __init__(self, server):
        self.server = server
        self.uploaded = []
        self.submits = []
        self.downloaded = []
        self._closed = False
        # Mimic SSHClient's ``_ssh`` attribute so ssh_pool._is_alive()
        # finds an active fake-Transport.
        self._ssh = _FakeParamikoSSH()

    def connect(self):
        pass  # the real one opens TCP+auth; we no-op for tests

    def close(self):
        self._closed = True
        self._ssh = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def upload_file(self, *, remote_file_path, local_file_path=None, file_string=None):
        self.uploaded.append(remote_file_path)

    def submit_job(self, remote_path, recursion=False):
        self.submits.append(remote_path)
        return 'initializing', 12345

    def change_mode(self, *, mode, file_name, remote_path):
        pass

    # Methods that the post-submit lifecycle paths exercise.
    def check_job_status(self, job_id):
        return 'running'

    def download_file(self, *, remote_file_path, local_file_path):
        self.downloaded.append(remote_file_path)

    def remove_dir(self, *, remote_path):
        pass

    def delete_job(self, job_id):
        pass


class _FakeParamikoSSH:
    """Stand-in for paramiko.SSHClient — _is_alive checks Transport.is_active()."""
    def get_transport(self):
        return _FakeTransport()


class _FakeTransport:
    def is_active(self):
        return True


class _StubFactoryPool:
    """A pool whose factory builds _SSHClientStub instead of real SSHClient.

    Wraps the production ``SSHConnectionPool`` so reuse + lifecycle
    semantics are exactly the production behavior — only the
    underlying object is faked.
    """

    def __init__(self):
        self.created = []  # log of every server name we built a client for
        def factory(server):
            client = _SSHClientStub(server)
            self.created.append(server)
            return client
        self._inner = SSHConnectionPool(factory=factory)

    def borrow(self, server):
        return self._inner.borrow(server)

    def close_all(self):
        self._inner.close_all()

    @property
    def opens(self):
        return self._inner.opens

    @property
    def borrows(self):
        return self._inner.borrows


class _MinimalAdapter(JobAdapter):
    """Concrete JobAdapter with just enough state to exercise execute().

    Skips the heavyweight construction the GaussianAdapter does — we
    only need ``server``, ``execution_type``, ``files_to_upload``,
    ``remote_path``, and ``testing=False`` for the SSH-share path.
    It is marked ``restarted``, so ``execute()`` writes no row to the initiated-jobs CSV.
    """

    job_adapter = 'mockter'

    def __init__(self, *, server, execution_type='queue'):
        # Bypass JobAdapter.__init__ entirely — all of its real work
        # (file paths, settings, csv setup) is unrelated to the SSH
        # share contract we're testing here.
        self.server = server
        self.execution_type = execution_type
        self.testing = False
        self.restarted = True
        self.files_to_upload = [
            {'file_name': 'input.gjf', 'source': 'path',
             'local': '/local/input.gjf', 'remote': '/remote/input.gjf', 'make_x': False},
            {'file_name': 'submit.sh', 'source': 'path',
             'local': '/local/submit.sh', 'remote': '/remote/submit.sh', 'make_x': True},
        ]
        self.remote_path = '/remote'
        self.local_path = '/local'
        self.job_status = ['initializing', {'status': 'initializing'}]
        self.job_id = 0
        self.initial_time = None
        self.final_time = None
        self.job_name = 'job_test'
        self.species_label = 'spc_test'

    # JobAdapter requires these abstracts; trivial bodies are fine.
    def execute_incore(self): pass
    def execute_queue(self): self.legacy_queue_execution()
    def write_input_file(self): pass
    def set_files(self): pass
    def set_additional_file_paths(self): pass
    def set_input_file_memory(self): pass
    def upload_during_execution(self): pass
    def _log_job_execution(self): pass


class TestJobStatusWhenTheQueueCannotBeRead(unittest.TestCase):
    """A queue status command that keeps failing leaves the job as it was, for the next cycle to check."""

    SOCKET_TIMEOUT = ['squeue: error: slurm_receive_msg: Socket timed out on send/recv operation',
                      'slurm_load_jobs error: Socket timed out on send/recv operation']

    def _running_job(self):
        adapter = _MinimalAdapter(server='local', execution_type='queue')
        adapter.job_id = 4242
        adapter.job_status = ['running', {'status': 'running', 'keywords': list(), 'error': '', 'line': ''}]
        adapter.additional_job_info = None
        adapter._check_job_ess_status = lambda: None
        adapter._get_additional_job_info = lambda: None
        return adapter

    def _determine(self, adapter):
        local_servers = {'local': {'cluster_soft': 'Slurm', 'un': 'user'}}
        with patch('arc.job.adapter.servers', local_servers), patch('arc.job.local.servers', local_servers), \
                patch('arc.job.local.execute_command', return_value=([], self.SOCKET_TIMEOUT, 1)), \
                patch('time.sleep'):
            return adapter.determine_job_status()

    def test_the_job_keeps_its_running_state(self):
        adapter = self._running_job()
        with self.assertLogs('arc', level='WARNING') as logged:
            self._determine(adapter)
        self.assertEqual(adapter.job_status[0], 'running')
        self.assertEqual(adapter.job_status[1]['status'], 'running')
        self.assertEqual(len(logged.output), 1)
        self.assertIn('4242', logged.output[0])

    def test_the_job_is_not_marked_errored_or_done(self):
        adapter = self._running_job()
        self._determine(adapter)
        self.assertNotIn(adapter.job_status[0], ['done', 'errored'])
        self.assertNotIn(adapter.job_status[1]['status'], ['done', 'errored'])

    def test_the_caller_is_told_the_status_is_unknown(self):
        adapter = self._running_job()
        with self.assertLogs('arc', level='WARNING'):
            self.assertIs(self._determine(adapter), False)


class TestJobStatusWhenTheServerCannotBeReached(unittest.TestCase):
    """A per-job status query that cannot reach its server leaves the job as it was, as a failed query does."""

    def _running_job(self, server: str = 'server2', job_id: int | None = 4242):
        adapter = _MinimalAdapter(server=server, execution_type='queue')
        adapter.job_id, adapter.job_name, adapter.species_label = job_id, 'opt_a1', 'spc1'
        adapter.job_status = ['running', {'status': 'running', 'keywords': list(), 'error': '', 'line': ''}]
        adapter.additional_job_info = None
        adapter._check_job_ess_status = lambda: None
        adapter._get_additional_job_info = lambda: None
        return adapter

    def test_a_connect_failure_is_a_failed_query(self):
        servers = {'server2': {'cluster_soft': 'Slurm', 'un': 'user', 'address': 'server2.example.edu'}}
        for error in (ServerError('Could not connect to server server2'), paramiko.SSHException('No session'),
                      OSError('Network is unreachable')):
            adapter = self._running_job()
            with patch('arc.job.adapter.servers', servers), \
                    patch('arc.job.adapter.borrow_ssh_client', side_effect=error), \
                    self.assertLogs('arc', level='WARNING'):
                self.assertIs(adapter.determine_job_status(), False, error)
            self.assertEqual(adapter.job_status[0], 'running')
            self.assertIsInstance(adapter.last_queue_query_error, QueueQueryError)
            self.assertIsNone(adapter.last_queue_query_error.exit_status)
            self.assertIn(str(error), adapter.last_queue_query_error.output)

    def test_a_job_without_an_id_is_not_polled(self):
        """A submission that was not acknowledged reads as ended without a queue query, whether the queue answers"""
        local_servers = {'local': {'cluster_soft': 'Slurm', 'un': 'user'}}
        adapter = self._running_job(server='local', job_id=None)
        error = QueueQueryError('failed 3 times', server='local', output='Socket timed out', exit_status=1)
        with patch('arc.job.adapter.servers', local_servers), \
                patch('arc.job.adapter.check_job_status', side_effect=error) as query, \
                self.assertLogs('arc', level='WARNING') as logged:
            self.assertIs(adapter.determine_job_status(), True)
        query.assert_not_called()
        self.assertEqual(adapter.job_status[0], 'done')
        self.assertIn('no job ID', logged.output[0])


class TestSSHConnectionSharing(unittest.TestCase):
    """``execute()`` shares one SSHClient per remote-queue job, and the
    pool reuses it across jobs."""

    def setUp(self):
        # Inject a pool whose factory builds stubs, so the test never
        # tries to open a real SSH connection to a server that isn't
        # in this user's settings (e.g., 'server2').
        self._stub_pool = _StubFactoryPool()
        set_default_pool(self._stub_pool)
        # Also stub the one-shot fallback: when a lease fails,
        # ssh_pool.borrow_ssh_client() opens an SSHClient itself, so
        # patch that name with a context-manager wrapper around our stub.
        self._direct_patch = patch(
            'arc.job.ssh_pool.SSHClient',
            _SSHClientStub,
        )
        self._direct_patch.start()

    def tearDown(self):
        reset_default_pool()
        self._direct_patch.stop()

    def test_remote_queue_opens_one_ssh_per_job(self):
        """Upload + submit share a single SSHClient inside one execute()."""
        adapter = _MinimalAdapter(server='server2', execution_type='queue')
        adapter.execute()
        # One SSHClient created (the pool's first borrow), one borrow.
        self.assertEqual(self._stub_pool.opens, 1)
        self.assertEqual(self._stub_pool.borrows, 1)

    def test_remote_queue_clears_shared_ssh_after_dispatch(self):
        """``self._shared_ssh`` is None after execute() returns."""
        adapter = _MinimalAdapter(server='server2', execution_type='queue')
        adapter.execute()
        self.assertIsNone(getattr(adapter, '_shared_ssh', None))

    def test_local_server_opens_no_ssh(self):
        """local-server queue jobs use the host's queue, no SSH at all."""
        adapter = _MinimalAdapter(server='local', execution_type='queue')
        with patch('arc.job.adapter.submit_job', return_value=('initializing', 99)):
            adapter.execute()
        self.assertEqual(self._stub_pool.opens, 0)
        self.assertEqual(self._stub_pool.borrows, 0)

    def test_incore_opens_no_ssh(self):
        """incore execution runs in-process — never touches SSH."""
        adapter = _MinimalAdapter(server='server2', execution_type='incore')
        adapter.execute()
        self.assertEqual(self._stub_pool.opens, 0)

    def test_legacy_queue_execution_routes_through_pool_when_called_directly(self):
        """Even when called bare (outside execute()), legacy_queue_execution
        now reuses the pool — that's Option 2's payoff for adapter
        ``execute_queue`` overrides that call ``self.legacy_queue_execution()``
        from inside their own custom flow.
        """
        adapter = _MinimalAdapter(server='server2', execution_type='queue')
        adapter.legacy_queue_execution()  # bare — no execute() wrapper
        self.assertEqual(self._stub_pool.opens, 1)
        self.assertEqual(self._stub_pool.borrows, 1)

    def test_shared_ssh_carries_uploads_and_submit(self):
        """The pooled SSHClient sees both upload calls AND the submit call."""
        adapter = _MinimalAdapter(server='server2', execution_type='queue')
        adapter.execute()
        # Inspect the stub the pool kept.
        self.assertEqual(self._stub_pool.opens, 1)
        client = self._stub_pool._inner._clients['server2']
        self.assertEqual(len(client.uploaded), 2)
        self.assertEqual(len(client.submits), 1)


class TestSSHConnectionDefaultPool(unittest.TestCase):
    """Remote-queue jobs borrow from the process-global pool that ARC.py resets on exit."""

    def setUp(self):
        reset_default_pool()
        self.addCleanup(reset_default_pool)

    def test_execute_borrows_from_the_process_global_pool(self):
        """With no pool passed in, execute() uses the instance get_default_pool() returns."""
        set_default_pool(SSHConnectionPool(factory=_SSHClientStub))
        _MinimalAdapter(server='server2', execution_type='queue').execute()
        pool = get_default_pool()
        self.assertEqual(pool.opens, 1)
        self.assertEqual(sorted(pool._clients.keys()), ['server2'])

    def test_reset_default_pool_closes_clients_opened_by_execute(self):
        """ARC.py's exit hook must close the connections the adapters opened."""
        set_default_pool(SSHConnectionPool(factory=_SSHClientStub))
        _MinimalAdapter(server='server2', execution_type='queue').execute()
        client = get_default_pool()._clients['server2']
        reset_default_pool()
        self.assertTrue(client._closed)

    def test_the_default_pool_is_recreated_empty_after_a_reset(self):
        """A reset must leave a usable pool behind, not a closed one."""
        set_default_pool(SSHConnectionPool(factory=_SSHClientStub))
        _MinimalAdapter(server='server2', execution_type='queue').execute()
        reset_default_pool()
        self.assertEqual(get_default_pool().opens, 0)
        self.assertEqual(get_default_pool()._clients, {})


class TestSSHConnectionPoolReuse(unittest.TestCase):
    """The process-lifetime pool reuses one SSHClient across many jobs."""

    def setUp(self):
        self._stub_pool = _StubFactoryPool()
        set_default_pool(self._stub_pool)

    def tearDown(self):
        reset_default_pool()

    def test_one_open_for_many_jobs_same_server(self):
        """100 jobs against one server → 1 SSHClient, 100 borrows."""
        for _ in range(100):
            adapter = _MinimalAdapter(server='server2', execution_type='queue')
            adapter.execute()
        self.assertEqual(self._stub_pool.opens, 1, "should reuse the same client")
        self.assertEqual(self._stub_pool.borrows, 100)

    def test_separate_clients_per_distinct_server(self):
        """Different servers → different clients, each opened once."""
        for _ in range(5):
            _MinimalAdapter(server='server2', execution_type='queue').execute()
        for _ in range(3):
            _MinimalAdapter(server='server3', execution_type='queue').execute()
        self.assertEqual(self._stub_pool.opens, 2)
        self.assertEqual(self._stub_pool.borrows, 8)
        self.assertEqual(sorted(self._stub_pool._inner._clients.keys()),
                         ['server2', 'server3'])

    def test_dead_client_is_reaped_and_reopened(self):
        """If the underlying Transport reports inactive, pool reopens."""
        # First borrow → opens stub #1.
        _MinimalAdapter(server='server2', execution_type='queue').execute()
        client1 = self._stub_pool._inner._clients['server2']
        # Simulate a dead Transport (remote rebooted, etc.).
        client1._ssh = None
        # Next borrow should detect the dead client and open a fresh one.
        _MinimalAdapter(server='server2', execution_type='queue').execute()
        client2 = self._stub_pool._inner._clients['server2']
        self.assertIs(client1._closed, True, "stale client should be closed before reopen")
        self.assertIsNot(client1, client2)
        self.assertEqual(self._stub_pool.opens, 2)

    def test_close_all_closes_every_pooled_client(self):
        for srv in ('server2', 'server3'):
            _MinimalAdapter(server=srv, execution_type='queue').execute()
        clients = list(self._stub_pool._inner._clients.values())
        self._stub_pool.close_all()
        self.assertEqual(self._stub_pool._inner._clients, {})
        for c in clients:
            self.assertTrue(c._closed)

    def test_close_all_is_idempotent(self):
        _MinimalAdapter(server='server2', execution_type='queue').execute()
        self._stub_pool.close_all()
        # Second call must not raise or mutate state.
        self._stub_pool.close_all()
        self.assertEqual(self._stub_pool._inner._clients, {})

    def test_status_poll_reuses_pooled_client(self):
        """The hot path: hundreds of status checks open exactly one client.

        ARC polls a job's queue status every poll cycle for the entire
        duration of the job. Pre-pool, each call opened a fresh
        SSHClient. After Option 2, all polls reuse the pool's client
        for that server — the dominant SSH-cost reducer in a real run.
        """
        adapter = _MinimalAdapter(server='server2', execution_type='queue')
        # Simulate 200 poll cycles (~1.5 hour run at 30s polling).
        for _ in range(200):
            adapter._check_job_server_status()
        self.assertEqual(self._stub_pool.opens, 1, "pool should reuse one client")
        self.assertEqual(self._stub_pool.borrows, 200)

    def test_download_files_reuses_pooled_client(self):
        """download_files (called once per finished job) uses the pool too."""
        adapter = _MinimalAdapter(server='server2', execution_type='queue')
        adapter.files_to_download = [
            {'remote': '/r/output.log', 'local': '/l/output.log'},
        ]
        # set_initial_and_final_times reads file mtimes — stub it.
        adapter.set_initial_and_final_times = lambda ssh=None: None
        adapter.download_files()
        client = self._stub_pool._inner._clients['server2']
        self.assertIn('/r/output.log', client.downloaded)
        self.assertEqual(self._stub_pool.opens, 1)

    def test_full_lifecycle_one_open_per_server(self):
        """Submit + many polls + download + cleanup all share one pooled client.

        End-to-end view of one job's life: this collapses what was
        previously ~(2 + N_polls + 1 + 1) ≈ N+4 individual SSH
        connections into a single reused client.
        """
        adapter = _MinimalAdapter(server='server2', execution_type='queue')
        adapter.files_to_download = [{'remote': '/r/o.log', 'local': '/l/o.log'}]
        adapter.set_initial_and_final_times = lambda ssh=None: None

        adapter.execute()                  # upload + submit (1 borrow)
        for _ in range(50):                # 50 status polls
            adapter._check_job_server_status()
        adapter.download_files()           # 1 download borrow
        adapter.remove_remote_files()      # 1 cleanup borrow
        adapter.delete()                   # 1 delete borrow

        # All phases share the same pooled client.
        self.assertEqual(self._stub_pool.opens, 1)
        # 1 execute + 50 polls + 1 download + 1 cleanup + 1 delete = 54 borrows.
        self.assertEqual(self._stub_pool.borrows, 54)


class TestSSHPoolFallback(unittest.TestCase):
    """When the pool itself cannot lease a client, the job still gets one."""

    def setUp(self):
        """Start from a clean pool, with every one-shot SSHClient stubbed and recorded."""
        reset_default_pool()
        self.addCleanup(reset_default_pool)
        self.opened = list()

        def _factory(server):
            client = _SSHClientStub(server)
            self.opened.append(client)
            return client
        client_patch = patch('arc.job.ssh_pool.SSHClient', side_effect=_factory)
        client_patch.start()
        self.addCleanup(client_patch.stop)

    def _borrow(self, adapter):
        """Return the client the adapter's SSH context manager yields."""
        with adapter._open_or_borrow_ssh() as client:
            return client

    def test_a_factory_failure_falls_back_to_a_one_shot_client(self):
        """The pool builds its client on the first borrow, which is where a dead server shows."""
        def _factory(server):
            raise ServerError(f'Could not connect to server {server}')
        set_default_pool(SSHConnectionPool(factory=_factory))
        client = self._borrow(_MinimalAdapter(server='server2', execution_type='queue'))
        self.assertEqual(len(self.opened), 1)
        self.assertIs(client, self.opened[0])
        self.assertEqual(client.server, 'server2')

    def test_an_unusable_pool_falls_back_too(self):
        """Any failure to lease is a failure to lease, whatever the pool object is."""
        class _PoolWithoutBorrow:
            """A process-global pool object that cannot lease a client."""

            def close_all(self):
                """Tear down nothing, since nothing was ever leased."""
        set_default_pool(_PoolWithoutBorrow())
        client = self._borrow(_MinimalAdapter(server='server2', execution_type='queue'))
        self.assertEqual(len(self.opened), 1)
        self.assertIs(client, self.opened[0])

    def test_a_leased_client_is_still_yielded(self):
        """A working pool is used as it was, without opening anything private."""
        set_default_pool(_StubFactoryPool())
        client = self._borrow(_MinimalAdapter(server='server2', execution_type='queue'))
        self.assertIsInstance(client, _SSHClientStub)
        self.assertEqual(client.server, 'server2')
        self.assertEqual(self.opened, list())

    @staticmethod
    def _borrow_and_raise(adapter):
        """Borrow a client for ``adapter`` and fail inside the with-block, as a job would."""
        with adapter._open_or_borrow_ssh():
            raise ValueError('the job, not the connection, went wrong')

    def test_an_error_raised_by_the_caller_is_not_treated_as_a_pool_failure(self):
        """The fallback covers leasing only: the caller's own failure must reach the caller."""
        set_default_pool(_StubFactoryPool())
        adapter = _MinimalAdapter(server='server2', execution_type='queue')
        self.assertRaises(ValueError, self._borrow_and_raise, adapter)
        self.assertEqual(self.opened, list())

    def test_the_pool_stays_usable_after_a_caller_raised(self):
        """A borrow that ended in an exception must not leave the pool holding a lease."""
        pool = _StubFactoryPool()
        set_default_pool(pool)
        adapter = _MinimalAdapter(server='server2', execution_type='queue')
        self.assertRaises(ValueError, self._borrow_and_raise, adapter)
        with adapter._open_or_borrow_ssh() as client:
            self.assertIsInstance(client, _SSHClientStub)
        self.assertEqual(pool.opens, 1)
        self.assertEqual(pool.borrows, 2)


class TestRemoteJobPaths(unittest.TestCase):
    """set_file_paths() decides where a job's files live on the server."""

    def setUp(self):
        """Work in a temporary project directory, with no server warned about yet."""
        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        warned = patch('arc.job.adapter._SERVERS_WARNED_ABOUT_A_RELATIVE_REMOTE_PATH', set())
        warned.start()
        self.addCleanup(warned.stop)

    def _remote_path(self, server_cfg, server='srv'):
        """Return the remote path set_file_paths() builds for a job on ``server``."""
        adapter = _MinimalAdapter(server=server, execution_type='queue')
        adapter.reactions = None
        adapter.species = [ARCSpecies(label='spc', smiles='C')]
        adapter.run_multi_species = False
        adapter.project = 'proj'
        adapter.project_directory = self.tmp_dir
        adapter.species_label = 'spc'
        adapter.job_name = 'job_1'
        with patch('arc.job.adapter.servers', {server: server_cfg}):
            adapter.set_file_paths()
        return adapter.remote_path

    def test_a_configured_path_is_used_verbatim(self):
        """Remote file systems are case-sensitive, so the configured path must not be lowercased."""
        remote_path = self._remote_path({'cluster_soft': 'PBS', 'un': 'MyUser', 'path': '/Home/Users'})
        self.assertEqual(remote_path,
                         os.path.join('/Home/Users', 'MyUser', 'runs', 'ARC_Projects', 'proj',
                                      'spc', 'job_1'))
        self.assertTrue(os.path.isabs(remote_path))

    def test_a_server_without_a_path_stays_relative_to_the_login_directory(self):
        """That is where the remote shell and SFTP resolve it, and it is reported as such."""
        with self.assertLogs('arc', level='WARNING') as logged:
            remote_path = self._remote_path({'cluster_soft': 'PBS', 'un': 'user'})
        self.assertEqual(remote_path,
                         os.path.join('runs', 'ARC_Projects', 'proj', 'spc', 'job_1'))
        self.assertFalse(os.path.isabs(remote_path))
        self.assertEqual(len(logged.output), 1)
        self.assertIn('srv', logged.output[0])
        self.assertIn('path', logged.output[0])

    def test_the_report_is_made_once_per_server(self):
        """One line per run, not one per job, or a large run buries its own log."""
        with self.assertLogs('arc', level='WARNING'):
            self._remote_path({'cluster_soft': 'PBS', 'un': 'user'})
        with self.assertNoLogs('arc', level='WARNING'):
            self._remote_path({'cluster_soft': 'PBS', 'un': 'user'})

    def test_the_local_server_is_not_reported(self):
        """The local server runs in the project directory and has no remote path to configure."""
        with self.assertNoLogs('arc', level='WARNING'):
            self._remote_path({'cluster_soft': 'local', 'un': 'user'}, server='local')


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
