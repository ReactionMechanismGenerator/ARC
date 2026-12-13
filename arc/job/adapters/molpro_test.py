#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapters.molpro module
"""

import copy
import os
import shutil
import tempfile
import unittest
import unittest.mock

from arc.common import read_yaml_file, save_yaml_file, submit_script_memory_mib
from arc.imports import settings
from arc.job.adapters.molpro import MolproAdapter, upgrade_legacy_molpro_trsh_args
from arc.job.factory import job_factory
from arc.job.trsh import (MOLPRO_MIN_STACK_MW,
                          REMEDIES_KEY,
                          MolproRemedies,
                          MolproTroubleshooter,
                          TrshContext,
                          molpro_job_memory_gb,
                          molpro_max_processes,
                          molpro_stack_mw_per_process,
                          )
from arc.level import Level
from arc.settings.settings import input_filenames, output_filenames
from arc.species import ARCSpecies


class TestMolproAdapter(unittest.TestCase):
    """
    Contains unit tests for the MolproAdapter class.
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.scratch_dir = tempfile.mkdtemp(prefix='arc_test_molpro_')
        cls.addClassCleanup(shutil.rmtree, cls.scratch_dir, ignore_errors=True)
        cls.job_1 = MolproAdapter(execution_type='queue',
                                  job_type='sp',
                                  level=Level(method='CCSD(T)-F12', basis='cc-pVTZ-f12'),
                                  project='test',
                                  project_directory=os.path.join(cls.scratch_dir, 'test_MolproAdapter_1'),
                                  species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                                  testing=True,
                                  )
        cls.job_2 = MolproAdapter(execution_type='queue',
                                  job_type='opt',
                                  level=Level(method='CCSD(T)', basis='cc-pVQZ'),
                                  project='test',
                                  project_directory=os.path.join(cls.scratch_dir, 'test_MolproAdapter_2'),
                                  species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                                  testing=True,
                                  )
        cls.job_3 = MolproAdapter(execution_type='queue',
                                  job_type='sp',
                                  level=Level(method='MRCI', basis='aug-cc-pvtz-f12'),
                                  project='test',
                                  project_directory=os.path.join(cls.scratch_dir, 'test_MolproAdapter_3'),
                                  species=[ARCSpecies(label='HNO_t', xyz=["""N     -0.08142    0.37454    0.00000
                                                                             O      1.01258   -0.17285    0.00000
                                                                             H     -0.93116   -0.20169    0.00000"""],
                                                      multiplicity=3)],
                                  testing=True,
                                  )
        cls.job_4 = MolproAdapter(execution_type='queue',
                                  job_type='sp',
                                  level=Level(method='MRCI-F12', basis='aug-cc-pvtz-f12'),
                                  project='test',
                                  project_directory=os.path.join(cls.scratch_dir, 'test_MolproAdapter_4'),
                                  species=[ARCSpecies(label='HNO_t', xyz=["""N     -0.08142    0.37454    0.00000
                                                                             O      1.01258   -0.17285    0.00000
                                                                             H     -0.93116   -0.20169    0.00000"""],
                                                      multiplicity=3)],
                                  testing=True,
                                  )
        cls.job_5 = MolproAdapter(execution_type='queue',
                                  job_type='sp',
                                  level=Level(method='MP2_CASSCF_MRCI-F12', basis='aug-cc-pVTZ-F12'),
                                  project='test',
                                  project_directory=os.path.join(cls.scratch_dir, 'test_MolproAdapter_5'),
                                  species=[ARCSpecies(label='HNO_t', xyz=["""N     -0.08142    0.37454    0.00000
                                                                             O      1.01258   -0.17285    0.00000
                                                                             H     -0.93116   -0.20169    0.00000"""],
                                                      multiplicity=3)],
                                  testing=True,
                                  )
        cls.job_6 = MolproAdapter(execution_type='queue',
                                  job_type='sp',
                                  level=Level(method='MP2_CASSCF_RS2C', basis='aug-cc-pVTZ'),  # CASPT2
                                  project='test',
                                  project_directory=os.path.join(cls.scratch_dir, 'test_MolproAdapter_6'),
                                  species=[ARCSpecies(label='HNO_t', xyz=["""N     -0.08142    0.37454    0.00000
                                                                             O      1.01258   -0.17285    0.00000
                                                                             H     -0.93116   -0.20169    0.00000"""],
                                                      multiplicity=3)],
                                  testing=True,
                                  )
        cls.job_7 = MolproAdapter(execution_type='queue',
                                  job_type='sp',
                                  level=Level(method='MP2_CASSCF_RS2C', basis='aug-cc-pVTZ'),  # CASPT2
                                  project='test',
                                  project_directory=os.path.join(cls.scratch_dir, 'test_MolproAdapter_7'),
                                  species=[ARCSpecies(label='N', xyz=["""N     0.0    0.0    0.0"""],
                                                      multiplicity=4,
                                                      active={'occ': [3, 1, 1, 0, 1, 0, 0, 0],
                                                              'closed': [1, 0, 0, 0, 0, 0, 0, 0]})],
                                  testing=True,
                                  )

    def test_set_cpu_and_mem(self):
        """Test assigning number of cpu's and memory"""
        self.job_1.cpu_cores = 48
        self.job_1.input_file_memory = None
        self.job_1.submit_script_memory = 14
        self.job_1.set_cpu_and_mem()
        self.assertEqual(self.job_1.cpu_cores, molpro_max_processes(self.job_1.job_memory_gb, MOLPRO_MIN_STACK_MW))
        self.assertEqual(self.job_1.input_file_memory,
                         molpro_stack_mw_per_process(self.job_1.job_memory_gb, self.job_1.cpu_cores))

    def test_write_input_file(self):
        """Test writing Molpro input files"""
        self.job_1.cpu_cores = 48
        self.job_1.set_input_file_memory()
        self.job_1.write_input_file()
        with open(os.path.join(self.job_1.local_path, input_filenames[self.job_1.job_adapter]), 'r') as f:
            content_1 = f.read()
        job_1_expected_input_file = """***,spc1
memory,169,m;

geometry={angstrom;
O       0.00000000    0.00000000    1.00000000}

gprint,orbitals;

basis=cc-pvtz-f12



int;

{hf;
 maxit,999;
 wf,spin=2,charge=0;
}

uccsd(t)-f12;



---;

"""
        self.assertEqual(content_1, job_1_expected_input_file)

        self.job_2.cpu_cores = 48
        self.job_2.set_input_file_memory()
        self.job_2.write_input_file()
        with open(os.path.join(self.job_2.local_path, input_filenames[self.job_2.job_adapter]), 'r') as f:
            content_2 = f.read()
        job_2_expected_input_file = """***,spc1
memory,169,m;

geometry={angstrom;
O       0.00000000    0.00000000    1.00000000}

gprint,orbitals;

basis=cc-pvqz



int;

{hf;
 maxit,999;
 wf,spin=2,charge=0;
}

uccsd(t);

optg, savexyz='geometry.xyz'

---;

"""
        self.assertEqual(content_2, job_2_expected_input_file)

    def test_write_mrci_input_file(self):
        """Test writing MRCI Molpro input files"""
        self.job_3.cpu_cores = 48
        self.job_3.set_input_file_memory()
        self.job_3.write_input_file()
        with open(os.path.join(self.job_3.local_path, input_filenames[self.job_3.job_adapter]), 'r') as f:
            content_3 = f.read()
        job_3_expected_input_file = """***,HNO_t
memory,169,m;

geometry={angstrom;
N      -0.08142000    0.37454000    0.00000000
O       1.01258000   -0.17285000    0.00000000
H      -0.93116000   -0.20169000    0.00000000}

gprint,orbitals;

basis=aug-cc-pvtz-f12



int;

{hf;
 maxit,999;
 wf,spin=2,charge=0;
}

{casscf;
 maxiter,40;
 wf,spin=2,charge=0;
}

{mrci;
 maxit,999;
 wf,spin=2,charge=0;
}




E_mrci=energy;
E_mrci_Davidson=energd;

table,E_mrci,E_mrci_Davidson;
---;

"""
        self.assertEqual(content_3, job_3_expected_input_file)

        self.job_4.cpu_cores = 48
        self.job_4.set_input_file_memory()
        self.job_4.write_input_file()
        with open(os.path.join(self.job_4.local_path, input_filenames[self.job_4.job_adapter]), 'r') as f:
            content_4 = f.read()
        job_4_expected_input_file = """***,HNO_t
memory,169,m;

geometry={angstrom;
N      -0.08142000    0.37454000    0.00000000
O       1.01258000   -0.17285000    0.00000000
H      -0.93116000   -0.20169000    0.00000000}

gprint,orbitals;

basis=aug-cc-pvtz-f12



int;

{hf;
 maxit,999;
 wf,spin=2,charge=0;
}

{casscf;
 maxiter,40;
 wf,spin=2,charge=0;
}

{mrci-f12;
 maxit,999;
 wf,spin=2,charge=0;
}




E_mrci=energy;
E_mrci_Davidson=energd;

table,E_mrci,E_mrci_Davidson;
---;

"""
        self.assertEqual(content_4, job_4_expected_input_file)

        self.job_5.cpu_cores = 48
        self.job_5.set_input_file_memory()
        self.job_5.write_input_file()
        with open(os.path.join(self.job_5.local_path, input_filenames[self.job_5.job_adapter]), 'r') as f:
            content_5 = f.read()
        job_5_expected_input_file = """***,HNO_t
memory,169,m;

geometry={angstrom;
N      -0.08142000    0.37454000    0.00000000
O       1.01258000   -0.17285000    0.00000000
H      -0.93116000   -0.20169000    0.00000000}

gprint,orbitals;

basis=aug-cc-pvtz-f12



int;

{hf;
 maxit,999;
 wf,spin=2,charge=0;
}


{mp2;
 wf,spin=2,charge=0;
}

{casscf;
 maxiter,40;
 wf,spin=2,charge=0;
}

{mrci-f12;
 maxit,999;
 wf,spin=2,charge=0;
}





E_mrci=energy;
E_mrci_Davidson=energd;

table,E_mrci,E_mrci_Davidson;
---;

"""
        self.assertEqual(content_5, job_5_expected_input_file)

        self.job_6.cpu_cores = 48
        self.job_6.set_input_file_memory()
        self.job_6.write_input_file()
        with open(os.path.join(self.job_6.local_path, input_filenames[self.job_6.job_adapter]), 'r') as f:
            content_6 = f.read()
        job_6_expected_input_file = """***,HNO_t
memory,169,m;

geometry={angstrom;
N      -0.08142000    0.37454000    0.00000000
O       1.01258000   -0.17285000    0.00000000
H      -0.93116000   -0.20169000    0.00000000}

gprint,orbitals;

basis=aug-cc-pvtz



int;

{hf;
 maxit,999;
 wf,spin=2,charge=0;
}


{mp2;
 wf,spin=2,charge=0;
}

{casscf;
 maxiter,40;
 wf,spin=2,charge=0;
}

{rs2c;
 maxit,999;
 wf,spin=2,charge=0;
}




---;

"""
        self.assertEqual(content_6, job_6_expected_input_file)

        self.job_7.cpu_cores = 48
        self.job_7.set_input_file_memory()
        self.job_7.write_input_file()
        with open(os.path.join(self.job_7.local_path, input_filenames[self.job_7.job_adapter]), 'r') as f:
            content_7 = f.read()
        job_7_expected_input_file = """***,N
memory,169,m;

geometry={angstrom;
N       0.00000000    0.00000000    0.00000000}

gprint,orbitals;

basis=aug-cc-pvtz



int;

{hf;
 maxit,999;
 wf,spin=3,charge=0;
}


{mp2;
 wf,spin=3,charge=0;
}

{casscf;
 maxiter,40;
 wf,spin=3,charge=0;
 occ,3,1,1,0,1,0,0,0;
 closed,1,0,0,0,0,0,0,0;
 state,1;
}

{rs2c;
 maxit,999;
 wf,spin=3,charge=0;
}




---;

"""
        self.assertEqual(content_7, job_7_expected_input_file)

    def test_set_files(self):
        """Test setting files"""
        job_1_files_to_upload = [{'file_name': 'submit.sub',
                                  'local': os.path.join(self.job_1.local_path, 'submit.sub'),
                                  'remote': os.path.join(self.job_1.remote_path, 'submit.sub'),
                                  'source': 'path',
                                  'make_x': False},
                                 {'file_name': 'input.in',
                                  'local': os.path.join(self.job_1.local_path, input_filenames[self.job_1.job_adapter]),
                                  'remote': os.path.join(self.job_1.remote_path, input_filenames[self.job_1.job_adapter]),
                                  'source': 'path',
                                  'make_x': False},
                                 ]
        job_1_files_to_download = [{'file_name': 'input.out',
                                    'local': os.path.join(self.job_1.local_path, output_filenames[self.job_1.job_adapter]),
                                    'remote': os.path.join(self.job_1.remote_path, output_filenames[self.job_1.job_adapter]),
                                    'source': 'path',
                                    'make_x': False}]
        self.assertEqual(self.job_1.files_to_upload, job_1_files_to_upload)
        self.assertEqual(self.job_1.files_to_download, job_1_files_to_download)


class TestMolproAdapterOpenShellMethodNames(unittest.TestCase):
    """
    Contains unit tests for the Molpro command name written for open-shell species.
    """

    OPEN_SHELL_XYZ = ['O       0.00000000    0.00000000    1.00000000']
    CLOSED_SHELL_XYZ = ["""O       0.00000000    0.00000000    0.11779000
H       0.00000000    0.75545000   -0.47116000
H       0.00000000   -0.75545000   -0.47116000"""]

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.project_directory = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.project_directory, ignore_errors=True)

    def render(self, method, basis='cc-pVTZ-f12', multiplicity=3):
        """
        Instantiate a Molpro job for a species of the given multiplicity and return its input file content.

        Args:
            method (str): The method of the level of theory.
            basis (str, optional): The basis set of the level of theory.
            multiplicity (int, optional): The spin multiplicity of the species.

        Returns:
            str: The content of the rendered Molpro input file.
        """
        job = MolproAdapter(execution_type='queue',
                            job_type='sp',
                            level=Level(method=method, basis=basis),
                            project='test',
                            project_directory=self.project_directory,
                            species=[ARCSpecies(label='spc',
                                                xyz=self.OPEN_SHELL_XYZ if multiplicity > 1 else self.CLOSED_SHELL_XYZ,
                                                multiplicity=multiplicity)],
                            testing=True,
                            )
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return f.read()

    def test_open_shell_coupled_cluster_methods_get_the_u_prefix(self):
        """Test that open-shell coupled cluster methods are written with Molpro's u prefix"""
        for method, command in [('CCSD(T)-F12', 'uccsd(t)-f12'),
                                ('CCSD-F12', 'uccsd-f12'),
                                ('DCSD-F12', 'udcsd-f12'),
                                ('CCSD(T)', 'uccsd(t)'),
                                ]:
            content = self.render(method=method)
            self.assertIn(f'\n{command};\n', content)

    def test_open_shell_mp2_is_written_as_rmp2(self):
        """Test that open-shell MP2 is written as Molpro's RMP2 command, which uses the RHF reference"""
        with self.assertLogs('arc', level='WARNING') as cm:
            content = self.render(method='MP2', basis='cc-pVTZ')
        self.assertIn('\nrmp2;\n', content)
        self.assertNotIn('ump2', content)
        substitutions = [record for record in cm.output if 'Molpro has no' in record]
        self.assertEqual(len(substitutions), 1)
        self.assertIn('ump2', substitutions[0])
        self.assertIn('rmp2', substitutions[0])

    def test_open_shell_mp2_f12_is_written_as_rmp2_f12(self):
        """Test that open-shell MP2-F12 is written as Molpro's RMP2-F12 command"""
        with self.assertLogs('arc', level='WARNING') as cm:
            content = self.render(method='MP2-F12')
        self.assertIn('\nrmp2-f12;\n', content)
        self.assertNotIn('ump2-f12', content)
        substitutions = [record for record in cm.output if 'Molpro has no' in record]
        self.assertEqual(len(substitutions), 1)
        self.assertIn('ump2-f12', substitutions[0])
        self.assertIn('rmp2-f12', substitutions[0])

    def test_open_shell_df_mp2_f12_is_written_as_df_rmp2_f12(self):
        """Test that open-shell DF-MP2-F12 is written as Molpro's DF-RMP2-F12 command"""
        with self.assertLogs('arc', level='WARNING') as cm:
            content = self.render(method='DF-MP2-F12')
        self.assertIn('\ndf-rmp2-f12;\n', content)
        self.assertNotIn('udf-mp2-f12', content)
        substitutions = [record for record in cm.output if 'Molpro has no' in record]
        self.assertEqual(len(substitutions), 1)
        self.assertIn('udf-mp2-f12', substitutions[0])
        self.assertIn('df-rmp2-f12', substitutions[0])

    def test_open_shell_casscf_is_written_without_a_prefix(self):
        """Test that open-shell CASSCF is written as Molpro's CASSCF command"""
        with self.assertLogs('arc', level='WARNING') as cm:
            content = self.render(method='CASSCF', basis='aug-cc-pVTZ')
        self.assertIn('\ncasscf;\n', content)
        self.assertNotIn('ucasscf', content)
        substitutions = [record for record in cm.output if 'Molpro has no' in record]
        self.assertEqual(len(substitutions), 1)
        self.assertIn('ucasscf', substitutions[0])

    def test_open_shell_f12c_methods_are_refused(self):
        """Test that methods Molpro has no open-shell implementation of raise NotImplementedError"""
        for method in ['CCSD(T)-F12c', 'CCSD-F12c', 'DF-CCSD(T)-F12c', 'MP2-F12c']:
            with self.assertRaises(NotImplementedError):
                self.render(method=method)

    def test_unrecognized_open_shell_methods_keep_the_u_prefix(self):
        """Test that a method with no entry in the open-shell table keeps the u prefix"""
        content = self.render(method='DCSD', basis='cc-pVTZ')
        self.assertIn('\nudcsd;\n', content)

    def test_closed_shell_methods_are_not_modified(self):
        """Test that the method of a closed-shell species is written as requested"""
        for method in ['CCSD(T)-F12', 'MP2', 'MP2-F12', 'DF-MP2-F12', 'CASSCF', 'CCSD(T)-F12c', 'CCSD-F12c', 'DCSD']:
            content = self.render(method=method, multiplicity=1)
            self.assertIn(f'\n{method.lower()};\n', content)

    def test_multireference_methods_are_not_prefixed(self):
        """Test that the multireference branch is unaffected by the open-shell method decision"""
        content = self.render(method='MRCI-F12', basis='aug-cc-pVTZ-F12')
        self.assertIn('{mrci-f12;\n', content)
        self.assertNotIn('umrci', content)

        content = self.render(method='MP2_CASSCF_RS2C', basis='aug-cc-pVTZ')
        self.assertIn('{mp2;\n', content)
        self.assertIn('{rs2c;\n', content)
        self.assertNotIn('ump2', content)

    def test_multireference_methods_do_not_reach_the_open_shell_table(self):
        """Test that a multireference method is neither substituted nor refused by the open-shell table"""
        content = self.render(method='MRCI-F12c', basis='aug-cc-pVTZ-F12')
        self.assertIn('{mrci-f12;\n', content)


SHIFT_REMEDIES = MolproRemedies(shift_closed=-1.0, shift_open=-0.5)
LEGACY_SHIFT = 'shift,-1.0,-0.5;'


class TestMolproAdapterRemedies(unittest.TestCase):
    """
    Contains unit tests for the rendering of troubleshooting remedies by the MolproAdapter class.
    """

    def make_job(self, args=None, method='CCSD(T)', basis='cc-pVTZ', job_type='sp', multiplicity=3, **level_kwargs):
        """
        Make a Molpro job of one oxygen atom in its own scratch directory.
        """
        project_directory = tempfile.mkdtemp(prefix='arc_test_molpro_remedies_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        return MolproAdapter(execution_type='queue',
                             job_type=job_type,
                             level=Level(method=method, basis=basis, **level_kwargs),
                             project='test',
                             project_directory=project_directory,
                             species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=multiplicity)],
                             testing=True,
                             args=args,
                             )

    @staticmethod
    def render(job: MolproAdapter) -> str:
        """
        Write the input file of a job and read it back.
        """
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return f.read()

    def test_the_shift_is_rendered_after_the_hf_directive(self):
        """Test that the level shift is a directive of the Hartree-Fock block and nothing else changes"""
        plain = self.render(self.make_job())
        shifted = self.render(self.make_job(args={'trsh': SHIFT_REMEDIES.as_trsh_keyword()}))
        self.assertIn('\n{hf;\n maxit,999;', plain)
        self.assertIn('\n{hf;shift,-1.0,-0.5;\n maxit,999;\n wf,spin=2,charge=0;\n}\n', shifted)
        self.assertEqual(shifted.replace('shift,-1.0,-0.5;', ''), plain)

    def test_the_basis_of_the_level_is_always_written(self):
        """Test that no remedy changes the basis set of the job, in particular a key named vdz of the trsh argument,
        which switched the basis to cc-pVDZ"""
        for args in (None, {'trsh': SHIFT_REMEDIES.as_trsh_keyword()}, {'trsh': {'vdz': True}},
                     {'trsh': {'vdz': True, 'shift': LEGACY_SHIFT}}, {'trsh': {'trsh': 'vdz'}},
                     {'trsh': {'trsh': 'vdz'}, 'shift': LEGACY_SHIFT}):
            with self.subTest(args=args):
                content = self.render(self.make_job(args=copy.deepcopy(args)))
                self.assertIn('\nbasis=cc-pvtz\n', content)
                self.assertNotIn('vdz', content.lower())

    def test_the_legacy_shift_renders_the_input_of_the_structured_form(self):
        """Test that the shift the scheduler wrote under args['shift'] renders as the structured remedy does"""
        legacy = self.render(self.make_job(args={'shift': LEGACY_SHIFT}))
        structured = self.render(self.make_job(args={'trsh': SHIFT_REMEDIES.as_trsh_keyword()}))
        self.assertEqual(legacy, structured)
        self.assertIn('{hf;shift,-1.0,-0.5;', legacy)

    def test_a_legacy_basis_request_is_ignored_with_a_warning(self):
        """Test that the legacy vdz text is dropped with one warning, alone and next to a shift"""
        plain = self.render(self.make_job())
        with self.assertLogs('arc', level='WARNING') as logs:
            vdz = upgrade_legacy_molpro_trsh_args({'trsh': 'vdz'}, None)
        self.assertEqual(vdz, MolproRemedies())
        self.assertEqual(len(logs.records), 1)
        self.assertIn('vdz', logs.records[0].getMessage())
        self.assertEqual(self.render(self.make_job(args={'trsh': {'trsh': 'vdz'}})), plain)
        both = self.render(self.make_job(args={'trsh': {'trsh': 'vdz'}, 'shift': LEGACY_SHIFT}))
        self.assertEqual(both, self.render(self.make_job(args={'trsh': SHIFT_REMEDIES.as_trsh_keyword()})))

    def test_the_legacy_upgrade_reads_the_shift(self):
        """Test the shift read from the text, and the texts that are dropped"""
        self.assertEqual(upgrade_legacy_molpro_trsh_args(dict(), LEGACY_SHIFT), SHIFT_REMEDIES)
        self.assertEqual(upgrade_legacy_molpro_trsh_args(dict(), 'SHIFT , -2 , -1'),
                         MolproRemedies(shift_closed=-2.0, shift_open=-1.0))
        self.assertEqual(upgrade_legacy_molpro_trsh_args(dict(), None), MolproRemedies())
        self.assertEqual(upgrade_legacy_molpro_trsh_args(dict(), ''), MolproRemedies())
        for text in ('shift,-1.0;', 'shift,a,b;', 'level shift'):
            with self.assertLogs('arc', level='WARNING') as logs:
                self.assertEqual(upgrade_legacy_molpro_trsh_args(dict(), text), MolproRemedies())
            self.assertEqual(len(logs.records), 1)

    def test_the_legacy_upgrade_does_not_modify_its_arguments(self):
        """Test that the arguments are the same before and after the upgrade"""
        trsh_args = {'trsh': 'vdz', 'server': 'server1'}
        before = copy.deepcopy(trsh_args)
        upgrade_legacy_molpro_trsh_args(trsh_args, LEGACY_SHIFT)
        self.assertEqual(trsh_args, before)

    def test_the_structured_form_wins_over_the_legacy_shift(self):
        """Test that a stray legacy shift is ignored when structured remedies are present"""
        job = self.make_job(args={'trsh': MolproRemedies().as_trsh_keyword(), 'shift': LEGACY_SHIFT})
        self.assertEqual(self.render(job), self.render(self.make_job()))

    def test_writing_the_input_does_not_modify_the_arguments(self):
        """Test that the job arguments are the same before and after writing the input, structured and legacy"""
        for args in ({'trsh': SHIFT_REMEDIES.as_trsh_keyword()}, {'trsh': {'trsh': 'vdz'}, 'shift': LEGACY_SHIFT}):
            job = self.make_job(args=args)
            before = copy.deepcopy(job.args)
            self.render(job)
            self.assertEqual(job.args, before)

    def test_a_shift_with_every_level_of_theory(self):
        """Test that the shift is written for every method and job type, and only inside the Hartree-Fock block"""
        for method, job_type, multiplicity in [('ccsd(t)', 'opt', 1), ('ccsd(t)', 'freq', 1), ('ccsd(t)', 'optfreq', 3),
                                               ('mrci', 'sp', 3), ('mp2_casscf_mrci-f12', 'sp', 3),
                                               ('mp2', 'conf_opt', 1)]:
            with self.subTest(method=method, job_type=job_type):
                args = {'trsh': SHIFT_REMEDIES.as_trsh_keyword()}
                shifted = self.render(self.make_job(args=args, method=method, job_type=job_type,
                                                    multiplicity=multiplicity))
                plain = self.render(self.make_job(method=method, job_type=job_type, multiplicity=multiplicity))
                self.assertEqual(shifted.count('shift,-1.0,-0.5;'), 1)
                self.assertEqual(shifted.replace('{hf;shift,-1.0,-0.5;', '{hf;'), plain)

    def test_an_f12_job_keeps_its_auxiliary_and_cabs_basis_sets(self):
        """Test that the auxiliary and complementary basis sets are written as for a job without remedies"""
        kwargs = dict(method='ccsd(t)-f12', basis='cc-pvtz-f12', auxiliary_basis='cc-pvtz-f12/mp2fit',
                      cabs='cc-pvtz-f12/optri')
        plain = self.render(self.make_job(**kwargs))
        shifted = self.render(self.make_job(args={'trsh': SHIFT_REMEDIES.as_trsh_keyword()}, **kwargs))
        self.assertIn('cc-pvtz-f12/optri', shifted)
        self.assertEqual(shifted.replace('{hf;shift,-1.0,-0.5;', '{hf;'), plain)

    def test_remedies_survive_a_restart_round_trip(self):
        """Test that a job saved to a YAML file and rebuilt by job_factory writes the same input"""
        directory = tempfile.mkdtemp(prefix='arc_test_molpro_restart_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        job = self.make_job(args={'trsh': SHIFT_REMEDIES.as_trsh_keyword()})
        original = self.render(job)
        self.assertIn('{hf;shift,-1.0,-0.5;', original)
        path = os.path.join(directory, 'restart.yml')
        save_yaml_file(path, job.as_dict())
        restored = read_yaml_file(path)
        self.assertEqual(restored['args']['trsh'], job.args['trsh'])
        restored['species'] = job.species
        for key in ('species_labels', 'reaction_indices', 'restricted_used', 'input_options'):
            restored.pop(key, None)
        restored['reactions'] = None
        self.assertEqual(self.render(job_factory(**restored)), original)

    def test_the_remedies_of_another_software_raise(self):
        """Test that remedies tagged with another software are an error and are never translated"""
        with self.assertRaisesRegex(ValueError, 'tagged with software "molpro"'):
            self.make_job(args={'trsh': {REMEDIES_KEY: {'software': 'qchem', 'max_scf_cycles': 250}}})

    def test_a_basis_remedy_is_an_error(self):
        """Test that a basis remedy, which Molpro does not have, is an error"""
        with self.assertRaisesRegex(ValueError, 'Unknown Molpro remedies'):
            self.make_job(args={'trsh': {REMEDIES_KEY: {'software': 'molpro', 'basis': 'cc-pVDZ'}}})

    def test_no_ignore_error_directive_is_written(self):
        """Test that a failure keyword that names IGNORE_ERROR leaves no trace in the input of any job type, which
        raised a NameError for the job types that do not write an optimization"""
        for job_type in ('sp', 'freq', 'opt', 'optfreq', 'conf_opt'):
            for args in ({'trsh': {'IGNORE_ERROR in the ORBITAL directive': True}},
                         {'trsh': {'trsh': 'IGNORE_ERROR in the ORBITAL directive'}}):
                with self.subTest(job_type=job_type, args=args):
                    self.assertNotIn('IGNORE_ERROR', self.render(self.make_job(args=copy.deepcopy(args),
                                                                               job_type=job_type)).upper())

    def test_the_ladder_renders_through_the_adapter(self):
        """Test that the structured remedies a troubleshooting pass returns render in the next input"""
        context = TrshContext(label='spc1', level_of_theory=Level(method='ccsd(t)', basis='cc-pvtz'),
                              server='server1', job_status={'keywords': ['HFUnconverged'], 'error': ''},
                              job_type='sp', software='molpro', fine=False, memory_gb=16, num_heavy_atoms=1,
                              cpu_cores=8, ess_trsh_methods=list())
        result = MolproTroubleshooter(context).troubleshoot()
        self.assertIn('{hf;shift,-1.0,-0.5;', self.render(self.make_job(args={'trsh': result.trsh_keyword})))


MEMORY_SERVER = 'server1'
MEMORY_SERVER_NODE_GB = 64.0


class TestMolproAdapterMemoryAndOptions(unittest.TestCase):
    """
    Contains unit tests for the memory per process and the options that the remedies add to the Molpro input.
    """

    def setUp(self):
        patcher = unittest.mock.patch.dict(settings['servers'][MEMORY_SERVER],
                                           {'memory': MEMORY_SERVER_NODE_GB, 'cpus': 64})
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def remove_node_memory() -> None:
        """
        Remove the node memory of the server for the rest of the test.
        """
        settings['servers'][MEMORY_SERVER].pop('memory')

    def make_job(self, args=None, job_memory_gb=14.0, cpu_cores=8, job_type='sp', is_ts=False, server=MEMORY_SERVER,
                 method='CCSD(T)', basis='cc-pVTZ', multiplicity=3) -> MolproAdapter:
        """
        Make a Molpro job of one oxygen atom in its own scratch directory, on a server with a defined node memory.
        """
        project_directory = tempfile.mkdtemp(prefix='arc_test_molpro_memory_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        species = ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=multiplicity, is_ts=is_ts)
        return MolproAdapter(execution_type='queue',
                             job_type=job_type,
                             level=Level(method=method, basis=basis),
                             project='test',
                             project_directory=project_directory,
                             species=[species],
                             testing=True,
                             args=args,
                             job_memory_gb=job_memory_gb,
                             cpu_cores=cpu_cores,
                             server=server,
                             )

    @staticmethod
    def render(job: MolproAdapter) -> str:
        """
        Write the input file of a job and read it back.
        """
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            return f.read()

    def test_the_memory_is_per_process_after_the_overhead(self):
        """Test the memory of the job of the real Molpro 2026.1 output: 42 GB on 12 processes"""
        job = self.make_job(job_memory_gb=42, cpu_cores=12)
        self.assertEqual(job.input_file_memory, 169)
        self.assertEqual(job.job_memory_gb, 42)
        self.assertEqual(job.cpu_cores, 12)
        self.assertIn('\nmemory,169,m;\n', self.render(job))
        self.assertNotIn('Total', self.render(job))

    def test_the_memory_in_the_input_matches_the_job_memory_it_was_derived_from(self):
        """Test that all processes fit in the job memory, and one more word per process would not"""
        for memory_gb, cores in ((42, 12), (48, 4), (30, 8)):
            with self.subTest(memory_gb=memory_gb, cores=cores):
                job = self.make_job(job_memory_gb=memory_gb, cpu_cores=cores)
                self.assertEqual(job.input_file_memory, molpro_stack_mw_per_process(memory_gb, cores))
                self.assertLessEqual(molpro_job_memory_gb(job.input_file_memory, cores), memory_gb)

    def test_the_job_memory_is_never_raised_when_the_processes_need_more_than_it(self):
        """Test that the processes are reduced until the minimum stack per process fits in the requested memory"""
        job = self.make_job(job_memory_gb=14, cpu_cores=8)
        self.assertEqual(job.cpu_cores, molpro_max_processes(14, MOLPRO_MIN_STACK_MW))
        self.assertEqual(job.cpu_cores, 4)
        self.assertEqual(job.input_file_memory, molpro_stack_mw_per_process(14, 4))
        self.assertGreaterEqual(job.input_file_memory, MOLPRO_MIN_STACK_MW)
        self.assertEqual(job.job_memory_gb, 14)
        self.assertEqual(job.submit_script_memory, submit_script_memory_mib(14))
        self.assertLessEqual(molpro_job_memory_gb(job.input_file_memory, job.cpu_cores), 14)

    def test_a_job_memory_below_one_minimum_process_is_raised_to_what_one_process_needs(self):
        """Test that, below the memory that holds the minimum stack for one process, the input has the minimum
        stack on one process and the job memory is raised, with a warning, to exactly what that process needs"""
        needed = molpro_job_memory_gb(MOLPRO_MIN_STACK_MW, 1)
        for memory_gb in (1, 2, 2.9):
            with self.subTest(memory_gb=memory_gb):
                with self.assertLogs('arc', level='WARNING') as logs:
                    job = self.make_job(job_memory_gb=memory_gb, cpu_cores=8)
                self.assertEqual(job.cpu_cores, 1)
                self.assertEqual(job.input_file_memory, MOLPRO_MIN_STACK_MW)
                self.assertGreaterEqual(job.job_memory_gb, needed)
                self.assertLess(job.job_memory_gb, needed + 0.01 + 1e-9)
                self.assertEqual(job.submit_script_memory, submit_script_memory_mib(job.job_memory_gb))
                self.assertIn('\nmemory,100,m;\n', self.render(job))
                self.assertIn(f'Raising it to {job.job_memory_gb:.2f} GB',
                              ' '.join(record.getMessage() for record in logs.records))
        job = self.make_job(job_memory_gb=3.0, cpu_cores=8)
        self.assertEqual((job.cpu_cores, job.job_memory_gb), (1, 3.0))
        self.assertEqual(job.input_file_memory, molpro_stack_mw_per_process(3.0, 1))

    def test_the_first_submission_does_not_exceed_the_requested_memory_on_any_server(self):
        """Test that the number of processes decides, not the node memory of the server"""
        job = self.make_job(job_memory_gb=14, cpu_cores=48)
        self.assertEqual(job.job_memory_gb, 14)
        self.assertEqual(job.cpu_cores, 4)
        self.remove_node_memory()
        job = self.make_job(job_memory_gb=14, cpu_cores=48)
        self.assertEqual(job.job_memory_gb, 14)
        self.assertEqual(job.cpu_cores, 4)
        job = self.make_job(job_memory_gb=14, cpu_cores=48, server=None)
        self.assertEqual(job.job_memory_gb, 14)
        self.assertEqual(job.cpu_cores, 4)

    def test_setting_the_memory_again_changes_nothing(self):
        """Test that the memory of a job is stable"""
        job = self.make_job(job_memory_gb=14, cpu_cores=8)
        before = (job.input_file_memory, job.job_memory_gb, job.cpu_cores, job.submit_script_memory)
        job.set_input_file_memory()
        self.assertEqual((job.input_file_memory, job.job_memory_gb, job.cpu_cores, job.submit_script_memory), before)

    def test_the_memory_remedy_sets_the_stack_per_process(self):
        """Test that a stack of the remedy that the job memory cannot hold on every process reduces the processes"""
        remedies = MolproRemedies(memory_mw_per_process=1200)
        job = self.make_job(args={'trsh': remedies.as_trsh_keyword()}, job_memory_gb=48, cpu_cores=8)
        self.assertEqual(job.cpu_cores, molpro_max_processes(48, 1200))
        self.assertEqual(job.cpu_cores, 4)
        self.assertEqual(job.input_file_memory, molpro_stack_mw_per_process(48, 4))
        self.assertGreaterEqual(job.input_file_memory, 1200)
        self.assertEqual(job.job_memory_gb, 48)
        self.assertIn(f'\nmemory,{job.input_file_memory},m;\n', self.render(job))
        remedies = MolproRemedies(memory_mw_per_process=400)
        job = self.make_job(args={'trsh': remedies.as_trsh_keyword()}, job_memory_gb=24, cpu_cores=8)
        self.assertEqual(job.cpu_cores, 4)
        self.assertGreaterEqual(job.input_file_memory, 400)
        self.assertEqual(job.job_memory_gb, 24)

    def test_a_remedy_below_what_the_job_memory_allows_does_not_lower_the_stack(self):
        """Test that the stack is what the job memory allows, if that is more than the remedy"""
        remedies = MolproRemedies(memory_mw_per_process=100)
        job = self.make_job(args={'trsh': remedies.as_trsh_keyword()}, job_memory_gb=42, cpu_cores=12)
        self.assertEqual(job.input_file_memory, 169)
        self.assertEqual(job.cpu_cores, 12)

    def test_a_job_memory_that_cannot_hold_one_process_gets_the_stack_that_fits(self):
        """Test that one process gets what the job memory allows, with a warning, if the remedy cannot be held"""
        remedies = MolproRemedies(memory_mw_per_process=9000)
        with self.assertLogs('arc', level='WARNING') as logs:
            job = self.make_job(args={'trsh': remedies.as_trsh_keyword()}, job_memory_gb=32, cpu_cores=8)
        self.assertEqual(job.cpu_cores, 1)
        self.assertEqual(job.input_file_memory, molpro_stack_mw_per_process(32, 1))
        self.assertLess(job.input_file_memory, 9000)
        self.assertEqual(job.job_memory_gb, 32)
        messages = ' '.join(record.getMessage() for record in logs.records)
        self.assertIn('does not allow 9000 MW per process on 8 processes', messages)

    def test_the_hf_options_precede_the_shift(self):
        """Test the options of the Hartree-Fock command of each rung of the ladder"""
        shift = dict(shift_closed=-1.0, shift_open=-0.5)
        cases = [(MolproRemedies(**shift), '{hf;shift,-1.0,-0.5;\n'),
                 (MolproRemedies(hf_so_sci=True), '{hf,so-sci;\n'),
                 (MolproRemedies(**shift, hf_maxdis=30, hf_iptyp='DIIS', hf_nitord=20),
                  "{hf,maxdis=30,iptyp='DIIS',nitord=20;shift,-1.0,-0.5;\n"),
                 (MolproRemedies(**shift, hf_maxdis=10, hf_iptyp='KAIN', hf_nitord=10),
                  "{hf,maxdis=10,iptyp='KAIN',nitord=10;shift,-1.0,-0.5;\n")]
        for remedies, expected in cases:
            with self.subTest(expected=expected):
                content = self.render(self.make_job(args={'trsh': remedies.as_trsh_keyword()}))
                maxit = 40 if remedies.hf_so_sci else 999
                self.assertIn(f'\n{expected} maxit,{maxit};\n', content)

    def test_the_dft_functional_is_a_kohn_sham_command(self):
        """Test that a DFT method is written as rks or uks with the functional, not as a bare command"""
        closed = self.render(self.make_job(method='b3lyp', basis='cc-pVTZ', multiplicity=1))
        self.assertIn('\n{rks,b3lyp;maxit,999;}\n', closed)
        self.assertNotIn('\nb3lyp;', closed)
        opened = self.render(self.make_job(method='b3lyp', basis='cc-pVTZ', multiplicity=3))
        self.assertIn('\n{uks,b3lyp;maxit,999;}\n', opened)
        self.assertNotIn('ub3lyp', opened)

    def test_the_hartree_fock_remedies_render_in_the_kohn_sham_command(self):
        """Test that the shift and the DIIS options reach the Kohn-Sham command with the iteration limit of the
        Hartree-Fock program, and SO-SCI does not"""
        shift = dict(shift_closed=-1.0, shift_open=-0.5)
        cases = [(MolproRemedies(**shift), '\n{rks,b3lyp;maxit,999;shift,-1.0,-0.5;}\n'),
                 (MolproRemedies(hf_so_sci=True), '\n{rks,b3lyp;maxit,999;}\n'),
                 (MolproRemedies(**shift, hf_maxdis=30, hf_iptyp='DIIS', hf_nitord=20),
                  "\n{rks,b3lyp,maxdis=30,iptyp='DIIS',nitord=20;maxit,999;shift,-1.0,-0.5;}\n"),
                 (MolproRemedies(**shift, hf_maxdis=10, hf_iptyp='KAIN', hf_nitord=10),
                  "\n{rks,b3lyp,maxdis=10,iptyp='KAIN',nitord=10;maxit,999;shift,-1.0,-0.5;}\n")]
        for remedies, expected in cases:
            with self.subTest(expected=expected):
                content = self.render(self.make_job(args={'trsh': remedies.as_trsh_keyword()}, method='b3lyp',
                                                    multiplicity=1))
                self.assertIn(expected, content)
                self.assertNotIn('so-sci', content.split('rks,b3lyp')[1])

    def test_the_numerical_hessian_option_is_a_keyword_of_the_optimization(self):
        """Test that numhess is written for the optimization and nowhere else"""
        remedies = MolproRemedies(optg_numhess=5)
        content = self.render(self.make_job(args={'trsh': remedies.as_trsh_keyword()}, job_type='opt', method='MP2',
                                            multiplicity=1))
        self.assertIn("\noptg, numhess=5, savexyz='geometry.xyz'\n", content)
        single_point = self.make_job(args={'trsh': remedies.as_trsh_keyword()}, job_type='sp')
        self.assertNotIn('numhess', self.render(single_point))
        self.assertNotIn('numhess', self.render(self.make_job(job_type='opt', method='MP2', multiplicity=1)))

    def test_only_the_mcscf_program_is_capped_at_40_iterations(self):
        """Test that MULTI is given the documented maximum of 40 iterations and MRCI the default 999"""
        content = self.render(self.make_job(method='MRCI', basis='aug-cc-pvtz-f12'))
        self.assertIn('{casscf;\n maxiter,40;\n', content)
        self.assertIn('{mrci;\n maxit,999;\n', content)

    def test_the_remedies_survive_a_restart_round_trip_with_the_memory(self):
        """Test that a job with every remedy, saved and rebuilt, writes the same input"""
        directory = tempfile.mkdtemp(prefix='arc_test_molpro_memory_restart_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        remedies = MolproRemedies(shift_closed=-1.0, shift_open=-0.5, hf_maxdis=30, hf_iptyp='DIIS', hf_nitord=20,
                                  memory_mw_per_process=400)
        job = self.make_job(args={'trsh': remedies.as_trsh_keyword()}, job_memory_gb=42, cpu_cores=8)
        original = self.render(job)
        path = os.path.join(directory, 'restart.yml')
        save_yaml_file(path, job.as_dict())
        restored = read_yaml_file(path)
        restored['species'] = job.species
        for key in ('species_labels', 'reaction_indices', 'restricted_used', 'input_options'):
            restored.pop(key, None)
        restored['reactions'] = None
        self.assertEqual(self.render(job_factory(**restored)), original)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
