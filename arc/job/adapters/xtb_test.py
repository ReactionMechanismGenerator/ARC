#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapters.xtb module
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rdkit import Chem

from arc.common import (ARC_TESTING_PATH, almost_equal_coords, get_angle_in_180_range, read_yaml_file,
                        signed_angular_diff)
from arc.exceptions import InputError
from arc.job.adapters.xtb_adapter import xTBAdapter
from arc.level import Level
from arc.output import write_output_yml
from arc.parser.parser import parse_e_elect, parse_frequencies, parse_geometry
from arc.settings.settings import input_filenames, output_filenames
from arc.species import ARCSpecies
from arc.species.converter import modify_coords, str_to_xyz
from arc.species.vectors import calculate_dihedral_angle

C3H7_TS_XYZ = """C       -1.317288   -0.260819   -0.032638
C       -0.041481    0.531329    0.023478
C        1.279070   -0.197051   -0.023973
H       -2.209628    0.216416   -0.384249
H       -1.256224   -1.330754   -0.054542
H       -0.820484    0.291169    1.063154
H       -0.088157    1.550626   -0.307983
H        2.089909    0.431147    0.325728
H        1.509031   -0.512144   -1.040023
H        1.253745   -1.087218    0.596715"""


def sella_env_python_or_skip(test: unittest.TestCase) -> str:
    """
    Return the python of the ``sella_env`` that sits next to this environment, with xtb importable.

    CI installs ``sella_env`` with xtb, so there a missing environment fails the test; elsewhere it skips it.

    Args:
        test (unittest.TestCase): The calling test, failed or skipped when the environment or xtb is missing.

    Returns:
        str: The path of the ``sella_env`` python.
    """
    missing = test.fail if os.environ.get('CI', '').strip().lower() not in ('', '0', 'false', 'no') else test.skipTest
    sella_python = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(sys.executable))),
                                'sella_env', 'bin', 'python')
    if not os.path.isfile(sella_python):
        missing(f'sella_env is not installed at {sella_python}')
    if subprocess.run([sella_python, '-c', 'import xtb.ase.calculator'], capture_output=True).returncode:
        missing('xtb cannot be imported in sella_env')
    return sella_python


class TestxTBAdapter(unittest.TestCase):
    """
    Contains unit tests for the xTB class.
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.scratch_dir = tempfile.mkdtemp(prefix='arc_test_xtb_')
        cls.addClassCleanup(shutil.rmtree, cls.scratch_dir, ignore_errors=True)
        cls.job_1 = xTBAdapter(execution_type='queue',
                               job_type='sp',
                               project='test_1',
                               level=Level(method='gfn1', args={'keyword': {'parallel': 'no'}}),
                               project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_1'),
                               species=[ARCSpecies(label='spc1', xyz=['O 0 0 1'], multiplicity=3)],
                               testing=True,
                               )
        cls.job_2 = xTBAdapter(execution_type='queue',
                               job_type='opt',
                               project='test_2',
                               fine=True,
                               project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_2'),
                               species=[ARCSpecies(label='spc2', smiles='CC[O]')],
                               testing=True,
                               )
        cls.job_3 = xTBAdapter(execution_type='queue',
                               job_type='scan',
                               project='test_3',
                               torsions=[[0, 1, 2, 3]],
                               project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_3'),
                               species=[ARCSpecies(label='spc1', xyz="""O       1.09412318   -0.31048292    0.52221323
N      -0.00341051    0.01666411    0.06406731
O      -0.88296129   -0.72127547   -0.38686359
H      -0.20775137    1.01509427    0.05730382""")],
                               testing=True,
                               )
        cls.job_4 = xTBAdapter(execution_type='incore',
                               job_type='scan',
                               constraints=[([1, 2], 1.0), ([1, 2, 3], 75.0), ([1, 2, 3, 4], 270.0)],
                               torsions=[[5, 6, 1, 4]],
                               project='test_4',
                               fine=True,
                               project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_4'),
                               species=[ARCSpecies(label='EtOH', smiles='CCO')],
                               testing=True,
                               )
        cls.job_5 = xTBAdapter(execution_type='incore',
                               job_type='sp',
                               project='test_5',
                               project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_5'),
                               species=[ARCSpecies(label='NCC', smiles='NCC')]
                               )
        cls.job_6 = xTBAdapter(execution_type='incore',
                               job_type='freq',
                               project='test_6',
                               project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_6'),
                               species=[ARCSpecies(label='HO2', smiles='O[O]')]
                               )
        cls.job_7 = xTBAdapter(execution_type='queue',
                               job_type='opt',
                               project='test_7',
                               fine=True,
                               project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_7'),
                               species=[ARCSpecies(label='spc7', xyz='O 0 0 1', multiplicity=3)],
                               testing=True,
                               )
        spc_8 = ARCSpecies(label='MeOH', smiles='CO')
        spc_8.determine_rotors()
        cls.job_8 = xTBAdapter(job_type='scan',
                               level=Level(method='xtb'),
                               project='test_8',
                               project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_8'),
                               species=[spc_8],
                               rotor_index=0,
                               )
        cls.job_9 = xTBAdapter(execution_type='queue',
                               job_type='opt',
                               project='test_9',
                               level=Level(method='xtb', solvent='water', solvation_method="alpb"),
                               project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_9'),
                               species=[ARCSpecies(label='spc2', smiles='CC[O]')],
                               )
        cls.job_10 = xTBAdapter(execution_type='incore',
                                job_type='opt',
                                project='test_10',
                                level=Level(method='gfn2'),
                                project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_10'),
                                species=[ARCSpecies(label='TS', is_ts=True,
                                                    xyz="""C       -1.317288   -0.260819   -0.032638
                                                           C       -0.041481    0.531329    0.023478
                                                           C        1.279070   -0.197051   -0.023973
                                                           H       -2.209628    0.216416   -0.384249
                                                           H       -1.256224   -1.330754   -0.054542
                                                           H       -0.820484    0.291169    1.063154
                                                           H       -0.088157    1.550626   -0.307983
                                                           H        2.089909    0.431147    0.325728
                                                           H        1.509031   -0.512144   -1.040023
                                                           H        1.253745   -1.087218    0.596715""",
                                                    )],
                                )
        cls.ts_xyz = {'symbols': ('C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H'),
                      'isotopes': (12, 12, 12, 1, 1, 1, 1, 1, 1, 1),
                      'coords': ((-1.3345338960229, -0.2632523445749516, 0.03188606176448177),
                                 (-0.03589479579707156, 0.527632973819735, 0.04434529405302345),
                                 (1.2724590810435725, -0.19277067064013267, -0.025392450763076224),
                                 (-2.20104215102263, 0.18852992959406212, -0.4131838945600057),
                                 (-1.2676136848652564, -1.3347550453784343, 0.008605864856721757),
                                 (-0.8016438599302824, 0.3367173257930604, 1.0387122280763188),
                                 (-0.07474178000782485, 1.5210510840466809, -0.3750121755693191),
                                 (2.0764264425482923, 0.4046067573717955, 0.4055127476238458),
                                 (1.5460137858952223, -0.4172197395570762, -1.0619193027555185),
                                 (1.219063858158878, -1.1378392704747389, 0.512112627273528))}
        cls.job_11 = xTBAdapter(execution_type='incore',
                                job_type='freq',
                                project='test_11',
                                level=Level(method='gfn2'),
                                project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_11'),
                                species=[ARCSpecies(label='TS', is_ts=True, xyz=cls.ts_xyz)],
                                )
        cls.job_12 = xTBAdapter(execution_type='incore',
                                job_type='freq',
                                project='test_12',
                                level=Level(method='gfn2'),
                                project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_12'),
                                species=[ARCSpecies(label='H2', smiles='[H][H]')],
                                )

    def test_write_input_file(self):
        """Test writing Gaussian input files"""
        self.job_1.write_input_file()
        with open(os.path.join(self.job_1.local_path, input_filenames[self.job_1.job_adapter]), 'r') as f:
            content_1 = f.read()
        job_1_expected_input_file = 'mol.sdf --gfn1 --uhf 2 --chrg 0 > output.out\n'
        self.assertEqual(content_1.split('xtb ')[1], job_1_expected_input_file)

        self.job_7.write_input_file()
        with open(os.path.join(self.job_2.local_path, input_filenames[self.job_2.job_adapter]), 'r') as f:
            content_7 = f.read()
        job_7_expected_input_file = 'mol.sdf --opt vtight --gfn2 --parallel --uhf 1 --chrg 0 > output.out\n'
        self.assertEqual(content_7.split('xtb ')[1], job_7_expected_input_file)

        self.job_3.write_input_file()
        with open(os.path.join(self.job_3.local_path, input_filenames[self.job_3.job_adapter]), 'r') as f:
            content_3 = f.read()
        job_3_expected_input_file = 'mol.sdf --opt tight --gfn2 --input input.in --parallel --uhf 0 --chrg 0 > output.out\n'
        self.assertEqual(content_3.split('xtb ')[1], job_3_expected_input_file)
        with open(os.path.join(self.job_3.local_path, 'input.in'), 'r') as f:
            content_3_in = f.read()
        job_3_expected_input_file_in = """$constrain
   force constant=0.05
$scan
   dihedral: 1, 2, 3, 4, 179; 179, 539.0, 45
$end"""
        self.assertEqual(content_3_in, job_3_expected_input_file_in)

        self.job_8.write_input_file()
        with open(os.path.join(self.job_8.local_path, input_filenames[self.job_8.job_adapter]), 'r') as f:
            content_8 = f.read()
        job_8_expected_input_file = 'mol.sdf --opt tight --gfn2 --input input.in --parallel --uhf 0 --chrg 0 > output.out\n'
        self.assertEqual(content_8.split('xtb ')[1], job_8_expected_input_file)
        with open(os.path.join(self.job_8.local_path, 'input.in'), 'r') as f:
            content_8_in = f.read()
        job_8_expected_input_file_in = """$constrain
   force constant=0.05
$scan
   dihedral: 3, 1, 2, 6, 299; 299, 659.0, 45
$end"""
        self.assertEqual(content_8_in, job_8_expected_input_file_in)

        self.job_9.write_input_file()
        with open(os.path.join(self.job_9.local_path, input_filenames[self.job_9.job_adapter]), 'r') as f:
            content_9 = f.read()
        job_9_expected_input_file = 'mol.sdf --opt tight --gfn2 --alpb water --parallel --uhf 1 --chrg 0 > output.out\n'
        self.assertEqual(content_9.split('xtb ')[1], job_9_expected_input_file)

    def test_add_constraints_to_block(self):
        """Test the add_constraints_to_block() method."""
        block = self.job_4.add_constraints_to_block()
        self.assertEqual(block, """   distance: 1, 2, 1.0
   angle: 1, 2, 3, 75.0
   dihedral: 1, 2, 3, 4, 270.0
""")

    def test_set_files(self):
        """Test setting files"""
        job_1_files_to_upload = [{'file_name': 'submit.sub',
                                  'local': os.path.join(self.job_1.local_path, 'submit.sub'),
                                  'remote': os.path.join(self.job_1.remote_path, 'submit.sub'),
                                  'source': 'path',
                                  'make_x': False},
                                 {'file_name': 'input.sh',
                                  'local': os.path.join(self.job_1.local_path, input_filenames[self.job_1.job_adapter]),
                                  'remote': os.path.join(self.job_1.remote_path, input_filenames[self.job_1.job_adapter]),
                                  'source': 'path',
                                  'make_x': False},
                                 {'file_name': 'input.in',
                                  'local': os.path.join(self.job_1.local_path, 'input.in'),
                                  'remote': os.path.join(self.job_1.remote_path, 'input.in'),
                                  'make_x': False,
                                  'source': 'path'},
                                 {'file_name': 'mol.sdf',
                                  'local': os.path.join(self.job_1.local_path, 'mol.sdf'),
                                  'remote': os.path.join(self.job_1.remote_path, 'mol.sdf'),
                                  'make_x': False,
                                  'source': 'path'}]
        job_1_files_to_download = [{'file_name': 'output.out',
                                    'local': os.path.join(self.job_1.local_path, output_filenames[self.job_1.job_adapter]),
                                    'remote': os.path.join(self.job_1.remote_path, output_filenames[self.job_1.job_adapter]),
                                    'source': 'path',
                                    'make_x': False},
                                   {'file_name': 'xtbscan.log',
                                    'local': os.path.join(self.job_1.local_path, 'xtbscan.log'),
                                    'remote': os.path.join(self.job_1.remote_path, 'xtbscan.log'),
                                    'make_x': False,
                                    'source': 'path'},
                                   {'file_name': 'g98.out',
                                    'local': os.path.join(self.job_1.local_path, 'g98.out'),
                                    'remote': os.path.join(self.job_1.remote_path, 'g98.out'),
                                    'make_x': False,
                                    'source': 'path'},
                                   {'file_name': 'hessian',
                                    'local': os.path.join(self.job_1.local_path, 'hessian'),
                                    'remote': os.path.join(self.job_1.remote_path, 'hessian'),
                                    'make_x': False,
                                    'source': 'path'}]
        self.assertEqual(self.job_1.files_to_upload, job_1_files_to_upload)
        self.assertEqual(self.job_1.files_to_download, job_1_files_to_download)

    def test_sp(self):
        """Test running a single-point energy calculation using xTB."""
        self.job_5.execute_incore()
        self.assertTrue(os.path.isfile(self.job_5.local_path_to_output_file))
        e_elect = parse_e_elect(self.job_5.local_path_to_output_file)
        self.assertAlmostEqual(e_elect, -28229.8803, places=2)

    def test_opt(self):
        """Test running a geometry optimization calculation using xTB."""
        self.job_2.execute_incore()
        self.assertEqual(parse_geometry(self.job_2.local_path_to_output_file)['symbols'],
                         ('C', 'C', 'O', 'H', 'H', 'H', 'H', 'H'))

    def test_opt_ts(self):
        """Test optimizing a TS using Sella."""
        self.assertIsNone(self.job_10.species[0].final_xyz)
        self.job_10.execute_incore()
        self.assertTrue(almost_equal_coords(self.job_10.species[0].final_xyz, self.ts_xyz))
        self.assertAlmostEqual(self.job_10.species[0].e_elect, -25828.77, places=1)

    def test_opt_ts_reports_opt_final_energy_in_hartree(self):
        """output.yml reports a GFN2 TS's opt energy in Hartree when its geometry file is the Sella runner's output.
        The xtb is real: the stub returns energy 0, the same in every unit, so a unit error would not fail the test."""
        sella_python = sella_env_python_or_skip(self)
        project_directory = os.path.join(self.scratch_dir, 'opt_final_energy')
        job = xTBAdapter(execution_type='incore',
                         job_type='opt',
                         project='opt_final_energy',
                         level=Level(method='gfn2'),
                         project_directory=project_directory,
                         species=[ARCSpecies(label='TS', is_ts=True, xyz=C3H7_TS_XYZ)],
                         )
        fake_sella = os.path.join(ARC_TESTING_PATH, 'xtb_stub', 'fake_sella')
        command = f'PYTHONPATH={fake_sella} OMP_NUM_THREADS=1 {sella_python} sella_runner.py'
        with patch('arc.job.adapters.xtb_adapter.incore_commands', {'sella': [command]}):
            job.opt_ts()
        output_dict = {'TS': {'convergence': True,
                              'paths': {'geo': job.local_path_to_output_file},
                              'job_types': {'opt': True}}}
        write_output_yml(project='opt_final_energy', project_directory=project_directory,
                         species_dict={'TS': job.species[0]}, reactions=[], output_dict=output_dict,
                         opt_level=Level(method='gfn2'), compute_thermo=False)
        report = read_yaml_file(os.path.join(project_directory, 'output', 'output.yml'))
        self.assertAlmostEqual(report['transition_states'][0]['opt_final_energy_hartree'], -9.835984, places=4)

    def run_opt_ts_with_stub(self, label: str, xyz: str, charge: int, multiplicity: int,
                             env: str = '') -> dict:
        """
        Run ``opt_ts`` with the rendered Sella runner, using the xtb and Sella stand-ins.

        Args:
            label (str): The job folder label.
            xyz (str): The TS geometry.
            charge (int): The TS charge.
            multiplicity (int): The TS multiplicity.
            env (str, optional): Extra ``NAME=value`` assignments for the runner's environment.

        The job is kept as ``self.stub_job``, for tests where ``opt_ts`` raises.

        Returns:
            dict: The totals the stand-in calculator received, and the runner's ``output.yml`` under ``'output'``.
        """
        job = self.stub_job = xTBAdapter(execution_type='incore',
                         job_type='opt',
                         project=label,
                         level=Level(method='gfn2'),
                         project_directory=os.path.join(self.scratch_dir, label),
                         species=[ARCSpecies(label='TS', is_ts=True, xyz=xyz,
                                             charge=charge, multiplicity=multiplicity)],
                         )
        stub_dir = os.path.join(ARC_TESTING_PATH, 'xtb_stub')
        python_path = os.pathsep.join([os.path.join(stub_dir, 'fake_xtb'), os.path.join(stub_dir, 'fake_sella')])
        command = f'{env} PYTHONPATH={python_path} {sys.executable} sella_runner.py'
        with patch('arc.job.adapters.xtb_adapter.incore_commands', {'sella': [command]}):
            job.opt_ts()
        with open(os.path.join(job.local_path, 'xtb_stub_record.json')) as f:
            record = json.load(f)
        record['output'] = read_yaml_file(job.local_path_to_output_file)
        return record

    def test_sella_runner_passes_charge_of_a_cation(self):
        """The Sella runner gives xtb the total charge of a cationic TS."""
        record = self.run_opt_ts_with_stub('cation', C3H7_TS_XYZ, charge=1, multiplicity=1)
        self.assertEqual((record['charge'], record['uhf']), (1, 0))

    def test_sella_runner_passes_spin_of_a_triplet(self):
        """The Sella runner gives xtb two unpaired electrons for a neutral triplet TS."""
        xyz = '\n'.join(C3H7_TS_XYZ.splitlines()[:-1])
        record = self.run_opt_ts_with_stub('triplet', xyz, charge=0, multiplicity=3)
        self.assertEqual((record['charge'], record['uhf']), (0, 2))

    def test_sella_runner_passes_spin_of_a_doublet(self):
        """The Sella runner gives xtb one unpaired electron for a doublet TS."""
        record = self.run_opt_ts_with_stub('doublet', C3H7_TS_XYZ, charge=0, multiplicity=2)
        self.assertEqual((record['charge'], record['uhf']), (0, 1))

    def test_opt_ts_fails_on_a_charge_mismatch(self):
        """opt_ts stores the total charge xtb computed, and fails, storing nothing, when it differs."""
        record = self.run_opt_ts_with_stub('readback_ok', C3H7_TS_XYZ, charge=1, multiplicity=1)
        self.assertEqual(record['output'].get('charge'), 1.0)
        self.assertIsNotNone(self.stub_job.species[0].e_elect)
        with self.assertRaises(InputError) as cm:
            self.run_opt_ts_with_stub('readback_off', C3H7_TS_XYZ, charge=1, multiplicity=1,
                                      env='XTB_STUB_CHARGE_SHIFT=1')
        self.assertIn('total charge of 2.0', str(cm.exception))
        self.assertIn('charge 1', str(cm.exception))
        self.assertIsNone(self.stub_job.species[0].e_elect)
        self.assertIsNone(self.stub_job.species[0].final_xyz)

    def test_missing_sella_env_fails_in_ci_and_skips_elsewhere(self):
        """A missing sella_env fails a real-xtb test when CI is set, and skips it otherwise."""
        def outcome(ci):
            env = {key: value for key, value in os.environ.items() if key != 'CI'}
            if ci is not None:
                env['CI'] = ci
            with patch.dict(os.environ, env, clear=True), \
                    patch('arc.job.adapters.xtb_test.sys.executable',
                          os.path.join(self.scratch_dir, 'no_env', 'bin', 'python')):
                try:
                    sella_env_python_or_skip(self)
                except (unittest.SkipTest, self.failureException) as e:
                    return type(e)
            return None

        for ci in ('true', '1'):
            self.assertIs(outcome(ci), self.failureException, ci)
        for ci in ('', 'false', None):
            self.assertIs(outcome(ci), unittest.SkipTest, ci)

    def test_xtb_api_receives_the_atoms_totals(self):
        """With real xtb in sella_env, the Sella runner hands libxtb the declared totals."""
        sella_python = sella_env_python_or_skip(self)
        stub_dir = os.path.join(ARC_TESTING_PATH, 'xtb_stub')
        python_path = os.pathsep.join([os.path.join(stub_dir, 'fake_sella'), os.path.join(stub_dir, 'spy')])
        command = f'PYTHONPATH={python_path} OMP_NUM_THREADS=1 {sella_python} sella_runner.py'
        for label, xyz, charge, multiplicity, expected in (
                ('anchor_o', 'O 0.0 0.0 0.0', 0, 3, (0, 2)),
                ('anchor_h3o', 'O 0.0 0.0 0.1\nH 0.0 0.94 -0.27\nH 0.81 -0.47 -0.27\nH -0.81 -0.47 -0.27', 1, 1, (1, 0))):
            job = xTBAdapter(execution_type='incore',
                             job_type='opt',
                             project=label,
                             level=Level(method='gfn2'),
                             project_directory=os.path.join(self.scratch_dir, label),
                             species=[ARCSpecies(label='TS', is_ts=True, xyz=xyz,
                                                 charge=charge, multiplicity=multiplicity)],
                             )
            with patch('arc.job.adapters.xtb_adapter.incore_commands', {'sella': [command]}):
                job.opt_ts()
            with open(os.path.join(job.local_path, 'xtb_spy_record.json')) as f:
                record = json.load(f)
            self.assertEqual((record['charge'], record['uhf']), expected)

    def test_freq(self):
        """Test running a vibrational frequency calculation using xTB."""
        self.job_6.execute_incore()
        expected_freqs = [1225, 1355, 3158]
        for freq, expected_freq in zip(parse_frequencies(self.job_6.local_path_to_output_file), expected_freqs):
            self.assertAlmostEqual(freq, expected_freq, places=0)

        self.job_11.execute_incore()
        expected_freqs = [-1825.7, 142.7, 337.6, 364.4, 679.1, 704.7]
        for freq, expected_freq in zip(parse_frequencies(self.job_11.local_path_to_output_file)[:5], expected_freqs):
            self.assertAlmostEqual(freq, expected_freq, places=0)

        self.job_12.execute_incore()
        expected_freqs = [4225.72]
        for freq, expected_freq in zip(parse_frequencies(self.job_12.local_path_to_output_file), expected_freqs):
            self.assertAlmostEqual(freq, expected_freq, places=0)

    def test_scan(self):
        """Test running a 1D scan calculation using xTB."""
        self.job_8.execute()
        self.assertTrue(os.path.isfile(os.path.join(self.job_8.local_path, 'xtbscan.log')))

    def test_a_job_runs_on_the_geometry_that_it_was_given(self):
        """
        The structure in the input of an xTB job is the geometry that the job was given.
        This holds also when the species has several conformers, or a final geometry that is not that of the job.
        """
        first = str_to_xyz("""O       1.19051468    0.74721872    0.55745278
C       0.42396685   -0.33421819    0.04897215
C      -0.98542075    0.14578863   -0.22414249
H       2.08706846    0.40878057    0.72232827
H       0.41841326   -1.14061638    0.78839856
H       0.89171403   -0.69551584   -0.87175392
H      -0.97955985    0.96896352   -0.94625607
H      -1.44657152    0.52976777    0.69182626
H      -1.60463449   -0.66494303   -0.61804700""")
        torsion = [3, 0, 1, 2]
        angle = calculate_dihedral_angle(coords=first, torsion=torsion)
        turned = modify_coords(coords=first, indices=torsion, new_value=angle + 120, modification_type='groups',
                               mol=ARCSpecies(label='ethanol', smiles='OCC').mol)
        step = signed_angular_diff(calculate_dihedral_angle(coords=turned, torsion=torsion), angle)
        self.assertAlmostEqual(step, 120, delta=0.1)
        scan_point = {'directed_scan_type': 'brute_force_sp', 'rotor_index': 0, 'torsions': [torsion],
                      'dihedrals': [get_angle_in_180_range(angle + 120)]}
        cases = (('conf_opt', first, {'conformer': 0}), ('conf_opt', turned, {'conformer': 1}),
                 ('conf_sp', turned, {'conformer': 1}), ('directed_scan', turned, scan_point))
        for i, (job_type, xyz, arguments) in enumerate(cases):
            with self.subTest(job_type=job_type, conformer=arguments.get('conformer')):
                species = ARCSpecies(label='ethanol', smiles='OCC')
                species.conformers = [first, turned]
                species.final_xyz = first if job_type == 'directed_scan' else None
                self.assertIsNone(species.initial_xyz)
                job = xTBAdapter(project='test_geometry', job_type=job_type, level=Level(method='gfn2'),
                                 project_directory=os.path.join(self.scratch_dir, f'test_geometry_{i}'),
                                 args={'keyword': {}, 'block': {}}, constraints=None, execution_type='incore',
                                 species=[species], xyz=xyz, testing=True, **arguments)
                job.write_input_file()
                mol = Chem.SDMolSupplier(job.sdf_path, removeHs=False)[0]
                self.assertEqual(tuple(atom.GetSymbol() for atom in mol.GetAtoms()), xyz['symbols'])
                wanted, found = (calculate_dihedral_angle(coords=coords, torsion=torsion)
                                 for coords in (xyz, mol.GetConformer().GetPositions().tolist()))
                self.assertLessEqual(abs(signed_angular_diff(found, wanted)), 1,
                                     msg=f'The torsion in mol.sdf is {found:.1f} degrees, not {wanted:.1f}, for a '
                                         f'{job_type} job. In the first conformer it is {angle:.1f} degrees.')


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
