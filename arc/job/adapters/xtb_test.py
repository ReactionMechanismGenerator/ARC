#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.adapters.xtb module
"""

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from arc.common import almost_equal_coords
from arc.exceptions import InputError
from arc.imports import settings
from arc.job.adapters.xtb_adapter import xTBAdapter
from arc.level import Level
from arc.parser.parser import (parse_e_elect, parse_frequencies, parse_geometry, parse_normal_mode_displacement,
                               parse_zpe_correction)
from arc.settings.settings import input_filenames, output_filenames
from arc.species import ARCSpecies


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
        # The jobs write their input files when they are created, also if xTB is not installed.
        command_patch = patch('arc.job.adapters.xtb_adapter.XTB', settings['XTB'] or 'xtb')
        command_patch.start()
        cls.addClassCleanup(command_patch.stop)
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
        cls.job_13 = xTBAdapter(execution_type='incore',
                                job_type='optfreq',
                                project='test_13',
                                level=Level(method='gfn2'),
                                project_directory=os.path.join(cls.scratch_dir, 'test_xTBAdapter_13'),
                                species=[ARCSpecies(label='CO2', smiles='O=C=O')],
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

    def test_only_frequency_jobs_skip_the_symmetry_search(self):
        """
        Test that the input of freq and optfreq jobs switches off the symmetry search of xTB,
        and that the input of opt, sp, conf_opt, conf_sp and fukui jobs does not.
        """
        block = '$symmetry\n   maxat=1\n$end\n'
        for job_type, expected_block in [('freq', block), ('optfreq', block), ('opt', None), ('sp', None),
                                         ('conf_opt', None), ('conf_sp', None), ('fukui', None)]:
            with self.subTest(job_type=job_type):
                job = xTBAdapter(execution_type='incore',
                                 job_type=job_type,
                                 project='test_symmetry',
                                 project_directory=os.path.join(self.scratch_dir, f'test_symmetry_{job_type}'),
                                 species=[ARCSpecies(label='OH', smiles='[OH]')],
                                 conformer=0 if job_type in ['conf_opt', 'conf_sp'] else None,
                                 testing=True,
                                 )
                with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
                    command = f.read()
                self.assertIn(' mol.sdf --', command)
                block_path, content = os.path.join(job.local_path, 'input.in'), None
                if os.path.isfile(block_path):
                    with open(block_path, 'r') as f:
                        content = f.read()
                self.assertEqual(content, expected_block)
                self.assertEqual(command.count(' --input input.in '), 0 if expected_block is None else 1)

    def test_gbsa_level_writes_gbsa_flag(self):
        """A gbsa level writes the --gbsa flag and no --alpb."""
        job = xTBAdapter(execution_type='queue',
                         job_type='opt',
                         project='test_gbsa',
                         level=Level(method='xtb', solvent='water', solvation_method='gbsa'),
                         project_directory=os.path.join(self.scratch_dir, 'test_xTBAdapter_gbsa'),
                         species=[ARCSpecies(label='spc2', smiles='CC[O]')],
                         )
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            content = f.read()
        self.assertNotIn('--alpb', content)
        self.assertEqual(content.split('xtb ')[1],
                         'mol.sdf --opt tight --gfn2 --gbsa water --parallel --uhf 1 --chrg 0 > output.out\n')

    def test_alpb_level_writes_alpb_flag(self):
        """An alpb level writes the --alpb flag, as before."""
        job = xTBAdapter(execution_type='queue',
                         job_type='opt',
                         project='test_alpb',
                         level=Level(method='xtb', solvent='water', solvation_method='alpb'),
                         project_directory=os.path.join(self.scratch_dir, 'test_xTBAdapter_alpb'),
                         species=[ARCSpecies(label='spc2', smiles='CC[O]')],
                         )
        job.write_input_file()
        with open(os.path.join(job.local_path, input_filenames[job.job_adapter]), 'r') as f:
            content = f.read()
        self.assertNotIn('--gbsa', content)
        self.assertEqual(content.split('xtb ')[1],
                         'mol.sdf --opt tight --gfn2 --alpb water --parallel --uhf 1 --chrg 0 > output.out\n')

    def test_an_unsupported_solvation_model_is_refused(self):
        """xTB refuses a model other than alpb or gbsa instead of running ALPB under its name."""
        for model in ['smd', 'cpcm', 'made_up_model']:
            with self.subTest(model=model):
                with self.assertRaises(InputError) as raised:
                    xTBAdapter(execution_type='queue',
                               job_type='opt',
                               project='test_solv',
                               level=Level(method='xtb', solvent='water', solvation_method=model),
                               project_directory=os.path.join(self.scratch_dir, f'test_xTBAdapter_solv_{model}'),
                               species=[ARCSpecies(label='spc2', smiles='CC[O]')],
                               )
                message = str(raised.exception)
                self.assertIn(model, message)
                self.assertIn('xtb', message.lower())

    def test_a_solvated_ts_optimization_is_refused(self):
        """The Sella TS path builds a gas-phase xTB calculator, so a solvated TS opt raises."""
        for job_type in ['opt', 'conf_opt']:
            for model in ['alpb', 'gbsa']:
                with self.subTest(job_type=job_type, model=model):
                    with self.assertRaises(InputError) as raised:
                        xTBAdapter(execution_type='incore',
                                   job_type=job_type,
                                   project='test_ts_solv',
                                   level=Level(method='gfn2', solvent='water', solvation_method=model),
                                   project_directory=os.path.join(self.scratch_dir,
                                                                  f'test_xTBAdapter_ts_solv_{job_type}_{model}'),
                                   species=[ARCSpecies(label='TS', is_ts=True, xyz=self.ts_xyz)],
                                   )
                    message = str(raised.exception)
                    self.assertIn(model, message)
                    self.assertIn('xTBAdapter', message)
                    self.assertIn('TS', message)

    def test_a_solvated_ts_freq_is_still_allowed(self):
        """Only the Sella TS optimization drops the solvent; a solvated TS freq runs the xtb CLI."""
        job = xTBAdapter(execution_type='queue',
                         job_type='freq',
                         project='test_ts_freq_solv',
                         level=Level(method='gfn2', solvent='water', solvation_method='alpb'),
                         project_directory=os.path.join(self.scratch_dir, 'test_xTBAdapter_ts_freq_solv'),
                         species=[ARCSpecies(label='TS', is_ts=True, xyz=self.ts_xyz)],
                         )
        self.assertFalse(job.is_opt_ts_job())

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

    @unittest.skipUnless(settings['XTB'], 'xTB is not installed (make install-xtb)')
    def test_sp(self):
        """Test running a single-point energy calculation using xTB."""
        self.job_5.execute_incore()
        self.assertTrue(os.path.isfile(self.job_5.local_path_to_output_file))
        e_elect = parse_e_elect(self.job_5.local_path_to_output_file)
        self.assertAlmostEqual(e_elect, -28229.8803, places=2)

    @unittest.skipUnless(settings['XTB'], 'xTB is not installed (make install-xtb)')
    def test_opt(self):
        """Test running a geometry optimization calculation using xTB."""
        self.job_2.execute_incore()
        self.assertEqual(parse_geometry(self.job_2.local_path_to_output_file)['symbols'],
                         ('C', 'C', 'O', 'H', 'H', 'H', 'H', 'H'))

    @unittest.skipUnless(settings['SELLA_PYTHON'], 'Sella is not installed (make install-sella)')
    def test_opt_ts(self):
        """Test optimizing a TS using Sella."""
        self.assertIsNone(self.job_10.species[0].final_xyz)
        self.job_10.execute_incore()
        self.assertTrue(almost_equal_coords(self.job_10.species[0].final_xyz, self.ts_xyz))

    @unittest.skipUnless(settings['XTB'], 'xTB is not installed (make install-xtb)')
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

    @unittest.skipUnless(settings['XTB'], 'xTB is not installed (make install-xtb)')
    def test_optfreq_of_a_linear_molecule(self):
        """Test that an xTB job of CO2 gives all four frequencies, the zero-point energy and all four normal modes."""
        self.job_13.execute_incore()
        self.assertEqual(len(parse_frequencies(self.job_13.local_path_to_output_file)), 4)
        zpe = parse_zpe_correction(self.job_13.local_path_to_output_file)
        self.assertIsNotNone(zpe, msg='The output file has no zero-point energy')
        self.assertAlmostEqual(zpe, 31.2, delta=0.3)
        freqs, modes = parse_normal_mode_displacement(self.job_13.local_path_to_output_file)
        self.assertEqual(len(freqs), 4)
        self.assertEqual(modes.shape, (4, 3, 3))

    @unittest.skipUnless(settings['XTB'], 'xTB is not installed (make install-xtb)')
    def test_scan(self):
        """Test running a 1D scan calculation using xTB."""
        self.job_8.execute()
        self.assertTrue(os.path.isfile(os.path.join(self.job_8.local_path, 'xtbscan.log')))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
