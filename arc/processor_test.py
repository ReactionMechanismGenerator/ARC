#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.processor module
"""

import os
import shutil
import tempfile
import unittest
import unittest.mock
import yaml

import arc.processor as processor
from arc.checks.common import TS_IRC_FAILED_MARKER
from arc.common import read_yaml_file
from arc.reaction import ARCReaction
from arc.species import ARCSpecies


class TestProcessor(unittest.TestCase):
    """
    Contains unit tests for the Processor class
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        cls.scratch_dir = tempfile.mkdtemp(prefix='arc_test_processor_')
        cls.addClassCleanup(shutil.rmtree, cls.scratch_dir, ignore_errors=True)
        cls.ch4 = ARCSpecies(label='CH4', smiles='C')
        cls.nh3 = ARCSpecies(label='NH3', smiles='N')
        cls.h = ARCSpecies(label='H', smiles='[H]')
        cls.ch4_bde_1_2_a = ARCSpecies(label='CH4_BDE_1_2_A', smiles='[CH3]')
        cls.ch4.e0, cls.h.e0, cls.ch4_bde_1_2_a.e0 = 10, 25, 35
        cls.ch4.bdes = [(1, 2)]

    def test_process_bdes(self):
        """Test the process_bdes() method"""
        bde_report = processor.process_bdes(label='CH4',
                                            species_dict={'CH4': self.ch4,
                                                          'NH3': self.nh3,
                                                          'H': self.h,
                                                          'CH4_BDE_1_2_A': self.ch4_bde_1_2_a})
        self.assertEqual(bde_report, {(1, 2): 50})

    def test_compare_rates(self):
        """Test the compare_rates() method"""
        rxn_1 = ARCReaction(r_species=[self.ch4, self.h],
                            p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                       ARCSpecies(label='H2', smiles='[H][H]')],
                            kinetics={'A': 4.79e+05, 'n': 2.5, 'Ea': 40.12},
                            )
        rxn_1.ts_species = ARCSpecies(label='TS1', is_ts=True)
        rxn_1.ts_species.ts_checks['IRC'] = False
        rxn_2 = ARCReaction(r_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC')],
                            p_species=[ARCSpecies(label='iC3H7', smiles='C[CH]C')],
                            kinetics={'A': 7.18e5, 'n': 2.05, 'Ea': 151.88},
                            )
        rxn_2.ts_species = ARCSpecies(label='TS2', is_ts=True)
        output_directory = os.path.join(self.scratch_dir, 'process_kinetics')
        reactions_to_compare = processor.compare_rates(rxns_for_kinetics_lib=[rxn_1, rxn_2],
                                                       output_directory=output_directory,
                                                       )
        self.assertEqual(len(reactions_to_compare), 2)
        # Library matches plus every family estimate are reported: both the training-set
        # depository hits and the rate-rule estimate (the old 'training' comment filter used
        # to drop them, and the rule tree that produces the rate-rule estimate was not built).
        self.assertEqual(len(reactions_to_compare[0].rmg_kinetics), 5)
        self.assertEqual(len(reactions_to_compare[1].rmg_kinetics), 3)
        comments_0 = [entry['comment'] for entry in reactions_to_compare[0].rmg_kinetics]
        self.assertTrue(any(comment.startswith('Library:') for comment in comments_0))
        self.assertTrue(any('source: rate rules' in comment for comment in comments_0))
        self.assertTrue(any('training' in comment for comment in comments_0))
        self.assertTrue(os.path.isfile(os.path.join(output_directory, 'rate_plots.pdf')))
        kinetics_yml_path = os.path.join(output_directory, 'RMG_kinetics.yml')
        self.assertTrue(os.path.isfile(kinetics_yml_path))
        content = read_yaml_file(path=kinetics_yml_path)
        self.assertIn(TS_IRC_FAILED_MARKER, content[0]['ts_validation'])
        self.assertNotIn('ts_validation', content[1])

    def test_thermo_lib_has_isomorph_keeps_atom_order(self):
        """Test that _thermo_lib_has_isomorph() does not re-sort the atoms of the compared mols"""
        first, second = ARCSpecies(label='first', smiles='CC=O'), ARCSpecies(label='second', smiles='C=CO')
        before = [list(spc.mol.atoms) for spc in (first, second)]
        self.assertFalse(processor._thermo_lib_has_isomorph(second, [first]))
        self.assertEqual([list(spc.mol.atoms) for spc in (first, second)], before)

    def test_thermo_lib_has_isomorph_after_plain_isomorphism_check(self):
        """Test that _thermo_lib_has_isomorph() works after a plain is_isomorphic() call on the same mols"""
        first, second = ARCSpecies(label='first', smiles='CC=O'), ARCSpecies(label='second', smiles='C=CO')
        self.assertFalse(first.mol.is_isomorphic(second.mol))
        self.assertFalse(processor._thermo_lib_has_isomorph(second, [first]))

    def test_process_arc_project_removes_a_stale_kinetics_library(self):
        """A kinetics library left by a previous session is removed when no rate coefficient survives"""
        project_directory = tempfile.mkdtemp(prefix='arc_test_stale_kinetics_lib_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        lib_path = os.path.join(project_directory, 'output', 'RMG libraries', 'kinetics')
        os.makedirs(lib_path)
        with open(os.path.join(lib_path, 'reactions.py'), 'w') as f:
            f.write('# a rate computed by a previous session\n')
        ch3, h2 = ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2', smiles='[H][H]')
        rxn = ARCReaction(r_species=[self.ch4, self.h], p_species=[ch3, h2])
        rxn.ts_label = 'TS0'
        output_dict = {label: {'convergence': label != 'TS0'} for label in ['CH4', 'H', 'CH3', 'H2', 'TS0']}
        processor.process_arc_project(thermo_adapter='arkane', kinetics_adapter='arkane', project='stale',
                                      project_directory=project_directory,
                                      species_dict={spc.label: spc for spc in [self.ch4, self.h, ch3, h2]},
                                      reactions=[rxn], output_dict=output_dict, compute_thermo=False,
                                      compare_to_rmg=False)
        self.assertFalse(os.path.isdir(lib_path))

    def test_process_arc_project_logs_a_stale_kinetics_library_it_cannot_remove(self):
        """A stale kinetics library that cannot be removed is reported, not dropped silently"""
        project_directory = tempfile.mkdtemp(prefix='arc_test_stuck_kinetics_lib_')
        lib_path = os.path.join(project_directory, 'output', 'RMG libraries', 'kinetics')
        locked = os.path.join(lib_path, 'locked')
        os.makedirs(locked)
        with open(os.path.join(locked, 'reactions.py'), 'w') as f:
            f.write('# a rate computed by a previous session\n')
        os.chmod(locked, 0o500)
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        self.addCleanup(os.chmod, locked, 0o700)
        ch3, h2 = ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2', smiles='[H][H]')
        rxn = ARCReaction(r_species=[self.ch4, self.h], p_species=[ch3, h2])
        rxn.ts_label = 'TS0'
        output_dict = {label: {'convergence': label != 'TS0'} for label in ['CH4', 'H', 'CH3', 'H2', 'TS0']}
        with self.assertLogs('arc', level='ERROR') as logs:
            processor.process_arc_project(thermo_adapter='arkane', kinetics_adapter='arkane', project='stuck',
                                          project_directory=project_directory,
                                          species_dict={spc.label: spc for spc in [self.ch4, self.h, ch3, h2]},
                                          reactions=[rxn], output_dict=output_dict, compute_thermo=False,
                                          compare_to_rmg=False)
        self.assertTrue(any('Could not remove the stale kinetics library' in line for line in logs.output))

    def run_compare_thermo(self, stderr: list | None, rmg_species: list, species: ARCSpecies) -> list:
        """Run compare_thermo() with a mocked RMG script and return the captured arc log lines"""
        output_directory = tempfile.mkdtemp(prefix='arc_test_compare_thermo_')
        self.addCleanup(shutil.rmtree, output_directory, ignore_errors=True)
        with unittest.mock.patch.object(processor, 'execute_command', return_value=([], stderr)), \
                unittest.mock.patch.object(processor, 'read_yaml_file', return_value=rmg_species), \
                unittest.mock.patch.object(processor.plotter, 'draw_thermo_parity_plots'), \
                self.assertLogs('arc', level='DEBUG') as logs:
            processor.compare_thermo(species_for_thermo_lib=[species], output_directory=output_directory)
        return logs.output

    def test_compare_thermo_ignores_rmg_log_lines_on_stderr(self):
        """RMG log lines on stderr give no error when the thermo was computed, and only the warnings are shown"""
        stderr = ['INFO:root:Loading thermodynamics library from primaryThermoLibrary.py ...',
                  'WARNING:root:Setting a default value for tolerance.',
                  'DEBUG:root:Descending the group tree.',
                  'WARNING:root:The thermo for this species is probably wrong!',
                  '']
        ch4 = ARCSpecies(label='CH4', smiles='C')
        output = self.run_compare_thermo(stderr=stderr,
                                         rmg_species=[{'label': 'CH4', 'h298': -17.9, 's298': 44.5, 'comment': 'GAV'}],
                                         species=ch4)
        self.assertEqual([line for line in output if line.startswith('ERROR')], [])
        debug_output = '\n'.join(line for line in output if line.startswith('DEBUG'))
        self.assertIn('\n'.join(stderr[:4]), debug_output)
        warnings = [line for line in output if line.startswith('WARNING')]
        self.assertEqual(len(warnings), 1)
        self.assertIn(f'RMG thermo script gave the following warnings:\n{stderr[1]}\n{stderr[3]}', warnings[0])
        self.assertNotIn('INFO:root', warnings[0])
        self.assertAlmostEqual(ch4.rmg_thermo.H298, -17.9)

    def test_compare_thermo_gives_no_warning_for_info_lines(self):
        """INFO-only stderr with computed thermo gives neither a warning nor an error"""
        output = self.run_compare_thermo(stderr=['INFO:root:Loading thermodynamics library ...'],
                                         rmg_species=[{'label': 'CH4', 'h298': 1.0, 's298': 2.0}],
                                         species=ARCSpecies(label='CH4', smiles='C'))
        self.assertEqual([line for line in output if line.startswith(('WARNING', 'ERROR'))], [])

    def test_compare_thermo_reports_a_traceback_on_stderr(self):
        """A traceback on stderr is logged as an error with the whole stderr, though the thermo was computed"""
        stderr = ['INFO:root:Loading thermodynamics library ...',
                  'Traceback (most recent call last):',
                  '  File "rmg_thermo.py", line 91, in <module>',
                  'RuntimeError: RMG database failed to load',
                  'WARNING:root:Closing.']
        output = self.run_compare_thermo(stderr=stderr, rmg_species=[{'label': 'CH4', 'h298': 1.0, 's298': 2.0}],
                                         species=ARCSpecies(label='CH4', smiles='C'))
        errors = [line for line in output if line.startswith('ERROR')]
        self.assertEqual(len(errors), 1)
        self.assertIn('Error while running RMG thermo script:\n' + '\n'.join(stderr), errors[0])
        self.assertEqual([line for line in output if line.startswith('WARNING')], [])

    def test_compare_thermo_reports_stderr_when_the_output_is_unreadable(self):
        """The stderr of a failed run is logged as an error even if RMG_thermo.yml cannot be parsed"""
        output_directory = tempfile.mkdtemp(prefix='arc_test_compare_thermo_unreadable_')
        self.addCleanup(shutil.rmtree, output_directory, ignore_errors=True)
        stderr = ['Traceback (most recent call last):', 'OSError: [Errno 28] No space left on device']

        def write_truncated_file(**kwargs):
            """Leave a truncated RMG_thermo.yml, as a run that fails while saving it does"""
            with open(os.path.join(output_directory, 'RMG_thermo.yml'), 'w') as f:
                f.write('- label: CH4\n  adjlist: "1 C u0')
            return [], stderr

        with unittest.mock.patch.object(processor, 'execute_command', side_effect=write_truncated_file), \
                self.assertLogs('arc', level='ERROR') as logs, \
                self.assertRaises(yaml.YAMLError):
            processor.compare_thermo(species_for_thermo_lib=[ARCSpecies(label='CH4', smiles='C')],
                                     output_directory=output_directory)
        self.assertIn('\n'.join(stderr), logs.output[0])

    def test_compare_thermo_reports_an_unpopulated_deliverable(self):
        """Log-only stderr with no species holding h298 and s298 is logged as an error"""
        stderr = ['INFO:root:Loading thermodynamics library ...',
                  'WARNING:root:Setting a default value for tolerance.']
        output = self.run_compare_thermo(stderr=stderr, rmg_species=[{'label': 'CH4', 'adjlist': 'x'}],
                                         species=ARCSpecies(label='CH4', smiles='C'))
        errors = [line for line in output if line.startswith('ERROR')]
        self.assertEqual(len(errors), 1)
        self.assertIn('holds no species with h298 and s298. Its stderr was:\n' + '\n'.join(stderr), errors[0])
        self.assertNotIn('Error while running RMG thermo script', errors[0])
        self.assertEqual([line for line in output if line.startswith('WARNING')], [])

    def test_compare_thermo_reports_no_thermo_with_an_empty_stderr(self):
        """No computed thermo and an empty stderr is logged as an error which says so"""
        for stderr in ([], [''], None):
            with self.subTest(stderr=stderr):
                output = self.run_compare_thermo(stderr=stderr, rmg_species=[{'label': 'CH4', 'adjlist': 'x'}],
                                                 species=ARCSpecies(label='CH4', smiles='C'))
                errors = [line for line in output if line.startswith('ERROR')]
                self.assertEqual(len(errors), 1)
                self.assertIn('The RMG thermo script computed no thermo', errors[0])
                self.assertIn('holds no species with h298 and s298. It wrote nothing to stderr.', errors[0])

    def test_compare_thermo_without_species_does_not_run_rmg(self):
        """With no species to compare the RMG script is not run"""
        output_directory = tempfile.mkdtemp(prefix='arc_test_compare_thermo_empty_')
        self.addCleanup(shutil.rmtree, output_directory, ignore_errors=True)
        with unittest.mock.patch.object(processor, 'execute_command') as execute_mock:
            processor.compare_thermo(species_for_thermo_lib=[], output_directory=output_directory)
        execute_mock.assert_not_called()
        self.assertFalse(os.path.exists(os.path.join(output_directory, 'RMG_thermo.yml')))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
