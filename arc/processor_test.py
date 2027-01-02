#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.processor module
"""

import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arc.processor as processor
from arc.checks.common import TS_IRC_FAILED_MARKER
from arc.common import read_yaml_file
from arc.reaction import ARCReaction
from arc.species import ARCSpecies
from arc.species.converter import str_to_xyz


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

    def test_process_arc_project_accepts_a_temperature_range_in_any_form(self):
        """Test that T_min and T_max given as lists, tuples, or numbers all reach Arkane, the library and the plots"""
        ch3, h2 = ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2', smiles='[H][H]')
        rxn = ARCReaction(r_species=[self.ch4, self.h], p_species=[ch3, h2],
                          kinetics={'A': (4.79e+05, 'cm^3/(mol*s)'), 'n': 2.5, 'Ea': (40.12, 'kJ/mol')})
        rxn.ts_label = 'TS0'
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True)
        species_dict = {spc.label: spc for spc in [self.ch4, self.h, ch3, h2]}
        output_dict = {label: {'convergence': True} for label in list(species_dict) + ['TS0']}
        for T_min, T_max, expected in [([600, 'K'], [2500, 'K'], ((600, 'K'), (2500, 'K'))),
                                       ((600, 'K'), (2500, 'K'), ((600, 'K'), (2500, 'K'))),
                                       (600, 2500, ((600, 'K'), (2500, 'K'))),
                                       (None, None, ((300, 'K'), (3000, 'K')))]:
            project_directory = tempfile.mkdtemp(prefix='arc_test_temperature_range_')
            self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
            with patch.object(processor, 'statmech_factory') as factory, \
                    patch.object(processor.plotter, 'save_kinetics_lib') as save_lib, \
                    patch.object(processor, 'compare_rates') as compare, patch.object(processor, 'compare_thermo'):
                processor.process_arc_project(thermo_adapter='arkane', kinetics_adapter='arkane', project='T_range',
                                              project_directory=project_directory, species_dict=species_dict,
                                              reactions=[rxn], output_dict=output_dict, compute_thermo=False,
                                              T_min=T_min, T_max=T_max)
            for mock in (factory, compare):
                self.assertEqual((mock.call_args.kwargs['T_min'], mock.call_args.kwargs['T_max']), expected)
            self.assertEqual((save_lib.call_args.kwargs['T_min'], save_lib.call_args.kwargs['T_max']),
                             (expected[0][0], expected[1][0]))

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

    def test_process_arc_project_passes_keep_failed_irc_rates_to_the_kinetics_library(self):
        """The keep_failed_irc_rates choice reaches save_kinetics_lib, and defaults to False"""
        ch3, h2 = ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2', smiles='[H][H]')
        rxn = ARCReaction(r_species=[self.ch4, self.h], p_species=[ch3, h2])
        rxn.ts_label = 'TS0'
        output_dict = {label: {'convergence': True} for label in ['CH4', 'H', 'CH3', 'H2', 'TS0']}

        def compute_rate():
            rxn.kinetics = {'A': (5.0, 's^-1'), 'n': 1.0, 'Ea': (20.0, 'kJ/mol')}

        for kwargs, expected in [({}, False), ({'keep_failed_irc_rates': True}, True)]:
            project_directory = tempfile.mkdtemp(prefix='arc_test_keep_failed_irc_')
            self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
            with patch('arc.processor.statmech_factory') as factory, \
                    patch('arc.processor.plotter.save_kinetics_lib') as save_kinetics_lib:
                factory.return_value.compute_high_p_rate_coefficient.side_effect = compute_rate
                processor.process_arc_project(thermo_adapter='arkane', kinetics_adapter='arkane', project='keep',
                                              project_directory=project_directory,
                                              species_dict={spc.label: spc for spc in [self.ch4, self.h, ch3, h2]},
                                              reactions=[rxn], output_dict=output_dict, compute_thermo=False,
                                              compare_to_rmg=False, **kwargs)
            save_kinetics_lib.assert_called_once()
            self.assertIs(save_kinetics_lib.call_args.kwargs['keep_failed_irc_rates'], expected)

    def test_no_library_is_written_when_every_rate_failed_its_irc(self):
        """No empty library replaces the one of a previous session, and the RMG comparison keeps the reaction"""
        ch3, h2 = ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2', smiles='[H][H]')
        rxn = ARCReaction(r_species=[self.ch4, self.h], p_species=[ch3, h2])
        rxn.ts_label = 'TS0'
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True, xyz=str_to_xyz('C 0.0 0.0 0.0\nH 0.0 0.0 1.09'))
        rxn.ts_species.final_xyz = rxn.ts_species.get_xyz()
        rxn.ts_species.ts_checks = {'IRC': False}
        output_dict = {label: {'convergence': True} for label in ['CH4', 'H', 'CH3', 'H2', 'TS0']}

        def compute_rate():
            rxn.kinetics = {'A': (5.0, 's^-1'), 'n': 1.0, 'Ea': (20.0, 'kJ/mol')}

        for keep in (False, True):
            with self.subTest(keep_failed_irc_rates=keep):
                project_directory = tempfile.mkdtemp(prefix='arc_test_all_failed_irc_')
                self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
                reactions_path = os.path.join(project_directory, 'output', 'RMG libraries', 'kinetics', 'reactions.py')
                os.makedirs(os.path.dirname(reactions_path))
                with open(reactions_path, 'w') as f:
                    f.write('# a rate computed by a previous session\n')
                with patch('arc.processor.statmech_factory') as factory, \
                        patch('arc.processor.compare_rates') as compare_rates, \
                        patch('arc.processor.compare_thermo'), patch('arc.processor.compare_transport'), \
                        self.assertLogs('arc', level='ERROR') as logs:
                    factory.return_value.compute_high_p_rate_coefficient.side_effect = compute_rate
                    processor.process_arc_project(thermo_adapter='arkane', kinetics_adapter='arkane', project='all',
                                                  project_directory=project_directory,
                                                  species_dict={spc.label: spc for spc in [self.ch4, self.h, ch3, h2]},
                                                  reactions=[rxn], output_dict=output_dict, compute_thermo=False,
                                                  compare_to_rmg=True, keep_failed_irc_rates=keep)
                self.assertEqual(sum(rxn.label in line for line in logs.output), 1)
                self.assertEqual(compare_rates.call_args.kwargs['rxns_for_kinetics_lib'], [rxn])
                if keep:
                    with open(reactions_path, 'r') as f:
                        self.assertIn(f'label = "{rxn.label}"', f.read())
                else:
                    self.assertFalse(os.path.isdir(os.path.dirname(reactions_path)))
                log_path = os.path.join(project_directory, 'output', 'unconverged_species.log')
                self.assertEqual(os.path.isfile(log_path), not keep)
                if not keep:
                    with open(log_path, 'r') as f:
                        self.assertEqual(f.read(), 'Reactions left out of the kinetics library, their TS failed the '
                                                   f'IRC check:\n{rxn.label}\n')

    def test_write_unconverged_log_ends_each_reaction_with_a_new_line(self):
        """Each unconverged reaction ends its own line in the log"""
        log_path = os.path.join(self.scratch_dir, 'unconverged_species.log')
        processor.write_unconverged_log(unconverged_species=list(),
                                        unconverged_rxns=[SimpleNamespace(label=label)
                                                          for label in ('A <=> B', 'C <=> D')],
                                        log_file_path=log_path)
        with open(log_path, 'r') as f:
            self.assertEqual(f.read(), 'Reactions:A <=> B\nC <=> D\n')

    def test_write_unconverged_log_removes_the_log_of_an_earlier_session(self):
        """A log that no longer holds is removed when there is nothing to report"""
        log_path = os.path.join(self.scratch_dir, 'earlier', 'unconverged_species.log')
        os.makedirs(os.path.dirname(log_path))
        for failed_irc_rxns in ([SimpleNamespace(label='A <=> B')], list(), list()):
            processor.write_unconverged_log(unconverged_species=list(), unconverged_rxns=list(),
                                            log_file_path=log_path, failed_irc_rxns=failed_irc_rxns)
            self.assertEqual(os.path.isfile(log_path), bool(failed_irc_rxns))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
