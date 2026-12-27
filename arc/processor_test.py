#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.processor module
"""

import logging
import os
import re
import shutil
import tempfile
import unittest
from typing import Callable
from unittest.mock import patch

import arc.processor as processor
from arc.checks.common import TS_IRC_FAILED_MARKER
from arc.common import read_yaml_file, save_yaml_file
from arc.level import Level
from arc.reaction import ARCReaction
from arc.species import ARCSpecies
from arc.statmech.arkane import STATMECH_FAILURE_KEY
from arc.statmech.arkane_test import (
    ARKANE_FAILURE_STDERR, FakeArkaneRun, arkane_conformer_block, arkane_kinetics_block, arkane_thermo_block,
    get_mark_steps, ic3h7_output_entry, make_ic3h7, make_ic3h7_reaction
)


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

    def compare_rates_with_a_stand_in(self, child: Callable) -> tuple[list, list]:
        """
        Run compare_rates() on one reaction, with a stand-in for the RMG child.

        Args:
            child (Callable): Takes the path of the file that the child reads and writes, and returns the lines of the
                              child's stderr and its exit status.

        Returns:
            tuple[list, list]: What compare_rates() returned, and the log records.
        """
        rxn = ARCReaction(r_species=[self.ch4, self.h], p_species=[ARCSpecies(label='CH3', smiles='[CH3]'),
                                                                   ARCSpecies(label='H2', smiles='[H][H]')])
        rxn.ts_species = ARCSpecies(label='TS1', is_ts=True)
        output_directory = tempfile.mkdtemp(dir=self.scratch_dir)

        def execute_command(return_exit_status: bool = False, **_) -> tuple:
            stderr, status = child(os.path.join(output_directory, 'RMG_kinetics.yml'))
            return ([], stderr, status) if return_exit_status else ([], stderr)

        with patch('arc.processor.execute_command', side_effect=execute_command), \
                self.assertLogs('arc', level=logging.DEBUG) as logs:
            processor.logger.debug('compare_rates() starts')
            reactions = processor.compare_rates(rxns_for_kinetics_lib=[rxn], output_directory=output_directory)
        return reactions, logs.records

    def test_compare_rates_with_a_failed_child(self):
        """Test that a child that fails gives one error, which names the file with the text of the child"""
        reactions, records = self.compare_rates_with_a_stand_in(lambda path: (['ImportError: no rmgpy here'], 1))
        errors = [record.getMessage() for record in records if record.levelno == logging.ERROR]
        self.assertEqual(len(errors), 1)
        self.assertIn(os.path.abspath('stderr.log'), errors[0])
        self.assertFalse([record for record in records if 'ImportError' in record.getMessage()])
        self.assertEqual(reactions, list())

    def test_compare_rates_without_a_rate_in_rmg(self):
        """Test that a child that finds no rate gives one info line, and no error"""
        def child(path: str) -> tuple[list, int]:
            save_yaml_file(path=path, content=[{**rxn, 'kinetics': list()} for rxn in read_yaml_file(path=path)])
            return list(), 0

        _, records = self.compare_rates_with_a_stand_in(child)
        self.assertEqual([record.getMessage() for record in records if record.levelno == logging.ERROR], list())
        infos = [record.getMessage() for record in records if record.levelno == logging.INFO]
        self.assertEqual(len([info for info in infos if 'RMG has no rate' in info]), 1)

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

    def run_stale_kinetics_project(self, project_directory):
        """Run process_arc_project so that no rate coefficient survives, with a stale kinetics library in place"""
        ch3, h2 = ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2', smiles='[H][H]')
        rxn = ARCReaction(r_species=[self.ch4, self.h], p_species=[ch3, h2])
        rxn.ts_label = 'TS0'
        output_dict = {label: {'convergence': label != 'TS0'} for label in ['CH4', 'H', 'CH3', 'H2', 'TS0']}
        processor.process_arc_project(thermo_adapter='arkane', kinetics_adapter='arkane', project='stuck',
                                      project_directory=project_directory,
                                      species_dict={spc.label: spc for spc in [self.ch4, self.h, ch3, h2]},
                                      reactions=[rxn], output_dict=output_dict, compute_thermo=False,
                                      compare_to_rmg=False)

    def test_process_arc_project_moves_a_partly_removed_kinetics_library_aside(self):
        """A stale kinetics library whose removal fails part-way leaves nothing at the path T3 reads"""
        project_directory = tempfile.mkdtemp(prefix='arc_test_stuck_kinetics_lib_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        libraries_path = os.path.join(project_directory, 'output', 'RMG libraries')
        lib_path = make_stale_library(libraries_path, 'kinetics', ['reactions.py', 'dictionary.txt'])
        with patch('arc.processor.shutil.rmtree', side_effect=remove_one_file_then_fail), \
                self.assertLogs('arc', level='ERROR') as logs:
            self.run_stale_kinetics_project(project_directory)
        self.assertFalse(os.path.exists(lib_path))
        stale = [name for name in os.listdir(libraries_path) if name.startswith('kinetics.stale-')]
        self.assertEqual(len(stale), 1)
        self.assertTrue(any('kinetics' in line and lib_path in line for line in logs.output))

    def test_process_arc_project_fails_when_the_kinetics_library_cannot_be_moved(self):
        """A stale kinetics library that can be neither removed nor moved ends the run failed"""
        project_directory = tempfile.mkdtemp(prefix='arc_test_stuck_kinetics_lib_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        make_stale_library(os.path.join(project_directory, 'output', 'RMG libraries'), 'kinetics', ['reactions.py'])
        with patch('arc.processor.shutil.rmtree', side_effect=OSError('rmtree failed')), \
                patch('arc.processor.os.rename', side_effect=OSError('rename failed')) as rename, \
                self.assertRaisesRegex(OSError, 'rename failed'):
            self.run_stale_kinetics_project(project_directory)
        rename.assert_called_once()

    def test_process_arc_project_without_reactions_keeps_the_kinetics_library(self):
        """A run with no reactions leaves the kinetics library of a previous session as it is"""
        def read_library() -> dict[str, bytes]:
            contents = dict()
            for folder, _, file_names in os.walk(lib_path):
                for file_name in file_names:
                    with open(os.path.join(folder, file_name), 'rb') as f:
                        contents[file_name] = f.read()
            return contents

        project_directory = tempfile.mkdtemp(prefix='arc_test_no_reactions_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        lib_path = make_stale_library(os.path.join(project_directory, 'output', 'RMG libraries'), 'kinetics',
                                      ['reactions.py', 'dictionary.txt'])
        before = read_library()
        self.assertEqual(sorted(before), ['dictionary.txt', 'reactions.py'])
        with self.assertLogs('arc', level=logging.DEBUG) as logs:
            processor.logger.debug('process_arc_project() starts')
            processor.process_arc_project(thermo_adapter='arkane', kinetics_adapter='arkane', project='species_only',
                                          project_directory=project_directory, species_dict={'CH4': self.ch4},
                                          reactions=list(), output_dict={'CH4': {'convergence': False}},
                                          compute_thermo=False, compare_to_rmg=False)
        warnings = [record.getMessage() for record in logs.records
                    if record.levelno == logging.WARNING and 'kinetics library' in record.getMessage()]
        self.assertEqual((read_library(), warnings), (before, list()))

class TestNotVerifiedGate(unittest.TestCase):
    """
    Contains unit tests for the not-verified gate in front of the RMG libraries.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.oh = ARCSpecies(label='OH', smiles='[OH]')
        cls.h2 = ARCSpecies(label='H2', smiles='[H][H]')
        cls.h2o = ARCSpecies(label='H2O', smiles='O')
        cls.h = ARCSpecies(label='H', smiles='[H]')
        cls.rxn = ARCReaction(r_species=[cls.oh, cls.h2], p_species=[cls.h2o, cls.h])
        cls.rxn.ts_label = 'TS0'
        cls.cause = 'Rotor scan of torsion [1, 2, 3, 4] of OH still finds a conformer 3.20 kJ/mol lower.'

    def output_dict(self, flagged: str | None = None) -> dict:
        """
        Make an output dictionary in which one label, if any, is not verified.

        Args:
            flagged (str, optional): The label whose conformer_verified is False.

        Returns:
            dict: The output dictionary.
        """
        output = {label: {'conformer_verified': True, 'conformer_verified_cause': ''}
                  for label in ['OH', 'H2', 'H2O', 'H', 'TS0']}
        if flagged is not None:
            output[flagged] = {'conformer_verified': False, 'conformer_verified_cause': self.cause}
        return output

    def test_not_verified_causes(self):
        """not_verified_causes() returns a cause only for a False conformer_verified."""
        self.assertEqual(processor.not_verified_causes('X', dict()), list())
        self.assertEqual(processor.not_verified_causes('OH', self.output_dict()), list())
        self.assertEqual(processor.not_verified_causes('OH', {'OH': {'conformer_verified': None}}), list())
        self.assertEqual(processor.not_verified_causes('OH', self.output_dict('OH')), [self.cause])
        self.assertEqual(processor.not_verified_causes('OH', {'OH': {'conformer_verified': False}}),
                         ['OH is not verified to be at the lowest conformer found'])

    def test_gate_leaves_out_a_flagged_species_by_default(self):
        """A not verified species is left out of the thermo library by default."""
        kept, comments = processor.gate_not_verified_library_entries(items=[self.oh, self.h2o],
                                                                     output_dict=self.output_dict('OH'))
        self.assertEqual(kept, [self.h2o])
        self.assertEqual(comments, dict())

    def test_gate_includes_a_flagged_species_with_opt_in(self):
        """With the opt-in, a not verified species is kept and its comment states the cause and gap."""
        kept, comments = processor.gate_not_verified_library_entries(items=[self.oh, self.h2o],
                                                                     output_dict=self.output_dict('OH'),
                                                                     allow_not_verified=True)
        self.assertEqual(kept, [self.oh, self.h2o])
        self.assertEqual(list(comments.keys()), ['OH'])
        self.assertTrue(comments['OH'].startswith('NOT VERIFIED: '))
        self.assertIn('3.20 kJ/mol lower', comments['OH'])

    def test_gate_leaves_out_a_reaction_with_a_flagged_ts(self):
        """A reaction whose TS is not verified is left out of the kinetics library."""
        kept, _ = processor.gate_not_verified_library_entries(items=[self.rxn], output_dict=self.output_dict('TS0'))
        self.assertEqual(kept, list())
        kept, _ = processor.gate_not_verified_library_entries(items=[self.rxn], output_dict=self.output_dict())
        self.assertEqual(kept, [self.rxn])

    def test_gate_leaves_out_a_reaction_with_a_flagged_product(self):
        """A reaction whose reactant or product is not verified is left out, and kept with the opt-in."""
        for label in ['OH', 'H']:
            kept, _ = processor.gate_not_verified_library_entries(items=[self.rxn],
                                                                  output_dict=self.output_dict(label))
            self.assertEqual(kept, list())
        kept, comments = processor.gate_not_verified_library_entries(items=[self.rxn],
                                                                     output_dict=self.output_dict('H'),
                                                                     allow_not_verified=True)
        self.assertEqual(kept, [self.rxn])
        self.assertIn('3.20 kJ/mol lower', comments[self.rxn.label])

    def test_gate_leaves_out_an_unjudged_conformer_change(self):
        """A species that ends the run with an unjudged conformer change is left out, and so are its reactions."""
        output = self.output_dict()
        output['OH'] = {'conformer_verified': None, 'conformer_verified_cause': '', 'conformer_change_pending': 1}
        self.assertEqual(processor.not_verified_causes('OH', output), ['OH: conformer change not judged'])
        oh = ARCSpecies(label='OH', smiles='[OH]')
        oh.thermo.data = 'NASA()'
        selected, comments = processor.select_thermo_lib_species(species=[oh], output_dict=output)
        self.assertEqual(selected, list())
        self.assertEqual(comments, dict())
        kept, _ = processor.gate_not_verified_library_entries(items=[self.rxn], output_dict=output)
        self.assertEqual(kept, list())

    def test_gate_includes_an_unjudged_conformer_change_with_opt_in(self):
        """With the opt-in, a species with an unjudged conformer change is kept, and its comment states why."""
        output = self.output_dict()
        output['OH'] = {'conformer_verified': None, 'conformer_verified_cause': '', 'conformer_change_pending': 2}
        oh = ARCSpecies(label='OH', smiles='[OH]')
        oh.thermo.data = 'NASA()'
        selected, comments = processor.select_thermo_lib_species(species=[oh], output_dict=output,
                                                                 allow_not_verified=True)
        self.assertEqual(selected, [oh])
        self.assertEqual(comments['OH'], 'NOT VERIFIED: OH: conformer change not judged')
        kept, comments = processor.gate_not_verified_library_entries(items=[self.rxn], output_dict=output,
                                                                     allow_not_verified=True)
        self.assertEqual(kept, [self.rxn])
        self.assertIn('conformer change not judged', comments[self.rxn.label])

    def test_gate_passes_an_unverified_species_with_no_pending_change(self):
        """conformer_verified None with no pending conformer change still passes the gate."""
        output = self.output_dict()
        for pending in [dict(), {'conformer_change_pending': 0}]:
            output['OH'] = {'conformer_verified': None, 'conformer_verified_cause': '', **pending}
            self.assertEqual(processor.not_verified_causes('OH', output), list())
            oh = ARCSpecies(label='OH', smiles='[OH]')
            oh.thermo.data = 'NASA()'
            selected, _ = processor.select_thermo_lib_species(species=[oh], output_dict=output)
            self.assertEqual(selected, [oh])

    def test_select_thermo_lib_species_prefers_the_verified_isomorph(self):
        """A not verified species does not displace an isomorphic verified one from the thermo library."""
        oh_1, oh_2 = ARCSpecies(label='OH_1', smiles='[OH]'), ARCSpecies(label='OH_2', smiles='[OH]')
        for spc in [oh_1, oh_2, self.h2o]:
            spc.thermo.data = 'NASA()'
        output = {'OH_1': {'conformer_verified': False, 'conformer_verified_cause': self.cause},
                  'OH_2': {'conformer_verified': True}}
        selected, comments = processor.select_thermo_lib_species(species=[oh_1, oh_2], output_dict=output)
        self.assertEqual(selected, [oh_2])
        selected, comments = processor.select_thermo_lib_species(species=[oh_1, oh_2], output_dict=output,
                                                                 allow_not_verified=True)
        self.assertEqual(selected, [oh_2])
        self.assertEqual(comments, dict())
        selected, comments = processor.select_thermo_lib_species(species=[oh_1, self.h2o], output_dict=output,
                                                                 allow_not_verified=True)
        self.assertEqual(selected, [self.h2o, oh_1])
        self.assertIn('OH_1', comments)
        oh_2.include_in_thermo_lib = False
        selected, _ = processor.select_thermo_lib_species(species=[oh_1, oh_2], output_dict=output,
                                                          allow_not_verified=True)
        self.assertEqual(selected, [oh_1])

    def test_select_thermo_lib_species_with_atom_energies_of_another_method(self):
        """The comment has both reasons, and a species with a mismatch does not displace an isomorphic one without."""
        oh_1, oh_2 = ARCSpecies(label='OH_1', smiles='[OH]'), ARCSpecies(label='OH_2', smiles='[OH]')
        oh_1.thermo.data = oh_2.thermo.data = 'NASA()'
        mismatches = {'OH_1': {'sp_method': 'gfn2', 'aec_method': 'cbs-qb3'}, 'OH_2': None}
        not_verified = {'OH_1': {'conformer_verified': False, 'conformer_verified_cause': self.cause}}
        selected, comments = processor.select_thermo_lib_species(species=[oh_1], output_dict=not_verified,
                                                                 allow_not_verified=True, aec_mismatches=mismatches)
        self.assertEqual(selected, [oh_1])
        self.assertTrue(comments['OH_1'].startswith('ATOM ENERGIES OF ANOTHER METHOD: '))
        self.assertTrue(comments['OH_1'].endswith(f' NOT VERIFIED: {self.cause}'))
        for allow in [True, False]:
            with self.subTest(allow=allow):
                selected, comments = processor.select_thermo_lib_species(
                    species=[oh_1, oh_2], output_dict=dict(), allow_not_verified=allow, aec_mismatches=mismatches)
                self.assertEqual((selected, comments), ([oh_2], dict()))


    def test_remove_gated_out_library(self):
        """A library left from an earlier run is removed only when this run's entries were all gated out."""
        libraries_path = tempfile.mkdtemp(prefix='arc_test_gated_out_libraries_')
        lib_path = os.path.join(libraries_path, 'thermo')
        self.addCleanup(shutil.rmtree, libraries_path, ignore_errors=True)
        processor.remove_gated_out_library(libraries_path=libraries_path, library='thermo', gated_out=True)
        self.assertFalse(os.path.isdir(lib_path))
        os.makedirs(lib_path)
        processor.remove_gated_out_library(libraries_path=libraries_path, library='thermo', gated_out=False)
        self.assertTrue(os.path.isdir(lib_path))
        processor.remove_gated_out_library(libraries_path=libraries_path, library='kinetics', gated_out=True)
        self.assertTrue(os.path.isdir(lib_path))
        processor.remove_gated_out_library(libraries_path=libraries_path, library='thermo', gated_out=True)
        self.assertFalse(os.path.isdir(lib_path))

    def test_remove_gated_out_library_moves_a_partly_removed_thermo_library_aside(self):
        """A stale thermo library whose removal fails part-way leaves nothing at the path T3 reads"""
        libraries_path = tempfile.mkdtemp(prefix='arc_test_stuck_thermo_lib_')
        self.addCleanup(shutil.rmtree, libraries_path, ignore_errors=True)
        lib_path = make_stale_library(libraries_path, 'thermo', ['stuck.py', 'species_dictionary.txt'])
        with patch('arc.processor.shutil.rmtree', side_effect=remove_one_file_then_fail), \
                self.assertLogs('arc', level='ERROR') as logs:
            processor.remove_gated_out_library(libraries_path=libraries_path, library='thermo', gated_out=True)
        self.assertFalse(os.path.exists(lib_path))
        stale = [name for name in os.listdir(libraries_path) if name.startswith('thermo.stale-')]
        self.assertEqual(len(stale), 1)
        self.assertTrue(any('thermo' in line and lib_path in line for line in logs.output))

    def test_remove_gated_out_library_fails_when_the_thermo_library_cannot_be_moved(self):
        """A stale thermo library that can be neither removed nor moved ends the run failed"""
        libraries_path = tempfile.mkdtemp(prefix='arc_test_stuck_thermo_lib_')
        self.addCleanup(shutil.rmtree, libraries_path, ignore_errors=True)
        make_stale_library(libraries_path, 'thermo', ['stuck.py'])
        with patch('arc.processor.shutil.rmtree', side_effect=OSError('rmtree failed')), \
                patch('arc.processor.os.rename', side_effect=OSError('rename failed')) as rename, \
                self.assertRaisesRegex(OSError, 'rename failed'):
            processor.remove_gated_out_library(libraries_path=libraries_path, library='thermo', gated_out=True)
        rename.assert_called_once()


class TestStaleThermoLibrary(unittest.TestCase):
    """
    The thermo library of a previous session, after a session whose thermo step gives nothing to write.
    """

    def run_project(self, species: list, outputs: list, thermo: dict | None = None, converged: bool = True,
                    compute_thermo: bool = True, reactions: list | tuple = (),
                    warning: str = 'removing the thermo library', **options) -> tuple[str, dict, list]:
        """
        Run ``process_arc_project()`` with a stand-in for Arkane and an old thermo library in place.

        Args:
            species (list): The ARCSpecies objects of the project.
            outputs (list): The output.py content of each expected Arkane run.
            thermo (dict, optional): What the thermo-saving script writes, ``None`` if it writes nothing.
            converged (bool, optional): Whether the species converged.
            compute_thermo (bool, optional): Whether the project computes thermo.
            reactions (list, optional): The ARCReaction objects of the project.
            warning (str, optional): A part of the warnings to return.
            options: More arguments of ``process_arc_project()``.

        Returns:
            tuple[str, dict, list]: The library path, the output dictionary, and the texts of the warnings with
                ``warning`` in them.
        """
        project_directory = tempfile.mkdtemp(prefix='arc_test_stale_thermo_lib_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        lib_path = make_stale_library(os.path.join(project_directory, 'output', 'RMG libraries'), 'thermo', ['old.py'])
        output_dict = {spc.label: {**ic3h7_output_entry(), 'convergence': converged} for spc in species}
        arkane = FakeArkaneRun(outputs, stderr=ARKANE_FAILURE_STDERR)

        def execute(command, **kwargs):
            if thermo is not None and 'save_arkane_thermo.py' in command:
                save_yaml_file(os.path.join(arkane.arkane_dirs[-1], 'thermo.yaml'), thermo)
            return arkane(command, **kwargs)

        with patch('arc.statmech.arkane.execute_command', side_effect=execute), \
                patch('arc.processor.plotter.save_kinetics_lib'), patch('arc.statmech.arkane.plotter.log_kinetics'), \
                self.assertLogs('arc', level='DEBUG') as logs:
            logging.getLogger('arc').debug('assertLogs needs one record')
            processor.process_arc_project(thermo_adapter='arkane', kinetics_adapter='arkane', project='new',
                                          project_directory=project_directory, output_dict=output_dict,
                                          species_dict={spc.label: spc for spc in species}, sp_level=Level('gfn2'),
                                          compute_thermo=compute_thermo, compare_to_rmg=False, reactions=reactions,
                                          **options)
        self.assertEqual(len(arkane.arkane_dirs), len(outputs))
        return lib_path, output_dict, [record.getMessage() for record in logs.records
                                       if record.levelno == logging.WARNING and warning in record.getMessage()]

    def run_marked_project(self, labels: list, **options) -> tuple[str, list]:
        """
        Run a project whose thermo step works, in which ``marked`` has atom energies of another method.

        Args:
            labels (list): The labels of the species, of ``good`` and ``marked``.
            options: More arguments of ``run_project()``.

        Returns:
            tuple[str, list]: The library path, and the texts of the warnings.
        """
        def get_aec_mismatch(spc: ARCSpecies) -> dict | None:
            has_mismatch = spc.label == 'marked' and spc.thermo.H298 is not None
            return {'sp_method': 'gfn2', 'aec_method': 'cbs-qb3'} if has_mismatch else None

        marked = ARCSpecies(label='marked', smiles='CCC')
        marked.e_elect = 150.1
        lib_path, _, warnings = self.run_project(
            [{'good': make_ic3h7('good'), 'marked': marked}[label] for label in labels],
            outputs=[''.join(arkane_conformer_block(label, 11.0) + arkane_thermo_block(label) for label in labels)],
            thermo={label: {'H298': 90.0, 'S298': 290.0, 'data': 'NASA()'} for label in labels},
            get_aec_mismatch=get_aec_mismatch, **options)
        return lib_path, warnings

    @staticmethod
    def read_long_descriptions(lib_path: str) -> dict:
        """Return the ``longDesc`` of each entry of the thermo library of the run, by label."""
        with open(os.path.join(lib_path, 'new.py')) as f:
            return dict(re.findall(r'label = "(\w+)".*?longDesc = u"""\n(.*?)\n""",\n\)', f.read(), re.DOTALL))

    def test_atom_energies_of_another_method_leave_a_species_out(self):
        """The library holds the other species only, and one warning names the species, both methods and the input"""
        lib_path, warnings = self.run_marked_project(['marked', 'good'], warning='cbs-qb3')
        self.assertEqual(list(self.read_long_descriptions(lib_path)), ['good'])
        self.assertEqual(len(warnings), 1)
        for text in ['marked', 'gfn2', 'allow_not_verified_in_libraries']:
            self.assertIn(text, warnings[0])

    def test_atom_energies_of_another_method_are_named_in_the_entry(self):
        """With the input that allows it, the species is written, and its entry starts with the mark"""
        lib_path, warnings = self.run_marked_project(['marked', 'good'], warning='cbs-qb3',
                                                     allow_not_verified_in_libraries=True)
        entries = self.read_long_descriptions(lib_path)
        self.assertEqual(sorted(entries), ['good', 'marked'])
        mark = entries['marked'].splitlines()[0]
        self.assertTrue(mark.startswith('ATOM ENERGIES OF ANOTHER METHOD: '), mark)
        for text in ['gfn2', 'cbs-qb3', 'H298 is not an enthalpy of formation']:
            self.assertIn(text, mark)
        self.assertNotIn('ATOM ENERGIES', entries['good'])
        self.assertEqual(len(warnings), 1)

    def test_atom_energies_of_another_method_remove_the_old_library(self):
        """The only species has a mismatch: the old thermo library is removed with a warning"""
        lib_path, warnings = self.run_marked_project(['marked'])
        self.assertFalse(os.path.exists(lib_path))
        self.assertEqual(len(warnings), 1)

    def test_a_rate_has_no_bond_corrections(self):
        """In a project with bond corrections, Arkane uses them for the thermo and not for the rate"""
        rxn = make_ic3h7_reaction(0)
        rxn.family = 'intra_H_migration'
        with patch('arc.statmech.arkane.get_arkane_model_chemistry', return_value="LevelOfTheory('cbs-qb3')"):
            lib_path, _, _ = self.run_project(rxn.r_species + rxn.p_species + [rxn.ts_species], outputs=['', ''],
                                              reactions=[rxn], bac_type='p')
        for step, used in [('kinetics', False), ('thermo', True)]:
            with self.subTest(step=step), open(os.path.normpath(os.path.join(
                    lib_path, '..', '..', '..', 'calcs', 'statmech', step, 'input.py'))) as f:
                self.assertIn(f'\nuseBondCorrections = {used}\n', f.read())

    def test_a_failed_thermo_step_removes_the_old_library(self):
        """The thermo step fails for every species: the old thermo library is removed with a warning"""
        lib_path, output_dict, warnings = self.run_project([make_ic3h7('A'), make_ic3h7('B')], outputs=[''])
        self.assertEqual([output_dict[label][STATMECH_FAILURE_KEY]['step'] for label in 'AB'], ['thermo', 'thermo'])
        self.assertFalse(os.path.exists(lib_path))
        self.assertEqual(len(warnings), 1)

    def test_a_thermo_script_without_a_result_removes_the_old_library(self):
        """Arkane works, but the script that reads its thermo gives nothing: the old thermo library is removed"""
        lib_path, output_dict, warnings = self.run_project(
            [make_ic3h7('A')], outputs=[arkane_conformer_block('A', 11.0) + arkane_thermo_block('A')])
        self.assertIsNone(output_dict['A'][STATMECH_FAILURE_KEY])
        self.assertFalse(os.path.exists(lib_path))
        self.assertEqual(len(warnings), 1)

    def test_a_partly_failed_thermo_step_writes_the_library_of_this_session(self):
        """The thermo step fails for one of two species: the new library holds the other one only"""
        failed = ARCSpecies(label='failed', smiles='CCC')
        failed.e_elect = 150.1
        lib_path, output_dict, warnings = self.run_project(
            [make_ic3h7('good'), failed], outputs=[arkane_conformer_block('good', 11.0) + arkane_thermo_block('good')],
            thermo={'good': {'H298': 90.0, 'S298': 290.0, 'data': 'NASA()'}})
        self.assertEqual(output_dict['failed'][STATMECH_FAILURE_KEY]['step'], 'thermo')
        self.assertEqual(sorted(os.listdir(lib_path)), ['new.py', 'species_dictionary.txt'])
        with open(os.path.join(lib_path, 'new.py')) as f:
            content = f.read()
        self.assertIn('label = "good"', content)
        self.assertNotIn('failed', content)
        self.assertEqual(warnings, list())

    def test_the_old_library_stays_without_a_thermo_step_for_it(self):
        """No thermo step ran for a species meant for the library: the old thermo library stays"""
        not_for_lib, e0_only = make_ic3h7('A'), make_ic3h7('A')
        not_for_lib.include_in_thermo_lib, e0_only.e0_only = False, True
        for case, kwargs in {'not converged': dict(species=[make_ic3h7('A')], outputs=[], converged=False),
                             'thermo off': dict(species=[make_ic3h7('A')], outputs=[], compute_thermo=False),
                             'E0 only': dict(species=[e0_only], outputs=['']),
                             'not for the library': dict(species=[not_for_lib], outputs=[''])}.items():
            with self.subTest(case=case):
                lib_path, _, warnings = self.run_project(**kwargs)
                self.assertEqual(os.listdir(lib_path), ['old.py'])
                self.assertEqual(warnings, list())

    def run_rate_step(self, outputs: list, compute_thermo: bool = False) -> dict:
        """Process R0 <=> P0, each record with an older E0, and return the E0 and the mark's step of each record."""
        rxn = make_ic3h7_reaction(0)
        rxn.family = 'intra_H_migration'
        records = rxn.r_species + rxn.p_species + [rxn.ts_species]
        for spc in records:
            spc.e0 = 9999.0
        _, output_dict, _ = self.run_project(records, outputs, compute_thermo=compute_thermo, reactions=[rxn])
        return {spc.label: (spc.e0, *get_mark_steps(output_dict, [spc.label])) for spc in records}

    def test_a_failed_kinetics_step_leaves_no_older_e0(self):
        """With thermo off, a kinetics step that fails clears and marks its wells and its TS."""
        self.assertEqual(self.run_rate_step(outputs=['']),
                         {'R0': (None, 'kinetics'), 'P0': (None, 'kinetics'), 'TS0': (None, 'kinetics')})

    def test_a_kinetics_step_that_works_sets_the_e0_of_its_records(self):
        """With thermo off, the wells and the TS have the E0 of the output.py of the kinetics step, and no mark."""
        output = ''.join(arkane_conformer_block(label, e0) for label, e0 in [('R0', 11.0), ('P0', 12.0), ('TS0', 99.0)])
        self.assertEqual(self.run_rate_step(outputs=[output + arkane_kinetics_block('R0 <=> P0')]),
                         {'R0': (11.0, None), 'P0': (12.0, None), 'TS0': (99.0, None)})

    def test_a_thermo_step_after_a_failed_kinetics_step_sets_the_e0_of_the_wells(self):
        """The thermo step that follows a failed kinetics step works: only the TS keeps the mark."""
        output = ''.join(arkane_conformer_block(label, e0) + arkane_thermo_block(label)
                         for label, e0 in [('R0', 21.0), ('P0', 22.0)])
        self.assertEqual(self.run_rate_step(outputs=['', output], compute_thermo=True),
                         {'R0': (21.0, None), 'P0': (22.0, None), 'TS0': (None, 'kinetics')})


class TestCheckRmgDatabaseFolder(unittest.TestCase):
    """ARC compares its database folder with the one in the settings of RMG's environment."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix='arc_test_database_folder_')
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        self.folder, self.other = os.path.join(self.tmp_dir, 'database'), os.path.join(self.tmp_dir, 'other')
        for folder in (self.folder, self.other):
            os.makedirs(os.path.join(folder, 'input'))

    def check(self, answer: tuple | Exception, arc_folder: str | None) -> tuple[str, list[str]]:
        """
        Run check_rmg_database_folder() with a stand-in for the RMG child.

        Args:
            answer (tuple | Exception): What execute_command() returns or raises.
            arc_folder (str | None): ARC's ``RMG_DB_PATH``.

        Returns:
            tuple[str, list[str]]: The word, and the text of each record of level WARNING or above.
        """
        with patch.dict(processor.settings, {'RMG_DB_PATH': arc_folder}), \
                patch('arc.processor.execute_command', side_effect=[answer]), \
                self.assertLogs('arc', level=logging.DEBUG) as logs:
            processor.logger.debug('check_rmg_database_folder() starts')
            word = processor.check_rmg_database_folder()
        return word, [record.getMessage() for record in logs.records if record.levelno >= logging.WARNING]

    def test_equal_folders(self):
        """Test that equal folders give no warning, also with other lines in the output before the path"""
        self.assertEqual(self.check((['a greeting', self.folder, ''], [], 0), self.folder), ('same', []))

    def test_two_spellings_of_one_folder(self):
        """Test that a link to the folder and its input folder are the same folder, whichever side has them"""
        link = os.path.join(self.tmp_dir, 'link')
        os.symlink(self.folder, link)
        for spelling in (link, os.path.join(self.folder, 'input'), os.path.join(link, 'input')):
            with self.subTest(spelling=spelling):
                self.assertEqual(self.check(([spelling], [], 0), self.folder), ('same', []))
                self.assertEqual(self.check(([self.folder], [], 0), spelling), ('same', []))

    def test_two_folders(self):
        """Test that two folders give one warning, which names both"""
        word, warnings = self.check(([self.other], [], 0), self.folder)
        self.assertEqual((word, len(warnings)), ('different', 1))
        self.assertIn(self.folder, warnings[0])
        self.assertIn(self.other, warnings[0])

    def test_no_answer(self):
        """Test that each way to get no answer gives one warning and no exception"""
        for case, answer, arc_folder in [('status 1', ([self.folder], [], 1), self.folder),
                                         ('timeout', TimeoutError('too long'), self.folder),
                                         ('no start', FileNotFoundError('/bin/bash'), self.folder),
                                         ('no output', ([], [], 0), self.folder),
                                         ('no absolute path', (['database/input'], [], 0), self.folder),
                                         ('no RMG_DB_PATH', ([self.folder], [], 0), None)]:
            with self.subTest(case=case):
                word, warnings = self.check(answer, arc_folder)
                self.assertEqual((word, len(warnings)), ('not known', 1))
                self.assertIn('Could not compare', warnings[0])


def make_stale_library(libraries_path: str, library: str, file_names: list[str]) -> str:
    """
    Write a library folder as a previous session would leave it.

    Args:
        libraries_path (str): The path of the RMG libraries directory.
        library (str): The library directory name.
        file_names (list[str]): The files to write in it.

    Returns:
        str: The library path.
    """
    lib_path = os.path.join(libraries_path, library)
    os.makedirs(lib_path)
    for file_name in file_names:
        with open(os.path.join(lib_path, file_name), 'w') as f:
            f.write('# written by a previous session\n')
    return lib_path


def remove_one_file_then_fail(path: str) -> None:
    """
    Stand in for ``shutil.rmtree`` that removes one file and then fails, as a removal that stops part-way.

    Args:
        path (str): The directory to remove.
    """
    os.remove(os.path.join(path, sorted(os.listdir(path))[0]))
    raise OSError(f'Permission denied: {path}')


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
