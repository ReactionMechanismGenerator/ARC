#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.lot module
"""

import os
import unittest
import unittest.mock

import yaml

from arc.common import ARC_PATH, normalize_name, read_yaml_file
from arc.level import (ESS_METHOD_SPELLINGS,
                       HYPHEN_SENSITIVE_METHODS,
                       Level,
                       adaptive_levels_as_list,
                       append_irc_log_entry,
                       assign_frequency_scale_factor,
                       find_freq_scale_factor_key,
                       get_freq_level_for_composite_method,
                       get_ess_method_spelling,
                       get_ess_method_spellings,
                       get_freq_scale_factor_key,
                       level_as_plain_dict,
                       set_recorded_irc_level,
                       set_recorded_irc_log_level,
                       set_recorded_level,
                       read_ess_methods,
                       )
from arc.settings.settings import default_levels_of_theory as repo_default_levels_of_theory


class TestLevel(unittest.TestCase):
    """
    Contains unit tests for the ARC Level class
    """

    def test_level(self):
        """Test setting up Level"""
        level_1 = Level(method='b3lyp', basis='def2tzvp', auxiliary_basis='aug-def2-svp',
                        dispersion='gd3bj', software='gaussian')
        self.assertEqual(level_1.method, 'b3lyp')
        self.assertEqual(level_1.basis, 'def2tzvp')
        self.assertEqual(level_1.auxiliary_basis, 'aug-def2-svp')
        self.assertEqual(level_1.dispersion, 'gd3bj')
        self.assertEqual(level_1.software, 'gaussian')
        self.assertEqual(str(level_1),
                         "b3lyp/def2tzvp, auxiliary_basis: aug-def2-svp, dispersion: gd3bj, software: gaussian")
        self.assertEqual(level_1.simple(), "b3lyp/def2tzvp")

    def test_deduce_software(self):
        """Test deducing an ESS by the level"""
        self.assertEqual(Level(method='B3LYP', basis='6-311g+(d,f)').software, 'gaussian')
        level_1 = Level(method='B3LYP/6-311g+(d,f)')
        level_1.deduce_software(job_type='onedmin')
        self.assertEqual(level_1.software, 'onedmin')
        self.assertEqual(Level(method='b3lyp', basis='6-311g+(d,f)').software, 'gaussian')
        level_2 = Level(method='b3lyp', basis='6-311g+(d,f)')
        level_2.deduce_software(job_type='orbitals')
        self.assertEqual(level_2.software, 'qchem')
        self.assertEqual(Level(method='B3LYP', basis='6-311g+(d,f)').software, 'gaussian')
        level_3 = Level(method='B3LYP', basis='6-311g+(d,f)')
        level_3.deduce_software(job_type='irc')
        self.assertEqual(level_3.software, 'gaussian')
        for kwargs, software_before in ((dict(method='wb97x-d', basis='def2-tzvp'), 'qchem'),
                                        (dict(method='m06-2x', basis='def2-tzvp'), 'qchem'),
                                        (dict(method='wb97x-d', basis='def2-tzvp', software='qchem'), 'qchem'),
                                        (dict(method='b3lyp', basis='6-311g+(d,f)'), 'gaussian')):
            with self.subTest(kwargs=kwargs):
                level_irc = Level(**kwargs)
                self.assertEqual(level_irc.software, software_before)
                level_irc.deduce_software(job_type='irc')
                self.assertEqual(level_irc.software, software_before)
        for software, software_after in (('molpro', 'gaussian'), ('orca', 'orca')):
            with self.subTest(software=software):
                level_irc = Level(method='wb97x-d', basis='def2-tzvp', software=software)
                self.assertEqual(level_irc.software, software)
                level_irc.deduce_software(job_type='irc')
                self.assertEqual(level_irc.software, software_after)
        for method, software, expected in [('wb97x-d3', 'orca', 'orca'),
                                           ('b3lyp', 'gaussian', 'gaussian'),
                                           ('b3lyp', None, 'gaussian'),
                                           ('wb97xd', None, 'gaussian'),
                                           ('cbs-qb3', 'orca', 'gaussian')]:
            level = Level(method=method, basis=None if method == 'cbs-qb3' else 'def2-tzvp', software=software)
            level.deduce_software(job_type='irc')
            self.assertEqual(level.software, expected, msg=f'{method} with software {software}')
        self.assertEqual(Level(method='DLPNO-CCSD(T)', basis='def2-tzvp').software, 'orca')
        self.assertEqual(Level(method='PM6').software, 'gaussian')
        self.assertEqual(Level(method='HF').software, 'gaussian')
        self.assertEqual(Level(method='CCSD(T)-F12', basis='aug-cc-pVTZ').software, 'molpro')
        self.assertEqual(Level(method='CISD', basis='aug-cc-pVTZ').software, 'molpro')
        self.assertEqual(Level(method='b3lyp', basis='6-311g+(d,f)').software, 'gaussian')
        self.assertEqual(Level(method='wb97x-d', basis='def2-tzvp').software, 'qchem')
        self.assertEqual(Level(method='wb97xd', basis='def2-tzvp').software, 'gaussian')
        self.assertEqual(Level(method='b97', basis='def2-tzvp').software, 'gaussian')
        self.assertEqual(Level(method='m06-2x', basis='def2-tzvp').software, 'qchem')
        self.assertEqual(Level(method='m062x', basis='def2-tzvp').software, 'gaussian')
        self.assertEqual(Level(method='b3p86', basis='6-311g+(d,f)').software, 'terachem')
        self.assertEqual(Level(method='new', basis='new', args={'keywords': {'general': 'iop(99/33=1)'}}).software,
                         'gaussian')
        self.assertEqual(Level(method='uma').software, 'ase')
        self.assertEqual(Level(method='uma-s-1p1').software, 'ase')
        self.assertEqual(Level(method='uma-s-1p2').software, 'ase')
        self.assertEqual(Level(method='uma-m-1p1').software, 'ase')
        level_uma = Level(method='uma')
        level_uma.deduce_software(job_type='irc')  # UMA must stay on 'ase', not fall through to Gaussian
        self.assertEqual(level_uma.software, 'ase')

    def test_deduce_software_raises_for_a_levels_ess_phrase_of_an_unsupported_ess(self):
        """Test that a level whose method or basis matches a levels_ess phrase of a program that is not in
        supported_ess raises, naming the phrase, the program and the fix, with the spelling of an ESS in
        supported_ess where ESS_METHOD_SPELLINGS has one"""
        cluster_ess = ['gaussian', 'molpro', 'orca']
        for kwargs, phrase, ess, software, respelling in (
                (dict(method='m06-2x', basis='def2tzvp'), 'm06-2x', 'qchem', 'gaussian',
                 "'gaussian' writes this functional 'm062x'."),
                (dict(method='pbe0', basis='def2tzvp'), 'pbe', 'terachem', 'gaussian',
                 "'gaussian' writes this functional 'pbe1pbe'."),
                (dict(method='casscf', basis='cc-pvdz'), 'casscf', 'cfour', '<program>', None)):
            with self.subTest(phrase=phrase):
                with unittest.mock.patch('arc.level.supported_ess', cluster_ess):
                    with self.assertRaises(ValueError) as context:
                        Level(**kwargs)
                message = str(context.exception)
                self.assertIn(f"The method '{kwargs['method']}' matches the phrase '{phrase}'", message)
                self.assertIn(f"assigns to '{ess}'", message)
                self.assertIn(f'is not in supported_ess {cluster_ess}', message)
                self.assertIn('Set the software explicitly in this level of theory in the input file, e.g. '
                              f"{{'method': '{kwargs['method']}', 'basis': '{kwargs['basis']}', "
                              f"'software': '{software}'}}", message)
                ending = respelling or ', where <program> is one of supported_ess.'
                self.assertEqual(message[-len(ending):], ending)
                if respelling is None:
                    self.assertNotIn('writes this functional', message)

    def test_deduce_software_raises_without_a_respelling_for_a_basis_match(self):
        """Test that a basis that matches a levels_ess phrase of an unsupported program gets no respelling"""
        with unittest.mock.patch('arc.level.supported_ess', ['gaussian', 'orca']):
            with self.assertRaises(ValueError) as context:
                Level(method='wb97x-d', basis='cc-pvpz')
        message = str(context.exception)
        self.assertIn("The basis 'cc-pvpz' matches the phrase 'vpz' that levels_ess in settings assigns to 'molpro'",
                      message)
        self.assertNotIn('writes this functional', message)

    def test_deduce_software_with_an_unsupported_levels_ess_phrase_and_an_explicit_software(self):
        """Test that a level whose software is given explicitly does not raise for a levels_ess phrase of a program
        that is not in supported_ess, and stores the method in the spelling of its software"""
        with unittest.mock.patch('arc.level.supported_ess', ['gaussian', 'molpro', 'orca']):
            level = Level(method='m06-2x', basis='def2tzvp', software='gaussian')
            self.assertEqual(Level(method='m062x', basis='def2tzvp').software, 'gaussian')
        self.assertEqual(level.software, 'gaussian')
        self.assertEqual(level.method, 'm062x')

    def test_a_level_that_does_not_check_levels_ess_keeps_the_phrase_program(self):
        """Test that a level made with check_levels_ess=False is assigned the program of a levels_ess phrase that is
        not in supported_ess, without raising, and that its copy and dictionary do the same"""
        with unittest.mock.patch('arc.level.supported_ess', ['gaussian', 'molpro', 'orca']):
            level = Level(repr='m06-2x/def2tzvp', check_levels_ess=False)
            self.assertEqual(level.software, 'qchem')
            self.assertEqual(level.method, 'm06-2x')
            self.assertNotIn('check_levels_ess', level.as_dict())
            self.assertEqual(level.copy(), level)
            with self.assertRaises(ValueError):
                Level(repr='m06-2x/def2tzvp')

    def test_ess_method_spellings(self):
        """Test that every entry of ESS_METHOD_SPELLINGS has distinct lowercase spellings that belong to no other
        entry, and that each spelling converts to every other ESS spelling of the entry and back"""
        all_spellings = [spelling for spellings in ESS_METHOD_SPELLINGS for spelling in spellings.values()]
        self.assertEqual(len(all_spellings), len(set(all_spellings)))
        for spellings in ESS_METHOD_SPELLINGS:
            with self.subTest(spellings=spellings):
                self.assertGreater(len(spellings), 1)
                for spelling in spellings.values():
                    self.assertEqual(spelling, spelling.lower())
                    self.assertEqual(get_ess_method_spellings(spelling.upper()), spellings)
                    for software, expected in spellings.items():
                        self.assertEqual(get_ess_method_spelling(spelling, software), expected)
                        self.assertEqual(get_ess_method_spelling(expected, software), expected)
                        for other_software, other in spellings.items():
                            self.assertEqual(
                                get_ess_method_spelling(get_ess_method_spelling(spelling, other_software), software),
                                expected)

    def test_get_ess_method_spelling(self):
        """Test the spelling of methods with no entry, of ESS an entry has no spelling for, and of no software"""
        self.assertEqual(get_ess_method_spelling('M06-2X', 'Gaussian'), 'm062x')
        self.assertEqual(get_ess_method_spelling('m06-2x', 'orca'), 'm06-2x')
        self.assertEqual(get_ess_method_spelling('m06-2x', None), 'm06-2x')
        self.assertEqual(get_ess_method_spelling('wb97x-d3', 'gaussian'), 'wb97x-d3')
        self.assertEqual(get_ess_method_spelling('b97-d3', 'gaussian'), 'b97-d3')
        self.assertEqual(get_ess_method_spelling('B3LYP', 'qchem'), 'B3LYP')
        self.assertIsNone(get_ess_method_spelling(None, 'gaussian'))
        self.assertEqual(get_ess_method_spellings('b3lyp'), dict())

    def test_a_level_stores_the_spelling_of_its_software(self):
        """Test that the method is stored in the spelling of the software, whether given, deduced, or reloaded from
        a dictionary written in another spelling, and that the frequency scale factor is found for it"""
        level = Level(method='M06-2X', basis='def2tzvp', software='gaussian')
        self.assertEqual(level.method, 'm062x')
        self.assertEqual(str(level), 'm062x/def2tzvp, software: gaussian')
        self.assertEqual(level, Level(repr='m062x/def2tzvp'))
        self.assertEqual(assign_frequency_scale_factor(level), 0.984)
        self.assertEqual(Level(repr={'method': 'm06-2x', 'basis': 'def2tzvp', 'software': 'gaussian'}).method,
                         'm062x')
        self.assertEqual(level.copy().method, 'm062x')
        self.assertEqual(Level(method='pbe0', basis='def2tzvp', software='gaussian').method, 'pbe1pbe')
        self.assertEqual(Level(method='m062x', basis='def2tzvp', software='qchem').method, 'm06-2x')
        self.assertEqual(Level(method='m06-2x', basis='def2tzvp', software='orca').method, 'm06-2x')
        self.assertEqual(Level(method='m06-2x', basis='def2tzvp').method, 'm06-2x')

    def test_a_software_set_by_the_job_type_stores_its_spelling(self):
        """Test that an IRC level moved to Gaussian stores the method in the Gaussian spelling"""
        level = Level(method='wb97x-d', basis='def2tzvp', software='molpro')
        self.assertEqual(level.method, 'wb97x-d')
        level.deduce_software(job_type='irc')
        self.assertEqual(level.software, 'gaussian')
        self.assertEqual(level.method, 'wb97xd')

    def test_compatible_ess_by_the_spelling_of_the_ess(self):
        """Test that a method that only another ESS lists as written is compatible with an ESS that lists it in its
        own spelling, and is deduced to that ESS in its spelling, while an ESS that lists it as written is preferred"""
        self.assertEqual(Level(method='wb97x-d', basis='def2tzvp').software, 'qchem')
        with unittest.mock.patch('arc.level.supported_ess', ['gaussian', 'molpro', 'orca']):
            level = Level(method='wb97x-d', basis='def2tzvp')
        self.assertEqual(level.compatible_ess, ['gaussian'])
        self.assertEqual(level.software, 'gaussian')
        self.assertEqual(level.method, 'wb97xd')

    def test_software_is_chosen_from_the_available_ess(self):
        """Test that a level that states no software gets one of the available ESS that can run its method, spelled
        as that ESS spells it, whichever way the level is given"""
        for repr_, available_ess, software, method in (
                ('wb97x-d3/def2-tzvp', ['orca'], 'orca', 'wb97x-d3'),
                ('wb97xd3/def2-tzvp', ['orca'], 'orca', 'wb97x-d3'),
                ('wb97x-d3/def2-tzvp', ['qchem'], 'qchem', 'wb97x-d3'),
                ('wb97xd3/def2-tzvp', ['qchem'], 'qchem', 'wb97x-d3'),
                ('wb97xd3/def2-tzvp', ['terachem'], 'terachem', 'wb97xd3'),
                ('tpss/def2-tzvp', ['gaussian', 'orca'], 'orca', 'tpss'),
                ('wb97x-d4/def2-tzvp', ['orca'], 'orca', 'wb97x-d4'),
                ('wb97x-d3/def2-tzvp', ['gaussian', 'orca'], 'orca', 'wb97x-d3'),
                ('wb97x-d3/def2-tzvp', ['orca', 'qchem'], 'qchem', 'wb97x-d3'),
                ('wb97xd/def2tzvp', ['gaussian', 'orca'], 'gaussian', 'wb97xd'),
                ('wb97xd/def2tzvp', ['qchem'], 'qchem', 'wb97x-d'),
                ('m06-2x/def2-tzvp', ['gaussian', 'orca'], 'gaussian', 'm062x'),
                ('b3lyp/def2-tzvp', ['orca'], 'orca', 'b3lyp'),
                ('pbe/def2-tzvp', ['orca'], 'orca', 'pbe'),
                ('ccsd(t)/cc-pvtz', ['gaussian', 'orca'], 'gaussian', 'ccsd(t)'),
                ('ccsd(t)/cc-pvtz', ['orca', 'molpro'], 'molpro', 'ccsd(t)')):
            with self.subTest(repr=repr_, available_ess=available_ess):
                for level in (Level(repr=repr_, available_ess=available_ess),
                              Level(method=repr_.split('/')[0], basis=repr_.split('/')[1],
                                    available_ess=available_ess),
                              Level(repr={'method': repr_.split('/')[0], 'basis': repr_.split('/')[1]},
                                    available_ess=available_ess)):
                    self.assertEqual(level.software, software)
                    self.assertEqual(level.method, method)
        level = Level(repr={'method': 'dlpno-ccsd(t)', 'basis': 'def2-tzvp', 'solvation_method': 'smd',
                            'solvent': 'water', 'solvation_scheme_level': 'wb97x-d3/def2-tzvp'},
                      available_ess=['orca'])
        self.assertEqual(level.solvation_scheme_level.software, 'orca')

    def test_the_available_ess_and_the_method_spellings_agree(self):
        """Test that a method chosen for an available ESS is in the spelling of ESS_METHOD_SPELLINGS, that a name
        which differs by more than hyphens is found, and that no levels_ess phrase of an ESS that is not in
        supported_ess is raised for if an available ESS can run the method"""
        ess_methods = read_ess_methods()
        for method in sorted({method for methods in ess_methods.values() for method in methods}
                             | {spelling for spellings in ESS_METHOD_SPELLINGS for spelling in spellings.values()}):
            if method in ('adc(2)', 'lt-df-ladc(2)', 'rhf', 'sdq-mp4', 'vpt2'):
                continue
            for ess in ('gaussian', 'qchem'):
                level = Level(method=method, basis='def2-tzvp', available_ess=[ess])
                self.assertEqual(level.method, get_ess_method_spelling(level.method, level.software))
        level = Level(method='pbe1pbe', basis='def2-tzvp', available_ess=['qchem'])
        self.assertEqual((level.software, level.method), ('qchem', 'pbe0'))
        with unittest.mock.patch('arc.level.supported_ess', ['gaussian', 'molpro', 'orca']):
            for method, run, software, spelling in (('m06-2x', ['gaussian'], 'gaussian', 'm062x'),
                                                    ('m06-2x', ['orca'], 'orca', 'm062x'),
                                                    ('pbe0', ['gaussian', 'orca'], 'orca', 'pbe0'),
                                                    ('wb97x-d3', ['gaussian', 'orca'], 'orca', 'wb97x-d3')):
                with self.subTest(method=method, run=run):
                    level = Level(method=method, basis='def2-tzvp', available_ess=run)
                    self.assertEqual((level.software, level.method), (software, spelling))
            for method, run in (('pbe0', ['gaussian']), ('m06-2x', ['molpro'])):
                with self.subTest(method=method, run=run):
                    with self.assertRaises(ValueError):
                        Level(method=method, basis='def2-tzvp', available_ess=run)

    def test_a_stated_software_is_kept_whatever_ess_are_available(self):
        """Test that the available ESS change neither a stated software, nor a level read back from a dictionary"""
        level = Level(repr={'method': 'wb97xd3', 'basis': 'def2-tzvp', 'software': 'qchem'}, available_ess=['orca'])
        self.assertEqual(level.software, 'qchem')
        self.assertEqual(level.method, 'wb97xd3')
        level.deduce_software(job_type='opt', available_ess=['orca'])
        self.assertEqual(level.software, 'qchem')
        stored = Level(repr='wb97x-d3/def2-tzvp')
        self.assertEqual(stored.software, 'qchem')
        for repr_ in (stored.as_dict(), stored):
            self.assertEqual(Level(repr=repr_, available_ess=['orca']), stored)
        self.assertNotIn('available_ess', level.as_dict())

    def test_a_saved_level_without_software_stays_without_one(self):
        """Test that a level saved with no software and an empty compatible_ess list gets no software from the
        available ESS, while the same level with no such list does, and that both survive being saved again"""
        for method, chosen_method in (('tpss', 'tpss'), ('m06-l', 'm06l')):
            fresh = {'method': method, 'basis': 'def2-tzvp'}
            saved = {**fresh, 'method_type': 'dft', 'compatible_ess': list()}
            for available_ess in (['qchem', 'orca'], ['orca']):
                with self.subTest(method=method, available_ess=available_ess):
                    level = Level(repr=saved, available_ess=available_ess)
                    for level in (level, Level(repr=level, available_ess=available_ess),
                                  Level(repr=level.as_dict(), available_ess=available_ess)):
                        self.assertIsNone(level.software)
                        self.assertEqual(level.method, method)
                        self.assertEqual(level.as_dict()['compatible_ess'], list())
                    level = Level(repr=fresh, available_ess=available_ess)
                    for level in (level, Level(repr=level.as_dict(), available_ess=['gaussian'])):
                        self.assertEqual(level.software, 'orca')
                        self.assertEqual(level.method, chosen_method)

    def test_software_when_no_available_ess_can_run_the_method(self):
        """Test that a method no available ESS can run gets the software it gets when no ESS are given, that
        different functionals with one name but for hyphens are not exchanged, and that compatible_ess is obeyed"""
        for repr_, available_ess in (('wb97xd/def2tzvp', ['orca']),
                                     ('ccsd(t)-f12/cc-pvtz-f12', ['orca']),
                                     ('dlpno-ccsd(t)/def2-tzvp', ['gaussian']),
                                     ('cbs-qb3', ['orca']),
                                     ('b97-d3/def2-tzvp', ['gaussian']),
                                     ('wb97x-d3/def2-tzvp', ['terachem']),
                                     ('wb97x-d/def2-tzvp', ['terachem']),
                                     ('b97m-v/def2-tzvp', ['gaussian']),
                                     ('no-such-method/def2-tzvp', ['orca'])):
            with self.subTest(repr=repr_):
                self.assertEqual(Level(repr=repr_, available_ess=available_ess), Level(repr=repr_))
        self.assertNotEqual(Level(method='wb97xd3', basis='def2-tzvp', compatible_ess=['terachem'],
                                  available_ess=['orca']).software, 'orca')

    def test_a_run_keeps_a_program_it_has(self):
        """Test that giving the ESS of a run never moves a level from an ESS the run has to one it lacks, for each
        registered method and unlisted ones, counting a level with no software as one the scheduler puts in an ESS
        of the run, and that the methods listed for ORCA in a run do not change the software when no ESS are given.
        A method with no preferred program raises unless the run has a program for it"""
        ess_methods = read_ess_methods()
        in_run_only = set(ess_methods['orca_in_run'])
        no_preferred_program = {'adc(2)': 'molpro', 'lt-df-ladc(2)': 'molpro', 'vpt2': 'molpro', 'rhf': 'terachem',
                                'sdq-mp4': 'cfour'}
        programs = ('gaussian', 'qchem', 'orca', 'molpro', 'terachem', 'cfour')
        runs = [[ess] for ess in programs] + [['gaussian', 'orca'], ['qchem', 'orca'], ['molpro', 'orca'],
                                              ['cfour', 'orca'], ['gaussian', 'qchem'], ['gaussian', 'molpro']]
        for method in sorted({method for methods in ess_methods.values() for method in methods}
                             | {'no-such-method', 'hse06', 'caspt2', 'tpss0'}):
            for basis in ('def2-tzvp', 'cc-pvtz'):
                if method in no_preferred_program:
                    with self.assertRaises(ValueError):
                        Level(method=method, basis=basis, available_ess=['orca'])
                    program = no_preferred_program[method]
                    self.assertEqual(Level(method=method, basis=basis, available_ess=[program]).software, program)
                    continue
                software = Level(method=method, basis=basis).software
                if method in in_run_only:
                    self.assertNotEqual(software, 'orca', msg=method)
                for run in runs:
                    if software is None or software in run:
                        self.assertIn(Level(method=method, basis=basis, available_ess=run).software, run + [None],
                                      msg=f'{method}/{basis} in {run}')
        for method in ('tpss', 'b97m-v', 'wb97x-d3bj', 'wb97x-d4', 'wb97m-d3bj', 'wb97m-d4'):
            self.assertIsNone(Level(method=method, basis='def2-tzvp').software)

    def test_lower(self):
        """Test the Level.lower() method"""
        level = Level(method='B3LYP',
                      basis='6-311+G(3df,2p)',
                      software='Gaussian',
                      dispersion='empiricaldispersion=Gd3bj',
                      solvation_method='SMD',
                      solvent='Water',
                      args={'KeyWord': 'IOP(99/33=1)'})
        self.assertEqual(level.method, 'b3lyp')
        self.assertEqual(level.basis, '6-311+g(3df,2p)')
        self.assertEqual(level.software, 'gaussian')
        self.assertEqual(level.dispersion, 'empiricaldispersion=gd3bj')
        self.assertEqual(level.solvation_method, 'smd')
        self.assertEqual(level.solvent, 'water')
        self.assertEqual(level.args, {'keyword': {'general': 'iop(99/33=1)'}, 'block': {}})

    def test_set_args_from_string_list_and_invalid(self):
        """Test that string and list args are normalized and that unsupported args raise"""
        level = Level(method='wb97xd', basis='def2tzvp', args='IOP(99/33=1)')
        self.assertEqual(level.args, {'keyword': {'general': 'iop(99/33=1)'}, 'block': {}})
        level = Level(method='wb97xd', basis='def2tzvp', args=['Int=DKH2', 'TightPNO'])
        self.assertEqual(level.args, {'keyword': {'general': 'int=dkh2 tightpno'}, 'block': {}})
        with self.assertRaises(ValueError):
            Level(method='wb97xd', basis='def2tzvp', args=5)
        with self.assertRaises(ValueError):
            Level(method='wb97xd', basis='def2tzvp', args=['ok', 5])

    def test_lower_preserves_case_sensitive_block_args(self):
        """Test that Level.lower() keeps the case of the ASE execution block args (paths, commands, queues)"""
        level = Level(method='UMA',
                      args={'block': {'python': '/home/User/.conda/envs/UMA_env/bin/python',
                                      'env_setup': 'module load CUDA/12.1; conda activate UMA_env',
                                      'queue': 'GPU_Long',
                                      'general': 'Extra Block'}})
        self.assertEqual(level.method, 'uma')
        self.assertEqual(level.args['block']['python'], '/home/User/.conda/envs/UMA_env/bin/python')
        self.assertEqual(level.args['block']['env_setup'], 'module load CUDA/12.1; conda activate UMA_env')
        self.assertEqual(level.args['block']['queue'], 'GPU_Long')
        # a non-execution block arg is still lowercased as before
        self.assertEqual(level.args['block']['general'], 'extra block')

    def test_equal(self):
        """Test identifying equal levels."""
        level_1 = Level(method='b3lyp', basis='def2tzvp', auxiliary_basis='aug-def2-svp',
                        dispersion='gd3bj', software='gaussian')
        level_2 = Level(method='b3lyp', basis='def2tzvp', auxiliary_basis='aug-def2-svp',
                        dispersion='gd3bj', software='gaussian')
        level_3 = Level(method='wb97xd', basis='def2tzvp', auxiliary_basis='aug-def2-svp',
                        dispersion='gd3bj', software='gaussian')
        self.assertEqual(level_1, level_2)
        self.assertNotEqual(level_1, level_3)

    def test_build(self):
        """Test building a Level object from a string or dict representation"""
        level_1 = Level(repr='wB97xd/def2-tzvp')
        self.assertEqual(level_1.method, 'wb97xd')
        self.assertEqual(level_1.basis, 'def2-tzvp')
        self.assertEqual(level_1.method_type, 'dft')
        self.assertEqual(str(level_1), 'wb97xd/def2-tzvp, software: gaussian')
        level_2 = Level(repr='CBS-QB3')
        self.assertEqual(level_2.method, 'cbs-qb3')
        self.assertIsNone(level_2.basis)
        self.assertEqual(level_2.software, 'gaussian')
        self.assertEqual(level_2.method_type, 'composite')
        self.assertEqual(str(level_2), 'cbs-qb3, software: gaussian')
        self.assertEqual(level_2.simple(), 'cbs-qb3')
        level_3 = Level(repr={'method': 'DLPNO-CCSD(T)',
                              'basis': 'def2-TZVp',
                              'auxiliary_basis': 'def2-tzvp/c',
                              'solvation_method': 'SMD',
                              'solvent': 'water',
                              'solvation_scheme_level': 'APFD/def2-TZVp'})
        self.assertEqual(level_3.method, 'dlpno-ccsd(t)')
        self.assertEqual(level_3.basis, 'def2-tzvp')
        self.assertEqual(level_3.auxiliary_basis, 'def2-tzvp/c')
        self.assertEqual(level_3.solvation_method, 'smd')
        self.assertEqual(level_3.solvent, 'water')
        self.assertIsInstance(level_3.solvation_scheme_level, Level)
        self.assertEqual(level_3.solvation_scheme_level.method, 'apfd')
        self.assertEqual(level_3.solvation_scheme_level.basis, 'def2-tzvp')
        self.assertEqual(str(level_3),
                         "dlpno-ccsd(t)/def2-tzvp, auxiliary_basis: def2-tzvp/c, solvation_method: smd, "
                         "solvent: water, solvation_scheme_level: 'apfd/def2-tzvp, software: gaussian', software: orca")

    def test_as_dict_preserves_args_when_one_slot_empty(self):
        """
        Test that args round-trip through as_dict() when only one of 'keyword'/'block' is populated.

        as_dict() retains the args entry when at least one slot holds content, so that
        ``Level(repr=level)`` reconstructs the same args. It omits args when both slots are empty.
        """
        keyword_only = Level(repr={'method': 'wb97xd', 'basis': 'def2tzvp',
                                   'args': {'keyword': {'opt': 'opt=(verytight)'}}})
        self.assertIn('args', keyword_only.as_dict())
        self.assertEqual(Level(repr=keyword_only).args, keyword_only.args)

        block_only = Level(repr={'method': 'wb97xd', 'basis': 'def2tzvp',
                                 'args': {'block': {'1': 'extra block'}}})
        self.assertIn('args', block_only.as_dict())
        self.assertEqual(Level(repr=block_only).args, block_only.args)

        empty_args = Level(method='wb97xd', basis='def2tzvp')
        self.assertNotIn('args', empty_args.as_dict())

    def test_keyword_args_order_does_not_affect_equality(self):
        """Test that levels whose keyword args differ only in key order are equal, and whose block args do are not"""
        level_1 = Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                        args={'keyword': {'opt': 'opt=(verytight)', 'freq': 'freq(noraman)'}})
        level_2 = Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                        args={'keyword': {'freq': 'freq(noraman)', 'opt': 'opt=(verytight)'}})
        self.assertEqual(level_1, level_2)
        self.assertEqual(str(level_1), str(level_2))
        level_3 = Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                        args={'keyword': {'opt': 'opt=(tight)', 'freq': 'freq(noraman)'}})
        self.assertNotEqual(level_1, level_3)
        block_1 = Level(method='wb97xd', basis='def2tzvp', software='molpro',
                        args={'block': {'1': 'first block', '2': 'second block'}})
        block_2 = Level(method='wb97xd', basis='def2tzvp', software='molpro',
                        args={'block': {'2': 'second block', '1': 'first block'}})
        self.assertNotEqual(block_1, block_2)

    def test_copy_preserves_args(self):
        """Test that copy() preserves args populated in only one of the 'keyword'/'block' slots."""
        level = Level(method='wb97xd', basis='def2tzvp', args={'keyword': {'opt': 'opt=(verytight)'}})
        copied = level.copy()
        self.assertEqual(copied.args, level.args)
        self.assertEqual(copied.args['keyword']['opt'], 'opt=(verytight)')
        self.assertIsNot(copied.args['keyword'], level.args['keyword'])

    def test_get_args(self):
        """Test that get_args() returns args which can be mutated without affecting the Level"""
        level = Level(method='wb97xd', basis='def2tzvp', args={'keyword': {'opt': 'opt=(verytight)'}})
        args = level.get_args()
        self.assertEqual(args, {'keyword': {'opt': 'opt=(verytight)'}, 'block': dict()})
        args['keyword']['dft_grid'] = 'defgrid2'
        args['block']['1'] = 'extra block'
        self.assertEqual(level.args, {'keyword': {'opt': 'opt=(verytight)'}, 'block': dict()})

    def test_year_validation(self):
        """Test year validation for Level"""
        with self.assertRaises(ValueError):
            Level(method='b97d3', basis='def2tzvp', year=23)
        level = Level(method='b97d3', basis='def2tzvp', year=2023)
        self.assertEqual(level.year, 2023)

    def test_warn_if_year_set(self):
        """Test that warn_if_year_set logs a warning when year is set."""
        level_with_year = Level(method='b97d3', basis='def2tzvp', year=2023)
        with self.assertLogs('arc', level='WARNING') as cm:
            level_with_year.warn_if_year_set('sp_level')
        self.assertEqual(len(cm.output), 1)
        self.assertIn('sp_level', cm.output[0])
        self.assertIn('has no effect', cm.output[0])

        level_no_year = Level(method='b97d3', basis='def2tzvp')
        with self.assertRaises(AssertionError):
            with self.assertLogs('arc', level='WARNING'):
                level_no_year.warn_if_year_set('opt_level')

    def test_ess_methods_yml(self):
        """Test reading the ess_methods.yml file"""
        ess_methods = read_yaml_file(path=os.path.join(ARC_PATH, 'data', 'ess_methods.yml'))
        self.assertIsInstance(ess_methods, dict)
        for ess, methods in ess_methods.items():
            self.assertIsInstance(ess, str)
            for method in methods:
                self.assertIsInstance(method, str)
        self.assertIn('gaussian', list(ess_methods.keys()))

    def test_deduce_method_type(self):
        """Test deducing the method type of a level of theory"""
        def method_type(method: str) -> str:
            """Deduce a method type without also deducing a software for the method."""
            level = object.__new__(Level)
            level.method, level.method_type = method.lower(), None
            level.deduce_method_type()
            return level.method_type

        # Trivial cases, one per type.
        self.assertEqual(method_type('b3lyp'), 'dft')
        self.assertEqual(method_type('ccsd(t)'), 'wavefunction')
        self.assertEqual(method_type('am1'), 'semiempirical')
        self.assertEqual(method_type('uff'), 'force_field')
        self.assertEqual(method_type('cbs-qb3'), 'composite')

        # Common cases.
        for method in ['wb97xd', 'm06-2x', 'b2plyp', 'wb97m-v', 'pbe0']:
            self.assertEqual(method_type(method), 'dft', msg=f'{method} should be dft')
        for method in ['hf', 'mp2', 'dlpno-ccsd(t)', 'caspt2', 'nevpt2']:
            self.assertEqual(method_type(method), 'wavefunction', msg=f'{method} should be a wavefunction method')
        for method in ['pm3', 'pm6', 'pm7', 'xtb', 'zindo', 'mndo']:
            self.assertEqual(method_type(method), 'semiempirical', msg=f'{method} should be semiempirical')
        for method in ['mmff94', 'gaff', 'amber', 'ghemical', 'torchani']:
            self.assertEqual(method_type(method), 'force_field', msg=f'{method} should be a force field')

        # A marker must not match inside an unrelated name: 'am' sits inside every Coulomb-attenuated
        # functional, and 'ic' inside 'ghemical'. Typing a functional as semiempirical makes ARC run a
        # radical restricted and drop the TS keywords from a Gaussian optimization.
        for method in ['cam-b3lyp', 'camb3lyp', 'camh-b3lyp', 'cam-qtp00', 'lc-camb3lyp', 'am05']:
            self.assertEqual(method_type(method), 'dft', msg=f'{method} should be dft')

        # A marker that legitimately sits inside a longer name must still match.
        for method in ['bccd(t)', 'qcisd(t)', 'fci', 'lccsd', 'lt-df-lcc2', 'uccsd(t)-f12', 'rohf']:
            self.assertEqual(method_type(method), 'wavefunction', msg=f'{method} should be a wavefunction method')

        # Every method ARC registers types as something, and the composite list wins over the markers
        # ('g3mp2' contains 'mp2', 'rocbs-qb3' contains 'cbs'). Freeze the type each one actually gets
        # rather than asserting it got one of the five: deduce_method_type() falls through to 'dft', so a
        # membership check over the five possible values cannot fail, and would pass a method silently
        # reclassified by a later marker edit - the regression this commit exists to prevent. Only the
        # marker-driven types are listed, so a new DFT functional in the registry needs no edit here,
        # while a method drifting into or out of a marker-driven type fails naming itself.
        ess_methods = read_yaml_file(path=os.path.join(ARC_PATH, 'data', 'ess_methods.yml'))
        registered = sorted({method for methods in ess_methods.values() for method in methods})
        expected = {
            'semiempirical': ['am1', 'pm3', 'pm3mm', 'pm6', 'xtb', 'xtb2'],
            'force_field': ['MMFF94', 'MMFF94s', 'amber', 'dreiding', 'gaff', 'gfn1', 'gfn2', 'ghemical', 'torchani',
                            'uff'],
            'composite': ['cbs-4m', 'cbs-apno', 'cbs-qb3', 'cbs-qb3-paraskevas', 'g1', 'g2', 'g2mp2', 'g3', 'g3b3',
                          'g3mp2', 'g3mp2b3', 'g4', 'g4mp2', 'rocbs-qb3', 'w1bd', 'w1ro', 'w1u'],
            'wavefunction': ['B-CCD', 'BCCD', 'BCCD(T)', 'CASSCF', 'CC2', 'CC3', 'CC4', 'CCD', 'CCS', 'CCSD',
                             'CCSD(T)', 'CCSD(T)-F12', 'CCSD+T(CCSD)', 'CCSD-F12', 'CCSDT', 'CCSDT(Q)', 'CCSDT(Q)_A',
                             'CCSDT(Q)_B', 'CCSDT-1', 'CCSDT-1b', 'CCSDT-2', 'CCSDT-3', 'CCSDT-4', 'CCSDTQ',
                             'CCSDTQP', 'CCSDTQPH', 'CID', 'CISD', 'DF-MP2-F12', 'FCI', 'LCCD', 'LCCSD', 'LT-DF-LCC2',
                             'MP2', 'MP2-F12', 'MP3', 'MRCI', 'MRCI-F12', 'QCISD', 'QCISD(T)', 'UCC(4)', 'bd',
                             'bd(t)', 'ccsd', 'ccsd(t)', 'cis', 'dlpno-ccsd', 'dlpno-ccsd(t)', 'dlpno-mp2',
                             'dlpno-mp2-f12', 'dlpno-mp2-f12/d', 'hf', 'mp2', 'mp3', 'rhf'],
        }
        deduced = dict()
        for method in registered:
            deduced.setdefault(method_type(method), list()).append(method)
        for method_class, methods in expected.items():
            self.assertEqual(deduced.get(method_class, list()), methods,
                             msg=f'the {method_class} methods ARC registers are not the expected ones')
        self.assertEqual(deduced.get('dft', list()),
                         [method for method in registered
                          if all(method not in methods for methods in expected.values())],
                         msg='every registered method that no marker claims must type as dft')
        self.assertEqual(method_type('g3mp2'), 'composite')
        self.assertEqual(method_type('rocbs-qb3'), 'composite')

    def test_copy(self):
        """Test copying the object"""
        level_1 = Level(repr='wB97xd/def2-tzvp')
        level_2 = level_1.copy()
        self.assertIsNot(level_1, level_2)
        self.assertEqual(level_1.as_dict(), level_2.as_dict())

    def test_determine_compatible_ess(self):
        """Test the determine_compatible_ess() method."""
        level_1 = Level(method='CCSD(T)', basis='cc-pvtz')
        self.assertIsNone(level_1.compatible_ess)
        level_1.determine_compatible_ess()
        self.assertEqual(sorted(level_1.compatible_ess), sorted(['cfour', 'gaussian', 'molpro']))

        level_2 = Level(method='B3LYP', basis='6-311(d,p)')
        self.assertIsNone(level_2.compatible_ess)
        level_2.determine_compatible_ess()
        self.assertEqual(sorted(level_2.compatible_ess), sorted(['gaussian', 'qchem', 'terachem']))

    def test_str(self):
        """Test the __str__() method."""
        self.assertEqual(str(Level(method='HF', basis='6-31g')), 'hf/6-31g, software: gaussian')
        self.assertEqual(str(Level(method='HF', basis='6-31+g(d,p)')), 'hf/6-31+g(d,p), software: gaussian')
        self.assertEqual(str(Level(method='PM6')), 'pm6, software: gaussian')
        self.assertEqual(str(Level(method='b3lyp', basis='6-311+g(d,p)')), 'b3lyp/6-311+g(d,p), software: gaussian')
        self.assertEqual(str(Level(method='M062x', basis='Aug-cc-pvdz')), 'm062x/aug-cc-pvdz, software: gaussian')
        self.assertEqual(str(Level(method='M062x', basis='Def2TZVP')), 'm062x/def2tzvp, software: gaussian')
        self.assertEqual(str(Level(method='M06-2x', basis='Def2-TZVP')), 'm06-2x/def2-tzvp, software: qchem')
        self.assertEqual(str(Level(method='wb97xd', basis='def2tzvp')), 'wb97xd/def2tzvp, software: gaussian')
        self.assertEqual(str(Level(method='wb97m-v', basis='def2-tzvpd')), 'wb97m-v/def2-tzvpd, software: qchem')
        self.assertEqual(str(Level(method='b2plypd3', basis='cc-pvtz')), 'b2plypd3/cc-pvtz, software: gaussian')
        self.assertEqual(str(Level(method='apfd', basis='def2tzvp')), 'apfd/def2tzvp, software: gaussian')
        self.assertEqual(str(Level(method='mp2', basis='cc-pvdz')), 'mp2/cc-pvdz, software: gaussian')
        self.assertEqual(str(Level(method='CBS-QB3')), 'cbs-qb3, software: gaussian')
        self.assertEqual(str(Level(method='CCSD(T)', basis='cc-pVTZ')), 'ccsd(t)/cc-pvtz, software: molpro')
        self.assertEqual(str(Level(method='CCSD(T)-F12', basis='cc-pVTZ-F12')), 'ccsd(t)-f12/cc-pvtz-f12, software: molpro')
        self.assertEqual(str(Level(method='wb97xd', basis='def2tzvp', solvation_method='smd', solvent='water')),
                         'wb97xd/def2tzvp, solvation_method: smd, solvent: water, software: gaussian')
        self.assertEqual(str(Level(basis='def2svp', compatible_ess=['gaussian', 'terachem'],method='wb97xd',
                                   method_type='dft', software='gaussian')), 'wb97xd/def2svp, software: gaussian')

    def test_str_with_args(self):
        """Test the __str__() method for levels carrying args."""
        keyword_level = Level(method='wb97xd', basis='def2tzvp', args={'keyword': {'general': 'IOp(99/33=1)'}})
        self.assertEqual(str(keyword_level),
                         "wb97xd/def2tzvp, software: gaussian, keyword args: {'general': 'iop(99/33=1)'}")
        block_level = Level(method='wb97xd', basis='def2tzvp', args={'block': {'general': '%scf MaxIter 500 end'}})
        self.assertEqual(str(block_level),
                         "wb97xd/def2tzvp, software: gaussian, block args: {'general': '%scf maxiter 500 end'}")
        both_level = Level(method='wb97xd', basis='def2tzvp',
                           args={'keyword': {'general': 'IOp(99/33=1)'}, 'block': {'general': '%scf MaxIter 500 end'}})
        self.assertEqual(str(both_level),
                         "wb97xd/def2tzvp, software: gaussian, keyword args: {'general': 'iop(99/33=1)'}, "
                         "block args: {'general': '%scf maxiter 500 end'}")
        self.assertNotEqual(keyword_level, block_level)
        self.assertNotEqual(keyword_level, Level(method='wb97xd', basis='def2tzvp'))

    def test_str_keeps_year_and_software_version(self):
        """Test that __str__() retains the year and the software_version."""
        self.assertEqual(str(Level(method='wb97xd', basis='def2tzvp', year=2023)),
                         'wb97xd/def2tzvp, year: 2023, software: gaussian')
        self.assertEqual(str(Level(method='wb97xd', basis='def2tzvp', software_version=16)),
                         'wb97xd/def2tzvp, software: gaussian, software_version: 16')
        self.assertNotEqual(Level(method='wb97xd', basis='def2tzvp', year=2023),
                            Level(method='wb97xd', basis='def2tzvp'))
        self.assertNotEqual(Level(method='wb97xd', basis='def2tzvp', software_version=16),
                            Level(method='wb97xd', basis='def2tzvp'))

    def test_get_freq_scale_factor_key(self):
        """Test the get_freq_scale_factor_key() function."""
        key = 'wb97xd/def2tzvp, software: gaussian'
        self.assertEqual(get_freq_scale_factor_key(key), key)
        self.assertEqual(get_freq_scale_factor_key(Level(method='wb97xd', basis='def2tzvp')), key)
        self.assertEqual(get_freq_scale_factor_key(Level(method='wb97xd', basis='def2tzvp',
                                                         args={'keyword': {'general': 'IOp(99/33=1)'}})), key)
        self.assertEqual(get_freq_scale_factor_key(Level(method='wb97xd', basis='def2tzvp',
                                                         args={'block': {'general': '%scf MaxIter 500 end'}})), key)
        self.assertEqual(get_freq_scale_factor_key({'method': 'wb97xd', 'basis': 'def2tzvp',
                                                    'args': {'keyword': {'general': 'IOp(99/33=1)'}}}), key)
        self.assertEqual(get_freq_scale_factor_key(Level(method='wb97xd', basis='def2tzvp', solvation_method='smd',
                                                         solvent='water',
                                                         args={'keyword': {'general': 'IOp(99/33=1)'}})),
                         'wb97xd/def2tzvp, solvation_method: smd, solvent: water, software: gaussian')

    def test_get_freq_scale_factor_key_keeps_the_level_identity(self):
        """Test that get_freq_scale_factor_key() retains every attribute other than args."""
        self.assertEqual(get_freq_scale_factor_key(Level(method='b3lyp', basis='def2tzvp', dispersion='gd3bj')),
                         'b3lyp/def2tzvp, dispersion: gd3bj, software: gaussian')
        self.assertEqual(get_freq_scale_factor_key(Level(method='dlpno-ccsd(t)', basis='def2-tzvp',
                                                         auxiliary_basis='def2-tzvp/c')),
                         'dlpno-ccsd(t)/def2-tzvp, auxiliary_basis: def2-tzvp/c, software: orca')
        self.assertEqual(get_freq_scale_factor_key(Level(method='wb97xd', basis='def2tzvp', year=2023,
                                                         software_version=16,
                                                         args={'keyword': {'general': 'IOp(99/33=1)'}})),
                         'wb97xd/def2tzvp, year: 2023, software: gaussian, software_version: 16')

    def test_assign_frequency_scale_factor(self):
        """Test the assign_frequency_scale_factor() method."""
        self.assertEqual(assign_frequency_scale_factor(Level(method='CCSD(T)', basis='cc-pvtz')), 0.975)
        self.assertEqual(assign_frequency_scale_factor(Level(method='CCSD(T)-F12', basis='cc-pvtz-F12')), 0.998)
        self.assertEqual(assign_frequency_scale_factor(Level(method='wb97xd', basis='Def2TZVP')), 0.988)
        self.assertEqual(assign_frequency_scale_factor(Level(method='CBS-QB3')), 1.004)
        self.assertEqual(assign_frequency_scale_factor(Level(method='G4')), 0.9992)
        self.assertEqual(assign_frequency_scale_factor(Level(method='PM6')), 1.093)

    def test_the_g4_frequency_scale_factor_is_curtiss_not_the_truhlar_fit(self):
        """Test that G4's scale factor is pinned to the value derived from Curtiss' own ZPE scale
        factor, and not to the superseded 0.994 that a Truhlar-method fit over the 15-species
        standard set gave. The number is the whole point of the correction, so pin its provenance
        (the source entry) alongside it"""
        entry = read_yaml_file(path=os.path.join(ARC_PATH, 'data', 'freq_scale_factors.yml'))
        g4 = entry['freq_scale_factors']['g4, software: gaussian']
        self.assertEqual(g4['factor'], 0.9992)
        self.assertNotEqual(g4['factor'], 0.994)
        self.assertEqual(g4['source'], 6)
        self.assertIn('Curtiss', entry['sources'][6])
        self.assertAlmostEqual(g4['factor'], 0.9854 * 1.014, places=4)

    def test_assign_frequency_scale_factor_from_str(self):
        """Test the assign_frequency_scale_factor() method with a string level argument."""
        self.assertEqual(assign_frequency_scale_factor('hf/sto3g, software: gaussian'), 0.817)
        self.assertEqual(assign_frequency_scale_factor('cbs-qb3'), 1.004)
        self.assertEqual(assign_frequency_scale_factor('g4'), 0.9992)
        self.assertEqual(assign_frequency_scale_factor('g4, software: gaussian'), 0.9992)
        self.assertIsNone(assign_frequency_scale_factor('g4mp2, software: gaussian'))
        self.assertIsNone(assign_frequency_scale_factor('no/such, software: nonesuch, solvent: water'))
        # Only assign_frequency_scale_factor() tolerates these strings, Level() itself still raises.
        for repr_ in ['hf/sto3g, software: gaussian',
                      'g4mp2, software: gaussian',
                      'no/such, software: nonesuch, solvent: water']:
            with self.assertRaises(ValueError):
                Level(repr=repr_)

    # Patched rather than read live: a local ~/.arc/settings.py overlays default_levels_of_theory
    # (see arc/imports.py), so an unpatched test would assert against whatever the developer's
    # machine happens to carry -- passing in CI and failing locally, or worse, the reverse.
    MAPPING = {'cbs-qb3': 'B3LYP/CBSB7',
               'cbs-qb3-paraskevas': 'B3LYP/CBSB7',
               'g4': 'B3LYP/6-31G(2df,p)',
               }

    def test_get_freq_level_for_composite_method(self):
        """Test that each composite method resolves to the frequency level it prescribes."""
        with unittest.mock.patch.dict('arc.level.default_levels_of_theory', {'freq_for_composite': self.MAPPING}):
            # G4 prescribes B3LYP/6-31G(2df,p); its scale factor (0.9854 * 1.014) is defined against it.
            self.assertEqual(get_freq_level_for_composite_method('g4'), 'B3LYP/6-31G(2df,p)')
            # CBS-QB3 prescribes B3LYP/CBSB7, unchanged by this mapping.
            self.assertEqual(get_freq_level_for_composite_method('cbs-qb3'), 'B3LYP/CBSB7')
            self.assertEqual(get_freq_level_for_composite_method('cbs-qb3-paraskevas'), 'B3LYP/CBSB7')
            # Case-insensitive, and a Level is accepted as well as a string.
            self.assertEqual(get_freq_level_for_composite_method('G4'), 'B3LYP/6-31G(2df,p)')
            self.assertEqual(get_freq_level_for_composite_method(Level(repr='CBS-QB3')), 'B3LYP/CBSB7')

    def test_the_shipped_freq_for_composite_mapping_prescribes_g4s_level(self):
        """Test the mapping the repository ships, not a test-local copy of it.

        The tests above patch in ``MAPPING`` so a local ``~/.arc/settings.py`` cannot skew them,
        which also means none of them would notice if the ``g4`` entry were dropped from
        ``arc/settings/settings.py`` or pointed at the wrong level. This reads the repository's own
        default directly, so the shipped data is what is under test.
        """
        shipped = repo_default_levels_of_theory['freq_for_composite']
        self.assertIsInstance(shipped, dict)
        self.assertEqual(shipped['g4'], 'B3LYP/6-31G(2df,p)')
        self.assertEqual(shipped['cbs-qb3'], 'B3LYP/CBSB7')
        with unittest.mock.patch.dict('arc.level.default_levels_of_theory', {'freq_for_composite': shipped}):
            self.assertEqual(get_freq_level_for_composite_method('g4'), 'B3LYP/6-31G(2df,p)')
        # The factor is keyed on the composite itself; the prescribed level carries none of its own.
        self.assertEqual(assign_frequency_scale_factor('g4'), 0.9992)
        self.assertIsNone(assign_frequency_scale_factor('b3lyp/6-31g(2df,p)'))

    def test_get_freq_level_for_composite_method_raises(self):
        """Test that a composite with no prescribed frequency level raises instead of defaulting.

        Falling back would pair the composite's own ZPE-derived scale factor with another
        protocol's frequencies -- wrong, and silent, since such a job converges normally.
        """
        with unittest.mock.patch.dict('arc.level.default_levels_of_theory', {'freq_for_composite': self.MAPPING}):
            for method in ['g3', 'cbs-4m', 'w1bd']:
                with self.assertRaises(ValueError):
                    get_freq_level_for_composite_method(method)

    def test_get_freq_level_for_composite_method_legacy_str(self):
        """Test that a pre-mapping local settings override is honored, with a warning, not a crash."""
        with unittest.mock.patch.dict('arc.level.default_levels_of_theory', {'freq_for_composite': 'B3LYP/CBSB7'}):
            with self.assertLogs('arc', level='WARNING') as cm:
                self.assertEqual(get_freq_level_for_composite_method('g4'), 'B3LYP/CBSB7')
            self.assertIn('predates per-composite frequency levels', ' '.join(cm.output))

    def test_assign_frequency_scale_factor_ignores_hyphens(self):
        """Test that the spelling of the method and basis does not matter for finding a scale factor, and that the
        software, the year, and the solvation do"""
        for method in ('wb97xd3', 'wb97x-d3', 'wB97X-D3'):
            for basis in ('def2tzvp', 'def2-tzvp'):
                with self.subTest(method=method, basis=basis):
                    self.assertEqual(
                        assign_frequency_scale_factor(Level(method=method, basis=basis, software='qchem')), 0.984)
                    for other in (dict(software='orca'), dict(software='terachem'), dict(software='qchem', year=2023),
                                  dict(software='qchem', solvation_method='smd', solvent='water')):
                        self.assertIsNone(
                            assign_frequency_scale_factor(Level(method=method, basis=basis, **other)))
        self.assertEqual(assign_frequency_scale_factor('wb97x-d3/def2-tzvp, software: qchem'), 0.984)
        self.assertEqual(assign_frequency_scale_factor(Level(method='wb97xd', basis='def2-tzvp',
                                                             software='gaussian')), 0.988)

    def test_find_freq_scale_factor_key(self):
        """Test that an exact key is preferred over a key that differs in hyphens"""
        factors = {'a-b/c, software: orca': 1, 'ab/c, software: orca': 2}
        self.assertEqual(find_freq_scale_factor_key('ab/c, software: orca', factors), 'ab/c, software: orca')
        self.assertEqual(find_freq_scale_factor_key('ab/-c, software: orca', factors), 'a-b/c, software: orca')
        self.assertIsNone(find_freq_scale_factor_key('ab/c, software: qchem', factors))

    def test_a_scale_factor_is_not_borrowed_between_different_functionals(self):
        """Test that hyphens count in the lookup of a scale factor for each method and software for which they count in
        choosing a software, while the spelling of the basis does not matter, and that other software is not affected"""
        for spellings in (('b97d3', 'b97-d3'), ('wb97xd', 'wb97x-d'), ('wb97xd3', 'wb97x-d3')):
            for software in ('gaussian', 'qchem', 'orca', 'terachem'):
                for method, other in (spellings, spellings[::-1]):
                    with self.subTest(method=method, software=software):
                        key = f'{method}/def2tzvp, software: {software}'
                        sensitive = software in HYPHEN_SENSITIVE_METHODS[normalize_name(method)]
                        self.assertEqual(find_freq_scale_factor_key(
                            f'{other}/def2-tzvp, software: {software}', {key: 1}), None if sensitive else key)
                        self.assertEqual(find_freq_scale_factor_key(
                            f'{method}/def2-tzvp, software: {software}', {key: 1}), key)
        for basis in ('def2msvp', 'def2-msvp'):
            self.assertIsNone(assign_frequency_scale_factor(Level(method='b97-d3', basis=basis, software='gaussian')))
            self.assertIsNotNone(assign_frequency_scale_factor(Level(method='b97d3', basis=basis, software='gaussian')))

    def test_no_two_frequency_scale_factors_differ_only_in_hyphens(self):
        """Test that each entry of the frequency scale factors is the only one with its normalized key"""
        keys = list(read_yaml_file(os.path.join(ARC_PATH, 'data', 'freq_scale_factors.yml'))['freq_scale_factors'])
        self.assertEqual(len({normalize_name(key) for key in keys}), len(keys))

    def test_assign_frequency_scale_factor_with_args(self):
        """Test that assign_frequency_scale_factor() resolves for levels carrying args."""
        self.assertEqual(assign_frequency_scale_factor(
            Level(method='wb97xd', basis='Def2TZVP', args={'keyword': {'general': 'IOp(99/33=1)'}})), 0.988)
        self.assertEqual(assign_frequency_scale_factor(
            Level(method='wb97xd', basis='Def2TZVP', args={'block': {'general': '%scf MaxIter 500 end'}})), 0.988)
        self.assertEqual(assign_frequency_scale_factor(
            Level(method='wb97xd', basis='Def2TZVP', args={'keyword': {'general': 'IOp(99/33=1)'},
                                                           'block': {'general': '%scf MaxIter 500 end'}})), 0.988)
        self.assertEqual(assign_frequency_scale_factor(
            Level(method='CBS-QB3', args={'keyword': {'general': 'IOp(99/33=1)'}})), 1.004)


class TestLevelRecordingHelpers(unittest.TestCase):
    """Tests for the plain-dict level helpers shared by the scheduler, the pipe ingest, main and output."""

    def test_the_plain_dict_of_an_object_that_is_not_a_level_is_none(self):
        """An object whose as_dict() does not return a dictionary, such as a mock job's level, gives None."""
        self.assertIsNone(level_as_plain_dict(unittest.mock.MagicMock()))
        self.assertIsNone(level_as_plain_dict(unittest.mock.MagicMock(), strip=('solvation_scheme_level',)))
        self.assertIsNone(level_as_plain_dict('b3lyp/def2tzvp'))

    def test_the_plain_dict_is_an_independent_copy_without_yaml_aliases(self):
        """Test that mutating the result leaves the level intact, and that a dump has no anchors or aliases"""
        level = Level(method='wb97xd', basis='def2-svp', args={'keyword': {'opt': 'tight'}})
        plain = level_as_plain_dict(level)
        plain['args']['keyword']['opt'] = 'loose'
        self.assertEqual(level.args['keyword']['opt'], 'tight')
        two = [level_as_plain_dict(level), level_as_plain_dict(level)]
        self.assertNotIn('&id', yaml.safe_dump({'a': two[0], 'b': two[1]}))
        stored = {'method': 'a', 'args': {'keyword': {}}}
        copied = level_as_plain_dict(stored)
        copied['args']['keyword']['x'] = 1
        self.assertEqual(stored['args']['keyword'], {})

    def test_the_plain_dict_strips_keys_at_every_depth_and_handles_empty_input(self):
        """Test the strip argument, the recursion into solvation_scheme_level, and the None cases"""
        level = Level(method='wb97xd', basis='def2-svp', solvation_method='smd', solvent='water',
                      solvation_scheme_level=Level(method='b3lyp', basis='6-31g'))
        plain = level_as_plain_dict(level, strip=('repr', 'compatible_ess'))
        self.assertNotIn('repr', plain)
        self.assertNotIn('repr', plain['solvation_scheme_level'])
        self.assertEqual(plain['solvation_scheme_level']['method'], 'b3lyp')
        self.assertNotIn('solvation_scheme_level', level_as_plain_dict(level, strip=('solvation_scheme_level',)))
        for empty in (None, dict(), 'wb97xd/def2-svp', 5):
            self.assertIsNone(level_as_plain_dict(empty))

    def test_a_recorded_level_drops_the_solvation_scheme_and_none_removes_it(self):
        """Test set_recorded_level"""
        levels = dict()
        set_recorded_level(levels, 'sp', Level(method='wb97xd', basis='def2-svp', solvation_method='smd',
                                              solvent='water', solvation_scheme_level=Level(method='b3lyp')))
        self.assertEqual(levels['sp']['solvation_method'], 'smd')
        self.assertNotIn('solvation_scheme_level', levels['sp'])
        set_recorded_level(levels, 'sp', None)
        self.assertEqual(levels, dict())

    def test_the_irc_pair_rule(self):
        """Test that the first IRC log records its level, and a second at another level unrecords it"""
        levels, a, b = dict(), Level(method='wb97xd', basis='def2-svp'), Level(method='b3lyp', basis='6-31g')
        set_recorded_irc_level(levels, a, 1)
        set_recorded_irc_level(levels, a, 2)
        self.assertEqual(levels['irc']['method'], 'wb97xd')
        set_recorded_irc_level(levels, b, 2)
        self.assertNotIn('irc', levels)

    def test_the_irc_pair_rule_ignores_fields_the_output_does_not_state(self):
        """Test that levels differing only in software or the solvation scheme are one level"""
        levels = dict()
        a = Level(method='wb97xd', basis='def2-svp', software='gaussian')
        b = Level(method='wb97xd', basis='def2-svp', software='orca',
                  solvation_scheme_level=Level(method='b3lyp', basis='6-31g'))
        set_recorded_irc_level(levels, a, 1)
        set_recorded_irc_level(levels, b, 2)
        self.assertEqual(levels['irc']['method'], 'wb97xd')

    def test_adaptive_levels_as_list(self):
        """Test the shared restart and output serializer"""
        levels = {(1, 5): {('opt', 'freq'): Level(method='wb97xd', basis='def2-svp')},
                  (6, 'inf'): {('opt', 'freq'): Level(method='b3lyp', basis='6-31g')}}
        result = adaptive_levels_as_list(levels)
        self.assertEqual([entry['atom_range'] for entry in result], [[1, 5], [6, 'inf']])
        self.assertIn('compatible_ess', result[0]['levels']['opt freq'])
        stripped = adaptive_levels_as_list(levels, strip=('compatible_ess',))
        self.assertNotIn('compatible_ess', stripped[0]['levels']['opt freq'])
        self.assertIsNone(adaptive_levels_as_list(None))


    def test_an_irc_log_entry_stays_in_lockstep_with_the_irc_logs(self):
        """Each entry lands at the index of its log: stale entries are dropped and missing ones padded"""
        paths = {'irc': ['f.log']}
        append_irc_log_entry(paths, 'irc_directions', 'forward')
        self.assertEqual(paths['irc_directions'], ['forward'])
        paths['irc'].append('r.log')
        append_irc_log_entry(paths, 'irc_directions', 'reverse')
        self.assertEqual(paths['irc_directions'], ['forward', 'reverse'])
        stale = {'irc': ['f.log', 'r.log'], 'irc_directions': ['forward', 'reverse', 'forward']}
        append_irc_log_entry(stale, 'irc_directions', 'reverse')
        self.assertEqual(stale['irc_directions'], ['forward', 'reverse'])
        late = {'irc': ['f.log', 'r.log']}
        append_irc_log_entry(late, 'irc_input_options', '#P irc=(calcfc,reverse)')
        self.assertEqual(late['irc_input_options'], [None, '#P irc=(calcfc,reverse)'])
        empty = dict()
        append_irc_log_entry(empty, 'irc_levels', None)
        self.assertEqual(empty['irc_levels'], [None])

    def test_the_irc_log_level_is_recorded_in_lockstep(self):
        """set_recorded_irc_log_level appends the plain level of the log just recorded, without the scheme"""
        paths = {'irc': ['f.log', 'r.log']}
        set_recorded_irc_log_level(paths, Level(method='b3lyp', basis='6-31g',
                                                solvation_scheme_level=Level(method='hf', basis='sto-3g')))
        self.assertIsNone(paths['irc_levels'][0])
        self.assertEqual(paths['irc_levels'][1]['method'], 'b3lyp')
        self.assertNotIn('solvation_scheme_level', paths['irc_levels'][1])


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
