#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.trsh.base module
"""

import unittest
from unittest.mock import patch

from arc.job.adapter import JobEnum
from arc.job.factory import get_registered_job_adapters
from arc.job.trsh import (GaussianTroubleshooter,
                          MolproTroubleshooter,
                          OrcaTroubleshooter,
                          QChemTroubleshooter,
                          TeraChemTroubleshooter,
                          base)
from arc.level import Level


class RecordingTroubleshooter(base.ESSTroubleshooter):
    """
    A troubleshooter that records whether its remedies ran. It is never registered.
    """

    conformer_trsh_levels = ('first', 'second')
    refuses = False

    @classmethod
    def determine_status(cls, *, lines, forward_lines, reverse_lines, species_label, job_type):
        return 'done', list(), '', ''

    def refuse(self) -> bool:
        return self.refuses

    def apply_remedies(self) -> None:
        self.remedies_ran = True
        self.ess_trsh_methods.append('recorded')


def make_context(**overrides) -> base.TrshContext:
    """
    Make a troubleshooting context with defaults that individual tests override.
    """
    kwargs = dict(label='ethanol',
                  level_of_theory=Level(method='wb97xd', basis='def2tzvp'),
                  server=None,
                  job_status={'keywords': ['Unknown'], 'error': ''},
                  job_type='opt',
                  software='recording',
                  fine=False,
                  memory_gb=16,
                  num_heavy_atoms=2,
                  cpu_cores=8,
                  ess_trsh_methods=list(),
                  )
    kwargs.update(overrides)
    return base.TrshContext(**kwargs)


class TestESSTroubleshooterRegistry(unittest.TestCase):
    """
    Contains unit tests for the registry of ESS troubleshooters
    """

    def test_every_job_adapter_has_a_troubleshooter_or_is_declared_without_one(self):
        """Test that every registered job adapter resolves to a troubleshooter or is declared as having none"""
        names = {key.value for key in get_registered_job_adapters()}
        covered = {name for name in names if base.get_ess_troubleshooter(name, match_substring=True) is not None} \
            | base.ADAPTERS_WITHOUT_ESS_TROUBLESHOOTING
        self.assertEqual(names - covered, set())

    def test_adapters_declared_without_troubleshooting_have_none(self):
        """Test that no adapter declared as having no troubleshooting resolves to a troubleshooter"""
        self.assertEqual({name for name in base.ADAPTERS_WITHOUT_ESS_TROUBLESHOOTING
                          if base.get_ess_troubleshooter(name, match_substring=True) is not None}, set())

    def test_troubleshooter_names_are_job_adapter_names(self):
        """Test that every troubleshooter name and every declared adapter is a job adapter name"""
        known = {job.value for job in JobEnum}
        names = set(base.get_registered_ess_troubleshooters()) | base.ADAPTERS_WITHOUT_ESS_TROUBLESHOOTING
        self.assertEqual(names - known, set())

    def test_registration_order(self):
        """Test the order of registration, which is the precedence of matching by substring"""
        self.assertEqual(list(base.get_registered_ess_troubleshooters()),
                         ['gaussian', 'qchem', 'orca', 'molpro', 'terachem'])

    def test_exact_and_substring_matching(self):
        """Test resolving a troubleshooter by exact name and by substring"""
        self.assertIs(base.get_ess_troubleshooter('gaussian'), GaussianTroubleshooter)
        self.assertIs(base.get_ess_troubleshooter('qchem'), QChemTroubleshooter)
        self.assertIsNone(base.get_ess_troubleshooter('orca_neb'))
        self.assertIs(base.get_ess_troubleshooter('orca_neb', match_substring=True), OrcaTroubleshooter)
        self.assertIs(base.get_ess_troubleshooter('molpro_orca', True), OrcaTroubleshooter)
        self.assertIs(base.get_ess_troubleshooter('terachem_molpro', True), MolproTroubleshooter)
        self.assertIs(base.get_ess_troubleshooter('terachem', True), TeraChemTroubleshooter)
        self.assertIs(base.get_ess_troubleshooter('qchem_orca', True), OrcaTroubleshooter)
        self.assertIsNone(base.get_ess_troubleshooter('gaussian_x', True))
        self.assertIsNone(base.get_ess_troubleshooter('GAUSSIAN', True))

    def test_register_rejects_a_class_that_is_not_a_troubleshooter(self):
        """Test that registering a class that is not an ESSTroubleshooter raises"""
        with self.assertRaises(TypeError):
            base.register_ess_troubleshooter('not_a_troubleshooter', dict)
        self.assertNotIn('not_a_troubleshooter', base.get_registered_ess_troubleshooters())


class TestESSTroubleshooter(unittest.TestCase):
    """
    Contains unit tests for the troubleshooting template of the ESSTroubleshooter class
    """

    def test_disk_space_refusal_skips_the_remedies(self):
        """Test that a DiskSpace failure is refused with its message and no remedy runs"""
        context = make_context(job_status={'keywords': ['DiskSpace'], 'error': ''}, server=None)
        troubleshooter = RecordingTroubleshooter(context)
        with self.assertLogs('arc', level='ERROR'):
            result = troubleshooter.troubleshoot()
        self.assertFalse(hasattr(troubleshooter, 'remedies_ran'))
        self.assertTrue(result.couldnt_trsh)
        self.assertEqual(result.output_errors[0], 'Error: Could not troubleshoot opt for ethanol! '
                                                  'The job ran out of disc space on None; ')
        self.assertEqual(len(result.output_errors), 2)

    def test_basis_set_refusal_skips_the_remedies(self):
        """Test that an unrecognized basis set is refused with its message and no remedy runs"""
        context = make_context(job_status={'keywords': ['BasisSet'], 'error': 'Unrecognized basis set 6-311G**'})
        troubleshooter = RecordingTroubleshooter(context)
        with self.assertLogs('arc', level='ERROR'):
            result = troubleshooter.troubleshoot()
        self.assertFalse(hasattr(troubleshooter, 'remedies_ran'))
        self.assertTrue(result.couldnt_trsh)
        self.assertEqual(result.output_errors[0], 'Error: Could not recognize basis set 6-311G** in recording; ')

    def test_basis_set_failure_that_is_not_a_refusal_runs_the_remedies(self):
        """Test that a BasisSet failure with another error does not refuse"""
        context = make_context(job_status={'keywords': ['BasisSet'], 'error': 'something else'})
        troubleshooter = RecordingTroubleshooter(context)
        result = troubleshooter.troubleshoot()
        self.assertTrue(troubleshooter.remedies_ran)
        self.assertFalse(result.couldnt_trsh)

    def test_refuse_hook_skips_the_remedies(self):
        """Test that a troubleshooter refusal skips the remedies"""

        class Refusing(RecordingTroubleshooter):
            refuses = True

        troubleshooter = Refusing(make_context())
        result = troubleshooter.troubleshoot()
        self.assertFalse(hasattr(troubleshooter, 'remedies_ran'))
        self.assertFalse(result.couldnt_trsh)
        self.assertEqual(result.output_errors, list())

    def test_couldnt_trsh_messages(self):
        """Test the four messages of a job that could not be troubleshooted"""
        cases = [(['trsh_attempt', 'trsh_attempt', 'a'],
                  "Tried troubleshooting 2 time(s), with the following methods: ['a']"),
                 (['trsh_attempt'], 'Tried troubleshooting 1 time(s); No applicable troubleshooting methods found'),
                 (['a', 'b'], "Tried troubleshooting with the following methods: ['a', 'b']"),
                 (list(), 'No applicable troubleshooting methods found')]
        for methods, message in cases:
            troubleshooter = base.UnsupportedESSTroubleshooter(make_context(ess_trsh_methods=methods))
            with self.assertLogs('arc', level='ERROR') as logs:
                result = troubleshooter.troubleshoot()
            self.assertTrue(result.couldnt_trsh)
            self.assertEqual(result.output_errors, [f'Error: Could not troubleshoot opt for ethanol! {message}; '])
            self.assertEqual(logs.records[-1].getMessage(), f'Could not troubleshoot opt for ethanol! {message}')

    def test_the_methods_list_is_shared_with_the_caller(self):
        """Test that the passed list is mutated in place and returned as is"""
        methods = ['trsh_attempt']
        result = RecordingTroubleshooter(make_context(ess_trsh_methods=methods)).troubleshoot()
        self.assertIs(result.ess_trsh_methods, methods)
        self.assertEqual(methods, ['trsh_attempt', 'recorded'])

    def test_result_field_order(self):
        """Test that every position of the result is the field of the tuple that trsh_ess_job returns"""

        class Setting(RecordingTroubleshooter):

            def apply_remedies(self) -> None:
                self.output_errors.append('error text')
                self.ess_trsh_methods.append('method')
                self.remove_checkfile = True
                self.trsh_keyword = ['keyword']
                self.memory = 7.5
                self.shift = 'shift text'
                self.cpu_cores = 3
                self.couldnt_trsh = True

        context = make_context(software='sentinel_software', job_type='sentinel_job', fine=False, memory_gb=12,
                               cpu_cores=4, ess_trsh_methods=['initial'])
        with self.assertLogs('arc', level='ERROR'):
            result = tuple(Setting(context).troubleshoot())
        self.assertEqual(len(result), 12)
        self.assertEqual(result[0][0], 'error text')
        self.assertEqual(result[1], ['initial', 'method'])
        self.assertIs(result[2], True)
        self.assertIs(result[3], context.level_of_theory)
        self.assertEqual(result[4], 'sentinel_software')
        self.assertEqual(result[5], 'sentinel_job')
        self.assertIs(result[6], False)
        self.assertEqual(result[7], ['keyword'])
        self.assertEqual(result[8], 7.5)
        self.assertEqual(result[9], 'shift text')
        self.assertEqual(result[10], 3)
        self.assertIs(result[11], True)

    def test_default_server_memory(self):
        """Test that a server without a memory key is given 64 GB, with a warning"""
        with patch.dict(base.servers, {'nomem': {'cluster_soft': 'Slurm', 'cpus': 8}}):
            troubleshooter = RecordingTroubleshooter(make_context(server='nomem'))
            with self.assertLogs('arc', level='WARNING'):
                troubleshooter.troubleshoot()
            self.assertEqual(base.servers['nomem']['memory'], 64)

    def test_server_memory_is_kept_when_defined(self):
        """Test that a defined server memory is not changed"""
        with patch.dict(base.servers, {'withmem': {'cluster_soft': 'Slurm', 'cpus': 8, 'memory': 32}}):
            RecordingTroubleshooter(make_context(server='withmem')).troubleshoot()
            self.assertEqual(base.servers['withmem']['memory'], 32)

    def test_unsupported_troubleshooter(self):
        """Test the troubleshooter of a software without troubleshooting"""
        self.assertEqual(base.UnsupportedESSTroubleshooter.determine_status(lines=list(),
                                                                            forward_lines=tuple(),
                                                                            reverse_lines=tuple(),
                                                                            species_label='ethanol',
                                                                            job_type='opt'), ('', list(), '', ''))
        with self.assertLogs('arc', level='ERROR') as logs:
            result = base.UnsupportedESSTroubleshooter(make_context(software='xtb')).troubleshoot()
        self.assertTrue(result.couldnt_trsh)
        self.assertEqual(logs.records[0].getMessage(), 'Troubleshooting methods are not implemented for xtb')

    def test_next_conformer_trsh_level(self):
        """Test picking the next conformer troubleshooting level"""
        methods = list()
        self.assertEqual(RecordingTroubleshooter.next_conformer_trsh_level(methods), 'first')
        self.assertEqual(methods, ['conformer first'])
        self.assertEqual(RecordingTroubleshooter.next_conformer_trsh_level(methods), 'second')
        self.assertEqual(methods, ['conformer first', 'conformer second'])
        self.assertIsNone(RecordingTroubleshooter.next_conformer_trsh_level(methods))
        self.assertEqual(methods, ['conformer first', 'conformer second'])
        methods = ['conformer second']
        self.assertEqual(RecordingTroubleshooter.next_conformer_trsh_level(methods), 'first')


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
