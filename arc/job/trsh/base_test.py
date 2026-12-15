#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.trsh.base module
"""

import copy
import dataclasses
import unittest
from typing import ClassVar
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


@dataclasses.dataclass(frozen=True, kw_only=True)
class SentinelRemedies(base.ESSRemedies):
    """
    Remedies with every kind of field. They are never registered.
    """
    software: ClassVar[str] = 'sentinel'
    display_name: ClassVar[str] = 'Sentinel'
    options: tuple[str, ...] = ()
    cycles: int | None = None
    flag: bool = False
    name: str | None = None
    level: float | None = None

    def __post_init__(self) -> None:
        self.check_types(string_tuples=('options',), bools=('flag',), ints=('cycles',), floats=('level',),
                         strings=('name',))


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

    def test_a_remedies_class_carries_the_name_of_its_troubleshooter(self):
        """Test that the software tag of the remedies class of every troubleshooter is its registered name"""
        for name, troubleshooter in base.get_registered_ess_troubleshooters().items():
            if troubleshooter.remedies_class is not None:
                self.assertEqual(troubleshooter.remedies_class.software, name)
                self.assertNotEqual(troubleshooter.remedies_class.display_name, '')
        self.assertIsNone(OrcaTroubleshooter.remedies_class)
        self.assertIsNone(TeraChemTroubleshooter.remedies_class)
        self.assertIsNone(base.ESSTroubleshooter.remedies_class)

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
                self.remedies = SentinelRemedies(options=('a', 'b'), cycles=5)
                self.memory = 7.5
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
        self.assertEqual(result[7], {base.REMEDIES_KEY: {'software': 'sentinel', 'options': ['a', 'b'], 'cycles': 5}})
        self.assertEqual(result[8], 7.5)
        self.assertEqual(result[9], '')
        self.assertEqual(result[10], 3)
        self.assertIs(result[11], True)

    def test_a_pass_without_remedies_returns_an_empty_trsh_keyword(self):
        """Test that a pass that sets no remedies returns an empty string for the keyword and the shift"""
        result = RecordingTroubleshooter(make_context()).troubleshoot()
        self.assertEqual(result.trsh_keyword, '')
        self.assertEqual(result.shift, '')

    def test_default_server_memory(self):
        """Test that a server without a memory key is assumed to have 64 GB in the pass, with a warning, and that
        the servers dictionary is not changed"""
        entry = {'cluster_soft': 'Slurm', 'cpus': 8}
        with patch.dict(base.servers, {'nomem': dict(entry)}):
            troubleshooter = RecordingTroubleshooter(make_context(server='nomem'))
            self.assertEqual(troubleshooter.node_memory_gb, base.DEFAULT_SERVER_NODE_MEMORY_GB)
            with self.assertLogs('arc', level='WARNING'):
                troubleshooter.troubleshoot()
            self.assertEqual(base.servers['nomem'], entry)
            self.assertEqual(troubleshooter.get_max_job_memory_gb(), 64 * 0.95)
            self.assertIsNone(base.get_declared_max_job_memory_gb('nomem'))

    def test_a_troubleshooting_pass_does_not_change_the_servers(self):
        """Test that no pass changes the servers setting, for a server with and without a memory key and for an
        unknown server"""
        before = copy.deepcopy(base.servers)
        with patch.dict(base.servers, {'nomem': {'cluster_soft': 'Slurm'}, 'withmem': {'memory': 32}}):
            snapshot = copy.deepcopy(base.servers)
            for server, warns in (('nomem', True), ('withmem', False), ('unknown', True), (None, False)):
                with self.subTest(server=server), patch.object(base.logger, 'warning') as warning:
                    RecordingTroubleshooter(make_context(server=server)).troubleshoot()
                    self.assertEqual(warning.called, warns)
                self.assertEqual(base.servers, snapshot)
        self.assertEqual(base.servers, before)

    def test_server_memory_is_kept_when_defined(self):
        """Test that a defined server memory is not changed"""
        with patch.dict(base.servers, {'withmem': {'cluster_soft': 'Slurm', 'cpus': 8, 'memory': 32}}):
            troubleshooter = RecordingTroubleshooter(make_context(server='withmem'))
            troubleshooter.troubleshoot()
            self.assertEqual(base.servers['withmem']['memory'], 32)
            self.assertEqual(troubleshooter.node_memory_gb, 32)
            self.assertEqual(troubleshooter.get_max_job_memory_gb(), 32 * 0.95)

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


class TestESSRemedies(unittest.TestCase):
    """
    Contains unit tests for the ESSRemedies contract
    """

    def test_as_dict_omits_the_defaults_and_writes_the_tag(self):
        """Test that as_dict writes the software tag and the fields that differ from their defaults"""
        self.assertEqual(SentinelRemedies().as_dict(), {'software': 'sentinel'})
        remedies = SentinelRemedies(options=('a',), cycles=3, flag=True, name='x', level=-1.5)
        self.assertEqual(remedies.as_dict(), {'software': 'sentinel', 'options': ['a'], 'cycles': 3, 'flag': True,
                                              'name': 'x', 'level': -1.5})
        self.assertEqual(remedies.as_trsh_keyword(), {base.REMEDIES_KEY: remedies.as_dict()})

    def test_the_dictionary_round_trip(self):
        """Test that from_dict rebuilds what as_dict wrote, with the lists as tuples"""
        remedies = SentinelRemedies(options=('a', 'b'), cycles=3, flag=True, name='x', level=2)
        self.assertEqual(SentinelRemedies.from_dict(remedies.as_dict()), remedies)
        self.assertEqual(SentinelRemedies.from_dict({'software': 'sentinel'}), SentinelRemedies())
        self.assertEqual(SentinelRemedies.from_dict({'software': 'sentinel', 'options': ['a']}).options, ('a',))

    def test_from_dict_rejects_malformed_content(self):
        """Test that from_dict raises for another software tag, an unknown key, a scalar list and a non-dict"""
        with self.assertRaisesRegex(ValueError, 'tagged with software "sentinel"'):
            SentinelRemedies.from_dict({'software': 'gaussian'})
        with self.assertRaises(ValueError):
            SentinelRemedies.from_dict({'cycles': 3})
        with self.assertRaises(ValueError):
            SentinelRemedies.from_dict('cycles')
        with self.assertRaisesRegex(ValueError, r'Unknown Sentinel remedies: \[\'other\'\]'):
            SentinelRemedies.from_dict({'software': 'sentinel', 'other': 1})
        with self.assertRaisesRegex(ValueError, 'The Sentinel remedy "options" must be a list'):
            SentinelRemedies.from_dict({'software': 'sentinel', 'options': 'a'})

    def test_check_types_messages(self):
        """Test that check_types names the field, the expected type and the value"""
        cases = [({'options': 'ab'}, 'The Sentinel remedy "options" must be a list of strings'),
                 ({'options': (1,)}, 'The Sentinel remedy "options" must be a list of strings'),
                 ({'flag': 1}, 'The Sentinel remedy "flag" must be a bool, got 1'),
                 ({'cycles': 1.5}, 'The Sentinel remedy "cycles" must be an int or None, got 1.5'),
                 ({'cycles': True}, 'The Sentinel remedy "cycles" must be an int or None, got True'),
                 ({'name': 3}, 'The Sentinel remedy "name" must be a string or None, got 3'),
                 ({'level': 'x'}, 'The Sentinel remedy "level" must be a number or None'),
                 ({'level': True}, 'The Sentinel remedy "level" must be a number or None, got True')]
        for kwargs, message in cases:
            with self.assertRaisesRegex(ValueError, message):
                SentinelRemedies(**kwargs)
        self.assertEqual(SentinelRemedies(level=1).level, 1)


class TestReadRemedies(unittest.TestCase):
    """
    Contains unit tests for the read_remedies function
    """

    def test_the_structured_form_is_preferred(self):
        """Test that remedies under the remedies key are read without calling the legacy upgrade"""
        calls = list()
        remedies = base.read_remedies({base.REMEDIES_KEY: {'software': 'sentinel', 'cycles': 4}, 'trsh': 'old text'},
                                      SentinelRemedies,
                                      lambda trsh_args: calls.append(trsh_args))
        self.assertEqual(remedies, SentinelRemedies(cycles=4))
        self.assertEqual(calls, list())

    def test_other_arguments_go_to_the_legacy_upgrade(self):
        """Test that arguments without the remedies key are passed to the legacy upgrade, a non-dict as empty"""
        calls = list()

        def upgrade(trsh_args):
            calls.append(trsh_args)
            return SentinelRemedies(cycles=9)

        for trsh_args, expected in [(None, dict()), (dict(), dict()), ({'trsh': 'text'}, {'trsh': 'text'}),
                                    ('text', dict())]:
            self.assertEqual(base.read_remedies(trsh_args, SentinelRemedies, upgrade), SentinelRemedies(cycles=9))
            self.assertEqual(calls[-1], expected)

    def test_remedies_of_another_software_raise(self):
        """Test that remedies tagged with another software raise instead of being translated"""
        with self.assertRaisesRegex(ValueError, 'tagged with software "sentinel"'):
            base.read_remedies({base.REMEDIES_KEY: {'software': 'gaussian'}}, SentinelRemedies,
                               lambda trsh_args: SentinelRemedies())


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
