#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.trsh.molpro module.

``insufficient_memory_4.out`` of ``arc/testing/trsh/molpro`` is the output of a real Molpro 2026.1 job, with the user
name replaced in its paths. ``insufficient_memory.out``, ``insufficient_memory_2.out``, ``insufficient_memory_3.out``
and ``unrecognized_basis_set.out`` are outputs of earlier Molpro versions. The other outputs of that directory are
assembled, not outputs of a Molpro run. Their lines are lines of the real outputs above, the sentence of the Molpro
manual that ends in ``IGNORE_ERROR option on the ORBITAL directive``, ``UNREASONABLE NORM. CALCULATION STOPPED`` of the
manual, and the messages ``? No convergence`` and ``?No convergence in rhfpr``, which are only the messages that ARC
looks for.
"""

import copy
import os
import re
import shutil
import tempfile
import unittest
import unittest.mock

from arc.common import ARC_TESTING_PATH, read_yaml_file, save_yaml_file
from arc.imports import settings
from arc.job.trsh import (MOLPRO_MIN_STACK_MW,
                          MOLPRO_TRSH_LEVEL_SHIFT,
                          REMEDIES_KEY,
                          MolproRemedies,
                          MolproTroubleshooter,
                          TrshContext,
                          TrshResult,
                          classify_molpro_program,
                          determine_ess_status,
                          get_molpro_history_processes,
                          get_molpro_history_remedies,
                          is_molpro_functional,
                          molpro_job_memory_gb,
                          molpro_stack_mw_per_process,
                          trsh_ess_job,
                          )
from arc.job.trsh.molpro import determine_molpro_status
from arc.level import Level

FIXTURES = os.path.join(ARC_TESTING_PATH, 'trsh', 'molpro')
SERVER = 'molpro_trsh_test_server'
SERVER_NODE_MEMORY_GB = 64.0


def make_context(keywords: list[str],
                 ess_trsh_methods: list[str] | None = None,
                 error: str = '',
                 memory_gb: float = 16,
                 cpu_cores: int = 8,
                 job_type: str = 'sp',
                 method: str = 'ccsd(t)',
                 is_ts: bool = False,
                 server: str | None = SERVER,
                 ) -> TrshContext:
    """
    Make the context of a failed Molpro job.
    """
    return TrshContext(label='ethanol',
                       level_of_theory=Level(method=method, basis='cc-pvtz'),
                       server=server,
                       job_status={'keywords': keywords, 'error': error},
                       job_type=job_type,
                       software='molpro',
                       fine=False,
                       memory_gb=memory_gb,
                       num_heavy_atoms=2,
                       cpu_cores=cpu_cores,
                       ess_trsh_methods=ess_trsh_methods if ess_trsh_methods is not None else list(),
                       is_ts=is_ts,
                       )


def status(name: str, job_type: str = 'sp') -> tuple[str, list[str], str, str]:
    """
    Determine the status of a fixture.
    """
    return determine_ess_status(output_path=os.path.join(FIXTURES, name), species_label='x', job_type=job_type)


def run_passes(keywords_per_pass: list[list[str]], **kwargs) -> tuple[list, list[str]]:
    """
    Run consecutive troubleshooting passes that share one troubleshooting history, each with the memory and the number
    of processes the previous pass returned.

    Returns:
        tuple[list, list[str]]: The result of each pass, and the final history.
    """
    methods = list()
    results = list()
    memory_gb = kwargs.pop('memory_gb', 16)
    cpu_cores = kwargs.pop('cpu_cores', 8)
    for keywords in keywords_per_pass:
        results.append(MolproTroubleshooter(make_context(keywords, methods, memory_gb=memory_gb, cpu_cores=cpu_cores,
                                                         **kwargs)).troubleshoot())
        memory_gb, cpu_cores = results[-1].memory, results[-1].cpu_cores
    return results, methods


def remedies_of(result) -> dict:
    """
    Get the remedies of a pass as a dictionary.
    """
    return result.trsh_keyword[REMEDIES_KEY] if result.trsh_keyword else dict()


class MolproTrshTestCase(unittest.TestCase):
    """
    A test case with a server whose node memory is defined.
    """

    def setUp(self):
        patcher = unittest.mock.patch.dict(settings['servers'], {SERVER: {'memory': SERVER_NODE_MEMORY_GB}})
        patcher.start()
        self.addCleanup(patcher.stop)


class TestMolproStatus(unittest.TestCase):
    """
    Contains unit tests for the status of a Molpro job
    """

    def test_a_basis_set_failure(self):
        """Test that the basis set failure keeps its keyword and message"""
        _, keywords, error, line = status('unrecognized_basis_set.out')
        self.assertEqual((keywords, error), (['BasisSet'], 'Unrecognized basis set 6-311G**'))
        self.assertIn('Basis library exhausted', line)

    def test_the_failure_of_an_hf_program_is_hf_unconverged(self):
        """Test that the module named in the error classifies a failure to converge, instead of any failure being
        a failure of the Hartree-Fock program"""
        state, keywords, error, _ = status('hf_unconverged.out')
        self.assertEqual((state, keywords, error), ('errored', ['HFUnconverged'], 'Unconverged in rhf'))

    def test_the_failure_of_an_mcscf_program_is_mcscf_unconverged(self):
        """Test that a failure to converge in MULTI is not a failure of the Hartree-Fock program"""
        self.assertEqual(status('multi_unconverged.out')[1], ['MCSCFUnconverged'])

    def test_the_failure_of_a_correlated_program_is_taken_from_the_banner_without_a_trailer(self):
        """Test that a failure to converge in a coupled cluster program is classified by the closest banner"""
        self.assertEqual(status('ccsd_unconverged.out')[1], ['CCUnconverged'])

    def test_the_failure_of_an_optimization_is_opt_unconverged(self):
        """Test that a failure to converge in the geometry optimization is classified as such"""
        self.assertEqual(status('optg_unconverged.out', 'opt')[1], ['OptUnconverged'])

    def test_an_unreasonable_norm(self):
        """Test that an unreasonable wave function norm is classified as such"""
        self.assertEqual(status('unreasonable_norm.out')[1:3], (['UnreasonableNorm'],
                                                                'UNREASONABLE NORM. CALCULATION STOPPED'))

    def test_the_orbital_error_exit_is_classified_by_the_program_that_produced_the_orbitals(self):
        """Test that the failure that suggests IGNORE_ERROR is a failure of the MCSCF here, not of Hartree-Fock"""
        self.assertEqual(status('ignore_error_multi.out')[1], ['MCSCFUnconverged'])

    def test_a_memory_failure_reports_the_memory_per_process_in_megawords(self):
        """Test the memory that each kind of failure of the fixtures reports"""
        expected = {'insufficient_memory.out': 23661.817216,
                    'insufficient_memory_2.out': 322.612384,
                    'insufficient_memory_3.out': 1111.34,
                    'insufficient_memory_4.out': 135.181476,
                    'triples_memory_without_full_io_line.out': 1111.34,
                    }
        for name, megawords in expected.items():
            with self.subTest(name=name):
                _, keywords, error, _ = status(name)
                self.assertEqual(keywords, ['Memory'])
                match = re.fullmatch(r'Memory required per process: ([\d.]+) MW', error)
                self.assertIsNotNone(match)
                self.assertAlmostEqual(float(match.group(1)), megawords, places=3)

    def test_the_triples_memory_is_read_without_a_full_io_line(self):
        """Test that the memory of a triples failure is read when the output has no full I/O line"""
        self.assertEqual(status('triples_memory_without_full_io_line.out')[2],
                         'Memory required per process: 1111.34 MW')

    def test_the_memory_of_the_real_job_adds_the_stack_in_use_to_the_array(self):
        """Test that the failed allocation of the real Molpro 2026.1 job is added to the stack that was in use"""
        _, _, error, line = status('insufficient_memory_4.out')
        self.assertAlmostEqual(float(error.split()[-2]), (67810212 + 67371264) / 1e6, places=6)
        self.assertIn('Insufficient memory to allocate a new array of length 67371264', line)

    def test_program_names_are_classified(self):
        """Test the classes of the programs that Molpro names"""
        for name, expected in (('RHF-SCF', 'HF'), ('rhf', 'HF'), ('UHF', 'HF'), ('UHF-SCF', 'HF'),
                               ('Restricted Hartree-Fock', 'HF'), ('Unrestricted Hartree-Fock', 'HF'),
                               ('RKS', 'KS'), ('KS-SCF', 'KS'), ('UKS', 'KS'), ('Kohn-Sham', 'KS'),
                               ('MULTI', 'MCSCF'), ('CCSD', 'CC'), ('CCSD(T)', 'CC'), ('RMP2', 'CC'),
                               ('MRCI', 'CC'), ('RS2C', 'CC'), ('OPTG', 'Opt'),
                               ('frequencies', None), ('FREQUENCIES', None), ('Binput', None), (None, None)):
            with self.subTest(name=name):
                self.assertEqual(classify_molpro_program(name), expected)

    def test_the_banners_of_molpro_2021_to_2026_are_read_case_insensitively(self):
        """Test that the failure of a program is classified by its banner, in either case, with its full name"""
        for banner, expected in (('Program * Restricted Hartree-Fock', 'HFUnconverged'),
                                 ('PROGRAM * RHF-SCF (OPEN SHELL)       Authors: W. Meyer', 'HFUnconverged'),
                                 ('Program * Unrestricted Hartree-Fock', 'HFUnconverged'),
                                 ('PROGRAM * UHF-SCF (OPEN SHELL)', 'HFUnconverged'),
                                 ('PROGRAM * KS-SCF', 'KSUnconverged'),
                                 ('Program * Kohn-Sham', 'KSUnconverged'),
                                 ('PROGRAM * CCSD (Closed-shell coupled cluster)  Authors: C. Hampel',
                                  'CCUnconverged'),
                                 ('PROGRAM * MULTI (Direct Multiconfiguration SCF)', 'MCSCFUnconverged'),
                                 ('PROGRAM * FREQUENCIES (Harmonic frequencies)', 'Unconverged')):
            for text in ('? No convergence', '?NO CONVERGENCE', ' no convergence'):
                with self.subTest(banner=banner, text=text):
                    lines = (' ' + banner, '', ' ITER', ' ' + text)
                    self.assertEqual(determine_molpro_status(tuple(reversed(lines)))[1], [expected])

    def test_the_trailer_is_read_with_or_without_the_question_mark(self):
        """Test that the program named by the trailer of the error classifies the failure, in either case"""
        for trailer in (' ? The problem occurs in rhf', ' The problem occurs in RHF', '?THE PROBLEM OCCURS IN rhf'):
            with self.subTest(trailer=trailer):
                lines = (' PROGRAM * CCSD (Closed-shell coupled cluster)', ' ? No convergence', trailer)
                self.assertEqual(determine_molpro_status(tuple(reversed(lines)))[1], ['HFUnconverged'])

    def test_the_program_comes_from_the_trailer_of_the_block_that_reported_the_error(self):
        """Test that the trailer of a later, unrelated error does not name the program of an earlier failure"""
        lines = [' Program * Restricted Hartree-Fock', ' ? No convergence'] + [' filler'] * 10 \
            + [' ? The problem occurs in ccsd']
        self.assertEqual(determine_molpro_status(tuple(reversed(lines)))[1], ['HFUnconverged'])

    def test_the_memory_line_is_read_on_a_single_line(self):
        """Test that the memory of the failure is read when the whole message is on one line"""
        for line, megawords in ((' insufficient memory available - require 228765625 have 62928590', 228.765625),
                                (' insufficient memory available - require              228765625  have ', 228.765625)):
            with self.subTest(line=line):
                _, keywords, error, _ = determine_molpro_status((line,))
                self.assertEqual((keywords, error), (['Memory'], f'Memory required per process: {megawords} MW'))

    def test_a_failure_in_an_unrecognized_program_is_unconverged(self):
        """Test that the failure to converge of a program that is not recognized has the generic keyword"""
        lines = (' PROGRAM * FREQUENCIES (Harmonic frequencies)', ' ? No convergence')
        self.assertEqual(determine_molpro_status(tuple(reversed(lines)))[1:3], (['Unconverged'],
                                                                                'Unconverged in FREQUENCIES'))

    def test_a_failure_in_an_rpa_driver_or_a_vibrational_program_is_not_a_kohn_sham_failure(self):
        """Test that KSRPA is classified with the correlated methods, which no remedy fixes, and not as Kohn-Sham,
        and that a vibrational program has its own keyword, which is refused as well"""
        for program, keyword in (('KSRPA', 'CCUnconverged'), ('DIRPA', 'CCUnconverged'), ('DFSAPT', 'CCUnconverged'),
                                 ('URPAX2', 'CCUnconverged'), ('RIRPA', 'CCUnconverged'),
                                 ('VSCF', 'VibUnconverged'), ('VPT2', 'VibUnconverged'),
                                 ('VMRCI', 'VibUnconverged'), ('VMCSCF', 'VibUnconverged')):
            with self.subTest(program=program):
                lines = (f' PROGRAM * {program} (a program)', ' ? No convergence')
                self.assertEqual(determine_molpro_status(tuple(reversed(lines)))[1], [keyword])
        with self.assertLogs('arc', level='ERROR'):
            results, _ = run_passes([['VibUnconverged']])
        self.assertTrue(results[0].couldnt_trsh)

    def test_the_hf_ignore_error_failure_is_hf_unconverged(self):
        """Test that the failure that suggests IGNORE_ERROR after a Hartree-Fock program is classified as such"""
        self.assertEqual(status('ignore_error_hf.out')[1], ['HFUnconverged'])


class TestMolproRemedies(unittest.TestCase):
    """
    Contains unit tests for the MolproRemedies class
    """

    def test_defaults_request_nothing(self):
        """Test that the default remedies are tagged with the software and request nothing"""
        remedies = MolproRemedies()
        self.assertEqual(remedies.as_dict(), {'software': 'molpro'})
        self.assertEqual(remedies.get_hf_options(), '')
        self.assertEqual(remedies.get_shift_directive(), '')

    def test_the_default_level_shift(self):
        """Test the level shift of the troubleshooting ladder"""
        self.assertEqual(MOLPRO_TRSH_LEVEL_SHIFT, (-1.0, -0.5))

    def test_the_shifts_are_the_closed_shell_and_the_open_shell_shifts(self):
        """Test the fields and the directive of the level shift of the restricted open-shell program"""
        remedies = MolproRemedies(shift_closed=-1.0, shift_open=-0.5)
        self.assertEqual(remedies.get_shift_directive(), 'shift,-1.0,-0.5;')
        with self.assertRaisesRegex(ValueError, 'Unknown Molpro remedies'):
            MolproRemedies.from_dict({'software': 'molpro', 'shift_alpha': -1.0, 'shift_beta': -0.5})

    def test_the_shifts_are_set_together(self):
        """Test that one shift without the other raises"""
        with self.assertRaisesRegex(ValueError, 'must be set together'):
            MolproRemedies(shift_closed=-1.0)
        with self.assertRaisesRegex(ValueError, 'must be set together'):
            MolproRemedies(shift_open=-0.5)

    def test_invalid_fields_raise(self):
        """Test that a bool or a string as a shift, a non-positive integer and an unknown interpolation raise"""
        for kwargs in [{'shift_closed': True, 'shift_open': -0.5}, {'shift_closed': '-1.0', 'shift_open': -0.5},
                       {'shift_closed': -1.0, 'shift_open': None}, {'shift_closed': -1.0, 'shift_open': [1]},
                       {'hf_maxdis': 0}, {'hf_nitord': -1}, {'memory_mw_per_process': 0}, {'optg_numhess': 0},
                       {'hf_iptyp': 'ADIIS'}, {'hf_so_sci': 1}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    MolproRemedies(**kwargs)

    def test_so_sci_excludes_the_shift_and_the_diis_options(self):
        """Test that the second-order algorithm cannot be combined with the options of the first-order one"""
        for kwargs in [{'shift_closed': -1.0, 'shift_open': -0.5}, {'hf_maxdis': 30}, {'hf_iptyp': 'DIIS'},
                       {'hf_nitord': 20}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, 'excludes'):
                    MolproRemedies(hf_so_sci=True, **kwargs)

    def test_integer_shifts_are_converted_to_floats(self):
        """Test that an integer shift is stored as a float"""
        remedies = MolproRemedies(shift_closed=-1, shift_open=0)
        self.assertEqual(remedies.shift_closed, -1.0)
        self.assertIsInstance(remedies.shift_closed, float)
        self.assertIsInstance(remedies.shift_open, float)

    def test_the_hf_options(self):
        """Test the options of the Hartree-Fock command, and that the Kohn-Sham command has no SO-SCI"""
        self.assertEqual(MolproRemedies(hf_so_sci=True).get_hf_options(), ',so-sci')
        self.assertEqual(MolproRemedies(hf_so_sci=True).get_hf_options(kohn_sham=True), '')
        self.assertEqual(MolproRemedies(hf_maxdis=30).get_hf_options(kohn_sham=True), ',maxdis=30')
        self.assertEqual(MolproRemedies(hf_so_sci=True).get_hf_maxit(), 40)
        self.assertEqual(MolproRemedies(hf_maxdis=30).get_hf_maxit(), 999)
        self.assertEqual(MolproRemedies(hf_maxdis=30, hf_iptyp='diis', hf_nitord=20).get_hf_options(),
                         ",maxdis=30,iptyp='DIIS',nitord=20")

    def test_the_basis_is_not_a_remedy(self):
        """Test that a basis remedy, which ARC no longer applies, is an unknown field"""
        with self.assertRaisesRegex(ValueError, 'Unknown Molpro remedies'):
            MolproRemedies.from_dict({'software': 'molpro', 'basis': 'cc-pVDZ'})

    def test_the_yaml_round_trip(self):
        """Test that remedies survive being written to a YAML file and read back"""
        scratch = tempfile.mkdtemp(prefix='arc_test_molpro_remedies_')
        self.addCleanup(shutil.rmtree, scratch, ignore_errors=True)
        path = os.path.join(scratch, 'restart.yml')
        remedies = MolproRemedies(shift_closed=-1.0, shift_open=-0.5, hf_maxdis=30, hf_iptyp='DIIS', hf_nitord=20,
                                  memory_mw_per_process=400, optg_numhess=5)
        save_yaml_file(path=path, content={'trsh': remedies.as_trsh_keyword()})
        self.assertEqual(MolproRemedies.from_dict(read_yaml_file(path)['trsh'][REMEDIES_KEY]), remedies)


class TestMolproMemoryModel(unittest.TestCase):
    """
    Contains unit tests for the conversion between the job memory and the stack memory per process
    """

    def test_the_stack_per_process_after_the_overhead(self):
        """Test the stack memory of the job of the real Molpro 2026.1 output, and a job that cannot hold a process"""
        self.assertEqual(molpro_stack_mw_per_process(42, 12), 169)
        self.assertLess(molpro_stack_mw_per_process(1, 12), 0)

    def test_the_job_memory_for_a_stack_per_process(self):
        """Test that the job memory is the inverse of the stack memory, with the overhead of every process"""
        self.assertAlmostEqual(molpro_job_memory_gb(169, 12), 41.93, places=1)
        for memory_gb, cores in ((42, 12), (16, 4), (100, 8)):
            stack = molpro_stack_mw_per_process(memory_gb, cores)
            self.assertLessEqual(molpro_job_memory_gb(stack, cores), memory_gb)
            self.assertGreater(molpro_job_memory_gb(stack + 1, cores), memory_gb)


class TestMolproHistory(unittest.TestCase):
    """
    Contains unit tests for the remedies read back from the troubleshooting history
    """

    def test_an_empty_history_requests_nothing(self):
        """Test that unrelated markers request no remedy"""
        self.assertEqual(get_molpro_history_remedies(list()), dict())
        self.assertEqual(get_molpro_history_remedies(['change_node', 'memory']), dict())

    def test_the_last_hf_rung_decides_the_hf_remedies(self):
        """Test the remedies of each rung of the Hartree-Fock ladder, each of which replaces the previous one"""
        shift = {'shift_closed': -1.0, 'shift_open': -0.5}
        self.assertEqual(get_molpro_history_remedies(['hf_shift']), shift)
        self.assertEqual(get_molpro_history_remedies(['hf_shift', 'hf_so_sci']), {'hf_so_sci': True})
        self.assertEqual(get_molpro_history_remedies(['hf_shift', 'hf_so_sci', 'hf_diis']),
                         {**shift, 'hf_maxdis': 30, 'hf_iptyp': 'DIIS', 'hf_nitord': 20})
        self.assertEqual(get_molpro_history_remedies(['hf_shift', 'hf_so_sci', 'hf_diis', 'hf_kain']),
                         {**shift, 'hf_maxdis': 10, 'hf_iptyp': 'KAIN', 'hf_nitord': 10})

    def test_the_shift_marker_of_an_earlier_version_of_arc_is_the_first_rung(self):
        """Test that the old marker requests the level shift"""
        self.assertEqual(get_molpro_history_remedies(['shift']), {'shift_closed': -1.0, 'shift_open': -0.5})

    def test_the_largest_memory_and_the_numhess_persist(self):
        """Test that the memory per process is the largest requested"""
        self.assertEqual(get_molpro_history_remedies(['molpro_stack_mw=400', 'molpro_stack_mw=1200',
                                                      'molpro_stack_mw=800', 'optg_numhess=5']),
                         {'memory_mw_per_process': 1200, 'optg_numhess': 5})


    def test_the_processes_only_decrease(self):
        """Test that the history requests the smallest number of processes recorded"""
        self.assertIsNone(get_molpro_history_processes(list()))
        self.assertIsNone(get_molpro_history_processes(['hf_shift', 'molpro_processes=x']))
        self.assertEqual(get_molpro_history_processes(['molpro_processes=5', 'hf_shift', 'molpro_processes=3',
                                                       'molpro_processes=4']), 3)


class TestMolproTroubleshooter(MolproTrshTestCase):
    """
    Contains unit tests for the troubleshooting ladders of Molpro
    """

    def test_the_remedies_class(self):
        """Test that the troubleshooter declares its remedies class"""
        self.assertIs(MolproTroubleshooter.remedies_class, MolproRemedies)

    def test_the_hf_ladder(self):
        """Test the remedies and the markers of each rung of the Hartree-Fock ladder, and its exhaustion"""
        results, methods = run_passes([['HFUnconverged']] * 4)
        shift = {'software': 'molpro', 'shift_closed': -1.0, 'shift_open': -0.5}
        self.assertEqual([remedies_of(result) for result in results],
                         [shift,
                          {'software': 'molpro', 'hf_so_sci': True},
                          {**shift, 'hf_maxdis': 30, 'hf_iptyp': 'DIIS', 'hf_nitord': 20},
                          {**shift, 'hf_maxdis': 10, 'hf_iptyp': 'KAIN', 'hf_nitord': 10}])
        self.assertEqual(methods, ['hf_shift', 'hf_so_sci', 'hf_diis', 'hf_kain'])
        self.assertEqual([result.shift for result in results], [''] * 4)
        self.assertEqual([result.memory for result in results], [16] * 4)
        with self.assertLogs('arc', level='ERROR'):
            result = MolproTroubleshooter(make_context(['HFUnconverged'], methods)).troubleshoot()
        self.assertTrue(result.couldnt_trsh)
        self.assertEqual(result.trsh_keyword, '')

    def test_a_memory_pass_between_hf_passes_keeps_the_shift(self):
        """Test that the shift persists across a memory rung, and the memory across the next shift rung"""
        results, methods = run_passes([['HFUnconverged'], ['Memory'], ['HFUnconverged']],
                                      memory_gb=42, cpu_cores=12)
        self.assertEqual(remedies_of(results[0]), {'software': 'molpro', 'shift_closed': -1.0, 'shift_open': -0.5})
        memory_pass = remedies_of(results[1])
        self.assertEqual((memory_pass['shift_closed'], memory_pass['shift_open']), (-1.0, -0.5))
        self.assertIn('memory_mw_per_process', memory_pass)
        self.assertEqual(remedies_of(results[2]), {'software': 'molpro', 'hf_so_sci': True,
                                                   'memory_mw_per_process': memory_pass['memory_mw_per_process']})
        self.assertEqual(methods[0], 'hf_shift')

    def test_the_memory_and_the_convergence_ladders_are_independent(self):
        """Test that a memory pass does not use up a rung of the convergence ladder, nor the reverse, so that
        a memory failure followed by two convergence failures is troubleshooted twice"""
        results, methods = run_passes([['Memory'], ['HFUnconverged'], ['HFUnconverged']])
        self.assertFalse(any(result.couldnt_trsh for result in results))
        self.assertEqual(methods[0].split('=')[0], 'molpro_stack_mw')
        self.assertEqual(methods[1:], ['hf_shift', 'hf_so_sci'])
        self.assertIn('memory_mw_per_process', remedies_of(results[2]))

    def test_repeated_memory_failures_raise_the_memory_each_time(self):
        """Test that each memory failure raises the stack memory per process"""
        results, _ = run_passes([['Memory'], ['Memory'], ['Memory']], error='')
        stacks = [remedies_of(result)['memory_mw_per_process'] for result in results]
        self.assertEqual(stacks, sorted(set(stacks)))

    def test_a_memory_failure_of_the_real_job(self):
        """Test the memory for the output of the real Molpro 2026.1 job, which needed 135.2 MW per process when it
        had 90 MW, run by a job that the adapter gives 100 MW"""
        _, keywords, error, _ = status('insufficient_memory_4.out')
        results, methods = run_passes([keywords], error=error, memory_gb=14, cpu_cores=12)
        self.assertEqual(remedies_of(results[0]), {'software': 'molpro', 'memory_mw_per_process': 200})
        self.assertEqual(methods, ['molpro_stack_mw=200'])
        self.assertEqual(results[0].cpu_cores, 12)
        self.assertAlmostEqual(results[0].memory, molpro_job_memory_gb(200, 12), delta=0.1)
        self.assertGreaterEqual(results[0].memory, molpro_job_memory_gb(200, 12))

    def test_the_memory_exceeds_the_current_stack_even_if_the_reported_amount_does_not(self):
        """Test that a reported amount that the stack already covers still raises the stack"""
        results, _ = run_passes([['Memory']], error='Memory required per process: 50.0 MW', memory_gb=42,
                                cpu_cores=12)
        self.assertEqual(remedies_of(results[0])['memory_mw_per_process'], 200)

    def test_a_memory_failure_without_an_amount_triples_the_stack(self):
        """Test the memory when Molpro reports no amount: three times the current stack, rounded up"""
        results, _ = run_passes([['Memory']], error='Additional memory required', memory_gb=42, cpu_cores=12)
        self.assertEqual(remedies_of(results[0])['memory_mw_per_process'], 600)

    def test_a_memory_requested_too_high_lowers_the_memory_once(self):
        """Test that a request reported as too high lowers the memory, and only once"""
        for error, memory in [('Memory requested is too high, used only 3.162 GB.', 4.5 * 3.162),
                              ('Memory requested is too high.', 16)]:
            with self.subTest(error=error):
                results, methods = run_passes([['Memory']] * 2, error=error, memory_gb=32)
                self.assertEqual([result.couldnt_trsh for result in results], [False, True])
                self.assertAlmostEqual(results[0].memory, memory, places=2)
                self.assertEqual(methods, ['memory_lowered'])

    def test_a_memory_requested_too_high_is_not_lowered_below_what_one_process_needs(self):
        """Test that the memory stops at what one process needs, and that a job that has no more than that is refused"""
        results, _ = run_passes([['Memory']], error='Memory requested is too high.', memory_gb=5)
        self.assertFalse(results[0].couldnt_trsh)
        self.assertAlmostEqual(results[0].memory, molpro_job_memory_gb(MOLPRO_MIN_STACK_MW, 1))
        results, methods = run_passes([['Memory']], error='Memory requested is too high.', memory_gb=2.9)
        self.assertTrue(results[0].couldnt_trsh)
        self.assertEqual(results[0].memory, 2.9)
        self.assertEqual(methods, list())

    def test_a_memory_requested_too_high_leaves_one_process_the_stack_of_the_history(self):
        """Test that the memory is not lowered below what one process needs for the stack Molpro reported needing"""
        context = make_context(['Memory'], ['molpro_stack_mw=1200'],
                               error='Memory requested is too high, used only 1.5 GB.', memory_gb=89.5, cpu_cores=8)
        result = MolproTroubleshooter(context).troubleshoot()
        self.assertFalse(result.couldnt_trsh)
        self.assertAlmostEqual(result.memory, molpro_job_memory_gb(1200, 1))
        self.assertEqual(molpro_stack_mw_per_process(result.memory, 1), 1200)
        self.assertEqual(remedies_of(result)['memory_mw_per_process'], 1200)

    def test_the_processes_are_reduced_when_the_memory_does_not_fit_on_the_node(self):
        """Test that a stack that needs more than the node allows reduces the number of processes"""
        _, keywords, error, _ = status('insufficient_memory_3.out')
        results, methods = run_passes([keywords], error=error, memory_gb=32, cpu_cores=8)
        self.assertEqual(remedies_of(results[0])['memory_mw_per_process'], 1200)
        self.assertEqual(results[0].cpu_cores, 5)
        self.assertEqual(methods, ['molpro_processes=5', 'molpro_stack_mw=1200'])
        self.assertLessEqual(results[0].memory, SERVER_NODE_MEMORY_GB * 0.95)
        self.assertGreaterEqual(results[0].memory, molpro_job_memory_gb(1200, 5))

    def test_a_memory_failure_that_no_process_can_hold_is_not_troubleshooted(self):
        """Test that the fixture that asks for 23.7 billion words is refused, since not one process fits the node"""
        _, keywords, error, _ = status('insufficient_memory.out')
        with self.assertLogs('arc', level='ERROR'):
            results, methods = run_passes([keywords], error=error, memory_gb=32, cpu_cores=8)
        self.assertTrue(results[0].couldnt_trsh)
        self.assertEqual(results[0].trsh_keyword, '')
        self.assertEqual(methods, list())
        self.assertIn('does not fit', results[0].output_errors[0])

    def test_the_memory_of_the_second_fixture(self):
        """Test the memory for a failure that reports an array and no stack"""
        _, keywords, error, _ = status('insufficient_memory_2.out')
        results, _ = run_passes([keywords], error=error, memory_gb=32, cpu_cores=8)
        self.assertEqual(remedies_of(results[0])['memory_mw_per_process'], 400)
        self.assertEqual(results[0].cpu_cores, 8)
        self.assertGreaterEqual(results[0].memory, molpro_job_memory_gb(400, 8))

    def test_the_numerical_hessian_rung(self):
        """Test the numerical Hessian every 5 iterations for the optimization of a species that is not a TS"""
        for method in ('hf', 'wb97xd', 'mp2', 'df-mp2', 'df-mp2-f12'):
            with self.subTest(method=method):
                results, methods = run_passes([['OptUnconverged']], job_type='opt', method=method)
                self.assertEqual(remedies_of(results[0]), {'software': 'molpro', 'optg_numhess': 5})
                self.assertEqual(methods, ['optg_numhess=5'])

    def test_the_numerical_hessian_rung_is_refused_where_it_does_not_apply(self):
        """Test that a TS, a correlated method, a job that is not an optimization and a second attempt get none"""
        cases = [{'job_type': 'opt', 'is_ts': True, 'method': 'hf'},
                 {'job_type': 'opt', 'method': 'ccsd(t)'},
                 {'job_type': 'opt', 'method': 'mp2-f12'},
                 {'job_type': 'sp', 'method': 'hf'}]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertLogs('arc', level='ERROR'):
                    results, _ = run_passes([['OptUnconverged']], **kwargs)
                self.assertTrue(results[0].couldnt_trsh)
                self.assertEqual(results[0].trsh_keyword, '')
        with self.assertLogs('arc', level='ERROR'):
            results, _ = run_passes([['OptUnconverged']] * 2, job_type='opt', method='hf')
        self.assertTrue(results[1].couldnt_trsh)

    def test_failures_that_no_remedy_fixes_are_refused(self):
        """Test that an MCSCF or coupled cluster failure and an unreasonable norm are not retried, and that the
        reason is reported"""
        for keyword in ('MCSCFUnconverged', 'CCUnconverged', 'UnreasonableNorm'):
            with self.subTest(keyword=keyword):
                methods = list()
                with self.assertLogs('arc', level='ERROR'):
                    result = MolproTroubleshooter(make_context([keyword], methods)).troubleshoot()
                self.assertTrue(result.couldnt_trsh)
                self.assertEqual(result.trsh_keyword, '')
                self.assertEqual(methods, list())
                self.assertIn('Could not troubleshoot', result.output_errors[0])

    def test_the_ignore_error_failure_is_never_given_ignore_error(self):
        """Test that a failure that Molpro suggests IGNORE_ERROR for is classified by its program: an MCSCF is
        refused, and a Hartree-Fock program takes the ladder, with no remedy that IGNORE_ERROR is part of"""
        _, keywords, _, _ = status('ignore_error_multi.out')
        with self.assertLogs('arc', level='ERROR'):
            results, _ = run_passes([keywords])
        self.assertTrue(results[0].couldnt_trsh)
        self.assertNotIn('IGNORE_ERROR', str(results[0]))
        _, keywords, _, _ = status('ignore_error_hf.out')
        results, methods = run_passes([keywords])
        self.assertFalse(results[0].couldnt_trsh)
        self.assertEqual(methods, ['hf_shift'])
        self.assertNotIn('IGNORE_ERROR', str(results[0]))

    def test_a_basis_marker_in_the_history_does_not_break_the_ladder(self):
        """Test that the vdz markers of an earlier version are skipped on the way to the next rung"""
        for methods in (['shift', 'vdz'], ['shift', 'vdz', 'vdz & shift']):
            result = MolproTroubleshooter(make_context(['HFUnconverged'], list(methods))).troubleshoot()
            self.assertEqual(remedies_of(result), {'software': 'molpro', 'hf_so_sci': True})
            self.assertFalse(result.couldnt_trsh)

    def test_the_numerical_hessian_is_only_for_functionals_and_methods_with_analytic_gradients(self):
        """Test that a Molpro program that ARC labels as a density functional (dcsd, mp4, rs2c, sapt, mppt) is not
        given numhess, while a functional, Hartree-Fock and density-fitted MP2 are"""
        for method in ('dcsd', 'mp4', 'rs2c', 'rs2', 'rs3', 'sapt', 'mppt', 'ccsd(t)', 'mp2-f12'):
            with self.subTest(method=method):
                results, methods = run_passes([['OptUnconverged']], job_type='opt', method=method)
                self.assertTrue(results[0].couldnt_trsh)
                self.assertEqual(methods, list())
        for method in ('b3lyp', 'wb97xd', 'hf', 'uhf', 'df-mp2', 'mp2', 'df-mp2-f12', 'df-mp2-f12c'):
            with self.subTest(method=method):
                results, methods = run_passes([['OptUnconverged']], job_type='opt', method=method)
                self.assertEqual(methods, ['optg_numhess=5'])
                self.assertFalse(results[0].couldnt_trsh)

    def test_the_molpro_programs_that_are_labelled_as_a_functional_are_classified(self):
        """Test that each Molpro program name listed here, which a level of theory labels as a density functional,
        has a class and is not a functional, that the random-phase approximation drivers and the vibrational methods
        have the classes of their kind, and that each functional name listed here has no class and is a functional"""
        programs = ('rs2 rs3 rs2c rs2-f12 df-rs2 mp4 lmp4 mp4(sdq) dcsd dcsd-f12 qcsid fci fullci sapt dfsapt mppt '
                    'eom adc(2) lt-df-lcc2 lt-df-ladc(2) vpt2 vscf vmrci vmcscf rpa dirpa ksrpa rpax2 urpax2 urpa '
                    'rirpa urirpa scrpa df-rpa lt-rpa acfd acfdt df-mcscf multi mcscf casscf '
                    'mrci mrci-f12 cipt2 caspt2 nevpt2 acpf aqcc cepa pno-caspt2 pno-lccsd(t)-f12 ccsd(t)-f12 lmp2 '
                    'mp2-r12').split()
        for program in programs:
            with self.subTest(program=program):
                self.assertIsNotNone(classify_molpro_program(program))
                self.assertFalse(is_molpro_functional(Level(method=program, basis='cc-pvtz', software='molpro')))
        for program in ('rpa', 'dirpa', 'ksrpa', 'rpax2', 'urpax2', 'urpa', 'rirpa', 'urirpa', 'scrpa', 'df-rpa',
                        'lt-rpa', 'acfd', 'acfdt', 'sapt', 'dfsapt'):
            self.assertEqual(classify_molpro_program(program), 'CC', msg=program)
        self.assertIsNone(classify_molpro_program('drpa'))
        for program in ('vpt2', 'vscf', 'vmp2', 'vci', 'vmrci', 'vmcscf'):
            self.assertEqual(classify_molpro_program(program), 'Vib', msg=program)
        self.assertEqual(classify_molpro_program('ks'), 'KS')
        for functional in ('b3lyp', 'wb97xd', 'pbe0', 'tpssh', 'm06-2x', 'revpbe', 'cam-b3lyp', 'b97', 'lc-wpbe',
                           'mpw1k', 'pw91', 'lda', 'rpbe', 'wb97x-v'):
            with self.subTest(functional=functional):
                self.assertIsNone(classify_molpro_program(functional))
                self.assertTrue(is_molpro_functional(Level(method=functional, basis='cc-pvtz', software='molpro')))

    def test_a_server_without_a_node_memory_caps_the_memory_at_the_requested_memory(self):
        """Test that a troubleshooting pass through trsh_ess_job does not raise the memory beyond the requested
        memory when the server defines no node memory, reduces the processes instead, and leaves the servers
        setting as it was"""
        settings['servers'][SERVER].pop('memory')
        before = copy.deepcopy(settings['servers'])
        job_status = {'keywords': ['Memory'], 'error': 'Memory required per process: 1111.34 MW'}
        methods = list()
        with self.assertLogs('arc', level='WARNING'):
            result = TrshResult(*trsh_ess_job('ethanol', {'method': 'ccsd(t)', 'basis': 'cc-pvtz'}, SERVER,
                                              job_status, 'sp', 'molpro', False, 16, 2, 8, methods))
        self.assertFalse(result.couldnt_trsh)
        self.assertEqual(result.memory, 16)
        self.assertEqual(result.cpu_cores, 1)
        self.assertEqual(methods, ['molpro_processes=1', 'molpro_stack_mw=1200'])
        self.assertLessEqual(molpro_job_memory_gb(1200, 1), 16)
        self.assertEqual(settings['servers'], before)
        self.assertNotIn('memory', settings['servers'][SERVER])

    def test_an_unknown_server_caps_the_memory_at_the_requested_memory(self):
        """Test that a context without a server never raises the memory beyond the request"""
        results, _ = run_passes([['Memory']], error='Memory required per process: 1111.34 MW', server=None)
        self.assertEqual(remedies_of(results[0])['memory_mw_per_process'], 1200)
        self.assertEqual(results[0].memory, 16)
        self.assertEqual(results[0].cpu_cores, 1)

    def test_the_memory_is_raised_up_to_the_node_memory_before_the_processes_are_reduced(self):
        """Test that a stack that the node holds on every process raises the memory and keeps the processes"""
        results, _ = run_passes([['Memory']], error='Memory required per process: 1111.34 MW', memory_gb=16,
                                cpu_cores=4)
        self.assertEqual(results[0].cpu_cores, 4)
        self.assertGreaterEqual(results[0].memory, molpro_job_memory_gb(1200, 4))
        self.assertLessEqual(results[0].memory, SERVER_NODE_MEMORY_GB * 0.95)

    def test_a_memory_requested_too_high_keeps_the_remedies_of_the_history(self):
        """Test that lowering the memory of a request reported as too high keeps the remedies of the history"""
        context = make_context(['Memory'], ['hf_shift', 'molpro_stack_mw=400'],
                               error='Memory requested is too high, used only 3.1 GB.')
        result = MolproTroubleshooter(context).troubleshoot()
        self.assertAlmostEqual(result.memory, 4.5 * 3.1, places=2)
        self.assertEqual(remedies_of(result), {'software': 'molpro', 'shift_closed': -1.0, 'shift_open': -0.5,
                                               'memory_mw_per_process': 400})

    def test_the_processes_only_decrease_across_passes(self):
        """Test that a pass never raises the processes back above the smallest the history records"""
        for methods, cores, expected in ((['molpro_processes=5'], 8, 5),
                                         (['molpro_processes=5', 'molpro_processes=3'], 8, 3),
                                         (['molpro_processes=5'], 2, 2)):
            with self.subTest(methods=methods, cores=cores):
                context = make_context(['HFUnconverged'], list(methods), cpu_cores=cores)
                self.assertEqual(MolproTroubleshooter(context).troubleshoot().cpu_cores, expected)

    def test_a_generic_unconverged_failure_takes_the_hf_ladder(self):
        """Test that a failure to converge in an unrecognized program takes the shift first, not a refusal"""
        results, methods = run_passes([['Unconverged']] * 2)
        self.assertEqual(methods, ['hf_shift', 'hf_so_sci'])
        self.assertEqual(remedies_of(results[0]), {'software': 'molpro', 'shift_closed': -1.0, 'shift_open': -0.5})
        self.assertFalse(any(result.couldnt_trsh for result in results))

    def test_the_kohn_sham_ladder_skips_so_sci(self):
        """Test that a Kohn-Sham failure takes the shift, DIIS and KAIN rungs, and is then exhausted"""
        results, methods = run_passes([['KSUnconverged']] * 3, method='b3lyp')
        shift = {'software': 'molpro', 'shift_closed': -1.0, 'shift_open': -0.5}
        self.assertEqual([remedies_of(result) for result in results],
                         [shift,
                          {**shift, 'hf_maxdis': 30, 'hf_iptyp': 'DIIS', 'hf_nitord': 20},
                          {**shift, 'hf_maxdis': 10, 'hf_iptyp': 'KAIN', 'hf_nitord': 10}])
        self.assertEqual(methods, ['hf_shift', 'hf_diis', 'hf_kain'])
        with self.assertLogs('arc', level='ERROR'):
            result = MolproTroubleshooter(make_context(['KSUnconverged'], methods, method='b3lyp')).troubleshoot()
        self.assertTrue(result.couldnt_trsh)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
