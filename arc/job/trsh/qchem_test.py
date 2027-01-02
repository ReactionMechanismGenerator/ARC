#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.trsh.qchem module.

The output files ``ts_converged.out``, ``ts_max_cycles.out``, ``opt_converged.out``, ``opt_max_cycles_rem.out``
and ``opt_max_cycles_geom_opt.out`` of ``arc/testing/trsh/qchem`` and the scans of
``arc/testing/rotor_scans/QChem_methanol`` are outputs of real Q-Chem 6.1 jobs (b3lyp, with def2-svp or def2-tzvp),
trimmed to the head, the input echo, the starting geometry and the last steps of the optimizer or the points of the
scan, with every kept line verbatim except the scratch path and the license line, which are replaced.
``ts_max_cycles_near_converged.out`` holds steps 1, 49 and 50 of the output of a real Q-Chem 6.1 transition state
search (wb97x-d3/def2-svp) that converged at step 74, followed by the closing lines of one that ran out of cycles.
``H2_opt.out`` is also a real output. The other output files (``scf_failed.out``, ``illegal_rem_input.out``,
``unknown_crash.out`` and ``completed_with_normal_error_lines.out``) are assembled.
"""

import os
import shutil
import tempfile
import unittest
import unittest.mock

from arc.common import ARC_TESTING_PATH, read_yaml_file, save_yaml_file
from arc.imports import settings
from arc.job.trsh import (REMEDIES_KEY,
                          QChemRemedies,
                          QChemTroubleshooter,
                          TrshContext,
                          determine_ess_status,
                          get_qchem_history_remedies,
                          get_qchem_ts_restart_xyz,
                          is_qchem_ts_restart,
                          qchem_method_has_analytic_hessian,
                          )
from arc.job.trsh.qchem import QCHEM_MIN_JOB_MEMORY_GB, determine_qchem_status
from arc.level import Level
from arc.testing.qchem_outputs import QCHEM_CHAIN_SCAN, qchem_chain_failures, qchem_irc_truncations

FIXTURES = os.path.join(ARC_TESTING_PATH, 'trsh', 'qchem')
SCANS = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'QChem_methanol')


def make_context(keywords: list[str],
                 ess_trsh_methods: list[str] | None = None,
                 method: str = 'wb97xd',
                 memory_gb: float = 16,
                 server: str | None = None,
                 error: str = '',
                 job_args: dict | None = None,
                 has_constraints: bool = False,
                 has_restart_geometry: bool = False,
                 ) -> TrshContext:
    """
    Make the context of a failed Q-Chem job.
    """
    return TrshContext(label='ethanol',
                       level_of_theory=Level(method=method, basis='def2tzvp'),
                       server=server,
                       job_status={'keywords': keywords, 'error': error},
                       job_type='opt',
                       software='qchem',
                       fine=False,
                       memory_gb=memory_gb,
                       num_heavy_atoms=2,
                       cpu_cores=8,
                       ess_trsh_methods=ess_trsh_methods if ess_trsh_methods is not None else list(),
                       job_args=job_args,
                       has_constraints=has_constraints,
                       has_restart_geometry=has_restart_geometry,
                       )


def run_passes(keywords_per_pass: list[list[str]], **kwargs) -> tuple[list, list[str]]:
    """
    Run consecutive troubleshooting passes that share one troubleshooting history, each with the memory the previous
    pass returned.

    Returns:
        tuple[list, list[str]]: The result of each pass, and the final history.
    """
    methods = list()
    results = list()
    memory_gb = kwargs.pop('memory_gb', 16)
    for keywords in keywords_per_pass:
        results.append(QChemTroubleshooter(make_context(keywords, methods, memory_gb=memory_gb, **kwargs))
                       .troubleshoot())
        memory_gb = results[-1].memory
    return results, methods


def remedies_of(result) -> dict:
    """
    Get the remedies of a pass as a dictionary.
    """
    return result.trsh_keyword[REMEDIES_KEY] if result.trsh_keyword else dict()


class TestQChemStatus(unittest.TestCase):
    """
    Contains unit tests for the status of a Q-Chem job, read from output files
    """

    @staticmethod
    def status(name: str, job_type: str = 'opt') -> tuple[str, list[str], str, str]:
        """
        Determine the status of a fixture.
        """
        return determine_ess_status(output_path=os.path.join(FIXTURES, name), species_label='H2', job_type=job_type)

    def test_a_completed_job(self):
        """Test that a completed job is done, even if its output has lines that mention a normal error"""
        self.assertEqual(self.status('H2_opt.out'), ('done', list(), '', ''))
        self.assertEqual(self.status('completed_with_normal_error_lines.out', 'sp'), ('done', list(), '', ''))

    def test_a_cycle_limit_of_libopt3_is_a_cycle_limit_failure(self):
        """Test that the error that LIBOPT3 exits with at the cycle limit, set in $rem or in $geom_opt, is classified
        as such for a minimization and for a transition state search"""
        for name, job_types in (('opt_max_cycles_rem.out', ('opt', 'conf_opt', 'optfreq')),
                                ('opt_max_cycles_geom_opt.out', ('opt', 'conf_opt', 'optfreq')),
                                ('ts_max_cycles.out', ('opt', 'optfreq', 'ts'))):
            for job_type in job_types:
                with self.subTest(name=name, job_type=job_type):
                    status, keywords, error, line = self.status(name, job_type)
                    self.assertEqual((status, keywords, error),
                                     ('errored', ['MaxOptCycles'], 'Maximum optimization cycles reached.'))
                    self.assertIn('Optimization reached max iterations', line)

    def test_the_reaction_path_outputs_and_the_hessian_output_are_done(self):
        """Test that the outputs of the frequency job with VIBMAN_PRINT 4, and of the frequency and reaction path
        jobs of an IRC job in either direction, are done"""
        for path, job_type in ((os.path.join('freq', 'QChem_hessian', 'freq_v4.out'), 'freq'),
                               (os.path.join('irc', 'QChem_rpath', 'irc_p1.out'), 'irc'),
                               (os.path.join('irc', 'QChem_rpath', 'irc_m1.out'), 'irc')):
            with self.subTest(path=path):
                self.assertEqual(determine_ess_status(output_path=os.path.join(ARC_TESTING_PATH, path),
                                                      species_label='TS0', job_type=job_type),
                                 ('done', list(), '', ''))

    def test_an_output_of_more_than_one_job_is_done_only_if_its_last_job_ended(self):
        """Test that a truncation of a real two-job output (an IRC job, and an optfreq job) is not done, whatever job
        it was cut in, although the closing banner of the first job is in it, and that the complete output is done"""
        irc = os.path.join(ARC_TESTING_PATH, 'irc', 'QChem_rpath', 'irc_m1.out')
        optfreq = os.path.join(ARC_TESTING_PATH, 'xyz', 'qchem_output.out')
        with open(optfreq) as f:
            optfreq_lines = f.readlines()
        second_job = next(i for i, line in enumerate(optfreq_lines) if line.startswith('Running Job 2 of 2'))
        cases = [('irc', name, cut) for name, cut in qchem_irc_truncations(irc).items()]
        cases += [('optfreq', 'after the first job', optfreq_lines[:second_job]),
                  ('optfreq', 'in the second job', optfreq_lines[:second_job + 200]),
                  ('optfreq', 'before the closing banner', optfreq_lines[:-8])]
        for job_type, name, cut in cases:
            with self.subTest(job_type=job_type, name=name):
                status, keywords, error, line = determine_qchem_status(reverse_lines=tuple(cut[::-1]),
                                                                       species_label='TS0', job_type=job_type)
                self.assertEqual((status, keywords), ('errored', ['Unknown']))
        with open(irc) as f:
            complete = f.readlines()
        self.assertEqual(determine_qchem_status(reverse_lines=tuple(complete[::-1]), species_label='TS0',
                                                job_type='irc'), ('done', list(), '', ''))
        self.assertEqual(determine_qchem_status(reverse_lines=tuple(optfreq_lines[::-1]), species_label='TS0',
                                                job_type='optfreq'), ('done', list(), '', ''))

    def test_an_error_of_the_reaction_path_job_is_classified_like_that_of_any_job(self):
        """Test that an SCF failure in the second job of an IRC output is classified as an SCF failure"""
        with open(os.path.join(ARC_TESTING_PATH, 'irc', 'QChem_rpath', 'irc_m1.out')) as f:
            lines = f.readlines()
        second_direction = max(i for i, line in enumerate(lines) if 'Starting direction for rxn path' in line)
        cut = lines[:second_direction + 50] + [' SCF failed to converge\n']
        status, keywords, error, line = determine_qchem_status(reverse_lines=tuple(cut[::-1]), species_label='TS0',
                                                               job_type='irc')
        self.assertEqual((status, keywords, error), ('errored', ['SCF'], 'SCF failed'))

    def test_a_cycle_limit_of_a_scan_is_a_cycle_limit_failure(self):
        """Test that the message of the earlier optimizer, which a scan point reaches, fails the scan job, and that
        the scan of a minimum that completed is done"""
        status, keywords, error, line = determine_ess_status(output_path=os.path.join(SCANS, 'scan_sym.out'),
                                                             species_label='CH3OH', job_type='scan')
        self.assertEqual((status, keywords, error),
                         ('errored', ['MaxOptCycles'], 'Maximum optimization cycles reached.'))
        self.assertIn('MAXIMUM OPTIMIZATION CYCLES REACHED', line)
        self.assertEqual(determine_ess_status(output_path=os.path.join(SCANS, 'scan_nosym.out'),
                                              species_label='CH3OH', job_type='scan'),
                         ('done', list(), '', ''))

    def test_a_scan_that_ran_as_a_chain_of_optimizations_is_done_only_if_every_one_converged(self):
        """Test that a real scan that ran as a chain of constrained optimizations is done, and that a chain cut before
        its last job ended is not done, a chain whose first optimization did not converge, which Q-Chem ran on past,
        is a cycle limit failure, and a chain that reached a cycle limit in its first job is one too"""
        self.assertEqual(determine_ess_status(output_path=QCHEM_CHAIN_SCAN, species_label='butane', job_type='scan'),
                         ('done', list(), '', ''))
        failures = qchem_chain_failures(QCHEM_CHAIN_SCAN)
        for name, cut in failures.items():
            with self.subTest(name=name):
                status, keywords, error, line = determine_qchem_status(reverse_lines=tuple(cut[::-1]),
                                                                       species_label='butane', job_type='scan')
                if name == 'with a first job that did not converge':
                    self.assertEqual((status, keywords, error),
                                     ('errored', ['MaxOptCycles'], 'Maximum optimization cycles reached.'))
                    self.assertIn('Final energy is   -158.451347097916', line)
                else:
                    self.assertEqual((status, keywords), ('errored', ['Unknown']))
        unconverged = failures['with a first job that did not converge']
        first_energy = next(i for i, line in enumerate(unconverged) if 'Final energy is' in line)
        limited = unconverged[:first_energy] + [' MAXIMUM OPTIMIZATION CYCLES REACHED\n'] + unconverged[first_energy:]
        status, keywords, error, line = determine_qchem_status(reverse_lines=tuple(limited[::-1]),
                                                               species_label='butane', job_type='scan')
        self.assertEqual((status, keywords), ('errored', ['MaxOptCycles']))
        self.assertIn('MAXIMUM OPTIMIZATION CYCLES REACHED', line)

    @staticmethod
    def classify(lines: list[str], job_type: str) -> tuple[str, list[str], str, str]:
        """
        Determine the status of the lines of an output.
        """
        return determine_qchem_status(tuple(reversed(lines)), 'H2', job_type)

    @staticmethod
    def read(name: str) -> list[str]:
        """
        Read the lines of a fixture.
        """
        with open(os.path.join(FIXTURES, name)) as f:
            return f.read().splitlines()

    def test_a_minimization_needs_the_optimization_converged_block(self):
        """Test that an optimization that ends normally without the OPTIMIZATION CONVERGED block is a cycle limit
        failure for every job type that optimizes, and that a job type that does not optimize is done"""
        lines = [line for line in self.read('opt_converged.out') if 'OPTIMIZATION CONVERGED' not in line]
        for job_type in ('opt', 'conf_opt', 'optfreq'):
            with self.subTest(job_type=job_type):
                self.assertEqual(self.classify(lines, job_type)[:3],
                                 ('errored', ['MaxOptCycles'], 'Maximum optimization cycles reached.'))
        self.assertEqual(self.classify(lines, 'sp'), ('done', list(), '', ''))

    def test_a_transition_state_search_needs_the_transition_state_converged_block(self):
        """Test that a transition state search, by its job type or by the echoed JOBTYPE ts in any case, with an
        equals sign or a comment, is done with the TRANSITION STATE CONVERGED block that LIBOPT3 prints in place of
        OPTIMIZATION CONVERGED, and is a cycle limit failure without it, as a minimization is without its block"""
        converged = self.read('ts_converged.out')
        for job_type in ('opt', 'optfreq', 'ts'):
            with self.subTest(job_type=job_type):
                self.assertEqual(self.classify(converged, job_type), ('done', list(), '', ''))
        without_block = [line for line in converged if 'TRANSITION STATE CONVERGED' not in line]
        for echo in ('JOBTYPE       ts', 'jobtype = TS', '  JobType ts  ! the saddle point'):
            lines = [echo if line == 'JOBTYPE       ts' else line for line in converged]
            without = [echo if line == 'JOBTYPE       ts' else line for line in without_block]
            for job_type in ('opt', 'optfreq'):
                with self.subTest(echo=echo, job_type=job_type):
                    self.assertEqual(self.classify(lines, job_type), ('done', list(), '', ''))
                    self.assertEqual(self.classify(without, job_type)[:3],
                                     ('errored', ['MaxOptCycles'], 'Maximum optimization cycles reached.'))
        self.assertEqual(self.classify(without_block, 'ts')[1], ['MaxOptCycles'])

    def test_the_frequency_job_of_an_optfreq_output_does_not_change_the_verdict_of_its_optimization(self):
        """Test that the second job of a multi-job output, whose echoed JOBTYPE is freq, neither fails a converged
        optimization nor converges the one that reached its cycle limit"""
        frequency_job = ['@@@', '$molecule', 'read', '$end', '$rem', 'JOBTYPE       freq', '$end']
        for name in ('opt_converged.out', 'ts_converged.out'):
            with self.subTest(name=name):
                self.assertEqual(self.classify(self.read(name) + frequency_job, 'optfreq'), ('done', list(), '', ''))
        lines = [line for line in self.read('ts_converged.out') if 'TRANSITION STATE CONVERGED' not in line]
        self.assertEqual(self.classify(lines + frequency_job, 'optfreq')[1], ['MaxOptCycles'])

    def test_a_transition_state_search_of_the_earlier_optimizer_is_converged_by_its_own_banner(self):
        """Test that a transition state search that prints the OPTIMIZATION CONVERGED banner, which the earlier
        optimizer prints for it (a constrained search, the OPTIMIZE driver, or Q-Chem 4.4), is done, and that a
        search with neither banner is not"""
        path = os.path.join(ARC_TESTING_PATH, 'xyz', 'qchem_output.out')
        with open(path) as f:
            lines = f.read().splitlines()
        self.assertIn('JOBTYPE       ts', lines)
        for job_type in ('opt', 'ts'):
            with self.subTest(job_type=job_type):
                self.assertEqual(self.classify(lines, job_type), ('done', list(), '', ''))
        lines = ['JOBTYPE       ts' if line == 'JOBTYPE       opt' else line for line in self.read('opt_converged.out')]
        self.assertIn('JOBTYPE       ts', lines)
        self.assertEqual(self.classify(lines, 'opt'), ('done', list(), '', ''))
        without = [line for line in lines if 'OPTIMIZATION CONVERGED' not in line]
        status, keywords, error, line = self.classify(without, 'opt')
        self.assertEqual((status, keywords), ('errored', ['MaxOptCycles']))
        self.assertIn('Final energy is', line)

    def test_an_optimization_that_converged_is_done(self):
        """Test that the starred OPTIMIZATION CONVERGED block of LIBOPT3 and of the earlier optimizer is done"""
        for name in ('opt_converged.out', 'H2_opt.out'):
            for job_type in ('opt', 'conf_opt', 'optfreq'):
                with self.subTest(name=name, job_type=job_type):
                    self.assertEqual(self.status(name, job_type), ('done', list(), '', ''))
        self.assertEqual(self.status('ts_converged.out', 'sp'), ('done', list(), '', ''))

    def test_an_scf_failure(self):
        """Test that an SCF failure is classified as one, with the DIIS error column ignored"""
        status, keywords, error, line = self.status('scf_failed.out', 'sp')
        self.assertEqual((status, keywords, error), ('errored', ['SCF'], 'SCF failed'))
        self.assertIn('SCF failed', line)

    def test_a_rejected_input_is_an_input_error_and_not_an_scf_failure(self):
        """Test that Q-Chem rejecting a variable of the input is classified as such"""
        status, keywords, error, _ = self.status('illegal_rem_input.out', 'sp')
        self.assertEqual((status, keywords), ('errored', ['InputError']))
        self.assertIn('Illegal rem input', error)

    def test_a_job_that_stops_without_a_message_is_unknown(self):
        """Test that an output that stops inside the SCF, with no banner and no message, is an unknown failure, and
        that the DIIS error of its SCF header is not read as an error"""
        status, keywords, error, _ = self.status('unknown_crash.out', 'sp')
        self.assertEqual((status, keywords), ('errored', ['Unknown']))
        self.assertEqual(error, 'QChem job terminated for an unknown reason.')

    def test_a_line_that_merely_contains_the_word_error_does_not_classify_a_failure(self):
        """Test that a line with the word error that is not a known message is returned as the line of an unknown
        failure, and not as an SCF failure"""
        reverse_lines = (' a line with an error in it', ' Cycle       Energy         DIIS error')
        status, keywords, error, line = determine_qchem_status(reverse_lines, 'H2', 'sp')
        self.assertEqual((status, keywords), ('errored', ['Unknown']))
        self.assertEqual(error, 'QChem job terminated for an unknown reason.')
        self.assertEqual(line, ' a line with an error in it')


class TestQChemRemedies(unittest.TestCase):
    """
    Contains unit tests for the QChemRemedies class
    """

    def test_defaults_request_nothing(self):
        """Test that the default remedies request no variable and are tagged with the software"""
        remedies = QChemRemedies()
        self.assertEqual(remedies.as_dict(), {'software': 'qchem'})
        self.assertEqual(remedies.get_rem_variables(), list())
        self.assertEqual(remedies.get_geom_opt_variables(), list())

    def test_rem_variables_are_in_a_fixed_order(self):
        """Test the variables of fully specified remedies, and that the geometry variables can be left out"""
        remedies = QChemRemedies(ignore_symmetry=True, max_scf_cycles=250, scf_algorithm='diis_gdm',
                                 geom_opt_max_cycles=100, scf_guess='sap', incdft=False, thresh=14)
        expected = [('GEOM_OPT_MAX_CYCLES', '100'),
                    ('SCF_ALGORITHM', 'DIIS_GDM'),
                    ('MAX_SCF_CYCLES', '250'),
                    ('SCF_GUESS', 'SAP'),
                    ('INCDFT', 'FALSE'),
                    ('THRESH', '14'),
                    ('POINT_GROUP_SYMMETRY', 'FALSE'),
                    ]
        self.assertEqual(remedies.get_rem_variables(), expected)
        self.assertEqual(remedies.get_rem_variables(include_geometry=False), expected[1:])

    def test_geom_opt_variables(self):
        """Test that the Hessian recomputation is requested together with its period"""
        remedies = QChemRemedies(geom_opt_initial_hessian='exact', geom_opt_recompute_hessian_cycles=5,
                                 geom_opt_coordinates='cartesian')
        self.assertEqual(remedies.get_geom_opt_variables(), [('INITIAL_HESSIAN', 'EXACT'),
                                                             ('RECOMPUTE_HESSIAN', 'RECOMPUTE'),
                                                             ('RECOMPUTE_HESSIAN_CYCLES', '5'),
                                                             ('COORDINATES', 'CARTESIAN')])

    def test_strings_are_stored_in_upper_case(self):
        """Test that the strings are upper-cased"""
        remedies = QChemRemedies(scf_algorithm='diis_gdm', scf_guess='sap', geom_opt_coordinates='cartesian')
        self.assertEqual((remedies.scf_algorithm, remedies.scf_guess, remedies.geom_opt_coordinates),
                         ('DIIS_GDM', 'SAP', 'CARTESIAN'))

    def test_invalid_fields_raise(self):
        """Test that a non-positive integer, a bool as an integer and a malformed or unknown option raise"""
        for kwargs in [{'geom_opt_max_cycles': 0}, {'geom_opt_max_cycles': -5}, {'max_scf_cycles': 0},
                       {'geom_opt_max_cycles': True}, {'max_scf_cycles': 2.5}, {'max_scf_cycles': '50'},
                       {'scf_algorithm': ''}, {'scf_algorithm': 'DIIS GDM'}, {'scf_algorithm': ' DIIS'},
                       {'scf_algorithm': 3}, {'ignore_symmetry': 1}, {'ignore_symmetry': None},
                       {'thresh': 15}, {'thresh': 0}, {'incdft': 'no'}, {'scf_guess': 'SAP GUESS'},
                       {'geom_opt_initial_hessian': 'GUESS'}, {'geom_opt_coordinates': 'ZMATRIX'},
                       {'geom_opt_recompute_hessian_cycles': 0}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    QChemRemedies(**kwargs)

    def test_an_unknown_field_raises(self):
        """Test that a key that is not a field raises, as does another software tag"""
        with self.assertRaisesRegex(ValueError, r'Unknown Q-Chem remedies'):
            QChemRemedies.from_dict({'software': 'qchem', 'sym_ignore': True})
        with self.assertRaises(ValueError):
            QChemRemedies.from_dict({'software': 'gaussian'})

    def test_the_yaml_round_trip(self):
        """Test that remedies survive being written to a YAML file and read back"""
        scratch = tempfile.mkdtemp(prefix='arc_test_qchem_remedies_')
        self.addCleanup(shutil.rmtree, scratch, ignore_errors=True)
        path = os.path.join(scratch, 'restart.yml')
        remedies = QChemRemedies(scf_algorithm='DIIS_GDM', max_scf_cycles=250, ignore_symmetry=True, incdft=False,
                                 thresh=14, geom_opt_initial_hessian='EXACT', geom_opt_recompute_hessian_cycles=5)
        save_yaml_file(path=path, content={'trsh': remedies.as_trsh_keyword()})
        self.assertEqual(QChemRemedies.from_dict(read_yaml_file(path)['trsh'][REMEDIES_KEY]), remedies)


class TestQChemAnalyticHessian(unittest.TestCase):
    """
    Contains unit tests for the methods that Q-Chem computes an analytic Hessian for
    """

    def test_methods_with_an_analytic_hessian(self):
        """Test Hartree-Fock and the density functionals other than those with a -NL correlation and the double
        hybrids, VV10 functionals included"""
        for method in ('hf', 'wb97xd', 'b3lyp', 'm06-2x', 'wb97x-v', 'wb97m-v', 'b97m-v'):
            with self.subTest(method=method):
                self.assertTrue(qchem_method_has_analytic_hessian(Level(method=method, basis='def2tzvp')))

    def test_methods_without_an_analytic_hessian(self):
        """Test the correlated wave function methods, the -NL functionals and the double hybrids"""
        for method in ('ccsd(t)', 'mp2', 'b3lyp-nl', 'b2plyp', 'wb97x-2', 'xyg3', 'xygj-os'):
            with self.subTest(method=method):
                self.assertFalse(qchem_method_has_analytic_hessian(Level(method=method, basis='def2tzvp')))


class TestQChemHistory(unittest.TestCase):
    """
    Contains unit tests for the remedies read back from the troubleshooting history
    """

    def test_an_empty_history_requests_nothing(self):
        """Test that unrelated markers request no remedy"""
        self.assertEqual(get_qchem_history_remedies(list()), dict())
        self.assertEqual(get_qchem_history_remedies(['change_node', 'memory']), dict())

    def test_every_marker_persists(self):
        """Test the remedies of the markers of the SCF and geometry ladders"""
        methods = ['scf_algorithm=DIIS_GDM', 'scf_algorithm=ADIIS_DIIS', 'scf_guess=SAP', 'thresh=14', 'incdft=false',
                   'geom_opt_max_cycles=200', 'initial_hessian=exact', 'coordinates=cartesian']
        self.assertEqual(get_qchem_history_remedies(methods),
                         {'scf_algorithm': 'DIIS_GDM', 'max_scf_cycles': 200, 'scf_guess': 'SAP', 'thresh': 14,
                          'incdft': False, 'geom_opt_max_cycles': 200, 'geom_opt_initial_hessian': 'EXACT',
                          'geom_opt_recompute_hessian_cycles': 5, 'geom_opt_coordinates': 'CARTESIAN'})

    def test_the_markers_of_earlier_versions_of_arc(self):
        """Test that the old markers request the cycle limits the old remedies requested, and never fewer"""
        self.assertEqual(get_qchem_history_remedies(['max_cycles', 'DIIS_GDM']),
                         {'scf_algorithm': 'DIIS_GDM', 'max_scf_cycles': 1000, 'geom_opt_max_cycles': 250})
        self.assertEqual(get_qchem_history_remedies(['SYM_IGNORE']),
                         {'scf_algorithm': 'DIIS_GDM', 'max_scf_cycles': 250, 'ignore_symmetry': True})
        self.assertEqual(get_qchem_history_remedies(['max_cycles', 'SYM_IGNORE']),
                         {'scf_algorithm': 'DIIS_GDM', 'max_scf_cycles': 250, 'ignore_symmetry': True,
                          'geom_opt_max_cycles': 250})
        self.assertEqual(get_qchem_history_remedies(['DIIS_GDM', 'SYM_IGNORE'])['max_scf_cycles'], 1000)
        self.assertEqual(get_qchem_history_remedies(['max_cycles', 'geom_opt_max_cycles=200'])
                         ['geom_opt_max_cycles'], 250)


class TestQChemRestartGeometry(unittest.TestCase):
    """
    Contains unit tests for the geometry that a transition state search which ran out of cycles restarts from
    """

    LOG = os.path.join(FIXTURES, 'ts_max_cycles_near_converged.out')

    def get_restart_xyz(self, gradient: str, limit: str = '3.00000000e-04') -> dict | None:
        """Get the restart geometry of the output with another maximum gradient and limit at its last step."""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, ignore_errors=True)
        with open(self.LOG) as f:
            content = f.read()
        path = os.path.join(scratch, 'output.out')
        with open(path, 'w') as f:
            f.write(content.replace('2.09195591e-03\t3.00000000e-04', f'{gradient}\t{limit}'))
        return get_qchem_ts_restart_xyz(path)

    def test_a_search_that_is_close_to_convergence(self):
        """Test that the last geometry is returned for a maximum gradient of seven times the limit"""
        self.assertEqual(determine_ess_status(self.LOG, species_label='TS0', job_type='conf_opt',
                                              software='qchem')[:2], ('errored', ['MaxOptCycles']))
        xyz = get_qchem_ts_restart_xyz(self.LOG)
        self.assertEqual(xyz['symbols'], ('C', 'C', 'O', 'H', 'H', 'H', 'H'))
        self.assertEqual(xyz['coords'][0], (-0.6801674913, -0.6939556696, -1.0374342906))

    def test_the_cutoff(self):
        """Test the cutoff at ten times the limit, with the last gradients of searches that did not converge"""
        self.assertIsNotNone(self.get_restart_xyz('2.99e-03'))
        for gradient in ('3.01e-03', '5.00188730e-03', '1.35706863e-02', '4.13983401e-02', '2.06636847e-01', 'nan'):
            with self.subTest(gradient=gradient):
                self.assertIsNone(self.get_restart_xyz(gradient))

    def test_the_cutoff_follows_the_limit_of_the_job(self):
        """Test that a tighter convergence limit tightens the cutoff"""
        self.assertIsNone(self.get_restart_xyz('2.09195591e-03', limit='1.50000000e-05'))
        self.assertIsNotNone(self.get_restart_xyz('1.40000000e-04', limit='1.50000000e-05'))

    def test_an_output_without_a_step(self):
        """Test that an output that reports no optimization step has no restart geometry"""
        self.assertIsNone(get_qchem_ts_restart_xyz(os.path.join(FIXTURES, 'scf_failed.out')))


class TestQChemTroubleshooter(unittest.TestCase):
    """
    Contains unit tests for the troubleshooting ladders of Q-Chem
    """

    def test_the_remedies_class(self):
        """Test that the troubleshooter declares its remedies class"""
        self.assertIs(QChemTroubleshooter.remedies_class, QChemRemedies)

    def test_the_scf_ladder(self):
        """Test the remedies and markers of each rung of the SCF ladder of a DFT method, and its exhaustion"""
        results, methods = run_passes([['SCF']] * 5)
        self.assertEqual([remedies_of(result) for result in results],
                         [{'software': 'qchem', 'scf_algorithm': 'DIIS_GDM', 'max_scf_cycles': 200},
                          {'software': 'qchem', 'scf_algorithm': 'ADIIS_DIIS', 'max_scf_cycles': 200},
                          {'software': 'qchem', 'scf_algorithm': 'LS_DIIS', 'max_scf_cycles': 200},
                          {'software': 'qchem', 'scf_algorithm': 'DIIS_GDM', 'max_scf_cycles': 200,
                           'scf_guess': 'SAP'},
                          {'software': 'qchem', 'scf_algorithm': 'DIIS_GDM', 'max_scf_cycles': 200,
                           'scf_guess': 'SAP', 'incdft': False, 'thresh': 14}])
        self.assertEqual(methods, ['scf_algorithm=DIIS_GDM', 'scf_algorithm=ADIIS_DIIS', 'scf_algorithm=LS_DIIS',
                                   'scf_guess=SAP', 'thresh=14', 'incdft=false'])
        self.assertFalse(any(result.couldnt_trsh for result in results))
        with self.assertLogs('arc', level='ERROR'):
            result = QChemTroubleshooter(make_context(['SCF'], methods)).troubleshoot()
        self.assertTrue(result.couldnt_trsh)
        self.assertEqual(result.trsh_keyword, '')

    def test_the_threshold_rung_leaves_incremental_dft_alone_for_hartree_fock(self):
        """Test that the last SCF rung of a wave function method sets only the threshold"""
        results, methods = run_passes([['SCF']] * 5, method='hf')
        self.assertEqual(remedies_of(results[-1]).get('thresh'), 14)
        self.assertNotIn('incdft', remedies_of(results[-1]))
        self.assertNotIn('incdft=false', methods)

    def test_the_geometry_ladder(self):
        """Test the rungs of the cycle limit, the exact Hessian and the Cartesian coordinates"""
        results, methods = run_passes([['MaxOptCycles']] * 3)
        self.assertEqual([remedies_of(result) for result in results],
                         [{'software': 'qchem', 'geom_opt_max_cycles': 200},
                          {'software': 'qchem', 'geom_opt_max_cycles': 200, 'geom_opt_initial_hessian': 'EXACT',
                           'geom_opt_recompute_hessian_cycles': 5},
                          {'software': 'qchem', 'geom_opt_max_cycles': 200, 'geom_opt_initial_hessian': 'EXACT',
                           'geom_opt_recompute_hessian_cycles': 5, 'geom_opt_coordinates': 'CARTESIAN'}])
        self.assertEqual(methods, ['geom_opt_max_cycles=200', 'initial_hessian=exact', 'coordinates=cartesian'])
        with self.assertLogs('arc', level='ERROR'):
            self.assertTrue(QChemTroubleshooter(make_context(['MaxOptCycles'], methods)).troubleshoot().couldnt_trsh)

    def test_the_exact_hessian_is_skipped_for_a_method_without_an_analytic_hessian(self):
        """Test that the geometry ladder of a method without an analytic Hessian goes from the cycles to Cartesian"""
        for method in ('mp2', 'b3lyp-nl'):
            with self.subTest(method=method):
                results, methods = run_passes([['MaxOptCycles']] * 2, method=method)
                self.assertEqual(methods, ['geom_opt_max_cycles=200', 'coordinates=cartesian'])
                self.assertEqual(remedies_of(results[1]), {'software': 'qchem', 'geom_opt_max_cycles': 200,
                                                           'geom_opt_coordinates': 'CARTESIAN'})

    def test_the_cycle_limit_remedy_persists_across_rungs_of_the_same_failure(self):
        """Test that the second rung for an optimization failure keeps the cycle limit of the first"""
        results, _ = run_passes([['MaxOptCycles'], ['MaxOptCycles']])
        self.assertEqual(remedies_of(results[1])['geom_opt_max_cycles'], 200)

    def test_the_scf_remedy_persists_across_rungs_of_the_same_failure(self):
        """Test that the second rung for an SCF failure keeps the number of SCF cycles of the first"""
        results, _ = run_passes([['SCF'], ['SCF']])
        self.assertEqual(remedies_of(results[1])['max_scf_cycles'], 200)
        self.assertEqual(remedies_of(results[1])['scf_algorithm'], 'ADIIS_DIIS')

    def test_the_remedies_of_one_failure_persist_across_the_rungs_of_another(self):
        """Test that SCF and geometry remedies accumulate when the failures alternate"""
        results, _ = run_passes([['SCF'], ['MaxOptCycles'], ['SCF'], ['MaxOptCycles']])
        self.assertEqual(remedies_of(results[3]), {'software': 'qchem', 'scf_algorithm': 'ADIIS_DIIS',
                                                   'max_scf_cycles': 200, 'geom_opt_max_cycles': 200,
                                                   'geom_opt_initial_hessian': 'EXACT',
                                                   'geom_opt_recompute_hessian_cycles': 5})

    def test_the_history_of_an_earlier_version_of_arc_is_continued(self):
        """Test that a job that already got the old remedies gets the next rung, keeping the old cycle limits"""
        methods = ['change_node', 'max_cycles', 'DIIS_GDM']
        result = QChemTroubleshooter(make_context(['SCF'], methods)).troubleshoot()
        self.assertEqual(remedies_of(result), {'software': 'qchem', 'scf_algorithm': 'ADIIS_DIIS',
                                               'max_scf_cycles': 1000, 'geom_opt_max_cycles': 250})
        self.assertEqual(methods[-1], 'scf_algorithm=ADIIS_DIIS')

    def test_the_memory_rung_doubles_the_memory_and_keeps_the_remedies(self):
        """Test that a memory failure doubles the job memory and returns the remedies of the earlier passes"""
        results, methods = run_passes([['SCF'], ['Memory'], ['Memory']], memory_gb=16)
        self.assertEqual([result.memory for result in results], [16, 32, 64])
        self.assertEqual(remedies_of(results[2]), remedies_of(results[0]))
        self.assertEqual(methods, ['scf_algorithm=DIIS_GDM', 'memory', 'memory'])

    def test_the_memory_is_capped_by_the_server(self):
        """Test that the memory stops at what a job may request on the server, and then the job is refused"""
        with unittest.mock.patch.dict(settings['servers'], {'qchem_test_server': {'memory': 40.0}}):
            results, methods = run_passes([['Memory']] * 2, memory_gb=24, server='qchem_test_server')
            self.assertEqual([result.memory for result in results], [38.0, 38.0])
            self.assertFalse(results[0].couldnt_trsh)
            self.assertTrue(results[1].couldnt_trsh)
            self.assertEqual(methods, ['memory'])

    def test_a_memory_requested_too_high_lowers_the_memory_once(self):
        """Test that a request reported as too high lowers the memory, keeping the remedies, and only once"""
        error = 'Memory requested is too high, used only 3.162 GB.'
        results, methods = run_passes([['SCF'], ['Memory'], ['Memory']], memory_gb=32, error=error)
        self.assertEqual([result.couldnt_trsh for result in results], [False, False, True])
        self.assertAlmostEqual(results[1].memory, 4.5 * 3.162, places=2)
        self.assertEqual(remedies_of(results[1]), remedies_of(results[0]))
        self.assertEqual(methods, ['scf_algorithm=DIIS_GDM', 'memory_lowered'])

    def test_a_memory_requested_too_high_is_halved_without_a_usable_used_amount(self):
        """Test that the memory is halved if no used amount is reported, or if it is not low enough to be used"""
        for error in ['Memory requested is too high.', 'Memory requested is too high, used only 3.162 GB.']:
            with self.subTest(error=error):
                results, _ = run_passes([['Memory']], memory_gb=14, error=error)
                self.assertFalse(results[0].couldnt_trsh)
                self.assertEqual(results[0].memory, 7)

    def test_a_memory_requested_too_high_is_refused_if_it_cannot_be_lowered_above_the_used_amount(self):
        """Test that a job whose used memory leaves no lower request above it is refused"""
        results, methods = run_passes([['Memory']], memory_gb=6,
                                      error='Memory requested is too high, used only 3.162 GB.')
        self.assertTrue(results[0].couldnt_trsh)
        self.assertEqual(methods, list())

    def test_a_memory_requested_too_high_is_not_lowered_below_the_least_job_memory(self):
        """Test that a very small used amount lowers the memory to the least job memory, not to the reported use"""
        results, methods = run_passes([['Memory']], memory_gb=32,
                                      error='Memory requested is too high, used only 0.005 GB.')
        self.assertFalse(results[0].couldnt_trsh)
        self.assertEqual(results[0].memory, QCHEM_MIN_JOB_MEMORY_GB)
        self.assertEqual(methods, ['memory_lowered'])

    def test_a_memory_requested_too_high_after_an_increase_is_lowered_once(self):
        """Test that alternating memory failures end"""
        methods = list()
        memory_gb, couldnt_trsh = 16, list()
        for error in ['Insufficient job memory.', 'Memory requested is too high.'] * 2:
            result = QChemTroubleshooter(make_context(['Memory'], methods, error=error,
                                                      memory_gb=memory_gb)).troubleshoot()
            memory_gb = result.memory
            couldnt_trsh.append(result.couldnt_trsh)
        self.assertEqual(couldnt_trsh, [False, False, False, True])

    def test_a_rung_the_user_overrides_is_skipped(self):
        """Test that the SCF ladder moves past the rungs whose variables the user sets, instead of resubmitting an
        identical input"""
        results, methods = run_passes([['SCF']] * 3, job_args={'keyword': {'user': 'SCF_ALGORITHM GDM'}})
        self.assertEqual(methods, ['scf_algorithm=DIIS_GDM', 'scf_guess=SAP', 'thresh=14', 'incdft=false'])
        self.assertEqual(remedies_of(results[0])['max_scf_cycles'], 200)
        self.assertEqual(remedies_of(results[1])['scf_guess'], 'SAP')
        results, methods = run_passes([['SCF']] * 5,
                                      job_args={'keyword': {'user': 'SCF_ALGORITHM GDM\nMAX_SCF_CYCLES 500'}})
        self.assertEqual(methods, ['scf_guess=SAP', 'thresh=14', 'incdft=false'])
        self.assertTrue(results[2].couldnt_trsh)

    def test_the_sap_rung_is_skipped_if_the_user_sets_the_guess_or_the_scf_code(self):
        """Test that the rung whose guess the user's SCF_GUESS or GEN_SCFMAN suppresses is not consumed, as its
        input repeats that of the first rung"""
        for user in ('GEN_SCFMAN FALSE', 'SCF_GUESS CORE', 'SCF_GUESS CORE\nGEN_SCFMAN FALSE'):
            with self.subTest(user=user):
                results, methods = run_passes([['SCF']] * 4, job_args={'keyword': {'user': user}})
                self.assertEqual(methods, ['scf_algorithm=DIIS_GDM', 'scf_algorithm=ADIIS_DIIS',
                                           'scf_algorithm=LS_DIIS', 'thresh=14', 'incdft=false'])

    def test_the_hessian_rung_is_skipped_for_a_job_with_constraints(self):
        """Test that the geometry ladder of a constrained job ends after the cycle limit, as the $geom_opt
        remedies do not reach its input"""
        results, methods = run_passes([['MaxOptCycles']] * 2, has_constraints=True)
        self.assertEqual(methods, ['geom_opt_max_cycles=200'])
        self.assertTrue(results[1].couldnt_trsh)

    def test_the_geometry_ladder_for_the_optimize_driver_ends_after_the_cycle_limit(self):
        """Test that the geometry ladder of a job with GEOM_OPT_DRIVER OPTIMIZE does not rely on $geom_opt"""
        results, methods = run_passes([['MaxOptCycles']] * 2,
                                      job_args={'keyword': {'user': 'GEOM_OPT_DRIVER OPTIMIZE'}})
        self.assertEqual(methods, ['geom_opt_max_cycles=200'])
        self.assertTrue(results[1].couldnt_trsh)

    def test_a_user_section_does_not_skip_the_geometry_rungs(self):
        """Test that the remedies are merged into the $geom_opt section of the user, so no rung is skipped"""
        results, methods = run_passes([['MaxOptCycles']] * 3,
                                      job_args={'block': {'user': '$end\n$geom_opt\n   PRINT_LEVEL 10'}})
        self.assertEqual(methods, ['geom_opt_max_cycles=200', 'initial_hessian=exact', 'coordinates=cartesian'])

    def test_the_rungs_the_user_overrides_in_the_geometry_ladder_are_skipped(self):
        """Test that a rung whose variables the user sets is not consumed"""
        results, methods = run_passes([['MaxOptCycles']] * 3,
                                      job_args={'keyword': {'user': 'GEOM_OPT_MAX_CYCLES 80\nINITIAL_HESSIAN READ\n'
                                                                   'RECOMPUTE_HESSIAN NONE\n'
                                                                   'RECOMPUTE_HESSIAN_CYCLES 3'}})
        self.assertEqual(methods, ['coordinates=cartesian'])
        self.assertTrue(results[1].couldnt_trsh)

    def troubleshoot(self, methods: list[str], restart: bool, keywords: tuple[str, ...] = ('MaxOptCycles',),
                     **kwargs):
        """Run a pass the way the scheduler does, with or without a restart geometry, on a shared history."""
        methods.append('trsh_attempt')
        return QChemTroubleshooter(make_context(list(keywords), methods, has_restart_geometry=restart,
                                                **kwargs)).troubleshoot()

    def test_a_restart_carries_the_cycle_limit_and_the_exact_hessian(self):
        """Test that the first failure restarts with both remedies at once, recorded as a restart only"""
        methods = list()
        result = self.troubleshoot(methods, restart=True)
        self.assertEqual(remedies_of(result), {'software': 'qchem', 'geom_opt_max_cycles': 200,
                                               'geom_opt_initial_hessian': 'EXACT',
                                               'geom_opt_recompute_hessian_cycles': 5})
        self.assertEqual(methods, ['trsh_attempt', 'restart=last_geometry'])

    def test_a_restart_of_a_method_without_an_analytic_hessian(self):
        """Test that the restart raises only the cycle limit for a method without an analytic Hessian"""
        result = self.troubleshoot(list(), restart=True, method='mp2')
        self.assertEqual(remedies_of(result), {'software': 'qchem', 'geom_opt_max_cycles': 200})

    def test_the_whole_ladder_follows_a_restart_that_failed(self):
        """Test that a restart neither uses up nor changes the rungs that start from the original guess"""
        methods = list()
        self.troubleshoot(methods, restart=True)
        results = [self.troubleshoot(methods, restart=False) for _ in range(3)]
        expected, rungs = run_passes([['MaxOptCycles']] * 3)
        self.assertEqual([remedies_of(result) for result in results], [remedies_of(result) for result in expected])
        self.assertEqual([method for method in methods if method not in ('trsh_attempt', 'restart=last_geometry')],
                         rungs)
        self.assertTrue(self.troubleshoot(methods, restart=False).couldnt_trsh)

    def test_a_restart_keeps_the_remedies_of_the_history(self):
        """Test that a restart after other rungs, including all of them, keeps their remedies"""
        methods = ['scf_algorithm=DIIS_GDM', 'geom_opt_max_cycles=200', 'initial_hessian=exact',
                   'coordinates=cartesian']
        result = self.troubleshoot(methods, restart=True)
        self.assertFalse(result.couldnt_trsh)
        self.assertEqual(remedies_of(result), {'software': 'qchem', 'scf_algorithm': 'DIIS_GDM',
                                               'max_scf_cycles': 200, 'geom_opt_max_cycles': 200,
                                               'geom_opt_initial_hessian': 'EXACT',
                                               'geom_opt_recompute_hessian_cycles': 5,
                                               'geom_opt_coordinates': 'CARTESIAN'})
        self.assertEqual(remedies_of(self.troubleshoot(['max_cycles'], restart=True))['geom_opt_max_cycles'], 250)

    def test_the_troubleshooting_ends_if_every_last_geometry_is_usable(self):
        """Test that there are two restarts, then the three rungs, and then no more passes"""
        methods = list()
        results = [self.troubleshoot(methods, restart=True) for _ in range(6)]
        self.assertEqual([result.couldnt_trsh for result in results], [False] * 5 + [True])
        self.assertEqual([method for method in methods if method != 'trsh_attempt'],
                         ['restart=last_geometry'] * 2 + ['geom_opt_max_cycles=200', 'initial_hessian=exact',
                                                          'coordinates=cartesian'])

    def test_the_remedies_of_a_restart_last_until_the_next_geometry_rung(self):
        """Test the remedies of a restarted job that fails for memory, then for its SCF, and then for its cycles"""
        restart = {'software': 'qchem', 'geom_opt_max_cycles': 200, 'geom_opt_initial_hessian': 'EXACT',
                   'geom_opt_recompute_hessian_cycles': 5}
        scf = {'scf_algorithm': 'DIIS_GDM', 'max_scf_cycles': 200}
        methods = list()
        self.troubleshoot(methods, restart=True)
        self.assertEqual(remedies_of(self.troubleshoot(methods, restart=False, keywords=('Memory',))), restart)
        self.assertEqual(remedies_of(self.troubleshoot(methods, restart=False, keywords=('SCF',))), restart | scf)
        self.assertTrue(is_qchem_ts_restart(methods))
        self.assertEqual(remedies_of(self.troubleshoot(methods, restart=False)),
                         {'software': 'qchem', 'geom_opt_max_cycles': 200} | scf)
        self.assertFalse(is_qchem_ts_restart(methods))
        self.assertFalse(is_qchem_ts_restart(['trsh_attempt', 'memory']))

    def test_only_a_cycle_limit_failure_restarts(self):
        """Test that an SCF and a memory failure take their own remedies whether or not there is a geometry"""
        for keywords in (('SCF',), ('Memory',)):
            with self.subTest(keywords=keywords):
                methods, expected = list(), list()
                result = self.troubleshoot(methods, restart=True, keywords=keywords)
                reference = self.troubleshoot(expected, restart=False, keywords=keywords)
                self.assertEqual(methods, expected)
                self.assertEqual(remedies_of(result), remedies_of(reference))

    def test_an_input_error_is_refused(self):
        """Test that a rejected input is not retried, and that the error is reported"""
        context = make_context(['InputError'], error='Illegal rem input')
        with self.assertLogs('arc', level='ERROR'):
            result = QChemTroubleshooter(context).troubleshoot()
        self.assertTrue(result.couldnt_trsh)
        self.assertEqual(result.trsh_keyword, '')
        self.assertIn('Illegal rem input', result.output_errors[0])
        self.assertEqual(context.ess_trsh_methods, list())

    def test_an_unknown_failure_is_not_troubleshooted(self):
        """Test that a failure that ARC does not know no longer ends in a retry with other remedies"""
        with self.assertLogs('arc', level='ERROR'):
            result = QChemTroubleshooter(make_context(['Unknown'])).troubleshoot()
        self.assertTrue(result.couldnt_trsh)
        self.assertEqual(result.trsh_keyword, '')

    def test_a_refused_job_returns_no_remedies(self):
        """Test that a job refused for a missing basis set returns an empty keyword"""
        context = make_context(['BasisSet'])
        context.job_status['error'] = 'Unrecognized basis set xyz'
        with self.assertLogs('arc', level='ERROR'):
            result = QChemTroubleshooter(context).troubleshoot()
        self.assertTrue(result.couldnt_trsh)
        self.assertEqual(result.trsh_keyword, '')


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
