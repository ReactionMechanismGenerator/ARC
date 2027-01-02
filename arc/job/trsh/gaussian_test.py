#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests of the arc.job.trsh.gaussian module
"""

import copy
import math
import re
import os
import shutil
import tempfile
import unittest

import arc.job.trsh as trsh
from arc.common import ARC_TESTING_PATH, get_logger, read_yaml_file, save_yaml_file, submit_script_memory_mib
from arc.imports import settings
from arc.job.adapters.gaussian import GaussianAdapter
from arc.level import Level
from arc.parser.parser import parse_geometry
from arc.species import ARCSpecies

supported_ess = settings["supported_ess"]


def get_remedies(out):
    """
    Read the structured Gaussian remedies of a troubleshooting pass, given as the tuple ``trsh_ess_job`` returns.
    """
    return trsh.GaussianRemedies.from_dict(out[7][trsh.REMEDIES_KEY])


class TestTrsh(unittest.TestCase):
    """
    Contains unit tests for the arc.job.trsh.gaussian module
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.maxDiff = None
        path = os.path.join(ARC_TESTING_PATH, 'trsh')
        cls.base_path = {ess: os.path.join(path, ess) for ess in supported_ess}

    def test_determine_ess_status_gaussian_error_classes(self):
        """
        Classification of Gaussian failures. The logs of the overlapping-atoms, out-of-memory and disk
        failures are minimal synthetic logs: the head of a real g09 log (l401.out), ended with the message
        Gaussian prints for each failure.
        """
        gaussian = self.base_path['gaussian']

        status, keywords, error, line = trsh.determine_ess_status(
            output_path=os.path.join(gaussian, 'l202_distance_matrix.out'), species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['CloseAtoms', 'GL202']))
        self.assertIn('Small interatomic distances', line)

        status, keywords, error, line = trsh.determine_ess_status(
            output_path=os.path.join(gaussian, 'memory_request.out'), species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['Memory']))
        self.assertIn('%mem=2000MW', error)
        self.assertIn('Use %mem=2000MW', line)

        status, keywords, error, line = trsh.determine_ess_status(
            output_path=os.path.join(gaussian, 'disk_ntrerr.out'), species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['DiskSpace']))
        self.assertEqual(error, 'Ran out of disk space.')

        status, keywords, error, line = trsh.determine_ess_status(
            output_path=os.path.join(gaussian, 'ntrerr_checkfile.out'), species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['CheckFile']))

    def write_l401_log(self, message):
        """Write l401.out with the message of its link 401 failure replaced, and return the path."""
        with open(os.path.join(self.base_path['gaussian'], 'l401.out'), 'r') as f:
            content = f.read()
        self.assertIn('Basis set data is not on the checkpoint file.', content)
        directory = tempfile.mkdtemp(prefix='test_trsh_l401_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        path = os.path.join(directory, 'l401_other.out')
        with open(path, 'w') as f:
            f.write(content.replace('Basis set data is not on the checkpoint file.', message))
        return path

    def test_determine_ess_status_gaussian_l401_projection_failures_drop_the_checkfile(self):
        """
        Both phrasings of a failed projection of the checkpoint guess are classified as CheckFile:
        ``Unable to project read-in occupied orbitals`` and ``The projection from the old to the new basis set has
        failed``. The log l401_projection.out is a g09 log that carries the first one.
        """
        for message in ('Unable to project read-in occupied orbitals.',
                        'The projection from the old to the new basis set has failed.'):
            path = self.write_l401_log(message)
            status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='X',
                                                                     job_type='opt')
            self.assertEqual((status, keywords), ('errored', ['CheckFile']), message)
            self.assertIn('removing the checkfile', error)

    def test_determine_ess_status_gaussian_l401_not_a_projection_failure(self):
        """
        A link 401 failure that is neither a missing checkfile entry nor a failed projection keeps its own
        classification and does not remove the checkfile. The message is a placeholder written for this test,
        not one of Gaussian's: the knowledge base documents no other link 401 failure to quote.
        """
        path = self.write_l401_log('Placeholder message of an unrelated link 401 failure.')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['GL401', 'InitialGuess']))
        self.assertNotIn('CheckFile', keywords)
        self.assertNotIn('BasisSet', keywords)
        self.assertNotIn('projection', error)

    def test_determine_ess_status_gaussian_disp_unconverged(self):
        """An opt that ran out of steps with converged forces and unmet displacements is tagged DispUnconverged."""
        with open(os.path.join(ARC_TESTING_PATH, 'trsh', 'gaussian', 'opt_disp_unconverged_a2354.out'), 'r') as f:
            tables = f.read()
        directory = tempfile.mkdtemp(prefix='test_trsh_disp_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        path = os.path.join(directory, 'output.out')
        with open(path, 'w') as f:
            f.write(' Entering Gaussian System, Link 0=g16\n' + tables + ' -- Number of steps exceeded,  NStep=  27\n'
                             ' Error termination via Lnk1e in /usr/local/g16/l9999.exe at Mon Apr 24 20:17:17 2023.\n')
        status, keywords, error, line = trsh.determine_ess_status(output_path=path, species_label='X', job_type='opt')
        self.assertEqual((status, keywords), ('errored', ['MaxOptCycles', 'GL9999', 'DispUnconverged']))
        maxsteps = os.path.join(self.base_path['gaussian'], 'maxsteps.out')
        self.assertEqual(trsh.determine_ess_status(output_path=maxsteps, species_label='X', job_type='opt')[1],
                         ['MaxOptCycles', 'GL9999'])

    @staticmethod
    def convergence_lines(cycles):
        """Render (max force, rms force, max displacement, rms displacement) threshold ratios as a Gaussian table."""
        thresholds = (1.5e-5, 1.0e-5, 6.0e-5, 4.0e-5)
        names = ('Maximum Force', 'RMS     Force', 'Maximum Displacement', 'RMS     Displacement')
        lines = list()
        for ratios in cycles:
            lines.append('         Item               Value     Threshold  Converged?\n')
            for name, ratio, threshold in zip(names, ratios, thresholds):
                value = ratio * threshold
                lines.append(f' {name}            {value:.6f}     {threshold:.6f}     '
                             f'{"YES" if value <= threshold else "NO "}\n')
        return lines

    def test_disp_only_unconverged(self):
        """The flat-surface signature needs forces near threshold and displacements that stay away from it."""
        flat = [(1.0, 0.5, 37.0, 17.0), (2.3, 0.9, 28.0, 12.0), (4.5, 1.8, 25.0, 10.0),
                (4.6, 1.7, 15.0, 10.0), (1.7, 0.8, 40.0, 21.0)]
        self.assertTrue(trsh.gaussian._disp_only_unconverged(self.convergence_lines(flat)))
        one_cycle_dip = [(1.0, 0.5, 30.0, 12.0), (2.0, 0.8, 25.0, 10.0), (4.5, 1.6, 7.0, 5.0),
                         (4.6, 1.7, 18.0, 8.0), (1.7, 0.8, 35.0, 15.0)]
        self.assertTrue(trsh.gaussian._disp_only_unconverged(self.convergence_lines(one_cycle_dip)))
        converging = [(1.5, 0.6, 80.0, 35.0), (1.4, 0.6, 40.0, 18.0), (1.2, 0.5, 20.0, 9.0),
                      (1.1, 0.4, 10.0, 5.0), (0.9, 0.3, 4.0, 2.0)]
        self.assertFalse(trsh.gaussian._disp_only_unconverged(self.convergence_lines(converging)))
        large_forces = [(20.0, 8.0, 30.0, 12.0), (50.0, 22.0, 28.0, 11.0), (100.0, 40.0, 25.0, 10.0),
                        (60.0, 25.0, 18.0, 8.0), (40.0, 18.0, 35.0, 15.0)]
        self.assertFalse(trsh.gaussian._disp_only_unconverged(self.convergence_lines(large_forces)))
        self.assertFalse(trsh.gaussian._disp_only_unconverged(self.convergence_lines(flat[:4])))
        self.assertFalse(trsh.gaussian._disp_only_unconverged([]))
        self.assertFalse(trsh.gaussian._disp_only_unconverged(['not a log line\n'] * 50))
        with open(os.path.join(ARC_TESTING_PATH, 'trsh', 'gaussian', 'opt_disp_unconverged_a2354.out'), 'r') as f:
            self.assertTrue(trsh.gaussian._disp_only_unconverged(f.readlines()))

    def test_disp_only_unconverged_needs_the_rms_force_near_its_threshold(self):
        """
        The RMS force must hover near its threshold under the same bounds as the maximum force: two histories with
        the same maximum forces and displacements differ when the last RMS force is 0.5 or 7.0 times its threshold.
        """
        history = [(1.0, 0.5, 37.0, 17.0), (2.3, 0.9, 28.0, 12.0), (4.5, 1.8, 25.0, 10.0), (4.6, 1.7, 15.0, 10.0)]
        near = history + [(4.8, 0.5, 40.0, 21.0)]
        far = history + [(4.8, 7.0, 40.0, 21.0)]
        self.assertTrue(trsh.gaussian._disp_only_unconverged(self.convergence_lines(near)))
        self.assertFalse(trsh.gaussian._disp_only_unconverged(self.convergence_lines(far)))

    def test_disp_only_unconverged_needs_the_rms_force_to_visit_or_center_near_its_threshold(self):
        """
        RMS-force ratios that all stay within five times their threshold still fail the signature when none is
        within 1.5 times and their median is above 3 times, and pass it when either holds. The maximum forces and
        displacements are the same in every history, and each RMS force is at most the maximum force.
        """
        max_forces = (1.4, 3.0, 4.5, 4.6, 4.8)
        displacements = ((37.0, 17.0), (28.0, 12.0), (25.0, 10.0), (15.0, 10.0), (40.0, 21.0))

        def history(rms_forces):
            cycles = [(force, rms, disp[0], disp[1])
                      for force, rms, disp in zip(max_forces, rms_forces, displacements)]
            for force, rms, _, _ in cycles:
                self.assertLessEqual(rms * 1.0e-5, force * 1.5e-5)
            return self.convergence_lines(cycles)

        self.assertFalse(trsh.gaussian._disp_only_unconverged(history((2.0, 3.5, 4.0, 4.5, 4.8))))
        self.assertFalse(trsh.gaussian._disp_only_unconverged(history((1.6, 3.2, 3.1, 4.7, 4.9))))
        self.assertTrue(trsh.gaussian._disp_only_unconverged(history((1.0, 3.5, 4.0, 4.5, 4.8))))
        self.assertTrue(trsh.gaussian._disp_only_unconverged(history((2.0, 2.5, 2.8, 4.5, 4.8))))

    def test_disp_only_unconverged_needs_the_rms_force_threshold(self):
        """A convergence table without its RMS-force rows does not match the signature."""
        flat = [(1.0, 0.5, 37.0, 17.0), (2.3, 0.9, 28.0, 12.0), (4.5, 1.8, 25.0, 10.0),
                (4.6, 1.7, 15.0, 10.0), (1.7, 0.8, 40.0, 21.0)]
        lines = self.convergence_lines(flat)
        self.assertTrue(trsh.gaussian._disp_only_unconverged(lines))
        lines = [line for line in lines if not line.lstrip().startswith('RMS     Force')]
        self.assertFalse(trsh.gaussian._disp_only_unconverged(lines))

    def test_trsh_ess_job_gaussian_non_retryable_refusal(self):
        """
        Gaussian errors that a resubmit cannot fix refuse immediately (couldnt_trsh=True) without adding
        int=(Acc2E=14) or any other remedy: input and method errors, overlapping atoms (l202), a wrong
        number of Hessian eigenvalues, and a z-matrix error (l716) of a job that cannot switch to Cartesian
        coordinates.
        """
        def call(job_status, job_type='opt'):
            return trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None, job_status,
                                     job_type, 'gaussian', False, 16, 2, 8, [])
        non_retryable_cases = [
            (['Syntax'], 'There was a syntax error in the Gaussian input file.'),
            (['InputError', 'GL101'], 'The blank line after the coordinate section is missing.'),
            (['MP2', 'GL906'], 'The MP2 calculation has failed.'),
            (['Scratch'], 'Wrongly specified the scratch directory.'),
            (['CloseAtoms', 'GL202'], 'Atoms are too close to each other, or the distance matrix is degenerate.'),
            (['NegEigenvalues', 'GL9999'], 'Wrong number of Negative eigenvalues'),
            (['GL401', 'InitialGuess'], 'Gaussian terminated while generating the initial guess (link 401).'),
        ]
        for keywords, error in non_retryable_cases:
            out = call({'keywords': keywords, 'error': error})
            output_errors, ess_trsh_methods, couldnt_trsh = out[0], out[1], out[11]
            self.assertTrue(couldnt_trsh, f'{keywords} should refuse (couldnt_trsh=True)')
            self.assertEqual(ess_trsh_methods, [], f'{keywords} must not append any remedy')
            self.assertTrue(any('non-retryable' in e for e in output_errors),
                            f'{keywords} should report a non-retryable error: {output_errors}')

        zmat_status = {'keywords': ['ZMat', 'GL716'], 'error': 'Angle in z-matrix outside the allowed range 0 < x < 180.'}
        for job_type in ('opt', 'conf_opt', 'optfreq', 'composite'):
            out = call(zmat_status, job_type)
            self.assertFalse(out[11], f'ZMat of a {job_type} job must be troubleshot')
            self.assertIn('cartesian', out[1])
            self.assertEqual(get_remedies(out).opt, ('cartesian',))
        for job_type in ('freq', 'sp', 'conf_sp', 'scan', 'irc'):
            out = call(zmat_status, job_type)
            self.assertTrue(out[11], f'ZMat of a {job_type} job must be refused')
            self.assertEqual(out[1], [], f'ZMat of a {job_type} job must not append any remedy')
            self.assertTrue(any('non-retryable "ZMat"' in e and job_type in e for e in out[0]), out[0])

        self.assertNotIn('BasisSet', trsh.GAUSSIAN_NON_RETRYABLE_KEYWORDS)
        bad_basis = call({'keywords': ['GL301', 'BasisSet'],
                          'error': 'The basis set 6-311G is not appropriate for the this chemistry.'})
        self.assertTrue(bad_basis[11], 'genuine BasisSet dead-end must still be refused')
        self.assertEqual(bad_basis[1], [], 'refused BasisSet must not append any remedy')

        scf = call({'keywords': ['SCF', 'GL502', 'NoSymm'], 'error': 'Unconverged SCF'})
        self.assertFalse(scf[11])
        self.assertIn('scf=(qc)', scf[1])
        self.assertFalse(any('MaxCycle' in method for method in scf[1]))
        opt = call({'keywords': ['MaxOptCycles', 'GL9999'], 'error': 'steps exceeded'})
        self.assertFalse(opt[11])
        self.assertIn('opt=(maxcycle=200)', opt[1])

    def test_trsh_ess_job_gaussian_zmat_cartesian_then_terminates(self):
        """
        A ZMat (L716) error - the optimizer drove atoms collinear - must be troubleshot with
        opt=(cartesian) on the first retry (same remedy L103 uses) and must terminate (not loop)
        if it recurs after Cartesian has already been tried. Verified for both opt and conf_opt.
        """
        for job_type in ('opt', 'conf_opt'):
            ess_trsh_methods = list()
            history = list()
            for _ in range(5):
                out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                        {'keywords': ['ZMat', 'GL716'],
                                         'error': 'Angle in z-matrix outside the allowed range 0 < x < 180.'},
                                        job_type, 'gaussian', False, 16, 2, 8, ess_trsh_methods)
                ess_trsh_methods, trsh_keyword, couldnt_trsh = out[1], out[7], out[11]
                history.append((list(ess_trsh_methods), trsh_keyword, couldnt_trsh))
                if couldnt_trsh or 'all_attempted' in ess_trsh_methods:
                    break
            self.assertIn('cartesian', history[0][0], f'{job_type}: first ZMat retry must record cartesian')
            self.assertEqual(trsh.GaussianRemedies.from_dict(history[0][1][trsh.REMEDIES_KEY]).opt, ('cartesian',),
                             f'{job_type}: first ZMat retry must emit opt=(cartesian)')
            self.assertFalse(history[0][2], f'{job_type}: first ZMat retry must resubmit, not give up')
            self.assertTrue(history[-1][2], f'{job_type}: recurring ZMat after cartesian must terminate')
            self.assertIn('all_attempted', history[-1][0], f'{job_type}: must reach all_attempted')
            self.assertLessEqual(len(history), 2, f'{job_type}: cartesian tried once then terminate: {history}')

    def test_trsh_ess_job_gaussian_optorientation_nosymm_then_terminates(self):
        """
        An l202 "OptOrientation" error (the standard orientation / point group changed mid-opt) is a
        symmetry glitch that nosymm cures - the same remedy l101/l103 use - so it must be troubleshot
        with nosymm on the first retry, NOT refused as a non-retryable dead-end, and must terminate
        (not loop) if it recurs after nosymm has already been applied.
        """
        self.assertNotIn('OptOrientation', trsh.GAUSSIAN_NON_RETRYABLE_KEYWORDS)
        ess_trsh_methods, history = list(), list()
        for _ in range(5):
            out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                    {'keywords': ['OptOrientation', 'GL202', 'NoSymm'],
                                     'error': 'During the optimization process, either the standard '
                                              'orientation or the point group of the molecule has changed.'},
                                    'opt', 'gaussian', False, 16, 2, 8, ess_trsh_methods)
            output_errors, ess_trsh_methods, trsh_keyword, couldnt_trsh = out[0], out[1], out[7], out[11]
            history.append((list(ess_trsh_methods), trsh_keyword, couldnt_trsh,
                            any('non-retryable' in e for e in output_errors)))
            if couldnt_trsh or 'all_attempted' in ess_trsh_methods:
                break
        self.assertIn('NoSymm', history[0][0], 'first OptOrientation retry must record NoSymm')
        self.assertTrue(trsh.GaussianRemedies.from_dict(history[0][1][trsh.REMEDIES_KEY]).nosymm,
                        'nosymm must be requested')
        self.assertFalse(history[0][2], 'first OptOrientation retry must resubmit, not give up')
        self.assertFalse(history[0][3], 'OptOrientation must not be reported non-retryable')
        self.assertTrue(history[-1][2], 'recurring OptOrientation after nosymm must terminate')
        self.assertIn('all_attempted', history[-1][0])
        self.assertLessEqual(len(history), 2, f'nosymm tried once then terminate: {history}')

    def test_trsh_ess_job_gaussian_gl401_projection_checkfile_then_terminates(self):
        """
        A GL401 "projection from the old to the new basis set has failed" error is reclassified as
        CheckFile (see determine_ess_status), so trsh_ess_job must remove the checkfile (drop
        guess=read) and resubmit - NOT refuse it as a dead-end BasisSet error - and must terminate
        (not loop) if it recurs after the checkfile was already removed.
        """
        error = ('The projection from the old to the new basis set has failed; '
                 'removing the checkfile to restart from a fresh SCF guess.')
        ess_trsh_methods, history = list(), list()
        for _ in range(5):
            out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                    {'keywords': ['CheckFile'], 'error': error},
                                    'opt', 'gaussian', False, 16, 2, 8, ess_trsh_methods)
            output_errors, ess_trsh_methods, remove_checkfile, couldnt_trsh = out[0], out[1], out[2], out[11]
            history.append((list(ess_trsh_methods), remove_checkfile, couldnt_trsh,
                            any('non-retryable' in e for e in output_errors)))
            if couldnt_trsh or 'all_attempted' in ess_trsh_methods:
                break
        self.assertTrue(history[0][1], 'first pass must remove the checkfile')
        self.assertIn('checkfile=None', history[0][0])
        self.assertFalse(history[0][2], 'first pass must resubmit, not give up')
        self.assertFalse(history[0][3], 'GL401 projection must not be reported non-retryable')
        self.assertTrue(history[-1][2], 'recurring GL401 after checkfile removal must terminate')
        self.assertIn('all_attempted', history[-1][0])
        self.assertLessEqual(len(history), 2, f'checkfile removed once then terminate: {history}')

    def test_determine_ess_status_memory_overallocation(self):
        """
        Test that a Gaussian galloc/malloc failure (a malloc failure inside an already-granted queue
        allocation) is classified as 'GaussianMemoryAllocation'.
        """
        path = os.path.join(self.base_path['gaussian'], 'galloc.out')
        status, keywords, error, line = trsh.determine_ess_status(
            output_path=path, species_label='CH3CHO', job_type='opt', software='gaussian')
        self.assertEqual(status, 'errored')
        self.assertEqual(keywords, ['GaussianMemoryAllocation'])
        self.assertIn('could not allocate memory', error)

    def test_trsh_ess_job_memory_overallocation(self):
        """
        Test that a 'GaussianMemoryAllocation' keyword holds the memory request constant and instead
        steps down the %mem headroom ladder, giving up with a clear, actionable message once the
        ladder is exhausted.
        """
        label, level_of_theory, server = 'ethanol', {'method': 'wb97xd', 'basis': 'def2tzvp'}, 'server1'
        job_type, software, fine, num_heavy_atoms, cpu_cores = 'opt', 'gaussian', False, 2, 8
        job_status = {'keywords': ['GaussianMemoryAllocation'],
                      'error': 'Gaussian could not allocate memory within its allocation.'}

        # First galloc: memory is unchanged, and the ladder steps to its second rung. No other
        # memory-related marker (e.g. 'memory', from the separate increase-memory branch) is added.
        output_errors, ess_trsh_methods, *_, memory, shift, cpu_cores_out, couldnt_trsh = trsh.trsh_ess_job(
            label, level_of_theory, server, job_status, job_type, software, fine, 32,
            num_heavy_atoms, cpu_cores, [])
        self.assertFalse(couldnt_trsh)
        self.assertEqual(memory, 32)
        memory_markers = [m for m in ess_trsh_methods if m.startswith('memory')]
        self.assertEqual(memory_markers, ['memory_headroom_0.75'])

        # Repeated galloc: feed the previous ess_trsh_methods back in; the ladder steps once more.
        output_errors, ess_trsh_methods, *_, memory, shift, cpu_cores_out, couldnt_trsh = trsh.trsh_ess_job(
            label, level_of_theory, server, job_status, job_type, software, fine, memory,
            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertFalse(couldnt_trsh)
        self.assertEqual(memory, 32)
        memory_markers = [m for m in ess_trsh_methods if m.startswith('memory')]
        self.assertEqual(memory_markers, ['memory_headroom_0.75', 'memory_headroom_0.6'])

        # Ladder exhausted: couldnt_trsh with an actionable message, terminated by the '; ' separator
        # used throughout output_errors (entries are concatenated into output[label]['errors']).
        output_errors, ess_trsh_methods, *_, memory, shift, cpu_cores_out, couldnt_trsh = trsh.trsh_ess_job(
            label, level_of_theory, server, job_status, job_type, software, fine, memory,
            num_heavy_atoms, cpu_cores, ess_trsh_methods)
        self.assertTrue(couldnt_trsh)
        self.assertEqual(memory, 32)
        ladder_exhausted_messages = [out for out in output_errors if 'job_total_memory_gb' in out]
        self.assertEqual(len(ladder_exhausted_messages), 1)
        self.assertTrue(ladder_exhausted_messages[0].endswith('; '))

    def test_trsh_ess_job_gaussian_memory_alternation_terminates(self):
        """
        Test that alternating 'GaussianMemoryAllocation' and 'Memory' troubleshooting statuses
        terminates within a bounded number of rounds rather than oscillating forever, since the
        headroom-ladder marker ('memory_headroom_<fraction>') is distinct from the increase-memory
        marker ('memory').
        """
        label, level_of_theory, server = 'ethanol', {'method': 'wb97xd', 'basis': 'def2tzvp'}, 'server1'
        job_type, software, fine, num_heavy_atoms, cpu_cores = 'opt', 'gaussian', False, 2, 8
        memory_status = {'keywords': ['GaussianMemoryAllocation'],
                         'error': 'Gaussian could not allocate memory within its allocation.'}
        increase_status = {'keywords': ['Memory'],
                           'error': 'Insufficient job memory.'}
        memory, ess_trsh_methods, couldnt_trsh = 32, [], False
        for round_num in range(12):
            job_status = memory_status if round_num % 2 == 0 else increase_status
            result = trsh.trsh_ess_job(label, level_of_theory, server, job_status, job_type, software, fine,
                                       memory, num_heavy_atoms, cpu_cores, ess_trsh_methods)
            output_errors, ess_trsh_methods, memory, couldnt_trsh = result[0], result[1], result[8], result[-1]
            if couldnt_trsh:
                break
        self.assertTrue(couldnt_trsh)

    def render_gaussian_scf_route(self, trsh_keyword, ess_trsh_methods):
        """
        Render the route of an optimization with the given troubleshooting state, as the Gaussian adapter
        composes it, and return the ``scf=(...)`` parameters it carries.
        """
        route = self.render_gaussian_opt_route(trsh_keyword, ess_trsh_methods, fine=False)
        return [parameter for group in re.findall(r'scf=\((.*?)\)', route) for parameter in group.split(',')]

    def test_trsh_ess_job_gaussian_scf_qc_progression(self):
        """
        Simulate a Gaussian job that persistently fails SCF convergence, feeding the returned
        ess_trsh_methods back into trsh_ess_job() as the scheduler does on each retry. Gaussian's failure is
        decided from the route the adapter renders for the retry: it fails in l508 when the route carries
        qc or xqc, and in l502 otherwise.

        The ladder must reach its remaining rungs after the quadratically convergent step failed in l508, with
        no qc or xqc in any later route, and 'no_xqc' recorded exactly once.
        """
        scf_status = {'keywords': ['SCF', 'GL502', 'NoSymm'], 'error': 'Unconverged SCF'}
        xqc_status = {'keywords': ['no_xqc', 'GL508'], 'error': 'Unconverged'}
        ess_trsh_methods, trsh_keyword, routes = list(), dict(), list()
        job_status = scf_status
        for _ in range(30):
            output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, software, job_type, fine, \
                trsh_keyword, memory, shift, cpu_cores, couldnt_trsh = \
                trsh.trsh_ess_job('ethanol', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None, job_status,
                                  'opt', 'gaussian', False, 16, 2, 8, ess_trsh_methods)
            if couldnt_trsh or 'all_attempted' in ess_trsh_methods:
                break
            route_scf = self.render_gaussian_scf_route(trsh_keyword, ess_trsh_methods)
            routes.append(route_scf)
            job_status = xqc_status if any('qc' in parameter.lower() for parameter in route_scf) else scf_status
            self.assertLessEqual(ess_trsh_methods.count('no_xqc'), 1, f'no_xqc re-appended: {ess_trsh_methods}')
        else:
            self.fail(f'Gaussian SCF troubleshooting cycle did not terminate: {ess_trsh_methods}')
        self.assertIn('no_xqc', ess_trsh_methods)
        qc_index = next(i for i, parameters in enumerate(routes) if any('qc' in p.lower() for p in parameters))
        for parameters in routes[qc_index + 1:]:
            self.assertFalse(any('qc' in parameter.lower() for parameter in parameters),
                             f'qc or xqc is still on the route after it failed in l508: {parameters}')
        for method in ('scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO',
                       'scf=(Fermi)', 'scf=(Noincfock)', 'scf=(NoVarAcc)'):
            self.assertIn(method, ess_trsh_methods, f'the SCF ladder never reached {method}: {ess_trsh_methods}')

    def test_trsh_ess_job_gaussian_l508_without_a_recorded_qc(self):
        """
        A link 508 failure of a job that never asked for qc (Gaussian ran the quadratically convergent step on its
        own after a failed link 502) records no_xqc, adds no qc, and continues down the ladder.
        """
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['no_xqc', 'GL508'], 'error': 'Unconverged'},
                                'opt', 'gaussian', False, 16, 2, 8, [])
        self.assertFalse(out[11])
        self.assertIn('no_xqc', out[1])
        self.assertNotIn('scf=(qc)', out[1])
        self.assertIn('scf=(CDIIS,NDamp=30)', out[1])

    def test_scf_ladder_final_rung_is_self_consistent(self):
        """The final SCF rung adds Fermi broadening, which needs DIIS, so NoDIIS is not part of its route."""
        ess_trsh_methods = ['no_xqc', 'scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO']
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'},
                                'opt', 'gaussian', False, 16, 2, 8, ess_trsh_methods)
        self.assertIn('scf=(Fermi)', out[1])
        scf_options = get_remedies(out).scf
        self.assertIn('Fermi', scf_options)
        self.assertNotIn('NoDIIS', scf_options)
        self.assertIn('CDIIS', scf_options)
        self.assertIn('NDamp=30', scf_options)

    def _run_gaussian_ladder(self, keywords, error, n=10, is_ts=False, fine=False, job_type='opt',
                             method='wb97xd'):
        """
        Drive trsh_ess_job() repeatedly for a Gaussian job that keeps failing with the same
        (keywords, error), feeding ess_trsh_methods back in as the scheduler does. Returns the
        list of (ess_trsh_methods snapshot, couldnt_trsh) tuples, one per retry, stopping once
        the cycle gives up or emits 'all_attempted'.
        """
        job_status = {'keywords': keywords, 'error': error}
        ess_trsh_methods, history = list(), list()
        for _ in range(n):
            out = trsh.trsh_ess_job('lbl', {'method': method, 'basis': 'def2tzvp'}, None, job_status,
                                    job_type, 'gaussian', fine, 16, 2, 8, ess_trsh_methods, is_ts=is_ts)
            ess_trsh_methods, fine, couldnt_trsh = out[1], out[6], out[11]
            history.append((list(ess_trsh_methods), couldnt_trsh))
            if couldnt_trsh or 'all_attempted' in ess_trsh_methods:
                break
        return history

    @staticmethod
    def _distinct_opts(history):
        """Distinct opt=(...) remedies in first-seen (escalation) order across a ladder history."""
        distinct = []
        for snap, _ in history:
            for m in snap:
                if m.startswith('opt=') and m not in distinct:
                    distinct.append(m)
        return distinct

    def test_trsh_ess_job_gaussian_inaccurate_quadrature_ladder(self):
        """
        Pin the InaccurateQuadrature (Gaussian l502 CalDSu) remedy ladder so the removal of the
        dead 'int=ultrafine' branch in GaussianTroubleshooter.remedy_inaccurate_quadrature is provably
        behavior preserving. Expected escalation, one remedy per retry, then termination:
            int=grid=300590 -> scf=(NoVarAcc) -> guess=INDO -> all_attempted.
        """
        history = self._run_gaussian_ladder(['InaccurateQuadrature', 'GL502'], 'Inaccurate quadrature in CalDSu')
        ess_snapshots = [snap for snap, _ in history]
        self.assertEqual(ess_snapshots, [
            ['int=(Acc2E=14)', 'int=grid=300590'],
            ['int=(Acc2E=14)', 'int=grid=300590', 'scf=(NoVarAcc)'],
            ['int=(Acc2E=14)', 'int=grid=300590', 'scf=(NoVarAcc)', 'guess=INDO'],
            ['int=(Acc2E=14)', 'int=grid=300590', 'scf=(NoVarAcc)', 'guess=INDO', 'all_attempted'],
        ])
        self.assertTrue(history[-1][1])

    def test_trsh_ess_job_gaussian_maxoptcycles_ladder_minimization(self):
        """
        MaxOptCycles ladder for a minimization (is_ts=False):
            maxcycle=200 -> recalcfc=5 -> calcall -> all_attempted.
        """
        history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'], 'Maximum optimization cycles reached.')
        self.assertEqual([snap for snap, _ in history][0], ['int=(Acc2E=14)', 'opt=(maxcycle=200)'])
        self.assertEqual(self._distinct_opts(history),
                         ['opt=(maxcycle=200)', 'opt=(recalcfc=5)', 'opt=(calcall)'])
        self.assertIn('all_attempted', history[-1][0])
        self.assertFalse(any('GDIIS' in method or 'GEDIIS' in method or 'RFO' in method
                             for snapshot, _ in history for method in snapshot))

    def test_trsh_ess_job_gaussian_maxoptcycles_ladder_ts(self):
        """
        MaxOptCycles ladder for a TS (is_ts=True):
            maxcycle=200 -> recalcfc=5 -> calcall -> all_attempted.
        """
        history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'],
                                            'Maximum optimization cycles reached.', is_ts=True)
        distinct = self._distinct_opts(history)
        self.assertEqual(distinct, ['opt=(maxcycle=200)', 'opt=(recalcfc=5)', 'opt=(calcall)'])
        self.assertIn('all_attempted', history[-1][0])

    def test_trsh_ess_job_gaussian_maxoptcycles_ladder_without_analytic_hessian(self):
        """A method without analytic second derivatives (rocbs-qb3) gets no Hessian-recompute rung."""
        history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'], 'Maximum optimization cycles reached.',
                                            method='rocbs-qb3', job_type='composite')
        self.assertEqual(self._distinct_opts(history), ['opt=(maxcycle=200)'])
        self.assertIn('all_attempted', history[-1][0])
        ts_history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'], 'Maximum optimization cycles reached.',
                                               method='rocbs-qb3', job_type='composite', is_ts=True)
        self.assertEqual(self._distinct_opts(ts_history), ['opt=(maxcycle=200)'])

    def test_trsh_ess_job_gaussian_maxoptcycles_ladder_gradient_only_methods(self):
        """A method with analytic gradients but no analytic Hessian gets the maxcycle rung and no Hessian rung."""
        for is_ts in (False, True):
            history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'], 'Maximum optimization cycles reached.',
                                                method='ccsd(t)', is_ts=is_ts)
            self.assertEqual([snap for snap, _ in history],
                             [['int=(Acc2E=14)', 'opt=(maxcycle=200)'],
                              ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'all_attempted']])
            self.assertEqual(self._distinct_opts(history), ['opt=(maxcycle=200)'])
            self.assertTrue(history[-1][1])

    def test_trsh_ess_job_gaussian_maxoptcycles_ladder_fine_ts_without_analytic_hessian(self):
        """A fine TS optimization of a method without an analytic Hessian goes from maxcycle to cartesian only."""
        history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'], 'Maximum optimization cycles reached.',
                                            method='ccsd(t)', is_ts=True, fine=True)
        self.assertEqual([snap for snap, _ in history],
                         [['int=(Acc2E=14)', 'opt=(maxcycle=200)'],
                          ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'cartesian'],
                          ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'cartesian', 'all_attempted']])
        self.assertFalse(any('calcall' in m or 'recalcfc' in m for snap, _ in history for m in snap))

    def test_trsh_ess_job_gaussian_unconverged_without_analytic_hessian(self):
        """An Unconverged failure of a method without an analytic Hessian gets no opt remedy at all."""
        history = self._run_gaussian_ladder(['Unconverged', 'GL9999'], 'Unconverged', method='ccsd(t)')
        self.assertEqual(self._distinct_opts(history), [])
        self.assertEqual([snap for snap, _ in history],
                         [['int=(Acc2E=14)'], ['int=(Acc2E=14)', 'all_attempted']])
        self.assertTrue(history[-1][1])

    def test_trsh_ess_job_gaussian_maxoptcycles_ladder_by_method(self):
        """The Hessian rungs of the opt ladder follow the allow-list of methods with an analytic Hessian."""
        full_ladder = ['opt=(maxcycle=200)', 'opt=(recalcfc=5)', 'opt=(calcall)']
        for method, job_type, expected in (('cbs-qb3', 'composite', full_ladder),
                                           ('am1', 'opt', full_ladder),
                                           ('wb97xd', 'opt', full_ladder),
                                           ('cbs-apno', 'composite', full_ladder[:1]),
                                           ('rob3lyp', 'opt', full_ladder[:1]),
                                           ('rohf', 'opt', full_ladder[:1]),
                                           ('pm7', 'opt', full_ladder[:1])):
            history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'], 'Maximum optimization cycles reached.',
                                                method=method, job_type=job_type)
            self.assertEqual(self._distinct_opts(history), expected, method)
            self.assertIn('all_attempted', history[-1][0], method)

    def test_trsh_ess_job_gaussian_stale_hessian_remedies_are_not_rendered(self):
        """Hessian remedies in the history of a method without an analytic Hessian never reach the route."""
        out = trsh.trsh_ess_job('lbl', {'method': 'ccsd(t)', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['MaxOptCycles', 'GL9999'], 'error': 'e'},
                                'opt', 'gaussian', False, 16, 2, 8,
                                ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(recalcfc=5)'])
        self.assertIn('all_attempted', out[1])
        self.assertNotIn('opt=(calcall)', out[1])
        self.assertFalse(any('recalcfc' in option or 'calcall' in option for option in get_remedies(out).opt))
        out = trsh.trsh_ess_job('lbl', {'method': 'ccsd(t)', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['MaxOptCycles', 'GL9999'], 'error': 'e'},
                                'opt', 'gaussian', False, 16, 2, 8, ['int=(Acc2E=14)', 'opt=(recalcfc=5)'])
        self.assertIn('opt=(maxcycle=200)', out[1])
        self.assertEqual(get_remedies(out).opt, ('maxcycle=200',))
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['MaxOptCycles', 'GL9999'], 'error': 'e'},
                                'opt', 'gaussian', False, 16, 2, 8,
                                ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(recalcfc=5)'])
        self.assertIn('opt=(calcall)', out[1])
        self.assertEqual(get_remedies(out).opt, ('calcall', 'maxcycle=200'))

    def render_gaussian_opt_route(self, trsh_keyword, ess_trsh_methods, fine):
        """Render the route line of a wb97xd optimization with the given troubleshooting state."""
        project_directory = tempfile.mkdtemp(prefix='test_trsh_opt_route_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        job = GaussianAdapter(execution_type='incore', job_type='opt',
                              level=Level(method='wb97xd', basis='def2tzvp'), project='test',
                              project_directory=project_directory,
                              species=[ARCSpecies(label='H2O', xyz=['O 0.0 0.0 0.0\nH 0.0 0.0 0.97\nH 0.94 0.0 -0.24'])],
                              testing=True, fine=fine, ess_trsh_methods=list(ess_trsh_methods),
                              args={'trsh': copy.deepcopy(trsh_keyword)})
        job.write_input_file()
        with open(os.path.join(job.local_path, settings['input_filenames']['gaussian']), 'r') as f:
            return next(line for line in f if line.startswith('#')).lower()

    def test_trsh_ess_job_gaussian_opt_remedies_survive_an_intervening_scf_failure(self):
        """The opt remedies of a MaxOptCycles ladder stay in the remedies and the route of an SCF retry."""
        level = {'method': 'wb97xd', 'basis': 'def2tzvp'}
        maxcycles_status = {'keywords': ['MaxOptCycles', 'GL9999'], 'error': 'Maximum optimization cycles reached.'}
        scf_status = {'keywords': ['SCF', 'GL502', 'NoSymm'], 'error': 'Unconverged SCF'}
        ess_trsh_methods, fine = list(), True
        for _ in range(3):
            out = trsh.trsh_ess_job('lbl', level, None, maxcycles_status, 'opt', 'gaussian', fine, 16, 2, 8,
                                    ess_trsh_methods)
            ess_trsh_methods, fine = out[1], out[6]
        self.assertIn('opt=(calcall)', ess_trsh_methods)
        out = trsh.trsh_ess_job('lbl', level, None, scf_status, 'opt', 'gaussian', fine, 16, 2, 8, ess_trsh_methods)
        ess_trsh_methods, fine = out[1], out[6]
        self.assertFalse(out[11])
        remedies = get_remedies(out)
        self.assertIn('calcall', remedies.opt)
        self.assertIn('maxcycle=200', remedies.opt)
        self.assertEqual(remedies.opt_max_cycles, 200)
        self.assertIn('qc', remedies.scf)
        route = self.render_gaussian_opt_route(out[7], ess_trsh_methods, fine)
        self.assertIn('maxcycle=200', route)
        self.assertNotIn('maxcycle=100', route)
        self.assertIn('calcall', route)
        self.assertIn('xqc', route)
        out = trsh.trsh_ess_job('lbl', level, None, maxcycles_status, 'opt', 'gaussian', fine, 16, 2, 8,
                                ess_trsh_methods)
        self.assertIn('all_attempted', out[1])
        self.assertTrue(out[11])

    def test_trsh_ess_job_gaussian_opt_remedy_is_never_empty_after_an_scf_failure(self):
        """A history whose only opt option is a stale Hessian option adds no opt remedy to an SCF retry."""
        scf_status = {'keywords': ['SCF', 'GL502', 'NoSymm'], 'error': 'Unconverged SCF'}
        out = trsh.trsh_ess_job('lbl', {'method': 'ccsd(t)', 'basis': 'def2tzvp'}, None, scf_status,
                                'opt', 'gaussian', False, 16, 2, 8, ['int=(Acc2E=14)', 'opt=(recalcfc=5)'])
        remedies = get_remedies(out)
        self.assertEqual(remedies.opt, ())
        self.assertIsNone(remedies.opt_max_cycles)
        self.assertIn('qc', remedies.scf)

    @staticmethod
    def _apply_l123_remedy(keywords, ess_trsh_methods, method, couldnt_trsh):
        """Apply the l123 remedy of an IRC job once; returns (ess_trsh_methods, irc options, couldnt_trsh)."""
        context = trsh.TrshContext(label='lbl', level_of_theory=Level(method=method, basis='def2tzvp'), server=None,
                                   job_status={'keywords': keywords, 'error': ''}, job_type='irc',
                                   software='gaussian', fine=False, memory_gb=16, num_heavy_atoms=2, cpu_cores=8,
                                   ess_trsh_methods=list(ess_trsh_methods), is_ts=True)
        troubleshooter = trsh.GaussianTroubleshooter(context)
        troubleshooter.irc_options = list()
        troubleshooter.couldnt_trsh = couldnt_trsh
        troubleshooter.remedy_l123()
        return troubleshooter.ess_trsh_methods, troubleshooter.irc_options, troubleshooter.couldnt_trsh

    def test_remedy_l123_lqa_rung_follows_the_analytic_hessian(self):
        """The IRC LQA rung is skipped for a method without an analytic Hessian, whose IRC uses GradientOnly."""
        for keywords in (['DeltaX', 'GL123'], ['GS2Opt', 'GL123']):
            for method, expect_lqa in (('wb97xd', True), ('ccsd', False), ('', True)):
                ess_trsh_methods, _, couldnt_trsh = self._apply_l123_remedy(
                    keywords, ['irc=(maxcycle=200)'], method, True)
                self.assertEqual('irc=(LQA)' in ess_trsh_methods, expect_lqa, f'{keywords} {method}')
                self.assertEqual(couldnt_trsh, not expect_lqa, f'{keywords} {method}')

    def test_remedy_l123_drops_a_stale_lqa_for_a_method_without_an_analytic_hessian(self):
        """A recorded LQA is left out of the merged irc keyword of a method without an analytic Hessian."""
        history = ['irc=(maxcycle=200)', 'irc=(LQA)']
        _, irc_options, _ = self._apply_l123_remedy(['DeltaX', 'GL123'], history, 'ccsd', False)
        self.assertEqual(irc_options, ['maxcycle=200'])
        _, irc_options, _ = self._apply_l123_remedy(['DeltaX', 'GL123'], history, 'wb97xd', False)
        self.assertEqual(irc_options, ['maxcycle=200', 'LQA'])
        _, irc_options, _ = self._apply_l123_remedy(['GS2Opt', 'GL123'], ['irc=(LQA)'], 'ccsd', False)
        self.assertEqual(irc_options, [])

    def test_trsh_ess_job_gaussian_irc_ladder_follows_the_analytic_hessian(self):
        """The IRC ladder of a DeltaX failure reaches LQA for wb97xd and stops after maxcycle for ccsd."""
        deltax = ['DeltaX', 'GL123']
        history = self._run_gaussian_ladder(deltax, 'DeltaX', job_type='irc', is_ts=True, method='wb97xd')
        self.assertIn('irc=(LQA)', history[-1][0])
        history = self._run_gaussian_ladder(deltax, 'DeltaX', job_type='irc', is_ts=True, method='ccsd')
        self.assertIn('irc=(maxcycle=200)', history[-1][0])
        self.assertNotIn('irc=(LQA)', history[-1][0])
        self.assertTrue(history[-1][1])

    def test_trsh_ess_job_gaussian_opt_ladder_is_gated_by_job_type(self):
        """
        An opt ladder remedy never reaches a job that does not optimize, and a relaxed scan, which uses
        modredundant coordinates, never gets Cartesian coordinates.
        """
        for job_type in ('sp', 'conf_sp', 'freq', 'irc'):
            for keywords in (['MaxOptCycles', 'GL9999'], ['Unconverged', 'GL9999'], ['InternalCoordinateError', 'GL103']):
                history = self._run_gaussian_ladder(keywords, 'error', job_type=job_type, is_ts=True, fine=True)
                for snapshot, _ in history:
                    self.assertFalse(any('opt=' in m or m == 'cartesian' for m in snapshot),
                                     f'{job_type} {keywords} gained an optimization remedy: {snapshot}')
        for keywords in (['MaxOptCycles', 'GL9999'], ['InternalCoordinateError', 'GL103'], ['ZMat', 'GL716']):
            history = self._run_gaussian_ladder(keywords, 'error', job_type='scan', is_ts=True, fine=True)
            for snapshot, _ in history:
                self.assertNotIn('cartesian', snapshot)
        scan_history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'], 'error', job_type='scan')
        self.assertEqual(self._distinct_opts(scan_history),
                         ['opt=(maxcycle=200)', 'opt=(recalcfc=5)', 'opt=(calcall)'])

    def test_trsh_ess_job_gaussian_cc_maxcycles_is_not_an_optimization_remedy(self):
        """
        Coupled-cluster amplitudes that fail to converge (link 913) get a higher iteration limit for any job
        type, and never an opt= keyword, even for a single point.
        """
        for job_type in ('sp', 'opt'):
            history = self._run_gaussian_ladder(['CCMaxCycles', 'GL913'], 'cc did not converge', job_type=job_type,
                                                method='ccsd(t)')
            self.assertEqual([snap for snap, _ in history],
                             [['int=(Acc2E=14)', 'cc_maxcyc=100'],
                              ['int=(Acc2E=14)', 'cc_maxcyc=100', 'cc_maxcyc=200'],
                              ['int=(Acc2E=14)', 'cc_maxcyc=100', 'cc_maxcyc=200', 'all_attempted']])
            self.assertFalse(any('opt=' in m for snap, _ in history for m in snap))

    def test_trsh_ess_job_gaussian_unconverged_recomputes_the_hessian(self):
        """
        A generic l9999 failure gets a better Hessian rather than a tightened convergence: no fine grid is
        switched on, and the cycle limit is not blamed.
        """
        history = self._run_gaussian_ladder(['Unconverged', 'GL9999'], 'Unconverged', fine=False)
        self.assertEqual(self._distinct_opts(history), ['opt=(recalcfc=5)', 'opt=(calcall)'])
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['Unconverged', 'GL9999'], 'error': 'Unconverged'},
                                'opt', 'gaussian', False, 16, 2, 8, [])
        self.assertFalse(out[6])
        self.assertNotIn('fine', out[1])

    def test_trsh_ess_job_gaussian_disp_unconverged_drops_tight(self):
        """A displacement-only MaxOptCycles failure records no_tight, and the maxcycle rung still applies."""
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['MaxOptCycles', 'GL9999', 'DispUnconverged'], 'error': 'e'},
                                'opt', 'gaussian', True, 16, 2, 8, [])
        self.assertFalse(out[11])
        self.assertIn('no_tight', out[1])
        self.assertIn('opt=(maxcycle=200)', out[1])

    def test_trsh_ess_job_gaussian_memory_request(self):
        """
        An out-of-memory failure that names the memory it needs (%mem=N MW, 8 MB per word) raises the queue
        memory to cover it through the %mem headroom, refuses when the node cannot hold it, and falls back to
        doubling when the request is already covered.
        """
        label, level = 'lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}
        cap = settings['default_job_settings']['job_max_server_node_memory_allocation'] * \
            settings['servers']['server2']['memory']
        status = {'keywords': ['Memory'], 'error': 'Gaussian requires at least %mem=2000MW to complete this step.'}
        out = trsh.trsh_ess_job(label, level, 'server2', status, 'opt', 'gaussian', False, 4, 2, 8, [])
        headroom = settings['gaussian_memory_headroom_fractions'][0]
        self.assertFalse(out[11])
        self.assertIn('memory', out[1])
        input_mib = math.floor(submit_script_memory_mib(out[8]) * headroom)
        self.assertGreaterEqual(input_mib, 2000 * 8)
        below_mib = math.floor(submit_script_memory_mib(out[8] - 1) * headroom)
        self.assertLess(below_mib, 2000 * 8)

        huge = {'keywords': ['Memory'], 'error': f'Gaussian requires at least %mem={int(cap * 1024)}MW to complete this step.'}
        out = trsh.trsh_ess_job(label, level, 'server2', huge, 'opt', 'gaussian', False, 4, 2, 8, [])
        self.assertTrue(out[11])
        self.assertTrue(any('requires about' in e and 'above the configured node-memory cap' in e for e in out[0]))

        covered = {'keywords': ['Memory'], 'error': 'Gaussian requires at least %mem=10MW to complete this step.'}
        out = trsh.trsh_ess_job(label, level, 'server2', covered, 'opt', 'gaussian', False, 4, 2, 8, [])
        self.assertFalse(out[11])
        self.assertEqual(out[8], 8)

    def create_gaussian_job(self, server, job_memory_gb, ess_trsh_methods):
        """
        Create a queue job, whose memory ``set_cpu_and_mem()`` sets.

        Args:
            server (str): The server name.
            job_memory_gb (float): The queue memory in GB.
            ess_trsh_methods (list[str]): The troubleshooting methods tried.

        Returns:
            GaussianAdapter: The job.
        """
        project_directory = tempfile.mkdtemp(prefix='test_trsh_memory_cap_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        return GaussianAdapter(execution_type='queue', job_type='opt', level=Level(method='wb97xd', basis='def2tzvp'),
                               project='test', project_directory=project_directory, server=server,
                               job_memory_gb=job_memory_gb,
                               species=[ARCSpecies(label='H2O', xyz=['O 0.0 0.0 0.0\nH 0.0 0.0 0.97\nH 0.94 0.0 -0.24'])],
                               testing=True, ess_trsh_methods=list(ess_trsh_methods))

    def test_trsh_ess_job_gaussian_memory_request_covered_by_the_cap(self):
        """
        The largest request that the %mem of a capped job covers is raised to the node cap. The job the adapter
        creates at the cap covers the request and asks the scheduler for no more memory than the node has.
        """
        label, level = 'lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}
        node_memory_gb = settings['servers']['server2']['memory']
        cap = node_memory_gb * settings['default_job_settings']['job_max_server_node_memory_allocation']
        headroom = settings['gaussian_memory_headroom_fractions'][0]
        needed_mw = math.floor(submit_script_memory_mib(cap, capped=True) * headroom) // 8
        status = {'keywords': ['Memory'], 'error': f'Gaussian requires at least %mem={needed_mw}MW to complete this step.'}
        self.assertEqual(trsh.get_gaussian_requested_memory_gb(status['error'], [], cap), cap)

        out = trsh.trsh_ess_job(label, level, 'server2', status, 'opt', 'gaussian', False, 4, 2, 8, [])
        self.assertFalse(out[11])
        self.assertIn('memory', out[1])
        self.assertEqual(out[8], cap)

        job = self.create_gaussian_job(server='server2', job_memory_gb=out[8], ess_trsh_methods=out[1])
        job.set_cpu_and_mem()
        self.assertIn('max_total_job_memory', job.job_status[1]['keywords'])
        self.assertEqual(job.job_memory_gb, cap)
        self.assertLessEqual(job.submit_script_memory_mib, node_memory_gb * 1024)
        self.assertEqual(job.input_file_memory, trsh.get_gaussian_input_memory_mib(cap, cap, out[1]))
        self.assertGreaterEqual(job.input_file_memory, needed_mw * 8)

    def test_requested_memory_on_a_64_gb_node(self):
        """On a node capped at 60.8 GB, a request of up to 7354 MW gives 60.8 GB, and a larger one is above the cap."""
        def error(needed_mw):
            return f'Gaussian requires at least %mem={needed_mw}MW to complete this step.'
        self.assertEqual(settings['gaussian_memory_headroom_fractions'][0], 0.9)
        self.assertEqual(trsh.get_gaussian_input_memory_mib(60.8, 60.8, []), 58835)
        self.assertEqual(trsh.get_gaussian_requested_memory_gb(error(7354), []), 59)
        for cap in (60.8, 64 * 0.95):
            self.assertEqual(trsh.get_gaussian_requested_memory_gb(error(7000), [], cap), 56)
            self.assertEqual(trsh.get_gaussian_requested_memory_gb(error(7354), [], cap), 60.8)
            self.assertEqual(trsh.get_gaussian_requested_memory_gb(error(7355), [], cap), 61)
            self.assertEqual(trsh.get_gaussian_requested_memory_gb(error(7700), [], cap), 64)
        self.assertIsNone(trsh.get_gaussian_requested_memory_gb('no request here', [], 60.8))

    def test_cap_gaussian_memory_gb(self):
        """A memory whose submit script would request more than that of a capped job is replaced by the cap."""
        for memory_gb, expected in [(28, 28), (58, 58), (59, 60.8), (60, 60.8), (60.8, 60.8), (122, 60.8)]:
            with self.subTest(memory_gb=memory_gb):
                self.assertEqual(trsh.cap_gaussian_memory_gb(memory_gb, 60.8), expected)

    def test_trsh_ess_job_gaussian_memory_of_a_capped_job_is_not_resubmitted(self):
        """
        A job that ran at the node cap, whether it requested the cap or more, is not resubmitted for more memory,
        whether Gaussian names the memory it needs and whether or not an earlier memory remedy is on record.
        """
        label, level = 'lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}
        cap = settings['servers']['server2']['memory'] * \
            settings['default_job_settings']['job_max_server_node_memory_allocation']
        for job_memory_gb in (cap, 244):
            failed_job = self.create_gaussian_job(server='server2', job_memory_gb=job_memory_gb, ess_trsh_methods=[])
            self.assertEqual(failed_job.job_memory_gb, cap)
            capped_mib = failed_job.input_file_memory
            default_overhead_mw = math.floor(
                submit_script_memory_mib(cap) * settings['gaussian_memory_headroom_fractions'][0]) // 8
            errors = [f'Gaussian requires at least %mem={needed_mw}MW to complete this step.'
                      for needed_mw in (capped_mib // 8, capped_mib // 8 + 1, default_overhead_mw)]
            for error in errors + ['Insufficient job memory.']:
                for failed_memory_gb in (failed_job.job_memory_gb, job_memory_gb):
                    for methods in ([], ['memory'], ['memory', 'trsh_attempt']):
                        with self.subTest(error=error, failed_memory_gb=failed_memory_gb, methods=methods):
                            out = trsh.trsh_ess_job(label, level, 'server2', {'keywords': ['Memory'], 'error': error},
                                                    'opt', 'gaussian', False, failed_memory_gb, 2, 8, list(methods))
                            self.assertTrue(out[11])
                            self.assertEqual(out[1].count('memory'), methods.count('memory'))

    def test_trsh_ess_job_gaussian_memory_refusal_states_the_memory_of_the_job(self):
        """
        A job at the node cap, or so close below it that a capped job would get no larger %mem, is refused. The error
        and the log state the memory the job had and the cap, and do not state that the job reached the cap.
        """
        label, level = 'lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}
        status = {'keywords': ['Memory'], 'error': 'Insufficient job memory.'}
        cap = settings['servers']['server2']['memory'] * \
            settings['default_job_settings']['job_max_server_node_memory_allocation']
        for memory_gb in (cap * 0.98, cap):
            with self.subTest(memory_gb=memory_gb), self.assertLogs(get_logger(), level='ERROR') as captured:
                out = trsh.trsh_ess_job(label, level, 'server2', status, 'opt', 'gaussian', False, memory_gb, 2, 8, [])
                self.assertTrue(out[11])
                for message in (''.join(out[0]), captured.output[0]):
                    self.assertIn(f'{memory_gb:.2f} GB job', message)
                    self.assertIn(f'node-memory cap ({cap:.2f} GB total allocation)', message)
                    self.assertNotIn('reached', message)

    def test_trsh_ess_job_gaussian_memory_ladder_terminates_within_the_node(self):
        """
        Each memory round gives a job with a larger %mem than the previous one and a submit script that requests no
        more than the node has, until the job at the cap fails and the ladder ends.
        """
        label, level = 'lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}
        node_memory_gb = settings['servers']['server2']['memory']
        cap = node_memory_gb * settings['default_job_settings']['job_max_server_node_memory_allocation']
        for first_memory_gb in (14, 60, 120):
            with self.subTest(first_memory_gb=first_memory_gb):
                job = self.create_gaussian_job(server='server2', job_memory_gb=first_memory_gb, ess_trsh_methods=[])
                for _ in range(10):
                    out = trsh.trsh_ess_job(label, level, 'server2',
                                            {'keywords': ['Memory'], 'error': 'Insufficient job memory.'}, 'opt',
                                            'gaussian', False, job.job_memory_gb, 2, 8, list(job.ess_trsh_methods))
                    if out[11]:
                        break
                    next_job = self.create_gaussian_job(server='server2', job_memory_gb=out[8], ess_trsh_methods=out[1])
                    self.assertGreater(next_job.input_file_memory, job.input_file_memory)
                    self.assertLessEqual(next_job.submit_script_memory_mib, node_memory_gb * 1024)
                    job = next_job
                self.assertTrue(out[11])
                self.assertEqual(job.job_memory_gb, cap)

    def test_gaussian_memory_raises_input_memory(self):
        """The %mem of the next job is compared with that of the failed job under the overhead each one gets."""
        cap = 60.8
        self.assertTrue(trsh.gaussian_memory_raises_input_memory(14, 28, cap, []))
        self.assertFalse(trsh.gaussian_memory_raises_input_memory(28, 14, cap, []))
        self.assertFalse(trsh.gaussian_memory_raises_input_memory(14, 14, cap, []))
        self.assertTrue(trsh.gaussian_memory_raises_input_memory(30, cap, cap, ['memory']))
        self.assertTrue(trsh.gaussian_memory_raises_input_memory(58, cap, cap, []))
        self.assertFalse(trsh.gaussian_memory_raises_input_memory(60, cap, cap, []))
        for methods in ([], ['memory']):
            for memory_gb in (cap, 64):
                for new_memory_gb in (cap, 64):
                    self.assertFalse(trsh.gaussian_memory_raises_input_memory(memory_gb, new_memory_gb, cap, methods))

    def test_trsh_ess_job_gaussian_memory_request_beyond_the_cap_is_refused(self):
        """A request one megaword beyond what the %mem of a job at the node cap covers is refused."""
        label, level = 'lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}
        cap = settings['servers']['server2']['memory'] * \
            settings['default_job_settings']['job_max_server_node_memory_allocation']
        needed_mw = trsh.get_gaussian_input_memory_mib(cap, cap, []) // 8 + 1
        status = {'keywords': ['Memory'], 'error': f'Gaussian requires at least %mem={needed_mw}MW to complete this step.'}
        self.assertGreater(trsh.get_gaussian_requested_memory_gb(status['error'], [], cap), cap)
        out = trsh.trsh_ess_job(label, level, 'server2', status, 'opt', 'gaussian', False, 4, 2, 8, [])
        self.assertTrue(out[11])
        self.assertTrue(any('requires about' in e and 'above the configured node-memory cap' in e for e in out[0]))

    def test_trsh_ess_job_gaussian_memory_on_a_server_without_memory(self):
        """
        The job written after a memory remedy on a server that does not define its node memory is capped as for the
        node memory the remedy assumed, and the servers dictionary is not changed.
        """
        label, level = 'lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}
        self.assertNotIn('memory', settings['servers']['server1'])
        cap = 64 * settings['default_job_settings']['job_max_server_node_memory_allocation']
        status = {'keywords': ['Memory'], 'error': 'Insufficient job memory.'}
        out = trsh.trsh_ess_job(label, level, 'server1', status, 'opt', 'gaussian', False, 56, 2, 8, [])
        self.assertFalse(out[11])
        self.assertEqual(out[8], cap)

        job = self.create_gaussian_job(server='server1', job_memory_gb=out[8], ess_trsh_methods=out[1])
        job.write_input_file()
        job.write_submit_script()
        with open(os.path.join(job.local_path, settings['input_filenames']['gaussian'])) as f:
            input_lines = f.read().splitlines()
        submit_filename = settings['submit_filenames'][settings['servers']['server1']['cluster_soft']]
        with open(os.path.join(job.local_path, submit_filename)) as f:
            submit_script = f.read()
        self.assertIn('%mem=58835mb', input_lines)
        self.assertIn('65373', submit_script)
        self.assertEqual(job.input_file_memory, trsh.get_gaussian_input_memory_mib(cap, cap, out[1]))
        self.assertLessEqual(job.submit_script_memory_mib, 64 * 1024)
        self.assertNotIn('memory', settings['servers']['server1'])

    def test_gaussian_method_has_analytic_hessian(self):
        """Only the methods with analytic second derivatives are reported as such."""
        for method in ('wb97xd', 'ub3lyp', 'cam-b3lyp', 'm062x', 'b2plypd3', 'hf', 'uhf', 'rhf', 'mp2', 'ump2',
                       'mp2(full)', 'mp2=full', 'mp2=(full)', 'ump2=full', 'cis', 'cis(nstates=3)', 'casscf(4,4)',
                       'am1', 'pm6', 'cbs-qb3', 'g4', 'w1u', 'WB97XD', 'CBS-QB3', 'hfs', 'hfb', 'mpwkcis1k',
                       'pbekcis', 'tpsskcis', 'pbe1kcis'):
            self.assertTrue(trsh.gaussian_method_has_analytic_hessian(method), method)
        for method in ('rocbs-qb3', 'ROCBS-QB3', 'rohf', 'rob3lyp', 'romp2', 'ccsd', 'ccsd(t)', 'uccsd(t)', 'roccsd(t)',
                       'ccsd(t,maxcyc=100)', 'qcisd(t)', 'bd(t)', 'cisd', 'cid', 'ccd', 'mp3', 'mp4', 'mp4(sdq)', 'mp5',
                       'cis(d)', 'cis(d,nstates=3)', 'cis(nstates=3,d)', 'cis=(d)', 'cbs-apno', 'w1ro', 'pm7', 'pm6d3',
                       'mndo', 'mindo3', 'dftb', 'dsdpbep86', 'gvb', 'ugvb', 'uff', ''):
            self.assertFalse(trsh.gaussian_method_has_analytic_hessian(method), method)

    def test_gaussian_method_has_analytic_hessian_with_a_method_type(self):
        """The method type decides for a method that no rule names, and does not override a rule."""
        self.assertTrue(trsh.gaussian_method_has_analytic_hessian('newfunc', None))
        self.assertTrue(trsh.gaussian_method_has_analytic_hessian('newfunc', 'dft'))
        self.assertFalse(trsh.gaussian_method_has_analytic_hessian('newfunc', 'wavefunction'))
        self.assertFalse(trsh.gaussian_method_has_analytic_hessian('newfunc', 'force_field'))
        self.assertFalse(trsh.gaussian_method_has_analytic_hessian('ccsd(t)', 'dft'))
        self.assertTrue(trsh.gaussian_method_has_analytic_hessian('mp2', 'wavefunction'))

    def test_gaussian_method_has_analytic_hessian_of_a_composite_method_goes_by_name(self):
        """A composite method is decided by its name, whatever method type is given."""
        for method_type in (None, 'composite', 'dft', 'wavefunction'):
            self.assertTrue(trsh.gaussian_method_has_analytic_hessian('cbs-qb3', method_type), method_type)
            self.assertTrue(trsh.gaussian_method_has_analytic_hessian('g3', method_type), method_type)
            for method in ('rocbs-qb3', 'cbs-apno', 'w1ro'):
                self.assertFalse(trsh.gaussian_method_has_analytic_hessian(method, method_type), method)
        self.assertFalse(trsh.gaussian_method_has_analytic_hessian('newcomposite', 'composite'))

    def test_split_gaussian_method_options(self):
        """The options of a method keyword are found in the parenthesis and the equals spellings."""
        self.assertEqual(trsh.split_gaussian_method_options('mp2(full)'), ('mp2', ['full']))
        self.assertEqual(trsh.split_gaussian_method_options('mp2=full'), ('mp2', ['full']))
        self.assertEqual(trsh.split_gaussian_method_options('mp2=(full)'), ('mp2', ['full']))
        self.assertEqual(trsh.split_gaussian_method_options('casscf(4,4)'), ('casscf', ['4', '4']))
        self.assertEqual(trsh.split_gaussian_method_options('wb97xd'), ('wb97xd', []))

    def test_get_scf_route_parameters(self):
        """The merged SCF parameters keep their order, appear once, and are self-consistent."""
        self.assertEqual(trsh.get_scf_route_parameters(['x', 'scf=(qc)', 'scf=(NoDIIS)', 'scf=(qc)']),
                         ['qc', 'NoDIIS'])
        self.assertEqual(trsh.get_scf_route_parameters(['scf=(NoDIIS)', 'scf=(Fermi)', 'scf=(Noincfock)']),
                         ['Fermi', 'Noincfock'])
        self.assertEqual(trsh.get_scf_route_parameters(['scf=(CDIIS,NDamp=30)']), ['CDIIS', 'NDamp=30'])
        self.assertEqual(trsh.get_scf_route_parameters(['scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)']),
                         ['NDamp=30', 'NoDIIS', 'Damp'])
        self.assertEqual(trsh.get_scf_route_parameters(['scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)', 'scf=(Fermi)']),
                         ['CDIIS', 'NDamp=30', 'Fermi'])
        self.assertEqual(trsh.get_scf_route_parameters(['int=(Acc2E=14)']), [])

    def test_scf_ladder_first_rung_is_qc(self):
        """The first retry of a link 502 failure asks for qc, and no rung raises the SCF cycle limit."""
        level = {'method': 'wb97xd', 'basis': 'def2tzvp'}
        status = {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'}
        methods = []
        for expected in ('scf=(qc)', 'scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)', 'guess=INDO', 'scf=(Fermi)'):
            out = trsh.trsh_ess_job('lbl', level, None, status, 'opt', 'gaussian', False, 16, 2, 8, methods)
            self.assertFalse(out[11])
            methods = out[1]
            self.assertIn(expected, methods)
            self.assertFalse(any('MaxCycle' in option for option in get_remedies(out).scf), out[7])
        self.assertEqual(get_remedies(out).scf, ('CDIIS', 'Fermi', 'NDamp=30', 'NoVarAcc', 'Noincfock', 'qc'))

    def test_scf_ladder_accepts_a_legacy_maxcycle_remedy(self):
        """A recorded scf=(MaxCycle=512) remedy is merged into the route and the ladder carries on from qc."""
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'},
                                'opt', 'gaussian', False, 16, 2, 8, ['scf=(MaxCycle=512)'])
        self.assertFalse(out[11])
        self.assertIn('scf=(qc)', out[1])
        self.assertEqual(get_remedies(out).scf, ('MaxCycle=512', 'qc'))

    def test_the_damping_rung_uses_cdiis(self):
        """The damping rung asks for CDIIS with damping, and the NoDIIS rung that follows keeps damping without CDIIS."""
        methods = ['no_xqc']
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'},
                                'opt', 'gaussian', False, 16, 2, 8, methods)
        self.assertIn('scf=(CDIIS,NDamp=30)', out[1])
        self.assertEqual(get_remedies(out).scf, ('CDIIS', 'NDamp=30'))
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'},
                                'opt', 'gaussian', False, 16, 2, 8, out[1])
        self.assertEqual(get_remedies(out).scf, ('Damp', 'NDamp=30', 'NoDIIS'))

    def test_guess_indo_stays_in_the_route_of_later_scf_rungs(self):
        """The INDO guess applied by one rung is still in the route of the Fermi rung and of any later retry."""
        methods = ['no_xqc', 'scf=(CDIIS,NDamp=30)', 'scf=(NoDIIS)']
        status = {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'}
        level = {'method': 'wb97xd', 'basis': 'def2tzvp'}
        out = trsh.trsh_ess_job('lbl', level, None, status, 'opt', 'gaussian', False, 16, 2, 8, methods)
        self.assertEqual(get_remedies(out).guess, 'INDO')
        out = trsh.trsh_ess_job('lbl', level, None, status, 'opt', 'gaussian', False, 16, 2, 8, out[1])
        self.assertIn('scf=(Fermi)', out[1])
        self.assertEqual(get_remedies(out).guess, 'INDO')
        out = trsh.trsh_ess_job('lbl', level, None, {'keywords': ['MaxOptCycles', 'GL9999'], 'error': 'e'},
                                'opt', 'gaussian', False, 16, 2, 8, out[1])
        self.assertEqual(get_remedies(out).guess, 'INDO')

    def test_get_gaussian_cc_maxcyc_target(self):
        """The iteration limit is an option of a CC, QCI, BD or CI method and a route keyword of a composite one."""
        for method in ('ccsd', 'CCSD(T)', 'uccsd(t)', 'roccsd(t)', 'qcisd(t)', 'ccd', 'bd(t)', 'cisd', 'cid',
                       'ccsd(t,maxcyc=100)'):
            self.assertEqual(trsh.get_gaussian_cc_maxcyc_target(method), 'method', method)
        for method in ('cbs-qb3', 'rocbs-qb3', 'G4', 'g4mp2'):
            self.assertEqual(trsh.get_gaussian_cc_maxcyc_target(method), 'ccsd', method)
        for method in ('cbs-apno', 'g1', 'g2', 'g2mp2', 'g3', 'g3mp2b3'):
            self.assertEqual(trsh.get_gaussian_cc_maxcyc_target(method), 'qcisd', method)
        for method in ('wb97xd', 'mp2', 'cbs-4m', 'w1u', 'w1ro', 'w1bd', 'ccsd(t)-f12', 'ccsdt', ''):
            self.assertIsNone(trsh.get_gaussian_cc_maxcyc_target(method), method)

    def test_cc_maxcycles_of_a_method_without_an_iteration_limit_is_refused(self):
        """A coupled-cluster failure of a method that takes no iteration limit is refused, with no remedy recorded."""
        status = {'keywords': ['CCMaxCycles', 'GL913'], 'error': 'cc did not converge'}
        for method in ('ccsd(t)-f12', 'cbs-4m', 'w1u'):
            out = trsh.trsh_ess_job('lbl', {'method': method, 'basis': 'cc-pvdz'}, None, status,
                                    'sp', 'gaussian', False, 16, 2, 8, [])
            self.assertTrue(out[11], method)
            self.assertEqual(out[1], [], method)
            self.assertTrue(any('non-retryable "CCMaxCycles"' in e for e in out[0]), method)
        for method in ('cbs-qb3', 'g4', 'cbs-apno', 'ccsd(t)'):
            out = trsh.trsh_ess_job('lbl', {'method': method, 'basis': 'cc-pvdz'}, None, status,
                                    'composite' if 'cbs' in method or method == 'g4' else 'sp',
                                    'gaussian', False, 16, 2, 8, [])
            self.assertFalse(out[11], method)
            self.assertIn('cc_maxcyc=100', out[1], method)

    def test_cc_maxcycles_ladder_skips_rungs_not_above_the_user_limit(self):
        """The iteration limits tried are the rungs above the MaxCyc option of the method, if it has one."""
        expected = {'ccsd(t)': [100, 200], 'ccsd(t,maxcyc=30)': [100, 200], 'ccsd(t,maxcyc=100)': [200],
                    'ccsd(t,maxcyc=150)': [200], 'ccsd(t,MaxCycle=150)': [200], 'ccsd(t,maxcyc=+150)': [200],
                    'ccsd(t,maxcyc=0)': [100, 200], 'ccsd(t,maxcyc=abc)': [100, 200], 'ccsd(t,maxcyc=200)': [],
                    'ccsd(t,maxcyc=300)': [], 'cbs-qb3': [100, 200], 'wb97xd': [100, 200]}
        for method, rungs in expected.items():
            self.assertEqual(trsh.get_gaussian_cc_maxcyc_rungs(method), rungs, method)
        self.assertEqual(trsh.get_gaussian_cc_maxcyc_rungs(), [100, 200])
        history = self._run_gaussian_ladder(['CCMaxCycles', 'GL913'], 'cc did not converge', job_type='sp',
                                            method='ccsd(t,maxcyc=150)')
        self.assertEqual([snap for snap, _ in history],
                         [['int=(Acc2E=14)', 'cc_maxcyc=200'],
                          ['int=(Acc2E=14)', 'cc_maxcyc=200', 'all_attempted']])

    def test_cc_maxcycles_with_a_user_limit_above_every_rung_is_refused(self):
        """A coupled-cluster failure of a method whose MaxCyc is not below the top rung is refused, with no remedy."""
        status = {'keywords': ['CCMaxCycles', 'GL913'], 'error': 'cc did not converge'}
        for method in ('ccsd(t,maxcyc=300)', 'uccsd(t,maxcycles=200)', 'CCSD(T,MaxCyc=250)', 'ccsd(t,maxcyc=+250)',
                       'ccsd(t,maxcyc=0300)'):
            out = trsh.trsh_ess_job('lbl', {'method': method, 'basis': 'cc-pvdz'}, None, status,
                                    'sp', 'gaussian', False, 16, 2, 8, [])
            self.assertTrue(out[11], method)
            self.assertEqual(out[1], [], method)
            self.assertTrue(any('non-retryable "CCMaxCycles"' in e for e in out[0]), method)

    def test_get_gaussian_method_maxcyc(self):
        """The MaxCyc option is read under its three spellings, in any case, from a positive integer of ASCII digits."""
        self.assertEqual(trsh.get_gaussian_method_maxcyc('ccsd(t,maxcyc=300)'), 300)
        self.assertEqual(trsh.get_gaussian_method_maxcyc('CCSD(T,MaxCycle=300)'), 300)
        self.assertEqual(trsh.get_gaussian_method_maxcyc('uccsd(t,MAXCYCLES=300)'), 300)
        self.assertEqual(trsh.get_gaussian_method_maxcyc('ccsd(maxcyc=20,t,maxcyc=40)'), 40)
        self.assertEqual(trsh.get_gaussian_method_maxcyc('ccsd(t,maxcyc=+300)'), 300)
        self.assertEqual(trsh.get_gaussian_method_maxcyc('ccsd(t,maxcyc=0300)'), 300)
        self.assertEqual(trsh.get_gaussian_method_maxcyc('ccsd(t,maxcyc=+0150)'), 150)
        for method in ('ccsd(t)', 'ccsd(t,maxcyc=abc)', 'ccsd(t,maxcyc=\u00b2)', 'ccsd(t,maxcyc=-5)', 'ccsd(t,maxcyc)',
                       'ccsd(t,maxcyc=0)', 'ccsd(t,maxcyc=+0)', 'ccsd(t,maxcyc=000)', 'cbs-qb3', 'mp2(maxcyc=30)', ''):
            self.assertIsNone(trsh.get_gaussian_method_maxcyc(method), method)

    def test_split_gaussian_maxcyc_options(self):
        """The MaxCyc options are removed from the options of a method, the others keep their order."""
        self.assertEqual(trsh.split_gaussian_maxcyc_options(['full', 'MaxCyc=30', 't', 'maxcycle=50', ' conver=8 ']),
                         (['full', 't', 'conver=8'], 50))
        self.assertEqual(trsh.split_gaussian_maxcyc_options(['t', 'maxcyc=\u00b2', 'maxcyc=abc', '']), (['t'], None))
        self.assertEqual(trsh.split_gaussian_maxcyc_options(['maxcyc=+30', 'maxcyc=0', 'maxcyc=050', 't']), (['t'], 50))
        self.assertEqual(trsh.split_gaussian_maxcyc_options(['maxcyc=0', 'maxcyc=-5', 'maxcyc=\u00b2', 'maxcyc=abc']),
                         ([], None))
        self.assertEqual(trsh.split_gaussian_maxcyc_options([]), ([], None))

    @staticmethod
    def gaussian_log_lines(steps):
        """
        Render the lines of a minimal Gaussian optimization log with one geometry step per ``(x, energy)``
        tuple. A ``None`` energy is a step whose SCF did not converge. The geometry is two atoms, the second at
        ``(x, 2x, -x)`` Angstrom, so that a wrong table column is noticed.
        """
        lines = [' Entering Gaussian System, Link 0=g16\n']
        for x, energy in steps:
            lines += ['                         Standard orientation:                         \n',
                      ' ---------------------------------------------------------------------\n',
                      ' Center     Atomic      Atomic             Coordinates (Angstroms)\n',
                      ' Number     Number       Type             X           Y           Z\n',
                      ' ---------------------------------------------------------------------\n',
                      '      1          1           0        0.000000    0.000000    0.000000\n',
                      f'      2          1           0        {x:.6f}    {2 * x:.6f}    {-x:.6f}\n',
                      ' ---------------------------------------------------------------------\n']
            if energy is not None:
                lines.append(f' SCF Done:  E(RB3LYP) =  {energy:.9f}     A.U. after   10 cycles\n')
        return lines

    def write_gaussian_log(self, steps):
        directory = tempfile.mkdtemp(prefix='test_trsh_restart_step_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        path = os.path.join(directory, 'output.out')
        with open(path, 'w') as f:
            f.writelines(self.gaussian_log_lines(steps))
        return path

    def test_get_gaussian_opt_steps(self):
        """The steps of a log carry their SCF energy, and a failed SCF has no energy."""
        steps = trsh.get_gaussian_opt_steps(self.gaussian_log_lines([(0.8, -1.10), (0.7, -1.12), (0.6, None)]))
        self.assertEqual([step['energy'] for step in steps], [-1.10, -1.12, None])
        self.assertEqual(sorted(steps[0]), ['energy', 'line'])
        self.assertEqual(trsh.get_gaussian_opt_steps(['nothing here\n']), [])

    def test_a_step_whose_scf_did_not_converge_has_no_energy(self):
        """
        Gaussian prints ``SCF Done`` after an SCF that did not converge. The failure block of a real g09 log, from
        ``Convergence criterion not met`` to ``Convergence failure -- run terminated``, leaves its step without an
        energy, so an SCF failure restarts from the step before it.
        """
        with open(os.path.join(self.base_path['gaussian'], 'inaccurate_quadrature.out'), 'r') as f:
            fixture = f.readlines()
        start = next(i for i, line in enumerate(fixture) if 'Convergence criterion not met' in line)
        end = next(i for i in range(start, len(fixture)) if 'Convergence failure -- run terminated' in fixture[i])
        failure_block = fixture[start:end + 1]
        self.assertIn('SCF Done:  E(UwB97XD) =  -668.941347932', ''.join(failure_block))
        lines = self.gaussian_log_lines([(0.8, -668.95), (0.7, None)]) + failure_block
        steps = trsh.get_gaussian_opt_steps(lines)
        self.assertEqual([step['energy'] for step in steps], [-668.95, None])
        self.assertEqual(trsh.select_gaussian_restart_step(steps, keywords=['SCF'], is_ts=False), 0)

    def test_a_step_rescued_by_the_quadratically_convergent_scf_has_its_energy(self):
        """
        Under ``SCF=XQC`` a failed first-order SCF is followed by a converged quadratic SCF that prints its own
        ``SCF Done`` line, as in this real g16 log, and that energy is the energy of the step.
        """
        with open(os.path.join(self.base_path['gaussian'], 'l9999.out'), 'r') as f:
            lines = f.readlines()
        self.assertIn('scf=xqc', ''.join(lines[80:90]))
        self.assertTrue(any('Convergence criterion not met' in line for line in lines))
        steps = trsh.get_gaussian_opt_steps(lines)
        self.assertEqual([step['energy'] for step in steps], [-395.923591389])

    def test_an_scf_done_after_the_not_met_marker_gives_no_energy(self):
        """
        The real g16 log, cut before the ``SCF Done`` of its quadratic SCF, ends its only step with the
        ``Convergence criterion not met`` line and the ``SCF Done`` of the failed first-order SCF, and with no
        ``Convergence failure`` line. That step has no energy.
        """
        with open(os.path.join(self.base_path['gaussian'], 'l9999.out'), 'r') as f:
            lines = f.readlines()
        rescue = next(i for i, line in enumerate(lines) if 'SCF Done' in line and '-395.923591389' in line)
        lines = lines[:rescue]
        self.assertIn('SCF Done:  E(UB3LYP) =  -395.878980048', ''.join(lines))
        self.assertFalse(any('Convergence failure' in line for line in lines))
        steps = trsh.get_gaussian_opt_steps(lines)
        self.assertEqual([step['energy'] for step in steps], [None])

    def test_a_convergence_failure_line_clears_the_energy_of_its_step(self):
        """
        A ``Convergence failure`` line, as a failed quadratic SCF prints, leaves its step without an energy even
        after a converged ``SCF Done`` line and without a ``Convergence criterion not met`` line.
        """
        lines = self.gaussian_log_lines([(0.8, -1.10), (0.7, -1.12)]) + [' Convergence failure.\n']
        steps = trsh.get_gaussian_opt_steps(lines)
        self.assertEqual([step['energy'] for step in steps], [-1.10, None])

    def test_the_not_met_marker_does_not_carry_over_to_the_next_step(self):
        """
        A ``Convergence criterion not met`` line with no ``SCF Done`` line before the next orientation table
        leaves the converged ``SCF Done`` energy of the next step in place.
        """
        lines = self.gaussian_log_lines([(0.8, None)]) + [' >>>>>>>>>> Convergence criterion not met.\n'] \
            + self.gaussian_log_lines([(0.7, -1.12)])[1:]
        steps = trsh.get_gaussian_opt_steps(lines)
        self.assertEqual([step['energy'] for step in steps], [None, -1.12])

    def test_the_restart_step_follows_the_kind_of_failure(self):
        """
        An SCF failure restarts from the last step whose SCF converged, an Unconverged failure of a minimum from
        the lowest-energy step, and a MaxOptCycles failure from the last step.
        """
        steps = [(0.80, -1.10), (0.70, -1.15), (0.60, -1.12), (0.50, None)]
        path = self.write_gaussian_log(steps)
        for keywords in (['SCF', 'GL502', 'NoSymm'], ['no_xqc', 'GL508']):
            xyz = trsh.get_gaussian_restart_xyz(path, keywords=keywords, is_ts=False)
            self.assertEqual(xyz['coords'][1], (0.60, 1.20, -0.60), str(keywords))
        xyz = trsh.get_gaussian_restart_xyz(path, keywords=['Unconverged', 'GL9999'], is_ts=False)
        self.assertEqual(xyz['coords'][1], (0.70, 1.40, -0.70))
        xyz = trsh.get_gaussian_restart_xyz(path, keywords=['MaxOptCycles', 'GL9999'], is_ts=False)
        self.assertEqual(xyz['coords'][1], (0.50, 1.00, -0.50))
        xyz = trsh.get_gaussian_restart_xyz(path, keywords=['ZMat', 'GL716'], is_ts=False)
        self.assertEqual(xyz['coords'][1], (0.50, 1.00, -0.50))

    def test_the_lowest_energy_step_is_used_only_when_the_scf_energy_is_the_optimized_energy(self):
        """
        The lowest ``SCF Done`` energy picks the restart step after an Unconverged failure only when that energy
        is the one being optimized. For a correlated wavefunction method it is the Hartree-Fock reference energy,
        so the last step is used.
        """
        path = self.write_gaussian_log([(0.80, -1.10), (0.70, -1.15), (0.60, -1.12)])
        keywords = ['Unconverged', 'GL9999']
        self.assertEqual(trsh.get_gaussian_restart_xyz(path, keywords=keywords, is_ts=False,
                                                      energy_is_scf_energy=True)['coords'][1][0], 0.70)
        self.assertEqual(trsh.get_gaussian_restart_xyz(path, keywords=keywords, is_ts=False,
                                                      energy_is_scf_energy=False)['coords'][1][0], 0.60)
        self.assertEqual(trsh.get_gaussian_restart_xyz(path, keywords=['SCF', 'GL502'], is_ts=False,
                                                      energy_is_scf_energy=False)['coords'][1][0], 0.60)

    def test_the_restart_geometry_is_the_table_of_the_chosen_step(self):
        """
        On real Gaussian logs the geometry read from the chosen step equals what ``parse_geometry`` reads from
        the log cut just before the next step, so a table read with the wrong columns or at the wrong step is
        caught.
        """
        for name in ('converged', 'maxsteps', 'inaccurate_quadrature', 'l123_deltax', 'l913', 'l9999'):
            path = os.path.join(ARC_TESTING_PATH, 'trsh', 'gaussian', f'{name}.out')
            with open(path, 'r') as f:
                lines = f.readlines()
            steps = trsh.get_gaussian_opt_steps(lines)
            if not steps:
                continue
            for keywords in (['MaxOptCycles'], ['SCF'], ['Unconverged']):
                index = trsh.select_gaussian_restart_step(steps, keywords=keywords, is_ts=False)
                if index is None:
                    continue
                end = steps[index + 1]['line'] if index + 1 < len(steps) else len(lines)
                directory = tempfile.mkdtemp(prefix='test_trsh_restart_table_')
                self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
                truncated = os.path.join(directory, 'truncated.out')
                with open(truncated, 'w') as f:
                    f.writelines(lines[:end])
                self.assertEqual(trsh.get_gaussian_restart_xyz(path, keywords=keywords, is_ts=False),
                                 parse_geometry(log_file_path=truncated), f'{name} {keywords}')
        path = os.path.join(ARC_TESTING_PATH, 'trsh', 'gaussian', 'maxsteps.out')
        with open(path, 'r') as f:
            self.assertGreater(len(trsh.get_gaussian_opt_steps(f.readlines())), 1)

    def test_an_unusable_table_of_the_chosen_step_falls_back_to_the_previous_complete_table(self):
        """
        If the orientation table of the chosen step is cut by the end of the log, or has a malformed row, the
        restart geometry is the last complete table before it.
        """
        lines = self.gaussian_log_lines([(0.80, -1.10), (0.70, -1.15), (0.60, None)])
        last_header = max(index for index, line in enumerate(lines) if 'Standard orientation:' in line)
        cut = lines[:last_header + 7]
        malformed = list(lines)
        malformed[last_header + 6] = '      2          1           0        abc    def    ghi\n'
        directory = tempfile.mkdtemp(prefix='test_trsh_restart_fallback_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        for name, content in (('cut', cut), ('malformed', malformed)):
            path = os.path.join(directory, f'{name}.out')
            with open(path, 'w') as f:
                f.writelines(content)
            self.assertEqual(len(trsh.get_gaussian_opt_steps(content)), 3, name)
            xyz = trsh.get_gaussian_restart_xyz(path, keywords=['MaxOptCycles', 'GL9999'], is_ts=False)
            self.assertEqual(xyz['coords'][1], (0.70, 1.40, -0.70), name)

    def test_a_ts_restarts_from_its_last_geometry_only_after_running_out_of_cycles(self):
        """Any other failure of a TS restarts from its input geometry."""
        path = self.write_gaussian_log([(0.80, -1.10), (0.70, -1.15), (0.60, None)])
        xyz = trsh.get_gaussian_restart_xyz(path, keywords=['MaxOptCycles', 'GL9999'], is_ts=True)
        self.assertAlmostEqual(xyz['coords'][1][0], 0.60, places=5)
        for keywords in (['SCF', 'GL502'], ['no_xqc', 'GL508'], ['Unconverged', 'GL9999'],
                         ['InternalCoordinateError', 'GL103'], ['ZMat', 'GL716']):
            self.assertIsNone(trsh.get_gaussian_restart_xyz(path, keywords=keywords, is_ts=True), str(keywords))

    def test_no_restart_step_without_a_converged_step_or_any_step(self):
        """A log whose first SCF failed, or that has no geometry step, restarts from the input geometry."""
        path = self.write_gaussian_log([(0.80, None)])
        self.assertIsNone(trsh.get_gaussian_restart_xyz(path, keywords=['SCF', 'GL502'], is_ts=False))
        self.assertIsNone(trsh.select_gaussian_restart_step([], keywords=['MaxOptCycles'], is_ts=False))
        steps = [{'line': 0, 'energy': None}]
        self.assertIsNone(trsh.select_gaussian_restart_step(steps, keywords=['Unconverged'], is_ts=False))

    def test_the_dropped_tight_criterion_is_reported(self):
        """Dropping opt=tight is logged as a warning that names the consequence for the frequencies."""
        with self.assertLogs('arc', level='WARNING') as captured:
            trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                              {'keywords': ['MaxOptCycles', 'GL9999', 'DispUnconverged'], 'error': 'e'},
                              'opt', 'gaussian', True, 16, 2, 8, [])
        self.assertTrue(any('opt=tight' in message and 'not tight' in message for message in captured.output))

    @staticmethod
    def _maxoptcycles_trsh(ess_trsh_methods, is_ts, fine):
        """One trsh_ess_job() retry for a MaxOptCycles (l9999) Gaussian opt; returns
        (ess_trsh_methods, remedies, couldnt_trsh)."""
        job_status = {'keywords': ['MaxOptCycles', 'GL9999'],
                      'error': 'Maximum optimization cycles reached.'}
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None, job_status,
                                'opt', 'gaussian', fine, 16, 2, 8, ess_trsh_methods, is_ts=is_ts)
        return out[1], get_remedies(out), out[11]

    def test_trsh_ess_job_gaussian_maxoptcycles_ladder_ts_fine_cartesian(self):
        """
        A FINE TS opt (is_ts=True, fine=True) that dead-ends on the l9999 "Optimization stopped"
        MaxOptCycles oscillation must switch to Cartesian coordinates EARLY - after the cheap
        maxcycle bump but before the expensive Hessian/algorithm escalation:
            maxcycle=200 -> cartesian -> recalcfc=5 -> calcall -> all_attempted.
        Cartesian is tried exactly once and is carried through (merged into) the rest of the route.
        """
        history = self._run_gaussian_ladder(['MaxOptCycles', 'GL9999'],
                                            'Maximum optimization cycles reached.',
                                            is_ts=True, fine=True)
        snapshots = [snap for snap, _ in history]
        final_methods = snapshots[-1]
        self.assertIn('cartesian', final_methods,
                      f'cartesian was never tried for the fine TS opt oscillation: {final_methods}')
        self.assertEqual(final_methods.count('cartesian'), 1,
                         f'cartesian must be recorded exactly once: {final_methods}')
        self.assertLess(final_methods.index('opt=(maxcycle=200)'), final_methods.index('cartesian'))
        self.assertLess(final_methods.index('cartesian'), final_methods.index('opt=(recalcfc=5)'))
        ess, remedies, couldnt = self._maxoptcycles_trsh(
            ['int=(Acc2E=14)', 'opt=(maxcycle=200)'], is_ts=True, fine=True)
        self.assertIn('cartesian', ess)
        self.assertFalse(couldnt)
        self.assertEqual(remedies.opt, ('cartesian', 'maxcycle=200'))
        self.assertEqual(remedies.opt_max_cycles, 200)
        self.assertIn('all_attempted', final_methods)
        self.assertTrue(history[-1][1])
        self.assertFalse(any('GDIIS' in m for m in final_methods))

    def test_trsh_ess_job_gaussian_maxoptcycles_cartesian_gated(self):
        """
        The fine-TS-opt Cartesian remedy must NOT leak into the ground-state opt ladder
        (is_ts=False) nor the coarse TS opt ladder (fine=False) - both are unchanged. The
        recalcfc Hessian recompute (not cartesian) must be the second rung in those cases.
        """
        for is_ts, fine, tag in [(False, True, 'ground-state fine opt'),
                                 (True, False, 'coarse TS opt'),
                                 (False, False, 'ground-state coarse opt')]:
            ess, remedies, couldnt = self._maxoptcycles_trsh(
                ['int=(Acc2E=14)', 'opt=(maxcycle=200)'], is_ts=is_ts, fine=fine)
            self.assertNotIn('cartesian', ess, f'cartesian must not fire for a {tag}: {ess}')
            self.assertNotIn('cartesian', remedies.opt,
                             f'cartesian route must not appear for a {tag}: {remedies}')
            self.assertIn('opt=(recalcfc=5)', ess, f'{tag} must escalate to recalcfc: {ess}')

    def _gaussian_trsh(self, keywords, ess_trsh_methods, job_type='opt', method='wb97xd'):
        """One trsh_ess_job() retry of a Gaussian job; returns (ess_trsh_methods, remedies, couldnt_trsh)."""
        out = trsh.trsh_ess_job('lbl', {'method': method, 'basis': 'def2tzvp'}, None,
                                {'keywords': keywords, 'error': 'error'},
                                job_type, 'gaussian', False, 16, 2, 8, list(ess_trsh_methods))
        return out[1], get_remedies(out), out[11]

    def test_trsh_ess_job_gaussian_opt_remedies_survive_later_failures(self):
        """The recorded opt options stay in the remedies of a later failure that adds no opt remedy."""
        methods = list()
        for keywords in (['MaxOptCycles', 'GL9999'], ['MaxOptCycles', 'GL9999'], ['SCF', 'GL502']):
            methods, remedies, couldnt_trsh = self._gaussian_trsh(keywords, methods)
            self.assertFalse(couldnt_trsh)
        self.assertEqual(remedies.opt, ('maxcycle=200', 'recalcfc=5'))
        history = ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(recalcfc=5)']
        for keywords in (['SCF', 'GL502'], ['NoSymm', 'GL202'], ['InaccurateQuadrature', 'GL502']):
            methods, remedies, couldnt_trsh = self._gaussian_trsh(keywords, history)
            self.assertFalse(couldnt_trsh, keywords)
            self.assertEqual(remedies.opt, ('maxcycle=200', 'recalcfc=5'), keywords)
            self.assertEqual([m for m in methods if m.startswith('opt')],
                             ['opt=(maxcycle=200)', 'opt=(recalcfc=5)'], keywords)

    def test_trsh_ess_job_gaussian_persisted_opt_remedies_follow_the_analytic_hessian(self):
        """A method without an analytic Hessian keeps the cycle limit only, and never gets a Hessian option."""
        history = ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(recalcfc=5)']
        _, remedies, _ = self._gaussian_trsh(['SCF', 'GL502'], history, job_type='composite', method='rocbs-qb3')
        self.assertEqual(remedies.opt, ('maxcycle=200',))
        _, remedies, _ = self._gaussian_trsh(['SCF', 'GL502'], ['int=(Acc2E=14)', 'opt=(recalcfc=5)'],
                                             job_type='composite', method='rocbs-qb3')
        self.assertEqual(remedies.opt, ())

    def test_trsh_ess_job_gaussian_persisted_opt_remedies_are_gated_by_job_type(self):
        """A job that does not optimize gains no opt option from the recorded opt remedies."""
        history = ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(recalcfc=5)']
        for job_type in ('sp', 'conf_sp', 'freq', 'irc'):
            _, remedies, _ = self._gaussian_trsh(['SCF', 'GL502'], history, job_type=job_type)
            self.assertEqual(remedies.opt, (), job_type)

    def test_trsh_ess_job_gaussian_persisted_opt_remedies_do_not_revive_an_exhausted_ladder(self):
        """Re-emitting the recorded opt options is not a new remedy."""
        history = ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(recalcfc=5)', 'opt=(calcall)']
        methods, _, couldnt_trsh = self._gaussian_trsh(['MaxOptCycles', 'GL9999'], history)
        self.assertTrue(couldnt_trsh)
        self.assertEqual(methods, history + ['all_attempted'])

    def test_trsh_ess_job_gaussian_persisted_opt_remedies_merge_with_recorded_cartesian(self):
        """A recorded cartesian remedy and a new ladder rung are merged into one set of opt options."""
        for job_type in ('opt', 'optfreq', 'conf_opt', 'composite'):
            for keyword, expected in [('MaxOptCycles', ('cartesian', 'maxcycle=200')),
                                      ('Unconverged', ('cartesian', 'recalcfc=5'))]:
                methods, remedies, _ = self._gaussian_trsh(['InternalCoordinateError', 'GL103'], list(),
                                                           job_type=job_type)
                self.assertEqual(remedies.opt, ('cartesian',), job_type)
                _, remedies, couldnt_trsh = self._gaussian_trsh([keyword, 'GL9999'], methods, job_type=job_type)
                self.assertFalse(couldnt_trsh, (job_type, keyword))
                self.assertEqual(remedies.opt, expected, (job_type, keyword))

    def test_gaussian_remedies_serialize_only_the_fields_that_differ_from_the_defaults(self):
        """The dictionary form carries the software tag and the non-default fields, with tuples as lists."""
        self.assertEqual(trsh.GaussianRemedies().as_dict(), {'software': 'gaussian'})
        remedies = trsh.GaussianRemedies(opt=('recalcfc=5', 'maxcycle=200'), opt_max_cycles=200,
                                         scf=('qc', 'CDIIS', 'NDamp=30'), two_electron_accuracy=14, nosymm=True,
                                         opt_tight=False, xqc_allowed=False, integration_grid='300590',
                                         cc_max_cycles=100, guess='INDO', irc=('LQA',), extra_keywords=('foo=bar',))
        content = remedies.as_dict()
        self.assertEqual(content, {'software': 'gaussian',
                                   'opt': ['maxcycle=200', 'recalcfc=5'],
                                   'opt_max_cycles': 200,
                                   'opt_tight': False,
                                   'scf': ['CDIIS', 'NDamp=30', 'qc'],
                                   'xqc_allowed': False,
                                   'irc': ['LQA'],
                                   'guess': 'INDO',
                                   'two_electron_accuracy': 14,
                                   'integration_grid': '300590',
                                   'cc_max_cycles': 100,
                                   'nosymm': True,
                                   'extra_keywords': ['foo=bar']})
        self.assertEqual(trsh.GaussianRemedies.from_dict(content), remedies)

    def test_gaussian_remedies_survive_a_yaml_round_trip(self):
        """The dictionary form is stored in a restart file and read back as the same remedies."""
        directory = tempfile.mkdtemp(prefix='test_trsh_remedies_')
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        remedies = trsh.GaussianRemedies(opt=('cartesian', 'maxcycle=200'), opt_max_cycles=200,
                                         scf=('qc',), integration_grid='300590', two_electron_accuracy=14)
        path = os.path.join(directory, 'restart.yml')
        save_yaml_file(path, {trsh.REMEDIES_KEY: remedies.as_dict()})
        self.assertEqual(trsh.GaussianRemedies.from_dict(read_yaml_file(path)[trsh.REMEDIES_KEY]), remedies)

    def test_gaussian_remedies_normalize_their_option_groups(self):
        """The option groups are split on commas, stripped, de-duplicated and sorted; the extra keywords keep order."""
        remedies = trsh.GaussianRemedies(opt=['recalcfc=5, cartesian', 'cartesian', ''],
                                         scf=['NoDIIS,CDIIS'], irc=['maxcycle=200', ' LQA '],
                                         extra_keywords=[' int=grid=300590 ', '', 'foo=bar'])
        self.assertEqual(remedies.opt, ('cartesian', 'recalcfc=5'))
        self.assertEqual(remedies.scf, ('CDIIS', 'NoDIIS'))
        self.assertEqual(remedies.irc, ('LQA', 'maxcycle=200'))
        self.assertEqual(remedies.extra_keywords, ('int=grid=300590', 'foo=bar'))
        self.assertEqual(trsh.GaussianRemedies(integration_grid=trsh.GaussianRemedies.from_dict(
            {'software': 'gaussian', 'integration_grid': 300590}).integration_grid).integration_grid, '300590')

    def test_gaussian_remedies_reject_malformed_dictionaries(self):
        """Another software, a missing tag, an unknown key, and a scalar where a list is required are errors."""
        for content in ({'software': 'orca'}, {}, {'opt': ['cartesian']}, {'software': 'gaussian', 'optt': ['x']},
                        {'software': 'gaussian', 'opt': 'cartesian'}, {'software': 'gaussian', 'scf': 5}, None):
            with self.assertRaises(ValueError, msg=str(content)):
                trsh.GaussianRemedies.from_dict(content)

    def test_get_gaussian_history_remedies(self):
        """The grid, the coupled-cluster limit, no_tight and no_xqc are read from the troubleshooting history."""
        self.assertEqual(trsh.get_gaussian_history_remedies([]),
                         {'integration_grid': None, 'cc_max_cycles': None, 'opt_tight': True, 'xqc_allowed': True})
        self.assertEqual(trsh.get_gaussian_history_remedies(
            ['int=grid=300590', 'cc_maxcyc=100', 'cc_maxcyc=200', 'no_tight', 'no_xqc', 'trsh_attempt']),
            {'integration_grid': '300590', 'cc_max_cycles': 200, 'opt_tight': False, 'xqc_allowed': False})
        self.assertEqual(trsh.get_gaussian_history_remedies(None)['cc_max_cycles'], None)
        self.assertIsNone(trsh.get_gaussian_history_remedies(['cc_maxcyc=x'])['cc_max_cycles'])

    def test_a_refused_gaussian_pass_hands_over_no_remedies(self):
        """A failure that no remedy can fix leaves the trsh keyword empty instead of a remedies dictionary."""
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['Syntax'], 'error': 'Syntax error'}, 'opt', 'gaussian', False, 16, 2, 8,
                                [])
        self.assertTrue(out[11])
        self.assertEqual(out[7], '')

    def test_gaussian_remedies_carry_the_history_markers(self):
        """The markers of the history that the adapter renders travel with the remedies of every pass."""
        out = trsh.trsh_ess_job('lbl', {'method': 'wb97xd', 'basis': 'def2tzvp'}, None,
                                {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'}, 'opt', 'gaussian', True,
                                16, 2, 8, ['int=grid=300590', 'no_tight', 'cc_maxcyc=100', 'no_xqc'])
        remedies = get_remedies(out)
        self.assertEqual(remedies.integration_grid, '300590')
        self.assertFalse(remedies.opt_tight)
        self.assertEqual(remedies.cc_max_cycles, 100)
        self.assertFalse(remedies.xqc_allowed)
        self.assertEqual(remedies.two_electron_accuracy, 14)

    def test_a_recorded_opt_remedy_stays_in_the_remedies_of_a_later_scf_pass(self):
        """An opt remedy recorded by an earlier pass is handed over again by a pass that is about something else."""
        status = {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'}
        level = {'method': 'wb97xd', 'basis': 'def2tzvp'}
        out = trsh.trsh_ess_job('lbl', level, None, status, 'opt', 'gaussian', True, 16, 2, 8,
                                ['int=(Acc2E=14)', 'opt=(maxcycle=200)'])
        remedies = get_remedies(out)
        self.assertEqual(remedies.opt, ('maxcycle=200',))
        self.assertEqual(remedies.opt_max_cycles, 200)
        out = trsh.trsh_ess_job('lbl', level, None, status, 'opt', 'gaussian', True, 16, 2, 8,
                                ['int=(Acc2E=14)', 'opt=(maxcycle=200)', 'opt=(recalcfc=5)'])
        self.assertEqual(get_remedies(out).opt, ('maxcycle=200', 'recalcfc=5'))
        out = trsh.trsh_ess_job('lbl', level, None, status, 'freq', 'gaussian', True, 16, 2, 8,
                                ['int=(Acc2E=14)', 'opt=(maxcycle=200)'])
        self.assertEqual(get_remedies(out).opt, ())
        self.assertIsNone(get_remedies(out).opt_max_cycles)

    def test_the_opt_cycle_limit_comes_from_the_opt_remedies_only(self):
        """A maxcycle recorded for an scf or irc group is a remedy of that group and not of the optimization."""
        status = {'keywords': ['SCF', 'GL502'], 'error': 'Unconverged SCF'}
        level = {'method': 'wb97xd', 'basis': 'def2tzvp'}
        out = trsh.trsh_ess_job('lbl', level, None, status, 'opt', 'gaussian', True, 16, 2, 8,
                                ['int=(Acc2E=14)', 'scf=(maxcycle=128)'], is_ts=True)
        remedies = get_remedies(out)
        self.assertIsNone(remedies.opt_max_cycles)
        self.assertIn('maxcycle=128', remedies.scf)
        out = trsh.trsh_ess_job('lbl', level, None, status, 'irc', 'gaussian', True, 16, 2, 8,
                                ['int=(Acc2E=14)', 'irc=(maxcycle=128)'], is_ts=True)
        self.assertIsNone(get_remedies(out).opt_max_cycles)
        self.assertEqual(get_remedies(out).irc, ('maxcycle=128',))

    def test_gaussian_remedies_reject_fields_of_the_wrong_type(self):
        """A scalar of the wrong type in any field is a ValueError, from the constructor and from a dictionary."""
        for name, value in (('nosymm', 'yes'), ('opt_tight', 1), ('xqc_allowed', None), ('opt_max_cycles', 'abc'),
                            ('opt_max_cycles', True), ('two_electron_accuracy', '14'), ('cc_max_cycles', 1.5),
                            ('guess', ['INDO']), ('integration_grid', 300590)):
            with self.assertRaises(ValueError, msg=f'{name}={value!r}'):
                trsh.GaussianRemedies(**{name: value})
        for content in ({'software': 'gaussian', 'nosymm': 'yes'}, {'software': 'gaussian', 'opt_max_cycles': 'abc'},
                        {'software': 'gaussian', 'guess': ['INDO']}, {'software': 'gaussian', 'opt': [1]}):
            with self.assertRaises(ValueError, msg=str(content)):
                trsh.GaussianRemedies.from_dict(content)
        self.assertEqual(trsh.GaussianRemedies.from_dict({'software': 'gaussian', 'integration_grid': 300590})
                         .integration_grid, '300590')

    def test_gaussian_remedies_reject_a_string_for_an_option_group(self):
        """A string is not split into characters: every group and the extra keywords need a list or a tuple."""
        for name in ('opt', 'scf', 'irc', 'extra_keywords'):
            with self.assertRaises(ValueError, msg=name):
                trsh.GaussianRemedies(**{name: 'cartesian'})

    def test_gaussian_remedies_reject_an_opt_cycle_limit_that_disagrees_with_the_opt_options(self):
        """A maxcycle option of opt must equal opt_max_cycles, so a route never holds two cycle limits."""
        for kwargs in ({'opt': ('maxcycle=300',)}, {'opt': ('maxcycle=300',), 'opt_max_cycles': 200},
                       {'opt': ('maxcycle=200', 'maxcycle=300'), 'opt_max_cycles': 200},
                       {'opt': ('maxcycle=abc',), 'opt_max_cycles': 200}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                trsh.GaussianRemedies(**kwargs)
        for option in ('MaxCycle=300', 'MAXCYCLE=300', 'maxcycle=+200', 'maxcycle=2_00', 'maxcycle=0200',
                       'maxcycle=20.0', 'MaxCycle=-1'):
            with self.assertRaises(ValueError, msg=option):
                trsh.GaussianRemedies(opt=(option,), opt_max_cycles=200)
        remedies = trsh.GaussianRemedies(opt=('maxcycle=300', 'recalcfc=5'), opt_max_cycles=300)
        self.assertEqual(remedies.opt_max_cycles, 300)
        self.assertEqual(trsh.GaussianRemedies(opt=('MaxCycle=300',), opt_max_cycles=300).opt_max_cycles, 300)
        self.assertEqual(trsh.GaussianRemedies(opt_max_cycles=300).opt, ())
        with self.assertRaises(ValueError):
            trsh.GaussianRemedies.from_dict({'software': 'gaussian', 'opt': ['maxcycle=300']})

    def test_prioritize_opt_methods(self):
        """Only the most aggressive Hessian directive is kept, and the other parameters are untouched."""
        self.assertEqual(trsh.prioritize_opt_methods(['maxcycle=200', 'recalcfc=5', 'calcall', 'calcfc']),
                         ['maxcycle=200', 'calcall'])
        self.assertEqual(trsh.prioritize_opt_methods(['maxcycle=200', 'recalcfc=5', 'calcfc', 'cartesian']),
                         ['maxcycle=200', 'recalcfc=5', 'cartesian'])
        self.assertEqual(trsh.prioritize_opt_methods(['calcfc', 'maxcycle=200']), ['calcfc', 'maxcycle=200'])
        self.assertEqual(trsh.prioritize_opt_methods(['maxcycle=200', 'recalcfc=5', 'calcall', 'calcfc', 'cartesian'],
                                                     analytic_hessian=False),
                         ['maxcycle=200', 'cartesian'])
        self.assertEqual(trsh.prioritize_opt_methods(['recalcfc=5', 'readfc', 'ts'], analytic_hessian=False),
                         ['readfc', 'ts'])
        self.assertEqual(trsh.prioritize_opt_methods(['recalcfc=5'], analytic_hessian=False), [])


class TestGaussianCartesianTrshRoute(unittest.TestCase):
    """The Gaussian input written after troubleshooting carries opt=cartesian exactly when troubleshooting added it."""

    @classmethod
    def setUpClass(cls):
        """Create a scratch project directory."""
        cls.project_directory = tempfile.mkdtemp(prefix='test_GaussianCartesianTrshRoute_')
        cls.addClassCleanup(shutil.rmtree, cls.project_directory, ignore_errors=True)

    def troubleshoot_and_write_route(self, name: str, keywords: list[str], ess_trsh_methods: list[str],
                                     job_type: str = 'opt') -> tuple[list, list, bool, str, str]:
        """
        Troubleshoot a failed Gaussian job of the given type and write the input for its rerun.

        Args:
            name (str): A unique name for the job directory.
            keywords (list[str]): The error keywords of the failed job.
            ess_trsh_methods (list[str]): The troubleshooting methods used so far.
            job_type (str, optional): The job type of the failed job.

        Returns:
            tuple[list, trsh.GaussianRemedies, bool, str, str]: The troubleshooting methods after this round, the
                remedies, whether troubleshooting failed, the route line of the written input, and the
                troubleshooting log text.
        """
        method = 'cbs-qb3' if job_type == 'composite' else 'wb97xd'
        basis = None if job_type == 'composite' else 'def2-TZVP'
        level_dict = {'method': method, 'basis': basis} if basis else {'method': method}
        with self.assertLogs('arc', level='INFO') as captured:
            get_logger().info('troubleshooting log start')
            result = trsh.trsh_ess_job(label='ethanol', level_of_theory=level_dict,
                                       server='server1', job_status={'keywords': keywords}, job_type=job_type,
                                       software='gaussian', fine=False, memory_gb=16, num_heavy_atoms=3, cpu_cores=8,
                                       ess_trsh_methods=ess_trsh_methods)
        ess_trsh_methods, trsh_keyword, couldnt_trsh = result[1], result[7], result[11]
        remedies = get_remedies(result)
        species = ARCSpecies(label='ethanol', smiles='CCO')
        rotor_index = None
        if job_type == 'scan':
            species.determine_rotors()
            rotor_index = 0
        job = GaussianAdapter(execution_type='incore',
                              job_type=job_type,
                              level=Level(method=method, basis=basis),
                              ess_trsh_methods=ess_trsh_methods,
                              args={'keyword': {}, 'block': {}, 'trsh': trsh_keyword},
                              project='test',
                              project_directory=os.path.join(self.project_directory, name),
                              species=[species],
                              rotor_index=rotor_index,
                              testing=True,
                              )
        job.write_input_file()
        with open(os.path.join(job.local_path, 'input.gjf'), 'r') as f:
            route = next(line for line in f if line.startswith('#'))
        return ess_trsh_methods, remedies, couldnt_trsh, route, '\n'.join(captured.output)

    def troubleshoot_and_write(self, name: str, keywords: list[str], ess_trsh_methods: list[str]) -> tuple[list, list[str]]:
        """
        Troubleshoot a failed Gaussian opt job and return the opt options of the route the adapter writes for the rerun.

        Args:
            name (str): A unique name for the job directory.
            keywords (list[str]): The error keywords of the failed job.
            ess_trsh_methods (list[str]): The troubleshooting methods used so far.

        Returns:
            tuple[list, list[str]]: The troubleshooting methods after this round, and the options of ``opt=(...)``.
        """
        ess_trsh_methods, _, _, route, _ = self.troubleshoot_and_write_route(name, keywords, ess_trsh_methods)
        return ess_trsh_methods, opt_options(route)

    def test_cartesian_added_after_earlier_opt_methods_reaches_the_route(self):
        """An internal coordinate error after maxcycle=200 and RFO gives a route with cartesian and both options."""
        methods, options = self.troubleshoot_and_write('first', ['InternalCoordinateError'],
                                                       ['opt=(maxcycle=200)', 'opt=(RFO)'])
        self.assertIn('cartesian', methods)
        for option in ['cartesian', 'maxcycle=200', 'rfo']:
            self.assertIn(option, options)

    def test_cartesian_kept_when_a_later_opt_method_is_added(self):
        """A MaxOptCycles round after cartesian was added keeps cartesian next to the new recalcfc=5 option."""
        methods, options = self.troubleshoot_and_write('later', ['MaxOptCycles'],
                                                       ['cartesian', 'opt=(maxcycle=200)', 'opt=(RFO)'])
        self.assertIn('opt=(recalcfc=5)', methods)
        self.assertIn('cartesian', options)
        self.assertIn('recalcfc=5', options)

    def test_no_cartesian_without_an_internal_coordinate_error(self):
        """Opt troubleshooting that never added cartesian does not write it."""
        for name, ess_trsh_methods in [('none', []), ('maxcycle', ['opt=(maxcycle=200)']),
                                       ('rfo', ['opt=(maxcycle=200)', 'opt=(RFO)'])]:
            methods, options = self.troubleshoot_and_write(name, ['MaxOptCycles'], list(ess_trsh_methods))
            self.assertNotIn('cartesian', methods)
            self.assertNotIn('cartesian', options)

    def test_cartesian_kept_for_every_optimising_job_type(self):
        """A MaxOptCycles round after cartesian was added keeps cartesian in the route and the log of each optimising job type."""
        for job_type in ['conf_opt', 'optfreq', 'composite']:
            with self.subTest(job_type=job_type):
                methods, remedies, _, route, log = self.troubleshoot_and_write_route(
                    f'kept_{job_type}', ['MaxOptCycles'],
                    ['cartesian', 'opt=(maxcycle=200)', 'int=(Acc2E=14)'], job_type=job_type)
                self.assertIn('opt=(recalcfc=5)', methods)
                self.assertIn('cartesian', opt_options(route), msg=route)
                self.assertIn('recalcfc=5', opt_options(route), msg=route)
                self.assertIn('using opt=cartesian', log)

    def test_scan_never_gets_cartesian_after_a_maxcycle_round(self):
        """A scan that fails in l103 after a MaxOptCycles round keeps modredundant and gets no cartesian."""
        methods, remedies, _, route, log = self.troubleshoot_and_write_route(
            'scan_after_maxcycle', ['InternalCoordinateError'], ['opt=(maxcycle=200)'], job_type='scan')
        options = opt_options(route)
        self.assertIn('maxcycle=200', options, msg=route)
        self.assertEqual(sorted(options), ['calcfc', 'maxcycle=200', 'maxstep=5', 'modredundant', 'noeigentest'],
                         msg=route)
        self.assertFalse(any('cartesian' in option.lower() for option in remedies.opt), msg=remedies)
        self.assertNotIn('cartesian', methods)
        self.assertNotIn('opt=cartesian', log)

    def test_opt_scf_failure_keeps_an_earlier_maxcycle(self):
        """An opt job that fails on SCF after a MaxOptCycles round keeps maxcycle=200 in its route."""
        methods, _, _, route, _ = self.troubleshoot_and_write_route(
            'opt_scf_after_maxcycle', ['SCF'], ['opt=(maxcycle=200)'], job_type='opt')
        self.assertIn('scf=(qc)', methods)
        self.assertIn('maxcycle=200', opt_options(route), msg=route)

    def test_non_optimising_job_types_get_no_opt_keyword_after_an_scf_round(self):
        """A freq or sp job that fails on SCF after a MaxOptCycles round is not given an opt keyword."""
        for job_type in ['freq', 'sp']:
            with self.subTest(job_type=job_type):
                methods, remedies, _, route, _ = self.troubleshoot_and_write_route(
                    f'no_opt_{job_type}', ['SCF'], ['opt=(maxcycle=200)'], job_type=job_type)
                self.assertIn('scf=(qc)', methods)
                self.assertEqual(remedies.opt, (), msg=remedies)
                self.assertNotIn('opt=', route.lower(), msg=route)

    def test_opt_keyword_job_types(self):
        """Earlier opt remedies are appended only for job types whose route carries an opt keyword."""
        self.assertEqual(set(trsh.GAUSSIAN_OPT_JOB_TYPES), {'opt', 'conf_opt', 'optfreq', 'composite', 'scan'})

    def test_scan_internal_coordinate_error_adds_no_cartesian(self):
        """A scan whose first failure is an internal coordinate error is not given cartesian."""
        methods, remedies, _, route, log = self.troubleshoot_and_write_route(
            'scan_first', ['InternalCoordinateError'], [], job_type='scan')
        self.assertFalse(any('cartesian' in option.lower() for option in remedies.opt), msg=remedies)
        self.assertNotIn('cartesian', methods)
        self.assertIn('modredundant', opt_options(route), msg=route)
        self.assertNotIn('cartesian', opt_options(route), msg=route)
        self.assertNotIn('opt=cartesian', log)

    def test_scan_with_a_recorded_cartesian_gets_no_cartesian(self):
        """A scan whose recorded methods already hold cartesian (e.g., from an older restart) neither writes nor logs it."""
        methods, remedies, _, route, log = self.troubleshoot_and_write_route(
            'scan_recorded', ['MaxOptCycles'], ['cartesian', 'opt=(maxcycle=200)'], job_type='scan')
        self.assertIn('opt=(recalcfc=5)', methods)
        self.assertFalse(any('cartesian' in option.lower() for option in remedies.opt), msg=remedies)
        self.assertIn('modredundant', opt_options(route), msg=route)
        self.assertNotIn('cartesian', opt_options(route), msg=route)
        self.assertNotIn('opt=cartesian', log)

    def test_cartesian_job_types(self):
        """Only the optimising job types the Gaussian adapter writes a plain opt keyword for get cartesian."""
        self.assertEqual(set(trsh.GAUSSIAN_CARTESIAN_JOB_TYPES), {'opt', 'conf_opt', 'optfreq', 'composite'})


def opt_options(route: str) -> list[str]:
    """
    Get the options of the ``opt=(...)`` keyword of a Gaussian route line.

    Args:
        route (str): The route line.

    Returns:
        list[str]: The lowercased options.
    """
    options = re.search(r'opt=\(([^)]*)\)', route).group(1)
    return [option.strip().lower() for option in options.split(',')]


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
