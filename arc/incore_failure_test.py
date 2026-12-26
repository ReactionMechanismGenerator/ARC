#!/usr/bin/env python3
# encoding: utf-8

"""
Tests of what ARC does with a failed incore job, and with a good one in the same setup.

The real Scheduler runs from its constructor through its main loop. Only program launches,
time.sleep(), and the job-ledger location are replaced while it runs.
A failure is recorded, and no part of its result is accepted. The troubleshooting is the default one.

The outputs are:

- xTB: real logs from ``arc/testing``, whole or cut. The line of an optimization that ran out of cycles is the one that
  xTB 6.3.3 prints; ``TestRealPrograms`` checks it. ``XTB_CRASH`` ends where xTB does if it aborts at the start.
  ``XTB_OPT_FAR`` starts 4 kJ/mol above its minimum. ``XTB_LOW`` is a second conformer of ``XTB_OPT``, which starts
  26 kJ/mol higher and ends 26 kJ/mol lower. ``XTB_WATER_SPECTRUM`` is the file that xTB 6.3.3 writes beside its log
  for ``--hess --gfn2`` of ``WATER``. ``XTB_ENDED_WELL`` is the WARNING and the ERROR that ARC logs if xTB ends well.
- TorchANI: the real ``arc/testing/tani_output.yml`` for an optimization. No real frequency output is known, so that one
  has the keys, the key order and the block style that ``run_vibrational_analysis()`` of ``tani_script.py`` gives, which
  are the vibrations only. ``TestTorchANIFrequencies`` lets the script itself write the file, from a Hessian of ASE's EMT.
- Open Babel: a real output of ``ob_script.py`` for water, and the zero energy it gives for a molecule for which the
  force field has no parameters, e.g., H2.
"""

import contextlib
import importlib
import io
import logging
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.constraints import FixInternals
from ase.optimize import BFGS
from ase.optimize.sciopt import Converged, OptimizerConvergenceError, SciPyFminBFGS, SciPyFminCG
from ase.vibrations import Vibrations

import arc.scheduler_resubmission_test as queue_probe
from arc.common import ARC_PATH, ARC_TESTING_PATH, almost_equal_coords, read_yaml_file, save_yaml_file
from arc.common_test import bent_hcn
from arc.constants import E_h_kJmol
from arc.exceptions import ConverterError
from arc.job.adapters.scripts import ase_script
from arc.job.factory import job_factory
from arc.level import Level
from arc.output import write_output_yml
from arc.parser import parser
from arc.parser.parser import parse_e_elect, parse_geometry
from arc.processor import process_arc_project
from arc.scheduler import Scheduler
from arc.species.converter import str_to_xyz
from arc.species.species import ARCSpecies
from arc.statmech.arkane import ArkaneAdapter


REAL_SLEEP = time.sleep
SCRIPTS_PATH = os.path.join(ARC_PATH, 'arc', 'job', 'adapters', 'scripts')


def read(*path):
    """The text of a file in ``arc/testing``."""
    with open(os.path.join(ARC_TESTING_PATH, *path)) as f:
        return f.read()


def through(text, mark, count=1, more=0):
    """The start of a text, through the line that holds the ``count``-th ``mark`` and ``more`` lines after it."""
    lines = text.splitlines(True)
    index = [i for i, line in enumerate(lines) if mark in line][count - 1]
    return ''.join(lines[:index + 1 + more])


XTB_OPT = read('statmech', 'iC3H7_xtb', 'opt_a1596', 'output.out')
XTB_OPT_FAR = read('opt', 'xtb_opt_1.out')
XTB_FREQ = read('statmech', 'iC3H7_xtb', 'freq_a1597', 'output.out')
XTB_SP = read('sp', 'NCC_xTB.out')
XTB_SCAN, XTB_SCAN_LOG = read('rotor_scans', 'xtb_1', 'output.out'), read('rotor_scans', 'xtb_1', 'xtbscan.log')
XTB_CRASH = through(XTB_OPT, ' Reference  ')
XTB_FAILED_TO_CONVERGE = '*** FAILED TO CONVERGE GEOMETRY OPTIMIZATION IN 200 ITERATIONS ***'
XTB_LIMIT = XTB_OPT.replace('*** GEOMETRY OPTIMIZATION CONVERGED AFTER 1 ITERATIONS ***', XTB_FAILED_TO_CONVERGE)
XTB_LOW = XTB_OPT.replace('-9.907945791540', '-9.917945791540').replace('-9.907945791528', '-9.897945791528') \
    .replace('    1.2977    0.1650', '    1.2987    0.1650')

ANI_OPT = read('tani_output.yml')
ANI_GEOMETRY = ANI_OPT[:ANI_OPT.index('sp:')]
ANI_LOW = ANI_OPT.replace('0.7654381025760159', '0.7664381025760159').replace('-807559.', '-807585.')
ANI_FREQS = [1650.0, 3800.0, 3900.0]
ANI_ERROR = 'error: file not found\n'


def ani_freq(freqs):
    """A TorchANI frequency output of water."""
    return 'force_constants:\n' + '- 1.0\n' * len(freqs) + 'freqs:\n' + ''.join(f'- {freq}\n' for freq in freqs) \
        + 'hessian:\n' + '- - 0.1\n' + '  - 0.1\n' * 8 + ('- - 0.1\n' + '  - 0.1\n' * 8) * 8 \
        + 'modes:\n' + ('- - - 0.1\n    - 0.1\n    - 0.1\n' + '  - - 0.1\n    - 0.1\n    - 0.1\n' * 2) * len(freqs) \
        + 'reduced_masses:\n' + '- 1.0\n' * len(freqs) + 'schema_version: 3\nxyz:\n' \
        + '  coords:\n  - - 0.0\n    - 0.0\n    - 0.0\n' \
        + '  - - 0.76\n    - 0.59\n    - 0.0\n  - - -0.76\n    - 0.59\n    - 0.0\n' \
        + '  isotopes:\n  - 16\n  - 1\n  - 1\n  symbols:\n  - O\n  - H\n  - H\n'


def xtb_optfreq(xyz, freqs, linear=None):
    """
    The lines that ARC reads from an xTB output, written for the tests in the form and order of a run of xTB 6.3.3
    with ``--ohess`` that ends normally. For a linear molecule it ends so only if its symmetry search is skipped.
    ``linear`` is what the thermo table says about the shape, ``None`` for a log without that line.
    """
    stated = '' if linear is None else f'          :  linear?{str(linear).lower():>34}      :\n'
    atoms = ''.join(f'{x:10.4f}{y:10.4f}{z:10.4f} {symbol}' + '   0' * 12 + '\n'
                    for symbol, (x, y, z) in zip(xyz['symbols'], xyz['coords']))
    return '     |                           x T B                           |\n' \
        + '   *** GEOMETRY OPTIMIZATION CONVERGED AFTER 7 ITERATIONS ***\n\n final structure:\n================\n\n' \
        + f'  xtb     12242610123D\nxtb: 6.3.3\n{len(xyz["symbols"]):3}  2  0     0  0            999 V2000\n{atoms}' \
        + '  1  2  1  0  0  0  0\n  2  3  3  0  0  0  0\nM  END\n$$$$\n' \
        + '         :: total energy              -5.504066218618 Eh    ::\n' \
        + ''.join('eigval :     ' + ''.join(f'{freq:9.2f}' for freq in freqs[i:i + 6]) + '\n'
                  for i in range(0, len(freqs), 6)) \
        + stated + '\n * finished run on written fixture\n'


XTB_WATER_SPECTRUM = '$vibrational spectrum\n' \
    '#  mode     symmetry     wave number   IR intensity    selection rules\n' \
    '#                         cm**(-1)        (amu)          IR     RAMAN\n' \
    + ''.join(f'     {mode}                      {zero}         0.00000        -       - \n'
              for mode, zero in enumerate(['-0.00'] * 3 + [' 0.00'] * 3, 1)) \
    + '     7        a           1570.52         0.46217       YES     YES\n' \
    '     8        a           3610.71         0.20507       YES     YES\n' \
    '     9        a           3616.27         0.14280       YES     YES\n$end\n'

OB_GEOMETRY = 'opt_xyz: |-\n  O         -0.00159        0.00358        0.00039\n' \
              '  H          0.76312        0.59868        0.00749\n  H         -0.76154        0.59774        0.09212\n'
OB_SP = 'sp: 2.59572201312893e-06\n'
OB_OPT = OB_GEOMETRY + OB_SP
WATER = str_to_xyz('O 0.0 0.0 0.0\nH 0.76 0.59 0.0\nH -0.76 0.59 0.0')

GOOD = {'xtb': {'opt': XTB_OPT, 'conf_opt': XTB_OPT, 'conf_sp': XTB_SP, 'freq': XTB_FREQ, 'sp': XTB_SP, 'directed_scan': XTB_SP,
                'scan': XTB_SCAN},
        'torchani': {'opt': ANI_OPT, 'conf_opt': ANI_OPT, 'freq': ani_freq(ANI_FREQS),
                     'sp': ANI_OPT[len(ANI_GEOMETRY):], 'directed_scan': ANI_OPT},
        'openbabel': {'opt': OB_OPT, 'conf_opt': OB_OPT, 'sp': OB_SP, 'directed_scan': OB_OPT}}
JOB_TYPES = ('conf_opt', 'conf_sp', 'opt', 'fine', 'freq', 'sp', 'rotors', 'orbitals', 'onedmin', 'irc', 'bde')
METHODS = {'xtb': 'gfn2', 'torchani': 'ani2x', 'openbabel': 'mmff94s'}

IC3H7 = ('C[CH]C', parse_geometry(os.path.join(ARC_TESTING_PATH, 'statmech', 'iC3H7_xtb', 'opt_a1596', 'output.out')))
ACROLEIN = ('C=CC=O', parse_geometry(os.path.join(ARC_TESTING_PATH, 'opt', 'xtb_opt_1.out')))
DIOXANE = ('C1COCCO1', parse_geometry(os.path.join(ARC_TESTING_PATH, 'tani_output.yml')))
ETHYLAMINE = ('CCN', str_to_xyz("""C 1.08469107 -0.44181025 -0.01051992
                                   C -0.09780501 0.55155421 0.10884527
                                   N -1.38539257 -0.18395562 0.20574003
                                   H 1.13583093 -1.11787610 0.87740954
                                   H 0.99169395 -1.07434243 -0.92668202
                                   H 2.05028863 0.11532499 -0.07441075
                                   H 0.03405352 1.18664132 1.01771788
                                   H -0.11690721 1.22700816 -0.78044927
                                   H -2.17055451 0.49682278 0.23098873
                                   H -1.52589881 -0.75936706 -0.64863947"""))
ETHANOL = ('CCO', str_to_xyz('\n'.join(XTB_SCAN_LOG.splitlines()[2:11]).upper()))
SPECIES = {'xtb': IC3H7, 'torchani': DIOXANE, 'openbabel': ('O', str_to_xyz(OB_GEOMETRY.split('|-\n')[1]))}

XTB_ENDED_WELL = ["[]", "['normal termination of xtb']"]
XTB_FAILURE = 'ERROR conda.cli.main_run:execute(142): `conda run bash input.sh` failed. (See above for error)'
XTB_ENDED_BADLY = ["[]", f"['{XTB_FAILURE}']"]


class _Killed(BaseException):
    """ARC is killed: no ARC handler catches this."""


class _RunLimit(BaseException):
    """ARC started more programs, or made more passes of its main loop, than any run here needs."""


class _ProbeTestCase(unittest.TestCase):
    """A real Scheduler with one species, whose programs write the outputs that a test plans."""

    MAX_STARTS, MAX_PASSES = 12, 20

    def setUp(self):
        self.root = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.project_directory = os.path.join(self.root, 'project')
        self.outputs, self.exit_code, self.kill_in = dict(), 0, None
        for patcher in (patch('arc.job.adapter.local_arc_path', self.root), patch('time.sleep', new=self.sleep)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def sleep(self, seconds):
        """Do not wait, and count the passes of the main loop. A short sleep polls a child process, and is real."""
        if seconds < 1:
            REAL_SLEEP(seconds)
        elif sys._getframe(1).f_code.co_name == 'schedule_jobs':
            self.passes += 1
            if self.passes > self.MAX_PASSES:
                raise _RunLimit('main loop')

    def start_program(self, folder, file_name):
        """
        Stand in for one program: write the planned output, or the good one if none was planned.

        Returns:
            bool: Whether the program ended well.
        """
        name = os.path.basename(folder)
        job_type = next(job_type for job_type in ('conf_opt', 'conf_sp', 'opt', 'freq', 'directed_scan', 'scan', 'sp')
                        if name.startswith(job_type))
        self.started.append(name)
        if len(self.started) > self.MAX_STARTS:
            raise _RunLimit('programs')
        good = GOOD[self.software][job_type]
        output = self.outputs.get(name, self.outputs.get((job_type, self.started_of(job_type)),
                                                         self.outputs.get(job_type, good)))
        if output is not None:
            with open(os.path.join(folder, file_name), 'w') as f:
                f.write(output)
        if self.kill_in == job_type:
            raise _Killed
        return output == good

    def started_of(self, job_type):
        """The number of programs started for a job type."""
        return len([name for name in self.started if name.startswith(job_type)])

    def run_shell(self, command, executable=None, return_exit_status=False):
        """Stand in for the shell that starts xTB."""
        ended_well = self.start_program(folder=command[0][len('cd '):], file_name='output.out')
        result = ([], ['normal termination of xtb' if ended_well or not self.exit_code else XTB_FAILURE])
        return (*result, 0 if ended_well else self.exit_code) if return_exit_status else result

    def run_script(self, python, script, flag, folder):
        """Stand in for the process that runs the TorchANI or the Open Babel script."""
        self.assertTrue(os.path.isfile(os.path.join(folder, 'input.yml')))
        ended_well = self.start_program(folder=folder, file_name='output.yml')
        return SimpleNamespace(returncode=0 if ended_well else self.exit_code, stdout='', stderr='')

    def run_arc(self, software, kinds, species=None, expect=None, level=None, outputs=None, exit_code=0, real=False,
                trsh_ess_jobs=True, extra_species=(), restart=None, conformer_sp_level=None, **species_args):
        """
        Construct a Scheduler, which runs the main loop to its end.

        Args:
            software (str): The program of every job.
            kinds (tuple): The job types to run. With ``'conf_opt'`` the species has two conformers.
            species (tuple, optional): The SMILES and the optimized geometry of the species.
            expect (type, optional): The exception that ends the run.
            level (Level, optional): The level of every job.
            outputs (dict, optional): What a program writes, ``None`` for no file. Keys are job names (conformers), job
                                      types, or a job type and the number of the start. Other programs end well.
            exit_code (int, optional): The exit code of a program that does not write the good output.
            real (bool, optional): Whether to start the real program.
        """
        self.software, self.outputs, self.exit_code = software, outputs or dict(), exit_code
        self.started, self.passes = list(), 0
        smiles, self.good_geometry = species or SPECIES[software]
        xyz = [self.scaled(1.2 if species_args.get('is_ts') else 1.02),
               self.scaled(0.8 if species_args.get('is_ts') else 0.98)] if 'conf_opt' in kinds else self.scaled(1.02)
        self.level = level or Level(method=METHODS[software], software=software)
        self.species = ARCSpecies(label='spc', smiles=smiles, xyz=xyz, **species_args)
        if restart:
            restored = [ARCSpecies(species_dict=entry) for entry in restart['species']]
            self.species = next(spc for spc in restored if spc.label == 'spc')
            extra_species = [spc for spc in restored if spc.label != 'spc']
        self.scheduler = Scheduler.__new__(Scheduler)
        with self.record(expect), contextlib.nullcontext() if real else self.stand_ins():
            self.scheduler.__init__(project='probe', ess_settings={software: ['local']}, species_list=[self.species, *extra_species],
                                    composite_method=None, conformer_opt_level=self.level, conformer_sp_level=conformer_sp_level, opt_level=self.level,
                                    freq_level=self.level, sp_level=self.level, scan_level=self.level,
                                    ts_guess_level=self.level, orbitals_level=self.level,
                                    project_directory=self.project_directory, restart_dict=restart or dict(),
                                    trsh_ess_jobs=trsh_ess_jobs,
                                    job_types={job_type: job_type in kinds for job_type in JOB_TYPES},
                                    dont_gen_confs=['spc'] if 'conf_opt' in kinds else None)
        self.output = self.scheduler.output['spc']

    @contextlib.contextmanager
    def stand_ins(self):
        """Replace the calls that start the programs."""
        with patch('arc.job.adapters.xtb_adapter.execute_command', new=self.run_shell), \
                patch('arc.job.adapters.torch_ani.run_in_conda_env', new=self.run_script), \
                patch('arc.job.adapters.obabel.subprocess',
                      new=SimpleNamespace(run=lambda command: self.run_script(*command))):
            yield

    @contextlib.contextmanager
    def record(self, expect=None):
        """Keep the log, and where the expected exception ends ARC. ``None`` if no exception is expected."""
        self.stopped_by, self.stopped_in = None, None
        with self.assertLogs('arc', level='INFO') as logged:
            try:
                yield
            except (expect or ()) as e:
                self.stopped_by = str(e)
                self.stopped_in = [frame.name for frame in traceback.extract_tb(e.__traceback__)]
        self.assertEqual(self.stopped_in is None, expect is None)
        self.log_records = logged.records
        self.log = [record.getMessage() for record in logged.records]
        self.complaints = [record.getMessage() for record in logged.records if record.levelno >= logging.WARNING]

    def scaled(self, factor):
        """A geometry that is not the good one, so that each can be told apart."""
        coords = tuple(tuple(factor * x for x in atom) for atom in self.good_geometry['coords'])
        return dict(self.good_geometry, coords=coords)

    def new_project(self):
        """Start over with an empty project folder and job ledger."""
        shutil.rmtree(self.root)
        os.mkdir(self.root)

    def report(self):
        """The entry of the species (or TS) in the output.yml that ends an ARC run, without the point group program."""
        with patch('arc.output.execute_command', new=lambda **kwargs: ([], [])):
            write_output_yml(project='probe', project_directory=self.project_directory, reactions=[],
                             species_dict=self.scheduler.species_dict, output_dict=self.scheduler.output,
                             opt_level=self.level, freq_level=self.level, sp_level=self.level)
        document = read_yaml_file(os.path.join(self.project_directory, 'output', 'output.yml'))
        return (document['species'] + document['transition_states'])[-1]

    def assert_goes_on(self, complaints=()):
        """
        ARC reports the species as converged, with nothing in its entry.

        Args:
            complaints (tuple, optional): A part of each WARNING and ERROR message in the log, in order.
        """
        self.assertIs(self.output['convergence'], True)
        self.assertEqual((self.output['warnings'], self.output['errors']), ('', ''))
        self.assertTrue(any('All jobs for species spc successfully converged.' in message for message in self.log))
        self.assertIs(self.report()['converged'], True)
        self.assertEqual(len(self.complaints), len(complaints), self.complaints)
        for message, part in zip(self.complaints, complaints):
            self.assertIn(part, message)

    def assert_failed(self, error):
        """ARC reports the species as not converged: an ERROR line, an error in its entry, and output.yml."""
        self.assertIsNone(self.output['convergence'])
        self.assertIn(error, self.output['errors'])
        self.assertTrue(any('Species spc did not converge. Job type status is' in line for line in self.complaints))
        self.assertIs(self.report()['converged'], False)

    def assert_bad(self):
        """A failed result has an errored job and a species error, even if a different conformer succeeds."""
        jobs = [job for group in self.scheduler.job_dict['spc'].values() for job in group.values()]
        self.assertTrue(any(job.job_status[1]['status'] == 'errored' for job in jobs))
        self.assertTrue(self.output['errors'])
        self.assertEqual(self.scheduler.running_jobs, {})

    def assert_stops(self, software, kinds, output, exception, where, **kwargs):
        """ARC ends with an exception that is raised in, or right below, a function."""
        self.new_project()
        job_type = 'conf_opt_1' if 'conf_opt' in kinds else kinds[0]
        self.run_arc(software, kinds, outputs={job_type: output}, expect=exception, **kwargs)
        self.assertIn(where, self.stopped_in[-3:])

    def assert_geometry(self, xyz, expected):
        """Two geometries are the same."""
        self.assertTrue(almost_equal_coords(xyz, expected))


class TestControls(_ProbeTestCase):
    """A program that ends well is read, in the same setup."""

    def test_single_jobs(self):
        """The result is the one in the output, and the species converges."""
        for software, complaints in (('xtb', XTB_ENDED_WELL), ('torchani', ()), ('openbabel', ())):
            with self.subTest(software=software, kind='opt'):
                self.new_project()
                self.run_arc(software, ('opt',))
                self.assert_goes_on(complaints)
                self.assert_geometry(self.species.final_xyz, self.good_geometry)
                self.assertFalse(almost_equal_coords(self.species.initial_xyz, self.good_geometry))
                self.assertAlmostEqual(self.species.e_elect, {'xtb': -9.907945791540 * E_h_kJmol,
                                                              'torchani': -807559.3016080834,
                                                              'openbabel': 2.59572201312893e-06}[software], 5)
        for software, species, count in (('xtb', IC3H7, 24), ('torchani', ('O', WATER), 3)):
            with self.subTest(software=software, kind='freq'):
                self.new_project()
                self.run_arc(software, ('freq',), species=species)
                self.assert_goes_on(XTB_ENDED_WELL if software == 'xtb' else ())
                self.assertEqual(len(self.species.freqs), count)
        for software, species, energy in (('xtb', ETHYLAMINE, -10.752192838993 * E_h_kJmol),
                                          ('torchani', DIOXANE, -807559.3016080834),
                                          ('openbabel', ('O', WATER), 2.59572201312893e-06)):
            with self.subTest(software=software, kind='sp'):
                self.new_project()
                self.run_arc(software, ('sp',), species=species)
                self.assert_goes_on(XTB_ENDED_WELL if software == 'xtb' else ())
                self.assertAlmostEqual(self.species.e_elect, energy, 5)

    def test_the_lower_of_two_conformers_is_used(self):
        """Both conformers end well, and the lower one, number 1, is optimized further."""
        for software, low in (('xtb', XTB_LOW), ('torchani', ANI_LOW)):
            with self.subTest(software=software):
                self.new_project()
                self.run_arc(software, ('conf_opt', 'opt'), outputs={'conf_opt_1': low}, exit_code=0)
                self.assert_goes_on(XTB_ENDED_WELL * 3 if software == 'xtb' else ())
                self.assertEqual(self.species.most_stable_conformer, 1)
                self.assertEqual(self.started, ['conf_opt_0', 'conf_opt_1', 'opt_a3'])


class TestFailureCaller(_ProbeTestCase):
    """Default failures terminate and retain their errors across explicit reruns and restart."""

    def run_failure(self, software, kind, repeat=None):
        """Fail beside a healthy species, optionally fail again with or without an intervening restart."""
        species = ('O', WATER) if kind == 'freq' and software == 'torchani' else SPECIES[software]
        output = XTB_CRASH if software == 'xtb' else ANI_ERROR
        healthy = ARCSpecies(label='healthy', smiles=species[0], xyz=species[1])
        start_program = self.start_program

        def start(folder, file_name):
            saved = self.outputs
            if 'healthy' in folder.split(os.sep):
                self.outputs = {}
            try:
                return start_program(folder, file_name)
            finally:
                self.outputs = saved

        with patch.object(self, 'start_program', new=start):
            self.run_arc(software, (kind,), species=species, outputs={kind: output}, extra_species=[healthy])
            self.assertEqual(len(self.started), 2)
            self.assertIsNone(self.output['convergence'])
            self.assertIs(self.scheduler.output['healthy']['convergence'], True)
            if repeat:
                self.kill_in = kind if repeat == 'restart' else None
                with self.record(_Killed if self.kill_in else None), self.stand_ins():
                    self.scheduler.run_job(label='spc', xyz=self.species.get_xyz(), level_of_theory=self.level,
                                           job_type=kind, job_adapter=software)
                    self.scheduler.schedule_jobs()
                self.assertEqual(len(self.started), 3)
                if repeat == 'restart':
                    restart = read_yaml_file(self.scheduler.restart_path)
                    self.assertIn('spc', restart['output'])
                    self.assertIsNone(restart['output']['spc']['convergence'])
                    self.kill_in = None
                    self.run_arc(software, (kind,), species=species, outputs={kind: output}, restart=restart)
                    self.assertEqual(len(self.started), 1)
                    self.assertIs(self.scheduler.output['healthy']['convergence'], True)
        self.assertIsNone(self.output['convergence'])
        self.assertEqual(self.scheduler.running_jobs, {})

    def test_default_frequency_failure_records_an_error(self):
        """A failed frequency job is not repeated without end, and its species has an error, also after a restart."""
        for software in ('xtb', 'torchani'):
            for repeat in (None, 'rerun', 'restart'):
                with self.subTest(software=software, repeat=repeat):
                    self.new_project()
                    self.run_failure(software, 'freq', repeat=repeat)
                    self.assertIn('Could not troubleshoot freq for spc!', self.output['errors'])

    def test_opt_and_sp_repeated_failure(self):
        for software in ('xtb', 'torchani', 'openbabel'):
            for kind in ('opt', 'sp'):
                for repeat in (None, 'rerun', 'restart'):
                    with self.subTest(software=software, kind=kind, repeat=repeat):
                        self.new_project()
                        self.run_failure(software, kind, repeat=repeat)
                        self.assert_bad()


class TestTorchANI(_ProbeTestCase):
    """Failed torchani results are rejected before downstream parsing."""

    def test_no_output_fails_the_job(self):
        """Missing or empty output fails this job without stopping ARC."""
        for kinds in (('opt',), ('conf_opt', 'opt'), ('sp',), ('freq',)):
            with self.subTest(kinds=kinds):
                self.new_project()
                key = 'conf_opt_1' if kinds[0] == 'conf_opt' else kinds[0]
                self.run_arc('torchani', kinds, outputs={key: None})
                self.assert_bad()

    def test_an_empty_output_fails_the_job(self):
        """Missing or empty output fails this job without stopping ARC."""
        for kinds in (('opt',), ('conf_opt', 'opt'), ('sp',), ('freq',)):
            with self.subTest(kinds=kinds):
                self.new_project()
                key = 'conf_opt_1' if kinds[0] == 'conf_opt' else kinds[0]
                self.run_arc('torchani', kinds, outputs={key: ''})
                self.assert_bad()

    def test_an_optimization_with_an_error_or_no_result_fails_the_job(self):
        """Explicit errors and missing optimized geometry fail this job."""
        for output in (ANI_ERROR, 'opt_xyz: null\n'):
            self.new_project()
            self.run_arc('torchani', ('opt',), outputs={'opt': output})
            self.assert_bad()

    def test_a_cut_geometry_fails_the_job(self):
        """A geometry cut in coordinates or symbols fails this job."""
        for lines in (20, 80):
            for kinds in (('opt',), ('conf_opt', 'opt')):
                self.new_project()
                self.run_arc('torchani', kinds, outputs={kinds[0]: ''.join(ANI_OPT.splitlines(True)[:lines])})
                self.assert_bad()

    def test_a_ts_whose_optimization_failed_keeps_its_guess(self):
        """A failed TS optimization leaves the guess as it was, and the guess does not become the optimized geometry."""
        self.run_arc('torchani', ('opt',), outputs={'opt': ANI_ERROR}, species=('', WATER), is_ts=True, multiplicity=1, charge=0)
        self.assert_bad()
        self.assertIsNone(self.species.final_xyz)
        self.assertEqual(len(self.species.ts_guesses), 1)
        self.assert_geometry(self.species.ts_guesses[0].get_xyz(), self.scaled(1.02))
        self.assert_geometry(self.species.get_xyz(), self.scaled(1.02))

    def test_an_optimization_that_ran_out_of_steps(self):
        """The script reports step exhaustion, and the adapter rejects it even with exit code zero."""
        self.run_arc('torchani', ('opt',), outputs={'opt': ANI_OPT + 'error: Optimization did not converge\n'}, exit_code=0)
        self.assert_bad()

    def test_an_optimization_killed_before_its_energy(self):
        """Invalid output must produce a failed job and a species error."""
        self.run_arc('torchani', ('opt',), outputs={'opt': ANI_GEOMETRY})
        self.assert_bad()

    def test_an_output_cut_in_the_energy(self):
        """A truncated energy must not be read as a complete energy."""
        for kind, output in (('opt', ANI_GEOMETRY + 'sp: -8075'), ('sp', 'sp: -8075')):
            self.new_project()
            self.run_arc('torchani', (kind,), outputs={kind: output})
            self.assert_bad()

    def test_a_single_point_with_an_error(self):
        """Invalid output must produce a failed job and a species error."""
        self.run_arc('torchani', ('sp',), outputs={'sp': ANI_ERROR})
        self.assert_bad()

    def test_a_lost_conformer(self):
        """A failed lower conformer is recorded and excluded from selection."""
        for output in (ANI_ERROR, ANI_LOW[:ANI_LOW.index('sp:')]):
            self.new_project()
            self.run_arc('torchani', ('conf_opt', 'opt'), outputs={'conf_opt_1': output})
            self.assert_bad()
            self.assertEqual(self.species.most_stable_conformer, 0)
            self.assertIsNone(self.species.conformer_energies[1])

    def test_a_frequency_job_with_an_error_fails(self):
        """The species is reported as not converged."""
        self.run_arc('torchani', ('freq',), species=('O', WATER), outputs={'freq': ANI_ERROR})
        self.assert_failed('Could not troubleshoot freq for spc!')
    def test_a_frequency_output_that_is_cut(self):
        """Truncated or unsuccessfully written frequencies are rejected."""
        for mark in ('- 1650.0', '- 3900.0', 'hessian:', 'modes:', 'reduced_masses:', 'schema_version:', 'xyz:', '- 0.59',
                     'symbols:', '- O'):
            with self.subTest(mark=mark):
                self.new_project()
                self.run_arc('torchani', ('freq',), species=('O', WATER),
                             outputs={'freq': through(ani_freq(ANI_FREQS), mark)})
                self.assert_bad()

    def test_a_frequency_output_without_a_key_that_arc_reads(self):
        """The modes, their convention and their geometry are read later, so a file without one of them is refused."""
        whole = ani_freq(ANI_FREQS)
        for key, end in (('modes:', 'reduced_masses:'), ('schema_version:', 'xyz:'), ('xyz:', None)):
            with self.subTest(key=key):
                self.new_project()
                output = whole[:whole.index(key)] + (whole[whole.index(end):] if end else '')
                self.run_arc('torchani', ('freq',), species=('O', WATER), outputs={'freq': output})
                self.assert_bad()
                self.assertTrue(any('Incomplete frequency output' in line for line in self.complaints))

    def test_a_non_finite_kept_frequency_is_an_error(self):
        """A kept frequency that is not finite fails with an explicit diagnostic; no value is guessed."""
        self.run_arc('torchani', ('freq',), outputs={'freq': ani_freq(['.nan'] + ANI_FREQS[1:])},
                     species=('O', WATER), exit_code=0)
        self.assert_bad()

        self.assertTrue(any('nan' in line for line in self.log))

    def test_translations_and_rotations_are_refused(self):
        """A list of all ``3n`` values, as the script wrote before schema version 3, is not a list of vibrations."""
        for zero_modes in ([.1, .2, .3, 1.1, 2.3, 3.4], ['.nan', '.nan', '.nan', 1.1, 2.3, 3.4]):
            with self.subTest(zero_modes=zero_modes):
                self.new_project()
                self.run_arc('torchani', ('freq',), species=('O', WATER), exit_code=0,
                             outputs={'freq': ani_freq(zero_modes + ANI_FREQS)})
                self.assert_bad()
                self.assertTrue(any('Incomplete frequencies' in line for line in self.complaints))

    def test_frequencies_that_are_not_a_flat_list_are_refused(self):
        """Three rows of two values are not three frequencies."""
        output = ani_freq(ANI_FREQS).replace('- 1650.0', '- [1650.0, 1.0]').replace('- 3800.0', '- [3800.0, 1.0]') \
            .replace('- 3900.0', '- [3900.0, 1.0]')
        self.run_arc('torchani', ('freq',), species=('O', WATER), outputs={'freq': output}, exit_code=0)
        self.assert_bad()
        self.assertTrue(any('Incomplete frequencies' in line for line in self.complaints), self.complaints)

    def test_a_frequency_output_with_an_empty_key(self):
        """There is one normal mode for each frequency, and a finite position for each atom."""
        whole = ani_freq(ANI_FREQS)
        modes = whole[whole.index('modes:'):whole.index('reduced_masses:')]
        coords = whole[whole.index('  coords:'):whole.index('  isotopes:')]
        for name, old, new in (('null modes', modes, 'modes: null\n'), ('no modes', modes, 'modes: []\n'),
                               ('a lost mode', modes, 'modes:\n' + modes[len('modes:\n'):len(modes) - len(modes) // 3]),
                               ('no coordinates', coords, ''), ('null coordinates', coords, '  coords: null\n'),
                               ('a lost atom', coords, through(coords, '- 0.59', more=1)),
                               ('a position that is not finite', '- 0.76', '- .nan')):
            with self.subTest(name=name):
                self.new_project()
                output = whole.replace(old, new, 1)
                self.assertNotEqual(output, whole)
                self.run_arc('torchani', ('freq',), species=('O', WATER), outputs={'freq': output}, exit_code=0)
                self.assert_bad()
                self.assertTrue(any('Incomplete frequency output' in line for line in self.complaints), self.complaints)

    def test_non_finite_kept_frequencies_are_counted(self):
        """The error line gives the number of kept frequencies that are not finite."""
        for freqs, count in ((['.nan'] + ANI_FREQS[1:], 1), (ANI_FREQS[:1] + ['.nan', '.inf'], 2)):
            with self.subTest(count=count):
                self.new_project()
                self.run_arc('torchani', ('freq',), species=('O', WATER), outputs={'freq': ani_freq(freqs)}, exit_code=0)
                self.assert_bad()
                error = f'{count} of 3 kept frequencies are not finite (nan or inf)'
                self.assertTrue(any(record.levelno == logging.ERROR and record.getMessage().endswith(f'failed: {error}')
                                    for record in self.log_records))

    def test_an_optfreq_job_checks_the_kept_frequencies(self):
        """An optfreq output, which also has a geometry and an energy, gets the same check."""
        for freqs, status, error in ((ANI_FREQS, 'done', ''),
                                     (['.nan'] + ANI_FREQS[1:], 'errored',
                                      '1 of 3 kept frequencies are not finite (nan or inf)')):
            with self.subTest(status=status):
                self.new_project()
                self.run_arc('torchani', ('freq',), species=('O', WATER), exit_code=0)
                output = ani_freq(freqs)
                self.outputs = {'opt': output + 'opt_xyz:' + output.split('xyz:')[1] + 'sp: -200000.0\n'}
                with self.record(), self.stand_ins():
                    self.scheduler.run_job(label='spc', xyz=self.species.get_xyz(), level_of_theory=self.level,
                                           job_type='optfreq', job_adapter='torchani')
                job = next(iter(self.scheduler.job_dict['spc']['optfreq'].values()))
                self.assertEqual((job.job_status[1]['status'], job.job_status[1]['error']), (status, error))
                self.assertEqual(job.freqs, ANI_FREQS if status == 'done' else None)


class _Tensor(np.ndarray):
    """An array with the methods of a tensor that the TorchANI writers call."""

    def cpu(self):
        return self

    def detach(self):
        return self

    def numpy(self):
        return np.asarray(self)


def torchani_analysis(masses, hessian, mode_type='MDN'):
    """The arithmetic of ``torchani.utils.vibrational_analysis()`` (TorchANI 2.2.4) in NumPy: all ``3n`` values.
    The variable ``hartree`` is in Joule."""
    assert mode_type == 'MDN'
    inv_sqrt_mass = np.repeat(1 / np.sqrt(np.asarray(masses)[0]), 3)
    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(hessian)[0] * inv_sqrt_mass[:, None] * inv_sqrt_mass)
    hartree = 27.211386024367243 * 1.6021766208e-19
    with np.errstate(invalid='ignore'):
        freqs = np.sqrt(eigenvalues * hartree / 1.660539040e-27) / 1e-10 / 299792458.0 / 100 / (2 * np.pi)
    modes = eigenvectors.T * inv_sqrt_mass
    norms = 1 / np.linalg.norm(modes, axis=1)
    return [array.view(_Tensor) for array in (freqs, (modes * norms[:, None]).reshape(len(freqs), -1, 3),
                                              eigenvalues * hartree * 1e18 * norms ** 2, norms ** 2)]


class LinearCO2(Calculator):
    """
    CO2 (in the order O, C, O) with an exactly linear minimum, and the force constants of ``harmonic_co2()``.

    The potential is harmonic in the bonds. In the angle it is ``5 * (1 + cos(angle))`` eV, which is smooth at 180 degrees.
    """

    implemented_properties = ['energy', 'forces']

    def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        arms = self.atoms.positions[[0, 2]] - self.atoms.positions[1]
        lengths = np.linalg.norm(arms, axis=1, keepdims=True)
        units, stretches, constants = arms / lengths, lengths - 1.16, np.array([[100], [90]])
        cosine = units[0] @ units[1]
        gradient = constants * stretches * units + 5 * (units[::-1] - cosine * units) / lengths
        self.results = {'energy': (constants * stretches ** 2).sum() / 2 + 5 * (1 + cosine),
                        'forces': np.array([-gradient[0], gradient.sum(axis=0), -gradient[1]])}


class TestTorchANIFrequencies(_ProbeTestCase):
    """
    The two scripts that write TorchANI frequencies, with a Hessian of ASE's EMT in place of the one of TorchANI.

    The scripts and the Scheduler are the real ones. ``torch`` cannot be imported here, so a tensor is an array.
    ``HARTREE`` is in eV, with the value that TorchANI uses.
    """

    HARTREE = 27.211386024367243

    def relax(self, symbols, coords, calculator=None, fmax=1e-6):
        """A stationary geometry of a calculator (default: EMT), and its Hessian in eV/A^2 by finite differences."""
        atoms = Atoms(symbols, coords)
        atoms.calc = calculator or EMT()
        BFGS(atoms, logfile=None).run(fmax=fmax, steps=500)
        self.assertLess(np.abs(atoms.get_forces()).max(), fmax)
        vibrations = Vibrations(atoms, name=os.path.join(self.root, 'emt'), nfree=4)
        vibrations.run()
        hessian = vibrations.get_vibrations().get_hessian_2d()
        vibrations.clean()
        return {'symbols': tuple(symbols), 'isotopes': (None,) * len(symbols),
                'coords': tuple(map(tuple, atoms.get_positions().tolist()))}, hessian

    @staticmethod
    def flip(hessian, indices):
        """The Hessian with the sign of some of its eigenvalues, in ascending order, changed."""
        values, vectors = np.linalg.eigh(hessian)
        values[indices] *= -1
        return vectors * values @ vectors.T

    @staticmethod
    def rebuild_forces(xyz, hessian):
        """
        The forces on the atoms, from a Hessian that turns with the molecule.

        The Hessian times a rotation about an axis is the cross product of the axis and the gradient.

        Args:
            xyz (dict): The geometry of the Hessian.
            hessian (np.ndarray): The Hessian in eV/A^2.

        Returns:
            np.ndarray: The forces in eV/A.
        """
        axes = np.eye(3)[:, None]
        turned = (np.cross(axes, np.array(xyz['coords'])).reshape(3, -1) @ hessian).reshape(3, -1, 3)
        return -np.cross(turned, axes).sum(axis=0) / 2

    @contextlib.contextmanager
    def torchani_stand_in(self, xyz, hessian, forces=None):
        """
        Give the two scripts a Hessian and forces in the place of the ones of TorchANI.

        Args:
            xyz (dict): The geometry of the Hessian.
            hessian (np.ndarray): The Hessian in eV/A^2.
            forces (np.ndarray, optional): The forces in eV/A. The default is zero, as at a stationary point.

        Yields:
            module: ``tani_script``, which can be imported only here.
        """
        masses = Atoms(xyz['symbols']).get_masses()
        gradient = -(np.zeros((len(masses), 3)) if forces is None else forces)[None] / self.HARTREE
        torch = MagicMock()
        torch.autograd.grad = lambda *args, **kwargs: (gradient.view(_Tensor),)
        torchani = MagicMock()
        torchani.utils = SimpleNamespace(get_atomic_masses=lambda species: masses[None].view(_Tensor),
                                         hessian=lambda coords, **kwargs: (hessian[None] / self.HARTREE).view(_Tensor),
                                         vibrational_analysis=torchani_analysis)
        with patch.dict(sys.modules, {'torch': torch, 'torchani': torchani, 'torchani.ase': torchani.ase}), \
                patch.object(sys, 'path', [SCRIPTS_PATH] + sys.path):
            yield importlib.import_module('tani_script')

    def run_main(self, script, xyz, fmax=0.001, calculator='torchani'):
        """Run a script on the input file of a frequency job, as ARC does. Returns the content of its output file."""
        save_yaml_file(os.path.join(self.root, 'input.yml'),
                       {'job_type': 'freq', 'xyz': xyz, 'model': 'ani2x', 'device': 'cpu', 'fmax': fmax,
                        'settings': {'calculator': calculator, 'fmax': fmax}})
        with patch.object(sys, 'argv', ['script', '--yml_path', self.root]), contextlib.chdir(self.root):
            script.main()
        return read_yaml_file(os.path.join(self.root, 'output.yml'))

    def write_both(self, xyz, hessian, forces=None):
        """
        Let each script compute and write the frequencies of a Hessian. See ``torchani_stand_in()`` for the arguments.
        The atoms have no calculator, so the fallback of ``ase_script`` to a Hessian by ASE cannot give a result.

        Returns:
            dict[str, str]: The text of the output file of each script.
        """
        texts, atoms = dict(), Atoms(xyz['symbols'], xyz['coords'])
        with self.torchani_stand_in(xyz, hessian, forces) as tani_script:
            results = {'tani_script': tani_script.run_vibrational_analysis(xyz=xyz, device='cpu', model=MagicMock()),
                       'ase_script': dict(ase_script.run_vibrational_analysis(atoms, {'calculator': 'torchani'}), xyz=xyz)}
        for name, content in results.items():
            if 'error' not in content:
                np.testing.assert_allclose(np.array(content['hessian']), hessian[None] / self.HARTREE)
            path = os.path.join(self.root, f'{name}.yml')
            save_yaml_file(path, content)
            with open(path) as f:
                texts[name] = f.read()
        return texts

    def run_freq(self, smiles, xyz, output, **species_args):
        """Run a frequency job that writes the output, in a new project."""
        self.new_project()
        self.run_arc('torchani', ('freq',), species=(smiles, xyz), outputs={'freq': output}, exit_code=0, **species_args)

    def test_only_vibrations_reach_the_species(self):
        """
        The file has ``3n - 6`` frequencies for a nonlinear molecule and ``3n - 5`` for a linear one.

        EMT bends CO2, so linear CO2 is a saddle point of it. The signs of the two bending eigenvalues are changed.
        """
        for smiles, symbols, coords, count, bends in (
                ('O', 'OHH', WATER['coords'], 3, []),
                ('O=C=O', 'OCO', ((0, 0, -1.16), (0, 0, 0), (0, 0, 1.16)), 4, [0, 1])):
            xyz, hessian = self.relax(symbols, coords)
            hessian = self.flip(hessian, bends)
            masses = Atoms(symbols).get_masses()
            expected = np.asarray(torchani_analysis(masses[None], hessian[None] / self.HARTREE)[0])[-count:]
            for script, output in self.write_both(xyz, hessian).items():
                with self.subTest(symbols=symbols, script=script):
                    self.run_freq(smiles, xyz, output)
                    self.assertEqual(len(self.species.freqs), count)
                    self.assert_goes_on()
                    np.testing.assert_allclose(self.species.freqs, expected, rtol=1e-7)

    @staticmethod
    def harmonic_co2(angle):
        """
        CO2 bent to an angle, as the minimum of a potential that is harmonic in the two bonds and the angle.

        The Hessian at the minimum is ``B^T F B``, with ``B`` the derivatives of the two bond lengths and the angle by
        the positions. The frequencies come from the eigenvalues of ``G F`` (Wilson), which needs no external modes.
        The force constants ``F`` are in eV/A^2 for the bonds and in eV/rad^2 for the angle.

        Args:
            angle (float): The angle in degrees.

        Returns:
            tuple[dict, np.ndarray, np.ndarray]: The geometry, the Hessian in eV/A^2, and the frequencies in cm^-1.
        """
        length, tilt = 1.16, np.radians(180 - angle) / 2
        sin, cos = np.sin(tilt), np.cos(tilt)
        bonds, turns = np.array([[-cos, sin, 0], [cos, sin, 0]]), np.array([[-sin, -cos, 0], [sin, -cos, 0]]) / length
        b_matrix = np.array([[bonds[0], -bonds[0], np.zeros(3)], [np.zeros(3), -bonds[1], bonds[1]],
                             [turns[0], -turns.sum(axis=0), turns[1]]]).reshape(3, 9)
        force_constants = np.array([100, 90, 5])
        g_matrix = b_matrix / np.repeat(Atoms('OCO').get_masses(), 3) @ b_matrix.T
        freqs = 521.4709 * np.sqrt(np.sort(np.linalg.eigvals(g_matrix * force_constants).real))
        coords = (tuple((length * bonds[0]).tolist()), (0.0, 0.0, 0.0), tuple((length * bonds[1]).tolist()))
        return {'symbols': ('O', 'C', 'O'), 'isotopes': (16, 12, 16), 'coords': coords}, \
            b_matrix.T * force_constants @ b_matrix, freqs

    def assert_vibrations(self, xyz, hessian, expected):
        """Both scripts write the expected frequencies of a CO2 geometry, and the species gets them."""
        for script, output in self.write_both(xyz, hessian).items():
            with self.subTest(script=script):
                path = os.path.join(self.root, 'co2.yml')
                with open(path, 'w') as f:
                    f.write(output)
                freqs = read_yaml_file(path)['freqs']
                self.assertEqual(len(freqs), len(expected), freqs)
                np.testing.assert_allclose(freqs, expected, atol=0.01)
                self.run_freq('O=C=O', xyz, output)
                self.assertEqual(self.species.freqs, freqs)
                self.assert_goes_on()

    def test_a_bent_molecule_has_three_vibrations(self):
        """A triatomic with a minimum at 170 degrees has 3 vibrations, in the file and in the species."""
        self.assert_vibrations(*self.harmonic_co2(170))

    def test_a_linear_molecule_that_was_relaxed_from_a_bend_keeps_both_bends(self):
        """
        An optimization ends near the line, not on it: there are 4 vibrations, and the bend is there twice.
        The second one meets its looser criterion at its start, 0.25 degrees off the line.
        """
        bend, *stretches = self.harmonic_co2(180)[2]
        for start_angle, fmax, low, high in ((178, 0.001, 179.9, 180), (179.75, 0.05, 179.74, 179.76)):
            with self.subTest(start_angle=start_angle):
                start = self.harmonic_co2(start_angle)[0]
                xyz, hessian = self.relax(start['symbols'], start['coords'], calculator=LinearCO2(), fmax=fmax)
                angle = Atoms(xyz['symbols'], xyz['coords']).get_angle(0, 1, 2)
                self.assertLess(angle, high)
                self.assertGreater(angle, low)
                self.assert_vibrations(xyz, hessian, [bend, bend, *stretches])

    def test_the_fallback_checks_the_forces(self):
        """If TorchANI raises, a Hessian by ASE is analyzed only at a stationary point, whatever is constrained."""
        def analyze(xyz, calculator='torchani', atoms_calculator=None, constraint=None):
            atoms = Atoms(xyz['symbols'], xyz['coords'], calculator=atoms_calculator, constraint=constraint)
            with patch.dict(sys.modules, {'torch': None}), contextlib.chdir(self.root):
                return ase_script.run_vibrational_analysis(atoms, {'calculator': calculator})

        water = Atoms(WATER['symbols'], WATER['coords'])
        frozen = FixInternals(bonds=[[water.get_distance(0, i), [0, i]] for i in (1, 2)],
                              angles_deg=[[water.get_angle(1, 0, 2), [1, 0, 2]]])
        for constraint in (None, frozen):
            with self.subTest(constrained=constraint is not None):
                results = analyze(WATER, atoms_calculator=EMT(), constraint=constraint)
                self.assertEqual(list(results), ['error'])
                for part in ('not a stationary point', '0.05 eV/A', 'Optimize it at this level first'):
                    self.assertIn(part, results['error'])
        with self.subTest('no forces'):
            results = analyze(WATER)
            self.assertEqual(list(results), ['error'])
            self.assertIn('forces are not available', results['error'])
        with self.subTest('a stationary point'):
            xyz, hessian = self.relax('OHH', WATER['coords'])
            results = analyze(xyz, atoms_calculator=EMT())
            expected = np.asarray(torchani_analysis(Atoms('OHH').get_masses()[None], hessian[None] / self.HARTREE)[0])[-3:]
            np.testing.assert_allclose(results['freqs'], expected, atol=0.01)
        with self.subTest('another calculator'):
            self.assertEqual(len(analyze(WATER, calculator='emt', atoms_calculator=EMT())['freqs']), 3)

    def test_an_imaginary_mode_is_kept(self):
        """
        The imaginary mode of a saddle point has a negative frequency: right for a TS, wrong for a stable species.

        The saddle point is water, with the sign of the smallest of its three vibrational eigenvalues changed.
        """
        xyz, hessian = self.relax('OHH', WATER['coords'])
        hessian = self.flip(hessian, [-3])
        for script, output in self.write_both(xyz, hessian).items():
            with self.subTest(script=script):
                self.run_freq('', xyz, output, is_ts=True, multiplicity=1, charge=0)
                self.assertIs(self.output['job_types']['freq'], True)
                self.assertTrue(np.isfinite(self.species.freqs).all())
                self.assertEqual(len([freq for freq in self.species.freqs if freq < 0]), 1)
                job = next(iter(self.scheduler.job_dict['spc']['freq'].values()))
                data = read_yaml_file(job.local_path_to_output_file)
                self.assertEqual([len(data[key]) for key in ('freqs', 'modes', 'force_constants', 'reduced_masses')], [3] * 4)
                self.assertLess(data['force_constants'][0], 0)
                self.run_freq('O', xyz, output, trsh_ess_jobs=False)
                self.assertIs(self.output['job_types']['freq'], False)
                self.assertIn('1 imaginary freq for stable species', self.output['warnings'])

    def test_the_rebuilt_forces(self):
        """The forces that ``rebuild_forces()`` gives are the ones of the calculator at a geometry that is not stationary."""
        atoms = Atoms('OHH', WATER['coords'])
        atoms.calc = EMT()
        vibrations = Vibrations(atoms, name=os.path.join(self.root, 'emt'), nfree=4)
        vibrations.run()
        self.assertGreater(np.abs(atoms.get_forces()).max(), 1)
        np.testing.assert_allclose(self.rebuild_forces(WATER, vibrations.get_vibrations().get_hessian_2d()),
                                   atoms.get_forces(), atol=1e-3)

    def test_a_geometry_that_is_not_stationary_has_a_named_error(self):
        """
        The frequency job fails, for a TS too, and its error says what is wrong with the geometry and what to do.

        The Hessian is one that TorchANI gave for an ethanol geometry that is not relaxed.
        """
        data = read_yaml_file(os.path.join(ARC_TESTING_PATH, 'freq', 'output.yml'))
        hessian = np.array(data['hessian'][0]) * self.HARTREE
        forces = self.rebuild_forces(data['xyz'], hessian)
        for script, output in self.write_both(data['xyz'], hessian, forces).items():
            for smiles, species_args in (('CCO', dict()), ('', dict(is_ts=True, multiplicity=1, charge=0))):
                with self.subTest(script=script, **species_args):
                    self.run_freq(smiles, data['xyz'], output, **species_args)
                    self.assertIs(self.output['job_types']['freq'], False)
                    self.assertIsNone(self.species.freqs)
                    job = next(iter(self.scheduler.job_dict['spc']['freq'].values()))
                    self.assertEqual(job.job_status[1]['status'], 'errored')
                    for part in ('not a stationary point', '0.621 eV/A', '0.05 eV/A', 'Optimize it at this level first'):
                        self.assertIn(part, job.job_status[1]['error'])
                        self.assertTrue(any(part in line for line in self.complaints), self.complaints)

    def test_the_limit_of_the_force(self):
        """A geometry just under the limit passes, one just over it does not, and neither does a force that is not finite."""
        xyz, hessian = self.relax('OHH', WATER['coords'])
        for force, passes in ((0.049, True), (0.051, False), (float('nan'), False)):
            forces = np.zeros((3, 3))
            forces[1] = [0, 0.6 * force, 0.8 * force]
            for script, output in self.write_both(xyz, hessian, forces).items():
                with self.subTest(force=force, script=script):
                    self.assertIs('not a stationary point' in output, not passes)
                    self.assertIs('freqs:' in output, passes)

    def test_the_limit_of_the_force_follows_the_job(self):
        """The ``fmax`` of the job is the limit if it is larger than the default one, and the error names the limit."""
        xyz, hessian = self.relax('OHH', WATER['coords'])
        for force, fmax, limit in ((0.08, 0.1, None), (0.08, 0.01, '0.05 eV/A'), (0.12, 0.1, '0.1 eV/A')):
            forces = np.zeros((3, 3))
            forces[1] = [0, 0.6 * force, 0.8 * force]
            with self.torchani_stand_in(xyz, hessian, forces) as tani_script:
                for script in (tani_script, ase_script):
                    with self.subTest(force=force, fmax=fmax, script=script.__name__):
                        results = self.run_main(script, xyz, fmax=fmax)
                        self.assertEqual(len(results.get('freqs', [])), 0 if limit else 3, results.get('error'))
                        if limit:
                            self.assertIn(f'{force:.3f} eV/A, and the limit is {limit}', results['error'])

    def test_another_calculator_gets_a_warning_of_its_forces(self):
        """The frequencies of EMT are never refused. One warning gives the force and the limit, or "not checked"."""
        relaxed = self.relax('OHH', WATER['coords'])[0]
        force = np.linalg.norm(Atoms('OHH', WATER['coords'], calculator=EMT()).get_forces(), axis=1).max()
        for name, xyz, parts in (('not relaxed', WATER, ('not a stationary point', f'{force:.3f} eV/A', '0.05 eV/A')),
                                 ('relaxed', relaxed, ()), ('no forces', relaxed, ('not checked', 'no such property'))):
            with self.subTest(name), patch.object(Atoms, 'get_forces', side_effect=ValueError('no such property')) \
                    if name == 'no forces' else contextlib.nullcontext():
                results = self.run_main(ase_script, xyz, calculator='emt')
                self.assertNotIn('error', results)
                self.assertEqual(len(results['freqs']), 3)
                self.assertEqual(len(results.get('warnings', [])), 1 if parts else 0, results.get('warnings'))
                for part in parts:
                    self.assertIn(part, results['warnings'][0])


class TestRestartOfAFinishedProject(_ProbeTestCase):
    """
    A restart of a project that finished before the frequency files held the vibrations only.

    The Scheduler and the processor are the real ones. The Arkane run is replaced.
    """

    KINDS = ('opt', 'freq', 'sp')
    ZERO_MODES = [.1, .2, .3, 1.1, 2.3, 3.4]
    OLD_ASE = [136.0, 138.4, 142.4, 236.5, 2384.8, 3700.0]
    REOPENED = 'spc is not taken as converged any more'
    AMMONIA = str_to_xyz('N 0 0 .1\nH .94 0 -.27\nH -.47 .81 -.27\nH -.47 -.81 -.27')

    def finish(self, species=('O', WATER), freqs=None):
        """
        Run a project to its end. No sp job starts: the optimization has the same level and gives the energy.

        Returns:
            dict: The content of its restart file.
        """
        geometry = species[1]
        freq = ani_freq(ANI_FREQS)
        if freqs is not None:
            size, atoms = len(freqs), len(geometry['symbols'])
            content = {'freqs': freqs, 'modes': [[[.1] * 3] * atoms] * size, 'schema_version': 3, 'xyz': geometry}
            path = os.path.join(self.root, 'freq.yml')
            save_yaml_file(path, content)
            with open(path) as f:
                freq = f.read()
        path = os.path.join(self.root, 'opt.yml')
        save_yaml_file(path, {'opt_xyz': geometry, 'sp': -200000.0})
        with open(path) as f:
            self.planned = {'opt': f.read(), 'freq': freq, 'sp': 'sp: -200000.0\n'}
        self.run_arc('torchani', self.KINDS, species=species, outputs=self.planned)
        self.assert_goes_on()
        self.assertEqual([name.split('_')[0] for name in self.started], ['opt', 'freq'])
        self.process()
        saved = read_yaml_file(self.scheduler.restart_path)
        saved['species'][0]['e0'] = self.species.e0
        return saved

    def age(self, saved, freqs, **keys):
        """Give a finished project the frequencies, the file (with these keys too) and the E0 of an old one."""
        saved['species'][0].update(freqs=freqs, e0=-123.0)
        content = read_yaml_file(saved['output']['spc']['paths']['freq'])
        save_yaml_file(saved['output']['spc']['paths']['freq'], dict(content, freqs=freqs, schema_version=2, **keys))

    def finish_given_geometry(self, kinds=('freq', 'sp'), species=('O', WATER)):
        """Run a new project with no optimization to its end. Returns the content of its restart file."""
        self.new_project()
        self.planned = {'freq': ani_freq(ANI_FREQS), 'sp': 'sp: -200000.0\n'}
        self.run_arc('torchani', kinds, species=species, outputs=self.planned)
        self.assert_started(*kinds)
        self.assertIs(self.output['convergence'], True)
        return read_yaml_file(self.scheduler.restart_path)

    @staticmethod
    def forget(saved, *kinds):
        """Take the results of job types out of a restart file."""
        for kind in kinds:
            saved['output']['spc']['paths'][kind], saved['output']['spc']['job_types'][kind] = '', False
        if 'freq' in kinds:
            del saved['species'][0]['freqs']

    def add_scanned_rotor(self, saved):
        """Put a rotor with a good scan into a restart file."""
        rotor = {'pivots': [1, 2], 'torsion': [1, 0, 2, 1], 'scan': [2, 1, 3, 2], 'top': [3],
                 'success': True, 'invalidation_reason': '', 'scan_path': self.output['paths']['sp']}
        saved['species'][0].update(rotors_dict={0: rotor}, number_of_rotors=1)

    def assert_started(self, *kinds):
        """The types of the jobs that started, in order."""
        self.assertEqual([name.split('_')[0] for name in self.started], list(kinds))

    def restart(self, saved, kinds=KINDS):
        self.run_arc('torchani', kinds, species=('O', WATER), outputs=self.planned, restart=saved)

    def process(self):
        """
        Run the processor. The stand-in for Arkane gives as E0 the sum of the frequencies in the file it is told to use,
        and like Arkane, it has no output if that file has no frequencies.
        """
        def run_arkane(statmech_dir):
            with open(os.path.join(statmech_dir, 'species', 'spc.py')) as f:
                freq_path = re.search(r"frequencies = Log\('(.*)'\)", f.read()).group(1)
            freqs = read_yaml_file(freq_path).get('freqs')
            if freqs is None:
                return False
            with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
                f.write(f"conformer(label='spc', E0=({sum(freqs)}, 'kJ/mol'))")
            return True

        with patch('arc.statmech.arkane.run_arkane', new=run_arkane), \
                patch('arc.statmech.arkane.execute_command', new=lambda **kwargs: ([], [])):
            process_arc_project(thermo_adapter='arkane', kinetics_adapter='arkane', project='probe',
                                project_directory=self.project_directory, species_dict=self.scheduler.species_dict,
                                reactions=[], output_dict=self.scheduler.output, sp_level=self.level,
                                compute_rates=False, compare_to_rmg=False)

    def assert_nothing_ran(self, freqs, complaints=()):
        self.assertEqual(self.started, [])
        self.assert_goes_on(complaints)
        self.assertEqual(self.species.freqs, freqs)

    def test_frequencies_with_zero_modes_are_computed_again(self):
        """Only the frequency job runs again, and the E0 is the one of the new frequencies."""
        for zero_modes, reason in (([float('nan')] * 3 + self.ZERO_MODES[3:], 'not finite'),
                                   (self.ZERO_MODES, 'translations and rotations')):
            with self.subTest(reason=reason):
                self.new_project()
                saved = self.finish()
                self.age(saved, zero_modes + ANI_FREQS)
                self.restart(saved)
                self.assertEqual([name.split('_')[0] for name in self.started], ['freq'])
                self.assert_goes_on(complaints=[reason])
                self.assertIn('spc', self.complaints[0])
                self.assertIn('frequency job runs again', self.complaints[0])
                self.assertIsNone(self.species.e0)
                self.process()
                entry = self.report()
                self.assertEqual(entry['statmech']['harmonic_frequencies_cm1'], ANI_FREQS)
                self.assertEqual(entry['statmech']['e0_kj_mol'], sum(ANI_FREQS))

    def test_a_restart_with_frequency_jobs_switched_off(self):
        """The bad values are dropped, and the log and the species say that no frequency job runs and that E0 is missing."""
        for zero_modes, reason in (([float('nan')] * 3 + self.ZERO_MODES[3:], 'not finite'),
                                   (self.ZERO_MODES, 'translations and rotations')):
            with self.subTest(reason=reason):
                self.new_project()
                saved = self.finish()
                self.age(saved, zero_modes + ANI_FREQS)
                self.restart(saved, kinds=('opt', 'sp'))
                self.assertEqual(self.started, [])
                self.assertEqual(len(self.complaints), 1, self.complaints)
                for text in (self.complaints[0], self.output['warnings']):
                    for part in ('spc', reason, 'were dropped', 'No frequency job is due', 'E0 is not available'):
                        self.assertIn(part, text)
                    self.assertNotIn('runs again', text)
                self.assertIs(self.output['convergence'], True)
                self.assertIn('E0 is not available', read_yaml_file(self.scheduler.restart_path)['output']['spc']['warnings'])
                self.process()
                self.assertIsNone(self.species.freqs)
                self.assertIsNone(self.species.e0)
                entry = self.report()
                self.assertIsNone(entry['statmech']['e0_kj_mol'])
                self.assertIsNone(entry['statmech']['harmonic_frequencies_cm1'])
                self.assertIsNone(entry['freq_log'])

    def test_a_restart_of_a_multi_species_group(self):
        """The bad values are dropped, and ARC says as an error that a multi-species job cannot compute them again."""
        for groups in ({'group': {'opt': True, 'freq': True}}, {'group': dict()}, dict()):
            with self.subTest(groups=groups):
                self.new_project()
                saved = self.finish()
                self.age(saved, [float('nan')] * 6 + ANI_FREQS)
                saved['species'][0]['multi_species'] = 'group'
                saved['output_multi_spc'] = groups
                self.restart(saved)
                self.assertEqual(self.started, [])
                errors = [record.getMessage() for record in self.log_records if record.levelno == logging.ERROR
                          and 'stored frequencies' in record.getMessage()]
                self.assertEqual(len(errors), 1, self.complaints)
                for text in (errors[0], self.output['errors']):
                    for part in ('spc', 'not finite', 'frequencies and E0 were dropped', 'cannot compute them again', '#1202'):
                        self.assertIn(part, text)
                    self.assertNotIn('runs again', text)
                self.assertFalse(self.output['convergence'])
                self.assertIsNone(self.species.freqs)
                self.assertIsNone(self.species.e0)
                self.assertIs(self.report()['converged'], False)

    def test_a_restart_file_without_a_frequency_path(self):
        """The stored values alone decide if the restart file names no frequency file."""
        for freqs, started in (([float('nan')] * 6 + ANI_FREQS, ['freq']), (ANI_FREQS, [])):
            with self.subTest(started=started):
                self.new_project()
                saved = self.finish()
                self.age(saved, freqs)
                del saved['output']['spc']['paths']['freq']
                self.restart(saved)
                self.assertEqual([name.split('_')[0] for name in self.started], started)
                self.assertEqual(self.species.freqs, ANI_FREQS)

    def test_a_non_finite_frequency_is_computed_again_without_its_file(self):
        """The stored values alone decide if the file is gone or cannot be read."""
        for text in (None, 'freqs: [\n'):
            with self.subTest(text=text):
                self.new_project()
                saved = self.finish()
                self.age(saved, [float('nan')] * 6 + ANI_FREQS)
                self.replace_file(saved, text)
                self.restart(saved)
                self.assertEqual([name.split('_')[0] for name in self.started], ['freq'])
                self.assertEqual(self.species.freqs, ANI_FREQS)

    @staticmethod
    def replace_file(saved, text, name='output.yml'):
        """Change the text and the name of the frequency file, or remove the file."""
        paths = saved['output']['spc']['paths']
        os.remove(paths['freq'])
        path = paths['freq'] = os.path.join(os.path.dirname(paths['freq']), name)
        if text is not None:
            with open(path, 'w') as f:
                f.write(text)

    def test_as_many_good_values_as_coordinates_are_kept(self):
        """
        Some parsers add up the frequency blocks of a file: two blocks of four atoms have ``3n`` good values.
        One warning says that their meaning is not known if the file cannot be read.
        """
        freqs = [1000., 1600., 1601., 3300., 3400., 3401.]
        for text, name, count in (('a log file\n', 'output.log', 0), ('a log file\n', 'output.yml', 1),
                                  ('- a list\n', 'output.yml', 1), ('freqs: [\n', 'output.yml', 1),
                                  (None, 'output.yml', 1), ('schema_version: 3\n', 'output.yml', 0)):
            with self.subTest(text=text, name=name):
                self.new_project()
                saved = self.finish(species=('N', self.AMMONIA), freqs=freqs)
                saved['species'][0]['freqs'] = freqs * 2
                self.replace_file(saved, text, name)
                self.restart(saved)
                self.assert_nothing_ran(freqs * 2, ['cannot be read, so their meaning is not known'] * count)

    def test_an_old_file_is_computed_again(self):
        """Whatever the number of its values is, and also if the restart file has no frequencies."""
        for name, freqs in (('the ASE script', self.OLD_ASE), ('the right number', ANI_FREQS),
                            ('not stored', self.ZERO_MODES + ANI_FREQS)):
            with self.subTest(name):
                self.new_project()
                saved = self.finish()
                self.age(saved, freqs)
                if name == 'not stored':
                    del saved['species'][0]['freqs']
                self.restart(saved)
                self.assert_started('freq')
                self.assert_goes_on(['older version of ARC'])
                self.assertEqual(self.species.freqs, ANI_FREQS)

    def test_only_what_is_missing_runs(self):
        """At a given geometry, a job starts only if its result is missing and it does not run already."""
        for name, kinds, started, count in (
                ('old', ('freq', 'sp'), ['freq'], 1), ('old, scans done', ('freq', 'sp', 'rotors'), ['freq'], 1),
                ('old, freq off', ('sp',), [], 1), ('nothing done', ('freq', 'sp'), ['freq', 'sp'], 0),
                ('sp runs', ('freq', 'sp'), ['freq'], 0), ('PySCF', ('freq', 'sp'), [], 0)):
            with self.subTest(name):
                saved = self.finish_given_geometry()
                sp_job = next(iter(self.scheduler.job_dict['spc']['sp'].values())).as_dict()
                if name in ('nothing done', 'sp runs'):
                    self.forget(saved, 'freq', 'sp')
                    saved['output']['spc']['convergence'] = None
                    saved['running_jobs'] = {'spc': [sp_job]} if name == 'sp runs' else dict()
                else:
                    self.age(saved, ANI_FREQS, **({'adapter': 'pyscf'} if name == 'PySCF' else {}))
                if name == 'old, scans done':
                    self.add_scanned_rotor(saved)
                self.restart(saved, kinds)
                self.assert_started(*started)
                self.assertIs(self.output['convergence'], True)
                self.assertEqual(len(self.complaints), count, self.complaints)
                self.assertTrue(all('older version of ARC' in line for line in self.complaints), self.complaints)
                self.assertEqual(self.species.freqs, ANI_FREQS)
                self.assertEqual(self.species.e_elect, -200000.0)

    def test_dropped_frequencies_come_back(self):
        """A restart with no frequency job drops the values, and the next one, which has it, runs this job alone."""
        saved = self.finish()
        self.age(saved, self.OLD_ASE)
        self.restart(saved, kinds=('opt', 'sp'))
        self.assert_started()
        self.assertIsNone(self.species.freqs)
        self.assertEqual(len(self.complaints), 1, self.complaints)
        self.assertIn('were dropped', self.output['warnings'])
        self.restart(read_yaml_file(self.scheduler.restart_path))
        self.assert_started('freq')
        self.assert_goes_on()
        self.assertEqual(self.species.freqs, ANI_FREQS)

    def test_a_first_frequency_job_of_a_finished_project(self):
        """A project ended with no frequency job. A restart that asks for one says so in one line, and runs it."""
        self.finish()
        self.new_project()
        self.run_arc('torchani', ('opt', 'sp'), species=('O', WATER), outputs=self.planned)
        self.restart(read_yaml_file(self.scheduler.restart_path))
        self.assert_started('freq')
        self.assert_goes_on()
        self.assertEqual(len([line for line in self.log if self.REOPENED in line]), 1, self.log)
        self.assertEqual(self.species.freqs, ANI_FREQS)

    def assert_stays_converged(self):
        """The restart starts no job, and takes the species as converged from its start."""
        self.assert_started()
        self.assertIs(self.output['convergence'], True)
        self.assertFalse(any(self.REOPENED in line for line in self.log), self.log)

    def test_a_first_frequency_job_after_scans_alone(self):
        """A good scan shows that ARC computed the species, also if no other job is done."""
        saved = self.finish_given_geometry()
        self.forget(saved, 'freq', 'sp')
        self.add_scanned_rotor(saved)
        self.restart(saved, kinds=('freq', 'rotors'))
        self.assertIs(self.output['job_types']['opt'], False)
        self.assert_started('freq')
        self.assertIs(self.output['convergence'], True)
        self.assertEqual(len([line for line in self.log if self.REOPENED in line]), 1, self.log)
        self.assertEqual(self.species.freqs, ANI_FREQS)

    def test_a_species_with_no_job_done_stays_converged(self):
        """The flags of the rotors and of the bond energies are set from the start, and show no job."""
        saved = self.finish_given_geometry()
        self.forget(saved, 'freq', 'sp')
        self.restart(saved)
        self.assert_stays_converged()

    def test_an_atom_stays_converged_without_a_frequency_job(self):
        """An atom has no vibrations."""
        saved = self.finish_given_geometry(kinds=('sp',), species=('[H]', str_to_xyz('H 0 0 0')))
        self.restart(saved, kinds=('freq', 'sp'))
        self.assert_stays_converged()

    def test_a_species_with_an_irc_label_stays_converged_without_a_frequency_job(self):
        """A restart runs no frequency job for it."""
        saved = self.finish_given_geometry()
        self.forget(saved, 'freq')
        saved['species'][0]['irc_label'] = 'TS0'
        self.restart(saved, kinds=('freq', 'sp'))
        self.assert_stays_converged()

    def test_a_multi_species_group_stays_converged_without_a_frequency_job(self):
        """A restart cannot run the frequency job of a group again."""
        saved = self.finish_given_geometry()
        self.forget(saved, 'freq')
        saved['species'][0]['multi_species'], saved['output_multi_spc'] = 'group', {'group': {}}
        self.restart(saved, kinds=('freq', 'sp'))
        self.assert_stays_converged()

    def test_old_frequencies_that_no_job_can_compute_again(self):
        """They stay if their number is right, with one warning that promises no job."""
        for key, value in (('multi_species', 'group'), ('irc_label', 'TS0')):
            with self.subTest(key):
                saved = self.finish_given_geometry()
                self.age(saved, ANI_FREQS)
                saved['species'][0][key], saved['output_multi_spc'] = value, {'group': {}}
                self.restart(saved, kinds=('freq', 'sp'))
                self.assert_stays_converged()
                self.assertEqual(self.species.freqs, ANI_FREQS)
                self.assertEqual(len(self.complaints), 1, self.complaints)
                self.assertIn('older version of ARC', self.complaints[0])
                self.assertNotIn('again', self.complaints[0])

    def test_a_rerun_that_fails(self):
        """The species is not converged, and does not get its old frequencies back."""
        saved = self.finish()
        self.age(saved, self.OLD_ASE)
        self.planned['freq'] = 'error: The geometry is not a stationary point at this level\n'
        self.restart(saved)
        self.assert_started('freq')
        self.assert_failed('Could not troubleshoot freq for spc!')
        self.assertIsNone(self.species.freqs)

    def test_good_frequencies_are_kept(self):
        """A restart of a project with good frequencies starts nothing."""
        self.restart(self.finish())
        self.assert_nothing_ran(ANI_FREQS)


class TestOpenBabel(_ProbeTestCase):
    """Failed openbabel results are rejected before downstream parsing."""

    def test_no_output_fails_the_job(self):
        """Missing or empty output fails this job without stopping ARC."""
        for kinds in (('opt',), ('conf_opt', 'opt'), ('sp',)):
            with self.subTest(kinds=kinds):
                self.new_project()
                key = 'conf_opt_1' if kinds[0] == 'conf_opt' else kinds[0]
                self.run_arc('openbabel', kinds, outputs={key: None})
                self.assert_bad()

    def test_an_empty_output_fails_the_job(self):
        """Missing or empty output fails this job without stopping ARC."""
        for kinds in (('opt',), ('conf_opt', 'opt'), ('sp',)):
            with self.subTest(kinds=kinds):
                self.new_project()
                key = 'conf_opt_1' if kinds[0] == 'conf_opt' else kinds[0]
                self.run_arc('openbabel', kinds, outputs={key: ''})
                self.assert_bad()

    def test_a_cut_geometry_fails_the_job(self):
        """Invalid output must produce a failed job and a species error."""
        self.run_arc('openbabel', ('opt',), outputs={'opt': through(OB_OPT, '  H')})
        self.assert_bad()

    def test_a_frequency_job_stops_arc(self):
        """Open Babel gives no frequencies, and the message says so."""
        self.assert_stops('openbabel', ('freq',), None, NotImplementedError, 'execute_incore')
        self.assertEqual(self.started, [])
    def test_an_optimization_killed_before_its_energy(self):
        """Invalid output must produce a failed job and a species error."""
        self.run_arc('openbabel', ('opt',), outputs={'opt': OB_GEOMETRY})
        self.assert_bad()

    def test_an_output_cut_in_the_energy(self):
        """Truncated energies fail instead of silently changing magnitude."""
        for kind, output in (('opt', OB_GEOMETRY + 'sp: 2.5957'), ('sp', 'sp: 2.5957')):
            self.new_project()
            self.run_arc('openbabel', (kind,), outputs={kind: output})
            self.assert_bad()

    def test_a_lost_or_a_false_lowest_conformer(self):
        """A lost or truncated conformer has an error and cannot be selected."""
        low = OB_GEOMETRY.replace('0.76312', '0.76412')
        for output in (low, low + 'sp: 3'):
            self.new_project()
            self.run_arc('openbabel', ('conf_opt', 'opt'), outputs={'conf_opt_1': output})
            self.assert_bad()
            self.assertEqual(self.species.most_stable_conformer, 0)


class TestXTB(_ProbeTestCase):
    """Failed xtb results are rejected before downstream parsing."""

    def test_no_output_fails_the_job(self):
        """Missing or empty output fails this job without stopping ARC."""
        for kinds in (('opt',), ('conf_opt', 'opt'), ('sp',), ('freq',)):
            with self.subTest(kinds=kinds):
                self.new_project()
                key = 'conf_opt_1' if kinds[0] == 'conf_opt' else kinds[0]
                self.run_arc('xtb', kinds, outputs={key: None})
                self.assert_bad()

    def test_an_empty_output_fails_the_job(self):
        """Missing or empty output fails this job without stopping ARC."""
        for kinds in (('opt',), ('conf_opt', 'opt'), ('sp',), ('freq',)):
            with self.subTest(kinds=kinds):
                self.new_project()
                key = 'conf_opt_1' if kinds[0] == 'conf_opt' else kinds[0]
                self.run_arc('xtb', kinds, outputs={key: ''})
                self.assert_bad()

    def test_an_optimization_without_a_whole_geometry_fails_the_job(self):
        """An incomplete xTB geometry fails the job without crashing ARC."""
        for output in ('', XTB_CRASH, through(XTB_OPT, '* total energy'), through(XTB_OPT, 'V2000', more=5)):
            self.new_project()
            self.run_arc('xtb', ('opt',), outputs={'opt': output})
            self.assert_bad()

    def test_an_optimization_that_did_not_converge(self):
        """Invalid output must produce a failed job and a species error."""
        self.run_arc('xtb', ('opt',), outputs={'opt': XTB_LIMIT}, exit_code=0)
        self.assert_bad()

    def test_the_jobs_after_an_optimization_that_did_not_converge(self):
        """A failed optimization must not launch frequency or single-point work."""
        self.run_arc('xtb', ('opt', 'freq', 'sp'), outputs={'opt': XTB_LIMIT}, exit_code=0)
        self.assert_bad()

        self.assertEqual(self.started, ['opt_a1'])

    def test_an_optimization_killed_after_its_geometry(self):
        """Invalid output must produce a failed job and a species error."""
        self.run_arc('xtb', ('opt',), outputs={'opt': through(XTB_OPT_FAR, '$end')}, species=ACROLEIN)
        self.assert_bad()

    def test_a_coarse_optimization_that_failed_before_a_fine_one(self):
        """Failed coarse output must not be accepted as input to a fine optimization."""
        self.run_arc('xtb', ('opt', 'fine'), outputs={('opt', 1): XTB_CRASH})
        self.assert_bad()

    def test_a_coarse_optimization_that_failed_after_a_conformer_search(self):
        """Failure after selecting conformer one must not turn its index into a geometry."""
        self.run_arc('xtb', ('conf_opt', 'opt', 'fine'), outputs={'conf_opt_1': XTB_LOW, ('opt', 1): XTB_CRASH}, exit_code=0)
        self.assert_bad()

    def test_a_fine_optimization_that_failed(self):
        """A failed fine optimization is recorded even when coarse optimization succeeded."""
        for output in (XTB_LIMIT, XTB_CRASH):
            self.new_project()
            self.run_arc('xtb', ('opt', 'fine'), outputs={('opt', 2): output}, exit_code=0)
            self.assert_bad()

    def test_a_lost_conformer(self):
        """A failed conformer retains an error and cannot supply a false lower energy."""
        for output in ('', XTB_CRASH, through(XTB_LOW, '* total energy'), through(XTB_LOW, 'M  END')):
            self.new_project()
            self.run_arc('xtb', ('conf_opt', 'opt'), outputs={'conf_opt_1': output})
            self.assert_bad()
            self.assertIsNone(self.species.conformer_energies[1])

    def test_a_conformer_that_did_not_converge(self):
        """Invalid output must produce a failed job and a species error."""
        self.run_arc('xtb', ('conf_opt', 'opt'), outputs={'conf_opt_1': XTB_LOW.replace('*** GEOMETRY OPTIMIZATION CONVERGED AFTER 1 ITERATIONS ***', XTB_FAILED_TO_CONVERGE)}, exit_code=0)
        self.assert_bad()

    def test_no_conformer_converged(self):
        """The species is reported as not converged."""
        self.run_arc('xtb', ('conf_opt', 'opt'), outputs={'conf_opt': XTB_CRASH})
        self.assert_failed('Could not troubleshoot conf_opt for spc!')
        self.assertEqual(self.started, ['conf_opt_0', 'conf_opt_1'])
    def test_a_frequency_job_without_frequencies_fails(self):
        """The species is reported as not converged."""
        for output in ('', XTB_CRASH, through(XTB_FREQ, ':: total energy')):
            with self.subTest(lines=output.count('\n')):
                self.new_project()
                self.run_arc('xtb', ('freq',), outputs={'freq': output})
                self.assert_failed('Could not troubleshoot freq for spc!')
    def test_a_single_point_without_an_energy(self):
        """Invalid output must produce a failed job and a species error."""
        self.run_arc('xtb', ('sp',), outputs={'sp': XTB_CRASH}, species=ETHYLAMINE)
        self.assert_bad()

    def test_a_frequency_output_that_is_cut(self):
        """Invalid output must produce a failed job and a species error."""
        self.run_arc('xtb', ('freq',), outputs={'freq': through(XTB_FREQ, 'eigval :', count=3)})
        self.assert_bad()

    def test_an_optfreq_job_counts_the_frequencies_of_the_optimized_geometry(self):
        """
        The start and the optimized geometry can differ in linearity; the frequencies belong to the second.
        Six zeros at a linear geometry are accepted, since the number of frequencies overrules a geometry near the line.
        """
        bent = str_to_xyz('H 0.0 0.2 -1.06\nC 0.0 0.0 0.0\nN 0.0 0.2 1.15')
        linear = str_to_xyz('H 0.0 0.1310 -1.0548\nC 0.0 0.1333 0.0036\nN 0.0 0.1357 1.1412')
        five_zeros, six_zeros = [0.0] * 5 + [776.69, 776.7, 2294.6, 3286.86], [0.0] * 6 + [776.7, 2294.6, 3286.86]
        for start, optimized, freqs, status in ((bent, linear, five_zeros, 'done'),
                                                (bent, linear, six_zeros, 'done'),
                                                (linear, bent, six_zeros, 'done'),
                                                (linear, bent, five_zeros, 'errored')):
            with self.subTest(start_is_linear=start is linear, frequencies=9 - freqs.count(0.0)):
                self.new_project()
                self.run_arc('xtb', ('sp',), species=('C#N', start), exit_code=0)
                self.outputs = {'opt': xtb_optfreq(optimized, freqs)}
                with self.record(), self.stand_ins():
                    self.scheduler.run_job(label='spc', xyz=start, level_of_theory=self.level,
                                           job_type='optfreq', job_adapter='xtb')
                job = next(iter(self.scheduler.job_dict['spc']['optfreq'].values()))
                self.assertEqual((job.job_status[1]['status'], job.job_status[1]['error']),
                                 (status, '' if status == 'done' else 'Incomplete frequencies'))

    def test_a_constrained_optimization_that_did_not_converge(self):
        """ARC gives a constrained optimization five cycles, so one that used them all is a good result."""
        self.run_arc('xtb', ('sp',), species=IC3H7, exit_code=0)
        for job_type in ('opt', 'conf_opt'):
            for constraints, status in (([([1, 2], 1.5)], 'done'), (None, 'errored')):
                with self.subTest(job_type=job_type, constraints=constraints):
                    job = job_factory(job_adapter='xtb', execution_type='incore', job_type=job_type, project='probe',
                                      project_directory=self.project_directory, species=[self.species],
                                      xyz=self.species.get_xyz(), level=self.level, constraints=constraints,
                                      conformer=0 if job_type == 'conf_opt' else None)
                    self.outputs = {job_type: XTB_LIMIT}
                    with self.record(), self.stand_ins():
                        job.execute()
                    self.assertEqual(job.job_status[1]['status'], status, job.job_status[1])


class TestLinearity(_ProbeTestCase):
    """
    The check of a job, the species and the input of Arkane say the same about the shape of a molecule.

    The bends are in degrees: ``NEAR`` is linear by the geometry, ``OFF`` is not but is within 5 degrees of the line,
    and ``FAR`` is further off. ``'pair'`` is H2 and ``'atom'`` is H.
    """

    NEAR, OFF, FAR = 0.15, 2.0, 20.0
    FREQS = [712.6, 712.7, 2089.4, 3311.5, 3400.0, 3500.0, 3600.0, 3700.0, 3800.0]
    LINEAR = 'spc is taken as linear because its frequency job gave 4 values (3N-5), although its geometry is not ' \
             'within 0.9 degrees of the line.'
    BENT = 'spc is taken as bent because its frequency job gave 3 values (3N-6), although its geometry is within ' \
           '0.9 degrees of the line.'
    MISFIT = 'The frequency job of spc gave {0} values, which do not fit its shape ({1}). Arkane gets frequencies ' \
             'that do not fit its "linear" line.'

    @staticmethod
    def molecule(bend):
        """The SMILES and the geometry for a bend."""
        special = {'pair': ('[H][H]', str_to_xyz('H 0 0 0\nH 0 0 0.74')), 'atom': ('[H]', str_to_xyz('H 0 0 0'))}
        return special.get(bend) or ('C#N', bent_hcn(bend))

    def run_frequencies(self, bend, count, stated=None, before=''):
        """
        Run an xTB frequency job.

        Args:
            bend (float | str): The molecule.
            count (int): The number of frequencies that are not zero.
            stated (bool, optional): What the thermo table of the log says about the shape.
            before (str, optional): The text at the start of the log.
        """
        self.new_project()
        species = self.molecule(bend)
        freqs = [0.0] * (3 * len(species[1]['symbols']) - count) + self.FREQS[:count]
        self.run_arc('xtb', ('freq',), species=species, exit_code=0,
                     outputs={'freq': before + xtb_optfreq(species[1], freqs, linear=stated)})
        self.job = next(iter(self.scheduler.job_dict['spc']['freq'].values()))

    def test_the_frequencies_of_xtb(self):
        """The log says what the shape is. Without that line, the geometry and the number of frequencies do."""
        for row, bend, stated, count, status, linear, warning in (
                (1, self.NEAR, True, 4, 'done', True, None),
                (2, self.FAR, False, 3, 'done', False, None),
                (3, self.OFF, True, 4, 'done', True, self.LINEAR),
                (4, self.NEAR, False, 3, 'done', False, self.BENT),
                (5, self.NEAR, True, 3, 'errored', None, None), (5, self.FAR, True, 3, 'errored', None, None),
                (6, self.NEAR, False, 4, 'errored', None, None), (6, self.FAR, False, 4, 'errored', None, None),
                (7, self.NEAR, None, 4, 'done', True, None),
                (8, self.FAR, None, 3, 'done', False, None),
                (9, self.NEAR, None, 3, 'done', False, self.BENT),
                (10, self.OFF, None, 4, 'done', True, self.LINEAR),
                (11, self.FAR, None, 4, 'errored', False, None),
                (12, 'pair', None, 0, 'errored', True, None), (12, 'pair', None, 2, 'errored', True, None),
                (12, 'pair', True, 2, 'errored', True, None), (12, 'pair', False, 0, 'errored', True, None),
                (13, self.NEAR, None, 5, 'errored', True, None), (13, self.FAR, None, 5, 'errored', False, None),
                (13, self.NEAR, True, 5, 'errored', True, None), (13, self.FAR, False, 5, 'errored', False, None)):
            with self.subTest(row=row, bend=bend, stated=stated, count=count):
                self.run_frequencies(bend, count, stated)
                self.assertEqual((self.job.job_status[1]['status'], self.job.job_status[1]['error']),
                                 (status, '' if status == 'done' else 'Incomplete frequencies'))
                self.assertEqual(any(line.endswith('failed: Incomplete frequencies') for line in self.complaints),
                                 status == 'errored')
                if linear is not None:
                    self.assertIs(self.species.is_linear, linear)
                self.assertEqual([line for line in self.complaints if 'frequency job' in line],
                                 [warning] if warning else [])

    def test_a_linear_xtb_job_that_aborted_after_its_frequencies_is_refused(self):
        """The real CO2 log of xTB 6.5.1 holds all four frequencies, but the program aborted before its end line."""
        with open(os.path.join(ARC_TESTING_PATH, 'freq', 'CO2_xtb.out')) as f:
            text = f.read()
        species = ('O=C=O', str_to_xyz('O 0 0 -1.16\nC 0 0 0\nO 0 0 1.16'))
        for exit_code, reason in ((134, 'Program exited with code 134'), (0, 'xTB did not finish normally')):
            with self.subTest(exit_code=exit_code):
                self.new_project()
                self.run_arc('xtb', ('freq',), species=species, outputs={'freq': text}, exit_code=exit_code)
                self.assert_bad()
                self.assertTrue(any(reason in line for line in self.complaints))

    def test_the_last_statement_of_a_log_counts(self):
        """The optimizer states the shape of the start near the top of a log. The thermo table states the final one."""
        self.run_frequencies(self.FAR, 3, stated=False,
                             before=f'          :   linear?{"true":>29}          :\n')
        self.assertEqual(self.job.job_status[1]['status'], 'done')

    def test_the_frequencies_of_another_program(self):
        """Nothing is refused. The shape that was asked for before the frequencies came does not stay."""
        job = SimpleNamespace(local_path_to_output_file=os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out'),
                              job_type='freq', job_adapter='gaussian')
        for row, bend, count, linear, warning in (
                (7, self.NEAR, 4, True, None), (8, self.FAR, 3, False, None),
                (9, self.NEAR, 3, False, self.BENT), (10, self.OFF, 4, True, self.LINEAR),
                (11, self.FAR, 4, False, self.MISFIT.format(4, 'not linear')),
                (13, self.NEAR, 5, True, self.MISFIT.format(5, 'linear')),
                (13, self.FAR, 5, False, self.MISFIT.format(5, 'not linear')),
                ('3N', self.NEAR, 9, True, self.MISFIT.format(9, 'linear')),
                ('3N', self.FAR, 9, False, self.MISFIT.format(9, 'not linear')),
                ('pair', 'pair', 1, True, None), ('pair', 'pair', 2, True, self.MISFIT.format(2, 'linear')),
                ('atom', 'atom', 0, False, None)):
            with self.subTest(row=row, bend=bend, count=count):
                self.new_project()
                self.run_arc('xtb', ('sp',), species=self.molecule(bend), exit_code=0)
                self.assertIs(self.species.is_linear, bend in (self.NEAR, 'pair'))
                with patch('arc.scheduler.logger.warning') as warn:
                    answer = self.scheduler.post_freq_actions(label='spc', job=job, vibfreqs=self.FREQS[:count])
                self.assertEqual(answer, (True, False))
                self.assertEqual(self.species.freqs, self.FREQS[:count])
                self.assertIs(self.species.is_linear, linear)
                self.assertEqual([call.args[0] for call in warn.call_args_list if 'frequency job' in call.args[0]],
                                 [warning] if warning else [])

    def test_a_restarted_species_keeps_its_shape(self):
        """The frequencies made the species linear. It is linear after a restart too, and in the input of Arkane."""
        smiles, xyz = self.molecule(self.OFF)
        species = ARCSpecies(label='spc', smiles=smiles, xyz=xyz)
        species.final_xyz, species.freqs = xyz, self.FREQS[:4]
        paths = {'freq': 'freq.out', 'sp': 'sp.out', 'composite': ''}
        for spc in (species, ARCSpecies(species_dict=species.as_dict())):
            with self.subTest(restarted=spc is not species):
                self.assertIs(spc.is_linear, True)
                arkane = ArkaneAdapter(output_directory=self.root, calcs_directory=self.root, species=[spc],
                                       output_dict={'spc': {'paths': paths}})
                arkane.generate_species_file(spc, self.root, skip_rotors=True)
                with open(os.path.join(self.root, 'spc.py')) as f:
                    self.assertIn('\nlinear = True\n', f.read())


class TestSella(_ProbeTestCase):
    """Sella results must be complete and converged before they become TS results."""

    TS = 'coords:\n- - 0.0\n  - 0.0\n  - 0.0\n- - 0.76\n  - 0.59\n  - 0.0\n- - -0.76\n  - 0.59\n  - 0.0\nsp: -137.97\n'

    def run_sella(self, output, stderr=(), expect=None, returncode=0):
        """Optimize a TS. The stand-in writes the output, if there is one, and returns the stderr."""
        def run_shell(command, executable=None, return_exit_status=False):
            folder = command[0][len('cd '):]
            self.assertTrue(os.path.isfile(os.path.join(folder, 'sella_runner.py')))
            self.started.append(os.path.basename(folder))
            if output is not None:
                with open(os.path.join(folder, 'output.yml'), 'w') as f:
                    f.write(output)
            return ([], list(stderr), returncode) if return_exit_status else ([], list(stderr))
        self.run_shell = run_shell
        self.run_arc('xtb', ('opt',), species=('', WATER), expect=expect, is_ts=True, multiplicity=1, charge=0)
    def test_control(self):
        """The geometry in the output is the geometry of the TS."""
        self.run_sella(self.TS)
        self.assert_goes_on()
        self.assert_geometry(self.species.final_xyz, WATER)
    def test_a_failed_run_fails_the_job(self):
        """A failed Sella process fails the job without stopping ARC."""
        for output, stderr, returncode in ((None, (), 0), (None, ('Traceback (most recent call last):',), 1),
                                           (self.TS, ('Killed',), 1), (self.TS, (), 1)):
            with self.subTest(whole=output is not None, stderr=stderr, returncode=returncode):
                self.new_project()
                self.run_sella(output, stderr, returncode=returncode)
                self.assert_bad()

    def test_a_cut_output(self):
        """Sella output cut before or inside the energy is rejected."""
        for output in (self.TS[:self.TS.index('sp:')], self.TS[:self.TS.index('.97')]):
            self.new_project()
            self.run_sella(output)
            self.assert_bad()

    def test_an_optimization_that_ran_out_of_steps(self):
        """A whole output that also says that the optimization did not converge fails the job."""
        self.run_sella(self.TS + 'error: Optimization did not converge\n')
        self.assert_bad()


class TestScans(_ProbeTestCase):
    """Whole scans and valid points survive; failed points cannot supply energies."""

    def run_scans(self, output, scan_log, expect=None):
        """Scan both rotors of ethanol with xTB, whose energies are in a second file."""
        start_program = self.start_program

        def start(folder, file_name):
            if scan_log is not None:
                with open(os.path.join(folder, 'xtbscan.log'), 'w') as f:
                    f.write(scan_log)
            return start_program(folder, file_name)
        with patch.object(self, 'start_program', new=start):
            self.run_arc('xtb', ('rotors',), species=ETHANOL, outputs={'scan': output}, expect=expect)
    def run_two_points(self, software, output, expect=None):
        """Run a directed scan of two points, the second of which gives the output."""
        self.run_arc(software, ('opt',))
        torsion = [1, 0, 2, 0] if software == 'openbabel' else [3, 0, 1, 2]
        self.rotor = {'pivots': [[torsion[1] + 1, torsion[2] + 1]], 'torsion': [torsion],
                      'scan': [[atom + 1 for atom in torsion]], 'directed_scan_type': 'brute_force_opt',
                      'directed_scan': dict(), 'number_of_running_jobs': 2, 'original_dihedrals': [0.0],
                      'cont_indices': [], 'invalidation_reason': '', 'success': None, 'scan_path': '',
                      'trsh_methods': [], 'trsh_counter': 0, 'dimensions': 1, 'top': [[1, 3]], 'symmetry': None,
                      'max_e': None}
        self.species.rotors_dict = {0: self.rotor}
        self.outputs = {('directed_scan', 2): output}
        with self.record(expect), self.stand_ins():
            for dihedral in (0.0, 8.0):
                self.scheduler.run_job(label='spc', xyz=self.species.get_xyz(), level_of_theory=self.level,
                                       job_type='directed_scan', job_adapter=software, torsions=[torsion],
                                       directed_scan_type='brute_force_opt', dihedrals=[dihedral], rotor_index=0)
            self.scheduler.schedule_jobs()
    def test_control_of_a_scan(self):
        """The 45 energies are read, and both rotors are used."""
        self.run_scans(XTB_SCAN, XTB_SCAN_LOG)
        self.assert_goes_on(XTB_ENDED_WELL * 2)
        self.assertEqual([rotor['success'] for rotor in self.species.rotors_dict.values()], [True, True])
        self.assertEqual([torsion['symmetry_number'] for torsion in self.report()['statmech']['torsions']], [3, 3])
    def test_control_of_a_directed_scan(self):
        """Both energies are read, and are saved relative to the lower one."""
        for software in ('xtb', 'torchani', 'openbabel'):
            with self.subTest(software=software):
                self.new_project()
                self.run_two_points(software, GOOD[software]['directed_scan'])
                points = read_yaml_file(self.rotor['scan_path'])['directed_scan']
                self.assertEqual([point['energy'] for point in points.values()], ['0.00', '0.00'])
    def test_a_scan_without_energies(self):
        """A scan with no energies is a failed job with a species error."""
        self.run_scans(XTB_CRASH, None)
        self.assert_bad()

    def test_a_cut_scan(self):
        """Partial scans cannot be stretched to a full revolution."""
        for points in (10, 15, 30):
            self.new_project()
            self.run_scans(through(XTB_SCAN, 'scaning constraint'), through(XTB_SCAN_LOG, 'energy:', points, more=9))
            self.assert_bad()

    def assert_scan_energies_are_refused(self, scan_log):
        """The log of xTB is whole, and each scan job fails for the energies in its second file alone."""
        self.run_scans(XTB_SCAN, scan_log)
        self.assert_bad()
        self.assertEqual({job.job_status[1]['error'] for job in self.scheduler.job_dict['spc']['scan'].values()},
                         {'Incomplete or non-finite scan energies'})

    def test_a_scan_with_one_energy_too_few(self):
        """A scan that lacks the last of its 45 energies is refused."""
        self.assert_scan_energies_are_refused(through(XTB_SCAN_LOG, 'energy:', 44, more=9))

    def test_a_scan_with_an_energy_that_is_not_finite(self):
        """A scan whose 45 energies hold a nan is refused."""
        scan_log = XTB_SCAN_LOG.replace('energy: -11.391534220448', 'energy: nan')
        self.assertEqual(scan_log.count('energy: nan'), 1)
        self.assert_scan_energies_are_refused(scan_log)

    def test_a_directed_scan_point_without_an_energy_is_left_out(self):
        """A failed point is recorded and cannot stop the successful point from being saved."""
        for software, output in (('xtb', ''), ('torchani', ANI_GEOMETRY), ('openbabel', OB_GEOMETRY)):
            self.new_project()
            self.run_two_points(software, output)
            self.assert_bad()
            self.assertEqual(len(read_yaml_file(self.rotor['scan_path'])['directed_scan']), 1)

    def test_a_directed_scan_point_cut_in_its_energy(self):
        """A truncated directed-scan energy is excluded."""
        self.run_two_points('torchani', ANI_GEOMETRY + 'sp: -8075')
        self.assert_bad()
        self.assertEqual(len(read_yaml_file(self.rotor['scan_path'])['directed_scan']), 1)

    def test_scan_and_directed_point_repeat_and_restart(self):
        """
        A failed scan or directed point that is run again starts one program and fails again, also after a restart.
        ARC crashes if a point of a directed scan is refused again, since it saved the energies as strings, and if a
        restart reads the ``xyz`` None of an xTB point. This is a known fault that has its own pull request.
        """
        for software, kind in [('xtb', 'scan')] + [(adapter, 'directed_scan') for adapter in ('xtb', 'torchani', 'openbabel')]:
            for restart in (False, True):
                with self.subTest(software=software, kind=kind, restart=restart):
                    self.new_project()
                    if kind == 'scan':
                        self.run_scans(XTB_CRASH, None)
                    else:
                        self.run_two_points(software, '')
                    self.assert_bad()
                    failed = next(j for j in self.scheduler.job_dict['spc'][kind].values()
                                  if j.job_status[1]['status'] == 'errored')
                    if restart:
                        self.kill_in = kind
                        with self.record(_Killed), self.stand_ins():
                            self.scheduler._run_a_job(failed, 'spc')
                        saved = read_yaml_file(self.scheduler.restart_path)
                        self.kill_in = None
                        if kind == 'directed_scan' and software == 'xtb':
                            with self.assertRaisesRegex(ConverterError, 'Expected a string input'):
                                self.run_arc(software, ('opt',), restart=saved, outputs={kind: ''})
                            self.assertTrue(saved['output']['spc']['errors'])
                            continue
                        self.run_arc(software, ('rotors',) if kind == 'scan' else ('opt',), restart=saved,
                                     species=ETHANOL if kind == 'scan' else SPECIES[software], outputs={kind: ''})
                    self.outputs = {kind: ''}
                    self.output['convergence'] = None
                    if kind == 'directed_scan':
                        self.species.rotors_dict[0]['number_of_running_jobs'] = 1
                    before = len(self.started)
                    stop = TypeError if kind == 'directed_scan' and not restart else None
                    with self.record(stop), self.stand_ins():
                        self.scheduler._run_a_job(failed, 'spc')
                        self.scheduler.schedule_jobs()
                    if stop:
                        self.assertEqual(self.stopped_in[-1], 'process_directed_scans')
                    self.assertEqual(len(self.started) - before, 1)
                    if stop:
                        self.assertTrue(self.output['errors'])
                        self.assertEqual(self.scheduler.running_jobs, {'spc': []})
                    else:
                        self.assert_bad()
                    if kind == 'directed_scan':
                        rotor = self.species.rotors_dict[0]
                        self.assertEqual(len(read_yaml_file(rotor['scan_path'])['directed_scan']), 1)


class TestSecondRunInOneFolder(_ProbeTestCase):
    """Old results are never accepted as the result of a new calculation."""

    def test_an_optimization_after_a_run_that_was_killed(self):
        """Old TorchANI output cannot satisfy a new run at a different level."""
        self.kill_in = 'opt'
        self.run_arc('torchani', ('opt',), expect=_Killed)
        self.kill_in = None
        self.run_arc('torchani', ('opt',), level=Level(method='ani1x', software='torchani'), outputs={'opt': None})
        self.assert_bad()

    def test_an_optimization_after_a_run_that_ended(self):
        """A new job without output fails, even after a successful prior run."""
        self.run_arc('torchani', ('opt',))
        self.run_arc('torchani', ('opt',), outputs={'opt': None})
        self.assert_bad()

    def test_a_conformer_after_a_run_that_ended(self):
        """An old lower conformer energy cannot contaminate a new level."""
        self.run_arc('torchani', ('conf_opt', 'opt'), outputs={'conf_opt_1': ANI_LOW}, exit_code=0)
        self.run_arc('torchani', ('conf_opt', 'opt'), level=Level(method='ani1x', software='torchani'), outputs={'conf_opt_1': None})
        self.assert_bad()
        self.assertIsNone(self.species.conformer_energies[1])

    def test_xtb_and_open_babel(self):
        """Old xTB and Open Babel output cannot satisfy a restarted new job."""
        for software in ('xtb', 'openbabel'):
            self.new_project()
            self.kill_in = 'opt'
            self.run_arc(software, ('opt',), expect=_Killed)
            self.kill_in = None
            self.run_arc(software, ('opt',), outputs={'opt': None})
            self.assert_bad()


class TestRealPrograms(_ProbeTestCase):
    """Installed programs run through the real Scheduler and adapters."""

    @staticmethod
    def stretched_water():
        """A start far enough from the minimum for one cycle not to reach it."""
        return dict(WATER, coords=tuple(tuple(1.15 * x for x in atom) for atom in WATER['coords']))
    def test_xtb_runs_out_of_cycles(self):
        """Installed xTB succeeds normally and fails when its optimization exhausts one cycle."""
        for accuracy, success in (('tight', True), ('tight --cycles 1', False)):
            self.new_project()
            self.run_arc('xtb', ('opt',), species=('O', self.stretched_water()), real=True,
                         level=Level(method='gfn2', software='xtb', args={'keyword': {'accuracy': accuracy}}))
            if success:
                self.assert_goes_on(('[]', 'normal termination of xtb'))
            else:
                self.assert_bad()

    def test_xtb_aborts(self):
        """An installed xTB calculation that aborts cannot converge with no energy."""
        self.run_arc('xtb', ('sp',), species=('O', WATER), real=True, number_of_radicals=9)
        self.assert_bad()

    def test_open_babel_without_parameters(self):
        """Missing MMFF94s parameters fail H2; the installed water control still succeeds."""
        self.run_arc('openbabel', ('opt',), species=('[H][H]', str_to_xyz('H 0.0 0.0 0.0\nH 0.0 0.0 0.8')), real=True)
        self.assert_bad()
        self.new_project()
        self.run_arc('openbabel', ('opt',), species=('O', WATER), real=True)
        self.assert_goes_on()



class TestScriptResults(_ProbeTestCase):
    """Functions of the scripts, loaded without the third-party programs that the scripts import."""

    @staticmethod
    def script_function(relative_path, name, namespace):
        """Load the actual function body without importing an unavailable third-party runtime."""
        import ast
        from pathlib import Path
        path = Path(__file__).parent / 'job' / 'adapters' / 'scripts' / relative_path
        tree = ast.parse(path.read_text())
        node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        return namespace[name]

    def test_yaml_writers_do_not_merge_stale_fields(self):
        """Both script writers start fresh, even if the old file has a future timestamp, then keep their own fields."""
        for script in ('tani_script.py', 'ob_script.py'):
            with self.subTest(script=script):
                self.new_project()
                path = os.path.join(self.root, 'output.yml')
                save_yaml_file(path, {'sp': -999, 'error': 'old failure'})
                os.utime(path, (2147483647, 2147483647))
                writer = self.script_function(script, 'save_output_file', {
                    'os': os, 'read_yaml_file': read_yaml_file, 'save_yaml_file': save_yaml_file,
                    'OUTPUT_WRITTEN': False,
                })
                writer(self.root, key='opt_xyz', val=WATER)
                self.assertNotIn('sp', read_yaml_file(path))
                self.assertNotIn('error', read_yaml_file(path))
                stamp = int(os.stat(path).st_mtime)
                os.utime(path, (stamp, stamp))
                writer(self.root, key='sp', val=-1)
                self.assertEqual(set(read_yaml_file(path)), {'sp', 'opt_xyz'})

    def test_open_babel_single_point_without_parameters(self):
        """A force field that has no parameters for a species gives an error, and not its zero energy."""
        for has_parameters, energy in ((True, 1.5), (False, 0.0)):
            with self.subTest(has_parameters=has_parameters):
                force_field = SimpleNamespace(Setup=lambda mol: has_parameters, Energy=lambda: energy)
                openbabel = SimpleNamespace(
                    OBMol=None, OBForceField=SimpleNamespace(FindForceField=lambda method: force_field))
                run_sp = self.script_function('ob_script.py', 'run_sp', {'openbabel': openbabel})
                if has_parameters:
                    self.assertAlmostEqual(run_sp(mol=None, ff_method='MMFF94s'), 1.5 * 4.184)
                else:
                    with self.assertRaisesRegex(ValueError, 'Force field has no parameters for this species'):
                        run_sp(mol=None, ff_method='MMFF94s')

    def test_torchani_optimizer_return_value(self):
        """Step exhaustion must not return an optimized geometry; convergence must still do so."""
        class Atoms:
            def __init__(self, symbols, coords):
                self.coords = coords

            def set_calculator(self, calculator):
                pass

            def get_positions(self):
                return np.array(self.coords)

        for converged, failed in ((False, True), (np.bool_(False), True), (True, False), (np.bool_(True), False),
                                  (None, False)):
            with self.subTest(converged=repr(converged)):
                calls = []

                class Optimizer:
                    def __init__(self, atoms, logfile=None):
                        pass

                    def run(self, **kwargs):
                        calls.append(kwargs)
                        return converged

                run_opt = self.script_function('tani_script.py', 'run_opt', {
                    'Atoms': Atoms, 'BFGS': Optimizer, 'SciPyFminBFGS': Optimizer, 'SciPyFminCG': Optimizer,
                    'Converged': RuntimeError, 'OptimizerConvergenceError': RuntimeError,
                })
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    result = run_opt(WATER, SimpleNamespace(ase=lambda: None), steps=1, engine='bfgs')
                self.assertEqual(printed.getvalue().count('Optimization did not converge'), 3 if failed else 0)
                self.assertEqual(len(calls), 3 if failed else 1)
                self.assertEqual(result is None, failed)

    def test_torchani_script_with_real_optimizers(self):
        """The optimizers of ASE return a NumPy boolean, which the script must read as a statement of convergence."""
        atoms = Atoms(WATER['symbols'], WATER['coords'])
        atoms.calc = EMT()
        converged = BFGS(atoms, logfile=None).run(fmax=1e-6, steps=1)
        self.assertIsNot(converged, False)
        self.assertFalse(converged)
        run_opt = self.script_function('tani_script.py', 'run_opt', {
            'Atoms': Atoms, 'BFGS': BFGS, 'SciPyFminBFGS': SciPyFminBFGS, 'SciPyFminCG': SciPyFminCG,
            'Converged': Converged, 'OptimizerConvergenceError': OptimizerConvergenceError,
        })
        for fmax, steps, failed in ((1e-6, 1, True), (1e-3, 1000, False)):
            with self.subTest(steps=steps), contextlib.redirect_stdout(io.StringIO()) as printed:
                result = run_opt(WATER, SimpleNamespace(ase=EMT), fmax=fmax, steps=steps, engine='bfgs')
                self.assertEqual(result is None, failed)
                self.assertEqual('engine bfgs did not converge: Optimization did not converge' in printed.getvalue(),
                                 failed)


class TestMoreRealControls(_ProbeTestCase):
    """Small installed-program controls, with at most nine atoms per molecule."""

    def assert_real_good(self):
        self.assertIs(self.output['convergence'], True)
        self.assertEqual(self.output['errors'], '')
        jobs = [job for group in self.scheduler.job_dict['spc'].values() for job in group.values()]
        self.assertTrue(jobs)
        self.assertTrue(all(job.job_status[1]['status'] == 'done' for job in jobs))

    def test_water_job_types(self):
        for software in ('xtb', 'openbabel'):
            kinds_list = [('opt',), ('opt', 'fine'), ('conf_opt', 'opt'), ('sp',)]
            if software == 'xtb':
                kinds_list.append(('freq',))
            for kinds in kinds_list:
                with self.subTest(software=software, kinds=kinds):
                    self.new_project()
                    self.run_arc(software, kinds, species=('O', WATER), real=True)
                    self.assert_real_good()

    def test_one_atom_linear_charged_and_radical(self):
        cases = [
            ('atom', '[H]', 'H 0 0 0'),
            ('linear', 'O=C=O', 'O -1.16 0 0\nC 0 0 0\nO 1.16 0 0'),
            ('charged', '[NH4+]', 'N 0 0 0\nH .6 .6 .6\nH -.6 -.6 .6\nH -.6 .6 -.6\nH .6 -.6 -.6'),
            ('radical', '[CH3]', 'C 0 0 0\nH 1.08 0 0\nH -.54 .935 0\nH -.54 -.935 0'),
        ]
        for software in ('xtb', 'openbabel'):
            for name, smiles, xyz in cases:
                with self.subTest(software=software, species=name):
                    self.new_project()
                    level = Level(method='gfn2' if software == 'xtb' else 'uff', software=software)
                    self.run_arc(software, ('sp',), species=(smiles, str_to_xyz(xyz)), real=True, level=level)
                    self.assert_real_good()

    def test_sella_small_ts(self):
        self.run_arc('xtb', ('opt',), species=('', str_to_xyz('C -.7 0 0\nC .7 0 0\nH -1.2 .9 -.3\nH -1.2 -.9 -.3\nH 1.2 .9 -.3\nH 1.2 -.9 -.3\nH 0 0 1.1')),
                     is_ts=True, multiplicity=2, charge=0, real=True)
        self.assert_real_good()
        self.assertEqual(len(self.species.final_xyz['symbols']), 7)

    def test_real_xtb_scan(self):
        self.run_arc('xtb', ('opt', 'rotors'), species=ETHANOL, real=True)
        self.assert_real_good()
        self.assertTrue(self.species.rotors_dict)
        self.assertTrue(all(rotor['success'] for rotor in self.species.rotors_dict.values()))

    def test_real_directed_points(self):
        for software in ('xtb', 'openbabel'):
            with self.subTest(software=software):
                self.new_project()
                self.run_arc(software, ('opt',), species=ETHANOL, real=True)
                self.assert_real_good()
                torsion = [3, 0, 1, 2]
                kind = 'brute_force_sp' if software == 'xtb' else 'brute_force_opt'
                rotor = {'pivots': [[1, 2]], 'torsion': [torsion], 'scan': [[4, 1, 2, 3]],
                         'directed_scan_type': kind, 'directed_scan': {}, 'number_of_running_jobs': 2,
                         'original_dihedrals': [0.0], 'cont_indices': [], 'invalidation_reason': '',
                         'success': None, 'scan_path': '', 'trsh_methods': [], 'trsh_counter': 0,
                         'dimensions': 1, 'top': [[1, 3]], 'symmetry': None, 'max_e': None}
                self.species.rotors_dict = {0: rotor}
                with self.record():
                    for angle in (0.0, 8.0):
                        self.scheduler.run_job(label='spc', xyz=self.species.get_xyz(), level_of_theory=self.level,
                                               job_type='directed_scan', job_adapter=software, torsions=[torsion],
                                               directed_scan_type=kind, dihedrals=[angle], rotor_index=0)
                    self.scheduler.schedule_jobs()
                self.assert_real_good()
                self.assertEqual(len(read_yaml_file(rotor['scan_path'])['directed_scan']), 2)


class TestGaussianPipe(_ProbeTestCase):
    """A Gaussian task of the pipe worker does not go through the check of the incore adapters."""

    def test_gaussian_task(self):
        from pathlib import Path
        from arc.job.pipe.pipe_state import TaskSpec, initialize_task, read_task_state
        from arc.scripts.pipe_worker import claim_task, run_task
        binary = Path(self.root) / 'g16'
        binary.write_text('#!/bin/sh\nexit 0\n')
        binary.chmod(0o755)
        species = ARCSpecies(label='spc', smiles='C[CH]C', xyz=IC3H7[1])
        spec = TaskSpec(task_id='gaussian_opt', task_family='conf_opt', owner_type='species', owner_key='spc',
                        input_fingerprint='fixture', engine='gaussian', level={'method': 'b3lyp', 'basis': '6-31g(d)'},
                        required_cores=1, required_memory_mb=512,
                        input_payload={'species_dicts': [species.as_dict()]}, ingestion_metadata={'conformer_index': 0})
        initialize_task(self.root, spec)
        task_id, state, token = claim_task(self.root, 'fixture-worker')
        calls = []

        def launch(command):
            calls.append(command)
            Path('input.log').write_text(read('opt', 'iC3H7.out'))
            return [], []

        with patch.dict(os.environ, {'PATH': self.root + os.pathsep + os.environ.get('PATH', '')}), \
                patch('arc.job.adapters.gaussian.execute_command', new=launch):
            run_task(self.root, task_id, state, 'fixture-worker', token)
        self.assertEqual(len(calls), 1)
        self.assertEqual(read_task_state(self.root, task_id).status, 'COMPLETED')


class TestDefaultCallerTable(_ProbeTestCase):
    """Failures that stay, and the second start after an ``Unknown`` error, with the default settings."""

    def test_stable_species_rows(self):
        for software in ('xtb', 'torchani', 'openbabel'):
            kinds_list = [('opt',), ('opt', 'fine'), ('conf_opt', 'opt'), ('sp',)]
            if software != 'openbabel':
                kinds_list.append(('freq',))
            for kinds in kinds_list:
                with self.subTest(software=software, kinds=kinds):
                    self.new_project()
                    species = ('O', WATER) if kinds == ('freq',) and software == 'torchani' else SPECIES[software]
                    healthy = ARCSpecies(label='healthy', smiles=species[0], xyz=species[1])
                    key = 'conf_opt_1' if kinds[0] == 'conf_opt' else ('opt', 3) if 'fine' in kinds else kinds[0]
                    start_program = self.start_program

                    def start(folder, file_name):
                        saved = self.outputs
                        if 'healthy' in folder.split(os.sep):
                            self.outputs = {}
                        try:
                            return start_program(folder, file_name)
                        finally:
                            self.outputs = saved

                    with patch.object(self, 'start_program', new=start):
                        self.run_arc(software, kinds, species=species, outputs={key: ''}, extra_species=[healthy])
                    self.assert_bad()
                    self.assertIs(self.scheduler.output['healthy']['convergence'], True)
                    if kinds[0] == 'conf_opt':
                        self.assertEqual(self.species.most_stable_conformer, 0)

    def test_unknown_server_retry_fails_again(self):
        for software in ('xtb', 'torchani', 'openbabel'):
            for kind in ('opt', 'sp', 'freq') if software != 'openbabel' else ('opt', 'sp'):
                with self.subTest(software=software, kind=kind):
                    self.new_project()
                    species = ('O', WATER) if software == 'torchani' and kind == 'freq' else SPECIES[software]
                    self.run_arc(software, (kind,), species=species, outputs={kind: ''})
                    self.assert_bad()
                    previous_starts = len(self.started)
                    self.output['convergence'] = None
                    with self.record(), self.stand_ins():
                        self.scheduler.run_job(label='spc', xyz=self.species.get_xyz(),
                                               level_of_theory=self.level, job_type=kind, job_adapter=software)
                        job = list(self.scheduler.job_dict['spc'][kind].values())[-1]
                        job.job_status[1]['keywords'] = ['Unknown']
                        self.scheduler.schedule_jobs()
                    self.assertEqual(len(self.started) - previous_starts, 2)
                    self.assertIn('change_node', job.ess_trsh_methods)
                    self.assertEqual(job.job_status[1]['status'], 'errored')
                    self.assert_bad()

    def test_unknown_server_retry_succeeds_without_stale_status(self):
        for software in ('xtb', 'torchani', 'openbabel'):
            with self.subTest(software=software):
                self.new_project()
                self.run_arc(software, ('opt',), outputs={'opt': ''})
                self.assert_bad()
                self.output['convergence'] = None
                with self.record(), self.stand_ins():
                    self.scheduler.run_job(label='spc', xyz=self.species.get_xyz(), level_of_theory=self.level,
                                           job_type='opt', job_adapter=software)
                    job = list(self.scheduler.job_dict['spc']['opt'].values())[-1]
                    job.job_status[1]['keywords'] = ['Unknown']
                    self.outputs = {}
                    self.scheduler.schedule_jobs()
                self.assertEqual(len(self.started), 3)
                self.assertEqual(job.job_status[1], {'status': 'done', 'keywords': [], 'error': '', 'line': ''})
                self.assertEqual(self.scheduler.running_jobs, {})
                self.assertIs(self.output['convergence'], True)

    def test_unsupported_pairs(self):
        for software, kind in (('torchani', 'conf_sp'), ('torchani', 'scan'),
                               ('openbabel', 'conf_sp'), ('openbabel', 'freq'), ('openbabel', 'scan')):
            with self.subTest(software=software, kind=kind):
                self.new_project()
                self.run_arc(software, ('sp',), species=ETHANOL)
                self.output['convergence'] = None
                flag = 'rotors' if kind == 'scan' else kind
                self.scheduler.job_types[flag] = True
                self.output['job_types'][flag] = False
                if kind == 'scan':
                    self.species.determine_rotors()
                self.species.conformers = [self.species.get_xyz()]
                self.species.conformer_energies = [None]
                self.scheduler.conformer_sp_level = self.level
                with self.record(NotImplementedError if kind == 'freq' else None):
                    self.scheduler.run_job(label='spc', xyz=self.species.get_xyz(), level_of_theory=self.level,
                                           job_type=kind, job_adapter=software,
                                           conformer=0 if kind == 'conf_sp' else None, rotor_index=0 if kind == 'scan' else None)
                    self.scheduler.schedule_jobs()
                if kind == 'freq':
                    self.assertIn('frequency calculation option', self.stopped_by)
                else:
                    self.assert_bad()


class TestAllDirectedPointsFail(TestScans):
    """
    A directed scan of which every point is refused.
    Only the helpers of ``TestScans`` are inherited: its tests are None here, so that they do not run twice.
    """

    test_scan_and_directed_point_repeat_and_restart = None
    test_control_of_a_scan = None
    test_control_of_a_directed_scan = None
    test_a_scan_without_energies = None
    test_a_cut_scan = None
    test_a_scan_with_one_energy_too_few = None
    test_a_scan_with_an_energy_that_is_not_finite = None
    test_a_directed_scan_point_without_an_energy_is_left_out = None
    test_a_directed_scan_point_cut_in_its_energy = None

    def test_every_point_fails_loudly(self):
        """ARC crashes in the plot of the empty scan. This is a known fault that has its own pull request."""
        self.run_arc('torchani', ('opt',))
        original = self.start_program

        def start(folder, file_name):
            if os.path.basename(folder).startswith('directed_scan'):
                self.outputs = {'directed_scan': ANI_ERROR}
            return original(folder, file_name)

        with patch.object(self, 'start_program', new=start):
            self.run_two_points('torchani', ANI_ERROR, expect=IndexError)
        self.assertEqual(self.stopped_in[-1], 'plot_1d_rotor_scan')
        self.assertTrue(self.output['errors'])


class TestSuccessfulExitWithInvalidResults(_ProbeTestCase):
    """Exit zero alone cannot certify completeness or finite numbers."""

    def test_geometry_and_energy_requirements(self):
        for software, outputs in (
            ('torchani', [ANI_GEOMETRY, ANI_OPT.replace('sp: -807559.3016080834', 'sp: .nan')]),
            ('openbabel', [OB_GEOMETRY, through(OB_GEOMETRY, '  H') + OB_SP]),
        ):
            for output in outputs:
                with self.subTest(software=software):
                    self.new_project()
                    self.run_arc(software, ('opt',), outputs={'opt': output}, exit_code=0)
                    self.assert_bad()

    def assert_geometry_is_refused(self, output):
        """The energy of the output is good, and the job fails for its geometry alone."""
        self.assertNotEqual(output, ANI_OPT)
        self.run_arc('torchani', ('opt',), outputs={'opt': output}, exit_code=0)
        self.assert_bad()
        job = next(iter(self.scheduler.job_dict['spc']['opt'].values()))
        self.assertEqual(job.job_status[1]['error'], 'Incomplete or non-finite optimized geometry')

    def test_an_optimized_geometry_of_other_atoms(self):
        """An optimized geometry with a sulfur atom in the place of an oxygen atom is refused."""
        self.assert_geometry_is_refused(ANI_OPT.replace('  - O\n', '  - S\n', 1))

    def test_an_optimized_geometry_with_a_coordinate_that_is_not_finite(self):
        """An optimized geometry of the right atoms, one coordinate of which is a nan, is refused."""
        self.assert_geometry_is_refused(ANI_OPT.replace('0.7654381025760159', '.nan', 1))

    def test_a_whole_output_with_a_failed_exit_code(self):
        """The exit code alone refuses a job whose output is whole."""
        for software in ('xtb', 'torchani', 'openbabel'):
            with self.subTest(software=software):
                self.new_project()
                self.run_arc(software, ('opt',), outputs={'opt': GOOD[software]['opt'] + '\n'}, exit_code=0)
                self.assert_goes_on(XTB_ENDED_WELL if software == 'xtb' else ())
                self.new_project()
                self.run_arc(software, ('opt',), outputs={'opt': GOOD[software]['opt'] + '\n'}, exit_code=1)
                self.assert_bad()
                self.assertTrue(any('Program exited with code 1' in line for line in self.complaints))

    def test_incomplete_frequency_lists(self):
        self.run_arc('torchani', ('freq',), species=('O', WATER),
                     outputs={'freq': ani_freq(ANI_FREQS[:2])}, exit_code=0)
        self.assert_bad()
        self.new_project()
        self.run_arc('xtb', ('freq',), outputs={
            'freq': through(XTB_FREQ, 'eigval :', count=3) + '\n * finished run on fixture date\n'}, exit_code=0)
        self.assert_bad()

    def test_stale_vibrational_sidecar(self):
        original = self.start_program

        def start(folder, file_name):
            path = os.path.join(folder, 'vibspectrum')
            with open(path, 'w') as f:
                f.write('$vibrational spectrum\n$end\n')
            os.utime(path, (1, 1))
            return original(folder, file_name)

        for output in (XTB_FREQ, XTB_SP):
            self.new_project()
            with patch.object(self, 'start_program', new=start):
                self.run_arc('xtb', ('freq',), outputs={'freq': output}, exit_code=0)
            if output == XTB_FREQ:
                self.assert_goes_on(XTB_ENDED_WELL)
            else:
                self.assert_bad()

    def test_no_queue_delay_for_missing_output(self):
        delays = []
        original = self.sleep

        def sleep(seconds):
            delays.append(seconds)
            original(seconds)

        with patch('time.sleep', new=sleep):
            self.run_arc('torchani', ('opt',), outputs={'opt': None})
        self.assert_bad()
        self.assertNotIn(10, delays)
        self.assertNotIn(30, delays)


class TestSellaScript(_ProbeTestCase):
    """Execute the emitted script with the external optimizer replaced."""

    def test_optimizer_return_value_is_written(self):
        from mako.template import Template
        from arc.job.adapters.xtb_adapter import input_template

        class Atoms:
            def __init__(self, positions, numbers):
                self.positions = np.array(positions)

        for converged, failed in ((False, True), (np.bool_(False), True), (True, False), (np.bool_(True), False),
                                  (None, False)):
            with self.subTest(converged=repr(converged)):
                class Optimizer:
                    def __init__(self, atoms, **kwargs):
                        self.atoms = atoms

                    def run(self, *args):
                        return converged

                modules = {
                    'pandas': SimpleNamespace(read_csv=lambda path: SimpleNamespace(
                        iloc=[SimpleNamespace(values=['Sella 0 0 -1.23'])])),
                    'ase': SimpleNamespace(Atoms=Atoms),
                    'sella': SimpleNamespace(Sella=Optimizer),
                    'xtb.ase.calculator': SimpleNamespace(XTB=lambda **kwargs: None),
                }
                script = Template(input_template).render(coords=list(WATER['coords']), numbers=[8, 1, 1],
                                                        method='GFN2-xTB', logfile='fixture.log',
                                                        trajectory='fixture.traj', fmax=.001, steps=1)
                previous = os.getcwd()
                try:
                    os.chdir(self.root)
                    with patch.dict(sys.modules, modules):
                        exec(compile(script, 'sella_runner.py', 'exec'), {})
                finally:
                    os.chdir(previous)
                data = read_yaml_file(os.path.join(self.root, 'output.yml'))
                self.assertEqual(data['error'], 'Optimization did not converge' if failed else None)


class TestAdditionalFixtureControls(_ProbeTestCase):
    """Good outputs, in the form that the scripts write, are accepted."""

    def test_fine_and_ts_yaml_optimizations(self):
        for software in ('torchani', 'openbabel'):
            for ts in (False, True):
                with self.subTest(software=software, ts=ts):
                    self.new_project()
                    self.run_arc(software, ('opt',) if ts else ('opt', 'fine'),
                                 is_ts=ts, multiplicity=1, charge=0)
                    self.assert_goes_on()
                    self.assertEqual(len(self.scheduler.job_dict['spc']['opt']), 1 if ts else 2)

    def test_openbabel_conformer_selection(self):
        self.run_arc('openbabel', ('conf_opt', 'opt'), exit_code=0,
                     outputs={'conf_opt_1': OB_GEOMETRY.replace('0.76312', '0.76412') + 'sp: -1.0\n'})
        self.assert_goes_on()
        self.assertEqual(self.species.most_stable_conformer, 1)

    def test_torchani_linear_frequency_shape(self):
        xyz = str_to_xyz('H 0 0 0\nH 0 0 .74')
        path = os.path.join(self.root, 'linear.yml')
        save_yaml_file(path, {'schema_version': 3, 'xyz': xyz, 'freqs': [4000.],
                             'hessian': [[0.] * 6 for _ in range(6)],
                             'modes': [[[0.] * 3 for _ in range(2)]],
                             'force_constants': [0.], 'reduced_masses': [1.]})
        with open(path) as f:
            output = f.read()
        self.run_arc('torchani', ('freq',), species=('[H][H]', xyz), outputs={'freq': output}, exit_code=0)
        self.assert_goes_on()
        self.assertEqual(self.species.freqs, [4000.])


class TestRemainingCallerRows(_ProbeTestCase):
    """The status that the check gives also decides for conformer single points and for TS guesses."""

    def run_conformer_sp(self, fail):
        self.run_arc('xtb', ('conf_opt', 'conf_sp', 'opt'),
                     conformer_sp_level=Level(method='gfn1', software='xtb'),
                     outputs={'conf_sp_1': ''} if fail else {})
        self.assertTrue(any(name.startswith('conf_sp') for name in self.started))

    def test_xtb_conformer_sp_control(self):
        self.run_conformer_sp(False)
        jobs = list(self.scheduler.job_dict['spc']['conf_sp'].values())
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(job.job_status[1]['status'] == 'done' for job in jobs))

    def test_xtb_conformer_sp_failure(self):
        self.run_conformer_sp(True)
        self.assert_bad()

    def test_fine_and_conformer_repeat_and_restart(self):
        for software in ('xtb', 'torchani', 'openbabel'):
            for kind in ('fine', 'conf_opt'):
                for restart in (False, True):
                    with self.subTest(software=software, kind=kind, restart=restart):
                        self.new_project()
                        kinds = ('opt', 'fine') if kind == 'fine' else ('conf_opt', 'opt')
                        outputs = {('opt', 2): ''} if kind == 'fine' else {'conf_opt_1': ''}
                        self.run_arc(software, kinds, outputs=outputs)
                        self.assert_bad()
                        failed = next(j for group in self.scheduler.job_dict['spc'].values() for j in group.values()
                                      if j.job_status[1]['status'] == 'errored')
                        if restart:
                            self.kill_in = failed.job_type
                            with self.record(_Killed), self.stand_ins():
                                self.scheduler._run_a_job(failed, 'spc')
                            saved = read_yaml_file(self.scheduler.restart_path)
                            self.kill_in = None
                            self.run_arc(software, kinds, outputs=outputs, restart=saved)
                        self.outputs = {failed.job_type: ''}
                        self.output['convergence'] = None
                        before = len(self.started)
                        with self.record(), self.stand_ins():
                            self.scheduler._run_a_job(failed, 'spc')
                            self.scheduler.schedule_jobs()
                        self.assertGreater(len(self.started), before)
                        self.assertLessEqual(len(self.started) - before, 3)
                        self.assert_bad()

    def test_ts_guess_and_ts_opt_failure(self):
        for software in ('xtb', 'torchani', 'openbabel'):
            for guesses in (False, True):
                for repeat in (None, 'rerun', 'restart'):
                    with self.subTest(software=software, guesses=guesses, repeat=repeat):
                        self.new_project()
                        kinds = ('conf_opt', 'opt') if guesses else ('opt',)
                        if software == 'xtb':
                            def shell(command, executable=None, return_exit_status=False):
                                folder = command[0][len('cd '):]
                                name = os.path.basename(folder)
                                self.started.append(name)
                                if self.kill_in and name.startswith(self.kill_in):
                                    raise _Killed
                                with open(os.path.join(folder, 'output.yml'), 'w') as f:
                                    f.write('error: failed optimizer\n')
                                return ([], [], 0) if return_exit_status else ([], [])
                            self.run_shell = shell
                        kwargs = dict(is_ts=True, multiplicity=2 if software == 'xtb' else 1, charge=0,
                                      outputs={'opt': ANI_ERROR, 'conf_opt': ANI_ERROR})
                        self.run_arc(software, kinds, **kwargs)
                        self.assert_bad()
                        if guesses:
                            self.species.ts_conf_spawned = True
                            with self.record(), self.stand_ins():
                                self.scheduler.run_ts_conformer_jobs('spc')
                                self.scheduler.schedule_jobs()
                            self.assertEqual(len(self.scheduler.job_dict['spc']['conf_opt']), 2)
                        self.assertLessEqual(len(self.started), 4)
                        group = self.scheduler.job_dict['spc']['conf_opt' if guesses else 'opt']
                        failed = next(j for j in group.values() if j.job_status[1]['status'] == 'errored')
                        if repeat:
                            if repeat == 'restart':
                                self.kill_in = failed.job_type
                                with self.record(_Killed), self.stand_ins():
                                    self.scheduler._run_a_job(failed, 'spc')
                                saved = read_yaml_file(self.scheduler.restart_path)
                                self.kill_in = None
                                self.run_arc(software, kinds, restart=saved, **kwargs)
                            before = len(self.started)
                            with self.record(), self.stand_ins():
                                self.scheduler._run_a_job(failed, 'spc')
                                self.scheduler.schedule_jobs()
                            self.assertGreater(len(self.started), before)
                            self.assertLessEqual(len(self.started) - before, 2)
                            self.assert_bad()
                        self.assertIsNone(self.output['convergence'])

    def test_ts_guess_controls(self):
        for software in ('xtb', 'torchani', 'openbabel'):
            with self.subTest(software=software):
                self.new_project()
                if software == 'xtb':
                    def shell(command, executable=None, return_exit_status=False):
                        folder = command[0][len('cd '):]
                        self.started.append(os.path.basename(folder))
                        with open(os.path.join(folder, 'output.yml'), 'w') as f:
                            f.write(TestSella.TS)
                        return ([], [], 0) if return_exit_status else ([], [])
                    self.run_shell = shell
                self.run_arc(software, ('conf_opt', 'opt'), is_ts=True, multiplicity=1, charge=0,
                             species=('', WATER) if software == 'xtb' else SPECIES[software])
                self.assert_goes_on()
                self.output['convergence'] = None
                self.species.ts_conf_spawned = True
                with self.record(), self.stand_ins():
                    self.scheduler.run_ts_conformer_jobs('spc')
                    self.scheduler.schedule_jobs()
                self.assertTrue(any(name.startswith('conf_opt') for name in self.started))
                self.assertTrue(any(tsg.energy is not None for tsg in self.species.ts_guesses))
                self.assertIs(self.output['convergence'], True)
                self.assertEqual(self.output['errors'], '')


class TestClockFreeResults(_ProbeTestCase):
    """Result checks do not depend on file timestamp precision."""

    def test_rounded_output_times(self):
        original = self.start_program

        def start(folder, file_name):
            result = original(folder, file_name)
            path = os.path.join(folder, file_name)
            stamp = int(os.stat(path).st_mtime)
            os.utime(path, (stamp, stamp))
            return result

        for software in ('xtb', 'torchani', 'openbabel'):
            with self.subTest(software=software):
                self.new_project()
                with patch.object(self, 'start_program', new=start):
                    self.run_arc(software, ('opt',))
                self.assert_goes_on(XTB_ENDED_WELL if software == 'xtb' else ())
                self.assert_geometry(self.species.final_xyz, self.good_geometry)

    def test_validation_exception_logs_job_and_reason(self):
        for software in ('xtb', 'torchani', 'openbabel'):
            with self.subTest(software=software):
                self.new_project()
                self.run_arc(software, ('opt',), outputs={'opt': None}, exit_code=0)
                self.assert_bad()
                job = next(iter(self.scheduler.job_dict['spc']['opt'].values()))
                expected = f'Incore job {job.job_name} failed: {job.job_status[1]["error"]}'
                self.assertTrue(any(record.levelno == logging.ERROR and record.getMessage() == expected
                                    for record in self.log_records))

    def test_conformer_sp_resend_with_rounded_time(self):
        """A good SP resend is accepted even when its file timestamp has whole-second precision."""
        self.run_arc('xtb', ('conf_opt', 'conf_sp', 'opt'), outputs={'conf_sp_1': ''},
                     conformer_sp_level=Level(method='gfn1', software='xtb'))
        failed = self.scheduler.job_dict['spc']['conf_sp'][1]
        self.assertEqual(failed.job_status[1]['status'], 'errored')
        self.outputs = {}
        self.output['convergence'] = None
        original = self.start_program

        def start(folder, file_name):
            result = original(folder, file_name)
            if os.path.basename(folder) == 'conf_sp_1':
                path = os.path.join(folder, file_name)
                stamp = int(os.stat(path).st_mtime)
                os.utime(path, (stamp, stamp))
            return result

        with self.record(), self.stand_ins(), patch.object(self, 'start_program', new=start):
            self.scheduler._run_a_job(failed, 'spc')
            resent = self.scheduler.job_dict['spc']['conf_sp'][1]
            self.assertEqual(resent.job_status[1]['status'], 'done', resent.job_status[1])
            self.scheduler.schedule_jobs()
        self.assertAlmostEqual(self.species.conformer_energies[1], -10.752192838993 * E_h_kJmol)


class TestMovedOutputs(_ProbeTestCase):
    """Move only the current incore job's outputs, retaining them under exact .old names."""

    def same_conformer(self, execution_type='incore'):
        from arc.job.factory import job_factory
        return job_factory(job_adapter=self.software, execution_type=execution_type, job_type='conf_opt',
                           project='probe', project_directory=self.project_directory,
                           species=[self.species], xyz=self.species.conformers[0], level=self.level, conformer=0)

    def test_previous_queue_output_is_moved_not_read(self):
        self.run_arc('xtb', ('conf_opt', 'opt'))
        queued = self.same_conformer('queue')
        path = queued.local_path_to_output_file
        old_text = XTB_OPT + '# earlier queue result for conf_opt_0\n'
        with open(path, 'w') as handle:
            handle.write(old_text)
        incore = self.same_conformer()
        self.assertEqual(incore.local_path, queued.local_path)
        self.assertEqual(incore.local_path, os.path.join(self.project_directory, 'calcs', 'Species', 'spc', 'conf_opt_0'))
        self.assertFalse(os.path.exists(path + '.old'))
        self.outputs, self.exit_code = {'conf_opt': None}, 0
        opened, original_open = [], open

        def track(file, mode='r', *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)) and 'r' in mode:
                opened.append(os.fsdecode(file))
            return original_open(file, mode, *args, **kwargs)

        with self.stand_ins(), patch('builtins.open', side_effect=track):
            incore.execute()
        self.assertEqual(incore.job_status[1]['status'], 'errored')
        self.assertFalse(os.path.exists(path))
        self.assertNotIn(path + '.old', opened)
        with open(path + '.old') as handle:
            self.assertEqual(handle.read(), old_text)

    def test_queue_submit_restart_read_and_download_do_not_move_output(self):
        from arc.job.factory import job_factory
        self.run_arc('xtb', ('conf_opt', 'opt'))
        job = self.same_conformer('queue')
        path = job.local_path_to_output_file
        with open(path) as handle:
            old_text = handle.read()
        with patch('arc.job.adapter.submit_job', return_value=('running', '12345')) as submit:
            job.execute()
        submit.assert_called_once()
        job.download_files()
        saved = job.as_dict()
        saved.pop('species_labels')
        restored = job_factory(**saved, species=[self.species])
        self.assertEqual(restored.local_path_to_output_file, path)
        self.assertFalse(os.path.exists(path + '.old'))
        with open(path) as handle:
            self.assertEqual(handle.read(), old_text)

    def test_repeated_move_replaces_old_and_leaves_other_files(self):
        for software in ('xtb', 'torchani', 'openbabel'):
            with self.subTest(software=software):
                self.new_project()
                self.run_arc(software, ('conf_opt', 'opt'))
                job = self.same_conformer()
                path = job.local_path_to_output_file
                sentinel = os.path.join(job.local_path, 'unrelated.txt')
                with open(sentinel, 'w') as handle:
                    handle.write('keep this file\n')
                self.outputs, self.exit_code = {'conf_opt': None}, 0
                for old_text in ('first output\n', 'second output\n'):
                    with open(path, 'w') as handle:
                        handle.write(old_text)
                    with self.stand_ins():
                        job.execute()
                    self.assertEqual(job.job_status[1]['status'], 'errored')
                    self.assertEqual(job.local_path_to_output_file, path)
                    self.assertFalse(os.path.exists(path))
                    with open(path + '.old') as handle:
                        self.assertEqual(handle.read(), old_text)
                    with open(sentinel) as handle:
                        self.assertEqual(handle.read(), 'keep this file\n')

    def test_scan_moves_both_outputs(self):
        from arc.job.factory import job_factory
        self.run_arc('xtb', ('sp',), species=ETHANOL)
        job = job_factory(job_adapter='xtb', execution_type='incore', job_type='scan',
                          project='probe', project_directory=self.project_directory, species=[self.species],
                          xyz=self.species.get_xyz(), level=self.level, torsions=[[0, 1, 2, 8]], rotor_index=0)
        paths = [job.local_path_to_output_file, os.path.join(job.local_path, 'xtbscan.log')]
        for path, text in zip(paths, (XTB_SCAN, XTB_SCAN_LOG)):
            with open(path, 'w') as handle:
                handle.write(text)
        self.outputs, self.exit_code = {'scan': None}, 0
        with self.stand_ins():
            job.execute()
        self.assertEqual(job.job_status[1]['status'], 'errored')
        for path, text in zip(paths, (XTB_SCAN, XTB_SCAN_LOG)):
            self.assertFalse(os.path.exists(path))
            with open(path + '.old') as handle:
                self.assertEqual(handle.read(), text)

    def test_a_frequency_job_does_not_read_an_old_spectrum(self):
        """A spectrum that an earlier run left beside the log cannot stand in for frequencies that the new log lacks."""
        good, bad = (xtb_optfreq(WATER, freqs) for freqs in ([0.0] * 6 + [1570.52, 3610.71, 3616.27], []))
        for kind in ('freq', 'optfreq'):
            with self.subTest(kind=kind):
                self.new_project()
                self.run_arc('xtb', ('sp',), species=('O', WATER))
                self.outputs = {'freq': good, 'opt': good}
                with self.record(), self.stand_ins():
                    self.scheduler.run_job(label='spc', xyz=WATER, level_of_theory=self.level, job_type=kind,
                                           job_adapter='xtb')
                job = next(iter(self.scheduler.job_dict['spc'][kind].values()))
                self.assertEqual(job.job_status[1]['status'], 'done')
                path = os.path.join(job.local_path, 'vibspectrum')

                def write_spectrum():
                    with open(path, 'w') as handle:
                        handle.write(XTB_WATER_SPECTRUM)

                write_spectrum()
                self.outputs = {'freq': bad, 'opt': bad}
                with self.record(), self.stand_ins():
                    job.execute()
                self.assertEqual((job.job_status[1]['status'], job.job_status[1]['error']),
                                 ('errored', 'Incomplete frequencies'))
                self.assertFalse(os.path.exists(path))
                with open(path + '.old') as handle:
                    self.assertEqual(handle.read(), XTB_WATER_SPECTRUM)

                start_program = self.start_program

                def start(folder, file_name):
                    write_spectrum()
                    return start_program(folder, file_name)

                with self.record(), self.stand_ins(), patch.object(self, 'start_program', new=start):
                    job.execute()
                self.assertEqual(job.job_status[1]['status'], 'done', 'The spectrum of this run was not read')

    def test_a_frequency_job_does_not_read_old_normal_modes(self):
        """Modes that an earlier run left beside the log do not go with the new frequencies of a run that wrote none."""
        old_modes = read('normal_mode', 'HO2', 'g98.out')
        xyz = parse_geometry(os.path.join(ARC_TESTING_PATH, 'normal_mode', 'HO2', 'g98.out'))
        old, new = [1224.98, 1355.27, 3158.76], [1111.11, 1444.44, 3333.33]
        for kind in ('freq', 'optfreq'):
            with self.subTest(kind=kind):
                self.new_project()
                self.run_arc('xtb', ('sp',), species=('[O]O', xyz))
                self.outputs = dict.fromkeys(('freq', 'opt'), xtb_optfreq(xyz, [0.0] * 6 + old))
                with self.record(), self.stand_ins():
                    self.scheduler.run_job(label='spc', xyz=xyz, level_of_theory=self.level, job_type=kind,
                                           job_adapter='xtb')
                job = next(iter(self.scheduler.job_dict['spc'][kind].values()))
                log_path, path = job.local_path_to_output_file, os.path.join(job.local_path, 'g98.out')
                with open(path, 'w') as handle:
                    handle.write(old_modes)
                np.testing.assert_allclose(parser.parse_normal_mode_displacement(log_path)[0], old, atol=0.01)

                self.outputs = dict.fromkeys(('freq', 'opt'), xtb_optfreq(xyz, [0.0] * 6 + new))
                with self.record(), self.stand_ins():
                    job.execute()
                self.assertEqual((job.job_status[1]['status'], job.job_status[1]['error']), ('done', ''))
                self.assertEqual(list(parser.parse_frequencies(log_path)), new)
                freqs, modes = parser.parse_normal_mode_displacement(log_path)
                self.assertIsNone(modes, f'The modes of an earlier run, at {freqs}, were read')
                self.assertIsNone(parser.parse_geometry_in_normal_mode_frame(log_path))
                self.assertFalse(os.path.exists(path))
                with open(path + '.old') as handle:
                    self.assertEqual(handle.read(), old_modes)

    def test_a_queue_job_that_runs_incore_gets_the_same_check(self):
        """The queue fallback records a failed check in the job's status, and does not raise."""
        for software, bad in (('torchani', ANI_GEOMETRY), ('openbabel', OB_GEOMETRY)):
            for output, status, error in ((bad, 'errored', 'Missing or non-finite energy'),
                                          (GOOD[software]['conf_opt'], 'done', '')):
                with self.subTest(software=software, status=status):
                    self.new_project()
                    self.run_arc(software, ('conf_opt', 'opt'))
                    job = self.same_conformer('queue')
                    self.outputs = {'conf_opt': output}
                    with self.record(), self.stand_ins():
                        job.execute()
                    self.assertTrue(job.determine_job_status())
                    self.assertEqual(job.job_status[0], 'done')
                    self.assertEqual((job.job_status[1]['status'], job.job_status[1]['error']), (status, error))

    def test_restart_after_move_before_output_restarts_job(self):
        """ARC is killed after it moved an old output and before the new one is there. A restart runs the job."""
        for software in ('xtb', 'torchani', 'openbabel'):
            with self.subTest(software=software):
                self.new_project()
                self.run_arc(software, ('opt',), outputs={'opt': XTB_CRASH if software == 'xtb' else ANI_ERROR})
                self.assertIsNone(self.output['convergence'])
                saved = read_yaml_file(self.scheduler.restart_path)
                previous = next(iter(self.scheduler.job_dict['spc']['opt'].values()))
                folder = os.path.join(os.path.dirname(previous.local_path), f'opt_a{previous.job_num + 1}')
                os.makedirs(folder, exist_ok=True)
                path = os.path.join(folder, os.path.basename(previous.local_path_to_output_file))
                old_text = GOOD[software]['opt']
                with open(path, 'w') as handle:
                    handle.write(old_text)
                cuts = []

                def cut(folder, file_name):
                    self.assertEqual(os.path.join(folder, file_name), path)
                    self.assertFalse(os.path.exists(path))
                    with open(path + '.old') as handle:
                        self.assertEqual(handle.read(), old_text)
                    cuts.append(path)
                    raise _Killed

                with patch.object(self, 'start_program', new=cut):
                    self.run_arc(software, ('opt',), restart=saved, expect=_Killed)
                self.assertEqual(cuts, [path])
                saved = read_yaml_file(self.scheduler.restart_path)
                self.assertIsNone(saved['output']['spc']['convergence'])
                self.run_arc(software, ('opt',), restart=saved)
                self.assertEqual(len(self.started), 1)
                restored = next(iter(self.scheduler.job_dict['spc']['opt'].values()))
                self.assertEqual(restored.local_path_to_output_file, path)
                self.assertEqual(restored.job_status[1]['status'], 'done')
                self.assertIs(self.output['convergence'], True)

    def test_written_linear_xtb_frequency_control(self):
        """
        Written CO2 output, not an installed-xTB run: four modes are 3N-5. Its end line is written by hand too, since
        for a linear molecule xTB 6.3.3 aborts before that line unless its symmetry search is skipped.
        """
        xyz = str_to_xyz('O 0 0 -1.16\nC 0 0 0\nO 0 0 1.16')
        written = (' x T B version 6.3.3\n eigval : 0.0 0.0 0.0 0.0 0.0 650.0 651.0 1300.0 2400.0\n'
                   ' finished run on written fixture\n')
        self.run_arc('xtb', ('freq',), species=('O=C=O', xyz), outputs={'freq': written}, exit_code=0)
        job = next(iter(self.scheduler.job_dict['spc']['freq'].values()))
        self.assertEqual(job.job_status[1]['status'], 'done', job.job_status[1])
        self.assertEqual(list(self.species.freqs), [650.0, 651.0, 1300.0, 2400.0])
        self.assertIs(self.output['convergence'], True)


class _ConformerSelectionTrace:
    """Observe real parse/selection calls without replacing Scheduler methods."""

    def __init__(self):
        self.events = []

    def __call__(self, frame, event, result):
        if event not in ('call', 'return') or not frame.f_code.co_filename.endswith('/arc/scheduler.py'):
            return
        name = frame.f_code.co_name
        if name not in ('parse_conformer', 'determine_most_stable_conformer', 'run_opt_job'):
            return
        scheduler, label = frame.f_locals['self'], frame.f_locals['label']
        species = scheduler.species_dict[label]
        row = {'event': event, 'function': name, 'energies': list(species.conformer_energies),
               'chosen': species.most_stable_conformer}
        if name == 'parse_conformer':
            job = frame.f_locals['job']
            row.update(kind=job.job_type, index=frame.f_locals['i'], status=job.job_status[1]['status'],
                       times_rerun=job.times_rerun)
        self.events.append(row)

    @contextlib.contextmanager
    def active(self):
        previous = sys.getprofile()
        sys.setprofile(self)
        try:
            yield
        finally:
            sys.setprofile(previous)


class TestConformerSPSelection(queue_probe._FakeQueueTestCase):
    def run_conformers(self):
        xyz = parse_geometry(os.path.join(queue_probe.LOGS, 'N2H4_opt.out'))
        other = dict(xyz, coords=tuple(tuple(1.01 * x for x in row) for row in xyz['coords']))
        species = ARCSpecies(label='N2H4', smiles='NN', xyz=[xyz, other])
        opt = Level(method='wb97xd', basis='def2svp', software='gaussian')
        sp = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        kinds = {k: k in ('conf_opt', 'conf_sp', 'opt') for k in JOB_TYPES}
        self.scheduler = Scheduler.__new__(Scheduler)
        self.trace = _ConformerSelectionTrace()
        with self.assertLogs('arc', level=logging.INFO) as captured, self.trace.active():
            self.scheduler.__init__(project='gate', species_list=[species],
                                    ess_settings={'gaussian': ['local']}, composite_method=None,
                                    conformer_opt_level=opt, conformer_sp_level=sp, opt_level=opt,
                                    freq_level=sp, sp_level=sp, scan_level=sp, ts_guess_level=opt,
                                    orbitals_level=sp, project_directory=self.project_directory,
                                    job_types=kinds, restart_dict={}, dont_gen_confs=['N2H4'])
        self.records = captured.records
        self.species = species
        self.output = self.scheduler.output['N2H4']

    def observe(self, case):
        jobs = [job for group in self.scheduler.job_dict['N2H4'].values() for job in group.values()]
        row = {'case': case, 'energies': self.species.conformer_energies,
               'chosen': self.species.most_stable_conformer, 'output': self.output,
               'running': self.scheduler.running_jobs,
               'starts': [job.name for job in self.queue.accepted],
               'optimization_jobs': [job.job_name for job in jobs if job.job_type == 'opt'],
               'events': self.trace.events,
               'warnings': [record.getMessage() for record in self.records if record.levelno == logging.WARNING],
               'jobs': [{'name': job.job_name, 'kind': job.job_type, 'status': job.job_status,
                         'times_rerun': job.times_rerun} for job in jobs]}
        return row

    def test_1_one_terminal_failure(self):
        self.new_run(plan={'conf_opt_0': [('good', 1)], 'conf_opt_1': [('high', 1)],
                           'conf_sp_0': [('crash', 1)] * 20, 'conf_sp_1': [('high', 1)]})
        self.run_conformers()
        row = self.observe('one_terminal')
        self.assertIsNone(row['energies'][0])
        self.assertEqual(row['chosen'], 1)
        self.assertEqual(len(row['optimization_jobs']), 1)
        job = next(iter(self.scheduler.job_dict['N2H4']['opt'].values()))
        self.assertTrue(almost_equal_coords(job.xyz, self.species.conformers[1]))
        warnings = [line for line in row['warnings'] if 'not part of the selection' in line]
        self.assertEqual(warnings, ['N2H4 conformer 0 is not part of the selection because its SP job failed.'])
        self.assertTrue(row['output']['errors'])
        self.assertIs(row['output']['convergence'], True)

    def test_2_failed_resent_good(self):
        self.new_run(plan={'conf_opt_0': [('good', 1)], 'conf_opt_1': [('high', 1)],
                           'conf_sp_0': [('crash', 1), ('good', 1)], 'conf_sp_1': [('high', 1)]})
        self.run_conformers()
        row = self.observe('retry_good')
        failed_returns = [event for event in row['events'] if event['event'] == 'return'
                          and event['function'] == 'parse_conformer' and event.get('kind') == 'conf_sp'
                          and event.get('status') == 'errored']
        self.assertTrue(failed_returns)
        for event in failed_returns:
            self.assertIsNotNone(event['energies'][0])
        self.assertEqual(sum(name == 'conf_sp_0' for name in row['starts']), 2)
        self.assertTrue(all(job.job_status[1]['status'] == 'done'
                            for job in self.scheduler.job_dict['N2H4']['conf_sp'].values()))
        self.assertFalse(any('not part of the selection' in line for line in row['warnings']))
        self.assertEqual(row['chosen'], 0)
        self.assertEqual(row['output']['errors'], '')
        self.assertIs(row['output']['convergence'], True)

    def assert_conformer_1_is_used_at_its_opt_energy(self, row):
        """The species converged from conformer 1, whose optimization ran once, and one warning says why."""
        level = self.scheduler.conformer_opt_level.simple()
        self.assertEqual(row['energies'][1], parse_e_elect(os.path.join(queue_probe.LOGS, 'N2H4_opt.out')))
        self.assertEqual(row['chosen'], 1)
        self.assertEqual([name for name in row['starts'] if name.startswith('conf_opt_1')], ['conf_opt_1'])
        self.assertEqual(len(row['optimization_jobs']), 1)
        job = next(iter(self.scheduler.job_dict['N2H4']['opt'].values()))
        self.assertTrue(almost_equal_coords(job.xyz, self.species.conformers[1]))
        self.assertEqual([line for line in row['warnings'] if 'single-point' in line],
                         [f'Every conformer single-point job of N2H4 failed. Its conformers are ranked by the energies '
                          f'of their optimizations, at the {level} level.'])
        self.assertFalse(any('No conformer converged' in record.getMessage() for record in self.records))
        self.assertIs(row['output']['convergence'], True)
        self.assertEqual(row['running'], {})
        with open(os.path.join(self.project_directory, 'output', 'Species', 'N2H4', 'geometry', 'conformers',
                               'conformers_after_optimization.txt')) as f:
            self.assertEqual(f.readline(), f'Conformers for N2H4, optimized at the {level} level:\n')

    def test_3_all_failed_plain(self):
        """If every SP job fails, the energies of the optimizations rank the conformers. No optimization runs again."""
        self.new_run(plan={'conf_opt_0': [('high', 1)], 'conf_opt_1': [('good', 1)],
                           'conf_sp_0': [('crash', 1)] * 20, 'conf_sp_1': [('crash', 1)] * 20})
        self.run_conformers()
        row = self.observe('all_terminal_plain')
        self.assertEqual([name for name in row['starts'] if name.startswith('conf_opt')], ['conf_opt_0', 'conf_opt_1'])
        self.assertGreater(row['energies'][0], row['energies'][1])
        self.assert_conformer_1_is_used_at_its_opt_energy(row)

    def test_6_one_failed_in_its_optimization_and_the_other_in_its_single_point(self):
        """The conformer whose optimization ended well is used, though it has no SP energy."""
        self.new_run(plan={'conf_opt_0': [('crash', 1)] * 20, 'conf_opt_1': [('turned', 1)],
                           'conf_sp_1': [('crash', 1)] * 20})
        self.run_conformers()
        row = self.observe('one_opt_and_one_sp')
        self.assertIsNone(row['energies'][0])
        self.assert_conformer_1_is_used_at_its_opt_energy(row)

    def test_4_no_output_twice(self):
        """An SP job that leaves no output, and neither does its rerun, must not leave the opt energy behind."""
        self.new_run(plan={'conf_opt_0': [('good', 1)], 'conf_opt_1': [('high', 1)],
                           'conf_sp_0': [('none', 1)] * 20, 'conf_sp_1': [('high', 1)]})
        self.run_conformers()
        row = self.observe('no_output_twice')
        self.assertEqual([name.split('_a')[0] for name in row['starts']],
                         ['conf_opt_0', 'conf_opt_1', 'conf_sp_0', 'conf_sp_1', 'conf_sp_0', 'opt'])
        selections = [event for event in row['events'] if event['event'] == 'call'
                      and event['function'] == 'determine_most_stable_conformer']
        self.assertEqual(len(selections), 1)
        self.assertIsNone(selections[0]['energies'][0])
        self.assertIsNotNone(selections[0]['energies'][1])
        self.assertIsNone(row['energies'][0])
        warnings = [line for line in row['warnings'] if 'not part of the selection' in line]
        self.assertEqual(warnings, ['N2H4 conformer 0 is not part of the selection because its SP job failed.'])
        self.assertEqual(row['chosen'], 1)
        self.assertEqual(len(row['optimization_jobs']), 1)
        job = next(iter(self.scheduler.job_dict['N2H4']['opt'].values()))
        self.assertTrue(almost_equal_coords(job.xyz, self.species.conformers[1]))
        self.assertIs(row['output']['convergence'], True)

    def test_5_no_output_once_then_good(self):
        """An SP job that leaves no output once keeps its conformer, which gets the SP energy of the rerun.
        The opt energies prefer conformer 1, and the SP energies prefer conformer 0."""
        self.new_run(plan={'conf_opt_0': [('high', 1)], 'conf_opt_1': [('good', 1)],
                           'conf_sp_0': [('none', 1), ('good', 1)], 'conf_sp_1': [('high', 1)]})
        self.run_conformers()
        row = self.observe('no_output_once')
        self.assertEqual([name.split('_a')[0] for name in row['starts']],
                         ['conf_opt_0', 'conf_opt_1', 'conf_sp_0', 'conf_sp_1', 'conf_sp_0', 'opt'])
        good = parse_e_elect(os.path.join(queue_probe.LOGS, 'N2H4_opt.out'))
        selections = [event for event in row['events'] if event['event'] == 'call'
                      and event['function'] == 'determine_most_stable_conformer']
        self.assertEqual(len(selections), 1)
        self.assertEqual(selections[0]['energies'][0], good)
        self.assertGreater(selections[0]['energies'][1], good)
        self.assertFalse(any('not part of the selection' in line for line in row['warnings']))
        self.assertEqual(row['chosen'], 0)
        self.assertEqual(len(row['optimization_jobs']), 1)
        self.assertIs(row['output']['convergence'], True)
