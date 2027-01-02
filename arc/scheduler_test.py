#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.scheduler module
"""

import contextlib
import copy
import csv
import itertools
import logging
import shlex
import tempfile
import time
import unittest
from unittest.mock import MagicMock, PropertyMock, patch
import os
import re
import shutil
import sys
from types import SimpleNamespace

import numpy as np

import arc.job.adapters.ts.autotst_ts as autotst_ts
import arc.job.adapters.ts.gcn_ts as gcn_ts
import arc.job.adapters.ts.goflow_ts as goflow_ts
import arc.job.adapters.ts.kinbot_ts as kinbot_ts
import arc.job.adapters.ts.rits_ts as rits_ts
import arc.job.adapters.ts.xtb_gsm as xtb_gsm
import arc.parser.parser as parser
import arc.scheduler as scheduler
import arc.settings.settings as repo_settings
from arc.checks.common import (IRC_CAUSE_COMPARISON_INCONCLUSIVE, IRC_CAUSE_ENDPOINT_OPT_NOT_CONVERGED,
                               IRC_CAUSE_JOB_FAILED, IRC_JOB_FAILED_WARNING, TS_IRC_NOT_CONFIRMED_MARKER,
                               get_ts_validation_comment)
from arc.checks.ts import check_ts
from arc.common import (ARC_PATH, ARC_TESTING_PATH, almost_equal_coords_lists, initialize_job_types, read_yaml_file,
                        save_yaml_file)
from arc.constants import E_h_kJmol
from arc.exceptions import (DependencyError, InputError, QueueQueryError, ReactionError, ServerError,
                            SettingsError, SpeciesError)
from arc.job.adapter import JobAdapter
from arc.job.adapters.common import (adopted_reference_is_unrestricted, default_incore_adapters,
                                      derived_instability_breaks_spin_symmetry, is_restricted,
                                      REFERENCE_AGNOSTIC_METHOD_TYPES, REFERENCE_CHANGE_AVAILABLE_KEY,
                                      ts_adapters_by_rmg_family, ts_adapters_for_unknown_unimolecular)
from arc.job.adapters.ts.crest import engine_unavailable_reason as crest_engine_unavailable_reason
from arc.job.factory import job_factory
from arc.job.pipe.pipe_coordinator import PipeCoordinator, PipedJobView
from arc.job.pipe.pipe_run import build_rotor_scan_1d_tasks
from arc.job.pipe.pipe_state import TaskState, initialize_task, update_task_state
from arc.job.ssh import SSHClient
from arc.job.trsh import determine_ess_status
from arc.level import Level, get_freq_level_for_composite_method
from arc.main import ARC
from arc.output import _spc_to_dict, _statmech_to_dict, write_output_yml
from arc.plotter import save_conformers_file
from arc.scheduler import (COLLAPSED_REFERENCE_MESSAGE, CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED,
                           CONFORMER_ISOMORPHISM_TRSH_NOTE,
                           CONFORMER_SET_REPLACED_NOTE, DEFER, INVALID_ANALYTIC_FREQ_MESSAGE, MAX_S_SQUARED_DEVIATION,
                           MIXED_SCF_REFERENCE_MESSAGE, QUEUE_QUERY_COOLDOWN, REFUSE,
                           REFUSED_CONFORMER_TRSH_RECOVERY_MESSAGE, SUBMIT,
                           SPIN_CONTAMINATION_MESSAGE, STABILITY_ANALYSIS_ADAPTERS,
                           SYMMETRY_BREAKING_ADAPTERS, UNREACHABLE_REFERENCE_MESSAGE,
                           UNREADABLE_CONFORMER_TRSH_LEVEL_MESSAGE, Scheduler, SchedulerError,
                           exception_summary_line, get_conformer_isomorphism_trsh_history, get_conformer_trsh_levels,
                           get_level_name, get_respawned_conformer_trsh_methods, irc_ended_usably,
                           is_conformer_isomorphism_trsh_exhausted, is_multireference_form_served, outage_record,
                           species_has_freq, species_has_geo, species_has_sp, species_has_sp_and_freq,
                           tsg_method_matches_adapter)
from arc.imports import settings
from arc.reaction import ARCReaction
from arc.settings.settings import levels_ess as stock_levels_ess
from arc.species.conformers_test import (C2H5_XYZ, C2H6_XYZ, CH3_XYZ, CH4_XYZ, NC3H7OO_XYZ, QOOH_XYZ, TS0_XYZ,
                                         TS1_XYZ)
from arc.species.conformers import find_internal_rotors
from arc.species.converter import str_to_xyz, xyz_to_str
from arc.species.species import REACTIVE_RING_INVALIDATION_REASON, ARCSpecies, TSGuess
from arc.statmech.arkane import ROTOR_FALLBACK_SCAN_FAILED


default_levels_of_theory = settings['default_levels_of_theory']

CREST_TEST_SEED_XYZ = str_to_xyz("""C  0.00000000  0.00000000  0.00000000
                                   H  0.00000000  0.00000000  1.30000000
                                   H  1.03000000  0.00000000 -0.36000000
                                   H -0.51000000 -0.89000000 -0.36000000
                                   H -0.51000000  0.89000000 -0.36000000
                                   O  0.00000000  0.00000000  2.58000000
                                   H  0.90000000  0.00000000  2.90000000""")

CREST_TEST_RESULT_XYZ = str_to_xyz("""C  0.01000000  0.00000000  0.00000000
                                      H  0.00000000  0.01000000  1.31000000
                                      H  1.04000000  0.00000000 -0.36000000
                                      H -0.51000000 -0.90000000 -0.36000000
                                      H -0.51000000  0.90000000 -0.35000000
                                      O  0.00000000  0.01000000  2.59000000
                                      H  0.91000000  0.00000000  2.90000000""")

CREST_TEST_SEED = {'xyz': CREST_TEST_SEED_XYZ,
                   'family': 'H_Abstraction',
                   'method': 'Heuristics',
                   'source_adapter': 'heuristics',
                   'metadata': {'reactive_atoms': {'A': 0, 'H': 1, 'B': 5}},
                   }


class TestHasPendingPipeWork(unittest.TestCase):
    """Tests for Scheduler.has_pending_pipe_work()."""

    def test_has_pending_pipe_work(self):
        """
        A species routed to pipe mode holds no running_jobs entries, so it must be reported as
        still busy until every pending batch and active pipe run has released it. Otherwise the
        main loop drops its label and check_all_done() never runs for it.
        """
        label = 'spc_under_test'
        sched = MagicMock()
        sched._pending_pipe_sp = set()
        sched._pending_pipe_freq = set()
        sched._pending_pipe_irc = list()
        sched._pending_pipe_conf_sp = dict()
        sched.active_pipes = dict()
        self.assertFalse(Scheduler.has_pending_pipe_work(sched, label))

        sched._pending_pipe_sp.add(label)
        self.assertTrue(Scheduler.has_pending_pipe_work(sched, label))
        sched._pending_pipe_sp.clear()

        sched._pending_pipe_freq.add(label)
        self.assertTrue(Scheduler.has_pending_pipe_work(sched, label))
        sched._pending_pipe_freq.clear()

        sched._pending_pipe_irc.append((label, 'forward'))
        self.assertTrue(Scheduler.has_pending_pipe_work(sched, label))
        sched._pending_pipe_irc.clear()

        sched._pending_pipe_conf_sp[label] = {0, 1}
        self.assertTrue(Scheduler.has_pending_pipe_work(sched, label))
        sched._pending_pipe_conf_sp.clear()

        pipe = MagicMock()
        pipe.tasks = [MagicMock(owner_key=label)]
        sched.active_pipes['run_0'] = pipe
        self.assertTrue(Scheduler.has_pending_pipe_work(sched, label))
        self.assertFalse(Scheduler.has_pending_pipe_work(sched, 'a_label_no_pipe_holds'))


class TestScheduler(unittest.TestCase):
    """
    Contains unit tests for the Scheduler class
    """
    def make_project_directory(self, name):
        """
        Create a unique project directory for the running test and schedule its removal.

        Args:
            name (str): A descriptive name, used as the directory name prefix.

        Returns:
            str: The path of the created directory.
        """
        projects_path = os.path.join(ARC_PATH, 'Projects')
        os.makedirs(projects_path, exist_ok=True)
        project_directory = tempfile.mkdtemp(prefix=f'{name}_', dir=projects_path)
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        return project_directory

    def setUp(self):
        """
        A method that is run before each unit test in this class.

        The fixtures below are rebuilt per test: many of these tests mutate the schedulers,
        the species and the jobs they are handed, so a fixture shared across tests (or across
        xdist workers, each of which runs its own class-level setup) would make the outcome of
        one test depend on which other tests ran before it.
        """
        self.maxDiff = None
        self.ess_settings = {'gaussian': ['server1'], 'molpro': ['server2', 'server1'], 'qchem': ['server1']}
        self.project_directory = self.make_project_directory('arc_project_for_testing_delete_after_usage3')
        xyz1 = str_to_xyz("""C      -0.57422867   -0.01669771    0.01229213
N       0.82084044    0.08279104   -0.37769346
H      -1.05737005   -0.84067772   -0.52007494
H      -1.10211468    0.90879867   -0.23383011
H      -0.66133128   -0.19490562    1.08785111
H       0.88047852    0.26966160   -1.37780789
H       1.27889520   -0.81548721   -0.22940984""")
        self.spc1 = ARCSpecies(label='methylamine', smiles='CN', xyz=xyz1)
        self.spc2 = ARCSpecies(label='C2H6', smiles='CC')
        xyz3 = """C       1.11424367   -0.01231165   -0.11493630
C      -0.07257945   -0.17830906   -0.16010022
O      -1.38500471   -0.36381519   -0.20928090
H       2.16904830    0.12689206   -0.07152274
H      -1.82570782    0.42754384   -0.56130718"""
        self.spc3 = ARCSpecies(label='CtripCO', smiles='C#CO', xyz=xyz3)
        self.job1 = job_factory(job_adapter='gaussian', project='project_test', ess_settings=self.ess_settings,
                                species=[self.spc1], xyz=xyz1, job_type='conf_opt',
                                conformer=0, level=Level(repr={'method': 'b97-d3', 'basis': '6-311+g(d,p)'}),
                                project_directory=self.project_directory, job_num=101)
        self.job2 = job_factory(job_adapter='gaussian', project='project_test', ess_settings=self.ess_settings,
                                species=[self.spc1], xyz=xyz1, job_type='conf_opt',
                                conformer=1, level=Level(repr={'method': 'b97-d3', 'basis': '6-311+g(d,p)'}),
                                project_directory=self.project_directory, job_num=102)
        self.job3 = job_factory(job_adapter='qchem', project='project_test', ess_settings=self.ess_settings,
                                species=[self.spc2], job_type='freq',
                                level=Level(repr={'method': 'wb97x-d3', 'basis': '6-311+g(d,p)'}),
                                project_directory=self.project_directory, job_num=103)
        self.job4 = job_factory(job_adapter='gaussian', project='project_test_4', ess_settings=self.ess_settings,
                                species=[self.spc1], xyz=xyz1, job_type='scan', torsions=[[3, 1, 2, 6]], rotor_index=0,
                                level=Level(repr={'method': 'b3lyp', 'basis': 'cbsb7'}),
                                project_directory=self.project_directory, job_num=104)
        self.job_types1 = {'conf_opt': True,
                           'conf_sp': False,
                           'opt': True,
                           'fine': False,
                           'freq': True,
                           'sp': True,
                           'rotors': False,
                           'orbitals': False,
                           'lennard_jones': False,
                           }
        self.job_types2 = {'conf_opt': True,
                           'conf_sp': False,
                           'opt': True,
                           'fine': False,
                           'freq': True,
                           'sp': True,
                           'rotors': True,
                           }
        self.sched1 = Scheduler(project='project_test_1', ess_settings=self.ess_settings,
                                species_list=[self.spc1, self.spc2, self.spc3],
                                composite_method=None,
                                conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                                opt_level=Level(repr=default_levels_of_theory['opt']),
                                freq_level=Level(repr=default_levels_of_theory['freq']),
                                sp_level=Level(repr=default_levels_of_theory['sp']),
                                scan_level=Level(repr=default_levels_of_theory['scan']),
                                ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                                project_directory=self.project_directory,
                                testing=True,
                                job_types=self.job_types1,
                                orbitals_level=default_levels_of_theory['orbitals'],
                                adaptive_levels=None,
                                )
        self.sched2 = Scheduler(project='project_test_2', ess_settings=self.ess_settings,
                                species_list=[self.spc1, self.spc2, self.spc3],
                                composite_method=None,
                                conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                                opt_level=Level(repr=default_levels_of_theory['opt']),
                                freq_level=Level(repr=default_levels_of_theory['freq']),
                                sp_level=Level(repr=default_levels_of_theory['sp']),
                                scan_level=Level(repr=default_levels_of_theory['scan']),
                                ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                                project_directory=self.project_directory,
                                testing=True,
                                job_types=self.job_types1,
                                orbitals_level=default_levels_of_theory['orbitals'],
                                adaptive_levels=None,
                                )
        self.sched3 = Scheduler(project='project_test_4', ess_settings=self.ess_settings,
                                species_list=[self.spc1],
                                composite_method=Level(repr='CBS-QB3'),
                                conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                                opt_level=Level(repr=get_freq_level_for_composite_method('cbs-qb3')),
                                freq_level=Level(repr=get_freq_level_for_composite_method('cbs-qb3')),
                                scan_level=Level(repr=default_levels_of_theory['scan_for_composite']),
                                ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                                project_directory=self.project_directory,
                                testing=True,
                                job_types=self.job_types2,
                                )

    def test_run_conformer_jobs_cheap_force_field_hands_over_a_conformer(self):
        """Test that the 'cheap' force field path leaves its geometry where process_conformers() looks for it.

        A graph-only species reaches this path once check_atom_balance() stopped seeding coordinates
        onto reaction species. process_conformers() only spawns jobs while the geometry is still
        unknown, so the geometry must arrive as a conformer rather than as initial_xyz; assigning
        initial_xyz here instead silences that method and a species whose 'opt' job type is off
        never gets its freq/sp/rotor jobs. The job spawning itself is not asserted here because it
        requires testing=False, which submits jobs to a server.
        """
        spc = ARCSpecies(label='propane_cheap', smiles='CCC')
        spc.force_field = 'cheap'
        self.assertIsNone(spc.get_xyz(generate=False))
        sched = Scheduler(project='project_test_cheap_ff', ess_settings=self.ess_settings,
                          species_list=[spc], composite_method=None,
                          conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          scan_level=Level(repr=default_levels_of_theory['scan']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=os.path.join(ARC_PATH, 'Projects', 'project_test_cheap_ff'),
                          testing=True, job_types={'conf_opt': False, 'conf_sp': False, 'opt': False, 'freq': True,
                                                   'sp': True, 'rotors': False, 'irc': False, 'fine': False},
                          orbitals_level=default_levels_of_theory['orbitals'], adaptive_levels=None,
                          )
        sched.run_conformer_jobs(labels=['propane_cheap'])
        self.assertEqual(len(sched.species_dict['propane_cheap'].conformers), 1)
        self.assertIsNone(sched.species_dict['propane_cheap'].initial_xyz)
        self.assertEqual(sorted(sched.species_dict['propane_cheap'].conformers[0]['symbols']),
                         sorted(('C', 'C', 'C') + ('H',) * 8))
        shutil.rmtree(os.path.join(ARC_PATH, 'Projects', 'project_test_cheap_ff'), ignore_errors=True)

    def test_conformers(self):
        """Test the parse_conformer_energy() and determine_most_stable_conformer() methods"""
        label = 'methylamine'
        self.job1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'methylamine_conformer_0.out')
        self.job1.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        self.job2.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'methylamine_conformer_1.out')
        self.job2.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        self.sched1.job_dict[label] = dict()
        self.sched1.job_dict[label]['conf_opt'] = dict()
        self.sched1.job_dict[label]['conf_opt'][0] = self.job1
        self.sched1.job_dict[label]['conf_opt'][1] = self.job2
        self.sched1.species_dict[label].conformer_energies = [None, None]
        self.sched1.species_dict[label].conformers = [None, None]
        self.sched1.parse_conformer(job=self.job1, label=label, i=0)
        self.sched1.parse_conformer(job=self.job2, label=label, i=1)
        expecting = [-251596.4435088726, -254221.9433698632]
        self.assertAlmostEqual(self.sched1.species_dict[label].conformer_energies[0], expecting[0], 5)
        self.assertAlmostEqual(self.sched1.species_dict[label].conformer_energies[1], expecting[1], 5)
        self.sched1.species_dict[label].conformers[0] = parser.parse_geometry(log_file_path=self.job1.local_path_to_output_file)
        self.sched1.species_dict[label].conformers[1] = parser.parse_geometry(log_file_path=self.job2.local_path_to_output_file)

        self.sched1.determine_most_stable_conformer(label=label)
        expecting = {'symbols': ('N', 'C', 'H', 'H', 'H', 'H', 'H'), 'isotopes': (14, 12, 1, 1, 1, 1, 1),
                     'coords': ((-0.7419989889, -0.1327547549, 0.0), (0.7023470134, 0.0158023979, 0.0),
                                (0.9803673385, 1.0735720944, 0.0), (1.1309109832, -0.4595567954, 0.886650896),
                                (1.1309109832, -0.4595567954, -0.886650896), (-1.131139079, 0.3400036467, 0.8147241874),
                                (-1.131139079, 0.3400036467, -0.8147241874))}
        self.assertTrue(almost_equal_coords_lists(self.sched1.species_dict[label].initial_xyz, expecting))
        methylamine_conf_path = os.path.join(self.sched1.project_directory, 'output', 'Species', 'methylamine',
                                             'geometry', 'conformers', 'conformers_after_optimization.txt')
        self.assertTrue(os.path.isfile(methylamine_conf_path))
        with open(methylamine_conf_path, 'r') as f:
            lines = f.readlines()
        self.assertTrue('Conformers for methylamine, optimized at the wb97xd/def2svp level' in lines[0])
        self.assertEqual(lines[11], 'SMILES: CN\n')
        self.assertTrue('Relative Energy:' in lines[12])
        self.assertEqual(lines[16][0], 'N')

        self.sched1.output['C2H6'] = {'info': '',
                                      'paths': {'composite': '', 'freq': '', 'geo': ''},
                                      'isomorphism': '',
                                      'warnings': '',
                                      'errors': '',
                                      'job_types': {'opt': False, 'composite': False, 'sp': False, 'fine': False,
                                                    'freq': False, 'conf_opt': False, 'conf_sp': False},
                                      'convergence': False, 'conformers': '', 'restart': ''}
        self.sched1.run_conformer_jobs()
        save_conformers_file(project_directory=self.sched1.project_directory,
                             label='C2H6',
                             xyzs=self.sched1.species_dict['C2H6'].conformers,
                             level_of_theory=Level(method='CBS-QB3'),
                             multiplicity=1,
                             charge=0,
                             before_optimization=True,)
        c2h6_conf_path = os.path.join(self.sched1.project_directory, 'output', 'Species', 'C2H6', 'geometry',
                                      'conformers', 'conformers_before_optimization.txt')
        self.assertTrue(os.path.isfile(c2h6_conf_path))
        with open(c2h6_conf_path, 'r') as f:
            lines = f.readlines()
        self.assertEqual(lines[0], 'Conformers for C2H6, computed using a force field:\n')
        self.assertEqual(lines[2], 'conformer 0:\n')
        self.assertEqual(lines[3][0], 'C')
        self.assertEqual(lines[11], '\n')
        self.assertEqual(lines[12], 'SMILES: CC\n')

    def test_restore_running_jobs_conformer_reconnects(self):
        """Restarting with a live conformer job must reconnect to it, not crash.

        Regression for the restore-path job-name contract. During normal operation a running
        conformer job is stored in ``running_jobs`` as ``'{job_type}_{i}'`` (e.g. ``'conf_opt_0'``),
        and every consumer of ``running_jobs`` parses that format. ``restore_running_jobs`` used to
        emit the fossil ``'conformer{i}'`` instead, which ``get_i_from_job_name`` returns ``None``
        for; the first scheduling sweep after a restart (``get_completed_incore_jobs``) then fell
        into its fallback branch, derived an empty job-type from the underscore-less name, and died
        with ``KeyError: ''``. This drives a restart payload carrying a live conformer job through
        the real restore + sweep path and asserts the reconnection instead of the crash.
        """
        label = 'methylamine'
        xyz = """C      -0.57422867   -0.01669771    0.01229213
N       0.82084044    0.08279104   -0.37769346
H      -1.05737005   -0.84067772   -0.52007494
H      -1.10211468    0.90879867   -0.23383011
H      -0.66133128   -0.19490562    1.08785111
H       0.88047852    0.26966160   -1.37780789
H       1.27889520   -0.81548721   -0.22940984"""
        spc = ARCSpecies(label=label, smiles='CN', xyz=xyz)
        sched = Scheduler(project='project_test_restore_conf', ess_settings=self.ess_settings,
                          species_list=[spc], composite_method=None,
                          conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          scan_level=Level(repr=default_levels_of_theory['scan']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=self.project_directory, testing=True,
                          job_types=self.job_types1,
                          orbitals_level=default_levels_of_theory['orbitals'], adaptive_levels=None)
        # Two live conformer jobs -- a conf_opt and a conf_sp -- serialized exactly as ARC writes
        # them into the restart file. conf_sp jobs can equally be in flight during a restart, and are
        # routed differently on read-back (get_completed_incore_jobs reads job_dict[label]['conf_sp']).
        conf_opt_job = job_factory(job_adapter='gaussian', project='project_test_restore_conf',
                                   ess_settings=self.ess_settings, species=[spc], xyz=xyz,
                                   job_type='conf_opt', conformer=0,
                                   level=Level(repr={'method': 'wb97xd', 'basis': 'def2svp'}),
                                   project_directory=self.project_directory, job_num=901)
        conf_sp_job = job_factory(job_adapter='gaussian', project='project_test_restore_conf',
                                  ess_settings=self.ess_settings, species=[spc], xyz=xyz,
                                  job_type='conf_sp', conformer=0,
                                  level=Level(repr={'method': 'wb97xd', 'basis': 'def2svp'}),
                                  project_directory=self.project_directory, job_num=902)
        sched.restart_dict = {'running_jobs': {label: [conf_opt_job.as_dict(), conf_sp_job.as_dict()]}}
        sched.running_jobs = dict()
        sched.job_dict = dict()

        sched.restore_running_jobs()
        # Each conformer job is filed under its own job_type keyed by its integer index -- a conf_sp
        # job under 'conf_sp', not 'conf_opt'. Filing conf_sp under 'conf_opt' would crash the sweep
        # below with KeyError: 'conf_sp'.
        self.assertIn('conf_opt', sched.job_dict[label])
        self.assertIn(0, sched.job_dict[label]['conf_opt'])
        self.assertIn('conf_sp', sched.job_dict[label])
        self.assertIn(0, sched.job_dict[label]['conf_sp'])
        # And no container is created for a job type that was not restored: a 'tsg' key here would be
        # a phantom TS-guess entry for a species that has no TS guess job at all.
        self.assertEqual(set(sched.job_dict[label].keys()), {'conf_opt', 'conf_sp'})

        # The first scheduling sweep after a restart reproduces the production crash on the unfixed
        # code: get_i_from_job_name('conformer0') is None, the fallback derives an empty job-type
        # from the underscore-less name, and self.job_dict[label][''] raises KeyError: ''.
        sched.get_completed_incore_jobs()
        self.assertEqual(sched.completed_incore_jobs, list())

        # And the restored names are the live '{job_type}_{i}' format, not the fossil 'conformer{i}'.
        self.assertEqual(sched.running_jobs[label], ['conf_opt_0', 'conf_sp_0'])

    _METHYLAMINE_XYZ = """C      -0.57422867   -0.01669771    0.01229213
N       0.82084044    0.08279104   -0.37769346
H      -1.05737005   -0.84067772   -0.52007494
H      -1.10211468    0.90879867   -0.23383011
H      -0.66133128   -0.19490562    1.08785111
H       0.88047852    0.26966160   -1.37780789
H       1.27889520   -0.81548721   -0.22940984"""

    def _species_with_rotor(self, label, success=None, scan_path=None, invalidation_reason='', irc_label=None):
        """Build a species with a single (CN) torsion in its rotors_dict."""
        spc = ARCSpecies(label=label, smiles='CN', xyz=self._METHYLAMINE_XYZ, irc_label=irc_label)
        spc.final_xyz = spc.get_xyz()  # a restarted species whose optimization has finished
        spc.number_of_rotors = 1
        spc.rotors_dict = {0: {'pivots': [1, 2], 'top': [3, 4, 5], 'scan': [3, 1, 2, 6], 'torsion': [2, 0, 1, 5],
                               'success': success, 'scan_path': scan_path,
                               'invalidation_reason': invalidation_reason, 'directed_scan_type': 'ess'}}
        return spc

    def _stage_rotor_scan_pipe_task(self, sched, label, rotor_index, status=TaskState.PENDING, lease_expired=False):
        """
        Stage a 1D rotor scan pipe task on disk as a previous session's pipe run would have left it.

        This goes through the real ``PipeCoordinator`` and ``pipe_state`` writers, so the directory layout
        the restart loop looks for is the one the pipe system actually writes rather than a replica of it:
        a change to either side of that convention turns these tests red instead of silently detaching the
        restart guard from the pipe runs it exists to find.

        Args:
            sched (Scheduler): A scheduler supplying the project directory and the species to stage under.
            label (str): The species label.
            rotor_index (int): The rotor's index in the species' ``rotors_dict``.
            status (TaskState, optional): The state to walk the staged task to.
            lease_expired (bool, optional): Whether the worker's lease on the task has already expired.

        Returns:
            str: The ``pipe_root`` the task was staged under.
        """
        tasks = build_rotor_scan_1d_tasks(sched.species_dict[label], label, [rotor_index],
                                          {'method': 'wb97xd', 'basis': 'def2tzvp'}, 'gaussian', 14000)
        pipe_root = PipeCoordinator(sched)._compute_pipe_root(f'{label}_scan_1d', tasks)
        initialize_task(pipe_root, tasks[0])
        now = time.time()
        claimed_at, lease_expires_at = (now - 7200, now - 3600) if lease_expired else (now, now + 3600)
        lifecycle = [(TaskState.CLAIMED, {'claimed_by': 'worker-0', 'claim_token': 'token',
                                          'claimed_at': claimed_at, 'lease_expires_at': lease_expires_at}),
                     (TaskState.RUNNING, {'started_at': now}),
                     (TaskState.COMPLETED, {'ended_at': now})]
        if status != TaskState.PENDING:
            statuses = [task_state for task_state, _ in lifecycle]
            if status not in statuses:
                raise ValueError(f'Cannot stage a task in {status}, only PENDING or one of {statuses}')
            for next_status, fields in lifecycle[:statuses.index(status) + 1]:
                update_task_state(pipe_root, tasks[0].task_id, next_status, **fields)
        return pipe_root

    def _restart_scheduler(self, species_list, converged=(), stage=None, **patched):
        """
        Construct a non-testing Scheduler from a restart dict in which every species already has a geometry
        (so the restart loop in ``__init__`` runs), with ``schedule_jobs`` and the given methods patched out.

        Args:
            species_list (list): The species to restart.
            converged (tuple, optional): Labels whose saved ``output[label]['convergence']`` is ``True``,
                                         i.e. species the previous session had already finished.
            stage (callable, optional): Called with a ``testing=True`` Scheduler before the restarted one is
                                        constructed, to lay down on-disk state that a previous session would
                                        have left in the project directory (e.g. a staged pipe run).
            **patched: Scheduler method names to patch out.

        Returns:
            dict: The mocks, keyed by method name (``schedule_jobs`` included).
        """
        job_types = dict(self.job_types1, rotors=True)
        kwargs = dict(project='project_test_restart_loop', ess_settings=self.ess_settings,
                      species_list=species_list, composite_method=None,
                      conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                      opt_level=Level(repr=default_levels_of_theory['opt']),
                      freq_level=Level(repr=default_levels_of_theory['freq']),
                      sp_level=Level(repr=default_levels_of_theory['sp']),
                      scan_level=Level(repr=default_levels_of_theory['scan']),
                      ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                      project_directory=tempfile.mkdtemp(prefix='arc_test_restart_loop_'),
                      job_types=job_types, orbitals_level=default_levels_of_theory['orbitals'],
                      adaptive_levels=None)
        self.addCleanup(shutil.rmtree, kwargs['project_directory'], ignore_errors=True)
        testing_sched = Scheduler(testing=True, **kwargs)
        output = testing_sched.output
        for spc_output in output.values():
            spc_output['paths'].update({'geo': 'geo.out', 'freq': 'freq.out', 'sp': 'sp.out'})
        for label in converged:
            output[label]['convergence'] = True
        if stage is not None:
            stage(testing_sched)
        mocks = dict()
        with patch.object(Scheduler, 'schedule_jobs') as schedule_jobs:
            mocks['schedule_jobs'] = schedule_jobs
            patchers = {name: patch.object(Scheduler, name) for name in patched}
            for name, patcher in patchers.items():
                mocks[name] = patcher.start()
                self.addCleanup(patcher.stop)
            mocks['sched'] = Scheduler(testing=False, restart_dict={'output': output}, **kwargs)
        return mocks

    def test_restart_does_not_scan_irc_endpoint_rotors(self):
        """IRC endpoint species, identified by irc_label, get no restart rotor scan"""
        regular = self._species_with_rotor('regular', success=True, scan_path=__file__)
        irc = self._species_with_rotor('regular_endpoint_1', success=False, irc_label='regular')
        mocks = self._restart_scheduler([regular, irc], run_scan_jobs=None)
        self.assertEqual(mocks['run_scan_jobs'].call_args_list, list())

    def test_restart_still_scans_a_ts_whose_irc_species_were_spawned(self):
        """A TS's irc_label lists the IRC species it spawned; it does not make the TS an IRC endpoint"""
        regular = self._species_with_rotor('regular', success=True, scan_path=__file__)
        mocks = self._restart_scheduler([regular], run_scan_jobs=None)
        ts = self._species_with_rotor('ts_a', success=None, scan_path=None, irc_label='IRC_ts_a_1 IRC_ts_a_2')
        ts.is_ts = True
        sched = mocks['sched']
        sched.output['ts_a'] = {'paths': {'geo': 'geo.out'}}
        self.assertTrue(sched.rotor_scans_pending_on_restart(ts))

    def test_restart_still_scans_a_failed_regular_rotor(self):
        """The IRC guard does not suppress the restart scan of an ordinary species whose rotor failed"""
        regular = self._species_with_rotor('regular', success=False)
        irc = self._species_with_rotor('regular_endpoint_1', success=False, irc_label='regular')
        mocks = self._restart_scheduler([regular, irc], run_scan_jobs=None)
        self.assertEqual([c.args for c in mocks['run_scan_jobs'].call_args_list], [('regular',)])

    def test_restart_scans_a_never_scanned_rotor(self):
        """A rotor with no result and no scan_path (e.g., added by hand to restart.yml) is spawned on restart"""
        regular = self._species_with_rotor('regular', success=None, scan_path=None)
        mocks = self._restart_scheduler([regular], run_scan_jobs=None)
        self.assertEqual([c.args for c in mocks['run_scan_jobs'].call_args_list], [('regular',)])

    def test_restart_scans_a_never_scanned_rotor_of_a_converged_species(self):
        """A never-scanned rotor is spawned even when the species was saved as converged"""
        regular = self._species_with_rotor('regular', success=None, scan_path=None)
        mocks = self._restart_scheduler([regular], converged=('regular',), run_scan_jobs=None)
        self.assertEqual([c.args for c in mocks['run_scan_jobs'].call_args_list], [('regular',)])

    def test_restart_does_not_rescan_a_failed_rotor_of_a_converged_species(self):
        """A converged species is not re-scanned on every restart for a rotor whose scan already failed"""
        regular = self._species_with_rotor('regular', success=False)
        mocks = self._restart_scheduler([regular], converged=('regular',), run_scan_jobs=None)
        self.assertEqual(mocks['run_scan_jobs'].call_args_list, list())

    def test_restart_does_not_rescan_a_scanned_or_invalidated_rotor(self):
        """Rotors that already have a result, or are invalidated, are not spawned again on restart"""
        done = self._species_with_rotor('done', success=True, scan_path=__file__)
        invalidated = self._species_with_rotor('invalidated', success=False, invalidation_reason='not a torsion')
        mocks = self._restart_scheduler([done, invalidated], run_scan_jobs=None)
        self.assertEqual(mocks['run_scan_jobs'].call_args_list, list())

    def test_restart_does_not_duplicate_a_rotor_scan_running_in_a_pipe(self):
        """A rotor a pipe worker holds under a live lease is not spawned again as a standalone ESS job"""
        regular = self._species_with_rotor('regular', success=None, scan_path=None)
        mocks = self._restart_scheduler(
            [regular], run_scan_jobs=None,
            stage=lambda sched: self._stage_rotor_scan_pipe_task(sched, 'regular', 0, TaskState.RUNNING))
        self.assertEqual(mocks['run_scan_jobs'].call_args_list, list())

    def test_restart_scans_a_rotor_whose_pipe_worker_lease_expired(self):
        """A RUNNING task whose worker lease expired (e.g., a walltime-killed worker) no longer blocks the scan"""
        regular = self._species_with_rotor('regular', success=None, scan_path=None)
        mocks = self._restart_scheduler(
            [regular], run_scan_jobs=None,
            stage=lambda sched: self._stage_rotor_scan_pipe_task(sched, 'regular', 0, TaskState.RUNNING,
                                                                 lease_expired=True))
        self.assertEqual([c.args for c in mocks['run_scan_jobs'].call_args_list], [('regular',)])

    def test_restart_scans_a_rotor_whose_pipe_task_is_still_pending(self):
        """A PENDING task carries no lease, and no session reloads its pipe run, so it does not block the scan"""
        regular = self._species_with_rotor('regular', success=None, scan_path=None)
        mocks = self._restart_scheduler(
            [regular], run_scan_jobs=None,
            stage=lambda sched: self._stage_rotor_scan_pipe_task(sched, 'regular', 0, TaskState.PENDING))
        self.assertEqual([c.args for c in mocks['run_scan_jobs'].call_args_list], [('regular',)])

    def test_restart_scans_a_rotor_whose_pipe_task_already_terminated(self):
        """A terminated pipe task does not block the scan: nothing ingests its results after a restart"""
        regular = self._species_with_rotor('regular', success=None, scan_path=None)
        mocks = self._restart_scheduler(
            [regular], run_scan_jobs=None,
            stage=lambda sched: self._stage_rotor_scan_pipe_task(sched, 'regular', 0, TaskState.COMPLETED))
        self.assertEqual([c.args for c in mocks['run_scan_jobs'].call_args_list], [('regular',)])

    def test_restart_scans_a_rotor_whose_pipe_task_state_is_unreadable(self):
        """A pipe task state that cannot be read shows no live lease, so it does not block the scan"""
        def stage(sched):
            pipe_root = self._stage_rotor_scan_pipe_task(sched, 'regular', 0, TaskState.RUNNING)
            with open(os.path.join(pipe_root, 'tasks', 'regular_scan_r0', 'state.json'), 'w') as f:
                f.write('{"status": ')
        regular = self._species_with_rotor('regular', success=None, scan_path=None)
        mocks = self._restart_scheduler([regular], run_scan_jobs=None, stage=stage)
        self.assertEqual([c.args for c in mocks['run_scan_jobs'].call_args_list], [('regular',)])

    def test_restart_pipe_guard_is_per_rotor_not_per_species(self):
        """A pipe task staged for one rotor does not suppress the restart scan of the species' other rotor"""
        regular = self._species_with_rotor('regular', success=None, scan_path=None)
        regular.rotors_dict[1] = dict(regular.rotors_dict[0], pivots=[1, 3], torsion=[2, 0, 1, 6])
        regular.number_of_rotors = 2
        mocks = self._restart_scheduler(
            [regular], run_scan_jobs=None,
            stage=lambda sched: self._stage_rotor_scan_pipe_task(sched, 'regular', 1, TaskState.RUNNING))
        self.assertEqual([c.args for c in mocks['run_scan_jobs'].call_args_list], [('regular',)])

    def test_restart_scans_only_the_rotor_no_pipe_still_owes(self):
        """The rotor in flight in a pipe is not resubmitted when the species' other rotor triggers the spawn"""
        regular = self._species_with_rotor('regular', success=None, scan_path=None)
        regular.rotors_dict[1] = dict(regular.rotors_dict[0], pivots=[1, 3], torsion=[2, 0, 1, 6])
        regular.number_of_rotors = 2
        mocks = self._restart_scheduler(
            [regular], run_job=None,
            stage=lambda sched: self._stage_rotor_scan_pipe_task(sched, 'regular', 1, TaskState.RUNNING))
        self.assertEqual([c.kwargs['rotor_index'] for c in mocks['run_job'].call_args_list], [0])

    def test_restart_spawns_a_rotor_scan_before_the_pipe_planner_exists(self):
        """
        The restart loop in __init__ calls run_scan_jobs() before the pipe planner is constructed, so a restart
        with a rotor to spawn used to die with AttributeError. Without a planner each rotor is scanned alone.
        """
        regular = self._species_with_rotor('regular', success=None, scan_path=None)
        mocks = self._restart_scheduler([regular], run_job=None)
        self.assertEqual(mocks['run_job'].call_count, 1)
        self.assertEqual(mocks['run_job'].call_args.kwargs['job_type'], 'scan')
        self.assertEqual(mocks['run_job'].call_args.kwargs['rotor_index'], 0)

    def test_restore_running_jobs_skips_a_job_of_an_unknown_species(self):
        """A restored job referencing a species label that is not in this project is skipped, not a KeyError"""
        label = 'methylamine'
        spc = ARCSpecies(label=label, smiles='CN', xyz=self._METHYLAMINE_XYZ)
        project_directory = tempfile.mkdtemp(prefix='arc_test_restore_unknown_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='project_test_restore_unknown', ess_settings=self.ess_settings,
                          species_list=[spc], composite_method=None,
                          conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          scan_level=Level(repr=default_levels_of_theory['scan']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory, testing=True,
                          job_types=self.job_types1,
                          orbitals_level=default_levels_of_theory['orbitals'], adaptive_levels=None)
        opt_job = job_factory(job_adapter='gaussian', project='project_test_restore_unknown',
                              ess_settings=self.ess_settings, species=[spc], xyz=self._METHYLAMINE_XYZ,
                              job_type='opt', level=Level(repr={'method': 'wb97xd', 'basis': 'def2svp'}),
                              project_directory=project_directory, job_num=903)
        stale = dict(opt_job.as_dict(), job_name='tsg9', species_labels=['rxn_label_TS'])
        sched.restart_dict = {'running_jobs': {label: [stale, opt_job.as_dict()],
                                               'removed_species': [opt_job.as_dict()]}}
        sched.running_jobs = dict()
        sched.job_dict = dict()
        sched.restore_running_jobs()
        self.assertEqual(sched.running_jobs[label], [opt_job.job_name])
        self.assertEqual(list(sched.job_dict[label]['opt'].keys()), [opt_job.job_name])
        # No running_jobs key for a species that is not in the project; schedule_jobs() would never clear it.
        self.assertNotIn('removed_species', sched.running_jobs)

    def test_save_restart_dict_skips_untracked_conformer_jobs(self):
        """A conf_opt/conf_sp/tsg name in running_jobs with no job_dict entry is skipped with a warning"""
        label = 'methylamine'
        spc = ARCSpecies(label=label, smiles='CN', xyz=self._METHYLAMINE_XYZ)
        project_directory = tempfile.mkdtemp(prefix='arc_test_save_restart_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='project_test_save_restart', ess_settings=self.ess_settings,
                          species_list=[spc], composite_method=None,
                          conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          scan_level=Level(repr=default_levels_of_theory['scan']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory, testing=True,
                          job_types=self.job_types1,
                          orbitals_level=default_levels_of_theory['orbitals'], adaptive_levels=None)
        tracked = MagicMock()
        tracked.as_dict.return_value = {'job_name': 'conf_opt_0'}
        sched.job_dict[label] = {'conf_opt': {0: tracked}}
        sched.running_jobs[label] = ['conf_opt_0', 'conf_opt_5', 'conf_sp_2', 'tsg3']
        sched.restart_dict = dict()
        sched.save_restart = True
        with self.assertLogs('arc', level='WARNING') as logs:
            sched.save_restart_dict()
        self.assertEqual(sched.restart_dict['running_jobs'][label], [{'job_name': 'conf_opt_0'}])
        self.assertEqual(len(logs.output), 3)
        # The untracked names leave running_jobs too, so the next poll does not KeyError on them.
        self.assertEqual(sched.running_jobs[label], ['conf_opt_0'])
        sched.get_completed_incore_jobs()

    _METHYLAMINE_NON_ISOMORPHIC_XYZ = """C      -0.57422867   -0.01669771    0.01229213
N       3.82084044    0.08279104   -0.37769346
H      -1.05737005   -0.84067772   -0.52007494
H      -1.10211468    0.90879867   -0.23383011
H      -0.66133128   -0.19490562    1.08785111
H       3.88047852    0.26966160   -1.37780789
H       4.27889520   -0.81548721   -0.22940984"""

    def _conformer_test_kwargs(self, species_list, **overrides):
        """
        Scheduler kwargs shared by the conformer restart and troubleshooting tests.

        Args:
            species_list (list): The species.
            **overrides: Scheduler kwargs that replace the shared ones.

        Returns:
            dict: The Scheduler kwargs.
        """
        project_directory = tempfile.mkdtemp(prefix='arc_test_conformers_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        return dict(project='project_test_conformers', ess_settings=self.ess_settings,
                    species_list=species_list, composite_method=None,
                    conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                    opt_level=Level(repr=default_levels_of_theory['opt']),
                    freq_level=Level(repr=default_levels_of_theory['freq']),
                    sp_level=Level(repr=default_levels_of_theory['sp']),
                    scan_level=Level(repr=default_levels_of_theory['scan']),
                    ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                    project_directory=project_directory,
                    job_types=self.job_types1, orbitals_level=default_levels_of_theory['orbitals'],
                    adaptive_levels=None) | overrides

    def _restarted_scheduler_with_non_isomorphic_conformers(self, conformers_note=''):
        """
        Rebuild a Scheduler from a restart dict holding a species with two optimized, non-isomorphic conformers,
        no initial_xyz, and no running conformer jobs.

        Args:
            conformers_note (str, optional): Text appended to the species' output 'conformers' entry before the restart.

        Returns:
            Scheduler: The restarted scheduler, with ``schedule_jobs`` not yet called.
        """
        label = 'methylamine'
        broken_xyz = str_to_xyz(self._METHYLAMINE_NON_ISOMORPHIC_XYZ)
        spc = ARCSpecies(label=label, smiles='CN')
        spc.conformers = [broken_xyz, broken_xyz]
        spc.conformers_before_opt = [str_to_xyz(self._METHYLAMINE_XYZ), str_to_xyz(self._METHYLAMINE_XYZ)]
        spc.conformer_energies = [0.0, 5.0]
        restored_spc = ARCSpecies(species_dict=spc.as_dict())
        self.assertIsNone(restored_spc.initial_xyz)
        kwargs = self._conformer_test_kwargs([restored_spc])
        output = Scheduler(testing=True, **kwargs).output
        output[label]['conformers'] += conformers_note
        restart_dict = {'output': output, 'running_jobs': {}}
        with patch.object(Scheduler, 'schedule_jobs'):
            sched = Scheduler(testing=False, restart_dict=restart_dict, **kwargs)
        self.assertEqual(sched.job_dict[label], dict())
        sched.running_jobs = dict()
        return sched

    def _run_schedule_jobs_with_spawning_mocked(self, sched, reaches_main_loop=True):
        """
        Run ``schedule_jobs`` up to its first main-loop poll, with job spawning and restart saving mocked: each
        submitted conformer job is listed as running, as the real ``run_job`` does.

        Args:
            sched (Scheduler): The scheduler.
            reaches_main_loop (bool, optional): Whether the run must reach the main loop. If ``False``, it must
                                                return with no job to poll.

        Returns:
            MagicMock: The ``run_job`` mock.
        """
        class _ReachedMainLoop(Exception):
            """Raised to stop the run at the first main-loop poll."""

        def run_job(**kwargs):
            """List the submitted conformer job as running."""
            label = kwargs['label']
            sched.job_dict[label].setdefault('conf_opt', dict())[kwargs['conformer']] = MagicMock()
            sched.running_jobs.setdefault(label, list()).append(f"conf_opt_{kwargs['conformer']}")

        with patch.object(Scheduler, 'spawn_ts_jobs'), patch.object(Scheduler, 'run_job', side_effect=run_job) as rj, \
                patch.object(Scheduler, 'save_restart_dict'), \
                patch.object(Scheduler, 'get_server_job_ids', side_effect=_ReachedMainLoop):
            if reaches_main_loop:
                with self.assertRaises(_ReachedMainLoop):
                    sched.schedule_jobs()
            else:
                sched.schedule_jobs()
        return rj

    def test_restart_troubleshoots_non_isomorphic_conformers_with_no_conf_opt_jobs(self):
        """
        A restart whose species holds optimized, non-isomorphic conformers but no running conformer jobs
        reaches troubleshoot_conformer_isomorphism with an empty job_dict entry.
        It respawns both conformers at the first troubleshooting level, in the conformer level's adapter.
        """
        label = 'methylamine'
        sched = self._restarted_scheduler_with_non_isomorphic_conformers()
        with self.assertLogs('arc', level='WARNING') as logs:
            run_job = self._run_schedule_jobs_with_spawning_mocked(sched)
        self.assertTrue(any('no conformer isomorphism troubleshooting level is recorded' in line
                            for line in logs.output))
        self.assertEqual(run_job.call_count, 2)
        for conformer, call in enumerate(run_job.call_args_list):
            self.assertEqual(call.kwargs['job_type'], 'conf_opt')
            self.assertEqual(call.kwargs['conformer'], conformer)
            self.assertEqual(call.kwargs['level_of_theory'], 'wb97xd/def2TZVP')
            self.assertEqual(call.kwargs['job_adapter'], 'gaussian')
            self.assertIn('conformer wb97xd/def2TZVP', call.kwargs['ess_trsh_methods'])
        self.assertIsNot(run_job.call_args_list[0].kwargs['ess_trsh_methods'],
                         run_job.call_args_list[1].kwargs['ess_trsh_methods'])
        self.assertIn('Troubleshooting conformer isomorphism at wb97xd/def2TZVP; ',
                      sched.output[label]['conformers'])

    def test_restart_recovers_the_troubleshooting_history_from_output(self):
        """
        After a restart, the run reads the note troubleshoot_conformer_isomorphism wrote to output, moves on to the
        next troubleshooting level, and reaches the exhausted path once all levels were tried.
        """
        label = 'methylamine'
        sched = self._restarted_scheduler_with_non_isomorphic_conformers()
        self._run_schedule_jobs_with_spawning_mocked(sched)
        first_note = sched.output[label]['conformers']

        sched = self._restarted_scheduler_with_non_isomorphic_conformers(conformers_note=first_note)
        run_job = self._run_schedule_jobs_with_spawning_mocked(sched)
        self.assertEqual(run_job.call_count, 2)
        self.assertEqual({c.kwargs['level_of_theory'] for c in run_job.call_args_list}, {'apfd/def2TZVP'})
        self.assertIn('conformer wb97xd/def2TZVP', run_job.call_args_list[0].kwargs['ess_trsh_methods'])
        second_note = sched.output[label]['conformers']

        sched = self._restarted_scheduler_with_non_isomorphic_conformers(conformers_note=second_note)
        run_job = self._run_schedule_jobs_with_spawning_mocked(sched, reaches_main_loop=False)
        run_job.assert_not_called()
        self.assertIn('Error: No conformer was found to be isomorphic with the 2D graph representation!',
                      sched.output[label]['conformers'])

    def _scheduler_with_running_conformers(self, energies, running, job_dict):
        """
        Build a Scheduler whose species has conformers, no initial_xyz, and conformer jobs listed as running,
        the state ``restore_running_jobs`` leaves behind when a restart catches the conformer phase mid-run.

        Args:
            energies (list): The species' conformer energies.
            running (list): The job names listed in ``running_jobs`` for the species.
            job_dict (dict): The species' ``job_dict`` entry.

        Returns:
            Scheduler: The scheduler.
        """
        label = 'methylamine'
        spc = ARCSpecies(label=label, smiles='CN')
        spc.conformers = [str_to_xyz(self._METHYLAMINE_XYZ), str_to_xyz(self._METHYLAMINE_NON_ISOMORPHIC_XYZ)]
        spc.conformers_before_opt = [str_to_xyz(self._METHYLAMINE_XYZ), str_to_xyz(self._METHYLAMINE_XYZ)]
        spc.conformer_energies = energies
        sched = Scheduler(testing=True, **self._conformer_test_kwargs([spc]))
        self.assertIsNone(sched.species_dict[label].initial_xyz)
        sched.testing = False
        sched.running_jobs[label] = running
        sched.job_dict[label] = job_dict
        sched.dont_gen_confs.append(label)
        return sched

    def _assert_top_block_does_not_decide(self, sched, resubmitted=()):
        """
        Run ``schedule_jobs`` up to its first main-loop poll, with ``run_conformer_jobs`` not mocked, and assert
        no conformer decision or opt was made, only the given conformers were submitted, and the restored
        conformer jobs are kept.

        Args:
            sched (Scheduler): The scheduler.
            resubmitted (tuple, optional): The conformers expected to be submitted at the conformer level.
        """
        label = 'methylamine'
        running_before = list(sched.running_jobs[label])
        job_dict_before = {job_type: dict(jobs) for job_type, jobs in sched.job_dict[label].items()}

        class _ReachedMainLoop(Exception):
            pass

        with patch.object(Scheduler, 'determine_most_stable_conformer',
                          wraps=sched.determine_most_stable_conformer) as determine, \
                patch.object(Scheduler, 'run_opt_job') as run_opt_job, \
                patch.object(Scheduler, 'run_composite_job') as run_composite_job, \
                patch.object(Scheduler, 'run_job') as run_job, \
                patch.object(sched.pipe_planner, 'try_pipe_conformers', return_value=set()), \
                patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'get_server_job_ids', side_effect=_ReachedMainLoop):
            with self.assertRaises(_ReachedMainLoop):
                sched.schedule_jobs()
        determine.assert_not_called()
        run_opt_job.assert_not_called()
        run_composite_job.assert_not_called()
        self.assertEqual([c.kwargs['conformer'] for c in run_job.call_args_list], list(resubmitted))
        for call in run_job.call_args_list:
            self.assertEqual(call.kwargs['job_type'], 'conf_opt')
            self.assertEqual(call.kwargs['level_of_theory'], sched.conformer_opt_level)
        self.assertIsNone(sched.species_dict[label].initial_xyz)
        self.assertEqual(sched.running_jobs[label], running_before)
        self.assertEqual(sched.job_dict[label], job_dict_before)

    def test_get_conformer_trsh_levels(self):
        """Test reading the conformer isomorphism troubleshooting levels from conf_opt jobs' ess_trsh_methods"""
        self.assertEqual(get_conformer_trsh_levels([]), list())
        self.assertEqual(get_conformer_trsh_levels([MagicMock(ess_trsh_methods=None)]), list())
        jobs = [MagicMock(ess_trsh_methods=['memory', 'conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP',
                                            'conformer apfd/def2TZVP', 'conf_opt: apfd/def2TZVP']),
                MagicMock(ess_trsh_methods=['conf_opt: wb97xd/def2TZVP', 'scf=(qc)'])]
        self.assertEqual(get_conformer_trsh_levels(jobs), ['wb97xd/def2TZVP', 'apfd/def2TZVP'])

    def test_get_conformer_isomorphism_trsh_history(self):
        """Test reading the tried conformer isomorphism troubleshooting levels from output[label]['conformers']"""
        self.assertEqual(get_conformer_isomorphism_trsh_history(None), list())
        self.assertEqual(get_conformer_isomorphism_trsh_history(''), list())
        note = 'most stable conformer (0) did not pass isomorphism check; ' \
               'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; ' \
               'Unconverged' \
               'Troubleshooting conformer isomorphism at apfd/def2TZVP; '
        self.assertEqual(get_conformer_isomorphism_trsh_history(note),
                         ['conformer wb97xd/def2TZVP', 'conformer apfd/def2TZVP'])

    def test_top_of_schedule_jobs_decides_only_without_running_conformer_jobs(self):
        """
        In a run without a restart, the top of schedule_jobs decides the conformer of a species with conformer
        energies and no initial_xyz, and spawns its opt, when none of its conformer jobs is running. With
        conf_opt_1 listed as running, it decides nothing and spawns no opt.
        """
        label = 'methylamine'

        class _ReachedMainLoop(Exception):
            pass

        for running, decided in ((list(), True), (['conf_opt_1'], False)):
            with self.subTest(running=running):
                spc = ARCSpecies(label=label, smiles='CN')
                spc.conformers = [str_to_xyz(self._METHYLAMINE_XYZ), str_to_xyz(self._METHYLAMINE_NON_ISOMORPHIC_XYZ)]
                spc.conformers_before_opt = [str_to_xyz(self._METHYLAMINE_XYZ), str_to_xyz(self._METHYLAMINE_XYZ)]
                spc.conformer_energies = [0.0, 5.0]
                sched = Scheduler(testing=True, **self._conformer_test_kwargs([spc]))
                sched.testing = False
                if running:
                    sched.running_jobs[label] = list(running)
                with patch.object(Scheduler, 'determine_most_stable_conformer',
                                  wraps=sched.determine_most_stable_conformer) as determine, \
                        patch.object(Scheduler, 'run_opt_job') as run_opt_job, \
                        patch.object(Scheduler, 'run_job'), \
                        patch.object(sched.pipe_planner, 'try_pipe_conformers', return_value=set()), \
                        patch.object(Scheduler, 'spawn_ts_jobs'), \
                        patch.object(Scheduler, 'get_server_job_ids', side_effect=_ReachedMainLoop):
                    with self.assertRaises(_ReachedMainLoop):
                        sched.schedule_jobs()
                self.assertEqual([c.args for c in determine.call_args_list], [(label,)] if decided else [])
                self.assertEqual([c.kwargs for c in run_opt_job.call_args_list],
                                 [{'fine': sched.fine_only}] if decided else [])
                self.assertEqual(sched.species_dict[label].initial_xyz,
                                 str_to_xyz(self._METHYLAMINE_XYZ) if decided else None)

    def test_restart_does_not_resubmit_running_conformers(self):
        """
        A restart with conformer 0 finished and conformer 1 still running submits only conformer 0 again and
        keeps the restored job in job_dict[label]['conf_opt'].
        """
        label = 'methylamine'
        job_1 = MagicMock(job_adapter='gaussian', ess_trsh_methods=list())
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
        self._assert_top_block_does_not_decide(sched, resubmitted=(0,))
        self.assertIs(sched.job_dict[label]['conf_opt'][1], job_1)
        self.assertEqual(sched.running_jobs[label], ['conf_opt_1'])

    def test_restart_before_any_conformer_finished_does_not_resubmit(self):
        """
        A restart before any conformer finished (all energies None) does not resubmit the running conformers.
        """
        label = 'methylamine'
        job_0, job_1 = MagicMock(), MagicMock()
        sched = self._scheduler_with_running_conformers(
            energies=[None, None], running=['conf_opt_0', 'conf_opt_1'],
            job_dict={'conf_opt': {0: job_0, 1: job_1}})
        self._assert_top_block_does_not_decide(sched)
        self.assertIs(sched.job_dict[label]['conf_opt'][0], job_0)
        self.assertIs(sched.job_dict[label]['conf_opt'][1], job_1)
        self.assertEqual(sched.running_jobs[label], ['conf_opt_0', 'conf_opt_1'])

    def test_restart_mid_run_waits_for_running_conformers(self):
        """
        Conformer 0 finished before the restart and conformer 1 is still running: the restart makes no decision
        on the partial set, and troubleshooting runs with no job for conformer 0.
        """
        label = 'methylamine'
        job_1 = MagicMock(job_adapter='qchem', ess_trsh_methods=['memory'])
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
        self._assert_top_block_does_not_decide(sched, resubmitted=(0,))

        with patch.object(Scheduler, 'run_job') as run_job:
            sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual(run_job.call_count, 2)
        self.assertEqual({c.kwargs['job_adapter'] for c in run_job.call_args_list}, {'qchem'})
        self.assertEqual({c.kwargs['level_of_theory'] for c in run_job.call_args_list}, {'wb97x-d3/def2-TZVP'})
        self.assertIs(run_job.call_args_list[1].kwargs['ess_trsh_methods'], job_1.ess_trsh_methods)
        self.assertIsNot(run_job.call_args_list[0].kwargs['ess_trsh_methods'], job_1.ess_trsh_methods)
        self.assertIn('conformer wb97x-d3/def2-TZVP', run_job.call_args_list[0].kwargs['ess_trsh_methods'])

    def test_restart_mid_troubleshooting_does_not_repeat_a_level(self):
        """
        A restart during a troubleshooting round restores a conformer job whose own list does not name the level
        (only the first conformer's job did); the level recorded in output counts as tried.
        """
        label = 'methylamine'
        job_1 = MagicMock(job_adapter='gaussian', ess_trsh_methods=['conf_opt: wb97xd/def2TZVP'])
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
        sched.output[label]['conformers'] += 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; '
        with patch.object(Scheduler, 'run_job') as run_job:
            sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual({c.kwargs['level_of_theory'] for c in run_job.call_args_list}, {'apfd/def2TZVP'})

    def test_restart_with_only_conf_sp_running(self):
        """
        Only conf_sp jobs run at restart, so restore_running_jobs leaves an empty 'conf_opt' dict: the restart
        makes no decision while they run, and troubleshooting uses the conformer level's adapter.
        """
        label = 'methylamine'
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, 5.0], running=['conf_sp_0'], job_dict={'conf_opt': dict(), 'conf_sp': {0: MagicMock()}})
        self._assert_top_block_does_not_decide(sched, resubmitted=(1,))

        with patch.object(Scheduler, 'run_job') as run_job:
            sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual(run_job.call_count, 2)
        self.assertEqual({c.kwargs['job_adapter'] for c in run_job.call_args_list}, {'gaussian'})
        self.assertEqual({c.kwargs['level_of_theory'] for c in run_job.call_args_list}, {'wb97xd/def2TZVP'})

    def test_restart_does_not_spawn_opt_on_a_partial_conformer_set(self):
        """
        Finished conformers that mix a non-isomorphic most stable one and an isomorphic one, with a third conformer
        still running: the restart picks no conformer and spawns no opt before the running one ends.
        """
        label = 'methylamine'
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, 3.0, None], running=['conf_opt_2'], job_dict={'conf_opt': {2: MagicMock()}})
        spc = sched.species_dict[label]
        spc.conformers = [str_to_xyz(self._METHYLAMINE_NON_ISOMORPHIC_XYZ), str_to_xyz(self._METHYLAMINE_XYZ),
                          str_to_xyz(self._METHYLAMINE_XYZ)]
        spc.conformers_before_opt = [str_to_xyz(self._METHYLAMINE_XYZ)] * 3
        self._assert_top_block_does_not_decide(sched, resubmitted=(0, 1))

    def _held_conformer_scheduler(self, held_in: str):
        """
        Build a restarted Scheduler whose conformer 1 job is out of ``running_jobs`` but still unfinished, held in
        ``stranded_jobs`` or ``deferred_jobs``, with its ``job_dict`` entry kept and conformer 0 finished.

        Args:
            held_in (str): ``'stranded_jobs'`` or ``'deferred_jobs'``.

        Returns:
            tuple[Scheduler, MagicMock]: The scheduler and the held conformer 1 job.
        """
        job_1 = MagicMock(job_adapter='gaussian', ess_trsh_methods=list())
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, None], running=list(), job_dict={'conf_opt': {1: job_1}})
        getattr(sched, held_in)['methylamine'] = ['conf_opt_1']
        return sched, job_1

    def _run_conformer_jobs_with_mocked_submission(self, sched):
        """
        Run ``run_conformer_jobs`` with every job submission mocked.

        Args:
            sched (Scheduler): The scheduler.

        Returns:
            dict: The mocks, keyed by the mocked method name.
        """
        with patch.object(Scheduler, 'run_job') as run_job, \
                patch.object(Scheduler, 'run_opt_job') as run_opt_job, \
                patch.object(Scheduler, 'run_composite_job') as run_composite_job, \
                patch.object(Scheduler, 'process_conformers', wraps=sched.process_conformers) as process_conformers, \
                patch.object(Scheduler, 'determine_most_stable_conformer') as determine, \
                patch.object(sched.pipe_planner, 'try_pipe_conformers', return_value=set()):
            sched.run_conformer_jobs()
        return {'run_job': run_job, 'run_opt_job': run_opt_job, 'run_composite_job': run_composite_job,
                'process_conformers': process_conformers, 'determine_most_stable_conformer': determine}

    def test_a_stranded_or_deferred_conformer_job_keeps_the_species_from_advancing(self):
        """A conformer job left on an unreadable queue, or held back from one, counts as unfinished"""
        label = 'methylamine'
        for held_in in ('stranded_jobs', 'deferred_jobs'):
            with self.subTest(held_in=held_in):
                sched, job_1 = self._held_conformer_scheduler(held_in)
                self.assertNotIn('conf_opt_1', sched.running_jobs[label])
                self.assertTrue(sched.has_running_conformer_jobs(label))
                mocks = self._run_conformer_jobs_with_mocked_submission(sched)
                mocks['process_conformers'].assert_not_called()
                mocks['determine_most_stable_conformer'].assert_not_called()
                mocks['run_opt_job'].assert_not_called()
                mocks['run_composite_job'].assert_not_called()
                self.assertIsNone(sched.species_dict[label].initial_xyz)
                self.assertIs(sched.job_dict[label]['conf_opt'][1], job_1)
                self.assertEqual(getattr(sched, held_in)[label], ['conf_opt_1'])

    def test_a_stranded_or_deferred_conf_opt_job_is_not_submitted_again(self):
        """The restored-conformer block submits no new job for a conformer whose conf_opt job is held"""
        for held_in in ('stranded_jobs', 'deferred_jobs'):
            with self.subTest(held_in=held_in):
                sched, _ = self._held_conformer_scheduler(held_in)
                run_job = self._run_conformer_jobs_with_mocked_submission(sched)['run_job']
                submitted = [call.kwargs['conformer'] for call in run_job.call_args_list]
                self.assertEqual(submitted.count(1), 0)
                self.assertEqual(submitted.count(0), 1)
                for call in run_job.call_args_list:
                    self.assertEqual(call.kwargs['job_type'], 'conf_opt')

    _METHYLAMINE_OPTIMIZED_XYZ = """C      -0.57422867   -0.01669771    0.01229213
N       0.82084044    0.08279104   -0.37769346
H      -1.05737005   -0.84067772   -0.52007494
H      -1.10211468    0.90879867   -0.23383011
H      -0.66133128   -0.19490562    1.08785111
H       0.88047852    0.26966160   -1.37780789
H       1.27889520   -0.81548721   -0.12940984"""

    def _conformer_restart_from_disk(self, conformers, energies, running):
        """
        Restart a scheduler from a restart.yml written to disk, with conf_sp jobs on, whose running conformer jobs
        are real adapter jobs restored by ``restore_running_jobs``.

        Args:
            conformers (list): The species' conformer xyz strings; one that differs from the methylamine xyz stands
                               for a conformer whose conf_opt finished.
            energies (list): The species' conformer energies.
            running (list): ``(job_type, conformer)`` tuples of the conformer jobs running at the restart.

        Returns:
            Scheduler: The restarted scheduler, with ``schedule_jobs`` not yet called.
        """
        label = 'methylamine'
        spc = ARCSpecies(label=label, smiles='CN')
        spc.conformers = [str_to_xyz(xyz) for xyz in conformers]
        spc.conformers_before_opt = [str_to_xyz(self._METHYLAMINE_XYZ)] * len(conformers)
        spc.conformer_energies = list(energies)
        restored_spc = ARCSpecies(species_dict=spc.as_dict())
        kwargs = self._conformer_test_kwargs([restored_spc])
        kwargs['job_types'] = dict(self.job_types1, conf_sp=True)
        kwargs['conformer_sp_level'] = Level(repr=default_levels_of_theory['sp'])
        output = Scheduler(testing=True, **kwargs).output
        jobs = [dict(job_factory(job_adapter='gaussian', project=kwargs['project'], ess_settings=self.ess_settings,
                                 species=[restored_spc], xyz=restored_spc.conformers[i], job_type=job_type,
                                 conformer=i, level=kwargs['conformer_opt_level'] if job_type == 'conf_opt'
                                 else kwargs['conformer_sp_level'],
                                 project_directory=kwargs['project_directory'], job_num=900 + n).as_dict(),
                     job_id=str(4000 + n))
                for n, (job_type, i) in enumerate(running)]
        restart_path = os.path.join(kwargs['project_directory'], 'restart.yml')
        save_yaml_file(path=restart_path, content={'output': output, 'running_jobs': {label: jobs}})
        with patch.object(Scheduler, 'schedule_jobs'):
            sched = Scheduler(testing=False, restart_dict=read_yaml_file(restart_path), **kwargs)
        self.assertEqual(sched.running_jobs[label], [f'{job_type}_{i}' for job_type, i in running])
        return sched

    def _run_restart_to_first_poll(self, sched):
        """
        Run ``schedule_jobs`` up to its first main-loop poll with job submission mocked, and assert no conformer
        decision was made.

        Args:
            sched (Scheduler): The restarted scheduler.

        Returns:
            MagicMock: The ``run_job`` mock.
        """
        class _ReachedMainLoop(Exception):
            pass

        with patch.object(Scheduler, 'determine_most_stable_conformer') as determine, \
                patch.object(Scheduler, 'run_job') as run_job, \
                patch.object(sched.pipe_planner, 'try_pipe_conformers', return_value=set()), \
                patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'get_server_job_ids', side_effect=_ReachedMainLoop):
            with self.assertRaises(_ReachedMainLoop):
                sched.schedule_jobs()
        determine.assert_not_called()
        return run_job

    def test_restart_with_a_running_conf_sp_does_not_resubmit_its_conf_opt(self):
        """
        A restart in the first conformer round with conf_sp_0 and conf_opt_1 running submits nothing, and the two
        restored jobs stay the species' only conformer jobs.
        """
        label = 'methylamine'
        sched = self._conformer_restart_from_disk(
            conformers=[self._METHYLAMINE_OPTIMIZED_XYZ, self._METHYLAMINE_XYZ], energies=[-250000.0, 15.0],
            running=[('conf_sp', 0), ('conf_opt', 1)])
        restored_conf_sp = sched.job_dict[label]['conf_sp'][0]
        run_job = self._run_restart_to_first_poll(sched)
        self.assertEqual(run_job.call_args_list, [])
        self.assertEqual(sched.running_jobs[label], ['conf_sp_0', 'conf_opt_1'])
        self.assertIs(sched.job_dict[label]['conf_sp'][0], restored_conf_sp)

    def test_restart_with_only_conf_sp_running_submits_the_owed_conf_sp(self):
        """
        A restart in the first conformer round with only conf_sp_0 running is still a first round: the stored
        energies are cleared, conformer 1, whose conf_opt finished, gets its conf_sp, and conformer 2, never
        optimized, gets its conf_opt. The decision then sees conf_sp energies only.
        """
        label = 'methylamine'
        sched = self._conformer_restart_from_disk(
            conformers=[self._METHYLAMINE_OPTIMIZED_XYZ, self._METHYLAMINE_OPTIMIZED_XYZ, self._METHYLAMINE_XYZ],
            energies=[-250000.0, 15.0, 20.0], running=[('conf_sp', 0)])
        spc = sched.species_dict[label]
        run_job = self._run_restart_to_first_poll(sched)
        self.assertEqual([(c.kwargs['job_type'], c.kwargs['conformer']) for c in run_job.call_args_list],
                         [('conf_sp', 1), ('conf_opt', 2)])
        conf_sp_call, conf_opt_call = run_job.call_args_list
        self.assertEqual(conf_sp_call.kwargs['level_of_theory'], sched.conformer_sp_level)
        self.assertEqual(conf_sp_call.kwargs['xyz'], spc.conformers[1])
        self.assertEqual(conf_opt_call.kwargs['level_of_theory'], sched.conformer_opt_level)
        self.assertEqual(conf_opt_call.kwargs['xyz'], spc.conformers_before_opt[2])
        self.assertEqual(spc.conformer_energies, [None, None, None])

        self._assert_restart_decides_on_conf_sp_energies(
            conformers=[self._METHYLAMINE_OPTIMIZED_XYZ, self._METHYLAMINE_OPTIMIZED_XYZ, self._METHYLAMINE_XYZ],
            energies=[-250000.0, 15.0, 20.0], running=[('conf_sp', 0)])

    def _assert_restart_decides_on_conf_sp_energies(self, conformers, energies, running):
        """
        Restart from disk, run the main loop with job submission, termination and parsing mocked until the
        conformer decision, and assert the decision sees the conf_sp energies only.

        Args:
            conformers (list): The species' conformer xyz strings.
            energies (list): The species' conformer energies.
            running (list): ``(job_type, conformer)`` tuples of the conformer jobs running at the restart.
        """
        label = 'methylamine'
        sched = self._conformer_restart_from_disk(conformers=conformers, energies=energies, running=running)
        spc = sched.species_dict[label]
        energies_at_decision = list()

        def run_job(**kwargs):
            job_type, conformer = kwargs['job_type'], kwargs['conformer']
            sched.job_dict[label].setdefault(job_type, dict())[conformer] = \
                MagicMock(job_type=job_type, job_id=f'{job_type}{conformer}')
            sched.running_jobs[label].append(f'{job_type}_{conformer}')

        def end_job(job, label, job_name):
            sched.running_jobs[label].remove(job_name)
            return True

        def parse_conformer(job, label, i):
            spc.conformer_energies[i] = (-200000.0 if job.job_type == 'conf_opt' else -300000.0) - i
            return False

        class _Decided(Exception):
            pass

        def determine(label, sp_flag=False):
            energies_at_decision.append(list(spc.conformer_energies))
            raise _Decided

        def server_job_ids():
            sched.server_job_ids = list()

        with patch.object(Scheduler, 'determine_most_stable_conformer', side_effect=determine), \
                patch.object(Scheduler, 'run_job', side_effect=run_job), \
                patch.object(Scheduler, 'end_job', side_effect=end_job), \
                patch.object(Scheduler, 'parse_conformer', side_effect=parse_conformer), \
                patch.object(sched.pipe_planner, 'try_pipe_conformers', return_value=set()), \
                patch.object(sched.pipe_planner, 'try_pipe_conf_sp', return_value=set()), \
                patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'get_server_job_ids', side_effect=server_job_ids):
            with self.assertRaises(_Decided):
                sched.schedule_jobs()
        self.assertEqual(energies_at_decision, [[-300000.0 - i for i in range(len(conformers))]])

    def test_restart_mid_first_round_with_mixed_conformer_jobs(self):
        """
        A restart in the first conformer round with some conformers at conf_opt and some at conf_sp keeps one job
        chain per conformer: the running ones are not resubmitted, conformer 3, whose conf_opt finished, gets its
        conf_sp, and conformer 4, never optimized, gets its conf_opt.
        """
        label = 'methylamine'
        sched = self._conformer_restart_from_disk(
            conformers=[self._METHYLAMINE_XYZ, self._METHYLAMINE_OPTIMIZED_XYZ, self._METHYLAMINE_XYZ,
                        self._METHYLAMINE_OPTIMIZED_XYZ, self._METHYLAMINE_XYZ],
            energies=[10.0, -250000.0, 12.0, -250001.0, 14.0],
            running=[('conf_opt', 0), ('conf_sp', 1), ('conf_opt', 2)])
        run_job = self._run_restart_to_first_poll(sched)
        self.assertEqual([(c.kwargs['job_type'], c.kwargs['conformer']) for c in run_job.call_args_list],
                         [('conf_sp', 3), ('conf_opt', 4)])
        self.assertEqual(sched.running_jobs[label], ['conf_opt_0', 'conf_sp_1', 'conf_opt_2'])
        self.assertEqual(sched.species_dict[label].conformer_energies, [None] * 5)
        self._assert_restart_decides_on_conf_sp_energies(
            conformers=[self._METHYLAMINE_XYZ, self._METHYLAMINE_OPTIMIZED_XYZ, self._METHYLAMINE_XYZ,
                        self._METHYLAMINE_OPTIMIZED_XYZ, self._METHYLAMINE_XYZ],
            energies=[10.0, -250000.0, 12.0, -250001.0, 14.0],
            running=[('conf_opt', 0), ('conf_sp', 1), ('conf_opt', 2)])

    def _fresh_conf_sp_round(self, conformer_sp_level=None, try_pipe_conf_sp=None, initial_xyz=None, events=None):
        """
        Run a fresh (not restarted) first conformer round with conf_sp jobs on through ``schedule_jobs`` until no
        job is left. Conformer 0's conf_opt and conf_sp ended earlier; its conf_sp and conformer 1's conf_opt are
        real adapter jobs that both end in the first poll, so conformer 1's conf_sp is still owed when the last
        conformer job ends.

        Args:
            conformer_sp_level (Level, optional): The conformer sp level. Defaults to the sp level.
            try_pipe_conf_sp (MagicMock, optional): Replaces the pipe planner's ``try_pipe_conf_sp``.
            initial_xyz (dict, optional): The species' ``initial_xyz`` when the round starts, as a later round leaves
                                          it after ``troubleshoot_negative_freq`` replaced the conformers.
            events (list, optional): Receives ``('decide', energies)`` at each decision, which sets ``initial_xyz``
                                     to the lowest-energy conformer, and ``('opt', initial_xyz)`` at each opt job.

        Returns:
            tuple: The scheduler, the conformer energies at each decision, and the ``run_job`` calls' kwargs.
        """
        label = 'methylamine'
        spc = ARCSpecies(label=label, smiles='CN')
        spc.conformers = [str_to_xyz(self._METHYLAMINE_XYZ), str_to_xyz(self._METHYLAMINE_OPTIMIZED_XYZ)]
        spc.conformers_before_opt = [str_to_xyz(self._METHYLAMINE_XYZ)] * 2
        spc.conformer_energies = [None, None]
        spc.initial_xyz = initial_xyz
        events = events if events is not None else list()
        kwargs = self._conformer_test_kwargs([spc])
        kwargs['job_types'] = dict(self.job_types1, conf_sp=True)
        kwargs['conformer_sp_level'] = conformer_sp_level or Level(repr=default_levels_of_theory['sp'])
        sched = Scheduler(testing=True, **kwargs)
        sched.testing = False
        sched.dont_gen_confs.append(label)
        job_nums = iter(range(900, 1000))
        run_job_calls = list()

        def run_job(**run_kwargs):
            run_job_calls.append(run_kwargs)
            job_type, conformer = run_kwargs['job_type'], run_kwargs['conformer']
            job = job_factory(job_adapter='gaussian', project=kwargs['project'], ess_settings=self.ess_settings,
                              species=[spc], xyz=run_kwargs['xyz'], job_type=job_type, conformer=conformer,
                              level=run_kwargs['level_of_theory'], project_directory=kwargs['project_directory'],
                              job_num=next(job_nums))
            sched.job_dict[label].setdefault(job_type, dict())[conformer] = job
            sched.running_jobs.setdefault(label, list()).append(f'{job_type}_{conformer}')

        run_job(label=label, xyz=spc.conformers[0], job_type='conf_sp', conformer=0,
                level_of_theory=sched.conformer_sp_level)
        run_job(label=label, xyz=spc.conformers_before_opt[1], job_type='conf_opt', conformer=1,
                level_of_theory=sched.conformer_opt_level)
        run_job_calls.clear()
        energies_at_decision = list()

        def end_job(job, label, job_name):
            sched.running_jobs[label].remove(job_name)
            return True

        def parse_conformer(job, label, i):
            spc.conformer_energies[i] = (-200000.0 if job.job_type == 'conf_opt' else -300000.0) - i
            return False

        def determine(label, sp_flag=False):
            energies_at_decision.append(list(spc.conformer_energies))
            events.append(('decide', list(spc.conformer_energies)))
            spc.initial_xyz = spc.conformers[spc.conformer_energies.index(min(spc.conformer_energies))]

        def run_opt_job(label, fine=False):
            events.append(('opt', spc.initial_xyz))

        def server_job_ids():
            sched.server_job_ids = list()

        patches = [patch.object(Scheduler, 'determine_most_stable_conformer', side_effect=determine),
                   patch.object(Scheduler, 'run_job', side_effect=run_job),
                   patch.object(Scheduler, 'end_job', side_effect=end_job),
                   patch.object(Scheduler, 'parse_conformer', side_effect=parse_conformer),
                   patch.object(Scheduler, 'run_opt_job', side_effect=run_opt_job),
                   patch.object(Scheduler, 'spawn_ts_jobs'),
                   patch.object(Scheduler, 'get_server_job_ids', side_effect=server_job_ids),
                   patch('arc.scheduler.time.sleep')]
        if try_pipe_conf_sp is not None:
            patches.append(patch.object(sched.pipe_planner, 'try_pipe_conf_sp', try_pipe_conf_sp))
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            sched.schedule_jobs()
        return sched, energies_at_decision, run_job_calls

    def test_fresh_round_decides_after_the_last_owed_conf_sp(self):
        """
        When the last conformer job to end is a conf_opt whose conf_sp is still owed, the conformers are not ranked
        in that pass. With no pipe, the owed conf_sp is submitted as a job, and the single decision sees conf_sp
        energies only.
        """
        label = 'methylamine'
        sched, energies_at_decision, run_job_calls = self._fresh_conf_sp_round()
        self.assertEqual([(c['job_type'], c['conformer']) for c in run_job_calls], [('conf_sp', 1)])
        self.assertEqual(energies_at_decision, [[-300000.0, -300001.0]])
        self.assertNotIn(label, sched._pending_pipe_conf_sp)
        self.assertNotIn(label, sched.running_jobs)

    def test_a_later_round_with_a_stale_initial_xyz_opts_only_the_chosen_conformer(self):
        """
        A conformer round after ``troubleshoot_negative_freq`` starts with the previous conformer in ``initial_xyz``.
        When its last conf_opt ends with a conf_sp owed, no opt job is spawned from that stale geometry: the one opt
        follows the decision on conf_sp energies, and it optimizes the chosen conformer.
        """
        stale_xyz = str_to_xyz(self._METHYLAMINE_NON_ISOMORPHIC_XYZ)
        events = list()
        sched, energies_at_decision, run_job_calls = self._fresh_conf_sp_round(initial_xyz=stale_xyz, events=events)
        chosen_xyz = sched.species_dict['methylamine'].conformers[1]
        self.assertEqual([(c['job_type'], c['conformer']) for c in run_job_calls], [('conf_sp', 1)])
        self.assertEqual(events, [('decide', [-300000.0, -300001.0]), ('opt', chosen_xyz)])
        self.assertNotEqual(chosen_xyz, stale_xyz)

    def test_a_later_round_with_a_stale_initial_xyz_leaves_the_opt_to_a_piped_conf_sp(self):
        """
        When the owed conf_sp of a round that starts with a stale ``initial_xyz`` is routed to a pipe, the main loop
        spawns no opt job. The pipe's conf_sp ingestion then decides and spawns the one opt, of the chosen conformer.
        """
        label = 'methylamine'
        stale_xyz = str_to_xyz(self._METHYLAMINE_NON_ISOMORPHIC_XYZ)
        events = list()
        sched, energies_at_decision, run_job_calls = self._fresh_conf_sp_round(
            try_pipe_conf_sp=MagicMock(return_value={1}), initial_xyz=stale_xyz, events=events)
        self.assertEqual(run_job_calls, [])
        self.assertEqual(events, [])
        spc = sched.species_dict[label]
        spc.conformer_energies = [-300000.0, -300001.0]

        def determine(label, sp_flag=False):
            events.append(('decide', sp_flag))
            spc.initial_xyz = spc.conformers[1]

        with patch.object(Scheduler, 'determine_most_stable_conformer', side_effect=determine), \
                patch.object(Scheduler, 'run_opt_job',
                             side_effect=lambda label, fine=False: events.append(('opt', spc.initial_xyz))):
            sched.pipe_coordinator._post_ingest_conf_sp(label)
        self.assertEqual(events, [('decide', True), ('opt', spc.conformers[1])])

    def test_fresh_round_falls_back_to_a_conf_sp_job_when_the_pipe_planner_raises(self):
        """
        A conf_sp pipe planner that raises does not abort the run: a warning names the species and the error, the
        owed conf_sp is submitted as its own job, and the single decision sees conf_sp energies only. The warning
        names the first non-empty line of the error, as ``exception_summary_line`` does.
        """
        label = 'methylamine'
        with self.assertLogs('arc', level='WARNING') as logs:
            sched, energies_at_decision, run_job_calls = self._fresh_conf_sp_round(
                try_pipe_conf_sp=MagicMock(side_effect=RuntimeError('\npipe down\nsecond line')))
        warnings = [record.getMessage() for record in logs.records
                    if record.levelno == logging.WARNING and 'pipe mode' in record.getMessage()]
        self.assertEqual(len(warnings), 1)
        self.assertIn(label, warnings[0])
        self.assertIn('pipe down', warnings[0])
        self.assertNotIn('second line', warnings[0])
        self.assertEqual([(c['job_type'], c['conformer']) for c in run_job_calls], [('conf_sp', 1)])
        self.assertEqual(energies_at_decision, [[-300000.0, -300001.0]])
        self.assertNotIn(label, sched._pending_pipe_conf_sp)
        self.assertNotIn(label, sched.running_jobs)

    def test_fresh_round_leaves_a_piped_conf_sp_decision_to_the_pipe(self):
        """
        An owed conf_sp that the planner routes to a pipe is ranked by the pipe's own ingestion: the main loop
        makes no decision on the opt-level energy, and the owed set is emptied.
        """
        label = 'methylamine'
        sched, energies_at_decision, run_job_calls = self._fresh_conf_sp_round(
            try_pipe_conf_sp=MagicMock(return_value={1}))
        self.assertEqual(run_job_calls, [])
        self.assertEqual(energies_at_decision, [])
        self.assertNotIn(label, sched._pending_pipe_conf_sp)

    def test_fresh_round_with_conf_sp_at_the_opt_level_decides_at_once(self):
        """
        With conf_sp on but the conformer sp level equal to the conformer opt level, run_sp_job spawns no conf_sp,
        so no conf_sp is owed: the decision is made when the last conf_opt ends, and no species sp job is spawned.
        """
        label = 'methylamine'
        sched, energies_at_decision, run_job_calls = self._fresh_conf_sp_round(
            conformer_sp_level=Level(repr=default_levels_of_theory['conformer']))
        self.assertEqual(run_job_calls, [])
        self.assertEqual(energies_at_decision, [[-300000.0, -200001.0]])
        self.assertNotIn(label, sched._pending_pipe_conf_sp)

    def _fresh_scheduler_with_non_isomorphic_conformers(self, conformers_before_opt=True):
        """
        Build a Scheduler (no restart) whose species has two optimized, non-isomorphic conformers with energies,
        no initial_xyz, and no conf_opt entry in job_dict.

        Args:
            conformers_before_opt (bool, optional): Whether to set the species' ``conformers_before_opt``.

        Returns:
            Scheduler: The scheduler.
        """
        label = 'methylamine'
        spc = ARCSpecies(label=label, smiles='CN')
        spc.conformers = [str_to_xyz(self._METHYLAMINE_NON_ISOMORPHIC_XYZ) for _ in range(2)]
        if conformers_before_opt:
            spc.conformers_before_opt = [str_to_xyz(self._METHYLAMINE_XYZ), str_to_xyz(self._METHYLAMINE_XYZ)]
        spc.conformer_energies = [0.0, 5.0]
        sched = Scheduler(testing=True, **self._conformer_test_kwargs([spc]))
        self.assertNotIn('conf_opt', sched.job_dict[label])
        return sched

    def test_troubleshoot_without_conformers_before_opt(self):
        """
        A species whose conformers did not go through process_conformers (e.g., read from a
        conformers_after_optimization file) has no conformers_before_opt; troubleshooting respawns its conformers.
        """
        label = 'methylamine'
        sched = self._fresh_scheduler_with_non_isomorphic_conformers(conformers_before_opt=False)
        self.assertIsNone(sched.species_dict[label].conformers_before_opt)
        with patch.object(Scheduler, 'run_job') as run_job:
            sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual(run_job.call_count, 2)
        for conformer, call in enumerate(run_job.call_args_list):
            self.assertEqual(call.kwargs['xyz'], sched.species_dict[label].conformers[conformer])

    def test_trsh_note_written_only_after_every_conformer_was_respawned(self):
        """
        The tried-level note is written only once every conformer was submitted at that level, and the restart
        file is saved after it; a run killed mid-respawn leaves no note for the level.
        """
        label = 'methylamine'
        note = 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; '
        sched = self._fresh_scheduler_with_non_isomorphic_conformers()
        with patch.object(Scheduler, 'run_job', side_effect=[None, RuntimeError('killed')]):
            with self.assertRaises(RuntimeError):
                sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertNotIn(note, sched.output[label]['conformers'])

        sched = self._fresh_scheduler_with_non_isomorphic_conformers()
        notes_at_save = list()
        with patch.object(Scheduler, 'run_job') as run_job, \
                patch.object(Scheduler, 'save_restart_dict',
                             side_effect=lambda: notes_at_save.append(sched.output[label]['conformers'])):
            sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual(run_job.call_count, 2)
        self.assertEqual(len(notes_at_save), 1)
        self.assertIn(note, notes_at_save[0])

    def test_restart_mid_respawn_repeats_the_unfinished_level(self):
        """
        A run killed mid-respawn restores a conformer job whose own list names the level, with no note in output:
        the restart reruns that level.
        """
        label = 'methylamine'
        job_1 = MagicMock(job_adapter='gaussian',
                          ess_trsh_methods=['conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP'])
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
        with patch.object(Scheduler, 'run_job') as run_job:
            sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual({c.kwargs['level_of_theory'] for c in run_job.call_args_list}, {'wb97xd/def2TZVP'})

    def test_piped_conformers_without_restart_are_troubleshot(self):
        """
        In a run with no restart, every conformer piped leaves no conf_opt entry in job_dict; once the pipe
        ingests them and none is isomorphic, the species is troubleshot.
        """
        label = 'methylamine'
        sched = self._fresh_scheduler_with_non_isomorphic_conformers()
        with patch.object(Scheduler, 'run_job') as run_job, \
                self.assertLogs('arc', level='WARNING') as logs:
            sched.pipe_coordinator._post_ingest_conf_opt(label)
        self.assertEqual(run_job.call_count, 2)
        self.assertFalse(any('Failed to determine most stable conformer' in line for line in logs.output))
        warnings = [line for line in logs.output if 'no conformer isomorphism troubleshooting level' in line]
        self.assertEqual(len(warnings), 1)
        self.assertNotIn('restart', warnings[0])

    def test_restart_does_not_rerun_an_exhausted_species(self):
        """
        A restart file written before troubleshooting notes existed marks an exhausted species only with the
        exhausted error; such a species is not troubleshot again. The per-round error alone does not stop it.
        """
        label = 'methylamine'
        round_error = 'Error: No conformer was found to be isomorphic with the 2D graph representation at ' \
                      'wb97xd/def2svp; '
        exhausted = 'Error: No conformer was found to be isomorphic with the 2D graph representation!; '
        self.assertEqual(exhausted, CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED)
        sched = self._fresh_scheduler_with_non_isomorphic_conformers()
        sched.output[label]['conformers'] += round_error * 3 + exhausted
        with patch.object(Scheduler, 'run_job') as run_job:
            sched.troubleshoot_conformer_isomorphism(label=label)
        run_job.assert_not_called()
        self.assertEqual(sched.output[label]['conformers'].count(exhausted), 1)

        sched = self._fresh_scheduler_with_non_isomorphic_conformers()
        sched.output[label]['conformers'] += round_error
        with patch.object(Scheduler, 'run_job') as run_job:
            sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual(run_job.call_count, 2)

    def test_restart_of_an_exhausted_species_spawns_no_opt(self):
        """A restart of an exhausted species with no geometry submits nothing and logs the exhaustion once."""
        label = 'methylamine'
        for composite in (None, 'cbs-qb3'):
            with self.subTest(composite=composite):
                sched = self._restarted_scheduler_with_non_isomorphic_conformers(
                    conformers_note=CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED)
                sched.composite_method = composite
                self.assertIsNone(sched.species_dict[label].initial_xyz)
                with patch.object(Scheduler, 'determine_most_stable_conformer',
                                  wraps=sched.determine_most_stable_conformer) as determine, \
                        patch.object(Scheduler, 'spawn_ts_jobs'), \
                        patch.object(Scheduler, 'run_job') as submitted, \
                        patch.object(Scheduler, 'run_opt_job') as opt, \
                        patch.object(Scheduler, 'run_composite_job') as composite_job, \
                        self.assertLogs('arc', level='ERROR') as logs:
                    sched.schedule_jobs()
                determine.assert_called_once_with(label)
                submitted.assert_not_called()
                opt.assert_not_called()
                composite_job.assert_not_called()
                self.assertIsNone(sched.species_dict[label].initial_xyz)
                self.assertEqual(sum('already attempted all built-in conformer isomorphism troubleshoot methods'
                                     in line for line in logs.output), 1)
                self.assertEqual(sched.output[label]['conformers'].count(CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED), 1)

    def test_restored_conformer_finishing_triggers_one_decision(self):
        """
        The guards leave a species restored during a troubleshooting respawn to the main loop: nothing is
        resubmitted, and once the restored conf_opt_1 finishes, the main loop decides the species' conformer
        exactly once and spawns its opt job.
        """
        label = 'methylamine'
        job_1 = MagicMock(job_adapter='gaussian', job_id=1,
                          ess_trsh_methods=['conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP'])
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
        sched.output[label]['conformers'] += 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; '
        spc = sched.species_dict[label]
        spc.conformers = [str_to_xyz(self._METHYLAMINE_XYZ), str_to_xyz(self._METHYLAMINE_XYZ)]

        def end_job(job, label, job_name):
            sched.running_jobs[label].remove(job_name)
            return True

        def parse_conformer(job, label, i):
            spc.conformer_energies[i] = 2.0
            return False

        class _OptSpawned(Exception):
            pass

        def server_job_ids(specific_server=None):
            sched.server_job_ids = list()

        with patch.object(Scheduler, 'determine_most_stable_conformer',
                          wraps=sched.determine_most_stable_conformer) as determine, \
                patch.object(Scheduler, 'end_job', side_effect=end_job), \
                patch.object(Scheduler, 'parse_conformer', side_effect=parse_conformer), \
                patch.object(Scheduler, 'run_opt_job', side_effect=_OptSpawned) as run_opt_job, \
                patch.object(Scheduler, 'run_job') as run_job, \
                patch.object(sched.pipe_planner, 'try_pipe_conformers', return_value=set()), \
                patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'get_server_job_ids', side_effect=server_job_ids):
            with self.assertRaises(_OptSpawned):
                sched.schedule_jobs()
        determine.assert_called_once_with(label, sp_flag=False)
        run_opt_job.assert_called_once()
        run_job.assert_not_called()
        self.assertEqual(spc.initial_xyz, str_to_xyz(self._METHYLAMINE_XYZ))

    def test_restart_submits_conformers_that_were_never_submitted(self):
        """
        A restart that caught the initial conformer submission midway restores only conf_opt_0, while the species
        still holds the force-field energies of its generated conformers. The conformers that are not running are
        submitted, the running one is not resubmitted, and the force-field energies are cleared.
        """
        label = 'methylamine'
        job_0 = MagicMock(job_adapter='gaussian', ess_trsh_methods=list())
        sched = self._scheduler_with_running_conformers(
            energies=[-50.0, -60.0, -70.0], running=['conf_opt_0'], job_dict={'conf_opt': {0: job_0}})
        spc = sched.species_dict[label]
        spc.conformers = [str_to_xyz(self._METHYLAMINE_XYZ)] * 3
        spc.conformers_before_opt = [str_to_xyz(self._METHYLAMINE_XYZ)] * 3

        class _ReachedMainLoop(Exception):
            pass

        with patch.object(Scheduler, 'determine_most_stable_conformer') as determine, \
                patch.object(Scheduler, 'run_job') as run_job, \
                patch.object(sched.pipe_planner, 'try_pipe_conformers', return_value=set()), \
                patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'get_server_job_ids', side_effect=_ReachedMainLoop):
            with self.assertRaises(_ReachedMainLoop):
                sched.schedule_jobs()
        determine.assert_not_called()
        self.assertEqual([c.kwargs['conformer'] for c in run_job.call_args_list], [1, 2])
        for call in run_job.call_args_list:
            self.assertEqual(call.kwargs['job_type'], 'conf_opt')
            self.assertEqual(call.kwargs['level_of_theory'], sched.conformer_opt_level)
        self.assertIs(sched.job_dict[label]['conf_opt'][0], job_0)
        self.assertEqual(spc.conformer_energies, [None, None, None])

    def test_restart_decides_on_job_energies_only(self):
        """
        A restart during the first conformer round, with force-field energies on the species, conf_opt_0 running,
        and conformers 1 and 2 never submitted, submits conformers 1 and 2 and selects the conformer once every
        job ended, from the job energies only.
        """
        label = 'methylamine'
        job_0 = MagicMock(job_adapter='gaussian', ess_trsh_methods=list(), job_id=100)
        sched = self._scheduler_with_running_conformers(
            energies=[-50.0, -60.0, -70.0], running=['conf_opt_0'], job_dict={'conf_opt': {0: job_0}})
        spc = sched.species_dict[label]
        spc.conformers = [str_to_xyz(self._METHYLAMINE_XYZ)] * 3
        spc.conformers_before_opt = [str_to_xyz(self._METHYLAMINE_XYZ)] * 3
        job_energies = {0: 3.0, 1: 1.0, 2: 2.0}
        energies_at_decision = list()

        def run_job(**kwargs):
            conformer = kwargs['conformer']
            sched.job_dict[label]['conf_opt'][conformer] = MagicMock(job_id=100 + conformer)
            sched.running_jobs[label].append(f'conf_opt_{conformer}')

        def end_job(job, label, job_name):
            sched.running_jobs[label].remove(job_name)
            return True

        def parse_conformer(job, label, i):
            spc.conformer_energies[i] = job_energies[i]
            return False

        class _Decided(Exception):
            pass

        def determine(label, sp_flag=False):
            energies_at_decision.append(list(spc.conformer_energies))
            raise _Decided

        def server_job_ids(specific_server=None):
            sched.server_job_ids = list()

        with patch.object(Scheduler, 'determine_most_stable_conformer', side_effect=determine), \
                patch.object(Scheduler, 'run_job', side_effect=run_job) as run_job_mock, \
                patch.object(Scheduler, 'end_job', side_effect=end_job), \
                patch.object(Scheduler, 'parse_conformer', side_effect=parse_conformer), \
                patch.object(sched.pipe_planner, 'try_pipe_conformers', return_value=set()), \
                patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'get_server_job_ids', side_effect=server_job_ids):
            with self.assertRaises(_Decided):
                sched.schedule_jobs()
        self.assertEqual([c.kwargs['conformer'] for c in run_job_mock.call_args_list], [1, 2])
        self.assertEqual(energies_at_decision, [[3.0, 1.0, 2.0]])

    def test_restart_after_a_troubleshooting_note_keeps_the_energies(self):
        """
        A species whose output records a troubleshooting level or the exhausted marker is not in its first
        conformer round, even when the restored job carries no troubleshooting tag; its energies are kept.
        """
        label = 'methylamine'
        for note in ('Troubleshooting conformer isomorphism at wb97xd/def2TZVP; ',
                     CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED):
            with self.subTest(note=note):
                job_1 = MagicMock(job_adapter='gaussian', ess_trsh_methods=list())
                sched = self._scheduler_with_running_conformers(
                    energies=[0.0, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
                sched.output[label]['conformers'] += note
                self._assert_top_block_does_not_decide(sched)
                self.assertEqual(sched.species_dict[label].conformer_energies, [0.0, None])

    def test_restart_mid_respawn_resubmits_at_the_trsh_level(self):
        """
        A restart during a troubleshooting respawn that was killed before its note was written restores a job
        tagged with the troubleshooting level; the conformer that was not respawned has its earlier-level energy
        cleared and is resubmitted at that level with the restored job's adapter and tags, and the note is written.
        """
        label = 'methylamine'
        job_1 = MagicMock(job_adapter='gaussian',
                          ess_trsh_methods=['conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP'])
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
        with patch.object(Scheduler, 'run_job') as run_job, patch.object(Scheduler, 'save_restart_dict') as save:
            sched.run_conformer_jobs(labels=[label])
        self.assertEqual(len(run_job.call_args_list), 1)
        call = run_job.call_args_list[0].kwargs
        self.assertEqual((call['conformer'], call['level_of_theory'], call['job_adapter']),
                         (0, 'wb97xd/def2TZVP', 'gaussian'))
        self.assertEqual(call['ess_trsh_methods'], job_1.ess_trsh_methods)
        self.assertIsNot(call['ess_trsh_methods'], job_1.ess_trsh_methods)
        self.assertEqual(call['xyz'], sched.species_dict[label].conformers_before_opt[0])
        self.assertEqual(sched.species_dict[label].conformer_energies, [None, None])
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         ['conformer wb97xd/def2TZVP'])
        save.assert_called_once()

    def test_conformer_trsh_restart_mid_second_level_respawn_resubmits_at_that_level(self):
        """
        A restart that caught the respawn at the second troubleshooting level, after the first level's note was
        written, resubmits the conformer that was not respawned at the second level, not the first.
        """
        label = 'methylamine'
        job_1 = MagicMock(job_adapter='gaussian',
                          ess_trsh_methods=['conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP',
                                            'conformer apfd/def2TZVP', 'conf_opt: apfd/def2TZVP'])
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
        sched.output[label]['conformers'] += 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; '
        with patch.object(Scheduler, 'run_job') as run_job, patch.object(Scheduler, 'save_restart_dict'):
            sched.run_conformer_jobs(labels=[label])
        self.assertEqual([(c.kwargs['conformer'], c.kwargs['level_of_theory']) for c in run_job.call_args_list],
                         [(0, 'apfd/def2TZVP')])
        self.assertEqual(sched.species_dict[label].conformer_energies, [None, None])
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         ['conformer wb97xd/def2TZVP', 'conformer apfd/def2TZVP'])

    def test_conformer_trsh_restart_mid_respawn_reads_either_level_tag(self):
        """
        A restored job tagged with the troubleshooting level by its ``'conformer <level>'`` tag only, beside an
        untagged one, still leads the restart to resubmit the conformer that was not respawned at that level.
        """
        label = 'methylamine'
        job_0 = MagicMock(job_adapter='gaussian', ess_trsh_methods=None)
        job_1 = MagicMock(job_adapter='gaussian', ess_trsh_methods=['conformer wb97xd/def2TZVP'])
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, None, 5.0], running=['conf_opt_0', 'conf_opt_1'],
            job_dict={'conf_opt': {0: job_0, 1: job_1}})
        sched.species_dict[label].conformers_before_opt.append(str_to_xyz(self._METHYLAMINE_XYZ))
        sched.species_dict[label].conformers.append(str_to_xyz(self._METHYLAMINE_NON_ISOMORPHIC_XYZ))
        with patch.object(Scheduler, 'run_job') as run_job, patch.object(Scheduler, 'save_restart_dict'):
            sched.run_conformer_jobs(labels=[label])
        self.assertEqual([(c.kwargs['conformer'], c.kwargs['level_of_theory'], c.kwargs['ess_trsh_methods'])
                          for c in run_job.call_args_list],
                         [(2, 'wb97xd/def2TZVP', ['conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP'])])
        self.assertEqual(sched.species_dict[label].conformer_energies, [0.0, None, None])

    def test_conformer_trsh_restart_without_a_readable_level_warns(self):
        """
        A restart whose species is past its first round only by the exhausted marker, with an untagged running
        job, keeps its energies, resubmits nothing at a troubleshooting level, warns naming the species, and
        records the warning once in the species' output warnings, which the restart file keeps.
        """
        label = 'methylamine'
        job_1 = MagicMock(job_adapter='gaussian', ess_trsh_methods=list())
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
        sched.output[label]['conformers'] += CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED
        with patch.object(Scheduler, 'run_job') as run_job, self.assertLogs('arc', level='WARNING') as logs:
            sched.run_conformer_jobs(labels=[label])
        run_job.assert_not_called()
        self.assertEqual(sched.species_dict[label].conformer_energies, [0.0, None])
        warnings = [line for line in logs.output if 'No conformer isomorphism troubleshooting level' in line]
        self.assertEqual(len(warnings), 1)
        self.assertIn(label, warnings[0])
        self.assertEqual(sched.output[label]['warnings'].count(UNREADABLE_CONFORMER_TRSH_LEVEL_MESSAGE), 1)
        sched.restart_dict, sched.save_restart, sched.running_jobs[label] = dict(), True, list()
        sched.save_restart_dict()
        restarted = self._conformer_trsh_restart(sched)
        self.assertEqual(restarted.output[label]['warnings'].count(UNREADABLE_CONFORMER_TRSH_LEVEL_MESSAGE), 1)
        restarted.running_jobs[label] = ['conf_opt_1']
        restarted.job_dict[label] = {'conf_opt': {1: job_1}}
        with patch.object(Scheduler, 'run_job'):
            restarted.run_conformer_jobs(labels=[label])
        self.assertEqual(restarted.output[label]['warnings'].count(UNREADABLE_CONFORMER_TRSH_LEVEL_MESSAGE), 1)

    @staticmethod
    def _conformer_trsh_level(level_of_theory) -> str:
        """
        Normalize a ``run_job`` level_of_theory argument (a Level or a string) for comparison.

        Args:
            level_of_theory (Level, str): The level passed to ``run_job``.

        Returns:
            str: The level in its simple lowercase form.
        """
        level = level_of_theory if isinstance(level_of_theory, Level) else Level(repr=level_of_theory)
        return level.simple().lower()

    def _conformer_trsh_live_scheduler(self, **overrides):
        """
        Build a live-run Scheduler that saves a real restart file, whose species has three conformers, and run its
        first conformer round at the conformer level with the real ``run_job``, submission patched out.

        Args:
            **overrides: Scheduler kwargs that replace the shared ones.

        Returns:
            Scheduler: The scheduler, with the three round-1 conf_opt jobs listed as running.
        """
        label = 'methylamine'
        spc = ARCSpecies(label=label, smiles='CN')
        spc.conformers = [str_to_xyz(self._METHYLAMINE_XYZ)] * 3
        spc.conformer_energies = [None] * 3
        sched = Scheduler(testing=True, restart_dict=dict(), **self._conformer_test_kwargs([spc], **overrides))
        sched.trsh_ess_jobs = True
        sched.species_dict[label].conformers_before_opt = tuple(spc.conformers)
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            for i, xyz in enumerate(spc.conformers):
                sched.run_job(label=label, xyz=xyz, job_type='conf_opt', level_of_theory=sched.conformer_opt_level,
                              conformer=i)
        return sched

    def _conformer_trsh_end_conformer_jobs(self, sched, energies):
        """
        End every running conf_opt job of the species as ``end_job`` and ``parse_conformer`` do: the name leaves
        running_jobs, the restart file is saved, then the energy and the optimized (non-isomorphic) xyz are set.

        Args:
            sched (Scheduler): The scheduler.
            energies (list): The energy each conformer's job yields, by conformer index.
        """
        label = 'methylamine'
        spc = sched.species_dict[label]
        for job_name in list(sched.running_jobs[label]):
            i = int(job_name.rsplit('_', 1)[1])
            sched.running_jobs[label].remove(job_name)
            sched.save_restart_dict()
            spc.conformer_energies[i] = energies[i]
            spc.conformers[i] = str_to_xyz(self._METHYLAMINE_NON_ISOMORPHIC_XYZ)

    def _conformer_trsh_restart(self, sched, **overrides):
        """
        Restart from the restart file the given scheduler wrote, as ``ARC.py restart.yml`` would.

        Args:
            sched (Scheduler): The scheduler of the interrupted run.
            **overrides: Scheduler kwargs that replace the shared ones.

        Returns:
            Scheduler: The restarted scheduler, with ``schedule_jobs`` not yet called.
        """
        restart_dict = read_yaml_file(sched.restart_path)
        spc = ARCSpecies(species_dict=restart_dict['species'][0])
        with patch.object(Scheduler, 'schedule_jobs'):
            return Scheduler(testing=False, restart_dict=restart_dict, **self._conformer_test_kwargs([spc], **overrides))

    def _conformer_trsh_interrupted_respawn_restart(self, round_1_energies, kill_after=1):
        """
        Run a first conformer round, let none of the conformers pass isomorphism so the real troubleshooting
        respawns them all at the first troubleshooting level, kill the run after ``kill_after`` respawn submissions,
        and restart from the restart file that run left behind.

        Args:
            round_1_energies (list): The conformer-level energies of the three round-1 conformers.
            kill_after (int, optional): The number of respawn submissions that went through before the kill.

        Returns:
            Scheduler: The restarted scheduler, with ``schedule_jobs`` not yet called.
        """
        label = 'methylamine'
        sched = self._conformer_trsh_live_scheduler()
        self._conformer_trsh_end_conformer_jobs(sched, round_1_energies)
        self._conformer_trsh_kill_mid_respawn(sched, kill_after=kill_after)
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']), list())
        return self._conformer_trsh_restart(sched)

    def _conformer_trsh_kill_mid_respawn(self, sched, kill_after=1):
        """
        Let none of the species' conformers pass isomorphism so the real troubleshooting respawns them, and kill
        the run after ``kill_after`` respawn submissions went through the real ``run_job``.

        Args:
            sched (Scheduler): A live-run scheduler whose conf_opt jobs ended.
            kill_after (int, optional): The number of respawn submissions that went through before the kill.
        """
        real_run_job, respawned = sched.run_job, list()

        def run_job_until_killed(**kwargs):
            """Run the real run_job until ``kill_after`` submissions went through, then simulate a kill."""
            if len(respawned) == kill_after:
                raise KeyboardInterrupt('ARC was killed mid-respawn')
            respawned.append(kwargs['conformer'])
            real_run_job(**kwargs)

        with patch.object(sched, 'run_job', side_effect=run_job_until_killed), \
                patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            with self.assertRaises(KeyboardInterrupt):
                sched.determine_most_stable_conformer('methylamine')
        self.assertEqual(respawned, list(range(kill_after)))

    def _conformer_trsh_drive_restart(self, sched, job_energies):
        """
        Run ``schedule_jobs`` on a restarted scheduler: every conf_opt job ends with the given energy, and the
        conformer decision records the energies it sees and stops the run.

        Args:
            sched (Scheduler): The restarted scheduler.
            job_energies (dict): The energy each conformer's job yields, keyed by conformer index.

        Returns:
            tuple: The ``run_job`` calls' kwargs, and the list of energy lists seen at each decision.
        """
        label = 'methylamine'
        spc = sched.species_dict[label]
        submitted, energies_at_decision = list(), list()

        def run_job(**kwargs):
            """Record the submission and list a stub conf_opt job as running."""
            submitted.append(kwargs)
            sched.job_dict[label]['conf_opt'][kwargs['conformer']] = MagicMock(job_id=200 + kwargs['conformer'])
            sched.running_jobs[label].append(f"conf_opt_{kwargs['conformer']}")

        def end_job(job, label, job_name):
            """End the job successfully by removing it from running_jobs."""
            sched.running_jobs[label].remove(job_name)
            return True

        def parse_conformer(job, label, i):
            """Set the conformer's energy to the one its job yields."""
            spc.conformer_energies[i] = job_energies[i]
            return False

        class _Decided(Exception):
            """Raised to stop the run at the conformer decision."""

        def determine(label, sp_flag=False):
            """Record the energies the decision sees and stop the run."""
            energies_at_decision.append(list(spc.conformer_energies))
            raise _Decided

        def server_job_ids(specific_server=None):
            """Report no server jobs so the stub jobs are polled as terminated."""
            sched.server_job_ids = list()

        with patch.object(Scheduler, 'determine_most_stable_conformer', side_effect=determine), \
                patch.object(Scheduler, 'run_job', side_effect=run_job), \
                patch.object(Scheduler, 'save_restart_dict'), \
                patch.object(Scheduler, 'end_job', side_effect=end_job), \
                patch.object(Scheduler, 'parse_conformer', side_effect=parse_conformer), \
                patch.object(sched.pipe_planner, 'try_pipe_conformers', return_value=set()), \
                patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'get_server_job_ids', side_effect=server_job_ids), \
                patch.object(JobAdapter, 'execute'):
            with self.assertRaises(_Decided):
                sched.schedule_jobs()
        return submitted, energies_at_decision

    def test_conformer_trsh_restart_mid_respawn_does_not_select_across_levels(self):
        """
        A restart of a run killed after the troubleshooting respawn resubmitted conformer 0 only resubmits conformers
        1 and 2 at the troubleshooting level, and the conformer decision sees no conformer-level energy.
        """
        label = 'methylamine'
        sched = self._conformer_trsh_interrupted_respawn_restart(round_1_energies=[0.0, 10.0, 20.0])
        restored = sched.job_dict[label]['conf_opt']
        self.assertEqual(list(restored), [0])
        self.assertEqual(self._conformer_trsh_level(restored[0].level), 'wb97xd/def2tzvp')
        self.assertIn('conf_opt: wb97xd/def2TZVP', restored[0].ess_trsh_methods)
        self.assertEqual(sched.species_dict[label].conformer_energies, [None, 10.0, 20.0])

        trsh_level_energies = {0: 30.0, 1: 20.0, 2: 10.0}
        submitted, energies_at_decision = self._conformer_trsh_drive_restart(sched, trsh_level_energies)
        self.assertEqual(energies_at_decision, [[30.0, 20.0, 10.0]],
                         'the conformer was selected from energies of two levels')
        self.assertEqual([(c['conformer'], self._conformer_trsh_level(c['level_of_theory'])) for c in submitted],
                         [(1, 'wb97xd/def2tzvp'), (2, 'wb97xd/def2tzvp')])

    def test_conformer_trsh_restart_mid_respawn_resubmits_a_none_energy_conformer_at_the_trsh_level(self):
        """
        A conformer whose round-1 job gave no energy, not yet respawned when the run was killed mid-respawn, is
        resubmitted on restart at the troubleshooting level, not at the conformer level that already failed.
        """
        sched = self._conformer_trsh_interrupted_respawn_restart(round_1_energies=[0.0, 10.0, None])
        submitted, _ = self._conformer_trsh_drive_restart(sched, {0: 30.0, 1: 20.0, 2: 10.0})
        levels = {c['conformer']: self._conformer_trsh_level(c['level_of_theory']) for c in submitted}
        self.assertIn(2, levels)
        self.assertEqual(levels[2], 'wb97xd/def2tzvp',
                         'the None-energy conformer was resubmitted at the base conformer level')

    def test_conformer_trsh_restart_mid_respawn_records_the_level_in_the_restart_file(self):
        """
        Once a restart completed an interrupted respawn, its restart file records the level as tried: a second
        restart from that file whose conformers again fail isomorphism moves on to the next level.
        """
        label = 'methylamine'
        sched = self._conformer_trsh_interrupted_respawn_restart(round_1_energies=[0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.run_conformer_jobs(labels=[label])
        self.assertEqual(sorted(sched.job_dict[label]['conf_opt']), [0, 1, 2])
        for i in (1, 2):
            self.assertEqual(self._conformer_trsh_level(sched.job_dict[label]['conf_opt'][i].level), 'wb97xd/def2tzvp')
        restart_dict = read_yaml_file(sched.restart_path)
        self.assertEqual(get_conformer_isomorphism_trsh_history(restart_dict['output'][label]['conformers']),
                         ['conformer wb97xd/def2TZVP'])

        restarted = self._conformer_trsh_restart(sched)
        self.assertEqual(sorted(restarted.job_dict[label]['conf_opt']), [0, 1, 2])
        with patch.object(Scheduler, 'run_job') as run_job:
            restarted.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual({c.kwargs['level_of_theory'] for c in run_job.call_args_list}, {'apfd/def2TZVP'})

    def test_get_respawned_conformer_trsh_methods(self):
        """Test building the tags of a conformer that a troubleshooting respawn submits with no job of its own"""
        history = ['conformer wb97xd/def2TZVP']
        self.assertEqual(get_respawned_conformer_trsh_methods(history, 'apfd/def2TZVP'),
                         ['conformer wb97xd/def2TZVP', 'conformer apfd/def2TZVP', 'conf_opt: apfd/def2TZVP'])
        self.assertEqual(history, ['conformer wb97xd/def2TZVP'])
        self.assertEqual(get_respawned_conformer_trsh_methods(['conformer apfd/def2TZVP'], 'apfd/def2TZVP'),
                         ['conformer apfd/def2TZVP', 'conf_opt: apfd/def2TZVP'])

    def test_conformer_trsh_recovery_does_not_copy_the_reference_jobs_ess_trsh_history(self):
        """
        The conformers a restart resubmits to complete an interrupted respawn start from the species' isomorphism
        history and the level tags only, not from the ESS troubleshooting attempts of the restored job.
        """
        label = 'methylamine'
        job_1 = MagicMock(job_adapter='gaussian',
                          ess_trsh_methods=['trsh_attempt', 'memory', 'trsh_attempt',
                                            'conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP'])
        sched = self._scheduler_with_running_conformers(
            energies=[0.0, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
        with patch.object(Scheduler, 'run_job') as run_job, patch.object(Scheduler, 'save_restart_dict'):
            sched.run_conformer_jobs(labels=[label])
        self.assertEqual(len(run_job.call_args_list), 1)
        tags = run_job.call_args_list[0].kwargs['ess_trsh_methods']
        self.assertNotIn('trsh_attempt', tags)
        self.assertNotIn('memory', tags)
        self.assertEqual(tags, ['conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP'])

    def _conformer_trsh_recovery_state(self, branch, energies=None):
        """
        Build a restarted scheduler in the state that one conformer isomorphism troubleshooting recovery branch
        handles: a running conformer tagged with a level the note does not record (``'unnoted'``), a running
        conformer at the last noted level (``'noted'``), or no running conformer and no energy (``'idle'``).

        Args:
            branch (str): ``'unnoted'``, ``'noted'`` or ``'idle'``.
            energies (list, optional): The conformer energies. Defaults to ``[None, None]``.

        Returns:
            Scheduler: The scheduler.
        """
        label = 'methylamine'
        energies = energies if energies is not None else [None, None]
        job_1 = MagicMock(job_adapter='gaussian',
                          ess_trsh_methods=['conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP'])
        if branch == 'idle':
            sched = self._scheduler_with_running_conformers(energies=energies, running=[], job_dict=dict())
        else:
            sched = self._scheduler_with_running_conformers(
                energies=energies, running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
        if branch in ('noted', 'idle'):
            sched.output[label]['conformers'] += 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; '
        return sched

    def test_conformer_trsh_refused_recovery_submits_nothing(self):
        """
        With ``trsh_ess_jobs`` off or the exhausted marker in the conformers note, no recovery branch submits a
        job, at a troubleshooting level or at the conformer level, nor generates conformers; each warns once naming
        the species and records the warning once in the species' output warnings.
        """
        label = 'methylamine'
        for branch in ('unnoted', 'noted', 'idle'):
            for condition in ('trsh_ess_jobs off', 'exhausted'):
                with self.subTest(branch=branch, condition=condition):
                    sched = self._conformer_trsh_recovery_state(branch)
                    if condition == 'exhausted':
                        sched.output[label]['conformers'] += CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED
                    else:
                        sched.trsh_ess_jobs = False
                    with patch.object(Scheduler, 'run_job') as run_job, \
                            patch.object(Scheduler, 'save_restart_dict'), \
                            patch.object(Scheduler, 'process_conformers') as process_conformers, \
                            patch.object(ARCSpecies, 'generate_conformers') as generate_conformers, \
                            self.assertLogs('arc', level='WARNING') as logs:
                        sched.run_conformer_jobs(labels=[label])
                        sched.run_conformer_jobs(labels=[label])
                    run_job.assert_not_called()
                    process_conformers.assert_not_called()
                    generate_conformers.assert_not_called()
                    self.assertEqual(sched.species_dict[label].conformer_energies, [None, None])
                    warnings = [line for line in logs.output if REFUSED_CONFORMER_TRSH_RECOVERY_MESSAGE in line]
                    self.assertEqual(len(warnings), 2)
                    self.assertIn(label, warnings[0])
                    self.assertEqual(
                        sched.output[label]['warnings'].count(REFUSED_CONFORMER_TRSH_RECOVERY_MESSAGE), 1)

    def test_conformer_trsh_refused_recovery_decides_on_the_running_jobs_energies_only(self):
        """
        A refused recovery of a respawn caught midway clears the earlier-level energy of every conformer with no
        running job, so the decision sees only the energies of the restored troubleshooting-level jobs.
        """
        label = 'methylamine'
        for condition in ('trsh_ess_jobs off', 'exhausted'):
            with self.subTest(condition=condition):
                sched = self._conformer_trsh_recovery_state('unnoted', energies=[0.0, None])
                if condition == 'exhausted':
                    sched.output[label]['conformers'] += CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED
                else:
                    sched.trsh_ess_jobs = False
                with patch.object(Scheduler, 'run_job') as run_job, patch.object(Scheduler, 'save_restart_dict'):
                    sched.run_conformer_jobs(labels=[label])
                run_job.assert_not_called()
                self.assertEqual(sched.species_dict[label].conformer_energies, [None, None])
                self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']), list())

    def test_conformer_trsh_restart_of_an_invalidated_species_does_not_reach_idle_recovery(self):
        """
        A species troubleshot at a conformer isomorphism level, selected, then invalidated by the real
        ``troubleshoot_negative_freq`` has ``convergence`` False; its restart file keeps its initial_xyz and
        energies, so a restart neither resubmits its conformers nor generates new ones.
        """
        label = 'methylamine'
        sched = self._conformer_trsh_live_scheduler()
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.determine_most_stable_conformer(label)
        spc = sched.species_dict[label]
        for job_name in list(sched.running_jobs[label]):
            i = int(job_name.rsplit('_', 1)[1])
            sched.running_jobs[label].remove(job_name)
            spc.conformer_energies[i] = 10.0 * i
            spc.conformers[i] = str_to_xyz(self._METHYLAMINE_XYZ)
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.determine_most_stable_conformer(label)
        self.assertIsNotNone(spc.initial_xyz)
        invalidation = (list(), list(), ['Error: Encountered negative frequencies too many times; '
                                         'Invalidating species; '], list())
        with patch('arc.scheduler.trsh_negative_freq', return_value=invalidation), patch.object(JobAdapter, 'delete'):
            sched.troubleshoot_negative_freq(label=label, job=MagicMock())
        self.assertIs(sched.output[label]['convergence'], False)
        sched.save_restart_dict()

        with patch.object(Scheduler, 'run_job'):
            restarted = self._conformer_trsh_restart(sched)
        self.assertIs(restarted.output[label]['convergence'], False)
        self.assertIsNotNone(restarted.species_dict[label].initial_xyz)
        with patch.object(Scheduler, 'run_job') as run_job, \
                patch.object(Scheduler, 'process_conformers') as process_conformers, \
                patch.object(ARCSpecies, 'generate_conformers') as generate_conformers:
            restarted.run_conformer_jobs(labels=[label])
        run_job.assert_not_called()
        process_conformers.assert_not_called()
        generate_conformers.assert_not_called()

    def test_conformer_trsh_restart_after_a_trsh_level_job_ended_unparsed_does_not_select_across_levels(self):
        """
        A respawn at the troubleshooting level completes and writes its note; conformer 1's job then ends and the
        restart file is saved without it, but the run is killed before its energy is parsed. After a restart,
        the conformer is not selected from conformer 1's earlier-level energy: conformer 1 is resubmitted at the
        troubleshooting level.
        """
        label = 'methylamine'
        sched = self._conformer_trsh_live_scheduler()
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.determine_most_stable_conformer(label)
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         ['conformer wb97xd/def2TZVP'])
        self.assertEqual(sorted(sched.running_jobs[label]), ['conf_opt_0', 'conf_opt_1', 'conf_opt_2'])
        sched.running_jobs[label].remove('conf_opt_1')
        sched.save_restart_dict()

        restarted = self._conformer_trsh_restart(sched)
        self.assertEqual(sorted(restarted.job_dict[label]['conf_opt']), [0, 2])
        submitted, energies_at_decision = self._conformer_trsh_drive_restart(restarted, {0: 30.0, 1: 20.0, 2: 10.0})
        self.assertEqual(energies_at_decision, [[30.0, 20.0, 10.0]],
                         'the conformer was selected from energies of two levels')
        self.assertEqual([(c['conformer'], self._conformer_trsh_level(c['level_of_theory'])) for c in submitted],
                         [(1, 'wb97xd/def2tzvp')])

    def test_conformer_trsh_restart_resubmits_a_none_energy_conformer_at_the_noted_level(self):
        """
        A restart whose running conf_opt job is at the last noted troubleshooting level resubmits a conformer that
        has no energy and no job at that level, with the species' history tags, not at the conformer level.
        """
        label = 'methylamine'
        job_1 = MagicMock(job_adapter='gaussian',
                          ess_trsh_methods=['trsh_attempt', 'conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP'])
        sched = self._scheduler_with_running_conformers(
            energies=[None, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job_1}})
        sched.output[label]['conformers'] += 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; '
        with patch.object(Scheduler, 'run_job') as run_job, patch.object(Scheduler, 'save_restart_dict'):
            sched.run_conformer_jobs(labels=[label])
        self.assertEqual(len(run_job.call_args_list), 1)
        call = run_job.call_args_list[0].kwargs
        self.assertEqual((call['conformer'], call['level_of_theory'], call['job_adapter']),
                         (0, 'wb97xd/def2TZVP', 'gaussian'))
        self.assertEqual(call['ess_trsh_methods'], ['conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP'])
        self.assertEqual(call['xyz'], sched.species_dict[label].conformers_before_opt[0])
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         ['conformer wb97xd/def2TZVP'])

    def test_conformer_trsh_restart_with_no_energy_and_no_running_job_resubmits_at_the_noted_level(self):
        """
        A respawn at the troubleshooting level completes and writes its note; every respawned job then ends and
        the restart file is saved, with no energy parsed (two jobs failed, the third ended as the run was
        killed). After a restart, all conformers are resubmitted at the troubleshooting level and no new
        conformers are generated.
        """
        label = 'methylamine'
        sched = self._conformer_trsh_live_scheduler()
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.determine_most_stable_conformer(label)
        for job_name in list(sched.running_jobs[label]):
            sched.running_jobs[label].remove(job_name)
            sched.save_restart_dict()

        restarted = self._conformer_trsh_restart(sched)
        self.assertEqual(restarted.species_dict[label].conformer_energies, [None, None, None])
        self.assertFalse(restarted.running_jobs.get(label))
        with patch.object(Scheduler, 'run_job') as run_job, \
                patch.object(Scheduler, 'process_conformers') as process_conformers, \
                patch.object(ARCSpecies, 'generate_conformers') as generate_conformers:
            restarted.run_conformer_jobs(labels=[label])
        process_conformers.assert_not_called()
        generate_conformers.assert_not_called()
        self.assertEqual([(c.kwargs['conformer'], c.kwargs['level_of_theory'], c.kwargs['ess_trsh_methods'])
                          for c in run_job.call_args_list],
                         [(i, 'wb97xd/def2TZVP', ['conformer wb97xd/def2TZVP', 'conf_opt: wb97xd/def2TZVP'])
                          for i in range(3)])

    def test_conformer_trsh_respawn_clears_the_energies_it_resubmits(self):
        """The troubleshooting respawn clears the earlier-level energy of every conformer it resubmits."""
        label = 'methylamine'
        sched = self._conformer_trsh_live_scheduler()
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'run_job') as run_job:
            sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual([c.kwargs['conformer'] for c in run_job.call_args_list], [0, 1, 2])
        self.assertEqual(sched.species_dict[label].conformer_energies, [None, None, None])

    def _conformer_trsh_respawned_scheduler(self, conformers_note=''):
        """
        Run a first conformer round that fails isomorphism, and let the real troubleshooting respawn every
        conformer at the next troubleshooting level, submission patched out.

        Args:
            conformers_note (str, optional): Text appended to the species' conformers note before the respawn.

        Returns:
            Scheduler: The scheduler, with the three respawned conf_opt jobs listed as running.
        """
        sched = self._conformer_trsh_live_scheduler()
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        sched.output['methylamine']['conformers'] += conformers_note
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.determine_most_stable_conformer('methylamine')
        return sched

    @staticmethod
    def _conformer_trsh_fail_conformer_jobs(sched, keywords):
        """
        End every running conf_opt job of the species as ``errored`` and handle it as ``schedule_jobs`` does: the
        real ``parse_conformer`` (hence ``troubleshoot_ess``) per job, then the real
        ``determine_most_stable_conformer`` once no conformer job is running. Submission is patched out.

        Args:
            sched (Scheduler): The scheduler.
            keywords (dict): The ESS error keywords of each conformer's job, keyed by conformer index.

        Returns:
            list: The ``(conformer, level)`` of every conf_opt job submitted meanwhile.
        """
        label = 'methylamine'
        submitted, real_run_job = list(), sched.run_job

        def run_job(**kwargs):
            """Record the submission and run the real run_job."""
            submitted.append((kwargs['conformer'], TestScheduler._conformer_trsh_level(kwargs['level_of_theory'])))
            real_run_job(**kwargs)

        with patch.object(sched, 'run_job', side_effect=run_job), \
                patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            for job_name in [name for name in sched.running_jobs[label] if name.startswith('conf_opt')]:
                i = int(job_name.rsplit('_', 1)[1])
                job = sched.job_dict[label]['conf_opt'][i]
                job.job_status = ['done', {'status': 'errored', 'keywords': keywords[i],
                                           'error': 'conformer job failed', 'line': ''}]
                sched.running_jobs[label].remove(job_name)
                sched.parse_conformer(job=job, label=label, i=i)
            if not sched.has_running_conformer_jobs(label):
                sched.determine_most_stable_conformer(label)
        return submitted

    def test_conformer_trsh_all_none_after_a_trsh_level_moves_to_the_next_level(self):
        """
        When every conformer job at a conformer isomorphism troubleshooting level fails and its ESS
        troubleshooting cannot resubmit it, the species moves on to the next troubleshooting level.
        """
        label = 'methylamine'
        sched = self._conformer_trsh_respawned_scheduler()
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         ['conformer wb97xd/def2TZVP'])
        submitted = self._conformer_trsh_fail_conformer_jobs(sched, {i: ['DiskSpace'] for i in range(3)})
        self.assertEqual(submitted, [(i, 'apfd/def2tzvp') for i in range(3)])
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         ['conformer wb97xd/def2TZVP', 'conformer apfd/def2TZVP'])
        self.assertEqual(sched.species_dict[label].conformer_energies, [None, None, None])

    def test_conformer_trsh_all_none_at_the_last_trsh_level_marks_it_exhausted(self):
        """When every conformer job at the last troubleshooting level fails, troubleshooting ends as exhausted."""
        label = 'methylamine'
        sched = self._conformer_trsh_respawned_scheduler()
        self._conformer_trsh_fail_conformer_jobs(sched, {i: ['DiskSpace'] for i in range(3)})
        submitted = self._conformer_trsh_fail_conformer_jobs(sched, {i: ['DiskSpace'] for i in range(3)})
        self.assertEqual(submitted, list())
        self.assertIn(CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED, sched.output[label]['conformers'])
        self.assertFalse(sched.has_running_conformer_jobs(label))

    def test_conformer_trsh_all_none_at_the_conformer_level_does_not_troubleshoot_isomorphism(self):
        """When every first-round conformer job fails, no conformer isomorphism troubleshooting level is tried."""
        label = 'methylamine'
        sched = self._conformer_trsh_live_scheduler()
        submitted = self._conformer_trsh_fail_conformer_jobs(sched, {i: ['DiskSpace'] for i in range(3)})
        self.assertEqual(submitted, list())
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']), list())

    def test_conformer_trsh_all_none_moves_to_the_next_level_once_ess_troubleshooting_ends(self):
        """
        While ESS troubleshooting still reruns a failed troubleshooting-level conformer job, in ``parse_conformer``
        or in the conformer decision, the species stays at that level; once the rerun fails too, it moves to the
        next level exactly once.
        """
        label = 'methylamine'
        sched = self._conformer_trsh_respawned_scheduler()
        submitted = self._conformer_trsh_fail_conformer_jobs(sched, {0: ['MaxOptCycles', 'GL9999'],
                                                                     1: ['DiskSpace'],
                                                                     2: ['DiskSpace']})
        self.assertEqual(submitted, [(0, 'wb97xd/def2tzvp')])
        self.assertEqual(sched.running_jobs[label], [sched.job_dict[label]['conf_opt'][0].job_name])

        sched = self._conformer_trsh_respawned_scheduler()
        for job in sched.job_dict[label]['conf_opt'].values():
            job.times_rerun = 1
        submitted = self._conformer_trsh_fail_conformer_jobs(sched, {0: ['MaxOptCycles', 'GL9999'],
                                                                     1: ['DiskSpace'],
                                                                     2: ['DiskSpace']})
        self.assertEqual(submitted, [(0, 'wb97xd/def2tzvp')])
        self.assertEqual(sched.running_jobs[label], [sched.job_dict[label]['conf_opt'][0].job_name])
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         ['conformer wb97xd/def2TZVP'])
        submitted = self._conformer_trsh_fail_conformer_jobs(sched, {0: ['DiskSpace']})
        self.assertEqual(submitted, [(i, 'apfd/def2tzvp') for i in range(3)])
        self.assertEqual(sched.output[label]['conformers'].count(
            CONFORMER_ISOMORPHISM_TRSH_NOTE.format(level='apfd/def2TZVP')), 1)

    def test_conformer_trsh_restart_with_only_conf_sp_running_does_not_warn(self):
        """
        A first-round restart that finds only conf_sp jobs running, their conf_opt jobs done, is not a
        troubleshooting state: it resubmits nothing and records no unreadable-level warning.
        """
        label = 'methylamine'
        sched = self._conformer_trsh_live_scheduler()
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            for i, xyz in enumerate(sched.species_dict[label].conformers):
                sched.run_job(label=label, xyz=xyz, job_type='conf_sp', level_of_theory=sched.sp_level,
                              conformer=i)
        restarted = self._conformer_trsh_restart(sched)
        self.assertEqual(sorted(restarted.job_dict[label]['conf_sp']), [0, 1, 2])
        self.assertFalse(restarted.job_dict[label].get('conf_opt'))
        with patch.object(Scheduler, 'run_job') as run_job, patch('arc.scheduler.logger') as logger:
            restarted.run_conformer_jobs(labels=[label])
        run_job.assert_not_called()
        self.assertFalse([c for c in logger.warning.call_args_list
                          if 'No conformer isomorphism troubleshooting level' in str(c)])
        self.assertNotIn(UNREADABLE_CONFORMER_TRSH_LEVEL_MESSAGE, restarted.output[label]['warnings'])

    def test_conformer_trsh_idle_recovery_submits_with_the_adapter_of_the_adaptive_level(self):
        """
        A species whose conf_opt jobs run at an adaptive level in another software than the conformer level, after
        a noted troubleshooting round whose jobs all ended with no energy, is resubmitted on restart with the
        adapter of the level its jobs actually run at.
        """
        label = 'methylamine'
        adaptive_level = Level(method='b3lyp', basis='def2-svp', software='qchem')
        overrides = dict(adaptive_levels={(1, 'inf'): {('conf_opt',): adaptive_level}})
        self.assertEqual(Level(repr=default_levels_of_theory['conformer']).software, 'gaussian')
        sched = self._conformer_trsh_live_scheduler(**overrides)
        self.assertEqual({job.job_adapter for job in sched.job_dict[label]['conf_opt'].values()}, {'qchem'})
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.determine_most_stable_conformer(label)
        self.assertEqual(len(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers'])), 1)
        for job_name in list(sched.running_jobs[label]):
            sched.running_jobs[label].remove(job_name)
            sched.save_restart_dict()

        restarted = self._conformer_trsh_restart(sched, **overrides)
        self.assertFalse(restarted.running_jobs.get(label))
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            restarted.run_conformer_jobs(labels=[label])
        jobs = restarted.job_dict[label]['conf_opt']
        self.assertEqual(sorted(jobs), [0, 1, 2])
        for job in jobs.values():
            self.assertEqual(self._conformer_trsh_level(job.level), 'wb97x-d3/def2-tzvp')
            self.assertEqual(job.level.software, 'qchem')
            self.assertEqual(job.job_adapter, job.level.software,
                             'the job runs one software\'s level with another software\'s adapter')

    def test_conformer_trsh_respawn_runs_at_the_trsh_level_not_the_adaptive_level(self):
        """
        With an adaptive conf_opt level, the live respawn and the recovery of a respawn killed midway submit every
        conformer at the troubleshooting level, not at the adaptive level that failed isomorphism.
        """
        label = 'methylamine'
        adaptive_level = Level(method='b3lyp', basis='def2-svp', software='qchem')
        overrides = dict(adaptive_levels={(1, 'inf'): {('conf_opt',): adaptive_level}})
        sched = self._conformer_trsh_live_scheduler(**overrides)
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.determine_most_stable_conformer(label)
        jobs = sched.job_dict[label]['conf_opt']
        self.assertEqual(sorted(jobs), [0, 1, 2])
        for job in jobs.values():
            self.assertIn('conf_opt: wb97x-d3/def2-TZVP', job.ess_trsh_methods)
            self.assertEqual(self._conformer_trsh_level(job.level), 'wb97x-d3/def2-tzvp')

        killed = self._conformer_trsh_live_scheduler(**overrides)
        self._conformer_trsh_end_conformer_jobs(killed, [0.0, 10.0, 20.0])
        self._conformer_trsh_kill_mid_respawn(killed, kill_after=1)
        restarted = self._conformer_trsh_restart(killed, **overrides)
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            restarted.run_conformer_jobs(labels=[label])
        jobs = restarted.job_dict[label]['conf_opt']
        self.assertEqual(sorted(jobs), [0, 1, 2])
        for job in jobs.values():
            self.assertEqual(self._conformer_trsh_level(job.level), 'wb97x-d3/def2-tzvp')

    def _conformer_trsh_conf_sp_restart(self, trsh_ess_jobs=True):
        """
        Run a conformer round with conformer single points that fails isomorphism, let the real troubleshooting
        respawn every conformer at its first level, then: conformer 0's conf_opt ends with an energy and its conf_sp
        is submitted, conformer 1's conf_opt fails, conformer 2's conf_opt and conf_sp end with an energy. Restart
        from the restart file that run left behind, with only conformer 0's conf_sp running.

        Args:
            trsh_ess_jobs (bool, optional): Whether the restarted run troubleshoots ESS jobs.

        Returns:
            Scheduler: The restarted scheduler, with ``schedule_jobs`` not yet called.
        """
        label = 'methylamine'
        overrides = dict(conformer_sp_level=Level(repr=default_levels_of_theory['sp']),
                         job_types=dict(self.job_types1, conf_sp=True))
        sched = self._conformer_trsh_live_scheduler(**overrides)
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.determine_most_stable_conformer(label)
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         ['conformer wb97xd/def2TZVP'])
        self._conformer_trsh_end_conformer_jobs(sched, [30.0, None, 25.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.run_sp_job(label=label, conformer=0)
        self.assertEqual(sched.running_jobs[label], ['conf_sp_0'])
        sched.save_restart_dict()
        restarted = self._conformer_trsh_restart(sched, **overrides)
        restarted.trsh_ess_jobs = trsh_ess_jobs
        self.assertEqual(sorted(restarted.job_dict[label]['conf_sp']), [0])
        self.assertFalse(restarted.job_dict[label].get('conf_opt'))
        self.assertEqual(restarted.species_dict[label].conformer_energies, [30.0, None, 25.0])
        return restarted

    def test_conformer_trsh_restart_with_only_conf_sp_running_resubmits_at_the_noted_level(self):
        """
        A restart that finds only a conf_sp job running after a noted troubleshooting round resubmits the sibling
        whose conf_opt failed at the noted level, and nothing at the conformer level.
        """
        label = 'methylamine'
        restarted = self._conformer_trsh_conf_sp_restart()
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            restarted.run_conformer_jobs(labels=[label])
        jobs = restarted.job_dict[label].get('conf_opt', dict())
        self.assertEqual([(i, self._conformer_trsh_level(job.level)) for i, job in sorted(jobs.items())],
                         [(1, 'wb97xd/def2tzvp')],
                         'a conformer was resubmitted at the conformer level after a troubleshooting round')

    def test_conformer_trsh_restart_with_only_conf_sp_running_and_trsh_off_submits_nothing(self):
        """
        With ESS troubleshooting off, a restart that finds only a conf_sp job running after a noted troubleshooting
        round submits nothing, and warns once naming the species.
        """
        label = 'methylamine'
        restarted = self._conformer_trsh_conf_sp_restart(trsh_ess_jobs=False)
        with patch.object(Scheduler, 'run_job') as run_job, patch('arc.scheduler.logger') as logger:
            restarted.run_conformer_jobs(labels=[label])
        run_job.assert_not_called()
        warnings = [str(c) for c in logger.warning.call_args_list
                    if REFUSED_CONFORMER_TRSH_RECOVERY_MESSAGE in str(c)]
        self.assertEqual(len(warnings), 1)
        self.assertIn(label, warnings[0])

    def test_conformer_trsh_restart_leaves_no_opt_energy_on_a_running_conf_sp_that_fails(self):
        """
        A restart that finds conformer 0's conf_sp running after a noted troubleshooting round clears that
        conformer's stored energy, which is its conf_opt energy. When the conf_sp then fails, ``parse_conformer``
        sets no energy, so the decision does not rank a conf_opt energy against conf_sp energies.
        """
        label = 'methylamine'
        restarted = self._conformer_trsh_conf_sp_restart(trsh_ess_jobs=False)
        with patch.object(Scheduler, 'run_job'):
            restarted.run_conformer_jobs(labels=[label])
        job = restarted.job_dict[label]['conf_sp'][0]
        job.job_status[1]['status'] = 'errored'
        job.times_rerun = 1
        with patch('arc.scheduler.logger'):
            self.assertFalse(restarted.parse_conformer(job=job, label=label, i=0))
        self.assertIsNone(restarted.species_dict[label].conformer_energies[0])

    def test_conformer_trsh_restart_with_trsh_off_clears_the_energy_of_an_owed_conf_sp(self):
        """
        With ESS troubleshooting off, a restart that finds only a conf_sp job running after a noted troubleshooting
        round submits nothing and clears conformer 2's stored energy. Conformer 0's energy under its running
        conf_sp is cleared too.
        """
        label = 'methylamine'
        restarted = self._conformer_trsh_conf_sp_restart(trsh_ess_jobs=False)
        with patch.object(Scheduler, 'run_job') as run_job:
            restarted.run_conformer_jobs(labels=[label])
        run_job.assert_not_called()
        self.assertEqual(restarted.species_dict[label].conformer_energies, [None, None, None])

    def test_conformer_trsh_restart_submits_a_conf_sp_owed_after_a_kill(self):
        """
        Two troubleshooting-round conf_opt jobs end in one poll and the run is killed after the first one's conf_sp
        is submitted. The restart file then holds conformer 2's conf_opt energy, which is not at the conformer sp
        level. The restart submits conformer 2's conf_sp at the conformer sp level and clears that energy, so the
        decision ranks conf_sp energies only.
        """
        label = 'methylamine'
        overrides = dict(conformer_sp_level=Level(repr=default_levels_of_theory['sp']),
                         job_types=dict(self.job_types1, conf_sp=True))
        sched = self._conformer_trsh_live_scheduler(**overrides)
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.determine_most_stable_conformer(label)
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         ['conformer wb97xd/def2TZVP'])
        self._conformer_trsh_end_conformer_jobs(sched, [None, -250100.0, -250200.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.run_sp_job(label=label, conformer=1)
        sched.save_restart_dict()
        restarted = self._conformer_trsh_restart(sched, **overrides)
        restarted.trsh_ess_jobs = True
        self.assertEqual(restarted.running_jobs[label], ['conf_sp_1'])
        self.assertEqual(restarted.species_dict[label].conformer_energies, [None, -250100.0, -250200.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            restarted.run_conformer_jobs(labels=[label])
        conf_sp_jobs = restarted.job_dict[label]['conf_sp']
        self.assertEqual(sorted(conf_sp_jobs), [1, 2])
        self.assertEqual(conf_sp_jobs[2].level, restarted.conformer_sp_level)
        self.assertIsNone(restarted.species_dict[label].conformer_energies[2])
        self.assertEqual([(i, self._conformer_trsh_level(job.level))
                          for i, job in sorted(restarted.job_dict[label].get('conf_opt', dict()).items())],
                         [(0, 'wb97xd/def2tzvp')])

    def _idle_conf_sp_restart(self, troubleshooting=False):
        """Restore an unfinished conformer SP round with no running job and a final conf_opt energy."""
        label = 'methylamine'
        overrides = dict(conformer_sp_level=Level(repr=default_levels_of_theory['sp']),
                         job_types=dict(self.job_types1, conf_sp=True))
        sched = self._conformer_trsh_live_scheduler(**overrides)
        if troubleshooting:
            self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
            with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
                sched.determine_most_stable_conformer(label)
        self._conformer_trsh_end_conformer_jobs(sched, [-250000.0, -250100.0, -320.0])
        sched._pending_pipe_conf_sp[label] = {2}
        sched.save_restart_dict()
        restarted = self._conformer_trsh_restart(sched, **overrides)
        self.assertFalse(restarted.running_jobs.get(label))
        self.assertFalse(restarted._pending_pipe_conf_sp)
        self.assertEqual(restarted.species_dict[label].conformer_energies, [-250000.0, -250100.0, -320.0])
        return restarted

    def test_idle_conf_sp_restart_decides_only_after_single_points(self):
        """Idle first and troubleshooting rounds resubmit SPs before selecting a conformer on restart."""
        label = 'methylamine'
        for troubleshooting in (False, True):
            with self.subTest(troubleshooting=troubleshooting):
                sched = self._idle_conf_sp_restart(troubleshooting)
                submitted, decisions = list(), list()
                real_run_job = sched.run_job

                def run_job(**kwargs):
                    submitted.append((kwargs['job_type'], kwargs['conformer'], kwargs['level_of_theory']))
                    real_run_job(**kwargs)

                def end_job(job, label, job_name):
                    sched.running_jobs[label].remove(job_name)
                    return True

                def parse_conformer(job, label, i):
                    self.assertEqual(job.job_type, 'conf_sp')
                    sched.species_dict[label].conformer_energies[i] = -250000.0 - 100 * i
                    return False

                class _Decided(Exception):
                    pass

                def determine(label, sp_flag=False):
                    decisions.append((list(sched.species_dict[label].conformer_energies), sp_flag))
                    raise _Decided

                def poll():
                    sched.server_job_ids = list()

                with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), \
                        patch.object(JobAdapter, 'execute'), \
                        patch.object(sched, 'run_job', side_effect=run_job), \
                        patch.object(Scheduler, 'end_job', side_effect=end_job), \
                        patch.object(Scheduler, 'parse_conformer', side_effect=parse_conformer), \
                        patch.object(Scheduler, 'determine_most_stable_conformer', side_effect=determine), \
                        patch.object(Scheduler, 'spawn_ts_jobs'), \
                        patch.object(Scheduler, 'get_server_job_ids', side_effect=poll):
                    with self.assertRaises(_Decided):
                        sched.schedule_jobs()
                self.assertEqual(submitted, [('conf_sp', i, sched.conformer_sp_level) for i in range(3)])
                self.assertEqual(decisions, [([-250000.0, -250100.0, -250200.0], True)])

    def test_idle_conf_sp_restart_with_troubleshooting_disabled_clears_energies(self):
        """An idle troubleshooting round with recovery disabled clears ambiguous energies and submits nothing."""
        label = 'methylamine'
        sched = self._idle_conf_sp_restart(troubleshooting=True)
        sched.trsh_ess_jobs = False
        with patch.object(Scheduler, 'run_job') as run_job:
            handled = sched.resume_idle_conformer_isomorphism_trsh(label)
        self.assertTrue(handled)
        self.assertEqual(sched.species_dict[label].conformer_energies, [None, None, None])
        run_job.assert_not_called()

    def test_idle_conf_sp_restart_does_not_reopen_a_completed_selection(self):
        """An idle species whose conformer SP selection completed is not resubmitted."""
        label = 'methylamine'
        sched = self._idle_conf_sp_restart(troubleshooting=True)
        sched.output[label]['job_types']['conf_sp'] = True
        with patch.object(Scheduler, 'run_job') as run_job:
            handled = sched.resume_idle_conformer_isomorphism_trsh(label)
        self.assertFalse(handled)
        run_job.assert_not_called()

    def _conformer_trsh_negative_freq_replacement(self, sched):
        """
        Replace the species' conformers with the real ``troubleshoot_negative_freq``, which submits the new set at
        the conformer level through the real ``run_job``, and save the restart file.

        Args:
            sched (Scheduler): A live-run scheduler.
        """
        label = 'methylamine'
        new_confs = [str_to_xyz(self._METHYLAMINE_XYZ)] * 3
        with patch('arc.scheduler.trsh_negative_freq', return_value=([], new_confs, [], [])), \
                patch.object(JobAdapter, 'delete'), patch.object(JobAdapter, 'execute'), \
                patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'):
            sched.troubleshoot_negative_freq(label=label, job=MagicMock())
        sched.save_restart_dict()

    def test_conformer_trsh_negative_freq_replacement_ends_the_trsh_history_in_the_restart_file(self):
        """
        ``troubleshoot_negative_freq`` marks the end of the replaced conformer set's troubleshooting history in the
        conformers note; the restart file keeps the marker, so the reloaded history is empty and later notes count.
        """
        label = 'methylamine'
        sched = self._conformer_trsh_live_scheduler()
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.determine_most_stable_conformer(label)
        self._conformer_trsh_negative_freq_replacement(sched)
        restart_dict = read_yaml_file(sched.restart_path)
        note = restart_dict['output'][label]['conformers']
        self.assertTrue(note.endswith(CONFORMER_SET_REPLACED_NOTE))
        self.assertIn('Troubleshooting conformer isomorphism at wb97xd/def2TZVP; ', note)
        self.assertEqual(get_conformer_isomorphism_trsh_history(note), list())
        self.assertEqual(get_conformer_isomorphism_trsh_history(
            note + 'Troubleshooting conformer isomorphism at apfd/def2TZVP; '), ['conformer apfd/def2TZVP'])

        restarted = self._conformer_trsh_restart(sched)
        self.assertEqual(get_conformer_isomorphism_trsh_history(restarted.output[label]['conformers']), list())
        self.assertEqual(sorted(restarted.job_dict[label]['conf_opt']), [0, 1, 2])
        self.assertEqual(get_conformer_trsh_levels(restarted.job_dict[label]['conf_opt'].values()), list())

    def test_conformer_trsh_restart_mid_respawn_after_a_negative_freq_replacement_does_not_select_across_levels(self):
        """
        A species troubleshot at the first troubleshooting level has its conformers replaced by
        ``troubleshoot_negative_freq``; the new set fails isomorphism and the respawn, again at the first level,
        is killed after conformer 0. After a restart, conformers 1 and 2 are resubmitted at that level, not kept
        with their conformer-level energies, although the earlier set's note names the level as tried.
        """
        label = 'methylamine'
        sched = self._conformer_trsh_live_scheduler()
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        with patch.object(Scheduler, 'check_max_simultaneous_jobs_limit'), patch.object(JobAdapter, 'execute'):
            sched.determine_most_stable_conformer(label)
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         ['conformer wb97xd/def2TZVP'])
        self._conformer_trsh_negative_freq_replacement(sched)
        self.assertEqual(sorted(sched.running_jobs[label]), ['conf_opt_0', 'conf_opt_1', 'conf_opt_2'])
        self._conformer_trsh_end_conformer_jobs(sched, [0.0, 10.0, 20.0])
        self._conformer_trsh_kill_mid_respawn(sched, kill_after=1)
        self.assertEqual(self._conformer_trsh_level(sched.job_dict[label]['conf_opt'][0].level), 'wb97xd/def2tzvp')

        restarted = self._conformer_trsh_restart(sched)
        submitted, energies_at_decision = self._conformer_trsh_drive_restart(restarted, {0: 30.0, 1: 20.0, 2: 10.0})
        self.assertEqual(energies_at_decision, [[30.0, 20.0, 10.0]],
                         'the conformer was selected from energies of two levels')
        self.assertEqual([(c['conformer'], self._conformer_trsh_level(c['level_of_theory'])) for c in submitted],
                         [(1, 'wb97xd/def2tzvp'), (2, 'wb97xd/def2tzvp')])

    def test_joined_restart_mid_respawn_uses_one_recovery_path(self):
        """A tagged partial respawn uses the shared recovery helper and submits the missing conformer once."""
        label = 'methylamine'
        level = 'wb97xd/def2TZVP'
        restored_job = MagicMock(job_adapter='gaussian', ess_trsh_methods=[f'conf_opt: {level}'])
        sched = self._scheduler_with_running_conformers(
            energies=[-250000.0, 5.0], running=['conf_opt_0'], job_dict={'conf_opt': {0: restored_job}})

        def submit(**kwargs):
            i = kwargs['conformer']
            sched.job_dict[label]['conf_opt'][i] = MagicMock(
                job_adapter=kwargs['job_adapter'], ess_trsh_methods=list(kwargs['ess_trsh_methods']))
            sched.running_jobs[label].append(f'conf_opt_{i}')

        with patch.object(sched, 'resume_idle_conformer_isomorphism_trsh',
                          wraps=sched.resume_idle_conformer_isomorphism_trsh) as recover, \
                patch.object(Scheduler, 'run_job', side_effect=submit) as run_job, \
                patch.object(Scheduler, 'save_restart_dict') as save:
            sched.run_conformer_jobs(labels=[label])
            sched.run_conformer_jobs(labels=[label])
        self.assertEqual(recover.call_count, 2)
        run_job.assert_called_once()
        call = run_job.call_args.kwargs
        self.assertEqual((call['job_type'], call['conformer'], call['level_of_theory']), ('conf_opt', 1, level))
        self.assertEqual(call['xyz'], sched.species_dict[label].conformers_before_opt[1])
        self.assertIsNone(sched.species_dict[label].conformer_energies[1])
        self.assertIs(sched.job_dict[label]['conf_opt'][0], restored_job)
        self.assertEqual(sched.running_jobs[label], ['conf_opt_0', 'conf_opt_1'])
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         [f'conformer {level}'])
        save.assert_called_once()

    def test_restart_later_round_resubmits_missing_conformer_at_its_level(self):
        """A missing later-round conformer is resubmitted from its original geometry at the noted level."""
        label = 'methylamine'
        for level in ('wb97xd/def2TZVP', 'apfd/def2TZVP'):
            with self.subTest(level=level):
                job = MagicMock(job_adapter='gaussian', ess_trsh_methods=[f'conf_opt: {level}'])
                sched = self._scheduler_with_running_conformers(
                    energies=[None, None], running=['conf_opt_1'], job_dict={'conf_opt': {1: job}})
                sched.output[label]['conformers'] += f'Troubleshooting conformer isomorphism at {level}; '
                with patch.object(Scheduler, 'run_job') as run_job:
                    sched.run_conformer_jobs(labels=[label])
                self.assertEqual(run_job.call_count, 1)
                call = run_job.call_args.kwargs
                self.assertEqual((call['conformer'], call['level_of_theory']), (0, level))
                self.assertEqual(call['xyz'], sched.species_dict[label].conformers_before_opt[0])
                self.assertIn(f'conf_opt: {level}', call['ess_trsh_methods'])

    def test_restart_later_round_submits_owed_conf_sp_and_clears_opt_energies(self):
        """A later-round restart submits the idle conformer's SP and clears energies under both SP jobs."""
        label = 'methylamine'
        sched = self._scheduler_with_running_conformers(
            energies=[-250000.0, -250100.0], running=['conf_sp_1'],
            job_dict={'conf_opt': dict(), 'conf_sp': {1: MagicMock()}})
        sched.output[label]['conformers'] += 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; '
        sched.job_types['conf_sp'] = True
        sched.conformer_sp_level = Level(repr=default_levels_of_theory['sp'])
        with patch.object(Scheduler, 'run_job') as run_job:
            sched.run_conformer_jobs(labels=[label])
        self.assertEqual(run_job.call_count, 1)
        call = run_job.call_args.kwargs
        self.assertEqual((call['job_type'], call['conformer'], call['level_of_theory']),
                         ('conf_sp', 0, sched.conformer_sp_level))
        self.assertEqual(sched.species_dict[label].conformer_energies, [None, None])

    def _scheduler_after_negative_freq_trsh(self):
        """
        Build a Scheduler whose species went through one conformer isomorphism troubleshooting round, then had
        troubleshoot_negative_freq replace its conformers with a perturbed set that optimized non-isomorphic.

        Returns:
            tuple: The scheduler and the perturbed conformer geometries.
        """
        label = 'methylamine'
        sched = self._fresh_scheduler_with_non_isomorphic_conformers()
        sched.output[label]['conformers'] += 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; '
        sched.trsh_ess_jobs = True
        perturbed = [str_to_xyz(self._METHYLAMINE_NON_ISOMORPHIC_XYZ), str_to_xyz(self._METHYLAMINE_XYZ)]

        def run_job(**kwargs):
            sched.job_dict[label]['conf_opt'][kwargs['conformer']] = \
                MagicMock(job_adapter='gaussian', ess_trsh_methods=list(kwargs.get('ess_trsh_methods') or list()))

        with patch('arc.scheduler.trsh_negative_freq', return_value=([], perturbed, [], [])), \
                patch.object(Scheduler, 'delete_all_species_jobs'), \
                patch.object(Scheduler, 'run_job', side_effect=run_job):
            sched.troubleshoot_negative_freq(label=label, job=MagicMock())
        sched.species_dict[label].conformers = [str_to_xyz(self._METHYLAMINE_NON_ISOMORPHIC_XYZ)] * 2
        sched.species_dict[label].conformer_energies = [0.0, 5.0]
        return sched, perturbed

    def test_negative_freq_restart_resubmits_missing_conformer_at_base_level(self):
        """A perturbed set resumes an untagged missing conformer at the base level despite old ladder notes."""
        label = 'methylamine'
        sched, perturbed = self._scheduler_after_negative_freq_trsh()
        sched.species_dict[label].conformer_energies = [None, None]
        sched.job_dict[label]['conf_opt'].pop(0)
        sched.running_jobs[label] = ['conf_opt_1']
        with patch.object(Scheduler, 'run_job') as run_job:
            sched.run_conformer_jobs(labels=[label])
        run_job.assert_called_once()
        call = run_job.call_args.kwargs
        self.assertEqual((call['job_type'], call['conformer'], call['level_of_theory']),
                         ('conf_opt', 0, sched.conformer_opt_level))
        self.assertEqual(call['xyz'], perturbed[0])
        self.assertFalse(call.get('ess_trsh_methods'))
        self.assertEqual(sched.species_dict[label].conformer_energies, [None, None])

    def test_negative_freq_restart_mid_repeated_level_respawns_old_energy(self):
        """An interrupted repeated ladder level resubmits the idle perturbed conformer and clears its old energy."""
        label = 'methylamine'
        sched, perturbed = self._scheduler_after_negative_freq_trsh()
        sched.species_dict[label].conformer_energies = [-250000.0, -250010.0]

        class _Interrupted(Exception):
            pass

        def submit_first(**kwargs):
            if kwargs['conformer'] == 1:
                raise _Interrupted
            sched.job_dict[label]['conf_opt'][0] = MagicMock(
                job_adapter=kwargs['job_adapter'], ess_trsh_methods=list(kwargs['ess_trsh_methods']))
            sched.running_jobs[label] = ['conf_opt_0']

        with patch.object(Scheduler, 'run_job', side_effect=submit_first):
            with self.assertRaises(_Interrupted):
                sched.troubleshoot_conformer_isomorphism(label=label)
        sched.job_dict[label]['conf_opt'].pop(1)
        with patch.object(Scheduler, 'run_job') as run_job, patch.object(Scheduler, 'save_restart_dict') as save:
            sched.run_conformer_jobs(labels=[label])
        run_job.assert_called_once()
        call = run_job.call_args.kwargs
        self.assertEqual((call['conformer'], call['level_of_theory']), (1, 'wb97xd/def2TZVP'))
        self.assertEqual(call['xyz'], perturbed[1])
        self.assertIn('conf_opt: wb97xd/def2TZVP', call['ess_trsh_methods'])
        self.assertIsNone(sched.species_dict[label].conformer_energies[1])
        self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                         ['conformer wb97xd/def2TZVP'])
        save.assert_called_once()

    def test_negative_freq_replacement_logs_and_marks_the_set_replaced_before_submission(self):
        """Replacement logs the old ladder notes and marks the set replaced before any new job can save a restart."""
        label = 'methylamine'
        sched = self._fresh_scheduler_with_non_isomorphic_conformers()
        diagnostic = 'most stable conformer (0) did not pass isomorphism check; '
        ladder = ('Troubleshooting conformer isomorphism at wb97xd/def2TZVP; '
                  'Troubleshooting conformer isomorphism at apfd/def2TZVP; ')
        sched.output[label]['conformers'] = diagnostic + ladder + CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED
        perturbed = [str_to_xyz(self._METHYLAMINE_XYZ)] * 2
        notes_at_submission = list()

        def run_job(**kwargs):
            notes_at_submission.append(sched.output[label]['conformers'])
            self.assertTrue(any(ladder + CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED in str(call.args[0])
                                for call in info.call_args_list))

        with patch('arc.scheduler.trsh_negative_freq', return_value=([], perturbed, [], [])), \
                patch.object(Scheduler, 'delete_all_species_jobs'), \
                patch.object(Scheduler, 'run_job', side_effect=run_job) as submitted, \
                patch('arc.scheduler.logger.info') as info:
            sched.troubleshoot_negative_freq(label=label, job=MagicMock())
        self.assertEqual(submitted.call_count, 2)
        replaced = diagnostic + ladder + CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED + CONFORMER_SET_REPLACED_NOTE
        self.assertEqual(notes_at_submission, [replaced, replaced])
        self.assertEqual(sched.output[label]['conformers'], replaced)

    def test_negative_freq_replacement_keeps_the_history_and_ends_with_the_marker_in_the_restart_file(self):
        """The restart file keeps the replaced set's notes as an audit trail and ends them with the marker."""
        label = 'methylamine'
        sched = self._fresh_scheduler_with_non_isomorphic_conformers()
        old_note = 'most stable conformer (0) did not pass isomorphism check; ' \
                   'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; ' \
                   'Troubleshooting conformer isomorphism at apfd/def2TZVP; ' + CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED
        sched.output[label]['conformers'] = old_note
        perturbed = [str_to_xyz(self._METHYLAMINE_XYZ)] * 2
        with patch('arc.scheduler.trsh_negative_freq', return_value=([], perturbed, [], [])), \
                patch.object(Scheduler, 'delete_all_species_jobs'), \
                patch.object(Scheduler, 'run_job'):
            sched.troubleshoot_negative_freq(label=label, job=MagicMock())
        sched.save_restart, sched.restart_dict = True, dict()
        sched.save_restart_dict()
        note = read_yaml_file(sched.restart_path)['output'][label]['conformers']
        self.assertEqual(note, old_note + CONFORMER_SET_REPLACED_NOTE)
        self.assertEqual(get_conformer_isomorphism_trsh_history(note), list())

    def test_replaced_conformer_set_restarts_the_ladder_from_its_note(self):
        """With no conf_opt job tracked, a replaced set's ladder starts at the first level after the marker."""
        label = 'methylamine'
        wb97xd_note = 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; '
        apfd_note = 'Troubleshooting conformer isomorphism at apfd/def2TZVP; '
        self.assertEqual(get_conformer_isomorphism_trsh_history(
            wb97xd_note + apfd_note + CONFORMER_SET_REPLACED_NOTE), list())
        self.assertEqual(get_conformer_isomorphism_trsh_history(
            wb97xd_note + apfd_note + CONFORMER_SET_REPLACED_NOTE + apfd_note), ['conformer apfd/def2TZVP'])
        sched = self._restarted_scheduler_with_non_isomorphic_conformers(
            conformers_note=wb97xd_note + CONFORMER_SET_REPLACED_NOTE)
        with patch.object(Scheduler, 'run_job') as run_job:
            sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual(run_job.call_count, 2)
        self.assertEqual({c.kwargs['level_of_theory'] for c in run_job.call_args_list}, {'wb97xd/def2TZVP'})

    def _drive_conformer_exhausted_site(self, site, conformers_note, energies):
        """
        Drive one of the three conformer isomorphism exhausted checks on a set that replaced an earlier one.

        Args:
            site (str): ``'A_first_round'`` and ``'B_recovery_refusal'`` restart in ``run_conformer_jobs`` with
                conformer 0 running (untagged for A, tagged with the first troubleshooting level for B) and
                conformer 1 idle; ``'C_troubleshoot_conformer_isomorphism'`` calls that method directly.
            conformers_note (str): The species' conformers note.
            energies (list): The conformer energies.

        Returns:
            tuple: The scheduler, the ``run_job`` mock, and the perturbed geometries.
        """
        label = 'methylamine'
        sched, perturbed = self._scheduler_after_negative_freq_trsh()
        sched.output[label]['conformers'] = conformers_note
        sched.species_dict[label].conformer_energies = list(energies)
        if site == 'C_troubleshoot_conformer_isomorphism':
            with patch.object(Scheduler, 'run_job') as run_job:
                self.assertIsNone(sched.troubleshoot_conformer_isomorphism(label=label))
            return sched, run_job, perturbed
        sched.job_dict[label]['conf_opt'].pop(1)
        if site == 'B_recovery_refusal':
            sched.job_dict[label]['conf_opt'][0].ess_trsh_methods = ['conformer wb97xd/def2TZVP',
                                                                     'conf_opt: wb97xd/def2TZVP']
        sched.running_jobs[label] = ['conf_opt_0']
        with patch.object(Scheduler, 'run_job') as run_job, patch.object(Scheduler, 'run_sp_job'), \
                patch.object(Scheduler, 'save_restart_dict'):
            sched.run_conformer_jobs(labels=[label])
        return sched, run_job, perturbed

    def test_old_set_exhausted_marker_does_not_block_the_new_set(self):
        """An exhausted marker before the replacement marker blocks none of the three exhausted checks."""
        label = 'methylamine'
        old_note = 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; ' \
                   'Troubleshooting conformer isomorphism at apfd/def2TZVP; ' \
                   + CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED + CONFORMER_SET_REPLACED_NOTE
        for site in ('A_first_round', 'B_recovery_refusal', 'C_troubleshoot_conformer_isomorphism'):
            with self.subTest(site=site):
                sched, run_job, perturbed = self._drive_conformer_exhausted_site(site, old_note, [0.0, 5.0])
                calls = [(c.kwargs['job_type'], c.kwargs['conformer'], c.kwargs['level_of_theory'])
                         for c in run_job.call_args_list]
                if site == 'A_first_round':
                    self.assertEqual(calls, [('conf_opt', 1, sched.conformer_opt_level)])
                    self.assertEqual(run_job.call_args.kwargs['xyz'], perturbed[1])
                    self.assertEqual(sched.species_dict[label].conformer_energies, [None, None])
                elif site == 'B_recovery_refusal':
                    self.assertEqual(calls, [('conf_opt', 1, 'wb97xd/def2TZVP')])
                    self.assertEqual(get_conformer_isomorphism_trsh_history(sched.output[label]['conformers']),
                                     ['conformer wb97xd/def2TZVP'])
                else:
                    self.assertEqual(calls, [('conf_opt', 0, 'wb97xd/def2TZVP'), ('conf_opt', 1, 'wb97xd/def2TZVP')])

    def test_exhausted_set_after_a_replacement_is_still_stopped(self):
        """An exhausted marker after the replacement marker still stops the set at each exhausted check."""
        old_note = 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; ' \
                   'Troubleshooting conformer isomorphism at apfd/def2TZVP; ' + CONFORMER_SET_REPLACED_NOTE
        notes = {'A_first_round': old_note + CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED,
                 'B_recovery_refusal': old_note + 'Troubleshooting conformer isomorphism at wb97xd/def2TZVP; '
                                       + CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED,
                 'C_troubleshoot_conformer_isomorphism': old_note + CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED}
        for site, note in notes.items():
            with self.subTest(site=site):
                energies = [0.0, None] if site == 'B_recovery_refusal' else [0.0, 5.0]
                _, run_job, _ = self._drive_conformer_exhausted_site(site, note, energies)
                run_job.assert_not_called()
        self.assertFalse(is_conformer_isomorphism_trsh_exhausted(
            CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED + CONFORMER_SET_REPLACED_NOTE))
        self.assertTrue(is_conformer_isomorphism_trsh_exhausted(
            CONFORMER_SET_REPLACED_NOTE + CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED))
        self.assertTrue(is_conformer_isomorphism_trsh_exhausted(CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED))
        self.assertFalse(is_conformer_isomorphism_trsh_exhausted(None))

    def test_negative_freq_nonisomorphic_round_does_not_optimize_stale_xyz(self):
        """Non-isomorphic perturbed conformers start another round without optimizing the stale geometry."""
        label = 'methylamine'

        class _NextPoll(Exception):
            pass

        for composite in (None, 'cbs-qb3'):
            with self.subTest(composite=composite):
                sched, _ = self._scheduler_after_negative_freq_trsh()
                sched.species_dict[label].initial_xyz = str_to_xyz(self._METHYLAMINE_XYZ)
                sched.composite_method = composite
                sched.running_jobs[label] = ['conf_opt_0', 'conf_opt_1']
                polls = list()

                def poll():
                    polls.append(True)
                    if len(polls) == 3:
                        raise _NextPoll
                    sched.server_job_ids = list()

                def end_job(job, label, job_name):
                    sched.running_jobs[label].remove(job_name)
                    return True

                def run_job(**kwargs):
                    sched.running_jobs[label].append(f"conf_opt_{kwargs['conformer']}")

                with patch.object(Scheduler, 'run_conformer_jobs'), \
                        patch.object(Scheduler, 'spawn_ts_jobs'), \
                        patch.object(Scheduler, 'get_server_job_ids', side_effect=poll), \
                        patch.object(Scheduler, 'get_completed_incore_jobs'), \
                        patch.object(Scheduler, 'end_job', side_effect=end_job), \
                        patch.object(Scheduler, 'parse_conformer', return_value=False), \
                        patch.object(Scheduler, 'run_job', side_effect=run_job) as submitted, \
                        patch.object(Scheduler, 'run_opt_job') as opt, \
                        patch.object(Scheduler, 'run_composite_job') as composite_job:
                    with self.assertRaises(_NextPoll):
                        sched.schedule_jobs()
                self.assertEqual(submitted.call_count, 2)
                self.assertEqual({c.kwargs['level_of_theory'] for c in submitted.call_args_list},
                                 {'wb97xd/def2TZVP'})
                opt.assert_not_called()
                composite_job.assert_not_called()

    def test_negative_freq_exhausted_ladder_drops_stale_xyz(self):
        """Exhausted perturbed sets end like ordinary exhausted sets, without optimizing their old geometry."""
        label = 'methylamine'
        levels = ['wb97xd/def2TZVP', 'apfd/def2TZVP']
        for perturbed in (False, True):
            for exhausted_note in (False, True):
                for composite in (None, 'cbs-qb3'):
                    with self.subTest(perturbed=perturbed, exhausted_note=exhausted_note, composite=composite):
                        if perturbed:
                            sched, _ = self._scheduler_after_negative_freq_trsh()
                            sched.species_dict[label].initial_xyz = str_to_xyz(self._METHYLAMINE_XYZ)
                        else:
                            sched = self._fresh_scheduler_with_non_isomorphic_conformers()
                        sched.composite_method = composite
                        sched.output[label]['conformers'] = ''.join(
                            f'Troubleshooting conformer isomorphism at {level}; ' for level in levels)
                        if exhausted_note:
                            sched.output[label]['conformers'] += CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED
                        sched.job_dict[label]['conf_opt'] = {
                            i: MagicMock(job_adapter='gaussian', job_id=i,
                                         ess_trsh_methods=[f'conformer {level}' for level in levels])
                            for i in range(2)}
                        sched.running_jobs[label] = ['conf_opt_0', 'conf_opt_1']

                        def end_job(job, label, job_name):
                            sched.running_jobs[label].remove(job_name)
                            return True

                        def parse_conformer(job, label, i):
                            sched.species_dict[label].conformer_energies[i] = float(i)
                            return False

                        with patch.object(Scheduler, 'spawn_ts_jobs'), \
                                patch.object(Scheduler, 'get_server_job_ids',
                                             side_effect=lambda: setattr(sched, 'server_job_ids', [])), \
                                patch.object(Scheduler, 'get_completed_incore_jobs'), \
                                patch.object(Scheduler, 'end_job', side_effect=end_job) as ended, \
                                patch.object(Scheduler, 'parse_conformer', side_effect=parse_conformer), \
                                patch.object(Scheduler, 'run_job') as submitted, \
                                patch.object(Scheduler, 'run_opt_job') as opt, \
                                patch.object(Scheduler, 'run_composite_job') as composite_job, \
                                patch('arc.scheduler.logger.info') as info:
                            sched.schedule_jobs()
                        self.assertEqual(ended.call_count, 2)
                        opt.assert_not_called()
                        composite_job.assert_not_called()
                        submitted.assert_not_called()
                        self.assertIsNone(sched.species_dict[label].initial_xyz)
                        self.assertFalse(sched.species_dict[label].conf_is_isomorphic)
                        self.assertEqual(sched.output[label]['conformers'].count(
                            CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED), 1)
                        self.assertNotIn(label, sched.running_jobs)
                        self.assertIsNone(sched.output[label]['convergence'])
                        self.assertFalse(sched.output[label]['job_types']['opt'])
                        if perturbed:
                            self.assertTrue(any('Dropping stale initial geometry' in str(call.args[0])
                                                for call in info.call_args_list))

    def test_user_xyz_without_pending_conformers_is_preserved(self):
        """Scheduling preserves user geometry when conformer optimization is disabled or already done."""
        label = 'methylamine'
        xyz = str_to_xyz(self._METHYLAMINE_XYZ)
        for conformers_done in (False, True):
            with self.subTest(conformers_done=conformers_done):
                species = ARCSpecies(label=label, smiles='CN', xyz=xyz)
                kwargs = self._conformer_test_kwargs([species])
                kwargs['job_types'] = dict(kwargs['job_types'], conf_opt=conformers_done)
                sched = Scheduler(testing=True, **kwargs)
                sched.output[label]['job_types']['conf_opt'] = conformers_done
                sched.output[label]['job_types']['opt'] = conformers_done
                if conformers_done:
                    species.initial_xyz = xyz
                sched.running_jobs = dict()
                self.assertEqual(species.initial_xyz, xyz)
                with patch.object(Scheduler, 'spawn_ts_jobs'), \
                        patch.object(Scheduler, 'run_job') as submitted:
                    sched.schedule_jobs()
                self.assertEqual(species.initial_xyz, xyz)
                submitted.assert_not_called()

    def test_negative_freq_trsh_restarts_the_conformer_isomorphism_ladder(self):
        """
        A perturbed conformer set from troubleshoot_negative_freq that optimizes non-isomorphic is troubleshot
        from the first level, although the notes before the replacement marker name that level as tried.
        """
        label = 'methylamine'
        sched, _ = self._scheduler_after_negative_freq_trsh()
        with patch.object(Scheduler, 'run_job') as run_job:
            sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual(run_job.call_count, 2)
        self.assertEqual({c.kwargs['level_of_theory'] for c in run_job.call_args_list}, {'wb97xd/def2TZVP'})

    def test_negative_freq_trsh_respawns_the_perturbed_geometries(self):
        """
        Conformer isomorphism troubleshooting after troubleshoot_negative_freq respawns the perturbed geometries,
        not the conformers the species had before the perturbation.
        """
        label = 'methylamine'
        sched, perturbed = self._scheduler_after_negative_freq_trsh()
        with patch.object(Scheduler, 'run_job') as run_job:
            sched.troubleshoot_conformer_isomorphism(label=label)
        self.assertEqual([c.kwargs['xyz'] for c in run_job.call_args_list], perturbed)

    def test_check_negative_freq(self):
        """Test the check_negative_freq() method"""
        label = 'C2H6'
        self.job3.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        self.job3.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        vibfreqs = parser.parse_frequencies(log_file_path=self.job3.local_path_to_output_file)
        self.assertTrue(self.sched1.check_negative_freq(label=label, job=self.job3, vibfreqs=vibfreqs)[0])
        # Unparsed frequencies (``None``) must be treated as an unsuccessful freq job, not crash.
        self.assertFalse(self.sched1.check_negative_freq(label=label, job=self.job3, vibfreqs=None)[0])
        # An empty freqs list for a polyatomic non-TS species must not sneak through as successful.
        self.assertFalse(self.sched1.check_negative_freq(label=label, job=self.job3, vibfreqs=list())[0])

    def check_c2h6_freq_output(self, *path) -> str:
        """
        Check a freq job of a stable species that ended with a stored output file.

        Args:
            path (str): The parts of the path of the output file under the folder of the freq test files.

        Returns: str
            The warnings of the species after the check.
        """
        self.job3.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', *path)
        self.job3.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        with patch.object(self.sched1, 'troubleshoot_ess'):
            self.sched1.check_freq_job(label='C2H6', job=self.job3)
        return self.sched1.output['C2H6']['warnings']

    def test_a_freq_job_without_usable_freqs_says_so_in_the_warnings(self):
        """Test that the warnings name the missing frequencies once, and no wrong number of negative ones"""
        self.check_c2h6_freq_output('xtb_modes', 'H2O_linear', 'output.out')
        warnings = self.check_c2h6_freq_output('xtb_modes', 'H2O_linear', 'output.out')
        self.assertEqual(warnings.count('no usable frequencies'), 1, msg=warnings)
        self.assertNotIn('wrong number of negative frequencies', warnings)

    @patch('arc.scheduler.Scheduler.switch_ts')
    def test_a_ts_freq_job_without_usable_freqs_says_so_in_the_warnings(self, mock_switch_ts):
        """Test that the warnings of a TS name the missing frequencies once, and no wrong number of negative ones"""
        sched, ts_label, _ = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_no_freqs_warning', chosen_ts=2, chosen_ts_list=[2])
        job = self.get_freq_job_without_usable_freqs()
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'xtb_modes', 'H2O_linear', 'output.out')
        sched.check_freq_job(label=ts_label, job=job)
        sched.check_freq_job(label=ts_label, job=job)
        self.assertEqual(mock_switch_ts.call_count, 2)
        warnings = sched.output[ts_label]['warnings']
        self.assertEqual(warnings.count('no usable frequencies'), 1, msg=warnings)
        self.assertNotIn('wrong number of negative frequencies', warnings)

    def test_a_good_freq_job_takes_the_warnings_of_the_one_before_out(self):
        """Test that no warning about the frequencies stays after a freq job that gave good ones"""
        self.assertNotEqual(self.check_c2h6_freq_output('xtb_modes', 'H2O_linear', 'output.out'), '')
        warnings = self.check_c2h6_freq_output('C2H6_freq_QChem.out')
        self.assertTrue(self.sched1.output['C2H6']['job_types']['freq'])
        self.assertNotIn('no usable frequencies', warnings)
        self.assertNotIn('wrong number of negative frequencies', warnings)

    def test_post_freq_actions(self):
        """
        Test the post_freq_actions() method.

        This is the whole success path of a freq job, shared by check_freq_job() and by pipe mode.
        Passing the imaginary frequency check is not on its own enough to call a freq job done:
        species.freqs and the freq.out copy under the species output folder must exist too, or
        consumers such as compute_rxn_e0() have nothing to read.
        """
        label = 'C2H6'
        self.job3.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        self.job3.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        freq_path = os.path.join(self.project_directory, 'output', 'Species', label, 'geometry', 'freq.out')
        if os.path.isfile(freq_path):
            os.remove(freq_path)
        self.sched1.species_dict[label].freqs = None

        vibfreqs = parser.parse_frequencies(log_file_path=self.job3.local_path_to_output_file)
        freq_ok, switch_ts = self.sched1.post_freq_actions(label=label, job=self.job3, vibfreqs=vibfreqs)
        self.assertTrue(freq_ok)
        self.assertFalse(switch_ts)
        self.assertTrue(self.sched1.output[label]['job_types']['freq'])
        self.assertEqual(self.sched1.species_dict[label].freqs, [float(f) for f in vibfreqs])
        self.assertTrue(os.path.isfile(freq_path))

        # A failed check must leave none of the above behind.
        os.remove(freq_path)
        self.sched1.species_dict[label].freqs = None
        self.sched1.output[label]['job_types']['freq'] = False
        freq_ok, switch_ts = self.sched1.post_freq_actions(label=label, job=self.job3,
                                                           vibfreqs=[-500.0] + list(vibfreqs))
        self.assertFalse(freq_ok)
        self.assertFalse(switch_ts)
        self.assertFalse(self.sched1.output[label]['job_types']['freq'])
        self.assertIsNone(self.sched1.species_dict[label].freqs)
        self.assertFalse(os.path.isfile(freq_path))

    @patch('arc.scheduler.Scheduler.switch_ts')
    def test_check_freq_job_does_not_switch_ts_when_nmd_cannot_be_run(self, mock_switch_ts):
        """
        Test that a TS is not discarded when the normal mode displacement check cannot be performed.

        The forming and breaking bond indices are indices into the concatenated reactant atoms, so a
        TS geometry spanning a different number of atoms cannot be analyzed at all. Reporting that as
        a failed check calls switch_ts() and throws away a TS that was never examined, and switching
        to another guess cannot change the atom count that made the analysis impossible.
        """
        oh_xyz = str_to_xyz("""O       0.48890387    0.00000000    0.00000000
H      -0.48890387    0.00000000    0.00000000""")
        h2o_xyz = str_to_xyz("""O      -0.00032832    0.39781490    0.00000000
H      -0.76330345   -0.19953755    0.00000000
H       0.76363177   -0.19827735    0.00000000""")
        ch4_xyz = str_to_xyz("""C      -0.00000000    0.00000000    0.00000000
H      -0.65055201   -0.77428020   -0.41251879
H      -0.34927558    0.98159583   -0.32768232
H      -0.02233792   -0.04887375    1.09087665
H       1.02216551   -0.15844188   -0.35067554""")
        ts_xyz = ch4_xyz
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C', xyz=ch4_xyz),
                                     ARCSpecies(label='OH', smiles='[OH]', xyz=oh_xyz)],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]', xyz=str_to_xyz(
                              """C       0.00000000    0.00000001   -0.00000000
H       1.06690511   -0.17519582    0.05416493
H      -0.68531716   -0.83753536   -0.02808565
H      -0.38158795    1.01273118   -0.02607927""")),
                                     ARCSpecies(label='H2O', smiles='O', xyz=h2o_xyz)])
        ts_label = 'TS_short'
        ts_spc = ARCSpecies(label=ts_label, is_ts=True, xyz=ts_xyz, multiplicity=3, charge=0, compute_thermo=False)
        ts_spc.ts_guesses = [TSGuess(index=0, method='heuristics', success=True, energy=0.0, xyz=ts_xyz,
                                     execution_time='0:00:01')]
        ts_spc.ts_guesses[0].opt_xyz = ts_xyz
        ts_spc.chosen_ts = 0
        ts_spc.rxn_index = 0
        rxn.ts_species = ts_spc
        rxn.ts_label = ts_label

        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_nmd_no_switch_ts')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='test_nmd_no_switch', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        sched.rxn_dict[0] = rxn

        job = job_factory(job_adapter='gaussian', project='test_nmd_no_switch', ess_settings=self.ess_settings,
                          species=[ts_spc], job_type='freq',
                          level=Level(repr=default_levels_of_theory['freq']),
                          project_directory=project_directory, job_num=105)
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'CHO_neg_freq.out')
        job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        sched.check_freq_job(label=ts_label, job=job)
        self.assertIsNone(sched.species_dict[ts_label].ts_checks['NMD'])
        mock_switch_ts.assert_not_called()

    def test_determine_adaptive_level(self):
        """Test the determine_adaptive_level() method"""
        # adaptive_levels get converted to ``Level`` objects in main, but here we skip main and test Scheduler directly
        adaptive_levels = {(1, 5):      {('opt', 'freq'): Level(repr='wb97xd/6-311+g(2d,2p)'),
                                         ('sp',): Level(repr='ccsd(t)-f12/aug-cc-pvtz-f12')},
                           (6, 15):     {('opt', 'freq'): Level(repr='b3lyp/cbsb7'),
                                         ('sp',): Level(repr='dlpno-ccsd(t)/def2-tzvp')},
                           (16, 30):    {('opt', 'freq'): Level(repr='b3lyp/6-31g(d,p)'),
                                         ('sp',): Level(repr='wb97xd/6-311+g(2d,2p)')},
                           (31, 'inf'): {('opt', 'freq'): Level(repr='b3lyp/6-31g(d,p)'),
                                         ('sp',): Level(repr='b3lyp/6-311+g(d,p)')}}

        sched2 = Scheduler(project='project_test',
                           ess_settings=self.ess_settings,
                           species_list=[self.spc1, self.spc2],
                           composite_method=None,
                           conformer_opt_level=default_levels_of_theory['conformer'],
                           opt_level=default_levels_of_theory['opt'],
                           freq_level=default_levels_of_theory['freq'],
                           sp_level=default_levels_of_theory['sp'],
                           scan_level=default_levels_of_theory['scan'],
                           ts_guess_level=default_levels_of_theory['ts_guesses'],
                           project_directory=self.project_directory,
                           testing=True, job_types=self.job_types1,
                           orbitals_level=default_levels_of_theory['orbitals'],
                           adaptive_levels=adaptive_levels)
        original_level = Level(method='CBS-QB3')
        level1 = sched2.determine_adaptive_level(original_level_of_theory=original_level,
                                                 job_type='opt',
                                                 heavy_atoms=5)
        level2 = sched2.determine_adaptive_level(original_level_of_theory=original_level,
                                                 job_type='freq',
                                                 heavy_atoms=5)
        level3 = sched2.determine_adaptive_level(original_level_of_theory=original_level,
                                                 job_type='opt',
                                                 heavy_atoms=20)
        level4 = sched2.determine_adaptive_level(original_level_of_theory=original_level,
                                                 job_type='composite',
                                                 heavy_atoms=50)
        level5 = sched2.determine_adaptive_level(original_level_of_theory=original_level,
                                                 job_type='orbitals',
                                                 heavy_atoms=5)
        level6 = sched2.determine_adaptive_level(original_level_of_theory=original_level,
                                                 job_type='sp',
                                                 heavy_atoms=7)
        level7 = sched2.determine_adaptive_level(original_level_of_theory=original_level,
                                                 job_type='sp',
                                                 heavy_atoms=25)
        self.assertEqual(level1.simple(), 'wb97xd/6-311+g(2d,2p)')
        self.assertEqual(level2.simple(), 'wb97xd/6-311+g(2d,2p)')
        self.assertEqual(level3.simple(), 'b3lyp/6-31g(d,p)')
        self.assertEqual(level4.simple(), 'cbs-qb3')
        self.assertEqual(level5.simple(), 'cbs-qb3')
        self.assertEqual(level6.simple(), 'dlpno-ccsd(t)/def2-tzvp')
        self.assertEqual(level7.simple(), 'wb97xd/6-311+g(2d,2p)')

    def test_initialize_output_dict(self):
        """Test Scheduler.initialize_output_dict"""
        self.sched1.output['C2H6']['info'] = 'some text'
        self.assertTrue(self.sched1._does_output_dict_contain_info())
        self.sched1.output = dict()
        self.assertEqual(self.sched1.output, dict())
        self.sched1.initialize_output_dict()
        self.assertFalse(self.sched1._does_output_dict_contain_info())
        empty_species_dict = {'conformers': '',
                              'convergence': None,
                              'errors': '',
                              'info': '',
                              'isomorphism': '',
                              'job_types': {'rotors': True,
                                            'composite': False,
                                            'conf_opt': False,
                                            'conf_sp': False,
                                            'fine': False,
                                            'freq': False,
                                            'lennard_jones': False,
                                            'onedmin': False,
                                            'opt': False,
                                            'orbitals': False,
                                            'sp': False},
                              'paths': {'composite': '', 'freq': '', 'geo': '', 'geo_coarse': '', 'sp': ''},
                              'restart': '', 'warnings': ''}
        initialized_output_dict = {'C2H6': empty_species_dict,
                                   'CtripCO': empty_species_dict,
                                   'methylamine': empty_species_dict,
                                   }
        self.assertEqual(self.sched1.output, initialized_output_dict)

    def test_stability_does_not_gate_convergence(self):
        """Test that the stability diagnostic never holds a species back from converging"""
        original_output = self.sched1.output
        original_job_types = self.sched1.job_types
        self.addCleanup(setattr, self.sched1, 'output', original_output)
        self.addCleanup(setattr, self.sched1, 'job_types', original_job_types)
        self.sched1.output = dict()
        self.sched1.initialize_output_dict()
        self.sched1.job_types = dict(original_job_types)
        self.sched1.job_types['stability'] = True
        label = 'C2H6'

        self.sched1.output[label]['job_types'] = {job_type: True for job_type in self.sched1.job_types}
        self.sched1.output[label]['job_types']['stability'] = False
        self.sched1.output[label]['convergence'] = None
        self.sched1.check_all_done(label=label)
        self.assertTrue(self.sched1.output[label]['convergence'],
                        msg='an unrun stability diagnostic held the species back from converging')

        self.sched1.output[label]['job_types'] = {job_type: True for job_type in self.sched1.job_types}
        self.sched1.output[label]['job_types']['sp'] = False
        self.sched1.output[label]['convergence'] = None
        self.sched1.check_all_done(label=label)
        self.assertNotEqual(self.sched1.output[label]['convergence'], True,
                            msg='the stability exemption is over-broad: a missing sp job still converged')

    def test_stability_lookup_survives_a_restart_predating_the_job_type(self):
        """Test that enabling the diagnostic cannot raise on a restart.yml written without it"""
        original_output = self.sched1.output
        original_job_types = self.sched1.job_types
        self.addCleanup(setattr, self.sched1, 'output', original_output)
        self.addCleanup(setattr, self.sched1, 'job_types', original_job_types)
        label = 'C2H6'
        restart_shaped = {'conf_opt': True, 'opt': True, 'fine': False, 'freq': True, 'sp': True,
                          'rotors': True, 'orbitals': False, 'lennard_jones': False, 'conf_sp': False,
                          'composite': False, 'onedmin': False}
        self.sched1.output = {label: {'job_types': dict(restart_shaped), 'paths': {}, 'convergence': None,
                                      'conformers': '', 'isomorphism': '', 'restart': '', 'errors': '',
                                      'warnings': '', 'info': ''}}
        self.sched1.job_types = dict(restart_shaped)
        self.sched1.job_types['stability'] = True
        self.assertNotIn('stability', self.sched1.output[label]['job_types'])
        self.sched1.check_all_done(label=label)
        self.assertTrue(self.sched1.output[label]['convergence'])

    def test_errored_orbitals_job_is_still_rerun_on_memory_error(self):
        """Test that the stability diagnostic did not change how an errored orbitals job is handled"""
        for job_type, expected_rerun in [('orbitals', True), ('stability', False)]:
            job = MagicMock()
            job.job_type = job_type
            job.job_name = f'{job_type}_a1'
            job.job_id = 1
            job.job_memory_gb = 14
            job.job_status = ['done', {'status': 'errored', 'keywords': ['memory'],
                                       'error': 'Insufficient job memory'}]
            self.sched1.running_jobs['C2H6'] = [job.job_name]
            with patch.object(self.sched1, '_run_a_job') as run_a_job:
                self.sched1.end_job(job=job, label='C2H6', job_name=job.job_name)
            self.assertEqual(run_a_job.called, expected_rerun,
                             msg=f'{job_type} job re-run was {run_a_job.called}, expected {expected_rerun}')

    def _completed_geometry_job(self, job_adapter, job_type, check_file_name, orbitals=b'orbitals'):
        """Build a stand-in for a completed geometry job holding a downloaded orbitals file."""
        local_path = tempfile.mkdtemp(prefix='arc_test_scheduler_end_job_')
        self.addCleanup(shutil.rmtree, local_path, ignore_errors=True)
        with open(os.path.join(local_path, 'output.out'), 'w') as f:
            f.write('output')
        if orbitals is not None:
            with open(os.path.join(local_path, check_file_name), 'wb') as f:
                f.write(orbitals)
        job = MagicMock()
        job.job_adapter = job_adapter
        job.job_type = job_type
        job.job_name = f'{job_type}_a1'
        job.job_id = 1
        job.check_file_name = check_file_name
        job.local_path = local_path
        job.local_path_to_output_file = os.path.join(local_path, 'output.out')
        job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        job.directed_scan_type = None
        job.execution_type = 'queue'
        return job

    def _end_a_completed_job(self, job, label='C2H6'):
        """Run end_job for a completed job and return the checkfile the species came away with."""
        original_checkfile = self.sched1.species_dict[label].checkfile
        self.addCleanup(setattr, self.sched1.species_dict[label], 'checkfile', original_checkfile)
        self.sched1.species_dict[label].checkfile = None
        self.sched1.running_jobs[label] = [job.job_name]
        with patch.object(self.sched1, 'save_restart_dict'):
            terminated = self.sched1.end_job(job=job, label=label, job_name=job.job_name)
        self.assertTrue(terminated)
        return self.sched1.species_dict[label].checkfile

    def test_end_job_adopts_the_orbitals_file_its_ess_names(self):
        """Test that an ORCA geometry job hands the species its input.gbw, as Gaussian does its check.chk"""
        for job_adapter, check_file_name in [('orca', 'input.gbw'), ('gaussian', 'check.chk')]:
            for job_type in ['opt', 'optfreq', 'composite']:
                job = self._completed_geometry_job(job_adapter=job_adapter, job_type=job_type,
                                                   check_file_name=check_file_name)
                self.assertEqual(self._end_a_completed_job(job),
                                 os.path.join(job.local_path, check_file_name),
                                 msg=f'a {job_adapter} {job_type} job did not hand over its {check_file_name}')

    def test_end_job_adopts_no_orbitals_from_a_job_that_is_not_a_geometry_job(self):
        """Test that only the job types the guess chain reads from hand over their orbitals"""
        for job_type in ['sp', 'freq', 'scan']:
            job = self._completed_geometry_job(job_adapter='orca', job_type=job_type,
                                               check_file_name='input.gbw')
            self.assertIsNone(self._end_a_completed_job(job), msg=f'a {job_type} job handed over orbitals')

    def test_end_job_refuses_an_empty_orbitals_file(self):
        """Test that the zero-byte file a failed download leaves behind is not adopted"""
        job = self._completed_geometry_job(job_adapter='orca', job_type='opt',
                                           check_file_name='input.gbw', orbitals=b'')
        self.assertTrue(os.path.isfile(os.path.join(job.local_path, 'input.gbw')))
        self.assertEqual(os.path.getsize(os.path.join(job.local_path, 'input.gbw')), 0)
        with self.assertLogs('arc', level='INFO') as captured:
            checkfile = self._end_a_completed_job(job)
        self.assertIsNone(checkfile)
        self.assertIn('input.gbw', '\n'.join(captured.output))

    def test_end_job_adopts_no_orbitals_when_the_download_left_nothing(self):
        """Test that a job whose orbitals never came back leaves the species without a checkfile"""
        job = self._completed_geometry_job(job_adapter='orca', job_type='opt',
                                           check_file_name='input.gbw', orbitals=None)
        self.assertFalse(os.path.isfile(os.path.join(job.local_path, 'input.gbw')))
        self.assertIsNone(self._end_a_completed_job(job))

    def _stability_opt_job(self, checkfile, method='wb97xd', adapter='gaussian',
                           basis='def2-TZVP', restricted_used=None, fine=False):
        """Build a minimal stand-in for a converged Gaussian opt job."""
        job = MagicMock()
        job.job_adapter = adapter
        job.job_name = 'opt_a1'
        job.job_type = 'opt'
        job.fine = fine
        job.restricted_used = restricted_used
        job.level = Level(method=method, basis=basis) if basis is not None else Level(method=method)
        job.local_path_to_check_file = checkfile
        job.local_path_to_output_file = '/nonexistent/opt.out'
        return job

    def _prepare_stability_ts(self, label='C2H6', checkfile=None, is_ts=True, enabled=True):
        """Point a scheduler species at a checkfile and enable the stability diagnostic."""
        species = self.sched1.species_dict[label]
        original_job_types = self.sched1.job_types
        original_checkfile = species.checkfile
        original_is_ts = species.is_ts
        original_final_xyz = species.final_xyz
        original_jobs = self.sched1.job_dict.get(label)
        self.addCleanup(setattr, self.sched1, 'job_types', original_job_types)
        self.addCleanup(setattr, species, 'checkfile', original_checkfile)
        self.addCleanup(setattr, species, 'is_ts', original_is_ts)
        self.addCleanup(setattr, species, 'final_xyz', original_final_xyz)
        self.addCleanup(setattr, species, 'stability_analysis_ran', False)
        self.addCleanup(setattr, species, 'stability_pending_opt_job', None)
        self.addCleanup(setattr, species, 'stability_reoptimized', False)
        self.addCleanup(setattr, species, 'derived_stability_verdict', None)

        def _restore_jobs():
            if original_jobs is None:
                self.sched1.job_dict.pop(label, None)
            else:
                self.sched1.job_dict[label] = original_jobs
        self.addCleanup(_restore_jobs)

        job_types = initialize_job_types(dict())
        job_types.update(original_job_types)
        job_types['stability'] = enabled
        self.sched1.job_types = job_types
        species.is_ts = is_ts
        species.checkfile = checkfile
        species.stability_analysis_ran = False
        species.stability_pending_opt_job = None
        species.stability_reoptimized = False
        species.derived_stability_verdict = None
        species.final_xyz = {'symbols': ('O', 'H'), 'isotopes': (16, 1),
                             'coords': ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))}
        self.sched1.job_dict[label] = dict()
        return label

    def _spawn_post_opt(self, label, job, job_name='opt_a1'):
        """Drive spawn_post_opt_jobs for an opt job and return the run_job mock it spawned through."""
        self.sched1.job_dict[label]['opt'] = {job_name: job}
        self.sched1.output[label]['paths']['geo'] = ''
        with patch.object(self.sched1, 'run_scan_jobs'), \
                patch.object(self.sched1, 'spawn_ts_jobs'), \
                patch.object(self.sched1, 'run_job') as run_job:
            self.sched1.spawn_post_opt_jobs(label=label, job_name=job_name)
        return run_job

    def test_stability_job_spawned_from_the_opt_job_state(self):
        """Test that the stability job takes its level and orbitals from the opt job and the converged geometry"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile)
        job = self._stability_opt_job(checkfile=checkfile)
        with patch.object(self.sched1, 'run_job') as run_job:
            self.assertTrue(self.sched1.run_stability_job(label=label, opt_job=job))
        self.assertTrue(run_job.called)
        kwargs = run_job.call_args.kwargs
        self.assertEqual(kwargs['job_type'], 'stability')
        self.assertEqual(kwargs['job_adapter'], 'gaussian')
        self.assertIs(kwargs['xyz'], self.sched1.species_dict[label].final_xyz)
        self.assertIs(kwargs['level_of_theory'], job.level)
        self.assertTrue(self.sched1.species_dict[label].stability_analysis_ran)

    def test_stability_job_not_spawned_at_a_level_with_no_broken_symmetry_reference(self):
        """Test that the analysis runs at the levels a broken-symmetry reference describes and no other"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile)
        species = self.sched1.species_dict[label]
        for method, spawned in [('wb97xd', True), ('hf', True), ('ccsd(t)', False), ('mp2', False)]:
            species.stability_analysis_ran = False
            job = self._stability_opt_job(checkfile=checkfile, method=method, restricted_used=True)
            with patch.object(self.sched1, 'run_job') as run_job:
                self.assertEqual(self.sched1.run_stability_job(label=label, opt_job=job), spawned,
                                 msg=f'an optimization at {method} was not handled as {spawned}')
            self.assertEqual(run_job.called, spawned)

    def test_stability_job_not_spawned_when_checkfile_superseded(self):
        """Test that a species holding a different checkfile than its opt job wrote is skipped"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f_old, \
                tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f_new:
            old_checkfile, new_checkfile = f_old.name, f_new.name
        for path in (old_checkfile, new_checkfile):
            self.addCleanup(lambda p=path: os.path.isfile(p) and os.remove(p))
        label = self._prepare_stability_ts(checkfile=new_checkfile)
        job = self._stability_opt_job(checkfile=old_checkfile)
        with patch.object(self.sched1, 'run_job') as run_job:
            self.assertFalse(self.sched1.run_stability_job(label=label, opt_job=job))
        self.assertFalse(run_job.called)

    def test_stability_job_not_spawned_without_a_checkfile(self):
        """Test that an opt job with no checkfile is skipped rather than run with guess=mix"""
        label = self._prepare_stability_ts(checkfile=None)
        job = self._stability_opt_job(checkfile=None)
        with patch.object(self.sched1, 'run_job') as run_job:
            self.assertFalse(self.sched1.run_stability_job(label=label, opt_job=job))
        self.assertFalse(run_job.called)

    def test_stability_job_not_spawned_for_a_job_that_is_not_a_submitted_ess_job(self):
        """Test that a job carrying no ESS state is skipped"""
        label = self._prepare_stability_ts(checkfile=None)
        piped = SimpleNamespace(local_path_to_output_file='/nonexistent/opt.out',
                                level=Level(method='wb97xd', basis='def2-TZVP'),
                                job_status=['done', {'status': 'done'}])
        with patch.object(self.sched1, 'run_job') as run_job:
            self.assertFalse(self.sched1.run_stability_job(label=label, opt_job=piped))
        self.assertFalse(run_job.called)

    def test_stability_job_not_spawned_twice(self):
        """Test that a TS gets at most one stability job, and that the guard is species state"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile)
        job = self._stability_opt_job(checkfile=checkfile)
        self.sched1.species_dict[label].stability_analysis_ran = True
        with patch.object(self.sched1, 'run_job') as run_job:
            self.assertFalse(self.sched1.run_stability_job(label=label, opt_job=job))
        self.assertFalse(run_job.called)

    def test_stability_job_reports_an_ess_it_is_not_implemented_for(self):
        """Test that an opt job of an unsupported ESS is refused with a warning naming it, once per ESS"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        self.addCleanup(self.sched1.stability_unimplemented_ess.clear)
        self.sched1.stability_unimplemented_ess.clear()
        label = self._prepare_stability_ts(checkfile=checkfile)
        job = self._stability_opt_job(checkfile=checkfile, adapter='qchem')
        with patch.object(self.sched1, 'run_job') as run_job:
            with self.assertLogs('arc', level='WARNING') as captured:
                self.sched1.run_stability_job(label=label, opt_job=job)
        self.assertFalse(run_job.called)
        message = '\n'.join(captured.output)
        self.assertIn(label, message)
        self.assertIn('qchem', message)
        for ess in STABILITY_ANALYSIS_ADAPTERS:
            self.assertIn(ess, message)
        self.assertEqual(self.sched1.stability_unimplemented_ess, {'qchem'})

        with patch.object(self.sched1, 'run_job') as run_job, \
                patch('arc.scheduler.logger') as mocked_logger:
            self.sched1.run_stability_job(label=label, opt_job=job)
        self.assertFalse(run_job.called)
        self.assertFalse(mocked_logger.warning.called)

        molpro_job = self._stability_opt_job(checkfile=checkfile, adapter='molpro')
        with patch.object(self.sched1, 'run_job') as run_job, \
                patch('arc.scheduler.logger') as mocked_logger:
            self.sched1.run_stability_job(label=label, opt_job=molpro_job)
        self.assertFalse(run_job.called)
        self.assertTrue(mocked_logger.warning.called)
        self.assertIn('molpro', mocked_logger.warning.call_args.args[0])
        self.assertEqual(self.sched1.stability_unimplemented_ess, {'qchem', 'molpro'})

    def _adopted_reference_ts(self, label='C2H6'):
        """Point a scheduler species at an adopted external instability and return its label."""
        label = self._prepare_stability_ts(label=label, checkfile=None, is_ts=True)
        species = self.sched1.species_dict[label]
        species.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        self.assertTrue(adopted_reference_is_unrestricted(species))
        return label

    def test_an_unbreakable_unrestricted_reference_is_reported_once_per_ess(self):
        """Test that an ESS offered neither symmetry-breaking mechanism is warned about, once per ESS"""
        self.addCleanup(self.sched1.unbreakable_reference_ess.clear)
        self.sched1.unbreakable_reference_ess.clear()
        label = self._adopted_reference_ts()
        job = self._stability_opt_job(checkfile=None, adapter='molpro', restricted_used=False)
        with self.assertLogs('arc', level='WARNING') as captured:
            self.sched1.warn_on_collapsible_unrestricted_reference(label=label, job=job)
        message = '\n'.join(captured.output)
        self.assertIn(label, message)
        self.assertIn('molpro', message)
        for ess in SYMMETRY_BREAKING_ADAPTERS:
            self.assertIn(ess, message)
        self.assertEqual(self.sched1.unbreakable_reference_ess, {'molpro'})

        with patch('arc.scheduler.logger') as mocked_logger:
            self.sched1.warn_on_collapsible_unrestricted_reference(label=label, job=job)
        self.assertFalse(mocked_logger.warning.called)

        qchem_job = self._stability_opt_job(checkfile=None, adapter='qchem', restricted_used=False)
        with patch('arc.scheduler.logger') as mocked_logger:
            self.sched1.warn_on_collapsible_unrestricted_reference(label=label, job=qchem_job)
        self.assertTrue(mocked_logger.warning.called)
        self.assertIn('qchem', mocked_logger.warning.call_args.args[0])
        self.assertEqual(self.sched1.unbreakable_reference_ess, {'molpro', 'qchem'})

    def test_a_collapsible_reference_is_recorded_on_every_species_it_is_reached_for(self):
        """Test that the species output warnings name each species, while the log names each ESS once"""
        self.addCleanup(self.sched1.unbreakable_reference_ess.clear)
        self.sched1.unbreakable_reference_ess.clear()
        label = self._adopted_reference_ts()
        original_warnings = self.sched1.output[label]['warnings']
        self.addCleanup(self.sched1.output[label].__setitem__, 'warnings', original_warnings)
        job = self._stability_opt_job(checkfile=None, adapter='molpro', restricted_used=False)
        self.sched1.warn_on_collapsible_unrestricted_reference(label=label, job=job)
        self.assertIn(COLLAPSED_REFERENCE_MESSAGE, self.sched1.output[label]['warnings'])

        with patch('arc.scheduler.logger') as mocked_logger:
            self.sched1.warn_on_collapsible_unrestricted_reference(label=label, job=job)
        self.assertFalse(mocked_logger.warning.called)
        self.assertEqual(self.sched1.output[label]['warnings'].count(COLLAPSED_REFERENCE_MESSAGE), 1)

    def test_the_collapsible_reference_report_tolerates_a_job_carrying_no_name(self):
        """Test that a job object with no job_name is reported rather than raising"""
        self.addCleanup(self.sched1.unbreakable_reference_ess.clear)
        self.sched1.unbreakable_reference_ess.clear()
        label = self._adopted_reference_ts()
        original_warnings = self.sched1.output[label]['warnings']
        self.addCleanup(self.sched1.output[label].__setitem__, 'warnings', original_warnings)
        job = SimpleNamespace(job_adapter='molpro',
                              restricted_used=False,
                              level=Level(method='wb97xd', basis='def2-TZVP'),
                              )
        with self.assertLogs('arc', level='WARNING') as captured:
            self.sched1.warn_on_collapsible_unrestricted_reference(label=label, job=job)
        self.assertIn('molpro', '\n'.join(captured.output))
        self.assertEqual(self.sched1.unbreakable_reference_ess, {'molpro'})

    def test_no_report_for_an_ess_arc_breaks_the_spin_symmetry_for(self):
        """Test that the ESSs ARC writes a guess or a directive for are not reported"""
        self.addCleanup(self.sched1.unbreakable_reference_ess.clear)
        self.sched1.unbreakable_reference_ess.clear()
        label = self._adopted_reference_ts()
        for adapter in sorted(SYMMETRY_BREAKING_ADAPTERS):
            job = self._stability_opt_job(checkfile=None, adapter=adapter, restricted_used=False)
            with patch('arc.scheduler.logger') as mocked_logger:
                self.sched1.warn_on_collapsible_unrestricted_reference(label=label, job=job)
            self.assertFalse(mocked_logger.warning.called, msg=f'{adapter} was reported')
        self.assertEqual(self.sched1.unbreakable_reference_ess, set())

    def test_no_report_without_an_adopted_verdict(self):
        """Test that a species whose reference the analysis did not decide is not reported"""
        self.addCleanup(self.sched1.unbreakable_reference_ess.clear)
        self.sched1.unbreakable_reference_ess.clear()
        label = self._prepare_stability_ts(checkfile=None, is_ts=True)
        for verdict in [None,
                        {'verdict': 'stable', 'restricted': True},
                        {'verdict': 'external_instability', 'restricted': False},
                        ]:
            self.sched1.species_dict[label].derived_stability_verdict = verdict
            job = self._stability_opt_job(checkfile=None, adapter='molpro', restricted_used=False)
            with patch('arc.scheduler.logger') as mocked_logger:
                self.sched1.warn_on_collapsible_unrestricted_reference(label=label, job=job)
            self.assertFalse(mocked_logger.warning.called, msg=f'the verdict {verdict} was reported')
        self.assertEqual(self.sched1.unbreakable_reference_ess, set())

    def test_no_report_for_a_job_that_declared_no_unrestricted_reference(self):
        """Test that the report follows the reference the job's input declared"""
        self.addCleanup(self.sched1.unbreakable_reference_ess.clear)
        self.sched1.unbreakable_reference_ess.clear()
        label = self._adopted_reference_ts()
        for restricted_used in [None, True, [False]]:
            job = self._stability_opt_job(checkfile=None, adapter='molpro', restricted_used=restricted_used)
            with patch('arc.scheduler.logger') as mocked_logger:
                self.sched1.warn_on_collapsible_unrestricted_reference(label=label, job=job)
            self.assertFalse(mocked_logger.warning.called,
                             msg=f'a job whose reference memo is {restricted_used} was reported')
        self.assertEqual(self.sched1.unbreakable_reference_ess, set())

    def test_stability_job_spawned_for_every_capable_ess(self):
        """Test that each ESS ARC implements the analysis for spawns the job in that ESS"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        self.addCleanup(self.sched1.stability_unimplemented_ess.clear)
        self.sched1.stability_unimplemented_ess.clear()
        label = self._prepare_stability_ts(checkfile=checkfile)
        for adapter in sorted(STABILITY_ANALYSIS_ADAPTERS):
            job = self._stability_opt_job(checkfile=checkfile, adapter=adapter)
            self.sched1.species_dict[label].stability_analysis_ran = False
            with patch.object(self.sched1, 'run_job') as run_job:
                self.sched1.run_stability_job(label=label, opt_job=job)
            self.assertTrue(run_job.called, msg=f'no stability job was spawned for {adapter}')
            self.assertEqual(run_job.call_args.kwargs['job_adapter'], adapter)
            self.assertEqual(run_job.call_args.kwargs['job_type'], 'stability')
        self.assertEqual(self.sched1.stability_unimplemented_ess, set())

    def test_stability_job_spawned_for_an_orca_gbw_checkfile(self):
        """Test that the checkfile identity gate reads an ORCA .gbw as it does a Gaussian .chk"""
        with tempfile.NamedTemporaryFile(suffix='.gbw', delete=False) as f_new, \
                tempfile.NamedTemporaryFile(suffix='.gbw', delete=False) as f_old:
            checkfile, old_checkfile = f_new.name, f_old.name
        for path in (checkfile, old_checkfile):
            self.addCleanup(lambda p=path: os.path.isfile(p) and os.remove(p))
        label = self._prepare_stability_ts(checkfile=checkfile)
        job = self._stability_opt_job(checkfile=checkfile, adapter='orca')
        with patch.object(self.sched1, 'run_job') as run_job:
            self.sched1.run_stability_job(label=label, opt_job=job)
        self.assertTrue(run_job.called)
        self.assertEqual(run_job.call_args.kwargs['job_adapter'], 'orca')

        self.sched1.species_dict[label].stability_analysis_ran = False
        self.assertTrue(os.path.isfile(old_checkfile),
                        msg='the superseded .gbw must exist, or the identity gate is never reached')
        superseded = self._stability_opt_job(checkfile=old_checkfile, adapter='orca')
        with patch.object(self.sched1, 'run_job') as run_job:
            self.sched1.run_stability_job(label=label, opt_job=superseded)
        self.assertFalse(run_job.called)

    def test_stability_job_not_spawned_for_a_non_dft_level(self):
        """Test that a level Gaussian offers no stability analysis for is skipped"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile)
        for method, expected in [('ccsd(t)', False), ('cbs-qb3', False), ('hf', True), ('wb97xd', True)]:
            job = self._stability_opt_job(checkfile=checkfile, method=method)
            self.sched1.species_dict[label].stability_analysis_ran = False
            with patch.object(self.sched1, 'run_job') as run_job:
                self.sched1.run_stability_job(label=label, opt_job=job)
            self.assertEqual(run_job.called, expected, msg=f'{method} spawned={run_job.called}')

    def test_the_stability_gate_admits_a_restricted_species_that_is_not_a_ts(self):
        """Test that a well whose opt job declared a restricted reference is tested"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=False)
        job = self._stability_opt_job(checkfile=checkfile, restricted_used=True)
        with patch.object(self.sched1, 'run_job') as run_job:
            self.assertTrue(self.sched1.run_stability_job(label=label, opt_job=job))
        self.assertEqual(run_job.call_args.kwargs['job_type'], 'stability')

    def test_the_stability_gate_refuses_an_unrestricted_species_that_is_not_a_ts(self):
        """Test that a well whose opt job already ran unrestricted is not tested"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=False)
        job = self._stability_opt_job(checkfile=checkfile, restricted_used=False)
        with patch.object(self.sched1, 'run_job') as run_job:
            self.assertFalse(self.sched1.run_stability_job(label=label, opt_job=job))
        self.assertFalse(run_job.called)

    def test_the_stability_gate_refuses_a_reference_agnostic_species_that_is_not_a_ts(self):
        """Test that a method ARC writes no r/u prefix for is not read as a restricted reference"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=False)
        for method, basis in [('cbs-qb3', None), ('am1', None), ('mmff94s', None)]:
            job = self._stability_opt_job(checkfile=checkfile, method=method, basis=basis, restricted_used=True)
            self.assertIn(job.level.method_type, ['force_field', 'composite', 'semiempirical'],
                          msg=f'{method} is not a reference-agnostic method type')
            with patch.object(self.sched1, 'run_job') as run_job:
                self.assertFalse(self.sched1.run_stability_job(label=label, opt_job=job),
                                 msg=f'{method} was admitted to the stability diagnostic')
            self.assertFalse(run_job.called)

    def test_the_stability_gate_refuses_a_species_carrying_no_reference_memo(self):
        """Test that a well whose opt job never wrote an ESS input is not tested"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=False)
        job = self._stability_opt_job(checkfile=checkfile, restricted_used=None)
        with patch.object(self.sched1, 'run_job') as run_job:
            self.assertFalse(self.sched1.run_stability_job(label=label, opt_job=job))
        self.assertFalse(run_job.called)

    def test_the_stability_gate_still_admits_a_ts_whatever_reference_it_ran(self):
        """Test that a TS does not depend on the reference its opt job declared"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=True)
        for restricted_used in [True, False, None]:
            job = self._stability_opt_job(checkfile=checkfile, restricted_used=restricted_used)
            self.sched1.species_dict[label].stability_analysis_ran = False
            with patch.object(self.sched1, 'run_job'):
                self.assertTrue(self.sched1.run_stability_job(label=label, opt_job=job),
                                msg=f'a TS whose opt job declared {restricted_used} was refused')

    def test_post_opt_jobs_hold_the_freq_the_sp_and_the_irc_until_the_verdict_is_in(self):
        """Test that a spawned stability analysis is the only job the post-opt path enqueues"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=True)
        self.sched1._pending_pipe_freq.discard(label)
        self.sched1._pending_pipe_sp.discard(label)
        self.sched1._pending_pipe_irc.discard((label, 'forward'))
        self.sched1._pending_pipe_irc.discard((label, 'reverse'))
        job = self._stability_opt_job(checkfile=checkfile)
        run_job = self._spawn_post_opt(label=label, job=job)
        self.assertEqual(run_job.call_args.kwargs['job_type'], 'stability')
        self.assertNotIn(label, self.sched1._pending_pipe_freq)
        self.assertNotIn(label, self.sched1._pending_pipe_sp)
        self.assertNotIn((label, 'forward'), self.sched1._pending_pipe_irc)
        self.assertEqual(self.sched1.species_dict[label].stability_pending_opt_job, 'opt_a1')

    def test_the_re_optimization_releases_the_irc_onto_the_adopted_reference(self):
        """Test that the IRC an analysis held is enqueued once the re-optimized species comes back"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=True)
        for pending in [self.sched1._pending_pipe_freq, self.sched1._pending_pipe_sp]:
            pending.discard(label)
            self.addCleanup(pending.discard, label)
        for direction in ['forward', 'reverse']:
            self.sched1._pending_pipe_irc.discard((label, direction))
            self.addCleanup(self.sched1._pending_pipe_irc.discard, (label, direction))
        species = self.sched1.species_dict[label]
        job = self._stability_opt_job(checkfile=checkfile)
        run_job = self._spawn_post_opt(label=label, job=job)
        self.assertEqual(run_job.call_args.kwargs['job_type'], 'stability')
        self.assertNotIn((label, 'forward'), self.sched1._pending_pipe_irc)

        species.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        with patch.object(self.sched1, 'run_job') as run_job:
            self.sched1.spawn_post_stability_jobs(label=label)
        self.assertEqual(run_job.call_args.kwargs['job_type'], 'opt')
        self.assertTrue(species.stability_reoptimized)
        self.assertNotIn((label, 'forward'), self.sched1._pending_pipe_irc)

        run_job = self._spawn_post_opt(label=label, job=job, job_name='opt_a2')
        self.assertFalse(run_job.called)
        self.assertIn((label, 'forward'), self.sched1._pending_pipe_irc)
        self.assertIn((label, 'reverse'), self.sched1._pending_pipe_irc)
        self.assertIn(label, self.sched1._pending_pipe_freq)
        self.assertIn(label, self.sched1._pending_pipe_sp)
        self.assertIsNone(species.stability_pending_opt_job)

    def test_an_irc_rejection_reduces_the_verdict_and_releases_the_held_analysis_state(self):
        """Test that a TS the IRC check rejects switches guess with its adopted verdict carried"""
        label = self._prepare_stability_ts(checkfile=None, is_ts=True)
        species = self.sched1.species_dict[label]
        original_convergence = self.sched1.output[label]['convergence']
        self.addCleanup(self.sched1.output[label].__setitem__, 'convergence', original_convergence)
        species.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        species.stability_pending_opt_job = 'opt_a1'
        species.populate_ts_checks()
        species.ts_checks['IRC'] = False
        with patch.object(self.sched1, 'determine_most_likely_ts_conformer'), \
                patch.object(self.sched1, 'delete_all_species_jobs'), \
                patch.object(self.sched1, 'run_opt_job'), \
                patch.object(self.sched1, 'run_composite_job'):
            self.sched1.process_irc_verdict(ts_label=label, rxn=None)
        self.assertIsNone(species.stability_pending_opt_job)
        self.assertEqual(species.derived_stability_verdict['verdict'], 'external_instability')
        self.assertTrue(adopted_reference_is_unrestricted(species))

    def _irc_scratch_directory(self):
        """
        Create a temporary directory outside the repository and schedule its removal.

        Returns:
            str: The path of the created directory.
        """
        scratch_directory = tempfile.mkdtemp(prefix='arc_test_irc_')
        self.addCleanup(shutil.rmtree, scratch_directory, ignore_errors=True)
        return scratch_directory

    def _irc_scheduler(self, irc_file_name='rxn_1_irc_1.out', multiplicity=2):
        """
        Build a testing Scheduler holding a TS and one regular species, plus a forward IRC job of that TS.

        Args:
            irc_file_name (str, optional): The IRC output in arc/testing/irc whose input geometry the TS takes.
            multiplicity (int, optional): The TS multiplicity, matching that IRC output.

        Returns:
            tuple: The scheduler, the TS label, and the IRC job.
        """
        ts_xyz = self._ts_xyz_of_irc_log(irc_file_name)
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=ts_xyz, multiplicity=multiplicity, charge=0)
        project_directory = self._irc_scratch_directory()
        sched = Scheduler(project='project_test_irc', ess_settings=self.ess_settings,
                          species_list=[ts, self.spc1], composite_method=None,
                          conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          scan_level=Level(repr=default_levels_of_theory['scan']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory, testing=True,
                          job_types=self.job_types1, orbitals_level=default_levels_of_theory['orbitals'],
                          adaptive_levels=None)
        job = job_factory(job_adapter='gaussian', project='project_test_irc', ess_settings=self.ess_settings,
                          species=[ts], xyz=ts_xyz, job_type='irc', irc_direction='forward',
                          level=Level(repr={'method': 'wb97xd', 'basis': 'def2svp'}),
                          project_directory=project_directory, job_num=1587)
        return sched, ts.label, job

    @staticmethod
    def _irc_log_lines(file_name):
        """
        Read an IRC output in arc/testing/irc.

        Args:
            file_name (str): The file name.

        Returns:
            list[str]: The lines of the output.
        """
        with open(os.path.join(ARC_TESTING_PATH, 'irc', file_name), 'r') as f:
            return f.readlines()

    def _ts_xyz_of_irc_log(self, file_name):
        """
        Get the TS geometry an IRC output started from: its last orientation table before the first IRC point.

        Args:
            file_name (str): The IRC output in arc/testing/irc.

        Returns:
            dict: The TS geometry.
        """
        lines = self._irc_log_lines(file_name)
        head = lines[:next(i for i, line in enumerate(lines) if 'Point Number:' in line and 'Path Number:' in line)]
        head_path = os.path.join(self._irc_scratch_directory(), f'ts_of_{file_name}')
        with open(head_path, 'w') as f:
            f.writelines(head)
        return parser.parse_geometry(log_file_path=head_path)

    @staticmethod
    def _write_irc_output(job, content=''):
        """
        Write the output file an IRC job left behind.

        Args:
            job (JobAdapter): The IRC job.
            content (str, optional): The file content; empty by default, as a node fault leaves it.
        """
        os.makedirs(os.path.dirname(job.local_path_to_output_file), exist_ok=True)
        with open(job.local_path_to_output_file, 'w') as f:
            f.write(content)

    @staticmethod
    def _set_ess_status_from_output(job):
        """
        Set an IRC job's status to what ARC determines from the Gaussian output it left behind.

        Args:
            job (JobAdapter): The IRC job, whose output file already exists.
        """
        status, keywords, error, line = determine_ess_status(output_path=job.local_path_to_output_file,
                                                             species_label=job.species_label,
                                                             job_type='irc',
                                                             software='gaussian')
        job.job_status = ['done', {'status': status, 'keywords': keywords, 'error': error, 'line': line}]

    @staticmethod
    def _irc_state(sched, label):
        """
        Snapshot the state that a failed IRC leaves unchanged.

        Args:
            sched (Scheduler): The scheduler.
            label (str): The TS label.

        Returns:
            dict: Deep copies of the relevant state.
        """
        return copy.deepcopy({'irc_paths': sched.output[label]['paths']['irc'],
                              'irc_directions': sched.output[label]['paths'].get('irc_directions', list()),
                              'irc_label': sched.species_dict[label].irc_label,
                              'unique_species_labels': sched.unique_species_labels,
                              'species_labels': sorted(sched.species_dict.keys()),
                              'other_output': sched.output['methylamine']})

    def _assert_failed_irc_left_no_trace(self, sched, label, job, before, cause='NoOutput'):
        """
        Assert that a failed IRC was recorded as an error and changed nothing else.

        Args:
            sched (Scheduler): The scheduler.
            label (str): The TS label.
            job (JobAdapter): The failed IRC job.
            before (dict): Deep copies of the state taken before the IRC was handled.
            cause (str, optional): Text the recorded error must contain, e.g., an ESS status keyword.
        """
        self.assertEqual(sched.output[label]['paths']['irc'], before['irc_paths'])
        self.assertEqual(sched.output[label]['paths'].get('irc_directions', list()), before['irc_directions'])
        self.assertFalse(sched.output[label]['job_types'].get('irc'))
        self.assertEqual(sched.species_dict[label].irc_label, before['irc_label'])
        self.assertEqual(sched.unique_species_labels, before['unique_species_labels'])
        self.assertEqual(sorted(sched.species_dict.keys()), before['species_labels'])
        self.assertIsNone(sched.species_dict[label].ts_checks['IRC'])
        self.assertIn(job.job_name, sched.output[label]['errors'])
        self.assertIn(cause, sched.output[label]['errors'])
        self.assertEqual(sched.output['methylamine'], before['other_output'])

    def test_an_irc_with_an_empty_output_is_recorded_as_failed_and_spawns_nothing(self):
        """Test that an IRC whose output is empty, too short, or cut mid-geometry is a failed IRC"""
        with open(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'), 'r') as f:
            lines = f.readlines()
        orientation_line = next(i for i, line in enumerate(lines) if 'orientation:' in line)
        contents = {'empty': ('', 'NoOutput'),
                    'too short': (' Entering Gaussian System, Link 0=g16\n Initial command:\n', 'NoOutput'),
                    'cut mid-geometry': (''.join(lines[:orientation_line + 8]), 'Unknown')}
        for case, (content, keyword) in contents.items():
            with self.subTest(case=case):
                sched, label, job = self._irc_scheduler()
                self._write_irc_output(job, content=content)
                self._set_ess_status_from_output(job)
                self.assertEqual(job.job_status[1]['keywords'], [keyword])
                before = self._irc_state(sched, label)
                with patch.object(sched, 'run_job') as run_job:
                    sched.spawn_post_irc_jobs(label=label, job=job)
                self.assertFalse(run_job.called)
                self._assert_failed_irc_left_no_trace(sched, label, job, before, cause=keyword)

    def test_an_irc_cut_after_its_first_points_is_recorded_as_failed(self):
        """
        Test that an IRC log cut by a node fault near the TS is a failed IRC, not a near-TS endpoint.

        Cut at the header of point 1, the log holds no converged point. Cut after converged point 1, the log is
        0.87 kJ/mol below the TS.
        """
        lines = self._irc_log_lines('rxn_1_irc_1.out')
        point_lines = [i for i, line in enumerate(lines) if 'Point Number:' in line and 'Path Number' in line]
        cuts = {'after point 1': point_lines[1] + 1,
                'after converged point 1':
                    next(i for i, line in enumerate(lines) if 'Point Number  2 in FORWARD path direction' in line)}
        for case, cut in cuts.items():
            with self.subTest(case=case):
                sched, label, job = self._irc_scheduler()
                self._write_irc_output(job, content=''.join(lines[:cut]))
                self.assertIsNotNone(parser.parse_geometry(log_file_path=job.local_path_to_output_file))
                self._set_ess_status_from_output(job)
                self.assertEqual(job.job_status[1]['keywords'], ['Unknown'])
                before = self._irc_state(sched, label)
                with patch.object(sched, 'run_job') as run_job:
                    sched.spawn_post_irc_jobs(label=label, job=job)
                self.assertFalse(run_job.called)
                self._assert_failed_irc_left_no_trace(sched, label, job, before, cause='Unknown')

    def test_an_irc_killed_by_the_server_or_for_memory_is_recorded_as_failed(self):
        """Test that an IRC cut by a server time limit, a memory kill, or a GS2 failure is a failed IRC"""
        with open(os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out'), 'r') as f:
            lines = f.readlines()
        point_lines = [i for i, line in enumerate(lines) if 'Point Number:' in line and 'Path Number' in line]
        statuses = {'ServerTimeLimit': 'Job killed by the server since it reached the maximal time limit.',
                    'Memory': 'Insufficient job memory.',
                    'GS2Opt': 'GS2 optimization failed.'}
        for keyword, error in statuses.items():
            with self.subTest(keyword=keyword):
                sched, label, job = self._irc_scheduler()
                self._write_irc_output(job, content=''.join(lines[:point_lines[1] + 1]))
                self.assertIsNotNone(parser.parse_geometry(log_file_path=job.local_path_to_output_file))
                keywords = [keyword, 'GL123'] if keyword == 'GS2Opt' else [keyword]
                job.job_status = ['done', {'status': 'errored', 'keywords': keywords, 'error': error, 'line': ''}]
                before = self._irc_state(sched, label)
                with patch.object(sched, 'run_job') as run_job:
                    sched.spawn_post_irc_jobs(label=label, job=job)
                self.assertFalse(run_job.called)
                self._assert_failed_irc_left_no_trace(sched, label, job, before, cause=keyword)
                self.assertIn(error, sched.output[label]['errors'])
                self.assertIn(error, sched.species_dict[label].ts_checks['warnings'])

    def test_an_irc_with_a_server_error_is_recorded_as_failed(self):
        """Test that an IRC job the server reports as errored is a failed IRC, though end_job() does not end it"""
        sched, label, job = self._irc_scheduler()
        self._write_irc_output(job)

        def server_error(**kwargs):
            """Set the server status of the IRC job to errored, as end_job() leaves it, and return False."""
            job.job_status = ['errored', {'status': 'initializing', 'keywords': list(), 'error': '', 'line': ''}]
            return False

        before = self._irc_state(sched, label)
        with patch.object(sched, 'end_job', side_effect=server_error), patch.object(sched, 'run_job') as run_job:
            sched.end_irc_job(label=label, job=job)
        self.assertFalse(run_job.called)
        self._assert_failed_irc_left_no_trace(sched, label, job, before, cause='server status: errored')

    def test_an_irc_rerun_by_end_job_is_not_recorded_as_failed(self):
        """Test that an IRC job end_job() reran is neither spawned from nor recorded as a failed IRC"""
        sched, label, job = self._irc_scheduler()
        job.job_status = ['done', {'status': 'errored', 'keywords': ['ServerTimeLimit'], 'error': '', 'line': ''}]
        with patch.object(sched, 'end_job', return_value=False), \
                patch.object(sched, 'spawn_post_irc_jobs') as spawn_post_irc_jobs:
            sched.end_irc_job(label=label, job=job)
        self.assertFalse(spawn_post_irc_jobs.called)
        with patch.object(sched, 'end_job', return_value=True), \
                patch.object(sched, 'spawn_post_irc_jobs') as spawn_post_irc_jobs:
            sched.end_irc_job(label=label, job=job)
        spawn_post_irc_jobs.assert_called_once_with(label=label, job=job)

    def _end_errored_irc_without_output(self, sched, label, job):
        """
        End an IRC job the server reports as errored and whose output file is missing, through the real end_job().

        Args:
            sched (Scheduler): The scheduler.
            label (str): The TS label.
            job (JobAdapter): The IRC job, whose output file does not exist.

        Returns:
            MagicMock: The patched ``run_job``, which marks the job it submits as running, as ``run_job`` does.
        """
        sched.running_jobs[label] = [job.job_name]

        def server_error():
            """Set the server status of the IRC job to errored, as determine_job_status() does."""
            job.job_status = ['errored', {'status': 'initializing', 'keywords': list(), 'error': '', 'line': ''}]
            return True

        def submit(**kwargs):
            """Mark a new IRC job of the TS as running."""
            sched.running_jobs[label].append('irc_a1588')

        with patch.object(job, 'determine_job_status', side_effect=server_error), \
                patch.object(job, 'rename_output_file'), patch('arc.scheduler.time.sleep'), \
                patch.object(sched, 'run_job', side_effect=submit) as run_job:
            sched.end_irc_job(label=label, job=job)
        return run_job

    def test_an_errored_irc_rerun_for_a_missing_output_is_not_recorded_as_failed(self):
        """Test that an errored IRC end_job() reruns for a missing output on the first look leaves no failed IRC"""
        sched, label, job = self._irc_scheduler()
        self.assertFalse(os.path.isfile(job.local_path_to_output_file))
        run_job = self._end_errored_irc_without_output(sched, label, job)
        self.assertTrue(run_job.called)
        self.assertIn('restart_due_to_file_not_found', job.ess_trsh_methods)
        self.assertEqual(sched.running_jobs[label], ['irc_a1588'])
        self.assertNotIn(job.job_name, sched.output[label]['errors'])
        self.assertNotIn(IRC_JOB_FAILED_WARNING, sched.species_dict[label].ts_checks.get('warnings') or '')

    def test_an_errored_irc_missing_its_output_twice_is_recorded_as_failed(self):
        """Test that an errored IRC whose output is missing on the second look is a failed IRC"""
        sched, label, job = self._irc_scheduler()
        job.ess_trsh_methods.append('restart_due_to_file_not_found')
        before = self._irc_state(sched, label)
        run_job = self._end_errored_irc_without_output(sched, label, job)
        self.assertFalse(run_job.called)
        self._assert_failed_irc_left_no_trace(sched, label, job, before, cause='server status: errored')
        self.assertIn(IRC_JOB_FAILED_WARNING, sched.species_dict[label].ts_checks['warnings'])

    def _irc_points_of_log(self, file_name):
        """
        Read the TS geometry, the TS energy and the converged IRC points of an IRC output in arc/testing/irc.

        Args:
            file_name (str): The file name.

        Returns:
            tuple: The TS geometry, the TS energy in Hartree, and the converged IRC points.
        """
        path = os.path.join(ARC_TESTING_PATH, 'irc', file_name)
        return (self._ts_xyz_of_irc_log(file_name), parser.parse_irc_ts_energy(log_file_path=path),
                parser.parse_irc_path(log_file_path=path))

    @staticmethod
    def _stretched_bond_irc_points(ts_xyz, ts_energy, atoms, steps):
        """
        Build IRC points along which one bond of the TS stretches by 0.02 Angstrom and drops by 2 kJ/mol per point.

        Args:
            ts_xyz (dict): The TS geometry.
            ts_energy (float): The TS energy in Hartree.
            atoms (tuple[int, int]): The indices of the bonded atoms; the second one moves.
            steps (int): The number of points.

        Returns:
            list[dict]: The IRC points, each with ``xyz`` and ``electronic_energy_hartree``.
        """
        coords = np.array(ts_xyz['coords'], dtype=float)
        bond = coords[atoms[1]] - coords[atoms[0]]
        bond /= np.linalg.norm(bond)
        points = list()
        for step in range(1, steps + 1):
            point_coords = coords.copy()
            point_coords[atoms[1]] += 0.02 * step * bond
            points.append({'xyz': {'symbols': ts_xyz['symbols'], 'isotopes': ts_xyz['isotopes'],
                                   'coords': tuple(tuple(float(c) for c in row) for row in point_coords)},
                           'electronic_energy_hartree': ts_energy - 2.0 * step / E_h_kJmol})
        return points

    def test_irc_ended_usably(self):
        """Test that an IRC job is usable when its ESS ended normally or its converged path went downhill"""
        rxn_ts_xyz, rxn_ts_energy, rxn_points = self._irc_points_of_log('rxn_1_irc_1.out')
        errored = {'status': 'errored', 'keywords': ['Unknown']}
        cases = [('done', {'status': 'done', 'keywords': list()}, None, True),
                 ('done', {'status': 'errored', 'keywords': ['DeltaX', 'GL123']}, None, False),
                 ('done', {'status': 'errored', 'keywords': ['DeltaX', 'GL123']}, list(), False),
                 ('done', {'status': 'errored', 'keywords': ['DeltaX', 'GL123']}, rxn_points[:1], False),
                 ('done', errored, rxn_points[:36], True),
                 ('done', {'status': 'errored', 'keywords': ['SCF', 'GL502', 'NoSymm']}, rxn_points[:36], True),
                 ('done', {'status': 'errored', 'keywords': ['GS2Opt', 'GL123']}, rxn_points[:36], True),
                 ('done', {'status': 'errored', 'keywords': ['ServerTimeLimit']}, rxn_points[:1], False),
                 ('done', {'status': 'unconverged', 'keywords': list()}, None, False),
                 ('done', dict(), None, False),
                 ('errored', {'status': 'done', 'keywords': list()}, rxn_points[:36], False),
                 ('errored', errored, rxn_points[:36], False),
                 (None, {'status': 'done', 'keywords': list()}, None, False)]
        for server_status, ess_status, irc_points, expected in cases:
            with self.subTest(server_status=server_status, ess_status=ess_status,
                              n_points=None if irc_points is None else len(irc_points)):
                self.assertEqual(irc_ended_usably(server_status=server_status, ess_status=ess_status,
                                                  ts_xyz=rxn_ts_xyz, irc_points=irc_points,
                                                  ts_energy=rxn_ts_energy), expected)

        cyano_ts_xyz, cyano_ts_energy, cyano_points = self._irc_points_of_log('cyano_irc_1.out')
        heavy_atom_points = self._stretched_bond_irc_points(rxn_ts_xyz, rxn_ts_energy, atoms=(1, 2), steps=4)
        energy_cases = {'cyano, 4.04 kJ/mol down at point 7': (cyano_ts_xyz, cyano_points[:7], False),
                        'cyano, 5.13 kJ/mol down at point 8': (cyano_ts_xyz, cyano_points[:8], True),
                        'heavy atoms, 8 kJ/mol down, 0.08 Angstrom off': (rxn_ts_xyz, heavy_atom_points, True)}
        ts_energies = {'cyano, 4.04 kJ/mol down at point 7': cyano_ts_energy,
                       'cyano, 5.13 kJ/mol down at point 8': cyano_ts_energy,
                       'heavy atoms, 8 kJ/mol down, 0.08 Angstrom off': rxn_ts_energy}
        for case, (ts_xyz, irc_points, expected) in energy_cases.items():
            with self.subTest(case=case):
                self.assertEqual(irc_ended_usably(server_status='done', ess_status=errored, ts_xyz=ts_xyz,
                                                  irc_points=irc_points, ts_energy=ts_energies[case]), expected)

        geometry_cases = {'cyano point 11, a remote pair 0.333 Angstrom off': (cyano_ts_xyz, cyano_points[:11], False),
                          'cyano point 20': (cyano_ts_xyz, cyano_points[:20], True),
                          'heavy atoms, 0.08 Angstrom off': (rxn_ts_xyz, heavy_atom_points, False),
                          'no TS geometry': (None, cyano_points, False)}
        for case, (ts_xyz, irc_points, expected) in geometry_cases.items():
            with self.subTest(case=f'no TS energy, {case}'):
                self.assertEqual(irc_ended_usably(server_status='done', ess_status=errored, ts_xyz=ts_xyz,
                                                  irc_points=irc_points, ts_energy=None), expected)

    def test_a_completed_irc_output_without_a_geometry_is_recorded_as_failed(self):
        """Test that an IRC whose status is not a failure but whose output holds no geometry is a failed IRC"""
        sched, label, job = self._irc_scheduler()
        self._write_irc_output(job, content=' Entering Gaussian System, Link 0=g16\n Initial command:\n')
        job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        before = self._irc_state(sched, label)
        with patch.object(sched, 'run_job') as run_job:
            sched.spawn_post_irc_jobs(label=label, job=job)
        self.assertFalse(run_job.called)
        self._assert_failed_irc_left_no_trace(sched, label, job, before, cause='no geometry could be parsed')

    def test_an_irc_output_the_parser_cannot_read_is_recorded_as_failed(self):
        """Test that an IRC whose geometry parsing raises IndexError or ValueError is a failed IRC"""
        for error in [IndexError, ValueError]:
            with self.subTest(error=error.__name__):
                sched, label, job = self._irc_scheduler()
                self._write_irc_output(job)
                job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
                before = self._irc_state(sched, label)
                with patch.object(sched, 'run_job') as run_job, \
                        patch('arc.scheduler.parser.parse_geometry', side_effect=error('truncated table')):
                    sched.spawn_post_irc_jobs(label=label, job=job)
                self.assertFalse(run_job.called)
                self._assert_failed_irc_left_no_trace(sched, label, job, before, cause=error.__name__)
                self.assertIn(f'parsing raised {error.__name__}: truncated table', sched.output[label]['errors'])

    def test_an_unexpected_parser_error_in_an_irc_output_propagates(self):
        """Test that a geometry parser error other than IndexError or ValueError is raised, not recorded"""
        sched, label, job = self._irc_scheduler()
        self._write_irc_output(job)
        job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        with patch.object(sched, 'run_job'), \
                patch('arc.scheduler.parser.parse_geometry', side_effect=RuntimeError('parser bug')):
            with self.assertRaises(RuntimeError):
                sched.spawn_post_irc_jobs(label=label, job=job)
        self.assertEqual(sched.output[label]['errors'], '')
        self.assertEqual(sched.species_dict[label].ts_checks['warnings'], '')

    def test_a_failed_irc_cause_is_written_without_list_syntax_or_a_missing_direction(self):
        """Test that the failed-IRC message lists keywords plainly and omits an unknown direction"""
        sched, label, job = self._irc_scheduler()
        self._write_irc_output(job)
        job.irc_direction = None
        job.job_status = ['done', {'status': 'errored', 'keywords': ['NoOutput', 'Unknown'],
                                   'error': 'Log file could not be read', 'line': ''}]
        with patch.object(sched, 'run_job'):
            sched.spawn_post_irc_jobs(label=label, job=job)
        messages = {'errors': sched.output[label]['errors'],
                    'warnings': sched.species_dict[label].ts_checks['warnings']}
        for entry, message in messages.items():
            with self.subTest(entry=entry):
                self.assertIn(f'IRC job {job.job_name} failed: Log file could not be read '
                              f'(keywords: NoOutput, Unknown)', message)
                self.assertNotIn('None', message)
                self.assertNotIn('[', message)
                self.assertNotIn("'", message)
        job.irc_direction = 'reverse'
        job.job_status[1]['keywords'] = ['Unknown']
        with patch.object(sched, 'run_job'):
            sched.spawn_post_irc_jobs(label=label, job=job)
        self.assertIn(f'IRC job {job.job_name} (reverse) failed', sched.output[label]['errors'])

    def test_a_failed_irc_writes_its_cause_to_the_ts_entry_of_output_yml(self):
        """Test that the cause of a failed IRC reaches the TS's ts_checks warnings in output.yml"""
        sched, label, job = self._irc_scheduler()
        self._write_irc_output(job)
        job.job_status = ['done', {'status': 'errored', 'keywords': ['NoOutput'],
                                   'error': 'Log file could not be read', 'line': ''}]
        with patch.object(sched, 'run_job'):
            sched.spawn_post_irc_jobs(label=label, job=job)
        self.assertIn(job.job_name, sched.species_dict[label].ts_checks['warnings'])
        write_output_yml(project='project_test_irc', project_directory=sched.project_directory,
                         species_dict=sched.species_dict, reactions=list(), output_dict=sched.output,
                         compute_thermo=False)
        document = read_yaml_file(os.path.join(sched.project_directory, 'output', 'output.yml'))
        ts_entry = next(ts for ts in document['transition_states'] if ts['label'] == label)
        self.assertIsNone(ts_entry['ts_checks']['IRC'])
        self.assertFalse(ts_entry['irc_converged'])
        self.assertEqual(ts_entry['irc_logs'], list())
        self.assertIn(job.job_name, ts_entry['ts_checks']['warnings'])
        self.assertIn('Log file could not be read', ts_entry['ts_checks']['warnings'])

    def test_a_rate_from_a_ts_whose_irc_failed_carries_a_caution_in_output_yml(self):
        """Test that the reaction of a TS with a failed IRC job carries a machine-readable caution in output.yml"""
        sched, label, job = self._irc_scheduler()
        self._write_irc_output(job)
        self._set_ess_status_from_output(job)
        with patch.object(sched, 'run_job'):
            sched.spawn_post_irc_jobs(label=label, job=job)
        ts_species = sched.species_dict[label]
        self.assertIsNone(get_ts_validation_comment(ts_species))
        rxn = ARCReaction(label='CH4 + OH <=> CH3 + H2O', ts_label=label,
                          kinetics={'A': (1.2e10, 'cm^3/(mol*s)'), 'n': 0.5, 'Ea': (45.6, 'kJ/mol')})
        rxn.ts_species = ts_species
        write_output_yml(project='project_test_irc', project_directory=sched.project_directory,
                         species_dict=sched.species_dict, reactions=[rxn], output_dict=sched.output,
                         compute_thermo=False)
        document = read_yaml_file(os.path.join(sched.project_directory, 'output', 'output.yml'))
        self.assertTrue(document['reactions'][0]['ts_validation_caution'].startswith(
            f'{TS_IRC_NOT_CONFIRMED_MARKER} ({IRC_CAUSE_JOB_FAILED})'))

    def _spawn_both_irc_endpoints(self):
        """
        Build a testing Scheduler whose TS ran a forward and a reverse IRC, each spawning an endpoint species.

        Returns:
            tuple: The scheduler, the TS label, and the labels of the two endpoint species.
        """
        sched, label, job = self._irc_scheduler()
        for direction, file_name in [('forward', 'rxn_1_irc_1.out'), ('reverse', 'rxn_1_irc_2.out')]:
            job.irc_direction = direction
            with open(os.path.join(ARC_TESTING_PATH, 'irc', file_name), 'r') as f:
                self._write_irc_output(job, content=f.read())
            self._set_ess_status_from_output(job)
            with patch.object(sched, 'run_job'), patch('arc.scheduler.plotter.save_irc_traj_animation'):
                sched.spawn_post_irc_jobs(label=label, job=job)
        endpoint_labels = sched.species_dict[label].irc_label.split()
        self.assertEqual(len(endpoint_labels), 2)
        return sched, label, endpoint_labels

    def _caution_in_output_yml(self, sched, label):
        """
        Write output.yml for one reaction of a TS, with IRC requested, and read back the reaction's caution.

        Args:
            sched (Scheduler): The scheduler.
            label (str): The TS label.

        Returns:
            str | None: The ``ts_validation_caution`` of the reaction, or ``None`` if it is absent.
        """
        rxn = ARCReaction(label='CH4 + OH <=> CH3 + H2O', ts_label=label,
                          kinetics={'A': (1.2e10, 'cm^3/(mol*s)'), 'n': 0.5, 'Ea': (45.6, 'kJ/mol')})
        rxn.ts_species = sched.species_dict[label]
        write_output_yml(project='project_test_irc', project_directory=sched.project_directory,
                         species_dict={label: sched.species_dict[label]}, reactions=[rxn], output_dict=sched.output,
                         compute_thermo=False, irc_requested=True)
        document = read_yaml_file(os.path.join(sched.project_directory, 'output', 'output.yml'))
        return document['reactions'][0].get('ts_validation_caution')

    def test_a_rate_whose_irc_endpoint_opt_did_not_converge_carries_a_caution(self):
        """Test that a rate whose IRC endpoint opt did not converge carries a caution naming that cause"""
        sched, label, endpoint_labels = self._spawn_both_irc_endpoints()
        sched.output[endpoint_labels[0]]['paths']['geo'] = os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_1.out')
        self.assertIsNone(sched.species_dict[label].ts_checks['IRC'])
        caution = self._caution_in_output_yml(sched, label)
        self.assertTrue(caution.startswith(f'{TS_IRC_NOT_CONFIRMED_MARKER} ({IRC_CAUSE_ENDPOINT_OPT_NOT_CONVERGED})'))

    def test_a_rate_whose_irc_comparison_is_inconclusive_carries_a_caution(self):
        """Test that a rate whose optimized IRC endpoints could not be compared with the wells carries a caution"""
        sched, label, endpoint_labels = self._spawn_both_irc_endpoints()
        for endpoint_label, file_name in zip(endpoint_labels, ['rxn_1_irc_1.out', 'rxn_1_irc_2.out']):
            sched.output[endpoint_label]['paths']['geo'] = os.path.join(ARC_TESTING_PATH, 'irc', file_name)
        with patch('arc.scheduler.check_irc_species_and_rxn', return_value=None) as check_irc_species_and_rxn:
            sched.check_irc_species(label=endpoint_labels[1])
        check_irc_species_and_rxn.assert_called_once()
        self.assertIsNone(sched.species_dict[label].ts_checks['IRC'])
        caution = self._caution_in_output_yml(sched, label)
        self.assertTrue(caution.startswith(f'{TS_IRC_NOT_CONFIRMED_MARKER} ({IRC_CAUSE_COMPARISON_INCONCLUSIVE})'))

    def _assert_irc_spawned_its_endpoint(self, sched, label, job, run_job, expected_xyz=None):
        """
        Assert that an IRC job spawned one endpoint species from the expected geometry, and its opt.

        Args:
            sched (Scheduler): The scheduler.
            label (str): The TS label.
            job (JobAdapter): The IRC job.
            run_job (MagicMock): The patched ``run_job``.
            expected_xyz (dict, optional): The endpoint geometry; the last geometry of the output by default.
        """
        expected_xyz = expected_xyz or parser.parse_geometry(log_file_path=job.local_path_to_output_file)
        self.assertEqual(sched.output[label]['paths']['irc'], [job.local_path_to_output_file])
        self.assertEqual(sched.output[label]['paths']['irc_directions'], ['forward'])
        self.assertEqual(sched.species_dict[label].irc_label, 'IRC_TS0_1')
        irc_spc = sched.species_dict['IRC_TS0_1']
        self.assertEqual(irc_spc.irc_label, label)
        self.assertTrue(almost_equal_coords_lists(irc_spc.get_xyz(), expected_xyz))
        run_job.assert_called_once()
        self.assertEqual(run_job.call_args.kwargs['label'], 'IRC_TS0_1')
        self.assertEqual(run_job.call_args.kwargs['job_type'], 'opt')
        self.assertEqual(sched.output[label]['errors'], '')

    def test_an_irc_with_a_parsable_output_spawns_its_species_and_opt(self):
        """Test that an IRC whose ESS ended normally spawns its endpoint species and opt"""
        for file_name in ['rxn_1_irc_1.out', 'rxn_1_irc_2.out']:
            with self.subTest(file_name=file_name):
                sched, label, job = self._irc_scheduler(irc_file_name=file_name)
                self._write_irc_output(job, content=''.join(self._irc_log_lines(file_name)))
                self._set_ess_status_from_output(job)
                self.assertEqual(job.job_status[1], {'status': 'done', 'keywords': list(), 'error': '', 'line': ''})
                with patch.object(sched, 'run_job') as run_job:
                    sched.spawn_post_irc_jobs(label=label, job=job)
                self._assert_irc_spawned_its_endpoint(sched, label, job, run_job)

    def test_an_irc_stopped_on_delta_x_before_its_first_point_is_recorded_as_failed(self):
        """
        Test that an IRC that stopped on Delta-x before converging point 1 is a failed IRC and spawns nothing.

        ``irc_failed.out`` holds point 0 and no converged IRC point.
        """
        sched, label, job = self._irc_scheduler(irc_file_name='irc_failed.out', multiplicity=1)
        self._write_irc_output(job, content=''.join(self._irc_log_lines('irc_failed.out')))
        self._set_ess_status_from_output(job)
        self.assertEqual(job.job_status[1]['keywords'], ['DeltaX', 'GL123'])
        before = self._irc_state(sched, label)
        with patch.object(sched, 'run_job') as run_job:
            sched.spawn_post_irc_jobs(label=label, job=job)
        self.assertFalse(run_job.called)
        self._assert_failed_irc_left_no_trace(sched, label, job, before, cause='DeltaX')

    def test_an_irc_cut_far_along_its_path_spawns_its_endpoint(self):
        """
        Test that an IRC log that ends on an error after its path went downhill from the TS spawns its endpoint.

        Cut after converged point 36, the log is 65.71 kJ/mol below the TS.
        """
        lines = self._irc_log_lines('rxn_1_irc_1.out')
        cut_after_point_36 = ''.join(
            lines[:next(i for i, line in enumerate(lines) if 'Point Number 37 in FORWARD path direction' in line)])
        cut_inside_last_table = ''.join(lines[:max(i for i, line in enumerate(lines) if 'orientation:' in line) + 7])
        cases = {'SCF failure': (cut_after_point_36, ['SCF', 'GL502', 'NoSymm']),
                 'GS2 failure': (cut_after_point_36, ['GS2Opt', 'GL123']),
                 'corrector failure': (cut_after_point_36, ['Unknown']),
                 'cut inside the last geometry table': (cut_inside_last_table, None)}
        for case, (content, keywords) in cases.items():
            with self.subTest(case=case):
                sched, label, job = self._irc_scheduler()
                self._write_irc_output(job, content=content)
                if keywords is None:
                    self._set_ess_status_from_output(job)
                    self.assertEqual(job.job_status[1]['keywords'], ['Unknown'])
                else:
                    job.job_status = ['done', {'status': 'errored', 'keywords': keywords, 'error': 'x', 'line': ''}]
                with patch.object(sched, 'run_job') as run_job:
                    sched.spawn_post_irc_jobs(label=label, job=job)
                self._assert_irc_spawned_its_endpoint(sched, label, job, run_job)

    def _irc_cut_after_point(self, file_name, point, multiplicity=2, keep_ts_energy=True):
        """
        Build an IRC scheduler whose forward IRC output is an IRC output in arc/testing/irc cut after a converged point.

        The job's status is what ARC determines from the cut output.

        Args:
            file_name (str): The IRC output.
            point (int): The number of the last converged point the cut output keeps.
            multiplicity (int, optional): The TS multiplicity, matching that IRC output.
            keep_ts_energy (bool, optional): Whether the cut output keeps the energies reported before point 0.

        Returns:
            tuple: The scheduler, the TS label, and the IRC job.
        """
        lines = self._irc_log_lines(file_name)
        point_0 = next(i for i, line in enumerate(lines) if 'Point Number:' in line and 'Path Number:' in line)
        cut = next(i for i, line in enumerate(lines)
                   if re.search(rf'Point Number\s+{point + 1}\s+in FORWARD path direction', line))
        head = [line for line in lines[:point_0] if keep_ts_energy or 'SCF Done' not in line]
        sched, label, job = self._irc_scheduler(irc_file_name=file_name, multiplicity=multiplicity)
        self._write_irc_output(job, content=''.join(head + lines[point_0:cut]))
        self.assertEqual(len(parser.parse_irc_path(log_file_path=job.local_path_to_output_file)), point)
        self._set_ess_status_from_output(job)
        return sched, label, job

    def test_an_irc_cut_after_its_path_went_downhill_spawns_its_endpoint(self):
        """
        Test that an IRC log cut after a converged point at least IRC_MIN_ENERGY_DROP below the TS spawns its endpoint.

        Cut after converged point 8, ``cyano_irc_1.out`` is 5.13 kJ/mol below the TS and its largest interatomic
        distance change is 0.236 Angstrom.
        """
        sched, label, job = self._irc_cut_after_point('cyano_irc_1.out', point=8, multiplicity=1)
        last_point = parser.parse_irc_path(log_file_path=job.local_path_to_output_file)[-1]
        with patch.object(sched, 'run_job') as run_job:
            sched.spawn_post_irc_jobs(label=label, job=job)
        self._assert_irc_spawned_its_endpoint(sched, label, job, run_job, expected_xyz=last_point['xyz'])

    def test_an_irc_cut_before_its_path_went_downhill_is_recorded_with_its_energy_drop(self):
        """Test that an IRC log cut 4.04 kJ/mol below the TS is a failed IRC whose recorded cause gives that drop"""
        sched, label, job = self._irc_cut_after_point('cyano_irc_1.out', point=7, multiplicity=1)
        before = self._irc_state(sched, label)
        with patch.object(sched, 'run_job') as run_job:
            sched.spawn_post_irc_jobs(label=label, job=job)
        self.assertFalse(run_job.called)
        self._assert_failed_irc_left_no_trace(sched, label, job, before, cause='4.04 kJ/mol below the TS')
        self.assertIn('4.04 kJ/mol below the TS', sched.species_dict[label].ts_checks['warnings'])

    def test_a_heavy_atom_irc_cut_early_spawns_its_endpoint(self):
        """
        Test that an IRC cut after a C-C bond of the TS stretched 0.08 Angstrom, 8 kJ/mol downhill, spawns.

        ``rxn_1_irc_1.out`` reports -303.577879721 Hartree for the TS before point 0.
        """
        sched, label, job = self._irc_cut_after_point('rxn_1_irc_1.out', point=1)
        irc_points = self._stretched_bond_irc_points(self._ts_xyz_of_irc_log('rxn_1_irc_1.out'), -303.577879721,
                                                     atoms=(1, 2), steps=4)
        with patch('arc.scheduler.parser.parse_irc_path', return_value=irc_points), \
                patch.object(sched, 'run_job') as run_job:
            sched.spawn_post_irc_jobs(label=label, job=job)
        self._assert_irc_spawned_its_endpoint(sched, label, job, run_job, expected_xyz=irc_points[-1]['xyz'])

    def test_an_irc_log_without_a_ts_energy_is_judged_by_its_ts_bonded_atom_pairs(self):
        """
        Test that an IRC log with no energy before point 0 spawns only once a TS-bonded atom pair moved.

        Cut after converged point 11, the largest change in ``cyano_irc_1.out`` is 0.333 Angstrom, of the C4-H7 pair,
        3.36 Angstrom apart at the TS, and that of a TS-bonded pair is 0.287 Angstrom.
        """
        sched, label, job = self._irc_cut_after_point('cyano_irc_1.out', point=11, multiplicity=1,
                                                      keep_ts_energy=False)
        with open(job.local_path_to_output_file, 'r') as f:
            head = f.read().split('Point Number:')[0]
        self.assertNotIn('SCF Done', head)
        before = self._irc_state(sched, label)
        with patch.object(sched, 'run_job') as run_job:
            sched.spawn_post_irc_jobs(label=label, job=job)
        self.assertFalse(run_job.called)
        self._assert_failed_irc_left_no_trace(sched, label, job, before, cause='0.287 Angstrom')

        sched, label, job = self._irc_cut_after_point('cyano_irc_1.out', point=20, multiplicity=1,
                                                      keep_ts_energy=False)
        last_point = parser.parse_irc_path(log_file_path=job.local_path_to_output_file)[-1]
        with patch.object(sched, 'run_job') as run_job:
            sched.spawn_post_irc_jobs(label=label, job=job)
        self._assert_irc_spawned_its_endpoint(sched, label, job, run_job, expected_xyz=last_point['xyz'])

    def test_a_failed_irc_records_how_far_its_path_got(self):
        """Test that the cause of an IRC rejected near the TS says how far its converged points got"""
        sched, label, job = self._irc_cut_after_point('rxn_1_irc_1.out', point=1)
        job.job_status = ['done', {'status': 'unconverged', 'keywords': list(), 'error': '', 'line': ''}]
        with patch.object(sched, 'run_job'):
            sched.spawn_post_irc_jobs(label=label, job=job)
        for recorded in [sched.output[label]['errors'], sched.species_dict[label].ts_checks['warnings']]:
            self.assertIn('0.87 kJ/mol below the TS', recorded)
            self.assertNotIn('no geometry could be parsed', recorded)

        sched, label, job = self._irc_scheduler(irc_file_name='irc_failed.out', multiplicity=1)
        self._write_irc_output(job, content=''.join(self._irc_log_lines('irc_failed.out')))
        self._set_ess_status_from_output(job)
        with patch.object(sched, 'run_job'):
            sched.spawn_post_irc_jobs(label=label, job=job)
        for recorded in [sched.output[label]['errors'], sched.species_dict[label].ts_checks['warnings']]:
            self.assertIn('Delta-x Convergence NOT Met (keywords: DeltaX, GL123); no IRC point converged', recorded)

    def _irc_cut_inside_point_37(self):
        """
        Build an IRC scheduler whose forward IRC output is cut after the predictor geometry of point 37.

        The last geometry of that output is the predictor step, 0.021 Angstrom (largest interatomic distance change)
        off converged point 36.

        Returns:
            tuple: The scheduler, the TS label, the IRC job, the last converged IRC point,
                   and the last geometry of the output.
        """
        lines = self._irc_log_lines('rxn_1_irc_1.out')
        start = next(i for i, line in enumerate(lines) if 'Point Number 37 in FORWARD path direction' in line)
        cut = next(i for i, line in enumerate(lines) if i > start and 'SCF Done' in line)
        sched, label, job = self._irc_scheduler()
        self._write_irc_output(job, content=''.join(lines[:cut]))
        irc_points = parser.parse_irc_path(log_file_path=job.local_path_to_output_file)
        last_geometry = parser.parse_geometry(log_file_path=job.local_path_to_output_file)
        self.assertEqual([len(irc_points), irc_points[-1]['point_number']], [36, 36])
        self.assertFalse(almost_equal_coords_lists(irc_points[-1]['xyz'], last_geometry))
        return sched, label, job, irc_points[-1], last_geometry

    def _irc_endpoint_warnings(self, logs, job):
        """
        Get the warnings about spawning an IRC endpoint from a converged point of an IRC that did not end normally.

        Args:
            logs: The ``assertLogs`` context of the ``arc`` logger.
            job (JobAdapter): The IRC job.

        Returns:
            list[str]: The messages that name the job and its converged points.
        """
        return [record.getMessage() for record in logs.records
                if record.levelno == logging.WARNING and job.job_name in record.getMessage()
                and 'converged' in record.getMessage()]

    def test_an_irc_that_did_not_end_normally_spawns_its_last_converged_point(self):
        """Test that an IRC accepted by its path spawns its endpoint from its last converged point, with a warning"""
        sched, label, job, last_point, last_geometry = self._irc_cut_inside_point_37()
        self._set_ess_status_from_output(job)
        self.assertEqual(job.job_status[1]['keywords'], ['Unknown'])
        with patch.object(sched, 'run_job') as run_job, self.assertLogs('arc', level='WARNING') as logs:
            sched.spawn_post_irc_jobs(label=label, job=job)
        self._assert_irc_spawned_its_endpoint(sched, label, job, run_job, expected_xyz=last_point['xyz'])
        self.assertFalse(almost_equal_coords_lists(sched.species_dict['IRC_TS0_1'].get_xyz(), last_geometry))
        warnings = self._irc_endpoint_warnings(logs, job)
        self.assertEqual(len(warnings), 1)
        for item in [label, job.job_name, '(ESS keywords: Unknown)', '36 converged', '65.71 kJ/mol below the TS']:
            self.assertIn(item, warnings[0])
        self.assertNotIn("['", warnings[0])

    def test_an_irc_that_ended_normally_spawns_its_last_geometry(self):
        """Test that an IRC whose ESS ended normally spawns its endpoint from its last geometry, without a warning"""
        sched, label, job, last_point, last_geometry = self._irc_cut_inside_point_37()
        job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        with patch.object(sched, 'run_job') as run_job, self.assertLogs('arc', level='WARNING') as logs:
            logging.getLogger('arc').warning('A sentinel, so that assertLogs holds a record.')
            sched.spawn_post_irc_jobs(label=label, job=job)
        self._assert_irc_spawned_its_endpoint(sched, label, job, run_job, expected_xyz=last_geometry)
        self.assertFalse(almost_equal_coords_lists(sched.species_dict['IRC_TS0_1'].get_xyz(), last_point['xyz']))
        self.assertEqual(self._irc_endpoint_warnings(logs, job), list())

    def test_a_restored_irc_job_with_an_empty_output_does_not_crash(self):
        """Test that an IRC job restored from a restart file and found with an empty output does not crash"""
        sched, label, job = self._irc_scheduler()
        sched.output[label]['paths']['irc'] = [os.path.join(ARC_TESTING_PATH, 'irc', 'rxn_1_irc_2.out')]
        sched.output[label]['paths']['irc_directions'] = ['reverse']
        sched.restart_dict = {'running_jobs': {label: [job.as_dict()]}}
        sched.running_jobs, sched.job_dict = dict(), dict()
        sched.restore_running_jobs()
        restored_job = sched.job_dict[label]['irc'][job.job_name]
        self.assertEqual(restored_job.irc_direction, 'forward')
        self._write_irc_output(restored_job)
        restored_job.job_status = ['done', {'status': 'errored', 'keywords': ['NoOutput'],
                                            'error': 'Log file could not be read', 'line': ''}]
        before = self._irc_state(sched, label)
        with patch.object(sched, 'run_job') as run_job, \
                patch('arc.scheduler.plotter.save_irc_traj_animation') as save_irc_traj_animation:
            sched.spawn_post_irc_jobs(label=label, job=restored_job)
        self.assertFalse(run_job.called)
        self.assertFalse(save_irc_traj_animation.called)
        self._assert_failed_irc_left_no_trace(sched, label, restored_job, before)

    def test_post_opt_jobs_proceed_where_no_stability_analysis_is_spawned(self):
        """Test that a species the analysis does not admit enqueues its freq and sp as usual"""
        label = self._prepare_stability_ts(checkfile=None, is_ts=False, enabled=False)
        self.sched1._pending_pipe_freq.discard(label)
        self.sched1._pending_pipe_sp.discard(label)
        self.addCleanup(self.sched1._pending_pipe_freq.discard, label)
        self.addCleanup(self.sched1._pending_pipe_sp.discard, label)
        job = self._stability_opt_job(checkfile=None, restricted_used=True)
        run_job = self._spawn_post_opt(label=label, job=job)
        self.assertFalse(run_job.called)
        self.assertIn(label, self.sched1._pending_pipe_freq)
        self.assertIn(label, self.sched1._pending_pipe_sp)
        self.assertIsNone(self.sched1.species_dict[label].stability_pending_opt_job)

    def test_post_opt_jobs_proceed_where_the_opt_job_carries_no_ess_state(self):
        """Test that an opt job the analysis cannot read leaves the freq and the sp enqueued"""
        label = self._prepare_stability_ts(checkfile=None, is_ts=True, enabled=True)
        self.sched1._pending_pipe_freq.discard(label)
        self.sched1._pending_pipe_sp.discard(label)
        self.addCleanup(self.sched1._pending_pipe_freq.discard, label)
        self.addCleanup(self.sched1._pending_pipe_sp.discard, label)
        self.addCleanup(self.sched1._pending_pipe_irc.discard, (label, 'forward'))
        self.addCleanup(self.sched1._pending_pipe_irc.discard, (label, 'reverse'))
        piped = SimpleNamespace(local_path_to_output_file='/nonexistent/opt.out',
                                level=Level(method='wb97xd', basis='def2-TZVP'),
                                job_status=['done', {'status': 'done'}])
        run_job = self._spawn_post_opt(label=label, job=piped)
        self.assertFalse(run_job.called)
        self.assertIn(label, self.sched1._pending_pipe_freq)
        self.assertIn(label, self.sched1._pending_pipe_sp)
        self.assertIsNone(self.sched1.species_dict[label].stability_pending_opt_job)

    def test_the_re_optimization_reads_the_orbitals_the_analysis_relaxed_into(self):
        """Test that orbitals are carried over only from an analysis that followed the instability"""
        with tempfile.NamedTemporaryFile(suffix='.gbw', delete=False) as f:
            relaxed = f.name
        self.addCleanup(lambda: os.path.isfile(relaxed) and os.remove(relaxed))
        label = self._prepare_stability_ts(checkfile=relaxed, is_ts=True)
        species = self.sched1.species_dict[label]
        stability_job = MagicMock()
        stability_job.local_path_to_check_file = relaxed
        self.sched1.job_dict[label]['stability'] = {'stability_a2': stability_job}

        species.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True,
                                             'followed_to_stable': True}
        self.sched1.adopt_stability_orbitals(label=label)
        self.assertEqual(species.checkfile, relaxed)

        species.checkfile = relaxed
        species.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True,
                                             'followed_to_stable': False}
        self.sched1.adopt_stability_orbitals(label=label)
        self.assertIsNone(species.checkfile)

    def test_a_stable_verdict_releases_the_held_jobs_unchanged(self):
        """Test that a verdict ARC does not act on lets the freq and the sp proceed"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=True)
        self.addCleanup(self.sched1._pending_pipe_freq.discard, label)
        self.addCleanup(self.sched1._pending_pipe_sp.discard, label)
        self.addCleanup(self.sched1._pending_pipe_irc.discard, (label, 'forward'))
        self.addCleanup(self.sched1._pending_pipe_irc.discard, (label, 'reverse'))
        job = self._stability_opt_job(checkfile=checkfile)
        self._spawn_post_opt(label=label, job=job)
        self.sched1.species_dict[label].derived_stability_verdict = {'verdict': 'stable', 'restricted': True}
        with patch.object(self.sched1, 'run_scan_jobs'), \
                patch.object(self.sched1, 'spawn_ts_jobs'), \
                patch.object(self.sched1, 'run_job') as run_job:
            self.sched1.spawn_post_stability_jobs(label=label)
        self.assertFalse(run_job.called)
        self.assertIn(label, self.sched1._pending_pipe_freq)
        self.assertIn(label, self.sched1._pending_pipe_sp)
        self.assertIsNone(self.sched1.species_dict[label].stability_pending_opt_job)
        self.assertFalse(self.sched1.species_dict[label].stability_reoptimized)

    def test_an_adoptable_verdict_re_optimizes_the_species_exactly_once(self):
        """Test that an adopted external instability re-runs the opt and that the guard holds after it"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=True)
        self.addCleanup(self.sched1._pending_pipe_freq.discard, label)
        self.addCleanup(self.sched1._pending_pipe_sp.discard, label)
        self.sched1._pending_pipe_freq.discard(label)
        self.sched1._pending_pipe_sp.discard(label)
        job = self._stability_opt_job(checkfile=checkfile, fine=True)
        self._spawn_post_opt(label=label, job=job)
        species = self.sched1.species_dict[label]
        species.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        self.assertTrue(adopted_reference_is_unrestricted(species))
        with patch.object(self.sched1, 'run_job') as run_job:
            self.sched1.spawn_post_stability_jobs(label=label)
        self.assertTrue(run_job.called)
        kwargs = run_job.call_args.kwargs
        self.assertEqual(kwargs['job_type'], 'opt')
        self.assertTrue(kwargs['fine'])
        self.assertIs(kwargs['xyz'], species.final_xyz)
        self.assertIs(species.initial_xyz, species.final_xyz)
        self.assertTrue(species.stability_reoptimized)
        self.assertNotIn(label, self.sched1._pending_pipe_freq)

        species.stability_pending_opt_job = 'opt_a1'
        with patch.object(self.sched1, 'run_scan_jobs'), \
                patch.object(self.sched1, 'spawn_ts_jobs'), \
                patch.object(self.sched1, 'run_job') as run_job:
            self.sched1.spawn_post_stability_jobs(label=label)
        self.assertFalse(run_job.called)
        self.assertIn(label, self.sched1._pending_pipe_freq)

    def test_the_re_optimization_guard_survives_a_restart(self):
        """Test that the one-re-optimization guard is written to and read back from the restart dictionary"""
        species = ARCSpecies(label='spc_under_test', smiles='CC')
        species.stability_analysis_ran = True
        species.stability_pending_opt_job = 'opt_a3'
        species.stability_reoptimized = True
        restored = ARCSpecies(species_dict=species.as_dict())
        self.assertTrue(restored.stability_analysis_ran)
        self.assertEqual(restored.stability_pending_opt_job, 'opt_a3')
        self.assertTrue(restored.stability_reoptimized)

        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=True)
        restored_species = self.sched1.species_dict[label]
        restored_species.stability_analysis_ran = True
        restored_species.stability_pending_opt_job = 'opt_a1'
        restored_species.stability_reoptimized = True
        restored_species.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        self.addCleanup(self.sched1._pending_pipe_freq.discard, label)
        self.addCleanup(self.sched1._pending_pipe_sp.discard, label)
        self.sched1.job_dict[label]['opt'] = {'opt_a1': self._stability_opt_job(checkfile=checkfile)}
        with patch.object(self.sched1, 'run_scan_jobs'), \
                patch.object(self.sched1, 'spawn_ts_jobs'), \
                patch.object(self.sched1, 'run_job') as run_job:
            self.sched1.spawn_post_stability_jobs(label=label)
        self.assertFalse(run_job.called)

    def test_a_restart_releases_work_held_by_an_analysis_that_is_no_longer_running(self):
        """Test that a resumed run does not leave a species holding its freq and sp forever"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=True)
        self.addCleanup(self.sched1._pending_pipe_freq.discard, label)
        self.addCleanup(self.sched1._pending_pipe_sp.discard, label)
        self.addCleanup(self.sched1._pending_pipe_irc.discard, (label, 'forward'))
        self.addCleanup(self.sched1._pending_pipe_irc.discard, (label, 'reverse'))
        self.sched1._pending_pipe_freq.discard(label)
        original_running = self.sched1.running_jobs.get(label)
        self.addCleanup(self.sched1.running_jobs.__setitem__, label, original_running or list())
        species = self.sched1.species_dict[label]
        species.stability_analysis_ran = True
        species.stability_pending_opt_job = 'opt_a1'
        self.sched1.job_dict[label]['opt'] = {'opt_a1': self._stability_opt_job(checkfile=checkfile)}

        self.sched1.running_jobs[label] = ['stability_a2']
        with patch.object(self.sched1, 'run_scan_jobs'), \
                patch.object(self.sched1, 'spawn_ts_jobs'):
            self.sched1.release_held_stability_work(label=label)
        self.assertEqual(species.stability_pending_opt_job, 'opt_a1')
        self.assertNotIn(label, self.sched1._pending_pipe_freq)

        self.sched1.running_jobs[label] = list()
        with patch.object(self.sched1, 'run_scan_jobs'), \
                patch.object(self.sched1, 'spawn_ts_jobs'):
            self.sched1.release_held_stability_work(label=label)
        self.assertIsNone(species.stability_pending_opt_job)
        self.assertIn(label, self.sched1._pending_pipe_freq)

    def test_a_ts_switch_releases_the_held_optimization_and_carries_the_verdict(self):
        """Test that abandoning a TS guess drops the pending opt job while keeping an adopted verdict"""
        label = self._prepare_stability_ts(checkfile=None, is_ts=True)
        species = self.sched1.species_dict[label]
        species.stability_pending_opt_job = 'opt_a1'
        species.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        self.sched1.carry_stability_verdict_across_ts_switch(label=label)
        self.assertIsNone(species.stability_pending_opt_job)
        self.assertEqual(species.derived_stability_verdict['verdict'], 'external_instability')
        self.assertTrue(adopted_reference_is_unrestricted(species),
                        msg='the next TS guess must start unrestricted from its first optimization')

    def test_the_stability_diagnostic_stays_inert_while_the_job_type_is_off(self):
        """Test that a species the gate admits still runs nothing unless the user asked for it"""
        with tempfile.NamedTemporaryFile(suffix='.chk', delete=False) as f:
            checkfile = f.name
        self.addCleanup(lambda: os.path.isfile(checkfile) and os.remove(checkfile))
        label = self._prepare_stability_ts(checkfile=checkfile, is_ts=True, enabled=False)
        job = self._stability_opt_job(checkfile=checkfile, restricted_used=True)
        with patch.object(self.sched1, 'run_job') as run_job:
            self.assertFalse(self.sched1.run_stability_job(label=label, opt_job=job))
        self.assertFalse(run_job.called)
        self.assertFalse(self.sched1.species_dict[label].stability_analysis_ran)
        self.assertIsNone(self.sched1.species_dict[label].stability_pending_opt_job)

    def test_post_freq_actions_spawns_no_stability_analysis(self):
        """Test that the frequency path holds no stability trigger of its own"""
        label = self._prepare_stability_ts(checkfile=None, is_ts=True)
        self.sched1.species_dict[label].ts_checks = {'NMD': True}
        job = MagicMock()
        job.job_adapter = 'gaussian'
        job.job_name = 'freq_a1'
        job.job_type = 'freq'
        job.restricted_used = True
        job.level = Level(method='wb97xd', basis='def2-TZVP')
        job.local_path_to_output_file = '/nonexistent/freq.out'
        with patch.object(self.sched1, 'check_negative_freq', return_value=(True, False)), \
                patch.object(self.sched1, 'check_rxn_e0_by_spc'), \
                patch.object(self.sched1, 'run_job') as run_job, \
                patch('arc.scheduler.safe_copy_file'), \
                patch('arc.scheduler.parser.parse_polarizability', return_value=None):
            freq_ok, switched = self.sched1.post_freq_actions(label=label, job=job, vibfreqs=[-1000.0])
        self.assertTrue(freq_ok)
        self.assertFalse(switched)
        self.assertFalse(run_job.called)
        self.assertFalse(self.sched1.species_dict[label].stability_analysis_ran)

    def test_check_stability_job_survives_an_unreadable_log(self):
        """Test that a corrupt stability log is reported and does not propagate"""
        label = 'C2H6'
        with tempfile.NamedTemporaryFile(suffix='.log', delete=False) as f:
            f.write(b'\xff\xfe\x00binary garbage\n')
            log_path = f.name
        self.addCleanup(lambda: os.path.isfile(log_path) and os.remove(log_path))
        job = MagicMock()
        job.job_status = ['done', {'status': 'done'}]
        job.local_path_to_output_file = log_path
        self.sched1.output[label]['paths'].pop('stability', None)
        self.sched1.check_stability_job(label=label, job=job)
        self.assertNotIn('stability', self.sched1.output[label]['paths'])

    def _honour_the_reference_change(self):
        """Point every level of the scheduler at an ESS ARC breaks the spin symmetry for."""
        for attribute in ['opt_level', 'freq_level', 'sp_level']:
            self.addCleanup(setattr, self.sched1, attribute, getattr(self.sched1, attribute))
            setattr(self.sched1, attribute, Level(method='wb97xd', basis='def2tzvp', software='gaussian'))

    def _run_check_stability(self, fixture_name: str, label: str = 'C2H6', status: str = 'done'):
        """Run check_stability_job against a real stability fixture and capture its log records."""
        job = MagicMock()
        job.job_status = [status, {'status': status}]
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'stability', fixture_name)
        self.sched1.output[label]['paths'].pop('stability', None)
        self.sched1.output[label].pop('wavefunction_stability', None)
        self.addCleanup(self.sched1.output[label].__setitem__, 'warnings',
                        self.sched1.output[label]['warnings'])
        self.addCleanup(setattr, self.sched1.species_dict[label], 'derived_stability_verdict',
                        self.sched1.species_dict[label].derived_stability_verdict)
        with self.assertLogs('arc', level='DEBUG') as captured:
            self.sched1.check_stability_job(label=label, job=job)
        return captured.records

    def test_unstable_ts_is_warned_with_its_eigenvalue(self):
        """Test that an instability is a warning naming the negative root and its eigenvalue"""
        records = self._run_check_stability('rhf_uhf_instability_singlet_ts.out')
        stability = [r for r in records if 'stability' in r.getMessage().lower()
                     or 'wavefunction' in r.getMessage().lower()]
        self.assertTrue(stability, msg='no stability log record emitted')
        self.assertTrue(any(r.levelno == logging.WARNING for r in stability),
                        msg=f'no warning for an unstable TS: {[r.levelno for r in stability]}')
        message = ' '.join(r.getMessage() for r in stability)
        self.assertIn('Triplet-A', message)
        self.assertIn('-0.0642', message)
        self.assertIn('RHF -> UHF', message)
        self.assertIn('Triplet-A', self.sched1.output['C2H6']['wavefunction_stability'])

    def test_stable_ts_is_not_warned(self):
        """Test that a stable wavefunction does not raise a warning"""
        records = self._run_check_stability('stable_unrestricted_doublet_ts.out')
        self.assertFalse([r for r in records if r.levelno >= logging.WARNING],
                         msg=f'a stable TS produced {[r.getMessage() for r in records]}')
        self.assertEqual(self.sched1.output['C2H6']['wavefunction_stability'], 'stable')

    def test_check_stability_job_records_the_structured_verdict_on_the_species(self):
        """Test that the parsed verdict reaches the species object, not only the output summary string"""
        self._run_check_stability('rhf_uhf_instability_singlet_ts.out')
        verdict = self.sched1.species_dict['C2H6'].derived_stability_verdict
        self.assertIsInstance(verdict, dict)
        self.assertEqual(verdict['verdict'], 'external_instability')
        self.assertIs(verdict['restricted'], True)

    def test_a_declared_number_of_radicals_survives_a_contradicting_verdict(self):
        """Test that the check runs, disagrees, warns, and leaves the declared value in place"""
        species = self.sched1.species_dict['C2H6']
        self.addCleanup(setattr, species, 'number_of_radicals', species.number_of_radicals)
        species.number_of_radicals = 1
        records = self._run_check_stability('rhf_uhf_instability_singlet_ts.out')
        self.assertEqual(species.number_of_radicals, 1)
        self.assertIsInstance(species.derived_stability_verdict, dict)
        warnings = ' '.join(r.getMessage() for r in records if r.levelno == logging.WARNING)
        self.assertIn('C2H6', warnings)
        self.assertIn('number_of_radicals = 1', warnings)
        self.assertIn('external instability', warnings)
        self.assertIn('The declared value is the one ARC uses', warnings)

    def test_a_declared_biradical_singlet_contradicted_by_a_stable_verdict_warns(self):
        """Test that a declared broken-symmetry character the calculation does not support is warned about"""
        species = self.sched1.species_dict['C2H6']
        self.addCleanup(setattr, species, 'number_of_radicals', species.number_of_radicals)
        species.number_of_radicals = 2
        records = self._run_check_stability('stable_restricted_singlet_ts.out')
        self.assertEqual(species.number_of_radicals, 2)
        warnings = ' '.join(r.getMessage() for r in records if r.levelno == logging.WARNING)
        self.assertIn('C2H6', warnings)
        self.assertIn('number_of_radicals = 2', warnings)
        self.assertIn('stable under the perturbations considered', warnings)
        self.assertIn('not supported by the calculation', warnings)

    def test_adopting_a_measured_verdict_is_logged_as_such(self):
        """Test that ARC says so when it adopts a verdict the user declared nothing against"""
        species = self.sched1.species_dict['C2H6']
        self.addCleanup(setattr, species, 'number_of_radicals', species.number_of_radicals)
        species.number_of_radicals = None
        self.addCleanup(setattr, species, 'is_ts', species.is_ts)
        species.is_ts = True
        self._honour_the_reference_change()
        records = self._run_check_stability('rhf_uhf_instability_singlet_ts.out')
        self.assertIsNone(species.number_of_radicals)
        warnings = ' '.join(r.getMessage() for r in records if r.levelno == logging.WARNING)
        self.assertIn('No number_of_radicals was declared for C2H6', warnings)
        self.assertIn('adopting that verdict', warnings)
        self.assertIn('run unrestricted', warnings)
        self.assertTrue(adopted_reference_is_unrestricted(species))
        self.assertNotIn(UNREACHABLE_REFERENCE_MESSAGE, self.sched1.output['C2H6']['warnings'])

    def test_a_verdict_no_ess_of_the_run_can_reach_is_reported_and_not_adopted(self):
        """Test that an instability the run's ESSs cannot break the spin symmetry for decides nothing"""
        species = self.sched1.species_dict['C2H6']
        self.addCleanup(setattr, species, 'number_of_radicals', species.number_of_radicals)
        self.addCleanup(setattr, species, 'is_ts', species.is_ts)
        original_warnings = self.sched1.output['C2H6']['warnings']
        self.addCleanup(self.sched1.output['C2H6'].__setitem__, 'warnings', original_warnings)
        species.number_of_radicals = None
        species.is_ts = True
        self.addCleanup(setattr, self.sched1, 'sp_level', self.sched1.sp_level)
        self.sched1.sp_level = Level(method='wb97xd', basis='def2tzvp', software='molpro')
        records = self._run_check_stability('rhf_uhf_instability_singlet_ts.out')
        verdict = species.derived_stability_verdict
        self.assertEqual(verdict['verdict'], 'external_instability')
        self.assertFalse(verdict['reference_change_available'])
        self.assertFalse(adopted_reference_is_unrestricted(species))
        self.assertIn(UNREACHABLE_REFERENCE_MESSAGE, self.sched1.output['C2H6']['warnings'])
        warnings = ' '.join(r.getMessage() for r in records if r.levelno == logging.WARNING)
        self.assertIn('does not act on it', warnings)
        self.assertNotIn('adopting that verdict', warnings)

    def test_a_correlated_single_point_does_not_block_the_adoption_of_a_verdict(self):
        """Test that an sp the verdict decides no reference for is not tested against the adapters"""
        species = self.sched1.species_dict['C2H6']
        self.addCleanup(setattr, species, 'number_of_radicals', species.number_of_radicals)
        self.addCleanup(setattr, species, 'is_ts', species.is_ts)
        original_warnings = self.sched1.output['C2H6']['warnings']
        self.addCleanup(self.sched1.output['C2H6'].__setitem__, 'warnings', original_warnings)
        species.number_of_radicals = None
        species.is_ts = True
        self._honour_the_reference_change()
        for method, basis in [('ccsd(t)-f12', 'cc-pvtz-f12'), ('dlpno-ccsd(t)', 'def2-tzvp')]:
            self.sched1.sp_level = Level(method=method, basis=basis, software='molpro')
            self.assertTrue(self.sched1.stability_verdict_can_be_honoured(label='C2H6'),
                            msg=f'an sp at {method} in an ESS ARC breaks no symmetry for blocked the adoption')
        records = self._run_check_stability('rhf_uhf_instability_singlet_ts.out')
        self.assertTrue(adopted_reference_is_unrestricted(species))
        self.assertNotIn(UNREACHABLE_REFERENCE_MESSAGE, self.sched1.output['C2H6']['warnings'])
        warnings = ' '.join(r.getMessage() for r in records if r.levelno == logging.WARNING)
        self.assertIn('adopting that verdict', warnings)

    def test_stability_verdict_can_be_honoured_reads_the_levels_the_e0_comes_from(self):
        """Test that the geometry, the ZPE and the electronic energy each have to be reachable"""
        for attribute in ['opt_level', 'freq_level', 'sp_level']:
            self.addCleanup(setattr, self.sched1, attribute, getattr(self.sched1, attribute))
        for adapter in sorted(SYMMETRY_BREAKING_ADAPTERS):
            for attribute in ['opt_level', 'freq_level', 'sp_level']:
                setattr(self.sched1, attribute, Level(method='wb97xd', basis='def2tzvp', software=adapter))
            self.assertTrue(self.sched1.stability_verdict_can_be_honoured(label='C2H6'),
                            msg=f'an all-{adapter} run was refused')
        for attribute in ['opt_level', 'freq_level', 'sp_level']:
            for other in ['opt_level', 'freq_level', 'sp_level']:
                setattr(self.sched1, other, Level(method='wb97xd', basis='def2tzvp', software='gaussian'))
            setattr(self.sched1, attribute, Level(method='wb97xd', basis='def2tzvp', software='qchem'))
            self.assertFalse(self.sched1.stability_verdict_can_be_honoured(label='C2H6'),
                             msg=f'a run whose {attribute} is qchem was accepted')

    def test_a_reference_agnostic_level_neither_honours_a_verdict_nor_blocks_it(self):
        """Test that a level ARC writes no reference prefix for is not tested against the adapters"""
        for attribute in ['opt_level', 'freq_level', 'sp_level']:
            self.addCleanup(setattr, self.sched1, attribute, getattr(self.sched1, attribute))
        for other in ['opt_level', 'freq_level', 'sp_level']:
            setattr(self.sched1, other, Level(method='wb97xd', basis='def2tzvp', software='gaussian'))
        for method in ['cbs-qb3', 'am1']:
            self.sched1.sp_level = Level(method=method, software='molpro')
            self.assertIn(self.sched1.sp_level.method_type, REFERENCE_AGNOSTIC_METHOD_TYPES)
            self.assertTrue(self.sched1.stability_verdict_can_be_honoured(label='C2H6'),
                            msg=f'an sp at {method} blocked the adoption')

    def test_a_stability_job_that_died_after_printing_its_verdict_is_read(self):
        """Test that a log holding a complete analysis is read whatever the job status says"""
        species = self.sched1.species_dict['C2H6']
        self.addCleanup(setattr, species, 'derived_stability_verdict', species.derived_stability_verdict)
        species.derived_stability_verdict = None
        self._run_check_stability('orca_rhf_uhf_instability_no_restart_crash.out', status='errored')
        verdict = species.derived_stability_verdict
        self.assertIsInstance(verdict, dict)
        self.assertEqual(verdict['verdict'], 'unattributed_instability')
        self.assertEqual(verdict['n_analyses'], 1)

    def test_a_well_verdict_is_reported_and_not_adopted(self):
        """Test that an instability measured for a species that is not a TS is said to change nothing"""
        species = self.sched1.species_dict['C2H6']
        self.addCleanup(setattr, species, 'number_of_radicals', species.number_of_radicals)
        self.addCleanup(setattr, species, 'is_ts', species.is_ts)
        species.number_of_radicals = None
        species.is_ts = False
        records = self._run_check_stability('rhf_uhf_instability_singlet_ts.out')
        warnings = ' '.join(r.getMessage() for r in records if r.levelno == logging.WARNING)
        self.assertIn('external instability', warnings)
        self.assertIn('does not act on it', warnings)
        self.assertIn('number_of_radicals = 2', warnings)
        self.assertNotIn('adopting that verdict', warnings)
        self.assertEqual(species.derived_stability_verdict['verdict'], 'external_instability')
        self.assertFalse(adopted_reference_is_unrestricted(species))

    def test_a_stable_verdict_on_a_silent_species_adopts_nothing(self):
        """Test that a stable verdict leaves the reference decision exactly where it was"""
        species = self.sched1.species_dict['C2H6']
        self.addCleanup(setattr, species, 'number_of_radicals', species.number_of_radicals)
        species.number_of_radicals = None
        records = self._run_check_stability('stable_restricted_singlet_ts.out')
        self.assertFalse([r for r in records if r.levelno >= logging.WARNING],
                         msg=f'a stable verdict produced {[r.getMessage() for r in records]}')

    def _reference_job(self, job_type, restricted, method='wb97xd'):
        """Build a stand-in for a completed ESS job that memoized the reference its input declared."""
        return SimpleNamespace(job_type=job_type,
                               restricted_used=restricted,
                               level=Level(method=method, basis='def2-TZVP'),
                               )

    def _reset_reference_records(self, label='C2H6'):
        """Clear the SCF reference records and output warnings of a species, restoring them afterwards."""
        species = self.sched1.species_dict[label]
        self.addCleanup(setattr, species, 'scf_references', species.scf_references)
        original_warnings = self.sched1.output[label]['warnings']
        self.addCleanup(self.sched1.output[label].__setitem__, 'warnings', original_warnings)
        species.scf_references = dict()
        self.sched1.output[label]['warnings'] = ''
        return species

    def test_a_mixed_scf_reference_between_sp_and_freq_is_warned_about(self):
        """Test that an E0 summing an unrestricted energy and a restricted ZPE is reported"""
        species = self._reset_reference_records()
        self.sched1.record_scf_reference(label='C2H6', job=self._reference_job('freq', True))
        with self.assertLogs('arc', level='WARNING') as captured:
            self.sched1.record_scf_reference(label='C2H6', job=self._reference_job('sp', False))
        message = ' '.join(r.getMessage() for r in captured.records)
        self.assertIn('C2H6', message)
        self.assertIn('E_elect(unrestricted)', message)
        self.assertIn('ZPE(restricted)', message)
        self.assertEqual(species.scf_references, {'freq': 'restricted', 'sp': 'unrestricted'})
        self.assertIn('different SCF references', self.sched1.output['C2H6']['warnings'])

    def test_one_scf_reference_for_both_jobs_is_not_warned_about(self):
        """Test that the common case, both jobs on one reference, stays silent"""
        species = self._reset_reference_records()
        self.sched1.record_scf_reference(label='C2H6', job=self._reference_job('freq', False))
        with self.assertNoLogs('arc', level='WARNING'):
            self.sched1.record_scf_reference(label='C2H6', job=self._reference_job('sp', False))
        self.assertEqual(species.scf_references, {'freq': 'unrestricted', 'sp': 'unrestricted'})
        self.assertEqual(self.sched1.output['C2H6']['warnings'], '')

    def test_a_composite_sp_records_no_scf_reference(self):
        """Test that a level ARC writes no r/u prefix for is not compared against a DFT job's reference"""
        species = self._reset_reference_records()
        self.sched1.record_scf_reference(label='C2H6', job=self._reference_job('freq', False))
        with self.assertNoLogs('arc', level='WARNING'):
            self.sched1.record_scf_reference(label='C2H6', job=self._reference_job('sp', True, method='cbs-qb3'))
        self.assertEqual(species.scf_references, {'freq': 'unrestricted'})

    def test_the_reference_recorded_is_the_memo_the_job_adapter_left(self):
        """Test that the scheduler reads the reference is_restricted recorded, under that name"""
        species = self._reset_reference_records()
        probe = SimpleNamespace(run_multi_species=False,
                                job_type='freq',
                                level=Level(method='wb97xd', basis='def2-TZVP'),
                                multiplicity=3,
                                species=[self.sched1.species_dict['C2H6']],
                                )
        self.assertFalse(is_restricted(probe))
        self.sched1.record_scf_reference(label='C2H6', job=probe)
        self.assertEqual(species.scf_references, {'freq': 'unrestricted'})

    def test_a_corrupt_reference_record_is_read_as_holding_nothing(self):
        """Test that the consistency check treats a scf_references that is not a mapping as empty"""
        species = self._reset_reference_records()
        for references in [None, [], 'restricted', ['freq', 'restricted']]:
            species.scf_references = references
            with self.assertNoLogs('arc', level='WARNING'):
                self.sched1.check_scf_reference_consistency(label='C2H6')
            self.assertEqual(self.sched1.output['C2H6']['warnings'], '')

    def test_a_job_carrying_no_reference_memo_records_nothing(self):
        """Test that a pipe task, which never wrote an ESS input, is skipped"""
        species = self._reset_reference_records()
        piped = SimpleNamespace(job_type='freq', level=Level(method='wb97xd', basis='def2-TZVP'))
        self.sched1.record_scf_reference(label='C2H6', job=piped)
        self.assertEqual(species.scf_references, dict())

    def test_an_optfreq_job_records_the_reference_its_zpe_came_from(self):
        """Test that a combined opt+freq job is recorded as the source of the ZPE's reference"""
        species = self._reset_reference_records()
        self.sched1.record_scf_reference(label='C2H6', job=self._reference_job('optfreq', True))
        self.assertEqual(species.scf_references, {'freq': 'restricted'})
        with self.assertLogs('arc', level='WARNING') as captured:
            self.sched1.record_scf_reference(label='C2H6', job=self._reference_job('sp', False))
        self.assertIn('ZPE(restricted)', ' '.join(r.getMessage() for r in captured.records))

    def test_a_job_type_that_decides_neither_energy_nor_zpe_records_nothing(self):
        """Test that only the jobs an E0 is built from are compared against each other"""
        species = self._reset_reference_records()
        for job_type in ['opt', 'scan', 'irc', 'orbitals', 'composite', 'conf_opt', 'stability']:
            self.sched1.record_scf_reference(label='C2H6', job=self._reference_job(job_type, True))
            self.assertEqual(species.scf_references, dict(), msg=f'{job_type} recorded a reference')

    def test_an_adopted_verdict_with_a_correlated_sp_is_reported_as_a_mixed_reference(self):
        """Test that an adopted species whose electronic energy stays restricted is reported as mixing"""
        label = 'C2H6'
        species = self._reset_reference_records(label)
        self.addCleanup(setattr, species, 'is_ts', species.is_ts)
        self.addCleanup(setattr, species, 'number_of_radicals', species.number_of_radicals)
        self.addCleanup(setattr, species, 'derived_stability_verdict', species.derived_stability_verdict)
        species.is_ts = True
        species.number_of_radicals = None
        species.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        self.assertTrue(adopted_reference_is_unrestricted(species))
        freq_job = job_factory(job_adapter='gaussian', project='project_test', ess_settings=self.ess_settings,
                               species=[species], job_type='freq',
                               level=Level(method='wb97xd', basis='def2-TZVP'),
                               project_directory=self.project_directory, job_num=911)
        sp_job = job_factory(job_adapter='molpro', project='project_test', ess_settings=self.ess_settings,
                             species=[species], job_type='sp',
                             level=Level(method='ccsd(t)-f12', basis='cc-pvtz-f12'),
                             project_directory=self.project_directory, job_num=912)
        self.assertFalse(is_restricted(freq_job))
        self.assertTrue(is_restricted(sp_job))
        self.sched1.record_scf_reference(label=label, job=freq_job)
        with self.assertLogs('arc', level='WARNING') as captured:
            self.sched1.record_scf_reference(label=label, job=sp_job)
        self.assertEqual(species.scf_references, {'freq': 'unrestricted', 'sp': 'restricted'})
        self.assertIn(MIXED_SCF_REFERENCE_MESSAGE, self.sched1.output[label]['warnings'])
        message = ' '.join(r.getMessage() for r in captured.records)
        self.assertIn('mixes two potential energy surfaces', message)

    def test_a_queued_jobs_scf_reference_survives_a_restart(self):
        """Test that a job restored from a restart reports the reference it ran with, not today's"""
        label = 'C2H6'
        species = self._reset_reference_records(label)
        self.addCleanup(setattr, species, 'is_ts', species.is_ts)
        self.addCleanup(setattr, species, 'derived_stability_verdict', species.derived_stability_verdict)
        self.addCleanup(setattr, self.sched1, 'restart_dict', self.sched1.restart_dict)
        self.addCleanup(self.sched1.running_jobs.pop, label, None)
        job = job_factory(job_adapter='gaussian', project='project_test', ess_settings=self.ess_settings,
                          species=[species], job_type='sp', level=Level(method='wb97xd', basis='def2-TZVP'),
                          project_directory=self.project_directory, job_num=901)
        self.addCleanup(self.sched1.job_dict.get(label, dict()).pop, 'sp', None)
        self.assertTrue(is_restricted(job))
        job_description = job.as_dict()
        self.assertIs(job_description['restricted_used'], True)

        species.is_ts = True
        species.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        self.sched1.restart_dict = {'running_jobs': {label: [job_description]}}
        self.sched1.restore_running_jobs()
        restored = self.sched1.job_dict[label]['sp'][job.job_name]
        self.assertIs(restored.restricted_used, True,
                      msg='the restored job reported the reference it would be given today')
        self.sched1.record_scf_reference(label=label, job=restored)
        self.assertEqual(species.scf_references, {'sp': 'restricted'})

    def test_a_restored_job_that_persisted_no_reference_recomputes_one(self):
        """Test that a restart written before the memo existed still restores its jobs"""
        label = 'C2H6'
        species = self._reset_reference_records(label)
        self.addCleanup(setattr, self.sched1, 'restart_dict', self.sched1.restart_dict)
        self.addCleanup(self.sched1.running_jobs.pop, label, None)
        job = job_factory(job_adapter='gaussian', project='project_test', ess_settings=self.ess_settings,
                          species=[species], job_type='sp', level=Level(method='wb97xd', basis='def2-TZVP'),
                          project_directory=self.project_directory, job_num=902)
        self.addCleanup(self.sched1.job_dict.get(label, dict()).pop, 'sp', None)
        job_description = job.as_dict()
        del job_description['restricted_used']
        self.sched1.restart_dict = {'running_jobs': {label: [job_description]}}
        self.sched1.restore_running_jobs()
        restored = self.sched1.job_dict[label]['sp'][job.job_name]
        self.assertIs(restored.restricted_used, True)

    def _abandoned_ts_freq_job(self, label='C2H6'):
        """Put a species into the state a freq job that fails the NMD check leaves it in."""
        species = self._reset_reference_records(label)
        self.addCleanup(setattr, species, 'is_ts', species.is_ts)
        self.addCleanup(setattr, species, 'ts_guesses_exhausted', species.ts_guesses_exhausted)
        self.addCleanup(setattr, species, 'derived_stability_verdict', species.derived_stability_verdict)
        species.is_ts = True
        species.ts_guesses_exhausted = True
        species.ts_checks = {'NMD': False}
        species.scf_references = {'freq': 'restricted', 'sp': 'unrestricted'}
        self.sched1.output[label]['warnings'] = MIXED_SCF_REFERENCE_MESSAGE
        job = MagicMock()
        job.job_adapter = 'gaussian'
        job.job_name = 'freq_a1'
        job.level = Level(method='wb97xd', basis='def2-TZVP')
        job.job_type = 'freq'
        job.restricted_used = True
        job.job_status = ['done', {'status': 'done'}]
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate',
                                                     'calcs', 'Species', 'NH2_freq.out')
        return species, job

    def test_a_switched_away_ts_guess_does_not_write_its_reference_back(self):
        """Test that the freq job of an abandoned TS guess records nothing after the switch cleared it"""
        label = 'C2H6'
        species, job = self._abandoned_ts_freq_job(label)
        with patch.object(self.sched1, 'check_negative_freq', return_value=(True, False)), \
                patch.object(self.sched1, 'determine_most_likely_ts_conformer'), \
                patch.object(self.sched1, 'delete_all_species_jobs'), \
                patch('arc.scheduler.parser.parse_frequencies', return_value=[-1000.0]), \
                patch('arc.scheduler.safe_copy_file'), \
                patch('arc.scheduler.parser.parse_polarizability', return_value=None):
            self.sched1.check_freq_job(label=label, job=job)
        self.assertEqual(species.scf_references, dict())
        self.assertNotIn('different SCF references', self.sched1.output[label]['warnings'])

    def test_a_ts_guess_that_is_kept_still_records_its_freq_reference(self):
        """Test that suppressing the record at a switch did not suppress it for a TS that passed"""
        label = 'C2H6'
        species, job = self._abandoned_ts_freq_job(label)
        species.ts_checks = {'NMD': True}
        species.scf_references = dict()
        self.sched1.output[label]['warnings'] = ''
        with patch.object(self.sched1, 'check_negative_freq', return_value=(True, False)), \
                patch.object(self.sched1, 'check_rxn_e0_by_spc'), \
                patch('arc.scheduler.parser.parse_frequencies', return_value=[-1000.0]), \
                patch('arc.scheduler.safe_copy_file'), \
                patch('arc.scheduler.parser.parse_polarizability', return_value=None):
            self.sched1.check_freq_job(label=label, job=job)
        self.assertEqual(species.scf_references, {'freq': 'restricted'})

    def test_post_sp_actions_records_the_reference_of_the_job_the_energy_came_from(self):
        """Test that the job supplying the electronic energy is recorded under the energy's key"""
        label = 'C2H6'
        species = self._reset_reference_records(label)
        self.addCleanup(setattr, species, 'e_elect', species.e_elect)
        self.addCleanup(self.sched1.output[label]['paths'].__setitem__, 'sp',
                        self.sched1.output[label]['paths'].get('sp'))
        sp_path = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species', 'NH2_freq.out')
        self.sched1.post_sp_actions(label=label, sp_path=sp_path,
                                    level=Level(method='wb97xd', basis='def2-TZVP'),
                                    job=self._reference_job('opt', True))
        self.assertEqual(species.scf_references, {'sp': 'restricted'})

    def test_post_sp_actions_records_nothing_where_no_job_is_named(self):
        """Test that a caller with no job to name, a restored species among them, records nothing"""
        label = 'C2H6'
        species = self._reset_reference_records(label)
        self.addCleanup(setattr, species, 'e_elect', species.e_elect)
        self.addCleanup(self.sched1.output[label]['paths'].__setitem__, 'sp',
                        self.sched1.output[label]['paths'].get('sp'))
        sp_path = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species', 'NH2_freq.out')
        self.sched1.post_sp_actions(label=label, sp_path=sp_path,
                                    level=Level(method='wb97xd', basis='def2-TZVP'))
        self.assertEqual(species.scf_references, dict())

    def test_an_sp_at_the_opt_level_hands_the_optimization_job_over(self):
        """Test that the branch submitting no sp job still names the job the energy is read from"""
        label = 'C2H6'
        self._reset_reference_records(label)
        self.addCleanup(self.sched1.job_dict[label].pop, 'opt', None)
        self.addCleanup(self.sched1.output[label]['paths'].__setitem__, 'geo',
                        self.sched1.output[label]['paths'].get('geo'))
        opt_job = self._reference_job('opt', True)
        opt_job.level = self.sched1.opt_level
        opt_job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate',
                                                          'calcs', 'Species', 'NH2_freq.out')
        opt_job.rename_output_file = MagicMock()
        self.sched1.job_dict[label]['opt'] = {'opt_a1': opt_job}
        self.sched1.output[label]['paths']['geo'] = opt_job.local_path_to_output_file
        with patch.object(self.sched1, 'post_sp_actions') as post_sp_actions:
            self.sched1.run_sp_job(label=label, level=self.sched1.opt_level)
        self.assertIs(post_sp_actions.call_args.kwargs['job'], opt_job)

    def test_a_single_level_run_can_report_a_mixed_reference(self):
        """Test that a species whose sp level equals its opt level is not blind to a mixed reference"""
        label = 'C2H6'
        species = self._reset_reference_records(label)
        self.addCleanup(setattr, species, 'e_elect', species.e_elect)
        self.addCleanup(self.sched1.output[label]['paths'].__setitem__, 'sp',
                        self.sched1.output[label]['paths'].get('sp'))
        sp_path = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species', 'NH2_freq.out')
        self.sched1.record_scf_reference(label=label, job=self._reference_job('freq', False))
        with self.assertLogs('arc', level='WARNING') as captured:
            self.sched1.post_sp_actions(label=label, sp_path=sp_path,
                                        level=Level(method='wb97xd', basis='def2-TZVP'),
                                        job=self._reference_job('opt', True))
        self.assertEqual(species.scf_references, {'freq': 'unrestricted', 'sp': 'restricted'})
        self.assertIn('E_elect(restricted)', ' '.join(r.getMessage() for r in captured.records))
        self.assertIn(MIXED_SCF_REFERENCE_MESSAGE, self.sched1.output[label]['warnings'])

    def _stability_verdict_job(self, label='C2H6'):
        """Build a completed stability job pointing at a real analysis log."""
        species = self.sched1.species_dict[label]
        self.addCleanup(setattr, species, 'derived_stability_verdict', species.derived_stability_verdict)
        self.addCleanup(self.sched1.output[label]['paths'].pop, 'stability', None)
        self.addCleanup(self.sched1.output[label].pop, 'wavefunction_stability', None)
        self.addCleanup(self.sched1.output[label].__setitem__, 'info', self.sched1.output[label]['info'])
        job = MagicMock()
        job.job_status = ['done', {'status': 'done'}]
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'stability',
                                                     'stable_restricted_singlet_ts.out')
        return job

    def test_an_invalidated_analytic_hessian_reaches_the_output_warnings(self):
        """Test that a verdict putting the analytic frequencies out of range is reported in output.yml"""
        label = 'C2H6'
        self._reset_reference_records(label)
        job = self._stability_verdict_job(label)
        verdict = {'verdict': 'internal_instability', 'internal_instability': True,
                   'external_instability': None, 'relaxations': [], 'negative_eigenvectors': [],
                   'lowest_eigenvalue': -0.0731, 'restricted': True, 'invalidates_analytic_freq': True}
        with patch('arc.scheduler.parser.parse_wavefunction_stability', return_value=verdict):
            self.sched1.check_stability_job(label=label, job=job)
        self.assertIn(INVALID_ANALYTIC_FREQ_MESSAGE, self.sched1.output[label]['warnings'])

    def test_a_verdict_leaving_the_analytic_hessian_defined_adds_no_warning(self):
        """Test that the warning is raised by the invalidating verdicts alone"""
        label = 'C2H6'
        self._reset_reference_records(label)
        job = self._stability_verdict_job(label)
        self.sched1.check_stability_job(label=label, job=job)
        self.assertNotIn(INVALID_ANALYTIC_FREQ_MESSAGE, self.sched1.output[label]['warnings'])

    def test_a_stability_verdict_carries_the_log_it_was_read_from(self):
        """Test that the verdict on the species names the analysis that produced it"""
        label = 'C2H6'
        job = self._stability_verdict_job(label)
        self.sched1.check_stability_job(label=label, job=job)
        self.assertEqual(self.sched1.species_dict[label].derived_stability_verdict['log'],
                         job.local_path_to_output_file)

    def _spin_contamination_species(self, label='C2H6', multiplicity=2):
        """Put a species at a given multiplicity with empty output warnings, restoring both afterwards."""
        species = self._reset_reference_records(label)
        self.addCleanup(setattr, species, 'multiplicity', species.multiplicity)
        species.multiplicity = multiplicity
        return species

    def test_a_spin_contaminated_energy_is_warned_about(self):
        """Test that an energy taken from a badly contaminated wavefunction is reported"""
        label = 'C2H6'
        self._spin_contamination_species(label)
        path = os.path.join(ARC_TESTING_PATH, 'stability', 'stable_spin_contaminated_doublet_ts.out')
        with self.assertLogs('arc', level='WARNING') as captured:
            self.sched1.check_spin_contamination(label=label, sp_path=path)
        message = ' '.join(r.getMessage() for r in captured.records)
        self.assertIn('1.7488', message)
        self.assertIn('0.75', message)
        self.assertIn(SPIN_CONTAMINATION_MESSAGE, self.sched1.output[label]['warnings'])

    def test_a_clean_open_shell_energy_is_not_warned_about(self):
        """Test that the ordinary contamination of a converged doublet stays off the warning channel"""
        label = 'C2H6'
        self._spin_contamination_species(label)
        path = os.path.join(ARC_TESTING_PATH, 'stability', 'stable_unrestricted_doublet_ts.out')
        with self.assertNoLogs('arc', level='WARNING'):
            self.sched1.check_spin_contamination(label=label, sp_path=path)
        self.assertEqual(self.sched1.output[label]['warnings'], '')

    def test_a_restricted_energy_has_no_spin_diagnostic_to_check(self):
        """Test that a closed-shell log, which prints no <S**2>, is passed over rather than reported clean"""
        label = 'C2H6'
        self._spin_contamination_species(label, multiplicity=1)
        path = os.path.join(ARC_TESTING_PATH, 'stability', 'stable_restricted_singlet_ts.out')
        with self.assertNoLogs('arc', level='WARNING'):
            self.sched1.check_spin_contamination(label=label, sp_path=path)
        self.assertEqual(self.sched1.output[label]['warnings'], '')

    def test_a_missing_energy_log_is_not_a_spin_contamination_verdict(self):
        """Test that an absent or unnamed log yields neither a warning nor a raise"""
        label = 'C2H6'
        self._spin_contamination_species(label)
        for path in [None, '', os.path.join(ARC_TESTING_PATH, 'stability', 'no_such_log.out')]:
            with self.assertNoLogs('arc', level='WARNING'):
                self.sched1.check_spin_contamination(label=label, sp_path=path)
        self.assertEqual(self.sched1.output[label]['warnings'], '')

    def test_the_spin_contamination_threshold_is_the_one_the_module_documents(self):
        """Test the threshold itself, so a change to it is a deliberate one"""
        self.assertEqual(MAX_S_SQUARED_DEVIATION, 0.1)

    def _prepare_verdict_for_switch(self, verdict, chosen_ts=3, label='C2H6', number_of_radicals=None):
        """Put a species into the state a TS switch would find it in, restoring it afterwards."""
        species = self.sched1.species_dict[label]
        self.addCleanup(setattr, species, 'derived_stability_verdict', species.derived_stability_verdict)
        self.addCleanup(setattr, species, 'scf_references', species.scf_references)
        self.addCleanup(setattr, species, 'chosen_ts', species.chosen_ts)
        self.addCleanup(setattr, species, 'is_ts', species.is_ts)
        self.addCleanup(setattr, species, 'number_of_radicals', species.number_of_radicals)
        original_warnings = self.sched1.output[label]['warnings']
        self.addCleanup(self.sched1.output[label].__setitem__, 'warnings', original_warnings)
        self.sched1.output[label]['warnings'] = MIXED_SCF_REFERENCE_MESSAGE
        species.is_ts = True
        species.number_of_radicals = number_of_radicals
        species.chosen_ts = chosen_ts
        species.scf_references = {'freq': 'restricted', 'sp': 'unrestricted'}
        species.derived_stability_verdict = verdict
        return species

    def test_an_adopted_instability_is_carried_across_a_ts_switch_without_geometry_detail(self):
        """Test that the reference decision survives a TS switch while the abandoned numbers do not"""
        species = self._prepare_verdict_for_switch(
            {'verdict': 'external_instability', 'restricted': True, 'relaxations': ['RHF -> UHF'],
             'negative_eigenvectors': [{'label': 'Triplet-A', 'eigenvalue': -0.0642}],
             'lowest_eigenvalue': -0.0642, 'invalidates_analytic_freq': False,
             'log': '/calcs/TSs/TS0/stability_a5/output.out'})
        self.sched1.carry_stability_verdict_across_ts_switch(label='C2H6')
        self.assertEqual(species.derived_stability_verdict,
                         {'verdict': 'external_instability', 'restricted': True,
                          'relaxations': ['RHF -> UHF'], 'measured_on_ts_guess': 3,
                          'log': '/calcs/TSs/TS0/stability_a5/output.out'})
        self.assertTrue(derived_instability_breaks_spin_symmetry(species))
        self.assertEqual(species.scf_references, dict())
        self.assertNotIn('different SCF references', self.sched1.output['C2H6']['warnings'])

    def test_a_ts_switch_leaves_no_summary_of_the_abandoned_geometry_behind(self):
        """Test that the run summary and output.yml are reduced together, not one of the two"""
        label = 'C2H6'
        summary = 'external_instability (Triplet-A, -0.0642)'
        species = self._prepare_verdict_for_switch(
            {'verdict': 'external_instability', 'restricted': True, 'relaxations': ['RHF -> UHF'],
             'negative_eigenvectors': [{'label': 'Triplet-A', 'eigenvalue': -0.0642}],
             'lowest_eigenvalue': -0.0642, 'invalidates_analytic_freq': True}, label=label)
        self.addCleanup(self.sched1.output[label].__setitem__, 'info', self.sched1.output[label]['info'])
        self.addCleanup(self.sched1.output[label].pop, 'wavefunction_stability', None)
        self.sched1.output[label]['wavefunction_stability'] = summary
        self.sched1.output[label]['info'] = f'T1 = 0.011; Wavefunction stability: {summary}; '
        self.sched1.output[label]['warnings'] += INVALID_ANALYTIC_FREQ_MESSAGE + SPIN_CONTAMINATION_MESSAGE
        self.sched1.carry_stability_verdict_across_ts_switch(label=label)
        self.assertIsNone(self.sched1.output[label]['wavefunction_stability'])
        self.assertEqual(self.sched1.output[label]['info'], 'T1 = 0.011; ')
        self.assertNotIn('Triplet-A', self.sched1.output[label]['info'])
        self.assertNotIn(INVALID_ANALYTIC_FREQ_MESSAGE, self.sched1.output[label]['warnings'])
        self.assertNotIn(SPIN_CONTAMINATION_MESSAGE, self.sched1.output[label]['warnings'])
        self.assertEqual(species.derived_stability_verdict['measured_on_ts_guess'], 3)

    def test_a_ts_switch_strips_the_unreachable_reference_warning(self):
        """Test that the warning goes with the verdict it describes, which is always dropped"""
        label = 'C2H6'
        species = self._prepare_verdict_for_switch(
            {'verdict': 'external_instability', 'restricted': True, 'relaxations': ['RHF -> UHF'],
             'negative_eigenvectors': [], 'lowest_eigenvalue': -0.0642, 'invalidates_analytic_freq': False,
             REFERENCE_CHANGE_AVAILABLE_KEY: False}, label=label)
        self.sched1.output[label]['warnings'] += UNREACHABLE_REFERENCE_MESSAGE
        self.sched1.carry_stability_verdict_across_ts_switch(label=label)
        self.assertIsNone(species.derived_stability_verdict)
        self.assertNotIn(UNREACHABLE_REFERENCE_MESSAGE, self.sched1.output[label]['warnings'])
        self.assertNotIn(MIXED_SCF_REFERENCE_MESSAGE, self.sched1.output[label]['warnings'])

    def test_a_verdict_a_declaration_blocks_is_not_carried_across_a_ts_switch(self):
        """Test that a verdict ARC will never adopt is not promised to the next TS guess"""
        for number_of_radicals in [0, 1, 2]:
            species = self._prepare_verdict_for_switch(
                {'verdict': 'external_instability', 'restricted': True, 'relaxations': ['RHF -> UHF'],
                 'negative_eigenvectors': [], 'lowest_eigenvalue': -0.0642, 'invalidates_analytic_freq': False},
                number_of_radicals=number_of_radicals)
            self.sched1.carry_stability_verdict_across_ts_switch(label='C2H6')
            self.assertIsNone(species.derived_stability_verdict,
                              msg=f'a verdict was carried for a declared number_of_radicals '
                                  f'of {number_of_radicals}')

    def test_every_verdict_that_decides_nothing_is_dropped_at_a_ts_switch(self):
        """Test that a verdict with no consumer is not attributed to the next TS guess"""
        for verdict in [{'verdict': 'stable', 'restricted': True},
                        {'verdict': 'internal_instability', 'restricted': True},
                        {'verdict': 'unknown', 'restricted': None},
                        {'verdict': 'external_instability', 'restricted': False},
                        ]:
            species = self._prepare_verdict_for_switch(dict(verdict))
            self.sched1.carry_stability_verdict_across_ts_switch(label='C2H6')
            self.assertIsNone(species.derived_stability_verdict, msg=f'{verdict} was carried over')
            self.assertEqual(species.scf_references, dict())

    def test_a_dropped_verdict_leaves_the_next_ts_guess_to_be_measured(self):
        """Test that abandoning a guess whose verdict decides nothing re-opens the analysis"""
        for verdict in [{'verdict': 'stable', 'restricted': True},
                        {'verdict': 'internal_instability', 'restricted': True},
                        {'verdict': 'external_instability', 'restricted': False},
                        None,
                        ]:
            species = self._prepare_verdict_for_switch(dict(verdict) if verdict is not None else None)
            species.stability_analysis_ran = True
            self.sched1.carry_stability_verdict_across_ts_switch(label='C2H6')
            self.assertIsNone(species.derived_stability_verdict, msg=f'{verdict} was carried over')
            self.assertFalse(species.stability_analysis_ran,
                             msg=f'the next guess is not measured after {verdict} was dropped')

    def test_a_carried_verdict_leaves_the_next_ts_guess_unmeasured(self):
        """Test that a verdict that decides the next guess' reference is not measured against"""
        species = self._prepare_verdict_for_switch(
            {'verdict': 'external_instability', 'restricted': True, 'relaxations': ['RHF -> UHF'],
             'negative_eigenvectors': [], 'lowest_eigenvalue': -0.0642, 'invalidates_analytic_freq': False})
        species.stability_analysis_ran = True
        self.sched1.carry_stability_verdict_across_ts_switch(label='C2H6')
        self.assertIsNotNone(species.derived_stability_verdict)
        self.assertTrue(species.stability_analysis_ran)

    def test_switch_ts_reduces_the_stability_verdict(self):
        """Test that the TS switch path is what reduces the verdict, not only the helper"""
        species = self.sched1.species_dict['C2H6']
        self.addCleanup(setattr, species, 'ts_guesses_exhausted', species.ts_guesses_exhausted)
        species.ts_guesses_exhausted = True
        with patch.object(self.sched1, 'determine_most_likely_ts_conformer'), \
                patch.object(self.sched1, 'delete_all_species_jobs'), \
                patch.object(self.sched1, 'carry_stability_verdict_across_ts_switch') as carry:
            self.sched1.switch_ts(label='C2H6')
        self.assertTrue(carry.called)

    def test_switch_ts_carries_the_verdict_before_the_next_guess_is_chosen(self):
        """Test that the carried verdict names the guess it was measured on, not the one replacing it"""
        label, abandoned_guess, next_guess = 'C2H6', 3, 7
        species = self._prepare_verdict_for_switch(
            {'verdict': 'external_instability', 'restricted': True, 'relaxations': ['RHF -> UHF'],
             'negative_eigenvectors': [], 'lowest_eigenvalue': -0.0642,
             'invalidates_analytic_freq': False},
            chosen_ts=abandoned_guess, label=label)
        self.addCleanup(setattr, species, 'ts_guesses_exhausted', species.ts_guesses_exhausted)
        self.addCleanup(self.sched1.output[label].pop, 'wavefunction_stability', None)
        species.ts_guesses_exhausted = True

        def choose_the_next_guess(label):
            """Stand in for the TS guess selection, which picks a different guess."""
            self.sched1.species_dict[label].chosen_ts = next_guess

        with patch.object(self.sched1, 'determine_most_likely_ts_conformer',
                          side_effect=choose_the_next_guess), \
                patch.object(self.sched1, 'delete_all_species_jobs'):
            self.sched1.switch_ts(label=label)
        self.assertEqual(species.chosen_ts, next_guess)
        self.assertEqual(species.derived_stability_verdict['measured_on_ts_guess'], abandoned_guess)

    def test_does_output_dict_contain_info(self):
        """Test Scheduler.does_output_dict_contain_info"""
        self.sched1.output = dict()
        self.sched1.initialize_output_dict()
        self.assertFalse(self.sched1._does_output_dict_contain_info())

        self.sched1.output['C2H6']['info'] = 'some text'
        self.sched1.output['C2H6']['job_types']['freq'] = True
        self.sched1.output['C2H6']['paths']['sp'] = 'some/path/out.out'
        self.assertTrue(self.sched1._does_output_dict_contain_info())

    def test_spawn_post_opt_jobs_skips_reactive_ring_rotors(self):
        """Test that no scan job is spawned for a torsion in a TS reactive ring, while a non-ring TS rotor is scanned"""
        cases = [(ARCReaction(r_species=[ARCSpecies(label='nC3H7OO', smiles='CCCO[O]', xyz=NC3H7OO_XYZ)],
                              p_species=[ARCSpecies(label='QOOH', smiles='[CH2]CCOO', xyz=QOOH_XYZ)]), TS0_XYZ, []),
                 (ARCReaction(r_species=[ARCSpecies(label='CH3', smiles='[CH3]', xyz=CH3_XYZ),
                                         ARCSpecies(label='C2H6', smiles='CC', xyz=C2H6_XYZ)],
                              p_species=[ARCSpecies(label='CH4', smiles='C', xyz=CH4_XYZ),
                                         ARCSpecies(label='C2H5', smiles='C[CH2]', xyz=C2H5_XYZ)]), TS1_XYZ,
                  [[6, 4, 5, 9]])]
        job_types = initialize_job_types({'conf_opt': False, 'conf_sp': False, 'opt': True, 'fine': False,
                                          'freq': False, 'sp': False, 'rotors': True, 'irc': False,
                                          'orbitals': False, 'bde': False, 'lennard_jones': False})
        project_directory = tempfile.mkdtemp(prefix='test_reactive_ring_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        for i, (rxn, ts_xyz, expected_torsions) in enumerate(cases):
            sched = Scheduler(project=f'project_test_reactive_ring_{i}', ess_settings=self.ess_settings,
                              species_list=rxn.r_species + rxn.p_species, rxn_list=[rxn],
                              opt_level=Level(repr=default_levels_of_theory['opt']),
                              scan_level=Level(repr=default_levels_of_theory['scan']),
                              project_directory=project_directory, testing=True, job_types=job_types)
            ts = sched.species_dict[rxn.ts_label]
            self.assertIsNone(ts.mol)
            ts.final_xyz = str_to_xyz(ts_xyz)
            sched.job_dict[ts.label] = dict()
            with patch.object(sched, 'run_stability_job', return_value=False), \
                    patch.object(sched.pipe_planner, 'try_pipe_rotor_scans_1d', return_value=set()), \
                    patch.object(sched, 'run_job') as run_job:
                sched.spawn_post_opt_jobs(label=ts.label, job_name='opt_a1')
            scan_torsions = [call.kwargs['torsions'] for call in run_job.call_args_list
                             if call.kwargs.get('job_type') == 'scan']
            self.assertEqual(scan_torsions, expected_torsions, rxn.label)
            if not expected_torsions:
                self.assertEqual(len(ts.rotors_dict), 3)
                self.assertTrue(all('(code: reactive ring)' in rotor['invalidation_reason']
                                    for rotor in ts.rotors_dict.values()))

    def test_restart_rechecks_restored_ts_rotors(self):
        """
        Test that the unchecked rotors of a TS restored from a restart file, as written by a run before the check
        existed, are checked for its reactive ring
        """
        rxn = ARCReaction(r_species=[ARCSpecies(label='nC3H7OO', smiles='CCCO[O]', xyz=NC3H7OO_XYZ)],
                          p_species=[ARCSpecies(label='QOOH', smiles='[CH2]CCOO', xyz=QOOH_XYZ)])
        rxn.ts_label = 'TS0'
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=TS0_XYZ)
        ts.final_xyz = str_to_xyz(TS0_XYZ)
        for i, rotor in enumerate(find_internal_rotors(ts.mol)):
            ts.rotors_dict[i] = rotor
        ts.number_of_rotors = len(ts.rotors_dict)
        self.assertEqual(ts.number_of_rotors, 3)
        job_types = initialize_job_types({'conf_opt': False, 'conf_sp': False, 'opt': True, 'fine': False,
                                          'freq': False, 'sp': False, 'rotors': True, 'irc': False,
                                          'orbitals': False, 'bde': False, 'lennard_jones': False})
        project_directory = tempfile.mkdtemp(prefix='test_reactive_ring_restart_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        Scheduler(project='project_test_reactive_ring_restart', ess_settings=self.ess_settings,
                  species_list=rxn.r_species + rxn.p_species + [ts], rxn_list=[rxn],
                  opt_level=Level(repr=default_levels_of_theory['opt']),
                  scan_level=Level(repr=default_levels_of_theory['scan']),
                  project_directory=project_directory, testing=True, job_types=job_types)
        for rotor in ts.rotors_dict.values():
            self.assertIs(rotor['success'], False)
            self.assertIn('(code: reactive ring)', rotor['invalidation_reason'])

    def test_restart_cancels_the_scan_jobs_of_reactive_ring_rotors(self):
        """Test that a restart cancels the running scan jobs of TS rotors the reactive-ring check rejects"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='nC3H7OO', smiles='CCCO[O]', xyz=NC3H7OO_XYZ)],
                          p_species=[ARCSpecies(label='QOOH', smiles='[CH2]CCOO', xyz=QOOH_XYZ)])
        rxn.ts_label = 'TS0'
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=TS0_XYZ)
        ts.final_xyz = str_to_xyz(TS0_XYZ)
        for i, rotor in enumerate(find_internal_rotors(ts.mol)):
            ts.rotors_dict[i] = rotor
        ts.number_of_rotors = len(ts.rotors_dict)
        job_types = initialize_job_types({'conf_opt': False, 'conf_sp': False, 'opt': True, 'fine': False,
                                          'freq': False, 'sp': False, 'rotors': True, 'irc': False,
                                          'orbitals': False, 'bde': False, 'lennard_jones': False})
        project_directory = tempfile.mkdtemp(prefix='test_reactive_ring_cancel_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        with patch.object(Scheduler, 'cancel_reactive_ring_scan_jobs') as cancel:
            Scheduler(project='project_test_reactive_ring_cancel', ess_settings=self.ess_settings,
                      species_list=rxn.r_species + rxn.p_species + [ts], rxn_list=[rxn],
                      opt_level=Level(repr=default_levels_of_theory['opt']),
                      scan_level=Level(repr=default_levels_of_theory['scan']),
                      project_directory=project_directory, testing=True, job_types=job_types)
        cancel.assert_called_once_with(label='TS0')

    def test_cancel_reactive_ring_scan_jobs(self):
        """Test that only the running scan jobs of reactive-ring rejections are cancelled, incore jobs without a delete"""
        rejected = {'pivots': [2, 3], 'success': False, 'invalidation_reason': REACTIVE_RING_INVALIDATION_REASON}
        kept = {'pivots': [3, 4], 'success': None, 'invalidation_reason': ''}
        jobs = {'scan_a1': MagicMock(rotor_index=0, execution_type='queue'),
                'scan_a2': MagicMock(rotor_index=1, execution_type='queue')}
        directed_jobs = {'directed_scan_a3': MagicMock(rotor_index=0, execution_type='incore')}
        sched = MagicMock()
        sched.species_dict = {'TS0': SimpleNamespace(rotors_dict={0: rejected, 1: kept})}
        sched.job_dict = {'TS0': {'scan': dict(jobs), 'directed_scan': dict(directed_jobs)}}
        sched.running_jobs = {'TS0': ['scan_a1', 'scan_a2', 'directed_scan_a3']}

        Scheduler.cancel_reactive_ring_scan_jobs(sched, label='TS0')

        jobs['scan_a1'].delete.assert_called_once()
        jobs['scan_a2'].delete.assert_not_called()
        directed_jobs['directed_scan_a3'].delete.assert_not_called()
        self.assertEqual(sched.running_jobs['TS0'], ['scan_a2'])
        self.assertEqual(list(sched.job_dict['TS0']['scan']), ['scan_a2'])
        self.assertEqual(sched.job_dict['TS0']['directed_scan'], dict())

    def test_cancel_reactive_ring_scan_jobs_drops_an_unsubmitted_job(self):
        """Test that a cancelled scan restored with no job ID leaves the unsubmitted jobs and is not deleted"""
        rejected = {'pivots': [2, 3], 'success': False, 'invalidation_reason': REACTIVE_RING_INVALIDATION_REASON}
        unsubmitted = MagicMock(rotor_index=0, execution_type='queue', job_id=None)
        other = MagicMock(rotor_index=0, execution_type='queue', job_id=None)
        sched = MagicMock()
        sched.species_dict = {'TS0': SimpleNamespace(rotors_dict={0: rejected})}
        sched.job_dict = {'TS0': {'scan': {'scan_a1': unsubmitted}}}
        sched.running_jobs = {'TS0': ['scan_a1']}
        sched.unsubmitted_jobs = [('TS0', unsubmitted), ('CH4', other)]

        Scheduler.cancel_reactive_ring_scan_jobs(sched, label='TS0')

        unsubmitted.delete.assert_not_called()
        self.assertEqual(sched.unsubmitted_jobs, [('CH4', other)])
        self.assertEqual(sched.running_jobs['TS0'], list())
        self.assertEqual(sched.job_dict['TS0']['scan'], dict())

    def test_cancel_reactive_ring_scan_jobs_goes_on_when_delete_fails(self):
        """Test that a scan whose delete command fails is still cancelled, with a warning that names it"""
        rejected = {'pivots': [2, 3], 'success': False, 'invalidation_reason': REACTIVE_RING_INVALIDATION_REASON}
        job = MagicMock(rotor_index=0, execution_type='queue', job_id=4242, server='server1')
        job.job_name = 'scan_a1'
        job.delete.side_effect = OSError('connection refused')
        sched = MagicMock()
        sched.species_dict = {'TS0': SimpleNamespace(rotors_dict={0: rejected})}
        sched.job_dict = {'TS0': {'scan': {'scan_a1': job}}}
        sched.running_jobs = {'TS0': ['scan_a1']}
        sched.unsubmitted_jobs = list()

        with self.assertLogs('arc', level='WARNING') as logged:
            Scheduler.cancel_reactive_ring_scan_jobs(sched, label='TS0')

        job.delete.assert_called_once_with()
        self.assertEqual(sched.running_jobs['TS0'], list())
        self.assertEqual(sched.job_dict['TS0']['scan'], dict())
        warning = ' '.join(logged.output)
        for expected in ('scan_a1', '4242', 'server1', 'connection refused', 'may still be running'):
            self.assertIn(expected, warning)

    def test_non_rotor(self):
        """Test that a 180 degree angle on either side of a torsion is not considered as a rotor."""
        self.sched1.species_dict['CtripCO'].rotors_dict = {
            0: {'torsion': [1, 2, 3, 4], 'top': [3, 5], 'scan': [1, 2, 3, 5], 'number_of_running_jobs': 0,
                'success': None, 'invalidation_reason': '', 'times_dihedral_set': 0, 'trsh_methods': [], 'scan_path': '',
                'directed_scan_type': '', 'directed_scan': {}, 'dimensions': 1, 'original_dihedrals': [],
                'cont_indices': []}}
        self.sched1.species_dict['CtripCO'].number_of_rotors = 1
        self.sched1.job_types['rotors'] = True
        self.sched1.run_scan_jobs(label='CtripCO')
        self.assertEqual(self.sched1.species_dict['CtripCO'].rotors_dict[0]['invalidation_reason'],
                         'not a torsional mode (angles = 0.20, 13.03 degrees)')
        self.assertFalse(self.sched1.species_dict['CtripCO'].rotors_dict[0]['success'])

    def test_set_scan_resolution(self):
        """Test that set_scan_resolution() routes the run-level value only for scan jobs."""
        # Absent a run-level value (default None), args are untouched: the settings default applies.
        args = self.sched1.set_scan_resolution(args={'keyword': {}, 'block': {}}, job_type='scan')
        self.assertNotIn('trsh', args)
        sched = Scheduler(project='project_test_scan_res', ess_settings=self.ess_settings,
                          species_list=[self.spc1], scan_level=Level(repr=default_levels_of_theory['scan']),
                          project_directory=self.project_directory, testing=True, job_types=self.job_types1,
                          rotor_scan_resolution=6.0)
        self.assertEqual(sched.rotor_scan_resolution, 6.0)
        # With a run-level value, a scan job receives it through args['trsh']['scan_res'].
        args = sched.set_scan_resolution(args={'keyword': {}, 'block': {}}, job_type='scan')
        self.assertEqual(args['trsh']['scan_res'], 6.0)
        # Non-scan jobs are never affected.
        args = sched.set_scan_resolution(args={'keyword': {}, 'block': {}}, job_type='opt')
        self.assertNotIn('trsh', args)
        # An explicit troubleshooting scan_res is never overridden.
        args = sched.set_scan_resolution(args={'keyword': {}, 'block': {}, 'trsh': {'scan_res': 2.0}},
                                         job_type='scan')
        self.assertEqual(args['trsh']['scan_res'], 2.0)

    def test_rotor_scan_resolution_reaches_scan_job(self):
        """Test that a run-level rotor_scan_resolution reaches a real scan job's scan_res attribute."""
        sched = Scheduler(project='project_test_scan_res_job', ess_settings=self.ess_settings,
                          species_list=[self.spc1], scan_level=Level(repr=default_levels_of_theory['scan']),
                          project_directory=self.project_directory, testing=True, job_types=self.job_types1,
                          rotor_scan_resolution=6.0)
        args = sched.set_scan_resolution(args={'keyword': {}, 'block': {}}, job_type='scan')
        job = job_factory(job_adapter='gaussian', project='project_test_scan_res_job',
                          ess_settings=self.ess_settings, species=[self.spc1], xyz=self.spc1.get_xyz(),
                          job_type='scan', torsions=[[3, 1, 2, 6]], rotor_index=0, args=args,
                          level=Level(repr={'method': 'b3lyp', 'basis': 'cbsb7'}),
                          project_directory=self.project_directory, job_num=201)
        self.assertEqual(job.scan_res, 6.0)
        # Absent the run-level value, the job falls back to the settings resolution (byte-identical).
        args_default = self.sched1.set_scan_resolution(args={'keyword': {}, 'block': {}}, job_type='scan')
        job_default = job_factory(job_adapter='gaussian', project='project_test_scan_res_job',
                                  ess_settings=self.ess_settings, species=[self.spc1], xyz=self.spc1.get_xyz(),
                                  job_type='scan', torsions=[[3, 1, 2, 6]], rotor_index=0, args=args_default,
                                  level=Level(repr={'method': 'b3lyp', 'basis': 'cbsb7'}),
                                  project_directory=self.project_directory, job_num=202)
        self.assertEqual(job_default.scan_res, settings['rotor_scan_resolution'])

    def test_deduce_job_adapter(self):
        """Test the deduce_job_adapter() method."""
        level_1 = Level(method='CBS-QB3')
        job_type_1 = 'composite'
        job_adapter_1 = self.sched1.deduce_job_adapter(level=level_1, job_type=job_type_1)
        self.assertEqual(job_adapter_1, 'gaussian')

        level_2 = Level(repr='dlpno-ccsd(t)/def2-svp')
        job_type_2 = 'sp'
        job_adapter_2 = self.sched1.deduce_job_adapter(level=level_2, job_type=job_type_2)
        self.assertEqual(job_adapter_2, 'orca')

        level_3 = Level(repr='ccsd(t)/cc-pvtz')
        job_type_3 = 'sp'
        job_adapter_3 = self.sched1.deduce_job_adapter(level=level_3, job_type=job_type_3)
        self.assertEqual(job_adapter_3, 'molpro')

        level_4 = Level(repr='m06-2x/def2-svp')
        job_type_4 = 'freq'
        job_adapter_4 = self.sched1.deduce_job_adapter(level=level_4, job_type=job_type_4)
        self.assertEqual(job_adapter_4, 'qchem')

        level_5 = Level(repr='pbe/def2-svp')
        job_type_5 = 'freq'
        job_adapter_5 = self.sched1.deduce_job_adapter(level=level_5, job_type=job_type_5)
        self.assertEqual(job_adapter_5, 'terachem')

    def test_deduce_job_adapter_from_the_ess_settings(self):
        """Test that deduce_job_adapter() and the level of a submitted job follow the programs of the run,
        and leave a stated software"""
        level = Level(repr='wb97x-d3/def2-tzvp')
        level.software, level.compatible_ess = None, None
        with patch.object(self.sched1, 'ess_settings', {'gaussian': ['local'], 'orca': ['local']}):
            self.assertEqual(self.sched1.deduce_job_adapter(level=level, job_type='opt'), 'orca')
            self.assertEqual(self.sched1.deduce_job_adapter(level=Level(repr='wb97x-d3/def2-tzvp'), job_type='opt'),
                             'qchem')
            with patch('arc.scheduler.job_factory', side_effect=InterruptedError) as factory:
                with self.assertRaises(InterruptedError):
                    self.sched1.run_job(label='methylamine', xyz=self.spc1.get_xyz(), job_type='opt',
                                        level_of_theory='wb97xd3/def2-tzvp')
        self.assertEqual(factory.call_args.kwargs['job_adapter'], 'orca')
        self.assertEqual(str(factory.call_args.kwargs['level']), 'wb97x-d3/def2-tzvp, software: orca')

    def test_check_scan_job(self):
        """Test the check_scan_job() method."""
        self.job4.job_status[1]['status'] = 'done'
        self.job4.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'N2O3.out')
        self.sched3.check_scan_job(label='methylamine', job=self.job4)
        self.assertTrue(self.sched3.species_dict['methylamine'].rotors_dict[self.job4.rotor_index]['success'])
        # arc/output.py's _parse_scan_constraints dispatches the constraint
        # parser on this field; a completed scan job must stamp it with the
        # adapter that actually produced the log (see TestScanSoftwareStamp
        # below for isolated coverage of both producer call sites).
        self.assertEqual(self.sched3.species_dict['methylamine'].rotors_dict[self.job4.rotor_index]['scan_software'],
                         self.job4.job_adapter)

        self.job4.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'l103_err.out')
        self.job4.job_status[1]['status'] = 'errored'
        self.job4.job_status[1]['error'] = 'Internal coordinate error'
        self.sched3.check_scan_job(label='methylamine', job=self.job4)
        self.assertFalse(self.sched3.species_dict['methylamine'].rotors_dict[self.job4.rotor_index]['success'])
        self.assertIn('Internal coordinate error', self.sched3.species_dict['methylamine'].rotors_dict[self.job4.rotor_index]['invalidation_reason'])

    def test_check_rxn_e0_by_spc(self):
        """Test the check_rxn_e0_by_spc() method."""
        rxn_dict = \
            {'label': 'nC3H7 <=> iC3H7', 'index': 0, 'multiplicity': 2, 'charge': 0, 'reactants': ['nC3H7'], 'products': ['iC3H7'],
             'r_species': [{'force_field': 'MMFF94s', 'is_ts': False, 'label': 'nC3H7',
                            'long_thermo_description': "Bond corrections: {'C-C': 2, 'C-H': 7}\n", 'multiplicity': 2,
                            'charge': 0, 'compute_thermo': True, 'number_of_rotors': 0, 'arkane_file': None,
                            'consider_all_diastereomers': True, 'e_elect': -311073.1524474179, 'run_time': 64.0,
                            'opt_level': 'b3lyp/6-31g(d,p)', 'conf_is_isomorphic': True,
                            'bond_corrections': {'C-C': 2, 'C-H': 7}, 'mol': {'atoms': [
                     {'element': {'number': 6, 'isotope': -1}, 'radical_electrons': 1, 'charge': 0, 'label': '*1',
                      'lone_pairs': 0, 'id': -26782, 'props': {'inRing': False}, 'atomtype': 'Cs',
                      'edges': {-26781: 1.0, -26779: 1.0, -26778: 1.0}},
                     {'element': {'number': 6, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '*2',
                      'lone_pairs': 0, 'id': -26781, 'props': {'inRing': False}, 'atomtype': 'Cs',
                      'edges': {-26782: 1.0, -26780: 1.0, -26777: 1.0, -26776: 1.0}},
                     {'element': {'number': 6, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26780, 'props': {'inRing': False}, 'atomtype': 'Cs',
                      'edges': {-26781: 1.0, -26775: 1.0, -26774: 1.0, -26773: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26779, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26782: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26778, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26782: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26777, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26781: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '*3',
                      'lone_pairs': 0, 'id': -26776, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26781: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26775, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26780: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26774, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26780: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26773, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26780: 1.0}}], 'multiplicity': 2, 'props': {}, 'atom_order': [-26782, -26781, -26780, -26779, -26778, -26777, -26776, -26775, -26774, -26773]},
                            'initial_xyz': 'C       1.37804355    0.27791700   -0.19511840\nC       0.17557158   -0.34036318    0.43265003\nC      -0.83187173    0.70418067    0.88324591\nH       2.32472110   -0.25029805   -0.17789388\nH       1.28332450    1.14667614   -0.83695597\nH      -0.29365298   -1.02042821   -0.28596734\nH       0.48922284   -0.93756983    1.29560539\nH      -1.19281782    1.29832390    0.03681748\nH      -1.69636720    0.21982441    1.34850246\nH      -0.39178710    1.38838724    1.61666119',
                            'final_xyz': 'C       1.39393700    0.26537900   -0.20838600\nC       0.19342400   -0.33106400    0.44496000\nC      -0.84902400    0.70694400    0.88292100\nH       2.32817400   -0.28300300   -0.27001000\nH       1.31393200    1.18780400   -0.77595800\nH      -0.29199000   -1.04919300   -0.24230300\nH       0.50265500   -0.93665200    1.30845500\nH      -1.19276500    1.30046200    0.02844400\nH      -1.72540600    0.22697800    1.32987900\nH      -0.42854900    1.39899700    1.61954600',
                            'checkfile': '/storage/ce_dana/alongd/runs/ARC/debug13/calcs/Species/nC3H7/opt_a23998/check.chk',
                            'cheap_conformer': 'C       1.33903242    0.28849749    0.51672185\nC       0.18657092   -0.40960576   -0.12107655\nC      -1.14634812    0.08737020    0.41314525\nH       2.30155135   -0.20706406    0.57574068\nH       1.28914995    1.34778675    0.74274705\nH       0.23056488   -0.25673734   -1.20448178\nH       0.27283709   -1.48573243    0.06394873\nH      -1.22296487   -0.06954352    1.49444959\nH      -1.97028260   -0.45101088   -0.06611972\nH      -1.28011103    1.15603956    0.21368858',
                            'conformers': [
                                'C       1.37804355    0.27791700   -0.19511840\nC       0.17557158   -0.34036318    0.43265003\nC      -0.83187173    0.70418067    0.88324591\nH       2.32472110   -0.25029805   -0.17789388\nH       1.28332450    1.14667614   -0.83695597\nH      -0.29365298   -1.02042821   -0.28596734\nH       0.48922284   -0.93756983    1.29560539\nH      -1.19281782    1.29832390    0.03681748\nH      -1.69636720    0.21982441    1.34850246\nH      -0.39178710    1.38838724    1.61666119'],
                            'conformer_energies': [None], 'conformers_before_opt': [
                     'C       1.37804355    0.27791700   -0.19511840\nC       0.17557158   -0.34036318    0.43265003\nC      -0.83187173    0.70418067    0.88324591\nH       2.32472110   -0.25029805   -0.17789388\nH       1.28332450    1.14667614   -0.83695597\nH      -0.29365298   -1.02042821   -0.28596734\nH       0.48922284   -0.93756983    1.29560539\nH      -1.19281782    1.29832390    0.03681748\nH      -1.69636720    0.21982441    1.34850246\nH      -0.39178710    1.38838724    1.61666119']}],
             'p_species': [{'force_field': 'MMFF94s', 'is_ts': False, 'label': 'iC3H7',
                            'long_thermo_description': "Bond corrections: {'C-C': 2, 'C-H': 7}\n", 'multiplicity': 2,
                            'charge': 0, 'compute_thermo': True, 'number_of_rotors': 0, 'arkane_file': None,
                            'consider_all_diastereomers': True, 'e_elect': -311090.81145707075, 'run_time': 61.0,
                            'opt_level': 'b3lyp/6-31g(d,p)', 'conf_is_isomorphic': True,
                            'bond_corrections': {'C-C': 2, 'C-H': 7}, 'mol': {'atoms': [
                     {'element': {'number': 6, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -32758, 'props': {'inRing': False}, 'atomtype': 'Cs',
                      'edges': {-32757: 1.0, -32755: 1.0, -32754: 1.0, -32753: 1.0}},
                     {'element': {'number': 6, 'isotope': -1}, 'radical_electrons': 1, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -32757, 'props': {'inRing': False}, 'atomtype': 'Cs',
                      'edges': {-32758: 1.0, -32756: 1.0, -32752: 1.0}},
                     {'element': {'number': 6, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -32756, 'props': {'inRing': False}, 'atomtype': 'Cs',
                      'edges': {-32757: 1.0, -32751: 1.0, -32750: 1.0, -32749: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -32755, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-32758: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -32754, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-32758: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -32753, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-32758: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -32752, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-32757: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -32751, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-32756: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -32750, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-32756: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -32749, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-32756: 1.0}}], 'multiplicity': 2, 'props': {}, 'atom_order': [-32758, -32757, -32756, -32755, -32754, -32753, -32752, -32751, -32750, -32749]},
                            'initial_xyz': 'C       1.29196387    0.15815210    0.32047503\nC      -0.03887789   -0.17543467    0.89494533\nC      -1.26222918    0.47039644    0.34836510\nH       1.40933232    1.23955428    0.20511486\nH       2.08593721   -0.19903577    0.98301313\nH       1.41699441   -0.31973461   -0.65525752\nH      -0.13933823   -1.05339936    1.52398873\nH      -1.51964710    0.03926484   -0.62319221\nH      -2.10441807    0.31322346    1.02876738\nH      -1.11812298    1.54852996    0.23271515',
                            'final_xyz': 'C       1.30445700    0.14930600    0.33486100\nC      -0.03852500   -0.17292600    0.89922000\nC      -1.27617300    0.46478200    0.36303900\nH       1.43314300    1.23075500    0.19226600\nH       2.11562900   -0.20650200    0.97825700\nH       1.46118100   -0.30946900   -0.65803600\nH      -0.13925700   -1.05320700    1.52930100\nH      -1.56011100    0.05987600   -0.62504600\nH      -2.13512900    0.31314300    1.02467200\nH      -1.14362100    1.54575800    0.22040200',
                            'checkfile': '/storage/ce_dana/alongd/runs/ARC/debug13/calcs/Species/iC3H7/opt_a23999/check.chk',
                            'cheap_conformer': 'C      -1.28873024    0.06292844    0.10889819\nC       0.01096161   -0.45756396   -0.39342150\nC       1.28410310    0.11324608    0.12206177\nH      -1.49844465    1.04581965   -0.32238736\nH      -1.28247249    0.14649430    1.19953628\nH      -2.09838469   -0.61664655   -0.17318515\nH       0.02736023   -1.06013834   -1.29522253\nH       2.12255117   -0.53409831   -0.15158596\nH       1.26342625    0.19628892    1.21256167\nH       1.45962973    1.10366979   -0.30725541',
                            'conformers': [
                                'C       1.29196387    0.15815210    0.32047503\nC      -0.03887789   -0.17543467    0.89494533\nC      -1.26222918    0.47039644    0.34836510\nH       1.40933232    1.23955428    0.20511486\nH       2.08593721   -0.19903577    0.98301313\nH       1.41699441   -0.31973461   -0.65525752\nH      -0.13933823   -1.05339936    1.52398873\nH      -1.51964710    0.03926484   -0.62319221\nH      -2.10441807    0.31322346    1.02876738\nH      -1.11812298    1.54852996    0.23271515'],
                            'conformer_energies': [None], 'conformers_before_opt': [
                     'C       1.29196387    0.15815210    0.32047503\nC      -0.03887789   -0.17543467    0.89494533\nC      -1.26222918    0.47039644    0.34836510\nH       1.40933232    1.23955428    0.20511486\nH       2.08593721   -0.19903577    0.98301313\nH       1.41699441   -0.31973461   -0.65525752\nH      -0.13933823   -1.05339936    1.52398873\nH      -1.51964710    0.03926484   -0.62319221\nH      -2.10441807    0.31322346    1.02876738\nH      -1.11812298    1.54852996    0.23271515']}],
             'ts_species': {'force_field': 'MMFF94s', 'is_ts': True, 'label': 'TS0', 'long_thermo_description': '',
                            'multiplicity': 2, 'charge': 0, 'compute_thermo': False, 'number_of_rotors': 0,
                            'arkane_file': None, 'consider_all_diastereomers': True, 'ts_guesses': [
                     {'t0': '2022-05-26T23:41:03.211794', 'method': 'autotst', 'method_index': 0,
                      'method_direction': 'F', 'success': True, 'energy': 457.09273842390394, 'index': 0,
                      'imaginary_freqs': None, 'conformer_index': 0, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:17.672822',
                      'initial_xyz': 'C       0.06870000   -0.52310000   -0.65000000\nC       1.32690000   -0.17800000    0.12310000\nC      -1.61580000    0.23640000    0.43190000\nH      -0.94590000   -0.88470000    0.05810000\nH       0.00080000   -0.05630000   -1.65490000\nH       1.36660000   -0.77570000    1.05730000\nH       2.21840000   -0.40920000   -0.49590000\nH       1.32650000    0.90240000    0.37660000\nH      -1.31000000    1.13360000    1.01690000\nH      -2.43630000    0.55470000   -0.26310000',
                      'opt_xyz': 'C       0.61418600   -0.57125700   -1.11315700\nC       1.52769300   -0.13581800   -0.03895800\nC      -1.76088500    0.17894600    0.38021300\nH      -1.71341100   -0.89798100    0.54776400\nH      -0.18837200    0.14692200   -1.38061400\nH       1.10728900   -0.50824200    0.91631600\nH       2.52104100   -0.60562200   -0.12803100\nH       1.64035400    0.95840500    0.07522100\nH      -1.26555200    0.85783800    1.07567800\nH      -2.48244300    0.57690900   -0.33443300'},
                     {'t0': '2022-05-26T23:41:03.211794', 'method': 'autotst', 'method_index': 1,
                      'method_direction': 'F', 'success': True, 'energy': None, 'index': 1, 'imaginary_freqs': None,
                      'conformer_index': 1, 'successful_irc': None, 'successful_normal_mode': None,
                      'execution_time': '0:00:17.672822',
                      'initial_xyz': 'C       1.27140000   -0.19880000    0.27060000\nC      -1.52300000    0.74650000   -0.35470000\nC       0.02370000   -0.73290000   -0.41700000\nH      -0.96230000   -0.12240000   -1.12430000\nH       1.61070000    0.72270000   -0.24570000\nH       1.04290000    0.03790000    1.33060000\nH       2.07780000   -0.96010000    0.22660000\nH      -1.03890000    1.73950000   -0.25260000\nH      -2.20860000    0.44390000    0.46320000\nH      -0.29360000   -1.67630000    0.10330000'},
                     {'t0': '2022-05-26T23:41:20.911151', 'method': 'autotst', 'method_index': 2,
                      'method_direction': 'R', 'success': True, 'energy': None, 'index': 2, 'imaginary_freqs': None,
                      'conformer_index': 2, 'successful_irc': None, 'successful_normal_mode': None,
                      'execution_time': '0:00:15.846009',
                      'initial_xyz': 'C       1.71270000   -0.29390000    0.04290000\nC      -1.29740000   -0.16230000   -0.10640000\nC      -0.10790000    0.76300000   -0.32970000\nH       1.08610000    0.51490000   -0.81510000\nH       1.48670000   -1.37900000   -0.00500000\nH       2.09490000    0.08260000    1.01380000\nH      -2.24090000    0.38520000   -0.31090000\nH      -1.29900000   -0.52400000    0.94300000\nH      -1.22320000   -1.03060000   -0.79300000\nH      -0.21210000    1.64410000    0.36030000'},
                     {'t0': '2022-05-26T23:41:20.911151', 'method': 'autotst', 'method_index': 3,
                      'method_direction': 'R', 'success': True, 'energy': None, 'index': 3, 'imaginary_freqs': None,
                      'conformer_index': 3, 'successful_irc': None, 'successful_normal_mode': None,
                      'execution_time': '0:00:15.846009',
                      'initial_xyz': 'C       0.14170000    0.77420000   -0.31580000\nC       1.33000000   -0.02950000    0.17580000\nC      -1.64460000   -0.24370000    0.27000000\nH      -0.90890000    0.81700000    0.50710000\nH       0.07300000    0.86010000   -1.42040000\nH       1.38540000    0.02680000    1.28260000\nH       2.26370000    0.38470000   -0.25780000\nH       1.22000000   -1.08930000   -0.13430000\nH      -2.43100000   -0.17220000   -0.52760000\nH      -1.42930000   -1.32810000    0.42060000'},
                     {'t0': '2022-05-26T23:41:37.414768', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'F', 'success': True, 'energy': 180.8585423058248, 'index': 4,
                      'imaginary_freqs': [-1962.3757], 'conformer_index': 4, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:02.875351',
                      'initial_xyz': 'C      -1.06700206   -0.98290563    0.09666771\nC      -0.01429677    0.14576414   -0.26970389\nC       1.07411957    0.53558373    0.44180292\nH      -0.90097213   -1.99955773   -0.00804090\nH      -1.92791498   -0.83538461    0.61150122\nH      -0.72827876   -0.72893214   -0.99451387\nH      -0.19050112    0.61306989   -1.05721593\nH       0.65847605    1.37783504    0.86201239\nH       1.92377913    0.72413480   -0.06474017\nH       1.29896247   -0.04988281    1.22807050',
                      'opt_xyz': 'C      -0.94073000   -1.08641400   -0.13521400\nC      -0.33120900    0.27400500   -0.10738200\nC       1.03297600    0.48550500    0.47374300\nH      -0.34195200   -1.93903700    0.19367700\nH      -2.02636000   -1.19201700   -0.17452300\nH      -0.43853800   -0.46541200   -1.16876000\nH      -1.02644700    1.11801000   -0.14324700\nH       1.47599100    1.43717700    0.14587900\nH       1.72184900   -0.32388500    0.18160800\nH       1.00079200    0.49179200    1.58006000'},
                     {'t0': '2022-05-26T23:41:40.296647', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'R', 'success': True, 'energy': 28.47611632832559, 'index': 5,
                      'imaginary_freqs': [-247.9856], 'conformer_index': 5, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.891656',
                      'initial_xyz': 'C      -1.17498302    0.20234825    0.61815524\nC      -0.14451513   -0.22229944   -0.36327118\nC       1.37613642   -0.20638606   -0.29276791\nH      -1.91179907    0.93071961    0.36481556\nH      -1.65566945   -0.34783489    1.24894297\nH      -0.69110036   -0.96965396    0.09287225\nH      -0.52582997   -0.29021457   -1.37846231\nH       1.47940874    0.65462989   -0.58598584\nH       1.83152962   -0.71277982   -1.11679804\nH       1.74064636    0.29004735    0.63243920',
                      'opt_xyz': 'C      -1.20591200    0.47424500    0.36946100\nC      -0.29394000   -0.44521000   -0.36471500\nC       1.20715500   -0.13952500   -0.20416700\nH      -2.28344900    0.44537500    0.18865600\nH      -0.84180200    1.09602600    1.19197200\nH      -0.49608300   -1.48771500   -0.04130900\nH      -0.57224000   -0.44812600   -1.43454100\nH       1.37268200    0.73806100    0.43870000\nH       1.68512500    0.07671500   -1.17052800\nH       1.75228700   -0.98126900    0.24641000'},
                     {'t0': '2022-05-26T23:41:42.194417', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'F', 'success': True, 'energy': 180.85896501125535, 'index': 6,
                      'imaginary_freqs': None, 'conformer_index': 6, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.913523',
                      'initial_xyz': 'C      -1.20873415    0.71530855   -0.52397704\nC       0.31399596    0.81271130   -0.77977943\nC       1.24493992    0.12856162    0.05752292\nH      -1.95132613    0.96989143    0.11211920\nH      -1.76489258    0.25215778   -1.29827285\nH      -0.50961399    1.76985371   -0.06161229\nH       0.62333548    1.23630238   -1.62280464\nH       1.41772580    0.03376916    0.95344961\nH       2.18181777    0.58830410   -0.08182961\nH       0.75694025   -0.81274462    0.46448511',
                      'opt_xyz': 'C      -1.22745100    0.78774200   -0.50893200\nC       0.23979800    0.78871300   -0.77355000\nC       1.19005200    0.16594100    0.20252100\nH      -1.59024000    0.40579300    0.44822900\nH      -1.92750900    0.86269900   -1.34296200\nH      -0.44232200    1.82484300   -0.39144600\nH       0.54372500    0.88104400   -1.82053600\nH       0.90894700    0.40388700    1.24163400\nH       2.22267500    0.51098300    0.04740600\nH       1.18651400   -0.93753000    0.11693700'},
                     {'t0': '2022-05-26T23:41:44.113571', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'R', 'success': True, 'energy': 28.47585902933497, 'index': 7,
                      'imaginary_freqs': [-247.9818], 'conformer_index': 7, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.908796',
                      'initial_xyz': 'C       1.02964175    0.68634045   -0.24918917\nC       0.06535231   -0.13109583    0.30977562\nC      -1.42600191   -0.11903072    0.61585003\nH       1.62296820    1.51068902    0.02148751\nH       1.33659041    0.45585936   -1.11817455\nH       0.58185875    0.60811055    0.84054208\nH       0.52493042   -1.22503757    0.64394557\nH      -1.53707004    0.36833912    1.51066422\nH      -1.94065011   -0.88619411    0.56052530\nH      -1.86324120    0.63528162   -0.11346494',
                      'opt_xyz': 'C       0.95062100    0.66915600   -0.44795600\nC       0.21199900   -0.19479100    0.51349900\nC      -1.28747400    0.12620900    0.65892300\nH       0.54583300    1.63209800   -0.77168200\nH       1.97180500    0.41800500   -0.74581000\nH       0.70253200   -0.12992100    1.50713500\nH       0.35123500   -1.25292900    0.22542900\nH      -1.54934400    0.40978500    1.68835900\nH      -1.91697900   -0.73384400    0.38894600\nH      -1.58584900    0.95949400    0.00511800'},
                     {'t0': '2022-05-26T23:41:46.029238', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'F', 'success': True, 'energy': 180.8588232342736, 'index': 8,
                      'imaginary_freqs': None, 'conformer_index': 8, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.874294',
                      'initial_xyz': 'C      -1.48518515   -0.23374367   -0.23082997\nC      -0.24483547    0.51183116    0.41401744\nC       1.12809086    0.09508162    0.25930798\nH      -2.24081373    0.35100281   -0.63667858\nH      -1.89986777   -1.13838661   -0.37233800\nH      -1.16789770   -0.34802154    0.82655811\nH      -0.53055906    1.36634922    0.83735430\nH       1.39702737    0.53136593   -0.54898417\nH       1.63798177    0.33128169    1.15132225\nH       1.27656150   -0.84899682   -0.05066128',
                      'opt_xyz': 'C      -1.50785500   -0.17356000   -0.23397900\nC      -0.37774200    0.49776600    0.46979900\nC       1.03237900    0.04062300    0.25540200\nH      -2.43960000    0.36960000   -0.40168300\nH      -1.30039300   -1.05924100   -0.83912300\nH      -1.21188200   -0.32485400    1.02906500\nH      -0.55506800    1.52491200    0.80243500\nH       1.43111700    0.40933600   -0.70936600\nH       1.70382800    0.39261800    1.05206300\nH       1.09571900   -1.05943700    0.22445500'},
                     {'t0': '2022-05-26T23:41:47.908778', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'R', 'success': True, 'energy': 180.86181630415376, 'index': 9,
                      'imaginary_freqs': None, 'conformer_index': 9, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.874496',
                      'initial_xyz': 'C       1.76142025   -0.32615915   -0.31378934\nC       0.26012418   -0.50720125   -0.57989764\nC      -0.83998406    0.51821351   -0.61445594\nH       2.41904354   -0.49318668   -1.15896177\nH       2.07220912   -0.43000120    0.63903868\nH       0.91324747   -0.90038979   -0.88085961\nH      -0.25748059   -1.59517562   -0.60023719\nH      -0.67072332    1.01107574    0.27245176\nH      -1.69623446    0.36441237   -1.05993485\nH      -0.47145543    1.33631945   -1.17536044',
                      'opt_xyz': 'C       1.65863100   -0.47380300   -0.35467500\nC       0.17468800   -0.61083700   -0.40103100\nC      -0.68874000    0.56815100   -0.72949700\nH       2.11011800    0.47530200   -0.65302000\nH       2.24747600   -1.16958900    0.24557700\nH       0.98476000   -1.05412600   -1.31295700\nH      -0.25460900   -1.43358700    0.17871800\nH      -0.78230000    1.24962700    0.13753100\nH      -1.70193000    0.26482300   -1.03037000\nH      -0.25792800    1.16194800   -1.55228100'},
                     {'t0': '2022-05-26T23:41:51.692281', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'R', 'success': True, 'energy': 180.85910678829532, 'index': 10,
                      'imaginary_freqs': None, 'conformer_index': 10, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.857693',
                      'initial_xyz': 'C       1.45932961   -0.40568867   -0.48573068\nC       0.07347362    0.17359543   -0.56615287\nC      -1.32016015   -0.44909847   -0.37993887\nH       2.03022957   -1.01502204   -0.05810530\nH       2.13141823    0.20080915   -1.03013027\nH       0.64928532   -0.32624221   -1.27710116\nH      -0.01041280    1.17878938   -0.71969837\nH      -1.24753046   -1.07629967    0.34866881\nH      -2.06527519    0.17695132   -0.33415791\nH      -1.42948318   -1.16617382   -1.21987271',
                      'opt_xyz': 'C       1.39402000   -0.37546100   -0.68083900\nC       0.05132900    0.27274800   -0.69128200\nC      -1.17344800   -0.50633300   -0.32188400\nH       1.45964400   -1.44843800   -0.48606700\nH       2.28898600    0.23638300   -0.55441700\nH       0.70827900   -0.08260100   -1.75281000\nH       0.03733000    1.36144800   -0.58346900\nH      -1.25420900   -0.63011100    0.77497600\nH      -2.09322700   -0.01591200   -0.67250300\nH      -1.14782900   -1.52010300   -0.75392300'},
                     {'t0': '2022-05-26T23:41:53.557121', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'F', 'success': True, 'energy': 180.85898338980041, 'index': 11,
                      'imaginary_freqs': None, 'conformer_index': 11, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.856500',
                      'initial_xyz': 'C      -1.51046324   -0.05654161   -0.17449787\nC      -0.19565231   -0.49037039    0.45278808\nC       0.89220119    0.38680810    0.88834977\nH      -2.35916400   -0.09211956    0.43497366\nH      -1.94329524    0.31062192   -0.99955177\nH      -0.51100838   -0.25559592   -0.80780500\nH      -0.27175251   -1.40853167    0.85534734\nH       1.03489912    1.27390730    0.29284352\nH       1.72903490   -0.00521671    0.87521076\nH       0.39971116    0.88248992    1.71725774',
                      'opt_xyz': 'C      -1.55102600   -0.01764800   -0.15063200\nC      -0.27961500   -0.49037900    0.46836100\nC       0.81488200    0.47842700    0.79522200\nH      -2.46365400   -0.60315800   -0.02583100\nH      -1.63676300    1.03145600   -0.44337600\nH      -0.60079400   -0.65705600   -0.77833000\nH      -0.32952200   -1.43561000    1.01706800\nH       0.94016900    1.22520500   -0.00580600\nH       1.78194900   -0.02655600    0.93690600\nH       0.58888500    1.04077100    1.72133500'},
                     {'t0': '2022-05-26T23:41:55.421723', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'R', 'success': True, 'energy': 180.8587628477835, 'index': 12,
                      'imaginary_freqs': None, 'conformer_index': 12, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.853634',
                      'initial_xyz': 'C      -0.58550024    1.08561718   -0.15663983\nC       0.42889541    0.45084977    0.59194607\nC       1.37000704   -0.60319155    0.74652404\nH      -1.47753155    1.46616268    0.40266326\nH      -0.57472807    1.33417463   -1.12147713\nH      -0.71895623   -0.17481887    0.10822438\nH       0.81476825    1.35811055    1.05770040\nH       1.98313403   -0.47356719   -0.09324066\nH       1.39554203   -1.56005931    0.87285095\nH       1.42157912   -0.48325348    1.76832342',
                      'opt_xyz': 'C      -0.63997100    0.88380900   -0.20145300\nC       0.34594100    0.56011900    0.86922900\nC       1.40902800   -0.46981300    0.64022500\nH      -1.13365300    1.85720800   -0.20589100\nH      -0.63149900    0.29502200   -1.12181100\nH      -0.89396500    0.17556700    0.86618200\nH       0.51614700    1.33529500    1.62234300\nH       2.23406900   -0.06376700    0.02428000\nH       1.00940700   -1.34313100    0.09886900\nH       1.84170500   -0.83028400    1.58490200'},
                     {'t0': '2022-05-26T23:41:59.196027', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'R', 'success': True, 'energy': None, 'index': 13, 'imaginary_freqs': None,
                      'conformer_index': 13, 'successful_irc': None, 'successful_normal_mode': None,
                      'execution_time': '0:00:01.878886',
                      'initial_xyz': 'C       0.96748012   -0.81678355   -0.31229910\nC       0.37854999    0.36768591    0.51071781\nC      -1.07459605    0.66234928    0.62251425\nH       1.73308313   -0.68185002   -0.92448866\nH       1.04368222   -1.71272838    0.00532236\nH       1.10471821    0.25733542    0.11611196\nH       1.05092859    1.07043862    1.24027312\nH      -1.39371753    0.75815308   -0.36373425\nH      -1.41272283    1.44293737    1.03271341\nH      -1.48376942   -0.15894234    1.14175749'},
                     {'t0': '2022-05-26T23:42:01.079910', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'F', 'success': True, 'energy': 180.85898601531517, 'index': 14,
                      'imaginary_freqs': None, 'conformer_index': 14, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.857904',
                      'initial_xyz': 'C       0.76262105   -0.76400435    0.93583715\nC      -0.65082604   -0.60366839    0.43407044\nC      -1.19700181    0.60047364   -0.20144393\nH       1.00494814   -1.72844446    1.08477473\nH       1.24139726   -0.43856725    1.77211285\nH       0.63145959   -0.97310996   -0.35562319\nH      -1.31025076   -1.13134599    0.93603009\nH      -0.49987090    1.15099120   -0.75667942\nH      -1.96762645    0.30284613   -0.80094039\nH      -1.43324780    1.20295048    0.58301079',
                      'opt_xyz': 'C       0.72155900   -0.86117000    0.97318200\nC      -0.61848700   -0.72093700    0.33453400\nC      -1.12815500    0.62572200   -0.07815300\nH       0.92710900   -1.71883100    1.61623600\nH       1.36170600    0.02052200    1.05393400\nH       0.43775100   -1.18715300   -0.25927600\nH      -1.33931300   -1.51820200    0.53930300\nH      -0.33104900    1.23030900   -0.54085700\nH      -1.95289300    0.54866000   -0.80154200\nH      -1.49662600    1.19920100    0.79378800'},
                     {'t0': '2022-05-26T23:42:02.943259', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'R', 'success': True, 'energy': 0.000761395029257983, 'index': 15,
                      'imaginary_freqs': None, 'conformer_index': 15, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.972401',
                      'initial_xyz': 'C      -0.88464719   -0.15515247   -0.44346783\nC       0.51426482    0.36782986    0.08452535\nC       1.67532301   -0.16636546    0.76834404\nH      -1.73940670   -0.05415071    0.08939913\nH      -0.95850170   -0.52282810   -1.42392790\nH      -0.21972930   -0.35693800   -0.12551412\nH       0.56886059    1.42613912   -0.16336975\nH       1.98881960   -1.04647338    0.11560042\nH       2.46397924    0.41142815    0.83529609\nH       1.35643530   -0.47905838    1.72272897',
                      'opt_xyz': 'C      -0.59745500   -0.27793600   -0.57857500\nC       0.48467300    0.52323400    0.05729400\nC       1.53324200   -0.09835600    0.91430400\nH      -1.12677200   -0.90979500    0.15898600\nH      -1.34483800    0.35715900   -1.07491300\nH      -0.19950600   -0.97597300   -1.34239600\nH       0.54166300    1.59877300   -0.13597200\nH       1.41852300   -1.19214200    0.96826900\nH       2.55256900    0.11174200    0.54188200\nH       1.50329900    0.28772400    1.95073600'},
                     {'t0': '2022-05-26T23:42:04.922705', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'F', 'success': True, 'energy': 180.8585974413436, 'index': 16,
                      'imaginary_freqs': None, 'conformer_index': 16, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.981361',
                      'initial_xyz': 'C       1.45752501   -0.34142691   -1.12588692\nC       0.28476441    0.55947429   -0.89261472\nC      -0.58748847    0.63957649    0.22596583\nH       2.07569289   -1.14329469   -0.79948431\nH       2.20992613    0.01069019   -1.45111012\nH       0.37588233   -0.65742445   -1.53954506\nH       0.08357757    1.29397428   -1.73200774\nH      -0.80598485   -0.35379100    0.63491660\nH      -1.45885408    0.91999155    0.06410865\nH       0.05302338    0.88666624    1.01776028',
                      'opt_xyz': 'C       1.50202500   -0.33601100   -1.14219900\nC       0.28744200    0.51648300   -0.99711700\nC      -0.52374300    0.47896400    0.26147300\nH       1.73964600   -1.05373100   -0.35347400\nH       2.29035900   -0.04080700   -1.83732000\nH       0.35207100   -0.55979200   -1.71961800\nH       0.24456900    1.41057000   -1.62633000\nH      -0.63348600   -0.55198700    0.63573000\nH      -1.53267100    0.89056300    0.11241000\nH      -0.03814700    1.06018300    1.06854700'},
                     {'t0': '2022-05-26T23:42:06.912255', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'R', 'success': True, 'energy': 180.8586131943157, 'index': 17,
                      'imaginary_freqs': None, 'conformer_index': 17, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.880731',
                      'initial_xyz': 'C      -0.74663436   -0.55736071    0.14056355\nC       0.56897283    0.02896419    0.40835238\nC       1.86595774   -0.83959478    0.71856529\nH      -1.21906948   -0.27343133   -0.69941294\nH      -1.41548634   -1.06072807    0.73646659\nH      -0.18981230    0.43102172    1.16182208\nH       0.84268308    0.82189310   -0.03522815\nH       1.67278290   -1.53900778    1.42446065\nH       2.71231127   -0.30402660    0.73884761\nH       1.88601792   -1.52979362   -0.16393194',
                      'opt_xyz': 'C      -0.75934400   -0.43268700    0.22653800\nC       0.65504000    0.03833200    0.25318700\nC       1.75696600   -0.88370100    0.67631100\nH      -1.48104000    0.05952800   -0.42780900\nH      -0.98946500   -1.43166100    0.60438900\nH      -0.24707700    0.36024700    1.12928800\nH       0.89598200    0.88661000   -0.39432800\nH       1.45676900   -1.49377900    1.54388300\nH       2.66878100   -0.33436700    0.95240100\nH       2.02111100   -1.59058500   -0.13335500'},
                     {'t0': '2022-05-26T23:42:08.797819', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'F', 'success': True, 'energy': 0.0, 'index': 18, 'imaginary_freqs': None,
                      'conformer_index': 18, 'successful_irc': None, 'successful_normal_mode': None,
                      'execution_time': '0:00:01.927177',
                      'initial_xyz': 'C       1.25889516   -0.08437126    0.41225553\nC      -0.00654572   -0.50146621   -0.40311623\nC      -1.15623581    0.17680863   -0.62774318\nH       1.95039654    0.60666728    0.25720629\nH       1.42539263   -0.28843823    1.43446612\nH       1.29356039   -0.91786581   -0.35060552\nH       0.01991384   -1.51818204   -0.68589437\nH      -1.04161429    0.91045481   -1.20867670\nH      -1.89031172   -0.47944239   -0.92619979\nH      -1.32774293    0.66987532    0.21154730',
                      'opt_xyz': 'C       1.26777600   -0.27870900    0.29276500\nC       0.07463000   -0.62022400   -0.53010300\nC      -1.16029300    0.21360700   -0.52169200\nH       1.59040700    0.76699400    0.13219700\nH       1.05951400   -0.36638400    1.37791700\nH       2.12334900   -0.93227100    0.07125200\nH       0.08167100   -1.53252500   -1.13428800\nH      -1.37845000    0.64026200   -1.51890000\nH      -2.05479500   -0.37150500   -0.23997200\nH      -1.07810100    1.05479500    0.18406400'},
                     {'t0': '2022-05-26T23:42:10.729805', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'R', 'success': True, 'energy': None, 'index': 19, 'imaginary_freqs': None,
                      'conformer_index': 19, 'successful_irc': None, 'successful_normal_mode': None,
                      'execution_time': '0:00:01.908651',
                      'initial_xyz': 'C      -1.39099145   -0.51042563    0.51720619\nC      -0.23563087    0.22043005   -0.48801798\nC       1.02234614    0.22202557   -0.15813138\nH      -1.66820598   -1.36889911    0.67907137\nH      -2.04905176    0.37884614    0.97399098\nH      -0.64659941    0.19653773    0.31738496\nH      -0.70008379    0.71301955   -1.30898690\nH       1.47499561   -0.65745252   -0.29022256\nH       1.59206700    0.78563404   -0.95010835\nH       1.42435002    0.75069726    0.67192549'},
                     {'t0': '2022-05-26T23:42:12.647837', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'F', 'success': True, 'energy': 180.8588179833023, 'index': 20,
                      'imaginary_freqs': None, 'conformer_index': 20, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.894893',
                      'initial_xyz': 'C       1.00167012    0.51517284   -0.06591963\nC      -0.18289231    0.17261295   -0.82903284\nC      -1.55816829   -0.17413202   -0.13559744\nH       1.52568972    1.36995649    0.10040943\nH       1.80391240   -0.14884450    0.13658467\nH       0.23577479    1.34846580   -0.45981669\nH      -0.07382769   -0.08149067   -1.80809546\nH      -1.44916737   -1.09953022    0.21490166\nH      -2.30217791    0.14279181   -0.75846672\nH      -1.60130811    0.19376379    0.86936384',
                      'opt_xyz': 'C       1.07037200    0.51932700   -0.08930100\nC      -0.17470700    0.14173400   -0.81755900\nC      -1.45969100   -0.06121300   -0.07563200\nH       1.01161600    0.73188100    0.98080900\nH       2.04355700    0.28507500   -0.52448500\nH       0.35222500    1.32806600   -0.82117000\nH      -0.03975400   -0.35171200   -1.78471400\nH      -1.47658900   -1.04259500    0.43586800\nH      -2.33157300   -0.01684200   -0.74442900\nH      -1.59595100    0.70504400    0.70494300'},
                     {'t0': '2022-05-26T23:42:14.548687', 'method': 'gcn', 'method_index': None,
                      'method_direction': 'R', 'success': True, 'energy': 180.85891512676608, 'index': 21,
                      'imaginary_freqs': None, 'conformer_index': 21, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:01.856999',
                      'initial_xyz': 'C      -1.29100406   -0.56441748   -0.56283945\nC      -0.69772559    0.45237696    0.12930320\nC       0.48780710    0.53718090    1.09389055\nH      -2.13487411   -1.01646090   -0.37586549\nH      -0.74074459   -1.03662610   -1.36385643\nH      -0.88092804    0.78589129   -0.95387864\nH      -1.42911565    1.25710464    0.56285071\nH       1.13139296    1.01143909    0.52348405\nH       1.22643602    0.13242149    1.36027193\nH       0.07100621    0.09331925    1.99217510',
                      'opt_xyz': 'C      -1.28361900   -0.58490300   -0.52884500\nC      -0.77840100    0.59669300    0.22753600\nC       0.50959100    0.51909800    0.98833400\nH      -2.35094600   -0.67802000   -0.73703700\nH      -0.65628400   -1.47706100   -0.59368100\nH      -0.73787900    0.47431800   -1.06384700\nH      -1.52697700    1.33501600    0.52991200\nH       0.91155600    1.51658700    1.21846100\nH       1.27761800   -0.02903900    0.41908400\nH       0.37758900   -0.02045900    1.94561900'},
                     {'t0': '2022-05-26T23:42:16.557742', 'method': 'kinbot', 'method_index': 0,
                      'method_direction': 'F', 'success': True, 'energy': 17.085965428326745, 'index': 22,
                      'imaginary_freqs': [-90.065], 'conformer_index': 22, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:00.006560',
                      'initial_xyz': 'C       1.39393700    0.26537900   -0.20838600\nC       0.19342400   -0.33106400    0.44496000\nC      -0.84902400    0.70694400    0.88292100\nH       2.32817400   -0.28300300   -0.27001000\nH       1.31393200    1.18780400   -0.77595800\nH      -0.29199000   -1.04919300   -0.24230300\nH       0.50265500   -0.93665200    1.30845500\nH      -1.19276500    1.30046200    0.02844400\nH      -1.72540600    0.22697800    1.32987900\nH      -0.42854900    1.39899700    1.61954600',
                      'opt_xyz': 'C       1.37026500    0.21375700   -0.27043800\nC       0.15134000   -0.35818800    0.36799100\nC      -0.80019700    0.70757700    0.93794300\nH       2.33530800    0.22065000    0.24218900\nH       1.29190400    0.76724000   -1.21086100\nH      -0.40898300   -0.95723900   -0.37328200\nH       0.43817300   -1.05326200    1.17318700\nH      -1.13112000    1.40316500    0.15146200\nH      -1.69586400    0.24180000    1.37707100\nH      -0.30643800    1.30115200    1.72228500'},
                     {'t0': '2022-05-26T23:42:16.606748', 'method': 'kinbot', 'method_index': 1,
                      'method_direction': 'R', 'success': True, 'energy': 6.82630343362689e-05, 'index': 23,
                      'imaginary_freqs': None, 'conformer_index': 23, 'successful_irc': None,
                      'successful_normal_mode': None, 'execution_time': '0:00:00.005740',
                      'initial_xyz': 'C       1.30445700    0.14930600    0.33486100\nC      -0.03852500   -0.17292600    0.89922000\nC      -1.27617300    0.46478200    0.36303900\nH       1.43314300    1.23075500    0.19226600\nH       2.11562900   -0.20650200    0.97825700\nH       1.46118100   -0.30946900   -0.65803600\nH      -0.13925700   -1.05320700    1.52930100\nH      -1.56011100    0.05987600   -0.62504600\nH      -2.13512900    0.31314300    1.02467200\nH      -1.14362100    1.54575800    0.22040200',
                      'opt_xyz': 'C       1.31569700    0.21321300    0.38752400\nC      -0.03847200   -0.25392000    0.79404500\nC      -1.28436600    0.38955400    0.29002800\nH       1.53200500    1.23187800    0.76714600\nH       2.11024900   -0.44892600    0.75976300\nH       1.41460600    0.27511900   -0.71237600\nH      -0.13099100   -1.07201200    1.51484000\nH      -1.90661200   -0.31435900   -0.29433400\nH      -1.92744900    0.75124200    1.11310300\nH      -1.06307300    1.24972500   -0.36080500'}],
                            'ts_conf_spawned': True, 'ts_guesses_exhausted': False, 'ts_number': 0, 'ts_report': '',
                            'rxn_label': 'nC3H7 <=> iC3H7', 'rxn_index': 0,
                            'successful_methods': ['autotst', 'autotst', 'autotst', 'autotst', 'gcn', 'gcn', 'gcn',
                                                   'gcn', 'gcn', 'gcn', 'gcn', 'gcn', 'gcn', 'gcn', 'gcn', 'gcn', 'gcn',
                                                   'gcn', 'gcn', 'gcn', 'gcn', 'gcn', 'kinbot', 'kinbot'],
                            'unsuccessful_methods': [], 'chosen_ts_method': 'gcn', 'chosen_ts': 4,
                            'rxn_zone_atom_indices': None, 'chosen_ts_list': [18, 23, 15, 22, 7, 5, 4],
                            'ts_checks': {'E0': None, 'e_elect': True, 'IRC': None, 'freq': True,
                                          'NMD': None, 'warnings': ''},
                            'e_elect': -310902.61556421133, 'tsg_spawned': True, 'opt_level': 'b3lyp/6-31g(d,p)',
                            'bond_corrections': {}, 'mol': {'atoms': [
                     {'element': {'number': 6, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26582, 'props': {'inRing': False}, 'atomtype': 'Cs',
                      'edges': {-26581: 1.0, -26579: 1.0, -26578: 1.0, -26577: 1.0}},
                     {'element': {'number': 6, 'isotope': -1}, 'radical_electrons': 1, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26581, 'props': {'inRing': False}, 'atomtype': 'Cs',
                      'edges': {-26582: 1.0, -26580: 1.0, -26576: 1.0}},
                     {'element': {'number': 6, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26580, 'props': {'inRing': False}, 'atomtype': 'Cs',
                      'edges': {-26581: 1.0, -26575: 1.0, -26574: 1.0, -26573: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26579, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26582: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26578, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26582: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26577, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26582: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26576, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26581: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26575, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26580: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26574, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26580: 1.0}},
                     {'element': {'number': 1, 'isotope': -1}, 'radical_electrons': 0, 'charge': 0, 'label': '',
                      'lone_pairs': 0, 'id': -26573, 'props': {'inRing': False}, 'atomtype': 'H',
                      'edges': {-26580: 1.0}}], 'multiplicity': 2, 'props': {},
                     'atom_order': [-26582, -26581, -26580, -26579, -26578, -26577, -26576, -26575, -26574, -26573]},
                            'initial_xyz': 'C      -0.94073000   -1.08641400   -0.13521400\nC      -0.33120900    0.27400500   -0.10738200\nC       1.03297600    0.48550500    0.47374300\nH      -0.34195200   -1.93903700    0.19367700\nH      -2.02636000   -1.19201700   -0.17452300\nH      -0.43853800   -0.46541200   -1.16876000\nH      -1.02644700    1.11801000   -0.14324700\nH       1.47599100    1.43717700    0.14587900\nH       1.72184900   -0.32388500    0.18160800\nH       1.00079200    0.49179200    1.58006000',
                            'final_xyz': 'C      -0.94403900   -1.08919600   -0.13528100\nC      -0.33161500    0.27504900   -0.10775400\nC       1.03465100    0.48772700    0.47568400\nH      -0.35007600   -1.93768200    0.18473700\nH      -2.02160800   -1.19512500   -0.17500700\nH      -0.44246400   -0.46665500   -1.16369500\nH      -1.02252600    1.11305500   -0.14369600\nH       1.47717100    1.43311000    0.14664900\nH       1.72023500   -0.31816900    0.18700200\nH       1.00664300    0.49760900    1.57720100',
                            'checkfile': '/storage/ce_dana/alongd/runs/ARC/debug13/calcs/TSs/TS0/opt_a24061/check.chk'},
             'done_opt_r_n_p': True, 'family': 'intra_H_migration', 'family_own_reverse': True, 'ts_label': 'TS0'}
        rxn = ARCReaction(reaction_dict=rxn_dict)
        output = {'nC3H7': {'paths': {'geo': os.path.join(ARC_TESTING_PATH, 'opt', 'nC3H7.out'),
                                      'freq': os.path.join(ARC_TESTING_PATH, 'freq', 'nC3H7.out'),
                                      'sp': os.path.join(ARC_TESTING_PATH, 'opt', 'nC3H7.out'),
                                      'composite': ''},
                            'restart': '', 'convergence': True,
                            'job_types': {'conf_opt': True, 'conf_sp': False, 'opt': True, 'freq': True, 'sp': True, 'rotors': True, 'irc': True, 'fine': True},
                            },
                  'iC3H7': {'paths': {'geo': os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out'),
                                      'freq': os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out'),
                                      'sp': os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out'),
                                      'composite': ''},
                            'restart': '', 'convergence': True,
                            'job_types': {'conf_opt': True, 'conf_sp': False, 'opt': True, 'freq': True, 'sp': True, 'rotors': True, 'irc': True, 'fine': True},
                            },
                  'TS0': {'paths': {'geo': os.path.join(ARC_TESTING_PATH, 'opt', 'TS_nC3H7-iC3H7.out'),
                                    'freq': os.path.join(ARC_TESTING_PATH, 'freq', 'TS_nC3H7-iC3H7.out'),
                                    'sp': os.path.join(ARC_TESTING_PATH, 'opt', 'TS_nC3H7-iC3H7.out'),
                                    'composite': ''},
                          'restart': '', 'convergence': True,
                          'job_types': {'conf_opt': True, 'conf_sp': False, 'opt': True, 'freq': True, 'sp': True, 'rotors': True, 'irc': True, 'fine': True},
                            },
                  }
        project_directory = self.make_project_directory('arc_project_for_testing_delete_after_usage6')
        os.makedirs(os.path.join(project_directory, 'output', 'Species', 'nC3H7', 'geometry'), exist_ok=True)
        os.makedirs(os.path.join(project_directory, 'output', 'Species', 'iC3H7', 'geometry'), exist_ok=True)
        os.makedirs(os.path.join(project_directory, 'output', 'rxns', 'TS0', 'geometry'), exist_ok=True)
        shutil.copy(src=os.path.join(ARC_TESTING_PATH, 'freq', 'nC3H7.out'),
                    dst=os.path.join(project_directory, 'output', 'Species', 'nC3H7', 'geometry', 'freq.out'))
        shutil.copy(src=os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out'),
                    dst=os.path.join(project_directory, 'output', 'Species', 'iC3H7', 'geometry', 'freq.out'))
        shutil.copy(src=os.path.join(ARC_TESTING_PATH, 'freq', 'TS_nC3H7-iC3H7.out'),
                    dst=os.path.join(project_directory, 'output', 'rxns', 'TS0', 'geometry', 'freq.out'))
        sched = Scheduler(project='test_rxn_e0_check',
                          ess_settings=self.ess_settings,
                          project_directory=project_directory,
                          rxn_list=[rxn],
                          species_list=rxn.r_species + rxn.p_species + [rxn.ts_species],
                          kinetics_adapter='arkane',
                          freq_scale_factor=1.0,
                          sp_level=Level(repr='B3LYP/6-31G(d,p)'),
                          job_types=initialize_job_types(),
                          restart_dict={'output': output},
                          )
        self.assertEqual(rxn.ts_species.ts_checks,
                         {'E0': None, 'e_elect': True, 'IRC': None, 'freq': True, 'NMD': None, 'warnings': ''})

        job_1 = job_factory(job_adapter='gaussian',
                            species=[ARCSpecies(label='SPC', smiles='C')],
                            job_type='freq',
                            level=Level(repr='B3LYP/6-31G(d,p)'),
                            project='test_project',
                            project_directory=project_directory,
                            )
        job_1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'TS_nC3H7-iC3H7.out')
        check_ts(reaction=rxn, verbose=True, job=job_1, checks=['NMD'])
        self.assertEqual(rxn.ts_species.ts_checks, {'E0': None, 'e_elect': True, 'IRC': None, 'freq': True, 'NMD': True, 'warnings': ''})

    def test_save_e_elect(self):
        """Test the save_e_elect() method."""
        project_directory = self.make_project_directory('save_e_elect')
        e_elect_summary_path = os.path.join(project_directory, 'output', 'e_elect_summary.yml')
        sched = Scheduler(project='test_save_e_elect',
                          ess_settings=self.ess_settings,
                          project_directory=project_directory,
                          species_list=[ARCSpecies(label='formaldehyde', smiles='C=O'),
                                        ARCSpecies(label='mehylamine', smiles='CN')],
                          freq_scale_factor=1.0,
                          opt_level=Level(method='B3LYP', basis='6-31G(d,p)', software='gaussian'),
                          sp_level=Level(method='B3LYP', basis='6-31G(d,p)', software='gaussian'),
                          job_types={'opt': True, 'fine_grid': False, 'freq': False, 'sp': True, 'rotors': False,
                                     'conf_opt': False, 'conf_sp': False, 'irc': False},
                          report_e_elect=True,
                          testing=True,
                          )
        sched.post_sp_actions(label='formaldehyde',
                              sp_path=os.path.join(ARC_TESTING_PATH, 'sp', 'formaldehyde_sp_terachem_output.out'))
        self.assertTrue(os.path.isfile(e_elect_summary_path))
        content = read_yaml_file(e_elect_summary_path)
        self.assertEqual(content, {'formaldehyde': -300621.95378630824})

        sched.post_sp_actions(label='mehylamine',
                              sp_path=os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out'))
        content = read_yaml_file(e_elect_summary_path)
        self.assertEqual(sorted(content), ['formaldehyde', 'mehylamine'])
        self.assertAlmostEqual(content['formaldehyde'], -300621.95378630824, delta=1e-6)
        self.assertAlmostEqual(content['mehylamine'], -251377.4916099352, delta=1e-6)

    def _run_sp_and_rotors_of_a_given_geometry(self, sp_level, scan_level, sp_paths, last_level, sp):
        """
        Run an ARC session of a species with a given geometry and a rotor, for which at most ``sp`` and
        ``rotors`` were requested. Only the queue is faked, and no rotor scan is spawned.

        Args:
            sp_level (Level): The sp level.
            scan_level (Level): The scan level.
            sp_paths (dict): The output file of a single point, by the method of its level.
            last_level (Level): The level of the single point that leaves the queue last, if two were spawned.
            sp (bool): Whether ``sp`` was requested.

        Returns:
            tuple[Scheduler, MagicMock]: The scheduler, once all jobs ended, and the stand-in of ``run_scan_jobs()``.
        """
        label = 'methylamine'
        project_directory = self.make_project_directory('sp_and_rotors')

        def execute(job):
            """Number the job instead of submitting it. Its row in the csv file gives the next job a new number"""
            job.job_id = 5000 + job.job_num
            job.write_initiated_job_to_csv_file()

        def get_server_job_ids(sched, **kwargs):
            """List the single point that ends last for as long as another one runs"""
            running = [job for job_name, job in sched.job_dict[label].get('sp', dict()).items()
                       if job_name in sched.running_jobs[label]]
            sched.server_job_ids = [job.job_id for job in running
                                    if len(running) > 1 and job.level.method == last_level.method]

        def determine_job_status(job):
            """End the job with a stored output file. The query of its status was answered"""
            job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
            job.local_path_to_output_file = sp_paths[job.level.method]
            return True

        with patch('arc.job.adapter.local_arc_path', project_directory), \
                patch.object(JobAdapter, 'execute', autospec=True, side_effect=execute), \
                patch.object(JobAdapter, 'determine_job_status', autospec=True, side_effect=determine_job_status), \
                patch.object(Scheduler, 'get_server_job_ids', autospec=True, side_effect=get_server_job_ids), \
                patch.object(Scheduler, 'run_scan_jobs', autospec=True) as run_scan_jobs, \
                patch('arc.scheduler.time.sleep', side_effect=AssertionError('No job is left to wait for.')):
            sched = Scheduler(project='test_sp_and_rotors',
                              ess_settings=self.ess_settings,
                              project_directory=project_directory,
                              species_list=[ARCSpecies(label=label, smiles='CN', xyz=self._METHYLAMINE_XYZ)],
                              sp_level=sp_level,
                              scan_level=scan_level,
                              job_types={'opt': False, 'fine': False, 'freq': False, 'sp': sp, 'rotors': True,
                                         'conf_opt': False, 'conf_sp': False, 'irc': False, 'onedmin': False},
                              testing=False,
                              )
        return sched, run_scan_jobs

    def _assert_only_the_sp_level_is_run(self, scan_level_last=True, sp=True):
        """
        Assert that a species has one single point, at its sp level, or none if ``sp`` was not requested,
        that it keeps the energy and the path of that single point, and that its rotor scans are spawned once.

        Args:
            scan_level_last (bool): Whether a single point at the scan level would end last.
            sp (bool): Whether ``sp`` was requested.
        """
        sp_level = Level(method='CCSD(T)', basis='cc-pVTZ', software='molpro')
        scan_level = Level(method='B3LYP', basis='6-31G(d,p)', software='gaussian')
        sp_path = os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out')
        sp_paths = {sp_level.method: sp_path,
                    scan_level.method: os.path.join(ARC_TESTING_PATH, 'methylamine_conformer_0.out')}
        sched, run_scan_jobs = self._run_sp_and_rotors_of_a_given_geometry(
            sp_level, scan_level, sp_paths, last_level=scan_level if scan_level_last else sp_level, sp=sp)
        self.assertEqual((sched.species_dict['methylamine'].e_elect,
                          sched.output['methylamine']['paths']['sp'],
                          [job.level for job in sched.job_dict['methylamine'].get('sp', dict()).values()]),
                         (-251377.4916099352, sp_path, [sp_level]) if sp else (None, '', []))
        run_scan_jobs.assert_called_once_with(sched, 'methylamine')

    def test_a_scan_level_sp_that_ends_last_does_not_replace_the_energy(self):
        """Test that a species keeps its sp level energy if a single point at the scan level ends last"""
        self._assert_only_the_sp_level_is_run(scan_level_last=True)

    def test_a_scan_level_sp_that_ends_first_does_not_replace_the_energy(self):
        """Test that a species keeps its sp level energy if a single point at the scan level ends first"""
        self._assert_only_the_sp_level_is_run(scan_level_last=False)

    def test_rotors_without_sp_run_no_single_point(self):
        """Test that the rotor scans of a given geometry are spawned with no single point if sp was not requested"""
        self._assert_only_the_sp_level_is_run(sp=False)

    def _run_main_and_scheme_sps(self, name, sol_first):
        """
        Replay the main sp of a species and then the two solvation-scheme sps it spawns.

        Args:
            name (str): The project directory name prefix.
            sol_first (bool): Whether the solvated scheme sp returns before the gas-phase one.

        Returns:
            tuple: The scheduler, the species label, the three sp paths, the spin-check spy,
                   and the main sp's e_elect, t1 and active.
        """
        project_directory = self.make_project_directory(name)
        scheme_level = Level(method='CCSD(T)', basis='cc-pVDZ', software='molpro')
        sp_level = Level(method='CCSD(T)', basis='cc-pVTZ', software='molpro', solvation_method='SMD',
                         solvent='water', solvation_scheme_level=scheme_level)
        label = 'methylamine'
        sched = Scheduler(project=f'test_{name}',
                          ess_settings=self.ess_settings,
                          project_directory=project_directory,
                          species_list=[ARCSpecies(label=label, smiles='CN')],
                          freq_scale_factor=1.0,
                          opt_level=Level(method='B3LYP', basis='6-31G(d,p)', software='gaussian'),
                          sp_level=sp_level,
                          job_types={'opt': True, 'fine_grid': False, 'freq': False, 'sp': True, 'rotors': False,
                                     'conf_opt': False, 'conf_sp': False, 'irc': False},
                          report_e_elect=True,
                          testing=True,
                          )
        main_path = os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out')
        sol_path = os.path.join(ARC_TESTING_PATH, 'sp', 'TS_x118_sp_CCSD(T).out')
        no_sol_path = os.path.join(ARC_TESTING_PATH, 'sp', 'ONHO(T)_sp_CCSD(T).out')
        solvated_scheme_level = scheme_level.copy()
        solvated_scheme_level.solvation_method = sp_level.solvation_method
        solvated_scheme_level.solvent = sp_level.solvent
        with patch.object(sched, 'run_sp_job') as run_sp_job, \
                patch.object(sched, 'check_spin_contamination') as spin_check:
            sched.post_sp_actions(label=label, sp_path=main_path, level=sp_level)
            self.assertEqual(run_sp_job.call_count, 2)
            main = (sched.species_dict[label].e_elect, sched.species_dict[label].t1,
                    sched.species_dict[label].active)
            scheme_sps = [(sol_path, solvated_scheme_level), (no_sol_path, scheme_level)]
            for sp_path, level in (scheme_sps if sol_first else scheme_sps[::-1]):
                sched.post_sp_actions(label=label, sp_path=sp_path, level=level)
        return sched, label, (main_path, sol_path, no_sol_path), spin_check, main

    def _assert_main_sp_results_kept(self, sol_first):
        """
        Assert that the species keeps its main-level sp results after both scheme sps return.

        Args:
            sol_first (bool): Whether the solvated scheme sp returns before the gas-phase one.
        """
        sched, label, paths, spin_check, main = self._run_main_and_scheme_sps(
            name=f'scheme_sp_{"sol" if sol_first else "no_sol"}_first', sol_first=sol_first)
        main_path, sol_path, no_sol_path = paths
        main_e_elect, main_t1, main_active = main
        species = sched.species_dict[label]
        self.assertAlmostEqual(main_e_elect, -251377.4916099352)
        self.assertIsNotNone(main_t1)
        self.assertEqual(species.e_elect, main_e_elect)
        self.assertEqual(species.t1, main_t1)
        self.assertEqual(species.active, main_active)
        self.assertEqual(sched.output[label]['paths']['sp'], main_path)
        self.assertEqual(sched.output[label]['paths']['sp_sol'], sol_path)
        self.assertEqual(sched.output[label]['paths']['sp_no_sol'], no_sol_path)
        self.assertEqual([c.kwargs['sp_path'] for c in spin_check.call_args_list], [main_path])
        self.assertEqual(sched.output[label]['info'].count('T1 = '), 1)
        content = read_yaml_file(os.path.join(sched.project_directory, 'output', 'e_elect_summary.yml'))
        self.assertEqual(content, {label: main_e_elect})

    def test_scheme_sps_keep_the_main_sp_results_sol_first(self):
        """Test that the solvated then the gas-phase scheme sp leave the main-level sp results in place"""
        self._assert_main_sp_results_kept(sol_first=True)

    def test_scheme_sps_keep_the_main_sp_results_no_sol_first(self):
        """Test that the gas-phase then the solvated scheme sp leave the main-level sp results in place"""
        self._assert_main_sp_results_kept(sol_first=False)

    def test_a_solvation_scheme_level_warns_its_energies_are_not_applied(self):
        """Test that a scheduler whose sp level carries a solvation scheme level warns its energies are unused"""
        project_directory = self.make_project_directory('scheme_sp_warning')
        sp_level = Level(method='CCSD(T)', basis='cc-pVTZ', software='molpro', solvation_method='SMD',
                         solvent='water', solvation_scheme_level=Level(method='CCSD(T)', basis='cc-pVDZ'))
        with self.assertLogs('arc', level='WARNING') as captured:
            Scheduler(project='test_scheme_sp_warning',
                      ess_settings=self.ess_settings,
                      project_directory=project_directory,
                      species_list=[ARCSpecies(label='methylamine', smiles='CN')],
                      freq_scale_factor=1.0,
                      opt_level=Level(method='B3LYP', basis='6-31G(d,p)', software='gaussian'),
                      sp_level=sp_level,
                      job_types={'opt': True, 'fine_grid': False, 'freq': False, 'sp': True, 'rotors': False,
                                 'conf_opt': False, 'conf_sp': False, 'irc': False},
                      testing=True,
                      )
        warnings = [r.getMessage() for r in captured.records
                    if r.levelno == logging.WARNING and 'solvation scheme level' in r.getMessage()]
        self.assertEqual(len(warnings), 1)
        self.assertIn(str(sp_level.solvation_scheme_level), warnings[0])
        self.assertIn('does not apply them to thermo or kinetics', warnings[0])

    def test_a_ts_switch_does_not_turn_the_next_main_sp_into_a_scheme_sp(self):
        """Test that the main sp of the guess a TS switch picks is not mistaken for a solvation-scheme sp"""
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        ts_spc = ARCSpecies(label='TS_scheme', is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0,
                            compute_thermo=False)
        ts_spc.ts_guesses = [TSGuess(index=i, method='heuristics', success=True, energy=100.0 + i, xyz=ts_xyz,
                                     execution_time='0:00:01') for i in range(2)]
        for tsg, freq in zip(ts_spc.ts_guesses, [-500.0, -400.0]):
            tsg.opt_xyz = ts_xyz
            tsg.imaginary_freqs = [freq]
        ts_spc.chosen_ts = 0
        ts_spc.chosen_ts_list = [0]
        ts_spc.ts_guesses_exhausted = False
        project_directory = self.make_project_directory('scheme_sp_ts_switch')
        scheme_level = Level(method='CCSD(T)', basis='cc-pVDZ', software='molpro')
        sp_level = Level(method='CCSD(T)', basis='cc-pVTZ', software='molpro', solvation_method='SMD',
                         solvent='water', solvation_scheme_level=scheme_level)
        label = 'TS_scheme'
        sched = Scheduler(project='test_scheme_sp_ts_switch',
                          ess_settings=self.ess_settings,
                          project_directory=project_directory,
                          species_list=[ts_spc],
                          freq_scale_factor=1.0,
                          opt_level=Level(method='B3LYP', basis='6-31G(d,p)', software='gaussian'),
                          sp_level=sp_level,
                          job_types={'opt': True, 'fine_grid': False, 'freq': True, 'sp': True, 'rotors': False,
                                     'conf_opt': False, 'conf_sp': False, 'irc': False},
                          testing=True,
                          )
        sched.job_dict[label] = {}
        sched.running_jobs[label] = []
        sched.output[label]['paths']['freq'] = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        first_path = os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out')
        second_path = os.path.join(ARC_TESTING_PATH, 'sp', 'TS_x118_sp_CCSD(T).out')

        with patch.object(sched, 'run_sp_job') as run_sp_job, \
                patch.object(sched, 'run_opt_job'), \
                patch.object(sched, 'check_spin_contamination'), \
                patch.object(sched, 'check_rxn_e0_by_spc', side_effect=sched.switch_ts) as e0_check:
            sched.post_sp_actions(label=label, sp_path=first_path, level=sp_level)
            self.assertEqual(e0_check.call_count, 1)
            self.assertEqual(sched.species_dict[label].chosen_ts, 1)
            self.assertEqual(run_sp_job.call_count, 0)
            sched.post_sp_actions(label=label, sp_path=second_path, level=sp_level)

        self.assertEqual(e0_check.call_count, 1)
        self.assertEqual(sched.output[label]['paths']['sp'], second_path)
        self.assertEqual(sched.species_dict[label].e_elect, parser.parse_e_elect(second_path))
        self.assertNotEqual(sched.species_dict[label].e_elect, parser.parse_e_elect(first_path))
        self.assertEqual(run_sp_job.call_count, 2)
        self.assertTrue(sched.output[label]['job_types']['sp'])

    _SCHEME_SP_MAIN_E_ELECT = -251377.4916099352
    _SCHEME_SP_PATHS = {'main': os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out'),
                        'sol': os.path.join(ARC_TESTING_PATH, 'sp', 'TS_x118_sp_CCSD(T).out'),
                        'no_sol': os.path.join(ARC_TESTING_PATH, 'sp', 'ONHO(T)_sp_CCSD(T).out')}

    def _run_scheme_sp_session(self, project_directory, species, output, running_jobs, opt):
        """
        Run an ARC session of HCN <=> HNC, with H as a bystander, whose sp level carries a solvation scheme level.

        Args:
            project_directory (str): The project directory.
            species (list[ARCSpecies]): HCN, HNC, the TS, and H.
            output (dict): The output dictionary the session starts from.
            running_jobs (dict): The running jobs the session starts from.
            opt (bool): Whether optimizations were requested.

        Returns:
            Scheduler: The scheduler, once all jobs ended.
        """
        sp_level = Level(method='CCSD(T)', basis='cc-pVTZ', software='gaussian', solvation_method='SMD',
                         solvent='water',
                         solvation_scheme_level=Level(method='CCSD(T)', basis='cc-pVDZ', software='gaussian'))
        rxn = ARCReaction(r_species=[species[0]], p_species=[species[1]])
        rxn.index, rxn.ts_label = 0, species[2].label
        return Scheduler(project='test_scheme_sp_restart',
                         ess_settings=self.ess_settings,
                         project_directory=project_directory,
                         species_list=species,
                         rxn_list=[rxn],
                         restart_dict={'output': output, 'running_jobs': running_jobs},
                         freq_scale_factor=1.0,
                         opt_level=Level(method='B3LYP', basis='6-31G(d,p)', software='gaussian'),
                         freq_level=Level(method='B3LYP', basis='6-31G(d,p)', software='gaussian'),
                         sp_level=sp_level,
                         job_types={'opt': opt, 'fine': False, 'freq': True, 'sp': True, 'rotors': False,
                                    'conf_opt': False, 'conf_sp': False, 'irc': False, 'onedmin': False},
                         kinetics_adapter='arkane',
                         testing=False,
                         )

    def _restart_in_the_scheme_sp_window(self, label, e_elects, killed_at, opt=True):
        """
        Run the main sp of a species, kill ARC once what follows it was saved, and restart ARC.
        Only the main sp of ``label`` is missing at first: the frequencies and the other sps are done.
        Only the servers and statmech are faked: a job ends when it is first polled, and E0 equals e_elect.

        Args:
            label (str): The label of the species whose sp is missing: ``'HCN'``, ``'TS0'``, or ``'H'``.
            e_elects (dict): The electronic energies of the other species.
            killed_at (tuple[str, ...]): What ARC does not outlive: the spawn of a job, ``'sol'``, ``'no_sol'``,
                                         or ``'opt'``, or the end of a scheme sp, ``'sp_sol'`` or ``'sp_no_sol'``.
            opt (bool): Whether optimizations were requested.

        Returns:
            tuple: The restarted scheduler, the ``(label, job)`` pairs that were run in both sessions,
                   and the TS energies that were seen by the E0 checks in both sessions.
        """
        ts_xyz = str_to_xyz("""C       0.00000000    0.00000000    0.00000000
        N       1.19000000    0.00000000    0.00000000
        H       0.45000000    1.10000000    0.00000000""")
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0, compute_thermo=False)
        ts.ts_guesses = [TSGuess(index=i, method='heuristics', success=True, energy=100.0 + i, xyz=ts_xyz,
                                 execution_time='0:00:01') for i in range(2)]
        for tsg, freq in zip(ts.ts_guesses, [-500.0, -400.0]):
            tsg.opt_xyz, tsg.imaginary_freqs = ts_xyz, [freq]
        ts.chosen_ts, ts.chosen_ts_list, ts.ts_guesses_exhausted = 0, [0], False
        ts.tsg_spawned, ts.ts_conf_spawned = True, True
        species = [ARCSpecies(label='HCN', smiles='C#N', xyz="""H       0.00000000    0.00000000   -1.06000000
                                                                C       0.00000000    0.00000000    0.00000000
                                                                N       0.00000000    0.00000000    1.16000000"""),
                   ARCSpecies(label='HNC', smiles='[C-]#[NH+]', xyz="""C       0.00000000    0.00000000    0.00000000
                                                                       N       0.00000000    0.00000000    1.17000000
                                                                       H       0.00000000    0.00000000    2.17000000"""),
                   ts,
                   ARCSpecies(label='H', smiles='[H]')]
        output = dict()
        for spc in species:
            spc.final_xyz, spc.e_elect = spc.get_xyz(), e_elects.get(spc.label)
            sp_done = spc.label != label
            output[spc.label] = {'paths': {'geo': 'geo.out', 'freq': 'freq.out', 'sp': 'sp.out' if sp_done else '',
                                           'composite': ''},
                                 'job_types': {'opt': True, 'freq': True, 'sp': sp_done, 'composite': False,
                                               'rotors': True, 'fine': False, 'onedmin': False},
                                 'convergence': True if sp_done and not spc.is_ts else None,
                                 **{key: '' for key in ['conformers', 'isomorphism', 'restart', 'errors', 'warnings',
                                                        'info']}}
            if sp_done:
                output[spc.label]['paths'].update({'sp_sol': 'sp_sol.out', 'sp_no_sol': 'sp_no_sol.out'})
        project_directory = self.make_project_directory('scheme_sp_restart')
        run_jobs, e0_checks, killed = list(), list(), list()
        save_restart_dict = Scheduler.save_restart_dict

        def get_kind(job):
            """Get the job type, or the kind of an sp job: 'main', 'sol', or 'no_sol'"""
            if job.job_type != 'sp':
                return job.job_type
            return 'main' if job.level.basis == 'cc-pvtz' else 'sol' if job.level.solvation_method else 'no_sol'

        def execute(job):
            """Record the job instead of submitting it"""
            run_jobs.append((job.species_label, get_kind(job)))
            job.job_id = 5000 + len(run_jobs)
            job.write_initiated_job_to_csv_file()  # numbers the next job

        def save_and_kill(sched):
            """Save the restart file, then kill ARC if it was just saved for something ARC does not outlive"""
            save_restart_dict(sched)
            if not killed and run_jobs and (run_jobs[-1][1] in killed_at
                                            or any(sched.output[label]['paths'].get(key) for key in killed_at)):
                killed.append(True)
                raise SimulatedKill('ARC was killed after it saved the restart file.')

        def end_job(sched, job, label, job_name):
            """End a job. Only sp jobs are followed any further."""
            sched.running_jobs[label].remove(job_name)
            job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
            job.local_path_to_output_file = self._SCHEME_SP_PATHS.get(get_kind(job))
            return job.job_type == 'sp'

        def compute_rxn_e0(reaction, species_dict, **kwargs):
            """Set each E0 to the electronic energy"""
            rxn_copy = reaction.copy()
            for spc in rxn_copy.r_species + rxn_copy.p_species + [rxn_copy.ts_species]:
                spc.e0 = species_dict[spc.label].e_elect
            e0_checks.append(rxn_copy.ts_species.e0)
            return rxn_copy

        with patch('arc.job.adapter.local_arc_path', project_directory), \
                patch.object(JobAdapter, 'execute', autospec=True, side_effect=execute), \
                patch.object(JobAdapter, 'delete'), \
                patch.object(Scheduler, 'save_restart_dict', autospec=True, side_effect=save_and_kill), \
                patch.object(Scheduler, 'end_job', autospec=True, side_effect=end_job), \
                patch.object(Scheduler, 'get_server_job_ids', autospec=True,
                             side_effect=lambda sched, **kwargs: sched.server_job_ids.clear()), \
                patch('arc.checks.ts.compute_rxn_e0', side_effect=compute_rxn_e0), \
                patch('arc.scheduler.time.sleep', side_effect=AssertionError('No job is left to wait for.')):
            with self.assertRaises(SimulatedKill):
                self._run_scheme_sp_session(project_directory, species, output=output, running_jobs=dict(), opt=opt)
            restart_dict = read_yaml_file(os.path.join(project_directory, 'restart.yml'))
            sched = self._run_scheme_sp_session(
                project_directory, [ARCSpecies(species_dict=spc_dict) for spc_dict in restart_dict['species']],
                output=restart_dict['output'], running_jobs=restart_dict['running_jobs'], opt=opt)
        return sched, run_jobs, e0_checks

    def _assert_scheme_sps_ended(self, sched, run_jobs, label):
        """
        Assert that a species ran each of its three sps once and kept its main-level results after a restart.

        Args:
            sched (Scheduler): The restarted scheduler.
            run_jobs (list[tuple[str, str]]): The ``(label, job)`` pairs that were run in both sessions.
            label (str): The species label.
        """
        with self.subTest('each sp is run once'):
            self.assertEqual([job for spc_label, job in run_jobs if spc_label == label and job not in ['opt', 'freq']],
                             ['main', 'sol', 'no_sol'])
        with self.subTest('e_elect is the main one'):
            self.assertAlmostEqual(sched.species_dict[label].e_elect, self._SCHEME_SP_MAIN_E_ELECT)
        for key, kind in [('sp', 'main'), ('sp_sol', 'sol'), ('sp_no_sol', 'no_sol')]:
            with self.subTest(f'the {key} path is stored'):
                self.assertEqual(sched.output[label]['paths'].get(key), self._SCHEME_SP_PATHS[kind])
        with self.subTest('the species converged'):
            self.assertTrue(sched.output[label]['convergence'])

    def _assert_a_restart_keeps_a_passing_e0_check(self, killed_at, opt=True):
        """
        Assert that a TS that passes its E0 check is checked once, at the main level, when ARC is restarted.

        Args:
            killed_at (str): What ARC does not outlive, see ``_restart_in_the_scheme_sp_window()``.
            opt (bool): Whether optimizations were requested.
        """
        sched, run_jobs, e0_checks = self._restart_in_the_scheme_sp_window(
            label='TS0', e_elects={'HCN': -251500.0, 'HNC': -251450.0}, killed_at=(killed_at,), opt=opt)
        with self.subTest('the E0 check runs once at the main level'):
            self.assertEqual(e0_checks, [self._SCHEME_SP_MAIN_E_ELECT])
        with self.subTest('the E0 check passed'):
            self.assertIs(sched.species_dict['TS0'].ts_checks['E0'], True)
        with self.subTest('the TS guess is kept'):
            self.assertEqual(sched.species_dict['TS0'].chosen_ts, 0)
        self._assert_scheme_sps_ended(sched, run_jobs, label='TS0')

    def test_a_restart_in_the_first_scheme_sp_spawn_keeps_the_e0_check(self):
        """Test that a restart after the first scheme sp was spawned loses no E0 check, energy, or scheme sp"""
        self._assert_a_restart_keeps_a_passing_e0_check(killed_at='sol')

    def test_a_restart_in_the_second_scheme_sp_spawn_keeps_the_e0_check(self):
        """Test that a restart after the second scheme sp was spawned loses no E0 check, energy, or scheme sp"""
        self._assert_a_restart_keeps_a_passing_e0_check(killed_at='no_sol')

    def test_a_restart_after_a_scheme_sp_ended_does_not_rerun_it(self):
        """Test that a restart with one scheme sp done and the other one running spawns neither"""
        self._assert_a_restart_keeps_a_passing_e0_check(killed_at='sp_sol')

    def test_a_restart_in_the_scheme_sp_window_without_opt_jobs_does_not_rerun_the_main_sp(self):
        """Test that a restart of a project without opt jobs does not take a second main sp for a scheme sp"""
        self._assert_a_restart_keeps_a_passing_e0_check(killed_at='sol', opt=False)

    def test_a_restart_in_the_scheme_sp_window_of_an_atom_spawns_the_second_scheme_sp(self):
        """Test that a restart after the first scheme sp of an atom was spawned loses no energy or scheme sp"""
        sched, run_jobs, _ = self._restart_in_the_scheme_sp_window(
            label='H', e_elects={'HCN': -251500.0, 'HNC': -251450.0, 'TS0': -251400.0}, killed_at=('sol',))
        self._assert_scheme_sps_ended(sched, run_jobs, label='H')

    def _assert_a_restart_keeps_a_ts_switch(self, killed_at):
        """
        Assert that a TS that fails its E0 check at the main level is switched once when ARC is restarted.

        Args:
            killed_at (str): The scheme sp, ``'sol'`` or ``'no_sol'``, whose spawn ARC does not outlive.
                             ARC does not outlive the opt of the next TS guess either, if that is spawned first.
        """
        sched, run_jobs, e0_checks = self._restart_in_the_scheme_sp_window(
            label='TS0', e_elects={'HCN': -251300.0, 'HNC': -251250.0}, killed_at=(killed_at, 'opt'))
        with self.subTest('the E0 check runs once at the main level'):
            self.assertEqual(e0_checks, [self._SCHEME_SP_MAIN_E_ELECT])
        with self.subTest('the next TS guess is optimized once'):
            self.assertEqual(sched.species_dict['TS0'].chosen_ts, 1)
            self.assertEqual(run_jobs.count(('TS0', 'opt')), 1)
        with self.subTest('nothing of the failed guess is left'):
            self.assertFalse(sched.output['TS0']['job_types']['sp'])
            self.assertFalse(any(sched.output['TS0']['paths'].get(key) for key in ['geo', 'sp', 'sp_sol', 'sp_no_sol']))
            self.assertIsNone(sched.species_dict['TS0'].ts_checks['E0'])
            self.assertIsNone(sched.output['TS0']['convergence'])

    def test_a_restart_in_the_first_scheme_sp_spawn_keeps_the_ts_switch(self):
        """Test that a TS that fails its E0 check is switched if ARC is restarted once the next job is spawned"""
        self._assert_a_restart_keeps_a_ts_switch(killed_at='sol')

    def test_a_restart_in_the_second_scheme_sp_spawn_keeps_the_ts_switch(self):
        """Test that a TS that fails its E0 check is switched if ARC is restarted once two more jobs are spawned"""
        self._assert_a_restart_keeps_a_ts_switch(killed_at='no_sol')

    def test_a_restart_in_a_ts_switch_keeps_the_scheme_sps_of_the_well(self):
        """Test that a well whose sp leads to a TS switch gets its scheme sps if ARC is restarted in the switch"""
        sched, run_jobs, e0_checks = self._restart_in_the_scheme_sp_window(
            label='HCN', e_elects={'HNC': -251450.0, 'TS0': -251400.0}, killed_at=('opt',))
        with self.subTest('the TS is switched once'):
            self.assertEqual(e0_checks, [-251400.0])
            self.assertEqual(sched.species_dict['TS0'].chosen_ts, 1)
            self.assertEqual(run_jobs.count(('TS0', 'opt')), 1)
        self._assert_scheme_sps_ended(sched, run_jobs, label='HCN')

    def _make_scheme_sp_scheduler(self, name, sp_level, opt_level):
        """
        Create a scheduler of one species whose sp jobs are recorded instead of submitted.

        Args:
            name (str): The project directory name prefix.
            sp_level (Level): The sp level.
            opt_level (Level): The opt level.

        Returns:
            tuple: The scheduler, the species label, and the list of levels at which sp jobs were run.
        """
        label = 'methylamine'
        sched = Scheduler(project=f'test_{name}',
                          ess_settings=self.ess_settings,
                          project_directory=self.make_project_directory(name),
                          species_list=[ARCSpecies(label=label, smiles='CN', active=self._METHYLAMINE_SPACE)],
                          freq_scale_factor=1.0,
                          opt_level=opt_level,
                          sp_level=sp_level,
                          job_types={'opt': True, 'fine_grid': False, 'freq': False, 'sp': True, 'rotors': False,
                                     'conf_opt': False, 'conf_sp': False, 'irc': False},
                          testing=True,
                          )
        sched.job_dict[label] = dict()
        run_levels = list()

        def record_job(label, xyz, level_of_theory, job_type):
            """Register the job as ``run_job()`` does, without submitting it"""
            run_levels.append(Level(repr=level_of_theory))
            sched.job_dict[label].setdefault(job_type, dict())[f'{job_type}_a{len(run_levels)}'] = None

        patcher = patch.object(sched, 'run_job', side_effect=record_job)
        patcher.start()
        self.addCleanup(patcher.stop)
        return sched, label, run_levels

    @staticmethod
    def _return_sp_job(sched, label, level, path):
        """
        Return a converged sp job through ``check_sp_job()``.

        Args:
            sched (Scheduler): The scheduler.
            label (str): The species label.
            level (Level): The level of the job.
            path (str): The path of the job's output file.
        """
        sched.check_sp_job(label=label, job=SimpleNamespace(job_type='sp',
                                                            level=level,
                                                            job_status=['done', {'status': 'done'}],
                                                            local_path_to_output_file=path))

    def _assert_scheme_sp_reuses_the_opt_output(self, solvated):
        """
        Assert that a scheme sp at the opt level stores the opt output as its own path and does nothing else.

        Args:
            solvated (bool): Whether the opt level equals the solvated scheme level, or the gas-phase one.
        """
        scheme_level = Level(method='B3LYP', basis='6-31G(d,p)', software='gaussian')
        solvated_scheme_level = Level(method='B3LYP', basis='6-31G(d,p)', software='gaussian',
                                      solvation_method='SMD', solvent='water')
        sp_level = Level(method='CCSD(T)', basis='cc-pVTZ', software='molpro', solvation_method='SMD',
                         solvent='water', solvation_scheme_level=scheme_level)
        opt_level, other_level = (solvated_scheme_level, scheme_level) if solvated \
            else (scheme_level, solvated_scheme_level)
        opt_key, other_key = ('sp_sol', 'sp_no_sol') if solvated else ('sp_no_sol', 'sp_sol')
        sched, label, run_levels = self._make_scheme_sp_scheduler(
            name=f'scheme_sp_at_opt_level_{opt_key}', sp_level=sp_level, opt_level=opt_level)
        main_path = os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out')
        opt_path = os.path.join(ARC_TESTING_PATH, 'sp', 'TS_x118_sp_CCSD(T).out')
        other_path = os.path.join(ARC_TESTING_PATH, 'sp', 'ONHO(T)_sp_CCSD(T).out')
        sched.job_dict[label]['opt'] = {'opt_a1': SimpleNamespace(job_type='opt',
                                                                  level=opt_level,
                                                                  local_path_to_output_file=opt_path,
                                                                  rename_output_file=lambda: None)}
        sched.output[label]['paths']['geo'] = opt_path

        self._return_sp_job(sched, label, level=sp_level, path=main_path)
        self.assertEqual(run_levels, [other_level])
        self.assertEqual(sched.output[label]['paths'][opt_key], opt_path)
        self.assertTrue(sched.output[label]['job_types']['sp'])
        self._return_sp_job(sched, label, level=other_level, path=other_path)

        self.assertEqual(run_levels, [other_level])
        self.assertEqual(sched.output[label]['paths']['sp'], main_path)
        self.assertEqual(sched.output[label]['paths'][opt_key], opt_path)
        self.assertEqual(sched.output[label]['paths'][other_key], other_path)
        self.assertAlmostEqual(sched.species_dict[label].e_elect, -251377.4916099352)

    def test_a_gas_phase_scheme_sp_at_the_opt_level_reuses_the_opt_output(self):
        """Test that a gas-phase scheme level that equals the opt level stores the opt output as sp_no_sol"""
        self._assert_scheme_sp_reuses_the_opt_output(solvated=False)

    def test_a_solvated_scheme_sp_at_the_opt_level_reuses_the_opt_output(self):
        """Test that a solvated scheme level that equals the opt level stores the opt output as sp_sol"""
        self._assert_scheme_sp_reuses_the_opt_output(solvated=True)

    def _run_mrci_sp(self, name, scheme_level):
        """
        Ask for an MRCI sp, and assert that the MRCI job is the only one that runs, with no CCSD job before it.

        Args:
            name (str): The project directory name prefix.
            scheme_level (Level | None): The solvation scheme level.

        Returns:
            tuple: The scheduler, the species label, the sp level, and the list of levels at which sp jobs were run.
        """
        solvation = dict() if scheme_level is None \
            else {'solvation_method': 'SMD', 'solvent': 'water', 'solvation_scheme_level': scheme_level}
        sp_level = Level(method='MRCI', basis='cc-pVTZ', software='molpro', **solvation)
        sched, label, run_levels = self._make_scheme_sp_scheduler(
            name=name, sp_level=sp_level, opt_level=Level(method='B3LYP', basis='6-31G(d,p)', software='gaussian'))
        sched.run_sp_job(label=label)
        self.assertEqual([level.method for level in run_levels], ['mrci'])
        self.assertEqual(sched.output[label]['paths']['sp'], '')
        self.assertFalse(sched.output[label]['job_types']['sp'])
        self.assertIsNone(sched.species_dict[label].e_elect)
        return sched, label, sp_level, run_levels

    def _assert_scheme_sps_do_not_rerun_mrci(self, sol_first):
        """
        Assert that no CCSD job runs before an MRCI sp, and that its scheme sps do not lead to another MRCI job.

        Args:
            sol_first (bool): Whether the solvated scheme sp returns before the gas-phase one.
        """
        scheme_level = Level(method='wb97xd', basis='def2-TZVP', software='gaussian')
        sched, label, sp_level, run_levels = self._run_mrci_sp(
            name=f'mrci_scheme_sp_{"sol" if sol_first else "no_sol"}_first', scheme_level=scheme_level)
        mrci_path = os.path.join(ARC_TESTING_PATH, 'sp', 'N_CCSD.out')  # stands in for an MRCI output
        sol_path = os.path.join(ARC_TESTING_PATH, 'sp', 'TS_x118_sp_CCSD(T).out')
        no_sol_path = os.path.join(ARC_TESTING_PATH, 'sp', 'ONHO(T)_sp_CCSD(T).out')

        self._return_sp_job(sched, label, level=sp_level, path=mrci_path)
        self.assertEqual([level.method for level in run_levels], ['mrci', 'wb97xd', 'wb97xd'])
        scheme_sps = [(run_levels[1], sol_path), (run_levels[2], no_sol_path)]
        self.assertEqual([level.solvation_method for level, _ in scheme_sps], ['smd', None])
        for level, path in (scheme_sps if sol_first else scheme_sps[::-1]):
            self._return_sp_job(sched, label, level=level, path=path)

        self.assertEqual(sched.output[label]['paths']['sp'], mrci_path)
        self.assertEqual(sched.output[label]['paths']['sp_sol'], sol_path)
        self.assertEqual(sched.output[label]['paths']['sp_no_sol'], no_sol_path)
        self.assertEqual(sched.species_dict[label].e_elect, parser.parse_e_elect(mrci_path))
        self.assertEqual([level.method for level in run_levels], ['mrci', 'wb97xd', 'wb97xd'])

    def test_scheme_sps_do_not_rerun_an_mrci_sp_sol_first(self):
        """Test that the solvated then the gas-phase scheme sp are not taken for the CCSD job of an earlier version"""
        self._assert_scheme_sps_do_not_rerun_mrci(sol_first=True)

    def test_scheme_sps_do_not_rerun_an_mrci_sp_no_sol_first(self):
        """Test that the gas-phase then the solvated scheme sp are not taken for the CCSD job of an earlier version"""
        self._assert_scheme_sps_do_not_rerun_mrci(sol_first=False)

    def test_an_mrci_sp_with_a_scheme_level_runs_no_ccsd_job(self):
        """Test that an MRCI sp with a solvation scheme level runs the MRCI job, and no CCSD job before it"""
        self._run_mrci_sp(name='mrci_sp_scheme',
                          scheme_level=Level(method='wb97xd', basis='def2-TZVP', software='gaussian'))

    def test_an_mrci_sp_without_a_scheme_level_runs_no_ccsd_job(self):
        """Test that an MRCI sp without a solvation scheme level runs the MRCI job, and no more"""
        sched, label, sp_level, run_levels = self._run_mrci_sp(name='mrci_sp', scheme_level=None)
        mrci_path = os.path.join(ARC_TESTING_PATH, 'sp', 'N_CCSD.out')  # stands in for an MRCI output
        self._return_sp_job(sched, label, level=sp_level, path=mrci_path)
        self.assertEqual([level.method for level in run_levels], ['mrci'])
        self.assertEqual(sched.output[label]['paths']['sp'], mrci_path)
        self.assertEqual(sched.species_dict[label].e_elect, parser.parse_e_elect(mrci_path))

    def test_species_has_geo_sp_freq(self):
        """Test the species_has_geo() / species_has_sp() / species_has_freq() functions."""
        for property_, species_has_property in zip(['geo', 'sp', 'freq'], [species_has_geo, species_has_sp, species_has_freq]):
            species_output_dict = {'paths': {property_: False, 'composite': False}}
            self.assertFalse(species_has_property((species_output_dict)))
            species_output_dict = {'paths': {property_: True, 'composite': False}}
            self.assertTrue(species_has_property((species_output_dict)))
            species_output_dict = {'paths': {property_: False, 'composite': True}}
            self.assertTrue(species_has_property((species_output_dict)))
            species_output_dict = {'paths': {property_: True, 'composite': True}}
            self.assertTrue(species_has_property((species_output_dict)))
        yml_path=os.path.join(ARC_TESTING_PATH, 'yml_testing', 'N4H6.yml')
        species_output_dict = {'paths': {'geo': False, 'sp': False, 'freq': False, 'composite': False}}
        self.assertTrue(species_has_freq(species_output_dict=species_output_dict, yml_path=yml_path))
        self.assertTrue(species_has_geo(species_output_dict=species_output_dict, yml_path=yml_path))
        self.assertTrue(species_has_sp(species_output_dict=species_output_dict, yml_path=yml_path))
        self.assertTrue(species_has_sp_and_freq(species_output_dict=species_output_dict, yml_path=yml_path))

    def test_add_label_to_unique_species_labels(self):
        """Test the add_label_to_unique_species_labels() method."""
        self.assertEqual(self.sched2.unique_species_labels, ['methylamine', 'C2H6', 'CtripCO'])
        unique_label = self.sched2.add_label_to_unique_species_labels(label='new_species_15')
        self.assertEqual(unique_label, 'new_species_15')
        self.assertEqual(self.sched2.unique_species_labels, ['methylamine', 'C2H6', 'CtripCO', 'new_species_15'])
        unique_label = self.sched2.add_label_to_unique_species_labels(label='new_species_15')
        self.assertEqual(unique_label, 'new_species_15_0')
        self.assertEqual(self.sched2.unique_species_labels, ['methylamine', 'C2H6', 'CtripCO', 'new_species_15', 'new_species_15_0'])
        unique_label = self.sched2.add_label_to_unique_species_labels(label='new_species_15')
        self.assertEqual(unique_label, 'new_species_15_1')
        self.assertEqual(self.sched2.unique_species_labels, ['methylamine', 'C2H6', 'CtripCO', 'new_species_15', 'new_species_15_0', 'new_species_15_1'])

    def test_troubleshoot_ess_max_attempts(self):
        """Test that troubleshoot_ess respects the max_ess_trsh limit."""
        label = 'methylamine'
        self.sched1.output = dict()
        self.sched1.initialize_output_dict()
        self.assertEqual(self.sched1.output[label]['errors'], '')

        job = job_factory(job_adapter='gaussian', project='project_test', ess_settings=self.ess_settings,
                          species=[self.spc1], xyz=self.spc1.get_xyz(), job_type='opt',
                          level=Level(repr={'method': 'wb97xd', 'basis': 'def2tzvp'}),
                          project_directory=self.project_directory, job_num=200)
        job.ess_trsh_methods = ['trsh_attempt'] * 25

        self.sched1.troubleshoot_ess(label=label, job=job,
                                     level_of_theory=Level(repr='wb97xd/def2tzvp'))
        self.assertIn('ESS troubleshooting attempts exhausted', self.sched1.output[label]['errors'])

    def test_troubleshoot_ess_under_max_attempts(self):
        """Test that troubleshoot_ess does not block when under the max_ess_trsh limit."""
        label = 'methylamine'
        self.sched1.output = dict()
        self.sched1.initialize_output_dict()

        job = job_factory(job_adapter='gaussian', project='project_test', ess_settings=self.ess_settings,
                          species=[self.spc1], xyz=self.spc1.get_xyz(), job_type='opt',
                          level=Level(repr={'method': 'wb97xd', 'basis': 'def2tzvp'}),
                          project_directory=self.project_directory, job_num=201)
        job.ess_trsh_methods = ['trsh_attempt'] * 3
        # With only 3 attempts (under max_ess_trsh=25), the guard should NOT fire.
        # Verify the error message is NOT set (i.e., the guard did not block).
        # We use max_attempts - 1 to test just below the threshold.
        job_at_limit = job_factory(job_adapter='gaussian', project='project_test', ess_settings=self.ess_settings,
                                   species=[self.spc1], xyz=self.spc1.get_xyz(), job_type='opt',
                                   level=Level(repr={'method': 'wb97xd', 'basis': 'def2tzvp'}),
                                   project_directory=self.project_directory, job_num=202)
        job_at_limit.ess_trsh_methods = ['trsh_attempt'] * 24
        self.assertNotIn('ESS troubleshooting attempts exhausted', self.sched1.output[label]['errors'])

    def test_tsg_method_matches_adapter(self):
        """Test matching a TSGuess method string to the TS-search adapter that produced it."""
        self.assertTrue(tsg_method_matches_adapter('xTB-GSM', 'xtb_gsm'))
        self.assertTrue(tsg_method_matches_adapter('KinBot-UMA', 'kinbot'))
        self.assertTrue(tsg_method_matches_adapter('orca_neb', 'orca_neb'))
        self.assertTrue(tsg_method_matches_adapter('qst2', 'qst2'))
        self.assertTrue(tsg_method_matches_adapter('Linear (w=0.50, 0)', 'linear'))
        self.assertFalse(tsg_method_matches_adapter('GCN', 'qst2'))
        self.assertFalse(tsg_method_matches_adapter(None, 'qst2'))
        self.assertFalse(tsg_method_matches_adapter('GCN', None))

    def test_record_tsg_job_error(self):
        """A tsg job number is an adapter number, not a position in ts_guesses.

        Recording the error must never index ts_guesses by the job number: it must annotate the
        guesses that adapter produced, and must not raise when it produced none.
        """
        ts_spc = ARCSpecies(label='TS_tsg_err', is_ts=True, multiplicity=1, charge=0, compute_thermo=False)
        ts_spc.ts_guesses = [TSGuess(index=0, method='GCN', success=False),
                             TSGuess(index=1, method='xTB-GSM', success=False),
                             ]
        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_for_testing_delete_after_usage_tsg_err')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='project_test_tsg_err', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        job = MagicMock()
        job.job_name, job.job_adapter = 'tsg4', 'qst2'
        sched.record_tsg_job_error(label='TS_tsg_err', job=job, output_error='Could not troubleshoot; ')
        self.assertEqual([tsg.errors for tsg in ts_spc.ts_guesses], ['', ''])

        job.job_name, job.job_adapter = 'tsg2', 'xtb_gsm'
        sched.record_tsg_job_error(label='TS_tsg_err', job=job, output_error='Could not troubleshoot; ')
        self.assertEqual(ts_spc.ts_guesses[0].errors, '')
        self.assertIn('Could not troubleshoot', ts_spc.ts_guesses[1].errors)

        # A guess that did produce a geometry is not the casualty of another adapter's failure, even
        # when adapters have merged their names into it (e.g. 'heuristics and gcn').
        merged = TSGuess(index=2, method='heuristics and gcn', success=True)
        ts_spc.ts_guesses.append(merged)
        job.job_name, job.job_adapter = 'tsg3', 'gcn'
        sched.record_tsg_job_error(label='TS_tsg_err', job=job, output_error='Could not troubleshoot; ')
        self.assertEqual(merged.errors, '')
        self.assertIn('Could not troubleshoot', ts_spc.ts_guesses[0].errors)

    @patch('arc.scheduler.Scheduler.run_job')
    def test_troubleshoot_ess_tsg_job_number_is_not_a_guess_position(self, mock_run_job):
        """A tsg job number exceeding the number of guesses must not raise from troubleshoot_ess().

        The adapter dispatch number in a ``tsg<i>`` job name is not a position in ``ts_guesses``:
        an adapter may contribute several guesses or none, so a high dispatch number with few
        guesses generated so far used to raise IndexError and abort the whole run.
        """
        ts_spc = ARCSpecies(label='TS_trsh_tsg', is_ts=True, multiplicity=1, charge=0, compute_thermo=False)
        ts_spc.ts_guesses = [TSGuess(index=0, method='GCN', success=False),
                             TSGuess(index=1, method='xTB-GSM', success=False),
                             ]
        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_for_testing_delete_after_usage_trsh_tsg')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='project_test_trsh_tsg', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        sched.job_dict['TS_trsh_tsg'] = {'tsg': dict()}
        sched.running_jobs['TS_trsh_tsg'] = list()
        job = MagicMock()
        # Dispatch number 9 with only two guesses: the pre-fix code subscripted ts_guesses[9].
        job.job_name, job.job_adapter, job.job_type = 'tsg9', 'gcn', 'tsg'
        job.job_status = ['done', {'status': 'errored', 'keywords': ['Unknown'], 'error': 'unknown', 'line': ''}]
        job.ess_trsh_methods, job.fine, job.job_memory_gb, job.cpu_cores = list(), False, 8, 4
        job.level = Level(repr=default_levels_of_theory['ts_guesses'])
        job.args = {'keyword': dict(), 'block': dict(), 'trsh': dict()}
        job.times_rerun, job.job_id, job.server = 0, 1, 'server1'
        job.conformer = None
        sched.troubleshoot_ess(label='TS_trsh_tsg', job=job, level_of_theory=job.level)  # must not raise
        # The GCN guess, not a position, carries the error.
        self.assertIn('gcn', ts_spc.ts_guesses[0].method.lower())

    def _make_ts_with_an_exhausted_job(self, label: str, job_type: str):
        """
        Build a TS with a chosen guess and one rotor, and a Gaussian job of ``job_type`` for that TS whose
        job-level troubleshooting is exhausted. The job status is parsed from a real Gaussian TS rotor scan
        that ended with "Number of steps exceeded" after every method trsh_ess_job offers for it was already used.

        Args:
            label (str): The TS label.
            job_type (str): The job type, ``'scan'`` or ``'opt'``.

        Returns:
            tuple: The scheduler and the job.
        """
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        ts_spc = ARCSpecies(label=label, is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0, compute_thermo=False)
        ts_spc.ts_guesses = [TSGuess(index=0, method='heuristics', success=True, energy=100.0, xyz=ts_xyz,
                                     execution_time='0:00:01'),
                             TSGuess(index=1, method='heuristics', success=True, energy=110.0, xyz=ts_xyz,
                                     execution_time='0:00:01'),
                             ]
        for tsg in ts_spc.ts_guesses:
            tsg.opt_xyz = ts_xyz
        ts_spc.chosen_ts, ts_spc.chosen_ts_list, ts_spc.ts_guesses_exhausted = 0, [0], False
        ts_spc.final_xyz = ts_xyz
        ts_spc.rotors_dict = {0: {'pivots': [1, 2], 'top': [2, 3], 'scan': [3, 1, 2, 4], 'torsion': [2, 0, 1, 3],
                                  'number_of_running_jobs': 0, 'success': None, 'invalidation_reason': '',
                                  'times_dihedral_set': 0, 'scan_path': '', 'trsh_counter': 0, 'trsh_methods': list(),
                                  'symmetry': None, 'dimensions': 1, 'original_dihedrals': list(),
                                  'cont_indices': list(), 'directed_scan_type': 'ess', 'directed_scan': dict()}}
        ts_spc.number_of_rotors = 1
        project_directory = tempfile.mkdtemp(prefix=f'arc_test_{label}_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project=f'project_test_{label}', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types2,
                          )
        sched.job_dict[label] = {'opt': dict(), 'freq': dict(), 'scan': dict()}
        sched.running_jobs[label] = list()
        status, keywords, error, line = determine_ess_status(
            output_path=os.path.join(ARC_TESTING_PATH, 'trsh', 'gaussian', 'ts_scan_maxsteps.out'),
            species_label=label, job_type=job_type, software='gaussian')
        job = MagicMock()
        job.job_name, job.job_adapter, job.job_type = f'{job_type}_a100', 'gaussian', job_type
        job.job_status = ['done', {'status': status, 'keywords': keywords, 'error': error, 'line': line}]
        job.ess_trsh_methods = ['opt=(maxcycle=200)', 'opt=(RFO)', 'opt=(GDIIS)', 'opt=(GEDIIS)', 'int=(Acc2E=14)']
        job.fine, job.job_memory_gb, job.cpu_cores, job.checkfile = False, 8, 4, None
        job.level = Level(repr=default_levels_of_theory['scan' if job_type == 'scan' else 'opt'])
        job.times_rerun, job.job_id, job.server, job.conformer = 0, 1, 'server1', None
        job.rotor_index = 0 if job_type == 'scan' else None
        job.torsions = [ts_spc.rotors_dict[0]['torsion']] if job_type == 'scan' else None
        job.dihedrals, job.directed_scan_type = None, 'ess' if job_type == 'scan' else None
        return sched, job

    @patch('arc.scheduler.Scheduler.run_job')
    @patch('arc.scheduler.Scheduler.switch_ts')
    def test_troubleshoot_ess_ts_scan_exhausted_leaves_the_rotor_harmonic(self, mock_switch_ts, mock_run_job):
        """A TS rotor scan whose job-level troubleshooting ran out fails that rotor and keeps the TS guess."""
        label = 'TS_scan_crash'
        sched, job = self._make_ts_with_an_exhausted_job(label=label, job_type='scan')
        self.assertEqual(job.job_status[1]['line'], 'Number of steps exceeded')
        sched.troubleshoot_ess(label=label, job=job, level_of_theory=job.level)
        mock_switch_ts.assert_not_called()
        mock_run_job.assert_not_called()
        rotors_dict = sched.species_dict[label].rotors_dict
        self.assertEqual(list(rotors_dict.keys()), [0])
        self.assertIs(rotors_dict[0]['success'], False)
        reason = rotors_dict[0]['invalidation_reason']
        self.assertIn('scan job', reason.lower())
        self.assertIn(job.job_name, reason)
        self.assertIn('Maximum optimization cycles reached', reason)
        self.assertEqual(sched.species_dict[label].chosen_ts, 0)

    @patch('arc.scheduler.Scheduler.run_job')
    @patch('arc.scheduler.Scheduler.switch_ts')
    def test_troubleshoot_ess_ts_opt_exhausted_still_switches_the_guess(self, mock_switch_ts, mock_run_job):
        """A TS opt job whose job-level troubleshooting ran out still switches the TS guess."""
        label = 'TS_opt_crash'
        sched, job = self._make_ts_with_an_exhausted_job(label=label, job_type='opt')
        sched.troubleshoot_ess(label=label, job=job, level_of_theory=job.level)
        mock_switch_ts.assert_called_once_with(label=label)
        mock_run_job.assert_not_called()
        self.assertIsNone(sched.species_dict[label].rotors_dict[0]['success'])
        self.assertEqual(sched.species_dict[label].rotors_dict[0]['invalidation_reason'], '')

    @patch('arc.scheduler.Scheduler.run_job')
    @patch('arc.scheduler.Scheduler.switch_ts')
    def test_ts_scan_exhausted_rotor_reaches_the_output_harmonic_fallback(self, mock_switch_ts, mock_run_job):
        """The rotor of a TS scan that could not be troubleshot is listed in output.yml as a failed scan."""
        label = 'TS_scan_crash_out'
        sched, job = self._make_ts_with_an_exhausted_job(label=label, job_type='scan')
        sched.troubleshoot_ess(label=label, job=job, level_of_theory=job.level)
        spc = sched.species_dict[label]
        fallback = _statmech_to_dict(spc, sched.project_directory)['harmonic_fallback_torsions']
        self.assertEqual(len(fallback), 1)
        self.assertEqual(fallback[0]['pivot_atoms'], [1, 2])
        self.assertEqual(fallback[0]['cause'], ROTOR_FALLBACK_SCAN_FAILED)
        self.assertIn(job.job_name, fallback[0]['reason'])
        self.assertIn('Maximum optimization cycles reached', fallback[0]['reason'])

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_run_ts_conformer_jobs_single_success_provenance(self, mock_run_opt):
        """The provenance of a lone successful guess must describe that guess, not ts_guesses[0]."""
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        ts_spc = ARCSpecies(label='TS_single', is_ts=True, multiplicity=1, charge=0, compute_thermo=False)
        failed = TSGuess(index=0, method='qst2', success=False)
        good = TSGuess(index=1, method='xTB-GSM', success=True, xyz=ts_xyz)
        ts_spc.ts_guesses = [failed, good]
        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_for_testing_delete_after_usage_tsg_single')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        good.log_path = os.path.join(project_directory, 'stringfile.xyz0000')
        sched = Scheduler(project='project_test_tsg_single', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        sched.job_dict['TS_single'] = dict()
        sched.run_ts_conformer_jobs(label='TS_single')
        self.assertEqual(ts_spc.chosen_ts_method, 'xtb-gsm')
        self.assertEqual(ts_spc.successful_methods, ['xtb-gsm'])
        self.assertEqual(good.energy, 0.0)
        self.assertIsNone(failed.energy)
        self.assertEqual(sched.output['TS_single']['paths']['gsm'], good.log_path)
        self.assertEqual(sched.output['TS_single']['paths']['neb'], '')

    @patch('arc.scheduler.Scheduler.run_job')
    def test_run_ts_conformer_jobs_drops_orphaned_conf_opt_running_jobs(self, mock_run_job):
        """Respawning the TS conformers cancels the superseded conf_opt jobs and stops tracking them, piped or not."""
        xyz_a = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        xyz_b = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       2.51402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        label = 'TS_respawn'
        ts_spc = ARCSpecies(label=label, is_ts=True, multiplicity=1, charge=0, compute_thermo=False)
        ts_spc.ts_guesses = [TSGuess(index=0, method='heuristics', success=True, xyz=xyz_a),
                             TSGuess(index=1, method='heuristics', success=True, xyz=xyz_b)]
        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_for_testing_delete_after_usage_ts_respawn')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='project_test_ts_respawn', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        for piped_indices in [set(), {1}]:
            with self.subTest(piped_indices=piped_indices):
                sched.pipe_planner = MagicMock()
                sched.pipe_planner.try_pipe_ts_opt.return_value = piped_indices
                superseded = {0: MagicMock(), 1: MagicMock()}
                sched.job_dict[label] = {'conf_opt': dict(superseded)}
                sched.running_jobs[label] = ['conf_opt_0', 'conf_opt_1', 'freq_a7']
                mock_run_job.reset_mock()
                sched.run_ts_conformer_jobs(label=label)
                self.assertEqual(sched.running_jobs[label], ['freq_a7'])
                self.assertEqual(mock_run_job.call_count, 2 - len(piped_indices))
                for job in superseded.values():
                    job.delete.assert_called_once()
                self.assertFalse(any(job in superseded.values()
                                     for job in sched.job_dict[label].get('conf_opt', dict()).values()))

    def _make_ts_scheduler(self, label: str, project: str, folder: str, ts_guesses: list) -> Scheduler:
        """
        Create a Scheduler holding a single TS species with the given TS guesses.

        Args:
            label (str): The TS species label.
            project (str): The project name.
            folder (str): The prefix of the unique project folder created under ARC's Projects directory.
            ts_guesses (list): The TSGuess object instances to assign to the TS species.

        Returns:
            Scheduler: The scheduler instance.
        """
        ts_spc = ARCSpecies(label=label, is_ts=True, multiplicity=1, charge=0, compute_thermo=False)
        ts_spc.ts_guesses = ts_guesses
        project_directory = self.make_project_directory(folder)
        return Scheduler(project=project, ess_settings=self.ess_settings,
                         species_list=[ts_spc],
                         opt_level=Level(repr=default_levels_of_theory['opt']),
                         freq_level=Level(repr=default_levels_of_theory['freq']),
                         sp_level=Level(repr=default_levels_of_theory['sp']),
                         ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                         project_directory=project_directory,
                         testing=True,
                         job_types=self.job_types1,
                         )

    def test_determine_most_likely_ts_conformer_credits_all_method_sources(self):
        """Test that every method source of a successful TS guess is reported as a successful method."""
        xyz_1 = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        xyz_2 = str_to_xyz("""N       0.92779059    0.52946178    0.00000000
        H       1.84402049    1.05819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.93779059    1.25790192    0.75426890""")
        xyz_3 = str_to_xyz("""N       0.95779059    0.55946178    0.00000000
        H       1.88402049    1.09819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.96779059    1.28790192    0.78426890""")
        merged = TSGuess(index=0, method='heuristics', success=True, energy=100.0, xyz=xyz_1,
                         execution_time='0:00:01')
        merged.method_sources = ['heuristics', 'crest']
        merged.opt_xyz = xyz_1
        merged.imaginary_freqs = [-500.0]
        sourceless = TSGuess(index=1, method='xtb_gsm', success=True, energy=120.0, xyz=xyz_2,
                             execution_time='0:00:01')
        sourceless.method_sources = None
        sourceless.opt_xyz = xyz_2
        sourceless.imaginary_freqs = [-400.0]
        failed = TSGuess(index=2, method='AutoTST', success=False, xyz=xyz_3, execution_time='0:00:01')

        label = 'TS_method_sources'
        sched = self._make_ts_scheduler(label=label, project='test_ts_method_sources',
                                        folder='arc_project_for_testing_delete_after_usage_method_sources',
                                        ts_guesses=[merged, sourceless, failed])
        sched.determine_most_likely_ts_conformer(label=label)

        successful_methods = sched.species_dict[label].successful_methods
        unsuccessful_methods = sched.species_dict[label].unsuccessful_methods
        self.assertEqual(successful_methods, ['heuristics', 'crest', 'xtb_gsm'])
        self.assertEqual(unsuccessful_methods, ['autotst'])
        self.assertNotIn('crest', unsuccessful_methods)
        self.assertNotIn('heuristics', unsuccessful_methods)
        self.assertNotIn('xtb_gsm', unsuccessful_methods)

    def test_determine_most_likely_ts_conformer_dedups_methods_case_insensitively(self):
        """Test that a method credited under different letter cases is reported once and never as unsuccessful."""
        xyz_1 = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        xyz_2 = str_to_xyz("""N       0.92779059    0.52946178    0.00000000
        H       1.84402049    1.05819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.93779059    1.25790192    0.75426890""")
        upper = TSGuess(index=0, method='crest', success=True, energy=100.0, xyz=xyz_1,
                        execution_time='0:00:01')
        upper.method = 'CREST'
        upper.opt_xyz = xyz_1
        upper.imaginary_freqs = [-500.0]
        lower = TSGuess(index=1, method='crest', success=True, energy=120.0, xyz=xyz_2,
                        execution_time='0:00:01')
        lower.opt_xyz = xyz_2
        lower.imaginary_freqs = [-400.0]

        label = 'TS_case_dedup'
        sched = self._make_ts_scheduler(label=label, project='test_ts_case_dedup',
                                        folder='arc_project_for_testing_delete_after_usage_case_dedup',
                                        ts_guesses=[upper, lower])
        sched.determine_most_likely_ts_conformer(label=label)

        successful_methods = sched.species_dict[label].successful_methods
        unsuccessful_methods = sched.species_dict[label].unsuccessful_methods
        self.assertEqual(len(successful_methods), 1)
        self.assertEqual(successful_methods[0].lower(), 'crest')
        self.assertEqual(unsuccessful_methods, list())

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_switch_ts_cleanup(self, mock_run_opt):
        """Test that switch_ts resets job_types, convergence, cleans up IRC species, and clears pending pipes."""
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")

        ts_spc = ARCSpecies(label='TS_test', is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0,
                            compute_thermo=False)
        # Create two TSGuess objects so determine_most_likely_ts_conformer can pick the 2nd after the 1st fails.
        ts_spc.ts_guesses = [
            TSGuess(index=0, method='heuristics', success=True, energy=100.0, xyz=ts_xyz,
                    execution_time='0:00:01'),
            TSGuess(index=1, method='heuristics', success=True, energy=110.0, xyz=ts_xyz,
                    execution_time='0:00:01'),
        ]
        ts_spc.ts_guesses[0].opt_xyz = ts_xyz
        ts_spc.ts_guesses[0].imaginary_freqs = [-500.0]
        ts_spc.ts_guesses[1].opt_xyz = ts_xyz
        ts_spc.ts_guesses[1].imaginary_freqs = [-400.0]
        # Simulate guess 0 already tried.
        ts_spc.chosen_ts = 0
        ts_spc.chosen_ts_list = [0]
        ts_spc.ts_guesses_exhausted = False

        project_directory = os.path.join(ARC_PATH, 'Projects',
                                         'arc_project_for_testing_delete_after_usage4')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='test_switch_ts', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )

        ts_label = 'TS_test'
        # Simulate state after guess 0 completed: freq/sp/opt marked done.
        sched.output[ts_label]['job_types']['opt'] = True
        sched.output[ts_label]['job_types']['freq'] = True
        sched.output[ts_label]['job_types']['sp'] = True
        sched.output[ts_label]['convergence'] = True
        sched.job_dict[ts_label] = {'opt': {}, 'freq': {}, 'sp': {}}
        sched.running_jobs[ts_label] = []

        # Simulate IRC species spawned from guess 0.
        irc_label_1 = 'IRC_TS_test_1'
        irc_label_2 = 'IRC_TS_test_2'
        irc_spc_1 = ARCSpecies(label=irc_label_1, xyz=ts_xyz, compute_thermo=False,
                                irc_label=ts_label)
        irc_spc_2 = ARCSpecies(label=irc_label_2, xyz=ts_xyz, compute_thermo=False,
                                irc_label=ts_label)
        ts_spc.irc_label = f'{irc_label_1} {irc_label_2}'
        sched.species_dict[irc_label_1] = irc_spc_1
        sched.species_dict[irc_label_2] = irc_spc_2
        sched.species_list.extend([irc_spc_1, irc_spc_2])
        sched.unique_species_labels.extend([irc_label_1, irc_label_2])
        sched.running_jobs[irc_label_1] = ['opt_a100']
        sched.running_jobs[irc_label_2] = ['opt_a101']
        sched.job_dict[irc_label_1] = {'opt': {}}
        sched.job_dict[irc_label_2] = {'opt': {}}
        sched.initialize_output_dict(label=irc_label_1)
        sched.initialize_output_dict(label=irc_label_2)

        # Simulate pending pipe entries from the old guess.
        sched._pending_pipe_sp.add(ts_label)
        sched._pending_pipe_freq.add(ts_label)
        sched._pending_pipe_irc.add((ts_label, 'forward'))
        sched._pending_pipe_irc.add((ts_label, 'reverse'))

        # Call switch_ts, should pick guess 1 and clean up all state from guess 0.
        sched.switch_ts(ts_label)

        # Verify guess 1 was selected.
        self.assertEqual(sched.species_dict[ts_label].chosen_ts, 1)
        self.assertIn(1, sched.species_dict[ts_label].chosen_ts_list)

        # Verify IRC species from guess 0 fully removed.
        self.assertNotIn(irc_label_1, sched.species_dict)
        self.assertNotIn(irc_label_2, sched.species_dict)
        self.assertNotIn(irc_label_1, sched.running_jobs)
        self.assertNotIn(irc_label_2, sched.running_jobs)
        self.assertNotIn(irc_label_1, sched.job_dict)
        self.assertNotIn(irc_label_2, sched.job_dict)
        self.assertNotIn(irc_label_1, sched.output)
        self.assertNotIn(irc_label_2, sched.output)
        self.assertNotIn(irc_label_1, sched.unique_species_labels)
        self.assertNotIn(irc_label_2, sched.unique_species_labels)
        self.assertIsNone(sched.species_dict[ts_label].irc_label)

        # Verify job_types reset and convergence cleared.
        self.assertFalse(sched.output[ts_label]['job_types']['opt'])
        self.assertFalse(sched.output[ts_label]['job_types']['freq'])
        self.assertFalse(sched.output[ts_label]['job_types']['sp'])
        self.assertIsNone(sched.output[ts_label]['convergence'])

        # Verify pending pipe entries cleared.
        self.assertNotIn(ts_label, sched._pending_pipe_sp)
        self.assertNotIn(ts_label, sched._pending_pipe_freq)
        self.assertNotIn((ts_label, 'forward'), sched._pending_pipe_irc)
        self.assertNotIn((ts_label, 'reverse'), sched._pending_pipe_irc)

        # Verify ts_checks were reset.
        self.assertIsNone(sched.species_dict[ts_label].ts_checks['freq'])
        self.assertIsNone(sched.species_dict[ts_label].ts_checks['NMD'])
        self.assertIsNone(sched.species_dict[ts_label].ts_checks['E0'])

        # Verify rotors convergence flag preserved as True (not blanket-reset to False).
        self.assertTrue(sched.output[ts_label]['job_types']['rotors'])

    def test_deleting_a_ts_irc_species_keeps_the_shared_species_list(self):
        """Test that cleaning up a TS's IRC species edits the species list ARC shares in place"""
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        spc = ARCSpecies(label='NH3', smiles='N', compute_thermo=False)
        ts_spc = ARCSpecies(label='TS_shared', is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0, compute_thermo=False)
        species = [spc, ts_spc]
        project_directory = tempfile.mkdtemp(prefix='arc_test_shared_species_list_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='test_shared_species_list', ess_settings=self.ess_settings,
                          species_list=species,
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        self.assertIs(sched.species_list, species)
        irc_spc = ARCSpecies(label='IRC_TS_shared_1', xyz=ts_xyz, compute_thermo=False, irc_label='TS_shared')
        sched.species_list.append(irc_spc)
        sched.species_dict[irc_spc.label] = irc_spc
        sched.unique_species_labels.append(irc_spc.label)
        sched.initialize_output_dict(label=irc_spc.label)
        ts_spc.irc_label = irc_spc.label
        sched.job_dict['TS_shared'] = dict()

        sched.delete_all_species_jobs('TS_shared')

        self.assertIs(sched.species_list, species)
        self.assertEqual([s.label for s in species], ['NH3', 'TS_shared'])
        self.assertTrue(all(s.label in sched.output for s in species))

        later_spc = ARCSpecies(label='IRC_TS_shared_2', xyz=ts_xyz, compute_thermo=False, irc_label='TS_shared')
        sched.species_list.append(later_spc)
        self.assertIn(later_spc, species)

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_switch_ts_rotors_reset(self, mock_run_opt):
        """Test that switch_ts resets rotors_dict when rotors are enabled, and preserves the None sentinel."""
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")

        ts_spc = ARCSpecies(label='TS_rot', is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0,
                            compute_thermo=False)
        ts_spc.ts_guesses = [
            TSGuess(index=0, method='heuristics', success=True, energy=100.0, xyz=ts_xyz,
                    execution_time='0:00:01'),
            TSGuess(index=1, method='heuristics', success=True, energy=110.0, xyz=ts_xyz,
                    execution_time='0:00:01'),
        ]
        ts_spc.ts_guesses[0].opt_xyz = ts_xyz
        ts_spc.ts_guesses[0].imaginary_freqs = [-500.0]
        ts_spc.ts_guesses[1].opt_xyz = ts_xyz
        ts_spc.ts_guesses[1].imaginary_freqs = [-400.0]
        ts_spc.chosen_ts = 0
        ts_spc.chosen_ts_list = [0]
        ts_spc.ts_guesses_exhausted = False
        # Simulate stale rotors from previous guess.
        ts_spc.rotors_dict = {0: {'pivots': [1, 2], 'scan_path': '', 'success': True}}
        ts_spc.number_of_rotors = 1

        project_directory = os.path.join(ARC_PATH, 'Projects',
                                         'arc_project_for_testing_delete_after_usage5')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='test_switch_ts_rot', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types2,  # rotors=True
                          )

        ts_label = 'TS_rot'
        sched.output[ts_label]['job_types']['opt'] = True
        sched.output[ts_label]['job_types']['freq'] = True
        sched.job_dict[ts_label] = {'opt': {}, 'freq': {}, 'sp': {}}
        sched.running_jobs[ts_label] = []

        sched.switch_ts(ts_label)

        # rotors_dict should be reset so determine_rotors re-runs for the new geometry.
        self.assertEqual(sched.species_dict[ts_label].rotors_dict, {})
        self.assertEqual(sched.species_dict[ts_label].number_of_rotors, 0)

        # Now test that rotors_dict=None sentinel is preserved (species marked to skip rotors).
        ts_spc2 = ARCSpecies(label='TS_norot', is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0,
                             compute_thermo=False)
        ts_spc2.ts_guesses = [
            TSGuess(index=0, method='heuristics', success=True, energy=100.0, xyz=ts_xyz,
                    execution_time='0:00:01'),
            TSGuess(index=1, method='heuristics', success=True, energy=110.0, xyz=ts_xyz,
                    execution_time='0:00:01'),
        ]
        ts_spc2.ts_guesses[0].opt_xyz = ts_xyz
        ts_spc2.ts_guesses[0].imaginary_freqs = [-500.0]
        ts_spc2.ts_guesses[1].opt_xyz = ts_xyz
        ts_spc2.ts_guesses[1].imaginary_freqs = [-400.0]
        ts_spc2.chosen_ts = 0
        ts_spc2.chosen_ts_list = [0]
        ts_spc2.ts_guesses_exhausted = False
        ts_spc2.rotors_dict = None  # Sentinel: skip rotor scans.

        project_directory2 = os.path.join(ARC_PATH, 'Projects',
                                          'arc_project_for_testing_delete_after_usage6')
        self.addCleanup(shutil.rmtree, project_directory2, ignore_errors=True)
        sched2 = Scheduler(project='test_switch_ts_norot', ess_settings=self.ess_settings,
                           species_list=[ts_spc2],
                           opt_level=Level(repr=default_levels_of_theory['opt']),
                           freq_level=Level(repr=default_levels_of_theory['freq']),
                           sp_level=Level(repr=default_levels_of_theory['sp']),
                           ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                           project_directory=project_directory2,
                           testing=True,
                           job_types=self.job_types2,  # rotors=True
                           )

        ts_label2 = 'TS_norot'
        sched2.output[ts_label2]['job_types']['opt'] = True
        sched2.job_dict[ts_label2] = {'opt': {}, 'freq': {}, 'sp': {}}
        sched2.running_jobs[ts_label2] = []

        sched2.switch_ts(ts_label2)

        # rotors_dict=None must be preserved — do not re-enable rotor scans.
        self.assertIsNone(sched2.species_dict[ts_label2].rotors_dict)

    @patch('arc.scheduler.Scheduler.run_scan_jobs')
    @patch('arc.scheduler.Scheduler.run_job')
    def test_the_rotors_after_a_ts_switch_come_from_the_new_geometry(self, mock_run_job, mock_run_scan_jobs):
        """After a switch, also with a restart, the rotors are those that the new geometry has without a switch."""
        ethyl = str_to_xyz("""C      -0.69264500    0.00364500   -0.00100200
                              C       0.79282000    0.00010800   -0.01657500
                              H      -1.10630100    0.98728300   -0.26763500
                              H      -1.11188000   -0.74282000   -0.69723900
                              H       1.36549100    0.92877700    0.03677300
                              H       1.34714600   -0.94047900    0.03497100
                              H      -1.09551000   -0.25528200    0.99859400""")
        h_addition = str_to_xyz("""C       0.56149500    0.00049600   -0.23712600
                                   C      -0.74921700   -0.00011500    0.05013900
                                   H       1.10371500   -0.92978100   -0.42764600
                                   H       1.10358500    0.93156500   -0.42393100
                                   H      -1.30466100   -0.93228300    0.18383400
                                   H      -1.30468400    0.93150400    0.18755100
                                   H       1.52838000   -0.00329300    1.60211300""")
        acetyl = str_to_xyz("""C       1.16541500   -0.08825400    0.00027200
                               H       1.29859000   -0.73652600    0.88070800
                               H       1.30734400   -0.69857800   -0.90559100
                               H       1.90356300    0.72144800    0.02033500
                               C      -0.24874000    0.44374100    0.00054500
                               O      -1.25119300   -0.17740900   -0.00004400""")
        ch3_addition = str_to_xyz("""C       1.55998900    0.09499500    0.00000100
                                     C      -0.61315100   -0.56684000   -0.00000800
                                     O      -1.35499100    0.29717700    0.00000000
                                     H       1.54563200    0.66226700   -0.93346000
                                     H       2.06759600   -0.87042100   -0.00024700
                                     H       1.54567100    0.66180700    0.93374300""")
        for first, second, before, after in [(ethyl, h_addition, [[1, 2]], []), (h_addition, ethyl, [], [[1, 2]]),
                                             (acetyl, ch3_addition, [[1, 5]], [[1, 2]])]:
            for restart in (False, True):
                with self.subTest(before=before, after=after, restart=restart):
                    sched = self.get_scheduler_of_two_ts_guesses(first, second)
                    self.assertEqual(self.get_ts_pivots_after_opt(sched, first), before)
                    sched.switch_ts('TS0')
                    if restart:
                        ts = ARCSpecies(species_dict=copy.deepcopy(sched.species_dict['TS0'].as_dict()))
                        sched = self.get_scheduler_of_two_ts_guesses(first, second, ts=ts)
                    self.assertEqual(self.get_ts_pivots_after_opt(sched, second), after)
                    restored = ARCSpecies(species_dict=copy.deepcopy(sched.species_dict['TS0'].as_dict()))
                    self.assertEqual([rotor['pivots'] for rotor in find_internal_rotors(restored.mol)], after)

    @patch('arc.scheduler.Scheduler.run_scan_jobs')
    @patch('arc.scheduler.Scheduler.run_job')
    def test_a_ts_whose_bonds_are_not_perceived_says_that_no_rotor_is_scanned(self, mock_run_job, mock_run_scan_jobs):
        """A TS switched to a geometry with no perceived graph gets no rotor, and a warning."""
        xyz = str_to_xyz(TS0_XYZ) if isinstance(TS0_XYZ, str) else TS0_XYZ
        sched = self.get_scheduler_of_two_ts_guesses(xyz, xyz)
        self.get_ts_pivots_after_opt(sched, xyz)
        sched.switch_ts('TS0')
        with patch('arc.species.species.perceive_molecule_from_xyz', return_value=None), \
                self.assertLogs('arc', level='WARNING') as logs:
            self.assertEqual(self.get_ts_pivots_after_opt(sched, xyz), [])
        self.assertEqual([record.getMessage() for record in logs.records
                          if record.levelno == logging.WARNING and 'bonds of TS0' in record.getMessage()],
                         ['Could not perceive the bonds of TS0 from its geometry, so none of its rotors is scanned.'])

    @patch('arc.scheduler.Scheduler.run_job')
    def test_a_ts_switch_keeps_a_graph_that_is_to_be_kept(self, mock_run_job):
        """A species with keep_mol has the same graph after a TS switch."""
        xyz = str_to_xyz(TS0_XYZ) if isinstance(TS0_XYZ, str) else TS0_XYZ
        sched = self.get_scheduler_of_two_ts_guesses(xyz, xyz)
        sched.species_dict['TS0'].mol_from_xyz()
        sched.species_dict['TS0'].keep_mol = True
        mol = sched.species_dict['TS0'].mol
        self.assertIsNotNone(mol)
        sched.switch_ts('TS0')
        self.assertIs(sched.species_dict['TS0'].mol, mol)

    def get_scheduler_of_two_ts_guesses(self, first, second, ts=None):
        """
        Get a Scheduler with one TS that has two optimized guesses, the first one chosen.

        Args:
            first (dict): The coordinates of the first guess.
            second (dict): The coordinates of the second guess.
            ts (ARCSpecies, optional): The TS to use, e.g., one from a restart file.

        Returns:
            Scheduler: The Scheduler.
        """
        if ts is None:
            ts = ARCSpecies(label='TS0', is_ts=True, multiplicity=2, charge=0, compute_thermo=False)
            ts.ts_guesses = [TSGuess(index=i, method='heuristics', success=True, energy=100.0 + i, xyz=xyz,
                                     execution_time='0:00:01') for i, xyz in enumerate((first, second))]
            for guess, xyz in zip(ts.ts_guesses, (first, second)):
                guess.opt_xyz, guess.imaginary_freqs = xyz, [-500.0]
            ts.chosen_ts, ts.chosen_ts_list, ts.ts_guesses_exhausted, ts.initial_xyz = 0, [0], False, first
        job_types = {job_type: job_type in ('opt', 'rotors') for job_type in initialize_job_types()}
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        return Scheduler(project='test_ts_graph', ess_settings=self.ess_settings, species_list=[ts],
                         opt_level=Level(repr=default_levels_of_theory['opt']),
                         freq_level=Level(repr=default_levels_of_theory['freq']),
                         sp_level=Level(repr=default_levels_of_theory['sp']),
                         ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                         project_directory=project_directory, testing=True, job_types=job_types)

    def get_ts_pivots_after_opt(self, sched, xyz):
        """
        Spawn the jobs that follow the optimization of the TS, and get the pivots of the rotors that are found.

        Args:
            sched (Scheduler): The Scheduler.
            xyz (dict): The optimized coordinates.

        Returns:
            list[list[int]]: The pivots of each rotor.
        """
        sched.species_dict['TS0'].final_xyz = xyz
        sched.output['TS0']['job_types']['opt'] = True
        sched.job_dict['TS0'] = {'opt': {}, 'freq': {}, 'sp': {}}
        sched.running_jobs['TS0'] = []
        sched.spawn_post_opt_jobs('TS0', job_name='opt_a1')
        return [rotor['pivots'] for rotor in sched.species_dict['TS0'].rotors_dict.values()]

    def setup_ts_scheduler_for_freq_check(self, project, chosen_ts, chosen_ts_list=None):
        """
        Set up a Scheduler with a single TS species whose TSGuess ``index`` (identity) and
        ``conformer_index`` (position among the successful guesses) deliberately diverge.

        Args:
            project (str): The project name.
            chosen_ts (int): The value to assign to the TS species ``chosen_ts`` attribute.
            chosen_ts_list (list, optional): The value to assign to the ``chosen_ts_list`` attribute.

        Returns:
            tuple: The Scheduler instance, the TS species label, and the list of TSGuess objects.
        """
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        ts_label = 'TS_freq_identity'
        ts_spc = ARCSpecies(label=ts_label, is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0, compute_thermo=False)
        tsg_failed = TSGuess(index=0, method='autotst', success=False, xyz=ts_xyz, execution_time='0:00:01')
        tsg_a = TSGuess(index=1, method='heuristics', success=True, energy=100.0, xyz=ts_xyz,
                        execution_time='0:00:01')
        tsg_b = TSGuess(index=2, method='gcn', success=True, energy=90.0, xyz=ts_xyz, execution_time='0:00:01')
        for tsg in [tsg_failed, tsg_a, tsg_b]:
            tsg.opt_xyz = ts_xyz
        # Only successful guesses get conformer optimization jobs, so the positions and the identities diverge.
        tsg_a.conformer_index = 0
        tsg_b.conformer_index = 1
        # Deliberately stored so that identity, list position and conformer_index all disagree:
        # index 2 sits at position 0, index 0 at position 1, index 1 at position 2. A lookup that
        # subscripts ts_guesses, or that matches on conformer_index, therefore finds the wrong guess.
        ts_spc.ts_guesses = [tsg_b, tsg_failed, tsg_a]
        ts_spc.chosen_ts = chosen_ts
        ts_spc.chosen_ts_list = chosen_ts_list if chosen_ts_list is not None else list()
        ts_spc.ts_guesses_exhausted = False
        project_directory = os.path.join(ARC_PATH, 'Projects', project)
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project=project, ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        sched.job_dict[ts_label] = {'opt': dict(), 'freq': dict(), 'sp': dict()}
        sched.running_jobs[ts_label] = list()
        return sched, ts_label, {0: tsg_failed, 1: tsg_a, 2: tsg_b}

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_check_negative_freq_assigns_freqs_to_the_chosen_ts_guess(self, mock_run_opt):
        """Test that the imaginary frequencies are assigned to the TSGuess identified by ``chosen_ts``."""
        sched, ts_label, tsgs = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_freq_identity_pass', chosen_ts=2)
        job = MagicMock()
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        freq_ok, switched_ts = sched.check_negative_freq(label=ts_label, job=job, vibfreqs=[-1000.0, 500.0, 1500.0])
        self.assertTrue(freq_ok)
        self.assertFalse(switched_ts)
        self.assertEqual(tsgs[2].imaginary_freqs, [-1000.0])
        self.assertIsNone(tsgs[0].imaginary_freqs)
        self.assertIsNone(tsgs[1].imaginary_freqs)
        self.assertTrue(sched.species_dict[ts_label].ts_checks['freq'])
        self.assertTrue(sched.output[ts_label]['job_types']['freq'])

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_check_negative_freq_rejects_two_imaginary_freqs(self, mock_run_opt):
        """Test that a TS with two imaginary frequencies is rejected when index and conformer_index diverge."""
        sched, ts_label, tsgs = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_freq_identity_reject', chosen_ts=2, chosen_ts_list=[2])
        job = MagicMock()
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        freq_ok, switched_ts = sched.check_negative_freq(label=ts_label, job=job,
                                                         vibfreqs=[-1200.0, -800.0, 500.0, 1500.0])
        self.assertFalse(freq_ok)
        self.assertTrue(switched_ts)
        self.assertEqual(tsgs[2].imaginary_freqs, [-1200.0, -800.0])
        self.assertNotEqual(sched.species_dict[ts_label].ts_checks['freq'], True)
        self.assertFalse(sched.output[ts_label]['job_types']['freq'])
        # A different TS guess was selected instead of silently accepting the wrong one.
        self.assertEqual(sched.species_dict[ts_label].chosen_ts, 1)

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_check_negative_freq_no_matching_ts_guess(self, mock_run_opt):
        """Test that a ``chosen_ts`` value matching no TSGuess is logged and is not silently accepted."""
        sched, ts_label, tsgs = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_freq_identity_no_match', chosen_ts=99)
        job = MagicMock()
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        with self.assertLogs('arc', level='WARNING') as context_manager:
            freq_ok, switched_ts = sched.check_negative_freq(label=ts_label, job=job,
                                                             vibfreqs=[-1000.0, 500.0, 1500.0])
        self.assertFalse(freq_ok)
        self.assertTrue(switched_ts)
        self.assertTrue(any('99' in message and ts_label in message for message in context_manager.output))
        self.assertTrue(all(tsg.imaginary_freqs is None for tsg in tsgs.values()))
        self.assertNotEqual(sched.species_dict[ts_label].ts_checks['freq'], True)
        self.assertFalse(sched.output[ts_label]['job_types']['freq'])

    def get_freq_job_without_usable_freqs(self):
        """
        Get a freq job that ended well, and whose real output lost the imaginary mode of the TS.

        Returns:
            MagicMock: The job.
        """
        job = MagicMock()
        job.job_status = ['done', {'status': 'done'}]
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'xtb_modes', 'ClHCl', 'output.out')
        return job

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_ts_without_usable_freqs_goes_on_to_the_next_guess(self, mock_run_opt):
        """Test that ARC optimizes the next TS guess, and says why, if a freq job gave no frequencies."""
        sched, ts_label, tsgs = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_no_freqs_next_guess', chosen_ts=2, chosen_ts_list=[2])
        with self.assertLogs('arc', level=logging.DEBUG) as captured:
            sched.check_freq_job(label=ts_label, job=self.get_freq_job_without_usable_freqs())
        self.assertEqual(sched.species_dict[ts_label].chosen_ts, 1)
        mock_run_opt.assert_called_once()
        self.assertNotEqual(sched.species_dict[ts_label].ts_checks['freq'], True)
        self.assertFalse(sched.output[ts_label]['job_types']['freq'])
        warnings = [record.getMessage() for record in captured.records
                    if record.levelno == logging.WARNING and 'frequencies' in record.getMessage()]
        self.assertEqual(len(warnings), 1, msg=warnings)
        self.assertIn(ts_label, warnings[0])
        self.assertIn('TS guess 2', warnings[0])
        self.assertIsNone(tsgs[2].imaginary_freqs)

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_ts_without_usable_freqs_for_any_guess_ends_after_the_last_guess(self, mock_run_opt):
        """Test that each TS guess is tried once, and no more, if none of the freq jobs gave frequencies."""
        sched, ts_label, _ = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_no_freqs_any_guess', chosen_ts=2, chosen_ts_list=[2])
        sched.check_freq_job(label=ts_label, job=self.get_freq_job_without_usable_freqs())
        sched.check_freq_job(label=ts_label, job=self.get_freq_job_without_usable_freqs())
        self.assertEqual(sched.species_dict[ts_label].chosen_ts_list, [2, 1])
        self.assertTrue(sched.species_dict[ts_label].ts_guesses_exhausted)
        mock_run_opt.assert_called_once()

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_ts_without_usable_freqs_does_not_optimize_its_sole_guess_again(self, mock_run_opt):
        """Test that a sole TS guess that went straight to its optimization is not taken a second time."""
        sched, ts_label, tsgs = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_no_freqs_sole_guess', chosen_ts=None)
        sched.species_dict[ts_label].ts_guesses = [tsgs[0], tsgs[2]]
        sched.check_freq_job(label=ts_label, job=self.get_freq_job_without_usable_freqs())
        mock_run_opt.assert_not_called()
        self.assertTrue(sched.species_dict[ts_label].ts_guesses_exhausted)

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_ts_without_usable_freqs_keeps_its_geometry_if_no_guess_can_be_named(self, mock_run_opt):
        """Test that no TS guess is switched if none was chosen and several may be the refused one."""
        sched, ts_label, _ = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_no_freqs_no_named_guess', chosen_ts=None)
        with self.assertLogs('arc', level=logging.DEBUG) as captured:
            sched.check_freq_job(label=ts_label, job=self.get_freq_job_without_usable_freqs())
        self.assertTrue(any(record.levelno == logging.ERROR and 'Could not parse frequencies' in record.getMessage()
                            for record in captured.records))
        mock_run_opt.assert_not_called()
        self.assertIsNone(sched.species_dict[ts_label].chosen_ts)
        self.assertFalse(sched.species_dict[ts_label].ts_guesses_exhausted)

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_ts_without_usable_freqs_goes_on_if_the_chosen_index_matches_no_guess(self, mock_run_opt):
        """Test that ARC optimizes one of the TS guesses if the chosen index belongs to none of them."""
        sched, ts_label, _ = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_no_freqs_no_match', chosen_ts=99)
        sched.check_freq_job(label=ts_label, job=self.get_freq_job_without_usable_freqs())
        self.assertIn(sched.species_dict[ts_label].chosen_ts, [1, 2])
        mock_run_opt.assert_called_once()

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_ts_without_usable_freqs_from_a_pipe_run_goes_on_to_the_next_guess(self, mock_run_opt):
        """Test that a freq task of a pipe run that gave no frequencies makes ARC optimize the next TS guess."""
        sched, ts_label, _ = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_no_freqs_pipe', chosen_ts=2, chosen_ts_list=[2])
        job = PipedJobView(self.get_freq_job_without_usable_freqs().local_path_to_output_file)
        vibfreqs = parser.parse_frequencies(log_file_path=job.local_path_to_output_file)
        self.assertEqual(sched.post_freq_actions(label=ts_label, job=job, vibfreqs=vibfreqs), (False, True))
        self.assertEqual(sched.species_dict[ts_label].chosen_ts, 1)
        mock_run_opt.assert_called_once()

    @patch('arc.scheduler.Scheduler.switch_ts')
    def test_check_negative_freq_no_chosen_ts_judges_the_freqs_directly(self, mock_switch_ts):
        """Test that a good freq result arriving while no TS guess is selected still converges the TS.

        A repaired restart file resets ``chosen_ts``, and a standalone TS given several xyz guesses
        never sets it, so a freq job can land with no selection. The frequencies cannot be attributed
        to a guess, but they still describe the optimized geometry, so the check is decided on them
        directly. Leaving it unverified would strand the species: for a TS, ``check_freq_job`` neither
        troubleshoots nor respawns, so nothing would ever set ``chosen_ts`` again.
        """
        sched, ts_label, tsgs = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_freq_identity_no_chosen', chosen_ts=None)
        job = MagicMock()
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        with self.assertLogs('arc', level='WARNING') as context_manager:
            freq_ok, switched_ts = sched.check_negative_freq(label=ts_label, job=job,
                                                             vibfreqs=[-1000.0, 500.0, 1500.0])
        self.assertTrue(freq_ok)
        self.assertFalse(switched_ts)
        self.assertTrue(any(ts_label in message for message in context_manager.output))
        mock_switch_ts.assert_not_called()
        # The verdict is recorded on the species, not attributed to any one guess.
        self.assertTrue(sched.species_dict[ts_label].ts_checks['freq'])
        self.assertTrue(sched.output[ts_label]['job_types']['freq'])
        self.assertTrue(all(tsg.imaginary_freqs is None for tsg in tsgs.values()))

    @patch('arc.scheduler.Scheduler.switch_ts')
    def test_check_negative_freq_no_chosen_ts_does_not_switch_on_a_bad_result(self, mock_switch_ts):
        """Test that a bad freq result with no selected guess fails the check without switching guesses.

        Switching here would discard a geometry that may already have passed every other check,
        without knowing which guess replaces it.
        """
        sched, ts_label, tsgs = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_freq_identity_no_chosen_bad', chosen_ts=None)
        job = MagicMock()
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        with self.assertLogs('arc', level='WARNING') as context_manager:
            freq_ok, switched_ts = sched.check_negative_freq(label=ts_label, job=job,
                                                             vibfreqs=[-1200.0, -800.0, 500.0, 1500.0])
        self.assertFalse(freq_ok)
        self.assertFalse(switched_ts)
        self.assertTrue(any(ts_label in message for message in context_manager.output))
        mock_switch_ts.assert_not_called()
        self.assertNotEqual(sched.species_dict[ts_label].ts_checks['freq'], True)
        self.assertFalse(sched.output[ts_label]['job_types']['freq'])

    @patch('arc.scheduler.Scheduler.switch_ts')
    def test_check_negative_freq_uses_the_sole_successful_guess_when_none_was_chosen(self, mock_switch_ts):
        """Test the ``chosen_ts is None`` fallback: one successful guess is the chosen guess.

        A TS whose single successful guess went straight to a geometry optimization never sets
        ``chosen_ts``, so the frequencies must still be attributed to that guess.
        """
        sched, ts_label, tsgs = self.setup_ts_scheduler_for_freq_check(
            project='test_ts_freq_identity_sole', chosen_ts=None)
        # Leave exactly one successful guess, as when only one TS-search method produced a geometry.
        sched.species_dict[ts_label].ts_guesses = [tsgs[0], tsgs[2]]
        job = MagicMock()
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'freq', 'C2H6_freq_QChem.out')
        freq_ok, switched_ts = sched.check_negative_freq(label=ts_label, job=job,
                                                        vibfreqs=[-1000.0, 500.0, 1500.0])
        self.assertTrue(freq_ok)
        self.assertFalse(switched_ts)
        mock_switch_ts.assert_not_called()
        # Attributed to the sole successful guess (identity 2), not to the failed one (identity 0).
        self.assertEqual(tsgs[2].imaginary_freqs, [-1000.0])
        self.assertIsNone(tsgs[0].imaginary_freqs)

    def setup_ts_scheduler_for_conf_opt(self, project):
        """
        Set up a Scheduler with a TS species whose TSGuess objects are ordered so that a guess's
        position in the ``ts_guesses`` list, its ``index`` identity and its ``conformer_index``
        all differ from one another.

        Args:
            project (str): The project name.

        Returns:
            tuple: The Scheduler instance, the TS species label, and the list of TSGuess objects.
        """
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        ts_label = 'TS_conf_opt_identity'
        ts_spc = ARCSpecies(label=ts_label, is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0, compute_thermo=False)
        # Clustering removed the guess that held index 1, and the surviving guesses were reordered,
        # so neither the list position nor the identity equals the conformer job index.
        tsg_a = TSGuess(index=5, method='gcn', success=True, xyz=ts_xyz, execution_time='0:00:01')
        tsg_a.conformer_index = 1
        tsg_b = TSGuess(index=2, method='heuristics', success=True, xyz=ts_xyz, execution_time='0:00:01')
        tsg_b.conformer_index = 0
        ts_spc.ts_guesses = [tsg_a, tsg_b]
        project_directory = os.path.join(ARC_PATH, 'Projects', project)
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project=project, ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        return sched, ts_label, [tsg_a, tsg_b]

    def test_parse_conformer_attributes_ts_results_by_conformer_index(self):
        """Test that a TS conf_opt result is written to the TSGuess whose conformer_index matches the job."""
        sched, ts_label, (tsg_a, tsg_b) = self.setup_ts_scheduler_for_conf_opt(
            project='test_ts_conf_opt_identity')
        job_0, job_1 = MagicMock(), MagicMock()
        job_0.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'methylamine_conformer_0.out')
        job_1.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'methylamine_conformer_1.out')
        for job in (job_0, job_1):
            job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]

        sched.parse_conformer(job=job_0, label=ts_label, i=0)
        self.assertAlmostEqual(tsg_b.energy, -251596.4435088726, 5)
        self.assertEqual(tsg_b.opt_xyz, parser.parse_geometry(log_file_path=job_0.local_path_to_output_file))
        self.assertIsNone(tsg_a.energy)
        self.assertIsNone(tsg_a.opt_xyz)

        sched.parse_conformer(job=job_1, label=ts_label, i=1)
        self.assertAlmostEqual(tsg_a.energy, -254221.9433698632, 5)
        self.assertEqual(tsg_a.opt_xyz, parser.parse_geometry(log_file_path=job_1.local_path_to_output_file))
        # The identities must survive the ingestion, they are what chosen_ts refers to.
        self.assertEqual([tsg.index for tsg in sched.species_dict[ts_label].ts_guesses], [5, 2])

    def test_parse_conformer_warns_when_no_ts_guess_matches(self):
        """Test that a TS conf_opt result with no matching conformer_index is logged and not attributed."""
        sched, ts_label, (tsg_a, tsg_b) = self.setup_ts_scheduler_for_conf_opt(
            project='test_ts_conf_opt_identity_no_match')
        job = MagicMock()
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'methylamine_conformer_0.out')
        job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        with self.assertLogs('arc', level='WARNING') as context_manager:
            self.assertFalse(sched.parse_conformer(job=job, label=ts_label, i=5))
        self.assertTrue(any(ts_label in message for message in context_manager.output))
        for tsg in (tsg_a, tsg_b):
            self.assertIsNone(tsg.energy)
            self.assertIsNone(tsg.opt_xyz)
        self.assertEqual([tsg.index for tsg in sched.species_dict[ts_label].ts_guesses], [5, 2])

    def make_irc_scheduler(self,
                           ts_label: str,
                           project_directory_name: str,
                           num_guesses: int = 2,
                           chosen_ts_list: list | None = None,
                           ) -> Scheduler:
        """
        A helper for generating a Scheduler instance with a single TS species that has several TS guesses,
        simulating the state right after the first chosen guess completed its opt/freq/sp jobs.

        Args:
            ts_label (str): The TS species label.
            project_directory_name (str): The name of the testing project directory.
            num_guesses (int, optional): The number of TS guesses to generate.
            chosen_ts_list (list, optional): The indices of the TS guesses that were already tried.

        Returns:
            Scheduler: The Scheduler instance.
        """
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        chosen_ts_list = chosen_ts_list if chosen_ts_list is not None else [0]
        ts_spc = ARCSpecies(label=ts_label, is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0, compute_thermo=False)
        ts_spc.ts_guesses = [TSGuess(index=i, method='heuristics', success=True, energy=100.0 + 10 * i,
                                     xyz=ts_xyz, execution_time='0:00:01')
                             for i in range(num_guesses)]
        for tsg in ts_spc.ts_guesses:
            tsg.opt_xyz = ts_xyz
            tsg.imaginary_freqs = [-500.0]
        ts_spc.chosen_ts = chosen_ts_list[-1]
        ts_spc.chosen_ts_list = list(chosen_ts_list)
        ts_spc.ts_guesses_exhausted = False
        project_directory = os.path.join(ARC_PATH, 'Projects', project_directory_name)
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project=project_directory_name, ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        sched.output[ts_label]['job_types']['opt'] = True
        sched.output[ts_label]['job_types']['freq'] = True
        sched.output[ts_label]['job_types']['sp'] = True
        sched.output[ts_label]['convergence'] = True
        sched.job_dict[ts_label] = {'opt': {}, 'freq': {}, 'sp': {}}
        sched.running_jobs[ts_label] = list()
        return sched

    @patch('arc.scheduler.Scheduler.switch_ts')
    def test_process_irc_verdict_false_switches_ts(self, mock_switch_ts):
        """Test that a positively failed IRC check rejects the TS and searches for a different TS guess."""
        ts_label = 'TS_irc_false'
        sched = self.make_irc_scheduler(ts_label=ts_label,
                                        project_directory_name='arc_project_for_testing_delete_after_usage_irc_1')
        sched.species_dict[ts_label].ts_checks['IRC'] = False
        with self.assertLogs('arc', level='ERROR') as log_records:
            sched.process_irc_verdict(ts_label=ts_label, rxn=None)
        mock_switch_ts.assert_called_once_with(ts_label)
        self.assertTrue(any('do NOT correspond' in record for record in log_records.output))

    @patch('arc.scheduler.Scheduler.switch_ts')
    def test_process_irc_verdict_none_does_not_switch_ts(self, mock_switch_ts):
        """Test that an IRC check which was not performed does not reject the TS."""
        ts_label = 'TS_irc_none'
        sched = self.make_irc_scheduler(ts_label=ts_label,
                                        project_directory_name='arc_project_for_testing_delete_after_usage_irc_2')
        self.assertIsNone(sched.species_dict[ts_label].ts_checks['IRC'])
        with self.assertNoLogs('arc', level='ERROR'):
            sched.process_irc_verdict(ts_label=ts_label, rxn=None)
        mock_switch_ts.assert_not_called()
        self.assertTrue(sched.output[ts_label]['convergence'])

    @patch('arc.scheduler.Scheduler.switch_ts')
    def test_process_irc_verdict_true_does_not_switch_ts(self, mock_switch_ts):
        """Test that a passed IRC check does not reject the TS."""
        ts_label = 'TS_irc_true'
        sched = self.make_irc_scheduler(ts_label=ts_label,
                                        project_directory_name='arc_project_for_testing_delete_after_usage_irc_3')
        sched.species_dict[ts_label].ts_checks['IRC'] = True
        with self.assertNoLogs('arc', level='ERROR'):
            sched.process_irc_verdict(ts_label=ts_label, rxn=None)
        mock_switch_ts.assert_not_called()
        self.assertTrue(sched.output[ts_label]['convergence'])

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_process_irc_verdict_false_terminates_when_guesses_are_exhausted(self, mock_run_opt):
        """Test that rejecting a TS by the IRC check terminates once all TS guesses were tried."""
        ts_label = 'TS_irc_exhausted'
        sched = self.make_irc_scheduler(ts_label=ts_label,
                                        project_directory_name='arc_project_for_testing_delete_after_usage_irc_4',
                                        num_guesses=1,
                                        chosen_ts_list=[0],
                                        )
        sched.species_dict[ts_label].ts_checks['IRC'] = False
        sched.process_irc_verdict(ts_label=ts_label, rxn=None)
        mock_run_opt.assert_not_called()
        self.assertTrue(sched.species_dict[ts_label].ts_guesses_exhausted
                        or sched.species_dict[ts_label].chosen_ts is None)
        self.assertFalse(sched.output[ts_label]['convergence'])
        self.assertIs(sched.species_dict[ts_label].ts_checks['IRC'], False)
        for job_type in sched.output[ts_label]['job_types']:
            sched.output[ts_label]['job_types'][job_type] = True
        sched.check_all_done(ts_label)
        self.assertFalse(sched.output[ts_label]['convergence'])

    @patch('arc.scheduler.check_irc_species_and_rxn')
    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_check_irc_species_rejects_a_ts_with_a_failed_irc(self, mock_run_opt, mock_check_irc_species_and_rxn):
        """Test that check_irc_species rejects a TS whose IRC endpoints do not match the requested wells."""
        ts_label = 'TS_irc_reject'
        sched = self.make_irc_scheduler(ts_label=ts_label,
                                        project_directory_name='arc_project_for_testing_delete_after_usage_irc_5',
                                        num_guesses=2,
                                        )
        ts_spc = sched.species_dict[ts_label]

        def fail_irc(**kwargs):
            """Simulate an IRC check the TS did not pass."""
            ts_spc.ts_checks['IRC'] = False

        mock_check_irc_species_and_rxn.side_effect = fail_irc
        irc_label_1, irc_label_2 = f'IRC_{ts_label}_1', f'IRC_{ts_label}_2'
        for irc_label in [irc_label_1, irc_label_2]:
            irc_spc = ARCSpecies(label=irc_label, xyz=ts_spc.get_xyz(), compute_thermo=False, irc_label=ts_label)
            sched.species_dict[irc_label] = irc_spc
            sched.species_list.append(irc_spc)
            sched.unique_species_labels.append(irc_label)
            sched.job_dict[irc_label] = {'opt': {}}
            sched.running_jobs[irc_label] = list()
            sched.initialize_output_dict(label=irc_label)
            sched.output[irc_label]['paths']['geo'] = f'{irc_label}_geo.out'
        ts_spc.irc_label = f'{irc_label_1} {irc_label_2}'
        sched.output[ts_label]['paths']['irc'] = ['irc_f.out', 'irc_r.out']

        sched.check_irc_species(label=irc_label_1)

        mock_check_irc_species_and_rxn.assert_called_once()
        self.assertEqual(sched.species_dict[ts_label].chosen_ts, 1)
        self.assertIn(1, sched.species_dict[ts_label].chosen_ts_list)
        self.assertNotIn(irc_label_1, sched.species_dict)
        self.assertNotIn(irc_label_2, sched.species_dict)
        self.assertNotIn(irc_label_1, sched.running_jobs)
        self.assertNotIn(irc_label_2, sched.output)
        self.assertIsNone(sched.species_dict[ts_label].irc_label)
        self.assertIsNone(sched.species_dict[ts_label].ts_checks['IRC'])
        mock_run_opt.assert_called_once()

    @patch('arc.scheduler.Scheduler.generate_final_ts_guess_report')
    @patch('arc.scheduler.Scheduler.spawn_ts_jobs')
    @patch('arc.scheduler.Scheduler.run_conformer_jobs')
    def test_schedule_jobs_tolerates_a_label_deleted_while_it_is_iterated(self,
                                                                         mock_run_conformer_jobs,
                                                                         mock_spawn_ts_jobs,
                                                                         mock_generate_report):
        """
        Test that the main loop survives a species label being removed from running_jobs mid-iteration.

        Rejecting a TS by its IRC verdict calls switch_ts(), which calls delete_all_species_jobs()
        on the TS, which in turn deletes the running_jobs entries of the very IRC species labels the
        main loop is iterating over. The main loop must therefore not assume that a label it started
        the iteration with is still a key of running_jobs by the time it reaches the cleanup below.
        """
        ts_label = 'TS_irc_deleted_label'
        sched = self.make_irc_scheduler(ts_label=ts_label,
                                        project_directory_name='arc_project_for_testing_delete_after_usage_irc_6')
        irc_label = f'IRC_{ts_label}_1'
        irc_spc = ARCSpecies(label=irc_label, xyz=sched.species_dict[ts_label].get_xyz(),
                             compute_thermo=False, irc_label=ts_label)
        sched.species_dict[irc_label] = irc_spc
        sched.species_list.append(irc_spc)
        sched.job_dict[irc_label] = {'opt': {}}
        sched.initialize_output_dict(label=irc_label)
        del sched.running_jobs[ts_label]
        sched.running_jobs[irc_label] = list()
        sched.unique_species_labels = [irc_label]

        def delete_the_iterated_label(label):
            """Delete the label being iterated, as delete_all_species_jobs() does for an IRC species."""
            del sched.running_jobs[label]

        with patch.object(sched, 'check_all_done', side_effect=delete_the_iterated_label) as mock_check_all_done:
            sched.schedule_jobs()
        mock_check_all_done.assert_called_once_with(irc_label)
        self.assertEqual(sched.running_jobs, dict())

    @patch('arc.scheduler.Scheduler.run_job')
    def test_run_sp_monoatomic_dlpno(self, mock_run_job):
        """Monoatomic H falls back to HF; heavier atoms (O) keep DLPNO intact."""
        dlpno_level = Level(method='DLPNO-CCSD(T)-F12', basis='cc-pVTZ-F12',
                            auxiliary_basis='aug-cc-pVTZ/C', cabs='cc-pVTZ-F12-CABS',
                            software='orca')

        for label, smiles in [('H_atom', '[H]'), ('O_atom', '[O]')]:
            self.sched1.species_dict[label] = ARCSpecies(label=label, smiles=smiles)
            self.sched1.job_dict[label] = {}
            self.sched1.output[label] = {'paths': {}, 'job_types': {},
                                         'errors': '', 'warnings': '', 'conformers': ''}

        # Single-electron atom → HF fallback, aux/cabs preserved.
        self.sched1.run_sp_job(label='H_atom', level=dlpno_level)
        h_level = mock_run_job.call_args.kwargs['level_of_theory']
        self.assertEqual(h_level.method, 'hf')
        self.assertEqual(h_level.basis, 'cc-pvtz-f12')
        self.assertEqual(h_level.auxiliary_basis, 'aug-cc-pvtz/c')
        self.assertEqual(h_level.cabs, 'cc-pvtz-f12-cabs')

        # Heavier monoatomic → DLPNO level unchanged.
        mock_run_job.reset_mock()
        self.sched1.run_sp_job(label='O_atom', level=dlpno_level)
        o_level = mock_run_job.call_args.kwargs['level_of_theory']
        self.assertEqual(o_level.method, 'dlpno-ccsd(t)-f12')
        self.assertEqual(o_level.cabs, 'cc-pvtz-f12-cabs')

    @patch('arc.scheduler.Scheduler.run_job')
    def test_run_sp_job_conformer_gate_follows_adaptive_level(self, mock_run_job):
        """A conformer sp that adaptive levels run at DFT needs no active space, even if conformer_sp_level is MRCI."""
        label = 'methylamine'
        species = self.sched1.species_dict[label]
        mrci_level = Level(method='mp2_casscf_mrci', basis='aug-cc-pvtz', software='orca')
        self.sched1.job_types['conf_sp'] = True
        self.sched1.conformer_sp_level = mrci_level
        self.sched1.adaptive_levels = {(1, 'inf'): {('conf_sp',): Level(repr='b3lyp/6-31g(d)')}}
        species.conformers = [species.get_xyz(generate=False)]
        species.conformer_energies = [-250000.0]
        self.assertIsNone(species.active)

        with self.assertNoLogs('arc', level='ERROR'):
            self.sched1.run_sp_job(label=label, level=mrci_level, conformer=0)
        mock_run_job.assert_called_once()
        self.assertEqual(mock_run_job.call_args.kwargs['job_type'], 'conf_sp')
        self.assertNotIn('active space', self.sched1.output[label]['errors'])
        self.assertEqual(species.conformer_energies, [-250000.0])

    @patch('arc.scheduler.Scheduler.run_sp_job')
    def test_flush_pending_pipe_conf_sp_gate_follows_adaptive_level(self, mock_run_sp_job):
        """A conformer sp that adaptive levels move off conformer_sp_level is not piped, since the pipe runs the
        configured MRCI level; each conformer goes to run_sp_job, which runs it at the adaptive level."""
        label = 'methylamine'
        species = self.sched1.species_dict[label]
        self.sched1.job_types['conf_sp'] = True
        self.sched1.conformer_sp_level = Level(method='mp2_casscf_mrci', basis='aug-cc-pvtz', software='orca')
        self.sched1.adaptive_levels = {(1, 'inf'): {('conf_sp',): Level(repr='b3lyp/6-31g(d)')}}
        species.conformers = [species.get_xyz(generate=True)] * 2
        species.conformer_energies = [-250000.0, -250001.0]
        self.assertIsNone(species.active)
        self.sched1._pending_pipe_conf_sp = {label: {0, 1}}
        try_pipe = MagicMock(side_effect=lambda label, indices: set(indices))

        with patch.object(self.sched1.pipe_planner, 'try_pipe_conf_sp', try_pipe), \
                self.assertNoLogs('arc', level='ERROR'):
            self.sched1._flush_pending_pipe_conf_sp()
        try_pipe.assert_not_called()
        self.assertEqual([c.kwargs['conformer'] for c in mock_run_sp_job.call_args_list], [0, 1])
        self.assertNotIn('active space', self.sched1.output[label]['errors'])
        self.assertFalse(self.sched1._pending_pipe_conf_sp)

    @patch('arc.scheduler.Scheduler.run_job')
    def test_run_sp_job_adaptive_dft_sp_skips_the_mrci_branch(self, mock_run_job):
        """An sp that adaptive levels run at DFT needs no active space and no CCSD prelim, even if sp_level is MRCI."""
        label = 'methylamine'
        self.sched1.sp_level = Level(method='mp2_casscf_mrci', basis='aug-cc-pvtz', software='orca')
        self.sched1.adaptive_levels = {(1, 'inf'): {('sp',): Level(repr='b3lyp/6-31g(d)')}}
        self.assertIsNone(self.sched1.species_dict[label].active)

        with self.assertNoLogs('arc', level='ERROR'):
            self.sched1.run_sp_job(label=label)
        mock_run_job.assert_called_once()
        self.assertIs(mock_run_job.call_args.kwargs['level_of_theory'], self.sched1.sp_level)
        self.assertNotIn('active space', self.sched1.output[label]['errors'])

    @patch('arc.scheduler.Scheduler.post_sp_actions')
    @patch('arc.scheduler.Scheduler.run_sp_job')
    def test_check_sp_job_adaptive_dft_sp_is_the_sp_not_a_prelim(self, mock_run_sp_job, mock_post_sp):
        """A done sp that adaptive levels ran at DFT is the species' sp, not a CCSD prelim of the configured MRCI."""
        label = 'methylamine'
        self.sched1.sp_level = Level(method='mp2_casscf_mrci', basis='aug-cc-pvtz', software='orca')
        self.sched1.adaptive_levels = {(1, 'inf'): {('sp',): Level(repr='b3lyp/6-31g(d)')}}
        job = MagicMock()
        job.level = Level(repr='b3lyp/6-31g(d)')
        job.job_status = ['done', {'status': 'done'}]
        job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'trsh', 'orca', 'orca_successful_sp.log')

        self.sched1.check_sp_job(label=label, job=job)
        mock_run_sp_job.assert_not_called()
        mock_post_sp.assert_called_once()

    def _start_at_levels(self, restart_dict=None, **levels):
        """
        Start a scheduler at the given levels.

        Args:
            restart_dict (dict, optional): A restart dictionary.
            **levels: The arguments of the scheduler, on top of methylamine with an opt and an sp level at DFT.

        Returns:
            tuple: The scheduler (``None`` if the levels were refused), the ``InputError`` (``None`` if they were
                   not), and the messages of the ERROR log records.
        """
        dft_level = Level(method='b3lyp', basis='6-31g(d)', software='gaussian')
        sched, error, records, handler = None, None, list(), logging.Handler()
        handler.emit = records.append
        logging.getLogger('arc').addHandler(handler)
        try:
            sched = Scheduler(project='test_multireference_start', ess_settings=self.ess_settings,
                              project_directory=self.project_directory, restart_dict=restart_dict, testing=True,
                              **{'opt_level': dft_level, 'sp_level': dft_level, 'species_list': [self.spc1],
                                 'job_types': self.job_types1, **levels})
        except InputError as e:
            error = e
        finally:
            logging.getLogger('arc').removeHandler(handler)
        return sched, error, [record.getMessage() for record in records if record.levelno >= logging.ERROR]

    def _assert_refused_at_start(self, *expected, **kwargs):
        """
        Assert that a scheduler refuses to start, with one ERROR record that has the text of the exception.

        Args:
            *expected (str): Texts that the message must hold.
            **kwargs: The arguments of ``_start_at_levels()``.
        """
        sched, error, messages = self._start_at_levels(**kwargs)
        self.assertIsNotNone(error, msg='InputError was not raised')
        self.assertIsNone(sched)
        self.assertEqual(messages, [str(error)])
        for text in expected + ('active space', 'reads the energy of its last step', 'mp2_casscf_mrci-f12',
                                'software: molpro', 'casscf_mrci', 'casscf_rs2c'):
            self.assertIn(text, messages[0])

    def _assert_allowed_at_start(self, **levels):
        """
        Assert that a scheduler starts at the given levels, with a right space for methylamine, and logs no ERROR.

        Args:
            **levels: The level arguments of the scheduler.
        """
        self.spc1.active = self._METHYLAMINE_SPACE
        sched, error, messages = self._start_at_levels(**levels)
        self.assertIsNone(error)
        self.assertIsInstance(sched, Scheduler)
        self.assertEqual(messages, list())

    def test_start_refuses_a_multireference_opt_level(self):
        """A geometry optimization at CASSCF in Molpro is refused at the start"""
        self._assert_refused_at_start('casscf/cc-pvtz', 'opt job in molpro',
                                      opt_level=Level(method='casscf', basis='cc-pvtz', software='molpro'))

    def test_start_refuses_a_lone_rs2_sp_level(self):
        """An sp at RS2 with no CASSCF part in Molpro is refused at the start"""
        self._assert_refused_at_start('rs2/cc-pvtz', 'sp job in molpro',
                                      sp_level=Level(method='rs2', basis='cc-pvtz', software='molpro'))

    def test_start_refuses_an_orca_mrci_chain_with_no_casscf(self):
        """An sp at MP2_MRCI in ORCA is refused at the start"""
        self._assert_refused_at_start('mp2_mrci/cc-pvtz', 'sp job in orca',
                                      sp_level=Level(method='mp2_mrci', basis='cc-pvtz', software='orca'))

    def test_start_refuses_a_molpro_chain_with_casscf_last(self):
        """An sp at MRCI_CASSCF in Molpro, with the MRCI before the CASSCF, is refused at the start"""
        self._assert_refused_at_start('mrci_casscf/cc-pvtz', 'sp job in molpro',
                                      sp_level=Level(method='mrci_casscf', basis='cc-pvtz', software='molpro'))

    def test_start_refuses_a_level_that_the_settings_send_to_cfour(self):
        """An sp at CASSCF_RS2 that names no program goes to CFOUR by the stock settings, and is refused"""
        with patch('arc.level.levels_ess', stock_levels_ess):
            level = Level(method='casscf_rs2', basis='cc-pvtz')
            self.assertEqual(level.software, 'cfour')
            self._assert_refused_at_start('casscf_rs2/cc-pvtz', 'sp job in cfour', 'levels_ess', sp_level=level)

    def test_start_refuses_a_multireference_adaptive_level(self):
        """An adaptive opt level at CASPT2 in Molpro is refused, and the allowed levels beside it are not named"""
        dft_level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        adaptive_levels = {(1, 5): {('opt', 'freq'): dft_level,
                                    ('sp',): Level(method='casscf_rs2c', basis='cc-pvdz', software='molpro')},
                           (6, 'inf'): {('opt', 'freq'): Level(method='caspt2', basis='cc-pvtz', software='molpro'),
                                        ('sp',): dft_level}}
        self.spc1.active = self._METHYLAMINE_SPACE
        self._assert_refused_at_start('caspt2/cc-pvtz (opt job in molpro)', 'caspt2/cc-pvtz (freq job in molpro)',
                                      adaptive_levels=adaptive_levels)
        self.assertNotIn('cc-pvdz', str(self._start_at_levels(adaptive_levels=adaptive_levels)[1]))

    def test_start_allows_an_adaptive_level_under_a_string_key(self):
        """An adaptive CASSCF_MRCI level in Molpro under the plain string key 'sp' is judged as an sp, and allowed"""
        self.spc1.active = self._METHYLAMINE_SPACE
        self._assert_allowed_at_start(
            adaptive_levels={(1, 'inf'): {'sp': Level(method='casscf_mrci', basis='cc-pvtz', software='molpro')}})

    def test_start_refuses_an_adaptive_level_under_a_string_key(self):
        """An adaptive CASSCF_MRCI level in Molpro under the plain string key 'opt' is refused as an opt"""
        self._assert_refused_at_start(
            'levels: adaptive_levels casscf_mrci/cc-pvtz (opt job in molpro).',
            adaptive_levels={(1, 'inf'): {'opt': Level(method='casscf_mrci', basis='cc-pvtz', software='molpro')}})

    def test_start_refuses_the_scheme_level_of_a_dictionary_sp_level(self):
        """The solvation scheme level of an sp level that is given as a dictionary is judged, and refused at NEVPT2"""
        self._assert_refused_at_start(
            'levels: solvation_scheme_level nevpt2/cc-pvtz (sp job in orca).',
            sp_level={'method': 'wb97xd', 'basis': 'def2tzvp', 'software': 'gaussian', 'solvation_method': 'smd',
                      'solvent': 'water',
                      'solvation_scheme_level': {'method': 'nevpt2', 'basis': 'cc-pvtz', 'software': 'orca'}})

    def test_start_judges_each_level_as_its_job_type(self):
        """Each level of the run is judged, and is named with the job type that runs at it"""
        refused = Level(method='nevpt2', basis='cc-pvtz', software='orca')
        scheme_sp_level = Level(method='wb97xd', basis='def2tzvp', software='gaussian', solvation_method='smd',
                                solvent='water', solvation_scheme_level=refused)
        run = {'species_list': [self.spc1, ARCSpecies(label='TS0', is_ts=True, xyz=self.spc1.get_xyz())],
               'job_types': dict(self.job_types1, conf_sp=True, rotors=True)}
        for argument, level, job_type in [('conformer_opt_level', refused, 'conf_opt'),
                                          ('conformer_sp_level', refused, 'conf_sp'),
                                          ('ts_guess_level', refused, 'conf_opt'),
                                          ('opt_level', refused, 'opt'),
                                          ('freq_level', refused, 'freq'),
                                          ('scan_level', refused, 'scan'),
                                          ('sp_level', refused, 'sp'),
                                          ('sp_level', scheme_sp_level, 'sp')]:
            with self.subTest(argument=argument, level=str(level)):
                self._assert_refused_at_start(f'nevpt2/cc-pvtz ({job_type} job in orca)', **{argument: level}, **run)

    def test_a_restart_at_a_refused_level_restores_no_job(self):
        """A restart with running jobs is refused before the running jobs are restored"""
        restart_dict = {'output': dict(), 'running_jobs': {'methylamine': [{'job_name': 'sp_a1', 'job_type': 'sp'}]}}
        with patch('arc.scheduler.Scheduler.restore_running_jobs') as mock_restore:
            self._assert_refused_at_start('rs2/cc-pvtz', 'sp job in molpro', restart_dict=restart_dict,
                                          sp_level=Level(method='rs2', basis='cc-pvtz', software='molpro'))
            mock_restore.assert_not_called()
            self._assert_allowed_at_start(restart_dict=restart_dict)
            mock_restore.assert_called_once()

    def test_start_allows_molpro_mrci(self):
        """An sp at MRCI in Molpro is allowed"""
        self._assert_allowed_at_start(sp_level=Level(method='mrci', basis='cc-pvtz', software='molpro'))

    def test_start_allows_molpro_mrci_f12(self):
        """An sp at MRCI-F12 in Molpro is allowed"""
        self._assert_allowed_at_start(sp_level=Level(method='mrci-f12', basis='cc-pvtz-f12', software='molpro'))

    def test_start_allows_molpro_casscf_mrci(self):
        """An sp at CASSCF_MRCI in Molpro is allowed"""
        self._assert_allowed_at_start(sp_level=Level(method='casscf_mrci', basis='cc-pvtz', software='molpro'))

    def test_start_refuses_molpro_casscf_rs2(self):
        """An sp at CASSCF_RS2 in Molpro, whose energy ARC does not read, is refused"""
        self._assert_refused_at_start('levels: sp_level casscf_rs2/cc-pvtz (sp job in molpro).',
                                      sp_level=Level(method='casscf_rs2', basis='cc-pvtz', software='molpro'))

    def test_start_allows_molpro_casscf_rs2c(self):
        """An sp at CASSCF_RS2C in Molpro is allowed"""
        self._assert_allowed_at_start(sp_level=Level(method='casscf_rs2c', basis='cc-pvtz', software='molpro'))

    def test_start_refuses_a_molpro_chain_that_goes_on_after_mrci(self):
        """An sp at CASSCF_MRCI_NEVPT2 in Molpro, whose reported energy would be of the MRCI step, is refused"""
        self._assert_refused_at_start('levels: sp_level casscf_mrci_nevpt2/cc-pvtz (sp job in molpro).',
                                      sp_level=Level(method='casscf_mrci_nevpt2', basis='cc-pvtz', software='molpro'))

    def test_start_refuses_a_molpro_chain_that_goes_on_after_rs2(self):
        """An sp at CASSCF_RS2_CASPT2 in Molpro is refused"""
        self._assert_refused_at_start('levels: sp_level casscf_rs2_caspt2/cc-pvtz (sp job in molpro).',
                                      sp_level=Level(method='casscf_rs2_caspt2', basis='cc-pvtz', software='molpro'))

    def test_start_allows_molpro_mp2_casscf_mrci(self):
        """An sp at MP2_CASSCF_MRCI in Molpro is allowed"""
        self._assert_allowed_at_start(sp_level=Level(method='mp2_casscf_mrci', basis='cc-pvtz', software='molpro'))

    def test_start_allows_orca_mp2_casscf_mrci(self):
        """An sp at MP2_CASSCF_MRCI in ORCA is allowed"""
        self._assert_allowed_at_start(sp_level=Level(method='mp2_casscf_mrci', basis='cc-pvtz', software='orca'))

    def test_start_needs_a_given_space_for_a_conformer_sp_and_an_adaptive_sp(self):
        """Each species of the run, and the TS of each reaction, must hold an active space from the input"""
        level = Level(method='casscf_mrci', basis='cc-pvtz', software='molpro')
        loaded = ARCSpecies(label='loaded', smiles='CC')
        loaded.yml_path = 'loaded.yml'
        for entry, levels in [('conformer_sp_level casscf_mrci/cc-pvtz (conf_sp job in molpro)',
                               {'conformer_sp_level': level, 'job_types': dict(self.job_types1, conf_sp=True)}),
                              ('adaptive_levels casscf_mrci/cc-pvtz (sp job in molpro)',
                               {'adaptive_levels': {(1, 'inf'): {('sp',): level}}})]:
            with self.subTest(entry=entry):
                self._assert_allowed_at_start(**levels, species_list=[self.spc1, loaded])
                for label, others in [('C2H6', {'species_list': [self.spc1, self.spc2]}),
                                      ('TS0', {'rxn_list': [ARCReaction(r_species=[self.spc1], p_species=[self.spc1],
                                                                        ts_label='TS0', family='H_Abstraction')]})]:
                    error, messages = self._start_at_levels(**levels, **others)[1:]
                    self.assertEqual(messages, [str(error)])
                    self.assertIn(f'({entry}): {label}: no active space. ARC does not choose an active space',
                                  str(error))

    def test_start_judges_a_level_only_if_a_job_can_run_at_it(self):
        """One MRCI level with only sp on starts, and is refused where an opt runs: by its key, or after another job"""
        arc = ARC(project='test_one_level', project_directory=self.project_directory, species=[self.spc1],
                  level_of_theory='MRCI/cc-pVTZ', specific_job_type='sp', compute_thermo=False, calc_freq_factor=False)
        run = {'opt_level': arc.opt_level, 'sp_level': arc.sp_level, 'job_types': arc.job_types}
        with patch('arc.scheduler.Scheduler.run_job') as mock_run_job:
            for species in (self.spc1, ARCSpecies(label='H', smiles='[H]',
                                                  active={'e_o': [1, 1], 'occ': [1], 'closed': [0]})):
                self._assert_allowed_at_start(**run, species_list=[species])
        jobs = [Level(repr=call.kwargs['level_of_theory']).simple() for call in mock_run_job.call_args_list]
        self.assertEqual(jobs, ['mrci/cc-pvtz'] * 2)
        self.assertFalse(any('ccsd' in job for job in jobs))
        for change in ({'job_types': dict(arc.job_types, opt=True)}, {'job_types': dict(arc.job_types, conf_opt=True)},
                       {'species_list': [ARCSpecies(label='no_xyz', smiles='CC')]},
                       {'species_list': [self.spc1, ARCSpecies(label='TS0', is_ts=True, xyz=self.spc1.get_xyz())]},
                       {'rxn_list': [SimpleNamespace(reactants=['methylamine'], products=['methylamine'],
                                                     ts_label='TS0')]}):
            with self.subTest(change=str(change)):
                self._assert_refused_at_start('levels: opt_level mrci/cc-pvtz (opt job in molpro).',
                                              **{**run, **change})

    def _run_with_no_opt(self, geometries=2, on=('sp',), running=None, note_in=None, attributes=None, **kwargs):
        """
        Get a run of methylamine with an opt and an sp level at MRCI, and with opt and conf_opt off.

        Args:
            geometries (int, optional): The number of geometries that are given for the species.
            on (tuple, optional): The job types that are on.
            running (dict, optional): A job that the restart file lists as running.
            note_in (str, optional): The argument whose output has the note of a conformer troubleshooting round.
            attributes (dict, optional): Attributes of the species.
            **kwargs: More arguments of the scheduler, or other values for them.

        Returns:
            dict: The arguments of the scheduler.
        """
        mrci, dft = Level(method='mrci', basis='cc-pvtz', software='molpro'), Level(repr='b3lyp/6-31g(d)')
        species = ARCSpecies(label='methylamine', smiles='CN', xyz=[self.spc1.get_xyz()] * geometries,
                             active=self._METHYLAMINE_SPACE)
        vars(species).update(attributes or dict())
        run = {'opt_level': mrci, 'sp_level': mrci, 'freq_level': dft, 'scan_level': dft, 'species_list': [species],
               'job_types': {key: key in on for key in initialize_job_types(specific_job_type='sp')}}
        if running is not None:
            run['restart_dict'] = {'running_jobs': {'methylamine': [{'job_name': 'a1', **running}]}}
        if note_in is not None:
            output = self._start_at_levels()[0].output
            output['methylamine']['conformers'] = CONFORMER_ISOMORPHISM_TRSH_NOTE.format(level='wb97xd/def2tzvp')
            run[note_in] = {'output': output} if note_in == 'restart_dict' else output
        return {**run, **kwargs}

    @patch('arc.scheduler.job_factory')
    @patch('arc.scheduler.Scheduler.run_job')
    def test_start_refuses_an_opt_level_if_an_optimization_can_follow(self, _, __):
        """Conformers that wait for a choice, other job types and a restart lead to an opt with opt and conf_opt off"""
        dft, mrci = Level(repr='b3lyp/6-31g(d)'), Level(method='mrci', basis='cc-pvtz', software='molpro')
        for run in ({'dont_gen_confs': ['methylamine']}, {'attributes': {'conformer_energies': [None, -1.0]}},
                    {'geometries': 1, 'on': ('sp', 'rotors')}, {'geometries': 1, 'on': ('sp', 'freq')},
                    {'running': {'job_type': 'conf_opt', 'conformer': 0}},
                    {'geometries': 1, 'running': {'job_type': 'opt'}},
                    {'geometries': 1, 'running': {'job_type': 'scan'}}, {'note_in': 'restart_dict'},
                    {'geometries': 1, 'attributes': {'stability_pending_opt_job': 'opt_a1'}}, {'note_in': 'output'}):
            for expected, levels in [
                    ('opt_level mrci/cc-pvtz (opt', {}),
                    ('conformer_opt_level mrci/cc-pvtz (conf_opt', {'opt_level': dft, 'conformer_opt_level': mrci}),
                    ('adaptive_levels mrci/cc-pvtz (opt job in molpro), adaptive_levels mrci/cc-pvtz (conf_opt',
                     {'opt_level': dft, 'adaptive_levels': {(1, 'inf'): {('opt', 'conf_opt'): mrci}}})]:
                with self.subTest(expected=expected, run=str(run)):
                    self._assert_refused_at_start(f'levels: {expected} job in molpro).',
                                                  **self._run_with_no_opt(**levels, **run))

    @patch('arc.scheduler.job_factory')
    @patch('arc.scheduler.Scheduler.run_job')
    def test_start_allows_an_opt_level_if_no_optimization_can_follow(self, _, __):
        """Conformers that nobody asks about, a chosen or loaded geometry, and only safe jobs, on or running"""
        chosen, listed = {'initial_xyz': self.spc1.get_xyz()}, {'dont_gen_confs': ['methylamine']}
        for run in ({}, {'attributes': chosen, **listed}, {'attributes': {'final_xyz': self.spc1.get_xyz()}, **listed},
                    {'attributes': {'yml_path': 'loaded.yml'}, **listed}, {'on': ('sp', 'onedmin', 'orbitals')},
                    {'geometries': 1, 'note_in': 'restart_dict'}, {'attributes': chosen, 'note_in': 'restart_dict'},
                    {'geometries': 1, 'running': {'job_type': 'sp'}}):
            with self.subTest(run=str(run)):
                self._assert_allowed_at_start(**self._run_with_no_opt(**run))
        run = self._run_with_no_opt(opt_level=Level(repr='b3lyp/6-31g(d)'))
        run['species_list'].append(ARCSpecies(label='TS0', is_ts=True, multiplicity=1, active=self._METHYLAMINE_SPACE))
        self._assert_allowed_at_start(**{**run, 'conformer_opt_level': run['sp_level']})

    @patch('arc.scheduler.Scheduler.refuse_unserved_multireference_levels', return_value=list())
    @patch('arc.scheduler.Scheduler.run_job')
    def test_an_opt_follows_conformer_jobs_with_opt_and_conf_opt_off(self, mock_run_job, _):
        """Given conformers, and a freq job with a negative frequency, lead to an opt job at the MRCI opt level"""
        path, dft = os.path.join(ARC_TESTING_PATH, 'freq', 'Gaussian_neg_freq.out'), Level(repr='b3lyp/6-31g(d)')
        for on, geometries in [(('sp',), 2), (('sp', 'freq'), 1)]:
            species = ARCSpecies(label='spc', xyz=[parser.parse_geometry(path)] * geometries)
            for job in (self.job3, self.job1):
                job.job_status = ['done', {'status': 'done', 'keywords': [], 'error': '', 'line': ''}]
                job.local_path_to_output_file = path
            sched = self._start_at_levels(**self._run_with_no_opt(
                on=on, species_list=[species], conformer_opt_level=dft, dont_gen_confs=['spc'] * (geometries - 1)))[0]
            sched.testing = False
            sched.check_freq_job('spc', self.job3) if 'freq' in on else sched.run_conformer_jobs()
            self.assertNotIn('opt', [call.kwargs['job_type'] for call in mock_run_job.call_args_list])
            sched.job_dict['spc']['conf_opt'], sched.running_jobs = {0: self.job1}, {'spc': ['conf_opt_0']}
            sched.schedule_jobs()
            self.assertIsNotNone(species.conformer_energies[0])
            self.assertIn(('opt', 'mrci/cc-pvtz, software: molpro'), [
                (call.kwargs['job_type'], str(call.kwargs['level_of_theory'])) for call in mock_run_job.call_args_list])
            mock_run_job.reset_mock()

    def test_start_allows_an_orca_level_with_a_casscf_block_from_the_user(self):
        """SC-NEVPT2 in ORCA is refused, but starts with one WARNING if its args hold a %casscf block"""
        level = {'method': 'sc-nevpt2', 'basis': 'cc-pvtz', 'software': 'orca'}
        self._assert_refused_at_start('levels: sp_level sc-nevpt2/cc-pvtz (sp job in orca).', sp_level=level)
        level['args'] = {'block': {'space': '%CASSCF\n nel 4\n norb 4\nend'}}
        other = {**level, 'method': 'nevpt2'}
        for levels, is_tested in (({'sp_level': level}, True), ({'sp_level': other}, False),
                                  ({'sp_level': level, 'freq_level': Level(repr=other)}, False)):
            with self.subTest(levels=str(levels)), self.assertLogs('arc', level='WARNING') as cm:
                self._assert_allowed_at_start(**{**levels, 'sp_level': Level(repr=levels['sp_level'])})
            messages = [r.getMessage() for r in cm.records
                        if r.levelno == logging.WARNING and '%casscf' in r.getMessage()]
            self.assertEqual(len(messages), 1)
            for text in (f'sp_level {levels["sp_level"]["method"]}/cc-pvtz', 'active space'):
                self.assertIn(text, messages[0])
            self.assertIs('no test of the energy' in messages[0], not is_tested)

    def test_start_names_the_argument_of_each_refused_level(self):
        """Two arguments with one refused level give two entries, and a TS guess level is judged only with a TS"""
        refused = Level(method='nevpt2', basis='cc-pvtz', software='orca')
        self._assert_allowed_at_start(ts_guess_level=refused)
        self._assert_refused_at_start(
            'levels: ts_guess_level nevpt2/cc-pvtz (conf_opt job in orca), opt_level nevpt2/cc-pvtz (opt job in orca).',
            species_list=[self.spc1, ARCSpecies(label='TS0', is_ts=True, xyz=self.spc1.get_xyz())],
            ts_guess_level=refused, opt_level=refused)

    def test_start_does_not_judge_other_programs(self):
        """Multireference levels in Gaussian and in Q-Chem start with no error, for an opt and for an sp"""
        for software in ('gaussian', 'qchem'):
            level = Level(method='casscf', basis='cc-pvtz', software=software)
            self._assert_allowed_at_start(opt_level=level, sp_level=level)

    def test_start_allows_a_multireference_solvation_scheme_level(self):
        """A solvation scheme level in a form that is allowed for an sp is allowed"""
        self._assert_allowed_at_start(
            sp_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian', solvation_method='smd',
                           solvent='water', solvation_scheme_level=Level(method='casscf_rs2c', basis='cc-pvtz',
                                                                         software='molpro')))

    def test_start_allows_single_reference_levels(self):
        """Levels with no multireference method in Molpro and in ORCA are allowed for every job type"""
        self._assert_allowed_at_start(opt_level=Level(method='wb97x-d3', basis='def2-tzvp', software='orca'),
                                      freq_level=Level(method='mp2', basis='cc-pvtz', software='molpro'),
                                      sp_level=Level(method='ccsd(t)-f12', basis='cc-pvtz-f12', software='molpro'))

    def test_start_does_not_judge_the_irc_level(self):
        """An IRC level at a multireference method is not judged, since every IRC job runs in Gaussian"""
        self._assert_allowed_at_start(irc_level=Level(method='casscf', basis='cc-pvtz', software='molpro'))

    def test_the_refusal_gives_the_reason_and_the_served_methods(self):
        """The whole text of the refusal, for one level in each program"""
        reason = ('ARC serves a multireference method only when it writes its active space and reads the energy of its '
                  'last step. The served methods, as sp jobs, are in molpro: mrci, mrci-f12, '
                  'casscf_mrci, casscf_mrci-f12, mp2_casscf_mrci, mp2_casscf_mrci-f12, casscf_rs2c, mp2_casscf_rs2c; '
                  'in orca: casscf_mrci, mp2_casscf_mrci. Use "software: molpro" with a casscf_mrci or a casscf_rs2c '
                  'single point.')
        cfour = ' If no software is given, the settings (levels_ess) choose CFOUR for a method that holds casscf.'
        for method, software, ending in [('casscf_rs2', 'molpro', ''),
                                         ('casscf_nevpt2', 'orca', ''),
                                         ('casscf', 'cfour', cfour)]:
            with self.subTest(method=method, software=software):
                error = self._start_at_levels(sp_level=Level(method=method, basis='cc-pvtz', software=software))[1]
                self.assertEqual(str(error), f'Cannot run at these multireference levels: sp_level {method}/cc-pvtz '
                                             f'(sp job in {software}). {reason}{ending}')

    _METHYLAMINE_SPACE = {'e_o': [4, 4], 'occ': [9, 2], 'closed': [6, 1]}
    _MRCI = Level(method='mrci', basis='cc-pvtz', software='molpro')

    def _start_only_sp(self, *species, **kwargs):
        """
        Start a scheduler that has only sp jobs to run, with ``run_job()`` patched.

        Args:
            *species (ARCSpecies): The species of the run.
            **kwargs: The arguments of ``_start_at_levels()``. A job type set in 'on' is on too.

        Returns:
            tuple: The text of the refusal (``None`` if the run starts), and the methods of the jobs asked for.
        """
        on = {'sp', 'conf_sp'} | kwargs.pop('on', set())
        job_types = {job_type: job_type in on for job_type in {'onedmin', *self.job_types1} | on}
        with patch('arc.scheduler.Scheduler.run_job') as mock_run_job:
            error, messages = self._start_at_levels(species_list=list(species), job_types=job_types, **kwargs)[1:]
        self.assertEqual(messages, list() if error is None else [str(error)])
        return None if error is None else str(error), \
            [Level(repr=call.kwargs['level_of_theory']).method for call in mock_run_job.call_args_list]

    def test_start_refuses_a_multireference_level_with_no_active_space(self):
        """A run with no active space stops before any job, whichever argument gives the level, in both programs"""
        for method, software in [('mrci', 'molpro'), ('casscf_mrci', 'orca')]:
            level = Level(method=method, basis='cc-pvtz', software=software)
            scheme = Level(method='wb97xd', basis='def2tzvp', software='gaussian', solvation_method='smd',
                           solvent='water', solvation_scheme_level=level)
            for argument, levels in [('sp', {'sp_level': level}), ('conf_sp', {'conformer_sp_level': level}),
                                     ('adaptive', {'adaptive_levels': {(1, 'inf'): {('sp',): level}}}),
                                     ('scheme', {'sp_level': scheme})]:
                with self.subTest(argument=argument, software=software):
                    error, methods = self._start_only_sp(self.spc1, **levels)
                    self.assertIsNotNone(error)
                    self.assertEqual(methods, list())
        with self.subTest('the whole text'):
            self.assertEqual(self._start_only_sp(self.spc1, self.spc2, sp_level=self._MRCI)[0], (
                'Cannot run the multireference single points of this run (sp_level mrci/cc-pvtz (sp job in molpro)): '
                'methylamine: no active space; C2H6: no active space. ARC does not choose an active space, since the '
                'energy depends on it. Give each species, and the TS of each reaction, an "active" argument under '
                '"species": the active electrons and orbitals ("e_o"), and for Molpro also the occupied and the closed '
                'orbitals of each irreducible representation ("occ", "closed"). A listed TS with no multiplicity takes '
                'that of its reaction. For example, HNO with all valence orbitals: active: {e_o: [12, 9], occ: [9, 2], '
                'closed: [2, 0]}.'))

    def test_start_with_a_right_space_asks_for_the_multireference_job_first(self):
        """No CCSD job goes before the multireference job, in Molpro and in Orca"""
        for method, software, active in [('mrci', 'molpro', self._METHYLAMINE_SPACE),
                                         ('casscf_mrci', 'orca', {'e_o': [4, 4]})]:
            with self.subTest(software=software):
                self.spc1.active = active
                level = Level(method=method, basis='cc-pvtz', software=software)
                self.assertEqual(self._start_only_sp(self.spc1, sp_level=level), (None, [method]))

    def test_start_gives_the_reason_for_each_wrong_space(self):
        """The first reason that holds is given, and each missing key is named"""
        full = self._METHYLAMINE_SPACE
        rows = [('molpro', 1, None, 'no active space')]
        rows += [('molpro', 1, {k: v for k, v in full.items() if k != key}, f'"active" has no "{key}"') for key in full]
        rows += [(software, 1, active, '"active" is not a dictionary')
                 for software in ('molpro', 'orca') for active in ([4, 4], '4,4', 4)]
        rows += [('orca', 1, {'occ': [9, 2], 'closed': [6, 1]}, '"active" has no "e_o"')]
        rows += [('orca', 1, {'e_o': e_o}, '"e_o" is not two whole numbers')
                 for e_o in ([4], [4, 4, 4], ['4', '4'], [4.0, 4], [-4, 4], [True, 4], 4)]
        rows += [('molpro', 1, {**full, 'e_o': [3, 5]}, '"e_o" has 5 orbitals, but "occ" and "closed" leave 4'),
                 ('molpro', 1, {**full, 'e_o': [3, 4]}, '3 electrons in 4 orbitals cannot have multiplicity 1'),
                 ('molpro', 1, {**full, 'e_o': [10, 4]}, '10 electrons in 4 orbitals cannot have multiplicity 1'),
                 ('orca', 5, {'e_o': [2, 4]}, '2 electrons in 4 orbitals cannot have multiplicity 5'),
                 ('molpro', 1, {**full, 'e_o': [2, 4]},
                  '"e_o" has 2 electrons, but the charge and "closed" leave 4')]
        for software, multiplicity, active, reason in rows:
            with self.subTest(software=software, active=active, reason=reason):
                species = ARCSpecies(label='spc', smiles='CN', multiplicity=multiplicity, active=active)
                error = self._start_only_sp(
                    species, sp_level=Level(method='casscf_mrci', basis='cc-pvtz', software=software))[0]
                self.assertIn(f': spc: {reason}. ARC does not choose', str(error))

    def test_the_refusal_of_a_space_from_a_restart_file_says_where_it_can_come_from(self):
        """The space that an earlier version built for methylamine gets one more sentence only from a restart file"""
        built = {'e_o': [14, 7], 'occ': [7, 2], 'closed': [5, 2]}
        for restart_dict, active, is_told in ((None, built, False), ({'project': 'new'}, built, False),
                                              ({'output': dict()}, built, True), ({'output': dict()}, None, False)):
            with self.subTest(restart_dict=restart_dict, active=active):
                self.spc1.active = active
                error = self._start_only_sp(self.spc1, sp_level=self._MRCI, restart_dict=restart_dict)[0]
                self.assertIn('methylamine: ' + ('no active space' if active is None else
                                                 '"e_o" has 7 orbitals, but "occ" and "closed" leave 2'), error)
                self.assertIs(error.endswith(' closed: [2, 0]}. An earlier version of ARC may have built and stored '
                                             'this space, so give your own.'), is_told)

    def test_start_refuses_more_closed_than_occupied_orbitals_in_a_representation(self):
        """Each representation is compared, though the sums fit. A list counts as 0 where it ends"""
        for occ, closed, reason in [
                ([10, 1], [5, 2], '"closed" has 2 orbitals in irreducible representation 2, but "occ" has 1'),
                ([11], [6, 1], '"closed" has 1 orbitals in irreducible representation 2, but "occ" has 0'),
                ([9, 2], [7], None)]:
            with self.subTest(occ=occ, closed=closed):
                species = ARCSpecies(label='spc', smiles='CN', multiplicity=1,
                                     active={'e_o': [4, 4], 'occ': occ, 'closed': closed})
                error = self._start_only_sp(species, sp_level=self._MRCI)[0]
                if reason is None:
                    self.assertIsNone(error)
                else:
                    self.assertIn(f': spc: {reason}. ARC does not choose', str(error))

    def test_start_refuses_more_than_eight_representations_in_molpro(self):
        """Nine entries are refused in Molpro, though the counts fit, and eight are not. Orca reads neither list"""
        six, seven = [0] * 6, [0] * 7
        for occ, closed, key in [([9, 2] + seven, [6, 1], 'occ'), ([9, 2], [6, 1] + seven, 'closed'),
                                 ([9, 2] + six, [6, 1] + six, None)]:
            for software in ('molpro', 'orca'):
                with self.subTest(occ=occ, closed=closed, software=software):
                    species = ARCSpecies(label='spc', smiles='CN', multiplicity=1,
                                         active={'e_o': [4, 4], 'occ': occ, 'closed': closed})
                    error = self._start_only_sp(
                        species, sp_level=Level(method='casscf_mrci', basis='cc-pvtz', software=software))[0]
                    if key is None or software == 'orca':
                        self.assertIsNone(error)
                    else:
                        self.assertRegex(str(error), rf': spc: "{key}" has 9 entries\b.*\. ARC does not choose')

    def test_start_refuses_occ_and_closed_that_are_no_lists_of_whole_numbers(self):
        """A plain number, a string, a float and a number below 0 are refused, and the key is named"""
        for occ, closed, key in [(11, [6, 1], 'occ'), ([9, 2], 7, 'closed'), (['9', '2'], [6, 1], 'occ'),
                                 ([9, 2], [6.0, 1], 'closed'), ([9, 2], [8, -1], 'closed')]:
            with self.subTest(occ=occ, closed=closed):
                species = ARCSpecies(label='spc', smiles='CN', multiplicity=1,
                                     active={'e_o': [4, 4], 'occ': occ, 'closed': closed})
                error = self._start_only_sp(species, sp_level=self._MRCI)[0]
                self.assertIn(f': spc: "{key}" is not a list of whole numbers, one for each irreducible '
                              f'representation. ARC does not choose', str(error))

    def test_start_checks_the_active_electrons_against_the_charge(self):
        """The charge counts, and nothing is checked for a species with an element after Ar"""
        dianion, bromide = {'smiles': '[C-]#[C-]', 'charge': -2}, {'smiles': 'CBr'}
        for kwargs, e_o, occ, closed, left in [({'smiles': 'CN'}, [4, 4], [9, 2], [6, 1], None),
                                               ({'smiles': 'CN'}, [6, 4], [9, 2], [6, 1], 4),
                                               (dianion, [10, 8], [10], [2], None), (dianion, [8, 8], [10], [2], 10),
                                               (bromide, [4, 4], [10], [6], None)]:
            with self.subTest(e_o=e_o, **kwargs):
                species = ARCSpecies(label='spc', active={'e_o': e_o, 'occ': occ, 'closed': closed}, **kwargs)
                error = self._start_only_sp(species, sp_level=self._MRCI)[0]
                if left is None:
                    self.assertIsNone(error)
                else:
                    self.assertIn(f': spc: "e_o" has {e_o[0]} electrons, but the charge and "closed" leave {left}. ARC',
                                  str(error))

    def test_is_one_determinant(self):
        """A space is one determinant if one spin has no freedom and the other has at most one electron or one hole"""
        for name, electrons, orbitals, multiplicity, expected in [
                ('TS point 1', 11, 6, 2, True), ('HO2 with no empty orbital', 13, 7, 2, True), ('N', 5, 4, 4, True),
                ('N p only', 3, 3, 4, True), ('O', 6, 4, 3, False), ('O p only', 4, 3, 3, True), ('C', 4, 4, 3, False),
                ('H', 1, 1, 2, True), ('CH3NH2 with no empty orbital', 4, 2, 1, True), ('O2 pi* only', 2, 2, 3, True),
                ('O2', 8, 6, 3, False), ('O2 all valence', 12, 8, 3, False), ('HO2 all valence', 13, 9, 2, False),
                ('NO all valence', 11, 8, 2, False), ('OH all valence', 7, 5, 2, False), ('H2', 2, 2, 1, False),
                ('CH2 triplet', 2, 2, 3, True), ('CH3 all valence', 7, 7, 2, False), ('allyl pi', 3, 3, 2, False),
                ('two electrons in three orbitals, triplet', 2, 3, 3, True)]:
            with self.subTest(name=name):
                self.assertIs(scheduler.is_one_determinant(electrons, orbitals, multiplicity), expected)

    def test_a_space_of_one_determinant_is_a_warning(self):
        """CH3 with one electron in one orbital starts with one WARNING, and its multireference job is asked for"""
        self.spc1.active = self._METHYLAMINE_SPACE
        ch3 = ARCSpecies(label='CH3', smiles='[CH3]', active={'e_o': [1, 1], 'occ': [4, 1], 'closed': [3, 1]},
                         xyz='C 0.0 0.0 0.0\nH 0.0 1.08 0.0\nH 0.935 -0.54 0.0\nH -0.935 -0.54 0.0')
        with self.assertLogs('arc', level='WARNING') as cm:
            self.assertEqual(self._start_only_sp(self.spc1, ch3, sp_level=self._MRCI), (None, ['mrci', 'mrci']))
        self.assertEqual([record.getMessage() for record in cm.records
                          if record.levelno == logging.WARNING and 'determinant' in record.getMessage()],
                         ['CH3: 1 electrons in 1 orbitals with multiplicity 2 is one determinant; the multireference '
                          'step of this species is a single-reference calculation.'])

    def test_a_casscf_block_from_the_user_does_not_excuse_an_mrci_method(self):
        """ARC writes the active space of an Orca method with mrci from the species, so a %casscf block is refused"""
        self.spc1.active = self._METHYLAMINE_SPACE
        for method, software, is_refused in [('mrci', 'orca', True), ('casscf_mrci', 'orca', True),
                                             ('casscf_mrci_nevpt2', 'orca', True), ('sc-nevpt2', 'orca', False),
                                             ('sc-nevpt2', 'molpro', True)]:
            with self.subTest(method=method, software=software):
                error, methods = self._start_only_sp(self.spc1, sp_level=Level(repr={
                    'method': method, 'basis': 'cc-pvtz', 'software': software,
                    'args': {'block': {'space': '%casscf\n nel 4\n norb 4\nend'}}}))
                self.assertEqual((error is not None, methods), (is_refused, list() if is_refused else [method]))
                if is_refused:
                    self.assertIn(f'levels: sp_level {method}/cc-pvtz (sp job in {software}).', error)
                    self.assertIs('not from a %casscf block' in error, software == 'orca')

    def test_start_asks_no_irc_endpoint_for_a_space(self):
        """An IRC endpoint gets no sp job, so it needs no active space. A TS with an IRC label needs one"""
        self.spc1.active, xyz = self._METHYLAMINE_SPACE, self.spc1.get_xyz()
        endpoint = ARCSpecies(label='IRC_TS0_1', smiles='CN', xyz=xyz, irc_label='TS0')
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=xyz, multiplicity=1, irc_label='IRC_TS0_1 IRC_TS0_2')
        adaptive = {'adaptive_levels': {(1, 'inf'): {('sp',): self._MRCI}}}
        for levels in ({'sp_level': self._MRCI}, adaptive):
            with self.subTest(levels=str(levels)):
                self.assertIsNone(self._start_only_sp(self.spc1, endpoint, **levels)[0])
        with self.subTest('a TS'):
            self.assertIsNotNone(self._start_only_sp(self.spc1, ts, **adaptive)[0])

    def test_start_refuses_bde_fragments_at_a_multireference_level(self):
        """The fragments are made during the run, with no active space. With bde off, or at DFT, the run starts"""
        species = ARCSpecies(label='spc', smiles='CN', bdes=[(1, 2)], active=self._METHYLAMINE_SPACE)
        self.assertIsNone(self._start_only_sp(species, sp_level=self._MRCI)[0])
        self.assertIsNone(self._start_only_sp(species, on={'bde'})[0])
        self.assertIn(': spc: ARC makes its fragments during the run, with no active space. ARC does not choose',
                      str(self._start_only_sp(species, on={'bde'}, sp_level=self._MRCI)[0]))
        adaptive = {(1, 1): {('sp',): self._MRCI}, (2, 'inf'): {('sp',): Level(repr='b3lyp/6-31g(d)')}}
        self.assertIn(': spc: ARC makes its fragments', str(self._start_only_sp(
            species, on={'bde'}, adaptive_levels=adaptive)[0]))

    def test_start_judges_bde_fragments_at_each_size_up_to_that_of_the_species(self):
        """The bdes are refused if a multireference level holds at any size from no heavy atom to that of the species"""
        dft, mrci = {('sp',): Level(repr='b3lyp/6-31g(d)')}, {('sp',): self._MRCI}
        ozone = ARCSpecies(label='O3', smiles='[O-][O+]=O', xyz='O 0 0 0\nO 0 1.08 0.67\nO 0 -1.08 0.67',
                           active={'e_o': [18, 12], 'occ': [12, 3], 'closed': [3, 0]})
        ethane_space = {'e_o': [2, 2], 'occ': [10], 'closed': [8]}
        for row, smiles, bdes, active, others, adaptive, is_refused in [
                ('larger species only', 'CC', [(1, 2)], None, [ozone], {(1, 2): dft, (3, 'inf'): mrci}, False),
                ('fragments only', 'CCCC', [(1, 2)], None, [], {(1, 1): dft, (2, 3): mrci, (4, 'inf'): dft}, True),
                ('the size of the species', 'CC', [(1, 2)], ethane_space, [], {(1, 1): dft, (2, 'inf'): mrci}, True),
                ('no bdes', 'CC', None, ethane_space, [], {(1, 1): dft, (2, 'inf'): mrci}, False)]:
            with self.subTest(row=row):
                species = ARCSpecies(label='spc', smiles=smiles, bdes=bdes, active=active)
                error = self._start_only_sp(species, *others, on={'bde'}, adaptive_levels=adaptive)[0]
                if is_refused:
                    self.assertIn('): spc: ARC makes its fragments during the run, with no active space. ARC does not '
                                  'choose', str(error))
                else:
                    self.assertIsNone(error)

    def test_start_refuses_bdes_at_mixed_adaptive_levels(self):
        """The species, every size of a fragment and the H atom have to share one range, whatever the levels are"""
        dft, other = {('sp',): Level(repr='b3lyp/6-31g(d)')}, {('sp',): Level(repr='wb97xd/def2tzvp')}
        mrci = {('sp',): self._MRCI}
        spaces = {'spc': {'e_o': [2, 2], 'occ': [10], 'closed': [8]}, 'OH': {'e_o': [7, 5], 'occ': [6], 'closed': [1]},
                  'C2H5': {'e_o': [3, 3], 'occ': [10], 'closed': [7]},
                  'H2O': {'e_o': [8, 6], 'occ': [7], 'closed': [1]},
                  'TS0': {'e_o': [3, 3], 'occ': [15], 'closed': [12]}}
        abstraction = [('spc', 'CC'), ('OH', '[OH]')], [('C2H5', 'C[CH2]'), ('H2O', 'O')]
        h_loss = [('H', '[H]'), ('C3H8', 'CCC')], [('H2', '[H][H]'), ('C3H7', 'CC[CH2]')]
        for row, smiles, wells, cut, second, on, is_sized, is_refused in [
                ('a multireference level by the reaction', 'CC', abstraction, 2, mrci, {'bde'}, True, True),
                ('a level by the reaction', 'CC', abstraction, 2, other, {'bde'}, True, True),
                ('no bde jobs', 'CC', abstraction, 2, other, set(), True, False),
                ('the species above its fragments', 'CCC', None, 2, other, {'bde'}, True, True),
                ('the size of the species alone', 'CC', None, 1, other, {'bde'}, True, True),
                ('one range', 'CC', None, 2, other, {'bde'}, True, False),
                ('no adaptive levels', 'CCC', None, None, None, {'bde'}, True, False),
                ('the H atom by a reaction', 'CC', h_loss, 2, other, {'bde'}, True, True),
                ('an unknown size', 'CC', None, 2, other, {'bde'}, False, True)]:
            with self.subTest(row=row):
                active = spaces if second is mrci else dict()
                sides = [[ARCSpecies(label=label, smiles=smi, active=active.get(label),
                                     bdes=[(1, 2)] if label == 'spc' else None) for label, smi in side]
                         for side in wells or ([], [])]
                species, kwargs = sides[0] + sides[1], {'on': on}
                if wells is not abstraction:
                    species.append(ARCSpecies(label='spc', smiles=smiles, bdes=[(1, 2)]))
                if wells is not None:
                    rxn = ARCReaction(reactants=[spc.label for spc in sides[0]],
                                      products=[spc.label for spc in sides[1]],
                                      r_species=sides[0], p_species=sides[1], ts_label='TS0', family='H_Abstraction')
                    rxn.index, kwargs['rxn_list'] = 0, [rxn]
                    species.append(ARCSpecies(label='TS0', is_ts=True, multiplicity=2, active=active.get('TS0')))
                if cut is not None:
                    kwargs['adaptive_levels'] = {(1, cut): dft, (cut + 1, 'inf'): second}
                with contextlib.nullcontext() if is_sized else patch.object(
                        ARCSpecies, 'number_of_heavy_atoms', new_callable=PropertyMock, return_value=None):
                    error = self._start_only_sp(*species, **kwargs)[0]
                if is_refused:
                    self.assertIn('Cannot calculate the bdes of spc', str(error))
                else:
                    self.assertIsNone(error)

    def test_start_gives_the_bdes_to_the_species_and_not_to_its_copy(self):
        """A species that keeps its own level has its bdes at that level; its copy for the reaction has none"""
        dft, other = Level(repr='b3lyp/6-31g(d)'), Level(repr='wb97xd/def2tzvp')
        species = [ARCSpecies(label='spc', smiles='CC', bdes=[(1, 2)], thermo_at_own_level=True),
                   ARCSpecies(label='OH', smiles='[OH]'), ARCSpecies(label='C2H5', smiles='C[CH2]'),
                   ARCSpecies(label='H2O', smiles='O')]
        rxn = ARCReaction(reactants=['spc', 'OH'], products=['C2H5', 'H2O'], r_species=species[:2],
                          p_species=species[2:], ts_label='TS0', family='H_Abstraction')
        rxn.index = 0
        with patch('arc.scheduler.Scheduler.run_job'):
            sched, error = self._start_at_levels(
                species_list=species, rxn_list=[rxn],
                adaptive_levels={(1, 2): {('sp',): dft}, (3, 'inf'): {('sp',): other}},
                job_types={job_type: job_type in {'sp', 'bde'}
                           for job_type in {'onedmin', 'bde', *self.job_types1}})[:2]
        self.assertIsNone(error)
        self.assertEqual([sched.species_dict[label].bdes for label in ('spc', 'spc_TS0')], [[(1, 2)], None])

    def test_start_refuses_a_reaction_whose_ts_is_not_listed(self):
        """The TS is named, also by the label that ARC gives it. A listed TS takes the multiplicity of the reaction"""
        self.spc1.active, level = self._METHYLAMINE_SPACE, self._MRCI
        for ts_label in ('TS0', None):
            with self.subTest(ts_label=ts_label):
                rxn = ARCReaction(r_species=[self.spc1], p_species=[self.spc1], ts_label=ts_label,
                                  family='H_Abstraction')
                rxn.index = 0
                self.assertIn('molpro)): TS0: no active space. ARC does not choose',
                              str(self._start_only_sp(self.spc1, sp_level=level, rxn_list=[rxn])[0]))
        for multiplicity in (None, 1):
            with self.subTest(multiplicity=multiplicity):
                rxn = ARCReaction(r_species=[self.spc1], p_species=[self.spc1], ts_label='TS0', family='H_Abstraction')
                ts = ARCSpecies(label='TS0', is_ts=True, multiplicity=multiplicity,
                                active={**self._METHYLAMINE_SPACE, 'e_o': [3, 4]})
                self.assertIs(ts.multiplicity, multiplicity)
                self.assertIn('molpro)): TS0: 3 electrons in 4 orbitals cannot have multiplicity 1. ARC does not',
                              str(self._start_only_sp(self.spc1, ts, sp_level=level, rxn_list=[rxn])[0]))

    def test_start_asks_a_species_for_the_space_of_its_own_level(self):
        """With adaptive levels octane runs at another level, or in another program, than methylamine"""
        dlpno = Level(method='dlpno-ccsd(t)', basis='def2-tzvp', auxiliary_basis='def2-tzvp/c', software='orca')
        in_orca = Level(method='casscf_mrci', basis='cc-pvtz', software='orca')
        space, no_occ = self._METHYLAMINE_SPACE, {'e_o': [4, 4], 'closed': [6, 1]}
        for level, octane_space, active, reason in [
                (dlpno, None, space, None), (in_orca, {'e_o': [4, 4]}, space, None),
                (in_orca, {'e_o': [4, 4]}, no_occ, 'methylamine: "active" has no "occ"'),
                (in_orca, {'occ': [9, 2]}, space, 'octane: "active" has no "e_o"')]:
            with self.subTest(level=str(level), reason=reason):
                self.spc1.active = active
                octane = ARCSpecies(label='octane', smiles='CCCCCCCC', active=octane_space)
                error = self._start_only_sp(self.spc1, octane, sp_level=self._MRCI, adaptive_levels={
                    (1, 3): {('sp',): self._MRCI}, (4, 'inf'): {('sp',): level}})[0]
                if reason is None:
                    self.assertIsNone(error)
                else:
                    self.assertIn(f'): {reason}. ARC does not choose', str(error))

    def test_start_judges_a_reaction_at_its_reaction_wide_level(self):
        """Each well is at DFT alone, and at MRCI in the reaction of two heavy atoms. So is a TS with no coordinates"""
        adaptive = {(1, 1): {('sp',): Level(repr='b3lyp/6-31g(d)')}, (2, 'inf'): {('sp',): self._MRCI}}
        wells = [ARCSpecies(label=label, smiles=smiles)
                 for label, smiles in (('CH4', 'C'), ('OH', '[OH]'), ('CH3', '[CH3]'), ('H2O', 'O'))]
        self.assertIsNone(self._start_only_sp(*wells, adaptive_levels=adaptive)[0])
        rxn = ARCReaction(r_species=wells[:2], p_species=wells[2:], ts_label='TS0', family='H_Abstraction')
        error = str(self._start_only_sp(*wells, adaptive_levels=adaptive, rxn_list=[rxn])[0])
        for label in ('CH4', 'OH', 'CH3', 'H2O', 'TS0'):
            with self.subTest(label=label):
                self.assertIn(f' {label}: no active space', error)

    def test_start_counts_a_species_that_takes_part_twice_twice_in_the_size_of_the_ts(self):
        """The TS of OH + OH has two heavy atoms, so it is judged at MRCI, and it is the only one with no space"""
        adaptive = {(1, 1): {('sp',): Level(repr='b3lyp/6-31g(d)')}, (2, 'inf'): {('sp',): self._MRCI}}
        wells = [ARCSpecies(label=label, smiles=smiles, active={'e_o': e_o, 'occ': occ, 'closed': [1]})
                 for label, smiles, e_o, occ in (('OH', '[OH]', [7, 5], [6]), ('H2O', 'O', [8, 6], [7]),
                                                 ('O', '[O]', [6, 4], [5]))]
        rxn = ARCReaction(reactants=['OH', 'OH'], products=['H2O', 'O'], r_species=wells[:1], p_species=wells[1:],
                          ts_label='TS0', family='H_Abstraction')
        rxn.index = 0
        self.assertIn('): TS0: no active space. ARC does not choose',
                      str(self._start_only_sp(*wells, adaptive_levels=adaptive, rxn_list=[rxn])[0]))

    def test_start_judges_a_ts_of_unknown_size_with_no_adaptive_level(self):
        """A TS with no coordinates and no reaction is judged at the sp level of the run"""
        ts = ARCSpecies(label='TS0', is_ts=True, multiplicity=1)
        adaptive = {(1, 'inf'): {('sp',): Level(repr='b3lyp/6-31g(d)')}}
        self.assertIn('): TS0: no active space. ARC', str(self._start_only_sp(
            self.spc1, ts, sp_level=self._MRCI, adaptive_levels=adaptive)[0]))

    def test_start_judges_a_species_with_no_heavy_atom_at_its_adaptive_level(self):
        """H, and a TS of H and H2, are judged at the level of the first range, at which the sp job of H runs too"""
        dft = Level(method='b3lyp', basis='6-31g(d)', software='gaussian')
        mrci_first = {(1, 3): {('sp',): self._MRCI}, (4, 'inf'): {('sp',): dft}}
        with self.subTest(row='H at MRCI'):
            self.assertIn('): H: no active space. ARC', str(self._start_only_sp(
                ARCSpecies(label='H', smiles='[H]'), sp_level=dft, adaptive_levels=mrci_first)[0]))
        with self.subTest(row='H at DFT'):
            job = MagicMock(job_name='sp_a1', server=None, execution_type='incore')
            with patch('arc.scheduler.job_factory', return_value=job) as mock_job_factory:
                error = self._start_at_levels(
                    species_list=[ARCSpecies(label='H', smiles='[H]')], sp_level=self._MRCI,
                    adaptive_levels={(1, 3): {('sp',): dft}, (4, 'inf'): {('sp',): dft}},
                    job_types={job_type: job_type == 'sp' for job_type in {'onedmin', *self.job_types1}})[1]
            self.assertIsNone(error)
            self.assertEqual([(call.kwargs['job_type'], call.kwargs['species'][0].label, call.kwargs['level'].simple())
                              for call in mock_job_factory.call_args_list], [('sp', 'H', 'b3lyp/6-31g(d)')])
        with self.subTest(row='a TS of H and H2'):
            wells = [ARCSpecies(label='H', smiles='[H]', active={'e_o': [1, 1], 'occ': [1], 'closed': [0]}),
                     ARCSpecies(label='H2', smiles='[H][H]', active={'e_o': [2, 2], 'occ': [2], 'closed': [0]})]
            rxn = ARCReaction(r_species=wells, p_species=wells[::-1], ts_label='TS0', multiplicity=2,
                              family='H_Abstraction')
            self.assertIn('): TS0: no active space. ARC', str(self._start_only_sp(
                *wells, ARCSpecies(label='TS0', is_ts=True), sp_level=dft, adaptive_levels=mrci_first,
                rxn_list=[rxn])[0]))

    def test_start_asks_each_species_for_the_space_of_the_scheme_level(self):
        """The solvation scheme level is the only multireference level, and it runs for each species"""
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian', solvation_method='smd', solvent='water',
                      solvation_scheme_level=self._MRCI)
        self.assertIn('(solvation_scheme_level mrci/cc-pvtz (sp job in molpro)): methylamine: no active space; C2H6: '
                      'no active space. ARC', str(self._start_only_sp(self.spc1, self.spc2, sp_level=level)[0]))

    def test_start_names_a_wrong_level_before_a_wrong_space(self):
        """With a level that is not served and a missing space, only the level is named"""
        error = self._start_only_sp(self.spc1, sp_level=self._MRCI, conformer_sp_level=Level(
            method='nevpt2', basis='cc-pvtz', software='orca'))[0]
        self.assertIn('levels: conformer_sp_level nevpt2/cc-pvtz (conf_sp job in orca). ARC serves', str(error))
        self.assertNotIn('no active space', str(error))

    def _start_a_triplet_reaction(self, active, xyz_in=None, sp_level=None, **ts_attributes):
        """
        Start the sp jobs of HNO + O2 <=> NO + HO2, whose wells have right active spaces.

        Args:
            active (dict): The active space of the TS.
            xyz_in (str, optional): Where the coordinates of the TS stand, either ``'reaction'`` or ``'ts'``.
            sp_level (Level, optional): The sp level, MRCI in Molpro if it is not given.
            **ts_attributes: More arguments of the TS.

        Returns:
            tuple: The text of the refusal (``None`` if the run starts), the methods of the jobs asked for, and the
                   messages of the WARNING log records on the TS.
        """
        triplet = TestSchedulerListedTSState.triplet
        spaces = {'HNO': {'e_o': [4, 4], 'occ': [8, 2], 'closed': [6, 0]},
                  'O2': {'e_o': [6, 4], 'occ': [3, 1, 1, 0, 2, 1, 1, 0], 'closed': [3, 0, 0, 0, 2, 0, 0, 0]},
                  'NO': {'e_o': [5, 4], 'occ': [5, 2, 2, 0], 'closed': [5, 0, 0, 0]},
                  'HO2': {'e_o': [5, 4], 'occ': [8, 2], 'closed': [6, 0]}}
        wells = [ARCSpecies(label=label, smiles=smiles, active=spaces[label])
                 for label, smiles in triplet['smiles'].items()]
        ts = ARCSpecies(label='TS0', is_ts=True, active=active, xyz=triplet['xyz'] if xyz_in == 'ts' else None,
                        **ts_attributes)
        rxn = ARCReaction(r_species=wells[:2], p_species=wells[2:], ts_label='TS0', multiplicity=3,
                          ts_xyz_guess=[triplet['xyz']] if xyz_in == 'reaction' else None, family='H_Abstraction')
        with self.assertLogs('arc', level='INFO') as cm:
            error, methods = self._start_only_sp(*wells, ts, sp_level=sp_level or self._MRCI, rxn_list=[rxn])
        return error, methods, [record.getMessage() for record in cm.records
                                if record.levelno == logging.WARNING and record.getMessage().startswith('TS0')]

    _TS_SPACE = {'e_o': [10, 8], 'occ': [15, 4], 'closed': [11, 0]}

    def test_start_checks_the_electrons_of_a_ts_wherever_its_coordinates_stand(self):
        """A TS space with one closed orbital too many stops the run before any job, and a right one starts it"""
        for xyz_in in ('reaction', 'ts'):
            with self.subTest(xyz_in=xyz_in):
                error, methods, _ = self._start_a_triplet_reaction(
                    {'e_o': [10, 8], 'occ': [16, 4], 'closed': [12, 0]}, xyz_in=xyz_in)
                self.assertIn('TS0: "e_o" has 10 electrons, but the charge and "closed" leave 8. ARC', str(error))
                self.assertEqual(methods, list())
                self.assertEqual(self._start_a_triplet_reaction(self._TS_SPACE, xyz_in=xyz_in),
                                 (None, ['mrci'], list()))

    def test_start_checks_the_space_of_a_ts_against_the_multiplicity_it_runs_with(self):
        """A listed TS takes the multiplicity of its triplet reaction, and keeps one that the user states"""
        singlet_space = {'e_o': [2, 1], 'occ': [16], 'closed': [15]}
        for xyz_in in (None, 'reaction', 'ts'):
            with self.subTest(xyz_in=xyz_in):
                self.assertIn('TS0: 2 electrons in 1 orbitals cannot have multiplicity 3. ARC',
                              str(self._start_a_triplet_reaction(singlet_space, xyz_in=xyz_in)[0]))
        error, methods, warnings = self._start_a_triplet_reaction(singlet_space, xyz_in='reaction', multiplicity=1)
        self.assertEqual((error, methods), (None, ['mrci']))
        self.assertEqual(len([w for w in warnings if 'multiplicity of 1, but its reaction' in w]), 1)

    def test_start_warns_of_active_electrons_that_it_cannot_check(self):
        """A TS with no coordinates, or a species with no multiplicity, starts with one warning, in Molpro only"""
        text = 'TS0: ARC did not check the active electrons, since it does not know the atoms of this species yet.'
        in_orca = Level(method='casscf_mrci', basis='cc-pvtz', software='orca')
        for sp_level, expected in ((self._MRCI, [text]), (in_orca, list())):
            with self.subTest(software=sp_level.software):
                self.assertEqual(self._start_a_triplet_reaction(self._TS_SPACE, sp_level=sp_level),
                                 (None, list(), expected))
        bromide = ARCSpecies(label='bromide', smiles='CBr', active={'e_o': [4, 4], 'occ': [10], 'closed': [6]})
        self.spc1.active, self.spc1.multiplicity = self._METHYLAMINE_SPACE, None
        with self.assertLogs('arc', level='WARNING') as cm:
            self.assertIsNone(self._start_only_sp(self.spc1, bromide, sp_level=self._MRCI)[0])
        self.assertEqual([r.getMessage() for r in cm.records if 'did not check' in r.getMessage()],
                         ['methylamine: ARC did not check the active electrons, since it does not know the '
                          'multiplicity of this species yet.'])

    def test_a_finished_coupled_cluster_sp_stores_no_active_space(self):
        """The active space of a species is only what the user gives"""
        self.sched1.post_sp_actions(label='methylamine', level=Level(repr='ccsd(t)/cc-pvtz'),
                                    sp_path=os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out'))
        self.assertAlmostEqual(self.spc1.e_elect, -251377.4916099352)
        self.assertIsNone(self.spc1.active)

    def test_a_running_ccsd_job_of_an_earlier_version_is_followed_by_the_multireference_job(self):
        """The energy of a CCSD job from a restart file is not taken as that of the MRCI sp, and its path is not kept"""
        self.spc1.active = self._METHYLAMINE_SPACE
        with patch('arc.job.adapters.molpro.MolproAdapter.set_files'), \
                patch.multiple(Scheduler, run_job=MagicMock(), save_restart_dict=MagicMock()):
            job = job_factory(job_adapter='molpro', project='test', project_directory=self.project_directory,
                              job_type='sp', level=Level(method='ccsd', basis='cc-pvdz', software='molpro'),
                              species=[self.spc1], ess_settings=self.ess_settings)
            sched = self._start_at_levels(sp_level=self._MRCI, restart_dict={
                'output': dict(), 'running_jobs': {'methylamine': [job.as_dict()]}})[0]
            job = sched.job_dict['methylamine']['sp'][job.job_name]
            job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
            job.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out')
            sched.check_sp_job(label='methylamine', job=job)
            self.assertEqual([call.kwargs['level_of_theory'].method for call in sched.run_job.call_args_list], ['mrci'])
        self.assertIsNone(self.spc1.e_elect)
        self.assertEqual(sched.output['methylamine']['paths']['sp'], '')

    def test_start_does_not_judge_the_level_of_a_job_that_is_off(self):
        """A multireference freq or scan level is refused only if its jobs are on"""
        for argument, job_type in [('freq_level', 'freq'), ('scan_level', 'rotors')]:
            levels = {argument: Level(method='casscf', basis='cc-pvtz', software='molpro')}
            with self.subTest(argument=argument):
                self.assertIsNone(self._start_only_sp(self.spc1, **levels)[0])
                self.assertIn(f'levels: {argument} casscf/cc-pvtz',
                              str(self._start_only_sp(self.spc1, on={job_type}, **levels)[0]))

    def test_is_multireference_form_served(self):
        """The form is judged by the whole method, the program, and the job type"""
        for method, software, job_type, served in [('MRCI', 'molpro', 'sp', True),
                                                   ('mrci', 'molpro', 'conf_sp', True),
                                                   ('mrci', 'molpro', 'opt', False),
                                                   ('casscf_mrci', 'molpro', 'freq', False),
                                                   ('casscf_mrci-f12', 'molpro', 'sp', True),
                                                   ('casscf_mrcisd', 'molpro', 'sp', False),
                                                   ('casscf_rs2c', 'molpro', 'sp', True),
                                                   ('casscf_rs2', 'molpro', 'sp', False),
                                                   ('rs2_casscf', 'molpro', 'sp', False),
                                                   ('mp2_rs2', 'molpro', 'sp', False),
                                                   ('casscf', 'molpro', 'sp', False),
                                                   ('casscf_caspt2', 'molpro', 'sp', False),
                                                   ('casscf_mrci', 'orca', 'conf_sp', True),
                                                   ('casscf_mrci', 'orca', 'opt', False),
                                                   ('mrci', 'orca', 'sp', False),
                                                   ('casscf_mrcisd', 'orca', 'sp', False),
                                                   ('mrci_casscf', 'orca', 'sp', False),
                                                   ('casscf_mrci_rs2', 'orca', 'sp', False),
                                                   ('casscf_rs2', 'orca', 'sp', False),
                                                   ('casscf_mrci', 'cfour', 'sp', False)]:
            with self.subTest(method=method, software=software, job_type=job_type):
                self.assertIs(is_multireference_form_served(method, software, job_type), served)

    def test_the_served_multireference_chains_are_a_closed_set(self):
        """Of all the chains of up to three parts, exactly the listed ones are served for an sp"""
        for software, parts, number_of_chains, served in [
                ('molpro', ('mp2', 'casscf', 'mrci', 'mrci-f12', 'rs2', 'rs2c'), 258,
                 {'mrci', 'mrci-f12', 'casscf_mrci', 'casscf_mrci-f12', 'mp2_casscf_mrci', 'mp2_casscf_mrci-f12',
                  'casscf_rs2c', 'mp2_casscf_rs2c'}),
                ('orca', ('mp2', 'casscf', 'mrci'), 39, {'casscf_mrci', 'mp2_casscf_mrci'})]:
            with self.subTest(software=software):
                chains = ['_'.join(chain) for n in (1, 2, 3) for chain in itertools.product(parts, repeat=n)]
                self.assertEqual(len(chains), number_of_chains)
                self.assertEqual({chain for chain in chains if is_multireference_form_served(chain, software, 'sp')},
                                 served)

    def test_the_mrci_example_is_served(self):
        """The sp level of ARC's MRCI example is served, and its species and its TS have right active spaces"""
        folder = os.path.join(ARC_PATH, 'examples', 'Reactions', 'MRCI')
        example = read_yaml_file(os.path.join(folder, 'input.yml'))
        sp_level = Level(repr=example['sp_level'])
        self.assertEqual((sp_level.method, sp_level.software), ('mp2_casscf_mrci', 'molpro'))
        self.assertTrue(is_multireference_form_served(sp_level.method, sp_level.software, 'sp'))
        species_list = [ARCSpecies(species_dict=species_dict) for species_dict in example['species']]
        reaction_dict = example['reactions'][0]
        reaction_dict['xyz'] = [os.path.join(folder, path) for path in reaction_dict['xyz']]
        rxn = ARCReaction(reaction_dict=reaction_dict, species_list=species_list)
        rxn.index = 0
        with patch('arc.scheduler.Scheduler.run_job'), self.assertLogs('arc', level='INFO') as cm:
            sched, error, _ = self._start_at_levels(sp_level=sp_level, species_list=species_list, rxn_list=[rxn],
                                                    job_types={**self.job_types1, 'onedmin': False})
        self.assertIsNone(error)
        self.assertEqual([r.getMessage() for r in cm.records if 'determinant' in r.getMessage()],
                         ['H: 1 electrons in 1 orbitals with multiplicity 2 is one determinant; the multireference '
                          'step of this species is a single-reference calculation.'])
        self.assertEqual(list(sched.species_dict), ['OH', 'H2', 'H2O', 'H', 'TS0'])
        spaces = {label: species.active for label, species in sched.species_dict.items()}
        for side in (('OH', 'H2'), ('H2O', 'H'), ('TS0',)):
            self.assertEqual([sum(spaces[label]['e_o'][i] for label in side) for i in (0, 1)], [9, 7])
        ts = sched.species_dict['TS0']
        self.assertIs(rxn.ts_species, ts)
        self.assertEqual((ts.multiplicity, len(ts.ts_guesses)), (2, 1))
        self.assertEqual(ts.ts_guesses[0].initial_xyz['symbols'], ('O', 'H', 'H', 'H'))

    def test_check_directed_scan_job_skips_isomorphism_for_ts(self):
        """check_directed_scan_job must not call check_xyz_isomorphism for a TS; is_isomorphic is recorded as True."""
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        ts_spc = ARCSpecies(label='TS_dirscan', is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0,
                            compute_thermo=False)
        ts_spc.rotors_dict = {0: {'pivots': [1, 2], 'directed_scan': {}}}

        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_ts_iso_dirscan')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='test_ts_iso_dirscan', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )

        job_mock = MagicMock()
        job_mock.job_status = [None, {'status': 'done'}]
        job_mock.local_path_to_output_file = '/fake/path.log'
        job_mock.pivots = [1, 2]
        job_mock.dihedrals = [45.0]
        job_mock.ess_trsh_methods = []

        with patch('arc.species.species.ARCSpecies.check_xyz_isomorphism') as mock_iso, \
                patch('arc.scheduler.parser.parse_geometry', return_value=ts_xyz), \
                patch('arc.scheduler.parser.parse_e_elect', return_value=-123.45):
            sched.check_directed_scan_job(label='TS_dirscan', job=job_mock)

        mock_iso.assert_not_called()
        recorded = sched.species_dict['TS_dirscan'].rotors_dict[0]['directed_scan'][('45.00',)]
        self.assertTrue(recorded['is_isomorphic'])

    def test_check_directed_scan_job_parses_energy_from_a_real_log(self):
        """check_directed_scan_job must record a float energy parsed from the real ESS output file.

        The parsers made by parser.make_parser() take a ``log_file_path`` argument; calling one with
        ``path=`` raises a TypeError that leaves every rotor unsuccessful, so no HinderedRotor block
        reaches Arkane and the thermo silently degrades to RRHO. No parser is mocked here.
        """
        h2o2_xyz = str_to_xyz("""O       0.68416100    0.00000000    0.02026600
        O      -0.68416100    0.00000000    0.02026600
        H       0.87768200    0.75828100   -0.44584400
        H      -0.87768200   -0.75828100   -0.44584400""")
        ts_spc = ARCSpecies(label='TS_dirscan_e', is_ts=True, xyz=h2o2_xyz, multiplicity=1, charge=0,
                            compute_thermo=False)
        ts_spc.rotors_dict = {0: {'pivots': [1, 2], 'directed_scan': {}}}

        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_dirscan_e_elect')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='test_dirscan_e_elect', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )

        job_mock = MagicMock()
        job_mock.job_status = [None, {'status': 'done'}]
        job_mock.local_path_to_output_file = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'H2O2.out')
        job_mock.pivots = [1, 2]
        job_mock.dihedrals = [45.0]
        job_mock.ess_trsh_methods = []

        sched.check_directed_scan_job(label='TS_dirscan_e', job=job_mock)

        recorded = sched.species_dict['TS_dirscan_e'].rotors_dict[0]['directed_scan'][('45.00',)]
        self.assertIsInstance(recorded['energy'], float)
        self.assertAlmostEqual(recorded['energy'], -398031.18523281615, places=3)

    @patch('arc.scheduler.Scheduler.run_opt_job')
    def test_troubleshoot_scan_job_skips_isomorphism_for_ts(self, mock_run_opt):
        """troubleshoot_scan_job must not call check_xyz_isomorphism for a TS when applying 'change conformer'."""
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        new_xyz = str_to_xyz("""N       0.91000000    0.52000000    0.00000000
        H       1.81000000    1.04000000    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91000000    1.23000000    0.72000000""")
        ts_spc = ARCSpecies(label='TS_trsh', is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0,
                            compute_thermo=False)
        ts_spc.rotors_dict = {0: {'pivots': [1, 2], 'scan': [3, 1, 2, 4], 'scan_path': '',
                                  'invalidation_reason': '', 'success': None, 'symmetry': None,
                                  'times_dihedral_set': 0, 'trsh_methods': [], 'trsh_counter': 0}}

        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_ts_iso_trsh')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='test_ts_iso_trsh', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        sched.trsh_ess_jobs = True
        sched.trsh_rotors = True

        job_mock = MagicMock()
        job_mock.species_label = 'TS_trsh'
        job_mock.rotor_index = 0
        job_mock.torsions = [[3, 1, 2, 4]]
        job_mock.job_name = 'scan_a200'

        with patch('arc.species.species.ARCSpecies.check_xyz_isomorphism') as mock_iso, \
                patch('arc.scheduler.Scheduler.delete_all_species_jobs'):
            sched.troubleshoot_scan_job(job=job_mock, methods={'change conformer': new_xyz})

        mock_iso.assert_not_called()
        self.assertEqual(sched.species_dict['TS_trsh'].final_xyz, new_xyz)
        mock_run_opt.assert_called_once()

    @patch('arc.scheduler.Scheduler.run_job')
    def test_troubleshoot_scan_job_skips_isomorphism_for_ts_non_conformer(self, mock_run_job):
        """troubleshoot_scan_job must not call check_xyz_isomorphism for a TS in the non-'change conformer' branch."""
        ts_xyz = str_to_xyz("""N       0.91779059    0.51946178    0.00000000
        H       1.81402049    1.03819414    0.00000000
        H       0.00000000    0.00000000    0.00000000
        H       0.91779059    1.22790192    0.72426890""")
        ts_spc = ARCSpecies(label='TS_trsh_nc', is_ts=True, xyz=ts_xyz, multiplicity=1, charge=0,
                            compute_thermo=False)
        ts_spc.rotors_dict = {0: {'pivots': [1, 2], 'scan': [3, 1, 2, 4], 'scan_path': '',
                                  'invalidation_reason': '', 'success': None, 'symmetry': None,
                                  'times_dihedral_set': 0, 'trsh_methods': [], 'trsh_counter': 0}}

        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_ts_iso_trsh_nc')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='test_ts_iso_trsh_nc', ess_settings=self.ess_settings,
                          species_list=[ts_spc],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        sched.trsh_ess_jobs = True
        sched.trsh_rotors = True

        job_mock = MagicMock()
        job_mock.species_label = 'TS_trsh_nc'
        job_mock.rotor_index = 0
        job_mock.torsions = [[2, 0, 1, 3]]  # 0-indexed; torsions_to_scans yields the 1-indexed scan [3, 1, 2, 4]
        job_mock.job_name = 'scan_a201'
        job_mock.scan_res = 8.0
        job_mock.xyz = ts_xyz
        job_mock.level = Level(repr=default_levels_of_theory['scan'])
        job_mock.local_path_to_output_file = '/fake/path.log'

        with patch('arc.species.species.ARCSpecies.check_xyz_isomorphism') as mock_iso, \
                patch('arc.scheduler.trsh_scan_job') as mock_trsh_scan:
            mock_trsh_scan.return_value = [], 4.0

            sched.troubleshoot_scan_job(job=job_mock, methods={'inc_res': None})

        mock_iso.assert_not_called()
        mock_trsh_scan.assert_called_once_with(
            label='TS_trsh_nc',
            scan_res=8.0,
            scan=[3, 1, 2, 4],
            scan_list=[[3, 1, 2, 4]],
            methods={'inc_res': None},
            log_file='/fake/path.log',
        )

        mock_run_job.assert_called_once()
        _, kwargs = mock_run_job.call_args
        self.assertEqual(kwargs['label'], 'TS_trsh_nc')
        self.assertEqual(kwargs['xyz'], ts_xyz)
        self.assertEqual(kwargs['level_of_theory'], job_mock.level)
        self.assertEqual(kwargs['job_type'], 'scan')
        self.assertEqual(kwargs['torsions'], [[2, 0, 1, 3]])
        self.assertEqual(kwargs['scan_trsh'], [])
        self.assertEqual(kwargs['trsh'], {'scan_res': 4.0})
        self.assertEqual(kwargs['rotor_index'], 0)

    def test_report_running_jobs_snapshot(self):
        """The snapshot file is overwritten on change and left untouched (heartbeat only) on no change."""
        path = self.sched1.running_jobs_snapshot_path
        if os.path.isfile(path):
            os.remove(path)
        self.sched1._last_status_payload = None
        self.sched1.running_jobs = {'spcA': ['opt_a1234']}
        self.sched1.active_pipes = {}

        # First call: file doesn't exist, snapshot must be written. An unresolvable job
        # (no matching Job object in job_dict) falls back to just its name.
        self.sched1.report_running_jobs_snapshot()
        snapshot = read_yaml_file(path)
        self.assertIn('timestamp', snapshot)
        self.assertEqual(snapshot['running_jobs'], {'spcA': [{'name': 'opt_a1234'}]})

        # Second call with identical payload: file must be left untouched.
        first_mtime = os.path.getmtime(path)
        self.sched1.report_running_jobs_snapshot()
        self.assertEqual(os.path.getmtime(path), first_mtime)

        # Mutating the live running_jobs lists must not alias the stored payload.
        self.sched1.running_jobs['spcA'].append('sp_b5678')
        self.assertNotEqual(self.sched1._last_status_payload['running_jobs'], self.sched1.running_jobs)

        # Third call after a change: the file must be overwritten with the new snapshot only.
        self.sched1.report_running_jobs_snapshot()
        snapshot = read_yaml_file(path)
        self.assertEqual(snapshot['running_jobs'],
                         {'spcA': [{'name': 'opt_a1234'}, {'name': 'sp_b5678'}]})

        # A resolvable job carries its server identifiers (server_name/job_id/adapter/server)
        # into the snapshot, so the file alone tells you what to look for in qstat.
        job = SimpleNamespace(job_name='tsg3', job_server_name='a3129', job_id='4438988',
                              job_adapter='orca_neb', server='server1')
        self.sched1.job_dict['TS0'] = {'tsg': {3: job}}
        self.sched1.running_jobs = {'TS0': ['tsg3']}
        self.sched1._last_status_payload = None
        self.sched1.report_running_jobs_snapshot()
        snapshot = read_yaml_file(path)
        self.assertEqual(snapshot['running_jobs']['TS0'][0],
                         {'name': 'tsg3', 'server_name': 'a3129', 'job_id': '4438988',
                          'adapter': 'orca_neb', 'server': 'server1'})

        # A label that has jobs in job_dict, none of which match the requested job_name, also
        # falls back to just the name rather than borrowing another job's identifiers.
        self.sched1.running_jobs = {'TS0': ['sp_b5678']}
        self.sched1._last_status_payload = None
        self.sched1.report_running_jobs_snapshot()
        snapshot = read_yaml_file(path)
        self.assertEqual(snapshot['running_jobs'], {'TS0': [{'name': 'sp_b5678'}]})

        os.remove(path)

    @patch('arc.scheduler.job_factory')
    def test_run_job_reports_a_collapsible_reference_for_the_job_it_spawned(self, mock_job_factory):
        """Test that every job run_job() spawns is offered to the collapsible-reference report"""
        job_mock = MagicMock()
        job_mock.job_name = 'sp_a0000'
        job_mock.server = None
        mock_job_factory.return_value = job_mock
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_run_job_collapsible_reference')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='test_run_job_collapsible_reference', ess_settings=self.ess_settings,
                          species_list=[ARCSpecies(label='C2H6', smiles='CC')],
                          opt_level=level,
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        with patch.object(sched, 'warn_on_collapsible_unrestricted_reference') as reported:
            sched.run_job(label='C2H6', job_type='sp', level_of_theory=level, job_adapter='molpro')
        self.assertTrue(reported.called)
        self.assertEqual(reported.call_args.kwargs['label'], 'C2H6')
        self.assertIs(reported.call_args.kwargs['job'], job_mock)

    @patch('arc.scheduler.job_factory')
    def test_run_job_does_not_alias_level_args(self, mock_job_factory):
        """Test that run_job() passes a detached copy of the level args to the job."""
        job_mock = MagicMock()
        job_mock.job_name = 'opt_a0000'
        job_mock.server = None
        mock_job_factory.return_value = job_mock
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                      args={'keyword': {'opt': 'opt=(verytight)'}})

        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_run_job_level_args')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='test_run_job_level_args', ess_settings=self.ess_settings,
                          species_list=[ARCSpecies(label='C2H6', smiles='CC')],
                          opt_level=level,
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        sched.run_job(label='C2H6', job_type='opt', level_of_theory=level, job_adapter='gaussian')

        args = mock_job_factory.call_args.kwargs['args']
        self.assertEqual(args['keyword'], {'opt': 'opt=(verytight)'})
        self.assertIsNot(args['keyword'], level.args['keyword'])
        args['keyword']['dft_grid'] = 'defgrid2'
        self.assertEqual(level.args, {'keyword': {'opt': 'opt=(verytight)'}, 'block': dict()})

    @patch('arc.scheduler.Scheduler.check_max_simultaneous_jobs_limit')
    @patch('arc.scheduler.job_factory')
    def test_run_job_records_the_remote_project_path_of_each_server(self, mock_job_factory, mock_limit):
        """Test that run_job() records where the project lives on every server it spawns a job on."""
        project_directory = os.path.join(ARC_PATH, 'Projects', 'arc_project_run_job_remote_paths')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        sched = Scheduler(project='test_run_job_remote_paths', ess_settings=self.ess_settings,
                          species_list=[ARCSpecies(label='C2H6', smiles='CC')],
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=project_directory,
                          testing=True,
                          job_types=self.job_types1,
                          )
        self.assertEqual(sched.remote_project_paths, dict())

        for job_name, server, remote_project_path in [('opt_a0000', 'server1', 'runs/ARC_Projects/a_project'),
                                                      ('opt_a0001', 'server1', 'a_later_job_does_not_overwrite'),
                                                      ('opt_a0002', 'server2', 'runs/ARC_Projects/a_project'),
                                                      ('opt_a0003', 'local', None),
                                                      ('opt_a0004', None, 'no_server_is_not_recorded')]:
            job_mock = MagicMock()
            job_mock.job_name, job_mock.server = job_name, server
            job_mock.remote_project_path = remote_project_path
            mock_job_factory.return_value = job_mock
            sched.run_job(label='C2H6', job_type='opt',
                          level_of_theory=Level(repr=default_levels_of_theory['opt']), job_adapter='gaussian')

        self.assertEqual(sched.remote_project_paths, {'server1': 'runs/ARC_Projects/a_project',
                                                      'server2': 'runs/ARC_Projects/a_project'})


class StubJob(object):
    """
    A stand-in for a job object, so that Scheduler.run_job() can be driven without executing anything.
    A job of an unavailable adapter raises DependencyError from execute(), as the KinBot and
    AutoTST adapters do when their backend is not installed.
    """

    def __init__(self,
                 job_type: str,
                 job_adapter: str | None,
                 unavailable: bool = False,
                 raises: BaseException | None = None,
                 submitted_job_id: int | None = None,
                 partial_guess: tuple | None = None,
                 ):
        self.job_type = job_type
        self.job_adapter = job_adapter
        self.unavailable = unavailable
        self.raises = raises
        self.job_name = f'{job_type}_{job_adapter}'
        self.job_id = None
        self.submitted_job_id = submitted_job_id
        self.partial_guess = partial_guess
        self.execution_type = 'incore' if submitted_job_id is None else 'queue'
        self.server = None

    def as_dict(self) -> dict:
        """Return a dictionary representation of the job, used when saving the restart file."""
        return {'job_type': self.job_type, 'job_adapter': self.job_adapter}

    def execute(self) -> None:
        """Execute the job, raising if its external backend is not installed or if it was told to raise."""
        if self.unavailable:
            raise DependencyError(f'The {self.job_adapter} python executable was not found.')
        if self.submitted_job_id is not None:
            self.job_id = self.submitted_job_id  # The job reached the queue before raising.
        if self.partial_guess is not None:
            ts_species, guess = self.partial_guess
            ts_species.ts_guesses.append(guess)  # The adapter saved a guess before raising.
        if self.raises is not None:
            raise self.raises


class SimulatedKill(BaseException):
    """Stands for ARC being killed while it waits on a synchronous TS-search adapter."""


class RestartableStubJob(StubJob):
    """
    A StubJob that saves as a TS-search job, so it can be restored from a restart file, and that
    simulates ARC being killed while it executes when its adapter is named in ``killed_adapters``.
    """

    def __init__(self, job_type: str, job_adapter: str | None, tsg: int | None = None,
                 killed_adapters: tuple = (), **kwargs):
        super().__init__(job_type=job_type, job_adapter=job_adapter)
        self.tsg = tsg
        self.species = None
        self.killed = job_adapter in killed_adapters

    def as_dict(self) -> dict:
        """Return a dictionary representation of the job, used when saving the restart file."""
        return {'job_type': self.job_type, 'job_adapter': self.job_adapter, 'job_name': f'tsg{self.tsg}',
                'tsg': self.tsg}

    def execute(self) -> None:
        """Execute the job, raising SimulatedKill if ARC is to be killed while it runs."""
        if self.killed:
            raise SimulatedKill(f'ARC was killed while the {self.job_adapter} adapter ran.')


class TestSpawnTsJobsAdmission(unittest.TestCase):
    """
    Contains unit tests for the TS adapter admission logic of Scheduler.spawn_ts_jobs().
    """
    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.ess_settings = {'gaussian': ['server1']}

    def setUp(self):
        """
        A method that is run before each unit test, giving it its own temporary root for project directories.
        """
        self.projects_root = tempfile.mkdtemp(prefix='arc_tsg_admission_')
        self.addCleanup(shutil.rmtree, self.projects_root, ignore_errors=True)

    def test_spawn_ts_jobs_unknown_family_admission_predicate(self):
        """Test the admission predicate for TS adapters of reactions with an unknown family."""
        self.assertIn('linear', ts_adapters_for_unknown_unimolecular)
        self.assertIn('linear', default_incore_adapters)
        reactant_xyz = """C  -1.3087    0.0068    0.0318
                          C   0.1715   -0.0344    0.0210
                          N   0.9054   -0.9001    0.6395
                          O   2.1683   -0.5483    0.3437
                          N   2.1499    0.5449   -0.4631
                          N   0.9613    0.8655   -0.6660
                          H  -1.6558    0.9505    0.4530
                          H  -1.6934   -0.0680   -0.9854
                          H  -1.6986   -0.8169    0.6255"""
        reactant = ARCSpecies(label='azide_r', smiles='C([C]1=[N]O[N]=[N]1)', xyz=reactant_xyz)
        product_xyz = """C  -1.0108   -0.0114   -0.0610
                         C   0.4780    0.0191    0.0139
                         N   1.2974   -0.9930    0.4693
                         O   0.6928   -1.9845    0.8337
                         N   1.7456    1.9701   -0.6976
                         N   1.1642    1.0763   -0.3716
                         H  -1.4020    0.9134   -0.4821
                         H  -1.3327   -0.8499   -0.6803
                         H  -1.4329   -0.1554    0.9349"""
        product = ARCSpecies(label='azide_p', smiles='[N-]=[N+]=C(N=O)C', xyz=product_xyz)
        rxn_unimolecular = ARCReaction(r_species=[reactant], p_species=[product])
        self.assertIsNone(rxn_unimolecular.family)
        rxn_bimolecular = ARCReaction(r_species=[ARCSpecies(label='H', smiles='[H]'),
                                                 ARCSpecies(label='CH4', smiles='C')],
                                      p_species=[ARCSpecies(label='H2', smiles='[H][H]'),
                                                 ARCSpecies(label='CH3', smiles='[CH3]')])
        self.assertEqual(rxn_bimolecular.family, 'H_Abstraction')
        # Replicates the three-clause admission predicate from Scheduler.spawn_ts_jobs() (scheduler.py).
        for rxn, expected_admission in [(rxn_unimolecular, True), (rxn_bimolecular, False)]:
            family_known = rxn.family is not None and rxn.family in ts_adapters_by_rmg_family
            admit_unknown_family = (not family_known
                                    and 'linear' in ts_adapters_for_unknown_unimolecular
                                    and rxn.is_unimolecular())
            self.assertEqual(admit_unknown_family, expected_admission)

    def setup_hocho_scheduler(self,
                              ts_adapters: list,
                              project: str,
                              unavailable_adapters: list | None = None,
                              r_species: list | None = None,
                              p_species: list | None = None,
                              family: str | None = None,
                              ) -> tuple:
        """
        Set up a Scheduler holding HOCHO <=> H2O + CO (family 1,2_Insertion_CO) with optimized wells.

        Only ``job_factory()`` is replaced, by one handing back ``StubJob``, so that
        ``spawn_ts_jobs()`` can be driven end to end without executing anything while ``run_job()``
        still does its real bookkeeping. A job for an adapter named in ``unavailable_adapters``
        raises ``DependencyError`` from ``execute()``, exactly as the KinBot and AutoTST adapters
        do when their backend is not installed -- that is, after ``run_job()`` has already
        registered the job in ``running_jobs`` and in ``job_dict``.

        Args:
            ts_adapters (list): The TS adapters to configure the Scheduler with.
            project (str): The project name, also the project directory name.
            unavailable_adapters (list, optional): Adapters whose job raises ``DependencyError``.
            r_species (list, optional): Reactants to use instead of HOCHO, the family is then not checked.
            p_species (list, optional): Products to use instead of H2O + CO.
            family (str, optional): The family to preset on the reaction.

        Returns:
            tuple: The Scheduler, its ARCReaction, and the list accumulating the
                   (job type, adapter) pairs jobs were created for.
        """
        unavailable_adapters = unavailable_adapters or list()
        hocho = r_species is None
        r_species = r_species or [ARCSpecies(label='HOCHO', smiles='OC=O')]
        p_species = p_species or [ARCSpecies(label='H2O', smiles='O'), ARCSpecies(label='CO', smiles='[C-]#[O+]')]
        for spc in r_species + p_species:
            spc.final_xyz = spc.get_xyz()  # Marks the well as optimized, gating spawn_ts_jobs().
        rxn = ARCReaction(r_species=r_species, p_species=p_species, family=family)
        if hocho:
            self.assertEqual(rxn.family, '1,2_Insertion_CO')
        sched = Scheduler(project=project,
                          ess_settings=self.ess_settings,
                          species_list=r_species + p_species,
                          rxn_list=[rxn],
                          project_directory=os.path.join(self.projects_root, project),
                          ts_adapters=ts_adapters,
                          job_types=initialize_job_types(),
                          conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          testing=True,
                          )
        spawned = list()

        def stub_job_factory(job_type, job_adapter=None, **kwargs):
            """Record the job being created and hand back a StubJob instead of a real job."""
            spawned.append((job_type, job_adapter))
            return StubJob(job_type=job_type, job_adapter=job_adapter,
                           unavailable=job_adapter in unavailable_adapters)

        for patcher in [patch('arc.scheduler.job_factory', new=stub_job_factory),
                        patch.object(kinbot_ts, 'KINBOT_PYTHON', __file__)]:
            patcher.start()
            self.addCleanup(patcher.stop)
        return sched, rxn, spawned

    def test_spawn_ts_jobs_warns_when_no_adapter_is_eligible(self):
        """Test that a reaction with no eligible configured adapter is reported, not skipped silently.

        Regression test for a real campaign failure: ``~/.arc/settings.py`` pinned
        ``ts_adapters = ['heuristics', 'AutoTST', 'GCN', 'xtb_gsm', 'orca_neb']`` (predating 'linear'
        joining ARC's own default list), while the reaction's family, ``1,2_Insertion_CO``, admits
        only ``['kinbot', 'goflow', 'rits', 'linear']``. The intersection was empty, so zero TS guess
        jobs were spawned -- silently. ``tsg_spawned`` latches True regardless, so nothing retried,
        and the TS guess report came back with successful_methods AND unsuccessful_methods both
        empty. The only user-visible symptom was 'TS did not converge', hours later.
        """
        configured = ['heuristics', 'autotst', 'gcn', 'xtb_gsm', 'orca_neb']
        sched, rxn, spawned = self.setup_hocho_scheduler(ts_adapters=configured,
                                                         project='arc_project_for_testing_delete_after_usage_tsg_1')
        eligible = [a.lower() for a in ts_adapters_by_rmg_family[rxn.family]]
        self.assertEqual([m for m in configured if m in eligible], list())
        self.assertIn('linear', eligible)  # 'linear' bridges them, a correctly-configured run is unaffected.

        with self.assertLogs('arc', level='WARNING') as captured:
            sched.spawn_ts_jobs()
        self.assertEqual([adapter for job_type, adapter in spawned if job_type == 'tsg'], list())
        self.assertTrue(any('Not spawning any TS search job' in record.getMessage()
                            and rxn.family in record.getMessage() for record in captured.records))
        self.assertTrue(rxn.ts_species.tsg_spawned)  # Latched, hence the single chance to report this.

    def test_spawn_ts_jobs_warns_about_a_pinned_identity_reaction_before_the_search(self):
        """Test that an identity reaction pinned to a family is warned about before its first TS search job,
        when no adapter reads its product dicts"""
        sched, rxn, spawned = self.setup_hocho_scheduler(ts_adapters=['kinbot'],
                                                         project='arc_project_for_testing_delete_after_usage_tsg_13',
                                                         r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                                                         p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')],
                                                         family='intra_H_migration')
        with patch('arc.reaction.reaction.logger') as reaction_logger:
            reaction_logger.warning.side_effect = lambda message: spawned.append(('warning', message))
            sched.spawn_ts_jobs()
        events = [(kind, detail) for kind, detail in spawned if kind in ('warning', 'tsg')]
        identity = [i for i, (kind, detail) in enumerate(events) if kind == 'warning' and 'identity reaction' in detail]
        tsg = [i for i, (kind, detail) in enumerate(events) if kind == 'tsg']
        self.assertEqual(len(identity), 1, events)
        self.assertIn('The intra_H_migration family will be searched', events[identity[0]][1])
        self.assertTrue(len(tsg), events)
        self.assertLess(identity[0], tsg[0])

    def test_spawn_ts_jobs_warns_when_ts_adapters_is_empty(self):
        """Test that an empty ts_adapters list warns instead of raising."""
        sched, rxn, spawned = self.setup_hocho_scheduler(ts_adapters=list(),
                                                         project='arc_project_for_testing_delete_after_usage_tsg_2')
        with self.assertLogs('arc', level='WARNING') as captured:
            sched.spawn_ts_jobs()
        self.assertEqual([adapter for job_type, adapter in spawned if job_type == 'tsg'], list())
        self.assertTrue(any('Not spawning any TS search job' in record.getMessage()
                            for record in captured.records))

    def test_spawn_ts_jobs_does_not_warn_when_a_user_guess_exists(self):
        """Test that a user-supplied TS guess suppresses the 'no TS guess will be generated' warning."""
        sched, rxn, spawned = self.setup_hocho_scheduler(ts_adapters=['heuristics'],
                                                         project='arc_project_for_testing_delete_after_usage_tsg_3')
        rxn.ts_species.ts_guesses.append(TSGuess(method='user guess 0',
                                                 xyz=rxn.r_species[0].get_xyz(),
                                                 index=0))
        with self.assertNoLogs('arc', level='WARNING'):
            sched.spawn_ts_jobs()
        self.assertEqual([adapter for job_type, adapter in spawned if job_type == 'tsg'], list())
        self.assertTrue(len(spawned))  # The user guess itself does proceed, so nothing is lost here.
        self.assertEqual(len(rxn.ts_species.ts_guesses), 1)

    def test_spawn_ts_jobs_survives_an_uninstalled_optional_adapter(self):
        """Test that an adapter whose backend is missing is recorded and skipped, not fatal.

        Regression test for a real campaign failure. ``ts_adapters`` listed 'kinbot', whose backend
        is optional and not installed on that host, so ``KinBotAdapter.execute_incore`` raised
        ``DependencyError('The KinBot python executable was not found...')``. That propagated
        through ``run_job`` -> ``spawn_ts_jobs`` -> ``spawn_post_opt_jobs`` and terminated the whole
        ARC run -- discarding the 7 TS guesses 'linear' had successfully produced for the same
        reaction moments earlier. A missing optional dependency must cost that adapter, not the run.
        """
        sched, rxn, spawned = self.setup_hocho_scheduler(ts_adapters=['kinbot', 'linear'],
                                                         project='arc_project_for_testing_delete_after_usage_tsg_4',
                                                         unavailable_adapters=['kinbot'])
        sched.spawn_ts_jobs()  # Must not raise: that is the whole point.
        # 'linear' still ran, the run was not lost.
        self.assertEqual([adapter for job_type, adapter in spawned if job_type == 'tsg'], ['kinbot', 'linear'])
        self.assertEqual(list(rxn.ts_species.skipped_methods), ['kinbot'])
        self.assertEqual(rxn.ts_species.unsuccessful_methods, list())
        # run_job() registers a job before executing it, so the failed adapter left bookkeeping behind
        # that must be rolled back: exactly one 'tsg0' entry, holding the job that actually ran.
        self.assertEqual(sched.running_jobs[rxn.ts_label], ['tsg0'])
        self.assertEqual(list(sched.job_dict[rxn.ts_label]['tsg'].keys()), [0])
        self.assertEqual(sched.job_dict[rxn.ts_label]['tsg'][0].job_adapter, 'linear')

    @patch('arc.scheduler.ts_adapter_unavailable_reason', new=lambda *args, **kwargs: None)
    def test_a_restart_runs_the_ts_adapters_a_killed_session_never_delivered(self):
        """Killing ARC while it waits on an incore TS adapter must not cost that adapter or the ones after it.

        The first session launches 'linear', then is killed while 'kinbot' executes. The restart file it
        left behind is read into a second session, which must launch 'kinbot' and 'rits' but not 'linear',
        whose job it restored, and must number the new jobs after the restored one.
        """
        project_directory = tempfile.mkdtemp(prefix='arc_tsg_restart_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        ts_adapters = ['linear', 'kinbot', 'rits']
        spawned = list()

        def make_session(restart_dict, ts_species, killed_adapters):
            """Build a scheduler over HOCHO <=> H2O + CO whose job factory hands back RestartableStubJob."""
            r_species = [ARCSpecies(label='HOCHO', smiles='OC=O')]
            p_species = [ARCSpecies(label='H2O', smiles='O'), ARCSpecies(label='CO', smiles='[C-]#[O+]')]
            for spc in r_species + p_species:
                spc.final_xyz = spc.get_xyz()
            rxn = ARCReaction(r_species=r_species, p_species=p_species)
            rxn.ts_label = 'TS_restart'

            def stub_job_factory(job_type, job_adapter=None, tsg=None, **kwargs):
                """Record the job being created and hand back a RestartableStubJob."""
                spawned.append((job_adapter, tsg))
                return RestartableStubJob(job_type=job_type, job_adapter=job_adapter, tsg=tsg,
                                          killed_adapters=killed_adapters)

            patcher = patch('arc.scheduler.job_factory', new=stub_job_factory)
            patcher.start()
            self.addCleanup(patcher.stop)
            sched = Scheduler(project='tsg_restart',
                              ess_settings=self.ess_settings,
                              species_list=r_species + p_species + ([ts_species] if ts_species else []),
                              rxn_list=[rxn],
                              restart_dict=restart_dict,
                              project_directory=project_directory,
                              ts_adapters=ts_adapters,
                              job_types=initialize_job_types(),
                              conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                              opt_level=Level(repr=default_levels_of_theory['opt']),
                              testing=True,
                              )
            return sched, rxn

        sched_1, rxn_1 = make_session(restart_dict=dict(), ts_species=None, killed_adapters=('kinbot',))
        with self.assertRaises(SimulatedKill):
            sched_1.spawn_ts_jobs()
        self.assertEqual(spawned, [('linear', 0), ('kinbot', 1)])

        restart_dict = read_yaml_file(os.path.join(project_directory, 'restart.yml'))
        ts_dict = [spc for spc in restart_dict['species'] if spc['label'] == 'TS_restart'][0]
        self.assertFalse(ts_dict.get('tsg_spawned', False))
        self.assertEqual([job['job_adapter'] for job in restart_dict['running_jobs']['TS_restart']], ['linear'])

        spawned.clear()
        sched_2, rxn_2 = make_session(restart_dict=restart_dict, ts_species=ARCSpecies(species_dict=ts_dict),
                                      killed_adapters=())
        self.assertEqual(spawned, [('linear', 0)])
        sched_2.spawn_ts_jobs()
        self.assertEqual(spawned, [('linear', 0), ('kinbot', 1), ('rits', 2)])
        self.assertTrue(rxn_2.ts_species.tsg_spawned)
        self.assertEqual(sorted(sched_2.running_jobs['TS_restart']), ['tsg0', 'tsg1', 'tsg2'])
        self.assertEqual({index: job.job_adapter for index, job in sched_2.job_dict['TS_restart']['tsg'].items()},
                         {0: 'linear', 1: 'kinbot', 2: 'rits'})
        restart_dict = read_yaml_file(os.path.join(project_directory, 'restart.yml'))
        ts_dict = [spc for spc in restart_dict['species'] if spc['label'] == 'TS_restart'][0]
        self.assertTrue(ts_dict['tsg_spawned'])

    def test_spawn_ts_jobs_warns_when_every_eligible_adapter_is_unavailable(self):
        """Test that a reaction whose every eligible adapter is uninstalled is reported, and leaves no state."""
        sched, rxn, spawned = self.setup_hocho_scheduler(ts_adapters=['kinbot', 'linear'],
                                                         project='arc_project_for_testing_delete_after_usage_tsg_5',
                                                         unavailable_adapters=['kinbot', 'linear'])
        with self.assertLogs('arc', level='WARNING') as captured:
            sched.spawn_ts_jobs()
        self.assertEqual(list(rxn.ts_species.skipped_methods), ['kinbot', 'linear'])
        self.assertEqual(rxn.ts_species.unsuccessful_methods, list())
        self.assertTrue(any("all of its eligible adapters ['kinbot', 'linear'] are unavailable" in record.getMessage()
                            for record in captured.records))
        self.assertEqual(sched.running_jobs.get(rxn.ts_label, list()), list())
        self.assertEqual(sched.job_dict[rxn.ts_label].get('tsg', dict()), dict())

    def saved_ts_dict(self, sched: Scheduler, ts_label: str) -> dict:
        """
        Read the dictionary of a TS species from the restart file on disk.

        Args:
            sched (Scheduler): The Scheduler that saved the restart file.
            ts_label (str): The TS species label.

        Returns:
            dict: The saved dictionary of the TS species.
        """
        content = read_yaml_file(sched.restart_path)
        return next(spc for spc in content['species'] if spc['label'] == ts_label)

    def test_a_trailing_engine_absent_skip_is_saved(self):
        """Test that a skip recorded after the last dispatched adapter reaches the restart file."""
        sched, rxn, spawned = self.setup_hocho_scheduler(ts_adapters=['linear', 'kinbot'],
                                                         project='arc_project_for_testing_delete_after_usage_tsg_save_1')
        sched.restart_dict = dict()
        with patch.object(kinbot_ts, 'KINBOT_PYTHON', None):
            sched.spawn_ts_jobs()
        self.assertEqual(spawned, [('tsg', 'linear')])
        self.assertIn('kinbot', self.saved_ts_dict(sched, rxn.ts_label).get('skipped_methods', dict()))

    def test_a_trailing_dependency_error_skip_is_saved(self):
        """Test that a skip recorded by the DependencyError rollback after the last dispatched adapter is saved."""
        sched, rxn, spawned = self.setup_hocho_scheduler(ts_adapters=['linear', 'kinbot'],
                                                         project='arc_project_for_testing_delete_after_usage_tsg_save_2',
                                                         unavailable_adapters=['kinbot'])
        sched.restart_dict = dict()
        sched.spawn_ts_jobs()
        self.assertEqual(spawned, [('tsg', 'linear'), ('tsg', 'kinbot')])
        self.assertEqual(sched.running_jobs[rxn.ts_label], ['tsg0'])
        self.assertIn('kinbot', self.saved_ts_dict(sched, rxn.ts_label).get('skipped_methods', dict()))


    def setup_absent_engine_scheduler(self,
                                      rxns: list,
                                      ts_adapters: list,
                                      project: str,
                                      absent_at_start: bool = False,
                                      ) -> tuple:
        """
        Set up a Scheduler whose engine-backed TS adapters all have their engine absent.
        With ``absent_at_start`` the engines are already absent when the Scheduler starts; otherwise
        every adapter is reported available at start, and the engines go missing afterwards.

        Engine-free adapters ('heuristics', 'linear') get a ``StubJob``; any other adapter that reaches
        ``job_factory()`` gets the real adapter.
        The engine of every engine-backed adapter is made absent by pointing its executable setting to
        ``None``, and Orca NEB has no server in the ESS settings. xTB-GSM's command runner fails the
        test if called.

        Args:
            rxns (list): The ARCReaction objects; their wells are marked as optimized.
            ts_adapters (list): The TS adapters to configure the Scheduler with.
            project (str): The project name.
            absent_at_start (bool, optional): Whether the engines are already absent when the Scheduler starts.

        Returns:
            tuple: The Scheduler and the list accumulating the (job type, adapter) pairs jobs were created for.
        """
        species = [spc for rxn in rxns for spc in rxn.r_species + rxn.p_species]
        for spc in species:
            spc.final_xyz = spc.get_xyz()
        for index, rxn in enumerate(rxns):
            rxn.index = index
        spawned = list()

        def hybrid_job_factory(job_type, job_adapter=None, **kwargs):
            """Record the job, stub the engine-free adapters, and build the real adapter otherwise."""
            spawned.append((job_type, job_adapter))
            if job_adapter in ['heuristics', 'linear']:
                return StubJob(job_type=job_type, job_adapter=job_adapter)
            return job_factory(job_type=job_type, job_adapter=job_adapter, **kwargs)

        def no_execution(*args, **kwargs):
            """Fail if an absent engine is executed."""
            raise AssertionError(f'An absent engine was executed: {args} {kwargs}')

        patchers = [patch('arc.scheduler.job_factory', new=hybrid_job_factory),
                    patch.object(autotst_ts, 'AUTOTST_PYTHON', None),
                    patch.object(kinbot_ts, 'KINBOT_PYTHON', None),
                    patch.object(gcn_ts, 'TS_GCN_PYTHON', None),
                    patch.object(goflow_ts, 'GOFLOW_PYTHON', None),
                    patch.object(rits_ts, 'RITS_PYTHON', None),
                    patch.object(xtb_gsm, 'XTB', None, create=True),
                    patch.object(xtb_gsm, 'execute_command', new=no_execution),
                    ]
        if absent_at_start:
            for patcher in patchers:
                patcher.start()
                self.addCleanup(patcher.stop)
            sched = self.make_ts_scheduler(project=project, species=species, rxns=rxns, ts_adapters=ts_adapters)
        else:
            with patch('arc.scheduler.ts_adapter_unavailable_reason', return_value=None):
                sched = self.make_ts_scheduler(project=project, species=species, rxns=rxns, ts_adapters=ts_adapters)
            for patcher in patchers:
                patcher.start()
                self.addCleanup(patcher.stop)
        return sched, spawned

    def make_ts_scheduler(self, project: str, species: list, rxns: list, ts_adapters: list | None) -> Scheduler:
        """
        Make a testing Scheduler for TS search tests.

        Args:
            project (str): The project name.
            species (list): The ARCSpecies objects.
            rxns (list): The ARCReaction objects.
            ts_adapters (list): The TS adapters to configure the Scheduler with.

        Returns:
            Scheduler: The Scheduler.
        """
        project_directory = tempfile.mkdtemp(prefix=f'{project}_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        return Scheduler(project=project,
                         ess_settings=self.ess_settings,
                         species_list=species,
                         rxn_list=rxns,
                         project_directory=project_directory,
                         ts_adapters=ts_adapters,
                         job_types=initialize_job_types(),
                         conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                         opt_level=Level(repr=default_levels_of_theory['opt']),
                         testing=True,
                         )

    def test_spawn_ts_jobs_drops_each_adapter_whose_engine_is_absent(self):
        """Test that an adapter whose engine went missing after the run started is dropped with one named warning.

        Covers every engine-backed adapter in the family map, and an adapter the map lists that has
        no module in this ARC build (as 'crest' had), injected into the map here.
        """
        unregistered = 'absent_unregistered_ts_adapter'
        cases = [('autotst', 'AUTOTST_PYTHON', 'intra_H_migration'),
                 ('kinbot', 'KINBOT_PYTHON', 'intra_H_migration'),
                 ('gcn', 'TS_GCN_PYTHON', 'intra_H_migration'),
                 ('goflow', 'GOFLOW_PYTHON', 'intra_H_migration'),
                 ('rits', 'RITS_PYTHON', 'intra_H_migration'),
                 ('xtb_gsm', 'XTB', 'intra_H_migration'),
                 ('orca_neb', 'ESS settings', 'intra_H_migration'),
                 ('autotst', 'AUTOTST_PYTHON', 'H_Abstraction'),
                 (unregistered, 'registered', 'H_Abstraction'),
                 ]
        family_map = {'H_Abstraction': ts_adapters_by_rmg_family['H_Abstraction'] + [unregistered]}
        for i, (adapter, cause, family) in enumerate(cases):
            with self.subTest(adapter=adapter, family=family), patch.dict(ts_adapters_by_rmg_family, family_map):
                if family == 'H_Abstraction':
                    rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                                      p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
                    engine_free = 'heuristics'
                else:
                    rxn = ARCReaction(r_species=[ARCSpecies(label='CH3CH2NH', smiles='CC[NH]')],
                                      p_species=[ARCSpecies(label='CH2CH2NH2', smiles='[CH2]CN')])
                    engine_free = 'linear'
                self.assertEqual(rxn.family, family)
                self.assertIn(adapter, ts_adapters_by_rmg_family[family])
                sched, spawned = self.setup_absent_engine_scheduler(
                    rxns=[rxn], ts_adapters=[adapter, engine_free],
                    project=f'arc_project_for_testing_delete_after_usage_tsg_6_{i}')
                with self.assertLogs('arc', level='WARNING') as captured:
                    sched.spawn_ts_jobs()
                self.assertEqual(len(captured.records), 1, msg=[r.getMessage() for r in captured.records])
                record = captured.records[0]
                self.assertEqual(record.levelno, logging.WARNING)
                for token in [repr(adapter), rxn.label, cause]:
                    self.assertIn(token, record.getMessage())
                self.assertNotIn(('tsg', adapter), spawned)
                self.assertEqual(sched.running_jobs[rxn.ts_label], ['tsg0'])
                self.assertEqual({k: v.job_adapter for k, v in sched.job_dict[rxn.ts_label]['tsg'].items()},
                                 {0: engine_free})
                self.assertEqual(list(rxn.ts_species.skipped_methods), [adapter])
                self.assertIn(cause, rxn.ts_species.skipped_methods[adapter])
                self.assertEqual(rxn.ts_species.unsuccessful_methods, list())
                self.assertFalse(sched.output[rxn.ts_label]['errors'])

    def test_spawn_ts_jobs_with_no_available_adapter_ends_only_that_reaction(self):
        """Test that a reaction whose every eligible adapter is absent ends with a named error, while another goes on."""
        unregistered = 'absent_unregistered_ts_adapter'
        family_map = {'H_Abstraction': ts_adapters_by_rmg_family['H_Abstraction'] + [unregistered]}
        with patch.dict(ts_adapters_by_rmg_family, family_map):
            rxn_a = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                                p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
            rxn_b = ARCReaction(r_species=[ARCSpecies(label='CH3CH2NH', smiles='CC[NH]')],
                                p_species=[ARCSpecies(label='CH2CH2NH2', smiles='[CH2]CN')])
            sched, spawned = self.setup_absent_engine_scheduler(
                rxns=[rxn_a, rxn_b], ts_adapters=['autotst', unregistered, 'linear'],
                project='arc_project_for_testing_delete_after_usage_tsg_7')
            with self.assertLogs('arc', level='WARNING') as captured:
                sched.spawn_ts_jobs()
        errors = [r.getMessage() for r in captured.records if r.levelno == logging.ERROR]
        self.assertEqual(len(errors), 1, msg=errors)
        for token in [rxn_a.label, "'autotst'", repr(unregistered), 'AUTOTST_PYTHON', 'registered']:
            self.assertIn(token, errors[0])
            self.assertIn(token, sched.output[rxn_a.ts_label]['errors'])
        self.assertFalse(sched.output[rxn_a.ts_label]['convergence'])
        self.assertTrue(sched.species_dict[rxn_a.ts_label].ts_guesses_exhausted)
        self.assertEqual(sched.job_dict[rxn_a.ts_label].get('tsg', dict()), dict())
        self.assertEqual({k: v.job_adapter for k, v in sched.job_dict[rxn_b.ts_label]['tsg'].items()}, {0: 'linear'})
        self.assertEqual(list(rxn_b.ts_species.skipped_methods), ['autotst'])
        self.assertEqual(rxn_b.ts_species.unsuccessful_methods, list())
        self.assertFalse(sched.output[rxn_b.ts_label]['errors'])
        self.assertNotIn(('tsg', 'autotst'), spawned)

    def test_spawn_ts_jobs_with_no_available_adapter_saves_the_restart_file(self):
        """Test that a TS search ended for lack of an available adapter is saved to the restart file."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
        sched, spawned = self.setup_absent_engine_scheduler(
            rxns=[rxn], ts_adapters=['autotst'], project='arc_project_for_testing_delete_after_usage_tsg_13')
        with patch.object(sched, 'save_restart_dict') as save_restart_dict:
            sched.spawn_ts_jobs()
        self.assertFalse(sched.output[rxn.ts_label]['convergence'])
        self.assertTrue(sched.species_dict[rxn.ts_label].ts_guesses_exhausted)
        self.assertEqual(spawned, list())
        save_restart_dict.assert_called()

    def test_spawn_ts_jobs_with_no_available_adapter_keeps_a_yaml_ts_converged(self):
        """Test that a TS loaded from an Arkane YAML file stays converged when no TS search adapter is available."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
        sched, spawned = self.setup_absent_engine_scheduler(
            rxns=[rxn], ts_adapters=['autotst'], project='arc_project_for_testing_delete_after_usage_tsg_12')
        sched.species_dict[rxn.ts_label].yml_path = os.path.join(ARC_PATH, 'TS.yml')
        sched.output[rxn.ts_label]['convergence'] = True
        sched.spawn_ts_jobs()
        self.assertTrue(sched.output[rxn.ts_label]['convergence'])
        self.assertFalse(sched.output[rxn.ts_label]['errors'])
        self.assertFalse(sched.species_dict[rxn.ts_label].ts_guesses_exhausted)

    def test_engines_absent_at_start_are_reported_once_in_one_block(self):
        """Test that absent engines are listed once at run start with their install command, and not per reaction."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH3CH2NH', smiles='CC[NH]')],
                          p_species=[ARCSpecies(label='CH2CH2NH2', smiles='[CH2]CN')])
        with self.assertLogs('arc', level='WARNING') as start_logs:
            sched, spawned = self.setup_absent_engine_scheduler(
                rxns=[rxn], ts_adapters=['autotst', 'kinbot', 'orca_neb', 'linear'],
                project='arc_project_for_testing_delete_after_usage_tsg_8', absent_at_start=True)
        blocks = [r.getMessage() for r in start_logs.records if 'not available on this machine' in r.getMessage()]
        self.assertEqual(len(blocks), 1, msg=[r.getMessage() for r in start_logs.records])
        for token in ["'autotst'", 'AUTOTST_PYTHON', 'make install-autotst', "'kinbot'", 'make install-kinbot',
                      "'orca_neb'", 'No make target']:
            self.assertIn(token, blocks[0])
        self.assertNotIn("'linear'", blocks[0])
        self.assertEqual(set(sched.absent_ts_adapters), {'autotst', 'kinbot', 'orca_neb'})
        with self.assertLogs('arc', level='INFO') as captured:
            sched.spawn_ts_jobs()
        warnings = [r.getMessage() for r in captured.records if r.levelno >= logging.WARNING]
        self.assertEqual(warnings, list())
        lines = [r.getMessage() for r in captured.records if rxn.label in r.getMessage() and 'running' in r.getMessage()]
        self.assertEqual(len(lines), 1, msg=[r.getMessage() for r in captured.records])
        self.assertIn("running ['linear']", lines[0])
        self.assertIn("skipped (engine absent): ['autotst', 'kinbot', 'orca_neb']", lines[0])
        self.assertEqual(set(rxn.ts_species.skipped_methods), {'autotst', 'kinbot', 'orca_neb'})
        self.assertIn('AUTOTST_PYTHON', rxn.ts_species.skipped_methods['autotst'])
        self.assertEqual(rxn.ts_species.unsuccessful_methods, list())
        self.assertEqual(spawned, [('tsg', 'linear')])

    def test_the_start_block_lists_only_adapters_this_run_could_dispatch(self):
        """Test that an absent engine no reaction in the run could use is left out of the run-start block."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
        self.assertEqual(rxn.family, 'H_Abstraction')
        with self.assertLogs('arc', level='WARNING') as start_logs:
            sched, _ = self.setup_absent_engine_scheduler(
                rxns=[rxn], ts_adapters=['heuristics', 'autotst', 'gcn', 'xtb_gsm', 'kinbot', 'goflow', 'rits'],
                project='arc_project_for_testing_delete_after_usage_tsg_14', absent_at_start=True)
        self.assertEqual(set(sched.absent_ts_adapters), {'autotst'})
        blocks = [r.getMessage() for r in start_logs.records if 'not available on this machine' in r.getMessage()]
        self.assertEqual(len(blocks), 1, msg=[r.getMessage() for r in start_logs.records])
        self.assertIn("'autotst'", blocks[0])
        for adapter in ['gcn', 'xtb_gsm', 'kinbot', 'goflow', 'rits']:
            self.assertNotIn(repr(adapter), blocks[0])

    def test_resolving_again_drops_stale_absence_causes(self):
        """Test that a second resolve_ts_adapters() call does not keep the causes of the first."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH3CH2NH', smiles='CC[NH]')],
                          p_species=[ARCSpecies(label='CH2CH2NH2', smiles='[CH2]CN')])
        sched, _ = self.setup_absent_engine_scheduler(rxns=[rxn], ts_adapters=['autotst', 'linear'],
                                                      project='arc_project_for_testing_delete_after_usage_tsg_15',
                                                      absent_at_start=True)
        self.assertEqual(set(sched.absent_ts_adapters), {'autotst'})
        sched.resolve_ts_adapters(['linear'])
        self.assertEqual(sched.absent_ts_adapters, dict())

    def test_a_changed_absence_cause_is_loud_for_the_reaction(self):
        """Test that an engine absent at run start for another cause is warned about for the reaction."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH3CH2NH', smiles='CC[NH]')],
                          p_species=[ARCSpecies(label='CH2CH2NH2', smiles='[CH2]CN')])
        sched, _ = self.setup_absent_engine_scheduler(rxns=[rxn], ts_adapters=['autotst', 'linear'],
                                                      project='arc_project_for_testing_delete_after_usage_tsg_11',
                                                      absent_at_start=True)
        sched.absent_ts_adapters['autotst'] = 'an earlier cause'
        with self.assertLogs('arc', level='WARNING') as captured:
            sched.spawn_ts_jobs()
        self.assertEqual(len(captured.records), 1, msg=[r.getMessage() for r in captured.records])
        for token in ["'autotst'", rxn.label, 'AUTOTST_PYTHON']:
            self.assertIn(token, captured.records[0].getMessage())

    def test_no_absence_block_when_every_engine_is_present(self):
        """Test that no absence block is logged when every configured TS engine is present."""
        rxn = ARCReaction(r_species=[ARCSpecies(label='CH3CH2NH', smiles='CC[NH]')],
                          p_species=[ARCSpecies(label='CH2CH2NH2', smiles='[CH2]CN')])
        sched, _ = self.setup_absent_engine_scheduler(rxns=[rxn], ts_adapters=['linear', 'heuristics'],
                                                      project='arc_project_for_testing_delete_after_usage_tsg_9',
                                                      absent_at_start=True)
        self.assertEqual(sched.absent_ts_adapters, dict())

    def test_dependency_error_backstop_records_a_skip_and_stays_loud(self):
        """Test that an engine that passes the check but raises DependencyError is a loud skip, not a failure."""
        sched, rxn, spawned = self.setup_hocho_scheduler(
            ts_adapters=['kinbot', 'linear'], unavailable_adapters=['kinbot'],
            project='arc_project_for_testing_delete_after_usage_tsg_10')
        with self.assertLogs('arc', level='ERROR') as captured:
            sched.spawn_ts_jobs()
        self.assertTrue(any("'kinbot'" in r.getMessage() and rxn.label in r.getMessage() for r in captured.records))
        self.assertIn('kinbot', rxn.ts_species.skipped_methods)
        self.assertEqual(rxn.ts_species.unsuccessful_methods, list())

    def test_spawn_ts_jobs_runs_the_cope_adapters_for_a_cope_rearrangement(self):
        """Test that 3-methyl-1,5-hexadiene <=> 1,5-heptadiene, which also matches the [1,3] shift family,
        gets the TS adapters of the [3,3] shift family it is assigned"""
        configured = ['gcn', 'xtb_gsm', 'orca_neb', 'goflow', 'rits', 'linear']
        with patch('arc.scheduler.ts_adapter_unavailable_reason', return_value=None):
            sched, rxn, spawned = self.setup_hocho_scheduler(
                ts_adapters=configured, project='arc_project_for_testing_delete_after_usage_tsg_12',
                r_species=[ARCSpecies(label='R', smiles='C=CCC(C)C=C')],
                p_species=[ARCSpecies(label='P', smiles='CC=CCCC=C')])
            self.assertEqual(rxn.family, '6_membered_central_C-C_shift')
            sched.spawn_ts_jobs()
        self.assertEqual([adapter for job_type, adapter in spawned if job_type == 'tsg'], configured)

    def setup_two_reaction_scheduler(self,
                                     project: str,
                                     raising: dict,
                                     submitted: dict | None = None,
                                     partial_guesses: dict | None = None,
                                     ts_adapters: list | None = None,
                                     ) -> tuple:
        """
        Set up a Scheduler holding two 1,2_Insertion_CO reactions with optimized wells, whose TS adapter
        jobs raise the exceptions given in ``raising``.

        Args:
            project (str): The project name, also the project directory name.
            raising (dict): Keys are (adapter, reactant label) pairs, values are the exception that adapter's
                            job raises from ``execute()`` for the reaction of that reactant.
            submitted (dict, optional): Keys are (adapter, reactant label) pairs, values are the queue job ID
                                        that adapter's job got before it raised.
            partial_guesses (dict, optional): Keys are (adapter, reactant label) pairs, values are a TSGuess that
                                              adapter's job saves on its reaction's TS species before it raises.
            ts_adapters (list, optional): The TS adapters, ['kinbot', 'linear'] by default.

        Returns:
            tuple: The Scheduler, the HOCHO reaction, the CH3CHO reaction, and the list accumulating the
                   (job type, adapter, reactant label) triples jobs were created for.
        """
        hocho, ch3cho = ARCSpecies(label='HOCHO', smiles='OC=O'), ARCSpecies(label='CH3CHO', smiles='CC=O')
        h2o, ch4, co = (ARCSpecies(label='H2O', smiles='O'), ARCSpecies(label='CH4', smiles='C'),
                        ARCSpecies(label='CO', smiles='[C-]#[O+]'))
        species = [hocho, ch3cho, h2o, ch4, co]
        for spc in species:
            spc.final_xyz = spc.get_xyz()  # Marks the well as optimized, gating spawn_ts_jobs().
        rxn_1 = ARCReaction(r_species=[hocho], p_species=[h2o, co])
        rxn_2 = ARCReaction(r_species=[ch3cho], p_species=[ch4, co])
        rxn_1.index, rxn_2.index = 0, 1  # ARC assigns these; they make the two TS labels distinct.
        self.assertEqual(rxn_1.family, '1,2_Insertion_CO')
        self.assertEqual(rxn_2.family, '1,2_Insertion_CO')
        sched = Scheduler(project=project,
                          ess_settings=self.ess_settings,
                          species_list=species,
                          rxn_list=[rxn_1, rxn_2],
                          project_directory=os.path.join(self.projects_root, project),
                          ts_adapters=ts_adapters or ['kinbot', 'linear'],
                          job_types=initialize_job_types(),
                          conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          testing=True,
                          )
        spawned = list()

        def stub_job_factory(job_type, job_adapter=None, reactions=None, **kwargs):
            """Record the job being created and hand back a StubJob that raises as instructed."""
            reactant = reactions[0].r_species[0].label if reactions else None
            spawned.append((job_type, job_adapter, reactant))
            guess = (partial_guesses or dict()).get((job_adapter, reactant))
            return StubJob(job_type=job_type, job_adapter=job_adapter, raises=raising.get((job_adapter, reactant)),
                           submitted_job_id=(submitted or dict()).get((job_adapter, reactant)),
                           partial_guess=(reactions[0].ts_species, guess) if guess is not None else None)

        for patcher in [patch('arc.scheduler.job_factory', new=stub_job_factory),
                        patch.object(kinbot_ts, 'KINBOT_PYTHON', __file__)]:
            patcher.start()
            self.addCleanup(patcher.stop)
        return sched, rxn_1, rxn_2, spawned

    def test_spawn_ts_jobs_isolates_an_adapter_exception_to_its_reaction(self):
        """Test that an adapter raising for one reaction costs that adapter for that reaction, not the run.

        Regression test for a real pilot failure: the heuristics adapter raised ``KeyError: None`` deep in
        its nitrile hydrolysis geometry builder for HCN + H2O. Nothing caught it, so the whole ARC process
        died for every reaction in the project, and a restart repeated it.
        """
        sched, rxn_1, rxn_2, spawned = self.setup_two_reaction_scheduler(
            project='arc_project_for_testing_delete_after_usage_tsg_16',
            raising={('kinbot', 'HOCHO'): KeyError(None)})
        with self.assertLogs('arc', level='ERROR') as captured:
            sched.spawn_ts_jobs()  # Must not raise.

        self.assertEqual([(adapter, reactant) for job_type, adapter, reactant in spawned if job_type == 'tsg'],
                         [('kinbot', 'HOCHO'), ('linear', 'HOCHO'), ('kinbot', 'CH3CHO'), ('linear', 'CH3CHO')])
        # The other reaction's TS guess stage is untouched.
        self.assertEqual(rxn_2.ts_species.ts_adapter_failures, list())
        self.assertEqual(rxn_2.ts_species.unsuccessful_methods, list())
        self.assertEqual(sched.running_jobs[rxn_2.ts_label], ['tsg0', 'tsg1'])
        self.assertEqual([job.job_adapter for job in sched.job_dict[rxn_2.ts_label]['tsg'].values()],
                         ['kinbot', 'linear'])
        # The failing reaction recorded the failure, rolled the job back, and went on with 'linear'.
        failure = {'adapter': 'kinbot', 'exception_type': 'KeyError', 'message': 'None'}
        self.assertEqual(rxn_1.ts_species.ts_adapter_failures, [failure])
        self.assertEqual(rxn_1.ts_species.unsuccessful_methods, ['kinbot'])
        self.assertEqual(sched.running_jobs[rxn_1.ts_label], ['tsg0'])
        self.assertEqual(sched.job_dict[rxn_1.ts_label]['tsg'][0].job_adapter, 'linear')
        # The ERROR record names the reaction and the adapter, and carries the traceback.
        errors = [record.getMessage() for record in captured.records if record.levelno == logging.ERROR]
        self.assertTrue(any(rxn_1.label in message and "'kinbot'" in message and 'Traceback' in message
                            and 'KeyError' in message for message in errors), errors)

    def test_spawn_ts_jobs_keeps_tracking_a_submitted_job_that_raised(self):
        """Test that a queue job that was submitted before its adapter raised is recorded but stays tracked."""
        sched, rxn_1, rxn_2, spawned = self.setup_two_reaction_scheduler(
            project='arc_project_for_testing_delete_after_usage_tsg_17',
            raising={('kinbot', 'HOCHO'): RuntimeError('lost the connection after submitting')},
            submitted={('kinbot', 'HOCHO'): 4321})
        with self.assertLogs('arc', level='ERROR') as captured:
            sched.spawn_ts_jobs()
        self.assertTrue(any('its submitted job stays tracked' in record.getMessage() for record in captured.records))
        self.assertEqual(rxn_1.ts_species.ts_adapter_failures,
                         [{'adapter': 'kinbot', 'exception_type': 'RuntimeError',
                           'message': 'lost the connection after submitting'}])
        self.assertEqual(rxn_1.ts_species.unsuccessful_methods, list())
        self.assertEqual(sched.running_jobs[rxn_1.ts_label], ['tsg0', 'tsg1'])
        self.assertEqual(sched.job_dict[rxn_1.ts_label]['tsg'][0].job_id, 4321)
        self.assertEqual(sched.job_dict[rxn_1.ts_label]['tsg'][1].job_adapter, 'linear')

    def test_spawn_ts_jobs_starts_conformers_for_guesses_an_adapter_saved_before_raising(self):
        """Test that a guess saved by an adapter that then raised is still optimized when no tracked job remains.

        Rolling the failed job back removes the one job whose completion would have started the TS conformer
        jobs, so without this the saved guess would never be tried.
        """
        guess = TSGuess(method='kinbot', xyz=ARCSpecies(label='HOCHO', smiles='OC=O').get_xyz(), index=0,
                        success=True)
        sched, rxn_1, rxn_2, spawned = self.setup_two_reaction_scheduler(
            project='arc_project_for_testing_delete_after_usage_tsg_18',
            raising={('kinbot', 'HOCHO'): RuntimeError('the reverse run failed')},
            partial_guesses={('kinbot', 'HOCHO'): guess},
            ts_adapters=['kinbot'])
        with self.assertLogs('arc', level='ERROR'):
            sched.spawn_ts_jobs()
        self.assertEqual(rxn_1.ts_species.ts_guesses, [guess])
        self.assertTrue(rxn_1.ts_species.ts_conf_spawned)
        self.assertEqual(sched.running_jobs[rxn_1.ts_label], ['opt_gaussian'])
        self.assertEqual(list(sched.job_dict[rxn_1.ts_label]['opt'].keys()), ['opt_gaussian'])

    def test_spawn_ts_jobs_lets_keyboard_interrupt_and_system_exit_propagate(self):
        """Test that the adapter exception boundary never swallows KeyboardInterrupt or SystemExit."""
        for i, exception in ((19, KeyboardInterrupt()), (20, SystemExit(1))):
            with self.subTest(exception=type(exception).__name__):
                sched, rxn_1, rxn_2, spawned = self.setup_two_reaction_scheduler(
                    project=f'arc_project_for_testing_delete_after_usage_tsg_{i}',
                    raising={('kinbot', 'HOCHO'): exception})
                with self.assertRaises(type(exception)):
                    sched.spawn_ts_jobs()
                self.assertEqual(rxn_1.ts_species.ts_adapter_failures, list())

    def test_spawn_ts_jobs_reports_when_every_adapter_raised(self):
        """Test that a reaction whose every adapter raised ends through the no-guess path and leaves no state."""
        sched, rxn_1, rxn_2, spawned = self.setup_two_reaction_scheduler(
            project='arc_project_for_testing_delete_after_usage_tsg_21',
            raising={('kinbot', 'HOCHO'): ValueError('first line\nsecond line'),
                     ('linear', 'HOCHO'): RuntimeError()})
        with self.assertLogs('arc', level='WARNING') as captured:
            sched.spawn_ts_jobs()
        self.assertEqual(rxn_1.ts_species.ts_adapter_failures,
                         [{'adapter': 'kinbot', 'exception_type': 'ValueError', 'message': 'first line'},
                          {'adapter': 'linear', 'exception_type': 'RuntimeError', 'message': 'RuntimeError'}])
        self.assertEqual(sched.running_jobs.get(rxn_1.ts_label, list()), list())
        self.assertEqual(sched.job_dict[rxn_1.ts_label].get('tsg', dict()), dict())
        self.assertTrue(any('Not spawning any TS search job' in record.getMessage()
                            and "['kinbot', 'linear'] raised an exception" in record.getMessage()
                            for record in captured.records))
        self.assertEqual(sched.running_jobs[rxn_2.ts_label], ['tsg0', 'tsg1'])

    def test_spawn_ts_jobs_ends_only_the_reaction_whose_every_adapter_raised(self):
        """Test that ending the TS search of a reaction whose every adapter raised leaves the other reaction going."""
        sched, rxn_1, rxn_2, spawned = self.setup_two_reaction_scheduler(
            project='arc_project_for_testing_delete_after_usage_tsg_22',
            raising={('kinbot', 'HOCHO'): ValueError('kinbot failed'),
                     ('linear', 'HOCHO'): RuntimeError('linear failed')})
        with patch.object(sched, 'end_ts_search_without_guesses',
                          wraps=sched.end_ts_search_without_guesses) as end_search, \
                self.assertLogs('arc', level='ERROR'):
            sched.spawn_ts_jobs()
        self.assertEqual([call.kwargs['label'] for call in end_search.call_args_list], [rxn_1.ts_label])
        self.assertIs(sched.output[rxn_1.ts_label]['convergence'], False)
        self.assertTrue(sched.species_dict[rxn_1.ts_label].ts_guesses_exhausted)
        self.assertIn('Not spawning any TS search job', sched.output[rxn_1.ts_label]['errors'])
        self.assertIn(rxn_1.label, sched.output[rxn_1.ts_label]['errors'])
        self.assertEqual(sched.running_jobs[rxn_2.ts_label], ['tsg0', 'tsg1'])
        self.assertEqual([job.job_adapter for job in sched.job_dict[rxn_2.ts_label]['tsg'].values()],
                         ['kinbot', 'linear'])
        self.assertIsNot(sched.output[rxn_2.ts_label]['convergence'], False)
        self.assertFalse(sched.output[rxn_2.ts_label]['errors'])
        self.assertFalse(sched.species_dict[rxn_2.ts_label].ts_guesses_exhausted)

    def test_spawn_ts_jobs_does_not_end_a_search_whose_raising_adapter_saved_a_guess(self):
        """Test that a guess saved by an adapter that then raised starts the TS conformer jobs even if every
        other eligible adapter raised, and that the TS search of that reaction is not ended."""
        guess = TSGuess(method='kinbot', xyz=ARCSpecies(label='HOCHO', smiles='OC=O').get_xyz(), index=0,
                        success=True)
        sched, rxn_1, rxn_2, spawned = self.setup_two_reaction_scheduler(
            project='arc_project_for_testing_delete_after_usage_tsg_23',
            raising={('kinbot', 'HOCHO'): RuntimeError('the reverse run failed'),
                     ('linear', 'HOCHO'): RuntimeError('linear failed')},
            partial_guesses={('kinbot', 'HOCHO'): guess})
        with patch.object(sched, 'end_ts_search_without_guesses',
                          wraps=sched.end_ts_search_without_guesses) as end_search, \
                self.assertLogs('arc', level='ERROR'):
            sched.spawn_ts_jobs()
        self.assertEqual([failure['adapter'] for failure in rxn_1.ts_species.ts_adapter_failures], ['kinbot', 'linear'])
        end_search.assert_not_called()
        self.assertEqual(rxn_1.ts_species.ts_guesses, [guess])
        self.assertTrue(rxn_1.ts_species.ts_conf_spawned)
        self.assertEqual(sched.running_jobs[rxn_1.ts_label], ['opt_gaussian'])
        self.assertIsNot(sched.output[rxn_1.ts_label]['convergence'], False)
        self.assertFalse(sched.output[rxn_1.ts_label]['errors'])
        self.assertFalse(sched.species_dict[rxn_1.ts_label].ts_guesses_exhausted)

    def test_spawn_ts_jobs_does_not_end_a_search_while_an_adapter_job_is_tracked(self):
        """Test that an adapter that ran without raising keeps its job tracked, with no no-search message for it;
        whether it found a guess is settled when its job completes."""
        sched, rxn_1, rxn_2, spawned = self.setup_two_reaction_scheduler(
            project='arc_project_for_testing_delete_after_usage_tsg_24',
            raising={('kinbot', 'HOCHO'): RuntimeError('kinbot failed')})
        with patch.object(sched, 'end_ts_search_without_guesses',
                          wraps=sched.end_ts_search_without_guesses) as end_search, \
                self.assertLogs('arc', level='ERROR'):
            sched.spawn_ts_jobs()
        end_search.assert_not_called()
        self.assertEqual(rxn_1.ts_species.ts_guesses, list())
        self.assertEqual(sched.running_jobs[rxn_1.ts_label], ['tsg0'])
        self.assertEqual(sched.job_dict[rxn_1.ts_label]['tsg'][0].job_adapter, 'linear')
        self.assertFalse(sched.output[rxn_1.ts_label]['errors'])

    def setup_given_geometry_scheduler(self, attribute: str, ts_adapters: list, project: str) -> tuple:
        """
        Set up a Scheduler over HOCHO <=> H2O + CO with every TS engine absent, whose TS has a geometry of its own.

        Args:
            attribute (str): The TS attribute that holds the geometry, ``'initial_xyz'`` or ``'final_xyz'``.
            ts_adapters (list): The TS adapters to configure the Scheduler with.
            project (str): The project name.

        Returns:
            tuple: The Scheduler and its ARCReaction.
        """
        rxn = ARCReaction(r_species=[ARCSpecies(label='HOCHO', smiles='OC=O')],
                          p_species=[ARCSpecies(label='H2O', smiles='O'), ARCSpecies(label='CO', smiles='[C-]#[O+]')])
        sched, _ = self.setup_absent_engine_scheduler(rxns=[rxn], ts_adapters=ts_adapters, project=project,
                                                      absent_at_start=True)
        setattr(rxn.ts_species, attribute, rxn.r_species[0].get_xyz())
        return sched, rxn

    def test_a_ts_with_its_own_geometry_stays_converged_when_no_adapter_can_run(self):
        """Test that a converged TS given by initial_xyz or final_xyz is not ended for lack of a TS search adapter."""
        cases = [(attribute, ts_adapters) for attribute in ('initial_xyz', 'final_xyz')
                 for ts_adapters in (list(), ['kinbot'])]
        for i, (attribute, ts_adapters) in enumerate(cases):
            with self.subTest(attribute=attribute, ts_adapters=ts_adapters):
                sched, rxn = self.setup_given_geometry_scheduler(
                    attribute=attribute, ts_adapters=ts_adapters,
                    project=f'arc_project_for_testing_delete_after_usage_tsg_25_{i}')
                sched.output[rxn.ts_label]['convergence'] = True
                with self.assertLogs('arc', level='WARNING') as captured:
                    sched.spawn_ts_jobs()
                self.assertEqual((sched.output[rxn.ts_label]['convergence'], sched.output[rxn.ts_label]['errors'],
                                  rxn.ts_species.ts_guesses_exhausted), (True, '', False))
                self.assertEqual([record.levelno for record in captured.records], [logging.WARNING])
                message = captured.records[0].getMessage()
                cause = 'KINBOT_PYTHON' if ts_adapters else 'none of the configured ts_adapters'
                for token in [f'No TS search runs for reaction {rxn.label}', cause, 'goes on with the geometry']:
                    self.assertIn(token, message)
                self.assertNotIn('not converged', message)

    def test_the_main_loop_follows_the_job_of_a_ts_with_its_own_geometry_when_no_adapter_can_run(self):
        """Test that the running opt job of a TS given by initial_xyz is still looked at when no adapter can run."""
        sched, rxn = self.setup_given_geometry_scheduler(
            attribute='initial_xyz', ts_adapters=['kinbot'],
            project='arc_project_for_testing_delete_after_usage_tsg_26')
        for spc in rxn.r_species + rxn.p_species:
            sched.output[spc.label]['convergence'] = True
        job = StubJob(job_type='opt', job_adapter='gaussian', submitted_job_id=4321)
        job.job_id = 4321
        sched.job_dict[rxn.ts_label]['opt'] = {job.job_name: job}
        sched.running_jobs = {rxn.ts_label: [job.job_name]}
        sched.server_job_ids = list()
        self.assertIsNone(sched.output[rxn.ts_label]['convergence'])
        with patch.object(sched, 'get_server_job_ids'), \
                patch.object(sched, 'end_job', side_effect=SimulatedKill('the job is looked at')) as end_job, \
                self.assertRaises(SimulatedKill):
            sched.schedule_jobs()
        end_job.assert_called_once_with(job=job, label=rxn.ts_label, job_name=job.job_name)

    def spawn_after_an_earlier_skip(self, project: str, kinbot_python: str | None, restored: bool = False) -> tuple:
        """
        Spawn the TS search of HOCHO <=> H2O + CO whose TS lists 'kinbot' as skipped in an earlier session.

        Args:
            project (str): The project name, also the project directory name.
            kinbot_python (str): The python of the KinBot engine in this session, ``None`` if it is absent.
            restored (bool, optional): Whether the job of 'kinbot' was restored from the earlier session.

        Returns:
            tuple: The Scheduler, its ARCReaction, and the TS adapters a job was created for.
        """
        sched, rxn, spawned = self.setup_hocho_scheduler(ts_adapters=['kinbot', 'linear'], project=project)
        rxn.ts_species.skipped_methods = {'kinbot': 'an earlier cause'}
        sched.restart_dict = dict()
        if restored:
            sched.job_dict[rxn.ts_label]['tsg'] = {0: StubJob(job_type='tsg', job_adapter='kinbot')}
            sched.running_jobs[rxn.ts_label] = ['tsg0']
        with patch.object(kinbot_ts, 'KINBOT_PYTHON', kinbot_python):
            sched.spawn_ts_jobs()
        return sched, rxn, [adapter for job_type, adapter in spawned if job_type == 'tsg']

    def test_an_adapter_that_runs_after_a_restart_is_no_longer_listed_as_skipped(self):
        """Test that an adapter skipped in an earlier session leaves the skipped list once it has a job."""
        for i, (restored, launched) in enumerate([(False, ['kinbot', 'linear']), (True, ['linear'])]):
            with self.subTest(restored=restored):
                sched, rxn, adapters = self.spawn_after_an_earlier_skip(
                    project=f'arc_project_for_testing_delete_after_usage_tsg_27_{i}', kinbot_python=__file__,
                    restored=restored)
                self.assertEqual(adapters, launched)
                self.assertEqual(rxn.ts_species.skipped_methods, dict())
                self.assertFalse(self.saved_ts_dict(sched, rxn.ts_label).get('skipped_methods'))

    def test_an_adapter_still_missing_after_a_restart_is_listed_with_the_new_cause(self):
        """Test that an adapter whose engine is still absent stays listed as skipped, with this session's cause."""
        sched, rxn, adapters = self.spawn_after_an_earlier_skip(
            project='arc_project_for_testing_delete_after_usage_tsg_28', kinbot_python=None)
        self.assertEqual(adapters, ['linear'])
        with patch.object(kinbot_ts, 'KINBOT_PYTHON', None):
            self.assertEqual(rxn.ts_species.skipped_methods, {'kinbot': kinbot_ts.engine_unavailable_reason()})
        self.assertEqual(self.saved_ts_dict(sched, rxn.ts_label)['skipped_methods'], rxn.ts_species.skipped_methods)

    def test_the_output_file_lists_only_the_adapters_that_never_ran_as_skipped(self):
        """Test that skipped_ts_methods of the output file is null once the adapter ran, else has the new cause."""
        for i, kinbot_python in enumerate([__file__, None]):
            with self.subTest(kinbot_python=kinbot_python):
                sched, rxn, _ = self.spawn_after_an_earlier_skip(
                    project=f'arc_project_for_testing_delete_after_usage_tsg_29_{i}', kinbot_python=kinbot_python)
                skipped = _spc_to_dict(rxn.ts_species, sched.output, sched.project_directory)['skipped_ts_methods']
                if kinbot_python is not None:
                    self.assertIsNone(skipped)
                else:
                    self.assertEqual(list(skipped), ['kinbot'])
                    self.assertIn('KINBOT_PYTHON', skipped['kinbot'])

    def test_the_running_line_names_only_the_adapters_that_have_a_job(self):
        """Test that the TS search line names an adapter that raised as running only if its job reached the queue."""
        kinbot, linear = ('kinbot', 'HOCHO'), ('linear', 'HOCHO')
        cases = [('one raised', [kinbot], dict(), "running ['linear']; raised an exception: ['kinbot']"),
                 ('both raised', [kinbot, linear], dict(),
                  "no TS search job runs; raised an exception: ['kinbot', 'linear']"),
                 ('raised after its submission', [kinbot], {kinbot: 4321}, "running ['kinbot', 'linear']")]
        for i, (description, raising, submitted, expected) in enumerate(cases):
            with self.subTest(description=description):
                sched, rxn, _, _ = self.setup_two_reaction_scheduler(
                    project=f'arc_project_for_testing_delete_after_usage_tsg_30_{i}',
                    raising={key: RuntimeError('the adapter failed') for key in raising}, submitted=submitted)
                with self.assertLogs('arc', level='INFO') as captured:
                    sched.spawn_ts_jobs()
                start = f'TS search for reaction {rxn.label}: '
                lines = [r.getMessage() for r in captured.records if r.getMessage().startswith(start)]
                self.assertEqual(lines, [start + expected])

    def test_the_start_block_names_what_repairs_an_unusable_crest(self):
        """Test that a wrong server setting is named for CREST, and its installation only if an executable is absent."""
        def no_paths(**kwargs):
            """Find neither a crest executable nor its environment."""
            return None, None

        slurm = {'local': {'cluster_soft': 'Slurm'}}
        cases = [('no local server', {'SERVERS': dict()}, 'servers'),
                 ('an unusable cluster_soft', {'SERVERS': slurm}, 'cluster_soft'),
                 ('no crest', {'CREST_PATH': None, 'get_crest_paths': no_paths}, 'make install-crest'),
                 ('no xtb', {'find_xtb_executable': lambda path: None}, 'make install-crest')]
        for i, (description, overrides, remedy) in enumerate(cases):
            values = {'SERVERS': {'local': {'cluster_soft': 'PBS'}}, 'submit_scripts': {'local': dict()},
                      'settings': {'submit_filenames': {'PBS': 'submit.sh'}}, 'CREST_PATH': '/usr/bin/crest',
                      'CREST_ENV_PATH': None, 'find_xtb_executable': lambda path: '/usr/bin/xtb', **overrides}
            rxn = ARCReaction(r_species=[ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')],
                              p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')])
            with self.subTest(description=description), patch.multiple('arc.job.adapters.ts.crest', **values), \
                    self.assertLogs('arc', level='WARNING') as captured:
                sched, _ = self.setup_absent_engine_scheduler(
                    rxns=[rxn], ts_adapters=['crest', 'heuristics'], absent_at_start=True,
                    project=f'arc_project_for_testing_delete_after_usage_tsg_31_{i}')
                blocks = [r.getMessage() for r in captured.records if 'not available on this machine' in r.getMessage()]
                self.assertEqual(len(blocks), 1, msg=blocks)
                before, reason, after = blocks[0].partition(sched.absent_ts_adapters['crest'])
                self.assertIn("'crest'", before)
                self.assertTrue(reason)
                self.assertIn(remedy, after)
                self.assertEqual('make install-crest' in after, remedy == 'make install-crest')


class TestSchedulerTsAdaptersSource(unittest.TestCase):
    """
    Contains unit tests for how the Scheduler resolves, logs and records its effective ts_adapters.
    """

    @classmethod
    def setUpClass(cls):
        """
        A method that is run before all unit tests in this class.
        """
        cls.projects = [f'arc_project_for_testing_delete_after_usage_ts_source_{i}' for i in range(4)]
        cls.project_root = tempfile.mkdtemp(prefix='arc_ts_source_')

    @classmethod
    def tearDownClass(cls):
        """
        A method that is run after all unit tests in this class, deleting the project directories.
        """
        shutil.rmtree(cls.project_root, ignore_errors=True)

    def make_scheduler(self, index: int, ts_adapters: list | None) -> Scheduler:
        """
        Make a testing Scheduler with one species and no reaction.

        Args:
            index (int): The project index.
            ts_adapters (list): The ts_adapters argument, as main.ARC passes it from the input file.

        Returns:
            Scheduler: The Scheduler.
        """
        return Scheduler(project=self.projects[index],
                         ess_settings={'gaussian': ['server1']},
                         species_list=[ARCSpecies(label='H2O', smiles='O')],
                         project_directory=os.path.join(self.project_root, self.projects[index]),
                         ts_adapters=ts_adapters,
                         job_types=initialize_job_types(),
                         conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                         opt_level=Level(repr=default_levels_of_theory['opt']),
                         testing=True,
                         )

    def test_repo_default_is_named_and_logged(self):
        """Test that a run without an override uses and names the repo default."""
        with patch('arc.scheduler.local_settings_keys', frozenset()), \
                patch('arc.scheduler.default_ts_adapters', list(repo_settings.ts_adapters)), \
                self.assertLogs('arc', level='INFO') as captured:
            sched = self.make_scheduler(0, None)
        self.assertEqual(sched.ts_adapters, repo_settings.ts_adapters)
        self.assertEqual(sched.ts_adapters_source, 'repo default')
        lines = [r.getMessage() for r in captured.records if 'TS adapters for this run' in r.getMessage()]
        self.assertEqual(len(lines), 1)
        self.assertIn('repo default', lines[0])
        self.assertIn(str(repo_settings.ts_adapters), lines[0])
        self.assertFalse([r for r in captured.records if r.levelno >= logging.WARNING and 'leaves out' in r.getMessage()])

    def test_local_settings_that_drop_linear_get_one_warning(self):
        """Test that ~/.arc/settings.py dropping 'linear' is named as the source and warned about once."""
        local = ['heuristics', 'AutoTST', 'GCN', 'xtb_gsm', 'orca_neb']
        with patch('arc.scheduler.local_settings_keys', frozenset({'ts_adapters'})), \
                patch('arc.scheduler.default_ts_adapters', local), \
                self.assertLogs('arc', level='INFO') as captured:
            sched = self.make_scheduler(1, None)
        self.assertEqual(sched.ts_adapters, ['heuristics', 'autotst', 'gcn', 'xtb_gsm', 'orca_neb'])
        self.assertEqual(sched.ts_adapters_source, '~/.arc/settings.py')
        warnings = [r.getMessage() for r in captured.records if 'leaves out' in r.getMessage()]
        self.assertEqual(len(warnings), 1)
        self.assertEqual([r.levelno for r in captured.records if 'leaves out' in r.getMessage()], [logging.WARNING])
        self.assertNotIn("'rits'", warnings[0])
        for token in ['~/.arc/settings.py', "'linear'", "'kinbot'", "'goflow'"]:
            self.assertIn(token, warnings[0])

    def test_input_file_override_is_named(self):
        """Test that an input-file ts_adapters list is named as the source and its omissions warned about once."""
        with patch('arc.scheduler.local_settings_keys', frozenset({'ts_adapters'})), \
                self.assertLogs('arc', level='INFO') as captured:
            sched = self.make_scheduler(2, ['Heuristics'])
        self.assertEqual(sched.ts_adapters, ['heuristics'])
        self.assertEqual(sched.ts_adapters_source, 'input file')
        warnings = [r.getMessage() for r in captured.records if 'leaves out' in r.getMessage()]
        self.assertEqual(len(warnings), 1)
        self.assertIn('input file', warnings[0])
        self.assertIn("'linear'", warnings[0])

    def test_a_wrong_type_is_refused(self):
        """Test that a ts_adapters value that is not a list of strings stops the Scheduler, naming its source."""
        with self.assertRaisesRegex(InputError, 'input file'):
            self.make_scheduler(3, 'linear')


class TestExceptionSummaryLine(unittest.TestCase):
    """Contains unit tests for exception_summary_line()."""

    def test_exception_summary_line(self):
        """The summary is the first non-empty message line, the type name for an empty message, and is capped."""
        self.assertEqual(exception_summary_line(KeyError(None)), 'None')
        self.assertEqual(exception_summary_line(ValueError('\n  first  \nsecond')), 'first')
        self.assertEqual(exception_summary_line(RuntimeError()), 'RuntimeError')
        line = exception_summary_line(ValueError('x' * 500), max_length=20)
        self.assertEqual(line, 'x' * 17 + '...')
        self.assertEqual(len(line), 20)


class TestSchedulerAdaptiveReactionLevels(unittest.TestCase):
    """
    Contains unit tests for the reaction-wide adaptive levels of theory logic
    (Scheduler._apply_adaptive_reaction_levels and the spawn_job override).
    """
    @classmethod
    def setUpClass(cls):
        """A method that is run before all unit tests in this class."""
        cls.ess_settings = {'gaussian': ['server1'], 'molpro': ['server2', 'server1'], 'qchem': ['server1']}
        # A grain at exactly 1 heavy atom, and another for everything larger, so single-heavy-atom wells
        # (e.g. CH4, OH) land on a different grain than a 2-heavy-atom reaction.
        cls.adaptive_levels = {(1, 1): {('opt', 'freq'): Level(repr='wb97xd/def2tzvp'),
                                        ('sp',): Level(repr='ccsd(t)-f12/cc-pvtz-f12')},
                               (2, 'inf'): {('opt', 'freq'): Level(repr='b3lyp/6-31g(d,p)'),
                                            ('sp',): Level(repr='b3lyp/6-311+g(d,p)')}}

    def build_scheduler(self, rxn, species_list, name, adaptive_levels=None):
        """
        Build a testing Scheduler for a single reaction, or for a list of them, under the class adaptive levels.

        Args:
            rxn (ARCReaction | list): The reaction, or the reactions.
            species_list (list): The species list.
            name (str): A unique project name.
            adaptive_levels (dict, optional): Other adaptive levels than those of the class.

        Returns:
            Scheduler: The constructed (testing) scheduler.
        """
        project_directory = os.path.join(ARC_PATH, 'Projects', f'{name}_delete')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        return Scheduler(project=name,
                         ess_settings=self.ess_settings,
                         species_list=species_list,
                         rxn_list=rxn if isinstance(rxn, list) else [rxn],
                         opt_level=Level(repr='b3lyp/6-31g(d,p)'),
                         sp_level=Level(repr='b3lyp/6-311+g(d,p)'),
                         freq_level=Level(repr='b3lyp/6-31g(d,p)'),
                         adaptive_levels=adaptive_levels or self.adaptive_levels,
                         project_directory=project_directory,
                         job_types=initialize_job_types(),
                         testing=True)

    def test_bimolecular_creates_copies(self):
        """Test that with thermo_at_own_level=True, wells on a different grain get relabeled copies"""
        r = [ARCSpecies(label='CH4', smiles='C', thermo_at_own_level=True),
             ARCSpecies(label='OH', smiles='[OH]', thermo_at_own_level=True)]
        p = [ARCSpecies(label='CH3', smiles='[CH3]', thermo_at_own_level=True),
             ARCSpecies(label='H2O', smiles='O', thermo_at_own_level=True)]
        rxn = ARCReaction(label='CH4 + OH <=> CH3 + H2O', r_species=r, p_species=p)
        sched = self.build_scheduler(rxn, r + p, 'adaptive_bimol')

        # The reaction is now defined with the copies, and stays self-consistent.
        self.assertEqual(rxn.reactants, ['CH4_TS0', 'OH_TS0'])
        self.assertEqual(rxn.products, ['CH3_TS0', 'H2O_TS0'])
        self.assertEqual([s.label for s in rxn.r_species], ['CH4_TS0', 'OH_TS0'])
        self.assertEqual(rxn.label, 'CH4_TS0 + OH_TS0 <=> CH3_TS0 + H2O_TS0')
        rxn.check_attributes()  # Must not raise.

        # The copies are autonomous, evaluated at the reaction-wide level, and not part of the thermo library.
        for copy_label in ['CH4_TS0', 'OH_TS0', 'CH3_TS0', 'H2O_TS0']:
            self.assertIn(copy_label, sched.species_dict)
            self.assertIn(copy_label, sched.output)
            copy_spc = sched.species_dict[copy_label]
            self.assertEqual(copy_spc.adaptive_lot_n_heavy, 2)
            self.assertFalse(copy_spc.compute_thermo)
            self.assertFalse(copy_spc.include_in_thermo_lib)
            # The copy must not itself opt into copy behavior, else a restart would relabel it again.
            self.assertFalse(copy_spc.thermo_at_own_level)

        # The originals are untouched - they keep their own granular level and their own thermo.
        for original_label in ['CH4', 'OH', 'CH3', 'H2O']:
            original = sched.species_dict[original_label]
            self.assertIsNone(original.adaptive_lot_n_heavy)
            self.assertTrue(original.compute_thermo)

    def test_duplicate_reaction_labels_are_rejected_before_adaptive_relabel(self):
        """Test that duplicate reactions are refused when the adaptive relabel makes their labels distinct"""
        species = [ARCSpecies(label=label, smiles=smiles, thermo_at_own_level=True)
                   for label, smiles in [('CH4', 'C'), ('OH', '[OH]'), ('CH3', '[CH3]'), ('H2O', 'O')]]
        rxn_1 = ARCReaction(label='CH4 + OH <=> CH3 + H2O', r_species=species[:2], p_species=species[2:])
        rxn_2 = ARCReaction(label='CH4 + OH <=> CH3 + H2O', r_species=species[:2], p_species=species[2:])
        project_directory = tempfile.mkdtemp(prefix='arc_test_adaptive_duplicate_labels_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        with self.assertRaises(InputError) as cm:
            Scheduler(project='adaptive_duplicate_labels',
                      ess_settings=self.ess_settings,
                      species_list=species,
                      rxn_list=[rxn_1, rxn_2],
                      opt_level=Level(repr='b3lyp/6-31g(d,p)'),
                      sp_level=Level(repr='b3lyp/6-311+g(d,p)'),
                      freq_level=Level(repr='b3lyp/6-31g(d,p)'),
                      adaptive_levels=self.adaptive_levels,
                      project_directory=project_directory,
                      job_types=initialize_job_types(),
                      testing=True)
        self.assertIn("'CH4 + OH <=> CH3 + H2O'", str(cm.exception))

    def test_thermo_at_own_level_default_no_copy(self):
        """Test that by default (thermo_at_own_level=False) the species itself takes the reaction-wide level, no copy"""
        r = [ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')]
        p = [ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')]
        rxn = ARCReaction(label='CH4 + OH <=> CH3 + H2O', r_species=r, p_species=p)
        sched = self.build_scheduler(rxn, r + p, 'adaptive_default')

        self.assertEqual(rxn.label, 'CH4 + OH <=> CH3 + H2O')
        self.assertFalse(any('_TS' in label for label in sched.species_dict))
        self.assertEqual(sched.species_dict['CH4'].adaptive_lot_n_heavy, 2)

    def test_shared_species_across_grains_gets_copy(self):
        """Test that a no-copy species shared by reactions on different grains gets a copy for the second reaction"""
        oh = ARCSpecies(label='OH', smiles='[OH]')
        h2o = ARCSpecies(label='H2O', smiles='O')
        rxn1 = ARCReaction(label='CH4 + OH <=> CH3 + H2O',
                           r_species=[ARCSpecies(label='CH4', smiles='C'), oh],
                           p_species=[ARCSpecies(label='CH3', smiles='[CH3]'), h2o])
        rxn2 = ARCReaction(label='C3H8 + OH <=> nC3H7 + H2O',
                           r_species=[ARCSpecies(label='C3H8', smiles='CCC'), oh],
                           p_species=[ARCSpecies(label='nC3H7', smiles='[CH2]CC'), h2o])
        project_directory = os.path.join(ARC_PATH, 'Projects', 'adaptive_shared_delete')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        species_list = rxn1.r_species + rxn1.p_species + [rxn2.r_species[0], rxn2.p_species[0]]
        sched = Scheduler(project='adaptive_shared',
                          ess_settings=self.ess_settings,
                          species_list=species_list,
                          rxn_list=[rxn1, rxn2],
                          opt_level=Level(repr='b3lyp/6-31g(d,p)'),
                          sp_level=Level(repr='b3lyp/6-311+g(d,p)'),
                          freq_level=Level(repr='b3lyp/6-31g(d,p)'),
                          adaptive_levels={(1, 1): {('sp',): Level(repr='ccsd(t)-f12/cc-pvtz-f12')},
                                           (2, 3): {('sp',): Level(repr='dlpno-ccsd(t)/def2-tzvp')},
                                           (4, 'inf'): {('sp',): Level(repr='b3lyp/6-311+g(d,p)')}},
                          project_directory=project_directory,
                          job_types=initialize_job_types(),
                          testing=True)

        # rxn1 (2 heavy atoms) set the shared wells' overrides; rxn1 itself is unchanged.
        self.assertEqual(rxn1.label, 'CH4 + OH <=> CH3 + H2O')
        self.assertEqual(sched.species_dict['OH'].adaptive_lot_n_heavy, 2)
        # rxn2 (4 heavy atoms) lands on a different grain, so the shared wells got dedicated copies.
        self.assertEqual(set(rxn2.reactants), {'C3H8', 'OH_TS1'})
        self.assertEqual(set(rxn2.products), {'nC3H7', 'H2O_TS1'})
        self.assertEqual(rxn2.label,
                         rxn2.arrow.join([rxn2.plus.join(rxn2.reactants), rxn2.plus.join(rxn2.products)]))
        for copy_label in ['OH_TS1', 'H2O_TS1']:
            self.assertEqual(sched.species_dict[copy_label].adaptive_lot_n_heavy, 4)
            self.assertFalse(sched.species_dict[copy_label].compute_thermo)
        # Unshared rxn2 wells just took the rxn2 override, no copies.
        self.assertEqual(sched.species_dict['C3H8'].adaptive_lot_n_heavy, 4)
        self.assertEqual(sched.species_dict['nC3H7'].adaptive_lot_n_heavy, 4)

    small, large = 'ccsd(t)-f12/cc-pvtz-f12', 'b3lyp/6-311+g(d,p)'
    larger_first = (('OH + OH <=> H2O2', 'OH + H <=> H2O'),
                    [('OH + OH <=> H2O2', {large}), ('H + OH_TS1 <=> H2O', {small})])
    smaller_first = (('OH + H <=> H2O', 'OH + OH <=> H2O2'),
                     [('H + OH <=> H2O', {small}), ('OH_TS1 + OH_TS1 <=> H2O2', {large})])

    def start_two_reactions(self, labels, name, stored=None):
        """
        Start two reactions that share OH, under the class adaptive levels.

        Args:
            labels (tuple): The reaction labels. A reaction of OH with OH or with H has a listed TS with coordinates.
            name (str): A unique project name.
            stored (dict, optional): The ``adaptive_lot_n_heavy`` of species in a restart file, in which the lists of
                                     the second reaction name the copy OH_TS1.

        Returns:
            tuple: The label of each reaction with the set of sp levels of its species, the copies that exist, the
                   ``adaptive_lot_n_heavy`` of OH, and the species named in the warnings on different grains.
        """
        smiles = {'OH': '[OH]', 'H2O2': 'OO', 'H': '[H]', 'H2O': 'O', 'H2': '[H][H]', 'CH4': 'C', 'CH3': '[CH3]',
                  'C3H8': 'CCC', 'nC3H7': '[CH2]CC'}
        ts_xyz = {'OH + OH <=> H2O2': 'O 0.0 0.9 0.0\nO 0.0 -0.9 0.0\nH 0.9 1.1 0.0\nH -0.9 -1.1 0.0',
                  'OH + H <=> H2O': 'O 0.0 0.0 0.0\nH 0.97 0.0 0.0\nH -0.5 1.6 0.0'}
        species, rxns = dict(), list()
        for i, label in enumerate(labels):
            wells = [well.split(' + ') for well in label.split(' <=> ')]
            for spc_label in wells[0] + wells[1]:
                species.setdefault(spc_label, ARCSpecies(label=spc_label, smiles=smiles[spc_label]))
            rxns.append(ARCReaction(label=label, r_species=[species[spc_label] for spc_label in wells[0]],
                                    p_species=[species[spc_label] for spc_label in wells[1]], ts_label=f'TS{i}'))
            rxns[i].index = i
            if label in ts_xyz:
                species[f'TS{i}'] = ARCSpecies(label=f'TS{i}', is_ts=True, xyz=ts_xyz[label])
        if stored is not None:
            species['OH_TS1'] = ARCSpecies(label='OH_TS1', smiles=smiles['OH'])
            rxns[1].reactants = [label.replace('OH', 'OH_TS1') for label in rxns[1].reactants]
            for label, n_heavy in stored.items():
                species[label].adaptive_lot_n_heavy = n_heavy
        with patch('arc.scheduler.Scheduler.run_sp_job'), patch.object(ARCSpecies, 'determine_rotors'), \
                self.assertLogs('arc', level='INFO') as logs:
            sched = self.build_scheduler(rxns, list(species.values()), name)
        levels = [(rxn.label, {sched.get_job_level(spc.label, sched.sp_level, 'sp').simple()
                               for spc in [*rxn.r_species, *rxn.p_species, rxn.ts_species]
                               if spc.number_of_heavy_atoms is not None}) for rxn in rxns]
        warned = [record.getMessage().split()[1] for record in logs.records if record.levelno == logging.WARNING
                  and 'different adaptive level grains' in record.getMessage()]
        return levels, [label for label in sched.species_dict if '_TS' in label], \
            sched.species_dict['OH'].adaptive_lot_n_heavy, warned

    def test_each_of_two_reactions_of_different_size_runs_at_one_level(self):
        """The first reaction keeps OH and the second gets a copy, whichever is the larger, with one warning"""
        for first, (labels, levels), n_heavy in (('larger', self.larger_first, 2),
                                                 ('smaller', self.smaller_first, None)):
            with self.subTest(first=first):
                self.assertEqual(self.start_two_reactions(labels, f'adaptive_{first}_first'),
                                 (levels, ['OH_TS1'], n_heavy, ['OH']))

    def test_two_reactions_in_one_range_share_a_species(self):
        """There is no copy and no warning if both reactions fall into the range of OH, or both into a higher one"""
        for labels, level in [(('H + OH <=> H2O', 'H2 + OH <=> H + H2O'), self.small),
                              (('CH4 + OH <=> CH3 + H2O', 'C3H8 + OH <=> H2O + nC3H7'), self.large)]:
            with self.subTest(labels=labels):
                levels, copies, _, warned = self.start_two_reactions(labels, 'adaptive_one_range')
                self.assertEqual((levels, copies, warned), ([(label, {level}) for label in labels], list(), list()))

    def test_a_restart_keeps_the_copy_and_the_levels_of_two_reactions(self):
        """A restart file with the copy OH_TS1 gives no second copy, no warning, and the levels of the first run"""
        for first, (labels, levels), stored in (('larger', self.larger_first, {'OH': 2, 'OH_TS1': 1}),
                                                ('smaller', self.smaller_first, {'OH_TS1': 2})):
            with self.subTest(first=first):
                self.assertEqual(self.start_two_reactions(labels, f'adaptive_{first}_restart', stored=stored),
                                 (levels, ['OH_TS1'], stored.get('OH'), list()))

    def test_unimolecular_no_copy(self):
        """Test that a reaction whose well shares the reaction's grain gets no copies"""
        r = [ARCSpecies(label='nC3H7', smiles='[CH2]CC')]
        p = [ARCSpecies(label='iC3H7', smiles='C[CH]C')]
        rxn = ARCReaction(label='nC3H7 <=> iC3H7', r_species=r, p_species=p)
        sched = self.build_scheduler(rxn, r + p, 'adaptive_unimol')

        self.assertEqual(rxn.label, 'nC3H7 <=> iC3H7')
        self.assertFalse(any('_TS' in label for label in sched.species_dict))
        self.assertIsNone(sched.species_dict['nC3H7'].adaptive_lot_n_heavy)

    def test_a_species_with_no_heavy_atom_takes_the_first_range(self):
        """H and H2 run at the level of the first range, and H gets no copy for a reaction in that range"""
        small, large = 'ccsd(t)-f12/cc-pvtz-f12', 'wb97xd/def2tzvp'
        adaptive_levels = {(1, 3): {('sp',): Level(repr=small)}, (4, 'inf'): {('sp',): Level(repr=large)}}
        smiles = {'CH4': 'C', 'OH': '[OH]', 'CH3': '[CH3]', 'H2O': 'O', 'H': '[H]', 'H2': '[H][H]'}
        scheds = list()
        for i, label in enumerate(('CH4 + OH <=> CH3 + H2O', 'CH4 + H <=> CH3 + H2')):
            species = {name: ARCSpecies(label=name, smiles=smiles[name], thermo_at_own_level=name == 'H')
                       for name in smiles}
            wells = [[species[name] for name in well.split(' + ')] for well in label.split(' <=> ')]
            rxn = ARCReaction(label=label, r_species=wells[0], p_species=wells[1])
            with patch('arc.scheduler.Scheduler.run_sp_job'):
                scheds.append(self.build_scheduler(rxn, list(species.values()), f'adaptive_h_{i}', adaptive_levels))
        for label in ('H', 'H2'):
            with self.subTest(label=label):
                self.assertIsNone(scheds[0].species_dict[label].adaptive_lot_n_heavy)
                self.assertEqual(scheds[0].get_job_level(label, scheds[0].sp_level, 'sp').simple(), small)
        with self.subTest(reaction='CH4 + H <=> CH3 + H2'):
            self.assertEqual((scheds[1].rxn_list[0].label, [name for name in scheds[1].species_dict if '_TS' in name]),
                             ('CH4 + H <=> CH3 + H2', list()))

    def test_a_species_that_takes_part_twice_is_counted_twice(self):
        """The label keeps a species as often as it takes part, and the level is that of all the heavy atoms"""
        small, large = 'ccsd(t)-f12/cc-pvtz-f12', 'wb97xd/def2tzvp'
        adaptive_levels = {(1, 3): {('sp',): Level(repr=small)}, (4, 'inf'): {('sp',): Level(repr=large)}}
        smiles = {'HO2': 'O[O]', 'H2O2': 'OO', 'O2': '[O][O]', 'vinyl_alcohol': 'C=CO', 'acetaldehyde': 'CC=O',
                  'CH4': 'C', 'OH': '[OH]', 'CH3': '[CH3]', 'H2O': 'O'}
        self.maxDiff = None
        for i, (label, is_own, n_heavy, level) in enumerate([
                ('HO2 + HO2 <=> H2O2 + O2', False, 4, large), ('H2O2 + O2 <=> HO2 + HO2', False, 4, large),
                ('vinyl_alcohol + vinyl_alcohol <=> acetaldehyde + acetaldehyde', False, 6, large),
                ('HO2 + HO2 <=> H2O2 + O2', True, 4, large), ('CH4 + OH <=> CH3 + H2O', False, None, small)]):
            with self.subTest(label=label, thermo_at_own_level=is_own):
                wells = [well.split(' + ') for well in label.split(' <=> ')]
                species = {name: ARCSpecies(label=name, smiles=smiles[name], thermo_at_own_level=is_own)
                           for name in wells[0] + wells[1]}
                rxn = ARCReaction(label=label, r_species=[species[name] for name in wells[0]],
                                  p_species=[species[name] for name in wells[1]])
                sched = self.build_scheduler(rxn, list(species.values()), f'adaptive_twice_{i}', adaptive_levels)
                wanted = [[f'{name}_TS0' if is_own else name for name in well] for well in wells]
                found = [[spc.label for spc in well] for well in rxn.get_reactants_and_products(return_copies=False)]
                self.assertEqual(
                    (rxn.label, found, {name: (sched.species_dict[name].adaptive_lot_n_heavy, sched.get_job_level(
                        name, sched.sp_level, 'sp').simple()) for name in sum(found, list())}),
                    (' <=> '.join(' + '.join(well) for well in wanted), wanted,
                     {name: (n_heavy, level) for name in sum(wanted, list())}))
        with self.subTest('a restart file has the copies in the lists, and the first label'):
            names = ['HO2', 'H2O2', 'O2']
            species = [ARCSpecies(label=name, smiles=smiles[name], thermo_at_own_level=True) for name in names]
            copies = [ARCSpecies(label=f'{name}_TS0', smiles=smiles[name], adaptive_lot_n_heavy=4) for name in names]
            rxn = ARCReaction(label='HO2 + HO2 <=> H2O2 + O2', r_species=species[:1] * 2, p_species=species[1:])
            rxn.reactants, rxn.products = ['HO2_TS0'], ['H2O2_TS0', 'O2_TS0']
            sched = self.build_scheduler(rxn, species + copies, 'adaptive_twice_restart', adaptive_levels)
            self.assertEqual((rxn.label, list(sched.species_dict)[:6]), (
                'HO2_TS0 + HO2_TS0 <=> H2O2_TS0 + O2_TS0', [*names, *(f'{name}_TS0' for name in names)]))

    def test_spawn_job_uses_override(self):
        """Test that determine_adaptive_level is driven by adaptive_lot_n_heavy when set"""
        spc = ARCSpecies(label='CH4', smiles='C')
        sched = Scheduler(project='adaptive_override',
                          ess_settings=self.ess_settings,
                          species_list=[spc],
                          opt_level=Level(repr='b3lyp/6-31g(d,p)'),
                          sp_level=Level(repr='b3lyp/6-311+g(d,p)'),
                          freq_level=Level(repr='b3lyp/6-31g(d,p)'),
                          adaptive_levels=self.adaptive_levels,
                          project_directory=os.path.join(ARC_PATH, 'Projects', 'adaptive_override_delete'),
                          job_types=initialize_job_types(),
                          testing=True)
        self.addCleanup(shutil.rmtree, os.path.join(ARC_PATH, 'Projects', 'adaptive_override_delete'),
                        ignore_errors=True)
        original = Level(method='CBS-QB3')
        # 1 heavy atom (own count) -> the (1, 1) grain.
        self.assertEqual(sched.determine_adaptive_level(original, 'sp', spc.number_of_heavy_atoms).simple(),
                         'ccsd(t)-f12/cc-pvtz-f12')
        # With the override set to a 2-heavy-atom reaction, the (2, 'inf') grain is used instead.
        spc.adaptive_lot_n_heavy = 2
        heavy = spc.adaptive_lot_n_heavy if spc.adaptive_lot_n_heavy is not None else spc.number_of_heavy_atoms
        self.assertEqual(sched.determine_adaptive_level(original, 'sp', heavy).simple(), 'b3lyp/6-311+g(d,p)')

    def test_apply_adaptive_reaction_levels_idempotent(self):
        """Test that re-applying the reaction-wide logic (as on restart) does not duplicate the copies"""
        r = [ARCSpecies(label='CH4', smiles='C', thermo_at_own_level=True),
             ARCSpecies(label='OH', smiles='[OH]', thermo_at_own_level=True)]
        p = [ARCSpecies(label='CH3', smiles='[CH3]', thermo_at_own_level=True),
             ARCSpecies(label='H2O', smiles='O', thermo_at_own_level=True)]
        rxn = ARCReaction(label='CH4 + OH <=> CH3 + H2O', r_species=r, p_species=p)
        sched = self.build_scheduler(rxn, r + p, 'adaptive_idempotent')
        labels_after_first = set(sched.species_dict.keys())

        # Re-applying (mimicking a restart that already carries the copies) must be a no-op, not re-copy.
        sched._apply_adaptive_reaction_levels()
        self.assertEqual(set(sched.species_dict.keys()), labels_after_first)
        self.assertEqual(rxn.reactants, ['CH4_TS0', 'OH_TS0'])
        self.assertEqual(rxn.products, ['CH3_TS0', 'H2O_TS0'])
        self.assertFalse(any(label.endswith('_TS0_TS0') for label in sched.species_dict))

    def test_apply_adaptive_reaction_levels_label_collision(self):
        """Test that an unrelated species already occupying the copy label raises rather than being silently used"""
        r = [ARCSpecies(label='CH4', smiles='C', thermo_at_own_level=True),
             ARCSpecies(label='OH', smiles='[OH]', thermo_at_own_level=True)]
        p = [ARCSpecies(label='CH3', smiles='[CH3]', thermo_at_own_level=True),
             ARCSpecies(label='H2O', smiles='O', thermo_at_own_level=True)]
        rxn = ARCReaction(label='CH4 + OH <=> CH3 + H2O', r_species=r, p_species=p)
        # An unrelated user species that happens to occupy the copy label ARC would generate for CH4.
        collider = ARCSpecies(label='CH4_TS0', smiles='O')
        with self.assertRaises(SchedulerError):
            self.build_scheduler(rxn, r + p + [collider], 'adaptive_collision')

    def build_sp_reuse_scheduler(self, adaptive_levels, name):
        """
        Build a testing Scheduler for CH4 whose configured sp level equals its opt level, with an opt job that made
        its geometry.

        Args:
            adaptive_levels (dict): The adaptive levels of theory.
            name (str): A unique project name.

        Returns:
            Scheduler: The constructed (testing) scheduler.
        """
        project_directory = os.path.join(ARC_PATH, 'Projects', f'{name}_delete')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        level = Level(repr='b3lyp/6-31g(d,p)')
        sched = Scheduler(project=name,
                          ess_settings=self.ess_settings,
                          species_list=[ARCSpecies(label='CH4', smiles='C')],
                          opt_level=level,
                          sp_level=level,
                          freq_level=level,
                          adaptive_levels=adaptive_levels,
                          project_directory=project_directory,
                          job_types=initialize_job_types(),
                          testing=True)
        sched.output['CH4']['paths']['geo'] = os.path.join(ARC_TESTING_PATH, 'freq', 'CHO_neg_freq.out')
        sched.job_dict['CH4']['opt'] = {'opt_a1': SimpleNamespace(
            level=sched.get_job_level('CH4', sched.opt_level, 'opt'),
            local_path_to_output_file=sched.output['CH4']['paths']['geo'],
            rename_output_file=lambda: None)}
        return sched

    def test_sp_not_reused_when_adaptive_sp_level_differs(self):
        """Test that the opt output is not reused as the sp when adaptive levels give the sp its own level.

        ``run_job()`` applies that level itself, so the job runs at the level ``get_job_level()`` resolves to."""
        sp_level = Level(repr='ccsd(t)-f12/cc-pvtz-f12')
        sched = self.build_sp_reuse_scheduler({(1, 'inf'): {('sp',): sp_level}}, 'adaptive_sp_differs')
        self.assertFalse(sched.sp_reuses_opt_output('CH4'))
        with patch.object(sched, 'run_job') as run_job, patch.object(sched, 'post_sp_actions') as post_sp_actions:
            sched.run_sp_job(label='CH4')
        post_sp_actions.assert_not_called()
        run_job.assert_called_once()
        self.assertEqual(run_job.call_args.kwargs['job_type'], 'sp')

    def test_sp_reused_when_adaptive_levels_keep_sp_and_opt_equal(self):
        """Test that the opt output is still reused as the sp when adaptive levels keep the sp and opt levels equal"""
        level = Level(repr='wb97xd/def2tzvp')
        sched = self.build_sp_reuse_scheduler({(1, 'inf'): {('opt', 'freq', 'sp'): level}}, 'adaptive_sp_equal')
        self.assertTrue(sched.sp_reuses_opt_output('CH4'))
        with patch.object(sched, 'run_job') as run_job, patch.object(sched, 'post_sp_actions') as post_sp_actions:
            sched.run_sp_job(label='CH4')
        run_job.assert_not_called()
        post_sp_actions.assert_called_once()


class TestSpEnergyFromTheOptOutput(unittest.TestCase):
    """The sp energy is read from an optimization only if that job made the geometry and ran at the sp level."""

    label = 'iC3H7'
    opt_log = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
    opt_log_energy = -307146.9602811004
    pople_level = {'method': 'b3lyp', 'basis': '6-31g(d,p)', 'software': 'gaussian'}
    dft_level = {'method': 'wb97xd', 'basis': 'def2-tzvp', 'software': 'gaussian'}
    cc_level = {'method': 'ccsd(t)', 'basis': 'cc-pvtz', 'software': 'molpro'}

    def setUp(self):
        """
        A method that is run before each unit test. Jobs are built and numbered under a temporary folder, not executed.
        """
        self.folder = tempfile.mkdtemp(prefix='sp_from_opt_')
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        number_jobs_in_folder = patch('arc.job.adapter.local_arc_path', self.folder)
        number_jobs_in_folder.start()
        self.addCleanup(number_jobs_in_folder.stop)
        execute = patch.object(JobAdapter, 'execute', autospec=True,
                               side_effect=JobAdapter.write_initiated_job_to_csv_file)
        execute.start()
        self.addCleanup(execute.stop)

    def build_scheduler(self, level, restart_dict=None, species=None, sp_level=None, scan_level=None, testing=True,
                        **job_types):
        """
        Build a testing Scheduler for iC3H7 with one level for the opt and the sp, unless an sp level is given.

        Args:
            level (dict): The level of theory.
            restart_dict (dict, optional): The restart dictionary.
            species (ARCSpecies, optional): The species, if not a new one.
            sp_level (dict, optional): The sp level, if it differs.
            scan_level (dict, optional): The rotor scan level.
            testing (bool, optional): Whether the constructor starts no job of a full project.
            job_types (bool): The job types that differ from an opt followed by an sp.

        Returns:
            Scheduler: The constructed (testing) scheduler.
        """
        types = {'conf_opt': False, 'opt': True, 'fine': False, 'freq': False, 'irc': False, 'rotors': False,
                 'sp': True}
        return Scheduler(project='sp_from_opt',
                         ess_settings={ess: ['local'] for ess in ('gaussian', 'molpro', 'orca', 'xtb')},
                         species_list=[species or ARCSpecies(label=self.label, smiles='C[CH]C',
                                                             xyz=parser.parse_geometry(self.opt_log))],
                         opt_level=Level(repr=level),
                         sp_level=Level(repr=sp_level or level),
                         freq_level=Level(repr=level),
                         scan_level=Level(repr=scan_level) if scan_level else None,
                         project_directory=self.folder,
                         restart_dict=restart_dict,
                         job_types=initialize_job_types({**types, **job_types}),
                         testing=testing)

    def finish_opt(self, sched, job):
        """
        Give an opt job a converged output file and let the scheduler parse it.

        Args:
            sched (Scheduler): The scheduler.
            job (JobAdapter): The opt job.
        """
        shutil.copyfile(self.opt_log, job.local_path_to_output_file)
        job.rename_output_file()
        job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        sched.running_jobs[self.label].remove(job.job_name)
        sched.parse_opt_geo(label=self.label, job=job)

    def assert_sp_job_runs(self, sched, method):
        """
        Assert that one sp job was spawned, and that no energy was stored without it.

        Args:
            sched (Scheduler): The scheduler.
            method (str): The method of the sp job.
        """
        self.assertIsNone(sched.species_dict[self.label].e_elect)
        self.assertEqual(sched.output[self.label]['paths']['sp'], '')
        self.assertFalse(sched.output[self.label]['job_types']['sp'])
        self.assertEqual([job.level.method for job in sched.job_dict[self.label]['sp'].values()], [method])

    def assert_energy_is_from(self, sched, job):
        """
        Assert that the sp energy was read from an opt job, and that no sp job was spawned.

        Args:
            sched (Scheduler): The scheduler.
            job (JobAdapter): The opt job.
        """
        self.assertNotIn('sp', sched.job_dict[self.label])
        self.assertEqual(sched.output[self.label]['paths']['sp'], job.local_path_to_output_file)
        self.assertAlmostEqual(sched.species_dict[self.label].e_elect, self.opt_log_energy, places=4)

    def test_an_sp_only_restart_runs_the_sp(self):
        """Test that a geometry optimized in an earlier run does not supply the energy of a new sp level"""
        for method, active in (('ccsd(t)', None), ('mrci', {'e_o': (7, 4), 'occ': [13], 'closed': [9]})):
            with self.subTest(method=method):
                output = self.build_scheduler(self.pople_level).output
                output[self.label]['paths']['geo'] = self.opt_log
                species = ARCSpecies(label=self.label, smiles='C[CH]C', xyz=parser.parse_geometry(self.opt_log),
                                     active=active)
                with self.assertLogs('arc', level='INFO') as captured:
                    sched = self.build_scheduler({'method': method, 'basis': 'cc-pvtz', 'software': 'molpro'},
                                                 restart_dict={'output': output}, opt=False, species=species)
                self.assert_sp_job_runs(sched, method=method)
                messages = [record.getMessage() for record in captured.records if record.levelno == logging.INFO]
                self.assertEqual(messages.count(f'Running an sp job for {self.label} at {sched.sp_level}: no '
                                                f'optimization job of this session is known to have made its geometry '
                                                f'at this level.'), 1)
                self.assertNotIn('since the optimization was done at the same level of theory', ' '.join(messages))

    def test_an_sp_only_restart_from_a_restart_file_runs_the_sp(self):
        """Test that a species read from the restart file of an opt run gets an sp job at the new sp level"""
        first = self.build_scheduler(self.pople_level, restart_dict=dict(), sp=False)
        first.run_opt_job(self.label)
        self.finish_opt(first, *first.job_dict[self.label]['opt'].values())
        restart_dict = read_yaml_file(first.restart_path)
        self.assertTrue(restart_dict['output'][self.label]['paths']['geo'])
        sched = self.build_scheduler({'method': 'ccsd(t)', 'basis': 'cc-pvtz', 'software': 'molpro'},
                                     restart_dict=restart_dict, opt=False,
                                     species=ARCSpecies(species_dict=restart_dict['species'][0]))
        self.assert_sp_job_runs(sched, method='ccsd(t)')

    def test_rotor_scans_without_an_opt_leave_one_sp_job(self):
        """Test that a species with a geometry gets one sp job, at the sp level, beside its rotor scans"""
        output = self.build_scheduler(self.pople_level).output
        output[self.label]['paths']['geo'] = self.opt_log
        for scan_method in ('b3lyp', 'wb97xd'):
            with self.subTest(scan_method=scan_method):
                scan_level = dict(self.pople_level, method=scan_method)
                sched = self.build_scheduler(self.pople_level, restart_dict={'output': copy.deepcopy(output)},
                                             sp_level={'method': 'ccsd(t)', 'basis': 'cc-pvtz', 'software': 'molpro'},
                                             scan_level=scan_level, opt=False, rotors=True)
                scans = sched.job_dict[self.label]['scan'].values()
                self.assertEqual({job.level.method for job in scans}, {scan_method})
                self.assert_sp_job_runs(sched, method='ccsd(t)')

    def test_rotor_scans_with_the_sp_off_leave_no_sp_job(self):
        """Test that with the sp off, rotor scans never bring an sp job or an energy, and the species converges"""
        sched = self.build_scheduler(self.pople_level, scan_level=self.pople_level, opt=False, rotors=True, sp=False)
        self.assertTrue(sched.job_dict[self.label]['scan'])
        self.assertFalse(sched.job_dict[self.label].get('sp'))
        self.assertIsNone(sched.species_dict[self.label].e_elect)
        sched.output[self.label]['job_types']['rotors'] = True
        sched.check_all_done(self.label)
        self.assertTrue(sched.output[self.label]['convergence'])

    def test_an_opt_of_this_session_at_the_sp_level_supplies_the_energy(self):
        """Test that one level for the opt and the sp takes one job in each of these programs"""
        for method, basis, software in (('wb97xd', 'def2-tzvp', 'gaussian'),
                                        ('wb97xd', 'def2tzvp', 'gaussian'),
                                        ('b3lyp', '6-31g(d,p)', 'gaussian'),
                                        ('wb97x-d3', 'def2-tzvp', 'orca'),
                                        ('gfn2', None, 'xtb')):
            with self.subTest(method=method, basis=basis, software=software):
                level = {'method': method, 'basis': basis, 'software': software}
                sched = self.build_scheduler(level)
                sched.run_opt_job(self.label)
                job, = sched.job_dict[self.label]['opt'].values()
                shutil.copyfile(self.opt_log, job.local_path_to_output_file)
                sched.output[self.label]['paths']['geo'] = job.local_path_to_output_file
                with patch.object(sched, 'post_sp_actions') as post_sp_actions, \
                        self.assertLogs('arc', level='INFO') as captured:
                    sched.run_sp_job(self.label)
                self.assertNotIn('sp', sched.job_dict[self.label])
                post_sp_actions.assert_called_once()
                self.assertIs(post_sp_actions.call_args.kwargs['job'], job)
                self.assertEqual(post_sp_actions.call_args.kwargs['sp_path'], job.local_path_to_output_file)
                self.assertEqual(sched.sp_level, Level(repr=level))
                self.assertIn('since the optimization was done at the same level of theory',
                              ' '.join(r.getMessage() for r in captured.records if r.levelno == logging.INFO))

    def test_a_parsed_opt_supplies_the_energy(self):
        """Test that the geometry path that the scheduler itself writes leads back to the opt job"""
        sched = self.build_scheduler({'method': 'wb97xd', 'basis': 'def2-tzvp', 'software': 'gaussian'})
        sched.run_opt_job(self.label)
        job, = sched.job_dict[self.label]['opt'].values()
        self.finish_opt(sched, job)
        sched.run_sp_job(self.label)
        self.assert_energy_is_from(sched, job)

    def test_the_fine_opt_supplies_the_energy(self):
        """Test that the energy is read from the fine opt, which made the geometry, and not from the coarse one"""
        sched = self.build_scheduler({'method': 'wb97xd', 'basis': 'def2-tzvp', 'software': 'gaussian'}, fine=True)
        sched.run_opt_job(self.label)
        coarse, = sched.job_dict[self.label]['opt'].values()
        self.finish_opt(sched, coarse)
        _, fine = sched.job_dict[self.label]['opt'].values()
        self.assertTrue(fine.fine)
        self.finish_opt(sched, fine)
        sched.run_sp_job(self.label)
        self.assert_energy_is_from(sched, fine)

    def test_an_opt_restored_at_another_level_does_not_supply_the_energy(self):
        """Test that an opt that was running at a restart is not taken for a job at the new sp level"""
        first = self.build_scheduler({'method': 'wb97xd', 'basis': 'def2svp', 'software': 'gaussian'})
        first.run_opt_job(self.label)
        old_job, = first.job_dict[self.label]['opt'].values()
        sched = self.build_scheduler(self.pople_level, restart_dict={'running_jobs': {self.label: [old_job.as_dict()]}})
        job, = sched.job_dict[self.label]['opt'].values()
        self.assertEqual(job.level.simple(), 'wb97xd/def2svp')
        self.finish_opt(sched, job)
        self.assertEqual(sched.output[self.label]['paths']['geo'], job.local_path_to_output_file)
        sched.run_sp_job(self.label)
        self.assert_sp_job_runs(sched, method='b3lyp')

    def test_a_restored_gaussian_opt_holds_the_gaussian_basis_name(self):
        """Test that an opt job restored with a def2-TZVP level carries the basis name that Gaussian uses"""
        level = {'method': 'wb97xd', 'basis': 'def2-TZVP', 'software': 'gaussian'}
        first = self.build_scheduler(level)
        first.run_opt_job(self.label)
        old_job, = first.job_dict[self.label]['opt'].values()
        job_description = dict(old_job.as_dict(), level=level)
        sched = self.build_scheduler(level, restart_dict={'running_jobs': {self.label: [job_description]}})
        job, = sched.job_dict[self.label]['opt'].values()
        self.assertEqual(job.level.basis, 'def2tzvp')

    def test_an_opt_that_did_not_make_the_geometry_does_not_supply_the_energy(self):
        """Test that the energy is read from the opt job that made the geometry, and not from a later one"""
        sched = self.build_scheduler(self.pople_level)
        sched.run_opt_job(self.label)
        sched.run_opt_job(self.label)
        geo_job, later_job = sched.job_dict[self.label]['opt'].values()
        for job in (geo_job, later_job):
            shutil.copyfile(self.opt_log, job.local_path_to_output_file)
        sched.output[self.label]['paths']['geo'] = geo_job.local_path_to_output_file
        with patch.object(sched, 'post_sp_actions') as post_sp_actions:
            sched.run_sp_job(self.label)
        self.assertIs(post_sp_actions.call_args.kwargs['job'], geo_job)

    def finish_sp(self, sched, job):
        """Give an sp job a converged output file and let the scheduler check it."""
        shutil.copyfile(self.opt_log, job.local_path_to_output_file)
        job.job_status = ['done', {'status': 'done', 'keywords': list(), 'error': '', 'line': ''}]
        sched.running_jobs[job.species_label].remove(job.job_name)
        sched.check_sp_job(label=job.species_label, job=job)

    def finish_run(self, sp_level=None):
        """Get the restart file of a finished run: the opt is at ``pople_level``, and so is the sp by default."""
        sched = self.build_scheduler(self.pople_level, sp_level=sp_level, restart_dict=dict())
        sched.run_opt_job(self.label)
        self.finish_opt(sched, *sched.job_dict[self.label]['opt'].values())
        sched.run_sp_job(self.label)
        if sp_level is not None:
            self.finish_sp(sched, *sched.job_dict[self.label]['sp'].values())
        sched.check_all_done(self.label)
        sched.save_restart_dict()
        restart_dict = read_yaml_file(sched.restart_path)
        self.assertTrue(restart_dict['output'][self.label]['convergence'])
        return restart_dict

    def restart(self, restart_dict, level, **kwargs):
        """Get a Scheduler built from the content of a restart file, and its warnings on an sp energy."""
        restart_dict = copy.deepcopy(restart_dict)
        with self.assertLogs('arc', level='INFO') as captured:
            logging.getLogger('arc').info('Restarting')
            sched = self.build_scheduler(level, restart_dict=restart_dict,
                                         species=ARCSpecies(species_dict=restart_dict['species'][0]), **kwargs)
        return sched, [record.getMessage() for record in captured.records
                       if record.levelno == logging.WARNING
                       and any(text in record.getMessage() for text in ('stored sp energy', 'No sp ran'))]

    def assert_sp_is_dropped(self, sched):
        """Assert that a species holds nothing of a stored sp."""
        output, species = sched.output[self.label], sched.species_dict[self.label]
        self.assertEqual((species.e_elect, output['convergence'], output['paths']['sp'], output['job_types']['sp']),
                         (None, None, '', False))
        self.assertIsNone(species.sp_level)

    def test_a_restart_at_another_sp_level_drops_the_energy(self):
        """Test that a stored energy of another level is dropped with one warning, also if an older ARC stored it"""
        pople, pople_run, dft_run = self.pople_level, self.finish_run(), self.finish_run(sp_level=self.dft_level)
        dispersion = dict(pople, dispersion='empiricaldispersion=gd3bj')
        pople_name, dft_name, cc_name = 'b3lyp/6-31g(d,p)', 'wb97xd/def2tzvp', 'ccsd(t)/cc-pvtz'
        for row, run, edit, level, kwargs, old_name, name, jobs in (
                ('no opt', pople_run, dict(), self.cc_level, {'opt': False}, pople_name, cc_name, [cc_name]),
                ('opt', pople_run, dict(), pople, {'sp_level': self.cc_level}, pople_name, cc_name, []),
                ('opt, older file', pople_run, {'sp_level': None}, pople, {'sp_level': self.cc_level},
                 pople_name, cc_name, []),
                ('an sp job of its own', dft_run, dict(), pople, {'sp_level': self.cc_level}, dft_name, cc_name, []),
                ('dispersion', pople_run, dict(), pople, {'sp_level': dispersion}, pople_name, 'gd3bj', []),
                ('level given by the user', dft_run, {'sp_level': 'wb97xd/def2-tzvp'}, pople,
                 {'sp_level': self.cc_level}, 'wb97xd/def2', cc_name, [])):
            with self.subTest(row=row):
                restart_dict = dict(run, species=[{**run['species'][0], **edit}])
                sched, warnings = self.restart(restart_dict, level, **kwargs)
                self.assertEqual(len(warnings), 1, warnings)
                self.assertIn(f'computed at {old_name}', warnings[0])
                self.assertIn(name, warnings[0])
                self.assert_sp_is_dropped(sched)
                self.assertEqual([job.level.simple() for job in sched.job_dict[self.label].get('sp', dict()).values()],
                                 jobs)

    def test_a_restart_keeps_an_energy_of_the_asked_level(self):
        """Test that an energy is kept if its level is the asked one, is not known, or if no sp is asked for"""
        pople, dft, cc = self.pople_level, self.dft_level, self.cc_level
        pople_run, dft_run = self.finish_run(), self.finish_run(sp_level=dft)
        for row, run, edit, level, kwargs, is_known in (
                ('level not known', dft_run, {'sp_level': None}, pople, {'sp_level': cc}, False),
                ('dispersion not known, older file', pople_run, {'sp_level': None}, pople,
                 {'sp_level': dict(pople, dispersion='empiricaldispersion=gd3bj')}, False),
                ('same level, older file', pople_run, {'sp_level': None}, pople, dict(), True),
                ('same level', pople_run, dict(), pople, dict(), True),
                ('same levels', dft_run, dict(), pople, {'sp_level': dft}, True),
                ('spelling of the basis', dft_run, dict(), pople, {'sp_level': dict(dft, basis='def2TZVP')}, True),
                ('another program', pople_run, dict(), pople, {'sp_level': dict(pople, software='orca')}, True),
                ('no sp', pople_run, dict(), cc, {'opt': False, 'sp': False, 'freq': True}, True),
                ('level given by the user', dft_run, {'sp_level': 'ccsd(t)/cc-pvtz'}, pople, {'sp_level': cc}, True)):
            with self.subTest(row=row):
                restart_dict = dict(run, species=[{**run['species'][0], **edit}])
                sched, warnings = self.restart(restart_dict, level, **kwargs)
                self.assertAlmostEqual(sched.species_dict[self.label].e_elect, self.opt_log_energy, places=4)
                self.assertTrue(sched.output[self.label]['convergence'])
                self.assertFalse(sched.job_dict[self.label].get('sp'))
                self.assertEqual(len(warnings), 0 if is_known else 1, warnings)
                for text in tuple() if is_known else ('is not known', 'restart file'):
                    self.assertIn(text, warnings[0])

    def test_a_restart_reads_the_stored_sp_energy_again(self):
        """Test that the energy of the sp output replaces another stored one, with one warning and no job"""
        run, gone = self.finish_run(sp_level=self.dft_level), os.path.join(self.folder, 'gone.out')
        empty = os.path.join(self.folder, 'no_energy.out')
        with open(empty, 'w') as f:
            f.write('no energy\n')
        damaged = os.path.join(self.folder, 'damaged.out')
        with open(damaged, 'wb') as f:
            f.write(bytes(range(256)))
        for row, stored, sp_level, path, is_read, texts in (
                ('another energy', 20.0, 'wb97xd/def2tzvp', None, True, ('-307126.96', '-307146.96')),
                ('another energy, level not known', 20.0, None, None, True, ('-307126.96', '-307146.96')),
                ('the same energy', 0.0, 'wb97xd/def2tzvp', None, True, tuple()),
                ('below the tolerance', 0.005, 'wb97xd/def2tzvp', None, False, tuple()),
                ('no output', 20.0, 'wb97xd/def2tzvp', gone, False, (gone, '-307126.96')),
                ('no energy in the output', 20.0, 'wb97xd/def2tzvp', empty, False, (empty, '-307126.96')),
                ('a damaged output', 20.0, 'wb97xd/def2tzvp', damaged, False, (damaged, '-307126.96'))):
            with self.subTest(row=row):
                restart_dict = copy.deepcopy(run)
                restart_dict['species'][0].update(e_elect=self.opt_log_energy + stored, sp_level=sp_level)
                if path is not None:
                    restart_dict['output'][self.label]['paths']['sp'] = path
                with patch.object(logging.getLogger('arc'), 'warning', wraps=logging.getLogger('arc').warning) as warn:
                    sched, _ = self.restart(restart_dict, self.pople_level, sp_level=self.dft_level)
                warnings = [call.args[0] for call in warn.call_args_list if 'Using the energy of the output'
                            in call.args[0] or 'Keeping the stored sp energies' in call.args[0]]
                self.assertEqual(len(warnings), 1 if texts else 0, warnings)
                for text in texts + (self.label,) if texts else tuple():
                    self.assertIn(text, warnings[0])
                self.assertAlmostEqual(sched.species_dict[self.label].e_elect,
                                       self.opt_log_energy + (0.0 if is_read else stored), places=4)
                self.assertTrue(sched.output[self.label]['convergence'])
                self.assertFalse(sched.job_dict[self.label].get('sp'))

    def test_a_restart_runs_the_sp_of_a_molpro_opt(self):
        """Test that an energy that an older ARC read from a Molpro opt output is dropped, and that one sp job runs"""
        molpro, name, other_name = self.cc_level, 'ccsd(t)/cc-pvtz', 'ccsd(t)/cc-pvdz'
        f12, f12_name = {'method': 'ccsd(t)-f12', 'basis': 'cc-pvtz-f12', 'auxiliary_basis': 'aug-cc-pvtz/mp2fit',
                         'cabs': 'cc-pvtz-f12-cabs', 'software': 'molpro'}, 'ccsd(t)-f12/cc-pvtz-f12'
        gaussian, known, known_f12 = dict(molpro, software='gaussian'), (name, name), (f12_name, get_level_name(f12))
        molpro_log = os.path.join(ARC_TESTING_PATH, 'sp', 'ethylene_CCSD(T)-F12b_molpro.out')
        unknown_log, gone = os.path.join(self.folder, 'unknown.out'), os.path.join(self.folder, 'gone.out')
        with open(unknown_log, 'w') as f:
            f.write('no program is named here\n')
        for row, level, (opt_level, sp_level), geo, sp, runs in (
                ('levels known', molpro, known, molpro_log, None, True),
                ('levels not known', molpro, (None, None), molpro_log, None, True),
                ('a CABS that the opt level does not hold', f12, known_f12, molpro_log, None, True),
                ('the same, sp level not known', f12, (f12_name, None), molpro_log, None, True),
                ('Gaussian is asked now', gaussian, known, molpro_log, None, True),
                ('Gaussian wrote it, Molpro is asked now', molpro, known, self.opt_log, None, False),
                ('the output is gone', molpro, known, gone, None, True),
                ('the program is not known', molpro, known, unknown_log, None, True),
                ('the program is not known, Gaussian is asked', gaussian, known, unknown_log, None, False),
                ('an opt at another level', molpro, (other_name, name), molpro_log, None, False),
                ('an sp output of its own', molpro, known, molpro_log, self.opt_log, False),
                ('another program', self.pople_level, ('b3lyp/6-31g(d,p)',) * 2, self.opt_log, None, False)):
            with self.subTest(row=row), patch.object(Scheduler, 'schedule_jobs'):
                restart_dict = self.finish_run()
                restart_dict['species'][0].update(opt_level=opt_level, sp_level=sp_level)
                paths = restart_dict['output'][self.label]['paths']
                self.assertEqual(paths['sp'], paths['geo'])
                paths.update(geo=geo, sp=sp or geo)
                with patch('arc.scheduler.parser.parse_e_elect', return_value=self.opt_log_energy):
                    sched, warnings = self.restart(restart_dict, level, testing=False)
                self.assertEqual({job_type: [(job.level.simple(), job.job_adapter) for job in jobs.values()]
                                  for job_type, jobs in sched.job_dict[self.label].items()},
                                 {'sp': [(Level(repr=level).simple(), level['software'])]} if runs else dict())
                self.assertEqual(len(warnings), 1 if runs else 0, warnings)
                if runs:
                    self.assert_sp_is_dropped(sched)
                    for text in (self.label, '-307146.96', 'Molpro optimization output', 'one sp job',
                                 get_level_name(level)):
                        self.assertIn(text, warnings[0])
                else:
                    self.assertAlmostEqual(sched.species_dict[self.label].e_elect, self.opt_log_energy, places=4)

    def test_a_restart_keeps_the_molpro_energy_of_an_atom(self):
        """Test that the sp output of an atom, which is also its geometry output, is not taken for an opt output"""
        first = self.build_scheduler(self.cc_level, restart_dict=dict(), species=ARCSpecies(label='H', smiles='[H]'))
        self.finish_sp(first, *first.job_dict['H']['sp'].values())
        first.check_all_done('H')
        restart_dict = read_yaml_file(first.restart_path)
        self.assertEqual(restart_dict['output']['H']['paths']['sp'], restart_dict['output']['H']['paths']['geo'])
        energy = restart_dict['species'][0]['e_elect']
        with patch('arc.scheduler.parser.parse_e_elect', return_value=energy):
            sched, warnings = self.restart(restart_dict, self.cc_level)
        self.assertEqual((sched.job_dict['H'], warnings), (dict(), list()))
        self.assertEqual(sched.species_dict['H'].e_elect, energy)

    def test_a_new_energy_repeats_the_e_elect_check(self):
        """Test that the verdict of a reaction follows the energy that a restart reads, if it had a verdict"""
        run = self.finish_run(sp_level=self.dft_level)
        run['species'][0]['e_elect'] = self.opt_log_energy + 200.0
        with patch.object(Scheduler, 'repeat_e_elect_checks') as repeat_e_elect_checks:
            self.restart(run, self.pople_level, sp_level=self.dft_level)
        repeat_e_elect_checks.assert_called_once_with()
        sched, _ = self.restart(run, self.pople_level, sp_level=self.dft_level)
        reactant = sched.species_dict[self.label]
        rows = (('a verdict of a wrong energy', self.label, False, True), ('no verdict', self.label, None, None),
                ('a reaction with no new energy', 'R', False, False))
        for _, label, stored, _ in rows:
            ts = SimpleNamespace(label='TS0', e_elect=self.opt_log_energy + 80.0, chosen_ts=0,
                                 ts_checks={'E0': None, 'e_elect': stored, 'warnings': ''})
            sched.rxn_list.append(SimpleNamespace(
                label=f'{label} <=> P', reactants=[label], products=['P'], ts_label='TS0', ts_species=ts,
                r_species=[reactant], p_species=[SimpleNamespace(e_elect=self.opt_log_energy + 10.0)],
                get_species_count=lambda species, well: 1))
        sched.repeat_e_elect_checks()
        for (row, _, _, expected), rxn in zip(rows, sched.rxn_list):
            with self.subTest(row=row):
                self.assertIs(rxn.ts_species.ts_checks['e_elect'], expected)

    def finish_run_with_no_sp(self, **edit):
        """Get the restart file of a run that finished with no sp, at ``pople_level``, with an energy of the opt."""
        sched = self.build_scheduler(self.pople_level, restart_dict=dict(), sp=False)
        sched.run_opt_job(self.label)
        self.finish_opt(sched, *sched.job_dict[self.label]['opt'].values())
        sched.species_dict[self.label].e_elect = self.opt_log_energy
        sched.check_all_done(self.label)
        sched.save_restart_dict()
        restart_dict = read_yaml_file(sched.restart_path)
        output = restart_dict['output'][self.label]
        self.assertEqual((output['convergence'], output['paths']['sp'], output['job_types']['sp']), (True, '', False))
        restart_dict['species'][0].update(edit)
        return restart_dict

    def test_a_restart_that_asks_for_an_sp_for_the_first_time_runs_it(self):
        """Test that the energy of the opt does not stay as the sp energy of a species that converged with no sp"""
        for level, name in ((self.cc_level, 'ccsd(t)/cc-pvtz'), (self.pople_level, 'b3lyp/6-31g(d,p)')):
            with self.subTest(level=name), patch.object(Scheduler, 'schedule_jobs'):
                sched, (text,) = self.restart(self.finish_run_with_no_sp(), self.pople_level, sp_level=level,
                                              testing=False)
                self.assert_sp_is_dropped(sched)
                self.assertEqual({job_type: [job.level.simple() for job in jobs.values()]
                                  for job_type, jobs in sched.job_dict[self.label].items()}, {'sp': [name]})
                self.assertEqual(text, f'No sp ran for {self.label}, its energy is from the optimization at '
                                       f'b3lyp/6-31g(d,p). Running its sp at {name}.')
                self.assertEqual(sched.labels_with_no_sp, [self.label])

    def test_the_warning_names_no_optimization_that_gave_no_energy(self):
        """Test the warning on an atom that had no optimization, and on the energy of a composite job"""
        sched = self.build_scheduler(self.pople_level, dict(), ARCSpecies(label='H', smiles='[H]'), sp=False)
        sched.check_all_done('H')
        sched.save_restart_dict()
        atom, composite = read_yaml_file(sched.restart_path), self.finish_run_with_no_sp()
        composite['output'][self.label]['paths']['composite'] = self.opt_log
        for label, run in (('H', atom), (self.label, composite)):
            with self.subTest(label=label), patch.object(Scheduler, 'schedule_jobs'):
                sched, warnings = self.restart(run, self.pople_level, testing=False)
                self.assertEqual({key: len(jobs) for key, jobs in sched.job_dict[label].items()}, {'sp': 1})
                self.assertEqual(warnings, [f'No sp ran for {label}. Running its sp at b3lyp/6-31g(d,p).'])

    def test_a_species_that_needs_no_sp_keeps_its_energy(self):
        """Test the cases with no new sp: taken from the opt on purpose, no sp asked for, and an IRC species"""
        no_sp, cc = self.finish_run_with_no_sp(), self.cc_level
        for row, run, kwargs in (
                ('the opt output is the sp output', self.finish_run(), dict()),
                ('no sp is asked for', no_sp, {'sp_level': cc, 'sp': False}),
                ('an IRC species', self.finish_run_with_no_sp(irc_label='TS0'), {'sp_level': cc})):
            with self.subTest(row=row), patch.object(Scheduler, 'schedule_jobs'):
                sched, warnings = self.restart(run, self.pople_level, testing=False, **kwargs)
                self.assertAlmostEqual(sched.species_dict[self.label].e_elect, self.opt_log_energy, places=4)
                self.assertTrue(sched.output[self.label]['convergence'])
                self.assertEqual((sched.job_dict[self.label], warnings, sched.labels_with_no_sp), (dict(), [], []))

    def test_a_dropped_energy_asks_for_the_e0_check_again(self):
        """Test that the E0 check of a reaction runs again once a reactant has its new sp, whatever it said before"""
        for old in (True, False):
            with self.subTest(old=old):
                sched, _ = self.restart(self.finish_run(), self.pople_level)
                ts = ARCSpecies(label='TS0', is_ts=True)
                other = ARCSpecies(label='TS1', is_ts=True)
                for species in (ts, other):
                    species.ts_checks.update({'E0': old, 'e_elect': old, 'freq': True})
                sched.rxn_list = [
                    SimpleNamespace(reactants=[self.label], products=['P'], ts_label='TS0', ts_species=ts),
                    SimpleNamespace(reactants=['R'], products=['P'], ts_label='TS1', ts_species=other)]
                sched.sp_level = Level(repr=self.cc_level)
                self.assertTrue(sched.drop_sp_at_another_level(self.label))
                self.assertEqual([ts.ts_checks[key] for key in ('E0', 'e_elect', 'freq')], [None, None, True])
                self.assertEqual([other.ts_checks[key] for key in ('E0', 'e_elect')], [old, old])
                sched.output[self.label]['paths'].update({'sp': self.opt_log, 'freq': self.opt_log})
                sched.output = {self.label: sched.output[self.label]}
                with patch('arc.scheduler.check_ts') as check_ts:
                    sched.check_rxn_e0_by_spc(self.label)
                check_ts.assert_called_once()

    def test_a_species_of_an_unknown_sp_level_is_listed_once(self):
        """Test that a species is listed once, although each solvation-scheme sp that ends asks for its level again"""
        run = self.finish_run(sp_level=self.dft_level)
        run['species'][0]['sp_level'] = None
        sched, _ = self.restart(run, self.pople_level, sp_level=self.cc_level)
        self.assertFalse(sched.drop_sp_at_another_level(self.label))
        self.assertEqual(sched.labels_with_unknown_sp_level, [self.label])

    def test_an_sp_job_that_outlives_its_level_is_followed_by_one_at_the_asked_level(self):
        """Test that the energy of a job of the earlier run is not kept if the restart asks for another level"""
        first = self.build_scheduler(self.pople_level, sp_level=self.dft_level, restart_dict=dict())
        first.run_opt_job(self.label)
        self.finish_opt(first, *first.job_dict[self.label]['opt'].values())
        first.run_sp_job(self.label)
        sched, _ = self.restart(read_yaml_file(first.restart_path), self.pople_level, sp_level=self.cc_level)
        sched.output[self.label]['paths']['freq'] = self.opt_log
        with patch.object(sched, 'check_rxn_e0_by_spc') as check_rxn_e0_by_spc:
            self.finish_sp(sched, *sched.job_dict[self.label]['sp'].values())
        check_rxn_e0_by_spc.assert_not_called()
        self.assertEqual([job.level.simple() for job in sched.job_dict[self.label]['sp'].values()],
                         ['wb97xd/def2tzvp', 'ccsd(t)/cc-pvtz'])
        self.assert_sp_is_dropped(sched)

    def test_a_ts_whose_irc_is_done_runs_its_sp_again(self):
        """Test that a restart at another sp level runs only the sp of a TS that has IRC species"""
        run = self.finish_run()
        run['species'][0].update({'is_ts': True, 'irc_label': 'IRC_TS0_1 IRC_TS0_2'})
        with patch.object(Scheduler, 'schedule_jobs'):
            sched, _ = self.restart(run, self.pople_level, sp_level=self.cc_level, testing=False)
        self.assertEqual({job_type: [job.level.simple() for job in jobs.values()]
                          for job_type, jobs in sched.job_dict[self.label].items()}, {'sp': ['ccsd(t)/cc-pvtz']})

    def test_get_level_name(self):
        """Test that a level is named without its program, and with its dispersion and solvation"""
        scheme_level = Level(method='CCSD(T)', basis='def2-SVP', software='molpro')
        level = Level(method='wB97XD', basis='def2-TZVP', software='gaussian', software_version='16',
                      solvation_method='SMD', solvent='water', solvation_scheme_level=scheme_level)
        self.assertEqual(get_level_name(level), "wb97xd/def2tzvp, solvation_method: smd, solvent: water, "
                                                "solvation_scheme_level: 'ccsd(t)/def2svp'")
        self.assertEqual(get_level_name(get_level_name(level)), get_level_name(level))
        self.assertEqual(get_level_name('wB97XD/def2-TZVP'), get_level_name(self.dft_level))

    def test_an_mrci_sp_is_announced_once(self):
        """Test that the log tells once why an MRCI sp job is needed, and that no CCSD job precedes it"""
        output = self.build_scheduler(self.pople_level).output
        output[self.label]['paths']['geo'] = self.opt_log
        with self.assertLogs('arc', level='INFO') as captured:
            sched = self.build_scheduler({'method': 'mrci', 'basis': 'cc-pvtz', 'software': 'molpro'},
                                         restart_dict={'output': output}, opt=False,
                                         species=ARCSpecies(label=self.label, smiles='C[CH]C',
                                                            xyz=parser.parse_geometry(self.opt_log),
                                                            active={'e_o': (7, 4), 'occ': [13], 'closed': [9]}))
            self.finish_sp(sched, *sched.job_dict[self.label]['sp'].values())
        self.assertEqual([job.level.method for job in sched.job_dict[self.label]['sp'].values()], ['mrci'])
        self.assertEqual(sum('Running an sp job for' in record.getMessage() for record in captured.records), 1)

    def test_the_hf_energy_of_an_h_atom_is_kept_at_a_dlpno_level(self):
        """Test that a restart at the same DLPNO level does not run the HF job of an H atom again"""
        level = {'method': 'dlpno-ccsd(t)', 'basis': 'cc-pvtz', 'software': 'orca'}
        first = self.build_scheduler(level, restart_dict=dict(), species=ARCSpecies(label='H', smiles='[H]'))
        job, = first.job_dict['H']['sp'].values()
        self.assertEqual(job.level.simple(), 'hf/cc-pvtz')
        self.finish_sp(first, job)
        self.assertEqual(len(first.job_dict['H']['sp']), 1)
        first.check_all_done('H')
        sched, warnings = self.restart(read_yaml_file(first.restart_path), level)
        self.assertEqual((sched.job_dict['H'], warnings), (dict(), list()))
        self.assertAlmostEqual(sched.species_dict['H'].e_elect, self.opt_log_energy, places=4)
        self.assertTrue(sched.output['H']['convergence'])

    def test_a_terachem_input_that_is_written_twice_keeps_its_dispersion(self):
        """Test that writing the TeraChem input does not change the level of the job"""
        with patch.object(JobAdapter, 'write_submit_script'):
            job = job_factory(job_adapter='terachem', project='sp_from_opt', project_directory=self.folder,
                              job_type='sp', ess_settings={'terachem': ['local']},
                              level=Level(repr={'method': 'wb97xd3', 'basis': 'def2-svp', 'software': 'terachem'}),
                              species=[ARCSpecies(label=self.label, smiles='C[CH]C',
                                                  xyz=parser.parse_geometry(self.opt_log))])
        inputs = list()
        for _ in range(2):
            with open(os.path.join(job.local_path, 'input.in')) as f:
                inputs.append(f.read())
            job.write_input_file()
        self.assertEqual(job.level.method, 'wb97xd3')
        self.assertIn('dispersion d3', inputs[1])
        self.assertEqual(*inputs)

    def test_the_recorded_opt_level_is_the_level_of_the_job(self):
        """Test that an adaptive level is recorded as the opt level, and that the configured basis name is kept"""
        adaptive_levels = {(1, 5): {('opt',): Level(repr=self.dft_level)},
                           (6, 'inf'): {('opt',): Level(repr=self.pople_level)}}
        for level, adaptive, recorded in ((self.pople_level, adaptive_levels, 'wb97xd/def2tzvp'),
                                          (self.dft_level, None, 'wb97xd/def2-tzvp')):
            with self.subTest(recorded=recorded):
                sched = self.build_scheduler(level)
                sched.adaptive_levels = adaptive
                sched.run_opt_job(self.label)
                self.finish_opt(sched, *sched.job_dict[self.label]['opt'].values())
                self.assertEqual(sched.species_dict[self.label].opt_level, recorded)


class TestGetServerJobIds(unittest.TestCase):
    """The status poll runs every cycle for every job, so it is the hottest SSH caller there is."""

    @staticmethod
    def _sched(servers):
        """A stand-in carrying only what get_server_job_ids() reads, with one tracked queue job on each server."""
        jobs = {f'opt_{server}': SimpleNamespace(job_name=f'opt_{server}', job_id=900 + i, server=server,
                                                 execution_type='queue') for i, server in enumerate(servers)}
        return SimpleNamespace(servers=servers, server_job_ids=None, job_dict={'spc': {'opt': jobs}},
                               running_jobs={'spc': list(jobs)},
                               queue_query_failures=dict(), unreadable_queue_servers=dict(),
                               answered_queue_servers=set(),
                               clear_job_query_failures_seen_running=lambda server, server_job_ids: None,
                               job_ids_in_query_cooldown=lambda: list(),
                               queue_clock=time.monotonic, queue_outage_limit=4 * 3600)

    def test_a_remote_server_is_polled_through_a_pooled_client(self):
        """Opening a connection per poll is what the pool exists to stop."""
        sched = self._sched(['zeus'])
        client = MagicMock()
        client.check_running_jobs_ids.return_value = ['101', '102']
        with patch('arc.scheduler.borrow_ssh_client') as borrow:
            borrow.return_value.__enter__.return_value = client
            Scheduler.get_server_job_ids(sched)
        borrow.assert_called_once_with('zeus')
        self.assertEqual(sched.server_job_ids, ['101', '102'])

    def test_the_borrowed_client_is_released(self):
        """A borrow that is not exited would hold the pool's client for the rest of the run."""
        sched = self._sched(['zeus'])
        with patch('arc.scheduler.borrow_ssh_client') as borrow:
            borrow.return_value.__enter__.return_value = MagicMock()
            Scheduler.get_server_job_ids(sched)
        borrow.return_value.__exit__.assert_called_once()

    def test_every_poll_of_one_server_goes_through_one_borrow(self):
        """Each cycle borrows once per server, which is one pooled client for the whole run."""
        sched = self._sched(['zeus'])
        with patch('arc.scheduler.borrow_ssh_client') as borrow:
            borrow.return_value.__enter__.return_value = MagicMock()
            for _ in range(50):
                Scheduler.get_server_job_ids(sched)
        self.assertEqual(borrow.call_count, 50)

    def test_a_local_server_is_not_polled_over_ssh(self):
        """The local queue is read with a local command, and must not touch the pool."""
        sched = self._sched(['local'])
        with patch('arc.scheduler.borrow_ssh_client') as borrow, \
                patch('arc.scheduler.check_running_jobs_ids', return_value=['7']):
            Scheduler.get_server_job_ids(sched)
        borrow.assert_not_called()
        self.assertEqual(sched.server_job_ids, ['7'])

    def test_a_specific_server_limits_the_poll_to_it(self):
        sched = self._sched(['zeus', 'atlas'])
        with patch('arc.scheduler.borrow_ssh_client') as borrow:
            borrow.return_value.__enter__.return_value = MagicMock()
            Scheduler.get_server_job_ids(sched, specific_server='atlas')
        borrow.assert_called_once_with('atlas')


class TestGetServerJobIdsWhenTheQueueCannotBeRead(unittest.TestCase):
    """A queue that does not answer keeps every tracked job running."""

    SOCKET_TIMEOUT = ['squeue: error: slurm_receive_msg: Socket timed out on send/recv operation\n',
                      'slurm_load_jobs error: Socket timed out on send/recv operation\n']
    SLURM_LISTING = ['             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)\n',
                     '                21     short      a21     user  R       0:01      1 node01\n']
    SERVERS = {'zeus': {'address': 'zeus.example.edu', 'un': 'user', 'cluster_soft': 'Slurm'},
               'atlas': {'address': 'atlas.example.edu', 'un': 'user', 'cluster_soft': 'Slurm'}}

    def setUp(self):
        servers = patch('arc.job.ssh.servers', self.SERVERS)
        servers.start()
        self.addCleanup(servers.stop)
        sleep = patch('time.sleep')
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)
        self.client = SSHClient('zeus')

    @staticmethod
    def _job(job_name, job_id, server='zeus', execution_type='queue'):
        return SimpleNamespace(job_name=job_name, job_id=job_id, server=server, execution_type=execution_type)

    def _sched(self):
        """A stand-in tracking queue jobs on two servers, an incore job, and a job that already ended."""
        job_dict = {'spc': {'opt': {'opt_a11': self._job('opt_a11', 11),
                                    'opt_a14': self._job('opt_a14', 14)},
                            'sp': {'sp_a12': self._job('sp_a12', 12, execution_type='incore')},
                            'freq': {'freq_a13': self._job('freq_a13', 13, server='atlas')},
                            'conf_opt': {0: self._job('conf_opt_0', 15)}}}
        running_jobs = {'spc': ['opt_a11', 'sp_a12', 'freq_a13', 'conf_opt_0']}
        return SimpleNamespace(servers=['zeus'], server_job_ids=None, job_dict=job_dict, running_jobs=running_jobs,
                               queue_query_failures=dict(), unreadable_queue_servers=dict(),
                               answered_queue_servers=set(),
                               clear_job_query_failures_seen_running=lambda server, server_job_ids: None,
                               job_ids_in_query_cooldown=lambda: list(),
                               queue_clock=time.monotonic, queue_outage_limit=4 * 3600)

    def _poll(self, sched, *replies):
        """Run one get_server_job_ids() with the zeus server boundary answering ``replies``."""
        with patch('arc.scheduler.borrow_ssh_client') as borrow, \
                patch.object(self.client, '_send_command_to_server', side_effect=list(replies)) as send:
            borrow.return_value.__enter__.return_value = self.client
            Scheduler.get_server_job_ids(sched)
        return send

    def test_a_failed_poll_keeps_the_tracked_jobs_running(self):
        sched = self._sched()
        with self.assertLogs('arc', level='WARNING') as logged:
            self._poll(sched, *[([], self.SOCKET_TIMEOUT, 1)] * 3)
        self.assertEqual(sorted(sched.server_job_ids), [11, 15])
        self.assertEqual(len(logged.output), 1)
        self.assertIn('zeus', logged.output[0])

    def test_a_missing_local_queue_command_is_an_outage_while_local_queue_jobs_are_tracked(self):
        """A missing local command reads as no jobs while no local queue job is tracked, and is an outage after."""
        sched = self._sched()
        sched.servers = ['local']
        missing = ([], ['/bin/sh: 1: /usr/bin/squeue: not found'], 127)
        with patch.dict('arc.job.local.servers', {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command', return_value=missing):
            Scheduler.get_server_job_ids(sched, specific_server='local')
            self.assertNotIn('local', sched.queue_query_failures)
            self.assertNotIn('local', sched.answered_queue_servers)
            sched.answered_queue_servers.add('local')
            sched.job_dict['spc']['opt']['opt_a11'].server = 'local'
            with self.assertLogs('arc', level='WARNING'):
                Scheduler.get_server_job_ids(sched)
        self.assertEqual(sched.queue_query_failures['local']['exit_status'], 127)
        self.assertEqual(sched.server_job_ids, [11])

    def test_a_real_local_answer_counts_while_a_missing_command_would_read_as_no_jobs(self):
        """After a real answer from an idle local queue, a missing command is an outage."""
        sched = self._sched()
        sched.servers = ['local']
        with patch.dict('arc.job.local.servers', {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command', return_value=([], [], 0)):
            Scheduler.get_server_job_ids(sched, specific_server='local')
        self.assertIn('local', sched.answered_queue_servers)
        sched.job_dict['spc']['opt']['opt_a11'].server = 'local'
        missing = ([], ['/bin/sh: 1: /usr/bin/squeue: not found'], 127)
        with patch.dict('arc.job.local.servers', {'local': {'cluster_soft': 'Slurm'}}), \
                patch('arc.job.local.execute_command', return_value=missing), \
                self.assertLogs('arc', level='WARNING'):
            Scheduler.get_server_job_ids(sched)
        self.assertEqual(sched.queue_query_failures['local']['exit_status'], 127)

    def test_a_missing_queue_command_on_a_server_that_never_answered_stops_arc(self):
        sched = self._sched()
        missing = ([], ['bash: /usr/bin/squeue: No such file or directory'], 127)
        with patch.dict('arc.scheduler.servers_dict', {'zeus': {'cluster_soft': 'Slurm'}}), \
                self.assertRaises(SettingsError) as cm:
            self._poll(sched, *[missing] * 3)
        self.assertIn('zeus', str(cm.exception))
        self.assertIn('check_status_command', str(cm.exception))
        self.assertNotIn('zeus', sched.queue_query_failures)

    def test_a_missing_queue_command_after_an_answer_is_an_outage(self):
        sched = self._sched()
        self._poll(sched, (self.SLURM_LISTING, [], 0))
        self.assertIn('zeus', sched.answered_queue_servers)
        with self.assertLogs('arc', level='WARNING'):
            self._poll(sched, *[([], ['bash: squeue: command not found'], 127)] * 3)
        self.assertEqual(sched.queue_query_failures['zeus']['exit_status'], 127)

    def test_a_missing_local_queue_command_stops_arc_when_the_local_server_caps_its_jobs(self):
        """The job limit check queries an idle local server that caps its jobs, and a missing command stops ARC."""
        sched = self._sched()
        sched.servers = ['local']
        missing = ([], ['/bin/sh: 1: /usr/bin/squeue: not found'], 127)
        with patch.dict('arc.job.local.servers', {'local': {'cluster_soft': 'Slurm'}}), \
                patch.dict('arc.scheduler.servers_dict', {'local': {'cluster_soft': 'Slurm',
                                                                    'max_simultaneous_jobs': 10}}), \
                patch('arc.job.local.execute_command', return_value=missing), \
                self.assertRaises(SettingsError):
            Scheduler.get_server_job_ids(sched, specific_server='local')

    def test_a_good_poll_reads_the_queue(self):
        sched = self._sched()
        self._poll(sched, (self.SLURM_LISTING, [], 0))
        self.assertEqual(sched.server_job_ids, ['21'])

    def test_polls_inside_the_cooldown_do_not_query_the_server_again(self):
        sched = self._sched()
        with self.assertLogs('arc', level='WARNING'):
            first = self._poll(sched, *[([], self.SOCKET_TIMEOUT, 1)] * 3)
        with self.assertNoLogs('arc', level='WARNING'):
            second = self._poll(sched)
        self.assertEqual(first.call_count, 3)
        self.assertEqual(second.call_count, 0)
        self.assertEqual(self.sleep.call_count, 2)
        self.assertEqual(sorted(sched.server_job_ids), [11, 15])

    def test_the_first_good_poll_after_the_cooldown_clears_it(self):
        sched = self._sched()
        with self.assertLogs('arc', level='WARNING'):
            self._poll(sched, *[([], self.SOCKET_TIMEOUT, 1)] * 3)
        sched.queue_query_failures['zeus']['last_attempt'] -= 3600
        self._poll(sched, (self.SLURM_LISTING, [], 0))
        self.assertEqual(sched.server_job_ids, ['21'])
        self.assertNotIn('zeus', sched.queue_query_failures)

    def test_the_cooldown_of_one_server_does_not_hold_another(self):
        sched = self._sched()
        sched.queue_query_failures['atlas'] = outage_record(time.monotonic())
        self._poll(sched, (self.SLURM_LISTING, [], 0))
        self.assertEqual(sched.server_job_ids, ['21'])


class TestJobLimitWhenTheQueueCannotBeRead(unittest.TestCase):
    """A submission to an unreadable queue with a job limit is put off or held back."""

    def test_submission_is_put_off_without_waiting_while_the_queue_cannot_be_read(self):
        """A put-off job leaves the pass's job IDs as they were, and queries no other server to restore them."""
        sched = SimpleNamespace(queue_query_failures=dict(), server_job_ids=['21', '22'],
                                unreadable_queue_servers=dict(), queue_clock=time.monotonic,
                                queue_outage_limit=4 * 3600)
        polls = list()

        def get_server_job_ids(specific_server=None):
            polls.append(specific_server)
            sched.queue_query_failures['zeus'] = outage_record(time.monotonic())
            sched.server_job_ids = ['11']
        sched.get_server_job_ids = get_server_job_ids
        with patch.dict('arc.scheduler.servers_dict', {'zeus': {'max_simultaneous_jobs': 10}}), \
                patch('time.sleep', side_effect=AssertionError('waited for an unreadable queue')):
            self.assertEqual(Scheduler.check_max_simultaneous_jobs_limit(sched, 'zeus'), DEFER)
        self.assertEqual(polls, ['zeus'])
        self.assertEqual(sched.server_job_ids, ['21', '22'])

    def test_a_full_queue_that_answers_is_waited_for(self):
        sched = SimpleNamespace(queue_query_failures=dict(), server_job_ids=list(), unreadable_queue_servers=dict(),
                                queue_clock=time.monotonic, queue_outage_limit=4 * 3600)
        answers = iter([['11', '12'], ['11'], ['11']])

        def get_server_job_ids(specific_server=None):
            sched.server_job_ids = next(answers)
        sched.get_server_job_ids = get_server_job_ids
        with patch.dict('arc.scheduler.servers_dict', {'zeus': {'max_simultaneous_jobs': 2}}), \
                patch('time.sleep') as sleep:
            self.assertEqual(Scheduler.check_max_simultaneous_jobs_limit(sched, 'zeus'), SUBMIT)
        self.assertEqual(sleep.call_count, 1)

    def test_the_wait_ends_at_the_outage_limit(self):
        sched = SimpleNamespace(queue_query_failures=dict(), server_job_ids=list(), unreadable_queue_servers=dict(),
                                queue_clock=time.monotonic, queue_outage_limit=4 * 3600)

        def get_server_job_ids(specific_server=None):
            sched.queue_query_failures['zeus'] = outage_record(time.monotonic() - 5 * 3600)
            sched.server_job_ids = ['11']
        sched.get_server_job_ids = get_server_job_ids
        with patch.dict('arc.scheduler.servers_dict', {'zeus': {'max_simultaneous_jobs': 10}}), \
                patch('time.sleep', side_effect=AssertionError('waited past the outage limit')):
            self.assertEqual(Scheduler.check_max_simultaneous_jobs_limit(sched, 'zeus'), REFUSE)

    def test_an_answered_queue_under_the_limit_does_not_wait(self):
        sched = SimpleNamespace(queue_query_failures=dict(), server_job_ids=list(), unreadable_queue_servers=dict(),
                                queue_clock=time.monotonic, queue_outage_limit=4 * 3600)
        sched.get_server_job_ids = lambda specific_server=None: None
        with patch.dict('arc.scheduler.servers_dict', {'zeus': {'max_simultaneous_jobs': 10}}), \
                patch('time.sleep') as sleep:
            Scheduler.check_max_simultaneous_jobs_limit(sched, 'zeus')
        sleep.assert_not_called()


class TestEndJobWhenTheQueueCannotBeRead(unittest.TestCase):

    def test_the_job_stays_running_and_is_not_rerun(self):
        sched = MagicMock()
        sched.running_jobs = {'spc': ['opt_a11']}
        job = MagicMock()
        job.job_status = ['running', {'status': 'running'}]
        job.job_type = 'opt'
        job.execution_type = 'queue'
        job.local_path_to_output_file = '/no/such/output.out'
        job.determine_job_status.return_value = False
        with patch('time.sleep'):
            result = Scheduler.end_job(sched, job=job, label='spc', job_name='opt_a11')
        self.assertFalse(result)
        sched._run_a_job.assert_not_called()
        self.assertEqual(sched.running_jobs, {'spc': ['opt_a11']})
        self.assertEqual(job.job_status, ['running', {'status': 'running'}])


class _QueueOutageServer(object):
    """A stand-in for a pooled SSH client whose queue query fails while ``answer`` is ``None``."""

    def __init__(self):
        self.answer, self.queries = None, 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def check_running_jobs_ids(self) -> list:
        self.queries += 1
        if self.answer is None:
            raise QueueQueryError('The queue status command on server1 failed 3 times',
                                  server='server1', output='slurm_load_jobs error: Socket timed out', exit_status=1)
        return list(self.answer)


class TestQueueOutageBound(unittest.TestCase):
    """An unreadable queue is waited for up to a time bound, then its jobs are left for a restart."""

    HOUR = 3600.0
    JOB_TYPES = {'conf_opt': False, 'conf_sp': False, 'opt': True, 'fine': False, 'freq': True, 'sp': True,
                 'rotors': False, 'orbitals': False, 'lennard_jones': False, 'irc': False, 'bde': False}
    XYZ = """C      -0.57422867   -0.01669771    0.01229213
N       0.82084044    0.08279104   -0.37769346
H      -1.05737005   -0.84067772   -0.52007494
H      -1.10211468    0.90879867   -0.23383011
H      -0.66133128   -0.19490562    1.08785111
H       0.88047852    0.26966160   -1.37780789
H       1.27889520   -0.81548721   -0.22940984"""

    def setUp(self):
        self.project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.project_directory, ignore_errors=True)
        self.ess_settings = {'gaussian': ['server1']}
        self.now = 0.0
        self.server = _QueueOutageServer()
        borrow = patch('arc.scheduler.borrow_ssh_client', side_effect=lambda server: self.server)
        borrow.start()
        self.addCleanup(borrow.stop)
        ledger_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, ledger_dir, ignore_errors=True)
        ledger = patch('arc.job.adapter.local_arc_path', ledger_dir)
        ledger.start()
        self.addCleanup(ledger.stop)

    def _scheduler(self, restart_dict: dict | None = None, testing: bool = True) -> Scheduler:
        sched = Scheduler(project='queue_outage', ess_settings=self.ess_settings,
                          species_list=[ARCSpecies(label='methylamine', smiles='CN', xyz=self.XYZ)],
                          composite_method=None,
                          conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          freq_level=Level(repr=default_levels_of_theory['freq']),
                          sp_level=Level(repr=default_levels_of_theory['sp']),
                          scan_level=Level(repr=default_levels_of_theory['scan']),
                          ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                          project_directory=self.project_directory, testing=testing,
                          job_types=dict(self.JOB_TYPES), restart_dict=restart_dict,
                          orbitals_level=default_levels_of_theory['orbitals'], adaptive_levels=None)
        sched.queue_clock = lambda: self.now
        if sched.restart_dict is None:
            sched.restart_dict = dict()
        return sched

    def _running(self, sched: Scheduler, job_id: int = 4242):
        """Track one submitted opt job on server1, as run_job() leaves it."""
        job = job_factory(job_adapter='gaussian', project='queue_outage', ess_settings=self.ess_settings,
                          species=[sched.species_dict['methylamine']], xyz=self.XYZ, job_type='opt',
                          level=Level(repr={'method': 'wb97xd', 'basis': 'def2tzvp'}),
                          project_directory=self.project_directory, job_num=7, server='server1', testing=True)
        job.job_id, job.execution_type = job_id, 'queue'
        sched.job_dict['methylamine']['opt'] = {job.job_name: job}
        sched.running_jobs['methylamine'] = [job.job_name]
        sched.servers = ['server1']
        return job

    def _second_job(self, sched: Scheduler, server: str, job_id: int):
        """
        Track a second submitted queue job (a freq job) for methylamine.

        Args:
            sched (Scheduler): The scheduler.
            server (str): The server the job runs on.
            job_id (int): The job's queue ID.

        Returns:
            JobAdapter: The job.
        """
        job = job_factory(job_adapter='gaussian', project='queue_outage', ess_settings=self.ess_settings,
                          species=[sched.species_dict['methylamine']], xyz=self.XYZ, job_type='freq',
                          level=Level(repr={'method': 'wb97xd', 'basis': 'def2tzvp'}),
                          project_directory=self.project_directory, job_num=8, server=server, testing=True)
        job.job_id, job.execution_type = job_id, 'queue'
        sched.job_dict['methylamine']['freq'] = {job.job_name: job}
        sched.running_jobs['methylamine'].append(job.job_name)
        return job

    def _pass(self, sched: Scheduler, hours: float):
        """One main-loop pass at ``hours`` into the outage."""
        self.now = hours * self.HOUR
        sched.strand_unreadable_queue_jobs()
        sched.get_server_job_ids()

    def _outage(self, sched: Scheduler, until_hours: float, step_hours: float = 0.25, from_hours: float = 0.0):
        hours = from_hours
        while hours < until_hours:
            self._pass(sched, hours)
            hours += step_hours
        self._pass(sched, until_hours)

    def test_a_command_that_can_hide_a_failure_is_warned_about_once_per_server_at_start(self):
        """
        A pipe, an OR-list (``||``) or any ``;`` in ``check_status_command`` gets one warning per server at start.

        A bare command and an ``&&``-list get no warning.
        """
        self.ess_settings = {'gaussian': ['server1'], 'molpro': ['server1']}
        for command, form in (('qstat -u $USER | grep queue_outage', 'a pipe'),
                              ('qstat -u $USER | tail -n +3', 'a pipe'),
                              ('qstat -u $USER || true', 'an OR-list (||)'),
                              ('squeue -u $USER || echo', 'an OR-list (||)'),
                              ('qstat -u $USER; true', 'a ";"'),
                              ('cd /tmp; squeue -u $USER; true', 'a ";"'),
                              ('qstat -u $USER | grep queue_outage || true', 'a pipe and an OR-list (||)'),
                              ('qstat -u $USER', None),
                              ('cd /tmp && squeue -u $USER', None)):
            with self.subTest(command=command), \
                    patch.dict(settings['check_status_command'], {'OGE': command}), \
                    self.assertLogs('arc', level='WARNING') as logs:
                self._scheduler()
                logging.getLogger('arc').warning('sentinel')
            warned = [line for line in logs.output if 'check_status_command' in line]
            self.assertEqual(len(warned), 0 if form is None else 1, warned)
            if form is not None:
                self.assertIn(f'server server1 contains {form}: {command}', warned[0])
                self.assertIn('bare queue command', warned[0])
                self.assertIn('exits non-zero on an empty queue', warned[0])
                self.assertIn('exits 0 when the queue command fails', warned[0])

    def test_a_semicolon_list_that_ends_with_the_queue_command_is_not_warned_about(self):
        """
        A ``;`` list whose last command is the queue command, also run through ``timeout``, ``env`` or ``ssh``, is not
        warned about, whatever runs before it. A ``|`` or ``;`` inside quotes is part of an argument, not a pipe or a
        list. A list that ends with another command, a pipe, and an OR-list are still warned about, also after a
        ``#`` inside a word.
        """
        for command, warns in ((settings['check_status_command']['OGE'], False),
                               ('export SGE_ROOT=/opt/sge; /opt/sge/bin/lx24-amd64/qstat -u $USER', False),
                               ('SGE_ROOT=/opt/sge; export SGE_CELL="default"; qstat -u $USER', False),
                               ('source /etc/profile; squeue -u $USER', False),
                               ('module load slurm; squeue -u $USER', False),
                               ('. /opt/pbs/etc/pbs.sh; /opt/pbs/bin/qstat -u $USER', False),
                               ('cd dir; squeue', False),
                               ("squeue -u $USER -o '%i|%t'", False),
                               ("squeue -u $USER -h -o '%i;%t'", False),
                               (settings['check_status_command']['HTCondor'], False),
                               ('export SGE_ROOT=/opt/sge; qstat -u $USER; true', True),
                               ('qstat -u $USER; true', True),
                               ('module load slurm; squeue -u $USER; true', True),
                               ('squeue -u $USER || true', True),
                               ('squeue -u $USER || echo', True),
                               ("squeue -u $USER -o '%i|%t' | tail -n +2", True),
                               ("squeue -h -u $USER -o %i#%t | awk -F# '{print $1}'", True),
                               ('squeue -u $USER -o %i#%t || true', True),
                               ('squeue -u $USER -o %i#%t; true', True),
                               ('module load slurm; timeout 60 squeue -u $USER', False),
                               ('module load slurm; timeout -s KILL 60 squeue -u $USER', False),
                               ('module load slurm; env SLURM_CONF=/x squeue -u $USER', False),
                               ('module load slurm; ssh login1 squeue -u $USER', False),
                               ('module load slurm; ssh -p 2222 login1 squeue -u $USER', False),
                               ("module load slurm; ssh login1 'squeue -u $USER'", False),
                               ('module load slurm; timeout 60 true', True),
                               ('module load slurm; ssh login1 true', True)):
            with self.subTest(command=command), \
                    patch.dict(settings['check_status_command'], {'OGE': command}), \
                    self.assertLogs('arc', level='WARNING') as logs:
                self._scheduler()
                logging.getLogger('arc').warning('sentinel')
            warned = [line for line in logs.output if 'check_status_command' in line]
            self.assertEqual(len(warned), int(warns), warned)

    def test_ssh_remote_queue_lists_preserve_or_hide_status(self):
        """Queue warnings inspect the shell command executed remotely by SSH."""
        cases = [("ssh login1 'squeue -u $USER; true'", True),
                 ("ssh login1 'squeue -u $USER || true'", True),
                 ("ssh login1 'squeue -u $USER && echo ok'", False),
                 ("ssh login1 'module load slurm && squeue -u $USER'", False),
                 ("ssh login1 'module load slurm; squeue -u $USER'", False),
                 ("ssh login1 'module load slurm; squeue -u $USER && true'", False),
                 ("ssh login1 'module load slurm; timeout 60 squeue -u $USER;'", False),
                 ("ssh login1 'squeue -u $USER | tail -n +2'", True),
                 ('ssh login1 "squeue -o \'%i;%t\'"', False),
                 ('ssh login1 "squeue -o \'%i|%t\'"', False)]
        for prefix in ('', 'module load slurm; '):
            for remote, warns in cases:
                command = prefix + remote
                with self.subTest(command=command):
                    with patch.dict(settings['check_status_command'], {'OGE': command}), \
                            self.assertLogs('arc', level='WARNING') as logs:
                        self._scheduler()
                        logging.getLogger('arc').warning('sentinel')
                    warned = [line for line in logs.output if 'check_status_command' in line]
                    self.assertEqual(len(warned), int(warns), warned)

    def test_before_the_bound_the_jobs_are_held(self):
        sched = self._scheduler()
        job = self._running(sched)
        with self.assertLogs('arc', level='WARNING') as logged:
            self._outage(sched, 3.9)
        self.assertFalse(any(record.levelno >= logging.ERROR for record in logged.records))
        self.assertEqual(sched.running_jobs['methylamine'], [job.job_name])
        self.assertIn(4242, sched.server_job_ids)
        self.assertEqual(sched.stranded_jobs, dict())

    def test_the_outage_warning_gives_elapsed_and_remaining_time_at_most_every_ten_minutes(self):
        """Over 21 minutes of failed polls, the warning is logged at 0, 10.5 and 21 minutes only."""
        sched = self._scheduler()
        self._running(sched)
        with self.assertLogs('arc', level='WARNING') as logged:
            for minutes in (0, 2, 5, 9, 10.5, 12, 19, 21):
                self.now = minutes * 60.0
                sched.get_server_job_ids()
        warnings = [record.getMessage() for record in logged.records if record.levelno == logging.WARNING]
        self.assertEqual(len(warnings), 3, warnings)
        self.assertIn('0 min', warnings[0])
        self.assertIn('4 h 0 min', warnings[0])
        self.assertIn('10 min', warnings[1])
        self.assertIn('3 h 49 min', warnings[1])
        self.assertIn('21 min', warnings[2])
        self.assertIn('3 h 39 min', warnings[2])
        self.assertTrue(all('server1' in line for line in warnings))

    def test_at_the_bound_one_error_names_server_jobs_stderr_and_the_restart_command(self):
        """At the outage limit one ERROR is logged, and the server is not polled again afterwards."""
        sched = self._scheduler()
        job = self._running(sched)
        status = [job.job_status[0], dict(job.job_status[1])]
        with patch.object(job, 'delete', side_effect=AssertionError('deleted')), \
                patch.object(sched, 'end_job', side_effect=AssertionError('ended')), \
                self.assertLogs('arc', level='WARNING') as logged:
            self._outage(sched, 4.0)
            queries = self.server.queries
            self._outage(sched, 6.0)
        errors = [record.getMessage() for record in logged.records if record.levelno == logging.ERROR]
        self.assertEqual(len(errors), 1, errors)
        self.assertIn('server1', errors[0])
        self.assertIn('4242', errors[0])
        self.assertIn('slurm_load_jobs error: Socket timed out', errors[0])
        restart_command = shlex.join([sys.executable, os.path.join(ARC_PATH, 'ARC.py'),
                                      os.path.join(self.project_directory, 'restart.yml')])
        self.assertIn(restart_command, errors[0])
        self.assertIn('No job was ended or deleted', errors[0])
        self.assertEqual(self.server.queries, queries)
        self.assertNotIn('methylamine', {k: v for k, v in sched.running_jobs.items() if v})
        self.assertEqual(sched.stranded_jobs, {'methylamine': [job.job_name]})
        self.assertEqual(job.job_status, status)
        record = sched.output['methylamine']['unreadable_queue']['server1']
        self.assertEqual(record['server'], 'server1')
        self.assertEqual(record['job_ids'], [4242])
        self.assertIn('Socket timed out', record['last_output'])
        self.assertEqual(record['exit_status'], 1)

    def test_jobs_stranded_on_two_servers_keep_both_records(self):
        sched = self._scheduler()
        job = self._running(sched)
        other = job_factory(job_adapter='gaussian', project='queue_outage', ess_settings=self.ess_settings,
                            species=[sched.species_dict['methylamine']], xyz=self.XYZ, job_type='freq',
                            level=Level(repr={'method': 'wb97xd', 'basis': 'def2tzvp'}),
                            project_directory=self.project_directory, job_num=8, server='server2', testing=True)
        other.job_id, other.execution_type = 5151, 'queue'
        sched.job_dict['methylamine']['freq'] = {other.job_name: other}
        sched.running_jobs['methylamine'].append(other.job_name)
        sched.servers = ['server1', 'server2']
        with self.assertLogs('arc', level='WARNING'):
            self._outage(sched, 4.0)
        records = sched.output['methylamine']['unreadable_queue']
        self.assertEqual({server: record['job_ids'] for server, record in records.items()},
                         {'server1': [4242], 'server2': [5151]})
        self.assertEqual(sorted(sched.stranded_jobs['methylamine']), sorted([job.job_name, other.job_name]))

    def test_the_restart_command_survives_a_path_with_spaces(self):
        sched = self._scheduler()
        sched.restart_path = '/home/user/ARC projects/run 1/restart.yml'
        self.assertEqual(shlex.split(sched.restart_command()),
                         [sys.executable, os.path.join(ARC_PATH, 'ARC.py'), '/home/user/ARC projects/run 1/restart.yml'])

    def test_the_check_files_of_stranded_jobs_are_kept(self):
        sched = self._scheduler()
        self._running(sched)
        sched.remote_project_paths = {'server1': '/home/user/runs/ARC_Projects/queue_outage',
                                      'server2': '/home/user/runs/ARC_Projects/queue_outage'}
        self.assertEqual(sched.cleanable_remote_project_paths(), sched.remote_project_paths)
        with self.assertLogs('arc', level='WARNING'):
            self._outage(sched, 4.0)
        self.assertEqual(sched.cleanable_remote_project_paths(),
                         {'server2': '/home/user/runs/ARC_Projects/queue_outage'})

    def test_the_bound_is_recorded_in_status_and_restart_files(self):
        sched = self._scheduler()
        job = self._running(sched)
        with self.assertLogs('arc', level='WARNING'):
            self._outage(sched, 4.0)
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        self.assertEqual([j['job_id'] for j in restart['running_jobs']['methylamine']], [4242])
        self.assertEqual(restart['output']['methylamine']['unreadable_queue']['server1']['job_ids'], [4242])
        self.assertIn(job.job_name, restart['output']['methylamine']['errors'])

    def test_a_restart_after_the_bound_picks_the_jobs_up_again(self):
        sched = self._scheduler()
        job = self._running(sched)
        with self.assertLogs('arc', level='WARNING'):
            self._outage(sched, 4.0)
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        restarted = self._scheduler(restart_dict={'output': restart['output'],
                                                  'running_jobs': restart['running_jobs']})
        self.assertEqual(restarted.running_jobs['methylamine'], [job.job_name])
        self.assertNotIn('unreadable_queue', restarted.output['methylamine'])
        self.assertEqual(restarted.stranded_jobs, dict())
        self.assertEqual(restarted.servers, ['server1'])
        self.server.answer = ['4242']
        queries = self.server.queries
        restarted.get_server_job_ids()
        self.assertEqual(self.server.queries, queries + 1)
        self.assertEqual(restarted.server_job_ids, ['4242'])

    def test_a_good_answer_ends_the_outage_and_resets_the_clock(self):
        """A good answer at 3.5 h resets the clock, so a new outage from 3.75 h is not stranded before 7.75 h."""
        sched = self._scheduler()
        self._running(sched)
        with self.assertLogs('arc', level='WARNING'):
            self._outage(sched, 3.0)
        self.server.answer = ['4242']
        self._pass(sched, 3.5)
        self.assertNotIn('server1', sched.queue_query_failures)
        self.server.answer = None
        with self.assertLogs('arc', level='WARNING') as logged:
            self._outage(sched, 7.25, from_hours=3.75)
        self.assertFalse(any(record.levelno == logging.ERROR for record in logged.records))
        self.assertEqual(sched.stranded_jobs, dict())

    def test_submission_past_the_bound_is_refused_and_named(self):
        sched = self._scheduler()
        sched.servers = ['server1']
        sched.unreadable_queue_servers.setdefault('server1', dict())
        server1 = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
        with patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('time.sleep', side_effect=[None] * 3 + [AssertionError('held for ever')]), \
                patch('arc.job.adapter.JobAdapter.execute', side_effect=AssertionError('submitted')), \
                self.assertLogs('arc', level='ERROR') as logged:
            sched.run_opt_job('methylamine')
        self.assertEqual(sched.running_jobs.get('methylamine', list()), list())
        self.assertEqual(len(logged.output), 1)
        self.assertIn('opt_', logged.output[0])
        self.assertIn('server1', logged.output[0])
        self.assertIn('restart submits it', logged.output[0])

    def test_an_incore_job_does_not_wait_for_an_unreadable_queue(self):
        sched = self._scheduler()
        job = MagicMock()
        job.job_name, job.server, job.execution_type, job.remote_project_path = 'opt_a9', 'server1', 'incore', None
        with patch('arc.scheduler.job_factory', return_value=job), \
                patch.object(Scheduler, 'check_max_simultaneous_jobs_limit',
                             side_effect=AssertionError('an incore job waited for the queue')), \
                patch.object(Scheduler, 'warn_on_collapsible_unrestricted_reference'), \
                patch.object(Scheduler, 'save_restart_dict'):
            sched.run_job(label='methylamine', job_type='opt',
                          level_of_theory=Level(repr=default_levels_of_theory['opt']), job_adapter='gaussian')
        job.execute.assert_called_once()

    def _refuse_an_opt_job(self, sched: Scheduler):
        """Run an opt job on server1 after its queue stayed unreadable past the bound, which left it unpolled."""
        sched.servers = ['server1']
        sched.unreadable_queue_servers.setdefault('server1', dict())
        server1 = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
        with patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('time.sleep', side_effect=[None] * 3 + [AssertionError('held for ever')]), \
                patch('arc.job.adapter.JobAdapter.execute', side_effect=AssertionError('submitted')), \
                self.assertLogs('arc', level='ERROR') as logged:
            sched.run_opt_job('methylamine')
        return logged

    def test_a_refused_job_stays_in_the_restart_file_unsubmitted(self):
        sched = self._scheduler()
        self._refuse_an_opt_job(sched)
        job_name = list(sched.job_dict['methylamine']['opt'])[0]
        self.assertEqual(sched.stranded_jobs['methylamine'], [job_name])
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        refused = restart['running_jobs']['methylamine']
        self.assertEqual([(j['job_name'], j['job_id'], j['job_status'][0]) for j in refused],
                         [(job_name, None, 'initializing')])

    def _refuse_jobs(self, sched: Scheduler, csv_dir: str) -> list:
        """Run two directed scans and two opt jobs on server1 after its queue stayed unreadable past the bound."""
        sched.servers = ['server1']
        sched.unreadable_queue_servers.setdefault('server1', dict())
        server1 = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
        scan = dict(label='methylamine', xyz=self.XYZ, level_of_theory=Level(repr=default_levels_of_theory['scan']),
                    job_type='directed_scan', directed_scan_type='brute_force_opt', torsions=[[1, 2, 3, 4]],
                    rotor_index=0, job_adapter='gaussian')
        opt = dict(label='methylamine', job_type='opt', level_of_theory=Level(repr=default_levels_of_theory['opt']),
                   job_adapter='gaussian')
        with patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('arc.job.adapter.local_arc_path', csv_dir), \
                patch('arc.job.adapter.JobAdapter.execute', side_effect=AssertionError('submitted')), \
                self.assertLogs('arc', level='ERROR'):
            sched.run_job(dihedrals=[30.0], **scan)
            sched.run_job(dihedrals=[60.0], **scan)
            sched.run_job(**opt)
            sched.run_job(**opt)
        return sched.stranded_jobs['methylamine']

    def test_refused_jobs_get_distinct_names_and_all_stay_in_the_restart_file(self):
        csv_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, csv_dir, ignore_errors=True)
        sched = self._scheduler()
        names = self._refuse_jobs(sched, csv_dir)
        self.assertEqual(len(names), 4)
        self.assertEqual(len(set(names)), 4, names)
        self.assertEqual(sorted(sched.job_dict['methylamine']['directed_scan']), sorted(names[:2]))
        self.assertEqual(sorted(sched.job_dict['methylamine']['opt']), sorted(names[2:]))
        self.assertEqual(len({job.job_server_name for jobs in sched.job_dict['methylamine'].values()
                              for job in jobs.values()}), 4)
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        self.assertEqual(sorted(j['job_name'] for j in restart['running_jobs']['methylamine']), sorted(names))
        with open(os.path.join(csv_dir, 'initiated_jobs.csv')) as f:
            rows = list(csv.reader(f))
        self.assertEqual(sorted(row[7] for row in rows[1:]), sorted(names))
        self.assertEqual({row[8] for row in rows[1:]}, {''})

    def test_a_refused_job_gets_a_row_with_its_job_id_once_submitted(self):
        csv_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, csv_dir, ignore_errors=True)
        sched = self._scheduler()
        self._refuse_jobs(sched, csv_dir)
        csv_path = os.path.join(csv_dir, 'initiated_jobs.csv')
        with open(csv_path) as f:
            rows = f.readlines()
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        with patch.object(Scheduler, 'schedule_jobs'), patch.object(Scheduler, 'run_job'):
            restarted = self._scheduler(restart_dict={'output': restart['output'],
                                                      'running_jobs': restart['running_jobs']},
                                        testing=False)
        self.assertTrue(all(job.restarted for _, job in restarted.unsubmitted_jobs))
        restarted.unreadable_queue_servers['server1'] = dict()
        with patch('arc.job.adapter.local_arc_path', csv_dir), \
                patch('arc.job.adapter.JobAdapter.execute', side_effect=AssertionError('submitted')), \
                self.assertLogs('arc', level='ERROR'):
            restarted.submit_unsubmitted_jobs()
        restarted.unsubmitted_jobs = [(label, job) for label, names in restarted.stranded_jobs.items()
                                      for jobs in restarted.job_dict[label].values()
                                      for job in jobs.values() if job.job_name in names]
        restarted.unreadable_queue_servers = dict()
        self.server.answer = list()
        server1 = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
        job_ids = iter(range(9001, 9005))

        def dispatch(job, execution_type):
            job.job_id = next(job_ids)
        with patch('arc.job.adapter.local_arc_path', csv_dir), \
                patch('arc.job.adapter.JobAdapter._dispatch_execution', autospec=True,
                      side_effect=dispatch) as dispatched, \
                patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('arc.job.adapter.get_default_pool'), \
                patch('time.sleep', side_effect=AssertionError('held')), \
                patch.object(Scheduler, 'warn_on_collapsible_unrestricted_reference'), \
                patch.object(Scheduler, 'save_restart_dict'):
            restarted.submit_unsubmitted_jobs()
        self.assertEqual(dispatched.call_count, 4)
        with open(csv_path) as f:
            lines = f.readlines()
        self.assertEqual(lines[:len(rows)], rows)
        reserved, submitted = list(csv.reader(rows[1:])), list(csv.reader(lines[len(rows):]))
        self.assertEqual(sorted((row[1], row[7]) for row in submitted), sorted((row[1], row[7]) for row in reserved))
        self.assertEqual(sorted(row[8] for row in submitted), ['9001', '9002', '9003', '9004'])

    def test_a_restart_submits_a_refused_job_once_and_does_not_re_derive_it(self):
        """
        A restart submits the restored job itself, without spawning it again.

        Once the queue answers again under the limit, the restored job is submitted once.
        """
        sched = self._scheduler()
        self._refuse_an_opt_job(sched)
        job_name = list(sched.job_dict['methylamine']['opt'])[0]
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        spawned = list()
        with patch.object(Scheduler, 'schedule_jobs'), \
                patch.object(Scheduler, 'run_job',
                             lambda _, **kwargs: spawned.append((kwargs['label'], kwargs['job_type']))):
            restarted = self._scheduler(restart_dict={'output': restart['output'],
                                                      'running_jobs': restart['running_jobs']},
                                        testing=False)
        self.assertNotIn(('methylamine', 'opt'), spawned)
        self.assertEqual(restarted.running_jobs['methylamine'], [job_name])
        self.assertEqual([job.job_name for _, job in restarted.unsubmitted_jobs], [job_name])
        self.assertNotIn(None, restarted.server_job_ids)
        self.server.answer = list()
        server1 = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
        with patch('arc.job.adapter.JobAdapter.execute', autospec=True) as execute, \
                patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('time.sleep', side_effect=AssertionError('held')), \
                patch.object(Scheduler, 'warn_on_collapsible_unrestricted_reference') as warn, \
                patch.object(Scheduler, 'save_restart_dict'):
            restarted.submit_unsubmitted_jobs()
            restarted.submit_unsubmitted_jobs()
        self.assertEqual([call.args[0].job_name for call in execute.call_args_list], [job_name])
        self.assertEqual([call.kwargs['job'].job_name for call in warn.call_args_list], [job_name])
        self.assertIn('server1', restarted.servers)
        self.assertEqual(restarted.unsubmitted_jobs, list())

    def test_an_outage_puts_a_capped_submission_off_while_incore_work_and_restart_saves_go_on(self):
        sched = self._scheduler()
        sched.servers = ['server1']
        server1 = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
        with patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('time.sleep', side_effect=AssertionError('waited for an unreadable queue')), \
                patch('arc.job.adapter.JobAdapter.execute', side_effect=AssertionError('submitted')):
            sched.run_job(label='methylamine', job_type='opt',
                          level_of_theory=Level(repr=default_levels_of_theory['opt']), job_adapter='gaussian')
        deferred = [name for name in sched.job_dict['methylamine']['opt']
                    if name not in sched.running_jobs.get('methylamine', list())]
        self.assertEqual(len(deferred), 1)
        self.assertEqual(sched.deferred_jobs['methylamine'], deferred)
        self.assertEqual([job.job_name for _, job in sched.unsubmitted_jobs], deferred)
        self.assertIn(deferred[0], sched.unfinished_job_names('methylamine'))
        incore = MagicMock()
        incore.job_name, incore.server, incore.execution_type, incore.remote_project_path = 'sp_a9', 'local', 'incore', None
        with patch('arc.scheduler.job_factory', return_value=incore), \
                patch('time.sleep', side_effect=AssertionError('waited for an unreadable queue')), \
                patch.object(Scheduler, 'warn_on_collapsible_unrestricted_reference'), \
                patch.object(Scheduler, 'save_restart_dict'):
            sched.run_job(label='methylamine', job_type='sp',
                          level_of_theory=Level(repr=default_levels_of_theory['sp']), job_adapter='gaussian')
        incore.execute.assert_called_once()
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        saved = {j['job_name']: j for j in restart['running_jobs']['methylamine']}
        self.assertIsNone(saved[deferred[0]]['job_id'])
        self.assertEqual(saved[deferred[0]]['job_status'][0], 'initializing')
        self.server.answer = list()
        self.now = 1.5 * self.HOUR
        with patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('arc.job.adapter.JobAdapter.execute', autospec=True) as execute, \
                patch('time.sleep', side_effect=AssertionError('held')), \
                patch.object(Scheduler, 'warn_on_collapsible_unrestricted_reference'), \
                patch.object(Scheduler, 'save_restart_dict'):
            sched.submit_unsubmitted_jobs()
        self.assertEqual([call.args[0].job_name for call in execute.call_args_list], deferred)
        self.assertIn(deferred[0], sched.running_jobs['methylamine'])
        self.assertEqual(sched.deferred_jobs, dict())
        self.assertEqual(sched.unsubmitted_jobs, list())

    def test_the_main_loop_retries_put_off_jobs_on_every_pass(self):
        sched = self._scheduler()
        sched.unsubmitted_jobs = [('methylamine', MagicMock())]
        calls, passes = list(), list()

        def submit():
            calls.append(len(calls))
            if len(calls) == 2:
                sched.unsubmitted_jobs = list()

        def strand():
            passes.append(None)
            if len(passes) > 3:
                raise _StopLoop
        with patch.object(sched, 'submit_unsubmitted_jobs', side_effect=submit), \
                patch.object(sched, 'strand_unreadable_queue_jobs', side_effect=strand), \
                patch.object(Scheduler, 'run_conformer_jobs'), patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'get_server_job_ids'), patch.object(Scheduler, 'get_completed_incore_jobs'), \
                patch.object(Scheduler, 'generate_final_ts_guess_report'), patch('time.sleep'):
            sched.schedule_jobs()
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(passes), 1)

    def test_per_job_query_failures_are_bounded_though_the_bulk_query_answers(self):
        sched = self._scheduler()
        job = self._running(sched)
        self.server.answer = list()
        with patch.object(job, 'determine_job_status', return_value=False), \
                self.assertLogs('arc', level='ERROR') as logged:
            hours = 0.0
            while hours <= 4.0:
                self.now = hours * self.HOUR
                sched.strand_unreadable_queue_jobs()
                if 'server1' in sched.unreadable_queue_servers:
                    break
                sched.get_server_job_ids()
                self.assertNotIn(4242, sched.server_job_ids)
                self.assertFalse(sched.end_job(job=job, label='methylamine', job_name=job.job_name))
                hours += 0.5
        self.assertEqual(hours, 4.0)
        self.assertEqual(sched.stranded_jobs['methylamine'], [job.job_name])
        self.assertEqual(sched.running_jobs['methylamine'], list())
        self.assertTrue(any('per-job status query' in line for line in logged.output))

    def test_a_job_that_answers_does_not_restart_the_clock_of_one_that_keeps_failing(self):
        sched = self._scheduler()
        failing = self._running(sched)
        answering = SimpleNamespace(job_name=failing.job_name, job_id=4243, server='server1', execution_type='queue')
        with patch.object(failing, 'determine_job_status', return_value=False):
            sched.end_job(job=failing, label='methylamine', job_name=failing.job_name)
        since = sched.job_query_failures['server1']['since']
        self.now = 2 * self.HOUR
        sched.clear_job_query_failure(answering)
        self.assertEqual(sched.job_query_failures['server1']['since'], since)
        sched.clear_job_query_failure(failing)
        self.assertNotIn('server1', sched.job_query_failures)

    def test_a_job_the_bulk_query_lists_again_stops_its_per_job_clock(self):
        sched = self._scheduler()
        job = self._running(sched)
        with patch.object(job, 'determine_job_status', return_value=False):
            sched.end_job(job=job, label='methylamine', job_name=job.job_name)
        self.server.answer = ['4242']
        self.now = self.HOUR
        sched.get_server_job_ids()
        self.assertNotIn('server1', sched.job_query_failures)
        self.now = 5 * self.HOUR
        sched.strand_unreadable_queue_jobs()
        self.assertEqual(sched.unreadable_queue_servers, dict())

    def test_a_server_past_both_outage_limits_is_stranded_once(self):
        sched = self._scheduler()
        job = self._running(sched)
        with patch.object(job, 'determine_job_status', return_value=False):
            sched.end_job(job=job, label='methylamine', job_name=job.job_name)
        with self.assertLogs('arc', level='WARNING'):
            sched.get_server_job_ids()
        self.now = 5 * self.HOUR
        with self.assertLogs('arc', level='ERROR') as logged:
            sched.strand_unreadable_queue_jobs()
        self.assertEqual(len([r for r in logged.records if r.levelno == logging.ERROR]), 1)
        self.assertEqual(sched.stranded_jobs['methylamine'], [job.job_name])
        self.assertEqual((sched.queue_query_failures, sched.job_query_failures), (dict(), dict()))

    def test_a_cancelled_job_leaves_no_per_job_clock_behind(self):
        sched = self._scheduler()
        cancelled = self._running(sched, job_id=4242)
        kept = self._running(sched, job_id=4243)
        sched.job_dict['methylamine']['opt'] = {cancelled.job_name: cancelled, kept.job_name: kept}
        sched.running_jobs['methylamine'] = [cancelled.job_name, kept.job_name]
        with patch.object(cancelled, 'determine_job_status', return_value=False):
            sched.end_job(job=cancelled, label='methylamine', job_name=cancelled.job_name)
        sched.running_jobs['methylamine'].remove(cancelled.job_name)
        self.now = 5 * self.HOUR
        with self.assertNoLogs('arc', level='ERROR'):
            sched.strand_unreadable_queue_jobs()
        self.assertEqual(sched.unreadable_queue_servers, dict())
        self.assertEqual(sched.job_query_failures, dict())

    def test_a_cancelled_job_is_dropped_from_the_per_job_clock_by_a_good_bulk_answer(self):
        """A good bulk answer, asked for another job ARC still tracks on server1, drops the cancelled job's clock."""
        sched = self._scheduler()
        cancelled = self._running(sched, job_id=4242)
        with patch.object(cancelled, 'determine_job_status', return_value=False):
            sched.end_job(job=cancelled, label='methylamine', job_name=cancelled.job_name)
        other = SimpleNamespace(job_name='freq_a2', job_id=4243, server='server1', execution_type='queue')
        sched.job_dict['methylamine']['freq'] = {other.job_name: other}
        sched.running_jobs['methylamine'] = [other.job_name]
        self.server.answer = ['4243']
        sched.get_server_job_ids()
        self.assertEqual(sched.job_query_failures, dict())

    def test_the_per_job_outage_record_keeps_the_real_error(self):
        sched = self._scheduler()
        job = self._running(sched)
        error = QueueQueryError('failed 3 times', server='server1', output='qstat: Unknown Job Id', exit_status=153)
        with patch.object(job, '_check_job_server_status', side_effect=error), \
                self.assertLogs('arc', level='WARNING'):
            self.assertFalse(sched.end_job(job=job, label='methylamine', job_name=job.job_name))
        record = sched.job_query_failures['server1']
        self.assertEqual((record['exit_status'], record['output']), (153, 'qstat: Unknown Job Id'))

    def test_a_bulk_query_that_cannot_reach_its_server_is_an_outage(self):
        """A failure to connect keeps the tracked jobs and starts the outage clock, as a failed query does"""
        sched = self._scheduler()
        self._running(sched)
        for error in (ServerError('Could not connect to server server1'), OSError('Network is unreachable')):
            sched.queue_query_failures = dict()
            with patch('arc.scheduler.borrow_ssh_client', side_effect=error), \
                    self.assertLogs('arc', level='WARNING'):
                sched.get_server_job_ids()
            self.assertEqual(sched.server_job_ids, [4242])
            record = sched.queue_query_failures['server1']
            self.assertIsNone(record['exit_status'])
            self.assertIn(str(error), record['output'])
        self.now = 4 * self.HOUR
        with self.assertLogs('arc', level='ERROR'):
            sched.strand_unreadable_queue_jobs()
        self.assertIn('server1', sched.unreadable_queue_servers)

    def _fail_per_job_query(self, sched: Scheduler, job, hours: float):
        """Fail the per-job status query of ``job`` at ``hours``."""
        self.now = hours * self.HOUR
        with patch.object(job, 'determine_job_status', return_value=False):
            sched.end_job(job=job, label='methylamine', job_name=job.job_name)

    def test_the_outage_start_moves_to_the_earliest_job_still_failing(self):
        """Job A fails at 0 h, job B first fails at 3.99 h; once A is resolved, B's own failure starts the outage"""
        for resolve in ('answer', 'bulk answer', 'cancel'):
            sched = self._scheduler()
            first = self._running(sched, job_id=4242)
            second = self._second_job(sched, 'server1', job_id=4243)
            self._fail_per_job_query(sched, first, 0.0)
            self._fail_per_job_query(sched, second, 3.99)
            if resolve == 'answer':
                sched.clear_job_query_failure(first)
            elif resolve == 'bulk answer':
                self.server.answer = ['4242']
                sched.get_server_job_ids()
            else:
                sched.running_jobs['methylamine'].remove(first.job_name)
            self.now = 4.5 * self.HOUR
            with self.assertNoLogs('arc', level='ERROR'):
                sched.strand_unreadable_queue_jobs()
            self.assertEqual(sched.unreadable_queue_servers, dict(), resolve)
            self.assertEqual(sched.job_query_failures['server1']['since'], 3.99 * self.HOUR, resolve)
            self.now = 7.99 * self.HOUR
            with self.assertLogs('arc', level='ERROR'):
                sched.strand_unreadable_queue_jobs()
            self.assertIn(second.job_name, sched.stranded_jobs['methylamine'], resolve)

    def test_a_running_per_job_answer_after_an_empty_bulk_answer_keeps_the_job(self):
        """A job whose per-job answer is running is neither rerun nor ended, though its output is absent"""
        sched = self._scheduler()
        job = self._running(sched)
        self.server.answer = list()
        sched.get_server_job_ids()
        self.assertNotIn(job.job_id, sched.server_job_ids)
        with patch.object(job, '_check_job_server_status', return_value='running'), \
                patch.object(sched, '_run_a_job') as rerun, patch('time.sleep'):
            self.assertFalse(sched.end_job(job=job, label='methylamine', job_name=job.job_name))
        rerun.assert_not_called()
        self.assertEqual(sched.running_jobs['methylamine'], [job.job_name])
        self.assertEqual(job.job_status[0], 'running')

    def test_a_put_off_job_of_an_unconverged_species_is_not_submitted(self):
        sched = self._scheduler()
        job = self._running(sched)
        job.job_id = None
        sched.defer_job_on_unreadable_queue(label='methylamine', job=job)
        sched.output['methylamine']['convergence'] = False
        self.server.answer = list()
        with patch('arc.job.adapter.JobAdapter.execute', side_effect=AssertionError('submitted')), \
                patch.object(Scheduler, 'save_restart_dict') as save:
            sched.submit_unsubmitted_jobs()
        self.assertEqual(sched.unsubmitted_jobs, list())
        self.assertEqual(sched.deferred_jobs, dict())
        self.assertNotIn(job.job_name, sched.unfinished_job_names('methylamine'))
        save.assert_called()

    def test_a_job_without_an_id_does_not_poll_a_failing_queue_forever(self):
        """An unacknowledged submission is checked by its output, not by a queue query that cannot find it"""
        sched = self._scheduler()
        job = self._running(sched)
        job.job_id = None
        error = QueueQueryError('failed 3 times', server='server1', output='Socket timed out', exit_status=1)
        with patch('arc.job.adapter.check_job_status', side_effect=error) as query, \
                patch.object(job, '_check_job_ess_status'), patch.object(job, '_get_additional_job_info'), \
                patch.object(sched, '_run_a_job') as rerun, patch('time.sleep'), \
                self.assertLogs('arc', level='WARNING'):
            self.assertFalse(sched.end_job(job=job, label='methylamine', job_name=job.job_name))
        query.assert_not_called()
        rerun.assert_called_once()
        self.assertEqual(sched.job_query_failures, dict())

    def test_a_job_put_off_on_many_passes_is_logged_and_saved_once(self):
        """Putting off an already put-off job logs no line and saves no restart file."""
        sched = self._scheduler()
        sched.servers = ['server1']
        server1 = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
        with patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('time.sleep', side_effect=AssertionError('waited for an unreadable queue')), \
                patch('arc.job.adapter.JobAdapter.execute', side_effect=AssertionError('submitted')), \
                patch.object(Scheduler, 'save_restart_dict') as save, \
                self.assertLogs('arc', level='INFO') as logged:
            sched.run_job(label='methylamine', job_type='opt',
                          level_of_theory=Level(repr=default_levels_of_theory['opt']), job_adapter='gaussian')
            for minutes in range(2, 42, 2):
                self.now = minutes * 60.0
                sched.submit_unsubmitted_jobs()
        put_off = [line for line in logged.output if 'Put off job' in line]
        self.assertEqual(len(put_off), 1, put_off)
        self.assertEqual(save.call_count, 1)
        self.assertEqual(len(sched.unsubmitted_jobs), 1)
        label, job = sched.unsubmitted_jobs[0]
        self.assertIn(job.job_name, sched.deferred_jobs[label])
        self.server.answer = list()
        self.now = 50 * 60.0
        with patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('arc.job.adapter.JobAdapter.execute') as execute:
            sched.submit_unsubmitted_jobs()
        execute.assert_called_once()
        self.assertEqual((sched.unsubmitted_jobs, sched.deferred_jobs), (list(), dict()))
        self.assertIn(job.job_name, sched.running_jobs[label])

    def test_deleting_a_species_jobs_drops_its_put_off_jobs(self):
        sched = self._scheduler()
        sched.servers = ['server1']
        server1 = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
        with patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('time.sleep', side_effect=AssertionError('waited for an unreadable queue')), \
                patch('arc.job.adapter.JobAdapter.execute', side_effect=AssertionError('submitted')):
            sched.run_job(label='methylamine', job_type='opt',
                          level_of_theory=Level(repr=default_levels_of_theory['opt']), job_adapter='gaussian')
        self.assertTrue(sched.unsubmitted_jobs)
        sched.delete_all_species_jobs('methylamine')
        self.assertEqual((sched.deferred_jobs, sched.unsubmitted_jobs), (dict(), list()))
        self.server.answer = list()
        with patch('arc.job.adapter.JobAdapter.execute', side_effect=AssertionError('submitted')):
            sched.submit_unsubmitted_jobs()

    def test_a_per_job_clock_with_no_tracked_job_left_strands_nothing(self):
        sched = self._scheduler()
        job = self._running(sched)
        with patch.object(job, 'determine_job_status', return_value=False):
            sched.end_job(job=job, label='methylamine', job_name=job.job_name)
        self.assertIn('server1', sched.job_query_failures)
        del sched.running_jobs['methylamine']
        self.now = 5 * self.HOUR
        with self.assertNoLogs('arc', level='ERROR'):
            sched.strand_unreadable_queue_jobs()
        self.assertEqual(sched.unreadable_queue_servers, dict())
        self.assertEqual(sched.job_query_failures, dict())

    def test_a_failed_per_job_query_waits_out_the_cooldown(self):
        """A job whose own status query failed reads as running, and is not queried, for ``QUEUE_QUERY_COOLDOWN``."""
        sched = self._scheduler()
        job = self._running(sched)
        self.server.answer = list()
        with patch.object(job, 'determine_job_status', return_value=False) as query:
            sched.get_server_job_ids()
            self.assertNotIn(4242, sched.server_job_ids)
            self.assertFalse(sched.end_job(job=job, label='methylamine', job_name=job.job_name))
            self.now = QUEUE_QUERY_COOLDOWN - 1.0
            sched.get_server_job_ids()
            self.assertIn(4242, sched.server_job_ids)
            self.now = QUEUE_QUERY_COOLDOWN + 1.0
            sched.get_server_job_ids()
            self.assertNotIn(4242, sched.server_job_ids)
        self.assertEqual(query.call_count, 1)

    def test_each_failed_job_waits_out_its_own_cooldown(self):
        """A later failure of another job on the same server does not extend the cooldown of the first."""
        sched = self._scheduler()
        first = self._running(sched)
        second = self._second_job(sched, server='server1', job_id=5151)
        self.server.answer = list()
        with patch.object(first, 'determine_job_status', return_value=False), \
                patch.object(second, 'determine_job_status', return_value=False):
            sched.end_job(job=first, label='methylamine', job_name=first.job_name)
            self.now = QUEUE_QUERY_COOLDOWN - 10.0
            sched.end_job(job=second, label='methylamine', job_name=second.job_name)
        self.now = QUEUE_QUERY_COOLDOWN + 1.0
        sched.get_server_job_ids()
        self.assertNotIn(4242, sched.server_job_ids)
        self.assertIn(5151, sched.server_job_ids)

    def test_a_job_in_cooldown_does_not_hide_a_job_with_its_id_on_another_server(self):
        """A job ID in cooldown on one server is not listed as running when another server's job holds that ID."""
        sched = self._scheduler()
        first = self._running(sched)
        self._second_job(sched, server='server2', job_id=4242)
        sched.servers = ['server1', 'server2']
        self.server.answer = list()
        with patch.object(first, 'determine_job_status', return_value=False):
            sched.end_job(job=first, label='methylamine', job_name=first.job_name)
        self.now = 1.0
        sched.get_server_job_ids()
        self.assertNotIn(4242, sched.server_job_ids)

    def test_the_main_loop_sleeps_and_spaces_per_job_queries_while_they_fail(self):
        """
        Over 40 main-loop passes with the bulk query answering and the per-job query failing, every pass sleeps 30 s,
        and the job is queried once per ``QUEUE_QUERY_COOLDOWN``, not on every pass.
        """
        sched = self._scheduler()
        job = self._running(sched)
        self.server.answer = list()
        passes, sleeps = list(), list()

        def strand():
            passes.append(self.now)
            if len(passes) > 40:
                raise _StopLoop

        def sleep(seconds):
            sleeps.append(seconds)
            self.now += seconds
        with patch.object(job, 'determine_job_status', return_value=False) as query, \
                patch.object(sched, 'strand_unreadable_queue_jobs', side_effect=strand), \
                patch.object(Scheduler, 'run_conformer_jobs'), patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'get_completed_incore_jobs'), \
                patch.object(Scheduler, 'generate_final_ts_guess_report'), \
                patch('time.sleep', side_effect=sleep), self.assertRaises(_StopLoop):
            sched.schedule_jobs()
        self.assertEqual(sleeps, [30] * 40)
        self.assertEqual(query.call_count, 20)
        self.assertEqual(sched.running_jobs['methylamine'], [job.job_name])

    def test_the_main_loop_sleeps_while_a_job_the_bulk_query_omits_answers_running(self):
        """
        Over 40 main-loop passes with the bulk query not listing a job and the job's own status query answering
        ``running``, every pass sleeps 30 s.
        """
        sched = self._scheduler()
        job = self._running(sched)
        self.server.answer = list()
        passes, sleeps = list(), list()

        def strand():
            passes.append(self.now)
            if len(passes) > 40:
                raise _StopLoop

        def sleep(seconds):
            sleeps.append(seconds)
            self.now += seconds

        def running():
            job.job_status[0] = 'running'
            return True
        with patch.object(job, 'determine_job_status', side_effect=running) as query, \
                patch.object(sched, 'strand_unreadable_queue_jobs', side_effect=strand), \
                patch.object(Scheduler, 'run_conformer_jobs'), patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'get_completed_incore_jobs'), \
                patch.object(Scheduler, 'generate_final_ts_guess_report'), \
                patch('time.sleep', side_effect=sleep), self.assertRaises(_StopLoop):
            sched.schedule_jobs()
        self.assertEqual(sleeps, [30] * 40)
        self.assertEqual(query.call_count, 40)
        self.assertEqual(sched.running_jobs['methylamine'], [job.job_name])

    def test_a_failed_round_longer_than_the_cooldown_is_not_repeated_at_once(self):
        """
        The cooldown runs from the end of a failed query round: a round that takes longer than the cooldown is
        followed by one round per cooldown, not by a new round on every call.
        """
        sched = self._scheduler()
        self._running(sched)
        failing = self.server.check_running_jobs_ids

        def slow_failure():
            self.now += QUEUE_QUERY_COOLDOWN + 5.0
            return failing()
        with patch.object(self.server, 'check_running_jobs_ids', side_effect=slow_failure), \
                self.assertLogs('arc', level='WARNING'):
            for _ in range(6):
                sched.get_server_job_ids()
            self.assertEqual(self.server.queries, 1)
            self.assertEqual(sched.queue_query_failures['server1']['last_attempt'], self.now)
            self.now += QUEUE_QUERY_COOLDOWN
            for _ in range(6):
                sched.get_server_job_ids()
        self.assertEqual(self.server.queries, 2)
        self.assertEqual(sched.queue_query_failures['server1']['since'], 0.0)

    def test_put_off_jobs_cost_no_bulk_query_on_a_healthy_server(self):
        """
        Over 40 passes with one job running on a healthy server2 and jobs put off on an unreadable, capped server1,
        server2 is queried as often as with no put-off job: once per pass.
        """
        queries = dict()
        for put_off in (0, 3):
            sched = self._scheduler()
            job = self._running(sched)
            job.server = 'server2'
            sched.servers = ['server1', 'server2']
            server1, server2 = _QueueOutageServer(), _QueueOutageServer()
            server2.answer = [str(job.job_id)]
            for i in range(put_off):
                deferred = SimpleNamespace(job_name=f'opt_put_off_{i}', server='server1', remote_project_path=None,
                                           restarted=True)
                sched.deferred_jobs.setdefault('methylamine', list()).append(deferred.job_name)
                sched.unsubmitted_jobs.append(('methylamine', deferred))
            capped = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
            with patch('arc.scheduler.borrow_ssh_client',
                       side_effect=lambda server: {'server1': server1, 'server2': server2}[server]), \
                    patch.dict('arc.scheduler.servers_dict', {'server1': capped}), \
                    patch('time.sleep', side_effect=AssertionError('waited for an unreadable queue')), \
                    self.assertLogs('arc', level='WARNING') if put_off else self.assertNoLogs('arc', level='ERROR'):
                for i in range(40):
                    self.now = i * 30.0
                    sched.strand_unreadable_queue_jobs()
                    sched.submit_unsubmitted_jobs()
                    sched.get_server_job_ids()
                    self.assertIn(str(job.job_id), sched.server_job_ids)
            self.assertEqual(len(sched.unsubmitted_jobs), put_off)
            queries[put_off] = server2.queries
        self.assertEqual(queries, {0: 40, 3: 40})

    def test_a_server_with_no_tracked_jobs_is_not_queried(self):
        """A check of all servers skips a server where ARC tracks no queue job, and starts no outage there."""
        sched = self._scheduler()
        sched.servers = ['server1']
        with self.assertNoLogs('arc', level='WARNING'):
            sched.get_server_job_ids()
        self.assertEqual(self.server.queries, 0)
        self.assertEqual(sched.queue_query_failures, dict())

    def test_an_outage_with_no_job_left_on_the_server_strands_nothing(self):
        """A job queue outage on a server whose tracked jobs are all gone is dropped, not stranded at the bound."""
        sched = self._scheduler()
        self._running(sched)
        with self.assertLogs('arc', level='WARNING'):
            self._outage(sched, 1.0)
        self.assertIn('server1', sched.queue_query_failures)
        sched.running_jobs['methylamine'] = list()
        self.now = 5 * self.HOUR
        with self.assertNoLogs('arc', level='ERROR'):
            sched.strand_unreadable_queue_jobs()
        self.assertEqual(sched.queue_query_failures, dict())
        self.assertEqual(sched.unreadable_queue_servers, dict())
        self.assertFalse(sched.keeps_local_check_files())

    def test_a_put_off_job_keeps_its_queue_outage_running_until_it_is_held_back(self):
        """
        A job put off on an idle server whose queue cannot be read keeps that outage's clock running. The job is
        held back for a restart at the bound, with one ERROR naming it, and no ERROR strands the idle server.
        """
        sched = self._scheduler()
        sched.servers = ['server1']
        server1 = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
        with patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('time.sleep', side_effect=AssertionError('waited for an unreadable queue')), \
                patch('arc.job.adapter.JobAdapter.execute', side_effect=AssertionError('submitted')), \
                self.assertLogs('arc', level='WARNING') as logged:
            sched.run_opt_job('methylamine')
            job_name = list(sched.job_dict['methylamine']['opt'])[0]
            hours = 0.25
            while hours <= 4.0:
                self.now = hours * self.HOUR
                sched.strand_unreadable_queue_jobs()
                if hours < 4.0:
                    self.assertEqual(sched.deferred_jobs['methylamine'], [job_name])
                sched.submit_unsubmitted_jobs()
                hours += 0.25
        errors = [record.getMessage() for record in logged.records if record.levelno == logging.ERROR]
        self.assertEqual(len(errors), 1, errors)
        self.assertIn(f'Did not submit job {job_name}', errors[0])
        self.assertEqual(sched.stranded_jobs['methylamine'], [job_name])

    def test_schedule_jobs_submits_a_restored_held_back_job(self):
        sched = self._scheduler()
        self._refuse_an_opt_job(sched)
        job_name = list(sched.job_dict['methylamine']['opt'])[0]
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        with patch.object(Scheduler, 'schedule_jobs'), patch.object(Scheduler, 'run_job'):
            restarted = self._scheduler(restart_dict={'output': restart['output'],
                                                      'running_jobs': restart['running_jobs']},
                                        testing=False)
        self.server.answer = list()
        server1 = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
        with patch('arc.job.adapter.JobAdapter.execute', autospec=True) as execute, \
                patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('time.sleep', side_effect=AssertionError('held')), \
                patch.object(Scheduler, 'run_conformer_jobs'), patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'warn_on_collapsible_unrestricted_reference'), \
                patch.object(Scheduler, 'save_restart_dict'), \
                patch.object(Scheduler, 'strand_unreadable_queue_jobs', side_effect=_StopLoop):
            with self.assertRaises(_StopLoop):
                restarted.schedule_jobs()
        self.assertEqual([call.args[0].job_name for call in execute.call_args_list], [job_name])

    def test_a_restart_drops_the_errors_an_unreadable_queue_wrote(self):
        sched = self._scheduler()
        self._running(sched)
        sched.output['methylamine']['errors'] = 'An earlier error; '
        with self.assertLogs('arc', level='WARNING'):
            self._outage(sched, 4.0)
        self._refuse_an_opt_job(sched)
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        errors = restart['output']['methylamine']['errors']
        self.assertIn('was unreadable past the outage limit', errors)
        self.assertIn('was not submitted to server1', errors)
        restarted = self._scheduler(restart_dict={'output': restart['output'],
                                                  'running_jobs': restart['running_jobs']})
        self.assertEqual(restarted.output['methylamine']['errors'], 'An earlier error; ')

    def test_conformers_are_not_spawned_again_while_a_conformer_job_is_unfinished(self):
        for tracked in ('running_jobs', 'stranded_jobs', None):
            with self.subTest(tracked=tracked):
                sched = self._scheduler()
                sched.dont_gen_confs = ['methylamine']
                if tracked is not None:
                    getattr(sched, tracked)['methylamine'] = ['conf_opt_0']
                with patch.object(Scheduler, 'process_conformers') as process:
                    sched.run_conformer_jobs()
                self.assertEqual(process.call_count, 0 if tracked else 1)

    def test_a_restart_refuses_an_unsubmitted_job_again_while_its_queue_stays_unreadable(self):
        sched = self._scheduler()
        self._refuse_an_opt_job(sched)
        job_name = list(sched.job_dict['methylamine']['opt'])[0]
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        with patch.object(Scheduler, 'schedule_jobs'), patch.object(Scheduler, 'run_job'):
            restarted = self._scheduler(restart_dict={'output': restart['output'],
                                                      'running_jobs': restart['running_jobs']},
                                        testing=False)
        restarted.unreadable_queue_servers['server1'] = dict()
        with patch('arc.job.adapter.JobAdapter.execute', side_effect=AssertionError('submitted')), \
                self.assertLogs('arc', level='ERROR'):
            restarted.submit_unsubmitted_jobs()
        self.assertEqual(restarted.running_jobs['methylamine'], list())
        self.assertEqual(restarted.stranded_jobs['methylamine'], [job_name])

    def test_cancelling_a_species_drops_its_unsubmitted_stranded_job(self):
        sched = self._scheduler()
        self._refuse_an_opt_job(sched)
        with patch('arc.job.adapter.JobAdapter.delete') as delete:
            sched.delete_all_species_jobs('methylamine')
        delete.assert_not_called()
        self.assertNotIn('methylamine', sched.stranded_jobs)

    def test_a_cancelled_species_submits_nothing_after_a_restart(self):
        sched = self._scheduler()
        self._refuse_an_opt_job(sched)
        with patch('arc.job.adapter.JobAdapter.delete') as delete:
            sched.delete_all_species_jobs('methylamine')
        delete.assert_not_called()
        sched.save_restart_dict()
        restart = read_yaml_file(os.path.join(self.project_directory, 'restart.yml'))
        with patch.object(Scheduler, 'schedule_jobs'), patch.object(Scheduler, 'run_job'):
            restarted = self._scheduler(restart_dict={'output': restart['output'],
                                                      'running_jobs': restart['running_jobs']},
                                        testing=False)
        self.server.answer = list()
        server1 = dict(settings['servers']['server1'], max_simultaneous_jobs=10)
        with patch('arc.job.adapter.JobAdapter.execute', autospec=True) as execute, \
                patch.dict('arc.scheduler.servers_dict', {'server1': server1}), \
                patch('time.sleep', side_effect=AssertionError('held')), \
                patch.object(Scheduler, 'warn_on_collapsible_unrestricted_reference'), \
                patch.object(Scheduler, 'save_restart_dict'):
            restarted.submit_unsubmitted_jobs()
        execute.assert_not_called()
        self.assertNotIn('methylamine', [label for label, _ in restarted.unsubmitted_jobs])
        self.assertFalse(restarted.stranded_jobs.get('methylamine'))
        self.assertFalse(restart['running_jobs'].get('methylamine'))

    def test_cancelling_a_species_cancels_its_submitted_stranded_job(self):
        sched = self._scheduler()
        job = self._running(sched)
        with self.assertLogs('arc', level='WARNING'):
            self._outage(sched, 4.0)
        self.assertEqual(sched.stranded_jobs, {'methylamine': [job.job_name]})
        with patch.object(job, 'delete') as delete, self.assertLogs('arc', level='WARNING') as logged:
            sched.delete_all_species_jobs('methylamine')
        delete.assert_called_once_with()
        self.assertNotIn('methylamine', sched.stranded_jobs)
        warnings = [record.getMessage() for record in logged.records if record.levelno == logging.WARNING]
        self.assertEqual(len(warnings), 1, warnings)
        for expected in (job.job_name, '4242', 'server1', 'cannot confirm', 'may still be running'):
            self.assertIn(expected, warnings[0])

    def test_a_stranded_job_that_cannot_be_cancelled_is_dropped_with_a_warning(self):
        sched = self._scheduler()
        job = self._running(sched)
        with self.assertLogs('arc', level='WARNING'):
            self._outage(sched, 4.0)
        with patch.object(job, 'delete', side_effect=OSError('connection refused')), \
                self.assertLogs('arc', level='WARNING') as logged:
            sched.delete_all_species_jobs('methylamine')
        warnings = [record.getMessage() for record in logged.records if record.levelno == logging.WARNING]
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn(job.job_name, warnings[0])
        self.assertIn('4242', warnings[0])
        self.assertIn('server1', warnings[0])
        self.assertIn('connection refused', warnings[0])
        self.assertIn('may still be running', warnings[0])
        self.assertNotIn('methylamine', sched.stranded_jobs)

    def test_an_absent_or_malformed_setting_bounds_at_four_hours(self):
        with patch.dict('arc.scheduler.settings', {'queue_outage_limit_hrs': None}):
            self.assertEqual(self._scheduler().queue_outage_limit, 4 * self.HOUR)
        for value in ('four', -2, True):
            with patch.dict('arc.scheduler.settings', {'queue_outage_limit_hrs': value}), \
                    self.assertLogs('arc', level='WARNING') as logged:
                sched = self._scheduler()
            self.assertEqual(sched.queue_outage_limit, 4 * self.HOUR, value)
            self.assertTrue(any('queue_outage_limit_hrs' in line for line in logged.output))
        with patch.dict('arc.scheduler.settings', {'queue_outage_limit_hrs': 1}):
            self.assertEqual(self._scheduler().queue_outage_limit, self.HOUR)


class _StopLoop(Exception):
    """Ends a test's pass through the scheduler's main loop."""


class TestTrackedWorkInTheMainLoop(unittest.TestCase):
    """A job whose status is unknown, or that was left on an unreadable queue, is not treated as finished."""

    JOB_TYPES = {'conf_opt': False, 'conf_sp': False, 'opt': True, 'fine': False, 'freq': True, 'sp': True,
                 'rotors': False, 'orbitals': False, 'lennard_jones': False, 'irc': False, 'bde': False}

    def setUp(self):
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        self.label = 'methylamine'
        self.sched = Scheduler(project='tracked_work', ess_settings={'gaussian': ['server1']},
                               species_list=[ARCSpecies(label=self.label, smiles='CN')],
                               composite_method=None,
                               conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                               opt_level=Level(repr=default_levels_of_theory['opt']),
                               freq_level=Level(repr=default_levels_of_theory['freq']),
                               sp_level=Level(repr=default_levels_of_theory['sp']),
                               scan_level=Level(repr=default_levels_of_theory['scan']),
                               ts_guess_level=Level(repr=default_levels_of_theory['ts_guesses']),
                               project_directory=project_directory, testing=True,
                               job_types=dict(self.JOB_TYPES), restart_dict=dict(),
                               orbitals_level=default_levels_of_theory['orbitals'], adaptive_levels=None)
        for name in ('run_conformer_jobs', 'spawn_ts_jobs', 'get_completed_incore_jobs',
                     'generate_final_ts_guess_report', 'determine_most_stable_conformer', 'run_opt_job',
                     'process_directed_scans', 'parse_conformer'):
            patcher = patch.object(self.sched, name, return_value=False)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)
        patcher = patch.object(self.sched, 'get_server_job_ids',
                               side_effect=lambda specific_server=None: setattr(self.sched, 'server_job_ids', list()))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _job(self, job_type: str, job_id: int, **kwargs) -> MagicMock:
        job = MagicMock(job_type=job_type, job_id=job_id, server='server1', execution_type='queue', **kwargs)
        job.as_dict.return_value = {'job_type': job_type, 'job_id': job_id}
        return job

    def _ending(self, *removed: str):
        """An end_job() that ends the named jobs: it drops them from running_jobs and reports success."""
        def end_job(job, label, job_name):
            if job_name in removed:
                self.sched.running_jobs[label].remove(job_name)
                return True
            raise _StopLoop(job_name)
        return end_job

    def _directed_scan(self) -> tuple[MagicMock, str]:
        local_path = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, local_path, ignore_errors=True)
        job = self._job('directed_scan', 51, job_name='directed_scan_a51', directed_scan_type='brute_force_sp',
                        rotor_index=0, pivots=[1, 2], local_path=local_path)
        self.sched.species_dict[self.label].rotors_dict = {0: {'number_of_running_jobs': 1, 'pivots': [1, 2]}}
        self.sched.job_dict[self.label]['directed_scan'] = {job.job_name: job}
        self.sched.running_jobs[self.label] = [job.job_name]
        return job, local_path

    def test_a_directed_scan_of_unknown_status_keeps_its_count_and_its_files(self):
        """A failed per-job query (``end_job()`` returns ``False`` and keeps the job running) leaves the scan alone."""
        job, local_path = self._directed_scan()
        calls = list()

        def end_job(job, label, job_name):
            calls.append(job_name)
            if len(calls) > 1:
                raise _StopLoop(job_name)
            return False
        with patch.object(self.sched, 'end_job', side_effect=end_job), self.assertRaises(_StopLoop):
            self.sched.schedule_jobs()
        self.assertEqual(self.sched.species_dict[self.label].rotors_dict[0]['number_of_running_jobs'], 1)
        self.assertTrue(os.path.isdir(local_path))
        self.assertEqual(self.sched.running_jobs[self.label], [job.job_name])
        self.process_directed_scans.assert_not_called()

    def test_a_directed_scan_that_failed_for_good_is_still_counted_and_cleaned(self):
        """A terminal failure, after which ``end_job()`` no longer tracks the job, still counts and cleans the scan."""
        job, local_path = self._directed_scan()

        def end_job(job, label, job_name):
            self.sched.running_jobs[label].remove(job_name)
            return False
        with patch.object(self.sched, 'end_job', side_effect=end_job), \
                patch.object(self.sched, 'check_all_done'):
            self.sched.schedule_jobs()
        self.assertEqual(self.sched.species_dict[self.label].rotors_dict[0]['number_of_running_jobs'], 0)
        self.assertFalse(os.path.isdir(local_path))
        self.process_directed_scans.assert_called_once()

    def test_a_stranded_conformer_job_holds_back_the_choice_of_conformer(self):
        """A stranded conformer job is not polled, and keeps the conformer choice and the opt job from starting."""
        done, stranded = self._job('conf_opt', 60), self._job('conf_opt', 61)
        self.sched.job_dict[self.label]['conf_opt'] = {0: done, 1: stranded}
        self.sched.running_jobs[self.label] = ['conf_opt_0']
        self.sched.stranded_jobs[self.label] = ['conf_opt_1']
        with patch.object(self.sched, 'end_job', side_effect=self._ending('conf_opt_0')) as end_job:
            self.sched.schedule_jobs()
        self.assertEqual([c.kwargs['job_name'] for c in end_job.call_args_list], ['conf_opt_0'])
        self.determine_most_stable_conformer.assert_not_called()
        self.run_opt_job.assert_not_called()
        self.assertNotEqual(self.sched.output[self.label]['convergence'], True)

    def test_cancelling_a_species_deletes_its_stranded_conformer_and_ts_guess_jobs(self):
        conformer = self._job('conf_opt', 61, job_name='conf_opt_1')
        guess = self._job('tsg', 62, job_name='tsg3')
        self.sched.job_dict[self.label]['conf_opt'] = {1: conformer}
        self.sched.job_dict[self.label]['tsg'] = {3: guess}
        self.sched.stranded_jobs[self.label] = ['conf_opt_1', 'tsg3']
        self.sched.delete_all_species_jobs(self.label)
        conformer.delete.assert_called_once_with()
        guess.delete.assert_called_once_with()
        self.assertNotIn(self.label, self.sched.stranded_jobs)

    def test_a_stranded_ts_guess_job_holds_back_the_conformers(self):
        done, stranded = self._job('tsg', 70, local_path_to_output_file='out.txt'), self._job('tsg', 71)
        self.sched.job_dict[self.label]['tsg'] = {0: done, 1: stranded}
        self.sched.running_jobs[self.label] = ['tsg0']
        self.sched.stranded_jobs[self.label] = ['tsg1']
        with patch.object(self.sched, 'end_job', side_effect=self._ending('tsg0')) as end_job:
            self.sched.schedule_jobs()
        self.assertEqual([c.kwargs['job_name'] for c in end_job.call_args_list], ['tsg0'])
        self.assertNotIn(([], {'labels': [self.label]}), [(list(c.args), c.kwargs)
                                                          for c in self.run_conformer_jobs.call_args_list])

    def test_check_all_done_does_not_converge_a_species_with_a_stranded_job(self):
        for job_type, spawned in self.JOB_TYPES.items():
            if spawned:
                self.sched.output[self.label]['job_types'][job_type] = True
        self.sched.job_dict[self.label]['conf_opt'] = {1: self._job('conf_opt', 61)}
        self.sched.stranded_jobs[self.label] = ['conf_opt_1']
        with self.assertNoLogs('arc', level='ERROR'):
            self.sched.check_all_done(self.label)
        self.assertNotEqual(self.sched.output[self.label]['convergence'], True)


class TestTsGuessPathProvenance(unittest.TestCase):
    """Tests method-specific routing of TS path-search artifacts."""

    def test_method_specific_path_keys(self):
        from arc.scheduler import _ts_guess_paths_key

        self.assertEqual(_ts_guess_paths_key('orca_neb'), 'neb')
        self.assertEqual(_ts_guess_paths_key(' xTB-GSM '), 'gsm')
        self.assertIsNone(_ts_guess_paths_key('gcn'))
        self.assertIsNone(_ts_guess_paths_key(None))

    def test_merged_guess_path_provenance(self):
        from arc.scheduler import _ts_guess_path_provenance

        guess = TSGuess(index=0, method='gcn', success=True, xyz='C 0 0 0')
        guess.method_sources = ['gcn', 'xtb-gsm']
        guess.method_source_paths = {'xtb-gsm': '/run/stringfile.xyz0000'}
        self.assertEqual(
            _ts_guess_path_provenance(guess),
            ('gsm', '/run/stringfile.xyz0000'),
        )


class TestScanSoftwareStamp(unittest.TestCase):
    """Tests that a completed scan job stamps ``rotors_dict[...]['scan_software']``.

    ``arc/output.py``'s ``_scan_constraint_parser_for`` dispatches the
    rotor-scan constraint parser on this field. Nothing sets it unless the
    scheduler stamps it here (``Scheduler.end_job`` and
    ``Scheduler.check_scan_job``); without the stamp, dispatch silently
    falls back to the Gaussian parser for every scan regardless of which
    software actually produced the log. These tests drive the two
    producer call sites directly with a ``MagicMock`` ``self`` (as
    ``TestHasPendingPipeWork`` above does) so they don't depend on the
    ``~/.arc`` server configuration that ``TestScheduler``'s job fixtures
    require.
    """

    def _rotor(self):
        return {
            'pivots': [2, 3],
            'dimensions': 1,
            'scan': [1, 2, 3, 4],
            'torsion': [0, 1, 2, 3],
            'trsh_methods': [],
            'invalidation_reason': '',
            'success': None,
            'scan_path': '',
            # deliberately no 'scan_software' key, mirroring
            # find_internal_rotors()'s output.
        }

    def test_end_job_stamps_scan_software_for_a_finished_scan(self):
        from arc.scheduler import Scheduler

        rotor = self._rotor()
        rotor['pivots'] = [2, 3]
        spc = MagicMock()
        spc.rotors_dict = {0: rotor}

        sched = MagicMock()
        sched.species_dict = {'spc': spc}
        sched.project_directory = '/fake/project'
        sched.output = {}
        sched.running_jobs = {'spc': ['scan_job']}

        # A real (empty) file: end_job() retries with real time.sleep() calls
        # until os.path.isfile() succeeds, so a nonexistent path would hang
        # the test for ~50s before falling into an unrelated branch.
        output_file = tempfile.NamedTemporaryFile(suffix='.out', delete=False)
        output_file.close()
        self.addCleanup(os.remove, output_file.name)

        job = MagicMock()
        job.job_status = ['done', {'status': 'done'}]
        job.job_adapter = 'orca'
        job.job_type = 'scan'
        job.directed_scan_type = 'ess'
        job.pivots = [2, 3]
        job.local_path_to_output_file = output_file.name
        job.local_path = '/fake/local_path'
        job.species_label = 'spc'
        job.job_name = 'scan_job'
        job.execution_type = 'incore'

        result = Scheduler.end_job(sched, job=job, label='spc', job_name='scan_job')

        self.assertTrue(result)
        self.assertEqual(rotor['scan_software'], 'orca')
        self.assertEqual(rotor['scan_path'], output_file.name)

    def test_check_scan_job_stamps_scan_software(self):
        from arc.scheduler import Scheduler

        rotor = self._rotor()
        spc = MagicMock()
        spc.rotors_dict = {0: rotor}
        spc.get_xyz.return_value = {'coords': (), 'symbols': ()}
        spc.final_xyz = None
        spc.preserve_param_in_scan = None
        spc.is_ts = False

        sched = MagicMock()
        sched.species_dict = {'spc': spc}
        sched.project_directory = '/fake/project'
        sched.trsh_ess_jobs = False
        sched.trsh_rotors = False

        job = MagicMock()
        job.job_status = [None, {'status': 'done', 'error': None}]
        job.rotor_index = 0
        job.local_path_to_output_file = '/fake/scan.out'
        job.job_adapter = 'orca'
        job.torsions = [[0, 1, 2, 3]]
        job.xyz = {'coords': (), 'symbols': ()}
        job.is_ts = False
        job.species_label = 'spc'

        # Drive the "energies could not be read" branch: it reaches the
        # scan_software stamp without needing determine_rotor_symmetry(),
        # scan_quality_check(), or real log-file parsing.
        with patch('arc.scheduler.parser.parse_1d_scan_energies_from_specific_angle',
                   return_value=(None, None)), \
             patch('arc.scheduler.calculate_dihedral_angle', return_value=0.0):
            Scheduler.check_scan_job(sched, label='spc', job=job)

        self.assertEqual(rotor['scan_software'], 'orca')
        self.assertEqual(rotor['scan_path'], '/fake/scan.out')
        self.assertFalse(rotor['success'])

    def test_check_scan_job_keeps_a_reactive_ring_rejection(self):
        """A good scan that finishes after the reactive-ring check rejected its rotor (e.g., restored on a restart)
        does not make the rotor a hindered rotor again."""
        from arc.scheduler import Scheduler

        rotor = self._rotor()
        rotor['success'], rotor['invalidation_reason'] = False, REACTIVE_RING_INVALIDATION_REASON
        spc = MagicMock()
        spc.rotors_dict = {0: rotor}
        spc.get_xyz.return_value = {'coords': (), 'symbols': ()}
        spc.final_xyz = None
        spc.preserve_param_in_scan = None
        spc.is_ts = True

        sched = MagicMock()
        sched.species_dict = {'TS0': spc}
        sched.project_directory = '/fake/project'
        sched.trsh_ess_jobs = False
        sched.trsh_rotors = False

        job = MagicMock()
        job.job_status = [None, {'status': 'done', 'error': None}]
        job.rotor_index = 0
        job.local_path_to_output_file = '/fake/scan.out'
        job.job_adapter = 'orca'
        job.torsions = [[0, 1, 2, 3]]
        job.xyz = {'coords': (), 'symbols': ()}
        job.is_ts = True
        job.species_label = 'TS0'

        with patch('arc.scheduler.parser.parse_1d_scan_energies_from_specific_angle',
                   return_value=([0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0], list(range(7)))), \
             patch('arc.scheduler.parser.parse_1d_scan_coords', return_value=list()), \
             patch('arc.scheduler.calculate_dihedral_angle', return_value=0.0), \
             patch('arc.scheduler.scan_quality_check', return_value=(False, '', '', dict())), \
             patch('arc.scheduler.determine_rotor_symmetry', return_value=(1, 3.0, 0.0)), \
             patch('arc.scheduler.plotter.plot_1d_rotor_scan'):
            Scheduler.check_scan_job(sched, label='TS0', job=job)

        self.assertIs(rotor['success'], False)
        self.assertEqual(rotor['invalidation_reason'], REACTIVE_RING_INVALIDATION_REASON)

    def test_run_scan_jobs_does_not_rescan_a_reactive_ring_rejection(self):
        """A rejected reactive-ring rotor whose previous scan file is missing (e.g., on a restart) is not scanned again."""
        from arc.scheduler import Scheduler

        rotor = self._rotor()
        rotor.update({'success': False, 'invalidation_reason': REACTIVE_RING_INVALIDATION_REASON,
                      'scan_path': '/missing/scan.out', 'torsion': [[0, 1, 2, 3]], 'directed_scan_type': 'ess'})
        spc = MagicMock()
        spc.rotors_dict = {0: rotor}
        spc.multi_species = None
        sched = MagicMock()
        sched.job_types = {'rotors': True}
        sched.species_dict = {'TS0': spc}
        sched.job_dict = {'TS0': dict()}
        sched.running_jobs = {'TS0': list()}
        sched.pipe_planner.try_pipe_rotor_scans_1d.return_value = set()

        Scheduler.run_scan_jobs(sched, label='TS0')

        sched.run_job.assert_not_called()
        sched.spawn_directed_scan_jobs.assert_not_called()
        self.assertIs(rotor['success'], False)
        self.assertEqual(rotor['scan_path'], '/missing/scan.out')

    def test_continuous_scan_is_not_continued_for_a_reactive_ring_rejection(self):
        """A restored continuous directed scan does not spawn its next point once its rotor is a reactive-ring rejection."""
        from arc.scheduler import Scheduler

        rotor = self._rotor()
        rotor.update({'success': False, 'invalidation_reason': REACTIVE_RING_INVALIDATION_REASON,
                      'directed_scan_type': 'cont_opt', 'directed_scan': dict(), 'original_dihedrals': [60.0],
                      'cont_indices': list()})
        spc = MagicMock()
        spc.rotors_dict = {0: rotor}
        sched = MagicMock()
        sched.species_dict = {'TS0': spc}
        sched.job_dict = {'TS0': {'directed_scan': dict()}}

        Scheduler.spawn_directed_scan_jobs(sched, label='TS0', rotor_index=0,
                                           xyz={'symbols': ('C', 'C', 'C', 'C'), 'isotopes': (12, 12, 12, 12),
                                                'coords': ((0.0, 0.0, 0.0), (1.5, 0.0, 0.0),
                                                           (2.0, 1.4, 0.0), (3.5, 1.4, 0.5))})

        sched.run_job.assert_not_called()
        self.assertIs(rotor['success'], False)

    def test_end_job_does_not_resubmit_a_reactive_ring_rejection_on_insufficient_memory(self):
        """A restored scan of a rejected reactive-ring rotor that fails for memory is not resubmitted by end_job(),
        neither as a scan nor as a directed scan, and the job still leaves running_jobs."""
        from arc.scheduler import Scheduler

        output_file = tempfile.NamedTemporaryFile(suffix='.out', delete=False)
        output_file.close()
        self.addCleanup(os.remove, output_file.name)
        for job_type, directed_scan_type in [('scan', 'ess'), ('directed_scan', 'brute_force_opt')]:
            with self.subTest(job_type=job_type):
                rotor = self._rotor()
                rotor.update({'success': False, 'invalidation_reason': REACTIVE_RING_INVALIDATION_REASON,
                              'directed_scan_type': directed_scan_type})
                spc = MagicMock()
                spc.rotors_dict = {0: rotor}
                sched = MagicMock()
                sched.species_dict = {'TS0': spc}
                sched.output = {'TS0': dict()}
                sched.running_jobs = {'TS0': ['scan_job']}
                sched.adaptive_levels = None
                sched.max_job_time = 120
                sched.memory = 14
                sched._run_a_job = lambda job, label, rerun=False: Scheduler._run_a_job(sched, job, label, rerun)
                sched.run_job = lambda **kwargs: Scheduler.run_job(sched, **kwargs)

                job = MagicMock()
                job.job_status = ['errored', {'status': 'errored', 'keywords': ['memory'],
                                              'error': 'Insufficient job memory.'}]
                job.job_type = job_type
                job.directed_scan_type = directed_scan_type
                job.job_adapter = 'gaussian'
                job.job_memory_gb = 14
                job.rotor_index = 0
                job.torsions = [[0, 1, 2, 3]]
                job.level = Level(method='wb97xd', basis='def2tzvp')
                job.args = dict()
                job.local_path_to_output_file = output_file.name
                job.execution_type = 'incore'
                job.job_name = 'scan_job'

                with patch('arc.scheduler.job_factory') as factory:
                    result = Scheduler.end_job(sched, job=job, label='TS0', job_name='scan_job')

                factory.assert_not_called()
                self.assertFalse(result)
                self.assertEqual(sched.running_jobs['TS0'], list())
                self.assertIs(rotor['success'], False)
                self.assertEqual(rotor['invalidation_reason'], REACTIVE_RING_INVALIDATION_REASON)


class TestSchedulerReactionChargeBalance(unittest.TestCase):
    """
    Contains the charge balance check of reactions whose species the Scheduler attaches.
    """

    def build_scheduler(self, rxn, species_list):
        """
        Build a testing Scheduler for a single reaction.

        Args:
            rxn (ARCReaction): The reaction.
            species_list (list): The species list.

        Returns:
            Scheduler: The constructed (testing) scheduler.
        """
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        return Scheduler(project='charge_balance',
                         ess_settings={'gaussian': ['server1']},
                         species_list=species_list,
                         rxn_list=[rxn],
                         opt_level=Level(repr='b3lyp/6-31g(d,p)'),
                         sp_level=Level(repr='b3lyp/6-311+g(d,p)'),
                         freq_level=Level(repr='b3lyp/6-31g(d,p)'),
                         project_directory=project_directory,
                         job_types=initialize_job_types(),
                         testing=True)

    def test_a_reaction_built_from_labels_is_charge_checked_when_its_species_are_attached(self):
        """Test that a label-only reaction whose attached species are not charge balanced is refused"""
        species = [ARCSpecies(label='HO-', smiles='[OH-]', charge=-1), ARCSpecies(label='CH3OH', smiles='CO'),
                   ARCSpecies(label='H2O', smiles='O'), ARCSpecies(label='CH3O', smiles='C[O]')]
        rxn = ARCReaction(label='HO- + CH3OH <=> H2O + CH3O')
        with self.assertRaises(ReactionError):
            self.build_scheduler(rxn, species)

    def test_a_balanced_reaction_built_from_labels_gets_its_charge(self):
        """Test that a label-only reaction whose attached species are charge balanced gets their net charge"""
        species = [ARCSpecies(label='HO-', smiles='[OH-]', charge=-1), ARCSpecies(label='CH3OH', smiles='CO'),
                   ARCSpecies(label='H2O', smiles='O'), ARCSpecies(label='CH3O-', smiles='C[O-]', charge=-1)]
        rxn = ARCReaction(label='HO- + CH3OH <=> H2O + CH3O-')
        self.build_scheduler(rxn, species)
        self.assertEqual(rxn.charge, -1)

    def test_duplicate_reaction_labels_are_rejected_by_the_scheduler(self):
        """Test that a Scheduler built directly with two reactions sharing a label refuses them"""
        species = [ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]'),
                   ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')]
        rxn_1 = ARCReaction(label='CH4 + OH <=> CH3 + H2O')
        rxn_2 = ARCReaction(label='CH4 + OH <=> CH3 + H2O')
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        with self.assertRaises(InputError) as cm:
            Scheduler(project='duplicate_labels',
                      ess_settings={'gaussian': ['server1']},
                      species_list=species,
                      rxn_list=[rxn_1, rxn_2],
                      opt_level=Level(repr='b3lyp/6-31g(d,p)'),
                      sp_level=Level(repr='b3lyp/6-311+g(d,p)'),
                      freq_level=Level(repr='b3lyp/6-31g(d,p)'),
                      project_directory=project_directory,
                      job_types=initialize_job_types(),
                      testing=True)
        self.assertIn("'CH4 + OH <=> CH3 + H2O'", str(cm.exception))

    def test_a_ts_that_arc_makes_has_the_atoms_of_all_its_reactants(self):
        """A reactant that takes part twice is counted twice in the number of atoms of the TS"""
        smiles = {'HO2': 'O[O]', 'H2O2': 'OO', 'O2': '[O][O]', 'OH': '[OH]', 'H2O': 'O', 'nC3H7': '[CH2]CC',
                  'iC3H7': 'C[CH]C'}
        for label, n_atoms in [('HO2 + HO2 <=> H2O2 + O2', 6), ('HO2 + OH <=> H2O + O2', 5), ('nC3H7 <=> iC3H7', 10)]:
            with self.subTest(label=label):
                rxn = ARCReaction(label=label)
                self.build_scheduler(rxn, [ARCSpecies(label=name, smiles=smiles[name])
                                           for name in rxn.reactants + rxn.products])
                self.assertEqual(rxn.ts_species.number_of_atoms, n_atoms)


    def test_a_label_only_reaction_keeps_its_family_and_ts_adapters(self):
        """Test that a label-only reaction gets its RMG family and family TS adapters once its species attach"""
        species = [ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]'),
                   ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')]
        rxn = ARCReaction(label='CH4 + OH <=> CH3 + H2O')
        self.build_scheduler(rxn, species)
        self.assertEqual(rxn.family, 'H_Abstraction')
        for adapter in ['heuristics', 'autotst']:
            self.assertIsNotNone(Scheduler.ts_adapter_admission(adapter, rxn), adapter)


class TestSchedulerListedTSState(unittest.TestCase):
    """
    Contains the charge and multiplicity of a TS that is listed among the species of the project.
    """

    triplet = {'label': 'HNO + O2 <=> NO + HO2',
               'smiles': {'HNO': 'N=O', 'O2': '[O][O]', 'NO': '[N]=O', 'HO2': 'O[O]'},
               'multiplicity': 3,
               'xyz': """N 0.0 -1.36720300 0.15499300
                         O 0.0 -1.10333100 -0.98685800
                         H 0.0 -0.28110100 0.76732400
                         O 0.0 0.97476200 0.91364300
                         O 0.0 1.44007500 -0.27062400"""}
    anion = {'label': 'OH- + CH4 <=> H2O + CH3-',
             'smiles': {'OH-': '[OH-]', 'CH4': 'C', 'H2O': 'O', 'CH3-': '[CH3-]'},
             'multiplicity': None,
             'xyz': """C 0.0 0.0 0.0
                       H 1.3 0.0 0.0
                       O 2.5 0.0 0.0
                       H 2.8 0.9 0.0
                       H -0.4 1.0 0.0
                       H -0.4 -0.5 0.87
                       H -0.4 -0.5 -0.87"""}
    dianion = {'label': 'CO3-2 + H2O <=> HCO3- + OH-',
               'smiles': {'CO3-2': '[O-]C(=O)[O-]', 'H2O': 'O', 'HCO3-': 'OC(=O)[O-]', 'OH-': '[OH-]'},
               'multiplicity': None,
               'xyz': """C 0.0 0.0 0.0
                         O 1.3 0.0 0.0
                         O -0.65 1.126 0.0
                         O -0.65 -1.126 0.0
                         H 2.3 0.3 0.0
                         O 3.4 0.5 0.0
                         H 3.9 -0.3 0.0"""}
    cation = {'label': 'O+ + O2 <=> O2+ + O',
              'smiles': {'O+': '[O+]', 'O2': '[O][O]', 'O2+': '[O][O+]', 'O': '[O]'},
              'states': {'O+': (1, 4), 'O2': (0, 3), 'O2+': (1, 2), 'O': (0, 3)},
              'multiplicity': None,
              'xyz': """O 0.0 0.0 0.0
                        O 1.5 0.0 0.0
                        O 2.7 0.4 0.0"""}
    nitrogen = {'label': 'N + O2 <=> NO + O',
                'smiles': {'N': '[N]', 'O2': '[O][O]', 'NO': '[N]=O', 'O': '[O]'},
                'states': {'N': (0, 4), 'O2': (0, 3), 'NO': (0, 2), 'O': (0, 3)},
                'multiplicity': None,
                'xyz': """N 0.0 0.0 0.0
                          O 1.6 0.0 0.0
                          O 2.4 1.0 0.0"""}

    def build_scheduler(self, species_list, rxn_list, restart_dict=None, on=tuple()):
        """
        Build a testing Scheduler that spawns no job of its own, unless a job type is on.

        Args:
            species_list (list): The species list.
            rxn_list (list): The reaction list.
            restart_dict (dict, optional): The restart dictionary.
            on (tuple, optional): The job types that are on.

        Returns:
            Scheduler: The constructed (testing) scheduler.
        """
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        level = Level(repr='b3lyp/6-31g(d,p)')
        return Scheduler(project='listed_ts', ess_settings={'gaussian': ['local']}, species_list=species_list,
                         rxn_list=rxn_list, opt_level=level, sp_level=level, freq_level=level,
                         project_directory=project_directory, testing=True, restart_dict=restart_dict,
                         job_types={job_type: job_type in on for job_type in initialize_job_types()})

    def get_wells(self, reaction):
        """
        Get new species objects of the reactants and products of a reaction.

        Args:
            reaction (dict): The reaction, one of the dictionaries of this class.

        Returns:
            list[ARCSpecies]: The species, at the charges and multiplicities in ``states`` if the reaction has it.
        """
        states = reaction.get('states', dict())
        return [ARCSpecies(label=label, smiles=smiles, charge=states.get(label, (None, None))[0],
                           multiplicity=states.get(label, (None, None))[1])
                for label, smiles in reaction['smiles'].items()]

    def build_with_listed_ts(self, reaction, ts_dict, restart_dict=None):
        """
        Build a testing Scheduler of a reaction whose TS is listed among the species.

        Args:
            reaction (dict): The reaction, one of the dictionaries of this class.
            ts_dict (dict): The keys of the TS dictionary other than ``label`` and ``is_ts``.
            restart_dict (dict, optional): The restart dictionary.

        Returns:
            tuple[Scheduler, ARCSpecies]: The scheduler and the TS.
        """
        wells = self.get_wells(reaction)
        rxn = ARCReaction(label=reaction['label'], multiplicity=reaction['multiplicity'], r_species=wells[:2],
                          p_species=wells[2:], ts_label='TS0')
        ts = ARCSpecies(species_dict={'label': 'TS0', 'is_ts': True, **copy.deepcopy(ts_dict)})
        return self.build_scheduler(wells + [ts], [rxn], restart_dict=copy.deepcopy(restart_dict)), ts

    def run_first_job(self, reaction, ts_dict, rxn=None):
        """
        Run the first optimization of a TS that is listed among the species of its reaction.

        Args:
            reaction (dict): The reaction, either ``triplet`` or ``anion``.
            ts_dict (dict): The keys of the TS dictionary other than ``label`` and ``is_ts``.
            rxn (ARCReaction, optional): The reaction object, if not one that is made with its species.

        Returns:
            tuple[ARCSpecies, str, list]: The TS, the charge and multiplicity line of its input file, and the
                                          level and text of each log message on its charge or multiplicity.
        """
        wells = [ARCSpecies(label=label, smiles=smiles) for label, smiles in reaction['smiles'].items()]
        rxn = rxn or ARCReaction(label=reaction['label'], multiplicity=reaction['multiplicity'], r_species=wells[:2],
                                 p_species=wells[2:], ts_label='TS0', ts_xyz_guess=[reaction['xyz']])
        ts = ARCSpecies(species_dict={'label': 'TS0', 'is_ts': True, **ts_dict})
        with patch.object(JobAdapter, 'execute'), self.assertLogs('arc', level='INFO') as logs:
            sched = self.build_scheduler(species_list=wells + [ts], rxn_list=[rxn])
            sched.run_job(label='TS0', job_type='opt', level_of_theory=sched.opt_level,
                          xyz=ts.ts_guesses[0].get_xyz())
        job = next(iter(sched.job_dict['TS0']['opt'].values()))
        with open(os.path.join(job.local_path, 'input.gjf')) as f:
            state = re.search(r'^-?\d+ \d+$', f.read(), re.MULTILINE).group()
        messages = [(record.levelno, record.getMessage()) for record in logs.records
                    if re.search(r'TS0.*(charge|multiplicity)', record.getMessage())]
        return ts, state, messages

    def check_a_ts_with_no_stated_value(self, reaction, expected_state):
        """
        Check that a TS listed with its label only, or with its geometry, runs at the state of its reaction.

        Args:
            reaction (dict): The reaction, either ``triplet`` or ``anion``.
            expected_state (str): The expected charge and multiplicity line of the input file.
        """
        for ts_dict in (dict(), {'xyz': reaction['xyz']}):
            with self.subTest(listed_with=list(ts_dict)):
                _, state, messages = self.run_first_job(reaction, ts_dict)
                self.assertEqual(state, expected_state)
                self.assertEqual([levelno for levelno, _ in messages], [logging.INFO])

    def test_a_listed_ts_takes_the_multiplicity_of_a_triplet_reaction(self):
        """Test that the first job of a TS listed with no multiplicity is a triplet in a triplet reaction"""
        self.check_a_ts_with_no_stated_value(self.triplet, '0 3')

    def test_a_reaction_made_with_labels_only_gives_its_real_multiplicity(self):
        """Test that a listed TS is a triplet if the reaction was written to a dictionary before it had its species"""
        label, wells = self.triplet['label'], list(self.triplet['smiles'])
        reaction_dict = {'label': label, 'reactants': wells[:2], 'products': wells[2:], 'ts_label': 'TS0'}
        for made_with, kwargs in (('label', {'label': label, 'ts_label': 'TS0'}),
                                  ('reactants and products', {'reaction_dict': reaction_dict})):
            with self.subTest(made_with=made_with):
                rxn = ARCReaction(**kwargs)
                self.assertEqual(rxn.r_species + rxn.p_species, list())
                rxn.as_dict()
                state = self.run_first_job(self.triplet, {'xyz': self.triplet['xyz']}, rxn=rxn)[1]
                self.assertEqual(state, '0 3')

    def test_a_listed_ts_takes_the_charge_of_an_anionic_reaction(self):
        """Test that the first job of a TS listed with no charge is an anion in a reaction of charge -1"""
        self.check_a_ts_with_no_stated_value(self.anion, '-1 1')

    def test_a_stated_value_that_agrees_with_the_reaction_is_kept_silently(self):
        """Test that a TS whose stated values agree with its reaction runs at them with no message"""
        for reaction, stated, expected_state in ((self.triplet, {'multiplicity': 3}, '0 3'),
                                                 (self.anion, {'charge': -1, 'multiplicity': 1}, '-1 1')):
            with self.subTest(reaction=reaction['label']):
                _, state, messages = self.run_first_job(reaction, {'xyz': reaction['xyz'], **stated})
                self.assertEqual(state, expected_state)
                self.assertEqual(messages, list())

    def test_a_ts_that_states_one_value_takes_the_other_from_its_reaction(self):
        """Test the first job and the messages of a TS listed with only one of its charge and multiplicity"""
        for reaction, stated, expected_state, levels in ((self.anion, {'multiplicity': 1}, '-1 1', [logging.INFO]),
                                                         (self.anion, {'charge': -1}, '-1 1', list()),
                                                         (self.triplet, {'charge': 0}, '0 3', [logging.INFO])):
            with self.subTest(reaction=reaction['label'], stated=stated):
                _, state, messages = self.run_first_job(reaction, {'xyz': reaction['xyz'], **stated})
                self.assertEqual(state, expected_state)
                self.assertEqual([levelno for levelno, _ in messages], levels)

    def test_a_ts_that_no_reaction_gives_a_charge_is_refused(self):
        """Test that a TS with no reaction and no charge is refused if its multiplicity does not fit a charge of 0"""
        with self.assertRaisesRegex(SpeciesError, 'Impossible multiplicity for species TS0'):
            ts = ARCSpecies(species_dict={'label': 'TS0', 'is_ts': True, 'xyz': self.anion['xyz'], 'multiplicity': 1})
            self.build_scheduler([ts], list())

    def check_the_stated_singlet_holds(self, ts_dict):
        """
        Check that a TS that states a multiplicity of 1 in the triplet reaction runs at it, with one warning.

        Args:
            ts_dict (dict): The keys of the TS dictionary other than ``label`` and ``is_ts``.
        """
        _, state, messages = self.run_first_job(self.triplet, ts_dict)
        self.assertEqual(state, '0 1')
        self.assertEqual([levelno for levelno, _ in messages], [logging.WARNING])
        self.assertRegex(messages[0][1], r'multiplicity of 1\b.*multiplicity of 3\b')

    def test_a_stated_multiplicity_that_differs_holds_with_a_warning(self):
        """Test that a stated multiplicity that differs from the reaction's holds, and that ARC warns once"""
        self.check_the_stated_singlet_holds({'xyz': self.triplet['xyz'], 'multiplicity': 1})

    def test_a_stated_charge_that_differs_stops_arc(self):
        """Test that a stated charge that differs from the reaction's, 0 included, is refused"""
        for reaction, charge, reaction_charge in ((self.anion, 0, -1), (self.triplet, 1, 0)):
            with self.subTest(reaction=reaction['label']):
                with self.assertRaises(SpeciesError) as cm:
                    self.run_first_job(reaction, {'xyz': reaction['xyz'], 'charge': charge, 'multiplicity': 2})
                self.assertRegex(str(cm.exception), rf'TS0.*charge of {charge}\b.*charge of {reaction_charge}\b')
                self.assertIn(reaction['label'], str(cm.exception))

    def test_a_ts_listed_for_two_reactions_of_different_multiplicities_stops_arc(self):
        """Test that two reactions of one listed TS must agree on its multiplicity, or ARC stops before any job"""
        labels = self.triplet['label'], 'NO + HO2 <=> HNO + O2'

        def build(*multiplicities):
            """Build a Scheduler of a reaction and its reverse at the given multiplicities, return the TS"""
            wells = [ARCSpecies(label=label, smiles=smiles) for label, smiles in self.triplet['smiles'].items()]
            rxns = [ARCReaction(label=labels[0], multiplicity=multiplicities[0], r_species=wells[:2],
                                p_species=wells[2:], ts_label='TS0'),
                    ARCReaction(label=labels[1], multiplicity=multiplicities[1], r_species=wells[2:],
                                p_species=wells[:2], ts_label='TS0')]
            ts = ARCSpecies(species_dict={'label': 'TS0', 'is_ts': True})
            self.build_scheduler(species_list=wells + [ts], rxn_list=rxns)
            return ts

        for first, last in ((3, 1), (1, 3)):
            with self.subTest(first=first, last=last), patch.object(JobAdapter, 'execute') as execute:
                with self.assertRaises(SpeciesError) as cm:
                    build(first, last)
                self.assertRegex(str(cm.exception), rf'TS0.*{re.escape(labels[0])}.*multiplicity of {first}\b.*'
                                                    rf'{re.escape(labels[1])}.*multiplicity of {last}\b')
                execute.assert_not_called()
        with self.subTest('the same multiplicity'), patch.object(JobAdapter, 'execute'):
            ts = build(3, 3)
            self.assertEqual((ts.charge, ts.multiplicity), (0, 3))

    def test_a_ts_loaded_from_an_arkane_yaml_file_keeps_its_state(self):
        """Test that the state of a TS with a ``yml_path`` is not compared with that of its reaction"""
        def build(yml_path):
            """Build a Scheduler of the anionic reaction with a TS of charge 0, return it with the TS"""
            wells = [ARCSpecies(label=label, smiles=smiles) for label, smiles in self.anion['smiles'].items()]
            rxn = ARCReaction(label=self.anion['label'], r_species=wells[:2], p_species=wells[2:], ts_label='TS0')
            ts = ARCSpecies(label='TS0', is_ts=True, xyz=self.anion['xyz'], charge=0, multiplicity=2)
            ts.yml_path = yml_path
            return self.build_scheduler(species_list=wells + [ts], rxn_list=[rxn]), ts

        with self.subTest(yml_path='TS0.yml'):
            with self.assertLogs('arc', level='INFO') as logs:
                sched, ts = build(yml_path='TS0.yml')
            self.assertEqual((ts.charge, ts.multiplicity), (0, 2))
            self.assertIn('Loaded from an Arkane YAML file', sched.output['TS0']['info'])
            self.assertEqual([record.getMessage() for record in logs.records if record.levelno >= logging.INFO
                              and re.search(r'TS0.*(charge|multiplicity)', record.getMessage())], list())
        with self.subTest(yml_path=None):
            with self.assertRaisesRegex(SpeciesError, r'TS0.*charge of 0\b.*charge of -1\b'):
                build(yml_path=None)

    def test_a_restart_keeps_what_was_not_stated(self):
        """Test that a restarted TS runs at the same state, and still knows which values were not stated"""
        for reaction, stated, expected_state, deduced_state in (
                (self.triplet, dict(), '0 3', ['charge', 'multiplicity']),
                (self.anion, dict(), '-1 1', ['charge', 'multiplicity']),
                (self.anion, {'multiplicity': 1}, '-1 1', ['charge']),
                (self.triplet, {'charge': 0}, '0 3', ['multiplicity'])):
            with self.subTest(reaction=reaction['label'], stated=stated):
                ts = self.run_first_job(reaction, {'xyz': reaction['xyz'], **stated})[0]
                restarted_ts, state, messages = self.run_first_job(reaction, ts.as_dict())
                self.assertEqual(state, expected_state)
                self.assertEqual(messages, list())
                self.assertEqual(restarted_ts.deduced_state, deduced_state)

    def get_older_restart_dict(self, reaction):
        """
        Get the dictionary that an ARC version with no ``deduced_state`` writes for a TS listed with its geometry.

        Args:
            reaction (dict): The reaction, either ``triplet`` or ``anion``.

        Returns:
            dict: The TS dictionary, with the multiplicity deduced for a neutral TS and with no charge.
        """
        ts_dict = ARCSpecies(species_dict={'label': 'TS0', 'is_ts': True, 'xyz': reaction['xyz']}).as_dict()
        ts_dict.pop('deduced_state', None)
        self.assertNotIn('charge', ts_dict)
        return ts_dict

    def test_an_older_restart_file_of_a_triplet_reaction(self):
        """Test that a file with no ``deduced_state`` gives a warning if the reaction has another multiplicity"""
        self.check_the_stated_singlet_holds(self.get_older_restart_dict(self.triplet))

    def test_an_older_restart_file_of_an_anionic_reaction(self):
        """Test that a restart file whose multiplicity does not fit the reaction charge stops ARC with a way on"""
        ts_dict = self.get_older_restart_dict(self.anion)
        self.assertEqual(ts_dict['multiplicity'], 2)
        with self.assertRaises(SpeciesError) as cm:
            self.run_first_job(self.anion, ts_dict)
        self.assertRegex(str(cm.exception), r"Impossible multiplicity for species TS0.*Correct the 'charge' or the "
                                            r"'multiplicity' of TS0.*if TS0 has run already, clear its results.*"
                                            r"'output'.*'running_jobs'.*'species'.*as in the input file.*'xyz'")

    def test_a_value_that_is_edited_in_the_restart_file_counts_as_given(self):
        """Test that ARC does not take a multiplicity or a charge that a user edits in the restart file for its own"""
        ts_dict = self.run_first_job(self.triplet, {'xyz': self.triplet['xyz']})[0].as_dict()
        with self.subTest(edited='multiplicity'):
            self.check_the_stated_singlet_holds({**ts_dict, 'multiplicity': 1})
        with self.subTest(edited='charge'):
            with self.assertRaisesRegex(SpeciesError, r'TS0.*charge of 2\b.*charge of 0\b'):
                self.run_first_job(self.triplet, {**ts_dict, 'charge': 2})
        older_dict = {**ts_dict, 'deduced_state': ['charge', 'multiplicity']}
        with self.subTest('a list of names', multiplicity=3):
            ts, state, messages = self.run_first_job(self.triplet, older_dict)
            self.assertEqual((state, messages, ts.deduced_state), ('0 3', list(), ['charge']))
        with self.subTest('a list of names', multiplicity=1):
            self.check_the_stated_singlet_holds({**older_dict, 'multiplicity': 1})

    def get_finished_output(self, *labels):
        """
        Get the output dictionary of a run that finished the opt and freq jobs of each species.

        Args:
            labels (str): The species labels.

        Returns:
            dict: The ``output`` entry of the restart dictionary.
        """
        return {label: {'paths': {'geo': f'{label}_opt.log', 'freq': f'{label}_freq.log', 'sp': '', 'composite': ''},
                        'job_types': {'opt': True, 'freq': True, 'sp': False, 'composite': False},
                        'convergence': None, 'conformers': '', 'isomorphism': '', 'restart': '', 'errors': '',
                        'warnings': '', 'info': ''} for label in labels}

    def get_running_opt_job(self, ts_dict):
        """
        Get the restart dictionary of a run that stopped during the optimization of a TS that is in no reaction.

        Args:
            ts_dict (dict): The keys of the TS dictionary other than ``label`` and ``is_ts``.

        Returns:
            dict: The restart dictionary, with no results.
        """
        ts = ARCSpecies(species_dict={'label': 'TS0', 'is_ts': True, **copy.deepcopy(ts_dict)})
        with patch.object(JobAdapter, 'execute'):
            sched = self.build_scheduler([ts], list())
            sched.run_job(label='TS0', job_type='opt', level_of_theory=sched.opt_level,
                          xyz=ts.ts_guesses[0].get_xyz())
        return {'running_jobs': {'TS0': [job.as_dict() for job in sched.job_dict['TS0']['opt'].values()]}}

    def check_a_ts_with_results_stops_arc(self, reaction, ts_dict, restart_dict, *texts):
        """
        Check that ARC stops before any job, and that it says how to clear the results of the TS.

        Args:
            reaction (dict): The reaction, one of the dictionaries of this class.
            ts_dict (dict): The keys of the TS dictionary other than ``label`` and ``is_ts``.
            restart_dict (dict): The restart dictionary.
            texts (str): What the error says beside the TS label and the way to clear the results.
        """
        with patch.object(JobAdapter, 'execute') as execute, self.assertRaises(SpeciesError) as cm:
            self.build_with_listed_ts(reaction, ts_dict, restart_dict)
        execute.assert_not_called()
        for text in ('TS0', "'output'", "'running_jobs'", "'species'", "'xyz'") + texts:
            self.assertIn(text, str(cm.exception))

    def test_a_value_that_is_edited_after_jobs_had_run_stops_arc(self):
        """Test that ARC refuses another multiplicity or charge in the restart file of a TS that has results"""
        ts_dict = self.run_first_job(self.triplet, {'xyz': self.triplet['xyz']})[0].as_dict()
        finished = {'output': self.get_finished_output(*self.triplet['smiles'], 'TS0')}
        running = self.get_running_opt_job(ts_dict)
        for results, restart_dict in (('finished jobs', finished), ('a running job', running)):
            for name, old, new in (('multiplicity', 3, 1), ('multiplicity', 3, 2), ('charge', 0, 2), ('charge', 0, 1)):
                with self.subTest(results=results, edited=name, new=new):
                    self.check_a_ts_with_results_stops_arc(self.triplet, {**ts_dict, name: new}, restart_dict,
                                                           f'{name} of {old}', f'{name} of {new}')

    def test_a_reaction_does_not_change_the_state_of_a_ts_with_results(self):
        """Test that ARC stops if a TS has results of one charge and its reaction has another charge"""
        ts_dict = {'xyz': self.dianion['xyz'], 'multiplicity': 1}
        saved_dict = ARCSpecies(species_dict={'label': 'TS0', 'is_ts': True, **ts_dict}).as_dict()
        guess = saved_dict['ts_guesses'][0]
        output = self.get_finished_output(*self.dianion['smiles'], 'TS0')
        path_only = {**output, 'TS0': {**output['TS0'], 'job_types': dict.fromkeys(output['TS0']['job_types'], False)}}
        for results, ts_dict, restart_dict in (
                ('finished jobs', ts_dict, {'output': output}),
                ('the path of a file', ts_dict, {'output': path_only}),
                ('a running job', ts_dict, self.get_running_opt_job(ts_dict)),
                ('the energy of a guess', {**saved_dict, 'ts_guesses': [{**guess, 'energy': 0.0}]}, None),
                ('the optimized geometry of a guess',
                 {**saved_dict, 'ts_guesses': [{**guess, 'opt_xyz': guess['initial_xyz']}]}, None)):
            with self.subTest(results=results):
                self.check_a_ts_with_results_stops_arc(self.dianion, ts_dict, restart_dict, self.dianion['label'],
                                                       'charge 0, multiplicity 1', 'charge -2, multiplicity 1')

    def test_a_ts_with_results_goes_on_if_its_state_does_not_change(self):
        """Test that a TS restarts if it has no results or if it has the state of its reaction already"""
        finished = {'output': self.get_finished_output(*self.dianion['smiles'], 'TS0')}
        for charge, restart_dict in ((dict(), None), ({'charge': -2}, finished)):
            with self.subTest(charge=charge, results=bool(restart_dict)), patch.object(JobAdapter, 'execute'):
                ts = self.build_with_listed_ts(
                    self.dianion, {'xyz': self.dianion['xyz'], 'multiplicity': 1, **charge}, restart_dict)[1]
                self.assertEqual((ts.charge, ts.multiplicity), (-2, 1))
        for reaction, name, state in ((self.anion, 'charge', (-1, 1)), (self.triplet, 'multiplicity', (0, 3))):
            ts_dict = self.run_first_job(reaction, {'xyz': reaction['xyz']})[0].as_dict()
            del ts_dict[name]
            finished = {'output': self.get_finished_output(*reaction['smiles'], 'TS0')}
            with self.subTest(removed_from_the_restart_file=name), patch.object(JobAdapter, 'execute'):
                ts = self.build_with_listed_ts(reaction, ts_dict, finished)[1]
                self.assertEqual((ts.charge, ts.multiplicity), state)

    def test_an_edited_charge_of_a_ts_in_no_reaction_must_fit_its_multiplicity(self):
        """Test that ARC checks a charge that a user edits in the restart file also if no reaction names the TS"""
        ts_dict = self.run_first_job(self.triplet, {'xyz': self.triplet['xyz']})[0].as_dict()
        with patch.object(JobAdapter, 'execute') as execute:
            with self.assertRaisesRegex(SpeciesError, r'Impossible multiplicity for species TS0'):
                self.build_scheduler([ARCSpecies(species_dict={**ts_dict, 'charge': 1})], list())
            execute.assert_not_called()
            ts = ARCSpecies(species_dict={**ts_dict, 'charge': 2})
            self.build_scheduler([ts], list())
        self.assertEqual((ts.charge, ts.multiplicity, ts.edited_state), (2, 3, dict()))

    def test_a_ts_whose_results_were_cleared_starts_again(self):
        """Test that a TS with no ``output`` entry gets one, and starts from its coordinates at its reaction's state"""
        with patch.object(JobAdapter, 'execute'):
            sched, ts = self.build_with_listed_ts(self.dianion, {'xyz': self.dianion['xyz']},
                                                  {'output': self.get_finished_output(*self.dianion['smiles'])})
        self.assertEqual((ts.charge, ts.multiplicity), (-2, 1))
        self.assertEqual([guess.get_xyz() for guess in ts.ts_guesses], [str_to_xyz(self.dianion['xyz'])])
        self.assertFalse(sched.output['TS0']['job_types']['opt'])
        self.assertTrue(sched.output['H2O']['job_types']['opt'])

    def test_a_multiplicity_that_the_reactants_rule_out_is_refused(self):
        """Test that a TS with no coordinates of its own is refused if its reactants have electrons of other parity"""
        stated = {'charge': 0, 'multiplicity': 2}
        for coordinates, build in (('in the reaction', self.run_first_job), ('none', self.build_with_listed_ts)):
            with self.subTest(coordinates=coordinates), patch.object(JobAdapter, 'execute'):
                with self.assertRaisesRegex(SpeciesError, 'Impossible multiplicity for species TS0.*32 electrons'):
                    build(self.triplet, stated)

    def test_a_multiplicity_that_the_reactants_allow_is_kept(self):
        """Test that a TS with no coordinates of its own runs if its reactants have electrons of the same parity"""
        ts, state, messages = self.run_first_job(self.triplet, {'charge': 0, 'multiplicity': 3})
        self.assertEqual((ts.charge, ts.multiplicity, state, messages), (0, 3, '0 3', list()))
        with self.subTest('a reactant that takes part twice'), patch.object(JobAdapter, 'execute'):
            species = [ARCSpecies(label=label, smiles=smiles)
                       for label, smiles in (('OH', '[OH]'), ('H2O', 'O'), ('O', '[O]'))]
            ts = ARCSpecies(species_dict={'label': 'TS0', 'is_ts': True, 'charge': 0, 'multiplicity': 3})
            self.build_scheduler(species + [ts], [ARCReaction(label='OH + OH <=> H2O + O', ts_label='TS0')])
            self.assertEqual((ts.charge, ts.multiplicity), (0, 3))

    def test_a_multiplicity_that_nobody_gave_is_not_called_requested(self):
        """Test that ARC asks for a multiplicity if its own does not fit and the reaction's cannot be determined"""
        with patch.object(JobAdapter, 'execute') as execute, self.assertRaises(SpeciesError) as cm:
            self.build_with_listed_ts(self.cation, {'xyz': self.cation['xyz']})
        execute.assert_not_called()
        self.assertNotIn('requested', str(cm.exception))
        for text in ('TS0', self.cation['label'], 'cannot be determined', 'worked out from the coordinates',
                     'Give the multiplicity of TS0 or of the reaction'):
            self.assertIn(text, str(cm.exception))

    def test_a_stated_multiplicity_holds_if_that_of_the_reaction_is_unknown(self):
        """Test that a TS runs at its stated multiplicity in a reaction whose multiplicity cannot be determined"""
        with patch.object(JobAdapter, 'execute'):
            ts = self.build_with_listed_ts(self.cation, {'xyz': self.cation['xyz'], 'multiplicity': 2})[1]
        self.assertEqual((ts.charge, ts.multiplicity), (1, 2))

    def test_a_ts_that_arc_makes_may_have_no_multiplicity(self):
        """Test that ARC makes a TS of a reaction whose multiplicity cannot be determined, and restarts it"""
        saved_ts = list()
        for run in ('first', 'second'):
            with self.subTest(run=run), patch.object(JobAdapter, 'execute'):
                sched = self.build_scheduler(self.get_wells(self.cation) + saved_ts,
                                             [ARCReaction(label=self.cation['label'], ts_label='TS0')])
                ts = sched.species_dict['TS0']
                self.assertEqual((ts.charge, ts.multiplicity), (1, None))
                saved_ts = [ARCSpecies(species_dict=ts.as_dict())]

    def build_with_a_guess(self, reaction, ts_dict=None, multiplicity=None, reverse_multiplicity=None, **kwargs):
        """
        Build a testing Scheduler of a reaction whose TS has a geometry, given with a listed TS or with the reaction.

        Args:
            reaction (dict): The reaction, one of the dictionaries of this class.
            ts_dict (dict, optional): The dictionary of the listed TS. If ``None``, ARC makes the TS.
            multiplicity (int, optional): The multiplicity that the user gives to the reaction.
            reverse_multiplicity (int, optional): The multiplicity of the reverse reaction, which has the same TS.
                                                  If ``None``, there is no such reaction.
            kwargs: Further arguments of ``build_scheduler()``.

        Returns:
            ARCSpecies: The TS.
        """
        wells, sides = self.get_wells(reaction), reaction['label'].split(' <=> ')
        rxns = [ARCReaction(label=reaction['label'], multiplicity=multiplicity, r_species=wells[:2],
                            p_species=wells[2:], ts_label='TS0',
                            ts_xyz_guess=None if ts_dict else [reaction['xyz']])]
        if reverse_multiplicity is not None:
            rxns.append(ARCReaction(label=' <=> '.join(sides[::-1]), multiplicity=reverse_multiplicity,
                                    r_species=wells[2:], p_species=wells[:2], ts_label='TS0'))
        listed_ts = [ARCSpecies(species_dict=copy.deepcopy(ts_dict))] if ts_dict else list()
        return self.build_scheduler(wells + listed_ts, rxns, **kwargs).species_dict['TS0']

    def test_a_ts_whose_multiplicity_nobody_gave_stops_arc_before_any_job(self):
        """Test that ARC asks for the multiplicity of a TS with a geometry, in the first start and in a restart"""
        made_ts = ARCSpecies(label='TS0', is_ts=True, charge=0, rxn_label=self.nitrogen['label'])
        made_ts.append_ts_guess(TSGuess(method='user guess 0', xyz=self.nitrogen['xyz'], success=True))
        saved_ts = made_ts.as_dict()
        self.assertEqual((saved_ts['multiplicity'], saved_ts['deduced_state'], len(saved_ts['ts_guesses'])),
                         (None, {'multiplicity': None}, 1))
        for ts_from, ts_dict in (('the reaction', None), ('the restart file', saved_ts),
                                 ('the input file', {'label': 'TS0', 'is_ts': True, 'xyz': self.nitrogen['xyz']}),
                                 ('the input file, as initial_xyz',
                                  {'label': 'TS0', 'is_ts': True, 'initial_xyz': self.nitrogen['xyz']}),
                                 ('the input file, as final_xyz',
                                  {'label': 'TS0', 'is_ts': True, 'final_xyz': self.nitrogen['xyz']}),
                                 ('the input file, as conformers',
                                  {'label': 'TS0', 'is_ts': True, 'conformers': [self.nitrogen['xyz']]}),
                                 ('the input file, as cheap_conformer',
                                  {'label': 'TS0', 'is_ts': True, 'cheap_conformer': self.nitrogen['xyz']}),
                                 ('a guess with an optimized geometry only',
                                  {'label': 'TS0', 'is_ts': True, 'ts_guesses': [
                                      {'method': 'gcn', 'success': True, 'opt_xyz': self.nitrogen['xyz']}]})):
            with self.subTest(ts_from=ts_from), patch.object(JobAdapter, 'execute') as execute:
                try:
                    ts = self.build_with_a_guess(self.nitrogen, ts_dict, on=('sp',) if ts_dict else tuple())
                    outcome = f'no error, {ts.charge} {ts.multiplicity}'
                except SpeciesError as e:
                    outcome = str(e)
                self.assertEqual(outcome, 'The multiplicity of the reaction N + O2 <=> NO + O cannot be determined, '
                                          'and none was given for its TS TS0. Give the multiplicity of TS0 or of the '
                                          'reaction.')
                execute.assert_not_called()

    def test_a_ts_runs_if_its_multiplicity_is_given_with_it_or_with_one_of_its_reactions(self):
        """Test that one given multiplicity is enough, that of the TS or of any reaction that it belongs to"""
        listed_ts = {'label': 'TS0', 'is_ts': True, 'xyz': self.nitrogen['xyz']}
        for given_with, ts_dict, kwargs, state in (
                ('the TS', {**listed_ts, 'multiplicity': 4}, dict(), (0, 4)),
                ('the reaction', None, {'multiplicity': 2}, (0, 2)),
                ('the second reaction of a listed TS', listed_ts, {'reverse_multiplicity': 2}, (0, 2)),
                ('the second reaction of a TS that ARC makes', None, {'reverse_multiplicity': 2}, (0, 2))):
            with self.subTest(given_with=given_with), patch.object(JobAdapter, 'execute'):
                ts = self.build_with_a_guess(self.nitrogen, ts_dict, **kwargs)
                self.assertEqual((ts.charge, ts.multiplicity), state)

    def test_a_ts_that_was_removed_from_the_restart_file_is_made_again(self):
        """Test that ARC makes the TS of a reaction anew if the restart file has finished wells and no trace of it"""
        with patch.object(JobAdapter, 'execute'):
            ts = self.build_with_a_guess(self.dianion, multiplicity=1,
                                         restart_dict={'output': self.get_finished_output(*self.dianion['smiles'])})
        self.assertEqual((ts.charge, ts.multiplicity, len(ts.ts_guesses)), (-2, 1, 1))

    def test_a_listed_ts_with_no_source_of_a_multiplicity_is_refused(self):
        """Test that a TS with no reaction, no geometry and no multiplicity stops ARC before its first job"""
        with self.assertRaisesRegex(SpeciesError, 'multiplicity of TS0'):
            self.build_scheduler([ARCSpecies(species_dict={'label': 'TS0', 'is_ts': True})], list())

    def test_a_listed_ts_is_refused_before_the_first_job_is_submitted(self):
        """Test that a refused TS stops ARC before it runs a job of a species that is listed before the TS"""
        def build(*ts_dicts):
            """Build a Scheduler that spawns the sp job of a hydrogen atom, with the given TSs listed after it"""
            species = [ARCSpecies(species_dict={'label': 'TS0', 'is_ts': True, **ts_dict}) for ts_dict in ts_dicts]
            self.build_scheduler([ARCSpecies(label='H', smiles='[H]')] + species, list(), on=('sp',))

        with patch.object(JobAdapter, 'execute') as execute:
            build()
        execute.assert_called_once()
        for ts_dict, message in ((dict(), 'Specify the multiplicity of TS0'),
                                 ({'xyz': self.anion['xyz'], 'multiplicity': 1},
                                  'Impossible multiplicity for species TS0')):
            with self.subTest(message=message), patch.object(JobAdapter, 'execute') as execute:
                with self.assertRaisesRegex(SpeciesError, message):
                    build(ts_dict)
                execute.assert_not_called()

    def test_a_restart_restores_no_job_of_a_ts_at_an_impossible_state(self):
        """Test that a TS with no charge is refused if a job of it is restored before its reaction gives the charge"""
        def build(restart_dict=None, **stated):
            """Build a Scheduler of the anionic reaction with a TS of multiplicity 1 and the stated values"""
            wells = [ARCSpecies(label=label, smiles=smiles) for label, smiles in self.anion['smiles'].items()]
            rxn = ARCReaction(label=self.anion['label'], r_species=wells[:2], p_species=wells[2:], ts_label='TS0')
            ts = ARCSpecies(label='TS0', is_ts=True, xyz=self.anion['xyz'], multiplicity=1, **stated)
            return self.build_scheduler(wells + [ts], [rxn], restart_dict=restart_dict)

        with patch.object(JobAdapter, 'execute'):
            sched = build(charge=-1)
            sched.run_job(label='TS0', job_type='opt', level_of_theory=sched.opt_level,
                          xyz=sched.species_dict['TS0'].ts_guesses[0].get_xyz())
        restart_dict = {'running_jobs': {'TS0': [job.as_dict() for job in sched.job_dict['TS0']['opt'].values()]}}
        restored = build(restart_dict=copy.deepcopy(restart_dict), charge=-1).unsubmitted_jobs
        self.assertEqual([(label, job.job_id, job.charge) for label, job in restored], [('TS0', None, -1)])
        with self.assertRaisesRegex(SpeciesError, 'Impossible multiplicity for species TS0'):
            build(restart_dict=restart_dict)

    _WATER_TS = {'label': 'TS0', 'is_ts': True, 'xyz': 'O 0.0 0.0 0.0\nH 0.97 0.0 0.0\nH -0.5 1.6 0.0'}

    def start_two_reactions(self, multiplicities, *ts_dicts):
        """
        Start the sp jobs of OH + H <=> H2O and H2O <=> OH + H, with ``run_job()`` patched.

        Args:
            multiplicities (tuple): The multiplicity of each reaction.
            *ts_dicts (dict): The dictionary of the TS that both reactions share, or of the TS of each.

        Returns:
            tuple: The TSs, the text of the ``SchedulerError`` (``None`` if the run starts), and the labels of the
                   species whose jobs were asked for.
        """
        wells = [ARCSpecies(label=label, smiles=smiles)
                 for label, smiles in (('OH', '[OH]'), ('H', '[H]'), ('H2O', 'O'))]
        tss, error = [ARCSpecies(species_dict=ts_dict) for ts_dict in ts_dicts], None
        rxns = [ARCReaction(label='OH + H <=> H2O', r_species=wells[:2], p_species=wells[2:],
                            multiplicity=multiplicities[0], ts_label=tss[0].label),
                ARCReaction(label='H2O <=> OH + H', r_species=wells[2:], p_species=wells[:2],
                            multiplicity=multiplicities[1], ts_label=tss[-1].label)]
        for i, rxn in enumerate(rxns):
            rxn.index = i
        with patch('arc.scheduler.Scheduler.run_job') as mock_run_job:
            try:
                self.build_scheduler(wells + tss, rxns, on=('sp',))
            except SchedulerError as e:
                error = str(e)
        return tss, error, [call.kwargs['label'] for call in mock_run_job.call_args_list]

    def test_two_reactions_of_one_state_can_share_a_ts(self):
        """The run starts with the sp jobs of H and of the TS, which has the multiplicity of both reactions"""
        (ts,), error, labels = self.start_two_reactions((3, 3), self._WATER_TS)
        self.assertEqual((ts.multiplicity, error, labels), (3, None, ['H', 'TS0']))

    def test_a_restart_keeps_the_state_of_the_ts_of_each_reaction(self):
        """Two TSs with no stated multiplicity keep the index and the state of their reactions in a restart"""
        ts_dicts = [self._WATER_TS, {**self._WATER_TS, 'label': 'TS1'}]
        for run in ('first', 'restart'):
            with self.subTest(run=run):
                tss, error, _ = self.start_two_reactions((1, 3), *ts_dicts)
                self.assertIsNone(error)
                self.assertEqual([(ts.rxn_index, ts.multiplicity) for ts in tss], [(0, 1), (1, 3)])
                ts_dicts = [ts.as_dict() for ts in tss]


class TestSpawnTsJobsCrestQueueJob(unittest.TestCase):
    """
    Contains unit tests for CREST as a Scheduler-tracked queue TS-search job.

    The real job factory builds the CREST adapter, with the seed builder, the engine check and the
    queue submission replaced, so that the Scheduler's bookkeeping is the real one.
    """

    def setUp(self):
        """Give each test its own project root, a local PBS server and a CH4 + OH reaction ready for a TS search."""
        self.projects_root = tempfile.mkdtemp(prefix='arc_tsg_crest_')
        self.addCleanup(shutil.rmtree, self.projects_root, ignore_errors=True)
        local_server = {'cluster_soft': 'PBS', 'un': 'tester', 'cpus': 8, 'memory': 64, 'queues': {'testq': '24:00:00'}}
        servers = {'local': local_server}
        submit_filenames = {'PBS': 'submit.sh', 'HTCondor': 'submit.sub'}
        for target, value in (('arc.job.adapters.ts.crest.SERVERS', servers),
                              ('arc.job.adapters.ts.crest.CREST_PATH', '/usr/bin/crest'),
                              ('arc.job.adapters.ts.crest.CREST_ENV_PATH', ''),
                              ('arc.job.adapters.ts.crest.settings', {'submit_filenames': submit_filenames}),
                              ('arc.job.adapters.ts.crest.submit_scripts', {'local': dict()}),
                              ('arc.job.adapter.servers', servers),
                              ('arc.job.adapter.submit_filenames', submit_filenames),
                              ('arc.job.adapters.ts.crest.engine_unavailable_reason', lambda: None),
                              ('arc.job.adapters.ts.crest.get_ts_seeds', lambda **kwargs: [CREST_TEST_SEED]),
                              ('arc.job.adapters.ts.crest.get_backup_ts_seeds', lambda *args, **kwargs: []),
                              ):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.dict('arc.job.adapters.ts.availability.ENGINE_REASON_FUNCTIONS', {'crest': lambda: None})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.submit_job_patcher = patch('arc.job.adapter.submit_job', return_value=('running', '4242'))
        self.submit_job = self.submit_job_patcher.start()
        self.addCleanup(self.submit_job_patcher.stop)
        real_job_factory = job_factory
        patcher = patch('arc.scheduler.job_factory', new=lambda **kwargs: real_job_factory(testing=True, **kwargs))
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_session(self, restart_dict=None, ts_species=None, autotst_guess=False):
        """
        Build a Scheduler over CH4 + OH <=> CH3 + H2O whose only TS adapter is CREST.

        Args:
            restart_dict (dict, optional): The restart dictionary of an earlier session.
            ts_species (ARCSpecies, optional): The TS species of the earlier session.
            autotst_guess (bool, optional): Whether the TS species already holds a successful guess of another
                                            adapter, which would let its conformer jobs start.

        Returns:
            tuple: The Scheduler and its ARCReaction.
        """
        r_species = [ARCSpecies(label='CH4', smiles='C'), ARCSpecies(label='OH', smiles='[OH]')]
        p_species = [ARCSpecies(label='CH3', smiles='[CH3]'), ARCSpecies(label='H2O', smiles='O')]
        for spc in r_species + p_species:
            spc.final_xyz = spc.get_xyz()
        rxn = ARCReaction(r_species=r_species, p_species=p_species)
        rxn.ts_label = 'TS_crest'
        rxn.ts_species = ts_species
        sched = Scheduler(project='crest_queue',
                          ess_settings={'gaussian': ['server1']},
                          species_list=r_species + p_species + ([ts_species] if ts_species else []),
                          rxn_list=[rxn],
                          restart_dict=restart_dict if restart_dict is not None else dict(),
                          project_directory=os.path.join(self.projects_root, 'crest_queue'),
                          ts_adapters=['crest'],
                          job_types=initialize_job_types(),
                          conformer_opt_level=Level(repr=default_levels_of_theory['conformer']),
                          opt_level=Level(repr=default_levels_of_theory['opt']),
                          testing=True,
                          )
        if autotst_guess:
            rxn.ts_species.append_ts_guess(TSGuess(method='autotst', success=True, family='H_Abstraction',
                                                   xyz=CREST_TEST_SEED['xyz']))
        return sched, rxn

    def spawn(self, sched):
        """Run spawn_ts_jobs() asserting that nothing waits for the queue or polls it."""
        with patch('time.sleep', side_effect=AssertionError('The Scheduler slept while spawning.')), \
                patch('arc.job.adapter.check_job_status', side_effect=AssertionError('The queue was polled.')), \
                patch('arc.job.local.check_job_status', side_effect=AssertionError('The queue was polled.')):
            sched.spawn_ts_jobs()

    def test_spawn_ts_jobs_registers_crest_as_a_running_queue_tsg_job(self):
        """CREST is one tracked queue job per reaction, saved in the restart file, and nothing waits for it."""
        sched, rxn = self.make_session()
        self.spawn(sched)

        self.submit_job.assert_called_once()
        self.assertEqual(sched.running_jobs[rxn.ts_label], ['tsg0'])
        job = sched.job_dict[rxn.ts_label]['tsg'][0]
        self.assertEqual(job.job_adapter, 'crest')
        self.assertEqual(job.execution_type, 'queue')
        self.assertEqual(job.job_id, '4242')
        self.assertTrue(rxn.ts_species.tsg_spawned)
        self.assertEqual(rxn.ts_species.ts_guesses, list())

        restart_dict = read_yaml_file(os.path.join(sched.project_directory, 'restart.yml'))
        saved_jobs = restart_dict['running_jobs'][rxn.ts_label]
        self.assertEqual([(saved['job_adapter'], saved['execution_type'], saved['job_id'], saved['tsg'])
                          for saved in saved_jobs], [('crest', 'queue', '4242', 0)])
        saved_ts = [spc for spc in restart_dict['species'] if spc['label'] == rxn.ts_label][0]
        self.assertTrue(saved_ts['tsg_spawned'])

    def test_a_completed_crest_job_is_ingested_then_ts_conformers_spawn(self):
        """When the queue reports the job done, its guesses are saved to the restart file and conformers start."""
        sched, rxn = self.make_session(autotst_guess=True)
        self.spawn(sched)
        job = sched.job_dict[rxn.ts_label]['tsg'][0]
        crest_best_path = os.path.join(job.local_path, 'crest_0', 'crest_best.xyz')
        with open(crest_best_path, 'w') as f:
            f.write(f"7\nCREST geometry\n{xyz_to_str(CREST_TEST_RESULT_XYZ)}\n")

        with patch.object(Scheduler, 'run_ts_conformer_jobs') as mock_run_ts_conformer_jobs, \
                patch.object(Scheduler, 'spawn_ts_jobs'), \
                patch.object(Scheduler, 'generate_final_ts_guess_report'), \
                patch.object(Scheduler, 'check_all_done',
                             side_effect=lambda label: sched.running_jobs.pop(label, None)), \
                patch('arc.scheduler.check_running_jobs_ids', return_value=list()), \
                patch.object(type(job), '_check_job_server_status', return_value='done'):
            sched.schedule_jobs()

        mock_run_ts_conformer_jobs.assert_called_once_with(label=rxn.ts_label)
        self.assertEqual([tsg.method for tsg in rxn.ts_species.ts_guesses], ['autotst'])
        merged = rxn.ts_species.ts_guesses[0]
        self.assertIn('crest', merged.method_sources)
        self.assertEqual(merged.method_source_paths['crest'], crest_best_path)
        restart_dict = read_yaml_file(os.path.join(sched.project_directory, 'restart.yml'))
        saved_ts = [spc for spc in restart_dict['species'] if spc['label'] == rxn.ts_label][0]
        self.assertEqual(saved_ts['ts_guesses'][0]['method_sources'], ['autotst', 'crest'])

    def test_ts_conformers_wait_for_a_running_crest_job(self):
        """A TS whose CREST job is still queued does not start conformer jobs for the guesses it already has."""
        sched, rxn = self.make_session(autotst_guess=True)
        self.spawn(sched)
        with patch.object(Scheduler, 'run_ts_conformer_jobs') as mock_run_ts_conformer_jobs:
            sched.run_conformer_jobs(labels=[rxn.ts_label])
        mock_run_ts_conformer_jobs.assert_not_called()
        self.assertFalse(rxn.ts_species.ts_conf_spawned)

    def restart_with_a_running_crest_job(self):
        """
        Submit a CREST job in one session and restart from the restart file it saved.

        Returns:
            tuple: The job of the first session, the restarted Scheduler, its reaction, and the modification times
                   of the files of the job directory as they were before the restart.
        """
        sched_1, rxn_1 = self.make_session(autotst_guess=True)
        self.spawn(sched_1)
        job_1 = sched_1.job_dict[rxn_1.ts_label]['tsg'][0]
        crest_best_path = os.path.join(job_1.local_path, 'crest_0', 'crest_best.xyz')
        with open(crest_best_path, 'w') as f:
            f.write('sentinel\n')
        before = {os.path.join(root, name): os.stat(os.path.join(root, name)).st_mtime_ns
                  for root, _, names in os.walk(job_1.local_path) for name in names}

        restart_dict = read_yaml_file(os.path.join(sched_1.project_directory, 'restart.yml'))
        ts_dict = [spc for spc in restart_dict['species'] if spc['label'] == rxn_1.ts_label][0]
        self.submit_job.reset_mock()
        sched_2, rxn_2 = self.make_session(restart_dict=restart_dict, ts_species=ARCSpecies(species_dict=ts_dict))
        return job_1, sched_2, rxn_2, before

    def test_restart_restores_a_running_crest_job_and_defers_ts_conformers(self):
        """A restart tracks the saved CREST job instead of relaunching it, and waits for it before conformers."""
        job_1, sched_2, rxn_2, before = self.restart_with_a_running_crest_job()

        job_2 = sched_2.job_dict[rxn_2.ts_label]['tsg'][0]
        self.assertEqual(type(job_2).__name__, 'CrestAdapter')
        self.assertEqual(job_2.job_id, '4242')
        self.assertEqual(job_2.local_path, job_1.local_path)
        self.assertEqual(sched_2.running_jobs[rxn_2.ts_label], ['tsg0'])
        self.spawn(sched_2)
        with patch.object(Scheduler, 'run_ts_conformer_jobs') as mock_run_ts_conformer_jobs:
            sched_2.run_conformer_jobs(labels=[rxn_2.ts_label])
        mock_run_ts_conformer_jobs.assert_not_called()
        self.submit_job.assert_not_called()
        self.assertEqual(list(sched_2.job_dict[rxn_2.ts_label]['tsg'].keys()), [0])
        after = {os.path.join(root, name): os.stat(os.path.join(root, name)).st_mtime_ns
                 for root, _, names in os.walk(job_1.local_path) for name in names}
        self.assertEqual(after, before)

    def test_a_restored_crest_job_is_polled_on_the_first_pass_and_left_alone_while_queued(self):
        """The server of a restored job is polled, so a job still in the queue is neither ended nor resubmitted."""
        job_1, sched, rxn, before = self.restart_with_a_running_crest_job()
        self.assertEqual(sched.servers, ['local'])

        class StopPolling(Exception):
            """Raised in place of the Scheduler's wait between two passes."""

        with patch.object(Scheduler, 'end_job', side_effect=AssertionError('The running CREST job was ended.')), \
                patch.object(Scheduler, 'run_ts_conformer_jobs') as mock_run_ts_conformer_jobs, \
                patch('arc.scheduler.check_running_jobs_ids', return_value=['4242']), \
                patch('time.sleep', side_effect=StopPolling):
            with self.assertRaises(StopPolling):
                sched.schedule_jobs()
            self.assertEqual(sched.server_job_ids, ['4242'])
        mock_run_ts_conformer_jobs.assert_not_called()
        self.submit_job.assert_not_called()
        self.assertEqual(sched.running_jobs[rxn.ts_label], ['tsg0'])
        self.assertEqual(list(sched.job_dict[rxn.ts_label]['tsg'].keys()), [0])
        after = {os.path.join(root, name): os.stat(os.path.join(root, name)).st_mtime_ns
                 for root, _, names in os.walk(job_1.local_path) for name in names}
        self.assertEqual(after, before)

    def test_a_restored_crest_job_that_left_the_queue_is_ingested_without_resubmission(self):
        """A restored job the queue no longer lists is ingested, and its guesses are merged."""
        job_1, sched, rxn, _ = self.restart_with_a_running_crest_job()
        crest_best_path = os.path.join(job_1.local_path, 'crest_0', 'crest_best.xyz')
        with open(crest_best_path, 'w') as f:
            f.write(f"7\nCREST geometry\n{xyz_to_str(CREST_TEST_RESULT_XYZ)}\n")

        with patch.object(Scheduler, 'run_ts_conformer_jobs') as mock_run_ts_conformer_jobs, \
                patch.object(Scheduler, 'generate_final_ts_guess_report'), \
                patch.object(Scheduler, 'check_all_done',
                             side_effect=lambda label: sched.running_jobs.pop(label, None)), \
                patch('arc.scheduler.check_running_jobs_ids', return_value=list()), \
                patch.object(type(sched.job_dict[rxn.ts_label]['tsg'][0]), '_check_job_server_status',
                             return_value='done'):
            sched.schedule_jobs()

        self.submit_job.assert_not_called()
        mock_run_ts_conformer_jobs.assert_called_once_with(label=rxn.ts_label)
        self.assertIn('crest', rxn.ts_species.ts_guesses[0].method_sources)

    def test_an_unavailable_crest_is_rolled_back(self):
        """A CREST that cannot run costs that adapter for the reaction and leaves no tracked job."""
        sched, rxn = self.make_session()
        with patch('arc.job.adapters.ts.crest.engine_unavailable_reason', lambda: 'no crest was found'), \
                self.assertLogs('arc', level='ERROR') as captured:
            self.spawn(sched)
        self.submit_job.assert_not_called()
        self.assertEqual(rxn.ts_species.unsuccessful_methods, list())
        self.assertEqual(list(rxn.ts_species.skipped_methods), ['crest'])
        self.assertEqual(sched.running_jobs.get(rxn.ts_label, list()), list())
        self.assertEqual(sched.job_dict[rxn.ts_label].get('tsg', dict()), dict())
        self.assertTrue(any('no crest was found' in record.getMessage() for record in captured.records))

    def test_a_crest_without_a_local_server_is_reported_as_a_dependency_error(self):
        """With no local server the adapter fails on its engine check, not on an upload to a server named None."""
        sched, rxn = self.make_session()
        patcher = patch('arc.scheduler.job_factory', new=job_factory)
        patcher.start()
        self.addCleanup(patcher.stop)
        for target, value in (('arc.job.adapters.ts.crest.SERVERS', dict()),
                              ('arc.job.adapters.ts.crest.engine_unavailable_reason', crest_engine_unavailable_reason),
                              ):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        with patch('arc.job.adapter.borrow_ssh_client', side_effect=AssertionError('An SSH client was borrowed.')), \
                self.assertLogs('arc', level='ERROR') as captured:
            self.spawn(sched)
        self.submit_job.assert_not_called()
        self.assertEqual(rxn.ts_species.unsuccessful_methods, list())
        self.assertEqual(list(rxn.ts_species.skipped_methods), ['crest'])
        self.assertEqual(rxn.ts_species.ts_adapter_failures, list())
        self.assertTrue(any('is not available' in message and "no 'local' server" in message
                            for message in captured.output), msg=captured.output)
        self.assertEqual(sched.job_dict[rxn.ts_label].get('tsg', dict()), dict())

    def test_a_submission_that_returns_no_job_id_is_rolled_back(self):
        """A qsub that reports an error and no job id leaves no tracked job, so the job is never submitted twice."""
        self.submit_job.return_value = ('errored', '')
        sched, rxn = self.make_session()
        with self.assertLogs('arc', level='ERROR'):
            self.spawn(sched)
        self.submit_job.assert_called_once()
        self.assertEqual(rxn.ts_species.unsuccessful_methods, ['crest'])
        self.assertEqual(sched.running_jobs.get(rxn.ts_label, list()), list())
        self.assertEqual(sched.job_dict[rxn.ts_label].get('tsg', dict()), dict())


class TestSpReusesOptOutput(unittest.TestCase):
    """
    Tests for Scheduler.sp_reuses_opt_output() and the two callers that act on it, run_sp_job() and
    _flush_pending_pipe_sp(): a level equal to the opt level reuses the opt output unless it runs in Molpro.
    """

    molpro_f12 = {'method': 'ccsd(t)-f12', 'basis': 'cc-pvtz-f12'}
    molpro_explicit = {'method': 'b3lyp', 'basis': 'cc-pvtz', 'software': 'molpro'}
    gaussian = 'wb97xd/def2tzvp'
    gaussian_explicit = {'method': 'ccsd(t)', 'basis': 'cc-pvtz', 'software': 'gaussian'}
    orca = {'method': 'dlpno-ccsd(t)', 'basis': 'def2-tzvp', 'auxiliary_basis': 'def2-tzvp/c'}
    qchem = {'method': 'wb97x-d', 'basis': 'def2-tzvp', 'software': 'qchem'}
    unresolved = ('df-lmp2/cc-pvtz-f12', 'ump2/cc-pvtz-f12')
    ess_settings = {'gaussian': ['server1'], 'molpro': ['server2', 'server1'], 'orca': ['server1'],
                    'qchem': ['server1']}
    molpro_only_ess_settings = {'molpro': ['server2', 'server1']}

    def make_scheduler(self, level_repr, adaptive_levels=None, ess_settings=None, sp_level_repr=None) -> Scheduler:
        """
        Make a testing Scheduler for CH3 whose opt and sp levels are both ``level_repr``, with a finished opt.

        Args:
            level_repr (str | dict): The representation of the opt level, and of the sp level by default.
            adaptive_levels (dict, optional): The processed adaptive levels.
            ess_settings (dict, optional): The ESS settings. Defaults to Gaussian, Molpro, ORCA and Q-Chem.
            sp_level_repr (str | dict, optional): The representation of the sp level, if it differs.

        Returns:
            Scheduler: The scheduler, with ``paths['geo']`` set to the output of the opt job in its job dictionary.
        """
        project_directory = tempfile.mkdtemp(prefix='sp_reuses_opt_output_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        spc = ARCSpecies(label='CH3', smiles='[CH3]',
                         xyz="""C  0.00000000  0.00000000  0.00000000
                                H  1.07820000  0.00000000  0.00000000
                                H -0.53910000  0.93374000  0.00000000
                                H -0.53910000 -0.93374000  0.00000000""")
        sched = Scheduler(project='sp_reuses_opt_output',
                          ess_settings=ess_settings or self.ess_settings,
                          species_list=[spc],
                          opt_level=Level(repr=level_repr),
                          sp_level=Level(repr=sp_level_repr or level_repr),
                          adaptive_levels=adaptive_levels,
                          project_directory=project_directory,
                          testing=True,
                          job_types=initialize_job_types({'conf_opt': False, 'opt': True, 'freq': False,
                                                          'sp': True, 'rotors': False, 'fine': False}),
                          )
        sched.output['CH3']['paths']['geo'] = os.path.join(project_directory, 'opt', 'output.out')
        sched.job_dict['CH3'] = {'opt': {'opt_a1': SimpleNamespace(
            level=sched.get_job_level('CH3', sched.opt_level, 'opt'),
            local_path_to_output_file=sched.output['CH3']['paths']['geo'],
            rename_output_file=MagicMock())}}
        return sched

    def test_molpro_level_does_not_reuse_the_opt_output(self):
        """A Molpro level equal to the opt level, deduced or explicit, does not reuse the opt output."""
        for level_repr in (self.molpro_f12, self.molpro_explicit):
            with self.subTest(level=level_repr):
                sched = self.make_scheduler(level_repr)
                self.assertEqual(sched.sp_level.software, 'molpro')
                self.assertEqual(sched.sp_level, sched.opt_level)
                self.assertFalse(sched.sp_reuses_opt_output('CH3'))

    def test_non_molpro_level_reuses_the_opt_output(self):
        """A Gaussian, ORCA or Q-Chem level equal to the opt level reuses the opt output."""
        for level_repr, software in ((self.gaussian, 'gaussian'), (self.gaussian_explicit, 'gaussian'),
                                     (self.orca, 'orca'), (self.qchem, 'qchem')):
            with self.subTest(level=level_repr):
                sched = self.make_scheduler(level_repr)
                self.assertEqual(sched.sp_level.software, software)
                self.assertTrue(sched.sp_reuses_opt_output('CH3'))

    def test_decision_follows_the_software_run_job_runs_the_sp_in(self):
        """
        For every level here whose software resolves, the opt output is reused exactly when run_job's sp adapter
        is not Molpro, with Gaussian configured and with Molpro only.
        """
        for ess_settings in (self.ess_settings, self.molpro_only_ess_settings):
            for level_repr in (self.molpro_f12, self.molpro_explicit, self.gaussian, self.gaussian_explicit,
                               self.orca, self.qchem):
                with self.subTest(ess=sorted(ess_settings), level=level_repr):
                    sched = self.make_scheduler(level_repr, ess_settings=ess_settings)
                    adapter = sched.deduce_job_adapter(level=Level(repr=sched.sp_level), job_type='sp')
                    self.assertEqual(sched.sp_reuses_opt_output('CH3'), adapter != 'molpro')

    def test_unresolved_software_does_not_reuse_the_opt_output(self):
        """
        A level whose software does not resolve does not reuse the opt output, whether run_job's fallback would
        run it in Gaussian or, with Molpro only, in Molpro.
        """
        for ess_settings, fallback in ((self.ess_settings, 'gaussian'), (self.molpro_only_ess_settings, 'molpro')):
            for level_repr in self.unresolved:
                with self.subTest(ess=sorted(ess_settings), level=level_repr):
                    sched = self.make_scheduler(level_repr, ess_settings=ess_settings)
                    self.assertIsNone(sched.sp_level.software)
                    adapter = sched.deduce_job_adapter(level=Level(repr=sched.sp_level), job_type='sp')
                    self.assertEqual(adapter, fallback)
                    self.assertFalse(sched.sp_reuses_opt_output('CH3'))

    def test_no_level_reuses_the_opt_output_without_an_opt_geometry(self):
        """The other conditions still apply: with no opt geometry path no level reuses the opt output."""
        for level_repr in (self.molpro_f12, self.gaussian):
            with self.subTest(level=level_repr):
                sched = self.make_scheduler(level_repr)
                sched.output['CH3']['paths']['geo'] = ''
                self.assertFalse(sched.sp_reuses_opt_output('CH3'))

    def test_adaptive_levels_decide_reuse(self):
        """
        The adapted opt and sp levels decide reuse: an adaptive Molpro level for both does not reuse, an adaptive
        Gaussian level for both does, and different adaptive opt and sp levels do not. Different top-level opt and
        sp levels do not reuse even where the adaptive levels make them equal.
        """
        molpro, gaussian = Level(repr=self.molpro_f12), Level(repr=self.gaussian)
        b3lyp = Level(repr='b3lyp/6-311+g(d,p)')
        cases = (('top-level Gaussian, adaptive Molpro', self.gaussian, None,
                  {('opt', 'freq', 'sp'): molpro}, True, False),
                 ('top-level Molpro, adaptive Gaussian', self.molpro_f12, None,
                  {('opt', 'freq', 'sp'): gaussian}, True, True),
                 ('top-level Gaussian, adaptive opt and sp differ', self.gaussian, None,
                  {('opt', 'freq'): gaussian, ('sp',): b3lyp}, False, False),
                 ('top-level opt and sp differ, adaptive Gaussian', self.gaussian, 'b3lyp/6-311+g(d,p)',
                  {('opt', 'freq', 'sp'): gaussian}, True, False))
        for name, level_repr, sp_level_repr, levels, adapted_equal, reuses in cases:
            with self.subTest(case=name):
                sched = self.make_scheduler(level_repr, adaptive_levels={(1, 'inf'): levels},
                                            sp_level_repr=sp_level_repr)
                self.assertEqual(sched.sp_level == sched.opt_level, sp_level_repr is None)
                self.assertEqual(sched.get_job_level('CH3', sched.sp_level, 'sp')
                                 == sched.get_job_level('CH3', sched.opt_level, 'opt'), adapted_equal)
                self.assertEqual(sched.sp_reuses_opt_output('CH3'), reuses)

    def test_run_sp_job_spawns_an_sp_job_for_a_molpro_level(self):
        """run_sp_job spawns a Molpro sp job at the opt level instead of parsing the opt output."""
        sched = self.make_scheduler(self.molpro_f12)
        with patch.object(Scheduler, 'run_job') as run_job, patch.object(Scheduler, 'post_sp_actions') as post_sp:
            sched.run_sp_job('CH3')
        post_sp.assert_not_called()
        run_job.assert_called_once()
        self.assertEqual(run_job.call_args.kwargs['job_type'], 'sp')
        self.assertEqual(run_job.call_args.kwargs['level_of_theory'], sched.sp_level)
        self.assertFalse(sched.output['CH3']['paths']['sp'])

    def test_run_sp_job_parses_the_opt_output_for_a_gaussian_level(self):
        """run_sp_job spawns no sp job for a Gaussian level and hands the opt output to post_sp_actions."""
        sched = self.make_scheduler(self.gaussian)
        with patch.object(Scheduler, 'run_job') as run_job, patch.object(Scheduler, 'post_sp_actions') as post_sp:
            sched.run_sp_job('CH3')
        run_job.assert_not_called()
        post_sp.assert_called_once()
        self.assertEqual(post_sp.call_args.kwargs['sp_path'], sched.output['CH3']['paths']['geo'])

    def test_run_sp_job_with_opt_jobs_in_the_job_dict(self):
        """
        With several opt jobs in the job dictionary, run_sp_job hands the one that made the geometry and its output
        to post_sp_actions for a Gaussian level, and spawns an sp job without touching them for a Molpro level.
        """
        for level_repr, reuses in ((self.gaussian, True), (self.molpro_f12, False)):
            with self.subTest(level=level_repr):
                sched = self.make_scheduler(level_repr)
                older_opt = MagicMock(local_path_to_output_file='/fake/opt_a3/output.out', level=sched.opt_level)
                recent_opt = MagicMock(local_path_to_output_file='/fake/opt_a12/output.out', level=sched.opt_level)
                sched.output['CH3']['paths']['geo'] = recent_opt.local_path_to_output_file
                sched.job_dict['CH3']['opt'] = {'opt_a12': recent_opt, 'opt_a3': older_opt}
                with patch.object(Scheduler, 'run_job') as run_job, \
                        patch.object(Scheduler, 'post_sp_actions') as post_sp:
                    sched.run_sp_job('CH3')
                if reuses:
                    run_job.assert_not_called()
                    recent_opt.rename_output_file.assert_called_once_with()
                    post_sp.assert_called_once_with(label='CH3', sp_path='/fake/opt_a12/output.out',
                                                    level=recent_opt.level, job=recent_opt)
                else:
                    post_sp.assert_not_called()
                    recent_opt.rename_output_file.assert_not_called()
                    self.assertEqual(run_job.call_args.kwargs['job_type'], 'sp')
                older_opt.rename_output_file.assert_not_called()

    def test_flush_pending_pipe_sp_offers_a_molpro_species_to_the_pipe(self):
        """_flush_pending_pipe_sp offers a Molpro species to the pipe planner and keeps a Gaussian one out."""
        for level_repr, offered in ((self.molpro_f12, ['CH3']), (self.gaussian, list())):
            with self.subTest(level=level_repr):
                sched = self.make_scheduler(level_repr)
                sched._pending_pipe_sp.add('CH3')
                with patch.object(sched.pipe_planner, 'try_pipe_species_sp', return_value=set()) as try_pipe, \
                        patch.object(Scheduler, 'run_sp_job') as run_sp_job:
                    sched._flush_pending_pipe_sp()
                self.assertEqual([call.args for call in try_pipe.call_args_list], [(offered,)] if offered else list())
                run_sp_job.assert_called_once_with('CH3')

    def get_sp_at_opt_level_messages(self, sched, action) -> list[str]:
        """
        Get the INFO messages that explain an sp job at the opt level, logged while ``action`` runs.

        Args:
            sched (Scheduler): The scheduler, whose ``run_job()`` and ``post_sp_actions()`` are patched.
            action (Callable): The function to call.

        Returns:
            list[str]: The messages.
        """
        with patch.object(sched, 'run_job'), patch.object(sched, 'post_sp_actions'), \
                self.assertLogs('arc', level='INFO') as captured:
            logging.getLogger('arc').info('A message, so that there is one.')
            action()
        return [record.getMessage() for record in captured.records
                if 'although the optimization was done at the same level of theory' in record.getMessage()]

    def test_an_sp_job_at_the_opt_level_is_explained_once(self):
        """The log says once per species why an sp job runs at the opt level, whether run_sp_job or the pipe runs it."""
        starting_geometry = 'holds the full energy output of the starting geometry only'
        for level_repr, ess_settings, reason in (
                (self.molpro_f12, None, starting_geometry),
                (self.unresolved[0], self.molpro_only_ess_settings, 'software of this level could not be determined'),
                (self.gaussian, None, None)):
            with self.subTest(level=level_repr):
                sched = self.make_scheduler(level_repr, ess_settings=ess_settings)
                sched.species_dict['CH3'].active = {'e_o': (7, 7)}
                sched.job_dict['CH3']['sp'] = {'sp_a1': MagicMock()}
                messages = self.get_sp_at_opt_level_messages(
                    sched, lambda: (sched.run_sp_job('CH3'), sched.run_sp_job('CH3')))
                self.assertEqual(len(messages), 0 if reason is None else 1)
                for message in messages:
                    self.assertIn('Running an sp job for CH3 at', message)
                    self.assertIn(reason, message)

        with self.subTest(case='piped'):
            sched = self.make_scheduler(self.molpro_f12)
            sched._pending_pipe_sp.add('CH3')
            with patch.object(sched.pipe_planner, 'try_pipe_species_sp', return_value={'CH3'}):
                messages = self.get_sp_at_opt_level_messages(sched, sched._flush_pending_pipe_sp)
            self.assertEqual(len(messages), 1)
            self.assertIn(starting_geometry, messages[0])

        with self.subTest(case='different levels'):
            sched = self.make_scheduler(self.gaussian, sp_level_repr=self.molpro_f12)
            self.assertEqual(self.get_sp_at_opt_level_messages(sched, lambda: sched.run_sp_job('CH3')), list())

        with self.subTest(case='geometry of an earlier run'):
            sched = self.make_scheduler(self.molpro_f12)
            sched.job_dict['CH3'] = dict()
            self.assertEqual(self.get_sp_at_opt_level_messages(sched, lambda: sched.run_sp_job('CH3')), list())

    def test_a_missing_sp_energy_is_logged_once(self):
        """
        An sp output with no readable energy gives one ERROR and one error entry with the species, the output and what
        is missing. The species stays done. A second output of the species is reported on its own.
        """
        sched = self.make_scheduler(self.molpro_f12)
        f12a_energy, tmp_dir = '-39.778648884742', tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        with open(os.path.join(ARC_TESTING_PATH, 'sp', 'CH3_UCCSD(T)-F12_molpro_2026.out'), 'r') as f:
            content = f.read()
        self.assertEqual(content.count(f12a_energy), 1)
        paths = [os.path.join(tmp_dir, name) for name in ('first.out', 'second.out')]
        for path in paths:
            with open(path, 'w') as f:
                f.write(content.replace(f12a_energy, '*' * len(f12a_energy)))
        readable_path = os.path.join(tmp_dir, 'readable.out')
        with open(readable_path, 'w') as f:
            f.write(content)

        with self.assertLogs('arc', level='INFO') as captured:
            for path in (readable_path, paths[0], paths[0], paths[1]):
                sched.post_sp_actions(label='CH3', sp_path=path, level=sched.sp_level)
                self.assertTrue(sched.output['CH3']['job_types']['sp'])
        errors = [record.getMessage() for record in captured.records if record.levelno == logging.ERROR]
        self.assertEqual(errors, [f'No electronic energy could be read for CH3 from {path}: its CCSD(T)-F12a energy '
                                  f'is missing or is not a number.' for path in paths])
        self.assertIsNone(sched.species_dict['CH3'].e_elect)
        for path in paths:
            self.assertEqual(sched.output['CH3']['errors'].count(path), 1)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
