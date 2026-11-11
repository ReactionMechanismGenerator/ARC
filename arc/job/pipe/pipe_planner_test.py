#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.job.pipe.pipe_planner module
"""

import functools
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from arc.job.pipe.pipe_coordinator import PipeCoordinator
from arc.job.pipe.pipe_planner import PipePlanner, rotor_scan_resolution
from arc.level import Level
from arc.scheduler import Scheduler
from arc.species import ARCSpecies


_pipe_patches = []


def setUpModule():
    """Enable pipe mode for all tests in this module."""
    global _pipe_patches
    pipe_vals = {'enabled': True, 'min_tasks': 10, 'max_workers': 100,
                 'max_attempts': 3, 'lease_duration_hrs': 24}
    for target in ('arc.job.pipe.pipe_coordinator.pipe_settings',
                    'arc.job.pipe.pipe_planner.pipe_settings'):
        p = patch.dict(target, pipe_vals)
        p.start()
        _pipe_patches.append(p)


def tearDownModule():
    """Restore pipe settings."""
    global _pipe_patches
    for p in _pipe_patches:
        p.stop()
    _pipe_patches.clear()


def _make_mock_sched(project_directory):
    """Create a mock Scheduler with attributes the planner needs."""
    sched = MagicMock()
    sched.project_directory = project_directory
    sched.memory = 14.0
    sched.conformer_opt_level = Level(method='b97d3', basis='6-31+g(d,p)')
    sched.conformer_sp_level = Level(method='wb97xd', basis='def2-tzvp')
    sched.sp_level = Level(method='wb97xd', basis='def2-tzvp')
    sched.freq_level = Level(method='wb97xd', basis='def2-tzvp')
    sched.scan_level = Level(method='wb97xd', basis='def2-tzvp')
    sched.irc_level = Level(method='wb97xd', basis='def2-tzvp')
    # PipeCoordinator refuses pipe for non-'local' servers (remote pipe
    # support lives on a separate branch — see pipe_coordinator.py:70-76).
    sched.ess_settings = {'gaussian': ['local']}
    sched.job_types = {'conf_opt': True, 'conf_sp': True, 'opt': True,
                       'freq': True, 'sp': True, 'rotors': True}
    spc = ARCSpecies(label='H2O', smiles='O')
    spc.conformers = [{'symbols': ('O',), 'isotopes': (16,),
                       'coords': ((0.0, 0.0, float(i)),)}
                      for i in range(12)]
    spc.conformer_energies = [None] * 12
    spc.rotors_dict = {i: {'torsion': [0, 1, 2, 3], 'success': None}
                       for i in range(12)}
    sched.species_dict = {'H2O': spc}
    sched.output = {'H2O': {'paths': {}, 'job_types': {}}}
    sched.deduce_job_adapter = MagicMock(return_value='gaussian')
    # A real Scheduler defaults this to None (the rotor_scan_resolution input key was not given);
    # spell it out, since a bare MagicMock attribute is truthy and would pose as a run-level value.
    sched.rotor_scan_resolution = None
    sched.adaptive_levels = None
    sched.single_electron_levels = set()
    for method in ('get_job_level', 'determine_adaptive_level', 'get_single_electron_level'):
        setattr(sched, method, functools.partial(getattr(Scheduler, method), sched))
    return sched


class TestTryPipeConformers(unittest.TestCase):
    """Tests for PipePlanner.try_pipe_conformers()."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_planner_test_')
        self.sched = _make_mock_sched(self.tmpdir)
        self.coord = PipeCoordinator(self.sched)
        self.planner = PipePlanner(self.sched, self.coord)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_pipes_when_enough_conformers(self):
        """12 conformers exceeds threshold, all indices should be piped."""
        handled = self.planner.try_pipe_conformers('H2O')
        self.assertEqual(handled, set(range(12)))
        self.assertEqual(len(self.coord.active_pipes), 1)
        run_id = list(self.coord.active_pipes.keys())[0]
        self.assertIn('H2O', run_id)
        self.assertIn('conf_opt', run_id)

    def test_no_pipe_for_few_conformers(self):
        """5 conformers is below threshold."""
        self.sched.species_dict['H2O'].conformers = [None] * 5
        handled = self.planner.try_pipe_conformers('H2O')
        self.assertEqual(handled, set())
        self.assertEqual(len(self.coord.active_pipes), 0)

    def test_no_pipe_for_incore_adapter(self):
        """Incore adapters should not use pipe."""
        self.sched.deduce_job_adapter.return_value = 'torchani'
        handled = self.planner.try_pipe_conformers('H2O')
        self.assertEqual(handled, set())

    def test_task_specs_have_correct_metadata(self):
        """Verify built TaskSpecs have the expected fields."""
        self.planner.try_pipe_conformers('H2O')
        pipe = list(self.coord.active_pipes.values())[0]
        spec = pipe.tasks[0]
        self.assertEqual(spec.task_family, 'conf_opt')
        self.assertEqual(spec.owner_type, 'species')
        self.assertEqual(spec.owner_key, 'H2O')
        self.assertIn('conformer_index', spec.ingestion_metadata)
        self.assertIsNotNone(spec.level)
        self.assertIn('species_dicts', spec.input_payload)


class TestTryPipeConfSp(unittest.TestCase):
    """Tests for PipePlanner.try_pipe_conf_sp()."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_planner_confsp_')
        self.sched = _make_mock_sched(self.tmpdir)
        self.coord = PipeCoordinator(self.sched)
        self.planner = PipePlanner(self.sched, self.coord)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_pipes_conf_sp(self):
        handled = self.planner.try_pipe_conf_sp('H2O', list(range(12)))
        self.assertEqual(handled, set(range(12)))

    def test_no_pipe_when_disabled(self):
        self.sched.job_types['conf_sp'] = False
        handled = self.planner.try_pipe_conf_sp('H2O', list(range(12)))
        self.assertEqual(handled, set())

    def test_no_pipe_when_same_level(self):
        self.sched.conformer_sp_level = self.sched.conformer_opt_level
        handled = self.planner.try_pipe_conf_sp('H2O', list(range(12)))
        self.assertEqual(handled, set())

    def test_no_pipe_for_empty_indices(self):
        handled = self.planner.try_pipe_conf_sp('H2O', [])
        self.assertEqual(handled, set())


class TestTryPipeTsOpt(unittest.TestCase):
    """Tests for PipePlanner.try_pipe_ts_opt()."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_planner_tsopt_')
        self.sched = _make_mock_sched(self.tmpdir)
        self.coord = PipeCoordinator(self.sched)
        self.planner = PipePlanner(self.sched, self.coord)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_pipes_ts_opt(self):
        xyzs = [{'symbols': ('O',), 'isotopes': (16,),
                  'coords': ((0.0, 0.0, float(i)),)}
                 for i in range(12)]
        level = Level(method='wb97xd', basis='def2-tzvp')
        handled = self.planner.try_pipe_ts_opt('H2O', xyzs, level)
        self.assertEqual(handled, set(range(12)))
        pipe = list(self.coord.active_pipes.values())[0]
        self.assertEqual(pipe.tasks[0].task_family, 'ts_opt')

    def test_no_pipe_below_threshold(self):
        xyzs = [{'symbols': ('O',), 'isotopes': (16,), 'coords': ((0, 0, 0),)}] * 5
        level = Level(method='wb97xd', basis='def2-tzvp')
        handled = self.planner.try_pipe_ts_opt('H2O', xyzs, level)
        self.assertEqual(handled, set())


class TestTryPipeSpeciesSp(unittest.TestCase):
    """Tests for PipePlanner.try_pipe_species_sp()."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_planner_sp_')
        self.sched = _make_mock_sched(self.tmpdir)
        # Add more species to exceed threshold
        for i in range(12):
            lbl = f'spc_{i}'
            self.sched.species_dict[lbl] = ARCSpecies(label=lbl, smiles='O')
            self.sched.output[lbl] = {'paths': {}, 'job_types': {}}
        self.coord = PipeCoordinator(self.sched)
        self.planner = PipePlanner(self.sched, self.coord)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_pipes_species_sp(self):
        labels = [f'spc_{i}' for i in range(12)]
        handled = self.planner.try_pipe_species_sp(labels)
        self.assertEqual(handled, set(labels))
        pipe = list(self.coord.active_pipes.values())[0]
        self.assertEqual(pipe.tasks[0].task_family, 'species_sp')

    def test_no_pipe_below_threshold(self):
        handled = self.planner.try_pipe_species_sp(['spc_0', 'spc_1'])
        self.assertEqual(handled, set())


class TestTryPipeIrc(unittest.TestCase):
    """Tests for PipePlanner.try_pipe_irc()."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_planner_irc_')
        self.sched = _make_mock_sched(self.tmpdir)
        for i in range(12):
            lbl = f'ts_{i}'
            self.sched.species_dict[lbl] = ARCSpecies(label=lbl, smiles='O', is_ts=True)
        self.coord = PipeCoordinator(self.sched)
        self.planner = PipePlanner(self.sched, self.coord)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_pipes_irc(self):
        pairs = [(f'ts_{i}', 'forward') for i in range(12)]
        handled = self.planner.try_pipe_irc(pairs)
        self.assertEqual(handled, set(pairs))
        pipe = list(self.coord.active_pipes.values())[0]
        self.assertEqual(pipe.tasks[0].task_family, 'irc')
        self.assertEqual(pipe.tasks[0].ingestion_metadata['irc_direction'], 'forward')

    def test_no_pipe_when_no_irc_level(self):
        self.sched.irc_level = None
        handled = self.planner.try_pipe_irc([(f'ts_{i}', 'forward') for i in range(12)])
        self.assertEqual(handled, set())


class TestTryPipeRotorScans(unittest.TestCase):
    """Tests for PipePlanner.try_pipe_rotor_scans_1d()."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_planner_scan_')
        self.sched = _make_mock_sched(self.tmpdir)
        self.coord = PipeCoordinator(self.sched)
        self.planner = PipePlanner(self.sched, self.coord)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_pipes_scans(self):
        handled = self.planner.try_pipe_rotor_scans_1d('H2O', list(range(12)))
        self.assertEqual(handled, set(range(12)))
        pipe = list(self.coord.active_pipes.values())[0]
        self.assertEqual(pipe.tasks[0].task_family, 'rotor_scan_1d')
        self.assertIn('torsions', pipe.tasks[0].input_payload)
        self.assertIn('rotor_index', pipe.tasks[0].ingestion_metadata)

    def test_no_pipe_below_threshold(self):
        handled = self.planner.try_pipe_rotor_scans_1d('H2O', [0, 1, 2])
        self.assertEqual(handled, set())

    def test_no_pipe_when_no_scan_level(self):
        self.sched.scan_level = None
        handled = self.planner.try_pipe_rotor_scans_1d('H2O', list(range(12)))
        self.assertEqual(handled, set())

    def test_settings_default_scan_res_when_run_level_is_none(self):
        """Without a rotor_scan_resolution input key, the payload carries the settings default."""
        self.planner.try_pipe_rotor_scans_1d('H2O', list(range(12)))
        pipe = list(self.coord.active_pipes.values())[0]
        self.assertTrue(all(task.input_payload['scan_res'] == rotor_scan_resolution
                            for task in pipe.tasks))

    def test_run_level_scan_res_overrides_settings_default(self):
        """The rotor_scan_resolution input key wins over the launching host's settings value."""
        self.sched.rotor_scan_resolution = 4.0
        self.planner.try_pipe_rotor_scans_1d('H2O', list(range(12)))
        pipe = list(self.coord.active_pipes.values())[0]
        self.assertTrue(all(task.input_payload['scan_res'] == 4.0 for task in pipe.tasks))


class TestSingleElectronSpeciesAreNotPiped(unittest.TestCase):
    """Tests that species with a single electron stay out of the pipe batches, which carry the scheduler's level."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_planner_one_electron_')
        self.sched = _make_mock_sched(self.tmpdir)
        dlpno_level = Level(method='dlpno-ccsd(t)', basis='def2-tzvp', auxiliary_basis='def2-tzvp/c')
        for attr in ('conformer_opt_level', 'conformer_sp_level', 'sp_level', 'freq_level', 'scan_level', 'irc_level'):
            setattr(self.sched, attr, dlpno_level)
        self.sched.conformer_sp_level = Level(method='dlpno-ccsd(t)', basis='def2-qzvp', auxiliary_basis='def2-qzvp/c')
        self.sched.species_dict['H2_cation'] = ARCSpecies(label='H2_cation', xyz='H 0.0 0.0 0.0\nH 0.0 0.0 1.06',
                                                          charge=1, multiplicity=2, compute_thermo=False)
        self.sched.species_dict['H2_cation'].conformers = [{'symbols': ('H', 'H'), 'isotopes': (1, 1),
                                                           'coords': ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0 + i / 100))}
                                                          for i in range(12)]
        self.sched.species_dict['H2_cation'].rotors_dict = {i: {'torsion': [0, 1, 2, 3], 'success': None}
                                                            for i in range(12)}
        for i in range(12):
            lbl = f'spc_{i}'
            self.sched.species_dict[lbl] = ARCSpecies(label=lbl, smiles='O')
        self.labels = [f'spc_{i}' for i in range(12)]
        self.coord = PipeCoordinator(self.sched)
        self.planner = PipePlanner(self.sched, self.coord)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def piped_owners(self):
        """The owner keys of all tasks in the active pipes."""
        return {task.owner_key for pipe in self.coord.active_pipes.values() for task in pipe.tasks}

    def test_species_sp_batch_omits_them(self):
        """Test that a single-electron species is not in the species sp batch, and the others still are"""
        handled = self.planner.try_pipe_species_sp(self.labels + ['H2_cation'])
        self.assertEqual(handled, set(self.labels))
        self.assertEqual(self.piped_owners(), set(self.labels))

    def test_species_sp_batch_of_only_such_species_is_empty(self):
        """Test that nothing is piped, and the others are left to run as individual jobs, if all have one electron"""
        self.assertEqual(self.planner.try_pipe_species_sp(['H2_cation']), set())
        self.assertEqual(len(self.coord.active_pipes), 0)

    def test_species_freq_batch_omits_them(self):
        """Test that a single-electron species is not in the species freq batch, and the others still are"""
        handled = self.planner.try_pipe_species_freq(self.labels + ['H2_cation'])
        self.assertEqual(handled, set(self.labels))
        self.assertEqual(self.piped_owners(), set(self.labels))

    def test_irc_batch_omits_them(self):
        """Test that a single-electron species is not in the IRC batch, and the others still are"""
        pairs = [(label, 'forward') for label in self.labels]
        handled = self.planner.try_pipe_irc(pairs + [('H2_cation', 'forward')])
        self.assertEqual(handled, set(pairs))
        self.assertEqual(self.piped_owners(), set(self.labels))

    def test_conformer_jobs_are_not_piped(self):
        """Test that the conformer opt and sp jobs of a single-electron species are not piped"""
        self.assertEqual(self.planner.try_pipe_conformers('H2_cation'), set())
        self.assertEqual(self.planner.try_pipe_conf_sp('H2_cation', list(range(12))), set())
        self.assertEqual(len(self.coord.active_pipes), 0)

    def test_ts_opt_jobs_are_not_piped(self):
        """Test that the opt jobs of a single-electron species are not piped"""
        xyzs = self.sched.species_dict['H2_cation'].conformers
        self.assertEqual(self.planner.try_pipe_ts_opt('H2_cation', xyzs, self.sched.sp_level), set())
        self.assertEqual(len(self.coord.active_pipes), 0)

    def test_rotor_scans_are_not_piped(self):
        """Test that the rotor scans of a single-electron species are not piped"""
        self.assertEqual(self.planner.try_pipe_rotor_scans_1d('H2_cation', list(range(12))), set())
        self.assertEqual(len(self.coord.active_pipes), 0)

    def test_the_same_jobs_of_other_species_are_piped_at_the_same_levels(self):
        """Test that the levels above pipe the jobs of a species with electron pairs"""
        self.assertEqual(self.planner.try_pipe_conformers('H2O'), set(range(12)))
        self.assertEqual(self.planner.try_pipe_rotor_scans_1d('H2O', list(range(12))), set(range(12)))


class TestAdaptiveLevelsAndPipeBatches(unittest.TestCase):
    """Tests that a species is piped only if the level of its individual job is the level the batch carries."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_planner_adaptive_')
        self.sched = _make_mock_sched(self.tmpdir)
        self.dlpno_level = Level(method='dlpno-ccsd(t)', basis='def2-tzvp', auxiliary_basis='def2-tzvp/c',
                                 software='orca')
        for label, kwargs in [('H', dict(smiles='[H]')),
                              ('H2_cation', dict(xyz='H 0.0 0.0 0.0\nH 0.0 0.0 1.06', charge=1, multiplicity=2))]:
            self.sched.species_dict[label] = ARCSpecies(label=label, compute_thermo=False, **kwargs)
        for i in range(12):
            lbl = f'spc_{i}'
            self.sched.species_dict[lbl] = ARCSpecies(label=lbl, smiles='O')
        self.labels = [f'spc_{i}' for i in range(12)]
        self.coord = PipeCoordinator(self.sched)
        self.planner = PipePlanner(self.sched, self.coord)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def piped_owners(self):
        """The owner keys of all tasks in the active pipes."""
        return {task.owner_key for pipe in self.coord.active_pipes.values() for task in pipe.tasks}

    def test_without_adaptive_levels_species_are_piped(self):
        """Test that species with electron pairs are piped, and H and H2+ at a non-DLPNO level are piped too"""
        handled = self.planner.try_pipe_species_sp(self.labels + ['H', 'H2_cation'])
        self.assertEqual(handled, set(self.labels + ['H', 'H2_cation']))

    def test_adaptive_levels_not_applying_to_the_job_type_keep_species_piped(self):
        """Test that species are piped if the adaptive levels hold no level for the job type of the batch"""
        self.sched.adaptive_levels = {(0, 'inf'): {('opt', 'freq'): self.dlpno_level}}
        handled = self.planner.try_pipe_species_sp(self.labels)
        self.assertEqual(handled, set(self.labels))

    def test_adaptive_levels_not_applying_to_the_heavy_atom_count_keep_species_piped(self):
        """Test that species are piped if the adaptive level of their heavy-atom range is the level of the batch"""
        self.sched.adaptive_levels = {(0, 0): {('sp',): self.dlpno_level},
                                      (1, 'inf'): {('sp',): self.sched.sp_level}}
        handled = self.planner.try_pipe_species_sp(self.labels)
        self.assertEqual(handled, set(self.labels))

    def test_an_adaptive_level_equal_to_the_batch_level_keeps_species_piped(self):
        """Test that an adaptive level that is another object with the content of the batch level does not unpipe"""
        same_level = Level(method='wb97xd', basis='def2-tzvp')
        self.assertIsNot(same_level, self.sched.sp_level)
        self.sched.adaptive_levels = {(1, 'inf'): {('sp',): same_level}}
        handled = self.planner.try_pipe_species_sp(self.labels)
        self.assertEqual(handled, set(self.labels))

    def test_an_adaptive_level_with_a_deduced_software_keeps_species_piped(self):
        """Test that a level whose software was deduced equals one stating the same software"""
        deduced_level = Level(repr='wb97m-v/def2-tzvp')
        self.sched.sp_level = Level(method='wb97m-v', basis='def2-tzvp', software=deduced_level.software)
        self.assertNotEqual(deduced_level.as_dict(), self.sched.sp_level.as_dict())
        self.sched.adaptive_levels = {(1, 'inf'): {('sp',): deduced_level}}
        handled = self.planner.try_pipe_species_sp(self.labels)
        self.assertEqual(handled, set(self.labels))

    def test_an_adaptive_level_differing_from_the_batch_level_unpipes_the_species(self):
        """Test that no species is piped if its individual sp job would run at another, adaptive, level"""
        self.sched.adaptive_levels = {(1, 'inf'): {('sp',): self.dlpno_level}}
        handled = self.planner.try_pipe_species_sp(self.labels)
        self.assertEqual(handled, set())
        self.assertEqual(len(self.coord.active_pipes), 0)

    def test_a_single_electron_species_with_an_adaptive_dlpno_level_is_not_piped(self):
        """Test that H and H2+ are left out if the batch level is B3LYP-like and their adaptive sp level is DLPNO"""
        self.sched.adaptive_levels = {(0, 0): {('sp',): self.dlpno_level},
                                      (1, 'inf'): {('sp',): self.sched.sp_level}}
        self.sched.species_dict['H2_cation'].adaptive_lot_n_heavy = 0
        handled = self.planner.try_pipe_species_sp(self.labels + ['H', 'H2_cation'])
        self.assertEqual(handled, set(self.labels))
        self.assertEqual(self.piped_owners(), set(self.labels))
        self.assertEqual(self.sched.get_job_level(label='H', level_of_theory=self.sched.sp_level,
                                                  job_type='sp').method, 'hf')

    def test_every_pipe_family_resolves_the_level_of_its_individual_job(self):
        """Test that the other pipe families leave a species out if its adaptive level for their job type differs"""
        self.sched.irc_level = Level(method='wb97xd', basis='def2-tzvp')
        self.sched.species_dict['H2O'].rotors_dict = {i: {'torsion': [0, 1, 2, 3], 'success': None}
                                                      for i in range(12)}
        for job_types, handled_fn in [
                (('freq',), lambda: self.planner.try_pipe_species_freq(self.labels)),
                (('irc',), lambda: self.planner.try_pipe_irc([(label, 'forward') for label in self.labels])),
                (('conf_opt',), lambda: self.planner.try_pipe_conformers('H2O')),
                (('conf_sp',), lambda: self.planner.try_pipe_conf_sp('H2O', list(range(12)))),
                (('scan',), lambda: self.planner.try_pipe_rotor_scans_1d('H2O', list(range(12)))),
                (('conf_opt',), lambda: self.planner.try_pipe_ts_opt(
                    'H2O', self.sched.species_dict['H2O'].conformers, self.sched.conformer_opt_level))]:
            self.sched.adaptive_levels = {(1, 'inf'): {job_types: self.dlpno_level}}
            self.assertEqual(handled_fn(), set(), job_types)
            self.sched.adaptive_levels = {(1, 'inf'): {('opt',): self.dlpno_level}}
            self.assertNotEqual(handled_fn(), set(), job_types)
            self.coord.active_pipes.clear()


class TestTryPipeTsg(unittest.TestCase):
    """Tests for PipePlanner.try_pipe_tsg()."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pipe_planner_tsg_')
        self.sched = _make_mock_sched(self.tmpdir)
        self.coord = PipeCoordinator(self.sched)
        self.planner = PipePlanner(self.sched, self.coord)
        self.rxn = MagicMock()
        self.rxn.ts_label = 'TS0'
        self.rxn.as_dict.return_value = {'label': 'rxn_1'}
        self.sched.species_dict['TS0'] = ARCSpecies(label='TS0', smiles='O', is_ts=True)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_pipes_tsg_when_enough_same_method(self):
        """10+ instances of the same method triggers pipe."""
        methods = ['heuristics'] * 12
        handled = self.planner.try_pipe_tsg(self.rxn, methods)
        self.assertEqual(handled, {'heuristics'})

    def test_no_pipe_for_few_methods(self):
        """Typical 3-method list stays below threshold."""
        methods = ['heuristics', 'kinbot', 'autotst']
        handled = self.planner.try_pipe_tsg(self.rxn, methods)
        self.assertEqual(handled, set())

    def test_mixed_methods_only_pipe_large_groups(self):
        """Only the method with 12 instances gets piped."""
        methods = ['heuristics'] * 12 + ['kinbot'] * 3
        handled = self.planner.try_pipe_tsg(self.rxn, methods)
        self.assertEqual(handled, {'heuristics'})
        self.assertNotIn('kinbot', handled)


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
