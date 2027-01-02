"""
Tests for the arc.output module (consolidated output.yml writer).
"""

import copy
import datetime
import hashlib
import importlib.util
import json
import math
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import yaml

from arc.checks.common import IRC_CAUSE_NOT_COMPLETED, TS_IRC_NOT_CONFIRMED_MARKER
from arc.common import ARC_PATH, read_yaml_file, save_yaml_file
from arc.constants import E_h_kJmol, bohr_to_angstrom
from arc.exceptions import InputError, RecipeError
from arc.level import Level, adaptive_levels_as_list, set_recorded_irc_log_level, set_recorded_level
from arc.common import ARC_TESTING_PATH, NUMBER_BY_SYMBOL
from arc.output import (
    _get_job_input_xyz,
    EnergyCorrections,
    GAUSSIAN_CORRELATED_METHOD_REGEX,
    _bac_is_applied_to,
    _build_energy_corrections_for_species,
    _build_rotor_scans,
    _build_scan_result_for_rotor,
    _compute_cost_metrics,
    _compute_point_groups,
    _compute_species_corrections,
    _evidence_status_counts,
    _get_arkane_provenance,
    _get_arkane_quantum_corrections_path,
    _has_default_isotopes,
    _get_rmg_database_identity,
    _get_rmg_py_git_commit,
    _get_energy_corrections,
    _match_arkane_correction_keys,
    _get_ess_blocks,
    _get_ess_route,
    _get_gaussian_dipole_moment,
    _get_gaussian_polarizability,
    _get_log_stated_isotopes,
    _get_conformer_ess,
    _get_ess_native_logs,
    _get_job_arc_releases,
    _get_ess_software,
    _get_reversible,
    _get_sp_energy_method_taken,
    _get_t1_diagnostic,
    _gaussian_route_text,
    _gaussian_route_texts,
    _get_composite_step_routes,
    _get_freq_hessian_method,
    _get_ess_versions,
    _parse_gsm_xtbout,
    _state_gsm_provenance,
    _get_rejected_torsions,
    _get_rotor_barrier,
    _get_rotor_scans_enabled,
    _get_statmech_value_source,
    _get_unresolved_torsions,
    _get_torsions,
    _is_delocalised_rotor,
    _flat_parameter_values,
    LEVEL_DICT_STRIPPED_KEYS,
    _adaptive_levels_as_written,
    _level_as_written_for,
    _level_to_dict,
    _requested_level_to_dict,
    _recorded_level_to_dict,
    _make_rel_path,
    _observe_log_ess,
    _freq_job_level,
    _orca_input_lines,
    _orca_log_evidence,
    _orca_is_double_hybrid,
    _orca_blocks_text,
    _orca_route_text,
    _parse_arkane_log_provenance,
    _parse_opt_log,
    _parse_rmg_py_version,
    _parse_spin_diagnostic,
    _parse_wavefunction_stability,
    _parse_zpe,
    _resolve_freq_scale_factor_entry,
    _rxn_to_dict,
    _spc_to_dict,
    _statmech_to_dict,
    _str_or_none,
    _thermo_to_dict,
    _timedelta_to_seconds,
    write_output_yml,
)
import arc.checks.ts as ts_checks
from arc.checks.common import get_index_of_abs_largest_neg_freq
from arc.family.family import get_reaction_family
from arc.imports import settings
from arc.molecule.resonance import generate_resonance_structures_safely
from arc.parser.adapters.molpro import MolproParser
from arc.parser.parser import (get_normal_mode_displacement, parse_e_elect, parse_frequencies, parse_geometry,
                               parse_xyz_from_file)
from arc.job.factory import job_factory
from arc.plotter import save_geo
from arc.reaction.reaction import ARCReaction
from arc.species.converter import get_element_mass_from_xyz, xyz_from_data
from arc.species.converter import xyz_to_str
from arc.species.species import ARCSpecies, TSGuess, ThermoData, adopt_arkane_statmech_value


def setUpModule():
    """Keep ``write_output_yml`` from starting the RMG environment to ask where Arkane loaded its tables from."""
    global _arkane_path_patcher
    _arkane_path_patcher = patch('arc.output._get_arkane_quantum_corrections_path', return_value=None)
    _arkane_path_patcher.start()


def tearDownModule():
    _arkane_path_patcher.stop()


class TestLevelToDict(unittest.TestCase):
    """Tests for _level_to_dict."""

    def test_none_input(self):
        self.assertIsNone(_level_to_dict(None))

    def test_level_object(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        result = _level_to_dict(level)
        self.assertEqual(result['method'], 'wb97xd')
        self.assertEqual(result['basis'], 'def2tzvp')
        self.assertEqual(result['software'], 'gaussian')

    def test_level_no_basis(self):
        level = Level(method='cbs-qb3')
        result = _level_to_dict(level)
        self.assertEqual(result['method'], 'cbs-qb3')
        self.assertNotIn('basis', result)  # as_dict omits None fields

    def test_level_with_solvent(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                      solvent='water', solvation_method='smd')
        result = _level_to_dict(level)
        self.assertEqual(result['solvent'], 'water')
        self.assertEqual(result['solvation_method'], 'smd')

    def test_year_survives_and_is_omitted_when_unset(self):
        """``year`` is carried through when the level has one and omitted when it does not."""
        self.assertEqual(_level_to_dict(Level(method='wb97xd', basis='def2tzvp',
                                              software='gaussian', year=2023))['year'], 2023)
        self.assertNotIn('year', _level_to_dict(Level(method='wb97xd', basis='def2tzvp',
                                                      software='gaussian')))

    def test_solvation_scheme_level_is_yaml_safe(self):
        """A nested solvation scheme level is emitted as a plain dict that ``yaml.safe_load`` reads."""
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                      solvent='water', solvation_method='smd',
                      solvation_scheme_level=Level(method='b3lyp', basis='6-31g'))
        result = _level_to_dict(level)
        self.assertIsInstance(result['solvation_scheme_level'], dict)
        self.assertEqual(result['solvation_scheme_level']['method'], 'b3lyp')
        round_tripped = yaml.safe_load(yaml.dump({'level': result}))
        self.assertEqual(round_tripped['level']['solvation_scheme_level']['basis'], '6-31g')


class TestMakeRelPath(unittest.TestCase):
    """Tests for _make_rel_path."""

    def test_none_input(self):
        self.assertIsNone(_make_rel_path(None, '/some/dir'))

    def test_empty_string(self):
        self.assertIsNone(_make_rel_path('', '/some/dir'))

    def test_absolute_to_relative(self):
        result = _make_rel_path('/home/user/project/calcs/sp.log', '/home/user/project')
        self.assertEqual(result, 'calcs/sp.log')

    def test_same_dir(self):
        result = _make_rel_path('/home/user/project/file.log', '/home/user/project')
        self.assertEqual(result, 'file.log')

    def test_a_log_outside_the_project_directory_is_dropped(self):
        """An export is shared, so a path that walks out of the project — which would
        carry the writer's own directory layout and resolve nowhere for a reader — is
        reported as absent rather than as a ``../..`` path."""
        for path in ('/home/someone/elsewhere/sp.log',
                     '/home/user/project_sibling/sp.log',
                     '/home/user/sp.log'):
            with self.subTest(path=path):
                self.assertIsNone(_make_rel_path(path, '/home/user/project'))

    def test_a_dropped_path_never_leaks_a_directory_name(self):
        """The guard is on the whole result, not only on a leading ``..``."""
        result = _make_rel_path('/home/quiteidentifiable/run/sp.log', '/srv/projects/p1')
        self.assertIsNone(result)


class TestResolveFreqScaleFactorEntry(unittest.TestCase):
    """Tests for _resolve_freq_scale_factor_entry."""

    def test_the_key_of_the_file_is_given_for_another_spelling(self):
        """A level spelled with other hyphens than the file gets the key as it is in the file."""
        key, source = _resolve_freq_scale_factor_entry(Level(method='wb97x-d3', basis='def2tzvp', software='qchem'))
        self.assertEqual(key, 'wb97xd3/def2-tzvp, software: qchem')
        self.assertIsNotNone(source)

    def test_none_level(self):
        self.assertEqual(_resolve_freq_scale_factor_entry(None), (None, None))

    def test_missing_level(self):
        """A level not in the YAML has neither a key nor a source."""
        level = Level(method='totally_fake_method', basis='fake_basis')
        self.assertEqual(_resolve_freq_scale_factor_entry(level), (None, None))

    def test_known_level_returns_its_key_and_citation(self):
        """wb97xd/def2tzvp names the block it was read from and that block's [4] citation."""
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        key, source = _resolve_freq_scale_factor_entry(level)
        self.assertEqual(key, 'wb97xd/def2tzvp, software: gaussian')
        self.assertIsNotNone(source)
        self.assertIn('10.1021/ct100326h', source)

    def test_the_key_is_the_block_the_factor_was_read_from(self):
        """The returned key indexes the entry whose factor ARC would use."""
        level = Level(method='b3lyp', basis='6-311g(d,p)', software='gaussian')
        key, source = _resolve_freq_scale_factor_entry(level)
        data = read_yaml_file(os.path.join(ARC_PATH, 'data', 'freq_scale_factors.yml'))
        self.assertIn(key, data['freq_scale_factors'])
        self.assertEqual(source, data['sources'][data['freq_scale_factors'][key]['source']])

    def test_a_string_level_is_used_verbatim(self):
        key, source = _resolve_freq_scale_factor_entry('wb97xd/def2tzvp, software: gaussian')
        self.assertEqual(key, 'wb97xd/def2tzvp, software: gaussian')
        self.assertIsNotNone(source)

    def test_an_entry_without_a_source_still_reports_its_key(self):
        """A matched block with no source index is named, with a null citation."""
        database = {'sources': {1: 'a citation'},
                    'freq_scale_factors': {'fake/level': {'factor': 0.99}}}
        with patch('arc.output.read_yaml_file', return_value=database):
            self.assertEqual(_resolve_freq_scale_factor_entry('fake/level'), ('fake/level', None))

    def test_an_unlisted_source_index_still_reports_its_key(self):
        database = {'sources': {1: 'a citation'},
                    'freq_scale_factors': {'fake/level': {'factor': 0.99, 'source': 7}}}
        with patch('arc.output.read_yaml_file', return_value=database):
            self.assertEqual(_resolve_freq_scale_factor_entry('fake/level'), ('fake/level', None))

    def test_an_unreadable_or_malformed_database_yields_no_key(self):
        """The failures read_yaml_file can raise are guarded, one at a time."""
        for error in (InputError('missing'), OSError('unreadable'), yaml.YAMLError('malformed')):
            with self.subTest(error=type(error).__name__):
                with patch('arc.output.read_yaml_file', side_effect=error):
                    self.assertEqual(_resolve_freq_scale_factor_entry('fake/level'), (None, None))

    def test_an_unexpected_error_is_not_swallowed(self):
        """The guard is narrow: anything read_yaml_file cannot raise propagates."""
        with patch('arc.output.read_yaml_file', side_effect=RuntimeError('boom')):
            with self.assertRaises(RuntimeError):
                _resolve_freq_scale_factor_entry('fake/level')

    def test_a_database_that_is_not_a_mapping_yields_no_key(self):
        with patch('arc.output.read_yaml_file', return_value=['not', 'a', 'mapping']):
            self.assertEqual(_resolve_freq_scale_factor_entry('fake/level'), (None, None))

    def test_known_level_with_args_returns_its_key_and_citation(self):
        """A level carrying args resolves to the same key and citation as the same level without args."""
        for args in ({'keyword': {'general': 'IOp(99/33=1)'}},
                     {'block': {'general': '%scf MaxIter 500 end'}},
                     {'keyword': {'general': 'IOp(99/33=1)'}, 'block': {'general': '%scf MaxIter 500 end'}}):
            with self.subTest(args=args):
                level = Level(method='wb97xd', basis='def2tzvp', software='gaussian', args=args)
                key, source = _resolve_freq_scale_factor_entry(level)
                self.assertEqual(key, 'wb97xd/def2tzvp, software: gaussian')
                self.assertIsNotNone(source)
                self.assertIn('10.1021/ct100326h', source)


class TestParseThermoDataBlock(unittest.TestCase):
    """Tests for parse_thermo_data_block in arkane.py."""

    def test_parses_all_fields(self):
        from arc.statmech.arkane import parse_thermo_data_block
        block = """
            Tdata = ([300, 400, 500, 600, 800, 1000, 1500], 'K'),
            Cpdata = ([35.5, 39.0, 43.2, 47.5, 55.1, 61.1, 70.7], 'J/(mol*K)'),
            H298 = (-108.9, 'kJ/mol'),
            S298 = (218.4, 'J/(mol*K)'),
            Tmin = (10.0, 'K'),
            Tmax = (3000.0, 'K'),
            Cp0 = (33.3, 'J/(mol*K)'),
            CpInf = (83.3, 'J/(mol*K)'),
        """
        result = parse_thermo_data_block(block)
        self.assertAlmostEqual(result['H298'], -108.9)
        self.assertAlmostEqual(result['S298'], 218.4)
        self.assertAlmostEqual(result['Tmin'], 10.0)
        self.assertAlmostEqual(result['Tmax'], 3000.0)
        self.assertIsInstance(result['Tmin'], float)
        self.assertIsInstance(result['Tmax'], float)
        self.assertEqual(len(result['Tdata']), 7)
        self.assertEqual(len(result['Cpdata']), 7)

    def test_handles_missing_fields(self):
        from arc.statmech.arkane import parse_thermo_data_block
        block = "H298 = (-50.0, 'kJ/mol')"
        result = parse_thermo_data_block(block)
        self.assertAlmostEqual(result['H298'], -50.0)
        self.assertNotIn('Tmin', result)
        self.assertNotIn('Cpdata', result)

    def test_handles_scientific_notation(self):
        from arc.statmech.arkane import parse_thermo_data_block
        block = "H298 = (-1.089e+02, 'kJ/mol'), S298 = (2.184e+02, 'J/(mol*K)')"
        result = parse_thermo_data_block(block)
        self.assertAlmostEqual(result['H298'], -108.9, places=1)
        self.assertAlmostEqual(result['S298'], 218.4, places=1)


class TestGetJobArcReleases(unittest.TestCase):
    """Tests for _get_job_arc_releases."""

    def test_every_exported_log_is_a_key_and_an_unrecorded_one_is_null(self):
        """Opt, coarse opt, NEB, IRC and scan logs are keyed by their exported path; nothing fills a missing record."""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        release = {'arc_version': '1.1.0', 'arc_git_commit': 'a' * 40}
        for log in ('opt/output.out', 'irc_f/output.out', 'scan/output.out', 'neb/input.log'):
            path = os.path.join(project_directory, 'calcs', log)
            save_yaml_file(os.path.join(os.path.dirname(path), 'arc_release.yml'), release)
            with open(path, 'w') as f:
                f.write('log')
        records = [{'opt_log': 'calcs/opt/output.out', 'coarse_opt_log': 'calcs/coarse/output.out', 'freq_log': None,
                    'rotor_scans': [{'source_log': 'calcs/scan/output.out'}, {'source_log': None}]},
                   {'opt_log': 'calcs/opt/output.out', 'neb_log': 'calcs/neb/input.log',
                    'irc_logs': ['calcs/irc_f/output.out', 'calcs/irc_r/output.out', None]}]
        self.assertEqual(_get_job_arc_releases(records, project_directory),
                         {'calcs/opt/output.out': release, 'calcs/coarse/output.out': None,
                          'calcs/scan/output.out': release, 'calcs/neb/input.log': release,
                          'calcs/irc_f/output.out': release, 'calcs/irc_r/output.out': None})


class TestGetRmgPyGitCommit(unittest.TestCase):
    """Tests for _get_rmg_py_git_commit."""

    def setUp(self):
        self.rmg_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.rmg_dir, ignore_errors=True)

    @patch('arc.output.get_git_commit', return_value=('abc1234', '2026-01-01'))
    def test_returns_hash(self, mock_git):
        self.assertEqual(_get_rmg_py_git_commit(self.rmg_dir), 'abc1234')
        self.assertEqual(mock_git.call_args[0][0], self.rmg_dir)

    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_returns_none_for_empty(self, mock_git):
        self.assertIsNone(_get_rmg_py_git_commit(self.rmg_dir))

    def test_returns_none_no_rmg_path(self):
        self.assertIsNone(_get_rmg_py_git_commit(None))

    def test_a_misconfigured_rmg_path_is_reported(self):
        """A path that is set but names no directory is logged as a warning."""
        missing = os.path.join(self.rmg_dir, 'does_not_exist')
        with self.assertLogs('arc', level='WARNING') as captured:
            self.assertIsNone(_get_rmg_py_git_commit(missing))
        self.assertIn(missing, '\n'.join(captured.output))

    @patch('arc.output.get_git_commit', side_effect=ValueError('not enough values to unpack'))
    def test_returns_none_when_git_output_is_unreadable(self, mock_git):
        """Output that does not split into a hash and a date is absorbed."""
        self.assertIsNone(_get_rmg_py_git_commit(self.rmg_dir))


ARKANE_LOG_HEADER = """Arkane execution initiated at Sat Sep 13 10:00:00 2026

################################################################
#                                                              #
# Automated Reaction Kinetics and Network Exploration (Arkane) #
#                                                              #
#   Version: {version:49s} #
#   Authors: RMG Developers (rmg_dev@mit.edu)                  #
#                                                              #
################################################################

The current git HEAD for RMG-Py is:
\t{head}
\tTue Feb 17 08:33:23 2026 -0500

The current git HEAD for RMG-database is:
\t0000000000000000000000000000000000000000
\tTue Feb 17 08:33:23 2026 -0500
"""


def arkane_log_header(version: str = '3.3.0',
                      head: str = '6b1368de6c19204c7ce4fda6fbecb05da4a0fe0e') -> str:
    """Render an Arkane log header in the layout ``arkane.main.log_header`` prints."""
    return ARKANE_LOG_HEADER.format(version=version, head=head)


class TestArkaneProvenance(unittest.TestCase):
    """Tests for _get_arkane_provenance and the sources it reads."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)

    def _write_arkane_log(self, subdir: str, file_name: str, content: str) -> str:
        from arc.statmech.arkane import create_statmech_dir
        log_dir = create_statmech_dir(calcs_directory=os.path.join(self.tmp_dir, 'calcs'),
                                      subdir=subdir)
        log_path = os.path.join(log_dir, file_name)
        with open(log_path, 'w') as handle:
            handle.write(content)
        return log_path

    def _write_rmg_py_tree(self, version_line: str) -> str:
        rmg_path = os.path.join(self.tmp_dir, 'RMG-Py')
        os.makedirs(os.path.join(rmg_path, 'rmgpy'), exist_ok=True)
        with open(os.path.join(rmg_path, 'rmgpy', 'version.py'), 'w') as handle:
            handle.write(f'"""Docstring."""\n\n{version_line}\n')
        return rmg_path

    def test_the_statmech_layout_matches_create_statmech_dir(self):
        """``create_statmech_dir`` writes the directory this module reads, not a copy of it."""
        self._write_arkane_log('thermo', 'arkane.log', arkane_log_header())
        with patch('arc.output.settings', {}):
            provenance = _get_arkane_provenance(self.tmp_dir)
        self.assertEqual(provenance.version, '3.3.0')
        self.assertEqual(provenance.git_commit, '6b1368de6c19204c7ce4fda6fbecb05da4a0fe0e')

    def test_the_rmg_database_commit_is_not_mistaken_for_rmg_py(self):
        log_path = self._write_arkane_log('thermo', 'arkane.log', arkane_log_header())
        self.assertEqual(_parse_arkane_log_provenance(log_path).git_commit,
                         '6b1368de6c19204c7ce4fda6fbecb05da4a0fe0e')

    def test_an_appended_log_reports_the_first_run_whole(self):
        """Both fields come from the first header, so an appended log pairs one run's own values."""
        log_path = self._write_arkane_log(
            'thermo', 'arkane.log',
            arkane_log_header(version='3.3.0', head='a' * 40)
            + arkane_log_header(version='3.4.0', head='b' * 40))
        self.assertEqual(_parse_arkane_log_provenance(log_path), ('3.3.0', 'a' * 40))

    def test_an_arkane_run_that_produced_no_output_is_still_identified(self):
        """Arkane prints its header at startup, so a failed run is named the same as a complete one."""
        self._write_arkane_log('thermo', 'arkane.log', arkane_log_header())
        output_py = os.path.join(self.tmp_dir, 'calcs', 'statmech', 'thermo', 'output.py')
        self.assertFalse(os.path.isfile(output_py))
        with patch('arc.output.settings', {}):
            self.assertEqual(_get_arkane_provenance(self.tmp_dir),
                             ('3.3.0', '6b1368de6c19204c7ce4fda6fbecb05da4a0fe0e'))

    def test_an_empty_version_field_does_not_yield_the_box_character(self):
        """An empty version renders as padding between two ``#``; neither is a version."""
        log_path = self._write_arkane_log('thermo', 'arkane.log', arkane_log_header(version=''))
        self.assertIsNone(_parse_arkane_log_provenance(log_path).version)

    def test_a_multi_token_version_is_kept_whole(self):
        """A version carrying a qualifier is returned whole, not truncated at the first space."""
        log_path = self._write_arkane_log('thermo', 'arkane.log',
                                          arkane_log_header(version='3.3.0 (dev)'))
        self.assertEqual(_parse_arkane_log_provenance(log_path).version, '3.3.0 (dev)')

    def test_a_log_without_a_git_head_keeps_the_version(self):
        """Arkane prints no HEAD on an install with no repository; the version still stands."""
        header = arkane_log_header().split('The current git HEAD')[0]
        log_path = self._write_arkane_log('thermo', 'arkane.log', header)
        provenance = _parse_arkane_log_provenance(log_path)
        self.assertEqual(provenance.version, '3.3.0')
        self.assertIsNone(provenance.git_commit)

    def test_missing_and_headerless_logs_yield_nothing(self):
        self.assertEqual(_parse_arkane_log_provenance(os.path.join(self.tmp_dir, 'absent.log')),
                         (None, None))
        log_path = self._write_arkane_log('thermo', 'stdout.log', 'no header here\n')
        self.assertEqual(_parse_arkane_log_provenance(log_path), (None, None))

    def test_a_header_beyond_the_scan_limit_is_not_read(self):
        log_path = self._write_arkane_log('thermo', 'arkane.log',
                                          'filler\n' * 200 + arkane_log_header())
        self.assertEqual(_parse_arkane_log_provenance(log_path), (None, None))

    def test_a_log_older_than_the_run_is_ignored(self):
        """A statmech directory persists between runs; a stale log is not this run's Arkane."""
        log_path = self._write_arkane_log('thermo', 'arkane.log', arkane_log_header())
        os.utime(log_path, (1000.0, 1000.0))
        self.assertEqual(_parse_arkane_log_provenance(log_path, t0=2000.0), (None, None))
        self.assertEqual(_parse_arkane_log_provenance(log_path, t0=500.0).version, '3.3.0')

    def test_the_running_arkane_is_preferred_over_the_source_tree(self):
        self._write_arkane_log('thermo', 'arkane.log', arkane_log_header())
        rmg_path = self._write_rmg_py_tree("__version__ = '9.9.9'")
        with patch('arc.output.settings', {'RMG_PATH': rmg_path}):
            self.assertEqual(_get_arkane_provenance(self.tmp_dir).version, '3.3.0')

    def test_the_kinetics_log_is_read_when_no_thermo_log_exists(self):
        self._write_arkane_log('kinetics', 'stdout.log', arkane_log_header())
        with patch('arc.output.settings', {}):
            self.assertEqual(_get_arkane_provenance(self.tmp_dir).version, '3.3.0')

    @patch('arc.output.get_git_commit', return_value=('def4567', '2026-01-01'))
    def test_both_fields_fall_back_to_the_same_rmg_py_tree(self, mock_git):
        """The pair never mixes installs: when the version falls back, so does the commit."""
        rmg_path = self._write_rmg_py_tree("__version__ = '4.0.0'")
        with patch('arc.output.settings', {'RMG_PATH': rmg_path}):
            self.assertEqual(_get_arkane_provenance(self.tmp_dir), ('4.0.0', 'def4567'))

    def test_returns_nothing_when_no_source_is_resolvable(self):
        with patch('arc.output.settings', {'RMG_PATH': None}):
            self.assertEqual(_get_arkane_provenance(self.tmp_dir), (None, None))

    def test_rmg_py_version_file_edge_cases(self):
        mismatched_quotes = "__version__ = '4.0.0" + chr(34)
        self.assertIsNone(_parse_rmg_py_version(None))
        self.assertIsNone(_parse_rmg_py_version(os.path.join(self.tmp_dir, 'absent')))
        self.assertIsNone(_parse_rmg_py_version(self._write_rmg_py_tree('__version__ = 4.0.0')))
        self.assertIsNone(_parse_rmg_py_version(self._write_rmg_py_tree(mismatched_quotes)))


class TestThermoToDict(unittest.TestCase):
    """Tests for _thermo_to_dict."""

    def test_basic_thermo(self):
        thermo = ThermoData(H298=-50.2, S298=230.1, Tmin=(300, 'K'), Tmax=(3000, 'K'))
        result = _thermo_to_dict(thermo)
        self.assertEqual(result['h298_kj_mol'], -50.2)
        self.assertEqual(result['s298_j_mol_k'], 230.1)
        self.assertEqual(result['tmin_k'], 300)
        self.assertEqual(result['tmax_k'], 3000)
        self.assertIsNone(result['thermo_points'])
        self.assertIsNone(result['nasa_low'])
        self.assertIsNone(result['nasa_high'])

    def test_thermo_with_nasa(self):
        nasa_low = {'tmin_k': 300.0, 'tmax_k': 1000.0, 'coeffs': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]}
        nasa_high = {'tmin_k': 1000.0, 'tmax_k': 3000.0, 'coeffs': [7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]}
        thermo = ThermoData(H298=-50.2, S298=230.1, Tmin=(300, 'K'), Tmax=(3000, 'K'),
                            nasa_low=nasa_low, nasa_high=nasa_high)
        result = _thermo_to_dict(thermo)
        self.assertEqual(result['nasa_low'], nasa_low)
        self.assertEqual(result['nasa_high'], nasa_high)

    def test_thermo_with_cp_data(self):
        cp = [{'temperature_k': 300.0, 'cp_j_mol_k': 35.1}, {'temperature_k': 400.0, 'cp_j_mol_k': 40.5}]
        thermo = ThermoData(H298=-10.0, S298=200.0, Tmin=(300, 'K'), Tmax=(2000, 'K'), thermo_points=cp)
        result = _thermo_to_dict(thermo)
        self.assertEqual(result['thermo_points'], cp)

    def test_tmin_tmax_scalar(self):
        """Tmin/Tmax can be plain numbers (not tuples)."""
        thermo = ThermoData(H298=-10.0, S298=200.0, Tmin=300, Tmax=3000)
        result = _thermo_to_dict(thermo)
        self.assertEqual(result['tmin_k'], 300)
        self.assertEqual(result['tmax_k'], 3000)

    def test_correction_flags_are_null_when_no_arkane_run_recorded_them(self):
        """Thermo no Arkane run stamped carries the keys as null, never a guessed bool."""
        result = _thermo_to_dict(ThermoData(H298=-10.0, S298=200.0))
        self.assertIn('atom_corrections_applied', result)
        self.assertIn('bond_corrections_applied', result)
        self.assertIsNone(result['atom_corrections_applied'])
        self.assertIsNone(result['bond_corrections_applied'])

    def test_correction_flags_are_exported_as_recorded(self):
        """The flags an Arkane run stamped on the thermo are exported unchanged, false included."""
        for aec, bac in [(True, True), (True, False), (False, False)]:
            thermo = ThermoData(H298=-10.0, S298=200.0)
            thermo.atom_corrections_applied = aec
            thermo.bond_corrections_applied = bac
            result = _thermo_to_dict(thermo)
            self.assertIs(result['atom_corrections_applied'], aec)
            self.assertIs(result['bond_corrections_applied'], bac)

    def test_atom_corrections_level_uses_the_document_level_shape(self):
        """The level is serialized exactly as the document's sp_level is, so the two compare directly."""
        level = Level(method='bmk', basis='cbsb7', software='gaussian')
        thermo = ThermoData(H298=-10.0, S298=200.0)
        thermo.atom_corrections_applied = True
        thermo.bond_corrections_applied = False
        thermo.atom_corrections_level = level
        result = _thermo_to_dict(thermo)
        self.assertEqual(result['atom_corrections_level'], _level_to_dict(level))
        self.assertEqual(result['atom_corrections_level']['method'], 'bmk')

    def test_atom_corrections_level_is_null_unless_the_correction_was_on(self):
        """No level is named for atom energies that were not subtracted, or not known to be."""
        self.assertIsNone(_thermo_to_dict(ThermoData(H298=-10.0, S298=200.0))['atom_corrections_level'])
        for applied in (False, None):
            thermo = ThermoData(H298=-10.0, S298=200.0)
            thermo.atom_corrections_applied = applied
            thermo.atom_corrections_level = Level(method='bmk', basis='cbsb7')
            self.assertIsNone(_thermo_to_dict(thermo)['atom_corrections_level'])


class TestStatmechToDict(unittest.TestCase):
    """Tests for _statmech_to_dict."""

    def _make_spc(self, is_ts=False, is_linear=False, freqs=None):
        spc = MagicMock()
        spc.is_ts = is_ts
        spc._is_linear = is_linear
        spc.is_monoatomic.return_value = False
        spc.e0 = 100.5
        spc.e0_atom_corrections_applied = None
        spc.e0_bond_corrections_applied = None
        spc.arkane_rotor_modes = None
        spc.multiplicity = 1
        spc.optical_isomers = 1
        spc.optical_isomers_cause = None
        spc.external_symmetry = 2
        spc.freqs = freqs
        spc.rotors_dict = None
        spc.final_xyz = None
        spc.initial_xyz = None
        return spc

    def test_optical_isomers_cause(self):
        """Test that the optical-isomer cause ARC wrote into the Arkane file reaches output.yml verbatim"""
        spc = self._make_spc(freqs=[100.0])
        self.assertIsNone(_statmech_to_dict(spc, '/tmp/project')['optical_isomers_cause'])
        spc.optical_isomers_cause = 'mirror well reached by the C2-C3 rotor (D = 8.7 deg)'
        self.assertEqual(_statmech_to_dict(spc, '/tmp/project')['optical_isomers_cause'],
                         'mirror well reached by the C2-C3 rotor (D = 8.7 deg)')

    def test_nonlinear_species(self):
        spc = self._make_spc(freqs=[100.0, 200.0, 300.0])
        spc.final_xyz = _xyz_dict(*_water_coords())
        result = _statmech_to_dict(spc, '/tmp/project', point_group='C2v')
        self.assertEqual(result['rigid_rotor_kind'], 'asymmetric_top')
        self.assertFalse(result['is_linear'])
        self.assertEqual(result['harmonic_frequencies_cm1'], [100.0, 200.0, 300.0])
        self.assertEqual(result['spin_multiplicity'], 1)
        self.assertEqual(result['external_symmetry'], 2)
        self.assertEqual(result['point_group'], 'C2v')

    def test_with_point_group(self):
        spc = self._make_spc(freqs=[100.0])
        result = _statmech_to_dict(spc, '/tmp/project', point_group='C2v')
        self.assertEqual(result['point_group'], 'C2v')

    def test_linear_species(self):
        spc = self._make_spc(is_linear=True, freqs=[500.0, 600.0])
        result = _statmech_to_dict(spc, '/tmp/project', point_group='Dinfh')
        self.assertEqual(result['rigid_rotor_kind'], 'linear')
        self.assertTrue(result['is_linear'])

    def test_the_kind_is_null_without_a_point_group(self):
        spc = self._make_spc(freqs=[100.0, 200.0, 300.0])
        spc.final_xyz = _xyz_dict(*_water_coords())
        self.assertIsNone(_statmech_to_dict(spc, '/tmp/project')['rigid_rotor_kind'])

    def test_ts_filters_imaginary(self):
        spc = self._make_spc(is_ts=True, freqs=[-1500.0, 100.0, 200.0])
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertEqual(result['harmonic_frequencies_cm1'], [100.0, 200.0])

    def test_no_freqs(self):
        spc = self._make_spc(freqs=None)
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertIsNone(result['harmonic_frequencies_cm1'])

    def test_empty_torsions(self):
        spc = self._make_spc()
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertEqual(result['torsions'], [])

    def test_empty_rejected_torsions(self):
        spc = self._make_spc()
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertEqual(result['rejected_torsions'], [])

    def test_ring_check_dropped_bonds(self):
        """Test that the TS graph bonds the reactive ring check dropped are listed once, from every rotor"""
        spc = self._make_spc()
        self.assertEqual(_statmech_to_dict(spc, '/tmp/project')['ring_check_dropped_bonds'], [])
        bond = {'atoms': [7, 12], 'distance_angstrom': 2.925, 'ratio': 2.684}
        spc.rotors_dict = {0: {'success': None, 'pivots': [6, 7], 'ring_check_dropped_bonds': [bond]},
                           1: {'success': False, 'pivots': [3, 4], 'ring_check_dropped_bonds': [bond],
                               'invalidation_reason': 'reactive ring'},
                           2: {'success': False, 'pivots': [1, 2], 'invalidation_reason': 'scan failed'}}
        self.assertEqual(_statmech_to_dict(spc, '/tmp/project')['ring_check_dropped_bonds'], [bond])

    def test_mixed_rotors_split_between_torsions_and_rejected_torsions(self):
        spc = self._make_spc()
        spc.rotors_dict = {
            0: {'success': True, 'scan': [1, 2, 3, 4], 'pivots': [2, 3], 'symmetry': 3,
                'type': 'HinderedRotor', 'scan_path': ''},
            1: {'success': False, 'scan': [2, 3, 4, 5], 'pivots': [3, 4],
                'invalidation_reason': 'rotor set too many (5) times'},
        }
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertEqual(len(result['torsions']), 1)
        self.assertEqual(len(result['rejected_torsions']), 1)
        self.assertEqual(result['rejected_torsions'][0]['rotor_index'], 1)
        self.assertEqual(result['rejected_torsions'][0]['invalidation_reason'],
                         'rotor set too many (5) times')


class TestHarmonicFallbackInStatmech(unittest.TestCase):
    """Tests for the harmonic-fallback torsions in the statmech section of output.yml."""

    def _species(self, is_ts: bool = False) -> ARCSpecies:
        """
        Make an ethanol species, or a TS with ethanol's geometry, with its rotors determined.

        Args:
            is_ts (bool): Whether to make a TS.

        Returns:
            ARCSpecies: The species.
        """
        xyz = ARCSpecies(label='EtOH_xyz', smiles='CCO').get_xyz()
        spc = ARCSpecies(label='TS0', is_ts=True, xyz=xyz) if is_ts else ARCSpecies(label='EtOH', smiles='CCO')
        spc.determine_rotors()
        spc.freqs = [-1500.0, 300.0] if is_ts else [300.0]
        return spc

    def test_all_rotors_treated(self):
        spc = self._species()
        for rotor in spc.rotors_dict.values():
            rotor['success'] = True
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertEqual(result['harmonic_fallback_torsions'], [])
        self.assertEqual(result['n_harmonic_fallback_torsions'], 0)
        self.assertEqual(result['n_ring_torsions'], 0)

    def test_rotors_arkane_dropped_are_harmonic_torsions_not_fallback_entries(self):
        """The fallback list holds what ARC did not hand to Arkane; a rotor Arkane dropped is a harmonic torsion."""
        spc = self._species()
        for rotor in spc.rotors_dict.values():
            rotor['success'] = True
        spc.arkane_rotor_modes = list()
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertEqual(result['arkane_rotors_applied'], 0)
        self.assertEqual(result['arkane_treatment'], 'rrho')
        self.assertEqual([torsion['treatment'] for torsion in result['torsions']], ['harmonic', 'harmonic'])
        self.assertEqual(result['harmonic_fallback_torsions'], [])
        self.assertEqual(result['n_harmonic_fallback_torsions'], 0)

    def test_failed_and_stopped_rotors(self):
        spc = self._species()
        spc.rotors_dict[0]['success'] = False
        spc.rotors_dict[0]['invalidation_reason'] = 'Bond (1, 2) broke during the scan.'
        spc.rotors_dict[1]['trsh_methods'] = [{'change conformer': spc.get_xyz()}]
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertEqual(result['harmonic_fallback_torsions'], [
            {'pivot_atoms': [1, 2], 'atom_indices': [4, 1, 2, 3], 'cause': 'scan failed',
             'reason': 'Bond (1, 2) broke during the scan.'},
            {'pivot_atoms': [2, 3], 'atom_indices': [1, 2, 3, 9], 'cause': 'scan stopped (lower conformer found)',
             'reason': ''},
        ])
        self.assertEqual(result['n_harmonic_fallback_torsions'], 2)
        self.assertEqual(result['n_ring_torsions'], 0)

    def test_ts_with_all_rotors_failed(self):
        ts = self._species(is_ts=True)
        for rotor in ts.rotors_dict.values():
            rotor['success'] = False
            rotor['invalidation_reason'] = 'Pivots participate in the TS reaction zone (code: pivTS). '
        result = _statmech_to_dict(ts, '/tmp/project')
        self.assertEqual([(e['pivot_atoms'], e['cause']) for e in result['harmonic_fallback_torsions']],
                         [([1, 2], 'TS reaction zone'), ([2, 3], 'TS reaction zone')])
        self.assertEqual(result['n_harmonic_fallback_torsions'], 2)

    def test_ring_torsions_counted_apart(self):
        spc = ARCSpecies(label='cC6H12', smiles='C1CCCCC1')
        spc.freqs = [300.0]
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertEqual(len(result['harmonic_fallback_torsions']), 6)
        self.assertEqual(result['n_harmonic_fallback_torsions'], 0)
        self.assertEqual(result['n_ring_torsions'], 6)

    def test_lactam_ring_count_is_independent_of_stored_form(self):
        """The output ring-torsion count is five for either lactam resonance form."""
        for smiles in ['O=C1CCCN1', '[O-]C1=[NH+]CCC1']:
            with self.subTest(smiles=smiles):
                spc = ARCSpecies(label='lactam', smiles=smiles)
                result = _statmech_to_dict(spc, '/tmp/project')
                self.assertEqual(result['n_ring_torsions'], 5)
                self.assertEqual(result['n_harmonic_fallback_torsions'], 0)


class TestGetTorsions(unittest.TestCase):
    """Tests for _get_torsions."""

    def test_no_rotors_dict(self):
        spc = MagicMock()
        spc.e0_atom_corrections_applied = None
        spc.e0_bond_corrections_applied = None
        spc.arkane_rotor_modes = None
        spc.rotors_dict = None
        self.assertEqual(_get_torsions(spc, '/tmp'), [])

    def test_empty_rotors_dict(self):
        spc = MagicMock()
        spc.e0_atom_corrections_applied = None
        spc.e0_bond_corrections_applied = None
        spc.arkane_rotor_modes = None
        spc.rotors_dict = {}
        self.assertEqual(_get_torsions(spc, '/tmp'), [])

    def test_failed_rotor_skipped(self):
        spc = MagicMock()
        spc.e0_atom_corrections_applied = None
        spc.e0_bond_corrections_applied = None
        spc.arkane_rotor_modes = None
        spc.rotors_dict = {0: {'success': False, 'scan': [1, 2, 3, 4], 'pivots': [2, 3]}}
        self.assertEqual(_get_torsions(spc, '/tmp'), [])

    @staticmethod
    def make_spc(rotor_modes, rotor_count=1):
        """A species with ``rotor_count`` successful rotors, each labelled ``HinderedRotor``, and the rotor modes
        Arkane is recorded as having kept."""
        spc = MagicMock()
        spc.rotors_dict = {index: {'success': True, 'scan': [1, 2, 3, 4], 'pivots': [2, 3], 'symmetry': 3,
                                   'type': 'HinderedRotor', 'scan_path': ''} for index in range(rotor_count)}
        spc.arkane_rotor_modes = rotor_modes
        return spc

    def test_successful_rotor(self):
        result = _get_torsions(self.make_spc(['HinderedRotor']), '/tmp')
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['atom_indices'], [1, 2, 3, 4])
        self.assertEqual(result[0]['pivot_atoms'], [2, 3])
        self.assertEqual(result[0]['symmetry_number'], 3)
        self.assertEqual(result[0]['treatment'], 'hindered_rotor')
        self.assertIsNone(result[0]['barrier_kj_mol'])

    def test_free_rotor(self):
        result = _get_torsions(self.make_spc(['FreeRotor']), '/tmp')
        self.assertEqual(result[0]['treatment'], 'free_rotor')

    def test_treatment_is_taken_per_rotor_from_the_arkane_modes(self):
        result = _get_torsions(self.make_spc(['FreeRotor', 'HinderedRotor'], rotor_count=2), '/tmp')
        self.assertEqual([torsion['treatment'] for torsion in result], ['free_rotor', 'hindered_rotor'])

    def test_every_torsion_is_harmonic_when_arkane_kept_no_rotor(self):
        """A conformer Arkane kept no rotor mode for, which it writes after dropping every rotor for lack of a
        force-constant matrix, treats every torsion in its harmonic oscillator."""
        for rotor_count in (1, 3):
            with self.subTest(rotor_count=rotor_count):
                result = _get_torsions(self.make_spc([], rotor_count), '/tmp')
                self.assertEqual([torsion['treatment'] for torsion in result], ['harmonic'] * rotor_count)

    def test_treatment_is_null_unless_arkane_is_known_to_have_kept_every_rotor(self):
        """ARC's own ``type`` never decides the treatment. With no parsed Arkane output, with a different, non-zero
        number of rotors kept, or with a multi-dimensional mode, it is null."""
        for rotor_modes, rotor_count in ((None, 1), (['HinderedRotor'], 2), (['Mode'], 1),
                                         (['HinderedRotorClassicalND'], 1)):
            with self.subTest(rotor_modes=rotor_modes, rotor_count=rotor_count):
                result = _get_torsions(self.make_spc(rotor_modes, rotor_count), '/tmp')
                self.assertEqual(len(result), rotor_count)
                self.assertEqual([torsion['treatment'] for torsion in result], [None] * rotor_count)


class TestGetRejectedTorsions(unittest.TestCase):
    """Tests for _get_rejected_torsions."""

    def test_no_rotors_dict(self):
        spc = MagicMock()
        spc.rotors_dict = None
        self.assertEqual(_get_rejected_torsions(spc, '/tmp/project'), [])

    def test_empty_rotors_dict(self):
        spc = MagicMock()
        spc.rotors_dict = {}
        self.assertEqual(_get_rejected_torsions(spc, '/tmp/project'), [])

    def test_successful_rotor_excluded(self):
        spc = MagicMock()
        spc.rotors_dict = {
            0: {'success': True, 'scan': [1, 2, 3, 4], 'pivots': [2, 3],
                'invalidation_reason': ''},
        }
        self.assertEqual(_get_rejected_torsions(spc, '/tmp/project'), [])

    def test_rejected_rotor_with_reason(self):
        spc = MagicMock()
        spc.rotors_dict = {
            0: {'success': False, 'scan': [1, 2, 3, 4], 'pivots': [2, 3],
                'invalidation_reason': 'rotor set too many (5) times'},
        }
        result = _get_rejected_torsions(spc, '/tmp/project')
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['rotor_index'], 0)
        self.assertEqual(result[0]['invalidation_reason'], 'rotor set too many (5) times')
        self.assertEqual(result[0]['atom_indices'], [1, 2, 3, 4])
        self.assertEqual(result[0]['pivot_atoms'], [2, 3])
        self.assertEqual(result[0]['dimension'], 1)
        # No 'scan_path' on the rotor dict -> no scan log -> no dangling reference.
        self.assertNotIn('source_log', result[0])

    def test_rejected_rotor_with_empty_invalidation_reason(self):
        """ARC's default is an empty string; it must be carried as-is, not fabricated."""
        spc = MagicMock()
        spc.rotors_dict = {
            0: {'success': False, 'scan': [1, 2, 3, 4], 'pivots': [2, 3],
                'invalidation_reason': ''},
        }
        result = _get_rejected_torsions(spc, '/tmp/project')
        self.assertEqual(result[0]['invalidation_reason'], '')

    def test_pending_rotor_excluded(self):
        """``success is None`` is pending (never attempted / mid-troubleshooting), not rejected.

        A species' convergence does not depend on its rotors completing
        (``job_types['rotors']`` is initialised to ``True`` and never set
        False), so an ordinary converged species can carry rotors that are
        still ``None``. Those must not be published as reason-less
        rejections -- they simply are not decided yet, exactly like
        ``torsions`` already omits them.
        """
        spc = MagicMock()
        spc.rotors_dict = {
            0: {'scan': [1, 2, 3, 4], 'pivots': [2, 3]},  # no 'success' key -> .get() is None
            1: {'success': None, 'scan': [2, 3, 4, 5], 'pivots': [3, 4]},
        }
        result = _get_rejected_torsions(spc, '/tmp/project')
        self.assertEqual(result, [])

    def test_mix_of_successful_pending_and_rejected_rotors(self):
        spc = MagicMock()
        spc.rotors_dict = {
            0: {'success': True, 'scan': [1, 2, 3, 4], 'pivots': [2, 3],
                'invalidation_reason': ''},
            1: {'success': False, 'scan': [2, 3, 4, 5], 'pivots': [3, 4],
                'invalidation_reason': 'rotor set too many (5) times'},
            2: {'success': False, 'scan': [3, 4, 5, 6], 'pivots': [4, 5],
                'invalidation_reason': ''},
            3: {'success': None, 'scan': [4, 5, 6, 7], 'pivots': [5, 6]},
        }
        result = _get_rejected_torsions(spc, '/tmp/project')
        self.assertEqual({entry['rotor_index'] for entry in result}, {1, 2})

    def test_only_rejected_rotors(self):
        """A species where ARC found rotors but rejected every one of them."""
        spc = MagicMock()
        spc.rotors_dict = {
            0: {'success': False, 'scan': [1, 2, 3, 4], 'pivots': [2, 3],
                'invalidation_reason': 'rotor set too many (5) times'},
            1: {'success': False, 'scan': [2, 3, 4, 5], 'pivots': [3, 4],
                'invalidation_reason': 'rotor set too many (3) times'},
        }
        result = _get_rejected_torsions(spc, '/tmp/project')
        self.assertEqual(len(result), 2)
        self.assertEqual({entry['rotor_index'] for entry in result}, {0, 1})


class TestGetUnresolvedTorsions(unittest.TestCase):
    """Tests for _get_unresolved_torsions and the partition of rotors_dict between the three torsion lists."""

    def setUp(self):
        self.project_directory = tempfile.mkdtemp(prefix='arc_unresolved_torsions_')
        self.addCleanup(shutil.rmtree, self.project_directory, ignore_errors=True)
        self.previous_scan = os.path.join(self.project_directory, 'calcs', 'Species', 'spc', 'scan_a1', 'output.out')
        os.makedirs(os.path.dirname(self.previous_scan))
        with open(self.previous_scan, 'w') as handle:
            handle.write('scan')

    def make_spc(self):
        """A species with one successful, one rejected, and three unresolved rotors."""
        spc = MagicMock()
        spc.is_ts = False
        spc._is_linear = False
        spc.freqs = None
        spc.arkane_rotor_modes = None
        spc.rotors_dict = {
            0: {'success': True, 'scan': [1, 2, 3, 4], 'pivots': [2, 3], 'symmetry': 3, 'scan_path': '',
                'dimensions': 1, 'invalidation_reason': ''},
            1: {'success': False, 'scan': [2, 3, 4, 5], 'pivots': [3, 4], 'scan_path': '', 'dimensions': 1,
                'invalidation_reason': 'rotor set too many (5) times'},
            2: {'success': None, 'scan': [3, 4, 5, 6], 'pivots': [4, 5], 'scan_path': '', 'dimensions': 1,
                'invalidation_reason': ''},
            3: {'success': None, 'scan': [4, 5, 6, 7], 'pivots': [5, 6], 'scan_path': self.previous_scan,
                'dimensions': 1, 'invalidation_reason': 'Rotor scan is not smooth. '},
            4: {'scan': [[1, 2, 3, 4], [2, 3, 4, 5]], 'pivots': [[2, 3], [3, 4]], 'dimensions': 2},
        }
        spc.get_resonance_multiple_bonds.return_value = {(3, 4)}
        return spc

    def test_no_rotors(self):
        for rotors_dict in (None, {}):
            with self.subTest(rotors_dict=rotors_dict):
                spc = MagicMock()
                spc.rotors_dict = rotors_dict
                self.assertEqual(_get_unresolved_torsions(spc, self.project_directory), [])

    def test_only_rotors_whose_success_is_none_are_unresolved(self):
        result = _get_unresolved_torsions(self.make_spc(), self.project_directory)
        self.assertEqual([entry['rotor_index'] for entry in result], [2, 3, 4])

    def test_a_never_scanned_rotor_has_no_reason_and_no_log(self):
        entry = _get_unresolved_torsions(self.make_spc(), self.project_directory)[0]
        self.assertEqual(entry, {'rotor_index': 2, 'atom_indices': [3, 4, 5, 6], 'pivot_atoms': [4, 5],
                                 'delocalised': False, 'dimension': 1})

    def test_a_multi_dimensional_rotor_is_delocalised_when_one_of_its_pivot_bonds_is(self):
        entry = _get_unresolved_torsions(self.make_spc(), self.project_directory)[2]
        self.assertEqual(entry['pivot_atoms'], [[2, 3], [3, 4]])
        self.assertIs(entry['delocalised'], True)

    def test_unknown_multiple_bonds_leave_every_mark_unknown(self):
        spc = self.make_spc()
        spc.get_resonance_multiple_bonds.return_value = None
        self.assertEqual([entry['delocalised'] for entry in _get_unresolved_torsions(spc, self.project_directory)],
                         [None, None, None])

    def test_a_rotor_being_troubleshot_keeps_its_reason_and_previous_log(self):
        entry = _get_unresolved_torsions(self.make_spc(), self.project_directory)[1]
        self.assertEqual(entry['invalidation_reason'], 'Rotor scan is not smooth. ')
        self.assertEqual(entry['source_log'], os.path.join('calcs', 'Species', 'spc', 'scan_a1', 'output.out'))

    def test_a_multi_dimensional_rotor_without_a_success_key_is_unresolved(self):
        entry = _get_unresolved_torsions(self.make_spc(), self.project_directory)[2]
        self.assertEqual(entry['dimension'], 2)
        self.assertEqual(entry['atom_indices'], [[1, 2, 3, 4], [2, 3, 4, 5]])
        self.assertNotIn('invalidation_reason', entry)
        self.assertNotIn('source_log', entry)

    def test_the_three_lists_partition_the_rotors(self):
        spc = self.make_spc()
        result = _statmech_to_dict(spc, self.project_directory)
        treated = [index for index, rotor in spc.rotors_dict.items()
                   if rotor['scan'] in [torsion['atom_indices'] for torsion in result['torsions']]]
        rejected = [entry['rotor_index'] for entry in result['rejected_torsions']]
        unresolved = [entry['rotor_index'] for entry in result['unresolved_torsions']]
        self.assertEqual((treated, rejected, unresolved), ([0], [1], [2, 3, 4]))
        listed = treated + rejected + unresolved
        self.assertEqual(len(listed), len(set(listed)))
        self.assertEqual(sorted(listed), sorted(spc.rotors_dict))

    def test_a_success_value_arc_does_not_write_is_in_none_of_the_lists(self):
        """A non-boolean ``success``, as a hand-edited restart file can hold, is in none of the three lists."""
        spc = self.make_spc()
        spc.rotors_dict = {
            0: {'success': 1, 'scan': [1, 2, 3, 4], 'pivots': [2, 3], 'symmetry': 3, 'scan_path': '',
                'dimensions': 1, 'invalidation_reason': ''},
            1: {'success': 'True', 'scan': [2, 3, 4, 5], 'pivots': [3, 4], 'symmetry': 1, 'scan_path': '',
                'dimensions': 1, 'invalidation_reason': ''},
        }
        result = _statmech_to_dict(spc, self.project_directory)
        self.assertEqual((result['torsions'], result['rejected_torsions'], result['unresolved_torsions']),
                         ([], [], []))


class TestGetRotorScansEnabled(unittest.TestCase):
    """Tests for _get_rotor_scans_enabled and its export in the statmech block."""

    @staticmethod
    def make_spc(is_ts=False, irc_label=None, yml_path=None, rotors_dict=None):
        """A species stand-in with the attributes the eligibility reads."""
        return SimpleNamespace(is_ts=is_ts, irc_label=irc_label, yml_path=yml_path,
                               rotors_dict={} if rotors_dict is None else rotors_dict)

    def test_an_eligible_species_of_a_run_that_requested_rotor_scans(self):
        self.assertIs(_get_rotor_scans_enabled(self.make_spc(), True), True)
        self.assertIs(_get_rotor_scans_enabled(self.make_spc(rotors_dict={0: {'success': None}}), True), True)

    def test_a_run_that_did_not_request_rotor_scans(self):
        self.assertIs(_get_rotor_scans_enabled(self.make_spc(), False), False)
        self.assertIs(_get_rotor_scans_enabled(self.make_spc(is_ts=True), False), False)

    def test_an_unknown_run_request_is_null(self):
        self.assertIsNone(_get_rotor_scans_enabled(self.make_spc(), None))
        self.assertIsNone(_get_rotor_scans_enabled(self.make_spc(irc_label='TS0'), None))

    def test_a_species_marked_to_spawn_no_rotor_scans(self):
        spc = self.make_spc()
        spc.rotors_dict = None
        self.assertIs(_get_rotor_scans_enabled(spc, True), False)

    def test_a_species_loaded_from_an_arkane_yaml(self):
        self.assertIs(_get_rotor_scans_enabled(self.make_spc(yml_path='/path/to/spc.yml'), True), False)

    def test_an_irc_endpoint_species(self):
        self.assertIs(_get_rotor_scans_enabled(self.make_spc(irc_label='TS0'), True), False)

    def test_a_ts_whose_irc_species_were_spawned(self):
        self.assertIs(_get_rotor_scans_enabled(self.make_spc(is_ts=True, irc_label='IRC_TS0_1 IRC_TS0_2'), True),
                      True)

    def test_the_statmech_block_states_it(self):
        spc = MagicMock()
        spc.is_ts = False
        spc._is_linear = False
        spc.freqs = None
        spc.arkane_rotor_modes = None
        spc.rotors_dict = {}
        spc.irc_label = None
        spc.yml_path = None
        spc.mol = None
        for rotors_requested in (True, False, None):
            with self.subTest(rotors_requested=rotors_requested):
                result = _statmech_to_dict(spc, '/tmp/project', rotors_requested=rotors_requested)
                self.assertIs(result['rotor_scans_enabled'], rotors_requested)
                self.assertEqual(result['unresolved_torsions'], [])


class TestGetStatmechValueSource(unittest.TestCase):
    """Tests for _get_statmech_value_source and the two source keys of the statmech block."""

    def test_user_derived_and_null(self):
        spc = SimpleNamespace(external_symmetry=3, optical_isomers=2, statmech_derived={'optical_isomers'})
        self.assertEqual(_get_statmech_value_source(spc, 'external_symmetry'), 'user')
        self.assertEqual(_get_statmech_value_source(spc, 'optical_isomers'), 'derived')
        spc = SimpleNamespace(external_symmetry=None, optical_isomers=None, statmech_derived=set())
        self.assertIsNone(_get_statmech_value_source(spc, 'external_symmetry'))
        self.assertIsNone(_get_statmech_value_source(spc, 'optical_isomers'))

    def test_a_species_adopting_both_values_from_arkane_output(self):
        spc = ARCSpecies(label='NH3', smiles='N')
        adopt_arkane_statmech_value(spc, 'external_symmetry', 3, source="Arkane's output")
        adopt_arkane_statmech_value(spc, 'optical_isomers', 1, source="Arkane's output")
        self.assertEqual((_get_statmech_value_source(spc, 'external_symmetry'),
                          _get_statmech_value_source(spc, 'optical_isomers')), ('derived', 'derived'))

    def test_a_user_value_stays_user_when_arkane_reports_another(self):
        spc = ARCSpecies(label='NH3', smiles='N', external_symmetry=1)
        with self.assertLogs('arc', level='WARNING'):
            adopt_arkane_statmech_value(spc, 'external_symmetry', 3, source="Arkane's output")
        self.assertEqual(spc.external_symmetry, 1)
        self.assertEqual(_get_statmech_value_source(spc, 'external_symmetry'), 'user')

    def test_one_of_each_on_the_same_species_in_the_statmech_block(self):
        spc = ARCSpecies(label='NH3', smiles='N', external_symmetry=3)
        spc.final_xyz = spc.get_xyz()
        spc.freqs = [1000.0]
        adopt_arkane_statmech_value(spc, 'optical_isomers', 1, source="Arkane's output")
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertEqual((result['external_symmetry'], result['external_symmetry_source']), (3, 'user'))
        self.assertEqual((result['optical_isomers'], result['optical_isomers_source']), (1, 'derived'))
        spc = ARCSpecies(label='NH3', smiles='N')
        spc.final_xyz = spc.get_xyz()
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertEqual((result['external_symmetry'], result['external_symmetry_source']), (None, None))

    def test_a_ts(self):
        ts = ARCSpecies(label='TS0', is_ts=True, xyz='O 0.0 0.0 0.0\nH 0.0 0.0 0.96\nH 0.9 0.0 -0.3',
                        multiplicity=1, charge=0, optical_isomers=1)
        ts.freqs = [-1000.0, 1500.0, 3600.0]
        adopt_arkane_statmech_value(ts, 'external_symmetry', 2, source="Arkane's output")
        result = _statmech_to_dict(ts, '/tmp/project')
        self.assertEqual((result['optical_isomers_source'], result['external_symmetry_source']), ('user', 'derived'))

    def test_a_species_loaded_from_an_arkane_yaml(self):
        yml_path = os.path.join(ARC_TESTING_PATH, 'yml_testing', 'N4H6.yml')
        spc = ARCSpecies(yml_path=yml_path)
        self.assertEqual((_get_statmech_value_source(spc, 'external_symmetry'),
                          _get_statmech_value_source(spc, 'optical_isomers')), ('derived', 'derived'))
        with self.assertLogs('arc', level='WARNING'):
            spc = ARCSpecies(yml_path=yml_path, external_symmetry=1)
        self.assertEqual((spc.external_symmetry, _get_statmech_value_source(spc, 'external_symmetry')), (1, 'user'))
        self.assertEqual(_get_statmech_value_source(spc, 'optical_isomers'), 'derived')


class TestGetRotorBarrier(unittest.TestCase):
    """Tests for _get_rotor_barrier."""

    def test_no_scan_path(self):
        self.assertIsNone(_get_rotor_barrier({}, '/tmp'))
        self.assertIsNone(_get_rotor_barrier({'scan_path': ''}, '/tmp'))

    def test_missing_file(self):
        self.assertIsNone(_get_rotor_barrier({'scan_path': '/nonexistent/file.log'}, '/tmp'))

    @patch('arc.output.parse_1d_scan_energies', return_value=([0.0, 5.2, 10.1, 3.3], [0, 90, 180, 270]))
    def test_valid_barrier(self, mock_parse):
        with tempfile.NamedTemporaryFile(suffix='.log', delete=False) as f:
            f.write(b'dummy scan data')
            tmp_path = f.name
        try:
            result = _get_rotor_barrier({'scan_path': tmp_path}, '/tmp')
            self.assertAlmostEqual(result, 10.1)
        finally:
            os.unlink(tmp_path)

    @patch('arc.output.parse_1d_scan_energies', side_effect=Exception('parse error'))
    def test_parse_failure(self, mock_parse):
        with tempfile.NamedTemporaryFile(suffix='.log', delete=False) as f:
            f.write(b'dummy')
            tmp_path = f.name
        try:
            self.assertIsNone(_get_rotor_barrier({'scan_path': tmp_path}, '/tmp'))
        finally:
            os.unlink(tmp_path)


class TestParseOptLog(unittest.TestCase):
    """Tests for _parse_opt_log and the Gaussian parse_opt_steps adapter."""

    def test_gaussian_opt_log(self):
        """Parse a real Gaussian opt log for step count and final energy."""
        opt_path = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        n_steps, e_hartree, final_xyz, final_isotopes = _parse_opt_log(opt_path, '/dummy')
        self.assertEqual(n_steps, 4)
        self.assertIsNotNone(e_hartree)
        self.assertAlmostEqual(e_hartree, -116.986089069, places=6)
        self.assertIsNotNone(final_xyz)

    def test_missing_file(self):
        n_steps, e_hartree, final_xyz, final_isotopes = _parse_opt_log('/nonexistent/file.log', '/tmp')
        self.assertIsNone(n_steps)
        self.assertIsNone(e_hartree)
        self.assertIsNone(final_xyz)

    def test_none_path(self):
        n_steps, e_hartree, final_xyz, final_isotopes = _parse_opt_log(None, '/tmp')
        self.assertIsNone(n_steps)
        self.assertIsNone(e_hartree)
        self.assertIsNone(final_xyz)

    def test_parse_zpe_from_freq_log(self):
        """Parse ZPE from a real Gaussian freq log."""
        freq_path = os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out')
        zpe = _parse_zpe(freq_path, '/dummy')
        self.assertIsNotNone(zpe)
        self.assertAlmostEqual(zpe, 0.0945, places=3)  # ~0.0945 Hartree for iC3H7

    def test_gaussian_adapter_parse_opt_steps(self):
        """Test the Gaussian adapter method directly."""
        from arc.parser.adapters.gaussian import GaussianParser
        opt_path = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        parser = GaussianParser(log_file_path=opt_path)
        self.assertEqual(parser.parse_opt_steps(), 4)

    def test_parse_opt_steps_via_make_parser(self):
        """Test the top-level parse_opt_steps function."""
        from arc.parser.parser import parse_opt_steps
        opt_path = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        self.assertEqual(parse_opt_steps(opt_path), 4)


class TestJobInputXyz(unittest.TestCase):
    """The input geometry of a job is the one in its own input file, whatever ``initial_xyz`` holds by then."""

    def setUp(self):
        self.project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.project_directory, ignore_errors=True)
        self.opt_log = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        self.xyz = parse_geometry(self.opt_log)

    def shifted(self, shift: float) -> dict:
        """The geometry of the opt log with the first atom displaced."""
        (x, y, z), *others = self.xyz['coords']
        return {**self.xyz, 'coords': ((x + shift, y, z), *others)}

    def write_job(self, name: str, adapter: str = 'gaussian', xyz: dict | None = None, charge: int = 0) -> str:
        """Let an adapter write the input file of an opt job, and return the path of the log of that job."""
        xyz = xyz or self.xyz
        job = job_factory(job_adapter=adapter, job_type='opt', job_name=name, execution_type='incore', testing=True,
                          level=Level(method='wb97xd', basis='def2tzvp'), project='test',
                          project_directory=self.project_directory, server='local', xyz=xyz,
                          species=[ARCSpecies(label='iC3H7', xyz=xyz, charge=charge,
                                              multiplicity=1 if charge else 2)])
        job.write_input_file()
        if adapter == 'terachem':
            save_geo(xyz=job.xyz, path=job.local_path, filename='coords', format_='xyz')
        return job.local_path_to_output_file

    def spc_to_dict(self, paths: dict) -> dict:
        """The record of a converged species whose ``initial_xyz`` ARC replaced with the optimized geometry."""
        species = ARCSpecies(label='iC3H7', xyz=self.xyz, multiplicity=2)
        species.initial_xyz = species.final_xyz = self.xyz
        return _spc_to_dict(species, {'iC3H7': {'convergence': True, 'paths': paths, 'job_types': {'opt': True}}},
                            self.project_directory)

    def test_the_geometry_an_adapter_wrote_is_read_back(self):
        """Every atom is read in order from the input file of each program, for a charged species as well."""
        for adapter in ['gaussian', 'molpro', 'orca', 'qchem', 'terachem', 'pyscf', 'mockter']:
            for charge in [0, -1]:
                with self.subTest(adapter=adapter, charge=charge):
                    log = self.write_job(f'opt_{adapter}_{charge}', adapter=adapter, charge=charge)
                    expected = parse_xyz_from_file(os.path.join(os.path.dirname(log), 'input.yml')) \
                        if adapter == 'mockter' else self.xyz
                    self.assertEqual(_get_job_input_xyz(log, self.xyz['symbols'], self.project_directory),
                                     xyz_to_str(expected))

    def test_an_input_that_does_not_give_the_geometry_of_the_job_is_left_out(self):
        """No input file, other elements, several input files or jobs, and the inputs of CFOUR and xTB give None."""
        symbols = self.xyz['symbols']
        log = self.write_job('opt_a1')
        deck = os.path.join(os.path.dirname(log), 'input.gjf')
        self.assertIsNotNone(_get_job_input_xyz(log, symbols, self.project_directory))
        self.assertIsNone(_get_job_input_xyz(log, symbols[::-1], self.project_directory))
        for adapter in ['cfour', 'xtb']:
            self.assertIsNone(_get_job_input_xyz(self.write_job(f'opt_{adapter}', adapter=adapter), symbols,
                                                 self.project_directory))
        with open(deck, 'a') as f:
            f.write('--link1--\n')
        self.assertIsNone(_get_job_input_xyz(log, symbols, self.project_directory))
        log = self.write_job('opt_a3')
        shutil.copyfile(os.path.join(os.path.dirname(log), 'input.gjf'), os.path.join(os.path.dirname(log), 'input.in'))
        self.assertIsNone(_get_job_input_xyz(log, symbols, self.project_directory))
        self.assertIsNone(_get_job_input_xyz('calcs/opt_a4/input.log', symbols, self.project_directory))
        self.assertIsNone(_get_job_input_xyz(None, symbols, self.project_directory))

    def test_each_stage_states_its_own_input(self):
        """The coarse input is not the coarse output, nor is the fine input after another job ran in between."""
        coarse, fine = self.write_job('opt_a1', xyz=self.shifted(0.3)), self.write_job('opt_a2', xyz=self.shifted(0.1))
        for log in (coarse, fine):
            shutil.copyfile(self.opt_log, log)
        record = self.spc_to_dict({'geo_coarse': coarse, 'geo': fine})
        self.assertEqual(record['coarse_opt_input_xyz'], xyz_to_str(self.shifted(0.3)))
        self.assertEqual(record['coarse_opt_output_xyz'], xyz_to_str(self.xyz))
        self.assertEqual(record['opt_input_xyz'], xyz_to_str(self.shifted(0.1)))
        os.remove(os.path.join(os.path.dirname(coarse), 'input.gjf'))
        record = self.spc_to_dict({'geo_coarse': coarse, 'geo': fine})
        self.assertIsNone(record['coarse_opt_input_xyz'])
        self.assertEqual(record['coarse_opt_output_xyz'], xyz_to_str(self.xyz))

    def test_a_single_stage_opt_and_a_species_without_an_opt(self):
        """A single opt or composite job states its own input, and without an opt there is no input to state."""
        log = self.write_job('opt_a1', xyz=self.shifted(0.2))
        shutil.copyfile(self.opt_log, log)
        for key in ['geo', 'composite']:
            self.assertEqual(self.spc_to_dict({key: log})['opt_input_xyz'], xyz_to_str(self.shifted(0.2)))
        self.assertIsNone(self.spc_to_dict({'geo': ''})['opt_input_xyz'])

    def test_an_atom_has_no_opt_input(self):
        """The single point log an atom has as its 'geo' path does not give an optimization input."""
        folder = os.path.join(self.project_directory, 'calcs', 'Species', 'H', 'sp_a1')
        os.makedirs(folder)
        log = os.path.join(folder, 'input.log')
        with open(os.path.join(folder, 'input.gjf'), 'w') as f:
            f.write('#P wb97xd/def2tzvp\n\nH\n\n0 2\nH 0.0 0.0 0.0\n\n')
        with open(log, 'w') as f:
            f.write(' Entering Gaussian System, Link 0=g16\n Atom     1 has atomic number  1 and mass   1.00783\n')
        species = ARCSpecies(label='H', smiles='[H]', xyz='H 0.0 0.0 0.0')
        self.assertIsNotNone(_get_job_input_xyz(log, ('H',), self.project_directory))
        record = _spc_to_dict(species, {'H': {'convergence': True, 'paths': {'geo': log, 'sp': log},
                                              'job_types': {'sp': True}}}, self.project_directory)
        self.assertIsNone(record['opt_input_xyz'])
        self.assertIsNone(record['opt_input_xyz_isotopes'])


class TestParseSpinDiagnostic(unittest.TestCase):
    """Tests for _parse_spin_diagnostic (output.yml S**2 plumbing)."""

    def test_open_shell_gaussian_doublet(self):
        """Test that an open-shell doublet yields s_squared, expected and annihilated"""
        sp = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species', 'NH2_freq.out')
        sd = _parse_spin_diagnostic(sp, None, None, multiplicity=2, project_directory='/dummy')
        self.assertIsNotNone(sd)
        self.assertAlmostEqual(sd['s_squared'], 0.7535)
        self.assertAlmostEqual(sd['s_squared_expected'], 0.75)
        self.assertAlmostEqual(sd['s_squared_annihilated'], 0.75)

    def test_expected_recomputed_from_arc_multiplicity(self):
        """Test that s_squared_expected comes from ARC's multiplicity, a triplet giving 2.0"""
        sp = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'TSs', 'TS_freq.out')
        sd = _parse_spin_diagnostic(sp, None, None, multiplicity=3, project_directory='/dummy')
        self.assertIsNotNone(sd)
        self.assertAlmostEqual(sd['s_squared'], 2.0153)
        self.assertAlmostEqual(sd['s_squared_expected'], 2.0)

    def test_closed_shell_returns_none(self):
        """Test that a restricted log, which prints no <S**2>, yields None"""
        sp = os.path.join(ARC_TESTING_PATH, 'composite', 'C2H5NO2__C2H5ONO.out')
        self.assertIsNone(_parse_spin_diagnostic(sp, None, None, multiplicity=1, project_directory='/dummy'))

    def test_fallback_to_freq_when_sp_absent(self):
        """Test that an absent sp log falls back to the freq log"""
        freq = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species', 'NH2_freq.out')
        sd = _parse_spin_diagnostic(None, freq, None, multiplicity=2, project_directory='/dummy')
        self.assertIsNotNone(sd)
        self.assertAlmostEqual(sd['s_squared'], 0.7535)

    def test_no_paths_returns_none(self):
        """Test that no candidate log yields None"""
        self.assertIsNone(_parse_spin_diagnostic(None, None, None, multiplicity=2, project_directory='/dummy'))

    def test_orca_open_shell_no_annihilation_key(self):
        """Test that an ESS reporting no annihilated value omits the key from the block"""
        sp = os.path.join(ARC_TESTING_PATH, 'neb', 'neb_res.out')
        sd = _parse_spin_diagnostic(sp, None, None, multiplicity=2, project_directory='/dummy')
        self.assertIsNotNone(sd)
        self.assertNotIn('s_squared_annihilated', sd)
        self.assertAlmostEqual(sd['s_squared_expected'], 0.75)

    def test_a_stability_log_is_not_read_off_its_eigenvectors(self):
        """Test that a Stable job's log yields the wavefunction's <S**2>, not a root's"""
        sp = os.path.join(ARC_TESTING_PATH, 'stability', 'stable_unrestricted_doublet_ts.out')
        sd = _parse_spin_diagnostic(sp, None, None, multiplicity=2, project_directory='/dummy')
        self.assertIsNotNone(sd)
        self.assertAlmostEqual(sd['s_squared'], 0.7536)
        restricted = os.path.join(ARC_TESTING_PATH, 'stability', 'stable_restricted_singlet_ts.out')
        self.assertIsNone(_parse_spin_diagnostic(restricted, None, None, multiplicity=1,
                                                 project_directory='/dummy'))

    def test_the_sp_log_is_preferred_over_the_freq_and_opt_logs(self):
        """Test that the sp log wins when several candidate logs exist"""
        sp = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species', 'NH2_freq.out')
        freq = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'TSs', 'TS_freq.out')
        opt = os.path.join(ARC_TESTING_PATH, 'freq', 'CH3OO_freq_gaussian.out')
        sd = _parse_spin_diagnostic(sp, freq, opt, multiplicity=2, project_directory=ARC_TESTING_PATH)
        self.assertAlmostEqual(sd['s_squared'], 0.7535)
        self.assertNotAlmostEqual(sd['s_squared'], 2.0153)
        self.assertNotAlmostEqual(sd['s_squared'], 0.7544)

    def test_the_log_the_value_was_read_from_is_recorded(self):
        """Test that the block names the log its <S**2> came from"""
        freq = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species', 'NH2_freq.out')
        sd = _parse_spin_diagnostic(None, freq, None, multiplicity=2, project_directory=ARC_TESTING_PATH)
        self.assertEqual(sd['log'], os.path.join('restart', '2_restart_rate', 'calcs', 'Species',
                                                 'NH2_freq.out'))

    def test_an_sp_log_that_holds_no_s_squared_is_not_replaced_by_another_job(self):
        """Test that a present sp log yielding no <S**2> ends the search rather than falling through"""
        sp = os.path.join(ARC_TESTING_PATH, 'composite', 'C2H5NO2__C2H5ONO.out')
        freq = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species', 'NH2_freq.out')
        self.assertIsNone(_parse_spin_diagnostic(sp, freq, None, multiplicity=2,
                                                 project_directory=ARC_TESTING_PATH))

    def test_the_expected_value_falls_back_to_the_one_the_ess_reported(self):
        """Test that ORCA's Ideal value S*(S+1) is used when ARC's multiplicity is unknown"""
        sp = os.path.join(ARC_TESTING_PATH, 'neb', 'neb_res.out')
        sd = _parse_spin_diagnostic(sp, None, None, multiplicity=None, project_directory=ARC_TESTING_PATH)
        self.assertIsNotNone(sd)
        self.assertAlmostEqual(sd['s_squared_expected'], 0.75)


class TestParseEssVersion(unittest.TestCase):
    """Tests for parse_ess_version across ESS adapters."""

    def test_gaussian(self):
        from arc.parser.parser import parse_ess_version
        path = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        self.assertEqual(parse_ess_version(path), 'Gaussian 09, Revision D.01')

    def test_orca(self):
        from arc.parser.parser import parse_ess_version
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
        self.assertEqual(parse_ess_version(path), 'ORCA 5.0.4')

    def test_qchem(self):
        from arc.parser.parser import parse_ess_version
        path = os.path.join(ARC_TESTING_PATH, 'N2H4_opt_QChem.out')
        self.assertEqual(parse_ess_version(path), 'Q-Chem 4.4')

    def test_molpro(self):
        from arc.parser.parser import parse_ess_version
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        self.assertEqual(parse_ess_version(path), 'Molpro 2015.1.37')


class TestGetEssVersions(unittest.TestCase):
    """Tests for _get_ess_versions."""

    def test_gaussian_log(self):
        paths = {'sp': os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')}
        result = _get_ess_versions(paths, '/dummy')
        self.assertIn('sp', result)
        self.assertIn('Gaussian 09', result['sp'])

    def test_shared_log_file_reports_all_job_types(self):
        """When sp and geo point to the same file, both job types should appear with the same version."""
        log = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        paths = {'sp': log, 'geo': log}
        result = _get_ess_versions(paths, '/dummy')
        self.assertEqual(len(result), 2)
        self.assertIn('sp', result)
        self.assertIn('opt', result)
        self.assertEqual(result['sp'], result['opt'])

    def test_no_paths(self):
        self.assertIsNone(_get_ess_versions({}, '/dummy'))

    def test_missing_files(self):
        paths = {'sp': '/nonexistent.log', 'geo': '/also_missing.log'}
        self.assertIsNone(_get_ess_versions(paths, '/dummy'))


class TestGetEssSoftware(unittest.TestCase):
    """Tests for _get_ess_software."""

    gaussian_log = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
    orca_log = os.path.join(ARC_TESTING_PATH, 'orca_example_opt.log')

    def test_mixed_program_run(self):
        """A run whose opt and sp used different programs reports both, keyed by job type."""
        paths = {'geo': self.gaussian_log, 'sp': self.orca_log}
        self.assertEqual(_get_ess_software(paths, '/dummy'),
                         {'opt': 'gaussian', 'sp': 'orca'})

    def test_pairs_with_ess_versions_for_a_mixed_program_run(self):
        """Each version banner is paired with the program that actually produced it."""
        paths = {'geo': self.gaussian_log, 'sp': self.orca_log}
        software = _get_ess_software(paths, '/dummy')
        versions = _get_ess_versions(paths, '/dummy')
        self.assertEqual(software['opt'], 'gaussian')
        self.assertIn('Gaussian', versions['opt'])
        self.assertEqual(software['sp'], 'orca')
        self.assertIn('ORCA', versions['sp'])

    def test_key_set_is_a_superset_of_the_version_key_set(self):
        paths = {'geo': self.gaussian_log, 'sp': self.orca_log}
        software = _get_ess_software(paths, '/dummy')
        versions = _get_ess_versions(paths, '/dummy')
        self.assertLessEqual(set(versions), set(software))

    def test_shared_log_file_reports_all_job_types(self):
        paths = {'sp': self.gaussian_log, 'geo': self.gaussian_log}
        self.assertEqual(_get_ess_software(paths, '/dummy'),
                         {'sp': 'gaussian', 'opt': 'gaussian'})

    def test_relative_paths_are_resolved_against_the_project_directory(self):
        paths = {'geo': os.path.join('opt', 'iC3H7.out')}
        self.assertEqual(_get_ess_software(paths, ARC_TESTING_PATH), {'opt': 'gaussian'})

    def test_no_paths(self):
        self.assertIsNone(_get_ess_software({}, '/dummy'))

    def test_missing_files(self):
        paths = {'sp': '/nonexistent.log', 'geo': '/also_missing.log'}
        self.assertIsNone(_get_ess_software(paths, '/dummy'))


class TestPySCFProvenanceExport(unittest.TestCase):
    """The ESS provenance a PySCF job's output.yml gives the export: the program, its version and its own log."""

    xyz = {'symbols': ('H', 'H'), 'isotopes': (1, 1), 'coords': ((0.0, 0.0, 0.0), (0.0, 0.0, 0.74))}

    def setUp(self):
        self.project_directory = tempfile.mkdtemp(prefix='test_pyscf_provenance_')
        self.addCleanup(shutil.rmtree, self.project_directory, ignore_errors=True)

    def write_job(self, job_name: str, content: dict, native_log: bool = True) -> str:
        """Write a PySCF job directory with ``content`` as its output.yml and, if asked, a pyscf.log; return the
        output.yml path."""
        job_dir = os.path.join(self.project_directory, 'calcs', 'Species', 'H2', job_name)
        os.makedirs(job_dir)
        path = os.path.join(job_dir, 'output.yml')
        with open(path, 'w') as f:
            yaml.safe_dump(content, f)
        if native_log:
            with open(os.path.join(job_dir, 'pyscf.log'), 'w') as f:
                f.write('PySCF version 2.13.1\n')
        return path

    def current_output(self, **extra) -> dict:
        """A schema 2 output.yml with the provenance fields pyscf_script writes."""
        return {'schema_version': 2, 'adapter': 'pyscf', 'success': True, 'error': None,
                'pyscf_version': '2.13.1', 'log_file': 'pyscf.log', 'device': 'cpu',
                'e_tot_hartree': -1.1734967936863163, 'scf_converged': True, 'scf_cycles': 5,
                'xc': 'b3lyp', 'basis': 'def2-svp', 'grids_level': 3, 'nlcgrids_level': None,
                'xyz': {'symbols': ['H', 'H'], 'isotopes': [1, 1], 'coords': [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]},
                'sp': -3081.0154087541546, 'dipole': 0.0, **extra}

    def test_a_pyscf_job_is_recorded_as_pyscf_with_its_version_and_log(self):
        """ess_software names pyscf rather than the YAML parser, ess_versions the PySCF version, and
        ess_native_logs the run-relative pyscf.log."""
        opt_path = self.write_job('opt_a1', self.current_output())
        sp_path = self.write_job('sp_a2', self.current_output())
        paths = {'geo': opt_path, 'sp': sp_path}
        self.assertEqual(_get_ess_software(paths, self.project_directory), {'opt': 'pyscf', 'sp': 'pyscf'})
        self.assertEqual(_get_ess_versions(paths, self.project_directory),
                         {'opt': 'PySCF 2.13.1', 'sp': 'PySCF 2.13.1'})
        self.assertEqual(_get_ess_native_logs(paths, self.project_directory),
                         {'opt': os.path.join('calcs', 'Species', 'H2', 'opt_a1', 'pyscf.log'),
                          'sp': os.path.join('calcs', 'Species', 'H2', 'sp_a2', 'pyscf.log')})
        self.assertEqual(_observe_log_ess(sp_path, self.project_directory), ('pyscf', 'PySCF 2.13.1'))

    def test_a_gpu_job_states_the_pyscf_version_alone(self):
        """A job that ran on the GPU states the PySCF version alone, also from a file that states a gpu4pyscf
        version."""
        sp_path = self.write_job('sp_a1', self.current_output(device='gpu', gpu4pyscf_version='1.7.1'))
        self.assertEqual(_get_ess_versions({'sp': sp_path}, self.project_directory), {'sp': 'PySCF 2.13.1'})

    def test_each_conformer_states_the_native_log_of_its_optimization(self):
        """A PySCF conformer optimization names its pyscf.log, a Gaussian one and a conformer without a log none."""
        conf_path = self.write_job('conf_opt_0', self.current_output())
        spc = ARCSpecies(label='H2', smiles='[H][H]', xyz=self.xyz)
        spc.conformer_logs = [conf_path, os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out'), None]
        software, version, native_log = _get_conformer_ess(spc, 3, self.project_directory)
        self.assertEqual(software, ['pyscf', 'gaussian', None])
        self.assertEqual(version, ['PySCF 2.13.1', 'Gaussian 09, Revision D.01', None])
        self.assertEqual(native_log, [os.path.join('calcs', 'Species', 'H2', 'conf_opt_0', 'pyscf.log'), None, None])

    def test_an_output_written_before_the_provenance_fields_names_only_the_program(self):
        """A schema 2 file from before the version and log fields still names pyscf, and states no version or log."""
        sp_path = self.write_job('sp_a1', {'schema_version': 2, 'adapter': 'pyscf', 'success': True, 'error': None,
                                           'sp': -3081.0154087541546}, native_log=False)
        paths = {'sp': sp_path}
        self.assertEqual(_get_ess_software(paths, self.project_directory), {'sp': 'pyscf'})
        self.assertIsNone(_get_ess_versions(paths, self.project_directory))
        self.assertIsNone(_get_ess_native_logs(paths, self.project_directory))

    def test_a_missing_native_log_is_not_named(self):
        """A log_file that is not on disk, or is not a bare file name, gives no native log."""
        missing = self.write_job('sp_a1', self.current_output(), native_log=False)
        escaping = self.write_job('sp_a2', self.current_output(log_file='../sp_a1/pyscf.log'))
        self.assertIsNone(_get_ess_native_logs({'sp': missing, 'geo': escaping}, self.project_directory))

    def test_a_handoff_file_naming_no_program_stays_yaml(self):
        """An output.yml without an adapter key (ASE, TorchANI) is still identified as yaml."""
        sp_path = self.write_job('sp_a1', {'sp': -3081.0}, native_log=False)
        self.assertEqual(_get_ess_software({'sp': sp_path}, self.project_directory), {'sp': 'yaml'})

    def test_a_native_log_of_a_program_names_none(self):
        """A Gaussian log names no native log."""
        paths = {'geo': os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')}
        self.assertIsNone(_get_ess_native_logs(paths, '/dummy'))

    def test_the_species_record_states_the_pyscf_provenance(self):
        """A converged species whose jobs ran in PySCF exports pyscf, its version and its logs; a species that did
        not converge exports none of them."""
        spc = ARCSpecies(label='H2', smiles='[H][H]', xyz=self.xyz)
        opt_path = self.write_job('opt_a1', self.current_output())
        sp_path = self.write_job('sp_a2', self.current_output())
        output_dict = {'H2': {'convergence': True, 'paths': {'geo': opt_path, 'sp': sp_path, 'freq': ''},
                              'job_types': {'opt': True, 'sp': True}}}
        record = _spc_to_dict(spc, output_dict, self.project_directory)
        self.assertEqual(record['ess_software'], {'opt': 'pyscf', 'sp': 'pyscf'})
        self.assertEqual(record['ess_versions'], {'opt': 'PySCF 2.13.1', 'sp': 'PySCF 2.13.1'})
        self.assertEqual(record['ess_native_logs'],
                         {'opt': os.path.join('calcs', 'Species', 'H2', 'opt_a1', 'pyscf.log'),
                          'sp': os.path.join('calcs', 'Species', 'H2', 'sp_a2', 'pyscf.log')})
        self.assertEqual(record['sp_log'], os.path.join('calcs', 'Species', 'H2', 'sp_a2', 'output.yml'))
        output_dict['H2']['convergence'] = False
        record = _spc_to_dict(spc, output_dict, self.project_directory)
        self.assertIsNone(record['ess_software'])
        self.assertIsNone(record['ess_native_logs'])


class TestGetFreqHessianMethod(unittest.TestCase):
    """Tests for _get_freq_hessian_method."""

    orca_bare_freq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
    orca_anfreq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_example_freq.log')
    gaussian_wrapped_route_log = os.path.join(ARC_TESTING_PATH, 'composite',
                                              'TS_butylene_intra_H_migration.out')

    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.scratch, True)

    def deck(self, name: str, text: str) -> str:
        """Write ``text`` to ``name`` under the class scratch directory and return the name."""
        with open(os.path.join(self.scratch, name), 'w') as handle:
            handle.write(text)
        return name

    def gaussian(self, name: str, route: str, level) -> str | None:
        """Resolve the Hessian method of a Gaussian deck holding ``route``."""
        deck = self.deck(name, self.gaussian_deck_text(route))
        return _get_freq_hessian_method(deck, None, 'gaussian', level, None, self.scratch)

    @staticmethod
    def gaussian_deck_text(route: str) -> str:
        """Return a minimal Gaussian input deck carrying ``route``."""
        return f'%chk=check.chk\n{route}\n\ntitle\n\n0 1\nC 0.0 0.0 0.0\n'

    @staticmethod
    def gaussian_log_text(route: str) -> str:
        """Return a minimal Gaussian log whose echoed route section holds ``route``."""
        return ('  Gaussian 16:  ES64L-G16RevC.01\n'
                ' ' + '-' * 70 + '\n'
                f' {route}\n'
                ' ' + '-' * 70 + '\n'
                ' Normal termination of Gaussian 16.\n')

    def test_gaussian_bare_freq_with_a_dft_level_is_analytic(self):
        """The bare ``freq`` ARC writes plus a DFT functional resolves to analytic."""
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        route = '#P guess=read uwb97xd/def2tzvp freq IOp(7/33=1) scf=(tight, direct)'
        self.assertEqual(self.gaussian('dft.gjf', route, level), 'analytic')

    def test_gaussian_freq_numer_is_a_gradient_finite_difference(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        route = '#P uwb97xd/def2tzvp freq=(numer) scf=tight'
        self.assertEqual(self.gaussian('numer.gjf', route, level), 'finite_difference_gradient')

    def test_gaussian_freq_enonly_is_an_energy_finite_difference(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        route = '#P uwb97xd/def2tzvp freq=enonly'
        self.assertEqual(self.gaussian('enonly.gjf', route, level), 'finite_difference_energy')

    def test_gaussian_ccsd_t_has_no_analytic_gradients(self):
        """CCSD(T) has neither analytic second derivatives nor analytic gradients."""
        level = Level(method='ccsd(t)', basis='cc-pvtz', software='gaussian')
        route = '#P uccsd(t)/cc-pvtz freq IOp(7/33=1)'
        self.assertEqual(self.gaussian('ccsdt.gjf', route, level), 'finite_difference_energy')

    def test_gaussian_mp2_has_analytic_second_derivatives(self):
        level = Level(method='mp2', basis='cc-pvtz', software='gaussian')
        route = '#P ump2/cc-pvtz freq IOp(7/33=1)'
        self.assertEqual(self.gaussian('mp2.gjf', route, level), 'analytic')

    def test_gaussian_bare_mp4_means_mp4_sdtq(self):
        """``mp4`` alone is MP4(SDTQ), which has no analytic gradients."""
        level = Level(method='mp4', basis='cc-pvtz', software='gaussian')
        route = '#P mp4/cc-pvtz freq IOp(7/33=1)'
        self.assertEqual(self.gaussian('mp4.gjf', route, level), 'finite_difference_energy')

    def test_gaussian_mp4_sdq_has_analytic_gradients(self):
        level = Level(method='mp4(sdq)', basis='cc-pvtz', software='gaussian')
        route = '#P mp4(sdq)/cc-pvtz freq IOp(7/33=1)'
        self.assertEqual(self.gaussian('mp4sdq.gjf', route, level), 'finite_difference_gradient')

    def test_gaussian_cisd_is_not_cis(self):
        """CIS has analytic second derivatives; CISD only has analytic gradients."""
        cis_level = Level(method='cis', basis='cc-pvtz', software='gaussian')
        cisd_level = Level(method='cisd', basis='cc-pvtz', software='gaussian')
        self.assertEqual(self.gaussian('cis.gjf', '#P cis/cc-pvtz freq', cis_level), 'analytic')
        self.assertEqual(self.gaussian('cisd.gjf', '#P cisd/cc-pvtz freq', cisd_level),
                         'finite_difference_gradient')

    def test_gaussian_rohf_gets_numerical_frequencies(self):
        """Gaussian has analytic second derivatives for RHF/UHF but not for ROHF."""
        level = Level(method='rohf', basis='cc-pvtz', software='gaussian')
        route = '#P rohf/cc-pvtz freq IOp(7/33=1)'
        self.assertEqual(self.gaussian('rohf.gjf', route, level), 'finite_difference_gradient')

    def test_gaussian_uhf_is_analytic(self):
        level = Level(method='uhf', basis='cc-pvtz', software='gaussian')
        route = '#P uhf/cc-pvtz freq IOp(7/33=1)'
        self.assertEqual(self.gaussian('uhf.gjf', route, level), 'analytic')

    def test_gaussian_ro_correlated_methods_are_energies_only(self):
        level = Level(method='romp2', basis='cc-pvtz', software='gaussian')
        route = '#P romp2/cc-pvtz freq IOp(7/33=1)'
        self.assertEqual(self.gaussian('romp2.gjf', route, level), 'finite_difference_energy')

    def test_gaussian_ro_dft_is_undocumented(self):
        level = Level(method='rob3lyp', basis='def2tzvp', software='gaussian')
        route = '#P rob3lyp/def2tzvp freq IOp(7/33=1)'
        self.assertIsNone(self.gaussian('rob3lyp.gjf', route, level))

    def test_gaussian_unlisted_wavefunction_method_is_null(self):
        level = Level(method='nevpt2', basis='cc-pvtz', software='gaussian')
        route = '#P nevpt2/cc-pvtz freq IOp(7/33=1)'
        self.assertIsNone(self.gaussian('nevpt2.gjf', route, level))

    def test_gaussian_composite_level_is_null(self):
        """A composite method's internal frequency step is not ARC's request to describe."""
        level = Level(method='cbs-qb3', software='gaussian')
        route = '#P cbs-qb3 freq IOp(7/33=1)'
        self.assertIsNone(self.gaussian('composite.gjf', route, level))

    def test_gaussian_undocumented_double_hybrid_is_null(self):
        level = Level(method='dsdpbep86', basis='def2tzvp', software='gaussian')
        route = '#P dsdpbep86/def2tzvp freq IOp(7/33=1)'
        self.assertIsNone(self.gaussian('dsd.gjf', route, level))

    def test_gaussian_route_without_a_freq_keyword_is_null(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        route = '#P uwb97xd/def2tzvp opt=(calcfc,tight)'
        self.assertIsNone(self.gaussian('opt_only.gjf', route, level))

    def test_gaussian_freq_tolerates_whitespace_around_the_equals_sign(self):
        """Gaussian's route is free-format, so ``Freq = Numer`` is the same keyword."""
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        self.assertEqual(self.gaussian('ws_numer.gjf', '#P uwb97xd/def2tzvp Freq = Numer', level),
                         'finite_difference_gradient')
        self.assertEqual(self.gaussian('ws_enonly.gjf', '#P uwb97xd/def2tzvp Freq = EnOnly', level),
                         'finite_difference_energy')
        self.assertEqual(self.gaussian('ws_paren.gjf',
                                       '#P uwb97xd/def2tzvp Freq = (NoRaman, Numer)', level),
                         'finite_difference_gradient')

    def test_gaussian_freq_numerical_spelling_is_a_gradient_finite_difference(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        route = '#P uwb97xd/def2tzvp Freq=Numerical scf=tight'
        self.assertEqual(self.gaussian('numerical.gjf', route, level),
                         'finite_difference_gradient')

    def test_gaussian_freq_keyword_neighbours_are_not_mistaken_for_options(self):
        """A following keyword, a parenthesised ``scf`` and ``opt=calcnumerfc`` leave freq bare."""
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        for name, route in (('nb_scf.gjf', '#P uwb97xd/def2tzvp freq scf=(numer)'),
                            ('nb_calcnumerfc.gjf', '#P uwb97xd/def2tzvp opt=calcnumerfc freq'),
                            ('nb_iop.gjf', '#P uwb97xd/def2tzvp freq IOp(7/33=1)')):
            self.assertEqual(self.gaussian(name, route, level), 'analytic')

    def test_gaussian_freq_keyword_does_not_match_a_longer_word(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        for name, route in (('freqchk.gjf', '#P uwb97xd/def2tzvp freqchk'),
                            ('anharm.gjf', '#P uwb97xd/def2tzvp anharmonicfreq')):
            self.assertIsNone(self.gaussian(name, route, level))

    def test_gaussian_correlated_option_forms_are_null_not_analytic(self):
        """An MP4/MP5 spelling outside the tables is not a DFT functional."""
        for index, method in enumerate(('mp4(full)', 'MP4(SDTQ,Full)', 'mp4(sdq,full)',
                                        'mp5(full)', 'mp4(fc)', 'mp4(dq,full)', 'mp4(t)',
                                        'mp4sdq(full)')):
            level = Level(method=method, basis='cc-pvtz', software='gaussian')
            self.assertEqual(level.method_type, 'dft')
            self.assertIsNone(self.gaussian(f'correlated_{index}.gjf',
                                            f'#P {method}/cc-pvtz freq', level))

    def test_gaussian_dft_functionals_starting_like_a_correlated_method_stay_analytic(self):
        """A DFT functional whose name opens with a correlated-method prefix stays analytic."""
        for index, method in enumerate(('b3lyp', 'mpw3lyp', 'mpw2plyp', 'b2plyp', 'b2plypd',
                                        'mpw2plypd', 'b97d3', 'wb97xd')):
            level = Level(method=method, basis='def2tzvp', software='gaussian')
            self.assertEqual(level.method_type, 'dft')
            self.assertEqual(self.gaussian(f'dftlike_{index}.gjf',
                                           f'#P {method}/def2tzvp freq', level), 'analytic')

    def test_gaussian_correlated_guard_spares_dft_exchange_functionals(self):
        """``HFS``/``HFB``/``HF-3c`` are not Hartree-Fock spellings the guard may claim."""
        for method in ('hfs', 'hfb', 'hf3c', 'cam-b3lyp', 'b3lyp', 'mpw3lyp', 'mpw2plyp',
                       'b2plyp', 'wb97xd', 'mn15', 'm06-2x', 'hse06', 'bhandhlyp', 'cid'):
            self.assertIsNone(GAUSSIAN_CORRELATED_METHOD_REGEX.match(method))
        for method in ('mp4(full)', 'mp4sdq(full)', 'mp5(full)', 'ccsd(full)', 'cisd(full)',
                       'qcisd(full)', 'casscf(8,8)', 'bd(tq)', 'hf'):
            self.assertIsNotNone(GAUSSIAN_CORRELATED_METHOD_REGEX.match(method))

    def test_gaussian_double_hybrid_exclusion_matches_a_substring(self):
        """Spelling variants of the excluded double hybrids are excluded too."""
        for index, method in enumerate(('revdsdpbep86', 'dsd-blyp', 'pwpb95', 'b2gpplyp',
                                        'wb97x-2', 'pbe-qidh')):
            level = Level(method=method, basis='def2tzvp', software='gaussian')
            self.assertIsNone(self.gaussian(f'dh_{index}.gjf',
                                            f'#P {method}/def2tzvp freq', level))

    def test_gaussian_freq_option_list_forms_agree_on_the_hessian_method(self):
        """Every spelling of the Freq option list that names Numer or EnOnly states it, in any option order."""
        level = Level(method='b3lyp', basis='def2tzvp', software='gaussian')
        cases = (('freq=numer', 'finite_difference_gradient'),
                 ('freq=numerical', 'finite_difference_gradient'),
                 ('freq(numer)', 'finite_difference_gradient'),
                 ('freq=(numer)', 'finite_difference_gradient'),
                 ('freq=(noraman,numer)', 'finite_difference_gradient'),
                 ('freq=(noraman, numer)', 'finite_difference_gradient'),
                 ('freq=(numer,noraman)', 'finite_difference_gradient'),
                 ('freq=noraman,numer', 'finite_difference_gradient'),
                 ('freq=numer,noraman', 'finite_difference_gradient'),
                 ('FREQ=NoRaman,NUMER', 'finite_difference_gradient'),
                 ('Frequency=(NoRaman,Numer)', 'finite_difference_gradient'),
                 ('freq (numer)', 'finite_difference_gradient'),
                 ('freq = numer', 'finite_difference_gradient'),
                 ('freq=noraman,enonly', 'finite_difference_energy'),
                 ('freq=(noraman,enonly)', 'finite_difference_energy'),
                 ('freq=enonly', 'finite_difference_energy'),
                 ('freq=(noraman,doublenumer)', 'finite_difference_energy'),
                 ('freq=analytic', 'analytic'),
                 ('freq=(analytic,noraman)', 'analytic'),
                 ('freq=noraman', 'analytic'),
                 ('freq=(noraman)', 'analytic'))
        for index, (freq, expected) in enumerate(cases):
            self.assertEqual(self.gaussian(f'optlist_{index}.gjf', f'#P b3lyp/def2tzvp {freq}', level), expected,
                             msg=freq)

    def test_gaussian_unparenthesised_freq_list_stops_at_whitespace(self):
        """The option list ends at the first whitespace, so a later keyword's Numer is not a Freq option."""
        level = Level(method='b3lyp', basis='def2tzvp', software='gaussian')
        self.assertEqual(self.gaussian('stop_ws.gjf', '#P b3lyp/def2tzvp freq=noraman scf=(numer)', level), 'analytic')
        self.assertEqual(self.gaussian('stop_ws2.gjf', '#P b3lyp/def2tzvp freq=noraman,numer scf=xqc', level),
                         'finite_difference_gradient')
        self.assertEqual(self.gaussian('stop_paren.gjf', '#P b3lyp/def2tzvp freq=(noraman) opt=(numer)', level),
                         'analytic')

    def test_gaussian_double_hybrid_table(self):
        """G16 documents analytic frequencies for the B2PLYP and mPW2PLYP families; the rest is null."""
        expected = {'b2plyp': 'analytic', 'b2plypd': 'analytic', 'mpw2plyp': 'analytic', 'mpw2plypd': 'analytic',
                    'b2plypd3': None, 'mpw2plypd3': None, 'dsdpbep86': None, 'pbe0dh': None, 'pbeqidh': None,
                    'b2gpplyp': None}
        for index, (method, value) in enumerate(expected.items()):
            level = Level(method=method, basis='def2tzvp', software='gaussian')
            self.assertEqual(self.gaussian(f'dhtable_{index}.gjf', f'#P {method}/def2tzvp freq', level), value,
                             msg=method)

    def test_orca_directive_past_line_5000_of_a_deck_is_read(self):
        """A directive anywhere in a deck is seen, as it is by TCKDB's detector."""
        level = Level(method='b3lyp', basis='def2svp', software='orca')
        deck = self.deck('orca_late.inp', '# filler\n' * 6000 + '! b3lyp def2-svp NumFreq\n')
        self.assertEqual(_get_freq_hessian_method(deck, None, 'orca', level, None, self.scratch),
                         'finite_difference_gradient')

    def test_gaussian_deck_wins_over_the_log(self):
        """The deck is ARC's request; the log only echoes it."""
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        deck = self.deck('precedence.gjf',
                         self.gaussian_deck_text('#P uwb97xd/def2tzvp freq'))
        log = self.deck('precedence.log',
                        self.gaussian_log_text('#P uwb97xd/def2tzvp freq=numer'))
        self.assertEqual(_get_freq_hessian_method(deck, log, 'gaussian', level, None, self.scratch),
                         'analytic')

    def test_gaussian_log_only_resolves_from_the_logs_route(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        log = self.deck('log_only.log', self.gaussian_log_text('#P uwb97xd/def2tzvp freq=numer'))
        self.assertEqual(_get_freq_hessian_method(None, log, 'gaussian', level, None, self.scratch),
                         'finite_difference_gradient')

    def test_gaussian_absent_deck_falls_back_to_the_log(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        log = self.deck('fallback.log', self.gaussian_log_text('#P uwb97xd/def2tzvp freq=enonly'))
        self.assertEqual(_get_freq_hessian_method('no_such_deck.gjf', log, 'gaussian',
                                                  level, None, self.scratch),
                         'finite_difference_energy')

    def test_gaussian_empty_deck_is_null(self):
        """A deck holding no route yields no value, even though the file is on disk."""
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        deck = self.deck('empty.gjf', '')
        self.assertIsNone(_get_freq_hessian_method(deck, None, 'gaussian', level,
                                                   None, self.scratch))

    def test_gaussian_wrapped_log_route_is_rejoined(self):
        """A real log wraps the route mid-token; the halves rejoin without a space."""
        route = _gaussian_route_text(self.gaussian_wrapped_route_log)
        self.assertIn('integral=(grid=ultrafine', route)
        level = Level(method='b3lyp', basis='cbsb7', software='gaussian')
        self.assertEqual(_get_freq_hessian_method(None, self.gaussian_wrapped_route_log,
                                                  'gaussian', level, None, self.scratch),
                         'analytic')

    def test_orca_numfreq_deck_is_a_gradient_finite_difference(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='orca')
        deck = self.deck('numfreq.in', '! wb97x-d3 def2-tzvp tightscf NumFreq\n* xyz 0 1\n*\n')
        self.assertEqual(_get_freq_hessian_method(deck, None, 'orca', level, None, self.scratch),
                         'finite_difference_gradient')

    def test_orca_numfreq_over_numgrad_is_an_energy_finite_difference(self):
        """Differentiating a numerical gradient makes the Hessian an energy difference."""
        level = Level(method='wb97xd', basis='def2tzvp', software='orca')
        deck = self.deck('numfreq_numgrad.in', '! wb97x-d3 def2-tzvp NumFreq NumGrad\n')
        self.assertEqual(_get_freq_hessian_method(deck, None, 'orca', level, None, self.scratch),
                         'finite_difference_energy')

    def test_orca_anfreq_deck_is_analytic(self):
        level = Level(method='b3lyp', basis='def2tzvp', software='orca')
        deck = self.deck('anfreq.in', '! RKS B3LYP def2-tzvp TightSCF AnFreq\n')
        self.assertEqual(_get_freq_hessian_method(deck, None, 'orca', level, None, self.scratch),
                         'analytic')

    def test_orca_bare_freq_log_with_a_dft_level_is_analytic(self):
        """A real Orca log whose echoed keyword line is a bare ``!Freq`` (Freq aliases AnFreq)."""
        level = Level(method='wb97xd3', basis='def2tzvp', software='orca')
        self.assertEqual(_get_freq_hessian_method(None, self.orca_bare_freq_log, 'orca',
                                                  level, None, self.scratch),
                         'analytic')

    def test_orca_anfreq_log_is_analytic(self):
        """A real Orca log whose echoed keyword line carries ``AnFreq``."""
        level = Level(method='b3lyp', basis='svp', software='orca')
        self.assertEqual(_get_freq_hessian_method(None, self.orca_anfreq_log, 'orca',
                                                  level, None, self.scratch),
                         'analytic')

    def test_orca_marker_fallback_is_null_without_the_marker(self):
        """No keyword line and no analytic-Hessian header leaves nothing to state."""
        log = self.deck('orca_no_marker.log',
                        '                       ORCA property calculations\n'
                        '  Total Energy       :         -76.12345678 Eh\n'
                        '  ****ORCA TERMINATED NORMALLY****\n')
        level = Level(method='b3lyp', basis='svp', software='orca')
        self.assertIsNone(_get_freq_hessian_method(None, log, 'orca', level, None, self.scratch))

    def test_orca_route_scan_stops_at_the_end_of_the_echoed_input(self):
        """Keyword-looking lines after ``****END OF INPUT****`` are not part of the route."""
        log = self.deck('orca_end_of_input.log',
                        '| 1> ! RKS B3LYP def2-tzvp AnFreq\n'
                        '| 2>                          ****END OF INPUT****\n'
                        '! NumFreq NumGrad\n')
        abs_log = os.path.join(self.scratch, log)
        self.assertEqual(_orca_route_text(abs_log), 'rks b3lyp def2-tzvp anfreq')
        level = Level(method='b3lyp', basis='def2tzvp', software='orca')
        self.assertEqual(_get_freq_hessian_method(None, log, 'orca', level, None, self.scratch),
                         'analytic')

    def test_orca_bare_freq_with_mp2_is_null(self):
        """Orca deprecated the analytic MP2 Hessian and documents no fallback."""
        level = Level(method='mp2', basis='def2tzvp', software='orca')
        self.assertIsNone(_get_freq_hessian_method(None, self.orca_bare_freq_log, 'orca',
                                                   level, None, self.scratch))

    def test_orca_bare_freq_with_ri_jk_is_null(self):
        level = Level(method='b3lyp', basis='def2tzvp', software='orca')
        deck = self.deck('rijk.in', '! B3LYP def2-tzvp RI-JK def2/JK Freq\n')
        self.assertIsNone(_get_freq_hessian_method(deck, None, 'orca', level, None, self.scratch))

    def test_orca_bare_freq_with_a_double_hybrid_is_null(self):
        level = Level(method='b2plyp', basis='def2tzvp', software='orca')
        deck = self.deck('b2plyp.in', '! B2PLYP def2-tzvp Freq\n')
        self.assertIsNone(_get_freq_hessian_method(deck, None, 'orca', level, None, self.scratch))

    def orca_freq(self, name: str, keywords: str, method: str, version: str | None,
                  extra_log_text: str = '', force_dft: bool = False, input_text: str = '') -> str | None:
        """Resolve the Hessian method of an Orca freq log with ``keywords`` echoed and a ``version`` banner."""
        banner = '                                 * O   R   C   A *\n'
        if version and version != 'unknown':
            banner += f'                         Program Version {version} -  RELEASE  -\n'
        log = self.deck(name, banner + f'| 1> ! {keywords}\n{input_text}| 2> *xyz 0 1\n| 3> *\n'
                                       '| 4>                          ****END OF INPUT****\n' + extra_log_text)
        level = Level(method=method, basis='def2tzvp', software='orca')
        if force_dft:
            level.method_type = 'dft'
        return _get_freq_hessian_method(None, log, 'orca', level, None, self.scratch)

    def test_orca_meta_gga_below_version_5_is_not_analytic(self):
        """ORCA 5.0 foreword: "Meta-GGA analytic Hessians are now available", so ORCA 4 has none."""
        for index, method in enumerate(('m06-2x', 'm062x', 'm06', 'tpss', 'tpssh', 'revtpss', 'scan', 'r2scan',
                                        'b97m', 'wb97m-d3bj', 'bmk', 'pw6b95', 'mpwb1k', 'm05-2x')):
            self.assertIsNone(self.orca_freq(f'meta_v4_{index}.log', f'{method} def2-tzvp Freq', method, '4.2.1'))

    def test_orca_meta_gga_from_version_5_is_analytic(self):
        for index, (method, version) in enumerate((('m06-2x', '5.0.4'), ('m062x', '5.0.0'), ('tpss', '5.0.4'),
                                                   ('r2scan', '6.0.1'), ('wb97m-d3bj', '6.0.0'))):
            self.assertEqual(self.orca_freq(f'meta_v5_{index}.log', f'{method} def2-tzvp Freq', method, version),
                             'analytic')

    def test_orca_meta_gga_with_an_unknown_version_is_null(self):
        """No banner, an unparsable banner and a deck without any log all leave the version unknown."""
        self.assertIsNone(self.orca_freq('meta_nobanner.log', 'm06-2x def2-tzvp Freq', 'm06-2x', None))
        self.assertIsNone(self.orca_freq('meta_oddbanner.log', 'm06-2x def2-tzvp Freq', 'm06-2x', 'unknown'))
        level = Level(method='m06-2x', basis='def2tzvp', software='orca')
        deck = self.deck('meta_deck_only.in', '! M06-2X def2-tzvp Freq\n')
        self.assertIsNone(_get_freq_hessian_method(deck, None, 'orca', level, None, self.scratch))

    def test_orca_meta_gga_with_numfreq_stays_a_gradient_finite_difference(self):
        self.assertEqual(self.orca_freq('meta_numfreq.log', 'm06-2x def2-tzvp NumFreq', 'm06-2x', '4.2.1'),
                         'finite_difference_gradient')

    def test_orca_functional_names_are_matched_whole_not_by_substring(self):
        """A GGA or hybrid whose name resembles a meta-GGA name stays analytic on ORCA 4."""
        for index, method in enumerate(('b3lyp', 'pbe0', 'b97-d3bj', 'bp86')):
            self.assertEqual(self.orca_freq(f'gga_{index}.log', f'{method} def2-tzvp Freq', method, '4.2.1'),
                             'analytic')

    def test_orca_vv10_functionals_are_never_analytic(self):
        """ORCA 5.0.4 section 9.4.2.10: NL second derivatives, needed by analytic Hessians, are not possible."""
        for method in ('wb97m-v', 'wb97x-v', 'b97m-v'):
            for version in ('4.2.1', '5.0.4', '6.1.0', None):
                self.assertIsNone(self.orca_freq(f'vv10_{method}_{version}.log', f'{method} def2-tzvp Freq',
                                                 method, version))

    def test_orca_nl_keyword_and_method_suffix_are_not_analytic(self):
        self.assertIsNone(self.orca_freq('nl_kw.log', 'b3lyp NL def2-tzvp Freq', 'b3lyp', '5.0.4'))
        self.assertIsNone(self.orca_freq('scnl_kw.log', 'b3lyp SCNL def2-tzvp Freq', 'b3lyp', '5.0.4'))
        self.assertIsNone(self.orca_freq('nl_suffix.log', 'b3lyp-nl def2-tzvp Freq', 'b3lyp-nl', '5.0.4'))
        self.assertIsNone(self.orca_freq('scnl_suffix.log', 'b3lyp-scnl def2-tzvp Freq', 'b3lyp-scnl', '5.0.4'))

    def test_orca_vv10_with_numfreq_is_a_gradient_finite_difference(self):
        """The VV10 gradient is analytic (ORCA 5.0.4 section 9.4.2.10), so NumFreq differences gradients."""
        self.assertEqual(self.orca_freq('vv10_numfreq.log', 'wb97m-v def2-tzvp NumFreq', 'wb97m-v', '5.0.4'),
                         'finite_difference_gradient')

    def test_orca_overlaps_take_the_more_conservative_row(self):
        """A double hybrid or VV10 level is null on ORCA 5, where a plain meta-GGA is analytic."""
        for index, method in enumerate(('b2plyp-d3bj', 'b2gp-plyp', 'pwpb95', 'dsd-blyp', 'wb97m-v')):
            self.assertIsNone(self.orca_freq(f'overlap_{index}.log', f'{method} def2-tzvp Freq', method, '5.0.4'))

    def test_orca_before_version_5_only_listed_functionals_are_analytic(self):
        """ORCA 4.2.1 and an unreadable version: LDA, GGA and global-hybrid-GGA names only."""
        for version in ('4.2.1', None):
            for method in ('b3lyp', 'pbe0', 'bp86', 'pbe', 'blyp', 'b97-d3bj', 'x3lyp', 'bhandhlyp', 'b3pw91', 'hf'):
                self.assertEqual(self.orca_freq(f'wl_{method}_{version}.log', f'{method} def2-tzvp Freq', method,
                                                version), 'analytic', msg=f'{method} {version}')
            for method in ('wb97', 'wb97x', 'wb97x-d3', 'wb97x-d3bj', 'cam-b3lyp', 'lc-blyp', 'b97-3c', 'pbeh-3c'):
                self.assertEqual(self.orca_freq(f'rs_{method}_{version}.log', f'{method} def2-tzvp Freq', method,
                                                version), 'analytic', msg=f'{method} {version}')
            for method in ('m08-hx', 'r2scan-3c', 'wb97m-d4rev', 'wb97m-d3bj', 'wb97x-v', 'wb97m-v', 'hf-3c'):
                self.assertIsNone(self.orca_freq(f'nwl_{method}_{version}.log', f'{method} def2-tzvp Freq', method,
                                                 version, force_dft=True), msg=f'{method} {version}')

    def test_orca_from_version_5_a_dft_functional_outside_the_list_is_analytic(self):
        self.assertEqual(self.orca_freq('v5_wb97xd3.log', 'wb97x-d3 def2-tzvp Freq', 'wb97x-d3', '5.0.4'), 'analytic')

    def test_orca_double_hybrids_are_null_on_every_version(self):
        for index, method in enumerate(('pr2scan50', 'pr2scan69', 'kpr2scan50', 'wpr2scan50', 'wb97m(2)', 'wb97x-2',
                                        'r2scan0-2', 'r2scan0-dh', 'b2nc-plyp', 'revdod-pbep86-d4/2021',
                                        'rsx-0dh', 'wb88pp86', 'wpbepp86', 'b2gp-plyp')):
            self.assertIsNone(self.orca_freq(f'dh_{index}.log', f'{method} def2-tzvp Freq', method, '6.0.1',
                                             force_dft=True), msg=method)

    def test_orca_double_hybrid_markers_cover_the_manual_tables(self):
        """Every keyword of ORCA 6.1 Tables 3.8 and 3.9 is recognised, dashes and parentheses included."""
        for method in ('dsd-blyp', 'dsd-blyp/2013', 'dsd-pbep86', 'dsd-pbeb95', 'b2plyp', 'mpw2plyp', 'b2gp-plyp',
                       'b2k-plyp', 'b2t-plyp', 'b2nc-plyp', 'pwpb95', 'pbe-qidh', 'pbe0-dh', 'revdsd-pbep86/2021',
                       'revdsd-pbep86-d4/2021', 'revdod-pbep86/2021', 'revdod-pbep86-d4/2021', 'r2scan-cidh',
                       'r2scan-qidh', 'r2scan0-2', 'r2scan0-dh', 'pr2scan50', 'pr2scan69', 'kpr2scan50',
                       'scs/sos-b2plyp21', 'scs-pbe-qidh', 'sos-b2gp-plyp21', 'wb97m(2)', 'wb97x-2', 'wpr2scan50',
                       'rsx-qidh', 'rsx-0dh', 'wb2plyp', 'wb2gp-plyp', 'wb88pp86', 'wpbepp86', 'scs-wb88pp86'):
            self.assertTrue(_orca_is_double_hybrid(method), msg=method)
        for method in ('b3lyp', 'm06-2x', 'wb97x-d3', 'wb97m-v', 'r2scan0', 'r2scan50', 'tpss', 'def2-tzvp'):
            self.assertFalse(_orca_is_double_hybrid(method), msg=method)

    def test_orca_numerical_header_of_the_final_step_gives_a_finite_difference(self):
        header = '                           ORCA NUMERICAL FREQUENCIES\n'
        warning = 'WARNING: Numerical Frequencies Analysis needs Gradient calculation\n' \
                  '  ===> : Will do Numerical Gradient calculation !!!\n'
        self.assertEqual(self.orca_freq('hdr.log', 'b3lyp def2-tzvp Freq', 'b3lyp', '5.0.4', extra_log_text=header),
                         'finite_difference_gradient')
        self.assertEqual(self.orca_freq('hdr_warn.log', 'rhf ccsd(t) cc-pvtz Freq', 'ccsd(t)', '5.0.4',
                                        extra_log_text=warning + header), 'finite_difference_energy')
        self.assertEqual(self.orca_freq('hdr_numgrad.log', 'b3lyp def2-tzvp NumFreq NumGrad', 'b3lyp', '5.0.4',
                                        extra_log_text=header), 'finite_difference_energy')
        self.assertEqual(self.orca_freq('nohdr.log', 'b3lyp def2-tzvp Freq', 'b3lyp', '5.0.4'), 'analytic')

    def test_orca_numfreq_with_the_numerical_gradient_warning_is_an_energy_difference(self):
        """ORCA 5 CCSD(T) NumFreq: Orca differences energies, not gradients, and says so."""
        warning = 'WARNING: Numerical Frequencies Analysis needs Gradient calculation\n' \
                  '  ===> : Will do Numerical Gradient calculation !!!\n'
        self.assertEqual(self.orca_freq('cc_numfreq.log', 'rhf ccsd(t) cc-pvtz NumFreq', 'ccsd(t)', '5.0.4',
                                        extra_log_text=warning), 'finite_difference_energy')
        self.assertEqual(self.orca_freq('cc_numfreq_nowarn.log', 'rhf ccsd(t) cc-pvtz NumFreq', 'ccsd(t)', '5.0.4'),
                         'finite_difference_gradient')

    def test_orca_numerical_header_of_an_initial_hessian_is_not_the_final_step(self):
        """A header followed by optimisation cycles belongs to the optimisation's initial Hessian."""
        header = '                           ORCA NUMERICAL FREQUENCIES\n'
        cycle = '                       * GEOMETRY OPTIMIZATION CYCLE   2 *\n'
        self.assertEqual(self.orca_freq('init.log', 'b3lyp def2-tzvp Opt Freq', 'b3lyp', '5.0.4',
                                        extra_log_text=header + cycle), 'analytic')
        self.assertEqual(self.orca_freq('init_final.log', 'b3lyp def2-tzvp Opt NumFreq', 'b3lyp', '5.0.4',
                                        extra_log_text=header + cycle + header), 'finite_difference_gradient')
        self.assertIsNone(self.orca_freq('init_irc.log', 'b3lyp def2-tzvp IRC Freq', 'b3lyp', '5.0.4',
                                         extra_log_text=header + cycle))

    def test_orca_log_evidence_of_a_real_optimisation_log(self):
        """cc.txt: an Opt with numerical initial Hessians; every header is followed by optimisation cycles."""
        evidence = _orca_log_evidence(os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'orca', 'cc.txt'))
        self.assertTrue(evidence['numerical_header'])
        self.assertFalse(evidence['final_numerical_header'])
        self.assertFalse(evidence['gradient_warning'])
        self.assertTrue(evidence['complete'])

    def test_orca_wr2scan_is_null_on_every_version(self):
        """ORCA 6.0 changelog: second derivatives of X_WR2SCAN switch to numerical ones."""
        for version in ('4.2.1', '5.0.4', '6.0.1', None):
            self.assertIsNone(self.orca_freq(f'wr2scan_{version}.log', 'wr2scan def2-tzvp Freq', 'wr2scan',
                                             version), msg=str(version))

    def test_orca_5_0_4_zora_and_dkh2_logs_are_analytic(self):
        """Real ORCA 5.0.4 water PBE0/def2-SVP runs, ``! Freq ZORA`` and ``! Freq DKH2``."""
        level = Level(method='pbe0', basis='def2svp', software='orca')
        for name in ('orca_5.0.4_zora_freq_h2o.out', 'orca_5.0.4_dkh2_freq_h2o.out'):
            path = os.path.join(ARC_TESTING_PATH, 'freq', name)
            evidence = _orca_log_evidence(path)
            self.assertTrue(evidence['analytic_header'], msg=name)
            self.assertFalse(evidence['numerical_header'], msg=name)
            self.assertTrue(any(line.startswith('! Freq') for line in _orca_input_lines(path)), msg=name)
            self.assertEqual(_get_freq_hessian_method(None, path, 'orca', level, None, self.scratch), 'analytic',
                             msg=name)

    def test_orca_relativistic_keywords_depend_on_the_version(self):
        """ORCA 6.1 section 2.12.2.1: ZORA and DKH Hessians exist from ORCA 6 with the one-center approximation."""
        def resolve(name, keywords, version, input_text=''):
            return self.orca_freq(name, f'b3lyp {keywords} def2-tzvp Freq', 'b3lyp', version, input_text=input_text)
        for index, keyword in enumerate(('zora', 'dkh', 'dkh1', 'dkh2', 'zora rel1c')):
            self.assertEqual(resolve(f'rel6_{index}.log', keyword, '6.0.1'), 'analytic', msg=keyword)
            self.assertEqual(resolve(f'rel5_{index}.log', keyword, '5.0.4'), 'analytic', msg=keyword)
            for version in ('4.2.1', None):
                self.assertIsNone(resolve(f'rel_old_{index}_{version}.log', keyword, version), msg=keyword)
        self.assertIsNone(resolve('rel_full.log', 'zora relfull', '6.0.1'))
        self.assertIsNone(resolve('rel_oc_false.log', 'zora', '6.0.1', input_text='| 2> %rel OneCenter false end\n'))
        self.assertEqual(resolve('rel_oc_true.log', 'zora', '6.0.1', input_text='| 2> %rel OneCenter true end\n'),
                         'analytic')
        for index, keyword in enumerate(('x2c', 'dlu-x2c', 'x2c reldlu', 'iora', 'rel1c')):
            self.assertIsNone(resolve(f'rel_unres_{index}.log', keyword, '6.1.0'), msg=keyword)

    def test_orca_header_only_log_is_analytic_without_numerical_evidence(self):
        """A log with no keyword line: ORCA SCF HESSIAN, no numerical header and no X2C gives analytic."""
        with open(self.orca_anfreq_log, 'r', errors='ignore') as handle:
            lines = handle.readlines()
        tail = [line for line in lines if not line.strip().startswith('!')]
        marker_index = next(i for i, line in enumerate(tail) if 'ORCA SCF HESSIAN' in line)
        text = ''.join(tail[marker_index - 5:])
        level = Level(method='b3lyp', basis='svp', software='orca')
        log = self.deck('tail_only.log', text)
        self.assertEqual(_get_freq_hessian_method(None, log, 'orca', level, None, self.scratch), 'analytic')
        log = self.deck('tail_numerical.log', text + '                           ORCA NUMERICAL FREQUENCIES\n')
        self.assertEqual(_get_freq_hessian_method(None, log, 'orca', level, None, self.scratch),
                         'finite_difference_gradient')
        log = self.deck('tail_x2c_echo.log',
                        '| 1> %rel method x2c end\n| 2>                          ****END OF INPUT****\n' + text)
        self.assertIsNone(_get_freq_hessian_method(None, log, 'orca', level, None, self.scratch))

    def test_orca_6_banner_credit_to_x2c_is_not_an_x2c_input(self):
        """Every ORCA 6 banner credits "X2C"; only the echoed input decides whether X2C was requested."""
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'orca6_example.out')
        with open(path, 'r', errors='ignore') as handle:
            banner = ''.join(handle.readlines()[:188])
        self.assertIn('X2C', banner)
        level = Level(method='b3lyp', basis='svp', software='orca')
        hessian = '                               ORCA SCF HESSIAN\n  Hessian of the Kohn-Sham DFT energy:\n'
        log = self.deck('orca6_banner_only.log', banner + hessian)
        self.assertEqual(_get_freq_hessian_method(None, log, 'orca', level, None, self.scratch), 'analytic')
        for line in _orca_input_lines(path):
            self.assertNotIn('Stoychev', line)

    def test_orca_relativistic_hamiltonian_set_in_a_block_is_read(self):
        def resolve(name, input_text, version):
            return self.orca_freq(name, 'b3lyp def2-tzvp Freq', 'b3lyp', version, input_text=input_text)
        one_line = '| 2> %rel method zora end\n'
        multi_line = '| 2> %rel\n| 3>   method zora\n| 4> end\n'
        method_block = '| 2> %method Relativistic ZORA end\n'
        method_block_multi = '| 2> %method\n| 3>   Relativistic dkh2\n| 4> end\n'
        for index, text in enumerate((one_line, multi_line, method_block, method_block_multi)):
            self.assertIsNone(resolve(f'blk_old_{index}.log', text, '4.2.1'), msg=text)
            self.assertEqual(resolve(f'blk_new_{index}.log', text, '5.0.4'), 'analytic', msg=text)
        self.assertIsNone(resolve('blk_x2c.log', '| 2> %rel method X2C end\n', '6.0.1'))
        self.assertIsNone(resolve('blk_x2c_method.log', '| 2> %method Relativistic X2C end\n', '6.0.1'))
        self.assertEqual(resolve('blk_other.log', '| 2> %scf maxiter 100 end\n', '4.2.1'), 'analytic')

    def test_orca_incomplete_scan_gives_null_before_the_final_header_is_used(self):
        """A log longer than the scan limit cannot show whether a header is the final one."""
        header = '                           ORCA NUMERICAL FREQUENCIES\n'
        padding = '  padding\n' * 3
        cycle = '                       * GEOMETRY OPTIMIZATION CYCLE   2 *\n'
        level = Level(method='b3lyp', basis='svp', software='orca')
        with patch('arc.output.ORCA_LOG_EVIDENCE_SCAN_LINE_LIMIT', 8):
            self.assertIsNone(self.orca_freq('cap_route.log', 'b3lyp def2-tzvp Freq', 'b3lyp', '5.0.4',
                                             extra_log_text=header + padding + cycle))
            log = self.deck('cap_noroute.log', header + padding * 3 + cycle)
            self.assertIsNone(_get_freq_hessian_method(None, log, 'orca', level, None, self.scratch))
        self.assertEqual(self.orca_freq('nocap_route.log', 'b3lyp def2-tzvp Freq', 'b3lyp', '5.0.4',
                                        extra_log_text=header + padding + cycle), 'analytic')

    def test_orca_job_level_wins_over_the_run_level(self):
        """An adaptive freq level of B2PLYP on the job overrides the run-level B3LYP."""
        run_level = Level(method='b3lyp', basis='def2tzvp', software='orca')
        entry = {'levels': {'freq': {'method': 'b2plyp', 'basis': 'def2tzvp'}}}
        job_level = _freq_job_level(entry, run_level)
        self.assertEqual(job_level.method, 'b2plyp')
        self.assertIs(_freq_job_level({}, run_level), run_level)
        self.assertIs(_freq_job_level({'levels': {'freq': None}}, run_level), run_level)
        banner = '                                 * O   R   C   A *\n' \
                 '                         Program Version 5.0.4 -  RELEASE  -\n'
        for name, keywords in (('job_nokw.log', 'def2-tzvp Freq'), ('job_b2plyp.log', 'b2plyp def2-tzvp Freq')):
            log = self.deck(name, banner + f'| 1> ! {keywords}\n| 2>                          ****END OF INPUT****\n')
            self.assertIsNone(_get_freq_hessian_method(None, log, 'orca', job_level, None, self.scratch))
        log = self.deck('job_nokw_run.log', banner + '| 1> ! def2-tzvp Freq\n'
                                                  '| 2>                          ****END OF INPUT****\n')
        self.assertEqual(_get_freq_hessian_method(None, log, 'orca', run_level, None, self.scratch), 'analytic')
        log = self.deck('job_kw_b2plyp.log', banner + '| 1> ! b2plyp def2-tzvp Freq\n'
                                                   '| 2>                          ****END OF INPUT****\n')
        self.assertIsNone(_get_freq_hessian_method(None, log, 'orca', run_level, None, self.scratch))

    def test_orca_unresolved_relativistic_keywords_are_null(self):
        for keyword in ('iora', 'x2c'):
            self.assertIsNone(self.orca_freq(f'rel_{keyword}.log', f'b3lyp {keyword} def2-tzvp Freq', 'b3lyp', '5.0.4'),
                              msg=keyword)
        for keyword in ('zora', 'dkh', 'dkh2'):
            self.assertIsNone(self.orca_freq(f'rel_{keyword}.log', f'b3lyp {keyword} def2-tzvp Freq', 'b3lyp', '4.2.1'),
                              msg=keyword)
        self.assertEqual(self.orca_freq('rel_none.log', 'b3lyp def2-tzvp Freq', 'b3lyp', '5.0.4'), 'analytic')

    def test_orca_vv10_with_numfreq_before_version_5_is_null(self):
        """ORCA 5.0 foreword: "The VV10 analytic gradient is now available"."""
        for version in ('4.2.1', None):
            self.assertIsNone(self.orca_freq(f'vv10_nf_{version}.log', 'wb97m-v def2-tzvp NumFreq', 'wb97m-v', version))
            self.assertIsNone(self.orca_freq(f'nl_nf_{version}.log', 'b3lyp NL def2-tzvp NumFreq', 'b3lyp', version))

    def test_orca_meta_gga_with_the_nl_keyword_is_null_on_version_5(self):
        self.assertIsNone(self.orca_freq('r2scan_nl.log', 'r2scan NL def2-tzvp Freq', 'r2scan', '5.0.4'))
        self.assertIsNone(self.orca_freq('r2scan_scnl.log', 'r2scan SCNL def2-tzvp Freq', 'r2scan', '6.0.1'))

    def test_pyscf_closed_shell_is_analytic(self):
        """pyscf_script builds an analytic RKS Hessian for multiplicity 1."""
        level = Level(method='wb97m-v', basis='def2tzvp', software='pyscf')
        spc = ARCSpecies(label='CH4', smiles='C')
        deck = self.deck('pyscf_singlet.yml', 'job_type: freq\n')
        self.assertEqual(_get_freq_hessian_method(deck, None, 'pyscf', level, spc, self.scratch),
                         'analytic')

    def test_pyscf_open_shell_is_a_gradient_finite_difference(self):
        """pyscf_script differentiates analytic gradients for any multiplicity above 1."""
        level = Level(method='wb97m-v', basis='def2tzvp', software='pyscf')
        spc = ARCSpecies(label='CH3', smiles='[CH3]')
        deck = self.deck('pyscf_doublet.yml', 'job_type: freq\n')
        self.assertEqual(_get_freq_hessian_method(deck, None, 'pyscf', level, spc, self.scratch),
                         'finite_difference_gradient')

    def test_pyscf_unusable_multiplicity_is_null(self):
        """A multiplicity that is not an integer value yields no Hessian method."""
        level = Level(method='wb97m-v', basis='def2tzvp', software='pyscf')
        deck = self.deck('pyscf_bad_mult.yml', 'job_type: freq\n')
        for value in ('doublet', None, [2]):
            spc = MagicMock(multiplicity=value)
            self.assertIsNone(_get_freq_hessian_method(deck, None, 'pyscf', level,
                                                       spc, self.scratch))

    def test_unknown_ess_is_null(self):
        level = Level(method='ccsd(t)', basis='cc-pvtz', software='molpro')
        deck = self.deck('molpro.in', '#P ccsd(t)/cc-pvtz freq\n')
        self.assertIsNone(_get_freq_hessian_method(deck, None, 'molpro', level, None, self.scratch))

    def test_no_software_is_null(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        deck = self.deck('no_software.gjf', '#P uwb97xd/def2tzvp freq\n')
        self.assertIsNone(_get_freq_hessian_method(deck, None, None, level, None, self.scratch))

    def test_missing_deck_and_log_is_null(self):
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        self.assertIsNone(_get_freq_hessian_method('nonexistent.gjf', '/also/missing.log',
                                                   'gaussian', level, None, self.scratch))


def _tckdb_detector():
    """Return TCKDB's ``detect_hessian_method``, or ``None`` when ``tckdb_schemas`` is not installed."""
    if importlib.util.find_spec('tckdb_schemas') is None:
        return None
    return importlib.import_module('tckdb_schemas.hessian_method_detection').detect_hessian_method


@unittest.skipUnless(_tckdb_detector() is not None, 'tckdb_schemas.hessian_method_detection is not importable')
class TestFreqHessianMethodAgreesWithTckdbDetector(unittest.TestCase):
    """ARC's ``_get_freq_hessian_method`` never states a value that TCKDB's deck detector contradicts."""

    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.scratch, True)
        cls.detect = staticmethod(_tckdb_detector())

    def decks(self):
        """Return ``(label, software, method, deck text, expected ARC value)`` for each deck under test."""
        gjf = '%chk=c.chk\n#P {method}/def2tzvp {freq}\n\ntitle\n\n0 1\nC 0.0 0.0 0.0\n\n'
        orca = '! {method} def2-svp {keywords}\n* xyz 0 1\nC 0 0 0\n*\n'
        return (
            ('g freq=noraman,numer', 'gaussian', 'b3lyp', gjf.format(method='b3lyp', freq='freq=noraman,numer'),
             'finite_difference_gradient'),
            ('g freq=(noraman,numer)', 'gaussian', 'b3lyp', gjf.format(method='b3lyp', freq='freq=(noraman,numer)'),
             'finite_difference_gradient'),
            ('g freq=numer', 'gaussian', 'b3lyp', gjf.format(method='b3lyp', freq='freq=numer'),
             'finite_difference_gradient'),
            ('g freq=enonly', 'gaussian', 'b3lyp', gjf.format(method='b3lyp', freq='freq=enonly'),
             'finite_difference_energy'),
            ('g bare freq b3lyp', 'gaussian', 'b3lyp', gjf.format(method='b3lyp', freq='freq'), 'analytic'),
            ('g bare freq b2plyp', 'gaussian', 'b2plyp', gjf.format(method='b2plyp', freq='freq'), 'analytic'),
            ('g bare freq b2plypd3', 'gaussian', 'b2plypd3', gjf.format(method='b2plypd3', freq='freq'), None),
            ('o NumFreq', 'orca', 'b3lyp', orca.format(method='b3lyp', keywords='NumFreq'),
             'finite_difference_gradient'),
            ('o NumFreq NumGrad', 'orca', 'b3lyp', orca.format(method='b3lyp', keywords='NumFreq NumGrad'),
             'finite_difference_energy'),
            ('o AnFreq', 'orca', 'b3lyp', orca.format(method='b3lyp', keywords='AnFreq'), 'analytic'),
            ('o NumFreq past line 5000', 'orca', 'b3lyp',
             '# filler\n' * 6000 + orca.format(method='b3lyp', keywords='NumFreq'), 'finite_difference_gradient'),
        )

    def test_arc_never_contradicts_a_directive_tckdb_detects(self):
        for index, (label, software, method, text, expected) in enumerate(self.decks()):
            level = Level(method=method, basis='def2tzvp', software=software)
            name = f'deck_{index}.inp'
            with open(os.path.join(self.scratch, name), 'w') as handle:
                handle.write(text)
            arc_value = _get_freq_hessian_method(name, None, software, level, None, self.scratch)
            tckdb_value = self.detect(software, text)
            self.assertEqual(arc_value, expected, msg=label)
            if tckdb_value is not None:
                self.assertEqual(arc_value, tckdb_value.value, msg=label)


class TestGetEnergyCorrections(unittest.TestCase):
    """Tests for _get_energy_corrections."""

    def test_none_level(self):
        corrections = _get_energy_corrections(None, 'p')
        self.assertIsNone(corrections.aec)
        self.assertIsNone(corrections.bac)
        self.assertIsNone(corrections.aec_key)
        self.assertIsNone(corrections.bac_key)

    def test_known_level(self):
        lot = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        corrections = _get_energy_corrections(lot, 'p')
        if corrections.aec is not None:  # only if RMG-database is available
            self.assertIn('H', corrections.aec)
            self.assertIn('C', corrections.aec)
            self.assertIsInstance(corrections.aec['H'], float)
        if corrections.bac is not None:
            self.assertIn('C-H', corrections.bac)
            self.assertIsInstance(corrections.bac['C-H'], float)

    def test_matched_keys_respect_dispersion_and_solvation(self):
        """The matched Arkane keys fold a separate dispersion field into the method, and a solvated level has none,
        so no gas-phase or non-dispersion table is looked up for it."""
        with patch('arc.output.execute_command') as mock_exec:
            for lot in (Level(method='b3lyp', basis='def2tzvp', software='gaussian', dispersion='gd3bj'),
                        Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                              solvation_method='smd', solvent='water')):
                with self.subTest(level=str(lot)):
                    self.assertEqual(_match_arkane_correction_keys(lot, 'p'), (None, None))
                    self.assertEqual(_get_energy_corrections(lot, 'p'), EnergyCorrections(None, None, None, None))
        mock_exec.assert_not_called()
        key = "LevelOfTheory(method='b2plypd32023',basis='def2tzvp',software='gaussian')"
        self.assertEqual(_match_arkane_correction_keys(
            Level(method='b2plyp', basis='def2tzvp', software='gaussian', dispersion='gd3'), 'p'), (key, key))

    def test_no_bac_when_type_none(self):
        lot = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        corrections = _get_energy_corrections(lot, None)
        self.assertIsNone(corrections.bac)
        self.assertIsNone(corrections.bac_key)

    def test_independent_aec_and_bac_keys(self):
        """AEC and BAC keys should be resolved independently, not reusing the AEC key for BAC."""
        lot = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        aec_key = "LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian')"
        bac_key = "LevelOfTheory(method='wb97xd',basis='def2tzvp')"  # different key (no software)

        calls = []
        def mock_find_best(level, files, start, end):
            calls.append(start)
            if 'atom_energies' in start:
                return aec_key
            elif 'pbac' in start:
                return bac_key
            return None

        with patch('arc.output.find_best_across_files', side_effect=mock_find_best), \
             patch('arc.output.get_qm_corrections_files', return_value=['/fake/data.py']), \
             patch('arc.output.execute_command', return_value=('', '')), \
             patch('arc.output.read_yaml_file', return_value={'aec': {'H': -0.5}, 'bac': {'C-H': -0.06}}), \
             patch('arc.output.save_yaml_file') as mock_save:
            corrections = _get_energy_corrections(lot, 'p')

        self.assertTrue(any('atom_energies' in c for c in calls))
        self.assertTrue(any('pbac' in c for c in calls))
        save_call = mock_save.call_args
        saved_content = save_call[1].get('content') or save_call[0][1]
        self.assertEqual(saved_content['aec_key'], aec_key)
        self.assertEqual(saved_content['bac_key'], bac_key)
        self.assertIsNotNone(corrections.aec)
        self.assertIsNotNone(corrections.bac)
        self.assertEqual(corrections.aec_key, aec_key)
        self.assertEqual(corrections.bac_key, bac_key)

    def test_matched_keys_reported_when_only_the_aec_section_matches(self):
        """A missing BAC key must be reported as None rather than reusing the AEC key."""
        lot = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        aec_key = "LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian')"

        def mock_find_best(level, files, start, end):
            return aec_key if 'atom_energies' in start else None

        with patch('arc.output.find_best_across_files', side_effect=mock_find_best), \
             patch('arc.output.get_qm_corrections_files', return_value=['/fake/data.py']), \
             patch('arc.output.execute_command', return_value=('', '')), \
             patch('arc.output.read_yaml_file', return_value={'aec': {'H': -0.5}, 'bac': None}), \
             patch('arc.output.save_yaml_file'):
            corrections = _get_energy_corrections(lot, 'p')

        self.assertEqual(corrections.aec_key, aec_key)
        self.assertIsNone(corrections.bac_key)

    def test_bac_table_looked_up_when_only_the_bac_section_matches(self):
        """A BAC-section match with no atom-energy match still yields the BAC table and its key."""
        lot = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        bac_key = "LevelOfTheory(method='wb97xd',basis='def2tzvp')"

        def mock_find_best(level, files, start, end):
            return bac_key if 'pbac' in start else None

        with patch('arc.output.find_best_across_files', side_effect=mock_find_best), \
             patch('arc.output.get_qm_corrections_files', return_value=['/fake/data.py']), \
             patch('arc.output.execute_command', return_value=('', '')) as mock_exec, \
             patch('arc.output.read_yaml_file', return_value={'aec': None, 'bac': {'C-H': -0.06}}), \
             patch('arc.output.save_yaml_file') as mock_save:
            corrections = _get_energy_corrections(lot, 'p')

        mock_exec.assert_called_once()
        saved_content = mock_save.call_args[1].get('content') or mock_save.call_args[0][1]
        self.assertIsNone(saved_content['aec_key'])
        self.assertEqual(saved_content['bac_key'], bac_key)
        self.assertIsNone(corrections.aec)
        self.assertIsNone(corrections.aec_key)
        self.assertEqual(corrections.bac, {'C-H': -0.06})
        self.assertEqual(corrections.bac_key, bac_key)

    def test_aec_table_lookup_failure_preserves_the_matched_keys(self):
        """The subprocess failing loses the tables, not the provenance that was observed."""
        lot = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        aec_key = "LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian')"
        bac_key = "LevelOfTheory(method='wb97xd',basis='def2tzvp')"

        def mock_find_best(level, files, start, end):
            return aec_key if 'atom_energies' in start else bac_key

        with patch('arc.output.find_best_across_files', side_effect=mock_find_best), \
             patch('arc.output.get_qm_corrections_files', return_value=['/fake/data.py']), \
             patch('arc.output.execute_command', side_effect=RuntimeError('boom')), \
             patch('arc.output.save_yaml_file'):
            corrections = _get_energy_corrections(lot, 'p')

        self.assertIsNone(corrections.aec)
        self.assertIsNone(corrections.bac)
        self.assertEqual(corrections.aec_key, aec_key)
        self.assertEqual(corrections.bac_key, bac_key)


class TestParseConformerStatmech(unittest.TestCase):
    """Tests for _parse_conformer_statmech in arkane.py."""

    def test_parses_symmetry_and_optical_isomers(self):
        from arc.statmech.arkane import _parse_conformer_statmech
        content = """
conformer(
    label = 'CH2O',
    E0 = (-118.911, 'kJ/mol'),
    modes = [
        NonlinearRotor(
            inertia = ([1.0, 2.0, 3.0], 'amu*angstrom^2'),
            symmetry = 2,
        ),
        HarmonicOscillator(frequencies=([1200.0, 1500.0], 'cm^-1')),
    ],
    spin_multiplicity = 1,
    optical_isomers = 1,
)
"""
        spc = MagicMock()
        spc.label = 'CH2O'
        spc.optical_isomers = None
        spc.external_symmetry = None
        _parse_conformer_statmech(spc, content)
        self.assertEqual(spc.optical_isomers, 1)
        self.assertEqual(spc.external_symmetry, 2)

    def test_does_not_overwrite_existing(self):
        from arc.statmech.arkane import _parse_conformer_statmech
        content = "conformer(label='X', E0=(0,'kJ/mol'), modes=[NonlinearRotor(symmetry=4)], optical_isomers=2)"
        spc = MagicMock()
        spc.label = 'X'
        spc.optical_isomers = 1  # already set
        spc.external_symmetry = 12  # already set
        _parse_conformer_statmech(spc, content)
        self.assertEqual(spc.optical_isomers, 1)
        self.assertEqual(spc.external_symmetry, 12)


class TestKineticsCommentParsing(unittest.TestCase):
    """Tests for dA/dn/dEa parsing from Arkane kinetics comment."""

    def test_parse_uncertainties(self):
        from arc.statmech.arkane import parse_reaction_kinetics
        content = """
kinetics(
    label = 'A + B <=> C + D',
    kinetics = Arrhenius(
        A = (1.2e10, 'cm^3/(mol*s)'),
        n = 2.5,
        Ea = (45.6, 'kJ/mol'),
        T0 = (1, 'K'),
        Tmin = (300, 'K'),
        Tmax = (3000, 'K'),
        comment = 'Fitted to 50 data points; dA = *|/ 1.48, dn = +|- 0.05, dEa = +|- 0.29 kJ/mol',
    ),
)
"""
        rxn = MagicMock()
        rxn.label = 'A + B <=> C + D'
        rxn.ts_species = MagicMock()
        rxn.ts_species.label = 'TS0'
        rxn.ts_species.e0 = None
        parse_reaction_kinetics(rxn, content)
        self.assertAlmostEqual(rxn.kinetics['dA'], 1.48)
        self.assertAlmostEqual(rxn.kinetics['dn'], 0.05)
        self.assertAlmostEqual(rxn.kinetics['dEa'], 0.29)
        self.assertEqual(rxn.kinetics['dEa_units'], 'kJ/mol')
        self.assertEqual(rxn.kinetics['n_data_points'], 50)

    def test_rxn_to_dict_with_uncertainties(self):
        rxn = MagicMock()
        rxn.label = 'A <=> B'
        rxn.reactants = ['A']
        rxn.products = ['B']
        rxn.get_reactants_and_products.return_value = ([SimpleNamespace(label='A')], [SimpleNamespace(label='B')])
        rxn.family = 'intra_H_migration'
        rxn.multiplicity = 1
        rxn.ts_label = 'TS0'
        rxn.kinetics = {
            'A': (1.2e10, 's^-1'), 'n': 2.5, 'Ea': (45.6, 'kJ/mol'),
            'Tmin': (300, 'K'), 'Tmax': (3000, 'K'),
            'dA': 1.48, 'dn': 0.05, 'dEa': 0.29, 'dEa_units': 'kJ/mol',
            'n_data_points': 50,
        }
        result = _rxn_to_dict(rxn)
        self.assertAlmostEqual(result['kinetics']['dA'], 1.48)
        self.assertAlmostEqual(result['kinetics']['dn'], 0.05)
        self.assertAlmostEqual(result['kinetics']['dEa'], 0.29)
        self.assertEqual(result['kinetics']['dEa_units'], 'kJ/mol')
        self.assertEqual(result['kinetics']['n_data_points'], 50)


class TestTsWithSmiles(unittest.TestCase):
    """Test that TS species get SMILES when mol is available."""

    def test_ts_smiles_null_formula_from_mol(self):
        """TS SMILES should be null; formula comes from spc.mol."""
        spc = MagicMock()
        spc.label = 'TS0'
        spc.original_label = None
        spc.charge = 0
        spc.multiplicity = 2
        spc.is_ts = True
        spc.mol = MagicMock()
        spc.mol.get_formula.return_value = 'C2H6O'
        spc.final_xyz = {'symbols': ('C',), 'isotopes': (12,), 'coords': ((0, 0, 0),)}
        spc.initial_xyz = None
        spc.is_monoatomic.return_value = False
        spc.e_elect = -100.0
        spc.e0 = -95.0
        spc.e0_atom_corrections_applied = None
        spc.e0_bond_corrections_applied = None
        spc.e0_aec_yml_sha256 = None
        spc.arkane_rotor_modes = None
        spc._is_linear = False
        spc.optical_isomers = 1
        spc.optical_isomers_cause = None
        spc.external_symmetry = 1
        spc.freqs = [-1500.0, 100.0]
        spc.rotors_dict = None
        spc.thermo = None
        spc.rxn_label = 'CHO + CH4 <=> CH2O + CH3'
        spc.chosen_ts_method = 'heuristics'
        spc.successful_methods = ['heuristics']
        spc.number_of_radicals = None
        spc.derived_stability_verdict = None
        spc.scf_references = dict()
        output_dict = {'TS0': {'convergence': True, 'paths': {'irc': []}, 'job_types': {'opt': True, 'irc': True}}}
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertIsNone(result['smiles'])
        self.assertEqual(result['formula'], 'C2H6O')

    def test_ts_without_mol(self):
        spc = MagicMock()
        spc.label = 'TS1'
        spc.original_label = None
        spc.charge = 0
        spc.multiplicity = 2
        spc.is_ts = True
        spc.mol = None
        spc.final_xyz = {'symbols': ('C',), 'isotopes': (12,), 'coords': ((0, 0, 0),)}
        spc.initial_xyz = None
        spc.is_monoatomic.return_value = False
        spc.e_elect = -100.0
        spc.e0 = -95.0
        spc.e0_atom_corrections_applied = None
        spc.e0_bond_corrections_applied = None
        spc.arkane_rotor_modes = None
        spc._is_linear = False
        spc.optical_isomers = 1
        spc.optical_isomers_cause = None
        spc.external_symmetry = 1
        spc.freqs = [-1500.0, 100.0]
        spc.rotors_dict = None
        spc.thermo = None
        spc.rxn_label = 'A <=> B'
        spc.chosen_ts_method = None
        spc.successful_methods = []
        spc.number_of_radicals = None
        spc.derived_stability_verdict = None
        spc.scf_references = dict()
        output_dict = {'TS1': {'convergence': True, 'paths': {'irc': []}, 'job_types': {}}}
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertIsNone(result['smiles'])
        self.assertIsNone(result['formula'])

    def test_ts_path_logs_and_irc_directions(self):
        spc = MagicMock()
        spc.e0_atom_corrections_applied = None
        spc.e0_bond_corrections_applied = None
        spc.arkane_rotor_modes = None
        spc.label = 'TS_paths'
        spc.original_label = None
        spc.charge = 0
        spc.multiplicity = 1
        spc.is_ts = True
        spc.mol = None
        spc.final_xyz = {'symbols': ('C',), 'isotopes': (12,), 'coords': ((0, 0, 0),)}
        spc.initial_xyz = None
        spc.is_monoatomic.return_value = False
        spc.e_elect = None
        spc._is_linear = False
        spc.optical_isomers = 1
        spc.optical_isomers_cause = None
        spc.external_symmetry = 1
        spc.freqs = [-1000.0, 100.0]
        spc.rotors_dict = None
        spc.thermo = None
        spc.rxn_label = 'A <=> B'
        spc.chosen_ts_method = 'xTB-GSM'
        spc.successful_methods = ['xTB-GSM']
        spc.number_of_radicals = None
        spc.derived_stability_verdict = None
        spc.scf_references = dict()
        spc.chosen_ts = None
        spc.ts_guesses = []
        output_dict = {'TS_paths': {
            'convergence': True,
            'paths': {
                'gsm': '/run/gsm/stringfile.xyz0000',
                'neb': '',
                'irc': ['/run/irc/forward.log', '/run/irc/reverse.log'],
                'irc_directions': ['forward', 'reverse'],
            },
            'job_types': {'irc': True},
        }}
        result = _spc_to_dict(spc, output_dict, '/run')
        self.assertEqual(result['gsm_log'], 'gsm/stringfile.xyz0000')
        self.assertIsNone(result['neb_log'])
        self.assertEqual(result['irc_log_directions'], ['forward', 'reverse'])

    def test_merged_ts_guess_recovers_path_artifact_by_index(self):
        spc = MagicMock()
        spc.e0_atom_corrections_applied = None
        spc.e0_bond_corrections_applied = None
        spc.arkane_rotor_modes = None
        spc.label = 'TS_merged'
        spc.original_label = None
        spc.charge = 0
        spc.multiplicity = 1
        spc.is_ts = True
        spc.mol = None
        spc.final_xyz = {'symbols': ('C',), 'isotopes': (12,), 'coords': ((0, 0, 0),)}
        spc.initial_xyz = None
        spc.is_monoatomic.return_value = False
        spc.e_elect = None
        spc._is_linear = False
        spc.optical_isomers = 1
        spc.optical_isomers_cause = None
        spc.external_symmetry = 1
        spc.freqs = [-1000.0, 100.0]
        spc.rotors_dict = None
        spc.thermo = None
        spc.rxn_label = 'A <=> B'
        spc.chosen_ts_method = 'gcn'
        spc.successful_methods = ['gcn', 'xTB-GSM']
        spc.number_of_radicals = None
        spc.derived_stability_verdict = None
        spc.scf_references = dict()
        guess = TSGuess(index=7, method='gcn', success=True, xyz='C 0 0 0')
        guess.method_sources = ['gcn', 'xtb-gsm']
        guess.method_source_paths = {'xtb-gsm': '/run/gsm/stringfile.xyz0000'}
        spc.chosen_ts = 7
        spc.ts_guesses = [guess]
        output_dict = {'TS_merged': {
            'convergence': True,
            'paths': {'gsm': '', 'neb': '', 'irc': []},
            'job_types': {},
        }}
        result = _spc_to_dict(spc, output_dict, '/run')
        self.assertEqual(result['gsm_log'], 'gsm/stringfile.xyz0000')
        self.assertIsNone(result['neb_log'])
        self.assertEqual(result['ts_guesses'], [{
            'index': 7,
            'chosen': True,
            'method': 'gcn',
            'method_sources': ['gcn', 'xtb-gsm'],
        }])


class TestEvidenceStatusCounts(unittest.TestCase):
    """Tests concise evidence-write diagnostics."""

    def test_counts_only_known_evidence_envelopes(self):
        evidence = {'records': [
            {'record_kind': 'species', 'label': 'A',
             'freq_hessian': {'status': 'available'}},
            {'record_kind': 'transition_state', 'label': 'TS0',
             'freq_hessian': {'status': 'unavailable'},
             'irc': {'status': 'available'},
             'gsm': {'status': 'unavailable'}},
            {'record_kind': 'species', 'label': 'B', 'other': {'status': 'available'}},
        ]}
        self.assertEqual(_evidence_status_counts(evidence), {
            'freq_hessian': {'available': 1, 'unavailable': 1},
            'irc': {'available': 1, 'unavailable': 0},
            'gsm': {'available': 0, 'unavailable': 1},
        })


class TestRxnToDict(unittest.TestCase):
    """Tests for _rxn_to_dict."""

    def test_no_kinetics(self):
        rxn = MagicMock()
        rxn.get_reactants_and_products.return_value = ([], [])
        rxn.label = 'CH4 + OH <=> CH3 + H2O'
        rxn.reactants = ['CH4', 'OH']
        rxn.products = ['CH3', 'H2O']
        rxn.family = 'H_Abstraction'
        rxn.multiplicity = 2
        rxn.ts_label = 'TS0'
        rxn.kinetics = None
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['label'], 'CH4 + OH <=> CH3 + H2O')
        self.assertEqual(result['reactant_labels'], ['CH4', 'OH'])
        self.assertEqual(result['product_labels'], ['CH3', 'H2O'])
        self.assertEqual(result['family'], 'H_Abstraction')
        self.assertEqual(result['ts_label'], 'TS0')
        self.assertIsNone(result['kinetics'])

    def test_with_kinetics(self):
        rxn = MagicMock()
        rxn.get_reactants_and_products.return_value = ([], [])
        rxn.label = 'A <=> B'
        rxn.reactants = ['A']
        rxn.products = ['B']
        rxn.family = 'intra_H_migration'
        rxn.multiplicity = 1
        rxn.ts_label = 'TS1'
        rxn.kinetics = {
            'A': (1.2e10, 's^-1'),
            'n': 0.5,
            'Ea': (45.6, 'kJ/mol'),
            'Tmin': (300, 'K'),
            'Tmax': (2000, 'K'),
            'dA': None,
            'dn': None,
            'dEa': None,
        }
        result = _rxn_to_dict(rxn)
        self.assertAlmostEqual(result['kinetics']['A'], 1.2e10)
        self.assertEqual(result['kinetics']['A_units'], 's^-1')
        self.assertAlmostEqual(result['kinetics']['Ea'], 45.6)
        self.assertEqual(result['kinetics']['Ea_units'], 'kJ/mol')
        self.assertEqual(result['kinetics']['n'], 0.5)

    def test_the_family_record_of_a_rule_choice(self):
        """The record of a reaction matching two families lists both, the one used, and that a rule chose it"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=CCC(C)C=C')],
                          p_species=[ARCSpecies(label='P', smiles='CC=CCCC=C')])
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['family'], '6_membered_central_C-C_shift')
        self.assertEqual(result['family_source'], 'rule')
        self.assertEqual(result['n_family_candidates'], 2)
        self.assertEqual(result['family_candidates'], [{'family': '6_membered_central_C-C_shift', 'dropped_by': None},
                                                       {'family': '1,3_sigmatropic_rearrangement', 'dropped_by': None}])
        self.assertIsNone(result['family_tie'])

    def test_the_rate_of_an_overlap_tie_carries_the_tie(self):
        """A reaction whose family came from an undecided overlap tie says, next to its rate, which
        channel was searched and which was not"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['family_tie']['searched'], result['family'])
        self.assertEqual(set(result['family_tie']['families']), {'intra_H_migration', '1,2_shiftC'})
        self.assertEqual(list(result).index('family_tie'), list(result).index('kinetics') + 1)

    def identity_warnings(self, rxn: ARCReaction) -> tuple[dict, list[str]]:
        """
        Convert a reaction for output.yml, and capture the identity reaction WARNINGs it logs.

        Args:
            rxn (ARCReaction): The reaction.

        Returns:
            tuple[dict, list[str]]: The output.yml dict of the reaction, and the identity reaction WARNINGs.
        """
        _ = rxn.family
        with patch('arc.output.logger') as logger:
            result = _rxn_to_dict(rxn)
        warnings = [call.args[0] for call in logger.warning.call_args_list if 'identity reaction' in call.args[0]]
        return result, warnings

    def test_an_overlap_tie_identity_reaction_is_flagged_next_to_the_rate(self):
        """The degenerate H shift of n-butyl is an identity reaction: its rate says so, and one WARNING names
        the family searched"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        result, warnings = self.identity_warnings(rxn)
        self.assertIs(result['identity_reaction'], True)
        self.assertEqual(list(result).index('identity_reaction'), list(result).index('family_tie') + 1)
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn(rxn.label, warnings[0])
        self.assertIn('do not discriminate the channel', warnings[0])
        self.assertIn(f'The {result["family"]} family was searched', warnings[0])

    def test_a_single_family_identity_reaction_is_flagged(self):
        """Only 1,2_shiftC matches the identity reaction of n-nonyl, so there is no tie: ARC searches 1,2_shiftC,
        and identity_reaction is the only signal that the IRC check cannot tell the channel"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCCCCCCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCCCCCCC')])
        result, warnings = self.identity_warnings(rxn)
        self.assertEqual(result['family'], '1,2_shiftC')
        self.assertEqual(result['n_family_candidates'], 1)
        self.assertIsNone(result['family_tie'])
        self.assertIs(result['identity_reaction'], True)
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn('The 1,2_shiftC family was searched', warnings[0])

    def test_an_identity_reaction_with_no_family_names_none(self):
        """The WARNING of an identity reaction with no family says so, and does not guess one"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C')],
                          p_species=[ARCSpecies(label='P', smiles='C')])
        result, warnings = self.identity_warnings(rxn)
        self.assertIsNone(result['family'])
        self.assertIs(result['identity_reaction'], True)
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn('No family was found for it', warnings[0])
        self.assertNotIn('family was searched', warnings[0])

    def test_an_identity_reaction_with_an_unavailable_preset_family_says_it_was_not_searched(self):
        """The WARNING of an identity reaction preset to an unavailable family names the cause, and does not
        say the family was searched"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')],
                          family='intra_H_migration')
        rxn.unavailable_families['intra_H_migration'] = 'Malformed recipe action, line 17'
        result, warnings = self.identity_warnings(rxn)
        self.assertEqual(result['family'], 'intra_H_migration')
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn('The intra_H_migration family is unavailable, not searched: Malformed recipe action, line 17',
                      warnings[0])
        self.assertNotIn('family was searched', warnings[0])

    def test_a_restored_family_found_unavailable_before_the_search_exports_no_stale_tie(self):
        """A restored tied family found unavailable on the pre-search path is exported with no saved candidates,
        count, or tie next to the WARNING that it was not searched"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='P', smiles='[CH2]CCC')])
        _ = rxn.family
        self.assertIsNotNone(rxn.family_tie)
        reaction_dict = rxn.as_dict()
        reaction_dict['family'] = 'intra_H_migration'
        restored = ARCReaction(reaction_dict=reaction_dict)
        self.assertIsNotNone(restored.family_tie)

        def lookup(label, consider_arc_families=True):
            if label == 'intra_H_migration':
                raise RecipeError('Malformed recipe action, line 17')
            return get_reaction_family(label=label, consider_arc_families=consider_arc_families)

        with patch('arc.reaction.reaction.get_reaction_family', side_effect=lookup), \
                patch('arc.family.family.get_reaction_family', side_effect=lookup):
            restored.warn_if_identity_reaction(family=restored.family)
            result, warnings = self.identity_warnings(restored)
        self.assertEqual(result['family'], 'intra_H_migration')
        self.assertIsNone(result['family_candidates'])
        self.assertIsNone(result['n_family_candidates'])
        self.assertIsNone(result['family_tie'])
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn('The intra_H_migration family is unavailable, not searched: Malformed recipe action, line 17',
                      warnings[0])

    def test_a_non_identity_reaction_is_not_flagged(self):
        """An H shift between two different species is not an identity reaction, and logs no such WARNING"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='[CH2]CCCC')],
                          p_species=[ARCSpecies(label='P', smiles='C[CH]CCC')])
        result, warnings = self.identity_warnings(rxn)
        self.assertIs(result['identity_reaction'], False)
        self.assertEqual(warnings, list())

    def test_the_family_record_of_a_user_choice(self):
        """A family set by the user is the one recorded, with its source"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=CCC(C)C=C')],
                          p_species=[ARCSpecies(label='P', smiles='CC=CCCC=C')],
                          family='1,3_sigmatropic_rearrangement')
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['family'], '1,3_sigmatropic_rearrangement')
        self.assertEqual(result['family_source'], 'input')
        self.assertEqual(result['n_family_candidates'], 2)

    def test_the_family_record_of_a_family_that_does_not_match(self):
        """A pinned family that matches nothing does not stop the record from being written"""
        rxn = ARCReaction(r_species=[ARCSpecies(label='R', smiles='C=CCC(C)C=C')],
                          p_species=[ARCSpecies(label='P', smiles='CC=CCCC=C')],
                          family='H_Abstraction')
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['family'], 'H_Abstraction')
        self.assertEqual(result['family_source'], 'input')
        self.assertIsNone(result['family_candidates'])
        self.assertIsNone(result['n_family_candidates'])
        with patch.object(ARCReaction, 'get_product_dicts', wraps=rxn.get_product_dicts) as mocked:
            _rxn_to_dict(rxn)
        self.assertEqual(mocked.call_count, 0)

    def _rxn_with_unconfirmed_ts(self, kinetics, yml_path=None):
        """
        Build a reaction whose TS has every ts_checks entry None and no irc_label.

        Args:
            kinetics (dict | None): The kinetics of the reaction.
            yml_path (str, optional): The Arkane YAML file the TS was loaded from, if it was.

        Returns:
            MagicMock: The reaction.
        """
        rxn = MagicMock()
        rxn.get_reactants_and_products.return_value = ([], [])
        rxn.label = 'CH4 + OH <=> CH3 + H2O'
        rxn.reactants = ['CH4', 'OH']
        rxn.products = ['CH3', 'H2O']
        rxn.ts_label = 'TS0'
        rxn.long_kinetic_description = None
        rxn.kinetics = kinetics
        ts = ARCSpecies(label='TS0', is_ts=True)
        ts.ts_checks = {key: None for key in ts.ts_checks}
        ts.irc_label = None
        ts.yml_path = yml_path
        rxn.ts_species = ts
        return rxn

    def test_a_reaction_with_no_rate_carries_no_ts_validation_caution(self):
        """Test that a reaction with no rate gets no IRC caution, though IRC was requested and its TS is unconfirmed"""
        result = _rxn_to_dict(self._rxn_with_unconfirmed_ts(kinetics=None), irc_requested=True, output_dict=dict())
        self.assertIsNone(result['kinetics'])
        self.assertNotIn('ts_validation_caution', result)

    def test_a_kept_rate_with_an_unconfirmed_ts_carries_a_ts_validation_caution(self):
        """Test that a kept rate whose TS ARC computed with IRC requested, but not confirmed, carries the IRC caution"""
        kinetics = {'A': (1.2e10, 's^-1'), 'n': 0.5, 'Ea': (45.6, 'kJ/mol')}
        result = _rxn_to_dict(self._rxn_with_unconfirmed_ts(kinetics=kinetics), irc_requested=True, output_dict=dict())
        self.assertIsNotNone(result['kinetics'])
        self.assertTrue(result['ts_validation_caution'].startswith(
            f'{TS_IRC_NOT_CONFIRMED_MARKER} ({IRC_CAUSE_NOT_COMPLETED})'))

    def test_a_kept_rate_with_a_ts_loaded_from_an_arkane_yaml_file_has_no_ts_validation_caution(self):
        """Test that a kept rate whose TS was loaded from an Arkane YAML file, with no IRC species, has no caution"""
        kinetics = {'A': (1.2e10, 's^-1'), 'n': 0.5, 'Ea': (45.6, 'kJ/mol')}
        result = _rxn_to_dict(self._rxn_with_unconfirmed_ts(kinetics=kinetics, yml_path='TS0.yml'),
                              irc_requested=True, output_dict=dict())
        self.assertIsNotNone(result['kinetics'])
        self.assertNotIn('ts_validation_caution', result)


class TestSpcToDict(unittest.TestCase):
    """Tests for _spc_to_dict."""

    def _make_spc_mock(self, label='CH4', is_ts=False, converged=True, monoatomic=False):
        spc = MagicMock()
        spc.label = label
        spc.original_label = label
        spc.charge = 0
        spc.multiplicity = 1
        spc.is_ts = is_ts
        spc.mol = MagicMock() if not is_ts else None
        if spc.mol is not None:
            mol_copy = MagicMock()
            mol_copy.to_smiles.return_value = 'C'
            mol_copy.to_inchi.return_value = 'InChI=1S/CH4/h1H4'
            mol_copy.to_inchi_key.return_value = 'VNWKTOKETHGBQD-UHFFFAOYSA-N'
            spc.mol.copy.return_value = mol_copy
            spc.mol.get_formula.return_value = 'CH4'
        spc.final_xyz = {'symbols': ('C', 'H', 'H', 'H', 'H'),
                         'isotopes': (12, 1, 1, 1, 1),
                         'coords': ((0.0, 0.0, 0.0),
                                    (0.63, 0.63, 0.63),
                                    (-0.63, -0.63, 0.63),
                                    (-0.63, 0.63, -0.63),
                                    (0.63, -0.63, -0.63))}
        spc.initial_xyz = None
        spc.is_monoatomic.return_value = monoatomic
        spc.e_elect = -105236.6  # kJ/mol
        spc.e0 = -105136.6      # kJ/mol (e_elect + ZPE in kJ/mol)
        spc.e0_atom_corrections_applied = None
        spc.e0_bond_corrections_applied = None
        spc.arkane_rotor_modes = None
        spc._is_linear = False
        spc.optical_isomers = 1
        spc.optical_isomers_cause = None
        spc.external_symmetry = 12
        spc.freqs = [1300.0, 1500.0, 3000.0, 3100.0]
        spc.rotors_dict = None
        spc.thermo = ThermoData(H298=-74.6, S298=186.3, Tmin=(300, 'K'), Tmax=(3000, 'K'))
        spc.rxn_label = None
        spc.ts_guesses = []
        spc.chosen_ts = None
        spc.number_of_radicals = None
        spc.derived_stability_verdict = None
        spc.scf_references = dict()
        return spc

    def test_conformer_verified_fields(self):
        """conformer_verified and its cause are carried from the output dict; old dicts without them give None."""
        spc = self._make_spc_mock()
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {'opt': True},
                               'conformer_verified': False, 'conformer_verified_cause': 'a cause'}}
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertFalse(result['conformer_verified'])
        self.assertEqual(result['conformer_verified_cause'], 'a cause')
        result = _spc_to_dict(spc, {'CH4': {'convergence': True, 'paths': {}, 'job_types': {'opt': True}}}, '/abs')
        self.assertIsNone(result['conformer_verified'])
        self.assertIsNone(result['conformer_verified_cause'])

    def test_conformer_change_pending_field(self):
        """An unjudged conformer change, which keeps the entry out of the libraries, shows next to a null verdict."""
        spc = self._make_spc_mock()
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {'opt': True},
                               'conformer_verified': None, 'conformer_change_pending': 1}}
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertIsNone(result['conformer_verified'])
        self.assertEqual(result['conformer_change_pending'], 1)
        output_dict['CH4']['conformer_change_pending'] = 0
        self.assertEqual(_spc_to_dict(spc, output_dict, '/abs')['conformer_change_pending'], 0)
        result = _spc_to_dict(spc, {'CH4': {'convergence': True, 'paths': {}, 'job_types': {'opt': True}}}, '/abs')
        self.assertIsNone(result['conformer_change_pending'])

    def test_converged_species(self):
        spc = self._make_spc_mock()
        output_dict = {'CH4': {'convergence': True, 'paths': {'freq': '/abs/freq.log', 'sp': '/abs/sp.log'},
                                'job_types': {'opt': True}}}
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertEqual(result['label'], 'CH4')
        self.assertTrue(result['converged'])
        self.assertFalse(result['is_ts'])
        self.assertEqual(result['smiles'], 'C')
        self.assertEqual(result['formula'], 'CH4')
        self.assertIsNotNone(result['sp_energy_hartree'])
        # zpe_hartree is parsed from the freq log file (which doesn't exist in this mock)
        self.assertIsNone(result['zpe_hartree'])
        self.assertIsNotNone(result['thermo'])
        self.assertIsNotNone(result['statmech'])
        self.assertEqual(result['freq_n_imag'], 0)
        self.assertIsNone(result['imag_freq_cm1'])
        self.assertEqual(result['freq_log'], 'freq.log')
        self.assertEqual(result['sp_log'], 'sp.log')

    def test_freq_hessian_method_is_emitted_for_a_converged_gaussian_freq_job(self):
        """The species record carries the freq job's Hessian method beside its deck path."""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        freq_dir = os.path.join(scratch, 'calcs', 'Species', 'CH4', 'freq')
        os.makedirs(freq_dir)
        with open(os.path.join(freq_dir, 'input.gjf'), 'w') as handle:
            handle.write('%chk=check.chk\n#P uwb97xd/def2tzvp freq IOp(7/33=1)\n\nCH4\n\n0 1\nC 0.0 0.0 0.0\n')
        spc = self._make_spc_mock()
        output_dict = {'CH4': {'convergence': True,
                               'paths': {'freq': os.path.join(freq_dir, 'input.log')},
                               'job_types': {'opt': True}}}
        result = _spc_to_dict(spc, output_dict, scratch,
                              software_by_job={'freq': 'gaussian'},
                              freq_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian'))
        self.assertEqual(result['freq_hessian_method'], 'analytic')

    def test_freq_hessian_method_is_null_without_a_freq_level(self):
        """Without the freq level ARC cannot place a bare ``freq`` route, so it says nothing."""
        spc = self._make_spc_mock()
        output_dict = {'CH4': {'convergence': True, 'paths': {'freq': '/abs/freq.log'},
                               'job_types': {'opt': True}}}
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertIn('freq_hessian_method', result)
        self.assertIsNone(result['freq_hessian_method'])

    def test_the_log_names_the_program_of_an_input_file_if_the_level_names_none(self):
        """Test that both input files are found by the program of their own log, unless a level names another program"""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        paths, decks = dict(), dict()
        for key, program, log in (('geo', 'gaussian', os.path.join('opt', 'iC3H7.out')),
                                  ('sp', 'molpro', os.path.join('sp', 'mehylamine_CCSD(T).out'))):
            decks[key] = os.path.join(key, settings['input_filenames'][program])
            os.makedirs(os.path.join(scratch, key))
            paths[key] = shutil.copy(os.path.join(ARC_TESTING_PATH, log), os.path.join(scratch, key, 'output.out'))
            shutil.copy(paths[key], os.path.join(scratch, decks[key]))
        output_dict = {'CH4': {'convergence': True, 'paths': paths, 'job_types': {'opt': True}}}
        for opt, sp, sp_input in ((None, None, decks['sp']),
                                  ('gaussian', 'molpro', decks['sp']),
                                  (None, 'gaussian', None)):
            with self.subTest(opt=opt, sp=sp):
                result = _spc_to_dict(self._make_spc_mock(), output_dict, scratch,
                                      software_by_job={'opt': opt, 'freq': None, 'sp': sp})
                self.assertEqual((result['opt_input'], result['sp_input']), (decks['geo'], sp_input))

    def test_non_converged_species(self):
        spc = self._make_spc_mock(converged=False)
        output_dict = {'CH4': {'convergence': False, 'paths': {}, 'job_types': {}}}
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertFalse(result['converged'])
        self.assertIsNone(result['freq_hessian_method'])
        self.assertIsNone(result['sp_energy_hartree'])
        self.assertIsNone(result['zpe_hartree'])
        self.assertIsNone(result['freq_n_imag'])
        self.assertIsNone(result['thermo'])
        self.assertIsNone(result['statmech'])

    def test_a_non_converged_species_carries_no_spin_diagnostic(self):
        """Test that a readable sp log does not give an unconverged species an sp_spin_diagnostic"""
        sp = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species', 'NH2_freq.out')
        spc = self._make_spc_mock(label='NH2')
        spc.multiplicity = 2
        output_dict = {'NH2': {'convergence': True, 'paths': {'sp': sp}, 'job_types': {}}}
        self.assertIsNotNone(_spc_to_dict(spc, output_dict, ARC_TESTING_PATH)['sp_spin_diagnostic'])
        output_dict['NH2']['convergence'] = False
        self.assertIsNone(_spc_to_dict(spc, output_dict, ARC_TESTING_PATH)['sp_spin_diagnostic'])

    def test_scf_reference_records_a_declared_source(self):
        """Test that a user-declared number_of_radicals is reported as the deciding source"""
        spc = self._make_spc_mock()
        spc.number_of_radicals = 2
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}
        block = _spc_to_dict(spc, output_dict, '/abs')['scf_reference']
        self.assertEqual(block['source'], 'declared')
        self.assertEqual(block['declared_number_of_radicals'], 2)
        self.assertIsNone(block['verdict'])

    def test_scf_reference_records_a_derived_source_and_its_verdict(self):
        """Test that an adopted measured verdict is reported as the deciding source"""
        spc = self._make_spc_mock(is_ts=True)
        spc.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}
        block = _spc_to_dict(spc, output_dict, '/abs')['scf_reference']
        self.assertEqual(block['source'], 'derived')
        self.assertEqual(block['verdict'], 'external_instability')
        self.assertIs(block['verdict_restricted'], True)
        self.assertIsNone(block['declared_number_of_radicals'])

    def test_a_well_records_its_verdict_without_being_credited_with_a_decision(self):
        """Test that a species that is not a TS records the same verdict under no deciding source"""
        spc = self._make_spc_mock()
        spc.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}
        entry = _spc_to_dict(spc, output_dict, '/abs')
        self.assertFalse(entry['is_ts'])
        block = entry['scf_reference']
        self.assertEqual(block['verdict'], 'external_instability')
        self.assertIs(block['verdict_restricted'], True)
        self.assertIsNone(block['source'])

    def test_a_well_records_the_stability_log_it_was_measured_from(self):
        """Test that the stability diagnostic reaches output.yml for a species that is not a TS"""
        stability = os.path.join(ARC_TESTING_PATH, 'stability', 'rhf_uhf_instability_singlet_ts.out')
        spc = self._make_spc_mock()
        output_dict = {'CH4': {'convergence': True, 'paths': {'stability': stability}, 'job_types': {}}}
        entry = _spc_to_dict(spc, output_dict, ARC_TESTING_PATH)
        self.assertFalse(entry['is_ts'])
        self.assertEqual(entry['wavefunction_stability']['verdict'], 'external_instability')
        self.assertEqual(entry['scf_reference']['log'],
                         os.path.join('stability', 'rhf_uhf_instability_singlet_ts.out'))

    def test_scf_reference_reports_a_declared_source_over_a_contradicting_verdict(self):
        """Test that a declared value is still the reported source where the verdict disagrees"""
        spc = self._make_spc_mock(is_ts=True)
        spc.number_of_radicals = 2
        spc.derived_stability_verdict = {'verdict': 'stable', 'restricted': True}
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}
        block = _spc_to_dict(spc, output_dict, '/abs')['scf_reference']
        self.assertEqual(block['source'], 'declared')
        self.assertEqual(block['verdict'], 'stable')

    def test_a_declaration_attributing_no_open_shell_character_names_no_source(self):
        """Test that a declared 1 blocks the verdict and is reported without being called the source"""
        spc = self._make_spc_mock(is_ts=True)
        spc.number_of_radicals = 1
        spc.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}
        block = _spc_to_dict(spc, output_dict, '/abs')['scf_reference']
        self.assertIsNone(block['source'])
        self.assertEqual(block['declared_number_of_radicals'], 1)
        self.assertEqual(block['verdict'], 'external_instability')

    def test_scf_reference_reports_a_mixed_reference(self):
        """Test that an electronic energy and a ZPE from different references are recorded as such"""
        spc = self._make_spc_mock()
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}
        spc.scf_references = {'sp': 'unrestricted', 'freq': 'restricted'}
        block = _spc_to_dict(spc, output_dict, '/abs')['scf_reference']
        self.assertEqual(block['sp_reference'], 'unrestricted')
        self.assertEqual(block['freq_reference'], 'restricted')
        self.assertTrue(block['reference_mismatch'])
        spc.scf_references = {'sp': 'unrestricted', 'freq': 'unrestricted'}
        self.assertIs(_spc_to_dict(spc, output_dict, '/abs')['scf_reference']['reference_mismatch'], False)

    def test_an_unrecorded_reference_is_reported_as_unknown_rather_than_consistent(self):
        """Test that a missing sp or freq reference is None, not the False that means checked and equal"""
        spc = self._make_spc_mock()
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}
        for references in [dict(), {'freq': 'restricted'}, {'sp': 'restricted'}, 'not a dict']:
            spc.scf_references = references
            block = _spc_to_dict(spc, output_dict, '/abs')['scf_reference']
            self.assertIsNone(block['reference_mismatch'], msg=f'{references} reported a mismatch verdict')

    def test_scf_reference_names_the_ts_guess_a_carried_verdict_was_measured_on(self):
        """Test that a verdict carried over from an abandoned TS guess says which guess it came from"""
        spc = self._make_spc_mock()
        spc.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True,
                                         'measured_on_ts_guess': 3}
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}
        self.assertEqual(_spc_to_dict(spc, output_dict, '/abs')['scf_reference']['measured_on_ts_guess'], 3)

    def test_a_carried_verdict_still_names_the_analysis_that_decided_the_reference(self):
        """Test that a TS switch, which resets the stability path, leaves no source without a log"""
        stability = os.path.join(ARC_TESTING_PATH, 'stability', 'rhf_uhf_instability_singlet_ts.out')
        spc = self._make_spc_mock(is_ts=True)
        spc.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True,
                                         'measured_on_ts_guess': 3, 'log': stability}
        output_dict = {'CH4': {'convergence': True, 'paths': {'stability': ''}, 'job_types': {}}}
        entry = _spc_to_dict(spc, output_dict, ARC_TESTING_PATH)
        self.assertIsNone(entry['wavefunction_stability'])
        block = entry['scf_reference']
        self.assertEqual(block['source'], 'derived')
        self.assertEqual(block['measured_on_ts_guess'], 3)
        self.assertEqual(block['log'], os.path.join('stability', 'rhf_uhf_instability_singlet_ts.out'))

    def test_a_verdict_carrying_no_log_reports_none_rather_than_raising(self):
        """Test that a verdict restored from a restart written without a log path is still reported"""
        spc = self._make_spc_mock(is_ts=True)
        spc.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}
        block = _spc_to_dict(spc, output_dict, ARC_TESTING_PATH)['scf_reference']
        self.assertEqual(block['source'], 'derived')
        self.assertIsNone(block['log'])

    def test_a_non_converged_species_still_carries_its_scf_reference_block(self):
        """Test that the record of what ARC decided survives the species failing to converge"""
        spc = self._make_spc_mock(converged=False, is_ts=True)
        spc.derived_stability_verdict = {'verdict': 'external_instability', 'restricted': True}
        spc.scf_references = {'freq': 'restricted', 'sp': 'unrestricted'}
        output_dict = {'CH4': {'convergence': False, 'paths': {}, 'job_types': {}}}
        entry = _spc_to_dict(spc, output_dict, '/abs')
        self.assertFalse(entry['converged'])
        self.assertIsNone(entry['sp_spin_diagnostic'])
        block = entry['scf_reference']
        self.assertEqual(block['source'], 'derived')
        self.assertEqual(block['verdict'], 'external_instability')
        self.assertIs(block['reference_mismatch'], True)

    def test_scf_reference_reads_a_verdict_off_the_log_without_calling_it_the_source(self):
        """Test that a verdict only the log holds is reported but is not credited with the decision"""
        stability = os.path.join(ARC_TESTING_PATH, 'stability', 'rhf_uhf_instability_singlet_ts.out')
        spc = self._make_spc_mock()
        output_dict = {'CH4': {'convergence': True, 'paths': {'stability': stability}, 'job_types': {}}}
        block = _spc_to_dict(spc, output_dict, ARC_TESTING_PATH)['scf_reference']
        self.assertEqual(block['verdict'], 'external_instability')
        self.assertEqual(block['log'], os.path.join('stability', 'rhf_uhf_instability_singlet_ts.out'))
        self.assertIsNone(block['source'])

    def test_monoatomic_species(self):
        spc = self._make_spc_mock(label='Ar', monoatomic=True)
        spc.final_xyz = {'symbols': ('Ar',), 'isotopes': (40,), 'coords': ((0.0, 0.0, 0.0),)}
        spc.freqs = None
        spc.thermo = None
        output_dict = {'Ar': {'convergence': True, 'paths': {}, 'job_types': {}}}
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertIsNone(result['freq_n_imag'])
        self.assertIsNone(result['imag_freq_cm1'])
        self.assertIsNone(result['zpe_hartree'])
        self.assertIsNone(result['statmech'])

    def test_ts_species(self):
        spc = self._make_spc_mock(label='TS0', is_ts=True)
        spc.rxn_label = 'CH4 + OH <=> CH3 + H2O'
        spc.thermo = None
        ts_guess = MagicMock()
        ts_guess.index = 0
        ts_guess.imaginary_freqs = [-1500.0]
        spc.ts_guesses = [ts_guess]
        spc.chosen_ts = 0
        output_dict = {'TS0': {'convergence': True, 'paths': {'freq': '/abs/freq.log', 'irc': ['/abs/irc_f.log', '/abs/irc_r.log']},
                                'job_types': {'opt': True, 'irc': True}}}
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertTrue(result['is_ts'])
        self.assertEqual(result['freq_n_imag'], 1)
        self.assertAlmostEqual(result['imag_freq_cm1'], -1500.0)
        self.assertIsNone(result['thermo'])
        self.assertIsNone(result['smiles'])
        self.assertEqual(result['rxn_label'], 'CH4 + OH <=> CH3 + H2O')
        self.assertEqual(len(result['irc_logs']), 2)
        self.assertTrue(result['irc_converged'])

    def test_ts_irc_not_requested(self):
        spc = self._make_spc_mock(label='TS1', is_ts=True)
        spc.rxn_label = 'A <=> B'
        spc.thermo = None
        output_dict = {'TS1': {'convergence': True, 'paths': {'irc': []}, 'job_types': {}}}
        result = _spc_to_dict(spc, output_dict, '/abs', irc_requested=False)
        self.assertIsNone(result['irc_converged'])

    def test_ts_irc_failed(self):
        spc = self._make_spc_mock(label='TS2', is_ts=True)
        spc.rxn_label = 'A <=> B'
        spc.thermo = None
        output_dict = {'TS2': {'convergence': True, 'paths': {'irc': ['/abs/irc_f.log']},
                                'job_types': {'irc': False}}}
        result = _spc_to_dict(spc, output_dict, '/abs', irc_requested=True)
        self.assertFalse(result['irc_converged'])

    def test_point_groups_threaded(self):
        spc = self._make_spc_mock()
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}
        pg = {'CH4': 'Td'}
        result = _spc_to_dict(spc, output_dict, '/abs', point_groups=pg)
        self.assertEqual(result['statmech']['point_group'], 'Td')

    def test_no_point_groups(self):
        spc = self._make_spc_mock()
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertIsNone(result['statmech']['point_group'])


class TestSpeciesLevelsAndIrcEndpoints(unittest.TestCase):
    """Tests for the per-record ``levels`` object, the header ``adaptive_levels`` and the IRC endpoint markers."""

    OPT = {'method': 'wb97xd', 'basis': 'def2-tzvp', 'software': 'gaussian'}
    FREQ = {'method': 'wb97xd', 'basis': 'def2-svp', 'software': 'gaussian'}
    SP = {'method': 'dlpno-ccsd(t)', 'basis': 'cc-pvtz', 'software': 'orca', 'repr': 'dlpno-ccsd(t)/cc-pvtz',
          'compatible_ess': ['orca']}

    def make_spc(self, label='CH4', is_ts=False, irc_label=None):
        spc = TestSpcToDict._make_spc_mock(self, label=label, is_ts=is_ts)
        spc.irc_label = irc_label
        if is_ts:
            spc.thermo = None
            spc.rxn_label = 'A <=> B'
        return spc

    def entry(self, label='CH4', **kwargs):
        return {label: {'convergence': True, 'paths': {}, 'job_types': {}, **kwargs}}

    def test_a_non_adaptive_species_exports_the_recorded_levels(self):
        """Test that every level key is present, recorded ones are level dicts without repr and compatible_ess"""
        result = _spc_to_dict(self.make_spc(), self.entry(levels={'opt': self.OPT, 'freq': self.OPT, 'sp': self.SP}),
                              '/abs')
        self.assertEqual(list(result['levels']), ['opt', 'freq', 'sp', 'composite', 'irc'])
        self.assertEqual(result['levels']['opt'], {'method': 'wb97xd', 'basis': 'def2-tzvp'})
        self.assertEqual(result['levels']['sp'], {'method': 'dlpno-ccsd(t)', 'basis': 'cc-pvtz'})
        self.assertIsNone(result['levels']['composite'])
        self.assertIsNone(result['levels']['irc'])

    def test_levels_differ_between_species_and_a_ts_copy_under_adaptive_levels(self):
        """Test that each record exports its own levels, including an adaptive-level ``<label>_TS<i>`` copy"""
        plain = _spc_to_dict(self.make_spc('CH4'), self.entry('CH4', levels={'opt': self.OPT}), '/abs')
        ts_copy = _spc_to_dict(self.make_spc('CH4_TS0'), self.entry('CH4_TS0', levels={'opt': self.FREQ}), '/abs')
        self.assertEqual(plain['levels']['opt'], {'method': 'wb97xd', 'basis': 'def2-tzvp'})
        self.assertEqual(ts_copy['levels']['opt'], {'method': 'wb97xd', 'basis': 'def2-svp'})

    def test_levels_are_null_where_nothing_was_recorded(self):
        """Test that an entry with no levels (an older restart), an empty one, or no entry at all exports all null"""
        for output_dict in (self.entry(), self.entry(levels=dict()), self.entry(levels=None), dict()):
            with self.subTest(output_dict=output_dict):
                result = _spc_to_dict(self.make_spc(), output_dict, '/abs')
                self.assertEqual(result['levels'], {key: None for key in ('opt', 'freq', 'sp', 'composite', 'irc')})

    def test_irc_level_is_exported_for_a_ts_only(self):
        """Test that the irc level is exported on a TS record and is null on a non-TS record"""
        levels = {'opt': self.OPT, 'irc': self.FREQ}
        ts = _spc_to_dict(self.make_spc('TS0', is_ts=True), self.entry('TS0', levels=levels), '/abs')
        species = _spc_to_dict(self.make_spc(), self.entry(levels=levels), '/abs')
        self.assertEqual(ts['levels']['irc'], {'method': 'wb97xd', 'basis': 'def2-svp'})
        self.assertIsNone(species['levels']['irc'])

    def test_a_level_stored_by_the_scheduler_exports_without_the_scheme_and_the_software(self):
        """Test the shape the scheduler stores for a solvation scheme level: no scheme, no deduced software"""
        level = Level(method='wb97xd', basis='def2-tzvp', software='gaussian', solvation_method='smd',
                      solvent='water', solvation_scheme_level=Level(method='b3lyp', basis='6-31g'))
        levels = dict()
        set_recorded_level(levels, 'sp', level)
        self.assertNotIn('solvation_scheme_level', levels['sp'])
        result = _spc_to_dict(self.make_spc(), self.entry(levels=levels), '/abs')
        self.assertEqual(result['levels']['sp'], {'method': 'wb97xd', 'basis': 'def2-tzvp', 'method_type': 'dft',
                                                  'solvation_method': 'smd', 'solvent': 'water'})

    def test_the_deduced_software_is_not_exported_in_a_recorded_level(self):
        """Test that a record's levels never state a software, whatever the stored level carries"""
        result = _spc_to_dict(self.make_spc(), self.entry(levels={'opt': self.OPT, 'sp': self.SP}), '/abs')
        for key in ('opt', 'sp'):
            self.assertNotIn('software', result['levels'][key])

    def test_an_irc_endpoint_species_names_its_ts_and_direction(self):
        """Test the endpoint markers of a species created from an IRC, and that <n> in the label is not the direction"""
        result = _spc_to_dict(self.make_spc('IRC_TS0_1', irc_label='TS0'),
                              self.entry('IRC_TS0_1', irc_direction='reverse'), '/abs')
        self.assertEqual(result['irc_endpoint_of'], 'TS0')
        self.assertEqual(result['irc_endpoint_direction'], 'reverse')

    def test_an_irc_endpoint_without_a_recorded_direction_has_a_null_direction(self):
        """Test that an endpoint restored from a restart with no recorded direction exports null, not a guess"""
        for entry in (self.entry('IRC_TS0_2'), self.entry('IRC_TS0_2', irc_direction=None),
                      self.entry('IRC_TS0_2', irc_direction='sideways')):
            with self.subTest(entry=entry):
                result = _spc_to_dict(self.make_spc('IRC_TS0_2', irc_label='TS0'), entry, '/abs')
                self.assertEqual(result['irc_endpoint_of'], 'TS0')
                self.assertIsNone(result['irc_endpoint_direction'])

    def test_an_ordinary_species_is_not_an_endpoint(self):
        """Test that a species with no irc_label has null markers, whatever a stale output entry says"""
        result = _spc_to_dict(self.make_spc(), self.entry(irc_direction='forward'), '/abs')
        self.assertIsNone(result['irc_endpoint_of'])
        self.assertIsNone(result['irc_endpoint_direction'])

    def test_a_ts_carries_no_endpoint_markers_although_its_irc_label_lists_endpoints(self):
        """Test that the TS's own irc_label (its endpoint labels) is not exported as irc_endpoint_of"""
        result = _spc_to_dict(self.make_spc('TS0', is_ts=True, irc_label='IRC_TS0_1 IRC_TS0_2'),
                              self.entry('TS0'), '/abs')
        self.assertNotIn('irc_endpoint_of', result)
        self.assertNotIn('irc_endpoint_direction', result)

    def test_a_stored_level_that_is_not_a_dict_exports_null(self):
        """Test that a corrupt stored level exports null rather than a schema-invalid stub"""
        result = _spc_to_dict(self.make_spc(), self.entry(levels={'opt': 'wb97xd/def2-tzvp', 'freq': 7}), '/abs')
        self.assertIsNone(result['levels']['opt'])
        self.assertIsNone(result['levels']['freq'])

    def test_the_adaptive_levels_header_uses_the_restart_list_form(self):
        """Test the header list form, the 'inf' bound, joined job types, and null for a non-adaptive run"""
        levels = {(1, 5): {('opt', 'freq'): Level(method='wb97xd', basis='def2-svp'),
                           ('sp',): Level(method='dlpno-ccsd(t)', basis='cc-pvtz')},
                  (6, 'inf'): {('opt', 'freq'): Level(method='b3lyp', basis='6-31g')}}
        result = adaptive_levels_as_list(levels, strip=LEVEL_DICT_STRIPPED_KEYS)
        self.assertEqual([entry['atom_range'] for entry in result], [[1, 5], [6, 'inf']])
        self.assertEqual(set(result[0]['levels']), {'opt freq', 'sp'})
        self.assertEqual(result[0]['levels']['opt freq']['method'], 'wb97xd')
        self.assertNotIn('repr', result[1]['levels']['opt freq'])
        self.assertIsNone(adaptive_levels_as_list(None))

    def test_the_writer_puts_the_adaptive_levels_in_the_header(self):
        """Test that write_output_yml writes adaptive_levels, and null when it is not given"""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        documents = dict()
        for name, adaptive in (('adaptive', {(1, 'inf'): {('opt',): Level(method='wb97xd', basis='def2-svp')}}),
                               ('plain', None)):
            with patch('arc.output._compute_point_groups', return_value={}), \
                    patch('arc.output._get_arkane_provenance', return_value=('3.3.0', 'abc123')), \
                    patch('arc.output.get_git_commit', return_value=('def456', '2026-01-01')):
                write_output_yml(project=name, project_directory=scratch, species_dict=dict(), reactions=[],
                                 output_dict=dict(), adaptive_levels=adaptive)
            documents[name] = read_yaml_file(os.path.join(scratch, 'output', 'output.yml'))
        self.assertEqual(documents['adaptive']['adaptive_levels'][0]['atom_range'], [1, 'inf'])
        self.assertIsNone(documents['plain']['adaptive_levels'])

    def test_a_stored_level_dict_is_a_valid_input_of_level_to_dict(self):
        """Test that _level_to_dict accepts the plain dict the scheduler stores"""
        self.assertEqual(_level_to_dict(self.SP), {'method': 'dlpno-ccsd(t)', 'basis': 'cc-pvtz', 'software': 'orca'})
        self.assertIsNone(_level_to_dict(dict()))
        self.assertEqual(_recorded_level_to_dict(self.SP), {'method': 'dlpno-ccsd(t)', 'basis': 'cc-pvtz'})


class TestIsDelocalisedRotor(unittest.TestCase):
    """Tests for ``_is_delocalised_rotor``."""

    def test_a_one_dimensional_rotor(self):
        """The pivot pair is looked up in either order"""
        self.assertIs(_is_delocalised_rotor([2, 1], {(1, 2)}), True)
        self.assertIs(_is_delocalised_rotor([2, 3], {(1, 2)}), False)
        self.assertIs(_is_delocalised_rotor((1, 2), {(1, 2)}), True)

    def test_a_multi_dimensional_rotor(self):
        """Any of its pivot pairs"""
        self.assertIs(_is_delocalised_rotor([[3, 4], [2, 1]], {(1, 2)}), True)
        self.assertIs(_is_delocalised_rotor([[3, 4], [4, 5]], {(1, 2)}), False)

    def test_unknown(self):
        """Unknown multiple bonds, and pivots that are not pairs of atom indices"""
        self.assertIsNone(_is_delocalised_rotor([1, 2], None))
        for pivots in (None, [], [1], [1, 2, 3], ['a', 'b'], [[1, 2], [3]], 'ab', [1.0, 2.0]):
            with self.subTest(pivots=pivots):
                self.assertIsNone(_is_delocalised_rotor(pivots, {(1, 2)}))


class TestRingAndRotorKeys(unittest.TestCase):
    """Tests for the ``is_cyclic`` and ``internal_rotors`` keys and the ``delocalised`` rotor marks, one species per
    case."""

    NOT_SEARCHED = {'searched': False, 'identified': None, 'delocalised': None, 'succeeded': None, 'failed': None,
                    'not_run': None}

    def setUp(self):
        self.project_directory = tempfile.mkdtemp(prefix='arc_ring_rotor_keys_')
        self.addCleanup(shutil.rmtree, self.project_directory, ignore_errors=True)

    def record(self, spc: ARCSpecies, converged: bool = True) -> dict:
        """The species record the writer builds for ``spc``, converged with statmech data unless asked otherwise."""
        if converged:
            spc.final_xyz = spc.get_xyz()
            spc.e_elect = -105236.6
            spc.e0 = -105136.6
            spc.freqs = [1300.0, 1500.0]
            spc.optical_isomers = 1
            spc.external_symmetry = 1
            spc._is_linear = False
        output_dict = {spc.label: {'convergence': converged, 'paths': {}, 'job_types': {'opt': converged}}}
        return _spc_to_dict(spc, output_dict, self.project_directory, rotors_requested=True)

    def searched_species(self, label: str, smiles: str, successes: tuple = ()) -> ARCSpecies:
        """A species whose rotor search ran, its rotors given the ``successes`` in order."""
        spc = ARCSpecies(label=label, smiles=smiles)
        spc.determine_rotors()
        for rotor, success in zip(spc.rotors_dict.values(), successes):
            rotor['success'] = success
        return spc

    @staticmethod
    def searched(identified: int, delocalised: int | None, succeeded=None, failed=None, not_run=None) -> dict:
        """The ``internal_rotors`` record of a searched species."""
        return {'searched': True, 'identified': identified, 'delocalised': delocalised, 'succeeded': succeeded,
                'failed': failed, 'not_run': not_run}

    def assert_counts_match_statmech(self, record: dict) -> None:
        """
        The counts equal the lengths of the statmech rotor lists of the same record, and ``delocalised`` the number
        of their entries marked delocalised, never more than ``identified``.
        """
        rotors, statmech = record['internal_rotors'], record['statmech']
        self.assertEqual(rotors['succeeded'], len(statmech['torsions']))
        self.assertEqual(rotors['failed'], len(statmech['rejected_torsions']))
        self.assertEqual(rotors['not_run'], len(statmech['unresolved_torsions']))
        self.assertEqual(rotors['identified'], rotors['succeeded'] + rotors['failed'] + rotors['not_run'])
        marks = [entry['delocalised'] for key in ('torsions', 'rejected_torsions', 'unresolved_torsions')
                 for entry in statmech[key]]
        self.assertEqual(rotors['delocalised'], None if None in marks else marks.count(True))
        if rotors['delocalised'] is not None:
            self.assertLessEqual(rotors['delocalised'], rotors['identified'])

    @staticmethod
    def delocalised_marks(record: dict) -> dict:
        """The ``delocalised`` mark of every rotor of the record's statmech lists, keyed by its pivot atoms."""
        statmech = record['statmech']
        return {tuple(entry['pivot_atoms']): entry['delocalised']
                for key in ('torsions', 'rejected_torsions', 'unresolved_torsions') for entry in statmech[key]}

    def test_no_ring_and_no_rotor(self):
        """Methane: searched, no rotor found"""
        record = self.record(self.searched_species('CH4', 'C'))
        self.assertIs(record['is_cyclic'], False)
        self.assertEqual(record['internal_rotors'], self.searched(0, 0, 0, 0, 0))
        self.assert_counts_match_statmech(record)

    def test_rotors_with_one_succeeded(self):
        """Ethanol with one rotor scanned and one without a result"""
        record = self.record(self.searched_species('ethanol', 'CCO', successes=(True, None)))
        self.assertIs(record['is_cyclic'], False)
        self.assertEqual(record['internal_rotors'], self.searched(2, 0, 1, 0, 1))
        self.assert_counts_match_statmech(record)

    def test_rotors_all_failed(self):
        """Ethanol with both rotors rejected"""
        record = self.record(self.searched_species('ethanol', 'CCO', successes=(False, False)))
        self.assertEqual(record['internal_rotors'], self.searched(2, 0, 0, 2, 0))
        self.assert_counts_match_statmech(record)

    def test_rotors_found_and_none_run(self):
        """Ethanol whose rotors were found and never scanned"""
        record = self.record(self.searched_species('ethanol', 'CCO'))
        self.assertEqual(record['internal_rotors'], self.searched(2, 0, 0, 0, 2))
        self.assert_counts_match_statmech(record)

    def test_a_multi_dimensional_rotor_counts_as_one(self):
        """An ND rotor is one rotors_dict entry, and one torsion"""
        spc = ARCSpecies(label='ethanol', smiles='CCO', directed_rotors={'brute_force_sp': [['all']]})
        spc.determine_rotors()
        self.assertEqual(len(spc.rotors_dict), 1)
        self.assertEqual(spc.rotors_dict[0]['dimensions'], 2)
        spc.rotors_dict[0]['success'] = True
        record = self.record(spc)
        self.assertEqual(record['internal_rotors'], self.searched(1, 0, 1, 0, 0))
        self.assertEqual([torsion['dimension'] for torsion in record['statmech']['torsions']], [2])
        self.assertEqual([torsion['delocalised'] for torsion in record['statmech']['torsions']], [False])

    def test_a_ring_and_no_rotor(self):
        """Benzene: a ring, searched, no rotor found"""
        record = self.record(self.searched_species('benzene', 'c1ccccc1'))
        self.assertIs(record['is_cyclic'], True)
        self.assertEqual(record['internal_rotors'], self.searched(0, 0, 0, 0, 0))
        self.assert_counts_match_statmech(record)

    def test_a_ring_and_rotors(self):
        """Toluene: a ring and its methyl rotor"""
        record = self.record(self.searched_species('toluene', 'Cc1ccccc1', successes=(True,)))
        self.assertIs(record['is_cyclic'], True)
        self.assertEqual(record['internal_rotors'], self.searched(1, 0, 1, 0, 0))
        self.assert_counts_match_statmech(record)

    def test_atoms_and_rotor_free_species_are_searched(self):
        """H, OH, H2O and CH4: searched with no rotor, whether or not determine_rotors() ran, and after a restore"""
        for label, smiles in (('H', '[H]'), ('OH', '[OH]'), ('H2O', 'O'), ('CH4', 'C')):
            for searched in (True, False):
                with self.subTest(label=label, determine_rotors=searched):
                    spc = ARCSpecies(label=label, smiles=smiles)
                    if searched:
                        spc.determine_rotors()
                    restored = ARCSpecies(species_dict=spc.as_dict())
                    for species in (spc, restored):
                        record = self.record(species, converged=label != 'H')
                        self.assertEqual(record['internal_rotors'], self.searched(0, 0, 0, 0, 0))

    def test_a_species_restored_from_a_restart_dict_states_the_search_of_its_graph(self):
        """CH4 and ethanol restored from restart dicts with an empty or no rotors_dict state the search of a graph"""
        methane = ARCSpecies(label='CH4', smiles='C')
        methane.determine_rotors()
        without_rotors_dict = {key: value for key, value in methane.as_dict().items() if key != 'rotors_dict'}
        for old in (methane.as_dict(), without_rotors_dict):
            with self.subTest(keys=sorted(old)):
                self.assertEqual(self.record(ARCSpecies(species_dict=old))['internal_rotors'],
                                 self.searched(0, 0, 0, 0, 0))
        old = ARCSpecies(label='ethanol', smiles='CCO').as_dict()
        self.assertEqual(self.record(ARCSpecies(species_dict=old))['internal_rotors'], self.searched(2, 0))

    def test_a_species_whose_rotors_were_never_determined_states_the_search_of_its_graph(self):
        """Ethanol without determine_rotors(): the rotors are counted, their scan outcomes are null"""
        record = self.record(ARCSpecies(label='ethanol', smiles='CCO'))
        self.assertIs(record['is_cyclic'], False)
        self.assertEqual(record['internal_rotors'], self.searched(2, 0))
        self.assertEqual(record['statmech']['unresolved_torsions'], [])

    def test_a_species_marked_to_skip_rotor_scans_states_the_search_of_its_graph(self):
        """A None rotors_dict skips the scans, not the search"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        spc.rotors_dict = None
        spc.determine_rotors()
        self.assertIsNone(spc.rotors_dict)
        record = self.record(spc)
        self.assertEqual(record['internal_rotors'], self.searched(2, 0))
        self.assertIsNone(spc.rotors_dict)
        rotor_free = ARCSpecies(label='H2O', smiles='O')
        rotor_free.rotors_dict = None
        self.assertEqual(self.record(rotor_free)['internal_rotors'], self.searched(0, 0, 0, 0, 0))

    def test_a_species_loaded_from_an_arkane_yaml_states_the_search_of_its_graph(self):
        """N4H6 from an Arkane YAML file: no scans, three rotors on its graph"""
        spc = ARCSpecies(yml_path=os.path.join(ARC_TESTING_PATH, 'yml_testing', 'N4H6.yml'))
        self.assertIsNotNone(spc.mol)
        record = self.record(spc)
        self.assertIs(record['statmech']['rotor_scans_enabled'], False)
        self.assertEqual(record['internal_rotors'], self.searched(3, 0))

    def test_an_irc_endpoint_states_the_search_of_its_graph(self):
        """An IRC endpoint built as the Scheduler builds it: no scans, the rotors of the graph perceived from it"""
        xyz = ARCSpecies(label='ethanol', smiles='CCO').get_xyz()
        spc = ARCSpecies(label='IRC_TS0_1', xyz=xyz, irc_label='TS0', compute_thermo=False, multiplicity=1, charge=0)
        record = self.record(spc)
        self.assertIs(record['statmech']['rotor_scans_enabled'], False)
        self.assertEqual(record['internal_rotors'], self.searched(2, 0))

    def test_rotors_on_a_bond_that_is_double_in_another_resonance_structure_are_delocalised(self):
        """Allyl and benzyl rotors are delocalised; the ethane and 1,3-butadiene ones are not"""
        for label, smiles, delocalised in (('allyl', '[CH2]C=C', 1), ('benzyl', '[CH2]c1ccccc1', 1),
                                           ('ethane', 'CC', 0), ('butadiene', 'C=CC=C', 0)):
            with self.subTest(label=label):
                record = self.record(self.searched_species(label, smiles, successes=(True,)))
                self.assertEqual(record['internal_rotors'], self.searched(1, delocalised, 1, 0, 0))
                self.assertEqual([torsion['delocalised'] for torsion in record['statmech']['torsions']],
                                 [bool(delocalised)])

    def test_each_statmech_list_marks_its_delocalised_rotors(self):
        """Pent-2-enyl: the two rotors of its allylic system are delocalised, the two of its ethyl group are not"""
        record = self.record(self.searched_species('pentenyl', '[CH2]C=CCC', successes=(True, False, None, None)))
        self.assertEqual(record['internal_rotors'], self.searched(4, 2, 1, 1, 2))
        self.assertEqual(self.delocalised_marks(record), {(1, 2): True, (3, 4): False, (4, 5): False, (2, 3): True})

    def test_a_delocalised_rotor_is_marked_in_each_statmech_list(self):
        """Pent-2-enyl with a delocalised rotor rejected, one unresolved and the ethyl rotors treated"""
        record = self.record(self.searched_species('pentenyl', '[CH2]C=CCC', successes=(False, True, True, None)))
        self.assertEqual(record['internal_rotors'], self.searched(4, 2, 2, 1, 1))
        statmech = record['statmech']
        self.assertEqual([(entry['pivot_atoms'], entry['delocalised']) for entry in statmech['rejected_torsions']],
                         [([1, 2], True)])
        self.assertEqual([(entry['pivot_atoms'], entry['delocalised']) for entry in statmech['unresolved_torsions']],
                         [([2, 3], True)])
        self.assertEqual([(entry['pivot_atoms'], entry['delocalised']) for entry in statmech['torsions']],
                         [([3, 4], False), ([4, 5], False)])
        self.assert_counts_match_statmech(record)

    def test_an_ion_states_no_delocalisation(self):
        """The allyl cation, the benzyl anion and the acetaldehyde enolate; the glycine zwitterion is neutral"""
        for label, smiles in (('allyl_cation', '[CH2+]C=C'), ('benzyl_anion', '[CH2-]c1ccccc1'),
                              ('acetaldehyde_enolate', '[CH2-]C=O')):
            with self.subTest(label=label):
                record = self.record(self.searched_species(label, smiles, successes=(True,)))
                self.assertEqual(record['internal_rotors'], self.searched(1, None, 1, 0, 0))
                self.assertEqual(self.delocalised_marks(record), {(1, 2): None})
        record = self.record(self.searched_species('glycine_zwitterion', '[NH3+]CC(=O)[O-]', successes=(True, False)))
        self.assertEqual(record['charge'], 0)
        self.assertEqual(record['internal_rotors'], self.searched(2, 0, 1, 1, 0))
        self.assertEqual(self.delocalised_marks(record), {(1, 2): False, (2, 3): False})

    def test_the_resonance_structures_are_generated_once_per_species(self):
        """One generation serves the record and its three statmech lists"""
        spc = self.searched_species('pentenyl', '[CH2]C=CCC', successes=(False, True, True, None))
        with patch('arc.species.species.generate_resonance_structures_safely',
                   wraps=generate_resonance_structures_safely) as generate:
            record = self.record(spc)
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(record['internal_rotors']['delocalised'], 2)

    def test_a_failing_resonance_generation_states_an_unknown_delocalisation(self):
        """An error while generating the resonance structures is logged, and the record is still written"""
        spc = self.searched_species('allyl', '[CH2]C=C', successes=(None,))
        with patch('arc.species.species.generate_resonance_structures_safely', side_effect=KeyError('atom')):
            with self.assertLogs('arc', level='WARNING') as logs:
                record = self.record(spc)
        self.assertEqual(record['internal_rotors'], self.searched(1, None, 0, 0, 1))
        self.assertEqual(self.delocalised_marks(record), {(1, 2): None})
        self.assertIn('Could not generate the resonance structures of allyl', '\n'.join(logs.output))

    def test_a_memory_error_while_searching_the_rotors_propagates(self):
        """A MemoryError is not turned into an unsearched species"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        with patch.object(ARCSpecies, 'search_rotors', side_effect=MemoryError()), self.assertRaises(MemoryError):
            self.record(spc)

    def test_a_rotor_free_ion_states_no_delocalisation(self):
        """Hydroxide and ammonium have no rotor, and no delocalised count; water and methane state 0"""
        for label, smiles, delocalised in (('hydroxide', '[OH-]', None), ('ammonium', '[NH4+]', None),
                                           ('water', 'O', 0), ('methane', 'C', 0)):
            with self.subTest(label=label):
                record = self.record(self.searched_species(label, smiles))
                self.assertEqual(record['internal_rotors'], self.searched(0, delocalised, 0, 0, 0))

    def test_a_memory_error_while_generating_the_resonance_structures_propagates(self):
        """Only a MemoryError is not turned into an unknown delocalisation"""
        spc = self.searched_species('allyl', '[CH2]C=C', successes=(None,))
        with patch('arc.species.species.generate_resonance_structures_safely', side_effect=MemoryError()):
            with self.assertRaises(MemoryError):
                self.record(spc)

    def test_a_species_whose_rotors_were_not_determined_counts_its_delocalised_rotors(self):
        """Allyl marked to skip rotor scans"""
        spc = ARCSpecies(label='allyl', smiles='[CH2]C=C')
        spc.rotors_dict = None
        self.assertEqual(self.record(spc)['internal_rotors'], self.searched(1, 1))

    def test_a_monoatomic_species(self):
        """Argon: searched, no rotor, no statmech block"""
        record = self.record(self.searched_species('Ar', '[Ar]'))
        self.assertIs(record['is_cyclic'], False)
        self.assertEqual(record['internal_rotors'], self.searched(0, 0, 0, 0, 0))
        self.assertIsNone(record['statmech'])

    def test_a_species_without_a_graph(self):
        """No 2D graph: is_cyclic is null and nothing is searched"""
        spc = ARCSpecies(label='ethanol', smiles='CCO')
        spc.mol, spc.mol_list = None, None
        with self.assertLogs('arc', level='ERROR'):
            spc.determine_rotors()
        record = self.record(spc, converged=False)
        self.assertIsNone(record['is_cyclic'])
        self.assertEqual(record['internal_rotors'], self.NOT_SEARCHED)

    def test_an_unconverged_species_states_its_search(self):
        """The keys do not depend on convergence"""
        record = self.record(self.searched_species('ethanol', 'CCO', successes=(False,)), converged=False)
        self.assertIsNone(record['statmech'])
        self.assertEqual(record['internal_rotors'], self.searched(2, 0, 0, 1, 1))

    def ts_record(self, ts: ARCSpecies) -> dict:
        """The TS record the writer builds for ``ts``, unconverged."""
        return _spc_to_dict(ts, {ts.label: {'convergence': False, 'paths': {}, 'job_types': {}}},
                            self.project_directory)

    def test_a_transition_state_with_a_perceived_graph_is_not_searched(self):
        """A TS has no ring flag, and states no search, whether or not its rotors were determined"""
        ts = ARCSpecies(label='TS0', is_ts=True, xyz=ARCSpecies(label='x', smiles='CCO').get_xyz())
        self.assertIsNotNone(ts.mol)
        record = self.ts_record(ts)
        self.assertNotIn('is_cyclic', record)
        self.assertEqual(record['internal_rotors'], self.NOT_SEARCHED)
        ts.determine_rotors()
        self.assertEqual(len(ts.rotors_dict), 2)
        self.assertEqual(self.ts_record(ts)['internal_rotors'], self.NOT_SEARCHED)

    def test_a_transition_state_without_a_graph_is_not_searched(self):
        """A TS ARC holds no 2D graph of"""
        ts = ARCSpecies(label='TS0', is_ts=True)
        self.assertIsNone(ts.mol)
        self.assertEqual(self.ts_record(ts)['internal_rotors'], self.NOT_SEARCHED)


class TestIrcAndCompositeEssPrograms(unittest.TestCase):
    """Tests for the ``irc`` and ``composite`` keys of ``ess_versions`` and ``ess_software``, and ``composite_*``."""

    gaussian_log = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
    orca_log = os.path.join(ARC_TESTING_PATH, 'orca_example_opt.log')

    def test_irc_logs_that_agree_state_the_program_and_banner(self):
        """Both IRC logs from one program export that program and banner under ``irc``"""
        paths = {'irc': [self.gaussian_log, self.gaussian_log]}
        self.assertEqual(_get_ess_software(paths, '/dummy'), {'irc': 'gaussian'})
        self.assertIn('Gaussian 09', _get_ess_versions(paths, '/dummy')['irc'])

    def test_irc_logs_that_disagree_state_nothing(self):
        """Two IRC logs from different programs cannot be stated as one program, so ``irc`` is absent"""
        paths = {'irc': [self.gaussian_log, self.orca_log], 'geo': self.gaussian_log}
        self.assertEqual(_get_ess_software(paths, '/dummy'), {'opt': 'gaussian'})
        self.assertEqual(list(_get_ess_versions(paths, '/dummy')), ['opt'])

    def test_irc_logs_with_different_banners_state_no_version_but_the_program(self):
        """Two logs of one program at different versions agree on the program and not on the banner"""
        paths = {'irc': [self.gaussian_log, self.gaussian_log]}
        with patch('arc.output.parse_ess_version', side_effect=['Gaussian 09, Revision D.01',
                                                                   'Gaussian 16, Revision C.01']), \
                patch('arc.output._abs_existing_path', side_effect=lambda path, _: path):
            self.assertIsNone(_get_ess_versions({'irc': ['/a.log', '/b.log']}, '/dummy'))
        self.assertEqual(_get_ess_software(paths, '/dummy'), {'irc': 'gaussian'})

    def test_a_missing_irc_log_leaves_the_program_unstated(self):
        """One recorded IRC log that cannot be read leaves ``irc`` absent, since the pair is not known to agree"""
        paths = {'irc': [self.gaussian_log, '/nonexistent.log']}
        self.assertIsNone(_get_ess_software(paths, '/dummy'))
        self.assertIsNone(_get_ess_versions(paths, '/dummy'))

    def test_a_single_irc_log_states_its_program(self):
        """A run with one IRC log exports it"""
        self.assertEqual(_get_ess_software({'irc': [self.orca_log]}, '/dummy'), {'irc': 'orca'})

    def test_every_exported_irc_log_counts(self):
        """``irc`` covers every IRC log the record exports, so a third log from another program leaves it absent"""
        paths = {'irc': [self.gaussian_log, self.gaussian_log, self.orca_log]}
        self.assertIsNone(_get_ess_software(paths, '/dummy'))
        paths = {'irc': [self.gaussian_log, self.gaussian_log, self.gaussian_log]}
        self.assertEqual(_get_ess_software(paths, '/dummy'), {'irc': 'gaussian'})

    def test_composite_log_states_its_program(self):
        """A composite run's only log is exported under ``composite``"""
        paths = {'composite': self.gaussian_log}
        self.assertEqual(_get_ess_software(paths, '/dummy'), {'composite': 'gaussian'})
        self.assertIn('Gaussian', _get_ess_versions(paths, '/dummy')['composite'])

    def test_composite_log_and_input_are_exported_and_null_for_a_non_composite_run(self):
        """``composite_log`` and ``composite_input`` come from ``paths['composite']`` and are null otherwise"""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        calc_dir = os.path.join(scratch, 'calcs', 'Species', 'CH4', 'composite')
        os.makedirs(calc_dir)
        shutil.copyfile(self.gaussian_log, os.path.join(calc_dir, 'output.out'))
        with open(os.path.join(calc_dir, 'input.gjf'), 'w') as f:
            f.write('#p cbs-qb3\n')
        spc = TestSpcToDict._make_spc_mock(self)
        composite = _spc_to_dict(spc, {'CH4': {'convergence': True, 'job_types': {},
                                               'paths': {'composite': os.path.join(calc_dir, 'output.out')}}},
                                 scratch)
        self.assertEqual(composite['composite_log'], os.path.join('calcs', 'Species', 'CH4', 'composite', 'output.out'))
        self.assertEqual(composite['composite_input'], os.path.join('calcs', 'Species', 'CH4', 'composite', 'input.gjf'))
        self.assertEqual(composite['ess_software'], {'composite': 'gaussian'})
        plain = _spc_to_dict(spc, {'CH4': {'convergence': True, 'job_types': {}, 'paths': {'composite': ''}}}, scratch)
        self.assertIsNone(plain['composite_log'])
        self.assertIsNone(plain['composite_input'])
        os.remove(os.path.join(calc_dir, 'input.gjf'))
        no_deck = _spc_to_dict(spc, {'CH4': {'convergence': True, 'job_types': {},
                                             'paths': {'composite': os.path.join(calc_dir, 'output.out')}}}, scratch)
        self.assertIsNone(no_deck['composite_input'])
        self.assertIsNotNone(no_deck['composite_log'])


class TestIrcLogLevels(unittest.TestCase):
    """Tests for the TS-only ``irc_log_levels``."""

    FORWARD = {'method': 'wb97xd', 'basis': 'def2-svp', 'software': 'gaussian', 'repr': 'wb97xd/def2svp'}
    REVERSE = {'method': 'b3lyp', 'basis': '6-31g', 'software': 'gaussian'}

    def _ts(self, **paths):
        spc = TestSpeciesLevelsAndIrcEndpoints.make_spc(self, 'TS0', is_ts=True)
        entry = {'TS0': {'convergence': True, 'job_types': {}, 'paths': paths}}
        return _spc_to_dict(spc, entry, '/abs')

    make_spc = TestSpeciesLevelsAndIrcEndpoints.make_spc

    def test_each_log_keeps_its_own_level_without_the_software(self):
        """Two IRC logs at different levels export both, where ``levels.irc`` is null for the pair"""
        result = self._ts(irc=['/abs/f.log', '/abs/r.log'], irc_levels=[self.FORWARD, self.REVERSE])
        self.assertEqual(result['irc_log_levels'], [{'method': 'wb97xd', 'basis': 'def2-svp'},
                                                    {'method': 'b3lyp', 'basis': '6-31g'}])

    def test_the_list_is_in_lockstep_with_the_logs(self):
        """A level not recorded (a restart) is null and the list is as long as ``irc_logs``"""
        self.assertEqual(self._ts(irc=['/abs/f.log', '/abs/r.log'], irc_levels=[self.FORWARD])['irc_log_levels'],
                         [{'method': 'wb97xd', 'basis': 'def2-svp'}, None])
        self.assertEqual(self._ts(irc=['/abs/f.log'])['irc_log_levels'], [None])
        self.assertEqual(self._ts()['irc_log_levels'], [])
        self.assertEqual(self._ts(irc=['/abs/f.log'], irc_levels=['wb97xd/def2svp'])['irc_log_levels'], [None])

    def test_a_species_record_has_no_irc_log_levels(self):
        """The key is TS-only"""
        result = _spc_to_dict(TestSpeciesLevelsAndIrcEndpoints.make_spc(self), {}, '/abs')
        self.assertNotIn('irc_log_levels', result)

    def test_the_recorder_keeps_the_list_aligned_with_the_irc_paths(self):
        """``set_recorded_irc_log_level`` appends one entry per log, padding entries for logs recorded without one"""
        paths = {'irc': ['f.log']}
        set_recorded_irc_log_level(paths, Level(method='wb97xd', basis='def2svp', software='gaussian',
                                                solvation_scheme_level=Level(method='b3lyp', basis='6-31g')))
        self.assertEqual(len(paths['irc_levels']), 1)
        self.assertEqual(paths['irc_levels'][0]['method'], 'wb97xd')
        self.assertNotIn('solvation_scheme_level', paths['irc_levels'][0])
        paths['irc'].append('r.log')
        set_recorded_irc_log_level(paths, None)
        self.assertEqual([bool(level) for level in paths['irc_levels']], [True, False])
        late = {'irc': ['f.log', 'r.log']}
        set_recorded_irc_log_level(late, Level(method='b3lyp', basis='6-31g'))
        self.assertEqual([bool(level) for level in late['irc_levels']], [False, True])


class TestEssInputOptions(unittest.TestCase):
    """Tests for the per-record ``ess_input_options`` and the TS-only ``irc_log_input_options``."""

    ROUTE = '#P opt=(calcfc) wb97xd/def2tzvp integral=(grid=ultrafine, Acc2E=12, dkh2) scf=(tight)'
    ORCA = '!uHF dlpno-ccsd(t) cc-pvtz cc-pvtz/c tightpno tightscf\n!sp\n%scf\nMaxIter 999\nend'
    IRC_FORWARD = '#P irc=(CalcAll,forward,maxpoints=50,stepsize=7) wb97xd/def2svp'
    IRC_REVERSE = '#P irc=(CalcAll,reverse,maxpoints=50,stepsize=7) wb97xd/def2svp'

    make_spc = TestSpeciesLevelsAndIrcEndpoints.make_spc
    entry = TestSpeciesLevelsAndIrcEndpoints.entry

    def test_the_recorded_options_are_exported_beside_ess_software(self):
        """Every job key is present, a recorded value is exported verbatim, and the key follows ess_software"""
        result = _spc_to_dict(self.make_spc(), self.entry(input_options={'opt': self.ROUTE, 'sp': self.ORCA}), '/abs')
        self.assertEqual(result['ess_input_options'],
                         {'opt': self.ROUTE, 'freq': None, 'sp': self.ORCA, 'composite': None})
        keys = list(result)
        self.assertEqual(keys.index('ess_input_options'), keys.index('ess_software') + 1)

    def test_the_options_are_null_where_nothing_was_recorded(self):
        """An entry without options (an older run or restart), an empty one, or no entry exports all null"""
        for output_dict in (self.entry(), self.entry(input_options=dict()), self.entry(input_options=None), dict(),
                            self.entry(input_options={'opt': '', 'freq': ['#P freq']})):
            with self.subTest(output_dict=output_dict):
                result = _spc_to_dict(self.make_spc(), output_dict, '/abs')
                self.assertEqual(result['ess_input_options'],
                                 {key: None for key in ('opt', 'freq', 'sp', 'composite')})

    def test_irc_options_are_not_a_key_of_ess_input_options(self):
        """IRC options are stated per log only, so ess_input_options has no irc key on any record"""
        options = {'opt': self.ROUTE, 'irc': self.IRC_FORWARD}
        for spc in (self.make_spc('TS0', is_ts=True), self.make_spc()):
            result = _spc_to_dict(spc, self.entry(spc.label, input_options=options), '/abs')
            self.assertEqual(list(result['ess_input_options']), ['opt', 'freq', 'sp', 'composite'])

    def test_each_irc_log_keeps_its_own_options_in_lockstep(self):
        """irc_log_input_options follows irc_logs, padding a log recorded without options with null"""
        spc = self.make_spc('TS0', is_ts=True)
        for paths, expected in ((dict(irc=['/abs/f.log', '/abs/r.log'],
                                      irc_input_options=[self.IRC_FORWARD, self.IRC_REVERSE]),
                                 [self.IRC_FORWARD, self.IRC_REVERSE]),
                                (dict(irc=['/abs/f.log', '/abs/r.log'], irc_input_options=[self.IRC_FORWARD]),
                                 [self.IRC_FORWARD, None]),
                                (dict(irc=['/abs/f.log']), [None]),
                                (dict(irc=['/abs/f.log'], irc_input_options=[{'opt': 'x'}]), [None]),
                                (dict(), [])):
            with self.subTest(paths=paths):
                result = _spc_to_dict(spc, {'TS0': {'convergence': True, 'job_types': {}, 'paths': paths}}, '/abs')
                self.assertEqual(result['irc_log_input_options'], expected)
        self.assertNotIn('irc_log_input_options', _spc_to_dict(self.make_spc(), {}, '/abs'))

    def test_the_options_are_exported_for_an_unconverged_species(self):
        """The options are recorded, not read from a log, so they are exported whatever the convergence"""
        output_dict = {'CH4': {'convergence': False, 'paths': {}, 'job_types': {},
                               'input_options': {'opt': self.ROUTE}}}
        result = _spc_to_dict(self.make_spc(), output_dict, '/abs')
        self.assertEqual(result['ess_input_options']['opt'], self.ROUTE)


class TestGsmLevel(unittest.TestCase):
    """Tests for the header ``gsm_level`` and the ``gsm`` program key, both read from archived xtb outputs."""

    BANNER = """      -----------------------------------------------------------
     |                           x T B                           |
      -----------------------------------------------------------

   * xtb version 6.5.1 (b24c23e) compiled by 'conda@728c89f4b128' on 2022-07-12

           -------------------------------------------------
          |                Calculation Setup                |
           -------------------------------------------------

          program call               : xtb orcain1.in.xyz --grad {flags}
          coordinate file            : orcain1.in.xyz
"""
    GFN2 = "          :  Hamiltonian                  GFN2-xTB          :\n"
    GFN1 = "          :  Hamiltonian                  GFN1-xTB          :\n"

    def _run(self, *xtbouts, multiplicity=1, charge=0):
        """A project holding a GSM stringfile with the given xtb output texts archived beside it."""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        os.makedirs(os.path.join(scratch, 'gsm', 'gsm_node_outputs'))
        for index, text in enumerate(xtbouts):
            with open(os.path.join(scratch, 'gsm', 'gsm_node_outputs', f'{index}.xtbout'), 'w') as f:
                f.write(text)
        with open(os.path.join(scratch, 'gsm', 'stringfile.xyz0000'), 'w') as f:
            f.write('string\n')
        record = {'gsm_log': 'gsm/stringfile.xyz0000', 'charge': charge, 'multiplicity': multiplicity}
        return scratch, record

    def _out(self, flags='--gfn 2 --chrg 0 --uhf 0', hamiltonian=None):
        return self.BANNER.format(flags=flags) + (hamiltonian or self.GFN2)

    def test_stated_when_every_archived_output_shows_gfn2_and_the_records_charge_and_spin(self):
        """Neutral singlet, anion and doublet records each match the charge and spin xtb was called with, and a
        call without ``--uhf`` is xtb's default of zero unpaired electrons"""
        for flags, charge, multiplicity in (('--gfn 2 --chrg 0 --uhf 0', 0, 1), ('--gfn 2 --chrg -1 --uhf 0', -1, 1),
                                            ('--gfn 2 --chrg 0 --uhf 1', 0, 2), ('--chrg 0', 0, 1)):
            with self.subTest(flags=flags):
                scratch, record = self._run(self._out(flags), self._out(flags), multiplicity=multiplicity,
                                            charge=charge)
                self.assertEqual(_state_gsm_provenance([record], scratch), {'method': 'gfn2', 'software': 'xtb'})

    def test_null_for_a_run_started_before_the_method_charge_and_spin_were_staged(self):
        """A pre-fix run (charge 0, no --uhf) is null for a doublet or an anion, whatever ograd is staged locally now"""
        for charge, multiplicity in ((0, 2), (-1, 1)):
            with self.subTest(charge=charge, multiplicity=multiplicity):
                scratch, record = self._run(self._out('--chrg 0'), charge=charge, multiplicity=multiplicity)
                self.assertIsNone(_state_gsm_provenance([record], scratch))

    def test_null_when_any_output_differs_or_nothing_was_archived(self):
        """One output with another Hamiltonian, charge or spin, or no archived output at all, states nothing"""
        good = self._out()
        for outputs in ((good, self._out(hamiltonian=self.GFN1)), (good, self._out('--gfn 2 --chrg 1 --uhf 0')),
                        (good, self._out('--gfn 2 --chrg 0 --uhf 1')), ()):
            with self.subTest(outputs=outputs):
                scratch, record = self._run(*outputs)
                self.assertIsNone(_state_gsm_provenance([record], scratch))

    def test_null_without_a_gsm_log_or_when_any_gsm_log_fails(self):
        """No GSM log gives null, and two GSM logs both need their outputs to match"""
        scratch, record = self._run(self._out())
        self.assertIsNone(_state_gsm_provenance([{'gsm_log': None}, {}], scratch))
        os.makedirs(os.path.join(scratch, 'other'))
        self.assertIsNone(_state_gsm_provenance([record, dict(record, gsm_log='other/stringfile.xyz0000')], scratch))

    def test_the_program_and_version_are_the_ones_the_outputs_state(self):
        """A converged record names xtb and the banner only when every output agrees, and an unconverged one states
        none"""
        scratch, record = self._run(self._out(), self._out())
        record['converged'] = True
        _state_gsm_provenance([record], scratch)
        self.assertEqual(record['ess_software'], {'gsm': 'xtb'})
        self.assertEqual(record['ess_versions'],
                         {'gsm': "xtb version 6.5.1 (b24c23e) compiled by 'conda@728c89f4b128' on 2022-07-12"})
        scratch, record = self._run(self._out(), self._out().replace('6.5.1', '6.6.0'))
        record['converged'] = True
        _state_gsm_provenance([record], scratch)
        self.assertEqual(record['ess_software'], {'gsm': 'xtb'})
        self.assertNotIn('ess_versions', record)
        scratch, record = self._run()
        record['converged'] = True
        _state_gsm_provenance([record], scratch)
        self.assertNotIn('ess_software', record)
        self.assertNotIn('ess_versions', record)
        scratch, record = self._run(self._out())
        record['converged'] = False
        _state_gsm_provenance([record], scratch)
        self.assertNotIn('ess_software', record)

    def test_the_outputs_are_read_once_per_gsm_log(self):
        """The program, the version and the level come from a single read of each archived output"""
        scratch, record = self._run(self._out(), self._out())
        record['converged'] = True
        with patch('arc.output._parse_gsm_xtbout', wraps=_parse_gsm_xtbout) as parse:
            level = _state_gsm_provenance([record], scratch)
        self.assertEqual(level, {'method': 'gfn2', 'software': 'xtb'})
        self.assertEqual(parse.call_count, 2)

    def test_a_converged_ts_record_carries_the_gsm_program_keys(self):
        """The TS record's ess_software and ess_versions gain ``gsm``; without outputs they stay as they were"""
        scratch, record = self._run(self._out())
        spc = TestSpeciesLevelsAndIrcEndpoints.make_spc(self, 'TS0', is_ts=True)
        entry = {'TS0': {'convergence': True, 'job_types': {}, 'paths': {'gsm': os.path.join(scratch, 'gsm', 'stringfile.xyz0000')}}}
        result = _spc_to_dict(spc, entry, scratch)
        self.assertNotIn('gsm', result['ess_software'] or dict())
        _state_gsm_provenance([result], scratch)
        self.assertEqual(result['ess_software'], {'gsm': 'xtb'})
        self.assertIn('xtb version 6.5.1', result['ess_versions']['gsm'])
        shutil.rmtree(os.path.join(scratch, 'gsm', 'gsm_node_outputs'))
        untouched = _spc_to_dict(spc, entry, scratch)
        _state_gsm_provenance([untouched], scratch)
        self.assertIsNone(untouched['ess_software'])

    def test_the_writer_exports_the_header_key_as_null_without_a_gsm_run(self):
        """``gsm_level`` is always in the header, null when the run has no GSM log"""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        with patch('arc.output._compute_point_groups', return_value={}), \
                patch('arc.output._get_arkane_provenance', return_value=(None, None)), \
                patch('arc.output.get_git_commit', return_value=('', '')):
            write_output_yml(project='no_gsm', project_directory=scratch, species_dict=dict(), reactions=[],
                             output_dict=dict())
        document = read_yaml_file(os.path.join(scratch, 'output', 'output.yml'))
        self.assertIn('gsm_level', document)
        self.assertIsNone(document['gsm_level'])


class TestConformerProvenanceExport(unittest.TestCase):
    """Tests for ``conformer_levels``, ``conformer_energy_kind`` and ``conformer_energy_level`` of a record."""

    CONF_OPT = {'method': 'wb97xd', 'basis': 'def2-svp', 'software': 'gaussian', 'repr': 'wb97xd/def2-svp',
                'compatible_ess': ['gaussian']}
    CONF_SP = {'method': 'dlpno-ccsd(t)', 'basis': 'cc-pvtz', 'software': 'orca'}
    CONF_SP_EXPORTED = {'method': 'dlpno-ccsd(t)', 'basis': 'cc-pvtz'}
    CONF_OPT_EXPORTED = {'method': 'wb97xd', 'basis': 'def2-svp'}
    FF = {'kind': 'force_field_kcal_mol', 'level': None, 'force_field': 'MMFF94s (rdkit)'}

    def make_spc(self, energies, levels=None, sources=None, is_ts=False):
        spc = TestSpcToDict._make_spc_mock(self, is_ts=is_ts)
        xyz = spc.final_xyz
        spc.conformers = [xyz] * len(energies)
        spc.conformer_energies = list(energies)
        if levels is not None:
            spc.conformer_levels = levels
        else:
            del spc.conformer_levels
        if sources is not None:
            spc.conformer_energy_sources = sources
        else:
            del spc.conformer_energy_sources
        return spc

    def export(self, spc):
        result = _spc_to_dict(spc, {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}, '/abs')
        return result['conformer_levels'], result['conformer_energy_kind'], result['conformer_energy_level']

    def export_force_field(self, spc):
        result = _spc_to_dict(spc, {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}, '/abs')
        return result['conformer_force_field']

    def electronic(self, level):
        return {'kind': 'electronic_kj_mol', 'level': level}

    def test_conformer_input_options_are_exported_in_lockstep(self):
        """Test the geometry and energy options per conformer, padded, and null for energies that no deck produced"""
        opt, sp = '#P opt=(calcfc) wb97xd/def2svp', '!uHF dlpno-ccsd(t) cc-pvtz\n!sp'
        sources = [dict(self.electronic(self.CONF_SP), input_options=sp), self.FF, self.electronic(self.CONF_OPT)]
        spc = self.make_spc([-1.0, 2.0, None, -3.0], levels=[self.CONF_OPT] * 4, sources=sources)
        spc.conformer_input_options = [opt, None, opt]
        result = _spc_to_dict(spc, {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}, '/abs')
        self.assertEqual(result['conformer_input_options'], [opt, None, opt, None])
        self.assertEqual(result['conformer_energy_input_options'], [sp, None, None, None])
        no_records = self.make_spc([-1.0, -2.0])
        del no_records.conformer_input_options
        result = _spc_to_dict(no_records, {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}, '/abs')
        self.assertEqual(result['conformer_input_options'], [None, None])
        self.assertEqual(result['conformer_energy_input_options'], [None, None])
        without = _spc_to_dict(self.make_spc([]), {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
                               '/abs')
        self.assertIsNone(without['conformer_input_options'])
        self.assertIsNone(without['conformer_energy_input_options'])

    def test_optimized_conformers_carry_their_level_and_the_electronic_kind(self):
        """Test that all-optimized conformers export each level, kJ/mol as the kind and the shared energy level"""
        spc = self.make_spc([-100.0, -98.0], levels=[self.CONF_OPT, self.CONF_OPT],
                            sources=[self.electronic(self.CONF_OPT)] * 2)
        levels, kind, energy_level = self.export(spc)
        self.assertEqual(levels, [self.CONF_OPT_EXPORTED, self.CONF_OPT_EXPORTED])
        self.assertEqual(kind, 'electronic_kj_mol')
        self.assertEqual(energy_level, self.CONF_OPT_EXPORTED)

    def test_force_field_conformers_have_null_levels_and_no_energy_level(self):
        """Test that never-optimized conformers export null levels, the force-field kind and a null energy level"""
        spc = self.make_spc([1.2, 0.0], levels=[None, None], sources=[self.FF, self.FF])
        self.assertEqual(self.export(spc), ([None, None], 'force_field_kcal_mol', None))

    def test_force_field_energies_never_state_a_level(self):
        """Test that a level attached to a force-field energy source is not exported as the energy level"""
        spc = self.make_spc([1.2], levels=[None], sources=[{'kind': 'force_field_kcal_mol', 'level': self.CONF_OPT}])
        self.assertEqual(self.export(spc), ([None], 'force_field_kcal_mol', None))

    def test_a_conformer_single_point_sets_the_energy_level_but_not_the_geometry_level(self):
        """Test that conf_sp energies name the sp level while conformer_levels keep the conf_opt level"""
        spc = self.make_spc([-100.0, -98.0], levels=[self.CONF_OPT, self.CONF_OPT],
                            sources=[self.electronic(self.CONF_SP)] * 2)
        levels, kind, energy_level = self.export(spc)
        self.assertEqual(levels, [self.CONF_OPT_EXPORTED] * 2)
        self.assertEqual(kind, 'electronic_kj_mol')
        self.assertEqual(energy_level, self.CONF_SP_EXPORTED)

    def test_a_failed_conformer_optimization_makes_the_kind_null(self):
        """Test that some optimized conformers next to one keeping its force-field energy give a null kind and level"""
        spc = self.make_spc([-100.0, 1.2], levels=[self.CONF_OPT, None],
                            sources=[self.electronic(self.CONF_OPT), self.FF])
        levels, kind, energy_level = self.export(spc)
        self.assertEqual(levels, [self.CONF_OPT_EXPORTED, None])
        self.assertIsNone(kind)
        self.assertIsNone(energy_level)

    def test_energies_from_different_levels_make_the_energy_level_null(self):
        """Test that only some conformers getting a single point keeps the kind but drops the energy level"""
        spc = self.make_spc([-100.0, -98.0], levels=[self.CONF_OPT] * 2,
                            sources=[self.electronic(self.CONF_SP), self.electronic(self.CONF_OPT)])
        levels, kind, energy_level = self.export(spc)
        self.assertEqual(kind, 'electronic_kj_mol')
        self.assertIsNone(energy_level)

    def test_an_entry_without_an_energy_does_not_affect_the_kind(self):
        """Test that a conformer whose energy is null is ignored when stating the kind"""
        spc = self.make_spc([None, -98.0], levels=[None, self.CONF_OPT],
                            sources=[None, self.electronic(self.CONF_OPT)])
        self.assertEqual(self.export(spc)[1:], ('electronic_kj_mol', self.CONF_OPT_EXPORTED))

    def test_a_null_energy_stays_null_and_the_description_covers_the_other_entries_only(self):
        """Test that a null conformer_energies entry is exported as null and never changes the kind, level or force field"""
        spc = self.make_spc([None, 1.2], levels=[None, None], sources=[None, self.FF])
        result = _spc_to_dict(spc, {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}, '/abs')
        self.assertEqual(result['conformer_energies'], [None, 1.2])
        self.assertEqual(result['conformer_energy_kind'], 'force_field_kcal_mol')
        self.assertIsNone(result['conformer_energy_level'])
        self.assertEqual(result['conformer_force_field'], 'MMFF94s (rdkit)')
        self.assertEqual(self.export_force_field(self.make_spc([None], levels=[None], sources=[None])), None)

    def test_unrecorded_provenance_exports_nulls_of_the_right_length(self):
        """Test that a species restored without the provenance keys gets a null list of the right length and no kind"""
        spc = self.make_spc([-100.0, -98.0, None])
        self.assertEqual(self.export(spc), ([None, None, None], None, None))

    def test_a_short_or_long_provenance_list_is_fitted_to_the_conformers(self):
        """Test that stale lists of the wrong length never produce a mis-sized conformer_levels"""
        short = self.make_spc([-100.0, -98.0, -97.0], levels=[self.CONF_OPT], sources=[])
        long = self.make_spc([-100.0], levels=[self.CONF_OPT, self.CONF_OPT, self.CONF_OPT], sources=[None] * 4)
        self.assertEqual(self.export(short)[0], [self.CONF_OPT_EXPORTED, None, None])
        self.assertEqual(self.export(long)[0], [self.CONF_OPT_EXPORTED])

    def test_a_known_force_field_is_named_and_states_the_kcal_kind(self):
        """Test that energies of one force field and backend export that name and the kcal/mol kind"""
        spc = self.make_spc([1.2, 0.0], levels=[None, None], sources=[self.FF, self.FF])
        self.assertEqual(self.export_force_field(spc), 'MMFF94s (rdkit)')

    def test_a_force_field_whose_unit_is_not_kcal_is_named_without_a_kind(self):
        """Test that a kJ/mol force field gives a null kind but still names the force field"""
        source = {'kind': None, 'level': None, 'force_field': 'UFF (openbabel)'}
        spc = self.make_spc([1.2], levels=[None], sources=[source])
        self.assertEqual(self.export(spc), ([None], None, None))
        self.assertEqual(self.export_force_field(spc), 'UFF (openbabel)')

    def test_placeholder_energies_have_no_kind_and_no_force_field(self):
        """Test that an energy no force field computed (cheat sheet, monoatomic, diatomic) states no origin"""
        spc = self.make_spc([0.0], levels=[None], sources=[None])
        self.assertEqual(self.export(spc), ([None], None, None))
        self.assertIsNone(self.export_force_field(spc))

    def test_a_hand_edited_kind_or_force_field_that_is_not_a_string_is_unknown(self):
        """Test that an unhashable or non-string kind or force field exports null instead of raising"""
        for value in (['force_field_kcal_mol'], {'kind': 1}, 7):
            with self.subTest(value=value):
                kind = self.make_spc([1.2], levels=[None], sources=[{'kind': value, 'level': None,
                                                                     'force_field': 'MMFF94s (rdkit)'}])
                self.assertEqual(self.export(kind), ([None], None, None))
                self.assertEqual(self.export_force_field(kind), 'MMFF94s (rdkit)')
                force_field = self.make_spc([1.2], levels=[None], sources=[dict(self.FF, force_field=value)])
                self.assertEqual(self.export(force_field), ([None], 'force_field_kcal_mol', None))
                self.assertIsNone(self.export_force_field(force_field))

    def test_different_force_fields_or_electronic_energies_have_no_single_force_field(self):
        """Test that a mixture of force fields, or of a force field and an ESS energy, names none"""
        other = dict(self.FF, force_field='UFF (rdkit)')
        mixed = self.make_spc([1.2, 0.3], levels=[None, None], sources=[self.FF, other])
        self.assertIsNone(self.export_force_field(mixed))
        electronic = self.make_spc([1.2, -100.0], levels=[None, self.CONF_OPT],
                                   sources=[self.FF, self.electronic(self.CONF_OPT)])
        self.assertIsNone(self.export_force_field(electronic))
        optimized = self.make_spc([-100.0], levels=[self.CONF_OPT], sources=[self.electronic(self.CONF_OPT)])
        self.assertIsNone(self.export_force_field(optimized))

    def test_no_conformers_exports_all_null(self):
        """Test that a record with no conformers, including a TS, exports null for the three keys and no conformers"""
        for is_ts in (False, True):
            with self.subTest(is_ts=is_ts):
                spc = self.make_spc([], levels=[], sources=[], is_ts=is_ts)
                result = _spc_to_dict(spc, {'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}}, '/abs')
                self.assertNotIn('conformers', result)
                self.assertEqual((result['conformer_levels'], result['conformer_energy_kind'],
                                  result['conformer_energy_level'], result['conformer_force_field']),
                                 (None, None, None, None))

    def test_the_writer_puts_the_requested_levels_in_the_header(self):
        """Test that write_output_yml writes the five header levels, and null for each one not given"""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        levels = {'scan_level': Level(method='b3lyp', basis='6-31g'),
                  'irc_level': Level(method='wb97xd', basis='def2-svp'),
                  'conformer_opt_level': Level(method='wb97xd', basis='def2-svp'),
                  'conformer_sp_level': Level(method='dlpno-ccsd(t)', basis='cc-pvtz'),
                  'ts_guess_level': Level(method='pm7')}
        documents = dict()
        for name, kwargs in (('given', levels), ('absent', dict())):
            with patch('arc.output._compute_point_groups', return_value={}), \
                    patch('arc.output._get_arkane_provenance', return_value=('3.3.0', 'abc123')), \
                    patch('arc.output.get_git_commit', return_value=('def456', '2026-01-01')):
                write_output_yml(project=name, project_directory=scratch, species_dict=dict(), reactions=[],
                                 output_dict=dict(), **kwargs)
            documents[name] = read_yaml_file(os.path.join(scratch, 'output', 'output.yml'))
        for key, level in levels.items():
            with self.subTest(key=key):
                self.assertEqual(documents['given'][key]['method'], level.method)
                self.assertIn(key, documents['absent'])
                self.assertIsNone(documents['absent'][key])


class TestFlatCalculationContract(unittest.TestCase):
    """Pin the flat per-calculation shape that downstream uploaders consume.

    ARC emits every calculation result as a flat, prefixed scalar field on the
    species record, and never as a wrapped ``opt_result``/``freq_result``/
    ``sp_result`` object. Field names, flatness and units are asserted here.
    """

    FLAT_CALC_FIELDS = (
        'opt_converged',
        'opt_n_steps',
        'opt_final_energy_hartree',
        'freq_n_imag',
        'imag_freq_cm1',
        'zpe_hartree',
        'sp_energy_hartree',
    )

    WRAPPED_CALC_FIELDS = ('opt_result', 'freq_result', 'sp_result', 'irc_result', 'neb_result')

    def _converged(self, **kwargs):
        maker = TestSpcToDict()
        spc = maker._make_spc_mock(**kwargs)
        output_dict = {spc.label: {'convergence': True,
                                   'paths': {'freq': '/abs/freq.log', 'sp': '/abs/sp.log'},
                                   'job_types': {'opt': True}}}
        return spc, _spc_to_dict(spc, output_dict, '/abs')

    def test_calculation_fields_are_flat_and_present(self):
        """Every flat calc field is emitted on a converged species, wrapped ones never are."""
        _, record = self._converged()
        for field in self.FLAT_CALC_FIELDS:
            self.assertIn(field, record)
        for field in self.WRAPPED_CALC_FIELDS:
            self.assertNotIn(field, record)

    def test_flat_calc_fields_hold_scalars_not_result_objects(self):
        """The flat fields carry scalars or None, never a nested result mapping."""
        _, record = self._converged()
        for field in self.FLAT_CALC_FIELDS:
            with self.subTest(field=field):
                self.assertIsInstance(record[field], (bool, int, float, type(None)))

    def test_energy_fields_are_hartree_not_kj_mol(self):
        """``*_hartree`` fields are converted out of ARC's internal kJ/mol."""
        spc, record = self._converged()
        self.assertAlmostEqual(record['sp_energy_hartree'], spc.e_elect / E_h_kJmol)
        self.assertLess(abs(record['sp_energy_hartree']), abs(spc.e_elect))

    def test_imaginary_frequency_is_cm1_and_negative_for_a_ts(self):
        """A TS reports one imaginary mode, in cm^-1, carrying its negative sign."""
        maker = TestSpcToDict()
        spc = maker._make_spc_mock(label='TS0', is_ts=True)
        spc.thermo = None
        spc.rxn_label = 'A <=> B'
        guess = MagicMock()
        guess.index = 0
        guess.imaginary_freqs = [-1500.0]
        spc.ts_guesses = [guess]
        spc.chosen_ts = 0
        output_dict = {'TS0': {'convergence': True, 'paths': {}, 'job_types': {'opt': True}}}
        record = _spc_to_dict(spc, output_dict, '/abs')
        self.assertEqual(record['freq_n_imag'], 1)
        self.assertAlmostEqual(record['imag_freq_cm1'], -1500.0)

    def test_unconverged_species_nulls_every_calc_field(self):
        """An unconverged species emits the same keys, all null, never a missing key."""
        maker = TestSpcToDict()
        spc = maker._make_spc_mock(converged=False)
        record = _spc_to_dict(spc, {'CH4': {'convergence': False, 'paths': {}, 'job_types': {}}}, '/abs')
        for field in self.FLAT_CALC_FIELDS:
            with self.subTest(field=field):
                self.assertIn(field, record)
                self.assertIsNone(record[field])


class TestComputePointGroups(unittest.TestCase):
    """Tests for _compute_point_groups."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.tmp_dir, 'output'), exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _make_spc(self, label, symbols, coords):
        spc = MagicMock()
        spc.label = label
        spc.final_xyz = {'symbols': tuple(symbols), 'coords': tuple(tuple(c) for c in coords)}
        spc.initial_xyz = None
        return spc

    @patch('arc.output.execute_command')
    @patch('arc.job.env_run.settings', {'RMG_ENV_NAME': 'rmg_env'})
    def test_returns_point_groups(self, mock_exec):
        mock_exec.return_value = ([], [])
        species_dict = {
            'H2O': self._make_spc('H2O', ['O', 'H', 'H'], [[0, 0, 0], [1, 0, 0], [-1, 0, 0]]),
            'NH3': self._make_spc('NH3', ['N', 'H', 'H', 'H'], [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        }
        with patch('arc.output.read_yaml_file', return_value={'H2O': 'C2v', 'NH3': 'C3v'}):
            result = _compute_point_groups(species_dict, self.tmp_dir)
        self.assertEqual(result['H2O'], 'C2v')
        self.assertEqual(result['NH3'], 'C3v')

    @patch('arc.output.execute_command')
    @patch('arc.job.env_run.settings', {'RMG_ENV_NAME': 'rmg_env'})
    def test_null_point_group(self, mock_exec):
        mock_exec.return_value = ([], [])
        species_dict = {
            'Ar': self._make_spc('Ar', ['Ar'], [[0, 0, 0]]),
        }
        with patch('arc.output.read_yaml_file', return_value={'Ar': None}):
            result = _compute_point_groups(species_dict, self.tmp_dir)
        self.assertIsNone(result.get('Ar'))

    def test_empty_species_dict(self):
        result = _compute_point_groups({}, self.tmp_dir)
        self.assertEqual(result, {})

    def test_species_without_xyz(self):
        spc = MagicMock()
        spc.final_xyz = None
        spc.initial_xyz = None
        result = _compute_point_groups({'X': spc}, self.tmp_dir)
        self.assertEqual(result, {})

    @patch('arc.output.execute_command', side_effect=Exception('conda not found'))
    @patch('arc.job.env_run.settings', {'RMG_ENV_NAME': 'rmg_env'})
    def test_graceful_failure(self, mock_exec):
        species_dict = {
            'H2O': self._make_spc('H2O', ['O', 'H', 'H'], [[0, 0, 0], [1, 0, 0], [-1, 0, 0]]),
        }
        result = _compute_point_groups(species_dict, self.tmp_dir)
        self.assertEqual(result, {})

    @patch('arc.output.execute_command')
    @patch('arc.job.env_run.settings', {'RMG_ENV_NAME': 'rmg_env'})
    def test_uses_initial_xyz_fallback(self, mock_exec):
        mock_exec.return_value = ([], [])
        spc = MagicMock()
        spc.label = 'CH4'
        spc.final_xyz = None
        spc.initial_xyz = {'symbols': ('C', 'H', 'H', 'H', 'H'),
                           'coords': ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, -1, -1))}
        with patch('arc.output.read_yaml_file', return_value={'CH4': 'Td'}):
            result = _compute_point_groups({'CH4': spc}, self.tmp_dir)
        self.assertEqual(result['CH4'], 'Td')

    @patch('arc.output.execute_command')
    @patch('arc.job.env_run.settings', {'RMG_ENV_NAME': 'rmg_env'})
    def test_writes_input_yaml(self, mock_exec):
        """Verify the input YAML is written and the script path is passed to execute_command."""
        mock_exec.return_value = ([], [])
        species_dict = {
            'H2O': self._make_spc('H2O', ['O', 'H', 'H'], [[0, 0, 0], [1, 0, 0], [-1, 0, 0]]),
        }
        with patch('arc.output.read_yaml_file', return_value={'H2O': 'C2v'}):
            _compute_point_groups(species_dict, self.tmp_dir)
        mock_exec.assert_called_once()
        cmd = mock_exec.call_args[1].get('command') or mock_exec.call_args[0][0]
        cmd_str = str(cmd)
        self.assertIn('get_point_groups.py', cmd_str)
        self.assertIn('rmg_env', cmd_str)


class TestWriteOutputYml(unittest.TestCase):
    """Tests for write_output_yml (integration-level)."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        os.makedirs(os.path.join(self.tmp_dir, 'output'), exist_ok=True)

    def _make_spc_mock(self, label='CH4'):
        spc = MagicMock()
        spc.label = label
        spc.original_label = label
        spc.charge = 0
        spc.multiplicity = 1
        spc.is_ts = False
        mol_copy = MagicMock()
        mol_copy.to_smiles.return_value = 'C'
        mol_copy.to_inchi.return_value = 'InChI=1S/CH4/h1H4'
        mol_copy.to_inchi_key.return_value = 'VNWKTOKETHGBQD-UHFFFAOYSA-N'
        spc.mol = MagicMock()
        spc.mol.copy.return_value = mol_copy
        spc.mol.get_formula.return_value = 'CH4'
        spc.final_xyz = {'symbols': ('C', 'H', 'H', 'H', 'H'),
                         'isotopes': (12, 1, 1, 1, 1),
                         'coords': ((0.0, 0.0, 0.0), (0.63, 0.63, 0.63),
                                    (-0.63, -0.63, 0.63), (-0.63, 0.63, -0.63),
                                    (0.63, -0.63, -0.63))}
        spc.initial_xyz = None
        spc.is_monoatomic.return_value = False
        spc.e_elect = -105236.6
        spc.e0 = -105136.6
        spc.e0_atom_corrections_applied = None
        spc.e0_bond_corrections_applied = None
        spc.arkane_rotor_modes = None
        spc._is_linear = False
        spc.optical_isomers = 1
        spc.optical_isomers_cause = None
        spc.external_symmetry = 12
        spc.freqs = [1300.0, 1500.0, 3000.0]
        spc.rotors_dict = None
        spc.thermo = ThermoData(H298=-74.6, S298=186.3, Tmin=(300, 'K'), Tmax=(3000, 'K'))
        spc.number_of_radicals = None
        spc.derived_stability_verdict = None
        spc.scf_references = dict()
        return spc

    def _make_applied_spc_mock(self, label='CH4'):
        """A species mock whose thermo is recorded as having applied both the atom and the bond corrections."""
        spc = self._make_spc_mock(label)
        spc.thermo.atom_corrections_applied = True
        spc.thermo.bond_corrections_applied = True
        return spc

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=('3.3.0', 'abc123'))
    @patch('arc.output.get_arc_release', return_value={'arc_version': '1.1.0', 'arc_git_commit': 'def456'})
    def test_writes_file_atomically(self, mock_arc_release, mock_arkane_provenance, mock_pg):
        from arc.common import read_yaml_file
        spc = self._make_spc_mock()
        species_dict = {'CH4': spc}
        output_dict = {'CH4': {'convergence': True, 'paths': {}, 'job_types': {'opt': True}}}

        write_output_yml(
            project='test_project',
            project_directory=self.tmp_dir,
            species_dict=species_dict,
            reactions=[],
            output_dict=output_dict,
        )

        out_path = os.path.join(self.tmp_dir, 'output', 'output.yml')
        self.assertTrue(os.path.isfile(out_path))
        doc = read_yaml_file(out_path)
        self.assertEqual(doc['schema_version'], '1.4')
        self.assertEqual(doc['parser_evidence']['path'], 'parser_evidence.json')
        evidence_path = os.path.join(self.tmp_dir, 'output', 'parser_evidence.json')
        self.assertTrue(os.path.isfile(evidence_path))
        with open(evidence_path) as handle:
            evidence = json.load(handle)
        self.assertEqual(evidence['document_id'], doc['parser_evidence']['document_id'])
        self.assertEqual(doc['project'], 'test_project')
        self.assertEqual(doc['arc_git_commit'], 'def456')
        self.assertEqual(doc['arkane_git_commit'], 'abc123')
        self.assertIsInstance(doc['species'], list)
        self.assertEqual(len(doc['species']), 1)
        self.assertEqual(doc['species'][0]['label'], 'CH4')
        self.assertEqual(doc['reactions'], [])
        self.assertEqual(doc['transition_states'], [])

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_thermo_carries_the_arkane_correction_flags(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """output.yml states per species whether its thermo carries atom and bond corrections."""
        from arc.common import read_yaml_file
        uncorrected, corrected, unknown = (self._make_spc_mock(label) for label in ('CH4', 'C2H6', 'C3H8'))
        uncorrected.thermo.atom_corrections_applied = False
        uncorrected.thermo.bond_corrections_applied = False
        corrected.thermo.atom_corrections_applied = True
        corrected.thermo.bond_corrections_applied = True
        corrected.thermo.atom_corrections_level = Level(method='bmk', basis='cbsb7', software='gaussian')
        species_dict = {spc.label: spc for spc in (uncorrected, corrected, unknown)}
        output_dict = {label: {'convergence': True, 'paths': {}, 'job_types': {}} for label in species_dict}

        write_output_yml(
            project='test_correction_flags',
            project_directory=self.tmp_dir,
            species_dict=species_dict,
            reactions=[],
            output_dict=output_dict,
            sp_level=Level(method='apfd', basis='def2svp', software='gaussian'),
        )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        thermo = {entry['label']: entry['thermo'] for entry in doc['species']}
        self.assertIs(thermo['CH4']['atom_corrections_applied'], False)
        self.assertIs(thermo['CH4']['bond_corrections_applied'], False)
        self.assertIs(thermo['C2H6']['atom_corrections_applied'], True)
        self.assertIs(thermo['C2H6']['bond_corrections_applied'], True)
        self.assertIsNone(thermo['C3H8']['atom_corrections_applied'])
        self.assertIsNone(thermo['C3H8']['bond_corrections_applied'])
        self.assertIsNone(thermo['CH4']['atom_corrections_level'])
        self.assertIsNone(thermo['C3H8']['atom_corrections_level'])
        self.assertEqual(thermo['C2H6']['atom_corrections_level'],
                         _level_to_dict(Level(method='bmk', basis='cbsb7', software='gaussian')))
        self.assertNotEqual(thermo['C2H6']['atom_corrections_level'], doc['sp_level'])
        self.assertEqual(doc['sp_level']['method'], 'apfd')

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_ess_software_is_emitted_and_pairs_with_ess_versions(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """``ess_software`` names the program per job type even when the level declares another one."""
        from arc.common import read_yaml_file
        spc = self._make_spc_mock()
        paths = {'geo': os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out'),
                 'sp': os.path.join(ARC_TESTING_PATH, 'orca_example_opt.log')}

        write_output_yml(
            project='test_ess_software',
            project_directory=self.tmp_dir,
            species_dict={'CH4': spc},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': paths, 'job_types': {}}},
            opt_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian'),
            freq_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian'),
            sp_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian'),
        )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        entry = doc['species'][0]
        self.assertEqual(entry['ess_software'], {'opt': 'gaussian', 'sp': 'orca'})
        self.assertIn('Gaussian', entry['ess_versions']['opt'])
        self.assertIn('ORCA', entry['ess_versions']['sp'])

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_ess_software_is_null_for_a_non_converged_species(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        from arc.common import read_yaml_file
        spc = self._make_spc_mock()
        paths = {'geo': os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')}

        write_output_yml(
            project='test_ess_software_unconverged',
            project_directory=self.tmp_dir,
            species_dict={'CH4': spc},
            reactions=[],
            output_dict={'CH4': {'convergence': False, 'paths': paths, 'job_types': {}}},
        )

        entry = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))['species'][0]
        self.assertIn('ess_software', entry)
        self.assertIsNone(entry['ess_software'])
        self.assertIsNone(entry['ess_versions'])

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_levels_of_theory(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        from arc.common import read_yaml_file
        spc = self._make_spc_mock()
        opt_level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        freq_level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        sp_level = Level(method='dlpno-ccsd(t)', basis='cc-pvtz', software='orca')

        write_output_yml(
            project='test_lot',
            project_directory=self.tmp_dir,
            species_dict={'CH4': spc},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
            opt_level=opt_level,
            freq_level=freq_level,
            sp_level=sp_level,
            freq_scale_factor=0.975,
            freq_scale_factor_user_provided=True,
            bac_type='p',
        )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        self.assertEqual(doc['opt_level']['method'], 'wb97xd')
        self.assertEqual(doc['sp_level']['method'], 'dlpno-ccsd(t)')
        self.assertAlmostEqual(doc['freq_scale_factor'], 0.975)
        self.assertIsNone(doc['freq_scale_factor_key'])
        self.assertIsNone(doc['freq_scale_factor_source'])  # user-provided
        self.assertEqual(doc['bac_type'], 'p')

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_a_rates_only_run_reports_the_requested_bac_but_applies_none(
            self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """A run that computes rates without thermo never reaches a BAC-applying
        Arkane run, so no species carries a ``bond_additivity`` record even though
        the run requested ``bac_type: p``. The atom-energy record is unaffected --
        Arkane applies that in the kinetics run too."""
        from arc.common import read_yaml_file
        corrections = {'CH4': {'aec': {'value': -0.0234, 'value_unit': 'hartree', 'components': []},
                               'bac': {'value': -0.694, 'value_unit': 'kcal_mol',
                                       'bac_type': 'p', 'components': []}}}
        documents = {}
        for compute_thermo in (True, False):
            with patch('arc.output._compute_species_corrections', return_value=corrections):
                write_output_yml(
                    project='p',
                    project_directory=self.tmp_dir,
                    species_dict={'CH4': self._make_applied_spc_mock()},
                    reactions=[],
                    output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
                    opt_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian'),
                    bac_type='p',
                    compute_thermo=compute_thermo,
                    arkane_level_of_theory=Level(method='wb97xd', basis='def2tzvp',
                                                 software='gaussian'),
                )
            documents[compute_thermo] = read_yaml_file(
                os.path.join(self.tmp_dir, 'output', 'output.yml'))

        def correction_types(document):
            return [entry['correction_type']
                    for entry in document['species'][0]['energy_corrections']]

        self.assertEqual(documents[True]['bac_type'], 'p')
        self.assertEqual(documents[False]['bac_type'], 'p')
        self.assertIn('bond_additivity', correction_types(documents[True]))
        self.assertNotIn('bond_additivity', correction_types(documents[False]))
        self.assertIn('atom_energy', correction_types(documents[False]))

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_arkane_level_of_theory(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        from arc.common import read_yaml_file
        spc = self._make_spc_mock()
        sp_level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        arkane_lot = Level(method='cbs-qb3', software='gaussian')

        write_output_yml(
            project='test_arkane_lot',
            project_directory=self.tmp_dir,
            species_dict={'CH4': spc},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
            sp_level=sp_level,
            arkane_level_of_theory=arkane_lot,
        )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        self.assertEqual(doc['arkane_level_of_theory']['method'], 'cbs-qb3')
        self.assertEqual(doc['sp_level']['method'], 'wb97xd')

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=('3.2.0', None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_arkane_version_identifies_the_software_without_a_git_commit(
            self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """The corrections stay attributable on an install that has no RMG-Py git repo."""
        write_output_yml(
            project='test_arkane_version',
            project_directory=self.tmp_dir,
            species_dict={'CH4': self._make_spc_mock()},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
            arkane_level_of_theory=Level(method='cbs-qb3', software='gaussian'),
            bac_type='p',
        )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        self.assertEqual(doc['arkane_version'], '3.2.0')
        self.assertIsNone(doc['arkane_git_commit'])
        self.assertEqual(mock_arkane_provenance.call_args[0][0], self.tmp_dir)

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, 'abc123'))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_arkane_version_is_null_not_absent_when_unresolvable(
            self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """An unresolvable version is emitted as null, the convention every optional key follows."""
        write_output_yml(
            project='test_arkane_version_null',
            project_directory=self.tmp_dir,
            species_dict={'CH4': self._make_spc_mock()},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
        )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        self.assertIn('arkane_version', doc)
        self.assertIsNone(doc['arkane_version'])
        self.assertEqual(doc['arkane_git_commit'], 'abc123')

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=('3.3.0', 'abc123'))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_the_arkane_identity_is_emitted_without_any_corrections(
            self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """The pair names the Arkane ARC invoked; it is not gated on corrections reaching the document."""
        write_output_yml(
            project='test_arkane_identity_without_corrections',
            project_directory=self.tmp_dir,
            species_dict={'CH4': self._make_spc_mock()},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
        )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        self.assertIsNone(doc['atom_energy_corrections'])
        self.assertIsNone(doc['bond_additivity_corrections'])
        self.assertEqual(doc['arkane_version'], '3.3.0')
        self.assertEqual(doc['arkane_git_commit'], 'abc123')

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_arkane_level_of_theory_carries_its_year(
            self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """The level's ``year`` reaches the emitted ``arkane_level_of_theory`` dict."""
        write_output_yml(
            project='test_arkane_year',
            project_directory=self.tmp_dir,
            species_dict={'CH4': self._make_spc_mock()},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
            arkane_level_of_theory=Level(method='wb97xd', basis='def2tzvp',
                                         software='gaussian', year=2023),
        )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        self.assertEqual(doc['arkane_level_of_theory']['year'], 2023)

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_arkane_level_none_when_not_set(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        from arc.common import read_yaml_file
        spc = self._make_spc_mock()

        write_output_yml(
            project='test_no_arkane',
            project_directory=self.tmp_dir,
            species_dict={'CH4': spc},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
        )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        self.assertIsNone(doc['arkane_level_of_theory'])

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_energy_correction_records_carry_the_matched_arkane_key(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """The writer threads the matched Arkane key onto every emitted correction record."""
        aec_key = "LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian')"
        corrections = EnergyCorrections(aec={'C': -37.8, 'H': -0.5}, bac={'C-H': -0.17},
                                        aec_key=aec_key, bac_key=aec_key)
        species_corrections = {'CH4': {
            'aec': {'value': -0.02, 'value_unit': 'hartree', 'components': []},
            'bac': {'value': -0.7, 'value_unit': 'kcal_mol', 'components': []},
        }}
        with patch('arc.output._get_energy_corrections', return_value=corrections), \
             patch('arc.output._compute_species_corrections', return_value=species_corrections):
            write_output_yml(
                project='matched_key_wiring',
                project_directory=self.tmp_dir,
                species_dict={'CH4': self._make_applied_spc_mock()},
                reactions=[],
                output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
                sp_level=Level(method='wb97xd', basis='def2tzvp', software='gaussian'),
                arkane_level_of_theory=Level(method='wb97xd', basis='def2tzvp', software='gaussian'),
                bac_type='p',
            )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        records = doc['species'][0]['energy_corrections']
        self.assertEqual(sorted(r['correction_type'] for r in records),
                         ['atom_energy', 'bond_additivity'])
        for record in records:
            self.assertEqual(record['matched_arkane_key'], aec_key)
        bac = next(r for r in records if r['correction_type'] == 'bond_additivity')
        self.assertEqual(bac['parameter_table']['values'], {'C-H': -0.17})

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_energy_correction_records_follow_the_recorded_arkane_switches(self, mock_arc_git,
                                                                          mock_arkane_provenance, mock_pg):
        """A correction kind is kept only when the run behind the exported energy is recorded as having applied it;
        a false and an unrecorded switch alike drop its rows."""
        aec_key = "LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian')"
        corrections = EnergyCorrections(aec={'C': -37.8, 'H': -0.5}, bac={'C-H': -0.17},
                                        aec_key=aec_key, bac_key=aec_key)
        species_corrections = {'CH4': {
            'aec': {'value': -0.02, 'value_unit': 'hartree', 'components': []},
            'bac': {'value': -0.7, 'value_unit': 'kcal_mol', 'components': []},
        }}
        cases = {(False, False): [],
                 (True, False): ['atom_energy'],
                 (True, True): ['atom_energy', 'bond_additivity'],
                 (None, None): [],
                 (True, None): ['atom_energy'],
                 (None, True): ['bond_additivity'],
                 (False, True): ['bond_additivity']}
        for (aec, bac), expected in cases.items():
            with self.subTest(atom_corrections_applied=aec, bond_corrections_applied=bac):
                spc = self._make_spc_mock()
                spc.thermo.atom_corrections_applied = aec
                spc.thermo.bond_corrections_applied = bac
                with patch('arc.output._get_energy_corrections', return_value=corrections), \
                        patch('arc.output._compute_species_corrections', return_value=species_corrections):
                    write_output_yml(
                        project='recorded_switches',
                        project_directory=self.tmp_dir,
                        species_dict={'CH4': spc},
                        reactions=[],
                        output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
                        arkane_level_of_theory=Level(method='wb97xd', basis='def2tzvp', software='gaussian'),
                        bac_type='p',
                    )
                doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
                self.assertEqual(sorted(r['correction_type'] for r in doc['species'][0]['energy_corrections']),
                                 expected)

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_an_e0_only_species_follows_its_e0_switches_and_a_null_one_states_no_rows(self, mock_arc_git,
                                                                                    mock_arkane_provenance, mock_pg):
        """An E0-only species is filtered by the switches of the Arkane run that wrote its E0, not its thermo."""
        aec_key = "LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian')"
        corrections = EnergyCorrections(aec={'C': -37.8, 'H': -0.5}, bac={'C-H': -0.17},
                                        aec_key=aec_key, bac_key=aec_key)
        species_corrections = {'CH4': {
            'aec': {'value': -0.02, 'value_unit': 'hartree', 'components': []},
            'bac': {'value': -0.7, 'value_unit': 'kcal_mol', 'components': []},
        }}
        cases = {(True, True): ['atom_energy', 'bond_additivity'], (True, False): ['atom_energy'],
                 (None, None): [], (False, None): []}
        for (aec, bac), expected in cases.items():
            with self.subTest(e0_atom_corrections_applied=aec, e0_bond_corrections_applied=bac):
                spc = self._make_spc_mock()
                spc.e0_only = True
                spc.e0_atom_corrections_applied = aec
                spc.e0_bond_corrections_applied = bac
                spc.thermo.atom_corrections_applied = True
                spc.thermo.bond_corrections_applied = True
                with patch('arc.output._get_energy_corrections', return_value=corrections), \
                        patch('arc.output._compute_species_corrections', return_value=species_corrections):
                    write_output_yml(
                        project='e0_switches',
                        project_directory=self.tmp_dir,
                        species_dict={'CH4': spc},
                        reactions=[],
                        output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
                        arkane_level_of_theory=Level(method='wb97xd', basis='def2tzvp', software='gaussian'),
                        bac_type='p',
                    )
                doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
                self.assertEqual(sorted(r['correction_type'] for r in doc['species'][0]['energy_corrections']),
                                 expected)

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_no_correction_records_when_an_unmatched_frequency_level_disabled_aec(self, mock_arc_git,
                                                                                mock_arkane_provenance, mock_pg):
        """The reviewed contradiction, end to end: sp wb97xd/def2tzvp matches an Arkane AEC key, but with no
        frequency scale factor ARC asks Arkane for a composite model chemistry, the frequency level has no entry,
        and Arkane runs with ``useAtomCorrections = False``. output.yml must not then claim AEC/BAC records."""
        from arc.statmech.arkane import ArkaneAdapter
        from arc.common import save_yaml_file
        sp_level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        computed = ARCSpecies(label='CH4', smiles='C')
        arkane = ArkaneAdapter(output_directory=os.path.join(self.tmp_dir, 'output'),
                               calcs_directory=os.path.join(self.tmp_dir, 'calcs'),
                               output_dict=dict(), bac_type='p', species=[computed], sp_level=sp_level,
                               freq_level=Level(method='b3lyp', basis='sto-3g', software='gaussian'),
                               freq_scale_factor=None)
        inputs = list()

        def fake_run_arkane(statmech_dir):
            with open(os.path.join(statmech_dir, 'input.py'), 'r') as f:
                inputs.append(f.read())
            with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
                f.write('')
            save_yaml_file(path=os.path.join(statmech_dir, 'thermo.yaml'),
                           content={'CH4': {'H298': -105000.0, 'S298': 186.3, 'data': 'NASA()'}})
            return True

        with patch('arc.statmech.arkane.run_arkane', side_effect=fake_run_arkane), \
                patch.object(ArkaneAdapter, 'generate_species_files'), \
                patch('arc.statmech.arkane.execute_command', return_value=('', '')):
            arkane.compute_thermo()
        self.assertIn('useAtomCorrections = False\n', inputs[0])

        spc = self._make_spc_mock()
        spc.thermo = computed.thermo
        aec_key = "LevelOfTheory(method='wb97xd2023',basis='def2tzvp',software='gaussian')"
        corrections = EnergyCorrections(aec={'C': -37.8, 'H': -0.5}, bac={'C-H': -0.17},
                                        aec_key=aec_key, bac_key=aec_key)
        species_corrections = {'CH4': {
            'aec': {'value': -0.02, 'value_unit': 'hartree', 'components': []},
            'bac': {'value': -0.7, 'value_unit': 'kcal_mol', 'components': []},
        }}
        with patch('arc.output._get_energy_corrections', return_value=corrections), \
                patch('arc.output._compute_species_corrections', return_value=species_corrections):
            write_output_yml(
                project='unmatched_freq_level',
                project_directory=self.tmp_dir,
                species_dict={'CH4': spc},
                reactions=[],
                output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
                sp_level=sp_level,
                arkane_level_of_theory=sp_level,
                bac_type='p',
            )
        entry = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))['species'][0]
        self.assertIs(entry['thermo']['atom_corrections_applied'], False)
        self.assertIs(entry['thermo']['bond_corrections_applied'], False)
        self.assertIsNone(entry['thermo']['atom_corrections_level'])
        self.assertEqual(entry['energy_corrections'], [])

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_no_corrections_for_a_solvated_level(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """End to end: Arkane has no corrections for an SMD-solvated wb97xd/def2tzvp, so ARC runs it with
        ``useAtomCorrections = False`` and output.yml records no corrections, although gas-phase wb97xd/def2tzvp
        matches an Arkane key."""
        from arc.statmech.arkane import ArkaneAdapter
        from arc.common import save_yaml_file
        sp_level = Level(method='wb97xd', basis='def2tzvp', software='gaussian',
                         solvation_method='smd', solvent='water')
        computed = ARCSpecies(label='CH4', smiles='C')
        arkane = ArkaneAdapter(output_directory=os.path.join(self.tmp_dir, 'output'),
                               calcs_directory=os.path.join(self.tmp_dir, 'calcs'),
                               output_dict=dict(), bac_type='p', species=[computed], sp_level=sp_level,
                               freq_level=sp_level, freq_scale_factor=1.0)
        inputs = list()

        def fake_run_arkane(statmech_dir):
            with open(os.path.join(statmech_dir, 'input.py'), 'r') as f:
                inputs.append(f.read())
            with open(os.path.join(statmech_dir, 'output.py'), 'w') as f:
                f.write('')
            save_yaml_file(path=os.path.join(statmech_dir, 'thermo.yaml'),
                           content={'CH4': {'H298': -105000.0, 'S298': 186.3, 'data': 'NASA()'}})
            return True

        with patch('arc.statmech.arkane.run_arkane', side_effect=fake_run_arkane), \
                patch.object(ArkaneAdapter, 'generate_species_files'), \
                patch('arc.statmech.arkane.execute_command', return_value=('', '')):
            arkane.compute_thermo()
        self.assertIn('useAtomCorrections = False\n', inputs[0])
        self.assertIn('useBondCorrections = False\n', inputs[0])

        spc = self._make_spc_mock()
        spc.thermo = computed.thermo
        with patch('arc.output._compute_species_corrections', return_value={}):
            write_output_yml(
                project='solvated_level',
                project_directory=self.tmp_dir,
                species_dict={'CH4': spc},
                reactions=[],
                output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
                sp_level=sp_level,
                arkane_level_of_theory=sp_level,
                bac_type='p',
            )
        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        entry = doc['species'][0]
        self.assertIs(entry['thermo']['atom_corrections_applied'], False)
        self.assertIs(entry['thermo']['bond_corrections_applied'], False)
        self.assertIsNone(entry['thermo']['atom_corrections_level'])
        self.assertEqual(entry['energy_corrections'], [])
        self.assertIsNone(doc['atom_energy_corrections'])
        self.assertIsNone(doc['bond_additivity_corrections'])

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_each_correction_record_names_its_own_arkane_block(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """AEC and BAC blocks resolved under different keys each name the key they came from."""
        aec_key = "LevelOfTheory(method='wb97mv',basis='def2tzvpd',software='qchem')"
        bac_key = "LevelOfTheory(method='wb97mv2023',basis='def2tzvpd',software='qchem')"
        corrections = EnergyCorrections(aec={'C': -37.8, 'H': -0.5}, bac={'C-H': -0.17},
                                        aec_key=aec_key, bac_key=bac_key)
        species_corrections = {'CH4': {
            'aec': {'value': -0.02, 'value_unit': 'hartree', 'components': []},
            'bac': {'value': -0.7, 'value_unit': 'kcal_mol', 'components': []},
        }}
        with patch('arc.output._get_energy_corrections', return_value=corrections), \
             patch('arc.output._compute_species_corrections', return_value=species_corrections):
            write_output_yml(
                project='per_section_key_wiring',
                project_directory=self.tmp_dir,
                species_dict={'CH4': self._make_applied_spc_mock()},
                reactions=[],
                output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
                sp_level=Level(method='wb97m-v', basis='def2tzvpd', software='qchem'),
                arkane_level_of_theory=Level(method='wb97m-v', basis='def2tzvpd', software='qchem'),
                bac_type='p',
            )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        records = doc['species'][0]['energy_corrections']
        keys = {r['correction_type']: r['matched_arkane_key'] for r in records}
        self.assertEqual(keys, {'atom_energy': aec_key, 'bond_additivity': bac_key})
        bac = next(r for r in records if r['correction_type'] == 'bond_additivity')
        self.assertNotIn('parameter_table', bac)

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_freq_scale_factor_key_names_the_block_the_factor_came_from(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """A level that is in ARC's table publishes that table's entry key and its citation."""
        level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        write_output_yml(
            project='freq_scale_key',
            project_directory=self.tmp_dir,
            species_dict={'CH4': self._make_spc_mock()},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
            opt_level=level,
            freq_level=level,
            freq_scale_factor=0.988,
        )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        self.assertEqual(doc['freq_scale_factor_key'], 'wb97xd/def2tzvp, software: gaussian')
        self.assertIn('10.1021/ct100326h', doc['freq_scale_factor_source'])

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_a_level_absent_from_the_table_publishes_a_null_key(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """An unlisted level leaves both the key and the citation null rather than omitting them."""
        level = Level(method='totally_fake_method', basis='fake_basis')
        write_output_yml(
            project='freq_scale_key_absent',
            project_directory=self.tmp_dir,
            species_dict={'CH4': self._make_spc_mock()},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
            opt_level=level,
            freq_level=level,
            freq_scale_factor=0.99,
        )

        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        self.assertIn('freq_scale_factor_key', doc)
        self.assertIsNone(doc['freq_scale_factor_key'])
        self.assertIsNone(doc['freq_scale_factor_source'])

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_no_tmp_files_left(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """After a successful write, no .tmp files should remain."""
        spc = self._make_spc_mock()
        write_output_yml(
            project='cleanup_test',
            project_directory=self.tmp_dir,
            species_dict={'CH4': spc},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
        )
        out_dir = os.path.join(self.tmp_dir, 'output')
        leftover = [f for f in os.listdir(out_dir) if f.endswith('.tmp')]
        self.assertEqual(leftover, [])

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output.build_parser_evidence', side_effect=RuntimeError('evidence failed'))
    def test_evidence_failure_still_writes_output(self, mock_build, mock_pg):
        spc = self._make_spc_mock()
        write_output_yml(
            project='evidence_failure',
            project_directory=self.tmp_dir,
            species_dict={'CH4': spc},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
        )
        from arc.common import read_yaml_file
        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        self.assertEqual(doc['schema_version'], '1.4')
        self.assertNotIn('parser_evidence', doc)

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output.build_parser_evidence', side_effect=RuntimeError('evidence failed'))
    def test_evidence_failure_removes_the_previous_runs_sidecar(self, mock_build, mock_pg):
        """A run that cannot produce evidence must not leave the last run's beside its output.

        The sidecar is only interpretable against the ``output.yml`` naming its
        ``document_id``. A surviving sidecar from an earlier run sits beside a
        document with no descriptor at all, so nothing marks it stale and a
        consumer reads last week's Hessians as this run's.
        """
        out_dir = os.path.join(self.tmp_dir, 'output')
        os.makedirs(out_dir, exist_ok=True)
        stale_path = os.path.join(out_dir, 'parser_evidence.json')
        with open(stale_path, 'w') as handle:
            handle.write('{"document_id": "from_a_previous_run"}\n')

        spc = self._make_spc_mock()
        write_output_yml(
            project='evidence_failure',
            project_directory=self.tmp_dir,
            species_dict={'CH4': spc},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
        )
        doc = read_yaml_file(os.path.join(out_dir, 'output.yml'))
        self.assertNotIn('parser_evidence', doc)
        self.assertFalse(os.path.exists(stale_path))

    @patch('arc.output._compute_point_groups', return_value={})
    def test_evidence_is_replaced_before_output(self, mock_pg):
        spc = self._make_spc_mock()
        real_replace = os.replace
        destinations = []

        def recording_replace(source, destination):
            """Record each destination but a temporary one, which save_yaml_file() replaces before the final file."""
            if not os.fspath(destination).endswith('.tmp'):
                destinations.append(os.path.basename(destination))
            return real_replace(source, destination)

        with patch('os.replace', side_effect=recording_replace):
            write_output_yml(
                project='replace_order',
                project_directory=self.tmp_dir,
                species_dict={'CH4': spc},
                reactions=[],
                output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
            )
        self.assertEqual(destinations[-2:], ['parser_evidence.json', 'output.yml'])

    @patch('arc.output._compute_point_groups', return_value={})
    @patch('arc.output._get_arkane_provenance', return_value=(None, None))
    @patch('arc.output.get_git_commit', return_value=('', ''))
    def test_cost_metrics_section(self, mock_arc_git, mock_arkane_provenance, mock_pg):
        """Cost metrics should aggregate per-ESS execution time and core-hours."""
        from arc.common import read_yaml_file
        spc = self._make_spc_mock()
        records = [
            {'job_name': 'opt_a1', 'label': 'CH4', 'job_type': 'opt', 'job_adapter': 'gaussian',
             'server': 'server1', 'cpu_cores': 8, 'run_time_sec': 3600.0, 'job_status': 'done'},
            {'job_name': 'freq_a2', 'label': 'CH4', 'job_type': 'freq', 'job_adapter': 'gaussian',
             'server': 'server1', 'cpu_cores': 8, 'run_time_sec': None, 'job_status': 'done'},
            {'job_name': 'sp_a3', 'label': 'CH4', 'job_type': 'sp', 'job_adapter': 'orca',
             'server': 'server2', 'cpu_cores': 16, 'run_time_sec': 900.0, 'job_status': 'done'},
        ]
        write_output_yml(
            project='test_cost',
            project_directory=self.tmp_dir,
            species_dict={'CH4': spc},
            reactions=[],
            output_dict={'CH4': {'convergence': True, 'paths': {}, 'job_types': {}}},
            t0=datetime.datetime.now().timestamp() - 7200.0,  # started 2 hrs ago
            completed_job_records=records,
        )
        doc = read_yaml_file(os.path.join(self.tmp_dir, 'output', 'output.yml'))
        cm = doc['cost_metrics']
        self.assertAlmostEqual(cm['wall_time_hrs'], 2.0, places=2)
        self.assertEqual(cm['total_job_count'], 3)
        self.assertEqual(cm['jobs_missing_time'], 1)
        self.assertEqual(cm['jobs_missing_cores'], 0)
        self.assertAlmostEqual(cm['total_execution_time_hrs'], 1.25)
        self.assertAlmostEqual(cm['total_core_hours'], 12.0)
        self.assertEqual(cm['per_ess']['gaussian']['job_count'], 2)
        self.assertEqual(cm['per_ess']['gaussian']['jobs_missing_time'], 1)
        self.assertAlmostEqual(cm['per_ess']['gaussian']['execution_time_hrs'], 1.0)
        self.assertAlmostEqual(cm['per_ess']['gaussian']['core_hours'], 8.0)
        self.assertEqual(cm['per_ess']['orca']['job_count'], 1)
        self.assertAlmostEqual(cm['per_ess']['orca']['execution_time_hrs'], 0.25)
        self.assertAlmostEqual(cm['per_ess']['orca']['core_hours'], 4.0)


class TestGetPointGroupsScript(unittest.TestCase):
    """Tests for arc/scripts/get_point_groups.py helper functions (imported directly)."""

    def test_point_group_for_monoatomic(self):
        """Monoatomic species should return 'Kh' without calling the binary."""
        import importlib.util
        script_path = os.path.join(ARC_PATH, 'arc', 'scripts', 'get_point_groups.py')
        spec = importlib.util.spec_from_file_location('get_point_groups', script_path,
                                                       submodule_search_locations=[])
        # The script imports from 'common' which is in the scripts dir — add it to path
        import sys
        scripts_dir = os.path.join(ARC_PATH, 'arc', 'scripts')
        added = scripts_dir not in sys.path
        if added:
            sys.path.insert(0, scripts_dir)
        try:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            result = mod._point_group_for_species(['Ar'], [[0.0, 0.0, 0.0]])
            self.assertEqual(result, 'Kh')
        finally:
            if added:
                sys.path.remove(scripts_dir)

    def test_point_group_for_empty(self):
        import importlib.util
        import sys
        script_path = os.path.join(ARC_PATH, 'arc', 'scripts', 'get_point_groups.py')
        spec = importlib.util.spec_from_file_location('get_point_groups', script_path)
        scripts_dir = os.path.join(ARC_PATH, 'arc', 'scripts')
        added = scripts_dir not in sys.path
        if added:
            sys.path.insert(0, scripts_dir)
        try:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertIsNone(mod._point_group_for_species([], []))
            self.assertIsNone(mod._point_group_for_species(None, None))
        finally:
            if added:
                sys.path.remove(scripts_dir)

    def test_point_group_unknown_element(self):
        import importlib.util
        import sys
        script_path = os.path.join(ARC_PATH, 'arc', 'scripts', 'get_point_groups.py')
        spec = importlib.util.spec_from_file_location('get_point_groups', script_path)
        scripts_dir = os.path.join(ARC_PATH, 'arc', 'scripts')
        added = scripts_dir not in sys.path
        if added:
            sys.path.insert(0, scripts_dir)
        try:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            # 'Uuo' is not in the lookup table
            result = mod._point_group_for_species(['Uuo', 'H'], [[0, 0, 0], [1, 0, 0]])
            self.assertIsNone(result)
        finally:
            if added:
                sys.path.remove(scripts_dir)


class TestParseWavefunctionStabilityForOutput(unittest.TestCase):
    """
    Contains unit tests for the wavefunction stability entry written to output.yml.
    """

    def _write_log(self, body: str) -> str:
        """Write a Gaussian stability log to a temporary file and return its path."""
        with tempfile.NamedTemporaryFile(suffix='.log', mode='w', delete=False) as f:
            f.write(' Entering Gaussian System, Link 0=g16\n' + body)
            return f.name

    def test_freq_validity_reaches_the_output_record(self):
        """Test that output.yml carries the reference and the frequency-validity verdict"""
        body = ' SCF Done:  E(UwB97XD) =  -78.5936     A.U.\n' \
               ' Stability analysis using <AA,BB:AA,BB> singles matrix:\n' \
               ' Eigenvector   1:      Triplet-?Sym  Eigenvalue=-0.1434007  <S**2>=2.000\n' \
               ' The wavefunction has an RHF -> UHF instability.\n'
        path = self._write_log(body)
        try:
            result = _parse_wavefunction_stability(path, os.path.dirname(path))
            self.assertEqual(result['verdict'], 'external_instability')
            self.assertIn('restricted', result)
            self.assertIn('invalidates_analytic_freq', result)
            self.assertFalse(result['restricted'])
            self.assertTrue(result['invalidates_analytic_freq'])
            self.assertIsNotNone(result['log'])
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_restricted_external_instability_reaches_output_as_valid(self):
        """Test that a restricted external instability is recorded as not invalidating the freq"""
        body = ' SCF Done:  E(RwB97XD) =  -78.5936     A.U.\n' \
               ' Stability analysis using <AA,BB:AA,BB> singles matrix:\n' \
               ' The wavefunction has an RHF -> UHF instability.\n'
        path = self._write_log(body)
        try:
            result = _parse_wavefunction_stability(path, os.path.dirname(path))
            self.assertTrue(result['restricted'])
            self.assertFalse(result['invalidates_analytic_freq'])
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_no_stability_log_yields_nothing(self):
        """Test that a species with no stability analysis records no entry"""
        self.assertIsNone(_parse_wavefunction_stability(None, '/tmp'))
        self.assertIsNone(_parse_wavefunction_stability('/nonexistent/stability.log', '/tmp'))

class TestBacIsAppliedTo(unittest.TestCase):
    """Which species ARC actually routes through a BAC-applying Arkane run.

    ``arc/processor.py`` invokes the kinetics statmech adapter with
    ``bac_type=None`` and skips transition states when collecting species for
    the thermo adapter, so a rates-only project applies no bond additivity
    correction to anything and a TS never receives one from any run. Reporting
    one under ``energy_corrections`` would name a correction Arkane never made.
    """

    @staticmethod
    def _spc(is_ts=False, compute_thermo=True):
        spc = MagicMock()
        spc.is_ts = is_ts
        spc.compute_thermo = compute_thermo
        return spc

    def test_an_ordinary_species_on_a_thermo_run_gets_a_bac(self):
        self.assertTrue(_bac_is_applied_to(self._spc(), compute_thermo=True))

    def test_a_rates_only_run_applies_no_bac_at_all(self):
        self.assertFalse(_bac_is_applied_to(self._spc(), compute_thermo=False))

    def test_a_transition_state_never_gets_a_bac(self):
        self.assertFalse(_bac_is_applied_to(self._spc(is_ts=True), compute_thermo=True))

    def test_a_species_excluded_from_thermo_gets_no_bac(self):
        self.assertFalse(_bac_is_applied_to(self._spc(compute_thermo=False), compute_thermo=True))


class TestBuildAppliedCorrectionsForSpecies(unittest.TestCase):
    """Direct tests for `_build_energy_corrections_for_species`.

    Stubs the rmg_env script's per-label result so we don't depend on the
    Arkane subprocess; the helper's job is purely shape-translation.
    """

    def _lot(self):
        return Level(method='wb97xd3', basis='def2tzvp', software='qchem')

    def _aec_block(self):
        return {
            'value': -0.0234,
            'value_unit': 'hartree',
            'components': [
                {'component_kind': 'atom', 'key': 'C', 'multiplicity': 1,
                 'parameter_value': -37.84993993, 'parameter_unit': 'hartree',
                 'contribution_value': -0.015},
                {'component_kind': 'atom', 'key': 'H', 'multiplicity': 4,
                 'parameter_value': -0.49991749, 'parameter_unit': 'hartree',
                 'contribution_value': -0.008},
            ],
        }

    def _pbac_block(self):
        return {
            'value': -0.694,
            'value_unit': 'kcal_mol',
            'bac_type': 'p',
            'components': [
                {'component_kind': 'bond', 'key': 'C-H', 'multiplicity': 4,
                 'parameter_value': -0.1735, 'parameter_unit': 'kcal_mol',
                 'contribution_value': -0.694},
            ],
        }

    def _mbac_block(self):
        return {
            'value': -0.056,
            'value_unit': 'kcal_mol',
            'bac_type': 'm',
        }

    def test_aec_total_emitted(self):
        sc = {'CH4': {'aec': self._aec_block()}}
        out = _build_energy_corrections_for_species('CH4', sc, self._lot(), 'p')
        roles = [e['correction_type'] for e in out]
        self.assertIn('atom_energy', roles)
        aec = next(e for e in out if e['correction_type'] == 'atom_energy')
        self.assertAlmostEqual(aec['total']['value'], -0.0234)
        self.assertEqual(aec['total']['unit'], 'hartree')
        self.assertEqual(aec['model'], 'arkane_atom_energy')

    def test_aec_components_sum_to_total(self):
        # Use values that arithmetically sum exactly so the test
        # asserts the producer doesn't drop or rescale rows.
        block = {
            'value': -0.030,
            'value_unit': 'hartree',
            'components': [
                {'component_kind': 'atom', 'key': 'C', 'multiplicity': 1,
                 'parameter_value': -37.85, 'parameter_unit': 'hartree',
                 'contribution_value': -0.018},
                {'component_kind': 'atom', 'key': 'H', 'multiplicity': 4,
                 'parameter_value': -0.5, 'parameter_unit': 'hartree',
                 'contribution_value': -0.012},
            ],
        }
        sc = {'X': {'aec': block}}
        out = _build_energy_corrections_for_species('X', sc, self._lot(), None)
        aec = next(e for e in out if e['correction_type'] == 'atom_energy')
        total = sum(c['contribution_value'] for c in aec['components'])
        self.assertAlmostEqual(total, aec['total']['value'], places=6)

    def test_pbac_total_and_components(self):
        sc = {'CH4': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species('CH4', sc, self._lot(), 'p')
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertEqual(bac['model'], 'petersson')
        self.assertEqual(bac['total']['unit'], 'kcal_mol')
        self.assertEqual(len(bac['components']), 1)
        self.assertEqual(bac['components'][0]['key'], 'C-H')

    def test_mbac_total_only_no_components(self):
        sc = {'CH4': {'aec': self._aec_block(), 'bac': self._mbac_block()}}
        out = _build_energy_corrections_for_species('CH4', sc, self._lot(), 'm')
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertEqual(bac['model'], 'melius')
        self.assertEqual(bac['components'], [])

    def test_pbac_keeps_the_applied_components_and_lists_the_skipped_bonds(self):
        """Arkane applies the bonds it has a parameter for and skips the rest, so the components sum to the total."""
        block = self._pbac_block()
        block['value'] = -0.694
        block['components'].append({'component_kind': 'bond', 'key': 'C#N', 'multiplicity': 2,
                                    'parameter_value': None, 'parameter_unit': 'kcal_mol',
                                    'contribution_value': None})
        sc = {'X': {'aec': self._aec_block(), 'bac': block}}
        out = _build_energy_corrections_for_species('X', sc, self._lot(), 'p')
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertEqual([component['key'] for component in bac['components']], ['C-H'])
        self.assertAlmostEqual(sum(component['contribution_value'] for component in bac['components']),
                               bac['total']['value'])
        self.assertEqual(bac['skipped_components'], [{'bond': 'C#N', 'count': 2}])

    def test_skipped_components_apply_to_a_petersson_record_only(self):
        """Empty when every Petersson bond has a parameter, and null for an atom-energy or a Melius record."""
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species('X', sc, self._lot(), 'p')
        self.assertEqual({record['correction_type']: record['skipped_components'] for record in out},
                         {'atom_energy': None, 'bond_additivity': []})
        sc = {'X': {'aec': self._aec_block(), 'bac': self._mbac_block()}}
        out = _build_energy_corrections_for_species('X', sc, self._lot(), 'm')
        self.assertEqual([record['skipped_components'] for record in out], [None, None])

    def test_units_are_explicit(self):
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species('X', sc, self._lot(), 'p')
        units = {e['correction_type']: e['total']['unit'] for e in out}
        self.assertEqual(units['atom_energy'], 'hartree')
        self.assertEqual(units['bond_additivity'], 'kcal_mol')

    def test_missing_correction_omits_silently(self):
        # AEC failed (no 'aec' key), BAC succeeded → only BAC emitted.
        sc = {'X': {'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species('X', sc, self._lot(), 'p')
        roles = [e['correction_type'] for e in out]
        self.assertEqual(roles, ['bond_additivity'])

    def test_no_data_returns_empty_list(self):
        out = _build_energy_corrections_for_species('X', {}, self._lot(), 'p')
        self.assertEqual(out, [])

    def test_bac_type_none_omits_bac(self):
        # Even if a BAC block is present, bac_type=None means no BAC role.
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species('X', sc, self._lot(), None)
        roles = [e['correction_type'] for e in out]
        self.assertEqual(roles, ['atom_energy'])

    # ---- provenance of the parameters each record was computed from ----

    def test_each_record_names_the_key_matched_in_its_own_section(self):
        """The two sections are matched independently, so the two records may differ."""
        aec_key = "LevelOfTheory(method='wb97xd3',basis='def2tzvp',software='qchem')"
        bac_key = "LevelOfTheory(method='wb97xd3',basis='def2tzvp')"
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'p', aec_key=aec_key, bac_key=bac_key,
        )
        self.assertEqual([e['matched_arkane_key'] for e in out], [aec_key, bac_key])
        self.assertNotEqual(aec_key, bac_key)

    def test_a_refit_vintage_bac_key_is_reported_on_the_bac_record(self):
        """A BAC block refit under a later vintage is named by that block's own key."""
        aec_key = "LevelOfTheory(method='wb97mv',basis='def2tzvpd',software='qchem')"
        bac_key = "LevelOfTheory(method='wb97mv2023',basis='def2tzvpd',software='qchem')"
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'p', aec_key=aec_key, bac_key=bac_key,
        )
        aec = next(e for e in out if e['correction_type'] == 'atom_energy')
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertEqual(aec['matched_arkane_key'], aec_key)
        self.assertEqual(bac['matched_arkane_key'], bac_key)

    def test_an_unmatched_bac_key_is_reported_as_null_not_as_the_aec_key(self):
        """An unmatched BAC section leaves the field present and null."""
        aec_key = "LevelOfTheory(method='wb97xd3',basis='def2tzvp',software='qchem')"
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'p', aec_key=aec_key, bac_key=None,
        )
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertIn('matched_arkane_key', bac)
        self.assertIsNone(bac['matched_arkane_key'])
        aec = next(e for e in out if e['correction_type'] == 'atom_energy')
        self.assertEqual(aec['matched_arkane_key'], aec_key)

    def test_an_unmatched_aec_key_leaves_the_bac_record_naming_its_own_key(self):
        """The AEC record's null key does not erase the BAC record's."""
        bac_key = "LevelOfTheory(method='wb97xd3',basis='def2tzvp')"
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'p', aec_key=None, bac_key=bac_key,
        )
        aec = next(e for e in out if e['correction_type'] == 'atom_energy')
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertIsNone(aec['matched_arkane_key'])
        self.assertEqual(bac['matched_arkane_key'], bac_key)

    def test_matched_arkane_key_is_none_when_the_caller_supplies_no_keys(self):
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species('X', sc, self._lot(), 'p')
        for correction in out:
            self.assertIsNone(correction['matched_arkane_key'])

    def test_level_of_theory_and_matched_arkane_key_are_not_conflated(self):
        """``level_of_theory`` is what ARC ran; ``matched_arkane_key`` is what Arkane matched."""
        aec_key = "LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian')"
        sc = {'X': {'aec': self._aec_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), None, aec_key=aec_key,
        )
        aec = next(e for e in out if e['correction_type'] == 'atom_energy')
        self.assertIsInstance(aec['level_of_theory'], dict)
        self.assertEqual(aec['level_of_theory']['method'], 'wb97xd3')
        self.assertEqual(aec['level_of_theory']['software'], 'qchem')
        self.assertIsInstance(aec['matched_arkane_key'], str)
        self.assertEqual(aec['matched_arkane_key'], aec_key)
        self.assertNotEqual(aec['level_of_theory'], aec['matched_arkane_key'])

    # ---- scheme parameter tables (atom_params / bond_params) ----

    def test_aec_scheme_includes_atom_params_from_run_table(self):
        # ARC's run-level atom_energy_corrections dict is the source of
        # truth for AEC scheme parameters; without atom_params the
        # downstream energy_correction_scheme_atom_param table never gets
        # populated even though the applied row lands. Sorted-by-element
        # for deterministic output.yml.
        aec_table = {'C': -37.84706, 'H': -0.50066}
        sc = {'X': {'aec': self._aec_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'p', aec_table=aec_table, bac_table=None,
        )
        aec = next(e for e in out if e['correction_type'] == 'atom_energy')
        self.assertEqual(
            aec['reference_atom_energies']['values'],
            {'C': -37.84706, 'H': -0.50066},
        )

    def test_pbac_scheme_includes_bond_params_from_run_table(self):
        bac_table = {'C-H': -0.17350, 'C=O': -2.63454}
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'p', aec_table=None, bac_table=bac_table,
        )
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertEqual(
            bac['parameter_table']['values'],
            {'C-H': -0.17350, 'C=O': -2.63454},
        )

    def test_pbac_parameter_table_emitted_when_the_bac_key_is_the_applied_key(self):
        """The BAC table is emitted when the BAC-matched key is the key the numbers came from."""
        key = "LevelOfTheory(method='wb97xd3',basis='def2tzvp',software='qchem')"
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'p', bac_table={'C-H': -0.17350},
            aec_key=key, bac_key=key,
        )
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertEqual(bac['parameter_table']['values'], {'C-H': -0.17350})

    def test_pbac_parameter_table_omitted_when_the_bac_key_differs_from_the_applied_key(self):
        """A BAC table matched under a different key than the applied one is omitted."""
        aec_key = "LevelOfTheory(method='wb97xd3',basis='def2tzvp',software='qchem')"
        bac_key = "LevelOfTheory(method='wb97xd3',basis='def2tzvp')"
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'p', bac_table={'C-H': -0.17350},
            aec_key=aec_key, bac_key=bac_key,
        )
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertNotIn('parameter_table', bac)
        self.assertEqual(bac['matched_arkane_key'], bac_key)
        self.assertAlmostEqual(bac['total']['value'], -0.694)

    def test_pbac_parameter_table_omitted_when_no_bac_key_matched(self):
        """An unmatched BAC key omits the BAC table while the total and components stay."""
        aec_key = "LevelOfTheory(method='wb97xd3',basis='def2tzvp',software='qchem')"
        sc = {'X': {'aec': self._aec_block(), 'bac': self._pbac_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'p', bac_table={'C-H': -0.17350},
            aec_key=aec_key, bac_key=None,
        )
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertNotIn('parameter_table', bac)
        self.assertEqual(len(bac['components']), 1)

    def test_parameter_table_unit_is_the_table_unit_not_the_total_unit(self):
        """Parameter tables carry their own source unit, not the total block's.

        The values come from the Arkane AEC/BAC tables (Hartree and kcal/mol
        respectively) while ``total.unit`` describes the per-species total. The
        two are independent, so a divergent total unit must not relabel the
        per-parameter values.
        """
        aec_block = self._aec_block()
        aec_block['value_unit'] = 'kj_mol'
        bac_block = self._pbac_block()
        bac_block['value_unit'] = 'kj_mol'
        sc = {'X': {'aec': aec_block, 'bac': bac_block}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'p',
            aec_table={'C': -37.84706}, bac_table={'C-H': -0.17350},
        )
        aec = next(e for e in out if e['correction_type'] == 'atom_energy')
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertEqual(aec['reference_atom_energies']['unit'], 'hartree')
        self.assertEqual(aec['reference_atom_energies']['applied_as'], 'subtracted')
        self.assertEqual(bac['parameter_table']['unit'], 'kcal_mol')
        self.assertEqual(aec['total']['unit'], 'kj_mol')
        self.assertEqual(bac['total']['unit'], 'kj_mol')

    def test_mbac_scheme_omits_params(self):
        # Per spec: Melius BAC parameters are atom-pair / length / neighbor /
        # molecular and don't fit SchemeBondParamPayload's bond-key shape.
        # The producer must NOT fabricate or coerce them — emit total only.
        bac_table = {'C-H': -0.17350}  # would coerce, but we must not
        sc = {'X': {'aec': self._aec_block(), 'bac': self._mbac_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'm', aec_table=None, bac_table=bac_table,
        )
        bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
        self.assertEqual(bac['model'], 'melius')
        self.assertNotIn('parameter_table', bac)

    def test_a_nested_melius_table_degrades_instead_of_raising(self):
        """Arkane's real Melius table is nested and must not reach the flattener.

        ``write_output_yml``'s caller logs and discards any exception, taking
        the whole document with it, so a ``TypeError`` here would silently cost
        an entire run its ``output.yml``. The record omits the parameter table
        rather than raising, whichever ``bac_type`` is in play.
        """
        nested = {
            'atom_corr': {'C': 0.20491, 'H': -2.06284},
            'bond_corr_length': {'C': 0.05644, 'H': 1.07830},
            'bond_corr_neighbor': {'C': -0.09439, 'H': -0.17906},
            'mol_corr': -3.782190737782739,
        }
        self.assertIsNone(_flat_parameter_values(nested))
        self.assertIsNone(_flat_parameter_values(None))
        self.assertEqual(_flat_parameter_values({'C-H': -0.1735}), {'C-H': -0.1735})
        for bac_type, block in (('m', self._mbac_block()), ('p', self._pbac_block())):
            with self.subTest(bac_type=bac_type):
                sc = {'X': {'aec': self._aec_block(), 'bac': block}}
                out = _build_energy_corrections_for_species(
                    'X', sc, self._lot(), bac_type, aec_table=None, bac_table=nested,
                    aec_key='k', bac_key='k',
                )
                bac = next(e for e in out if e['correction_type'] == 'bond_additivity')
                self.assertNotIn('parameter_table', bac)

    def test_aec_scheme_omits_atom_params_when_table_missing(self):
        # Backward compat: when aec_table isn't supplied (caller predates
        # this fix, or output.yml was written without it), the scheme still
        # has identity but no atom_params field — schema treats it as []
        # via the default factory.
        sc = {'X': {'aec': self._aec_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), 'p', aec_table=None, bac_table=None,
        )
        aec = next(e for e in out if e['correction_type'] == 'atom_energy')
        self.assertNotIn('reference_atom_energies', aec)

    def test_atom_params_sorted_for_determinism(self):
        # Stable insertion order matters for the idempotency hash
        # downstream consumers compute over the payload.
        aec_table = {'O': -75.07, 'H': -0.5, 'C': -37.85}
        sc = {'X': {'aec': self._aec_block()}}
        out = _build_energy_corrections_for_species(
            'X', sc, self._lot(), None, aec_table=aec_table, bac_table=None,
        )
        aec = next(e for e in out if e['correction_type'] == 'atom_energy')
        self.assertEqual(list(aec['reference_atom_energies']['values']), ['C', 'H', 'O'])


class TestComputeSpeciesCorrections(unittest.TestCase):
    """Tests for `_compute_species_corrections` orchestration (subprocess call)."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        os.makedirs(os.path.join(self.tmp_dir, 'output'), exist_ok=True)

    def _spc(self, label='CH4'):
        spc = MagicMock()
        spc.label = label
        spc.multiplicity = 1
        spc.bond_corrections = {'C-H': 4}
        spc.final_xyz = {'symbols': ('C', 'H', 'H', 'H', 'H'),
                         'isotopes': (12, 1, 1, 1, 1),
                         'coords': ((0, 0, 0), (0.6, 0.6, 0.6),
                                    (-0.6, -0.6, 0.6), (-0.6, 0.6, -0.6),
                                    (0.6, -0.6, -0.6))}
        spc.initial_xyz = None
        return spc

    AEC_KEY = "LevelOfTheory(method='wb97xd3',basis='def2tzvp',software='qchem')"
    BAC_KEY = "LevelOfTheory(method='wb97xd3',basis='def2tzvp')"

    @staticmethod
    def _script_result(label='CH4'):
        return {'species': [
            {'label': label,
             'aec': {'value': -0.02, 'value_unit': 'hartree', 'components': []},
             'bac': {'value': -0.7, 'value_unit': 'kcal_mol', 'components': []}},
        ]}

    def test_returns_empty_when_no_atom_energy_key_matched(self):
        """Without an atom-energy key Arkane applies no corrections, so none are computed."""
        with patch('arc.output.execute_command') as mock_exec:
            out = _compute_species_corrections({'CH4': self._spc()}, None, 'p', self.tmp_dir)
        self.assertEqual(out, {})
        mock_exec.assert_not_called()

    def test_returns_empty_when_no_species_have_xyz(self):
        spc = self._spc()
        spc.final_xyz = None
        spc.initial_xyz = None
        with patch('arc.output.execute_command') as mock_exec:
            out = _compute_species_corrections({'CH4': spc}, self.AEC_KEY, 'p', self.tmp_dir)
        self.assertEqual(out, {})
        mock_exec.assert_not_called()

    def test_invokes_subprocess_with_batched_input(self):
        with patch('arc.output.execute_command', return_value=('', '')) as mock_exec, \
             patch('arc.output.read_yaml_file', return_value=self._script_result()), \
             patch('arc.output.save_yaml_file') as mock_save:
            out = _compute_species_corrections(
                {'CH4': self._spc()}, self.AEC_KEY, 'p', self.tmp_dir,
            )
        self.assertEqual(mock_exec.call_count, 1)
        self.assertIn('CH4', out)
        self.assertEqual(out['CH4']['aec']['value'], -0.02)
        self.assertEqual(out['CH4']['bac']['value'], -0.7)
        save_call = mock_save.call_args
        content = save_call[1].get('content') or save_call[0][1]
        self.assertEqual(content['level_of_theory'], self.AEC_KEY)
        self.assertEqual(content['bac_type'], 'p')
        self.assertEqual(len(content['species']), 1)
        self.assertEqual(content['species'][0]['label'], 'CH4')
        self.assertEqual(content['species'][0]['atoms'], {'C': 1, 'H': 4})
        self.assertEqual(content['species'][0]['bonds'], {'C-H': 4})
        self.assertEqual(content['species'][0]['multiplicity'], 1)

    def test_both_corrections_computed_from_the_atom_energy_key_in_one_pass(self):
        """The AEC and the BAC come from a single invocation keyed on the atom-energy key."""
        with patch('arc.output.execute_command', return_value=('', '')) as mock_exec, \
             patch('arc.output.read_yaml_file', return_value=self._script_result()), \
             patch('arc.output.save_yaml_file') as mock_save:
            out = _compute_species_corrections(
                {'CH4': self._spc()}, self.AEC_KEY, 'p', self.tmp_dir,
            )
        self.assertEqual(mock_exec.call_count, 1)
        contents = [(c[1].get('content') or c[0][1]) for c in mock_save.call_args_list]
        self.assertEqual([c['level_of_theory'] for c in contents], [self.AEC_KEY])
        self.assertEqual(contents[0]['bac_type'], 'p')
        self.assertEqual(contents[0]['species'][0]['atoms'], {'C': 1, 'H': 4})
        self.assertEqual(out['CH4']['aec']['value'], -0.02)
        self.assertEqual(out['CH4']['bac']['value'], -0.7)

    def test_no_pass_is_keyed_on_the_bac_section_key(self):
        """A BAC-section key that differs from the atom-energy key drives no invocation."""
        with patch('arc.output.execute_command', return_value=('', '')), \
             patch('arc.output.read_yaml_file', return_value=self._script_result()), \
             patch('arc.output.save_yaml_file') as mock_save:
            _compute_species_corrections({'CH4': self._spc()}, self.AEC_KEY, 'p', self.tmp_dir)
        contents = [(c[1].get('content') or c[0][1]) for c in mock_save.call_args_list]
        self.assertNotIn(self.BAC_KEY, [c['level_of_theory'] for c in contents])

    def test_subprocess_failure_returns_empty(self):
        with patch('arc.output.execute_command', side_effect=RuntimeError('boom')):
            out = _compute_species_corrections(
                {'CH4': self._spc()}, self.AEC_KEY, 'p', self.tmp_dir,
            )
        self.assertEqual(out, {})


class TestScanCalculations(unittest.TestCase):
    """Tests for tool-neutral rotor-scan result export.

    Covers two layers:
    - ``_build_scan_result_for_rotor`` preserves scientific scan facts,
      returning ``None`` when the input is unusable.
    - ``_build_rotor_scans`` aggregates across ``rotors_dict`` and
      filters non-1D / failed / unparseable rotors.
    - ``_get_torsions`` attaches ``source_scan_key`` only when
      the corresponding scan log is on disk.
    """

    SCAN_LOG = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'sBuOH.out')

    def _rotor(self, **overrides) -> dict:
        """Build a rotor-dict with sensible defaults; override per-test."""
        rotor: dict = {
            'success': True,
            'scan': [1, 2, 3, 4],
            'pivots': [2, 3],
            'symmetry': 3,
            'type': 'HinderedRotor',
            'scan_path': self.SCAN_LOG,
            'dimensions': 1,
        }
        rotor.update(overrides)
        return rotor

    def test_build_scan_result_happy_path(self):
        """Real Gaussian scan log → fully populated scan_result dict."""
        result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNotNone(result)
        self.assertEqual(result['dimension'], 1)
        self.assertTrue(result['relaxed'])
        # zero_energy_reference_hartree = min absolute energy on the curve.
        self.assertIsInstance(result['zero_energy_reference_hartree'], float)
        # One coordinate, dihedral, atoms 1–4, 1-based, with symmetry.
        coord = result['coordinate']
        self.assertEqual(coord['coordinate_type'], 'dihedral')
        self.assertEqual(coord['atom_indices'], [1, 2, 3, 4])
        self.assertEqual(coord['index_base'], 1)
        self.assertEqual(coord['unit'], 'degree')
        self.assertEqual(coord['symmetry_number'], 3)
        self.assertEqual(coord['sample_count'], len(result['samples']))
        # Samples carry source index, angle, energies, and ARC-format geometry
        # text straight from ``parse_1d_scan_full_result()['geometries']``.
        self.assertGreater(len(result['samples']), 0)
        first = result['samples'][0]
        self.assertEqual(first['source_index'], 0)
        self.assertIn('angle_degrees', first)
        self.assertIn('relative_energy_kj_mol', first)
        self.assertIn('electronic_energy_hartree', first)
        self.assertNotIn('xyz', first)
        # First point's relative energy ≈ 0 by zero-shift convention.
        self.assertAlmostEqual(first['relative_energy_kj_mol'], 1.5753056e-05,
                               places=6)

    def test_sample_absolute_energies_are_index_aligned(self):
        """Each sample's absolute energy is the one at its own index, not a neighbour's.

        ``relative_energy_kj_mol`` was pinned to an exact value but
        ``electronic_energy_hartree`` was only asserted present, so an off-by-one
        in the absolute-energy lookup attached the wrong point's energy to every
        exported sample without failing anything. Pin the correspondence itself:
        the absolute energies must reproduce the relative curve.
        """
        result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        samples = result['samples']
        absolute = [s['electronic_energy_hartree'] for s in samples]
        relative = [s['relative_energy_kj_mol'] for s in samples]
        self.assertEqual(len(absolute), len(relative))
        # The zero reference is the minimum of the absolute curve, and
        # rel = (abs - min) * E_h_kJmol, point for point.
        self.assertAlmostEqual(result['zero_energy_reference_hartree'], min(absolute), places=10)
        for index, (abs_e, rel_e) in enumerate(zip(absolute, relative)):
            self.assertAlmostEqual((abs_e - min(absolute)) * E_h_kJmol, rel_e, places=4,
                                   msg=f'absolute/relative energies disagree at sample {index}')
        # And the ordering is genuinely non-trivial, so the check has teeth.
        self.assertGreater(max(relative) - min(relative), 1.0)

    def test_build_scan_result_no_log(self):
        """Empty scan_path → None, never an exception."""
        rotor = self._rotor(scan_path='')
        self.assertIsNone(_build_scan_result_for_rotor(rotor, '/tmp/project'))

    def test_build_scan_result_missing_log(self):
        """Path that doesn't resolve to a real file → None."""
        rotor = self._rotor(scan_path='/nonexistent/does/not/exist.log')
        self.assertIsNone(_build_scan_result_for_rotor(rotor, '/tmp/project'))

    def test_build_scan_result_malformed_atom_indices(self):
        """Non-quartet ``scan`` field → None (no fabricated atom list)."""
        rotor = self._rotor(scan=[1, 2, 3])  # only 3 atoms
        self.assertIsNone(_build_scan_result_for_rotor(rotor, '/tmp/project'))

    def test_build_scan_result_on_an_unparseable_log_returns_none(self):
        """``parse_1d_scan_full_result`` honours its never-raises contract, so the
        builder carries no exception handling: a log that yields nothing — here an
        empty file, which used to raise ``TypeError`` out of the wrapper — still
        returns ``None`` rather than propagating."""
        project_directory = tempfile.mkdtemp(prefix='test_build_scan_result_')
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        empty_log = os.path.join(project_directory, 'empty.out')
        with open(empty_log, 'w'):
            pass
        result = _build_scan_result_for_rotor(self._rotor(scan_path=empty_log), project_directory)
        self.assertIsNone(result)

    def test_build_scan_result_missing_relative_energies_returns_none(self):
        """Parser returning empty energies → None, even with angles present."""
        with patch('arc.output.parse_1d_scan_full_result',
                   return_value={
                       'angles_deg': [0.0, 90.0],
                       'relative_energies_kj_mol': None,
                       'absolute_energies_hartree': None,
                       'zero_energy_reference_hartree': None,
                       'geometries': None,
                   }):
            result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNone(result)

    def test_build_scan_calculations_emits_one_per_rotor(self):
        """Two successful 1D rotors → two scan_rotor_<i> entries."""
        spc = MagicMock()
        spc.rotors_dict = {0: self._rotor(), 1: self._rotor()}
        calcs = _build_rotor_scans(spc, '/tmp/project')
        self.assertEqual(len(calcs), 2)
        self.assertEqual(calcs[0]['key'], 'scan_rotor_0')
        self.assertEqual(calcs[1]['key'], 'scan_rotor_1')
        self.assertIn('source_log', calcs[0])
        self.assertEqual(calcs[0]['result']['dimension'], 1)

    def test_a_scan_record_states_the_program_of_its_own_log(self):
        """``ess_software`` and ``ess_version`` are identified from the scan log's banner, per rotor"""
        orca_log = os.path.join(ARC_TESTING_PATH, 'orca_example_opt.log')
        calcs = _build_rotor_scans(MagicMock(rotors_dict={0: self._rotor()}), '/tmp/project')
        self.assertEqual(calcs[0]['ess_software'], 'gaussian')
        self.assertIn('Gaussian', calcs[0]['ess_version'])
        with patch('arc.output._build_scan_result_for_rotor', return_value={'dimension': 1}):
            orca_calcs = _build_rotor_scans(MagicMock(rotors_dict={0: self._rotor(scan_path=orca_log)}), '/tmp/project')
        self.assertEqual(orca_calcs[0]['ess_software'], 'orca')
        self.assertIn('ORCA', orca_calcs[0]['ess_version'])

    def test_a_scan_record_without_a_readable_banner_states_null(self):
        """A missing log, or one that states no program, gives null and never raises"""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        bannerless = os.path.join(scratch, 'scan.log')
        with open(bannerless, 'w') as f:
            f.write('no program banner here\n')
        for scan_path in ('/nonexistent/scan.log', bannerless):
            with self.subTest(scan_path=scan_path), \
                    patch('arc.output._build_scan_result_for_rotor', return_value={'dimension': 1}):
                calcs = _build_rotor_scans(MagicMock(rotors_dict={0: self._rotor(scan_path=scan_path)}), '/tmp/project')
                self.assertIsNone(calcs[0]['ess_software'])
                self.assertIsNone(calcs[0]['ess_version'])

    def test_build_scan_calculations_skips_failed_rotor(self):
        """An unsuccessful rotor (success is not True) is filtered, even with a real scan log.

        ``_build_rotor_scan_entry`` is the only place that decides whether a
        rotor yields a ``rotor_scans`` record, so the consumer cannot drift
        from the producer: a rejected rotor never gets a scan-calculation
        record here, full stop. (Its evidence, when a log survives on disk,
        is instead recorded directly on ``statmech.rejected_torsions[].source_log`` --
        see ``_get_rejected_torsions`` -- without going through this gate.)
        """
        spc = MagicMock()
        spc.rotors_dict = {
            0: self._rotor(),                     # ok
            1: self._rotor(success=False),        # filtered
        }
        calcs = _build_rotor_scans(spc, '/tmp/project')
        self.assertEqual([c['key'] for c in calcs], ['scan_rotor_0'])

    def test_build_scan_calculations_skips_pending_rotor(self):
        """A pending rotor (success=None) is filtered even with a leftover scan path.

        ARC has not decided its fate yet -- a stray ``scan_path`` (e.g. from a
        previous conformer or mid-troubleshooting) is not evidence of
        anything final, so no record is emitted for it.
        """
        spc = MagicMock()
        spc.rotors_dict = {
            0: self._rotor(),                       # success=True, ok
            1: self._rotor(success=None),           # pending -> filtered
        }
        calcs = _build_rotor_scans(spc, '/tmp/project')
        self.assertEqual([c['key'] for c in calcs], ['scan_rotor_0'])

    def test_build_scan_calculations_skips_nd(self):
        """ND rotors are deferred — only 1D scans are emitted today."""
        spc = MagicMock()
        spc.rotors_dict = {
            0: self._rotor(),                  # 1D, ok
            1: self._rotor(dimensions=2),      # ND, skipped
        }
        calcs = _build_rotor_scans(spc, '/tmp/project')
        self.assertEqual([c['key'] for c in calcs], ['scan_rotor_0'])

    def test_build_scan_calculations_skips_unparseable(self):
        """Unparseable scan (no log on disk) → no calc, no exception."""
        spc = MagicMock()
        spc.rotors_dict = {
            0: self._rotor(scan_path=''),  # log missing → skipped
            1: self._rotor(),              # ok
        }
        calcs = _build_rotor_scans(spc, '/tmp/project')
        self.assertEqual([c['key'] for c in calcs], ['scan_rotor_1'])

    def test_get_torsions_attaches_scan_key_when_log_present(self):
        """``source_scan_calculation_key`` matches the scan calc key only when log resolves."""
        spc = MagicMock()
        spc.rotors_dict = {
            0: {
                'success': True,
                'scan': [1, 2, 3, 4],
                'pivots': [2, 3],
                'symmetry': 3,
                'type': 'HinderedRotor',
                'scan_path': self.SCAN_LOG,
                'dimensions': 1,
            },
            7: {  # intentional non-contiguous index — keys must use the dict key.
                'success': True,
                'scan': [5, 6, 7, 8],
                'pivots': [6, 7],
                'symmetry': 1,
                'type': 'HinderedRotor',
                'scan_path': '',
                'dimensions': 1,
            },
        }
        torsions = _get_torsions(spc, '/tmp/project')
        self.assertEqual(len(torsions), 2)
        self.assertEqual(torsions[0]['source_scan_key'], 'scan_rotor_0')
        # Second rotor has no scan log on disk → no fabricated key.
        self.assertIsNone(torsions[1]['source_scan_key'])

    def test_get_rejected_torsions_attaches_source_log_when_invalidated_rotor_has_real_log(self):
        """A rejected rotor with a genuine on-disk scan carries its evidence path directly.

        This is recorded from ``rotors_dict``'s own ``scan_path`` (via
        ``_resolve_scan_path`` / ``_make_rel_path``, the same relative-path
        treatment ``rotor_scans[].source_log`` gets) -- not via a
        ``rotor_scans`` key, since rejected rotors never get a
        ``rotor_scans`` record (see ``test_build_scan_calculations_skips_failed_rotor``).
        """
        spc = MagicMock()
        spc.rotors_dict = {
            0: {
                'success': False,
                'scan': [1, 2, 3, 4],
                'pivots': [2, 3],
                'scan_path': self.SCAN_LOG,
                'dimensions': 1,
                'invalidation_reason': 'rotor set too many (5) times',
            },
            7: {  # intentional non-contiguous index — keys must use the dict key.
                'success': False,
                'scan': [5, 6, 7, 8],
                'pivots': [6, 7],
                'scan_path': '',
                'dimensions': 1,
                'invalidation_reason': '',
            },
        }
        # Use a project_directory that is a real ancestor of SCAN_LOG (rather
        # than the unrelated '/tmp/project' used elsewhere in this class) so
        # the expected relative path is a fixed, portable literal -- not a
        # value recomputed with the implementation's own os.path.relpath
        # call, which would pass no matter what _make_rel_path actually does.
        project_directory = os.path.dirname(ARC_TESTING_PATH)  # .../arc
        rejected = _get_rejected_torsions(spc, project_directory)
        self.assertEqual(len(rejected), 2)
        by_index = {entry['rotor_index']: entry for entry in rejected}
        self.assertEqual(by_index[0]['source_log'], os.path.join('testing', 'rotor_scans', 'sBuOH.out'))
        self.assertEqual(by_index[0]['dimension'], 1)
        # Second rejected rotor has no scan log on disk -> field is omitted, not null.
        self.assertNotIn('source_log', by_index[7])

    def test_get_rejected_torsions_survives_a_missing_on_disk_log(self):
        """``scan_path`` set but the file is gone -> ``source_log`` omitted, rejection still emitted.

        This is D1/(a) from round 4 review: a restart-restored rejected
        rotor's ``scan_path`` is only repaired (see ``arc/main.py``) for
        rotors where ``success`` is truthy, so a rejected rotor's stale
        relative path routinely fails ``_resolve_scan_path``'s
        ``os.path.isfile`` check even though a scan genuinely happened.
        Losing the evidence pointer must never lose the rejection itself.
        """
        spc = MagicMock()
        spc.rotors_dict = {
            0: {
                'success': False,
                'scan': [1, 2, 3, 4],
                'pivots': [2, 3],
                'scan_path': 'rotors/does_not_exist_on_disk.out',
                'dimensions': 1,
                'invalidation_reason': 'rotor scan did not converge after 3 attempts',
            },
        }
        rejected = _get_rejected_torsions(spc, '/tmp/project')
        self.assertEqual(len(rejected), 1)
        entry = rejected[0]
        self.assertEqual(entry['rotor_index'], 0)
        self.assertEqual(entry['invalidation_reason'], 'rotor scan did not converge after 3 attempts')
        self.assertEqual(entry['atom_indices'], [1, 2, 3, 4])
        self.assertEqual(entry['pivot_atoms'], [2, 3])
        self.assertNotIn('source_log', entry)

    def test_get_rejected_torsions_keeps_an_nd_rotor_without_a_log(self):
        """A rejected ND rotor with an empty ``scan_path`` is emitted with its reason and its list-of-lists
        indices, and without ``source_log``."""
        spc = MagicMock()
        spc.rotors_dict = {
            0: {
                'success': False,
                'scan': [[1, 2, 3, 4], [5, 6, 7, 8]],
                'pivots': [[2, 3], [6, 7]],
                'scan_path': '',
                'dimensions': 2,
                'invalidation_reason': 'Directed scan is inconsistent. ',
            },
        }
        rejected = _get_rejected_torsions(spc, '/tmp/project')
        self.assertEqual(len(rejected), 1)
        entry = rejected[0]
        self.assertEqual(entry['rotor_index'], 0)
        self.assertEqual(entry['invalidation_reason'], 'Directed scan is inconsistent. ')
        self.assertEqual(entry['atom_indices'], [[1, 2, 3, 4], [5, 6, 7, 8]])
        self.assertEqual(entry['pivot_atoms'], [[2, 3], [6, 7]])
        self.assertEqual(entry['dimension'], 2)
        self.assertNotIn('source_log', entry)

    def test_get_torsions_no_scan_key_for_multidimensional_rotor(self):
        """An ND rotor emits no scan record, so its torsion must not reference one."""
        spc = MagicMock()
        spc.rotors_dict = {0: self._rotor(dimensions=2)}
        self.assertEqual([c['key'] for c in _build_rotor_scans(spc, '/tmp/project')], [])
        torsions = _get_torsions(spc, '/tmp/project')
        self.assertEqual(len(torsions), 1)
        self.assertIsNone(torsions[0]['source_scan_key'])

    def test_get_torsions_no_scan_key_when_scan_log_unparseable(self):
        """A 1D rotor whose log exists but does not parse must not reference a record."""
        handle = tempfile.NamedTemporaryFile(mode='w', suffix='.out', delete=False)
        handle.write('not a scan log\n')
        handle.close()
        self.addCleanup(os.remove, handle.name)
        spc = MagicMock()
        spc.rotors_dict = {0: self._rotor(scan_path=handle.name)}
        self.assertEqual([c['key'] for c in _build_rotor_scans(spc, '/tmp/project')], [])
        torsions = _get_torsions(spc, '/tmp/project')
        self.assertEqual(len(torsions), 1)
        self.assertIsNone(torsions[0]['source_scan_key'])

    def test_every_torsion_scan_key_resolves_to_a_record(self):
        """The contract invariant: no source_scan_key without a matching rotor_scans record."""
        handle = tempfile.NamedTemporaryFile(mode='w', suffix='.out', delete=False)
        handle.write('not a scan log\n')
        handle.close()
        self.addCleanup(os.remove, handle.name)
        spc = MagicMock()
        spc.rotors_dict = {
            0: self._rotor(),                          # 1D, parseable → record
            1: self._rotor(dimensions=2),              # ND → no record
            2: self._rotor(scan_path=handle.name),     # unparseable → no record
            3: self._rotor(scan_path=''),              # no log → no record
        }
        scans = _build_rotor_scans(spc, '/tmp/project')
        emitted = {entry['key'] for entry in scans}
        self.assertEqual(emitted, {'scan_rotor_0'})
        referenced = {t['source_scan_key'] for t in _get_torsions(spc, '/tmp/project')
                      if t['source_scan_key'] is not None}
        self.assertEqual(referenced, emitted)
        self.assertTrue(referenced.issubset(emitted))

    # ---- per-sample scan geometries ----
    #
    # ARC's parser wrapper already returns aligned per-step xyz dicts.
    # ``_build_scan_result_for_rotor`` preserves them as ARC-format text.

    def _stub_parsed(self, *, n_points=3, geometries='aligned', start_dihedral=0.0):
        """Build a parser-wrapper return value with controllable geometry alignment.

        Each frame is a 5-atom geometry whose 1-2-3-4 dihedral is
        ``start_dihedral + 30 * i`` degrees, so the stub carries a real, measurable
        sweep rather than a placeholder.

        ``geometries`` is one of:
          - ``'aligned'``   : list of length n_points, each a valid xyz dict.
          - ``'mismatch'``  : list of length n_points + 1.
          - ``'none'``      : ``None`` (parser returned no geometries).
          - ``'malformed'`` : valid count, but one entry is malformed.
        """
        def frames(count):
            return [self._input_xyz_for_dihedral(start_dihedral + i * 30.0)
                    for i in range(count)]
        if geometries == 'aligned':
            geom_list = frames(n_points)
        elif geometries == 'mismatch':
            geom_list = frames(n_points + 1)
        elif geometries == 'none':
            geom_list = None
        elif geometries == 'malformed':
            geom_list = frames(n_points)
            geom_list[1] = {'symbols': (), 'isotopes': (), 'coords': ()}
        else:
            raise ValueError(geometries)
        return {
            'angles_deg': [i * 30.0 for i in range(n_points)],
            'relative_energies_kj_mol': [0.0] * n_points,
            'absolute_energies_hartree': [-100.0] * n_points,
            'zero_energy_reference_hartree': -100.0,
            'geometries': geom_list,
        }

    def test_scan_points_include_geometry_when_aligned(self):
        """Aligned geometries → every point carries ``geometry.xyz_text``."""
        with patch('arc.output.parse_1d_scan_full_result',
                   return_value=self._stub_parsed(n_points=3)):
            result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNotNone(result)
        self.assertEqual(len(result['samples']), 3)
        for point in result['samples']:
            self.assertIn('geometry_xyz', point)
            xyz_text = point['geometry_xyz']
            lines = xyz_text.splitlines()
            self.assertEqual(len(lines), 5)

    def test_scan_points_state_the_isotopes_the_scan_log_states_for_their_geometry(self):
        """Every point carries the isotopes stated for its own geometry, beside ``geometry_xyz``."""
        parsed = self._stub_parsed(n_points=3)
        parsed['geometries'][0] = {key: value[:4] for key, value in parsed['geometries'][0].items()}
        with patch('arc.output.parse_1d_scan_full_result', return_value=parsed), \
                patch('arc.output._get_log_stated_isotopes',
                      side_effect=lambda path, symbols: [1 + (len(symbols) % 2)] * len(symbols)):
            result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNotNone(result)
        self.assertEqual([point['geometry_isotopes'] for point in result['samples']],
                         [[1] * 4, [2] * 5, [2] * 5])
        for point in result['samples']:
            self.assertEqual(len(point['geometry_isotopes']), len(point['geometry_xyz'].splitlines()))

    def test_scan_points_state_no_isotopes_a_scan_log_does_not_state(self):
        """A scan log that states no masses (the Gaussian opt-type scan) leaves every point's isotopes null."""
        with patch('arc.output.parse_1d_scan_full_result', return_value=self._stub_parsed(n_points=3)):
            result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNotNone(result)
        for point in result['samples']:
            self.assertIsNone(point['geometry_isotopes'])

    def test_scan_point_geometry_uses_only_xyz_text_no_db_id(self):
        """No ``geometry_id`` (or any DB id) anywhere under scan_result."""
        with patch('arc.output.parse_1d_scan_full_result',
                   return_value=self._stub_parsed(n_points=3)):
            result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNotNone(result)
        forbidden = {'geometry_id', 'existing_geometry_id', 'id'}
        for point in result['samples']:
            geom = point.get('geometry_xyz')
            self.assertIsInstance(geom, str)
            for k in forbidden:
                self.assertNotIn(k, point, msg=f"{k} leaked onto scan point")
        # Top-level scan_result also has no DB ids.
        for k in forbidden:
            self.assertNotIn(k, result)

    def test_scan_is_dropped_when_the_parser_returned_no_geometries(self):
        """``angle_degrees`` is measured per point, so no geometries means no scan."""
        with patch('arc.output.parse_1d_scan_full_result',
                   return_value=self._stub_parsed(n_points=3, geometries='none')):
            with self.assertLogs('arc', level='WARNING') as cm:
                result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNone(result)
        self.assertTrue(any('absolute dihedral cannot be measured' in m for m in cm.output),
                        msg=f"expected an unmeasurable-dihedral warning, got: {cm.output}")

    def test_scan_is_dropped_when_geometries_do_not_align_with_the_points(self):
        """A geometry list of the wrong length cannot be paired point-for-point."""
        with patch('arc.output.parse_1d_scan_full_result',
                   return_value=self._stub_parsed(n_points=3, geometries='mismatch')):
            with self.assertLogs('arc', level='WARNING') as cm:
                result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNone(result)
        self.assertTrue(any('do not align' in m for m in cm.output),
                        msg=f"expected an alignment warning, got: {cm.output}")

    # ---- requested scan-grid metadata (TCKDB calc_scan_coordinate fields) ----

    def test_scan_coord_includes_step_size_from_gaussian_header(self):
        """Real Gaussian scan log → step_size + resolution_degrees populated
        from the parsed ModRedundant header (not from the completed-point
        spacing). The fixture log has ``S N 8.0`` in its header."""
        result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNotNone(result)
        coord = result['coordinate']
        self.assertIn('requested_step_size', coord)
        # ARC writes ``S 360/scan_res scan_res``; for the sBuOH fixture the
        # requested step size is 8 degrees.
        self.assertAlmostEqual(coord['requested_step_size'], 8.0, places=6)

    def test_scan_coord_step_size_independent_from_completed_count(self):
        """``step_count`` reflects the *completed* points, ``step_size`` the
        *requested* grid — they're sourced separately and must not be
        coupled (a partially-failed scan would otherwise emit a misleading
        derived step_size). Spot-check both come from independent data."""
        result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        coord = result['coordinate']
        # step_count is the point count we actually parsed; step_size is
        # the requested grid spacing. Their product covers the requested
        # range only when no points dropped.
        self.assertEqual(coord['sample_count'], len(result['samples']))
        self.assertGreater(coord['requested_step_size'], 0.0)

    def test_scan_coord_omits_grid_metadata_for_non_gaussian(self):
        """``parse_scan_args`` raising NotImplementedError (ORCA, etc.) →
        step_size / resolution_degrees absent, no exception, scan_result
        still produced."""
        with patch('arc.output.parse_scan_args',
                   side_effect=NotImplementedError('ORCA path')):
            result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNotNone(result)
        coord = result['coordinate']
        self.assertNotIn('requested_step_size', coord)
        self.assertNotIn('resolution_degrees', coord)

    def test_scan_coord_omits_grid_metadata_when_parser_raises(self):
        """Generic parser failure (corrupt log, etc.) → grid fields absent,
        no exception."""
        with patch('arc.output.parse_scan_args',
                   side_effect=RuntimeError('boom')):
            result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNotNone(result)
        coord = result['coordinate']
        self.assertNotIn('requested_step_size', coord)
        self.assertNotIn('resolution_degrees', coord)

    def test_scan_coord_omits_grid_metadata_when_step_size_zero(self):
        """``parse_scan_args`` returns step_size=0 by default when the
        ModRedundant block isn't matched — must be treated as 'unknown',
        not as a literal 0-degree step (which would be nonsense and
        violate the schema's intent)."""
        stub = {'scan': [1, 2, 3, 4], 'freeze': [], 'step': 0,
                'step_size': 0, 'n_atom': 0}
        with patch('arc.output.parse_scan_args', return_value=stub):
            result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNotNone(result)
        coord = result['coordinate']
        self.assertNotIn('requested_step_size', coord)
        self.assertNotIn('resolution_degrees', coord)

    def test_scan_coord_grid_metadata_does_not_affect_points(self):
        """Independence: completed-point coordinate_values aren't touched
        by the requested-grid plumbing."""
        with patch('arc.output.parse_scan_args',
                   return_value={'scan': [1, 2, 3, 4], 'freeze': [],
                                 'step': 36, 'step_size': 10.0, 'n_atom': 0}):
            result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        # Points still carry their actual coordinate_value list; step_size
        # didn't propagate into per-point data.
        self.assertGreater(len(result['samples']), 0)
        for point in result['samples']:
            self.assertIn('angle_degrees', point)

    # ---- start_value / end_value (TCKDB requested-grid endpoints) ----
    #
    # The dihedral is read from the input geometry the rotor scan was
    # launched against. Gaussian's ModRedundant ``S`` syntax encodes
    # ``end_value = start_value + step_size * (step_count - 1)``;
    # we emit both values continuous (no [-180, 180] wrap) so a full
    # rotation lands at start + 360, not back at start.

    @staticmethod
    def _input_xyz_for_dihedral(start_dihedral_deg: float):
        """Build a minimal 5-atom xyz whose 1-2-3-4 dihedral, as
        measured by :func:`calculate_dihedral_angle` (the same helper
        the production code uses), equals ``start_dihedral_deg`` in the
        0-360 convention. The internal rotation is offset by -270° to
        compensate for the helper's right-hand-rule sign choice.
        """
        import math as _math
        rad = _math.radians(start_dihedral_deg - 270.0)
        return {
            'symbols': ('C', 'C', 'C', 'C', 'H'),
            'isotopes': (12, 12, 12, 12, 1),
            'coords': (
                (0.0, 0.0, 1.0),
                (1.0, 0.0, 0.0),
                (2.0, 0.0, 0.0),
                (3.0, _math.cos(rad), _math.sin(rad)),
                (4.0, 0.0, 0.0),
            ),
        }

    def test_scan_start_value_computed_from_input_geometry(self):
        """Input geometry → ``start_value`` matches the dihedral on the
        scan atom quartet."""
        rotor = self._rotor(scan=[1, 2, 3, 4])
        xyz = self._input_xyz_for_dihedral(60.0)
        result = _build_scan_result_for_rotor(
            rotor, '/tmp/project', input_xyz=xyz,
        )
        coord = result['coordinate']
        self.assertIn('requested_start', coord)
        # The fixture's offset compensates for the helper's right-hand
        # rule, so 60° in → 60° out.
        self.assertAlmostEqual(coord['requested_start'], 60.0, places=4)

    def test_scan_end_value_extends_continuously_from_start(self):
        """``end_value = start_value + step_size * (step_count - 1)`` —
        not wrapped, so a 46-point 8° scan from 60° lands at 60 + 360 = 420°,
        NOT back at 60° and NOT mod-360'd to 60°."""
        rotor = self._rotor(scan=[1, 2, 3, 4])
        xyz = self._input_xyz_for_dihedral(60.0)
        result = _build_scan_result_for_rotor(
            rotor, '/tmp/project', input_xyz=xyz,
        )
        coord = result['coordinate']
        # Real Gaussian fixture: step_size=8, len(points)=46 → +360 span.
        expected_end = coord['requested_start'] + coord['requested_step_size'] * (
            coord['sample_count'] - 1
        )
        self.assertAlmostEqual(coord['requested_end'], expected_end, places=6)
        # Not wrapped: a full-rotation scan exceeds 360°, never re-folds.
        self.assertGreater(coord['requested_end'], 360.0)

    def test_scan_end_value_is_not_wrapped_into_minus_180_180(self):
        """Continuity contract: even when start is near 180°, the end
        value must not flip sign by wrapping into [-180, 180]."""
        rotor = self._rotor(scan=[1, 2, 3, 4])
        xyz = self._input_xyz_for_dihedral(170.0)
        result = _build_scan_result_for_rotor(
            rotor, '/tmp/project', input_xyz=xyz,
        )
        coord = result['coordinate']
        # 170 + 360 = 530 — must NOT have folded to -190 or 170.
        self.assertGreater(coord['requested_end'], 360.0)
        self.assertGreater(coord['requested_end'] - coord['requested_start'],
                           coord['requested_step_size'] * 0.99)

    def test_scan_is_dropped_when_the_real_log_yields_no_geometries(self):
        """Killing the parser's geometries drops the whole scan, not just start/end."""
        rotor = self._rotor(scan=[1, 2, 3, 4])
        with patch('arc.output.parse_1d_scan_full_result') as p:
            from arc.parser.parser import parse_1d_scan_full_result as real
            parsed = real(self.SCAN_LOG)
            parsed['geometries'] = None
            p.return_value = parsed
            result = _build_scan_result_for_rotor(
                rotor, '/tmp/project', input_xyz=None,
            )
        self.assertIsNone(result)

    def test_scan_start_end_absent_when_step_size_unknown(self):
        """Without step_size we can't compute end_value, so we omit BOTH
        rather than emit a half-populated range."""
        rotor = self._rotor(scan=[1, 2, 3, 4])
        xyz = self._input_xyz_for_dihedral(60.0)
        with patch('arc.output.parse_scan_args',
                   side_effect=NotImplementedError('non-Gaussian')):
            result = _build_scan_result_for_rotor(
                rotor, '/tmp/project', input_xyz=xyz,
            )
        coord = result['coordinate']
        self.assertNotIn('requested_step_size', coord)  # confirms the precondition
        self.assertNotIn('requested_start', coord)
        self.assertNotIn('requested_end', coord)

    def test_scan_start_end_absent_when_step_size_zero(self):
        """``parse_scan_args`` returning step_size=0 → no end_value
        possible, omit both."""
        rotor = self._rotor(scan=[1, 2, 3, 4])
        xyz = self._input_xyz_for_dihedral(60.0)
        stub = {'scan': [1, 2, 3, 4], 'freeze': [], 'step': 0,
                'step_size': 0, 'n_atom': 0}
        with patch('arc.output.parse_scan_args', return_value=stub):
            result = _build_scan_result_for_rotor(
                rotor, '/tmp/project', input_xyz=xyz,
            )
        coord = result['coordinate']
        self.assertNotIn('requested_start', coord)
        self.assertNotIn('requested_end', coord)

    def test_scan_is_dropped_when_the_dihedral_calculation_raises(self):
        """No measurable dihedral means no absolute axis, so the scan is not published."""
        rotor = self._rotor(scan=[1, 2, 3, 4])
        xyz = self._input_xyz_for_dihedral(60.0)
        with patch('arc.output.calculate_dihedral_angle',
                   side_effect=RuntimeError('atom missing')):
            with self.assertLogs('arc', level='WARNING') as cm:
                result = _build_scan_result_for_rotor(
                    rotor, '/tmp/project', input_xyz=xyz,
                )
        self.assertIsNone(result)
        self.assertTrue(any('dihedral calculation failed' in m for m in cm.output),
                        msg=f"expected dihedral-failure warning, got: {cm.output}")

    def test_scan_point_coordinate_values_unchanged_by_start_end_addition(self):
        """``points[i].coordinate_values`` must remain whatever
        ``parse_1d_scan_full_result`` reported, regardless of start/end."""
        rotor = self._rotor(scan=[1, 2, 3, 4])
        xyz = self._input_xyz_for_dihedral(60.0)
        result_with = _build_scan_result_for_rotor(
            rotor, '/tmp/project', input_xyz=xyz,
        )
        result_without = _build_scan_result_for_rotor(
            rotor, '/tmp/project', input_xyz=None,
        )
        # Same number of points, same coordinate_values per point.
        self.assertEqual(len(result_with['samples']), len(result_without['samples']))
        for p_with, p_without in zip(result_with['samples'], result_without['samples']):
            self.assertEqual(p_with['angle_degrees'], p_without['angle_degrees'])

    def test_scan_falls_back_to_parsed_first_frame_when_input_xyz_missing(self):
        """When ``input_xyz`` is None but the parser returned aligned
        geometries, the first frame is a documented fallback for the
        input dihedral (Gaussian ModRedundant freezes the scan dihedral
        at the input value, so the first frame's dihedral IS the
        requested start)."""
        rotor = self._rotor(scan=[1, 2, 3, 4])
        result = _build_scan_result_for_rotor(
            rotor, '/tmp/project', input_xyz=None,
        )
        coord = result['coordinate']
        # Real Gaussian fixture has ``geometries`` populated, so the
        # fallback resolves and start/end are emitted.
        self.assertIn('requested_start', coord)
        self.assertIn('requested_end', coord)

    # ---- the samples' angle is the absolute internal coordinate ----

    def test_sample_angle_is_the_absolute_dihedral_of_its_own_geometry(self):
        """Each ``angle_degrees`` equals the dihedral recomputed from that sample's
        geometry, modulo a full turn — the same check a consumer performs on deposit."""
        from arc.parser.parser import parse_1d_scan_full_result
        from arc.species.vectors import calculate_dihedral_angle
        rotor = self._rotor(scan=[1, 2, 3, 4])
        result = _build_scan_result_for_rotor(rotor, '/tmp/project')
        geometries = parse_1d_scan_full_result(self.SCAN_LOG)['geometries']
        self.assertEqual(len(result['samples']), len(geometries))
        for sample, geometry in zip(result['samples'], geometries):
            measured = calculate_dihedral_angle(coords=geometry, torsion=[1, 2, 3, 4], index=1)
            self.assertAlmostEqual(sample['angle_degrees'] % 360.0, measured % 360.0, places=6)

    def test_sample_angle_is_not_the_displacement_from_the_first_sample(self):
        """The published axis must not start at 0 for a scan whose coordinate does not."""
        from arc.parser.parser import parse_1d_scan_full_result
        from arc.species.vectors import calculate_dihedral_angle
        rotor = self._rotor(scan=[1, 2, 3, 4])
        result = _build_scan_result_for_rotor(rotor, '/tmp/project')
        first_geometry = parse_1d_scan_full_result(self.SCAN_LOG)['geometries'][0]
        first_geometry_dihedral = calculate_dihedral_angle(
            coords=first_geometry, torsion=[1, 2, 3, 4], index=1)
        self.assertNotAlmostEqual(result['samples'][0]['angle_degrees'], 0.0, places=3)
        self.assertAlmostEqual(result['samples'][0]['angle_degrees'],
                               first_geometry_dihedral, places=6)

    def test_a_sweep_past_a_full_turn_is_not_wrapped(self):
        """A 360-degree sweep from 350 must end near 710, never fold back below 350."""
        with patch('arc.output.parse_1d_scan_full_result',
                   return_value=self._stub_parsed(n_points=13, start_dihedral=350.0)):
            result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        angles = [sample['angle_degrees'] for sample in result['samples']]
        self.assertEqual(angles, sorted(angles))
        self.assertAlmostEqual(angles[0], 350.0, places=4)
        self.assertAlmostEqual(angles[-1], 710.0, places=4)
        self.assertGreater(angles[-1], 360.0)

    def test_a_reversed_sweep_goes_below_its_start(self):
        """A scan towards decreasing values keeps descending instead of folding to 360."""
        parsed = self._stub_parsed(n_points=5)
        parsed['geometries'] = [self._input_xyz_for_dihedral(60.0 - i * 30.0) for i in range(5)]
        with patch('arc.output.parse_1d_scan_full_result', return_value=parsed):
            result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        angles = [sample['angle_degrees'] for sample in result['samples']]
        self.assertEqual(angles, sorted(angles, reverse=True))
        self.assertAlmostEqual(angles[0], 60.0, places=4)
        self.assertAlmostEqual(angles[-1], -60.0, places=4)
        self.assertLess(angles[-1], 0.0)

    # ---- a reversed Gaussian scan keeps its requested grid ----

    def test_reversed_scan_records_a_signed_step_size_and_a_descending_range(self):
        """A negative ModRedundant step must populate the grid, not blank it out.

        ``requested_step_size`` keeps its sign, so ``requested_end`` falls below
        ``requested_start`` and the scan's direction survives into the document.
        """
        rotor = self._rotor(scan=[1, 2, 3, 4])
        xyz = self._input_xyz_for_dihedral(60.0)
        stub = {'scan': [1, 2, 3, 4], 'freeze': [], 'step': 45,
                'step_size': -8.0, 'n_atom': 0}
        with patch('arc.output.parse_scan_args', return_value=stub):
            result = _build_scan_result_for_rotor(rotor, '/tmp/project', input_xyz=xyz)
        coord = result['coordinate']
        self.assertIn('requested_step_size', coord)
        self.assertIn('requested_start', coord)
        self.assertIn('requested_end', coord)
        self.assertAlmostEqual(coord['requested_step_size'], -8.0, places=6)
        self.assertAlmostEqual(coord['requested_start'], 60.0, places=4)
        self.assertAlmostEqual(coord['requested_end'], -300.0, places=4)
        self.assertLess(coord['requested_end'], coord['requested_start'])

    def test_requested_start_and_end_are_untouched_by_the_sample_axis(self):
        """start/end stay grid metadata read off the launch geometry.

        They describe the requested extent, so they must not be re-derived from, or
        shifted by, the samples' absolute angles.
        """
        rotor = self._rotor(scan=[1, 2, 3, 4])
        xyz = self._input_xyz_for_dihedral(60.0)
        result = _build_scan_result_for_rotor(rotor, '/tmp/project', input_xyz=xyz)
        coord = result['coordinate']
        self.assertAlmostEqual(coord['requested_start'], 60.0, places=4)
        self.assertAlmostEqual(
            coord['requested_end'],
            60.0 + coord['requested_step_size'] * (coord['sample_count'] - 1),
            places=4)
        self.assertNotAlmostEqual(coord['requested_start'],
                                  result['samples'][0]['angle_degrees'], places=3)

    def test_scan_points_omit_geometry_uniformly_on_serialization_failure(self):
        """Unserializable geometry text → drop ``geometry_xyz`` from ALL points, warn
        once, and still publish the scan: the dihedrals were measurable from the same
        geometry dicts, so the absolute axis is intact."""
        with patch('arc.output.parse_1d_scan_full_result',
                   return_value=self._stub_parsed(n_points=3)):
            with patch('arc.output._xyz_dict_to_output_text',
                       side_effect=ValueError('unserializable')):
                with self.assertLogs('arc', level='WARNING') as cm:
                    result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNotNone(result)
        for point in result['samples']:
            self.assertNotIn('geometry_xyz', point)
            self.assertNotIn('geometry_isotopes', point)
            self.assertIn('angle_degrees', point)
        self.assertTrue(
            any('serialization failed' in m or 'empty text' in m for m in cm.output),
            msg=f"expected serialization warning, got: {cm.output}",
        )

    def test_scan_is_dropped_when_one_point_geometry_is_unusable(self):
        """A single unmeasurable frame sinks the scan: a partial axis is not published."""
        with patch('arc.output.parse_1d_scan_full_result',
                   return_value=self._stub_parsed(n_points=3, geometries='malformed')):
            with self.assertLogs('arc', level='WARNING') as cm:
                result = _build_scan_result_for_rotor(self._rotor(), '/tmp/project')
        self.assertIsNone(result)
        self.assertTrue(any('Could not measure the dihedral' in m for m in cm.output),
                        msg=f"expected a per-point dihedral warning, got: {cm.output}")


class TestScanConstraintDispatch(unittest.TestCase):
    """Software-aware dispatch for rotor-scan constraint extraction.

    The scheduler stamps ``scan_software`` onto each rotor when a scan
    job completes (``arc/scheduler.py``). ``_parse_scan_constraints``
    consumes that hint to call the right parser; everything else
    degrades gracefully without failing payload generation.
    """

    SCAN_LOG = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'sBuOH.out')

    def _rotor(self, **overrides) -> dict:
        rotor: dict = {
            'success': True,
            'scan': [1, 2, 3, 4],
            'pivots': [2, 3],
            'symmetry': 1,
            'type': 'HinderedRotor',
            'scan_path': self.SCAN_LOG,
            'dimensions': 1,
            'scan_software': '',
        }
        rotor.update(overrides)
        return rotor

    def test_gaussian_hint_routes_to_gaussian_parser(self):
        from arc.output import _parse_scan_constraints
        sentinel = [{'coordinate_type': 'distance', 'atom_indices': [1, 2],
                     'index_base': 1, 'target_value': None}]
        with patch('arc.output.parse_gaussian_constraints',
                   return_value=sentinel) as gauss, \
             patch('arc.output.parse_orca_constraints') as orca:
            result = _parse_scan_constraints(
                self._rotor(scan_software='gaussian'), '/tmp/project',
            )
        self.assertEqual(result, sentinel)
        gauss.assert_called_once_with(self.SCAN_LOG)
        orca.assert_not_called()

    def test_orca_hint_routes_to_orca_parser(self):
        from arc.output import _parse_scan_constraints
        sentinel = [{'coordinate_type': 'dihedral',
                     'atom_indices': [0, 1, 2, 3], 'index_base': 0,
                     'target_value': 90.0}]
        with patch('arc.output.parse_orca_constraints',
                   return_value=sentinel) as orca, \
             patch('arc.output.parse_gaussian_constraints') as gauss:
            result = _parse_scan_constraints(
                self._rotor(scan_software='orca'), '/tmp/project',
            )
        self.assertEqual(result, sentinel)
        orca.assert_called_once_with(self.SCAN_LOG)
        gauss.assert_not_called()

    def test_constraints_of_an_orca_scan_log(self):
        from arc.output import _parse_scan_constraints
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        scan_path = os.path.join(project_directory, 'input.log')
        with open(scan_path, 'w') as f:
            f.write('| 27> %geom\n| 28> Constraints\n| 29> { B 0 1 C }\n| 30> { B 3 1 C }\n| 31> end\n'
                    '| 32> Scan\n| 33> D 1 3 4 5 = -62.4, 297.6, 46\n| 34> end\n| 35> end\n')
        result = _parse_scan_constraints(self._rotor(scan_software='orca', scan_path=scan_path), project_directory)
        self.assertEqual([(constraint['coordinate_type'], constraint['atom_indices'], constraint['index_base'],
                           constraint['target_value']) for constraint in result],
                         [('distance', [0, 1], 0, None), ('distance', [3, 1], 0, None)])

    def test_missing_software_falls_back_to_gaussian(self):
        # Empty / missing ``scan_software`` preserves the historical
        # behavior: try Gaussian (the only software with ModRedundant
        # emission). Restart files written before this field landed
        # therefore keep producing constraints rather than silently
        # losing them.
        from arc.output import _parse_scan_constraints
        with patch('arc.output.parse_gaussian_constraints',
                   return_value=[]) as gauss:
            rotor_no_field = self._rotor()
            rotor_no_field.pop('scan_software', None)
            _parse_scan_constraints(rotor_no_field, '/tmp/project')
            _parse_scan_constraints(self._rotor(scan_software=''), '/tmp/project')
        self.assertEqual(gauss.call_count, 2)

    def test_unknown_software_returns_empty_list_no_parser_call(self):
        from arc.output import _parse_scan_constraints
        with patch('arc.output.parse_gaussian_constraints') as gauss, \
             patch('arc.output.parse_orca_constraints') as orca:
            result = _parse_scan_constraints(
                self._rotor(scan_software='qchem'), '/tmp/project',
            )
        self.assertEqual(result, [])
        gauss.assert_not_called()
        orca.assert_not_called()

    def test_parser_exception_degrades_to_empty_list(self):
        from arc.output import _parse_scan_constraints
        with patch('arc.output.parse_gaussian_constraints',
                   side_effect=RuntimeError('parser crashed')):
            result = _parse_scan_constraints(
                self._rotor(scan_software='gaussian'), '/tmp/project',
            )
        self.assertEqual(result, [])

    def test_missing_scan_path_returns_empty_list(self):
        # Defensive: never invoke a parser without a real path.
        from arc.output import _parse_scan_constraints
        rotor = self._rotor(scan_path='', scan_software='gaussian')
        with patch('arc.output.parse_gaussian_constraints') as gauss:
            self.assertEqual(_parse_scan_constraints(rotor, '/tmp/project'), [])
            gauss.assert_not_called()


class TestTimedeltaToSeconds(unittest.TestCase):
    """Tests for _timedelta_to_seconds."""

    def test_none(self):
        self.assertIsNone(_timedelta_to_seconds(None))

    def test_timedelta(self):
        self.assertEqual(_timedelta_to_seconds(datetime.timedelta(minutes=1, seconds=30)), 90.0)

    def test_numeric(self):
        self.assertEqual(_timedelta_to_seconds(42), 42.0)
        self.assertEqual(_timedelta_to_seconds(12.345), 12.35)

    def test_str_hms(self):
        self.assertEqual(_timedelta_to_seconds('0:01:30'), 90.0)

    def test_str_hms_with_micro(self):
        self.assertEqual(_timedelta_to_seconds('1:00:00.500000'), 3600.5)

    def test_str_with_days(self):
        self.assertEqual(_timedelta_to_seconds('1 day, 2:00:00'), 93600.0)
        self.assertEqual(_timedelta_to_seconds('2 days, 0:00:01'), 172801.0)

    def test_unparseable_str(self):
        self.assertIsNone(_timedelta_to_seconds('bogus'))
        self.assertIsNone(_timedelta_to_seconds('12:30'))


class TestComputeCostMetrics(unittest.TestCase):
    """Tests for _compute_cost_metrics."""

    def test_empty_records(self):
        cm = _compute_cost_metrics(None, None)
        self.assertIsNone(cm['wall_time_hrs'])
        self.assertEqual(cm['total_job_count'], 0)
        self.assertEqual(cm['jobs_missing_time'], 0)
        self.assertEqual(cm['jobs_missing_cores'], 0)
        self.assertEqual(cm['total_execution_time_hrs'], 0.0)
        self.assertEqual(cm['total_core_hours'], 0.0)
        self.assertIsNone(cm['per_ess'])

    def test_two_ess_aggregation(self):
        records = [
            {'job_adapter': 'gaussian', 'cpu_cores': 8, 'run_time_sec': 7200.0},
            {'job_adapter': 'gaussian', 'cpu_cores': 4, 'run_time_sec': 1800.0},
            {'job_adapter': 'orca', 'cpu_cores': 16, 'run_time_sec': 3600.0},
        ]
        cm = _compute_cost_metrics(records, None)
        self.assertEqual(cm['total_job_count'], 3)
        self.assertEqual(cm['jobs_missing_time'], 0)
        self.assertAlmostEqual(cm['per_ess']['gaussian']['execution_time_hrs'], 2.5)
        self.assertAlmostEqual(cm['per_ess']['gaussian']['core_hours'], 18.0)
        self.assertAlmostEqual(cm['per_ess']['orca']['execution_time_hrs'], 1.0)
        self.assertAlmostEqual(cm['per_ess']['orca']['core_hours'], 16.0)
        self.assertAlmostEqual(cm['total_execution_time_hrs'], 3.5)
        self.assertAlmostEqual(cm['total_core_hours'], 34.0)

    def test_missing_time_and_cores_counted(self):
        records = [
            {'job_adapter': 'gaussian', 'cpu_cores': 8, 'run_time_sec': None},
            {'job_adapter': 'gaussian', 'cpu_cores': None, 'run_time_sec': 3600.0},
        ]
        cm = _compute_cost_metrics(records, None)
        self.assertEqual(cm['jobs_missing_time'], 1)
        self.assertEqual(cm['jobs_missing_cores'], 1)
        self.assertAlmostEqual(cm['per_ess']['gaussian']['execution_time_hrs'], 1.0)
        self.assertAlmostEqual(cm['per_ess']['gaussian']['core_hours'], 0.0)
        self.assertEqual(cm['per_ess']['gaussian']['jobs_missing_time'], 1)

    def test_run_time_as_timedelta_str(self):
        """Records restored from a restart file may carry str run times."""
        records = [{'job_adapter': 'xtb', 'cpu_cores': 1, 'run_time_sec': '0:30:00'}]
        cm = _compute_cost_metrics(records, None)
        self.assertAlmostEqual(cm['per_ess']['xtb']['execution_time_hrs'], 0.5)

    def test_unknown_adapter_bucket(self):
        records = [{'job_adapter': None, 'cpu_cores': 2, 'run_time_sec': 3600.0}]
        cm = _compute_cost_metrics(records, None)
        self.assertIn('unknown', cm['per_ess'])


class TestRmgDatabaseIdentity(unittest.TestCase):
    """Tests for ``_get_rmg_database_identity``, the identity of the quantum corrections Arkane loaded."""

    DATA = b"atom_energies = {}\npbac = {}\nmbac = {}\n"
    COMMIT = 'a1b2c3d4e5f60718293a4b5c6d7e8f9012345678'

    def make_database(self, prefix: str | None = None, data: bytes | None = None) -> str:
        """An RMG database directory holding ``input/quantum_corrections/data.py``, under a fresh temporary
        directory. Returns the path of that ``data.py``."""
        root = tempfile.mkdtemp(prefix='test_rmg_database_')
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        corrections = os.path.join(root, prefix or 'rmgdatabase', 'input', 'quantum_corrections')
        os.makedirs(corrections)
        data_path = os.path.join(corrections, 'data.py')
        with open(data_path, 'wb') as f:
            f.write(self.DATA if data is None else data)
        return data_path

    @staticmethod
    def database_root(data_path: str) -> str:
        return os.path.dirname(os.path.dirname(os.path.dirname(data_path)))

    @staticmethod
    def write(path: str, text: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write(text)

    @staticmethod
    def identity(arkane_path, arc_root=None) -> dict:
        """The identity with Arkane reporting ``arkane_path`` and ARC reading the database at ``arc_root``."""
        with patch('arc.output._get_arkane_quantum_corrections_path', return_value=arkane_path):
            return _get_rmg_database_identity(arc_root)

    def test_a_git_checkout_states_its_head_and_the_hash_of_the_file_arkane_loaded(self):
        """A symbolic HEAD resolves through its loose ref, and a detached HEAD is the hash itself."""
        data_path = self.make_database()
        root = self.database_root(data_path)
        self.write(os.path.join(root, '.git', 'HEAD'), 'ref: refs/heads/main\n')
        self.write(os.path.join(root, '.git', 'refs', 'heads', 'main'), f'{self.COMMIT}\n')
        self.assertEqual(self.identity(data_path, root),
                         {'path_kind': 'git', 'git_commit': self.COMMIT, 'version': None,
                          'quantum_corrections_sha256': hashlib.sha256(self.DATA).hexdigest()})
        self.write(os.path.join(root, '.git', 'HEAD'), f'{self.COMMIT}\n')
        self.assertEqual(self.identity(data_path, root)['git_commit'], self.COMMIT)

    def test_an_unrelated_repository_further_up_is_not_the_database(self):
        """Only the database root, three directories above the file, can make the path a git checkout."""
        data_path = self.make_database()
        root = self.database_root(data_path)
        self.write(os.path.join(os.path.dirname(root), '.git', 'HEAD'), f'{self.COMMIT}\n')
        identity = self.identity(data_path, root)
        self.assertEqual((identity['path_kind'], identity['git_commit']), ('unknown', None))

    def test_a_packed_ref_and_a_worktree_gitfile_are_followed(self):
        data_path = self.make_database()
        root = self.database_root(data_path)
        common = os.path.join(os.path.dirname(root), 'main.git')
        self.write(os.path.join(common, 'packed-refs'), f'# pack-refs\n{self.COMMIT} refs/heads/main\n')
        worktree_git = os.path.join(common, 'worktrees', 'db')
        self.write(os.path.join(worktree_git, 'HEAD'), 'ref: refs/heads/main\n')
        self.write(os.path.join(worktree_git, 'commondir'), '../..\n')
        self.write(os.path.join(root, '.git'), f'gitdir: {worktree_git}\n')
        identity = self.identity(data_path, root)
        self.assertEqual((identity['path_kind'], identity['git_commit']), ('git', self.COMMIT))

    def test_an_unreadable_git_head_is_a_git_checkout_without_a_commit(self):
        data_path = self.make_database()
        root = self.database_root(data_path)
        self.write(os.path.join(root, '.git', 'HEAD'), 'garbage\n')
        identity = self.identity(data_path, root)
        self.assertEqual((identity['path_kind'], identity['git_commit']), ('git', None))
        self.assertIsNotNone(identity['quantum_corrections_sha256'])

    def test_a_conda_package_states_its_version_and_no_commit(self):
        data_path = self.make_database(prefix=os.path.join('envs', 'rmg_env', 'share', 'rmgdatabase'))
        prefix = os.path.dirname(os.path.dirname(os.path.dirname(self.database_root(data_path))))
        self.write(os.path.join(prefix, 'conda-meta', 'rmgdatabase-4.0.0.rc1-py39_0.json'),
                   json.dumps({'name': 'rmgdatabase', 'version': '4.0.0.rc1'}))
        self.write(os.path.join(prefix, 'conda-meta', 'rmgdatabase-extras-1.0-0.json'),
                   json.dumps({'name': 'rmgdatabase-extras', 'version': '1.0'}))
        identity = self.identity(data_path)
        self.assertEqual((identity['path_kind'], identity['git_commit'], identity['version']),
                         ('package', None, '4.0.0.rc1'))
        self.assertIsNotNone(identity['quantum_corrections_sha256'])

    def test_a_conda_record_that_is_not_a_mapping_is_ignored(self):
        data_path = self.make_database(prefix=os.path.join('envs', 'rmg_env', 'share', 'rmgdatabase'))
        prefix = os.path.dirname(os.path.dirname(os.path.dirname(self.database_root(data_path))))
        self.write(os.path.join(prefix, 'conda-meta', 'rmgdatabase-4.0.0-0.json'), json.dumps(['rmgdatabase']))
        identity = self.identity(data_path)
        self.assertEqual((identity['path_kind'], identity['version']), ('unknown', None))

    def test_the_hash_is_of_the_file_arkane_loaded_not_the_one_arc_reads(self):
        """When the two differ, the digest is Arkane's and a warning says so."""
        arkane_path = self.make_database(data=b'arkane = {}\n')
        arc_root = self.database_root(self.make_database(data=b'arc = {}\n'))
        with self.assertLogs('arc', level='WARNING') as captured:
            identity = self.identity(arkane_path, arc_root)
        self.assertEqual(identity['quantum_corrections_sha256'], hashlib.sha256(b'arkane = {}\n').hexdigest())
        self.assertTrue(any('differ' in record.getMessage() for record in captured.records))

    def test_nothing_is_guessed_and_nothing_raises(self):
        """An Arkane path that is unavailable or unreadable, and an ARC path that is missing or unset, give null."""
        unknown = {'path_kind': 'unknown', 'git_commit': None, 'version': None, 'quantum_corrections_sha256': None}
        self.assertEqual(self.identity(None), unknown)
        missing = os.path.join(tempfile.gettempdir(), 'test_rmg_database_missing', 'data.py')
        self.assertEqual(self.identity(missing), unknown)
        data_path = self.make_database()
        with patch.dict('arc.output.settings', {'RMG_DB_PATH': None}), self.assertNoLogs('arc', level='WARNING'):
            identity = self.identity(data_path)
        self.assertIsNotNone(identity['quantum_corrections_sha256'])
        with self.assertNoLogs('arc', level='WARNING'):
            identity = self.identity(data_path, os.path.join(os.path.dirname(data_path), 'missing'))
        self.assertIsNotNone(identity['quantum_corrections_sha256'])
        self.assertNotIn('quantum_corrections_path', identity)
        self.assertNotIn('matches_arc_rmg_db_path', identity)

    def test_arkanes_path_is_read_from_the_rmg_environment_helper(self):
        """The path comes from the ``quantum_corrections_path`` the rmg_env script writes, and a failure is null."""
        with patch('arc.output.execute_command', return_value=('', '')), \
                patch('arc.output.read_yaml_file', return_value={'quantum_corrections_path': '/db/data.py'}):
            self.assertEqual(_get_arkane_quantum_corrections_path(), '/db/data.py')
        with patch('arc.output.execute_command', return_value=('', '')), \
                patch('arc.output.read_yaml_file', return_value={'aec': None}):
            self.assertIsNone(_get_arkane_quantum_corrections_path())
        with patch('arc.output.execute_command', side_effect=OSError('no rmg_env')):
            self.assertIsNone(_get_arkane_quantum_corrections_path())

    def test_the_header_of_the_document_carries_the_identity(self):
        identity = {'path_kind': 'git', 'git_commit': self.COMMIT, 'version': None,
                    'quantum_corrections_sha256': None}
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        with patch('arc.output._get_rmg_database_identity', return_value=identity), \
                patch('arc.output._get_arkane_provenance', return_value=(None, None)), \
                patch('arc.output.get_git_commit', return_value=('', '')):
            write_output_yml(project='p', project_directory=tmp_dir, species_dict=dict(), reactions=[],
                             output_dict=dict())
        document = read_yaml_file(os.path.join(tmp_dir, 'output', 'output.yml'))
        self.assertEqual(document['rmg_database'], identity)
        self.assertIsNone(document['arc_aec_yml_sha256'])


class TestStatmechArkaneKeys(unittest.TestCase):
    """The E0 correction switches and the Arkane treatment in ``_statmech_to_dict``."""

    def test_the_keys_come_from_the_species(self):
        spc = TestStatmechToDict()._make_spc(freqs=[100.0])
        spc.e0_atom_corrections_applied = True
        spc.e0_bond_corrections_applied = False
        spc.arkane_rotor_modes = ['HinderedRotor', 'HinderedRotorClassicalND']
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertIs(result['e0_atom_corrections_applied'], True)
        self.assertIs(result['e0_bond_corrections_applied'], False)
        self.assertEqual(result['arkane_rotors_applied'], 2)
        self.assertEqual(result['arkane_treatment'], 'rrho_1d_nd')

    def test_an_unparsed_arkane_output_is_null_and_an_empty_one_is_a_rigid_rotor(self):
        spc = TestStatmechToDict()._make_spc(freqs=[100.0])
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertIsNone(result['arkane_rotors_applied'])
        self.assertIsNone(result['arkane_treatment'])
        spc.arkane_rotor_modes = []
        result = _statmech_to_dict(spc, '/tmp/project')
        self.assertEqual(result['arkane_rotors_applied'], 0)
        self.assertEqual(result['arkane_treatment'], 'rrho')

    def test_the_kinetics_block_carries_the_switch_of_its_run(self):
        rxn = MagicMock()
        rxn.get_reactants_and_products.return_value = ([], [])
        rxn.label, rxn.reactants, rxn.products, rxn.family, rxn.multiplicity, rxn.ts_label = 'r', [], [], 'f', 1, 'TS0'
        rxn.long_kinetic_description = None
        for switch in (True, False, None):
            rxn.kinetics = {'A': (1.0, 's^-1'), 'atom_corrections_applied': switch}
            self.assertIs(_rxn_to_dict(rxn)['kinetics']['atom_corrections_applied'], switch)
        rxn.kinetics = {'A': (1.0, 's^-1')}
        self.assertIsNone(_rxn_to_dict(rxn)['kinetics']['atom_corrections_applied'])


class TestQuantumCorrectionsPathHelper(unittest.TestCase):
    """Reading the path Arkane loaded must survive a full disk and be skipped when it is already known."""

    def test_a_failing_mkstemp_gives_none_and_leaves_no_file_behind(self):
        """Test that a failing mkstemp gives none and leaves no file behind"""
        with patch('arc.output.tempfile.mkstemp', side_effect=OSError(28, 'No space left on device')):
            self.assertIsNone(_get_arkane_quantum_corrections_path())
        fd, leftover = tempfile.mkstemp(suffix='.qm_input.yml')
        self.addCleanup(lambda: os.path.exists(leftover) and os.unlink(leftover))
        with patch('arc.output.tempfile.mkstemp', side_effect=[(fd, leftover),
                                                              OSError(28, 'No space left on device')]):
            self.assertIsNone(_get_arkane_quantum_corrections_path())
        self.assertFalse(os.path.exists(leftover))

    def test_the_output_is_still_written_when_no_temporary_file_can_be_made(self):
        """Test that the output is still written when no temporary file can be made"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        real_mkstemp = tempfile.mkstemp

        def full_disk_for_arkane_scratch(*args, **kwargs):
            """Helper: full disk for arkane scratch"""
            if str(kwargs.get('suffix', '')).startswith('.qm_'):
                raise OSError(28, 'No space left on device')
            return real_mkstemp(*args, **kwargs)

        with patch('arc.output._get_arkane_quantum_corrections_path', _get_arkane_quantum_corrections_path), \
                patch('arc.output._get_arkane_provenance', return_value=(None, None)), \
                patch('arc.output.get_git_commit', return_value=('', '')), \
                patch('arc.output.tempfile.mkstemp', side_effect=full_disk_for_arkane_scratch):
            write_output_yml(project='p', project_directory=tmp_dir, species_dict=dict(), reactions=[],
                             output_dict=dict())
        document = read_yaml_file(os.path.join(tmp_dir, 'output', 'output.yml'))
        self.assertNotIn('quantum_corrections_path', document['rmg_database'])
        self.assertEqual(document['rmg_database']['path_kind'], 'unknown')

    def test_the_corrections_lookup_survives_a_failing_second_mkstemp(self):
        """Test that the corrections lookup survives a failing second mkstemp"""
        fd, leftover = tempfile.mkstemp(suffix='.qm_input.yml')
        self.addCleanup(lambda: os.path.exists(leftover) and os.unlink(leftover))
        lot = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        with patch('arc.output._match_arkane_correction_keys', return_value=('aec-key', 'bac-key')), \
                patch('arc.output.tempfile.mkstemp', side_effect=[(fd, leftover),
                                                                  OSError(28, 'No space left on device')]), \
                patch('arc.output.execute_command') as execute:
            corrections = _get_energy_corrections(lot, 'p')
        execute.assert_not_called()
        self.assertEqual(corrections, EnergyCorrections(None, None, 'aec-key', 'bac-key', None))
        self.assertFalse(os.path.exists(leftover))

    def test_the_script_reports_its_path_with_the_tables(self):
        """Test that the script reports its path with the tables"""
        lot = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        with patch('arc.output._match_arkane_correction_keys', return_value=('aec', None)), \
                patch('arc.output.execute_command', return_value=('', '')), \
                patch('arc.output.read_yaml_file', return_value={'aec': {'H': -0.5}, 'bac': None,
                                                                 'quantum_corrections_path': '/db/data.py'}):
            corrections = _get_energy_corrections(lot, None)
        self.assertEqual(corrections.quantum_corrections_path, '/db/data.py')
        self.assertEqual(corrections.aec, {'H': -0.5})
        with patch('arc.output._match_arkane_correction_keys', return_value=(None, None)):
            self.assertIsNone(_get_energy_corrections(lot, None).quantum_corrections_path)

    def test_a_known_path_spares_the_dedicated_call(self):
        """Test that a known path spares the dedicated call"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        data_path = os.path.join(tmp_dir, 'db', 'input', 'quantum_corrections', 'data.py')
        os.makedirs(os.path.dirname(data_path))
        with open(data_path, 'w') as f:
            f.write('atom_energies = {}\n')
        with patch('arc.output._get_arkane_quantum_corrections_path') as helper:
            identity = _get_rmg_database_identity(arkane_path=data_path)
        helper.assert_not_called()
        self.assertEqual(identity['quantum_corrections_sha256'], hashlib.sha256(b'atom_energies = {}\n').hexdigest())
        self.assertNotIn('quantum_corrections_path', identity)

    def test_the_header_takes_the_path_from_the_corrections_and_asks_only_when_it_is_missing(self):
        """Test that the header takes the path from the corrections and asks only when it is missing"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        for reported, asked in (('/db/data.py', False), (None, True)):
            with self.subTest(reported=reported):
                corrections = EnergyCorrections(None, None, None, None, reported)
                with patch('arc.output._get_energy_corrections', return_value=corrections), \
                        patch('arc.output._get_rmg_database_identity', return_value={}) as identity, \
                        patch('arc.output._get_arkane_provenance', return_value=(None, None)), \
                        patch('arc.output.get_git_commit', return_value=('', '')):
                    write_output_yml(project='p', project_directory=tmp_dir, species_dict=dict(), reactions=[],
                                     output_dict=dict())
                identity.assert_called_once_with(arkane_path=reported)


class TestArcAecYmlDigest(unittest.TestCase):
    """``arc_aec_yml_sha256`` is the digest the Arkane adapter recorded when it rendered atom energies from AEC.yml."""

    DIGEST = 'a' * 64
    OTHER = 'b' * 64

    def _digest(self, recorded, species_dict=None, **levels):
        """Helper: the header value written for the recorded digests and the exported species"""
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        with patch('arc.output._get_rmg_database_identity', return_value={}), \
                patch('arc.output._get_energy_corrections', return_value=EnergyCorrections(None, None, None, None)), \
                patch('arc.output._get_arkane_provenance', return_value=(None, None)), \
                patch('arc.output.get_git_commit', return_value=('', '')), \
                patch('arc.output._spc_to_dict', return_value=dict()), \
                patch('arc.output._compute_point_groups', return_value=dict()), \
                patch('arc.output._compute_species_corrections', return_value=dict()), \
                patch('arc.output._build_energy_corrections_for_species', return_value=list()), \
                patch('arc.output._drop_unapplied_corrections', return_value=list()), \
                patch('arc.output._correction_switches', return_value=(None, None)), \
                patch('arc.output._bac_is_applied_to', return_value=False), \
                patch('arc.output._state_gsm_provenance', return_value=None):
            write_output_yml(project='p', project_directory=tmp_dir, species_dict=species_dict or dict(),
                             reactions=[], output_dict=dict(), arc_aec_yml_sha256s=recorded, **levels)
        return read_yaml_file(os.path.join(tmp_dir, 'output', 'output.yml'))['arc_aec_yml_sha256']

    @staticmethod
    def _species(label, is_ts=False, e0=-10.0, digest=None):
        """Helper: a species stand-in carrying an E0 and the digest recorded with it"""
        return SimpleNamespace(label=label, is_ts=is_ts, e0=e0, e0_aec_yml_sha256=digest)

    def test_the_digest_recorded_with_an_exported_e0_joins_the_header(self):
        """Test that the E0 the TS check computed, copied onto a TS and a well, supplies the header digest"""
        species_dict = {'TS0': self._species('TS0', is_ts=True, digest=self.DIGEST),
                        'A': self._species('A', digest=self.DIGEST)}
        self.assertEqual(self._digest(None, species_dict), self.DIGEST)
        self.assertEqual(self._digest([self.DIGEST], species_dict), self.DIGEST)

    def test_differing_digests_across_the_final_processing_and_the_exported_e0s_are_null(self):
        """Test that a digest recorded with an E0 that differs from the processing one is not exported"""
        species_dict = {'TS0': self._species('TS0', is_ts=True, digest=self.OTHER)}
        with self.assertLogs('arc', level='WARNING'):
            self.assertIsNone(self._digest([self.DIGEST], species_dict))
        two_species = {'A': self._species('A', digest=self.DIGEST), 'B': self._species('B', digest=self.OTHER)}
        with self.assertLogs('arc', level='WARNING'):
            self.assertIsNone(self._digest(None, two_species))

    def test_a_digest_without_an_exported_e0_or_without_a_digest_is_not_collected(self):
        """Test that only a species that exports an E0 contributes, and a species without a digest adds none"""
        species_dict = {'A': self._species('A', e0=None, digest=self.OTHER),
                        'B': self._species('B', digest=None)}
        self.assertEqual(self._digest([self.DIGEST], species_dict), self.DIGEST)
        self.assertIsNone(self._digest(None, species_dict))

    def test_exactly_one_recorded_digest_is_exported(self):
        """Test that one digest, however often it was recorded, is the header value"""
        self.assertEqual(self._digest([self.DIGEST]), self.DIGEST)
        self.assertEqual(self._digest([self.DIGEST, self.DIGEST]), self.DIGEST)

    def test_no_recorded_digest_is_null_whatever_the_levels_are(self):
        """Test that nothing is matched from a level at output time"""
        arkane_level = Level(method='wb97xd', basis='def2tzvp', software='gaussian')
        for recorded in (None, list()):
            with self.subTest(recorded=recorded):
                self.assertIsNone(self._digest(recorded, sp_level=arkane_level, arkane_level_of_theory=arkane_level))

    def test_differing_digests_are_null_with_a_warning(self):
        """Test that two different digests are not exported, and the log says so"""
        with self.assertLogs('arc', level='WARNING') as logs:
            self.assertIsNone(self._digest([self.DIGEST, self.OTHER]))
        self.assertTrue(any('AEC.yml' in message for message in logs.output))

    def test_only_non_empty_strings_count(self):
        """Test that a malformed record is ignored"""
        self.assertEqual(self._digest([None, '', 7, self.DIGEST]), self.DIGEST)
        self.assertIsNone(self._digest([None, '']))


class TestTsFrequenciesInEssOrder(unittest.TestCase):
    """The TS-only ``freq_frequencies_cm1_ess_order`` and ``reaction_coordinate_mode_index``."""

    make_spc = TestSpeciesLevelsAndIrcEndpoints.make_spc

    FREQ_LOG = '/abs/calcs/TSs/TS0/freq_a1/output.out'

    def _ts(self, freqs, nmd, converged=True, record=None, freq_log=FREQ_LOG):
        """Helper: a TS record. The record the check left is completed with the number of modes it indexed and the
        file it parsed, unless it overrides them."""
        spc = self.make_spc('TS0', is_ts=True)
        spc.freqs = freqs
        spc.ts_checks = {'NMD': nmd, 'warnings': ''}
        if record is None:
            spc.nmd_record = dict() if not freqs else {'mode_index': freqs.index(min(freqs)),
                                                       'n_modes': len(freqs), 'freq_log_path': self.FREQ_LOG}
        else:
            spc.nmd_record = {'n_modes': len(freqs or list()), 'freq_log_path': self.FREQ_LOG, **record} \
                if record else dict()
        return _spc_to_dict(spc, {'TS0': {'convergence': converged, 'job_types': {},
                                          'paths': {'freq': freq_log}}}, '/abs')

    def test_the_index_is_null_when_the_nmd_check_indexed_a_different_number_of_modes(self):
        """Test that a record whose list was longer or shorter than the listed frequencies gives no index"""
        freqs = [-18.2, -1235.4, 101.0]
        for n_modes in (2, 6, 2 * len(freqs), None, 3.0, True, '3'):
            with self.subTest(n_modes=n_modes):
                result = self._ts(freqs, True, record={'mode_index': 1, 'n_modes': n_modes})
                self.assertEqual(result['freq_frequencies_cm1_ess_order'], freqs)
                self.assertIsNone(result['reaction_coordinate_mode_index'])
        self.assertEqual(self._ts(freqs, True, record={'mode_index': 1, 'n_modes': 3})
                         ['reaction_coordinate_mode_index'], 2)

    def test_the_index_is_null_when_the_nmd_check_parsed_a_different_log_than_the_exported_one(self):
        """Test that a record of another file, an unrecorded file, or an unexported frequency log gives no index"""
        freqs = [-18.2, -1235.4, 101.0]
        other = '/abs/calcs/TSs/TS0/composite_a2/output.out'
        for recorded in (other, None, '', 7):
            with self.subTest(recorded=recorded):
                result = self._ts(freqs, True, record={'mode_index': 1, 'freq_log_path': recorded})
                self.assertIsNone(result['reaction_coordinate_mode_index'])
        self.assertIsNone(self._ts(freqs, True, freq_log=other)['reaction_coordinate_mode_index'])
        self.assertIsNone(self._ts(freqs, True, freq_log='')['reaction_coordinate_mode_index'])
        self.assertIsNone(self._ts(freqs, True, freq_log='/elsewhere/output.out')['reaction_coordinate_mode_index'])
        relative = self._ts(freqs, True, record={'mode_index': 1, 'freq_log_path': '/abs/./calcs/TSs/TS0/freq_a1/output.out'})
        self.assertEqual(relative['reaction_coordinate_mode_index'], 2)

    def test_an_old_restart_without_the_number_of_modes_or_the_log_gives_no_index(self):
        """Test that a record holding only the position gives no index"""
        freqs = [-18.2, -1235.4, 101.0]
        for record in ({'mode_index': 1}, {'mode_index': 1, 'n_modes': 3}, {'mode_index': 1, 'freq_log_path': self.FREQ_LOG}):
            with self.subTest(record=record):
                spc = self.make_spc('TS0', is_ts=True)
                spc.freqs = freqs
                spc.ts_checks = {'NMD': True, 'warnings': ''}
                spc.nmd_record = record
                result = _spc_to_dict(spc, {'TS0': {'convergence': True, 'job_types': {},
                                                    'paths': {'freq': self.FREQ_LOG}}}, '/abs')
                self.assertEqual(result['freq_frequencies_cm1_ess_order'], freqs)
                self.assertIsNone(result['reaction_coordinate_mode_index'])

    def test_the_validated_mode_is_indexed_even_when_it_is_not_first(self):
        """With synthetic frequencies whose validated mode is listed second, the index counts from one"""
        freqs = [-18.2, -1235.4, 101.0, 350.5, 1500.0]
        result = self._ts(freqs, True)
        self.assertEqual(result['freq_frequencies_cm1_ess_order'], freqs)
        self.assertEqual(result['reaction_coordinate_mode_index'], 2)
        self.assertEqual(result['imaginary_frequencies_cm1'], [-1235.4, -18.2])

    def test_the_order_is_the_esss_not_a_sorted_one(self):
        """With a synthetic unsorted list, the frequencies are exported in the order given"""
        freqs = [300.0, -50.0, 1500.0, -900.0, 120.0]
        result = self._ts(freqs, True)
        self.assertEqual(result['freq_frequencies_cm1_ess_order'], freqs)
        self.assertEqual(result['reaction_coordinate_mode_index'], 4)

    def test_the_index_is_null_unless_the_displacement_check_passed(self):
        """Test that the index is null unless the displacement check passed"""
        freqs = [-18.2, -1235.4, 101.0]
        for nmd in (False, None):
            with self.subTest(nmd=nmd):
                result = self._ts(freqs, nmd)
                self.assertEqual(result['freq_frequencies_cm1_ess_order'], freqs)
                self.assertIsNone(result['reaction_coordinate_mode_index'])

    def test_a_check_forced_to_pass_by_skip_nmd_gives_no_index(self):
        """Test that a check forced to pass by skip nmd gives no index"""
        freqs = [-18.2, -1235.4, 101.0]
        result = self._ts(freqs, True, record={'mode_index': 1, 'forced': True})
        self.assertEqual(result['freq_frequencies_cm1_ess_order'], freqs)
        self.assertIsNone(result['reaction_coordinate_mode_index'])

    def test_the_index_is_the_recorded_zero_based_position_plus_one(self):
        """Test that the exported index is the position the check recorded, counted from one"""
        freqs = [-18.2, -1235.4, 101.0]
        for position, expected in ((0, 1), (1, 2)):
            with self.subTest(position=position):
                result = self._ts(freqs, True, record={'mode_index': position})
                self.assertEqual(result['reaction_coordinate_mode_index'], expected)

    def test_no_frequency_is_compared_so_equal_frequencies_cannot_confuse_the_index(self):
        """Test that two listed modes with the same frequency are told apart by the recorded position"""
        result = self._ts([-500.0, -500.0, 100.0], True, record={'mode_index': 1})
        self.assertEqual(result['reaction_coordinate_mode_index'], 2)

    def test_a_position_outside_the_list_or_not_imaginary_gives_no_index(self):
        """Test that a recorded position that does not point at a listed imaginary mode gives null"""
        freqs = [-18.2, -1235.4, 101.0]
        for position in (3, 7, -1, 2, 1.0, True, '1', None):
            with self.subTest(position=position):
                result = self._ts(freqs, True, record={'mode_index': position})
                self.assertEqual(result['freq_frequencies_cm1_ess_order'], freqs)
                self.assertIsNone(result['reaction_coordinate_mode_index'])

    def test_a_forced_pass_has_no_index(self):
        """Test that a check that skip_nmd forced to pass has no index even when a position was recorded"""
        result = self._ts([-18.2, -1235.4, 101.0], True, record={'mode_index': 1, 'forced': True})
        self.assertIsNone(result['reaction_coordinate_mode_index'])

    def test_a_restart_without_a_recorded_position_gives_no_index(self):
        """Test that a restart that recorded only the frequency, or nothing, gives no index"""
        freqs = [-18.2, -1235.4, 101.0]
        for record in (dict(), {'frequency_cm1': -1235.4}, {'mode_index': None}):
            with self.subTest(record=record):
                spc = self.make_spc('TS0', is_ts=True)
                spc.freqs = freqs
                spc.ts_checks = {'NMD': True, 'warnings': ''}
                spc.nmd_record = record
                result = _spc_to_dict(spc, {'TS0': {'convergence': True, 'job_types': {}, 'paths': {}}}, '/abs')
                self.assertIsNone(result['reaction_coordinate_mode_index'])

    def test_the_displacement_parser_can_list_more_modes_than_the_frequency_parser(self):
        """Test on a Gaussian log with two frequency blocks that the lists differ in length, which the recorded
        number of modes catches"""
        path = os.path.join(ARC_TESTING_PATH, 'freq', 'dual_freq_output.out')
        nmd_freqs = [float(freq) for freq in get_normal_mode_displacement(path)[0]]
        freqs = [float(freq) for freq in parse_frequencies(path)]
        self.assertNotEqual(len(nmd_freqs), len(freqs))
        imaginary_first = [-100.0] + freqs[1:]
        recorded_for_the_longer_list = {'mode_index': 0, 'n_modes': len(nmd_freqs)}
        self.assertIsNone(self._ts(imaginary_first, True, record=recorded_for_the_longer_list)
                          ['reaction_coordinate_mode_index'])
        recorded_for_the_listed = {'mode_index': 0, 'n_modes': len(freqs)}
        self.assertEqual(self._ts(imaginary_first, True, record=recorded_for_the_listed)
                         ['reaction_coordinate_mode_index'], 1)

    def test_the_frequencies_are_listed_in_the_order_the_nmd_check_indexes_them(self):
        """Test on real Gaussian and ORCA logs that the freq job's frequencies and the displacement parser agree"""
        for path in (os.path.join(ARC_TESTING_PATH, 'freq', 'TS_C3_intraH_8.out'),
                     os.path.join(ARC_TESTING_PATH, 'composite', 'C3H7', 'TS3.log'),
                     os.path.join(ARC_TESTING_PATH, 'normal_mode', 'n_cetane', 'output.log')):
            with self.subTest(path=os.path.basename(path)):
                parsed = get_normal_mode_displacement(path)
                self.assertIsNotNone(parsed)
                nmd_freqs = [float(freq) for freq in parsed[0]]
                self.assertEqual([float(freq) for freq in parse_frequencies(path)], nmd_freqs)
                position = get_index_of_abs_largest_neg_freq(parsed[0])
                if position is not None:
                    spc = self.make_spc('TS0', is_ts=True)
                    spc.freqs = [float(freq) for freq in parse_frequencies(path)]
                    spc.ts_checks = {'NMD': True, 'warnings': ''}
                    spc.nmd_record = {'mode_index': position, 'n_modes': len(nmd_freqs),
                                      'freq_log_path': self.FREQ_LOG}
                    result = _spc_to_dict(spc, {'TS0': {'convergence': True, 'job_types': {},
                                                        'paths': {'freq': self.FREQ_LOG}}}, '/abs')
                    self.assertEqual(result['reaction_coordinate_mode_index'], position + 1)
                    self.assertEqual(nmd_freqs[result['reaction_coordinate_mode_index'] - 1], min(nmd_freqs))

    def test_both_are_null_without_recorded_frequencies_or_a_converged_run(self):
        """Test that both are null without recorded frequencies or a converged run"""
        for freqs, converged in ((None, True), ([], True), ([-1000.0, 100.0], False)):
            with self.subTest(freqs=freqs, converged=converged):
                result = self._ts(freqs, True, converged=converged)
                self.assertIsNone(result['freq_frequencies_cm1_ess_order'])
                self.assertIsNone(result['reaction_coordinate_mode_index'])

    def test_a_species_record_has_neither_key(self):
        """Test that a species record has neither key"""
        result = _spc_to_dict(self.make_spc(), {}, '/abs')
        self.assertNotIn('freq_frequencies_cm1_ess_order', result)
        self.assertNotIn('reaction_coordinate_mode_index', result)

    def test_nmd_forced_distinguishes_a_forced_pass_from_a_genuine_one_and_no_record(self):
        """Test nmd_forced: true for a forced pass, false for a genuine verdict, null without a check record"""
        freqs = [-18.2, -1235.4, 101.0]
        self.assertIs(self._ts(freqs, True, record={'mode_index': 1, 'forced': True})['nmd_forced'], True)
        self.assertIs(self._ts(freqs, True)['nmd_forced'], False)
        self.assertIs(self._ts(freqs, True, record={'mode_index': 1, 'forced': False})['nmd_forced'], False)
        self.assertIs(self._ts(freqs, False)['nmd_forced'], False)
        self.assertIsNone(self._ts(freqs, True, record=dict())['nmd_forced'])
        self.assertIsNone(self._ts(freqs, None)['nmd_forced'])

    def test_nmd_forced_is_null_when_the_record_contradicts_the_verdict(self):
        """Test that a forced record beside a verdict that is not a pass states nothing"""
        result = self._ts([-18.2, -1235.4], False, record={'mode_index': 1, 'forced': True})
        self.assertIsNone(result['nmd_forced'])

    def _neb_ts(self, guesses):
        """Helper: the TS record of a species holding the given TS guesses."""
        spc = self.make_spc('TS0', is_ts=True)
        spc.ts_guesses = guesses
        return _spc_to_dict(spc, {'TS0': {'convergence': True, 'job_types': {}, 'paths': {}}}, '/abs')

    def _neb_logs(self):
        """Helper: a NEB log that states convergence, and a copy truncated before the banner, in a scratch directory."""
        scratch = tempfile.mkdtemp(prefix='neb_logs_')
        self.addCleanup(shutil.rmtree, scratch, ignore_errors=True)
        converged = os.path.join(ARC_TESTING_PATH, 'neb', 'neb_res.out')
        truncated = os.path.join(scratch, 'truncated.out')
        with open(converged, 'r') as f:
            lines = f.readlines()
        cut = next(i for i, line in enumerate(lines) if 'THE NEB OPTIMIZATION HAS CONVERGED' in line)
        with open(truncated, 'w') as f:
            f.writelines(lines[:cut])
        return converged, truncated, scratch

    def test_neb_succeeded_is_true_when_a_recorded_orca_neb_log_states_convergence(self):
        """Test neb_succeeded true for an orca_neb guess whose log states convergence, chosen or a merged source."""
        converged, truncated, _ = self._neb_logs()
        neb = TSGuess(index=0, method='orca_neb', success=True, xyz='C 0 0 0', log_path=converged)
        self.assertIs(self._neb_ts([neb])['neb_succeeded'], True)
        merged = TSGuess(index=1, method='heuristics', success=True, xyz='C 0 0 0')
        merged.method_sources = ['heuristics', 'orca_neb']
        merged.method_source_paths = {'orca_neb': converged}
        self.assertIs(self._neb_ts([merged])['neb_succeeded'], True)
        crashed = TSGuess(index=2, method='orca_neb', success=True, xyz='C 0 0 0', log_path=truncated)
        self.assertIs(self._neb_ts([crashed, neb])['neb_succeeded'], True)

    def test_neb_succeeded_is_false_when_the_readable_orca_neb_logs_do_not_state_convergence(self):
        """Test neb_succeeded false for a crashed NEB, whatever its geometry or success flag says."""
        _, truncated, _ = self._neb_logs()
        crashed = TSGuess(index=0, method='orca_neb', success=True, xyz='C 0 0 0', log_path=truncated)
        self.assertIs(self._neb_ts([crashed])['neb_succeeded'], False)
        merged = TSGuess(index=1, method='heuristics', success=True, xyz='C 0 0 0')
        merged.method_sources = ['heuristics', 'orca_neb']
        merged.method_source_paths = {'orca_neb': truncated}
        self.assertIs(self._neb_ts([merged])['neb_succeeded'], False)
        unreadable = TSGuess(index=2, method='orca_neb', success=True, xyz='C 0 0 0', log_path='/abs/missing.out')
        self.assertIs(self._neb_ts([crashed, unreadable])['neb_succeeded'], False)

    def test_neb_succeeded_is_null_without_a_readable_orca_neb_log(self):
        """Test neb_succeeded null with no guesses, other methods only, no recorded log or an unreadable one."""
        self.assertIsNone(self._neb_ts([])['neb_succeeded'])
        self.assertIsNone(self._neb_ts([TSGuess(index=0, method='gsm', success=True, xyz='C 0 0 0')])['neb_succeeded'])
        self.assertIsNone(self._neb_ts([TSGuess(index=0, method='orca_neb', success=True, xyz='C 0 0 0')])
                          ['neb_succeeded'])
        missing = TSGuess(index=0, method='orca_neb', success=True, xyz='C 0 0 0', log_path='/abs/missing.out')
        self.assertIsNone(self._neb_ts([missing])['neb_succeeded'])
        merged = TSGuess(index=1, method='heuristics', success=True, xyz='C 0 0 0')
        merged.method_sources = ['heuristics', 'orca_neb']
        self.assertIsNone(self._neb_ts([merged])['neb_succeeded'])
        spc = self.make_spc('TS0', is_ts=True)
        spc.ts_guesses = []
        spc.chosen_ts_method = 'orca_neb'
        spc.successful_methods = ['orca_neb']
        result = _spc_to_dict(spc, {'TS0': {'convergence': True, 'job_types': {}, 'paths': {'neb': '/abs/neb.log'}}},
                              '/abs')
        self.assertIsNone(result['neb_succeeded'])

    def test_a_species_record_has_no_neb_succeeded(self):
        """Test that neb_succeeded is TS-only"""
        self.assertNotIn('neb_succeeded', _spc_to_dict(self.make_spc(), {}, '/abs'))

    def test_a_species_record_has_no_nmd_forced(self):
        """Test that nmd_forced is TS-only"""
        self.assertNotIn('nmd_forced', _spc_to_dict(self.make_spc(), {}, '/abs'))


class TestReactionAtomMapExport(unittest.TestCase):
    """The reaction ``atom_map`` family of keys."""

    keys = ('atom_map', 'atom_map_reactant_labels', 'atom_map_product_labels', 'atom_map_source', 'atom_map_method')

    @staticmethod
    def _optimized(spc):
        """The species with the geometry it was given recorded as its final one, which the record exports."""
        spc.final_xyz = spc.get_xyz(generate=False)
        return spc

    @staticmethod
    def _rxn():
        h2o_xyz_1 = """O      -0.00032832    0.39781490    0.00000000
                       H      -0.76330345   -0.19953755    0.00000000
                       H       0.76363177   -0.19827735    0.00000000"""
        h2o_xyz_2 = """H      -0.76330345   -0.19953755    0.00000000
                       H       0.76363177   -0.19827735    0.00000000
                       O      -0.00032832    0.39781490    0.00000000"""
        return ARCReaction(reactants=['H2O'], products=['H2O'],
                           r_species=[TestReactionAtomMapExport._optimized(ARCSpecies(label='H2O', xyz=h2o_xyz_1))],
                           p_species=[TestReactionAtomMapExport._optimized(ARCSpecies(label='H2O', xyz=h2o_xyz_2))])

    def test_a_declared_map_is_exported_as_declared(self):
        rxn = self._rxn()
        rxn._set_atom_map([2, 0, 1], 'declared')
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['atom_map'], [2, 0, 1])
        self.assertEqual(result['atom_map_source'], 'declared')
        self.assertIsNone(result['atom_map_method'])

    def test_a_map_of_unrecorded_origin_has_no_source(self):
        rxn = self._rxn()
        rxn.atom_map = [2, 0, 1]
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['atom_map'], [2, 0, 1])
        self.assertIsNone(result['atom_map_source'])
        self.assertIsNone(result['atom_map_method'])

    def test_an_inferred_map_is_exported_as_inferred_with_its_method_and_stays_so_after_a_restart(self):
        rxn = self._rxn()
        self.assertEqual(rxn.atom_map, [2, 0, 1])
        for exported in (rxn, ARCReaction(reaction_dict=rxn.as_dict())):
            result = _rxn_to_dict(exported)
            self.assertEqual((result['atom_map'], result['atom_map_source']), ([2, 0, 1], 'inferred'))
            self.assertTrue(result['atom_map_method'].startswith('arc.mapping.driver.map_reaction'))

    def test_exporting_never_computes_a_map(self):
        rxn = self._rxn()
        with patch('arc.reaction.reaction.map_reaction') as map_reaction:
            result = _rxn_to_dict(rxn)
            map_reaction.assert_not_called()
        for key in self.keys:
            self.assertIsNone(result[key])
        self.assertIsNone(rxn._atom_map)

    ETHANE = """C 0.0 0.0 0.0
                H -0.36 1.028 0.0
                H -0.36 -0.514 0.89
                H -0.36 -0.514 -0.89
                C 1.54 0.0 0.0
                H 1.9 1.028 0.0
                H 1.9 -0.514 0.89
                H 1.9 -0.514 -0.89"""

    def test_a_geometry_that_does_not_follow_its_mol_blocks_the_map_even_for_a_same_element_permutation(self):
        """Test that exchanging two hydrogens of different carbons keeps the element sequence and still withholds the
        map, the reason is logged, and a geometry in the atom order of its mol exports it."""
        rxn = ARCReaction(r_species=[self._optimized(ARCSpecies(label='C2H6', xyz=self.ETHANE))],
                          p_species=[self._optimized(ARCSpecies(label='C2H6_p', xyz=self.ETHANE))])
        rxn._set_atom_map(list(range(8)), 'declared')
        self.assertEqual(_rxn_to_dict(rxn)['atom_map'], list(range(8)))
        product = rxn.p_species[0]
        xyz = dict(product.final_xyz)
        coords = list(xyz['coords'])
        coords[1], coords[5] = coords[5], coords[1]
        xyz['coords'] = tuple(coords)
        product.final_xyz = xyz
        self.assertEqual(xyz['symbols'], rxn.r_species[0].final_xyz['symbols'])
        with self.assertLogs('arc', level='WARNING') as logs:
            result = _rxn_to_dict(rxn)
        for key in self.keys:
            self.assertIsNone(result[key], key)
        self.assertTrue(any('atom map' in message for message in logs.output))

    def test_a_product_without_a_geometry_exports_no_map_labels_source_or_method(self):
        """Test that a map whose product has no geometry is withheld whole, with its provenance."""
        rxn = self._rxn()
        rxn._set_atom_map([2, 0, 1], 'declared')
        product = rxn.p_species[0]
        product.initial_xyz = None
        product.final_xyz = None
        product.cheap_conformer = None
        product.most_stable_conformer = None
        product.conformers = list()
        self.assertIsNone(product.get_xyz(generate=False))
        result = _rxn_to_dict(rxn)
        for key in self.keys:
            self.assertIsNone(result[key], key)

    def test_the_labels_follow_the_species_order_the_map_counts_atoms_in_and_expand_repeats(self):
        """Test that labels follow r_species order, not the sorted reactant_labels, one per occurrence."""
        ch4 = self._optimized(ARCSpecies(label='CH4', xyz="""C 0.0 0.0 0.0
                                                      H 0.629 0.629 0.629
                                                      H -0.629 -0.629 0.629
                                                      H -0.629 0.629 -0.629
                                                      H 0.629 -0.629 -0.629"""))
        oh = self._optimized(ARCSpecies(label='OH', multiplicity=2, xyz="""O 0.0 0.0 0.0
                                                       H 0.97 0.0 0.0"""))
        h2o = self._optimized(ARCSpecies(label='H2O', xyz="""O 0.0 0.0 0.0
                                                       H 0.96 0.0 0.0
                                                       H -0.24 0.93 0.0"""))
        ch3 = self._optimized(ARCSpecies(label='CH3', multiplicity=2, xyz="""C 0.0 0.0 0.0
                                                           H 1.08 0.0 0.0
                                                           H -0.54 0.935 0.0
                                                           H -0.54 -0.935 0.0"""))
        rxn = ARCReaction(r_species=[oh, ch4], p_species=[h2o, ch3])
        rxn._set_atom_map([0, 1, 3, 2, 4, 5, 6], 'declared')
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['reactant_labels'], ['CH4', 'OH'])
        self.assertEqual(result['atom_map_reactant_labels'], ['OH', 'CH4'])
        self.assertEqual(result['atom_map_product_labels'], ['H2O', 'CH3'])
        self.assertEqual(result['atom_map'], [0, 1, 3, 2, 4, 5, 6])
        rxn = ARCReaction(label='CH3 + CH3 <=> C2H6',
                          r_species=[ch3],
                          p_species=[self._optimized(ARCSpecies(label='C2H6', xyz="""C 0.0 0.0 0.0
                                                                              H -0.36 1.028 0.0
                                                                              H -0.36 -0.514 0.89
                                                                              H -0.36 -0.514 -0.89
                                                                              C 1.54 0.0 0.0
                                                                              H 1.9 1.028 0.0
                                                                              H 1.9 -0.514 0.89
                                                                              H 1.9 -0.514 -0.89"""))])
        rxn._set_atom_map([0, 1, 2, 3, 4, 5, 6, 7], 'declared')
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['reactant_labels'], ['CH3'])
        self.assertEqual(result['atom_map_reactant_labels'], ['CH3', 'CH3'])
        self.assertEqual(result['atom_map_product_labels'], ['C2H6'])

    def test_a_map_that_does_not_conserve_the_element_is_not_exported(self):
        rxn = self._rxn()
        rxn._set_atom_map([2, 1, 0], 'declared')
        self.assertEqual(_rxn_to_dict(rxn)['atom_map'], [2, 1, 0])
        rxn._set_atom_map([0, 2, 1], 'declared')
        result = _rxn_to_dict(rxn)
        for key in self.keys:
            self.assertIsNone(result[key])
        for bad in ([0, 1], [0, 1, 1], [0, 1, 3]):
            with self.subTest(bad=bad):
                rxn._set_atom_map(bad, 'declared')
                self.assertIsNone(_rxn_to_dict(rxn)['atom_map'])

    def test_a_malformed_map_is_not_exported_and_an_unknown_source_is_null(self):
        rxn = self._rxn()
        for bad in ('0,1,2', [0, 'a', 2], [True, 0, 1]):
            with self.subTest(bad=bad):
                rxn._atom_map = bad
                result = _rxn_to_dict(rxn)
                for key in self.keys:
                    self.assertIsNone(result[key])
        rxn._atom_map, rxn._atom_map_source = [2, 0, 1], 'guessed'
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['atom_map'], [2, 0, 1])
        self.assertIsNone(result['atom_map_source'])
        self.assertIsNone(result['atom_map_method'])


class TestReactionSpeciesLabels(unittest.TestCase):
    """The reaction ``reactant_species_labels`` and ``product_species_labels``, one entry per occurrence."""

    def test_a_repeated_reactant_is_listed_once_per_occurrence(self):
        """Test that HO2 + HO2 <=> H2O2 + O2 states HO2 twice while reactant_labels keeps it once"""
        rxn = ARCReaction(label='HO2 + HO2 <=> H2O2 + O2',
                          r_species=[ARCSpecies(label='HO2', smiles='O[O]')],
                          p_species=[ARCSpecies(label='H2O2', smiles='OO'), ARCSpecies(label='O2', smiles='[O][O]')])
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['reactant_labels'], ['HO2'])
        self.assertEqual(result['reactant_species_labels'], ['HO2', 'HO2'])
        self.assertEqual(result['product_labels'], ['H2O2', 'O2'])
        self.assertEqual(result['product_species_labels'], ['H2O2', 'O2'])

    def test_a_repeated_product_is_listed_once_per_occurrence(self):
        """Test that a dissociation into two identical fragments states the fragment twice"""
        rxn = ARCReaction(label='C2H6 <=> CH3 + CH3',
                          r_species=[ARCSpecies(label='C2H6', smiles='CC')],
                          p_species=[ARCSpecies(label='CH3', smiles='[CH3]')])
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['reactant_species_labels'], ['C2H6'])
        self.assertEqual(result['product_labels'], ['CH3'])
        self.assertEqual(result['product_species_labels'], ['CH3', 'CH3'])

    def test_a_unimolecular_reaction_lists_each_species_once(self):
        """Test that an isomerization states one reactant and one product"""
        rxn = ARCReaction(label='n-C4H9 <=> s-C4H9',
                          r_species=[ARCSpecies(label='n-C4H9', smiles='[CH2]CCC')],
                          p_species=[ARCSpecies(label='s-C4H9', smiles='C[CH]CC')])
        result = _rxn_to_dict(rxn)
        self.assertEqual(result['reactant_species_labels'], ['n-C4H9'])
        self.assertEqual(result['product_species_labels'], ['s-C4H9'])

    def test_a_reaction_without_species_objects_states_no_species_labels(self):
        """Test that a reaction built from labels alone gives null species labels and keeps the label lists."""
        rxn = ARCReaction(label='CH4 + OH <=> CH3 + H2O')
        result = _rxn_to_dict(rxn)
        self.assertIsNone(result['reactant_species_labels'])
        self.assertIsNone(result['product_species_labels'])
        self.assertEqual(result['reactant_labels'], ['CH4', 'OH'])
        self.assertEqual(result['product_labels'], ['CH3', 'H2O'])

    def test_the_labels_agree_with_the_atom_map_labels_when_the_map_exists(self):
        """Test that the species labels equal atom_map_reactant_labels and atom_map_product_labels"""
        ch3 = TestReactionAtomMapExport._optimized(ARCSpecies(label='CH3', multiplicity=2, xyz="""C 0.0 0.0 0.0
                                                           H 1.08 0.0 0.0
                                                           H -0.54 0.935 0.0
                                                           H -0.54 -0.935 0.0"""))
        c2h6 = TestReactionAtomMapExport._optimized(ARCSpecies(label='C2H6', xyz="""C 0.0 0.0 0.0
                                                          H -0.36 1.028 0.0
                                                          H -0.36 -0.514 0.89
                                                          H -0.36 -0.514 -0.89
                                                          C 1.54 0.0 0.0
                                                          H 1.9 1.028 0.0
                                                          H 1.9 -0.514 0.89
                                                          H 1.9 -0.514 -0.89"""))
        rxn = ARCReaction(label='CH3 + CH3 <=> C2H6', r_species=[ch3], p_species=[c2h6])
        rxn._set_atom_map([0, 1, 2, 3, 4, 5, 6, 7], 'declared')
        result = _rxn_to_dict(rxn)
        self.assertIsNotNone(result['atom_map'])
        self.assertEqual(result['reactant_species_labels'], ['CH3', 'CH3'])
        self.assertEqual(result['reactant_species_labels'], result['atom_map_reactant_labels'])
        self.assertEqual(result['product_species_labels'], result['atom_map_product_labels'])


class TestTsAtomMapExport(unittest.TestCase):
    """The reaction ``ts_atom_map`` and ``ts_atom_map_unavailable_reason``."""

    SYMBOLS = ('C', 'H', 'H', 'H', 'H', 'O', 'H')
    R_COORDS = ((0.0, 0.0, 0.0), (0.629, 0.629, 0.629), (-0.629, -0.629, 0.629), (-0.629, 0.629, -0.629),
                (0.629, -0.629, -0.629), (6.0, 0.0, 0.0), (6.97, 0.0, 0.0))
    P_COORDS = ((0.0, 0.0, 0.0), (1.08, 0.0, 0.0), (-0.54, 0.935, 0.0), (-0.54, -0.935, 0.0),
                (5.7597, 0.9294, 0.0), (6.0, 0.0, 0.0), (6.96, 0.0, 0.0))
    ATOM_MAP = [0, 1, 2, 3, 5, 4, 6]

    def _ts_atom_map(self):
        return {'ts_label': 'TS0', 'reactants': list(range(7)), 'products': [0, 1, 2, 3, 5, 4, 6],
                'method': 'irc_endpoint_cgr_isomorphism', 'reactant_endpoint': 1,
                'ts_atom_order_follows_reactants': True}

    def _rxn(self, ts_atom_map='default', reason=None, irc=True):
        def species(label, smiles, multiplicity, atoms, coords):
            xyz = xyz_from_data(coords=tuple(coords[i] for i in atoms), symbols=tuple(self.SYMBOLS[i] for i in atoms))
            return ARCSpecies(label=label, smiles=smiles, multiplicity=multiplicity, xyz=xyz)

        rxn = ARCReaction(r_species=[species('CH4', 'C', 1, [0, 1, 2, 3, 4], self.R_COORDS),
                                     species('OH', '[OH]', 2, [5, 6], self.R_COORDS)],
                          p_species=[species('CH3', '[CH3]', 2, [0, 1, 2, 3], self.P_COORDS),
                                     species('H2O', 'O', 1, [5, 4, 6], self.P_COORDS)])
        rxn._set_atom_map(list(self.ATOM_MAP), 'declared')
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True,
                                    xyz=xyz_from_data(coords=self.R_COORDS, symbols=self.SYMBOLS))
        for spc in rxn.r_species + rxn.p_species + [rxn.ts_species]:
            spc.final_xyz = spc.get_xyz(generate=False)
        rxn.ts_species.ts_checks['IRC'] = irc
        rxn.ts_species.ts_atom_map = self._ts_atom_map() if ts_atom_map == 'default' else ts_atom_map
        rxn.ts_species.ts_atom_map_unavailable_reason = reason
        return rxn

    def test_a_recorded_map_is_exported_with_no_reason(self):
        """Test that a well-formed record is exported as recorded, beside the species labels and the atom map"""
        result = _rxn_to_dict(self._rxn())
        self.assertEqual(result['ts_atom_map'], self._ts_atom_map())
        self.assertIsNone(result['ts_atom_map_unavailable_reason'])
        self.assertEqual(result['atom_map'], self.ATOM_MAP)

    def test_every_recorded_reason_is_exported_and_the_map_is_null(self):
        """Test that a reason the check recorded is exported as it is"""
        for reason in ('no_ts', 'irc_fallback_path', 'irc_start_geometry_differs', 'no_atom_map', 'atom_map_contradicts_ts'):
            with self.subTest(reason=reason):
                result = _rxn_to_dict(self._rxn(ts_atom_map=None, reason=reason))
                self.assertIsNone(result['ts_atom_map'])
                self.assertEqual(result['ts_atom_map_unavailable_reason'], reason)

    def test_the_reasons_that_are_derived_at_export(self):
        """Test no_ts, irc_not_passed, no_atom_map and not_recorded"""
        rxn = self._rxn()
        rxn.ts_species = None
        self.assertEqual(_rxn_to_dict(rxn)['ts_atom_map_unavailable_reason'], 'no_ts')
        rxn = self._rxn()
        rxn.ts_species.xyz = None
        rxn.ts_species.final_xyz = rxn.ts_species.initial_xyz = None
        rxn.ts_species.conformers = list()
        rxn.ts_species.ts_guesses = list()
        rxn.ts_species.most_stable_conformer = rxn.ts_species.cheap_conformer = None
        self.assertEqual(_rxn_to_dict(rxn)['ts_atom_map_unavailable_reason'], 'no_ts')
        for irc in (None, False):
            with self.subTest(irc=irc):
                result = _rxn_to_dict(self._rxn(irc=irc))
                self.assertIsNone(result['ts_atom_map'])
                self.assertEqual(result['ts_atom_map_unavailable_reason'], 'irc_not_passed')
        result = _rxn_to_dict(self._rxn(ts_atom_map=None))
        self.assertEqual(result['ts_atom_map_unavailable_reason'], 'not_recorded')
        rxn = self._rxn(ts_atom_map=None)
        rxn._atom_map = None
        self.assertEqual(_rxn_to_dict(rxn)['ts_atom_map_unavailable_reason'], 'no_atom_map')
        rxn = self._rxn()
        rxn._atom_map = None
        self.assertEqual(_rxn_to_dict(rxn)['ts_atom_map_unavailable_reason'], 'no_atom_map')
        result = _rxn_to_dict(self._rxn(ts_atom_map=None, reason='not-a-reason'))
        self.assertEqual(result['ts_atom_map_unavailable_reason'], 'not_recorded')

    @staticmethod
    def _write_gaussian_log(path, first, last):
        """Write a minimal Gaussian log that ended normally, with the given first and last Input orientation tables."""
        rule = ' ' + '-' * 69 + '\n'
        with open(path, 'w') as f:
            f.write(' Entering Gaussian System, Link 0=g16\n')
            for geometry in (first, last):
                f.write('                          Input orientation:                          \n' + rule
                        + ' Center     Atomic      Atomic             Coordinates (Angstroms)\n'
                        + ' Number     Number       Type             X           Y           Z\n' + rule)
                for i, (symbol, (x, y, z)) in enumerate(zip(geometry['symbols'], geometry['coords'])):
                    f.write(f'{i + 1:7d}{NUMBER_BY_SYMBOL[symbol]:11d}{0:12d}{x:16.6f}{y:12.6f}{z:12.6f}\n')
                f.write(rule)
            f.write(' Normal termination of Gaussian 16 at Thu Jan  1 00:00:00 2026.\n')

    def test_the_map_the_ts_check_records_is_exported_and_agrees_with_the_atom_map(self):
        """Test the exported ts_atom_map, end to end, for a TS that does not follow the reactant order"""
        order = [5, 6, 0, 4, 1, 2, 3]
        ts_coords = ((0.0, 0.0, 0.0), (-0.36, 1.03, 0.0), (-0.36, -0.51, 0.89), (-0.36, -0.51, -0.89),
                     (1.3, 0.0, 0.0), (2.6, 0.0, 0.0), (3.4, 0.55, 0.0))
        symbols = tuple(self.SYMBOLS[i] for i in order)
        rxn = self._rxn(ts_atom_map=None)
        rxn.ts_species = ARCSpecies(label='TS0', is_ts=True,
                                    xyz=xyz_from_data(coords=tuple(ts_coords[i] for i in order), symbols=symbols))
        endpoint_r = xyz_from_data(coords=tuple(self.R_COORDS[i] for i in order), symbols=symbols)
        endpoint_p = xyz_from_data(coords=tuple(self.P_COORDS[i] for i in order), symbols=symbols)
        rxn.ts_species.final_xyz = rxn.ts_species.get_xyz(generate=False)
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        irc_logs, endpoint_logs = list(), list()
        for i, endpoint in enumerate((endpoint_r, endpoint_p)):
            irc_logs.append(os.path.join(scratch, f'irc_{i}.out'))
            endpoint_logs.append(os.path.join(scratch, f'opt_{i}.out'))
            self._write_gaussian_log(irc_logs[i], rxn.ts_species.get_xyz(generate=False), endpoint)
            self._write_gaussian_log(endpoint_logs[i], endpoint, endpoint)
        ts_checks.check_irc_species_and_rxn(xyz_1=endpoint_r, xyz_2=endpoint_p, rxn=rxn, irc_log_paths=irc_logs,
                                            endpoint_log_paths=endpoint_logs)
        result = _rxn_to_dict(rxn)
        recorded = rxn.ts_species.ts_atom_map
        self.assertEqual(result['ts_atom_map'], recorded)
        self.assertIsNone(result['ts_atom_map_unavailable_reason'])
        self.assertEqual(result['reactant_species_labels'], ['CH4', 'OH'])
        self.assertEqual(result['atom_map'], self.ATOM_MAP)
        reactants = recorded['reactants']
        self.assertEqual((reactants[0], reactants[4], reactants[5], reactants[6]), (2, 3, 0, 1))
        for i, j in enumerate(self.ATOM_MAP):
            self.assertEqual(recorded['products'][j], reactants[i])

    def test_a_malformed_map_is_dropped_to_null_and_logged(self):
        """Test that every way a recorded map can be malformed gives null with the reason not_recorded"""
        valid = self._ts_atom_map()
        swapped = list(valid['reactants'])
        swapped[0], swapped[1] = swapped[1], swapped[0]
        element_violation = list(valid['reactants'])
        element_violation[0], element_violation[5] = element_violation[5], element_violation[0]
        cases = {
            'short reactants': dict(valid, reactants=valid['reactants'][:-1]),
            'long products': dict(valid, products=valid['products'] + [7]),
            'not a bijection': dict(valid, reactants=[0, 0, 2, 3, 4, 5, 6]),
            'out of range': dict(valid, reactants=[0, 1, 2, 3, 4, 5, 7]),
            'a bool entry': dict(valid, reactants=[False, 1, 2, 3, 4, 5, 6]),
            'a float entry': dict(valid, reactants=[0.0, 1, 2, 3, 4, 5, 6]),
            'an element is not conserved': dict(valid, reactants=element_violation, ts_atom_order_follows_reactants=False),
            'two hydrogens are exchanged in reactants only': dict(valid, reactants=[0, 2, 1, 3, 4, 5, 6],
                                                                  ts_atom_order_follows_reactants=False),
            'the atom map is not respected': dict(valid, reactants=swapped, ts_atom_order_follows_reactants=False),
            'wrong method': dict(valid, method='other'),
            'wrong ts label': dict(valid, ts_label='TS1'),
            'reactant endpoint 3': dict(valid, reactant_endpoint=3),
            'reactant endpoint a bool': dict(valid, reactant_endpoint=True),
            'wrong flag': dict(valid, ts_atom_order_follows_reactants=False),
            'flag not a bool': dict(valid, ts_atom_order_follows_reactants=1),
            'extra key': dict(valid, extra=1),
            'missing key': {key: value for key, value in valid.items() if key != 'method'},
            'products not a list': dict(valid, products=tuple(valid['products'])),
        }
        for name, malformed in cases.items():
            with self.subTest(case=name):
                with self.assertLogs('arc', level='WARNING') as logs:
                    result = _rxn_to_dict(self._rxn(ts_atom_map=malformed))
                self.assertIsNone(result['ts_atom_map'])
                self.assertEqual(result['ts_atom_map_unavailable_reason'], 'not_recorded')
                self.assertTrue(any('malformed' in message for message in logs.output))

    def test_a_participant_geometry_that_does_not_follow_its_mol_blocks_the_export(self):
        """Test that a species whose geometry has another atom order than its molecule gives no map"""
        rxn = self._rxn()
        coords = list(self.R_COORDS[:5])
        coords[1], coords[2] = coords[2], (3.0, 3.0, 3.0)
        rxn.r_species[0].final_xyz = xyz_from_data(coords=tuple(coords), symbols=self.SYMBOLS[:5])
        result = _rxn_to_dict(rxn)
        self.assertIsNone(result['ts_atom_map'])
        self.assertEqual(result['ts_atom_map_unavailable_reason'], 'species_atom_order_mismatch')
        rxn = self._rxn()
        rxn.p_species[1].final_xyz = xyz_from_data(coords=((6.0, 0.0, 0.0), (9.0, 0.0, 0.0), (6.96, 0.0, 0.0)),
                                                    symbols=('O', 'H', 'H'))
        self.assertEqual(_rxn_to_dict(rxn)['ts_atom_map_unavailable_reason'], 'species_atom_order_mismatch')

    def test_a_perceived_geometry_keeps_the_atom_order_of_the_given_geometry(self):
        """Test that a species given an xyz has a mol in the atom order of that xyz, so the orders agree"""
        rxn = self._rxn()
        for spc in rxn.r_species + rxn.p_species:
            self.assertEqual([atom.element.symbol for atom in spc.mol.atoms], list(spc.get_xyz(generate=False)['symbols']))


class TestIrcParticipantMappingExport(unittest.TestCase):
    """The TS-only ``irc_participant_mapping``."""

    make_spc = TestSpeciesLevelsAndIrcEndpoints.make_spc
    mapping = {'sides_distinguishable': True, 'atom_order_matches_ts': None,
               'reactants': {'endpoint_label': 'IRC_TS0_1',
                             'participants': [{'label': 'CH3', 'position': 1, 'occurrence': 1,
                                               'atom_indices': [0, 1, 2, 3]},
                                              {'label': 'CH3', 'position': 2, 'occurrence': 2,
                                               'atom_indices': [4, 5, 6, 7]}]},
               'products': {'endpoint_label': None,
                            'participants': [{'label': 'C2H6', 'position': 1, 'occurrence': 1,
                                              'atom_indices': list(range(8))}]}}

    def _ts(self, mapping, irc=True):
        spc = self.make_spc('TS0', is_ts=True)
        spc.ts_checks = {'IRC': irc, 'warnings': ''}
        spc.irc_participant_mapping = copy.deepcopy(mapping)
        for endpoint, well in ((1, 'reactants'), (2, 'products')):
            if isinstance(spc.irc_participant_mapping, dict) and isinstance(spc.irc_participant_mapping.get(well), dict):
                spc.irc_participant_mapping[well]['endpoint'] = endpoint
        return _spc_to_dict(spc, {'TS0': {'convergence': True, 'job_types': {}, 'paths': {}}}, '/abs')

    def test_a_recorded_mapping_is_exported_without_the_endpoint_number(self):
        """Test that the recorded endpoint number is not exported, and the rest is exported as recorded."""
        self.assertEqual(self._ts(self.mapping)['irc_participant_mapping'], self.mapping)

    def test_it_is_null_when_not_recorded_or_when_the_irc_did_not_validate_the_ts(self):
        for mapping, irc in ((None, True), (self.mapping, False), (self.mapping, None)):
            with self.subTest(recorded=mapping is not None, irc=irc):
                self.assertIsNone(self._ts(mapping, irc=irc)['irc_participant_mapping'])

    def test_a_malformed_record_is_dropped_instead_of_exported(self):
        for path, value in ((('products', 'endpoint_label'), 5),
                            (('products', 'participants'), 'x'),
                            (('reactants', 'participants', 0, 'atom_indices'), [0, 'a']),
                            (('reactants', 'participants', 0, 'label'), None),
                            (('reactants', 'participants', 0, 'position'), 0),
                            (('reactants', 'participants', 0, 'occurrence'), 0),
                            (('reactants', 'participants', 0, 'atom_indices'), [-1]),
                            (('reactants', 'participants', 0, 'atom_indices'), [1, 1]),
                            (('sides_distinguishable',), 'yes'),
                            (('atom_order_matches_ts',), 'yes')):
            with self.subTest(path=path):
                mapping = copy.deepcopy(self.mapping)
                target = mapping
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                self.assertIsNone(self._ts(mapping)['irc_participant_mapping'])
        self.assertIsNone(self._ts({'reactants': self.mapping['reactants']})['irc_participant_mapping'])
        for missing in ('sides_distinguishable', 'atom_order_matches_ts'):
            mapping = copy.deepcopy(self.mapping)
            del mapping[missing]
            self.assertIsNone(self._ts(mapping)['irc_participant_mapping'])

    def test_a_species_record_has_no_such_key(self):
        self.assertNotIn('irc_participant_mapping', _spc_to_dict(self.make_spc(), {}, '/abs'))


def _xyz_dict(symbols, coords, isotopes=None):
    """Helper: xyz dict"""
    return xyz_from_data(coords=coords, symbols=symbols, isotopes=isotopes)


def _benzene_coords(stretch=1.0):
    """Helper: benzene coords"""
    coords, symbols = [], []
    for radius, symbol in ((1.397, 'C'), (2.481, 'H')):
        for k in range(6):
            angle = math.radians(60 * k)
            coords.append((stretch * radius * math.cos(angle), radius * math.sin(angle), 0.0))
            symbols.append(symbol)
    return symbols, coords


def _ammonia_coords():
    """Helper: ammonia coords"""
    bond, hnh = 1.012, math.radians(106.7)
    theta = math.asin(2 / math.sqrt(3) * math.sin(hnh / 2))
    rho, z = bond * math.sin(theta), -bond * math.cos(theta)
    hydrogens = [(rho * math.cos(math.radians(a)), rho * math.sin(math.radians(a)), z) for a in (0, 120, 240)]
    return ['N', 'H', 'H', 'H'], [(0.0, 0.0, 0.0)] + hydrogens


def _water_coords():
    """Helper: water coords"""
    bond, hoh = 0.9572, math.radians(104.5)
    return ['O', 'H', 'H'], [(0.0, 0.0, 0.0), (bond * math.sin(hoh / 2), bond * math.cos(hoh / 2), 0.0),
                             (-bond * math.sin(hoh / 2), bond * math.cos(hoh / 2), 0.0)]


def _allene_coords(stretch=1.0):
    """Helper: allene coords"""
    cc, ch, half = 1.31, 1.09, math.radians(59.2)
    coords, symbols = [(0.0, 0.0, 0.0), (0.0, 0.0, cc), (0.0, 0.0, -cc)], ['C', 'C', 'C']
    for sign, along_x in ((1, True), (-1, False)):
        for side in (1, -1):
            offset = side * ch * math.sin(half)
            coords.append((offset * stretch, 0.0, sign * (cc + ch * math.cos(half))) if along_x
                          else (0.0, offset, sign * (cc + ch * math.cos(half))))
            symbols.append('H')
    return symbols, coords


def _sf6_coords():
    """Helper: sf6 coords"""
    d = 1.56
    return ['S'] + ['F'] * 6, [(0.0, 0.0, 0.0), (d, 0, 0), (-d, 0, 0), (0, d, 0), (0, -d, 0), (0, 0, d), (0, 0, -d)]


def _methane_coords():
    """Helper: methane coords"""
    d = 0.629
    return ['C', 'H', 'H', 'H', 'H'], [(0.0, 0.0, 0.0), (d, d, d), (-d, -d, d), (-d, d, -d), (d, -d, -d)]


class TestRigidRotorKind(unittest.TestCase):
    """``statmech.rigid_rotor_kind`` from the exported point group alone."""

    def _kind(self, symbols, coords, point_group, isotopes=None):
        """Helper: kind"""
        spc = TestStatmechToDict()._make_spc(freqs=[100.0])
        spc.label = 'x'
        spc.final_xyz, spc.initial_xyz = _xyz_dict(symbols, coords, isotopes), None
        return _statmech_to_dict(spc, '/tmp/project', point_group=point_group)['rigid_rotor_kind']

    @staticmethod
    def _moments(symbols, coords):
        """Helper: the principal moments of inertia, ascending, of a geometry with its most common isotopes."""
        xyz = _xyz_dict(symbols, coords)
        masses = np.array(get_element_mass_from_xyz(xyz))
        positions = np.array(coords, dtype=float)
        positions -= np.average(positions, axis=0, weights=masses)
        tensor = np.eye(3) * np.dot(masses, np.sum(positions ** 2, axis=1)) \
            - np.einsum('i,ij,ik->jk', masses, positions, positions)
        return np.linalg.eigvalsh(tensor)

    def test_the_documented_examples(self):
        """Test benzene, methane, SF6, ammonia, water, carbon dioxide and allene by their point groups"""
        self.assertEqual(self._kind(*_benzene_coords(), 'D6h'), 'symmetric_top')
        self.assertEqual(self._kind(*_methane_coords(), 'Td'), 'spherical_top')
        self.assertEqual(self._kind(*_sf6_coords(), 'Oh'), 'spherical_top')
        self.assertEqual(self._kind(*_ammonia_coords(), 'C3v'), 'symmetric_top')
        self.assertEqual(self._kind(*_water_coords(), 'C2v'), 'asymmetric_top')
        self.assertEqual(self._kind(['O', 'C', 'O'], [(-1.16, 0, 0), (0, 0, 0), (1.16, 0, 0)], 'Dinfh'), 'linear')
        self.assertEqual(self._kind(*_allene_coords(), 'D2d'), 'symmetric_top')

    def test_the_mapping_table(self):
        """Test every row of the point group table, on a geometry that agrees with none of them"""
        table = {'Cinfv': 'linear', 'Dinfh': 'linear', 'C*v': 'linear', 'D*h': 'linear',
                 'T': 'spherical_top', 'Td': 'spherical_top', 'Th': 'spherical_top', 'O': 'spherical_top',
                 'Oh': 'spherical_top', 'I': 'spherical_top', 'Ih': 'spherical_top',
                 'C3': 'symmetric_top', 'C3v': 'symmetric_top', 'C3h': 'symmetric_top', 'C4v': 'symmetric_top',
                 'C5h': 'symmetric_top', 'C6': 'symmetric_top', 'D3': 'symmetric_top', 'D3h': 'symmetric_top',
                 'D3d': 'symmetric_top', 'D4h': 'symmetric_top', 'D6h': 'symmetric_top', 'D2d': 'symmetric_top',
                 'S4': 'symmetric_top', 'S6': 'symmetric_top', 'S8': 'symmetric_top',
                 'C1': 'asymmetric_top', 'Cs': 'asymmetric_top', 'Ci': 'asymmetric_top', 'S2': 'asymmetric_top',
                 'C2': 'asymmetric_top', 'C2v': 'asymmetric_top', 'C2h': 'asymmetric_top', 'D2': 'asymmetric_top',
                 'D2h': 'asymmetric_top'}
        symbols, coords = _water_coords()
        for group, kind in table.items():
            with self.subTest(group=group):
                self.assertEqual(self._kind(symbols, coords, group), kind)

    def test_the_symmetry_enforced_degeneracy_matches_the_principal_moments(self):
        """Test the group theory behind the table on molecules whose moments follow from their symmetry"""
        for build, group, expected in ((_methane_coords, 'Td', 'spherical'), (_sf6_coords, 'Oh', 'spherical'),
                                       (_ammonia_coords, 'C3v', 'symmetric'), (_benzene_coords, 'D6h', 'symmetric'),
                                       (_allene_coords, 'D2d', 'symmetric'), (_water_coords, 'C2v', 'asymmetric')):
            symbols, coords = build()
            first, second, third = self._moments(symbols, coords)
            equal = [math.isclose(first, second, rel_tol=1e-6), math.isclose(second, third, rel_tol=1e-6)]
            with self.subTest(group=group):
                if expected == 'spherical':
                    self.assertTrue(all(equal))
                elif expected == 'symmetric':
                    self.assertEqual(sum(equal), 1)
                else:
                    self.assertFalse(any(equal))
                self.assertEqual(self._kind(symbols, coords, group), f'{expected}_top')

    def test_allene_is_a_prolate_symmetric_top_with_an_s4_axis_and_no_proper_c3_axis(self):
        """Test that D2d, whose only proper axes are C2, still has two equal moments, through its S4 axis"""
        first, second, third = self._moments(*_allene_coords())
        self.assertLess(first, second)
        self.assertAlmostEqual(second, third, places=6)

    def test_the_geometry_plays_no_part(self):
        """Test that a distorted geometry has the kind of the point group it was exported with"""
        self.assertEqual(self._kind(*_benzene_coords(stretch=1.02), 'D6h'), 'symmetric_top')
        self.assertEqual(self._kind(*_benzene_coords(), 'C2v'), 'asymmetric_top')

    def test_a_missing_or_unrecognised_point_group_gives_no_kind(self):
        """Test that no point group, or a symbol outside the table, gives null"""
        for group in (None, 'nonsense', 'Kh', 'C1v', 'D1', 'S3', 'S5', 'C3d', 'D3v', 'Cinfh', 'Dinfv', 'C*h', 'D*v', ''):
            with self.subTest(group=group):
                self.assertIsNone(self._kind(*_methane_coords(), group))

    def test_an_atom_is_an_atom(self):
        """Test that a species with one atom is an atom whatever its point group"""
        spc = TestStatmechToDict()._make_spc(freqs=[100.0])
        spc.is_monoatomic.return_value = True
        self.assertEqual(_statmech_to_dict(spc, '/tmp/project')['rigid_rotor_kind'], 'atom')
        self.assertEqual(_statmech_to_dict(spc, '/tmp/project', point_group='Kh')['rigid_rotor_kind'], 'atom')

    def test_non_default_isotopes_give_no_kind(self):
        """Test that the point group of the unlabelled frame is not applied to an isotopically labelled species"""
        symbols, coords = _methane_coords()
        self.assertEqual(self._kind(symbols, coords, 'Td', isotopes=(12, 1, 1, 1, 1)), 'spherical_top')
        self.assertIsNone(self._kind(symbols, coords, 'Td', isotopes=(12, 2, 1, 1, 1)))
        self.assertIsNone(self._kind(['O', 'C', 'O'], [(-1.16, 0, 0), (0, 0, 0), (1.16, 0, 0)], 'Dinfh',
                                     isotopes=(18, 12, 16)))

    def test_isotopes_that_cannot_be_compared_are_not_default(self):
        """Test that hand-edited isotopes or symbols neither raise nor count as the default ones"""
        for xyz in ({'symbols': ['C'], 'isotopes': 12}, {'symbols': None, 'isotopes': [12]},
                    {'symbols': ['Xx'], 'isotopes': [1]}, {'symbols': ['C'], 'isotopes': [[12]]}):
            with self.subTest(xyz=xyz):
                self.assertFalse(_has_default_isotopes(xyz))
        self.assertTrue(_has_default_isotopes({'symbols': ['C', 'H'], 'isotopes': [12, 1]}))


class TestLatentExports(unittest.TestCase):
    """The T1 diagnostic, kinetics comment and TS validation, reversibility, isotopes, ESS routes and properties."""

    gaussian_opt_log = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
    gaussian_freq_log = os.path.join(ARC_TESTING_PATH, 'freq', 'iC3H7.out')
    polarizability_log = os.path.join(ARC_TESTING_PATH, 'restart', '2_restart_rate', 'calcs', 'Species',
                                      'NH2_freq.out')
    orca_log = os.path.join(ARC_TESTING_PATH, 'orca_example_opt.log')

    def _scratch(self) -> str:
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        return scratch

    def _species_dict(self, spc=None, paths=None, converged=True, project_directory='/abs', sp_method=None) -> dict:
        spc = spc or TestSpcToDict._make_spc_mock(self)
        output_dict = {'CH4': {'convergence': converged, 'paths': paths or dict(), 'job_types': {'opt': True}}}
        if sp_method is not None:
            output_dict['CH4']['levels'] = {'sp': {'method': sp_method, 'basis': 'cc-pvtz'}}
        return _spc_to_dict(spc, output_dict, project_directory)

    def test_the_t1_diagnostic_is_parsed_from_the_exported_sp_log_whatever_the_method_is_called(self):
        """Test that sp_t1_diagnostic is the T1 the exported sp log prints, with no method name matched."""
        molpro = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        orca = os.path.join(ARC_TESTING_PATH, 'trsh', 'orca', 'orca_successful_sp.log')
        for log, expected in ((molpro, 0.01583694), (orca, 0.026203959)):
            for method in ('ccsd(t)', 'mp2', 'wb97xd', None):
                with self.subTest(log=os.path.basename(log), method=method):
                    result = self._species_dict(paths={'sp': log}, sp_method=method)
                    self.assertEqual(result['sp_t1_diagnostic'], expected)

    def test_the_t1_diagnostic_is_null_when_the_log_prints_none_or_cannot_be_parsed(self):
        """Test null for a log without T1, no sp log, a missing log, a species that did not converge, and a parser
        that raises or returns something that is not a finite number."""
        gaussian = self.gaussian_opt_log
        self.assertIsNone(self._species_dict(paths={'sp': gaussian})['sp_t1_diagnostic'])
        self.assertIsNone(self._species_dict()['sp_t1_diagnostic'])
        self.assertIsNone(self._species_dict(paths={'sp': '/nonexistent/sp.out'})['sp_t1_diagnostic'])
        orca = os.path.join(ARC_TESTING_PATH, 'trsh', 'orca', 'orca_successful_sp.log')
        self.assertIsNone(self._species_dict(paths={'sp': orca}, converged=False)['sp_t1_diagnostic'])
        for value in (None, float('nan'), float('inf'), True, '0.01', MagicMock()):
            with self.subTest(parsed=value), patch('arc.output.parse_t1', return_value=value):
                self.assertIsNone(_get_t1_diagnostic(orca, '/abs'))
        with patch('arc.output.parse_t1', side_effect=ValueError('unreadable')):
            self.assertIsNone(_get_t1_diagnostic(orca, '/abs'))

    def test_a_relative_sp_log_resolves_against_the_project_directory(self):
        """Test that a log path relative to the project directory is parsed"""
        project_directory = self._scratch()
        shutil.copy(os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out'), project_directory)
        self.assertEqual(_get_t1_diagnostic('CH2O_freq_molpro.out', project_directory), 0.01583694)

    def _molpro_spc(self, log: str):
        """A species mock whose electronic energy is the one ARC's Molpro parser takes from ``log``."""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.e_elect = MolproParser(log_file_path=log).parse_e_elect()
        return spc

    def test_the_sp_energy_method_is_the_energy_the_molpro_parser_took(self):
        """Test that sp_energy_method_taken names the energy ARC's Molpro parser took from the exported sp log"""
        for name, expected in (('hydrazine_MRCI+Q_molpro_2022.out', 'mrci+q'),
                               ('hydrazine_MRCI_molpro_2015.out', 'mrci'),
                               ('ethylene_CCSD(T)-F12b_molpro.out', 'ccsd(t)-f12b'),
                               ('ethylene_CCSD(T)-F12a_molpro.out', 'ccsd(t)-f12a'),
                               ('mehylamine_CCSD(T).out', 'ccsd(t)-f12a'),
                               ('CH3_UCCSD(T)-F12_molpro_2026.out', 'ccsd(t)-f12a'),
                               ('hydrazine_MRCI+Q_molpro_2015.out', 'mrci+q')):
            with self.subTest(log=name):
                log = os.path.join(ARC_TESTING_PATH, 'sp', name)
                spc = self._molpro_spc(log)
                result = self._species_dict(spc, paths={'sp': log})
                self.assertEqual(result['sp_energy_method_taken'], expected)
                self.assertAlmostEqual(result['sp_energy_hartree'], spc.e_elect / E_h_kJmol, places=12)

    def test_the_sp_energy_method_pairs_with_the_opt_log_when_no_sp_log_is_recorded(self):
        """Test that the optimization log is read when the energy was read from it, and the sp log otherwise"""
        mrci_q = os.path.join(ARC_TESTING_PATH, 'sp', 'hydrazine_MRCI+Q_molpro_2022.out')
        mrci = os.path.join(ARC_TESTING_PATH, 'sp', 'hydrazine_MRCI_molpro_2015.out')
        spc = self._molpro_spc(mrci_q)
        self.assertEqual(self._species_dict(spc, paths={'geo': mrci_q})['sp_energy_method_taken'], 'mrci+q')
        self.assertIsNone(self._species_dict(spc, paths={'geo': mrci_q, 'sp': mrci})['sp_energy_method_taken'])

    def test_the_sp_energy_method_is_null_unless_the_parser_took_the_exported_energy(self):
        """Test null for an energy that is not the one the parser takes from the log, a Gaussian log, a closing
        energy line of a CCSD method other than CCSD(T)-F12, no or a missing log, an unconverged species, no energy,
        and a parser that raises."""
        mrci_q = os.path.join(ARC_TESTING_PATH, 'sp', 'hydrazine_MRCI+Q_molpro_2022.out')
        spc = self._molpro_spc(mrci_q)
        spc.e_elect += 1.0
        self.assertIsNone(self._species_dict(spc, paths={'sp': mrci_q})['sp_energy_method_taken'])
        spc = self._molpro_spc(mrci_q)
        self.assertIsNone(self._species_dict(spc, paths={'sp': mrci_q}, converged=False)['sp_energy_method_taken'])
        self.assertIsNone(self._species_dict(spc)['sp_energy_method_taken'])
        self.assertIsNone(self._species_dict(spc, paths={'sp': '/nonexistent/sp.out'})['sp_energy_method_taken'])
        spc.e_elect = None
        result = self._species_dict(spc, paths={'sp': mrci_q})
        self.assertIsNone(result['sp_energy_hartree'])
        self.assertIsNone(result['sp_energy_method_taken'])
        no_method = os.path.join(ARC_TESTING_PATH, 'freq', 'CH2O_freq_molpro.out')
        spc = self._molpro_spc(no_method)
        self.assertIsNotNone(spc.e_elect)
        self.assertIsNone(self._species_dict(spc, paths={'sp': no_method})['sp_energy_method_taken'])
        gaussian = self.gaussian_opt_log
        spc = TestSpcToDict._make_spc_mock(self)
        spc.e_elect = parse_e_elect(gaussian)
        self.assertIsNotNone(spc.e_elect)
        self.assertIsNone(self._species_dict(spc, paths={'sp': gaussian})['sp_energy_method_taken'])
        energy = MolproParser(log_file_path=mrci_q).parse_e_elect()
        with patch.object(MolproParser, 'parse_e_elect_and_method', side_effect=ValueError('unreadable')):
            self.assertIsNone(_get_sp_energy_method_taken({'sp': mrci_q}, '/abs', energy))

    def test_only_a_molpro_log_is_read_for_the_sp_energy_method(self):
        """Test that the Molpro parser is never run on a log of another ESS, even when it would state a method"""
        gaussian = self.gaussian_opt_log
        energy = parse_e_elect(gaussian)
        with patch.object(MolproParser, 'parse_e_elect_and_method', return_value=(energy, 'mrci')) as parsed:
            self.assertIsNone(_get_sp_energy_method_taken({'sp': gaussian}, '/abs', energy))
            parsed.assert_not_called()
            mrci_q = os.path.join(ARC_TESTING_PATH, 'sp', 'hydrazine_MRCI+Q_molpro_2022.out')
            self.assertEqual(_get_sp_energy_method_taken({'sp': mrci_q}, '/abs', energy), 'mrci')
            parsed.assert_called_once()

    def test_the_sp_energy_method_is_stated_within_a_relative_tolerance_of_1e_9(self):
        """Test that an exported energy within a relative 1e-9 of the parsed one states the method, and one 2e-9
        away does not"""
        mrci_q = os.path.join(ARC_TESTING_PATH, 'sp', 'hydrazine_MRCI+Q_molpro_2022.out')
        energy = MolproParser(log_file_path=mrci_q).parse_e_elect()
        for relative in (5e-10, -5e-10):
            with self.subTest(relative=relative):
                self.assertEqual(_get_sp_energy_method_taken({'sp': mrci_q}, '/abs', energy * (1 + relative)),
                                 'mrci+q')
        for relative in (2e-9, -2e-9):
            with self.subTest(relative=relative):
                self.assertIsNone(_get_sp_energy_method_taken({'sp': mrci_q}, '/abs', energy * (1 + relative)))

    def test_a_relative_sp_log_states_its_energy_method(self):
        """Test that a log path relative to the project directory is read"""
        project_directory = self._scratch()
        shutil.copy(os.path.join(ARC_TESTING_PATH, 'sp', 'hydrazine_MRCI+Q_molpro_2022.out'), project_directory)
        energy = MolproParser(log_file_path=os.path.join(project_directory, 'hydrazine_MRCI+Q_molpro_2022.out')) \
            .parse_e_elect()
        self.assertEqual(_get_sp_energy_method_taken({'sp': 'hydrazine_MRCI+Q_molpro_2022.out'}, project_directory,
                                                     energy), 'mrci+q')

    def test_the_reverse_rate_flag_of_the_arkane_run_reaches_the_kinetics_record(self):
        """Test that reverse_rate_computed is exported as the kinetics dict states it, and null when it does not"""
        rxn = MagicMock()
        rxn.get_reactants_and_products.return_value = ([], [])
        rxn.label = 'A <=> B'
        rxn.reactants, rxn.products, rxn.family, rxn.multiplicity, rxn.ts_label = ['A'], ['B'], None, 1, 'TS0'
        for value in (True, False, None):
            with self.subTest(value=value):
                rxn.kinetics = {'A': (1.0, 's^-1'), 'n': 0.0, 'Ea': (1.0, 'kJ/mol'), 'reverse_rate_computed': value}
                self.assertIs(_rxn_to_dict(rxn)['kinetics']['reverse_rate_computed'], value)
        rxn.kinetics = {'A': (1.0, 's^-1')}
        self.assertIsNone(_rxn_to_dict(rxn)['kinetics']['reverse_rate_computed'])

    def test_kinetics_comment_and_ts_validation_are_exported_or_null(self):
        """Test that the comment and the TS-validation marker of the kinetics dict reach the reaction record."""
        rxn = MagicMock()
        rxn.get_reactants_and_products.return_value = ([], [])
        rxn.label = 'A <=> B'
        rxn.reactants, rxn.products, rxn.family, rxn.multiplicity, rxn.ts_label = ['A'], ['B'], None, 1, 'TS0'
        rxn.kinetics = {'A': (1.0, 's^-1'), 'n': 0.0, 'Ea': (1.0, 'kJ/mol'),
                        'comment': 'Fitted to 50 data points\nIRC failed', 'ts_validation': 'IRC failed'}
        kinetics = _rxn_to_dict(rxn)['kinetics']
        self.assertEqual(kinetics['comment'], 'Fitted to 50 data points\nIRC failed')
        self.assertEqual(kinetics['ts_validation'], 'IRC failed')
        rxn.kinetics = {'A': (1.0, 's^-1'), 'comment': '', 'ts_validation': 5}
        kinetics = _rxn_to_dict(rxn)['kinetics']
        self.assertIsNone(kinetics['comment'])
        self.assertIsNone(kinetics['ts_validation'])
        rxn.kinetics = {'A': (1.0, 's^-1')}
        kinetics = _rxn_to_dict(rxn)['kinetics']
        self.assertIsNone(kinetics['comment'])
        self.assertIsNone(kinetics['ts_validation'])

    def test_str_or_none_keeps_a_non_empty_string_only(self):
        """Test the single string helper: a blank string, a non-string and None are all unknown"""
        self.assertEqual(_str_or_none('Fitted'), 'Fitted')
        for value in ('', '   ', 5, None, ['a'], MagicMock()):
            with self.subTest(value=value):
                self.assertIsNone(_str_or_none(value))

    def test_a_blank_conformer_force_field_is_unknown(self):
        """Test that a conformer energy source naming a blank force field states no force field"""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.conformers = [spc.final_xyz]
        spc.conformer_energies = [0.0]
        spc.conformer_energy_sources = [{'kind': 'force_field_kcal_mol', 'level': None, 'force_field': ' '}]
        self.assertIsNone(self._species_dict(spc)['conformer_force_field'])
        spc.conformer_energy_sources = [{'kind': 'force_field_kcal_mol', 'level': None, 'force_field': 'MMFF94s'}]
        self.assertEqual(self._species_dict(spc)['conformer_force_field'], 'MMFF94s')

    def test_reversible_follows_the_reaction_arrow(self):
        """Test that '<=>' is reversible, '=>' is not, any other arrow states nothing, and ARC reactions use '<=>'."""
        rxn = ARCReaction(label='CH4 + OH <=> CH3 + H2O')
        self.assertEqual(rxn.arrow.strip(), '<=>')
        self.assertIs(_rxn_to_dict(rxn)['reversible'], True)
        for arrow, expected in ((' <=> ', True), ('=>', False), (' => ', False), ('->', None), (None, None),
                                (MagicMock(), None)):
            with self.subTest(arrow=arrow):
                self.assertIs(_get_reversible(SimpleNamespace(arrow=arrow)), expected)

    def _stated_log(self, name='output.out', atoms=((6, '13.00335'), (1, '2.01410'), (1, '1.00783'),
                                                    (1, '1.00783'), (1, '1.00783'))) -> str:
        """Write a Gaussian-identified log stating the given ``(Z, mass text)`` per atom and return its path."""
        scratch = self._scratch()
        log = os.path.join(scratch, name)
        with open(log, 'w') as handle:
            handle.write(' Entering Gaussian System, Link 0=g16\n')
            for i, (atomic_number, mass) in enumerate(atoms, start=1):
                handle.write(f' Atom {i:5d} has atomic number {atomic_number:2d} and mass {mass}\n')
        return log

    def test_xyz_isotopes_come_only_from_the_log_of_the_exported_geometry(self):
        """Test that the isotopes ARC's own xyz dict carries are never exported, only those the opt log states."""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.final_xyz = dict(spc.final_xyz, isotopes=(12, 1, 1, 1, 1))
        spc.initial_xyz = dict(spc.final_xyz, isotopes=(12, 1, 1, 1, 1))
        self.assertIsNone(self._species_dict(spc)['xyz_isotopes'])
        self.assertIsNone(self._species_dict(spc, paths={'geo': self.gaussian_opt_log})['xyz_isotopes'])
        self.assertEqual(self._species_dict(spc, paths={'geo': self._stated_log()})['xyz_isotopes'],
                         [13, 2, 1, 1, 1])

    def test_xyz_isotopes_of_a_composite_run_come_from_the_composite_log(self):
        """Test that the composite log states the masses when there is no separate opt log"""
        spc = TestSpcToDict._make_spc_mock(self)
        result = self._species_dict(spc, paths={'composite': self._stated_log()})
        self.assertEqual(result['xyz_isotopes'], [13, 2, 1, 1, 1])

    def test_xyz_isotopes_are_null_when_the_exported_geometry_is_not_the_final_one(self):
        """Test that a species exported with its initial geometry states no isotopes, even beside a log that does"""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.initial_xyz, spc.final_xyz = spc.final_xyz, None
        self.assertIsNone(self._species_dict(spc, paths={'geo': self._stated_log()})['xyz_isotopes'])

    def test_a_log_that_states_masses_for_other_atoms_states_nothing(self):
        """Test that a log whose atomic numbers are not those of the exported geometry gives null"""
        spc = TestSpcToDict._make_spc_mock(self)
        log = self._stated_log(atoms=((8, '15.99491'), (1, '1.00783'), (1, '1.00783'), (1, '1.00783'),
                                      (1, '1.00783')))
        self.assertIsNone(self._species_dict(spc, paths={'geo': log})['xyz_isotopes'])

    def _write_deck(self, log: str, xyz: dict) -> None:
        """Write the Gaussian input file of the job behind a log."""
        with open(os.path.join(os.path.dirname(log), 'input.gjf'), 'w') as handle:
            handle.write(f'#P opt hf/sto-3g\n\nCH4\n\n0 1\n{xyz_to_str(xyz)}\n\n')

    def test_the_isotopes_of_the_opt_input_come_only_from_the_log_of_the_job_that_read_it(self):
        """Test opt_input_xyz_isotopes: null unless the opt log states the masses, never ARC's xyz dict"""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.initial_xyz = dict(spc.final_xyz, isotopes=(12, 2, 2, 1, 1))
        result = self._species_dict(spc)
        self.assertIsNone(result['opt_input_xyz_isotopes'])
        self.assertIsNone(result['coarse_opt_input_xyz_isotopes'])
        log = self._stated_log()
        with patch('arc.output.parse_geometry', return_value=spc.final_xyz):
            result = self._species_dict(spc, paths={'geo': log})
            self.assertIsNone(result['opt_input_xyz'])
            self.assertIsNone(result['opt_input_xyz_isotopes'])
            self._write_deck(log, spc.final_xyz)
            result = self._species_dict(spc, paths={'geo': log})
        self.assertEqual(result['opt_input_xyz_isotopes'], [13, 2, 1, 1, 1])
        self.assertIsNone(result['coarse_opt_input_xyz_isotopes'])

    def test_conformer_isotopes_come_from_each_conformers_own_log(self):
        """Test that each entry is what that conformer's log states, null for a missing, unrecorded or silent log."""
        spc = TestSpcToDict._make_spc_mock(self)
        stating = self._stated_log()
        silent = self.gaussian_opt_log
        spc.conformers = [dict(spc.final_xyz, isotopes=(12, 1, 1, 1, 1)), spc.final_xyz, spc.final_xyz,
                          spc.final_xyz, 'C 0.0 0.0 0.0']
        spc.conformer_energies = [0.0, 1.0, 2.0, 3.0, 4.0]
        spc.conformer_logs = [stating, silent, None, '/nonexistent.out']
        result = self._species_dict(spc)
        self.assertEqual(result['conformers_isotopes'], [[13, 2, 1, 1, 1], None, None, None, None])
        self.assertEqual(len(result['conformers_isotopes']), len(result['conformers']))

    def test_conformer_isotopes_without_recorded_logs_are_null_entries(self):
        """Test a species with no conformer_logs attribute: one null per conformer, the key still present"""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.conformers = [dict(spc.final_xyz, isotopes=(13, 2, 1, 1, 1))] * 2
        spc.conformer_energies = [0.0, 1.0]
        if hasattr(spc, 'conformer_logs'):
            del spc.conformer_logs
        self.assertEqual(self._species_dict(spc)['conformers_isotopes'], [None, None])

    def test_a_record_without_conformers_has_no_conformer_isotopes_key(self):
        """Test that no conformers means no key"""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.conformers = []
        self.assertNotIn('conformers_isotopes', self._species_dict(spc))

    def test_each_conformer_states_the_program_of_its_own_optimization_log(self):
        """Test that the program and banner come from each conformer's log, null where there is none"""
        spc = TestSpcToDict._make_spc_mock(self)
        gaussian = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
        orca = os.path.join(ARC_TESTING_PATH, 'freq', 'orca_neg_freq_ts.out')
        missing = os.path.join(ARC_TESTING_PATH, 'no_such_conformer_log.out')
        xyz = spc.final_xyz
        spc.conformers = [xyz, xyz, xyz, xyz, xyz]
        spc.conformer_energies = [0.0, 1.0, 2.0, 3.0, 4.0]
        spc.conformer_logs = [gaussian, orca, None, missing]
        result = self._species_dict(spc)
        self.assertEqual(result['conformer_ess_software'], ['gaussian', 'orca', None, None, None])
        self.assertEqual(result['conformer_ess_version'],
                         ['Gaussian 09, Revision D.01', 'ORCA 5.0.4', None, None, None])
        self.assertEqual(result['conformer_ess_native_log'], [None] * 5)
        self.assertEqual(len(result['conformer_ess_software']), len(result['conformers']))

    def test_each_conformer_states_the_arc_that_ran_its_jobs(self):
        """Test that the ARC releases recorded at parsing are exported, and not the one now in the job's folder"""
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, ignore_errors=True)
        releases = [{'arc_version': '1.1.0', 'arc_git_commit': commit * 40} for commit in 'ab']
        later_release = {'arc_version': '1.1.0', 'arc_git_commit': 'c' * 40}
        logs = list()
        for name in ('recorded', 'unrecorded'):
            save_yaml_file(os.path.join(project_directory, name, 'arc_release.yml'), later_release)
            logs.append(shutil.copy(os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out'),
                                    os.path.join(project_directory, name, 'output.out')))
        spc = TestSpcToDict._make_spc_mock(self)
        spc.conformers = [spc.final_xyz] * 4
        spc.conformer_energies = [0.0, 1.0, None, 3.0]
        spc.conformer_logs = logs
        spc.conformer_arc_releases = [releases[0], None]
        source = {'kind': 'electronic_kj_mol', 'level': None}
        spc.conformer_energy_sources = [{**source, 'arc_release': releases[1]}, source,
                                        {**source, 'arc_release': releases[1]}, None]
        result = self._species_dict(spc, project_directory=project_directory)
        self.assertEqual(result['conformer_arc_releases'], [releases[0], None, None, None])
        self.assertEqual(result['conformer_energy_arc_releases'], [releases[1], None, None, None])
        spc.conformers = list()
        result = self._species_dict(spc, project_directory=project_directory)
        self.assertNotIn('conformer_arc_releases', result)
        self.assertNotIn('conformer_energy_arc_releases', result)

    def test_a_relative_conformer_log_resolves_against_the_project_directory(self):
        """Test that a log path relative to the project directory is read"""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.conformers = [spc.final_xyz]
        spc.conformer_energies = [0.0]
        spc.conformer_logs = [os.path.join('opt', 'iC3H7.out')]
        project_directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project_directory, True)
        os.makedirs(os.path.join(project_directory, 'opt'))
        shutil.copy(os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out'), os.path.join(project_directory, 'opt'))
        result = self._species_dict(spc, project_directory=project_directory)
        self.assertEqual(result['conformer_ess_software'], ['gaussian'])

    def test_conformers_without_recorded_logs_state_null_programs(self):
        """Test a species that has no conformer_logs attribute (an older object) and force-field conformers"""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.conformers = [spc.final_xyz, spc.final_xyz]
        spc.conformer_energies = [0.0, 1.0]
        if hasattr(spc, 'conformer_logs'):
            del spc.conformer_logs
        result = self._species_dict(spc)
        self.assertEqual(result['conformer_ess_software'], [None, None])
        self.assertEqual(result['conformer_ess_version'], [None, None])
        spc.conformer_logs = [None, None]
        self.assertEqual(self._species_dict(spc)['conformer_ess_software'], [None, None])

    def test_a_record_without_conformers_has_neither_conformer_program_key(self):
        """Test that the three keys are omitted with the conformers"""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.conformers = []
        result = self._species_dict(spc)
        self.assertNotIn('conformer_ess_software', result)
        self.assertNotIn('conformer_ess_version', result)
        self.assertNotIn('conformer_ess_native_log', result)

    def test_a_coarse_stage_states_the_isotopes_its_log_and_the_fine_log_state(self):
        """Test the coarse input and output isotopes from the coarse log, and the fine input from the fine log."""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.initial_xyz = dict(spc.final_xyz, isotopes=(12, 2, 1, 1, 1))
        coarse = self._stated_log('coarse.out')
        fine = self._stated_log('fine.out', atoms=((6, '12.00000'), (1, '1.00783'), (1, '1.00783'), (1, '2.01410'),
                                                   (1, '1.00783')))
        for log in (coarse, fine):
            self._write_deck(log, spc.final_xyz)
        with patch('arc.output.parse_geometry', return_value=spc.final_xyz):
            result = self._species_dict(spc, paths={'geo_coarse': coarse, 'geo': fine})
        self.assertEqual(result['coarse_opt_input_xyz_isotopes'], [13, 2, 1, 1, 1])
        self.assertEqual(result['coarse_opt_output_xyz_isotopes'], [13, 2, 1, 1, 1])
        self.assertEqual(result['opt_input_xyz_isotopes'], [12, 1, 1, 2, 1])
        self.assertEqual(result['xyz_isotopes'], [12, 1, 1, 2, 1])

    def test_a_coarse_log_that_states_no_masses_leaves_every_isotope_list_null(self):
        """Test that symbol-derived isotopes of a parsed geometry are never exported."""
        spc = TestSpcToDict._make_spc_mock(self)
        spc.initial_xyz = dict(spc.final_xyz, isotopes=(12, 2, 1, 1, 1))
        parsed = {'symbols': ('C', 'H'), 'isotopes': (12, 1), 'coords': ((0.0, 0.0, 0.0), (0.0, 0.0, 1.1))}
        for log in (self.gaussian_opt_log, self.orca_log):
            with self.subTest(log=log), patch('arc.output.parse_geometry', return_value=parsed):
                result = self._species_dict(spc, paths={'geo_coarse': log})
                self.assertIsNotNone(result['coarse_opt_output_xyz'])
                self.assertIsNone(result['coarse_opt_input_xyz_isotopes'])
                self.assertIsNone(result['coarse_opt_output_xyz_isotopes'])
                self.assertIsNone(result['opt_input_xyz_isotopes'])
                self.assertIsNone(result['xyz_isotopes'])

    def _mass_log(self, blocks) -> str:
        """Write a Gaussian-identified log holding the given blocks of ``(Z, mass text)`` lines and return its path."""
        scratch = self._scratch()
        log = os.path.join(scratch, 'output.out')
        with open(log, 'w') as handle:
            handle.write(' Entering Gaussian System, Link 0=g16\n')
            for block in blocks:
                for i, (atomic_number, mass) in enumerate(block, start=1):
                    handle.write(f' Atom {i:5d} has atomic number {atomic_number:2d} and mass {mass}\n')
        return log

    def test_the_isotopes_a_gaussian_log_states_are_read_from_its_mass_lines(self):
        """Test the isotopes of the mass lines, and null for other logs or atom lists."""
        symbols = ('C', 'C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'H')
        self.assertEqual(_get_log_stated_isotopes(self.gaussian_freq_log, symbols),
                         [12, 12, 12, 1, 1, 1, 1, 1, 1, 1])
        self.assertIsNone(_get_log_stated_isotopes(self.gaussian_freq_log, symbols + ('H',)))
        self.assertIsNone(_get_log_stated_isotopes(self.gaussian_freq_log, ()))
        self.assertIsNone(_get_log_stated_isotopes(self.gaussian_opt_log, symbols))
        self.assertIsNone(_get_log_stated_isotopes(self.orca_log, symbols))
        self.assertIsNone(_get_log_stated_isotopes('/nonexistent.log', symbols))
        self.assertIsNone(_get_log_stated_isotopes(None, symbols))

    def test_the_isotopes_are_those_of_the_last_block_of_mass_lines(self):
        """Test that a log with two blocks states the last one (a readiso deuterium block)."""
        log = self._mass_log([[(6, '12.00000'), (1, '1.00783')], [(6, '12.00000'), (1, '2.01410')]])
        self.assertEqual(_get_log_stated_isotopes(log, ('C', 'H')), [12, 2])
        self.assertIsNone(_get_log_stated_isotopes(log, ('C', 'H', 'H')))

    def test_a_mass_block_that_does_not_match_the_symbols_states_nothing(self):
        """Test that a mismatched atomic number, a malformed mass and a ragged block give null and never raise."""
        log = self._mass_log([[(6, '12.00000'), (1, '1.00783')]])
        self.assertIsNone(_get_log_stated_isotopes(log, ('C', 'O')))
        self.assertIsNone(_get_log_stated_isotopes(log, ('H', 'C')))
        self.assertIsNone(_get_log_stated_isotopes(self._mass_log([[(6, '12.00000'), (1, '1.0.0')]]), ('C', 'H')))
        self.assertIsNone(_get_log_stated_isotopes(self._mass_log([[(6, '12.00000'), (1, '*****')]]), ('C', 'H')))
        self.assertIsNone(_get_log_stated_isotopes(self._mass_log([[(6, '12.00000'), (1, '1.00783')]]),
                                                   ('C', 'Xx')))

    def test_a_gaussian_route_is_read_from_the_log_in_preference_to_the_deck(self):
        """Test that the route is the log's echoed line, and the deck's only when the log holds none."""
        scratch = self._scratch()
        calc_dir = os.path.join(scratch, 'calcs', 'CH4', 'opt')
        os.makedirs(calc_dir)
        log = os.path.join(calc_dir, 'output.out')
        shutil.copyfile(self.gaussian_opt_log, log)
        expected = '#P opt=(calcfc) guess=mix uhf/3-21g IOp(2/9=2000) scf=xqc'
        self.assertEqual(_get_ess_route(log, scratch), expected)
        with open(os.path.join(calc_dir, 'input.gjf'), 'w') as handle:
            handle.write('%chk=check.chk\n#P wb97xd/def2svp opt=(tight) scf=xqc\n\nCH4\n\n0 1\nC 0.0 0.0 0.0\n')
        self.assertEqual(_get_ess_route(log, scratch), expected)
        self.assertEqual(_get_ess_route(os.path.relpath(log, scratch), scratch), expected)
        with open(log, 'w') as handle:
            handle.write(' Entering Gaussian System, Link 0=g16\n')
        self.assertEqual(_get_ess_route(log, scratch), '#P wb97xd/def2svp opt=(tight) scf=xqc')

    def test_a_gaussian_deck_route_continuation_is_joined_by_a_space(self):
        """Test that the lines of a deck route are stripped and joined by one space, unlike a log's wrapped route."""
        scratch = self._scratch()
        deck = os.path.join(scratch, 'input.gjf')
        with open(deck, 'w') as handle:
            handle.write('%chk=check.chk\n#P opt\nfreq\n\nCH4\n\n0 1\nC 0.0 0.0 0.0\n')
        self.assertEqual(_gaussian_route_text(deck), '#P opt freq')

    def test_every_route_of_a_composite_log_is_read_in_order(self):
        """Test that a CBS-QB3 log yields the route of each Link1 step, in order, rejoined as the first one is."""
        log = os.path.join(ARC_TESTING_PATH, 'composite', 'SO2OO_CBS-QB3.log')
        routes = _gaussian_route_texts(log)
        self.assertEqual(routes, ['#CBS-QB3 opt freq',
                                  '#N Geom=AllCheck Guess=Read SCRF=Check B3LYP/CBSB7 Freq',
                                  "#N Geom=AllCheck Guess=Read SCRF=Check CCSD(T)/6-31+G(d')",
                                  '#N Geom=AllCheck Guess=Read SCRF=Check MP4SDQ/CBSB4',
                                  '#N Geom=AllCheck Guess=Read SCRF=Check MP2/CBSB3 CBSExtrap=(NMin=10,MinPop)'])
        self.assertEqual(_gaussian_route_texts(log, first_only=True), routes[:1])
        self.assertEqual(_gaussian_route_text(log), routes[0])

    def test_a_route_wrapped_out_of_an_archive_block_is_not_a_step(self):
        """Test that the archive's wrapped '#P' lines of a CBS-QB3 log are not read as step routes."""
        log = os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2102.out')
        routes = _gaussian_route_texts(log)
        self.assertEqual(len(routes), 5)
        self.assertTrue(routes[0].startswith('#P opt=(ts, calcfc, noeigentest, maxcycles=100, tight, maxstep=5) '
                                             'guess=read cbs-qb3 '))
        self.assertEqual(routes[4], '#P Geom=AllCheck Guess=TCheck SCRF=Check Test MP2/CBSB3 '
                                    'CBSExtrap=(NMin=10,MinPop)')
        self.assertEqual(sum('\\' in route for route in routes), 0)

    def test_a_deck_with_a_blank_line_ended_route_is_read_as_before(self):
        """Test that the deck rules are unchanged: first route only unless a later one follows a rule of dashes."""
        scratch = self._scratch()
        deck = os.path.join(scratch, 'input.gjf')
        with open(deck, 'w') as handle:
            handle.write('%chk=a.chk\n#P opt\nfreq\n\nCH4\n\n0 1\nC 0.0 0.0 0.0\n\n--Link1--\n#P sp\n\nCH4\n')
        self.assertEqual(_gaussian_route_texts(deck), ['#P opt freq'])
        self.assertEqual(_gaussian_route_texts(os.path.join(scratch, 'missing.gjf')), [])

    def test_the_composite_record_states_every_step_route_and_keeps_the_first_as_composite_route(self):
        """Test composite_step_routes beside an unchanged composite_route, and null when nothing is echoed."""
        log = os.path.join(ARC_TESTING_PATH, 'composite', 'TS0_composite_2102.out')
        result = self._species_dict(paths={'composite': log})
        self.assertEqual(len(result['composite_step_routes']), 5)
        self.assertEqual(result['composite_route'], result['composite_step_routes'][0])
        self.assertEqual(result['composite_route'], _get_ess_route(log, '/abs'))
        unconverged = self._species_dict(paths={'composite': log}, converged=False)
        self.assertIsNone(unconverged['composite_step_routes'])
        self.assertIsNone(self._species_dict(paths={'composite': '/nonexistent.log'})['composite_step_routes'])
        self.assertIsNone(self._species_dict()['composite_step_routes'])

    def test_no_step_routes_are_stated_without_a_gaussian_log_that_echoes_one(self):
        """Test that an Orca log, an empty log, no log and an input deck beside the log give null."""
        scratch = self._scratch()
        empty = os.path.join(scratch, 'empty.log')
        open(empty, 'w').close()
        banner_only = os.path.join(scratch, 'banner.log')
        with open(banner_only, 'w') as handle:
            handle.write(' Entering Gaussian System, Link 0=g16\n')
        with open(os.path.join(scratch, 'input.gjf'), 'w') as handle:
            handle.write('#P opt\n\nCH4\n')
        for log in (None, '', '/nonexistent.log', empty, banner_only, self.orca_log):
            with self.subTest(log=log):
                self.assertIsNone(_get_composite_step_routes(log, scratch))
        with patch('arc.output._gaussian_route_texts', side_effect=RuntimeError('boom')):
            self.assertIsNone(_get_composite_step_routes(self.gaussian_opt_log, scratch))

    def test_an_orca_route_is_the_lowercase_keyword_line(self):
        """Test that an Orca job states its keyword lines as the input gave them, lowercased and without the '!'."""
        self.assertEqual(_get_ess_route(self.orca_log, '/dummy'), 'rks b3lyp/g sv(p) tightscf opt')

    def test_an_orca_route_drops_a_comment_and_keeps_keyword_lines_only(self):
        """Test that text from '#' onward on a '!' line is dropped and '%' blocks are not part of the route."""
        scratch = self._scratch()
        deck = os.path.join(scratch, 'input.in')
        with open(deck, 'w') as handle:
            handle.write('! B3LYP def2-SVP Opt # a comment\n%pal nprocs 4 end\n! TightSCF\n* xyz 0 1\n')
        self.assertEqual(_orca_route_text(deck), 'b3lyp def2-svp opt tightscf')
        with open(deck, 'w') as handle:
            handle.write('! B3LYP #c# def2-SVP\n')
        self.assertEqual(_orca_route_text(deck), 'b3lyp def2-svp')

    def test_no_route_is_stated_for_another_program_or_a_missing_log(self):
        """Test that nothing is reconstructed: other programs, missing and empty logs give null, never raising."""
        scratch = self._scratch()
        empty = os.path.join(scratch, 'empty.log')
        open(empty, 'w').close()
        molpro = os.path.join(ARC_TESTING_PATH, 'sp', 'mehylamine_CCSD(T).out')
        for log in (None, '', '/nonexistent.log', empty, molpro):
            with self.subTest(log=log):
                self.assertIsNone(_get_ess_route(log, scratch))
        with patch('arc.output._gaussian_route_text', side_effect=RuntimeError('boom')):
            self.assertIsNone(_get_ess_route(self.gaussian_opt_log, scratch))

    def test_the_species_record_carries_the_route_of_each_job(self):
        """Test the route keys of a species record: per job, from its own log, and null when unconverged."""
        paths = {'geo': self.gaussian_opt_log, 'freq': self.gaussian_freq_log, 'sp': self.orca_log,
                 'composite': '/nonexistent.log'}
        result = self._species_dict(paths=paths)
        self.assertEqual(result['opt_route'], '#P opt=(calcfc) guess=mix uhf/3-21g IOp(2/9=2000) scf=xqc')
        self.assertIn(' freq ', result['freq_route'])
        self.assertEqual(result['sp_route'], 'rks b3lyp/g sv(p) tightscf opt')
        self.assertIsNone(result['composite_route'])
        unconverged = self._species_dict(paths=paths, converged=False)
        for key in ('opt_route', 'freq_route', 'sp_route', 'composite_route', 'composite_step_routes'):
            self.assertIsNone(unconverged[key], key)

    def test_the_ts_record_carries_the_route_of_each_irc_job(self):
        """Test that irc_log_routes is index-aligned with irc_logs, null for a log without a route."""
        ts_spc = TestSpcToDict._make_spc_mock(self, label='TS0', is_ts=True)
        output_dict = {'TS0': {'convergence': True, 'job_types': {'opt': True},
                               'paths': {'irc': [self.gaussian_freq_log, '/nonexistent.log', self.orca_log]}}}
        result = _spc_to_dict(ts_spc, output_dict, '/abs')
        self.assertEqual(len(result['irc_log_routes']), len(result['irc_logs']))
        self.assertIn(' freq ', result['irc_log_routes'][0])
        self.assertIsNone(result['irc_log_routes'][1])
        self.assertEqual(result['irc_log_routes'][2], 'rks b3lyp/g sv(p) tightscf opt')

    def _orca_log_with_echoed_input(self, echoed: list[str], source: str | None = None) -> str:
        """Return a copy of an Orca freq log whose echoed input is replaced by ``echoed``."""
        source = source or os.path.join(ARC_TESTING_PATH, 'freq', 'orca_5.0.4_zora_freq_h2o.out')
        with open(source) as handle:
            lines = handle.read().splitlines()
        first = next(i for i, line in enumerate(lines) if line.startswith('|  1>'))
        last = next(i for i, line in enumerate(lines) if '****END OF INPUT****' in line)
        echo = [f'|{number:>3}> {text}' for number, text in enumerate(echoed, start=1)]
        path = os.path.join(self._scratch(), 'orca.out')
        with open(path, 'w') as handle:
            handle.write('\n'.join(lines[:first] + echo + lines[last:]) + '\n')
        return path

    def test_orca_blocks_are_the_echoed_percent_blocks_verbatim(self):
        """Test that %rel and friends are exported verbatim, nested ends kept, coordinates excluded."""
        log = self._orca_log_with_echoed_input([
            '! DLPNO-CCSD(T) def2-TZVP def2-TZVP/C TightPNO',
            '%maxcore 8000',
            '%rel',
            '  method DKH',
            '  order 2',
            'end',
            '%mdci # PNO',
            '  TCutPNO 3.33e-7',
            '  Localize true',
            'end',
            '%basis',
            '  NewGTO H "def2-SVP" end',
            'end',
            '%pal nprocs 2 end',
            '%coords',
            '  CTyp xyz',
            'end',
            '* xyz 0 1',
            '  O 0.0 0.0 0.1',
            '%notablock 1',
            '*',
        ])
        self.assertEqual(_orca_blocks_text(log),
                         '%maxcore 8000\n%rel\nmethod DKH\norder 2\nend\n%mdci # PNO\nTCutPNO 3.33e-7\n'
                         'Localize true\nend\n%basis\nNewGTO H "def2-SVP" end\nend\n%pal nprocs 2 end')
        self.assertEqual(_get_ess_blocks(log, '/dummy'), _orca_blocks_text(log))
        self.assertEqual(_get_ess_route(log, '/dummy'), 'dlpno-ccsd(t) def2-tzvp def2-tzvp/c tightpno')

    def test_orca_block_with_a_trailing_end_on_its_first_line_runs_to_the_next_block(self):
        """Test that a first line ending in 'end' closes a sub-block, not the block, and uppercase coordinates."""
        log = self._orca_log_with_echoed_input([
            '! B3LYP def2-SVP Opt',
            '%basis NewGTO H "def2-SVP" end',
            '  NewGTO O "def2-TZVP" end',
            'end',
            '%geom Constraints {B 0 1 C} end',
            '  MaxIter 200',
            'end',
            '%pal nprocs 2 end',
            '* XYZ 0 1',
            '  O 0.0 0.0 0.1',
            '%notablock 1',
            '*',
            '%maxcore 1000',
        ])
        self.assertEqual(_orca_blocks_text(log),
                         '%basis NewGTO H "def2-SVP" end\nNewGTO O "def2-TZVP" end\nend\n'
                         '%geom Constraints {B 0 1 C} end\nMaxIter 200\nend\n%pal nprocs 2 end\n%maxcore 1000')

    def test_orca_blocks_of_the_real_zora_and_dkh2_fixtures(self):
        """Test the fixtures: the relativistic keyword stays in the route, the blocks are %pal and %maxcore."""
        for name, keyword in (('orca_5.0.4_zora_freq_h2o.out', 'zora'), ('orca_5.0.4_dkh2_freq_h2o.out', 'dkh2')):
            with self.subTest(name=name):
                log = os.path.join(ARC_TESTING_PATH, 'freq', name)
                self.assertEqual(_get_ess_blocks(log, '/dummy'), '%pal nprocs 2 end\n%maxcore 1536')
                self.assertIn(keyword, _get_ess_route(log, '/dummy').split())

    def test_orca_blocks_multi_line_block_of_the_example_log(self):
        """Test a block written over several lines, as ARC writes %pal."""
        self.assertEqual(_get_ess_blocks(self.orca_log, '/dummy'), '%maxcore 8000\n%pal\nnprocs 2\nend')

    def test_no_orca_blocks_for_other_programs_decks_or_logs_without_blocks(self):
        """Test null for Gaussian, a deck (never read), a missing log and an echo without a % line."""
        scratch = self._scratch()
        self.assertIsNone(_get_ess_blocks(self.gaussian_opt_log, scratch))
        deck = os.path.join(scratch, 'input.in')
        with open(deck, 'w') as handle:
            handle.write('! B3LYP def2-SVP Opt\n%pal nprocs 4 end\n* xyz 0 1\n')
        self.assertIsNone(_orca_blocks_text(deck))
        self.assertIsNone(_get_ess_blocks(None, scratch))
        self.assertIsNone(_get_ess_blocks('/nonexistent.log', scratch))
        log = self._orca_log_with_echoed_input(['! PBE0 def2-SVP', '* xyz 0 1', '  O 0 0 0', '*'])
        self.assertIsNone(_get_ess_blocks(log, scratch))
        with patch('arc.output._orca_blocks_text', side_effect=RuntimeError('boom')):
            self.assertIsNone(_get_ess_blocks(self.orca_log, scratch))

    def test_the_species_record_carries_the_blocks_of_each_job(self):
        """Test the blocks keys of a species record: per job, null for a non-Orca log and when unconverged."""
        paths = {'geo': self.orca_log, 'freq': self.gaussian_freq_log, 'sp': self.orca_log,
                 'composite': '/nonexistent.log'}
        result = self._species_dict(paths=paths)
        self.assertEqual(result['opt_blocks'], '%maxcore 8000\n%pal\nnprocs 2\nend')
        self.assertIsNone(result['freq_blocks'])
        self.assertEqual(result['sp_blocks'], result['opt_blocks'])
        self.assertIsNone(result['composite_blocks'])
        unconverged = self._species_dict(paths=paths, converged=False)
        for key in ('opt_blocks', 'freq_blocks', 'sp_blocks', 'composite_blocks'):
            self.assertIsNone(unconverged[key], key)
        self.assertEqual(result['opt_route'], 'rks b3lyp/g sv(p) tightscf opt')

    def test_the_ts_record_carries_the_blocks_of_each_irc_job(self):
        """Test that irc_log_blocks is index-aligned with irc_logs."""
        ts_spc = TestSpcToDict._make_spc_mock(self, label='TS0', is_ts=True)
        output_dict = {'TS0': {'convergence': True, 'job_types': {'opt': True},
                               'paths': {'irc': [self.gaussian_freq_log, '/nonexistent.log', self.orca_log]}}}
        result = _spc_to_dict(ts_spc, output_dict, '/abs')
        self.assertEqual(result['irc_log_blocks'],
                         [None, None, '%maxcore 8000\n%pal\nnprocs 2\nend'])

    def test_the_dipole_moment_its_density_and_the_polarizability_come_from_the_gaussian_logs(self):
        """Test the last Debye dipole and its density header of the opt log and the freq log's polarizability."""
        result = self._species_dict(paths={'geo': self.gaussian_opt_log, 'freq': self.polarizability_log})
        self.assertAlmostEqual(result['opt_dipole_moment_debye'], 0.2355)
        self.assertEqual(result['opt_dipole_moment_density'], 'SCF')
        expected = (6.926 + 11.044 + 9.431) / 3 * bohr_to_angstrom ** 3
        self.assertAlmostEqual(result['freq_polarizability_angstrom3'], expected)
        self.assertGreater(result['freq_polarizability_angstrom3'], 1.0)
        self.assertLess(result['freq_polarizability_angstrom3'], 2.0)

    def test_the_dipole_density_is_the_header_before_the_last_block(self):
        """Test that the density is the one named before the last dipole block, and null when no header precedes."""
        scratch = self._scratch()
        log = os.path.join(scratch, 'output.out')
        with open(log, 'w') as handle:
            handle.write(' Entering Gaussian System, Link 0=g16\n'
                         ' Population analysis using the SCF density.\n'
                         ' Dipole moment (field-independent basis, Debye):\n'
                         '    X=  0.0000    Y=  0.0000    Z=  1.0000  Tot=  1.0000\n'
                         ' Population analysis using the current density.\n'
                         ' Dipole moment (field-independent basis, Debye):\n'
                         '    X=  0.0000    Y=  0.0000    Z=  2.0000  Tot=  2.0000\n')
        self.assertEqual(_get_gaussian_dipole_moment(log, scratch), (2.0, 'current'))
        with open(log, 'w') as handle:
            handle.write(' Entering Gaussian System, Link 0=g16\n'
                         ' Dipole moment (field-independent basis, Debye):\n'
                         '    X=  0.0000    Y=  0.0000    Z=  1.0000  Tot=  1.0000\n')
        self.assertEqual(_get_gaussian_dipole_moment(log, scratch), (1.0, None))

    def test_the_dipole_density_ignores_a_header_after_the_last_block(self):
        """Test that a population-analysis header printed after the last dipole block is not its density."""
        scratch = self._scratch()
        log = os.path.join(scratch, 'output.out')
        with open(log, 'w') as handle:
            handle.write(' Entering Gaussian System, Link 0=g16\n'
                         ' Population analysis using the SCF density.\n'
                         ' Dipole moment (field-independent basis, Debye):\n'
                         '    X=  0.0000    Y=  0.0000    Z=  1.0000  Tot=  1.0000\n'
                         ' Population analysis using the current density.\n')
        self.assertEqual(_get_gaussian_dipole_moment(log, scratch), (1.0, 'SCF'))

    def test_an_unreadable_last_dipole_block_states_neither_value_nor_density(self):
        """Test that a last dipole block without a total leaves the value and its density null together."""
        scratch = self._scratch()
        log = os.path.join(scratch, 'output.out')
        with open(log, 'w') as handle:
            handle.write(' Entering Gaussian System, Link 0=g16\n'
                         ' Population analysis using the SCF density.\n'
                         ' Dipole moment (field-independent basis, Debye):\n'
                         '    X=  0.0000    Y=  0.0000    Z=  1.0000  Tot=  1.0000\n'
                         ' Population analysis using the current density.\n'
                         ' Dipole moment (field-independent basis, Debye):\n'
                         '    X=  ****    Y=  0.0000    Z=  1.0000  Tot=  ****\n')
        self.assertEqual(_get_gaussian_dipole_moment(log, scratch), (None, None))

    def _polarizability_log(self, *lines) -> tuple[str, str]:
        scratch = self._scratch()
        log = os.path.join(scratch, 'output.out')
        with open(log, 'w') as handle:
            handle.write(' Entering Gaussian System, Link 0=g16\n')
            for line in lines:
                handle.write(line + '\n')
        return log, scratch

    def test_the_polarizability_reads_fixed_width_fields_of_the_last_line_only(self):
        """Test run-together fields, an unreadable last line, an all-zero last line and the ordinary value."""
        valid = '  Exact polarizability:   6.926  -0.000  11.044  -0.000  -0.000   9.431'
        run_together = '  Exact polarizability: 566.951-100.058  42.556   0.000   0.000  10.000'
        expected = (566.951 + 42.556 + 10.0) / 3 * bohr_to_angstrom ** 3
        log, scratch = self._polarizability_log(valid, run_together)
        self.assertAlmostEqual(_get_gaussian_polarizability(log, scratch), expected)
        log, scratch = self._polarizability_log(valid, '  Exact polarizability:   6.926  abc')
        self.assertIsNone(_get_gaussian_polarizability(log, scratch))
        log, scratch = self._polarizability_log(
            valid, '  Exact polarizability:   0.000   0.000   0.000   0.000   0.000   0.000')
        self.assertIsNone(_get_gaussian_polarizability(log, scratch))
        log, scratch = self._polarizability_log(valid)
        self.assertAlmostEqual(_get_gaussian_polarizability(log, scratch),
                               (6.926 + 11.044 + 9.431) / 3 * bohr_to_angstrom ** 3)

    def test_no_dipole_moment_is_stated_for_an_ion_or_an_atom(self):
        """Test that a charged species and a monoatomic species export no dipole, and no polarizability for an atom."""
        paths = {'geo': self.gaussian_opt_log, 'freq': self.polarizability_log}
        ion = TestSpcToDict._make_spc_mock(self)
        ion.charge = 1
        result = self._species_dict(ion, paths=paths)
        self.assertIsNone(result['opt_dipole_moment_debye'])
        self.assertIsNone(result['opt_dipole_moment_density'])
        self.assertIsNotNone(result['freq_polarizability_angstrom3'])
        atom = TestSpcToDict._make_spc_mock(self, monoatomic=True)
        result = self._species_dict(atom, paths=paths)
        self.assertIsNone(result['opt_dipole_moment_debye'])
        self.assertIsNone(result['opt_dipole_moment_density'])
        self.assertIsNone(result['freq_polarizability_angstrom3'])

    def test_the_dipole_moment_and_polarizability_are_null_without_a_gaussian_value(self):
        """Test null for another program, a log that prints none, a missing log, an unconverged species."""
        result = self._species_dict(paths={'geo': self.orca_log, 'freq': self.gaussian_freq_log})
        self.assertIsNone(result['opt_dipole_moment_debye'])
        self.assertIsNone(result['opt_dipole_moment_density'])
        self.assertIsNone(result['freq_polarizability_angstrom3'])
        result = self._species_dict(paths={'geo': '/nonexistent.log', 'freq': '/nonexistent.log'})
        self.assertIsNone(result['opt_dipole_moment_debye'])
        self.assertIsNone(result['freq_polarizability_angstrom3'])
        result = self._species_dict(paths={'geo': self.gaussian_opt_log, 'freq': self.polarizability_log},
                                    converged=False)
        self.assertIsNone(result['opt_dipole_moment_debye'])
        self.assertIsNone(result['freq_polarizability_angstrom3'])
        with patch('arc.output.parse_dipole_moment', side_effect=RuntimeError('boom')):
            result = self._species_dict(paths={'geo': self.gaussian_opt_log})
        self.assertIsNone(result['opt_dipole_moment_debye'])


class TestOrcaMethodSpelling(unittest.TestCase):
    """Tests for the ORCA spelling of exported methods and for the NEB log of a TS guess stating its program."""

    orca_log = os.path.join(ARC_TESTING_PATH, 'orca_example_opt.log')
    gaussian_log = os.path.join(ARC_TESTING_PATH, 'opt', 'iC3H7.out')
    neb_log = os.path.join(ARC_TESTING_PATH, 'neb', 'neb_res.out')
    ARC_LEVEL = {'method': 'wb97xd3', 'basis': 'def2tzvp'}
    ORCA_LEVEL = {'method': 'wb97x-d3', 'basis': 'def2tzvp'}

    def _record(self, label='CH4', is_ts=False, **paths):
        spc = TestSpeciesLevelsAndIrcEndpoints.make_spc(self, label, is_ts=is_ts)
        return spc, {label: {'convergence': True, 'job_types': {}, 'paths': paths,
                             'levels': {'opt': dict(self.ARC_LEVEL), 'freq': dict(self.ARC_LEVEL)}}}

    make_spc = TestSpeciesLevelsAndIrcEndpoints.make_spc

    def test_an_orca_method_is_spelled_as_arc_writes_it_to_the_orca_input(self):
        """Test that only an ORCA level is respelled, and the input level is not modified"""
        level = dict(self.ARC_LEVEL)
        self.assertEqual(_level_as_written_for(level, 'orca'), self.ORCA_LEVEL)
        self.assertEqual(level, self.ARC_LEVEL)
        self.assertEqual(_level_as_written_for(level, 'gaussian'), self.ARC_LEVEL)
        self.assertEqual(_level_as_written_for(level, None), self.ARC_LEVEL)
        self.assertEqual(_level_as_written_for({'method': 'b3lyp'}, 'orca'), {'method': 'b3lyp'})
        self.assertIsNone(_level_as_written_for(None, 'orca'))

    def test_a_requested_level_is_respelled_by_its_own_software_or_the_given_program(self):
        """Test the header levels: the level's software decides, and the NEB level is an ORCA level by construction"""
        self.assertEqual(_requested_level_to_dict({**self.ARC_LEVEL, 'software': 'orca'})['method'], 'wb97x-d3')
        self.assertEqual(_requested_level_to_dict({**self.ARC_LEVEL, 'software': 'gaussian'})['method'], 'wb97xd3')
        self.assertEqual(_requested_level_to_dict(dict(self.ARC_LEVEL))['method'], 'wb97xd3')
        self.assertEqual(_requested_level_to_dict(dict(self.ARC_LEVEL), program='orca')['method'], 'wb97x-d3')
        self.assertIsNone(_requested_level_to_dict(None, program='orca'))

    def test_the_adaptive_levels_are_respelled_by_each_levels_software(self):
        """Test that each adaptive level follows its own software"""
        adaptive = [{'atom_range': [1, 'inf'], 'levels': {'opt freq': {**self.ARC_LEVEL, 'software': 'orca'},
                                                          'sp': {**self.ARC_LEVEL, 'software': 'gaussian'}}}]
        result = _adaptive_levels_as_written(adaptive)
        self.assertEqual(result[0]['levels']['opt freq']['method'], 'wb97x-d3')
        self.assertEqual(result[0]['levels']['sp']['method'], 'wb97xd3')
        self.assertEqual(adaptive[0]['levels']['opt freq']['method'], 'wb97xd3')
        self.assertIsNone(_adaptive_levels_as_written(None))

    def test_the_writer_respells_the_orca_header_levels_and_keeps_the_arkane_level(self):
        """Test that write_output_yml respells ORCA header levels, including neb_level, and not the Arkane level"""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        orca = Level(method='wb97xd3', basis='def2tzvp', software='orca')
        with patch('arc.output._compute_point_groups', return_value={}), \
                patch('arc.output._get_arkane_provenance', return_value=('3.3.0', 'abc123')), \
                patch('arc.output.get_git_commit', return_value=('def456', '2026-01-01')):
            write_output_yml(project='p', project_directory=scratch, species_dict=dict(), reactions=[],
                             output_dict=dict(), opt_level=orca, neb_level=Level(method='wb97xd3', basis='def2tzvp'),
                             arkane_level_of_theory=orca,
                             adaptive_levels={(1, 'inf'): {('sp',): orca}})
        document = read_yaml_file(os.path.join(scratch, 'output', 'output.yml'))
        self.assertEqual(document['opt_level']['method'], 'wb97x-d3')
        self.assertEqual(document['neb_level']['method'], 'wb97x-d3')
        self.assertEqual(document['adaptive_levels'][0]['levels']['sp']['method'], 'wb97x-d3')
        self.assertEqual(document['arkane_level_of_theory']['method'], 'wb97xd3')

    def test_the_record_levels_follow_the_program_ess_software_states(self):
        """Test that each job's level is respelled only where the log of that job is an ORCA log"""
        spc, output_dict = self._record(geo=self.orca_log, freq=self.gaussian_log)
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertEqual(result['ess_software'], {'opt': 'orca', 'freq': 'gaussian'})
        self.assertEqual(result['levels']['opt'], self.ORCA_LEVEL)
        self.assertEqual(result['levels']['freq'], self.ARC_LEVEL)
        self.assertEqual(output_dict['CH4']['levels']['opt'], self.ARC_LEVEL)

    def test_a_record_level_whose_program_is_unknown_is_exported_unchanged(self):
        """Test that a job without a readable log keeps the level as recorded"""
        spc, output_dict = self._record(geo='/nonexistent.log')
        self.assertEqual(_spc_to_dict(spc, output_dict, '/abs')['levels']['opt'], self.ARC_LEVEL)

    def test_the_irc_log_levels_follow_the_program_each_log_states(self):
        """Test that irc_log_levels are respelled per log by the program that log states"""
        spc, output_dict = self._record('TS0', is_ts=True, irc=[self.orca_log, self.gaussian_log],
                                        irc_levels=[dict(self.ARC_LEVEL), dict(self.ARC_LEVEL)])
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertEqual(result['irc_log_levels'], [self.ORCA_LEVEL, self.ARC_LEVEL])

    def test_the_conformer_levels_follow_the_program_each_conformer_log_states(self):
        """Test that conformer_levels are respelled per conformer by the program of its optimization log"""
        spc, output_dict = self._record()
        spc.conformers = [spc.final_xyz] * 2
        spc.conformer_energies = [0.0, 1.0]
        spc.conformer_levels = [dict(self.ARC_LEVEL), dict(self.ARC_LEVEL)]
        spc.conformer_logs = [self.orca_log, self.gaussian_log]
        spc.conformer_energy_sources = [{'kind': 'electronic_kj_mol', 'level': dict(self.ARC_LEVEL, software='orca')}] * 2
        result = _spc_to_dict(spc, output_dict, '/abs')
        self.assertEqual(result['conformer_levels'], [self.ORCA_LEVEL, self.ARC_LEVEL])
        self.assertEqual(result['conformer_energy_level'], self.ARC_LEVEL)

    def _conformer_energy_level(self, logs, energy_level):
        spc, output_dict = self._record()
        spc.conformers = [spc.final_xyz] * len(logs)
        spc.conformer_energies = [-100.0 - index for index in range(len(logs))]
        spc.conformer_levels = [dict(self.ARC_LEVEL, software='orca')] * len(logs)
        spc.conformer_logs = logs
        spc.conformer_energy_sources = [{'kind': 'electronic_kj_mol', 'level': dict(energy_level)}] * len(logs)
        return _spc_to_dict(spc, output_dict, '/abs')

    def test_the_conformer_energy_level_of_conformer_optimization_energies_follows_their_logs(self):
        """Test that energies that are the optimizations' own are respelled when every conformer log is ORCA"""
        level = {**self.ARC_LEVEL, 'software': 'orca'}
        result = self._conformer_energy_level([self.orca_log, self.orca_log], level)
        self.assertEqual(result['conformer_energy_level'], self.ORCA_LEVEL)
        self.assertEqual(result['conformer_levels'], [self.ORCA_LEVEL] * 2)
        mixed = self._conformer_energy_level([self.orca_log, self.gaussian_log], level)
        self.assertEqual(mixed['conformer_energy_level'], self.ARC_LEVEL)

    def test_the_conformer_energy_level_of_conformer_single_points_follows_their_software(self):
        """Test that single-point energies are respelled by the software of the single-point level"""
        orca_sp = {'method': 'wb97xd3', 'basis': 'def2qzvp', 'software': 'orca'}
        result = self._conformer_energy_level([self.gaussian_log, self.gaussian_log], orca_sp)
        self.assertEqual(result['conformer_energy_level'], {'method': 'wb97x-d3', 'basis': 'def2qzvp'})
        gaussian_sp = {'method': 'wb97xd3', 'basis': 'def2qzvp', 'software': 'gaussian'}
        result = self._conformer_energy_level([self.orca_log, self.orca_log], gaussian_sp)
        self.assertEqual(result['conformer_energy_level'], {'method': 'wb97xd3', 'basis': 'def2qzvp'})

    def _neb_ts(self, scratch, method='orca_neb'):
        log = os.path.join(scratch, 'calcs', 'TS_guesses', 'TS0', 'tsg4', 'input.log')
        os.makedirs(os.path.dirname(log))
        shutil.copyfile(self.neb_log, log)
        spc, output_dict = self._record('TS0', is_ts=True, neb='')
        guess = TSGuess(index=4, method=method, success=True, xyz='C 0 0 0', log_path=log)
        spc.ts_guesses = [guess]
        spc.chosen_ts = 4
        return _spc_to_dict(spc, output_dict, scratch)

    def test_a_neb_log_recorded_only_on_the_guess_states_its_program_and_version(self):
        """Test that ess_software and ess_versions name the NEB log the record exports as neb_log"""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        result = self._neb_ts(scratch)
        self.assertEqual(result['neb_log'], os.path.join('calcs', 'TS_guesses', 'TS0', 'tsg4', 'input.log'))
        self.assertEqual(result['ess_software'], {'neb': 'orca'})
        self.assertTrue(result['ess_versions']['neb'].startswith('ORCA'))

    def test_a_neb_log_recorded_only_on_the_guess_states_its_native_log(self):
        """Test that ess_native_logs names the native log of a NEB log the record takes from the chosen guess when
        that log is an in-core job's output.yml"""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        job_dir = os.path.join(scratch, 'calcs', 'TS_guesses', 'TS0', 'tsg4')
        os.makedirs(job_dir)
        log = os.path.join(job_dir, 'output.yml')
        save_yaml_file(path=log, content={'schema_version': 2, 'adapter': 'pyscf', 'success': True,
                                          'pyscf_version': '2.13.1', 'log_file': 'pyscf.log'})
        with open(os.path.join(job_dir, 'pyscf.log'), 'w') as f:
            f.write('PySCF version 2.13.1\n')
        spc, output_dict = self._record('TS0', is_ts=True, neb='')
        spc.ts_guesses = [TSGuess(index=4, method='orca_neb', success=True, xyz='C 0 0 0', log_path=log)]
        spc.chosen_ts = 4
        result = _spc_to_dict(spc, output_dict, scratch)
        self.assertEqual(result['ess_software'], {'neb': 'pyscf'})
        self.assertEqual(result['ess_versions'], {'neb': 'PySCF 2.13.1'})
        self.assertEqual(result['ess_native_logs'],
                         {'neb': os.path.join('calcs', 'TS_guesses', 'TS0', 'tsg4', 'pyscf.log')})

    def test_a_ts_without_a_neb_log_states_no_neb_program(self):
        """Test that a guess of another method adds no neb entry"""
        scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, scratch, True)
        result = self._neb_ts(scratch, method='heuristics')
        self.assertIsNone(result['neb_log'])
        self.assertIsNone(result['ess_software'])


if __name__ == '__main__':
    unittest.main()
