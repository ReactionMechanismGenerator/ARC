"""
This module contains unit tests for the arc.imports module.
"""

import copy
import importlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import ModuleType
from unittest.mock import patch

import arc.settings.settings as arc_settings
from arc import imports as arc_imports
from arc.common import ARC_PATH
from arc.imports import (_local_overlays_disabled,
                         _report_unusable_overlay,
                         local_settings_keys,
                         overridden_setting_names,
                         resolve_overridden_dependents,
                         )
from arc.level import Level, get_freq_level_for_composite_method
from arc.settings import external_paths

# The finders consult these before ``repo_path``, and CI exports two of them
# (see .github/workflows/ci.yml), so tests that exercise repo-path derivation
# must clear them or they resolve CI's installed checkouts instead.
_EXTERNAL_PATH_ENV_VARS = ('ARC_GOFLOW_REPO', 'ARC_GOFLOW_CKPT', 'ARC_GOFLOW_FEAT_DICT',
                           'ARC_RITS_REPO', 'ARC_RITS_CKPT')

_OVERLAY_SKIP_ENV_VARS = ('ARC_IGNORE_LOCAL_SETTINGS', 'PYTEST_VERSION')


class TestLocalOverlaysDisabled(unittest.TestCase):
    """_local_overlays_disabled() skips the ~/.arc overlays for an explicit opt-out or a running pytest session."""

    def environment(self, **variables):
        """Patch os.environ with neither trigger set, then the given variables."""
        env_patch = patch.dict(os.environ, dict(), clear=False)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        for name in _OVERLAY_SKIP_ENV_VARS:
            os.environ.pop(name, None)
        os.environ.update(variables)

    def test_neither_trigger_loads_the_overlays(self):
        """Without the opt-out and outside a pytest session the overlays are not skipped."""
        self.environment()
        self.assertFalse(_local_overlays_disabled())

    def test_explicit_opt_out(self):
        """ARC_IGNORE_LOCAL_SETTINGS=1 skips the overlays."""
        self.environment(ARC_IGNORE_LOCAL_SETTINGS='1')
        self.assertTrue(_local_overlays_disabled())

    def test_opt_out_requires_the_value_one(self):
        """Any other value of ARC_IGNORE_LOCAL_SETTINGS leaves the overlays loaded."""
        self.environment(ARC_IGNORE_LOCAL_SETTINGS='0')
        self.assertFalse(_local_overlays_disabled())

    def test_running_pytest_session(self):
        """A running pytest session, signalled by PYTEST_VERSION, skips the overlays."""
        self.environment(PYTEST_VERSION='9.0.0')
        self.assertTrue(_local_overlays_disabled())

    def test_imported_pytest_is_not_a_session(self):
        """Having pytest in sys.modules, as a program that merely imports it does, does not skip the overlays."""
        self.environment()
        modules_patch = patch.dict(sys.modules, {'pytest': sys.modules.get('pytest', ModuleType('pytest'))})
        modules_patch.start()
        self.addCleanup(modules_patch.stop)
        self.assertFalse(_local_overlays_disabled())


class TestResolveOverriddenDependents(unittest.TestCase):
    """resolve_overridden_dependents() must re-derive a dependent setting
    when its parent was overridden by a local ~/.arc/settings.py but the
    dependent itself was not, so the two never end up describing mismatched
    checkouts/artifacts.

    Mirrors the real call site in arc/imports.py: settings.update(local_settings_dict)
    runs before resolve_overridden_dependents(), so settings[parent_key] already
    reflects the override by the time the function reads it.
    """

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        env_patch = patch.dict(os.environ, {var: '' for var in _EXTERNAL_PATH_ENV_VARS})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        for var in _EXTERNAL_PATH_ENV_VARS:
            del os.environ[var]

    def _make_rits_repo_with_ckpt(self, size: int) -> str:
        repo = os.path.join(self.tmpdir.name, 'repo')
        os.makedirs(os.path.join(repo, 'data'), exist_ok=True)
        with open(os.path.join(repo, 'data', 'rits.ckpt'), 'wb') as f:
            f.write(b'0' * size)
        return repo

    def test_parent_overridden_dependent_not_rederives_dependent(self):
        repo = self._make_rits_repo_with_ckpt(10)
        settings = {'RITS_REPO_PATH': '/old/stale/repo', 'RITS_CKPT_PATH': '/old/stale/repo/data/rits.ckpt'}
        local_settings_dict = {'RITS_REPO_PATH': repo}
        settings.update(local_settings_dict)
        resolve_overridden_dependents(settings, local_settings_dict)
        self.assertEqual(settings['RITS_CKPT_PATH'], os.path.abspath(os.path.join(repo, 'data', 'rits.ckpt')))

    def test_both_overridden_explicit_dependent_wins(self):
        repo = self._make_rits_repo_with_ckpt(10)
        explicit_ckpt = os.path.join(self.tmpdir.name, 'explicit.ckpt')
        with open(explicit_ckpt, 'wb') as f:
            f.write(b'0' * 5)
        settings = {'RITS_REPO_PATH': '/old/stale/repo', 'RITS_CKPT_PATH': '/old/stale/repo/data/rits.ckpt'}
        local_settings_dict = {'RITS_REPO_PATH': repo, 'RITS_CKPT_PATH': explicit_ckpt}
        settings.update(local_settings_dict)
        resolve_overridden_dependents(settings, local_settings_dict)
        self.assertEqual(settings['RITS_CKPT_PATH'], explicit_ckpt)

    def test_neither_overridden_both_untouched(self):
        settings = {'RITS_REPO_PATH': '/some/repo', 'RITS_CKPT_PATH': '/some/repo/data/rits.ckpt'}
        local_settings_dict = {}
        settings.update(local_settings_dict)
        resolve_overridden_dependents(settings, local_settings_dict)
        self.assertEqual(settings['RITS_REPO_PATH'], '/some/repo')
        self.assertEqual(settings['RITS_CKPT_PATH'], '/some/repo/data/rits.ckpt')

    def test_parent_overridden_to_path_with_no_valid_ckpt_becomes_none(self):
        empty_repo = os.path.join(self.tmpdir.name, 'empty_repo')
        os.makedirs(empty_repo, exist_ok=True)
        settings = {'RITS_REPO_PATH': '/old/stale/repo', 'RITS_CKPT_PATH': '/old/stale/repo/data/rits.ckpt'}
        local_settings_dict = {'RITS_REPO_PATH': empty_repo}
        settings.update(local_settings_dict)
        resolve_overridden_dependents(settings, local_settings_dict)
        self.assertIsNone(settings['RITS_CKPT_PATH'])

    def test_parent_overridden_to_path_with_no_valid_ckpt_queues_a_warning(self):
        empty_repo = os.path.join(self.tmpdir.name, 'empty_repo')
        os.makedirs(empty_repo, exist_ok=True)
        settings = {'RITS_REPO_PATH': '/old/stale/repo', 'RITS_CKPT_PATH': '/old/stale/repo/data/rits.ckpt'}
        local_settings_dict = {'RITS_REPO_PATH': empty_repo}
        settings.update(local_settings_dict)
        external_paths.drain_deferred_warnings()
        resolve_overridden_dependents(settings, local_settings_dict)
        messages = external_paths.drain_deferred_warnings()
        self.assertEqual(len(messages), 1)
        self.assertIn('RITS_REPO_PATH', messages[0])
        self.assertIn(empty_repo, messages[0])
        self.assertIn('RITS_CKPT_PATH', messages[0])

    def test_goflow_ckpt_and_feat_dict_both_rederived_from_new_repo(self):
        repo = os.path.join(self.tmpdir.name, 'goflow_repo')
        data_dir = os.path.join(repo, 'data', 'RDB7')
        os.makedirs(data_dir, exist_ok=True)
        with open(os.path.join(data_dir, 'epoch_10.ckpt'), 'wb') as f:
            f.write(b'0' * 2_000_000)
        with open(os.path.join(data_dir, 'feat_dict_organic.pkl'), 'wb') as f:
            f.write(b'0' * 200)
        settings = {
            'GOFLOW_REPO_PATH': '/old/stale/goflow',
            'GOFLOW_CKPT_PATH': '/old/stale/goflow/data/RDB7/epoch_1.ckpt',
            'GOFLOW_FEAT_DICT_PATH': '/old/stale/goflow/data/RDB7/feat_dict_organic.pkl',
        }
        local_settings_dict = {'GOFLOW_REPO_PATH': repo}
        settings.update(local_settings_dict)
        resolve_overridden_dependents(settings, local_settings_dict)
        self.assertEqual(
            settings['GOFLOW_CKPT_PATH'],
            os.path.abspath(os.path.join(data_dir, 'epoch_10.ckpt')),
        )
        self.assertEqual(
            settings['GOFLOW_FEAT_DICT_PATH'],
            os.path.abspath(os.path.join(data_dir, 'feat_dict_organic.pkl')),
        )

    def test_env_var_override_outranks_the_re_derived_repo_path(self):
        """An ARC_* override is authoritative, so re-derivation must not overrule it."""
        repo = self._make_rits_repo_with_ckpt(10)
        env_ckpt = os.path.join(self.tmpdir.name, 'env_rits.ckpt')
        with open(env_ckpt, 'wb') as f:
            f.write(b'0' * 10)
        settings = {'RITS_REPO_PATH': '/old/stale/repo', 'RITS_CKPT_PATH': '/old/stale/repo/data/rits.ckpt'}
        local_settings_dict = {'RITS_REPO_PATH': repo}
        settings.update(local_settings_dict)
        with patch.dict(os.environ, {'ARC_RITS_CKPT': env_ckpt}):
            resolve_overridden_dependents(settings, local_settings_dict)
        self.assertEqual(settings['RITS_CKPT_PATH'], os.path.abspath(env_ckpt))


class TestReportUnusableOverlay(unittest.TestCase):
    """A ~/.arc overlay that cannot be used must say so, not leave ARC quietly on its defaults."""

    OVERLAY = '/home/user/.arc/submit.py'

    def setUp(self):
        """Report every overlay afresh, since the warning is emitted once per file per run."""
        reported = patch('arc.imports._UNUSABLE_OVERLAYS_REPORTED', set())
        reported.start()
        self.addCleanup(reported.stop)
        queued = patch('arc.imports.queue_deferred_warning')
        self.queued = queued.start()
        self.addCleanup(queued.stop)

    def _report(self, module, what='submit_scripts'):
        """Report a failed overlay import, and return the records it logged.

        The levels are read as ``levelno`` rather than ``levelname`` because
        ``arc.common.initialize_log`` renames the level names process-wide, so
        ``levelname`` is 'WARNING' or 'Warning: ' depending on whether anything has
        initialized ARC's log yet.
        """
        error = ImportError(f'No module named {module!r}')
        with self.assertLogs('arc', level='DEBUG') as captured:
            _report_unusable_overlay(self.OVERLAY, module, error, what)
        return captured.records

    def test_a_file_that_did_not_load_is_a_warning(self):
        """Every setting in the file is lost, and nothing else in the run says so."""
        records = self._report('a_module_that_is_not_loaded')
        self.assertEqual([record.levelno for record in records], [logging.WARNING])
        self.assertIn(self.OVERLAY, records[0].getMessage())
        self.assertIn('ImportError', records[0].getMessage())

    def test_a_file_that_did_not_load_is_queued_for_the_log_file(self):
        """The overlay is read before the log exists, so the warning has to survive until it does."""
        self._report('a_module_that_is_not_loaded')
        self.queued.assert_called_once()
        self.assertIn(self.OVERLAY, self.queued.call_args[0][0])

    def test_a_file_that_did_not_load_is_reported_once(self):
        """submit.py is imported from three times, and one broken file is one problem."""
        self._report('a_module_that_is_not_loaded')
        with patch('arc.imports.logger.warning') as warning:
            _report_unusable_overlay(self.OVERLAY, 'a_module_that_is_not_loaded',
                                     ImportError('boom'), 'pipe_submit')
        warning.assert_not_called()

    def test_a_loaded_file_missing_one_name_is_only_a_debug_line(self):
        """Overriding one setting and not the rest is the ordinary way to use an overlay."""
        records = self._report('unittest')
        self.assertEqual([record.levelno for record in records], [logging.DEBUG])
        self.assertIn('submit_scripts', records[0].getMessage())
        self.queued.assert_not_called()


MERGED_DICTS = ('default_job_types', 'default_levels_of_theory', 'preserve_params_in_scan')
REPLACED_DICTS = ('orca_default_options_dict', 'pipe_settings', 'ob_default_settings')


class TestLocalSettingsMergedOntoDefaults(unittest.TestCase):
    """Load a local ~/.arc/settings.py and check how its fixed-key settings dicts combine with ARC's defaults."""

    def setUp(self):
        """Record the arc_imports namespace, sys.path and the sys.modules entries that a reload replaces."""
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.original_namespace = dict(vars(arc_imports))
        self.original_sys_path = list(sys.path)
        self.original_modules = {name: sys.modules.get(name) for name in ('settings', 'submit', 'inputs')}
        self.addCleanup(self._restore)

    def _restore(self):
        """Put back the arc_imports namespace, sys.path and sys.modules entries recorded in setUp."""
        namespace = vars(arc_imports)
        namespace.clear()
        namespace.update(self.original_namespace)
        sys.path[:] = self.original_sys_path
        for name, module in self.original_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    def _load(self, local_settings: dict) -> dict:
        """Load arc.imports with a scratch HOME holding a .arc/settings.py, without the variables that skip overlays.

        Args:
            local_settings (dict): The top-level names and values the local settings.py defines.

        Returns:
            dict: A shallow copy of the resulting ``arc_imports.settings``.
        """
        arc_dir = os.path.join(self.tmpdir.name, '.arc')
        os.makedirs(arc_dir, exist_ok=True)
        with open(os.path.join(arc_dir, 'settings.py'), 'w') as f:
            for name, value in local_settings.items():
                f.write(f'{name} = {value!r}\n')
        for name in self.original_modules:
            sys.modules.pop(name, None)
        with patch.dict(os.environ, {'HOME': self.tmpdir.name}):
            for name in _OVERLAY_SKIP_ENV_VARS:
                os.environ.pop(name, None)
            importlib.reload(arc_imports)
        return dict(arc_imports.settings)

    def test_a_missing_key_takes_the_default(self):
        """A key the local dict leaves out takes ARC's default value, and ARC's default dict is unchanged."""
        for name in MERGED_DICTS:
            with self.subTest(name=name):
                default = getattr(arc_settings, name)
                before = copy.deepcopy(default)
                missing = next(iter(default))
                local = {key: val for key, val in default.items() if key != missing}
                local['a_user_key'] = 1
                settings = self._load({name: local})
                self.assertEqual(settings[name], {**before, 'a_user_key': 1})
                self.assertEqual(getattr(arc_settings, name), before)

    def test_a_set_key_keeps_the_users_value(self):
        """A local value replaces a non-dict default, while omitted settings keep their defaults."""
        user_values = {'default_job_types': ('conf_opt', False),
                       'default_levels_of_theory': ('opt', {'method': 'user-method', 'basis': 'user-basis'}),
                       'preserve_params_in_scan': ('bond', 0.5)}
        for name in MERGED_DICTS:
            with self.subTest(name=name):
                key, value = user_values[name]
                settings = self._load({name: {key: value}})
                self.assertEqual(settings[name][key], value)
                self.assertEqual(set(settings[name]), set(getattr(arc_settings, name)) | {key})

    def test_partial_composite_frequency_levels_keep_missing_defaults(self):
        """A local CBS-QB3 frequency override retains the default G4 frequency level."""
        before = copy.deepcopy(arc_settings.default_levels_of_theory)
        settings = self._load({'default_levels_of_theory': {
            'freq_for_composite': {'cbs-qb3': 'b3lyp/cbsb7'},
        }})
        frequencies = settings['default_levels_of_theory']['freq_for_composite']
        self.assertEqual(frequencies['cbs-qb3'], 'b3lyp/cbsb7')
        self.assertEqual(frequencies['g4'], 'B3LYP/6-31G(2df,p)')
        self.assertEqual(frequencies, {**before['freq_for_composite'], 'cbs-qb3': 'b3lyp/cbsb7'})
        self.assertEqual(arc_settings.default_levels_of_theory, before)

    def test_composite_frequency_override_ignores_method_case(self):
        """A differently cased local method overrides the frequency level the resolver actually uses."""
        before = copy.deepcopy(arc_settings.default_levels_of_theory)
        settings = self._load({'default_levels_of_theory': {
            'freq_for_composite': {'CBS-QB3': 'b3lyp/6-311+g(d,p)',
                                  'Cbs-Qb3-Paraskevas': 'b3lyp/6-311+g(d,p)'},
        }})
        levels = settings['default_levels_of_theory']
        with patch('arc.level.default_levels_of_theory', levels):
            for composite in ('CBS-QB3', Level(repr='CBS-QB3'), 'Cbs-Qb3-Paraskevas'):
                with self.subTest(composite=str(composite)):
                    self.assertEqual(get_freq_level_for_composite_method(composite), 'b3lyp/6-311+g(d,p)')
            self.assertEqual(get_freq_level_for_composite_method('G4'), 'B3LYP/6-31G(2df,p)')
        self.assertNotIn('CBS-QB3', levels['freq_for_composite'])
        self.assertNotIn('Cbs-Qb3-Paraskevas', levels['freq_for_composite'])
        self.assertEqual(arc_settings.default_levels_of_theory, before)

    def test_conflicting_composite_frequency_case_aliases_raise(self):
        """Conflicting local aliases raise an error that names both method keys."""
        before = copy.deepcopy(arc_settings.default_levels_of_theory)
        with self.assertRaises(ValueError) as raised:
            self._load({'default_levels_of_theory': {
                'freq_for_composite': {'CBS-QB3': 'b3lyp/6-311+g(d,p)', 'cbs-qb3': 'b3lyp/cbsb7'},
            }})
        self.assertIn('freq_for_composite', str(raised.exception))
        self.assertIn('CBS-QB3', str(raised.exception))
        self.assertIn('cbs-qb3', str(raised.exception))
        self.assertEqual(arc_settings.default_levels_of_theory, before)

    def test_equal_composite_frequency_case_aliases_are_accepted(self):
        """Matching local spellings of one method collapse to one usable entry."""
        settings = self._load({'default_levels_of_theory': {
            'freq_for_composite': {'CBS-QB3': 'b3lyp/6-311+g(d,p)', 'cbs-qb3': 'b3lyp/6-311+g(d,p)'},
        }})
        levels = settings['default_levels_of_theory']
        with patch('arc.level.default_levels_of_theory', levels):
            self.assertEqual(get_freq_level_for_composite_method('CBS-QB3'), 'b3lyp/6-311+g(d,p)')
        self.assertNotIn('CBS-QB3', levels['freq_for_composite'])

    def test_a_dict_level_replaces_the_whole_default_level(self):
        """A level dict is one value, including inside the composite-frequency mapping."""
        default_level = {'method': 'default-method', 'basis': 'default-basis',
                         'auxiliary_basis': 'default-auxiliary-basis'}
        user_level = {'method': 'user-method', 'basis': 'user-basis'}
        for key in ('opt', 'freq_for_composite'):
            with self.subTest(key=key):
                defaults = copy.deepcopy(arc_settings.default_levels_of_theory)
                if key == 'freq_for_composite':
                    defaults[key]['cbs-qb3'] = default_level.copy()
                    local = {key: {'CBS-QB3': user_level}}
                else:
                    defaults[key] = default_level.copy()
                    local = {key: user_level}
                before = copy.deepcopy(defaults)
                with patch.object(arc_settings, 'default_levels_of_theory', defaults):
                    settings = self._load({'default_levels_of_theory': local})
                actual = settings['default_levels_of_theory'][key]
                if key == 'freq_for_composite':
                    self.assertEqual(actual, {**before[key], 'cbs-qb3': user_level})
                    actual = actual['cbs-qb3']
                self.assertEqual(actual, user_level)
                self.assertEqual(defaults, before)

    def test_job_types_without_stability_loads(self):
        """An older default_job_types without 'stability' loads, and 'stability' is ARC's default."""
        local = {key: val for key, val in arc_settings.default_job_types.items() if key != 'stability'}
        settings = self._load({'default_job_types': local})
        self.assertIs(settings['default_job_types']['stability'], False)

    def test_only_the_merged_dicts_are_merged(self):
        """In one local file, a merged dict gains ARC's defaults and every other dict is exactly the local one."""
        job_types = {key: val for key, val in arc_settings.default_job_types.items() if key != 'stability'}
        others = {name: dict(list(getattr(arc_settings, name).items())[1:]) for name in REPLACED_DICTS}
        others['servers'] = {'local': {'cluster_soft': 'Slurm', 'un': 'user'}}
        settings = self._load({'default_job_types': job_types, **others})
        self.assertEqual(settings['default_job_types'], arc_settings.default_job_types)
        for name, local in others.items():
            with self.subTest(name=name):
                self.assertEqual(settings[name], local)

    def test_a_non_dict_value_replaces_the_default(self):
        """A local value that is not a dict replaces ARC's default, next to a merged dict in the same file."""
        job_types = {key: val for key, val in arc_settings.default_job_types.items() if key != 'stability'}
        settings = self._load({'default_job_types': job_types, 'preserve_params_in_scan': None})
        self.assertIs(settings['default_job_types']['stability'], False)
        self.assertIsNone(settings['preserve_params_in_scan'])


class TestLocalSettingsKeys(unittest.TestCase):
    """
    Contains unit tests for local_settings_keys, the names a ~/.arc/settings.py overlay set.
    """

    def read_keys_under_home(self, overlay: str | None, attribute: str = 'local_settings_keys') -> list:
        """
        Import arc.imports in a fresh interpreter whose HOME holds the given ~/.arc/settings.py, without the
        variables that skip overlays.

        Args:
            overlay (str, optional): The overlay file content, or ``None`` for no ~/.arc/settings.py.
            attribute (str, optional): The arc.imports attribute to read.

        Returns:
            list: The sorted values of that attribute in that interpreter.
        """
        home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        if overlay is not None:
            os.makedirs(os.path.join(home, '.arc'))
            with open(os.path.join(home, '.arc', 'settings.py'), 'w') as f:
                f.write(overlay)
        env = dict(os.environ, HOME=home, PYTHONPATH=ARC_PATH)
        for name in _OVERLAY_SKIP_ENV_VARS:
            env.pop(name, None)
        result = subprocess.run([sys.executable, '-c', f'import json, arc.imports as i; print(json.dumps(sorted(i.{attribute})))'],
                                env=env, capture_output=True, text=True, cwd=home, timeout=300)
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_no_overlay_sets_no_key(self):
        """Without ~/.arc/settings.py no setting comes from it."""
        self.assertIsInstance(local_settings_keys, frozenset)
        self.assertEqual(self.read_keys_under_home(None), list())

    def test_an_overlay_reports_exactly_the_names_it_set(self):
        """An overlay that sets ts_adapters is told apart from the repo default."""
        overlay = "ts_adapters = ['heuristics', 'AutoTST']\nmax_ess_trsh = 3\n_private = 1\n"
        self.assertEqual(self.read_keys_under_home(overlay), ['_private', 'max_ess_trsh', 'ts_adapters'])


    def test_a_star_import_of_the_repo_settings_sets_no_key(self):
        """An overlay that star-imports the repo settings counts only the names whose value it changed."""
        overlay = "from arc.settings.settings import *\nmax_ess_trsh = 3\nts_adapters = list(ts_adapters)\n"
        self.assertEqual(self.read_keys_under_home(overlay), ['max_ess_trsh'])

    def test_an_in_place_edit_of_a_star_imported_default_is_counted(self):
        """An overlay that edits a star-imported default list in place has overridden it."""
        overlay = "from arc.settings.settings import *\nts_adapters.remove('linear')\n"
        self.assertEqual(self.read_keys_under_home(overlay), ['ts_adapters'])
        self.assertIn('linear', self.read_keys_under_home(overlay, attribute='repo_default_ts_adapters'))

    def test_overridden_setting_names(self):
        """Test that a name counts as overridden only when it is new or its value differs from the default."""
        class Unequal:
            """A value whose comparison raises."""
            def __eq__(self, other):
                raise ValueError('ambiguous')
        default = {'a': [1, 2], 'b': 'x', 'c': Unequal()}
        local = {'a': [1, 2], 'b': 'y', 'c': default['c'], 'd': 1, 'e': Unequal()}
        self.assertEqual(overridden_setting_names(local, default), frozenset({'b', 'd', 'e'}))


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
