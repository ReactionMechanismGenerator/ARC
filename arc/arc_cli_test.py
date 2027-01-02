"""Tests for the optional standalone adapter hook in ARC.py."""

import contextlib
import importlib.util
import io
import logging
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import pytest

import arc.main
from arc.common import ARC_PATH, get_logger, initialize_log, read_yaml_file, save_yaml_file
from arc.exceptions import InputError
from arc.job.adapters.mockter import MockAdapter
from arc.level import Level
from arc.species import ARCSpecies


def _load_arc_cli():
    spec = importlib.util.spec_from_file_location('arc_cli_for_test', os.path.join(ARC_PATH, 'ARC.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _StoppedAtLog(Exception):
    """Raised in place of ``initialize_log()``, which starts git. It carries the project directory ARC uses."""


def _stop_arc_at_its_log(monkeypatch, tmp_path):
    """Start in an empty folder, stop ARC once it made its project directory, and detach the log files of other tests"""

    def stop(project_directory, **kwargs):
        raise _StoppedAtLog(project_directory)

    monkeypatch.setattr(arc.main, 'initialize_log', stop)
    monkeypatch.setattr(arc.main.logger, 'handlers', list())
    for name in ['start', 'inputs']:
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path / 'start')


def _patch_home(monkeypatch, tmp_path):
    """Make a folder of the test the home folder"""
    for name in ['HOME', 'USERPROFILE']:
        monkeypatch.setenv(name, str(tmp_path / 'home'))


def _run_main(module, monkeypatch, tmp_path, stated):
    """Run ``main()`` on a new input file that states a project directory, and return the one that ARC uses"""
    input_file = tmp_path / 'inputs' / 'input.yml'
    input_file.write_text(f'project: p\nproject_directory: {stated}\n')
    monkeypatch.setattr(sys, 'argv', ['ARC.py', os.path.relpath(input_file)])
    with pytest.raises(_StoppedAtLog) as stopped:
        module.main()
    return stopped.value.args[0]


class TestStandaloneTCKDBHook(unittest.TestCase):

    def test_disabled_block_returns_before_import(self):
        module = _load_arc_cli()
        with patch.dict(sys.modules, {'tckdb_arc': None}), patch.object(module.logger, 'warning') as warning:
            module.run_tckdb_upload({'enabled': False}, '/project')
        warning.assert_not_called()

    def test_upload_requires_enabled_true_explicitly(self):
        """A ``tckdb`` block that does not say ``enabled: true`` must not upload.

        Uploading publishes the run's full scientific record, so the gate
        defaults to deny: a block present for any other reason (a URL, a dry
        run, a commented-out toggle) must not ship the data by omission.
        """
        module = _load_arc_cli()
        for settings in ({}, {'url': 'https://example.invalid'}, {'enabled': 'yes'}, {'enabled': None}):
            with self.subTest(settings=settings):
                with patch.dict(sys.modules, {'tckdb_arc': None}), \
                        patch.object(module.logger, 'warning') as warning:
                    module.run_tckdb_upload(settings, '/project')
                # Never reached the import, so the missing-package path never fired.
                warning.assert_not_called()

    @staticmethod
    def _rendered(mock_logger_method) -> str:
        """Join every message the mocked logger method rendered, arguments applied."""
        messages = []
        for call in mock_logger_method.call_args_list:
            template, arguments = str(call.args[0]), call.args[1:]
            messages.append(template % arguments if arguments else template)
        return ' '.join(messages)

    def _run_enabled_upload(self, module, settings):
        """Run an enabled upload against a fully stubbed adapter; return the INFO text."""
        adapter, config_type, sweep = MagicMock(), MagicMock(), MagicMock()
        modules = {
            'tckdb_arc': MagicMock(),
            'tckdb_arc.adapter': MagicMock(TCKDBAdapter=adapter),
            'tckdb_arc.config': MagicMock(TCKDBConfig=config_type),
            'tckdb_arc.sweep': MagicMock(run_upload_sweep=sweep),
        }
        with patch.dict(sys.modules, modules), patch.object(module.logger, 'info') as info:
            module.run_tckdb_upload(settings, '/project')
        return self._rendered(info)

    def test_enabled_upload_logs_its_destination(self):
        """The resolved endpoint is logged before any data leaves the machine."""
        module = _load_arc_cli()
        logged = self._run_enabled_upload(
            module, {'enabled': True, 'url': 'https://tckdb.example.invalid'})
        self.assertIn('tckdb.example.invalid', logged)

    def test_the_logged_destination_carries_no_credentials(self):
        """A URL's userinfo is a credential and must never reach arc.log.

        ARC's own log is copied into issue reports and shared project
        directories, so a token written into the endpoint would travel with it.
        Only the host, and a port where one is given, are logged.
        """
        module = _load_arc_cli()
        logged = self._run_enabled_upload(
            module,
            {'enabled': True, 'url': 'https://tckdb_user:s3cr3t-token@tckdb.example.invalid:8443/api?key=abc'},
        )
        self.assertIn('tckdb.example.invalid:8443', logged)
        for secret in ('s3cr3t-token', 'tckdb_user', '@', 'key=abc', '/api'):
            self.assertNotIn(secret, logged)

    def test_the_destination_helper_reports_only_the_host(self):
        """Direct coverage of every shape the ``tckdb`` block can state a target in."""
        module = _load_arc_cli()
        cases = (
            ({'url': 'https://user:token@host.example:8443/p?q=1#f'}, 'host.example:8443'),
            ({'url': 'https://host.example'}, 'host.example'),
            ({'url': 'host.example'}, 'host.example'),
            ({'host': 'http://u:p@host.example'}, 'host.example'),
            ({'url': ''}, 'the configured endpoint'),
            ({'url': None}, 'the configured endpoint'),
            ({'url': 3}, 'the configured endpoint'),
            ({}, 'the configured endpoint'),
        )
        for settings, expected in cases:
            with self.subTest(settings=settings):
                self.assertEqual(module._tckdb_log_destination(settings), expected)

    def test_the_missing_package_warning_names_the_canonical_source(self):
        """The adapter is not on PyPI, so the warning must not invite a guessed install.

        ``pip install tckdb-arc`` would fetch an unrelated project; the warning
        names the repository the adapter actually comes from and says so.
        """
        module = _load_arc_cli()
        with patch.dict(sys.modules, {'tckdb_arc': None}), \
                patch.object(module.logger, 'warning') as warning:
            module.run_tckdb_upload({'enabled': True}, '/project')
        logged = self._rendered(warning)
        self.assertIn('https://github.com/calvinp0/tckdb-adapters', logged)
        self.assertIn('not published on PyPI', logged)

    def test_dropping_the_tckdb_block_before_arc_is_announced(self):
        """The block never reaches restart.yml, so a restarted run silently uploads nothing.

        ``ARC`` neither accepts nor records a ``tckdb`` key, which is what keeps
        any credential the block carries out of a file written into the project
        directory. The run log has to say so, or the absence of an upload after
        a restart looks like a failure with no trace.
        """
        module = _load_arc_cli()
        arc_object = MagicMock(project_directory='/project')
        with patch.object(module, 'ARC', return_value=arc_object) as arc_class, \
                patch.object(module, 'read_yaml_file',
                             return_value={'project': 'p', 'tckdb': {'enabled': True}}), \
                patch.object(module, 'parse_command_line_arguments',
                             return_value=MagicMock(file='/project/input.yml',
                                                    debug=False, quiet=False)), \
                patch.object(module, 'run_tckdb_upload'), \
                patch.object(module.logger, 'info') as info:
            module.main()
        self.assertNotIn('tckdb', arc_class.call_args.kwargs)
        self.assertIn('restart.yml', self._rendered(info))

    def test_no_tckdb_block_means_no_announcement(self):
        module = _load_arc_cli()
        arc_object = MagicMock(project_directory='/project')
        with patch.object(module, 'ARC', return_value=arc_object), \
                patch.object(module, 'read_yaml_file', return_value={'project': 'p'}), \
                patch.object(module, 'parse_command_line_arguments',
                             return_value=MagicMock(file='/project/input.yml',
                                                    debug=False, quiet=False)), \
                patch.object(module.logger, 'info') as info:
            module.main()
        self.assertNotIn('restart.yml', self._rendered(info))

    def test_missing_standalone_package_logs_once_and_is_a_noop(self):
        module = _load_arc_cli()
        with patch.dict(sys.modules, {'tckdb_arc': None}), patch.object(module.logger, 'warning') as warning:
            module.run_tckdb_upload({'enabled': True}, '/project')
            module.run_tckdb_upload({'enabled': True}, '/project')
        warning.assert_called_once()
        self.assertIn('continuing without upload', self._rendered(warning))

    def test_internal_dependency_import_error_is_not_hidden(self):
        module = _load_arc_cli()
        package = types.ModuleType('tckdb_arc')
        package.__path__ = []
        adapter_module = types.ModuleType('tckdb_arc.adapter')
        adapter_module.__getattr__ = lambda name: (_ for _ in ()).throw(
            ModuleNotFoundError("No module named 'missing_dependency'", name='missing_dependency')
        )
        with patch.dict(sys.modules, {
            'tckdb_arc': package,
            'tckdb_arc.adapter': adapter_module,
        }):
            with self.assertRaisesRegex(ModuleNotFoundError, 'missing_dependency'):
                module.run_tckdb_upload({'enabled': True}, '/project')

    def test_non_mapping_tckdb_entry_is_refused_not_raised(self):
        """``tckdb: true`` in an input file must not end the run with an AttributeError.

        The value under the ``tckdb`` key is whatever the user wrote. A bare
        ``true`` is the obvious mistake, and reaching ``.get`` on it would crash
        a finished multi-day run after its results are already on disk.
        """
        module = _load_arc_cli()
        for settings in (True, 'https://example.invalid', 3, ['enabled']):
            with self.subTest(settings=settings):
                with patch.dict(sys.modules, {'tckdb_arc': None}), \
                        patch.object(module.logger, 'warning') as warning:
                    module.run_tckdb_upload(settings, '/project')
                warning.assert_called_once()
                self.assertIn('not a settings block', self._rendered(warning))

    def test_an_upload_failure_does_not_fail_the_finished_run(self):
        """An adapter that raises is logged, not propagated out of ``main``.

        By the time the upload runs, the ARC results are written. Letting a
        ``ConnectionError`` — or an import error inside the adapter — escape
        turns a completed run into a non-zero exit and hides that fact.
        """
        module = _load_arc_cli()
        arc_object = MagicMock(project_directory='/project')
        with patch.object(module, 'ARC', return_value=arc_object), \
                patch.object(module, 'read_yaml_file',
                             return_value={'project': 'p', 'tckdb': {'enabled': True}}), \
                patch.object(module, 'parse_command_line_arguments',
                             return_value=MagicMock(file='/project/input.yml',
                                                    debug=False, quiet=False)), \
                patch.object(module, 'run_tckdb_upload',
                             side_effect=ConnectionError('endpoint refused')), \
                patch.object(module.logger, 'error') as error:
            module.main()
        arc_object.execute.assert_called_once()
        error.assert_called_once()
        self.assertIn('endpoint refused', str(error.call_args))

    def test_enabled_config_dispatches_standalone_sweep(self):
        module = _load_arc_cli()
        config = object()
        config_type = MagicMock()
        config_type.from_dict.return_value = config
        adapter_type = MagicMock()
        adapter = adapter_type.return_value
        sweep = MagicMock()

        package = types.ModuleType('tckdb_arc')
        package.__path__ = []
        adapter_module = types.ModuleType('tckdb_arc.adapter')
        adapter_module.TCKDBAdapter = adapter_type
        config_module = types.ModuleType('tckdb_arc.config')
        config_module.TCKDBConfig = config_type
        sweep_module = types.ModuleType('tckdb_arc.sweep')
        sweep_module.run_upload_sweep = sweep
        with patch.dict(sys.modules, {
            'tckdb_arc': package,
            'tckdb_arc.adapter': adapter_module,
            'tckdb_arc.config': config_module,
            'tckdb_arc.sweep': sweep_module,
        }):
            module.run_tckdb_upload({'enabled': True}, '/project')

        config_type.from_dict.assert_called_once_with({'enabled': True})
        adapter_type.assert_called_once_with(config, project_directory='/project')
        sweep.assert_called_once_with(
            adapter=adapter,
            project_directory='/project',
            tckdb_config=config,
        )


class TestInvalidInputReporting(unittest.TestCase):
    """Tests that a malformed input file is reported through the validation seam, not as a traceback."""

    def _run_main_on(self, content: str) -> str:
        """
        Write ``content`` to an input file, run ``main()`` on it, and return what reached stderr.

        Args:
            content (str): The YAML text to write as the ARC input file.

        Returns:
            str: Everything ``main()`` printed to stderr before exiting.
        """
        module = _load_arc_cli()
        with tempfile.TemporaryDirectory() as directory:
            input_file = os.path.join(directory, 'input.yml')
            with open(input_file, 'w') as f:
                f.write(content)
            stderr = io.StringIO()
            with patch.object(sys, 'argv', ['ARC.py', input_file]), \
                    contextlib.redirect_stderr(stderr), \
                    self.assertRaises(SystemExit) as context:
                module.main()
        self.assertEqual(context.exception.code, 1)
        return stderr.getvalue()

    def test_a_missing_project_name_exits_one_instead_of_raising(self):
        """A missing 'project' is a validation error like any other, not an uncaught ValueError."""
        stderr = self._run_main_on('species:\n  - label: H2\n    smiles: "[H][H]"\n')
        self.assertIn('Invalid ARC input file', stderr)
        self.assertIn('project', stderr)

    def test_an_unknown_top_level_key_exits_one(self):
        """The same seam reports a typo'd top-level key, which is what the missing-project path joins."""
        stderr = self._run_main_on('project: test\nprojcet_directory: /tmp\n')
        self.assertIn('Invalid ARC input file', stderr)
        self.assertIn('projcet_directory', stderr)

    def test_a_non_string_key_exits_one(self):
        """A non-string top-level key is reported through the validation seam, not as a TypeError."""
        stderr = self._run_main_on('project: test\n1: x\n')
        self.assertIn('Invalid ARC input file', stderr)


READYZ_RETRY = 'TCKDB /readyz not ready (attempt 1/5); retrying in 2.0s.'
READYZ_GAVE_UP = ('TCKDB server was not ready after 5 attempts; payloads were written to '
                  '/project/tckdb_payloads. Re-run the upload once it is up.')


def _emit_a_failed_preflight(**kwargs):
    """Log the records ``tckdb_arc`` logs when its readiness preflight gives up."""
    logging.getLogger('tckdb_arc.adapter').info(READYZ_RETRY)
    logging.getLogger('tckdb_arc').warning(READYZ_GAVE_UP)


class TestTCKDBLogRouting(unittest.TestCase):
    """The ``tckdb_arc`` records reach ``arc.log`` while the upload runs, and only then."""

    def setUp(self):
        arc_logger = get_logger()
        self.addCleanup(self._restore_logger, arc_logger, list(arc_logger.handlers),
                        arc_logger.level, arc_logger.propagate)
        tckdb_logger = logging.getLogger('tckdb_arc')
        self.tckdb_state = (list(tckdb_logger.handlers), tckdb_logger.level, tckdb_logger.propagate)
        self.addCleanup(self._restore_logger, tckdb_logger, *self.tckdb_state)
        self.root_stream = io.StringIO()
        root_handler = logging.StreamHandler(self.root_stream)
        logging.getLogger().addHandler(root_handler)
        self.addCleanup(logging.getLogger().removeHandler, root_handler)
        self.project = tempfile.mkdtemp(prefix='arc_tckdb_log_routing_')
        self.addCleanup(shutil.rmtree, self.project, ignore_errors=True)
        self.log_file = os.path.join(self.project, 'arc.log')
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        with patch('sys.stdout', self.stdout):
            initialize_log(log_file=self.log_file, project='tckdb_log_routing')

    @staticmethod
    def _restore_logger(named_logger, handlers, level, propagate):
        """Put back a logger's handlers, level and propagation, closing handlers this test opened."""
        for handler in list(named_logger.handlers):
            named_logger.removeHandler(handler)
            if handler not in handlers:
                handler.close()
        for handler in handlers:
            named_logger.addHandler(handler)
        named_logger.setLevel(level)
        named_logger.propagate = propagate

    def _read_log(self) -> str:
        with open(self.log_file, 'r') as f:
            return f.read()

    def _tckdb_logger_state(self):
        tckdb_logger = logging.getLogger('tckdb_arc')
        return list(tckdb_logger.handlers), tckdb_logger.level, tckdb_logger.propagate

    def _upload(self, sweep_side_effect):
        """Run an enabled upload whose stubbed sweep has ``sweep_side_effect``."""
        module = _load_arc_cli()
        modules = {
            'tckdb_arc': MagicMock(),
            'tckdb_arc.adapter': MagicMock(TCKDBAdapter=MagicMock()),
            'tckdb_arc.config': MagicMock(TCKDBConfig=MagicMock()),
            'tckdb_arc.sweep': MagicMock(run_upload_sweep=MagicMock(side_effect=sweep_side_effect)),
        }
        with patch.dict(sys.modules, modules), patch('sys.stderr', self.stderr):
            module.run_tckdb_upload({'enabled': True}, self.project)

    def test_adapter_records_are_written_to_arc_log_once(self):
        self._upload(_emit_a_failed_preflight)
        log = self._read_log()
        self.assertIn(READYZ_RETRY, log)
        self.assertIn(f'Warning: {READYZ_GAVE_UP}', log)
        self.assertEqual(self.stdout.getvalue().count(READYZ_GAVE_UP), 1)
        self.assertNotIn(READYZ_GAVE_UP, self.stderr.getvalue())
        self.assertNotIn(READYZ_GAVE_UP, self.root_stream.getvalue())

    def test_routing_ends_with_the_upload(self):
        self._upload(_emit_a_failed_preflight)
        self.assertEqual(self._tckdb_logger_state(), self.tckdb_state)
        with patch('sys.stderr', io.StringIO()):
            logging.getLogger('tckdb_arc.adapter').warning('logged after the upload returned')
        self.assertNotIn('logged after the upload returned', self._read_log())

    def test_routing_ends_when_the_upload_raises(self):
        def fail(**kwargs):
            _emit_a_failed_preflight()
            raise ConnectionError('endpoint refused')

        with self.assertRaises(ConnectionError):
            self._upload(fail)
        self.assertIn(READYZ_GAVE_UP, self._read_log())
        self.assertEqual(self._tckdb_logger_state(), self.tckdb_state)


@pytest.mark.parametrize('started_in', ['inputs', 'start'])
@pytest.mark.parametrize('stated, expected', [('runs/p', 'inputs/runs/p'), ('./p', 'inputs/p'), ('../p', 'p'),
                                              ('.', 'inputs')])
def test_a_relative_project_directory_is_counted_from_the_input_file(monkeypatch, tmp_path, started_in, stated,
                                                                     expected):
    """Test that a relative project directory is counted from the input file, wherever ARC is started"""
    module = _load_arc_cli()
    _stop_arc_at_its_log(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path / started_in)
    assert _run_main(module, monkeypatch, tmp_path, stated) == str(tmp_path / expected)
    assert (tmp_path / expected).is_dir()
    assert os.listdir(tmp_path / 'start') == []


def test_a_project_directory_with_a_tilde_is_in_the_home_folder(monkeypatch, tmp_path):
    """Test that a project directory below ``~`` is in the home folder, and no folder is named ``~``"""
    module = _load_arc_cli()
    _stop_arc_at_its_log(monkeypatch, tmp_path)
    _patch_home(monkeypatch, tmp_path)
    assert _run_main(module, monkeypatch, tmp_path, '~/runs/p') == str(tmp_path / 'home' / 'runs' / 'p')
    assert (tmp_path / 'home' / 'runs' / 'p').is_dir()
    assert os.listdir(tmp_path / 'start') == []
    assert os.listdir(tmp_path / 'inputs') == ['input.yml']


def test_a_project_with_a_relative_directory_restarts_in_its_own_folder(monkeypatch, tmp_path):
    """Test that the saved paths of a project with a relative directory name its files in a restart started there"""
    module = _load_arc_cli()
    _stop_arc_at_its_log(monkeypatch, tmp_path)
    project_directory = _run_main(module, monkeypatch, tmp_path, 'runs/p')
    job = MockAdapter(project='p', project_directory=project_directory, job_type='opt', job_num=1, job_name='opt_a1',
                      level=Level(method='CCMockSD(T)', basis='cc-pVmockZ'), testing=True,
                      species=[ARCSpecies(label='O', xyz=['O 0 0 1'], multiplicity=3)])
    for path in [job.local_path_to_output_file, job.local_path_to_check_file]:
        with open(path, 'w') as f:
            f.write('a result')
    save_yaml_file(path=os.path.join(project_directory, 'restart.yml'),
                   content={'output': {'O': {'paths': {'geo': job.local_path_to_output_file}}},
                            'species': [{'label': 'O', 'checkfile': job.local_path_to_check_file}]})
    monkeypatch.chdir(project_directory)
    content = read_yaml_file(path='restart.yml', project_directory=os.getcwd())
    assert os.path.isfile(content['output']['O']['paths']['geo'])
    assert os.path.isfile(content['species'][0]['checkfile'])


def test_a_project_directory_of_an_unknown_user_is_refused(monkeypatch, tmp_path):
    """Test that ARC.py and ARC name a user without a home folder, and make no folder"""
    module = _load_arc_cli()
    _stop_arc_at_its_log(monkeypatch, tmp_path)
    with pytest.raises(InputError, match='~no_such_user_x/p'):
        _run_main(module, monkeypatch, tmp_path, '~no_such_user_x/p')
    with pytest.raises(InputError, match='~no_such_user_x/p'):
        arc.main.ARC(project='p', project_directory='~no_such_user_x/p')
    assert os.listdir(tmp_path / 'start') == []
    assert os.listdir(tmp_path / 'inputs') == ['input.yml']


@pytest.mark.parametrize('stated, expected', [('runs/p', 'start/runs/p'), ('~/p', 'home/p'),
                                              ('', 'arc/Projects/p')])
def test_the_project_directory_given_to_arc_becomes_absolute(monkeypatch, tmp_path, stated, expected):
    """Test that ARC counts a relative project directory from the current folder, and an empty one as not given"""
    _stop_arc_at_its_log(monkeypatch, tmp_path)
    monkeypatch.setattr(arc.main, 'ARC_PATH', str(tmp_path / 'arc'))
    if stated.startswith('~'):
        _patch_home(monkeypatch, tmp_path)
    with pytest.raises(_StoppedAtLog) as stopped:
        arc.main.ARC(project='p', project_directory=stated)
    assert stopped.value.args[0] == str(tmp_path / expected)
    assert (tmp_path / expected).is_dir()


@pytest.mark.parametrize('stated', ['real/p', 'real/p/', 'link/p'])
def test_an_absolute_project_directory_is_kept(monkeypatch, tmp_path, stated):
    """Test that an absolute project directory stays the same folder, and a symbolic link in it is kept"""
    module = _load_arc_cli()
    _stop_arc_at_its_log(monkeypatch, tmp_path)
    (tmp_path / 'real').mkdir()
    (tmp_path / 'link').symlink_to(tmp_path / 'real')
    project_directory = _run_main(module, monkeypatch, tmp_path, f'{tmp_path}/{stated}')
    assert project_directory.rstrip('/') == f'{tmp_path}/{stated}'.rstrip('/')
    assert (tmp_path / 'real' / 'p').is_dir()


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
