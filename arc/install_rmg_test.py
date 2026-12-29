#!/usr/bin/env python3
# encoding: utf-8

"""
Tests for the package-mode conda spec built by devtools/install_rmg.sh.

The script is run with ``--print-spec`` (no conda needed), or against a stub ``conda`` on PATH.
No real conda environment is created, read, or modified.
"""

import os
import re
import shutil
import stat
import subprocess
import tempfile
import textwrap
import unittest

from arc.common import ARC_PATH


SCRIPT = os.path.join(ARC_PATH, 'devtools', 'install_rmg.sh')

# Where a getopt that accepts --long may live (macOS /usr/bin has BSD getopt).
GETOPT_CANDIDATES = ('/usr/bin', '/bin',
                     '/opt/homebrew/opt/gnu-getopt/bin',   # Homebrew on Apple silicon
                     '/usr/local/opt/gnu-getopt/bin')      # Homebrew on Intel macOS


def gnu_getopt_dir() -> str | None:
    """
    Find a directory whose ``getopt`` accepts the long options the installer uses.

    Returns:
        str | None: The first candidate directory whose ``getopt`` parses ``--long``, or ``None``
                    if none of them does.
    """
    for directory in GETOPT_CANDIDATES:
        binary = os.path.join(directory, 'getopt')
        if not os.access(binary, os.X_OK):
            continue
        if subprocess.run([binary, '-o', 'a', '--long', 'alpha', '--', '--alpha'],
                          capture_output=True, text=True).returncode == 0:
            return directory
    return None


GETOPT_DIR = gnu_getopt_dir()
BASE_PATH = '/usr/bin:/bin' if GETOPT_DIR in (None, '/usr/bin', '/bin') else f'{GETOPT_DIR}:/usr/bin:/bin'
requires_gnu_getopt = unittest.skipIf(
    GETOPT_DIR is None,
    'no getopt supporting --long is available; the installer needs GNU getopt (macOS: brew install gnu-getopt)')


def run_script(args: list, extra_env: dict = None, path: str = BASE_PATH) -> subprocess.CompletedProcess:
    """
    Run install_rmg.sh in an allowlisted environment: no conda, no shell startup hooks, an empty HOME.

    Args:
        args (list): Command line arguments for the script.
        extra_env (dict, optional): Variables to add to the environment.
        path (str): The PATH the script sees.

    Returns:
        subprocess.CompletedProcess: The finished process.
    """
    with tempfile.TemporaryDirectory() as home:
        env = {'PATH': path, 'HOME': home, 'LC_ALL': 'C.UTF-8'}
        env.update(extra_env or {})
        return subprocess.run(['/bin/bash', '--noprofile', '--norc', SCRIPT] + args,
                              env=env, capture_output=True, text=True, timeout=60)


def print_spec(extra_env: dict = None, path: str = BASE_PATH) -> list:
    """
    Return the package-mode spec tokens the script prints.

    Args:
        extra_env (dict, optional): Variables to add to the environment.
        path (str): The PATH the script sees.

    Returns:
        list: One token per printed line.
    """
    result = run_script(['--print-spec'], extra_env=extra_env, path=path)
    assert result.returncode == 0, result.stderr
    return result.stdout.split()


def version_tuple(version: str) -> tuple:
    """
    Convert a dotted version string into a tuple of ints.

    Args:
        version (str): A version such as '0.9.41'.

    Returns:
        tuple: The integer components.
    """
    return tuple(int(part) for part in version.split('.'))


def write_stub_conda(stub_dir: str, python_version: str, rmg_version: str | None, list_fails: bool = False,
                     env_list_fails: bool = False, env_exists: bool = True) -> str:
    """
    Write a fake package manager that reports its environments and logs install/create calls.

    The stub is written as ``micromamba``, ``mamba`` and ``conda``, so the script picks it whichever
    frontend it looks for first, and never reaches a real one later on PATH.

    Args:
        stub_dir (str): Directory to write the stub into.
        python_version (str): The python version the fake rmg_env reports.
        rmg_version (str | None): The rmg version the fake rmg_env reports, or ``None`` for no rmg package.
        list_fails (bool): Whether ``conda list`` should fail, as for an unreadable env.
        env_list_fails (bool): Whether ``conda env list`` should fail, as for a broken conda config.
        env_exists (bool): Whether ``conda env list`` should list an rmg_env.

    Returns:
        str: The path of the call log the stub writes for install/create.
    """
    log = os.path.join(stub_dir, 'calls.log')
    stub = os.path.join(stub_dir, 'conda')
    with open(stub, 'w') as f:
        f.write(textwrap.dedent(f"""\
            #!/usr/bin/env bash
            if [[ "$1" == env && "$2" == list && "{str(env_list_fails).lower()}" == true ]]; then
                echo "CondaError: stub env list failure" >&2
                exit 1
            elif [[ "$1" == env && "$2" == list ]]; then
                echo "base      /fake/base"
                {'echo "rmg_env   /fake/base/envs/rmg_env"' if env_exists else ':'}
            elif [[ "$1" == list && "{str(list_fails).lower()}" == true ]]; then
                echo "EnvironmentLocationNotFound: stub failure" >&2
                exit 1
            elif [[ "$1" == list ]]; then
                echo "python    {python_version}   h0_cpython   conda-forge"
                {f'echo "rmg       {rmg_version}      py0          rmg"' if rmg_version else ':'}
            else
                echo "$@" >> "{log}"
            fi
            """))
    os.chmod(stub, os.stat(stub).st_mode | stat.S_IEXEC)
    for alias in ('micromamba', 'mamba'):
        os.symlink(stub, os.path.join(stub_dir, alias))
    return log


def write_stub_uname(stub_dir: str, platform: str) -> str:
    """
    Write a fake ``uname`` that prints a given platform.

    Args:
        stub_dir (str): Directory to write the stub into.
        platform (str): The text to print, as ``uname -sm`` spells it.

    Returns:
        str: A PATH that finds the stub first.
    """
    stub = os.path.join(stub_dir, 'uname')
    with open(stub, 'w') as f:
        f.write(f'#!/bin/sh\necho "{platform}"\n')
    os.chmod(stub, os.stat(stub).st_mode | stat.S_IEXEC)
    return f'{stub_dir}:{BASE_PATH}'


@requires_gnu_getopt
class TestInstallRmgSpec(unittest.TestCase):
    """
    Contains unit tests for the package-mode spec of install_rmg.sh.
    """

    def setUp(self):
        """Provide a per-test temporary directory for the stub uname."""
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_print_spec_exits_zero_without_conda(self):
        """Test that --print-spec runs with no conda frontend on PATH."""
        result = run_script(['--print-spec'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.strip())

    def test_package_spec_pins_rmg_4(self):
        """Test that the default spec pins one named build of rmg 4.0.0 on Linux x86_64."""
        tokens = print_spec(path=write_stub_uname(self.tmp, 'Linux x86_64'))
        self.assertEqual([t for t in tokens if t.startswith('rmg=')], ['rmg=4.0.0=py311h656b026_0'])

    def test_no_build_is_named_on_another_platform(self):
        """Test that the default spec pins only the version of rmg on a platform other than Linux x86_64."""
        for platform in ['Darwin arm64', 'Darwin x86_64', 'Linux aarch64']:
            with self.subTest(platform=platform):
                tokens = print_spec(path=write_stub_uname(self.tmp, platform))
                self.assertEqual([t for t in tokens if t.startswith('rmg=')], ['rmg=4.0.0'])

    def test_no_build_is_named_for_other_versions(self):
        """Test that a version of rmg other than 4.0.0 leaves the build of rmg open."""
        path = write_stub_uname(self.tmp, 'Linux x86_64')
        for rmg, python in [('9.9.9', '3.11'), ('3.3.0', '3.9'), ('4.1', '3.11'), ('4.0.1', '3.11'), ('40.0', '3.11')]:
            with self.subTest(rmg=rmg, python=python):
                tokens = print_spec({'RMG_VERSION': rmg, 'RMG_PYTHON_VERSION': python}, path=path)
                self.assertEqual([t for t in tokens if t.startswith('rmg=')], [f'rmg={rmg}'])

    def test_each_spelling_of_the_version_gets_the_named_build(self):
        """Test that every spelling of rmg 4.0.0 and of Python 3.11 pins the named build on Linux x86_64."""
        path = write_stub_uname(self.tmp, 'Linux x86_64')
        for rmg, python in [('4', '3.11'), ('4.0', '3.11'), ('4.0.0', '3.11.18')]:
            with self.subTest(rmg=rmg, python=python):
                tokens = print_spec({'RMG_VERSION': rmg, 'RMG_PYTHON_VERSION': python}, path=path)
                self.assertEqual([t for t in tokens if t.startswith('rmg=')], ['rmg=4.0.0=py311h656b026_0'])

    def test_another_python_is_refused_for_the_named_build(self):
        """Test that a Python other than 3.11 stops the script where the build is named, and only there."""
        log = write_stub_conda(self.tmp, python_version='3.11.18', rmg_version='4.0.0', env_exists=False)
        path = write_stub_uname(self.tmp, 'Linux x86_64')
        for rmg, python, args in [('4.0.0', '3.10', ['--print-spec']), ('4.0.0', '3.12', ['--print-spec']),
                                  ('4.0', '3.9', ['--print-spec']), ('4.0.0', '3.10', [])]:
            with self.subTest(rmg=rmg, python=python, args=args):
                result = run_script(args, extra_env={'RMG_VERSION': rmg, 'RMG_PYTHON_VERSION': python}, path=path)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                for text in ('py311h656b026_0', 'Python 3.11', python):
                    self.assertIn(text, result.stderr)
                self.assertEqual(result.stdout, '')
                self.assertFalse(os.path.isfile(log), 'conda install/create must not run')
        with self.subTest(platform='Darwin arm64'):
            tokens = print_spec({'RMG_VERSION': '4.0.0', 'RMG_PYTHON_VERSION': '3.10'},
                                path=write_stub_uname(self.tmp, 'Darwin arm64'))
            self.assertEqual([t for t in tokens if t.startswith('rmg=')], ['rmg=4.0.0'])

    def test_package_spec_pins_python_311(self):
        """Test that the default spec pins Python 3.11."""
        tokens = print_spec()
        self.assertIn('python=3.11', tokens)
        self.assertEqual(len([t for t in tokens if t.startswith('python=')]), 1)

    def test_package_spec_numdifftools_from_conda_forge(self):
        """Test that numdifftools comes from conda-forge at version 0.9.41 or later."""
        matches = [re.fullmatch(r'conda-forge::numdifftools>=([\d.]+)', t) for t in print_spec()]
        versions = [m.group(1) for m in matches if m]
        self.assertEqual(len(versions), 1)
        self.assertGreaterEqual(version_tuple(versions[0]), (0, 9, 41))
        self.assertEqual(len([t for t in print_spec() if 'numdifftools' in t]), 1)

    def test_rmg_version_override(self):
        """Test that RMG_VERSION and RMG_PYTHON_VERSION still override the defaults."""
        tokens = print_spec({'RMG_VERSION': '9.9.9', 'RMG_PYTHON_VERSION': '3.12'})
        self.assertIn('rmg=9.9.9', tokens)
        self.assertIn('python=3.12', tokens)
        self.assertNotIn('rmg=4.0.0', tokens)

    def test_spec_written_once(self):
        """Test that the package spec is defined in one place, so create and update cannot drift."""
        with open(SCRIPT) as f:
            text = f.read()
        self.assertEqual(text.count('"rmg=${RMG_BUILD:-$RMG_VERSION}"'), 1)
        self.assertEqual(text.count('py311h656b026_0'), 1)
        self.assertEqual(len(re.findall(r'numdifftools', text)), 1)

    def test_plain_dotted_overrides_are_accepted(self):
        """Test that the override check passes every version spelling the installer can re-recognize."""
        path = write_stub_uname(self.tmp, 'Darwin arm64')
        for version in ['4', '4.0', '4.0.0', '2026.1.0']:
            tokens = print_spec({'RMG_VERSION': version, 'RMG_PYTHON_VERSION': '3.11'}, path=path)
            self.assertEqual([t.split('=')[1] for t in tokens if t.startswith('rmg=')], [version])

    def test_rejects_override_syntax_it_cannot_recognize_later(self):
        """Test that a range or wildcard override is refused before anything is created."""
        for version in ['4.0.*', '>=4.0', '4.0|4.1', '4.0,<5', '~=4.0']:
            result = run_script(['--print-spec'], extra_env={'RMG_VERSION': version})
            self.assertNotEqual(result.returncode, 0, f'{version!r} was accepted: {result.stdout}')
            self.assertIn('RMG_VERSION must be a plain dotted version', result.stderr)
        result = run_script(['--print-spec'], extra_env={'RMG_PYTHON_VERSION': '3.11.*'})
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn('RMG_PYTHON_VERSION must be a plain dotted version', result.stderr)

    def test_source_mode_ignores_unused_pins(self):
        """Test that a source install is not refused over package pins it never uses.

        The script runs from a copy in a temporary tree, with failing stubs for every conda frontend
        and for git first on PATH, so no real environment or clone is ever reached.
        """
        for args in (['--source'], ['--pip'], ['--conda']):
            with tempfile.TemporaryDirectory() as tmp:
                devtools = os.path.join(tmp, 'ARC', 'devtools')
                os.makedirs(devtools)
                script = os.path.join(devtools, 'install_rmg.sh')
                shutil.copy(SCRIPT, script)
                stub_dir = os.path.join(tmp, 'stub')
                os.mkdir(stub_dir)
                log = os.path.join(tmp, 'calls.log')
                for name in ('micromamba', 'mamba', 'conda', 'git'):
                    stub = os.path.join(stub_dir, name)
                    with open(stub, 'w') as f:
                        f.write(f'#!/bin/sh\necho "{name} $*" >> "{log}"\nexit 1\n')
                    os.chmod(stub, os.stat(stub).st_mode | stat.S_IEXEC)
                env = {'PATH': f'{stub_dir}:{BASE_PATH}', 'HOME': tmp, 'LC_ALL': 'C.UTF-8',
                       'RMG_VERSION': '4.0.*'}
                result = subprocess.run(['/bin/bash', '--noprofile', '--norc', script] + args, env=env,
                                        capture_output=True, text=True, timeout=60)
                self.assertNotIn('must be a plain dotted version', result.stderr, args)
                self.assertIn('Starting RMG-Py installer', result.stdout, args)
                self.assertNotEqual(result.returncode, 0, args)
                with open(log) as f:
                    calls = f.read().splitlines()
                self.assertTrue(calls, args)
                self.assertTrue(all(c.startswith('git ') for c in calls), calls)

    def test_print_spec_checks_pins_in_source_mode(self):
        """Test that --print-spec still refuses a bad pin when combined with --source."""
        result = run_script(['--source', '--print-spec'], extra_env={'RMG_VERSION': '4.0.*'})
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn('RMG_VERSION must be a plain dotted version', result.stderr)

    def test_help_does_not_depend_on_a_valid_override(self):
        """Test that --help still prints with a bad override, so the user can read the rules."""
        result = run_script(['--help'], extra_env={'RMG_VERSION': '4.0.*'})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--print-spec', result.stdout)


@requires_gnu_getopt
class TestInstallRmgExistingEnv(unittest.TestCase):
    """
    Contains unit tests for updating an existing rmg_env or creating a new one, using a stub conda.
    """

    def setUp(self):
        """Provide a per-test temporary directory for the stub conda."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def test_refuses_env_on_other_python(self):
        """Test that an existing rmg_env on another python/rmg is refused, not changed in place."""
        log = write_stub_conda(self.tmp, python_version='3.9.23', rmg_version='3.3.0')
        result = run_script([], path=f'{self.tmp}:{BASE_PATH}')
        self.assertNotEqual(result.returncode, 0)
        output = result.stdout + result.stderr
        self.assertIn('env remove -n rmg_env', output)
        self.assertIn('3.9.23', output)
        self.assertFalse(os.path.isfile(log), 'conda install/create must not run')

    def test_source_built_env_points_to_source_mode(self):
        """Test that an existing rmg_env without an rmg package is refused with advice to use --source."""
        log = write_stub_conda(self.tmp, python_version='3.9.23', rmg_version=None)
        result = run_script([], path=f'{self.tmp}:{BASE_PATH}')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('has no rmg conda package', result.stderr)
        self.assertIn('make install-rmg RMG_ARGS=--source', result.stderr)
        self.assertNotIn('rmg=?', result.stderr)
        self.assertFalse(os.path.isfile(log), 'conda install/create must not run')

    def test_retry_command_reproduces_the_requested_versions(self):
        """Test that the printed retry command carries the requested version overrides."""
        write_stub_conda(self.tmp, python_version='3.11.18', rmg_version='4.0.0')
        result = run_script([], extra_env={'RMG_VERSION': '3.3.0', 'RMG_PYTHON_VERSION': '3.9'},
                            path=f'{self.tmp}:{BASE_PATH}')
        self.assertNotEqual(result.returncode, 0)
        retry = next((line for line in result.stderr.splitlines() if line.strip().endswith(f'bash {SCRIPT}')), None)
        self.assertIsNotNone(retry, result.stderr)
        self.assertIn('RMG_VERSION=3.3.0', retry)
        self.assertIn('RMG_PYTHON_VERSION=3.9', retry)

    def test_retry_command_runs_from_a_path_with_a_space(self):
        """Test that the printed retry command still runs when the script path contains a space."""
        script_dir = os.path.join(self.tmp, 'dir with space')
        os.mkdir(script_dir)
        script = os.path.join(script_dir, 'install_rmg.sh')
        shutil.copy(SCRIPT, script)
        stub_dir = os.path.join(self.tmp, 'stub')
        os.mkdir(stub_dir)
        write_stub_conda(stub_dir, python_version='3.11.18', rmg_version='4.0.0')
        with tempfile.TemporaryDirectory() as home:
            env = {'PATH': f'{stub_dir}:{BASE_PATH}', 'HOME': home, 'LC_ALL': 'C.UTF-8',
                   'RMG_VERSION': '3.3.0', 'RMG_PYTHON_VERSION': '3.9'}
            result = subprocess.run(['/bin/bash', '--noprofile', '--norc', script], env=env,
                                    capture_output=True, text=True, timeout=60)
            self.assertNotEqual(result.returncode, 0)
            retry = next((line.strip() for line in result.stderr.splitlines()
                          if line.strip().startswith('RMG_VERSION=')), None)
            self.assertIsNotNone(retry, result.stderr)
            env = {'PATH': BASE_PATH, 'HOME': home, 'LC_ALL': 'C.UTF-8'}
            rerun = subprocess.run(['/bin/bash', '--noprofile', '--norc', '-c', f'{retry} --print-spec'],
                                   env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(rerun.returncode, 0, rerun.stderr)
        self.assertIn('rmg=3.3.0', rerun.stdout.split())
        self.assertIn('python=3.9', rerun.stdout.split())

    def test_refuses_when_env_cannot_be_listed(self):
        """Test that a failed package listing aborts with its own error, not with removal advice."""
        log = write_stub_conda(self.tmp, python_version='3.11.18', rmg_version='4.0.0', list_fails=True)
        result = run_script([], path=f'{self.tmp}:{BASE_PATH}')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Could not list the packages in rmg_env', result.stderr)
        self.assertIn('stub failure', result.stderr)
        self.assertNotIn('env remove', result.stdout + result.stderr)
        self.assertFalse(os.path.isfile(log), 'conda install/create must not run')

    def test_refuses_when_envs_cannot_be_listed(self):
        """Test that a failed environment listing aborts, rather than creating over an env it could not see."""
        log = write_stub_conda(self.tmp, python_version='3.11.18', rmg_version='4.0.0', env_list_fails=True)
        result = run_script([], path=f'{self.tmp}:{BASE_PATH}')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('stub env list failure', result.stderr)
        self.assertFalse(os.path.isfile(log), 'conda install/create must not run')

    def test_updates_env_matching_short_override(self):
        """Test that a short override such as RMG_VERSION=4.0 accepts the 4.0.0 it installed."""
        log = write_stub_conda(self.tmp, python_version='3.11.18', rmg_version='4.0.0')
        result = run_script([], extra_env={'RMG_VERSION': '4.0'}, path=write_stub_uname(self.tmp, 'Darwin arm64'))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with open(log) as f:
            self.assertIn('rmg=4.0 ', f.read())

    def test_updates_env_matching_pin(self):
        """Test that an existing rmg_env already on the pin is updated with the pinned spec."""
        log = write_stub_conda(self.tmp, python_version='3.11.18', rmg_version='4.0.0')
        result = run_script([], path=f'{self.tmp}:{BASE_PATH}')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with open(log) as f:
            calls = f.read()
        self.assertIn('install -n rmg_env', calls)
        self.assertIn('rmg=4.0.0', calls)
        self.assertIn('python=3.11', calls)

    def test_update_names_the_build(self):
        """Test that an existing rmg_env on the default versions is updated to the named build of rmg."""
        log = write_stub_conda(self.tmp, python_version='3.11.18', rmg_version='4.0.0')
        result = run_script([], path=write_stub_uname(self.tmp, 'Linux x86_64'))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with open(log) as f:
            calls = f.read()
        self.assertTrue(calls.startswith('install -n rmg_env'), calls)
        self.assertIn('rmg=4.0.0=py311h656b026_0', calls.split())

    def test_a_new_install_names_the_build(self):
        """Test that a new rmg_env on the default versions is created with the named build of rmg."""
        log = write_stub_conda(self.tmp, python_version='3.11.18', rmg_version='4.0.0', env_exists=False)
        result = run_script([], path=write_stub_uname(self.tmp, 'Linux x86_64'))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with open(log) as f:
            calls = f.read()
        self.assertTrue(calls.startswith('create -n rmg_env'), calls)
        self.assertIn('rmg=4.0.0=py311h656b026_0', calls.split())


if __name__ == '__main__':
    unittest.main(testRunner=unittest.TextTestRunner(verbosity=2))
