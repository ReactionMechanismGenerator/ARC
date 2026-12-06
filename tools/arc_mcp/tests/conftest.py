"""
Shared fixtures: a finished ARC project, a fake ARC.py that sleeps and writes files, and a fake
/proc tree.
"""

import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from arc_mcp.tools import ServerConfig

DATA = Path(__file__).parent / 'data'

FAKE_ARC = textwrap.dedent('''\
    """A stand-in for ARC.py: records its argv and environment variable names, prints, sleeps, exits."""
    import json, os, sys, time
    input_file = sys.argv[1]
    project = os.path.dirname(os.path.abspath(input_file))
    seconds, exit_code, quiet = 0.0, 0, False
    with open(input_file) as handle:
        for line in handle:
            if line.startswith('fake_sleep:'):
                seconds = float(line.split(':', 1)[1])
            if line.startswith('fake_exit:'):
                exit_code = int(line.split(':', 1)[1])
            if line.startswith('fake_quiet:'):
                quiet = bool(int(line.split(':', 1)[1]))
    with open(os.path.join(project, 'fake_arc_record.json'), 'w') as handle:
        json.dump({'argv': sys.argv, 'cwd': os.getcwd(), 'env_names': sorted(os.environ), 'pid': os.getpid()}, handle)
    print('fake ARC started', flush=True)
    if not quiet:
        print('fake ARC warning', file=sys.stderr, flush=True)
    with open(os.path.join(project, 'arc.log'), 'a') as handle:
        handle.write('fake ARC execution initiated\\n')
    time.sleep(seconds)
    with open(os.path.join(project, 'fake_arc_done'), 'w') as handle:
        handle.write('done')
    if exit_code:
        print('ValueError: fake ARC refused this input at init', file=sys.stderr, flush=True)
    sys.exit(exit_code)
    ''')


def wait_for(condition, timeout: float = 15.0, step: float = 0.05) -> bool:
    """
    Wait until a condition holds.

    Args:
        condition: A callable returning a truthy value when done.
        timeout (float, optional): Seconds to wait.
        step (float, optional): Seconds between checks.

    Returns:
        bool: Whether the condition held before the timeout.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(step)
    return bool(condition())


@pytest.fixture
def finished_project(tmp_path) -> Path:
    """A copy of the finished project fixture."""
    target = tmp_path / 'finished_project'
    shutil.copytree(DATA / 'finished_project', target)
    return target


@pytest.fixture
def fake_arc_py(tmp_path) -> Path:
    """A fake ARC.py script."""
    path = tmp_path / 'fake_arc' / 'ARC.py'
    path.parent.mkdir()
    path.write_text(FAKE_ARC)
    return path


def make_project(root: Path, name: str, sleep: float = 0.0, restart: bool = False, exit_code: int = 0) -> Path:
    """
    Make a small project directory for the fake ARC.py.

    Args:
        root (Path): The parent directory.
        name (str): The directory name.
        sleep (float, optional): How long the fake ARC.py sleeps.
        restart (bool, optional): Also write a restart.yml.
        exit_code (int, optional): The exit code of the fake ARC.py.

    Returns:
        Path: The project directory.
    """
    project = root / name
    project.mkdir(parents=True)
    text = f'project: {name}\nfake_sleep: {sleep}\nfake_exit: {exit_code}\n'
    (project / 'input.yml').write_text(text)
    if restart:
        (project / 'restart.yml').write_text(text + 'output: {}\nrunning_jobs: {}\n')
    return project


@pytest.fixture
def act_cfg(fake_arc_py) -> ServerConfig:
    """A server configuration that allows runs of the fake ARC.py."""
    return ServerConfig(allow_runs=True, arc_py=fake_arc_py, python=sys.executable)


@pytest.fixture
def spawned():
    """Collect processes a test starts, and kill any still alive at the end."""
    pids: list[int] = []
    yield pids
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                # The process is already gone, or is not this user's to kill: nothing left to clean up.
                pass


def start_shell_fake(fake_arc_py: Path, input_file: Path, cwd: Path, relative: bool = False) -> subprocess.Popen:
    """
    Start the fake ARC.py as a shell user would, without this server.

    Args:
        fake_arc_py (Path): The fake ARC.py.
        input_file (Path): Its input file.
        cwd (Path): The working directory.
        relative (bool, optional): Pass the input file relative to cwd.

    Returns:
        subprocess.Popen: The process.
    """
    argument = os.path.relpath(input_file, cwd) if relative else str(input_file)
    return subprocess.Popen([sys.executable, str(fake_arc_py), argument], cwd=cwd,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def make_fake_proc(root: Path, processes: dict[int, tuple[list[str], str | None]]) -> Path:
    """
    Build a fake /proc tree.

    Args:
        root (Path): Where to build it.
        processes (dict): pid -> (argv, cwd or None for an unreadable cwd).

    Returns:
        Path: The fake proc root.
    """
    proc = root / 'proc'
    proc.mkdir()
    (proc / 'self').mkdir()
    for pid, (argv, cwd) in processes.items():
        entry = proc / str(pid)
        entry.mkdir()
        (entry / 'cmdline').write_bytes(b'\0'.join(a.encode() for a in argv) + b'\0')
        if cwd is not None:
            os.symlink(cwd, entry / 'cwd')
    return proc
