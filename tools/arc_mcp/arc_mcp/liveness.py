"""
Decide whether an ARC run is live for a project directory, and hold the lock that keeps a second
run from starting in it.

Two sources are used. The lock file ``<project>/.arc_mcp.lock`` is written by this server when it
starts a run and removed by the runner when that run ends. ARC itself writes no lock, so a run
started from the shell is found by scanning ``/proc`` for a live ``ARC.py`` process whose input
file resolves into the project directory.

Every read or write of the lock file happens while holding an exclusive ``flock`` on the project
directory, so the check, the create, the ``/proc`` re-check and the spawn form one critical
section across threads and processes.
"""

import datetime
import fcntl
import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

LOCK_NAME = '.arc_mcp.lock'
ARC_SCRIPT = 'ARC.py'
DIR_LOCK_WAIT = 10.0
UNREADABLE_LOCK_NOTE = ('A lock exists that this user cannot read: it may belong to another user\'s run, so it '
                        'counts as live and is never removed by this server. If that run has ended, its owner '
                        'removes the lock.')
PROC_UNAVAILABLE_NOTE = ('The process scan is unavailable (/proc cannot be read), so only the lock was checked: '
                         'a run started outside this server would not be seen.')


class LiveRun(Exception):
    """A run is live for the project directory, so a new one must not start."""

    def __init__(self, message: str, live_by: str, detail: dict):
        super().__init__(message)
        self.live_by = live_by
        self.detail = detail


class DirectoryBusy(Exception):
    """The project directory's flock was not free within the wait time."""


@dataclass
class ProcScan:
    """The result of scanning /proc for ARC.py processes of one project directory."""
    available: bool
    pids: list[int] = field(default_factory=list)
    unresolved: list[int] = field(default_factory=list)
    note: str = ''

    def as_dict(self) -> dict:
        """
        Get the scan as a reply fragment.

        Returns:
            dict: The scan.
        """
        out = {'available': self.available, 'pids': self.pids}
        if self.unresolved:
            out['unresolved_pids'] = self.unresolved
            out['unresolved_note'] = ('These ARC.py processes use a relative input path and their working directory '
                                      'cannot be read, so whether they run in this directory is unknown.')
        if self.note:
            out['note'] = self.note
        return out


def lock_path(project: Path) -> Path:
    """
    Get the lock file path of a project directory.

    Args:
        project (Path): The project directory.

    Returns:
        Path: The lock file path.
    """
    return Path(project) / LOCK_NAME


@contextmanager
def directory_flock(project: Path, wait: float = DIR_LOCK_WAIT) -> Iterator[None]:
    """
    Hold an exclusive flock on the project directory.

    Args:
        project (Path): The project directory.
        wait (float, optional): Seconds to wait for the flock before giving up.

    Yields:
        None
    """
    fd = os.open(project, os.O_RDONLY)
    try:
        deadline = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise DirectoryBusy(f'{project} is busy: another start, restart or status call holds it. '
                                        f'Try again in a few seconds.') from None
                time.sleep(0.05)
        yield
    finally:
        os.close(fd)


def read_proc_stat(pid: int, proc_root: str = '/proc') -> tuple[str, int] | None:
    """
    Read a process's state letter and start time from ``/proc/<pid>/stat``.

    Args:
        pid (int): The process id.
        proc_root (str, optional): The proc file system root.

    Returns:
        tuple[str, int] | None: The state letter and the start time (clock ticks since boot),
            or None if the file cannot be read.
    """
    try:
        text = Path(proc_root, str(pid), 'stat').read_text()
        fields = text[text.rindex(')') + 2:].split()
        return fields[0], int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def pid_alive(pid: int, start_time: int | None = None) -> bool:
    """
    Check whether a process is alive and is the same process that was recorded.

    Args:
        pid (int): The process id.
        start_time (int, optional): The recorded start time. A different start time means the
            pid was reused, so the recorded process is dead.

    Returns:
        bool: Whether the recorded process is alive. A zombie counts as dead.
    """
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # The process exists and belongs to another user, so it counts as live; the stat
        # check below still tells a zombie or a reused pid.
        pass
    stat = read_proc_stat(pid)
    if stat is None:
        return True
    state, started = stat
    if state in ('Z', 'X'):
        return False
    return start_time is None or started == start_time


def read_lock(project: Path) -> dict | None:
    """
    Read a project's lock file.

    Args:
        project (Path): The project directory.

    Returns:
        dict | None: The lock content; ``{'unreadable': True}`` if this user may not read it
            (another user's lock is created 0o600); ``{'malformed': True}`` if it cannot be
            parsed; None if there is no lock.
    """
    try:
        text = lock_path(project).read_text()
    except FileNotFoundError:
        return None
    except PermissionError:
        return {'unreadable': True}
    except OSError:
        return {'malformed': True}
    try:
        content = json.loads(text)
    except ValueError:
        return {'malformed': True}
    if not isinstance(content, dict) or not isinstance(content.get('pid'), int):
        return {'malformed': True}
    return content


def lock_is_live(content: dict | None) -> bool:
    """
    Check whether a lock's recorded process is alive. A malformed lock is never live; a lock
    this user cannot read always is, since whose run it guards cannot be told.

    Args:
        content (dict): The lock content.

    Returns:
        bool: Whether the lock holds.
    """
    if not content or content.get('malformed'):
        return False
    if content.get('unreadable'):
        return True
    return pid_alive(content['pid'], content.get('start_time'))


def _lock_content(pid: int, kind: str, token: str) -> str:
    """Build the lock file text for a process."""
    stat = read_proc_stat(pid)
    return json.dumps({'pid': pid,
                       'start_time': stat[1] if stat else None,
                       'created': datetime.datetime.now().isoformat(timespec='seconds'),
                       'kind': kind,
                       'token': token})


def scan_proc(project: Path, proc_root: str = '/proc') -> ProcScan:
    """
    Find live ARC.py processes whose input file resolves into a project directory.

    The input file argument is joined to the process's working directory when relative, and
    its directory is compared with the project directory as resolved paths, never as strings,
    so ``/a/b`` does not match a run in ``/a/b2``.

    Args:
        project (Path): The project directory.
        proc_root (str, optional): The proc file system root.

    Returns:
        ProcScan: The matching pids, the pids that could not be resolved, and whether the scan ran.
    """
    target = Path(os.path.realpath(project))
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return ProcScan(available=False, note=PROC_UNAVAILABLE_NOTE)
    scan = ProcScan(available=True)
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            raw = Path(proc_root, entry, 'cmdline').read_bytes()
        except OSError:
            continue
        args = [os.fsdecode(a) for a in raw.split(b'\0') if a]
        input_file = arc_input_argument(args)
        if input_file is None:
            continue
        if not os.path.isabs(input_file):
            try:
                cwd = os.readlink(os.path.join(proc_root, entry, 'cwd'))
            except OSError:
                scan.unresolved.append(int(entry))
                continue
            input_file = os.path.join(cwd, input_file)
        if Path(os.path.realpath(os.path.dirname(input_file))) == target:
            scan.pids.append(int(entry))
    scan.pids.sort()
    scan.unresolved.sort()
    return scan


def arc_input_argument(args: list[str]) -> str | None:
    """
    Get the input file argument of an ``ARC.py`` command line.

    Args:
        args (list[str]): The command line, program first.

    Returns:
        str | None: The first argument after ``ARC.py`` that is not an option, or None if this
            is not an ARC.py command line.
    """
    for index, arg in enumerate(args):
        if os.path.basename(arg) == ARC_SCRIPT:
            for rest in args[index + 1:]:
                if not rest.startswith('-'):
                    return rest
            return None
    return None


def live_state(project: Path, proc_root: str = '/proc', clear_stale: bool = False) -> dict:
    """
    Report whether a run is live for a project directory, and from which source.

    Args:
        project (Path): The project directory.
        proc_root (str, optional): The proc file system root.
        clear_stale (bool, optional): Remove a lock whose process is dead.

    Returns:
        dict: ``live``, ``live_by`` ('lock', 'proc' or 'none'), ``lock``, ``stale_lock_removed``
            and ``proc_scan``.
    """
    removed = False
    with directory_flock(project):
        lock = read_lock(project)
        lock_live = lock_is_live(lock)
        if lock is not None and not lock_live and clear_stale:
            lock_path(project).unlink(missing_ok=True)
            removed = True
    scan = scan_proc(project, proc_root)
    live_by = 'lock' if lock_live else 'proc' if scan.pids else 'none'
    state = {'live': live_by != 'none',
             'live_by': live_by,
             'lock': _public_lock(lock, lock_live),
             'stale_lock_removed': removed,
             'proc_scan': scan.as_dict()}
    if lock is not None and lock.get('unreadable'):
        state['live_note'] = UNREADABLE_LOCK_NOTE
    elif live_by == 'none' and not scan.available:
        state['live_note'] = ('No lock is held, but the process scan could not run, '
                              'so a run started outside this server cannot be ruled out.')
    return state


def _public_lock(lock: dict | None, live: bool) -> dict | None:
    """Get the lock fields worth reporting."""
    if lock is None:
        return None
    if lock.get('malformed'):
        return {'malformed': True, 'live': False}
    if lock.get('unreadable'):
        return {'unreadable': True, 'live': True}
    return {'pid': lock['pid'], 'created': lock.get('created'), 'kind': lock.get('kind'), 'live': live}


class RunLock:
    """
    The critical section that starts one run in a project directory.

    On entry, under the directory flock: refuse if a live lock is held, replace a dead one,
    create the lock with ``O_CREAT|O_EXCL``, then re-check ``/proc`` now that the lock is held.
    The caller spawns the run inside the ``with`` block and calls ``set_owner``. On an exception
    inside the block the lock is removed. The directory flock is held until the block ends, so a
    runner that exits at once cannot remove the lock before it names the runner.
    """

    def __init__(self, project: Path, kind: str, proc_root: str = '/proc', wait: float = DIR_LOCK_WAIT):
        self.project = Path(project)
        self.kind = kind
        self.proc_root = proc_root
        self.wait = wait
        self.token = uuid.uuid4().hex
        self.replaced: dict | None = None
        self.scan: ProcScan | None = None
        self._flock = None

    def __enter__(self) -> 'RunLock':
        self._flock = directory_flock(self.project, self.wait)
        self._flock.__enter__()
        try:
            self._acquire()
        except BaseException:
            try:
                self.release()
            finally:
                self._flock.__exit__(None, None, None)
            raise
        return self

    def _acquire(self) -> None:
        """Take the lock file and re-check /proc; raise LiveRun if a run is live."""
        path = lock_path(self.project)
        existing = read_lock(self.project)
        if existing is not None and existing.get('unreadable'):
            raise LiveRun(f'A lock exists in {self.project} that this user cannot read ({path}); it may belong '
                          f'to another user\'s run, so this server does not start one. If that run has ended, '
                          f'its owner removes the lock.', 'lock', {'unreadable': True})
        if existing is not None:
            if lock_is_live(existing):
                raise LiveRun(f'A run started by this server is live in {self.project} '
                              f'(pid {existing["pid"]}).', 'lock', _public_lock(existing, True))
            path.unlink(missing_ok=True)
            self.replaced = _public_lock(existing, False)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            raise LiveRun(f'{path} was created by another process at the same moment.', 'lock', {}) from None
        with os.fdopen(fd, 'w') as handle:
            handle.write(_lock_content(os.getpid(), self.kind, self.token))
        self.scan = scan_proc(self.project, self.proc_root)
        if self.scan.pids:
            path.unlink(missing_ok=True)
            raise LiveRun(f'An ARC.py process is already running in {self.project} '
                          f'(pid {", ".join(map(str, self.scan.pids))}).', 'proc', self.scan.as_dict())

    def set_owner(self, pid: int) -> None:
        """
        Rewrite the lock so that it names the runner process.

        Args:
            pid (int): The runner's process id.
        """
        lock_path(self.project).write_text(_lock_content(pid, self.kind, self.token))

    def release(self) -> None:
        """Remove the lock if it is still the one this object wrote."""
        content = read_lock(self.project)
        if content and content.get('token') == self.token:
            lock_path(self.project).unlink(missing_ok=True)

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is not None:
                self.release()
        finally:
            self._flock.__exit__(None, None, None)


def release_if_owner(project: Path, pid: int) -> bool:
    """
    Remove a project's lock if it names a given process. Used by the runner when ARC exits.

    Args:
        project (Path): The project directory.
        pid (int): The process id that must own the lock.

    Returns:
        bool: Whether the lock was removed.
    """
    with directory_flock(project, wait=60.0):
        content = read_lock(project)
        if content and not content.get('malformed') and content.get('pid') == pid:
            lock_path(project).unlink(missing_ok=True)
            return True
    return False
