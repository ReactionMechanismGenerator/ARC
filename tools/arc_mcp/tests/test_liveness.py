"""Tests for the live-run lock and the /proc scan."""

import json
import os
import subprocess
import sys
import threading

import pytest

from arc_mcp import liveness, tools
from arc_mcp.liveness import (LOCK_NAME, LiveRun, RunLock, directory_flock, live_state, lock_path,
                              finish_run, pid_alive, read_lock, read_run_record, record_path,
                              scan_proc)
from arc_mcp.paths import ToolError
from conftest import make_fake_proc, make_project, start_shell_fake, wait_for


def dead_pid() -> int:
    """A pid that has exited and been reaped."""
    process = subprocess.Popen([sys.executable, '-c', 'pass'])
    process.wait()
    return process.pid


def fail_spawn():
    """Stand in for a spawn that fails inside the lock."""
    raise RuntimeError('spawn failed')


def write_lock(project, content):
    lock_path(project).write_text(json.dumps(content) if isinstance(content, dict) else content)


def test_lock_created_and_removed_on_error(tmp_path):
    with pytest.raises(RuntimeError):
        with RunLock(tmp_path, 'start') as lock:
            content = read_lock(tmp_path)
            assert content['pid'] == os.getpid() and content['token'] == lock.token
            fail_spawn()
    assert not lock_path(tmp_path).exists()


def test_live_lock_refuses(tmp_path):
    write_lock(tmp_path, {'pid': os.getpid(), 'start_time': None})
    with pytest.raises(LiveRun) as info:
        with RunLock(tmp_path, 'start'):
            pass
    assert info.value.live_by == 'lock'
    assert lock_path(tmp_path).exists()


def test_dead_pid_lock_is_replaced(tmp_path):
    write_lock(tmp_path, {'pid': dead_pid(), 'start_time': None})
    with RunLock(tmp_path, 'start') as lock:
        assert lock.replaced['pid'] != os.getpid()
        assert read_lock(tmp_path)['token'] == lock.token


def test_reused_pid_lock_is_replaced(tmp_path):
    write_lock(tmp_path, {'pid': os.getpid(), 'start_time': 1})
    assert not pid_alive(os.getpid(), 1)
    with RunLock(tmp_path, 'start') as lock:
        assert lock.replaced is not None


def test_malformed_lock_is_replaced(tmp_path):
    write_lock(tmp_path, 'not json at all {')
    assert read_lock(tmp_path) == {'malformed': True}
    with RunLock(tmp_path, 'start') as lock:
        assert lock.replaced == {'malformed': True, 'live': False}


def test_new_lock_is_private_to_its_user(tmp_path):
    with RunLock(tmp_path, 'start'):
        assert lock_path(tmp_path).stat().st_mode & 0o777 == 0o600


@pytest.fixture
def unreadable_lock(tmp_path):
    """A lock file this user cannot read, as another user's 0o600 lock looks."""
    if os.geteuid() == 0:
        pytest.skip('root reads any file')
    write_lock(tmp_path, {'pid': 1, 'start_time': None})
    lock_path(tmp_path).chmod(0)
    yield tmp_path
    if lock_path(tmp_path).exists():
        lock_path(tmp_path).chmod(0o600)


def test_unreadable_lock_refuses_a_start_and_stays(unreadable_lock):
    with pytest.raises(LiveRun, match='this user cannot read') as info:
        with RunLock(unreadable_lock, 'start'):
            pass
    assert info.value.live_by == 'lock'
    assert lock_path(unreadable_lock).exists()


def test_unreadable_lock_is_live_and_never_cleared(unreadable_lock):
    state = live_state(unreadable_lock, clear_stale=True)
    assert state['live'] is True and state['live_by'] == 'lock'
    assert state['lock'] == {'unreadable': True, 'live': True}
    assert 'cannot read' in state['live_note']
    assert state['stale_lock_removed'] is False
    assert lock_path(unreadable_lock).exists()


def test_old_format_lock_is_replaced(tmp_path):
    write_lock(tmp_path, {'process': 123})
    with RunLock(tmp_path, 'start') as lock:
        assert lock.replaced['malformed'] is True


def test_finish_run_removes_only_own_lock(tmp_path):
    write_lock(tmp_path, {'pid': 999999, 'start_time': None})
    assert finish_run(tmp_path, os.getpid(), 0) is False
    assert lock_path(tmp_path).exists()
    write_lock(tmp_path, {'pid': os.getpid(), 'start_time': None, 'kind': 'start', 'created': 'then'})
    assert finish_run(tmp_path, os.getpid(), 2) is True
    assert not lock_path(tmp_path).exists()
    record = read_run_record(tmp_path)
    assert record['exit_code'] == 2 and record['outcome'] == 'failed' and record['kind'] == 'start'


def test_finish_run_writes_record_and_removes_lock_in_one_flock_section(tmp_path):
    """While another holder has the directory flock, neither the record nor the lock removal happens."""
    write_lock(tmp_path, {'pid': os.getpid(), 'start_time': None, 'kind': 'start'})
    thread = threading.Thread(target=finish_run, args=(tmp_path, os.getpid(), 0))
    with directory_flock(tmp_path):
        thread.start()
        thread.join(1.0)
        assert thread.is_alive()
        assert not record_path(tmp_path).exists()
        assert lock_path(tmp_path).exists()
    thread.join(30)
    assert read_run_record(tmp_path)['outcome'] == 'ok'
    assert not lock_path(tmp_path).exists()


def test_signal_exit_is_failed_with_note(tmp_path):
    finish_run(tmp_path, os.getpid(), -9)
    record = read_run_record(tmp_path)
    assert record['outcome'] == 'failed' and 'signal 9' in record['note']


def test_status_live_state_removes_dead_lock(tmp_path):
    write_lock(tmp_path, {'pid': dead_pid(), 'start_time': None})
    state = live_state(tmp_path, clear_stale=False)
    assert state['live'] is False and state['stale_lock_removed'] is False and lock_path(tmp_path).exists()
    state = live_state(tmp_path, clear_stale=True)
    assert state['stale_lock_removed'] is True and not lock_path(tmp_path).exists()
    record = read_run_record(tmp_path)
    assert record['exit_code'] is None and record['outcome'] == 'unknown' and 'exit code unknown' in record['note']


def test_scan_matches_resolved_dir_not_prefix(tmp_path):
    b, b2 = tmp_path / 'a' / 'b', tmp_path / 'a' / 'b2'
    b.mkdir(parents=True)
    b2.mkdir()
    proc = make_fake_proc(tmp_path, {101: (['python', '/x/ARC.py', str(b2 / 'input.yml')], '/'),
                                     102: (['python', 'ARC.py', 'input.yml'], str(b2))})
    assert scan_proc(b, str(proc)).pids == []
    assert scan_proc(b2, str(proc)).pids == [101, 102]


def test_scan_matches_prefix_the_other_way(tmp_path):
    b, b2 = tmp_path / 'a' / 'b', tmp_path / 'a' / 'b2'
    b.mkdir(parents=True)
    b2.mkdir()
    proc = make_fake_proc(tmp_path, {201: (['python', '/x/ARC.py', str(b / 'restart.yml')], '/')})
    assert scan_proc(b2, str(proc)).pids == []
    assert scan_proc(b, str(proc)).pids == [201]


def test_scan_resolves_relative_input_and_symlinks(tmp_path):
    real = tmp_path / 'real'
    real.mkdir()
    os.symlink(real, tmp_path / 'link')
    proc = make_fake_proc(tmp_path, {301: (['python', '../ARC/ARC.py', '-d', 'input.yml'], str(tmp_path / 'link'))})
    assert scan_proc(real, str(proc)).pids == [301]


def test_scan_reports_unresolved_and_ignores_others(tmp_path):
    proc = make_fake_proc(tmp_path, {401: (['python', 'ARC.py', 'input.yml'], None),
                                     402: (['python', 'other.py', str(tmp_path / 'input.yml')], '/'),
                                     403: (['python', 'ARC.py'], '/')})
    scan = scan_proc(tmp_path, str(proc))
    assert scan.available and scan.pids == [] and scan.unresolved == [401]
    assert 'unresolved_pids' in scan.as_dict()


def test_proc_unavailable_falls_back_to_lock(tmp_path):
    scan = scan_proc(tmp_path, str(tmp_path / 'no_proc_here'))
    assert scan.available is False and 'unavailable' in scan.note
    state = live_state(tmp_path, proc_root=str(tmp_path / 'no_proc_here'))
    assert state['live'] is False and state['live_by'] == 'none'
    assert 'cannot be ruled out' in state['live_note']
    write_lock(tmp_path, {'pid': os.getpid(), 'start_time': None})
    state = live_state(tmp_path, proc_root=str(tmp_path / 'no_proc_here'))
    assert state['live'] is True and state['live_by'] == 'lock'


def test_real_process_in_b2_is_not_live_in_b(tmp_path, fake_arc_py, spawned):
    b = make_project(tmp_path, 'b')
    b2 = make_project(tmp_path, 'b2', sleep=30)
    process = start_shell_fake(fake_arc_py, b2 / 'input.yml', cwd=tmp_path)
    spawned.append(process.pid)
    assert wait_for(lambda: scan_proc(b2).pids == [process.pid])
    assert scan_proc(b).pids == []
    assert live_state(b)['live'] is False
    state = live_state(b2)
    assert state['live'] is True and state['live_by'] == 'proc'


def test_proc_recheck_after_lock(tmp_path, fake_arc_py, spawned):
    """A run that appears while the caller waits for the lock is caught by the re-check made under the lock."""
    project = make_project(tmp_path, 'p', sleep=30)
    outcome = {}

    def caller():
        try:
            with RunLock(project, 'start', wait=30):
                outcome['result'] = 'acquired'
        except LiveRun as error:
            outcome['result'] = error.live_by

    with directory_flock(project):
        thread = threading.Thread(target=caller)
        thread.start()
        process = start_shell_fake(fake_arc_py, project / 'input.yml', cwd=project, relative=True)
        spawned.append(process.pid)
        assert wait_for(lambda: scan_proc(project).pids == [process.pid])
        assert 'result' not in outcome
    thread.join(30)
    assert outcome['result'] == 'proc'
    assert not (project / LOCK_NAME).exists()


def test_concurrent_lock_one_wins(tmp_path):
    barrier = threading.Barrier(2)
    release = threading.Event()
    results = []

    def caller():
        barrier.wait()
        try:
            with RunLock(tmp_path, 'start', wait=30) as lock:
                lock.set_owner(os.getpid())
                results.append('won')
                release.wait(10)
        except LiveRun:
            results.append('refused')

    threads = [threading.Thread(target=caller) for _ in range(2)]
    for thread in threads:
        thread.start()
    assert wait_for(lambda: results)
    release.set()
    for thread in threads:
        thread.join(30)
    assert sorted(results) == ['refused', 'won']


def test_launch_while_status_waits_for_the_flock_is_seen(tmp_path, fake_arc_py, monkeypatch):
    project = make_project(tmp_path, 'p')
    proc = make_fake_proc(tmp_path, {})
    real_flock = liveness.directory_flock

    def launch_then_flock(*args, **kwargs):
        write_lock(project, {'pid': dead_pid(), 'start_time': None, 'kind': 'start', 'created': 'now',
                             'token': 'launch'})
        entry = proc / '4242'
        entry.mkdir()
        (entry / 'cmdline').write_bytes(b'\0'.join([b'python', b'/x/ARC.py', str(project / 'input.yml').encode()]))
        monkeypatch.setattr(liveness, 'directory_flock', real_flock)
        return real_flock(*args, **kwargs)

    real_write = liveness._write_run_record
    written = []
    monkeypatch.setattr(liveness, '_write_run_record', lambda where, record: (written.append(dict(record)),
                                                                             real_write(where, record)))
    monkeypatch.setattr(liveness, 'directory_flock', launch_then_flock)
    state = live_state(project, str(proc), clear_stale=True)
    assert state['live'] is True and state['live_by'] == 'proc' and state['proc_scan']['pids'] == [4242]
    record = read_run_record(project)
    assert record['outcome'] == 'running_without_wrapper' and record['arc_pids'] == [4242]
    assert written and all(entry.get('ended') is None and entry['outcome'] not in ('unknown', 'ok', 'failed')
                           for entry in written + [record])
    cfg = tools.ServerConfig(allow_runs=True, arc_py=fake_arc_py, python=sys.executable, proc_root=str(proc))
    with pytest.raises(ToolError, match=r'ARC.py process is already running .*\(pid 4242\)'):
        tools.start_run(str(project), cfg)
