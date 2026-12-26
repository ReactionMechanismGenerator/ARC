"""Tests for arc_start_run and arc_restart_run, against a fake ARC.py that sleeps and writes files."""

import json
import os
import signal
import subprocess
import threading
import time

import pytest

from arc_mcp import liveness, tools
from arc_mcp.liveness import lock_path, read_lock, scan_proc
from arc_mcp.paths import ToolError
from conftest import make_project, start_shell_fake, wait_for


def test_act_tools_refuse_without_allow_runs(tmp_path, fake_arc_py):
    project = make_project(tmp_path, 'p', restart=True)
    cfg = tools.ServerConfig(allow_runs=False, arc_py=fake_arc_py)
    for act in (tools.start_run, tools.restart_run):
        with pytest.raises(ToolError, match='--allow-runs'):
            act(str(project), cfg)
    assert not lock_path(project).exists()
    assert not (project / 'fake_arc_record.json').exists()


def test_act_refuses_missing_arc_py(tmp_path):
    project = make_project(tmp_path, 'p')
    cfg = tools.ServerConfig(allow_runs=True, arc_py=tmp_path / 'nowhere' / 'ARC.py')
    with pytest.raises(ToolError, match='ARC.py was not found'):
        tools.start_run(str(project), cfg)
    assert not lock_path(project).exists()


class SlowFinishedChild:
    """A runner that has exited, whose poll() takes a moment, as a real waitpid can."""

    def poll(self):
        time.sleep(0.2)
        return 0


def test_two_reapers_of_one_finished_runner(monkeypatch):
    child = SlowFinishedChild()
    monkeypatch.setattr(tools, '_children', [child])
    barrier = threading.Barrier(2)
    errors = []

    def reap():
        barrier.wait()
        try:
            tools._reap_children()
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=reap) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert errors == []
    assert tools._children == []


@pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file')
def test_start_refuses_a_lock_this_user_cannot_read(tmp_path, act_cfg):
    project = make_project(tmp_path, 'p')
    lock_path(project).write_text(json.dumps({'pid': 1, 'start_time': None}))
    lock_path(project).chmod(0)
    try:
        with pytest.raises(ToolError, match='cannot read'):
            tools.start_run(str(project), act_cfg)
        assert lock_path(project).exists()
        assert not (project / 'fake_arc_record.json').exists()
    finally:
        lock_path(project).chmod(0o600)


def test_start_returns_at_once_with_pid_and_logs(tmp_path, act_cfg, spawned):
    project = make_project(tmp_path, 'p', sleep=30)
    began = time.monotonic()
    reply = tools.start_run(str(project), act_cfg)
    spawned.append(reply['pid'])
    assert time.monotonic() - began < 5
    assert reply['started'] is True and reply['kind'] == 'start'
    assert reply['project_dir'] == str(project.resolve())
    assert reply['input_file'] == str((project / 'input.yml').resolve())
    assert reply['stdout_log'].endswith('arc_mcp_stdout.log') and reply['stderr_log'].endswith('arc_mcp_stderr.log')
    assert read_lock(project)['pid'] == reply['pid']
    assert wait_for(lambda: (project / 'fake_arc_record.json').exists())
    record = json.loads((project / 'fake_arc_record.json').read_text())
    assert record['argv'][1] == str((project / 'input.yml').resolve())
    assert record['cwd'] == str(project.resolve())
    assert wait_for(lambda: 'fake ARC started' in (project / 'arc_mcp_stdout.log').read_text())
    assert 'fake ARC warning' in (project / 'arc_mcp_stderr.log').read_text()
    status = tools.run_status(str(project), cfg=act_cfg)
    assert status['live'] is True and status['live_by'] == 'lock'


def test_second_start_refused_while_first_live(tmp_path, act_cfg, spawned):
    project = make_project(tmp_path, 'p', sleep=30, restart=True)
    spawned.append(tools.start_run(str(project), act_cfg)['pid'])
    with pytest.raises(ToolError, match='Refusing to start a second run'):
        tools.start_run(str(project), act_cfg)
    with pytest.raises(ToolError, match='Refusing to start a second run'):
        tools.restart_run(str(project), act_cfg)


def test_lock_removed_by_runner_on_clean_exit(tmp_path, act_cfg):
    project = make_project(tmp_path, 'p', sleep=0)
    reply = tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: (project / 'fake_arc_done').exists())
    assert wait_for(lambda: not lock_path(project).exists())
    status = tools.run_status(str(project), cfg=act_cfg)
    assert status['live'] is False and status['stale_lock_removed'] is False
    assert reply['pid'] not in scan_proc(project).pids


def test_lock_removed_by_status_after_runner_killed(tmp_path, act_cfg):
    project = make_project(tmp_path, 'p', sleep=30)
    reply = tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: scan_proc(project).pids)
    os.killpg(reply['pid'], signal.SIGKILL)
    assert wait_for(lambda: not scan_proc(project).pids)
    assert lock_path(project).exists()
    status = tools.run_status(str(project), cfg=act_cfg)
    assert status['stale_lock_removed'] is True and status['live'] is False
    assert not lock_path(project).exists()


def test_shell_started_run_blocks_start(tmp_path, act_cfg, fake_arc_py, spawned):
    project = make_project(tmp_path, 'p', sleep=30, restart=True)
    process = start_shell_fake(fake_arc_py, project / 'restart.yml', cwd=project, relative=True)
    spawned.append(process.pid)
    assert wait_for(lambda: scan_proc(project).pids)
    status = tools.run_status(str(project), cfg=act_cfg)
    assert status['live'] is True and status['live_by'] == 'proc' and status['lock'] is None
    with pytest.raises(ToolError, match='ARC.py process is already running'):
        tools.restart_run(str(project), act_cfg)
    assert not lock_path(project).exists()


def test_run_in_sibling_prefix_dir_does_not_block(tmp_path, act_cfg, fake_arc_py, spawned):
    project = make_project(tmp_path, 'b', sleep=0)
    sibling = make_project(tmp_path, 'b2', sleep=30)
    process = start_shell_fake(fake_arc_py, sibling / 'input.yml', cwd=tmp_path)
    spawned.append(process.pid)
    assert wait_for(lambda: scan_proc(sibling).pids)
    assert tools.start_run(str(project), act_cfg)['started'] is True


def test_restart_needs_restart_yml(tmp_path, act_cfg, spawned):
    project = make_project(tmp_path, 'p')
    with pytest.raises(ToolError, match='holds no restart.yml'):
        tools.restart_run(str(project), act_cfg)
    with pytest.raises(ToolError, match='not a restart.yml'):
        tools.restart_run(str(project / 'input.yml'), act_cfg)
    (project / 'restart.yml').write_text('project: p\nfake_sleep: 0\n')
    reply = tools.restart_run(str(project), act_cfg)
    spawned.append(reply['pid'])
    assert reply['kind'] == 'restart' and reply['input_file'].endswith('restart.yml')


def test_project_directory_elsewhere_refused(tmp_path, act_cfg):
    project = make_project(tmp_path, 'p')
    (project / 'input.yml').write_text(f'project: p\nproject_directory: {tmp_path / "elsewhere"}\n')
    with pytest.raises(ToolError, match='sets project_directory'):
        tools.start_run(str(project), act_cfg)
    (project / 'input.yml').write_text(f'project: p\nfake_sleep: 0\nproject_directory: {project}\n')
    assert tools.start_run(str(project), act_cfg)['started'] is True


def test_relative_project_directory_resolves_from_the_project(tmp_path, act_cfg, monkeypatch, spawned):
    project = make_project(tmp_path, 'p')
    monkeypatch.chdir(tmp_path)
    (project / 'input.yml').write_text('project: p\nproject_directory: p\n')
    with pytest.raises(ToolError, match='sets project_directory to p,'):
        tools.start_run(str(project), act_cfg)
    (project / 'input.yml').write_text('project: p\nproject_directory: "~"\n')
    with pytest.raises(ToolError, match='sets project_directory to ~,'):
        tools.start_run(str(project), act_cfg)
    monkeypatch.chdir(tmp_path / 'p' / '..' / '..')
    (project / 'input.yml').write_text('project: p\nfake_sleep: 0\nproject_directory: .\n')
    reply = tools.start_run(str(project), act_cfg)
    spawned.append(reply['pid'])
    assert reply['started'] is True


def test_logs_append(tmp_path, act_cfg):
    project = make_project(tmp_path, 'p', sleep=0)
    (project / 'arc_mcp_stdout.log').write_text('earlier run\n')
    tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: not lock_path(project).exists())
    text = (project / 'arc_mcp_stdout.log').read_text()
    assert text.startswith('earlier run\n') and 'fake ARC started' in text


def test_child_inherits_the_server_environment(tmp_path, act_cfg, monkeypatch):
    monkeypatch.setenv('ARC_MCP_INHERIT_CHECK', '1')
    project = make_project(tmp_path, 'p', sleep=0)
    tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: (project / 'fake_arc_record.json').exists())
    record = json.loads((project / 'fake_arc_record.json').read_text())
    assert 'ARC_MCP_INHERIT_CHECK' in record['env_names']


def test_status_reports_exit_code_and_stderr_of_failed_run(tmp_path, act_cfg):
    project = make_project(tmp_path, 'p', sleep=0, exit_code=3)
    tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: not lock_path(project).exists())
    status = tools.run_status(str(project), cfg=act_cfg)
    last = status['last_run']
    assert last['exit_code'] == 3 and last['outcome'] == 'failed' and last['kind'] == 'start'
    assert last['ended']
    assert any('refused this input at init' in line for line in last['stderr_tail']['lines'])


def test_status_reports_clean_exit_without_stderr(tmp_path, act_cfg):
    project = make_project(tmp_path, 'p', sleep=0)
    tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: not lock_path(project).exists())
    last = tools.run_status(str(project), cfg=act_cfg)['last_run']
    assert last['exit_code'] == 0 and last['outcome'] == 'ok' and 'stderr_tail' not in last


def test_killed_runner_reports_unknown_never_ok(tmp_path, act_cfg):
    project = make_project(tmp_path, 'p', sleep=30)
    reply = tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: scan_proc(project).pids)
    os.killpg(reply['pid'], signal.SIGKILL)
    assert wait_for(lambda: not scan_proc(project).pids)
    last = tools.run_status(str(project), cfg=act_cfg)['last_run']
    assert last['exit_code'] is None and last['outcome'] == 'unknown'
    assert 'exit code unknown' in last['note']
    again = tools.run_status(str(project), cfg=act_cfg)['last_run']
    assert again['outcome'] == 'unknown'


def test_start_after_dead_run_names_the_previous_run(tmp_path, act_cfg, spawned):
    project = make_project(tmp_path, 'p', sleep=0, exit_code=1)
    tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: not lock_path(project).exists())
    (project / 'input.yml').write_text('project: p\nfake_sleep: 30\n')
    reply = tools.start_run(str(project), act_cfg)
    spawned.append(reply['pid'])
    assert reply['previous_run']['exit_code'] == 1 and reply['previous_run']['outcome'] == 'failed'
    assert 'had already ended (exit code 1)' in reply['previous_run_note']
    assert 'last_run' not in tools.run_status(str(project), cfg=act_cfg)


def test_start_after_killed_run_says_exit_code_unknown(tmp_path, act_cfg, spawned):
    project = make_project(tmp_path, 'p', sleep=30)
    first = tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: scan_proc(project).pids)
    os.killpg(first['pid'], signal.SIGKILL)
    assert wait_for(lambda: not scan_proc(project).pids)
    reply = tools.start_run(str(project), act_cfg)
    spawned.append(reply['pid'])
    assert reply['previous_run']['outcome'] == 'unknown'
    assert 'exit code unknown' in reply['previous_run_note']


def test_stderr_tail_comes_only_from_this_run(tmp_path, act_cfg):
    """Run 1 dies with a traceback; run 2 writes nothing to stderr and is killed: run 1's lines are not shown for run 2."""
    project = make_project(tmp_path, 'p', sleep=0, exit_code=3)
    tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: not lock_path(project).exists())
    first = tools.run_status(str(project), cfg=act_cfg)['last_run']
    assert any('refused this input at init' in line for line in first['stderr_tail']['lines'])
    (project / 'input.yml').write_text('project: p\nfake_sleep: 30\nfake_quiet: 1\n')
    second = tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: scan_proc(project).pids)
    os.killpg(second['pid'], signal.SIGKILL)
    assert wait_for(lambda: not scan_proc(project).pids)
    last = tools.run_status(str(project), cfg=act_cfg)['last_run']
    assert last['outcome'] == 'unknown' and last['pid'] == second['pid']
    assert last['stderr_tail']['lines'] == []
    assert last['stderr_tail']['note'] == 'this run wrote nothing to stderr'
    assert 'refused this input at init' in (project / 'arc_mcp_stderr.log').read_text()


def test_wrapper_dead_but_arc_live_is_never_ended(tmp_path, act_cfg, spawned):
    project = make_project(tmp_path, 'p', sleep=30)
    reply = tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: len(scan_proc(project).pids) == 2)
    os.kill(reply['pid'], signal.SIGKILL)
    assert wait_for(lambda: scan_proc(project).pids and reply['pid'] not in scan_proc(project).pids)
    arc_pid = scan_proc(project).pids[0]
    spawned.append(arc_pid)
    status = tools.run_status(str(project), cfg=act_cfg)
    assert status['live'] is True and status['live_by'] == 'proc' and status['stale_lock_removed'] is True
    last = status['last_run']
    assert last['outcome'] == 'running_without_wrapper' and last.get('ended') is None
    assert 'still running without it' in last['note'] and 'no exit code will be recorded' in last['note']
    assert 'unknown' not in last['outcome'] and 'ended' not in last['note'].split(':')[0]
    with pytest.raises(ToolError, match='ARC.py process is already running'):
        tools.start_run(str(project), act_cfg)
    os.kill(arc_pid, signal.SIGKILL)
    assert wait_for(lambda: not scan_proc(project).pids)
    after = tools.run_status(str(project), cfg=act_cfg)['last_run']
    assert after['outcome'] == 'unknown' and 'ARC has since exited' in after['note']


def test_stale_lock_replaced_by_start_while_arc_live_records_running(tmp_path, act_cfg, spawned):
    project = make_project(tmp_path, 'p', sleep=30)
    reply = tools.start_run(str(project), act_cfg)
    assert wait_for(lambda: len(scan_proc(project).pids) == 2)
    os.kill(reply['pid'], signal.SIGKILL)
    assert wait_for(lambda: scan_proc(project).pids and reply['pid'] not in scan_proc(project).pids)
    spawned.extend(scan_proc(project).pids)
    with pytest.raises(ToolError, match='ARC.py process is already running'):
        tools.start_run(str(project), act_cfg)
    record = json.loads((project / '.arc_mcp.last_run.json').read_text())
    assert record['outcome'] == 'running_without_wrapper' and record['ended'] is None


def test_failed_lock_entry_leaves_no_lock(tmp_path, act_cfg, spawned, monkeypatch):
    project = make_project(tmp_path, 'p', sleep=0)
    dead = subprocess.Popen(['true'])
    dead.wait()
    lock_path(project).write_text(json.dumps({'pid': dead.pid, 'created': '2026-01-01T00:00:00', 'kind': 'start',
                                              'token': 'old'}))

    def fail(*args, **kwargs):
        raise OSError('disk full')

    monkeypatch.setattr(liveness, '_write_run_record', fail)
    with pytest.raises(OSError, match='disk full'):
        tools.start_run(str(project), act_cfg)
    assert not lock_path(project).exists()
    monkeypatch.undo()
    reply = tools.start_run(str(project), act_cfg)
    spawned.append(reply['pid'])
    assert reply['started'] is True


def fail_handoff(monkeypatch, owners):
    """Make RunLock.set_owner fail after the runner started; record the runner's pid in owners."""

    def set_owner(self, pid):
        owners.append(pid)
        raise OSError('disk full')

    monkeypatch.setattr(liveness.RunLock, 'set_owner', set_owner)


def group_gone(pgid: int) -> bool:
    """Whether no process is left in a process group."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    return False


def test_failed_handoff_stops_the_run_and_removes_its_lock(tmp_path, act_cfg, spawned, monkeypatch):
    project = make_project(tmp_path, 'p', sleep=30)
    owners = []
    fail_handoff(monkeypatch, owners)
    with pytest.raises(ToolError, match=r'disk full\); the run \(pid \d+\) was stopped and its lock removed'):
        tools.start_run(str(project), act_cfg)
    runner = owners[0]
    spawned.append(runner)
    with pytest.raises(ChildProcessError):
        os.waitpid(runner, os.WNOHANG)
    assert wait_for(lambda: group_gone(runner))
    assert not lock_path(project).exists()
    assert not list(project.glob('.arc_mcp.lock*'))
    monkeypatch.undo()
    (project / 'input.yml').write_text('project: p\nfake_sleep: 0\n')
    reply = tools.start_run(str(project), act_cfg)
    spawned.append(reply['pid'])
    assert reply['started'] is True


def test_failed_handoff_keeps_the_lock_when_the_run_cannot_be_stopped(tmp_path, act_cfg, spawned, monkeypatch):
    project = make_project(tmp_path, 'p', sleep=30)
    owners = []
    fail_handoff(monkeypatch, owners)
    real_killpg = os.killpg

    def refuse(pgid, signum):
        raise PermissionError('not permitted')

    monkeypatch.setattr(tools.os, 'killpg', refuse)
    with pytest.raises(ToolError, match=r'could not be stopped\. The lock .*\.arc_mcp\.lock is kept'):
        tools.start_run(str(project), act_cfg)
    monkeypatch.undo()
    spawned.append(owners[0])
    assert not group_gone(owners[0])
    assert lock_path(project).exists()
    with pytest.raises(ToolError, match='A run started by this server is live'):
        tools.start_run(str(project), act_cfg)
    real_killpg(owners[0], signal.SIGKILL)
