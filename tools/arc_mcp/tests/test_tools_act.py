"""Tests for arc_start_run and arc_restart_run, against a fake ARC.py that sleeps and writes files."""

import json
import os
import signal
import threading
import time

import pytest

from arc_mcp import tools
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
