"""Tests for arc_run_status's bounded wait."""

import json
import subprocess
import sys
import threading
import time

import pytest

from arc_mcp import tools
from arc_mcp.liveness import LiveRun, RunLock, directory_flock, lock_path, read_proc_stat
from conftest import make_project


@pytest.fixture
def live_project(tmp_path):
    """A project whose lock names a live sleeping process; yields (project, process)."""
    project = make_project(tmp_path, 'p')
    process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    lock_path(project).write_text(json.dumps({'pid': process.pid, 'start_time': read_proc_stat(process.pid)[1],
                                              'kind': 'start', 'created': 'now'}))
    yield project, process
    process.kill()
    process.wait()


def run_in_thread(function, *args, **kwargs):
    """Run a function in a thread; return the thread and a dict that gets its result."""
    box = {}
    thread = threading.Thread(target=lambda: box.update(result=function(*args, **kwargs)))
    thread.start()
    return thread, box


def test_wait_returns_early_when_run_ends(live_project):
    project, process = live_project
    began = time.monotonic()
    thread, box = run_in_thread(tools.run_status, str(project), wait_seconds=30)
    time.sleep(1.5)
    process.kill()
    process.wait()
    thread.join(30)
    elapsed = time.monotonic() - began
    reply = box['result']
    assert reply['wait']['ended_by'] == 'change'
    assert reply['live'] is False
    assert elapsed < 10


def test_wait_returns_early_when_output_yml_appears(live_project):
    project, _ = live_project
    thread, box = run_in_thread(tools.run_status, str(project), wait_seconds=30)
    time.sleep(1.5)
    (project / 'output').mkdir()
    (project / 'output' / 'output.yml').write_text('project: p\n')
    thread.join(30)
    reply = box['result']
    assert reply['wait']['ended_by'] == 'change'
    assert reply['output_yml_exists'] is True
    assert reply['wait']['waited_seconds'] < 10


def test_wait_times_out(live_project):
    project, _ = live_project
    reply = tools.run_status(str(project), wait_seconds=2)
    assert reply['wait']['ended_by'] == 'timeout'
    assert 1.5 <= reply['wait']['waited_seconds'] < 5
    assert reply['live'] is True


def test_wait_clamped_and_not_live_returns_at_once(tmp_path):
    project = make_project(tmp_path, 'p')
    began = time.monotonic()
    reply = tools.run_status(str(project), wait_seconds=500)
    assert time.monotonic() - began < 5
    assert reply['wait']['ended_by'] == 'not_live'
    assert 'clamped to 60' in reply['wait']['note']
    assert 'nothing to wait for' in reply['wait']['note']


def test_no_flock_held_while_waiting(live_project):
    """A start from another client during a status wait gets 'a run is live', never 'directory busy'."""
    project, process = live_project
    thread, box = run_in_thread(tools.run_status, str(project), wait_seconds=8)
    time.sleep(1.0)
    for _ in range(5):
        with directory_flock(project, wait=0.3):
            pass
        with pytest.raises(LiveRun):
            with RunLock(project, 'start', wait=0.3):
                pass
        time.sleep(0.3)
    assert thread.is_alive()
    process.kill()
    process.wait()
    thread.join(30)
    assert box['result']['wait']['ended_by'] == 'change'



def test_status_wait_does_not_block_another_status(live_project, tmp_path):
    project, _ = live_project
    other = make_project(tmp_path, 'other')
    thread, box = run_in_thread(tools.run_status, str(project), wait_seconds=6)
    time.sleep(0.5)
    began = time.monotonic()
    reply = tools.run_status(str(other))
    assert time.monotonic() - began < 2
    assert reply['live'] is False
    assert thread.is_alive()
    thread.join(30)
    assert box['result']['wait']['ended_by'] == 'timeout'


def test_wait_bounded_while_another_call_holds_the_flock(live_project):
    project, _ = live_project
    held, release = threading.Event(), threading.Event()

    def hold():
        with directory_flock(project):
            held.set()
            release.wait(30)

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(5)
    try:
        began = time.monotonic()
        reply = tools.run_status(str(project), wait_seconds=2)
        elapsed = time.monotonic() - began
    finally:
        release.set()
        holder.join(30)
    assert elapsed < 2 + tools.WAIT_POLL_SECONDS + 0.5
    assert reply['live'] is None and reply['live_by'] == 'unknown'
