"""Tests for the five read tools."""

import io
import json
import os
import shutil
import time
from unittest import mock

import pytest
import yaml

from arc_mcp import tools
from arc_mcp.bounds import MAX_LOG_LINES, MAX_REPLY_BYTES, reply_size
from arc_mcp.liveness import RunLock, finish_run, lock_path, record_path
from arc_mcp.paths import ToolError
from conftest import DATA


# arc_validate_input

def test_validate_good_input():
    reply = tools.validate_input(str(DATA / 'inputs' / 'good_input.yml'))
    assert reply['valid'] is True, reply
    assert reply['errors'] == []


def test_validate_bad_input_lists_field_and_message():
    reply = tools.validate_input(str(DATA / 'inputs' / 'bad_input.yml'))
    assert reply['valid'] is False
    fields = {error['field']: error['message'] for error in reply['errors']}
    assert 'n_confs' in fields and 'integer' in fields['n_confs']
    assert 'not_an_arc_option' in fields and 'Extra inputs' in fields['not_an_arc_option']
    assert 'species' in fields
    assert reply['error_count'] == len(reply['errors'])


def test_validate_broken_yaml():
    reply = tools.validate_input(str(DATA / 'inputs' / 'broken_yaml.yml'))
    assert reply['valid'] is False
    assert reply['errors'][0]['field'] == '<yaml>'


def test_validate_ignores_tckdb_as_arc_py_does():
    assert tools.validate_input(str(DATA / 'inputs' / 'tckdb_input.yml'))['valid'] is True


def test_validate_dir_uses_input_yml(tmp_path):
    shutil.copy(DATA / 'inputs' / 'bad_input.yml', tmp_path / 'input.yml')
    reply = tools.validate_input(str(tmp_path))
    assert reply['file'] == str((tmp_path / 'input.yml').resolve())
    assert reply['valid'] is False


def test_validate_caps_errors(tmp_path):
    lines = ['project: many_errors'] + [f'bogus_key_{i}: 1' for i in range(80)]
    (tmp_path / 'input.yml').write_text('\n'.join(lines))
    reply = tools.validate_input(str(tmp_path))
    assert reply['error_count'] == 80
    assert len(reply['errors']) == 50
    assert reply['truncated'] is True


# arc_list_capabilities

SECRETS = ('secret-host.example.org', 'secret_user_name', '/secret/keys/id_secret_rsa', '/secret/storage',
           'another_secret_user', 'cluster_soft', 'Slurm')


def test_capabilities_never_leak_server_details():
    settings = yaml.safe_load((DATA / 'settings_with_servers.yml').read_text())
    reply = tools.list_capabilities(settings)
    text = json.dumps(reply)
    for secret in SECRETS:
        assert secret not in text, secret
    assert reply['ess_servers'] == {'gaussian': ['local', 'cluster_a'], 'orca': ['local'], 'molpro': ['cluster_a']}
    assert reply['supported_ess'] == ['gaussian', 'orca', 'molpro', 'xtb']
    assert reply['default_levels_of_theory']['opt'] == 'wb97xd/def2tzvp'
    assert reply['default_levels_of_theory']['orbitals'] == {'method': 'wb97x-d3', 'basis': 'def2tzvp'}
    assert set(reply) == {'default_levels_of_theory', 'supported_ess', 'ess_servers', 'truncated'}


def test_capabilities_odd_settings():
    settings = {'servers': {'x': {'address': 'leak.example.org'}},
                'global_ess_settings': {'gaussian': {'address': 'leak.example.org'}, 'orca': 'local'},
                'supported_ess': 'gaussian',
                'default_levels_of_theory': {'opt': {'nested': {'address': 'leak.example.org'}}}}
    reply = tools.list_capabilities(settings)
    assert 'leak.example.org' not in json.dumps({k: v for k, v in reply.items() if k != 'default_levels_of_theory'})
    assert reply['ess_servers'] == {'orca': ['local']}
    assert any('supported_ess' in note for note in reply['notes'])
    assert any('gaussian' in note for note in reply['notes'])


def test_capabilities_from_arc_settings():
    reply = tools.list_capabilities()
    assert 'gaussian' in reply['supported_ess']
    assert 'opt' in reply['default_levels_of_theory']
    from arc.imports import settings
    text = json.dumps(reply)
    for server in settings['servers'].values():
        for key in ('address', 'un', 'key', 'path'):
            if isinstance(server.get(key), str) and len(server[key]) > 3:
                assert server[key] not in text


# arc_run_status

def test_status_finished_project(finished_project):
    reply = tools.run_status(str(finished_project))
    assert reply['live'] is False and reply['live_by'] == 'none'
    assert reply['lock'] is None
    assert reply['restart']['exists'] is True and 'mtime' in reply['restart']
    assert {entry['label'] for entry in reply['species']} == {'NH2', 'N2H3', 'NH', 'N2H4', 'TS0'}
    assert reply['running_jobs'] == {'TS0': 0}
    assert reply['running_job_total'] == 0
    assert reply['output_yml_exists'] is True


def test_status_paging_and_counts(finished_project):
    reply = tools.run_status(str(finished_project), offset=0, limit=2)
    assert len(reply['species']) == 2
    assert reply['species_page']['next_offset'] == 2
    assert reply['species_page']['total'] == 5


def test_status_cursor_walk_over_the_byte_cap_returns_every_species_once(tmp_path):
    labels = [f'species_{i:03d}_' + 's' * 1500 for i in range(120)]
    (tmp_path / 'restart.yml').write_text(yaml.safe_dump({
        'project': 'p', 'output': {label: {'convergence': None} for label in labels}}))
    seen, offset, truncated = [], 0, 0
    for _ in range(len(labels)):
        reply = tools.run_status(str(tmp_path), offset=offset, limit=50)
        assert reply_size(reply) <= MAX_REPLY_BYTES
        truncated += bool(reply['truncated'])
        seen.extend(entry['label'] for entry in reply['species'])
        offset = reply['species_page']['next_offset']
        if offset is None:
            break
    assert truncated > 0
    assert sorted(seen) == sorted(labels) and len(seen) == len(set(seen))


def test_status_running_jobs(tmp_path):
    (tmp_path / 'restart.yml').write_text(yaml.safe_dump({
        'project': 'p', 'output': {'NO': {'convergence': None}, 'H2O': {'convergence': True}},
        'running_jobs': {'NO': ['opt_a1', 'freq_a2'], 'H2O': []}}))
    reply = tools.run_status(str(tmp_path))
    assert reply['running_jobs'] == {'NO': 2, 'H2O': 0}
    assert reply['running_job_total'] == 2
    assert reply['converged_count'] == 1
    assert {'label': 'NO', 'convergence': None} in reply['species']
    assert reply['output_yml_exists'] is False


def test_status_old_restart_without_keys(tmp_path):
    (tmp_path / 'restart.yml').write_text('project: old\n')
    reply = tools.run_status(str(tmp_path))
    assert reply['species'] == [] and 'running_jobs' not in reply
    assert 'no output section' in reply['restart']['note']


def test_status_retries_yaml_once(tmp_path):
    (tmp_path / 'restart.yml').write_text('project: p\noutput: {H2O: {convergence: true}}\n')
    real = tools.load_yaml
    calls = []

    def flaky(path):
        calls.append(path)
        if len(calls) == 1:
            raise yaml.YAMLError('partial write')
        return real(path)

    with mock.patch.object(tools, 'load_yaml', flaky), mock.patch.object(tools, 'YAML_RETRY_DELAY', 0):
        reply = tools.run_status(str(tmp_path))
    assert len(calls) == 2
    assert reply['species'] == [{'label': 'H2O', 'convergence': True}]

    with mock.patch.object(tools, 'load_yaml', side_effect=yaml.YAMLError('still partial')), \
            mock.patch.object(tools, 'YAML_RETRY_DELAY', 0):
        reply = tools.run_status(str(tmp_path))
    assert 'still partial' in reply['restart']['read_error']


def test_status_removes_dead_lock(finished_project):
    lock_path(finished_project).write_text(json.dumps({'pid': 2 ** 22 + 12345, 'start_time': None}))
    reply = tools.run_status(str(finished_project))
    assert reply['stale_lock_removed'] is True
    assert reply['lock']['live'] is False
    assert not lock_path(finished_project).exists()


def test_status_reports_live_lock(finished_project):
    lock_path(finished_project).write_text(json.dumps({'pid': os.getpid(), 'start_time': None, 'kind': 'start'}))
    reply = tools.run_status(str(finished_project))
    assert reply['live'] is True and reply['live_by'] == 'lock'
    assert lock_path(finished_project).exists()


def test_status_without_proc_says_so(finished_project, tmp_path):
    reply = tools.run_status(str(finished_project), cfg=tools.ServerConfig(proc_root=str(tmp_path / 'none')))
    assert reply['live_by'] == 'none'
    assert reply['proc_scan']['available'] is False
    assert 'cannot be ruled out' in reply['live_note']


# arc_read_results

def test_results_species_paged(finished_project):
    reply = tools.read_results(str(finished_project), 'species', offset=0, limit=2)
    assert reply['total'] == 4
    assert [item['label'] for item in reply['items']] == ['NH2', 'N2H3']
    assert reply['next_offset'] == 2
    reply = tools.read_results(str(finished_project), 'species', offset=2, limit=2)
    assert [item['label'] for item in reply['items']] == ['NH', 'N2H4']
    assert reply['next_offset'] is None


def test_results_label_and_sections(finished_project):
    reply = tools.read_results(str(finished_project), 'transition_states', label='TS0')
    assert reply['total'] == 1 and reply['items'][0]['label'] == 'TS0'
    assert tools.read_results(str(finished_project), 'reactions')['total'] == 0
    metadata = tools.read_results(str(finished_project), 'metadata', limit=50)
    keys = {key for item in metadata['items'] for key in item}
    assert 'schema_version' in keys and 'species' not in keys
    missing = tools.read_results(str(finished_project), 'species', label='nope')
    assert missing['items'] == [] and 'no entry' in missing['note']


def test_results_bad_section_and_unfinished(finished_project, tmp_path):
    with pytest.raises(ToolError, match='section must be one of'):
        tools.read_results(str(finished_project), 'secrets')
    (tmp_path / 'input.yml').write_text('project: x')
    with pytest.raises(ToolError) as info:
        tools.read_results(str(tmp_path), 'species')
    message = str(info.value)
    assert message.startswith(f'Fact: {tmp_path.resolve()}/output/output.yml does not exist.')
    assert 'Inference: the run may not have finished' in message
    assert 'older ARC versions also never write output.yml' in message


def test_results_byte_cap(finished_project):
    path = finished_project / 'output' / 'output.yml'
    content = yaml.safe_load(path.read_text())
    content['species'] = [dict(content['species'][0], label=f's{i}', blob='x' * 5000) for i in range(50)]
    path.write_text(yaml.safe_dump(content))
    reply = tools.read_results(str(finished_project), 'species', limit=50)
    assert reply_size(reply) <= MAX_REPLY_BYTES
    assert reply['truncated'] is True
    assert reply['next_offset'] == len(reply['items'])


# arc_log_tail

def test_log_tail_lines(finished_project):
    reply = tools.log_tail(str(finished_project), lines=3)
    assert reply['lines'][-1].startswith('ARC execution terminated')
    assert reply['line_count'] == 3
    assert reply['earlier_lines_exist'] is True
    assert reply['truncated'] is False


def test_log_tail_clamps_and_cuts(tmp_path):
    lines = [f'line {i}' for i in range(500)] + ['L' * 5000]
    (tmp_path / 'arc.log').write_text('\n'.join(lines) + '\n')
    reply = tools.log_tail(str(tmp_path), lines=10_000)
    assert reply['line_count'] == MAX_LOG_LINES
    assert 'clamped' in reply['note']
    assert reply['lines'][-1].endswith('[line cut]')
    assert reply['truncated'] is True
    assert reply['lines'][0] == f'line {500 - MAX_LOG_LINES + 1}'


def test_log_tail_large_file_not_read_whole(tmp_path):
    with open(tmp_path / 'arc.log', 'w') as handle:
        for i in range(200_000):
            handle.write(f'line {i} ' + 'x' * 40 + '\n')
    size = (tmp_path / 'arc.log').stat().st_size
    read_sizes = []
    real_open = open

    class Counting:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def read(self, n=-1):
            data = self.handle.read(n)
            read_sizes.append(len(data))
            return data

        def __getattr__(self, name):
            return getattr(self.handle, name)

    with mock.patch('builtins.open', lambda *a, **k: Counting(real_open(*a, **k))):
        reply = tools.log_tail(str(tmp_path), lines=5)
    assert reply['lines'][-1].startswith('line 199999')
    assert 0 < sum(read_sizes) <= tools.LOG_READ_BLOCK < size


class CountingOpen:
    """Patch ``open`` so that every byte read through it is counted."""

    def __init__(self):
        self.read_bytes = 0

    def __call__(self, file, mode='r', *args, **kwargs):
        assert mode == 'rb', f'CountingOpen counts binary reads only, not mode {mode!r}'
        counter = self

        class CountedFile(io.FileIO):
            def read(self, size=-1):
                data = super().read(size)
                counter.read_bytes += len(data or b'')
                return data

            def readall(self):
                data = super().readall()
                counter.read_bytes += len(data)
                return data

            def readinto(self, buffer):
                count = super().readinto(buffer)
                counter.read_bytes += count or 0
                return count

        return CountedFile(file, 'rb')


def write_one_line(path, size):
    """Write a file that is one line of ``size`` bytes plus its newline, in 1 MB chunks."""
    with open(path, 'w') as handle:
        for _ in range(size // 1_000_000):
            handle.write('w' * 1_000_000)
        handle.write('the end\n')


def test_log_tail_of_one_huge_line_reads_a_bounded_amount(tmp_path):
    write_one_line(tmp_path / 'arc.log', 20_000_000)
    counting = CountingOpen()
    with mock.patch('builtins.open', counting):
        reply = tools.log_tail(str(tmp_path), lines=MAX_LOG_LINES)
    assert counting.read_bytes <= 2_000_000
    assert reply_size(reply) <= MAX_REPLY_BYTES
    assert reply['first_line_cut'] is True
    assert reply['lines'][0].startswith('[start not read]')
    assert 'its start was not read' in reply['truncated_reason']
    assert reply['earlier_lines_exist'] is True


def test_log_tail_missing_log(tmp_path):
    (tmp_path / 'input.yml').write_text('project: x')
    with pytest.raises(ToolError, match='has not started'):
        tools.log_tail(str(tmp_path))


def test_safe_loader_keeps_no_as_string():
    assert yaml.load('label: NO\nflag: true\nother: yes', Loader=tools.ArcYamlLoader) == \
        {'label': 'NO', 'flag': True, 'other': 'yes'}


# Reasons set by a tool are kept by the byte cap, and nothing is written after it

def write_failed_record(project, stderr_lines):
    """Write a failed run's record and its stderr log, as the runner would leave them."""
    (project / tools.STDERR_LOG).write_text('\n'.join(stderr_lines) + '\n')
    record_path(project).write_text(json.dumps({'kind': 'start', 'pid': 1, 'started': 'then', 'ended': 'then',
                                                'exit_code': 1, 'outcome': 'failed', 'stderr_offset': 0}))


def test_validate_keeps_its_reason_under_the_byte_cap(tmp_path):
    lines = ['project: many_long_errors'] + [f'? bogus_{i:02d}_' + 'k' * 1500 + '\n: 1' for i in range(80)]
    (tmp_path / 'input.yml').write_text('\n'.join(lines))
    reply = tools.validate_input(str(tmp_path))
    assert reply_size(reply) <= MAX_REPLY_BYTES
    assert 'only the first 50 of 80 errors are listed' in reply['truncated_reason']
    assert 'dropped by the byte cap' in reply['truncated_reason']


def test_status_keeps_its_reason_under_the_byte_cap(tmp_path):
    write_failed_record(tmp_path, ['"' * 3000 for _ in range(19)] + ['ValueError: boom'])
    (tmp_path / 'restart.yml').write_text(yaml.safe_dump({
        'project': 'p', 'output': {f'species_{i}_' + 's' * 3000: {'convergence': None} for i in range(50)}}))
    reply = tools.run_status(str(tmp_path))
    assert reply_size(reply) <= MAX_REPLY_BYTES
    assert 'some stderr lines were longer than the line cap' in reply['truncated_reason']
    assert 'dropped by the byte cap' in reply['truncated_reason']


def test_log_tail_keeps_its_reason_under_the_byte_cap(tmp_path):
    (tmp_path / 'arc.log').write_text(('"' * 3000 + '\n') * 200)
    reply = tools.log_tail(str(tmp_path), lines=200)
    assert reply_size(reply) <= MAX_REPLY_BYTES
    assert 'some lines were longer than the line cap' in reply['truncated_reason']
    assert 'dropped by the byte cap' in reply['truncated_reason']


def test_log_tail_over_the_byte_cap_keeps_the_newest_lines(tmp_path):
    (tmp_path / 'arc.log').write_text(('"' * 1900 + '\n') * 199 + 'the last line\n')
    reply = tools.log_tail(str(tmp_path), lines=200)
    assert reply_size(reply) <= MAX_REPLY_BYTES
    assert isinstance(reply['lines'], list) and 1 < len(reply['lines']) < 200
    assert reply['lines'][-1] == 'the last line'
    assert reply['line_count'] == len(reply['lines'])
    assert reply['earlier_lines_exist'] is True


def test_status_over_the_byte_cap_keeps_the_end_of_the_traceback(tmp_path):
    write_failed_record(tmp_path, ['\\"' * 1000 for _ in range(19)] + ['ValueError: boom'])
    (tmp_path / 'restart.yml').write_text(yaml.safe_dump({
        'project': 'p', 'output': {'H2O': {'convergence': None}},
        'running_jobs': {f'species_{i}_' + 'r' * 100: ['opt_a1'] for i in range(400)}}))
    reply = tools.run_status(str(tmp_path))
    assert reply_size(reply) <= MAX_REPLY_BYTES
    tail = reply['last_run']['stderr_tail']
    assert isinstance(tail['lines'], list) and tail['lines'][-1] == 'ValueError: boom'
    assert tail['line_count'] == len(tail['lines'])


def test_status_stderr_tail_of_one_huge_line_reads_a_bounded_amount(tmp_path):
    (tmp_path / 'input.yml').write_text('project: p\n')
    write_failed_record(tmp_path, [])
    write_one_line(tmp_path / tools.STDERR_LOG, 20_000_000)
    counting = CountingOpen()
    with mock.patch('builtins.open', counting):
        reply = tools.run_status(str(tmp_path))
    assert counting.read_bytes <= 200_000
    assert reply_size(reply) <= MAX_REPLY_BYTES
    tail = reply['last_run']['stderr_tail']
    assert tail['first_line_cut'] is True
    assert tail['lines'][0].startswith('[start not read]')
    assert 'its start was not read' in reply['truncated_reason']


# arc_read_results says whether its results come from the run before the current one

def launch_and_finish(project, exit_code=None):
    """Take the run lock as a launch does, naming this process; with an exit code, end the run through finish_run."""
    with RunLock(project, 'start') as lock:
        lock.set_owner(os.getpid())
    if exit_code is not None:
        assert finish_run(project, os.getpid(), exit_code)


def age_output(project, seconds):
    """Set output/output.yml's modification time this many seconds from now (negative: in the past)."""
    output_yml = project / 'output' / 'output.yml'
    stamp = time.time() + seconds
    os.utime(output_yml, (stamp, stamp))


def test_results_stale_while_a_run_is_live(finished_project):
    age_output(finished_project, -100)
    launch_and_finish(finished_project)
    reply = tools.read_results(str(finished_project), 'species')
    assert reply['stale'] is True
    assert reply['stale_note'].startswith(tools.STALE_NOTE)
    assert list(reply)[:5] == ['file', 'section', 'output_yml_mtime', 'stale', 'stale_note']


def test_results_stale_after_a_launch_that_failed_before_writing(finished_project):
    age_output(finished_project, -100)
    launch_and_finish(finished_project, exit_code=1)
    assert not lock_path(finished_project).exists()
    reply = tools.read_results(str(finished_project), 'species')
    assert reply['stale'] is True and 'did not write output.yml' in reply['stale_note']


def test_results_stale_unknown_without_a_launch_record(finished_project):
    reply = tools.read_results(str(finished_project), 'species')
    assert reply['stale'] == 'unknown'
    assert 'stale_note' not in reply and 'no record' in reply['stale_reason']


def test_results_fresh_after_the_launch_wrote_them(finished_project):
    launch_and_finish(finished_project, exit_code=0)
    age_output(finished_project, 10)
    reply = tools.read_results(str(finished_project), 'species')
    assert reply['stale'] is False and 'stale_note' not in reply
    assert reply['output_yml_mtime']


def test_results_stale_label_survives_the_byte_cap(finished_project):
    age_output(finished_project, -100)
    launch_and_finish(finished_project, exit_code=1)
    reply = tools.read_results(str(finished_project), 'species', label='L' * 100_000)
    assert reply_size(reply) <= MAX_REPLY_BYTES and reply['truncated'] is True
    assert reply['stale'] is True and reply['stale_note'].startswith(tools.STALE_NOTE)


def test_status_reports_a_stderr_tail_cut_by_its_byte_cap(tmp_path):
    (tmp_path / 'input.yml').write_text('project: p\n')
    write_failed_record(tmp_path, ['e' * 1000 for _ in range(20)])
    reply = tools.run_status(str(tmp_path))
    assert reply['last_run']['stderr_tail']['truncated'] is True
    assert reply['truncated'] is True
    assert 'last_run.stderr_tail: lines:' in reply['truncated_reason']
    assert 'dropped by the byte cap' in reply['truncated_reason']


def test_results_written_during_the_read_are_not_called_fresh(finished_project):
    age_output(finished_project, -100)
    launch_and_finish(finished_project, exit_code=1)
    real_load = tools.load_yaml

    def load_then_new_run_writes(path):
        content = real_load(path)
        age_output(finished_project, 10)
        return content

    with mock.patch.object(tools, 'load_yaml', load_then_new_run_writes):
        reply = tools.read_results(str(finished_project), 'species')
    assert reply['stale'] is True
