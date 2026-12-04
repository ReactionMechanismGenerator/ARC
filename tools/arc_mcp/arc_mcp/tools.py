"""
The seven tools, as plain functions that return bounded dictionaries.

``arc`` is imported only inside ``validate_input`` and ``list_capabilities``, one import at a time
(the SDK runs tool calls in worker threads, and two first imports of ``arc`` in parallel threads
deadlock); the other tools read ARC's files with PyYAML and never load ``arc``.
"""

import datetime
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from arc_mcp.bounds import (DEFAULT_LOG_LINES, DEFAULT_PAGE, MAX_ERRORS, MAX_LINE_CHARS, MAX_LOG_LINES,
                            clamp, cut_line, fit_reply, page)
from arc_mcp.liveness import (DIR_LOCK_WAIT, DirectoryBusy, LiveRun, RunLock, live_state, lock_path,
                              read_run_record)
from arc_mcp.paths import ToolError, resolve_project, resolve_yml_file

RESULT_SECTIONS = ('species', 'transition_states', 'reactions', 'metadata')
LIST_SECTIONS = ('species', 'transition_states', 'reactions')
STDOUT_LOG = 'arc_mcp_stdout.log'
STDERR_LOG = 'arc_mcp_stderr.log'
YAML_RETRY_DELAY = 0.5
LOG_READ_BLOCK = 64 * 1024
TAIL_READ_BYTES_PER_LINE = 4 * MAX_LINE_CHARS + 1
START_NOT_READ = '[start not read] '
START_NOT_READ_REASON = ('the read stopped at its byte budget inside one long line: the oldest line read is '
                         'marked "[start not read]", and its start was not read')
STDERR_TAIL_LINES = 20
STDERR_TAIL_BYTES = 16_000
STALE_NOTE = 'these results are from the run before the current one'
STALENESS_KEYS = ('output_yml_mtime', 'stale', 'stale_note', 'stale_reason')
MAX_WAIT_SECONDS = 60
WAIT_POLL_SECONDS = 1.0
END_GROUP_WAIT = 5.0

_children: list[subprocess.Popen] = []
_CHILDREN_LOCK = threading.Lock()
_ARC_IMPORT_LOCK = threading.Lock()


class ArcYamlLoader(yaml.FullLoader):
    """A copy of ARC's ``ARCYAMLLoader`` (arc/common.py) that needs no ``arc`` import: FullLoader
    (ARC's restart.yml holds Python tuples), reading only true/false as booleans so a label such
    as ``NO`` stays a string. A test checks it reads ARC's files as ARC does."""


ArcYamlLoader.yaml_implicit_resolvers = {
    first_char: [(tag, regexp) for tag, regexp in resolvers if tag != 'tag:yaml.org,2002:bool']
    for first_char, resolvers in yaml.FullLoader.yaml_implicit_resolvers.items()
}
ArcYamlLoader.add_implicit_resolver('tag:yaml.org,2002:bool',
                                        re.compile(r'^(?:true|True|TRUE|false|False|FALSE)$'),
                                        list('tTfF'))


@dataclass
class ServerConfig:
    """
    How the server was started.

    Args:
        allow_runs (bool): Whether the act tools may start runs.
        arc_py (Path | None): The ARC.py script the act tools run.
        python (str): The Python interpreter that runs ARC.
        proc_root (str): The proc file system root used by the live-run scan.
    """
    allow_runs: bool = False
    arc_py: Path | None = None
    python: str = sys.executable
    proc_root: str = '/proc'


def load_yaml(path: Path) -> Any:
    """
    Read a YAML file written by ARC without importing ``arc``.

    Args:
        path (Path): The file.

    Returns:
        Any: The content.
    """
    with open(path) as handle:
        return yaml.load(handle, Loader=ArcYamlLoader)


def _mtime(path: Path) -> str:
    """Get a file's modification time as local ISO text."""
    return datetime.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec='seconds')


def _reap_children() -> None:
    """
    Collect runners this server started that have exited, so none lingers as a zombie.

    Tool calls run in worker threads, so the list is read and changed only under its lock. The
    lock covers the list and the non-blocking ``poll()`` only, never a wait.
    """
    with _CHILDREN_LOCK:
        _children[:] = [child for child in _children if child.poll() is None]


def validate_input(path: str) -> dict:
    """
    Validate an ARC input file against ARC's input schema.

    Args:
        path (str): An input file, or a project directory holding input.yml.

    Returns:
        dict: ``valid``, ``file``, ``errors`` (``{field, message}``), ``error_count``, ``truncated``.
    """
    with _ARC_IMPORT_LOCK:
        from pydantic import ValidationError
        from arc.common import read_yaml_file
        from arc.schema import validate_input_dict

    input_file = resolve_yml_file(path, 'input.yml')
    reply = {'file': str(input_file), 'valid': False, 'errors': [], 'error_count': 0}
    try:
        content = read_yaml_file(str(input_file))
    except yaml.YAMLError as error:
        reply['errors'] = [{'field': '<yaml>', 'message': cut_line(str(error))[0]}]
        reply['error_count'] = 1
        return fit_reply(reply, 'errors')
    if not isinstance(content, dict):
        reply['errors'] = [{'field': '<file>', 'message': f'An ARC input file must hold a mapping of options, '
                                                          f'got {type(content).__name__}.'}]
        reply['error_count'] = 1
        return fit_reply(reply, 'errors')
    content.pop('tckdb', None)
    try:
        validate_input_dict(content)
    except ValidationError as error:
        errors = [{'field': '.'.join(str(part) for part in item['loc']) or '<root>',
                   'message': cut_line(item['msg'])[0]} for item in error.errors()]
        reply['error_count'] = len(errors)
        reply['errors'] = errors[:MAX_ERRORS]
        if len(errors) > MAX_ERRORS:
            reply['truncated'] = True
            reply['truncated_reason'] = f'only the first {MAX_ERRORS} of {len(errors)} errors are listed'
        return fit_reply(reply, 'errors')
    except Exception as error:
        reply['errors'] = [{'field': '<input>', 'message': cut_line(f'{type(error).__name__}: {error}')[0]}]
        reply['error_count'] = 1
        return fit_reply(reply, 'errors')
    reply['valid'] = True
    return fit_reply(reply)


def _level_value(value: Any) -> Any:
    """Keep a level of theory if it is text or a flat mapping of scalars; otherwise give its text."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, (str, int, float, bool, type(None)))
                                       for k, v in value.items()):
        return dict(value)
    return str(value)


def list_capabilities(settings: dict | None = None) -> dict:
    """
    Report ARC's default levels of theory, supported ESS, and ESS-to-server-name map.

    The reply is built from an allow-list of fields. The ``servers`` settings, which hold host
    addresses, user names and key paths, are never read.

    Args:
        settings (dict, optional): ARC's settings; defaults to ``arc.imports.settings``.

    Returns:
        dict: ``default_levels_of_theory``, ``supported_ess``, ``ess_servers``, and ``notes``
            for any field that was missing or of an unexpected type.
    """
    if settings is None:
        with _ARC_IMPORT_LOCK:
            from arc.imports import settings as arc_settings
        settings = arc_settings
    reply: dict = {}
    notes = []

    levels = settings.get('default_levels_of_theory')
    if isinstance(levels, dict):
        reply['default_levels_of_theory'] = {str(job): _level_value(level) for job, level in levels.items()}
    else:
        notes.append('default_levels_of_theory is missing or not a mapping')

    ess = settings.get('supported_ess')
    if isinstance(ess, (list, tuple)):
        reply['supported_ess'] = [name for name in ess if isinstance(name, str)]
    else:
        notes.append('supported_ess is missing or not a list')

    ess_settings = settings.get('global_ess_settings')
    if isinstance(ess_settings, dict):
        ess_servers = {}
        for name, servers in ess_settings.items():
            names = [servers] if isinstance(servers, str) else servers
            if isinstance(names, (list, tuple)):
                ess_servers[str(name)] = [server for server in names if isinstance(server, str)]
            else:
                notes.append(f'global_ess_settings[{name!r}] is not a server name or a list of names')
        reply['ess_servers'] = ess_servers
    else:
        notes.append('global_ess_settings is missing or not a mapping')

    if notes:
        reply['notes'] = notes
    return fit_reply(reply)


def _read_restart(restart: Path) -> tuple[Any, str | None]:
    """Read restart.yml, retrying once: ARC rewrites it in place, so a read can catch a partial file."""
    try:
        return load_yaml(restart), None
    except (yaml.YAMLError, OSError):
        time.sleep(YAML_RETRY_DELAY)
    try:
        return load_yaml(restart), None
    except (yaml.YAMLError, OSError) as error:
        return None, cut_line(f'{type(error).__name__}: {error}')[0]


def _bounded_tail(path: Path, count: int, start: int = 0) -> dict:
    """Get the last lines of a text file after byte offset ``start``, under the same caps as arc_log_tail."""
    tail, more_before, first_cut = _tail_lines(path, count, start)
    lines, cut_any = [], False
    for line in tail:
        text, cut = cut_line(line)
        lines.append(text)
        cut_any = cut_any or cut
    reply = {'file': str(path), 'lines': lines, 'line_count': len(lines),
             'earlier_lines_exist': more_before, 'lines_cut': cut_any}
    if first_cut:
        reply['first_line_cut'] = True
    return reply


def _stderr_tail(project: Path, offset: int | None) -> dict:
    """Get the stderr lines a run wrote: those after its launch offset in the append-only stderr log."""
    stderr_log = project / STDERR_LOG
    if not stderr_log.is_file():
        return {'file': str(stderr_log), 'lines': [], 'note': 'there is no stderr log'}
    size = stderr_log.stat().st_size
    if offset is None:
        tail = _bounded_tail(stderr_log, STDERR_TAIL_LINES)
        tail['note'] = 'the stderr offset of this run is unknown, so these lines may come from earlier runs'
        return tail
    if size <= offset:
        note = ('this run wrote nothing to stderr' if size == offset else
                'the stderr log is shorter than when this run started (it was cut), so this run\'s lines cannot be told apart')
        return {'file': str(stderr_log), 'lines': [], 'note': note}
    return _bounded_tail(stderr_log, STDERR_TAIL_LINES, start=offset)


def _last_run(project: Path, live: bool | None) -> dict | None:
    """
    Report how the last run started by this server ended, with this run's stderr when it did not end well.

    Args:
        project (Path): The project directory.
        live (bool | None): Whether a run is live now (None if unknown).

    Returns:
        dict | None: The report, or None if this server has not run ARC here.
    """
    record = read_run_record(project)
    if record is None:
        return None
    report = {key: record.get(key) for key in ('kind', 'pid', 'started', 'ended', 'exit_code', 'outcome', 'note',
                                               'arc_pids')
              if record.get(key) is not None or key == 'exit_code'}
    report.setdefault('outcome', 'unknown')
    if report['outcome'] == 'running_without_wrapper' and live is False:
        report['outcome'] = 'unknown'
        report['note'] = ('ended, exit code unknown: the wrapper died while ARC was still running, '
                          'and ARC has since exited')
    if report['outcome'] == 'unknown' and 'note' not in report:
        report['note'] = 'ended, exit code unknown'
    if report['outcome'] != 'ok':
        tail = _stderr_tail(project, record.get('stderr_offset'))
        if isinstance(tail.get('lines'), list):
            tail = fit_reply(tail, 'lines', max_bytes=STDERR_TAIL_BYTES, drop_from='start',
                             count_key='line_count', earlier_key='earlier_lines_exist')
        report['stderr_tail'] = tail
    return report


def _wait_for_change(project: Path, wait_seconds: int, cfg: ServerConfig, deadline: float) -> dict:
    """
    Wait until a live run ends or output/output.yml appears, for at most MAX_WAIT_SECONDS.

    Each check takes the directory flock only for the moment it reads the lock; the flock is
    never held while sleeping, so a start, restart or status call from another client is not
    kept waiting. No check waits for the flock past the deadline.

    Args:
        project (Path): The project directory.
        wait_seconds (int): The requested wait.
        cfg (ServerConfig): The server configuration.
        deadline (float): When the wait ends (``time.monotonic()``): now plus the clamped wait.

    Returns:
        dict: The wait report.
    """
    seconds, clamped = clamp(wait_seconds, 0, MAX_WAIT_SECONDS)
    info: dict = {'requested_seconds': wait_seconds}
    if clamped:
        info['note'] = f'wait_seconds clamped to {seconds} (allowed 0-{MAX_WAIT_SECONDS})'
    output_yml = project / 'output' / 'output.yml'
    began = deadline - seconds

    def snapshot() -> tuple[bool, bool]:
        flock_wait = max(0.0, deadline - time.monotonic())
        return bool(live_state(project, cfg.proc_root, wait=flock_wait)['live']), output_yml.is_file()

    first = snapshot()
    ended_by = 'not_live'
    if first[0]:
        ended_by = 'timeout'
        while (remaining := deadline - time.monotonic()) > 0:
            time.sleep(min(WAIT_POLL_SECONDS, remaining))
            try:
                if snapshot() != first:
                    ended_by = 'change'
                    break
            except DirectoryBusy:
                continue
    info['ended_by'] = ended_by
    info['waited_seconds'] = round(time.monotonic() - began, 1)
    if ended_by == 'not_live':
        info['note'] = '; '.join(filter(None, [info.get('note'), 'no run is live, so there was nothing to wait for']))
    return info


def run_status(path: str, offset: int = 0, limit: int = DEFAULT_PAGE, cfg: ServerConfig | None = None,
               wait_seconds: int = 0) -> dict:
    """
    Report whether a run is live in a project, and its progress from restart.yml.

    Args:
        path (str): The project directory, or a file in it.
        offset (int, optional): The first species to list.
        limit (int, optional): How many species to list.
        cfg (ServerConfig, optional): The server configuration.
        wait_seconds (int, optional): First wait up to this many seconds (at most MAX_WAIT_SECONDS)
            for a live run to end or output/output.yml to appear; 0 answers at once. With a wait,
            the call takes at most ``wait_seconds`` plus one poll interval (WAIT_POLL_SECONDS), even
            while another call holds the directory flock.

    Returns:
        dict: The live state and its source, restart.yml's progress and modification time,
            and whether output/output.yml exists.
    """
    cfg = cfg or ServerConfig()
    _reap_children()
    project = resolve_project(path)
    reply: dict = {'project_dir': str(project)}
    flock_wait = DIR_LOCK_WAIT
    if wait_seconds:
        deadline = time.monotonic() + clamp(wait_seconds, 0, MAX_WAIT_SECONDS)[0]
        try:
            reply['wait'] = _wait_for_change(project, wait_seconds, cfg, deadline)
        except DirectoryBusy as error:
            reply['wait'] = {'requested_seconds': wait_seconds, 'ended_by': 'busy', 'note': str(error)}
        flock_wait = max(deadline - time.monotonic(), WAIT_POLL_SECONDS)
        _reap_children()
    try:
        reply.update(live_state(project, cfg.proc_root, clear_stale=True, wait=flock_wait))
    except DirectoryBusy as error:
        reply.update({'live': None, 'live_by': 'unknown', 'live_note': str(error)})
    last_run = _last_run(project, reply.get('live'))
    if last_run is not None:
        reply['last_run'] = last_run
    restart = project / 'restart.yml'
    reply['restart'] = {'path': str(restart), 'exists': restart.is_file()}
    species = []
    if restart.is_file():
        reply['restart']['mtime'] = _mtime(restart)
        content, error = _read_restart(restart)
        if error:
            reply['restart']['read_error'] = error
        elif isinstance(content, dict):
            output = content.get('output') if isinstance(content.get('output'), dict) else {}
            species = [{'label': str(label),
                        'convergence': entry.get('convergence') if isinstance(entry, dict) else None}
                       for label, entry in output.items()]
            running = content.get('running_jobs')
            if isinstance(running, dict):
                reply['running_jobs'] = {str(label): len(jobs) if isinstance(jobs, list) else 0
                                         for label, jobs in running.items()}
                reply['running_job_total'] = sum(reply['running_jobs'].values())
            if not output and 'output' not in content:
                reply['restart']['note'] = 'restart.yml has no output section yet'
    chunk, meta = page(species, offset, limit)
    reply['species'] = chunk
    reply['species_page'] = meta
    reply['converged_count'] = sum(1 for entry in species if entry['convergence'] is True)
    output_yml = project / 'output' / 'output.yml'
    reply['output_yml_exists'] = output_yml.is_file()
    if reply['output_yml_exists']:
        reply['output_yml_mtime'] = _mtime(output_yml)
    stderr_tail = last_run.get('stderr_tail', {}) if last_run is not None else {}
    reasons = []
    if stderr_tail.get('first_line_cut'):
        reasons.append(f'stderr: {START_NOT_READ_REASON}')
    if stderr_tail.get('lines_cut'):
        reasons.append('some stderr lines were longer than the line cap and were cut')
    if stderr_tail.get('truncated'):
        reasons.append(f'last_run.stderr_tail: {stderr_tail.get("truncated_reason")}')
    if reasons:
        reply['truncated'] = True
        reply['truncated_reason'] = '; '.join(reasons)
    return fit_reply(reply, 'species', cut_last=('last_run',), page_key='species_page')


def _launch_second(stamp: Any) -> float | None:
    """Get the epoch second of a launch stamp written as local ISO text (``created``/``started``)."""
    if not isinstance(stamp, str):
        return None
    try:
        return datetime.datetime.fromisoformat(stamp).timestamp()
    except ValueError:
        return None


def _results_staleness(project: Path, output_yml: Path) -> dict:
    """
    Tell whether output/output.yml predates the last run this server launched in the project.

    ARC rewrites output.yml only when a run ends, so while a run is live, or after one that ended
    without writing it, the file holds the run before. Launch stamps are kept to the second, so the
    file counts as newer only when written at least one second after the launch second. Call it
    before reading the file: a run that writes the file in between then errs toward ``stale``.

    Args:
        project (Path): The project directory.
        output_yml (Path): Its output/output.yml.

    Returns:
        dict: ``output_yml_mtime``, ``stale`` (True, False, or 'unknown') and, when stale is True,
            ``stale_note``; when 'unknown', ``stale_reason``.
    """
    mtime = output_yml.stat().st_mtime
    info: dict = {'output_yml_mtime': _mtime(output_yml)}
    try:
        state = live_state(project)
    except DirectoryBusy:
        return {**info, 'stale': 'unknown', 'stale_reason': 'the project directory was busy, so whether a run '
                                                            'is live could not be checked'}
    if state['live']:
        return {**info, 'stale': True, 'stale_note': f'{STALE_NOTE}: a run is live in this directory, and ARC '
                                                     f'rewrites output.yml only when a run ends'}
    if state['lock'] is not None:
        launched = _launch_second(state['lock'].get('created'))
    else:
        record = read_run_record(project)
        if record is None:
            return {**info, 'stale': 'unknown', 'stale_reason': 'this server has no record of a run here, so '
                                                                'which run wrote output.yml is not known'}
        launched = _launch_second(record.get('started'))
    if launched is None:
        return {**info, 'stale': 'unknown', 'stale_reason': 'the last launch here has no readable start time'}
    if mtime >= launched + 1:
        return {**info, 'stale': False}
    return {**info, 'stale': True, 'stale_note': f'{STALE_NOTE}: the last run launched here did not write '
                                                 f'output.yml, which is older than that launch'}


def read_results(path: str, section: str, offset: int = 0, limit: int = DEFAULT_PAGE,
                 label: str | None = None) -> dict:
    """
    Read one section of a finished run's output/output.yml.

    Args:
        path (str): The project directory, or a file in it.
        section (str): species, transition_states, reactions, or metadata.
        offset (int, optional): The first entry to return.
        limit (int, optional): How many entries to return.
        label (str, optional): Return only the entry with this label.

    Returns:
        dict: ``section``, ``items``, ``total``, ``offset``, ``next_offset``, ``truncated``.
    """
    if section not in RESULT_SECTIONS:
        raise ToolError(f'section must be one of {", ".join(RESULT_SECTIONS)}; got {section!r}.')
    project = resolve_project(path)
    output_yml = project / 'output' / 'output.yml'
    if not output_yml.is_file():
        raise ToolError(f'Fact: {output_yml} does not exist. Inference: the run may not have finished; '
                        f'older ARC versions also never write output.yml (they keep results under output/Species '
                        f'and output/status.yml), so a finished old run looks the same. Use arc_run_status to '
                        f'see whether a run is live, its last exit code, and per-species convergence.')
    staleness = _results_staleness(project, output_yml)
    content = load_yaml(output_yml)
    if not isinstance(content, dict):
        raise ToolError(f'{output_yml} does not hold a mapping.')
    reply: dict = {'file': str(output_yml), 'section': section, **staleness}
    if section == 'metadata':
        items = [{key: value} for key, value in content.items() if key not in LIST_SECTIONS]
    else:
        items = content.get(section) or []
        if not isinstance(items, list):
            raise ToolError(f'{section} in {output_yml} is not a list.')
    if label is not None:
        items = [item for item in items if isinstance(item, dict) and item.get('label') == label]
        reply['label'] = label
        if not items:
            reply['note'] = f'no entry labelled {label!r} in {section}'
    chunk, meta = page(items, offset, limit)
    reply['items'] = chunk
    reply.update(meta)
    return fit_reply(reply, 'items', cut_last=STALENESS_KEYS)


def _tail_lines(path: Path, count: int, start: int = 0) -> tuple[list[str], bool, bool]:
    """
    Read the last lines of a file after byte offset ``start``, block by block from its end.

    At most ``count * TAIL_READ_BYTES_PER_LINE`` bytes are read: enough for ``count`` lines of
    the length ``cut_line`` keeps, so one huge line is never read whole.

    Args:
        path (Path): The file.
        count (int): How many lines.
        start (int, optional): The byte offset before which nothing is read.

    Returns:
        tuple[list[str], bool, bool]: The lines (oldest first); whether earlier lines exist;
            whether the oldest line's start was not read (it is then marked with START_NOT_READ).
    """
    budget = max(count, 1) * TAIL_READ_BYTES_PER_LINE
    with open(path, 'rb') as handle:
        handle.seek(0, os.SEEK_END)
        position = handle.tell()
        start = min(max(start, 0), position)
        floor = max(start, position - budget)
        blocks, newlines = [], 0
        while position > floor and newlines <= count:
            step = min(LOG_READ_BLOCK, position - floor)
            position -= step
            handle.seek(position)
            block = handle.read(step)
            blocks.append(block)
            newlines += block.count(b'\n')
        partial = False
        if position > start:
            handle.seek(position - 1)
            partial = handle.read(1) != b'\n'
    data = b''.join(reversed(blocks))
    lines = data.decode('utf-8', errors='replace').splitlines()
    more_before = position > start or len(lines) > count
    first_cut = partial and 0 < len(lines) <= count
    lines = lines[-count:] if count else []
    if first_cut:
        lines[0] = START_NOT_READ + lines[0]
    return lines, more_before, first_cut


def log_tail(path: str, lines: int = DEFAULT_LOG_LINES) -> dict:
    """
    Return the last lines of a project's arc.log.

    Args:
        path (str): The project directory, or a file in it.
        lines (int, optional): How many lines, 1 to MAX_LOG_LINES.

    Returns:
        dict: ``file``, ``lines`` (oldest first), ``line_count``, ``earlier_lines_exist``, ``truncated``.
    """
    project = resolve_project(path)
    log = project / 'arc.log'
    if not log.is_file():
        raise ToolError(f'{log} does not exist: ARC has not started in this directory.')
    count, clamped = clamp(lines, 1, MAX_LOG_LINES)
    tail, more_before, first_cut = _tail_lines(log, count)
    cut_any = False
    out = []
    for line in tail:
        text, cut = cut_line(line)
        out.append(text)
        cut_any = cut_any or cut
    reply: dict = {'file': str(log), 'mtime': _mtime(log), 'lines': out, 'line_count': len(out),
                   'earlier_lines_exist': more_before}
    if clamped:
        reply['note'] = f'lines clamped to {count} (allowed 1-{MAX_LOG_LINES})'
    reasons = []
    if first_cut:
        reply['first_line_cut'] = True
        reasons.append(START_NOT_READ_REASON)
    if cut_any:
        reasons.append('some lines were longer than the line cap and were cut')
    if reasons:
        reply['truncated'] = True
        reply['truncated_reason'] = '; '.join(reasons)
    return fit_reply(reply, 'lines', drop_from='start', count_key='line_count', earlier_key='earlier_lines_exist')


def _declared_project_dir(input_file: Path) -> str | None:
    """Get the project_directory an input file sets, if any."""
    try:
        content = load_yaml(input_file)
    except (yaml.YAMLError, OSError):
        return None
    if isinstance(content, dict) and content.get('project_directory'):
        return str(content['project_directory'])
    return None


def _require_runs(cfg: ServerConfig) -> None:
    """Refuse unless the server was started with --allow-runs and ARC.py exists."""
    if not cfg.allow_runs:
        raise ToolError('Runs are disabled: this server was started without --allow-runs. '
                        'Ask the user to restart the server with --allow-runs to enable arc_start_run '
                        'and arc_restart_run.')
    if cfg.arc_py is None or not Path(cfg.arc_py).is_file():
        raise ToolError(f'ARC.py was not found at {cfg.arc_py}; start the server with --arc-py <path to ARC.py>.')


def _end_group(runner: subprocess.Popen) -> bool:
    """
    Kill a runner's process group (the runner and ARC) and reap the runner.

    Args:
        runner (subprocess.Popen): The runner, started in its own session.

    Returns:
        bool: Whether the group was ended and the runner reaped.
    """
    try:
        os.killpg(runner.pid, signal.SIGKILL)
    except ProcessLookupError:
        # the group has already exited; nothing to end
        pass
    except OSError:
        # the group could not be signalled, so it may still run; report it as not ended
        return False
    try:
        runner.wait(timeout=END_GROUP_WAIT)
    except subprocess.TimeoutExpired:
        # the runner did not exit in time; report it as not reaped so the caller keeps the lock
        return False
    return True


def _abandon_launch(lock: RunLock, runner: subprocess.Popen, error: Exception) -> None:
    """
    Undo a launch whose lock could not be handed to the runner; called under the directory flock.

    The runner's group is killed (SIGKILL, so the runner records nothing) and reaped, and the
    lock is then removed by the ``RunLock`` block. If the group cannot be ended, the lock is kept
    so that no second run starts beside it.

    Args:
        lock (RunLock): The launch's lock.
        runner (subprocess.Popen): The runner.
        error (Exception): Why the handoff failed.

    Raises:
        ToolError: Always.
    """
    if _end_group(runner):
        raise ToolError(f'The lock could not be handed to the runner ({error}); the run (pid {runner.pid}) '
                        f'was stopped and its lock removed. Try again.') from None
    lock.keep = True
    with _CHILDREN_LOCK:
        _children.append(runner)
    raise ToolError(f'The lock could not be handed to the runner ({error}), and the run (pid {runner.pid}) '
                    f'could not be stopped. The lock {lock_path(lock.project)} is kept so that no second run '
                    f'starts here; remove it once pid {runner.pid} has exited.') from None


def _launch(input_file: Path, kind: str, cfg: ServerConfig) -> dict:
    """Start the runner on one input or restart file, under the run lock."""
    project = input_file.parent
    declared = _declared_project_dir(input_file)
    # ARC uses the value verbatim with cwd=project and never expands '~' (ARC.py, arc/main.py:290-292).
    if declared is not None and Path(os.path.realpath(os.path.join(project, declared))) != project:
        raise ToolError(f'{input_file.name} sets project_directory to {declared}, which is not {project}. '
                        f'The live-run check guards the directory that holds the file, so this server '
                        f'does not start it; remove project_directory or move the file there.')
    _reap_children()
    stdout_log = project / STDOUT_LOG
    stderr_log = project / STDERR_LOG
    try:
        with RunLock(project, kind, proc_root=cfg.proc_root) as lock:
            lock.stderr_offset = stderr_log.stat().st_size if stderr_log.is_file() else 0
            with open(stdout_log, 'ab') as out, open(stderr_log, 'ab') as err:
                runner = subprocess.Popen(
                    [sys.executable, '-m', 'arc_mcp.runner', cfg.python, str(cfg.arc_py), str(input_file),
                     str(project)],
                    cwd=project, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
            try:
                lock.set_owner(runner.pid)
            except Exception as error:
                _abandon_launch(lock, runner, error)
            with _CHILDREN_LOCK:
                _children.append(runner)
            scan = lock.scan
            replaced = lock.replaced
            previous_run = lock.previous_run
    except LiveRun as error:
        raise ToolError(f'{error} Refusing to start a second run in the same directory; '
                        f'use arc_run_status to follow the live one.') from None
    except DirectoryBusy as error:
        raise ToolError(str(error)) from None
    reply: dict = {'started': True, 'kind': kind, 'pid': runner.pid, 'project_dir': str(project),
                   'input_file': str(input_file), 'stdout_log': str(stdout_log), 'stderr_log': str(stderr_log),
                   'note': 'The run continues in the background. Poll arc_run_status to follow it, '
                           'and arc_log_tail to read arc.log.'}
    if replaced:
        reply['replaced_stale_lock'] = replaced
    if previous_run is not None:
        code = previous_run.get('exit_code')
        reply['previous_run'] = {key: previous_run.get(key) for key in ('kind', 'pid', 'ended', 'exit_code', 'outcome')}
        reply['previous_run_note'] = (
            f'A previous run in this directory had already ended '
            f'({"exit code " + str(code) if code is not None else "exit code unknown"}), '
            f'so this start was allowed; nothing was live.')
    if scan is not None and (not scan.available or scan.unresolved):
        reply['proc_scan'] = scan.as_dict()
    return fit_reply(reply)


def start_run(path: str, cfg: ServerConfig) -> dict:
    """
    Start a new ARC run on an input file, detached, and return at once.

    Args:
        path (str): An input file, or a project directory holding input.yml.
        cfg (ServerConfig): The server configuration.

    Returns:
        dict: ``pid``, ``project_dir``, ``input_file``, ``stdout_log``, ``stderr_log``.
    """
    _require_runs(cfg)
    return _launch(resolve_yml_file(path, 'input.yml'), 'start', cfg)


def restart_run(path: str, cfg: ServerConfig) -> dict:
    """
    Restart an ARC run from its restart.yml, detached, and return at once.

    Args:
        path (str): A project directory holding restart.yml, or that file.
        cfg (ServerConfig): The server configuration.

    Returns:
        dict: ``pid``, ``project_dir``, ``input_file``, ``stdout_log``, ``stderr_log``.
    """
    _require_runs(cfg)
    restart = resolve_yml_file(path, 'restart.yml')
    if restart.name != 'restart.yml':
        raise ToolError(f'{restart} is not a restart.yml file; arc_restart_run continues a run from restart.yml.')
    return _launch(restart, 'restart', cfg)
