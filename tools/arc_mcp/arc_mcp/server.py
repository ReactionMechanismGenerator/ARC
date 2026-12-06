"""
The stdio MCP server: seven tools, their descriptions, and the command-line entry point.

Run it as ``arc-mcp`` (read tools only) or ``arc-mcp --allow-runs`` (the two act tools may then
start ARC runs).
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from arc_mcp import __version__
from arc_mcp.bounds import DEFAULT_LOG_LINES, DEFAULT_PAGE, MAX_LOG_LINES, MAX_PAGE, cut_text
from arc_mcp import tools
from arc_mcp.paths import ToolError

INSTRUCTIONS = (
    'Tools for ARC, the Automated Rate Calculator, on this machine. Every path argument is an ARC '
    'project directory (one holding input.yml, restart.yml or arc.log) or an ARC input .yml file. '
    'Read tools start no compute. arc_start_run and arc_restart_run start ARC runs, which submit '
    'quantum-chemistry jobs; they work only when the server was started with --allow-runs, return '
    'at once, and are followed with arc_run_status and arc_log_tail.'
)

DESCRIPTIONS = {
    'arc_validate_input': (
        "Check an ARC input file against ARC's input schema without running anything. "
        "Needs: `path`, an ARC input .yml file, or an ARC project directory (then its input.yml is "
        "checked). Returns `valid` and, if invalid, a list of `{field, message}` errors (at most 50; "
        "`truncated` says if more exist). It checks the input schema only: ARC can still refuse a valid "
        "input when a run starts (for example, its level-of-theory checks, such as missing Arkane "
        "energy corrections when thermo is on); arc_run_status then shows that run's exit code and "
        "error. Reads only that file; starts no compute."
    ),
    'arc_list_capabilities': (
        "Report what this ARC installation is configured to use: the default level of theory per job "
        "type, the supported electronic-structure software (ESS), and for each ESS the names of the "
        "servers it is mapped to. Needs no arguments. Server addresses, user names and key paths are "
        "never returned. Starts no compute."
    ),
    'arc_run_status': (
        "Report the state of one ARC project. Needs: `path`, an ARC project directory (one holding "
        "input.yml, restart.yml or arc.log) or a file inside it; optional `offset` and `limit` page the "
        f"species list; optional `wait_seconds` (0-{tools.MAX_WAIT_SECONDS}, default 0) first waits until a "
        "live run ends or output/output.yml appears, and returns as soon as either happens. Returns whether a run is live and how that was decided (`live_by`: 'lock' = "
        "started by this server and still running, 'proc' = an ARC.py process for this directory was "
        "found, 'none' = neither), per-species convergence and running-job counts from restart.yml with "
        "that file's modification time, and whether output/output.yml exists (the run finished). "
        "`last_run` says how the last run started by this server ended: its exit code and end time, "
        "with the last lines of ARC's stderr when it failed or when its exit code is unknown (the "
        "wrapper was killed); use it to learn why a run stopped, including a run that ARC refused at "
        "start. Removes a lock left by a run that died. Starts no compute. To follow a run started "
        f"with arc_start_run or arc_restart_run, call it with wait_seconds={tools.MAX_WAIT_SECONDS} again and "
        "again until `live` is false; do not poll in a tight loop without a wait. ARC runs take from "
        "minutes to days; check `wait.ended_by` ('change', 'timeout' or 'not_live')."
    ),
    'arc_read_results': (
        "Read the final results of a finished ARC run from output/output.yml, one section per call. "
        "Needs: `path` (an ARC project directory), `section` (species, transition_states, reactions, or "
        f"metadata), optional `label` to pick one entry, and `offset` and `limit` (at most {MAX_PAGE}) "
        "to page. Returns the entries, the `total`, and `next_offset` when more remain. Large replies "
        "are cut and marked `truncated`. `stale` says whether these results come from the run before the "
        "current one (true while a run is live, or after a run that ended without writing the file; "
        "'unknown' when this server did not launch the last run). "
        "Fails if output/output.yml does not exist: either the run has "
        "not finished, or it was written by an older ARC version that never wrote that file. "
        "Starts no compute."
    ),
    'arc_log_tail': (
        "Return the last lines of an ARC project's log (arc.log), where ARC reports progress and job "
        f"errors. Needs: `path` (an ARC project directory) and optional `lines` (1-{MAX_LOG_LINES}, "
        f"default {DEFAULT_LOG_LINES}). Returns the lines, oldest first, marked `truncated` if any were "
        "cut. Starts no compute."
    ),
    'arc_start_run': (
        "Start a new ARC run. THIS STARTS COMPUTE: ARC will run or submit quantum-chemistry jobs on "
        "the machines configured here, which can take hours and use cluster allocation. Only available "
        "when the server was started with --allow-runs. Needs: `path`, an ARC input .yml file or a "
        "project directory holding input.yml. Refuses if a run is already live for that directory. To "
        "continue an interrupted run use arc_restart_run instead; starting fresh replaces restart.yml "
        "(ARC archives the old one). Returns at once with the process id, the project directory and "
        "the stdout/stderr log paths; it does not wait. If an earlier run in the directory has ended, "
        "the reply names it (`previous_run`, with its exit code). Poll arc_run_status to follow the run."
    ),
    'arc_restart_run': (
        "Continue an interrupted ARC run from its restart.yml. THIS STARTS COMPUTE, as arc_start_run "
        "does. Only available when the server was started with --allow-runs. Needs: `path`, an ARC "
        "project directory holding restart.yml, or that file. Refuses if a run is already live for "
        "that directory. Returns at once with the process id, the project directory and the "
        "stdout/stderr log paths; it does not wait. Poll arc_run_status to follow the run."
    ),
}

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
STATUS = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)
ACT = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True)


def _run(function, *args, **kwargs) -> dict:
    """Run a tool function; any exception becomes a tool error whose text, cut to the byte cap, the client sees."""
    try:
        return function(*args, **kwargs)
    except ToolError as error:
        raise ToolError(cut_text(str(error))) from error
    except Exception as error:
        raise ToolError(cut_text(f'{type(error).__name__}: {error}')) from error


def default_arc_py() -> Path | None:
    """
    Find ARC.py beside the ``arc`` package without importing ``arc``.

    Returns:
        Path | None: The path, or None if ``arc`` cannot be found or ARC.py is not beside it.
    """
    spec = importlib.util.find_spec('arc')
    if spec is None or not spec.submodule_search_locations:
        return None
    candidate = Path(list(spec.submodule_search_locations)[0]).parent / 'ARC.py'
    return candidate if candidate.is_file() else None


def build_server(cfg: tools.ServerConfig) -> MCPServer:
    """
    Build the MCP server with its seven tools.

    Args:
        cfg (tools.ServerConfig): How the server was started.

    Returns:
        MCPServer: The server, not yet running.
    """
    server = MCPServer('arc', version=__version__, instructions=INSTRUCTIONS)

    @server.tool(name='arc_validate_input', description=DESCRIPTIONS['arc_validate_input'], annotations=READ_ONLY)
    def arc_validate_input(path: str) -> dict:
        return _run(tools.validate_input, path)

    @server.tool(name='arc_list_capabilities', description=DESCRIPTIONS['arc_list_capabilities'],
                 annotations=READ_ONLY)
    def arc_list_capabilities() -> dict:
        return _run(tools.list_capabilities)

    @server.tool(name='arc_run_status', description=DESCRIPTIONS['arc_run_status'], annotations=STATUS)
    def arc_run_status(path: str, offset: int = 0, limit: int = DEFAULT_PAGE, wait_seconds: int = 0) -> dict:
        return _run(tools.run_status, path, offset=offset, limit=limit, cfg=cfg, wait_seconds=wait_seconds)

    @server.tool(name='arc_read_results', description=DESCRIPTIONS['arc_read_results'], annotations=READ_ONLY)
    def arc_read_results(path: str, section: str, offset: int = 0, limit: int = DEFAULT_PAGE,
                         label: str | None = None) -> dict:
        return _run(tools.read_results, path, section, offset=offset, limit=limit, label=label)

    @server.tool(name='arc_log_tail', description=DESCRIPTIONS['arc_log_tail'], annotations=READ_ONLY)
    def arc_log_tail(path: str, lines: int = DEFAULT_LOG_LINES) -> dict:
        return _run(tools.log_tail, path, lines=lines)

    @server.tool(name='arc_start_run', description=DESCRIPTIONS['arc_start_run'], annotations=ACT)
    def arc_start_run(path: str) -> dict:
        return _run(tools.start_run, path, cfg)

    @server.tool(name='arc_restart_run', description=DESCRIPTIONS['arc_restart_run'], annotations=ACT)
    def arc_restart_run(path: str) -> dict:
        return _run(tools.restart_run, path, cfg)

    return server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse the server's command line.

    Args:
        argv (list[str], optional): The arguments; defaults to ``sys.argv[1:]``.

    Returns:
        argparse.Namespace: The options.
    """
    parser = argparse.ArgumentParser(prog='arc-mcp', description='A stdio MCP server for ARC.')
    parser.add_argument('--allow-runs', action='store_true',
                        help='let arc_start_run and arc_restart_run start ARC runs (off by default)')
    parser.add_argument('--arc-py', type=Path, default=None,
                        help='the ARC.py to run (default: ARC.py beside the importable arc package)')
    parser.add_argument('--python', default=sys.executable,
                        help='the Python interpreter that runs ARC (default: this one)')
    return parser.parse_args(argv)


def interpreter_path(python: str) -> str:
    """
    Make a path-like interpreter absolute against the startup directory, since runs start in the
    project directory; a bare name stays as given for PATH lookup. Symlinks are kept (a venv's
    python is one).

    Args:
        python (str): The --python value.

    Returns:
        str: The interpreter to run ARC with.
    """
    if os.sep in python or (os.altsep and os.altsep in python):
        return os.path.abspath(python)
    return python


def main(argv: list[str] | None = None) -> None:
    """
    Start the server on stdio.

    Args:
        argv (list[str], optional): The arguments; defaults to ``sys.argv[1:]``.
    """
    args = parse_args(argv)
    cfg = tools.ServerConfig(allow_runs=args.allow_runs,
                             arc_py=args.arc_py.resolve() if args.arc_py else default_arc_py(),
                             python=interpreter_path(args.python))
    build_server(cfg).run('stdio')


if __name__ == '__main__':
    main()
