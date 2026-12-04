"""
The wrapper the server starts for a run: it runs ARC, waits for it, and removes the project's
lock when ARC exits, whatever ARC's exit code is, after recording that code in the project.

Usage (built by the server, never by a client)::

    python -m arc_mcp.runner <python> <ARC.py> <input file> <project directory>
"""

import os
import signal
import subprocess
import sys
from pathlib import Path

from arc_mcp.liveness import finish_run

FORWARDED_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


def run(python: str, arc_py: str, input_file: str, project: str) -> int:
    """
    Run ARC on one input file and remove the project's lock when it exits.

    Args:
        python (str): The Python interpreter that runs ARC.
        arc_py (str): The path to ARC.py.
        input_file (str): The input or restart file.
        project (str): The project directory.

    Returns:
        int: ARC's exit code.
    """
    try:
        child = subprocess.Popen([python, arc_py, input_file], cwd=project)
    except OSError as error:
        print(f'arc-mcp runner: could not start ARC: {error}', file=sys.stderr, flush=True)
        finish_run(Path(project), os.getpid(), 127)
        return 127

    def forward(signum, _frame):
        child.send_signal(signum)

    for signum in FORWARDED_SIGNALS:
        signal.signal(signum, forward)
    code = None
    try:
        code = child.wait()
    finally:
        finish_run(Path(project), os.getpid(), code)
    return code


def main(argv: list[str] | None = None) -> None:
    """
    Run the wrapper from the command line.

    Args:
        argv (list[str], optional): The arguments; defaults to ``sys.argv[1:]``.
    """
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 4:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sys.exit(run(*args))


if __name__ == '__main__':
    main()
