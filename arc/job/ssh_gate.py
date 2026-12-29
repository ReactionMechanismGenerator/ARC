"""
An optional command that ARC runs before every SSH connection it opens to a server.

A cluster account may allow only so many SSH connections per hour, shared by every host that uses
it. ARC opens its connections itself through paramiko, and retries a failed one after a growing
wait until a time limit, so a limiter that guards the ``ssh`` binary never sees them. A server that
sets ``connect_gate`` in its settings has that command run before each connection attempt, and its
exit code decides whether the attempt goes ahead:

* 0: connect;
* 75 (``EX_TEMPFAIL``): do not connect now. The attempt counts as a failed one, and the next is
  made after the growing wait, or after the refill time the gate printed if that is longer. What
  the gate printed is in the log record of the attempt;
* anything else, or a command that cannot be run: refuse with a :class:`ConnectGateError`. A
  configured gate is never bypassed.

``connect_gate_success`` and ``connect_gate_failure``, also optional, are run after a connection
succeeds or fails on its transport. They only report; whatever happens to them is logged and
never raised.
"""

import datetime
import re
import subprocess
import time

from arc.common import get_logger
from arc.exceptions import ServerError


logger = get_logger()

GATE_DEFERRED_EXIT_CODE = 75
GATE_TIMEOUT_SECONDS = 60
MAX_REFILL_WAIT_SECONDS = 3600

GATE_KEYS = ('connect_gate', 'connect_gate_success', 'connect_gate_failure')

RETRY_AFTER_PATTERN = re.compile(r'retry_after=(\d+(?:\.\d+)?)')
TIMESTAMP_PATTERN = re.compile(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})')


class ConnectGateError(ServerError):
    """
    A configured connection gate refused the connection, failed, or is misconfigured.
    """


class ConnectGateDeferred(Exception):
    """
    A connection gate exited with 75: no connection now, try again later.

    Args:
        retry_after (float, optional): The number of seconds the gate asked to wait, if it printed one.
        output (str, optional): What the gate printed. Its last 1000 characters are in the message.

    Attributes:
        retry_after (float | None): The number of seconds the gate asked to wait, if it printed one.
    """

    def __init__(self, retry_after: float | None = None, output: str = '') -> None:
        self.retry_after = retry_after
        words = output.strip()[-1000:]
        super().__init__(f'The connection gate deferred the connection'
                         f'{f" for {retry_after:.0f} s" if retry_after is not None else ""}.'
                         f'{f" Its output was: {words}" if words else ""}')


def is_an_argv(value: object) -> bool:
    """
    Whether ``value`` is a non-empty list of non-empty strings.

    Args:
        value (object): The setting to check.

    Returns: bool
        Whether ``value`` can be run as an argv.
    """
    return isinstance(value, list) and bool(value) and all(isinstance(word, str) and word for word in value)


def get_gate_commands(server_settings: dict) -> tuple[list[str] | None, list[str] | None, list[str] | None]:
    """
    Read a server's gate, success report and failure report commands.

    An absent or ``None`` entry means no command. A gate that is set but is not a list of argv
    words raises, since a gate that is silently skipped lets every connection through. A report
    command that is malformed is logged and dropped, since reports are best-effort.

    Args:
        server_settings (dict): The server's entry in ARC's ``servers`` settings.

    Raises:
        ConnectGateError: ``connect_gate`` is set but is not a non-empty list of strings.

    Returns: tuple[list[str] | None, list[str] | None, list[str] | None]
        The ``connect_gate``, ``connect_gate_success`` and ``connect_gate_failure`` argvs.
    """
    commands = list()
    for key in GATE_KEYS:
        value = server_settings.get(key)
        if value is not None and not is_an_argv(value):
            message = f'The server setting {key!r} must be a list of argv words, ' \
                      f'e.g. ["gate", "acquire"], got {value!r}.'
            if key == 'connect_gate':
                raise ConnectGateError(message)
            logger.error(f'{message} It is ignored.')
            value = None
        commands.append(value)
    return commands[0], commands[1], commands[2]


def parse_refill_seconds(text: str, now: float | None = None) -> float | None:
    """
    Read how long a deferring gate asked to wait from what it printed.

    Two forms are understood: ``retry_after=<seconds>``, and a local time stamp
    ``YYYY-MM-DD HH:MM:SS`` at which a connection token refills.

    Args:
        text (str): The gate's stdout and stderr.
        now (float, optional): The current epoch time, the present when not given.

    Returns: float | None
        The seconds to wait, clipped to ``[0, MAX_REFILL_WAIT_SECONDS]``, or ``None`` if the gate
        printed neither form.
    """
    now = time.time() if now is None else now
    match = RETRY_AFTER_PATTERN.search(text)
    if match is not None:
        seconds = float(match.group(1))
    else:
        match = TIMESTAMP_PATTERN.search(text)
        if match is None:
            return None
        try:
            refill = datetime.datetime.strptime(match.group(1), '%Y-%m-%d %H:%M:%S')
        except ValueError:
            return None
        seconds = refill.timestamp() - now
    return min(max(seconds, 0.0), float(MAX_REFILL_WAIT_SECONDS))


def acquire(server: str, command: list[str]) -> None:
    """
    Run a server's connection gate, and return only if it allows a connection now.

    Args:
        server (str): The server name, for messages.
        command (list[str]): The gate argv, run without a shell.

    Raises:
        ConnectGateDeferred: The gate exited with 75.
        ConnectGateError: The gate exited with any other non-zero code, timed out, or could not
                          be run.
    """
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=GATE_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired as e:
        raise ConnectGateError(f'The connection gate {command} of server {server} did not answer '
                               f'within {GATE_TIMEOUT_SECONDS} s, so ARC does not connect.') from e
    except OSError as e:
        raise ConnectGateError(f'The connection gate {command} of server {server} could not be run '
                               f'({type(e).__name__}: {e}), so ARC does not connect.') from e
    if result.returncode == 0:
        return
    output = f'{result.stdout or ""}\n{result.stderr or ""}'
    if result.returncode == GATE_DEFERRED_EXIT_CODE:
        raise ConnectGateDeferred(parse_refill_seconds(output), output)
    raise ConnectGateError(f'The connection gate {command} of server {server} refused the connection '
                           f'with exit code {result.returncode}, so ARC does not connect. '
                           f'Its output was:\n{output.strip()[-1000:]}')


def report(server: str, command: list[str] | None, outcome: str) -> None:
    """
    Run a gate's success or failure report, logging rather than raising anything that goes wrong.

    Args:
        server (str): The server name, for messages.
        command (list[str] | None): The report argv, or ``None`` for no report.
        outcome (str): ``'success'`` or ``'failure'``, for messages.
    """
    if command is None:
        return
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=GATE_TIMEOUT_SECONDS, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning(f'The connection {outcome} report {command} of server {server} could not be '
                       f'run: {type(e).__name__}: {e}')
        return
    if result.returncode:
        logger.warning(f'The connection {outcome} report {command} of server {server} exited with '
                       f'code {result.returncode}: {(result.stderr or "").strip()[-500:]}')
