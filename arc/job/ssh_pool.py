"""Persistent per-server SSHClient pool for the lifetime of an ARC run.

Without this, each remote-queue job opens its own TCP+auth handshake
for upload, then another for qsub. Option 1 (in :mod:`arc.job.adapter`)
collapsed those two into one (per-job sharing). This module is Option
2: extend the share across ALL jobs run during this Python process,
so 100 TS guess opts end up sharing one paramiko Transport instead of
opening 100 of them. The closest equivalent to OpenSSH's
``ControlMaster``, applied at the library level for paramiko.

Concurrency: ARC's scheduler is single-threaded (verified — no
``Thread`` / ``asyncio`` / ``concurrent.futures`` imports across
``scheduler.py`` / ``main.py`` / ``adapter.py``), so the pool does no
locking. A future async/parallel scheduler would need per-server
locks; flagged in :meth:`SSHConnectionPool.borrow`.

Lifecycle: the default process-global pool is opened lazily on first
borrow and closed via :func:`reset_default_pool`.
``arc.main.ARC.execute()`` calls that in a ``finally``, so pooled
connections close cleanly on a clean run, on ctrl-C and on a crash
alike, and for an in-process consumer as much as for ``ARC.py``;
tests call it in ``tearDown`` to start fresh.

Entry point: :func:`borrow_ssh_client` is the single borrow path every
SSH caller in ARC goes through, so the scheduler's status poll, the
job adapters, server troubleshooting and the ESS survey all share one
connection per server rather than one each.
"""

from contextlib import ExitStack, contextmanager
from collections.abc import Iterator
from typing import Callable

from arc.common import get_logger
from arc.exceptions import ServerError
from arc.job.ssh import SSHClient

logger = get_logger()


SSHClientFactory = Callable[[str], SSHClient]

KEEPALIVE_INTERVAL_SECONDS = 30
"""
How often the transport sends a keepalive, in seconds, as ``paramiko.Transport.set_keepalive``
takes it. Long lived pooled connections are otherwise dropped by an idle timeout on the server
or on a firewall between it and the client.
"""


def _default_factory(server: str) -> SSHClient:
    """
    Open and connect a real SSHClient, sending keepalives. Override for tests.

    Args:
        server (str): The server name.

    Returns: SSHClient
        A connected client.
    """
    client = SSHClient(server)
    client.connect()
    set_keepalive(client, KEEPALIVE_INTERVAL_SECONDS)
    return client


def set_keepalive(client: SSHClient, interval: int = KEEPALIVE_INTERVAL_SECONDS) -> bool:
    """
    Ask a client's paramiko Transport to send a keepalive every ``interval`` seconds.

    A pooled connection is held for the lifetime of the run and sits idle between polls, which
    is long enough for an SSH daemon's ``ClientAliveInterval`` or an intermediate firewall's
    idle-connection timeout to drop it. Without a keepalive that drop is silent: the socket
    stays half-open, ``Transport.is_active()`` keeps reporting ``True``, and the next borrow
    hands out a handle whose first command hangs until TCP gives up. A periodic global request
    both keeps the session in the middle boxes' tables and lets paramiko mark the transport dead
    when the peer stops answering.

    The interval is also recorded on the client, which re-applies it to every transport it
    opens afterwards: a keepalive belongs to a Transport, and ``check_connections`` replaces the
    transport under a client it reconnects in place, which would otherwise leave a pooled client
    without one for the rest of the run.

    Args:
        client (SSHClient): The client whose transport should send keepalives.
        interval (int, optional): Seconds between keepalives.

    Returns: bool
        Whether a keepalive was set, ``False`` when the client has no live transport.
    """
    underlying = getattr(client, '_ssh', None)
    transport_getter = getattr(underlying, 'get_transport', None)
    transport = transport_getter() if transport_getter is not None else None
    if transport is None:
        server_name = getattr(client, 'server', client)
        logger.debug(f'ssh_pool: no transport to set a keepalive on for {server_name}')
        return False
    client._keepalive_interval = interval
    transport.set_keepalive(interval)
    return True


class SSHConnectionPool:
    """
    Process-lifetime cache of SSHClient instances keyed by server name.

    One client per server, opened lazily on first borrow, kept alive
    until :meth:`close_all` is called (or the process exits). Health
    is re-checked on every operation by the existing
    ``check_connections`` decorator on SSHClient methods, so a stale
    Transport is silently re-established mid-run.
    """

    def __init__(self, factory: SSHClientFactory = _default_factory):
        """
        Create an empty pool.

        The ``opens`` and ``borrows`` counters expose pool behaviour without a caller having to
        peek at internals or hook the factory.

        Args:
            factory (SSHClientFactory, optional): Builds a connected client for a server name.
        """
        self._factory = factory
        self._clients: dict[str, SSHClient] = {}
        self.opens = 0
        self.borrows = 0

    @contextmanager
    def borrow(self, server: str) -> Iterator[SSHClient]:
        """
        Lease the pool's SSHClient for ``server``.

        Exiting the context does not close the client, which the pool retains ownership of. The
        borrowed client is transient by contract; do not stash it past the ``with`` block.

        Concurrent borrows of the same server are not safe today. ARC's scheduler is
        single-threaded, so this has not bitten; a parallel scheduler would need a per-server
        lock around the yield, or a stack of free clients rather than a single one.

        Args:
            server (str): The server name.

        Yields: SSHClient
            A connected client for ``server``.
        """
        self.borrows += 1
        client = self._clients.get(server)
        if client is None or not _is_alive(client):
            if client is not None:
                _close_quietly(client, f'reaping dead {server} SSHClient before reopen')
            client = self._factory(server)
            self._clients[server] = client
            self.opens += 1
            logger.debug(f'ssh_pool: opened SSHClient for {server} (total opens={self.opens})')
        else:
            logger.debug(f'ssh_pool: reusing SSHClient for {server}')
        yield client

    def close_all(self) -> None:
        """
        Close every pooled client. Safe to call multiple times.
        """
        for server, client in list(self._clients.items()):
            _close_quietly(client, f'closing pooled {server} SSHClient')
        self._clients.clear()


def _is_alive(client: SSHClient) -> bool:
    """
    Cheap liveness check: does the paramiko Transport report active?

    This does not roundtrip to the server, which the SSHClient method's own
    ``check_connections`` decorator does on the next call. It is just enough to skip the obvious
    case of a connection reset between jobs, so that a known-dead handle is not handed out.

    Args:
        client (SSHClient): The client to check.

    Returns: bool
        Whether the client has a transport that reports itself active.
    """
    underlying = getattr(client, '_ssh', None)
    if underlying is None:
        return False
    transport_getter = getattr(underlying, 'get_transport', None)
    if transport_getter is None:
        return False
    transport = transport_getter()
    return bool(transport and transport.is_active())


def _close_quietly(client: SSHClient, context: str) -> None:
    """
    Close a client, reporting rather than propagating a failure to do so.

    Pool teardown must not propagate a close error, since ARC's main path is already past the
    work that needed the connection, so a failure is reported at the debug level instead.

    Args:
        client (SSHClient): The client to close.
        context (str): What was being done, named in the report.
    """
    try:
        client.close()
    except Exception:
        logger.debug(f'ssh_pool: close errored {context}', exc_info=True)


_default_pool: SSHConnectionPool | None = None
"""
The process-global pool, instantiated lazily by :func:`get_default_pool` and discarded between
ARC runs, and between tests, by :func:`reset_default_pool`.
"""


def get_default_pool() -> SSHConnectionPool:
    """
    Return the process-global pool, creating it on first call.

    Returns: SSHConnectionPool
        The process-global pool.
    """
    global _default_pool
    if _default_pool is None:
        _default_pool = SSHConnectionPool()
    return _default_pool


def set_default_pool(pool: SSHConnectionPool | None) -> None:
    """
    Replace the process-global pool.

    Mainly for tests that inject a stub-factory pool without monkeypatching the module.

    Args:
        pool (SSHConnectionPool | None): The pool to install, or ``None`` to clear it.
    """
    global _default_pool
    _default_pool = pool


def reset_default_pool() -> None:
    """
    Close and discard the default pool. Idempotent.
    """
    global _default_pool
    if _default_pool is not None:
        _default_pool.close_all()
        _default_pool = None


@contextmanager
def borrow_ssh_client(server: str) -> Iterator[SSHClient]:
    """
    Lease an :class:`SSHClient` for ``server`` from the process-global pool.

    This is the single borrow path every SSH caller in ARC goes through, so that all of them
    share one connection per server for the lifetime of the run. Leasing from the pool is tried
    first; if the lease itself fails -- e.g., the default pool was replaced by an object that
    cannot lease -- a one-shot client is opened and closed inline instead, so a caller never loses
    its connection because the pool is unavailable. A ``ServerError`` of the lease goes to the
    caller: ARC gave up on the server, and a second client would start the same tries again.

    The fallback covers leasing only. Once a client has been yielded, an exception raised by the
    body of the ``with`` block propagates to the caller untouched.

    Exiting the context does not close a pooled client, which the pool keeps and hands to the
    next borrower; a one-shot client opened by the fallback is closed on exit.

    Args:
        server (str): The server name, as a key of the ``servers`` settings dictionary.

    Yields: SSHClient
        A connected client for ``server``.
    """
    with ExitStack() as stack:
        try:
            client = stack.enter_context(get_default_pool().borrow(server))
        except ServerError:
            raise
        except Exception as e:
            logger.debug(f'Could not lease an SSHClient for {server} from the pool, opening a '
                         f'one-shot client instead. Got {type(e).__name__}: {e}', exc_info=True)
            client = stack.enter_context(SSHClient(server))
        yield client


__all__ = [
    'KEEPALIVE_INTERVAL_SECONDS',
    'SSHClientFactory',
    'SSHConnectionPool',
    'borrow_ssh_client',
    'get_default_pool',
    'reset_default_pool',
    'set_default_pool',
    'set_keepalive',
]
