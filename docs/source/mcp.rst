.. _mcp:

MCP Server (optional)
=====================

ARC ships an optional `Model Context Protocol <https://modelcontextprotocol.io>`_ (MCP) server
under ``tools/arc_mcp``. It lets an AI agent that you run on your own machine validate an ARC
input file, read ARC's configured capabilities, follow a project's status, read its results and
log, and, if you allow it, start or restart an ARC run.

The server speaks MCP over stdio only. The agent's client starts it as a local process, so it
runs as you, with your files, your ``~/.arc`` settings and your cluster access. The server is
built to catch mistakes (a second run in the same directory, a reply too large for the model),
not to contain a hostile client: give it to an agent you would let type ARC commands for you.

Base ARC never imports this package, and nothing in ``arc/`` depends on it.


Installation
------------

Install it into an environment that can import ``arc`` (for example, ``arc_env``, or a virtual
environment created from it with ``--system-site-packages``), from the repository root:

.. code-block:: bash

   pip install -e tools/arc_mcp

This adds the ``arc-mcp`` command. The package depends on the official MCP Python SDK, pinned to
``mcp>=2.3,<2.4``. That SDK implements MCP specification version **2026-07-28**, and falls back
to the initialize handshake of earlier versions (2025-03-26 and later) when the client is
older. Installing it brings about ten new packages and may move ``idna`` to a newer version;
ARC itself is unaffected.


Configuring a client
--------------------

Point your MCP client at the ``arc-mcp`` command. A typical client configuration entry:

.. code-block:: json

   {
     "mcpServers": {
       "arc": {
         "command": "/path/to/env/bin/arc-mcp",
         "args": []
       }
     }
   }

Options of ``arc-mcp``:

``--allow-runs``
    Let ``arc_start_run`` and ``arc_restart_run`` start ARC runs. Without it, the two tools are
    listed but refuse every call. Off by default.

``--arc-py PATH``
    The ``ARC.py`` to run. Default: ``ARC.py`` beside the importable ``arc`` package.

``--python PATH``
    The Python interpreter that runs ARC. Default: the one running the server.

The ARC process inherits the server's environment. Set ``BABEL_LIBDIR`` and ``BABEL_DATADIR`` as
``arc_env`` does if your client does not start the server from an activated environment.


Tools
-----

Every path argument is an ARC project directory (one that holds ``input.yml``, ``restart.yml`` or
``arc.log``) or an ARC input ``.yml`` file. Nothing else is read.

.. list-table::
   :header-rows: 1
   :widths: 22 10 68

   * - Tool
     - Kind
     - What it does
   * - ``arc_validate_input``
     - read
     - Checks an input file against ARC's input schema (``arc.schema``) and lists each error as
       a field and a message. Builds no ``ARC`` object and starts nothing.
   * - ``arc_list_capabilities``
     - read
     - Reports the default levels of theory, the supported ESS, and, for each ESS, the *names*
       of the servers it is mapped to. Server addresses, user names and key paths are never
       returned: the reply is built from an allow-list of fields.
   * - ``arc_run_status``
     - read
     - Reports whether a run is live and how that was decided (``live_by``: ``lock``, ``proc``
       or ``none``), per-species convergence and running-job counts from ``restart.yml`` with its
       modification time, and whether ``output/output.yml`` exists. Reports how the last run
       started by the server ended (``last_run``: exit code, end time, and the last lines of
       ARC's stderr when it failed or when its exit code is unknown). With ``wait_seconds`` (at
       most 60) it first waits until a live run ends or ``output/output.yml`` appears. Removes a
       lock left by a run that died.
   * - ``arc_read_results``
     - read
     - Reads one section of ``output/output.yml`` (``species``, ``transition_states``,
       ``reactions`` or ``metadata``), paged, optionally one ``label``.
   * - ``arc_log_tail``
     - read
     - Returns the last lines (at most 200) of the project's ``arc.log``.
   * - ``arc_start_run``
     - act
     - Starts ``ARC.py`` on an input file, detached, and returns at once with the process id,
       the project directory and the stdout/stderr log paths. **Starts compute.**
   * - ``arc_restart_run``
     - act
     - The same, on the project's ``restart.yml``. **Starts compute.**

The act tools never wait for a run: the client calls ``arc_run_status`` with ``wait_seconds``
again and again until ``live`` is false, and reads ``arc_log_tail``. The wait holds no lock on the
project directory while it sleeps. The act tools write ``arc_mcp_stdout.log`` and
``arc_mcp_stderr.log`` (appended) in the project directory, and the wrapper writes
``.arc_mcp.last_run.json`` (ARC's exit code and end time) when ARC exits, in the same step that
removes the lock. A start after an ended run moves that record to ``.arc_mcp.previous_run.json``
and names the previous run in its reply.

``arc_validate_input`` checks the input schema only. ARC can still refuse a valid input when the
run starts (for example, thermo at a level of theory for which Arkane has no energy
corrections); ``arc_run_status`` then shows the run's exit code and ARC's error.


Guards
------

The server has three guards.

1. **No tool takes a command, an argument list or an environment.** The act tools build the one
   command themselves: ``python ARC.py <input.yml>`` or ``python ARC.py <restart.yml>``, in the
   project directory, under a small wrapper.

2. **No second run in a live project directory.** Before ``arc_start_run`` or
   ``arc_restart_run`` starts anything, the server checks two sources, and refuses if either
   finds a live run:

   - *The lock file* ``<project>/.arc_mcp.lock``, which holds the process id and start time of
     the wrapper that runs ARC. It is created with ``O_CREAT|O_EXCL``. The wrapper removes it when
     ARC exits, whatever ARC's exit code. If the wrapper itself was killed, the next
     ``arc_run_status`` or start finds the dead process id and removes the lock, so a stale lock of
     this user's never needs a hand edit.
   - *A scan of /proc* for a live ``ARC.py`` process whose input file resolves into the same
     project directory. Directories are compared as resolved paths, so a run in ``/runs/b2`` does
     not block ``/runs/b``. This finds runs started from the shell, which hold no lock.

   The scan is repeated after the lock is taken, and the run is started while the check still
   holds the directory, so two clients of this server cannot both start a run in one directory.

   Four limits remain, and you should know them:

   - **The /proc scan works on Linux only.** Where ``/proc`` cannot be read (macOS, some
     containers), the check falls back to the lock. Replies then say that the scan was
     unavailable, and ``arc_run_status`` says that a run started outside this server cannot be
     ruled out; it never reports "not live" on the lock alone without saying so.
   - **A run started from the shell can slip through a short gap.** ARC itself writes no lock.
     A shell start of ``ARC.py`` in the moment between the server's last ``/proc`` scan and its
     own start is not seen. Do not start runs by hand in a directory you have handed to an
     agent.
   - **A shell run whose input file lives elsewhere is not seen.** The scan matches the
     directory of the input file, so a run started from the shell with an input file in another
     directory and a ``project_directory`` that points here is not found by the ``/proc`` scan.
   - **A lock this user cannot read counts as live forever.** The lock is created ``0o600``, so
     another user's lock cannot be read; this server then refuses to start a run there and
     ``arc_run_status`` reports it live (``"lock": {"unreadable": true}``), even after that run
     ended. The lock's owner removes it.

   ``arc_run_status`` is a read tool, but it does one write: it removes the lock file of a run
   whose process is dead, and says so in its reply (``stale_lock_removed``).

   ``arc_start_run`` also refuses an input file that sets ``project_directory`` to another
   directory, since the lock and the scan would then guard the wrong directory.

3. **Every reply is bounded.** Lists are paged (at most 50 entries), log tails are at most 200
   lines of at most 2000 characters each, validation lists at most 50 errors, and every reply is
   capped at 64 kB. A reply that was cut carries ``"truncated": true`` and a
   ``truncated_reason``.


A worked session
----------------

A session with a client that started ``arc-mcp`` (no ``--allow-runs``), on a finished project.
Replies are shortened here.

Validating an input with three mistakes:

.. code-block:: text

   call arc_validate_input {"path": "/home/user/runs/bad_input.yml"}

   {"file": "/home/user/runs/bad_input.yml", "valid": false,
    "errors": [{"field": "n_confs", "message": "Input should be a valid integer"},
               {"field": "species", "message": "Input should be a valid list"},
               {"field": "not_an_arc_option", "message": "Extra inputs are not permitted"}],
    "error_count": 3, "truncated": false}

Following a project:

.. code-block:: text

   call arc_run_status {"path": "/home/user/runs/project"}

   {"project_dir": "/home/user/runs/project", "live": false, "live_by": "none", "lock": null,
    "proc_scan": {"available": true, "pids": []},
    "restart": {"path": ".../restart.yml", "exists": true, "mtime": "2026-12-04T08:59:43"},
    "running_jobs": {"TS0": 0}, "running_job_total": 0,
    "species": [{"label": "NH2", "convergence": true}, ...], "converged_count": 5,
    "output_yml_exists": true, "truncated": false}

   call arc_read_results {"path": "/home/user/runs/project", "section": "species", "limit": 1}

   {"section": "species", "items": [{"label": "NH2", ...}], "total": 4, "offset": 0,
    "limit": 1, "next_offset": 1, "truncated": false}

   call arc_log_tail {"path": "/home/user/runs/project", "lines": 2}

   {"lines": ["Total execution time: 00:42:17",
              "ARC execution terminated on Mon Jan  1 09:42:17 2024"],
    "line_count": 2, "earlier_lines_exist": true, "truncated": false}

An act tool on a server started without ``--allow-runs``:

.. code-block:: text

   call arc_start_run {"path": "/home/user/runs/new_project"}

   error: Runs are disabled: this server was started without --allow-runs. ...

With ``--allow-runs``, ``arc_start_run`` returns at once:

.. code-block:: text

   {"started": true, "kind": "start", "pid": 41525,
    "project_dir": "/home/user/runs/new_project",
    "input_file": "/home/user/runs/new_project/input.yml",
    "stdout_log": "/home/user/runs/new_project/arc_mcp_stdout.log",
    "stderr_log": "/home/user/runs/new_project/arc_mcp_stderr.log",
    "note": "The run continues in the background. Poll arc_run_status to follow it, ..."}

While it runs, ``arc_run_status`` reports ``"live": true, "live_by": "lock"``, and a second
``arc_start_run`` on the same directory is refused.


Tests
-----

The package's tests live in ``tools/arc_mcp/tests`` and run in their own CI job. They use a fake
``ARC.py`` that sleeps and writes files, so they start no compute:

.. code-block:: bash

   pip install -e tools/arc_mcp
   cd tools/arc_mcp && python -m pytest tests -q
