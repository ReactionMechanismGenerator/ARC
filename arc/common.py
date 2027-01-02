"""
This module contains functions which are shared across multiple ARC modules.
As such, it should not import any other ARC module (specifically ones that use the logger defined here)
to avoid circular imports.

VERSION is the full ARC version, using `semantic versioning <https://semver.org/>`_.
"""

import ast
import datetime
import functools
import logging
import math
import os
import pprint
import re
import shutil
import stat
import subprocess
import sys
import time
import uuid
import warnings
import yaml
from collections import Counter, deque
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from collections.abc import Callable, Iterator, Sequence

import numpy as np
import pandas as pd

# don't import any ARC module other than exceptions and imports, to avoid circular imports
from arc.exceptions import InputError, SettingsError, SpeciesError
from arc.imports import settings
from arc.settings import external_paths

if TYPE_CHECKING:
    from arc.molecule.molecule import Atom, Molecule
    from arc.species.species import ARCSpecies

logger = logging.getLogger('arc')
logging.getLogger('matplotlib.font_manager').disabled = True

try:
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
except ImportError:
    pass

# Absolute path to the ARC folder.
ARC_PATH = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
ARC_TESTING_PATH = os.path.join(ARC_PATH, 'arc', 'testing')
ARC_RELEASE_FILENAME = 'arc_release.yml'

VERSION = '1.1.0'

# The input/restart file schema version. Bumped only when the input/restart contract changes,
# NOT with ARC releases.
ARC_INPUT_SCHEMA_VERSION = 1

R = 8.31446261815324  # J/(mol*K)
EA_UNIT_CONVERSION = {'J/mol': 1, 'kJ/mol': 1e+3, 'cal/mol': 4.184, 'kcal/mol': 4.184e+3}
MEMORY_GB_TO_MIB = 1024
DEFAULT_JOB_MEMORY_OVERHEAD = 1.10
CAPPED_JOB_MEMORY_OVERHEAD = 1.05
FULL_CIRCLE = 360.0
HALF_CIRCLE = 180.0

default_job_types, servers, supported_ess = settings['default_job_types'], settings['servers'], settings['supported_ess']

def initialize_job_types(job_types: dict | None = None,
                         specific_job_type: str = '',
                         ) -> dict:
    """
    A helper function for initializing job_types.
    Returns the comprehensive (default values for missing job types) job types for ARC.

    Args:
        job_types (dict, optional): Keys are job types, values are booleans of whether or not to consider this job type.
        specific_job_type (str, optional): Specific job type to execute. Legal strings are job types (keys of job_types dict).

    Returns: dict
        An updated (comprehensive) job type dictionary.
    """
    if specific_job_type:
        logger.info(f'Specific_job_type {specific_job_type} was requested by the user.')
        if job_types:
            logger.warning('Both job_types and specific_job_type were given, use only specific_job_type to '
                           'populate the job_types dictionary.')
        job_types = {job_type: False for job_type in default_job_types.keys()}
        try:
            job_types[specific_job_type] = True
        except KeyError:
            raise InputError(f'Specified job type {specific_job_type} is not supported.')

    if specific_job_type == 'bde':
        bde_default = {'opt': True, 'fine': True, 'freq': True, 'sp': True}
        job_types.update(bde_default)
        if 'fine_grid' in job_types:
            del job_types['fine_grid']

    defaults_to_true = ['conf_opt', 'fine', 'freq', 'irc', 'opt', 'rotors', 'sp']
    defaults_to_false = ['conf_sp', 'bde', 'onedmin', 'orbitals', 'stability']
    if job_types is None:
        job_types = default_job_types.copy()
        logger.info("Job types were not specified, using ARC's defaults")
    else:
        logger.debug(f'the following job types were specified: {job_types}.')
    if 'lennard_jones' in job_types:
        job_types['onedmin'] = job_types['lennard_jones']
        del job_types['lennard_jones']
    if 'fine_grid' in job_types:
        job_types['fine'] = job_types['fine_grid']
        del job_types['fine_grid']
    for job_type in defaults_to_true:
        if job_type not in job_types:
            # set default value to True if this job type key is missing
            job_types[job_type] = True
    for job_type in defaults_to_false:
        if job_type not in job_types:
            # set default value to False if this job type key is missing
            job_types[job_type] = False
    for job_type in job_types.keys():
        if job_type not in defaults_to_true and job_type not in defaults_to_false:
            if job_type == '1d_rotors':
                logging.error("Note: The `1d_rotors` job type was renamed to simply `rotors`. "
                              "Please modify your input accordingly (see ARC's documentation for examples).")
            raise InputError(f"Job type '{job_type}' is not supported. Check the job types dictionary "
                             "(either in ARC's input or in default_job_types under settings).")
    job_types_report = [job_type for job_type, val in job_types.items() if val]
    logger.info(f'\nConsidering the following job types: {job_types_report}\n')
    return job_types


def normalize_name(name: str | None) -> str | None:
    """
    Normalize a method or basis name for comparison:
      - lowercase
      - remove hyphens and spaces

    Examples:
        "DLPNO-CCSD(T)-F12" -> "dlpnoccsd(t)f12"
        "cc-pVTZ-F12"       -> "ccpvtzf12"

    Args:
        name (str, optional): The name.

    Returns:
        str | None: The normalized name, ``None`` if no name was given.
    """
    if name is None:
        return None
    return name.replace('-', '').replace(' ', '').lower()


def check_ess_settings(ess_settings: dict | None = None,
                       ts_adapters: list[str] | None = None,
                       ) -> dict:
    """
    A helper function to convert servers in the ess_settings dict to lists
    Assists in troubleshooting job and trying a different server
    Also check ESS and servers.

    Args:
        ess_settings (dict, optional): ARC's ESS settings dictionary.
        ts_adapters (list, optional): The TS search adapters this run will use, used to check the
                                      remote paths of the servers they will run on. ``None``
                                      selects the default set from the settings.

    Returns: dict
        An updated ARC ESS dictionary.

    Raises:
        SettingsError: If an ESS, a server, or the remote path of a server is unusable.
    """
    if ess_settings is None or not ess_settings:
        return dict()
    settings_dict = dict()
    for software, server_list in ess_settings.items():
        if isinstance(server_list, str):
            settings_dict[software] = [server_list]
        elif isinstance(server_list, list):
            for server in server_list:
                if not isinstance(server, str):
                    raise SettingsError(f'Server name could only be a string. Got {server} which is {type(server)}')
                settings_dict[software.lower()] = server_list
        else:
            raise SettingsError(f'Servers in the ess_settings dictionary could either be a string or a list of '
                                f'strings. Got: {server_list} which is a {type(server_list)}')
    # run checks:
    for ess, server_list in settings_dict.items():
        if ess.lower() not in supported_ess + ['gcn', 'goflow', 'heuristics', 'autotst', 'kinbot', 'rits', 'xtb_gsm', 'orca_neb', 'qst2']:
            raise SettingsError(f'Recognized ESS software are {supported_ess}. Got: {ess}')
        for server in server_list:
            if not isinstance(server, bool) and server.lower() not in [s.lower() for s in servers.keys()]:
                server_names = [name for name in servers.keys()]
                raise SettingsError(f'Recognized servers are {server_names}. Got: {server}')
    check_remote_paths_of_path_naming_adapters(ess_settings=settings_dict, ts_adapters=ts_adapters)
    logger.info(f'\nUsing the following ESS settings:\n{pprint.pformat(settings_dict)}\n')
    return settings_dict


def check_remote_paths_of_path_naming_adapters(ess_settings: dict,
                                               ts_adapters: list[str] | None = None,
                                               ) -> None:
    """
    Check that every server an adapter which names a path on the server will run on has an
    absolute ``path``.

    Reported here, before any calculation is spawned, because the alternative is reaching it when
    the first reaction gets to its TS search: the adapter cannot build a usable input file for
    such a server, so the failure arrives once per run either way, and arriving at startup is the
    difference between a settings error the reader can act on and a run that has already spent
    time on jobs it will not be able to use.

    A server that is not in the ``servers`` settings is not reported here, since
    :func:`check_ess_settings` has already rejected it by name.

    Args:
        ess_settings (dict): ARC's ESS settings dictionary, each ESS mapped to a list of servers.
        ts_adapters (list, optional): The TS search adapters this run will use. ``None`` selects
                                      the default set from the settings.

    Raises:
        SettingsError: If such an adapter would run on a server whose ``path`` is missing or not
                       absolute.
    """
    adapters = settings.get('ts_adapters', list()) if ts_adapters is None else ts_adapters
    adapters = [adapter.lower() for adapter in adapters if isinstance(adapter, str)]
    if 'orca_neb' not in adapters:
        return
    for server in ess_settings.get('orca', list()):
        if not isinstance(server, str) or server.lower() == 'local':
            continue
        server_key = next((key for key in servers.keys() if key.lower() == server.lower()), None)
        if server_key is None:
            continue
        path = servers[server_key].get('path')
        if not path or not os.path.isabs(path):
            raise SettingsError(f'Server "{server}" has no absolute "path" entry in the settings, '
                                f'got {path!r}, but the "orca_neb" adapter will run on it and its '
                                f'input file must name a path on the server. Set "path" for this '
                                f'server to the absolute directory holding the user directories, '
                                f'e.g. "/home", or remove "orca_neb" from "ts_adapters".')


def initialize_log(log_file: str,
                   project: str,
                   project_directory: str | None = None,
                   verbose: int = logging.INFO,
                   ) -> None:
    """
    Set up a logger for ARC.

    Args:
        log_file (str): The log file name.
        project (str): A name for the project.
        project_directory (str, optional): The path to the project directory.
        verbose (int, optional): Specify the amount of log text seen.
    """
    # Backup and delete an existing log file if needed.
    if project_directory is not None and os.path.isfile(log_file):
        if not os.path.isdir(os.path.join(project_directory, 'log_and_restart_archive')):
            os.mkdir(os.path.join(project_directory, 'log_and_restart_archive'))
        local_time = datetime.datetime.now().strftime("%H%M%S_%b%d_%Y")
        log_backup_name = 'arc.old.' + local_time + '.log'
        shutil.copy(log_file, os.path.join(project_directory, 'log_and_restart_archive', log_backup_name))
        os.remove(log_file)

    logger.setLevel(verbose)
    logger.propagate = False

    # Use custom level names for cleaner log output.
    logging.addLevelName(logging.CRITICAL, 'Critical: ')
    logging.addLevelName(logging.ERROR, 'Error: ')
    logging.addLevelName(logging.WARNING, 'Warning: ')
    logging.addLevelName(logging.INFO, '')
    logging.addLevelName(logging.DEBUG, '')
    logging.addLevelName(0, '')

    # Create formatter and add to handlers.
    formatter = logging.Formatter('%(levelname)s%(message)s')

    # Remove old handlers before adding ours.
    while logger.handlers:
        logger.removeHandler(logger.handlers[0])

    # Create console handler; send everything to stdout rather than stderr.
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(verbose)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # Create file handler.
    fh = logging.FileHandler(filename=log_file)
    fh.setLevel(verbose)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    log_header(project=project)

    # Ignore Paramiko, cclib, and matplotlib warnings:
    warnings.filterwarnings(action='ignore', module='.*paramiko.*')
    warnings.filterwarnings(action='ignore', module='.*cclib.*')
    warnings.filterwarnings(action='ignore', module='.*matplotlib.*')
    logging.captureWarnings(capture=False)

    # Flush any import-time warnings that were queued before this file handler existed.
    for msg in external_paths.drain_deferred_warnings():
        logger.warning(msg)


def get_logger():
    """
    Get the ARC logger (avoid having multiple entries of the logger).
    """
    return logger


@contextmanager
def route_logger_to_arc_log(name: str,
                            level: int = logging.INFO,
                            ) -> Iterator[None]:
    """
    Write another package's log records through ARC's handlers while the block runs.

    Inside the block, records at ``level`` and above from the logger called ``name``, and from its
    child loggers, are handled by the handlers attached to ARC's logger (the console and ``arc.log``
    once ``initialize_log`` has run), in ARC's format. Each handler's own level still applies. The
    named logger does not propagate for the duration, so its records are not also handled by the root
    logger's handlers or by Python's last-resort stderr handler. On exit, including when the block
    raises, the named logger's handlers, level and propagation are restored. When ARC's logger holds no
    handler that the named logger lacks, the named logger is left untouched.

    Args:
        name (str): The name of the logger whose records are routed.
        level (int, optional): The lowest level routed.
    """
    target = logging.getLogger(name)
    added = [handler for handler in logger.handlers if handler not in target.handlers]
    if not added:
        yield
        return
    saved_level, saved_propagate = target.level, target.propagate
    for handler in added:
        target.addHandler(handler)
    target.setLevel(level)
    target.propagate = False
    try:
        yield
    finally:
        for handler in added:
            target.removeHandler(handler)
        target.setLevel(saved_level)
        target.propagate = saved_propagate


def get_memory_headroom_fraction(ess_trsh_methods: list[str] | None) -> float:
    """
    Determine the Gaussian %mem headroom fraction to use from accumulated ess_trsh_methods markers.

    Args:
        ess_trsh_methods (list[str] | None): The list of troubleshooting methods already attempted.

    Returns:
        float: The headroom fraction to use (the lowest of any `memory_headroom_<fraction>` markers
               present, or the default first entry of `gaussian_memory_headroom_fractions` if none).
    """
    fractions = []
    for method in ess_trsh_methods or list():
        if method.startswith('memory_headroom_'):
            try:
                fractions.append(float(method.split('memory_headroom_')[1]))
            except ValueError:
                continue
    return min(fractions) if fractions else settings['gaussian_memory_headroom_fractions'][0]


def submit_script_memory_mib(job_memory_gb: float, capped: bool = False) -> int:
    """
    Compute the total memory requested in a job submit script, in MiB.

    The job memory is converted from GB to MiB and multiplied by an overhead factor, which is smaller when the job
    memory was capped at the server's node memory.

    Args:
        job_memory_gb (float): The job memory in GB.
        capped (bool, optional): Whether the job memory was capped at the server's node memory allocation.

    Returns:
        int: The submit-script memory in MiB, rounded up.
    """
    overhead = CAPPED_JOB_MEMORY_OVERHEAD if capped else DEFAULT_JOB_MEMORY_OVERHEAD
    return math.ceil(job_memory_gb * MEMORY_GB_TO_MIB * overhead)


def log_header(project: str,
               level: int = logging.INFO,
               ) -> None:
    """
    Output a header containing identifying information about ARC to the log.

    Args:
        project (str): The ARC project name to be logged in the header.
        level (int, optional): The desired logging level.
    """
    logger.log(level, f'ARC execution initiated on {time.asctime()}')
    logger.log(level, '')
    logger.log(level, '###############################################################')
    logger.log(level, '#                                                             #')
    logger.log(level, '#                 Automatic Rate Calculator                   #')
    logger.log(level, '#                            ARC                              #')
    logger.log(level, '#                                                             #')
    logger.log(level, f'#   Version: {VERSION}{" " * (10 - len(VERSION))}                                       #')
    logger.log(level, '#                                                             #')
    logger.log(level, '###############################################################')
    logger.log(level, '')

    paths_dict = {'ARC': ARC_PATH}
    for repo, path in paths_dict.items():
        # Extract HEAD git commit.
        head, date = get_arc_git_head()
        branch_name = get_git_branch(path)
        if head != '' and date != '':
            logger.log(level, f'The current git HEAD for {repo} is:')
            logger.log(level, f'    {head}\n    {date}')
        if branch_name and branch_name != 'main':
            logger.log(level, f'    (running on the {branch_name} branch)\n')
        else:
            logger.log(level, '\n')

    logger.info(f'Starting project {project}\n\n')


def log_footer(execution_time: str,
               level: int = logging.INFO,
               ) -> None:
    """
    Output a footer for the log.

    Args:
        execution_time (str): The overall execution time for ARC.
        level (int, optional): The desired logging level.
    """
    logger.log(level, '')
    logger.log(level, f'Total execution time: {execution_time}')
    logger.log(level, f'ARC execution terminated on {time.asctime()}')


def format_table(headers: Sequence[str | Sequence[str]],
                 rows: Sequence[Sequence[str]],
                 alignments: str | None = None,
                 separator: str = '  ',
                 rule_char: str = '-',
                 ) -> list[str]:
    """
    Format a table as a list of lines with aligned columns.

    Each column is exactly as wide as its widest entry, considering both its header and its cells.
    Widths are counted in characters, so the columns line up for single-width text.
    A header may be given as a sequence of strings to render it on several lines, e.g., a title
    line and a units line; shorter headers are padded with blank lines at the bottom, placing every
    header's first string on the first line. Trailing whitespace is stripped from every line.

    Args:
        headers (Sequence[str | Sequence[str]]): The column headers, each a string,
                                                 or a sequence of strings for a multi-line header.
        rows (Sequence[Sequence[str]]): The table rows, each a sequence of one cell string per column.
        alignments (str, optional): One alignment character ('<', '>' or '^') per column.
                                    Columns are left-aligned if not given.
        separator (str, optional): The string separating two adjacent columns.
        rule_char (str, optional): The character to draw the rule under the header with,
                                   an empty string to omit the rule.

    Returns: list[str]
        The rendered lines: the header line(s), a rule, and one line per row.

    Raises:
        InputError: If a row, or the alignments, does not have exactly one entry per column,
                    if an alignment character is not one of '<', '>' and '^',
                    or if a cell is not a string.
    """
    headers = [(header,) if isinstance(header, str) else tuple(header) for header in headers]
    alignments = alignments if alignments is not None else '<' * len(headers)
    if len(alignments) != len(headers):
        raise InputError(f'Expected {len(headers)} alignment characters, got {len(alignments)}: {alignments}')
    if any(alignment not in '<>^' for alignment in alignments):
        raise InputError(f'Alignment characters must each be one of "<", ">" and "^", got {alignments}')
    for row in rows:
        if len(row) != len(headers):
            raise InputError(f'Expected {len(headers)} cells per row, got {len(row)}: {row}')
        if any(not isinstance(cell, str) for cell in row):
            raise InputError(f'Table cells must be strings, got {row}')
    header_height = max((len(header) for header in headers), default=0)
    headers = [header + ('',) * (header_height - len(header)) for header in headers]
    widths = [max([len(line) for line in header] + [len(row[i]) for row in rows] + [0])
              for i, header in enumerate(headers)]

    def render(cells: Sequence[str]) -> str:
        """Render one line of cells, padded to the column widths and stripped of trailing space."""
        return separator.join(f'{cell:{alignment}{width}}'
                              for cell, alignment, width in zip(cells, alignments, widths)).rstrip()

    lines = [render([header[i] for header in headers]) for i in range(header_height)]
    if rule_char:
        lines.append(render([rule_char * width for width in widths]))
    return lines + [render(row) for row in rows]


def get_git_commit(path: str | None = None) -> tuple[str, str]:
    """
    Get the recent git commit to be logged.

    Note:
        Returns empty strings if hash and date cannot be determined.

    Args:
        path (str, optional): The path to check.

    Returns: tuple
        The git HEAD commit hash and the git HEAD commit date, each as a string.
    """
    path = path or ARC_PATH
    head, date = '', ''
    if os.path.exists(os.path.join(path, '.git')):
        try:
            head, date = subprocess.check_output(['git', 'log', '--format=%H%n%cd', '-1'], cwd=path).splitlines()
            head, date = head.decode(), date.decode()
        except (subprocess.CalledProcessError, OSError):
            return head, date
    return head, date


@functools.lru_cache(maxsize=1)
def get_arc_git_head() -> tuple[str, str]:
    """
    Get the git HEAD of the ARC checkout as it was when this process first asked for it.

    The ARC log header asks for it at start-up, so a checkout that is updated while ARC runs does not change it.

    Returns: tuple
        The git HEAD commit hash and the git HEAD commit date, each as a string, empty if they cannot be determined.
    """
    return get_git_commit(ARC_PATH)


def get_arc_release() -> dict[str, str | None]:
    """
    Get the version and the git commit of the ARC that is running, see :func:`get_arc_git_head`.

    Returns: dict
        ``{'arc_version': <version>, 'arc_git_commit': <commit hash, or None if it cannot be determined>}``.
    """
    return {'arc_version': VERSION, 'arc_git_commit': get_arc_git_head()[0] or None}


def read_arc_release(log_path: str | None) -> dict[str, str | None] | None:
    """
    Read which ARC ran the job that wrote a log, as recorded in the job's folder (``ARC_RELEASE_FILENAME``).

    Args:
        log_path (str, optional): The path of a log in the job's folder.

    Returns: dict | None
        The ``arc_version`` and ``arc_git_commit`` of that ARC, or ``None`` if the folder holds no readable record,
        e.g., because an ARC that did not write one ran the job, if there is no log, or if the log is older than the
        record: it is then the log of an earlier job in the same folder.
    """
    path = os.path.join(os.path.dirname(log_path), ARC_RELEASE_FILENAME) if log_path else None
    if path is None or not os.path.isfile(path) or not os.path.isfile(log_path):
        return None
    try:
        if os.path.getmtime(log_path) < os.path.getmtime(path):
            return None
        content = read_yaml_file(path)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        logger.warning(f'Could not read the ARC release recorded in {path}: {type(e).__name__}: {e}')
        return None
    if not isinstance(content, dict):
        return None
    release = {key: content.get(key) if isinstance(content.get(key), str) and content[key] else None
               for key in ('arc_version', 'arc_git_commit')}
    return release if any(release.values()) else None


def get_git_branch(path: str | None = None) -> str:
    """
    Get the git branch to be logged.

    Args:
        path (str, optional): The path to check.

    Returns: str
        The git branch name.
    """
    path = path or ARC_PATH
    if os.path.exists(os.path.join(path, '.git')):
        try:
            branch_list = subprocess.check_output(['git', 'branch'], cwd=path).splitlines()
        except (subprocess.CalledProcessError, OSError):
            return ''
        for branch_name in branch_list:
            if '*' in branch_name.decode():
                return branch_name.decode()[2:]
        return ''
    else:
        return ''


class ARCYAMLLoader(yaml.FullLoader):
    """A YAML loader that does not coerce YAML 1.1 boolean aliases into booleans.

    PyYAML implements YAML 1.1, in which ``yes``, ``no``, ``on``, and ``off`` (in any case) are
    booleans just like ``true`` and ``false``. That silently turns a bare SMILES such as ``NO``
    (hydroxylamine) or an element symbol such as ``No`` (nobelium) into ``False`` before ARC ever
    sees it. Here only the YAML 1.2 spellings ``true`` and ``false`` resolve as booleans, and
    every other alias loads as the string the user wrote.
    """


ARCYAMLLoader.yaml_implicit_resolvers = {
    first_char: [(tag, regexp) for tag, regexp in resolvers if tag != 'tag:yaml.org,2002:bool']
    for first_char, resolvers in yaml.FullLoader.yaml_implicit_resolvers.items()
}
ARCYAMLLoader.add_implicit_resolver('tag:yaml.org,2002:bool',
                                    re.compile(r'^(?:true|True|TRUE|false|False|FALSE)$'),
                                    list('tTfF'))


def read_yaml_file(path: str,
                   project_directory: str | None = None,
                   ) -> dict | list:
    """
    Read a YAML file (usually an input / restart file, but also conformers file)
    and return the parameters as python variables.

    Args:
        path (str): The YAML file path to read.
        project_directory (str, optional): The current project directory. If given, the paths of a restart file
                                           are rebased on it (see ``rebase_restart_paths``).

    Returns: dict | list
        The content read from the file.
    """
    if not isinstance(path, str):
        raise InputError(f'path must be a string, got {path} which is a {type(path)}')
    if not os.path.isfile(path):
        raise InputError(f'Could not find the YAML file {path}')
    with open(path, 'r') as f:
        content = yaml.load(stream=f, Loader=ARCYAMLLoader)
    if project_directory is not None:
        content = rebase_restart_paths(content, project_directory)
    return content


def save_yaml_file(path: str,
                   content: list | dict,
                   ) -> None:
    """
    Save a YAML file (usually an input / restart file, but also conformers file).

    The content is written to a temporary file in the same directory, flushed and fsynced, and then
    renamed onto ``path``, so a crash mid-write leaves either the old file or the new one, never a
    truncated file. An existing file keeps its permission bits: its replacement is owner-only until it gets
    them, before any content is written, so others can never read a private file. If ``path`` is a
    symbolic link, the file it points to is replaced and the link stays.

    Args:
        path (str): The YAML file path to save.
        content (list, dict): The content to save.
    """
    if not isinstance(path, str):
        raise InputError(f'path must be a string, got {path} which is a {type(path)}')
    yaml_str = to_yaml(py_content=content)
    if '/' in path and os.path.dirname(path) and not os.path.exists(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))
    path = os.path.realpath(path)
    tmp_path = f'{path}.{uuid.uuid4().hex}.tmp'
    mode = stat.S_IMODE(os.stat(path).st_mode) if os.path.isfile(path) else None
    try:
        if mode is None:
            f = open(tmp_path, 'x')
        else:
            f = os.fdopen(os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w')
        with f:
            if mode is not None:
                os.fchmod(f.fileno(), mode)
            f.write(yaml_str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def from_yaml(yaml_str: str) -> dict | list:
    """
    Read a YAML string and decode to the respective Python object.
    Args:
        yaml_str (str): The YAML string content.
    Returns: dict | list
        The respective Python object.
    """
    return yaml.load(stream=yaml_str, Loader=ARCYAMLLoader)


def to_yaml(py_content: list | dict) -> str:
    """
    Convert a Python list or dictionary to a YAML string format.

    Args:
        py_content (list, dict): The Python content to save.

    Returns: str
        The corresponding YAML representation.
    """
    yaml.add_representer(str, string_representer)
    yaml_str = yaml.dump(data=py_content)
    return yaml_str


def absolute_project_directory(project_directory: str, base: str) -> str:
    """
    Get the absolute path of a project directory that a user stated. Symbolic links in it are kept.

    Args:
        project_directory (str): The stated project directory. It may be relative, or begin with ``~`` or ``~user``.
        base (str): The directory that a relative project directory is counted from.

    Returns:
        str: The absolute project directory.
    """
    expanded = os.path.expanduser(project_directory)
    if expanded.startswith('~'):
        raise InputError(f'Could not find the home directory in the project directory "{project_directory}"')
    return os.path.abspath(os.path.join(base, expanded))


PROJECT_SUBFOLDER_PATH = re.compile(r'(?=/)(.*?)/(?:calcs/(?:Species|TSs|TS_guesses|batches)|output/(?:Species|rxns))/')


def rebase_restart_paths(content: dict | list, project_directory: str) -> dict | list:
    """
    Rebase the paths in the content of a restart file on the current project directory.
    Useful when restarting an ARC project in a different folder or on a different machine.

    A restart file has a non-empty ``output`` or ``running_jobs``. Any other content, e.g., of a new input file,
    is returned as it is. In a restart file, each string value that is the old project directory or a path inside it
    is rebased, and the project directory of the file and of each running job becomes the current one.
    If the old project directory is the root folder, only paths in ``/calcs`` and ``/output`` are rebased.
    Then, also in a project that was not moved, each path that ARC saved in ``output`` or in a species and that was
    left in another project is replaced if its file is only in the current one (see ``replace_left_path``).

    Args:
        content (dict | list): The content of the file.
        project_directory (str): The current project directory to rebase upon.

    Returns:
        dict | list: The content with the rebased paths.
    """
    if not isinstance(content, dict) or not (content.get('output') or content.get('running_jobs')):
        return content
    new = project_directory.rstrip('/')
    old = find_old_project_directory(content, new)
    if old is not None and old != new:
        inside_old = re.compile(re.escape(old) + (r'(?:/|\Z)' if old else '/(?:calcs|output)/'))
        content = map_strings(content, lambda value: new + value[len(old):] if inside_old.match(value) else value)
    for entry in [content] + [job for jobs in (content.get('running_jobs') or dict()).values() for job in jobs]:
        if 'project_directory' in entry:
            entry['project_directory'] = new
    replaced = list()

    def replace(value: str) -> str:
        return replace_left_path(value, new, replaced)

    if content.get('output'):
        content['output'] = map_strings(content['output'], replace)
    if isinstance(content.get('species'), list):
        content['species'] = [map_saved_species_paths(spc, replace) for spc in content['species']]
    warn_of_replaced_paths(replaced, new)
    return content


def replace_left_path(path: str, project_directory: str, replaced: list[str]) -> str:
    """
    Replace a path that was left in another project by the path at the same place in the current project,
    if its file is missing there and the current project has one. Any other path is returned as it is.

    Args:
        path (str): The path, one that ARC saved and not one that a user gave.
        project_directory (str): The current project directory.
        replaced (list[str]): The paths that were replaced so far. The path is added to it if it is replaced.

    Returns:
        str: The path to use.
    """
    match = PROJECT_SUBFOLDER_PATH.match(path)
    if match is None or os.path.isfile(path):
        return path
    local = project_directory.rstrip('/') + path[len(match.group(1)):]
    if not os.path.isfile(local):
        return path
    replaced.append(path)
    return local


def warn_of_replaced_paths(replaced: list[str], project_directory: str):
    """
    Log one warning with all the paths that ``replace_left_path`` replaced, if there are any.

    Args:
        replaced (list[str]): The paths that were replaced, as they were before.
        project_directory (str): The current project directory.
    """
    if replaced:
        logger.warning(f'The files of the following paths are missing. Taking the files at the same places in the '
                       f'current project "{project_directory}" instead:\n' + '\n'.join(dict.fromkeys(replaced)))


def map_saved_species_paths(species: Any, function: Callable[[str], str]) -> Any:
    """
    Apply a function to each path that ARC saved in a species of a restart file, and not to those that a user gave.

    Args:
        species (Any): The species. If it is not a dictionary, it is returned as it is.
        function (Callable[[str], str]): The function to apply.

    Returns:
        Any: A copy of the species with the results.
    """
    def apply(entry: Any, *fields: str) -> Any:
        return {key: map_strings(val, function) if key in fields else val for key, val in entry.items()} \
            if isinstance(entry, dict) else entry

    species = apply(species, 'checkfile', 'conformer_logs')
    if isinstance(species, dict):
        if 'nmd_record' in species:
            species['nmd_record'] = apply(species['nmd_record'], 'freq_log_path')
        if 'derived_stability_verdict' in species:
            species['derived_stability_verdict'] = apply(species['derived_stability_verdict'], 'log')
        if isinstance(guesses := species.get('ts_guesses'), list):
            species['ts_guesses'] = [apply(guess, 'log_path', 'method_source_paths') for guess in guesses]
        if isinstance(rotors := species.get('rotors_dict'), dict):
            species['rotors_dict'] = {key: apply(rotor, 'scan_path') for key, rotor in rotors.items()}
    return species


def map_strings(value: Any, function: Callable[[str], str]) -> Any:
    """
    Apply a function to each string value in nested dictionaries, lists and tuples. Dictionary keys are not changed.

    Args:
        value (Any): The value to go through.
        function (Callable[[str], str]): The function to apply.

    Returns:
        Any: A copy of the value with the results.
    """
    if isinstance(value, dict):
        return {key: map_strings(val, function) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(map_strings(val, function) for val in value)
    return function(value) if isinstance(value, str) else value


def find_old_project_directory(content: dict, project_directory: str) -> str | None:
    """
    Find the project directory a restart file was written in: the absolute one that its running jobs state,
    otherwise the most common one among the paths in ``output``, or, if it has none, among the paths that ARC saved
    in the species. If the project was moved, a choice between several is logged as a warning, and so is any other
    project in ``output`` if the running jobs state one.

    Args:
        content (dict): The content of the restart file.
        project_directory (str): The current project directory, returned if the running jobs state it, or if they
                                 state none and the paths searched have it, since the project was not moved.

    Returns:
        str | None: The old project directory without a trailing slash, or ``None`` if none is found.
    """
    stated, inferred = Counter(), Counter()
    for jobs in (content.get('running_jobs') or dict()).values():
        stated.update(job['project_directory'].rstrip('/') for job in jobs
                      if os.path.isabs(job.get('project_directory') or ''))

    def infer(value: str) -> str:
        if (match := PROJECT_SUBFOLDER_PATH.match(value)) is not None:
            inferred[match.group(1)] += 1
        return value

    map_strings(content.get('output'), infer)
    candidates = stated or inferred or count_species_directories(content.get('species'), project_directory)
    old = project_directory if project_directory in candidates else next(iter(dict(candidates.most_common())), None)
    others = [directory for directory, _ in (inferred if stated else candidates).most_common()
              if directory not in (old, project_directory)]
    if others and old != project_directory:
        logger.warning(f'The restart file has paths of several projects. Rebasing only the paths in "{old}" '
                       f'on "{project_directory}". Paths in {others} are not rebased by this step.')
    return old


def count_species_directories(species: list[dict] | None, project_directory: str) -> Counter:
    """
    Count the files of each project directory among the paths that ARC saved in the species of a restart file.
    Only files that are at the same place in the current project directory count, since a path that a user gave
    can be in another project. If no directory counts, those whose files are all missing are logged in a warning.

    Args:
        species (list[dict] | None): The species in the restart file.
        project_directory (str): The current project directory. It is always in the result if a path is in it.

    Returns:
        Counter: The number of files by project directory.
    """
    saved, files, counts = list(), dict(), Counter()
    for spc in species or list():
        map_saved_species_paths(spc, saved.append)
    for match in filter(None, map(PROJECT_SUBFOLDER_PATH.match, saved)):
        files.setdefault(match.group(1), set()).add(match.string)
    for directory, paths in files.items():
        found = [path for path in paths
                 if os.path.isfile(project_directory + path[len(directory):])]
        if found or directory == project_directory:
            counts[directory] = len(found)
    missing = [directory for directory, paths in files.items() if not any(map(os.path.isfile, paths))]
    if missing and not counts:
        logger.warning(f'Could not find the files of the old project in {missing}. Leaving their paths as they are.')
    return counts


def get_test_project_name(base_name: str) -> str:
    """
    Get a project name for a unit test that is unique per pytest-xdist worker.

    Args:
        base_name (str): The base project name.

    Returns:
        str: ``base_name`` suffixed by the pytest-xdist worker ID when running under pytest-xdist,
             otherwise ``base_name`` unchanged.
    """
    worker_id = os.environ.get('PYTEST_XDIST_WORKER')
    return f'{base_name}_{worker_id}' if worker_id else base_name


def get_test_project_directory(base_name: str) -> str:
    """
    Get a path to a project directory for a unit test that is unique per pytest-xdist worker.

    Args:
        base_name (str): The base project name.

    Returns:
        str: The path under ARC's ``Projects`` folder to a directory named ``base_name`` suffixed by the
             pytest-xdist worker ID when running under pytest-xdist, and named ``base_name`` otherwise.
    """
    return os.path.join(ARC_PATH, 'Projects', get_test_project_name(base_name))


def delete_check_files(project_directory: str):
    """
    Delete local ESS checkfiles. They usually take up lots of space and are not needed after ARC terminates.
    Pass ``True`` to the ``keep_checks`` flag in ARC to avoid deleting check files.
    The remote counterpart of this function is ``arc.job.ssh.delete_check_files_on_servers()``.

    Args:
        project_directory (str): The path to the ARC project folder.
    """
    logged = False
    calcs_path = os.path.join(project_directory, 'calcs')
    for (root, _, files) in os.walk(calcs_path):
        for file_ in files:
            if os.path.splitext(file_)[1] == '.chk' and os.path.isfile(os.path.join(root, file_)):
                if not logged:
                    logger.info('\ndeleting all check files...\n')
                    logged = True
                os.remove(os.path.join(root, file_))


def string_representer(dumper, data):
    """
    Add a custom string representer to use block literals for multiline strings.
    """
    if len(data.splitlines()) > 1:
        return dumper.represent_scalar(tag='tag:yaml.org,2002:str', value=data, style='|')
    return dumper.represent_scalar(tag='tag:yaml.org,2002:str', value=data)


def get_ordinal_indicator(number: int) -> str:
    """
    Returns the ordinal indicator for an integer.

    Args:
        number (int): An integer for which the ordinal indicator will be determined.

    Returns: str
        The integer's ordinal indicator.
    """
    ordinal_dict = {1: 'st', 2: 'nd', 3: 'rd'}
    if number > 13:
        number %= 10
    if number in list(ordinal_dict.keys()):
        return ordinal_dict[number]
    return 'th'


def get_number_with_ordinal_indicator(number: int) -> str:
    """
    Returns the number as a string with the ordinal indicator.

    Args:
        number (int): An integer for which the ordinal indicator will be determined.

    Returns: str
        The number with the respective ordinal indicator.
    """
    return f'{number}{get_ordinal_indicator(number)}'


def read_element_dicts() -> tuple[dict, dict, dict, dict]:
    """
    Read the element dictionaries from the elements.yml data file.

    Returns: tuple[dict, dict, dict]
        - A dictionary of element symbol by name.
        - A dictionary of element number by symbol.
        - A dictionary of element mass by symbol, including isotope and occurrence frequency.
        - A dictionary of covalent radii by element symbol.
    """
    elements_path = os.path.join(ARC_PATH, 'data', 'elements.yml')
    contents = read_yaml_file(elements_path)
    symbol_by_number = contents['symbol_by_number']
    number_by_symbol = {value: key for key, value in symbol_by_number.items()}
    mass_by_symbol = contents['mass_by_symbol']
    covalent_radii = contents['covalent_radii']
    covalent_radii = {element['symbol']: element['radius'] for element in covalent_radii}
    return symbol_by_number, number_by_symbol, mass_by_symbol, covalent_radii

SYMBOL_BY_NUMBER, NUMBER_BY_SYMBOL, MASS_BY_SYMBOL, COVALENT_RADII = read_element_dicts()


def count_electrons(symbols: Sequence[str],
                    charge: int = 0,
                    label: str | None = None,
                    ) -> int:
    """
    Count the number of electrons of a chemical composition.

    Returns the sum of the atomic numbers of all atoms minus the net charge, so a cation has fewer
    electrons than its neutral composition and an anion has more. With the default ``charge=0`` the
    returned value is the neutral-composition electron count.

    Args:
        symbols (Sequence[str]): The atomic symbols of the composition.
        charge (int, optional): The net charge of the species.
        label (str, optional): A species label to mention in an error message, if available.

    Returns:
        int: The number of electrons.

    Raises:
        SpeciesError: If an atomic symbol is not a recognized element symbol.
    """
    of_species = f' of species {label}' if label is not None else ''
    electrons = 0
    for symbol in symbols:
        if symbol not in NUMBER_BY_SYMBOL:
            raise SpeciesError(f'Could not identify atom symbol {symbol}{of_species}.')
        electrons += NUMBER_BY_SYMBOL[symbol]
    return electrons - charge


def is_multiplicity_parity_valid(n_electrons: int,
                                 multiplicity: int,
                                 ) -> bool:
    """
    Check whether a spin multiplicity is consistent with a number of electrons.

    ``n_electrons`` and ``multiplicity - 1`` must have the same parity, since each unpaired electron
    contributes 1 to ``multiplicity - 1`` and the remaining electrons are paired. An even number of
    electrons therefore requires an odd multiplicity, and an odd number requires an even one.

    Args:
        n_electrons (int): The number of electrons of the species, net charge included
                           (as returned by :func:`count_electrons`).
        multiplicity (int): The spin multiplicity (2S+1).

    Returns:
        bool: Whether the multiplicity is consistent with the electron count.
    """
    return n_electrons % 2 == (multiplicity - 1) % 2


def get_atom_radius(symbol: str) -> float | None:
    """
    Get the atom covalent radius of an atom in Angstroms.

    Args:
        symbol (str): The atomic symbol.

    Returns: float
        The atomic covalent radius (None if not found).
    """
    if not isinstance(symbol, str):
        raise TypeError(f'The symbol argument must be string, got {symbol} which is a {type(symbol)}')
    if symbol == 'C':
        symbol = 'C_sp3'
    r = COVALENT_RADII.get(symbol, None)
    return r


def get_element_mass(input_element: int | str,
                     isotope: int | None = None,
                     ) -> tuple[float, int]:
    """
    Returns the mass and z number of the requested isotope for a given element.
    Data taken from NIST, https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl (accessed October 2018)

    Args:
        input_element (int, str): The atomic number or symbol of the element.
        isotope (int, optional): The isotope number.

    Returns: tuple[float, int]
        - The mass of the element in amu.
        - The atomic number of the element.
    """
    symbol = None
    number = None

    if isinstance(input_element, int):
        symbol = SYMBOL_BY_NUMBER[input_element]
        number = input_element
    elif isinstance(input_element, str):
        symbol = input_element
        try:
            number = NUMBER_BY_SYMBOL[symbol]
        except KeyError:
            symbol = input_element.capitalize()
            number = NUMBER_BY_SYMBOL[symbol]

    if symbol is None or number is None:
        raise ValueError('Could not identify element {0}'.format(input_element))

    mass_list = MASS_BY_SYMBOL[symbol]

    if isotope is not None:
        # a specific isotope is required
        for iso_mass in mass_list:
            if iso_mass[0] == isotope:
                mass = iso_mass[1]
                break
        else:
            raise ValueError("Could not find requested isotope {0} for element {1}".format(isotope, symbol))
    else:
        # no specific isotope is required
        if len(mass_list[0]) == 2:
            # isotope weight is unavailable, use the first entry
            mass = mass_list[0][1]
            logging.warning('Assuming isotope {0} is representative of element {1}'.format(mass_list[0][0], symbol))
        else:
            # use the most common isotope
            max_weight = mass_list[0][2]
            mass = mass_list[0][1]
            for iso_mass in mass_list:
                if iso_mass[2] > max_weight:
                    max_weight = iso_mass[2]
                    mass = iso_mass[1]
    return mass, number

# A bond length dictionary of single bonds in Angstrom.
# https://sites.google.com/site/chempendix/bond-lengths
# https://courses.lumenlearning.com/suny-potsdam-organicchemistry/chapter/1-3-basics-of-bonding/
# 'N-O' is taken from NH2OH, 'N+_N+' and 'N+_O-' are taken from N2O4.
# 'H_H' was artificially modified from 0.74 to 1.0 since it collides quickly at 0.55.

SINGLE_BOND_LENGTH = {'C_C': 1.54, 'C_N': 1.47, 'C_P': 1.87, 'C_O': 1.43, 'C_S': 1.81, 'C_Si': 1.94,
                      'C_H': 1.09, 'C_F': 1.35, 'C_Cl': 1.77, 'C_Br': 1.91, 'C_I': 2.13,
                      'N_N': 1.45, 'N+1_N+1': 1.81, 'N_P': 1.75, 'N_O': 1.44, 'N+1_O-1': 1.2, 'N_S': 1.7, 'N_Si': 1.87,
                      'N_H': 1.04, 'N_F': 1.28, 'N_Cl': 1.75, 'N_Br': 1.84, 'N_I': 2.03,
                      'P_P': 2.21, 'P_O': 1.63, 'P_S': 2.06, 'P_Si': 2.22, 'P_H': 1.42, 'P_F': 1.57, 'P_Cl': 2.03, 'P_Br': 2.19, 'P_I': 2.38,
                      'O_O': 1.48, 'O_S': 1.67, 'O_Si': 1.66, 'O_H': 0.96, 'O_F': 1.24, 'O_Cl': 1.65, 'O_Br': 1.80, 'O_I': 2.00,
                      'S_S': 2.05, 'S_Si': 2.18, 'S_H': 1.34, 'S_F': 1.55, 'S_Cl': 2.07, 'S_Br': 2.15, 'S_I': 2.34,
                      'Si_Si': 2.35, 'Si_H': 1.48, 'Si_F': 1.75, 'Si_Cl': 2.03, 'Si_Br': 2.31, 'Si_I': 2.50,
                      'H_H': 0.75, 'H_F': 0.92, 'H_Cl': 1.27, 'H_Br': 1.41, 'H_I': 1.63,
                      'F_F': 1.42, 'F_Cl': 1.57, 'F_Br': 1.72, 'F_I': 1.91,
                      'Cl_Cl': 1.99, 'Cl_Br': 2.13, 'Cl_I': 2.32,
                      'Br_Br': 2.29, 'Br_I': 2.47,
                      'I_I': 2.66,
                      }


def get_single_bond_length(symbol_1: str,
                           symbol_2: str,
                           charge_1: int = 0,
                           charge_2: int = 0,
                           ) -> float:
    """
    Get an approximate for a single bond length between two elements.

    Args:
        symbol_1 (str): Symbol 1.
        symbol_2 (str): Symbol 2.
        charge_1 (int, optional): The partial charge of the atom represented by ``symbol_1``.
        charge_2 (int, optional): The partial charge of the atom represented by ``symbol_2``.

    Returns: float
        The estimated single bond length in Angstrom.
    """
    if charge_1 and charge_2:
        symbol_1 = f"{symbol_1}{'+' if charge_1 > 0 else ''}{charge_1}"
        symbol_2 = f"{symbol_2}{'+' if charge_2 > 0 else ''}{charge_2}"
    bond1, bond2 = '_'.join([symbol_1, symbol_2]), '_'.join([symbol_2, symbol_1])
    if bond1 in SINGLE_BOND_LENGTH.keys():
        return SINGLE_BOND_LENGTH[bond1]
    if bond2 in SINGLE_BOND_LENGTH.keys():
        return SINGLE_BOND_LENGTH[bond2]
    return 1.75


def get_bonds_from_dmat(
    dmat: np.ndarray,
    elements: tuple[str, ...] | list[str],
    charges: list[int] | None = None,
    tolerance: float = 1.2,
    bond_lone_hydrogens: bool = True,
    n_fragments: int = 1,
) -> list[tuple[int, int]]:
    """
    Guess the connectivity of a molecule from its distance matrix.

    Args:
        dmat (np.ndarray): An NxN matrix of atom distances in Angstrom.
        elements (list[str]): The corresponding element list in the same atomic order.
        charges (list[int], optional): A corresponding list of formal atomic charges.
        tolerance (float, optional): Factor by which the single‐bond length threshold is multiplied.
        bond_lone_hydrogens (bool, optional): Whether to bond unassigned H atoms.
        n_fragments (int, optional): Desired number of disconnected fragments. Defaults to 1.

    Returns:
        list[tuple[int, int]]: Sorted list of bonded atom index pairs.
    """
    n = dmat.shape[0]
    if len(elements) != n or dmat.shape != (n, n):
        raise ValueError(f"DMat shape {dmat.shape} must match number of elements {len(elements)}")
    charges = charges or [0] * n

    bonds = set()
    heavy_idx = [i for i, e in enumerate(elements) if e != 'H']

    # 1) heavy–heavy bonds by threshold
    for i in range(n):
        for j in range(i + 1, n):
            if elements[i] == 'H' or elements[j] == 'H':
                continue
            bl = get_single_bond_length(elements[i], elements[j], charges[i], charges[j])
            if dmat[i, j] <= tolerance * bl:
                bonds.add((i, j))

    # helper to recompute fragments
    def _fragments():
        seen, frags, adj = set(), [], {k: set() for k in range(n)}
        for a, b in bonds:
            adj[a].add(b); adj[b].add(a)
        for atom in range(n):
            if atom in seen:
                continue
            stack, comp = [atom], set()
            while stack:
                x = stack.pop()
                if x in comp:
                    continue
                comp.add(x); seen.add(x)
                for nb in adj[x]:
                    if nb not in comp:
                        stack.append(nb)
            frags.append(comp)
        return frags

    # 2) if targeting a single heavy fragment, bridge heavy sub‐graphs
    if n_fragments == 1:
        frags = _fragments()
        heavy_frags = [f for f in frags if any(elements[i] != 'H' for i in f)]
        while len(heavy_frags) > 1:
            best_pair, best_dist = None, float('inf')
            for A in heavy_frags:
                for B in heavy_frags:
                    if A is B:
                        continue
                    for i in A:
                        if elements[i] == 'H':
                            continue
                        for j in B:
                            if elements[j] == 'H':
                                continue
                            if dmat[i, j] < best_dist:
                                best_dist = dmat[i, j]
                                best_pair = (min(i, j), max(i, j))
            if best_pair is None:
                break
            i, j = best_pair
            bl = get_single_bond_length(elements[i], elements[j], charges[i], charges[j])
            if best_dist <= tolerance * bl:
                bonds.add(best_pair)
                frags = _fragments()
                heavy_frags = [f for f in frags if any(elements[k] != 'H' for k in f)]
            else:
                break

    # 3) hydrogen bonds
    if bond_lone_hydrogens:
        if n_fragments == 1:
            # every H → its absolute nearest neighbor (heavy or H)
            for i, sym in enumerate(elements):
                if sym != 'H':
                    continue
                if n < 2:
                    continue
                # gather distances to all other atoms
                dists = [(dmat[i, j], j) for j in range(n) if j != i]
                if not dists:
                    continue
                _, j_min = min(dists, key=lambda x: x[0])
                bonds.add((min(i, j_min), max(i, j_min)))
        else:
            # multi‐fragment: only H→heavy within threshold
            bonded_h = set()
            for i, sym in enumerate(elements):
                if sym != 'H':
                    continue
                cands = []
                for j in heavy_idx:
                    bl = get_single_bond_length('H', elements[j], charges[i], charges[j])
                    if dmat[i, j] <= tolerance * bl:
                        cands.append((dmat[i, j], j))
                if cands:
                    _, j_min = min(cands, key=lambda x: x[0])
                    bonds.add((min(i, j_min), max(i, j_min)))
                    bonded_h.add(i)
            # H–H for any leftover unbonded H
            hh_bl = get_single_bond_length('H', 'H', 0, 0)
            hh_thresh = tolerance * hh_bl
            unbonded_h = [i for i, e in enumerate(elements) if e == 'H' and i not in bonded_h]
            used = set()
            for i in unbonded_h:
                if i in used:
                    continue
                others = [j for j in unbonded_h if j != i and j not in used]
                if not others:
                    continue
                j_min = min(others, key=lambda j: dmat[i, j])
                if dmat[i, j_min] <= hh_thresh:
                    bonds.add((min(i, j_min), max(i, j_min)))
                    used.update({i, j_min})

        # 4) final bridging if still too many fragments, but only within single‐bond limits
        frags = _fragments()
        while len(frags) > n_fragments:
            best_pair, best_dist = None, float('inf')
            for A in frags:
                for B in frags:
                    if A is B:
                        continue
                    for i in A:
                        for j in B:
                            # skip H–heavy links when n_fragments>1
                            if n_fragments > 1 and (elements[i] == 'H' or elements[j] == 'H'):
                                continue
                            d = dmat[i, j]
                            if d < best_dist:
                                best_dist, best_pair = d, (min(i, j), max(i, j))
            if best_pair is None:
                break

            i, j = best_pair
            bl = get_single_bond_length(elements[i], elements[j], charges[i], charges[j])
            if best_dist <= tolerance * bl:
                bonds.add(best_pair)
                frags = _fragments()
            else:
                break
    return sorted(bonds)


def determine_top_group_indices(mol: Molecule, atom1: Atom, atom2: Atom, index: int = 1) -> tuple[list, bool]:
    """
    Determine the indices of a "top group" in a molecule.
    The top is defined as all atoms connected to atom2, including atom2, excluding the direction of atom1.
    Two ``atom_list_to_explore`` are used so the list the loop iterates through isn't changed within the loop.

    Args:
        mol (Molecule): The Molecule object to explore.
        atom1 (Atom): The pivotal atom in mol.
        atom2 (Atom): The beginning of the top relative to atom1 in mol.
        index (int, optional): Whether to return 1-index or 0-index conventions. 1 for 1-index.

    Returns: tuple[list, bool]
        - The indices of the atoms in the top (either 0-index or 1-index, as requested).
        - Whether the top has heavy atoms (is not just a hydrogen atom). ``True`` if it has heavy atoms.
    """
    top = list()
    explored_atom_list, atom_list_to_explore1, atom_list_to_explore2 = [atom1], [atom2], []
    while len(atom_list_to_explore1 + atom_list_to_explore2):
        for atom3 in atom_list_to_explore1:
            top.append(mol.vertices.index(atom3) + index)
            for atom4 in atom3.edges.keys():
                if atom4 not in explored_atom_list and atom4 not in atom_list_to_explore2:
                    if atom4.is_hydrogen():
                        # append H w/o further exploring
                        top.append(mol.vertices.index(atom4) + index)
                    else:
                        atom_list_to_explore2.append(atom4)  # explore it further
            explored_atom_list.append(atom3)  # mark as explored
        atom_list_to_explore1, atom_list_to_explore2 = atom_list_to_explore2, []
    return top, not atom2.is_hydrogen()


def extremum_list(lst: list,
                  return_min: bool = True,
                  ) -> int | None:
    """
    A helper function for finding the extremum (either minimum or maximum) of a list of numbers (int/float)
    where some entries could be ``None``.

    Args:
        lst (list): The list.
        return_min (bool, optional): Whether to return the minimum or the maximum.
                                    ``True`` for minimum, ``False`` for maximum, ``True`` by default.

    Returns: int | None
        The entry with the minimal/maximal value.
    """
    if lst is None or len(lst) == 0 or all([entry is None for entry in lst]):
        return None
    elif len(lst) == 1:
        return lst[0]
    if return_min:
        return min([entry for entry in lst if entry is not None])
    else:
        return max([entry for entry in lst if entry is not None])


def get_extremum_index(lst: list,
                       return_min: bool = True,
                       skip_values: list | None = None
                       ) -> int | None:
    """
    A helper function for finding the extremum (either minimum or maximum) of a list of numbers (int/float)
    where some entries could be ``None``.

    Args:
        lst (list): The list.
        return_min (bool, optional): Whether to return the minimum or the maximum.
                                    ``True`` for minimum, ``False`` for maximum, ``True`` by default.
        skip_values (list, optional): Values to skip when checking for extermum, e.g., 0.

    Returns: int | None
        The index of an entry with the minimal/maximal value.
    """
    if len(lst) == 0:
        return None
    elif all([entry is None for entry in lst]):
        return None
    elif len(lst) == 1:
        return 0
    skip_values = skip_values + [None] if skip_values is not None else [None]
    extremum_index = 0
    for i, entry in enumerate(lst):
        if entry in skip_values:
            continue
        if return_min:
            if entry < lst[extremum_index]:
                extremum_index = i
        else:
            if entry > lst[extremum_index]:
                extremum_index = i
    return extremum_index


def sum_list_entries(lst: list[int | float],
                     multipliers: list[int | float] | None = None,
                     ) -> float | None:
    """
    Sum all entries in a list. If any entry is ``None``, return ``None``.
    If ``multipliers`` is given, multiply each entry in ``lst`` by the respective multiplier entry.

    Args:
        lst (list): The list to process.
        multipliers (list, optional): A list of multipliers.

    Returns:
        float | None: The result.
    """
    if any(entry is None or not isinstance(entry, (int, float)) for entry in lst):
        return None
    if multipliers is None:
        return sum(lst)
    return float(np.dot(lst, multipliers + [1] * (len(lst) - len(multipliers))))


def sort_two_lists_by_the_first(list1: list[float | int | None],
                                list2: list[float | int | None],
                                ) -> tuple[list[float | int], list[float | int]]:
    """
    Sort two lists in increasing order by the values of the first list.
    Ignoring None entries from list1 and their respective entries in list2.
    The function was written in this format rather the more pytonic ``zip(*sorted(zip(list1, list2)))`` style
    to accommodate for dictionaries as entries of list2, otherwise a
    ``TypeError: '<' not supported between instances of 'dict' and 'dict'`` error is raised.

    Args:
        list1 (list, tuple): Entries are floats or ints (could also be None).
        list2 (list, tuple): Entries could be anything.

    Raises:
        InputError: If types are wrong, or lists are not the same length.

    Returns: tuple[list, list]
        - Sorted values from list1, ignoring None entries.
        - Respective entries from list2.
    """
    if not isinstance(list1, (list, tuple)) or not isinstance(list2, (list, tuple)):
        raise InputError(f'Arguments must be lists, got: {type(list1)} and {type(list2)}')
    for entry in list1:
        if not isinstance(entry, (float, int)) and entry is not None:
            raise InputError(f'Entries of list1 must be either floats or integers, got: {type(entry)}.')
    if len(list1) != len(list2):
        raise InputError(f'Both lists must be the same length, got {len(list1)} and {len(list2)}')

    # remove None entries from list1 and their respective entries from list2:
    new_list1, new_list2 = list(), list()
    for entry1, entry2 in zip(list1, list2):
        if entry1 is not None:
            new_list1.append(entry1)
            new_list2.append(entry2)
    indices = list(range(len(new_list1)))

    zipped_lists = zip(new_list1, indices)
    sorted_lists = sorted(zipped_lists)
    sorted_list1 = [x for x, _ in sorted_lists]
    sorted_indices = [x for _, x in sorted_lists]
    sorted_list2 = [0] * len(new_list2)
    for counter, index in enumerate(sorted_indices):
        sorted_list2[counter] = new_list2[index]
    return sorted_list1, sorted_list2


def check_that_all_entries_are_in_list(list_1: list | tuple, list_2: list | tuple) -> bool:
    """
    Check that all entries from ``list_2`` are in ``list_1``, and that the lists are the same length.
    Useful for testing that two lists are equal regardless of entry order.

    Args:
        list_1 (list, tuple): Entries are floats or ints (could also be None).
        list_2 (list, tuple): Entries could be anything.

    Returns: bool
        Whether all entries from ``list_2`` are in ``list_1`` and the lists are the same length.
    """
    if len(list_1) != len(list_2):
        return False
    for entry in list_2:
        if entry not in list_1:
            return False
    return True


def key_by_val(dictionary: dict,
               value: Any,
               ) -> Any:
    """
    A helper function for getting a key from a dictionary corresponding to a certain value.
    Does not check for value unicity.

    Args:
        dictionary (dict): The dictionary.
        value: The value.

    Raises:
        ValueError: If the value could not be found in the dictionary.

    Returns: Any
        The key.
    """
    for key, val in dictionary.items():
        if val == value or (isinstance(value, int) and val == f'X{value}'):
            return key
    raise ValueError(f'Could not find value {value} in the dictionary\n{dictionary}')


def almost_equal_lists(iter1: list | tuple | np.ndarray,
                       iter2: list | tuple | np.ndarray,
                       rtol: float = 1e-05,
                       atol: float = 1e-08,
                       ) -> bool:
    """
    A helper function for checking whether two iterables are almost equal.

    Args:
        iter1 (list, tuple, np.ndarray): An iterable.
        iter2 (list, tuple, np.ndarray): An iterable.
        rtol (float, optional): The relative tolerance parameter.
        atol (float, optional): The absolute tolerance parameter.

    Returns: bool
        ``True`` if they are almost equal, ``False`` otherwise.
    """
    if len(iter1) != len(iter2):
        return False
    for entry1, entry2 in zip(iter1, iter2):
        if isinstance(entry1, (list, tuple, np.ndarray)) and isinstance(entry2, (list, tuple, np.ndarray)):
            if not almost_equal_lists(iter1=entry1, iter2=entry2, rtol=rtol, atol=atol):
                return False
        else:
            if isinstance(entry1, (int, float, np.float32, np.float64)) \
                    and isinstance(entry2, (int, float, np.float32, np.float64)):
                if not np.isclose([entry1], [entry2], rtol=rtol, atol=atol):
                    return False
            else:
                if entry1 != entry2:
                    return False
    return True


def almost_equal_coords(xyz1: dict,
                        xyz2: dict,
                        rtol: float = 1e-03,
                        atol: float = 1e-04,
                        ) -> bool:
    """
    A helper function for checking whether two xyz's are almost equal. Also checks equal symbols.

    Args:
        xyz1 (dict): Cartesian coordinates.
        xyz2 (dict): Cartesian coordinates.
        rtol (float, optional): The relative tolerance parameter.
        atol (float, optional): The absolute tolerance parameter.

    Returns: bool
        ``True`` if they are almost equal, ``False`` otherwise.
    """
    if not isinstance(xyz1, dict) or not isinstance(xyz2, dict):
        raise TypeError(f'xyz1 and xyz2 must be dictionaries, got {type(xyz1)} and {type(xyz2)}:\n{xyz1}\n{xyz2}')
    for symbol_1, symbol_2 in zip(xyz1['symbols'], xyz2['symbols']):
        if symbol_1 != symbol_2:
            logger.debug(f"Cannot compare coords, xyz1 and xyz2 have different symbols:"
                          f"\n{xyz1['symbols']}\nand:\n{xyz2['symbols']}")
    for xyz_coord1, xyz_coord2 in zip(xyz1['coords'], xyz2['coords']):
        for xyz1_c, xyz2_c in zip(xyz_coord1, xyz_coord2):
            if not np.isclose([xyz1_c], [xyz2_c], rtol=rtol, atol=atol):
                return False
    return True


def almost_equal_coords_lists(xyz1: list[dict] | dict,
                              xyz2: list[dict] | dict,
                              rtol: float = 1e-03,
                              atol: float = 1e-04,
                              ) -> bool:
    """
    A helper function for checking two lists of xyzs has at least one entry in each that is almost equal.
    Useful for comparing xyzs in unit tests.

    Args:
        xyz1 (list[dict] | dict): Either a dict-format xyz, or a list of them.
        xyz2 (list[dict] | dict): Either a dict-format xyz, or a list of them.
        rtol (float, optional): The relative tolerance parameter.
        atol (float, optional): The absolute tolerance parameter.

    Returns: bool
        Whether at least one entry in each input xyzs is almost equal to an entry in the other xyz.
    """
    if not isinstance(xyz1, list):
        xyz1 = [xyz1]
    if not isinstance(xyz2, list):
        xyz2 = [xyz2]
    for xyz1_entry in xyz1:
        for xyz2_entry in xyz2:
            if xyz1_entry['symbols'] != xyz2_entry['symbols']:
                continue
            if almost_equal_coords(xyz1_entry, xyz2_entry, rtol=rtol, atol=atol):
                return True
    return False


def is_equal_family_product_dicts(dicts1: list[dict],
                                  dicts2: list[dict],
                                  ) -> bool:
    """
    Compare two lists of family‐product dictionaries for equality.
    Returns True if they have the same length and, for each corresponding entry:

    - ``family``, ``group_labels``, ``own_reverse``, and ``discovered_in_reverse`` are equal.
    - ``products`` lists contain Molecules with the same SMILES in the same order.
    - ``r_label_map`` and ``p_label_map`` dicts are equal.

    Args:
        dicts1: First list of product‐dicts from determine_possible_reaction_products_from_family.
        dicts2: Second list of product‐dicts to compare against.

    Returns:
        bool: True if all entries match, False otherwise.
    """
    if len(dicts1) != len(dicts2):
        return False

    for d1, d2 in zip(dicts1, dicts2):
        # compare scalar fields
        if d1.get('family') != d2.get('family'):
            return False
        if d1.get('group_labels') != d2.get('group_labels'):
            return False
        if d1.get('own_reverse') != d2.get('own_reverse'):
            return False
        if d1.get('discovered_in_reverse') != d2.get('discovered_in_reverse'):
            return False

        # compare products by SMILES
        prods1 = d1.get('products', [])
        prods2 = d2.get('products', [])
        smiles1 = [m.smiles for m in prods1]
        smiles2 = [m.smiles for m in prods2]
        if smiles1 != smiles2:
            return False

        # compare label maps
        if d1.get('r_label_map', {}) != d2.get('r_label_map', {}):
            return False
        if d1.get('p_label_map', {}) != d2.get('p_label_map', {}):
            return False

    return True


def is_notebook() -> bool:
    """
    Check whether ARC was called from an IPython notebook.

    Returns: bool
        ``True`` if ARC was called from a notebook, ``False`` otherwise.
    """
    try:
        shell = get_ipython().__class__.__name__
        if shell == 'ZMQInteractiveShell':
            return True  # Jupyter notebook or qtconsole.
        elif shell == 'TerminalInteractiveShell':
            return False  # Terminal running IPython.
        else:
            return False  # Other type (?)
    except NameError:
        return False  # Probably standard Python interpreter.


def is_str_float(value: str | None) -> bool:
    """
    Check whether a string can be converted to a floating number.

    Args:
        value (str): The string to check.

    Returns: bool
        ``True`` if it can, ``False`` otherwise.
    """
    try:
        float(value)
        return True
    except (ValueError, TypeError):
        return False


def get_finite_float(value: str | None) -> float | None:
    """
    Convert a string to a finite floating number.

    Args:
        value (str): The string to convert.

    Returns: float | None
        The number, or ``None`` if the string cannot be converted to a floating number or the number
        is NaN or infinite.
    """
    if not is_str_float(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def is_str_int(value: str | None) -> bool:
    """
    Check whether a string can be converted to an integer.

    Args:
        value (str): The string to check.

    Returns: bool
        ``True`` if it can, ``False`` otherwise.
    """
    try:
        int(value)
        return True
    except (ValueError, TypeError):
        return False


def clean_text(text: str) -> str:
    """
    Clean a text string from leading and trailing whitespaces, newline characters, and double quotes.

    Args:
        text (str): The text to clean.

    Returns:
        str: The cleaned text.
    """
    text = text.strip()
    text = text.lstrip('\n').rstrip('\n')
    text = text.replace('"', '')
    text = text.rstrip(',')
    text = text.lstrip('\n').rstrip('\n')
    return text


def join_stream_lines(stream: list | tuple | str | bytes | None) -> str:
    """
    Join the content of a standard output or standard error stream into a single line of text.
    Each line is stripped of surrounding whitespace before being joined by a single space,
    and the result is stripped as well. Bytes are decoded as UTF-8, undecodable characters
    are replaced.

    Args:
        stream (list | tuple | str | bytes | None): The stream content, either as a sequence of lines
                                                    or as a single string.

    Returns:
        str: The joined stream content, an empty string if the stream is empty or ``None``.
    """
    if stream is None:
        return ''
    if isinstance(stream, (list, tuple)):
        return ' '.join(_decode_stream_line(line) for line in stream).strip()
    return _decode_stream_line(stream)


def _decode_stream_line(line) -> str:
    """
    Render a single line of a standard output or standard error stream as stripped text.
    Bytes are decoded as UTF-8, undecodable characters are replaced.

    Args:
        line: The line to render.

    Returns:
        str: The stripped text of the line.
    """
    if isinstance(line, (bytes, bytearray)):
        return line.decode('utf-8', errors='replace').strip()
    return str(line).strip()


def time_lapse(t0) -> str:
    """
    A helper function returning the elapsed time since t0.

    Args:
        t0 (time.pyi): The initial time the count starts from.

    Returns: str
        A "D HH:MM:SS" formatted time difference between now and t0.
    """
    t = time.time() - t0
    m, s = divmod(t, 60)
    h, m = divmod(m, 60)
    d, h = divmod(h, 24)
    if d > 0:
        d = f'{d:.0f} days, '
    else:
        d = ''
    return f'{d}{h:02.0f}:{m:02.0f}:{s:02.0f}'


def format_duration(duration: 'datetime.timedelta | str | None') -> str:
    """
    Format a duration briefly, in the largest unit it fills, e.g. '3.4 s', '47.2 m', '13.1 h', '2.1 d'.

    Seconds ('s') are used below a minute, minutes ('m') below an hour, hours ('h') below a day,
    and days ('d') beyond that. The value is given to one decimal place and is followed by a space
    and the symbol of its unit. A duration of exactly zero is reported as '0.0 s'. A negative
    duration, and a value that cannot be read as a duration, are reported as an empty string.

    A string duration is read by :func:`timedelta_from_str`, so both accept the same grammars.
    An empty or blank string is treated as an absent duration and is not reported as unreadable.

    Args:
        duration (datetime.timedelta, str, optional): The duration, either a timedelta object
                                                      or its ``str()`` representation,
                                                      e.g. '2 days, 3:04:05.678'.

    Returns: str
        The brief representation of the duration.
    """
    if isinstance(duration, str):
        duration = timedelta_from_str(duration) if duration.strip() else None
    if not isinstance(duration, datetime.timedelta) or duration.total_seconds() < 0:
        return ''
    seconds = duration.total_seconds()
    for limit, divisor, unit in ((60, 1, 's'), (60, 60, 'm'), (24, 3600, 'h')):
        value = seconds / divisor
        if round(value, 1) < limit:
            return f'{value:.1f} {unit}'
    return f'{seconds / 86400:.1f} d'


def estimate_orca_mem_cpu_requirement(num_heavy_atoms: int,
                                      server: str = '',
                                      consider_server_limits: bool = False,
                                      node_memory_gb: float | None = None,
                                      ) -> tuple[int, float]:
    """
    Estimates memory and cpu requirements for an Orca job.

    Args:
        num_heavy_atoms (int): The number of heavy atoms in the species.
        server (str): The name of the server where Orca runs.
        consider_server_limits (bool):  Try to give realistic estimations.
        node_memory_gb (float, optional): The memory of the node of the server in GB, which replaces the ``memory`` of
                                          the server in the ``servers`` dictionary when the server limits are
                                          considered, e.g., the memory that troubleshooting assumes for a server that
                                          does not define it.

    Returns: tuple[int, float]:
        - The amount of total memory (MB)
        - The number of cpu cores required for the Orca job for a given species.
    """
    max_server_mem_gb = None
    max_server_cpus = None

    if consider_server_limits:
        if server in servers:
            max_server_mem_gb = servers[server].get('memory', None)
            max_server_cpus = servers[server].get('cpus', None)
        else:
            logger.debug(f'Cannot find server {server} in settings.py')
            consider_server_limits = False

        max_server_mem_gb = max_server_mem_gb if is_str_int(max_server_mem_gb) else None
        max_server_cpus = max_server_cpus if is_str_int(max_server_cpus) else None
        if node_memory_gb is not None:
            max_server_mem_gb = node_memory_gb

    est_cpu = 2 + num_heavy_atoms * 4
    if consider_server_limits and max_server_cpus and est_cpu > max_server_cpus:
        est_cpu = max_server_cpus

    est_memory = 2000.0 * est_cpu
    if consider_server_limits and max_server_mem_gb and est_memory > max_server_mem_gb * 1024:
        est_memory = max_server_mem_gb * 1024

    return est_cpu, est_memory


def check_torsion_change(torsions: pd.DataFrame,
                         index_1: int | str,
                         index_2: int | str,
                         threshold: float | int = 20.0,
                         delta: float | int = 0.0,
                         ) -> pd.DataFrame:
    """
    Compare two sets of torsions (in DataFrame) and check if any entry has a
    difference larger than threshold. The output is a DataFrame consisting of
    ``True``/``False``, indicating which torsions changed significantly.

    Args:
        torsions (pd.DataFrame): A DataFrame consisting of multiple sets of torsions.
        index_1 (int | str): The index of the first conformer.
        index_2 (int | str): The index of the second conformer.
        threshold (float | int): The threshold used to determine the difference significance.
        delta (float | int): A known difference between torsion pairs,
                                   delta = tor[index_1] - tor[index_2].
                                   E.g.,for the torsions to be scanned, the
                                   differences are equal to the scan resolution.

    Returns: pd.DataFrame
        A DataFrame consisting of ``True``/``False``, indicating
        which torsions changed significantly. ``True`` for significant change.
    """
    # First iteration without 180/-180 adjustment
    change = (torsions[index_1] - torsions[index_2] - delta).abs() > threshold
    # Apply 180/-180 adjustment to those shown significance
    for label in change[change == True].index:
        # a -180 / 180 flip causes different sign
        if torsions.loc[label, index_1] * torsions.loc[label, index_2] < 0:
            if torsions.loc[label, index_1] < 0 \
              and abs(torsions.loc[label, index_1] + 360 - torsions.loc[label, index_2] - delta) < threshold:
                change[label] = False
            elif torsions.loc[label, index_2] < 0 \
                    and abs(torsions.loc[label, index_1] - 360 - torsions.loc[label, index_2] - delta) < threshold:
                change[label] = False
    return change


def is_same_pivot(torsion1: list | str,
                  torsion2: list | str,
                  ) -> bool | None:
    """
    Check if two torsions have the same pivots.

    Args:
        torsion1 (list | str): The four atom indices representing the first torsion.
        torsion2 (Union: [list, str]): The four atom indices representing the second torsion.

    Returns: bool | None
        ``True`` if two torsions share the same pivots.
    """
    torsion1 = ast.literal_eval(torsion1) if isinstance(torsion1, str) else torsion1
    torsion2 = ast.literal_eval(torsion2) if isinstance(torsion2, str) else torsion2
    if not (len(torsion1) == len(torsion2) == 4):
        return False
    if torsion1[1:3] == torsion2[1:3] or torsion1[1:3] == torsion2[1:3][::-1]:
        return True
    return False


def is_same_sequence_sublist(child_list: list, parent_list: list) -> bool:
    """
    Check if the parent list has a sublist which is identical to the child list including the sequence.
    Examples:
        - child_list = [1,2,3], parent_list=[5,1,2,3,9] -> ``True``
        - child_list = [1,2,3], parent_list=[5,6,1,3,9] -> ``False``

    Args:
        child_list (list): The child list (the pattern to search in the parent list).
        parent_list (list): The parent list.

    Returns: bool
        ``True`` if the sublist is in the parent list.
    """
    if len(parent_list) < len(child_list):
        return False
    if any([item not in parent_list for item in child_list]):
        return False
    for index in range(len(parent_list) - len(child_list) + 1):
        if child_list == parent_list[index:index + len(child_list)]:
            return True
    return False


def distance_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute the Euclidean distance matrix between rows of two arrays.

    This function is equivalent to `scipy.spatial.distance.cdist(a, b, 'Euclidean')`
    but implemented using pure NumPy for zero dependencies.

    Args:
        a (np.ndarray): First array of shape (m, d)
        b (np.ndarray): Second array of shape (n, d)

    Returns:
        np.ndarray: Distance matrix of shape (m, n) where element (i, j) is the
                    Euclidean distance between a[i] and b[j]
    """
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Inner dimensions must match. Got {a.shape[1]}D and {b.shape[1]}D")
    diff = a[:, np.newaxis, :] - b[np.newaxis, :, :]
    np.square(diff, out=diff)
    return np.sqrt(np.sum(diff, axis=-1))


def get_ordered_intersection_of_two_lists(l1: list,
                                          l2: list,
                                          order_by_first_list: bool | None = True,
                                          return_unique: bool | None = True,
                                          ) -> list:
    """
    Find the intersection of two lists by order.

    Examples:
        - l1 = [1, 2, 3, 3, 5, 6], l2 = [6, 3, 5, 5, 1], order_by_first_list = ``True``, return_unique = ``True``
          -> [1, 3, 5, 6] unique values in the intersection of l1 and l2, order following value's first appearance in l1

        - l1 = [1, 2, 3, 3, 5, 6], l2 = [6, 3, 5, 5, 1], order_by_first_list = ``True``, return_unique = ``False``
          -> [1, 3, 3, 5, 6] unique values in the intersection of l1 and l2, order following value's first appearance in l1

        - l1 = [1, 2, 3, 3, 5, 6], l2 = [6, 3, 5, 5, 1], order_by_first_list = ``False``, return_unique = ``True``
          -> [6, 3, 5, 1] unique values in the intersection of l1 and l2, order following value's first appearance in l2

        - l1 = [1, 2, 3, 3, 5, 6], l2 = [6, 3, 5, 5, 1], order_by_first_list = ``False``, return_unique = ``False``
          -> [6, 3, 5, 5, 1] unique values in the intersection of l1 and l2, order following value's first appearance in l2

    Args:
        l1 (list): The first list.
        l2 (list): The second list.
        order_by_first_list (bool, optional): Whether to order the output list using the order of the values in the first list.
        return_unique (bool, optional): Whether to return only unique values in the intersection of two lists.

    Returns: list
        An ordered list of the intersection of two input lists.
    """
    if order_by_first_list:
        l3 = [v for v in l1 if v in l2]
    else:
        l3 = [v for v in l2 if v in l1]

    lookup = set()
    if return_unique:
        l3 = [v for v in l3 if v not in lookup and lookup.add(v) is None]

    return l3


def is_angle_linear(angle: float,
                    tolerance: float = 0.9,
                    ) -> bool:
    """
    Check whether an angle is close to 180 or 0 degrees.

    Args:
        angle (float): The angle in degrees.
        tolerance (float): The tolerance to consider.

    Returns:
        bool: Whether the angle is close to 180 or 0 degrees, ``True`` if it is.
    """
    return (180 - tolerance < angle <= 180) or (0 <= angle < tolerance)


def is_xyz_linear(xyz: dict | None) -> bool | None:
    """
    Determine whether the xyz coords represents a linear molecule.

    Args:
        xyz (dict): The xyz coordinates in dict format.

    Returns:
        bool: Whether the molecule is linear, ``True`` if it is.
    """
    if not xyz or 'coords' not in xyz or 'symbols' not in xyz:
        return None
    coordinates = np.array(xyz['coords'])
    n_atoms = len(coordinates)
    if n_atoms == 1:
        return False
    if n_atoms == 2:
        return True

    for i in range(1, n_atoms - 1):
        v1 = coordinates[i - 1] - coordinates[i]
        v2 = coordinates[i + 1] - coordinates[i]
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            continue
        cos_angle = np.dot(v1, v2) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = math.degrees(np.arccos(cos_angle))
        if not is_angle_linear(angle, tolerance=0.1):
            return False
    return True


def get_angle_in_180_range(angle: int | float | str,
                           round_to: int | None = 2,
                           ) -> float:
    """
    Get the corresponding angle in the -180 to +180 degree range, [-180, 180)

    Args:
        angle (int | float | str): An angle in degrees. Accepts a string too, since the Scheduler
                                   stores rotor dihedrals as ':.2f' strings for YAML restart serialization.
        round_to (int, optional): The number of decimal figures to round the result to.
                                  ``None`` to not round. Default: 2.

    Returns:
        float: The corresponding angle in the -180 to +180 degree range.
    """
    angle = float(angle)
    wrapped = (angle + HALF_CIRCLE) % FULL_CIRCLE - HALF_CIRCLE
    return round(wrapped, round_to) if round_to is not None else wrapped


def signed_angular_diff(phi_1: float, phi_2: float) -> float:
    r"""
    Compute the signed minimal angular difference between two angles (in degrees).

    This returns the value of (phi1 - phi2), wrapped into the interval (-180, 180],
    so that the result represents the smallest signed rotation from phi_2 to phi_1:

    - A positive value means phi1 is ahead of phi2 in the counter-clockwise (CCW) direction.
    - A negative value means phi1 trails phi2 (i.e., clockwise rotation).

    Args:
        phi_1 (float): First angle in degrees.
        phi_2 (float): Second angle in degrees to subtract from phi1.

    Returns:
        float: The signed minimal difference in the range (-180, 180].

    Examples:
        >>> signed_angular_diff(10, 15)
        -5.0
        >>> signed_angular_diff(15, 10)
        5.0
        >>> signed_angular_diff(350, 10)
        -20.0
        >>> signed_angular_diff(10, 350)
        20.0
        >>> signed_angular_diff(-170, 170)
        20.0
        >>> signed_angular_diff(170, -170)
        -20.0
    """
    return get_angle_in_180_range(phi_1 - phi_2)


def get_close_tuple(key_1: tuple[float | str, ...],
                    keys: list[tuple[float | str, ...]],
                    tolerance: float = 0.05,
                    raise_error: bool = False,
                    ) -> tuple[float | str, ...] | None:
    """
    Get a key from a list of keys close in value to the given key.
    Even if just one of the items in the key has a close match, use the close value.

    Args:
        key_1 (tuple[float | str, float | str]): The key used for the search.
        keys (list[tuple[float | str, float | str]]): The list of keys to search within.
        tolerance (float, optional): The tolerance within which keys are determined to be close.
        raise_error (bool, optional): Whether to raise a ValueError if a close key wasn't found.

    Raises:
        ValueError: If a key in ``keys`` has a different length than ``key_1``.
        ValueError: If a close key was not found and ``raise_error`` is ``True``.

    Returns:
        tuple[float | str, ...] | None: A key from the keys list close in value to the given key.
    """
    key_1_floats = tuple(float(item) for item in key_1)
    for key_2 in keys:
        if len(key_1) != len(key_2):
            raise ValueError(f'Length of key_1, {key_1}, ({len(key_1)}) must be equal to the lengths of all keys '
                             f'(got a second key, {key_2}, with length {len(key_2)}).')
        key_2_floats = tuple(float(item) for item in key_2)
        if all(abs(item_1 - item_2) <= tolerance for item_1, item_2 in zip(key_1_floats, key_2_floats)):
            return key_2

    updated_key_1 = [None] * len(key_1)
    for key_2 in keys:
        key_2_floats = tuple(float(item) for item in key_2)
        for i, item in enumerate(key_2_floats):
            if abs(item - key_1_floats[i]) <= tolerance:
                updated_key_1[i] = key_2[i]

    if any(key is not None for key in updated_key_1):
        return tuple(updated_key_1[i] or key_1[i] for i in range(len(key_1)))
    elif not raise_error:
        # couldn't find a close key
        return None
    raise ValueError(f'Could not locate a key close to {key_1} within the tolerance {tolerance} in the given keys list.')


TIMEDELTA_STR_REGEX = re.compile(r'^(?:(?P<days>[-+]?\d+)\s+days?,\s*)?'
                                 r'(?P<hours>\d{1,2}):(?P<minutes>\d{2}):(?P<seconds>\d{2})'
                                 r'(?:\.(?P<microseconds>\d{1,6}))?$')
TIMEDELTA_COMPACT_REGEX = re.compile(r'^(?:(?P<hours>\d+)hr)?(?:(?P<minutes>\d+)m)?(?:(?P<seconds>\d+)s)?$')


def timedelta_from_str(time_str: str) -> datetime.timedelta | None:
    """
    Get a datetime.timedelta object from its string representation.

    Two grammars are accepted. The primary one is the ``str(datetime.timedelta)`` representation,
    e.g., '0:00:03.420000', '2 days, 3:00:00', or '-1 day, 23:59:59', which is the form ARC persists
    in restart.yml and output.yml. The secondary one is a compact 'hr'/'m'/'s' form, e.g., '1hr2m3s'
    or '45s', in which at least one of the three components must be present.

    Args:
        time_str (str): The string representation of a datetime.timedelta object.

    Returns:
        datetime.timedelta | None: The corresponding timedelta object,
                                   or ``None`` if ``time_str`` does not represent a duration.
    """
    if not isinstance(time_str, str) or not time_str.strip():
        logger.warning(f'Could not interpret {time_str!r} as a time delta, returning None.')
        return None
    match = TIMEDELTA_STR_REGEX.match(time_str.strip())
    if match is None:
        match = TIMEDELTA_COMPACT_REGEX.match(time_str.strip())
        if match is None or not any(match.groupdict().values()):
            logger.warning(f'Could not interpret {time_str!r} as a time delta, returning None.')
            return None
    time_params = {}
    for name, param in match.groupdict().items():
        if param is not None:
            time_params[name] = int(param.ljust(6, '0')) if name == 'microseconds' else int(param)
    return datetime.timedelta(**time_params)


def torsions_to_scans(descriptor: list[list[int]] | None,
                      direction: int = 1,
                      ) -> list[list[int]] | None:
    """
    Convert torsions to scans or vice versa.
    In ARC we define a torsion as a list of four atoms with 0-indices.
    We define a scan  as a list of four atoms with 1-indices.
    This function converts one format to the other.

    Args:
        descriptor (list): The torsions or scans list.
        direction (int, optional): 1: Convert torsions to scans; -1: Convert scans to torsions.

    Returns:
        list[list[int]] | None: The converted indices.
    """
    if descriptor is None:
        return None
    if not isinstance(descriptor, (list, tuple)):
        raise TypeError(f'Expected a list, got {descriptor} which is a {type(descriptor)}')
    if not isinstance(descriptor[0], (list, tuple)):
        descriptor = [descriptor]
    direction = direction if direction == 1 else -1  # Anything other than 1 is translated to -1.
    new_descriptor = [convert_list_index_0_to_1(entry, direction) for entry in descriptor]
    if any(any(item < 0 for item in entry) for entry in new_descriptor):
        raise ValueError(f'Got an illegal value when converting:\n{descriptor}\ninto:\n{new_descriptor}')
    return new_descriptor


def convert_list_index_0_to_1(_list: list | tuple, direction: int = 1) -> list | tuple:
    """
    Convert a list from 0-indexed to 1-indexed, or vice versa.
    Ensures positive values in the resulting list.

    Args:
        _list (list): The list to be converted.
        direction (int, optional): Either 1 or -1 to convert 0-indexed to 1-indexed or vice versa, respectively.

    Raises:
        ValueError: If the new list contains negative values.

    Returns:
        list | tuple: The converted indices.
    """
    new_list = [item + direction for item in _list]
    if any(val < 0 for val in new_list):
        raise ValueError(f'The resulting list from converting {_list} has negative values:\n{new_list}')
    if isinstance(_list, tuple):
        new_list = tuple(new_list)
    return new_list


def calc_rmsd(x: list | np.ndarray,
              y: list | np.ndarray,
              ) -> float:
    """
    Compute the root-mean-square deviation between two matrices.

    Args:
        x (np.ndarray): Matrix 1.
        y (np.ndarray): Matrix 2.

    Returns:
        float: The RMSD score of two matrices.
    """
    x = np.array(x) if isinstance(x, list) else x
    y = np.array(y) if isinstance(y, list) else y
    d = x - y
    n = x.shape[0]
    sqr_sum = (d ** 2).sum()
    rmsd = np.sqrt(sqr_sum / n)
    return float(rmsd)


def safe_copy_file(source: str,
                   destination: str,
                   wait: int = 10,
                   max_cycles: int = 15,
                   ):
    """
    Copy a file safely.

    Args:
        source (str): The full path to the file to be copied.
        destination (str): The full path to the file destination.
        wait (int, optional): The number of seconds to wait between cycles.
        max_cycles (int, optional): The maximum number of cycles to try.
    """
    for i in range(max_cycles):
        try:
            shutil.copyfile(src=source, dst=destination)
        except shutil.SameFileError:
            break
        except NotADirectoryError:
            print(f'Expected "source" and "destination" to be directories. Trying to extract base paths.')
            if os.path.isfile(source):
                source = os.path.dirname(source)
            if os.path.isfile(destination):
                destination = os.path.dirname(destination)
        except OSError:
            time.sleep(wait)
        else:
            break
        if i >= max_cycles:
            break


def dfs(mol: Molecule,
        start: int,
        sort_result: bool = True,
        ) -> list[int]:
    """
    A depth-first search algorithm for graph traversal of a Molecule object instance.

    Args:
        mol (Molecule): The Molecule to search.
        start (int): The index of the first atom in the search.
        sort_result (bool, optional): Whether to sort the returned visited indices.

    Returns:
        list[int]: Indices of all atoms connected to the starting atom.
    """
    if start >= len(mol.atoms):
        raise ValueError(f'Got a wrong start number {start} for a molecule with only {len(mol.atoms)} atoms.')
    visited = list()
    stack = deque()
    stack.append(start)
    while stack:
        key = stack.pop()
        if key in visited:
            continue
        visited.append(key)
        for atom in mol.atoms[key].edges.keys():
            stack.append(mol.atoms.index(atom))
    visited = sorted(visited) if sort_result else visited
    return visited


def sort_atoms_in_descending_label_order(mol: Molecule) -> None:
    """
    If all atoms in the molecule object have a label, this function reassign the
    .atoms in Molecule with a list of atoms with the orders based on the labels of the atoms.
    for example, [int(atom.label) for atom in mol.atoms] is [1, 4, 32, 7],
    then the function will return the new atom with the order [1, 4, 7, 32]

    Args:
        mol (Molecule): An RMG Molecule object, with labeled atoms
    """
    if any(atom.label is None for atom in mol.atoms):
        return None
    try:
        mol.atoms = sorted(mol.atoms, key=lambda x: int(x.label))
    except ValueError:
        logger.warning(f"Some atom(s) in molecule.atoms are not integers.\nGot {[atom.label for atom in mol.atoms]}")
        return None


def is_xyz_mol_match(mol: Molecule,
                     xyz: dict) -> bool:
    """
    A helper function that matches RMG's Molecule object to an xyz,
    used in _scissors to match xyz and the cut products.
    This function only checks the molecular formula.

    Args:
        mol: rmg Molecule object
        xyz: coordinates of the cut product
    
    Returns:
        bool: ``True`` if the xyz and molecule match, ``False`` otherwise
    """
    element_dict_mol = mol.get_element_count()

    element_dict_xyz = dict()
    for atom in xyz['symbols']:
        if atom in element_dict_xyz:
            element_dict_xyz[atom] += 1
        else:
            element_dict_xyz[atom] = 1

    for element, count in element_dict_mol.items():
        if element not in element_dict_xyz or element_dict_xyz[element] != count:
            return False
    return True


def convert_to_hours(time_str:str) -> float:
    """Convert walltime string in format HH:MM:SS to hours.

    Args:
        time_str (str): A time string in format HH:MM:SS
    
    Returns:
        float: The time in hours
    """
    h, m, s = map(int, time_str.split(':'))
    return h + m / 60 + s / 3600


def get_temperature_tuple(temperature: int | float | Sequence | None,
                          name: str = 'The temperature',
                          ) -> tuple[int | float, str] | None:
    """
    Convert a temperature in Kelvin, given as a number or as a (value, unit) list or tuple, to a (value, 'K') tuple.
    The unit is case-insensitive. A numpy number is converted to a Python number.

    Args:
        temperature (int | float | Sequence, optional): The temperature, e.g., ``600`` or ``[600, 'K']``.
        name (str, optional): The name of the temperature argument, used in error messages.

    Raises:
        InputError: If ``temperature`` is not a positive, finite temperature in Kelvin.

    Returns:
        tuple[int | float, str] | None: The (value, 'K') tuple, or ``None`` if ``temperature`` is ``None``.
    """
    if temperature is None:
        return None
    is_pair = isinstance(temperature, (list, tuple)) and len(temperature) == 2
    value, unit = temperature if is_pair else (temperature, 'K')
    if isinstance(value, np.number):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not isinstance(unit, str):
        raise InputError(f"{name} must be a positive temperature in Kelvin, e.g., 300 or [300, 'K']. "
                         f"Got: {temperature}")
    if value <= 0:
        raise InputError(f'{name} must be positive. Got: {value}')
    if unit.upper() != 'K':
        raise InputError(f"{name} must be given in Kelvin ('K'). Got unit: '{unit}'")
    return value, 'K'


def calculate_arrhenius_rate_coefficient(A: int | float | Sequence[float] | np.ndarray,
                                         n: int | float | Sequence[float] | np.ndarray,
                                         Ea: int | float | Sequence[float] | np.ndarray,
                                         T: int | float | Sequence[float] | np.ndarray,
                                         Ea_units: str = 'kJ/mol',
                                         ) -> np.ndarray:
    """
    Calculate the Arrhenius rate coefficient k(T) = A * T^n * exp(-Ea/(R T)).

    Supports scalar or array inputs for A, n, Ea, and T (returns a numpy array).
    rate is returned in the same units as A.

    Args:
        A: Pre-exponential factor (float or array-like).
        n: Temperature exponent (float or array-like).
        Ea: Activation energy (float or array-like).
        T: Temperature in K (float or array-like). Must be > 0.
        Ea_units: Units of Ea; must be a key in EA_UNIT_CONVERSION.

    Returns:
        np.ndarray: k(T) with same shape as the broadcast result of A, n, Ea, T.
    """
    if not isinstance(n, (list, tuple, np.ndarray)) or len(n) == 1:
        if isinstance(A, (list, tuple, np.ndarray)) and len(A) == 2:
            A = A[0]
        if isinstance(Ea, (list, tuple, np.ndarray)) and len(Ea) == 2:
            Ea = Ea[0]
    if Ea_units not in EA_UNIT_CONVERSION:
        raise ValueError(f"Unsupported Ea units: {Ea_units!r}. Must be within: {EA_UNIT_CONVERSION}.")
    A_arr  = np.asarray(A, dtype=float)
    n_arr  = np.asarray(n, dtype=float)
    Ea_arr = np.asarray(Ea, dtype=float) * EA_UNIT_CONVERSION[Ea_units]
    T_arr  = np.asarray(T, dtype=float)
    if np.any(T_arr <= 0):
        raise ValueError("All temperature values must be positive")
    exp_arg = -Ea_arr / (R * T_arr)
    return A_arr * np.power(T_arr, n_arr) * np.exp(exp_arg)
