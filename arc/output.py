"""
Module for writing the consolidated output.yml at the end of an ARC run.

output.yml supersedes output/status.yml and <project>.info: it consolidates
all result data into a single file with run-relative paths so downstream
consumers (TCKDB, analysis scripts) need only one file.

Written atomically at the very end of a run. If the run is interrupted, the
file will not exist rather than be partially written.
"""

import datetime
import math
import os
import re
import tempfile
from typing import Any, Callable, NamedTuple
import uuid

import yaml

from arc.checks.common import get_ts_validation_caution
from arc.common import (
    ARC_PATH,
    NUMBER_BY_SYMBOL,
    VERSION,
    get_git_commit,
    get_logger,
    is_str_int,
    read_yaml_file,
    save_yaml_file,
)
from arc.constants import E_h_kJmol
from arc.exceptions import InputError
from arc.imports import settings
from arc.job.adapters.common import open_shell_character_source, TS_ADAPTERS_SOURCES
from arc.job.env_run import rmg_env_command
from arc.job.local import execute_command
from arc.level import get_freq_scale_factor_key
from arc.parser.adapters.gaussian import parse_gaussian_constraints
from arc.parser.adapters.orca import parse_orca_constraints
from arc.parser.parser import (
    determine_ess,
    parse_1d_scan_energies,
    parse_e_elect,
    parse_ess_version,
    parse_opt_steps,
    parse_s_squared,
    parse_wavefunction_stability,
    parse_zpe_correction,
    s_squared_expected_from_multiplicity,
    parse_1d_scan_full_result,
    parse_geometry,
    parse_scan_args,
)
from arc.species.converter import xyz_to_str
from arc.species.vectors import calculate_dihedral_angle
from arc.statmech.arkane import (
    AEC_SECTION_START, AEC_SECTION_END,
    MBAC_SECTION_START, MBAC_SECTION_END,
    PBAC_SECTION_START, PBAC_SECTION_END,
    count_harmonic_fallback_torsions, find_best_across_files, get_harmonic_fallback_torsions,
    get_aec_method_mismatch, get_qm_corrections_files, normalize_statmech_failure, STATMECH_FAILURE_KEY,
)
from arc.parser_evidence import (
    EVIDENCE_FILENAME,
    EVIDENCE_SCHEMA_NAME,
    EVIDENCE_SCHEMA_VERSION,
    OUTPUT_SCHEMA_VERSION,
    build_parser_evidence,
    fsync_directory,
    write_parser_evidence_atomic,
)


logger = get_logger()

HESSIAN_METHOD_ANALYTIC = 'analytic'
HESSIAN_METHOD_FD_GRADIENT = 'finite_difference_gradient'
HESSIAN_METHOD_FD_ENERGY = 'finite_difference_energy'

GAUSSIAN_ANALYTIC_METHODS = frozenset({'hf', 'mp2', 'cis', 'casscf'})
GAUSSIAN_FD_GRADIENT_METHODS = frozenset({'mp3', 'mp4(sdq)', 'mp4sdq', 'mp4(dq)', 'mp4dq',
                                          'qcisd', 'ccsd', 'ccd', 'cid', 'cisd', 'bd'})
GAUSSIAN_FD_ENERGY_METHODS = frozenset({'mp4', 'mp4(sdtq)', 'mp4sdtq', 'mp5',
                                        'ccsd(t)', 'ccsd-t', 'qcisd(t)', 'qcisd(tq)',
                                        'bd(t)', 'bd(tq)'})
GAUSSIAN_RO_FD_ENERGY_METHODS = frozenset({'mp2', 'mp3', 'mp4', 'mp4(sdq)', 'mp4sdq',
                                           'mp4(sdtq)', 'mp4sdtq',
                                           'ccd', 'ccsd', 'ccsd(t)', 'ccsd-t'})
GAUSSIAN_NO_ANALYTIC_HESSIAN_DFT_MARKERS = ('dsd', 'pwpb95', 'qidh', 'pbe0dh', 'pbe0-dh',
                                            'b2gpplyp', 'wb97x-2')
GAUSSIAN_CORRELATED_METHOD_REGEX = re.compile(r'^(?:ro|r|u)?(?:mp[3-9]|cc|qci|ci|bd|cas|hf)(?:\b|[a-z]*\()')
GAUSSIAN_FREQ_KEYWORD_REGEX = re.compile(
    r'\bfreq(?:uency)?(?![a-z])(?:\s*=?\s*\(([^)]*)\)|\s*=\s*([^\s,]+))?',
    re.IGNORECASE)

ORCA_ANALYTIC_HESSIAN_HF_METHODS = frozenset({'hf', 'rhf', 'uhf', 'rohf'})
ORCA_DOUBLE_HYBRID_MARKERS = ('2plyp', 'dsd', 'pwpb95', 'qidh', 'pbe0dh', 'pbe0-dh', 'wb97x-2')
ORCA_NO_ANALYTIC_HESSIAN_MARKERS = ('ri-jk', 'rijk')
ORCA_ANALYTIC_HESSIAN_MARKER = 'ORCA SCF HESSIAN'
ORCA_INPUT_ECHO_END_MARKER = '****END OF INPUT****'
ORCA_ROUTE_SCAN_LINE_LIMIT = 5000
ORCA_HESSIAN_MARKER_SCAN_LINE_LIMIT = 50000
ORCA_FREQ_KEYWORD_REGEX = re.compile(r'(?<![a-z])freq(?![a-z])')

ARKANE_STATMECH_SUBDIRS = ('thermo', 'kinetics')
ARKANE_LOG_FILENAMES = ('arkane.log', 'stdout.log')
ARKANE_BANNER_SCAN_LINE_LIMIT = 40
ARKANE_VERSION_BANNER_REGEX = re.compile(r'^#\s+Version:(.*)$')
ARKANE_GIT_HEAD_MARKER = 'The current git HEAD for RMG-Py is:'
ARKANE_GIT_HASH_REGEX = re.compile(r'^[0-9a-f]{7,40}$')
RMG_PY_VERSION_REGEX = re.compile(r'''^__version__\s*=\s*(['"])([^'"]+)\1''', re.MULTILINE)


def write_output_yml(
    project: str,
    project_directory: str,
    species_dict: dict,
    reactions: list,
    output_dict: dict,
    opt_level=None,
    freq_level=None,
    sp_level=None,
    neb_level=None,
    composite_method=None,
    freq_scale_factor: float | None = None,
    freq_scale_factor_user_provided: bool = False,
    bac_type: str | None = None,
    compute_thermo: bool = True,
    arkane_level_of_theory=None,
    irc_requested: bool = True,
    t0: float | None = None,
    ts_adapters: list[str] | None = None,
    ts_adapters_source: str | None = None,
    get_job_level: Callable | None = None,
    rmg_database_folder_check: str = 'not known',
) -> None:
    """
    Write the consolidated output.yml to <project_directory>/output/output.yml.

    Non-converged species appear with ``converged: false`` and null result fields.
    Monoatomic species have null for all freq/statmech fields (not absent).

    Args:
        project (str): ARC project name.
        project_directory (str): Root directory of this ARC project.
        species_dict (dict): {label: ARCSpecies} for all species and TSs.
        reactions (list): list of ARCReaction objects.
        output_dict (dict): {label: {convergence, paths, job_types, ...}}.
        opt_level (Level, optional): Level of theory for geometry optimization.
        freq_level (Level, optional): Level of theory for frequency calculations.
        sp_level (Level, optional): Level of theory for single-point energies.
        neb_level (Level, optional): Level of theory for NEB TS search (from orca_neb_settings).
        composite_method (Level, optional): Composite method (e.g., CBS-QB3, G4).
        freq_scale_factor (float, optional): The harmonic frequencies scaling factor used.
        freq_scale_factor_user_provided (bool): Whether the user explicitly set the scale factor.
        bac_type (str, optional): The BAC type ('p', 'm', or None) the run requested.
        compute_thermo (bool): Whether the run computes thermo, which is the only
            Arkane run that applies a bond additivity correction.
        arkane_level_of_theory (Level, optional): The composite LOT Arkane uses for energy corrections.
            Recorded only when it differs from sp_level.
        irc_requested (bool): Whether IRC jobs were requested for this run.
        t0 (float, optional): The epoch timestamp when the ARC run started.
        ts_adapters (list, optional): The TS adapters the run used. Not recorded when ``None``.
        ts_adapters_source (str, optional): Where ``ts_adapters`` came from: 'repo default',
            '~/.arc/settings.py', or 'input file'. Without a known source ``ts_adapters`` is not recorded.
        get_job_level (Callable, optional): ``Scheduler.get_job_level()``, for the adaptive level of a species.
        rmg_database_folder_check (str, optional): What ``check_rmg_database_folder()`` returned.
    """
    doc: dict[str, Any] = {}

    # ---- header ----------------------------------------------------------------
    doc['schema_version'] = OUTPUT_SCHEMA_VERSION
    arc_git, _ = get_git_commit(ARC_PATH)
    doc['project'] = project
    doc['arc_version'] = VERSION
    doc['arc_git_commit'] = arc_git or None
    arkane_version, arkane_git_commit = _get_arkane_provenance(project_directory, t0)
    doc['arkane_version'] = arkane_version
    doc['arkane_git_commit'] = arkane_git_commit
    doc['rmg_database_folder_check'] = rmg_database_folder_check
    doc['datetime_started'] = (
        datetime.datetime.fromtimestamp(t0).strftime('%Y-%m-%d %H:%M') if t0 is not None else None
    )
    doc['datetime_completed'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')

    # ---- levels of theory -------------------------------------------------------
    doc['composite_method'] = _level_to_dict(composite_method)
    doc['opt_level'] = _level_to_dict(opt_level)
    doc['freq_level'] = _level_to_dict(freq_level)
    doc['sp_level'] = _level_to_dict(sp_level)
    if neb_level is not None:
        doc['neb_level'] = _level_to_dict(neb_level)
    if ts_adapters is not None:
        if ts_adapters_source in TS_ADAPTERS_SOURCES:
            doc['ts_adapters'] = {'adapters': list(ts_adapters), 'source': ts_adapters_source}
        else:
            logger.warning(f'Not recording ts_adapters in output.yml: ts_adapters_source must be one of '
                           f'{TS_ADAPTERS_SOURCES}, got {ts_adapters_source!r}.')
    doc['arkane_level_of_theory'] = _level_to_dict(arkane_level_of_theory)
    doc['freq_scale_factor'] = freq_scale_factor
    freq_scale_factor_key, freq_scale_factor_source = (
        (None, None) if freq_scale_factor_user_provided
        else _resolve_freq_scale_factor_entry(freq_level)
    )
    doc['freq_scale_factor_key'] = freq_scale_factor_key
    doc['freq_scale_factor_source'] = freq_scale_factor_source
    doc['bac_type'] = bac_type
    corrections = _get_energy_corrections(arkane_level_of_theory, bac_type)
    doc['atom_energy_corrections'] = corrections.aec
    doc['bond_additivity_corrections'] = corrections.bac

    # ---- per-job software (used for input-deck filename lookup) ----------------
    # freq/sp fall back to opt's software because the runtime falls back
    # to opt_level when freq_level/sp_level aren't explicitly set, and
    # the same level → same software → same deck filename.
    opt_software = getattr(opt_level, 'software', None)
    software_by_job = {
        'opt': opt_software,
        'freq': getattr(freq_level, 'software', None) or opt_software,
        'sp': getattr(sp_level, 'software', None) or opt_software,
    }

    # ---- species and TSs --------------------------------------------------------
    point_groups = _compute_point_groups(species_dict, project_directory)
    corrected_by_arkane = {label: spc for label, spc in species_dict.items()
                           if output_dict.get(label, {}).get('convergence') and not spc.yml_path}
    species_corrections = _compute_species_corrections(
        corrected_by_arkane, corrections.aec_key, bac_type if compute_thermo else None, project_directory,
    )
    doc['species'] = []
    doc['transition_states'] = []
    for spc in species_dict.values():
        d = _spc_to_dict(spc, output_dict, project_directory, point_groups,
                         irc_requested=irc_requested, software_by_job=software_by_job,
                         freq_level=freq_level or opt_level)
        d['aec_method_mismatch'] = get_aec_method_mismatch(
            composite_method, sp_level, arkane_level_of_theory, spc, get_job_level) if d.get('converged') else None
        spc_bac_type = bac_type if _bac_is_applied_to(spc, compute_thermo) else None
        applied, no_e0_reason = [], None
        if spc.e0 is None:
            mark = d.get('statmech_failure')
            cause = f"the Arkane {mark['step']} step gave no E0" if mark else 'no Arkane step gave an E0'
            no_e0_reason = f'not applied: {cause} for this record'
        else:
            applied = _build_energy_corrections_for_species(
                spc.label, species_corrections, arkane_level_of_theory, spc_bac_type,
                aec_table=corrections.aec, bac_table=corrections.bac,
                aec_key=corrections.aec_key, bac_key=corrections.bac_key,
            )
        d['energy_corrections'] = applied
        failures = _build_energy_correction_failures(spc.label, species_corrections, applied, spc_bac_type,
                                                     no_e0_reason=no_e0_reason)
        if failures:
            d['energy_correction_failures'] = failures
            for failure in failures:
                logger.warning(f"output.yml has no {failure['correction_type']} correction for "
                               f"{spc.label} ({failure['scope']} failure): {failure['error']}")
        if spc.is_ts:
            doc['transition_states'].append(d)
        else:
            doc['species'].append(d)

    # ---- reactions --------------------------------------------------------------
    doc['reactions'] = [_rxn_to_dict(rxn, irc_requested=irc_requested, output_dict=output_dict)
                        for rxn in reactions]

    # ---- atomic write -----------------------------------------------------------
    out_dir = os.path.join(project_directory, 'output')
    os.makedirs(out_dir, exist_ok=True)
    document_id = uuid.uuid4().hex
    try:
        evidence_doc = build_parser_evidence(
            output_doc=doc,
            project_directory=project_directory,
            document_id=document_id,
        )
        evidence_path = write_parser_evidence_atomic(
            evidence_doc=evidence_doc,
            output_directory=out_dir,
        )
        doc['parser_evidence'] = {
            'path': EVIDENCE_FILENAME,
            'schema_name': EVIDENCE_SCHEMA_NAME,
            'schema_version': EVIDENCE_SCHEMA_VERSION,
            'document_id': document_id,
        }
        evidence_counts = _evidence_status_counts(evidence_doc)
        logger.info(
            'Wrote parser evidence to %s '
            '(freq_hessian: available=%d unavailable=%d; '
            'irc: available=%d unavailable=%d; '
            'gsm: available=%d unavailable=%d)',
            evidence_path,
            evidence_counts['freq_hessian']['available'],
            evidence_counts['freq_hessian']['unavailable'],
            evidence_counts['irc']['available'],
            evidence_counts['irc']['unavailable'],
            evidence_counts['gsm']['available'],
            evidence_counts['gsm']['unavailable'],
        )
    except Exception as exc:
        logger.warning('Could not build/write optional parser evidence: %s', exc)
        _discard_stale_evidence(out_dir)
    out_path = os.path.join(out_dir, 'output.yml')
    fd, tmp_path = tempfile.mkstemp(dir=out_dir, suffix='.output.yml.tmp')
    try:
        os.close(fd)
        save_yaml_file(path=tmp_path, content=doc)
        with open(tmp_path, 'rb') as handle:
            os.fsync(handle.fileno())
        os.replace(tmp_path, out_path)
        fsync_directory(out_dir)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            logger.debug(f'Failed to remove temporary output file {tmp_path}', exc_info=True)
        raise
    logger.info(f'Wrote consolidated results to {out_path}')

# ── helpers ──────────────────────────────────────────────────────────────────


def _discard_stale_evidence(output_directory: str) -> None:
    """Remove a ``parser_evidence.json`` left behind by an earlier run.

    The sidecar is only trustworthy alongside the ``output.yml`` that names its
    ``document_id``; that pairing is how a consumer detects a stale or
    interrupted write. When this run could not produce evidence, the document
    omits the descriptor, so a sidecar surviving from a previous run would sit
    beside the new ``output.yml`` with nothing to compare it against and would
    read as current. Deleting it is what keeps "no descriptor" and "no sidecar"
    the same statement.

    Args:
        output_directory (str): The project's ``output`` directory.
    """
    stale_path = os.path.join(output_directory, EVIDENCE_FILENAME)
    if not os.path.isfile(stale_path):
        return
    try:
        os.unlink(stale_path)
        fsync_directory(output_directory)
    except OSError:
        logger.error(
            'Could not remove the stale parser evidence sidecar %s. It belongs to an earlier '
            'run and does not match the output.yml just written; delete it before consuming '
            'either file.', stale_path, exc_info=True,
        )
    else:
        logger.info('Removed the previous run\'s parser evidence sidecar %s.', stale_path)


def _evidence_status_counts(evidence_doc: dict) -> dict[str, dict[str, int]]:
    """Count available and unavailable envelopes separately by evidence kind."""
    counts = {
        evidence_kind: {'available': 0, 'unavailable': 0}
        for evidence_kind in ('freq_hessian', 'irc', 'gsm')
    }
    for record in evidence_doc.get('records') or []:
        if not isinstance(record, dict):
            continue
        for evidence_kind in ('freq_hessian', 'irc', 'gsm'):
            envelope = record.get(evidence_kind)
            if not isinstance(envelope, dict):
                continue
            status = envelope.get('status')
            if status in counts[evidence_kind]:
                counts[evidence_kind][status] += 1
    return counts


class ArkaneProvenance(NamedTuple):
    """The version and git HEAD commit hash of one Arkane (RMG-Py) install.

    Both fields are read from the same install, so they never describe different
    software. Either is ``None`` when that install does not expose it.
    """
    version: str | None
    git_commit: str | None


def _get_arkane_provenance(project_directory: str | None, t0: float | None = None) -> ArkaneProvenance:
    """Return the version and git HEAD commit of the Arkane (RMG-Py) that ARC invoked.

    Read from the header Arkane prints at the top of its own log under
    ``<project_directory>/calcs/statmech/<subdir>/``, skipping a log last modified
    before ``t0``. When no such log yields a version, both fields come instead from
    ``RMG_PATH``: ``__version__`` in ``rmgpy/version.py`` and that repository's HEAD.

    Arkane prints its header when it starts, so a run that started and then failed is
    reported here the same as one that completed.
    """
    if isinstance(project_directory, str):
        for subdir in ARKANE_STATMECH_SUBDIRS:
            for file_name in ARKANE_LOG_FILENAMES:
                provenance = _parse_arkane_log_provenance(
                    os.path.join(project_directory, 'calcs', 'statmech', subdir, file_name), t0)
                if provenance.version is not None:
                    return provenance
    rmg_path = settings.get('RMG_PATH')
    return ArkaneProvenance(_parse_rmg_py_version(rmg_path), _get_rmg_py_git_commit(rmg_path))


def _parse_arkane_log_provenance(log_path: str, t0: float | None = None) -> ArkaneProvenance:
    """Return the version and RMG-Py HEAD commit Arkane's header reports in ``log_path``.

    Only the first ``ARKANE_BANNER_SCAN_LINE_LIMIT`` lines are read. Both fields are
    ``None`` when the file is absent, unreadable, last modified before ``t0``, or
    carries no header; the commit alone is ``None`` when Arkane found no git repository
    and printed none. When the scanned lines hold more than one header, both fields come
    from the first one, so an appended log never pairs one run's version with another
    run's commit.
    """
    version, git_commit = None, None
    try:
        if not os.path.isfile(log_path) or (t0 is not None and os.path.getmtime(log_path) < t0):
            return ArkaneProvenance(None, None)
        with open(log_path, 'r', errors='ignore') as f:
            hash_line_follows = False
            for line_number, line in enumerate(f):
                if line_number >= ARKANE_BANNER_SCAN_LINE_LIMIT:
                    break
                if hash_line_follows:
                    candidate = line.strip()
                    if git_commit is None and ARKANE_GIT_HASH_REGEX.match(candidate) is not None:
                        git_commit = candidate
                    hash_line_follows = False
                    continue
                if line.startswith(ARKANE_GIT_HEAD_MARKER):
                    hash_line_follows = True
                    continue
                if version is None:
                    match = ARKANE_VERSION_BANNER_REGEX.match(line)
                    if match is not None:
                        version = match.group(1).rstrip().rstrip('#').strip() or None
    except OSError as exc:
        logger.debug("Could not read the Arkane log '%s': %s", log_path, exc)
        return ArkaneProvenance(None, None)
    return ArkaneProvenance(version, git_commit)


def _get_rmg_py_git_commit(rmg_path: str | None) -> str | None:
    """Return the HEAD commit hash of the RMG-Py repository at ``rmg_path``, or None.

    ``None`` when ``rmg_path`` is unset or is not a path to a directory, when that
    directory holds no git repository, and when git's output cannot be read as a hash
    and a date. A ``rmg_path`` that is set but does not name a directory is logged as a
    warning.
    """
    if not rmg_path:
        return None
    if not isinstance(rmg_path, str) or not os.path.isdir(rmg_path):
        logger.warning("RMG_PATH is set to '%s', which is not a directory. The RMG-Py git commit "
                       "cannot be recorded in output.yml.", rmg_path)
        return None
    try:
        head, _ = get_git_commit(rmg_path)
    except ValueError:
        logger.debug("Could not read a git HEAD commit hash for the RMG-Py repository at '%s'",
                     rmg_path, exc_info=True)
        return None
    return head or None


def _parse_rmg_py_version(rmg_path: str | None) -> str | None:
    """Return ``__version__`` from ``rmgpy/version.py`` under ``rmg_path``, or None.

    ``None`` when ``rmg_path`` is unset or is not a path string, and when the version
    file is absent, unreadable, or holds no quoted ``__version__`` assignment.
    """
    if not rmg_path or not isinstance(rmg_path, str):
        return None
    version_path = os.path.join(rmg_path, 'rmgpy', 'version.py')
    if not os.path.isfile(version_path):
        return None
    try:
        with open(version_path, 'r', errors='ignore') as f:
            content = f.read()
    except OSError as exc:
        logger.debug("Could not read the RMG-Py version file '%s': %s", version_path, exc)
        return None
    match = RMG_PY_VERSION_REGEX.search(content)
    return match.group(2) if match is not None else None


def _level_to_dict(level) -> dict | None:
    """Convert a Level object to a dict with all non-None fields, or None.

    ``solvation_scheme_level`` is converted recursively, so the returned dict holds
    only plain types that ``yaml.safe_load`` accepts.
    """
    if level is None:
        return None
    if hasattr(level, 'as_dict'):
        d = level.as_dict()
        d.pop('repr', None)
        d.pop('compatible_ess', None)
        if d.get('solvation_scheme_level') is not None:
            d['solvation_scheme_level'] = _level_to_dict(d['solvation_scheme_level'])
        return d
    return {
        'method': getattr(level, 'method', None),
        'basis': getattr(level, 'basis', None),
        'software': getattr(level, 'software', None),
    }


def _resolve_freq_scale_factor_entry(freq_level) -> tuple[str | None, str | None]:
    """
    Return the ``data/freq_scale_factors.yml`` entry key matched for ``freq_level``
    and the literature source that entry points at.

    The key is the ``freq_scale_factors`` mapping key the level resolved to. The
    source is that entry's ``source`` index resolved against the file's top-level
    ``sources`` mapping.

    Both are ``None`` when ``freq_level`` is ``None``, when the file cannot be read
    or parsed, and when the level has no entry in the file. The key is returned with
    a ``None`` source when the entry carries no ``source`` index or the index is not
    listed in ``sources``.
    """
    if freq_level is None:
        return None, None
    yml_path = os.path.join(ARC_PATH, 'data', 'freq_scale_factors.yml')
    try:
        data = read_yaml_file(yml_path)
    except (InputError, OSError, yaml.YAMLError):
        logger.debug(f'Failed to read the frequency scale factor database {yml_path!r}', exc_info=True)
        return None, None
    if not isinstance(data, dict):
        return None, None

    factors = data.get('freq_scale_factors')
    if not isinstance(factors, dict):
        return None, None
    level_key = get_freq_scale_factor_key(freq_level)
    entry = factors.get(level_key)
    if not isinstance(entry, dict):
        return None, None

    source_key = entry.get('source')
    sources = data.get('sources')
    if source_key is None or not isinstance(sources, dict):
        return level_key, None
    return level_key, sources.get(source_key)


def _make_rel_path(path: str | None, project_directory: str) -> str | None:
    """Convert a path to one relative to ``project_directory``, or ``None``.

    Returns ``None`` for an empty path and for any path that does not lie
    inside ``project_directory``. An export is meant to be shared, and a file
    outside the project directory is not part of it: no relative path to it can
    be resolved on the reader's machine, and the ``../../..`` walk-up that
    ``os.path.relpath`` would produce describes the writer's own filesystem
    layout, home-directory name included. ``None`` is the contract's existing
    way of saying a log is unavailable.
    """
    if not path:
        return None
    try:
        relative = os.path.relpath(path, project_directory)
    except ValueError:
        logger.debug(f'Cannot relate {path!r} to the project directory {project_directory!r}.')
        return None
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        logger.debug(f'Omitting {path!r} from the export: it lies outside the project '
                     f'directory {project_directory!r}.')
        return None
    return relative


# TS-guess method strings → output.yml log-field name. Mirror of
# scheduler._TS_GUESS_METHOD_TO_PATHS_KEY but in this module's
# vocabulary (record-field names rather than ``paths`` slots). Kept
# local to avoid an output→scheduler import dependency.
_TS_GUESS_METHOD_TO_LOG_FIELD: dict[str, str] = {
    'orca_neb': 'neb_log',
    'xtb_gsm': 'gsm_log',
    'xtb-gsm': 'gsm_log',
}


def _ts_guess_log_field_for_method(method: object) -> str | None:
    """Return the output-record log-field name (``neb_log`` / ``gsm_log``)
    corresponding to a TSGuess method string, or ``None`` for
    geometry-only / unknown methods.

    Case- and whitespace-insensitive. Mirror of
    ``scheduler._ts_guess_paths_key`` so the output writer can apply a
    method-aware fallback when the scheduler's ``paths`` slot wasn't
    populated (e.g. restart-restored runs that bypass the TS-selection
    write sites).
    """
    if not isinstance(method, str):
        return None
    return _TS_GUESS_METHOD_TO_LOG_FIELD.get(method.strip().lower())


def _parse_zpe(freq_path: str | None, project_directory: str) -> float | None:
    """
    Parse ZPE in Hartree from the freq log file.

    Uses the ESS adapter's ``parse_zpe_correction``, which reads the
    ``Zero-point correction=`` line (Gaussian) or equivalent.  The adapter
    returns kJ/mol; we convert back to Hartree.
    """
    if not freq_path:
        return None
    if not os.path.isabs(freq_path):
        freq_path = os.path.join(project_directory, freq_path)
    if not os.path.isfile(freq_path):
        return None
    try:
        zpe_kj = parse_zpe_correction(freq_path)
        return zpe_kj / E_h_kJmol if zpe_kj is not None else None
    except Exception:
        return None


def _parse_wavefunction_stability(stability_path: str | None, project_directory: str) -> dict | None:
    """
    Parse the wavefunction stability verdict from a stability analysis log.

    Returns ``None`` when no stability analysis was run, when its log is missing,
    or when the log holds no verdict. Otherwise returns the parsed verdict with the
    log's run-relative path added under ``'log'``.

    ``'log'`` names the analysis log, and every other key of an ESS that follows an
    instability rather than only reporting it describes one of TWO wavefunctions:
    ``verdict``, ``lowest_eigenvalue``, ``negative_eigenvectors`` and ``restricted``
    belong to the wavefunction under TEST, while the energies and spin expectation values
    that log also holds belong to the FOLLOWED solution the ESS relaxed into, which is a
    different wavefunction. A consumer reading a quantity out of that log rather than out
    of this block is reading the followed solution.

    Returns: dict | None
        ``{'verdict': 'stable' | 'internal_instability' | 'external_instability'
                      | 'unattributed_instability' | 'unknown',
           'internal_instability': bool | None, 'external_instability': bool | None,
           'relaxations': list[str], 'negative_eigenvectors': list[dict],
           'lowest_eigenvalue': float | None, 'restricted': bool | None,
           'invalidates_analytic_freq': bool | None, 'log': str}``, plus the keys an
        individual ESS reader adds. The ORCA reader adds ``'n_analyses'`` (int), the number
        of analyses the log holds, ``'followed_to_stable'`` (bool), whether the last of
        several ended stable, and ``'s_squared_after_follow'`` (float | None), the spin
        expectation value of the followed solution, from which the sector of a restricted
        reference's instability is measured.
        ``'unknown'`` means an analysis ran but its verdict could not be read, and is
        never to be treated as ``'stable'``. ``'unattributed_instability'`` means the
        wavefunction is unstable but the ESS did not report which sector the instability
        lies in, and is likewise never to be treated as ``'stable'``.
    """
    if not stability_path:
        return None
    path = stability_path if os.path.isabs(stability_path) else os.path.join(project_directory, stability_path)
    if not os.path.isfile(path):
        return None
    try:
        result = parse_wavefunction_stability(path)
    except Exception:
        logger.debug(f'Failed to parse a wavefunction stability verdict from {path!r}', exc_info=True)
        return None
    if not result:
        return None
    result = dict(result)
    result['log'] = _make_rel_path(path, project_directory)
    return result


def _scf_reference_block(spc, stability: dict | None, project_directory: str) -> dict:
    """
    Report which source decided a species' open-shell character and which SCF references its jobs used.

    ``source`` is ``'declared'`` when the user gave a ``number_of_radicals``, which always wins
    and is reported even where it contradicts the measured verdict; ``'derived'`` when the user
    gave nothing and a measured wavefunction-stability verdict made the species unrestricted;
    and ``None`` when the spin multiplicity alone decided. ``verdict`` and ``verdict_restricted``
    carry the measured picture whether or not it was the deciding one, and ``log`` names the
    stability analysis they were read from, following ``_parse_wavefunction_stability``.

    The analysis is run for a transition state and for any other species whose optimization ran
    restricted, but only a transition state's verdict is acted on. So a species carrying an
    external instability under a ``source`` of ``None`` is one whose restricted energy sits above
    a lower symmetry-broken solution that ARC measured and left alone, which the entry's ``is_ts``
    separates from a transition state whose identical verdict reads ``'derived'`` and did decide.

    ``sp_reference`` and ``freq_reference`` are the references those two jobs declared in the
    inputs they actually ran, and ``reference_mismatch`` is ``True`` when they differ, which
    means the species' E0 sums an electronic energy and a ZPE taken from two different surfaces.
    It is ``None``, not ``False``, whenever either reference is unknown: an sp job that was never
    submitted because the sp level equals the opt level, or a job carrying no memo, leaves nothing
    to compare, and reporting that as ``False`` would be indistinguishable from two references
    checked and found to agree.

    ``source`` is ``None`` where a declared ``number_of_radicals`` of zero or one blocked a measured
    verdict without itself attributing open-shell character. ``declared_number_of_radicals`` still
    carries the declaration, so the pair says what happened.

    ``measured_on_ts_guess`` is set only on a verdict carried over from an abandoned TS guess,
    and names the guess it was measured on; the guess reported elsewhere in the entry is a
    different one. A TS switch resets the stability path, so ``log`` falls back to the path the
    species' own verdict was read from: a ``source`` of ``'derived'`` names the analysis that
    decided it whether or not that analysis is still the surviving geometry's.

    ``verdict`` falls back to the stability log when the species carries none, as a restart
    written before the species held one does, while ``source`` never does: the reference
    decision reads the species and only the species, so a verdict that reached the log but not
    the species decided nothing and is reported without being credited with the decision.

    The block is emitted whether or not the species converged, like the ``wavefunction_stability``
    entry it explains and unlike the parsed results around it. It records a decision ARC made
    rather than a quantity a job produced, and a species that adopted a verdict and then failed to
    converge is exactly the case where knowing ARC changed its reference explains the failure.

    Args:
        spc (ARCSpecies): The species the block describes.
        stability (dict, optional): The parsed wavefunction stability verdict, where one was parsed.
        project_directory (str): The project directory, which the reported log path is relative to.

    Returns: dict
        A flat mapping of scalars; keys are always present, with ``None`` where unknown.
    """
    verdict = getattr(spc, 'derived_stability_verdict', None)
    if not isinstance(verdict, dict):
        verdict = stability if isinstance(stability, dict) else None
    log = stability.get('log') if isinstance(stability, dict) else None
    if log is None and verdict is not None:
        log = _make_rel_path(verdict.get('log'), project_directory)
    references = getattr(spc, 'scf_references', None)
    references = references if isinstance(references, dict) else dict()
    sp_reference, freq_reference = references.get('sp'), references.get('freq')
    return {'source': open_shell_character_source(spc),
            'declared_number_of_radicals': getattr(spc, 'number_of_radicals', None),
            'verdict': verdict.get('verdict') if verdict else None,
            'verdict_restricted': verdict.get('restricted') if verdict else None,
            'measured_on_ts_guess': verdict.get('measured_on_ts_guess') if verdict else None,
            'sp_reference': sp_reference,
            'freq_reference': freq_reference,
            'reference_mismatch': sp_reference != freq_reference
                                  if sp_reference is not None and freq_reference is not None else None,
            'log': log,
            }


def _parse_spin_diagnostic(sp_path: str | None,
                           freq_path: str | None,
                           opt_path: str | None,
                           multiplicity: int | None,
                           project_directory: str,
                           ) -> dict | None:
    """
    Parse the S**2 spin-contamination diagnostic for a species' single-point calc.

    The diagnostic is a property of the (unrestricted) wavefunction, so it is
    parsed from the sp job's log; when the sp energy reused the optimization
    output the sp log may be absent, so the first of the sp, freq and opt/geo
    logs that exists is the one read. A log that exists but yields no
    ``<S**2>`` ends the search: an ESS with no ``<S**2>`` reader, or a
    restricted reference, means this calc has no diagnostic, and reading a
    different job's wavefunction in its place would attribute another level of
    theory's value to the sp calc. The log actually read is recorded under
    ``'log'`` so the value can be traced to it.

    Restricted / closed-shell logs print no ``<S**2>`` and this returns ``None``
    for them, so the caller omits the block rather than emitting an all-null one.

    ``s_squared_expected`` is recomputed from ARC's own ``multiplicity`` when
    available, falling back to the value the ESS log reported.

    Returns: dict | None
        ``{'s_squared': float, 's_squared_expected': float | None (omitted if
        None), 's_squared_annihilated': float | None (omitted if None),
        'log': str}`` or ``None`` when no ``<S**2>`` could be parsed.
    """
    parsed, source_path = None, None
    for candidate in (sp_path, freq_path, opt_path):
        if not candidate:
            continue
        path = candidate if os.path.isabs(candidate) else os.path.join(project_directory, candidate)
        if not os.path.isfile(path):
            continue
        source_path = path
        try:
            parsed = parse_s_squared(path)
        except Exception:
            logger.debug(f'Failed to parse an S**2 spin diagnostic from {path!r}', exc_info=True)
            parsed = None
        break
    if parsed is None or parsed.get('s_squared') is None:
        return None
    result: dict = {'s_squared': float(parsed['s_squared'])}
    expected = s_squared_expected_from_multiplicity(multiplicity)
    if expected is None:
        expected = parsed.get('s_squared_expected')
    if expected is not None:
        result['s_squared_expected'] = float(expected)
    annihilated = parsed.get('s_squared_annihilated')
    if annihilated is not None:
        result['s_squared_annihilated'] = float(annihilated)
    result['log'] = _make_rel_path(source_path, project_directory)
    return result


def _parse_opt_log(geo_path: str | None, project_directory: str) -> tuple:
    """
    Parse n_steps, final electronic energy, and final geometry from an opt log.

    Returns a 3-tuple ``(n_steps, final_energy_hartree, final_xyz_str)``;
    any element may be ``None`` if that piece couldn't be extracted (the
    others are still attempted independently). ``final_xyz_str`` is in
    the same atom-only format as ``xyz_to_str`` produces — symbol +
    coords, one atom per line, no count header.

    The geometry is parsed via :func:`parse_geometry`, which dispatches
    to per-ESS adapters; logs from any supported ESS work without
    branching here. Used for both fine and coarse opt logs — the coarse
    geometry surfaces as ``coarse_opt_output_xyz`` in output.yml so the
    downstream consumers can reconstruct the ``opt_coarse → opt`` geometry
    lineage.
    """
    if not geo_path:
        return None, None, None
    if not os.path.isabs(geo_path):
        geo_path = os.path.join(project_directory, geo_path)
    if not os.path.isfile(geo_path):
        return None, None, None

    # Each parse is best-effort and independent — if one fails we still
    # surface the others. The final-energy parse historically failed-fast
    # for the whole tuple, but that's not the right shape now that the
    # geometry parse is also in the mix.
    n_steps = None
    e_hartree = None
    final_xyz = None
    try:
        n_steps = parse_opt_steps(geo_path)
    except Exception:
        logger.debug("Could not parse n_steps from %s", geo_path, exc_info=True)
    try:
        e_kj = parse_e_elect(geo_path)
        e_hartree = e_kj / E_h_kJmol if e_kj is not None else None
    except Exception:
        logger.debug("Could not parse final energy from %s", geo_path, exc_info=True)
    try:
        xyz_dict = parse_geometry(geo_path)
        if xyz_dict is not None:
            final_xyz = xyz_to_str(xyz_dict)
    except Exception:
        logger.debug("Could not parse final geometry from %s", geo_path, exc_info=True)
    return n_steps, e_hartree, final_xyz


def _abs_existing_path(path: str | None, project_directory: str) -> str | None:
    """Return the absolute path of a calculation file that exists on disk, else ``None``.

    ``path`` may be absolute (as ``output_dict['paths']`` stores it) or relative to
    ``project_directory`` (as the fields this module emits store it); both forms are
    resolved here.
    """
    if not path:
        return None
    abs_path = path if os.path.isabs(path) else os.path.join(project_directory, path)
    return abs_path if os.path.isfile(abs_path) else None


def _parse_calc_constraints(
    input_rel_path: str | None,
    log_path: str | None,
    software: str | None,
    project_directory: str,
) -> list[dict]:
    """Best-effort parse of held-fixed constraints for one calculation.

    Prefers the ESS input deck (``input_rel_path``) over the log because
    the deck holds the exact ModRedundant / ``%geom Constraints`` block
    ARC emitted; the log echoes it but adds parser surface area. Returns
    an empty list when no deck/log is available, the software is
    unsupported, or the file can't be parsed.

    Never raises: any failure inside the parser is logged as a warning by
    the parser itself, and we shrug it off here so output.yml generation
    stays robust to malformed decks.
    """
    if not software:
        return []
    sw = str(software).lower()

    candidates = [path for path in (_abs_existing_path(input_rel_path, project_directory),
                                    _abs_existing_path(log_path, project_directory))
                  if path is not None]

    if not candidates:
        return []

    try:
        if sw == 'gaussian':
            for path in candidates:
                parsed = parse_gaussian_constraints(path)
                if parsed:
                    return parsed
            return []
        if sw == 'orca':
            for path in candidates:
                parsed = parse_orca_constraints(path)
                if parsed:
                    return parsed
            return []
    except Exception as exc:
        logger.warning("Constraint extraction failed for %s (software=%s): %s",
                       candidates[0], sw, exc)
    return []


def _input_filename_for(software: str | None) -> str | None:
    """Return the ESS-specific input deck filename, or None.

    Pulls from ``settings['input_filenames']`` so the mapping stays
    in one place. Software not in the map (e.g., ``gcn``, ``torchani``,
    ``mockter`` — generally not "real" ESS jobs) returns None and the
    caller emits no input-deck path for that job.
    """
    if not software:
        return None
    name = str(software).lower()
    return (settings.get('input_filenames') or {}).get(name)


def _derive_input_path(
    log_path: str | None,
    software: str | None,
    project_directory: str,
) -> str | None:
    """Return the input deck path (project-relative) for a given job log.

    The input deck is a sibling of the log file, named per
    ``input_filenames[software]``. Existence is checked on disk: if the
    file isn't there (e.g., archived runs that kept the log but discarded
    the deck), this returns None rather than emitting a ghost path.
    """
    if not log_path:
        return None
    fname = _input_filename_for(software)
    if not fname:
        return None
    abs_log = log_path if os.path.isabs(log_path) else os.path.join(project_directory, log_path)
    candidate = os.path.join(os.path.dirname(abs_log), fname)
    if not os.path.isfile(candidate):
        return None
    return _make_rel_path(candidate, project_directory)


def _gaussian_route_text(path: str) -> str | None:
    """Return the Gaussian route section of an input deck or log as a single line.

    The route starts at the first line whose first non-blank character is ``#`` and ends
    at the following blank line (an input deck) or rule of dashes (a log's echoed route).
    A log wraps the route mid-token at a fixed column and indents every echoed line by one
    space; the lines are joined after dropping that single leading space and without
    inserting one, so ``integral=(grid=ultr`` + ``afine, ...`` rejoins as written.

    Returns ``None`` when the file cannot be read or holds no route.
    """
    collected: list[str] = []
    try:
        with open(path, 'r', errors='ignore') as f:
            for line in f:
                stripped = line.strip()
                if not collected:
                    if stripped.startswith('#'):
                        collected.append(line.rstrip('\n'))
                    continue
                if not stripped or set(stripped) == {'-'}:
                    break
                collected.append(line.rstrip('\n'))
    except OSError as exc:
        logger.debug("Could not read a Gaussian route from '%s': %s", path, exc)
        return None
    if not collected:
        return None
    return ''.join(part[1:] if part.startswith(' ') else part for part in collected)


def _gaussian_freq_keyword_options(route: str) -> str | None:
    """Return the lowercase options attached to the route's ``freq`` keyword.

    ``''`` means the route requested a bare ``freq`` with no options, ``None`` means the
    route carries no ``freq`` keyword at all. ``freq=numer``, ``freq=(noraman,numer)``
    and ``freq(numer)`` all yield the text between the delimiters. A letter may not
    follow the keyword, so log prose such as ``Frequencies --`` does not match.
    """
    match = GAUSSIAN_FREQ_KEYWORD_REGEX.search(route)
    if match is None:
        return None
    return (match.group(1) or match.group(2) or '').lower()


def _gaussian_method_hessian_method(method: str, method_type: str | None) -> str | None:
    """Map a Gaussian method name onto how Gaussian builds its Hessian under a bare ``freq``.

    The method name is matched as a whole token, lowercased and stripped, against three
    explicit tables; a leading ``u`` or ``r`` spin prefix is removed when the remainder is
    a listed token, so ``uccsd(t)`` resolves as ``ccsd(t)``. An ``ro`` prefix is handled
    separately: ``rohf`` gets numerical frequencies, RO-MP*/RO-CC are energies-only, and
    every other ``ro`` method (RO-DFT included) is ``None``.

    A spelling that matches ``GAUSSIAN_CORRELATED_METHOD_REGEX`` without matching a table
    entry — ``mp4(full)``, ``mp4sdq(full)``, ``ccsd(full)`` — is ``None``.

    Methods outside the tables and outside that pattern fall through to ``method_type``:
    a ``'dft'`` level carrying none of the ``GAUSSIAN_NO_ANALYTIC_HESSIAN_DFT_MARKERS``
    substrings is analytic. Anything else — composite, semiempirical, force field, an
    unlisted wavefunction method — is ``None``.
    """
    normalized = method.lower().strip()
    if normalized.startswith('ro'):
        base = normalized[2:]
        if base == 'hf':
            return HESSIAN_METHOD_FD_GRADIENT
        if base in GAUSSIAN_RO_FD_ENERGY_METHODS:
            return HESSIAN_METHOD_FD_ENERGY
        return None
    candidates = [normalized]
    for prefix in ('u', 'r'):
        if normalized.startswith(prefix):
            candidates.append(normalized[len(prefix):])
    for candidate in candidates:
        if candidate in GAUSSIAN_FD_ENERGY_METHODS:
            return HESSIAN_METHOD_FD_ENERGY
        if candidate in GAUSSIAN_FD_GRADIENT_METHODS:
            return HESSIAN_METHOD_FD_GRADIENT
        if candidate in GAUSSIAN_ANALYTIC_METHODS:
            return HESSIAN_METHOD_ANALYTIC
    if GAUSSIAN_CORRELATED_METHOD_REGEX.match(normalized) is not None:
        return None
    if method_type == 'dft' and not any(marker in normalized
                                        for marker in GAUSSIAN_NO_ANALYTIC_HESSIAN_DFT_MARKERS):
        return HESSIAN_METHOD_ANALYTIC
    return None


def _gaussian_freq_hessian_method(deck_path: str | None,
                                  log_path: str | None,
                                  level,
                                  ) -> str | None:
    """Resolve the Hessian method of a Gaussian freq job from its route and its level.

    ``Freq=Numer`` (or ``Numerical``) and ``Freq=EnOnly`` state the answer in the route.
    A bare ``freq`` — what ``arc/job/adapters/gaussian.py`` writes — does not, and is
    resolved from the method by ``_gaussian_method_hessian_method``. Only the route is
    read; no other Gaussian log text is consulted.

    The route is taken from ``deck_path`` when that file yields one, and from
    ``log_path`` otherwise. Returns ``None`` when no route is available and when the
    route carries no ``freq`` keyword.
    """
    route = None
    for path in (deck_path, log_path):
        if path is None:
            continue
        route = _gaussian_route_text(path)
        if route:
            break
    if not route:
        return None
    options = _gaussian_freq_keyword_options(route)
    if options is None:
        return None
    if 'enonly' in options:
        return HESSIAN_METHOD_FD_ENERGY
    if 'numer' in options:
        return HESSIAN_METHOD_FD_GRADIENT
    method = getattr(level, 'method', None)
    if not method:
        return None
    return _gaussian_method_hessian_method(method, getattr(level, 'method_type', None))


def _orca_route_text(path: str) -> str | None:
    """Return the lowercase Orca keyword lines of an input deck or log, space-joined.

    Orca keyword lines start with ``!``; a log echoes the deck one line at a time behind
    an ``|  <n]> `` prefix, which is stripped here so a deck and a log yield the same
    text. The scan stops at the ``****END OF INPUT****`` line that closes a log's echoed
    input block, and in any case after ``ORCA_ROUTE_SCAN_LINE_LIMIT`` lines. Returns
    ``None`` when the file cannot be read or holds no keyword line.
    """
    keyword_lines: list[str] = []
    try:
        with open(path, 'r', errors='ignore') as f:
            for line_number, line in enumerate(f):
                if line_number >= ORCA_ROUTE_SCAN_LINE_LIMIT:
                    break
                content = line.strip()
                if content.startswith('|') and '>' in content:
                    content = content.split('>', 1)[1].strip()
                if ORCA_INPUT_ECHO_END_MARKER in content:
                    break
                if content.startswith('!'):
                    keyword_lines.append(content[1:].strip().lower())
    except OSError as exc:
        logger.debug("Could not read an Orca route from '%s': %s", path, exc)
        return None
    return ' '.join(keyword_lines) or None


def _orca_analytic_hessian_is_documented(route: str, level) -> bool:
    """Return whether Orca documents an analytic Hessian for this level and keyword line.

    True for HF and for a DFT functional that is not a double hybrid, and only when the
    keyword line carries no RI-JK approximation. Every other case — MP2, DLPNO, the
    coupled-cluster methods, a double hybrid, or an RI-JK run — is False.
    """
    if any(marker in route for marker in ORCA_NO_ANALYTIC_HESSIAN_MARKERS):
        return False
    method = (getattr(level, 'method', None) or '').lower().strip()
    if not method:
        return False
    if any(marker in method for marker in ORCA_DOUBLE_HYBRID_MARKERS):
        return False
    if method in ORCA_ANALYTIC_HESSIAN_HF_METHODS:
        return True
    return getattr(level, 'method_type', None) == 'dft'


def _file_contains_marker(path: str, marker: str, line_limit: int) -> bool:
    """Return whether ``marker`` appears within the first ``line_limit`` lines of ``path``.

    Returns ``False`` when the file cannot be read and when the marker lies beyond
    ``line_limit``.
    """
    try:
        with open(path, 'r', errors='ignore') as f:
            for line_number, line in enumerate(f):
                if line_number >= line_limit:
                    break
                if marker in line:
                    return True
    except OSError as exc:
        logger.debug("Could not scan '%s' for '%s': %s", path, marker, exc)
    return False


def _orca_freq_hessian_method(deck_path: str | None, log_path: str | None, level) -> str | None:
    """Resolve the Hessian method of an Orca freq job from its keyword line.

    ``NumFreq`` differentiates gradients, or energies when ``NumGrad`` is on the same
    keyword line. Orca documents ``Freq`` as an alias of ``AnFreq``, so both are analytic
    for the levels ``_orca_analytic_hessian_is_documented`` accepts and ``None``
    otherwise. When no keyword line can be read, an ``ORCA SCF HESSIAN`` header within the
    first ``ORCA_HESSIAN_MARKER_SCAN_LINE_LIMIT`` lines of the log is taken as analytic;
    no numerical header is relied on.
    """
    route = None
    for path in (deck_path, log_path):
        if path is None:
            continue
        route = _orca_route_text(path)
        if route:
            break
    if route is None:
        if log_path is not None and _file_contains_marker(log_path, ORCA_ANALYTIC_HESSIAN_MARKER,
                                                          ORCA_HESSIAN_MARKER_SCAN_LINE_LIMIT):
            return HESSIAN_METHOD_ANALYTIC
        return None
    if 'numfreq' in route:
        return HESSIAN_METHOD_FD_ENERGY if 'numgrad' in route else HESSIAN_METHOD_FD_GRADIENT
    if 'anfreq' in route or ORCA_FREQ_KEYWORD_REGEX.search(route) is not None:
        return HESSIAN_METHOD_ANALYTIC if _orca_analytic_hessian_is_documented(route, level) else None
    return None


def _pyscf_freq_hessian_method(spc) -> str | None:
    """Resolve the Hessian method of a PySCF freq job from the species' spin multiplicity.

    ``run_freq`` in ``arc/job/adapters/scripts/pyscf_script.py`` branches on the
    multiplicity alone: multiplicity 1 builds an analytic RKS Hessian, and any higher
    multiplicity builds a central finite difference of analytic gradients. Returns
    ``None`` when the species carries no multiplicity and when the multiplicity is not
    an integer value.
    """
    multiplicity = getattr(spc, 'multiplicity', None)
    if not is_str_int(multiplicity):
        return None
    return HESSIAN_METHOD_FD_GRADIENT if int(multiplicity) > 1 else HESSIAN_METHOD_ANALYTIC


def _get_freq_hessian_method(freq_input_path: str | None,
                             freq_log_path: str | None,
                             software: str | None,
                             level,
                             spc,
                             project_directory: str,
                             ) -> str | None:
    """Return how the frequency job's Hessian was built, or ``None``.

    The value is one of ``'analytic'``, ``'finite_difference_gradient'`` and
    ``'finite_difference_energy'``, and records the method ARC's own frequency request
    resolves to under the documented behaviour of the ESS that ran it. It is ``None``
    wherever that request does not settle the answer, and is never inferred from anything
    weaker.

    The input deck is read in preference to the log, the log being the fallback when the
    deck is not on disk. ``software`` is the freq job's ESS name as ``_get_ess_software``
    yields it, ``level`` is the freq level of theory and ``spc`` the species the job ran
    on. ``gaussian``, ``orca`` and ``pyscf`` are resolved by the helpers above; every
    other ESS returns ``None``, as does a freq job whose deck and log are both missing.
    """
    if not software:
        return None
    deck_path = _abs_existing_path(freq_input_path, project_directory)
    log_path = _abs_existing_path(freq_log_path, project_directory)
    if deck_path is None and log_path is None:
        return None
    sw = str(software).lower()
    if sw == 'gaussian':
        return _gaussian_freq_hessian_method(deck_path, log_path, level)
    if sw == 'orca':
        return _orca_freq_hessian_method(deck_path, log_path, level)
    if sw == 'pyscf':
        return _pyscf_freq_hessian_method(spc)
    return None


def _iter_ess_logs(paths: dict, project_directory: str):
    """
    Yield ``(job_type, absolute_log_path)`` for every ESS log referenced by ``paths``
    that exists on disk.

    The job types are ``'sp'``, ``'opt'``, ``'freq'`` and ``'neb'``, and define the key
    space shared by ``_get_ess_versions`` and ``_get_ess_software``. Relative paths are
    resolved against ``project_directory``; entries that are empty or not a file on disk
    are skipped.
    """
    key_map = {'sp': 'sp', 'geo': 'opt', 'freq': 'freq', 'neb': 'neb'}
    for path_key, label in key_map.items():
        log_path = paths.get(path_key) or None
        if not log_path:
            continue
        if not os.path.isabs(log_path):
            log_path = os.path.join(project_directory, log_path)
        if not os.path.isfile(log_path):
            continue
        yield label, log_path


def _get_ess_versions(paths: dict, project_directory: str) -> dict[str, str] | None:
    """
    Parse ESS version strings from each available log file (sp, opt, freq, neb).

    Returns a dict like ``{'sp': 'ORCA 5.0.4', 'opt': 'Gaussian 16, Revision C.01'}``,
    keyed by job type. Each value is the full ESS banner as the program printed it, not a
    bare version number. Caches parsed versions to avoid re-parsing shared log files.
    Returns ``None`` if nothing could be parsed.
    """
    versions: dict[str, str] = {}
    parsed_cache: dict[str, str] = {}
    for label, log_path in _iter_ess_logs(paths, project_directory):
        if log_path in parsed_cache:
            versions[label] = parsed_cache[log_path]
            continue
        try:
            version = parse_ess_version(log_path)
            if version:
                versions[label] = version
                parsed_cache[log_path] = version
        except Exception:
            logger.debug(f"Failed to parse ESS version from log file '{log_path}'", exc_info=True)
    return versions or None


def _get_ess_software(paths: dict, project_directory: str) -> dict[str, str] | None:
    """
    Identify the ESS that produced each available log file (sp, opt, freq, neb).

    Returns a dict like ``{'sp': 'orca', 'opt': 'gaussian'}``, keyed by the same job types
    ``_get_ess_versions`` uses and read from the same log files, so a consumer can pair a
    version string with the program that actually produced it instead of with the program
    a level of theory declared. Values are ARC's lowercase ESS names.

    The key set is a superset of ``_get_ess_versions``' key set: a log whose ESS is
    identified but whose version banner cannot be parsed appears here and not there, while
    a parsed version always implies an identified ESS. Caches identifications to avoid
    re-reading shared log files. Returns ``None`` if no ESS could be identified.
    """
    software: dict[str, str] = {}
    identified_cache: dict[str, str] = {}
    for label, log_path in _iter_ess_logs(paths, project_directory):
        if log_path in identified_cache:
            software[label] = identified_cache[log_path]
            continue
        try:
            ess_name = determine_ess(log_file_path=log_path, raise_error=False)
        except Exception:
            logger.debug(f"Failed to identify the ESS of log file '{log_path}'", exc_info=True)
            continue
        if ess_name:
            software[label] = ess_name
            identified_cache[log_path] = ess_name
    return software or None


class EnergyCorrections(NamedTuple):
    """The run-level AEC/BAC parameter tables together with the Arkane keys they came from.

    ``aec_key`` and ``bac_key`` are the exact Arkane database key strings that were
    fuzzy-matched in the atom-energy and bond-additivity sections respectively. They are
    matched independently and may legitimately differ, and either is ``None`` when no key
    was matched (or when the correction was not requested).
    """
    aec: dict | None
    bac: dict | None
    aec_key: str | None
    bac_key: str | None


def _match_arkane_correction_keys(arkane_level_of_theory,
                                  bac_type: str | None,
                                  ) -> tuple[str | None, str | None]:
    """
    Fuzzy-match the Arkane database key strings for the AEC and the BAC sections separately.

    Returns ``(aec_key, bac_key)``. Each entry is ``None`` when no key matched, and
    ``bac_key`` is ``None`` when ``bac_type`` is not ``'p'`` or ``'m'``.
    """
    if arkane_level_of_theory is None:
        return None, None
    try:
        qm_corr_files = get_qm_corrections_files()
        aec_key = find_best_across_files(arkane_level_of_theory, qm_corr_files,
                                         AEC_SECTION_START, AEC_SECTION_END)
        bac_key = None
        if bac_type in ('p', 'm'):
            if bac_type == 'm':
                bac_start, bac_end = MBAC_SECTION_START, MBAC_SECTION_END
            else:
                bac_start, bac_end = PBAC_SECTION_START, PBAC_SECTION_END
            bac_key = find_best_across_files(arkane_level_of_theory, qm_corr_files, bac_start, bac_end)
        return aec_key, bac_key
    except Exception:
        logger.debug('Failed to match Arkane correction keys', exc_info=True)
        return None, None


def _get_energy_corrections(arkane_level_of_theory, bac_type: str | None) -> EnergyCorrections:
    """
    Look up the AEC (per-atom, Hartree) and BAC (per-bond, kcal/mol) values
    that Arkane used from the RMG database for the given level of theory.

    Finds the AEC and BAC keys independently via fuzzy matching in their
    respective database sections, then calls ``arc/scripts/get_qm_corrections.py``
    as a subprocess to extract the actual correction dicts. The matched keys are
    returned alongside the tables so that callers can report which Arkane key the
    corrections were computed from and whether the BAC table belongs to that key.

    Returns:
        EnergyCorrections: The AEC table, the BAC table, the AEC key and the BAC key,
        each ``None`` when unavailable.
    """
    aec_key, bac_key = _match_arkane_correction_keys(arkane_level_of_theory, bac_type)
    if aec_key is None and bac_key is None:
        return EnergyCorrections(None, None, None, None)
    try:
        script_path = os.path.join(ARC_PATH, 'arc', 'scripts', 'get_qm_corrections.py')

        fd_in, tmp_in = tempfile.mkstemp(suffix='.qm_input.yml')
        fd_out, tmp_out = tempfile.mkstemp(suffix='.qm_output.yml')
        try:
            os.close(fd_in)
            os.close(fd_out)
            save_yaml_file(path=tmp_in, content={
                'aec_key': aec_key,
                'bac_key': bac_key,
                'bac_type': bac_type,
            })

            command = rmg_env_command(py_args=[script_path, tmp_in, tmp_out])
            _, stderr = execute_command(command=command, shell=True, executable='/bin/bash')
            if stderr:
                logger.warning(f'get_qm_corrections.py stderr: {stderr}')

            result = read_yaml_file(tmp_out) or {}
            return EnergyCorrections(result.get('aec'), result.get('bac'), aec_key, bac_key)
        finally:
            for p in (tmp_in, tmp_out):
                try:
                    os.unlink(p)
                except OSError:
                    logger.debug(f'Failed to remove temporary file {p!r}', exc_info=True)
    except Exception:
        logger.debug('Failed to read the Arkane correction tables', exc_info=True)
        return EnergyCorrections(None, None, aec_key, bac_key)


def _safe(fn, default=None):
    """Call fn() and return *default* if any exception is raised."""
    try:
        return fn()
    except Exception:
        logger.debug(f'_safe() caught exception in {fn}', exc_info=True)
        return default


def _build_species_correction_inputs(species_dict: dict) -> list[dict]:
    """Build the per-species payloads for ``arc/scripts/get_species_corrections.py``.

    Species whose geometry is missing, empty, or carries an unknown element symbol
    are omitted.
    """
    species_inputs: list[dict] = []
    for label, spc in species_dict.items():
        xyz = spc.final_xyz if spc.final_xyz is not None else spc.initial_xyz
        if xyz is None:
            continue
        symbols = list(xyz.get('symbols') or [])
        coords = [list(row) for row in (xyz.get('coords') or [])]
        if not symbols or not coords:
            continue
        nums = [NUMBER_BY_SYMBOL.get(s) for s in symbols]
        if any(n is None for n in nums):
            continue
        atoms: dict[str, int] = {}
        for s in symbols:
            atoms[s] = atoms.get(s, 0) + 1
        bonds = dict(getattr(spc, 'bond_corrections', None) or {})
        species_inputs.append({
            'label': label,
            'atoms': atoms,
            'bonds': bonds,
            'coords': coords,
            'nums': nums,
            'multiplicity': int(getattr(spc, 'multiplicity', None) or 1),
        })
    return species_inputs


def _bac_is_applied_to(spc, compute_thermo: bool) -> bool:
    """Whether ARC routes ``spc`` through the Arkane run that applies a BAC.

    A bond additivity correction is applied only by the thermo statmech run.
    That run does not happen at all when the project does not compute thermo,
    it never includes a transition state, and it excludes a species whose own
    ``compute_thermo`` and ``e0_only`` are both off. An ``e0_only`` species,
    such as a fragment of a bond dissociation energy, is corrected as any other.
    The kinetics statmech run — the only Arkane run a rates-only project
    performs — is invoked with no BAC type, so nothing in such a run carries one.
    """
    if not compute_thermo:
        return False
    if getattr(spc, 'is_ts', False):
        return False
    return bool(getattr(spc, 'compute_thermo', True) or getattr(spc, 'e0_only', False))


def _compute_species_corrections(
    species_dict: dict,
    aec_key: str | None,
    bac_type: str | None,
    project_directory: str,
) -> dict[str, dict]:
    """Compute per-species AEC/BAC totals + components by delegating to
    Arkane's correction functions through ``arc/scripts/get_species_corrections.py``
    in the RMG conda environment.

    ``aec_key`` is the atom-energy-section key ARC hands Arkane as its model
    chemistry. Both correction kinds are computed from it in a single invocation,
    and nothing is computed when it is ``None``.

    ``species_dict`` holds only the species and TSs that Arkane corrects: the
    converged ones that were not loaded from an Arkane YAML file.

    Returns a dict ``{label: {'aec': {...}, 'bac': {...}}}``. A species with no
    usable geometry is not sent and is omitted; one with no bonds is sent, with
    empty ``bonds``. Per-species Arkane errors land as ``aec_error``/``bac_error`` keys.
    A whole-batch failure marks every sent species with a ``batch_error`` key,
    so that output.yml writing proceeds and records the failure rather than
    aborting. ``_build_energy_correction_failures`` turns the error keys into
    ``energy_correction_failures`` rows.
    """
    if aec_key is None:
        return {}

    species_inputs = _build_species_correction_inputs(species_dict)
    if not species_inputs:
        return {}

    return _run_species_corrections_script(
        species_inputs=species_inputs,
        lot_str=aec_key,
        bac_type=bac_type,
        project_directory=project_directory,
    )


def _run_species_corrections_script(species_inputs: list[dict],
                                    lot_str: str,
                                    bac_type: str | None,
                                    project_directory: str,
                                    ) -> dict[str, dict]:
    """Run ``arc/scripts/get_species_corrections.py`` for a single Arkane key.

    Returns ``{label: {...}}`` with the raw blocks the script emitted. Every sent
    label the script returned nothing for carries a ``batch_error`` instead, as
    does every sent label when the invocation raised.
    """
    script_path = os.path.join(ARC_PATH, 'arc', 'scripts', 'get_species_corrections.py')

    tmp_dir = os.path.join(project_directory, 'output')
    os.makedirs(tmp_dir, exist_ok=True)
    fd_in, tmp_in = tempfile.mkstemp(dir=tmp_dir, suffix='.spc_corr_input.yml')
    fd_out, tmp_out = tempfile.mkstemp(dir=tmp_dir, suffix='.spc_corr_output.yml')
    try:
        os.close(fd_in)
        os.close(fd_out)
        save_yaml_file(path=tmp_in, content={
            'level_of_theory': lot_str,
            'bac_type': bac_type,
            'species': species_inputs,
        })

        command = rmg_env_command(py_args=[script_path, tmp_in, tmp_out])
        _, stderr = execute_command(command=command, shell=True, executable='/bin/bash')
        if stderr:
            logger.warning(f'get_species_corrections.py stderr: {stderr}')

        result = read_yaml_file(tmp_out) or {}
        out: dict[str, dict] = {}
        for entry in (result.get('species') or []):
            label = entry.get('label')
            if label is None:
                continue
            out[label] = {k: v for k, v in entry.items() if k != 'label'}
        for inp in species_inputs:
            if inp['label'] not in out:
                out[inp['label']] = {'batch_error': 'get_species_corrections.py returned no result '
                                                    'for this species; any stderr is in arc.log'}
        return out
    except Exception as e:
        logger.warning(f'Per-species correction computation failed: {e}')
        return {inp['label']: {'batch_error': f'get_species_corrections.py failed: {e}'}
                for inp in species_inputs}
    finally:
        for p in (tmp_in, tmp_out):
            try:
                os.unlink(p)
            except OSError:
                logger.debug(f'Failed to remove temporary file {p!r}', exc_info=True)


_AEC_TABLE_UNIT = 'hartree'
_BAC_TABLE_UNIT = 'kcal_mol'


def _flat_parameter_values(table: dict | None) -> dict[str, float] | None:
    """
    Return ``table`` as a sorted ``{name: float}`` mapping, or ``None``.

    ``None`` is returned for an absent table and for any table that is not a
    flat mapping of scalars — Arkane's Melius corrections are a nested
    ``{atom_corr: {...}, bond_corr_length: {...}, ...}`` structure that cannot
    be expressed as a parameter table. Checking the shape here keeps the
    caller's ``bac_type`` test a statement about which correction model carries
    a parameter table, rather than the only thing standing between a nested
    table and a ``TypeError`` inside ``write_output_yml``, whose caller logs and
    discards the exception along with the entire document.
    """
    if not table or not isinstance(table, dict):
        return None
    if any(isinstance(value, (dict, list, tuple)) for value in table.values()):
        return None
    try:
        return {str(key): float(value) for key, value in sorted(table.items())}
    except (TypeError, ValueError):
        logger.debug('Correction parameter table is not a flat numeric mapping', exc_info=True)
        return None


def _build_energy_corrections_for_species(
    label: str,
    species_corrections: dict[str, dict],
    arkane_level_of_theory,
    bac_type: str | None,
    *,
    aec_table: dict | None = None,
    bac_table: dict | None = None,
    aec_key: str | None = None,
    bac_key: str | None = None,
) -> list[dict]:
    """Build tool-neutral per-species correction facts for ``output.yml``.

    ARC records the correction model, total, native component decomposition,
    the level of theory ARC ran at, the Arkane database key ARC matched in the
    section this correction's parameters live in, and the parameter table it
    actually used. The atom-energy record reports ``aec_key`` as its
    ``matched_arkane_key`` and the bond-additivity record reports ``bac_key``;
    either is ``None`` when nothing matched in that section. The BAC
    ``parameter_table`` is emitted only when ``bac_key`` equals ``aec_key``, the
    key ARC hands Arkane as its model chemistry. Consumers own any
    database-specific scheme enums, roles, nesting, or reference rows. A correction
    the helper could not compute is left out here and recorded by
    ``_build_energy_correction_failures``. Arkane stops at a missing atom energy,
    so with no atom-energy record there is no BAC record. If a bond has no parameter, the
    BAC record has no ``components``, and ``unparameterized_bonds`` names such bonds.
    """
    entry = species_corrections.get(label) or {}
    applied: list[dict] = []
    lot_dict = _level_to_dict(arkane_level_of_theory)

    aec_block = entry.get('aec')
    if aec_block and aec_block.get('value') is not None:
        correction: dict = {
            'correction_type': 'atom_energy',
            'model': 'arkane_atom_energy',
            'level_of_theory': lot_dict,
            'matched_arkane_key': aec_key,
            'total': {
                'value': float(aec_block['value']),
                'unit': aec_block.get('value_unit', 'hartree'),
            },
            'components': aec_block.get('components') or [],
        }
        if aec_table:
            # NOT per-atom corrections: these are Arkane's bare atomic
            # electronic energies, which Arkane *subtracts* as a reference. The
            # per-atom quantity that actually sums to ``total`` is
            # ``components[].contribution_value``, which additionally carries
            # the ``atom_hf - atom_thermal`` term absent here. Naming this
            # ``parameter_table`` invited consumers to reconstruct the
            # correction as ``sum(count * value)``, which gets both the sign and
            # ~10^5 kJ/mol wrong.
            correction['reference_atom_energies'] = {
                'unit': _AEC_TABLE_UNIT,
                'applied_as': 'subtracted',
                'values': {str(k): float(v) for k, v in sorted(aec_table.items())},
            }
        applied.append(correction)

    bac_block = entry.get('bac')
    if applied and bac_block and bac_block.get('value') is not None and bac_type in ('p', 'm'):
        components = bac_block.get('components')
        # Drop components when any bond is missing a parameter — partial
        # decompositions would not sum to the total and would mislead
        # downstream consumers.
        unparameterized = [c.get('key') for c in components or [] if c.get('parameter_value') is None]
        if unparameterized:
            components = None
        correction = {
            'correction_type': 'bond_additivity',
            'model': {'p': 'petersson', 'm': 'melius'}[bac_type],
            'level_of_theory': lot_dict,
            'matched_arkane_key': bac_key,
            'total': {
                'value': float(bac_block['value']),
                'unit': bac_block.get('value_unit', 'kcal_mol'),
            },
            'components': components or [],
        }
        if unparameterized:
            correction['unparameterized_bonds'] = [str(key) for key in unparameterized]
        if bac_type == 'p' and bac_key == aec_key:
            values = _flat_parameter_values(bac_table)
            if values:
                correction['parameter_table'] = {
                    'unit': _BAC_TABLE_UNIT,
                    'values': values,
                }
        applied.append(correction)

    return applied


_FAILURE_ERROR_KEYS = (('atom_energy', 'aec_error'), ('bond_additivity', 'bac_error'))


def _build_energy_correction_failures(label: str,
                                      species_corrections: dict[str, dict],
                                      applied: list[dict],
                                      bac_type: str | None,
                                      no_e0_reason: str | None = None,
                                      ) -> list[dict]:
    """
    List the corrections ARC expected to record for ``label`` but could not compute, or that Arkane did not apply.

    An atom-energy correction is expected for every species sent to the helper (every
    label in ``species_corrections``); a bond-additivity correction is expected as well
    when ``bac_type`` is ``'p'`` or ``'m'``. ``bac_type`` must be the same gated value
    given to ``_build_energy_corrections_for_species``, so the applied and failed types
    are disjoint and together equal the expected set. When ARC has no value of the atom-energy
    correction, the bond-additivity row says that Arkane stops before it, also in place of a
    ``bac_error``; a ``batch_error`` stands on both rows. A record without an E0 has no applied
    correction: ``no_e0_reason`` is the text of each row that has no error of the helper.

    A record for which no correction is expected by design gets no row: no atom-energy
    key matched for the run, or the run applies no BAC to it (a TS, or thermo off). A
    species that was not sent gets no row either: Arkane does not correct it (it did not
    converge, or it was loaded from an Arkane YAML file), or it has no usable geometry.

    Args:
        label (str): The species or TS label.
        species_corrections (dict[str, dict]): The helper's per-label result.
        applied (list[dict]): The records ``_build_energy_corrections_for_species`` built, empty without an E0.
        bac_type (str | None): The BAC type applied to this species, or ``None``.
        no_e0_reason (str, optional): Why the record has no E0, ``None`` if it has one.

    Returns:
        list[dict]: One ``{correction_type, scope, error}`` row per missing correction.
    """
    if label not in species_corrections:
        return []
    entry = species_corrections[label]
    expected = ['atom_energy'] + (['bond_additivity'] if bac_type in ('p', 'm') else [])
    applied_types = {record.get('correction_type') for record in applied}
    failures = []
    for correction_type, error_key in _FAILURE_ERROR_KEYS:
        if correction_type not in expected or correction_type in applied_types:
            continue
        if entry.get('batch_error') is not None:
            scope, error = 'batch', entry['batch_error']
        elif correction_type == 'bond_additivity' and (entry.get('aec') or {}).get('value') is None:
            scope, error = 'species', 'not applied: Arkane stops at the atom energy'
        elif entry.get(error_key) is not None:
            scope, error = 'species', entry[error_key]
        elif no_e0_reason is not None:
            scope, error = 'species', no_e0_reason
        else:
            scope, error = 'species', 'the helper returned no value for this correction'
        failures.append({'correction_type': correction_type, 'scope': scope, 'error': str(error)})
    return failures


def _compute_point_groups(species_dict: dict, project_directory: str) -> dict[str, str | None]:
    """
    Compute point groups for all species via the ``symmetry`` binary in the RMG env.

    Calls ``arc/scripts/get_point_groups.py`` as a subprocess in the RMG conda
    environment (same pattern as save_arkane_thermo.py).  Returns a dict mapping
    each species label to its point group string (e.g. ``'C2v'``) or ``None``.
    On any failure the function returns an empty dict so callers get ``None`` for
    every species rather than crashing the run.
    """
    script_path = os.path.join(ARC_PATH, 'arc', 'scripts', 'get_point_groups.py')

    # Build input dict: {label: {symbols: [...], coords: [...]}}
    pg_input: dict[str, Any] = {}
    for label, spc in species_dict.items():
        xyz = spc.final_xyz if spc.final_xyz is not None else spc.initial_xyz
        if xyz is None:
            continue
        symbols = list(xyz.get('symbols', []))
        coords = [list(row) for row in xyz.get('coords', [])]
        if symbols and coords:
            pg_input[label] = {'symbols': symbols, 'coords': coords}

    if not pg_input:
        return {}

    tmp_dir = os.path.join(project_directory, 'output')
    os.makedirs(tmp_dir, exist_ok=True)
    fd_in, tmp_in = tempfile.mkstemp(dir=tmp_dir, suffix='.pg_input.yml')
    fd_out, tmp_out = tempfile.mkstemp(dir=tmp_dir, suffix='.pg_output.yml')
    try:
        os.close(fd_in)
        os.close(fd_out)
        save_yaml_file(path=tmp_in, content=pg_input)

        command = rmg_env_command(py_args=[script_path, tmp_in, tmp_out])
        _, stderr = execute_command(command=command, shell=True, executable='/bin/bash')
        if stderr:
            logger.warning(f'get_point_groups.py stderr: {stderr}')

        result = read_yaml_file(tmp_out) or {}
        return {str(k): (str(v) if v is not None else None) for k, v in result.items()}
    except Exception as e:
        logger.warning(f'Could not compute point groups: {e}')
        return {}
    finally:
        for p in (tmp_in, tmp_out):
            try:
                os.unlink(p)
            except OSError:
                logger.debug(f'Failed to remove temporary file {p!r}', exc_info=True)


def _spc_to_dict(spc, output_dict: dict, project_directory: str,
                  point_groups: dict | None = None, irc_requested: bool = True,
                  software_by_job: dict[str, str | None] | None = None,
                  freq_level=None) -> dict:
    """Build the per-species/TS section for output.yml.

    ``software_by_job`` is an optional ``{'opt': name, 'freq': name,
    'sp': name}`` map that lets this function emit per-job input-deck
    paths (``opt_input``, ``freq_input``, ``sp_input``) alongside the
    log paths. When omitted (the back-compat path), the input fields
    come out as ``None`` and downstream consumers proceed with logs only.

    ``freq_level`` is the frequency job's level of theory, needed to state
    ``freq_hessian_method`` for an ESS that does not print which Hessian it
    built; without it that field comes out as ``None``.
    """
    software_by_job = software_by_job or {}
    label = spc.label
    entry = output_dict.get(label, {})
    converged = entry.get('convergence') is True
    paths = entry.get('paths', {})

    d: dict[str, Any] = {
        'label': label,
        'original_label': spc.original_label,
        'charge': spc.charge,
        'multiplicity': spc.multiplicity,
        'converged': converged,
        'statmech_failure': normalize_statmech_failure(entry.get(STATMECH_FAILURE_KEY)),
        'is_ts': spc.is_ts,
    }

    d['conformer_verified'] = entry.get('conformer_verified')
    d['conformer_verified_cause'] = entry.get('conformer_verified_cause') or None
    d['conformer_change_pending'] = entry.get('conformer_change_pending')

    # ── molecular identity ───────────────────────────────────────────────────
    if spc.is_ts:
        d['smiles'] = None
        d['inchi'] = None
        d['inchi_key'] = None
        d['formula'] = _safe(lambda: spc.mol.get_formula()) if spc.mol is not None else None
    elif spc.mol is not None:
        mol_copy = spc.mol.copy(deep=True)
        d['smiles'] = _safe(lambda: mol_copy.to_smiles())
        d['inchi'] = _safe(lambda: mol_copy.to_inchi())
        d['inchi_key'] = _safe(lambda: mol_copy.to_inchi_key())
        d['formula'] = _safe(lambda: spc.mol.get_formula())
    else:
        d['smiles'] = None
        d['inchi'] = None
        d['inchi_key'] = None
        d['formula'] = None

    # ── final geometry ──────────────────────────────────────────────────────
    xyz = spc.final_xyz if spc.final_xyz is not None else spc.initial_xyz
    if xyz is None and converged and not spc.is_ts \
            and spc.mol is not None and len(spc.mol.atoms) == 1:
        # Monoatomic species skip opt entirely (nothing to optimize), so neither
        # final_xyz nor initial_xyz is populated. Synthesize the trivial
        # one-atom geometry so output.yml carries a usable xyz for downstream
        # consumers.
        xyz = {'symbols': (spc.mol.atoms[0].element.symbol,),
               'coords': ((0.0, 0.0, 0.0),)}
    d['xyz'] = xyz_to_str(xyz) if xyz is not None else None

    # ── screened conformers ────────────────────────────────────────────────
    # ARC's conformer screen often produces multiple optimized geometries
    # at the same level. ``ARCSpecies.conformers`` holds them as xyz
    # dicts, with ``conformer_energies`` holding one energy per conformer,
    # relative to the lowest. The unit follows the stage the screen has
    # reached: kcal/mol while the list still holds force-field energies
    # (``arc/species/species.py`` fills it from ``conf['FF energy']``), kJ/mol
    # once the conformers have been optimized at a quantum-chemical level. An
    # entry is ``None`` for a conformer whose energy has not been filled in
    # yet, which is an ordinary state: the list is pre-allocated per conformer
    # and populated one job at a time. Surface both lists when populated so
    # downstream consumers can inspect the full set rather than only the
    # selected conformer of record. Skipped (key omitted) when ARC has no
    # screened conformers — backward compatible.
    raw_conformers = getattr(spc, 'conformers', None) or []
    if raw_conformers:
        d['conformers'] = [xyz_to_str(c) if not isinstance(c, str) else c
                           for c in raw_conformers]
        raw_energies = getattr(spc, 'conformer_energies', None) or []
        d['conformer_energies'] = list(raw_energies)

    # ``opt_input_xyz`` and the coarse-opt xyz fields are populated below,
    # AFTER coarse-opt parsing (we need ``coarse_final_xyz`` to set the
    # fine opt's input correctly when coarse ran).

    # ── is monoatomic? (drives null-vs-value for freq/statmech) ─────────────
    is_mono = spc.is_monoatomic() is True

    # ── energies ────────────────────────────────────────────────────────────
    if converged and spc.e_elect is not None:
        d['sp_energy_hartree'] = spc.e_elect / E_h_kJmol
    else:
        d['sp_energy_hartree'] = None

    d['zpe_hartree'] = _parse_zpe(paths.get('freq') or None, project_directory) \
        if converged and not is_mono else None

    d['opt_converged'] = entry.get('job_types', {}).get('opt') if converged else None

    # ── coarse opt (null if fine grid wasn't used or job didn't run) ────────
    # When coarse ran, its parsed final geometry becomes both the coarse
    # opt's output and (semantically) the fine opt's input — see the
    # ``opt_input_xyz`` resolution below.
    coarse_path = paths.get('geo_coarse') or None
    coarse_final_xyz: str | None = None
    if converged and coarse_path:
        d['coarse_opt_log'] = _make_rel_path(coarse_path, project_directory)
        d['coarse_opt_n_steps'], d['coarse_opt_final_energy_hartree'], coarse_final_xyz = \
            _parse_opt_log(coarse_path, project_directory)
    else:
        d['coarse_opt_log'] = None
        d['coarse_opt_n_steps'] = None
        d['coarse_opt_final_energy_hartree'] = None

    # ── fine opt (or only opt if no fine grid) ─────────────────────────────
    # We discard the geometry here — ``xyz`` (set above) already carries
    # the fine opt's final geometry via ``spc.final_xyz``, and re-parsing
    # the log would just produce the same content with different rounding.
    if converged:
        d['opt_n_steps'], d['opt_final_energy_hartree'], _ = _parse_opt_log(
            paths.get('geo') or None, project_directory
        )
    else:
        d['opt_n_steps'], d['opt_final_energy_hartree'] = None, None

    # ── opt input/output geometry semantics ────────────────────────────────
    # When coarse ran (a real two-stage opt), the geometry chain is:
    #   spc.initial_xyz  →  coarse_opt  →  coarse_final_xyz  →  opt  →  xyz
    # When coarse didn't run (single-stage opt), there's no intermediate
    # and the chain is just:
    #   spc.initial_xyz  →  opt  →  xyz
    #
    # ``opt_input_xyz`` always means "what was submitted to the FINE opt"
    # — the coarse output if coarse ran, else the species' initial xyz.
    # ``coarse_opt_input_xyz`` and ``coarse_opt_output_xyz`` are non-null
    # only when a coarse opt actually ran AND its log was parseable.
    initial_xyz_str = xyz_to_str(spc.initial_xyz) if spc.initial_xyz is not None else None
    if coarse_final_xyz is not None:
        # Real two-stage opt with parseable coarse output.
        d['coarse_opt_input_xyz'] = initial_xyz_str
        d['coarse_opt_output_xyz'] = coarse_final_xyz
        d['opt_input_xyz'] = coarse_final_xyz
    else:
        # Either no coarse stage, or coarse ran but its geometry wasn't
        # parseable. Consumers cannot reconstruct the standalone coarse stage
        # without its output geometry. Honest-empty beats fake provenance.
        d['coarse_opt_input_xyz'] = None
        d['coarse_opt_output_xyz'] = None
        d['opt_input_xyz'] = initial_xyz_str

    # ── freq results ────────────────────────────────────────────────────────
    if is_mono or not converged:
        d['freq_n_imag'] = None
        d['imag_freq_cm1'] = None
        d['imaginary_frequencies_cm1'] = None
    else:
        imaginary_freqs = _get_imaginary_freqs(spc)
        d['freq_n_imag'] = len(imaginary_freqs) if imaginary_freqs is not None else None
        d['imag_freq_cm1'] = min(imaginary_freqs) if imaginary_freqs else None
        d['imaginary_frequencies_cm1'] = imaginary_freqs or None

    # ── log file paths (run-relative) ────────────────────────────────────────
    d['opt_log'] = _make_rel_path(paths.get('geo') or None, project_directory)
    d['freq_log'] = _make_rel_path(paths.get('freq') or None, project_directory)
    d['sp_log'] = _make_rel_path(paths.get('sp') or None, project_directory)

    # ── wavefunction stability diagnostic (null unless the job ran) ──────────
    stability = _parse_wavefunction_stability(paths.get('stability') or None, project_directory)
    d['wavefunction_stability'] = stability

    # ── which source decided the open-shell character, and the references used ──
    d['scf_reference'] = _scf_reference_block(spc, stability, project_directory)

    # ── S**2 spin-contamination diagnostic (sp calc, open-shell only) ───────
    d['sp_spin_diagnostic'] = _parse_spin_diagnostic(
        paths.get('sp') or None,
        paths.get('freq') or None,
        paths.get('geo') or None,
        spc.multiplicity,
        project_directory,
    ) if converged else None
    # ── ESS input deck paths ────────────────────────────────────────────────
    # Same directory as the corresponding log, with the per-software
    # filename from settings['input_filenames']. None when the file isn't
    # on disk (the consumer treats that as "no deck available").
    d['opt_input'] = _derive_input_path(
        paths.get('geo') or None, software_by_job.get('opt'), project_directory,
    )
    d['freq_input'] = _derive_input_path(
        paths.get('freq') or None, software_by_job.get('freq'), project_directory,
    )
    d['sp_input'] = _derive_input_path(
        paths.get('sp') or None, software_by_job.get('sp'), project_directory,
    )

    # ── held-fixed coordinate constraints ──────────────────────────────────
    # Best-effort: parse the input deck (preferred — exact ARC-emitted form)
    # falling back to the log when no deck is on disk. Failures here never
    # fail output.yml generation; they just emit ``[]`` for that calc.
    d['opt_constraints'] = _parse_calc_constraints(
        d.get('opt_input'), paths.get('geo') or None,
        software_by_job.get('opt'), project_directory,
    )
    d['freq_constraints'] = _parse_calc_constraints(
        d.get('freq_input'), paths.get('freq') or None,
        software_by_job.get('freq'), project_directory,
    )
    d['freq_hessian_method'] = _get_freq_hessian_method(
        d.get('freq_input'), paths.get('freq') or None,
        software_by_job.get('freq'), freq_level, spc, project_directory,
    ) if converged else None

    # ── per-calc final effective settings ──────────────────────────────────
    # These are the calc-specific scientific knobs (grid, scf_convergence,
    # opt_convergence, max_*_cycles, symmetry, guess, …) that defined the
    # FINAL job — distinct from ``level_of_theory`` identity and from
    # scheduler/operational fields (server, queue, runtime, ess_trsh —
    # all explicitly out of scope for the database).
    #
    # Today the producer can prove exactly one signal from observable run
    # state: which stage of ARC's two-stage opt convention this calc
    # represents. When ``coarse_opt_log`` is non-null, the workflow was
    # coarse-then-fine, so the fine opt is the ``"fine"`` stage and the
    # coarse opt is the ``"coarse"`` stage. We name the key
    # ``optimization_stage`` (rather than ``fine: bool``) so consumers
    # don't have to know ARC's convention to read it — and so it doesn't
    # collide with ESS-vendor "fine" keywords that may end up in the
    # same dict later.
    #
    # For single-stage opts and for freq/sp we have no equally reliable
    # signal from filesystem state alone, so the field is omitted
    # (``None``) — better than fabricating defaults. Future producers
    # (a JobAdapter→species-record handoff carrying the raw
    # ``self.fine`` / ``self.grid`` / ``self.args`` per job) can grow
    # these dicts without touching the adapter wiring.
    if coarse_final_xyz is not None:
        d['opt_final_settings'] = {'optimization_stage': 'fine'}
        d['coarse_opt_final_settings'] = {'optimization_stage': 'coarse'}
    else:
        d['opt_final_settings'] = None
        d['coarse_opt_final_settings'] = None
    d['freq_final_settings'] = None
    d['sp_final_settings'] = None
    d['sp_constraints'] = _parse_calc_constraints(
        d.get('sp_input'), paths.get('sp') or None,
        software_by_job.get('sp'), project_directory,
    )

    # ── ESS software version (from SP log, or fall back to geo/freq log) ──
    d['ess_versions'] = _get_ess_versions(paths, project_directory) if converged else None
    d['ess_software'] = _get_ess_software(paths, project_directory) if converged else None

    if spc.is_ts:
        d['chosen_ts_method'] = getattr(spc, 'chosen_ts_method', None)
        d['successful_ts_methods'] = getattr(spc, 'successful_methods', None) or None
        skipped = getattr(spc, 'skipped_methods', None)
        d['skipped_ts_methods'] = dict(skipped) if isinstance(skipped, dict) and skipped else None
        d['neb_log'] = _make_rel_path(paths.get('neb') or None, project_directory)
        d['gsm_log'] = _make_rel_path(paths.get('gsm') or None, project_directory)

        chosen_index = getattr(spc, 'chosen_ts', None)
        chosen_guess = None
        if isinstance(chosen_index, int):
            chosen_guess = next(
                (guess for guess in (getattr(spc, 'ts_guesses', None) or [])
                 if getattr(guess, 'index', None) == chosen_index),
                None,
            )
        if chosen_guess is not None:
            method = getattr(chosen_guess, 'method', None)
            method = method.strip().lower() if isinstance(method, str) and method.strip() else None
            method_sources = []
            for source in (getattr(chosen_guess, 'method_sources', None) or []):
                if not isinstance(source, str) or not source.strip():
                    continue
                source = source.strip().lower()
                if source not in method_sources:
                    method_sources.append(source)
            if method is not None and method not in method_sources:
                method_sources.insert(0, method)
            # Only expose stable attribution fields. TSGuess.as_dict() also
            # contains absolute paths, timestamps, geometries, and diagnostic
            # state that do not belong in this result-contract seam.
            d['ts_guesses'] = [{
                'index': getattr(chosen_guess, 'index', chosen_index),
                'chosen': True,
                'method': method,
                'method_sources': method_sources,
            }]
            chosen_log = getattr(chosen_guess, 'log_path', None)
            log_field = _ts_guess_log_field_for_method(getattr(chosen_guess, 'method', None))
            if chosen_log and log_field and not d.get(log_field):
                d[log_field] = _make_rel_path(chosen_log, project_directory)
            if not d.get('neb_log') and not d.get('gsm_log'):
                source_paths = getattr(chosen_guess, 'method_source_paths', None) or {}
                for source in (getattr(chosen_guess, 'method_sources', None) or []):
                    source_field = _ts_guess_log_field_for_method(source)
                    source_log = source_paths.get(source)
                    if source_field and source_log:
                        d[source_field] = _make_rel_path(source_log, project_directory)
                        break
        else:
            d['ts_guesses'] = []

        irc_paths = list(paths.get('irc') or [])
        d['irc_logs'] = [_make_rel_path(path, project_directory) for path in irc_paths]
        irc_directions = list(paths.get('irc_directions') or [])
        d['irc_log_directions'] = (
            irc_directions + [None] * (len(irc_paths) - len(irc_directions))
        )[:len(irc_paths)]
        if not irc_requested:
            d['irc_converged'] = None
        else:
            d['irc_converged'] = entry.get('job_types', {}).get('irc', False)
        d['ts_checks'] = _ts_checks_to_dict(spc)
        d['rxn_label'] = spc.rxn_label

    # ── thermochemistry (non-TS converged species only) ──────────────────────
    if not spc.is_ts and converged and spc.thermo is not None and spc.thermo.H298 is not None:
        d['thermo'] = _thermo_to_dict(spc.thermo)
    else:
        d['thermo'] = None

    rotor_scans = _build_rotor_scans(spc, project_directory) if not is_mono and converged else []

    if not is_mono and converged:
        pg = (point_groups or {}).get(label)
        d['statmech'] = _statmech_to_dict(
            spc, project_directory, point_group=pg,
            scan_keys={entry['key'] for entry in rotor_scans},
        )
    else:
        d['statmech'] = None

    # ── additional calculations (rotor scans, etc.) ─────────────────────────
    d['rotor_scans'] = rotor_scans

    return d


def _get_imaginary_freqs(spc) -> list[float] | None:
    """
    Return every imaginary frequency (cm⁻¹) of a species, most negative first.

    Imaginary frequencies are reported as negative numbers. The negative frequencies of the completed
    freq job are used when it found any; otherwise the chosen TS guess's recorded imaginary
    frequencies are used, falling back to the freq job's (empty) result. The chosen guess is
    looked up by its ``TSGuess.index``, not by its position in ``ts_guesses``.

    Returns:
        Optional[list[float]]: The imaginary frequencies, an empty list when the species has none,
                               or ``None`` when no frequency data is available at all.
    """
    freqs = getattr(spc, 'freqs', None)
    negative_freqs = sorted(float(f) for f in freqs if f < 0) if freqs is not None and len(freqs) else None
    if negative_freqs:
        return negative_freqs
    try:
        chosen = spc.chosen_ts
        if chosen is not None and spc.ts_guesses:
            chosen_guess = next((tsg for tsg in spc.ts_guesses if tsg.index == chosen), None)
            im_freqs = chosen_guess.imaginary_freqs if chosen_guess is not None else None
            if im_freqs:
                return sorted(float(f) for f in im_freqs)
    except Exception as e:
        logger.debug('Failed to obtain imaginary frequencies from ts_guesses for %s, got %s: %s',
                     spc.label, type(e).__name__, e)
    return negative_freqs


def _thermo_to_dict(thermo) -> dict:
    """Convert a ThermoData object to a plain, unit-labeled dict.

    ``standard_state_pressure_pa`` is the standard state every entropy, free energy and
    NASA fit in the returned dict belongs to, including those inside ``thermo_points``.
    It is ``None`` when the thermo did not come from a statmech run that recorded one.
    """
    def _scalar(x):
        """Extract the numeric value from a (value, units) tuple or a plain number."""
        if isinstance(x, (list, tuple)) and len(x) >= 1:
            return x[0]
        return x

    t: dict[str, Any] = {
        'h298_kj_mol': thermo.H298,
        's298_j_mol_k': thermo.S298,
        'tmin_k': _scalar(thermo.Tmin),
        'tmax_k': _scalar(thermo.Tmax),
        'standard_state_pressure_pa': getattr(thermo, 'standard_state_pressure_pa', None),
    }

    # ── Per-temperature thermochemistry ──────────────────────────────────────
    # ``thermo_points`` carries explicit thermodynamic facts and units
    # (Cp + H + S + G at each tabulated T). Falls back to building a
    # Cp-only point list from RMG's ``Tdata``/``Cpdata`` when only that
    # legacy form is available — H/S/G stay omitted because we don't
    # have the polynomial in scope here to evaluate them. Consumers must accept
    # either shape.
    points = getattr(thermo, 'thermo_points', None)
    if points is not None:
        t['thermo_points'] = points
    elif thermo.Tdata is not None and thermo.Cpdata is not None:
        T_list = thermo.Tdata[0] if isinstance(thermo.Tdata, (list, tuple)) else thermo.Tdata
        Cp_list = thermo.Cpdata[0] if isinstance(thermo.Cpdata, (list, tuple)) else thermo.Cpdata
        t['thermo_points'] = [{'temperature_k': float(T), 'cp_j_mol_k': float(Cp)}
                              for T, Cp in zip(T_list, Cp_list)]
    else:
        t['thermo_points'] = None

    # ── NASA polynomials ─────────────────────────────────────────────────────
    t['nasa_low'] = getattr(thermo, 'nasa_low', None)
    t['nasa_high'] = getattr(thermo, 'nasa_high', None)

    return t


def _statmech_to_dict(spc,
                      project_directory: str,
                      point_group: str | None = None,
                      scan_keys: set[str] | None = None,
                      ) -> dict:
    """
    Build the statmech sub-section for a non-monoatomic converged species/TS, including its torsions,
    its rejected torsions, and every torsion left as a harmonic mode.

    Args:
        spc (ARCSpecies): The species or TS.
        project_directory (str): The project directory.
        point_group (str, optional): The point group of the species.
        scan_keys (set[str], optional): Forwarded unchanged to :func:`_get_torsions`.

    Returns:
        dict: The statmech sub-section.
    """
    # Use the cached private attribute to avoid triggering a geometry re-read
    is_linear = spc._is_linear

    if spc.is_monoatomic() is True:
        rotor_kind = 'atom'
    elif is_linear:
        rotor_kind = 'linear'
    else:
        rotor_kind = 'asymmetric_top'

    freqs = getattr(spc, 'freqs', None)
    if freqs is not None and spc.is_ts:
        # Exclude the imaginary mode (most negative frequency)
        freqs = [f for f in freqs if f >= 0]

    fallback = get_harmonic_fallback_torsions(spc)
    n_fallback, n_ring = count_harmonic_fallback_torsions(fallback)
    return {
        'e0_kj_mol': spc.e0,
        'spin_multiplicity': spc.multiplicity,
        'optical_isomers': spc.optical_isomers,
        'optical_isomers_cause': spc.optical_isomers_cause,
        'is_linear': is_linear,
        'external_symmetry': spc.external_symmetry,
        'point_group': point_group,
        'rigid_rotor_kind': rotor_kind,
        'harmonic_frequencies_cm1': [float(f) for f in freqs] if freqs is not None else None,
        'torsions': _get_torsions(spc, project_directory, scan_keys=scan_keys),
        'rejected_torsions': _get_rejected_torsions(spc, project_directory),
        'ring_check_dropped_bonds': _get_ring_check_dropped_bonds(spc),
        'harmonic_fallback_torsions': [{'pivot_atoms': entry['pivots'], 'atom_indices': entry['scan'],
                                        'cause': entry['cause'], 'reason': entry['reason']} for entry in fallback],
        'n_harmonic_fallback_torsions': n_fallback,
        'n_ring_torsions': n_ring,
    }


def _get_ring_check_dropped_bonds(spc) -> list[dict]:
    """
    Get the TS 2D-graph bonds that the reactive ring check of a TS dropped, as recorded on its rotors.

    Args:
        spc (ARCSpecies): The species or TS.

    Returns:
        list[dict]: The dropped bonds, each with 1-indexed ``atoms``, ``distance_angstrom`` and ``ratio``,
            sorted by atoms.
    """
    dropped = dict()
    for rotor in (spc.rotors_dict or dict()).values():
        for bond in rotor.get('ring_check_dropped_bonds') or list():
            dropped[tuple(bond['atoms'])] = dict(bond)
    return [dropped[atoms] for atoms in sorted(dropped)]


def _get_torsions(spc, project_directory: str, scan_keys: set[str] | None = None) -> list[dict]:
    """Build the torsions list from spc.rotors_dict.

    Each emitted torsion carries a ``source_scan_key`` (e.g.
    ``"scan_rotor_3"``) only when :func:`_build_rotor_scans` actually emits a
    record under that key, so a torsion can never reference a scan record that
    is absent from ``rotor_scans``. Rotors with no corresponding record get the
    field set to ``None`` rather than fabricating a key that points at no calc.

    Args:
        spc: The species whose ``rotors_dict`` is being rendered.
        project_directory (str): The run's project directory.
        scan_keys (Optional[set[str]]): The keys :func:`_build_rotor_scans`
            emitted for this species. When ``None`` the keys are derived here
            via the same builder, which costs an extra parse; callers that
            already built the records should pass them in.
    """
    if not getattr(spc, 'rotors_dict', None):
        return []
    if scan_keys is None:
        scan_keys = {entry['key'] for entry in _build_rotor_scans(spc, project_directory)}
    torsions = []
    for rotor_index, rotor in spc.rotors_dict.items():
        if rotor.get('success') is not True:
            continue
        scan = rotor.get('scan')       # 4-atom dihedral defining atoms, 1-indexed
        pivots = rotor.get('pivots')   # 2-atom rotation axis, 1-indexed
        symmetry = rotor.get('symmetry', 1)
        rotor_type = rotor.get('type', 'HinderedRotor')
        treatment = 'free_rotor' if 'Free' in str(rotor_type) else 'hindered_rotor'
        dimension = int(rotor.get('dimensions', 1) or 1)
        candidate_key = f'scan_rotor_{rotor_index}'
        scan_key = candidate_key if candidate_key in scan_keys else None
        torsions.append({
            'symmetry_number': symmetry,
            'treatment': treatment,
            'dimension': dimension,
            'atom_indices': scan,
            'pivot_atoms': pivots,
            'barrier_kj_mol': (_get_rotor_barrier(rotor, project_directory)
                               if dimension == 1 else None),
            'source_scan_key': scan_key,
        })
    return torsions


def _get_rejected_torsions(spc, project_directory: str) -> list[dict]:
    """Build the rejected-torsions list from spc.rotors_dict.

    ``_get_torsions`` above emits only rotors ARC actually treated
    (``success is True``); genuinely rejected rotors — ``success is
    False`` — simply vanished from the result contract. That's a real
    information loss: a species where ARC found 3 rotors and rejected 2
    looked identical, downstream, to one that genuinely has a single rotor.
    This is the complementary half of ``rotors_dict``: every entry
    ``_get_torsions`` skips *because ARC decided against it*, paired with
    *why* (``invalidation_reason``), so a consumer can tell "no rotors"
    from "rotors found and rejected, for these reasons."

    ``success`` is a three-state field (see ``arc/scheduler.py``'s rotor
    state table): ``None`` means pending — not yet started, mid
    troubleshooting, or scanning against a previous/lower conformer — and
    is *not* a rejection; ``False`` means ARC genuinely rejected the rotor
    (invalidated after convergence, or determined not to be a torsion at
    all); ``True`` means it succeeded. Only ``success is False`` belongs
    here. A species can converge with rotors still ``None`` (rotor
    convergence is not gated on species convergence), so treating
    "not True" as "rejected" would misreport ordinary pending rotors as
    reason-less rejections.

    ``invalidation_reason`` is carried verbatim, including the empty string
    it defaults to when ARC never recorded a specific reason — that's the
    honest signal ("rejected, reason unknown") rather than something to
    paper over. It is accumulated with ``+=`` across troubleshooting
    rounds (see ``arc/scheduler.py`` and ``arc/checks/ts.py``), so a
    single string here may concatenate more than one recorded reason.

    Each emitted rejection also carries ``source_log`` — the rotor's scan
    log path, relative to ``project_directory``, when one is found on disk
    at write time (:func:`_resolve_scan_path`), using the same
    relative-path treatment (:func:`_make_rel_path`)
    ``rotor_scans[].source_log`` gets — which is a bare ``os.path.relpath``
    with no containment check, so a log outside ``project_directory``
    yields a ``../..``-prefixed path revealing host layout (matches
    existing ``rotor_scans[].source_log`` behavior; not changed here).
    This deliberately does *not* go through :func:`_build_rotor_scan_entry`
    / ``rotor_scans``: that gate only admits ``success is True`` rotors
    (see its docstring), and a rejected rotor's log may itself be
    truncated or self-inconsistent (e.g. a crashed job's partial scan) —
    recording *where the evidence is* is safe and useful even when
    *parsing* it would not be. ``source_log`` is *omitted* (never ``null``)
    when ``rotors_dict`` records no on-disk scan for this rotor, so a
    consumer never receives a dangling reference.

    IMPORTANT: the *absence* of ``source_log`` is NOT a reliable signal
    that this rotor was "never a torsion." ``_resolve_scan_path`` requires
    the file to actually exist on disk at write time, and there are
    several reachable paths to ``success is False`` with no surviving log
    even though a scan genuinely ran:

    - A restart-restored rejected rotor's relative ``scan_path`` is only
      repaired for rotors where ``success`` is truthy (see
      ``arc/main.py``), so a rejected rotor's stale relative path
      routinely fails ``_resolve_scan_path``'s ``os.path.isfile`` check
      even though the rotor was genuinely scanned.
    - A failed directed scan has its ``scan_path`` deliberately blanked to
      ``''`` alongside a real, non-empty ``invalidation_reason``
      (``arc/scheduler.py``'s ``check_directed_scan``) — the scan ran and
      failed, but the record looks identical to "never scanned."
    - A TS reaction-zone pivot exclusion (``arc/checks/ts.py``) sets
      ``success = False`` for a policy reason, typically before any scan
      was attempted at all.

    ARC's ``rotors_dict`` does not currently distinguish these rejection
    stages from a genuine "not a torsion" determination —
    ``invalidation_reason`` is the only (free-text, imperfect) signal
    available, and ``source_log``'s presence or absence must not be used
    as a substitute discriminator.

    Args:
        spc: The species whose ``rotors_dict`` is being rendered.
        project_directory (str): The run's project directory.
    """
    if not getattr(spc, 'rotors_dict', None):
        return []
    rejected = []
    for rotor_index, rotor in spc.rotors_dict.items():
        if rotor.get('success') is not False:
            continue
        entry = {
            'rotor_index': rotor_index,
            'invalidation_reason': rotor.get('invalidation_reason', ''),
            'atom_indices': rotor.get('scan'),   # 4-atom dihedral defining atoms, 1-indexed
            'pivot_atoms': rotor.get('pivots'),  # 2-atom rotation axis, 1-indexed
            'dimension': int(rotor.get('dimensions', 1) or 1),
        }
        source_log = _make_rel_path(_resolve_scan_path(rotor, project_directory), project_directory)
        if source_log is not None:
            entry['source_log'] = source_log
        rejected.append(entry)
    return rejected


def _resolve_scan_path(rotor: dict, project_directory: str) -> str | None:
    """Return an absolute, on-disk scan log path for ``rotor``, or ``None``.

    Centralizes the rules used by both the barrier helper and the
    scan-calc builder so they agree on which rotors qualify as "has a
    scan log we can use."
    """
    scan_path = rotor.get('scan_path', '')
    if not scan_path:
        return None
    if not os.path.isabs(scan_path):
        scan_path = os.path.join(project_directory, scan_path)
    if not os.path.isfile(scan_path):
        return None
    return scan_path


def _get_rotor_barrier(rotor: dict, project_directory: str) -> float | None:
    """
    Return max(V) - min(V) in kJ/mol from the 1D scan output file.

    parse_1d_scan_energies already zeroes the minimum, so max(energies) is the
    barrier height directly.
    """
    scan_path = _resolve_scan_path(rotor, project_directory)
    if scan_path is None:
        return None
    try:
        energies, _ = parse_1d_scan_energies(log_file_path=scan_path)
        if energies is not None and len(energies):
            return float(max(energies))
    except Exception:
        logger.debug(f"Failed to parse 1D rotor scan energies from '{scan_path}'", exc_info=True)
    return None


def _build_rotor_scans(spc, project_directory: str) -> list[dict]:
    """Build tool-neutral parsed rotor-scan records for a species.

    Emits one record per successful 1D rotor whose scan log is available and
    parses cleanly. ARC reports source facts, native indices and explicit
    units; consumers decide how scans map into their calculation models.

    ``relaxed`` is ``None`` when the scan type is unrecognized, and
    ``zero_energy_reference_hartree`` is omitted entirely when the parser
    reports none.

        {
            'key': 'scan_rotor_<i>',
            'source_log': str,
            'result': {
                'dimension': 1,
                'relaxed': bool | None,
                'zero_energy_reference_hartree': float,
                'coordinate': {coordinate_type, atom_indices, index_base,
                               unit, symmetry_number, ...},
                'samples': [{source_index, angle_degrees,
                             electronic_energy_hartree,
                             relative_energy_kj_mol, geometry_xyz}],
            },
        }

    Rotors that don't produce a parseable scan_result are skipped — the
    matching torsion's ``source_scan_key`` will be ``None``
    so consumers don't end up with dangling references.

    Only 1D rotors are emitted here; ND rotors and any future
    multi-dimensional shapes go through a separate path (deferred).
    """
    if not getattr(spc, 'rotors_dict', None):
        return []
    # The species's converged opt geometry is the input the rotor scan
    # job was launched against — we pass it down so the scan-result
    # builder can compute ``start_value`` (the dihedral the user
    # requested as the scan's starting point). ``initial_xyz`` is a
    # fallback for species that haven't (yet) populated ``final_xyz``;
    # better to derive a start dihedral from the pre-opt geometry than
    # to leave the field null when something usable exists.
    input_xyz = getattr(spc, 'final_xyz', None) or getattr(spc, 'initial_xyz', None)
    out: list[dict] = []
    for rotor_index, rotor in spc.rotors_dict.items():
        entry = _build_rotor_scan_entry(
            rotor_index, rotor, project_directory, input_xyz=input_xyz,
        )
        if entry is not None:
            out.append(entry)
    return out


def _build_rotor_scan_entry(rotor_index,
                            rotor: dict,
                            project_directory: str,
                            input_xyz: dict | None = None,
                            ) -> dict | None:
    """Return the ``rotor_scans`` record for a single rotor, or ``None``.

    ``None`` is returned for an unsuccessful rotor, a rotor of more than one
    dimension, and a rotor whose scan log does not yield a scan result. This is
    the only place that decision is made; both :func:`_build_rotor_scans` and
    :func:`_get_torsions` reach it through :func:`_build_rotor_scans`.
    """
    if rotor.get('success') is not True:
        return None
    if rotor.get('dimensions', 1) != 1:
        return None
    scan_result = _build_scan_result_for_rotor(
        rotor, project_directory, input_xyz=input_xyz,
    )
    if scan_result is None:
        return None
    entry = {
        'key': f'scan_rotor_{rotor_index}',
        'source_log': _make_rel_path(_resolve_scan_path(rotor, project_directory), project_directory),
        'result': scan_result,
    }
    scan_constraints = _parse_scan_constraints(rotor, project_directory)
    if scan_constraints:
        entry['constraints'] = scan_constraints
    return entry


def _parse_scan_constraints(rotor: dict, project_directory: str) -> list[dict]:
    """Best-effort extraction of held-fixed constraints for a rotor scan.

    Dispatches to the per-software constraint parser based on the
    rotor's ``scan_software`` hint. The scheduler stamps this field with
    ``job.job_adapter`` (e.g. ``'gaussian'``, ``'orca'``) every time it
    records a scan job's output path — in ``Scheduler.end_job`` when a
    scan/directed-scan job finishes, and in ``Scheduler.check_scan_job``
    when the scan is post-processed for symmetry/energies — so a
    completed scan's rotor dict always carries the software that
    actually produced the log. Returns the held-fixed constraints — the
    active scan coordinate is excluded; it lives in
    ``scan_result.coordinates[]``.

    Software dispatch:
        ``gaussian``      → :func:`parse_gaussian_constraints`
        ``orca``          → :func:`parse_orca_constraints`
        missing / empty   → fall back to Gaussian (the only software ARC
                            currently emits ModRedundant for; this keeps
                            restart files / pre-existing rotor dicts from
                            losing their constraints)
        anything else     → ``[]`` with a debug log (no noisy warning;
                            the consumer only cares about the absence)

    Never raises: parser failures degrade to ``[]`` so a malformed log
    doesn't break the other rotor-scan records in the run.
    """
    scan_path = _resolve_scan_path(rotor, project_directory)
    if scan_path is None:
        return []
    software = (rotor.get('scan_software') or '').strip().lower()
    parser_fn = _scan_constraint_parser_for(software)
    if parser_fn is None:
        logger.debug("Scan-constraint extraction: no parser for software=%r "
                     "at '%s'; emitting [].", software, scan_path)
        return []
    try:
        return parser_fn(scan_path)
    except Exception as exc:
        logger.warning("Scan-constraint extraction failed for '%s' "
                       "(software=%r): %s", scan_path, software, exc)
        return []


def _scan_constraint_parser_for(software: str):
    """Return the constraint-parser callable for ``software``, or None.

    Empty / missing ``software`` falls back to the Gaussian parser to
    preserve the prior best-effort behavior for rotor dicts that predate
    the ``scan_software`` field (older restart files, in-progress
    refactors). Anything explicitly unknown (e.g., ``'qchem'``) returns
    None so the caller can debug-log and emit an empty list without
    parsing surprise files.
    """
    if not software or software == 'gaussian':
        return parse_gaussian_constraints
    if software == 'orca':
        return parse_orca_constraints
    return None


def _safe_dihedral_for_scan_atoms(
    xyz: dict | None,
    scan_atoms: list[int],
    scan_path: str,
) -> float | None:
    """Compute the dihedral (degrees, 0-360) at the scan quartet, or ``None``.

    Wraps :func:`arc.species.vectors.calculate_dihedral_angle` with the
    failure-tolerant contract this helper needs: missing input → quiet
    ``None`` (caller decides what "unknown" means); raised exception or
    NaN return (colinear atoms) → ``None`` plus a warning that names
    the scan log so the operator can investigate. Never raises.

    ``scan_atoms`` must be 1-based per ARC convention; that's enforced
    upstream where ``rotor['scan']`` is validated.
    """
    if xyz is None:
        return None
    try:
        angle = calculate_dihedral_angle(coords=xyz, torsion=scan_atoms, index=1)
    except Exception as exc:
        logger.warning(
            "Scan dihedral calculation failed for atoms=%r in '%s': %s.",
            scan_atoms, scan_path, exc,
        )
        return None
    if math.isnan(angle):  # colinear atoms in the input geometry.
        logger.warning(
            "Scan dihedral is NaN (colinear quartet?) for atoms=%r in '%s'.",
            scan_atoms, scan_path,
        )
        return None
    return float(angle)


def _unwrap_angle_sequence(angles: list[float]) -> list[float]:
    """Make a sequence of angles continuous by folding each step into (-180, 180].

    The first value is kept as measured; every later value is the running sum of the
    folded steps. A sweep that passes a full turn therefore keeps climbing past 360
    instead of folding back towards 0, and a sweep that runs towards decreasing values
    goes below its start. Every value equals the corresponding input angle modulo 360.
    """
    unwrapped = [float(angles[0])]
    for previous, current in zip(angles, angles[1:]):
        step = (float(current) - float(previous) + 180.0) % 360.0 - 180.0
        unwrapped.append(unwrapped[-1] + step)
    return unwrapped


def _absolute_scan_dihedrals(geometries: list | None,
                             scan_atoms: list[int],
                             scan_path: str,
                             expected_count: int,
                             ) -> list[float] | None:
    """Measure one absolute dihedral per scan point, or return ``None``.

    Each value is the dihedral of ``scan_atoms`` measured on that point's *own*
    geometry, so it is the value of the internal coordinate at that point rather than a
    displacement from the scan's first sample, and it agrees by construction with what a
    consumer recomputes from the geometry published alongside it. The sequence is
    unwrapped, so a full rotation ends a turn away from where it started and a sweep
    towards decreasing values goes below its start; values are never folded back into a
    0-360 window.

    Returns ``None`` when the per-point geometries are absent, do not align 1:1 with the
    scan points, or contain a quartet whose dihedral cannot be measured. There is no
    absolute coordinate to publish in those cases and a displacement is not a substitute,
    so the caller drops the scan rather than publishing an axis of a different kind.
    """
    if not isinstance(geometries, list) or len(geometries) != expected_count:
        logger.warning(
            "Scan-point geometries are unavailable or do not align with the %d scan "
            "points of '%s'; omitting scan_result, as the samples' absolute dihedral "
            "cannot be measured.",
            expected_count, scan_path,
        )
        return None
    measured: list[float] = []
    for geometry in geometries:
        angle = _safe_dihedral_for_scan_atoms(geometry, scan_atoms, scan_path)
        if angle is None:
            logger.warning(
                "Could not measure the dihedral of atoms=%r at every point of '%s'; "
                "omitting scan_result.",
                scan_atoms, scan_path,
            )
            return None
        measured.append(angle)
    return _unwrap_angle_sequence(measured)


def _xyz_dict_to_output_text(xyz_dict: dict | None) -> str | None:
    """Serialize an ARC xyz dict using ARC's ordinary atom-line format."""
    if xyz_dict is None:
        return None
    bare = xyz_to_str(xyz_dict=xyz_dict)
    if not bare:
        return None
    return bare.strip() or None


def _scan_is_relaxed(rotor: dict) -> bool | None:
    """Return whether the rotor's scan geometries were relaxed at each point.

    An ESS-native torsion scan (``directed_scan_type`` absent or ``'ess'``)
    optimizes all remaining degrees of freedom at every step, and so does every
    ``*_opt`` directed scan. ARC also supports rigid scans — the
    ``brute_force_sp`` family evaluates single-point energies on unrelaxed
    geometries — for which claiming relaxation would be a false statement about
    the data. An unrecognized scan type yields ``None`` rather than a guess.

    Args:
        rotor (dict): The species' ``rotors_dict`` entry.

    Returns:
        bool | None: ``True`` for a relaxed scan, ``False`` for a rigid one,
                     ``None`` when the scan type is not recognized.
    """
    scan_type = rotor.get('directed_scan_type')
    if scan_type is None or not str(scan_type).strip():
        return True
    scan_type = str(scan_type).strip().lower()
    if scan_type == 'ess' or '_opt' in scan_type:
        return True
    if '_sp' in scan_type:
        return False
    return None


def _build_scan_result_for_rotor(
    rotor: dict,
    project_directory: str,
    *,
    input_xyz: dict | None = None,
) -> dict | None:
    """Parse a rotor scan into a tool-neutral scientific result.

    Returns ``None`` when:
      * no scan log on disk (covered by ``_resolve_scan_path``)
      * parser fails to extract angles or relative energies (the only
        two fields that drive the shape — absolute Hartree energies are
        nice-to-have)
      * atom indices are not a valid ARC-native 1-based dihedral quartet
      * the per-point geometries do not yield an absolute dihedral for
        every sample, since each sample's ``angle_degrees`` is measured
        on that sample's own geometry

    Per-sample geometries use ARC's ordinary atom-line XYZ text. On length
    mismatch or serialization failure they are dropped uniformly; partial
    coverage would imply an alignment ARC cannot verify.
    """
    scan_path = _resolve_scan_path(rotor, project_directory)
    if scan_path is None:
        return None

    parsed = parse_1d_scan_full_result(log_file_path=scan_path)

    angles = parsed.get('angles_deg')
    rel_energies = parsed.get('relative_energies_kj_mol')
    if not angles or not rel_energies:
        return None
    if len(angles) != len(rel_energies):
        logger.debug(
            "Skipping scan_result for '%s': angles/energies length mismatch (%d vs %d)",
            scan_path, len(angles), len(rel_energies),
        )
        return None

    abs_energies = parsed.get('absolute_energies_hartree')
    # absolute_energies and angles must align with relative_energies; if a
    # parser disagreed on the count, drop absolute rather than misalign.
    if abs_energies is not None and len(abs_energies) != len(rel_energies):
        abs_energies = None

    # Per-point geometries: the parser wrapper returns one xyz dict per
    # converged scan iteration. Attach to each point as
    # geometry text only when the list aligns 1:1 with the energy list;
    # otherwise drop wholesale —
    # mixing populated and missing entries would imply an alignment we
    # can't verify, and the schema accepts ``geometry`` as omitted but
    # not as ``null``.
    geometries = parsed.get('geometries')
    point_geometry_xyz_texts: list[str] | None = None
    if geometries is not None:
        if len(geometries) != len(rel_energies):
            logger.warning(
                "Scan-point geometry count (%d) does not match scan-point count (%d) "
                "for '%s'; omitting per-point geometries from scan_result.",
                len(geometries), len(rel_energies), scan_path,
            )
        else:
            try:
                point_geometry_xyz_texts = [
                    _xyz_dict_to_output_text(g) for g in geometries
                ]
            except Exception as exc:
                logger.warning(
                    "Scan-point geometry serialization failed for '%s': %s; "
                    "omitting per-point geometries from scan_result.",
                    scan_path, exc,
                )
                point_geometry_xyz_texts = None
            else:
                # If any single point produced an empty/None text, drop
                # all rather than emit asymmetric coverage.
                if any(t is None or not t for t in point_geometry_xyz_texts):
                    logger.warning(
                        "Scan-point geometry serialization yielded empty text for "
                        "at least one point in '%s'; omitting per-point geometries.",
                        scan_path,
                    )
                    point_geometry_xyz_texts = None

    scan_atoms = rotor.get('scan')
    if not (isinstance(scan_atoms, list) and len(scan_atoms) == 4
            and all(isinstance(a, int) and a >= 1 for a in scan_atoms)
            and len(set(scan_atoms)) == 4):
        return None

    point_dihedrals = _absolute_scan_dihedrals(
        geometries, scan_atoms, scan_path, len(rel_energies),
    )
    if point_dihedrals is None:
        return None

    symmetry = rotor.get('symmetry')
    coord: dict[str, Any] = {
        'coordinate_type': 'dihedral',
        'atom_indices': list(scan_atoms),
        'index_base': 1,
        'unit': 'degree',
        'sample_count': len(angles),
    }
    if isinstance(symmetry, int) and symmetry >= 1:
        coord['symmetry_number'] = symmetry

    # Requested grid metadata: ``parse_scan_args`` reads the
    # ModRedundant header that Gaussian echoes back into its log
    # (``D a b c d S <step_count> <step_size>``), giving us the exact
    # step size the user requested rather than one inferred from the
    # completed point spacing. ORCA / other ESS raise
    # ``NotImplementedError`` from the same parser; in those cases
    # the grid fields stay absent rather than guessed at.
    requested_step_size: float | None = None
    requested_steps: int | None = None
    try:
        scan_args = parse_scan_args(scan_path)
        raw_step_size = scan_args.get('step_size')
        if isinstance(raw_step_size, (int, float)) and raw_step_size != 0:
            requested_step_size = float(raw_step_size)
        raw_steps = scan_args.get('step')
        if isinstance(raw_steps, int) and raw_steps > 0:
            requested_steps = raw_steps
    except NotImplementedError:
        logger.debug(f"parse_scan_args does not support the log format of '{scan_path}'; "
                     f"leaving the requested-grid fields absent")
    except Exception:
        logger.debug(f"parse_scan_args failed for '{scan_path}'", exc_info=True)
    if requested_step_size is not None:
        coord['requested_step_size'] = requested_step_size

    # ``requested_start``/``requested_end`` describe the requested grid, not
    # the completed-point spacing. Computing them honestly requires
    # both the requested step size (above) AND the input dihedral
    # (the geometry the user pointed the scan at). The latter comes
    # from the species record — preferred — falling back to the
    # first parsed scan-iteration geometry, which for Gaussian
    # ModRedundant scans has the dihedral held fixed at the input
    # value by construction (so it's not "inferring from outputs",
    # it's reading a frozen DOF). ``end_value`` is then exact:
    # ``start + step_size * steps``. We deliberately do
    # NOT wrap into [-180, 180]: a full rotation must land at
    # ``start + 360°``, not back at ``start``; continuity is the scientific
    # fact downstream consumers need.
    #
    # ``steps`` is the count the user *requested*, read from the same
    # ModRedundant header as the step size. Deriving it from the number of
    # completed points instead would make a Gaussian-truncated scan report its
    # truncated span as the request — contradicting this field's whole purpose.
    # Completed points remain available as ``sample_count`` and ``samples``.
    requested_span_steps = (
        requested_steps if requested_steps is not None else len(rel_energies) - 1
    )
    if (
        requested_step_size is not None
        and requested_span_steps >= 0
    ):
        dihedral_source = input_xyz
        if dihedral_source is None:
            geom_list = parsed.get('geometries')
            if isinstance(geom_list, list) and geom_list:
                dihedral_source = geom_list[0]
        start_value = _safe_dihedral_for_scan_atoms(
            dihedral_source, scan_atoms, scan_path,
        )
        if start_value is not None:
            coord['requested_start'] = start_value
            coord['requested_end'] = (
                start_value + requested_step_size * requested_span_steps
            )

    samples: list[dict[str, Any]] = []
    for source_index, (angle, rel_e) in enumerate(zip(point_dihedrals, rel_energies)):
        sample: dict[str, Any] = {
            'source_index': source_index,
            'angle_degrees': float(angle),
            'relative_energy_kj_mol': float(rel_e),
        }
        if abs_energies is not None:
            sample['electronic_energy_hartree'] = float(abs_energies[source_index])
        if point_geometry_xyz_texts is not None:
            sample['geometry_xyz'] = point_geometry_xyz_texts[source_index]
        samples.append(sample)

    scan_result: dict[str, Any] = {
        'dimension': 1,
        'relaxed': _scan_is_relaxed(rotor),
        'coordinate': coord,
        'samples': samples,
    }
    zero_ref = parsed.get('zero_energy_reference_hartree')
    if isinstance(zero_ref, (int, float)):
        scan_result['zero_energy_reference_hartree'] = float(zero_ref)

    return scan_result


def _ts_checks_to_dict(spc) -> dict:
    """Return the transition state's validation verdicts.

    ``ARCSpecies.ts_checks`` is where ARC records whether the transition state
    passed each validation it ran: the energy checks (``E0``, ``e_elect``), the
    IRC endpoint check, the single-imaginary-frequency check, and the normal
    mode displacement check. A verdict is ``True`` (passed), ``False`` (failed)
    or ``None`` (not run, or run without a conclusion) — ``None`` is not a
    failure. ``warnings`` accumulates free text emitted by those checks.

    These are the transition state's provenance: ``irc_converged`` next to them
    reports that the IRC *jobs completed*, not that the IRC validated anything,
    and only ``ts_checks['IRC']`` carries that verdict.

    Args:
        spc (ARCSpecies): The transition state species.

    Returns: dict
        ``{'E0', 'e_elect', 'IRC', 'freq', 'NMD'}`` mapped to ``bool | None``,
        plus ``'warnings'`` as a string.
    """
    checks = getattr(spc, 'ts_checks', None) or dict()
    result = {key: (checks.get(key) if isinstance(checks.get(key), bool) else None)
              for key in ('E0', 'e_elect', 'IRC', 'freq', 'NMD')}
    warnings = checks.get('warnings')
    result['warnings'] = warnings if isinstance(warnings, str) else ''
    return result


def _rxn_to_dict(rxn,
                 irc_requested: bool = True,
                 output_dict: dict | None = None,
                 ) -> dict:
    """
    Convert an ARCReaction to a plain dict for output.yml.

    Args:
        rxn (ARCReaction): The reaction.
        irc_requested (bool, optional): Whether IRC jobs were requested for this run.
        output_dict (dict, optional): The Scheduler output dictionary, keyed by species label.

    Returns:
        dict: The reaction entry of output.yml.
    """
    kinetics = rxn.kinetics
    kin_dict: dict | None = None
    if kinetics is not None:
        A = kinetics.get('A')
        Ea = kinetics.get('Ea')
        T0 = kinetics.get('T0')
        Tmin = kinetics.get('Tmin')
        Tmax = kinetics.get('Tmax')
        kin_dict = {
            'A': A[0] if isinstance(A, (tuple, list)) else A,
            'A_units': A[1] if isinstance(A, (tuple, list)) else None,
            'n': kinetics.get('n'),
            'Ea': Ea[0] if isinstance(Ea, (tuple, list)) else Ea,
            'Ea_units': Ea[1] if isinstance(Ea, (tuple, list)) else None,
            'T0_k': T0[0] if isinstance(T0, (tuple, list)) else T0,
            'Tmin_k': Tmin[0] if isinstance(Tmin, (tuple, list)) else Tmin,
            'Tmax_k': Tmax[0] if isinstance(Tmax, (tuple, list)) else Tmax,
            'dA': kinetics.get('dA'),
            'dn': kinetics.get('dn'),
            'dEa': kinetics.get('dEa'),
            'dEa_units': kinetics.get('dEa_units'),
            'n_data_points': kinetics.get('n_data_points'),
            # Only the Arkane run that fitted these A/n/Ea stamps this key
            # (arc/statmech/arkane.py). Kinetics from any other source —
            # user-supplied in the input YAML, restored from a restart file, or
            # from a future non-Arkane StatmechAdapter — carry no tunneling
            # correction, so the field stays null rather than defaulting from
            # the template constant. A provenance field that cannot be false
            # carries no information.
            'tunneling': kinetics.get('tunneling'),
        }

    rxn_dict: dict = {
        'label': rxn.label,
        'reactant_labels': list(rxn.reactants),
        'product_labels': list(rxn.products),
        'family': rxn.family,
        'family_source': rxn.family_source,
        'family_candidates': rxn.family_candidates,
        'n_family_candidates': rxn.n_family_candidates,
        'multiplicity': rxn.multiplicity,
        'ts_label': rxn.ts_label,
        'kinetics': kin_dict,
        # Next to the rate on purpose: the rate is for the 'searched' channel only.
        'family_tie': rxn.family_tie,
        'identity_reaction': rxn.is_identity_reaction(),
        'ts_adapter_failures': [dict(failure) for failure in
                                getattr(getattr(rxn, 'ts_species', None), 'ts_adapter_failures', None) or []],
    }
    if rxn_dict['identity_reaction']:
        family = rxn_dict['family']
        if family is None:
            searched = 'No family was found for it.'
        elif family in rxn.unavailable_families:
            searched = f'The {family} family is unavailable, not searched: {rxn.unavailable_families[family]}'
        else:
            searched = f'The {family} family was searched.'
        logger.warning(f'Reaction {rxn.label} is an identity reaction (its reactants and products are the same '
                       f'species), so the IRC end points do not discriminate the channel. {searched}')
    long_kin_desc = getattr(rxn, 'long_kinetic_description', None)
    if long_kin_desc:
        rxn_dict['long_kinetic_description'] = long_kin_desc
    ts_validation_caution = get_ts_validation_caution(getattr(rxn, 'ts_species', None),
                                                      irc_requested=irc_requested, output_dict=output_dict) \
        if kin_dict is not None else None
    if ts_validation_caution is not None:
        rxn_dict['ts_validation_caution'] = ts_validation_caution
    return rxn_dict
