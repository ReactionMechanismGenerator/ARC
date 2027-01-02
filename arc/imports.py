"""
This module contains functionality to import user settings and fill in default values from ARC's settings.
"""

import copy
import logging
import os
import sys

import arc.settings.settings as arc_settings
from arc.settings.external_paths import (find_goflow_ckpt,
                                          find_goflow_feat_dict,
                                          find_rits_ckpt,
                                          queue_deferred_warning)
from arc.settings.inputs import input_files
from arc.settings.submit import ase_submit, incore_commands, pipe_submit, submit_scripts

logger = logging.getLogger('arc')


# (parent_key, dependent_key, finder_fn) triples: when a local ~/.arc/settings.py
# overrides parent_key without also overriding dependent_key, dependent_key was
# derived from the OLD parent_key at auto-discovery time and must be re-derived
# from the new one, or it silently keeps pointing at a mismatched checkout/artifact.
_OVERRIDDEN_DEPENDENTS = (
    ('GOFLOW_REPO_PATH', 'GOFLOW_CKPT_PATH', find_goflow_ckpt),
    ('GOFLOW_REPO_PATH', 'GOFLOW_FEAT_DICT_PATH', find_goflow_feat_dict),
    ('RITS_REPO_PATH', 'RITS_CKPT_PATH', find_rits_ckpt),
)

SETTINGS_MERGED_ONTO_DEFAULTS = ('default_job_types', 'default_levels_of_theory', 'preserve_params_in_scan')


def _merge_settings_dict(defaults: dict, overrides: dict) -> dict:
    """Merge local settings onto defaults without changing either input.

    Only ``freq_for_composite``, a mapping from method names to levels, merges
    one level deeper, with method names normalized to lowercase for lookup.
    Each level is a single value, so a local level dictionary replaces the
    whole default level rather than inheriting omitted fields.

    Args:
        defaults (dict): ARC's default values.
        overrides (dict): Local values, which replace defaults except in the name-keyed mapping.

    Raises:
        ValueError: If local composite method keys differ only by case but specify different levels.

    Returns:
        dict: The combined settings, with missing keys supplied by the defaults.
    """
    merged = defaults.copy()
    for key, value in overrides.items():
        if key == 'freq_for_composite' and isinstance(value, dict) and isinstance(defaults.get(key), dict):
            frequencies = {method.lower(): level for method, level in defaults[key].items()}
            local_methods = {}
            for method, level in value.items():
                normalized = method.lower()
                if normalized in local_methods and frequencies[normalized] != level:
                    raise ValueError(f'Conflicting freq_for_composite keys {local_methods[normalized]!r} '
                                     f'and {method!r} differ only by case but specify different levels.')
                local_methods[normalized] = method
                frequencies[normalized] = level
            merged[key] = frequencies
        else:
            merged[key] = value
    return merged


def resolve_overridden_dependents(settings: dict, local_settings_dict: dict) -> None:
    """
    Re-derive dependent settings whose parent was overridden without the dependent itself.

    A local ~/.arc/settings.py may override e.g. GOFLOW_REPO_PATH while leaving
    GOFLOW_CKPT_PATH unset; since arc/settings/settings.py derives GOFLOW_CKPT_PATH
    from GOFLOW_REPO_PATH at auto-discovery time (before the overlay), leaving it
    untouched here would mix the new repo with the old, auto-discovered checkpoint.
    An explicit override of the dependent itself always wins and is left alone.

    Args:
        settings (dict): The merged settings dict, updated in place.
        local_settings_dict (dict): The keys explicitly set by the local
            ~/.arc/settings.py overlay.

    Returns:
        None: `settings` is mutated in place.
    """
    for parent_key, dependent_key, finder in _OVERRIDDEN_DEPENDENTS:
        if parent_key in local_settings_dict and dependent_key not in local_settings_dict:
            settings[dependent_key] = finder(settings[parent_key])
            if settings[dependent_key] is None:
                msg = f'{parent_key} was overridden to "{settings[parent_key]}", but no valid ' \
                      f'{dependent_key} could be re-derived from it; {dependent_key} is unset.'
                logger.warning(msg)
                queue_deferred_warning(msg)


def _local_overlays_disabled() -> bool:
    """Return True when ~/.arc/{settings,submit,inputs}.py overlays should be skipped.

    The repo's arc/settings/settings.py is always loaded as the baseline. This
    guard only controls whether a user's personal ~/.arc/*.py files are layered
    on top — we want them ignored under pytest (so tests see the same defaults
    CI does) and overridable explicitly via env var.

    Triggered by either pytest being loaded (`'pytest' in sys.modules`, true
    from collection onward) or an explicit ARC_IGNORE_LOCAL_SETTINGS=1 env var.
    """
    if os.environ.get('ARC_IGNORE_LOCAL_SETTINGS') == '1':
        return True
    return 'pytest' in sys.modules


_UNUSABLE_OVERLAYS_REPORTED = set()


def overridden_setting_names(local_settings_dict: dict, default_settings: dict) -> frozenset:
    """
    Get the names a local settings overlay overrides: those it adds, and those whose value differs from the default.
    A name the overlay re-exports unchanged (e.g., by ``from arc.settings.settings import *``) is not overridden.

    Args:
        local_settings_dict (dict): The overlay's settings.
        default_settings (dict): ARC's default settings, as a snapshot taken before the overlay was imported.

    Returns:
        frozenset: The overridden setting names. A value that cannot be compared counts as overridden.
    """
    overridden = set()
    for key, value in local_settings_dict.items():
        if key not in default_settings:
            overridden.add(key)
            continue
        default = default_settings[key]
        if value is default:
            continue
        try:
            if bool(value != default):
                overridden.add(key)
        except Exception:
            overridden.add(key)
    return frozenset(overridden)


def _report_unusable_overlay(path: str, module: str, error: ImportError, what: str = '') -> None:
    """
    Report that a local ~/.arc overlay could not supply a setting, so ARC's default is used.

    An overlay that fails to load leaves ARC running on the repository defaults, which is a
    working configuration and therefore produces no other symptom: the submit script or the
    server definitions the user wrote are simply not the ones in use, and a run goes to the
    wrong cluster or with the wrong resources. Naming the file and the error is what makes that
    visible instead of silent.

    Whether the overlay file itself loaded decides how loud the report is, since the two cases
    mean opposite things. A file that loaded but does not define the name is a partial overlay,
    which is the ordinary way to override one setting and leave the rest alone, and is reported
    at the debug level. A file that did not load at all, most often because something it imports
    is not installed, loses every setting in it; that is reported once at the warning level, and
    queued so it survives the log being initialized later in the run.

    Note that a syntax error in an overlay is not reported here and never reaches this function:
    it is a ``SyntaxError`` rather than an ``ImportError``, and it propagates out of this module
    and stops ARC from starting at all.

    Args:
        path (str): The overlay file that could not be used.
        module (str): The module name the overlay is imported under.
        error (ImportError): The import failure.
        what (str, optional): The name that could not be imported, when the file itself loaded.
    """
    if module in sys.modules:
        logger.debug(f'{path} does not define "{what}", so ARC\'s default is used. '
                     f'Got {type(error).__name__}: {error}')
        return
    if path in _UNUSABLE_OVERLAYS_REPORTED:
        return
    _UNUSABLE_OVERLAYS_REPORTED.add(path)
    msg = f'Could not import {path}, so none of the settings in it are used and ARC\'s defaults ' \
          f'are used instead. Got {type(error).__name__}: {error}'
    logger.warning(msg)
    queue_deferred_warning(msg)


def _local_overlays_disabled() -> bool:
    """
    Check whether the ``~/.arc/{settings,submit,inputs}.py`` overlays should be skipped.

    The repo's ``arc/settings/settings.py`` is always loaded as the baseline. This only controls whether a
    user's personal ``~/.arc/*.py`` files are layered on top of it.

    The overlays are skipped when ``ARC_IGNORE_LOCAL_SETTINGS=1``, or when a pytest session is running, which
    pytest (and each of its xdist workers) signals by setting ``PYTEST_VERSION``, which needs pytest 8.2 or
    later. Importing ``pytest`` into another program does not start a session and does not skip them.

    Returns:
        bool: Whether to skip the overlays.
    """
    if os.environ.get('ARC_IGNORE_LOCAL_SETTINGS') == '1':
        return True
    return 'PYTEST_VERSION' in os.environ


# Common imports where the user can optionally put a modified copy of settings.py or submit.py file under ~/.arc
home = os.getenv("HOME") or os.path.expanduser("~")
local_arc_path = os.path.join(home, '.arc')
_skip_local = _local_overlays_disabled()

local_arc_settings_path = os.path.join(local_arc_path, 'settings.py')
settings = {key: val for key, val in vars(arc_settings).items() if '__' not in key}
repo_default_ts_adapters = list(arc_settings.ts_adapters)
local_settings_keys = frozenset()
if not _skip_local and os.path.isfile(local_arc_settings_path):
    default_settings_snapshot = dict()
    for key, val in settings.items():
        try:
            default_settings_snapshot[key] = copy.deepcopy(val)
        except Exception:
            default_settings_snapshot[key] = val
    local_settings = dict()
    if local_arc_path not in sys.path:
        sys.path.insert(1, local_arc_path)
    try:
        import settings as local_settings
    except ImportError as e:
        _report_unusable_overlay(local_arc_settings_path, 'settings', e)
    if local_settings:
        local_settings_dict = {key: val for key, val in vars(local_settings).items() if '__' not in key}
        local_settings_keys = overridden_setting_names(local_settings_dict, default_settings_snapshot)
        settings.update(local_settings_dict)
        for key in SETTINGS_MERGED_ONTO_DEFAULTS:
            if isinstance(local_settings_dict.get(key), dict):
                settings[key] = _merge_settings_dict(getattr(arc_settings, key), local_settings_dict[key])
        resolve_overridden_dependents(settings, local_settings_dict)
        # Set global_ess_settings to None if using a local settings file (ARC's defaults are dummies)
        settings['global_ess_settings'] = local_settings_dict['global_ess_settings'] \
            if 'global_ess_settings' in local_settings_dict and local_settings_dict['global_ess_settings'] else None

local_arc_submit_path = os.path.join(local_arc_path, 'submit.py')
if not _skip_local and os.path.isfile(local_arc_submit_path):
    local_incore_commands, local_pipe_submit, local_submit_scripts = dict(), dict(), dict()
    local_ase_submit = dict()
    if local_arc_path not in sys.path:
        sys.path.insert(1, local_arc_path)
    try:
        from submit import incore_commands as local_incore_commands
    except ImportError as e:
        _report_unusable_overlay(local_arc_submit_path, 'submit', e, 'incore_commands')
    try:
        from submit import pipe_submit as local_pipe_submit
    except ImportError as e:
        _report_unusable_overlay(local_arc_submit_path, 'submit', e, 'pipe_submit')
    try:
        from submit import ase_submit as local_ase_submit
    except ImportError as e:
        _report_unusable_overlay(local_arc_submit_path, 'submit', e, 'ase_submit')
    try:
        from submit import submit_scripts as local_submit_scripts
    except ImportError as e:
        _report_unusable_overlay(local_arc_submit_path, 'submit', e, 'submit_scripts')
    if local_incore_commands:
        incore_commands.update(local_incore_commands)
    if local_pipe_submit:
        pipe_submit.update(local_pipe_submit)
    if local_ase_submit:
        ase_submit.update(local_ase_submit)
    if local_submit_scripts:
        submit_scripts.update(local_submit_scripts)

local_arc_inputs_path = os.path.join(local_arc_path, 'inputs.py')
if not _skip_local and os.path.isfile(local_arc_inputs_path):
    local_input_files = dict()
    if local_arc_path not in sys.path:
        sys.path.insert(1, local_arc_path)
    try:
        from inputs import input_files as local_input_files
    except ImportError as e:
        _report_unusable_overlay(local_arc_inputs_path, 'inputs', e, 'input_files')
    if local_input_files:
        input_files.update(local_input_files)
