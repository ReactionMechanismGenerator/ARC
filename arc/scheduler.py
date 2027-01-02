"""
A module for scheduling ARC jobs
Includes spawning, terminating, checking, and troubleshooting various jobs
"""

from __future__ import annotations

import ast
import datetime
import glob
import itertools
import os
import pprint
import re
import shlex
import shutil
import sys
import time
import traceback

import numpy as np
from typing import TYPE_CHECKING, Literal

import arc.parser.parser as parser
from arc import plotter
from arc.checks.common import (IRC_JOB_FAILED_WARNING, get_conformer_job_name, get_i_from_job_name, is_conformer_job,
                               record_ts_check_warning, sum_time_delta)
from arc.checks.freq import (FREQ_ONLY_LINEARIZATION_TOLERANCE, LinearModeShortfall, get_linear_mode_count_mismatch,
                             is_same_linear_geometry)
from arc.checks.ts import (check_imaginary_frequencies,
                           check_irc_species_and_rxn,
                           check_ts,
                           get_irc_endpoint_start_xyz,
                           get_ts_reacting_bonds)
from arc.common import (ARC_PATH,
                        almost_equal_coords,
                        extremum_list,
                        format_duration,
                        format_table,
                        get_angle_in_180_range,
                        get_logger,
                        get_number_with_ordinal_indicator,
                        get_single_bond_length,
                        is_angle_linear,
                        read_arc_release,
                        read_yaml_file,
                        safe_copy_file,
                        save_yaml_file,
                        sort_two_lists_by_the_first,
                        torsions_to_scans,
                        )
from arc.constants import E_h_kJmol
from arc.exceptions import (DependencyError,
                            InputError,
                            JobError,
                            QueueQueryError,
                            SchedulerError,
                            SettingsError,
                            SpeciesError,
                            TrshError,
                            )
from arc.imports import local_settings_keys, repo_default_ts_adapters, settings
from arc.job.adapters.common import (adopted_reference_is_unrestricted,
                                      all_families_ts_adapters,
                                      default_incore_adapters,
                                      derived_reference_is_unrestricted,
                                      get_available_ess,
                                      get_scan_trsh,
                                      job_has_constraints,
                                      job_scf_reference_is_restricted,
                                      level_admits_a_broken_symmetry_reference,
                                      REFERENCE_CHANGE_AVAILABLE_KEY,
                                      resolve_ts_adapters,
                                      ts_adapter_install_targets,
                                      ts_adapters_by_rmg_family,
                                      ts_adapters_for_unknown_unimolecular)
from arc.job.adapters.gaussian import get_gaussian_basis
from arc.job.adapters.orca import strip_orca_ri_cosx_keywords
from arc.job.adapters.ts.availability import ts_adapter_unavailable_reason
from arc.job.adapters.ts.crest import setting_unavailable_reason as crest_setting_unavailable_reason
from arc.job.adapters.ts.linear_utils.postprocess import has_detached_hydrogen
from arc.job.factory import job_factory
from arc.job.input_options import job_input_options, set_recorded_input_options
from arc.job.local import check_running_jobs_ids
from arc.job.pipe.pipe_coordinator import PipeCoordinator
from arc.job.pipe.pipe_planner import PipePlanner
from arc.job.pipe.pipe_run import is_stale_ts_task, rotor_scan_1d_task_id
from arc.job.pipe.pipe_state import ROTOR_SCAN_1D_TASK_FAMILY, TaskState, read_task_spec, read_task_state
from arc.job.queue_status import MISSING_COMMAND_EXIT_STATUS, queue_outage_limit
from arc.job.ssh import queue_query_connection
from arc.job.ssh_pool import borrow_ssh_client
from arc.job.trsh import (GAUSSIAN_CARTESIAN_JOB_TYPES,
                          QCHEM_TS_RESTART_JOB_TYPES,
                          QCHEM_TS_RESTART_MARKER,
                          REMEDIES_KEY,
                          get_gaussian_restart_xyz,
                          get_qchem_ts_restart_xyz,
                          is_qchem_ts_restart,
                          scan_quality_check,
                          trsh_conformer_isomorphism,
                          trsh_ess_job,
                          trsh_negative_freq,
                          trsh_scan_job,
                          )
from arc.level import (Level, append_irc_log_entry, get_ess_method_spelling, set_recorded_irc_level,
                       set_recorded_irc_log_level, set_recorded_level)
from arc.species.species import (ARCSpecies,
                                 CONFORMER_ENERGY_KIND_ELECTRONIC,
                                 are_coords_compliant_with_graph,
                                 check_label,
                                 colliding_atoms,
                                 determine_rotor_symmetry,
                                 is_held_together,
                                 is_reactive_ring_rejection,
                                 TSGuess)
from arc.species.converter import (check_isomorphism,
                                   compare_confs,
                                   str_to_xyz,
                                   xyz_to_coords_list,
                                   xyz_to_dmat,
                                   xyz_to_str,
                                   )
from arc.species.perceive import perceive_molecule_from_xyz
from arc.species.vectors import calculate_dihedral_angle, calculate_distance, get_angle

if TYPE_CHECKING:
    from arc.job.adapter import JobAdapter
    from arc.reaction import ARCReaction


logger = get_logger()


TS_GEOMETRY_JOB_TYPES: tuple[str, ...] = ('opt', 'optfreq', 'composite', 'freq')
"""tuple: The job types that determine or validate a TS geometry, and may therefore reject a TS guess.
Refinement job types (``scan``, ``directed_scan``, ``sp``, ``irc``, ``orbitals``, ``onedmin``) report on a
geometry rather than establish it, so their failure must not discard an otherwise valid TS."""

_TS_GUESS_METHOD_TO_PATHS_KEY = {
    'orca_neb': 'neb',
    'xtb_gsm': 'gsm',
    'xtb-gsm': 'gsm',
    'qst2': 'qst2',
}


def _ts_guess_paths_key(method: object) -> str | None:
    """Return the result-path slot associated with a TS-guess method."""
    if not isinstance(method, str):
        return None
    return _TS_GUESS_METHOD_TO_PATHS_KEY.get(method.strip().lower())


def _ts_guess_path_provenance(tsg: object) -> tuple[str | None, str | None]:
    """Return the method-specific result slot and artifact path for a TS guess."""
    key = _ts_guess_paths_key(getattr(tsg, 'method', None))
    log_path = getattr(tsg, 'log_path', None)
    if key and log_path:
        return key, log_path
    source_paths = getattr(tsg, 'method_source_paths', None) or {}
    for source in (getattr(tsg, 'method_sources', None) or []):
        source_key = _ts_guess_paths_key(source)
        if source_key and source_paths.get(source):
            return source_key, source_paths[source]
    return None, None


def get_level_name(level: Level | dict | str) -> str:
    """
    Name a level of theory by what decides its energy, e.g., ``'wb97xd/def2tzvp'`` for wB97XD/def2-TZVP in Gaussian.

    The program, its version, and the ``args`` are left out. The names of the method and of a ``def2-`` basis are the
    ones that Gaussian uses, and CBS-QB3-Paraskevas is named CBS-QB3, as it is run. The ``/ri`` that the ORCA
    troubleshooting appends to an F12 method is left out, so that its energy counts as one of the asked level.
    """
    name = level if isinstance(level, str) else Level(repr=level).string_representation(include_args=False)
    name = re.sub(r", software(_version)?: [^,']*", '', name.lower())
    method, separator, rest = name.replace('-f12/ri', '-f12').partition('/')
    name = get_ess_method_spelling(method, 'gaussian') + separator + rest
    return name.replace('def2-', 'def2').replace('cbs-qb3-paraskevas', 'cbs-qb3')


def with_gaussian_basis_name(level: Level) -> Level:
    """Get a copy of a level in which the basis set has the name that Gaussian uses, if Gaussian runs the level."""
    level = level.copy()
    if level.software == 'gaussian' and level.basis is not None:
        level.basis = get_gaussian_basis(level.basis)
    return level


LOWEST_MAJOR_TS_FREQ, HIGHEST_MAJOR_TS_FREQ, default_job_settings, \
    default_job_types, default_ts_adapters, max_ess_trsh, max_rotor_trsh, rotor_scan_resolution, servers_dict = \
    settings['LOWEST_MAJOR_TS_FREQ'], settings['HIGHEST_MAJOR_TS_FREQ'], settings['default_job_settings'], \
    settings['default_job_types'], settings['ts_adapters'], settings['max_ess_trsh'], settings['max_rotor_trsh'], \
    settings['rotor_scan_resolution'], settings['servers']

WRONG_FREQ_MESSAGE = 'wrong number of negative frequencies; '
LINEAR_MODE_COUNT_MESSAGE = 'wrong number of vibrational frequencies for a linear species; '
LINEARIZED_GEOMETRY_NOTE = 'Geometry projected onto a line to recover the 3N-5 vibrational modes of a linear species; '
NO_FREQ_MESSAGE = 'no usable frequencies in the output of a frequency calculation; '

CONFORMER_ISOMORPHISM_TRSH_NOTE = 'Troubleshooting conformer isomorphism at {level}; '
CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED = 'Error: No conformer was found to be isomorphic with the 2D graph representation!; '
CONFORMER_SET_REPLACED_NOTE = 'Conformers replaced after a negative frequency; '
CONFORMER_TRSH_TAG_PREFIXES = ('conformer ', 'conf_opt: ')
UNREADABLE_CONFORMER_TRSH_LEVEL_MESSAGE = 'a restart found running conformer jobs with no conformer isomorphism ' \
                                          'troubleshooting level recorded; conformers with no energy and no ' \
                                          'running job, if any, are resubmitted at the conformer level; '
REFUSED_CONFORMER_TRSH_RECOVERY_MESSAGE = 'a restart did not continue the conformer isomorphism troubleshooting, ' \
                                          'which is disabled or exhausted; no conformer was resubmitted; '

MIXED_SCF_REFERENCE_MESSAGE = 'the electronic energy and the ZPE were computed with different SCF references; '
SCF_REFERENCE_JOB_TYPES = {'sp': 'sp', 'freq': 'freq', 'optfreq': 'freq'}

INVALID_ANALYTIC_FREQ_MESSAGE = 'the wavefunction instability puts the analytic frequencies outside the range in ' \
                                'which they are defined; '
SPIN_CONTAMINATION_MESSAGE = 'the wavefunction the electronic energy came from is spin-contaminated; '
COLLAPSED_REFERENCE_MESSAGE = 'the adopted unrestricted reference could not be reached in the ESS the job ran in, ' \
                              'so the energy reported for it is the restricted one; '
UNREACHABLE_REFERENCE_MESSAGE = 'the restricted reference is not the ground state and a lower symmetry-broken ' \
                                'solution exists, which is the signature of an open-shell singlet, a state no single ' \
                                'determinant describes; it was not adopted because an adapter this species runs in ' \
                                'writes no symmetry-broken reference, and a broken-symmetry reference approximates ' \
                                'such a state rather than describing it, so a multireference treatment (a CASSCF ' \
                                'reference followed by MRCI or CASPT2) is what this species calls for; '

MAX_S_SQUARED_DEVIATION = 0.1

GAUSSIAN_OPT_REMEDY_OPTION = r'(?:maxcycles?=\d+|rfo|gdiis|gediis|cartesian|noeigen|calcfc|recalcfc=\d+|calcall)'
GAUSSIAN_SCF_REMEDY_OPTION = r'(?:x?qc|cdiis|damp|ndamp=\d+|nodiis|fermi|noincfock|novaracc|maxcycles?=\d+)'
CONVERGENCE_REMEDY_PATTERNS = {
    'gaussian': {
        'server': r'.*',
        'trsh': (rf'opt=\({GAUSSIAN_OPT_REMEDY_OPTION}(?:,{GAUSSIAN_OPT_REMEDY_OPTION})*\)'
                 rf'|scf=\({GAUSSIAN_SCF_REMEDY_OPTION}(?:,{GAUSSIAN_SCF_REMEDY_OPTION})*\)'
                 r'|irc=\((?:maxcycle=\d+|lqa)(?:,(?:maxcycle=\d+|lqa))*\)'
                 r'|nosymm|int=\(acc2e=14\)|guess=indo'),
    },
    'qchem': {
        'server': r'.*',
        'trsh': r'geom_opt_max_cycles\s+\d+|scf_algorithm\s+diis_gdm|max_scf_cycles\s+\d+|sym_ignore\s+true',
    },
    'molpro': {'server': r'.*', 'shift': r'shift,-1\.0,-0\.5;'},
    'orca': {'server': r'.*'},
    'terachem': {'server': r'.*'},
}
CONVERGENCE_REMEDY_FIELDS = {
    'gaussian': {'opt': GAUSSIAN_OPT_REMEDY_OPTION, 'opt_max_cycles': r'.*', 'scf': GAUSSIAN_SCF_REMEDY_OPTION,
                 'xqc_allowed': r'.*', 'irc': r'maxcycle=\d+|lqa', 'guess': r'indo',
                 'two_electron_accuracy': r'14', 'cc_max_cycles': r'.*', 'nosymm': r'.*'},
    'qchem': {'geom_opt_max_cycles': r'.*', 'scf_algorithm': r'.*', 'max_scf_cycles': r'.*', 'scf_guess': r'sap',
              'incdft': r'.*', 'geom_opt_initial_hessian': r'.*', 'geom_opt_recompute_hessian_cycles': r'.*',
              'geom_opt_coordinates': r'.*', 'ignore_symmetry': r'.*'},
    'molpro': {'shift_closed': r'.*', 'shift_open': r'.*', 'hf_so_sci': r'.*', 'hf_maxdis': r'.*', 'hf_iptyp': r'.*',
               'hf_nitord': r'.*', 'memory_mw_per_process': r'.*', 'optg_numhess': r'.*'},
}
"""
The fields of the structured remedies of each ESS (see ``ESSRemedies``) that only help a job converge, with the values
for which that holds. Every other field or value can change the energy, and stays in ``job_level_signature()``.
"""

IRC_MIN_ENERGY_DROP = 5.0
IRC_MIN_ENDPOINT_DISPLACEMENT = 0.3
IRC_BONDED_PAIR_TOLERANCE = 2.0
"""
How far an IRC job that did not end normally must have got from its TS for its last converged point to be
an IRC endpoint (see ``get_irc_path_progress()``): ``IRC_MIN_ENERGY_DROP`` (kJ/mol) below the TS energy its log
reports, or, where the log reports none, a change of more than ``IRC_MIN_ENDPOINT_DISPLACEMENT`` (Angstrom)
in the distance of a TS-bonded atom pair: a pair whose distance in the TS is at most ``IRC_BONDED_PAIR_TOLERANCE``
times the single bond length of its two elements.
"""

QUEUE_QUERY_COOLDOWN = 60
QUEUE_OUTAGE_WARNING_INTERVAL = 600
UNREADABLE_QUEUE_ERROR = 'The queue on {server} was unreadable past the outage limit, ' \
                         'jobs {job_names} were left running for a restart; '
HELD_BACK_JOB_ERROR = 'Job {job_name} was not submitted to {server}, whose queue was unreadable; '
SUBMIT, DEFER, REFUSE = 'submit', 'defer', 'refuse'
QUEUE_COMMANDS = ('squeue', 'qstat', 'condor_q')
SHELL_OPERATOR_CHARS = ';|&'
QUEUE_COMMAND_WRAPPERS = {'env': ('-u', '-C', '-S', '--unset', '--chdir', '--split-string'),
                          'timeout': ('-s', '-k', '--signal', '--kill-after'),
                          'ssh': tuple(f'-{flag}' for flag in 'BbcDEeFIiJLlmOoPpQRSWw')}
"""
Commands that run another command and exit with its status, each with its options that take a separate value.
"""

STABILITY_ANALYSIS_ADAPTERS = {'gaussian', 'orca'}
SYMMETRY_BREAKING_ADAPTERS = {'gaussian', 'orca'}
"""
The two sets above are statements about ARC'S ADAPTERS and not about what the ESSs can do.

``STABILITY_ANALYSIS_ADAPTERS`` holds the adapters that compose a wavefunction stability
analysis input and whose parser reads the verdict back. Whether an ESS absent from it offers
the analysis at all is a separate question and is not what the set answers.

``SYMMETRY_BREAKING_ADAPTERS`` holds the adapters that compose a reference an unrestricted SCF
cannot collapse out of, which is an orbital guess taken from a broken-symmetry solution or a
symmetry-breaking directive. An adapter absent from it composes one spin-symmetric determinant
however its ESS is asked, so an unrestricted SCF it writes converges back to the restricted
solution. Molpro is the case worth naming: Molpro itself has a ``{uhf}`` program and takes a
``ROTATE`` directive that mixes two starting orbitals, which is how a broken-symmetry singlet
is requested of it, but ARC's Molpro adapter writes ``{hf}`` in every input it composes and
spends the unrestricted decision on the ``u`` prefix of the correlation method instead. Naming
the orbitals a ``ROTATE`` would mix needs their index and irreducible representation, which
that adapter has neither at the point it writes its input nor a ``nosym`` geometry to make
unambiguous.
"""


def format_energy_gap(energy_gap: float | None) -> str:
    """
    Describe how much lower a conformer found by a rotor scan is.

    Args:
        energy_gap (float, optional): The energy gap in kJ/mol.

    Returns:
        str: A phrase such as '3.20 kJ/mol lower'.
    """
    return f'{energy_gap:.2f} kJ/mol lower' if energy_gap is not None else 'lower by an unknown amount'


def is_same_conformer(d_dihedral: float | None,
                      d_energy: float | None,
                      energy_gap: float | None = None,
                      ) -> bool:
    """
    Check whether a re-optimization returned to the conformer it started from before a conformer change,
    or to a symmetry-equivalent copy of it (e.g., a methyl rotated by 120 degrees).
    A known energy change decides: an unchanged energy means the lower conformer was not reached, whatever the
    dihedral. When the energy is unknown, or the scan's energy gap is itself below the energy tolerance (a nearly
    free rotor), the dihedral decides: a missing energy change counts as the same energy, and a missing dihedral
    change does not count as the same dihedral.

    Args:
        d_dihedral (float, optional): The absolute change of the scanned dihedral angle in degrees.
        d_energy (float, optional): The absolute change of the electronic energy in kJ/mol.
        energy_gap (float, optional): How much lower the scan found the conformer, in kJ/mol.

    Returns:
        bool: Whether the re-optimization returned to the same conformer.
    """
    if d_energy is not None and (energy_gap is None or energy_gap >= 0.1):
        return d_energy < 0.1
    return d_dihedral is not None and d_dihedral < 2.0 and (d_energy is None or d_energy < 0.1)


def job_level_signature(job: JobAdapter) -> str:
    """
    Get the level of theory and energy-affecting or unrecognized troubleshooting arguments of a job.
    Known convergence remedies and server overrides do not change the signature. A basis override such as
    Molpro's 'vdz' does. Energies of jobs with different signatures are not comparable.

    Args:
        job (JobAdapter): The job.

    Returns:
        str: The signature.
    """
    trsh = (job.args or dict()).get('trsh') or dict()
    return normalize_job_level_signature(
        f'{job.level} | {sorted(trsh.items()) if isinstance(trsh, dict) else trsh}',
        software=getattr(job.level, 'software', None))


def drop_convergence_remedies(remedies: dict, software: str) -> dict:
    """
    Remove the remedies that only help a job converge from structured remedies (see ``CONVERGENCE_REMEDY_FIELDS``).

    Args:
        remedies (dict): The dictionary representation of the remedies, tagged with their software.
        software (str): The software of the job's level. Remedies of another software are all kept.

    Returns:
        dict: The remaining remedies with their software tag, empty if none remain.
    """
    fields = CONVERGENCE_REMEDY_FIELDS.get(software, dict()) if remedies.get('software') == software else dict()
    kept = dict()
    for name, value in sorted(remedies.items()):
        values = [item for item in (value if isinstance(value, (list, tuple)) else [value])
                  if not re.fullmatch(fields.get(name, r'(?!)'), str(item), re.IGNORECASE)]
        if name != 'software' and values:
            kept[name] = values if isinstance(value, (list, tuple)) else value
    return {'software': remedies.get('software'), **kept} if kept else kept


def normalize_job_level_signature(signature: str | None, software: str | None = None) -> str | None:
    """
    Remove known convergence remedies from a current or restart-file job level signature.
    Missing signatures and signatures with unrecognized formats are returned unchanged.
    Unrecognized troubleshooting arguments are retained in the signature.
    Both structured remedies (under ``REMEDIES_KEY``) and the remedy text of earlier versions of ARC are read.

    Args:
        signature (str, optional): The stored level and troubleshooting signature.
        software (str, optional): The job level's software; read from the outer stored level when omitted.

    Returns:
        str | None: The normalized signature.
    """
    if signature is None or ' | ' not in signature:
        return signature
    level, _, arguments = signature.rpartition(' | ')
    try:
        trsh = dict(ast.literal_eval(arguments))
    except (ValueError, SyntaxError, TypeError):
        return signature
    if software is None:
        outer_level = re.sub(r", solvation_scheme_level: '.*'(?=, software: |$)", '', level)
        software_match = re.search(r', software: ([^,]+)', outer_level)
        software = software_match.group(1) if software_match else ''
    patterns = CONVERGENCE_REMEDY_PATTERNS.get(software.lower(), {})
    trsh = {key: value for key, value in trsh.items()
            if key == 'trsh' or key not in patterns or not isinstance(value, str)
            or not re.fullmatch(patterns[key], value.strip(), re.IGNORECASE)}
    if isinstance(trsh.get(REMEDIES_KEY), dict):
        trsh[REMEDIES_KEY] = drop_convergence_remedies(trsh[REMEDIES_KEY], software=software.lower())
        if not trsh[REMEDIES_KEY]:
            del trsh[REMEDIES_KEY]
    keywords = trsh.get('trsh') or []
    keywords = [keywords] if isinstance(keywords, str) else keywords
    remedy = patterns.get('trsh', r'(?!)')
    keywords = [keyword for keyword in keywords
                if not re.fullmatch(rf'(?:{remedy})(?:\s+(?:{remedy}))*', keyword.strip(), re.IGNORECASE)]
    if keywords:
        trsh['trsh'] = keywords
    else:
        trsh.pop('trsh', None)
    return f'{level} | {sorted(trsh.items())}'


def parse_job_e_elect(job: JobAdapter) -> float | None:
    """
    Parse the electronic energy of a job, from its output file first, then from its xyz file.

    Args:
        job (JobAdapter): The job.

    Returns:
        float | None: The electronic energy in kJ/mol, ``None`` if no existing file of the job gives it.
    """
    for path in (job.local_path_to_output_file, job.local_path_to_xyz):
        if path and os.path.isfile(path):
            e_elect = parser.parse_e_elect(log_file_path=path)
            if e_elect is not None:
                return e_elect
    return None


def hidden_failure_forms(command: str) -> list[str]:
    """
    Find the shell forms in a queue status command that can make it exit with another command's status.

    The command is split into words and operators as the shell splits it, so a ``|`` or ``;`` inside a quoted
    argument is part of that argument. A pipe (``|`` or ``|&``) and an OR-list (``||``) are found anywhere. A ``;``
    is found when the last command of the ``;`` list does not run a queue command (``QUEUE_COMMANDS``, by base name,
    after any variable assignments and ``QUEUE_COMMAND_WRAPPERS``), as in ``qstat -u $USER; true``. A list that ends
    with the queue command, as in ``module load slurm; squeue -u $USER`` or ``module load slurm; timeout 60 squeue``,
    exits with its status and is not found. SSH remote commands are inspected as shell commands too.
    A word that is only operator characters in quotes, e.g., ``';'``, reads as an operator. A ``#`` is read as part
    of a word, also where the shell would start a comment. A command that cannot be split, e.g., one with an
    unbalanced quote, has no forms.

    Args:
        command (str): The queue status command.

    Returns:
        list[str]: The forms found, of ``'a pipe'``, ``'an OR-list (||)'`` and ``'a ";"'``, in that order.
    """
    lexer = shlex.shlex(command, posix=True, punctuation_chars=SHELL_OPERATOR_CHARS)
    lexer.whitespace_split = True
    lexer.commenters = ''
    try:
        tokens = list(lexer)
    except ValueError:
        return list()
    operators = [token for token in tokens if not token.strip(SHELL_OPERATOR_CHARS)]
    forms = list()
    if any(operator in ('|', '|&') for operator in operators):
        forms.append('a pipe')
    if '||' in operators:
        forms.append('an OR-list (||)')
    while tokens and tokens[-1] == ';':
        tokens.pop()
    commands = [list(group) for operator, group in itertools.groupby(tokens, key=lambda token: token in operators)
                if not operator]
    for words in commands:
        unwrap_queue_command(words, forms)
    if ';' in tokens:
        last = tokens[len(tokens) - tokens[::-1].index(';'):]
        words = unwrap_queue_command(list(itertools.takewhile(lambda token: token not in operators, last)))
        if not words or os.path.basename(words[0]) not in QUEUE_COMMANDS:
            forms.append('a ";"')
    return [form for form in ('a pipe', 'an OR-list (||)', 'a ";"') if form in forms]


def unwrap_queue_command(words: list[str], forms: list[str] | None = None) -> list[str]:
    """
    Return the terminal command after removing queue wrappers and inspecting SSH remote shell lists.

    Args:
        words (list[str]): The words of a simple command.
        forms (list[str], optional): Append forms that can hide a failure in an SSH remote command to this list.

    Returns:
        list[str]: The words of the terminal command the wrappers run.
    """
    words = list(itertools.dropwhile(lambda word: re.match(r'[A-Za-z_]\w*=', word), words))
    while words and os.path.basename(words[0]) in QUEUE_COMMAND_WRAPPERS:
        wrapper, words = os.path.basename(words[0]), words[1:]
        while words and (words[0].startswith('-') or wrapper == 'env' and re.match(r'[A-Za-z_]\w*=', words[0])):
            words = words[2:] if words[0] in QUEUE_COMMAND_WRAPPERS[wrapper] else words[1:]
        if wrapper in ('timeout', 'ssh'):
            words = words[1:]
        if wrapper == 'ssh':
            remote_command = ' '.join(words)
            if forms is not None:
                forms.extend(hidden_failure_forms(remote_command))
            lexer = shlex.shlex(remote_command, posix=True, punctuation_chars=SHELL_OPERATOR_CHARS)
            lexer.whitespace_split = True
            lexer.commenters = ''
            try:
                words = list(lexer)
            except ValueError:
                return []
            while words and words[-1] == ';':
                words.pop()
            if ';' in words:
                words = words[len(words) - words[::-1].index(';'):]
            commands = [unwrap_queue_command(list(group)) for operator, group in
                        itertools.groupby(words, key=lambda word: not word.strip(SHELL_OPERATOR_CHARS))
                        if not operator]
            words = next((command for command in commands if command and os.path.basename(command[0]) in QUEUE_COMMANDS),
                         commands[0] if commands else [])
    return words


def exception_summary_line(exception: BaseException, max_length: int = 300) -> str:
    """
    Summarize an exception in one line for a record: the first non-empty line of its message,
    or its type name when the message is empty, cut to ``max_length`` characters.

    Args:
        exception (BaseException): The exception to summarize.
        max_length (int, optional): The maximal length of the line.

    Returns:
        str: The one-line summary.
    """
    lines = [line.strip() for line in str(exception).splitlines() if line.strip()]
    line = lines[0] if lines else type(exception).__name__
    return line if len(line) <= max_length else line[:max_length - 3] + '...'


def tsg_method_matches_adapter(method: str | None, job_adapter: str | None) -> bool:
    """
    Determine whether a ``TSGuess.method`` was produced by a given TS-search adapter.

    The two spellings differ (e.g. the ``xtb_gsm`` adapter labels its guesses ``'xTB-GSM'``,
    ``kinbot`` labels them ``'KinBot'`` or ``'KinBot-UMA'``), so both strings are lower-cased
    and stripped of ``'-'`` and ``'_'`` before testing for containment.

    Args:
        method (str, optional): The ``TSGuess.method`` string.
        job_adapter (str, optional): The TS-search job adapter name.

    Returns:
        bool: Whether the guess was produced by this adapter.
    """
    if not method or not job_adapter:
        return False

    def normalize(text: str) -> str:
        """Lower-case ``text`` and drop the separators that differ between the two spellings."""
        return text.lower().replace('-', '').replace('_', '')

    return normalize(job_adapter) in normalize(method)


def get_irc_path_progress(irc_points: list[dict] | None,
                          ts_energy: float | None = None,
                          ts_xyz: dict | None = None,
                          ) -> tuple[float, str] | None:
    """
    Measure how far the converged points of an IRC path got from the TS the path started from.

    With ``ts_energy`` and at least one point energy, the measure is the largest drop of a point energy below
    ``ts_energy``, in kJ/mol. Otherwise, it is the largest change of the distance of a TS-bonded atom pair
    (see ``IRC_BONDED_PAIR_TOLERANCE``) from its distance in ``ts_xyz``, in Angstrom.

    Args:
        irc_points (list[dict], optional): The converged IRC points, as ``parser.parse_irc_path()`` returns them.
        ts_energy (float, optional): The electronic energy of the TS in Hartree.
        ts_xyz (dict, optional): The TS geometry.

    Returns:
        tuple[float, str] | None: The measure and its unit, ``'kJ/mol'`` or ``'Angstrom'``, or ``None`` if there
                                  are no points, or nothing to measure them against.
    """
    if not irc_points:
        return None
    energies = [point.get('electronic_energy_hartree') for point in irc_points
                if point.get('electronic_energy_hartree') is not None]
    if ts_energy is not None and energies:
        return float((ts_energy - min(energies)) * E_h_kJmol), 'kJ/mol'
    ts_dmat = xyz_to_dmat(ts_xyz) if ts_xyz is not None else None
    if ts_dmat is None:
        return None
    symbols = ts_xyz['symbols']
    max_distances = np.array([[IRC_BONDED_PAIR_TOLERANCE * get_single_bond_length(symbol_i, symbol_j)
                               for symbol_j in symbols] for symbol_i in symbols])
    bonded = (ts_dmat <= max_distances) & ~np.eye(len(symbols), dtype=bool)
    if not bonded.any():
        return None
    changes = list()
    for point in irc_points:
        point_dmat = xyz_to_dmat(point.get('xyz'))
        if point_dmat is not None and point_dmat.shape == ts_dmat.shape:
            changes.append(float(np.max(np.abs(point_dmat - ts_dmat)[bonded])))
    return (max(changes), 'Angstrom') if changes else None


def irc_path_got_far_enough(progress: tuple[float, str] | None) -> bool:
    """
    Determine whether an IRC path got far enough from its TS for its last converged point to be an IRC endpoint.

    Args:
        progress (tuple[float, str], optional): The measure ``get_irc_path_progress()`` returns.

    Returns:
        bool: Whether the measure is at least ``IRC_MIN_ENERGY_DROP`` kJ/mol,
              or more than ``IRC_MIN_ENDPOINT_DISPLACEMENT`` Angstrom.
    """
    if progress is None:
        return False
    value, unit = progress
    return value >= IRC_MIN_ENERGY_DROP if unit == 'kJ/mol' else value > IRC_MIN_ENDPOINT_DISPLACEMENT


def describe_irc_path_progress(progress: tuple[float, str] | None) -> str:
    """
    Describe how far the converged points of an IRC path got from its TS.

    Args:
        progress (tuple[float, str], optional): The measure ``get_irc_path_progress()`` returns.

    Returns:
        str: The description, e.g., ``'got 5.13 kJ/mol below the TS'``.
    """
    if progress is None:
        return 'could not be compared with the TS'
    value, unit = progress
    if unit == 'kJ/mol':
        return f'got {value:.2f} kJ/mol below the TS'
    return f'changed the distance of a TS-bonded atom pair by {value:.3f} Angstrom'


def irc_paths_leave_ts_on_the_same_side(log_path_1: str, log_path_2: str) -> bool:
    """
    Determine whether two IRC paths from one TS start out towards the same side of it.

    The first displacement of each path from the TS is compared in Cartesian coordinates.

    Args:
        log_path_1 (str): The path to the log of the first IRC job.
        log_path_2 (str): The path to the log of the second IRC job.

    Raises:
        ValueError: If either log belongs to an IRC job whose path cannot be read.

    Returns:
        bool: Whether the angle between the two first displacements is at most 90 degrees.
              ``False`` if the two paths cannot be compared, e.g., they start from different TS geometries.
    """
    trajectories = [parser.parse_irc_traj(log_file_path=log_path) for log_path in [log_path_1, log_path_2]]
    if any(trajectory is None or len(trajectory) < 2 for trajectory in trajectories):
        return False
    ts_1, ts_2 = trajectories[0][0], trajectories[1][0]
    if ts_1['symbols'] != ts_2['symbols'] or not almost_equal_coords(ts_1, ts_2):
        return False
    displacements = [(np.array(trajectory[1]['coords']) - np.array(trajectory[0]['coords'])).ravel()
                     for trajectory in trajectories]
    return get_angle(displacements[0], displacements[1]) <= np.pi / 2


def irc_ended_usably(server_status: str | None,
                     ess_status: dict,
                     ts_xyz: dict | None = None,
                     irc_points: list[dict] | None = None,
                     ts_energy: float | None = None,
                     ) -> bool:
    """
    Determine whether an IRC job ended in a way that gives an IRC endpoint.

    It did when the server status is ``done`` and either the ESS status is ``done``, or its converged path got
    far enough from the TS (see ``irc_path_got_far_enough()``). The ESS termination keywords are not considered.

    Args:
        server_status (str, optional): The server status of the job, ``job.job_status[0]``.
        ess_status (dict): The ESS status of the job, ``job.job_status[1]``.
        ts_xyz (dict, optional): The TS geometry the IRC started from.
        irc_points (list[dict], optional): The converged IRC points, as ``parser.parse_irc_path()`` returns them.
        ts_energy (float, optional): The electronic energy in Hartree of the TS the IRC started from.

    Returns:
        bool: Whether the IRC job ended usably.
    """
    if server_status != 'done':
        return False
    if ess_status.get('status') == 'done':
        return True
    return irc_path_got_far_enough(get_irc_path_progress(irc_points=irc_points, ts_energy=ts_energy, ts_xyz=ts_xyz))


def get_conformer_isomorphism_trsh_history(conformers_note: str | None) -> list[str]:
    """
    Recover the conformer isomorphism troubleshooting levels already tried for a species from its
    ``output[label]['conformers']`` entry, in the ``ess_trsh_methods`` form ``trsh_conformer_isomorphism`` reads.
    Only the levels noted after the last replacement of the conformer set count.

    Args:
        conformers_note (str, optional): The species' ``output[label]['conformers']`` entry.

    Returns:
        list[str]: The tried levels, each as ``'conformer <level>'``, in the order they were tried.
    """
    if not isinstance(conformers_note, str):
        return list()
    conformers_note = conformers_note.rsplit(CONFORMER_SET_REPLACED_NOTE, 1)[-1]
    prefix, suffix = CONFORMER_ISOMORPHISM_TRSH_NOTE.split('{level}')
    return [f'conformer {level}' for level in re.findall(f'{re.escape(prefix)}(.+?){re.escape(suffix)}', conformers_note)]


def get_conformer_trsh_levels(jobs) -> list[str]:
    """
    Read the conformer isomorphism troubleshooting levels named by the ``'conformer <level>'`` and
    ``'conf_opt: <level>'`` tags in the ``ess_trsh_methods`` of conformer jobs.

    Args:
        jobs (Iterable[JobAdapter]): The conf_opt jobs.

    Returns:
        list[str]: The levels, de-duplicated, in the order the jobs' tags name them.
    """
    levels = list()
    for job in jobs:
        for method in job.ess_trsh_methods or list():
            if method.startswith(CONFORMER_TRSH_TAG_PREFIXES):
                level = method.split(' ', 1)[1]
                if level not in levels:
                    levels.append(level)
    return levels


def get_respawned_conformer_trsh_methods(ess_trsh_methods: list[str], level: str) -> list[str]:
    """
    Build the ``ess_trsh_methods`` of a conformer that a conformer isomorphism troubleshooting respawn submits
    with no job of its own: the species' troubleshooting history plus the tags of the respawn level.

    Args:
        ess_trsh_methods (list[str]): The species' conformer isomorphism troubleshooting history.
        level (str): The respawn level.

    Returns:
        list[str]: A new list of the tags.
    """
    methods = list(ess_trsh_methods)
    for tag in (f'conformer {level}', f'conf_opt: {level}'):
        if tag not in methods:
            methods.append(tag)
    return methods


def is_conformer_isomorphism_trsh_exhausted(conformers_note: str | None) -> bool:
    """
    Check whether the conformer isomorphism troubleshooting of the species' current conformer set is exhausted,
    reading only the part of its ``output[label]['conformers']`` entry after the last replacement of the set.
    Scoped as ``get_conformer_isomorphism_trsh_history`` is; a change to one applies to the other.

    Args:
        conformers_note (str, optional): The species' ``output[label]['conformers']`` entry.

    Returns:
        bool: Whether the current conformer set is marked exhausted.
    """
    if not isinstance(conformers_note, str):
        return False
    return CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED in conformers_note.rsplit(CONFORMER_SET_REPLACED_NOTE, 1)[-1]


RESTARTABLE_GAUSSIAN_OPT_KEYWORDS = ('MaxOptCycles', 'InternalCoordinateError', 'ZMat', 'OptOrientation', 'SCF',
                                     'no_xqc', 'Unconverged')
GEOMETRY_INDEPENDENT_GAUSSIAN_KEYWORDS = ('Memory', 'GaussianMemoryAllocation', 'CheckFile')
GEOMETRY_INDEPENDENT_QCHEM_KEYWORDS = ('Memory', 'SCF')


class Scheduler(object):
    """
    ARC's Scheduler class. Creates jobs, submits, checks status, troubleshoots.
    Each species in `species_list` has to have a unique label.

    Dictionary structures::

        job_dict = {label_1: {'conf_opt':   {0: Job1,
                                             1: Job2, ...},
                              'conf_sp':    {0: Job1,
                                             1: Job2, ...},
                              'tsg':        {0: Job1,
                                             1: Job2, ...},  # TS guesses
                              'opt':        {job_name1: Job1,
                                             job_name2: Job2, ...},
                              'sp':         {job_name1: Job1,
                                             job_name2: Job2, ...},
                              'freq':       {job_name1: Job1,
                                             job_name2: Job2, ...},
                              'composite':  {job_name1: Job1,
                                             job_name2: Job2, ...},
                              'scan':       {job_name1: Job1,
                                             job_name2: Job2, ...},
                              <job_type>:   {job_name1: Job1,
                                             job_name2: Job2, ...},
                              ...
                              }
                    label_2: {...},
                    }

        output = {label_1: {'job_types': {job_type1: <status1>,  # boolean
                                          job_type2: <status2>,
                                         },
                            'paths': {'geo': <path to geometry optimization output file>,
                                      'freq': <path to freq output file>,
                                      'sp': <path to sp output file>,
                                      'composite': <path to composite output file>,
                                      'irc': [list of two IRC paths],
                                      'stability': <path to wavefunction stability analysis output file>,
                                     },
                            'conformers': <comments>,
                            'isomorphism': <comments>,
                            'convergence': <status>,  # bool | None
                            'restart': <comments>,
                            'info': <comments>,
                            'warnings': <comments>,
                            'errors': <comments>,
                           },
                 label_2: {...},
                 }

    Note:
        The rotor scan dicts are located under Species.rotors_dict

    Args:
        project (str): The project's name. Used for naming the working directory.
        ess_settings (dict): A dictionary of available ESS and a corresponding server list.
        species_list (list): Contains input :ref:`ARCSpecies <species>` objects (both wells and TSs).
        rxn_list (list): Contains input :ref:`ARCReaction <reaction>` objects.
        project_directory (str): Folder path for the project: the input file path or ARC/Projects/project-name.
        composite_method (str, optional): A composite method to use.
        conformer_opt_level (str | dict, optional): The level of theory to use for conformer comparisons.
        conformer_sp_level (str | dict, optional): The level of theory to use for conformer sp jobs.
        opt_level (str | dict, optional): The level of theory to use for geometry optimizations.
        freq_level (str | dict, optional): The level of theory to use for frequency calculations.
        sp_level (str | dict, optional): The level of theory to use for single point energy calculations.
        scan_level (str | dict, optional): The level of theory to use for torsion scans.
        ts_guess_level (str | dict, optional): The level of theory to use for TS guess comparisons.
        irc_level (str | dict, optional): The level of theory to use for IRC calculations.
        orbitals_level (str | dict, optional): The level of theory to use for calculating MOs (for plotting).
        adaptive_levels (dict, optional): A dictionary of levels of theory for ranges of the number of heavy atoms
                                          in the species. Keys are tuples of (min_num_atoms, max_num_atoms),
                                          values are dictionaries with job type tuples as keys and levels of theory
                                          as values. 'inf' is accepted in max_num_atoms
        job_types (dict, optional): A dictionary of job types to execute. Keys are job types, values are boolean.
        bath_gas (str, optional): A bath gas. Currently used in OneDMin to calc L-J parameters.
                                  Allowed values are He, Ne, Ar, Kr, H2, N2, O2.
        restart_dict (dict, optional): A restart dictionary parsed from a YAML restart file.
        max_job_time (float, optional): The maximal allowed job time on the server in hours (can be fractional).
        allow_nonisomorphic_2d (bool, optional): Whether to optimize species even if they do not have a 3D conformer
                                                 that is isomorphic to the 2D graph representation.
        memory (float, optional): The total allocated job memory in GB (14 by default).
        testing (bool, optional): Used for internal ARC testing (generating the object w/o executing it).
        dont_gen_confs (list, optional): A list of species labels for which conformer jobs were loaded from a restart
                                         file, or user-requested. Additional conformer generation should be avoided.
        n_confs (int, optional): The number of lowest force field conformers to consider.
        e_confs (float, optional): The energy threshold in kJ/mol above the lowest energy conformer below which
                                   force field conformers are considered.
        fine_only (bool): If ``True`` ARC will not run optimization jobs without ``fine=True``.
        kinetics_adapter (str, optional): The statmech software to use for kinetic rate coefficient calculations.
        freq_scale_factor (float, optional): The harmonic frequencies scaling factor.
        trsh_ess_jobs (bool, optional): Whether to attempt troubleshooting failed ESS jobs. Default is ``True``.
        trsh_rotors (bool, optional): Whether to attempt troubleshooting failed rotor scan jobs. Default is ``True``.
        ts_adapters (list, optional): Entries represent different TS adapters.
        report_e_elect (bool, optional): Whether to report electronic energy. Default is ``False``.
        skip_nmd (bool, optional): Whether to skip normal mode displacement check. Default is ``False``.
        output (dict, optional): Output dictionary with status per job type and final QM file paths for all species.

    Attributes:
        project (str): The project's name. Used for naming the working directory.
        servers (list): A list of servers used for the present project.
        remote_project_paths (dict): Keys are servers used for the present project, values are the respective
                                     remote paths of the project's directory on that server.
        species_list (list): Contains input :ref:`ARCSpecies <species>` objects (both species and TSs).
        species_dict (dict): Keys are labels, values are :ref:`ARCSpecies <species>` objects.
        rxn_list (list): Contains input :ref:`ARCReaction <reaction>` objects.
        unique_species_labels (list): A list of species labels (checked for duplicates).
        stability_unimplemented_ess (set): ESS names already reported as having no wavefunction stability
                                           analysis implemented in ARC, reported once per ESS per run.
        unbreakable_reference_ess (set): Names of adapters already reported as writing no symmetry-broken
                                         reference, so that an adopted unrestricted reference collapses in
                                         the jobs they compose. Reported once per adapter per run.
        job_dict (dict): A dictionary of all scheduled jobs. Keys are species / TS labels,
                         values are dictionaries where keys are job names (corresponding to
                         'running_jobs' if job is running) and values are the Job objects.
        running_jobs (dict): A dictionary of currently running jobs (a subset of `job_dict`).
                             Keys are species/TS label, values are lists of job names (e.g. 'conformer3', 'opt_a123').
        server_job_ids (list): A list of relevant job IDs currently running on the server.
        completed_job_records (list[dict]): Lightweight per-job cost records (name, type, adapter, server, cores,
                                            run time in seconds, status) accumulated as jobs complete.
                                            Persisted in the restart file and used for output.yml cost metrics.
        output (dict): Output dictionary with status per job type and final QM file paths for all species.
        output_multi_spc (dict): Output dictionary with status per job type of multi-species clusters.
        ess_settings (dict): A dictionary of available ESS and a corresponding server list.
        restart_dict (dict): A restart dictionary parsed from a YAML restart file.
        project_directory (str): Folder path for the project: the input file path or ARC/Projects/project-name.
        save_restart (bool): Whether to start saving a restart file. ``True`` only after all species are loaded
                             (otherwise saves a partial file and may cause loss of information).
        restart_path (str): Path to the `restart.yml` file to be saved.
        max_job_time (float): The maximal allowed job time on the server in hours (can be fractional).
        testing (bool): Used for internal ARC testing (generating the object w/o executing it).
        allow_nonisomorphic_2d (bool): Whether to optimize species even if they do not have a 3D conformer that is
                                       isomorphic to the 2D graph representation.
        dont_gen_confs (list): A list of species labels for which conformer jobs were loaded from a restart file,
                               or user-requested. Additional conformer generation should be avoided for them.
        memory (float): The total allocated job memory in GB (14 by default).
        n_confs (int): The number of lowest force field conformers to consider.
        e_confs (float): The energy threshold in kJ/mol above the lowest energy conformer below which
                         force field conformers are considered.
        job_types (dict): A dictionary of job types to execute. Keys are job types, values are boolean.
        bath_gas (str): A bath gas. Currently used in OneDMin to calc L-J parameters.
                        Allowed values are He, Ne, Ar, Kr, H2, N2, O2.
        composite_method (str): A composite method to use.
        conformer_opt_level (dict): The level of theory to use for conformer comparisons.
        conformer_sp_level (dict): The level of theory to use for conformer sp jobs.
        opt_level (dict): The level of theory to use for geometry optimizations.
        freq_level (dict): The level of theory to use for frequency calculations.
        sp_level (dict): The level of theory to use for single point energy calculations.
        scan_level (dict): The level of theory to use for torsion scans.
        ts_guess_level (dict): The level of theory to use for TS guess comparisons.
        irc_level (dict): The level of theory to use for IRC calculations.
        orbitals_level (dict): The level of theory to use for calculating MOs (for plotting).
        adaptive_levels (dict): A dictionary of levels of theory for ranges of the number of heavy atoms
                                in the species. Keys are tuples of (min_num_atoms, max_num_atoms),
                                values are dictionaries with job type tuples as keys and levels of theory
                                as values. 'inf' is accepted in max_num_atoms
        fine_only (bool): If ``True`` ARC will not run optimization jobs without ``fine=True``.
        kinetics_adapter (str): The statmech software to use for kinetic rate coefficient calculations.
        freq_scale_factor (float): The harmonic frequencies scaling factor.
        trsh_ess_jobs (bool): Whether to attempt troubleshooting failed ESS jobs. Default is ``True``.
        trsh_rotors (bool): Whether to attempt troubleshooting failed rotor scan jobs. Default is ``True``.
        ts_adapters (list): Entries represent different TS adapters.
        report_e_elect (bool): Whether to report electronic energy.
        skip_nmd (bool): Whether to skip normal mode displacement check.
        labels_with_unknown_sp_level (list): The labels of species with a stored sp energy whose level is not known.
        labels_with_no_sp (list): The labels of species that had converged with no sp before a restart asked for it.
    """

    def __init__(self,
                 project: str,
                 ess_settings: dict,
                 species_list: list,
                 project_directory: str,
                 composite_method: Level | None = None,
                 conformer_opt_level: Level | None = None,
                 conformer_sp_level: Level | None = None,
                 opt_level: Level | None = None,
                 freq_level: Level | None = None,
                 sp_level: Level | None = None,
                 scan_level: Level | None = None,
                 ts_guess_level: Level | None = None,
                 irc_level: Level | None = None,
                 orbitals_level: Level | None = None,
                 adaptive_levels: dict | None = None,
                 job_types: dict | None = None,
                 rxn_list: list | None = None,
                 bath_gas: str | None = None,
                 restart_dict: dict | None = None,
                 max_job_time: float | None = None,
                 allow_nonisomorphic_2d: bool | None = False,
                 memory: float | None = None,
                 testing: bool | None = False,
                 dont_gen_confs: list | None = None,
                 n_confs: int | None = 10,
                 e_confs: float | None = 5,
                 fine_only: bool | None = False,
                 trsh_ess_jobs: bool | None = True,
                 trsh_rotors: bool | None = True,
                 rotor_scan_resolution: float | None = None,
                 kinetics_adapter: str = 'arkane',
                 freq_scale_factor: float = 1.0,
                 ts_adapters: list[str] = None,
                 report_e_elect: bool | None = False,
                 skip_nmd: bool | None = False,
                 output: dict | None = None,
                 ) -> None:

        self.project = project
        self.ess_settings = ess_settings
        self.species_list = species_list
        self.project_directory = project_directory

        self.restart_dict = restart_dict
        self.rxn_list = rxn_list if rxn_list is not None else list()
        self.max_job_time = max_job_time or default_job_settings.get('job_time_limit_hrs', 120)
        self.job_dict = dict()
        self.tsg_spawn_in_progress = set()
        self.server_job_ids = list()
        self.queue_query_failures = dict()
        self.job_query_failures = dict()
        self.job_query_failed = False
        self.unlisted_job_running = False
        self.answered_queue_servers = set()
        self.queue_clock = time.monotonic
        self.queue_outage_limit = queue_outage_limit(settings.get('queue_outage_limit_hrs'))
        self.unreadable_queue_servers = dict()
        self.stranded_jobs = dict()
        self.deferred_jobs = dict()
        self.unsubmitted_jobs = list()
        self.completed_incore_jobs = list()
        self.completed_job_records = list()
        self.running_jobs = dict()
        self.allow_nonisomorphic_2d = allow_nonisomorphic_2d
        self.testing = testing
        self.memory = memory or default_job_settings.get('job_total_memory_gb', 14)
        self.bath_gas = bath_gas
        self.adaptive_levels = adaptive_levels
        self.n_confs = n_confs
        self.e_confs = e_confs
        self.dont_gen_confs = dont_gen_confs or list()
        self.job_types = job_types if job_types is not None else default_job_types
        self.fine_only = fine_only
        self.trsh_ess_jobs = trsh_ess_jobs
        self.trsh_rotors = trsh_rotors
        self.rotor_scan_resolution = rotor_scan_resolution
        self.kinetics_adapter = kinetics_adapter
        self.freq_scale_factor = freq_scale_factor
        self.ts_adapters, self.ts_adapters_source, self.absent_ts_adapters = list(), None, dict()
        self.output = output or dict()
        self.output_multi_spc = dict()
        self.report_e_elect = report_e_elect
        self.skip_nmd = skip_nmd

        self.servers = list()
        self.species_dict, self.rxn_dict = dict(), dict()
        for species in self.species_list:
            self.species_dict[species.label] = species
        for rxn in self.rxn_list:
            self.rxn_dict[rxn.index] = rxn
        if self.restart_dict is not None:
            self.output = self.restart_dict['output'] if 'output' in self.restart_dict else dict()
            self.output_multi_spc = self.restart_dict['output_multi_spc'] if 'output_multi_spc' in self.restart_dict else dict()
            self.completed_job_records = self.restart_dict['completed_job_records'] \
                if 'completed_job_records' in self.restart_dict else list()
            if 'running_jobs' in self.restart_dict:
                self.restore_running_jobs()
        self.initialize_output_dict()
        for species in self.species_list:
            if species.edited_state and self.has_ts_results(species):
                species.check_edited_state()
        for species_output in self.output.values():
            if isinstance(species_output, dict):
                species_output.pop('unreadable_queue', None)
                if isinstance(species_output.get('errors'), str):
                    species_output['errors'] = strip_unreadable_queue_errors(species_output['errors'])

        self.restart_path = os.path.join(self.project_directory, 'restart.yml')
        self.running_jobs_snapshot_path = os.path.join(self.project_directory, 'running_jobs.yml')
        self.report_time = time.time()  # init time for reporting status every 1 hr
        self._last_status_payload: dict | None = None
        self.remote_project_paths = dict()
        self.composite_method = composite_method
        self.conformer_opt_level = conformer_opt_level
        self.conformer_sp_level = conformer_sp_level
        self.ts_guess_level = ts_guess_level
        self.opt_level = opt_level
        self.freq_level = freq_level
        self.sp_level = sp_level
        self.scan_level = scan_level
        self.irc_level = irc_level
        self.orbitals_level = orbitals_level
        if getattr(self.sp_level, 'solvation_scheme_level', None) is not None:
            logger.warning(f'The sp level carries the solvation scheme level {self.sp_level.solvation_scheme_level}. '
                           f'ARC computes its solvated and gas-phase single-point energies, but does not apply '
                           f'them to thermo or kinetics.')
        self.unique_species_labels = list()
        self.labels_with_unknown_sp_level = list()
        self.labels_with_no_sp = list()
        self.stability_unimplemented_ess = set()
        self.unbreakable_reference_ess = set()
        self.save_restart = False

        if len(self.rxn_list):
            if self.adaptive_levels is not None:
                self._apply_adaptive_reaction_levels()
            rxn_info_path = self.make_reaction_labels_info_file()
            for rxn in self.rxn_list:
                logger.info('\n\n')
                # 1. Update the ARCReaction object and generate an ARCSpecies object for its TS.
                rxn.r_species, rxn.p_species = list(), list()
                for spc in self.species_list:
                    if spc.label in rxn.reactants:
                        rxn.r_species.append(spc)
                    if spc.label in rxn.products:
                        rxn.p_species.append(spc)
                rxn.check_attributes()
                rxn.check_charge_balance()
                family_text = ''
                if rxn.family is not None:
                    family_text = f'identified as belonging to RMG family {rxn.family}'
                logger.info(f'Considering reaction: {rxn.label}')
                if family_text:
                    logger.info(f'({family_text})')
                rxn.ts_label = rxn.ts_label if rxn.ts_label is not None else f'TS{rxn.index}'
                with open(rxn_info_path, 'a') as f:
                    f.write(f'{rxn.ts_label}: {rxn.label}')
                    if family_text:
                        family_text = f'\n({family_text})'
                        f.write(str(family_text))
                    f.write(str('\n\n'))
                # 2. Create the TS Species object if needed.
                if not any([spc.label == rxn.ts_label for spc in self.species_list]):
                    ts_species = ARCSpecies(
                        is_ts=True,
                        label=rxn.ts_label,
                        rxn_label=rxn.label,
                        rxn_index=rxn.index,
                        multiplicity=rxn.multiplicity,
                        charge=rxn.charge,
                        compute_thermo=False,
                        ts_number=rxn.index,
                        preserve_param_in_scan=rxn.preserve_param_in_scan,
                    )
                    ts_species.number_of_atoms = sum(reactant.number_of_atoms for reactant in rxn.r_species)
                    self.species_list.append(ts_species)
                    self.species_dict[ts_species.label] = ts_species
                    self.initialize_output_dict(ts_species.label)
                else:
                    # The TS species was already loaded from a restart dict or an Arkane YAML file.
                    ts_species = None
                    for spc in self.species_list:
                        if spc.label == rxn.ts_label:
                            ts_species = spc
                            if ts_species.rxn_label is None:
                                ts_species.rxn_label = rxn.label
                            if ts_species.rxn_index is None:
                                ts_species.rxn_index = rxn.index
                            if ts_species.yml_path is None:
                                electrons = [reactant.get_number_of_electrons() for reactant
                                             in rxn.get_reactants_and_products(return_copies=False)[0]]
                                n_electrons = sum(electrons) if electrons and None not in electrons else None
                                ts_species.take_state_of_reaction(rxn.charge, rxn.multiplicity, rxn.label,
                                                                  n_electrons=n_electrons,
                                                                  has_results=self.has_ts_results(ts_species))
                            break
                if ts_species is None:
                    raise SchedulerError(f'Could not identify a TS species for {rxn}')
                rxn.ts_species = ts_species
                # 3. Generate TSGuess objects for all methods, start with the user guesses
                for i, user_guess in enumerate(rxn.ts_xyz_guess):  # This is a list of user guesses, could be empty.
                    ts_species.append_ts_guess(
                        TSGuess(method=f'user guess {i}',
                                xyz=user_guess,
                                success=True,
                                project_directory=self.project_directory,
                                )
                    )
                rxn.check_atom_balance()
                rxn.check_done_opt_r_n_p()
            for rxn in self.rxn_list:
                ts_species = rxn.ts_species
                if (ts_species.ts_guesses or ts_species.get_xyz(generate=False)) \
                        and ts_species.yml_path is None and 'multiplicity' in ts_species.deduced_state \
                        and 'multiplicity' not in ts_species.state_sources:
                    raise SpeciesError(f'The multiplicity of the reaction {rxn.label} cannot be determined, and none '
                                       f'was given for its TS {ts_species.label}. Give the multiplicity of '
                                       f'{ts_species.label} or of the reaction.')
            logger.info('\n\n')
        self.resolve_ts_adapters(ts_adapters)

        for species in self.species_list:
            if species.is_ts and species.multiplicity is None and species.rxn_label is None:
                raise SpeciesError(f'Specify the multiplicity of {species.label}: it has no reaction and no xyz.')
            if 'charge' in species.deduced_state or species.edited_state:
                species.check_multiplicity_parity()
                species.edited_state = dict()
        for species in self.species_list:
            if not isinstance(species, ARCSpecies):
                raise SpeciesError(f"Each species in 'species_list' must be an ARCSpecies object. "
                                   f"Got type {type(species)} for {species.label}")
            if species.label in self.unique_species_labels:
                raise SpeciesError(f"Each species in 'species_list' has to have a unique label. "
                                   f"Label of species {species.label} is not unique.")
            if species.mol is None and not species.is_ts:
                # we'll attempt to infer .mol for a TS after we attain xyz for it
                # for a non-TS, this attribute should already be set by this point
                self.output[species.label]['errors'] = 'Could not infer a 2D graph (a .mol species attribute); '
            if species.multi_species is None:
                self.unique_species_labels.append(species.label)
            elif species.multi_species not in self.unique_species_labels:
                self.unique_species_labels.append(species.multi_species)
            if self._does_output_dict_contain_info() and species.label in list(self.output.keys()):
                self.output[species.label]['restart'] += f'Restarted ARC at {datetime.datetime.now()}; '
            if species.label not in self.job_dict:
                self.job_dict[species.label] = dict()
            if species.yml_path is None:
                # Evaluated before determine_rotors(), which adds never-scanned rotors to any species whose
                # restored number_of_rotors is 0; asking afterwards would re-scan every converged species.
                restored_rotor_scans_owed = self.rotor_scans_pending_on_restart(species, include_failed=False)
                if self.job_types['rotors'] and (not species.number_of_rotors or species.is_ts) \
                        and species.rotors_dict is not None:
                    # if species.rotors_dict is None, it means the species is marked to not spawn rotor scans
                    species.determine_rotors(reaction=self.rxn_dict.get(species.rxn_index))
                    if species.is_ts:
                        self.cancel_reactive_ring_scan_jobs(label=species.label)
                if not self.job_types['opt'] and species.final_xyz is not None:
                    # opt wasn't asked for, and it's not needed, declare it as converged
                    self.output[species.label]['job_types']['opt'] = True
                if not self.job_types['conf_opt'] and len(species.conformers) == 1:
                    # conformers opt weren't asked for, assign initial_xyz
                    species.initial_xyz = species.conformers[0]
                if species.label not in self.running_jobs:
                    self.running_jobs[species.label if not species.multi_species else species.multi_species] = list()
                had_converged = bool(self.output[species.label]['convergence'])
                only_sp_is_owed = self.drop_sp_at_another_level(species.label) and had_converged
                if self.output[species.label]['convergence']:
                    # A converged species is scheduled no further, except for a rotor that was never scanned.
                    if restored_rotor_scans_owed:
                        self.run_scan_jobs(species.label)
                    continue
                if species.is_monoatomic():
                    if species.final_xyz is None:
                        # Monoatomic species skip opt, so promote the best available xyz to final_xyz
                        # now — otherwise reaction.done_opt_r_n_p stays False and TS spawning never fires.
                        species.final_xyz = species.get_xyz(generate=True)
                    if not self.output[species.label]['job_types']['sp'] \
                            and not self.output[species.label]['job_types']['composite'] \
                            and 'sp' not in list(self.job_dict[species.label].keys()) \
                            and 'composite' not in list(self.job_dict[species.label].keys()):
                        # No need to run opt/freq jobs for a monoatomic species, only run sp (or composite if relevant)
                        if self.composite_method:
                            self.run_composite_job(species.label)
                        else:
                            self.run_sp_job(label=species.label)
                        if self.job_types['onedmin'] and not only_sp_is_owed:
                            self.run_onedmin_job(species.label)
                elif species.get_xyz(generate=False) and not self.job_types['conf_opt'] and not self.job_types['opt'] \
                        and species.irc_label is None:
                    if self.job_types['freq'] and not (only_sp_is_owed and self.output[species.label]['paths']['freq']):
                        self.run_freq_job(species.label)
                    if self.job_types['sp'] and not self.is_solvation_scheme_sp(species.label):
                        self.run_sp_job(species.label)
                    if self.job_types['rotors'] and (restored_rotor_scans_owed or not only_sp_is_owed):
                        if not self.job_types['opt']:
                            self.run_scan_jobs(species.label)

                elif ((species.initial_xyz is not None or species.final_xyz is not None)
                        or species.is_ts and species.rxn_label is None) and not self.testing:
                    # For restarting purposes: check before running jobs whether they were already terminated
                    # (check self.output) or whether they are "currently running" (check self.job_dict)
                    # This section takes care of restarting a Species (including a TS), but does not
                    # deal with conformers nor with ts_guesses
                    if self.composite_method:
                        # composite-related restart
                        if not self.output[species.label]['job_types']['composite'] \
                                and 'composite' not in list(self.job_dict[species.label].keys())\
                                and not os.path.isfile(self.output[species.label]['paths']['geo']):
                            # doing composite; composite hasn't finished and is not running; spawn composite
                            self.run_composite_job(species.label)
                        elif 'composite' not in list(self.job_dict[species.label].keys()) \
                                and species.irc_label is None:
                            # composite is done; do other jobs
                            if not self.output[species.label]['job_types']['freq'] \
                                    and 'freq' not in list(self.job_dict[species.label].keys()) \
                                    and (species.is_ts or species.number_of_atoms > 1):
                                self.run_freq_job(species.label)
                            if self.job_types['rotors']:
                                self.run_scan_jobs(species.label)
                    else:
                        # non-composite-related restart
                        if ('opt' not in self.job_dict[species.label].keys() and not self.job_types['fine']) or \
                                (self.job_types['fine'] and 'opt' not in list(self.job_dict[species.label].keys())
                                 and 'fine' not in list(self.job_dict[species.label].keys())):
                            # opt/fine isn't running
                            if not self.output[species.label]['paths']['geo'] and self.job_types['opt']:
                                # opt/fine hasn't finished (and isn't running), so run it
                                self.run_opt_job(species.label, fine=self.fine_only)
                        if self.output[species.label]['paths']['geo'] and 'sp' not in self.job_dict[species.label].keys() \
                                and not self.output[species.label]['paths']['sp'] and self.job_types['sp'] \
                                and (species.irc_label is None or species.is_ts):
                            self.run_sp_job(species.label)
                        if self.output[species.label]['paths']['geo'] and 'freq' not in self.job_dict[species.label].keys() \
                                and not self.output[species.label]['paths']['freq'] and self.job_types['freq'] \
                                and (species.is_ts or species.number_of_atoms > 1) and species.irc_label is None:
                            self.run_freq_job(species.label)
                        if restored_rotor_scans_owed if only_sp_is_owed \
                                else self.rotor_scans_pending_on_restart(species):
                            # Additional restart-related checks are performed within run_scan_jobs().
                            self.run_scan_jobs(species.label)
                if self.is_solvation_scheme_sp(species.label):
                    # ARC may have stopped after the main sp was done and before both scheme sps were spawned
                    self.spawn_solvation_scheme_sps(species.label)
            else:
                # Species is loaded from an Arkane YAML file (no need to execute any job)
                self.output[species.label]['convergence'] = True
                self.output[species.label]['info'] += 'Loaded from an Arkane YAML file; '
                if species.is_ts:
                    # This is a TS loaded from a YAML file
                    species.ts_conf_spawned = True
        # Pipe mode: coordinator manages run lifecycle, planner handles family routing
        self.pipe_coordinator = PipeCoordinator(self)
        self.pipe_planner = PipePlanner(self, self.pipe_coordinator)
        # Backward-compatible alias to coordinator-owned state.
        # ``active_pipes`` is owned and mutated by ``PipeCoordinator``; this alias
        # exists so that scheduler-level loop conditions (``while ... or self.active_pipes``)
        # and logging can reference it directly without going through the coordinator.
        self.active_pipes = self.pipe_coordinator.active_pipes
        # Deferred pipe batching accumulators — flushed once per main-loop iteration.
        self._pending_pipe_sp: set = set()          # species labels
        self._pending_pipe_freq: set = set()        # species labels
        self._pending_pipe_irc: set = set()         # (label, direction) tuples
        self._pending_pipe_conf_sp: dict = dict()   # {label: set of conformer indices}

        self.save_restart = True
        self.timer = True
        self.warn_on_piped_queue_commands()
        if not self.testing:
            self.schedule_jobs()

    def cancel_reactive_ring_scan_jobs(self, label: str) -> None:
        """
        Cancel the running scan and directed scan jobs of a TS whose rotor is a reactive-ring rejection,
        e.g., jobs restored from a restart file whose rotor the reactive-ring check rejected after the restart.
        Each such job is removed from ``running_jobs``, ``unsubmitted_jobs`` and ``job_dict``, and a queue job with
        a job ID is deleted from the server. A delete command that fails is logged as a warning.

        Args:
            label (str): The TS label.
        """
        rotors_dict = self.species_dict[label].rotors_dict or dict()
        for job_type in ['scan', 'directed_scan']:
            jobs = self.job_dict.get(label, dict()).get(job_type, dict())
            for job_name, job in list(jobs.items()):
                if job_name not in self.running_jobs.get(label, list()):
                    continue
                rotor = rotors_dict.get(job.rotor_index)
                if rotor is None or not is_reactive_ring_rejection(rotor):
                    continue
                logger.info(f"Cancelling job {job_name} of {label}: the torsion of rotor {rotor.get('pivots')} "
                            f"lies in the reactive ring of the TS.")
                self.unsubmitted_jobs = [(queued_label, queued) for queued_label, queued in self.unsubmitted_jobs
                                         if queued is not job]
                if job.execution_type != 'incore' and job.job_id is not None:
                    try:
                        job.delete()
                    except Exception as e:
                        logger.warning(f'Could not delete job {job_name} ({job.job_id}) of {label} on {job.server}: '
                                       f'{e}. It may still be running there.')
                self.running_jobs[label].remove(job_name)
                del jobs[job_name]

    def rotor_scans_pending_on_restart(self, species: ARCSpecies, include_failed: bool = True) -> bool:
        """
        Whether the restart loop still owes ``species`` a rotor scan spawn.

        A rotor is owed if it was never scanned (no result and no scan_path, e.g., added to restart.yml by hand)
        and no pipe worker currently holds it, or, if ``include_failed``, if its scan failed without an
        invalidation reason. IRC endpoint species (non-TS species with an ``irc_label``) are never owed a scan.

        Args:
            species (ARCSpecies): The species being restarted.
            include_failed (bool, optional): Whether a failed, non-invalidated rotor counts as owed.

        Returns:
            bool: Whether ``run_scan_jobs()`` should be called for this species.
        """
        if not self.output[species.label]['paths']['geo'] or not self.job_types['rotors'] \
                or (species.irc_label is not None and not species.is_ts) or species.rotors_dict is None:
            return False
        return any((include_failed and rotor_dict['success'] is False and not rotor_dict['invalidation_reason'])
                   or (rotor_dict['success'] is None and not rotor_dict['scan_path']
                       and not self.rotor_scan_owed_to_a_pipe_run(species, rotor_index))
                   for rotor_index, rotor_dict in species.rotors_dict.items())

    def rotor_scan_owed_to_a_pipe_run(self, species: ARCSpecies, rotor_index: int) -> bool:
        """
        Whether a pipe worker from a previous session currently holds this rotor's scan under a live lease.

        Pipe runs are not reloaded on restart, so this reads the rotor's task state from the pipe run's
        staging directory. Only a CLAIMED or RUNNING task whose lease has not expired counts. A pending,
        orphaned, terminal, or unreadable task does not, since no session will ingest its results.
        A task stamped with a TS guess other than the species' current one does not either.
        Neither does a task cancelled since its geometry was replaced.

        Args:
            species (ARCSpecies): The species being restarted.
            rotor_index (int): The rotor's index in ``species.rotors_dict``.

        Returns:
            bool: Whether a live pipe worker holds this rotor's scan.
        """
        task_id = rotor_scan_1d_task_id(species.label, rotor_index)
        task_dirs = glob.glob(os.path.join(self.project_directory, 'calcs',
                                           'TSs' if species.is_ts else 'Species', species.label,
                                           f'pipe_{ROTOR_SCAN_1D_TASK_FAMILY}_*', 'tasks', task_id))
        now = time.time()
        for task_dir in task_dirs:
            pipe_root = os.path.dirname(os.path.dirname(task_dir))
            try:
                state = read_task_state(pipe_root, task_id)
                spec = read_task_spec(pipe_root, task_id)
            except (OSError, ValueError, KeyError) as e:
                logger.warning(f'Could not read pipe task {task_id} under {pipe_root}: {e}')
                continue
            if is_stale_ts_task(spec, {species.label: species}):
                continue
            if state.status in (TaskState.CLAIMED.value, TaskState.RUNNING.value) \
                    and state.lease_expires_at is not None and state.lease_expires_at > now:
                logger.info(f'Rotor {rotor_index} of {species.label} is {state.status} in the pipe run at '
                            f'{pipe_root}; not spawning a standalone scan for it on restart.')
                return True
        return False

    def warn_on_piped_queue_commands(self) -> None:
        """
        Log one warning per server this run uses whose ``check_status_command`` can hide the queue command's exit
        status.

        ARC judges a queue query by the exit status of the whole command. The check warns on three forms:

        - a pipe (``|``): a pipeline exits with its last command's status. A filter such as ``grep`` exits non-zero on
          an empty queue, which ARC reads as an unreadable queue. A command such as ``tail`` or ``awk`` exits 0 when
          the queue command failed, which ARC reads as an empty queue.
        - an OR-list (``||``), e.g., ``squeue -u $USER || true`` or ``... || echo``: it exits 0 when the queue command
          failed.
        - a ``;`` list whose last command is not the queue command, e.g., ``qstat -u $USER; true``: the list exits
          with the status of its last command. A list that ends with the queue command, as in
          ``export SGE_ROOT=/opt/sge; qstat -u $USER`` or ``module load slurm; squeue -u $USER``, is not warned about.

        The check splits the command into words and operators as the shell does (see ``hidden_failure_forms()``), so
        a ``|`` or ``;`` inside an ordinary quoted argument is not warned about. A quoted SSH remote command is
        parsed as a shell command, so its pipes, OR-lists and failure-hiding ``;`` lists are warned about too.
        The check does not catch a failure hidden elsewhere: in a wrapper script, a shell function or alias,
        a command substitution, a newline, or an ``exit 0``. An ``&&``-list is not warned about, since it exits
        non-zero once the queue command fails.
        """
        servers = list(self.servers)
        for server_list in self.ess_settings.values():
            for server in [server_list] if isinstance(server_list, str) else server_list:
                if server not in servers:
                    servers.append(server)
        for server in servers:
            cluster_soft = settings['servers'].get(server, dict()).get('cluster_soft')
            command = settings['check_status_command'].get(cluster_soft) or ''
            forms = hidden_failure_forms(command)
            if forms:
                logger.warning(f'The check_status_command of server {server} contains {" and ".join(forms)}: '
                               f'{command}\n'
                               f'ARC reads the exit status of the whole command, which is that of its last command. '
                               f'A filter such as grep exits non-zero on an empty queue, which reads as an outage, '
                               f'so finished jobs stay running until queue_outage_limit_hrs and are then stranded. '
                               f'A pipe into tail or awk, "|| true", "|| echo" or "; true" exits 0 when the queue '
                               f'command fails, which reads as an empty queue, so ARC ends every job it tracks '
                               f'there. Use a bare queue command, or a ";" list that ends with it, such as '
                               f'"export SGE_ROOT=/opt/sge; qstat -u $USER".')

    def has_pending_pipe_work(self, label: str) -> bool:
        """
        Whether a species still has work queued for, or running in, a pipe run.

        A species whose jobs were routed to pipe mode holds no entries in ``running_jobs``, so an
        empty entry does not mean that species is finished. It must be kept until its pipe work
        terminates: dropping it leaves ``check_all_done()`` unreachable for that species, because
        the main loop only reaches it through ``running_jobs``. The species would then never be
        marked as converged even once every one of its piped jobs had succeeded.

        Args:
            label (str): The species label.

        Returns:
            bool: ``True`` if any pending batch or active pipe run still holds this species.
        """
        return (label in self._pending_pipe_sp
                or label in self._pending_pipe_freq
                or any(lbl == label for lbl, _ in self._pending_pipe_irc)
                or label in self._pending_pipe_conf_sp
                or any(label in {t.owner_key for t in p.tasks}
                       for p in self.active_pipes.values()))

    def flush_pending_pipe_batches(self) -> None:
        """
        Attempt to submit accumulated deferred pipe batches for SP, freq, IRC, and conf_sp.

        For each family:
          1. Snapshot and clear the pending set.
          2. Ask the planner for the handled subset.
          3. Fall back to per-job submission for the unhandled remainder.

        Called once per main-loop iteration, after all newly-ready work has been
        discovered and before the loop sleeps.
        """
        self._flush_pending_pipe_sp()
        self._flush_pending_pipe_freq()
        self._flush_pending_pipe_irc()
        self._flush_pending_pipe_conf_sp()

    def _flush_pending_pipe_sp(self) -> None:
        """
        Flush pending species SP jobs through planner or fallback.

        A batch runs at ``self.sp_level``, so a species with another adaptive sp level is submitted individually.
        So is an MRCI or RS2 sp, since only ``run_sp_job()`` spawns the CCSD job that precedes it.
        """
        if not self._pending_pipe_sp:
            return
        pending = set(self._pending_pipe_sp)
        self._pending_pipe_sp.clear()
        individual = set()
        for label in pending:
            level = self.get_job_level(label, self.sp_level, 'sp')
            if self.sp_reuses_opt_output(label) or level != self.sp_level \
                    or level is not None and ('mrci' in level.method or 'rs2' in level.method):
                individual.add(label)
        batch = sorted(pending - individual)
        piped = self.pipe_planner.try_pipe_species_sp(batch) if batch else set()
        for label in sorted(pending - piped):
            self.run_sp_job(label)

    def _flush_pending_pipe_freq(self) -> None:
        """Flush pending species freq jobs through planner or fallback."""
        if not self._pending_pipe_freq:
            return
        pending = set(self._pending_pipe_freq)
        self._pending_pipe_freq.clear()
        piped = self.pipe_planner.try_pipe_species_freq(sorted(pending))
        for label in sorted(pending - piped):
            self.run_freq_job(label)

    def _flush_pending_pipe_irc(self) -> None:
        """Flush pending IRC jobs through planner or fallback."""
        if not self._pending_pipe_irc:
            return
        pending = set(self._pending_pipe_irc)
        self._pending_pipe_irc.clear()
        piped = self.pipe_planner.try_pipe_irc(sorted(pending))
        for label, direction in sorted(pending - piped):
            self.run_irc_job(label=label, irc_direction=direction)

    def _flush_pending_pipe_conf_sp(self) -> None:
        """Flush pending conformer SP jobs through planner or fallback."""
        if not self._pending_pipe_conf_sp:
            return
        pending = dict(self._pending_pipe_conf_sp)
        self._pending_pipe_conf_sp.clear()
        for label in sorted(pending):
            conformer_indices = pending[label]
            conformer_sp_level = self.get_conformer_sp_level(label)
            if conformer_sp_level != self.conformer_sp_level or self.lacks_active_space(label, conformer_sp_level):
                piped = set()
            else:
                try:
                    piped = self.pipe_planner.try_pipe_conf_sp(label, sorted(conformer_indices))
                except Exception as e:
                    logger.warning(f'Could not route the conf_sp jobs of {label} to pipe mode '
                                   f'({exception_summary_line(e)}); '
                                   f'submitting them as individual jobs.')
                    piped = set()
            for i in sorted(conformer_indices - piped):
                self.run_sp_job(label=label, level=self.conformer_sp_level, conformer=i)

    def schedule_jobs(self):
        """
        The main job scheduling block

        A species whose post-optimization work was held for a wavefunction stability verdict is
        released here when no analysis of its is still running, which is the state a run resumed
        after its analysis ended leaves behind: the job it was waiting on is gone, so nothing else
        would reach ``spawn_post_stability_jobs`` for it and the species would hold that work for
        the rest of the run. A verdict recorded before the interruption still decides what the
        release does, and one that never arrived releases the held jobs unchanged.
        """
        self.release_held_stability_work()
        self.submit_unsubmitted_jobs()
        for species in self.species_dict.values():
            if not species.is_ts and not self.has_running_conformer_jobs(species.label) \
                    and self.resume_idle_conformer_isomorphism_trsh(species.label):
                continue
            if species.initial_xyz is None and species.final_xyz is None and species.conformers \
                    and any([e is not None for e in species.conformer_energies]) \
                    and not self.has_running_conformer_jobs(species.label):
                # The species has no xyz, but has conformers and at least one of the conformers has energy.
                self.determine_most_stable_conformer(species.label)
                if species.initial_xyz is not None:
                    if self.composite_method:
                        self.run_composite_job(species.label)
                    else:
                        self.run_opt_job(species.label, fine=self.fine_only)
        self.run_conformer_jobs()
        self.spawn_ts_jobs()  # If all reactants/products are already known (Arkane yml or restart), spawn TS searches.
        while self.running_jobs != {} or self.active_pipes or self.unsubmitted_jobs \
                or self._pending_pipe_sp or self._pending_pipe_freq \
                or self._pending_pipe_irc or self._pending_pipe_conf_sp:
            self.timer = True
            self.job_query_failed = False
            self.unlisted_job_running = False
            self.strand_unreadable_queue_jobs()
            self.submit_unsubmitted_jobs()
            self.get_server_job_ids()
            self.get_completed_incore_jobs()
            for label in self.unique_species_labels:
                if label in self.output and self.output[label]['convergence'] is False:
                    # Skip unconverged species.
                    if label in self.running_jobs:
                        del self.running_jobs[label]
                    continue
                # Look for completed jobs and decide what jobs to run next.
                if label not in self.running_jobs.keys():
                    continue
                job_list = self.running_jobs[label]
                for job_name in job_list:
                    if 'conf' in job_name:
                        i = get_i_from_job_name(job_name)
                        job = self.job_dict[label]['conf_opt'][i] if 'conf_opt' in job_name \
                            else self.job_dict[label]['conf_sp'][i]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            # this is a completed conformer job
                            successful_server_termination = self.end_job(job=job, label=label, job_name=job_name)
                            if successful_server_termination:
                                troubleshooting_conformer = self.parse_conformer(job=job, label=label, i=i)
                                if 'conf_opt' in job_name and self.job_types['conf_sp'] \
                                        and self.conformer_sp_level != self.conformer_opt_level \
                                        and not troubleshooting_conformer:
                                    # Accumulate for deferred pipe batching of conf_sp.
                                    self._pending_pipe_conf_sp.setdefault(label, set()).add(i)
                                if troubleshooting_conformer:
                                    # Only break if other conformer jobs are still in flight.
                                    # When the last conformer exhausts troubleshooting without
                                    # converging, we must fall through to the "all done" check
                                    # below so it can call determine_most_likely_ts_conformer
                                    # on the conformers that already succeeded — otherwise ARC
                                    # mistakenly concludes no TS guess converged.
                                    if any(is_conformer_job(j) for j in self.unfinished_job_names(label)):
                                        break
                            # Just terminated a conformer job.
                            # Are there additional conformer jobs currently running for this species?
                            # Note: end_job already removed the current job from running_jobs,
                            # so we don't need to exclude job_name.
                            for spec_jobs in self.unfinished_job_names(label):
                                if 'conf_opt' in spec_jobs or 'conf_sp' in spec_jobs:
                                    break
                            else:
                                # All conformer jobs terminated.
                                # Check isomorphism and run opt on most stable conformer geometry.
                                logger.info(f'\nConformer jobs for {label} successfully terminated.\n')
                                if self.species_dict[label].is_ts:
                                    self.determine_most_likely_ts_conformer(label)
                                elif label not in self._pending_pipe_conf_sp:
                                    self.determine_most_stable_conformer(label, sp_flag=True if self.job_types['conf_sp'] else False)  # also checks isomorphism
                                if self.species_dict[label].initial_xyz is not None \
                                        and not self.has_running_conformer_jobs(label) \
                                        and (self.species_dict[label].is_ts or label not in self._pending_pipe_conf_sp):
                                    # if initial_xyz is None, then we're probably troubleshooting conformers, don't opt
                                    if not self.composite_method:
                                        self.run_opt_job(label, fine=self.fine_only)
                                    else:
                                        self.run_composite_job(label)
                            self.timer = False
                            break
                    if 'tsg' in job_name:
                        job = self.job_dict[label]['tsg'][get_i_from_job_name(job_name)]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            self.process_completed_tsg_job(job=job, label=label, job_name=job_name)
                            self.timer = False
                            break
                    elif 'opt' in job_name and 'conf_opt' not in job_name:
                        # val is 'opt1', 'opt2', etc., or 'optfreq1', optfreq2', etc.
                        job = self.job_dict[label]['opt'][job_name]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            successful_server_termination = self.end_job(job=job, label=label, job_name=job_name)
                            if successful_server_termination:
                                multi_species = any(spc.multi_species == label for spc in self.species_list)
                                if multi_species:
                                    self.multi_species_path_dict = plotter.make_multi_species_output_file(species_list=self.species_list,
                                                                                                          label=label, 
                                                                                                          path=job.local_path_to_xyz or job.local_path_to_output_file)
                                success = self.parse_opt_geo(label=label, job=job)
                                if success:
                                    if not self.job_types['sp']:
                                        self.parse_opt_e_elect(label=label, job=job)
                                    self.spawn_post_opt_jobs(label=label, job_name=job_name)
                                if multi_species:
                                    plotter.delete_multi_species_output_file(species_list=self.species_list,
                                                                             label=label, 
                                                                             multi_species_path_dict=self.multi_species_path_dict
                                                                             )
                            self.timer = False
                            break
                    elif 'freq' in job_name:
                        # this is NOT an 'optfreq' job
                        job = self.job_dict[label]['freq'][job_name]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            successful_server_termination = self.end_job(job=job, label=label, job_name=job_name)
                            if successful_server_termination:
                                self.check_freq_job(label=label, job=job)
                            self.timer = False
                            break
                    elif 'sp' in job_name and 'conf_sp' not in job_name:
                        job = self.job_dict[label]['sp'][job_name]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            successful_server_termination = self.end_job(job=job, label=label, job_name=job_name)
                            if successful_server_termination:
                                self.check_sp_job(label=label, job=job)
                            self.timer = False
                            break
                    elif 'composite' in job_name:
                        job = self.job_dict[label]['composite'][job_name]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            successful_server_termination = self.end_job(job=job, label=label, job_name=job_name)
                            if successful_server_termination:
                                success = self.parse_composite_geo(label=label, job=job)
                                if success:
                                    self.spawn_post_opt_jobs(label=label, job_name=job_name)
                            self.timer = False
                            break
                    elif 'directed_scan' in job_name:
                        job = self.job_dict[label]['directed_scan'][job_name]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            successful_server_termination = self.end_job(job=job, label=label, job_name=job_name)
                            if not successful_server_termination and job_name in self.running_jobs.get(label, list()):
                                self.timer = False
                                break
                            if successful_server_termination:
                                self.check_directed_scan_job(label=label, job=job)
                                if 'cont' in job.directed_scan_type and job.job_status[1]['status'] == 'done':
                                    # This is a continuous restricted optimization, spawn the next job in the scan.
                                    xyz = parser.parse_geometry(log_file_path=job.local_path_to_output_file) \
                                        if not hasattr(job, 'opt_xyz') else job.opt_xyz
                                    self.spawn_directed_scan_jobs(label=label, rotor_index=job.rotor_index, xyz=xyz)
                            if 'brute_force' in job.directed_scan_type:
                                # Just terminated a brute_force directed scan job.
                                # Are there additional jobs of the same type currently running for this species?
                                self.species_dict[label].rotors_dict[job.rotor_index]['number_of_running_jobs'] -= 1
                                if not self.species_dict[label].rotors_dict[job.rotor_index]['number_of_running_jobs']:
                                    # All brute force scan jobs for these pivots terminated.
                                    logger.info(f'\nAll brute force directed scan jobs for species {label} between '
                                                f'pivots {job.pivots} successfully terminated.\n')
                                    self.process_directed_scans(label, pivots=job.pivots)
                            shutil.rmtree(job.local_path, ignore_errors=True)
                            self.timer = False
                            break
                    elif 'scan' in job_name and 'directed' not in job_name:
                        job = self.job_dict[label]['scan'][job_name]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            successful_server_termination = self.end_job(job=job, label=label, job_name=job_name)
                            if successful_server_termination \
                                    and (job.directed_scan_type is None or job.directed_scan_type == 'ess'):
                                self.check_scan_job(label=label, job=job)
                            elif successful_server_termination and job.job_status[1]['status'] == 'errored':
                                 self.troubleshoot_ess(label=label, job=job, level_of_theory=job.level)
                            self.timer = False
                            break
                    elif 'irc' in job_name:
                        job = self.job_dict[label]['irc'][job_name]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            self.end_irc_job(label=label, job=job)
                            self.timer = False
                            break
                    elif 'orbitals' in job_name:
                        job = self.job_dict[label]['orbitals'][job_name]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            successful_server_termination = self.end_job(job=job, label=label, job_name=job_name)
                            if successful_server_termination:
                                # copy the orbitals file to the species / TS output folder
                                folder_name = 'rxns' if self.species_dict[label].is_ts else 'Species'
                                orbitals_path = os.path.join(self.project_directory, 'output', folder_name, label,
                                                             'geometry', 'orbitals.fchk')
                                if os.path.isfile(job.local_path_to_orbitals_file):
                                    try:
                                        shutil.copyfile(job.local_path_to_orbitals_file, orbitals_path)
                                    except shutil.SameFileError:
                                        pass
                            self.timer = False
                            break
                    elif 'stability' in job_name:
                        job = self.job_dict[label]['stability'][job_name]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            self.end_job(job=job, label=label, job_name=job_name)
                            self.check_stability_job(label=label, job=job)
                            if job_name not in self.running_jobs[label]:
                                self.spawn_post_stability_jobs(label=label)
                            self.timer = False
                            break
                    elif 'onedmin' in job_name:
                        job = self.job_dict[label]['onedmin'][job_name]
                        if not (job.job_id in self.server_job_ids and job.job_id not in self.completed_incore_jobs):
                            successful_server_termination = self.end_job(job=job, label=label, job_name=job_name)
                            if successful_server_termination:
                                # Copy the lennard_jones file to the species output folder (TS's don't have L-J data).
                                lj_output_path = os.path.join(self.project_directory, 'output', 'Species', label,
                                                              'lennard_jones.dat')
                                if os.path.isfile(job.local_path_to_lj_file):
                                    try:
                                        shutil.copyfile(job.local_path_to_lj_file, lj_output_path)
                                    except shutil.SameFileError:
                                        pass
                                    self.output[label]['job_types']['onedmin'] = True
                                    self.species_dict[label].set_transport_data(
                                        lj_path=os.path.join(self.project_directory, 'output', 'Species', label,
                                                             'lennard_jones.dat'),
                                        opt_path=self.output[label]['paths']['geo'], bath_gas=job.bath_gas,
                                        opt_level=self.opt_level)
                            self.timer = False
                            break

                if not len(job_list) and not self.has_pending_pipe_work(label):
                    self.check_all_done(label)
                    if label in self.running_jobs and not self.running_jobs[label]:
                        # Delete the label only if it represents an empty entry.
                        # It might already be gone, e.g., an IRC species deleted when its TS was switched.
                        del self.running_jobs[label]

            # Poll active pipe runs (per-run failures are handled inside poll_pipes).
            if self.active_pipes:
                self.pipe_coordinator.poll_pipes(
                    server_job_ids=None if self.queue_query_failures or self.unreadable_queue_servers
                    else self.server_job_ids)

            # Flush deferred pipe batches (SP, freq, IRC, conf_sp) after all
            # newly-ready work has been discovered and before the loop sleeps.
            self.flush_pending_pipe_batches()

            should_sleep = (self.timer or self.job_query_failed or self.unlisted_job_running) \
                and (self.running_jobs or self.active_pipes or self.unsubmitted_jobs)
            if should_sleep:
                time.sleep(30)  # wait 30 sec before bugging the servers again.
            t = time.time() - self.report_time
            if t > 3600 and (self.running_jobs or self.active_pipes):
                self.report_time = time.time()
                self.report_running_jobs_snapshot()

        self.record_pending_conformer_changes()
        # Generate a TS report:
        self.generate_final_ts_guess_report()

    def _running_job_snapshot_entry(self, label: str, job_name: str) -> dict:
        """
        Resolve a running ``job_name`` (as stored in ``self.running_jobs``, e.g. ``'tsg3'``)
        back to its Job object and build a snapshot entry that carries the identifiers needed
        to find the job on the server: ``server_name`` (the queue job name shown by ``qstat``,
        e.g. ``a3129``), ``job_id`` (the queue's numeric id), the ``adapter`` (software), and the
        ``server``. Falls back to just ``{'name': job_name}`` if the Job object can't be located
        (e.g. the job was already popped, or a restart-loaded entry whose stored name doesn't
        match any live ``job.job_name``). Resolved incore jobs still get an entry, carrying the
        job number as their ``job_id``, while ``server`` may be ``None``.

        Args:
            label (str): The species/TS label the job belongs to.
            job_name (str): The job name as stored in ``self.running_jobs``.

        Returns:
            dict: A self-describing snapshot entry for the running job.
        """
        entry = {'name': job_name}
        for jobs in self.job_dict.get(label, dict()).values():
            if not isinstance(jobs, dict):
                continue
            for job in jobs.values():
                if getattr(job, 'job_name', None) == job_name:
                    entry['server_name'] = job.job_server_name
                    entry['job_id'] = job.job_id
                    entry['adapter'] = job.job_adapter
                    entry['server'] = job.server
                    return entry
        return entry

    def report_running_jobs_snapshot(self) -> None:
        """
        Overwrite ``<project>/running_jobs.yml`` with a timestamped snapshot of
        the currently running jobs and active pipes. If the payload is identical
        to the previous snapshot, the file is left untouched and only a one-line
        heartbeat is logged to ARC.log.
        """
        payload = {'running_jobs': {label: [self._running_job_snapshot_entry(label, job_name)
                                            for job_name in job_names]
                                    for label, job_names in self.running_jobs.items()},
                   'active_pipes': list(self.active_pipes.keys())}
        n_species = len(self.running_jobs)
        n_jobs = sum(len(v) for v in self.running_jobs.values())
        n_pipes = len(self.active_pipes)
        summary = f'{n_species} species / {n_jobs} jobs / {n_pipes} active pipes'
        if payload == self._last_status_payload:
            logger.info(f'Status unchanged: {summary}.')
            return
        snapshot = {'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
                    **payload}
        save_yaml_file(path=self.running_jobs_snapshot_path, content=snapshot)
        logger.info(f'Status changed: {summary}; snapshot written to running_jobs.yml.')
        self._last_status_payload = payload

    def run_job(self,
                job_type: str,
                conformer: int | None = None,
                cpu_cores: int | None = None,
                dihedral_increment: float | None = None,
                dihedrals: list | None = None,
                directed_scan_type: str | None = None,
                ess_trsh_methods: list | None = None,
                fine: bool | None = False,
                irc_direction: str | None = None,
                job_adapter: str | None = None,
                label: str | list[str] | None = None,
                level_of_theory: Level | dict | str | None = None,
                memory: int | None = None,
                max_job_time: int | None = None,
                rotor_index: int | None = None,
                reactions: list[ARCReaction] | None = None,
                queue: str | None = None,
                attempted_queues: list | None = None,
                scan_res: float | None = None,
                scan_trsh: str | None = '',
                shift: str | None = '',
                trsh: str | dict | list | None = None,
                torsions: list[list[int]] | None = None,
                times_rerun: int = 0,
                tsg: int | None = None,
                xyz: dict | list[dict] | None= None,
                ):
        """
        A helper function for running (all) jobs.

        Args:
            job_type (str): The type of job to run.
            conformer (int, optional): Conformer number if optimizing conformers.
            cpu_cores (int, optional): The total number of cpu cores requested for a job.
            dihedral_increment (float, optional): The degrees increment to use when scanning dihedrals of TS guesses.
            dihedrals (list, optional): The dihedral angles of a directed scan job corresponding to ``torsions``.
            directed_scan_type (str, optional): The type of the directed scan.
            ess_trsh_methods (list, optional): A list of troubleshooting methods already tried out for ESS convergence.
            fine (bool, optional): Whether to run an optimization job with a fine grid. `True` to use fine.
            irc_direction (str, optional): The direction to run the IRC computation.
            job_adapter (str, optional): An ESS software to use.
            label (str | list[str], optional): The species label, or a list of labels in case of multispecies.
            level_of_theory (Level, optional): The level of theory to use.
            memory (int, optional): The total job allocated memory in GB.
            max_job_time (int, optional): The maximal allowed job time on the server in hours.
            rotor_index (int, optional): The 0-indexed rotor number (key) in the species.rotors_dict dictionary.
            reactions (list[ARCReaction], optional): Entries are ARCReaction instances, used for TS search methods.
            scan_res (float, optional): The scan resolution in degrees of a ``scan`` job, ahead of the resolution set
                                        under ``trsh`` and of ``rotor_scan_resolution``.
            scan_trsh (str, optional): A troubleshooting method for rotor scans, the ``scan_trsh`` of the ``keyword``
                                       argument. The keywords and blocks of the level of theory are merged with
                                       those of the job, whose entries win.
            shift (str, optional): A string representation alpha- and beta-spin orbitals shifts (molpro only).
            times_rerun (int, optional): Number of times this job was re-run with the same arguments (no trsh methods).
            torsions (list[list[int]], optional): The 0-indexed atom indices of the torsion(s).
            trsh (str, optional): A troubleshooting keyword to be used in input files.
            tsg (int, optional): TSGuess number if optimizing TS guesses.
            xyz (dict | list[dict], optional): The 3D coordinates for the species.
        """
        if job_type in ['scan', 'directed_scan'] and isinstance(label, str) and rotor_index is not None:
            rotor = (self.species_dict[label].rotors_dict or dict()).get(rotor_index)
            if rotor is not None and is_reactive_ring_rejection(rotor):
                logger.info(f"Not submitting a {job_type} job for rotor {rotor.get('pivots')} of {label}: "
                            f"its torsion lies in the reactive ring of the TS.")
                return
        max_job_time = max_job_time or self.max_job_time  # if it's None, set to default
        ess_trsh_methods = ess_trsh_methods if ess_trsh_methods is not None else list()
        species = None
        if isinstance(label, str) and label in self.output:
            species = self.species_dict[label]
        elif isinstance(label, list):
            species = [spc for spc in self.species_list if spc.label in label]
        run_multi_species = all([spc.multi_species is not None for spc in species]) if isinstance(species, list) else False
        memory = memory if memory is not None else self.memory
        checkfile = self.species_dict[label].checkfile if isinstance(label, str) else None
        if torsions is None and rotor_index is not None:
            torsions = species.rotors_dict[rotor_index]['torsion']
            torsions = [torsions] if not isinstance(torsions[0], list) else torsions
        if label is not None:
            level_of_theory = self.get_job_level(label=label, level_of_theory=level_of_theory, job_type=job_type,
                                                 ess_trsh_methods=ess_trsh_methods)
        job_adapter = job_adapter.lower() if job_adapter is not None else \
            self.deduce_job_adapter(level=Level(repr=level_of_theory,
                                                available_ess=get_available_ess(self.ess_settings)),
                                    job_type=job_type)
        args = {'keyword': {}, 'block': {}}
        if trsh:
            if isinstance(trsh, (str, list)):
                args['trsh'] = {'trsh': trsh}
            elif isinstance(trsh, dict) and 'trsh' in args:
                for key, value in trsh.items():
                    if isinstance(args['trsh'][key], list) and isinstance(value, list) and key in args['trsh']:
                        args['trsh'][key].extend(value)
                    else:
                        args['trsh'][key] = value
            else:
                args['trsh'] = trsh
        if scan_res is not None and job_type == 'scan':
            args['trsh'] = {**args.get('trsh', dict()), 'scan_res': scan_res}
        args = self.set_scan_resolution(args=args, job_type=job_type)
        if shift:
            args['shift'] = shift
        if scan_trsh:
            args['keyword']['scan_trsh'] = scan_trsh
        if isinstance(level_of_theory, Level) and level_of_theory.args is not None:
            for key, value in level_of_theory.get_args().items():
                if isinstance(value, dict) and isinstance(args.get(key), dict):
                    args[key] = {**value, **args[key]}
                else:
                    args[key] = value

        job = job_factory(job_adapter=job_adapter,
                          project=self.project,
                          project_directory=self.project_directory,
                          job_type=job_type,
                          level=Level(repr=level_of_theory, available_ess=get_available_ess(self.ess_settings))
                          if level_of_theory is not None else None,
                          args=args,
                          bath_gas=self.bath_gas,
                          checkfile=checkfile,
                          conformer=conformer,
                          constraints=self.get_scan_constraints(label=label, job_adapter=job_adapter, xyz=xyz)
                          if job_type == 'scan' else None,
                          cpu_cores=cpu_cores,
                          dihedral_increment=dihedral_increment,
                          dihedrals=dihedrals,
                          directed_scan_type=directed_scan_type,
                          ess_settings=self.ess_settings,
                          ess_trsh_methods=ess_trsh_methods,
                          execution_type='incore' if job_adapter in default_incore_adapters else 'queue',
                          fine=fine,
                          irc_direction=irc_direction,
                          job_memory_gb=memory,
                          max_job_time=max_job_time,
                          reactions=[reactions] if reactions is not None and not isinstance(reactions, list) else reactions,
                          rotor_index=rotor_index,
                          server_nodes=None,
                          queue = queue if queue is not None else None,
                          attempted_queues=attempted_queues if attempted_queues is not None else list(),
                          species=[species] if species is not None and not isinstance(species, list) else species,
                          times_rerun=times_rerun,
                          torsions=torsions,
                          tsg=tsg,
                          xyz=xyz,
                          run_multi_species=run_multi_species,
                          )
        label = label or reactions[0].ts_species.label
        label = species[0].multi_species if run_multi_species else label
        if label not in self.job_dict.keys():
            self.job_dict[label] = dict()
        if conformer is None and tsg is None:
            # this is NOT a conformer DFT job nor a TS guess job
            self.running_jobs[label] = list() if label not in self.running_jobs else self.running_jobs[label]
            self.running_jobs[label].append(job.job_name)  # mark as a running job
            if job_type not in self.job_dict[label].keys():
                # Jobs of this type haven't been spawned for label
                self.job_dict[label][job_type] = dict()
            self.job_dict[label][job_type][job.job_name] = job
        elif conformer is not None:
            # Running a conformer DFT job. Append differently to job_dict.
            self.running_jobs[label] = list() if label not in self.running_jobs else self.running_jobs[label]
            self.running_jobs[label].append(get_conformer_job_name(job_type, conformer))  # mark as a running job
            if 'conf_opt' not in self.job_dict[label]:
                self.job_dict[label]['conf_opt'] = dict()
            if 'conf_sp' not in self.job_dict[label] and job_type == 'conf_sp':
                self.job_dict[label]['conf_sp'] = dict()
            self.job_dict[label][job_type][conformer] = job  # save job object
        elif tsg is not None:
            # Running a TS guess job. Append differently to job_dict.
            self.running_jobs[label] = list() if label not in self.running_jobs else self.running_jobs[label]
            self.running_jobs[label].append(f'tsg{tsg}')  # mark as a running job
            if 'tsg' not in self.job_dict[label]:
                self.job_dict[label]['tsg'] = dict()
            self.job_dict[label]['tsg'][tsg] = job  # save job object
        if job.server is not None:
            if job.server not in self.servers:
                self.servers.append(job.server)
            if job.remote_project_path and not self.remote_project_paths.get(job.server):
                self.remote_project_paths[job.server] = job.remote_project_path
        if job.execution_type != 'incore':
            admission = self.check_max_simultaneous_jobs_limit(job.server)
            if admission == REFUSE:
                self.refuse_job_on_unreadable_queue(label=label, job=job)
                return
            if admission == DEFER:
                self.defer_job_on_unreadable_queue(label=label, job=job)
                return
        job.execute()
        if job.execution_type == 'queue' and job.job_id:
            self.server_job_ids.append(job.job_id)
        self.warn_on_collapsible_unrestricted_reference(label=label, job=job)
        self.save_restart_dict()

    def get_scan_constraints(self,
                             label: str | list[str] | None,
                             job_adapter: str,
                             xyz: dict | None = None,
                             ) -> list[tuple[list[int], float]] | None:
        """
        Get the constraints to apply throughout a rotor scan job.

        The bonds that the reaction forms and breaks are held at their TS lengths in the ORCA scan of a TS.
        No constraints are applied to a species that is not a TS or in any other ESS, nor to a TS whose reacting
        bonds cannot be determined with certainty, e.g., if one of them is too long. See ``get_ts_reacting_bonds()``.

        Args:
            label (str | list[str] | None): The species label, or labels for a multi-species job.
            job_adapter (str): The job adapter of the scan.
            xyz (dict, optional): The coordinates the scan starts from. Defaults to the coordinates of the species.

        Returns:
            list[tuple[list[int], float]] | None:
                Entries are 1-indexed atom indices and the respective value. ``None`` if nothing is constrained.
        """
        if job_adapter != 'orca' or not isinstance(label, str) or not self.species_dict[label].is_ts:
            return None
        species = self.species_dict[label]
        xyz = xyz or species.get_xyz(generate=False)
        reaction = self.rxn_dict.get(species.rxn_index)
        bonds = None
        if reaction is not None and isinstance(xyz, dict):
            try:
                bonds = get_ts_reacting_bonds(reaction=reaction, ts_xyz=xyz)
            except Exception as e:
                logger.warning(f'Determining the reacting bonds of TS {label} failed with {type(e).__name__}: {e}')
        if bonds is None:
            logger.warning(f'Could not determine the reacting bonds of TS {label}. '
                           f'Running its ORCA rotor scan as a TS optimization with no constraints.')
            return None
        return [([atom + 1 for atom in bond], calculate_distance(coords=xyz['coords'], atoms=list(bond)))
                for bond in bonds]

    def set_scan_resolution(self, args: dict, job_type: str) -> dict:
        """
        Inject the run-level rotor scan resolution into a scan job's troubleshooting args.

        The value set via the ``rotor_scan_resolution`` input key is threaded through
        ``args['trsh']['scan_res']`` (the same channel a per-job troubleshooting override uses),
        so a run may state its 1D rotor scan resolution once instead of relying on the launching
        host's settings value. Only ``'scan'`` jobs are affected, and a ``scan_res`` already present
        in ``args`` (e.g. from troubleshooting) is never overridden. When ``self.rotor_scan_resolution``
        is ``None`` the args are returned unchanged, so behaviour is identical to today's settings default.

        Args:
            args (dict): The job arguments dictionary.
            job_type (str): The job type.

        Returns: dict
            The (possibly updated) job arguments dictionary.
        """
        if job_type == 'scan' and self.rotor_scan_resolution is not None \
                and 'scan_res' not in args.get('trsh', dict()):
            args.setdefault('trsh', dict())['scan_res'] = self.rotor_scan_resolution
        return args

    def get_job_level(self,
                      label: str | list[str],
                      level_of_theory: Level | dict | str | None,
                      job_type: str,
                      ess_trsh_methods: list[str] | None = None,
                      ) -> Level | dict | str | None:
        """
        Get the level of theory a job of a species runs at: the adaptive level for the job type if one applies,
        otherwise the given level. A conf_opt job tagged with a conformer isomorphism troubleshooting level runs at
        the given level. The level of a job of a species with a single electron is then adjusted
        by :meth:`get_single_electron_level`.

        Args:
            label (str | list[str]): The species label.
            level_of_theory (Level | dict | str): The level of theory requested for the job.
            job_type (str): The job's type.
            ess_trsh_methods (list[str], optional): The job's troubleshooting methods.

        Returns:
            Level | dict | str | None: The level of theory the job runs at.
        """
        conformer_trsh_tagged = job_type == 'conf_opt' \
            and any(method.startswith(CONFORMER_TRSH_TAG_PREFIXES) for method in ess_trsh_methods or list())
        if self.adaptive_levels is not None and not conformer_trsh_tagged:
            spc = self.species_dict[label]
            heavy_atoms = spc.adaptive_lot_n_heavy if spc.adaptive_lot_n_heavy is not None \
                else spc.number_of_heavy_atoms
            level_of_theory = self.determine_adaptive_level(original_level_of_theory=level_of_theory,
                                                            job_type=job_type,
                                                            heavy_atoms=heavy_atoms)
        return self.get_single_electron_level(label=label, level_of_theory=level_of_theory)

    def get_single_electron_level(self,
                                  label: str | list[str],
                                  level_of_theory: Level | dict | str | None,
                                  ) -> Level | dict | str | None:
        """
        Get the level of theory a job runs at if all of its species have a single electron and the level is a
        DLPNO level, which needs electron pairs: the same level with the HF method, without any keyword selecting an
        RI or COSX approximation of the Coulomb and exchange integrals (these do not cancel for a single electron).
        Any other level is returned as given, the very same object.

        The level of a multi-species job mixing species with a single electron and other species is returned as
        given, and a warning names the species with a single electron, which cannot get an energy at a DLPNO level.

        Args:
            label (str | list[str]): The species label, or the labels of the species of a multi-species job.
            level_of_theory (Level | dict | str): The level of theory requested for the job.

        Returns:
            Level | dict | str | None: The level of theory the job runs at.
        """
        if level_of_theory is None:
            return level_of_theory
        labels = [label] if isinstance(label, str) else label
        single_electron_labels = [lbl for lbl in labels if self.species_dict[lbl].has_single_electron()]
        if not single_electron_labels:
            return level_of_theory
        level = Level(repr=level_of_theory, available_ess=get_available_ess(self.ess_settings))
        if 'dlpno' not in (level.method or ''):
            return level_of_theory
        if len(single_electron_labels) < len(labels):
            logger.warning(f'The species {single_electron_labels} have a single electron and cannot get an energy '
                           f'at the DLPNO level {level.simple()}, but share a multi-species job with other species '
                           f'({labels}), which keeps that level.')
            return level_of_theory
        logger.info(f'Using HF/{level.basis} for {label} (single electron, no correlation).')
        level_dict = level.as_dict()
        level_dict.pop('method_type', None)
        level_dict['method'] = 'hf'
        if level_dict.get('args'):
            level_dict['args'], dropped, block_keys = strip_orca_ri_cosx_keywords(level_dict['args'])
            if dropped:
                logger.info(f'Dropped the RI/COSX keywords {dropped} from the HF level of {label}, '
                            f'since they make the integrals of a single electron inexact.')
            for block_key in block_keys:
                logger.warning(f'The {block_key} block in the args of the level of {label} selects an RI or COSX '
                               f'approximation, which was left in place. It makes the integrals of a single '
                               f'electron inexact.')
        return Level(repr=level_dict)

    def deduce_job_adapter(self, level: Level, job_type: str) -> str:
        """
        Deduce the job adapter (the software) to be used for jobs other than TS searches.

        Args:
            level (Level): The level of theory that will be used for the job.
            job_type (str): The job's type.

        Returns: str
            The deduced job adapter.
        """
        level.deduce_software(job_type=job_type, available_ess=get_available_ess(self.ess_settings))
        if level.software is not None:
            job_adapter = level.software
        else:
            logger.error(f'Could not determine software for job type {job_type}')
            logger.error(f'Using level_of_theory: {level}')
            available_ess = list(self.ess_settings.keys())
            if 'gaussian' in available_ess:
                logger.error('Setting it to Gaussian')
                level.software = 'gaussian'
            elif 'qchem' in available_ess:
                logger.error('Setting it to QChem')
                level.software = 'qchem'
            elif 'orca' in available_ess:
                logger.error('Setting it to Orca')
                level.software = 'orca'
            elif 'molpro' in available_ess:
                logger.error('Setting it to Molpro')
                level.software = 'molpro'
            elif 'terachem' in available_ess:
                logger.error('Setting it to TeraChem')
                level.software = 'terachem'
            job_adapter = level.software
        return job_adapter.lower()

    def process_completed_tsg_job(self,
                                  job: JobAdapter,
                                  label: str,
                                  job_name: str,
                                  ) -> None:
        """Finalize one queue TS-guess job and ingest output only after a successful ESS run."""
        if job_name not in self.running_jobs.get(label, []):
            return

        successful_server_termination = self.end_job(job=job, label=label, job_name=job_name)
        ess_succeeded = job.job_status[1]['status'] == 'done'
        is_log_output = job.local_path_to_output_file.endswith('.log')
        is_yaml_output = job.local_path_to_output_file.endswith(('.yml', '.yaml'))
        # Orca NEB writes its geometry before the post-processing that may then fail, so a
        # non-zero exit does not imply there is nothing to read. Keyed on the adapter, not on
        # the output file's extension, which several unrelated adapters share.
        results_survive_ess_error = job.job_adapter == 'orca_neb'
        should_ingest = successful_server_termination \
            and (is_yaml_output or (is_log_output and (ess_succeeded or results_survive_ess_error)))
        if should_ingest:
            for rxn in job.reactions:
                rxn.ts_species.process_completed_tsg_queue_jobs(
                    path=job.local_path_to_output_file, method=job.job_adapter)
            self.save_restart_dict()
        elif is_log_output and job.job_status[0] == 'done' and not ess_succeeded:
            ess_status = job.job_status[1]
            warning = (f'TS guess job {job.job_name} using {job.job_adapter} failed with ESS status '
                       f'"{ess_status["status"]}" and keywords {ess_status["keywords"]}.')
            if ess_status['error']:
                warning += f' {ess_status["error"]}'
            if ess_status['line']:
                warning += f' Error line: "{ess_status["line"]}".'
            logger.warning(warning)
            # troubleshoot_ess already handles tsg jobs but was never called with one.
            if self.trsh_ess_jobs and job.times_rerun == 0:
                self.troubleshoot_ess(label=label, job=job, level_of_theory=job.level)

        if not any('tsg' in unfinished_job for unfinished_job in self.unfinished_job_names(label)):
            logger.info(f'\nTS guess jobs for {label} terminated.\n')
            self.run_conformer_jobs(labels=[label])

    def end_job(self, job: JobAdapter,
                label: str,
                job_name: str,
                ) -> bool:
        """
        A helper function for checking job status, saving in csv file, and downloading output files if needed.

        A completed geometry job hands the species its converged orbitals, which the jobs that
        follow read as an initial guess. The file is ESS-specific, a ``check.chk`` for Gaussian
        and an ``input.gbw`` for ORCA, and is adopted under the name the job adapter declares.
        A zero-byte file is refused: paramiko creates the local file before it opens the remote
        one, so a download that failed leaves an empty file behind that ``os.path.isfile`` cannot
        tell from a real one, and adopting it would hand every subsequent job an unreadable guess.

        A job the bulk queue query did not list, but whose own status query answers ``running``, stays running, and
        the main loop sleeps after this pass as though no job ended.

        Args:
            job (JobAdapter): The job object.
            label (str): The species label.
            job_name (str): The job name from the running_jobs dict.

        Returns:
             bool: ``True`` if job terminated successfully on the server, ``False`` otherwise.
        """
        if job.job_status[0] != 'done' or job.job_status[1]['status'] != 'done':
            try:
                if not job.determine_job_status():
                    self.record_job_query_failure(job)
                    return False
                self.clear_job_query_failure(job)
                if job.job_status[0] == 'running':
                    self.unlisted_job_running = True
                    return False
            except (IOError, JobError):
                if job.job_type not in ['orbitals', 'stability']:
                    logger.warning(f'Tried to determine status of job {job.job_name}, '
                                   f'but it seems like the job never ran. Re-running job.')
                    self._run_a_job(job=job, label=label)
                if job_name in self.running_jobs[label]:
                    self.running_jobs[label].pop(self.running_jobs[label].index(job_name))

        if job.job_status[1]['status'] == 'errored' and job.job_type == 'stability':
            logger.info(f'The wavefunction stability analysis {job.job_name} errored, not re-running it.')
            if job_name in self.running_jobs[label]:
                self.running_jobs[label].pop(self.running_jobs[label].index(job_name))
            return False

        if job.job_status[1]['status'] == 'errored' and job.job_status[1]['keywords'] == ['ServerTimeLimit']:
                logger.warning(f'Job {job.job_name} errored because of a server time limit. '
                               f'Rerunning job with {job.max_job_time * 2} hours.')
                job.max_job_time *= 2
                run_again = job.troubleshoot_queue()
                if run_again:
                    self._run_a_job(job=job, label=label)
                    if job_name in self.running_jobs[label]:
                        self.running_jobs[label].pop(self.running_jobs[label].index(job_name))
                    return False

        RETRY_COUNT, RETRY_SLEEP_SECONDS = 5, 10
        i = RETRY_COUNT
        while i and not os.path.isfile(job.local_path_to_output_file):
            i -= 1
            time.sleep(RETRY_SLEEP_SECONDS)

        if not os.path.isfile(job.local_path_to_output_file) and not job.execution_type == 'incore':
            job.rename_output_file()
        if not os.path.isfile(job.local_path_to_output_file) and not job.execution_type == 'incore':
            if 'restart_due_to_file_not_found' in job.ess_trsh_methods:
                job.job_status[0] = 'errored'
                job.job_status[1]['status'] = 'errored'
                logger.warning(f'Job {job.job_name} errored because for the second time ARC did not find the output '
                               f'file path {job.local_path_to_output_file}.')
            elif job.job_type not in ['orbitals', 'stability']:
                job.ess_trsh_methods.append('restart_due_to_file_not_found')
                logger.warning(f'Did not find the output file of job {job.job_name} with path '
                               f'{job.local_path_to_output_file}. Maybe the job never ran. Re-running job.')
                self._run_a_job(job=job, label=label)
            if job_name in self.running_jobs[label]:
                self.running_jobs[label].pop(self.running_jobs[label].index(job_name))
            return False

        if job.job_status[0] != 'running' and job.job_status[1]['status'] != 'running':
            if job_name in self.running_jobs[label]:
                self.running_jobs[label].pop(self.running_jobs[label].index(job_name))
            self.timer = False
            job.write_completed_job_to_csv_file()
            self._record_completed_job(job=job, label=label)
            logger.info(f'  Ending job {job_name} for {label} (run time: {job.run_time})')
            if job.job_status[0] != 'done':
                return False
            check_file_name = job.check_file_name
            check_path = os.path.join(job.local_path, check_file_name)
            if job.job_adapter in ['gaussian', 'orca', 'terachem'] and os.path.isfile(check_path) \
                    and job.job_type in ['opt', 'optfreq', 'composite']:
                if not os.path.getsize(check_path):
                    logger.info(f'The {check_file_name} of job {job.job_name} is empty, which is what a failed '
                                f'download leaves behind. Not adopting it as the checkfile of {label}.')
                elif 'directed_scan' in job.job_name and 'cont' in job.directed_scan_type:
                    folder_name = 'rxns' if job.is_ts else 'Species'
                    r_path = os.path.join(self.project_directory, 'output', folder_name, job.species_label, 'rotors')
                    if not os.path.isdir(r_path):
                        os.makedirs(r_path)
                    directed_rotor_path = os.path.join(r_path, f'directed_rotor_{check_file_name}')
                    shutil.copyfile(src=check_path, dst=directed_rotor_path)
                    self.species_dict[label].checkfile = directed_rotor_path
                elif label in self.output:
                    self.species_dict[label].checkfile = check_path
            if job.job_type == 'scan' or job.directed_scan_type == 'ess':
                for rotors_dict in self.species_dict[label].rotors_dict.values():
                    if rotors_dict['pivots'] in [job.pivots, job.pivots[0]]:
                        rotors_dict['scan_path'] = job.local_path_to_output_file
                        rotors_dict['scan_software'] = job.job_adapter
            try:
                job.remove_remote_files()
            except Exception as e:
                logger.warning(f'Could not remove remote files for job {job.job_name}: {e}')
            self.save_restart_dict()
            return True

    def _record_completed_job(self, job: JobAdapter, label: str):
        """
        Record a lightweight per-job cost entry for a completed job.

        The records are persisted in the restart file (so they survive restarts)
        and are aggregated into the cost metrics section of output.yml.

        Args:
            job (JobAdapter): The completed job object.
            label (str): The species label.
        """
        self.completed_job_records.append({
            'job_name': job.job_name,
            'label': label,
            'job_type': job.job_type,
            'job_adapter': job.job_adapter,
            'server': job.server,
            'cpu_cores': job.cpu_cores,
            'run_time_sec': job.run_time.total_seconds() if job.run_time is not None else None,
            'job_status': job.job_status[0],
        })

    def _run_a_job(self,
                   job: JobAdapter,
                   label: str,
                   rerun: bool = False,
                   ):
        """
        A helper function to run an ARC job (used internally).

        Args:
            job (JobAdapter): The job object.
            label (str): The species label.
            rerun (bool optional): Whether this job is being re-run.
        """
        self.run_job(job_type=job.job_type,
                     conformer=job.conformer,
                     cpu_cores=job.cpu_cores,
                     dihedrals=job.dihedrals,
                     directed_scan_type=job.directed_scan_type,
                     ess_trsh_methods=job.ess_trsh_methods,
                     fine=job.fine,
                     irc_direction=job.irc_direction,
                     job_adapter=job.job_adapter,
                     label=label,
                     level_of_theory=job.level,
                     memory=job.job_memory_gb,
                     max_job_time=job.max_job_time,
                     rotor_index=job.rotor_index,
                     reactions=job.reactions,
                     queue=job.queue if job.queue is not None else None,
                     attempted_queues=job.attempted_queues if job.attempted_queues is not None else list(),
                     trsh=job.args['trsh'] if 'trsh' in job.args else {},
                     torsions=job.torsions,
                     times_rerun=job.times_rerun + int(rerun),
                     tsg=job.tsg,
                     xyz=job.xyz,
                     )

    def has_running_conformer_jobs(self, label: str) -> bool:
        """
        Check whether a species has a conformer job (conf_opt or conf_sp) that has not finished: one that is running,
        one left on an unreadable queue, or one held back from an unreadable queue.

        Args:
            label (str): The species label.

        Returns:
            bool: ``True`` if a conformer job of the species has not finished.
        """
        return any(is_conformer_job(job_name) for job_name in self.unfinished_job_names(label))

    def get_conformer_isomorphism_trsh_basis(self, label: str) -> tuple[str, list[str]]:
        """
        Get the job adapter and the troubleshooting history a conformer isomorphism troubleshooting respawn starts
        from: the history recorded in the species' conformers note, kept only for the levels a tracked conf_opt
        job is tagged with.

        Args:
            label (str): The species label.

        Returns:
            tuple[str, list[str]]: The job adapter, and the history as ``'conformer <level>'`` entries.
        """
        conf_opt_jobs = self.job_dict[label].get('conf_opt', dict())
        ess_trsh_methods = get_conformer_isomorphism_trsh_history(self.output[label]['conformers'])
        if conf_opt_jobs:
            job_adapter = conf_opt_jobs[min(conf_opt_jobs)].job_adapter
            tracked_levels = set(get_conformer_trsh_levels(conf_opt_jobs.values()))
            ess_trsh_methods = [method for method in ess_trsh_methods if method.split(' ', 1)[1] in tracked_levels]
        else:
            level = self.get_job_level(label=label, level_of_theory=self.conformer_opt_level, job_type='conf_opt')
            job_adapter = self.deduce_job_adapter(level=Level(repr=level,
                                                              available_ess=get_available_ess(self.ess_settings)),
                                                  job_type='conf_opt')
            if not ess_trsh_methods:
                logger.warning(f'No conf_opt job of species {label} is tracked and no conformer isomorphism '
                               f'troubleshooting level is recorded; starting from the first troubleshooting level.')
        return job_adapter, ess_trsh_methods

    def refuse_conformer_isomorphism_trsh_recovery(self, label: str) -> bool:
        """
        Check whether conformer isomorphism troubleshooting is disabled or exhausted for a species. If so, warn
        naming the species, and record the warning once in the species' output warnings.

        Args:
            label (str): The species label.

        Returns:
            bool: Whether the recovery is refused.
        """
        if self.trsh_ess_jobs and not is_conformer_isomorphism_trsh_exhausted(self.output[label]['conformers']):
            return False
        logger.warning(f'Species {label}: {REFUSED_CONFORMER_TRSH_RECOVERY_MESSAGE}')
        if REFUSED_CONFORMER_TRSH_RECOVERY_MESSAGE not in self.output[label]['warnings']:
            self.output[label]['warnings'] += REFUSED_CONFORMER_TRSH_RECOVERY_MESSAGE
        return True

    def respawn_conformers(self, label: str, level_of_theory: str, conformers: list[int]):
        """
        Submit conf_opt jobs at a conformer isomorphism troubleshooting level for conformers that have no job,
        from their geometries before optimization, clearing their energies.

        Args:
            label (str): The species label.
            level_of_theory (str): The troubleshooting level.
            conformers (list[int]): The conformer indices to submit.
        """
        species = self.species_dict[label]
        job_adapter, ess_trsh_methods = self.get_conformer_isomorphism_trsh_basis(label)
        xyzs = species.conformers_before_opt if species.conformers_before_opt is not None else species.conformers
        for i in conformers:
            if i < len(species.conformer_energies):
                species.conformer_energies[i] = None
            self.run_job(label=label,
                         xyz=xyzs[i],
                         level_of_theory=level_of_theory,
                         job_adapter=job_adapter,
                         job_type='conf_opt',
                         ess_trsh_methods=get_respawned_conformer_trsh_methods(ess_trsh_methods, level_of_theory),
                         conformer=i,
                         )

    def resume_conformer_isomorphism_trsh(self, label: str) -> bool:
        """
        Continue a conformer isomorphism troubleshooting round on restart. If a running conf_opt job is tagged
        with a level that the species' troubleshooting note does not record yet, the respawn was caught midway:
        every conformer without a running job is resubmitted at that level and the note for the level is written.
        If the running conf_opt jobs are at the last noted level, or a conf_sp job is running after a noted level,
        conformers with no energy and no running job are resubmitted at that level. With conf_sp jobs on, a
        conformer with an energy and no running job gets its conf_sp again with that energy cleared. The energy
        of a conformer whose conf_sp is running is cleared too.
        If troubleshooting is disabled or exhausted, nothing is submitted, and a respawn caught midway clears the
        energies of the conformers without a running job; with conf_sp jobs on, so does a restart at a noted level.

        Args:
            label (str): The species label.

        Returns:
            bool: Whether the conformers of the species were handled at a troubleshooting level.
        """
        species = self.species_dict[label]
        conf_opt_jobs = self.job_dict[label].get('conf_opt', dict())
        conformers_note = self.output[label]['conformers']
        history = get_conformer_isomorphism_trsh_history(conformers_note)
        tagged_levels = get_conformer_trsh_levels(conf_opt_jobs.values())
        pending_levels = [level for level in tagged_levels if f'conformer {level}' not in history]
        running_conf_sp = [get_i_from_job_name(job_name) for job_name in self.running_jobs.get(label, [])
                           if 'conf_sp' in job_name]
        xyzs = species.conformers_before_opt if species.conformers_before_opt is not None else species.conformers
        num_of_conformers = min(len(species.conformers), len(xyzs))
        if not pending_levels:
            noted_level = history[-1].split(' ', 1)[1] if history else None
            if noted_level is not None and (noted_level in tagged_levels or running_conf_sp):
                energies = species.conformer_energies
                idle = [i for i in range(num_of_conformers) if i not in conf_opt_jobs and i not in running_conf_sp]
                conformers = [i for i in idle if i >= len(energies) or energies[i] is None]
                conf_sp_on = self.job_types['conf_sp'] and self.conformer_sp_level != self.conformer_opt_level
                owed_conf_sp = [i for i in idle if i not in conformers] if conf_sp_on else list()
                for i in running_conf_sp if conf_sp_on else list():
                    if i < len(energies):
                        energies[i] = None
                if conformers or owed_conf_sp:
                    refused = self.refuse_conformer_isomorphism_trsh_recovery(label)
                    if not refused:
                        self.respawn_conformers(label=label, level_of_theory=noted_level, conformers=conformers)
                    for i in owed_conf_sp:
                        energies[i] = None
                        if not refused:
                            self.run_sp_job(label=label, level=self.conformer_sp_level, conformer=i)
                return True
            if conf_opt_jobs and not tagged_levels and not history:
                logger.warning(f'No conformer isomorphism troubleshooting level is recorded for species {label}; '
                               f'conformers with no energy and no running job, if any, are resubmitted at the '
                               f'conformer level.')
                if UNREADABLE_CONFORMER_TRSH_LEVEL_MESSAGE not in self.output[label]['warnings']:
                    self.output[label]['warnings'] += UNREADABLE_CONFORMER_TRSH_LEVEL_MESSAGE
            return False
        level_of_theory = pending_levels[-1]
        if self.refuse_conformer_isomorphism_trsh_recovery(label):
            for i in range(len(species.conformer_energies)):
                if i not in conf_opt_jobs:
                    species.conformer_energies[i] = None
            return True
        logger.info(f'Completing the conformer isomorphism troubleshooting respawn of species {label} '
                    f'at {level_of_theory}')
        self.respawn_conformers(label=label,
                                level_of_theory=level_of_theory,
                                conformers=[i for i in range(num_of_conformers) if i not in conf_opt_jobs])
        self.output[label]['conformers'] += CONFORMER_ISOMORPHISM_TRSH_NOTE.format(level=level_of_theory)
        self.save_restart_dict()
        return True

    def resume_idle_conformer_isomorphism_trsh(self, label: str) -> bool:
        """
        Resume unfinished conformers, delegating rounds with running jobs to ``resume_conformer_isomorphism_trsh``.
        For a round with no running jobs, at a noted troubleshooting level,
        conformers without energies are resubmitted for optimization at that level. With conf_sp jobs on, stored
        energies in an unfinished first or troubleshooting round are cleared and their single points repeated.
        If troubleshooting is disabled or exhausted, a troubleshooting round clears its energies and submits
        nothing. Species with completed conformer SP selection or optimization are left unchanged.

        Args:
            label (str): The species label (not a TS).

        Returns:
            bool: Whether the unfinished conformer round was handled.
        """
        if self.has_running_conformer_jobs(label):
            return self.resume_conformer_isomorphism_trsh(label)
        species = self.species_dict[label]
        history = get_conformer_isomorphism_trsh_history(self.output[label].get('conformers'))
        conf_sp_on = self.job_types['conf_sp'] and self.conformer_sp_level != self.conformer_opt_level
        energies = species.conformer_energies
        has_energy = any(e is not None for e in energies)
        if not species.conformers or (not history and not (conf_sp_on and has_energy)) \
                or species.initial_xyz is not None or species.final_xyz is not None \
                or (has_energy and not conf_sp_on) \
                or self.output[label]['job_types']['opt'] \
                or (conf_sp_on and self.output[label]['job_types']['conf_sp']) \
                or 'opt' in self.job_dict[label] or 'composite' in self.job_dict[label] \
                or self.output[label]['convergence']:
            return False
        xyzs = species.conformers_before_opt if species.conformers_before_opt is not None else species.conformers
        indices = range(min(len(species.conformers), len(xyzs)))
        owed_sp = [i for i in indices if i < len(energies) and energies[i] is not None] if conf_sp_on else list()
        conformers = [i for i in indices if i not in owed_sp]
        species.conformer_energies = [None] * len(species.conformers)
        if history and self.refuse_conformer_isomorphism_trsh_recovery(label):
            return True
        if history:
            level_of_theory = history[-1].split(' ', 1)[1]
            self.respawn_conformers(label=label, level_of_theory=level_of_theory, conformers=conformers)
        else:
            for i in conformers:
                self.run_job(label=label,
                             xyz=xyzs[i],
                             job_type='conf_opt',
                             level_of_theory=self.conformer_opt_level,
                             conformer=i,
                             )
        for i in owed_sp:
            self.run_sp_job(label=label, level=self.conformer_sp_level, conformer=i)
        return True

    def run_conformer_jobs(self, labels: list[str] | None = None):
        """
        Select the most stable conformer for each species using molecular dynamics (force fields) and subsequently
        spawning opt jobs at the conformer level of theory, usually a reasonable yet cheap DFT, e.g., b97d3/6-31+g(d,p).
        The resulting conformer is saved in a string format xyz in the Species initial_xyz attribute.

        Args:
            labels (list): Labels of specific species to run conformer jobs for.
                           If ``None``, conformer jobs will be spawned for all species in self.species_list.
        """
        labels_to_consider = labels if labels is not None else [spc.label for spc in self.species_list]
        log_info_printed = False
        for label in labels_to_consider:
            if not self.species_dict[label].is_ts and self.has_running_conformer_jobs(label):
                species = self.species_dict[label]
                conf_opt_jobs = self.job_dict[label].get('conf_opt', dict())
                conf_sp_jobs = self.job_dict[label].get('conf_sp', dict())
                conformers_note = self.output[label]['conformers']
                first_round = not get_conformer_isomorphism_trsh_history(conformers_note) \
                    and not is_conformer_isomorphism_trsh_exhausted(conformers_note) \
                    and not get_conformer_trsh_levels(conf_opt_jobs.values())
                if first_round:
                    species.conformer_energies = [None] * len(species.conformers)
                    xyzs = species.conformers_before_opt if species.conformers_before_opt is not None \
                        else species.conformers
                elif self.resume_idle_conformer_isomorphism_trsh(label):
                    continue
                else:
                    xyzs = species.conformers
                energies = species.conformer_energies
                conf_sp_on = self.job_types['conf_sp'] and self.conformer_sp_level != self.conformer_opt_level
                for i, xyz in enumerate(xyzs):
                    if i in conf_opt_jobs or i in conf_sp_jobs or (i < len(energies) and energies[i] is not None):
                        continue
                    if first_round and conf_sp_on and i < len(species.conformers) and species.conformers[i] != xyz:
                        self.run_sp_job(label=label, level=self.conformer_sp_level, conformer=i)
                    else:
                        self.run_job(label=label,
                                     xyz=xyz,
                                     job_type='conf_opt',
                                     level_of_theory=self.conformer_opt_level,
                                     conformer=i,
                                     )
                continue
            if not self.species_dict[label].is_ts and self.resume_idle_conformer_isomorphism_trsh(label):
                continue
            if not self.species_dict[label].is_ts and not self.output[label]['job_types']['opt'] \
                    and 'opt' not in self.job_dict[label] and 'composite' not in self.job_dict[label] \
                    and all([e is None for e in self.species_dict[label].conformer_energies]) \
                    and self.species_dict[label].number_of_atoms > 1 and not self.output[label]['paths']['geo'] \
                    and self.species_dict[label].yml_path is None and not self.output[label]['convergence'] \
                    and (self.job_types['conf_opt'] and label not in self.dont_gen_confs
                         or self.species_dict[label].get_xyz(generate=False) is None):
                # This is not a TS, opt (/composite) did not converge nor is it running, and conformer energies were
                # not set. Also, either 'conf_opt' are set to True in job_types (and it's not in dont_gen_confs),
                # or they are set to False (or it's in dont_gen_confs), but the species has no 3D information.
                # Generate conformers.
                if not log_info_printed:
                    logger.info('\nStarting (non-TS) species conformational analysis...\n')
                    log_info_printed = True
                if self.species_dict[label].force_field == 'cheap':
                    # Just embed in RDKit and use MMFF94s for opt and energies.
                    # The geometry is handed to process_conformers() as the single conformer rather
                    # than assigned to initial_xyz here: that method only spawns jobs for a species
                    # whose geometry is still unknown, so assigning initial_xyz first silences it
                    # and a species reaching this branch with opt turned off never gets its
                    # freq/sp/rotor jobs.
                    if self.species_dict[label].initial_xyz is None and not self.species_dict[label].conformers:
                        xyz = self.species_dict[label].get_xyz()
                        if xyz is not None:
                            self.species_dict[label].conformers = [xyz]
                else:
                    # Run the combinatorial method w/o fitting a force field.
                    n_confs = self.n_confs if self.species_dict[label].multi_species is None else 1
                    self.species_dict[label].generate_conformers(
                        n_confs=n_confs,
                        e_confs=self.e_confs,
                        plot_path=os.path.join(self.project_directory, 'output', 'Species',
                                               label, 'geometry', 'conformers'))
                self.process_conformers(label)
            # TSs:
            elif self.species_dict[label].is_ts \
                    and self.species_dict[label].tsg_spawned \
                    and not self.species_dict[label].ts_conf_spawned \
                    and not any(job_name.startswith('tsg') for job_name in self.running_jobs.get(label, list())) \
                    and all([tsg.success is not None for tsg in self.species_dict[label].ts_guesses]) \
                    and any([tsg.success for tsg in self.species_dict[label].ts_guesses]):
                # This is a TS Species for which all TSGs were spawned, but conformers haven't been spawned,
                # and all tsg.success flags contain a values (either ``True`` or ``False``), so they are done.
                # We're ready to spawn conformer jobs for this TS Species
                self.run_ts_conformer_jobs(label=label)
                self.species_dict[label].ts_conf_spawned = True
            if label in self.dont_gen_confs \
                    and (self.species_dict[label].initial_xyz is not None
                         or self.species_dict[label].final_xyz is not None
                         or len(self.species_dict[label].conformers)) \
                    and not self.species_dict[label].is_ts:
                # The species was defined with xyzs.
                self.process_conformers(label)

    def run_ts_conformer_jobs(self, label: str):
        """
        Spawn opt jobs at the ts_guesses level of theory for the TS guesses.

        When only a single guess succeeded, its geometry is optimized directly. The reported
        provenance (relative energy, ``chosen_ts_method``, ``successful_methods`` and the guess
        log path) is taken from that same guess rather than from ``ts_guesses[0]``: several TS
        adapters append ``success=False`` guesses, so the first entry of ``ts_guesses`` is not
        necessarily the guess whose coordinates are being optimized.

        Args:
            label (str): The TS species label.
        """
        self.species_dict[label].cluster_tsgs()
        plotter.save_conformers_file(
            project_directory=self.project_directory,
            label=label,
            xyzs=[tsg.initial_xyz for tsg in self.species_dict[label].ts_guesses],
            level_of_theory=self.ts_guess_level,
            multiplicity=self.species_dict[label].multiplicity,
            charge=self.species_dict[label].charge,
            is_ts=True,
            ts_methods=[f'{tsg.method} '
                        f'{tsg.method_direction if tsg.method_direction is not None else ""} '
                        f'{tsg.method_index if tsg.method_index is not None else ""} '
                        for tsg in self.species_dict[label].ts_guesses],
            before_optimization=True,
        )
        successful_tsgs = [tsg for tsg in self.species_dict[label].ts_guesses if tsg.success]
        if len(successful_tsgs) > 1:
            xyzs = [tsg.initial_xyz for tsg in successful_tsgs]
            piped_indices = self.pipe_planner.try_pipe_ts_opt(label, xyzs, self.ts_guess_level)
            # conf_opt jobs still running (e.g., restored from a previous session) are superseded by the
            # conformers spawned below: cancel them and stop tracking them.
            conf_opt_jobs = self.job_dict[label].get('conf_opt', dict())
            for job_name in [name for name in self.running_jobs.get(label, list()) if 'conf_opt' in name]:
                job = conf_opt_jobs.pop(get_i_from_job_name(job_name), None)
                if job is not None:
                    job.delete()
                self.running_jobs[label].remove(job_name)
            if not piped_indices:
                self.job_dict[label]['conf_opt'] = dict()
            for i, tsg in enumerate(successful_tsgs):
                tsg.conformer_index = i  # Store the conformer index to match them later.
                if i in piped_indices:
                    continue
                if 'conf_opt' not in self.job_dict[label]:
                    self.job_dict[label]['conf_opt'] = dict()
                self.run_job(label=label,
                             xyz=tsg.initial_xyz,
                             level_of_theory=self.ts_guess_level,
                             job_type='conf_opt',
                             conformer=i,
                             )
        elif len(successful_tsgs) == 1:
            if 'opt' not in self.job_dict[label].keys() and 'composite' not in self.job_dict[label].keys():
                # proceed only if opt (/composite) not already spawned
                rxn = ''
                if self.species_dict[label].rxn_label is not None:
                    rxn = ' of reaction ' + self.species_dict[label].rxn_label
                logger.info(f'Only one TS guess is available for species {label}{rxn}, '
                            f'using it for geometry optimization')
                chosen_tsg = successful_tsgs[0]
                chosen_tsg.energy = 0.0
                self.species_dict[label].initial_xyz = chosen_tsg.initial_xyz
                self.species_dict[label].mol_from_xyz(get_cheap=False)
                if not self.composite_method:
                    self.run_opt_job(label, fine=self.fine_only)
                else:
                    self.run_composite_job(label)
                self.species_dict[label].chosen_ts_method = chosen_tsg.method
                self.species_dict[label].successful_methods = [chosen_tsg.method]
                paths_key, log_path = _ts_guess_path_provenance(chosen_tsg)
                if paths_key and log_path:
                    self.output[label]['paths'][paths_key] = log_path

    def run_opt_job(self, label: str, fine: bool = False):
        """
        Spawn a geometry optimization job. The initial guess is taken from the `initial_xyz` attribute.

        Args:
            label (str): The species label.
            fine (bool): Whether a fine grid should be used during optimization.
        """
        if 'opt' not in self.job_dict[label].keys():  # Check whether opt jobs have been spawned yet.
            # we're spawning the first opt job for this species
            self.job_dict[label]['opt'] = dict()
        self.species_dict[label].initial_xyz = self.species_dict[label].initial_xyz \
                                               or self.species_dict[label].get_xyz(generate=False)
        if self.species_dict[label].initial_xyz is None:
            raise SpeciesError(f'Cannot execute opt job for {label} without xyz (got None for Species.initial_xyz)')
        label_single_spc = None
        key = None
        if self.species_dict[label].multi_species:
            key = 'fine' if fine else 'opt'
            if self.output_multi_spc[self.species_dict[label].multi_species].get(key, False):
                return
            label_single_spc = label
            label = [species.label for species in self.species_list
                     if species.multi_species == self.species_dict[label].multi_species]
        self.run_job(label=label, 
                     xyz=self.species_dict[label].initial_xyz if isinstance(label, str) else None,
                     level_of_theory=self.opt_level,
                     job_type='opt', 
                     fine=fine)
        if label_single_spc is not None and key is not None:
            self.output_multi_spc[self.species_dict[label_single_spc].multi_species][key] = True

    def run_composite_job(self, label: str):
        """
        Spawn a composite job (e.g., CBS-QB3) using 'final_xyz' for species ot TS 'label'.

        Args:
            label (str): The species label.
        """
        if not self.composite_method:
            raise SchedulerError(f'Cannot run {label} as a composite method without specifying a method.')
        if 'composite' not in self.job_dict[label].keys():  # Check whether composite jobs have been spawned yet.
            # We're spawning the first composite job for this species.
            self.job_dict[label]['composite'] = dict()
        xyz = self.species_dict[label].final_xyz if self.species_dict[label].final_xyz is not None \
            else self.species_dict[label].initial_xyz
        if self.species_dict[label].multi_species:
            if self.output_multi_spc[self.species_dict[label].multi_species].get('composite', False):
                return
            self.output_multi_spc[self.species_dict[label].multi_species]['composite'] = True
            label = [species.label for species in self.species_list
                     if species.multi_species == self.species_dict[label].multi_species]
        self.run_job(label=label, xyz=xyz, level_of_theory=self.composite_method, job_type='composite',
                     fine=self.job_types['fine'])

    def run_freq_job(self, label):
        """
        Spawn a freq job using 'final_xyz' for species ot TS 'label'.
        If this was originally a composite job, run an appropriate separate freq job outputting the Hessian.

        Args:
            label (str): The species label.
        """
        if 'freq' not in self.job_dict[label].keys():  # Check whether freq jobs have been spawned yet.
            # We're spawning the first freq job for this species.
            self.job_dict[label]['freq'] = dict()
        if self.species_dict[label].multi_species:
            if self.output_multi_spc[self.species_dict[label].multi_species].get('freq', False):
                return
            self.output_multi_spc[self.species_dict[label].multi_species]['freq'] = True
            label = [species.label for species in self.species_list
                     if species.multi_species == self.species_dict[label].multi_species]
        if self.job_types['freq']:
            self.run_job(label=label, xyz=self.species_dict[label].get_xyz(generate=False),
                         level_of_theory=self.freq_level, job_type='freq')

    def get_opt_job_for_sp(self, label: str, level: Level | None = None) -> JobAdapter | None:
        """
        Get the optimization job of this session that ran at the sp level of a species.

        This job made the geometry of the species, and ran at the level that the sp job would run at. There is none
        if the configured sp and opt levels differ, if the method is composite, or for a TS at an xtb level.

        Args:
            label (str): The species label.
            level (Level, optional): The sp level. Defaults to ``self.sp_level``.

        Returns:
            JobAdapter | None: The optimization job, or ``None`` if there is none.
        """
        level = level or self.sp_level
        if level != self.opt_level or self.composite_method \
                or (level.software == 'xtb' and self.species_dict[label].is_ts):
            return None
        sp_level = with_gaussian_basis_name(self.get_job_level(label, level, 'sp'))
        geo_path = self.output[label].get('paths', dict()).get('geo')
        return next((job for job in self.job_dict.get(label, dict()).get('opt', dict()).values()
                     if geo_path and job.local_path_to_output_file == geo_path
                     and with_gaussian_basis_name(job.level) == sp_level), None)

    def sp_reuses_opt_output(self, label: str, level: Level | None = None) -> bool:
        """
        Whether the sp energy of a species is parsed from its optimization output, so that no sp job is needed.

        This holds when ``get_opt_job_for_sp`` finds an optimization job, unless the job ran in Molpro, or in xtb for
        a TS. The software is that of the job, so an adaptive level decides it where one applies.

        Args:
            label (str): The species label.
            level (Level, optional): The sp level. Defaults to ``self.sp_level``.

        Returns:
            bool: ``True`` if the optimization output serves as the sp output.
        """
        opt_job = self.get_opt_job_for_sp(label, level)
        return opt_job is not None and opt_job.level.software != 'molpro' \
            and not (opt_job.level.software == 'xtb' and self.species_dict[label].is_ts)

    def lacks_active_space(self, label: str, level: Level | None) -> bool:
        """
        Check whether a multireference (MRCI or RS2) sp of a species cannot run since no active space is known.

        Args:
            label (str): The species label.
            level (Level, optional): The sp level of theory. ``None`` means no sp level is set.

        Returns:
            bool: ``True`` if the level is MRCI or RS2 and the species has no active space.
        """
        if level is None:
            return False
        return ('mrci' in level.method or 'rs2' in level.method) and self.species_dict[label].active is None

    def get_conformer_sp_level(self, label: str) -> Level:
        """
        Get the level of theory the conformer sp jobs of a species run at, including adaptive levels.

        Args:
            label (str): The species label.

        Returns:
            Level: The conformer sp level of theory.
        """
        return self.get_job_level(label, self.conformer_sp_level, 'conf_sp')

    def fail_sp_with_no_active_space(self,
                                     label: str,
                                     level: Level,
                                     prelim_path: str | None = None,
                                     ):
        """
        Record that the multireference sp of a species cannot run since no active space is known.
        Logs one ERROR and adds one error entry per species, however often it is called.

        Args:
            label (str): The species label.
            level (Level): The multireference sp level of theory.
            prelim_path (str, optional): The CCSD prelim output no active space could be parsed from.
        """
        reason = f'Cannot run the {level.method} sp job of {label}: no active space is known'
        if reason in self.output[label]['errors']:
            return
        source = f' (none could be parsed from the CCSD output {prelim_path})' if prelim_path else ''
        logger.error(f'{reason}{source}. Not running the sp job of {label}.')
        self.output[label]['errors'] += f'Error: {reason}; '

    def get_asked_sp_level(self, label: str) -> Level:
        """Get the level at which the main sp job of a species runs."""
        return self.get_job_level(label, self.sp_level, 'sp')

    def drop_sp_at_another_level(self, label: str) -> bool:
        """
        Drop the stored sp results of a species if they are not at the asked sp level, and return whether it did so.
        An energy of an unknown level is kept with a warning. ``opt_level`` is the level of an energy that an older ARC
        read from the opt output, unless adaptive levels are used, or the asked level differs from it only by what
        ``opt_level`` does not hold, e.g., the dispersion. A species that converged with no sp path had no sp, since an
        energy that is taken from the opt output on purpose has that output as its sp path. IRC species need no sp.
        """
        species, output = self.species_dict[label], self.output[label]
        paths = output.get('paths', dict())
        if not self.job_types['sp'] or self.composite_method or self.sp_level is None:
            return False
        had_no_sp = output['convergence'] and not paths.get('sp') and (species.is_ts or species.irc_label is None)
        if not had_no_sp and (not paths.get('sp') or not output['job_types'].get('sp')):
            return False
        asked_level = self.get_asked_sp_level(label)
        if had_no_sp:
            self.labels_with_no_sp.append(label)
            opt_level = get_level_name(species.opt_level) if species.opt_level else 'an unknown level'
            source = f', its energy is from the optimization at {opt_level}' \
                if species.e_elect is not None and not paths.get('composite') else ''
            logger.warning(f'No sp ran for {label}{source}. Running its sp at {get_level_name(asked_level)}.')
            self.drop_sp(label)
            return True
        asked, stored = get_level_name(asked_level), species.sp_level and get_level_name(species.sp_level)
        if not stored and species.opt_level and paths['sp'] == paths.get('geo') and self.adaptive_levels is None:
            opt = get_level_name(species.opt_level)
            stored = opt if opt == asked or opt != get_level_name(asked_level.simple()) else None
        if not stored and label not in self.labels_with_unknown_sp_level:
            self.labels_with_unknown_sp_level.append(label)
            logger.warning(f'The level of the stored sp energy of {label} is not known. It is kept and taken as '
                           f'{asked}. If it is at another level, write that level as "sp_level" of {label} in the '
                           f'restart file, and ARC will run the sp again.')
        if not stored or stored == asked:
            return False
        logger.warning(f'The stored sp energy of {label} was computed at {stored}. Running its sp at {asked}.')
        self.drop_sp(label)
        return True

    def drop_sp(self, label: str):
        """Drop the sp results of a species, and the energy checks of the reactions in which it takes part."""
        species, output = self.species_dict[label], self.output[label]
        paths = output['paths']
        paths.update({key: '' for key in ('sp', 'sp_sol', 'sp_no_sol') if key in paths})
        output['job_types']['sp'], output['convergence'] = False, None
        self.output_multi_spc.get(species.multi_species, dict()).pop('sp', None)
        species.e_elect, species.t1, species.sp_level = None, None, None
        self.record_job_level(label=label, job_key='sp', level=None)
        for rxn in self.rxn_list:
            if label in rxn.reactants + rxn.products + [rxn.ts_label]:
                rxn.ts_species.ts_checks.update({'E0': None, 'e_elect': None})

    def run_sp_job(self,
                   label: str,
                   level: Level | None = None,
                   conformer: int | None = None,
                   ):
        """
        Spawn a single point job using 'final_xyz' for species or a TS represented by 'label'.
        If the method is MRCI, first spawn a simple CCSD(T) job, and use orbital determination to run the MRCI job.

        Args:
            label (str): The species label.
            level (Level): An alternative level of theory to run at. If ``None``, self.sp_level will be used.
            conformer (int): The conformer number.
        """
        level = level or self.sp_level
        if self.job_types['conf_sp'] and conformer is not None and self.conformer_sp_level != self.conformer_opt_level:
            conformer_sp_level = self.get_conformer_sp_level(label)
            if self.lacks_active_space(label, conformer_sp_level):
                self.fail_sp_with_no_active_space(label=label, level=conformer_sp_level)
                if self.species_dict[label].is_ts:
                    for tsg in self.species_dict[label].ts_guesses:
                        if tsg.conformer_index == conformer:
                            tsg.energy = None
                elif conformer < len(self.species_dict[label].conformer_energies):
                    self.species_dict[label].conformer_energies[conformer] = None
                return
            self.run_job(label=label,
                         xyz=self.species_dict[label].conformers[conformer],
                         level_of_theory=self.conformer_sp_level,
                         job_type='conf_sp',
                         conformer=conformer)
            return
        opt_job = self.get_opt_job_for_sp(label, level)
        if self.sp_reuses_opt_output(label, level):
            logger.info(f'Not running an sp job for {label} at {level} since the optimization was done at the '
                        f'same level of theory. Using the optimization output to parse the sp energy.')
            opt_job.rename_output_file()
            self.post_sp_actions(label=label, sp_path=opt_job.local_path_to_output_file, level=opt_job.level,
                                 job=opt_job)
            return

        if 'sp' not in self.job_dict[label].keys():
            self.job_dict[label]['sp'] = dict()
        if self.composite_method:
            raise SchedulerError(f'run_sp_job() was called for {label} which has a composite method level of theory')
        sp_level = self.get_job_level(label, level, 'sp')
        is_multireference = 'mrci' in sp_level.method or 'rs2' in sp_level.method
        if self.job_types['sp'] and opt_job is None and level == self.opt_level \
                and self.output[label]['paths'].get('geo') \
                and not (level.software == 'xtb' and self.species_dict[label].is_ts) \
                and not (is_multireference and self.job_dict[label]['sp']):
            logger.info(f'Running an sp job for {label} at {sp_level}: no optimization job of this session is known '
                        f'to have made its geometry at this level.')
        if is_multireference:
            prelim_level = 'ccsd/cc-pvdz'
            if self.job_dict[label]['sp'] or self.get_job_level(label, prelim_level, 'sp') != prelim_level:
                prelim_path = self.output[label]['paths']['sp'] if self.job_dict[label]['sp'] else ''
                if self.species_dict[label].active is None and prelim_path:
                    self.species_dict[label].active = parser.parse_active_space(
                        sp_path=prelim_path,
                        species=self.species_dict[label])
                if self.lacks_active_space(label, sp_level):
                    self.fail_sp_with_no_active_space(label=label, level=sp_level, prelim_path=prelim_path)
                    self.output[label]['paths']['sp'] = ''
                    self.record_job_level(label=label, job_key='sp', level=None)
                    return
            else:
                logger.info(f'Running a CCSD/cc-pVDZ job for {label} before the multireference job')
                self.run_job(label=label,
                             xyz=self.species_dict[label].get_xyz(generate=False),
                             level_of_theory=prelim_level,
                             job_type='sp')
                return
        if self.job_types['sp']:
            if self.species_dict[label].multi_species:
                if self.output_multi_spc[self.species_dict[label].multi_species].get('sp', False):
                    return
                self.output_multi_spc[self.species_dict[label].multi_species]['sp'] = True
                label = [species.label for species in self.species_list
                         if species.multi_species == self.species_dict[label].multi_species]
            self.run_job(label=label,
                         xyz=self.species_dict[label].get_xyz(generate=False),
                         level_of_theory=level,
                         job_type='sp',
                         )

    def run_scan_jobs(self, label: str):
        """
        Spawn rotor scan jobs using 'final_xyz' for species (or TS).

        Args:
            label (str): The species label.
        """
        if self.job_types['rotors'] and isinstance(self.species_dict[label].rotors_dict, dict):
            ess_rotor_indices = []  # Collected for potential pipe batching below.
            for i, rotor in self.species_dict[label].rotors_dict.items():
                if is_reactive_ring_rejection(rotor):
                    continue
                if rotor['scan_path'] and os.path.isfile(rotor['scan_path']):
                    continue
                # Since this function is relevant for in multiple cases, all cases are listed for debugging
                # [have not started] success = None, and scan_path = ''
                # [first time calculating] success = None, and scan_path = ''
                # [converged, good] success = True, and scan_path is file
                # [converged, invalidated] success = False, and scan_path is file
                # [previous converged, troubleshooting] success = None, and scan_path (previous scan) is file
                # [previous converged, lower conformer] success = None, and scan_path (previous scan) is file
                # [not a torsion] success = False, and scan_path = ''
                if rotor['success'] is not None:
                    if rotor['scan_path'] and not os.path.isfile(rotor['scan_path']):
                        # For some reason the output file does not exist.
                        rotor['success'] = None
                    else:
                        continue
                torsions = rotor['torsion']
                if not isinstance(torsions[0], list):
                    # Check that a 1D rotor is not linear.
                    coords = xyz_to_coords_list(self.species_dict[label].get_xyz())
                    v1 = [c1 - c2 for c1, c2 in zip(coords[torsions[0]], coords[torsions[1]])]
                    v2 = [c2 - c1 for c1, c2 in zip(coords[torsions[1]], coords[torsions[2]])]
                    v3 = [c1 - c2 for c1, c2 in zip(coords[torsions[2]], coords[torsions[3]])]
                    angle1, angle2 = get_angle(v1, v2, units='degs'), get_angle(v2, v3, units='degs')
                    if any([is_angle_linear(angle, tolerance=0.3) for angle in [angle1, angle2]]):
                        # This is not a torsional mode, invalidate rotor.
                        rotor['success'] = False
                        rotor['invalidation_reason'] = \
                            f'not a torsional mode (angles = {angle1:.2f}, {angle2:.2f} degrees)'
                        continue
                directed_scan_type = rotor['directed_scan_type'] if 'directed_scan_type' in rotor else ''

                if directed_scan_type != 'ess':
                    # This is a directed scan.
                    # Check that this job isn't already running on the server (from a restarted project).
                    if 'directed_scan' not in self.job_dict[label].keys():
                        # We're spawning the first brute force scan jobs for this species.
                        self.job_dict[label]['directed_scan'] = dict()
                    # Check that this job isn't already running on the server (from a restarted project).
                    for directed_scan_job in self.job_dict[label]['directed_scan'].values():
                        if directed_scan_job.torsions == torsions \
                                and directed_scan_job.job_name in self.running_jobs[label]:
                            break
                    else:
                        if 'cont' in directed_scan_type:
                            for directed_pivots, job in self.job_dict[label]['directed_scan'].items():
                                if directed_pivots == rotor['pivots'] \
                                        and self.job_dict[label]['directed_scan'][directed_pivots]:
                                    # The previous job hasn't finished.
                                    break
                            else:
                                self.spawn_directed_scan_jobs(label, rotor_index=i)
                        else:
                            self.spawn_directed_scan_jobs(label, rotor_index=i)
                elif not self.rotor_scan_owed_to_a_pipe_run(self.species_dict[label], i):
                    # This is a "normal" ESS scan (not directed). Collect for potential pipe batching.
                    ess_rotor_indices.append(i)

            # Attempt to batch ESS scans through pipe mode; fall back per-rotor for the rest.
            # run_scan_jobs() is also called from the restart loop in __init__, which runs before the
            # pipe planner is constructed. Batching is an optimization, so without a planner every
            # rotor is scanned individually.
            pipe_planner = getattr(self, 'pipe_planner', None)
            piped_rotors = pipe_planner.try_pipe_rotor_scans_1d(label, ess_rotor_indices) \
                if ess_rotor_indices and pipe_planner is not None else set()
            for i in ess_rotor_indices:
                if i in piped_rotors:
                    continue
                rotor = self.species_dict[label].rotors_dict[i]
                torsions = rotor['torsion']
                if 'scan' not in self.job_dict[label].keys():
                    self.job_dict[label]['scan'] = dict()
                for scan_job in self.job_dict[label]['scan'].values():
                    if torsions == scan_job.torsions and scan_job.job_name in self.running_jobs[label]:
                        break
                else:
                    job_label = label
                    if self.species_dict[label].multi_species:
                        if self.output_multi_spc[self.species_dict[label].multi_species].get('scan', False):
                            return
                        self.output_multi_spc[self.species_dict[label].multi_species]['scan'] = True
                        job_label = [species.label for species in self.species_list
                                     if species.multi_species == self.species_dict[label].multi_species]
                    try:
                        self.run_job(label=job_label,
                                     xyz=self.species_dict[label].get_xyz(generate=False),
                                     level_of_theory=self.scan_level,
                                     job_type='scan',
                                     torsions=torsions,
                                     rotor_index=i,
                                     )
                    except NotImplementedError as e:
                        logger.warning(f'Not scanning rotor {rotor["pivots"]} of {label} in ESS: {e}')
                        rotor['success'] = False
                        rotor['invalidation_reason'] = f'the scan is not implemented for the ESS: {e}'
                        self.save_restart_dict()

    def run_irc_job(self, label, irc_direction='forward'):
        """
        Spawn an IRC job. A job refused with an ``InputError`` when it is created is recorded as a failed IRC
        (see ``record_failed_irc()``).

        Args:
            label (str): The species label.
            irc_direction (str): The IRC job direction, either 'forward' or 'reverse'.
        """
        try:
            self.run_job(label=label,
                         xyz=self.species_dict[label].get_xyz(generate=False),
                         level_of_theory=self.irc_level,
                         job_type='irc',
                         irc_direction=irc_direction,
                         )
        except InputError as e:
            self.record_failed_irc(label=label, job=None, ess_status=dict(error=str(e)),
                                   irc_direction=irc_direction)

    def run_orbitals_job(self, label):
        """
        Spawn orbitals job used for molecular orbital visualization.
        Currently supporting QChem for printing the orbitals, the output could be visualized using IQMol.

        Args:
            label (str): The species label.
        """
        self.run_job(label=label,
                     xyz=self.species_dict[label].get_xyz(generate=False),
                     level_of_theory=self.orbitals_level,
                     job_type='orbitals',
                     )

    def run_stability_job(self,
                          label: str,
                          opt_job: JobAdapter,
                          ) -> bool:
        """
        Spawn a wavefunction stability analysis job for a TS or for a species that optimized restricted.

        The analysis is spawned from the optimization, before the frequency job, the single point
        and the IRC of that species, so the reference every one of them would be computed on is
        measured while it can still be changed. Its level comes from the optimization job, its
        geometry is the one that optimization converged to, and its orbitals are the ones that
        optimization wrote, so its SCF reproduces the wavefunction under test rather than whichever
        solution a fresh SCF reaches: without them Gaussian falls back to ``guess=mix``, whose
        deliberately symmetry-broken SCF is a different wavefunction, and ORCA converges from its
        own initial guess.

        It is spawned at most once per species, recorded on the species as
        ``stability_analysis_ran`` so a restart does not spawn a second one, and only where every
        one of the following holds: the species is a TS or its optimization declared a restricted
        reference, which is the only reference the analysis can inform, since a restricted solution
        gives the same energy as an unrestricted one if and only if it is stable; the optimization
        is a submitted ESS job, which a pipe task is not; that job's ESS is in
        ``STABILITY_ANALYSIS_ADAPTERS``; its level is DFT or Hartree-Fock, the only ones either of those
        ESSs offers the analysis for; and the species still holds the checkfile that optimization
        wrote, which is ESS-specific, a ``.chk`` for Gaussian and a ``.gbw`` for ORCA. Each refusal
        is logged and the caller runs the jobs that follow unchanged.

        A job that ran in an ESS for which ARC has not implemented the analysis is reported as a
        warning once per ESS per run, rather than once per species: the condition holds for every
        species that ESS runs, so it is a statement about the run and not about the species that
        happened to reach it first.

        WHAT THE ANALYSIS IS FOR ON A SPECIES THAT IS NOT A TS, given that it is expected to return
        'stable' nearly every time: well under a few per cent of closed-shell equilibrium
        geometries are RHF -> UHF unstable, and a well is not where instabilities are looked for.
        Its value is what a 'stable' verdict licenses rather than what an unstable one reports. A
        well verified stable has identical restricted and unrestricted energies, so comparing it
        against a TS that ARC has made unrestricted is a comparison on one surface rather than
        across two; without the verdict that cannot be asserted. It also catches an undeclared
        singlet biradical, whose restricted energy is wrong and which nothing else in ARC detects.

        Args:
            label (str): The species label.
            opt_job (JobAdapter): The optimization job whose wavefunction is tested.

        Returns: bool
            Whether a stability analysis job was spawned.
        """
        species = self.species_dict[label]
        if not self.job_types.get('stability', False) or species.stability_analysis_ran:
            return False
        job_adapter = getattr(opt_job, 'job_adapter', None)
        level = getattr(opt_job, 'level', None)
        checkfile = getattr(opt_job, 'local_path_to_check_file', None)
        xyz = species.get_xyz(generate=False)
        if job_adapter is None or xyz is None:
            logger.info(f'Not running a wavefunction stability analysis for {label}: its optimization job is '
                        f'not a submitted ESS job, so the wavefunction under test is not reachable.')
            return False
        if not species.is_ts and job_scf_reference_is_restricted(opt_job) is not True:
            logger.info(f'Not running a wavefunction stability analysis for {label}: it is not a transition '
                        f'state and its optimization did not declare a restricted reference, which is the '
                        f'only reference the analysis can inform.')
            return False
        if job_adapter not in STABILITY_ANALYSIS_ADAPTERS:
            if job_adapter not in self.stability_unimplemented_ess:
                self.stability_unimplemented_ess.add(job_adapter)
                logger.warning(f'Not running a wavefunction stability analysis for {label}: ARC implements the '
                               f'analysis for {", ".join(sorted(STABILITY_ANALYSIS_ADAPTERS))} only, and the '
                               f'optimization job ran in {job_adapter}. No stability analysis will run for any '
                               f'species whose jobs run in {job_adapter}. This message is reported once per ESS.')
            return False
        if not level_admits_a_broken_symmetry_reference(level):
            logger.info(f'Not running a wavefunction stability analysis for {label}: {job_adapter} offers it for '
                        f'DFT and Hartree-Fock levels only, and the optimization job ran at {level}.')
            return False
        if checkfile is None or not os.path.isfile(checkfile):
            logger.info(f'Not running a wavefunction stability analysis for {label}: its optimization job left '
                        f'no checkfile to read the tested wavefunction from.')
            return False
        species_checkfile = species.checkfile
        if species_checkfile is None or not os.path.isfile(species_checkfile) \
                or os.path.realpath(species_checkfile) != os.path.realpath(checkfile):
            logger.info(f'Not running a wavefunction stability analysis for {label}: the species does not hold '
                        f'the checkfile its optimization job wrote.')
            return False
        self.run_job(label=label,
                     xyz=xyz,
                     level_of_theory=level,
                     job_type='stability',
                     job_adapter=job_adapter,
                     )
        species.stability_analysis_ran = True
        return True

    def spawn_post_stability_jobs(self, label: str):
        """
        Resume the work a wavefunction stability analysis was holding, once its verdict is in.

        ``spawn_post_opt_jobs`` records the optimization job it was called for on the species as
        ``stability_pending_opt_job`` and returns without enqueueing anything whenever it spawns a
        stability analysis, so that no Hessian, energy or reaction path is computed on a reference
        that is still under test. This method is what releases that work, and it is reached for
        every stability job that leaves ``running_jobs``, whether it converged, errored or was
        never parsed, so a species is not held by an analysis that produced no verdict.

        A verdict ARC acts on, which ``adopted_reference_is_unrestricted`` defines, re-optimizes the
        species instead of releasing the held work. The re-optimization runs at the optimization
        level, starts from the geometry the first optimization converged to, and is unrestricted,
        because ``is_species_restricted`` reads the adopted verdict off the species. Re-optimizing
        is what makes an adoption correct: the restricted geometry is a stationary point of the
        restricted surface only, so a Hessian computed there on the broken-symmetry reference sits
        at a non-stationary point and can report imaginary modes that belong to the mismatch rather
        than to the molecule. Its own completion re-enters ``spawn_post_opt_jobs``, which spawns no
        second analysis and releases the frequency, single point and IRC onto the geometry and the
        reference they belong with.

        AT MOST ONE RE-OPTIMIZATION per species, recorded on the species as
        ``stability_reoptimized`` and written to the restart file, so a run resumed between the
        analysis and the re-optimization cannot spawn a second one.

        THE ORBITALS THE RE-OPTIMIZATION STARTS FROM are the analysis' own where the ESS relaxed
        into the lower solution, which its verdict reports as ``followed_to_stable``, and none
        otherwise. ORCA follows an instability it finds and writes the relaxed orbitals to the
        analysis job's ``input.gbw``, which is the broken-symmetry solution the re-optimization is
        meant to sit on. Gaussian's ``stable=(rext,noopt)`` reports an instability without
        following it, so its checkfile still holds the restricted orbitals; handing those to an
        unrestricted SCF returns it to the very solution the analysis rejected, since a restricted
        solution is a stationary point of the unrestricted equations too. Dropping the checkfile
        sends the job to ``guess=mix``, whose deliberately symmetry-broken guess is what finds the
        lower solution.

        Args:
            label (str): The species label.
        """
        species = self.species_dict[label]
        job_name = species.stability_pending_opt_job
        if job_name is None:
            return
        species.stability_pending_opt_job = None
        if adopted_reference_is_unrestricted(species) and not species.stability_reoptimized:
            species.stability_reoptimized = True
            self.adopt_stability_orbitals(label=label)
            opt_job = self.job_dict.get(label, dict()).get('opt', dict()).get(job_name)
            xyz = species.final_xyz or species.initial_xyz
            species.initial_xyz = xyz
            logger.info(f'Re-optimizing {label} with an unrestricted reference, which its wavefunction stability '
                        f'analysis found lower than the restricted one its geometry was optimized on.')
            self.run_job(label=label,
                         xyz=xyz,
                         level_of_theory=self.opt_level,
                         job_type='opt',
                         fine=getattr(opt_job, 'fine', self.job_types['fine']),
                         )
            return
        self.spawn_post_opt_jobs(label=label, job_name=job_name)

    def release_held_stability_work(self, label: str | None = None):
        """
        Release the post-optimization work of every species held for an analysis that is not running.

        A species holds a ``stability_pending_opt_job`` from the moment its wavefunction stability
        analysis is spawned until ``spawn_post_stability_jobs`` releases it, and both of those are
        written to the restart file. A run resumed in between finds the record but not the job,
        since a finished job is not restored into ``running_jobs``, so this is what reaches
        ``spawn_post_stability_jobs`` for it. A species whose analysis is still queued is left
        alone; the main loop reaches it when that job ends.

        Args:
            label (str, optional): A single species label to release, or ``None`` for all of them.
        """
        labels = [label] if label is not None else list(self.species_dict.keys())
        for spc_label in labels:
            species = self.species_dict.get(spc_label)
            if species is None or getattr(species, 'stability_pending_opt_job', None) is None \
                    or spc_label not in self.output:
                continue
            if any('stability' in job_name for job_name in self.running_jobs.get(spc_label, list())):
                continue
            logger.info(f'Releasing the jobs {spc_label} was holding for a wavefunction stability verdict, '
                        f'which no running analysis of its will deliver.')
            self.spawn_post_stability_jobs(label=spc_label)

    def adopt_stability_orbitals(self, label: str):
        """
        Hand a species the orbitals its wavefunction stability analysis relaxed into, or none.

        A verdict reporting ``followed_to_stable`` was measured by an ESS that rotated the unstable
        orbitals, re-converged the SCF and reached a stable solution, and wrote that solution to
        the analysis job's own orbitals file. That file is the broken-symmetry reference, so it
        becomes the species' checkfile and seeds the SCF of the job that follows. Any other verdict
        was measured without relaxing anything, so the file the species holds describes the
        reference the analysis rejected and is dropped rather than passed on.

        Args:
            label (str): The species label.
        """
        species = self.species_dict[label]
        verdict = species.derived_stability_verdict
        checkfile = None
        if isinstance(verdict, dict) and verdict.get('followed_to_stable'):
            stability_jobs = self.job_dict.get(label, dict()).get('stability', dict())
            for job in stability_jobs.values():
                path = getattr(job, 'local_path_to_check_file', None)
                if path is not None and os.path.isfile(path):
                    checkfile = path
        species.checkfile = checkfile

    def stability_verdict_can_be_honoured(self, label: str) -> bool:
        """
        Check whether every ESS this species' E0 is built from can be given a broken-symmetry reference.

        Acting on a wavefunction-stability verdict re-optimizes the species and computes its
        Hessian and its electronic energy on the lower, symmetry-broken solution. An unrestricted
        SCF reaches that solution only from a reference composed to break the spin symmetry, which
        the adapters in ``SYMMETRY_BREAKING_ADAPTERS`` compose and the rest do not: an adapter
        absent from that set writes one spin-symmetric determinant, whose SCF converges back to
        the restricted solution the verdict rejected. A geometry composed by one adapter and an
        energy by another is the standard arrangement, so a verdict adopted with only the first of
        them composing a symmetry-broken reference moves the geometry and the Hessian onto the
        lower solution and leaves the energy on the restricted one, and the E0 the run publishes
        sums terms from two surfaces rather than being the lower solution's E0 or the restricted
        one's. The job that could not compose the reference also records an unrestricted memo for
        an SCF that reached the restricted solution, which ``check_scf_reference_consistency``
        then reads as agreement.

        The three levels tested are the ones those terms come from: the optimization, which
        supplies the geometry, the frequency job, which supplies the ZPE, and the single point,
        which supplies the electronic energy. A job type the run does not compute is not tested,
        and a species whose single point runs at its optimization level tests that one level twice
        rather than none.

        A LEVEL AN ADOPTED VERDICT DOES NOT REACH IS NOT TESTED, since its adapter is asked for no
        symmetry-broken reference and so can neither honour a verdict nor fail to. Two kinds of
        level are outside the verdict's reach. A reference-agnostic one, for which ARC writes no
        reference prefix at all, is one; a correlated wavefunction level, whose energy is an
        expansion about a spin-adapted reference rather than the energy of that reference, is the
        other, and ``level_admits_a_broken_symmetry_reference`` tells both from the levels a
        verdict does decide. A single point at a correlated level therefore keeps its restricted
        reference in every adapter alike, and what it costs is a mismatch against the ZPE rather
        than a collapse, which ``check_scf_reference_consistency`` reports.

        What this reports is that every level the verdict does reach is composed by an adapter
        writing a symmetry-broken reference; anything less is reported as not honourable and the
        verdict is measured and logged without being acted on.

        Args:
            label (str): The species label.

        Returns: bool
            Whether adopting the verdict would give this species one reference throughout.
        """
        job_types_and_levels = [('opt', self.opt_level)]
        if self.job_types.get('freq', False):
            job_types_and_levels.append(('freq', self.freq_level))
        if self.job_types.get('sp', False):
            job_types_and_levels.append(('sp', self.sp_level))
        for job_type, level in job_types_and_levels:
            if level is None:
                continue
            level = Level(repr=level, available_ess=get_available_ess(self.ess_settings))
            if not level_admits_a_broken_symmetry_reference(level):
                continue
            job_adapter = self.deduce_job_adapter(level=level, job_type=job_type)
            if job_adapter not in SYMMETRY_BREAKING_ADAPTERS:
                logger.info(f'The wavefunction stability verdict of {label} cannot be acted on: its {job_type} job '
                            f'is composed by the {job_adapter} adapter, which writes no symmetry-broken reference, '
                            f'so the {job_type} of an adopted verdict would converge to the restricted solution '
                            f'while the rest of the species ran on the broken-symmetry one.')
                return False
        return True

    def warn_on_collapsible_unrestricted_reference(self,
                                                   label: str,
                                                   job: JobAdapter,
                                                   ):
        """
        Report a job running an adopted unrestricted reference its adapter cannot keep from collapsing.

        A species carrying an adopted wavefunction-stability verdict runs every job that follows
        it unrestricted, and an unrestricted SCF started from a spin-symmetric guess converges, in
        all but pathological cases, back to the restricted solution the verdict rejected: a
        restricted solution is a stationary point of the unrestricted equations too, so a
        gradient-following SCF sits on it. The job then reports the restricted energy under an
        unrestricted label, which is the energy the analysis found a lower solution than.

        TWO MECHANISMS PREVENT THAT, and the adapters in ``SYMMETRY_BREAKING_ADAPTERS`` write them:
        an orbital guess taken from the broken-symmetry solution, which is Gaussian's
        ``guess=read`` and ORCA's ``!MORead``, and a symmetry-breaking directive that needs no
        guess, which is Gaussian's ``guess=mix`` and ORCA's ``BrokenSym``. Those two adapters
        write whichever of the pair the job admits.

        EVERY OTHER ADAPTER WRITES NEITHER. An adopted verdict was measured by an optimization
        composed by one of the adapters in ``STABILITY_ANALYSIS_ADAPTERS``, so whatever
        broken-symmetry orbitals a later job could start from were written in that ESS's own
        format; a third adapter writes no keyword that reads them, and no symmetry-breaking
        directive either. Whether its ESS could be asked for one is a separate question: this
        reports what ARC composes. The standard arrangement of a geometry from one adapter and an
        energy from another is exactly where this lands, and what it costs is the electronic
        energy the run publishes.

        WHAT REACHES THIS AT ALL. A verdict is adopted only where the adapters composing every
        level of the species the verdict decides write a symmetry-breaking reference, which
        ``stability_verdict_can_be_honoured`` decides, so the geometry, the Hessian and an
        electronic energy at such a level do not reach this. An electronic energy at a correlated
        level does not either: the verdict decides no reference there, so the job composes a
        restricted one and is not a collapse. What does reach this is a job type that decision
        does not cover, the IRC and the rotor scans of an adopted species, composed at a level
        whose adapter writes neither mechanism.

        WHAT IS REPORTED WHERE. The species' output warnings carry
        ``COLLAPSED_REFERENCE_MESSAGE``, once per species, so ``output.yml`` names every species
        the condition was reached for rather than only the first. The log carries the full
        message once per adapter per run, as ``run_stability_job`` reports an adapter with no
        analysis implemented, since the statement is the same for every species that adapter
        composes a job for.

        WHAT THIS DOES NOT REACH. The ESS name is what decides whether a mechanism exists, so a
        Gaussian job whose SCF troubleshooting replaced its guess keyword with ``guess=INDO``
        carries neither ``guess=read`` nor ``guess=mix`` and is not reported. A single point
        batched through the pipe is spawned by the pipe planner rather than by ``run_job``, and is
        not reported either.

        Args:
            label (str): The species label.
            job (JobAdapter): The job that was spawned.
        """
        species = self.species_dict.get(label) if isinstance(label, str) else None
        job_adapter = getattr(job, 'job_adapter', None)
        if species is None or job_adapter is None \
                or job_adapter in SYMMETRY_BREAKING_ADAPTERS \
                or not adopted_reference_is_unrestricted(species) \
                or job_scf_reference_is_restricted(job) is not False:
            return
        if label in self.output and COLLAPSED_REFERENCE_MESSAGE not in self.output[label]['warnings']:
            self.output[label]['warnings'] += COLLAPSED_REFERENCE_MESSAGE
        if job_adapter in self.unbreakable_reference_ess:
            return
        self.unbreakable_reference_ess.add(job_adapter)
        job_name = getattr(job, 'job_name', None)
        logger.warning(f'Job {job_name or "of an unnamed adapter"} of {label} runs in {job_adapter} with the '
                       f'unrestricted reference its wavefunction stability analysis found lower than the '
                       f'restricted one, and ARC offers {job_adapter} neither of the two ways of reaching that '
                       f'reference: it writes a symmetry-breaking directive for '
                       f'{" and ".join(sorted(SYMMETRY_BREAKING_ADAPTERS))} only, and whatever '
                       f'broken-symmetry orbitals {label} holds were written in the format of the ESS that ran '
                       f'its optimization, which {job_adapter} does not read. This SCF starts spin-symmetric and '
                       f'converges to the restricted solution the analysis rejected, so the energy it reports is '
                       f'the restricted one. Running the affected job types of {label} in '
                       f'{" or ".join(sorted(SYMMETRY_BREAKING_ADAPTERS))} is what reaches the lower solution. '
                       f'This message is reported once per ESS.')

    def check_stability_job(self,
                            label: str,
                            job: JobAdapter,
                            ):
        """
        Parse and record the verdict of a wavefunction stability analysis job.

        Stores a summary of the verdict under the species' output entry, where the run summary
        reads it, stores the structured verdict together with the path of the log it was read
        from on the species object, where the reference decision reads it, and logs it. A job
        that left no log, and a log holding no stability analysis, record nothing. Nothing here
        is troubleshooted or re-run: a job that died with its analysis already printed is read
        for the verdict it printed, since the analysis precedes whatever killed it and its
        blocks are complete or absent rather than truncated into a different verdict.

        A verdict calling for an unrestricted reference is stamped with whether the ESSs this
        species runs in can be given one, which ``stability_verdict_can_be_honoured`` decides
        and ``adopted_reference_is_unrestricted`` reads. A verdict that cannot be honoured is
        recorded, logged and reported in the species' output warnings as
        ``UNREACHABLE_REFERENCE_MESSAGE``, and decides nothing.

        A verdict that invalidates the analytic frequencies also writes
        ``INVALID_ANALYTIC_FREQ_MESSAGE`` into the species' output warnings, which is what
        carries it into ``output.yml`` and into the run summary. Nothing is re-run on it: the
        frequencies, the ZPE they give and the E0 built from them are reported as they were
        computed, with the warning attached.

        A verdict already on the species, which can only be one carried over from an abandoned
        TS guess, is replaced by the one parsed here: a measurement on the live geometry
        supersedes one carried from a geometry that is gone.

        An instability is logged as a warning and a stable wavefunction as an info message,
        and a verdict carrying a negative stability-matrix root also reports that root's
        label and eigenvalue, which name the perturbation the wavefunction broke along and
        how far.

        Whether an instability bears on the validity of the analytic frequencies depends on
        the reference. Gaussian's rule, which both ESS readers apply so that the same physical
        situation gets the same answer whichever ESS measured it, is that for a restricted
        wavefunction it suffices that no singlet (internal) instability exists, while for an
        unrestricted one any instability, internal or external, invalidates them. Neither ESS
        computes a spin-flip root for an unrestricted reference, so both readers report an
        undetermined ``external_instability`` there and the external half of that rule is
        never reached: a stable verdict on an unrestricted reference covers the spin-conserving
        sector alone, which is the sector the analytic Hessian is taken in. So the
        frequency-validity warning is raised for an internal instability of either reference,
        and additionally for an external instability of an unrestricted one. An instability
        whose sector the ESS did not report leaves the question undetermined rather than
        answered either way, and is warned about as such. An external instability of a
        restricted reference is reported without that warning: a lower symmetry-broken
        solution exists, which for a TS with stretched partial bonds is expected, and the
        analytic Hessian remains a correct second derivative of the surface that was
        computed. That surface is not the ground state, though. Near an RHF -> UHF
        instability onset the restricted surface is spuriously stiff along the
        bond-stretching coordinate, which for a TS is the reaction coordinate, so the
        imaginary frequency and the barrier curvature are wrong in a known direction,
        too large and too high.

        Adopting the verdict replaces one biased number with another rather than with the right
        one. A broken-symmetry solution is not a spin eigenfunction: it is contaminated by the
        higher multiplicity it mixes in, so its energy lies ABOVE the spin-pure low-spin energy,
        and the restricted energy it replaces lies above the broken-symmetry one in turn. The
        ordering is E_projected < E_BS < E_restricted, so adoption is a step toward the spin-pure
        energy that stops short of it, and the residual error keeps the sign and direction it had
        before. ARC does not project the contamination out. ``arc/checks/spin.py`` holds the
        Yamaguchi approximate spin-projection arithmetic that estimates the projected energy from
        the broken-symmetry and high-spin energies and their ``S**2`` values.

        A spin contamination larger than ``MAX_S_SQUARED_DEVIATION`` is warned about where the
        electronic energy is read, in ``check_spin_contamination``, and not here: the analysis
        log this verdict comes from describes the wavefunction that was tested, or for an ESS
        that follows an instability the solution it relaxed into, and neither is the wavefunction
        the published energy belongs to.

        Args:
            label (str): The species label.
            job (JobAdapter): The stability analysis job object instance.

        Returns:
            None
        """
        if not os.path.isfile(job.local_path_to_output_file):
            logger.info(f'The wavefunction stability analysis for {label} left no log, '
                        f'no verdict was recorded.')
            return
        try:
            result = parser.parse_wavefunction_stability(log_file_path=str(job.local_path_to_output_file))
        except Exception as e:
            logger.info(f'Could not read the wavefunction stability analysis for {label} from '
                        f'{job.local_path_to_output_file}: {e.__class__.__name__}: {e}')
            return
        if result is None:
            logger.info(f'Could not parse a wavefunction stability verdict for {label} from '
                        f'{job.local_path_to_output_file}.')
            return
        verdict, restricted = result['verdict'], result['restricted']
        self.species_dict[label].derived_stability_verdict = dict(result, log=job.local_path_to_output_file)
        if derived_reference_is_unrestricted(self.species_dict[label]) \
                and not self.stability_verdict_can_be_honoured(label=label):
            self.species_dict[label].derived_stability_verdict[REFERENCE_CHANGE_AVAILABLE_KEY] = False
            if UNREACHABLE_REFERENCE_MESSAGE not in self.output[label]['warnings']:
                self.output[label]['warnings'] += UNREACHABLE_REFERENCE_MESSAGE
        self.output[label]['paths']['stability'] = job.local_path_to_output_file
        self.output[label]['job_types']['stability'] = True
        relaxations = ', '.join(result['relaxations']) or 'an external relaxation'
        negative_eigenvectors = result['negative_eigenvectors']
        detail, summary = '', verdict
        if negative_eigenvectors:
            root = min(negative_eigenvectors, key=lambda eigenvector: eigenvector['eigenvalue'])
            root_label = root['label'] or 'an unlabelled root'
            detail = f" Its lowest negative stability-matrix root is {root_label} at " \
                     f"{root['eigenvalue']:.4f} Hartree."
            summary = f"{verdict} ({root_label}, {root['eigenvalue']:.4f})"
        if verdict == 'internal_instability':
            logger.warning(f'The wavefunction of {label} has an internal instability, so its analytic '
                           f'frequencies are outside the range in which they are defined.{detail}')
        elif verdict == 'external_instability' and restricted is False:
            logger.warning(f'The unrestricted wavefunction of {label} has an instability ({relaxations}), '
                           f'so its analytic frequencies are outside the range in which they are '
                           f'defined.{detail}')
        elif verdict == 'external_instability':
            logger.warning(f'The restricted wavefunction of {label} has an external instability '
                           f'({relaxations}): a lower symmetry-broken solution exists, so the restricted '
                           f'reference is not the ground state.{detail}')
        elif verdict == 'unattributed_instability':
            logger.warning(f'The wavefunction of {label} is unstable, but the ESS did not report which '
                           f'sector the instability lies in, so whether its analytic frequencies remain '
                           f'valid and whether a lower symmetry-broken solution exists are both '
                           f'undetermined.{detail}')
        elif verdict == 'unknown':
            logger.info(f'A wavefunction stability analysis ran for {label} but reported no verdict '
                        f'that ARC could read.')
        else:
            logger.info(f'The wavefunction of {label} is stable under the perturbations considered.')
        if result['invalidates_analytic_freq'] \
                and INVALID_ANALYTIC_FREQ_MESSAGE not in self.output[label]['warnings']:
            self.output[label]['warnings'] += INVALID_ANALYTIC_FREQ_MESSAGE
        self.output[label]['wavefunction_stability'] = summary
        self.output[label]['info'] += f'Wavefunction stability: {summary}; '
        self.log_open_shell_character_sources(label=label, verdict=verdict, restricted=restricted)
        if not self.testing:
            self.save_restart_dict()

    def log_open_shell_character_sources(self,
                                         label: str,
                                         verdict: str,
                                         restricted: bool | None,
                                         ):
        """
        Log how a species' declared open-shell character and its measured stability verdict stand to each other.

        A user-declared ``number_of_radicals`` always decides the reference and is never
        overwritten here, so a conflict with the measured verdict is reported and nothing
        else. When the user declared nothing and the verdict calls for an unrestricted
        reference, that verdict is what subsequent jobs for a transition state will run on,
        and that adoption is logged as such; for any other species, and for a transition state
        whose verdict no ESS of the run can be given a symmetry-broken reference for, the
        verdict is reported as measured but not acted on, together with what would let it be
        acted on. Every branch logs; none raises.

        Args:
            label (str): The species label.
            verdict (str): The stability verdict that was parsed.
            restricted (bool | None): Whether the tested wavefunction used a restricted reference.

        Returns:
            None
        """
        species = self.species_dict[label]
        number_of_radicals, multiplicity = species.number_of_radicals, species.multiplicity
        reference = 'restricted' if restricted else 'unrestricted' if restricted is False else 'unreadable'
        if number_of_radicals is not None:
            if multiplicity == 1 and number_of_radicals > 1 and verdict == 'stable':
                logger.warning(f'{label} was declared with number_of_radicals = {number_of_radicals} at '
                               f'multiplicity {multiplicity}, i.e. as a broken-symmetry biradical singlet, but its '
                               f'wavefunction stability analysis reports its {reference} wavefunction stable under '
                               f'the perturbations considered. The declared broken-symmetry character is not '
                               f'supported by the calculation. The declared value is the one ARC uses.')
            elif number_of_radicals <= 1 and derived_reference_is_unrestricted(species):
                logger.warning(f'{label} was declared with number_of_radicals = {number_of_radicals}, which asks '
                               f'for a restricted reference, but its wavefunction stability analysis reports an '
                               f'external instability of that reference, i.e. a lower symmetry-broken solution '
                               f'exists. The declared value is the one ARC uses.')
            return
        if derived_reference_is_unrestricted(species) and not species.is_ts:
            logger.warning(f'The wavefunction stability analysis of {label} reports an external instability of its '
                           f'restricted reference, so its restricted energy is above the lower symmetry-broken '
                           f'solution. ARC reports this and does not act on it: {label} is not a transition state, '
                           f'its geometry and Hessian were already computed on the restricted reference, and '
                           f'changing reference for the jobs that follow would give it an E0 summing an energy and '
                           f'a zero-point correction from two different surfaces. Declare '
                           f'number_of_radicals = 2 for {label}, which is the smallest declaration ARC reads as '
                           f'open-shell character, to run it unrestricted throughout.')
            return
        if derived_reference_is_unrestricted(species) and not adopted_reference_is_unrestricted(species):
            logger.warning(f'The wavefunction stability analysis of {label} reports an external instability of its '
                           f'restricted reference, so its restricted energy is above the lower symmetry-broken '
                           f'solution. ARC reports this and does not act on it: an adapter composing the geometry, '
                           f'the Hessian or the electronic energy of {label} writes no symmetry-broken reference, '
                           f'so an adopted verdict would move part of {label} onto that solution and leave the '
                           f'rest on the restricted one. Running the optimization, the frequency job and the '
                           f'single point of {label} all in '
                           f'{" or ".join(sorted(SYMMETRY_BREAKING_ADAPTERS))} is what lets the verdict be acted '
                           f'on.')
            return
        if adopted_reference_is_unrestricted(species):
            logger.warning(f'No number_of_radicals was declared for {label} and its wavefunction stability '
                           f'analysis reports an external instability of its restricted reference, so ARC is '
                           f'adopting that verdict: subsequent jobs for {label} run unrestricted. Its already '
                           f'completed jobs keep the reference they ran with.')

    def record_scf_reference(self,
                             label: str,
                             job: JobAdapter,
                             reference_key: str | None = None,
                             ):
        """
        Record which SCF reference a completed job declared in the input it ran.

        Only the two job types an E0 is built from are recorded, under the two keys
        SCF_REFERENCE_JOB_TYPES maps them to: 'sp', which supplies the electronic energy, and
        'freq' or the combined 'optfreq', which supply the ZPE. Every other job type decides
        neither term, so recording it would compare references that are never summed.

        ``reference_key`` names the term the job supplies where the job type does not say it.
        A species whose sp level equals its opt level runs no sp job at all and reads its
        electronic energy out of the optimization's log, so it is the opt job that supplied
        the energy and its memo is recorded under 'sp'. Without that the most common
        single-level configuration would record no energy reference at all, and the
        mixed-reference check would have nothing to compare for the whole run.

        The value is read off the job adapter's own memo of the decision it made while writing
        that input, not recomputed, so a species whose reference decision changed after the job
        ran still reports what the job did. Jobs whose level carries no reference prefix, the
        force field, composite and semiempirical methods, are not recorded: their 'restricted'
        flag is not a reference choice ARC made, and comparing it against a DFT job's would
        report a mismatch that does not exist. Anything that is not a submitted ESS job, pipe
        tasks among them, carries no memo and is skipped.

        Args:
            label (str): The species label.
            job (JobAdapter): The completed job object.
            reference_key (str, optional): The term the job supplied, 'sp' or 'freq'. Taken
                                           from the job type when not given.

        Returns:
            None
        """
        restricted = job_scf_reference_is_restricted(job)
        reference_key = reference_key or SCF_REFERENCE_JOB_TYPES.get(getattr(job, 'job_type', None))
        if restricted is None or reference_key is None:
            return
        species = self.species_dict[label]
        if not isinstance(species.scf_references, dict):
            species.scf_references = dict()
        species.scf_references[reference_key] = 'restricted' if restricted else 'unrestricted'
        self.check_scf_reference_consistency(label=label)

    def check_scf_reference_consistency(self, label: str):
        """
        Warn when a species' electronic energy and its ZPE were computed on different SCF references.

        Its E0 is then the sum of an energy and a zero-point correction taken from two different
        potential energy surfaces, so it is not a point on either of them. ARC does not re-run the
        species, so the mismatch is reported in the log, in the species' output warnings and in
        output.yml, and nothing is invalidated.

        AN ADOPTED STABILITY VERDICT REACHES THIS CHECK THROUGH ITS SINGLE POINT. The verdict
        decides the reference of the levels a broken-symmetry one describes, which
        ``level_admits_a_broken_symmetry_reference`` defines, so a species whose freq is a DFT one
        and whose sp is a correlated wavefunction one takes the broken-symmetry reference for its
        ZPE and keeps the spin-adapted one for its electronic energy. That is the mismatch this
        reports, and the alternative it is chosen over is a correlated energy expanded about a
        symmetry-broken reference, which is a worse number reported by a quieter run. A species
        whose freq and sp are both at levels the verdict decides, and one whose sp is at its own
        DFT level, run on one reference throughout and are not reported.

        What reaches this check besides is a pair of jobs composed on either side of some other
        change to the species' state: an sp resubmitted by troubleshooting, an sp deferred past its
        freq, or a species restored from a restart.

        Args:
            label (str): The species label.
        """
        references = self.species_dict[label].scf_references
        references = references if isinstance(references, dict) else dict()
        sp_reference, freq_reference = references.get('sp'), references.get('freq')
        if sp_reference is None or freq_reference is None or sp_reference == freq_reference:
            return
        logger.warning(f'The single-point energy of {label} was computed with a {sp_reference} reference while its '
                       f'ZPE came from a {freq_reference} frequency job. E0 = E_elect({sp_reference}) + '
                       f'ZPE({freq_reference}) mixes two potential energy surfaces and is not a point on either. '
                       f'Re-running {label} entirely under one reference is what would remove the mismatch; ARC '
                       f'does not do so, and reports it here instead.')
        if MIXED_SCF_REFERENCE_MESSAGE not in self.output[label]['warnings']:
            self.output[label]['warnings'] += MIXED_SCF_REFERENCE_MESSAGE

    def check_spin_contamination(self,
                                 label: str,
                                 sp_path: str | None,
                                 ):
        """
        Warn when the wavefunction the electronic energy came from is spin-contaminated.

        The ``<S**2>`` of an unrestricted determinant exceeds the spin-pure ``S(S+1)`` of the
        state it is meant to describe by the weight of the higher multiplicities mixed into
        it, so the deviation between the two IS the contamination. An energy carrying it is
        not the energy of the state ARC reports it for, and it reaches the thermo and the
        rates unchanged: nothing here re-runs the job, changes its reference or projects the
        contamination out. The species' output warnings and the log are where it is reported.

        ``MAX_S_SQUARED_DEVIATION`` is the largest deviation reported without a warning. It is
        an absolute deviation rather than a fraction of the spin-pure value because a singlet's
        spin-pure value is zero, and the broken-symmetry singlet is exactly the case that most
        needs reporting, so a fraction is undefined where it matters most. Its size follows
        from what a deviation means: the nearest contaminant of a state of spin S is the state
        of spin S+1, whose ``S(S+1)`` lies ``2S+2``, at least 2, above it, so a deviation of
        0.1 is at most a five percent admixture of that state. Below it an unrestricted energy
        and the Hessian taken at it are customarily used as the state's own.

        A restricted reference prints no ``<S**2>``, and an ESS with no reader for it reports
        none either, so both are passed over rather than reported uncontaminated.

        Args:
            label (str): The species label.
            sp_path (str | None): The path to the log the electronic energy was read from.

        Returns:
            None
        """
        if not sp_path or not os.path.isfile(sp_path):
            return
        try:
            diagnostic = parser.parse_s_squared(sp_path)
        except Exception as e:
            logger.debug(f'Could not read an <S**2> spin diagnostic for {label} from {sp_path}: '
                         f'{e.__class__.__name__}: {e}')
            return
        if diagnostic is None or diagnostic.get('s_squared') is None:
            return
        s_squared = diagnostic['s_squared']
        expected = parser.s_squared_expected_from_multiplicity(self.species_dict[label].multiplicity)
        if expected is None:
            expected = diagnostic.get('s_squared_expected')
        if expected is None:
            return
        deviation = s_squared - expected
        if deviation <= MAX_S_SQUARED_DEVIATION:
            return
        logger.warning(f'The wavefunction the electronic energy of {label} was read from has an <S**2> of '
                       f'{s_squared}, {deviation} above the {expected} of a spin-pure state of multiplicity '
                       f'{self.species_dict[label].multiplicity}. That energy is the energy of a mixture of '
                       f'spin states rather than of the state {label} is reported as, and ARC reports it '
                       f'unprojected. See {sp_path}.')
        if SPIN_CONTAMINATION_MESSAGE not in self.output[label]['warnings']:
            self.output[label]['warnings'] += SPIN_CONTAMINATION_MESSAGE

    def run_onedmin_job(self, label):
        """
        Spawn a lennard-jones calculation using OneDMin.

        Args:
            label (str): The species label.
        """
        if 'onedmin' not in self.ess_settings:
            logger.error('Cannot execute a Lennard Jones job without the OneDMin software')
        elif 'onedmin' not in self.job_dict[label].keys():
            self.run_job(label=label,
                         xyz=self.species_dict[label].get_xyz(generate=False),
                         job_type='onedmin',
                         )

    def spawn_post_opt_jobs(self,
                            label: str,
                            job_name: str,
                            ):
        """
        Spawn additional jobs after opt has converged.

        A wavefunction stability analysis, where ``run_stability_job`` finds the species eligible
        for one, is the single job spawned from here and everything else waits for its verdict:
        the frequency job, the single point, the IRC and the rotor scans all inherit the SCF
        reference and the geometry of the optimization, so computing them before the reference is
        measured spends them on a surface that may be about to change. The optimization job's name
        is recorded on the species as ``stability_pending_opt_job`` before the analysis is spawned,
        so that a run interrupted between the two finds the record in its restart file, and
        ``spawn_post_stability_jobs`` re-enters this method with it once the verdict is in. The
        analysis runs at most once per species, so the re-entry spawns none and proceeds.

        Args:
            label (str): The species label.
            job_name (str): The opt job name (used for differentiating between ``opt`` and ``optfreq`` jobs).
        """
        composite = 'composite' in job_name  # Whether this was a composite job

        # Check whether this was originally a composite method that was troubleshooted as 'opt'.
        if not composite and self.composite_method:
            self.run_composite_job(label)
            return None

        # Check whether this is a composite job but wasn't originally so (probably troubleshooted as such).
        if composite and not self.composite_method:
            self.run_opt_job(label, fine=self.fine_only)
            return None

        if label in self.output.keys() and not composite:
            opt_job = self.job_dict.get(label, dict()).get('opt', dict()).get(job_name)
            self.species_dict[label].stability_pending_opt_job = job_name
            if opt_job is not None and self.run_stability_job(label=label, opt_job=opt_job):
                return None
            self.species_dict[label].stability_pending_opt_job = None

        # Enqueue IRC if requested and if relevant (deferred for pipe batching).
        if label in self.output.keys() and self.job_types['irc'] and self.species_dict[label].is_ts:
            self._pending_pipe_irc.add((label, 'forward'))
            self._pending_pipe_irc.add((label, 'reverse'))

        # Enqueue freq (deferred for pipe batching), or check it if composite.
        if label in self.output.keys() and self.species_dict[label].number_of_atoms > 1 \
                and self.species_dict[label].irc_label is None:
            if 'freq' not in job_name and self.job_types['freq']:
                self._pending_pipe_freq.add(label)
            if 'optfreq' in job_name:
                self.check_freq_job(label=label, job=self.job_dict[label]['optfreq'][job_name])

        # Enqueue sp after an opt (non-composite) job (deferred for pipe batching).
        if not composite and self.job_types['sp'] and self.species_dict[label].irc_label is None:
            self._pending_pipe_sp.add(label)

        # Perceive the Molecule from xyz.
        # Useful for TS species where xyz might not be given at the outset to perceive a .mol attribute.
        if label in self.output.keys() and self.species_dict[label].mol is None:
            self.species_dict[label].mol_from_xyz()
            if self.species_dict[label].is_ts and self.species_dict[label].mol is None and self.job_types['rotors']:
                logger.warning(f'Could not perceive the bonds of {label} from its geometry, so none of its rotors is '
                               f'scanned.')

        # Spawn scan jobs.
        if self.job_types['rotors'] and self.species_dict[label].irc_label is None:
            self.species_dict[label].determine_rotors(reaction=self.rxn_dict.get(self.species_dict[label].rxn_index))
            self.run_scan_jobs(label)

        # Spawn post sp actions if this is a composite job.
        if composite and self.composite_method:
            composite_job = self.job_dict[label]['composite'][job_name]
            self.post_sp_actions(label=label,
                                 sp_path=composite_job.local_path_to_output_file,
                                 level=composite_job.level)

        # Spawn orbitals job.
        if self.job_types['orbitals'] and 'orbitals' not in self.job_dict[label].keys():
            self.run_orbitals_job(label)

        # Spawn onedmin job.
        if label in self.output.keys() and self.job_types['onedmin'] and not self.species_dict[label].is_ts:
            self.run_onedmin_job(label)

        # Spawn bde jobs.
        if label in self.output.keys() and self.job_types['bde'] and self.species_dict[label].bdes is not None:
            bde_species_list = self.species_dict[label].scissors()
            for bde_species in bde_species_list:
                if bde_species.label != 'H':
                    # H was added in main.
                    logger.info(f'Creating the BDE species {bde_species.label} from the original species {label}')
                    self.species_list.append(bde_species)
                    self.species_dict[bde_species.label] = bde_species
                    self.unique_species_labels.append(bde_species.label)
                    self.initialize_output_dict(label=bde_species.label)
                    self.job_dict[bde_species.label] = dict()
                    self.running_jobs[bde_species.label] = list()
                    if bde_species.number_of_atoms == 1:
                        logger.debug(f'Species {bde_species.label} is monoatomic')
                        # No need to run opt/freq jobs for a monoatomic species, only run sp (or composite if relevant)
                        if self.composite_method:
                            self.run_composite_job(bde_species.label)
                        else:
                            self.run_sp_job(label=bde_species.label)
            # determine the lowest energy conformation of radicals generated in BDE calculations
            self.run_conformer_jobs(labels=[species.label for species in bde_species_list
                                            if species.number_of_atoms > 1])

        # Check whether any reaction was waiting for this species to spawn TS search jobs.
        if label in self.output.keys() and not self.species_dict[label].is_ts:
            self.spawn_ts_jobs()

    def resolve_ts_adapters(self, ts_adapters: list[str] | None) -> None:
        """
        Resolve the TS adapters of this run, log them with their source, and list the absent engines once.

        Args:
            ts_adapters (list, optional): The input file's ``ts_adapters``, ``None`` if it sets none.
        """
        self.ts_adapters, self.ts_adapters_source, removed = resolve_ts_adapters(
            input_ts_adapters=ts_adapters, settings_ts_adapters=default_ts_adapters,
            local_settings_keys=local_settings_keys, repo_default=repo_default_ts_adapters)
        logger.info(f'TS adapters for this run (from the {self.ts_adapters_source}): {self.ts_adapters}')
        if removed and self.ts_adapters_source != 'repo default':
            logger.warning(f'ts_adapters from the {self.ts_adapters_source} leaves out ARC\'s default '
                           f'adapter(s) {removed}; they will not run for any reaction.')
        self.absent_ts_adapters = dict()
        if not self.rxn_list:
            return
        for adapter in self.ts_adapters:
            if not any(self.ts_adapter_admission(adapter, rxn) for rxn in self.rxn_list):
                continue
            reason = ts_adapter_unavailable_reason(adapter, ess_settings=self.ess_settings)
            if reason is not None:
                self.absent_ts_adapters[adapter] = reason
        if self.absent_ts_adapters:
            lines = list()
            for adapter, reason in self.absent_ts_adapters.items():
                targets = ts_adapter_install_targets.get(adapter)
                if adapter == 'crest' and crest_setting_unavailable_reason() is not None:
                    install = "Correct the setting: CREST needs a 'local' server in servers, with a cluster_soft " \
                              "that it can use"
                elif targets:
                    install = f'Install: make {targets[0]}' + ''.join(f' (or make {target})' for target in targets[1:])
                elif adapter == 'orca_neb':
                    install = "No make target: map 'orca' to a server that runs Orca in the ESS settings"
                else:
                    install = 'No make target'
                lines.append(f'  {adapter!r}: {reason}. {install}')
            logger.warning('TS search engines not available on this machine; ARC skips these adapters for '
                           'every reaction in this run that could use them:\n' + '\n'.join(lines))

    @staticmethod
    def ts_adapter_admission(method: str, rxn: 'ARCReaction') -> str | None:
        """
        Report whether a TS adapter may run for a reaction, and by which rule.

        Args:
            method (str): The lowercased TS adapter name.
            rxn (ARCReaction): The reaction.

        Returns:
            str | None: ``'unknown family'`` if admitted by the unknown-unimolecular rule, ``'admitted'`` if
                        admitted otherwise, and ``None`` if the adapter may not run for this reaction.
        """
        family_known = rxn.family is not None and rxn.family in ts_adapters_by_rmg_family
        if method in all_families_ts_adapters \
                or (family_known and method in ts_adapters_by_rmg_family[rxn.family]) \
                or 'mock' in method:
            return 'admitted'
        if not family_known and method in ts_adapters_for_unknown_unimolecular and rxn.is_unimolecular():
            return 'unknown family'
        return None

    def spawn_ts_jobs(self):
        """
        Check if any new reaction has all of its reactants and products optimized,
        and if so spawn the respective TSG jobs.
        Don't spawn TS jobs if the multiplicity or the charge of the reaction could not be determined.

        A TS-search adapter that runs as a queue job is submitted here and tracked as a running ``tsg`` job; its
        guesses are ingested when it completes, and the TS conformer jobs wait for it.

        While the TS-search adapters of a TS are being launched, its label is in ``tsg_spawn_in_progress``,
        so :meth:`save_restart_dict` saves it with ``tsg_spawned`` unset; the restart file is saved once
        all of them were launched. An adapter whose TS-search job is already in ``job_dict`` (restored
        from the restart file of an earlier session) is not launched again, and new TS-search jobs are
        numbered after the restored ones. An adapter that has a job, launched or restored, is not in the
        ``skipped_methods`` of the TS.

        If no adapter has a job and there is no TS guess, the TS search ends as not converged, unless the TS has a
        geometry of its own (``initial_xyz``, ``final_xyz`` or an Arkane YAML file), which ARC goes on with.
        """
        for rxn in self.rxn_list:
            rxn.check_done_opt_r_n_p()
            if rxn.done_opt_r_n_p and not rxn.ts_species.tsg_spawned:
                if rxn.multiplicity is None or rxn.charge is None:
                    logger.info(f'Not spawning TS search jobs for reaction {rxn} for which the multiplicity '
                                f'or the charge is unknown.')
                else:
                    rxn.ts_species.tsg_spawned = True
                    if rxn.family is not None:
                        rxn.warn_if_identity_reaction(family=rxn.family)
                    self.tsg_spawn_in_progress.add(rxn.ts_label)
                    restored_tsg_jobs = self.job_dict.get(rxn.ts_label, dict()).get('tsg', dict())
                    restored_methods = [str(job.job_adapter).lower() for job in restored_tsg_jobs.values()]
                    tsg_index = max(restored_tsg_jobs) + 1 if restored_tsg_jobs else 0
                    eligible_methods, unavailable = list(), dict()
                    running, rolled_back = list(restored_methods), list()
                    for method in restored_methods:
                        rxn.ts_species.skipped_methods.pop(method, None)
                    family_known = rxn.family is not None and rxn.family in ts_adapters_by_rmg_family
                    for method in self.ts_adapters:
                        admission = self.ts_adapter_admission(method, rxn)
                        if admission is not None:
                            if admission == 'unknown family':
                                logger.info(f'Admitting TS adapter {method!r} for reaction {rxn.label} '
                                            f'via ts_adapters_for_unknown_unimolecular '
                                            f'(RMG family is {rxn.family!r}).')
                            eligible_methods.append(method)
                            if method in restored_methods:
                                logger.info(f'Not re-running the {method!r} TS search adapter for reaction '
                                            f'{rxn.label}: its job was restored from a previous session.')
                                continue
                            unavailable_reason = ts_adapter_unavailable_reason(method, ess_settings=self.ess_settings)
                            if unavailable_reason is not None:
                                unavailable[method] = unavailable_reason
                                if self.absent_ts_adapters.get(method) != unavailable_reason:
                                    logger.warning(f'TS search adapter {method!r} skipped for reaction {rxn.label}: '
                                                   f'{unavailable_reason}.')
                                rxn.ts_species.skipped_methods[method] = unavailable_reason
                                continue
                            rxn.ts_species.skipped_methods.pop(method, None)
                            try:
                                self.run_job(job_type='tsg',
                                             job_adapter=method,
                                             reactions=[rxn],
                                             tsg=tsg_index,
                                             )
                            except DependencyError as e:
                                # An optional adapter's backend (e.g. KinBot, AutoTST) is not installed;
                                # record it and carry on so one missing dependency can't abort the run.
                                logger.error(f'The {method!r} TS search adapter is not available and '
                                             f'was skipped for reaction {rxn.label}: {e}')
                                unavailable[method] = str(e)
                                rxn.ts_species.skipped_methods[method] = str(e)
                                self._roll_back_tsg_job(rxn=rxn, tsg_index=tsg_index)
                                continue
                            except Exception as e:
                                # The one boundary between the Scheduler and a TS search adapter: a bug in
                                # one adapter costs that adapter for this reaction, never the whole run.
                                submitted = self._tsg_job_was_submitted(rxn=rxn, tsg_index=tsg_index)
                                consequence = 'its submitted job stays tracked' if submitted else 'skipping it'
                                logger.error(f'The {method!r} TS search adapter raised {type(e).__name__} '
                                             f'for reaction {rxn.label}; {consequence}, and continuing with '
                                             f'the other adapters.\n{traceback.format_exc()}')
                                rxn.ts_species.ts_adapter_failures.append(
                                    {'adapter': method,
                                     'exception_type': type(e).__name__,
                                     'message': exception_summary_line(e)})
                                if not submitted:
                                    rolled_back.append(method)
                                    self._roll_back_failed_tsg_job(rxn=rxn, method=method, tsg_index=tsg_index)
                                    continue
                            running.append(method)
                            tsg_index += 1
                    if unavailable:
                        self.save_restart_dict()
                    if eligible_methods:
                        logger.info(f'TS search for reaction {rxn.label}: '
                                    + (f'running {running}' if running else 'no TS search job runs')
                                    + (f'; raised an exception: {rolled_back}' if rolled_back else '')
                                    + (f'; skipped (engine absent): {list(unavailable)}' if unavailable else ''))
                    if not tsg_index and not rxn.ts_species.ts_guesses and rxn.ts_species.yml_path is None:
                        # No adapter ran and no user guess was given, and tsg_spawned is already
                        # latched True, so warn explicitly rather than fail silently much later.
                        eligible = ts_adapters_by_rmg_family.get(rxn.family) if family_known else None
                        raised = [failure['adapter'] for failure in rxn.ts_species.ts_adapter_failures]
                        causes = '; '.join(f'{method!r}: {cause}' for method, cause in unavailable.items())
                        if raised:
                            reason = (f'its eligible adapters {raised} raised an exception (see the errors '
                                      f'above)' + (f' and {list(unavailable)} are unavailable on this machine '
                                                   f'({causes})' if unavailable else '')
                                      + '. Fix the reported error, or add another eligible adapter')
                        elif eligible_methods:
                            reason = (f'all of its eligible adapters {eligible_methods} are unavailable '
                                      f'on this machine ({causes}). Install one of them, or add '
                                      f'an eligible adapter that is installed')
                        else:
                            reason = (f'none of the configured ts_adapters {self.ts_adapters} is eligible for it. '
                                      + (f'Its RMG family {rxn.family!r} admits {eligible}; the two lists do '
                                         f'not intersect.' if eligible is not None else
                                         f'Its RMG family {rxn.family!r} is not in ts_adapters_by_rmg_family, '
                                         f'and it did not qualify for {ts_adapters_for_unknown_unimolecular} '
                                         f'(is_unimolecular={rxn.is_unimolecular()}).')
                                      + ' Add an eligible adapter to ts_adapters')
                        if rxn.ts_species.initial_xyz is not None or rxn.ts_species.final_xyz is not None:
                            logger.warning(f'No TS search runs for reaction {rxn.label}: {reason} (in the input file '
                                           f'or in ~/.arc/settings.py) to search for other TS geometries. '
                                           f'ARC goes on with the geometry that was given for {rxn.ts_label}.')
                        else:
                            message = (f'Not spawning any TS search job for reaction {rxn.label}: {reason} '
                                       f'(in the input file or in ~/.arc/settings.py) to compute this TS. '
                                       f'No TS guess will be generated and this reaction will be reported '
                                       f'as not converged.')
                            logger.error(message)
                            self.end_ts_search_without_guesses(label=rxn.ts_label, message=message)
                    elif not tsg_index and not all('user guess' in tsg.method for tsg in rxn.ts_species.ts_guesses):
                        # An adapter saved guesses and then raised, so its job was rolled back. No tracked
                        # job is left whose completion would start the TS conformer jobs, so start them here.
                        self.run_conformer_jobs(labels=[rxn.ts_label])
                    self.tsg_spawn_in_progress.discard(rxn.ts_label)
                    self.save_restart_dict()
                if all('user guess' in tsg.method for tsg in rxn.ts_species.ts_guesses):
                    rxn.ts_species.tsg_spawned = True
                    self.run_conformer_jobs(labels=[rxn.ts_label])

    def end_ts_search_without_guesses(self, label: str, message: str) -> None:
        """
        End the TS search of a TS species that no adapter could run for, recording why in its output.

        Args:
            label (str): The TS species label.
            message (str): The reason, naming the reaction and its adapters.
        """
        if label in self.species_dict:
            self.species_dict[label].ts_guesses_exhausted = True
        if label in self.output:
            self.output[label]['convergence'] = False
            self.output[label]['errors'] = f"{self.output[label].get('errors') or ''}{message}; "
        self.save_restart_dict()

    def _tsg_job_was_submitted(self, rxn: ARCReaction, tsg_index: int) -> bool:
        """
        Whether a TS guess job reached a server queue (it is not incore and has a job ID).

        Args:
            rxn (ARCReaction): The reaction of the job.
            tsg_index (int): The index of the TS guess job.

        Returns:
            bool: Whether the job was submitted.
        """
        job = self.job_dict.get(rxn.ts_label, dict()).get('tsg', dict()).get(tsg_index)
        return job is not None and getattr(job, 'execution_type', 'incore') != 'incore' \
            and getattr(job, 'job_id', None) is not None

    def _roll_back_failed_tsg_job(self, rxn: ARCReaction, method: str, tsg_index: int) -> None:
        """
        Mark a TS search adapter that raised for a reaction as unsuccessful, and roll back its job.

        Args:
            rxn (ARCReaction): The reaction the adapter failed for.
            method (str): The TS search adapter.
            tsg_index (int): The index of the TS guess job that failed.
        """
        if method not in rxn.ts_species.unsuccessful_methods:
            rxn.ts_species.unsuccessful_methods.append(method)
        self._roll_back_tsg_job(rxn=rxn, tsg_index=tsg_index)

    def _roll_back_tsg_job(self, rxn: ARCReaction, tsg_index: int) -> None:
        """
        Roll back the job ``run_job()`` registered before it raised, and remove its 'tsg<i>' entry.

        Args:
            rxn (ARCReaction): The reaction of the job.
            tsg_index (int): The index of the TS guess job to roll back.
        """
        if f'tsg{tsg_index}' in self.running_jobs.get(rxn.ts_label, list()):
            self.running_jobs[rxn.ts_label].remove(f'tsg{tsg_index}')
        self.job_dict.get(rxn.ts_label, dict()).get('tsg', dict()).pop(tsg_index, None)

    def spawn_directed_scan_jobs(self,
                                 label: str,
                                 rotor_index: int,
                                 xyz: str | None = None,
                                 ):
        """
        Spawn directed scan jobs.
        Directed scan types could be one of the following: 'brute_force_sp', 'brute_force_opt', 'cont_opt',
        'brute_force_sp_diagonal', 'brute_force_opt_diagonal', or 'cont_opt_diagonal'.
        Here we treat ``cont`` and ``brute_force`` separately, and also consider the ``diagonal`` keyword.
        The differentiation between ``sp`` and ``opt`` is done in the Job module.

        Args:
            label (str): The species label.
            rotor_index (int): The 0-indexed rotor number (key) in the species.rotors_dict dictionary.
            xyz (str, optional): The 3D coordinates for a continuous directed scan.

        Raises:
            InputError: If the species directed scan type has an unexpected value,
                        or if ``xyz`` wasn't given for a cont_opt job.
            SchedulerError: If the rotor scan resolution as defined in settings.py is illegal.
        """
        if is_reactive_ring_rejection(self.species_dict[label].rotors_dict[rotor_index]):
            logger.info(f"Not spawning directed scan jobs for rotor "
                        f"{self.species_dict[label].rotors_dict[rotor_index]['pivots']} of {label}: "
                        f"its torsion lies in the reactive ring of the TS.")
            return
        increment = rotor_scan_resolution
        if divmod(360, increment)[1]:
            raise SchedulerError(f'The directed scan got an illegal scan resolution of {increment}')
        torsions = self.species_dict[label].rotors_dict[rotor_index]['torsion']
        directed_scan_type = self.species_dict[label].rotors_dict[rotor_index]['directed_scan_type']
        xyz = xyz or self.species_dict[label].get_xyz(generate=True)

        if 'cont' not in directed_scan_type and 'brute' not in directed_scan_type and 'ess' not in directed_scan_type:
            raise InputError(f'directed_scan_type must be either continuous or brute force, got: {directed_scan_type}')

        if 'ess' in directed_scan_type:
            # Allow the ESS to control the scan.
            self.run_job(label=label,
                         xyz=xyz,
                         level_of_theory=self.scan_level,
                         job_type='scan',
                         directed_scan_type=directed_scan_type,
                         torsions=torsions,
                         rotor_index=rotor_index,
                         )

        elif 'brute' in directed_scan_type:
            # spawn jobs all at once
            dihedrals = dict()

            for torsion in torsions:
                original_dihedral = get_angle_in_180_range(calculate_dihedral_angle(coords=xyz['coords'],
                                                                                    torsion=torsion,
                                                                                    index=0))
                dihedrals[tuple(torsion)] = [get_angle_in_180_range(original_dihedral + i * increment) for i in
                                             range(int(360 / increment) + 1)]
            modified_xyz = xyz
            if 'diagonal' not in directed_scan_type:
                # increment dihedrals one by one (resulting in an ND scan)
                all_dihedral_combinations = list(itertools.product(*[dihedrals[tuple(torsion)] for torsion in torsions]))
                for dihedral_tuple in all_dihedral_combinations:
                    for torsion, dihedral in zip(torsions, dihedral_tuple):
                        self.species_dict[label].set_dihedral(scan=torsion,
                                                              index=0,
                                                              deg_abs=dihedral,
                                                              count=False,
                                                              xyz=modified_xyz)
                        modified_xyz = self.species_dict[label].initial_xyz
                    self.species_dict[label].rotors_dict[rotor_index]['number_of_running_jobs'] += 1
                    self.run_job(label=label,
                                 xyz=modified_xyz,
                                 level_of_theory=self.scan_level,
                                 job_type='directed_scan',
                                 directed_scan_type=directed_scan_type,
                                 torsions=torsions,
                                 dihedrals=list(dihedral_tuple),
                                 rotor_index=rotor_index,
                                 )
            else:
                # increment all dihedrals at once (resulting in a unique 1D scan along several changing dimensions)
                for i in range(len(dihedrals[tuple(torsions[0])])):
                    for torsion in torsions:
                        dihedral = dihedrals[tuple(torsion)][i]
                        self.species_dict[label].set_dihedral(scan=torsion,
                                                              index=0,
                                                              deg_abs=dihedral,
                                                              count=False,
                                                              xyz=modified_xyz)
                        modified_xyz = self.species_dict[label].initial_xyz
                    dihedrals = [dihedrals[tuple(torsion)][i] for torsion in torsions]
                    self.species_dict[label].rotors_dict[rotor_index]['number_of_running_jobs'] += 1
                    self.run_job(label=label,
                                 xyz=modified_xyz,
                                 level_of_theory=self.scan_level,
                                 job_type='directed_scan',
                                 directed_scan_type=directed_scan_type,
                                 torsions=torsions,
                                 dihedrals=dihedrals,
                                 rotor_index=rotor_index,
                                 )

        elif 'cont' in directed_scan_type:
            # spawn jobs one by one
            if not len(self.species_dict[label].rotors_dict[rotor_index]['cont_indices']):
                self.species_dict[label].rotors_dict[rotor_index]['cont_indices'] = [0] * len(torsions)
            if not len(self.species_dict[label].rotors_dict[rotor_index]['original_dihedrals']):
                self.species_dict[label].rotors_dict[rotor_index]['original_dihedrals'] = \
                    [f'{calculate_dihedral_angle(coords=xyz["coords"], torsion=scan, index=1):.2f}'
                     for scan in self.species_dict[label].rotors_dict[rotor_index]['scan']]  # stores as str for YAML
            rotor_dict = self.species_dict[label].rotors_dict[rotor_index]
            torsions = rotor_dict['torsion']
            max_num = 360 / increment + 1  # dihedral angles per scan
            original_dihedrals = list()
            for dihedral in rotor_dict['original_dihedrals']:
                original_dihedrals.append(get_angle_in_180_range(dihedral))
            if not any(self.species_dict[label].rotors_dict[rotor_index]['cont_indices']):
                # This is the first call for this cont_opt directed rotor, spawn the first job w/o changing dihedrals.
                self.run_job(label=label,
                             xyz=self.species_dict[label].final_xyz,
                             level_of_theory=self.scan_level,
                             job_type='directed_scan',
                             directed_scan_type=directed_scan_type,
                             torsions=torsions,
                             dihedrals=original_dihedrals,
                             rotor_index=rotor_index,
                             )
                self.species_dict[label].rotors_dict[rotor_index]['cont_indices'][0] += 1
                return
            else:
                # this is NOT the first call for this cont_opt directed rotor, check that ``xyz`` was given.
                if xyz is None:
                    # xyz is None only at the first time cont opt is spawned, where cont_index is [0, 0,... 0].
                    raise InputError('xyz argument must be given for a continuous scan job')
                # check whether this rotor is done
                if self.species_dict[label].rotors_dict[rotor_index]['cont_indices'][-1] == max_num - 1:  # 0-indexed
                    # no more counters to increment, all done!
                    logger.info(f'Completed all jobs for the continuous directed rotor scan for species {label} '
                                f'between pivots {rotor_dict["pivots"]}')
                    self.process_directed_scans(label, rotor_dict['pivots'])
                    return

            modified_xyz = xyz
            dihedrals = list()
            for index, (original_dihedral, torsion) in enumerate(zip(original_dihedrals, torsions)):
                dihedral = original_dihedral + \
                           self.species_dict[label].rotors_dict[rotor_index]['cont_indices'][index] * increment
                # Change the original dihedral so we won't end up with two calcs for 180.0, but none for -180.0
                # (it only matters for plotting, the geometry is of course the same)
                dihedral = get_angle_in_180_range(dihedral)
                dihedrals.append(dihedral)
                # Only change the dihedrals in the xyz if this torsion corresponds to the current index,
                # or if this is a diagonal scan.
                # Species.set_dihedral() uses .final_xyz or the given xyz to modify the .initial_xyz
                # attribute to the desired dihedral.
                self.species_dict[label].set_dihedral(scan=torsion,
                                                      index=0,
                                                      deg_abs=dihedral,
                                                      count=False,
                                                      xyz=modified_xyz)
                modified_xyz = self.species_dict[label].initial_xyz
            self.run_job(label=label,
                         xyz=modified_xyz,
                         level_of_theory=self.scan_level,
                         job_type='directed_scan',
                         directed_scan_type=directed_scan_type,
                         torsions=torsions,
                         dihedrals=dihedrals,
                         rotor_index=rotor_index,
                         )

            if 'diagonal' in directed_scan_type:
                # increment ALL counters for a diagonal scan
                self.species_dict[label].rotors_dict[rotor_index]['cont_indices'] = \
                    [self.species_dict[label].rotors_dict[rotor_index]['cont_indices'][0] + 1] * len(torsions)
            else:
                # increment the counter sequentially (non-diagonal scan)
                for index in range(len(torsions)):
                    if self.species_dict[label].rotors_dict[rotor_index]['cont_indices'][index] < max_num - 1:
                        self.species_dict[label].rotors_dict[rotor_index]['cont_indices'][index] += 1
                        break
                    elif (self.species_dict[label].rotors_dict[rotor_index]['cont_indices'][index] == max_num - 1
                          and index < len(torsions) - 1):
                        self.species_dict[label].rotors_dict[rotor_index]['cont_indices'][index] = 0

    def process_directed_scans(self, label: str, pivots: list[int] | list[list[int]]):
        """
        Process all directed rotors for a species and check the quality of the scan.

        Args:
            label (str): The species label.
            pivots (list[int] | list[list[int]]): The rotor pivots.
        """
        for rotor_dict_index in self.species_dict[label].rotors_dict.keys():
            rotor_dict = self.species_dict[label].rotors_dict[rotor_dict_index]  # avoid modifying the iterator
            if rotor_dict['pivots'] == pivots:
                # identified a directed scan (either continuous or brute force, they're treated the same here)
                dihedrals = [[float(dihedral) for dihedral in dihedral_string_tuple]
                             for dihedral_string_tuple in rotor_dict['directed_scan'].keys()]
                sorted_dihedrals = sorted(dihedrals)
                min_energy = extremum_list([directed_scan_dihedral['energy']
                                            for directed_scan_dihedral in rotor_dict['directed_scan'].values()],
                                           return_min=True)
                trshed_points = 0
                if rotor_dict['directed_scan_type'] == 'ess':
                    # parse the single output file
                    results = parser.parse_nd_scan_energies(log_file_path=rotor_dict['scan_path'])[0]
                else:
                    results = {'directed_scan_type': rotor_dict['directed_scan_type'],
                               'scans': rotor_dict['scan'],
                               'directed_scan': rotor_dict['directed_scan']}
                    for dihedral_list in sorted_dihedrals:
                        dihedrals_key = tuple(f'{dihedral:.2f}' for dihedral in dihedral_list)
                        dihedral_dict = results['directed_scan'][dihedrals_key]
                        if dihedral_dict['trsh']:
                            trshed_points += 1
                        if dihedral_dict['energy'] is not None:
                            dihedral_dict['energy'] -= min_energy  # set 0 at the minimal energy
                folder_name = 'rxns' if self.species_dict[label].is_ts else 'Species'
                rotor_yaml_file_path = os.path.join(self.project_directory, 'output', folder_name, label, 'rotors',
                                                    f'{pivots}_{rotor_dict["directed_scan_type"]}.yml')
                plotter.save_nd_rotor_yaml(results, path=rotor_yaml_file_path)
                self.species_dict[label].rotors_dict[rotor_dict_index]['scan_path'] = rotor_yaml_file_path
                if trshed_points:
                    logger.warning(f'Directed rotor scan for species {label} between pivots {rotor_dict["pivots"]} '
                                   f'had {trshed_points} points that required optimization troubleshooting.')
                rotor_path = os.path.join(self.project_directory, 'output', folder_name, label, 'rotors')
                if len(results['scans']) == 1:
                    plotter.plot_1d_rotor_scan(
                        results=results,
                        path=rotor_path,
                        scan=rotor_dict['scan'][0],
                        label=label,
                        original_dihedral=self.species_dict[label].rotors_dict[rotor_dict_index]['original_dihedrals'],
                    )
                elif len(results['scans']) == 2:
                    plotter.plot_2d_rotor_scan(results=results, path=rotor_path)
                else:
                    logger.debug('Not plotting ND rotors with N > 2')

    def process_conformers(self, label):
        """
        Process the generated conformers and spawn DFT jobs at the conformer_opt_level.
        If more than one conformer is available, they will be optimized at the DFT conformer_opt_level.

        Args:
            label (str): The species label.
        """
        plotter.save_conformers_file(project_directory=self.project_directory,
                                     label=label,
                                     xyzs=self.species_dict[label].conformers,
                                     level_of_theory=self.conformer_opt_level,
                                     multiplicity=self.species_dict[label].multiplicity,
                                     charge=self.species_dict[label].charge,
                                     is_ts=False,
                                     energies=self.species_dict[label].conformer_energies,
                                     before_optimization=True,
                                     )  # before optimization
        self.species_dict[label].conformers_before_opt = tuple(self.species_dict[label].conformers)
        if self.species_dict[label].initial_xyz is None and self.species_dict[label].final_xyz is None \
                and not self.testing:
            if len(self.species_dict[label].conformers) > 1:
                piped_conformers = self.pipe_planner.try_pipe_conformers(label)
                if not piped_conformers:
                    self.job_dict[label]['conf_opt'] = dict()
                for i, xyz in enumerate(self.species_dict[label].conformers):
                    if i in piped_conformers:
                        continue
                    if 'conf_opt' not in self.job_dict[label]:
                        self.job_dict[label]['conf_opt'] = dict()
                    self.run_job(label=label,
                                     xyz=xyz,
                                     job_type='conf_opt',
                                     level_of_theory=self.conformer_opt_level,
                                     conformer=i,
                                     )
            elif len(self.species_dict[label].conformers) == 1:
                logger.info(f'Only one conformer is available for species {label}, using it as initial xyz.')
                self.species_dict[label].initial_xyz = self.species_dict[label].conformers[0]
                # check whether this conformer is isomorphic to the species 2D graph representation
                # (since this won't be checked in determine_most_stable_conformer, as there's only one)
                is_isomorphic, spawn_jobs = False, True
                mol = perceive_molecule_from_xyz(self.species_dict[label].initial_xyz,
                                                 charge=self.species_dict[label].charge,
                                                 multiplicity=self.species_dict[label].multiplicity,
                                                 n_radicals=self.species_dict[label].number_of_radicals,
                                                 )
                try:
                    is_isomorphic = check_isomorphism(self.species_dict[label].mol, mol)
                except ValueError as e:
                    logger.error(f'Could not determine isomorphism for species {label}. '
                                 f'Got the following error:\n{e}')
                    if are_coords_compliant_with_graph(xyz=self.species_dict[label].initial_xyz, mol=mol):
                        # this is still considered isomorphic
                        self.species_dict[label].conf_is_isomorphic, spawn_jobs = True, True
                    else:
                        self.species_dict[label].conf_is_isomorphic, spawn_jobs = False, self.allow_nonisomorphic_2d
                if is_isomorphic:
                    logger.info(f'The only conformer for species {label} was found to be isomorphic '
                                f'with the 2D graph representation {mol.to_smiles()}\n')
                    self.output[label]['conformers'] += 'single conformer passed isomorphism check; '
                    self.output[label]['job_types']['conf_opt'] = True
                    self.species_dict[label].conf_is_isomorphic = True
                else:
                    logger.error(f'The only conformer for species {label} is not isomorphic '
                                 f'with the 2D graph representation {mol.to_smiles()}\n')
                    self.species_dict[label].conf_is_isomorphic = False
                    if are_coords_compliant_with_graph(xyz=self.species_dict[label].initial_xyz, mol=mol):
                        logger.info('Using this conformer anyway (it is compliant with the 2D graph)')
                        spawn_jobs = True
                    elif self.allow_nonisomorphic_2d:
                        logger.info('Using this conformer anyway (allow_nonisomorphic_2d was set to True)')
                        spawn_jobs = True
                    else:
                        logger.info('Not using this conformer (to change this behavior, set allow_nonisomorphic_2d '
                                    'to True)')
                        spawn_jobs = False
                if mol is None and (self.allow_nonisomorphic_2d or self.species_dict[label].charge):
                    self.output[label]['job_types']['conf_opt'] = True
                if spawn_jobs:
                    if self.species_dict[label].multi_species is None or \
                            all([species.initial_xyz is not None for species in self.species_list
                                 if species.multi_species == self.species_dict[label].multi_species]):
                        if not self.composite_method:
                            if self.job_types['opt']:
                                self.run_opt_job(label, self.fine_only)
                            else:
                                # opt wasn't requested, skip directly to additional relevant job types
                                if self.job_types['freq']:
                                    self.run_freq_job(label)
                                if self.job_types['sp']:
                                    self.run_sp_job(label)
                                if self.job_types['rotors']:
                                    self.run_scan_jobs(label)
                                if self.job_types['onedmin']:
                                    self.run_onedmin_job(label)
                                if self.job_types['orbitals']:
                                    self.run_orbitals_job(label)
                        else:
                            self.run_composite_job(label)

    def parse_conformer(self,
                        job: JobAdapter,
                        label: str,
                        i: int,
                        ):
        """
        Parse E0 (kJ/mol) from the conformer opt output file.
        For species, save it in the Species.conformer_energies attribute, and record the level of the job
        (Species.conformer_levels, Species.conformer_logs, Species.conformer_input_options and
        Species.conformer_arc_releases for the geometry of a conformer opt job, and Species.conformer_energy_sources,
        with the job's input options and ARC release, for the energy).
        Fot TSs, save it in the TSGuess.energy attribute, and also parse the geometry.

        Args:
            job (JobAdapter): The conformer job object.
            label (str): The TS species label.
            i (int): The conformer index.

        Returns:
            bool: Whether the conformer job is being troubleshooted by running a new job.
        """
        if job.job_status[1]['status'] == 'done':
            xyz = parser.parse_geometry(log_file_path=job.local_path_to_output_file)
            energy = parser.parse_e_elect(log_file_path=job.local_path_to_output_file)
            if self.species_dict[label].is_ts:
                tsg = next((guess for guess in self.species_dict[label].ts_guesses
                            if guess.conformer_index == i), None)
                if tsg is None:
                    logger.warning(f'Could not find TSGuess for conformer {i} of {label} '
                                   f'(expected a matching conformer_index); skipping.')
                    return False
                tsg.energy = energy
                tsg.opt_xyz = xyz
                if energy is not None:
                    logger.debug(f'Energy for TSGuess {i} of {label} is {energy:.2f}')
                else:
                    logger.debug(f'Energy for TSGuess {i} of {label} is None')
            else:
                species = self.species_dict[label]
                input_options = job_input_options(job, label)
                arc_release = read_arc_release(job.local_path_to_output_file)
                if xyz is not None:
                    species.conformers[i] = xyz
                if xyz is not None or job.job_type == 'conf_sp':
                    species.conformer_energies[i] = energy
                    species.record_conformer_energy_source(
                        i, CONFORMER_ENERGY_KIND_ELECTRONIC if energy is not None else None, job.level,
                        input_options=input_options if energy is not None else None,
                        arc_release=arc_release if energy is not None else None)
                if xyz is not None and job.job_type != 'conf_sp':
                    species.record_conformer_geometry_level(i, job.level, log_path=job.local_path_to_output_file,
                                                            input_options=input_options, arc_release=arc_release)
                if energy is not None:
                    logger.debug(f'Energy for conformer {i} of {label} is {energy:.2f}')
                else:
                    logger.debug(f'Energy for conformer {i} of {label} is None')
        else:
            logger.warning(f'Conformer {i} for {label} did not converge.')
            if job.job_status[1]['status'] == 'errored' and job.times_rerun == 0:
                job.times_rerun += 1
                self.troubleshoot_ess(label=label, job=job, level_of_theory=job.level, conformer= job.conformer if job.conformer is not None else None) 
                return True
            if job.times_rerun == 0 and self.trsh_ess_jobs:
                self._run_a_job(job=job, label=label, rerun=True)
                return True
        return False

    def determine_most_stable_conformer(self, label, sp_flag=False):
        """
        Determine the most stable conformer for a species (which is not a TS).
        Also run an isomorphism check.
        Save the resulting xyz as `initial_xyz`.

        Args:
            label (str): The species label.
            sp_flag (bool): Whether this is a single point calculation job.
        """
        if self.species_dict[label].is_ts:
            raise SchedulerError('The determine_most_stable_conformer() method does not deal with transition '
                                 'state guesses.')
        if 'conf_opt' in self.job_dict[label].keys() and all(e is None for e in self.species_dict[label].conformer_energies):
            logger.error(f'No conformer converged for species {label}! Trying to troubleshoot conformer jobs...')
            for i, job in self.job_dict[label]['conf_opt'].items():
                self.troubleshoot_ess(label, job, level_of_theory=job.level, conformer=job.conformer)
            if not self.has_running_conformer_jobs(label) \
                    and get_conformer_isomorphism_trsh_history(self.output[label]['conformers']):
                logger.warning(f'No conformer of species {label} converged at the current conformer isomorphism '
                               f'troubleshooting level. Trying the next level.')
                self.troubleshoot_conformer_isomorphism(label=label)
        else:
            conformer_xyz = None
            xyzs = list()
            if self.species_dict[label].conformer_energies:
                xyzs = self.species_dict[label].conformers
            else:
                for job in self.job_dict[label]['conf_opt'].values():
                    xyzs.append(parser.parse_geometry(log_file_path=job.local_path_to_output_file))
            xyzs_in_original_order = xyzs
            energies, xyzs = sort_two_lists_by_the_first(self.species_dict[label].conformer_energies, xyzs)
            plotter.save_conformers_file(project_directory=self.project_directory,
                                         label=label,
                                         xyzs=self.species_dict[label].conformers,
                                         level_of_theory=self.conformer_opt_level if not sp_flag else self.conformer_sp_level,
                                         multiplicity=self.species_dict[label].multiplicity,
                                         charge=self.species_dict[label].charge,
                                         is_ts=False,
                                         energies=self.species_dict[label].conformer_energies,
                                         before_optimization=False,
                                         sp_flag=sp_flag,
                                         )  # after optimization
            # Run isomorphism checks if a 2D representation is available
            if self.species_dict[label].mol is not None:
                for i, xyz in enumerate(xyzs):
                    mol = perceive_molecule_from_xyz(xyz,
                                                     charge=self.species_dict[label].charge,
                                                     multiplicity=self.species_dict[label].multiplicity,
                                                     n_radicals=self.species_dict[label].number_of_radicals,
                                                     )
                    if mol is not None:
                        try:
                            is_isomorphic = check_isomorphism(self.species_dict[label].mol, mol)
                        except ValueError as e:
                            if self.allow_nonisomorphic_2d or \
                                    are_coords_compliant_with_graph(xyz=xyz, mol=self.species_dict[label].mol):
                                logger.error(f'Could not determine isomorphism for charged species {label}. '
                                             f'Optimizing the most stable conformer anyway. Got the '
                                             f'following error:\n{e}')
                                conformer_xyz = xyz
                                break
                            else:
                                logger.error(f'Could not determine isomorphism for species {label}. Got the '
                                             f'following error:\n{e}')
                            break
                        if is_isomorphic or are_coords_compliant_with_graph(xyz=xyz, mol=self.species_dict[label].mol):
                            if i == 0:
                                b_mol_smiles = mol.to_smiles() \
                                    if mol is not None else '<no 2D structure available>'
                                logger.info(f'Most stable conformer for species {label} was found to be isomorphic '
                                            f'with the 2D graph representation {b_mol_smiles}\n')
                                conformer_xyz = xyz
                                if 'passed isomorphism check' not in self.output[label]['conformers']:
                                    self.output[label]['conformers'] += f'most stable conformer ({i}) passed ' \
                                                                        f'isomorphism check; '
                                self.species_dict[label].conf_is_isomorphic = True
                            else:
                                if energies[i] is not None:
                                    mol = perceive_molecule_from_xyz(xyzs[0],
                                                                     charge=self.species_dict[label].charge,
                                                                     multiplicity=self.species_dict[label].multiplicity,
                                                                     n_radicals=self.species_dict[label].number_of_radicals,
                                                                     )
                                    smiles_1 = self.species_dict[label].mol.copy(deep=True).to_smiles() \
                                        if self.species_dict[label].mol is not None else '<no 2D structure available>'
                                    smiles_2 = mol.copy(deep=True).to_smiles() \
                                        if mol is not None else '<no 2D structure available>'
                                    logger.info(f'A conformer for species {label} was found to be isomorphic with the '
                                                f'2D graph representation {smiles_1}.\n'
                                                f'This conformer is {energies[i] - energies[0]:.2f} kJ/mol above the '
                                                f'most stable one corresponding to {smiles_2} (and is not isomorphic). '
                                                f'Using the isomorphic conformer for further geometry optimization.')
                                    self.output[label]['conformers'] += f'Conformer {i} was found to be the lowest ' \
                                                                        f'energy isomorphic conformer; '
                                conformer_xyz = xyz
                            if 'Conformers optimized and compared' not in self.output[label]['conformers']:
                                self.output[label]['conformers'] += \
                                    f'Conformers optimized and compared at {self.conformer_opt_level.simple()}; '
                            break
                        else:
                            if i == 0:
                                self.output[label]['conformers'] += f'most stable conformer ({i}) did not ' \
                                                                    f'pass isomorphism check; '
                                self.species_dict[label].conf_is_isomorphic = False
                                smiles_1 = mol.copy(deep=True).to_smiles() \
                                    if mol is not None else '<no 2D structure available>'
                                smiles_2 = self.species_dict[label].mol.copy(deep=True).to_smiles() \
                                    if self.species_dict[label].mol is not None else '<no 2D structure available>'
                                logger.warning(f'Most stable conformer for species {label} with structure '
                                               f'{smiles_1} was found to be NON-isomorphic '
                                               f'with the 2D graph representation {smiles_2}. '
                                               f'Searching for a different conformer that is isomorphic...')
                else:
                    # all conformers for the species failed isomorphism test
                    smiles_list = list()
                    for xyz in xyzs:
                        mol = perceive_molecule_from_xyz(xyz,
                                                         charge=self.species_dict[label].charge,
                                                         multiplicity=self.species_dict[label].multiplicity,
                                                         n_radicals=self.species_dict[label].number_of_radicals,
                                                         )
                        if mol is None:
                            smiles_list.append('Could not perceive molecule')
                        else:
                            smiles_list.append(mol.to_smiles())
                    if self.allow_nonisomorphic_2d or self.species_dict[label].charge:
                        # we'll optimize the most stable conformer even if it is not isomorphic to the 2D graph
                        logger.error(f'No conformer for {label} was found to be isomorphic with the 2D graph '
                                     f'representation {self.species_dict[label].mol.copy(deep=True).to_smiles()} '
                                     f'(got: {smiles_list}).  Optimizing the most stable conformer anyway.')
                        self.output[label]['conformers'] += 'No conformer was found to be isomorphic with ' \
                                                            'the 2D graph representation; '
                        if self.species_dict[label].charge:
                            logger.warning(f'Isomorphism check cannot be done for charged species {label}')
                        conformer_xyz = xyzs[0]
                    else:
                        # troubleshoot when all conformers of a species failed isomorphic test
                        logger.warning(f'Isomorphism check for all conformers of species {label} failed at '
                                       f'{self.conformer_opt_level.simple()}. '
                                       f'Attempting to troubleshoot using a different level.')
                        self.output[label]['conformers'] += \
                            f'Error: No conformer was found to be isomorphic with the 2D graph representation at ' \
                            f'{self.conformer_opt_level.simple()}; '
                        self.troubleshoot_conformer_isomorphism(label=label)
            else:
                logger.warning(f'Could not run isomorphism check for species {label} due to missing 2D graph '
                               f'representation. Using the most stable conformer for further geometry optimization.')
                conformer_xyz = xyzs[0]
            if conformer_xyz is not None:
                self.species_dict[label].initial_xyz = conformer_xyz
                self.species_dict[label].most_stable_conformer = xyzs_in_original_order.index(conformer_xyz)
                logger.info(f'Conformer number {xyzs_in_original_order.index(conformer_xyz)} for species {label} is '
                            f'used for geometry optimization.')
                self.output[label]['job_types']['conf_opt'] = True
                if sp_flag:
                    self.output[label]['job_types']['conf_sp'] = True

    def determine_most_likely_ts_conformer(self, label: str):
        """
        Determine the most likely TS conformer.
        Save the resulting xyz as the ``.initial_xyz`` attribute of the TS Species.

        A successful guess credits its method and every method listed in its ``method_sources``
        to the species' ``successful_methods``, deduplicated case-insensitively. A guess's method
        is appended to ``unsuccessful_methods`` only if it was not credited, compared
        case-insensitively as well.

        Args:
            label (str): The TS species label.
        """
        self.species_dict[label].cluster_tsgs()
        if not self.species_dict[label].is_ts:
            raise SchedulerError('determine_most_likely_ts_conformer() method only processes transition state guesses.')
        if not self.species_dict[label].successful_methods:
            # Only run this block once, not every time a TS is selecting a different guess.
            for tsg in self.species_dict[label].ts_guesses:
                if tsg.success:
                    recorded = [method.lower() for method in self.species_dict[label].successful_methods]
                    for method in [tsg.method] + list(tsg.method_sources or []):
                        if method.lower() not in recorded:
                            self.species_dict[label].successful_methods.append(method)
                            recorded.append(method.lower())
            successful_lower = [method.lower() for method in self.species_dict[label].successful_methods]
            for tsg in self.species_dict[label].ts_guesses:
                if tsg.method.lower() not in successful_lower:
                    self.species_dict[label].unsuccessful_methods.append(tsg.method)
            message = f'\nAll TS guesses for {label} terminated.'
            if self.species_dict[label].successful_methods and not self.species_dict[label].unsuccessful_methods:
                message += f'\n All methods were successful in generating guesses: ' \
                           f'{list(set(self.species_dict[label].successful_methods))}'
            elif self.species_dict[label].successful_methods:
                message += f'\nSuccessful methods: {self.species_dict[label].successful_methods}'
            elif self.species_dict[label].yml_path is not None and self.species_dict[label].final_xyz is not None:
                message += ' Geometry parsed from YAML file.'
            else:
                message += ' No method has converged!'
                logger.error(f'No TS methods for {label} have converged!')
            if self.species_dict[label].unsuccessful_methods:
                message += f'\nUnsuccessful methods: {self.species_dict[label].unsuccessful_methods}'
            logger.info(message)
            logger.info('\n')

        if all([tsg.energy is None for tsg in self.species_dict[label].ts_guesses]):
            logger.error(f'No guess converged for TS {label}!\n'
                         f'Cannot compute a rate coefficient for {self.species_dict[label].rxn_label}.')
        else:
            # Select the TSG with the lowest energy given that it has only one significant imaginary frequency.
            # Todo: consider IRC well isomorphism
            e_min, selected_i = None, None
            self.species_dict[label].ts_guesses_exhausted = True
            for tsg in self.species_dict[label].ts_guesses:
                if tsg.success and tsg.energy is not None and tsg.opt_xyz is not None \
                        and tsg.index not in self.species_dict[label].chosen_ts_list:
                    if has_detached_hydrogen(tsg.opt_xyz) \
                            and (tsg.initial_xyz is None or not has_detached_hydrogen(tsg.initial_xyz)):
                        logger.warning(f'Skipping TS guess {tsg.index} ({tsg.method}) of {label}: '
                                       f'a hydrogen atom detached from the molecule during the guess optimization.')
                    elif (e_min is None or tsg.energy < e_min) \
                            and (tsg.imaginary_freqs is None or check_imaginary_frequencies(tsg.imaginary_freqs)):
                        e_min = tsg.energy
                        selected_i = tsg.index
            e_min = None
            if selected_i is None:
                logger.warning(f'Could not determine a likely TS conformer for {label}')
                self.species_dict[label].ts_number, self.species_dict[label].chosen_ts = None, None
                self.species_dict[label].populate_ts_checks()
                return None
            else:
                rxn_txt = '' if self.species_dict[label].rxn_label is None \
                    else f' of reaction {self.species_dict[label].rxn_label}'
                logger.info(f'\n\nGeometry *guesses* of successful TS guesses for {label}{rxn_txt}:')
            for tsg in self.species_dict[label].ts_guesses:
                # Reset e_min to the lowest value regardless of other criteria (imaginary frequencies, IRC, normal modes).
                if tsg.energy is not None and (e_min is None or tsg.energy < e_min):
                    e_min = tsg.energy
            reported_tsgs = list()
            for tsg in self.species_dict[label].ts_guesses:
                if tsg.index == selected_i:
                    self.species_dict[label].chosen_ts = selected_i
                    self.species_dict[label].chosen_ts_list.append(selected_i)
                    self.species_dict[label].chosen_ts_method = tsg.method
                    self.species_dict[label].initial_xyz = tsg.opt_xyz
                    self.species_dict[label].final_xyz = None
                    self.species_dict[label].ts_guesses_exhausted = False
                    paths_key, log_path = _ts_guess_path_provenance(tsg)
                    if paths_key and log_path:
                        self.output[label]['paths'][paths_key] = log_path
                if tsg.energy is not None:
                    tsg.energy -= e_min
                if tsg.success and tsg.energy is not None:  # guess method and ts_level opt were both successful
                    methods_str = tsg.method
                    if other_sources := tsg.other_method_sources():
                        methods_str += f' (also: {", ".join(other_sources)})'
                    reported_tsgs.append((tsg, [str(tsg.index),
                                                methods_str,
                                                f'{tsg.energy:.2f}',
                                                format_duration(tsg.execution_time),
                                                ', '.join(f'{freq:.1f}' for freq in tsg.imaginary_freqs)
                                                if tsg.imaginary_freqs is not None else '']))
            headers = ['TS Guess', 'Method', ('Rel. Energy', '(kJ/mol)'),
                       'Guess Time', ('Img Freq', '(cm-1)')]
            alignments = '><>>>'
            if any(tsg.errors for tsg, _ in reported_tsgs):
                headers.append('Status')
                alignments += '<'
                for tsg, row in reported_tsgs:
                    row.append(tsg.errors)
            table = format_table(headers=headers,
                                 rows=[row for _, row in reported_tsgs],
                                 alignments=alignments,
                                 )
            for line in table:
                logger.info(line)
            for tsg, _ in reported_tsgs:
                plotter.draw_structure(xyz=tsg.initial_xyz, method='draw_3d')
            self.report_omitted_ts_guesses(label=label)
            logger.info('\n')
            if self.species_dict[label].chosen_ts is None:
                raise SpeciesError(f'Could not pair most stable conformer {selected_i} of {label} to a respective '
                                   f'TS guess')
            plotter.save_conformers_file(
                project_directory=self.project_directory,
                label=label,
                xyzs=[tsg.opt_xyz for tsg in self.species_dict[label].ts_guesses],
                level_of_theory=self.ts_guess_level,
                multiplicity=self.species_dict[label].multiplicity,
                charge=self.species_dict[label].charge,
                is_ts=True,
                energies=[tsg.energy for tsg in self.species_dict[label].ts_guesses],
                ts_methods=[f'{tsg.method} '
                            f'{tsg.method_direction if tsg.method_direction is not None else ""} '
                            f'{tsg.method_index if tsg.method_index is not None else ""} '
                            for tsg in self.species_dict[label].ts_guesses],
                im_freqs=[tsg.imaginary_freqs for tsg in self.species_dict[label].ts_guesses]
                    if any(tsg.imaginary_freqs is not None for tsg in self.species_dict[label].ts_guesses) else None,
                before_optimization=False,
            )
            if len(self.species_dict[label].ts_guesses) <= 1:
                self.species_dict[label].ts_guesses_exhausted = True

    def report_omitted_ts_guesses(self, label: str):
        """
        Report the TS guesses that were omitted from the guess list reported for a TS species,
        and the reason each one was omitted.

        Guesses that did not succeed or that have no energy are not reported individually,
        which leaves unexplained gaps in the reported guess indices. This method only reports,
        the guesses are omitted either way.

        Args:
            label (str): The TS species label.
        """
        unsuccessful = [tsg.index for tsg in self.species_dict[label].ts_guesses if not tsg.success]
        no_energy = [tsg.index for tsg in self.species_dict[label].ts_guesses
                     if tsg.success and tsg.energy is None]
        reasons = list()
        if unsuccessful:
            reasons.append(f'{", ".join(str(index) for index in unsuccessful)} '
                           f'(the guess method or its optimization did not succeed)')
        if no_energy:
            reasons.append(f'{", ".join(str(index) for index in no_energy)} (no energy was obtained)')
        if reasons:
            logger.info(f'TS guesses not listed above for {label}: {"; ".join(reasons)}.')

    def parse_composite_geo(self,
                            label: str,
                            job: JobAdapter,
                            ) -> bool:
        """
        Check that a 'composite' job converged successfully, and parse the geometry into `final_xyz`.
        Also checks (QA) that no imaginary frequencies were assigned for stable species,
        and that exactly one imaginary frequency was assigned for a TS.
        Returns ``True`` if the job converged successfully, ``False`` otherwise and troubleshoots.

        Args:
            label (str): The species label.
            job (JobAdapter): The composite job object.

        Returns:
            bool: Whether the job converged successfully.
        """
        logger.debug(f'parsing composite geo for {job.job_name}')
        freq_ok = False
        if job.job_status[1]['status'] == 'done':
            self.species_dict[label].final_xyz = parser.parse_geometry(log_file_path=job.local_path_to_output_file)
            self.record_geo_job_e_elect(label=label, job=job)
            self.output[label]['job_types']['composite'] = True
            self.output[label]['job_types']['opt'] = True
            self.output[label]['job_types']['sp'] = True
            if self.job_types['fine']:
                self.output[label]['job_types']['fine'] = True  # all composite jobs are fine if fine was asked for
            self.output[label]['paths']['composite'] = os.path.join(job.local_path_to_output_file)
            self.record_job_level(label=label, job_key='composite', level=job.level,
                                  input_options=job_input_options(job, label))
            if job.level is not None:
                self.species_dict[label].opt_level = job.level.simple()
            rxn_str = ''
            if self.species_dict[label].is_ts:
                rxn_str = f' of reaction {self.species_dict[label].rxn_label}' \
                    if self.species_dict[label].rxn_label is not None else ''
            logger.info(f'\nOptimized geometry for {label}{rxn_str} at {job.level.simple()}:\n'
                        f'{xyz_to_str(xyz_dict=self.species_dict[label].final_xyz)}\n')
            plotter.save_geo(species=self.species_dict[label], project_directory=self.project_directory)
            if not job.is_ts:
                plotter.draw_structure(species=self.species_dict[label],
                                       project_directory=self.project_directory)
            else:
                # for TSs, only use `draw_3d()`, not `show_sticks()` which gets connectivity wrong:
                plotter.draw_structure(species=self.species_dict[label],
                                       project_directory=self.project_directory,
                                       method='draw_3d')
            frequencies = parser.parse_frequencies(job.local_path_to_output_file, job.job_adapter)
            freq_ok, _ = self.check_negative_freq(label=label, job=job, vibfreqs=frequencies)
            if freq_ok:
                success = True  # run freq / scan jobs on this optimized geometry
                if not self.species_dict[label].is_ts:
                    is_isomorphic = self.species_dict[label].check_xyz_isomorphism(
                        allow_nonisomorphic_2d=self.allow_nonisomorphic_2d)
                    if is_isomorphic:
                        self.output[label]['isomorphism'] += 'composite passed isomorphism check; '
                    else:
                        self.output[label]['isomorphism'] += 'composite did not pass isomorphism check; '
                    success &= is_isomorphic
                if success:
                    self.check_change_conformer_reopt(label=label, job=job)
                self.save_restart_dict()
                return success
            elif self.troubleshoot_linear_mode_count(label=label, job=job, vibfreqs=frequencies):
                return False
            elif not self.species_dict[label].is_ts and self.trsh_ess_jobs:
                self.troubleshoot_negative_freq(label=label, job=job)
        if job.job_status[1]['status'] != 'done' or (not freq_ok and not self.species_dict[label].is_ts):
            self.troubleshoot_ess(label=label, job=job, level_of_theory=job.level)
        return False  # return ``False``, so no freq / scan jobs are initiated for this unoptimized geometry

    def parse_opt_e_elect(self,
                          label: str,
                          job: JobAdapter,
                          ) -> bool:
        """
        Parse electronic energy for 'opt' or 'optfreq' job if it converged successfully.

        Args:
            label (str): The species label.
            job (JobAdapter): The optimization job object.
        """
        multi_species = any(spc.multi_species == label for spc in self.species_list)

        if multi_species:
            for spc in self.species_list:
                if spc.multi_species == label:
                    self.species_dict[spc.label].e_elect = parser.parse_e_elect(log_file_path=self.multi_species_path_dict[spc.label])
                    self.save_e_elect(spc.label)
        else:
            e_elect_value = parse_job_e_elect(job) if label in self.species_dict.keys() else dict()
            self.species_dict[label].e_elect = e_elect_value
            self.save_e_elect(label)

    def parse_opt_geo(self,
                      label: str,
                      job: JobAdapter,
                      ) -> bool:
        """
        Check that an 'opt' or 'optfreq' job converged successfully, and parse the geometry into `final_xyz`.
        If the job is 'optfreq', also checks (QA) that no imaginary frequencies were assigned for stable species,
        and that exactly one imaginary frequency was assigned for a TS.
        Returns ``True`` if the job (or both jobs) converged successfully, ``False`` otherwise and troubleshoots opt.

        Args:
            label (str): The species label.
            job (JobAdapter): The optimization job object.

        Returns:
            bool: Whether the job converged successfully.
        """
        success = False
        multi_species_opt_xyzs = dict()
        logger.debug(f'parsing opt geo for {job.job_name}')
        if job.job_status[1]['status'] == 'done':
            multi_species = any(spc.multi_species == label for spc in self.species_list)
            species_labels = [spc.label for spc in self.species_list if spc.multi_species == label]\
                if multi_species else list()
            opt_xyz = parser.parse_geometry(log_file_path=job.local_path_to_xyz or job.local_path_to_output_file) \
                if label in self.species_dict.keys() else dict()
            if multi_species:
                for spc in self.species_list:
                    if spc.multi_species == label:
                        multi_species_opt_xyzs[spc.label] = parser.parse_geometry(log_file_path=self.multi_species_path_dict[spc.label])

            if not job.fine and self.job_types['fine'] \
                    and not job.level.method_type == 'wavefunction' \
                    and self.species_dict[label].irc_label is None:
                # Run opt again using a finer grid.
                # Store the coarse opt path before it gets overwritten by the fine opt.
                self.output[label]['paths']['geo_coarse'] = job.local_path_to_output_file
                # Save the optimized geometry as ``initial_xyz``, since trsh looks there.
                if multi_species:
                    for spc in self.species_list:
                        if spc.multi_species == label:
                            spc.initial_xyz = multi_species_opt_xyzs[spc.label]
                else:
                    self.species_dict[label].initial_xyz = opt_xyz
                self.run_job(label=species_labels if multi_species else label,
                             xyz=opt_xyz if not multi_species else None,
                             level_of_theory=job.level,
                             job_type='opt',
                             fine=True,
                             )
            else:
                success = True
                if multi_species:
                    for spc in self.species_list:
                        if spc.multi_species == label:
                            self.species_dict[spc.label].final_xyz = multi_species_opt_xyzs[spc.label]
                            self.post_opt_geo_work(spc.label, job)
                else:
                    self.species_dict[label].final_xyz = opt_xyz
                    self.post_opt_geo_work(label, job)
                    self.record_geo_job_e_elect(label=label, job=job)
                if 'optfreq' in job.job_name:
                    self.check_freq_job(label, job)
                if not multi_species:
                    if not self.species_dict[label].is_ts:
                        plotter.draw_structure(species=self.species_dict[label], project_directory=self.project_directory)
                        if self.species_dict[label].irc_label is not None:
                            self.save_restart_dict()
                            self.check_irc_species(label=label)
                            return False
                        is_isomorphic = self.species_dict[label].check_xyz_isomorphism(
                            allow_nonisomorphic_2d=self.allow_nonisomorphic_2d)
                        if is_isomorphic:
                            if 'opt passed isomorphism check' not in self.output[label]['isomorphism']:
                                self.output[label]['isomorphism'] += 'opt passed isomorphism check; '
                        else:
                            self.output[label]['isomorphism'] += 'opt did not pass isomorphism check; '
                        success &= is_isomorphic
                    else:
                        # for TSs, only use `draw_3d()`, not `show_sticks()` which gets connectivity wrong:
                        plotter.draw_structure(species=self.species_dict[label],
                                               project_directory=self.project_directory,
                                               method='draw_3d')
                    if success:
                        if self.runs_separate_freq_job(label):
                            self.stage_change_conformer_reopt(label=label, job=job)
                        else:
                            self.check_change_conformer_reopt(label=label, job=job)
                self.save_restart_dict()
        elif self.trsh_ess_jobs:
            self.troubleshoot_opt_jobs(label=label, job=job)
        return success

    def post_opt_geo_work(self, 
                          spc_label: str, 
                          job: JobAdapter):
        """
        Few steps to finish after running the opt job.

        Args:
            spc_label (str): The species label.
            job (JobAdapter): The optimization job object.
        """
        self.output[spc_label]['job_types']['opt'] = True
        if self.job_types['fine']:
            self.output[spc_label]['job_types']['fine'] = True
        configured, ran = self.opt_level.simple() if self.opt_level is not None else '', job.level.simple()
        same_level = get_level_name(configured) == get_level_name(ran)
        self.species_dict[spc_label].opt_level = configured if same_level else ran
        plotter.save_geo(species=self.species_dict[spc_label], project_directory=self.project_directory)
        if self.species_dict[spc_label].is_ts:
            rxn_str = f' of reaction {self.species_dict[spc_label].rxn_label}' \
                if self.species_dict[spc_label].rxn_label is not None else ''
        else:
            rxn_str = ''
        logger.info(f'\nOptimized geometry for {spc_label}{rxn_str} at {job.level.simple()}:\n'
                    f'{xyz_to_str(self.species_dict[spc_label].final_xyz)}\n')
        self.output[spc_label]['paths']['geo'] = job.local_path_to_output_file  # will be overwritten with freq
        self.record_job_level(label=spc_label, job_key='opt', level=job.level,
                              input_options=job_input_options(job, spc_label))

    def runs_separate_freq_job(self, label: str) -> bool:
        """
        Whether a converged opt of the species is followed by a separate freq job (see ``spawn_post_opt_jobs``).

        Args:
            label (str): The species label.

        Returns:
            bool: ``True`` if a freq job will check the optimized geometry.
        """
        return bool(self.job_types['freq'] and self.species_dict[label].number_of_atoms > 1
                    and self.species_dict[label].irc_label is None)

    def record_geo_job_e_elect(self, label: str, job: JobAdapter) -> None:
        """
        Store the electronic energy and the level signature of the opt (or composite) job whose geometry became
        the species ``final_xyz`` as ``geo_e_elect`` and ``geo_level`` in the output dict.
        Both are ``None`` if the job's energy cannot be parsed, or if the job is
        not of the type the baseline energy comes from (an opt troubleshooting a composite run).

        Args:
            label (str): The species label.
            job (JobAdapter): The converged opt or composite job.
        """
        e_elect = parse_job_e_elect(job) if job.job_type == ('composite' if self.composite_method else 'opt') \
            else None
        self.output[label]['geo_e_elect'] = e_elect
        self.output[label]['geo_level'] = job_level_signature(job) if e_elect is not None else None

    def get_latest_geo_job_e_elect(self, label: str) -> tuple[float | None, str | None]:
        """
        Get the electronic energy of the opt (or composite) job whose geometry is the species ``final_xyz``, and its
        level. The values stored by ``record_geo_job_e_elect`` are used, an explicit ``None`` included. Without them
        (output written before they existed), only the latest successful job is read.

        Args:
            label (str): The species label.

        Returns:
            tuple[float | None, str | None]: The electronic energy in kJ/mol and the job's level signature
                (see ``job_level_signature``), both ``None`` if no such job output is available.
        """
        entry = self.output.get(label) or dict()
        if 'geo_e_elect' in entry:
            return entry['geo_e_elect'], entry.get('geo_level')
        job_type = 'composite' if self.composite_method else 'opt'
        done_jobs = [job for job in self.job_dict.get(label, dict()).get(job_type, dict()).values()
                     if job.job_status[1]['status'] == 'done']
        e_elect = parse_job_e_elect(done_jobs[-1]) if done_jobs else None
        return (e_elect, job_level_signature(done_jobs[-1])) if e_elect is not None else (None, None)

    def pending_conformer_changes(self, label: str) -> list[dict]:
        """
        Get the 'change conformer' records of a species that were not judged yet.

        Args:
            label (str): The species label.

        Returns:
            list[dict]: The pending records.
        """
        rotors_dict = self.species_dict[label].rotors_dict or dict()
        return [method for rotor in rotors_dict.values() for method in rotor.get('trsh_methods', list())
                if 'change conformer' in method and 'verified' in method and method['verified'] is None]

    def record_pending_conformer_changes(self) -> None:
        """
        Record in the output dict how many 'change conformer' records of each species were not judged.
        Called at the end of the run (also a restarted one).
        """
        for label in self.species_dict:
            if label in self.output:
                self.output[label]['conformer_change_pending'] = len(self.pending_conformer_changes(label))

    def stage_change_conformer_reopt(self, label: str, job: JobAdapter) -> None:
        """
        Store the energy and level of a re-opt on its pending records, to be judged once its freq job passes.
        The staged energy and level persist across restarts.

        Args:
            label (str): The species label.
            job (JobAdapter): The converged opt job.
        """
        if job.job_type != ('composite' if self.composite_method else 'opt'):
            return
        e_elect, level = parse_job_e_elect(job), job_level_signature(job)
        for method in self.pending_conformer_changes(label):
            method['reopt_e_elect'], method['reopt_level'] = e_elect, level

    def check_change_conformer_reopt(self, label: str, job: JobAdapter | None = None) -> None:
        """
        Check that a re-optimization started from a lower conformer found by a rotor scan reached a new geometry.
        The same energy as before the change (or, without a comparable energy, the same scanned dihedral) means the
        lower conformer was not reached, and the species is flagged as not verified (see ``is_same_conformer``).
        An electronic energy higher than before the change by 0.1 kJ/mol or more marks the
        record as not verified and flags the species, whatever the dihedral.
        The latest change (by ``change_index``) is judged, and its verdict closes every older pending change.
        A dihedral that cannot be computed (collinear atoms), or a non-finite energy, counts as not compared. Without
        a dihedral, the change stays pending unless a known energy decides (see ``is_same_conformer``).
        Only a job of the type the baseline energy came from (composite or opt) is compared; an opt troubleshooting
        a composite run is not.
        The energies are not compared when the jobs ran at different effective levels (``job_level_signature``).
        Records written before this check existed (no ``'verified'`` key) are not re-judged.
        Without a job, the energy and level staged by ``stage_change_conformer_reopt`` are used.

        Args:
            label (str): The species label.
            job (JobAdapter, optional): The converged opt or composite job.
        """
        pending = self.pending_conformer_changes(label)
        if not pending:
            return
        record = max(enumerate(pending), key=lambda item: (item[1].get('change_index', -1), item[0]))[1]
        if job is not None:
            if job.job_type != ('composite' if self.composite_method else 'opt'):
                return
            new_e_elect = parse_job_e_elect(job)
            new_level = job_level_signature(job) if record.get('pre_level') is not None else None
        elif 'reopt_level' in record:
            new_e_elect, new_level = record['reopt_e_elect'], record['reopt_level']
        else:
            return
        new_xyz = self.species_dict[label].final_xyz
        pre_e_elect = record.get('pre_e_elect')
        d_dihedral = None
        if record.get('pre_xyz') is not None and new_xyz is not None:
            d_dihedral = abs(get_angle_in_180_range(
                calculate_dihedral_angle(coords=new_xyz, torsion=record['torsion'], index=1)
                - calculate_dihedral_angle(coords=record['pre_xyz'], torsion=record['torsion'], index=1)))
            if not np.isfinite(d_dihedral):
                d_dihedral = None
        if record.get('pre_level') is not None \
                and normalize_job_level_signature(record['pre_level']) != normalize_job_level_signature(new_level):
            new_e_elect = None
        e_rise = new_e_elect - pre_e_elect if new_e_elect is not None and pre_e_elect is not None else None
        if e_rise is not None and not np.isfinite(e_rise):
            e_rise = None
        d_energy = abs(e_rise) if e_rise is not None else None
        energy_gap = record.get('energy_gap')
        energy_decides = d_energy is not None and (energy_gap is None or energy_gap >= 0.1)
        if d_dihedral is None and not energy_decides and (d_energy is None or d_energy < 0.1):
            logger.warning(f'Could not compare the re-optimized geometry of {label} with the one before the '
                           f'conformer change; its conformer stays unverified.')
            return
        same_conformer = is_same_conformer(d_dihedral=d_dihedral, d_energy=d_energy, energy_gap=energy_gap)
        energy_rose = e_rise is not None and e_rise >= 0.1
        for method in pending:
            method['verified'] = not same_conformer and not energy_rose
        if energy_rose:
            job_type = 'composite' if self.composite_method else 'opt'
            self.flag_conformer_not_verified(
                label=label,
                cause=f'Re-optimization of {label} from the conformer the scan of torsion {record["torsion"]} '
                      f'found {format_energy_gap(record.get("energy_gap"))} at the scan level ended '
                      f'{e_rise:.2f} kJ/mol above the energy before the conformer change, both at the '
                      f'{job_type} level; the geometry used is higher than the one it replaced.')
        elif same_conformer:
            energy_txt = f'energy change {d_energy:.2f} kJ/mol' if d_energy is not None else 'energy not compared'
            dihedral_txt = f'dihedral change {d_dihedral:.1f} deg' if d_dihedral is not None else 'dihedral not compared'
            self.flag_conformer_not_verified(
                label=label,
                cause=f'Re-optimization of {label} from the lower conformer found by the scan of torsion '
                      f'{record["torsion"]} returned to the previous geometry or a symmetry-equivalent copy of it '
                      f'({energy_txt}, {dihedral_txt}); the conformer {format_energy_gap(energy_gap)} '
                      f'was not reached.')

    def flag_unresolved_lower_conformer(self,
                                        label: str,
                                        rotor_index: int,
                                        energy_gap: float | None,
                                        reason: str,
                                        ) -> None:
        """
        Flag a species whose rotor scan found a lower conformer that ARC will not move to.

        Args:
            label (str): The species label.
            rotor_index (int): The rotor index in the species rotors_dict.
            energy_gap (float, optional): How much lower the conformer is in kJ/mol.
            reason (str): Why the lower conformer is left unresolved.
        """
        scan = self.species_dict[label].rotors_dict[rotor_index]['scan']
        self.flag_conformer_not_verified(
            label=label,
            cause=f'Rotor scan of torsion {scan} of {label} still finds a conformer {format_energy_gap(energy_gap)}, '
                  f'and {reason}; the geometry used is not the lowest conformer found.')

    def flag_conformer_not_verified(self, label: str, cause: str) -> None:
        """
        Mark a species as not verified to be at the lowest conformer found, and record the cause.

        Args:
            label (str): The species label.
            cause (str): The reason.
        """
        logger.warning(f'\n\nSPECIES {label} IS NOT VERIFIED: {cause}\n')
        previous_cause = self.output[label].get('conformer_verified_cause') or '' \
            if self.output[label].get('conformer_verified') is False else ''
        if cause not in previous_cause:
            self.output[label]['conformer_verified_cause'] = f'{previous_cause} {cause}'.strip()
        self.output[label]['conformer_verified'] = False
        self.output[label]['warnings'] += f'{cause}; '

    def set_conformer_verified(self, label: str) -> None:
        """
        Set ``conformer_verified`` to ``True`` once every rotor of the species was scanned and passed the scan check
        (each has a scan output and ``success`` is ``True``), and no lower conformer is pending or unresolved.
        A ``False`` value is kept. A species without scanned rotors keeps ``None``.

        Args:
            label (str): The species label.
        """
        if self.output[label].get('conformer_verified') is False:
            return
        self.output[label]['conformer_verified'] = None
        rotors = list((self.species_dict[label].rotors_dict or dict()).values())
        if not rotors or any(rotor['success'] is not True or not rotor.get('scan_path') for rotor in rotors):
            return
        if any('change conformer' in method and 'verified' in method and method['verified'] is None
               for rotor in rotors for method in rotor.get('trsh_methods', list())):
            return
        self.output[label]['conformer_verified'] = True

    def get_chosen_tsg(self, label: str) -> TSGuess | None:
        """
        Get the TSGuess object of a TS species that is currently being optimized.

        The ``chosen_ts`` attribute of an ARCSpecies object stores a ``TSGuess.index``, which is an identity
        assigned to a TS guess when it is appended to the species. It is not a position in a list, and in
        particular it is not the ``TSGuess.conformer_index`` attribute, which is the index of the conformer
        optimization job spawned for the guess (i.e., a position in the list of *successful* TS guesses).
        If ``chosen_ts`` is ``None``, no selection was made among several guesses. That happens when only a
        single TS guess was successful and was sent directly to a geometry optimization, in which case that
        guess is returned, and after a restart file with ambiguous TS guess identities was repaired, in which
        case there may be several successful guesses and ``None`` is returned.

        Args:
            label (str): The TS species label.

        Returns:
            TSGuess | None: The chosen TSGuess object, or ``None`` if it could not be determined.
        """
        if self.species_dict[label].chosen_ts is not None:
            return next((tsg for tsg in self.species_dict[label].ts_guesses
                         if tsg.index == self.species_dict[label].chosen_ts), None)
        successful_tsgs = [tsg for tsg in self.species_dict[label].ts_guesses if tsg.success]
        return successful_tsgs[0] if len(successful_tsgs) == 1 else None

    def check_freq_job(self,
                       label: str,
                       job: JobAdapter,
                       ):
        """
        Check that a freq job converged successfully. Also checks (QA) that no imaginary frequencies were assigned for
        stable species, and that exactly one imaginary frequency was assigned for a TS. A stable species whose
        frequencies fall short of the 3N-5 of a linear molecule is troubleshot by ``troubleshoot_linear_mode_count``.

        The SCF reference this job declared is recorded only if its geometry survives the check. A
        TS whose normal mode displacement fails is switched to a different guess inside
        ``post_freq_actions``, which clears the per-job reference records of the abandoned guess
        along with everything else that described it; recording afterwards would write one of them
        straight back, and the next guess' sp job would then be compared against the reference of a
        geometry that is gone.

        Args:
            label (str): The species label.
            job (JobAdapter): The frequency job object instance.
        """
        freq_ok = False
        if job.job_status[1]['status'] == 'done':
            if not os.path.isfile(job.local_path_to_output_file):
                raise SchedulerError('Called check_freq_job with no output file')
            vibfreqs = parser.parse_frequencies(log_file_path=str(job.local_path_to_output_file))
            freq_ok, switched_ts = self.post_freq_actions(label=label, job=job, vibfreqs=vibfreqs)
            if freq_ok and not switched_ts:
                self.record_scf_reference(label=label, job=job)
            if not freq_ok:
                if self.troubleshoot_linear_mode_count(label=label, job=job, vibfreqs=vibfreqs):
                    return
                if not self.species_dict[label].is_ts and self.trsh_ess_jobs:
                    # Only trsh neg freq here for non TS species, trsh TS species is done in check_negative_freq().
                    self.troubleshoot_negative_freq(label=label, job=job)
                if vibfreqs is not None:
                    self.output[label]['warnings'] += WRONG_FREQ_MESSAGE
        if job.job_status[1]['status'] != 'done' or (not freq_ok and not self.species_dict[label].is_ts):
            self.troubleshoot_ess(label=label, job=job, level_of_theory=job.level)

    def post_freq_actions(self,
                          label: str,
                          job: JobAdapter,
                          vibfreqs: list | np.ndarray | None,
                          ) -> tuple[bool, bool]:
        """
        Run the imaginary frequency QA and, if it passes, perform every action a converged freq job
        is expected to leave behind.

        Pipe mode computes a batch of freq tasks outside the Scheduler's job machinery and hands the
        results back to be checked, so it is a second caller of this method. Both routes share it so
        that a species cannot be reported as converged while missing the artifacts its consumers
        read: ``species.freqs``, which carries the frequencies into the restart and output files, and
        the ``freq.out`` copy under the species output folder, whose absence makes
        ``compute_rxn_e0()`` give up on the reaction E0 check. For a TS this is also where the normal
        mode displacement check runs, so skipping it would leave the TS permanently un-validated.

        Troubleshooting a failed check is deliberately not done here: it resubmits jobs and therefore
        needs a real job object, which only a Scheduler-submitted job has.

        Args:
            label (str): The species label.
            job (JobAdapter): The frequency job object instance.
            vibfreqs (list | np.ndarray | None): The vibrational frequencies,
                                                 or ``None`` if they could not be parsed.

        Returns:
            tuple[bool, bool]: Whether the frequencies passed the check,
                               and whether a different TS guess was selected as a result.
        """
        freq_ok, switch_ts = self.check_negative_freq(label=label, job=job, vibfreqs=vibfreqs)
        if not freq_ok:
            return False, switch_ts
        if vibfreqs is not None:
            self.species_dict[label].freqs = [float(f) for f in vibfreqs]
        # Copy the frequency file to the species / TS output folder.
        folder_name = 'rxns' if self.species_dict[label].is_ts else 'Species'
        freq_path = os.path.join(self.project_directory, 'output', folder_name, label, 'geometry', 'freq.out')
        os.makedirs(os.path.dirname(freq_path), exist_ok=True)
        safe_copy_file(source=job.local_path_to_output_file, destination=freq_path)
        # Set species.polarizability.
        polarizability = parser.parse_polarizability(job.local_path_to_output_file)
        if polarizability is not None:
            self.species_dict[label].transport_data.polarizability = (polarizability, str('angstroms^3'))
            if self.species_dict[label].transport_data.comment:
                self.species_dict[label].transport_data.comment += \
                    str(f'\nPolarizability calculated at the {self.freq_level.simple()} level of theory')
            else:
                self.species_dict[label].transport_data.comment = \
                    str(f'Polarizability calculated at the {self.freq_level.simple()} level of theory')
        if self.species_dict[label].is_ts:
            if self.species_dict[label].rxn_index in self.rxn_dict.keys():
                check_ts(reaction=self.rxn_dict[self.species_dict[label].rxn_index],
                         job=job,
                         checks=['NMD'],
                         skip_nmd=self.skip_nmd,
                         )
            if self.species_dict[label].ts_checks['NMD'] is False:
                logger.info(f'TS {label} did not pass the normal mode displacement check. '
                            f'Status is:\n{self.species_dict[label].ts_checks}\n'
                            f'Searching for a better TS conformer...')
                self.switch_ts(label)
                switch_ts = True
        for message in [WRONG_FREQ_MESSAGE, LINEAR_MODE_COUNT_MESSAGE, NO_FREQ_MESSAGE]:
            self.output[label]['warnings'] = self.output[label]['warnings'].replace(message, '')
        if not switch_ts and getattr(job, 'job_type', 'freq') != 'optfreq':
            self.check_change_conformer_reopt(label=label)
            self.save_restart_dict()
        if not switch_ts and species_has_sp(self.output[label], self.species_dict[label].yml_path):
            self.check_rxn_e0_by_spc(label)
        return True, switch_ts

    def check_negative_freq(self,
                            label: str,
                            job: JobAdapter,
                            vibfreqs: list | np.ndarray | None,
                            ) -> tuple[bool, bool]:
        """
        A helper function for determining the number of negative frequencies. Also logs appropriate errors.
        A species that is not a TS must not have fewer vibrational frequencies than the 3N-5 of a linear molecule
        where its geometry makes it linear (see ``get_linear_mode_shortfall``).

        A TS guess with no usable frequencies (``vibfreqs`` is ``None``) cannot be confirmed: it is recorded as
        tried, so that it is not selected again, and a different TS guess is looked for. If no guess was chosen
        and the optimized one cannot be named, no guess is switched.

        Args:
            label (str): The species label.
            job (JobAdapter): The optimization job object.
            vibfreqs (list | np.ndarray | None): The vibrational frequencies, or ``None`` if they could not be parsed.

        Returns:
            tuple[bool, bool]: Whether the number of negative frequencies (and of a linear species' frequencies)
                               is as expected,
                               and whether a different TS guess was selected as a result.
        """
        if vibfreqs is None:
            logger.error(f'Could not parse frequencies for {label} from the freq job output file '
                         f'{job.local_path_to_output_file}. Treating the freq job as unsuccessful.')
            if NO_FREQ_MESSAGE not in self.output[label]['warnings']:
                self.output[label]['warnings'] += NO_FREQ_MESSAGE
            if not self.species_dict[label].is_ts:
                return False, False
            chosen_tsg = self.get_chosen_tsg(label=label)
            if chosen_tsg is None and self.species_dict[label].chosen_ts is None:
                return False, False
            refused_index = self.species_dict[label].chosen_ts if chosen_tsg is None else chosen_tsg.index
            if chosen_tsg is not None and refused_index not in self.species_dict[label].chosen_ts_list:
                self.species_dict[label].chosen_ts_list.append(refused_index)
            logger.warning(f'No frequencies of TS guess {refused_index} of {label} could be used, so this guess cannot '
                           f'be confirmed. Looking for another TS guess for {label}...')
            self.switch_ts(label=label)
            return False, True
        if len(vibfreqs) == 0 and not self.species_dict[label].is_ts and self.species_dict[label].number_of_atoms > 1:
            logger.error(f'The freq job for {label} yielded no frequencies, but {label} is a polyatomic non-TS '
                         f'species and should have vibrational modes. Treating the freq job as unsuccessful.')
            return False, False
        neg_freqs = list()
        for freq in vibfreqs:
            if freq < 0:
                neg_freqs.append(freq)
        if not self.species_dict[label].is_ts:
            if len(neg_freqs) != 0:
                logger.error(f'Species {label} has {len(neg_freqs)} imaginary frequencies ({neg_freqs}), '
                             f'should have exactly 0.')
                if f'{len(neg_freqs)} imaginary freq for' not in self.output[label]['warnings']:
                    self.output[label]['warnings'] += f'Warning: {len(neg_freqs)} imaginary freq for stable species ' \
                                                      f'({neg_freqs}); '
                return False, False
            else:
                shortfall = self.get_linear_mode_shortfall(label=label, vibfreqs=vibfreqs, level=job.level)
                if shortfall is not None:
                    logger.error(f'Species {label} is linear and should have {shortfall.expected} (3N-5) vibrational '
                                 f'frequencies, but its freq job gave {shortfall.found}. '
                                 f'Treating the freq job as unsuccessful.')
                    if LINEAR_MODE_COUNT_MESSAGE not in self.output[label]['warnings']:
                        self.output[label]['warnings'] += LINEAR_MODE_COUNT_MESSAGE
                    return False, False
                self.output[label]['job_types']['freq'] = True
                self.output[label]['paths']['freq'] = job.local_path_to_output_file
                self.record_job_level(label=label, job_key='freq', level=freq_level_of_job(job),
                                      input_options=job_input_options(job, label))
                if not self.testing:
                    # Update restart dictionary and save the yaml restart file:
                    self.save_restart_dict()
                return True, False
        else:
            # This is a TS. Assign the imaginary frequencies to the respective TSGuess.
            chosen_tsg = self.get_chosen_tsg(label=label)
            if chosen_tsg is None and self.species_dict[label].chosen_ts is None:
                # No selection was made among the TS guesses, so the frequencies cannot be attributed to one.
                # They still describe the geometry that was optimized, so the check is decided on them directly.
                n_successful = len([tsg for tsg in self.species_dict[label].ts_guesses if tsg.success])
                logger.warning(f'No TS guess is currently selected for {label} ({n_successful} successful TS '
                               f'guesses), so the imaginary frequencies {neg_freqs} cannot be attributed to a '
                               f'TS guess. Checking them against the optimized geometry of {label} itself.')
                if 'imaginary freqs could not be attributed' not in self.output[label]['warnings']:
                    self.output[label]['warnings'] += f'Warning: the imaginary freqs could not be attributed to a ' \
                                                      f'TS guess ({neg_freqs}); '
            elif chosen_tsg is None:
                logger.warning(f'Could not match the chosen TS guess index {self.species_dict[label].chosen_ts} of '
                               f'{label} to any of its TS guesses (available TS guess indices: '
                               f'{[tsg.index for tsg in self.species_dict[label].ts_guesses]}). '
                               f'The imaginary frequencies {neg_freqs} could not be attributed to a TS guess, '
                               f'the frequency check for {label} is therefore considered unverified. '
                               f'Searching for a better TS conformer...')
                if 'imaginary freqs could not be attributed' not in self.output[label]['warnings']:
                    self.output[label]['warnings'] += f'Warning: the imaginary freqs could not be attributed to a ' \
                                                      f'TS guess ({neg_freqs}); '
                self.switch_ts(label=label)
                return False, True
            if chosen_tsg is not None:
                chosen_tsg.imaginary_freqs = neg_freqs
            if not check_imaginary_frequencies(neg_freqs):
                # Imaginary frequencies are problematic, try choosing a different TSGuess, and optimize it.
                add_text = f' major imaginary frequency between {LOWEST_MAJOR_TS_FREQ} and {HIGHEST_MAJOR_TS_FREQ}.' \
                    if len(neg_freqs) == 1 and (neg_freqs[0] < LOWEST_MAJOR_TS_FREQ
                                                or neg_freqs[0] > HIGHEST_MAJOR_TS_FREQ) else ''
                logger.error(f'TS {label} has {len(neg_freqs)} imaginary frequencies ({neg_freqs}), '
                             f'should have exactly 1{add_text}.')
                if f'{len(neg_freqs)} imaginary freqs for' not in self.output[label]['warnings']:
                    self.output[label]['warnings'] += f'Warning: {len(neg_freqs)} imaginary freqs for TS ({neg_freqs}); '
                    logger.info(f'TS {label} did not pass the negative frequency check. '
                                f'Status is:\n{self.species_dict[label].ts_checks}\n')
                if chosen_tsg is None:
                    # The frequencies belong to no identifiable guess, so switching guesses would discard a
                    # geometry that may already have passed every other check without knowing what replaces it.
                    logger.warning(f'Not switching the TS guess of {label}: the frequencies could not be '
                                   f'attributed to a TS guess. The frequency check is left unverified.')
                    return False, False
                logger.info(f'Searching for a better TS conformer for {label}...')
                self.switch_ts(label=label)
                return False, True
            else:
                logger.info(f'TS {label} has exactly one imaginary frequency: {neg_freqs[0]}')
                self.output[label]['info'] += f'Imaginary frequency: {neg_freqs[0] if len(neg_freqs) == 1 else neg_freqs}; '
                self.output[label]['job_types']['freq'] = True
                self.output[label]['paths']['freq'] = job.local_path_to_output_file
                self.record_job_level(label=label, job_key='freq', level=freq_level_of_job(job),
                                      input_options=job_input_options(job, label))
                if len(self.species_dict[label].ts_guesses):
                    plotter.save_conformers_file(
                        project_directory=self.project_directory,
                        label=label,
                        xyzs=[tsg.opt_xyz for tsg in self.species_dict[label].ts_guesses],
                        level_of_theory=self.ts_guess_level,
                        multiplicity=self.species_dict[label].multiplicity,
                        charge=self.species_dict[label].charge,
                        is_ts=True,
                        energies=[tsg.energy for tsg in self.species_dict[label].ts_guesses],
                        ts_methods=[f'{tsg.method} '
                                    f'{tsg.method_direction if tsg.method_direction is not None else ""} '
                                    f'{tsg.method_index if tsg.method_index is not None else ""} '
                                    for tsg in self.species_dict[label].ts_guesses],
                        im_freqs=[tsg.imaginary_freqs for tsg in self.species_dict[label].ts_guesses]
                            if any(tsg.imaginary_freqs is not None for tsg in self.species_dict[label].ts_guesses) else None,
                        before_optimization=False,
                    )
                if not self.testing:
                    self.save_restart_dict()
                self.species_dict[label].ts_checks['freq'] = True
                return True, False

    def check_rxn_e0_by_spc(self, label: str):
        """
        Check the E0 (electronic energy + ZPE) of reactions related to a specific species.
        Requires SP energies for all participants and frequencies for all non-monoatomic participants.

        Args:
            label (str): A label representing a species.
        """
        for rxn in self.rxn_list:
            labels = rxn.reactants + rxn.products + [rxn.ts_label]
            if label in labels and rxn.ts_species.ts_checks['E0'] is None \
                    and all([species_is_ready_for_e0(self.output[spc_label], self.species_dict[spc_label])
                             for spc_label in set(labels) if spc_label in self.output]):
                check_ts(reaction=rxn,
                         checks=['energy'],
                         species_dict=self.species_dict,
                         project_directory=self.project_directory,
                         kinetics_adapter=self.kinetics_adapter,
                         output=self.output,
                         sp_level=self.sp_level if not self.composite_method else self.composite_method,
                         freq_scale_factor=self.freq_scale_factor,
                         verbose=True,
                         )
                if rxn.ts_species.ts_checks['E0'] is False:
                    logger.info(f'TS {rxn.ts_species.label} of reaction {rxn.label} did not pass the E0 check.\n'
                                f'Searching for a better TS conformer...\n')
                    self.switch_ts(rxn.ts_label)
                    if self.species_dict[rxn.ts_label].ts_guesses_exhausted \
                            or self.species_dict[rxn.ts_label].chosen_ts is None:
                        logger.warning(f'Could not find a valid TS conformer for {rxn.ts_label} '
                                       f'that passes the E0 check. Marking as unconverged.')
                        self.output[rxn.ts_label]['convergence'] = False
                        # Restore E0 failure flag — switch_ts resets ts_checks via populate_ts_checks().
                        # check_all_done reads this to avoid overwriting convergence back to True.
                        self.species_dict[rxn.ts_label].ts_checks['E0'] = False

    def carry_stability_verdict_across_ts_switch(self, label: str):
        """
        Reduce a species' stability verdict to what still holds once its geometry is abandoned.

        The geometry is abandoned when a TS switches to its next guess, and when a rotor scan of a TS or of any
        other species finds a lower conformer. In the second case the "next guess" below is that conformer.

        An adopted external instability is kept, and it is kept because carrying it is cheap rather
        than because it is known to transfer. Distinct saddles of one reaction do NOT always agree:
        the campaign behind this feature found one reaction whose three lowest-energy saddles are
        unstable while its only stable one is the highest, and another whose unstable saddles sit
        61 kcal/mol above its stable ones. What makes carrying it safe is that forcing an
        unrestricted reference on a guess that is in fact stable costs nothing but SCF effort: a
        stable restricted solution IS the unrestricted minimum, so E(UKS) = E(RKS) exactly there.
        What it buys is that the next guess is unrestricted from its very first optimization,
        which is the reference the discovering guess reached only by being optimized a second
        time: a carried verdict spares the next guess that second optimization and the analysis
        that would have prompted it. Every other verdict is dropped rather than carried: a
        'stable', 'unknown' or internal-instability verdict has no consumer, and leaving it would
        attribute a bill of health to a geometry that was never tested. A verdict ARC would not
        act on is dropped too, so a TS whose user declared a ``number_of_radicals`` carries
        nothing: the declaration decides its reference, and carrying a verdict that will never be
        adopted would promise the next guess a reference change that is not coming.

        DROPPING A VERDICT CLEARS ``stability_analysis_ran`` with it, so the surviving guess is
        measured in its turn. The dropped verdict describes a wavefunction that is gone, and the
        next guess comes from a different search and is a different saddle: leaving the flag set
        would have ARC publish that guess' restricted energy with no verdict of its own and
        nothing to say whether it was measured stable or never measured at all.

        The geometry-specific detail is dropped in either case. The negative-eigenvector labels
        and eigenvalues, and whether the analytic frequencies are invalidated, all describe the
        abandoned wavefunction and its Hessian, and no measurement of them exists for the new
        guess: a CARRIED verdict keeps ``stability_analysis_ran`` set, so no second analysis runs
        for the guess it is carried to and the carried verdict is never contradicted by a later
        one. Its reference is already decided, and a fresh analysis of the unrestricted reference
        the next guess runs on measures a different question than the one that was adopted. The
        guess the carried verdict was measured on is recorded alongside it, also when it is carried again.

        THE RELAXED CONSTRAINTS ARE CARRIED, unlike the rest of the detail, because they name the
        CLASS of the instability rather than its size at one geometry, and that class is what the
        reference decision reads: a relaxation of the spin constraint calls for a symmetry-broken
        determinant, which ``derived_instability_breaks_spin_symmetry`` reports and the ORCA
        adapter acts on, while a relaxation of the reality of the orbitals calls for a reference
        ARC does not write. Dropping them would leave the surviving guess carrying a verdict whose
        class is unknown, which is read as no evidence of broken-symmetry character at all.

        The per-job SCF reference records are cleared outright, and so is any mixed-reference
        warning they raised: opt, freq and sp all re-run for the new guess, so the references of
        the abandoned guess' jobs describe nothing and a warning about them would outlive its
        subject in the species' permanent output entry. The invalid-Hessian and spin-contamination
        warnings go with them, for the same reason and about the same jobs. The optimization job
        whose post-opt work an analysis was holding is released too, since ``switch_ts`` abandons
        that job along with the geometry it converged to.

        The unreachable-reference warning is cleared with them, and it is always cleared. It is
        raised only on a verdict stamped ``REFERENCE_CHANGE_AVAILABLE_KEY`` ``False``, which
        ``adopted_reference_is_unrestricted`` reads as well, so such a verdict is never one this
        method carries over: it is dropped here along with the geometry it was measured on, and
        the warning would otherwise name a reference change the surviving guess was never offered.
        The next guess is measured in its turn and raises the warning again where its own verdict
        cannot be honoured.

        THE TWO RECORDS ARE REDUCED TOGETHER. The verdict summary the run summary prints, and the
        sentence it added to the species' info, describe the abandoned geometry down to the
        stability-matrix root, so they are cleared alongside the detail this drops from the species
        object. ``delete_all_species_jobs`` resets the stability path the same switch, so leaving
        them would have ``output.yml`` report no verdict for the surviving geometry while the run
        summary printed the abandoned guess' root against it. The log the carried verdict was read
        from stays with it, so a carried decision still names the analysis that made it.

        Args:
            label (str): The species label.

        Returns:
            None
        """
        species = self.species_dict[label]
        species.scf_references = dict()
        species.stability_pending_opt_job = None
        for message in [MIXED_SCF_REFERENCE_MESSAGE, INVALID_ANALYTIC_FREQ_MESSAGE, SPIN_CONTAMINATION_MESSAGE,
                        COLLAPSED_REFERENCE_MESSAGE, UNREACHABLE_REFERENCE_MESSAGE]:
            if message in self.output[label]['warnings']:
                self.output[label]['warnings'] = ''.join(self.output[label]['warnings'].split(message))
        summary = self.output[label].get('wavefunction_stability')
        if summary:
            fragment = f'Wavefunction stability: {summary}; '
            self.output[label]['info'] = ''.join(self.output[label]['info'].split(fragment))
        self.output[label]['wavefunction_stability'] = None
        verdict = species.derived_stability_verdict
        if not isinstance(verdict, dict):
            species.stability_analysis_ran = False
            return
        if not adopted_reference_is_unrestricted(species):
            logger.info(f'Dropping the wavefunction stability verdict of {label}, which was measured on the '
                        f'geometry being abandoned and does not decide the reference of the next one. The next '
                        f'geometry is measured in its turn.')
            species.derived_stability_verdict = None
            species.stability_analysis_ran = False
            return
        species.derived_stability_verdict = {'verdict': verdict['verdict'],
                                             'restricted': verdict['restricted'],
                                             'relaxations': verdict.get('relaxations') or list(),
                                             'measured_on_ts_guess': verdict.get('measured_on_ts_guess', species.chosen_ts),
                                             'log': verdict.get('log'),
                                             }
        logger.info(f'Carrying the external instability found for {label} over to its next geometry, without the '
                    f'stability-matrix detail of the abandoned one: the next geometry runs unrestricted from '
                    f'its first job.')

    def switch_ts(self, label: str):
        """
        Try the next optimized TS guess in line if a previous TS guess was found to be wrong.
        The molecular graph is cleared unless the species has ``keep_mol``, since it holds the bonds of the abandoned
        geometry. ``spawn_post_opt_jobs()`` perceives the new one, from which the rotors are found.

        Args:
            label (str): The TS species label.
        """
        logger.info(f'Switching a TS guess for {label}...')
        self.carry_stability_verdict_across_ts_switch(label=label)
        self.determine_most_likely_ts_conformer(label=label)  # Look for a different TS guess.
        self.delete_all_species_jobs(label=label)  # Delete other currently running jobs for this TS.
        self.pipe_coordinator.cancel_stale_ts_tasks(label)
        freq_path = os.path.join(self.project_directory, 'output', 'rxns', label, 'geometry', 'freq.out')
        if os.path.isfile(freq_path):
            os.remove(freq_path)
        self.species_dict[label].populate_ts_checks()  # Restart the TS checks dict.
        self.species_dict[label].e0 = None
        self.species_dict[label].e0_atom_corrections_applied = None
        self.species_dict[label].e0_bond_corrections_applied = None
        self.species_dict[label].e0_aec_yml_sha256 = None
        self.species_dict[label].arkane_rotor_modes = None
        if self.job_types['rotors'] and self.species_dict[label].rotors_dict is not None:
            # Reset rotors so they are re-determined from the new TS geometry.
            # rotors_dict=None is a sentinel meaning "skip rotor scans"; preserve it.
            self.species_dict[label].rotors_dict = {}
            self.species_dict[label].number_of_rotors = 0
        if not self.species_dict[label].keep_mol:
            self.species_dict[label].mol, self.species_dict[label].mol_list = None, None
        if not self.species_dict[label].ts_guesses_exhausted and self.species_dict[label].chosen_ts is not None:
            logger.info(f'Optimizing species {label} again using a different TS guess: '
                        f'conformer {self.species_dict[label].chosen_ts}')
            self.output[label]['conformer_verified'] = None
            self.output[label]['conformer_verified_cause'] = ''
            if not self.composite_method:
                self.run_opt_job(label, fine=self.fine_only)
            else:
                self.run_composite_job(label)

    def check_sp_job(self,
                     label: str,
                     job: JobAdapter,
                     ):
        """
        Check that a single point job converged successfully.

        Args:
            label (str): The species label.
            job (JobAdapter): The single point job object.
        """
        sp_level = self.get_job_level(label, self.sp_level, 'sp')
        if ('mrci' in sp_level.method or 'rs2' in sp_level.method) and job.level is not None \
                and 'mrci' not in job.level.method and 'rs2' not in job.level.method \
                and not self.is_solvation_scheme_sp(label):
            self.output[label]['paths']['sp'] = job.local_path_to_output_file
            self.record_job_level(label=label, job_key='sp', level=job.level,
                                  input_options=job_input_options(job, label))
            self.run_sp_job(label)
        elif job.job_status[1]['status'] == 'done':
            self.post_sp_actions(label,
                                 sp_path=os.path.join(job.local_path_to_output_file),
                                 level=job.level,
                                 job=job,
                                 )
            if self.drop_sp_at_another_level(label):
                running = [sp_job.level for job_name, sp_job in self.job_dict[label].get('sp', dict()).items()
                           if job_name in self.running_jobs.get(label, list())]
                if get_level_name(self.get_asked_sp_level(label)) not in map(get_level_name, running):
                    self.run_sp_job(label)
            # Update restart dictionary and save the yaml restart file:
            self.save_restart_dict()
            if self.species_dict[label].number_of_atoms == 1:
                # save the geometry from the sp job for monoatomic species for which no opt/freq jobs will be spawned
                self.output[label]['paths']['geo'] = job.local_path_to_output_file
        else:
            self.troubleshoot_ess(label=label,
                                  job=job,
                                  level_of_theory=job.level,
                                  )

    def post_sp_actions(self,
                        label: str,
                        sp_path: str,
                        level: Level | None = None,
                        job: JobAdapter | None = None,
                        input_options: str | None = None,
                        ):
        """
        Perform post-sp actions.

        ``job`` is the job whose log the electronic energy is read from: the sp job, or the optimization job where
        the sp level equals the opt level and no sp job was submitted. Its SCF reference is recorded under 'sp'.
        Without a job (the composite path of ``spawn_post_opt_jobs`` or the pipe finalizer of an ``species_sp`` task)
        no SCF reference is recorded. No E0 check and no solvation-scheme sp follows a job at another level than the
        asked one.

        The level recorded under 'sp' is that of ``job``; without a job it is the recorded opt level when
        ``sp_path`` is the geometry log, and otherwise ``level``. The input options recorded under 'sp' are those
        ``job`` wrote; without a job they are the recorded opt options when ``sp_path`` is the geometry log, the
        recorded composite options when it is the composite log, and otherwise ``input_options``.

        With a solvation scheme, a scheme sp stores only its ``sp_sol`` or ``sp_no_sol`` path, and leaves the
        species' 'sp' path, level, electronic energy and T1 diagnostic unchanged.

        Args:
            label (str): The species label.
            sp_path (str): The path to 'output.out' for the single point job.
            level (Level, optional): The level of theory used for the sp job.
            job (JobAdapter, optional): The job whose log the electronic energy is read from.
            input_options (str, optional): The options the sp job wrote into its input deck, for a job-less sp
                                           whose log is neither the geometry log nor the composite log.
        """
        if self.is_solvation_scheme_sp(label):
            # A scheme-level sp only stores its path; the species keeps its main-level sp results.
            if level is not None and level.solvation_method is not None:
                self.output[label]['paths']['sp_sol'] = sp_path
            else:
                self.output[label]['paths']['sp_no_sol'] = sp_path
            return
        if job is not None:
            self.record_scf_reference(label=label, job=job, reference_key='sp')
        if job is not None:
            sp_recorded_level = job.level
            sp_input_options = job_input_options(job, label)
        elif sp_path == self.output[label]['paths'].get('geo'):
            sp_recorded_level = self.output[label].get('levels', dict()).get('opt')
            sp_input_options = self.output[label].get('input_options', dict()).get('opt')
        else:
            sp_recorded_level = level
            sp_input_options = self.output[label].get('input_options', dict()).get('composite') \
                if sp_path and sp_path == self.output[label]['paths'].get('composite') else input_options
        self.output[label]['paths']['sp'] = sp_path
        self.record_job_level(label=label, job_key='sp', level=sp_recorded_level, input_options=sp_input_options)
        if self.sp_level is not None and 'ccsd' in self.sp_level.method:
            self.species_dict[label].t1 = parser.parse_t1(self.output[label]['paths']['sp'])
        else:
            self.species_dict[label].t1 = None
        self.species_dict[label].e_elect = parser.parse_e_elect(self.output[label]['paths']['sp'])
        self.species_dict[label].sp_level = get_level_name(level) if level is not None else None
        self.check_spin_contamination(label=label, sp_path=self.output[label]['paths']['sp'])
        if level is not None and level.method_type == 'wavefunction' and self.species_dict[label].active is None:
            self.species_dict[label].active = parser.parse_active_space(
                sp_path=self.output[label]['paths']['sp'], species=self.species_dict[label])
        if self.species_dict[label].t1 is not None:
            txt = ''
            if self.species_dict[label].t1 > 0.02:
                txt += ". Looks like it should be treated using a multireference single-point energy method."
            elif self.species_dict[label].t1 > 0.015:
                txt += ". It might have multireference characteristic."
            logger.info(f'Species {label} has a T1 diagnostic parameter of {self.species_dict[label].t1}{txt}')
            self.output[label]['info'] += f'T1 = {self.species_dict[label].t1}; '

        if job is not None and self.job_types['sp'] and self.sp_level is not None \
                and self.species_dict[label].sp_level != get_level_name(self.get_asked_sp_level(label)):
            self.output[label]['job_types']['sp'] = True
            return

        has_scheme_level = getattr(self.sp_level, 'solvation_scheme_level', None) is not None
        if has_scheme_level:
            # Mark the main sp done before the E0 check: a TS switch there saves the restart file, and a restart
            # spawns the missing scheme sps only of a species whose main sp is marked done. It must also precede
            # the scheme sps: one that reuses the opt output returns within run_sp_job()
            self.output[label]['job_types']['sp'] = True

        if species_is_ready_for_e0(self.output[label], self.species_dict[label]):
            self.check_rxn_e0_by_spc(label)

        if self.report_e_elect:
            self.save_e_elect(label)

        # only while this sp is still in force: a TS switch above clears it for the next guess
        if self.output[label]['paths']['sp'] == sp_path:
            self.output[label]['job_types']['sp'] = True
            if has_scheme_level:
                # last, since run_job() saves the restart file, and the E0 check is not repeated after a restart
                self.spawn_solvation_scheme_sps(label)

    def spawn_solvation_scheme_sps(self, label: str):
        """
        Spawn the two solvation-scheme sps of a species whose main sp is done: at the scheme level, with and
        without solvation. A scheme sp that is done or running, as may be the case after a restart, is not spawned.

        Args:
            label (str): The species label.
        """
        scheme_level = self.sp_level.solvation_scheme_level
        solvated_scheme_level = scheme_level.copy()
        solvated_scheme_level.solvation_method = self.sp_level.solvation_method
        solvated_scheme_level.solvent = self.sp_level.solvent
        running = [job.level.solvation_method for job_name, job in self.job_dict[label].get('sp', dict()).items()
                   if job_name in self.running_jobs.get(label, list())]
        for path_key, level in [('sp_sol', solvated_scheme_level), ('sp_no_sol', scheme_level)]:
            if not self.output[label]['paths'].get(path_key) and level.solvation_method not in running:
                self.run_sp_job(label=label, level=level)

    def is_solvation_scheme_sp(self, label: str) -> bool:
        """
        Whether an sp job that returned for a species is one of its two solvation-scheme sps.

        With ``sp_level.solvation_scheme_level`` set, the main sp spawns two more sps at the scheme
        level, one with and one without solvation. The main sp is the one that returns before
        ``output[label]['job_types']['sp']`` is set, which ``post_sp_actions`` does before it spawns
        the scheme sps.

        Args:
            label (str): The species label.

        Returns:
            bool: Whether the sp is a solvation-scheme sp.
        """
        return getattr(self.sp_level, 'solvation_scheme_level', None) is not None \
            and bool(self.output[label]['job_types']['sp'])

    def spawn_post_irc_jobs(self,
                            label: str,
                            job: JobAdapter,
                            ):
        """
        Spawn the jobs that follow an IRC job, or record it as a failed IRC.

        The last geometry of the IRC output becomes a new IRC species, which is then optimized. If the ESS status
        is not ``done``, the last converged IRC point is used instead, and a warning is logged.
        Only an IRC job ``irc_ended_usably()`` accepts spawns: its server status is ``done``, and its ESS status
        is ``done`` or its converged path got far enough from the TS (see ``irc_path_got_far_enough()``).
        Any other job, e.g., one the server errored, or one that stopped near the TS on whatever ESS error,
        is recorded as a failed IRC (see ``record_failed_irc()``), with how far its path got, and nothing
        is spawned. The path of an ORCA job that did not end normally is used only if ORCA stopped it at its
        iteration limit. The second ORCA IRC job of a TS is also recorded as a failed IRC if its path leaves
        the TS on the same side as that of the first (see ``irc_paths_leave_ts_on_the_same_side()``).
        So is an output that holds no complete geometry, or one whose parsing raises ``IndexError`` or ``ValueError``.

        Args:
            label (str): The species label.
            job (JobAdapter): The IRC job object.
        """
        job_status = job.job_status if isinstance(job.job_status, list) else list()
        ess_status = job_status[1] if len(job_status) > 1 and isinstance(job_status[1], dict) else dict()
        server_status = job_status[0] if job_status else None
        ended_normally = ess_status.get('status') == 'done'
        ts_xyz = getattr(job, 'xyz', None) or self.species_dict[label].get_xyz(generate=False)
        is_orca = getattr(job, 'job_adapter', None) == 'orca'
        unfinished_orca_path = is_orca and not ended_normally \
            and 'MaxIter' not in (ess_status.get('keywords') or list())
        judge_path = server_status == 'done' and not ended_normally and not unfinished_orca_path
        try:
            irc_points = parser.parse_irc_path(log_file_path=job.local_path_to_output_file) if judge_path else None
            ts_energy = parser.parse_irc_ts_energy(log_file_path=job.local_path_to_output_file) \
                if judge_path else None
            usable = irc_ended_usably(server_status=server_status, ess_status=ess_status,
                                      ts_xyz=ts_xyz, irc_points=irc_points, ts_energy=ts_energy)
            xyz = get_irc_endpoint_start_xyz(job.local_path_to_output_file, ended_normally=ended_normally) \
                if usable else None
            previous_logs = self.output[label]['paths']['irc']
            same_side = usable and is_orca and len(previous_logs) == 1 and os.path.isfile(previous_logs[0]) \
                and irc_paths_leave_ts_on_the_same_side(previous_logs[0], job.local_path_to_output_file)
        except (IndexError, ValueError) as e:
            self.record_failed_irc(label=label, job=job, ess_status=ess_status,
                                   parse_error=f'{type(e).__name__}: {e}')
            return
        n_points = len(irc_points or list())
        progress = describe_irc_path_progress(
            get_irc_path_progress(irc_points=irc_points, ts_energy=ts_energy, ts_xyz=ts_xyz))
        if not usable:
            path_note = None
            if unfinished_orca_path:
                path_note = 'ORCA did not finish the IRC path'
            elif judge_path:
                path_note = f'its {n_points} converged IRC point{"s" if n_points != 1 else ""} {progress}, ' \
                            f'too near the TS for an endpoint' if n_points else 'no IRC point converged'
            self.record_failed_irc(label=label, job=job, ess_status=ess_status, server_status=server_status,
                                   path_note=path_note)
            return
        if same_side:
            self.record_failed_irc(label=label, job=job, ess_status=ess_status,
                                   path_note='its path leaves the TS on the same side as that of the other '
                                             'IRC job')
            return
        if not ended_normally:
            logger.warning(f'IRC job {job.job_name} of {label} did not end normally (ESS keywords: '
                           f'{", ".join(ess_status.get("keywords") or list()) or "none"}) after {n_points} '
                           f'converged points, which {progress}. Its endpoint is its last converged point.')
        if xyz is None:
            self.record_failed_irc(label=label, job=job, ess_status=ess_status)
            return
        self.output[label]['paths']['irc'].append(job.local_path_to_output_file)
        irc_direction = getattr(job, 'irc_direction', None)
        append_irc_log_entry(self.output[label]['paths'], 'irc_directions', irc_direction)
        self.record_irc_level(label=label, level=job.level, input_options=job_input_options(job, label))
        index = 1
        if len(self.output[label]['paths']['irc']) == 2:
            index = 2
            self.output[label]['job_types']['irc'] = True
            plotter.save_irc_traj_animation(irc_f_path=self.output[label]['paths']['irc'][0],
                                            irc_r_path=self.output[label]['paths']['irc'][1],
                                            out_path=os.path.join(self.project_directory, 'output',
                                                                  'rxns', label, 'irc_traj.gjf'))
        irc_label = self.add_label_to_unique_species_labels(label=f'IRC_{label}_{index}')
        irc_spc = ARCSpecies(label=irc_label,
                             xyz=xyz,
                             irc_label=label,
                             compute_thermo=False,
                             multiplicity=job.species[0].multiplicity,
                             charge=job.species[0].charge,
                             )
        if self.species_dict[label].irc_label is None:
            self.species_dict[label].irc_label = irc_spc.label
        else:
            self.species_dict[label].irc_label += f' {irc_spc.label}'
        self.species_list.append(irc_spc)
        self.species_dict[irc_spc.label] = irc_spc
        self.initialize_output_dict(label=irc_spc.label)
        self.output[irc_spc.label]['irc_direction'] = irc_direction if irc_direction in ('forward', 'reverse') else None
        self.run_job(label=irc_spc.label,
                     xyz=self.species_dict[irc_spc.label].get_xyz(),
                     level_of_theory=self.opt_level if not self.composite_method else self.freq_level,
                     job_type='opt',
                     fine=False,
                     )

    def end_irc_job(self,
                    label: str,
                    job: JobAdapter,
                    ) -> None:
        """
        End an IRC job, then spawn the jobs that follow it or record it as a failed IRC.

        A job that ``end_job()`` ended is passed to ``spawn_post_irc_jobs()``, and so is a job the server reports
        as ``errored``, for which ``end_job()`` does not return ``True``. A job ``end_job()`` reran is left alone,
        whatever its server status: ``end_job()`` reran it if it added a new job of the TS to ``running_jobs``.

        Args:
            label (str): The TS species label.
            job (JobAdapter): The IRC job object.
        """
        jobs_before = set(self.running_jobs.get(label, list()))
        successful_server_termination = self.end_job(job=job, label=label, job_name=job.job_name)
        if set(self.running_jobs.get(label, list())) - jobs_before:
            return
        if successful_server_termination or job.job_status[0] == 'errored':
            self.spawn_post_irc_jobs(label=label, job=job)

    def record_failed_irc(self,
                          label: str,
                          job: JobAdapter | None,
                          ess_status: dict,
                          parse_error: str | None = None,
                          server_status: str | None = None,
                          path_note: str | None = None,
                          irc_direction: str | None = None,
                          ) -> None:
        """
        Record an IRC job that gave no usable endpoint as a failed IRC of its TS.

        Nothing is spawned and no IRC path is stored, so the IRC check of the TS is never performed
        and its verdict stays ``None`` (not verified). The cause goes to the TS's ``errors`` output entry
        and to its ``ts_checks['warnings']``, which output.yml publishes. The job's files are left on disk.

        Args:
            label (str): The TS species label.
            job (JobAdapter | None): The failed IRC job object, ``None`` if the job could not be created.
            ess_status (dict): The ESS status of the job, with optional ``error`` and ``keywords`` entries.
            parse_error (str, optional): The error the geometry parser raised, if it raised one.
            server_status (str, optional): The server status of the job.
            path_note (str, optional): How far the converged IRC points got from the TS.
            irc_direction (str, optional): The direction of an IRC job that could not be created.
        """
        error = ess_status.get('error')
        if server_status not in (None, 'done'):
            error = error or f'server status: {server_status}'
        reason = error or path_note or 'no geometry could be parsed from its output'
        if ess_status.get('keywords'):
            reason += f' (keywords: {", ".join(ess_status["keywords"])})'
        if path_note and error:
            reason += f'; {path_note}'
        if parse_error:
            reason += f'; parsing raised {parse_error}'
        if job is None:
            job_description = f'The {irc_direction} IRC job'
            outcome = 'was not created'
        else:
            direction = getattr(job, 'irc_direction', None)
            job_description = f'IRC job {job.job_name} ({direction})' if direction else f'IRC job {job.job_name}'
            outcome = f'gave no usable endpoint in {job.local_path_to_output_file}'
        logger.error(f'{job_description} of TS {label} {outcome}: {reason}. The IRC of {label} is not verified; '
                     f'continuing with the other jobs.')
        self.output[label]['errors'] += f'Error: {job_description} failed: {reason}; '
        ts_species = self.species_dict[label]
        if isinstance(ts_species.ts_checks, dict):
            ts_species.ts_checks.setdefault('warnings', '')
            record_ts_check_warning(ts_species, f'{IRC_JOB_FAILED_WARNING}{job_description} failed: {reason}; ')
        self.save_restart_dict()

    def add_label_to_unique_species_labels(self, label: str) -> str:
        """
        Adds a label to self.unique_species_labels.
        Modifies the label if it is not unique.

        Args:
            label (str): A species label.

        Returns:
            str: The modified species label
        """
        unique_label, i = label, 0
        while unique_label in self.unique_species_labels:
            unique_label = f'{label}_{i}'
            i += 1
        self.unique_species_labels.append(unique_label)
        return unique_label

    def check_irc_species(self, label: str):
        """
        Check that the optimized geometry of the two species created from a TS IRC runs makes sense.
        A TS for which the IRC check positively failed is rejected, and a different TS guess is sought.

        Args:
            label (str): The label of one of the optimized IRC-resulting species.
        """
        ts_label = self.species_dict[label].irc_label
        if len(self.output[ts_label]['paths']['irc']) == 2:
            irc_species_labels = self.species_dict[ts_label].irc_label.split()
            if all(self.output[irc_label]['paths']['geo'] for irc_label in irc_species_labels):
                rxn = self.rxn_dict.get(self.species_dict[ts_label].rxn_index, None)
                check_irc_species_and_rxn(xyz_1=self.output[irc_species_labels[0]]['paths']['geo'],
                                          xyz_2=self.output[irc_species_labels[1]]['paths']['geo'],
                                          rxn=rxn,
                                          endpoint_labels=tuple(irc_species_labels[:2]),
                                          irc_log_paths=list(self.output[ts_label]['paths']['irc']),
                                          endpoint_log_paths=[self.output[irc_label]['paths']['geo']
                                                              for irc_label in irc_species_labels[:2]],
                                          )
                self.process_irc_verdict(ts_label=ts_label, rxn=rxn)

    def process_irc_verdict(self,
                            ts_label: str,
                            rxn: ARCReaction | None,
                            ):
        """
        Act on the verdict of the IRC check of a TS species.

        The verdict is three-valued: ``True`` means the optimized IRC endpoints correspond to the
        requested wells, ``False`` means they positively do not, and ``None`` means the check was not
        performed or its result could not be determined (e.g., IRC jobs were not requested).
        Only a ``False`` verdict rejects the TS, in which case a different TS guess is sought.
        Once every guess was tried, the TS is marked unconverged and the verdict is restored.

        Args:
            ts_label (str): The label of the TS species the IRC check was performed for.
            rxn (ARCReaction, optional): The reaction the TS species belongs to.
        """
        ts_species = self.species_dict.get(ts_label, None)
        ts_checks = getattr(ts_species, 'ts_checks', None)
        verdict = ts_checks.get('IRC', None) if isinstance(ts_checks, dict) else None
        rxn_label = getattr(rxn, 'label', None) or 'unknown reaction'
        if verdict is True:
            logger.info(f'The optimized IRC endpoints of TS {ts_label} correspond to the reactants and products '
                        f'of reaction {rxn_label}.')
            return
        if verdict is not False:
            logger.debug(f'The IRC check for TS {ts_label} of reaction {rxn_label} was not performed, '
                         f'or its result could not be determined.')
            return
        logger.error(f'The optimized IRC endpoints of TS {ts_label} do NOT correspond to the reactants and '
                     f'products of reaction {rxn_label}. This TS does not connect the requested wells, '
                     f'therefore any rate coefficient computed from it does not describe this reaction.\n'
                     f'Status is:\n{ts_checks}\n'
                     f'Searching for a better TS conformer...')
        self.switch_ts(ts_label)
        if ts_species.ts_guesses_exhausted or ts_species.chosen_ts is None:
            logger.error(f'Could not find a TS conformer for {ts_label} of reaction {rxn_label} '
                         f'that passes the IRC check. Marking as unconverged.')
            self.output[ts_label]['convergence'] = False
            ts_species.ts_checks['IRC'] = False

    def check_scan_job(self,
                       label: str,
                       job: JobAdapter):
        """
        Check that a rotor scan job converged successfully. Also checks (QA) whether the scan is relatively "smooth",
        and whether the optimized geometry indeed represents the minimum energy conformer.
        Recommends whether to use this rotor using the 'successful_rotors' and 'unsuccessful_rotors' attributes.

        Args:
            label (str): The species label.
            job (JobAdapter): The rotor scan job object.
        """
        rotor = self.species_dict[label].rotors_dict.get(job.rotor_index)
        if rotor is not None and is_reactive_ring_rejection(rotor):
            logger.info(f"Not using the scan of rotor {rotor.get('pivots')} of {label}: "
                        f"its torsion lies in the reactive ring of the TS.")
            return
        # An 'Internal coordinate error' cannot be handled by troubleshooting, so we don't even try.
        # It is usually related to bond or angle changes which mess up the internal coordinates during the scan.
        invalidate, actions, energies, angles = False, list(), list(), list()
        invalidation_reason, message, conformer_changed = '', '', False
        if job.job_status[1]['status'] != 'done':
            if job.job_status[1]['error'] == 'Internal coordinate error':
                invalidate = True
                invalidation_reason = 'Internal coordinate error; '
            else:
                self.troubleshoot_ess(label=label,
                                      job=job,
                                      level_of_theory=job.level)
                return None

        if job.rotor_index not in self.species_dict[label].rotors_dict.keys():
            raise SchedulerError(f'Could not match rotor {job.rotor_index} of species {label} '
                                 f'with pivots {self.species_dict[label].rotors_dict[job.rotor_index]["pivots"]} '
                                 f'to any of the existing rotors in the species.\n'
                                 f'The rotors dict of {label} is:\n{pprint.pformat(self.species_dict[label].rotors_dict)}')

        if self.species_dict[label].rotors_dict[job.rotor_index]['dimensions'] == 1:
            # This is a 1D scan.
            # Read energy profile (in kJ/mol), it may be used in the troubleshooting.
            energies, angles = parser.parse_1d_scan_energies_from_specific_angle(
                log_file_path=job.local_path_to_output_file,
                initial_angle=calculate_dihedral_angle(
                    coords=self.species_dict[label].get_xyz(),
                    torsion=self.species_dict[label].rotors_dict[job.rotor_index]['torsion']))
            self.species_dict[label].rotors_dict[job.rotor_index]['original_dihedrals'] = \
                [calculate_dihedral_angle(coords=job.xyz, torsion=job.torsions[0], index=0, units='degs')]
            if energies is None:
                invalidate = True
                invalidation_reason = 'Could not read energies'
                message = f'Energies from rotor scan of {label} of pivots ' \
                          f'{self.species_dict[label].rotors_dict[job.rotor_index]["pivots"]} could not ' \
                          f'be read. Invalidating rotor.'
                logger.error(message)
            elif len(energies) > 5:
                trajectory = parser.parse_1d_scan_coords(log_file_path=job.local_path_to_output_file) \
                    if self.species_dict[label].is_ts else None
                invalidate, invalidation_reason, message, actions = scan_quality_check(
                    label=label,
                    pivots=self.species_dict[label].rotors_dict[job.rotor_index]['pivots'],
                    energies=energies,
                    used_methods=self.species_dict[label].rotors_dict[job.rotor_index]['trsh_methods'],
                    log_file=job.local_path_to_output_file,
                    species=self.species_dict[label],
                    preserve_params=self.species_dict[label].preserve_param_in_scan,
                    trajectory=trajectory,
                    original_xyz=self.species_dict[label].final_xyz,
                )

                if 'change conformer' in actions:
                    actions['energy_gap'] = float(energies[0] - np.min(energies))
                if len(list(actions.keys())) \
                        and 'pivTS' not in self.species_dict[label].rotors_dict[job.rotor_index]['invalidation_reason'] \
                        and self.trsh_ess_jobs and self.trsh_rotors:
                    # The rotor scan is problematic (and does not block a TS reaction zone), troubleshooting is required.
                    logger.info(f'Trying to troubleshoot rotor '
                                f'{self.species_dict[label].rotors_dict[job.rotor_index]["pivots"]} '
                                f'of species {label} ...')
                    # Try to troubleshoot the rotor. sometimes, troubleshooting cannot yield solutions
                    # actions from scan_quality_check() is not the actual actions applied,
                    # they will be post-processed by trsh_scan_job. If troubleshooting fails,
                    # The actual actions will be an empty list, indicating invalid rotor.
                    trsh_success, actions = self.troubleshoot_scan_job(job=job, methods=actions)
                    if not trsh_success:
                        # Detailed reasons are logged in the troubleshoot_scan_job().
                        invalidation_reason += ' But unable to propose troubleshooting methods.'
                    else:
                        conformer_changed = 'change conformer' in actions
                        if not conformer_changed:
                            self.species_dict[label].rotors_dict[job.rotor_index]['trsh_methods'].append(actions)
                elif 'change conformer' in actions \
                        and 'pivTS' not in self.species_dict[label].rotors_dict[job.rotor_index]['invalidation_reason']:
                    self.flag_unresolved_lower_conformer(label=label, rotor_index=job.rotor_index,
                                                         energy_gap=actions['energy_gap'],
                                                         reason='rotor troubleshooting was not applied')

            if invalidate:
                self.species_dict[label].rotors_dict[job.rotor_index]['success'] = False
                if not conformer_changed:
                    self.species_dict[label].rotors_dict[job.rotor_index]['invalidation_reason'] = invalidation_reason
            else:
                self.species_dict[label].rotors_dict[job.rotor_index]['success'] = True
                self.species_dict[label].rotors_dict[job.rotor_index]['symmetry'] = determine_rotor_symmetry(
                    label=label,
                    pivots=self.species_dict[label].rotors_dict[job.rotor_index]['pivots'],
                    rotor_path=job.local_path_to_output_file,
                    species=self.species_dict[label])[0]
                logger.info(
                    f'Rotor scan {self.species_dict[label].rotors_dict[job.rotor_index]["scan"]} between pivots '
                    f'{self.species_dict[label].rotors_dict[job.rotor_index]["pivots"]} for {label} '
                    f'has symmetry {self.species_dict[label].rotors_dict[job.rotor_index]["symmetry"]}')
        else:
            # This is an ND scan, pass for now as it is currently not used for computing Q.
            pass

        if invalidate:
            self.species_dict[label].rotors_dict[job.rotor_index]['success'] = None if len(actions) else False

        # Save the path and invalidation reason for debugging and tracking the file.
        # If ``success`` is None, it means that the job is being troubleshooted.
        if not conformer_changed:
            self.species_dict[label].rotors_dict[job.rotor_index]['scan_path'] = job.local_path_to_output_file
            self.species_dict[label].rotors_dict[job.rotor_index]['scan_software'] = job.job_adapter
            self.species_dict[label].rotors_dict[job.rotor_index]['invalidation_reason'] += invalidation_reason

        # If energies were obtained, draw the scan curve.
        if energies is not None and len(energies) and angles is not None and len(angles):
            folder_name = 'rxns' if job.is_ts else 'Species'
            rotor_path = os.path.join(self.project_directory, 'output', folder_name, job.species_label, 'rotors')
            plotter.plot_1d_rotor_scan(angles=angles,
                                       energies=energies,
                                       path=rotor_path,
                                       scan=torsions_to_scans(job.torsions[0]),
                                       comment=message,
                                       label=label,
                                       original_dihedral=self.species_dict[label].rotors_dict[job.rotor_index][
                                           'original_dihedrals'],
                                       )

        self.save_restart_dict()

    def check_directed_scan(self, label, pivots, scan, energies):
        """
        Checks (QA) whether the directed scan is relatively "smooth",
        and whether the optimized geometry indeed represents the minimum energy conformer.
        Recommends whether or not to use this rotor using the 'successful_rotors' and 'unsuccessful_rotors' attributes.
        This method differs from check_directed_scan_job(), since here we consider the entire scan.

        Args:
            label (str): The species label.
            pivots (list[list[int]]): The rotor pivots.
            scan (list[int]): The four atoms defining the dihedral.
            energies (list[float]): The rotor scan energies in kJ/mol.

        Todo:
            - Not used!!
            - adjust to ND, merge with check_directed_scan_job (this one isn't being called)
        """
        # If the job has not converged, troubleshoot
        invalidate, invalidation_reason, message, actions = scan_quality_check(label=label,
                                                                               pivots=pivots,
                                                                               energies=energies)
        if actions:
            # the rotor scan is problematic, troubleshooting is required
            if 'change conformer' in actions:
                # a lower conformation was found
                deg_increment = actions[1]
                self.species_dict[label].set_dihedral(scan=scan, index=1, deg_increment=deg_increment)
                if self.species_dict[label].is_ts:
                    is_isomorphic = True
                else:
                    is_isomorphic = self.species_dict[label].check_xyz_isomorphism(
                        allow_nonisomorphic_2d=self.allow_nonisomorphic_2d,
                        xyz=self.species_dict[label].initial_xyz)
                if is_isomorphic:
                    self.delete_all_species_jobs(label)
                    # Remove all completed rotor calculation information
                    for rotor_dict in self.species_dict[label].rotors_dict.values():
                        # don't initialize all parameters, e.g., `times_dihedral_set` needs to remain as is
                        rotor_dict['scan_path'] = ''
                        rotor_dict['invalidation_reason'] = ''
                        rotor_dict['success'] = None
                        rotor_dict.pop('symmetry', None)
                    # re-run opt (or composite) on the new initial_xyz with the desired dihedral
                    if not self.composite_method:
                        self.run_opt_job(label, fine=self.fine_only)
                    else:
                        self.run_composite_job(label)
                else:
                    # The conformer is wrong, and changing the dihedral resulted in a non-isomorphic species.
                    self.output[label]['errors'] += f'A lower conformer was found for {label} via a torsion mode, ' \
                                                    f'but it is not isomorphic with the 2D graph representation ' \
                                                    f'{self.species_dict[label].mol.copy(deep=True).to_smiles()}. ' \
                                                    f'Not calculating this species.'
                    self.output[label]['conformers'] += 'Unconverged'
                    self.output[label]['convergence'] = False
            else:
                logger.error(f'Directed scan for species {label} for pivots {pivots} failed with: '
                             f'{invalidation_reason}. Currently rotor troubleshooting methods do not apply for '
                             f'directed scans. Not troubleshooting rotor.')
                for rotor_dict in self.species_dict[label].rotors_dict.values():
                    if rotor_dict['pivots'] == pivots:
                        rotor_dict['scan_path'] = ''
                        rotor_dict['invalidation_reason'] = invalidation_reason
                        rotor_dict['success'] = False

        else:
            # the rotor scan is good, calculate the symmetry number
            for rotor_dict in self.species_dict[label].rotors_dict.values():
                if rotor_dict['pivots'] == pivots:
                    if not invalidate:
                        rotor_dict['success'] = True
                        rotor_dict['symmetry'] = determine_rotor_symmetry(label=label,
                                                                          pivots=rotor_dict['pivots'],
                                                                          energies=energies,
                                                                          species=self.species_dict[label])[0]
                        logger.info(f'Rotor scan {scan} between pivots {pivots} for {label} has symmetry '
                                    f'{rotor_dict["symmetry"]}')
                    else:
                        rotor_dict['success'] = False

        # Save the restart dictionary
        self.save_restart_dict()

    def check_directed_scan_job(self, label: str, job: JobAdapter):
        """
        Check that a directed scan job for a specific dihedral angle converged successfully, otherwise troubleshoot.

        Args:
            label (str): The species label.
            job (JobAdapter): The rotor scan job object.
        """
        if job.job_status[1]['status'] == 'done':
            xyz = parser.parse_geometry(log_file_path=job.local_path_to_output_file)
            if self.species_dict[label].is_ts:
                is_isomorphic = True
            else:
                is_isomorphic = self.species_dict[label].check_xyz_isomorphism(xyz=xyz, verbose=False)
            for rotor_dict in self.species_dict[label].rotors_dict.values():
                if rotor_dict['pivots'] == job.pivots:
                    key = tuple(f'{dihedral:.2f}' for dihedral in job.dihedrals)
                    rotor_dict['directed_scan'][key] = {'energy': parser.parse_e_elect(
                        log_file_path=job.local_path_to_output_file),
                        'xyz': xyz,
                        'is_isomorphic': is_isomorphic,
                        'trsh': job.ess_trsh_methods,
                    }
        else:
            self.troubleshoot_ess(label=label,
                                  job=job,
                                  level_of_theory=self.scan_level)

    def check_all_done(self, label: str):
        """
        Check that we have all required data for the species/TS.

        Args:
            label (str): The species label.
        """
        if self.stranded_jobs.get(label):
            logger.info(f'Not judging the convergence of {label}: its jobs {self.stranded_jobs[label]} were left on an '
                        f'unreadable queue, and a restart picks them up.')
            self.save_restart_dict()
            return
        if self.deferred_jobs.get(label):
            logger.debug(f'Not judging the convergence of {label}: its jobs {self.deferred_jobs[label]} wait for an '
                         f'unreadable queue to answer before they are submitted.')
            return
        all_converged = True
        if label in self.output and label in self.species_dict:
            self.set_conformer_verified(label)
        if label in self.output and not self.output[label]['convergence']:
            # A TS that failed the E0 or the IRC check should stay unconverged even if all jobs succeeded.
            if self.species_dict[label].is_ts \
                    and any(getattr(self.species_dict[label], 'ts_checks', {}).get(check) is False
                            for check in ['E0', 'IRC']) \
                    and (self.species_dict[label].ts_guesses_exhausted
                         or self.species_dict[label].chosen_ts is None):
                all_converged = False
            else:
                for job_type, spawn_job_type in self.job_types.items():
                    if job_type == 'stability':
                        continue
                    if spawn_job_type and not self.output[label]['job_types'][job_type] \
                            and not ((self.species_dict[label].is_ts and job_type in ['scan', 'conf_opt'])
                                     or (self.species_dict[label].number_of_atoms == 1
                                         and job_type in ['conf_opt', 'opt', 'fine', 'freq', 'rotors', 'bde'])
                                     or job_type == 'bde' and self.species_dict[label].bdes is None
                                     or job_type == 'conf_opt'
                                     or job_type == 'irc'
                                     or job_type == 'tsg'):
                        logger.debug(f'Species {label} did not converge.')
                        all_converged = False
                        break
        if label in self.output and all_converged:
            self.output[label]['convergence'] = True
            if self.species_dict[label].is_ts:
                self.species_dict[label].make_ts_report()
                logger.info(self.species_dict[label].ts_report + '\n')
            zero_delta = datetime.timedelta(0)
            conf_time = extremum_list([job.run_time for job in self.job_dict[label]['conf_opt'].values()],
                                      return_min=False) \
                if 'conf_opt' in self.job_dict[label].keys() else zero_delta
            conf_time = conf_time + extremum_list([job.run_time for job in self.job_dict[label]['conf_sp'].values()],
                                      return_min=False) \
                if 'conf_sp' in self.job_dict[label].keys() else zero_delta
            tsg_time = extremum_list([job.run_time for job in self.job_dict[label]['tsg'].values()], return_min=False) \
                if 'tsg' in self.job_dict[label].keys() else zero_delta
            opt_time = sum_time_delta([job.run_time for job in self.job_dict[label]['opt'].values()]) \
                if 'opt' in self.job_dict[label].keys() else zero_delta
            comp_time = sum_time_delta([job.run_time for job in self.job_dict[label]['composite'].values()]) \
                if 'composite' in self.job_dict[label].keys() else zero_delta
            other_time = extremum_list([sum_time_delta([job.run_time for job in job_dictionary.values()])
                                        for job_type, job_dictionary in self.job_dict[label].items()
                                        if job_type not in ['conf_opt', 'conf_sp', 'opt', 'composite']], return_min=False) \
                if any([job_type not in ['conf_opt', 'conf_sp', 'opt', 'composite']
                        for job_type in self.job_dict[label].keys()]) else zero_delta
            self.species_dict[label].run_time = self.species_dict[label].run_time \
                                                or (conf_time or zero_delta) + \
                                                (tsg_time or zero_delta) + \
                                                (opt_time or zero_delta) + \
                                                (comp_time or zero_delta) + \
                                                (other_time or zero_delta)
            logger.info(f'\nAll jobs for species {label} successfully converged. '
                        f'Run time: {self.species_dict[label].run_time}')
            # Todo: any TS which did not converged (any rxn not calculated) should be reported here with full status: Was the family identified? Were TS guesses found? IF so, what's wrong?
        elif label in self.species_dict and (not self.species_dict[label].is_ts or self.species_dict[label].ts_guesses_exhausted) and not label.startswith('IRC_'):
            job_type_status = {key: val for key, val in self.output[label]['job_types'].items()
                               if key in self.job_types and self.job_types[key]
                               and (key != 'irc' or self.species_dict[label].is_ts)}
            logger.error(f'Species {label} did not converge. Job type status is: {job_type_status}')
        # Update restart dictionary and save the yaml restart file:
        self.save_restart_dict()

    def get_server_job_ids(self, specific_server: str | None = None):
        """
        Check job status on a specific server or on all active servers, get a list of relevant running job IDs.

        A server whose queue cannot be read reports the queue jobs ARC tracks there as still running, and it is not
        queried again for ``QUEUE_QUERY_COOLDOWN`` seconds after the failed query round ends. The outage is timed from
        the start of its first failed round, and warned about at most every ``QUEUE_OUTAGE_WARNING_INTERVAL`` seconds. A
        server past the outage limit is not queried at all (see ``strand_unreadable_queue_jobs()``).

        A check of all servers skips a server where ARC tracks no queue job, except the local server while a pipe run is
        active. A check of a specific server (the job limit check before a submission) queries it anyway. A check of all
        servers also lists as running each job whose own status query failed less than ``QUEUE_QUERY_COOLDOWN`` seconds
        ago (see ``record_job_query_failure()``).

        A missing queue command (exit status 127) on a server whose queue has not answered once in this run stops ARC at
        once. Once a server has answered, a later 127 is an outage like any other failure. On the local machine a 127
        reads as an empty queue only while ARC tracks no queue job there and the local server sets no
        ``max_simultaneous_jobs``; such a reading does not count as an answer, while a real answer in that mode does.

        Args:
            specific_server (str, optional): The server to check. If ``None``, check all active servers.

        Raises:
            SettingsError: If the queue command is missing on a server whose queue has not answered in this run.
        """
        self.server_job_ids = list()
        for server in self.servers:
            if specific_server is not None and server != specific_server or server in self.unreadable_queue_servers:
                continue
            if specific_server is None and not tracked_queue_job_ids(self.job_dict, self.running_jobs, server) \
                    and not (server == 'local' and self.active_pipes):
                continue
            failure, now = self.queue_query_failures.get(server), self.queue_clock()
            if failure is not None and now - failure['last_attempt'] < QUEUE_QUERY_COOLDOWN:
                logger.debug(f'The queue on {server} failed to answer recently, keeping its tracked jobs running.')
                self.server_job_ids.extend(tracked_queue_job_ids(self.job_dict, self.running_jobs, server))
                continue
            exempt_127 = list()
            missing_command_reads_empty = server == 'local' \
                and not tracked_queue_job_ids(self.job_dict, self.running_jobs, server) \
                and 'max_simultaneous_jobs' not in servers_dict.get(server, dict())
            try:
                if server != 'local':
                    with queue_query_connection(server), borrow_ssh_client(server) as ssh:
                        server_job_ids = ssh.check_running_jobs_ids()
                else:
                    server_job_ids = check_running_jobs_ids(missing_command_reads_empty=missing_command_reads_empty,
                                                            on_missing_command=lambda: exempt_127.append(server))
            except QueueQueryError as e:
                if e.exit_status == MISSING_COMMAND_EXIT_STATUS and server not in self.answered_queue_servers:
                    cluster_soft = servers_dict.get(server, dict()).get('cluster_soft')
                    raise SettingsError(f'The queue status command of server {server} was not found (exit status '
                                        f'{MISSING_COMMAND_EXIT_STATUS}): {e.output}\nCheck '
                                        f'check_status_command[{cluster_soft!r}] in your settings: '
                                        f'{settings["check_status_command"].get(cluster_soft)}')
                failure, ended = failure or outage_record(now), self.queue_clock()
                failure.update(last_attempt=ended, output=e.output, exit_status=e.exit_status)
                self.queue_query_failures[server] = failure
                tracked = tracked_queue_job_ids(self.job_dict, self.running_jobs, server)
                elapsed, left = ended - failure['since'], max(self.queue_outage_limit - (ended - failure['since']), 0)
                message = (f'Could not read the job queue on {server} for {format_outage_duration(elapsed)} '
                           f'(exit status {e.exit_status}: {e.output}). ARC keeps the {len(tracked)} jobs it tracks '
                           f'there as running (and puts off new submissions there if max_simultaneous_jobs is set); '
                           f'it stops polling {server} in '
                           f'{format_outage_duration(left)} (queue_outage_limit_hrs).')
                if failure['last_warning'] is None or ended - failure['last_warning'] >= QUEUE_OUTAGE_WARNING_INTERVAL:
                    logger.warning(message)
                    failure['last_warning'] = ended
                else:
                    logger.debug(message)
                self.server_job_ids.extend(tracked)
                continue
            self.queue_query_failures.pop(server, None)
            if not exempt_127:
                self.answered_queue_servers.add(server)
            self.clear_job_query_failures_seen_running(server, server_job_ids)
            self.server_job_ids.extend(server_job_ids)
        if specific_server is None:
            self.server_job_ids.extend(self.job_ids_in_query_cooldown())

    def job_ids_in_query_cooldown(self) -> list:
        """
        Get the IDs of the tracked queue jobs whose own status query failed less than ``QUEUE_QUERY_COOLDOWN`` seconds
        ago.

        The per-job outage record of a server (``job_query_failures``) holds the IDs of the jobs whose status query
        failed there and, per job, the time of its last failed query. While that time is within the cooldown, the
        job is not queried again. A server past the outage limit is left out, and so is a job ARC no longer tracks. An
        ID that a tracked queue job on another server also holds is left out too, and that job is queried as usual.

        Returns:
            list: The job IDs, as the job objects hold them.
        """
        now = self.queue_clock()
        tracked = {server: tracked_queue_job_ids(self.job_dict, self.running_jobs, server)
                   for server in set(self.servers) | set(self.job_query_failures)}
        job_ids = list()
        for server, failure in self.job_query_failures.items():
            if server in self.unreadable_queue_servers:
                continue
            attempts = failure.get('job_last_attempts', dict())
            elsewhere = {str(job_id) for other, ids in tracked.items() if other != server for job_id in ids}
            job_ids.extend(job_id for job_id in tracked.get(server, list())
                           if str(job_id) in failure.get('job_ids', set()) and str(job_id) not in elsewhere
                           and now - attempts.get(str(job_id), failure['last_attempt']) < QUEUE_QUERY_COOLDOWN)
        return job_ids

    def strand_unreadable_queue_jobs(self):
        """
        Leave the jobs of every server whose queue stayed unreadable past the outage limit for a restart.

        Two clocks lead here: the bulk queue query (``queue_query_failures``) and the per-job status query
        (``job_query_failures``), which a good bulk answer does not reset. A per-job clock forgets each failing job
        ARC no longer tracks, e.g., a cancelled one, and is dropped once none is left. Their jobs are neither ended
        nor deleted. They move from ``running_jobs`` to ``stranded_jobs``, which restart.yml still lists as running.
        The run finishes its other work, and a restart polls them again.
        The server is not queried any more, one ERROR names it, and status.yml records it per species.

        A job queue outage on a server where ARC tracks no queue job strands nothing. It is dropped once no job waits
        for that server either; while a put-off job waits, its clock runs on, and the job limit check holds the job
        back at the outage limit (see ``check_max_simultaneous_jobs_limit()``).
        """
        outages = [(server, failure, 'job queue') for server, failure in self.queue_query_failures.items()] \
            + [(server, failure, 'per-job status query') for server, failure in self.job_query_failures.items()]
        for server, failure, what in outages:
            if server in self.unreadable_queue_servers:
                continue
            jobs = tracked_queue_jobs(self.job_dict, self.running_jobs, server)
            if what == 'job queue' and not jobs:
                if all(job.server != server for _, job in self.unsubmitted_jobs):
                    self.queue_query_failures.pop(server, None)
                continue
            if what == 'per-job status query':
                self.prune_job_query_failure(server, failure.get('job_ids', set())
                                             & {str(job_id) for _, _, job_id in jobs})
                if server not in self.job_query_failures:
                    continue
            elapsed = self.queue_clock() - failure['since']
            if elapsed < self.queue_outage_limit:
                continue
            for label, job_name, _ in jobs:
                self.running_jobs[label].remove(job_name)
                self.stranded_jobs.setdefault(label, list()).append(job_name)
            job_ids = [job_id for _, _, job_id in jobs]
            record = {'server': server, 'job_ids': job_ids, 'since': failure['since_wall'],
                      'last_output': failure['output'], 'exit_status': failure['exit_status']}
            self.unreadable_queue_servers[server] = record
            self.queue_query_failures.pop(server, None)
            self.job_query_failures.pop(server, None)
            logger.error(f'The {what} on {server} has been unreadable for {format_outage_duration(elapsed)}, past the '
                         f'{format_outage_duration(self.queue_outage_limit)} limit (queue_outage_limit_hrs). ARC stops '
                         f'polling {server}. No job was ended or deleted: the {len(job_ids)} jobs ARC tracked there '
                         f'{job_ids} stay listed as running in {self.restart_path}. Once the queue answers, restart '
                         f'ARC to pick them up: {self.restart_command()}\n'
                         f'Last error (exit status {failure["exit_status"]}): {failure["output"]}')
            for label in {label for label, _, _ in jobs}:
                if label in self.output:
                    names = [job_name for job_label, job_name, _ in jobs if job_label == label]
                    self.output[label].setdefault('unreadable_queue', dict())[server] = \
                        dict(record, job_ids=[job_id for job_label, _, job_id in jobs if job_label == label])
                    self.output[label]['errors'] += UNREADABLE_QUEUE_ERROR.format(server=server, job_names=names)
            self.save_restart_dict()

    def unfinished_job_names(self, label: str) -> list[str]:
        """
        Get the names of a species' jobs that have not finished: those ARC polls, those left on an unreadable queue,
        and those waiting for an unreadable queue to answer before they are submitted.

        A family of jobs (e.g., conformers or TS guesses) is done only when none of its members is in this list.

        Args:
            label (str): The species label.

        Returns:
            list[str]: The job names.
        """
        return list(self.running_jobs.get(label, list())) + list(self.stranded_jobs.get(label, list())) \
            + list(self.deferred_jobs.get(label, list()))

    def keeps_local_check_files(self) -> bool:
        """
        Whether the local check files are kept after the run.

        A job left on an unreadable queue, or held back from one, may read a check file from the local ``calcs``
        tree after a restart, e.g., as the initial guess its restart uploads.

        Returns:
            bool: ``True`` if any queue was left unreadable or any job was left for a restart.
        """
        return bool(self.unreadable_queue_servers or self.stranded_jobs)

    def restart_command(self) -> str:
        """
        Get the command that restarts this project from its restart file.

        Returns:
            str: The command.
        """
        return shlex.join([sys.executable, os.path.join(ARC_PATH, 'ARC.py'), self.restart_path])

    def cleanable_remote_project_paths(self) -> dict:
        """
        Get the remote project paths whose check files may be deleted once the run ends.

        A server whose queue was unreadable past the outage limit still runs the jobs ARC left there for a restart,
        so its check files are kept.

        Returns:
            dict: Keys are server names, values are the respective remote paths of the project's directory.
        """
        return {server: path for server, path in self.remote_project_paths.items()
                if server not in self.unreadable_queue_servers}

    def refuse_job_on_unreadable_queue(self, label: str, job: JobAdapter):
        """
        Hold back a job that was about to be submitted to a server whose queue stayed unreadable past the outage limit.

        The job is not submitted. It moves from ``running_jobs`` to ``stranded_jobs`` and stays in restart.yml with
        no job ID, and a restart submits it (see ``submit_unsubmitted_jobs()``). A new job gets its row in
        initiated_jobs.csv with no job ID and is marked ``restarted``; a restored job already has its row.

        Args:
            label (str): The species label.
            job (JobAdapter): The job that was not submitted.
        """
        if not job.restarted:
            job.write_initiated_job_to_csv_file()
            job.restarted = True
        for tracked in (self.running_jobs, self.deferred_jobs):
            if job.job_name in tracked.get(label, list()):
                tracked[label].remove(job.job_name)
        self.stranded_jobs.setdefault(label, list()).append(job.job_name)
        logger.error(f'Did not submit job {job.job_name} of {label} to {job.server}: its queue has been unreadable '
                     f'past the outage limit, so ARC could not track the job. Nothing was submitted; the job stays '
                     f'in {self.restart_path} and a restart submits it: {self.restart_command()}')
        if label in self.output:
            self.output[label]['errors'] += HELD_BACK_JOB_ERROR.format(job_name=job.job_name, server=job.server)
        self.save_restart_dict()

    def record_job_query_failure(self, job: JobAdapter):
        """
        Time a failed per-job status query on the job's server.

        A per-job query has its own outage clock in ``job_query_failures``, separate from the bulk query of the same
        server, started at its first failure, with the IDs of the jobs whose query failed and the time of each one's
        last failed query. A bulk answer does not stop it; it stops once each of those jobs has answered a per-job query
        (see ``clear_job_query_failure()``). The record keeps the output and exit status of the job's last failed query,
        which the outage ERROR and status.yml report. Past the outage limit ``strand_unreadable_queue_jobs()`` leaves
        the server's jobs for a restart, as it does for an unreadable queue. Each failed job is not queried again for
        ``QUEUE_QUERY_COOLDOWN`` seconds after its own last failure (see ``job_ids_in_query_cooldown()``), and the
        main loop sleeps after this pass as though no job ended.

        Args:
            job (JobAdapter): The job whose status query failed.
        """
        if job.execution_type == 'incore' or job.server is None:
            return
        self.job_query_failed = True
        failure = self.job_query_failures.setdefault(job.server, outage_record(self.queue_clock()))
        failure.setdefault('job_ids', set()).add(str(job.job_id))
        failure.setdefault('job_last_attempts', dict())[str(job.job_id)] = self.queue_clock()
        failure.setdefault('job_since', dict()).setdefault(
            str(job.job_id), (self.queue_clock(), datetime.datetime.now().isoformat(timespec='seconds')))
        error = getattr(job, 'last_queue_query_error', None)
        failure.update(last_attempt=self.queue_clock(),
                       exit_status=error.exit_status if error is not None else None,
                       output=error.output if error is not None
                       else f'the status query of job {job.job_name} ({job.job_id}) failed')

    def clear_job_query_failure(self, job: JobAdapter):
        """
        Note that a job's per-job status query answered.

        The server's per-job outage clock keeps running while any other job whose query failed there is still
        unresolved. The clock stops once no such job is left.

        Args:
            job (JobAdapter): The job whose status query answered.
        """
        failure = self.job_query_failures.get(job.server)
        if failure is None or job.execution_type == 'incore':
            return
        self.prune_job_query_failure(job.server, failure.get('job_ids', set()) - {str(job.job_id)})

    def clear_job_query_failures_seen_running(self, server: str, server_job_ids: list):
        """
        Resolve the per-job query failures of the jobs a good bulk answer lists as running.

        The ID of each job the server's bulk answer lists leaves the server's per-job outage record, as does the ID
        of a failing job ARC no longer tracks (e.g., a cancelled one). The record goes once no failing job is left
        in it.

        Args:
            server (str): The server name.
            server_job_ids (list): The job IDs the server's bulk query listed.
        """
        failure = self.job_query_failures.get(server)
        if failure is None:
            return
        tracked = {str(job_id) for _, _, job_id in tracked_queue_jobs(self.job_dict, self.running_jobs, server)}
        self.prune_job_query_failure(server, (failure.get('job_ids', set()) & tracked)
                                     - {str(job_id) for job_id in server_job_ids})

    def prune_job_query_failure(self, server: str, job_ids: set):
        """
        Keep only the given unresolved jobs in a server's per-job outage record, and time the outage from them.

        The outage starts at the earliest first failure of the jobs still unresolved. The record goes once no job is
        left.

        Args:
            server (str): The server name.
            job_ids (set): The IDs (as strings) of the jobs whose status query is still unresolved there.
        """
        failure = self.job_query_failures.get(server)
        if failure is None:
            return
        if not job_ids:
            del self.job_query_failures[server]
            return
        failure['job_ids'] = set(job_ids)
        for key in ('job_since', 'job_last_attempts'):
            failure[key] = {job_id: value for job_id, value in failure.get(key, dict()).items() if job_id in job_ids}
        if failure['job_since']:
            failure['since'], failure['since_wall'] = min(failure['job_since'].values())

    def defer_job_on_unreadable_queue(self, label: str, job: JobAdapter):
        """
        Put off a job that was about to be submitted to a server whose queue cannot be read right now.

        The server sets ``max_simultaneous_jobs`` and its job count is unknown. The call does not wait for the queue: the job moves from ``running_jobs`` to ``deferred_jobs``
        and joins ``unsubmitted_jobs``, which the main loop tries again on each pass (see
        ``submit_unsubmitted_jobs()``). Other servers, incore jobs, pipes, reports and restart saves go on
        meanwhile. restart.yml lists the job with no job ID, so a restart submits it. A new job gets its row in
        initiated_jobs.csv with no job ID and is marked ``restarted``.
        A job already put off is only queued again for the next pass, with no log line and no restart save.

        Args:
            label (str): The species label.
            job (JobAdapter): The job that was not submitted yet.
        """
        if not job.restarted:
            job.write_initiated_job_to_csv_file()
            job.restarted = True
        changed = False
        if job.job_name in self.running_jobs.get(label, list()):
            self.running_jobs[label].remove(job.job_name)
            changed = True
        if job.job_name not in self.deferred_jobs.get(label, list()):
            self.deferred_jobs.setdefault(label, list()).append(job.job_name)
            changed = True
        if all(queued is not job for _, queued in self.unsubmitted_jobs):
            self.unsubmitted_jobs.append((label, job))
        if not changed:
            return
        logger.info(f'Put off job {job.job_name} of {label}: the queue on {job.server} cannot be read now, so the '
                    f'number of jobs there is unknown. ARC submits it once the queue answers.')
        self.save_restart_dict()

    def submit_unsubmitted_jobs(self):
        """
        Submit the queue jobs that were put off or never submitted, as ``run_job()`` would.

        These are jobs restored from restart.yml with no job ID, held back on a server whose queue was unreadable
        past the outage limit (see ``refuse_job_on_unreadable_queue()``), and jobs put off while a server's queue
        could not be read (see ``defer_job_on_unreadable_queue()``). Each job is submitted once, put off again while
        its queue stays unreadable, or held back for a restart once the outage limit passes. A submitted job moves
        to ``running_jobs`` and gets one more row in initiated_jobs.csv, now with its job ID. A job of a species
        marked unconverged meanwhile is dropped, not submitted, since the main loop no longer tracks that species.
        """
        pending, self.unsubmitted_jobs = self.unsubmitted_jobs, list()
        dropped = False
        for label, job in pending:
            if label in self.output and self.output[label]['convergence'] is False:
                for tracked in (self.running_jobs, self.deferred_jobs):
                    if job.job_name in tracked.get(label, list()):
                        tracked[label].remove(job.job_name)
                if label in self.deferred_jobs and not self.deferred_jobs[label]:
                    del self.deferred_jobs[label]
                logger.info(f'Dropped job {job.job_name} of {label}, which was held back: {label} did not converge.')
                dropped = True
                continue
            if job.server is not None:
                if job.server not in self.servers:
                    self.servers.append(job.server)
                if job.remote_project_path and not self.remote_project_paths.get(job.server):
                    self.remote_project_paths[job.server] = job.remote_project_path
            admission = self.check_max_simultaneous_jobs_limit(job.server)
            if admission == REFUSE:
                self.refuse_job_on_unreadable_queue(label=label, job=job)
                continue
            if admission == DEFER:
                self.defer_job_on_unreadable_queue(label=label, job=job)
                continue
            if job.job_name in self.deferred_jobs.get(label, list()):
                self.deferred_jobs[label].remove(job.job_name)
                if not self.deferred_jobs[label]:
                    del self.deferred_jobs[label]
            if job.job_name not in self.running_jobs.get(label, list()):
                self.running_jobs.setdefault(label, list()).append(job.job_name)
            logger.info(f'Submitting job {job.job_name} of {label}, which was held back.')
            job.execute()
            job.write_initiated_job_to_csv_file()
            self.warn_on_collapsible_unrestricted_reference(label=label, job=job)
            self.save_restart_dict()
        if dropped:
            self.save_restart_dict()

    def get_completed_incore_jobs(self):
        """
        Check job status of all incore jobs, get a list of relevant completed job IDs.

        Todo: Add tests.
        """
        self.completed_incore_jobs = list()
        for label, job_names in self.running_jobs.items():
            for job_name in job_names:
                i = get_i_from_job_name(job_name)
                if i is None:
                    job_type = '_'.join(job_name.split('_')[:-1])  # Consider job types such as 'directed_scan'.
                    job = self.job_dict[label][job_type][job_name]
                elif 'conf_opt' in job_name:
                    job = self.job_dict[label]['conf_opt'][i]
                elif 'conf_sp' in job_name:
                    job = self.job_dict[label]['conf_sp'][i]
                elif 'tsg' in job_name:
                    job = self.job_dict[label]['tsg'][i]
                else:
                    raise ValueError(f'Did not recognize job {job_name} of species {label}.')
                if job.execution_type == 'incore' and job.job_status[0] == 'done':
                    self.completed_incore_jobs.append(job.job_id)

    def troubleshoot_negative_freq(self,
                                   label: str,
                                   job: JobAdapter,
                                   ):
        """
        Troubleshooting cases where non-TS species have negative frequencies.
        Run newly generated conformers, logging the previous set's isomorphism troubleshooting history and marking
        its end before submitting any replacement job.

        Args:
            label (str): The species label.
            job (JobAdapter): The frequency job object.
        """
        if not self.trsh_ess_jobs:
            logger.warning(f'Not troubleshooting negative freq for {label} and job {job.job_name}. '
                           f'To enable troubleshooting, set the "trsh_ess_jobs" to "True".')
            return None

        current_neg_freqs_trshed, confs, output_errors, output_warnings = trsh_negative_freq(
            label=label, log_file=job.local_path_to_output_file,
            neg_freqs_trshed=self.species_dict[label].neg_freqs_trshed, job_types=self.job_types)
        self.species_dict[label].neg_freqs_trshed.extend(current_neg_freqs_trshed)
        for output_error in output_errors:
            self.output[label]['errors'] += output_error
            if 'Invalidating species' in output_error:
                logger.info(f'Deleting all currently running jobs for species {label}...')
                self.delete_all_species_jobs(label)
                self.output[label]['convergence'] = False
        for output_warning in output_warnings:
            self.output[label]['warnings'] += output_warning
        if len(confs):
            logger.info(f'Deleting all currently running jobs for species {label} before troubleshooting for '
                        f'negative frequency with perturbed conformers...')
            logger.info(f'conformers:')
            self.delete_all_species_jobs(label)
            conformers_note = self.output[label]['conformers']
            history = get_conformer_isomorphism_trsh_history(conformers_note)
            if history or is_conformer_isomorphism_trsh_exhausted(conformers_note):
                logger.info(f'Conformer isomorphism history for {label} before negative-frequency perturbation: '
                            f'{conformers_note}')
            self.species_dict[label].conformers = confs
            self.species_dict[label].conformers_before_opt = tuple(confs)
            self.species_dict[label].conformer_energies = [None] * len(confs)
            self.output[label]['conformers'] += CONFORMER_SET_REPLACED_NOTE
            self.species_dict[label].reset_conformer_provenance()
            self.job_dict[label]['conf_opt'] = dict()  # initialize the conformer job dictionary
            for i, xyz in enumerate(self.species_dict[label].conformers):
                self.run_job(label=label,
                             xyz=xyz,
                             level_of_theory=self.conformer_opt_level,
                             job_type='conf_opt',
                             conformer=i,
                             )

    def can_reoptimize_linearized_geometry(self) -> bool:
        """
        Check whether a linearized geometry can be re-optimized: optimization is among the job types and there is an
        optimization level (a composite method has none).

        Returns:
            bool: Whether a linearized geometry can be re-optimized.
        """
        return bool(self.job_types.get('opt')) and self.opt_level is not None

    def get_linear_mode_shortfall(self,
                                  label: str,
                                  vibfreqs: list | np.ndarray | None,
                                  level: Level | None = None,
                                  ) -> LinearModeShortfall | None:
        """
        Check whether the frequencies of a species, computed at its current geometry, fall short of the 3N-5 of a
        linear molecule (see ``get_linear_mode_count_mismatch``).

        A shortfall that only the molecular graph makes linear (a geometry farther than
        ``LINEAR_GEOMETRY_TOLERANCE`` from a line) is accepted as bent, with a warning, if a linearized geometry of
        the species was already re-optimized after a freq job at ``level`` (a record with the ``'opt'`` remedy),
        or if a linearized geometry cannot be re-optimized (``can_reoptimize_linearized_geometry``).

        Args:
            label (str): The species label.
            vibfreqs (list | np.ndarray | None): The vibrational frequencies.
            level (Level, optional): The level of the frequency job.

        Returns:
            LinearModeShortfall | None: The shortfall, ``None`` if there is none or it is accepted as bent.
        """
        species = self.species_dict[label]
        shortfall = get_linear_mode_count_mismatch(species=species,
                                                   xyz=species.get_xyz(generate=False),
                                                   vibfreqs=vibfreqs)
        if shortfall is None or not shortfall.graph_only:
            return shortfall
        records = self.output[label].get('linearized_geometries') or list()
        if any(record.get('remedy') == 'opt' and record['level'] == str(level) for record in records):
            logger.warning(f'The molecular graph of {label} is linear and its geometry is '
                           f'{shortfall.max_distance:.3f} Angstrom from a line, after a linearized geometry of '
                           f'{label} was re-optimized. Accepting its {shortfall.found} vibrational frequencies '
                           f'(3N-6) for a bent geometry.')
            return None
        if not self.can_reoptimize_linearized_geometry():
            logger.warning(f'The molecular graph of {label} is linear and its geometry is '
                           f'{shortfall.max_distance:.3f} Angstrom from a line, but a linearized geometry cannot be '
                           f're-optimized in this run. Accepting its {shortfall.found} vibrational frequencies '
                           f'(3N-6) for a bent geometry.')
            return None
        return shortfall

    def troubleshoot_linear_mode_count(self,
                                       label: str,
                                       job: JobAdapter,
                                       vibfreqs: list | np.ndarray | None,
                                       ) -> bool:
        """
        Troubleshoot a freq job (or an optfreq or a composite job) of a species whose frequencies fall short of the
        3N-5 of a linear molecule (see ``get_linear_mode_shortfall``), typically the 3N-6 of an ESS that treated a
        geometry a few thousandths of a degree from linear as bent.

        The geometry is projected onto the best-fit line through its atoms and becomes the species' final
        geometry. The remedy is:

        - ``'composite'`` for a composite job: it is rerun as a composite job;
        - ``'freq'`` for a geometry within ``FREQ_ONLY_LINEARIZATION_TOLERANCE`` of a line, or within
          ``LINEAR_GEOMETRY_TOLERANCE`` when a linearized geometry cannot be re-optimized
          (``can_reoptimize_linearized_geometry``): it is rerun as a freq job;
        - ``'opt'`` otherwise: it is re-optimized at the optimization level, and the post-optimization jobs follow.

        A rerun keeps the level, software, memory, cores, troubleshooting keywords and orbital shifts of the job.
        The projected geometry is recorded under ``output[label]['linearized_geometries']`` with the job name,
        level and remedy. If the same remedy was already applied at the level of the job to the same projected
        geometry (``is_same_linear_geometry``), an error is recorded instead and nothing is rerun. A second call
        for a job that was already linearized does nothing.

        Args:
            label (str): The species label.
            job (JobAdapter): The frequency (or optfreq, or composite) job object.
            vibfreqs (list | np.ndarray | None): The vibrational frequencies parsed from the job.

        Returns:
            bool: Whether the job fell short of the frequencies of a linear molecule, in which case it was handled
                  here and must not also be troubleshot for negative frequencies.
        """
        species = self.species_dict[label]
        if species.is_ts or vibfreqs is None or not len(vibfreqs) or any(freq < 0 for freq in vibfreqs):
            return False
        records = self.output[label].get('linearized_geometries') or list()
        if any(record['job'] == job.job_name for record in records):
            return True
        shortfall = self.get_linear_mode_shortfall(label=label, vibfreqs=vibfreqs, level=job.level)
        if shortfall is None:
            return False
        level = str(job.level)
        if job.job_type == 'composite':
            remedy = 'composite'
        elif shortfall.max_distance > FREQ_ONLY_LINEARIZATION_TOLERANCE and self.can_reoptimize_linearized_geometry():
            remedy = 'opt'
        else:
            remedy = 'freq'
        for record in records:
            if record.get('remedy') == remedy and record['level'] == level \
                    and is_same_linear_geometry(str_to_xyz(record['xyz']), shortfall.linear_xyz):
                logger.error(f'Job {job.job_name} of {label} gave {shortfall.found} instead of {shortfall.expected} '
                             f'(3N-5) vibrational frequencies at a geometry {shortfall.max_distance:.1e} Angstrom from '
                             f'a line, which projects onto the geometry already linearized after job '
                             f'{record["job"]} at {level} and given the same remedy ({remedy}):\n{record["xyz"]}\n'
                             f'Not troubleshooting it again. {label} may be quasi-linear, or have a symmetry-broken '
                             f'2Pi reference that gives a spurious imaginary bend at the linear geometry.')
                error = f'Error: {shortfall.found} instead of {shortfall.expected} (3N-5) vibrational frequencies ' \
                        f'for {label} in job {job.job_name}, at the geometry already linearized after job ' \
                        f'{record["job"]} with the {remedy} remedy; {label} may be quasi-linear or have a ' \
                        f'symmetry-broken 2Pi reference (a spurious imaginary bend at linear); '
                if error not in self.output[label]['errors']:
                    self.output[label]['errors'] += error
                return True
        if not self.trsh_ess_jobs:
            logger.warning(f'Not troubleshooting the vibrational frequency count of {label} in job {job.job_name}. '
                           f'To enable troubleshooting, set the "trsh_ess_jobs" argument to "True".')
            return True
        logger.info(f'Projecting the geometry of {label} onto a line (largest atom displacement '
                    f'{shortfall.max_distance:.2e} Angstrom) and running a {remedy} job from it:\n'
                    f'{xyz_to_str(shortfall.linear_xyz)}')
        records.append({'job': job.job_name, 'level': level, 'remedy': remedy,
                        'xyz': xyz_to_str(shortfall.linear_xyz)})
        self.output[label]['linearized_geometries'] = records
        if LINEARIZED_GEOMETRY_NOTE not in self.output[label]['info']:
            self.output[label]['info'] += LINEARIZED_GEOMETRY_NOTE
        species.final_xyz = shortfall.linear_xyz
        plotter.save_geo(species=species, project_directory=self.project_directory)
        if remedy == 'opt':
            self.run_job(label=label,
                         xyz=shortfall.linear_xyz,
                         level_of_theory=self.opt_level,
                         job_type='opt',
                         fine=False,
                         )
        else:
            self.run_job(label=label,
                         xyz=shortfall.linear_xyz,
                         level_of_theory=job.level,
                         job_adapter=job.job_adapter,
                         job_type=remedy,
                         fine=job.fine if remedy == 'composite' else False,
                         memory=job.job_memory_gb,
                         cpu_cores=job.cpu_cores,
                         trsh=job.args['trsh'] if 'trsh' in job.args else {},
                         shift=job.args['shift'] if 'shift' in job.args else '',
                         ess_trsh_methods=list(job.ess_trsh_methods or list()),
                         )
        return True

    def troubleshoot_scan_job(self,
                              job: JobAdapter,
                              methods: dict | None = None,
                              ) -> tuple[bool, dict]:
        """
        Troubleshooting rotor scans
        Using the following methods:
        1. freeze: freezing specific internal coordinates or all torsions other than the scan's pivots.
           Not available in ORCA, where only the resolution is increased if both are requested.
        2. inc_res: increasing the scan resolution.
        3. change conformer: changing to a conformer with a lower energy. The ``ts_checks`` of a TS are reset and the
           stability verdict is reduced to what still holds, since they describe the geometry that is replaced.

        A 'change conformer' to a conformer already tried keeps the current results and flags the species.
        Otherwise all jobs of the species are deleted. For an isomorphic conformer, the completed rotor results are
        reset (``times_dihedral_set`` and the 'change conformer' records are kept), the change record is attached
        to the rotor, and opt (or composite) is re-run on the new geometry. A non-isomorphic conformer ends the
        species.

        Args:
            job (JobAdapter): The scan Job object.
            methods (dict): The troubleshooting method/s to try::

                {'freeze': <a list of problematic internal coordinates>,
                 'inc_res': ``None``,
                 'change conformer': <a xyz dict>}

        Returns: tuple[bool, dict]:
            - ``True`` if the troubleshooting is valid.
            - The actions are applied in the troubleshooting.
        """
        if not self.trsh_ess_jobs or not self.trsh_rotors:
            logger.warning(f'Not troubleshooting failed scan job {job.job_name}. To enable troubleshooting, '
                           f'set the "trsh_ess_jobs" and the "trsh_rotors" arguments to "True".')
            return False, dict()

        label = job.species_label
        trsh_success = False
        actual_actions = dict()  # If troubleshooting fails, there will be no action.
        used_trsh_methods = self.species_dict[label].rotors_dict[job.rotor_index]['trsh_methods'] \
            if job.rotor_index in self.species_dict[label].rotors_dict else list()

        # Check trsh_counter to avoid infinite rotor trsh looping.
        if self.species_dict[label].rotors_dict[job.rotor_index]['trsh_counter'] >= max_rotor_trsh:
            next_with_ordinal = get_number_with_ordinal_indicator(self.species_dict[label].rotors_dict[job.rotor_index]['trsh_counter'] + 1)
            logger.error(f"The rotor {self.species_dict[label].rotors_dict[job.rotor_index]['pivots']} of species "
                         f"{label} was troubleshooted for "
                         f"{self.species_dict[label].rotors_dict[job.rotor_index]['trsh_counter']} times, "
                         f"will not troubleshoot for the {next_with_ordinal} time.")
            if 'change conformer' in methods:
                self.flag_unresolved_lower_conformer(
                    label=label, rotor_index=job.rotor_index, energy_gap=methods.get('energy_gap'),
                    reason=f'the rotor was already troubleshot {max_rotor_trsh} times (max_rotor_trsh)')
            return trsh_success, actual_actions
        # Increase the trsh_counter.
        self.species_dict[label].rotors_dict[job.rotor_index]['trsh_counter'] += 1

        # A lower conformation was found.
        if 'change conformer' in methods:
            new_xyz = methods['change conformer']
            duplicate = any(
                'change conformer' in used_trsh_method
                and compare_confs(new_xyz, used_trsh_method['change conformer'])
                for used_trsh_method in used_trsh_methods
            )

            if duplicate:
                # The "lower" frame from the scan re-opts back to the source geometry,
                # so the scan reported a sub-kcal numerical artifact rather than a real
                # lower minimum. Preserve the species' existing converged opt/freq/sp
                # results — fail only this rotor.
                rotor = self.species_dict[label].rotors_dict[job.rotor_index]
                pivots = rotor['pivots']
                rotor['success'] = False
                rotor['invalidation_reason'] += (
                    'change conformer trsh proposed an already-tried conformer '
                    '(re-opt of the rotor-scan minimum returns the source geometry); '
                    'rotor disabled, species jobs preserved. '
                )
                logger.warning(
                    f'Rotor {pivots} of {label}: change-conformer troubleshoot proposed '
                    f'a conformer already tried (lowest scan frame opts back to source). '
                    f'Disabling this rotor and keeping the existing opt/freq/sp results.'
                )
                self.flag_unresolved_lower_conformer(
                    label=label, rotor_index=job.rotor_index, energy_gap=methods.get('energy_gap'),
                    reason='the scan proposed the same lower conformer that was already tried')
                return trsh_success, actual_actions
            pre_e_elect, pre_level = self.get_latest_geo_job_e_elect(label)
            pre_xyz = self.species_dict[label].final_xyz
            change_index = 1 + sum('change conformer' in method
                                   for rotor in self.species_dict[label].rotors_dict.values()
                                   for method in rotor['trsh_methods'])
            self.delete_all_species_jobs(label)
            if self.species_dict[label].is_ts:
                is_isomorphic = True
            else:
                is_isomorphic = self.species_dict[label].check_xyz_isomorphism(
                    allow_nonisomorphic_2d=self.allow_nonisomorphic_2d,
                    xyz=new_xyz)
            if is_isomorphic:
                self.species_dict[label].final_xyz = new_xyz
                self.species_dict[label].initial_xyz = new_xyz
                self.species_dict[label].populate_ts_checks()
                self.carry_stability_verdict_across_ts_switch(label=label)
                self.output[label]['geo_e_elect'], self.output[label]['geo_level'] = None, None
                self.output[label]['conformer_verified'] = None
                self.output[label]['conformer_verified_cause'] = ''
                for rotor in self.species_dict[label].rotors_dict.values():
                    rotor['scan_path'] = ''
                    rotor['invalidation_reason'] = ''
                    rotor['success'] = None
                    rotor['symmetry'] = None
                    if rotor['scan'] == torsions_to_scans(job.torsions)[0]:
                        rotor['times_dihedral_set'] += 1
                    rotor['trsh_methods'] = [trsh_method for trsh_method in rotor['trsh_methods']
                                             if 'change conformer' in trsh_method]
                trsh_success = True
                actual_actions = {'change conformer': new_xyz,
                                  'energy_gap': methods.get('energy_gap'),
                                  'pre_xyz': pre_xyz,
                                  'pre_e_elect': pre_e_elect,
                                  'pre_level': pre_level,
                                  'torsion': torsions_to_scans(job.torsions)[0],
                                  'verified': None,
                                  'change_index': change_index,
                                  }
                self.species_dict[label].rotors_dict[job.rotor_index]['trsh_methods'].append(actual_actions)
                if not self.composite_method:
                    self.run_opt_job(label)
                else:
                    self.run_composite_job(label)
                return trsh_success, actual_actions

            # The proposed lower conformer is non-isomorphic — real chemistry mismatch.
            self.output[label]['errors'] += \
                f'A lower conformer was found for {label} via a torsion mode, ' \
                f'but it is not isomorphic with the 2D graph representation ' \
                f'{self.species_dict[label].mol.copy(deep=True).to_smiles()}. ' \
                f'Not calculating this species.'
            self.output[label]['conformers'] += 'Unconverged'
            self.output[label]['convergence'] = False
        else:
            if job.job_adapter == 'orca' and 'inc_res' in methods:
                methods = {'inc_res': methods['inc_res']}
            # Get the scan_list, useful for freezing or increasing the scan resolution.
            scan_list = [rotor_dict['scan'] for rotor_dict in
                         self.species_dict[label].rotors_dict.values()]
            try:
                scan_trsh, scan_res = trsh_scan_job(label=label,
                                                    scan_res=job.scan_res,
                                                    scan=torsions_to_scans(job.torsions)[0],
                                                    scan_list=scan_list,
                                                    methods=methods,
                                                    log_file=job.local_path_to_output_file,
                                                    xyz=job.xyz,
                                                    )
            except TrshError as e:
                logger.error(f'Troubleshooting of the rotor scan of pivots '
                             f'{self.species_dict[label].rotors_dict[job.rotor_index]["pivots"]} for '
                             f'{label} failed. Got:\n{e}\nJob info:\n{job}')
            except InputError as e:
                logger.debug(f'Got invalid input for trsh_scan_job: {e}\nJob info:\n{job}')
            except NotImplementedError as e:
                logger.error(f'Cannot troubleshoot the rotor scan of pivots '
                             f'{self.species_dict[label].rotors_dict[job.rotor_index]["pivots"]} for {label}: {e}')
            else:
                if scan_trsh or job.scan_res != scan_res:
                    for action in used_trsh_methods:
                        if isinstance(action, dict) and 'scan_trsh' in action and 'scan_res' in action  \
                                and action['scan_trsh'] == scan_trsh and action['scan_res'] == scan_res:
                            break
                    else:
                        # Valid troubleshooting method for freezing or increasing resolution.
                        trsh_success = True
                        actual_actions = {'scan_trsh': scan_trsh, 'scan_res': scan_res}
                        self.run_job(label=label,
                                     xyz=job.xyz,
                                     level_of_theory=job.level,
                                     job_type='scan',
                                     torsions=job.torsions,
                                     scan_trsh=scan_trsh,
                                     trsh={'scan_res': scan_res} if scan_res is not None else None,
                                     rotor_index=job.rotor_index,
                                     )
        return trsh_success, actual_actions

    def get_latest_opt_job(self, label: str) -> JobAdapter | None:
        """
        Get the most recently spawned ``opt`` job of a species.

        Recency is taken from the insertion order of ``job_dict[label]['opt']``, not from the job
        number: job numbers are only monotonic within a single execution, so a project that was
        restarted holds jobs from several numbering eras at once and the highest number can belong
        to an old job.

        Args:
            label (str): The species label.

        Returns:
            JobAdapter | None: The most recently spawned ``opt`` job, or ``None`` if there is none.
        """
        opt_jobs = list(self.job_dict.get(label, dict()).get('opt', dict()).values())
        return opt_jobs[-1] if opt_jobs else None

    def get_preceding_opt_job(self, label: str, job: JobAdapter) -> JobAdapter | None:
        """
        Get the ``opt`` job of a species that was spawned immediately before ``job``.

        The match is done on the job's identity rather than on its name or number, so that the
        result is the actual predecessor of the given job.

        Args:
            label (str): The species label.
            job (JobAdapter): The job to find the predecessor of.

        Returns:
            JobAdapter | None: The preceding ``opt`` job, or ``None`` if ``job`` is the first one
                                  or is not registered for this species.
        """
        opt_jobs = list(self.job_dict.get(label, dict()).get('opt', dict()).values())
        for i, candidate in enumerate(opt_jobs):
            if candidate is job:
                return opt_jobs[i - 1] if i else None
        return None

    def troubleshoot_opt_jobs(self, label, job=None):
        """
        We're troubleshooting for opt jobs.
        First check for server status and troubleshoot if needed. Then check for ESS status and troubleshoot
        if needed. Finally, check whether the last job had fine=True, add if it didn't run with fine.

        Args:
            label (str): The species label.
            job (JobAdapter, optional): The opt job to troubleshoot. Callers that already hold the
                                        job which failed must pass it: resolving it here instead
                                        can select a different job than the one that failed.
        """
        if not self.trsh_ess_jobs:
            logger.warning(f'Not troubleshooting failed opt job for {label}. To enable troubleshooting, set the '
                           f'"trsh_ess_jobs" to "True".')
            return None

        job = job if job is not None else self.get_latest_opt_job(label)
        if job is None:
            logger.error(f'Cannot troubleshoot an opt job for {label}, no opt job was found.')
            return None
        previous_job = self.get_preceding_opt_job(label=label, job=job)
        if job.job_status[0] == 'done':
            if job.job_status[1]['status'] == 'done':
                if job.fine:
                    # run_opt_job should not be called if all looks good...
                    logger.error(f'opt job for {label} seems right, yet "run_opt_job" was called.')
                    raise SchedulerError(f'opt job for {label} seems right, yet "run_opt_job" was called.')
                else:
                    # Run opt again using a finer grid.
                    self.parse_opt_geo(label=label, job=job)
                    xyz = self.species_dict[label].final_xyz
                    self.species_dict[label].initial_xyz = xyz  # save for troubleshooting, since trsh goes by initial
                    self.run_job(label=label,
                                 xyz=xyz,
                                 level_of_theory=self.opt_level,
                                 job_type='opt',
                                 fine=True,
                                 )
            else:
                trsh_opt = True
                # job passed on the server, but failed in ESS calculation
                if previous_job is not None and job.fine:
                    if not previous_job.fine and previous_job.job_status[0] == 'done' \
                            and previous_job.job_status[1]['status'] == 'done' \
                                and 'all_attempted' in job.ess_trsh_methods:
                        # The present job with a fine grid failed in the ESS calculation.
                        # A *previous* job without a fine grid terminated successfully on the server and ESS.
                        # So use the xyz determined w/o the fine grid, and output an error message to alert users.
                        logger.error(f'Optimization job for {label} with a fine grid terminated successfully '
                                     f'on the server, but crashed during calculation after troubleshooting. NOT running with fine '
                                     f'grid again.')
                        self.parse_opt_geo(label=label, job=previous_job)
                        trsh_opt = False
                if trsh_opt:
                    self.troubleshoot_ess(label=label,
                                          job=job,
                                          level_of_theory=self.opt_level)
        else:
            job.troubleshoot_server()

    def record_tsg_job_error(self,
                             label: str,
                             job: JobAdapter,
                             output_error: str,
                             ):
        """
        Record an unrecoverable TS-search job error on the TS guesses that job produced.

        A ``tsg<i>`` job name numbers the TS-search *adapter* that was dispatched for the
        reaction, it is not a position in ``species.ts_guesses``: one adapter may contribute
        several guesses or none at all, and guesses from other adapters are interleaved.
        Using the job number as a list index therefore either annotates an unrelated guess or
        raises an ``IndexError`` when the adapter number exceeds the number of guesses
        generated so far. Match on the adapter that produced each guess instead.

        Args:
            label (str): The TS species label.
            job (JobAdapter): The failed TS-search job.
            output_error (str): The error string to record.
        """
        matched = False
        for tsg in self.species_dict[label].ts_guesses:
            if tsg.success:
                # A guess that produced a geometry is not the casualty of this failure, and adapters
                # merge their names into an equivalent guess (e.g. 'heuristics and gcn'), so matching
                # a successful guess on the merged name would record the error on another method's work.
                continue
            sources = tsg.method_sources or [tsg.method]
            if any(tsg_method_matches_adapter(source, job.job_adapter) for source in sources):
                tsg.errors += f'; {output_error}'
                matched = True
        if not matched:
            logger.warning(f'TS-search job {job.job_name} of {label} ({job.job_adapter}) generated no TS guess '
                           f'to record the error "{output_error}" on: {output_error}')

    def troubleshoot_ess(self,
                         label: str,
                         job: JobAdapter,
                         level_of_theory: Level | dict | str,
                         conformer: int | None = None,
                         ):
        """
        Troubleshoot issues related to the electronic structure software, such as conversion. A rotor scan is rerun
        as a scan at its scan resolution, and with the internal coordinates it freezes (``scan_trsh``) frozen. The job
        has constraints for the troubleshooting if it has constraints of its own or is a rotor scan that freezes
        internal coordinates (see ``job_has_constraints``). A Q-Chem optimization of a transition state whose last
        geometry is usable (see ``get_qchem_restart_xyz``) is rerun from it if the troubleshooting chose to restart.

        When troubleshooting is exhausted, the failed job type determines the response. Only a
        ``TS_GEOMETRY_JOB_TYPES`` job may reject a TS guess and trigger ``switch_ts()``; a failed
        refinement job reports on a geometry rather than establishing one, and must not discard a TS
        that has already passed its checks. An exhausted rotor scan invalidates just that rotor, since
        leaving its ``'success'`` entry as ``None`` would make ``run_scan_jobs()`` re-spawn the very
        scan that just exhausted troubleshooting.

        Args:
            label (str): The species label.
            job (JobAdapter): The job object to troubleshoot.
            level_of_theory (Level, dict, str): The level of theory to use.
            conformer (int, optional): The conformer index.
        """
        if not self.trsh_ess_jobs or not self.trsh_rotors and job.job_type == 'scan':
            logger.warning(f'Not troubleshooting failed {label} job {job.job_name}. '
                           f'To enable troubleshooting, set the "trsh_ess_jobs" argument to "True".')
            return None

        level_of_theory = Level(repr=level_of_theory)
        logger.info('\n')
        # log job failure information before troubleshooting
        finished = job.job_status[1]['status'] == 'done'
        warning_message = f'{label} Job {job.job_name} ' + \
                          ('finished without an ESS error but its results were rejected' if finished else 'failed')
        if job.job_status[1]["status"] and job.job_status[1]["status"] != 'done':
            warning_message += f' with status: "{job.job_status[1]["status"]},"'
        if job.job_status[1]["keywords"]:
            warning_message += f'\nwith keywords: {job.job_status[1]["keywords"]}'
        warning_message += f' in {job.job_adapter}. '
        if {job.job_status[1]["error"]} and job.job_status[1]["line"]:
            warning_message += f'The error "{job.job_status[1]["error"]}" was derived from the following line in the ' \
                               f'log file:\n"{job.job_status[1]["line"]}".'
        logger.warning(warning_message)
        if self.species_dict[label].is_ts and conformer is not None:
            tsg = next((t for t in self.species_dict[label].ts_guesses
                        if t.conformer_index == conformer), None)
            if tsg is not None:
                xyz = tsg.get_xyz()
            else:
                logger.warning(f'Could not find TS guess with index {conformer} for {label}; '
                               f'skipping troubleshooting for this conformer.')
                return None
        elif conformer is not None:
            xyz = self.species_dict[label].conformers[conformer]
        else:
            xyz = self.species_dict[label].final_xyz or self.species_dict[label].initial_xyz

        if 'Unknown' in job.job_status[1]['keywords'] and 'change_node' not in job.ess_trsh_methods:
            job.ess_trsh_methods.append('change_node')
            job.troubleshoot_server()
            if job.job_name not in self.running_jobs[label]:
                self.running_jobs[label].append(job.job_name)  # mark as a running job
        if job.job_adapter == 'gaussian':
            if self.species_dict[label].checkfile is None:
                self.species_dict[label].checkfile = job.checkfile
        # Guard against infinite troubleshooting loops.
        trsh_attempts = job.ess_trsh_methods.count('trsh_attempt')
        next_attempt = trsh_attempts + 1 
        if trsh_attempts >= max_ess_trsh:
            logger.info(f'Could not troubleshoot {job.job_type} for {label}. '
                        f'Reached max troubleshooting attempts ({max_ess_trsh}).')
            self.output[label]['errors'] += f'Error: ESS troubleshooting attempts exhausted for {label} {job.job_type}; '
            if self.species_dict[label].is_ts and not self.species_dict[label].ts_guesses_exhausted \
                    and conformer is None and self.ts_geometry_failure_discards_guess(label=label, job=job):
                logger.info(f'TS {label} did not converge. '
                            f'Status is:\n{self.species_dict[label].ts_checks}\n'
                            f'Searching for a better TS conformer...')
                self.switch_ts(label=label)
            return
        logger.warning(f'Troubleshooting {label} job {job.job_name} '
                           f'(attempt number {next_attempt}).')
        job.ess_trsh_methods.append('trsh_attempt')

        is_h = self.species_dict[label].has_single_electron()

        qchem_restart_xyz = self.get_qchem_restart_xyz(label=label, job=job, guess_xyz=xyz)

        output_errors, ess_trsh_methods, remove_checkfile, level_of_theory, \
            software, job_type, fine, trsh_keyword, memory, shift, cpu_cores, couldnt_trsh = \
            trsh_ess_job(label=label,
                         level_of_theory=level_of_theory,
                         server=job.server,
                         job_status=job.job_status[1],
                         is_h=is_h,
                         is_monoatomic=self.species_dict[label].is_monoatomic(),
                         is_ts=self.species_dict[label].is_ts,
                         job_type=job.job_type,
                         num_heavy_atoms=self.species_dict[label].number_of_heavy_atoms,
                         software=job.job_adapter,
                         fine=job.fine,
                         memory_gb=job.job_memory_gb,
                         cpu_cores=job.cpu_cores,
                         ess_trsh_methods=job.ess_trsh_methods,
                         job_args=job.args,
                         has_constraints=job_has_constraints(job.job_type, job.constraints, job.args),
                         has_restart_geometry=qchem_restart_xyz is not None,
                         )
        for output_error in output_errors:
            self.output[label]['errors'] += output_error
            if 'Could not troubleshoot' in output_error and 'tsg' in job.job_name:
                self.record_tsg_job_error(label=label, job=job, output_error=output_error)
        if remove_checkfile:
            self.species_dict[label].checkfile = None
        job.ess_trsh_methods = ess_trsh_methods

        if not couldnt_trsh:
            restart_xyz = qchem_restart_xyz if QCHEM_TS_RESTART_MARKER in ess_trsh_methods[-1:] \
                else self.get_restart_xyz(label=label, job=job)
            if restart_xyz is not None:
                logger.info(f'Restarting {label} job {job.job_name} from a geometry of the failed job.')
                xyz = restart_xyz
            elif self.keeps_input_geometry(job=job):
                xyz = job.xyz
            self.run_job(label=label,
                         xyz=xyz,
                         level_of_theory=level_of_theory,
                         job_adapter=software,
                         memory=memory,
                         job_type=job_type,
                         fine=fine,
                         ess_trsh_methods=ess_trsh_methods,
                         trsh=trsh_keyword,
                         conformer=conformer,
                         torsions=job.torsions,
                         dihedrals=job.dihedrals,
                         directed_scan_type=job.directed_scan_type,
                         rotor_index=job.rotor_index,
                         irc_direction=job.irc_direction,
                         cpu_cores=cpu_cores,
                         shift=shift,
                         scan_res=job.scan_res if job_type == 'scan' else None,
                         scan_trsh=get_scan_trsh(job.args) if job_type == 'scan' else '',
                         )
        elif (self.species_dict[label].is_ts and job.job_type == 'scan') \
                or (job.job_type in ('scan', 'directed_scan')
                    and job.rotor_index in (self.species_dict[label].rotors_dict or dict())):
            rotor = (self.species_dict[label].rotors_dict or dict()).get(job.rotor_index)
            if rotor is not None:
                reason = f'Scan job {job.job_name} failed ({job.job_status[1]["error"]}) ' \
                         f'and could not be troubleshot; '
                rotor['success'] = False
                if reason not in (rotor.get('invalidation_reason') or ''):
                    rotor['invalidation_reason'] = (rotor.get('invalidation_reason') or '') + reason
            logger.warning(f'Could not troubleshoot scan job {job.job_name} of {label} '
                           f'(rotor {rotor["pivots"] if rotor is not None else job.rotor_index}). '
                           f'Leaving this rotor as a harmonic mode and keeping {label}.')
        elif self.species_dict[label].is_ts and not self.species_dict[label].ts_guesses_exhausted \
                and conformer is None and self.ts_geometry_failure_discards_guess(label=label, job=job):
            # Only switch TS guess when a full optimization fails, not when a single
            # conformer search job fails. Other conformers may still be running.
            logger.info(f'TS {label} did not converge. '
                        f'Status is:\n{self.species_dict[label].ts_checks}\n'
                        f'Searching for a better TS conformer...')
            self.switch_ts(label=label)
        elif self.species_dict[label].is_ts and conformer is None \
                and job.job_type not in TS_GEOMETRY_JOB_TYPES:
            logger.error(f'Could not troubleshoot the {job.job_type} job of TS {label}. This job type does not '
                         f'determine the TS geometry, so the TS is kept and not replaced; {label} will likely be '
                         f'reported as unconverged.')
        elif conformer is not None and couldnt_trsh:
            logger.warning(f'Could not troubleshoot conformer {conformer} for {label}. '
                           f'Abandoning this conformer; waiting for others to finish.')

        self.save_restart_dict()

    def ts_geometry_failure_discards_guess(self, label: str, job: JobAdapter) -> bool:
        """
        Check whether an unrecoverable ESS failure of a job should discard the current TS guess.

        Only a failure of a job that determines the TS geometry (``TS_GEOMETRY_JOB_TYPES``) discards the guess,
        and only while the TS has not passed its frequency validation. A failure of any other job, such as a rotor
        scan, a single point or an IRC, leaves the TS in place whether or not the TS was validated. A TS left without
        a single point energy does not converge, and no rate coefficient is computed for its reaction.

        Args:
            label (str): The TS species label.
            job (JobAdapter): The failed job.

        Returns:
            bool: Whether to switch to another TS guess.
        """
        if job.job_type not in TS_GEOMETRY_JOB_TYPES:
            logger.warning(f'Could not troubleshoot {job.job_type} job {job.job_name} of TS {label}. '
                           f'Keeping the current TS guess, since this job does not determine its geometry.'
                           + (f' Without a single point energy {label} will not converge, and no rate coefficient '
                              f'will be computed for its reaction.' if job.job_type == 'sp' else ''))
            return False
        if self.species_dict[label].ts_checks.get('freq'):
            logger.warning(f'Could not troubleshoot {job.job_type} job {job.job_name} of TS {label}. '
                           f'Keeping the current TS guess, since it already passed the frequency validation.')
            return False
        return True

    def keeps_input_geometry(self, job: JobAdapter) -> bool:
        """
        Check whether the job that replaces a failed job starts from the failed job's input geometry.

        A directed scan job does after any failure and in any ESS. Its input geometry has the dihedral angles of its
        scan point, which its energy is recorded under, and the geometry the species holds does not.

        A Gaussian optimization does if the failure has nothing to do with the geometry
        (``GEOMETRY_INDEPENDENT_GAUSSIAN_KEYWORDS``), such as a lack of memory. The input geometry of a job that was
        itself restarted from a geometry of an earlier job is further along than the geometry the species holds.

        A Q-Chem optimization of a transition state that was restarted from a geometry of an earlier job (see
        ``arc.job.trsh.is_qchem_ts_restart``) does after a failure that says nothing against that geometry
        (``GEOMETRY_INDEPENDENT_QCHEM_KEYWORDS``). Any other Q-Chem optimization does not.

        Args:
            job (JobAdapter): The failed job, with the troubleshooting methods of the job that replaces it.

        Returns:
            bool: Whether to start from ``job.xyz``.
        """
        if job.job_type == 'directed_scan':
            return job.xyz is not None
        if job.job_adapter == 'qchem':
            return job.job_type in QCHEM_TS_RESTART_JOB_TYPES and is_qchem_ts_restart(job.ess_trsh_methods) \
                and any(keyword in job.job_status[1]['keywords'] for keyword in GEOMETRY_INDEPENDENT_QCHEM_KEYWORDS) \
                and not job.run_multi_species and job.xyz is not None
        return job.job_adapter == 'gaussian' and job.job_type in GAUSSIAN_CARTESIAN_JOB_TYPES \
            and any(keyword in job.job_status[1]['keywords'] for keyword in GEOMETRY_INDEPENDENT_GAUSSIAN_KEYWORDS) \
            and not job.run_multi_species and job.xyz is not None

    def get_restart_xyz(self, label: str, job: JobAdapter) -> dict | None:
        """
        Get the geometry of a Gaussian optimization that failed part way, to restart the job from.

        The geometry is chosen by the kind of failure (see ``arc.job.trsh.select_gaussian_restart_step``). It is
        used when the job optimizes, failed with an error that is not a failure of its input, and completed at
        least one optimization step. It is not used if its atom count differs from the species', if it has
        colliding atoms or, for a species that is not a TS, if it is not isomorphic with the species' 2D structure.
        The lowest-energy step after an Unconverged failure is chosen only for a level whose SCF energy is the
        energy being optimized (see ``level_admits_a_broken_symmetry_reference``).

        Args:
            label (str): The species label.
            job (JobAdapter): The failed job.

        Returns:
            dict | None: The geometry to restart from, or ``None`` if the job should restart from its input.
        """
        if job.job_adapter != 'gaussian' or job.job_type not in GAUSSIAN_CARTESIAN_JOB_TYPES \
                or job.run_multi_species \
                or not any(keyword in job.job_status[1]['keywords'] for keyword in RESTARTABLE_GAUSSIAN_OPT_KEYWORDS):
            return None
        path = job.local_path_to_output_file
        if not os.path.isfile(path):
            return None
        steps = parser.parse_opt_steps(log_file_path=path)
        if steps is None or steps < 2:
            return None
        spc = self.species_dict[label]
        xyz = get_gaussian_restart_xyz(path, keywords=job.job_status[1]['keywords'], is_ts=spc.is_ts,
                                       energy_is_scf_energy=level_admits_a_broken_symmetry_reference(job.level))
        if xyz is None or len(xyz['symbols']) != spc.number_of_atoms:
            return None
        if colliding_atoms(xyz, mol=None if spc.is_ts else spc.mol):
            logger.info(f'The restart geometry of the failed job {job.job_name} of {label} has colliding atoms. '
                        f'Not restarting from it.')
            return None
        if not spc.is_ts and spc.mol is not None and not spc.check_xyz_isomorphism(xyz=xyz, verbose=False):
            logger.info(f'The restart geometry of the failed job {job.job_name} of {label} is not isomorphic with '
                        f'the 2D structure of the species. Not restarting from it.')
            return None
        return xyz

    def get_qchem_restart_xyz(self, label: str, job: JobAdapter, guess_xyz: dict | None) -> dict | None:
        """
        Get the last geometry of a Q-Chem optimization of a transition state that ran out of cycles, to restart the
        job from.

        It is used if its maximum gradient is close to the convergence limit (see
        ``arc.job.trsh.get_qchem_ts_restart_xyz``), its atoms are those of the original guess in the same order, no
        atoms collide, and it did not fall apart (see ``is_held_together``).

        Args:
            label (str): The species label.
            job (JobAdapter): The failed job.
            guess_xyz (dict | None): The original guess, which the job restarts from otherwise.

        Returns:
            dict | None: The geometry to restart from, or ``None`` if there is none that can be used.
        """
        if job.job_adapter != 'qchem' or job.job_type not in QCHEM_TS_RESTART_JOB_TYPES \
                or not self.species_dict[label].is_ts or guess_xyz is None \
                or 'MaxOptCycles' not in job.job_status[1]['keywords'] or job.run_multi_species \
                or not os.path.isfile(job.local_path_to_output_file):
            return None
        xyz = get_qchem_ts_restart_xyz(job.local_path_to_output_file)
        if xyz is None or tuple(xyz['symbols']) != tuple(guess_xyz['symbols']):
            return None
        if colliding_atoms(xyz):
            logger.info(f'The last geometry of the failed job {job.job_name} of {label} has colliding atoms. '
                        f'Not restarting from it.')
            return None
        if not is_held_together(xyz, reference_xyz=guess_xyz):
            logger.info(f'The last geometry of the failed job {job.job_name} of {label} is not in one piece. '
                        f'Not restarting from it.')
            return None
        return xyz

    def troubleshoot_conformer_isomorphism(self, label: str):
        """
        Troubleshoot conformer optimization for a species that failed isomorphic test in
        ``determine_most_stable_conformer``.

        Args:
            label (str): The species label.
        """
        if not self.trsh_ess_jobs:
            logger.warning(f'Not troubleshooting failed conformer job for {label}. To enable troubleshooting, set the '
                           f'"trsh_ess_jobs" to "True".')
            return None

        if self.species_dict[label].is_ts:
            raise SchedulerError('The troubleshoot_conformer_isomorphism() method does not yet deal with TSs.')

        num_of_conformers = len(self.species_dict[label].conformers)
        if not num_of_conformers:
            raise SchedulerError('The troubleshoot_conformer_isomorphism() method got zero conformers.')

        if is_conformer_isomorphism_trsh_exhausted(self.output[label]['conformers']):
            logger.error(f'ARC already attempted all built-in conformer isomorphism troubleshoot methods for species '
                         f'{label}. NOT optimizing this species.')
            if self.species_dict[label].initial_xyz is not None:
                logger.info(f'Dropping stale initial geometry for {label}: conformer isomorphism troubleshooting exhausted.')
                self.species_dict[label].initial_xyz = None
            return None

        conf_opt_jobs = self.job_dict[label].get('conf_opt', dict())
        job_adapter, ess_trsh_methods = self.get_conformer_isomorphism_trsh_basis(label)

        level_of_theory = trsh_conformer_isomorphism(software=job_adapter, ess_trsh_methods=ess_trsh_methods)

        if level_of_theory is None:
            logger.error(f'ARC has attempted all built-in conformer isomorphism troubleshoot methods for species '
                         f'{label}. No conformer for this species was found to be isomorphic with the 2D graph '
                         f'representation {self.species_dict[label].mol.copy(deep=True).to_smiles()}. '
                         f'NOT optimizing this species.')
            self.output[label]['conformers'] += CONFORMER_ISOMORPHISM_TRSH_EXHAUSTED
            if self.species_dict[label].initial_xyz is not None:
                logger.info(f'Dropping stale initial geometry for {label}: conformer isomorphism troubleshooting exhausted.')
                self.species_dict[label].initial_xyz = None
        else:
            logger.info(f'Troubleshooting conformer job in {job_adapter} using {level_of_theory} for species {label}')
            species = self.species_dict[label]
            xyzs = species.conformers_before_opt if species.conformers_before_opt is not None else species.conformers

            # rerun conformer job at higher level for all conformers
            for conformer in range(min(num_of_conformers, len(xyzs))):
                job = conf_opt_jobs.get(conformer)
                if job is not None:
                    conformer_job_adapter, conformer_trsh_methods = job.job_adapter, job.ess_trsh_methods
                    if 'conformer ' + level_of_theory not in conformer_trsh_methods:
                        conformer_trsh_methods.append('conformer ' + level_of_theory)
                    if 'conf_opt: ' + level_of_theory not in conformer_trsh_methods:
                        conformer_trsh_methods.append('conf_opt: ' + level_of_theory)
                else:
                    conformer_job_adapter = job_adapter
                    conformer_trsh_methods = get_respawned_conformer_trsh_methods(ess_trsh_methods, level_of_theory)
                if conformer < len(species.conformer_energies):
                    species.conformer_energies[conformer] = None

                self.run_job(label=label,
                             xyz=xyzs[conformer],
                             level_of_theory=level_of_theory,
                             job_adapter=conformer_job_adapter,
                             job_type='conf_opt',
                             ess_trsh_methods=conformer_trsh_methods,
                             conformer=conformer,
                             )
            self.output[label]['conformers'] += CONFORMER_ISOMORPHISM_TRSH_NOTE.format(level=level_of_theory)
            self.save_restart_dict()

    def delete_stranded_job(self, label: str, job: JobAdapter):
        """
        Delete a submitted job that was left on a queue which stayed unreadable past the outage limit.

        A failure to delete the job does not stop the caller. A delete command that did not fail is reported as sent,
        not as confirmed. Either way one warning names the job, its ID and its server, says whether the delete
        command failed or was only sent, and that the job may still be running there.

        Args:
            label (str): The species label.
            job (JobAdapter): The stranded job.
        """
        try:
            job.delete()
        except Exception as e:
            outcome = f'the delete command failed: {e}'
        else:
            outcome = 'ARC sent the delete command but cannot confirm that the job ended'
        logger.warning(f'Stopped tracking job {job.job_name} ({job.job_id}) of {label} on {job.server}, which was '
                       f'left on a queue that could not be read; {outcome}. It may still be running there.')

    def delete_all_species_jobs(self, label: str):
        """
        Delete all jobs of a species/TS.

        If the species is a TS, the IRC species it spawned are deleted as well. They are removed
        from ``self.species_list`` in-place (slice assignment), so the removal is seen through
        every reference to that list object, including ``ARC.species``, which is the same object.

        Jobs put off while a queue could not be read are dropped too, and are not submitted later.
        Jobs left on a queue that stayed unreadable past the outage limit (``stranded_jobs``) are dropped as well,
        and restart.yml no longer lists them. A stranded job that was submitted is deleted on its server like a
        running job; if that fails, e.g., because the server still cannot be reached, a warning names the job and its
        ID, which may still run there, and the job is dropped anyway.
        A stranded job that was never submitted has nothing to delete on a server.
        Rotor scans of the species that run in pipe mode are abandoned, so their results are not used.

        Args:
            label (str): The species label.
        """
        logger.debug(f'Deleting all jobs for species {label}')
        stranded = self.stranded_jobs.get(label, list())
        for value in self.job_dict[label].values():
            if value in ['conf_opt', 'tsg']:
                for job_name, job in self.job_dict[label][value].items():
                    if label in self.running_jobs.keys() and job_name in self.running_jobs[label] \
                            and job.execution_type != 'incore':
                        logger.info(f'Deleted job {value}{job_name}')
                        job.delete()
            for job_name, job in value.items():
                if label in self.running_jobs.keys() and job_name in self.running_jobs[label] \
                        and job.execution_type != 'incore':
                    logger.info(f'Deleted job {job_name}')
                    job.delete()
                elif job.job_name in stranded and job.execution_type != 'incore' and job.job_id is not None:
                    self.delete_stranded_job(label=label, job=job)
        self.running_jobs[label] = list()
        self.deferred_jobs.pop(label, None)
        self.stranded_jobs.pop(label, None)
        self.unsubmitted_jobs = [(job_label, job) for job_label, job in self.unsubmitted_jobs if job_label != label]
        self.output[label]['paths'] = {
            key: list() if key in ('irc', 'irc_directions', 'irc_levels', 'irc_input_options') else ''
            for key in self.output[label]['paths'].keys()
        }
        for job_type in self.output[label]['job_types']:
            # rotors and bde are initialised to True (see initialize_output_dict) because
            # species with no torsional modes / no BDE targets should not be blocked from
            # convergence.  Preserve that default when resetting job state.
            if job_type in ['rotors', 'bde']:
                self.output[label]['job_types'][job_type] = True
            else:
                self.output[label]['job_types'][job_type] = False
        self.output[label]['convergence'] = None
        self.output[label]['levels'] = dict()
        self.output[label]['input_options'] = dict()
        self._pending_pipe_sp.discard(label)
        self._pending_pipe_freq.discard(label)
        self._pending_pipe_irc.discard((label, 'forward'))
        self._pending_pipe_irc.discard((label, 'reverse'))
        pipe_coordinator = getattr(self, 'pipe_coordinator', None)
        if pipe_coordinator is not None:
            pipe_coordinator.abandon_rotor_scans(label)
        # Clean up any IRC species spawned from this TS.
        if label in self.species_dict and self.species_dict[label].is_ts:
            irc_labels_str = self.species_dict[label].irc_label
            if irc_labels_str:
                for irc_label in irc_labels_str.split():
                    if irc_label in self.job_dict and irc_label in self.output:
                        self.delete_all_species_jobs(irc_label)
                    if irc_label in self.running_jobs:
                        del self.running_jobs[irc_label]
                    if irc_label in self.job_dict:
                        del self.job_dict[irc_label]
                    if irc_label in self.output:
                        del self.output[irc_label]
                    if irc_label in self.species_dict:
                        self.species_list[:] = [spc for spc in self.species_list if spc.label != irc_label]
                        del self.species_dict[irc_label]
                    if irc_label in self.unique_species_labels:
                        self.unique_species_labels.remove(irc_label)
                    logger.info(f'Deleted IRC species {irc_label}.')
                self.species_dict[label].irc_label = None

    def restore_running_jobs(self):
        """
        Make Job objects for jobs which were running in the previous session.
        Important for the restart feature so long jobs won't run twice.
        The servers of the restored jobs are added to ``self.servers``.

        Rebuilding a job adapter re-composes its input file, which recomputes the SCF reference
        from the species' state as it is now. The reference the queued job actually ran with is
        therefore restored onto the rebuilt adapter from the restart file, so that a job which was
        submitted before a stability verdict was adopted still reports the reference it declared.
        The options the job wrote into its input deck (``input_options``) are restored the same way,
        and are ``None`` for a job whose restart entry predates them.
        """
        jobs = self.restart_dict['running_jobs']
        if not jobs or not any([job for job in jobs.values()]):
            del self.restart_dict['running_jobs']
            self.running_jobs = dict()
            logger.debug('It seems that there are no running jobs specified in the ARC restart file. '
                         'Assuming all jobs have finished.')
        else:
            for spc_label in jobs.keys():
                if spc_label not in self.species_dict:
                    # An entry left by a species that is no longer in the project. Creating a
                    # running_jobs key for it would keep schedule_jobs() looping forever.
                    logger.warning(f'Not restoring the running jobs of {spc_label}: it is not in this project.')
                    continue
                if spc_label not in self.running_jobs.keys():
                    self.running_jobs[spc_label] = list()
                for job_description in jobs[spc_label]:
                    # A job may reference a species that no longer exists in this session, e.g. a TS adapter
                    # job carrying an auto-generated '<rxn>_TS' label. Restoring it would raise a KeyError
                    # below and kill the run over one stale job, so skip it.
                    if job_description.get('species_labels') \
                            and any(label not in self.species_dict for label in job_description['species_labels']):
                        logger.warning(f"Not restoring job {job_description.get('job_name')} of {spc_label}: it "
                                       f"references species {job_description['species_labels']}, and at least one "
                                       f"of those is not in this project. Assuming the job is no longer running.")
                        continue
                    if ('conformer' not in job_description or job_description['conformer'] is None) \
                            and ('tsg' not in job_description or job_description['tsg'] is None):
                        self.running_jobs[spc_label].append(job_description['job_name'])
                    elif 'conformer' in job_description:
                        # Emit the same name the live path uses (e.g. 'conf_opt_0'),
                        # not the fossil 'conformer{i}' that no consumer of running_jobs accepts.
                        self.running_jobs[spc_label].append(get_conformer_job_name(job_description['job_type'],
                                                                                   job_description['conformer']))
                    elif 'tsg' in job_description:
                        self.running_jobs[spc_label].append(f'tsg{job_description["tsg"]}')
                    for species in self.species_list:
                        if species.label == spc_label:
                            break
                    else:
                        raise SchedulerError(f'Could not find species {spc_label} in the restart file')
                    if spc_label in (job_description.get('species_labels') or list()):
                        species.check_edited_state()
                    if 'charge' in species.deduced_state:
                        species.check_multiplicity_parity()
                    job_description['species'] = [self.species_dict[label] for label in job_description['species_labels']] \
                        if 'species_labels' in job_description else None
                    if 'species_labels' in job_description:
                        del job_description['species_labels']
                    job_description['reactions'] = [self.rxn_dict[i] for i in job_description['reaction_indices']] \
                        if 'reaction_indices' in job_description else None
                    if 'reaction_indices' in job_description:
                        del job_description['reaction_indices']
                    restricted_used = job_description.pop('restricted_used', None)
                    input_options = job_description.pop('input_options', None)
                    try:
                        job = job_factory(**job_description)
                    except NotImplementedError as e:
                        self.running_jobs[spc_label].pop()
                        logger.warning(f"Not restoring job {job_description.get('job_name')} of {spc_label}, which "
                                       f"its job adapter does not implement: {e}")
                        rotor_index = job_description.get('rotor_index')
                        rotors_dict = self.species_dict[spc_label].rotors_dict
                        if job_description.get('job_type') == 'scan' and rotor_index in rotors_dict:
                            rotors_dict[rotor_index]['success'] = False
                            rotors_dict[rotor_index]['invalidation_reason'] = \
                                f'the scan is not implemented for the ESS: {e}'
                        continue
                    if isinstance(restricted_used, (bool, list)):
                        job.restricted_used = restricted_used
                    job.input_options = input_options if isinstance(input_options, dict) else None
                    unsubmitted = job.execution_type != 'incore' and job.job_id is None \
                        and job.job_status[0] == 'initializing'
                    if unsubmitted:
                        self.unsubmitted_jobs.append((spc_label, job))
                    if spc_label not in self.job_dict.keys():
                        self.job_dict[spc_label] = dict()
                    if ('conformer' not in job_description or job_description['conformer'] is None) \
                            and ('tsg' not in job_description or job_description['tsg'] is None):
                        # Each branch below creates only the container its own job needs. Deciding the
                        # container by a chain that ignores the job's job_type used to file the second
                        # conformer job of a species under a phantom 'tsg' key.
                        if job_description['job_type'] not in self.job_dict[spc_label].keys():
                            self.job_dict[spc_label][job_description['job_type']] = dict()
                        self.job_dict[spc_label][job_description['job_type']][job_description['job_name']] = job
                    elif 'conformer' in job_description and job_description['conformer'] is not None:
                        # File the job under its actual job_type ('conf_opt' or 'conf_sp'), the same
                        # key the live path uses (see run_job) and the same key get_completed_incore_jobs
                        # reads back -- filing a conf_sp job under 'conf_opt' would crash the first sweep
                        # with KeyError: 'conf_sp'.
                        conf_job_type = job_description['job_type']
                        if 'conf_opt' not in self.job_dict[spc_label].keys():
                            self.job_dict[spc_label]['conf_opt'] = dict()
                        if conf_job_type == 'conf_sp' and 'conf_sp' not in self.job_dict[spc_label].keys():
                            self.job_dict[spc_label]['conf_sp'] = dict()
                        self.job_dict[spc_label][conf_job_type][int(job_description['conformer'])] = job
                        # don't generate additional conformers for this species
                        self.dont_gen_confs.append(spc_label)
                    elif 'tsg' in job_description and job_description['tsg'] is not None:
                        if 'tsg' not in self.job_dict[spc_label].keys():
                            self.job_dict[spc_label]['tsg'] = dict()
                        self.job_dict[spc_label]['tsg'][int(job_description['tsg'])] = job
                    if not unsubmitted:
                        self.server_job_ids.append(job.job_id)
                    if job.execution_type != 'incore' and job.server is not None and job.server not in self.servers:
                        self.servers.append(job.server)
            if self.job_dict:
                content = 'Restarting ARC, tracking the following jobs spawned in a previous session:'
                for spc_label in self.job_dict.keys():
                    content += f'\n{spc_label}: '
                    for job_type in self.job_dict[spc_label].keys():
                        for job_name in self.job_dict[spc_label][job_type].keys():
                            if job_type not in ['conf_opt', 'conf_sp', 'tsg']:
                                content += job_name + ', '
                            elif 'conf_' in job_type:
                                content += self.job_dict[spc_label][job_type][job_name].job_name \
                                           + f' (conformer{job_name}), '
                            elif job_type == 'tsg':
                                content += self.job_dict[spc_label][job_type][job_name].job_name \
                                           + f' (tsg{job_name}), '
                content += '\n\n'
                logger.info(content)

    def save_atom_maps_in_restart_dict(self):
        """
        Record the stored atom map of each reaction, with its source and method, in the restart dictionary.

        Only the atom map entries of the reaction entries already in ``restart_dict['reactions']`` are updated.
        A reaction is matched to its entry by its index, or by its label if it has no index. A reaction without
        an entry is skipped, and nothing happens if the restart dictionary has no reactions. A map is never
        computed here.
        """
        entries = self.restart_dict.get('reactions') if self.restart_dict is not None else None
        if not entries:
            return
        for rxn in self.rxn_list:
            if rxn.index is not None:
                matches = [entry for entry in entries if entry.get('index') == rxn.index]
            else:
                matches = [entry for entry in entries if entry.get('label') == rxn.label]
            if len(matches) != 1:
                logger.debug(f'Not recording the atom map of reaction {rxn.label} in the restart file: '
                             f'found {len(matches)} matching reaction entries.')
                continue
            rxn.write_atom_map_to_dict(matches[0])

    def save_restart_dict(self):
        """
        Update the restart_dict and save the restart.yml file.

        A TS whose label is in ``tsg_spawn_in_progress`` is saved with ``tsg_spawned`` unset, so a restart
        launches the TS-search adapters that had not been launched, see :meth:`spawn_ts_jobs`.
        """
        if self.save_restart and self.restart_dict is not None:
            logger.debug('Creating a restart file...')
            self.restart_dict['output'] = self.output
            self.restart_dict['output_multi_spc'] = self.output_multi_spc
            self.restart_dict['completed_job_records'] = self.completed_job_records
            species_dicts = list()
            for spc in self.species_dict.values():
                species_dict = spc.as_dict()
                if spc.label in self.tsg_spawn_in_progress:
                    species_dict.pop('tsg_spawned', None)
                species_dicts.append(species_dict)
            self.restart_dict['species'] = species_dicts
            self.save_atom_maps_in_restart_dict()
            self.restart_dict['running_jobs'] = dict()
            running_jobs = {label: list(job_names) for label, job_names in self.running_jobs.items()}
            for held in (self.stranded_jobs, self.deferred_jobs):
                for label, job_names in held.items():
                    running_jobs.setdefault(label, list()).extend(job_names)
            for spc in self.species_dict.values():
                if spc.label in running_jobs:
                    # A conformer or TS-guess name in running_jobs whose job object is not in job_dict
                    # cannot be serialized or polled. Raising here would kill the run over one untracked
                    # job, so warn and drop it from both the restart file and running_jobs.
                    def _conformer_job_dicts(key, names):
                        dicts = list()
                        for job_name in names:
                            job = self.job_dict[spc.label].get(key, dict()).get(get_i_from_job_name(job_name))
                            if job is None:
                                logger.warning(f'Job {job_name} of species {spc.label} is listed as running '
                                               f'but has no {key} entry in job_dict; dropping it.')
                                for tracked in (self.running_jobs, self.stranded_jobs, self.deferred_jobs):
                                    if job_name in tracked.get(spc.label, list()):
                                        tracked[spc.label].remove(job_name)
                                continue
                            dicts.append(job.as_dict())
                        return dicts
                    self.restart_dict['running_jobs'][spc.label] = \
                        [self.job_dict[spc.label][job_name.rsplit('_', 1)[0]][job_name].as_dict()
                         for job_name in running_jobs[spc.label]
                         if not is_conformer_job(job_name) and 'tsg' not in job_name] \
                        + _conformer_job_dicts('conf_opt', [n for n in running_jobs[spc.label]
                                                            if 'conf_opt' in n]) \
                        + _conformer_job_dicts('conf_sp', [n for n in running_jobs[spc.label]
                                                           if 'conf_sp' in n]) \
                        + _conformer_job_dicts('tsg', [n for n in running_jobs[spc.label] if 'tsg' in n])
            save_yaml_file(path=self.restart_path, content=self.restart_dict)    
    
    def make_reaction_labels_info_file(self):
        """
        A helper function for creating the `reactions labels.info` file.
        """
        rxn_info_path = os.path.join(self.project_directory, 'output', 'rxns', 'reaction labels.info')
        old_file_path = os.path.join(os.path.join(self.project_directory, 'output', 'rxns', 'reaction labels.old.info'))
        if os.path.isfile(rxn_info_path):
            if os.path.isfile(old_file_path):
                os.remove(old_file_path)
            shutil.copy(rxn_info_path, old_file_path)
            os.remove(rxn_info_path)
        if not os.path.exists(os.path.dirname(rxn_info_path)):
            os.makedirs(os.path.dirname(rxn_info_path))
        with open(rxn_info_path, 'w') as f:
            f.write(str('Reaction labels and respective TS labels:\n\n'))
        return rxn_info_path

    def determine_adaptive_level(self,
                                 original_level_of_theory: Level,
                                 job_type: str,
                                 heavy_atoms: int,
                                 ) -> Level:
        """
        Determine the level of theory to be used according to the job type and number of heavy atoms.
        self.adaptive_levels is a dictionary of levels of theory for ranges of the number of heavy atoms in the
        species. Keys are tuples of (min_num_atoms, max_num_atoms), values are dictionaries with job type tuples
        as keys and levels of theory as values. The string 'inf' is accepted instead of an integer in max_num_atoms.

        Args:
            original_level_of_theory (Level): The level of theory for non-sp/opt/freq job types.
            job_type (str): The job type for which the level of theory is determined.
            heavy_atoms (int): The number of heavy atoms in the species.
        """
        for atom_range, adaptive_level in self.adaptive_levels.items():
            if atom_range[1] == 'inf' and heavy_atoms >= atom_range[0] or atom_range[0] <= heavy_atoms <= atom_range[1]:
                break
        else:
            raise SchedulerError(f'Could not determine adaptive level of theory for {heavy_atoms} heavy atoms using '
                                 f'the following adaptive levels:\n{self.adaptive_levels}')
        for job_type_tuple, level in adaptive_level.items():
            if job_type in job_type_tuple:
                return level
        # for any other job type use the original level of theory regardless of the number of heavy atoms
        return original_level_of_theory

    def _adaptive_atom_range(self, heavy_atoms: int) -> tuple | None:
        """
        Determine the adaptive levels atom range (the LOT grain) that a heavy-atom count falls into.

        Args:
            heavy_atoms (int): The number of heavy atoms.

        Returns:
            tuple | None: The ``(min, max)`` atom range key from ``self.adaptive_levels``, or ``None`` if not found.
        """
        for atom_range in self.adaptive_levels.keys():
            if (atom_range[1] == 'inf' and heavy_atoms >= atom_range[0]) \
                    or (atom_range[1] != 'inf' and atom_range[0] <= heavy_atoms <= atom_range[1]):
                return atom_range
        return None

    def _apply_adaptive_reaction_levels(self):
        """
        Make every reaction's energetics internally consistent under adaptive levels of theory.

        Heavy atoms are conserved across a reaction, so the reaction-wide heavy-atom count (the sum over the reactants,
        equal to the TS supermolecule count) keys a single adaptive level for the whole reaction. A reaction
        participant whose own heavy-atom count lands it on a *different* (finer) adaptive grain than the reaction
        would otherwise be evaluated at an inconsistent level, mixing levels of theory across the barrier. To avoid
        this, each such participant whose ``thermo_at_own_level`` is ``False`` (the default) is itself evaluated at
        the reaction-wide level (no copy). If ``thermo_at_own_level`` is ``True``, an autonomous relabeled copy of
        the species is created from the outset and used by the reaction (evaluated at the reaction-wide level),
        while the original species is left to compute its own thermochemistry at its own granular level. A copy is
        also created for a no-copy participant that is shared across reactions landing on different grains, since a
        single per-species override cannot keep both reactions internally consistent.

        This runs once during setup, before the reactions are processed, so each reaction is defined with its copies
        from the start (its label, reactants, and products are kept mutually consistent for ``check_attributes`` and
        restart).
        """
        for rxn_i, rxn in enumerate(self.rxn_list):
            rxn_index = rxn.index if rxn.index is not None else rxn_i
            reactant_species = [self.species_dict[label] for label in rxn.reactants if label in self.species_dict]
            if len(reactant_species) != len(rxn.reactants) \
                    or any(spc.number_of_heavy_atoms is None for spc in reactant_species):
                logger.warning(f'Could not determine reaction-wide adaptive levels for {rxn.label}, '
                               f'using per-species levels.')
                continue
            reaction_n_heavy = sum(spc.number_of_heavy_atoms for spc in reactant_species)
            reaction_range = self._adaptive_atom_range(reaction_n_heavy)
            for participants in (rxn.reactants, rxn.products):
                for pos, label in enumerate(participants):
                    spc = self.species_dict.get(label)
                    if spc is None or spc.number_of_heavy_atoms is None \
                            or self._adaptive_atom_range(spc.number_of_heavy_atoms) == reaction_range:
                        continue
                    if not spc.thermo_at_own_level:
                        if spc.adaptive_lot_n_heavy is None \
                                or self._adaptive_atom_range(spc.adaptive_lot_n_heavy) == reaction_range:
                            spc.adaptive_lot_n_heavy = reaction_n_heavy
                            continue
                        logger.warning(f'Species {label} participates in reactions on different adaptive level '
                                       f'grains, creating a dedicated copy of it for reaction {rxn.label} to keep '
                                       f'the reaction internally consistent.')
                    copy_label = check_label(f'{label}_TS{rxn_index}')[0]
                    existing_copy = self.species_dict.get(copy_label)
                    if existing_copy is not None:
                        if existing_copy.adaptive_lot_n_heavy != reaction_n_heavy:
                            raise SchedulerError(f'Cannot create an adaptive-level copy labeled {copy_label} for '
                                                 f'reaction {rxn.label}: a different species with this label already '
                                                 f'exists.')
                    else:
                        copy_spc = spc.copy()
                        copy_spc.label = copy_label
                        copy_spc.adaptive_lot_n_heavy = reaction_n_heavy
                        copy_spc.thermo_at_own_level = False
                        copy_spc.compute_thermo = False
                        copy_spc.include_in_thermo_lib = False
                        self.species_list.append(copy_spc)
                        self.species_dict[copy_label] = copy_spc
                        self.initialize_output_dict(copy_label)
                    participants[pos] = copy_label
            rxn.label = rxn.arrow.join([rxn.plus.join(rxn.reactants), rxn.plus.join(rxn.products)])

    def record_job_level(self,
                         label: str,
                         job_key: str,
                         level: Level | dict | None,
                         input_options: str | None = None,
                         ):
        """
        Record the level of theory of the job whose log path was just stored in ``self.output[label]['paths']``,
        and the options that job wrote into its input deck.

        The level lives in ``self.output[label]['levels'][job_key]`` as an independent plain dictionary
        (``Level.as_dict()`` without a ``solvation_scheme_level``), and the options in
        ``self.output[label]['input_options'][job_key]``, so both are saved to and restored from restart.yml.
        A ``None`` level, or one that is empty, removes the level record, and ``None`` options remove the options
        record. The entries are created if the output dictionary is of an older restart that has neither.

        Args:
            label (str): The species label.
            job_key (str): 'opt', 'freq', 'sp', 'composite', or 'irc'.
            level (Level | dict, optional): The level of the job, either a Level object or a stored level dictionary.
            input_options (str, optional): The options the job wrote into its input deck (``job.input_options``).
                                           Not recorded for 'irc', whose options are kept per log.
        """
        if label not in self.output:
            return
        set_recorded_level(self.output[label].setdefault('levels', dict()), job_key, level)
        if job_key != 'irc':
            set_recorded_input_options(self.output[label], job_key, input_options)

    def record_irc_level(self, label: str, level: Level | None, input_options: str | None = None):
        """
        Record the level of the IRC jobs of a TS, and the options each wrote into its input deck.

        Forward and reverse IRC logs are exported together under one level key. The first log records its level;
        a second log at a different level makes the level of the pair undeterminable, so it is removed. The level
        and the input options of each log are also kept in lockstep with the logs, in ``paths['irc_levels']`` and
        ``paths['irc_input_options']``.

        Args:
            label (str): The TS label.
            level (Level, optional): The level of the IRC job whose log was just recorded.
            input_options (str, optional): The options that IRC job wrote into its input deck.
        """
        if label not in self.output:
            return
        set_recorded_irc_level(self.output[label].setdefault('levels', dict()), level,
                               len(self.output[label]['paths']['irc']))
        set_recorded_irc_log_level(self.output[label]['paths'], level)
        append_irc_log_entry(self.output[label]['paths'], 'irc_input_options', input_options)

    def initialize_output_dict(self, label: str | None = None):
        """
        Initialize self.output.
        Do not initialize keys that will contain paths ('geo', 'freq', 'sp', 'composite'),
        their existence indicate the job was terminated for restarting purposes.
        If ``label`` is not ``None``, will initialize for a specific species, otherwise will initialize for all species,
        or, if ``self.output`` holds results already, only for the species that have no entry in it.

        Args:
            label (str, optional): A species label.
        """
        if label is None and self._does_output_dict_contain_info():
            for species in self.species_list:
                if species.label not in self.output:
                    self.initialize_output_dict(label=species.label)
        else:
            for species in self.species_list:
                if label is None or species.label == label:
                    if species.label not in self.output:
                        self.output[species.label] = dict()
                    if species.multi_species not in self.output_multi_spc:
                        self.output_multi_spc[species.multi_species] = dict()
                    if 'paths' not in self.output[species.label]:
                        self.output[species.label]['paths'] = dict()
                    path_keys = ['geo', 'geo_coarse', 'freq', 'sp', 'composite']
                    for key in path_keys:
                        if key not in self.output[species.label]['paths']:
                            self.output[species.label]['paths'][key] = ''
                    if species.is_ts:
                        if 'irc' not in self.output[species.label]['paths']:
                            self.output[species.label]['paths']['irc'] = list()
                        if 'irc_directions' not in self.output[species.label]['paths']:
                            self.output[species.label]['paths']['irc_directions'] = list()
                        if 'irc_levels' not in self.output[species.label]['paths']:
                            self.output[species.label]['paths']['irc_levels'] = list()
                        if 'irc_input_options' not in self.output[species.label]['paths']:
                            self.output[species.label]['paths']['irc_input_options'] = list()
                        if 'neb' not in self.output[species.label]['paths']:
                            self.output[species.label]['paths']['neb'] = ''
                        if 'gsm' not in self.output[species.label]['paths']:
                            self.output[species.label]['paths']['gsm'] = ''
                    if 'levels' not in self.output[species.label]:
                        self.output[species.label]['levels'] = dict()
                    if 'input_options' not in self.output[species.label]:
                        self.output[species.label]['input_options'] = dict()
                    if 'job_types' not in self.output[species.label]:
                        self.output[species.label]['job_types'] = dict()
                    for job_type in list(set(self.job_types.keys())) + ['opt', 'freq', 'sp', 'composite', 'onedmin']:
                        if job_type in ['rotors', 'bde']:
                            # rotors could be invalidated due to many reasons,
                            # also could be falsely identified in a species that has no torsional modes.
                            self.output[species.label]['job_types'][job_type] = True
                        else:
                            self.output[species.label]['job_types'][job_type] = False
                    keys = ['conformers', 'isomorphism', 'convergence', 'restart', 'errors', 'warnings', 'info']
                    for key in keys:
                        if key not in self.output[species.label]:
                            if key == 'convergence':
                                self.output[species.label][key] = None
                            else:
                                self.output[species.label][key] = ''
                    if 'conformer_verified' not in self.output[species.label]:
                        self.output[species.label]['conformer_verified'] = None
                    if 'conformer_verified_cause' not in self.output[species.label]:
                        self.output[species.label]['conformer_verified_cause'] = ''

    def has_ts_results(self, species: ARCSpecies) -> bool:
        """
        Determine whether jobs of a TS have run, or run now, so that its charge and multiplicity may not change.
        A job that searches for a TS guess does not count: it runs on the reaction and has no species.

        Args:
            species (ARCSpecies): The TS.

        Returns:
            bool: Whether the TS has a file path, a finished job type, a job of its own, or an optimized guess.
        """
        output = self.output.get(species.label) or dict()
        if any((output.get('paths') or dict()).values()) \
                or any(value is True for job_type, value in (output.get('job_types') or dict()).items()
                       if job_type not in ['rotors', 'bde']):
            return True
        for jobs in self.job_dict.get(species.label, dict()).values():
            if any(species in (job.species or list()) for job in jobs.values()):
                return True
        return any(guess.energy is not None or guess.opt_xyz is not None for guess in species.ts_guesses)

    def _does_output_dict_contain_info(self):
        """
        Determine whether self.output contains any information other than the initialized structure.

        Returns:
            bool: Whether self.output contains any information, ``True`` if it does.
        """
        for species_output_dict in self.output.values():
            for key0, val0 in species_output_dict.items():
                if key0 in ['paths', 'job_types']:
                    for key1, val1 in species_output_dict[key0].items():
                        if val1 and key1 not in ['rotors', 'bde']:
                            return True
                else:
                    if val0:
                        return True
        return False

    def generate_final_ts_guess_report(self):
        """
        Generate a TS report for this ARC project and saves it as a YAML file.
        """
        content = dict()
        for species in self.species_dict.values():
            if species.is_ts:
                ts_dict = dict()
                ts_dict['multiplicity'] = species.multiplicity
                ts_dict['charge'] = species.charge
                ts_dict['external_symmetry'] = species.external_symmetry
                ts_dict['optical_isomers'] = species.optical_isomers
                ts_dict['run_time'] = str(species.run_time)
                ts_dict['successful_methods'] = species.successful_methods
                ts_dict['unsuccessful_methods'] = species.unsuccessful_methods
                ts_dict['skipped_methods'] = species.skipped_methods
                ts_dict['chosen_ts'] = species.chosen_ts
                ts_dict['chosen_ts_list'] = species.chosen_ts_list
                ts_dict['ts_guesses_exhausted'] = species.ts_guesses_exhausted
                ts_dict['ts_report'] = species.ts_report
                ts_dict['rxn_label'] = species.rxn_label
                ts_dict['rxn_index'] = species.rxn_index
                for reaction in self.rxn_list:
                    if reaction.ts_label == species.label:
                        ts_dict['family'] = reaction.family
                        break
                else:
                    ts_dict['family'] = None
                ts_guesses = dict()
                for tsg in species.ts_guesses:
                    ts_guesses[tsg.index] = tsg.as_dict(for_report=True)
                ts_dict['ts_guesses'] = ts_guesses
                content[species.label] = ts_dict
                tsg_fig_path = os.path.join(self.project_directory, 'output', 'rxns', species.label, 'ts_guesses.png')
                plotter.plot_ts_guesses_by_e_and_method(species=species, path=tsg_fig_path)
        path = os.path.join(self.project_directory, 'output', 'rxns', 'TS_guess_report.yml')
        if content:
            save_yaml_file(path=path, content=content)

    def save_e_elect(self, label: str):
        """
        Save the electronic energy of the corresponding species.
        It will append if the file already exists.
        """
        path = os.path.join(self.project_directory, 'output', 'e_elect_summary.yml')
        content = dict()
        if os.path.isfile(path):
            content = read_yaml_file(path)
        content[label] = self.species_dict[label].e_elect
        save_yaml_file(path=path, content=content)

    def check_max_simultaneous_jobs_limit(self, server: str | None) -> Literal['submit', 'defer', 'refuse']:
        """
        Check if the number of running jobs on the server is not above the set server limit.

        While the server's queue answers and is full, ARC waits for a slot. While the queue cannot be read, ARC does not
        wait: the job is put off and the main loop goes on. Once the queue has been unreadable past the outage limit,
        the job is held back for a restart. A job put off or held back leaves ``server_job_ids`` as the check found it,
        with no query of the other servers.

        Args:
            server (str): The server name.

        Returns:
            Literal['submit', 'defer', 'refuse']: ``SUBMIT`` if a job may be submitted to the server now, ``DEFER``
                while its queue cannot be read, and ``REFUSE`` once its queue was unreadable past the outage limit.
        """
        if server is not None and server in self.unreadable_queue_servers:
            return REFUSE
        if server is not None and 'max_simultaneous_jobs' in servers_dict[server]:
            pass_job_ids = list(self.server_job_ids)
            continue_lopping = True
            while continue_lopping:
                self.get_server_job_ids(specific_server=server)
                failure = self.queue_query_failures.get(server)
                if failure is not None:
                    self.server_job_ids = pass_job_ids
                    return REFUSE if self.queue_clock() - failure['since'] >= self.queue_outage_limit else DEFER
                if len(self.server_job_ids) >= servers_dict[server]['max_simultaneous_jobs']:
                    time.sleep(90)
                else:
                    continue_lopping = False
            self.get_server_job_ids()
        return SUBMIT


def tracked_queue_jobs(job_dict: dict,
                       running_jobs: dict,
                       server: str,
                       ) -> list[tuple[str, str, int | str]]:
    """
    Get the queue jobs ARC tracks as running on a server.

    Args:
        job_dict (dict): The scheduler's job objects, keyed by label, then job type, then job name or index.
        running_jobs (dict): The names of the running jobs, keyed by label.
        server (str): The server name.

    Returns:
        list[tuple[str, str, int | str]]: The (label, job name, job ID) of each job. Incore jobs and jobs without an
                                          ID are left out.
    """
    jobs = list()
    for label, job_names in running_jobs.items():
        for typed_jobs in job_dict.get(label, dict()).values():
            if not isinstance(typed_jobs, dict):
                continue
            for job in typed_jobs.values():
                if getattr(job, 'job_name', None) in job_names and job.server == server \
                        and job.execution_type != 'incore' and job.job_id is not None:
                    jobs.append((label, job.job_name, job.job_id))
    return jobs


def tracked_queue_job_ids(job_dict: dict,
                          running_jobs: dict,
                          server: str,
                          ) -> list:
    """
    Get the IDs of the queue jobs ARC tracks as running on a server.

    Args:
        job_dict (dict): The scheduler's job objects, keyed by label, then job type, then job name or index.
        running_jobs (dict): The names of the running jobs, keyed by label.
        server (str): The server name.

    Returns:
        list: The job IDs. Incore jobs and jobs without an ID are left out.
    """
    return [job_id for _, _, job_id in tracked_queue_jobs(job_dict, running_jobs, server)]


def outage_record(now: float) -> dict:
    """
    Start the record of a server's queue outage.

    Args:
        now (float): The scheduler's queue clock reading at the outage's first failure.

    Returns:
        dict: The record: when the outage began (clock and wall time), the last attempt and warning, and the last
              error.
    """
    return {'since': now, 'since_wall': datetime.datetime.now().isoformat(timespec='seconds'), 'last_attempt': now,
            'last_warning': None, 'output': '', 'exit_status': None}


def strip_unreadable_queue_errors(errors: str) -> str:
    """
    Remove the errors an unreadable queue wrote into a species' status, which a restart makes stale.

    Args:
        errors (str): The species' ``errors`` entry in the output dict.

    Returns:
        str: The errors without those of ``UNREADABLE_QUEUE_ERROR`` and ``HELD_BACK_JOB_ERROR``.
    """
    for template in (UNREADABLE_QUEUE_ERROR, HELD_BACK_JOB_ERROR):
        pattern = re.sub(r'\\\{\w+\\\}', '[^;]+?', re.escape(template))
        errors = re.sub(pattern, '', errors)
    return errors


def format_outage_duration(seconds: float) -> str:
    """
    Format a duration in whole hours and minutes.

    Args:
        seconds (float): The duration in seconds.

    Returns:
        str: E.g., ``'3 h 49 min'`` or ``'21 min'``.
    """
    hours, minutes = divmod(int(max(seconds, 0) // 60), 60)
    return f'{hours} h {minutes} min' if hours else f'{minutes} min'


def freq_level_of_job(job: JobAdapter) -> Level | None:
    """
    The level of the frequency calculation whose log a job wrote.

    A composite job's log holds the frequencies of the composite method's own geometry level, which the
    job's level (the composite method) does not name, so the level is unknown and ``None`` is returned;
    a record of such a log's frequencies pairs with ``levels.composite`` instead.

    Args:
        job (JobAdapter): The job whose log is the frequency log.

    Returns:
        Level | None: The job's level, or ``None`` for a composite job.
    """
    return None if getattr(job, 'job_type', None) == 'composite' else job.level


def species_has_freq(species_output_dict: dict,
                     yml_path: str | None = None,
                     ) -> bool:
    """
    Checks whether a species has valid converged frequencies using it's output dict.

    Args:
        species_output_dict (dict): The species output dict (i.e., Scheduler.output[label]).
        yml_path (str): THe species Arkane YAML file path.

    Returns: bool
        Whether a species has valid converged frequencies.
    """
    if yml_path is not None:
        return True
    if species_output_dict['paths']['freq'] or species_output_dict['paths']['composite']:
        return True
    return False


def species_has_geo(species_output_dict: dict,
                    yml_path: str | None = None,
                    ) -> bool:
    """
    Checks whether a species has a valid converged geometry using it's output dict.

    Args:
        species_output_dict (dict): The species output dict (i.e., Scheduler.output[label]).
        yml_path (str): THe species Arkane YAML file path.

    Returns: bool
        Whether a species has a valid converged geometry.
    """
    if yml_path is not None:
        return True
    if species_output_dict['paths']['geo'] or species_output_dict['paths']['composite']:
        return True
    return False


def species_has_sp(species_output_dict: dict,
                   yml_path: str | None = None,
                   ) -> bool:
    """
    Checks whether a species has a valid converged single-point energy using it's output dict.

    Args:
        species_output_dict (dict): The species output dict (i.e., Scheduler.output[label]).
        yml_path (str): THe species Arkane YAML file path.

    Returns: bool
        Whether a species has a valid converged single-point energy.
    """
    if yml_path is not None:
        return True
    if species_output_dict['paths']['sp'] or species_output_dict['paths']['composite']:
        return True
    return False


def species_has_sp_and_freq(species_output_dict: dict,
                            yml_path: str | None = None,
                            ) -> bool:
    """
    Checks whether a species has a valid converged single-point energy and valid converged frequencies.

    Args:
        species_output_dict (dict): The species output dict (i.e., Scheduler.output[label]).
        yml_path (str): THe species Arkane YAML file path.

    Returns: bool
        Whether a species has a valid converged single-point energy and frequencies.
    """
    return species_has_sp(species_output_dict, yml_path) and species_has_freq(species_output_dict, yml_path)


def species_is_ready_for_e0(species_output_dict: dict,
                            species: ARCSpecies,
                            ) -> bool:
    """Check whether a species has the SP energy and, when applicable, frequencies needed to compute its E0."""
    if species.is_monoatomic():
        return species_has_sp(species_output_dict, species.yml_path)
    return species_has_sp_and_freq(species_output_dict, species.yml_path)
