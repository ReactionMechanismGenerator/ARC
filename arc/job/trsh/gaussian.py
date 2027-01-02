"""
Status determination and troubleshooting of Gaussian jobs
"""

import dataclasses
import math
import re
from statistics import median
from typing import ClassVar

from arc.common import (CAPPED_JOB_MEMORY_OVERHEAD,
                        DEFAULT_JOB_MEMORY_OVERHEAD,
                        MEMORY_GB_TO_MIB,
                        get_logger,
                        get_memory_headroom_fraction,
                        is_str_float,
                        is_str_int,
                        submit_script_memory_mib)
from arc.imports import settings
from arc.job.trsh.base import ESSRemedies, ESSTroubleshooter, register_ess_troubleshooter
from arc.level import Level
from arc.parser.adapters.gaussian import _read_irc_geometry_table, extract_scf_done

logger = get_logger()

gaussian_memory_headroom_fractions = settings['gaussian_memory_headroom_fractions']
default_job_settings = settings['default_job_settings']


def _gaussian_requested_memory_mw(lines) -> int | None:
    """
    Parse the memory Gaussian asks for in an out-of-memory message.

    Gaussian ends such a failure with a line like ``Use %mem=2000MW to provide the minimum amount
    of memory required to complete this step.``

    Args:
        lines (Iterable[str]): The output file lines to search.

    Returns:
        int | None: The requested memory in megawords (8 MB each), or ``None`` if there is no such message.
    """
    for line in lines:
        match = re.search(r'Use %mem=(\d+)\s*MW', line)
        if match:
            return int(match.group(1))
    return None


def _parse_convergence_table(forward_lines: list[str], max_cycles: int = 10) -> list[dict]:
    """
    Parse the per-cycle convergence summary that Gaussian prints for an optimization
    (the ``Item  Value  Threshold  Converged?`` table).

    Args:
        forward_lines (list[str]): The output file lines.
        max_cycles (int, optional): The number of most recent cycles to return.

    Returns:
        list[dict]: The most recent cycles, oldest first. Each has the ``max_force``, ``rms_force``, ``max_disp``
                    and ``rms_disp`` values, together with their ``<key>_thr`` thresholds and ``<key>_ok`` flags.
                    The list is empty if no table could be parsed.
    """
    cycles = list()
    fields = (('Maximum Force', 'max_force'),
              ('RMS     Force', 'rms_force'),
              ('Maximum Displacement', 'max_disp'),
              ('RMS     Displacement', 'rms_disp'),
              )
    current = dict()
    for line in forward_lines:
        for tag, key in fields:
            if line.lstrip().startswith(tag):
                parts = line.split()
                if len(parts) < 3 or not is_str_float(parts[-3]) or not is_str_float(parts[-2]):
                    current = dict()
                    break
                current[key] = float(parts[-3])
                current[key + '_thr'] = float(parts[-2])
                current[key + '_ok'] = parts[-1].strip() == 'YES'
                if key == 'rms_disp':
                    cycles.append(current)
                    current = dict()
                break
    return cycles[-max_cycles:]


def _disp_only_unconverged(forward_lines: list[str]) -> bool:
    """
    Check whether an optimization that ran out of cycles failed on its displacement criteria alone.

    This is the case where, over the last five cycles, both the maximum and the RMS force hover near their
    thresholds (each at most five times above its threshold, with a visit within 1.5 times or a median within
    3 times), while the maximum displacement stays at least five times above its threshold (and at least ten
    times above it in three of the cycles), without clearly improving or while oscillating. That is the
    signature of a flat potential energy surface under ``opt=tight``, as opposed to a geometry that is still far
    from converged.

    Args:
        forward_lines (list[str]): The output file lines.

    Returns:
        bool: Whether the failure matches that signature. ``False`` if fewer than five cycles were parsed.
    """
    cycles = _parse_convergence_table(forward_lines)
    if len(cycles) < 5:
        return False
    recent = cycles[-5:]
    force_ratios = [cycle['max_force'] / cycle['max_force_thr'] for cycle in recent if cycle.get('max_force_thr', 0) > 0]
    rms_force_ratios = [cycle['rms_force'] / cycle['rms_force_thr'] for cycle in recent
                        if cycle.get('rms_force_thr', 0) > 0]
    disp_ratios = [cycle['max_disp'] / cycle['max_disp_thr'] for cycle in recent if cycle.get('max_disp_thr', 0) > 0]
    if any(len(ratios) != len(recent) for ratios in (force_ratios, rms_force_ratios, disp_ratios)):
        return False
    forces_near_threshold = all(max(ratios) <= 5.0 and (min(ratios) <= 1.5 or median(ratios) <= 3.0)
                                for ratios in (force_ratios, rms_force_ratios))
    displacements_far_from_threshold = min(disp_ratios) >= 5.0 and sum(ratio >= 10.0 for ratio in disp_ratios) >= 3
    displacement_not_clearly_improving = disp_ratios[-1] > 0.5 * disp_ratios[0]
    deltas = [b - a for a, b in zip(disp_ratios, disp_ratios[1:])]
    displacement_oscillatory = sum(1 for a, b in zip(deltas, deltas[1:]) if a * b < 0) >= 1
    return forces_near_threshold and displacements_far_from_threshold \
        and (displacement_not_clearly_improving or displacement_oscillatory)


GAUSSIAN_SCF_FAILURE_KEYWORDS = ('SCF', 'no_xqc')
GAUSSIAN_PROJECTION_FAILURES = ('unable to project read-in occupied orbitals', 'projection')


def get_gaussian_opt_steps(lines: list[str]) -> list[dict]:
    """
    Split the log of a Gaussian optimization into its geometry steps.

    A step starts at a ``Standard orientation:`` table, or at an ``Input orientation:`` table if the log has no
    standard one, and carries the energy of the last ``SCF Done`` line printed before the next step.

    Gaussian prints ``SCF Done`` even for an SCF that did not converge, right after a
    ``>>>>>>>>>> Convergence criterion not met.`` line, and such an ``SCF Done`` line leaves the step without an
    energy. Under ``SCF=XQC`` the quadratically convergent SCF that runs after such a failure prints its own
    ``SCF Done`` line, which gives the step its energy when that SCF converged. A ``Convergence failure`` line,
    printed when Gaussian terminates on a failed SCF, also leaves the step without an energy.

    Args:
        lines (list[str]): The log file lines.

    Returns:
        list[dict]: The steps in order, each with the index of its table ``line`` and its ``energy`` in Hartree
                    (``None`` if its last SCF did not converge).
    """
    header = 'Standard orientation:' if any('Standard orientation:' in line for line in lines) \
        else 'Input orientation:'
    steps = list()
    scf_not_converged = False
    for index, line in enumerate(lines):
        if header in line:
            steps.append({'line': index, 'energy': None})
            scf_not_converged = False
        elif 'Convergence criterion not met' in line:
            scf_not_converged = True
        elif steps and 'SCF Done:' in line:
            if scf_not_converged:
                steps[-1]['energy'] = None
            else:
                energy = extract_scf_done(line)
                if energy is not None:
                    steps[-1]['energy'] = energy
            scf_not_converged = False
        elif steps and line.lstrip().startswith('Convergence failure'):
            steps[-1]['energy'] = None
    return steps


def select_gaussian_restart_step(steps: list[dict],
                                 keywords: list[str],
                                 is_ts: bool,
                                 energy_is_scf_energy: bool = True,
                                 ) -> int | None:
    """
    Choose the geometry step a failed Gaussian optimization restarts from.

    A transition state restarts from its last geometry only after running out of optimization cycles, and
    otherwise from its input geometry. A minimum restarts, after an SCF failure (``SCF`` or ``no_xqc``), from the
    last step whose SCF converged, after an ``Unconverged`` failure from the lowest-energy step, and after any
    other failure from the last step. The lowest-energy step is chosen by the ``SCF Done`` energy, so it is used
    only when that energy is the one the optimization lowers; otherwise the last step is used.

    Args:
        steps (list[dict]): The steps, see ``get_gaussian_opt_steps``.
        keywords (list[str]): The error keywords of the failed job.
        is_ts (bool): Whether the species is a transition state.
        energy_is_scf_energy (bool, optional): Whether the ``SCF Done`` energy is the energy of the optimized
                                               surface, which it is not for a correlated wavefunction method.

    Returns:
        int | None: The index of the step, or ``None`` if the job restarts from its input geometry.
    """
    if not steps or (is_ts and 'MaxOptCycles' not in keywords):
        return None
    if any(keyword in keywords for keyword in GAUSSIAN_SCF_FAILURE_KEYWORDS):
        converged = [index for index, step in enumerate(steps) if step['energy'] is not None]
        return converged[-1] if converged else None
    if 'Unconverged' in keywords and 'MaxOptCycles' not in keywords and energy_is_scf_energy:
        energies = [(step['energy'], index) for index, step in enumerate(steps) if step['energy'] is not None]
        return min(energies)[1] if energies else None
    return len(steps) - 1


def get_gaussian_restart_xyz(log_path: str,
                             keywords: list[str],
                             is_ts: bool,
                             energy_is_scf_energy: bool = True,
                             ) -> dict | None:
    """
    Read the geometry a failed Gaussian optimization restarts from, see ``select_gaussian_restart_step``.

    The geometry is the orientation table of the chosen step, or the last complete table before it if that one is
    cut by the end of the log or malformed.

    Args:
        log_path (str): The path to the log of the failed job.
        keywords (list[str]): The error keywords of the failed job.
        is_ts (bool): Whether the species is a transition state.
        energy_is_scf_energy (bool, optional): Whether the ``SCF Done`` energy is the energy of the optimized
                                               surface, see ``select_gaussian_restart_step``.

    Returns:
        dict | None: The geometry, or ``None`` if the job restarts from its input geometry.
    """
    with open(log_path, 'r') as f:
        lines = f.readlines()
    steps = get_gaussian_opt_steps(lines)
    index = select_gaussian_restart_step(steps, keywords=keywords, is_ts=is_ts,
                                         energy_is_scf_energy=energy_is_scf_energy)
    if index is None:
        return None
    for step in reversed(steps[:index + 1]):
        xyz = _read_irc_geometry_table(lines, step['line'], x_column=3)[0]
        if xyz is not None:
            return xyz
    return None


def determine_gaussian_status(forward_lines: tuple[str, ...],
                              reverse_lines: tuple[str, ...],
                              ) -> tuple[str, list[str], str, str]:
    """
    Determine the status of a Gaussian job from the lines of its output file.

    A link 101 failure that follows a failed curvilinear interpolation of the endpoints (as in a QST2 job) is an
    ``InternalCoordinateError`` with ``NoSymm``, any other link 101 failure is an ``InputError``.

    Args:
        forward_lines (tuple[str, ...]): The lines of the ESS output file, in file order.
        reverse_lines (tuple[str, ...]): The lines of the ESS output file, in reverse order.

    Returns: tuple[str, list[str], str, str]
        - The status. Either 'done' or 'errored'.
        - The standardized error keywords.
        - A description of the error.
        - The parsed line from the ESS output file indicating the error.
    """
    keywords, error, line = list(), '', ''
    len_reversed_lines, len_forward_lines = len(reverse_lines), len(forward_lines)
    for line in forward_lines[-1:-20:-1]:
        if 'Normal termination' in line:
            return 'done', list(), '', ''
    for i, line in enumerate(reverse_lines):
        if 'termination' in line:
            requested_memory_mw = _gaussian_requested_memory_mw(reverse_lines[i + 1:i + 15])
            if requested_memory_mw is not None:
                keywords = ['Memory']
                error = f'Gaussian requires at least %mem={requested_memory_mw}MW to complete this step.'
                line = next(info for info in reverse_lines[i + 1:i + 15] if 'Use %mem=' in info).strip()
            elif 'l9999.exe' in line or 'link 9999' in line:
                cycle_issue = False
                neg_eigenvalues = False
                for j in range(i, len_reversed_lines):
                    if 'Number of steps exceeded' in reverse_lines[j]:
                        keywords = ['MaxOptCycles', 'GL9999']
                        error = 'Maximum optimization cycles reached.'
                        cycle_issue = True
                        line = 'Number of steps exceeded'
                        if _disp_only_unconverged(forward_lines):
                            keywords.append('DispUnconverged')
                            error = 'Maximum optimization cycles reached; the forces are near their ' \
                                    'threshold but the displacement criteria are not met.'
                        break
                    elif "Wrong number of Negative eigenvalues" in reverse_lines[j]:
                        keywords = ['NegEigenvalues', 'GL9999']
                        error = 'Wrong number of Negative eigenvalues'
                        neg_eigenvalues = True
                        line = 'Wrong number of Negative eigenvalues'
                        break
                if not cycle_issue and not neg_eigenvalues:
                    keywords = ['Unconverged', 'GL9999']  # GL stand for Gaussian Link
                    error = 'Unconverged'
            elif 'l101.exe' in line:
                interpolation_failed = any('RedCar/ORedCr failed for GTrans' in reverse_lines[j]
                                           or 'New curvilinear step not converged' in reverse_lines[j]
                                           for j in range(i + 1, min(i + 50, len_reversed_lines)))
                if interpolation_failed:
                    keywords = ['InternalCoordinateError', 'GL101', 'NoSymm']
                    error = 'Endpoint interpolation failed in curvilinear coordinates.'
                else:
                    keywords = ['InputError', 'GL101']
                    error = 'The blank line after the coordinate section is missing, ' \
                            'or charge/multiplicity was not specified correctly.'
            elif 'l103.exe' in line:
                keywords = ['InternalCoordinateError', 'GL103','NoSymm']
                error = 'Internal coordinate error'
            elif 'l108.exe' in line:
                keywords = ['InputError', 'GL108']
                error = 'There are two blank lines between z-matrix and ' \
                        'the variables, expected only one.'
            elif 'l202.exe' in line:
                close_atoms_line = next((info.strip() for info in reverse_lines[i + 1:i + 15]
                                         if 'Problem with the distance matrix' in info
                                         or 'Small interatomic distances' in info), None)
                if close_atoms_line is not None:
                    keywords = ['CloseAtoms', 'GL202']
                    error = 'Atoms are too close to each other, or the distance matrix is degenerate.'
                    line = close_atoms_line
                else:
                    keywords = ['OptOrientation', 'GL202', 'NoSymm']
                    error = 'During the optimization process, either the standard ' \
                            'orientation or the point group of the molecule has changed.'
            elif 'l301.exe' in line:
                keywords = ['GL301']
            elif 'l401.exe' in line:
                keywords = ['GL401']
            elif 'l502.exe' in line:
                # Check if Inaccurate quadrature in CalDSu
                inacc_quad = False
                for j in range(i + 300, i, -1):
                    if j < len_reversed_lines and 'Inaccurate quadrature in CalDSu' in reverse_lines[j]:
                        inacc_quad = True
                        keywords = ['InaccurateQuadrature', 'GL502']
                        error = 'Inaccurate quadrature in CalDSu'
                        line = 'Inaccurate quadrature in CalDSu'
                        break
                if not inacc_quad:
                    keywords = ['SCF', 'GL502', 'NoSymm']
                    error = 'Unconverged SCF'
            elif 'l506.exe' in line:
                keywords = ['no_xqc', 'GL506']
                error = 'The restricted open-shell SCF (link 506) failed.'
            elif 'l508.exe' in line:
                keywords = ['no_xqc', 'GL508']
                error = 'Unconverged'
            elif 'l716.exe' in line:
                keywords = ['ZMat', 'GL716']
                error = 'Angle in z-matrix outside the allowed range 0 < x < 180.'
            elif 'l906.exe' in line:
                keywords = ['MP2', 'GL906']
                error = 'The MP2 calculation has failed. It may be related to pseudopotential. ' \
                        'Basis sets (CEP-121G*) that are used with polarization functions, ' \
                        'where no polarization functions actually exist.'
            elif 'l913.exe' in line:
                keywords = ['CCMaxCycles', 'GL913']
                error = 'The coupled-cluster amplitude equations did not converge within the ' \
                        'iteration limit.'
            elif 'l123.exe' in line:
                delta_x = False
                gs2_opt = False
                for j in range(i + 1, len_reversed_lines):
                    if 'Delta-x Convergence NOT Met' in reverse_lines[j]:
                        delta_x = True
                        keywords = ['DeltaX', 'GL123']
                        error = 'Delta-x Convergence NOT Met'
                        line = 'Delta-x Convergence NOT Met'
                        break
                    elif 'GS2 Optimization Failure' in reverse_lines[j]:
                        gs2_opt = True
                        keywords = ['GS2Opt', 'GL123']
                        error = 'GS2 Optimization Failure'
                        line = 'GS2 Optimization Failure'
                        break
            if any([keyword in ['GL301', 'GL401'] for keyword in keywords]):
                additional_info = forward_lines[len_forward_lines - i - 2]
                if 'No data on chk file' in additional_info \
                        or 'Basis set data is not on the checkpoint file' in additional_info \
                        or 'Error in GetGes' in additional_info:
                    keywords = ['CheckFile']
                    error = additional_info.strip()
                elif 'GL301' in keywords:
                    if 'Atomic number out of range for' in forward_lines[len_forward_lines - i - 2]:
                        keywords.append('BasisSet')
                        error = f'The basis set {forward_lines[len_forward_lines - i - 2].split()[6]} ' \
                                f'is not appropriate for the this chemistry.'
                    else:
                        keywords.append('InputError')
                        error = 'Either charge, multiplicity, or basis set was not ' \
                                'specified correctly. Alternatively, a specified atom does not match any ' \
                                'standard atomic symbol.'
                elif 'GL401' in keywords:
                    if any(phrase in additional_info.lower() for phrase in GAUSSIAN_PROJECTION_FAILURES):
                        keywords = ['CheckFile']
                        error = 'The projection from the old to the new basis set has failed; ' \
                                'removing the checkfile to restart from a fresh SCF guess.'
                    else:
                        keywords = ['GL401', 'InitialGuess']
                        error = 'Gaussian terminated while generating the initial guess (link 401).'
        elif 'Erroneous write' in line or 'Write error in NtrExt1' in line:
            keywords = ['DiskSpace']
            error = 'Ran out of disk space.'
            line = ''
        elif 'NtrErr' in line:
            if any('Erroneous write' in info or 'Write error in NtrExt1' in info
                   for info in reverse_lines[i + 1:i + 15]):
                keywords = ['DiskSpace']
                error = 'Ran out of disk space.'
            else:
                keywords = ['CheckFile']
                error = 'An operation on the check file was specified, but a .chk was not found ' \
                        'or is incomplete.'
            line = ''
        elif 'malloc failed' in line or 'galloc' in line:
            keywords = ['GaussianMemoryAllocation']
            error = 'Gaussian could not allocate memory within its allocation.'
            line = ''
        elif 'PGFIO/stdio: No such file or directory' in line:
            keywords = ['Scratch']
            error = 'Wrongly specified the scratch directory. Correct the "GAUSS_SCRDIR" ' \
                    'variable in the submit script, it should point to an existing directory. ' \
                    'Make sure to add "mkdir -p $GAUSS_SCRDIR" to your submit script.'
            line = ''
        if 'a syntax error was detected' in line.lower() or 'an ambiguous keyword was detected' in line.lower():
            keywords = ['Syntax']
            error = 'There was a syntax error in the Gaussian input file. Check your Gaussian input file ' \
                    'template under arc/job/inputs.py. Alternatively, perhaps the level of theory is not ' \
                    'supported by Gaussian in the specific format it was given.'
            line = ''
        if keywords:
            break
    error = error if error else 'Gaussian job terminated for an unknown reason. ' \
                                'It is possible there was a server node failure.'
    keywords = keywords if keywords else ['Unknown']
    return 'errored', keywords, error, line


GAUSSIAN_NON_RETRYABLE_KEYWORDS = ('Syntax', 'InputError', 'MP2', 'Scratch', 'CloseAtoms', 'NegEigenvalues',
                                   'InitialGuess')
GAUSSIAN_OPT_JOB_TYPES = ('opt', 'conf_opt', 'optfreq', 'composite', 'scan')
GAUSSIAN_CARTESIAN_JOB_TYPES = ('opt', 'conf_opt', 'optfreq', 'composite')
GAUSSIAN_COMPOSITE_METHODS_WITH_ANALYTIC_HESSIAN = ('cbs-4m', 'cbs-qb3', 'cbs-qb3-paraskevas', 'g1', 'g2', 'g2mp2',
                                                    'g3', 'g3mp2', 'g3b3', 'g3mp2b3', 'g4', 'g4mp2', 'w1u', 'w1bd')
GAUSSIAN_COMPOSITE_METHODS_WITHOUT_ANALYTIC_HESSIAN = ('rocbs-qb3', 'cbs-apno', 'w1ro')
GAUSSIAN_SEMIEMPIRICAL_METHODS = ('am1', 'pm3', 'pm3mm', 'pm6', 'pddg', 'pm7', 'pm7r6', 'pm7mopac', 'mndo', 'mindo3',
                                  'cndo', 'indo', 'zindo', 'dftb', 'dftba')
GAUSSIAN_SEMIEMPIRICAL_METHODS_WITH_ANALYTIC_HESSIAN = ('am1', 'pm3', 'pm3mm', 'pm6', 'pddg', 'dftba')
GAUSSIAN_WAVEFUNCTION_ANALYTIC_HESSIAN_PATTERN = r'hf|mp2|cis|cas(scf)?'
GAUSSIAN_DFT_PATTERN_WITH_WAVEFUNCTION_MARKERS = r'hfs|hfb|[a-z0-9]*kcis[a-z0-9]*'
GAUSSIAN_DOUBLE_HYBRID_ANALYTIC_HESSIAN_PATTERN = r'(b2plyp|mpw2plyp)(d3?)?'
GAUSSIAN_DOUBLE_HYBRIDS_WITHOUT_ANALYTIC_HESSIAN = ('dsdpbep86', 'pbe0dh', 'pbeqidh')
GAUSSIAN_CORRELATED_METHOD_PATTERN = r'(mp\d|cc|qci|bd|ci|eom|sac|gvb).*'
CC_MAXCYC_LADDER = (100, 200)
GAUSSIAN_CC_METHOD_PATTERN = r'(?P<name>(?:u|ro)?(?:ccsd|ccd|qcisd|bd|cisd|cid))(?:\((?P<options>[^)]*)\))?'
GAUSSIAN_MAXCYC_OPTION_PATTERN = r'maxcyc(?:les?)?(?:\s*=\s*(?P<value>.*))?'
GAUSSIAN_MAXCYC_VALUE_PATTERN = r'[1-9][0-9]*'
GAUSSIAN_COMPOSITE_CC_STEPS = {'cbs-qb3': 'ccsd', 'rocbs-qb3': 'ccsd', 'cbs-qb3-paraskevas': 'ccsd',
                               'g4': 'ccsd', 'g4mp2': 'ccsd',
                               'cbs-apno': 'qcisd', 'g1': 'qcisd', 'g2': 'qcisd', 'g2mp2': 'qcisd', 'g3': 'qcisd',
                               'g3mp2': 'qcisd', 'g3b3': 'qcisd', 'g3mp2b3': 'qcisd'}
MEGAWORD_MIB = 8


def split_gaussian_method_options(method: str) -> tuple[str, list[str]]:
    """
    Split a Gaussian method keyword into its name and its options. The options may be written in parentheses
    (``mp2(full)``), after an equals sign (``mp2=full``) or both (``mp2=(full)``).

    Args:
        method (str): The method keyword.

    Returns:
        tuple[str, list[str]]: The method name and the list of its options (empty if there are none).
    """
    match = re.fullmatch(r'([^(=]+)(?:\((.*)\)|=\(?(.*?)\)?)?', method.strip())
    if match is None:
        return method.strip(), list()
    options = match.group(2) if match.group(2) is not None else match.group(3)
    return match.group(1).strip(), [option.strip() for option in (options or '').split(',') if option.strip()]


def gaussian_method_has_analytic_hessian(method: str, method_type: str | None = None) -> bool:
    """
    Check whether Gaussian computes analytic second derivatives for a method, so that ``calcfc``, ``recalcfc`` and
    ``calcall`` give an analytic Hessian.

    The rules, in order:

    1. An empty method name or a method starting with ``ro`` has no analytic Hessian.
    2. A composite method is decided by its name: those in ``GAUSSIAN_COMPOSITE_METHODS_WITH_ANALYTIC_HESSIAN`` have
       one, and every other composite method, including a name that is only given the type ``composite``, does not.
    3. A semi-empirical method has one if it is in ``GAUSSIAN_SEMIEMPIRICAL_METHODS_WITH_ANALYTIC_HESSIAN``.
    4. HF, MP2 (in any spelling of its options), CIS without the ``d`` option, CASSCF, the HFS and HFB exchange
       functionals, the KCIS functionals and the B2PLYP and mPW2PLYP double hybrids have one, with or without an
       explicit ``u`` or ``r`` prefix. The other double hybrids
       (``GAUSSIAN_DOUBLE_HYBRIDS_WITHOUT_ANALYTIC_HESSIAN``), CIS(D), GVB and the correlated methods
       (``GAUSSIAN_CORRELATED_METHOD_PATTERN``) do not.
    5. Any other method has one if its method type is ``dft``.

    Args:
        method (str): The method name.
        method_type (str, optional): The method type of the level (``dft``, ``wavefunction``, ...), used for a
                                     method none of the rules above names. It is deduced from the method if not given.

    Returns:
        bool: Whether the method has analytic second derivatives.
    """
    name = (method or '').lower().strip()
    if not name or name.startswith('ro'):
        return False
    if name in GAUSSIAN_COMPOSITE_METHODS_WITH_ANALYTIC_HESSIAN:
        return True
    if name in GAUSSIAN_COMPOSITE_METHODS_WITHOUT_ANALYTIC_HESSIAN or method_type == 'composite':
        return False
    base, options = split_gaussian_method_options(name)
    for candidate in (base, base[1:] if base[0] in 'ur' else None):
        if candidate is None:
            continue
        if candidate in GAUSSIAN_SEMIEMPIRICAL_METHODS:
            return candidate in GAUSSIAN_SEMIEMPIRICAL_METHODS_WITH_ANALYTIC_HESSIAN
        if re.fullmatch(GAUSSIAN_DFT_PATTERN_WITH_WAVEFUNCTION_MARKERS, candidate) \
                or re.fullmatch(GAUSSIAN_DOUBLE_HYBRID_ANALYTIC_HESSIAN_PATTERN, candidate):
            return True
        if re.fullmatch(GAUSSIAN_WAVEFUNCTION_ANALYTIC_HESSIAN_PATTERN, candidate):
            return not (candidate == 'cis' and 'd' in options)
        if candidate in GAUSSIAN_DOUBLE_HYBRIDS_WITHOUT_ANALYTIC_HESSIAN \
                or re.fullmatch(GAUSSIAN_CORRELATED_METHOD_PATTERN, candidate):
            return False
    method_type = method_type or Level(method=name, software='gaussian').method_type
    return method_type == 'dft'


def split_gaussian_maxcyc_options(options: list[str]) -> tuple[list[str], int | None]:
    """
    Separate the ``MaxCyc`` options of a Gaussian method from its other options.

    The option names ``maxcyc``, ``maxcycle`` and ``maxcycles`` are the same option, in any letter case. A value
    is read only if it is a positive integer of ASCII digits, which may carry a leading plus sign or leading zeros
    (``+250`` and ``0300`` are 250 and 300); a ``MaxCyc`` option with another value is dropped.

    Args:
        options (list[str]): The options of the method.

    Returns:
        tuple[list[str], int | None]: The options other than ``MaxCyc``, in their order, and the largest
                                      ``MaxCyc`` value (``None`` if no option carries one).
    """
    others, limits = list(), list()
    for option in (option.strip() for option in options):
        limit = re.fullmatch(GAUSSIAN_MAXCYC_OPTION_PATTERN, option, re.IGNORECASE)
        if limit is None:
            if option:
                others.append(option)
        elif limit.group('value') is not None:
            value = re.fullmatch(rf'\+?0*({GAUSSIAN_MAXCYC_VALUE_PATTERN})', limit.group('value').strip())
            if value is not None:
                limits.append(int(value.group(1)))
    return others, max(limits) if limits else None


def get_gaussian_method_maxcyc(method: str) -> int | None:
    """
    Read the iteration limit a coupled-cluster, QCI, Brueckner or CI method carries among its options.

    Args:
        method (str): The method name, e.g. ``'ccsd(t,maxcyc=300)'``.

    Returns:
        int | None: The largest ``MaxCyc`` value of the method's options, or ``None`` if the method is not of
                    those kinds or carries no valid limit.
    """
    match = re.fullmatch(GAUSSIAN_CC_METHOD_PATTERN, method.strip(), re.IGNORECASE)
    if match is None:
        return None
    return split_gaussian_maxcyc_options((match.group('options') or '').split(','))[1]


def get_gaussian_cc_maxcyc_rungs(method: str = '') -> list[int]:
    """
    List the iteration limits of ``CC_MAXCYC_LADDER`` that raise the limit of a method.

    Args:
        method (str, optional): The method name. A limit among its options removes the rungs that are not above it.

    Returns:
        list[int]: The rungs, in ascending order.
    """
    user_limit = get_gaussian_method_maxcyc(method)
    return [cycles for cycles in CC_MAXCYC_LADDER if user_limit is None or cycles > user_limit]


def get_gaussian_cc_maxcyc_target(method: str) -> str | None:
    """
    Find where the iteration limit of a coupled-cluster, QCI, Brueckner or CI method is written.

    Args:
        method (str): The method name.

    Returns:
        str | None: ``'method'`` if the limit is an option of the method itself (``ccsd(t,maxcyc=100)``),
                    ``'ccsd'`` or ``'qcisd'`` if the method is a composite one whose coupled-cluster or QCI step
                    takes the limit as a separate route keyword (``ccsd=(maxcyc=100)``), and ``None`` if no iteration
                    limit reaches the route of this method.
    """
    method = method.lower()
    if re.fullmatch(GAUSSIAN_CC_METHOD_PATTERN, method):
        return 'method'
    return GAUSSIAN_COMPOSITE_CC_STEPS.get(method)


def get_gaussian_non_retryable_keyword(keywords: list[str], job_type: str, method: str = '') -> str | None:
    """
    Find the keyword that makes a Gaussian failure impossible to fix by resubmitting.

    Input, template and method errors, a failure to generate the initial guess, and a coupled-cluster
    iteration failure of a method that takes no iteration limit, or whose iteration limit is at or above every
    rung of ``CC_MAXCYC_LADDER``, are never retryable. A ``ZMat`` error is
    retryable only for the job types that can switch to Cartesian optimization coordinates, which a frequency,
    single point, scan or IRC job cannot.

    Args:
        keywords (list[str]): The error keywords of the failed job.
        job_type (str): The job type.
        method (str, optional): The method of the failed job.

    Returns:
        str | None: The non-retryable keyword, or ``None`` if the failure may be retried.
    """
    for keyword in GAUSSIAN_NON_RETRYABLE_KEYWORDS:
        if keyword in keywords:
            return keyword
    if 'ZMat' in keywords and job_type not in GAUSSIAN_CARTESIAN_JOB_TYPES:
        return 'ZMat'
    if 'CCMaxCycles' in keywords and (get_gaussian_cc_maxcyc_target(method) is None
                                      or not get_gaussian_cc_maxcyc_rungs(method)):
        return 'CCMaxCycles'
    return None


def get_scf_route_parameters(ess_trsh_methods: list[str]) -> list[str]:
    """
    Collect the ``scf=(...)`` parameters of the attempted methods into one self-consistent set.

    ``Fermi`` implies ``CDIIS`` and damping, so ``NoDIIS`` is left out of the set once ``Fermi`` is part of it.
    ``CDIIS`` implies damping and uses DIIS, so ``NoDIIS`` replaces it with plain ``Damp``.

    Args:
        ess_trsh_methods (list[str]): The troubleshooting methods tried for the job.

    Returns:
        list[str]: The SCF parameters, in the order they were attempted.
    """
    parameters = list()
    for method in ess_trsh_methods:
        for match in re.findall(r"scf=\((.*?)\)", method):
            for parameter in match.split(','):
                if parameter not in parameters:
                    parameters.append(parameter)
    if 'Fermi' in parameters:
        parameters = [parameter for parameter in parameters if parameter != 'NoDIIS']
    if 'NoDIIS' in parameters and 'CDIIS' in parameters:
        parameters = [parameter for parameter in parameters if parameter != 'CDIIS']
        if 'Damp' not in parameters:
            parameters.append('Damp')
    return parameters


def cap_gaussian_memory_gb(memory_gb: float, max_memory_gb: float) -> float:
    """
    Limit the queue memory of a Gaussian job so that its submit script requests no more than that of a capped job.

    A job of ``max_memory_gb`` or more is capped, and its submit-script memory gets ``CAPPED_JOB_MEMORY_OVERHEAD``.
    A smaller job gets the larger ``DEFAULT_JOB_MEMORY_OVERHEAD``, so just below ``max_memory_gb`` its submit script
    would request more than that of a capped job. Such a job is given ``max_memory_gb``.

    Args:
        memory_gb (float): The queue memory in GB.
        max_memory_gb (float): The most queue memory, in GB, a job may request.

    Returns:
        float: The queue memory in GB, which is at most ``max_memory_gb``.
    """
    if memory_gb >= max_memory_gb \
            or submit_script_memory_mib(memory_gb) > submit_script_memory_mib(max_memory_gb, capped=True):
        return max_memory_gb
    return memory_gb


def get_gaussian_input_memory_mib(memory_gb: float, max_memory_gb: float, ess_trsh_methods: list[str]) -> int:
    """
    Compute the ``%mem`` of a Gaussian job from its queue memory.

    The ``%mem`` is the submit-script memory times the headroom fraction of the attempted methods. A job of
    ``max_memory_gb`` or more is capped at ``max_memory_gb``, and its submit-script memory gets
    ``CAPPED_JOB_MEMORY_OVERHEAD``.

    Args:
        memory_gb (float): The queue memory in GB.
        max_memory_gb (float): The most queue memory, in GB, a job may request.
        ess_trsh_methods (list[str]): The troubleshooting methods tried, which fix the headroom fraction.

    Returns:
        int: The ``%mem`` in MiB.
    """
    script_memory_mib = submit_script_memory_mib(min(memory_gb, max_memory_gb), capped=memory_gb >= max_memory_gb)
    return math.floor(script_memory_mib * get_memory_headroom_fraction(ess_trsh_methods))


def get_gaussian_requested_memory_gb(error: str,
                                     ess_trsh_methods: list[str],
                                     max_memory_gb: float | None = None,
                                     ) -> int | float | None:
    """
    Convert the memory Gaussian asked for into the queue memory, in GB, whose ``%mem`` covers it.

    The queue memory is rounded up to a whole number of GB, and the submit-script memory is that many
    ``MEMORY_GB_TO_MIB`` times the default job memory overhead. The input's ``%mem`` is the
    submit-script memory times the headroom fraction of the attempted methods. A megaword is 8 MiB.

    If ``max_memory_gb`` is given, the largest ``%mem`` is that of a job that requests exactly ``max_memory_gb``,
    whose submit-script memory gets ``CAPPED_JOB_MEMORY_OVERHEAD``. A request above it gives the whole-GB memory
    that would cover it with that overhead, which is above ``max_memory_gb``. A request it covers gives
    ``max_memory_gb`` if the whole-GB memory would exceed the submit-script memory of the capped job.

    Args:
        error (str): The ``Memory`` error description, which names the request as ``%mem=<N>MW``.
        ess_trsh_methods (list[str]): The troubleshooting methods tried, which fix the headroom fraction.
        max_memory_gb (float, optional): The most queue memory, in GB, a job may request.

    Returns:
        int | float | None: The queue memory in GB, which is above ``max_memory_gb`` only if that memory
                            cannot cover the request, or ``None`` if the error names no request.
    """
    match = re.search(r'%mem=(\d+)MW', error)
    if match is None:
        return None
    needed_mib = int(match.group(1)) * MEGAWORD_MIB
    headroom = get_memory_headroom_fraction(ess_trsh_methods)
    beyond_cap = max_memory_gb is not None \
        and get_gaussian_input_memory_mib(max_memory_gb, max_memory_gb, ess_trsh_methods) < needed_mib
    overhead = CAPPED_JOB_MEMORY_OVERHEAD if beyond_cap else DEFAULT_JOB_MEMORY_OVERHEAD
    memory_gb = max(1, math.ceil(needed_mib / (headroom * overhead * MEMORY_GB_TO_MIB)))
    while math.floor(submit_script_memory_mib(memory_gb, capped=beyond_cap) * headroom) < needed_mib:
        memory_gb += 1
    if max_memory_gb is None or beyond_cap:
        return memory_gb
    return cap_gaussian_memory_gb(memory_gb, max_memory_gb)


def gaussian_memory_raises_input_memory(memory_gb: float,
                                        new_memory_gb: float,
                                        max_memory_gb: float,
                                        ess_trsh_methods: list[str],
                                        ) -> bool:
    """
    Check whether a Gaussian job with ``new_memory_gb`` of queue memory gets a larger ``%mem`` than a job that ran
    with ``memory_gb``.

    Either job is capped if its queue memory is ``max_memory_gb`` or more (see ``get_gaussian_input_memory_mib``),
    so no memory raises the ``%mem`` of a job that ran with ``max_memory_gb``.

    Args:
        memory_gb (float): The queue memory, in GB, of the job that failed.
        new_memory_gb (float): The queue memory, in GB, of the job to run next.
        max_memory_gb (float): The most queue memory, in GB, a job may request.
        ess_trsh_methods (list[str]): The troubleshooting methods tried, which fix the headroom fraction.

    Returns:
        bool: Whether the next job's ``%mem`` is larger.
    """
    return get_gaussian_input_memory_mib(new_memory_gb, max_memory_gb, ess_trsh_methods) \
        > get_gaussian_input_memory_mib(memory_gb, max_memory_gb, ess_trsh_methods)


def prioritize_opt_methods(opt_methods, analytic_hessian: bool = True):
    """
    Reduce an accumulated list of ``opt=(...)`` parameters to a single Hessian-recompute directive, the most
    aggressive one: ``calcall``, then ``recalcfc=*``, then ``calcfc``. Other parameters are kept.

    Args:
        opt_methods (list): The ``opt=(...)`` parameters.
        analytic_hessian (bool, optional): Whether the method has an analytic Hessian. If ``False``, ``calcfc``,
                                           ``calcall`` and ``recalcfc=*`` are dropped.

    Returns:
        list: The reduced parameters.
    """
    if not analytic_hessian:
        opt_methods = [method for method in opt_methods
                       if method not in ('calcfc', 'calcall') and not method.startswith('recalcfc')]
    has_calcall = 'calcall' in opt_methods
    has_recalcfc = any(method.startswith('recalcfc') for method in opt_methods)

    def _keep_fc(method: str) -> bool:
        if method == 'calcfc':
            return not (has_calcall or has_recalcfc)
        if method.startswith('recalcfc'):
            return not has_calcall
        return True

    return [method for method in opt_methods if _keep_fc(method)]


_MAXCYCLE_OPTION = re.compile(rf'maxcycle=({GAUSSIAN_MAXCYC_VALUE_PATTERN})', re.IGNORECASE)


def is_maxcycle_option(option: str) -> bool:
    """
    Check whether an ``opt`` option is a ``maxcycle=...`` option, in any letter case.

    Args:
        option (str): The route option.

    Returns:
        bool: Whether the option starts with ``maxcycle=``.
    """
    return option.lower().startswith('maxcycle=')


def get_maxcycle_value(option: str) -> int | None:
    """
    Get the cycle limit of a ``maxcycle=N`` option, in any letter case.

    Args:
        option (str): The route option.

    Returns:
        int | None: ``N`` if it is written as plain decimal digits without a sign, underscore or leading zero,
                    otherwise ``None``.
    """
    match = _MAXCYCLE_OPTION.fullmatch(option)
    return int(match.group(1)) if match else None


def _normalize_options(options) -> tuple[str, ...]:
    """
    Split route options on commas, strip them, drop the empty ones and de-duplicate them, in sorted order.

    Args:
        options: The route options, each of which may hold several comma-separated options.

    Returns:
        tuple[str, ...]: The sorted unique options.
    """
    parts = {part.strip() for option in options for part in str(option).split(',')}
    return tuple(sorted(part for part in parts if part))


@dataclasses.dataclass(frozen=True, kw_only=True)
class GaussianRemedies(ESSRemedies):
    """
    The route remedies of a Gaussian job, in the form the Gaussian adapter renders them.

    The option groups (``opt``, ``scf``, ``irc``) are stored sorted and de-duplicated, which is the order the
    adapter writes them in. A field left at its default requests no remedy.

    Attributes:
        opt (tuple[str, ...]): The options of the ``opt=(...)`` keyword, e.g. ``cartesian``, ``maxcycle=200``,
                               ``recalcfc=5`` and ``calcall``.
        opt_max_cycles (int | None): The ``maxcycle`` the adapter gives a transition state or fine optimization.
                                     ``None`` leaves the adapter default of 100. A ``maxcycle=N`` option of ``opt``
                                     must equal it.
        opt_tight (bool): Whether a fine optimization keeps ``opt=tight``.
        scf (tuple[str, ...]): The options of the ``scf=(...)`` keyword, e.g. ``qc``, ``CDIIS`` and ``NDamp=30``.
        xqc_allowed (bool): Whether the adapter writes the quadratic-convergence option ``qc`` as ``xqc``.
        irc (tuple[str, ...]): The options of the ``irc=(...)`` keyword, e.g. ``maxcycle=200`` and ``LQA``.
        guess (str | None): The ``guess=`` keyword, e.g. ``INDO``.
        two_electron_accuracy (int | None): The ``Acc2E`` exponent. ``None`` leaves the adapter default of 12.
        integration_grid (str | None): The integration grid. ``None`` leaves the adapter default of ``ultrafine``.
        cc_max_cycles (int | None): The iteration limit of a coupled-cluster, QCI, Brueckner or CI method.
        nosymm (bool): Whether the route carries ``nosymm``.
        extra_keywords (tuple[str, ...]): Route keywords that no other field represents, written as they are.
    """
    software: ClassVar[str] = 'gaussian'
    display_name: ClassVar[str] = 'Gaussian'
    opt: tuple[str, ...] = ()
    opt_max_cycles: int | None = None
    opt_tight: bool = True
    scf: tuple[str, ...] = ()
    xqc_allowed: bool = True
    irc: tuple[str, ...] = ()
    guess: str | None = None
    two_electron_accuracy: int | None = None
    integration_grid: str | None = None
    cc_max_cycles: int | None = None
    nosymm: bool = False
    extra_keywords: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """
        Validate the fields, then normalize the option groups and the extra keywords.

        Raises:
            ValueError: If a field has the wrong type (a group that is not a list or tuple of strings, a boolean
                        field that is not a bool, an integer field that is not an int, a text field that is not a
                        string), or if the ``opt`` group holds a ``maxcycle=N`` option that is not an integer or
                        that differs from ``opt_max_cycles``.
        """
        self.check_types(string_tuples=('opt', 'scf', 'irc', 'extra_keywords'),
                         bools=('opt_tight', 'xqc_allowed', 'nosymm'),
                         ints=('opt_max_cycles', 'two_electron_accuracy', 'cc_max_cycles'),
                         strings=('guess', 'integration_grid'))
        for name in ('opt', 'scf', 'irc'):
            object.__setattr__(self, name, _normalize_options(getattr(self, name)))
        extra = tuple(keyword.strip() for keyword in self.extra_keywords if keyword.strip())
        object.__setattr__(self, 'extra_keywords', extra)
        cycle_limits = set()
        for option in self.opt:
            if is_maxcycle_option(option):
                value = get_maxcycle_value(option)
                if value is None:
                    raise ValueError(f'The Gaussian remedy "opt" has the option "{option}", which is not a '
                                     f'maxcycle of plain decimal digits.')
                cycle_limits.add(value)
        if cycle_limits and cycle_limits != {self.opt_max_cycles}:
            raise ValueError(f'The maxcycle options of the Gaussian remedy "opt" {sorted(cycle_limits)} must all '
                             f'equal opt_max_cycles, which is {self.opt_max_cycles}.')

    @classmethod
    def read_field(cls, name: str, value):
        """
        Read the value of a field from its dictionary representation, see ``ESSRemedies.read_field``.

        The integration grid is read as a string.
        """
        value = super().read_field(name, value)
        if name == 'integration_grid' and value is not None:
            return str(value)
        return value


def get_gaussian_history_remedies(ess_trsh_methods: list[str]) -> dict:
    """
    Read the remedies that the troubleshooting history records as markers.

    Args:
        ess_trsh_methods (list[str]): The troubleshooting methods tried for the job.

    Returns:
        dict: The ``integration_grid`` of the first ``int=grid=`` entry (or ``None``), the largest ``cc_max_cycles``
              of the ``cc_maxcyc=`` entries (or ``None``), ``opt_tight`` (``False`` after ``no_tight``) and
              ``xqc_allowed`` (``False`` after ``no_xqc``).
    """
    methods = ess_trsh_methods or list()
    grid = next((method.split('int=grid=', 1)[1] for method in methods if method.startswith('int=grid=')), None)
    cycles = [int(method.split('=')[1]) for method in methods
              if method.startswith('cc_maxcyc=') and is_str_int(method.split('=')[1])]
    return {'integration_grid': grid,
            'cc_max_cycles': max(cycles) if cycles else None,
            'opt_tight': 'no_tight' not in methods,
            'xqc_allowed': 'no_xqc' not in methods,
            }


class GaussianTroubleshooter(ESSTroubleshooter):
    """
    Determine the status of a failed Gaussian job and apply the next remedy on the troubleshooting ladder.

    A failure that resubmission cannot fix (see ``get_gaussian_non_retryable_keyword``) is refused. Otherwise
    each remedy inspects the error keywords and the methods already attempted, and appends at most one rung of
    its own ladder to ``ess_trsh_methods``. Each remedy that applies sets whether the job could not be
    troubleshooted, so the last such remedy decides the outcome, and ``all_attempted`` is appended and the job is
    marked as not troubleshooted when the attempted methods did not change.

    The route remedies the pass derives from the attempted methods are returned as ``GaussianRemedies``, under
    ``REMEDIES_KEY`` of the trsh keyword.
    """

    conformer_trsh_levels = ('wb97xd/def2TZVP', 'apfd/def2TZVP')
    remedies_class = GaussianRemedies

    @classmethod
    def determine_status(cls,
                         *,
                         lines: list[str],
                         forward_lines: tuple[str, ...],
                         reverse_lines: tuple[str, ...],
                         species_label: str,
                         job_type: str,
                         ) -> tuple[str, list[str], str, str]:
        """
        Determine the status of a Gaussian job from the lines of its output file.
        """
        return determine_gaussian_status(forward_lines=forward_lines, reverse_lines=reverse_lines)

    def refuse(self) -> bool:
        """
        Refuse a failure that resubmission cannot fix, reporting the non-retryable keyword.

        Returns:
            bool: Whether the failure was refused.
        """
        context = self.context
        job_status = context.job_status
        non_retryable = get_gaussian_non_retryable_keyword(job_status['keywords'],
                                                           context.job_type,
                                                           context.level_of_theory.method)
        if non_retryable is None:
            return False
        self.output_errors.append(f'Error: Could not troubleshoot {context.job_type} for {context.label}! '
                                  f'Gaussian reported a non-retryable "{non_retryable}" error that resubmission '
                                  f'cannot fix for a {context.job_type} job '
                                  f'({job_status.get("error", "").strip() or "no further detail"}); ')
        logger.error(f'Could not troubleshoot {context.job_type} job in {context.software} for {context.label}: '
                     f'non-retryable "{non_retryable}" error for a {context.job_type} job. '
                     f'{job_status.get("error", "").strip()}')
        self.couldnt_trsh = True
        return True

    def apply_remedies(self) -> None:
        """
        Apply the Gaussian remedies in a fixed order, then report what was applied.

        The checkfile is removed for a basis set mismatch, for corrupt or incomplete data, and when the
        computational parameters change.
        """
        context = self.context
        job_type, software, label = context.job_type, context.software, context.label
        self.opt_options = list()
        self.scf_options = list()
        self.irc_options = list()
        self.guess = None
        self.two_electron_accuracy = None
        self.nosymm = False
        logger_phrase = f'Troubleshooting {job_type} job in {software} for {label}'
        logger_info = list()
        self.couldnt_trsh = True
        attempted_ess_trsh_methods = self.ess_trsh_methods.copy() if self.ess_trsh_methods else None

        self.remedy_checkfile()
        if self.remove_checkfile:
            logger_info.append('that failed with "Basis set data is not on the checkpoint file" by removing the '
                               'checkfile.')

        self.remedy_no_qc()
        if 'no_xqc' in self.ess_trsh_methods:
            logger_info.append('removed QC')

        self.remedy_cartesian()
        if 'cartesian' in self.opt_options:
            logger_info.append('using opt=cartesian')
        self.remedy_int_accuracy()
        if 'int=(Acc2E=14)' in self.ess_trsh_methods:
            logger_info.append('using int=(Acc2E=14)')

        self.remedy_scf()
        scf_list = [i for i in self.ess_trsh_methods if i.startswith('scf=')]
        if scf_list:
            formatted_string = f'using {scf_list[0]}'
            for i in scf_list[1:]:
                formatted_string += f', {i}'
            logger_info.append(formatted_string)

        self.remedy_inaccurate_quadrature()

        self.remedy_nosymm()
        if 'NoSymm' in self.ess_trsh_methods:
            logger_info.append('using nosymm')

        self.remedy_loose_disp()
        if 'no_tight' in self.ess_trsh_methods:
            logger_info.append('dropping opt=tight')
            logger.warning(f'The optimization of {label} dropped opt=tight after ending with unmet displacement '
                           f'criteria. If it converges, the frequencies of {label} come from a geometry converged to '
                           f'the default (not tight) criteria.')

        self.remedy_cc_maxcyc()
        cc_list = [i for i in self.ess_trsh_methods if i.startswith('cc_maxcyc=')]
        if cc_list:
            logger_info.append(f'using {cc_list[-1]}')

        self.remedy_opt_maxcycles()
        opt_list = [i for i in self.ess_trsh_methods if i.startswith('opt=')]
        if opt_list:
            formatted_string = f'using {opt_list[0]}'
            for i in opt_list[1:]:
                formatted_string += f', {i}'
            logger_info.append(formatted_string)

        self.remedy_l123()
        irc_list = [i for i in self.ess_trsh_methods if i.startswith('irc=')]
        if irc_list:
            formatted_string = f'using {irc_list[0]}'
            for i in irc_list[1:]:
                formatted_string += f', {i}'
            logger_info.append(formatted_string)

        self.remedy_memory_headroom()
        self.remedy_memory()

        if attempted_ess_trsh_methods:
            if attempted_ess_trsh_methods == self.ess_trsh_methods:
                logger.info(f'{logger_phrase} was not successful. Already attempted all possible troubleshooting '
                            f'methods. Will not troubleshoot again.')
                self.ess_trsh_methods.append("all_attempted")
                self.couldnt_trsh = True
            else:
                if logger_info:
                    logger.info(f'{logger_phrase} {", ".join(logger_info)}')
        elif logger_info:
            logger.info(f'{logger_phrase} {", ".join(logger_info)}')

        self.remedies = GaussianRemedies(opt=self.opt_options,
                                         opt_max_cycles=self.get_opt_max_cycles(),
                                         scf=self.scf_options,
                                         irc=self.irc_options,
                                         guess=self.guess,
                                         two_electron_accuracy=self.two_electron_accuracy,
                                         nosymm=self.nosymm,
                                         **get_gaussian_history_remedies(self.ess_trsh_methods))

    def emit_opt_options(self, options: list[str]) -> None:
        """
        Add options to the ``opt=(...)`` remedy of the pass, skipping those it already has.

        Args:
            options (list[str]): The options to add.
        """
        self.opt_options.extend(option for option in options if option not in self.opt_options)

    def add_scf_options(self, options: list[str]) -> None:
        """
        Add options to the ``scf=(...)`` remedy of the pass, skipping those it already has.

        Args:
            options (list[str]): The options to add.
        """
        self.scf_options.extend(option for option in options if option not in self.scf_options)

    def add_irc_options(self, options: list[str]) -> None:
        """
        Add options to the ``irc=(...)`` remedy of the pass, skipping those it already has.

        Args:
            options (list[str]): The options to add.
        """
        self.irc_options.extend(option for option in options if option not in self.irc_options)

    def get_opt_max_cycles(self) -> int | None:
        """
        Get the optimization cycle limit of the ``opt=(...)`` remedy of the pass.

        Returns:
            int | None: The value of the first ``maxcycle=N`` option, or ``None`` if there is none.
        """
        for option in self.opt_options:
            value = get_maxcycle_value(option)
            if value is not None:
                return value
        return None

    def remedy_checkfile(self) -> None:
        """
        Check if the job requires removal of the checkfile, and set ``remove_checkfile`` accordingly.
        """
        if 'CheckFile' in self.context.job_status.get('keywords', '') \
                and 'checkfile=None' not in self.ess_trsh_methods:
            self.ess_trsh_methods.append('checkfile=None')
            self.couldnt_trsh = False
            self.remove_checkfile = True
        elif 'checkfile=None' in self.ess_trsh_methods:
            self.couldnt_trsh = False
            self.remove_checkfile = True
        else:
            self.remove_checkfile = False

    def remedy_int_accuracy(self) -> None:
        """
        Check if the job requires change of 2 electron integral accuracy.
        """
        if 'int=(Acc2E=14)' not in self.ess_trsh_methods:
            self.ess_trsh_methods.append('int=(Acc2E=14)')
            self.two_electron_accuracy = 14
            self.couldnt_trsh = False
        else:
            self.two_electron_accuracy = 14
            self.couldnt_trsh = False

    def remedy_cartesian(self) -> None:
        """
        Switch an optimization to Cartesian coordinates (``opt=(cartesian)``) after an internal-coordinate failure.

        Fires for both link 103 (``InternalCoordinateError``) and link 716 (``ZMat``, an angle driven outside
        0 < x < 180), once, and carries the keyword through the later retries of the job. It applies only to the job
        types in ``GAUSSIAN_CARTESIAN_JOB_TYPES``: a job that does not optimize never gains an ``opt=`` keyword, and
        a relaxed scan (``opt=modredundant``) cannot use Cartesian coordinates. A repeated failure leaves
        ``ess_trsh_methods`` unchanged, which ``trsh_ess_job()`` reports as ``all_attempted``.
        """
        if self.context.job_type not in GAUSSIAN_CARTESIAN_JOB_TYPES:
            return
        keywords = self.context.job_status['keywords']
        if ('InternalCoordinateError' in keywords or 'ZMat' in keywords) \
                and 'cartesian' not in self.ess_trsh_methods:
            self.ess_trsh_methods.append('cartesian')
            self.emit_opt_options(['cartesian'])
            self.couldnt_trsh = False
        elif 'cartesian' in self.ess_trsh_methods and 'cartesian' not in self.opt_options:
            self.emit_opt_options(['cartesian'])
            self.couldnt_trsh = False

    def remedy_scf(self) -> None:
        """
        Advance the SCF convergence ladder by one rung, for a link 502 (``SCF``) or a link 506 or 508 (``no_xqc``)
        failure.

        The rungs, one per retry:

        1. ``scf=(qc)``, which the Gaussian adapter upgrades to ``xqc``. It is skipped once ``no_xqc`` is recorded.
        2. ``scf=(CDIIS,NDamp=30)``: CDIIS only, which implies damping, with damping for up to 30 iterations.
        3. ``scf=(NoDIIS)``, which replaces ``CDIIS`` by ``Damp`` in the route.
        4. ``guess=INDO``, which stays in the route of every later retry.
        5. ``scf=(Fermi)``, ``scf=(Noincfock)`` and ``scf=(NoVarAcc)`` together. ``NoDIIS`` is not part of the
           final set.

        A recorded ``scf=(qc)`` counts as attempted for rung 5 whether it is still active or was dropped as
        ``no_xqc``. The SCF parameters of the attempted rungs are merged into one ``scf=(...)`` keyword.
        """
        methods = self.ess_trsh_methods
        keywords = self.context.job_status['keywords']
        scf_failure = 'SCF' in keywords or 'no_xqc' in keywords
        if scf_failure and 'scf=(qc)' not in methods and 'no_xqc' not in methods:
            methods.append('scf=(qc)')
            self.couldnt_trsh = False
        elif scf_failure and 'scf=(CDIIS,NDamp=30)' not in methods:
            methods.append('scf=(CDIIS,NDamp=30)')
            self.couldnt_trsh = False
        elif scf_failure and 'scf=(NoDIIS)' not in methods:
            methods.append('scf=(NoDIIS)')
            self.couldnt_trsh = False
        elif scf_failure and 'guess=INDO' not in methods:
            methods.append('guess=INDO')
            self.couldnt_trsh = False
        elif scf_failure \
                and ('scf=(qc)' in methods or 'no_xqc' in methods) \
                and 'scf=(CDIIS,NDamp=30)' in methods and 'scf=(NoDIIS)' in methods \
                and 'scf=(Fermi)' not in methods and 'scf=(Noincfock)' not in methods \
                and 'scf=(NoVarAcc)' not in methods:
            methods.append('scf=(Fermi)')
            methods.append('scf=(Noincfock)')
            methods.append('scf=(NoVarAcc)')
            self.couldnt_trsh = False

        self.add_scf_options(get_scf_route_parameters(methods))
        if 'guess=INDO' in methods:
            self.guess = 'INDO'

    def remedy_loose_disp(self) -> None:
        """
        Drop ``opt=tight`` after an optimization ran out of cycles on its displacement criteria alone.

        A ``DispUnconverged`` failure (see ``_disp_only_unconverged``) has forces near their threshold while the
        displacement criteria stay unmet. The remedy is recorded as ``no_tight``, which the remedies carry as
        ``opt_tight=False`` so that the Gaussian adapter omits ``tight`` while keeping the integration grid.
        """
        if 'DispUnconverged' in self.context.job_status['keywords'] and 'no_tight' not in self.ess_trsh_methods:
            self.ess_trsh_methods.append('no_tight')
            self.couldnt_trsh = False

    def remedy_cc_maxcyc(self) -> None:
        """
        Raise the coupled-cluster iteration limit after the amplitude equations failed to converge (link 913).

        The remedy is recorded as ``cc_maxcyc=N`` with N from ``CC_MAXCYC_LADDER``, and the remedies carry the largest
        recorded N as ``cc_max_cycles``. The Gaussian adapter writes it as ``MaxCyc=N`` in the method's option list
        (e.g., ``ccsd(t,maxcyc=100)``) or, for a composite method, as a ``ccsd=(maxcyc=N)`` or ``qcisd=(maxcyc=N)``
        route keyword. It applies to any job type. A method that takes no
        iteration limit, or whose limit is at or above the last rung, is refused before this remedy runs, see
        ``get_gaussian_non_retryable_keyword``. A ``MaxCyc`` option of the level's method removes the rungs that are
        not above it.
        """
        if 'CCMaxCycles' in self.context.job_status['keywords']:
            for cycles in get_gaussian_cc_maxcyc_rungs(self.context.level_of_theory.method):
                if f'cc_maxcyc={cycles}' not in self.ess_trsh_methods:
                    self.ess_trsh_methods.append(f'cc_maxcyc={cycles}')
                    self.couldnt_trsh = False
                    break

    def remedy_nosymm(self) -> None:
        """
        Check if the job requires change of nosymm.
        """
        if 'NoSymm' in self.context.job_status['keywords'] and 'NoSymm' not in self.ess_trsh_methods:
            self.ess_trsh_methods.append('NoSymm')
            self.nosymm = True
            self.couldnt_trsh = False
        elif not self.nosymm and any('NoSymm' in keyword for keyword in self.ess_trsh_methods):
            self.nosymm = True
            self.couldnt_trsh = False

    def remedy_opt_maxcycles(self) -> None:
        """
        Escalate the remedy for an optimization that ran out of cycles (``MaxOptCycles``) or stopped without
        converging (``Unconverged``), one rung per retry. The ladder applies only to the job types in
        ``GAUSSIAN_OPT_JOB_TYPES``, so a job that does not optimize never gains an ``opt=`` keyword.

        The rungs:

        1. ``opt=(maxcycle=200)``, for ``MaxOptCycles`` only.
        2. ``opt=(cartesian)``, for a fine TS optimization of a job type in ``GAUSSIAN_CARTESIAN_JOB_TYPES``.
        3. ``opt=(recalcfc=5)``, which recomputes the Hessian every five steps.
        4. ``opt=(calcall)``, which recomputes the Hessian at every step.

        Rungs 3 and 4 are skipped for methods without analytic second derivatives
        (``gaussian_method_has_analytic_hessian``), for which the adapter requests no ``calcfc``, and the Hessian
        options of earlier attempts are dropped when the attempted rungs are merged into a single ``opt=(...)``
        keyword. The merged options of the attempted rungs are the ``opt`` remedy of every pass whose job type the
        ladder applies to, whatever the error of that pass.
        """
        context = self.context
        methods = self.ess_trsh_methods
        opt_pattern = r"opt=\((.*?)\)"
        ladder_applies = context.job_type in GAUSSIAN_OPT_JOB_TYPES
        cartesian_applies = context.job_type in GAUSSIAN_CARTESIAN_JOB_TYPES
        recompute_hessian = gaussian_method_has_analytic_hessian(context.level_of_theory.method,
                                                                 context.level_of_theory.method_type)
        cycles_exceeded = 'MaxOptCycles' in context.job_status['keywords']
        stalled = cycles_exceeded or 'Unconverged' in context.job_status['keywords']
        if ladder_applies and stalled:
            if cycles_exceeded and 'opt=(maxcycle=200)' not in methods:
                methods.append('opt=(maxcycle=200)')
                self.emit_opt_options(['maxcycle=200'])
                self.couldnt_trsh = False
            elif context.is_ts and context.fine and cartesian_applies and 'cartesian' not in methods:
                methods.append('cartesian')
                self.emit_opt_options(['cartesian'])
                self.couldnt_trsh = False
            elif recompute_hessian and 'opt=(recalcfc=5)' not in methods:
                methods.append('opt=(recalcfc=5)')
                self.emit_opt_options(['recalcfc=5'])
                self.couldnt_trsh = False
            elif recompute_hessian and 'opt=(calcall)' not in methods:
                methods.append('opt=(calcall)')
                self.emit_opt_options(['calcall'])
                self.couldnt_trsh = False

        if ladder_applies and any('opt' in keyword for keyword in methods):
            opt_list = [match for element in methods for match in re.findall(opt_pattern, element)]
            if cartesian_applies and 'cartesian' in methods and 'cartesian' not in opt_list:
                opt_list.insert(0, 'cartesian')
            if opt_list:
                self.opt_options = prioritize_opt_methods(opt_list, analytic_hessian=recompute_hessian)

    def remedy_inaccurate_quadrature(self) -> None:
        """
        Check if the job requires change of inaccurate quadrature.

        The integral is not accurate enough under DFT calculations with some basis sets. Gaussian automatically
        reduces the integration grid at the beginning of the calculation to speed it up, which risks an SCF that does
        not converge when diffuse functions are used.

        The rungs, one per retry:

        1. ``int=grid=300590``.
        2. ``scf=(NoVarAcc)``.
        3. ``guess=INDO``, which changes the convergence method.
        """
        methods = self.ess_trsh_methods
        if 'InaccurateQuadrature' in self.context.job_status['keywords'] and 'int=grid=300590' not in methods:
            methods.append('int=grid=300590')
            self.couldnt_trsh = False
        elif 'InaccurateQuadrature' in self.context.job_status['keywords'] \
                and 'int=grid=300590' in methods and 'scf=(NoVarAcc)' not in methods:
            methods.append('scf=(NoVarAcc)')
            self.couldnt_trsh = False
        elif 'InaccurateQuadrature' in self.context.job_status['keywords'] \
                and 'int=grid=300590' in methods and 'scf=(NoVarAcc)' in methods and 'guess=INDO' not in methods:
            methods.append('guess=INDO')
            self.guess = 'INDO'
            self.couldnt_trsh = False
        self.add_scf_options(get_scf_route_parameters(methods))

    def remedy_l123(self) -> None:
        """
        When a job fails with an l123.exe error, there are two possible solutions based upon the error message:

        1. A Delta-X issue: adjust the maxcycle of the IRC job, and if that fails, change the algorithm to LQA.
        2. A GS2 optimization failure: change the algorithm to LQA.

        The LQA rung is skipped for a method without an analytic Hessian (``gaussian_method_has_analytic_hessian``),
        and an ``LQA`` already in the attempted methods is left out of the merged ``irc=(...)`` keyword. A method that
        is not given is taken to have an analytic Hessian.
        """
        methods = self.ess_trsh_methods
        keywords = self.context.job_status['keywords']
        irc_pattern = r"irc=\((.*?)\)"
        level_of_theory = self.context.level_of_theory
        lqa_applies = not level_of_theory.method \
            or gaussian_method_has_analytic_hessian(level_of_theory.method, level_of_theory.method_type)
        if 'DeltaX' in keywords and 'irc=(maxcycle=200)' not in methods:
            methods.append('irc=(maxcycle=200)')
            self.add_irc_options(['maxcycle=200'])
            self.couldnt_trsh = False
        elif lqa_applies and 'DeltaX' in keywords and 'irc=(LQA)' not in methods:
            methods.append('irc=(LQA)')
            self.add_irc_options(['LQA'])
            self.couldnt_trsh = False
        elif lqa_applies and 'GS2Opt' in keywords and 'irc=(LQA)' not in methods:
            methods.append('irc=(LQA)')
            self.add_irc_options(['LQA'])
            self.couldnt_trsh = False

        if any('irc' in keyword for keyword in methods):
            irc_options = [match for element in methods for match in re.findall(irc_pattern, element)]
            if not lqa_applies:
                irc_options = [option for option in irc_options if option != 'LQA']
            self.add_irc_options(irc_options)

    def remedy_no_qc(self) -> None:
        """
        Record that the quadratically convergent SCF step failed after Gaussian terminated in link 508, or that the
        restricted open-shell SCF failed after it terminated in link 506.

        Gaussian runs link 508 for ``scf=(qc)``, ``xqc`` and ``yqc``, and after a failed link 502. Link 506 is the
        restricted open-shell SCF, which the Gaussian adapter requests with ``use=L506`` in place of ``qc``. The
        failure is recorded once as ``no_xqc``, and an active ``scf=(qc)`` is removed from the attempted methods.
        The SCF ladder (``remedy_scf``) then continues from its next rung with a route that carries no
        ``qc``/``xqc``, and the remedies carry ``xqc_allowed=False`` so that the Gaussian adapter does not upgrade
        ``qc`` to ``xqc``.
        """
        if 'no_xqc' in self.context.job_status['keywords']:
            if 'scf=(qc)' in self.ess_trsh_methods:
                self.ess_trsh_methods.remove('scf=(qc)')
            if 'no_xqc' not in self.ess_trsh_methods:
                self.ess_trsh_methods.append('no_xqc')
            self.couldnt_trsh = False

    def remedy_memory_headroom(self) -> None:
        """
        Handle Gaussian running out of memory within an already-granted queue allocation (a galloc or malloc
        failure).

        The queue reservation (``memory_gb``) is held constant, and Gaussian gets more headroom by stepping down
        the ``%mem`` fraction along the ladder ``gaussian_memory_headroom_fractions``. When the ladder is exhausted
        the failure is reported and the job cannot be troubleshooted.
        """
        context = self.context
        if 'GaussianMemoryAllocation' in context.job_status['keywords'] and context.server is not None:
            current_fraction = get_memory_headroom_fraction(self.ess_trsh_methods)
            fraction_index = gaussian_memory_headroom_fractions.index(current_fraction) \
                if current_fraction in gaussian_memory_headroom_fractions else 0
            if fraction_index + 1 < len(gaussian_memory_headroom_fractions):
                next_fraction = gaussian_memory_headroom_fractions[fraction_index + 1]
                self.couldnt_trsh = False
                self.ess_trsh_methods.append(f'memory_headroom_{next_fraction}')
                logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {context.label} by '
                            f'holding the memory request constant at {context.memory_gb} GB and giving Gaussian more '
                            f'headroom: reducing the %mem fraction from {current_fraction} to {next_fraction}.')
            else:
                self.couldnt_trsh = True
                self.output_errors.append(
                    f'Error: Could not troubleshoot {context.job_type} for {context.label}! Gaussian could not '
                    f'allocate memory within its allocation even at the lowest %mem headroom fraction '
                    f'({gaussian_memory_headroom_fractions[-1]}). Consider raising job_total_memory_gb, using a '
                    f'node with more memory per core, or reducing the job cost (e.g., a smaller basis set or '
                    f'fewer cores); ')
                logger.error(f'Could not troubleshoot {context.job_type} job in {context.software} for '
                             f'{context.label}. Gaussian could not allocate memory within its allocation even at '
                             f'the lowest %mem headroom fraction ({gaussian_memory_headroom_fractions[-1]}).')

    def remedy_memory(self) -> None:
        """
        Increase the job memory after a ``Memory`` failure, unless the message says the request was too high.

        The new memory is the amount Gaussian asked for, or twice the current memory, capped at the node memory
        times ``job_max_server_node_memory_allocation``. The node memory is the ``memory`` entry of the server,
        which is 64 GB when it is not specified. The job cannot be troubleshooted when the request exceeds
        the cap, or when no memory within the cap raises the ``%mem`` of the input.
        """
        context = self.context
        job_status = context.job_status
        memory_gb = context.memory_gb
        if 'Memory' in job_status['keywords'] and 'too high' not in job_status['error'] and context.server is not None:
            self.couldnt_trsh = False
            max_mem = self.node_memory_gb
            max_mem_allocation = max_mem * default_job_settings.get('job_max_server_node_memory_allocation', 0.95)
            requested_memory_gb = get_gaussian_requested_memory_gb(job_status['error'], self.ess_trsh_methods,
                                                                  max_mem_allocation)
            if requested_memory_gb is not None and requested_memory_gb > max_mem_allocation:
                self.couldnt_trsh = True
                self.output_errors.append(
                    f'Error: Could not troubleshoot {context.job_type} for {context.label}! Gaussian requires about '
                    f'{requested_memory_gb} GB of queue memory for this step, above the configured node-memory cap '
                    f'({max_mem_allocation:.2f} GB total allocation). Use a higher-memory node or lower the job '
                    f'cost; '
                )
                logger.error(f'Could not troubleshoot {context.job_type} job in {context.software} for '
                             f'{context.label}. Gaussian requires about {requested_memory_gb} GB, above the '
                             f'node-memory cap ({max_mem_allocation:.2f} GB).')
            else:
                self.memory = cap_gaussian_memory_gb(memory_gb * 2, max_mem_allocation)
                if requested_memory_gb is not None and gaussian_memory_raises_input_memory(
                        memory_gb, requested_memory_gb, max_mem_allocation, self.ess_trsh_methods):
                    self.memory = requested_memory_gb
                if gaussian_memory_raises_input_memory(
                        memory_gb, self.memory, max_mem_allocation, self.ess_trsh_methods):
                    logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {context.label} '
                                f'using more memory: {self.memory} GB instead of {memory_gb} GB')
                    self.ess_trsh_methods.append('memory')
                else:
                    self.couldnt_trsh = True
                    self.output_errors.append(
                        f'Error: Could not troubleshoot {context.job_type} for {context.label}! Gaussian exhausted '
                        f'the memory of a {memory_gb:.2f} GB job, and no job within the configured node-memory cap '
                        f'({max_mem_allocation:.2f} GB total allocation) would give it more while still reserving '
                        f'scheduler headroom. Use a higher-memory node or lower the job cost; '
                    )
                    logger.error(
                        f'Could not troubleshoot {context.job_type} job in {context.software} for {context.label}. '
                        f'No job within the configured node-memory cap ({max_mem_allocation:.2f} GB total '
                        f'allocation) would give Gaussian more memory than this {memory_gb:.2f} GB job did while '
                        f'still preserving its headroom.'
                    )


register_ess_troubleshooter('gaussian', GaussianTroubleshooter)
