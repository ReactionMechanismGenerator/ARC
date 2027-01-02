"""
Status determination and troubleshooting of Q-Chem jobs
"""

import dataclasses
import re
from typing import ClassVar

from arc.common import get_logger, is_str_int
from arc.exceptions import SpeciesError
from arc.job.trsh.base import (ESSRemedies,
                               ESSTroubleshooter,
                               register_ess_troubleshooter,
                               )
from arc.level import Level
from arc.parser.adapters.qchem import (QCHEM_JOB_HEADER_PATTERN,
                                       QCHEM_OPT_CONVERGED_LINE,
                                       QCHEM_OPT_JOBTYPE_PATTERN,
                                       read_last_opt_step,
                                       )

logger = get_logger()

QCHEM_INPUT_ERROR_MARKERS = ('Illegal rem input',)
QCHEM_BENIGN_ERROR_MARKERS = ('DIIS', 'gprntSymmMtrx', 'Relative error', 'zonesort')

QCHEM_TRSH_OPT_CYCLES = 200
QCHEM_TRSH_SCF_CYCLES = 200
QCHEM_TRSH_THRESH = 14
QCHEM_TRSH_HESSIAN_RECOMPUTE_CYCLES = 5
QCHEM_TRSH_MEMORY_FACTOR = 2
QCHEM_MIN_JOB_MEMORY_GB = 2

QCHEM_SCF_ALGORITHM_MARKER = 'scf_algorithm='
QCHEM_SCF_GUESS_MARKER = 'scf_guess=SAP'
QCHEM_THRESH_MARKER = f'thresh={QCHEM_TRSH_THRESH}'
QCHEM_INCDFT_MARKER = 'incdft=false'
QCHEM_OPT_CYCLES_MARKER = 'geom_opt_max_cycles='
QCHEM_EXACT_HESSIAN_MARKER = 'initial_hessian=exact'
QCHEM_CARTESIAN_MARKER = 'coordinates=cartesian'
QCHEM_TS_RESTART_MARKER = 'restart=last_geometry'

QCHEM_TS_RESTART_JOB_TYPES = ('conf_opt', 'opt', 'optfreq')
QCHEM_TS_RESTART_GRADIENT_FACTOR = 10
QCHEM_MAX_TS_RESTARTS = 2

QCHEM_SCF_RUNGS = (f'{QCHEM_SCF_ALGORITHM_MARKER}DIIS_GDM',
                   f'{QCHEM_SCF_ALGORITHM_MARKER}ADIIS_DIIS',
                   f'{QCHEM_SCF_ALGORITHM_MARKER}LS_DIIS',
                   QCHEM_SCF_GUESS_MARKER,
                   QCHEM_THRESH_MARKER,
                   )
QCHEM_LEGACY_MARKERS = {f'{QCHEM_SCF_ALGORITHM_MARKER}DIIS_GDM': 'DIIS_GDM',
                        f'{QCHEM_OPT_CYCLES_MARKER}{QCHEM_TRSH_OPT_CYCLES}': 'max_cycles',
                        }
QCHEM_LEGACY_SYMMETRY_MARKER = 'SYM_IGNORE'
QCHEM_LEGACY_SCF_CYCLES = 1000
QCHEM_LEGACY_SYMMETRY_SCF_CYCLES = 250
QCHEM_LEGACY_OPT_CYCLES = 250

QCHEM_GEOM_OPT_SECTION = '$GEOM_OPT'
QCHEM_LIBOPT3_DRIVER_EXCLUSIONS = ('OPTIMIZE',)
QCHEM_TS_JOBTYPE_PATTERN = re.compile(r'^\s*jobtype\s*=?\s*ts\s*(!.*)?$', re.IGNORECASE)
QCHEM_TS_CONVERGED_LINE = 'TRANSITION STATE CONVERGED'
QCHEM_CYCLE_LIMIT_LINES = ('MAXIMUM OPTIMIZATION CYCLES REACHED',
                           'Optimization reached max iterations and did not reach convergence criteria')

QCHEM_DFT_WITHOUT_ANALYTIC_HESSIAN_PATTERN = re.compile(r'(^|[-_])nl$|b2plyp|b2gp|dsd|xdh|pwpb95|\(2\)|-2$|'
                                                        r'pbe0-?dh|qidh|ptpss|xyg3|xygj-?os')


def get_user_rem_settings(args: dict) -> dict[str, str]:
    """
    Get the ``$rem`` variables that the user sets in the ``keyword`` and ``block`` arguments, with their values. The
    ``scan_trsh`` entry of the ``keyword`` argument holds the internal coordinates that the troubleshooting of a rotor
    scan freezes, not ``$rem`` variables, and is not read.

    Args:
        args (dict): The job arguments.

    Returns:
        dict[str, str]: The upper-case variable name of each line of the keyword and block texts, which is the first
                        word of the line up to a ``=`` if the line is of the form ``NAME=VALUE``, mapped to the rest
                        of the line in upper case. A line that opens a section (``$geom_opt``) is a name with an
                        empty value.
    """
    settings = dict()
    for arg_type in ('keyword', 'block'):
        for key, text in ((args or dict()).get(arg_type) or dict()).items():
            if arg_type == 'keyword' and key == 'scan_trsh':
                continue
            for line in str(text).splitlines():
                tokens = line.replace('=', ' = ', 1).split()
                if tokens:
                    settings[tokens[0].upper()] = ' '.join(token for token in tokens[1:] if token != '=').upper()
    return settings


def select_qchem_remedies(remedies: 'QChemRemedies',
                          user_settings: dict[str, str],
                          has_constraints: bool = False,
                          ) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    """
    Select the remedies that reach the input of a job: a remedy for a variable that the user sets does not, the
    ``$geom_opt`` remedies do not for a job with constraints or with the ``OPTIMIZE`` optimization driver, and
    ``SCF_GUESS`` does not if the user sets ``GEN_SCFMAN``.

    Args:
        remedies (QChemRemedies): The remedies.
        user_settings (dict[str, str]): The ``$rem`` variables the user sets, see ``get_user_rem_settings``.
        has_constraints (bool, optional): Whether the job has constraints.

    Returns:
        tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]
            - The ``$rem`` variables, as names and values.
            - The ``$geom_opt`` variables, as names and values.
            - A description of each remedy that does not reach the input.
    """
    rem, geom_opt, suppressed = list(), list(), list()
    for name, value in remedies.get_rem_variables():
        if name in user_settings:
            suppressed.append(f'"{name} {value}", since the user sets {name}')
        elif name == 'SCF_GUESS' and 'GEN_SCFMAN' in user_settings:
            suppressed.append(f'"{name} {value}", since the user sets GEN_SCFMAN')
        else:
            rem.append((name, value))
    for name, value in remedies.get_geom_opt_variables():
        if has_constraints:
            suppressed.append(f'"{name} {value}" of $geom_opt, since the job has constraints')
        elif user_settings.get('GEOM_OPT_DRIVER') in QCHEM_LIBOPT3_DRIVER_EXCLUSIONS:
            suppressed.append(f'"{name} {value}" of $geom_opt, since the user sets GEOM_OPT_DRIVER OPTIMIZE')
        elif name in user_settings or (name == 'MAXITER' and 'GEOM_OPT_MAX_CYCLES' in user_settings):
            suppressed.append(f'"{name} {value}" of $geom_opt, since the user sets it')
        else:
            geom_opt.append((name, value))
    return rem, geom_opt, suppressed


def determine_qchem_status(reverse_lines: tuple[str, ...],
                           species_label: str,
                           job_type: str,
                           ) -> tuple[str, list[str], str, str]:
    """
    Determine the status of a Q-Chem job from the lines of its output file.

    A job that optimizes a geometry (``opt``, ``conf_opt``, ``ts`` and ``optfreq``) is ``done`` only if the output
    holds the block that its optimizer prints on success: ``OPTIMIZATION CONVERGED`` for a minimization, and, for a
    transition state search (a job of type ``ts`` or an input echoed in the output with ``JOBTYPE ts``, in any case,
    with or without an equals sign and with a trailing ``!`` comment), ``TRANSITION STATE CONVERGED``, which LIBOPT3
    prints instead of the former, or ``OPTIMIZATION CONVERGED``, which the earlier optimizer prints for a transition
    state search. An output that ends normally without it is a ``MaxOptCycles`` failure, with the last
    ``Final energy is`` line, if there is one, as its parsed line. For every
    job that optimizes a geometry, and for a ``scan`` job, which minimizes at each point, either cycle limit message
    (the ``MAXIMUM OPTIMIZATION CYCLES REACHED`` of the earlier optimizer and the ``Optimization reached max
    iterations`` error of LIBOPT3) is a ``MaxOptCycles`` failure, although the closing banner may follow it, and the
    scan continues past the closing banner. The whole output is read, since the only job of an ``optfreq`` input that
    optimizes is the first, and its frequency job echoes ``JOBTYPE freq``. A line that merely contains ``error`` does
    not classify the failure, it is returned as the parsed line of an unknown failure.

    An output of an input of more than one job (``@@@``, e.g., ``optfreq`` and ``irc``) has a ``Running Job k of n``
    line before each job. Such an output is ``done`` only if the closing banner is the one of the last job: an output
    that stops before the last job started, or while it runs, is not ``done`` although the banner of an earlier job
    is in it. A ``scan`` job that runs as a chain of constrained ``opt`` jobs, one per grid point (an input that
    echoes ``JOBTYPE opt``), is ``done`` only if every one of its jobs converged its optimization: Q-Chem runs the
    next job after a job that failed, so a chain with fewer ``OPTIMIZATION CONVERGED`` blocks than jobs, which is not
    otherwise classified, is a ``MaxOptCycles`` failure, as is an optimization job that ends normally without one.

    Args:
        reverse_lines (tuple[str, ...]): The lines of the ESS output file, in reverse order.
        species_label (str): The species label.
        job_type (str): The job type (e.g., 'opt, 'freq', 'ts', 'sp').

    Raises:
        SpeciesError: If Q-Chem reports an invalid charge and multiplicity combination.

    Returns: tuple[str, list[str], str, str]
        - The status. Either 'done' or 'errored'.
        - The standardized error keywords.
        - A description of the error.
        - The parsed line from the ESS output file indicating the error.
    """
    keywords, error, line = list(), '', ''
    done = False
    converged = False
    optimizes = 'opt' in job_type or 'ts' in job_type
    limited = optimizes or job_type == 'scan'
    opt_chain = job_type == 'scan' \
        and any(QCHEM_OPT_JOBTYPE_PATTERN.match(echoed_line) for echoed_line in reverse_lines)
    ts_search = 'ts' in job_type or any(QCHEM_TS_JOBTYPE_PATTERN.match(echoed_line) for echoed_line in reverse_lines)
    converged_lines = (QCHEM_TS_CONVERGED_LINE, QCHEM_OPT_CONVERGED_LINE) if ts_search else (QCHEM_OPT_CONVERGED_LINE,)
    generic_error_line, last_energy_line = '', ''
    last_job_end = next((i for i, header_line in enumerate(reverse_lines)
                         if QCHEM_JOB_HEADER_PATTERN.match(header_line)), None)
    if last_job_end is None:
        last_job_end = len(reverse_lines)
        unfinished, number_of_jobs = False, 1
    else:
        header = QCHEM_JOB_HEADER_PATTERN.match(reverse_lines[last_job_end])
        unfinished, number_of_jobs = int(header.group(1)) < int(header.group(2)), int(header.group(2))
    for i, line in enumerate(reverse_lines):
        if 'Thank you very much for using Q-Chem' in line:
            if i > last_job_end or unfinished:
                continue
            done = True
            if not limited:
                break
        elif 'SCF failed' in line:
            keywords = ['SCF']
            error = 'SCF failed'
            break
        elif 'Invalid charge/multiplicity combination' in line:
            raise SpeciesError(f'The multiplicity and charge combination for species '
                               f'{species_label} are wrong.')
        elif any(marker in line for marker in QCHEM_INPUT_ERROR_MARKERS):
            keywords = ['InputError']
            error = line.strip()
            break
        elif 'error' in line.lower() and not generic_error_line \
                and not any(marker in line for marker in QCHEM_BENIGN_ERROR_MARKERS):
            generic_error_line = line
        if limited and any(limit_line in line for limit_line in QCHEM_CYCLE_LIMIT_LINES):
            keywords = ['MaxOptCycles']
            error = 'Maximum optimization cycles reached.'
            break
        elif optimizes and done and any(converged_line in line for converged_line in converged_lines):
            converged = True
            break
        elif not last_energy_line and 'Final energy is' in line:
            last_energy_line = line
    if keywords:
        return 'errored', keywords, error, line
    if done and optimizes and not converged:
        return 'errored', ['MaxOptCycles'], 'Maximum optimization cycles reached.', last_energy_line or line
    if done and opt_chain \
            and sum(QCHEM_OPT_CONVERGED_LINE in output_line for output_line in reverse_lines) < number_of_jobs:
        return 'errored', ['MaxOptCycles'], 'Maximum optimization cycles reached.', last_energy_line or line
    if done:
        return 'done', list(), '', ''
    return 'errored', ['Unknown'], 'QChem job terminated for an unknown reason.', generic_error_line or line


def get_qchem_ts_restart_xyz(log_path: str) -> dict | None:
    """
    Read the geometry that a transition state optimization which ran out of cycles restarts from: the geometry of its
    last step, if the maximum gradient there is at most ``QCHEM_TS_RESTART_GRADIENT_FACTOR`` times the convergence
    limit that the output prints next to it.

    Args:
        log_path (str): The path to the output file of the failed job.

    Returns:
        dict | None: The geometry, or ``None`` if the gradient is larger or the output does not report a step.
    """
    step = read_last_opt_step(log_path)
    if step is None:
        return None
    xyz, gradient, limit = step
    return xyz if gradient <= QCHEM_TS_RESTART_GRADIENT_FACTOR * limit else None


def qchem_method_has_analytic_hessian(level: Level) -> bool:
    """
    Determine whether Q-Chem 6.1 computes an analytic nuclear Hessian at a level of theory.

    Q-Chem lists analytic Hessians for HF and DFT, including the VV10 functionals, and none for RI-MP2, coupled
    cluster, EOM or ADC. A DFT method with a ``-NL`` non-local correlation, and the double hybrids (B2PLYP, DSD,
    XYG3, XYGJ-OS, among others), have none.

    Args:
        level (Level): The level of theory.

    Returns:
        bool: Whether the method has an analytic Hessian.
    """
    method = (level.method or '').lower()
    if method == 'hf':
        return True
    return level.method_type == 'dft' and QCHEM_DFT_WITHOUT_ANALYTIC_HESSIAN_PATTERN.search(method) is None


def is_qchem_ts_restart(ess_trsh_methods: list[str]) -> bool:
    """
    Check whether the last job that a troubleshooting history describes starts from a restart geometry: the history
    has a restart, and no rung of the geometry ladder, which starts from the original guess, was attempted after it.

    Args:
        ess_trsh_methods (list[str]): The troubleshooting methods tried for the job.

    Returns:
        bool: Whether the job starts from a restart geometry.
    """
    for method in reversed(ess_trsh_methods or list()):
        if method == QCHEM_TS_RESTART_MARKER:
            return True
        if method.startswith(QCHEM_OPT_CYCLES_MARKER) or method in (QCHEM_EXACT_HESSIAN_MARKER,
                                                                    QCHEM_CARTESIAN_MARKER):
            return False
    return False


def get_qchem_history_remedies(ess_trsh_methods: list[str]) -> dict:
    """
    Read the remedies that the troubleshooting history records as markers.

    Every remedy that was attempted persists, whatever failure it was attempted for, and the cycle limits only go up.
    A history of an earlier version of ARC is read for its ``DIIS_GDM``, ``max_cycles`` and ``SYM_IGNORE`` markers,
    with the cycle limits those versions requested (1000 SCF cycles for ``DIIS_GDM``, 250 for ``SYM_IGNORE``, 250
    optimization cycles for ``max_cycles``); ``SYM_IGNORE`` is read as ``POINT_GROUP_SYMMETRY FALSE``. The marker of a
    restart from the last geometry requests no remedy, since the remedies of a restart end with it, see
    ``is_qchem_ts_restart``.

    Args:
        ess_trsh_methods (list[str]): The troubleshooting methods tried for the job.

    Returns:
        dict: The fields of ``QChemRemedies`` that the history requests.
    """
    methods = ess_trsh_methods or list()
    remedies = dict()
    attempted = [rung for rung, marker in enumerate(QCHEM_SCF_RUNGS)
                 if marker in methods or QCHEM_LEGACY_MARKERS.get(marker) in methods]
    if attempted:
        highest = max(attempted)
        remedies['scf_algorithm'] = {0: 'DIIS_GDM', 1: 'ADIIS_DIIS', 2: 'LS_DIIS'}.get(highest, 'DIIS_GDM')
        remedies['max_scf_cycles'] = QCHEM_LEGACY_SCF_CYCLES if 'DIIS_GDM' in methods else QCHEM_TRSH_SCF_CYCLES
    if QCHEM_LEGACY_SYMMETRY_MARKER in methods:
        remedies['ignore_symmetry'] = True
        remedies.setdefault('scf_algorithm', 'DIIS_GDM')
        remedies['max_scf_cycles'] = max(remedies.get('max_scf_cycles', 0), QCHEM_LEGACY_SYMMETRY_SCF_CYCLES)
    if QCHEM_SCF_GUESS_MARKER in methods:
        remedies['scf_guess'] = 'SAP'
    if QCHEM_THRESH_MARKER in methods:
        remedies['thresh'] = QCHEM_TRSH_THRESH
    if QCHEM_INCDFT_MARKER in methods:
        remedies['incdft'] = False
    cycles = [int(method[len(QCHEM_OPT_CYCLES_MARKER):]) for method in methods
              if method.startswith(QCHEM_OPT_CYCLES_MARKER) and is_str_int(method[len(QCHEM_OPT_CYCLES_MARKER):])]
    if 'max_cycles' in methods:
        cycles.append(QCHEM_LEGACY_OPT_CYCLES)
    if cycles:
        remedies['geom_opt_max_cycles'] = max(cycles)
    if QCHEM_EXACT_HESSIAN_MARKER in methods:
        remedies['geom_opt_initial_hessian'] = 'EXACT'
        remedies['geom_opt_recompute_hessian_cycles'] = QCHEM_TRSH_HESSIAN_RECOMPUTE_CYCLES
    if QCHEM_CARTESIAN_MARKER in methods:
        remedies['geom_opt_coordinates'] = 'CARTESIAN'
    return remedies


@dataclasses.dataclass(frozen=True, kw_only=True)
class QChemRemedies(ESSRemedies):
    """
    The ``$rem`` and ``$geom_opt`` remedies of a Q-Chem job, in the form the Q-Chem adapter renders them.

    A field left at its default requests no remedy. The defaults of Q-Chem 6.1 are 50 for ``GEOM_OPT_MAX_CYCLES`` and
    ``MAX_SCF_CYCLES``, ``DIIS`` for ``SCF_ALGORITHM``, ``SAD`` (``AUTOSAD`` for a general basis set) for
    ``SCF_GUESS``, 10 for ``THRESH`` in an optimization, and ``TRUE`` for ``INCDFT``. The ``$geom_opt`` section
    applies to the LIBOPT3 optimization driver.

    Attributes:
        geom_opt_max_cycles (int | None): The ``GEOM_OPT_MAX_CYCLES`` of the optimization, rendered together with
                                          the ``MAXITER`` of ``$geom_opt``.
        scf_algorithm (str | None): The ``SCF_ALGORITHM``, stored in upper case.
        max_scf_cycles (int | None): The ``MAX_SCF_CYCLES``.
        scf_guess (str | None): The ``SCF_GUESS``, stored in upper case.
        incdft (bool): Whether the incremental DFT procedure is used, rendered as ``INCDFT FALSE`` if it is not.
        thresh (int | None): The ``THRESH`` integral threshold, at most 14.
        geom_opt_initial_hessian (str | None): The ``INITIAL_HESSIAN`` of ``$geom_opt``, stored in upper case.
        geom_opt_recompute_hessian_cycles (int | None): The ``RECOMPUTE_HESSIAN_CYCLES`` of ``$geom_opt``, which is
                                                         rendered together with ``RECOMPUTE_HESSIAN RECOMPUTE``.
        geom_opt_coordinates (str | None): The ``COORDINATES`` of ``$geom_opt``, stored in upper case.
        ignore_symmetry (bool): Whether symmetry is turned off in all modules, rendered as
                                ``POINT_GROUP_SYMMETRY FALSE``: the point group is set to C1 and the coordinates
                                are not altered from the input. Only the remedies of earlier versions of ARC set
                                it.
    """
    software: ClassVar[str] = 'qchem'
    display_name: ClassVar[str] = 'Q-Chem'
    geom_opt_max_cycles: int | None = None
    scf_algorithm: str | None = None
    max_scf_cycles: int | None = None
    scf_guess: str | None = None
    incdft: bool = True
    thresh: int | None = None
    geom_opt_initial_hessian: str | None = None
    geom_opt_recompute_hessian_cycles: int | None = None
    geom_opt_coordinates: str | None = None
    ignore_symmetry: bool = False

    def __post_init__(self) -> None:
        """
        Validate the fields and store the strings in upper case.

        Raises:
            ValueError: If a field has the wrong type, an integer field is not positive, ``thresh`` exceeds 14, a
                        string is empty or contains whitespace, or the Hessian or the coordinates are not options of
                        Q-Chem.
        """
        int_names = ('geom_opt_max_cycles', 'max_scf_cycles', 'thresh', 'geom_opt_recompute_hessian_cycles')
        string_names = ('scf_algorithm', 'scf_guess', 'geom_opt_initial_hessian', 'geom_opt_coordinates')
        self.check_types(bools=('incdft', 'ignore_symmetry'), ints=int_names, strings=string_names)
        for name in int_names:
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f'The Q-Chem remedy "{name}" must be a positive int, got {value!r}.')
        if self.thresh is not None and self.thresh > 14:
            raise ValueError(f'The Q-Chem remedy "thresh" must not exceed 14, got {self.thresh!r}.')
        for name in string_names:
            value = getattr(self, name)
            if value is not None:
                if not value or value != ''.join(value.split()):
                    raise ValueError(f'The Q-Chem remedy "{name}" must be a non-empty string without '
                                     f'whitespace, got {value!r}.')
                object.__setattr__(self, name, value.upper())
        if self.geom_opt_initial_hessian not in (None, 'IDENTITY', 'SIMPLE', 'MODEL', 'EXACT', 'READ'):
            raise ValueError(f'The Q-Chem remedy "geom_opt_initial_hessian" must be one of IDENTITY, SIMPLE, MODEL, '
                             f'EXACT or READ, got {self.geom_opt_initial_hessian!r}.')
        if self.geom_opt_coordinates not in (None, 'CARTESIAN', 'REDUNDANT', 'DELOCALIZED'):
            raise ValueError(f'The Q-Chem remedy "geom_opt_coordinates" must be one of CARTESIAN, REDUNDANT or '
                             f'DELOCALIZED, got {self.geom_opt_coordinates!r}.')

    def get_rem_variables(self, include_geometry: bool = True) -> list[tuple[str, str]]:
        """
        Get the ``$rem`` variables the remedies request.

        Args:
            include_geometry (bool, optional): Whether to include the variables of the geometry optimization.

        Returns:
            list[tuple[str, str]]: The variable names and values, in the order the adapter writes them.
        """
        variables = list()
        if include_geometry and self.geom_opt_max_cycles is not None:
            variables.append(('GEOM_OPT_MAX_CYCLES', str(self.geom_opt_max_cycles)))
        if self.scf_algorithm is not None:
            variables.append(('SCF_ALGORITHM', self.scf_algorithm))
        if self.max_scf_cycles is not None:
            variables.append(('MAX_SCF_CYCLES', str(self.max_scf_cycles)))
        if self.scf_guess is not None:
            variables.append(('SCF_GUESS', self.scf_guess))
        if not self.incdft:
            variables.append(('INCDFT', 'FALSE'))
        if self.thresh is not None:
            variables.append(('THRESH', str(self.thresh)))
        if self.ignore_symmetry:
            variables.append(('POINT_GROUP_SYMMETRY', 'FALSE'))
        return variables

    def get_geom_opt_variables(self) -> list[tuple[str, str]]:
        """
        Get the ``$geom_opt`` variables the remedies request.

        Returns:
            list[tuple[str, str]]: The variable names and values, in the order the adapter writes them.
        """
        variables = list()
        if self.geom_opt_max_cycles is not None:
            variables.append(('MAXITER', str(self.geom_opt_max_cycles)))
        if self.geom_opt_initial_hessian is not None:
            variables.append(('INITIAL_HESSIAN', self.geom_opt_initial_hessian))
        if self.geom_opt_recompute_hessian_cycles is not None:
            variables.append(('RECOMPUTE_HESSIAN', 'RECOMPUTE'))
            variables.append(('RECOMPUTE_HESSIAN_CYCLES', str(self.geom_opt_recompute_hessian_cycles)))
        if self.geom_opt_coordinates is not None:
            variables.append(('COORDINATES', self.geom_opt_coordinates))
        return variables


class QChemTroubleshooter(ESSTroubleshooter):
    """
    Determine the status of a failed Q-Chem job and troubleshoot it.

    An ``SCF`` failure takes the next rung of the SCF ladder: ``DIIS_GDM`` with 200 SCF cycles, ``ADIIS_DIIS``,
    ``LS_DIIS``, ``DIIS_GDM`` with the ``SAP`` guess, and finally a ``THRESH`` of 14 together with no incremental DFT
    for a DFT method. A ``MaxOptCycles`` failure takes the next rung of the geometry ladder: 200 optimization cycles
    (``GEOM_OPT_MAX_CYCLES`` and the ``MAXITER`` of ``$geom_opt``), an exact initial Hessian that is recomputed every
    5 cycles for a method with an analytic Hessian, and Cartesian coordinates. A rung whose remedies do not reach the
    input of the job is skipped, and the pass takes the next rung. Remedies do not reach the input if the user sets
    their variables, if the job has constraints or the user sets ``GEOM_OPT_DRIVER OPTIMIZE`` (``$geom_opt``), or if
    the user sets ``GEN_SCFMAN`` (``SCF_GUESS``). A ``MaxOptCycles`` failure whose context has a restart geometry
    takes no rung: the next job starts from that geometry with the cycle limit and the exact Hessian of the geometry
    ladder, at most ``QCHEM_MAX_TS_RESTARTS`` times per history (see ``remedy_restart``). They persist through the
    ``SCF`` and ``Memory`` remedies of the restarted job, until a rung of the geometry ladder. A ``Memory`` failure
    doubles the job memory, which the adapter writes as ``MEM_TOTAL``, up to the memory a job may request on the
    server; a ``Memory`` failure that reports that the requested memory is too high lowers it instead (see
    ``lower_memory``), to no less than ``QCHEM_MIN_JOB_MEMORY_GB``. An ``InputError`` is refused.

    The remedies of every rung attempted so far are returned, rebuilt from the troubleshooting history, and the
    cycle limits of the rungs never decrease. The remedies that a restart adds are not recorded as rungs.
    """

    conformer_trsh_levels = ('wb97x-d3/def2-TZVP',)
    remedies_class = QChemRemedies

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
        Determine the status of a Q-Chem job from the lines of its output file.
        """
        return determine_qchem_status(reverse_lines=reverse_lines, species_label=species_label, job_type=job_type)

    def refuse(self) -> bool:
        """
        Refuse a job that Q-Chem rejected for its input, which a retry repeats.

        Returns:
            bool: Whether the failure was refused.
        """
        context = self.context
        if 'InputError' not in context.job_status['keywords']:
            return False
        detail = context.job_status.get('error', '').strip() or 'no further detail'
        self.output_errors.append(f'Error: Could not troubleshoot {context.job_type} for {context.label}! '
                                  f'Q-Chem rejected the input of the job ({detail}), which resubmission cannot fix; ')
        logger.error(f'Could not troubleshoot {context.job_type} job in {context.software} for {context.label}: '
                     f'Q-Chem rejected the input ({detail}).')
        self.couldnt_trsh = True
        return True

    def apply_remedies(self) -> None:
        """
        Apply the next rung of the ladder of the failure that was not yet attempted, or mark the job as not
        troubleshooted. The remedies are those of the whole history, and for a job that starts from a restart
        geometry (see ``is_qchem_ts_restart``) also the cycle limit and the exact Hessian.
        """
        keywords = self.context.job_status['keywords']
        if 'Memory' in keywords:
            if 'too high' in self.context.job_status['error']:
                applied = self.lower_memory(min_memory_gb=QCHEM_MIN_JOB_MEMORY_GB)
            else:
                applied = self.remedy_memory()
        elif 'MaxOptCycles' in keywords:
            applied = self.remedy_restart() or self.remedy_geometry()
        elif 'SCF' in keywords:
            applied = self.remedy_scf()
        else:
            applied = False
        if not applied:
            self.couldnt_trsh = True
            return
        methods = list(self.ess_trsh_methods)
        if is_qchem_ts_restart(methods):
            methods.extend(rung for rung in self.get_geometry_rungs() if rung != QCHEM_CARTESIAN_MARKER)
        remedies = QChemRemedies(**get_qchem_history_remedies(methods))
        self.remedies = remedies if remedies != QChemRemedies() else None

    def is_attempted(self, marker: str) -> bool:
        """
        Check whether a rung was attempted, by its marker or by the marker of an earlier version of ARC.

        Args:
            marker (str): The marker of the rung.

        Returns:
            bool: Whether the rung was attempted.
        """
        return marker in self.ess_trsh_methods or QCHEM_LEGACY_MARKERS.get(marker) in self.ess_trsh_methods

    def get_rendered_remedies(self, methods: list[str]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        """
        Get the ``$rem`` and ``$geom_opt`` variables that the adapter writes for a troubleshooting history.

        Args:
            methods (list[str]): The troubleshooting methods.

        Returns:
            tuple[list[tuple[str, str]], list[tuple[str, str]]]: The ``$rem`` and the ``$geom_opt`` variables.
        """
        remedies = QChemRemedies(**get_qchem_history_remedies(methods))
        rem, geom_opt, _ = select_qchem_remedies(remedies, get_user_rem_settings(self.context.job_args),
                                                 self.context.has_constraints)
        return rem, geom_opt

    def attempt_rung(self, markers: list[str]) -> bool:
        """
        Record the markers of a rung as attempted if the input of the job changes with them, compared with the input
        of every earlier pass: the job as it failed at first, and after each marker of the history.

        Args:
            markers (list[str]): The markers of the rung.

        Returns:
            bool: Whether the rung was recorded, which it is not if the adapter would write the remedies of an
                  earlier pass.
        """
        context = self.context
        earlier = [self.get_rendered_remedies(self.ess_trsh_methods[:count])
                   for count in range(len(self.ess_trsh_methods) + 1)]
        if self.get_rendered_remedies(self.ess_trsh_methods + markers) in earlier:
            logger.info(f'Skipping the rung {markers[0]} of the troubleshooting of {context.job_type} job in '
                        f'{context.software} for {context.label}: the input it gives repeats that of an earlier '
                        f'pass.')
            return False
        self.ess_trsh_methods.extend(markers)
        logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {context.label} '
                    f'using {markers[0]}')
        return True

    def remedy_memory(self) -> bool:
        """
        Double the job memory, up to the memory a job may request on the server.

        Returns:
            bool: Whether the memory was raised.
        """
        context = self.context
        limit = self.get_max_job_memory_gb()
        memory = context.memory_gb * QCHEM_TRSH_MEMORY_FACTOR
        if limit is not None:
            if context.memory_gb >= limit:
                logger.error(f'The Q-Chem job {context.label} already requested the maximum job memory of '
                             f'{limit:.1f} GB on {context.server}.')
                return False
            memory = min(memory, limit)
        self.ess_trsh_methods.append('memory')
        self.memory = memory
        logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {context.label} '
                    f'using memory: {memory:.2f} GB instead of {context.memory_gb} GB')
        return True

    def remedy_scf(self) -> bool:
        """
        Apply the next rung of the SCF ladder whose remedies reach the input.

        Returns:
            bool: Whether a rung remained.
        """
        context = self.context
        for marker in QCHEM_SCF_RUNGS:
            if self.is_attempted(marker):
                continue
            markers = [marker]
            if marker == QCHEM_THRESH_MARKER and context.level_of_theory.method_type == 'dft':
                markers.append(QCHEM_INCDFT_MARKER)
            if self.attempt_rung(markers):
                return True
        return False

    def remedy_restart(self) -> bool:
        """
        Restart from the last geometry of the failed job, if the context has a restart geometry and the history has
        fewer than ``QCHEM_MAX_TS_RESTARTS`` restarts. Only the restart is recorded, as the last entry of the history.
        The cycle limit and the exact Hessian of the restart are not recorded as rungs of the geometry ladder, which
        start from the original guess and remain available after it.

        Returns:
            bool: Whether the next job restarts from the last geometry.
        """
        context = self.context
        if not context.has_restart_geometry \
                or self.ess_trsh_methods.count(QCHEM_TS_RESTART_MARKER) >= QCHEM_MAX_TS_RESTARTS:
            return False
        self.ess_trsh_methods.append(QCHEM_TS_RESTART_MARKER)
        logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {context.label} '
                    f'using {QCHEM_TS_RESTART_MARKER}')
        return True

    def get_geometry_rungs(self) -> list[str]:
        """
        Get the rungs of the geometry ladder of the job, in order. The exact Hessian rung applies only to a method
        with an analytic Hessian. A scan job, which minimizes under a dihedral constraint at each point, has only the
        rung that raises the cycle limit.

        Returns:
            list[str]: The markers of the rungs.
        """
        context = self.context
        rungs = [f'{QCHEM_OPT_CYCLES_MARKER}{QCHEM_TRSH_OPT_CYCLES}']
        if context.job_type != 'scan':
            if qchem_method_has_analytic_hessian(context.level_of_theory):
                rungs.append(QCHEM_EXACT_HESSIAN_MARKER)
            rungs.append(QCHEM_CARTESIAN_MARKER)
        return rungs

    def remedy_geometry(self) -> bool:
        """
        Apply the next rung of the geometry ladder whose remedies reach the input, see ``get_geometry_rungs``.

        Returns:
            bool: Whether a rung remained.
        """
        for marker in self.get_geometry_rungs():
            if self.is_attempted(marker):
                continue
            if self.attempt_rung([marker]):
                return True
        return False


register_ess_troubleshooter('qchem', QChemTroubleshooter)
