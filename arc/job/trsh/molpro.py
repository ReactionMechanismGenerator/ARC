"""
Status determination and troubleshooting of Molpro jobs
"""

import dataclasses
import math
import re
from typing import ClassVar

from arc.common import get_logger, is_str_int
from arc.imports import settings
from arc.job.trsh.base import (ESSRemedies,
                               ESSTroubleshooter,
                               get_declared_max_job_memory_gb,
                               register_ess_troubleshooter,
                               )
from arc.level import Level

logger = get_logger()

servers = settings['servers']

MOLPRO_TRSH_LEVEL_SHIFT = (-1.0, -0.5)

MOLPRO_BYTES_PER_WORD = 8
MOLPRO_WORDS_PER_MW = 10 ** 6
MOLPRO_BYTES_PER_GB = 1024 ** 3
MOLPRO_PROCESS_OVERHEAD_MW = 300
MOLPRO_MIN_STACK_MW = 100
MOLPRO_MEMORY_ROUNDING_MW = 100
MOLPRO_MEMORY_FALLBACK_FACTOR = 3

MOLPRO_HF_SHIFT_MARKER = 'hf_shift'
MOLPRO_HF_SO_SCI_MARKER = 'hf_so_sci'
MOLPRO_HF_DIIS_MARKER = 'hf_diis'
MOLPRO_HF_KAIN_MARKER = 'hf_kain'
MOLPRO_HF_RUNGS = (MOLPRO_HF_SHIFT_MARKER, MOLPRO_HF_SO_SCI_MARKER, MOLPRO_HF_DIIS_MARKER, MOLPRO_HF_KAIN_MARKER)
MOLPRO_KS_SKIPPED_RUNGS = (MOLPRO_HF_SO_SCI_MARKER,)
MOLPRO_MAX_ITERATIONS = 999
MOLPRO_MAX_SO_SCI_ITERATIONS = 40
MOLPRO_LEGACY_HF_MARKER = 'shift'
MOLPRO_STACK_MARKER = 'molpro_stack_mw='
MOLPRO_PROCESSES_MARKER = 'molpro_processes='
MOLPRO_NUMHESS_MARKER = 'optg_numhess='
MOLPRO_TRSH_NUMHESS = 5

MOLPRO_OPT_JOB_TYPES = ('opt', 'conf_opt', 'optfreq')
MOLPRO_NUMHESS_METHOD_PATTERN = re.compile(r'^((df-)?(r|u)?(hf|mp2)|df-r?mp2-f12[a-c]?)$')

MOLPRO_MEMORY_PATTERN = re.compile(r'required per process: ([\d.]+) MW')
MOLPRO_TRAILER_PATTERN = re.compile(r'(?:\?\s*)?The problem occurs in\s+(\S+)', re.IGNORECASE)
MOLPRO_TRAILER_SEARCH_LINES = 6
MOLPRO_BANNER_PATTERN = re.compile(r'program \* (.+?)\s*(?:\(|\s{2,}|$)', re.IGNORECASE)
MOLPRO_NO_CONVERGENCE_PATTERN = re.compile(r'no convergence', re.IGNORECASE)
MOLPRO_INSUFFICIENT_MEMORY_PATTERN = re.compile(r'insufficient memory available - require\s+(\d+)')
MOLPRO_STACK_STATUS_PATTERN = re.compile(r'Stack status: Remaining memory=\d+ doubles \((\d+) currently used')
MOLPRO_STACK_STATUS_SEARCH_LINES = 5000

MOLPRO_OPT_PROGRAM_PATTERN = re.compile(r'^(optg|opt|geom)')
MOLPRO_MCSCF_PROGRAM_PATTERN = re.compile(r'^(df-)?(multi|casscf|mcscf)')
MOLPRO_HF_PROGRAM_PATTERN = re.compile(r'^((df-|ldf-)?(r|u|ro|ca)?hf|(un)?restricted (open-shell )?hartree-fock|scf)')
MOLPRO_RPA_PROGRAM_PATTERN = re.compile(r'^((df-|lt-)?(ks|di|sc|ri|u|uri)?rpa|acfd(?!t))')
MOLPRO_KS_PROGRAM_PATTERN = re.compile(r'^((df-|ldf-)?(r|u)?ks|dft|((un)?restricted )?kohn-sham)')
MOLPRO_VIB_PROGRAM_PATTERN = re.compile(r'^(vscf|vci|vpt|vmp|vcc|vmrci|vmcscf)')
MOLPRO_CC_PROGRAM_PATTERN = re.compile(r'^(df-|pno-|lt-|l|r|u|ro)*(cc|ci|mrci|qci|qcsid|bcc|dcsd|cepa|acpf|aqcc|'
                                       r'rs[23]|caspt|nevpt|mp\d|mppt|(df)?sapt|adc|eom|fci|fullci|acfdt)')
MOLPRO_UNCONVERGED_KEYWORDS = {'HF': 'HFUnconverged',
                               'KS': 'KSUnconverged',
                               'MCSCF': 'MCSCFUnconverged',
                               'CC': 'CCUnconverged',
                               'Vib': 'VibUnconverged',
                               'Opt': 'OptUnconverged',
                               }


def classify_molpro_program(name: str | None) -> str | None:
    """
    Classify a Molpro program or routine by its name, as printed in a ``PROGRAM *`` banner or in the
    ``? The problem occurs in`` line of an error.

    Args:
        name (str | None): The name.

    Returns:
        str | None: ``'HF'`` (Hartree-Fock, restricted or unrestricted), ``'KS'`` (the Kohn-Sham program), ``'MCSCF'``,
                    ``'CC'`` (any other wave function or correlated method of Molpro, including perturbation theory,
                    SAPT and the random-phase approximation programs ``RPA``, ``DIRPA``, ``KSRPA``, ``RPAX2``,
                    ``URPAX2``, ``URPA``, ``RIRPA``, ``URIRPA``, ``SCRPA`` and ``ACFD``, with the ``DF-`` and
                    ``LT-`` prefixes), ``'Vib'`` (a vibrational method: ``VSCF``, ``VCI``, ``VPT2``, ``VMP2``,
                    ``VMRCI``, ``VMCSCF``), ``'Opt'`` (a geometry optimization), or
                    ``None`` if the name is not recognized, as the key name of a density functional is not.
    """
    if not name:
        return None
    name = name.lower()
    if MOLPRO_OPT_PROGRAM_PATTERN.search(name):
        return 'Opt'
    if MOLPRO_MCSCF_PROGRAM_PATTERN.search(name):
        return 'MCSCF'
    if MOLPRO_HF_PROGRAM_PATTERN.search(name):
        return 'HF'
    if MOLPRO_RPA_PROGRAM_PATTERN.search(name):
        return 'CC'
    if MOLPRO_KS_PROGRAM_PATTERN.search(name):
        return 'KS'
    if MOLPRO_VIB_PROGRAM_PATTERN.search(name):
        return 'Vib'
    if MOLPRO_CC_PROGRAM_PATTERN.search(name):
        return 'CC'
    return None


def is_molpro_functional(level: Level) -> bool:
    """
    Determine whether the method of a level of theory is the key name of a density functional that Molpro evaluates
    with its Kohn-Sham program, and not a Molpro program that ARC labels as a density functional.

    Args:
        level (Level): The level of theory.

    Returns:
        bool: Whether the method is a density functional.
    """
    return level.method_type == 'dft' and classify_molpro_program(level.method) is None


def get_molpro_banner_program(reverse_lines: tuple[str, ...],
                              start: int,
                              classes: tuple[str, ...] | None = None,
                              ) -> str | None:
    """
    Get the program that was running at a line of the output, from the closest ``PROGRAM *`` banner above it.

    Args:
        reverse_lines (tuple[str, ...]): The lines of the output file, in reverse order.
        start (int): The index in ``reverse_lines`` of the line.
        classes (tuple[str, ...], optional): If given, only a program of these classes (see
                                             ``classify_molpro_program``) is considered.

    Returns:
        str | None: The name of the program, or ``None`` if there is none.
    """
    for line in reverse_lines[start:]:
        match = MOLPRO_BANNER_PATTERN.search(line)
        if match is not None and (classes is None or classify_molpro_program(match.group(1)) in classes):
            return match.group(1)
    return None


def get_molpro_stack_in_use(reverse_lines: tuple[str, ...], start: int) -> int | None:
    """
    Get the words of the stack that were in use when an allocation failed, from the closest stack status above it.

    Args:
        reverse_lines (tuple[str, ...]): The lines of the output file, in reverse order.
        start (int): The index in ``reverse_lines`` of the line that reports the failed allocation.

    Returns:
        int | None: The number of words in use, or ``None`` if no stack status was printed.
    """
    for line in reverse_lines[start:start + MOLPRO_STACK_STATUS_SEARCH_LINES]:
        match = MOLPRO_STACK_STATUS_PATTERN.search(line)
        if match is not None:
            return int(match.group(1))
    return None


def determine_molpro_status(reverse_lines: tuple[str, ...],
                            ) -> tuple[str, list[str], str, str]:
    """
    Determine the status of a Molpro job from the lines of its output file.

    A failure to converge is classified by the program that failed, taken from the ``The problem occurs in`` trailer
    of the error block that reported it (with or without the leading ``?``), or from the closest ``Program *`` banner
    above the error: ``HFUnconverged``, ``KSUnconverged``, ``MCSCFUnconverged``, ``CCUnconverged``, ``VibUnconverged``,
    ``OptUnconverged``, or ``Unconverged`` if the program is not recognized. A failure of an orbital optimization
    that a later program refuses to use (``IGNORE_ERROR`` in the message) is ``MCSCFUnconverged`` if the closest
    orbital optimization above it is an MCSCF, and ``HFUnconverged`` otherwise.
    The memory a ``Memory`` failure requires is reported per process, in megawords, as
    ``Memory required per process: {0} MW``: the amount Molpro asks to increase the memory to, the amount it
    requires, or the stack in use together with the array it failed to allocate.

    Args:
        reverse_lines (tuple[str, ...]): The lines of the ESS output file, in reverse order.

    Returns: tuple[str, list[str], str, str]
        - The status. Either 'done' or 'errored'.
        - The standardized error keywords.
        - A description of the error.
        - The parsed line from the ESS output file indicating the error.
    """
    keywords, error, line = list(), '', ''
    module = None
    trailer_index, trailer_module = None, None
    for index, line in enumerate(reverse_lines):
        trailer = MOLPRO_TRAILER_PATTERN.search(line)
        if trailer is not None:
            module = module or trailer.group(1).lower()
            trailer_index, trailer_module = index, trailer.group(1).lower()
            continue
        block_module = trailer_module if trailer_index is not None \
            and index - trailer_index <= MOLPRO_TRAILER_SEARCH_LINES else None
        if 'molpro calculation terminated' in line.lower() \
                or 'variable memory released' in line.lower():
            return 'done', list(), '', ''
        elif MOLPRO_NO_CONVERGENCE_PATTERN.search(line) and 'no convergence in rhfpr' not in line.lower():
            program = block_module if classify_molpro_program(block_module) is not None \
                else get_molpro_banner_program(reverse_lines, index + 1)
            keywords = [MOLPRO_UNCONVERGED_KEYWORDS.get(classify_molpro_program(program), 'Unconverged')]
            error = f'Unconverged in {program}' if program else 'Unconverged'
            break
        elif 'error exit can be avoided using the IGNORE_ERROR option on the ORBITAL directive' in line:
            program = get_molpro_banner_program(reverse_lines, index + 1, classes=('HF', 'MCSCF'))
            keywords = [MOLPRO_UNCONVERGED_KEYWORDS[classify_molpro_program(program) or 'HF']]
            error = 'Unconverged'
            break
        elif 'A further' in line and 'Mwords of memory are needed' in line and 'Increase memory to' in line:
            # e.g.: `A further 246.03 Mwords of memory are needed for the triples to run.
            # Increase memory to 996.31 Mwords.` (w/o the line break)
            keywords = ['Memory']
            target = re.search(r'Increase memory to ([\d.]+) Mwords', line)
            error = f'Memory required per process: {target.group(1)} MW' if target is not None \
                else 'Additional memory required'
            break
        elif MOLPRO_INSUFFICIENT_MEMORY_PATTERN.search(line):
            # e.g.: `insufficient memory available - require              228765625  have
            #        62928590
            #        the request was for real words`
            keywords = ['Memory']
            words = MOLPRO_INSUFFICIENT_MEMORY_PATTERN.search(line)
            error = f'Memory required per process: {int(words.group(1)) / MOLPRO_WORDS_PER_MW} MW'
            break
        elif 'Insufficient memory to allocate' in line:
            # e.g.: `Insufficient memory to allocate a new array of length 321843600 8-byte words
            #        The problem occurs in memory`
            keywords = ['Memory']
            length = re.search(r'array of length (\d+)', line)
            if length is None:
                error = 'Additional memory required'
            else:
                in_use = get_molpro_stack_in_use(reverse_lines, index + 1) or 0
                error = f'Memory required per process: {(in_use + int(length.group(1))) / MOLPRO_WORDS_PER_MW} MW'
            break
        elif 'UNREASONABLE NORM' in line:
            keywords = ['UnreasonableNorm']
            error = 'UNREASONABLE NORM. CALCULATION STOPPED'
            break
        elif 'Basis library exhausted' in line:
            # e.g.:
            # ` SETTING BASIS          =    6-311G**
            #
            #
            #  Using spherical harmonics
            #
            #  LIBRARY EXHAUSTED
            #   Searching for I  S 6-311G
            #   Library contains the following bases:
            #  ? Error
            #  ? Basis library exhausted
            #  ? The problem occurs in Binput`
            keywords = ['BasisSet']
            basis_set = None
            for line0 in reverse_lines:
                if 'SETTING BASIS' in line0:
                    basis_set = line0.split()[-1]
            error = f'Unrecognized basis set {basis_set}'
            break
    if not keywords and module == 'memory':
        keywords = ['Memory']
        error = 'Additional memory required'
    elif not keywords and module is not None:
        error = f'Molpro failed in {module}.'
    error = error if error else 'Molpro job terminated for an unknown reason.'
    keywords = keywords if keywords else ['Unknown']
    return 'errored', keywords, error, line


def molpro_stack_mw_per_process(memory_gb: float, cpu_cores: int) -> int:
    """
    Get the stack memory per process, in megawords, that a job memory allows, after the memory every process needs
    for the program itself.

    Args:
        memory_gb (float): The job memory in GB.
        cpu_cores (int): The number of processes.

    Returns:
        int: The stack memory per process in megawords, rounded down. It is not positive if the memory does not cover
             the overhead of the processes.
    """
    words_per_process = memory_gb * MOLPRO_BYTES_PER_GB / MOLPRO_BYTES_PER_WORD / MOLPRO_WORDS_PER_MW / cpu_cores
    return math.floor(words_per_process) - MOLPRO_PROCESS_OVERHEAD_MW


def molpro_job_memory_gb(stack_mw: int | float, cpu_cores: int) -> float:
    """
    Get the job memory, in GB, that a stack memory per process needs, with the memory every process needs for the
    program itself.

    Args:
        stack_mw (int | float): The stack memory per process in megawords.
        cpu_cores (int): The number of processes.

    Returns:
        float: The job memory in GB.
    """
    return cpu_cores * (stack_mw + MOLPRO_PROCESS_OVERHEAD_MW) * MOLPRO_WORDS_PER_MW * MOLPRO_BYTES_PER_WORD \
        / MOLPRO_BYTES_PER_GB


def molpro_max_processes(memory_gb: float, stack_mw: int | float) -> int:
    """
    Get the number of processes that fit in a job memory, given the stack memory per process and the memory every
    process needs for the program itself.

    Args:
        memory_gb (float): The job memory in GB.
        stack_mw (int | float): The stack memory per process in megawords.

    Returns:
        int: The number of processes, rounded down. It is 0 if not even one process fits.
    """
    return math.floor(memory_gb * MOLPRO_BYTES_PER_GB / MOLPRO_BYTES_PER_WORD / MOLPRO_WORDS_PER_MW
                      / (stack_mw + MOLPRO_PROCESS_OVERHEAD_MW))


def get_molpro_history_processes(ess_trsh_methods: list[str]) -> int | None:
    """
    Read the number of processes that the troubleshooting history requests, which only ever decreases.

    Args:
        ess_trsh_methods (list[str]): The troubleshooting methods tried for the job.

    Returns:
        int | None: The smallest number of processes recorded, or ``None`` if the history records none.
    """
    processes = [int(method[len(MOLPRO_PROCESSES_MARKER):]) for method in ess_trsh_methods or list()
                 if method.startswith(MOLPRO_PROCESSES_MARKER) and is_str_int(method[len(MOLPRO_PROCESSES_MARKER):])]
    return min(processes) if processes else None


def get_molpro_history_remedies(ess_trsh_methods: list[str]) -> dict:
    """
    Read the remedies that the troubleshooting history records as markers.

    Every remedy that was attempted persists, whatever failure it was attempted for. The last rung of the
    Hartree-Fock ladder that was attempted decides the Hartree-Fock remedies (each rung sets all of them), and the
    memory per process is the largest requested. The ``shift`` marker of an earlier version of ARC is the first rung
    of the Hartree-Fock ladder.

    Args:
        ess_trsh_methods (list[str]): The troubleshooting methods tried for the job.

    Returns:
        dict: The fields of ``MolproRemedies`` that the history requests.
    """
    methods = ess_trsh_methods or list()
    remedies = dict()
    rungs = [rung for rung, marker in enumerate(MOLPRO_HF_RUNGS)
             if marker in methods or (rung == 0 and MOLPRO_LEGACY_HF_MARKER in methods)]
    if rungs:
        highest = max(rungs)
        if highest == 1:
            remedies['hf_so_sci'] = True
        else:
            remedies['shift_closed'], remedies['shift_open'] = MOLPRO_TRSH_LEVEL_SHIFT
            if highest == 2:
                remedies.update({'hf_maxdis': 30, 'hf_iptyp': 'DIIS', 'hf_nitord': 20})
            elif highest == 3:
                remedies.update({'hf_maxdis': 10, 'hf_iptyp': 'KAIN', 'hf_nitord': 10})
    stacks = [int(method[len(MOLPRO_STACK_MARKER):]) for method in methods
              if method.startswith(MOLPRO_STACK_MARKER) and is_str_int(method[len(MOLPRO_STACK_MARKER):])]
    if stacks:
        remedies['memory_mw_per_process'] = max(stacks)
    numhess = [int(method[len(MOLPRO_NUMHESS_MARKER):]) for method in methods
               if method.startswith(MOLPRO_NUMHESS_MARKER) and is_str_int(method[len(MOLPRO_NUMHESS_MARKER):])]
    if numhess:
        remedies['optg_numhess'] = max(numhess)
    return remedies


@dataclasses.dataclass(frozen=True, kw_only=True)
class MolproRemedies(ESSRemedies):
    """
    The remedies of a Molpro job, in the form the Molpro adapter renders them.

    A field left at its default requests no remedy. ARC computes with the restricted Hartree-Fock program, which is
    restricted open-shell for a species with unpaired electrons, so its two level shifts are those of the closed-shell
    and the open-shell orbitals (``SHIFTA`` and ``SHIFTB``). The Hartree-Fock remedies other than SO-SCI also apply to
    the Kohn-Sham program of a DFT method.

    Attributes:
        shift_closed (float | None): The level shift of the closed-shell orbitals, in Hartree, of the ``shift``
                                     directive of the Hartree-Fock program.
        shift_open (float | None): The level shift of the open-shell orbitals, in Hartree. Set together with
                                   ``shift_closed``.
        hf_so_sci (bool): Whether the Hartree-Fock program optimizes the orbitals with the second-order SO-SCI
                          algorithm, rendered as the ``so-sci`` option of the command with at most 40 iterations. It
                          excludes the shifts and the DIIS options, and does not apply to the Kohn-Sham program.
        hf_maxdis (int | None): The ``maxdis`` option, the number of Fock matrices of the DIIS subspace.
        hf_iptyp (str | None): The ``iptyp`` option, the interpolation type, ``DIIS`` or ``KAIN``.
        hf_nitord (int | None): The ``nitord`` option, the iteration from which the orbital occupations are kept.
        memory_mw_per_process (int | None): The stack memory per process in megawords, rendered as the memory
                                            directive.
        optg_numhess (int | None): The ``numhess`` option of the geometry optimization, the number of iterations
                                   between numerical Hessians.
    """
    software: ClassVar[str] = 'molpro'
    display_name: ClassVar[str] = 'Molpro'
    shift_closed: float | None = None
    shift_open: float | None = None
    hf_so_sci: bool = False
    hf_maxdis: int | None = None
    hf_iptyp: str | None = None
    hf_nitord: int | None = None
    memory_mw_per_process: int | None = None
    optg_numhess: int | None = None

    def __post_init__(self) -> None:
        """
        Validate the fields, store the level shifts as floats and the interpolation type in upper case.

        Raises:
            ValueError: If a field has the wrong type, an integer field is not positive, only one of the two shifts is
                        set, the interpolation type is not ``DIIS`` or ``KAIN``, or SO-SCI is combined with a shift or
                        a DIIS option.
        """
        int_names = ('hf_maxdis', 'hf_nitord', 'memory_mw_per_process', 'optg_numhess')
        self.check_types(floats=('shift_closed', 'shift_open'), bools=('hf_so_sci',), ints=int_names,
                         strings=('hf_iptyp',))
        if (self.shift_closed is None) != (self.shift_open is None):
            raise ValueError(f'The Molpro remedies "shift_closed" and "shift_open" must be set together, got '
                             f'{self.shift_closed!r} and {self.shift_open!r}.')
        for name in int_names:
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f'The Molpro remedy "{name}" must be a positive int, got {value!r}.')
        for name in ('shift_closed', 'shift_open'):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, float(getattr(self, name)))
        if self.hf_iptyp is not None:
            if self.hf_iptyp.upper() not in ('DIIS', 'KAIN'):
                raise ValueError(f'The Molpro remedy "hf_iptyp" must be DIIS or KAIN, got {self.hf_iptyp!r}.')
            object.__setattr__(self, 'hf_iptyp', self.hf_iptyp.upper())
        if self.hf_so_sci and (self.shift_closed is not None or self.hf_maxdis is not None
                               or self.hf_iptyp is not None or self.hf_nitord is not None):
            raise ValueError('The Molpro remedy "hf_so_sci" excludes the level shifts and the DIIS options.')

    def get_hf_options(self, kohn_sham: bool = False) -> str:
        """
        Get the options of the Hartree-Fock or the Kohn-Sham command that the remedies request.

        Args:
            kohn_sham (bool, optional): Whether the options are those of the Kohn-Sham command, which has no
                                        ``so-sci`` option.

        Returns:
            str: The options, each preceded by a comma, or an empty string if there are none.
        """
        options = ''
        if self.hf_so_sci and not kohn_sham:
            options += ',so-sci'
        if self.hf_maxdis is not None:
            options += f',maxdis={self.hf_maxdis}'
        if self.hf_iptyp is not None:
            options += f",iptyp='{self.hf_iptyp}'"
        if self.hf_nitord is not None:
            options += f',nitord={self.hf_nitord}'
        return options

    def get_hf_maxit(self) -> int:
        """
        Get the maximum number of iterations of the Hartree-Fock program.

        Returns:
            int: 40 for the SO-SCI algorithm, 999 otherwise.
        """
        return MOLPRO_MAX_SO_SCI_ITERATIONS if self.hf_so_sci else MOLPRO_MAX_ITERATIONS

    def get_shift_directive(self) -> str:
        """
        Get the level shift directive of the Hartree-Fock program that the remedies request.

        Returns:
            str: The directive, or an empty string if there is no shift.
        """
        if self.shift_closed is None:
            return ''
        return f'shift,{self.shift_closed},{self.shift_open};'


class MolproTroubleshooter(ESSTroubleshooter):
    """
    Determine the status of a failed Molpro job and troubleshoot it.

    The program that failed decides the ladder. An ``HFUnconverged`` or ``Unconverged`` failure takes the next rung
    of the Hartree-Fock ladder: the level shift ``shift,-1.0,-0.5;``, the SO-SCI algorithm with at most 40
    iterations, DIIS with 30 Fock matrices, the shift and 20 iterations before the occupations are kept, and KAIN
    with the same shift. A ``KSUnconverged`` failure takes the same ladder without the SO-SCI rung, rendered in the
    Kohn-Sham command. An ``OptUnconverged`` failure of the geometry optimization of a species that is not a
    transition state, for a Hartree-Fock, DFT, MP2 or density-fitted MP2-F12 method, computes a numerical Hessian
    every 5 iterations.

    A ``Memory`` failure sets the stack memory per process to the amount Molpro reports, or to more than the current
    stack if that is not larger, rounded up to the next hundred megawords (to three times the current stack if no
    amount is reported), and the job memory to what the processes need, including 300 MW per process for the program
    itself. The job memory is at most the memory a job may request on the server, or the memory of the failed job if
    the server does not define its node memory. Beyond that the number of processes is reduced to the number that
    fits, and the job is not troubleshooted if not even one process fits. A ``Memory`` failure that reports that the
    requested memory is too high lowers the memory instead (see ``lower_memory``), to no less than one process needs
    with the larger of ``MOLPRO_MIN_STACK_MW`` and the stack memory per process that the history records. The number
    of processes only decreases across the passes.

    An ``MCSCFUnconverged``, ``CCUnconverged`` or ``UnreasonableNorm`` failure, and an ``OptUnconverged`` failure
    that the numerical Hessian does not apply to, are not troubleshooted.

    The remedies of every rung attempted so far are returned, rebuilt from the troubleshooting history.
    """

    match_software_by_substring = True
    remedies_class = MolproRemedies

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
        Determine the status of a Molpro job from the lines of its output file.
        """
        return determine_molpro_status(reverse_lines=reverse_lines)

    def refuse(self) -> bool:
        """
        Refuse a failure that no remedy fixes: an MCSCF, a coupled cluster or a vibrational calculation that did not
        converge, and a wave function with an unreasonable norm.

        Returns:
            bool: Whether the failure was refused.
        """
        context = self.context
        reasons = {'MCSCFUnconverged': 'The MCSCF did not converge, which indicates that the active space is not '
                                       'reasonable, and MULTI allows at most 40 iterations',
                   'CCUnconverged': 'The correlated calculation did not converge',
                   'VibUnconverged': 'The vibrational calculation did not converge',
                   'UnreasonableNorm': 'The Hartree-Fock reference determinant does not sufficiently dominate the '
                                       'wave function (UNREASONABLE NORM)',
                   }
        for keyword, reason in reasons.items():
            if keyword in context.job_status['keywords']:
                self.output_errors.append(f'Error: Could not troubleshoot {context.job_type} for {context.label}! '
                                          f'{reason}, and no Molpro remedy that ARC applies fixes it; ')
                logger.error(f'Could not troubleshoot {context.job_type} job in {context.software} for '
                             f'{context.label}: {reason}.')
                self.couldnt_trsh = True
                return True
        return False

    def apply_remedies(self) -> None:
        """
        Apply the next rung of the ladder of the failure that was not yet attempted, or mark the job as not
        troubleshooted. The remedies are those of the whole history, and the number of processes is the smallest one
        the history records.
        """
        keywords = self.context.job_status['keywords']
        processes = get_molpro_history_processes(self.ess_trsh_methods)
        if processes is not None:
            self.cpu_cores = min(self.cpu_cores, processes)
        if 'Memory' in keywords:
            if 'too high' in self.context.job_status['error']:
                stack = get_molpro_history_remedies(self.ess_trsh_methods).get('memory_mw_per_process') or 0
                applied = self.lower_memory(min_memory_gb=molpro_job_memory_gb(max(stack, MOLPRO_MIN_STACK_MW), 1))
            else:
                applied = self.remedy_memory()
        elif 'HFUnconverged' in keywords or 'Unconverged' in keywords:
            applied = self.remedy_hf()
        elif 'KSUnconverged' in keywords:
            applied = self.remedy_hf(skipped_rungs=MOLPRO_KS_SKIPPED_RUNGS)
        elif 'OptUnconverged' in keywords:
            applied = self.remedy_numhess()
        else:
            applied = False
        if not applied:
            self.couldnt_trsh = True
            return
        remedies = MolproRemedies(**get_molpro_history_remedies(self.ess_trsh_methods))
        self.remedies = remedies if remedies != MolproRemedies() else None

    def remedy_hf(self, skipped_rungs: tuple[str, ...] = ()) -> bool:
        """
        Apply the next rung of the Hartree-Fock ladder.

        Args:
            skipped_rungs (tuple[str, ...], optional): The markers of the rungs that do not apply.

        Returns:
            bool: Whether a rung remained.
        """
        context = self.context
        for rung, marker in enumerate(MOLPRO_HF_RUNGS):
            if marker in skipped_rungs:
                continue
            if marker in self.ess_trsh_methods or (rung == 0 and MOLPRO_LEGACY_HF_MARKER in self.ess_trsh_methods):
                continue
            self.ess_trsh_methods.append(marker)
            logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {context.label} '
                        f'using {marker}')
            return True
        return False

    def remedy_numhess(self) -> bool:
        """
        Compute a numerical Hessian during the geometry optimization of a species that is not a transition state, with
        a Hartree-Fock, DFT, MP2 or density-fitted MP2-F12 method. Methods without analytic gradients, such as
        MP2-F12 without density fitting, are excluded.

        Returns:
            bool: Whether the remedy was applied.
        """
        context = self.context
        method = (context.level_of_theory.method or '').lower()
        applicable = context.job_type in MOLPRO_OPT_JOB_TYPES and not context.is_ts \
            and (is_molpro_functional(context.level_of_theory) or MOLPRO_NUMHESS_METHOD_PATTERN.search(method))
        marker = f'{MOLPRO_NUMHESS_MARKER}{MOLPRO_TRSH_NUMHESS}'
        if not applicable or marker in self.ess_trsh_methods:
            return False
        self.ess_trsh_methods.append(marker)
        logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {context.label} '
                    f'using a numerical Hessian every {MOLPRO_TRSH_NUMHESS} iterations')
        return True

    def remedy_memory(self) -> bool:
        """
        Set the stack memory per process and the job memory, reducing the number of processes if the job memory
        would exceed what a job may request on the server, or the memory of the failed job if the server does not
        define its node memory.

        Returns:
            bool: Whether the memory was set.
        """
        context = self.context
        cores = self.cpu_cores
        history = get_molpro_history_remedies(self.ess_trsh_methods).get('memory_mw_per_process')
        current = max(history or 0, molpro_stack_mw_per_process(context.memory_gb, cores), MOLPRO_MIN_STACK_MW)
        match = MOLPRO_MEMORY_PATTERN.search(context.job_status.get('error', ''))
        required = float(match.group(1)) if match is not None else None
        stack = max(required, current + 1) if required is not None else current * MOLPRO_MEMORY_FALLBACK_FACTOR
        stack = int(math.ceil(stack / MOLPRO_MEMORY_ROUNDING_MW)) * MOLPRO_MEMORY_ROUNDING_MW
        limit = get_declared_max_job_memory_gb(context.server)
        limit = context.memory_gb if limit is None else max(limit, context.memory_gb)
        if molpro_job_memory_gb(stack, cores) > limit:
            cores = molpro_max_processes(limit, stack)
            if cores < 1:
                logger.error(f'The Molpro job {context.label} needs {stack} MW per process, plus '
                             f'{MOLPRO_PROCESS_OVERHEAD_MW} MW for the program, which exceeds the {limit:.1f} GB a '
                             f'job may request on {context.server} even for one process.')
                self.output_errors.append(f'Error: Could not troubleshoot {context.job_type} for {context.label}! '
                                          f'Molpro needs {stack} MW per process, which does not fit in the memory '
                                          f'of a node of {context.server}; ')
                return False
            self.ess_trsh_methods.append(f'{MOLPRO_PROCESSES_MARKER}{cores}')
            self.cpu_cores = cores
        self.ess_trsh_methods.append(f'{MOLPRO_STACK_MARKER}{stack}')
        needed = math.ceil(molpro_job_memory_gb(stack, cores) * 10) / 10
        self.memory = max(context.memory_gb, min(needed, limit))
        logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {context.label} using '
                    f'{stack} MW per process on {cores} processes, with memory: {self.memory:.2f} GB instead of '
                    f'{context.memory_gb} GB')
        return True


register_ess_troubleshooter('molpro', MolproTroubleshooter)
