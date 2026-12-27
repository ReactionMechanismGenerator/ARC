"""
A module for telling whether Arkane gets a force constant matrix from a frequency log, without which it ignores every
hindered rotor of the species, or stops with an error on the log. It follows the choice of reader and the conditions of
``arkane/ess``, and does not need RMG-Py.

Arkane stops on a log which fails the error check of its reader, or holds no geometry or no zero-point energy that the
reader can parse, before it asks for a matrix.
"""

import os
import re
from typing import NamedTuple

TERACHEM_EXTENSIONS = ('.xyz', '.dat', '.geometry')

PROGRAM_MARKERS = (('Gaussian', ('gaussian',)),
                   ('Molpro', ('molpro',)),
                   ('ORCA', ('o   r   c   a', 'orca')),
                   ('Psi4', ('psi4', 'rob parrish')),
                   ('Q-Chem', ('qchem',)),
                   ('TeraChem', ('terachem',)),
                   ('xTB', ('x t b', 'xtb version')))

MATRIX_HEADERS = {'Molpro': ('Force Constants (Second Derivatives of the Energy) in [a.u.]',),
                  'Psi4': ('Force constants in mass-weighted Cartesian coordinates',),
                  'Q-Chem': ('Final Hessian.', 'Hessian of the SCF Energy'),
                  'TeraChem': ('*** Hessian Matrix (Hartree/Bohr^2) ***',)}

GEOMETRY_MARKERS = {'Molpro': ('Current geometry', 'ATOMIC COORDINATES', 'Atomic Coordinates', 'atomic coordinates'),
                    'ORCA': ('CARTESIAN COORDINATES (ANGSTROEM)',),
                    'Psi4': ('Center              X                  Y                   Z               Mass',),
                    'Q-Chem': ('Standard Nuclear Orientation',),
                    'TeraChem': ('Type         X              Y              Z            Mass',
                                 '*** Reference Geometry ***'),
                    'xTB': ('V2000',)}

ZERO_POINT_MARKERS = {'Gaussian': ('Zero-point correction=', '\\ZeroPoint='),
                      'Molpro': ('Electronic Energy at 0 [K]:',),
                      'ORCA': ('Zero point energy',),
                      'Psi4': ('Correction ZPE',),
                      'Q-Chem': ('Zero point vibrational energy',),
                      'TeraChem': ('Vibrational zero-point energy (ZPE)',)}

GAUSSIAN_ERROR_LINKS = ('l9999.exe', 'link 9999', 'l101.exe', 'l103.exe', 'l108.exe', 'l202.exe', 'l502.exe',
                        'l716.exe', 'l906.exe', 'l913.exe')

ORCA_ERRORS = ('ORCA finished by error termination in SCF', 'ORCA finished by error termination in MDCI',
               'Error : multiplicity')

QCHEM_ERRORS = ('SCF failed', 'Invalid charge/multiplicity combination', 'MAXIMUM OPTIMIZATION CYCLES REACHED')

QCHEM_HARMLESS_ERROR_LINES = ('DIIS', 'gprntSymmMtrx', 'Relative error', 'zonesort')


class ArkaneHessian(NamedTuple):
    """
    Whether Arkane gets a force constant matrix from a frequency log.

    Attributes:
        usable (bool | None): ``True`` if it does, ``False`` if its reader returns none, ``None`` if it stops with an
                              error on the log or this cannot be determined.
        reason (str): Why, naming no directory.
        stops (bool): Whether Arkane stops with an error on the log.
    """
    usable: bool | None
    reason: str
    stops: bool = False


def check_arkane_hessian(freq_path: str) -> ArkaneHessian:
    """
    Tell whether Arkane gets a force constant matrix from a frequency log, or stops with an error on it. For ORCA, the
    matrix is read from the one ``.hess`` file beside the log.

    Args:
        freq_path (str): The path of the frequency log Arkane is given.

    Returns:
        ArkaneHessian: The answer and its reason.
    """
    if not freq_path:
        return ArkaneHessian(None, 'there is no frequency log')
    try:
        program = _get_program(freq_path)
        if program is None:
            return ArkaneHessian(None, 'Arkane cannot identify the program that wrote the frequency log')
        with open(freq_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        if _fails_error_check(lines, program):
            return _stop(f'the {program} log did not terminate normally or reports an error')
        if program == 'Gaussian':
            return _check_gaussian(lines)
        if os.path.splitext(freq_path)[-1] != '.xyz' and not _holds_geometry(lines, program):
            return _stop(f'the {program} log holds no geometry that Arkane can read')
        if not _holds_zero_point_energy(lines, program):
            return _stop(f'the {program} log holds no zero-point energy')
        if program == 'xTB':
            return ArkaneHessian(False, 'Arkane reads no force constant matrix from an xTB log')
        if program == 'ORCA':
            return _check_orca(freq_path)
        if _contains(lines, MATRIX_HEADERS[program]):
            return ArkaneHessian(True, f'the {program} log prints a force constant matrix')
        return ArkaneHessian(False, f'the {program} frequency log prints no force constant matrix')
    except (OSError, UnicodeDecodeError) as e:
        return ArkaneHessian(None, f'the frequency log could not be read ({type(e).__name__})')


def _stop(reason: str) -> ArkaneHessian:
    """
    Make the answer for a log Arkane stops with an error on.

    Args:
        reason (str): Why it stops.

    Returns:
        ArkaneHessian: The answer.
    """
    return ArkaneHessian(None, reason, stops=True)


def _get_program(path: str) -> str | None:
    """
    Get the program whose reader Arkane uses for a log: TeraChem by the file extension, otherwise the program named
    by the first line that names one.

    Args:
        path (str): The path of the log.

    Returns:
        str | None: The program, ``None`` if no line names one.
    """
    if os.path.splitext(path)[-1] in TERACHEM_EXTENSIONS:
        return 'TeraChem'
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            lowered = line.lower()
            for program, markers in PROGRAM_MARKERS:
                if any(marker in lowered for marker in markers):
                    return program
    return None


def _contains(lines: list[str], headers: tuple[str, ...]) -> bool:
    """
    Tell whether any line holds one of the headers.

    Args:
        lines (list[str]): The lines.
        headers (tuple[str, ...]): The headers.

    Returns:
        bool: Whether one was found.
    """
    return any(header in line for line in lines for header in headers)


def _holds_geometry(lines: list[str], program: str) -> bool:
    """
    Tell whether a log holds a geometry block that Arkane's reader of a program other than Gaussian parses.

    Args:
        lines (list[str]): The lines of the log.
        program (str): The program.

    Returns:
        bool: Whether it does.
    """
    if program == 'xTB' and any(line.strip() == '$coord' for line in lines):
        return True
    return _contains(lines, GEOMETRY_MARKERS[program])


def _holds_zero_point_energy(lines: list[str], program: str) -> bool:
    """
    Tell whether a log holds a zero-point energy that Arkane's reader of a program parses.

    Args:
        lines (list[str]): The lines of the log.
        program (str): The program.

    Returns:
        bool: Whether it does.
    """
    if program == 'xTB':
        return any((':: zero point energy' in line or 'zero-point vibrational energy' in line.lower())
                   and re.search(r'\d+\.\d+\s+Eh', line) for line in lines)
    return _contains(lines, ZERO_POINT_MARKERS[program])


def _fails_error_check(lines: list[str], program: str) -> bool:
    """
    Apply the error check Arkane's reader of a program runs when it opens a log.

    Args:
        lines (list[str]): The lines of the log.
        program (str): The program.

    Returns:
        bool: Whether Arkane stops on the log.
    """
    if program == 'Gaussian':
        termination = next((line for line in reversed(lines[-100:]) if 'termination' in line), None)
        return termination is None or any(link in termination for link in GAUSSIAN_ERROR_LINKS)
    if program == 'ORCA':
        for line in reversed(lines):
            if any(error in line for error in ORCA_ERRORS):
                return True
            if 'ORCA TERMINATED NORMALLY' in line:
                break
        return False
    if program == 'Molpro':
        for line in reversed(lines):
            if 'molpro calculation terminated' in line.lower() or 'variable memory released' in line.lower():
                break
            if any(error in line for error in ('No convergence', 'insufficient memory available - require',
                                               'Basis library exhausted')) \
                    or all(part in line for part in ('A further', 'Mwords of memory are needed', 'Increase memory to')):
                return True
        return False
    if program == 'Psi4':
        return any(error in line for line in lines for error in ('PSIO Error', 'Fatal Error', 'RuntimeError')) \
            or not any('Psi4 exiting successfully' in line for line in lines)
    if program == 'Q-Chem':
        return any(any(error in line for error in QCHEM_ERRORS)
                   or ('error' in line and not any(part in line for part in QCHEM_HARMLESS_ERROR_LINES))
                   for line in lines)
    if program == 'TeraChem':
        return any('incorrect method' in line.lower() or 'error: ' in line.lower() for line in lines)
    return any(('ERROR' in line and 'SETUP' not in line) or 'abnormal termination' in line.lower() for line in lines)


def _check_gaussian(lines: list[str]) -> ArkaneHessian:
    """
    Apply the conditions of Arkane's Gaussian reader to a log that passes its error check: an input orientation
    geometry, a zero-point energy, ``iop(2/9=2000)`` for an optimization of more than 13 atoms, and a printed Cartesian
    force constant matrix.

    Args:
        lines (list[str]): The lines of the log.

    Returns:
        ArkaneHessian: The answer and its reason.
    """
    route, n_atoms, iop, matrix = None, 0, False, False
    remaining = iter(lines)
    for line in remaining:
        if route is None and line.strip().startswith('#'):
            route = line.strip()
        iop = iop or '2/9=2000' in line
        matrix = matrix or 'Force constants in Cartesian coordinates:' in line
        if not n_atoms and 'Input orientation:' in line:
            for _ in range(4):
                next(remaining, '')
            atom_line = next(remaining, '')
            while atom_line and '-' * 69 not in atom_line:
                n_atoms += 1
                atom_line = next(remaining, '')
    if not n_atoms:
        return _stop('the Gaussian log has no input orientation')
    if not _holds_zero_point_energy(lines, 'Gaussian'):
        return _stop('the Gaussian log holds no zero-point energy')
    if 'opt' in (route or '').lower() and n_atoms > 13 and not iop:
        return _stop('the Gaussian log is of an optimization of more than 13 atoms without iop(2/9=2000)')
    if not matrix:
        return ArkaneHessian(False, 'the Gaussian frequency log prints no Cartesian force constant matrix')
    return ArkaneHessian(True, 'the Gaussian log prints a force constant matrix')


def _check_orca(path: str) -> ArkaneHessian:
    """
    Apply the conditions of Arkane's ORCA reader, for a log given by its absolute path: exactly one ``.hess`` file
    beside the log, holding a ``$hessian`` block.

    Args:
        path (str): The path of the log.

    Returns:
        ArkaneHessian: The answer and its reason.
    """
    directory = os.path.dirname(os.path.abspath(path))
    hess_files = [name for name in next(os.walk(directory), (directory, [], []))[2] if name.endswith('.hess')]
    if len(hess_files) != 1:
        return _stop(f'the ORCA log has {len(hess_files)} .hess files beside it instead of one')
    with open(os.path.join(directory, hess_files[0]), 'r', encoding='utf-8') as f:
        hessian_lines = f.readlines()
    if not _contains(hessian_lines, ('$hessian',)):
        return ArkaneHessian(False, 'the .hess file beside the ORCA log holds no $hessian block')
    return ArkaneHessian(True, 'the .hess file beside the ORCA log holds a force constant matrix')
