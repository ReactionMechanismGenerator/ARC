"""
An adapter for parsing Molpro log files.
"""

from abc import ABC
import math

import numpy as np
import pandas as pd
import re

from arc.common import NUMBER_BY_SYMBOL, SYMBOL_BY_NUMBER, get_finite_float, is_str_float
from arc.constants import E_h_kJmol, bohr_to_angstrom
from arc.species.converter import xyz_from_data
from arc.parser.adapter import ESSAdapter
from arc.parser.factory import register_ess_adapter
from arc.parser.parser import _get_lines_from_file

MOLPRO_E_ELECT_METHODS = ('ccsd(t)-f12a', 'ccsd(t)-f12b', 'mrci+q', 'mrci')
MOLPRO_CLOSING_F12_LINE = 'closing_ccsd(t)-f12'
MOLPRO_F12B_BASES = ('vqz', 'v5z', 'v6z', 'v7z', 'v8z')
F12_COMMAND_PATTERN = re.compile(r'^\s*\{?\s*(?:[a-z]+-)?[a-z]*ccsd\(t\)-f12([abc])?\s*(?:[,}].*)?$', re.IGNORECASE)
F12_ENERGY_PATTERN = re.compile(r'CCSD\(T\)-F12([abcABC])?')
F12_SECTION_MARKERS = {variant: f'F12{variant} energy' for variant in 'abc'}


class MolproParser(ESSAdapter, ABC):
    """
    A class for parsing Molpro log files.

    Args:
        log_file_path (str): The path to the log file to be parsed.
    """
    def __init__(self, log_file_path: str):
        super().__init__(log_file_path=log_file_path)

    def logfile_contains_errors(self) -> str | None:
        """
        Check if the ESS log file contains any errors.

        Returns: str | None
            ``None`` if the log file is free of errors, otherwise the error is returned as a string.
        """
        with open(self.log_file_path, 'r') as f:
            lines = f.readlines()[-100:]
        for line in reversed(lines):
            if 'Error' in line or 'error' in line.lower():
                if 'dimension' in line.lower():
                    return 'Memory error: dimension too large'
                elif 'convergence' in line.lower():
                    return 'Convergence failure'
                elif 'syntax' in line.lower():
                    return 'Syntax error in input'
                elif 'integral' in line.lower():
                    return 'Integral calculation error'
                return line.strip()
        return None

    def parse_geometry(self) -> dict[str, tuple] | None:
        """
        Parse the xyz geometry from an ESS log file.
        The ``ATOMIC COORDINATES`` block is reported by Molpro in Bohr and is converted to Angstrom.

        Returns: dict[str, tuple] | None
            The cartesian geometry in Angstrom.
        """
        lines = _get_lines_from_file(self.log_file_path)
        coords = []
        numbers = []

        # Look for geometry in optimization output
        for i in range(len(lines)-1, -1, -1):
            if 'Current geometry' in lines[i]:
                j = i + 4  # Skip header lines
                while j < len(lines) and lines[j].strip():
                    parts = lines[j].split()
                    if len(parts) >= 5:
                        try:
                            atom_symbol = parts[0].capitalize()
                            # Convert symbol to atomic number
                            atomic_number = next(k for k, v in SYMBOL_BY_NUMBER.items() if v == atom_symbol)
                            numbers.append(atomic_number)
                            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
                        except (ValueError, StopIteration):
                            continue
                    j += 1
                if coords:
                    return xyz_from_data(coords=np.array(coords), numbers=np.array(numbers))

        for i, line in enumerate(lines):
            if 'ATOMIC COORDINATES' in line:
                coords = []
                numbers = []
                reading = False
                j = i + 1
                while j < len(lines):
                    parts = lines[j].split()
                    if len(parts) >= 6 and parts[0].isdigit():
                        try:
                            atomic_number = NUMBER_BY_SYMBOL[parts[1].capitalize()]
                            xyz_bohr = [float(parts[3]), float(parts[4]), float(parts[5])]
                        except (ValueError, KeyError):
                            j += 1
                            continue
                        numbers.append(atomic_number)
                        coords.append([coord * bohr_to_angstrom for coord in xyz_bohr])
                        reading = True
                    elif reading:
                        break
                    j += 1
                if coords:
                    return xyz_from_data(coords=np.array(coords), numbers=np.array(numbers))
        return None

    def parse_frequencies(self) -> np.ndarray | None:
        """
        Parse the frequencies from a freq job output file.

        Returns: np.ndarray | None
            The parsed frequencies (in cm^-1).
        """
        frequencies = list()
        lines = _get_lines_from_file(self.log_file_path)
        read = False
        for line in lines:
            if 'Nr' in line and '[1/cm]' in line:
                continue
            if 'Vibration' in line and 'Wavenumber' in line and 'Low' not in line:
                read = True
                continue
            if read:
                if not line.strip() or '----' in line:
                    read = False
                    break
                try:
                    freq = float(line.split()[-1])
                    frequencies.append(freq)
                except (ValueError, IndexError):
                    continue
        if frequencies:
            return np.array(frequencies, dtype=np.float64)
        return None

    def parse_normal_mode_displacement(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Parse frequencies and normal mode displacement.

        Returns: tuple[np.ndarray | None, np.ndarray | None]
            The frequencies (in cm^-1) and the normal mode displacements.
        """
        # Not implemented for Molpro.
        return None, None

    def parse_t1(self) -> float | None:
        """
        Parse the T1 diagnostic of the coupled cluster calculation.

        Open-shell Molpro output prints a T1 diagnostic for the RMP2 step that precedes UCCSD/RCCSD.
        Lines between a line starting an MP2 step and the next "Starting ... CCSD" header are skipped,
        so the value returned is the first one printed by the CCSD step itself.

        Returns: float | None
            The T1 diagnostic.
        """
        in_mp2 = False
        with open(self.log_file_path, 'r') as f:
            for line in f:
                if 'Starting' in line and 'MP2' in line:
                    in_mp2 = True
                elif 'Starting' in line and 'CCSD' in line:
                    in_mp2 = False
                elif 'T1 diagnostic' in line and not in_mp2:
                    value = line.split()[-1]
                    if is_str_float(value):
                        return float(value)
        return None

    def parse_e_elect(self) -> float | None:
        """
        Parse the electronic energy from an sp job output file, the energy of :meth:`parse_e_elect_and_method`.

        Returns: float | None
            The electronic energy in kJ/mol.
        """
        return self.parse_e_elect_and_method()[0]

    def parse_e_elect_and_method(self) -> tuple[float | None, str | None]:
        """
        Parse the electronic energy from an sp job output file, together with the token of the energy it is.

        A log without a geometry optimization (no ``PROGRAM * OPT`` header) is first classified by
        ``get_molpro_sp_method``. For an MRCI log, the energy is the first Davidson-corrected energy with a relaxed
        reference, or, when the log prints none, the value on the line after the first MRCI/MULTI/HF-SCF table
        header. Any other log that ``is_molpro_f12_calculation`` identifies is a CCSD(T)-F12 log: its variant is given
        by ``get_molpro_f12_variant`` and its energy by ``get_first_f12_energy``. In these cases the first matching
        line decides, and ``(None, None)`` is returned if its value is not a finite number, if no line matches, or if
        the F12 variant cannot be determined.

        A log with a geometry optimization, or one that is neither MRCI nor CCSD(T)-F12, is read from its last line
        up, and the first line that yields an energy gives the energy (see :func:`_read_molpro_e_elect`); for an
        optimization this is the energy at the final geometry.

        The token, one of ``MOLPRO_E_ELECT_METHODS`` or ``None``, is:

        - ``'ccsd(t)-f12a'`` or ``'ccsd(t)-f12b'``: the variant read from a CCSD(T)-F12 log without a geometry
          optimization; in the reverse read, a line naming ``CCSD(T)-F12a`` or ``CCSD(T)-F12b``, or Molpro's closing
          ``CCSD(T)-F12/<basis> energy=`` line (also ``UCCSD(T)-F12/`` and ``RCCSD(T)-F12/``) whose value equals, to
          a relative tolerance of ``1e-9``, the value of the last ``CCSD(T)-F12a`` energy line of the log or that of
          its last ``CCSD(T)-F12b`` energy line, and not both.
        - ``'mrci+q'``: the ``(Davidson, relaxed reference)`` cluster-corrected energy of an MRCI log.
        - ``'mrci'``: the first energy under a summary header naming ``MRCI``, ``MULTI`` and ``HF-SCF`` in an MRCI
          log, the MRCI energy without a cluster correction.
        - ``None``: the F12c variant, a closing ``CCSD(T)-F12/`` line that equals neither or both of those lines in
          the reverse read, a ``!RHF STATE  1.1 Energy`` line, a ``Total energy:`` line, a closing ``energy=`` line of
          another CCSD method, an RS2C energy line, and every line of a log in which a line names ``MRCI-F12``.

        Returns: tuple[float | None, str | None]
            The electronic energy in kJ/mol and its token. ``(None, None)`` when no energy is read.
        """
        lines = _get_lines_from_file(self.log_file_path)

        f12, f12a, f12b, mrci, mrci_f12 = False, False, False, False, False
        for line in lines:
            if 'basis' in line.lower():
                if 'vtz' in line.lower() or 'vdz' in line.lower():
                    f12a = True
                elif any(high_basis in line.lower() for high_basis in MOLPRO_F12B_BASES):
                    f12b = True
            if 'ccsd' in line.lower() and 'f12' in line.lower():
                f12 = True
            if 'mrci' in line.lower():
                mrci = True
                f12a, f12b = False, False
            if 'mrci-f12' in line.lower():
                mrci_f12 = True

        if not any('PROGRAM * OPT' in line for line in lines):
            method = get_molpro_sp_method(lines)
            if method == 'mrci':
                value = get_first_mrci_energy(lines)
                if value is None:
                    return None, None
                token = 'mrci+q' if any('(Davidson, relaxed reference)' in line for line in lines) else 'mrci'
                return value * E_h_kJmol, None if mrci_f12 else token
            if is_molpro_f12_calculation(lines):
                variant, explicit = get_molpro_f12_variant(lines, method)
                value = get_first_f12_energy(lines, variant, explicit) if variant is not None else None
                if value is None:
                    return None, None
                token = f'ccsd(t)-f12{variant}'
                return value * E_h_kJmol, token if token in MOLPRO_E_ELECT_METHODS and not mrci_f12 else None

        value, token = _read_molpro_e_elect(lines, f12=f12, f12a=f12a, f12b=f12b, mrci=mrci)
        if value is None:
            return None, None
        if token == MOLPRO_CLOSING_F12_LINE:
            token = _closing_f12_variant(lines, value)
        return value * E_h_kJmol, None if mrci_f12 else token

    def parse_zpe_correction(self) -> float | None:
        """
        Determine the calculated ZPE correction (E0 - e_elect) from a frequency output file.

        Returns: float | None
            The calculated zero point energy in kJ/mol.
        """
        zpe = None
        with open(self.log_file_path, 'r') as f:
            lines = f.readlines()

        for i, line in enumerate(lines):
            if 'Electronic Energy at 0 [K]:' in line:
                try:
                    electronic_energy = float(line.split()[5])
                    next_line = lines[i + 1]
                    ee_plus_zpe = float(next_line.split()[5])
                    zpe = (ee_plus_zpe - electronic_energy) * E_h_kJmol
                    break
                except (IndexError, ValueError):
                    continue

        return zpe

    def parse_1d_scan_energies(self) -> tuple[list[float] | None, list[float] | None]:
        """
        Parse the 1D torsion scan energies from an ESS log file.

        Returns: tuple[list[float] | None, list[float] | None]
            The electronic energy in kJ/mol and the dihedral scan angle in degrees.
        """
        # Not implemented for Molpro.
        return None, None

    def parse_1d_scan_coords(self) -> list[dict[str, tuple]] | None:
        """
        Parse the 1D torsion scan coordinates from an ESS log file.

        Returns: list[dict[str, tuple]]
            The Cartesian coordinates for each scan point.
        """
        # Not implemented for Molpro.
        return None

    def parse_irc_traj(self) -> list[dict[str, tuple]] | None:
        """
        Parse the IRC trajectory coordinates from an ESS log file.

        Returns: list[dict[str, tuple]]
            The Cartesian coordinates for each scan point.
        """
        # Not implemented for Molpro.
        return None

    def parse_scan_conformers(self) -> pd.DataFrame | None:
        """
        Parse all internal coordinates of scan conformers into a DataFrame.

        Returns:
            pd.DataFrame: DataFrame containing internal coordinates for all conformers
        """
        # Not implemented for Molpro.
        return None

    def parse_nd_scan_energies(self) -> dict | None:
        """
        Parse the ND torsion scan energies from an ESS log file.

        Returns: dict
            The "results" dictionary
        """
        # Not implemented for Molpro.
        return None

    def parse_dipole_moment(self) -> float | None:
        """
        Parse the dipole moment in Debye from an opt job output file.

        Returns: float | None
            The dipole moment in Debye.
        """
        with open(self.log_file_path, 'r') as f:
            for line in f:
                if 'dipole moment' in line.lower() and '/debye' in line.lower():
                    # Example: Dipole moment /Debye                   2.96069859     0.00000000     0.00000000
                    try:
                        parts = line.split()
                        dm_x, dm_y, dm_z = float(parts[-3]), float(parts[-2]), float(parts[-1])
                        return (dm_x**2 + dm_y**2 + dm_z**2)**0.5
                    except (ValueError, IndexError):
                        continue
        return None

    def parse_polarizability(self) -> float | None:
        """
        Parse the polarizability from a freq job output file, returns the value in Angstrom^3.

        Returns: float | None
            The polarizability in Angstrom^3.
        """
        # Not implemented for Molpro.
        return None

    def parse_ess_version(self) -> str | None:
        """
        Parse the Molpro version string, e.g. ``'Molpro 2015.1.37'``.

        Scans the header block, being the first 200 lines of the log file. Returns the value of a
        ``NAME      : 2015.1.37`` entry if one is present there, otherwise the value taken from a
        ``Version 2022.3 linked Wed Nov 30 06:40:34 2022`` banner line.
        """
        banner_version = None
        with open(self.log_file_path, 'r') as f:
            for i, line in enumerate(f):
                if i >= 200:
                    break
                match = re.match(r'\s*NAME\s*:\s*([\d.]+)', line)
                if match:
                    return f'Molpro {match.group(1)}'
                if banner_version is None:
                    match = re.search(r'Version\s+([\d.]+)\s+linked', line)
                    if match:
                        banner_version = match.group(1)
        return f'Molpro {banner_version}' if banner_version is not None else None


def _read_molpro_e_elect(lines: list[str],
                         f12: bool,
                         f12a: bool,
                         f12b: bool,
                         mrci: bool,
                         ) -> tuple[float | None, str | None]:
    """
    The energy of the first line, read from the last line of a Molpro log up, that yields one, and the line's kind.

    The kind is ``'ccsd(t)-f12a'`` for a ``CCSD(T)-F12a`` energy line of an ``f12`` and ``f12a`` log,
    ``'ccsd(t)-f12b'`` for a ``CCSD(T)-F12b`` energy line of an ``f12`` and ``f12b`` log,
    ``MOLPRO_CLOSING_F12_LINE`` for a closing ``CCSD(T)-F12/<basis> energy=`` line, ``'mrci+q'`` for the
    ``(Davidson, relaxed reference)`` line and ``'mrci'`` for the first value under an ``MRCI``, ``MULTI``,
    ``HF-SCF`` summary header of an ``mrci`` log, and ``None`` for a ``!RHF STATE  1.1 Energy`` line, a
    ``Total energy:`` line, another closing ``energy=`` line of a CCSD method or an RS2C energy line.

    Args:
        lines (list[str]): The lines of the log.
        f12 (bool): Whether a line names both CCSD and F12.
        f12a (bool): Whether the log is classified for the F12a energy.
        f12b (bool): Whether the log is classified for the F12b energy.
        mrci (bool): Whether a line names MRCI.

    Returns:
        tuple[float | None, str | None]: The energy in Hartree and the kind of the line it was read from.
            ``(None, None)`` when no line yields an energy.
    """
    for line in reversed(lines):
        if f12 and f12a and ('CCSD(T)-F12a' in line or 'CCSD(T)-F12/' in line) and 'energy' in line:
            try:
                return float(line.split()[-1]), \
                    'ccsd(t)-f12a' if 'CCSD(T)-F12a' in line else MOLPRO_CLOSING_F12_LINE
            except (ValueError, IndexError):
                continue

        elif f12 and f12b and 'CCSD(T)-F12b' in line and 'energy' in line:
            try:
                return float(line.split()[-1]), 'ccsd(t)-f12b'
            except (ValueError, IndexError):
                continue

        elif mrci:
            if '(Davidson, relaxed reference)' in line:
                try:
                    return float(line.split()[3]), 'mrci+q'
                except (ValueError, IndexError):
                    continue
            if 'MRCI' in line and 'MULTI' in line and 'HF-SCF' in line:
                try:
                    idx = lines.index(line)
                    if idx + 1 < len(lines):
                        energy_line = lines[idx + 1].split()
                        if energy_line:
                            return float(energy_line[0]), 'mrci'
                except (ValueError, IndexError):
                    continue

        if '!RHF STATE  1.1 Energy' in line:
            try:
                return float(line.split()[-1]), None
            except (ValueError, IndexError):
                continue

        if 'Total energy:' in line:
            try:
                return float(line.split()[-1]), None
            except (ValueError, IndexError):
                continue

        if 'CCSD' in line and 'energy=' in line:
            try:
                return float(line.split()[-1]), MOLPRO_CLOSING_F12_LINE if 'CCSD(T)-F12/' in line else None
            except (ValueError, IndexError):
                continue

        if 'RS2C' in line and 'energy' in line and is_str_float(line.split()[-1]):
            return float(line.split()[-1]), None

    return None, None


def _closing_f12_variant(lines: list[str], value: float) -> str | None:
    """
    The F12 variant a closing ``CCSD(T)-F12/<basis> energy=`` value of a Molpro log is.

    Args:
        lines (list[str]): The lines of the log.
        value (float): The closing line's energy in Hartree.

    Returns:
        str | None: ``'ccsd(t)-f12a'`` or ``'ccsd(t)-f12b'`` when ``value`` equals, to a relative tolerance of
            ``1e-9``, the value of the last line of the log naming ``CCSD(T)-F12a`` or ``CCSD(T)-F12b`` and
            ``energy`` whose last field is a number, and not both; ``None`` otherwise.
    """
    variants = list()
    for token, label in (('ccsd(t)-f12a', 'CCSD(T)-F12a'), ('ccsd(t)-f12b', 'CCSD(T)-F12b')):
        for line in reversed(lines):
            if label in line and 'energy' in line:
                try:
                    stated = float(line.split()[-1])
                except (ValueError, IndexError):
                    continue
                if math.isclose(stated, value, rel_tol=1e-9, abs_tol=0.0):
                    variants.append(token)
                break
    return variants[0] if len(variants) == 1 else None


def get_molpro_sp_method(lines: list[str]) -> str | None:
    """
    Classify a Molpro sp output as CCSD(T)-F12a, CCSD(T)-F12b or MRCI.

    Lines are read from the top. A line containing ``basis`` marks a vdz/vtz basis or a vqz-or-larger
    basis, a line otherwise containing both ``ccsd`` and ``f12`` marks CCSD-F12, and a line otherwise
    containing ``mrci`` marks MRCI and ends the reading. Once a basis is marked, reading also ends at
    the next line containing ``point group``. All matching is case-insensitive.

    Args:
        lines (list[str]): The lines of the output file.

    Returns: str | None
        ``'mrci'``; ``'f12a'`` for CCSD-F12 with a vdz/vtz basis; ``'f12b'`` for CCSD-F12 with only a
        vqz-or-larger basis; ``None`` if reading reaches the end of the output or none of these applies.
    """
    f12, f12a, f12b = False, False, False
    for line in lines:
        lower_line = line.lower()
        if 'basis' in lower_line:
            if 'vtz' in lower_line or 'vdz' in lower_line:
                f12a = True
            elif any(high_basis in lower_line for high_basis in MOLPRO_F12B_BASES):
                f12b = True
        elif 'ccsd' in lower_line and 'f12' in lower_line:
            f12 = True
        elif 'mrci' in lower_line:
            return 'mrci'
        elif 'point group' in lower_line and (f12a or f12b):
            break
    else:
        return None
    if f12 and f12a:
        return 'f12a'
    if f12 and f12b:
        return 'f12b'
    return None


def get_molpro_f12_command_letters(lines: list[str]) -> list[str]:
    """
    Get the variant letters of the CCSD(T)-F12 method commands in a Molpro input echo.

    The input echo is the lines before the first ``PROGRAM *`` header. Each line is cut at ``!``, which
    starts a comment, and split at ``;`` into commands. A command such as ``ccsd(t)-f12``,
    ``{uccsd(t)-f12b}`` or ``ccsd(t)-f12c,maxit=100`` is a CCSD(T)-F12 method command. Matching is
    case-insensitive.

    Args:
        lines (list[str]): The lines of the output file.

    Returns: list[str]
        The letter of each CCSD(T)-F12 method command in order, ``'a'``, ``'b'`` or ``'c'``, or ``''``
        for a command without a letter.
    """
    letters = list()
    for line in lines:
        if 'program *' in line.lower():
            break
        for command in line.split('!')[0].split(';'):
            match = F12_COMMAND_PATTERN.match(command)
            if match is not None:
                letters.append(match.group(1).lower() if match.group(1) else '')
    return letters


def is_molpro_f12_calculation(lines: list[str]) -> bool:
    """
    Check whether a Molpro output holds a CCSD(T)-F12 calculation.

    It does if its input echo has a CCSD(T)-F12 method command, if a line contains an ``F12a energy``,
    ``F12b energy`` or ``F12c energy`` section marker, or if a line contains both ``energy`` and
    ``CCSD(T)-F12``. The name of a basis is not considered.

    Args:
        lines (list[str]): The lines of the output file.

    Returns: bool
        Whether the output holds a CCSD(T)-F12 calculation.
    """
    if get_molpro_f12_command_letters(lines):
        return True
    return any(any(marker in line for marker in F12_SECTION_MARKERS.values())
               or ('energy' in line and F12_ENERGY_PATTERN.search(line) is not None) for line in lines)


def get_molpro_f12_variant(lines: list[str],
                           method: str | None = None,
                           ) -> tuple[str | None, bool]:
    """
    Get the CCSD(T)-F12 variant of a Molpro sp output.

    If the first CCSD(T)-F12 method command of the input echo names a variant, e.g. ``ccsd(t)-f12b``
    or ``uccsd(t)-f12a``, that variant is returned. Otherwise the basis decides: ``'a'`` if ``method``
    is ``'f12a'``, ``'b'`` if it is ``'f12b'``; failing that, the first line that contains ``basis``
    or starts with ``default`` and names a vdz/vtz basis gives ``'a'``, and a vqz-or-larger one
    ``'b'``. All matching is case-insensitive.

    Args:
        lines (list[str]): The lines of the output file.
        method (str, optional): The classification returned by ``get_molpro_sp_method``.

    Returns: tuple[str | None, bool]
        The variant, ``'a'``, ``'b'`` or ``'c'``, or ``None`` if it cannot be determined; and whether
        the method command names it.
    """
    letters = get_molpro_f12_command_letters(lines)
    if letters and letters[0]:
        return letters[0], True
    if method in ('f12a', 'f12b'):
        return method[-1], False
    for line in lines:
        lower_line = line.lower()
        if 'basis' in lower_line or lower_line.strip().startswith('default'):
            if 'vtz' in lower_line or 'vdz' in lower_line:
                return 'a', False
            if any(high_basis in lower_line for high_basis in MOLPRO_F12B_BASES):
                return 'b', False
    return None, False


def get_first_f12_energy(lines: list[str],
                         variant: str = 'a',
                         explicit: bool = False,
                         ) -> float | None:
    """
    Get the first CCSD(T)-F12 energy of a given variant from a Molpro output.

    A section of the variant opens at a line containing ``F12<variant> energy`` (e.g. ``F12a energy``)
    and closes at a line that contains another variant's marker but not its own. An energy line is a
    line containing ``energy`` and ``CCSD(T)-F12``. It counts if the letter right after
    ``CCSD(T)-F12`` is the variant (in either case), wherever the line is. A line with no letter there
    counts if it is inside a section of the variant, or, when ``explicit`` is ``True`` and the output
    has no section marker of any variant, wherever it is. A line whose letter names another variant
    never counts. The first line that counts gives the energy as its last token.

    Args:
        lines (list[str]): The lines of the output file.
        variant (str, optional): The variant, ``'a'``, ``'b'`` or ``'c'``.
        explicit (bool, optional): Whether the method command names the variant.

    Returns: float | None
        The energy in Hartree. ``None`` if the last token of the first line that counts is not a
        finite number, or if no line counts.
    """
    marker = F12_SECTION_MARKERS[variant]
    other_markers = [other_marker for other, other_marker in F12_SECTION_MARKERS.items() if other != variant]
    unlettered_anywhere = explicit and not any(section_marker in line for line in lines
                                               for section_marker in F12_SECTION_MARKERS.values())
    in_section = False
    for line in lines:
        if marker in line:
            in_section = True
        elif any(other_marker in line for other_marker in other_markers):
            in_section = False
        if 'energy' not in line:
            continue
        match = F12_ENERGY_PATTERN.search(line)
        if match is None:
            continue
        letter = match.group(1).lower() if match.group(1) else None
        if letter == variant or (letter is None and (in_section or unlettered_anywhere)):
            return get_finite_float(line.split()[-1])
    return None


def get_first_mrci_energy(lines: list[str]) -> float | None:
    """
    Get the first MRCI energy of a Molpro output, preferring the Davidson-corrected one.

    The energy is the fourth token of the first line containing ``(Davidson, relaxed reference)``.
    If no line contains it, the energy is the first token of the line after the first line containing
    ``MRCI``, ``MULTI`` and ``HF-SCF``.

    Args:
        lines (list[str]): The lines of the output file.

    Returns: float | None
        The energy in Hartree. ``None`` if the token read is not a finite number, or if neither line
        exists.
    """
    for line in lines:
        if '(Davidson, relaxed reference)' in line:
            tokens = line.split()
            return get_finite_float(tokens[3]) if len(tokens) > 3 else None
    for line, next_line in zip(lines, lines[1:]):
        if 'MRCI' in line and 'MULTI' in line and 'HF-SCF' in line:
            tokens = next_line.split()
            return get_finite_float(tokens[0]) if tokens else None
    return None


register_ess_adapter('molpro', MolproParser)
