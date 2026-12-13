"""
An adapter for parsing Molpro log files.
"""

from abc import ABC
import math

import numpy as np
import pandas as pd
import re

from arc.common import NUMBER_BY_SYMBOL, SYMBOL_BY_NUMBER, is_str_float
from arc.constants import E_h_kJmol, bohr_to_angstrom
from arc.species.converter import xyz_from_data
from arc.parser.adapter import ESSAdapter
from arc.parser.factory import register_ess_adapter
from arc.parser.parser import _get_lines_from_file

MOLPRO_E_ELECT_METHODS = ('ccsd(t)-f12a', 'ccsd(t)-f12b', 'mrci+q', 'mrci')
MOLPRO_CLOSING_F12_LINE = 'closing_ccsd(t)-f12'
MOLPRO_F12B_BASES = ('vqz', 'v5z', 'v6z', 'v7z', 'v8z')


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

        The log is classified first, line by line from the top: ``f12`` when a line names both CCSD and F12,
        ``f12a`` when a line that names a basis names a VDZ or VTZ basis, ``f12b`` when it names a VQZ to V8Z basis,
        and ``mrci`` when a line names MRCI; such a line also clears the ``f12a`` and ``f12b`` flags that basis lines
        above it set, and a later basis line sets them again.

        A log without a geometry optimization (no ``PROGRAM * OPT`` header) is split into blocks, each starting at a
        ``PROGRAM *`` header, and the energy is that of the last block that has one
        (see :func:`_read_molpro_block_e_elect`):

        - For an ``f12`` log classified ``f12a`` or ``f12b``, the energy of a block is its first CCSD(T)-F12 energy
          line after a line containing ``F12a energy`` when the basis of the block is VDZ or VTZ, or ``F12b energy``
          when it is VQZ to V8Z. The basis of a block is the one named by the last ``SETTING BASIS`` line printed
          before it, and when that line names neither (or there is no such line), the log's classification
          (``F12a energy`` when ``f12a``).
        - Otherwise, for an ``mrci`` log, a block is an MRCI block when it prints an ``MRCI STATE`` energy or a
          ``(Davidson, relaxed reference)`` energy. The energy is the first Davidson energy of the last MRCI block;
          when that block has none, the first value under the last summary header naming ``MRCI``, ``MULTI`` and
          ``HF-SCF``; when there is no such header, the first Davidson energy of the last block that has one.

        A log with a geometry optimization, or one in which none of these energies is found, is read from its last
        line up, and the first line that yields an energy gives the energy (see :func:`_read_molpro_e_elect`); for an
        optimization this is the energy at the final geometry.

        The token, one of ``MOLPRO_E_ELECT_METHODS`` or ``None``, is:

        - ``'ccsd(t)-f12a'`` or ``'ccsd(t)-f12b'``: a line naming ``CCSD(T)-F12a`` or ``CCSD(T)-F12b`` (also the
          open-shell ``RHF-UCCSD(T)-F12a`` and ``RHF-UCCSD(T)-F12b`` lines); a block energy line naming neither and
          not a closing line (e.g., ``!RHF-UCCSD(T)-F12 energy``), named by the section it follows; or Molpro's
          closing ``CCSD(T)-F12/<basis> energy=`` line (also ``UCCSD(T)-F12/`` and ``RCCSD(T)-F12/``) whose value
          equals, to a relative tolerance of ``1e-9``, the value of the last ``CCSD(T)-F12a`` energy line of the log
          or that of its last ``CCSD(T)-F12b`` energy line, and not both.
        - ``'mrci+q'``: the ``(Davidson, relaxed reference)`` cluster-corrected energy of an ``mrci`` log.
        - ``'mrci'``: the first energy under a summary header naming ``MRCI``, ``MULTI`` and ``HF-SCF`` in an
          ``mrci`` log, the MRCI energy without a cluster correction.
        - ``None``: a closing ``CCSD(T)-F12/`` line that equals neither or both of those lines, a
          ``!RHF STATE  1.1 Energy`` line, a ``Total energy:`` line, a closing ``energy=`` line of another CCSD
          method, an RS2C energy line, and every line of a log in which a line names ``MRCI-F12``.

        Returns: tuple[float | None, str | None]
            The electronic energy in kJ/mol and its token. ``(None, None)`` when no line yields an energy.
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

        value, token = None, None
        if not any('PROGRAM * OPT' in line for line in lines):
            value, token = _read_molpro_block_e_elect(lines, f12=f12, f12a=f12a, f12b=f12b, mrci=mrci)
        if value is None:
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


def _read_molpro_block_e_elect(lines: list[str],
                               f12: bool,
                               f12a: bool,
                               f12b: bool,
                               mrci: bool,
                               ) -> tuple[float | None, str | None]:
    """
    The energy of the last block of a Molpro log without a geometry optimization that has one, and the line's kind.

    A block starts at a ``PROGRAM *`` header. For an ``f12`` log classified ``f12a`` or ``f12b``, the energy of a
    block is the value of its first line naming ``CCSD(T)-F12`` and ``energy`` whose last field is a number, after a
    line containing the section marker: ``F12a energy`` or ``F12b energy``, set by the last ``SETTING BASIS`` line
    read (VDZ or VTZ for F12a, VQZ to V8Z for F12b) and otherwise by the log's classification (F12a when ``f12a``).
    Its kind is ``'ccsd(t)-f12a'`` or ``'ccsd(t)-f12b'`` when the line names ``CCSD(T)-F12a`` or ``CCSD(T)-F12b``,
    ``MOLPRO_CLOSING_F12_LINE`` when it is a closing ``CCSD(T)-F12/<basis>`` line, and otherwise the variant of the
    marker it follows. When no block of such a log has an energy, or for a log that is not, an ``mrci`` log is read.
    A block is an MRCI block when it has a line naming ``MRCI STATE`` and ``Energy`` or a
    ``(Davidson, relaxed reference)`` value. The energy is the first Davidson value of the last MRCI block, of kind
    ``'mrci+q'``; when that block has none, the first value under the last summary header naming ``MRCI``,
    ``MULTI`` and ``HF-SCF``, of kind ``'mrci'``; when there is no such header, the first Davidson value of the last
    block that has one, of kind ``'mrci+q'``.

    Args:
        lines (list[str]): The lines of the log.
        f12 (bool): Whether a line names both CCSD and F12.
        f12a (bool): Whether the log is classified for the F12a energy.
        f12b (bool): Whether the log is classified for the F12b energy.
        mrci (bool): Whether a line names MRCI.

    Returns:
        tuple[float | None, str | None]: The energy in Hartree and the kind of the line it was read from.
            ``(None, None)`` when no block has an energy.
    """
    energy, kind = None, None
    if f12 and (f12a or f12b):
        default_section = ('F12a energy', 'ccsd(t)-f12a') if f12a else ('F12b energy', 'ccsd(t)-f12b')
        section_marker, section_kind = default_section
        in_section, block_energy_found = False, False
        for line in lines:
            if 'SETTING BASIS' in line:
                basis = line.lower()
                if 'vtz' in basis or 'vdz' in basis:
                    section_marker, section_kind = 'F12a energy', 'ccsd(t)-f12a'
                elif any(high_basis in basis for high_basis in MOLPRO_F12B_BASES):
                    section_marker, section_kind = 'F12b energy', 'ccsd(t)-f12b'
                else:
                    section_marker, section_kind = default_section
            if 'PROGRAM *' in line:
                in_section, block_energy_found = False, False
            if section_marker in line:
                in_section = True
            if in_section and not block_energy_found and 'CCSD(T)-F12' in line and 'energy' in line \
                    and is_str_float(line.split()[-1]):
                energy = float(line.split()[-1])
                if 'CCSD(T)-F12a' in line:
                    kind = 'ccsd(t)-f12a'
                elif 'CCSD(T)-F12b' in line:
                    kind = 'ccsd(t)-f12b'
                elif 'CCSD(T)-F12/' in line:
                    kind = MOLPRO_CLOSING_F12_LINE
                else:
                    kind = section_kind
                block_energy_found = True
    if energy is None and mrci:
        davidson_by_block, mrci_by_block, table_energy = [None], [False], None
        for line, next_line in zip(lines, lines[1:] + ['']):
            if 'PROGRAM *' in line:
                davidson_by_block.append(None)
                mrci_by_block.append(False)
            tokens = line.split()
            if '(Davidson, relaxed reference)' in line and len(tokens) > 3 and is_str_float(tokens[3]):
                mrci_by_block[-1] = True
                if davidson_by_block[-1] is None:
                    davidson_by_block[-1] = float(tokens[3])
            if 'MRCI STATE' in line and 'Energy' in line:
                mrci_by_block[-1] = True
            next_tokens = next_line.split()
            if 'MRCI' in line and 'MULTI' in line and 'HF-SCF' in line and next_tokens \
                    and is_str_float(next_tokens[0]):
                table_energy = float(next_tokens[0])
        mrci_blocks = [index for index, is_mrci_block in enumerate(mrci_by_block) if is_mrci_block]
        if mrci_blocks and davidson_by_block[mrci_blocks[-1]] is not None:
            energy, kind = davidson_by_block[mrci_blocks[-1]], 'mrci+q'
        elif table_energy is not None:
            energy, kind = table_energy, 'mrci'
        else:
            energy = next((value for value in reversed(davidson_by_block) if value is not None), None)
            kind = 'mrci+q' if energy is not None else None
    return energy, kind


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


register_ess_adapter('molpro', MolproParser)
