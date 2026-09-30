"""
An adapter for parsing Q-Chem log files.
"""

from abc import ABC

import numpy as np
import re
from typing import TYPE_CHECKING

from arc.common import is_str_float, is_str_int
from arc.constants import E_h_kJmol, bohr_to_angstrom
from arc.species.converter import xyz_from_data
from arc.parser.adapter import ESSAdapter
from arc.parser.factory import register_ess_adapter
from arc.parser.parser import _get_lines_from_file, s_squared_expected_from_multiplicity

if TYPE_CHECKING:
    import pandas as pd


def _read_last_orientation(lines: list[str], stop: int) -> dict[str, tuple] | None:
    """
    Read the last complete 'Standard Nuclear Orientation' table that starts before line ``stop``.

    A table is complete if every row is a numeric ``index, symbol, x, y, z`` row and the rows are closed by a dashed
    line.

    Args:
        lines (list[str]): The lines of the output file.
        stop (int): The index of the line before which the table starts.

    Returns: dict[str, tuple] | None
        The geometry, or ``None`` if there is no complete table.
    """
    for i in range(min(stop, len(lines)) - 1, -1, -1):
        if 'Standard Nuclear Orientation' not in lines[i]:
            continue
        coords, symbols = list(), list()
        j = i + 3
        while j < len(lines) and lines[j].strip() and '---' not in lines[j]:
            parts = lines[j].split()
            if len(parts) >= 5 and is_str_int(parts[0]) and all(is_str_float(part) for part in parts[2:5]):
                symbols.append(parts[1])
                coords.append([float(part) for part in parts[2:5]])
                j += 1
            else:
                break
        if coords and j < len(lines) and '---' in lines[j]:
            return xyz_from_data(coords=np.array(coords), symbols=symbols)
    return None


class QChemParser(ESSAdapter, ABC):
    """
    A class for parsing Q-Chem log files.

    Args:
        log_file_path (str): The path to the log file to be parsed.
    """
    def __init__(self, log_file_path: str):
        super().__init__(log_file_path=log_file_path)

    def logfile_contains_errors(self) -> str | None:
        """
        Check if the Q-Chem log file contains any errors.

        Returns: str | None
            None if no errors, else error message string.
        """
        lines = _get_lines_from_file(self.log_file_path)[-500:]
        for line in reversed(lines):
            if 'SCF failed' in line:
                return 'SCF failed'
            if 'Invalid charge/multiplicity combination' in line:
                return 'Invalid charge/multiplicity combination'
            if 'MAXIMUM OPTIMIZATION CYCLES REACHED' in line:
                return 'Maximum optimization cycles reached'
            if 'error' in line.lower():
                ignore_conditions = [
                    'DIIS' in line,
                    'gprntSymmMtrx' in line,
                    'Relative error' in line,
                    'zonesort' in line
                ]
                if not any(ignore_conditions):
                    return line.strip()
        return None

    def parse_geometry(self) -> dict[str, tuple] | None:
        """
        Parse the xyz geometry from an ESS log file.

        Returns: dict[str, tuple] | None
            The cartesian geometry.
        """
        lines = _get_lines_from_file(self.log_file_path)
        coords , symbols = list(), list()
        for i in range(len(lines)):
            if 'Standard Nuclear Orientation' in lines[i]:
                j = i + 3  # Skip to first data line after header
                while j < len(lines) and lines[j].strip() and '---' not in lines[j]:
                    parts = lines[j].split()
                    if len(parts) >= 5:  # Require at least 5 columns
                        try:
                            symbol = parts[1]
                            x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                            symbols.append(symbol)
                            coords.append([x, y, z])
                        except (ValueError, IndexError):
                            pass
                    j += 1
                if coords:
                    return xyz_from_data(coords=np.array(coords), symbols=symbols)
        return None

    def parse_frequencies(self) -> np.ndarray | None:
        """
        Parse the frequencies from a freq job output file.

        Returns: np.ndarray | None
            The parsed frequencies (in cm^-1).
        """
        frequencies = []
        lines = _get_lines_from_file(self.log_file_path)
        for line in lines:
            if 'Frequency:' in line:
                # Example: Frequency:  1234.56  -567.89  3456.78
                parts = line.replace('Frequency:', '').split()
                for freq_str in parts:
                    try:
                        freq = float(freq_str)
                        frequencies.append(freq)
                    except ValueError:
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
        # Not implemented for Q-Chem.
        return None, None

    def parse_t1(self) -> float | None:
        """
        Parse the T1 parameter from a CC calculation.

        Returns: float | None
            The T1 parameter.
        """
        # Not implemented for Q-Chem.
        return None

    def parse_s_squared(self) -> dict[str, float | None] | None:
        """
        Parse the S**2 spin-contamination diagnostic from a Q-Chem UHF/UKS log.

        Q-Chem prints, for an unrestricted reference, a line such as::

            <S^2> = 0.7572

        The value of record is the *last* such line on the log (the converged
        SCF). Restricted (closed-shell) references don't print ``<S^2>``, so
        this returns ``None`` for them. Q-Chem has no spin-contaminant
        annihilation step, so ``s_squared_annihilated`` is always ``None``.
        The ideal ``S(S+1)`` is computed from the multiplicity read off the
        echoed ``$molecule`` block (``<charge> <multiplicity>``).

        Returns: dict[str, float | None] | None
            ``{'s_squared': float, 's_squared_expected': float | None,
               's_squared_annihilated': None}`` or ``None``.
        """
        lines = _get_lines_from_file(self.log_file_path)
        s_squared, multiplicity = None, None
        in_molecule = False
        for line in lines:
            if '<S^2>' in line:
                match = re.search(r'<S\^2>\s*=\s*([-+]?\d*\.?\d+)', line)
                if match:
                    try:
                        s_squared = float(match.group(1))
                    except ValueError:
                        continue
            elif multiplicity is None:
                if '$molecule' in line:
                    in_molecule = True
                elif in_molecule and line.strip():
                    tokens = line.split()
                    if len(tokens) >= 2:
                        if is_str_int(tokens[1]):
                            multiplicity = int(tokens[1])
                    in_molecule = False
        if s_squared is None:
            return None
        return {
            's_squared': s_squared,
            's_squared_expected': s_squared_expected_from_multiplicity(multiplicity),
            's_squared_annihilated': None,
        }

    def parse_e_elect(self) -> float | None:
        """
        Parse the electronic energy from an sp job output file.

        Returns: float | None
            The electronic energy in kJ/mol.
        """
        preferred_energy, alternative_energy = None, None
        with open(self.log_file_path, 'r') as f:
            for line in f:
                # Preferred source: optimization final energy
                if 'Final energy is' in line:
                    try:
                        preferred_energy = float(line.split()[-1])
                    except (ValueError, IndexError):
                        continue

                # Alternative source: single-point energy
                if 'Total energy in the final basis set' in line:
                    try:
                        alternative_energy = float(line.split()[-1])
                    except (ValueError, IndexError):
                        continue
        # Prioritize optimized energy, fallback to single-point energy
        energy = preferred_energy if preferred_energy is not None else alternative_energy
        if energy is not None:
            return energy * E_h_kJmol
        return None

    def parse_zpe_correction(self) -> float | None:
        """
        Determine the calculated ZPE correction (E0 - e_elect) from a frequency output file.

        Returns: float | None
            The calculated zero point energy in kJ/mol.
        """
        zpe = None
        with open(self.log_file_path, 'r') as f:
            for line in f:
                if 'zero point vibrational energy' in line.lower():
                    # Zero point vibrational energy:       47.343 kcal/mol
                    try:
                        zpe = float(line.split()[-2])
                        break
                    except (ValueError, IndexError):
                        continue
        if zpe is not None:
            return zpe * 4.184 # kcal/mol to kj/mol
        return None

    def parse_1d_scan_energies(self) -> tuple[list[float] | None, list[float] | None]:
        """
        Parse the 1D torsion scan energies from an ESS log file.

        Returns: tuple[list[float] | None, list[float] | None]
            The electronic energy in kJ/mol and the dihedral scan angle in degrees.
        """
        # Not implemented for Q-Chem.
        return None, None

    def parse_1d_scan_coords(self) -> list[dict[str, tuple]] | None:
        """
        Parse the 1D torsion scan coordinates from an ESS log file.

        Returns: list[dict[str, tuple]]
            The Cartesian coordinates for each scan point.
        """
        # Not implemented for Q-Chem.
        return None

    def parse_irc_traj(self) -> list[dict[str, tuple]] | None:
        """
        Parse the IRC trajectory coordinates from an ESS log file.

        Returns: list[dict[str, tuple]]
            The Cartesian coordinates for each scan point.
        """
        # Not implemented for Q-Chem.
        return None

    def parse_irc_start_geometry(self) -> dict[str, tuple] | None:
        """
        Parse the first geometry the job printed (the TS for an IRC log, the starting geometry for an optimization
        log): the first ``Standard Nuclear Orientation`` table of the output, that of its first job, which in an IRC
        output is the ``freq`` job that precedes the ``rpath`` job. Its rows are in the atom order of the job's
        input, in a frame that differs from that of the input by a rigid-body motion where Q-Chem reorients the
        molecule.

        Returns: dict[str, tuple] | None
            The Cartesian coordinates, or ``None`` when the log has no such table or its first table is incomplete.
        """
        lines = _get_lines_from_file(self.log_file_path)
        for idx, line in enumerate(lines):
            if 'Standard Nuclear Orientation' in line:
                return _read_last_orientation(lines, idx + 1)
        return None

    def parse_scan_conformers(self) -> 'pd.DataFrame' | None:
        """
        Parse all internal coordinates of scan conformers into a DataFrame.

        Returns:
            pd.DataFrame: DataFrame containing internal coordinates for all conformers
        """
        # Not implemented for Q-Chem.
        return None

    def parse_nd_scan_energies(self) -> dict | None:
        """
        Parse the ND torsion scan energies from an ESS log file.

        Returns: dict
            The "results" dictionary
        """
        # Not implemented for Q-Chem.
        return None

    def parse_dipole_moment(self) -> float | None:
        """
        Parse the dipole moment in Debye from an opt job output file.

        Returns: float | None
            The dipole moment in Debye.
        """
        skip_next, read = False, False
        dipole_moment = None
        with open(self.log_file_path, 'r') as f:
            for line in f:
                # Detect dipole moment section
                if 'dipole moment' in line.lower() and 'debye' in line.lower():
                    skip_next = True
                    read = True
                    continue
                # Skip next line (contains X, Y, Z components)
                if skip_next:
                    skip_next = False
                    continue
                # Parse total dipole moment from "Tot" line
                if 'Tot' in line and read:
                    read = False
                    try:
                        dipole_moment = float(line.split()[-1])
                    except (ValueError, IndexError):
                        continue
        return dipole_moment

    def parse_polarizability(self) -> float | None:
        """
        Parse the polarizability from a freq job output file, returns the value in Angstrom^3.

        Returns: float | None
            The polarizability in Angstrom^3.
        """
        polarizability = None
        with open(self.log_file_path, 'r') as f:
            for line in f:
                if 'Isotropic polarizability for W=' in line:
                    try:
                        parts = line.split()
                        # The value is the second last element before 'Bohr**3.'
                        value_bohr3 = float(parts[-2])
                        polarizability = value_bohr3 * bohr_to_angstrom ** 3
                        break
                    except (ValueError, IndexError):
                        continue
        return polarizability

    def parse_ess_version(self) -> str | None:
        """
        Parse the Q-Chem version string, e.g. ``'Q-Chem 4.4'``.
        """
        with open(self.log_file_path, 'r') as f:
            for line in f:
                # "Q-Chem 4.4, Q-Chem, Inc., Pleasanton, CA (2016)"
                m = re.search(r'(Q-Chem\s+[\d.]+)', line)
                if m:
                    return m.group(1)
        return None


register_ess_adapter('qchem', QChemParser)
