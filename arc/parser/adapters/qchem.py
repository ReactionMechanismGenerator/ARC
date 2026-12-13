"""
An adapter for parsing Q-Chem log files.
"""

from abc import ABC

import numpy as np
import re
from typing import TYPE_CHECKING

from arc.common import get_logger, is_str_float, is_str_int
from arc.constants import E_h_kJmol, bohr_to_angstrom
from arc.species.converter import xyz_from_data
from arc.species.vectors import calculate_dihedral_angle
from arc.parser.adapter import ESSAdapter
from arc.parser.factory import register_ess_adapter
from arc.parser.parser import _get_lines_from_file, s_squared_expected_from_multiplicity, scan_angles_to_displacement

logger = get_logger()

QCHEM_SCAN_VALUE_TOLERANCE = 1.0

if TYPE_CHECKING:
    import pandas as pd


QCHEM_HESSIAN_COLUMNS = 6
QCHEM_RPATH_JOBTYPE_PATTERN = re.compile(r'^\s*jobtype\s*=?\s*rpath\s*(!.*)?$', re.IGNORECASE)
QCHEM_ATOM_MASS_PATTERN = re.compile(r'^\s*Atom\s+(\d+)\s+Element\s+(\S+)\s+Has Mass\s+(\S+)\s*$')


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


def _is_rpath_output(lines: list[str]) -> bool:
    """
    Determine whether an output holds a reaction path job, from the ``JOBTYPE rpath`` its input echoes.

    Args:
        lines (list[str]): The lines of the output file.

    Returns: bool
        Whether the output echoes the input of an ``rpath`` job.
    """
    return any(QCHEM_RPATH_JOBTYPE_PATTERN.match(line) for line in lines)


def _read_rpath_start(lines: list[str]) -> int | None:
    """
    Read the sign of ``RPATH_DIRECTION`` of an ``rpath`` job, the direction it traces first, from its first
    ``Starting direction for rxn path`` line.

    Args:
        lines (list[str]): The lines of the output file.

    Returns: int | None
        1 or -1, or ``None`` if the job did not start tracing a path.
    """
    for line in lines:
        if 'Starting direction for rxn path' in line:
            value = line.split('=')[-1].strip()
            return int(value) if is_str_int(value) else None
    return None


def _read_rpath_block(lines: list[str], title: str) -> list[dict[str, tuple]] | None:
    """
    Read one block of the final printout of an ``rpath`` job: the XYZ frames below the last line that holds ``title``,
    up to the line of equal signs that closes them.

    Args:
        lines (list[str]): The lines of the output file.
        title (str): ``FORWARD RXN PATH`` or ``BACKWARD RXN PATH``.

    Returns: list[dict[str, tuple]] | None
        The geometries, or ``None`` if the block is absent, truncated or not closed.
    """
    starts = [i for i, line in enumerate(lines) if title in line]
    if not starts:
        return None
    i = starts[-1] + 1
    while i < len(lines) and not lines[i].strip().startswith('=') and not lines[i].strip().isdigit():
        i += 1
    while i < len(lines) and lines[i].strip().startswith('='):
        i += 1
    points = list()
    while i < len(lines) and lines[i].strip().isdigit():
        n_atoms = int(lines[i].strip())
        if i + 2 + n_atoms > len(lines) or 'IRC step' not in lines[i + 1]:
            return None
        rows = [line.split() for line in lines[i + 2:i + 2 + n_atoms]]
        if any(len(row) != 4 or not all(is_str_float(value) for value in row[1:]) for row in rows):
            return None
        points.append(xyz_from_data(coords=np.array([[float(value) for value in row[1:]] for row in rows]),
                                    symbols=[row[0] for row in rows]))
        i += 2 + n_atoms
    if not points or i >= len(lines) or not lines[i].strip().startswith('='):
        return None
    return points


def _read_final_rpath(lines: list[str]) -> list[dict[str, tuple]] | None:
    """
    Read the points, from the transition state outward, of the path that an ``rpath`` job reports, from the final
    printout of both paths.

    The printout holds a ``FORWARD RXN PATH`` (direction = +1) and a ``BACKWARD RXN PATH`` (direction = -1) block of
    XYZ frames, each closed by a line of equal signs. A job with ``RPATH_DIRECTION -1`` reports the block that is
    labelled FORWARD, and a job with ``RPATH_DIRECTION 1`` the block that is labelled BACKWARD.

    Args:
        lines (list[str]): The lines of the output file.

    Returns: list[dict[str, tuple]] | None
        The geometries, or ``None`` if the output is not that of an ``rpath`` job, or if either block of its final
        printout is absent or incomplete.
    """
    start = _read_rpath_start(lines)
    if start is None:
        return None
    forward, backward = _read_rpath_block(lines, 'FORWARD RXN PATH'), _read_rpath_block(lines, 'BACKWARD RXN PATH')
    if forward is None or backward is None:
        return None
    return forward if start < 0 else backward


def _read_printed_matrix(lines: list[str], start: int, n_rows: int) -> np.ndarray | None:
    """
    Read a square matrix that Q-Chem prints in pages of up to six columns without labels, from line ``start`` on:
    ``n_rows`` lines per page, each holding the values of one row of the page.

    Args:
        lines (list[str]): The lines of the output file. Blank lines are skipped.
        start (int): The index of the first line to read.
        n_rows (int): The dimension of the matrix.

    Returns: np.ndarray | None
        The matrix, or ``None`` if a line is not numeric or the pages are not complete.
    """
    rows = [list() for _ in range(n_rows)]
    n_lines = n_rows * -(-n_rows // QCHEM_HESSIAN_COLUMNS)
    read, i = 0, start
    while read < n_lines and i < len(lines):
        tokens = lines[i].split()
        if tokens:
            if not all(is_str_float(token) for token in tokens):
                return None
            rows[read % n_rows].extend(float(token) for token in tokens)
            read += 1
        i += 1
    if read < n_lines or any(len(row) != n_rows for row in rows):
        return None
    return np.array(rows, float)


def _read_labeled_matrix(lines: list[str], start: int, n_rows: int) -> np.ndarray | None:
    """
    Read a square matrix that Q-Chem 5 prints in pages of up to six columns: a line of the column indices, then one
    line per row that starts with the index of the row.

    Args:
        lines (list[str]): The lines of the output file.
        start (int): The index of the first line to read. The matrix ends with its last element.
        n_rows (int): The dimension of the matrix.

    Returns: np.ndarray | None
        The matrix, or ``None`` if a line is not as described or the pages are not complete.
    """
    matrix = np.full((n_rows, n_rows), np.nan)
    offset, i = None, start
    while i < len(lines) and np.isnan(matrix).any():
        tokens = lines[i].split()
        if tokens and all(is_str_int(token) for token in tokens):
            offset = int(tokens[0]) - 1
        elif tokens and offset is not None and is_str_int(tokens[0]) \
                and all(is_str_float(token) for token in tokens[1:]) \
                and 1 <= int(tokens[0]) <= n_rows and offset + len(tokens) - 1 <= n_rows:
            matrix[int(tokens[0]) - 1, offset:offset + len(tokens) - 1] = [float(token) for token in tokens[1:]]
        else:
            return None
        i += 1
    return None if np.isnan(matrix).any() else matrix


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

        Takes the last complete 'Standard Nuclear Orientation' table, one that is closed by its dashed line. It is
        the converged geometry of an optimization, and the geometry of the frequency job, in the frame of its normal
        modes, of an output that holds more than one job.

        The geometry of the output of a reaction path (``rpath``) job, one that echoes ``JOBTYPE rpath``, is the last
        point of the path that the job reports, see :meth:`parse_irc_traj`.

        Raises:
            ValueError: If the output of a reaction path job does not hold the complete final printout of its
                        paths. No other geometry of such an output is a geometry of the end of the path.

        Returns: dict[str, tuple] | None
            The cartesian geometry, or ``None`` if the log holds no orientation table.
        """
        lines = _get_lines_from_file(self.log_file_path)
        if _is_rpath_output(lines):
            path = _read_final_rpath(lines)
            if not path:
                raise ValueError(f'The Q-Chem reaction path output {self.log_file_path} does not hold the complete '
                                 f'final printout of the paths.')
            return path[-1]
        return _read_last_orientation(lines, len(lines))

    def _read_hessian(self) -> tuple[np.ndarray, dict[str, tuple]] | None:
        """
        Read the last Cartesian Hessian of the output with the geometry it was evaluated at.

        Q-Chem 5 prints the Hessian below ``Hessian of the SCF Energy``. Q-Chem 6.1 prints it only as the
        ``Mass-Weighted Hessian Matrix`` of a job with ``VIBMAN_PRINT 4``, which is divided here by the square roots of
        the masses that the ``Atom Element Has Mass`` lines of the same job report, the masses that Q-Chem used.
        The frame of the Hessian is that of the last complete ``Standard Nuclear Orientation`` table before it.

        Returns: tuple[np.ndarray, dict[str, tuple]] | None
            The Hessian in hartree/bohr^2 and the geometry in its frame, or ``None`` if the output holds no
            complete Hessian.
        """
        lines = _get_lines_from_file(self.log_file_path)
        starts = [i for i, line in enumerate(lines)
                  if 'Hessian of the SCF Energy' in line or line.strip() == 'Mass-Weighted Hessian Matrix:']
        if not starts:
            return None
        start = starts[-1]
        xyz = _read_last_orientation(lines, start)
        if xyz is None or len(xyz['symbols']) < 2:
            return None
        n_rows = 3 * len(xyz['symbols'])
        if 'Hessian of the SCF Energy' in lines[start]:
            hessian = _read_labeled_matrix(lines, start + 1, n_rows)
            return None if hessian is None else (hessian, xyz)
        masses = list()
        for line in lines[start:]:
            match = QCHEM_ATOM_MASS_PATTERN.match(line)
            if match is None:
                continue
            if int(match.group(1)) != len(masses) + 1 or match.group(2) != xyz['symbols'][len(masses)] \
                    or not is_str_float(match.group(3)):
                return None
            masses.append(float(match.group(3)))
            if len(masses) == len(xyz['symbols']):
                break
        if len(masses) != len(xyz['symbols']):
            return None
        mass_weighted = _read_printed_matrix(lines, start + 1, n_rows)
        if mass_weighted is None:
            return None
        roots = np.sqrt(np.repeat(masses, 3))
        return mass_weighted * np.outer(roots, roots), xyz

    def parse_cartesian_hessian_lower_triangle(self) -> list[float] | None:
        """
        Parse the Cartesian Hessian and return its packed lower triangle.

        The Hessian is the one printed below ``Hessian of the SCF Energy`` (Q-Chem 5) or, for Q-Chem 6.1, the
        ``Mass-Weighted Hessian Matrix`` that a job with ``VIBMAN_PRINT 4`` prints, un-mass-weighted with the masses
        that Q-Chem reports. The triangle is row-major, includes the diagonal, and is in hartree/bohr^2.

        Returns: list[float] | None
            The lower triangle (length ``3N(3N + 1) / 2``), or ``None`` if the output holds no complete Hessian of
            a molecule of more than one atom.
        """
        result = self._read_hessian()
        if result is None:
            return None
        hessian = result[0]
        return [float(hessian[i, j]) for i in range(len(hessian)) for j in range(i + 1)]

    def parse_cartesian_hessian_geometry(self) -> tuple[dict[str, tuple] | None, str | None]:
        """
        Parse the geometry in the same Cartesian frame as the Hessian.

        Q-Chem prints the Hessian in the frame of its ``Standard Nuclear Orientation``, so this is the last complete
        table before the Hessian block that :meth:`parse_cartesian_hessian_lower_triangle` reads, and not necessarily
        the last table of the output.

        Returns: tuple[dict[str, tuple] | None, str | None]
            The geometry and the frame label ``'qchem_standard_nuclear_orientation'``, or ``(None, None)`` if the
            output holds no complete Hessian.
        """
        result = self._read_hessian()
        if result is None:
            return None, None
        return result[1], 'qchem_standard_nuclear_orientation'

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

        Q-Chem prints the modes in blocks of three, each with a ``Frequency:`` line followed, after the
        ``X Y Z`` header, by one row of Cartesian displacements per atom. The displacements are as printed, in
        the standard nuclear orientation of the log file, with the three-decimal precision of the log file.

        Returns: tuple[np.ndarray | None, np.ndarray | None]
            The frequencies (in cm^-1) and the normal mode displacements, of shape (n_modes, n_atoms, 3).
            ``(None, None)`` if the log file has no complete block of modes.
        """
        lines = _get_lines_from_file(self.log_file_path)
        freqs, displacements = list(), list()
        i = 0
        while i < len(lines):
            if not lines[i].strip().startswith('Frequency:'):
                i += 1
                continue
            try:
                block_freqs = [float(token) for token in lines[i].split()[1:]]
            except ValueError:
                i += 1
                continue
            j = i + 1
            while j < len(lines) and lines[j].split()[:3] != ['X', 'Y', 'Z'] \
                    and not lines[j].strip().startswith(('Mode:', 'Frequency:')):
                j += 1
            if j >= len(lines) or lines[j].split()[:3] != ['X', 'Y', 'Z']:
                i = j
                continue
            rows = list()
            j += 1
            while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith('TransDip'):
                tokens = lines[j].split()
                if len(tokens) != 1 + 3 * len(block_freqs):
                    break
                try:
                    rows.append([float(token) for token in tokens[1:]])
                except ValueError:
                    break
                j += 1
            if rows:
                block = np.array(rows, dtype=np.float64)
                if displacements and block.shape[0] != displacements[0].shape[0]:
                    return None, None
                for k in range(len(block_freqs)):
                    displacements.append(block[:, 3 * k:3 * k + 3])
                freqs.extend(block_freqs)
            i = j
        if not freqs:
            return None, None
        return np.array(freqs, dtype=np.float64), np.array(displacements, dtype=np.float64)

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

    def _read_scan_points(self) -> dict | None:
        """
        Read the points of a one-dimensional ``pes_scan`` job: the scanned torsion and its grid as echoed in the
        input, the dihedral of the input geometry, and the value, energy (Hartree) and optimized geometry of every
        scan point, in the order in which the scan visited them.

        A scan is read only if it ended normally with every point of its grid, and every point sits at the
        dihedral that Q-Chem reports for it, to within ``QCHEM_SCAN_VALUE_TOLERANCE`` degrees. A scan that ran out
        of optimization cycles at some point, a scan of more than one variable, and a scan whose points were labeled
        with a dihedral that their geometry does not have (which is what a symmetric molecule gets without
        ``SYM_IGNORE TRUE``) are not read.

        Returns: dict | None
            The ``torsion`` (1-indexed), ``start``, ``end`` and ``step`` of the grid, the ``d0`` dihedral of the
            input geometry in the range -180 to 180 degrees, and the ``values``, ``energies`` and ``xyzs`` of the
            points. None if the scan cannot be read.
        """
        lines = _get_lines_from_file(self.log_file_path)
        scans, molecule, in_input = list(), list(), False
        for i, line in enumerate(lines):
            if line.startswith('User input:'):
                in_input = True
            elif in_input and line.strip().lower() == '$molecule' and not molecule:
                for row in lines[i + 2:]:
                    if row.strip().lower() == '$end':
                        break
                    molecule.append(row.split())
            elif in_input and line.split()[:1] == ['tors']:
                scans.append(line.split())
            elif in_input and 'Standard Nuclear Orientation' in line:
                break
        if len(scans) != 1 or len(scans[0]) != 8 or not molecule:
            return None
        try:
            torsion = [int(atom) for atom in scans[0][1:5]]
            start, end, step = (float(value) for value in scans[0][5:8])
            symbols = [row[0] for row in molecule]
            coords = tuple(tuple(float(value) for value in row[1:4]) for row in molecule)
        except (ValueError, IndexError):
            return None
        if step <= 0 or end < start or max(torsion) > len(coords):
            return None
        expected = int(round((end - start) / step)) + 1
        points, values, energies, xyzs = list(), list(), list(), list()
        last_block = None
        for i, line in enumerate(lines):
            if 'Coordinates (Angstroms)' in line:
                block, symbols_in_block = list(), list()
                for row in lines[i + 2:]:
                    tokens = row.split()
                    if len(tokens) != 5 or not is_str_int(tokens[0]):
                        break
                    symbols_in_block.append(tokens[1])
                    block.append(tuple(float(value) for value in tokens[2:5]))
                last_block = xyz_from_data(coords=np.array(block), symbols=symbols_in_block)
            elif line.startswith('PES scan, value:') and last_block is not None:
                tokens = line.split()
                values.append(float(tokens[3]))
                energies.append(float(tokens[5]))
                xyzs.append(last_block)
                last_block = None
        if len(values) != expected or not any('Summary of potential scan' in line for line in lines):
            logger.warning(f'The scan of {self.log_file_path} has {len(values)} of its {expected} points, or did '
                           f'not end normally. Not reading the scan.')
            return None
        for value, xyz in zip(values, xyzs):
            actual = calculate_dihedral_angle(coords=xyz, torsion=torsion, index=1, units='degs')
            if abs((actual - value + 180) % 360 - 180) > QCHEM_SCAN_VALUE_TOLERANCE:
                logger.warning(f'The scan point at {value} degrees of {self.log_file_path} has a dihedral of '
                               f'{actual:.1f} degrees. Not reading the scan.')
                return None
        d0 = calculate_dihedral_angle(coords={'symbols': tuple(symbols), 'isotopes': tuple(), 'coords': coords},
                                      torsion=torsion, index=1, units='degs')
        return {'torsion': torsion, 'start': start, 'end': end, 'step': step,
                'd0': (d0 + 180) % 360 - 180, 'values': values, 'energies': energies, 'xyzs': xyzs}

    def _order_scan_points(self) -> tuple[list[float], list[float], list[dict]] | None:
        """
        Order the points of a scan as one rotation that starts at the grid point nearest to the geometry that the
        scan started from.

        Q-Chem scans a fixed grid of torsion values from -180 to 180 degrees, whereas ARC's scan contract starts
        at the optimized conformer and turns by a full rotation. The points are rotated to start at the grid point
        nearest to the dihedral of the starting geometry, at most half a step from it, and the first point is
        repeated at the end. The two ends of the grid, the same dihedral, are one point of the rotation.

        Returns: tuple[list[float], list[float], list[dict]] | None
            The raw scan values in degrees (the last one a full rotation after the first), the energies in Hartree,
            and the xyz of every point, or None if the grid is not a full rotation.
        """
        scan = self._read_scan_points()
        if scan is None:
            return None
        values, energies, xyzs = scan['values'], scan['energies'], scan['xyzs']
        full = int(round(360 / scan['step']))
        if len(values) not in (full, full + 1) or abs(full * scan['step'] - 360) > 1e-6:
            return None
        offsets = [abs((value - scan['d0'] + 180) % 360 - 180) for value in values[:full]]
        first = int(np.argmin(offsets))
        order = [(first + j) % full for j in range(full)] + [first]
        raw = [values[index] for index in order[:-1]] + [values[first] + 360]
        return raw, [energies[index] for index in order], [xyzs[index] for index in order]

    def parse_1d_scan_end_energies(self) -> tuple[float, float] | None:
        """
        Parse the energies of the two ends of the scan grid, which are the same dihedral and were computed as two
        points, the first and the last that Q-Chem visited.

        Returns: tuple[float, float] | None
            The energy of the first and of the last point of the grid in kJ/mol, relative to the lowest point of the
            scan, or None if the scan is not parsed or its grid does not have both ends.
        """
        scan = self._read_scan_points()
        if scan is None or abs(scan['values'][-1] - scan['values'][0] - 360) > 1e-6:
            return None
        energies = (np.array(scan['energies'], float) - np.min(scan['energies'])) * E_h_kJmol
        return float(energies[0]), float(energies[-1])

    def parse_1d_scan_energies(self) -> tuple[list[float] | None, list[float] | None]:
        """
        Parse the 1D torsion scan energies from an ESS log file.

        The scan starts at the grid point nearest to the geometry the scan was started from (the optimized
        conformer), and turns by a full rotation in the direction of the increasing dihedral, so the first and last
        energies are those of that point. The energies of the two ends of the grid, which are computed separately,
        are those of ``parse_1d_scan_end_energies``. The reported
        angles are the cumulative rotation relative to the first scan point. They start at zero, are not folded into
        the 0-360 degree range, and end at 360 degrees. An incomplete scan, or a scan whose points do not have the
        dihedral that is reported for them, is not parsed.

        Returns: tuple[list[float] | None, list[float] | None]
            The electronic energy in kJ/mol relative to the lowest scan point and the dihedral scan angle in degrees.
        """
        ordered = self._order_scan_points()
        if ordered is None:
            return None, None
        raw, energies, _ = ordered
        energies = (np.array(energies, float) - np.min(energies)) * E_h_kJmol
        return energies.tolist(), scan_angles_to_displacement(raw)

    def parse_1d_scan_energies_hartree(self) -> tuple[list[float] | None, list[float] | None]:
        """
        Parse the 1D torsion scan absolute electronic energies in Hartree, of the points that
        :meth:`parse_1d_scan_energies` parses and in the same order.

        Returns: tuple[list[float] | None, list[float] | None]
            The absolute electronic energy in Hartree and the dihedral scan angle in degrees.
        """
        ordered = self._order_scan_points()
        if ordered is None:
            return None, None
        raw, energies, _ = ordered
        return list(energies), scan_angles_to_displacement(raw)

    def parse_1d_scan_coords(self) -> list[dict[str, tuple]] | None:
        """
        Parse the 1D torsion scan coordinates from an ESS log file.

        Returns: list[dict[str, tuple]]
            The Cartesian coordinates of each scan point, in the order of :meth:`parse_1d_scan_energies`, or None
            if the scan is not parsed.
        """
        ordered = self._order_scan_points()
        return None if ordered is None else ordered[2]

    def parse_irc_traj(self) -> list[dict[str, tuple]] | None:
        """
        Parse the IRC trajectory coordinates from an ESS log file.

        The trajectory is the path that the ``rpath`` job reports, from the transition state outward, as the final
        printout of the output lists it: the block labelled FORWARD for a job with ``RPATH_DIRECTION -1``, the block
        labelled BACKWARD for a job with ``RPATH_DIRECTION 1``. The first geometry is the transition state.

        Returns: list[dict[str, tuple]] | None
            The Cartesian coordinates of the points of the path, or ``None`` if the output does not hold the final
            path of an ``rpath`` job.
        """
        return _read_final_rpath(_get_lines_from_file(self.log_file_path))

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
