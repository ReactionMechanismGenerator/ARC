"""
An adapter for parsing xTB log files.
"""

from abc import ABC

import math
import numpy as np
import os
import pandas as pd

from ase.data import atomic_masses

from arc.common import NUMBER_BY_SYMBOL, is_str_float, is_str_int
from arc.constants import E_h, E_h_kJmol, a0, amu, bohr_to_angstrom, c
from arc.species.converter import str_to_xyz, xyz_from_data, logger
from arc.parser.adapter import ESSAdapter
from arc.parser.factory import register_ess_adapter
from arc.parser.parser import _get_lines_from_file, parse_geometry

LOST_IMAGINARY_MODE_LIMIT = -20.0
LINEAR_GEOMETRY_TOLERANCE = 1e-3


def _read_scan_energies(lines: list[str]) -> list[float]:
    """
    Read the energies of all structures of an xTB scan log file.

    Args:
        lines (list[str]): The lines of the scan log file.

    Returns:
        list[float]: The energies in kJ/mol.
    """
    energies = list()
    for line in lines:
        parts = line.lower().split()
        if 'energy:' in parts:
            try:
                energies.append(float(parts[parts.index('energy:') + 1]) * 2625.49962)
            except (ValueError, IndexError):
                continue
    return energies


def _get_distinct_scan_points(energies: list[float]) -> list[int]:
    """
    Get the indices of the points of a scan without those that repeat the energy of the point before.
    xTB writes the starting point twice.

    Args:
        energies (list[float]): The energies of all structures of the scan log file in kJ/mol.

    Returns:
        list[int]: The indices.
    """
    return [i for i, energy in enumerate(energies)
            if not i or not math.isclose(energy, energies[i - 1], abs_tol=1e-7)]


class XTBParser(ESSAdapter, ABC):
    """
    A class for parsing xTB log files.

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
            for line in f:
                if 'abnormal termination' in line.lower():
                    return line.strip()
                if '[ERROR]' in line or '#ERROR' in line:
                    return line.strip()
        return None

    def parse_geometry(self) -> dict[str, tuple] | None:
        """
        Parse the xyz geometry from an ESS log file.

        Supports both Turbomol ``$coord`` (Bohr) and Molfile V2000 (Angstrom) formats.
        If the file contains multiple geometry blocks (e.g., from multiple optimization
        cycles), only the last one is returned.

        Returns: dict[str, tuple] | None
            The cartesian geometry.
        """
        lines = _get_lines_from_file(self.log_file_path)
        coords, symbols = list(), list()
        in_coord_block, final_structure, molfile_mode = False, False, False
        molfile_line_counter, atom_count = 0, 0

        for i, line in enumerate(lines):
            line = line.strip()

            # Detect start of either format
            if 'final structure:' in line.lower():
                final_structure = True
                continue
            if final_structure and '$coord' in line:
                # Reset on each new $coord block so we keep only the last one
                coords, symbols = list(), list()
                in_coord_block = True
                continue
            if final_structure and 'V2000' in line and not in_coord_block:
                molfile_mode = True
                parts = line.strip().split()
                if parts and parts[0].isdigit():
                    atom_count = int(parts[0])
                    molfile_line_counter = 0
                # Reset on each new V2000 block
                coords, symbols = list(), list()
                continue

            # Parse $coord format (Turbomole $coord coordinates are in Bohr, convert to Angstrom)
            if in_coord_block:
                if '$' in line or 'end' in line.lower() or len(line.split()) < 4:
                    in_coord_block = False
                    continue
                parts = line.split()
                try:
                    x, y, z = (float(v) * bohr_to_angstrom for v in parts[:3])
                    symbol = parts[3].capitalize() if len(parts[3]) == 1 else parts[3][0].upper() + parts[3][1:].lower()
                    coords.append([x, y, z])
                    symbols.append(symbol)
                except ValueError:
                    continue

            # Parse Molfile atom block
            elif molfile_mode and molfile_line_counter < atom_count:
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        x, y, z = map(float, parts[:3])
                        symbol = parts[3].capitalize() if len(parts[3]) == 1 else parts[3][0].upper() + parts[3][1:].lower()
                        coords.append([x, y, z])
                        symbols.append(symbol)
                        molfile_line_counter += 1
                    except ValueError:
                        continue
                else:
                    continue
            elif molfile_mode and molfile_line_counter >= atom_count:
                molfile_mode = False  # done reading mol block

        return xyz_from_data(coords=np.array(coords), symbols=symbols) if coords else None

    def parse_frequencies(self) -> np.ndarray | None:
        """
        Parse the frequencies from a freq job output file.

        Returns: np.ndarray | None
            The parsed frequencies (in cm^-1), ``None`` if the output holds no list of modes, or if the list
            lost an imaginary mode or holds a value that is no mode.
        """
        return None if self._is_imaginary_mode_lost() else self._parse_listed_frequencies()

    def _get_hessian_file_modes(self, xyz: dict[str, tuple]) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the modes of the ``hessian`` file beside the output file, imaginary modes as negative numbers.

        The number of rotations is the rank of the mass-weighted rotation vectors of the geometry, where
        a vector smaller than ``LINEAR_GEOMETRY_TOLERANCE`` of the largest one is the axis of a linear molecule.

        Args:
            xyz (dict[str, tuple]): The geometry, in the Cartesian frame of the ``hessian`` file.

        Raises:
            ValueError: If the file does not hold (3N)^2 numbers.

        Returns: tuple[np.ndarray, np.ndarray]
            All 3N mass-weighted modes, and all 3N modes with translations and rotations projected out (in cm^-1).
        """
        with open(os.path.join(os.path.dirname(self.log_file_path), 'hessian'), 'r') as f:
            header, *numbers = f.read().split() or ['']
        hessian = np.array([float(number) for number in numbers], dtype=np.float64)
        size = 3 * len(xyz['symbols'])
        if header != '$hessian' or hessian.size != size ** 2:
            raise ValueError(f'the file does not hold {size ** 2} numbers')
        masses = np.array([atomic_masses[NUMBER_BY_SYMBOL[symbol]] for symbol in xyz['symbols']], dtype=np.float64)
        roots = np.repeat(np.sqrt(masses), 3)
        hessian = hessian.reshape(size, size) / np.outer(roots, roots)
        hessian = (hessian + hessian.T) / 2
        coords = np.array(xyz['coords'], dtype=np.float64)
        coords -= np.average(coords, axis=0, weights=masses)
        translations = np.tile(np.eye(3), (len(masses), 1)) * roots[:, None] / np.sqrt(masses.sum())
        rotations = np.array([np.cross(axis, coords).ravel() for axis in np.eye(3)]).T * roots[:, None]
        vectors, sizes, _ = np.linalg.svd(rotations, full_matrices=False)
        rigid = np.hstack([translations, vectors[:, sizes > LINEAR_GEOMETRY_TOLERANCE * sizes.max()]])
        projector = np.eye(size) - rigid @ rigid.T
        to_wavenumber = math.sqrt(E_h / amu) / a0 / (2 * math.pi * c * 100)
        weighted, projected = (np.sign(values) * np.sqrt(np.abs(values)) * to_wavenumber for values in
                               (np.linalg.eigvalsh(hessian), np.linalg.eigvalsh(projector @ hessian @ projector)))
        return weighted, projected

    def _is_imaginary_mode_lost(self) -> bool:
        """
        Check whether an imaginary mode of the ``hessian`` file is missing from the mode list of the output file.

        For a linear species xTB sets the five lowest eigenvalues of the Hessian to zero whatever their sign,
        so a list may hold a rotation in place of an imaginary mode. The number of modes of the file that are
        under ``LOST_IMAGINARY_MODE_LIMIT`` with translations and rotations projected out is compared with the
        number of negative modes of the list. The limit is -20 cm^-1, since the numerical noise under zero is
        about 0.4 cm^-1 and the smallest imaginary mode that ARC takes for a TS is 75 cm^-1. A lost mode between
        0 and -20 cm^-1 is not seen.

        The list is not checked, and no mode counts as lost, if there is no ``hessian`` file or no geometry, if the
        file is not whole, or if a listed mode is not among the mass-weighted modes of the file, which then belongs
        to another job. Only values at least as large as each value before them are looked for in the file: xTB lists
        its modes in rising order, but may end a list that lost an imaginary mode with small values that are no modes.
        A list with such a value is refused in each of these cases too.

        Returns: bool
            Whether the job is refused. The frequencies, the normal modes, and the zero-point energy of
            such a job are all wrong.
        """
        path = os.path.join(os.path.dirname(self.log_file_path), 'hessian')
        freqs = self._parse_listed_frequencies()
        listed = freqs if freqs is not None else np.zeros(0)
        try:
            xyz = self.parse_geometry_in_normal_mode_frame() if os.path.isfile(path) else None
            if xyz is None:
                logger.info(f'The mode list of {self.log_file_path} was not checked for a lost imaginary mode, '
                            f'there is no hessian file or no geometry beside it.')
                return self._is_list_out_of_order(listed)
            weighted, projected = self._get_hessian_file_modes(xyz=xyz)
            rising = listed[listed >= np.maximum.accumulate(listed)]
            distances = np.abs(rising[:, None] - weighted).min(axis=1)
            if not (distances <= np.maximum(1.0, 0.001 * np.abs(rising))).all():
                raise ValueError('the file does not hold the listed modes')
        except Exception as e:
            logger.warning(f'The mode list of {self.log_file_path} was not checked for a lost imaginary mode, '
                           f'could not use {path}: {e}')
            return self._is_list_out_of_order(listed)
        imaginary, listed_imaginary = projected[projected < LOST_IMAGINARY_MODE_LIMIT], listed[listed < 0]
        n_imaginary = len(imaginary)
        if n_imaginary <= len(listed_imaginary):
            return self._is_list_out_of_order(listed)
        for mode in listed_imaginary:
            imaginary = np.delete(imaginary, np.abs(imaginary - mode).argmin())
        logger.error(f'The xTB output file {self.log_file_path} lists {len(listed_imaginary)} imaginary mode(s), but '
                     f'the hessian file beside it holds {n_imaginary} imaginary mode(s). The lowest lost mode is at '
                     f'{imaginary.min():.1f} cm^-1. The frequencies, normal modes, and zero-point energy of this job '
                     f'are not used.')
        return True

    def _is_list_out_of_order(self, listed: np.ndarray) -> bool:
        """
        Check whether a mode list holds a value after a larger one, which is no mode.

        Args:
            listed (np.ndarray): The listed frequencies.

        Returns: bool
            Whether the list holds such a value.
        """
        if (np.diff(listed) >= 0).all():
            return False
        logger.error(f'The xTB output file {self.log_file_path} lists a value after a larger one, which is no mode. '
                     f'The frequencies, normal modes, and zero-point energy of this job are not used.')
        return True

    def _parse_listed_frequencies(self) -> np.ndarray | None:
        """
        Parse the mode list of a freq job output file.
        xTB prints frequencies twice (once after the Hessian and once in the
        Frequency Printout section). This method reads ALL eigval blocks and
        returns only the last complete one to ensure we get the final values.

        Returns: np.ndarray | None
            The parsed frequencies (in cm^-1).
        """
        # Collect all eigval blocks; use the last one
        all_blocks = list()
        current_block = list()
        lines = _get_lines_from_file(self.log_file_path)

        for line in lines:
            if 'eigval :' in line:
                splits = line.split()
                for split in splits[2:]:
                    try:
                        current_block.append(float(split))
                    except ValueError:
                        continue
            elif current_block:
                # End of an eigval run
                all_blocks.append(current_block)
                current_block = list()
        if current_block:
            all_blocks.append(current_block)

        freqs = [f for f in all_blocks[-1] if f != 0.0] if all_blocks else list()

        # Fallback: try vibspectrum file if no frequencies found in output
        if not freqs:
            vibspectrum_path = os.path.join(os.path.dirname(self.log_file_path), 'vibspectrum')
            if os.path.isfile(vibspectrum_path):
                with open(vibspectrum_path, 'r') as f:
                    for line in f:
                        if '$' in line or '#' in line:
                            continue
                        splits = line.split()
                        if len(splits) < 5:
                            continue
                        try:
                            freq = float(splits[-4])
                            if freq != 0.0:
                                freqs.append(freq)
                        except ValueError:
                            continue

        return np.array(freqs, dtype=np.float64) if freqs else None

    def get_normal_mode_file_path(self) -> str | None:
        """
        Get the path of the file the normal modes of this xTB job are reported in.

        xTB writes its normal modes to a Gaussian 98 formatted ``g98.out`` file
        next to the job's output file, not to the output file itself.

        Returns: str | None
            The path, ``None`` if no such file accompanies the output file.
        """
        g98_path = os.path.join(os.path.dirname(self.log_file_path), 'g98.out')
        return g98_path if os.path.isfile(g98_path) else None

    def parse_geometry_in_normal_mode_frame(self) -> dict[str, tuple] | None:
        """
        Parse the geometry in the Cartesian frame in which ``parse_normal_mode_displacement()``
        reports the normal mode displacements of this log file.

        Returns: dict[str, tuple] | None
            The cartesian geometry.
        """
        g98_path = self.get_normal_mode_file_path()
        if g98_path is None:
            return None
        return parse_geometry(log_file_path=g98_path)

    def parse_normal_mode_displacement(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Parse frequencies and normal mode displacement.

        xTB writes mass-weighted eigenvectors ``L_a = sqrt(m_a) * l_a`` into its ``g98.out`` file,
        normalized so that ``sum(|L|^2) = 1``. The displacements returned here follow the convention
        used elsewhere in ARC, which is Gaussian's: Cartesian displacements ``d_a = sqrt(mu) * l_a``,
        normalized so that ``sum(|d|^2) = 1``. Both steps of the conversion are required, since
        ``L / sqrt(m)`` carries a norm of ``1 / sqrt(mu)`` rather than unity. The masses are the
        IUPAC standard atomic weights of the atomic numbers reported in the ``g98.out`` atom block,
        taken from ``ase.data.atomic_masses``, since xTB is given a geometry that carries element
        symbols only and never learns of a specific isotope.

        After the conversion ``sum(m_a * |d_a|^2)`` approximates the physical reduced mass of the
        mode, and differs from the value in the file's ``Red. masses`` column.

        Returns: tuple[np.ndarray | None, np.ndarray | None]
            The frequencies (in cm^-1) and the normal mode displacements,
            both ``None`` if the list of the job lost an imaginary mode.
        """
        if self._is_imaginary_mode_lost():
            return None, None
        g98_path = self.get_normal_mode_file_path()
        if g98_path is None:
            return None, None

        freqs, displacements, atomic_numbers = list(), list(), list()

        with open(g98_path, 'r') as f:
            lines = f.readlines()

        i, n_modes_in_block = 0, 0
        while i < len(lines):
            line = lines[i]

            # Frequencies
            if 'Frequencies --' in line:
                freq_block = [float(x) for x in line.split()[2:]]
                freqs.extend(freq_block)
                n_modes_in_block = len(freq_block)
                i += 1

            # Atom AN ... displacement values
            elif line.strip().startswith('Atom AN'):
                i += 1
                floats_list, block_atomic_numbers = list(), list()
                while i < len(lines):
                    next_line = lines[i].strip()
                    if not next_line or next_line.startswith('----') or next_line.startswith('Frequencies --'):
                        break
                    splits = next_line.split()
                    parts = splits[2:]
                    if not parts:
                        i += 1
                        continue
                    if not any(is_str_float(x) for x in parts):
                        break
                    if len(parts) != 3 * n_modes_in_block or not is_str_int(splits[1]):
                        i += 1
                        continue
                    floats_list.append([float(x) for x in parts])
                    block_atomic_numbers.append(int(splits[1]))
                    i += 1

                n_atoms = len(floats_list)
                current_block = np.zeros((n_modes_in_block, n_atoms, 3), dtype=np.float64)

                for atom_idx, floats in enumerate(floats_list):
                    if len(floats) != 3 * n_modes_in_block:
                        continue
                    for mode in range(n_modes_in_block):
                        current_block[mode, atom_idx] = floats[3 * mode: 3 * mode + 3]

                displacements.append(current_block)
                atomic_numbers = atomic_numbers or block_atomic_numbers
            else:
                i += 1

        if not freqs or not displacements or not atomic_numbers:
            return None, None

        full_displacements = np.concatenate(displacements, axis=0)
        masses = np.array([atomic_masses[atomic_number] for atomic_number in atomic_numbers],
                          dtype=np.float64)
        disp = full_displacements / np.sqrt(masses)[None, :, None]
        norms = np.linalg.norm(disp.reshape(disp.shape[0], -1), axis=1)
        disp = np.divide(disp, norms[:, None, None], out=np.zeros_like(disp), where=norms[:, None, None] > 0)

        return np.array(freqs, dtype=np.float64), disp

    def parse_t1(self) -> float | None:
        """
        Parse the T1 parameter from a CC calculation.

        Returns: float | None
            The T1 parameter.
        """
        # Not implemented for xTB.
        return None

    def parse_e_elect(self) -> float | None:
        """
        Parse the electronic energy from an sp job output file.
        Returns: float | None
            The electronic energy in kJ/mol.
        """
        import re
        lines = _get_lines_from_file(self.log_file_path)
        energy = None
        # Iterate forward and keep the LAST hit (final result)
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(':: total energy') or 'TOTAL ENERGY' in line:
                m = re.search(r'(-?\d+\.\d+)\s+Eh', line)
                if m:
                    energy = float(m.group(1))
        if energy is None:
            # Fallback: 'final energy' lines (rare)
            for line in reversed(lines):
                if 'final energy' in line.lower():
                    try:
                        energy = float(line.split()[-1])
                        break
                    except (ValueError, IndexError):
                        continue
        if energy is not None:
            return energy * E_h_kJmol
        return None

    def parse_zpe_correction(self) -> float | None:
        """
        Determine the calculated ZPE correction (E0 - e_elect) from a frequency output file.

        Returns: float | None
            The calculated zero point energy in kJ/mol, ``None`` if the list of the job lost an imaginary mode.
        """
        if self._is_imaginary_mode_lost():
            return None
        import re
        zpe = None
        with open(self.log_file_path, 'r') as f:
            for line in f:
                if 'zero-point vibrational energy' in line.lower() or 'zero point energy' in line.lower():
                    #          :: zero point energy           0.056690417480 Eh   ::
                    m = re.search(r'(\d+\.\d+(?:[eE][+-]?\d+)?)\s+Eh', line)
                    if m:
                        zpe = float(m.group(1))
                        break
        if zpe is not None:
            return zpe * E_h_kJmol
        return None

    def parse_1d_scan_energies(self) -> tuple[list[float] | None, list[float] | None]:
        """
        Parse the 1D torsion scan energies from an xTB scan log file.

        Returns: tuple[list[float] | None, list[float] | None]
            The electronic energy in kJ/mol and the dihedral scan angle in degrees.
        """
        scan_path = os.path.join(os.path.dirname(self.log_file_path), 'xtbscan.log')
        if not os.path.isfile(scan_path):
            logger.warning(f'xTB scan log file {scan_path} not found.')
            return None, None

        energies = _read_scan_energies(_get_lines_from_file(scan_path))
        if not energies:
            logger.warning(f'No energies found in xTB scan log file {scan_path}.')
            return None, None

        energies = [energies[i] for i in _get_distinct_scan_points(energies)]
        min_e = min(energies)
        rel_energies = [e - min_e for e in energies]

        n_points = len(rel_energies)
        if n_points == 0:
            logger.warning(f'No valid scan points found in xTB scan log file {scan_path}.')
            return None, None

        # Angles: evenly spaced from 0 deg with one angle per energy point.
        # For 44 energies, the dihedral was scanned in steps of 360/45 = 8 deg.
        # We return n_points angles (matching the energies length): [0, 8, 16, ..., 344].
        # Note: callers expecting (n_points+1) angles for n_points energies should
        # add the closing 360 deg themselves.
        angles = [i * 360.0 / (n_points + 1) for i in range(n_points)]

        return rel_energies, angles

    def parse_1d_scan_coords(self) -> list[dict[str, tuple]] | None:
        """
        Parse the 1D torsion scan coordinates from an xTB scan log file.
        The points are those of :meth:`parse_1d_scan_energies`, so both lists have one entry per point.

        Returns: list[dict[str, tuple]] | None
            The Cartesian coordinates for each scan point.
        """
        scan_path = os.path.join(os.path.dirname(self.log_file_path), 'xtbscan.log')
        if not os.path.isfile(scan_path):
            return None

        lines = _get_lines_from_file(scan_path)
        traj = list()
        xyz_str = ''
        in_structure = False
        atom_count = 0
        atoms_parsed = 0

        for line in lines:
            stripped = line.strip()

            # Start of new structure
            if stripped.isdigit():
                if xyz_str:
                    traj.append(str_to_xyz(xyz_str))
                    xyz_str = ''
                atom_count = int(stripped)
                atoms_parsed = 0
                in_structure = True
                continue

            # Skip comment/energy lines
            if in_structure and 'energy:' in stripped.lower():
                continue

            # Parse atom lines
            if in_structure and atoms_parsed < atom_count:
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        # Format: <element> <x> <y> <z>
                        element = parts[0]
                        # Capitalize properly: e.g., 'c' → 'C', 'cl' → 'Cl'
                        symbol = element.capitalize() if len(element) == 1 else element[0].upper() + element[1:].lower()
                        x, y, z = parts[1:4]
                        xyz_str += f"{symbol} {x} {y} {z}\n"
                        atoms_parsed += 1
                    except (IndexError, ValueError):
                        continue

            # Finalize structure after last atom
            if in_structure and atoms_parsed >= atom_count:
                if xyz_str:
                    traj.append(str_to_xyz(xyz_str))
                    xyz_str = ''
                in_structure = False

        # Handle last structure in file
        if xyz_str:
            traj.append(str_to_xyz(xyz_str))

        energies = _read_scan_energies(lines)
        if len(energies) == len(traj):
            traj = [traj[i] for i in _get_distinct_scan_points(energies)]
        return traj if traj else None

    def parse_irc_traj(self) -> list[dict[str, tuple]] | None:
        """
        Parse the IRC trajectory coordinates from an ESS log file.

        Returns: list[dict[str, tuple]]
            The Cartesian coordinates for each scan point.
        """
        # Not implemented for xTB.
        return None

    def parse_scan_conformers(self) -> pd.DataFrame | None:
        """
        Parse all internal coordinates of scan conformers into a DataFrame.

        Returns:
            pd.DataFrame: DataFrame containing internal coordinates for all conformers
        """
        # Not implemented for xTB.
        return None

    def parse_nd_scan_energies(self) -> dict | None:
        """
        Parse the ND torsion scan energies from an ESS log file.

        Returns: dict
            The "results" dictionary
        """
        # Not implemented for xTB.
        return None

    def parse_dipole_moment(self) -> float | None:
        """
        Parse the dipole moment in Debye from an opt job output file.

        Returns: float | None
            The dipole moment in Debye.
        """
        with open(self.log_file_path, 'r') as f:
            for line in f:
                if 'Dipole Moment:' in line:
                    # Example: Dipole Moment:  0.0000  0.0000  1.8600  | 1.8600
                    try:
                        parts = line.split()
                        if len(parts) >= 5:
                            # The last value is the magnitude
                            return float(parts[-1])
                    except (ValueError, IndexError):
                        continue
        return None

    def parse_polarizability(self) -> float | None:
        """
        Parse the polarizability from a freq job output file, returns the value in Angstrom^3.

        Returns: float | None
            The polarizability in Angstrom^3.
        """
        # Not implemented for xTB.
        return None


register_ess_adapter('xtb', XTBParser)
