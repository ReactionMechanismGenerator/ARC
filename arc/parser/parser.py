"""
A module for parsing information from various files.
"""

import os
import re
from typing import TYPE_CHECKING, Any, Iterable
from collections.abc import Callable

import numpy as np
import pandas as pd

from arc.common import get_angle_in_180_range, get_logger
from arc.exceptions import ConverterError, InputError, ParserError
from arc.molecule.element import get_element
from arc.parser.factory import ess_factory
from arc.species.converter import str_to_xyz

if TYPE_CHECKING:
    from arc.species.species import ARCSpecies

logger = get_logger()


def determine_ess(log_file_path: str,
                  raise_error: bool = True,
                  ) -> str | None:
    """
    Determine the ESS that generated a specific output file.

    Args:
        log_file_path (str): The disk location of the output file of interest.
        raise_error (bool): Whether to raise an error if the ESS cannot be determined.

    Returns: str | None
        The ESS name, e.g., 'gaussian', 'molpro', 'orca', 'qchem', 'terachem', or 'psi4'. ``None`` if unknown.
    """
    ess_name = None
    if log_file_path.endswith('.yml') or log_file_path.endswith('.yaml'):
        ess_name = 'yaml'
        return ess_name
    with open(log_file_path, 'r') as f:
        line = f.readline().lower()
        while ess_name is None and line != '':
            if 'gaussian' in line:
                ess_name = 'gaussian'
                break
            elif 'molpro' in line:
                ess_name = 'molpro'
                break
            elif 'o   r   c   a' in line or 'orca' in line:
                ess_name = 'orca'
                break
            elif 'psi4' in line or 'rob parrish' in line:
                ess_name = 'psi4'
                break
            elif 'qchem' in line:
                ess_name = 'qchem'
                break
            elif 'terachem' in line:
                ess_name = 'terachem'
                break
            elif 'x t b' in line.lower() or '$vibrational spectrum' in line:
                ess_name = 'xtb'
                break
            line = f.readline().lower()
    if ess_name is None and os.path.splitext(log_file_path)[-1] in ['.xyz', '.dat', '.geometry']:
        ess_name = 'terachem'
    if ess_name is None:
        if raise_error:
            raise InputError(f'The ESS that generated the file at {log_file_path} could not be identified.')
        else:
            logger.warning(f'The ESS that generated the file at {log_file_path} could not be identified.')
            return None
    return ess_name


def parse_xyz_from_file(log_file_path: str) -> dict[str, tuple] | None:
    """
    Fallback for parse_geometry()

    Parse xyz coordinated from:
    - .xyz: XYZ file
    - .gjf: Gaussian input file
    - .out or .log: ESS output file (Gaussian, Molpro, Orca, QChem, TeraChem) - calls parse_geometry()
    - .yml or .yaml files
    - other: Molpro or QChem input file

    Args:
        log_file_path (str): The file path.

    Returns: dict[str, tuple] | None
        The parsed cartesian coordinates.
    """
    if not os.path.isfile(log_file_path):
        raise InputError(f'Could not find file {log_file_path}')
    lines = _get_lines_from_file(log_file_path)
    file_extension = os.path.splitext(log_file_path)[1]
    xyz = None
    relevant_lines = list()
    if file_extension == '.xyz':
        for i, line in enumerate(reversed(lines)):
            splits = line.strip().split()
            if len(splits) == 1 and all([c.isdigit() for c in splits[0]]):
                # this is the last number of atoms line (important when parsing trajectories)
                num_of_atoms = int(splits[0])
                break
        else:
            raise ParserError(f'Could not identify the number of atoms line in the xyz file {log_file_path}')
        index = len(lines) - i - 1
        relevant_lines = lines[index + 2: index + 2 + num_of_atoms]
    elif file_extension == '.gjf':
        start_parsing = False
        for line in lines:
            if start_parsing and line and line != '\n' and line != '\r\n':
                relevant_lines.append(line)
            elif start_parsing:
                break
            else:
                splits = line.split()
                if len(splits) == 2 and all([s.isdigit() for s in splits]):
                    start_parsing = True
    elif file_extension in ['.yml', '.yaml']:
        ess_adapter = ess_factory(log_file_path=log_file_path, ess_adapter='yaml')
        xyz = ess_adapter.parse_geometry()
    else:
        record = False
        for line in lines:
            if '$end' in line or '}' in line:
                break
            if record and len(line.split()) == 4:
                relevant_lines.append(line)
            elif '$molecule' in line:
                record = True
            elif 'geometry={' in line:
                record = True
        if not relevant_lines:
            raise ParserError(f'Could not parse xyz coordinates from file {log_file_path}')
    if xyz is None and relevant_lines:
        xyz = str_to_xyz(''.join([line for line in relevant_lines if line]))
    return xyz


def make_parser(parse_method: str,
                return_type: type,
                error_message: str,
                fallback: Callable | None = None,
                ) -> Callable[[str, bool], Any | None]:
    """
    Create a parser function for a specific ESS property.

    Args:
        parse_method (str): Name of the parse method in ESSAdapter
        return_type (Type): Expected return type (for type hinting)
        error_message (str): Template for error message (uses {path} placeholder)
        fallback (callable, optional): Fallback function to call if the ESS adapter method fails.

    Returns:
        Callable: Configured parser function
    """
    def parser(log_file_path: str, raise_error: bool = False) -> return_type:
        ess_name = determine_ess(log_file_path=log_file_path, raise_error=False)
        result = None
        if ess_name is not None:
            adapter = ess_factory(log_file_path=log_file_path, ess_adapter=ess_name)
            method = getattr(adapter, parse_method, None)
            if callable(method):
                result = method()
        if result is None and fallback is not None:
            try:
                result = fallback(log_file_path)
            except Exception as e:
                logger.error(f'Fallback parsing failed for {log_file_path}: {e}')
        if result is None and raise_error:
            raise ParserError(error_message.format(path=log_file_path))
        return result
    return parser

parse_geometry = make_parser(
    parse_method='parse_geometry',
    return_type=dict[str, tuple] | None,
    error_message='Could not parse the geometry from {path} using either an ESS adapter or XYZ parser.',
    fallback=parse_xyz_from_file,
)

parse_geometry_in_normal_mode_frame = make_parser(
    parse_method='parse_geometry_in_normal_mode_frame',
    return_type=dict[str, tuple] | None,
    error_message='Could not parse a geometry in the frame of the normal modes from {path}.',
    fallback=parse_xyz_from_file,
)

parse_frequencies = make_parser(
    parse_method='parse_frequencies',
    return_type=np.ndarray | None,
    error_message='Could not parse frequencies from {path}',
)

parse_normal_mode_displacement = make_parser(
    parse_method='parse_normal_mode_displacement',
    return_type=tuple[np.ndarray | None, np.ndarray | None],
    error_message='Could not parse normal mode displacement from {path}',
)

parse_t1 = make_parser(
    parse_method='parse_t1',
    return_type=float | None,
    error_message='Could not parse T1 from {path}',
)

parse_e_elect = make_parser(
    parse_method='parse_e_elect',
    return_type=float | None,
    error_message='Could not parse e_elect from {path}',
)

explain_missing_e_elect = make_parser(
    parse_method='explain_missing_e_elect',
    return_type=str | None,
    error_message='Could not explain a missing e_elect in {path}',
)

parse_zpe_correction = make_parser(
    parse_method='parse_zpe_correction',
    return_type=float | None,
    error_message='Could not parse zpe correction from {path}',
)

parse_1d_scan_energies = make_parser(
    parse_method='parse_1d_scan_energies',
    return_type=tuple[list[float] | None, list[float] | None],
    error_message='Could not parse 1d scan energies from {path}',
)

parse_1d_scan_coords = make_parser(
    parse_method='parse_1d_scan_coords',
    return_type=list[dict[str, tuple]] | None,
    error_message='Could not parse 1d scan coords from {path}',
)

parse_1d_scan_energies_hartree = make_parser(
    parse_method='parse_1d_scan_energies_hartree',
    return_type=tuple[list[float] | None, list[float] | None],
    error_message='Could not parse 1d scan absolute energies (Hartree) from {path}',
)

parse_irc_traj = make_parser(
    parse_method='parse_irc_traj',
    return_type=list[dict[str, tuple]] | None,
    error_message='Could not parse IRC trajectory from {path}',
)

# Rich IRC parser. Sibling of parse_irc_traj — emits per-point dicts with
# energy, reaction coordinate, gradients, direction, and xyz so consumers
# don't have to align fields across multiple narrow parses. ESS adapters
# that don't implement parse_irc_path get None back from make_parser
# (graceful fallback to the geometry-only parse_irc_traj at call sites).
parse_irc_path = make_parser(
    parse_method='parse_irc_path',
    return_type=list[dict] | None,
    error_message='Could not parse rich IRC path from {path}',
)

parse_irc_ts_energy = make_parser(
    parse_method='parse_irc_ts_energy',
    return_type=float | None,
    error_message='Could not parse the energy of the IRC TS from {path}',
)

parse_scan_conformers = make_parser(
    parse_method='parse_scan_conformers',
    return_type=pd.DataFrame | None,
    error_message='Could not parse scan conformers from {path}',
)

parse_nd_scan_energies = make_parser(
    parse_method='parse_nd_scan_energies',
    return_type=dict | None,
    error_message='Could not parse nd scan energies from {path}',
)

parse_dipole_moment = make_parser(
    parse_method='parse_dipole_moment',
    return_type=float | None,
    error_message='Could not parse dipole moment from {path}',
)

parse_polarizability = make_parser(
    parse_method='parse_polarizability',
    return_type=float | None,
    error_message='Could not parse polarizability from {path}',
)

parse_opt_steps = make_parser(
    parse_method='parse_opt_steps',
    return_type=int | None,
    error_message='Could not parse opt steps from {path}',
)

parse_ess_version = make_parser(
    parse_method='parse_ess_version',
    return_type=str | None,
    error_message='Could not parse ESS version from {path}',
)

parse_wavefunction_stability = make_parser(
    parse_method='parse_wavefunction_stability',
    return_type=dict | None,
    error_message='Could not parse a wavefunction stability analysis from {path}',
)

parse_s_squared = make_parser(
    parse_method='parse_s_squared',
    return_type=dict | None,
    error_message='Could not parse S**2 spin diagnostic from {path}',
)


def s_squared_expected_from_multiplicity(multiplicity: int | float | None) -> float | None:
    """
    Compute the ideal (spin-pure) expectation value ``S(S+1)`` of the total-spin
    operator from a spin multiplicity.

    For a spin state of multiplicity ``m`` the total spin is ``S = (m - 1) / 2``
    and the ideal ``<S**2>`` is ``S * (S + 1)`` (e.g. doublet ``m=2`` → 0.75,
    triplet ``m=3`` → 2.0).

    Args:
        multiplicity (int | float | None): The spin multiplicity.

    Returns: float | None
        The ideal ``S(S+1)`` value, or ``None`` if ``multiplicity`` is missing
        or not a positive number.
    """
    if multiplicity is None:
        return None
    try:
        m = float(multiplicity)
    except (TypeError, ValueError):
        return None
    if m < 1:
        return None
    s = (m - 1.0) / 2.0
    return s * (s + 1.0)


def get_normal_mode_displacement(log_file_path: str,
                                 label: str = '',
                                 ) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Get the frequencies and normal mode displacements reported in a frequency job's output file.

    ``None`` is returned, along with a warning naming the ESS, whenever the file yields no normal mode
    displacements, so that a caller can skip an analysis that requires them rather than operate on
    missing data. Only some of ARC's ESS parser adapters report normal mode displacements at all,
    the rest report none for every output file they are given. A file that cannot be read or parsed at
    all, an absent one included, yields ``None`` by the same route rather than propagating the error,
    so that one unreadable frequency output cannot end a run over every other species in it.

    Args:
        log_file_path (str): The path to the frequency job's output file.
        label (str, optional): The label of the species the job was run for, used in the warning message.

    Returns:
        tuple[np.ndarray, np.ndarray] | None: The frequencies and the normal mode displacements,
                                              ``None`` if they could not be parsed.
    """
    label_str = f' for {label}' if label else ''
    try:
        parsed = parse_normal_mode_displacement(log_file_path=log_file_path)
    except Exception as e:
        logger.warning(f'Parsing normal mode displacements{label_str} from {log_file_path} raised:\n{e}')
        return None
    freqs, normal_mode_disp = parsed if parsed is not None else (None, None)
    if normal_mode_disp is None or not len(normal_mode_disp):
        ess = determine_ess(log_file_path=log_file_path, raise_error=False) or 'unidentified ESS'
        logger.warning(f'Could not parse normal mode displacements{label_str} from the {ess} output file '
                       f'{log_file_path}. Not every ESS parser adapter in ARC reports normal mode '
                       f'displacements.')
        return None
    return freqs, normal_mode_disp


def parse_1d_scan_full_result(log_file_path: str) -> dict:
    """
    Parse a 1D rotor scan log into a single bundle of derived quantities suitable
    for both ARC-internal use and TCKDB upload.

    The returned dict aggregates what individual narrow parsers expose so that
    callers (in particular the ``output.yml`` writer) don't have to re-walk the
    log file three times. Fields are populated independently — any of them may
    be ``None`` if the underlying parser cannot extract that information for the
    given ESS log.

    The wrapper never raises: a path that is missing, unreadable or not
    recognisable as any ESS output, and a narrow parser that raises on a
    malformed log, each yield ``None`` for the affected fields and are reported
    at debug level. Every key is present in the returned dict in all cases, so
    a caller needs no exception handling of its own.

    Args:
        log_file_path (str): Path to the ESS scan log.

    Returns: dict
        ``{
            'angles_deg': list[float] | None,
            'relative_energies_kj_mol': list[float] | None,
            'absolute_energies_hartree': list[float] | None,
            'zero_energy_reference_hartree': float | None,   # min absolute energy
            'geometries': list[dict[str, tuple]] | None,
        }``

        ``angles_deg`` is taken from the relative-energies parse (the
        established source of truth) when available, else from the absolute
        parse. ``zero_energy_reference_hartree`` is the minimum of
        ``absolute_energies_hartree`` when present, else ``None``.
    """
    readable = bool(log_file_path) and os.path.isfile(log_file_path)
    if not readable:
        logger.debug(f'Cannot parse a 1D scan result: {log_file_path!r} is not a file.')

    def _call(parser_function):
        """Run one narrow parser, degrading to ``None`` instead of raising."""
        if not readable:
            return None
        try:
            return parser_function(log_file_path=log_file_path)
        except Exception:
            logger.debug(f'Parsing a 1D scan result from {log_file_path!r} raised', exc_info=True)
            return None

    def _call_pair(parser_function):
        """Run one narrow parser that reports a pair, degrading to ``(None, None)``."""
        result = _call(parser_function)
        if isinstance(result, tuple) and len(result) == 2:
            return result
        return None, None

    rel_energies, rel_angles = _call_pair(parse_1d_scan_energies)
    abs_energies, abs_angles = _call_pair(parse_1d_scan_energies_hartree)
    geometries = _call(parse_1d_scan_coords)

    def _to_list(x):
        """Coerce a numpy sequence to plain floats so YAML/JSON serialisers
        downstream never see a numpy scalar; ``None`` for anything else."""
        if x is None:
            return None
        try:
            return [float(v) for v in x]
        except (TypeError, ValueError):
            return None

    rel_energies = _to_list(rel_energies)
    rel_angles = _to_list(rel_angles)
    abs_energies = _to_list(abs_energies)
    abs_angles = _to_list(abs_angles)

    angles = rel_angles if rel_angles is not None else abs_angles

    zero_ref = None
    if abs_energies:
        zero_ref = min(abs_energies)

    return {
        'angles_deg': angles,
        'relative_energies_kj_mol': rel_energies,
        'absolute_energies_hartree': abs_energies,
        'zero_energy_reference_hartree': zero_ref,
        'geometries': geometries,
    }


def scan_angles_to_displacement(angles) -> list[float]:
    """
    Convert absolute scan-coordinate values into displacements from the first sample.

    ESSs report the scanned dihedral on their own origin: Gaussian echoes the
    running internal-coordinate value, Orca tabulates the requested surface
    coordinate on a -180 to 180 range. ARC's scan contract is a displacement
    from the scan's first point, so every adapter routes its raw angles through
    this function and downstream consumers see one convention.

    The displacement is accumulated from the per-step differences, each taken in
    the -180 to +180 degree range. It starts at zero, retains the sign of the scan
    direction (negative for a scan with a negative step size), and is not folded
    into the 0-360 degree range, so a sweep that completes a full turn ends at
    +/-360 degrees. Consecutive scan points are assumed to be less than 180 degrees
    apart.

    Args:
        angles (list[float] | np.ndarray): The scanned coordinate values in degrees,
                                           in source order.

    Returns: list[float]
        The displacement of each sample from the first, in degrees.
    """
    angle_arr = np.array(angles, float)
    if not angle_arr.size:
        return list()
    steps = [get_angle_in_180_range(step, round_to=None) for step in np.diff(angle_arr)]
    return np.concatenate(([0.0], np.cumsum(steps))).tolist() if len(steps) else [0.0]


def parse_1d_scan_energies_from_specific_angle(log_file_path: str,
                                               initial_angle: float,
                                               ) -> tuple[list[float] | None, list[float] | None]:
    """
    Parse the energies of a 1D scan from a specific angle.

    Args:
        log_file_path (str): The path to the ESS output file.
        initial_angle (float): The initial angle of the scan in degrees.

    Returns: tuple[list[float] | None, list[float] | None]
        The electronic energy in kJ/mol and the dihedral scan angle in degrees.
    """
    energies, angles = parse_1d_scan_energies(log_file_path=log_file_path)
    if angles is not None and len(angles) > 0:
        angles = [float(angle) + initial_angle for angle in angles]
    else:
        angles = None
    return energies, angles


def parse_scan_args(file_path: str) -> dict:
    """
    Get the scan arguments, including which internal coordinates (IC) are being scanned, which are frozen,
    what is the step size and the number of atoms, etc.

    Args:
        file_path (str): The path to a readable output file.

    Raises:
        NotImplementedError: If files other than Gaussian log is input

    Returns: dict
        A dictionary that contains the scan arguments as well as step number, step size, number of atom::

              {'scan': <list, atom indexes of the torsion to be scanned>,
               'freeze': <list, list of internal coordinates identified by atom indexes>,
               'step': <int, number of steps to scan>,
               'step_size': <float, the size of each step>,
               'n_atom': <int, the number of atoms of the molecule>,
               }
    """
    ess_name = determine_ess(log_file_path=file_path, raise_error=False)
    scan_args = {'scan': None, 'freeze': [],
                 'step': 0, 'step_size': 0, 'n_atom': 0}
    if ess_name == 'gaussian':
        try:
            # g09, g16
            scan_blk = parse_str_blocks(file_path, 'The following ModRedundant input section has been read:',
                                        'Isotopes and Nuclear Properties', regex=False)[0][1:-1]
        except IndexError:  # Cannot find any block
            # g03
            scan_blk_1 = parse_str_blocks(file_path, 'The following ModRedundant input section has been read:',
                                          'GradGradGradGrad', regex=False)[0][1:-2]
            scan_blk_2 = parse_str_blocks(file_path, 'NAtoms=',
                                          'One-electron integrals computed', regex=False)[0][:1]
            scan_blk = scan_blk_1 + scan_blk_2
        scan_pat = r'[DBA]?(\s+\d+){2,4}\s+S\s+\d+[\s\d.]+'
        frz_pat = r'[DBA]?(\s+\d+){2,4}\s+F'
        value_pat = r'[\d.]+'
        for line in scan_blk:
            if re.search(scan_pat, line.strip()):
                values = re.findall(value_pat, line)
                scan_len = len(values) - 2  # atom indexes + step + stepsize
                scan_args['scan'] = [int(values[i]) for i in range(scan_len)]
                scan_args['step'] = int(values[-2])
                scan_args['step_size'] = float(values[-1])
            if re.search(frz_pat, line.strip()):
                values = re.findall(value_pat, line)
                scan_args['freeze'].append([int(values[i]) for i in range(len(values))])
            if 'NAtoms' in line:
                scan_args['n_atom'] = int(line.split()[1])
    else:
        raise NotImplementedError(f'parse_scan_args() can currently only parse Gaussian output files, got {ess_name}')
    return scan_args


def parse_str_blocks(file_path: str,
                     head_pat: re.Match | str,
                     tail_pat: re.Match | str,
                     regex: bool = True,
                     tail_count: int = 1,
                     block_count: int = 1,
                     ) -> list[str]:
    """
    Return a list of blocks defined by the head pattern and the tail pattern.

    Args:
        file_path (str): The path to the readable file.
        head_pat (str/regex): Str pattern or regular expression of the head of the block.
        tail_pat (str/regex): Str pattern or regular expresion of the tail of the block.
        regex (bool, optional): Use regex (True) or str pattern (False) to search.
        tail_count (int, optional): The number of times that the tail repeats.
        block_count (int, optional): The max number of blocks to search. -1 for any number.

    Raises:
        InputError: If the file could not be found.

    Returns: list[str]
        List of str blocks.
    """
    if not os.path.isfile(file_path):
        raise InputError('Could not find file {0}'.format(file_path))
    with open(file_path, 'r') as f:
        blks = []
        # Different search mode
        if regex:
            def search(x, y):
                return re.search(x, y)
        else:
            def search(x, y):
                return x in y
        # 'search' for the head or 'read' until the tail
        mode = 'search'
        line = f.readline()
        while line != '':
            if mode == 'search':
                # Stop searching if enough blocks were found.
                if (len(blks)) == block_count:
                    break
                # Check if matching the head pattern.
                else:
                    match = search(head_pat, line)
                    # Switch to 'read' mode.
                    if match:
                        tail_repeat = 0
                        mode = 'read'
                        blks.append([])
                        blks[-1].append(line)
            elif mode == 'read':
                blks[-1].append(line)
                match = search(tail_pat, line)
                if match:
                    tail_repeat += 1
                    # If there are enough tail patterns, switch to 'search' mode.
                    if tail_repeat == tail_count:
                        mode = 'search'
            line = f.readline()
        # Remove the last incomplete search
        if len(blks) > 0 and (tail_repeat != tail_count):
            blks.pop()
        return blks


def parse_trajectory(path: str) -> list[dict[str, tuple]] | None:
    """
    Parse all geometries from an xyz trajectory file or an ESS output file.

    Args:
        path (str): The file path.

    Raises:
        ParserError: If the trajectory could not be read.

    Returns: list[dict[str, tuple]] | None
        Entries are xyz's on the trajectory.
    """
    ess_file, traj = False, None
    # GSM emits stringfile.xyz0000, stringfile.xyz0001, ... — the four-digit
    # suffix is the GSM iteration index, not a different format. Treat any
    # ``.xyz`` followed by optional digits as a plain XYZ trajectory and skip
    # the ESS sniff (which would warn benignly on a non-ESS file).
    if not re.search(r'\.xyz\d*$', path):
        ess_file = bool(determine_ess(log_file_path=path, raise_error=False))
    if ess_file:
        try:
            traj = parse_1d_scan_coords(log_file_path=path)
        except (ValueError, TypeError):
            pass
        if not traj:
            try:
                traj = parse_irc_traj(log_file_path=path)
            except (ValueError, TypeError):
                return None
    else:
        # this is not an ESS output file, probably an XYZ format file with several Cartesian coordinates
        skip_line = False
        num_of_atoms = 0
        traj, xyz_lines = list(), list()
        lines = _get_lines_from_file(path)
        for line in lines:
            splits = line.strip().split()
            if len(splits) == 1 and all([c.isdigit() for c in splits[0]]):
                if len(xyz_lines):
                    if len(xyz_lines) != num_of_atoms:
                        raise ParserError(f'Could not parse trajectory, expected {num_of_atoms} atoms, '
                                          f'but got {len(xyz_lines)} for point {len(traj) + 1} in the trajectory.')
                    traj.append(str_to_xyz(''.join([xyz_line for xyz_line in xyz_lines])))
                num_of_atoms = int(splits[0])
                skip_line = True
                xyz_lines = list()
            elif skip_line:
                # skip the comment line
                skip_line = False
                continue
            else:
                xyz_lines.append(line)
        if len(xyz_lines):
            # add the last point in the trajectory
            if len(xyz_lines) != num_of_atoms:
                raise ParserError(f'Could not parse trajectory, expected {num_of_atoms} atoms, '
                                  f'but got {len(xyz_lines)} for point {len(traj) + 1} in the trajectory.')
            traj.append(str_to_xyz(''.join([xyz_line for xyz_line in xyz_lines])))
    if not traj:
        logger.error(f'Could not parse trajectory from {path}')
        return None
    return traj


def parse_gsm_stringfile_energies(path: str) -> list[float] | None:
    """
    Parse the per-frame energy values from the comment lines of a GSM
    (Growing String Method) ``stringfile.xyzNNNN`` trajectory.

    ``molecularGSM`` writes each node as a standard XYZ block whose second
    (comment) line holds that node's energy **relative to the first node**,
    conventionally in kcal/mol (so the first node is ``0.000000``). This
    helper returns one float per frame, in frame order.

    This is intentionally separate from :func:`parse_trajectory` (which
    only returns coordinates and is shared by scan / IRC / ESS callers) so
    that adding energy extraction here cannot change the behavior of any
    existing ``parse_trajectory`` caller.

    Note:
        Some ``molecularGSM`` builds/configurations write ``0.000000`` for
        every comment line (no energy emitted — this is the case for ARC's
        current xtb_gsm build). This function faithfully returns those
        zeros; the caller must decide whether an all-zero column is a real
        (degenerate) profile or the "no energy written" sentinel.

    Args:
        path (str): The stringfile path.

    Returns: list[float] | None
        Per-frame comment-line energies (frame order), or ``None`` if the
        file is absent or any frame's comment line is not a leading float
        (i.e. the file does not carry a per-frame energy column at all).
    """
    if not os.path.isfile(path):
        return None
    lines = _get_lines_from_file(path)
    energies: list[float] = []
    i, n = 0, len(lines)
    while i < n:
        header = lines[i].strip().split()
        # An XYZ atom-count header is a single all-digit token; anything
        # else (blank/partial trailing lines) is skipped.
        if len(header) == 1 and header[0].isdigit():
            num_atoms = int(header[0])
            comment_idx = i + 1
            if comment_idx >= n:
                break
            comment_tokens = lines[comment_idx].strip().split()
            if not comment_tokens:
                return None
            try:
                energies.append(float(comment_tokens[0]))
            except ValueError:
                # No numeric energy in the comment column — this file is a
                # plain geometry trajectory, not an energy-bearing GSM
                # stringfile. Report ``None`` rather than a partial list.
                return None
            i = comment_idx + 1 + num_atoms
        else:
            i += 1
    return energies or None


def parse_neb_ts_geometry(log_file_path: str) -> dict[str, tuple] | None:
    """
    Parse the latest complete post-convergence geometry of the last ORCA NEB run.

    The climbing image is printed as a ``SADDLE POINT (ANGSTROEM)`` block; later TS
    optimization geometries use ``CARTESIAN COORDINATES (ANGSTROEM)`` blocks.
    Endpoint coordinates before NEB convergence are never returned. Incomplete or
    malformed blocks do not replace an earlier usable geometry from the same run.

    Args:
        log_file_path (str): The path to the ORCA NEB-TS output file.

    Raises:
        InputError: If the file could not be found.

    Returns: dict[str, tuple] | None
        The last complete eligible geometry, or ``None`` if no such block exists.
    """
    lines = _get_lines_from_file(log_file_path)
    converged, xyz, atom_count = False, None, None
    for i, line in enumerate(lines):
        if '* O   R   C   A *' in line:
            converged, xyz, atom_count = False, None, None
        elif 'Number of atoms' in line:
            match = re.search(r'Number of atoms\s+\.+\s+(\d+)', line)
            if match:
                atom_count = int(match.group(1))
        elif 'THE NEB OPTIMIZATION HAS CONVERGED' in line:
            converged = True
        elif ('SADDLE POINT (ANGSTROEM)' in line
              or 'CARTESIAN COORDINATES (ANGSTROEM)' in line):
            j = i + 2
            start = j
            while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith('---'):
                j += 1
            if j == len(lines) or j == start or (atom_count is not None and j - start != atom_count):
                continue
            if any(len(row.split()) != 4 for row in lines[start:j]):
                continue
            try:
                candidate = str_to_xyz(''.join(lines[start:j]))
            except (ConverterError, ValueError, KeyError):
                continue
            if not np.isfinite(candidate['coords']).all():
                continue
            atom_count = len(candidate['symbols'])
            if converged:
                xyz = candidate
    return xyz


def parse_neb_ts_failure(log_file_path: str, require_finished: bool = True) -> str | None:
    """
    Determine whether an ORCA NEB-TS run finished, from the markers ORCA prints in its log.

    A run finished only if the log reports that the NEB converged, that the TS optimization after
    the NEB converged, and that ORCA terminated normally. The geometry in the log is not used.
    Otherwise the returned cause names the furthest phase the log reached:
    before the NEB calculation started, the endpoint pre-optimization (before the NEB iterations),
    the NEB iterations, the TS optimization, or the steps after the TS optimization.
    With ``require_finished=False``, only NEB convergence is checked; subsequent TS optimization
    and normal termination are not required. Callers must independently obtain a usable
    post-convergence geometry with ``parse_neb_ts_geometry`` before accepting a TS guess.
    An ORCA error-termination line, if present, is appended to the cause.
    If the file holds several ORCA runs, only the last one is judged.

    Args:
        log_file_path (str): The path to the ORCA NEB-TS output file.
        require_finished (bool): Whether TS convergence and normal termination are also required.

    Raises:
        InputError: If the file could not be found.

    Returns: str | None
        ``None`` if the required convergence markers are present, otherwise a cause starting with
        ``'orca_neb did not finish:'``.
    """
    neb_setup = neb_started = neb_converged = ts_converged = terminated_normally = False
    error_line = None
    for line in _get_lines_from_file(log_file_path):
        if '* O   R   C   A *' in line:
            neb_setup = neb_started = neb_converged = ts_converged = terminated_normally = False
            error_line = None
        elif 'Nudged Elastic Band Calculation' in line:
            neb_setup = True
        elif line.strip() == 'NEB OPTIMIZATION':
            neb_started = True
        elif 'THE NEB OPTIMIZATION HAS CONVERGED' in line:
            neb_started = neb_converged = True
        elif 'THE TS OPTIMIZATION HAS CONVERGED' in line:
            ts_converged = True
        elif 'ORCA TERMINATED NORMALLY' in line:
            terminated_normally = True
        elif 'ORCA finished by error termination' in line:
            error_line = line.strip()
    if neb_converged and (not require_finished or (ts_converged and terminated_normally)):
        return None
    if not neb_setup and not neb_started:
        cause = 'it stopped before the NEB iterations, before the NEB calculation started'
    elif not neb_started:
        cause = 'it stopped before the NEB iterations, during the endpoint pre-optimization'
    elif not neb_converged:
        cause = 'it stopped during the NEB iterations; the NEB did not converge'
    elif not ts_converged:
        cause = 'it stopped during the TS optimization after the NEB; the TS did not converge'
    else:
        cause = 'it stopped after the TS optimization, before ORCA terminated normally'
    if terminated_normally:
        cause = f'ORCA terminated normally, but {cause}'
    if error_line is not None:
        cause += f' ({error_line})'
    return f'orca_neb did not finish: {cause}'


def _get_lines_from_file(path: str) -> list[str]:
    """
    A helper function for getting a list of lines from a file.

    Args:
        path (str): The file path.

    Raises:
        InputError: If the file could not be read.

    Returns: list[str]
        Entries are lines from the file.
    """
    if os.path.isfile(path):
        with open(path, 'r') as f:
            lines = f.readlines()
    else:
        raise InputError(f'Could not find file {path}')
    return lines


def process_conformers_file(conformers_path: str) -> tuple[list[dict[str, tuple]], list[float]]:
    """
    Parse coordinates and energies from an ARC conformers file of either species or TSs.

    Args:
        conformers_path (str): The path to an ARC conformers file
                               (either a "conformers_before_optimization" or
                               a "conformers_after_optimization" file).

    Raises:
        InputError: If the file could not be found.

    Returns: tuple[list[dict[str, tuple]], list[float]]
        Conformer coordinates in a dict format, the respective energies in kJ/mol.
    """
    if not os.path.isfile(conformers_path):
        raise InputError(f'Conformers file {conformers_path} could not be found')
    with open(conformers_path, 'r') as f:
        lines = f.readlines()
    xyzs, energies = list(), list()
    line_index = 0
    while line_index < len(lines):
        if 'conformer' in lines[line_index] and ':' in lines[line_index] and lines[line_index].strip()[-2].isdigit():
            xyz, energy = '', None
            line_index += 1
            while len(lines) and line_index < len(lines) and lines[line_index].strip() \
                    and 'SMILES' not in lines[line_index] \
                    and 'energy' not in lines[line_index].lower() \
                    and 'guess method' not in lines[line_index].lower():
                xyz += lines[line_index]
                line_index += 1
            while len(lines) and line_index < len(lines) and 'conformer' not in lines[line_index]:
                if 'relative energy:' in lines[line_index].lower():
                    energy = float(lines[line_index].split()[2])
                line_index += 1
            xyzs.append(str_to_xyz(xyz))
            energies.append(energy)
        else:
            line_index += 1
    return xyzs, energies


NOBLE_GAS_CORE_RANGES = ((2, 0), (10, 2), (18, 10), (30, 18), (36, 28), (48, 36), (54, 46),
                         (70, 54), (80, 68), (86, 78))

MOLPRO_LIBRARY_ECP_PATTERN = re.compile(r'Library entry\s+\S+\s+ECP\s')


def get_atomic_number(symbol: str) -> int:
    """
    Get the atomic number of an element.

    Args:
        symbol (str): The element symbol, e.g., 'S'. 'D' and 'T' are treated as hydrogen.

    Returns:
        int: The atomic number.
    """
    return get_element('H' if symbol in ('D', 'T') else symbol).number


def get_core_electrons(symbol: str) -> int:
    """
    Get the number of frozen-core electrons of an element: the noble-gas core, plus the filled (n-1)d shell for
    p-block elements from Ga on and the filled 4f shell from Lu on. Each entry of ``NOBLE_GAS_CORE_RANGES`` is
    the last atomic number of a range and the number of frozen-core electrons in it.

    Args:
        symbol (str): The element symbol, e.g., 'S'. 'D' and 'T' are treated as hydrogen.

    Returns:
        int: The number of core electrons.
    """
    number = get_atomic_number(symbol)
    for last_number, core_electrons in NOBLE_GAS_CORE_RANGES:
        if number <= last_number:
            return core_electrons
    raise ValueError(f'No frozen-core electron count is defined for element {symbol} (Z = {number}).')


def sum_core_electrons(symbols: Iterable[str]) -> int | None:
    """
    Sum the frozen-core electrons of the given atoms.

    Args:
        symbols (Iterable[str]): The element symbols of the atoms.

    Returns:
        int | None: The number of core electrons, or ``None`` if an element has no table entry.
    """
    try:
        return sum(get_core_electrons(symbol) for symbol in symbols)
    except ValueError:
        return None


def parse_active_space(sp_path: str, species: 'ARCSpecies') -> dict[str, list[int] | tuple[int, int]] | None:
    """
    Parse the active space (electrons and orbitals) from a Molpro CCSD output file.
    Molpro reports an ECP from its library in a line such as
    ``Library entry BR     ECP ECP10MDF             selected for group  1``.

    Args:
        sp_path (str): The path to the sp job output file.
        species (ARCSpecies): The species to consider.

    Returns:
        dict[str, list[int] | tuple[int, int]] | None:
            The active orbitals. Possible keys are:
                 'occ' (list[int]): The occupied orbitals.
                 'closed' (list[int]): The closed-shell orbitals.
                 'frozen' (list[int]): The frozen orbitals.
                 'core' (list[int]): The core orbitals.
                 'e_o' (tuple[int, int]): The number of active electrons, determined by the total number
                 of electrons minus twice the number of core orbitals Molpro printed (or, if it printed
                 none, the frozen-core electrons of each atom, see ``get_core_electrons``), and the number
                 of active orbitals, determined by the number of closed-shell orbitals and active orbitals
                 (w/o core orbitals).
            ``None`` if the file is not a Molpro output, if an ECP is used and Molpro printed no core
            orbitals, or if no core count in [0, number of electrons] can be determined.
    """
    if not os.path.isfile(sp_path):
        raise InputError(f'Could not find file {sp_path}')
    if not determine_ess(sp_path) == 'molpro':
        return None
    active = dict()
    symbols = species.get_xyz()['symbols']
    nuclear_charge, total_closed_shell_orbitals, total_active_orbitals = None, None, None
    core_orbitals, closed_shell_orbitals, active_orbitals = None, None, None
    total_core_orbitals, has_library_ecp = None, False
    with open(sp_path, 'r') as f:
        lines = f.readlines()
    for line in lines:
        if MOLPRO_LIBRARY_ECP_PATTERN.search(line):
            has_library_ecp = True
        if 'NUCLEAR CHARGE:' in line:
            #  NUCLEAR CHARGE:                   32
            nuclear_charge = int(line.split()[-1])
        if 'Number of core orbitals:' in line:
            # Number of core orbitals:           1 (   1   0   0   0   0   0   0   0 )
            # Number of core orbitals:           3 (   3 )
            core_orbitals = line.split('(')[-1].split(')')[0].split()
            total_core_orbitals = int(line.split('(')[0].split()[-1])
        if 'Number of closed-shell orbitals:' in line:
            #  Number of closed-shell orbitals:  11 (   9   2 )
            #  Number of closed-shell orbitals:   8 (   8 )
            closed_shell_orbitals = line.split('(')[-1].split(')')[0].split()
            total_closed_shell_orbitals = int(line.split('(')[0].split()[-1])
        if 'Number of active' in line and 'orbitals' in line:
            #  Number of active  orbitals:        2 (   1   1 )
            #  Number of active  orbitals:        2 (   2 )
            active_orbitals = line.split('(')[-1].split(')')[0].split()
            total_active_orbitals = int(line.split('(')[0].split()[-1])
        if None not in [nuclear_charge, total_closed_shell_orbitals, total_active_orbitals,
                        core_orbitals, closed_shell_orbitals, active_orbitals]:
            break
    if nuclear_charge is None:
        return None
    atomic_number_sum = sum(get_atomic_number(symbol) for symbol in symbols)
    has_ecp = has_library_ecp or nuclear_charge < atomic_number_sum
    if total_core_orbitals is None:
        if has_ecp:
            logger.warning(f'Molpro printed no core orbitals for {species.label}, which has an ECP. '
                           f'The ECP core cannot be split per atom. Not setting an active space.')
            return None
        num_core_electrons = sum_core_electrons(symbols)
        if num_core_electrons is None:
            logger.warning(f'Molpro printed no core orbitals for {species.label}, and the element table '
                           f'has no core count for one of its elements. Not setting an active space.')
            return None
    else:
        num_core_electrons = 2 * total_core_orbitals
        table_core_electrons = None if has_ecp else sum_core_electrons(symbols)
        if table_core_electrons is not None and num_core_electrons != table_core_electrons:
            logger.warning(f'Molpro froze {num_core_electrons} core electrons for {species.label}, '
                           f'but the element table gives {table_core_electrons}. '
                           f'Using the {num_core_electrons} core electrons Molpro printed.')
    num_electrons = nuclear_charge - species.charge
    if not 0 <= num_core_electrons <= num_electrons:
        logger.warning(f'Got {num_core_electrons} core electrons for {species.label}, which has '
                       f'{num_electrons} electrons. Not setting an active space.')
        return None
    active_space_electrons = num_electrons - num_core_electrons
    if (total_closed_shell_orbitals is None) ^ (total_active_orbitals is None):
        num_active_space_orbitals = total_closed_shell_orbitals or total_active_orbitals
    else:
        num_active_space_orbitals = total_closed_shell_orbitals + total_active_orbitals
    active['e_o'] = (active_space_electrons, num_active_space_orbitals)
    if core_orbitals is not None:
        active['occ'] = [int(c) for c in core_orbitals]
        if closed_shell_orbitals is not None:
            active['closed'] = [int(c) for c in closed_shell_orbitals]
            for i in range(len(closed_shell_orbitals)):
                active['occ'][i] += int(closed_shell_orbitals[i])
                if active_orbitals is not None:
                    active['occ'][i] += int(active_orbitals[i])
        if active_orbitals is not None and int(active_orbitals[0]) == 0:
            # No 1st irrep is suggested to be active.
            # We should therefore add another active orbital to the 1st irrep.
            active['occ'][0] += 1
    return active
