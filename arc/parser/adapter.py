"""
A module for the abstract ESSAdapter class
"""

import os
import time
from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING

from arc.common import get_logger

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


logger = get_logger()


class ESSEnum(str, Enum):
    """
    The supported electronic structure software (ESS) adapters.
    The available adapters are a finite set.
    """
    cfour = 'cfour'
    gaussian = 'gaussian'
    molpro = 'molpro'
    orca = 'orca'
    psi4 = 'psi4'
    qchem = 'qchem'
    terachem = 'terachem'
    xtb = 'xtb'
    yaml = 'yaml'


class ESSAdapter(ABC):
    """
    An abstract class for ESS adapters.
    """
    def __init__(self, log_file_path: str):
        """
        Initialize the ESSAdapter with the path to the log file, and check if the log file exists.

        Args:
            log_file_path (str): The path to the log file to be parsed.
        """
        self.log_file_path = log_file_path
        self.check_logfile_exists()

    @abstractmethod
    def logfile_contains_errors(self) -> bool:
        """
        Check if the ESS log file contains any errors.

        Returns: bool
            True if the log file contains errors, False otherwise.
        """
        pass

    @abstractmethod
    def parse_geometry(self) -> dict[str, tuple] | None:
        """
        Parse the xyz geometry from an ESS log file.

        Returns: dict[str, tuple] | None
            The cartesian geometry.
        """
        pass

    @abstractmethod
    def parse_frequencies(self) -> np.ndarray | None:
        """
        Parse the frequencies from a freq job output file.

        Returns: np.ndarray | None
            The parsed frequencies (in cm^-1).
        """
        pass

    @abstractmethod
    def parse_normal_mode_displacement(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Parse frequencies and normal mode displacement.

        Returns: tuple[np.ndarray | None, np.ndarray | None]
            The frequencies (in cm^-1) and the normal mode displacements.
        """
        pass

    @abstractmethod
    def parse_t1(self) -> float | None:
        """
        Parse the T1 parameter from a CC calculation.

        Returns: float | None
            The T1 parameter.
        """
        pass

    @abstractmethod
    def parse_e_elect(self) -> float | None:
        """
        Parse the electronic energy from an sp job output file.

        Returns: float | None
            The electronic energy in kJ/mol.
        """
        pass

    @abstractmethod
    def parse_zpe_correction(self) -> float | None:
        """
        Determine the calculated ZPE correction (E0 - e_elect) from a frequency output file.

        Returns: float | None
            The calculated zero point energy in kJ/mol.
        """
        pass

    @abstractmethod
    def parse_1d_scan_energies(self) -> tuple[list[float] | None, list[float] | None]:
        """
        Parse the 1D torsion scan energies from an ESS log file.

        Returns: tuple[list[float] | None, list[float] | None]
            The electronic energy in kJ/mol and the dihedral scan angle in degrees.
        """
        pass

    @abstractmethod
    def parse_1d_scan_coords(self) -> list[dict[str, tuple]] | None:
        """
        Parse the 1D torsion scan coordinates from an ESS log file.

        Returns: list[dict[str, tuple]]
            The Cartesian coordinates.
        """
        pass

    @abstractmethod
    def parse_irc_traj(self) -> list[dict[str, tuple]] | None:
        """
        Parse the IRC trajectory coordinates from an ESS log file.

        Returns: list[dict[str, tuple]]
            The Cartesian coordinates.
        """
        pass

    def parse_irc_start_geometry(self) -> dict[str, tuple] | None:
        """
        Parse the geometry an IRC job started from, as the ESS printed it for the input coordinates.

        The frame is the ESS's own and may differ from that of the input by a rigid-body motion. Adapters that
        don't implement this return ``None``.

        Returns: dict[str, tuple] | None
            The starting Cartesian coordinates, or ``None``.
        """
        return None

    @abstractmethod
    def parse_scan_conformers(self) -> 'pd.DataFrame' | None:
        """
        Parse all internal coordinates of scan conformers into a DataFrame.

        Returns:
            pd.DataFrame: DataFrame containing internal coordinates for all conformers
        """
        pass

    @abstractmethod
    def parse_nd_scan_energies(self) -> dict | None:
        """
        Parse the ND torsion scan energies from an ESS log file.

        Returns: dict | None
            The "results" dictionary, which has the following structure::

                  results = {'directed_scan_type': <str, used for the fig name>,
                             'scans': <list, entries are lists of torsion indices>,
                             'directed_scan': <dict, keys are tuples of '{0:.2f}' formatted dihedrals,
                                               values are dictionaries with the following keys and values:
                                               {'energy': <float, energy in kJ/mol>,  * only this is used here
                                                'xyz': <dict>,
                                                'is_isomorphic': <bool>,
                                                'trsh': <list, job.ess_trsh_methods>}>
                             }
        """
        pass

    @abstractmethod
    def parse_dipole_moment(self) -> float | None:
        """
        Parse the dipole moment in Debye from an opt job output file.

        Returns: float | None
            The dipole moment in Debye.
        """
        pass

    @abstractmethod
    def parse_polarizability(self) -> float | None:
        """
        Parse the polarizability from a freq job output file, returns the value in Angstrom^3.

        Returns: float | None
            The polarizability in Angstrom^3.
        """
        pass

    def parse_geometry_in_normal_mode_frame(self) -> dict[str, tuple] | None:
        """
        Parse the geometry in the Cartesian frame in which ``parse_normal_mode_displacement()``
        reports the normal mode displacements of this log file.

        Returns: dict[str, tuple] | None
            The cartesian geometry.
        """
        return self.parse_geometry()

    def parse_1d_scan_energies_hartree(self) -> tuple[list[float] | None, list[float] | None]:
        """
        Parse the 1D torsion scan absolute electronic energies in Hartree.

        Default returns ``(None, None)`` so adapters that haven't implemented
        Hartree-preserving extraction don't break the new
        :func:`parse_1d_scan_full_result` wrapper. Callers must treat absence as
        "absolute energies unavailable for this ESS" and not as an error.

        Returns: tuple[list[float] | None, list[float] | None]
            The absolute electronic energy in Hartree and the dihedral scan angle
            in degrees, with the same point-filtering applied as
            :meth:`parse_1d_scan_energies`.
        """
        return None, None

    def parse_1d_scan_end_energies(self) -> tuple[float, float] | None:
        """
        Parse the energies of the first and of the last scan point when they are two separate computations of the
        same dihedral, a pair that ``parse_1d_scan_energies`` does not return as its first and last energies.

        Default returns ``None``: the first and last energies of ``parse_1d_scan_energies`` are the pair.

        Returns: tuple[float, float] | None
            The energy of the first and of the last point in kJ/mol, relative to the lowest scan point.
        """
        return None

    def parse_cartesian_hessian_lower_triangle(self) -> list[float] | None:
        """
        Parse the Cartesian Hessian and return its packed lower triangle.

        The triangle is row-major and includes the diagonal, i.e.
        ``[H[i][j] for i in range(3N) for j in range(i + 1)]``, in the ESS's
        native atomic units (hartree/bohr^2) with no SI conversion applied.

        Adapters that don't implement this return ``None``; the caller treats
        ``None`` as "no Cartesian Hessian available for this ESS".

        Returns: list[float] | None
            The lower triangle (length ``3N(3N + 1) / 2``), or ``None``.
        """
        return None

    def parse_cartesian_hessian_geometry(self) -> tuple[dict[str, tuple] | None, str | None]:
        """
        Parse the geometry in the same Cartesian frame as the Hessian.

        A Hessian is only meaningful alongside the geometry it was evaluated
        at, in the *same* frame: mass-weighting and projecting out translation
        and rotation both mix the two. Several ESSs report the Hessian in one
        frame and their canonical geometry in another (Gaussian prints force
        constants in the input orientation but reports geometries in the
        standard orientation, a pure rotation apart), so a consumer that pairs
        :meth:`parse_cartesian_hessian_lower_triangle` with
        :meth:`parse_geometry` can silently reconstruct the wrong spectrum.
        This method is the frame-correct partner for the Hessian.

        Adapters that don't implement this return ``(None, None)``.

        Returns: tuple[dict[str, tuple] | None, str | None]
            The Cartesian geometry and a stable label naming its frame (e.g.
            ``'gaussian_input_orientation'``), or ``(None, None)`` when the
            frame-matched geometry is not recoverable.
        """
        return None, None

    def parse_opt_steps(self) -> int | None:
        """
        Parse the number of geometry optimization steps from an opt job output file.

        Returns: int | None
            The number of optimization cycles, or ``None`` if not an opt job or not parseable.
        """
        return None

    def parse_s_squared(self) -> dict[str, float | None] | None:
        """
        Parse the S**2 spin-contamination diagnostic from an unrestricted-reference ESS output.

        Only meaningful for unrestricted/open-shell calculations (restricted/closed-shell
        references do not print an ``<S**2>`` value). Adapters that don't implement this
        (or restricted/closed-shell logs) return ``None`` — the caller treats ``None`` as
        "no spin diagnostic available for this calc" and omits the block entirely.

        ``None`` therefore covers three situations that this method does not distinguish:
        an ESS with no reader here, a log holding no readable value, and a restricted
        reference, whose determinant is an exact eigenfunction of S**2 with
        ``<S**2> = S(S+1)`` by construction. A consumer that wants the restricted value
        computes it from the species' multiplicity rather than reading it off a log.

        Returns: dict[str, float | None] | None
            ``{'s_squared': float, 's_squared_expected': float | None,
               's_squared_annihilated': float | None}`` when an ``<S**2>`` value was parsed,
            else ``None``. ``s_squared`` is always present (and finite) when the dict is
            returned; the other two are ``None`` when the ESS doesn't report them.
        """
        return None

    def parse_wavefunction_stability(self) -> dict | None:
        """
        Parse the verdict of a wavefunction stability analysis.

        Only meaningful for an ESS that offers the analysis and for a log that ran it.
        Adapters that don't implement this return ``None``, which the caller records as
        no stability verdict for that calc, so an ESS with no reader here is
        indistinguishable from a log that holds no analysis.

        An adapter that does implement it returns the keys documented on
        ``GaussianParser.parse_wavefunction_stability``: ``verdict``, one of
        ``'stable'``, ``'internal_instability'``, ``'external_instability'``,
        ``'unattributed_instability'`` or ``'unknown'``, the ``internal_instability`` /
        ``external_instability`` flags, the ``relaxations`` an external verdict names, the
        ``negative_eigenvectors`` of the stability matrix and the ``lowest_eigenvalue``
        among the roots it reported, the ``restricted`` reference tested, and whether the
        verdict ``invalidates_analytic_freq``. ``'unattributed_instability'`` reports a
        wavefunction the ESS found unstable without saying which sector the instability
        lies in; only an adapter whose ESS leaves that open returns it. An adapter may add
        keys of its own for behaviour peculiar to its ESS.

        Returns: dict | None
            The structured verdict, or ``None``.
        """
        return None

    def parse_ess_version(self) -> str | None:
        """
        Parse the ESS software version string from the log file header.

        Returns: str | None
            A version string like ``'Gaussian 16, Revision C.01'`` or ``'ORCA 5.0.4'``, or ``None``.
        """
        return None

    def parse_ess_software(self) -> str | None:
        """
        Parse the name of the program whose results the file holds, where the file names it.

        A program's own log names no program here, since ``determine_ess`` identifies it. A file
        ARC wrote to hand an in-core program's results over, such as the ``output.yml`` of a
        PySCF job, names that program.

        Returns: str | None
            ARC's lowercase name of the program, e.g. ``'pyscf'``, or ``None``.
        """
        return None

    def parse_native_log(self) -> str | None:
        """
        Parse the path of the program's own log that the file names, where it names one.

        A program's own log names none. A file ARC wrote to hand an in-core program's results
        over may name the log that program wrote next to it, such as ``pyscf.log``.

        Returns: str | None
            The absolute path of that log when it exists, or ``None``.
        """
        return None

    def check_logfile_exists(self,
                             counter: int = 5,
                             sleep_time: int = 5,
                             ) -> None:
        """
        Check if the log file exists, and raise an error if it does not.

        Args:
            counter (int): The number of times to check for the log file.
            sleep_time (int): The time in seconds to wait between checks.
        """
        for _ in range(counter):
            if os.path.isfile(self.log_file_path):
                return None
            logger.debug(f'Log file {self.log_file_path} does not exist. '
                         f'Waiting {sleep_time} seconds before checking again.')
            time.sleep(sleep_time)
        raise FileNotFoundError(f'The log file {self.log_file_path} does not exist after {counter} attempts.')
