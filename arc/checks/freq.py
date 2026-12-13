"""
A module for checking the vibrational frequencies of a frequency job against the species they belong to.
"""

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from arc.common import get_logger
from arc.exceptions import VectorsError
from arc.species.converter import xyz_from_data, xyz_to_dmat
from arc.species.vectors import project_onto_best_fit_line

if TYPE_CHECKING:
    from arc.species.species import ARCSpecies

logger = get_logger()

LINEAR_GEOMETRY_TOLERANCE = 0.02
BENT_GEOMETRY_THRESHOLD = 0.15
FREQ_ONLY_LINEARIZATION_TOLERANCE = 1e-3
SAME_LINEAR_GEOMETRY_TOLERANCE = 5e-3


class LinearModeShortfall(NamedTuple):
    """
    A frequency job that gave fewer vibrational frequencies than the 3N-5 of a linear molecule.

    Attributes:
        expected (int): The number of vibrational modes of the linear molecule, 3N-5.
        found (int): The number of frequencies the job gave.
        max_distance (float): The largest distance of an atom from the best-fit line through the atoms, in Angstrom.
        linear_xyz (dict): The geometry projected onto that line.
        graph_only (bool): Whether the geometry alone does not make the molecule linear, so that only its
                           molecular graph does (``max_distance`` exceeds ``LINEAR_GEOMETRY_TOLERANCE``).
    """
    expected: int
    found: int
    max_distance: float
    linear_xyz: dict
    graph_only: bool


def get_expected_number_of_vibrational_modes(number_of_atoms: int,
                                             is_linear: bool,
                                             ) -> int:
    """
    Get the number of vibrational modes of a molecule: 3N-5 for a linear molecule, 3N-6 for a non-linear one,
    and none for a single atom.

    Args:
        number_of_atoms (int): The number of atoms, N.
        is_linear (bool): Whether the molecule is linear.

    Returns:
        int: The number of vibrational modes.
    """
    if number_of_atoms < 2:
        return 0
    return 3 * number_of_atoms - 5 if is_linear else 3 * number_of_atoms - 6


def is_graph_linear(species: 'ARCSpecies') -> bool | None:
    """
    Get the verdict of a species' molecular graph on whether it is linear (``Molecule.is_linear``: a diatomic,
    a molecule of double bonds only, or a chain of alternating single and triple bonds). The verdict ignores
    lone pairs, so the graph O=S=O of the bent SO2 is linear.

    Args:
        species (ARCSpecies): The species.

    Returns:
        bool | None: The graph verdict, ``None`` if the species has no molecular graph.
    """
    if species.mol is None:
        return None
    return species.mol.is_linear()


def get_linear_mode_count_mismatch(species: 'ARCSpecies',
                                   xyz: dict | None,
                                   vibfreqs: list | np.ndarray | None,
                                   ) -> LinearModeShortfall | None:
    """
    Check whether a frequency job of a species that is not a transition state gave fewer frequencies than the
    3N-5 of a linear molecule, where the geometry makes it linear.

    Whether the geometry makes the molecule linear is decided by the largest distance of an atom from the
    best-fit line through the atoms (zero for a diatomic):

    - up to ``LINEAR_GEOMETRY_TOLERANCE`` Angstrom the molecule is linear, whatever its molecular graph says;
    - above it and up to ``BENT_GEOMETRY_THRESHOLD`` it is linear only if its molecular graph is linear
      (``is_graph_linear``), and only 3N-6 frequencies, the count of a bent geometry, are a shortfall;
    - above ``BENT_GEOMETRY_THRESHOLD`` it is bent.

    More frequencies than 3N-5 are never a shortfall.

    Args:
        species (ARCSpecies): The species.
        xyz (dict, optional): The geometry the frequencies were computed at.
        vibfreqs (list | np.ndarray, optional): The vibrational frequencies.

    Returns:
        LinearModeShortfall | None: The shortfall, ``None`` if there is none or the species is not checked.
    """
    if species.is_ts or vibfreqs is None or xyz is None or not xyz.get('coords'):
        return None
    number_of_atoms = len(xyz['coords'])
    if number_of_atoms < 2:
        return None
    expected = get_expected_number_of_vibrational_modes(number_of_atoms, is_linear=True)
    found = len(vibfreqs)
    if found >= expected:
        return None
    try:
        coords, max_distance = project_onto_best_fit_line(xyz['coords'])
    except VectorsError as e:
        logger.error(f'Could not check the vibrational frequency count of {species.label}: {e}')
        return None
    graph_only = max_distance > LINEAR_GEOMETRY_TOLERANCE
    if graph_only and (max_distance > BENT_GEOMETRY_THRESHOLD
                       or not is_graph_linear(species)
                       or found != get_expected_number_of_vibrational_modes(number_of_atoms, is_linear=False)):
        return None
    linear_xyz = xyz_from_data(coords=coords, symbols=xyz['symbols'], isotopes=xyz['isotopes'])
    return LinearModeShortfall(expected=expected, found=found, max_distance=max_distance,
                               linear_xyz=linear_xyz, graph_only=graph_only)


def is_same_linear_geometry(xyz_1: dict,
                            xyz_2: dict,
                            ) -> bool:
    """
    Check whether two geometries have the same atoms in the same order and the same interatomic distances,
    each within ``SAME_LINEAR_GEOMETRY_TOLERANCE`` Angstrom.

    Args:
        xyz_1 (dict): A geometry.
        xyz_2 (dict): Another geometry.

    Returns:
        bool: Whether the geometries are the same.
    """
    if tuple(xyz_1['symbols']) != tuple(xyz_2['symbols']):
        return False
    return bool(np.max(np.abs(np.array(xyz_to_dmat(xyz_1)) - np.array(xyz_to_dmat(xyz_2))))
                <= SAME_LINEAR_GEOMETRY_TOLERANCE)
