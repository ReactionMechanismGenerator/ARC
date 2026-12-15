"""
Reactive endpoints for a path-based transition-state search.

A reaction proceeds R -> R* <-> TS <-> P* -> P, where R -> R* and P* -> P are conformational changes and only
R* <-> P* is chemistry. A band strung between R and P carries both torsional legs as well as the reaction. This module
builds R* and P* so that the band contains only the chemistry: R* is the rotamer about the donor's bond toward the
acceptor that best presents the migrating hydrogen to the acceptor, and P* takes R*'s heavy-atom torsions.

Connectivity is read from the reactant and product graphs. Only the endpoints' conformations change, and spectator
hydrogens are relabeled only within the heavy atom they are bonded to on both sides, so the changed-bond set, and with
it the reaction channel the atom map selects, is preserved. Only a single hydrogen migrating within one molecule is
handled; anything else is returned unchanged.
"""

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from arc.mapping.channel_geometry import (heavy_path,
                                          neighbor_sets,
                                          normalized_signed_volume,
                                          side,
                                          stereocenters,
                                          )
from arc.mapping.cluster import build_complex_graph
from arc.species.vectors import apply_rodrigues_rotation, calculate_dihedral_angle

CLEARANCE_TO_HYDROGEN = 1.7
CLEARANCE_BETWEEN_HEAVY_ATOMS = 2.3
MINIMUM_CLEARANCE = 0.9
ATTACK_DISTANCE = 1.1


def superimpose(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """
    Superimpose one set of coordinates rigidly onto another (Kabsch), without reflection.

    Args:
        reference (np.ndarray): The coordinates to superimpose onto.
        moving (np.ndarray): The coordinates to move, in the same atom order.

    Returns:
        np.ndarray: The moved coordinates.
    """
    p, q = reference - reference.mean(0), moving - moving.mean(0)
    u, _, vt = np.linalg.svd(q.T @ p)
    d = np.sign(np.linalg.det(u @ vt))
    return q @ (u @ np.diag([1, 1, d]) @ vt) + reference.mean(0)


def rotate_about_bond(coords: np.ndarray, axis_from: int, axis_to: int, atoms: set[int], angle: float) -> np.ndarray:
    """
    Rotate atoms about a bond, by the right-hand rule along ``axis_from`` -> ``axis_to``.

    Args:
        coords (np.ndarray): The coordinates.
        axis_from (int): The first atom of the bond.
        axis_to (int): The second atom of the bond.
        atoms (set[int]): The atoms to rotate.
        angle (float): The angle, in radians.

    Returns:
        np.ndarray: The new coordinates.
    """
    axis = coords[axis_to] - coords[axis_from]
    rotated = apply_rodrigues_rotation([tuple(row) for row in coords], tuple(coords[axis_to]),
                                       tuple(axis / np.linalg.norm(axis)), angle, sorted(atoms))
    return np.array(rotated, dtype=float)


def dihedral(coords: np.ndarray, torsion: list[int]) -> float:
    """
    A dihedral angle, in radians.

    Args:
        coords (np.ndarray): The coordinates.
        torsion (list[int]): The four atoms.

    Returns:
        float: The angle.
    """
    return calculate_dihedral_angle([tuple(row) for row in coords], torsion, units='rads')


def attack_points(coords: np.ndarray, neighbors: dict[int, set[int]], acceptor: int) -> list[np.ndarray]:
    """
    Where the migrating hydrogen is best placed near the acceptor: the two points ``ATTACK_DISTANCE`` from it along the
    normal to the plane of its neighbors, or, for an acceptor with fewer than two neighbors, whose approach direction
    the geometry does not fix, the acceptor itself.

    Args:
        coords (np.ndarray): The coordinates.
        neighbors (dict[int, set[int]]): The connectivity.
        acceptor (int): The acceptor.

    Returns:
        list[np.ndarray]: The points.
    """
    others = sorted(neighbors[acceptor])
    if len(others) < 2:
        return [coords[acceptor]]
    offsets = np.array([coords[i] for i in others]) - coords[acceptor]
    normal = np.linalg.svd(offsets - offsets.mean(0))[2][-1] if len(others) > 2 else np.cross(offsets[0], offsets[1])
    if np.linalg.norm(normal) < 1e-8:
        return [coords[acceptor]]
    normal = normal / np.linalg.norm(normal)
    return [coords[acceptor] + ATTACK_DISTANCE * normal, coords[acceptor] - ATTACK_DISTANCE * normal]


def clearance(symbols: list[str], coords: np.ndarray, neighbors: dict[int, set[int]]) -> float:
    """
    The closest contact between atoms that are neither bonded nor share a neighbor, relative to
    ``CLEARANCE_TO_HYDROGEN`` for a contact with a hydrogen and ``CLEARANCE_BETWEEN_HEAVY_ATOMS`` otherwise.

    Args:
        symbols (list[str]): The element symbols.
        coords (np.ndarray): The coordinates.
        neighbors (dict[int, set[int]]): The connectivity.

    Returns:
        float: The smallest ratio; infinite when no pair qualifies.
    """
    worst = np.inf
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            if j in neighbors[i] or neighbors[i] & neighbors[j]:
                continue
            limit = CLEARANCE_TO_HYDROGEN if 'H' in (symbols[i], symbols[j]) else CLEARANCE_BETWEEN_HEAVY_ATOMS
            worst = min(worst, float(np.linalg.norm(coords[i] - coords[j])) / limit)
    return worst


def match_spectator_stereo(reactant: np.ndarray,
                           product: np.ndarray,
                           centers: list[int],
                           r_neighbors: dict[int, set[int]],
                           ) -> tuple[np.ndarray, str]:
    """
    Give the product the reactant's configuration at every spectator stereocenter. When every one of them is
    inverted the product is mirrored; a mixture cannot be fixed by a reflection and is reported.

    Args:
        reactant (np.ndarray): The reactant coordinates.
        product (np.ndarray): The product coordinates, in reactant atom order.
        centers (list[int]): The spectator stereocenters: stereocenters of the reactant graph, other than the donor and
                             the acceptor, with the same neighbors in the product.
        r_neighbors (dict[int, set[int]]): The reactant connectivity.

    Returns:
        tuple[np.ndarray, str]: The product coordinates, and ``'none'`` (no spectator), ``'consistent'``,
                                ``'mirrored'`` or ``'mixed'``.
    """
    if not centers:
        return product, 'none'
    inverted = [c for c in centers
                if np.sign(normalized_signed_volume(reactant, c, sorted(r_neighbors[c])))
                != np.sign(normalized_signed_volume(product, c, sorted(r_neighbors[c])))]
    if not inverted:
        return product, 'consistent'
    if len(inverted) == len(centers):
        return superimpose(reactant, product * np.array([-1.0, 1.0, 1.0])), 'mirrored'
    return product, 'mixed'


def rms_distance(first: np.ndarray, second: np.ndarray) -> float:
    """
    The root-mean-square distance between two sets of coordinates in the same atom order.

    Args:
        first (np.ndarray): The first coordinates.
        second (np.ndarray): The second coordinates.

    Returns:
        float: The distance.
    """
    return float(np.sqrt(np.mean(np.sum((first - second) ** 2, axis=1))))


def rotamer_angles(neighbors: dict[int, set[int]], donor: int, pivot: int) -> tuple[float, ...]:
    """
    The rotations about the pivot bond to try for R*: the three staggered rotamers, or none but the reactant's own
    when the bond is in a ring, where a rotation would bend the ring instead of turning a torsion.

    Args:
        neighbors (dict[int, set[int]]): The reactant connectivity.
        donor (int): The donor.
        pivot (int): The donor's neighbor toward the acceptor.

    Returns:
        tuple[float, ...]: The angles, in radians.
    """
    if side(neighbors, donor, pivot) & (neighbors[pivot] - {donor}):
        return (0.0,)
    return 0.0, 2 * math.pi / 3, 4 * math.pi / 3


def reactive_endpoints(symbols: list[str],
                       reactant: np.ndarray,
                       product: np.ndarray,
                       r_neighbors: dict[int, set[int]],
                       p_neighbors: dict[int, set[int]],
                       spectators: list[int],
                       ) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Build R* and P* for a single intramolecular hydrogen migration.

    Args:
        symbols (list[str]): The element symbols, in reactant order.
        reactant (np.ndarray): The reactant coordinates.
        product (np.ndarray): The product coordinates, ordered by the atom map (row i is the image of atom i).
        r_neighbors (dict[int, set[int]]): The reactant connectivity.
        p_neighbors (dict[int, set[int]]): The product connectivity, in reactant indices.
        spectators (list[int]): The reactant's stereocenters.

    Returns:
        tuple[np.ndarray, np.ndarray, dict]: R*, P* and a report; the inputs unchanged, with ``report['applied']``
                                             ``False``, when the reaction is not a single hydrogen migration.
    """
    reactant = np.asarray(reactant, dtype=float)
    product = superimpose(reactant, np.asarray(product, dtype=float))
    moving = [h for h, s in enumerate(symbols) if s == 'H' and r_neighbors[h] != p_neighbors[h]]
    if len(moving) != 1 or len(r_neighbors[moving[0]]) != 1 or len(p_neighbors[moving[0]]) != 1:
        return reactant, product, {'applied': False}
    hydrogen = moving[0]
    donor, acceptor = next(iter(r_neighbors[hydrogen])), next(iter(p_neighbors[hydrogen]))
    centers = [c for c in spectators if c not in (donor, acceptor) and r_neighbors[c] == p_neighbors[c]]
    product, stereo = match_spectator_stereo(reactant, product, centers, r_neighbors)
    path = heavy_path(r_neighbors, symbols, donor, acceptor)
    if path is None or len(path) < 2:
        return reactant, product, {'applied': False}
    pivot = path[1]
    fragment = side(r_neighbors, donor, pivot)

    def score(coords: np.ndarray) -> float:
        """The distance from the migrating hydrogen to the nearest attack point of the acceptor."""
        return min(float(np.linalg.norm(coords[hydrogen] - point))
                   for point in attack_points(coords, r_neighbors, acceptor))

    candidates = list()
    for angle in rotamer_angles(r_neighbors, donor, pivot):
        rotated = rotate_about_bond(reactant, pivot, donor, fragment, angle)
        if clearance(symbols, rotated, r_neighbors) > MINIMUM_CLEARANCE:
            candidates.append((score(rotated), angle))
    best_score, best_angle = min(candidates) if candidates else (score(reactant), 0.0)
    r_star = rotate_about_bond(reactant, pivot, donor, fragment, best_angle)

    p_star = product.copy()
    heavy = [i for i, s in enumerate(symbols) if s != 'H']
    for b in heavy:
        for c in heavy:
            if c <= b or c not in p_neighbors[b] or c not in r_neighbors[b]:
                continue
            a_options = [x for x in r_neighbors[b] if x != c and symbols[x] != 'H' and x in p_neighbors[b]]
            d_options = [x for x in r_neighbors[c] if x != b and symbols[x] != 'H' and x in p_neighbors[c]]
            far = side(p_neighbors, c, b)
            if not a_options or not d_options or far & (p_neighbors[b] - {c}):
                continue
            torsion = [a_options[0], b, c, d_options[0]]
            delta = dihedral(r_star, torsion) - dihedral(p_star, torsion)
            p_star = rotate_about_bond(p_star, b, c, far - {c}, delta)
    p_star = superimpose(r_star, p_star)

    groups = dict()
    for i, s in enumerate(symbols):
        if s == 'H' and i != hydrogen and r_neighbors[i] == p_neighbors[i]:
            groups.setdefault(next(iter(r_neighbors[i])), list()).append(i)
    relabeled = 0
    for hydrogens in groups.values():
        if len(hydrogens) < 2:
            continue
        cost = np.array([[np.linalg.norm(r_star[a] - p_star[b]) for b in hydrogens] for a in hydrogens])
        _, columns = linear_sum_assignment(cost)
        placed = p_star[[hydrogens[k] for k in columns]].copy()
        relabeled += int(sum(k != column for k, column in enumerate(columns)))
        for k, atom in enumerate(hydrogens):
            p_star[atom] = placed[k]
    p_star = superimpose(r_star, p_star)

    report = {'applied': True, 'hydrogen': hydrogen, 'donor': donor, 'acceptor': acceptor, 'pivot': pivot,
              'rotation_deg': round(math.degrees(best_angle)),
              'h_to_attack_before': round(score(reactant), 2), 'h_to_attack_after': round(best_score, 2),
              'rmsd_before': round(rms_distance(reactant, product), 2),
              'rmsd_after': round(rms_distance(r_star, p_star), 2),
              'spectators_relabeled': relabeled, 'stereo': stereo,
              'min_clearance': round(clearance(symbols, r_star, r_neighbors), 2)}
    return r_star, p_star, report


def with_coords(xyz: dict, coords: np.ndarray) -> dict:
    """
    An xyz dictionary with new coordinates.

    Args:
        xyz (dict): The original.
        coords (np.ndarray): The coordinates.

    Returns:
        dict: The new dictionary.
    """
    return {**xyz, 'coords': tuple(tuple(float(v) for v in row) for row in coords)}


def reactive_endpoints_xyz(rxn, reactant_xyz: dict, product_xyz: dict) -> tuple[dict, dict, dict]:
    """
    :func:`reactive_endpoints` on a reaction's xyz dictionaries, with connectivity from its species graphs.

    Args:
        rxn (ARCReaction): The reaction, with its atom map set.
        reactant_xyz (dict): The reactant geometry.
        product_xyz (dict): The product geometry, ordered by the reaction's atom map.

    Returns:
        tuple[dict, dict, dict]: R*, P* and a report; the inputs unchanged when the construction does not apply.
    """
    reactants, products = rxn.get_reactants_and_products(return_copies=True)
    r_graph, p_graph = build_complex_graph(reactants), build_complex_graph(products)
    atom_map = rxn.atom_map
    symbols = list(reactant_xyz['symbols'])
    if atom_map is None or len(atom_map) != r_graph.n_atoms or symbols != list(r_graph.symbols):
        return reactant_xyz, product_xyz, {'applied': False, 'reason': 'the atom map does not fit the reactants'}
    if list(product_xyz['symbols']) != symbols:
        return reactant_xyz, product_xyz, {'applied': False, 'reason': 'element order differs'}
    r_neighbors = neighbor_sets(r_graph)
    product_neighbors = neighbor_sets(p_graph)
    inverse = {image: index for index, image in enumerate(atom_map)}
    p_neighbors = {i: {inverse[n] for n in product_neighbors[atom_map[i]]} for i in range(r_graph.n_atoms)}
    r_star, p_star, report = reactive_endpoints(symbols, np.array(reactant_xyz['coords'], dtype=float),
                                                np.array(product_xyz['coords'], dtype=float),
                                                r_neighbors, p_neighbors, stereocenters(r_graph))
    if not report['applied']:
        return reactant_xyz, product_xyz, report
    return with_coords(reactant_xyz, r_star), with_coords(product_xyz, p_star), report
