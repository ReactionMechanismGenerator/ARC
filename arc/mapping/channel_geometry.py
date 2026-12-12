"""
The geometry of one reaction channel: which atom migrates, and whether a structure keeps the reactant's configuration.

A channel is fixed by an atom map. For a single hydrogen migrating within one molecule the map names the hydrogen, the
atom it leaves (the donor) and the atom it binds (the acceptor). When the donor carries two hydrogens next to a
stereocenter, the two are diastereotopic, the channels that move one or the other are different transition states,
and which one a structure belongs to is a matter of configuration: the donor is a stereocenter at the transition
state, and its handedness relative to the reactant's stereocenters says which face is meant.

The reactant encodes that face; the product does not, since the donor is planar there. A transition-state guess built
partly from the product geometry can therefore come out on the other face. The functions here compare the labeled
handedness of a structure with the reactant's, in a form that does not change when the whole structure is reflected
(a mirror image is the same channel), and repair a guess in which only the donor is inverted.
"""

import numpy as np

from arc.common import get_atom_radius
from arc.mapping.cluster import ComplexGraph, build_complex_graph, changed_bonds, refine_colors

# A center whose normalized signed volume is below this is treated as planar: its handedness is undetermined.
PLANARITY_TOLERANCE = 0.1


def single_hydrogen_migration(rxn, atom_map: list[int]) -> dict | None:
    """
    Identify the migrating hydrogen, its donor and its acceptor, if the atom map describes a single hydrogen
    moving within one molecule.

    Args:
        rxn (ARCReaction): The reaction, with one reactant and one product species.
        atom_map (list[int]): The channel's atom map.

    Returns:
        dict | None: ``{'hydrogen': int, 'donor': int, 'acceptor': int}`` in reactant indices, or ``None`` if the
                     channel is anything else (more or other bonds change, or the moving atom is not a hydrogen).
    """
    if atom_map is None or len(rxn.r_species) != 1 or len(rxn.p_species) != 1:
        return None
    r_graph, p_graph = build_complex_graph(rxn.r_species), build_complex_graph(rxn.p_species)
    if len(atom_map) != r_graph.n_atoms:
        return None
    changes = changed_bonds(r_graph, p_graph, atom_map)
    broken = [(i, j) for i, j, before, after in changes if after == 0]
    formed = [(i, j) for i, j, before, after in changes if before == 0]
    if len(broken) != 1 or len(formed) != 1:
        return None
    shared = set(broken[0]) & set(formed[0])
    if len(shared) != 1:
        return None
    hydrogen = shared.pop()
    if r_graph.symbols[hydrogen] != 'H':
        return None
    return {'hydrogen': hydrogen,
            'donor': (set(broken[0]) - {hydrogen}).pop(),
            'acceptor': (set(formed[0]) - {hydrogen}).pop()}


def channel_bond_signature(rxn, atom_map: list[int] | None) -> tuple | None:
    """
    The bonds a channel breaks and forms, in reactant indices, in the form TS-search adapters compare family paths by.

    Args:
        rxn (ARCReaction): The reaction.
        atom_map (list[int]): The channel's atom map.

    Returns:
        tuple | None: ``(breaking, forming)``, each a sorted tuple of sorted index pairs; ``None`` without a map.
    """
    if atom_map is None:
        return None
    r_graph, p_graph = build_complex_graph(rxn.r_species), build_complex_graph(rxn.p_species)
    if len(atom_map) != r_graph.n_atoms:
        return None
    changes = changed_bonds(r_graph, p_graph, atom_map)
    return (tuple(sorted((i, j) for i, j, before, after in changes if after == 0)),
            tuple(sorted((i, j) for i, j, before, after in changes if before == 0)))


def neighbor_sets(graph: ComplexGraph) -> dict[int, set[int]]:
    """
    Every atom's bonded neighbors, hydrogens included.

    Args:
        graph (ComplexGraph): The graph.

    Returns:
        dict[int, set[int]]: The neighbors of each atom.
    """
    neighbors = {i: set() for i in range(graph.n_atoms)}
    for pair in graph.bonds:
        i, j = tuple(pair)
        neighbors[i].add(j)
        neighbors[j].add(i)
    return neighbors


def stereocenters(graph: ComplexGraph, exclude: set[int] | None = None) -> list[int]:
    """
    The tetrahedral stereocenters of a graph: heavy atoms with four neighbors, at most one of them a hydrogen, whose
    heavy neighbors are pairwise distinct under color refinement.

    Color refinement can only merge atoms that are not equivalent, never split equivalent ones, so a center it calls
    stereogenic is one; a few true stereocenters (those told apart only beyond refinement) are missed, which leaves
    them unchecked rather than checked wrongly.

    Args:
        graph (ComplexGraph): The reactant graph.
        exclude (set[int], optional): Atoms not to report.

    Returns:
        list[int]: The stereocenters, sorted.
    """
    exclude = exclude or set()
    colors = refine_colors(graph)
    neighbors = neighbor_sets(graph)
    centers = list()
    for atom in graph.core:
        if atom in exclude or graph.symbols[atom] == 'H' or len(neighbors[atom]) != 4:
            continue
        hydrogens = [n for n in neighbors[atom] if graph.symbols[n] == 'H']
        heavy_colors = [colors.get(n) for n in neighbors[atom] if graph.symbols[n] != 'H']
        if len(hydrogens) > 1 or None in heavy_colors or len(set(heavy_colors)) != len(heavy_colors):
            continue
        centers.append(atom)
    return sorted(centers)


def normalized_signed_volume(coords: np.ndarray, center: int, neighbors: list[int]) -> float:
    """
    The handedness of a center from three of its neighbors in a fixed order, normalized by the bond lengths so that
    it lies in [-1, 1] and is near zero for a planar center.

    Args:
        coords (np.ndarray): The coordinates.
        center (int): The center.
        neighbors (list[int]): Three neighbors, in the order that defines the sign.

    Returns:
        float: The normalized signed volume.
    """
    a, b, c = (coords[n] - coords[center] for n in neighbors[:3])
    norm = np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(c)
    return float(np.dot(a, np.cross(b, c)) / norm) if norm else 0.0


def _relative_sign(r_coords: np.ndarray, coords: np.ndarray, center: int, neighbors: list[int]) -> int:
    """+1 if the center has the reactant's handedness, -1 if inverted, 0 if either is planar."""
    v_r = normalized_signed_volume(r_coords, center, neighbors)
    v_x = normalized_signed_volume(coords, center, neighbors)
    if abs(v_r) < PLANARITY_TOLERANCE or abs(v_x) < PLANARITY_TOLERANCE:
        return 0
    return int(np.sign(v_r) * np.sign(v_x))


def compare_configuration(rxn, migration: dict | None, xyz: dict) -> dict:
    """
    Compare a structure's configuration with the reactant's, for a single hydrogen migration.

    The reactant's stereocenters other than the donor and the acceptor (the spectators) and the donor, taken with its
    three neighbors other than the migrating hydrogen, are each compared with the reactant: +1 for the same labeled
    handedness, -1 for inverted. A structure with all of them +1, or all -1 (its mirror image), is on the reactant's
    face. Without a spectator stereocenter the donor's two faces are mirror images of each other, and nothing is
    compared.

    Args:
        rxn (ARCReaction): The reaction, with the reactant geometry set.
        migration (dict): The migration, as :func:`single_hydrogen_migration` gives it; ``None`` for a channel
                          that is not a single hydrogen migration.
        xyz (dict): The structure, in reactant atom order.

    Returns:
        dict: ``status`` is one of
              ``'not_applicable'`` (not a single hydrogen migration, or no tetrahedral donor),
              ``'no_spectator'`` (no spectator stereocenter, so both faces are mirror images),
              ``'consistent'`` (the reactant's face, or its mirror image),
              ``'donor_inverted'`` (the spectators agree with each other and the donor does not: the other face),
              ``'spectator_inverted'`` (the spectators disagree with each other, which no reflection repairs), or
              ``'undetermined'`` (the donor or every spectator is planar).
              ``migration``, ``spectators`` (center to relative sign) and ``donor`` (relative sign) are also given.
    """
    report = {'status': 'not_applicable', 'migration': migration, 'spectators': dict(), 'donor': None}
    if migration is None:
        return report
    graph = build_complex_graph(rxn.r_species)
    neighbors = neighbor_sets(graph)
    donor, hydrogen = migration['donor'], migration['hydrogen']
    if len(neighbors[donor]) != 4:
        return report
    spectators = stereocenters(graph, exclude={donor, migration['acceptor']})
    if not spectators:
        report['status'] = 'no_spectator'
        return report
    r_coords = np.array(rxn.r_species[0].get_xyz()['coords'], dtype=float)
    coords = np.array(xyz['coords'], dtype=float)
    report['spectators'] = {c: _relative_sign(r_coords, coords, c, sorted(neighbors[c])) for c in spectators}
    report['donor'] = _relative_sign(r_coords, coords, donor, sorted(neighbors[donor] - {hydrogen}))
    signs = {s for s in report['spectators'].values() if s}
    if len(signs) > 1:
        report['status'] = 'spectator_inverted'
    elif not signs or not report['donor']:
        report['status'] = 'undetermined'
    elif report['donor'] in signs:
        report['status'] = 'consistent'
    else:
        report['status'] = 'donor_inverted'
    return report


def _side(neighbors: dict[int, set[int]], start: int, blocked: int) -> set[int]:
    """Atoms reachable from ``start`` without passing through ``blocked``."""
    seen, stack = {start}, [start]
    while stack:
        atom = stack.pop()
        for other in neighbors[atom]:
            if other != blocked and other not in seen:
                seen.add(other)
                stack.append(other)
    return seen


def _ring_neighbor(neighbors: dict[int, set[int]], symbols: list[str], donor: int, acceptor: int,
                   hydrogen: int) -> int | None:
    """The donor's neighbor on the shortest heavy-atom path to the acceptor (the acceptor itself for a 1,2 shift)."""
    previous, frontier = {donor: None}, [donor]
    while frontier and acceptor not in previous:
        following = list()
        for atom in frontier:
            for other in neighbors[atom]:
                if other != hydrogen and symbols[other] != 'H' and other not in previous:
                    previous[other] = atom
                    following.append(other)
        frontier = following
    if acceptor not in previous:
        return None
    atom = acceptor
    while previous[atom] != donor:
        atom = previous[atom]
    return atom


def reflect_donor_substituents(rxn, migration: dict | None, xyz: dict) -> dict | None:
    """
    Invert the donor of a single hydrogen migration by reflecting its substituents outside the cyclic transition
    state through the plane of the donor, its ring neighbor and the migrating hydrogen.

    The donor's other two substituents, each with everything beyond it, move to the mirror positions; the ring of
    the transition state and the rest of the molecule stay where they are. This turns a guess on the wrong face into
    one on the requested face, as for 2-methylbutyl, whose spectator stereocenter C1 is the donor's ring neighbor.
    When a spectator stereocenter lies among the reflected substituents (4-fluoropentyl's CHF carbon is one of the
    donor's), the reflection would invert it too, so the ring side is reflected instead, through the plane of the
    donor and its two outside substituents; with spectators on both sides no reflection inverts the donor alone.

    Args:
        rxn (ARCReaction): The reaction.
        migration (dict): The migration, as :func:`single_hydrogen_migration` gives it.
        xyz (dict): The guess, in reactant atom order.

    Returns:
        dict | None: The repaired guess, or ``None`` if the reflection does not apply (not a single hydrogen
                     migration, a substituent of the donor is in a ring with the rest of the molecule, or spectator
                     stereocenters lie on both sides of the donor).
    """
    if migration is None:
        return None
    graph = build_complex_graph(rxn.r_species)
    neighbors = neighbor_sets(graph)
    donor, acceptor, hydrogen = migration['donor'], migration['acceptor'], migration['hydrogen']
    pivot = _ring_neighbor(neighbors, graph.symbols, donor, acceptor, hydrogen)
    if pivot is None:
        return None
    outside = sorted(neighbors[donor] - {hydrogen, pivot})
    moving = set()
    for substituent in outside:
        side = _side(neighbors, substituent, blocked=donor)
        if pivot in side or acceptor in side:
            return None
        moving |= side
    coords = np.array(xyz['coords'], dtype=float)
    spectators = set(stereocenters(graph, exclude={donor, acceptor}))
    if spectators & moving:
        # Reflecting the substituents would invert a spectator stereocenter among them along with the donor, so
        # reflect the other side instead: the ring and everything beyond it, through the plane of the donor and its
        # two substituents outside the ring.
        ring_side = set(range(graph.n_atoms)) - moving - {donor}
        if len(outside) != 2 or spectators & ring_side:
            return None
        moving = ring_side
        normal = np.cross(coords[outside[0]] - coords[donor], coords[outside[1]] - coords[donor])
    else:
        normal = np.cross(coords[pivot] - coords[donor], coords[hydrogen] - coords[donor])
    if not np.linalg.norm(normal):
        return None
    normal /= np.linalg.norm(normal)
    for atom in moving:
        coords[atom] -= 2 * np.dot(coords[atom] - coords[donor], normal) * normal
    return {**xyz, 'coords': tuple(tuple(float(v) for v in row) for row in coords)}


def _covalent_radius(symbol: str) -> float:
    """A covalent radius in Angstrom, with a generic value for an element missing from ARC's table."""
    radius = get_atom_radius(symbol)
    return radius if radius is not None else 0.8


def bridging_hydrogens(xyz: dict, donor: int, acceptor: int, scale: float = 1.5) -> list[int]:
    """
    The hydrogens that bridge two atoms: their two nearest non-hydrogen atoms are the donor and the acceptor, each
    within ``scale`` times the sum of the covalent radii.

    Args:
        xyz (dict): The structure.
        donor (int): The donor atom.
        acceptor (int): The acceptor atom.
        scale (float, optional): The bridging distance relative to a single bond.

    Returns:
        list[int]: The bridging hydrogens, the most tightly bridging first.
    """
    symbols, coords = xyz['symbols'], np.array(xyz['coords'], dtype=float)
    heavy = [i for i, s in enumerate(symbols) if s != 'H']
    found = list()
    for h, symbol in enumerate(symbols):
        if symbol != 'H':
            continue
        distances = sorted((float(np.linalg.norm(coords[h] - coords[i])), i) for i in heavy)
        if len(distances) < 2 or {distances[0][1], distances[1][1]} != {donor, acceptor}:
            continue
        if all(d < scale * (_covalent_radius('H') + _covalent_radius(symbols[i])) for d, i in distances[:2]):
            found.append((distances[0][0] + distances[1][0], h))
    return [h for _, h in sorted(found)]


def check_saddle_point_channel(rxn,
                               migration: dict | None,
                               xyz: dict,
                               imaginary_mode: np.ndarray | None = None,
                               stereo_split: bool = False,
                               ) -> tuple[bool | None, str]:
    """
    Check that a saddle point belongs to the channel it was searched for, for a single hydrogen migration.

    Three tests, in order: a hydrogen of the donor bridges the donor and the acceptor; that hydrogen moves the most
    in the imaginary mode; and the structure is on the channel's face. For a channel separated from its sibling
    because the donor's hydrogens are diastereotopic, a saddle point in which the donor's other hydrogen bridges is
    accepted when it is the mirror image of the requested face (the two hydrogens' labels exchanged), and rejected
    when it is the sibling's face. Without a spectator stereocenter in the reactant the faces are mirror images of
    each other and are not told apart.

    Args:
        rxn (ARCReaction): The reaction, with the reactant geometry set.
        migration (dict): The channel's migration, as :func:`single_hydrogen_migration` gives it.
        xyz (dict): The saddle point, in reactant atom order.
        imaginary_mode (np.ndarray, optional): The displacements of the imaginary mode, one row per atom, in the
                                               frame of ``xyz``.
        stereo_split (bool, optional): Whether the channel was separated from a sibling with the donor's other
                                       hydrogen migrating.

    Returns:
        tuple[bool | None, str]: Whether the saddle point belongs to the channel (``None`` if the check does not
                                 apply), and the reason.
    """
    if migration is None:
        return None, 'the channel is not a single hydrogen migration, so it was not checked'
    donor, acceptor, hydrogen = migration['donor'], migration['acceptor'], migration['hydrogen']
    if len(xyz['symbols']) != sum(len(spc.mol.atoms) for spc in rxn.r_species):
        return None, 'the saddle point does not have the reactant atoms, so it was not checked'
    bridging = bridging_hydrogens(xyz, donor, acceptor)
    if not bridging:
        return False, f'no hydrogen bridges the donor {donor} and the acceptor {acceptor}'
    bridge = bridging[0]
    if imaginary_mode is not None:
        amplitudes = np.linalg.norm(np.asarray(imaginary_mode, dtype=float), axis=1)
        if len(amplitudes) == len(xyz['symbols']) and int(np.argmax(amplitudes)) != bridge:
            return False, (f'atom {int(np.argmax(amplitudes))} moves the most in the imaginary mode, '
                           f'not the bridging hydrogen {bridge}')
    if bridge == hydrogen:
        status = compare_configuration(rxn, migration, xyz)['status']
        if status in ('donor_inverted', 'spectator_inverted'):
            return False, f'hydrogen {hydrogen} bridges, but the configuration is {status.replace("_", " ")}'
        return True, f'hydrogen {hydrogen} bridges, configuration {status.replace("_", " ")}'
    if bridge not in neighbor_sets(build_complex_graph(rxn.r_species))[donor]:
        return False, f'hydrogen {bridge} bridges, but it is not bonded to the donor {donor} in the reactant'
    if not stereo_split:
        return True, f'hydrogen {bridge}, equivalent to {hydrogen}, bridges'
    status = compare_configuration(rxn, {**migration, 'hydrogen': bridge}, xyz)['status']
    if status == 'donor_inverted':
        return True, (f'hydrogen {bridge} bridges on the mirror image of the requested face, which is '
                      f'the requested face with the labels of {hydrogen} and {bridge} exchanged')
    if status in ('no_spectator', 'undetermined', 'not_applicable'):
        return True, f'hydrogen {bridge} bridges, and the faces cannot be told apart ({status.replace("_", " ")})'
    return False, f'hydrogen {bridge} bridges on its own face: this is the sibling channel, not the requested one'
