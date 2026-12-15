"""
The geometry of one reaction channel: which of the channel's paths a structure realizes, and whether the structure is
on the channel's face.

A channel is a set of paths, each a reaction center (the bonds it breaks and forms, in reactant indices), that a
symmetry of the reactants carries into one another (:mod:`arc.mapping.cluster`). A channel that
:func:`arc.mapping.cluster.split_stereochemical_channels` separated from a sibling also has a label: its
transition-state graph with the configuration of every four-coordinate atom. A structure belongs to such a channel
when the label read from its own geometry (:func:`arc.mapping.cluster.saddle_point_label`) is the channel's. Labels do
not change when equivalent atoms are renumbered or the whole structure is reflected, so a structure in which an
equivalent hydrogen migrates, or which is the mirror image of the channel's transition state, is recognized as the
channel's.
"""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from arc.common import get_atom_radius, get_logger
from arc.exceptions import InputError
from arc.mapping.cluster import (ComplexGraph,
                                 MapCluster,
                                 StereoComplex,
                                 build_complex_graph,
                                 center_orbit,
                                 changed_bonds,
                                 core_automorphisms,
                                 refine_colors,
                                 saddle_point_label,
                                 stereo_complex,
                                 transition_state_labels,
                                 )
from arc.species.vectors import get_normal

logger = get_logger()

CHANNEL_KEYS = ('index', 'n_channels', 'degeneracy', 'stereo_split', 'label', 'atom_map')
BONDING_SCALE = 1.5
CONNECTIVITY_SCALE = 1.3
GENERIC_COVALENT_RADIUS = 0.8


@dataclass
class ChannelPaths:
    """
    The paths of one reaction channel.

    Attributes:
        graph (ComplexGraph): The reactant complex.
        siblings (list[frozenset]): The paths of this channel and of every channel the molecular graph does not tell
                                    apart from it, as changed-bond sets in reactant indices.
        centers (list[frozenset]): The paths among ``siblings`` that can carry this channel's label; all of them for a
                                   channel without a label.
        label (str | None): The channel's label, or ``None`` for a channel that was not separated from a sibling or
                            whose reactants could not be labeled.
        reference (StereoComplex | None): The reactant complex the label is read against, when there is a label.
    """
    graph: ComplexGraph
    siblings: list[frozenset]
    centers: list[frozenset]
    label: str | None = None
    reference: StereoComplex | None = None


def channel_record(cluster: MapCluster, index: int, n_channels: int) -> dict:
    """
    The record of a channel that the Scheduler sets on the reaction searched for it, and saves in the restart file.

    Args:
        cluster (MapCluster): The channel.
        index (int): Its position among the reaction's channels.
        n_channels (int): The number of channels of the reaction.

    Returns:
        dict: ``index``, ``n_channels``, ``degeneracy`` (an integer, or a float for a channel separated by the face of
              a receiving atom of a chiral reactant), ``stereo_split``, ``label`` (the channel's label, or ``None`` for
              a channel not separated from a sibling) and ``atom_map`` (the representative map).
    """
    degeneracy = Fraction(cluster.degeneracy)
    stereo = cluster.key[-1] if cluster.stereo_split and cluster.key else None
    return {'index': index,
            'n_channels': n_channels,
            'degeneracy': int(degeneracy) if degeneracy.denominator == 1 else float(degeneracy),
            'stereo_split': bool(cluster.stereo_split),
            'label': stereo[1] if isinstance(stereo, tuple) and stereo[0] == 'stereo' else None,
            'atom_map': list(cluster.representative),
            }


def check_channel_record(record: dict) -> dict:
    """
    Check that a channel record read from an input or restart file has the keys and types of :func:`channel_record`.

    Args:
        record (dict): The record.

    Raises:
        InputError: If a key is missing or extra, or a value has the wrong type.

    Returns:
        dict: The record.
    """
    if not isinstance(record, dict) or set(record) != set(CHANNEL_KEYS):
        raise InputError(f'A reaction channel record must have exactly the keys {list(CHANNEL_KEYS)}, got {record}.')
    if not isinstance(record['index'], int) or not isinstance(record['n_channels'], int) \
            or not 0 <= record['index'] < record['n_channels'] \
            or not isinstance(record['degeneracy'], (int, float)) or not isinstance(record['stereo_split'], bool) \
            or not (record['label'] is None or isinstance(record['label'], str)) \
            or not isinstance(record['atom_map'], list) or not all(isinstance(i, int) for i in record['atom_map']):
        raise InputError(f'A reaction channel record has a value of the wrong type: {record}.')
    return record


def channel_paths(rxn, channel: dict) -> ChannelPaths | None:
    """
    The paths of a reaction channel, from the channel record the Scheduler sets on a reaction.

    Args:
        rxn (ARCReaction): The reaction.
        channel (dict): The record, with ``atom_map`` and, for a channel separated from a sibling, ``label``.

    Returns:
        ChannelPaths | None: The paths, or ``None`` if the channel's atom map does not fit the reactants.
    """
    reactants, products = rxn.get_reactants_and_products(return_copies=True)
    r_graph, p_graph = build_complex_graph(reactants), build_complex_graph(products)
    atom_map = channel.get('atom_map')
    if atom_map is None or len(atom_map) != r_graph.n_atoms:
        return None
    center = changed_bonds(r_graph, p_graph, atom_map)
    automorphisms, _ = core_automorphisms(r_graph)
    orbit = center_orbit(center, r_graph, automorphisms)
    siblings = sorted(orbit, key=sorted) if orbit else [center]
    label = channel.get('label')
    if label is None:
        return ChannelPaths(graph=r_graph, siblings=siblings, centers=siblings)
    reference = stereo_complex(reactants, r_graph)
    if reference is None:
        logger.warning(f'The reactants of {rxn.label} cannot be labeled, so the face of channel '
                       f'{channel.get("index")} is not checked.')
        return ChannelPaths(graph=r_graph, siblings=siblings, centers=siblings)
    centers = [member for member in siblings if label in transition_state_labels(reference, member, r_graph)]
    return ChannelPaths(graph=r_graph, siblings=siblings, centers=centers, label=label, reference=reference)


def bond_signature(center: frozenset) -> tuple:
    """
    The bonds a path breaks and forms, in the form TS-search adapters compare family paths by.

    Args:
        center (frozenset): The path's changed-bond set.

    Returns:
        tuple: ``(breaking, forming)``, each a sorted tuple of sorted index pairs.
    """
    return (tuple(sorted(tuple(sorted((i, j))) for i, j, before, after in center if before and not after)),
            tuple(sorted(tuple(sorted((i, j))) for i, j, before, after in center if after and not before)))


def single_hydrogen_migration(rxn, atom_map: list[int] | None) -> dict | None:
    """
    Identify the migrating hydrogen, its donor and its acceptor, if the atom map describes a single hydrogen
    moving within one molecule.

    Args:
        rxn (ARCReaction): The reaction.
        atom_map (list[int]): An atom map of the reaction.

    Returns:
        dict | None: ``{'hydrogen': int, 'donor': int, 'acceptor': int}`` in reactant indices, or ``None`` if the
                     reaction has more than one reactant or product, or the map changes other bonds.
    """
    if atom_map is None or len(rxn.r_species) != 1 or len(rxn.p_species) != 1:
        return None
    r_graph, p_graph = build_complex_graph(rxn.r_species), build_complex_graph(rxn.p_species)
    if len(atom_map) != r_graph.n_atoms:
        return None
    return center_migration(changed_bonds(r_graph, p_graph, atom_map), r_graph)


def center_migration(center: frozenset, graph: ComplexGraph) -> dict | None:
    """
    The migrating hydrogen, donor and acceptor of a path that moves a single hydrogen.

    Args:
        center (frozenset): The path's changed-bond set.
        graph (ComplexGraph): The reactant complex.

    Returns:
        dict | None: ``{'hydrogen': int, 'donor': int, 'acceptor': int}``, or ``None`` for any other path.
    """
    broken, formed = bond_signature(center)
    if len(broken) != 1 or len(formed) != 1 or len(center) != 2:
        return None
    shared = set(broken[0]) & set(formed[0])
    if len(shared) != 1:
        return None
    hydrogen = shared.pop()
    if graph.symbols[hydrogen] != 'H':
        return None
    return {'hydrogen': hydrogen,
            'donor': (set(broken[0]) - {hydrogen}).pop(),
            'acceptor': (set(formed[0]) - {hydrogen}).pop()}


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
    heavy neighbors are pairwise distinct under color refinement. Centers told apart only beyond color refinement,
    such as pseudoasymmetric ones, are not reported.

    Args:
        graph (ComplexGraph): The graph.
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


def side(neighbors: dict[int, set[int]], start: int, blocked: int) -> set[int]:
    """
    The atoms reachable from one atom without passing through another.

    Args:
        neighbors (dict[int, set[int]]): The connectivity.
        start (int): The atom to start from.
        blocked (int): The atom not to pass through.

    Returns:
        set[int]: The atoms reached, ``start`` included.
    """
    seen, stack = {start}, [start]
    while stack:
        atom = stack.pop()
        for other in neighbors[atom]:
            if other != blocked and other not in seen:
                seen.add(other)
                stack.append(other)
    return seen


def heavy_path(neighbors: dict[int, set[int]], symbols: list[str], start: int, end: int) -> list[int] | None:
    """
    The shortest path between two heavy atoms through heavy atoms.

    Args:
        neighbors (dict[int, set[int]]): The connectivity.
        symbols (list[str]): The element symbols.
        start (int): The first atom.
        end (int): The last atom.

    Returns:
        list[int] | None: The path, both ends included, or ``None`` if the atoms are not connected.
    """
    previous, frontier = {start: None}, [start]
    while frontier and end not in previous:
        following = list()
        for atom in frontier:
            for other in neighbors[atom]:
                if symbols[other] != 'H' and other not in previous:
                    previous[other] = atom
                    following.append(other)
        frontier = following
    if end not in previous:
        return None
    path = [end]
    while previous[path[-1]] is not None:
        path.append(previous[path[-1]])
    return path[::-1]


def covalent_radius(symbol: str) -> float:
    """
    A covalent radius in Angstrom, with a generic value for an element missing from ARC's table.

    Args:
        symbol (str): The element symbol.

    Returns:
        float: The radius.
    """
    radius = get_atom_radius(symbol)
    return radius if radius is not None else GENERIC_COVALENT_RADIUS


def bond_ratio(xyz: dict, i: int, j: int) -> float:
    """
    The distance between two atoms relative to the sum of their covalent radii.

    Args:
        xyz (dict): The structure.
        i (int): One atom.
        j (int): The other atom.

    Returns:
        float: The ratio.
    """
    coords = np.array(xyz['coords'], dtype=float)
    return float(np.linalg.norm(coords[i] - coords[j])
                 / (covalent_radius(xyz['symbols'][i]) + covalent_radius(xyz['symbols'][j])))


def has_reactant_connectivity(paths: ChannelPaths, xyz: dict) -> bool:
    """
    Whether a structure lists its atoms in the reactant order: the same elements, and every reactant bond that no
    path of the channel or its siblings changes within ``CONNECTIVITY_SCALE`` times the sum of the covalent radii.

    Args:
        paths (ChannelPaths): The channel's paths.
        xyz (dict): The structure.

    Returns:
        bool: Whether the structure follows the reactant order.
    """
    if tuple(xyz['symbols']) != tuple(paths.graph.symbols):
        return False
    changed = {frozenset((i, j)) for member in paths.siblings for i, j, _, _ in member}
    return all(bond_ratio(xyz, *tuple(pair)) <= CONNECTIVITY_SCALE
               for pair in paths.graph.bonds if frozenset(pair) not in changed)


def realized_path(paths: ChannelPaths, xyz: dict) -> tuple[frozenset, float]:
    """
    The path of the channel or its siblings that a structure realizes: the one whose longest changed bond is the
    shortest relative to the covalent radii.

    Args:
        paths (ChannelPaths): The channel's paths.
        xyz (dict): The structure, in reactant atom order.

    Returns:
        tuple[frozenset, float]: The path, and the ratio of its longest changed bond.
    """
    scored = [(max(bond_ratio(xyz, i, j) for i, j, _, _ in member), sorted(member), member)
              for member in paths.siblings]
    ratio, _, member = min(scored)
    return member, ratio


def describe_path(center: frozenset) -> str:
    """
    A path's broken and formed bonds, for messages.

    Args:
        center (frozenset): The path's changed-bond set.

    Returns:
        str: The description.
    """
    broken, formed = bond_signature(center)
    return f'breaking {list(broken)} and forming {list(formed)}'


def structure_on_channel(paths: ChannelPaths, xyz: dict) -> tuple[bool | None, frozenset, str]:
    """
    Whether a structure realizes a path of the channel, on the channel's face.

    Args:
        paths (ChannelPaths): The channel's paths.
        xyz (dict): The structure, in reactant atom order.

    Returns:
        tuple[bool | None, frozenset, str]: ``True`` or ``False``, or ``None`` when the channel has no label and the
                                            face is not tested; the realized path; and the reason.
    """
    center, _ = realized_path(paths, xyz)
    if paths.label is None:
        return None, center, f'the path {describe_path(center)}'
    label = saddle_point_label(paths.reference, center, np.array(xyz['coords'], dtype=float))
    if label != paths.label:
        return False, center, f'the path {describe_path(center)} on the face of another channel'
    return True, center, f'the path {describe_path(center)} on the channel\'s face'


def check_saddle_point_channel(rxn,
                               xyz: dict,
                               imaginary_mode: np.ndarray | None = None,
                               ) -> tuple[bool | None, str]:
    """
    Check that a saddle point belongs to the channel set on its reaction.

    Three tests, in order: some path of the channel or its siblings has every changed bond within ``BONDING_SCALE``
    times the sum of the covalent radii; an atom of that path moves the most in the imaginary mode; and, for a channel
    with a label, the saddle point's label is the channel's.

    Args:
        rxn (ARCReaction): The reaction, with ``channel`` set.
        xyz (dict): The saddle point.
        imaginary_mode (np.ndarray, optional): The displacements of the imaginary mode, one row per atom, in the frame
                                               of ``xyz``.

    Returns:
        tuple[bool | None, str]: Whether the saddle point belongs to the channel, or ``None`` when it cannot be
                                 checked, and the reason.
    """
    paths = channel_paths(rxn, rxn.channel)
    if paths is None:
        return None, 'the channel\'s atom map does not fit the reactants, so the saddle point was not checked'
    if not has_reactant_connectivity(paths, xyz):
        return None, 'the saddle point does not list its atoms in the reactant order, so it was not checked'
    center, ratio = realized_path(paths, xyz)
    if ratio > BONDING_SCALE:
        return False, (f'no path of the channel has its changed bonds at bonding distance; the closest, '
                       f'{describe_path(center)}, has one at {ratio:.2f} times the covalent radii')
    if imaginary_mode is not None:
        amplitudes = np.linalg.norm(np.asarray(imaginary_mode, dtype=float), axis=1)
        atoms = {index for i, j, _, _ in center for index in (i, j)}
        if len(amplitudes) == len(xyz['symbols']) and int(np.argmax(amplitudes)) not in atoms:
            return False, (f'atom {int(np.argmax(amplitudes))} moves the most in the imaginary mode, but it is not '
                           f'in the path {describe_path(center)}')
    on_channel, _, reason = structure_on_channel(paths, xyz)
    if on_channel is False:
        return False, f'it realizes {reason}'
    return True, f'it realizes {reason}'


def reflect_substituents(graph: ComplexGraph, xyz: dict, atom: int, partner: int, hydrogen: int,
                         ring_side: bool = False) -> dict | None:
    """
    Invert one end of a single hydrogen migration by a reflection that leaves the rest of the cyclic transition
    state in place.

    ``atom`` is the donor or the acceptor and ``partner`` the other end. With ``ring_side`` ``False`` the atom's
    substituents outside the ring, each with everything beyond it, are reflected through the plane of the atom, its
    ring neighbor and the hydrogen. With ``ring_side`` ``True`` everything else is reflected instead, through the plane
    of the atom and its two outside substituents.

    Args:
        graph (ComplexGraph): The reactant complex.
        xyz (dict): The structure, in reactant atom order.
        atom (int): The atom to invert.
        partner (int): The other end of the migration.
        hydrogen (int): The migrating hydrogen.
        ring_side (bool, optional): Whether to reflect the ring side.

    Returns:
        dict | None: The reflected structure, or ``None`` when the atom's outside substituents are in a ring with the
                     rest of the molecule, or, for ``ring_side``, when the atom does not have exactly two of them.
    """
    neighbors = neighbor_sets(graph)
    path = heavy_path({i: others - {hydrogen} for i, others in neighbors.items()}, graph.symbols, atom, partner)
    if path is None or len(path) < 2:
        return None
    ring_neighbor = path[1]
    outside = sorted(neighbors[atom] - {hydrogen, ring_neighbor})
    moving = set()
    for substituent in outside:
        beyond = side(neighbors, substituent, blocked=atom)
        if ring_neighbor in beyond or partner in beyond:
            return None
        moving |= beyond
    coords = np.array(xyz['coords'], dtype=float)
    if ring_side:
        if len(outside) != 2:
            return None
        moving = set(range(graph.n_atoms)) - moving - {atom}
        normal = get_normal(coords[outside[0]] - coords[atom], coords[outside[1]] - coords[atom])
    else:
        normal = get_normal(coords[ring_neighbor] - coords[atom], coords[hydrogen] - coords[atom])
    normal = np.asarray(normal, dtype=float)
    if not np.all(np.isfinite(normal)) or not np.linalg.norm(normal):
        return None
    for index in moving:
        coords[index] -= 2 * np.dot(coords[index] - coords[atom], normal) * normal
    return {**xyz, 'coords': tuple(tuple(float(v) for v in row) for row in coords)}


def repair_face(paths: ChannelPaths, xyz: dict) -> list[dict]:
    """
    Reflections of a single hydrogen migration structure that is on the face of another channel, which put it on
    this channel's face: the donor or the acceptor inverted, by either reflection of :func:`reflect_substituents`.

    Args:
        paths (ChannelPaths): The channel's paths, with a label.
        xyz (dict): The structure, in reactant atom order.

    Returns:
        list[dict]: The repaired structures, most local reflection first; empty if none is on the channel's face.
    """
    _, center, _ = structure_on_channel(paths, xyz)
    migration = center_migration(center, paths.graph)
    if migration is None:
        return list()
    repaired = list()
    for atom, partner in ((migration['donor'], migration['acceptor']), (migration['acceptor'], migration['donor'])):
        for ring_side in (False, True):
            candidate = reflect_substituents(paths.graph, xyz, atom, partner, migration['hydrogen'],
                                             ring_side=ring_side)
            if candidate is not None and structure_on_channel(paths, candidate)[0]:
                repaired.append(candidate)
    return repaired
