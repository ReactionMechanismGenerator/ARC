"""
An adapter for TS guesses from a nudged elastic band (NEB) run with ASE on an ASE calculator, typically an MLIP.

ASE's NEB, DyNEB or AutoNEB (``ase.mep``) relaxes a band between the reactant and product wells on the calculator of
the reaction's TS-guess level (or of ``ase_neb_settings['level']``), and the highest image becomes a TS guess that ARC
then optimizes and verifies like any other. The band runs in ``ase_script.py`` (job type 'neb'), submitted as an
ASE job, in the level's environment and queue, or on its persistent worker.

``ase_neb_settings`` in settings.py: ``level`` runs the band when the TS-guess level is not an ASE level (``None``
skips the adapter then), and ``keyword`` holds the band settings of ``run_band()`` in ase_script.py: ``neb_method``
('autoneb', 'neb' or 'dyneb'), ``neb_images`` (interior images; for AutoNEB, the most it adds), ``neb_fmax`` (eV/A,
with the climbing image), ``neb_fmax_pre`` (eV/A, before it), ``neb_steps`` (per stage), and ``neb_bands`` (bands
from different atom maps, each giving a TS guess).

ASE NEB: https://ase-lib.org/ase/neb.html
"""

import os
import warnings
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from arc.common import calc_rmsd, get_element_mass, get_logger, get_single_bond_length, save_yaml_file
from arc.exceptions import DependencyError
from arc.imports import settings
from arc.job.adapters.ase_adapter import ASEAdapter
from arc.job.factory import register_job_adapter
from arc.level import Level
from arc.species import ARCSpecies
from arc.species.converter import sort_xyz_using_indices
from arc.species.vectors import calculate_angle, calculate_distance, get_angle, unit_vector

if TYPE_CHECKING:
    from arc.reaction import ARCReaction

logger = get_logger()

ase_neb_settings = settings.get('ase_neb_settings', dict())

FRAGMENT_SEPARATION = 3.0


def side_species(reaction: 'ARCReaction', well: int) -> list[ARCSpecies]:
    """
    The species of a well, each listed once per molecule.

    Args:
        reaction (ARCReaction): The reaction.
        well (int): 0 for the reactants, 1 for the products.

    Returns:
        list[ARCSpecies]: The species.
    """
    return reaction.get_reactants_and_products(return_copies=False)[well]


def kabsch_transform(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The rotation that best overlays ``mobile`` onto ``target`` after centering (``Rotation.align_vectors``), and the
    two centers: ``(x - mobile_center) @ rotation.T + target_center`` maps ``mobile`` onto ``target``. A single point
    fixes no rotation (identity).

    Args:
        mobile (np.ndarray): N x 3 coordinates.
        target (np.ndarray): N x 3 coordinates of the same atoms, in the same order.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The 3 x 3 rotation matrix, the center of ``mobile`` and the center of
                                                   ``target``.
    """
    mobile_center, target_center = mobile.mean(axis=0), target.mean(axis=0)
    if len(mobile) == 1:
        return np.eye(3), mobile_center, target_center
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        rotation, _ = Rotation.align_vectors(target - target_center, mobile - mobile_center)
    return rotation.as_matrix(), mobile_center, target_center


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    ``mobile`` rigidly rotated and translated onto ``target``.

    Args:
        mobile (np.ndarray): N x 3 coordinates.
        target (np.ndarray): N x 3 coordinates of the same atoms, in the same order.

    Returns:
        np.ndarray: The moved coordinates.
    """
    return align_on(mobile, target, list(range(len(mobile))))


def align_on(mobile: np.ndarray, target: np.ndarray, atoms: list[int]) -> np.ndarray:
    """
    All of ``mobile`` moved rigidly, so that its ``atoms`` best overlay the same atoms of ``target``.

    Args:
        mobile (np.ndarray): N x 3 coordinates.
        target (np.ndarray): N x 3 coordinates of the same atoms, in the same order.
        atoms (list[int]): The atoms to overlay.

    Returns:
        np.ndarray: The moved coordinates.
    """
    rotation, mobile_center, target_center = kabsch_transform(mobile[atoms], target[atoms])
    return (mobile - mobile_center) @ rotation.T + target_center


def side_fragments(reaction: 'ARCReaction', well: int) -> list[list[int]]:
    """
    The atom indices of each molecule of a well, in the reactants' atom order (the order of both NEB endpoints).
    The reactants' fragments are contiguous ranges, in the order the reactants are listed. Product atom
    ``atom_map[i]`` is reactant atom ``i``.

    Args:
        reaction (ARCReaction): The reaction.
        well (int): 0 for the reactants, 1 for the products.

    Returns:
        list[list[int]]: The atom indices of each molecule.
    """
    bounds, start = list(), 0
    for spc in side_species(reaction, well):
        bounds.append((start, start + spc.number_of_atoms))
        start += spc.number_of_atoms
    if well == 0:
        return [list(range(lo, hi)) for lo, hi in bounds]
    return [[i for i, j in enumerate(reaction.atom_map) if lo <= j < hi] for lo, hi in bounds]


def fit_atoms(fragment: list[int], symbols: tuple, reactive: set[int]) -> list[int]:
    """
    The atoms of ``fragment`` to align it by: at least three (or all of a smaller fragment) of those whose bonds do not
    change (spectators), else of its heavy atoms, else all of it.

    Args:
        fragment (list[int]): The fragment's atom indices.
        symbols (tuple): The element symbols of all atoms.
        reactive (set[int]): The atoms whose bonds change.

    Returns:
        list[int]: The atoms to align the fragment by.
    """
    for atoms in ([i for i in fragment if i not in reactive], [i for i in fragment if symbols[i] != 'H']):
        if len(atoms) >= min(3, len(fragment)):
            return atoms
    return list(fragment)


def place_fragments(joined: np.ndarray, separated: np.ndarray, fragments: list[list[int]], symbols: tuple,
                    reactive: set[int] | None = None, min_distance: float = FRAGMENT_SEPARATION) -> np.ndarray:
    """
    A bimolecular endpoint built around the unimolecular one: each fragment's own geometry (from ``separated``) is
    aligned onto its atoms in ``joined`` (by the atoms :func:`fit_atoms` picks), and the fragments are then moved
    apart along the lines from their common center of mass to their own, in steps of 0.05 A split between them by
    their masses (a fragment of mass m_k of M in all moves 1 - m_k / M of each step), until no two atoms of different
    fragments are closer than ``min_distance``.

    Args:
        joined (np.ndarray): The unimolecular endpoint's N x 3 coordinates.
        separated (np.ndarray): N x 3 coordinates with each fragment at its own geometry.
        fragments (list[list[int]]): The atom indices of each fragment.
        symbols (tuple): The element symbols.
        reactive (set[int], optional): The atoms whose bonds change.
        min_distance (float, optional): The closest distance, in A, between atoms of different fragments.

    Returns:
        np.ndarray: The bimolecular endpoint's N x 3 coordinates.
    """
    coords = np.array(separated, dtype=float)
    for fragment in fragments:
        anchors = fit_atoms(fragment, symbols, reactive or set())
        local = [fragment.index(i) for i in anchors]
        coords[fragment] = align_on(coords[fragment], joined[fragment], local)
    masses = np.array([get_element_mass(symbol)[0] for symbol in symbols])
    fragment_masses = np.array([masses[fragment].sum() for fragment in fragments])
    centers = np.array([np.average(coords[fragment], axis=0, weights=masses[fragment]) for fragment in fragments])
    center = np.average(centers, axis=0, weights=fragment_masses)
    directions = list()
    for fragment_center in centers:
        d = fragment_center - center
        directions.append(np.array(unit_vector(d)) if np.linalg.norm(d) > 1e-8 else np.array([1.0, 0.0, 0.0]))
    steps = [0.05 * (1.0 - m / fragment_masses.sum()) * d for m, d in zip(fragment_masses, directions)]

    def closest():
        """The shortest distance between atoms of different fragments."""
        return min(np.min(np.linalg.norm(coords[a][:, None, :] - coords[b][None, :, :], axis=2))
                   for i, a in enumerate(fragments) for b in fragments[i + 1:])

    for _ in range(1000):
        if closest() >= min_distance:
            break
        for fragment, step in zip(fragments, steps):
            coords[fragment] += step
    return coords


def fold_is_sound(xyz: dict,
                  folded: dict,
                  species: ARCSpecies,
                  forming: list[tuple[int, int]] | None = None,
                  ) -> bool:
    """
    Whether a folded geometry is still the same molecule at sensible distances: every bond of ``species`` keeps its
    length to 0.05 A and every bond angle to 2 degrees, and no two atoms it does not bond, at least three bonds apart,
    are closer than 1.6 A (either is H) or 2.2 A (two heavy atoms), except the atoms of a bond the fold forms, which
    it brings together.

    Args:
        xyz (dict): The geometry before the fold.
        folded (dict): The folded geometry.
        species (ARCSpecies): The species, whose bonds are kept.
        forming (list[tuple[int, int]], optional): The bonds the fold forms.

    Returns:
        bool: Whether the folded geometry is sound.
    """
    before = np.asarray(xyz['coords'], dtype=float).tolist()
    after = np.asarray(folded['coords'], dtype=float).tolist()
    symbols = xyz['symbols']
    exempt = {frozenset(bond) for bond in forming or list()}
    adjacency = {i: {species.mol.atoms.index(n) for n in atom.edges} for i, atom in enumerate(species.mol.atoms)}
    for i, neighbors in adjacency.items():
        for j in neighbors:
            if abs(calculate_distance(after, [i, j]) - calculate_distance(before, [i, j])) > 0.05:
                return False
        for j in neighbors:
            for k in neighbors:
                if j < k and abs(calculate_angle(before, [j, i, k]) - calculate_angle(after, [j, i, k])) > 2.0:
                    return False
    for i in range(len(symbols)):
        near = set(adjacency[i]) | {k for j in adjacency[i] for k in adjacency[j]}
        for j in range(i + 1, len(symbols)):
            if j not in near and frozenset((i, j)) not in exempt \
                    and calculate_distance(after, [i, j]) < (1.6 if 'H' in (symbols[i], symbols[j]) else 2.2):
                return False
    return True


def near_attack(xyz: dict, species: ARCSpecies, forming: list[tuple[int, int]]) -> dict:
    """
    ``xyz`` of a one-molecule well folded into its near-attack conformation for the bonds it forms (the ring-like
    shape of a cyclic TS, by the linear adapter's ``get_near_attack_xyz()``), or unchanged if there is nothing to
    fold, the fold fails, or the folded geometry is not sound (see :func:`fold_is_sound`).

    Args:
        xyz (dict): The well's geometry.
        species (ARCSpecies): The well's species.
        forming (list[tuple[int, int]]): The bonds the reaction forms.

    Returns:
        dict: The folded or the unchanged geometry.
    """
    if not forming or species.mol is None:
        return xyz
    from arc.job.adapters.ts.linear_utils.isomerization import get_near_attack_xyz
    try:
        folded = get_near_attack_xyz(xyz=xyz, mol=species.mol, bonds=forming)
    except Exception as e:
        logger.debug(f'No near-attack conformation for {species.label}: {e}')
        return xyz
    return folded if fold_is_sound(xyz, folded, species, forming) else xyz


def h_transfers(reaction: 'ARCReaction', formed: list[tuple[int, int]], broken: list[tuple[int, int]],
                symbols: tuple) -> list[tuple[int, int]] | None:
    """
    The (hydrogen, acceptor) pairs of a reaction whose only bond changes are hydrogens moving from one atom to another
    (e.g., intra_H_migration).

    Args:
        reaction (ARCReaction): The reaction.
        formed (list[tuple[int, int]]): The bonds the reaction forms.
        broken (list[tuple[int, int]]): The bonds the reaction breaks.
        symbols (tuple): The element symbols, in the reactants' atom order.

    Returns:
        list[tuple[int, int]] | None: The pairs, or ``None`` for any other reaction.
    """
    pairs = list()
    for bond in formed:
        h = next((i for i in bond if symbols[i] == 'H'), None)
        if h is None or not any(h in b for b in broken):
            return None
        pairs.append((h, bond[0] if bond[1] == h else bond[1]))
    if len(broken) != len(pairs) or not all(any(h in b for h, _ in pairs) for b in broken):
        return None
    return pairs or None


def moved_h_product(r_xyz: dict, transfers: list[tuple[int, int]], neighbors: dict[int, set[int]]) -> dict | None:
    """
    A product endpoint for a hydrogen transfer built from the (folded) reactant: every atom stays where it is in the
    reactant, except that each migrating H moves onto its acceptor, at ARC's single-bond length for the X-H pair
    (``get_single_bond_length()``). The H points from the acceptor toward where it came from, tilted away from the
    acceptor's other neighbors in steps of 0.1 (in units of the unit vector away from them, up to 5) until every
    neighbor-acceptor-H angle is at least 100 degrees.

    Args:
        r_xyz (dict): The reactant endpoint.
        transfers (list[tuple[int, int]]): The (hydrogen, acceptor) pairs (see :func:`h_transfers`).
        neighbors (dict): The reactant's bonded neighbors of each atom.

    Returns:
        dict | None: The product endpoint, or ``None`` if a moved H lands within 1.0 A of another atom.
    """
    coords = np.array(r_xyz['coords'], dtype=float)
    for h, acceptor in transfers:
        toward = np.array(unit_vector(coords[h] - coords[acceptor]))
        others = [n for n in neighbors.get(acceptor, set()) if n != h]
        away = sum(np.array(unit_vector(coords[acceptor] - coords[n])) for n in others) if others else np.zeros(3)
        direction = toward
        if np.linalg.norm(away) > 1e-8:
            away = np.array(unit_vector(away))
            for weight in np.arange(0.0, 5.01, 0.1):
                direction = np.array(unit_vector(toward + weight * away))
                if all(get_angle(direction, coords[n] - coords[acceptor], units='degs') >= 100.0 for n in others):
                    break
        coords[h] = coords[acceptor] + get_single_bond_length(r_xyz['symbols'][acceptor], 'H') * direction
    for h, acceptor in transfers:
        rest = [i for i in range(len(coords)) if i not in (h, acceptor)]
        if np.min(np.linalg.norm(coords[rest] - coords[h], axis=1)) < 1.0:
            return None
    return {'symbols': tuple(r_xyz['symbols']), 'isotopes': tuple(r_xyz['isotopes']),
            'coords': tuple(tuple(float(x) for x in row) for row in coords)}


def neb_endpoints(reaction: 'ARCReaction') -> tuple[dict, dict]:
    """
    The reactant and product endpoints of a NEB for ``reaction``, both in the reactants' atom order.

    One side must be a single molecule; it is folded into its near-attack conformation for the bonds it forms
    (:func:`near_attack`). A one-molecule product is folded the same way in its own atom order, for the bonds it forms
    in the reverse reaction (the broken ones), then put into the reactants' order and aligned onto the reactant by the
    atoms whose bonds do not change. A bimolecular side is built from the one-molecule side with
    :func:`place_fragments`.

    Args:
        reaction (ARCReaction): The reaction.

    Returns:
        tuple[dict, dict]: The reactant and the product endpoints.

    Raises:
        DependencyError: If neither side is a single molecule, or the reaction has no atom map.
    """
    atom_map = reaction.atom_map
    if atom_map is None:
        raise DependencyError(f'ase_neb needs an atom map for reaction {reaction.label}.')
    if not reaction.is_unimolecular():
        raise DependencyError(f'ase_neb builds its endpoints from a one-molecule side, and neither side of '
                              f'{reaction.label} is one molecule.')
    formed, broken = reaction.get_formed_and_broken_bonds()
    reactive = {i for bond in formed + broken for i in bond}
    n_r, n_p = len(side_species(reaction, 0)), len(side_species(reaction, 1))
    r_xyz = reaction.get_reactants_xyz(return_format=dict)
    if n_r == 1:
        r_xyz = near_attack(r_xyz, reaction.r_species[0], formed)
    if n_p == 1:
        product = reaction.p_species[0]
        p_own = near_attack(product.get_xyz(), product, [(atom_map[i], atom_map[j]) for i, j in broken])
        p_xyz = sort_xyz_using_indices(xyz_dict=p_own, indices=atom_map)
    else:
        p_xyz = reaction.get_products_xyz(return_format=dict)
    r, p = np.array(r_xyz['coords'], dtype=float), np.array(p_xyz['coords'], dtype=float)
    symbols = tuple(r_xyz['symbols'])
    if n_r == 1 and n_p == 1:
        p = align_on(p, r, fit_atoms(list(range(len(symbols))), symbols, reactive))
    elif n_r == 1:
        p = place_fragments(joined=r, separated=p, fragments=side_fragments(reaction, 1), symbols=symbols,
                            reactive=reactive)
    else:
        r = place_fragments(joined=p, separated=r, fragments=side_fragments(reaction, 0), symbols=symbols,
                            reactive=reactive)
    as_xyz = lambda coords: {'symbols': symbols, 'isotopes': tuple(r_xyz['isotopes']),
                             'coords': tuple(tuple(float(x) for x in row) for row in coords)}
    return as_xyz(r), as_xyz(p)


def endpoint_structure(reaction: 'ARCReaction', well: int, bonds: list[tuple[int, int]] | None = None) -> dict:
    """
    What ``relax_endpoint()`` in ase_script.py needs of a NEB endpoint, in the reactants' atom order: the ``bonds`` of
    a one-molecule well (given, or the species' own), or the ``fragments`` of a multi-molecule well (each its
    ``atoms``, ``charge`` and ``multiplicity``).

    Args:
        reaction (ARCReaction): The reaction.
        well (int): 0 for the reactants, 1 for the products.
        bonds (list, optional): The bonds of a one-molecule endpoint, in the reactants' atom order.

    Returns:
        dict: ``{'bonds': [...]}`` or ``{'fragments': [...]}``.
    """
    species = side_species(reaction, well)
    if len(species) > 1:
        return {'fragments': [{'atoms': atoms, 'charge': spc.charge, 'multiplicity': spc.multiplicity}
                              for atoms, spc in zip(side_fragments(reaction, well), species)]}
    if bonds is None:
        mol = species[0].mol
        own = {(i, mol.atoms.index(n)) for i, atom in enumerate(mol.atoms) for n in atom.edges if i < mol.atoms.index(n)}
        to_reactant = list(range(len(mol.atoms))) if well == 0 \
            else {j: i for i, j in enumerate(reaction.atom_map)}
        bonds = [(to_reactant[a], to_reactant[b]) for a, b in own]
    return {'bonds': sorted((min(a, b), max(a, b)) for a, b in bonds)}


def rmsd(coords_1, coords_2) -> float:
    """
    The root-mean-square distance between two coordinate arrays, without alignment (see ``calc_rmsd()``).

    Args:
        coords_1: N x 3 coordinates.
        coords_2: N x 3 coordinates of the same atoms, in the same order.

    Returns:
        float: The RMSD in A.
    """
    return float(calc_rmsd(np.asarray(coords_1, dtype=float), np.asarray(coords_2, dtype=float)))


def candidate_endpoints(reaction: 'ARCReaction', n_bands: int = 3, distinct: float = 0.1) -> list[dict]:
    """
    Endpoints for up to ``n_bands`` bands, from different atom maps of ``reaction``.

    Every map ARC can enumerate (:func:`arc.mapping.cluster.enumerate_atom_maps`, plus the reaction's own) is turned
    into endpoints with :func:`neb_endpoints`; for a hydrogen transfer, a second product endpoint is built from the
    reactant with :func:`moved_h_product`. The candidates are ranked by the distance between their two endpoints.
    Candidates whose endpoints are within ``distinct`` A RMSD of a better one are dropped, as is any moved-H candidate
    after the first.

    Args:
        reaction (ARCReaction): The reaction.
        n_bands (int, optional): The most bands.
        distinct (float, optional): The RMSD, in A, within which two candidates' endpoints are the same.

    Returns:
        list[dict]: Entries with 'xyz' (reactant), 'product_xyz', 'atom_map', 'reactant_structure' and
                    'product_structure' (see :func:`endpoint_structure`), 'moved_h' (whether the product endpoint was
                    built by :func:`moved_h_product`) and 'path_rmsd', best first.
    """
    original = reaction.atom_map
    maps = list()
    try:
        from arc.mapping.cluster import enumerate_atom_maps
        maps = [list(m) for m in enumerate_atom_maps(reaction) or list()]
    except Exception as e:
        logger.debug(f'Could not enumerate atom maps for {reaction.label}: {e}')
    if original is not None and list(original) not in maps:
        maps.insert(0, list(original))
    scored = list()
    try:
        for atom_map in maps:
            reaction.atom_map = atom_map
            try:
                r_xyz, p_xyz = neb_endpoints(reaction)
            except Exception as e:
                logger.debug(f'No NEB endpoints for {reaction.label} with atom map {atom_map}: {e}')
                continue
            reactant_structure = endpoint_structure(reaction, 0)
            variants = [(p_xyz, endpoint_structure(reaction, 1), False)]
            if len(side_species(reaction, 0)) == 1 and len(side_species(reaction, 1)) == 1:
                formed, broken = reaction.get_formed_and_broken_bonds()
                transfers = h_transfers(reaction, formed, broken, tuple(r_xyz['symbols']))
                mol = reaction.r_species[0].mol
                neighbors = {i: {mol.atoms.index(n) for n in atom.edges} for i, atom in enumerate(mol.atoms)}
                moved = moved_h_product(r_xyz, transfers, neighbors) if transfers else None
                if moved is not None:
                    removed = {tuple(sorted(bond)) for bond in broken}
                    moved_bonds = [bond for bond in reactant_structure['bonds'] if bond not in removed] \
                        + [tuple(sorted(bond)) for bond in formed]
                    variants.append((moved, endpoint_structure(reaction, 1, bonds=moved_bonds), True))
            for variant, product_structure, moved_h in variants:
                scored.append({'xyz': r_xyz, 'product_xyz': variant, 'atom_map': list(atom_map),
                               'reactant_structure': reactant_structure, 'product_structure': product_structure,
                               'moved_h': moved_h, 'path_rmsd': rmsd(r_xyz['coords'], variant['coords'])})
    finally:
        reaction.atom_map = original
    if not scored:
        raise DependencyError(f'ase_neb could not build NEB endpoints for {reaction.label}.')
    kept = list()
    for candidate in sorted(scored, key=lambda c: c['path_rmsd']):
        if candidate['moved_h'] and any(k['moved_h'] for k in kept):
            continue
        if all(rmsd(candidate['xyz']['coords'], k['xyz']['coords']) > distinct
               or rmsd(candidate['product_xyz']['coords'], k['product_xyz']['coords']) > distinct for k in kept):
            kept.append(candidate)
        if len(kept) >= n_bands:
            break
    return kept


def resolve_level(level: Level | None) -> Level:
    """
    The level the band runs at: ``level`` (the TS-guess level the scheduler passes, or its dict on a restart) if an
    ASE calculator runs it, else ``ase_neb_settings['level']``.

    Args:
        level (Level | dict | None): The TS-guess level.

    Returns:
        Level: The ASE level.

    Raises:
        DependencyError: If neither is an ASE level.
    """
    if level is not None and not isinstance(level, Level):
        level = Level(repr=level)
    if level is not None and level.software == 'ase':
        return level
    fallback = ase_neb_settings.get('level')
    if fallback:
        fallback = fallback if isinstance(fallback, Level) else Level(repr=fallback)
        if fallback.software == 'ase':
            return fallback
    raise DependencyError(f'ase_neb needs an ASE level (e.g., an MLIP) as the TS-guess level or as '
                          f"ase_neb_settings['level']; got {level}.")


class ASENEBAdapter(ASEAdapter):
    """
    A class for TS guesses from an ASE nudged elastic band. Takes the same arguments as :class:`ASEAdapter`, and needs
    ``reactions`` (one reaction). A reaction without a TS species gets a placeholder one, without a geometry and with
    the number of atoms of all its reactant molecules, which the job runs for and which receives its guesses. The
    level's args are merged under those given explicitly.
    """

    def __init__(self,
                 project: str,
                 project_directory: str,
                 job_type: list[str] | str,
                 args: dict | None = None,
                 level: Level | None = None,
                 reactions: list['ARCReaction'] | None = None,
                 species: list[ARCSpecies] | None = None,
                 **kwargs,
                 ):
        """
        Initialize the adapter, giving the reaction a placeholder TS species if it has none.

        Args:
            project (str): The project's name.
            project_directory (str): The path to the local project directory.
            job_type (list[str] | str): The job type, 'tsg'.
            args (dict, optional): Methods (including troubleshooting) to be used in input files.
            level (Level, optional): The level of theory to use.
            reactions (list[ARCReaction]): One reaction.
            species (list[ARCSpecies], optional): Not used; the job runs for the reaction's TS species.
            kwargs: The other arguments of :class:`ASEAdapter`.

        Raises:
            ValueError: If no reaction is given.
            DependencyError: If neither side of the reaction is one molecule, or the level is not an ASE level (see
                     :func:`resolve_level`).
        """
        if not reactions:
            raise ValueError('Cannot run an ASE NEB without an ARCReaction object.')
        level = resolve_level(level)
        reaction = reactions[0]
        if not reaction.is_unimolecular():
            raise DependencyError(f'ase_neb builds its endpoints from a one-molecule side, and neither side of '
                                  f'{reaction.label} is one molecule.')
        if reaction.ts_species is None:
            reaction.ts_species = ARCSpecies(label=reaction.ts_label or f'{reaction.label}_TS', is_ts=True,
                                             charge=reaction.charge, multiplicity=reaction.multiplicity,
                                             compute_thermo=False)
            reaction.ts_species.number_of_atoms = sum(spc.number_of_atoms for spc in side_species(reaction, 0))
        args = dict(args or dict())
        for key, value in (level.get_args() if level.args else dict()).items():
            args[key] = {**value, **(args.get(key) or dict())} if isinstance(value, dict) else args.get(key, value)
        super().__init__(project=project,
                         project_directory=project_directory,
                         job_type=job_type,
                         args=args,
                         level=level,
                         reactions=reactions,
                         species=[reaction.ts_species],
                         **kwargs,
                         )
        self.job_adapter = 'ase_neb'
        self.url = 'https://ase-lib.org/ase/neb.html'

    def write_input_file(self) -> None:
        """
        Write input.yml for ase_script.py: a 'neb' job with one band per atom map (see :func:`candidate_endpoints`;
        ``ase_neb_settings['keyword']['neb_bands']`` of them, 3 by default), the level's ASE settings, and the band
        settings of ``ase_neb_settings['keyword']``.
        """
        reaction = self.reactions[0]
        run_settings = self.determine_settings()
        for key, value in (ase_neb_settings.get('keyword') or dict()).items():
            run_settings.setdefault(key, value)
        bands = candidate_endpoints(reaction, n_bands=int(run_settings.pop('neb_bands', 3)))
        input_dict = {'job_type': 'neb',
                      'xyz': bands[0]['xyz'],
                      'product_xyz': bands[0]['product_xyz'],
                      'bands': bands,
                      'charge': reaction.charge,
                      'multiplicity': reaction.multiplicity,
                      'is_ts': False,
                      'settings': run_settings,
                      }
        save_yaml_file(os.path.join(self.local_path, 'input.yml'), input_dict)


register_job_adapter('ase_neb', ASENEBAdapter)
