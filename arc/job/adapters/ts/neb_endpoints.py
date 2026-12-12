"""
Reactive endpoints for a path-based transition-state search.

A reaction proceeds R -> R* <-> TS <-> P* -> P, where R -> R* and P* -> P are conformational changes and only
R* <-> P* is chemistry. A band strung between R and P has to carry both torsional legs as well as the reaction;
when the torsions are large, as they are for whichever channel the lowest-energy conformer of R is not
pre-organized for, the highest point the band and the subsequent saddle optimization find is a rotor, not
the hydrogen transfer. This module builds R* and P* so that the band contains only the chemistry.

Only the endpoints' conformations change, and spectator hydrogens are relabeled only within the heavy atom
they are bonded to on both sides, so the changed-bond set, and with it the reaction channel the atom map
selects, is exactly preserved.

Restricted to a single hydrogen migrating within one molecule; anything else is returned unchanged.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

COVALENT = {'H': 0.31, 'C': 0.76, 'N': 0.71, 'O': 0.66, 'F': 0.57, 'S': 1.05, 'Cl': 1.02}


def bonds_of(symbols, X, scale=1.2):
    """Distance-based connectivity, as a dict of neighbor sets."""
    n = len(symbols)
    adj = {i: set() for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(X[i] - X[j]) < scale * (COVALENT.get(symbols[i], 0.8) + COVALENT.get(symbols[j], 0.8)):
                adj[i].add(j)
                adj[j].add(i)
    return adj


def kabsch(P, Q):
    """Q rigidly superimposed onto P."""
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Qc.T @ Pc)
    d = np.sign(np.linalg.det(U @ Vt))
    return Qc @ (U @ np.diag([1, 1, d]) @ Vt) + P.mean(0)


def side(adj, start, blocked):
    """Atoms reachable from ``start`` without passing through ``blocked``."""
    seen, stack = {start}, [start]
    while stack:
        a = stack.pop()
        for b in adj[a]:
            if b != blocked and b not in seen:
                seen.add(b)
                stack.append(b)
    return seen


def rotate(X, axis_from, axis_to, atoms, angle):
    """Rotate ``atoms`` of X about the axis_from -> axis_to bond by ``angle`` radians (Rodrigues)."""
    X = X.copy()
    k = X[axis_to] - X[axis_from]
    k /= np.linalg.norm(k)
    for a in atoms:
        v = X[a] - X[axis_to]
        X[a] = X[axis_to] + v * np.cos(angle) + np.cross(k, v) * np.sin(angle) + k * np.dot(k, v) * (1 - np.cos(angle))
    return X


def dihedral(X, a, b, c, d):
    """The a-b-c-d dihedral angle in radians."""
    b0, b1, b2 = X[a] - X[b], X[c] - X[b], X[d] - X[c]
    b1n = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1n) * b1n, b2 - np.dot(b2, b1n) * b1n
    return np.arctan2(np.dot(np.cross(b1n, v), w), np.dot(v, w))


def heavy_path(adj, symbols, a, b):
    """Shortest path between two heavy atoms through heavy atoms."""
    prev, frontier = {a: None}, [a]
    while frontier:
        nxt = []
        for x in frontier:
            for y in adj[x]:
                if symbols[y] != 'H' and y not in prev:
                    prev[y] = x
                    nxt.append(y)
        frontier = nxt
    if b not in prev:
        return None
    path = [b]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    return path[::-1]


def attack_point(X, adj, acceptor, distance=1.1):
    """The two points along the acceptor's radical p orbital, normal to the plane of its neighbors."""
    nb = sorted(adj[acceptor])
    normal = np.array([0.0, 0.0, 1.0])
    if len(nb) >= 2:
        q = np.array([X[i] for i in nb]) - X[acceptor]
        candidate = np.linalg.svd(q - q.mean(0))[2][-1] if len(nb) > 2 else np.cross(q[0], q[1])
        if np.linalg.norm(candidate) > 1e-8:
            normal = candidate / np.linalg.norm(candidate)
    return [X[acceptor] + distance * normal, X[acceptor] - distance * normal]


def clashes(symbols, X, adj, min_h=1.7, min_heavy=2.3):
    """Shortest distance between atoms not bonded or sharing a neighbor, scaled by type."""
    worst = np.inf
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            if j in adj[i] or adj[i] & adj[j]:
                continue
            d = np.linalg.norm(X[i] - X[j])
            limit = min_h if 'H' in (symbols[i], symbols[j]) else min_heavy
            worst = min(worst, d / limit)
    return worst


def signed_volume(X, center, neighbors):
    """Handedness of a tetrahedral center, from its first three neighbors in a fixed order."""
    a, b, c = [X[i] - X[center] for i in neighbors[:3]]
    return float(np.dot(a, np.cross(b, c)))


def match_spectator_stereo(symbols, R, P, ar, ap, exclude):
    """
    Give P the reactant's configuration at every spectator stereocenter.

    A two-dimensional atom map says nothing about handedness, and the product geometry comes from a species built
    independently of the reactant, so it may carry the opposite configuration at a center the reaction never
    touches. A band between such endpoints has to invert that center. Candidates are tetrahedral heavy atoms whose
    four neighbors are the same on both sides and include at most one hydrogen (with two or more, an apparent
    inversion is only a relabeling of equivalent hydrogens, which the spectator relabeling handles). When every
    candidate is inverted the product is mirrored; a mixture cannot be fixed by a reflection and is reported.

    Returns:
        tuple: (P, status) with status one of 'none', 'consistent', 'mirrored', 'mixed'.
    """
    centers = [c for c, s in enumerate(symbols)
               if s != 'H' and c not in exclude and len(ar[c]) == 4 and ar[c] == ap[c]
               and sum(symbols[n] == 'H' for n in ar[c]) <= 1]
    if not centers:
        return P, 'none'
    inverted = [c for c in centers
                if np.sign(signed_volume(R, c, sorted(ar[c]))) != np.sign(signed_volume(P, c, sorted(ap[c])))]
    if not inverted:
        return P, 'consistent'
    if len(inverted) == len(centers):
        return kabsch(R, P * np.array([-1.0, 1.0, 1.0])), 'mirrored'
    return P, 'mixed'


def reactive_endpoints(symbols, R, P):
    """
    Build R* and P* for a single intramolecular hydrogen migration.

    Args:
        symbols (list[str]): Element symbols in reactant order.
        R (np.ndarray): Reactant coordinates.
        P (np.ndarray): Product coordinates, already ordered by the atom map (row i is the image of atom i).

    Returns:
        tuple: ``(R_star, P_star, report)``; the inputs are returned unchanged when the reaction is not a single
        hydrogen migration, with ``report['applied']`` False.
    """
    R, P = np.asarray(R, float), kabsch(np.asarray(R, float), np.asarray(P, float))
    ar, ap = bonds_of(symbols, R), bonds_of(symbols, P)
    moving = [h for h, s in enumerate(symbols) if s == 'H' and ar[h] != ap[h]]
    report = {'applied': False}
    if len(moving) != 1 or len(ar[moving[0]]) != 1 or len(ap[moving[0]]) != 1:
        return R, P, report
    h = moving[0]
    donor, acceptor = next(iter(ar[h])), next(iter(ap[h]))
    P, stereo = match_spectator_stereo(symbols, R, P, ar, ap, exclude={donor, acceptor})
    ap = bonds_of(symbols, P)
    path = heavy_path(ar, symbols, donor, acceptor)
    if path is None or len(path) < 2:
        return R, P, report
    pivot = path[1]                       # donor's neighbor toward the acceptor; 1,2-shifts pivot on the acceptor
    fragment = side(ar, donor, pivot)     # the donor side of the pivot bond
    pivot_bond_in_ring = bool(fragment & (ar[pivot] - {donor}))  # rotating a ring bond would bend the ring

    def score(X):
        return min(np.linalg.norm(X[h] - t) for t in attack_point(X, ar, acceptor))

    # R*: the staggered rotamer about the pivot bond that best presents the hydrogen to the acceptor.
    angles = (0.0,) if pivot_bond_in_ring else (0.0, 2 * np.pi / 3, 4 * np.pi / 3)
    candidates = [(score(rotate(R, pivot, donor, fragment, a)), a) for a in angles]
    candidates = [(s, a) for s, a in candidates if clashes(symbols, rotate(R, pivot, donor, fragment, a), ar) > 0.9]
    best_score, best_angle = min(candidates) if candidates else (score(R), 0.0)
    R_star = rotate(R, pivot, donor, fragment, best_angle)

    # P*: carry R*'s heavy-atom torsions over to P, bond by bond, rotating the far side of each bond in P.
    P_star = P.copy()
    heavy = [i for i, s in enumerate(symbols) if s != 'H']
    for b in heavy:
        for c in heavy:
            if c <= b or c not in ap[b] or c not in ar[b]:
                continue
            a_opts = [x for x in ar[b] if x != c and symbols[x] != 'H' and x in ap[b]]
            d_opts = [x for x in ar[c] if x != b and symbols[x] != 'H' and x in ap[c]]
            far = side(ap, c, b)
            if not a_opts or not d_opts or far & (ap[b] - {c}):   # terminal, or in a ring (far reaches b's side)
                continue
            delta = dihedral(R_star, a_opts[0], b, c, d_opts[0]) - dihedral(P_star, a_opts[0], b, c, d_opts[0])
            P_star = rotate(P_star, b, c, far - {c}, delta)
    P_star = kabsch(R_star, P_star)

    # Spectator hydrogens on the same heavy atom on both sides are interchangeable labels: take the nearest.
    groups = {}
    for i, s in enumerate(symbols):
        if s == 'H' and i != h and ar[i] == ap[i]:
            groups.setdefault(next(iter(ar[i])), []).append(i)
    relabeled = 0
    for hs in groups.values():
        if len(hs) < 2:
            continue
        cost = np.array([[np.linalg.norm(R_star[a] - P_star[b]) for b in hs] for a in hs])
        _, col = linear_sum_assignment(cost)
        moved = P_star[[hs[c] for c in col]].copy()
        relabeled += int(sum(c != k for k, c in enumerate(col)))
        for k, a in enumerate(hs):
            P_star[a] = moved[k]
    P_star = kabsch(R_star, P_star)

    rms = lambda A, B: float(np.sqrt(np.mean(np.sum((A - B) ** 2, axis=1))))
    report = {'applied': True, 'hydrogen': h, 'donor': donor, 'acceptor': acceptor, 'pivot': pivot,
              'rotation_deg': round(float(np.degrees(best_angle))),
              'h_to_attack_before': round(score(R), 2), 'h_to_attack_after': round(best_score, 2),
              'rmsd_before': round(rms(R, P), 2), 'rmsd_after': round(rms(R_star, P_star), 2),
              'spectators_relabeled': relabeled, 'stereo': stereo,
              'min_clearance': round(clashes(symbols, R_star, ar), 2)}
    return R_star, P_star, report


def reactive_endpoints_xyz(reactant_xyz: dict, product_xyz: dict) -> tuple[dict, dict, dict]:
    """
    :func:`reactive_endpoints` on ARC xyz dictionaries.

    Args:
        reactant_xyz (dict): The reactant geometry.
        product_xyz (dict): The product geometry, ordered by the reaction's atom map.

    Returns:
        tuple[dict, dict, dict]: R*, P*, and a report; the inputs unchanged when the construction does not apply.
    """
    symbols = list(reactant_xyz['symbols'])
    if list(product_xyz['symbols']) != symbols:
        return reactant_xyz, product_xyz, {'applied': False, 'reason': 'element order differs'}
    r_star, p_star, report = reactive_endpoints(symbols, np.array(reactant_xyz['coords']),
                                                np.array(product_xyz['coords']))
    if not report['applied']:
        return reactant_xyz, product_xyz, report
    as_xyz = lambda xyz, coords: {**xyz, 'coords': tuple(tuple(float(v) for v in row) for row in coords)}
    return as_xyz(reactant_xyz, r_star), as_xyz(product_xyz, p_star), report
