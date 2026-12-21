"""Geometry-owned closed displacement envelope (indexed, oriented, identity-bound) for the floating-body workflow.

Identity is the model's own VERTEX identity: two faces share an edge only when they use the same geometry vertex ids (no
coordinate rounding or welding).  The envelope is accepted only when every undirected edge is used by exactly two faces, the
faces can be oriented consistently (propagated from shared edges), the oriented shell has positive volume (outward normals), and
every face is planar within a declared relative tolerance.  Anything else is refused with the offending faces/edges.

Each face contributes its actual straight outer loop (not its four mapped meshing corners); faces with holes, curved edges or
a support that could bulge between straight trims are refused.  The reported volume is the binary64 fan sum in global
coordinates (kept so ordinary documents stay stable); it is accepted only when it agrees with the exact rational volume of
the same oriented polygons to VOLUME_RELATIVE_TOLERANCE.

Documented limitation (owner decision 199): faces are not tested against each other for intersection.  A closed, orientable
shell whose faces cross outside their shared vertices/edges (a self-intersecting shell) is accepted and its signed fan volume
is reported; such shells are outside this contract and must not be selected (pinned by
tests/test_floating_envelope_boundary.py::test_documented_limitation_self_intersecting_shell_is_not_detected).
"""
from __future__ import annotations

import hashlib
import json
import operator
from fractions import Fraction
from collections import deque

import numpy as np

from .errors import GeometryError
from .surfaces import CoonsSurface, Plane

PLANARITY_RELATIVE_TOLERANCE = 1e-9
# The binary64 volume is reported only when it is within this relative distance of the exact rational volume of the same
# oriented polygons: rounding far below engineering relevance keeps the legacy document; cancellation (far from the origin,
# or thin shells) is refused instead of reported.
VOLUME_RELATIVE_TOLERANCE = Fraction(1, 10**6)


def _face_id(value) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise GeometryError(f'envelope face id {value!r} is not an integer')
    try:
        return int(operator.index(value))
    except Exception:
        raise GeometryError(f'envelope face id {value!r} is not an integer') from None


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    peak = float(np.abs(vector).max()) if vector.size else 0.0
    if not np.isfinite(peak) or peak == 0.0:
        return None
    vector = vector / peak                  # scale first: no overflow in the norm
    norm = float(np.linalg.norm(vector))
    return vector / norm if np.isfinite(norm) and norm > 0.0 else None


def _support_offsets(support, points, plane_normal):
    """Distances of an explicit support from the face plane through points[0] (None: cannot be bounded)."""
    if type(support) is Plane:
        u, v = _unit(support.u_vector), _unit(support.v_vector)
        normal = None if u is None or v is None else _unit(np.cross(u, v))
        if normal is None:
            return None
        if abs(float(normal @ plane_normal)) < 1.0 - 1e-12:
            return np.array([np.inf])      # tilted: an unbounded plane leaves the face plane
        return np.abs((points - np.asarray(support.origin, dtype=float)) @ normal)
    # sampled Coons: an affine blend, bilinear on each cell of the combined knot grid, so its distance from a plane is
    # extreme at the grid nodes
    us = sorted({i / (len(c) - 1) for c in (support.bottom, support.top) for i in range(len(c))})
    vs = sorted({i / (len(c) - 1) for c in (support.left, support.right) for i in range(len(c))})
    grid = np.array([support.evaluate(u, v) for u in us for v in vs], dtype=float)
    return np.abs((grid - points[0]) @ plane_normal)


def planar_boundary_vertex_ids(geometry, face_id):
    """Actual straight outer boundary, including unmapped triangles and intermediate edge vertices.

    Four mapped corners are a meshing chart, not the face's topological boundary. Curves and holes are outside this faceted
    envelope contract; they must be explicitly panelled by their owner rather than silently replaced with corner chords.
    The face must be flat between its straight trims: no support, a Plane, or a Coons patch (an affine blend of its
    boundaries: topology-backed from these edges, or with sampled boundaries that build_envelope checks lie in the face
    plane).  Any other support or parameterization may bulge between straight trims and is refused.
    """
    from .curves import Straight
    fid = _face_id(face_id)
    face = geometry.faces.get(fid)
    if face is None:
        raise GeometryError(f'envelope face {fid} does not exist')
    if face.holes:
        raise GeometryError(f'envelope face {fid}: floating faceted envelope requires straight simple outer boundaries '
                            'without holes')
    for support in (face.surface, face.parameterization):
        if support is None or type(support) is Plane or (type(support) is CoonsSurface and support.has_boundaries):
            continue
        if type(support) is CoonsSurface and len(tuple(face.corners)) == 4:
            continue                        # topology-backed marker over a four-sided chart of these straight edges
        raise GeometryError(f'envelope face {fid}: support {type(support).__name__} is not provably flat; the faceted '
                            'envelope needs flat faces')
    starts, ends = [], []
    for item in face.loop:
        edge = geometry.edges.get(item.edge)
        if edge is None:
            raise GeometryError(f'envelope face {fid}: boundary edge {item.edge} does not exist')
        if not isinstance(edge.curve, Straight):
            raise GeometryError(f'envelope face {fid}: floating faceted envelope requires straight simple outer boundaries '
                                'without holes')
        starts.append(int(edge.start if item.forward else edge.end))
        ends.append(int(edge.end if item.forward else edge.start))
    if not starts or any(end != start for end, start in zip(ends, starts[1:] + starts[:1])):
        raise GeometryError(f'envelope face {fid}: boundary loop is not continuous')
    return tuple(starts)


def build_envelope(geometry, face_ids) -> dict:
    ids = [_face_id(f) for f in face_ids]
    if len(ids) < 4 or len(set(ids)) != len(ids):
        raise GeometryError('a closed envelope needs at least four distinct faces')
    loops = {f: list(planar_boundary_vertex_ids(geometry, f)) for f in ids}
    positions = {}
    for loop in loops.values():
        if len(loop) < 3 or len(set(loop)) != len(loop):
            raise GeometryError('envelope faces need simple loops of at least three corners')
        for v in loop:
            positions[v] = np.asarray(geometry.vertex_position(v), dtype=float)
    edge_faces = {}
    for f, loop in loops.items():
        for a, b in zip(loop, loop[1:] + loop[:1]):
            edge_faces.setdefault(frozenset((a, b)), []).append(f)
    bad = [sorted(e) for e, users in edge_faces.items() if len(users) != 2]
    if bad:
        raise GeometryError(f'envelope is not closed: {len(bad)} edges are not used by exactly two faces (first {bad[:3]}); '
                            'select the closing faces explicitly')

    def directed(loop):
        return set(zip(loop, loop[1:] + loop[:1]))

    # orientation propagation: neighbours must traverse the shared edge in opposite directions
    flipped, seen, queue = {ids[0]: False}, {ids[0]}, deque([ids[0]])
    adjacency = {f: set() for f in ids}
    for users in edge_faces.values():
        adjacency[users[0]].add(users[1]); adjacency[users[1]].add(users[0])
    while queue:
        f = queue.popleft()
        mine = directed(loops[f][::-1] if flipped[f] else loops[f])
        for g in adjacency[f]:
            theirs = directed(loops[g])
            shared_same = any((a, b) in theirs for a, b in mine)
            if g not in seen:
                flipped[g] = shared_same            # same direction as ours -> flip to oppose
                seen.add(g); queue.append(g)
            else:
                other = directed(loops[g][::-1] if flipped[g] else loops[g])
                if any((a, b) in other for a, b in mine):
                    raise GeometryError('envelope faces cannot be oriented consistently (non-orientable shell)')
    if len(seen) != len(ids):
        raise GeometryError('envelope faces form more than one shell')
    oriented = {f: (loops[f][::-1] if flipped[f] else loops[f]) for f in ids}

    def volume(orient):
        total = 0.0
        for loop in orient.values():
            p = [positions[v] for v in loop]
            for k in range(1, len(p) - 1):
                total += float(p[0] @ np.cross(p[k], p[k + 1])) / 6.0
        return total

    def exact_volume(orient):
        exact = {v: tuple(Fraction(float(x)) for x in positions[v]) for v in positions}
        total = Fraction(0)
        for loop in orient.values():
            a = exact[loop[0]]
            for k in range(1, len(loop) - 1):
                b, c = exact[loop[k]], exact[loop[k + 1]]
                total += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2])
                          + a[2] * (b[0] * c[1] - b[1] * c[0]))
        return total / 6

    if not all(np.all(np.isfinite(p)) for p in positions.values()):
        raise GeometryError('envelope vertices must be finite')
    vol = volume(oriented)
    exact = exact_volume(oriented)
    if vol == 0.0 or not np.isfinite(vol) or exact == 0:
        raise GeometryError('envelope encloses no volume')
    if abs(Fraction(vol) - exact) > VOLUME_RELATIVE_TOLERANCE * abs(exact):
        raise GeometryError(f'envelope volume {vol!r} differs from the exact volume {float(exact)!r} by more than the '
                            f'relative tolerance {float(VOLUME_RELATIVE_TOLERANCE)} (cancellation); move the model nearer '
                            'the origin')
    if vol < 0.0:
        oriented = {f: loop[::-1] for f, loop in oriented.items()}
        vol = -vol
    scale = max(1.0, max(float(np.abs(p).max()) for p in positions.values()))
    for f, loop in oriented.items():
        p = np.array([positions[v] for v in loop])
        q = p - p[0]
        av = 0.5 * np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)
        normal = _unit(av)
        if normal is None or not np.abs(q @ normal).max() <= PLANARITY_RELATIVE_TOLERANCE * scale:
            raise GeometryError(f'envelope face {f} is not planar within the declared tolerance '
                                f'{PLANARITY_RELATIVE_TOLERANCE} (relative)')
        face = geometry.faces[f]
        for support in (face.surface, face.parameterization):
            if support is None or (type(support) is CoonsSurface and not support.has_boundaries):
                continue                    # topology-backed: blended from the straight boundary checked above
            off = _support_offsets(support, p, normal)
            if off is None or not np.all(np.isfinite(off)) or not off.max() <= PLANARITY_RELATIVE_TOLERANCE * scale:
                raise GeometryError(f'envelope face {f}: support {type(support).__name__} leaves the face plane beyond '
                                    f'the declared tolerance {PLANARITY_RELATIVE_TOLERANCE} (relative)')
    vertex_ids = sorted(positions)
    index = {v: i for i, v in enumerate(vertex_ids)}
    doc = dict(vertex_ids=vertex_ids, vertices=[positions[v].tolist() for v in vertex_ids],
               face_ids=ids, faces=[[index[v] for v in oriented[f]] for f in ids], volume=vol,
               planarity_relative_tolerance=PLANARITY_RELATIVE_TOLERANCE)
    doc['identity'] = hashlib.sha256(json.dumps(doc, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return doc
