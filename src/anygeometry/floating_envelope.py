"""Geometry-owned closed displacement envelope (indexed, oriented, identity-bound) for the floating-body workflow.

Identity is the model's own VERTEX identity: two faces share an edge only when they use the same geometry vertex ids (no
coordinate rounding or welding).  The envelope is accepted only when every undirected edge is used by exactly two faces, the
faces can be oriented consistently (propagated from shared edges), the oriented shell has positive volume (outward normals), and
every face is planar within a declared relative tolerance.  Anything else is refused with the offending faces/edges.
"""
from __future__ import annotations

import hashlib
import json
import operator
from collections import deque

import numpy as np

from .errors import GeometryError
from .surfaces import CoonsSurface, Plane

PLANARITY_RELATIVE_TOLERANCE = 1e-9
# The volume is summed in global coordinates (kept for a stable document); it is accepted only when a recomputation about the
# shell's own centroid agrees to this relative tolerance, so cancellation far from the origin is refused, not reported.
VOLUME_CROSSCHECK_RELATIVE_TOLERANCE = 1e-9


def _face_id(value) -> int:
    try:
        return int(operator.index(value))
    except TypeError:
        raise GeometryError(f'envelope face id {value!r} is not an integer') from None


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
        if support is not None and not isinstance(support, (Plane, CoonsSurface)):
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

    def volume(orient, origin=None):
        total = 0.0
        for loop in orient.values():
            p = [positions[v] if origin is None else positions[v] - origin for v in loop]
            for k in range(1, len(p) - 1):
                total += float(p[0] @ np.cross(p[k], p[k + 1])) / 6.0
        return total

    vol = volume(oriented)
    centroid = np.mean([positions[v] for v in sorted(positions)], axis=0)
    local = volume(oriented, centroid)
    if vol == 0.0 or not np.isfinite(vol) or local == 0.0 or not np.isfinite(local):
        raise GeometryError('envelope encloses no volume')
    if abs(vol - local) > VOLUME_CROSSCHECK_RELATIVE_TOLERANCE * abs(local):
        raise GeometryError(f'envelope volume is not numerically stable at these coordinates (global {vol!r}, about the '
                            f'centroid {local!r}); move the model nearer the origin')
    if vol < 0.0:
        oriented = {f: loop[::-1] for f, loop in oriented.items()}
        vol = -vol
    scale = max(1.0, max(float(np.abs(p).max()) for p in positions.values()))
    for f, loop in oriented.items():
        p = np.array([positions[v] for v in loop])
        q = p - p[0]
        av = 0.5 * np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)
        n = np.linalg.norm(av)
        if n == 0.0 or np.abs(q @ (av / n)).max() > PLANARITY_RELATIVE_TOLERANCE * scale:
            raise GeometryError(f'envelope face {f} is not planar within the declared tolerance '
                                f'{PLANARITY_RELATIVE_TOLERANCE} (relative)')
        face = geometry.faces[f]
        for support in (face.surface, face.parameterization):
            if support is None or (isinstance(support, CoonsSurface) and not support.has_boundaries):
                continue                    # topology-backed: blended from the straight boundary checked above
            if isinstance(support, Plane):
                normal = np.cross(np.asarray(support.u_vector, float), np.asarray(support.v_vector, float))
                off = np.abs((p - np.asarray(support.origin, float)) @ (normal / np.linalg.norm(normal)))
            else:                           # sampled Coons: flat exactly when every sample lies in the face plane
                samples = np.vstack((support.bottom, support.right, support.top, support.left))
                off = np.abs((samples - p[0]) @ (av / n))
            if off.max() > PLANARITY_RELATIVE_TOLERANCE * scale:
                raise GeometryError(f'envelope face {f}: support {type(support).__name__} leaves the face plane beyond '
                                    f'the declared tolerance {PLANARITY_RELATIVE_TOLERANCE} (relative)')
    vertex_ids = sorted(positions)
    index = {v: i for i, v in enumerate(vertex_ids)}
    doc = dict(vertex_ids=vertex_ids, vertices=[positions[v].tolist() for v in vertex_ids],
               face_ids=ids, faces=[[index[v] for v in oriented[f]] for f in ids], volume=vol,
               planarity_relative_tolerance=PLANARITY_RELATIVE_TOLERANCE)
    doc['identity'] = hashlib.sha256(json.dumps(doc, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return doc
