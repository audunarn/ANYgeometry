"""Geometry-owned closed displacement envelope (indexed, oriented, identity-bound) for the floating-body workflow.

Identity is the model's own VERTEX identity: two faces share an edge only when they use the same geometry vertex ids (no
coordinate rounding or welding).  The envelope is accepted only when every undirected edge is used by exactly two faces, the
faces can be oriented consistently (propagated from shared edges), the oriented shell has positive volume (outward normals), and
every face is planar within a declared relative tolerance.  Anything else is refused with the offending faces/edges.

Each face contributes its actual straight outer loop (planar_boundary_vertex_ids), not its four mapped meshing corners;
faces with holes or curved edges are refused rather than replaced by corner chords.

Input contract (owner decision 203): the geometry's records are trusted as validated by GeometryModel, as in the rest of the
kernel; like the solver contract (decisions 165, 170), private writes (``_put_entity``), corrupted records, lying subclasses
and monkeypatching are not defended.  Only the caller's face selectors are validated (non-bool integers, positive, bounded
diagnostics), together with this module's own geometric preconditions: no holes, Straight edges only, a continuous loop.

Documented limitations (pre-existing, unchanged by the boundary fix; owner decisions 199 and 201):
- Faces are not tested against each other for intersection: a closed, orientable but self-intersecting shell can be
  accepted, with the magnitude of its signed fan volume reported.
  origin/main has the same gap for four-corner faces; the pinning test
  tests/test_floating_envelope_boundary.py::test_documented_limitation_self_intersecting_shell_is_not_detected uses
  triangles, which this boundary fix newly admits.
- The volume is a binary64 fan sum in global coordinates and is not certified: cancellation can make it wrong without a
  refusal (a thin parallelepiped came out -5.8 %; a small tetrahedron near (1e9, 1e9, 100) gave 704 instead of 28.17).
- An explicit face support (surface or parameterization) is not checked for flatness between the straight trims: a Plane
  tilted against the face, a sampled Coons patch bulging between its samples or any other support is not detected; only
  the boundary vertices are checked for planarity.
"""
from __future__ import annotations

import hashlib
import json
from collections import deque

import numpy as np

from .errors import GeometryError

PLANARITY_RELATIVE_TOLERANCE = 1e-9


def _show(value) -> str:
    """Bounded diagnostic text: exact ints and strs are shown (shortened), any other object only by its type name."""
    kind = type(value)
    if kind is int:
        digits = abs(value).bit_length() * 30103 // 100000 + 1          # ~ decimal digits, without converting
        if digits <= 40:
            return str(value)
        return f'<int of about {digits} digits>'
    if kind is str:
        return repr(value[:40]) + ('...' if len(value) > 40 else '')
    if kind is list and all(type(item) is int for item in value):
        return '[' + ', '.join(_show(item) for item in value[:4]) + (', ...]' if len(value) > 4 else ']')
    return f'<{kind.__name__[:40]} object>'


def _face_id(value) -> int:
    """A caller's face selector: exactly a Python int or a NumPy integer (never bool), positive; else GeometryError."""
    kind = type(value)
    if not (kind is int or issubclass(kind, np.integer)):
        raise GeometryError(f'envelope face id {_show(value)} is not an integer id')
    fid = int(value)
    if fid <= 0:
        raise GeometryError(f'envelope face id {_show(fid)} is not a positive id')
    return fid


def planar_boundary_vertex_ids(geometry, face_id):
    """Actual straight outer boundary, including unmapped triangles and intermediate edge vertices.

    Four mapped corners are a meshing chart, not the face's topological boundary. Curves and holes are outside this faceted
    envelope contract; they must be explicitly panelled by their owner rather than silently replaced with corner chords.
    """
    from .curves import Straight
    fid = _face_id(face_id)
    face = geometry.faces.get(fid)
    if face is None:
        raise GeometryError(f'envelope face {_show(fid)} does not exist')
    if face.holes:
        raise GeometryError(f'envelope face {_show(fid)}: floating faceted envelope requires straight simple outer boundaries '
                            'without holes')
    starts, ends = [], []
    for item in face.loop:
        edge = geometry.edges.get(item.edge)
        if edge is None:
            raise GeometryError(f'envelope face {_show(fid)}: boundary edge {_show(item.edge)} does not exist')
        if not isinstance(edge.curve, Straight):
            raise GeometryError(f'envelope face {_show(fid)}: floating faceted envelope requires straight simple outer boundaries '
                                'without holes')
        starts.append(int(edge.start if item.forward else edge.end))
        ends.append(int(edge.end if item.forward else edge.start))
    if not starts or any(end != start for end, start in zip(ends, starts[1:] + starts[:1])):
        raise GeometryError(f'envelope face {_show(fid)}: boundary loop is not continuous')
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
        raise GeometryError(f'envelope is not closed: {len(bad)} edges are not used by exactly two faces (first {', '.join(_show(e) for e in bad[:3])}); '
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

    vol = volume(oriented)
    if vol == 0.0 or not np.isfinite(vol):
        raise GeometryError('envelope encloses no volume')
    if vol < 0.0:
        oriented = {f: loop[::-1] for f, loop in oriented.items()}
        vol = -vol
    scale = max(1.0, max(float(np.abs(p).max()) for p in positions.values()))
    for f, loop in oriented.items():
        p = np.array([positions[v] for v in loop])
        av = 0.5 * np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
        n = np.linalg.norm(av)
        if n == 0.0 or np.abs((p - p[0]) @ (av / n)).max() > PLANARITY_RELATIVE_TOLERANCE * scale:
            raise GeometryError(f'envelope face {_show(f)} is not planar within the declared tolerance '
                                f'{PLANARITY_RELATIVE_TOLERANCE} (relative)')
    vertex_ids = sorted(positions)
    index = {v: i for i, v in enumerate(vertex_ids)}
    doc = dict(vertex_ids=vertex_ids, vertices=[positions[v].tolist() for v in vertex_ids],
               face_ids=ids, faces=[[index[v] for v in oriented[f]] for f in ids], volume=vol,
               planarity_relative_tolerance=PLANARITY_RELATIVE_TOLERANCE)
    doc['identity'] = hashlib.sha256(json.dumps(doc, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return doc
