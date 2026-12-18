"""Decision 153 (L18 S1): same-plane faces joined along shared trim edges are not spatial competitors."""
from fractions import Fraction as Q

import pytest

from anygeometry._local_curvature import LocalApproximationNotCertified

SPATIAL = 'whole-tile sheet/contact clearance unresolved'


def field(model, faces):
    from anygeometry.local_approximation_field import query_local_approximation_field
    return query_local_approximation_field(model, faces, relative_accuracy=.01, scale_error=.02, policy_floor=1e-8)


def planar(points, faces, *, plane=None, distinct=(), splines=None, separate=False):
    """Faces on one plane from named points. ``faces`` lists vertex-name cycles; an edge is
    shared by every face that uses the same unordered pair unless the pair is in ``distinct``
    (then each use gets its own edge). ``splines`` maps a pair to a control-point name.
    ``separate`` puts every face in its own sheet (for loops a single sheet rejects)."""
    import anygeometry as owner
    from anygeometry.surfaces import Plane
    model = owner.GeometryModel()
    ids = {name: model.add_point(float(x), float(y), 0.) for name, (x, y) in points.items()}
    splines = splines or {}
    edges, made = {}, []
    stored = {}
    for index, cycle in enumerate(faces):
        # The model orients a loop by its first edge's stored direction: start at an edge that is
        # new or stored in this loop's direction.
        pairs = list(zip(cycle, cycle[1:]+cycle[:1]))
        first = next(i for i, (a, b) in enumerate(pairs)
                     if frozenset((a, b)) not in edges or frozenset((a, b)) in distinct or stored[frozenset((a, b))] == (a, b))
        cycle = cycle[first:]+cycle[:first]
        loop = []
        for a, b in zip(cycle, cycle[1:]+cycle[:1]):
            key = frozenset((a, b))
            if key in edges and key not in distinct:
                loop.append(edges[key]); continue
            if key in splines:
                edge = model.add_spline(ids[a], (ids[splines[key]],), ids[b])
            else:
                edge = model.add_line(ids[a], ids[b])
            edges[key] = edge; stored[key] = (a, b); loop.append(edge)
        made.append(model.add_face(tuple(loop), surface=plane or Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))))
    for sheet in ((face,) for face in made) if separate else (tuple(made),):
        model.add_sheet(sheet)
    return model, tuple(made)


def kinds(result, face, other):
    return {kind for f, box, clearance, proof in result.spatial_ledger if f == face
            for o, kind, pieces in proof if o == other}


SQUARES = {'a': (0, 0), 'b': (1, 0), 'c': (2, 0), 'd': (0, 1), 'e': (1, 1), 'f': (2, 1)}


def test_joint_wedge_admission_runs_only_under_its_opt_in(monkeypatch):
    # Decision 163: with the opt-in off the field never calls the joint-wedge admission, so its
    # answers are main's plus the same-plane rule; with it on, the admission is called.
    import anygeometry._local_joint_wedge as module
    calls = []
    original = module.plane_patch_wedges

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'plane_patch_wedges', spy)
    model, (left, right) = planar(SQUARES, (('a', 'b', 'e', 'd'), ('b', 'c', 'f', 'e')))
    off = field(model, (left, right))
    assert calls == [] and kinds(off, left, right) == {'same_plane_shared_edge'}
    with module.experimental_joint_wedge():
        on = field(model, (left, right))
    assert calls == [1] and on.spatial_ledger == off.spatial_ledger


def test_two_planes_sharing_one_straight_edge_issue_a_field():
    # Regression: refused on f239304 (trim stage) and on 4fb9525 (spatial stage).
    model, (left, right) = planar(SQUARES, (('a', 'b', 'e', 'd'), ('b', 'c', 'f', 'e')))
    result = field(model, (left, right))
    assert 0 < result.clearance_lower <= Q(1, 2)
    assert kinds(result, left, right) == {'same_plane_shared_edge'}
    assert kinds(result, right, left) == {'same_plane_shared_edge'}
    # Tiles keep the trim-graph ceiling: no tile is looser than the whole-selection clearance.
    for face, matrix, rows in result.face_tiles:
        for box, limit, upper in rows:
            assert limit <= result.clearance_lower/10


def test_t_junction_of_three_same_plane_faces_issues_a_field():
    points = {'a': (0, 0), 'b': (1, 0), 'c': (2, 0), 'd': (0, 1), 'e': (1, 1), 'f': (2, 1), 'g': (0, 2), 'h': (2, 2)}
    model, faces = planar(points, (('a', 'b', 'e', 'd'), ('b', 'c', 'f', 'e'), ('d', 'e', 'f', 'h', 'g')))
    result = field(model, faces)
    assert result.clearance_lower > 0
    for face in faces:
        for other in faces:
            if other != face:
                assert kinds(result, face, other) == {'same_plane_shared_edge'}


def test_shared_bezier_edge_between_same_plane_faces_issues_a_field():
    points = {'a': (0, 0), 'b': (2, 0), 'c': (2, -1), 'd': (0, -1), 'k': (1, 1), 'e': (2, 2), 'f': (0, 2)}
    model, (low, high) = planar(points, (('a', 'b', 'c', 'd'), ('a', 'f', 'e', 'b')),
                                splines={frozenset('ab'): 'k'})
    result = field(model, (low, high))
    assert result.clearance_lower > 0
    assert kinds(result, low, high) == {'same_plane_shared_edge'}


def test_overlapping_same_plane_faces_sharing_an_edge_still_refuse():
    # The big triangle contains the small one; both lie above the shared edge a-b.
    points = {'a': (0, 0), 'b': (1, 0), 's': (Q(1, 2), Q(1, 2)), 't': (Q(1, 2), 2)}
    points = {k: tuple(map(float, v)) for k, v in points.items()}
    # One sheet rejects this (same edge direction in both faces); separate sheets carry it.
    model, faces = planar(points, (('a', 'b', 's'), ('a', 'b', 't')), separate=True)
    with pytest.raises(LocalApproximationNotCertified, match=SPATIAL):
        field(model, faces)


def dipping(height):
    """Left unit square a-b-e-d; the right face shares b-e, wraps over the top and dips down to
    g = (1/2, height) above the left face's top edge (height 1 touches it)."""
    points = {'a': (0, 0), 'b': (1, 0), 'e': (1, 1), 'd': (0, 1), 'c': (3, 0), 'h': (3, 3), 'k': (0, 3),
              'g': (Q(1, 2), height), 'm': (1, Q(3, 2))}
    points = {k: tuple(map(float, v)) for k, v in points.items()}
    return planar(points, (('a', 'b', 'e', 'd'), ('b', 'c', 'h', 'k', 'g', 'm', 'e')))


def test_same_plane_faces_touching_away_from_the_shared_edge_still_refuse():
    model, faces = dipping(1)
    with pytest.raises(LocalApproximationNotCertified):
        field(model, faces)


def test_same_plane_faces_near_touching_away_from_the_shared_edge_get_a_true_bound():
    gap = Q(1, 1024)
    model, (left, right) = dipping(1+gap)
    result = field(model, (left, right))
    assert kinds(result, left, right) == {'same_plane_shared_edge'}
    assert 0 < result.clearance_lower <= gap


def test_almost_coplanar_faces_sharing_an_edge_still_refuse():
    import anygeometry as owner
    from anygeometry.surfaces import Plane
    model = owner.GeometryModel()
    tilt = 2.**-30
    a, b = model.add_point(0., 0., 0.), model.add_point(0., 1., 0.)
    c, d = model.add_point(-1., 1., 0.), model.add_point(-1., 0., 0.)
    e, f = model.add_point(1., 1., tilt), model.add_point(1., 0., tilt)
    shared = model.add_line(a, b)
    left = model.add_face((shared, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)),
                          surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    right = model.add_face((model.add_line(a, f), model.add_line(f, e), model.add_line(e, b), shared),
                           surface=Plane((0., 0., 0.), (1., 0., tilt), (0., 1., 0.)))
    model.add_sheet((left, right))
    with pytest.raises(LocalApproximationNotCertified, match=SPATIAL):
        field(model, (left, right))


def test_same_geometry_with_different_edge_ids_still_refuses():
    model, faces = planar(SQUARES, (('a', 'b', 'e', 'd'), ('b', 'c', 'f', 'e')), distinct=(frozenset('be'),), separate=True)
    with pytest.raises(LocalApproximationNotCertified):
        field(model, faces)


def test_selection_without_shared_edges_records_no_same_plane_rows():
    points = dict(SQUARES, g=(3, 0), h=(4, 0), i=(4, 1), j=(3, 1))
    model, (left, far) = planar(points, (('a', 'b', 'e', 'd'), ('g', 'h', 'i', 'j')), separate=True)
    result = field(model, (left, far))
    rows = kinds(result, left, far) | kinds(result, far, left)
    assert rows and 'same_plane_shared_edge' not in rows


def contact_polygon(height):
    # Codex S1 round 1: a unit square and a polygon sharing edge (1,0)-(1,1); the polygon also
    # reaches (0, height). At height 1 it touches the square's corner (0,1) through its own vertex.
    points = {'a': (0, 0), 'b': (1, 0), 'e': (1, 1), 'd': (0, 1), 'c': (3, 0), 'h': (3, 3), 'k': (-1, 3),
              'g': (0, height), 'm': (1, 2)}
    points = {k: tuple(map(float, v)) for k, v in points.items()}
    return planar(points, (('a', 'b', 'e', 'd'), ('b', 'c', 'h', 'k', 'g', 'm', 'e')), distinct=(), separate=True)


def test_point_contact_through_distinct_vertices_still_refuses():
    # Before the fix the field issued 'same_plane_shared_edge' with clearance 1/32.
    model, faces = contact_polygon(1)
    with pytest.raises(LocalApproximationNotCertified, match='not one source vertex'):
        field(model, faces)


def test_point_near_contact_gets_a_true_bound():
    gap = Q(1, 1024)
    model, (square, polygon) = contact_polygon(1+gap)
    result = field(model, (square, polygon))
    assert 0 < result.clearance_lower <= gap


# Exact predicates.

def test_ray_parity_is_exact_for_lines_and_bezier_pieces():
    from anygeometry._local_same_plane import _strictly_outside, _NotAdmitted
    square = (((Q(0), Q(0)), (Q(2), Q(0))), ((Q(2), Q(0)), (Q(2), Q(2))),
              ((Q(2), Q(2)), (Q(0), Q(2))), ((Q(0), Q(2)), (Q(0), Q(0))))
    step = lambda: None
    assert not _strictly_outside((Q(1), Q(1)), (square,), step)
    assert _strictly_outside((Q(3), Q(1)), (square,), step)
    assert _strictly_outside((Q(1), Q(0) - Q(1, 10**12)), (square,), step)
    assert not _strictly_outside((Q(1), Q(2) - Q(1, 10**12)), (square,), step)
    # Rays exactly through vertices and along a collinear edge: half-open counting stays correct.
    assert _strictly_outside((Q(-1), Q(0)), (square,), step)
    diamond = (((Q(1), Q(0)), (Q(2), Q(1))), ((Q(2), Q(1)), (Q(1), Q(2))),
               ((Q(1), Q(2)), (Q(0), Q(1))), ((Q(0), Q(1)), (Q(1), Q(0))))
    assert not _strictly_outside((Q(1, 2), Q(1)), (diamond,), step)
    assert _strictly_outside((Q(-1), Q(1)), (diamond,), step)
    # A flat Bezier boundary piece: a point on it is never 'strictly outside'.
    flat = (((Q(0), Q(0)), (Q(1), Q(0)), (Q(2), Q(0))), ((Q(2), Q(0)), (Q(2), Q(-1))),
            ((Q(2), Q(-1)), (Q(0), Q(-1))), ((Q(0), Q(-1)), (Q(0), Q(0))))
    with pytest.raises(_NotAdmitted):
        _strictly_outside((Q(1), Q(0)), (flat,), step)
    with pytest.raises(_NotAdmitted):
        _strictly_outside((Q(1), Q(0)), (square,), step)       # on the boundary
    # A curved bottom: the arch y = t(1-t)*2 over x in [0,2] bulges to height 1/2.
    arch = (((Q(0), Q(0)), (Q(1), Q(1)), (Q(2), Q(0))), ((Q(2), Q(0)), (Q(2), Q(2))),
            ((Q(2), Q(2)), (Q(0), Q(2))), ((Q(0), Q(2)), (Q(0), Q(0))))
    assert _strictly_outside((Q(1), Q(1, 2) - Q(1, 2**40)), (arch,), step)
    assert not _strictly_outside((Q(1), Q(1, 2) + Q(1, 2**40)), (arch,), step)
    with pytest.raises(_NotAdmitted):
        _strictly_outside((Q(1), Q(1, 2)), (arch,), step)      # on the curve: never resolves


def test_a_non_shared_loop_inside_the_other_face_is_not_admitted():
    # Synthetic loops (no trim graph): sides agree along the shared edge, but the left face has an
    # island loop whose midpoint lies inside the right face. Condition 6 must catch it.
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.surfaces import Plane
    from anygeometry._local_same_plane import same_plane_pairs

    def ring(points, edges):
        return tuple((LinePath((float(a[0]), float(a[1]), 0.), (float(b[0]), float(b[1]), 0.)), e)
                     for a, b, e in zip(points, points[1:]+points[:1], edges))

    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    left = (ring(((0, 0), (1, 0), (1, 1), (0, 1)), (1, 2, 3, 4)),)
    right = (ring(((1, 1), (1, 0), (4, 0), (4, 3), (1, 3)), (2, 5, 6, 7, 8)),)
    assert same_plane_pairs({10: plane, 11: plane}, {10: left, 11: right}, check=lambda: None) == {frozenset((10, 11))}
    # A clockwise hole of the left face placed inside the right face.
    hole = ring(((2, 1), (2, 2), (3, 2), (3, 1)), (20, 21, 22, 23))
    assert same_plane_pairs({10: plane, 11: plane}, {10: left+(hole,), 11: right}, check=lambda: None) == frozenset()
    # Opposite side with a smaller face: admitted.
    opposite = (ring(((1, 0), (2, 0), (2, 1), (1, 1)), (5, 6, 7, 2)),)
    assert same_plane_pairs({10: plane, 11: plane}, {10: left, 11: opposite}, check=lambda: None) != frozenset()
    # Same side: a clockwise copy of the left square using the shared edge reversed.
    same = (ring(((1, 1), (1, 0), (0, 0), (0, 1)), (2, 5, 6, 7)),)
    assert same_plane_pairs({10: plane, 11: plane}, {10: left, 11: same}, check=lambda: None) == frozenset()


def test_a_caller_error_raised_inside_the_admission_is_not_a_non_admission():
    # Codex S2a round 4: a check() raising ZeroDivisionError inside the pair's walk was taken
    # for the rule's own arithmetic and the pair silently left out.
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.surfaces import Plane
    from anygeometry._local_same_plane import same_plane_pairs

    def ring(points, edges):
        return tuple((LinePath((float(a[0]), float(a[1]), 0.), (float(b[0]), float(b[1]), 0.)), e)
                     for a, b, e in zip(points, points[1:]+points[:1], edges))

    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    points = [(0, 0), (1, 0)]+[(1-k/64, 1) for k in range(64)]+[(0, 1)]
    left = (ring(points, tuple(range(1, len(points)+1))),)
    right = (ring(((1, 1), (1, 0), (4, 0), (4, 3), (1, 3)), (2, 500, 501, 502, 503)),)
    loops, supports = {10: left, 11: right}, {10: plane, 11: plane}
    calls = []
    assert same_plane_pairs(supports, loops, check=lambda: calls.append(1)) == {frozenset((10, 11))}
    assert len(calls) > 4   # 2 faces, 1 pair, at least 1 inside the walk, 1 final
    root = ValueError('root cause')
    for error in (ZeroDivisionError('caller'), LocalApproximationNotCertified('cancelled')):
        seen = []

        def check():
            seen.append(1)
            if len(seen) == 4:   # the first check made inside the pair's walk
                raise error from root
        with pytest.raises(type(error)) as raised:
            same_plane_pairs(supports, loops, check=check)
        assert raised.value is error and raised.value.__cause__ is root
    # Codex S2a round 5: a frozen exception must reach the caller as itself.
    import dataclasses

    @dataclasses.dataclass(frozen=True)
    class Frozen(LocalApproximationNotCertified):
        code: str = 'frozen'
    frozen, seen = Frozen(), []

    def check():
        seen.append(1)
        if len(seen) == 4:
            raise frozen
    with pytest.raises(Frozen) as raised:
        same_plane_pairs(supports, loops, check=check)
    assert raised.value is frozen


def test_corner_contact_joined_only_through_a_third_face_is_not_admitted():
    # Codex S1 round 2: square A and polygon B share b-e and also meet at d = (0,1); triangle C
    # (d, e, m) shares edges with both, so d is a topological vertex, but not one of A-B's joint.
    points = {'a': (0, 0), 'b': (1, 0), 'e': (1, 1), 'd': (0, 1), 'c': (3, 0), 'h': (3, 3), 'k': (-1, 3),
              'm': (1, 2)}
    points = {k: tuple(map(float, v)) for k, v in points.items()}
    # The triangle comes first so its loop starts on fresh edges (the model orients by them).
    model, (triangle, square, polygon) = planar(
        points, (('d', 'e', 'm'), ('a', 'b', 'e', 'd'), ('b', 'c', 'h', 'k', 'd', 'm', 'e')))
    with pytest.raises(LocalApproximationNotCertified, match=SPATIAL):
        field(model, (square, polygon, triangle))
