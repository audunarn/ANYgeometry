"""Floating envelope uses each face's real straight boundary, never its four-corner meshing chart.

Regression for corner-chord substitution: on the old code a face with a curved edge was replaced by the chord polygon
of its four mapped corners and a wrong volume was returned without any error; faces whose boundary has more or fewer
than four mapped corners (triangles, L shapes, intermediate edge vertices) were refused although they are exact.
"""
import numpy as np
import pytest

from anygeometry import GeometryModel, OrientedEdge
from anygeometry.errors import GeometryError
from anygeometry.floating_envelope import build_envelope
from anygeometry.surfaces import Cylinder


def faces_from_rings(g, P, rings, arcs=(), surfaces=None, detect=False):
    arcs, surfaces, edges, faces = dict(arcs), dict(surfaces or {}), {}, []
    for ring in rings:
        loop = []
        for a, b in zip(ring, ring[1:] + ring[:1]):
            key = tuple(sorted((a, b)))
            if key not in edges:
                edges[key] = g.add_arc(P[a], P[arcs[key]], P[b]) if key in arcs else g.add_line(P[a], P[b])
            e = g.edges[edges[key]]
            loop.append(OrientedEdge(e.id, e.start == P[a]))
        if detect:
            faces.append(g.add_face([item.edge for item in loop], surface=surfaces.get(ring)))
        else:
            faces.append(g.add_face_from_loop(loop))
    return faces


def test_ordinary_plate_box_document_is_unchanged():
    doc = build_envelope(*unit_plate_box())
    # identity pinned from origin/main 291d97d: four corners == boundary keeps the document bit-identical
    assert doc['identity'] == '5f50e07079b0a82252d43b5e34d775e9d4b88042af72e149527e761521d416bc'


def test_curved_edge_is_refused_not_replaced_by_corner_chords():
    R, h, Lx, s = 1.0, 1.0, 4.0, np.sqrt(0.5)
    pts = []
    for x in (0.0, Lx):
        pts += [(x, -s, 0), (x, s, 0), (x, s, h), (x, -s, h), (x, 0, h - s + R)]
    g = GeometryModel()
    P = g.add_points(pts)
    roof = Cylinder(np.array([0.0, 0, h - s]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0]), R, Lx, np.pi / 4, np.pi / 2)
    F = faces_from_rings(g, P, [(0, 3, 2, 1), (5, 6, 7, 8), (0, 1, 6, 5), (1, 2, 7, 6), (3, 0, 5, 8), (2, 3, 8, 7)],
                         arcs={(2, 3): 4, (7, 8): 9}, surfaces={(2, 3, 8, 7): roof}, detect=True)
    # old code: volume of the chord box (5.657) instead of the true 6.798, with no error
    with pytest.raises(GeometryError, match='straight'):
        build_envelope(g, F)


@pytest.mark.parametrize('detect', [False, True])
def test_l_prism_uses_all_six_boundary_vertices(detect):
    L = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    g = GeometryModel()
    P = g.add_points([(x, y, 0) for x, y in L] + [(x, y, 1) for x, y in L])
    rings = [tuple(reversed(range(6))), tuple(range(6, 12))] + [(i, (i + 1) % 6, (i + 1) % 6 + 6, i + 6) for i in range(6)]
    doc = build_envelope(g, faces_from_rings(g, P, rings, detect=detect))
    assert len(doc['vertex_ids']) == 12
    assert doc['volume'] == pytest.approx(3.0, rel=1e-15)


def unit_plate_box():
    g = GeometryModel()
    P = g.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
    F = [g.add_plate([P[i] for i in r]) for r in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]]
    return g, F


def test_face_with_circular_hole_is_refused_not_closed_over():
    from anygeometry.operations import punch_hole
    g, F = unit_plate_box()
    punch_hole(g, F[1], (0.5, 0.5, 1.0), 0.25)
    assert g.faces[F[1]].holes
    # old code: the hole is ignored (corners only) and the open shell is reported closed with volume 1.0
    with pytest.raises(GeometryError, match='without holes'):
        build_envelope(g, F)


def test_face_with_straight_edged_hole_is_refused():
    from dataclasses import replace
    g, F = unit_plate_box()
    Q = g.add_points([(0.25, 0.25, 1), (0.25, 0.75, 1), (0.75, 0.75, 1), (0.75, 0.25, 1)])
    hole = []
    for a, b in zip(Q, Q[1:] + Q[:1]):
        hole.append(OrientedEdge(g.add_line(a, b), True))
    g._put_entity('face', replace(g.faces[F[1]], holes=(tuple(hole),)))
    from anygeometry import Straight
    assert all(isinstance(g.edges[item.edge].curve, Straight) for item in hole)  # refused for the hole, not a curve
    # old code: the hole is ignored and the open shell is reported closed with volume 1.0
    with pytest.raises(GeometryError, match='without holes'):
        build_envelope(g, F)


@pytest.mark.parametrize('detect', [False, True])
def test_intermediate_edge_vertex_on_mapped_and_unmapped_faces(detect):
    g = GeometryModel()
    P = g.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1), (0.5, 0, 1)])
    rings = [(0, 3, 2, 1), (4, 8, 5, 6, 7), (0, 1, 5, 8, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    F = faces_from_rings(g, P, rings, detect=detect)
    if detect:   # owner-accepted change (decision 198): same volume, the midpoint now part of the identity
        assert all(len(g.face_corner_vertices(f)) == 4 for f in F)
        assert P[8] not in g.face_corner_vertices(F[1])
    doc = build_envelope(g, F)
    assert P[8] in doc['vertex_ids'] and len(doc['vertex_ids']) == 9
    assert doc['volume'] == pytest.approx(1.0, rel=1e-15)


def _with_top_support(surface):
    from dataclasses import replace
    g, F = unit_plate_box()
    g._put_entity('face', replace(g.faces[F[1]], surface=surface, parameterization=None))
    return g, F


def _coons_top(lift):
    from anygeometry.surfaces import CoonsSurface
    side = lambda a, b: np.array([a, (np.add(a, b) / 2) + (0, 0, lift), b], float)
    return CoonsSurface(bottom=side((0, 0, 1), (1, 0, 1)), right=side((1, 0, 1), (1, 1, 1)),
                        top=side((0, 1, 1), (1, 1, 1)), left=side((0, 0, 1), (0, 1, 1)))


def test_sampled_coons_support_bulging_between_straight_trims_is_refused():
    g, F = _with_top_support(_coons_top(0.5))
    with pytest.raises(GeometryError, match='leaves the face plane'):
        build_envelope(g, F)


def test_flat_sampled_coons_support_is_accepted_unchanged():
    g, F = _with_top_support(_coons_top(0.0))
    assert build_envelope(g, F)['volume'] == build_envelope(*unit_plate_box())['volume']


def test_curved_support_with_straight_trims_is_refused():
    g, F = _with_top_support(Cylinder(np.array([0.0, 0.5, 0.0]), np.array([1.0, 0, 0]), np.array([0.0, 0, 1]), 1.0, 1.0,
                                      -0.5, 1.0))
    with pytest.raises(GeometryError, match='not provably flat'):
        build_envelope(g, F)


def test_cancellation_far_from_origin_is_refused_not_reported():
    from anygeometry import Plane
    g = GeometryModel()
    o = np.array([1e9, 1e9, 100.0])
    P = g.add_points([o, o + (13, 0, 0), o + (0, 13, 0), o + (0, 0, 1)])
    edges, F = {}, []
    for ring in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)):
        loop = []
        for a, b in zip(ring, ring[1:] + ring[:1]):
            key = tuple(sorted((a, b)))
            if key not in edges:
                edges[key] = g.add_line(P[a], P[b])
            e = g.edges[edges[key]]
            loop.append(OrientedEdge(e.id, e.start == P[a]))
        p = np.array([g.vertex_position(P[i]) for i in ring])
        F.append(g.add_face_from_loop(loop, surface=Plane(p[0], p[1] - p[0], p[2] - p[0])))
    # old code: 704.0000009536743 instead of 169/6
    with pytest.raises(GeometryError, match='exact volume'):
        build_envelope(g, F)


def test_disconnected_boundary_loop_is_refused():
    from dataclasses import replace
    g, F = unit_plate_box()
    top = g.faces[F[1]]
    first = g.edges[top.loop[0].edge]
    start = first.start if top.loop[0].forward else first.end
    far = [v for v in g.vertices if v != start and v not in {g.oriented_start_vertex(i) for i in top.loop}][0]
    diagonal = g.add_line(start, far)
    g._put_entity('face', replace(top, loop=(OrientedEdge(diagonal, True),) + tuple(top.loop[1:])))
    with pytest.raises(GeometryError, match='not continuous'):
        build_envelope(g, F)


class _BadIndex:
    def __index__(self):
        raise ValueError('not an id')


@pytest.mark.parametrize('bad', [999999, 'a', None, True, _BadIndex()])
def test_unknown_or_non_integer_face_ids_are_typed_refusals(bad):
    g, F = unit_plate_box()
    with pytest.raises(GeometryError):
        build_envelope(g, F[:-1] + [bad])


def test_fractional_face_id_is_not_truncated():
    g, F = unit_plate_box()
    with pytest.raises(GeometryError, match='not an integer'):
        build_envelope(g, [F[0] + 0.5] + F[1:])


def test_missing_boundary_edge_is_a_typed_refusal():
    from dataclasses import replace
    g, F = unit_plate_box()
    top = g.faces[F[1]]
    g._put_entity('face', replace(top, loop=(OrientedEdge(999999, True),) + tuple(top.loop[1:])))
    with pytest.raises(GeometryError, match='does not exist'):
        build_envelope(g, F)


# --- Codex round 2: certified volume, admitted supports, mapped-midpoint identity, documented limitation -------------------

def triangle_shell(points, rings):
    from anygeometry import Plane
    g = GeometryModel()
    P = g.add_points(points)
    edges, F = {}, []
    for ring in rings:
        loop = []
        for a, b in zip(ring, ring[1:] + ring[:1]):
            key = tuple(sorted((a, b)))
            if key not in edges:
                edges[key] = g.add_line(P[a], P[b])
            e = g.edges[edges[key]]
            loop.append(OrientedEdge(e.id, e.start == P[a]))
        p = np.array([g.vertex_position(P[i]) for i in ring])
        F.append(g.add_face_from_loop(loop, surface=Plane(p[0], p[1] - p[0], p[2] - p[0])))
    return g, F


def parallelepiped(a, b, c, shift=(0.0, 0.0, 0.0)):
    a, b, c, shift = (np.asarray(x, float) for x in (a, b, c, shift))
    corners = [shift + i * a + j * b + k * c for k in (-1, 1) for j in (-1, 1) for i in (-1, 1)]
    g = GeometryModel()
    P = g.add_points(corners)
    rings = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return g, [g.add_plate([P[i] for i in r]) for r in rings], (a, b, c)


SMALL_CUBE_MAIN_IDENTITY = 'c8860c3d813e4e2624ee2b12770e712ce217edca37ed6b361c21811c25cbe142'
MAPPED_MIDPOINT_MAIN_IDENTITY = '9c1c9398f82c30f26faabb6f169b977d3e62b7318afaf929df4c2660d87057da'

A = np.array([219891, 196817, 241793]) / 2**20
B = np.array([152933, 254623, 361393]) / 2**20


def exact_parallelepiped_volume(a, b, c):
    from fractions import Fraction
    m = [[Fraction(float(x)) for x in v] for v in (a, b, c)]
    det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
           + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    return 8 * abs(det)


def test_inaccurate_binary64_volume_is_refused_even_when_centroid_is_exact():
    g, F, abc = parallelepiped(A, B, 2 * A + 3 * B + np.array([0, 0, 2.0**-49]))
    # old code: 3.150788342660723e-16 reported; exact 3.3461383925438073e-16 (-5.8 %)
    with pytest.raises(GeometryError, match='exact volume'):
        build_envelope(g, F)


@pytest.mark.parametrize('shape', ['thin_parallelepiped', 'small_cube'])
def test_accurate_binary64_volume_is_kept(shape):
    if shape == 'thin_parallelepiped':
        g, F, abc = parallelepiped(A, B, 2 * A + 3 * B + np.array([0, 0, 2.0**-26]), (0.140625, 0.1171875, 0.421875))
        exact = exact_parallelepiped_volume(*abc)
    else:
        g, F, abc = parallelepiped((5e-5, 0, 0), (0, 5e-5, 0), (0, 0, 5e-5), (0.1, 0.2, 0.3))
        exact = exact_parallelepiped_volume(*abc)
    doc = build_envelope(g, F)
    from anygeometry.floating_envelope import VOLUME_RELATIVE_TOLERANCE
    assert abs(doc['volume'] - float(exact)) <= float(VOLUME_RELATIVE_TOLERANCE) * float(exact)


def test_small_cube_document_is_bit_identical_to_main():
    g, F, _ = parallelepiped((5e-5, 0, 0), (0, 5e-5, 0), (0, 0, 5e-5), (0.1, 0.2, 0.3))
    # pinned from origin/main 291d97d
    assert build_envelope(g, F)['identity'] == SMALL_CUBE_MAIN_IDENTITY


def test_plane_subclass_with_bulging_evaluator_is_refused():
    from anygeometry import Plane

    class BulgingPlane(Plane):
        def evaluate(self, u, v):
            return super().evaluate(u, v) + np.array([0, 0, 8 * u * (1 - u) * v * (1 - v)])

    g, F = _with_top_support(BulgingPlane(np.array([0.0, 0, 1]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0])))
    with pytest.raises(GeometryError, match='not provably flat'):
        build_envelope(g, F)


@pytest.mark.parametrize('size', [1e100, 1e200])
def test_overflowing_plane_basis_cannot_bypass_the_flatness_check(size):
    from anygeometry import Plane
    from dataclasses import replace
    g, F = unit_plate_box()
    with np.errstate(over='ignore'):   # Plane's own independence check overflows; not under test here
        off = Plane(np.array([0.0, 0, 0]), np.array([size, 0, 0]), np.array([0.0, size, 0]))   # z = 0; top face z = 1
    g._put_entity('face', replace(g.faces[F[1]], parameterization=off))
    with np.errstate(over='raise'):
        with pytest.raises(GeometryError, match='leaves the face plane'):
            build_envelope(g, F)


def test_sampled_coons_bulge_between_samples_is_measured_over_the_patch():
    from anygeometry.surfaces import CoonsSurface
    lift = 7.5e-10     # samples within 1e-9 of the plane, patch centre 1.5e-9 off it
    side = lambda a, b: np.array([a, (np.add(a, b) / 2) + (0, 0, lift), b], float)
    g, F = _with_top_support(CoonsSurface(bottom=side((0, 0, 1), (1, 0, 1)), right=side((1, 0, 1), (1, 1, 1)),
                                          top=side((0, 1, 1), (1, 1, 1)), left=side((0, 0, 1), (0, 1, 1))))
    with pytest.raises(GeometryError, match='leaves the face plane'):
        build_envelope(g, F)


def test_topology_backed_coons_marker_needs_a_four_sided_chart():
    from anygeometry.surfaces import CoonsSurface
    from dataclasses import replace
    g, F = triangle_shell([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])
    g._put_entity('face', replace(g.faces[F[0]], parameterization=CoonsSurface()))
    with pytest.raises(GeometryError, match='not provably flat'):
        build_envelope(g, F)


def test_mapped_midpoint_changes_identity_but_not_volume():
    g = GeometryModel()
    P = g.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1), (0.5, 0, 1)])
    rings = [(0, 3, 2, 1), (4, 8, 5, 6, 7), (0, 1, 5, 8, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    doc = build_envelope(g, faces_from_rings(g, P, rings, detect=True))
    # origin/main 291d97d: volume 0.9999999999999999, 8 vertices, identity MAPPED_MIDPOINT_MAIN_IDENTITY (decision 198)
    assert doc['volume'] == 0.9999999999999999 and len(doc['vertex_ids']) == 9
    assert doc['identity'] != MAPPED_MIDPOINT_MAIN_IDENTITY


def test_documented_limitation_self_intersecting_shell_is_not_detected():
    """Owner decision 199: face-pair intersection is outside this contract; this pins today's behaviour so a later fix
    changes it deliberately.  Two pyramids sewn on one base perimeter have crossing side sheets."""
    pts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.2, 0.2, 1), (1.5, 0.2, 2)]
    g, F = triangle_shell(pts, [(0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 1, 4), (1, 2, 4), (2, 0, 4)])
    assert build_envelope(g, F)['volume'] == pytest.approx(1 / 6, rel=1e-12)
