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


def test_intermediate_edge_vertex_is_kept_as_boundary_identity():
    g = GeometryModel()
    P = g.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1), (0.5, 0, 1)])
    rings = [(0, 3, 2, 1), (4, 8, 5, 6, 7), (0, 1, 5, 8, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    doc = build_envelope(g, faces_from_rings(g, P, rings))
    assert P[8] in doc['vertex_ids']
    assert doc['volume'] == pytest.approx(1.0, rel=1e-15)
