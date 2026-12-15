"""Partial material loops with CylinderIntersectionCurve spans (docs/PARTIAL_LOOP_CERTIFICATION.md).

The fixtures are the ANYmesher assemblies (rounded slots, saddle, pierced tube, branch window), rebuilt from
public ANYgeometry API so the geometry suite does not depend on ANYmesher."""
from math import asin, cos, pi, sin, sqrt

import numpy as np
import pytest

from anygeometry import Cylinder, GeometryError, GeometryModel, OrientedEdge, plan_intersections, trim_face
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc

CENTER = pi/8


def _oblique_shell(*, saddle=False):
    m = GeometryModel()
    pitch = pi/4
    angles = [i*pitch for i in range(8)]
    low = m.add_points([(cos(a), sin(a), .25*sin(a)) for a in angles])
    high = m.add_points([(cos(a), sin(a), 2+(2.25-sin(a)**2)**.5 if saddle else 3+.5*cos(a)) for a in angles])
    lines = [m.add_line(b, a) if i % 2 else m.add_line(a, b) for i, (a, b) in enumerate(zip(low, high))]
    faces = []
    for i, a in enumerate(angles):
        j = (i+1) % 8
        bottom = m.add_curve(low[i], low[j], EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., .25), a, pitch))
        surface = Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 5., a, pitch)
        if saddle:
            other = Cylinder((-2., 0., 2.), (1., 0., 0.), (0., 1., 0.), 1.5, 4., 0., pi)
            cut = CylinderIntersectionCurve(surface, other, a, pitch, 1)
        else:
            cut = EllipticArc((0., 0., 3.), (1., 0., .5), (0., 1., 0.), a, pitch)
        top = m.add_curve(high[i], high[j], cut)
        loop = (OrientedEdge(bottom, True), OrientedEdge(lines[j], j % 2 == 0),
                OrientedEdge(top, False), OrientedEdge(lines[i], i % 2 == 1))
        start = i % 4
        faces.append(m.add_face_from_loop(loop[start:]+loop[:start], surface=surface))
    m.add_sheet(tuple(faces))
    return m, lines


def _flipped(loop):
    return tuple(OrientedEdge(use.edge, not use.forward) for use in reversed(loop))


def _slots(specs, *, flip=False):
    m, lines = _oblique_shell()
    face = min(m.faces)
    main = m.faces[face].surface
    loops = []
    for z, length, radius in specs:
        a, b = CENTER-asin(radius), CENTER+asin(radius)
        low, high = z-length/2, z+length/2
        p, q, r, s = m.add_points([(cos(t), sin(t), h) for t, h in ((a, low), (a, high), (b, high), (b, low))])

        def cap(height, sign):
            tool = Cylinder((0., 0., height), (cos(CENTER), sin(CENTER), 0.), (-sin(CENTER), cos(CENTER), 0.),
                            radius, 2., 0., 2*pi)
            return CylinderIntersectionCurve(main, tool, a, b-a, sign, "both_sine")

        loops.append((OrientedEdge(m.add_line(q, p), False), OrientedEdge(m.add_curve(q, r, cap(high, 1)), True),
                      OrientedEdge(m.add_line(r, s), True), OrientedEdge(m.add_curve(p, s, cap(low, -1)), False)))
    trim_face(m, face, tuple(map(_flipped, loops)) if flip else tuple(loops))
    return m


LONG = [(1.6, 1., .155)]
PAIR = [(1.25, .3, .14), (1.95, .3, .14)]


def _pierced(*, flip=False):
    m, _ = _oblique_shell()
    face = min(m.faces)
    main = m.faces[face].surface
    z, radius = 1.6, .22
    a, b = CENTER-asin(radius), CENTER+asin(radius)
    axis = (cos(CENTER), sin(CENTER), 0.)
    cross = Cylinder((0., 0., z), axis, (-sin(CENTER), cos(CENTER), 0.), radius, 2., 0., 2*pi)
    p = m.add_points([(cos(t), sin(t), z+h) for t, h in ((a, 0.), (CENTER, radius), (b, 0.), (CENTER, -radius))])
    angles = [a, CENTER, b, CENTER, a]
    edges = [m.add_curve(p[i], p[(i+1) % 4], CylinderIntersectionCurve(
        main, cross, angles[i], angles[i+1]-angles[i], 1 if i < 2 else -1, "right_square" if i % 2 else "left_square"))
        for i in range(4)]
    loop = tuple(OrientedEdge(e, True) for e in edges)
    trim_face(m, face, (_flipped(loop) if flip else loop,))
    return m


def _branch_window():
    m, _ = _oblique_shell()
    face = min(m.faces)
    support = m.faces[face].surface
    tool = Cylinder((-2., 0., 1.6), (1., 0., 0.), (0., 1., 0.), .85, 4., 0., 2*pi)
    a, b = .18, .59
    p, q, r, s = m.add_points([(cos(t), sin(t), 1.6+sign*sqrt(.85**2-sin(t)**2))
                               for t, sign in ((a, -1), (a, 1), (b, 1), (b, -1))])
    edges = (m.add_line(p, q), m.add_curve(q, r, CylinderIntersectionCurve(support, tool, a, b-a, 1)),
             m.add_line(r, s), m.add_curve(s, p, CylinderIntersectionCurve(support, tool, b, a-b, -1)))
    trim_face(m, face, (tuple(OrientedEdge(e, True) for e in edges),))
    return m


def _query(model, z, angle=CENTER):
    return model.project_to_face_many(min(model.faces), [(cos(angle), sin(angle), z)])


# Hole extents on the shell (the caps are round: straight part plus the cap radius at both ends).
LONG_HOLE, PAIR_HOLES = ((.945, 2.255),), ((.96, 1.54), (1.66, 2.24))


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("specs,heights", [(LONG, (.6, 2.4)), (PAIR, (.6, 1.6, 2.4))])
def test_slot_material_membership_is_accepted_and_exact(specs, heights, flip):
    m = _slots(specs, flip=flip)
    for z in heights:
        points, uv, distance = _query(m, z)[:3]
        assert np.allclose(points[0], (cos(CENTER), sin(CENTER), z), atol=1e-12)
        assert np.allclose(uv[0], (.5, (z+1.)/5.), atol=1e-12) and distance[0] < 1e-12


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("specs,holes,heights", [(LONG, LONG_HOLE, (1.0, 1.6)),
                                                   (PAIR, PAIR_HOLES, (1.25, 1.8))])
def test_slot_interior_is_not_material(specs, holes, heights, flip):
    """A query inside an opening projects to the opening's boundary, never to itself (decisive nonzero distance)."""
    m = _slots(specs, flip=flip)
    for z in heights:
        points, _, distance = _query(m, z)[:3]
        assert distance[0] > .01
        assert not any(low+1e-6 < points[0][2] < high-1e-6 and np.isclose(points[0][1], sin(CENTER), atol=1e-6)
                       for low, high in holes)


@pytest.mark.parametrize("flip", [False, True])
def test_pierced_membership(flip):
    m = _pierced(flip=flip)
    for z in (1.0, 2.2):                                    # below and above the aperture
        points, _, distance = _query(m, z)[:3]
        assert np.allclose(points[0], (cos(CENTER), sin(CENTER), z), atol=1e-12) and distance[0] < 1e-12


@pytest.mark.parametrize("build", [lambda: _oblique_shell(saddle=True)[0], _pierced, _branch_window])
def test_closed_assembly_plans(build):
    m = build()
    before = {e: m.edges[e] for e in m.edges}
    plan = plan_intersections(m, tuple(m.faces), policy="connect")
    assert len(plan.arrangements) == 8
    assert not (plan.contacts or plan.face_contacts or plan.interior_contacts or plan.skew_contacts)
    assert before == {e: m.edges[e] for e in m.edges}      # the model is untouched: no new or duplicated edge
    assert len(m.faces) == 8
