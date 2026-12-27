"""A hole of a cut plate belongs to the piece it lies in, also when it is level with a joint of the cut.

At a joint the edges end within the joint tolerance of each other, not at one point. A ray through that gap missed the
boundary, or met it twice, so a hole could go to the wrong piece and validation confirmed it. The expected answers here
come from the plate's own dimensions or from a circle's equation, never from the code under test.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction as Q
import math
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import (ConnectionIntent, GeometryModel, IntersectionBatchPolicy, OrientedEdge, Plane,
                         apply_intersections, plan_intersections)
from anygeometry import nurbs_section_faces, plane_section_plate, section_faces
from anygeometry.errors import GeometryError
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.planar_exact import ExactPlane
from anygeometry.plane_source_reference import contains_section_loop
from anygeometry.support_curves import PlaneNurbsCurve

# ------------------------------------------------------------------------------ a plate with a hole, cut by a shell
K, X = .1, 4.031
A, B = (5.4, 0., 0.), (0., 0., 1.5)                       # y = 5.4 (1 - x/12)**2 + 1.5 (z/6)**2, 12 x 6 m, times K
SHELL = NurbsSurface(2, 2, (0.,)*3 + (1.,)*3, (0.,)*3 + (1.,)*3,
                     tuple(tuple((K*6.*i, K*(A[i] + B[j]), K*3.*j) for j in range(3)) for i in range(3)))


def cut(ring=None, first=0, backwards=False):
    """The plate between z = 0.05 and 0.55 m, cut by the shell at y > 0.239 m; its side at y > 0 is slanted."""
    model = GeometryModel()
    c = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    curves = [CurveOnSurface(SHELL, NurbsCurve(1, (0., 0., 1., 1.), (c[i], c[(i+1) % 4]))) for i in range(4)]
    v = [model.add_point(*q.exact_point(0)) for q in curves]
    model.add_face([model.add_curve(v[i], v[(i+1) % 4], q) for i, q in enumerate(curves)], surface=SHELL)
    plate = model.add_plate([model.add_point(K*X, K*y, K*z) for y, z in ((-1., .5), (2.6, .5), (3.2, 5.5), (-1., 5.5))])
    if ring is not None:
        ring = ring[first:] + ring[:first]
        points = [model.add_point(K*X, y, z) for y, z in (ring[::-1] if backwards else ring)]
        loop = tuple(OrientedEdge(e, True) for e in model.add_polyline(points, close=True))
        if backwards:
            loop = tuple(OrientedEdge(use.edge, False) for use in reversed(loop))
        model._put_entity('face', replace(model.faces[plate], holes=(loop,)))
        assert model.validate_topology() == ()
    policy = IntersectionBatchPolicy(ConnectionIntent.CONNECT)
    faces = tuple(model.handle('face', i) for i in model.faces)
    apply_intersections(model, plan_intersections(model, faces, policy=policy), policy=policy)
    return model


def plate_pieces(model):
    return [face for face in model.faces.values() if isinstance(face.surface, Plane)]


def corner_y(model, loop):
    return [float(model.vertices[model.oriented_start_vertex(use)].position[1]) for use in loop]


@pytest.fixture(scope='module')
def plain():
    return cut()


@pytest.fixture(scope='module')
def joint(plain):
    """Heights of the stored vertex and of the true curve end at the joint on the slanted side, both in metres."""
    for edge in plain.edges.values():
        if isinstance(edge.curve, PlaneNurbsCurve):
            for t, vertex in ((0., edge.start), (1., edge.end)):
                height = float(plain.vertices[vertex].position[2])
                if .06 < height < .54:
                    return height, float(edge.curve.evaluate(t)[2])
    raise AssertionError('no joint on the slanted side')


def rectangle(low, high):
    """Drawn so that edge 0 is level with ``low``; far from the cut, in the piece at y < 0.239 m."""
    return [(.01, low), (-.05, low), (-.05, high), (.01, high)]


@pytest.mark.parametrize('first,backwards', ((0, False), (1, False), (2, False), (3, False), (0, True)))
def test_a_hole_level_with_a_joint_stays_in_its_piece(joint, first, backwards):
    vertex, end = joint
    assert 0 < abs(vertex-end) < 1e-9
    level = (vertex+end)/2
    model = cut(rectangle(level, level+.01), first, backwards)
    assert model.validate_topology() == ()
    near, far = sorted(plate_pieces(model), key=lambda face: min(corner_y(model, face.loop)))
    assert min(corner_y(model, near.loop)) == pytest.approx(-.1)
    assert [sorted({round(y, 6) for y in corner_y(model, hole)}) for hole in near.holes] == [[-.05, .01]]
    assert far.holes == ()


@pytest.mark.parametrize('offset', (0., -1e-12, 1e-10, -1e-9))
def test_a_hole_near_the_level_of_a_joint_stays_in_its_piece(joint, offset):
    level = joint[0]+offset
    model = cut(rectangle(level, level-.01))
    assert model.validate_topology() == ()
    near, far = sorted(plate_pieces(model), key=lambda face: min(corner_y(model, face.loop)))
    assert (len(near.holes), len(far.holes)) == (1, 0)


SLOPES = (Q(0), Q(1, 3), Q(-2, 5), Q(7, 11))               # the ray directions of ``_contains``


def inside_polygon(point, polygon):
    x, y = point
    answer = False
    for (a, b), (c, d) in zip(polygon, polygon[1:]+polygon[:1]):
        if (b > y) != (d > y) and a+(y-b)*(c-a)/(d-b) > x:
            answer = not answer
    return answer


def distance_to(point, polygon):
    p = np.asarray(point)
    a = np.asarray(polygon)
    d = np.roll(a, -1, axis=0)-a
    t = np.clip(((p-a)*d).sum(axis=1)/(d*d).sum(axis=1), 0., 1.)
    return float(np.linalg.norm(a+t[:, None]*d-p, axis=1).min())


def test_every_ray_through_every_joint_of_the_cut_gives_the_side_of_a_dense_polygon(plain):
    """2 pieces, their joints, 4 slopes and 7 distances, against polygons of 400 points per curve."""
    asked = 0
    for face in plate_pieces(plain):
        frame = ExactPlane.from_plane(face.surface)
        dense = []
        for use in face.loop:
            edge = plain.edges[use.edge]
            ts = np.linspace(0., 1., 401)[:-1] if isinstance(edge.curve, PlaneNurbsCurve) else (0.,)
            if isinstance(edge.curve, PlaneNurbsCurve):
                points = [edge.curve.evaluate(t if use.forward else 1.-t) for t in ts]
            else:
                points = [plain.vertices[plain.oriented_start_vertex(use)].position]
            dense += [tuple(map(float, frame.uv(tuple(Q(float(x)) for x in p)))) for p in points]
        size = max(math.dist(a, b) for a in dense[::40] for b in dense[::40])
        for i, use in enumerate(face.loop):
            following = face.loop[(i+1) % len(face.loop)]
            ends = []
            for near, last in ((use, True), (following, False)):
                edge = plain.edges[near.edge]
                if isinstance(edge.curve, PlaneNurbsCurve):
                    low, high = edge.curve.end_box(int(last == near.forward))
                    ends.append(frame.uv(tuple((Q(float(a))+Q(float(b)))/2 for a, b in zip(low, high))))
                else:
                    vertex = plain.oriented_end_vertex(near) if last else plain.oriented_start_vertex(near)
                    ends.append(frame.uv(tuple(Q(float(x)) for x in plain.vertices[vertex].position)))
            middle = [(ends[0][k]+ends[1][k])/2 for k in (0, 1)]
            for slope in SLOPES:
                for step in (Q(-1, 50), Q(1, 50), Q(1, 9), Q(1, 4), Q(3, 5), Q(9, 10), Q(2)):
                    distance = step*Q(size)
                    point = middle[0]-distance, middle[1]-slope*distance
                    where = tuple(map(float, point))
                    if distance_to(where, dense) < 1e-3*size:
                        continue
                    asked += 1
                    got = plane_section_plate._contains(plain, face.loop, point, frame, lambda: None)
                    assert got == inside_polygon(where, dense), (face.id, i, slope, step)
    assert asked > 150


def test_every_chart_ray_through_every_joint_of_the_cut_shell_gives_the_side_of_a_dense_polygon(plain):
    """The shell's own pieces: the same question in the shell's chart, which places holes and answers point queries."""
    asked = 0
    for face in plain.faces.values():
        if isinstance(face.surface, Plane):
            continue
        curves = [plain.edges[use.edge].curve for use in face.loop]
        forward = [use.forward for use in face.loop]
        dense, joints = [], []
        for curve, along in zip(curves, forward):
            if isinstance(curve, PlaneNurbsCurve):
                at = lambda t: tuple(sum(side)/2 for side in curve.chart_enclosure(float(t)))
            else:
                at = lambda t: tuple(curve.pcurve.exact_point(int(t)))
            ts = np.linspace(0., 1., 401) if isinstance(curve, PlaneNurbsCurve) else (0., 1.)
            points = [at(t if along else 1.-t) for t in ts]
            dense += [tuple(map(float, p)) for p in points[:-1]]
            joints.append((points[0], points[-1]))
        for (_a, end), (start, _b) in zip(joints, joints[1:]+joints[:1]):
            middle = [(Q(a)+Q(b))/2 for a, b in zip(end, start)]
            for k in range(nurbs_section_faces._RAYS):
                direction = Q(1000+37*k), Q(377-101*k)
                for step in (.02, .3, 1.5):
                    r = Q(step)/Q(math.hypot(*map(float, direction)))
                    point = middle[0]-r*direction[0], middle[1]-r*direction[1]
                    where = tuple(map(float, point))
                    if distance_to(where, dense) < 1e-3:
                        continue
                    asked += 1
                    expected = inside_polygon(where, dense)
                    assert nurbs_section_faces.contains_chart_curves(curves, point, 1e-9, forward) is expected
                    oriented = [curve if along else curve.subcurve(1., 0.) for curve, along in zip(curves, forward)]
                    assert nurbs_section_faces.contains_chart_curves(oriented, point, 1e-9) is expected
    assert asked > 200


# ------------------------------------------------------------------ a circle in two pieces that do not quite meet
LEVEL = Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.))    # cuts z = x**2 + y**2 in the circle of radius sqrt(1/2)


def circle(cuts, gap):
    """The circle in pieces between ``cuts``, each starting ``gap`` after the end of the one before."""
    line, square = (-1., 0., 1.), (1., -1., 1.)
    bowl = NurbsSurface(2, 2, (0.,)*3 + (1.,)*3, (0.,)*3 + (1.,)*3, tuple(tuple(
        (line[i], line[j], square[i]+square[j]) for j in range(3)) for i in range(3)))
    whole = PlaneNurbsCurve.from_plane(LEVEL, bowl)
    curves = [whole.subcurve(low+gap if low else 0., high) for low, high in zip((0., *cuts), (*cuts, 1.))]
    model = SimpleNamespace(edges={i: SimpleNamespace(id=i, curve=curve) for i, curve in enumerate(curves)})
    return model, tuple(OrientedEdge(i, True) for i in model.edges), curves


def reversed_loop(loop):
    return tuple(OrientedEdge(use.edge, not use.forward) for use in reversed(loop))


GAPS = (0., 1e-13, 1e-10)
STEPS = (.05, .6, 1.6)


@pytest.mark.parametrize('gap', GAPS)
@pytest.mark.parametrize('cuts', ((.2,), (.37,), (.81,), (.125, .625)))
def test_exact_parity_through_the_joints_of_a_circle(cuts, gap):
    model, loop, curves = circle(cuts, gap)
    frame = ExactPlane.from_plane(LEVEL)
    for a, b in zip(curves, curves[1:]):
        middle = .5*(a.evaluate(1.)+b.evaluate(0.))
        for slope in SLOPES:
            for step in STEPS:
                u, v = Q(float(middle[0]))-Q(step), Q(float(middle[1]))-slope*Q(step)
                radius2 = float(u*u+v*v)
                if abs(radius2-.5) < 1e-3:
                    continue
                for uses in (loop, reversed_loop(loop)):
                    assert plane_section_plate._contains(model, uses, (u, v), frame, lambda: None) == (radius2 < .5)
                paths = tuple(SimpleNamespace(curve=curve) for curve in curves)
                assert contains_section_loop(LEVEL, paths, (u, v), 1e-9) == (radius2 < .5)


@pytest.mark.parametrize('gap', GAPS)
@pytest.mark.parametrize('cuts', ((.2,), (.37,), (.81,), (.125, .625)))
def test_the_validator_s_ray_count_through_the_joints_of_a_circle(cuts, gap):
    model, loop, curves = circle(cuts, gap)
    frame = section_faces._Frame(LEVEL, curves[0].evaluate(0.))
    for a, b in zip(curves, curves[1:]):
        middle = .5*(a.evaluate(1.)+b.evaluate(0.))
        for k in range(section_faces._RAYS):
            angle = .7390851332151607+k*math.pi*(math.sqrt(5.)-1.)
            direction = math.cos(angle)*frame.first+math.sin(angle)*frame.second
            for step in STEPS:
                point = middle-step*direction
                radius2 = float(point[0]**2+point[1]**2)
                if abs(radius2-.5) < 1e-3:
                    continue
                for uses in (loop, reversed_loop(loop)):
                    assert section_faces._inside(model, uses, point, frame, 1e-9) is (radius2 < .5)


def test_straight_edges_that_do_not_quite_meet_are_closed_at_the_joint(monkeypatch):
    """A square whose first edge ends 1e-10 below the start of the second; the point lies between the edge and the
    straight line from its start to the next edge's start."""
    ends = {0: ((Q(0), Q(0)), (Q(1), -Q(1, 10**10))), 1: ((Q(1), Q(0)), (Q(1), Q(1))),
            2: ((Q(1), Q(1)), (Q(0), Q(1))), 3: ((Q(0), Q(1)), (Q(0), Q(0)))}
    monkeypatch.setattr(plane_section_plate, '_line_endpoints', lambda _model, use, _frame: ends[use.edge])
    model = SimpleNamespace(edges={i: SimpleNamespace(curve=plane_section_plate.Straight()) for i in ends})
    loop = tuple(OrientedEdge(i, True) for i in ends)
    ask = lambda u, v: plane_section_plate._contains(model, loop, (u, v), None, lambda: None)
    assert ask(Q(1, 2), Q(1, 2)) and ask(Q(1, 2), -Q(1, 10**11))
    assert not ask(Q(1, 2), -Q(1, 10**10)) and not ask(Q(3, 2), Q(1, 2))


# ------------------------------------------------- the same gap elsewhere: inside one curve, and where a plane crosses
def closed_face(model, surface, edges, holes=()):
    """A face from ``(curve or None, start point, end point)`` per edge; consecutive edges share the start point."""
    loops = []
    for rows in (edges, *holes):
        vertices = [model.add_point(*map(float, start)) for _curve, start in rows]
        loops.append(tuple(OrientedEdge(
            model.add_line(vertices[i], vertices[(i+1) % len(rows)]) if curve is None else
            model.add_curve(vertices[i], vertices[(i+1) % len(rows)], curve), True) for i, (curve, _start) in enumerate(rows)))
    face = model.add_face_from_loop(loops[0], surface=surface)
    model._put_entity('face', replace(model.faces[face], holes=tuple(loops[1:])))
    return face


def oriented(curve, start):
    """The curve, run so that it begins at ``start``."""
    return curve if math.dist(curve.evaluate(0.), start) < 1e-6 else curve.subcurve(1., 0.)


def knotted(z):
    """The plate y < z - 1/4 - x**2, x > 0, y > -1/4 at height ``z``; its curve has a knot line at y = 0."""
    support = NurbsSurface(2, 1, (0.,)*3 + (1.,)*3, (0., 0., .25, 1., 1.), tuple(tuple(
        (u, v-.25, square+v) for v in (0., .25, 1.)) for u, square in ((0., 0.), (.5, 0.), (1., 1.))))
    plane = Plane((0., 0., z), (1., 0., 0.), (0., 1., 0.))
    top, right, corner = (0., z-.25, z), (math.sqrt(z), -.25, z), (0., -.25, z)
    model = GeometryModel()
    curve = oriented(PlaneNurbsCurve.from_plane(plane, support), top)
    face = closed_face(model, plane, ((curve, top), (None, right), (None, corner)))
    assert model.validate_topology() == ()
    return model, model.faces[face], curve


@pytest.mark.parametrize('z', (.7, math.nextafter(.7, 1.), .6, .55, .8))
def test_a_ray_between_two_pieces_of_one_curve_sees_the_curve(z):
    """The pieces meet at the knot line y = 0, at x = sqrt(z - 1/4); each stops at its own rational x beside that."""
    model, face, curve = knotted(z)
    frame = ExactPlane.from_plane(face.surface)
    root = Q(math.isqrt(int((Q(z)-Q(1, 4))*10**100)), 10**50)
    joins = {limit for arc in curve._arcs() for limit in (arc.s0, arc.s1) if abs(limit-root) < Q(1, 10**9)}
    asked = 0
    for x in joins:
        y = Q(z)-Q(1, 4)-x*x                                    # the curve's own height at that rational x
        if not y:
            continue
        middle = (x+root)/2, y/2
        for step in (Q(1, 4), Q(1, 100), Q(-1, 4), Q(-1, 100)):
            point = middle[0]-step, middle[1]
            expected = point[0] > 0 and point[1] > -Q(1, 4) and point[1] < Q(z)-Q(1, 4)-point[0]**2
            witness = tuple((value, value) for value in point)
            assert plane_section_plate._witness_inside(model, face.loop, witness, frame, lambda: None) == expected
            asked += 1
    assert asked >= 4


@pytest.mark.parametrize('z', (.7, math.nextafter(.7, 1.), .6, .55, .8))
def test_a_line_between_two_pieces_of_one_curve_meets_the_curve(z):
    from anygeometry.branch_predicates import certify_line_section, section_roots
    model, face, curve = knotted(z)
    root = Q(math.isqrt(int((Q(z)-Q(1, 4))*10**100)), 10**50)
    for x in {limit for arc in curve._arcs() for limit in (arc.s0, arc.s1) if abs(limit-root) < Q(1, 10**9)}:
        y = Q(z)-Q(1, 4)-x*x
        found = section_roots(curve, (Q(0), Q(1), Q(0)), y/2)
        assert len(found) == 1 and found[0].lower[0] <= float(root) <= found[0].upper[0]
        ends = (Q(1, 8), y/2, Q(z)), (Q(15, 16), y/2, Q(z))
        assert certify_line_section(curve, *ends, (), 1e-9) is False


@pytest.mark.parametrize('z', (.7, math.nextafter(.7, 1.), .6, .55, .8))
def test_a_chart_ray_between_two_pieces_of_one_curve_sees_the_curve(z):
    """In the chart the plate's curve is u**2 + v = z, with the knot line v = 1/4; closed by u = 0 and v = 0."""
    _model, _face, curve = knotted(z)
    root = Q(math.isqrt(int((Q(z)-Q(1, 4))*10**100)), 10**50)
    line = lambda a, b: CurveOnSurface(curve.surface, NurbsCurve(1, (0., 0., 1., 1.), (a, b)))
    top, right = ([sum(side)/2 for side in curve.chart_enclosure(t)] for t in (0., 1.))
    curves = [curve, line(tuple(map(float, right)), (0., 0.)), line((0., 0.), tuple(map(float, top)))]
    asked = 0
    for u in {limit for arc in curve._arcs() for limit in (arc.s0, arc.s1) if abs(limit-root) < Q(1, 10**9)}:
        v = Q(z)-u*u
        if v == Q(1, 4):
            continue
        for step in (Q(1, 4000), Q(1, 40000), Q(-1, 4000)):       # of the first ray's direction (1000, 377)
            point = (u+root)/2-step*1000, (v+Q(1, 4))/2-step*377
            assert nurbs_section_faces.contains_chart_curves(curves, point, 1e-9) == (point[0]**2+point[1] < Q(z))
            asked += 1
    assert asked >= 3


@pytest.mark.parametrize('gap', (1e-11, 1e-12))
def test_an_edge_through_the_joint_of_two_others_is_refused_in_the_plane(gap):
    _model, _loop, (whole,) = circle((), 0.)
    centre = np.asarray((0., 0., .5))
    start, joint, end = (whole.evaluate(t) for t in (.3, .5, .6))
    along = whole.derivative(.5)/np.linalg.norm(whole.derivative(.5))
    rows = [(whole.subcurve(.3, .5-gap), start), (whole.subcurve(.5+gap, .6), joint)]
    closed_face(GeometryModel(), LEVEL, (*rows, (None, end), (None, centre)))
    outside = centre+2.2*(start-centre)
    figure_eight = (*rows, (None, end), (None, joint-.4*(joint-centre)), (None, joint+.4*(joint-centre)), (None, outside))
    with pytest.raises(GeometryError, match='not certified clear of the joint'):
        closed_face(GeometryModel(), LEVEL, figure_eight)
    beside = joint+3e-9*along
    model = GeometryModel()
    rows = (*rows, (None, end), (None, beside-.4*(joint-centre)), (None, centre))
    closed_face(model, LEVEL, rows)                             # an edge in line with the joint but not up to it
    assert model.validate_topology() == ()


def test_an_edge_through_the_joint_of_two_others_is_refused_in_the_chart():
    """A vertical line of z = x y in two pieces with a gap at (1/2, 1/2), and a chart segment of the same loop there."""
    support = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(tuple(
        (u, v, u*v) for v in (0., 1.)) for u in (0., 1.)))
    at = lambda p: (p[0], p[1], p[0]*p[1])
    whole = oriented(PlaneNurbsCurve.from_plane(Plane((.5, 0., 0.), (0., 1., 0.), (0., 0., 1.)), support), at((.5, 0.)))
    line = lambda a, b: CurveOnSurface(support, NurbsCurve(1, (0., 0., 1., 1.), (a, b)))
    def add(first, last):
        corners = (.5, .25), (.5, .5), (.5, .75), first, last
        curves = [whole.subcurve(.25, .5-1e-10), whole.subcurve(.5+1e-10, .75)]
        curves += [line(a, b) for a, b in zip(corners[2:], corners[3:]+corners[:1])]
        model = GeometryModel()
        closed_face(model, support, [(curve, at(corner)) for curve, corner in zip(curves, corners)])
        return model.validate_topology()
    with pytest.raises(GeometryError, match='not certified clear of the joint'):
        add((.3, .625), (.9, .25))
    assert add((.9, .75), (.9, .25)) == ()
    assert add((.9, .5), (.6, .5)) == ()                        # in line with the joint but not up to it


def test_faces_that_cross_through_a_joint_are_not_certified_clear():
    """The curve y = x**2 ends at (1, 1), its vertex is stored at (1, 1 + 1e-10), and the other face lies between."""
    from anygeometry import section_audit
    delta = 1e-10
    level, height = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), 1.+delta/2
    support = NurbsSurface(2, 1, (0.,)*3 + (1.,)*3, (0., 0., 1., 1.), tuple(tuple(
        (x, y, z) for z in (-1., 1.)) for x, y in ((0., 0.), (.5, 0.), (1., 1.))))
    model = GeometryModel()
    curve = oriented(PlaneNurbsCurve.from_plane(level, support), (0., 0., 0.))
    first = closed_face(model, level, ((curve, (0., 0., 0.)), (None, (1., 1.+delta, 0.)), (None, (.5, 2., 0.)),
                                       (None, (0., height, 0.))))
    use = model.faces[first].loop
    joint, far = model.oriented_start_vertex(use[1]), model.oriented_start_vertex(use[3])
    ring = joint, model.add_point(.5, height, 1.), far, model.add_point(.5, height, -1.)
    second = model.add_face_from_loop(tuple(OrientedEdge(model.add_line(a, b), True) for a, b in zip(ring, ring[1:]+ring[:1])),
                                      surface=Plane((0., height, 0.), (1., 0., 0.), (0., 0., 1.)))
    assert model.validate_topology() == ()
    assert section_audit.plane_faces(model, first, second, 1e-6) is not True
    assert section_audit.plane_faces(model, second, first, 1e-6) is not True
    stretches = section_audit._inside_stretches(model, model.faces[first], model.faces[second],
                                                np.asarray((1., 0., 0.)), 1e-6, 0.)
    assert min(low for low, _high in stretches) == pytest.approx(0.) and max(high for _low, high in stretches) == pytest.approx(1.)


def boxes(call):
    from anygeometry.plane_nurbs import CURRENT_WORK
    from anygeometry.section_audit import Work
    work = Work()
    token = CURRENT_WORK.set(work)
    try:
        return call(), work.boxes
    finally:
        CURRENT_WORK.reset(token)


def saddle(gap, rays):
    """The chart square [1/8, 7/8]**2 of z = x y with a hole; the left side has a gap where each ray, run backwards from
    the hole's first corner (1/2, 1/2), meets it."""
    support = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(tuple(
        (u, v, u*v) for v in (0., 1.)) for u in (0., 1.)))
    at = lambda u, v: (u, v, u*v)
    side = lambda u, start: oriented(PlaneNurbsCurve.from_plane(Plane((u, 0., 0.), (0., 1., 0.), (0., 0., 1.)), support), start)
    line = lambda a, b: CurveOnSurface(support, NurbsCurve(1, (0., 0., 1., 1.), (a, b)))
    left = side(.125, at(.125, 1.))                           # runs down
    cuts = sorted(.5+.375*(377-101*k)/(1000+37*k) for k in rays)
    cuts = [1.-(1.-cut) for cut in cuts]                       # heights 1/2 - 3/8 dv/du, as parameters from the top
    stops = [.125, *cuts, .875]
    rows = [(line((.125, .125), (.875, .125)), at(.125, .125)),
            (side(.875, at(.875, 0.)).subcurve(.125, .875), at(.875, .125)),
            (line((.875, .875), (.125, .875)), at(.875, .875))]
    for i, (low, high) in enumerate(zip(stops, stops[1:])):
        rows.append((left.subcurve(low+(gap if i else 0.), high-(gap if i < len(cuts) else 0.)), at(.125, 1.-low)))
    corners = (.5, .5), (.5, .52), (.52, .52), (.52, .5)
    hole = [(line(a, b), at(*a)) for a, b in zip(corners, corners[1:]+corners[:1])]
    model = GeometryModel()
    return model, model.faces[closed_face(model, support, rows, (hole,))]


@pytest.mark.parametrize('rays,cost', ((range(1), 6), (range(nurbs_section_faces._RAYS), 20)))
def test_a_chart_ray_is_not_troubled_by_a_gap_behind_its_point(rays, cost):
    model, face = saddle(1e-10, rays)
    curves = [model.edges[use.edge].curve for use in face.loop]
    assert boxes(lambda: nurbs_section_faces.contains_chart_curves(curves, (Q(1, 2), Q(1, 2)), 1e-9)) == (True, cost)
    assert model.validate_topology() == ()


def test_two_pieces_of_a_split_curve_end_on_the_side_of_their_common_point():
    """The parabola's knot line point (sqrt(z - 1/4), 0) lies above a plane just below y = 0; the crossing reported beside
    it has an interval of its own, not that point's parameter."""
    from anygeometry.branch_predicates import curve_limit, section_roots
    _model, _face, curve = knotted(.7)
    joint, = curve.breakpoints()
    normal, offset = (Q(0), Q(1), Q(0)), -Q(8, 10**21)
    for whole in (curve, curve.subcurve(1., 0.)):
        middle, = whole.breakpoints()
        assert curve_limit(whole.subcurve(0., middle), 1, normal, offset).side == 1
        assert curve_limit(whole.subcurve(middle, 1.), 0, normal, offset).side == 1
        (root,) = section_roots(whole, normal, offset)
        low, high = root.exact[0]
        assert low < high and low <= Q(middle) <= high and high-low < Q(1, 10**12)
    assert joint == .5


def crease(low, high):
    """The section x = sqrt(0.7 - abs(y)) - c of a creased support, closed by a side at x between ``low`` and ``high``."""
    c, z = .8366600265340756, .7
    support = NurbsSurface(2, 1, (0.,)*3 + (1.,)*3, (0., 0., .5, 1., 1.), tuple(tuple(
        (u-c, v-.5, square+abs(v-.5)) for v in (0., .5, 1.)) for u, square in ((0., 0.), (.5, 0.), (1., 1.))))
    plane = Plane((0., 0., z), (1., 0., 0.), (0., 1., 0.))
    whole = PlaneNurbsCurve.from_plane(plane, support)
    ends = sorted((tuple(whole.evaluate(t)) for t in (0., 1.)), key=lambda p: -p[1])
    whole = oriented(whole, ends[0])
    corners = (.05, -.6, z), (high, -.1, z), (low, .1, z), (.05, .6, z)
    return whole, plane, [(whole, ends[0]), (None, ends[1]), *((None, corner) for corner in corners)]


def test_a_side_that_cuts_the_tip_of_a_crease_is_refused():
    """The tip is at x = sqrt(0.7) - c = -4.1254e-17 and stands 2e-20 beyond the side; both arcs stop short of the side."""
    from anygeometry.branch_predicates import section_roots
    x = -4.1253892663073444e-17
    whole, plane, rows = crease(x, x)
    assert Q(x) < Q(math.isqrt(7*10**99), 10**50)-Q(.8366600265340756)
    assert section_roots(whole, (Q(1), Q(0), Q(0)), Q(x))
    with pytest.raises(GeometryError, match='self-intersects|not certified'):
        closed_face(GeometryModel(), plane, rows)
    model = GeometryModel()
    _whole, plane, rows = crease(1e-6, 1e-6)
    closed_face(model, plane, rows)
    assert model.validate_topology() == ()


def test_a_plane_through_the_tip_of_a_crease_meets_the_curve():
    from anygeometry.branch_predicates import section_roots
    whole, _plane, _rows = crease(1e-6, 1e-6)
    (root,) = section_roots(whole, (Q(0), Q(1), Q(0)), Q(0))
    assert root.t_lo < .5 < root.t_hi and root.t_hi-root.t_lo < 1e-9


def saddle_rectangle(sides, joint, gap, hole=(), right_joint=False):
    """z = x y over [left, x] x [1/4, 3/4] in the chart, its left side in two pieces that meet at y = ``joint``."""
    support = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(tuple(
        (u, v, u*v) for v in (0., 1.)) for u in (0., 1.)))
    (left, x), at = sides, lambda p: (p[0], p[1], p[0]*p[1])
    line = lambda a, b: CurveOnSurface(support, NurbsCurve(1, (0., 0., 1., 1.), (a, b)))
    side = lambda x, y: oriented(PlaneNurbsCurve.from_plane(Plane((x, 0., 0.), (0., 1., 0.), (0., 0., 1.)), support), at((x, y)))
    up, down = side(x, 0.), side(left, 1.)
    rows = [(line((left, .25), (x, .25)), at((left, .25)))]
    rows += [(up.subcurve(.25, joint-gap), at((x, .25))), (up.subcurve(joint+gap, .75), at((x, joint)))] if right_joint else [
        (up.subcurve(.25, .75), at((x, .25)))]
    rows += [(line((x, .75), (left, .75)), at((x, .75))), (down.subcurve(.25, 1.-joint-gap), at((left, .75))),
             (down.subcurve(1.-joint+gap, .75), at((left, joint)))]
    holes = ([(line(a, b), at(a)) for a, b in zip(hole, hole[1:]+hole[:1])],) if hole else ()
    model = GeometryModel()
    return model, closed_face(model, support, rows, holes), support


def test_a_hole_that_points_at_a_joint_without_reaching_it_is_valid():
    """The lines of two of its sides pass between the ends 2e-10 apart; the sides stop 1e-11 before them."""
    model, _face, _support = saddle_rectangle((.5, .9), .5, 1e-10, [(.6, .6), (.6, .57), (.5+1e-11, .5+1e-11)])
    assert model.validate_topology() == ()


def test_the_joint_check_costs_no_boxes():
    """A hole 5.3e-10 beside a joint that closes exactly; main charges 290 boxes for this validation."""
    x = .5+5.303300858899106e-10
    model, _face, _support = saddle_rectangle((.5, .9), .5, 0., [(x, .45), (x, .55), (.65, .55), (.65, .45)])
    assert boxes(model.validate_topology) == ((), 290)


def test_a_point_between_the_ends_of_a_joint_is_not_decided():
    model, face, _support = saddle_rectangle((.5, .9), .5, 1e-10)
    curves = [model.edges[use.edge].curve for use in model.faces[face].loop]
    assert nurbs_section_faces.contains_chart_curves(curves, (Q(1, 2), Q(1, 2)), Q(0)) is None


@pytest.mark.parametrize('level,pieces', ((.4, 2), (.45, None)))
def test_a_cut_through_two_joints_is_refused_not_left_out(level, pieces):
    """The plane y = 0.45 passes between the ends of a joint on either side of the piece; main returned it uncut."""
    from anygeometry.nurbs_plane_arrangement import fragment_nurbs_plane
    from anygeometry.plane_nurbs import plane_nurbs_section
    model, face, support = saddle_rectangle((.125, .375), .45, 1e-10, right_joint=True)
    plane = Plane((0., level, 0.), (1., 0., 0.), (0., 0., 1.))
    section = plane_nurbs_section(plane, support)
    if pieces:
        assert len(fragment_nurbs_plane(model, face, plane, section)[0]) == pieces
    else:
        with pytest.raises(GeometryError, match='joint'):
            fragment_nurbs_plane(model, face, plane, section)


TIP = .7                                                     # height of the plane that cuts the crease y = abs(x)/4


def tip(corners, holes=(), parts=1, basis=1.):
    """The face over the crease y = abs(x)/4, x from left to right, closed below through ``corners``."""
    support = NurbsSurface(2, 1, (0.,)*3 + (1.,)*3, (0., 0., .5, 1., 1.), tuple(tuple(
        (v-.5, abs(v-.5)/4, square+abs(v-.5)) for v in (0., .5, 1.)) for square in (0., 0., 1.)))
    plane = Plane((0., 0., TIP), (1., 0., 0.), (0., basis, 0.))
    whole = PlaneNurbsCurve.from_plane(plane, support)
    left, right = sorted((tuple(whole.evaluate(t)) for t in (0., 1.)), key=lambda p: p[0])
    whole, model = oriented(whole, left), GeometryModel()
    pieces = [(whole, left)] if parts == 1 else [(whole.subcurve(0., .5), left), (whole.subcurve(.5, 1.), (0., 0., TIP))]
    line = lambda points: [(None, (x, y, TIP)) for x, y in points]
    return model, closed_face(model, plane, [*pieces, (None, right), *line(corners)], [line(hole) for hole in holes]), plane


BELOW = (.55, -.1), (-.55, -.1)


def test_a_line_that_touches_the_tip_of_a_crease_is_accepted_as_on_main():
    """Known limit: the side from (0.05, 0) to (-0.05, 0) touches the section y = abs(x)/4 at its tip, a contact that
    should be refused. It is accepted, as on main, because an exact touch at a root two arcs share cannot be told from
    a line that passes just beside it, and refusing both refused valid plates (the two tests below)."""
    assert boxes(tip([(.55, -.1), (.05, 0.), (-.05, 0.), (-.55, -.1)])[0].validate_topology) == ((), 340)
    assert tip([(.55, -.1), (.05, -.01), (-.05, -.01), (-.55, -.1)])[0].validate_topology() == ()
    # a line that passes between the root and the arcs' limits, but not on the segment: as many boxes as main
    beside = tip(BELOW, [[(.1, 2.**-70), (.2, 2.**-70), (.15, -.02)]])[0]
    assert boxes(beside.validate_topology) == ((), 376)


def test_a_hole_side_that_would_touch_the_tip_beyond_its_end_is_valid():
    """The hole's side y = 0 ends 1e-9 m (and 3e-25) before the tip; only its extension touches the tip."""
    from anygeometry.serialization import from_dict, to_dict
    model = tip(BELOW, [[(.1, 0.), (-.1, -.01), (1.0000000000000003e-9, 0.)]])[0]
    assert boxes(model.validate_topology) == ((), 370)
    assert boxes(from_dict(to_dict(model)).validate_topology) == ((), 370)


def test_a_line_just_below_the_tip_of_a_crease_does_not_meet_it():
    """The section is y = abs(x); the plane y = -2**-400 does not meet it, also as the side of a plate."""
    from anygeometry.branch_predicates import section_roots
    from anygeometry.bounded_cut_graph import plate_roots
    support = NurbsSurface(2, 1, (0.,)*3 + (1.,)*3, (0., 0., .5, 1., 1.), tuple(tuple(
        (v-.5, square-TIP+2*abs(v-.5), square+abs(v-.5)) for v in (0., .5, 1.)) for square in (0., 0., 1.)))
    plane = Plane((0., 0., TIP), (1., 0., 0.), (0., 1., 0.))
    whole = PlaneNurbsCurve.from_plane(plane, support)
    model = GeometryModel()
    plate = closed_face(model, plane, [(None, (x, y, TIP)) for x, y in (
        (-.25, -2.**-400), (.25, -2.**-400), (.25, .2), (-.25, .2))])
    for curve in (whole, whole.subcurve(1., 0.)):
        assert section_roots(curve, (Q(0), Q(1), Q(0)), -Q(1, 2**400)) == ()
        assert len(section_roots(curve, (Q(0), Q(1), Q(0)), Q(1, 100))) == 2
        roots = plate_roots(model, plate, plane, ExactPlane.from_plane(plane), curve, 0, lambda: None, issue_ledger=True)
        assert sorted(root.plate_edge for root in roots.rows if root.on_segment) == [3, 3]


def test_a_split_whose_plane_meets_a_trim_s_plane_at_a_knot_beyond_the_trim_works():
    """The left side runs on the section z = 0.7 + 2 y from y = -0.219 to -0.102. The cut z = 0.7 crosses that section
    at the knot y = 0, beyond the side; it enters and leaves the face through the other sides."""
    from anygeometry import MutationPolicy
    from anygeometry.nurbs_section_faces import _Chart, _center
    from anygeometry.plane_split import apply_plane_split, plan_plane_split
    support = NurbsSurface(2, 1, (0.,)*3 + (1.,)*3, (0., 0., .5, 1., 1.), tuple(tuple(
        (u-.8366600265340756, v-.5, square+abs(v-.5)) for v in (0., .5, 1.)) for u, square in ((0., 0.), (.5, 0.), (1., 1.))))
    trim = PlaneNurbsCurve.from_plane(Plane((0., 0., TIP), (1., 0., 0.), (0., 1., 2.)), support).subcurve(.125, .375)
    low, high = (tuple(map(float, _center(_Chart(support).rect(*trim.chart_enclosure(t))))) for t in (0., 1.))
    corners = high, (.96, high[1]), (.96, low[1]), low
    model = GeometryModel()
    face = closed_face(model, support, [(trim, trim.evaluate(0.)), *(
        (CurveOnSurface(support, NurbsCurve(1, (0., 0., 1., 1.), pair)), support.evaluate(*pair[0]))
        for pair in zip(corners, corners[1:]))])
    plan = plan_plane_split(model, [face], Plane((0., 0., TIP), (1., 0., 0.), (0., 1., 0.)))
    applied = apply_plane_split(model, plan, policy=MutationPolicy.IMPRINT)
    assert (len(model.faces), len(applied.trace_edges), model.validate_topology()) == (2, 1, ())


def test_a_line_that_touches_a_joint_of_a_crease_is_refused():
    """The tip of the crease is a joint of two edges now; the same touch by a straight side."""
    with pytest.raises(GeometryError, match='clear of the joint'):
        tip([(.55, -.1), (.05, 0.), (-.05, 0.), (-.55, -.1)], parts=2)
    assert tip([(.55, -.1), (.05, -1e-6), (-.05, -1e-6), (-.55, -.1)], parts=2)[0].validate_topology() == ()


def test_a_hole_with_a_corner_at_a_joint_is_refused():
    with pytest.raises(GeometryError, match='clear of the joint|not strictly inside'):
        problems = tip(BELOW, [[(0., 0.), (.05, -.05), (-.05, -.05)]], parts=2)[0].validate_topology()
        if problems:
            raise GeometryError('; '.join(problems))


@pytest.mark.parametrize('height', (0., 2.**-70, -2.**-70))
def test_a_ray_that_only_touches_the_tip_of_a_crease_is_not_lost(height):
    """From (-1/4, height) to the right: past the tip, which is no crossing or two, and out; as many boxes as main."""
    model, face, plane = tip(BELOW)
    loop, point = model.faces[face].loop, (-.25, height, TIP)
    exact = ExactPlane.from_plane(plane)
    assert boxes(lambda: plane_section_plate._contains(model, loop, exact.uv(point), exact, lambda: None)) == (True, 102)
    frame = section_faces._Frame(plane, np.array([0., 0., TIP]))
    count, cost = boxes(lambda: section_faces._crossings(
        model, loop, np.array(point), np.array([1., 0., 0.]), frame, 1e-9))
    assert (count % 2, cost) == (1, 102)


def test_a_hole_level_with_the_tip_of_a_crease_is_valid():
    """The first ray from the hole's corner touches the tip, the other three meet corners of the right side."""
    x = 133/256
    model, face, plane = tip([*((x, y) for y in (1/8, 105/2048, 55/2048, -66/2048, -.1)), (-.55, -.1)],
                             [[(-1/8, 0.), (-7/64, -1/32), (-9/64, -1/32)]], basis=.125)
    assert model.validate_topology() == ()
    exact = ExactPlane.from_plane(plane)
    assert plane_section_plate._contains(model, model.faces[face].loop, exact.uv((-1/8, 0., TIP)), exact, lambda: None)


def test_a_crossing_beside_an_arc_join_keeps_an_exact_interval():
    """A sub-curve that starts 1.9e-17 before a join: the crossing beside the join is not reported at its start alone."""
    from anygeometry.section_events import section_section_events
    support = NurbsSurface(2, 1, (0.,)*3 + (1.,)*3, (0., 0., .25, .5, 1., 1.), tuple(tuple(
        (u, v-.25, square+v) for v in (0., .25, .5, 1.)) for u, square in ((0., 0.), (.5, 0.), (1., 1.))))
    section = PlaneNurbsCurve.from_plane(Plane((0., 0., .7), (1., 0., 0.), (0., 1., 0.)), support).subcurve(1/3, 1.)
    trim = PlaneNurbsCurve.from_plane(Plane((0., -8.1699145616551e-21, 0.), (1., 0., 0.), (0., 0., 1.)), support)
    (event,) = section_section_events(section, trim)
    low, high = event.section_interval
    assert type(low) is type(high) is Q and low < high


def test_the_piece_that_closes_a_joint_belongs_to_the_boundary():
    from anygeometry.nurbs_plane_arrangement import _inside
    model, face, _support = saddle_rectangle((.5, .9), .5, 1e-10)
    loops, point = (model.faces[face].loop,), (Q(1, 2)+Q(1, 10**12), Q(1, 2))
    assert _inside(model, loops, point) is True
    assert _inside(model, loops, point, Q(1, 10**11)) is None
    assert _inside(model, loops, (Q(1, 2)+Q(1, 10**10), Q(1, 2)), Q(1, 10**11)) is True


@pytest.mark.parametrize('shift', (0., 1207959552.))
def test_the_cut_through_two_joints_does_not_depend_on_the_planes_origin(shift):
    """The plane 3 y = 2 z passes the joints at y = 4/11 and 4/9 of z = x y + 1/2; main returned the face uncut."""
    from anygeometry.nurbs_plane_arrangement import fragment_nurbs_plane
    from anygeometry.plane_nurbs import plane_nurbs_section
    support = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(tuple(
        (u, v, u*v+.5) for v in (0., 1.)) for u in (0., 1.)))
    at, gap, low, high = lambda p: (p[0], p[1], p[0]*p[1]+.5), 1e-10, 4/11, 4/9
    line = lambda a, b: CurveOnSurface(support, NurbsCurve(1, (0., 0., 1., 1.), (a, b)))
    side = lambda x, y: oriented(PlaneNurbsCurve.from_plane(Plane((x, 0., 0.), (0., 1., 0.), (0., 0., 1.)), support), at((x, y)))
    up, down = side(.375, 0.), side(.125, 1.)
    model = GeometryModel()
    face = closed_face(model, support, [
        (line((.125, .25), (.375, .25)), at((.125, .25))), (up.subcurve(.25, high-gap), at((.375, .25))),
        (up.subcurve(high+gap, .75), at((.375, high))), (line((.375, .75), (.125, .75)), at((.375, .75))),
        (down.subcurve(.25, 1.-low-gap), at((.125, .75))), (down.subcurve(1.-low+gap, .75), at((.125, low)))])
    plane = Plane((0., 2.*shift, 3.*shift), (1., 0., 0.), (0., 2., 3.))
    with pytest.raises(GeometryError, match='at their joint'):
        fragment_nurbs_plane(model, face, plane, plane_nurbs_section(plane, support))


def test_the_validator_decides_when_every_ray_passes_a_joint():
    """The circle, a small part of it replaced by its chord, with a joint 2e-10 beside each of the eight rays from the
    centre. The edges meet exactly; the hole starts at the centre."""
    _model, _loop, (whole,) = circle((), 0.)
    centre = np.asarray((0., 0., .5))
    frame = section_faces._Frame(LEVEL, whole.evaluate(0.))
    angle_at = lambda t: math.atan2(*whole.evaluate(t)[1::-1])
    turn = 1. if (angle_at(1e-6)-angle_at(0.)) % (2*math.pi) < math.pi else -1.
    cuts = []
    for k in range(section_faces._RAYS):
        angle = .7390851332151607+k*math.pi*(math.sqrt(5.)-1.)
        direction = math.cos(angle)*frame.first+math.sin(angle)*frame.second
        wanted = (turn*(math.atan2(direction[1], direction[0])-angle_at(0.))) % (2*math.pi)
        low, high = 0., 1.
        for _ in range(60):
            middle = .5*(low+high)
            low, high = (middle, high) if (turn*(angle_at(middle)-angle_at(0.))) % (2*math.pi) < wanted else (low, middle)
        cuts.append(low+1e-10)
    stops = sorted((*cuts, .447, .455))
    pieces = list(zip(stops, stops[1:]+[1.]))
    rows = [(None if low == .447 else whole.subcurve(low, high), whole.evaluate(low)) for low, high in pieces]
    rows.append((whole.subcurve(0., stops[0]), whole.evaluate(0.)))
    corners = (0., 0., .5), (0., .1, .5), (.1, .1, .5), (.1, 0., .5)
    corners = corners if turn > 0 else corners[:1]+corners[:0:-1]
    model = GeometryModel()
    closed_face(model, LEVEL, rows, ([(None, corner) for corner in corners],))
    assert model.validate_topology() == ()
    face = next(iter(model.faces.values()))
    for step in (0., 1e-3):
        assert section_faces._inside(model, face.loop, centre+step, frame, 1e-9) is True
    assert section_faces._inside(model, face.loop, centre+2., frame, 1e-9) is False
