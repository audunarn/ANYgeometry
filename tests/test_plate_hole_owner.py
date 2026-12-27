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
            boxes = [plane_section_plate._end_box(plain, use, True, frame),
                     plane_section_plate._end_box(plain, following, False, frame)]
            middle = [sum(sum(box[k]) for box in boxes)/4 for k in (0, 1)]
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
