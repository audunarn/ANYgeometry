"""Models for the tests of closed cuts (``test_closed_rings_*.py``): domes, decks and what stands beside them."""
import math
from dataclasses import replace

import numpy as np

from anygeometry import (ConnectionIntent, GeometryModel, IntersectionBatchPolicy, OrientedEdge, apply_intersections,
                         plan_intersections)
from anygeometry.entities import EntityRef
from anygeometry.exact_curves import EllipticArc
from anygeometry.face_measures import face_area_centroid
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.support_curves import PlaneNurbsCurve
from anygeometry.surfaces import Cylinder, Plane

POLICY = IntersectionBatchPolicy(ConnectionIntent.CONNECT)
SQUARE = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))


def knots(degree, count):
    return (0.,) * (degree + 1) + tuple(i / (count - degree) for i in range(1, count - degree)) + (1.,) * (degree + 1)


def places(degree, count):
    row = knots(degree, count)
    return [sum(row[i + 1:i + degree + 1]) / degree for i in range(count)]


def surface(height, degree=4, count=5, size=4., corner=(0., 0.), up=0., turn=None):
    """A surface over a square, seen from above: ``height(i, j)`` for each control point."""
    at = places(degree, count)
    place = (lambda *point: point) if turn is None else (lambda *point: tuple(map(float, np.asarray(turn[0]) @ point + turn[1])))
    return NurbsSurface(degree, degree, knots(degree, count), knots(degree, count), tuple(tuple(
        place(corner[0] + size * at[i], corner[1] + size * at[j], up + float(height(i, j))) for j in range(count))
        for i in range(count)))


def shell(height=1.6, size=4., corner=(0., 0.), up=0., uneven=0., turn=None):
    """The dome of the tests: 4 x 4 m, edges at ``up``, top about 1.2 m above them."""
    return surface(lambda i, j: height * (1 + uneven * i) if 0 < i < 4 and 0 < j < 4 else 0., 4, 5, size, corner, up, turn)


def paraboloid(top=2., size=4., turn=None):
    """z = top - k r**2 with r from the middle (2, 2): a level cut is an exact circle. The corners lie at 0, the middles of
    the edges at top / 2. Returns the surface and k."""
    k = top / (size / 2) ** 2 / 2
    # x**2 has the control values (s**2, -s**2, s**2) on -s..s in degree 2
    square = [(size / 2) ** 2 * value for value in (1., -1., 1.)]
    return surface(lambda i, j: top - k * (square[i] + square[j]), 2, 3, size, turn=turn), k


def segment(support, first, last):
    return CurveOnSurface(support, NurbsCurve(1, (0., 0., 1., 1.), (first, last)))


def loop(model, support, chart):
    corners = model.add_points([tuple(map(float, support.evaluate(*point))) for point in chart])
    return [model.add_curve(corners[i], corners[(i + 1) % len(chart)], segment(support, chart[i], chart[(i + 1) % len(chart)]))
            for i in range(len(chart))]


def patch(model, support, chart=SQUARE):
    return model.add_face(loop(model, support, chart), surface=support)


def with_hole(model, face, edges):
    """An opening: ``edges`` in the sense of the outline, stored the other way round."""
    with model.transaction():
        model._put_entity("face", replace(model.faces[face], holes=(
            *model.faces[face].holes, tuple(OrientedEdge(edge, False) for edge in reversed(edges)))))
    return face


def plate(model, *corners):
    return model.add_plate(model.add_points(corners))


def opening(model, face, *corners):
    points = model.add_points(corners)
    return with_hole(model, face, [model.add_line(points[i], points[(i + 1) % len(points)]) for i in range(len(points))])


def beam(model, *ends):
    return model.add_member([model.add_line(*model.add_points(ends))])


def circle(model, radius, z, x=0., y=0.):
    corners = model.add_points([(x + radius, y, z), (x, y + radius, z), (x - radius, y, z), (x, y - radius, z)])
    return [model.add_curve(corners[i], corners[(i + 1) % 4], EllipticArc(
        (x, y, z), (radius, 0, 0), (0, radius, 0), i * math.pi / 2, math.pi / 2)) for i in range(4)]


def pipe(model, radius, height, x=0., y=0., z=0.):
    low, high = circle(model, radius, z, x, y), circle(model, radius, z + height, x, y)
    sides = [model.add_line(model.edges[a].start, model.edges[b].start) for a, b in zip(low, high)]
    return [model.add_face_from_loop([
        OrientedEdge(low[i], True), OrientedEdge(sides[(i + 1) % 4], True), OrientedEdge(high[i], False),
        OrientedEdge(sides[i], False)], (0, 1, 2, 3), surface=Cylinder(
            (x, y, z), (0, 0, 1), (1, 0, 0), radius, height, i * math.pi / 2, math.pi / 2)) for i in range(4)]


def dome(model, **options):
    return patch(model, shell(**options))


def deck(model, z=.6, low=(-1., -1.), high=(5., 5.), slope=0.):
    (x0, y0), (x1, y1) = low, high
    return plate(model, (x0, y0, z - slope), (x1, y0, z + slope), (x1, y1, z + slope), (x0, y1, z - slope))


def far_beam(model):
    return beam(model, (22, 0, 0), (26, 0, 0))


def operands(model):
    return [model.handle("face", face) for face in sorted(model.faces)] + [
        model.handle("member", member) for member in sorted(model.members)]


def cut(model, values=None, policy=POLICY):
    plan = plan_intersections(model, operands(model) if values is None else values, policy=policy)
    return plan, apply_intersections(model, plan, policy=policy)


def area(model, face):
    return face_area_centroid(model, face)[0]


def is_ring(model, uses):
    return all(type(model.edges[use.edge].curve) is PlaneNurbsCurve for use in uses)


def sense(model, uses):
    """+1: a loop runs against the clock, seen from above."""
    x, y = np.array([model.vertex_position(model.oriented_start_vertex(use))[:2] for use in uses]).T
    return 1 if np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) > 0 else -1


def outline(model, uses):
    """A loop in words: ``("ring", height, sense)`` or its corners in order, from the smallest one on."""
    if is_ring(model, uses):
        height = np.mean([model.vertex_position(model.edges[use.edge].start)[2] for use in uses])
        return "ring", round(float(height), 6), sense(model, uses)
    points = [tuple(round(float(x), 6) + 0. for x in model.vertex_position(model.oriented_start_vertex(use))) for use in uses]
    first = points.index(min(points))
    return tuple(points[first:] + points[:first])


def users(model, faces, edges):
    """For each edge: the names of the faces that its pieces belong to, one for each use of the edge."""
    name = {item.id: key for key, face in faces.items() for item in model.resolve_ref(EntityRef("face", face))}
    return {edge: tuple(sorted(name[face] for face in model.faces_using_edge(edge) for loop in (
        model.faces[face].loop, *model.faces[face].holes) for use in loop if use.edge == edge)) for edge in edges}


def pieces(model, faces):
    """Every piece of the named faces: name, outline and openings."""
    found = []
    for name, face in faces.items():
        for item in model.resolve_ref(EntityRef("face", face)):
            stored = model.faces[item.id]
            found.append((name, outline(model, stored.loop), frozenset(outline(model, hole) for hole in stored.holes)))
    return sorted(found, key=repr)
