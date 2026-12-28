"""Rectangles round the rectangular openings of plate fields (``anygeometry.plate_openings``)."""
from dataclasses import FrozenInstanceError
from itertools import permutations
import math
import subprocess
import sys

import numpy as np
import pytest

import anygeometry as ag
from anygeometry import GeometryError, GeometryModel, plan_intersections, survey_intersections
from anygeometry.nurbs import NurbsCurve
from anygeometry.plate_fields import plate_fields, same_places
from anygeometry.plate_openings import _clear, _undecided, round_openings
from test_intersection_survey import POLICY, beam, operands, plate, ring
from test_plate_fields import codes, fields, opened, outline, tip

WAYS = {"flat": ((0, 0, 0), (1, 0, 0), (0, 1, 0)), "vertical": ((5, -3, 1), (0, 1, 0), (0, 0, 1)),
        "rotated": ((30.1, -7.3, 2.7), (2 / 3, 2 / 3, 1 / 3), (-2 / 3, 1 / 3, 2 / 3))}
FLAT = ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))


def on(way, scale=1., move=(0., 0., 0.)):
    """Places of the drawing plane of a field in the model, square to it with ``z``."""
    origin, one, two = (np.array(item, dtype=float) for item in WAYS[way])
    return lambda x, y, z=0.: tuple((origin + move + scale * (x * one + y * two + z * np.cross(one, two))).tolist())


def field(model, at=on("flat"), length=4., width=2., held=("wall",) * 4, start=0, order=1):
    """A plate with walls or members along its sides, as asked for."""
    corner = ((0, 0), (length, 0), (length, width), (0, width))
    places = [at(*place) for place in (corner[start:] + corner[:start])[::order]]; o, u, v = map(np.array, (at(0, 0), at(1, 0), at(0, 1)))
    face = model.add_face_from_loop([ag.OrientedEdge(edge, True) for edge in edges(model, list(zip(places, places[1:] + places[:1])))],
                                    surface=ag.Plane(tuple(o), unit(u - o), unit(v - o)))
    for (a, b), kind in zip(zip(corner, corner[1:] + corner[:1]), held):
        if kind == "wall":
            outline(model, (at(*a), at(*b), at(*b, -1), at(*a, -1)))
        elif kind == "member":
            beam(model, at(*a), at(*b))
        elif kind:                                                  # a plate that leans this much, in degrees
            (x, y), (u, v), out, down = a, b, math.cos(math.radians(kind)), math.sin(math.radians(kind))
            turn = (b[1] - a[1]) / math.dist(a, b), (a[0] - b[0]) / math.dist(a, b)
            outline(model, (at(*a), at(*b), at(u + out * turn[0], v + out * turn[1], -down), at(x + out * turn[0], y + out * turn[1], -down)))
    return face


def unit(vector):
    return tuple(vector / np.linalg.norm(vector))


def cut(model, face, *openings, at=on("flat"), members=False):
    """Openings ``(x, y, width, height, radius)`` from their corner; the edges of each, first its left one and then clockwise."""
    made = []
    for x, y, wide, high, r in openings:
        x2, y2, k = x + wide, y + high, r * (1 - .5 ** .5)
        steps = (((x, y + r), (x, y2 - r)), ((x, y2 - r), (x + k, y2 - k), (x + r, y2)), ((x + r, y2), (x2 - r, y2)),
                 ((x2 - r, y2), (x2 - k, y2 - k), (x2, y2 - r)), ((x2, y2 - r), (x2, y + r)), ((x2, y + r), (x2 - k, y + k), (x2 - r, y)),
                 ((x2 - r, y), (x + r, y)), ((x + r, y), (x + k, y + k), (x, y + r)))
        made.append(edges(model, [[at(*place) for place in step] for step in steps if r or len(step) == 2]))
    ag.trim_face(model, face, [[ag.OrientedEdge(edge, True) for edge in loop] for loop in made])
    if members:
        for edge in (edge for loop in made for edge in loop):
            model.add_member((edge,))
    return made


def edges(model, steps):
    """Lines and arcs through places; the same place is the same point."""
    known = {tuple(model.vertex_position(number)): number for number in model.vertices}

    def point(place):
        place = tuple(map(float, place))
        if place not in known:
            known[place] = model.add_point(*place)
        return known[place]
    return [(model.add_line if len(step) == 2 else model.add_arc)(*map(point, step)) for step in steps]


def flat(*ring_):
    """Steps round corners in the plane ``z = 0``; four numbers for a corner: an arc follows, through the last two."""
    return [[(*place, 0) for place in ((a, b[:2]) if len(a) == 2 else (a[:2], a[2:], b[:2]))] for a, b in zip(ring_, ring_[1:] + ring_[:1])]


def other(*ring_):
    return lambda model, face: opened(model, face, edges(model, flat(*ring_)))


def divided(model, face, run=plan_intersections, **options):
    """The one division of the field that a plate is in, after what holds for every division."""
    found = fields(model, run); result = round_openings(found, **options)
    assert [item.field for item in result] == [number for number, item in enumerate(found.fields) if len(item.loops) > 1]
    item, = (item for item in result if any(owner == face for owner, _cell in found.fields[item.field].cells))
    whole = found.fields[item.field]; assert (item.reason is None) == bool(item.parts) and not (item.parts and item.loops)
    for part in item.parts:
        assert (part.undecided, part.proven) == (whole.undecided, whole.proven) and part.length >= part.width > 0
        assert part.cells and set(part.cells) <= set(whole.cells) and len(part.sides) == 4
        assert [round(side.length, 9) for side in part.sides] in ([round(size, 9) for size in sizes] for sizes in (
            (part.length, part.width) * 2, (part.width, part.length) * 2))
        near = 1e-6 * whole.length
        assert all(math.dist(a.end, b.start) < near for a, b in zip(part.sides, part.sides[1:] + part.sides[:1]))
        assert all(math.dist(a.points[-1], b.points[0]) < near for a, b in zip(part.outline, part.outline[1:] + part.outline[:1]))
        for side in part.sides:
            assert side.lines and all(line.line is None or line.line in sum(whole.loops, whole.inside) for line in side.lines)
            assert math.dist(side.start, side.end) == pytest.approx(side.length)
        own = {owner for owner, _cell in part.cells}                                                # the curves of a corner stay as they are
        assert all(line.face in own for side in part.sides for line in side.lines if len(line.points) == 2)
        assert all(line.face in own for line in part.outline) and {owner for owner, _rings in part.regions} <= own
        covered = [flat_area(rings[0]) - sum(map(flat_area, rings[1:])) for _owner, rings in part.regions]
        assert min(covered) > 0 and sum(covered) == pytest.approx(area(part.outline), rel=1e-5)
    return whole, item


def area(lines):
    return flat_area([point for line in lines for point in line.points[:-1]])


def flat_area(points):
    points = np.array(points)
    return np.linalg.norm(np.cross(points - points[0], np.roll(points, -1, axis=0) - points[0]).sum(axis=0)) / 2


def sizes(parts):
    return sorted((round(part.length, 6), round(part.width, 6)) for part in parts)


def names(side):
    """What lies on a side: ``open``, or the kinds of the lines of the model."""
    return sorted({"open" if line.line is None else line.line.kind for line in side.lines})


# ---------------------------------------------------------------------- one opening
@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("radius", [0., .25])
@pytest.mark.parametrize("members", [False, True])
def test_a_field_with_an_opening_is_four_rectangles(way, radius, members):
    model, at = GeometryModel(), on(way); face = field(model, at); rim, = cut(model, face, (1, .5, 1.5, .8, radius), at=at, members=members)
    whole, found = divided(model, face); parts = found.parts
    assert found.reason is None and sizes(parts) == [(1., .8), (1.5, .8), (4., .5), (4., .7)] and all(part.proven for part in parts)
    assert sum(area(part.outline) for part in parts) == pytest.approx(area(whole.loops[0]) - area(whole.loops[1]))
    edge_kind = "joint" if members else "boundary"
    for part in parts:
        long, short = ([side for side in part.sides if abs(side.length - size) < 1e-9] for size in (part.length, part.width))
        if part.length == pytest.approx(4.):
            mine, = (side for side in long if "open" in names(side)); rest = [side for side in part.sides if side is not mine]
            assert names(mine) == sorted([edge_kind, "open"]) and all(names(side) == ["joint"] for side in rest)
            there = [line.line.edge for line in mine.lines if line.line]
            assert set(there) <= set(rim) and len(there) == (3 if radius else 1)                    # with the curves of the corners
            assert sum(math.dist(*line.points) for line in mine.lines if line.line is None) == pytest.approx(4 - 1.5)
        else:
            assert [names(side) for side in long] == [["open"]] * 2 and sorted(names(side)[0] for side in short) == sorted([edge_kind, "joint"])
            assert all(line.line is None or len(line.line.points) == 2 for line in part.outline)    # its rounded corners are drawn elsewhere
    assert {line.line.edge for part in parts for side in part.sides for line in side.lines if line.line and line.line in whole.loops[1]} == set(rim)


def test_a_piece_of_a_line_says_which_line_and_where():
    model = GeometryModel(); face = field(model, held=(None,) * 4); cut(model, face, (1, .5, 1.5, .8, 0.))
    outer = beam(model, (.25, 0, 0), (.75, 0, 0))
    whole, found = divided(model, face); part = next(part for part in found.parts if sizes([part]) == [(4., .5)])
    side = next(side for side in part.sides if any(line.line and line.line.members == (outer,) for line in side.lines))
    assert [names(side), len(side.lines)] == [["boundary", "joint"], 3]
    piece, = (line for line in side.lines if line.line.members); assert sorted(piece.points) == [(.25, 0., 0.), (.75, 0., 0.)] and piece.face == face
    beside = next(part for part in found.parts if sizes([part]) == [(1., .8)])                      # a side of it is a part of an edge
    piece, = (line for side in beside.sides for line in side.lines if line.line in whole.loops[0])
    assert math.dist(*piece.points) == pytest.approx(.8) and math.dist(*piece.line.points) == pytest.approx(2.)


# ---------------------------------------------------------------------- the main direction
ALONG, ACROSS = [(1., .8), (1.5, .8), (4., .5), (4., .7)], [(1.5, .5), (1.5, .7), (2., 1.), (2., 1.5)]


@pytest.mark.parametrize("held, wanted", [
    (("wall", "member", "wall", "member"), ACROSS), (("member", "wall", "member", "wall"), ALONG),
    (("wall", "member", "wall", "wall"), ALONG), ((None, "member", "wall", "member"), ALONG), (("member",) * 4, ALONG), (("wall",) * 4, ALONG),
    ((45, "member", 45, "member"), ACROSS), ((None,) * 4, ALONG)])
def test_the_lines_go_along_the_members_or_else_the_longer_side(held, wanted):
    model = GeometryModel(); face = field(model, held=held); cut(model, face, (1, .5, 1.5, .8, 0.))
    assert sizes(divided(model, face)[1].parts) == wanted


@pytest.mark.parametrize("held, wanted", [
    (("wall",) * 4, [(1.5, .5), (2.7, 1.5), (4., .5), (4., 1.)]), (("member", "wall") * 2, [(1., .8), (3., .5), (3., 2.7), (.8, .5)])])
def test_the_members_may_be_on_the_short_sides(held, wanted):
    model = GeometryModel(); face = field(model, length=3., width=4., held=held); cut(model, face, (1, .5, 1.5, .8, 0.))
    assert sizes(divided(model, face)[1].parts) == sorted(wanted)


@pytest.mark.parametrize("least, wanted", [(0., ACROSS), (math.radians(9), ACROSS), (math.radians(11), ALONG)])
def test_a_plate_counts_from_the_angle_that_the_caller_gives(least, wanted):
    model = GeometryModel(); face = field(model, held=(10, "member", 10, "member")); cut(model, face, (1, .5, 1.5, .8, 0.))
    assert sizes(divided(model, face, least_angle=least)[1].parts) == wanted


def test_a_square_is_divided_along_its_first_side():
    model = GeometryModel(); face = field(model, length=2., width=2.); cut(model, face, (.5, .6, 1., .8, 0.))
    whole, found = divided(model, face); first = whole.sides[0]
    long = next(side for part in found.parts for side in part.sides if side.length == pytest.approx(2.) and "open" in names(side))
    assert abs(np.dot(np.subtract(long.end, long.start), np.subtract(first.end, first.start))) == pytest.approx(4.)


# ---------------------------------------------------------------------- several openings
@pytest.mark.parametrize("openings, wanted", [
    # beside each other, at different heights: a line stops at the other opening
    (((.5, .4, 1, .8, .1), (2.5, .9, 1, .7, .1)), [(4., .4), (4., .4), (.8, .5), (2.5, .5), (1., .3), (.7, .5), (2.5, .4)]),
    # their edges line up: one line, and three parts between
    (((.5, .5, 1, 1, .1), (2.5, .5, 1, 1, .1)), [(1., .5), (1., .5), (1., 1.), (4., .5), (4., .5)]),
    # one edge lines up
    (((.5, .5, 1, 1, 0.), (2.5, .5, 1, .6, 0.)), [(4., .5), (4., .5), (1., .5), (1., .6), (.6, .5), (2.5, .4)]),
    # over each other
    (((1, .3, 1, .4, .1), (1, 1.2, 1, .4, .1)), [(1., .4), (1., .4), (2., .4), (2., .4), (4., .3), (4., .4), (4., .5)]),
    # the lines of the left one end at the other: where its corner begins, on its edge, and in the middle of its corner
    (((.5, .5, 1, .5, 0.), (2.5, .3, 1, 1.4, .2)), [(4., .3), (4., .3), (2.5, .2), (2.5, .7), (.5, .5), (1., .5), (1.4, .5)]),
    (((.5, .5, 1, .5, .1), (2.5, .3, 1, 1.4, .35)), [(4., .3), (4., .3), (2.5, .2), (2.5, .7), (.5, .5), (1., .5), (1.4, .5)])])
def test_two_openings_in_one_field(openings, wanted):
    model = GeometryModel(); face = field(model); cut(model, face, *openings); whole, found = divided(model, face)
    assert sizes(found.parts) == sorted(wanted)
    assert sum(part.length * part.width for part in found.parts) == pytest.approx(8 - sum(w * h for _x, _y, w, h, _r in openings))
    assert sum(area(part.outline) for part in found.parts) == pytest.approx(area(whole.loops[0]) - sum(map(area, whole.loops[1:])))


# ---------------------------------------------------------------------- fields that are not divided
@pytest.mark.parametrize("radius, reason", [(3., None), (5., None), (5.01, "other_opening"), (8., "other_opening")])
@pytest.mark.parametrize("seam", [False, True])
def test_large_corners_across_from_each_other(radius, reason, seam):
    """A leaf of 10 x 10 m. When its two round corners are in one place, the plate beside them is in no rectangle of one part."""
    model = GeometryModel(); low, high = 5., 15.; r, k = radius, radius * (1 - .5 ** .5)
    top = 17 if seam else 22; low_, right, joint, left = edges(model, [(a, b) for a, b in zip(
        ((0, 0, 0), (30, 0, 0), (30, top, 0), (0, top, 0)), ((30, 0, 0), (30, top, 0), (0, top, 0), (0, 0, 0)))])
    face = model.add_face_from_loop([ag.OrientedEdge(edge, True) for edge in (low_, right, joint, left)], surface=FLAT)
    if seam:
        rest = edges(model, [((30, 17, 0), (30, 22, 0)), ((30, 22, 0), (0, 22, 0)), ((0, 22, 0), (0, 17, 0))])
        model.add_face_from_loop([ag.OrientedEdge(joint, False), *(ag.OrientedEdge(edge, True) for edge in rest)], surface=FLAT)
    rim = edges(model, [[(*at, 0) for at in step] for step in (
        ((low, high), (low, low + r)), ((low, low + r), (low + k, low + k), (low + r, low)), ((low + r, low), (high, low)),
        ((high, low), (high, high - r)), ((high, high - r), (high - k, high - k), (high - r, high)), ((high - r, high), (low, high)))])
    ag.trim_face(model, face, [[ag.OrientedEdge(edge, True) for edge in rim]])
    beam(model, (12.8, 12.8, 0), (12.8, 12.8, 3)); _whole, found = divided(model, face)
    assert found.reason == reason and len(found.parts) == (0 if reason else 4)
    if not reason:
        assert sum(area(part.outline) for part in found.parts) == pytest.approx(30 * 22 - 100 + 2 * (1 - math.pi / 4) * r * r, rel=1e-3)


def with_an_end(*ends):
    def made(model, face):
        cut(model, face, (1, .5, 1.5, .8, .25)); beam(model, *ends)
    return made


def with_a_wall(model, face):
    cut(model, face, (1, .5, 1.5, .8, 0.)); plate(model, (3.5, .9, 0), (-1, 0, 0), (0, 0, 1))


def circle(x, y, r):
    k = r * .5 ** .5
    return (x + r, y, x + k, y + k), (x, y + r, x - k, y + k), (x - r, y, x - k, y - k), (x, y - r, x + k, y - k)


def with_a_round_one(model, face):
    ag.trim_face(model, face, [[ag.OrientedEdge(edge, True) for edge in edges(model, flat(*ring_))] for ring_ in (
        ((.5, .5), (.5, 1.3), (1.5, 1.3), (1.5, .5)), circle(3, 1, .4))])


@pytest.mark.parametrize("opening, reason", [
    (other(*circle(2, 1, .5)), "other_opening"), (other((1, 1), (2, .5), (3, 1), (2, 1.5)), "other_opening"),   # round, oblique
    (other((1, .6), (1, 1.4), (1.2, 1.6), (3, 1.6), (3, .6)), "other_opening"),                                 # a corner cut off
    (other((1, .5), (1, 1.2, 1.2121320, 1.2878680), (1.3, 1.5), (3, 1.5), (3, .5)), "other_opening"),           # that bulges inwards
    (other((1, .5, .75, .75), (1, 1), (3, 1, 3.25, .75), (3, .5)), "other_opening"),                            # two straight sides only
    (other((1, .5), (1, 1.5), (2, 1.5), (2, 1), (3, 1), (3, .5)), "other_opening"),                             # an L
    (with_an_end((2.5, .9, 0), (3.5, .9, 0)), "line_at_opening"), (with_an_end((.5, .9, 0), (3.5, .9, 0)), "line_at_opening"),
    (with_a_wall, "line_at_opening"), (with_a_round_one, "other_opening")])
def test_any_other_opening_leaves_the_field_whole(opening, reason):
    model = GeometryModel(); face = field(model); opening(model, face); whole, found = divided(model, face)
    assert (found.parts, found.reason) == ((), reason) and found.loops and 0 not in found.loops and whole.shape == "rectangle"


@pytest.mark.parametrize("openings, loops", [
    (((.5, .5, 1, 1, .3), (1.5 + 1e-7, 1.5 + 1e-7, 1, .3, .1)), (1, 2)),            # their corners, rounded away from each other
    (((1e-7, .5, 1, 1, .3),), (0, 1))])                                             # as close to the outline
def test_rectangles_that_touch(openings, loops):
    model = GeometryModel(); face = field(model); cut(model, face, *openings); _whole, found = divided(model, face)
    assert (found.parts, found.reason, found.loops) == ((), "openings_touch", loops)


def test_a_field_that_is_no_rectangle_or_not_flat_or_not_known():
    model = GeometryModel(); face = outline(model, ((0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 2, 0))); cut(model, face, (1, .5, 1.5, .8, 0.))
    assert divided(model, face)[1].reason == "not_a_rectangle"
    model = GeometryModel(); pipe = model.extrude(ring(model, 1., 0.), (0, 0, 2)); whole, found = divided(model, pipe[0])
    assert found.reason == "curved_field" and whole.curved and len(whole.loops) == 2
    model = GeometryModel(); x, z, slope, strips = 0., 0., 0., []
    for _ in range(4):                                                              # each is in one plane with the next
        strips.append(outline(model, ((x, 0, z), (x + 1, 0, z + slope), (x + 1, 2, z + slope), (x, 2, z))))
        x, z, slope = x + 1, z + slope, slope + 8e-8
    cut(model, strips[0], (.2, .5, .5, 1, 0.)); whole, found = divided(model, strips[0])
    assert codes(whole) == ["not_one_plane"] and found.reason == "undecided_field"


# ---------------------------------------------------------------------- what ends inside
@pytest.mark.parametrize("start, end, there", [
    ((3, 1, 0), (3.5, 1.1, 0), [(1.5, .8)]), ((3, 1, 0), (3.5, 1.6, 0), [(1.5, .8), (4., .7)]),         # within one, and over a line
    ((3, 1.3, 0), (3.5, 1.3, 0), []), ((3, 0, 0), (3, .3, 0), [(4., .5)]),                              # on a line; from the outline
    ((3, 1, 0), (3, 1.3, 0), [(1.5, .8)])])                                                             # up to a line
def test_a_line_that_ends_inside_is_in_the_parts_that_it_reaches(start, end, there):
    model = GeometryModel(); face = field(model); cut(model, face, (1, .5, 1.5, .8, .25)); member = beam(model, start, end)
    _whole, found = divided(model, face)
    assert len(found.parts) == 4 and sizes(part for part in found.parts if part.inside) == there
    assert {line.members for part in found.parts for line in part.inside} == ({(member,)} if there else set())


def test_a_line_that_ends_inside_can_lie_on_a_side():
    model = GeometryModel(); face = field(model); cut(model, face, (1, .5, 1.5, .8, .25)); member = beam(model, (3, 1.3, 0), (3.5, 1.3, 0))
    _whole, found = divided(model, face); wide = [part for part in found.parts if sizes([part]) in ([(1.5, .8)], [(4., .7)])]
    for part in wide:
        side = next(side for side in part.sides for line in side.lines if line.line and line.line.members)
        beyond = [line for line in side.lines if min(x for x, *_rest in line.points) > 2.4]
        assert sorted((*sorted(x for x, *_rest in line.points), line.line.members if line.line else None) for line in beyond) == [
            (2.5, 3., None), (3., 3.5, (member,)), (3.5, 4., None)]
        assert {line.points for line in beyond} <= {line.points for line in part.outline} and not part.inside


def spline(model, start, *middle_and_end, nurbs=False):
    """The edge of a spline through its ends, with control points between them. The planner cuts plates with a Bezier curve only."""
    first, *middle, last = (tuple(map(float, place)) for place in (start, *middle_and_end))
    points = {tuple(model.vertex_position(number)): number for number in model.vertices}
    ends = [points[place] if place in points else model.add_point(*place) for place in (first, last)]
    if not nurbs:
        return model.add_spline(ends[0], [model.add_point(*place) for place in middle], ends[1])
    knots = (0,) * (len(middle) + 2) + (1,) * (len(middle) + 2)
    return model.add_curve(*ends, NurbsCurve(len(middle) + 1, knots, (first, *middle, last)))


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("middle", [(3.25,), (3.1,), (3.4, 3.1)])
@pytest.mark.parametrize("back", [False, True])
def test_a_straight_spline_that_ends_inside_can_lie_on_a_side(way, middle, back):
    at = on(way); model = GeometryModel(); face = field(model, at, held=(None,) * 4); cut(model, face, (1, .5, 1.5, .8, .25), at=at)
    places = [at(x, 1.3) for x in (3, *middle, 3.5)]; member = model.add_member((spline(model, *places[::-1 if back else 1]),))
    _whole, found = divided(model, face); there = []
    assert len(found.parts) == 4 and not any(part.inside for part in found.parts)
    for part in found.parts:
        there += [line for side in part.sides for line in side.lines if line.line and line.line.members == (member,)]
    assert [math.dist(*line.points) for line in there] == pytest.approx([.5, .5])


@pytest.mark.parametrize("bow, inside", [(1e-9, 0), (.01, 2)])
def test_a_spline_that_leaves_the_side_ends_inside(bow, inside):
    model = GeometryModel(); face = field(model, held=(None,) * 4); cut(model, face, (1, .5, 1.5, .8, .25))
    model.add_member((spline(model, (3, 1.3, 0), (3.2, 1.3 + bow, 0), (3.3, 1.3 - bow, 0), (3.5, 1.3, 0)),)); _whole, found = divided(model, face)
    assert sum(bool(part.inside) for part in found.parts) == inside


@pytest.mark.parametrize("nurbs", [False, True])
@pytest.mark.parametrize("number", range(4))
@pytest.mark.parametrize("bow, reason", [(0., None), (1e-9, None), (.01, "other_opening")])
def test_an_opening_with_a_straight_spline_as_an_edge(number, bow, reason, nurbs):
    corner = [(1., .5), (2.5, .5), (2.5, 1.3), (1., 1.3)]; found = []
    for bent in (True, False):
        model = GeometryModel(); face = field(model, held=(None,) * 4)
        steps = [((*a, 0.), (*b, 0.)) for a, b in zip(corner, corner[1:] + corner[:1])]
        if bent:
            a, b = steps[number]; side = [.4 * x + .6 * y for x, y in zip(a, b)]; side[1 - number % 2] += bow
            curve = spline(model, a, side, b, nurbs=nurbs)
            rim = [curve if step == steps[number] else edges(model, [step])[0] for step in steps]
        else:
            rim = edges(model, steps)
        opened(model, face, rim); found.append(divided(model, face)[1])
    assert found[0].reason == reason
    if reason is None:
        assert [(part.length, part.width) for part in found[0].parts] == pytest.approx([(part.length, part.width) for part in found[1].parts])
        one, two = ([len(side.lines) for part in item.parts for side in part.sides] for item in found)
        assert one == two


@pytest.mark.parametrize("place, radius, there", [
    ((3, 1), .25, [(1.5, .8)]), ((3, .5), 0., [(1.5, .8), (4., .5)]), ((1.03, .53), .25, [(4., .5)])])  # the last in a rounded corner
def test_a_contact_is_in_the_parts_that_it_reaches(place, radius, there):
    model = GeometryModel(); face = field(model); cut(model, face, (1, .5, 1.5, .8, radius)); post = beam(model, (*place, 0), (*place, -.5))
    _whole, found = divided(model, face)
    assert len(found.parts) == 4 and sizes(part for part in found.parts if part.contacts) == there
    assert {contact.members for part in found.parts for contact in part.contacts} == {(post,)}


# ---------------------------------------------------------------------- what a curve does between its points
CORNER = (1., 1.3), (1.2, 1.5)          # of the opening (1, .5) to (3, 1.5): the curve goes from one to the other


@pytest.mark.parametrize("bend, reason", [
    ((1.05, 1.45), None), ((1.1, 1.4), None), ((1.12, 1.38), "other_opening"), ((.95, 1.47), "other_opening"),
    ((1.03, 1.57), "other_opening"), ((.9998259, 1.4), "other_opening")])                               # the last by a thousandth of a mm
def test_a_short_bend_of_a_rounded_corner_counts(bend, reason):
    """The rest of the curve is a little outside the chord, and only its middle point is on the bend."""
    model = GeometryModel(); face = field(model, held=(None,) * 4); (a, b), (c, d) = CORNER
    along = lambda part: (a + part * (c - a) - .01, b + part * (d - b) + .01, 0)                        # noqa: E731
    controls = ((a, b, 0), along(.1), along(.4), (*bend, 0), along(.6), along(.9), (c, d, 0))
    points = [model.add_point(*place) for place in (controls[0], controls[-1], (3, 1.5, 0), (3, .5, 0), (1, .5, 0))]
    curve = NurbsCurve(3, (0, 0, 0, 0, .499, .5, .501, 1, 1, 1, 1), controls)
    opened(model, face, [model.add_curve(*points[:2], curve), *(model.add_line(*pair) for pair in zip(points[1:], points[2:] + points[:1]))])
    _whole, found = divided(model, face)
    assert found.reason == reason and len(found.parts) == (0 if reason else 4)


@pytest.mark.parametrize("deep, reason", [(.65, None), (.75, "line_at_opening")])
def test_a_curved_member_that_reaches_the_opening(deep, reason):
    model = GeometryModel(); face = field(model, held=(None,) * 4); cut(model, face, (1, .7, 1.5, .8, 0.))
    arc, = edges(model, [((.8, .4, 0), (1.75, deep, 0), (2.7, .4, 0))]); model.add_member([arc]); whole, found = divided(model, face)
    assert {len(line.points) for line in whole.inside} == {17} and found.reason == reason
    if not reason:
        assert sizes(part for part in found.parts if part.inside) == [(4., .7)] and len(found.parts) == 4


@pytest.mark.parametrize("deep, clear", [(.69, True), (.75, False)])
def test_a_short_bend_into_a_rectangle_is_found(deep, clear):
    curve = NurbsCurve(1, (0, 0, .5005, .501, .5015, 1, 1), ((.8, .4, 0), (1.7, .4, 0), (1.701, deep, 0), (1.702, .4, 0), (2.7, .4, 0)))
    assert (_undecided(curve, 0., _clear(((1., 2.5), (.7, 1.5)), 1e-7), 1e-7) == []) == clear


# ---------------------------------------------------------------------- several plates, and what is not known
def two_plates(model, seam, middle=None):
    """The 4 x 2 m field of two plates that meet right of the opening: along a line, or an arc through ``middle``."""
    low, high = (seam, 0, 0), (seam, 2, 0); joint, = edges(model, [(low, high) if middle is None else (low, middle, high)])
    left = edges(model, [((0, 0, 0), low), (high, (0, 2, 0)), ((0, 2, 0), (0, 0, 0))])
    right = edges(model, [(low, (4, 0, 0)), ((4, 0, 0), (4, 2, 0)), ((4, 2, 0), high)])
    return (model.add_face_from_loop([ag.OrientedEdge(edge, True) for edge in (left[0], joint, *left[1:])], surface=FLAT),
            model.add_face_from_loop([*(ag.OrientedEdge(edge, True) for edge in right), ag.OrientedEdge(joint, False)], surface=FLAT))


@pytest.mark.parametrize("middle", [None, (3.2, 1, 0)])
def test_an_open_line_is_cut_where_the_next_plate_begins(middle):
    model = GeometryModel(); left, right = two_plates(model, 3., middle); cut(model, left, (1, .5, 1.5, .8, .25)); whole, found = divided(model, left)
    assert len({face for face, _cell in whole.cells}) == 2 and sizes(found.parts) == ALONG
    assert {tuple(sorted({face for face, _cell in part.cells})) for part in found.parts} == {(left,), (left, right)}
    assert [{face for face, _cell in part.cells} for part in found.parts if part.length == pytest.approx(1.)] == [{left}]
    radius = (.2 ** 2 + 1) / .4 if middle else None
    for part in found.parts:
        for line in (line for side in part.sides for line in side.lines if line.line is None):
            (x, y, _), (u, v, _) = sorted(line.points); seam = 3. if middle is None else 3.2 - radius + math.sqrt(radius ** 2 - (y - 1) ** 2)
            assert line.face == (left if (x + u) / 2 < seam else right) and y == v and not x + 1e-6 < seam < u - 1e-6
            assert not 2.6 < x < 3.5 or x == pytest.approx(seam, abs=1e-6)


@pytest.mark.parametrize("bent", [False, True])
def test_a_seam_along_an_open_line_can_be_a_straight_spline(bent):
    """The seam goes on in line with the upper edge of the opening, to the right of it."""
    model = GeometryModel(); steps = [((2.5, 1.3, 0), (4, 1.3, 0)), ((4, 1.3, 0), (4, 2, 0)), ((4, 2, 0), (2.5, 2, 0)), ((2.5, 2, 0), (2.5, 1.3, 0))]
    seam = spline(model, steps[0][0], (3.1, 1.3, 0), steps[0][1]) if bent else edges(model, steps[:1])[0]
    rest = edges(model, [((2.5, 1.3, 0), (2.5, 0, 0)), ((2.5, 0, 0), (4, 0, 0)), ((4, 0, 0), (4, 1.3, 0))])
    corner = model.add_face_from_loop([ag.OrientedEdge(edge, True) for edge in (seam, *edges(model, steps[1:]))], surface=FLAT)
    low = model.add_face_from_loop([*(ag.OrientedEdge(edge, True) for edge in rest), ag.OrientedEdge(seam, False)], surface=FLAT)
    left = outline(model, ((0, 0, 0), (2.5, 0, 0), (2.5, 2, 0), (0, 2, 0))); cut(model, left, (1, .5, 1, .8, 0.)); whole, found = divided(model, left)
    assert {face for face, _cell in whole.cells} == {left, low, corner} and found.reason is None and sizes(found.parts) == [
        (1., .8), (2., .8), (4., .5), (4., .7)]


@pytest.mark.parametrize("tilt", [0., 3e-8, -9.5e-8, 9.5e-8])
@pytest.mark.parametrize("bend", [.45, -.25])
def test_a_field_that_is_not_quite_flat_has_the_right_plates_beside_a_curved_seam(tilt, bend):
    """The left one of three plates leans by less than what makes two planes; the seam of the two others is an arc."""
    model = GeometryModel(); sag, x = -8 * tilt, 8.3
    low, high, joint = (8, 0, 0), (8, 4, 0), (8.3 + bend, 2, 0); radius = (bend ** 2 + 4) / (2 * abs(bend))
    arc, = edges(model, [((x, 0, 0), joint, (x, 4, 0))]); left = outline(model, ((0, 0, sag), low, high, (0, 4, sag)))
    around = edges(model, [((x, 4, 0), high), (high, low), (low, (x, 0, 0))])
    middle = model.add_face_from_loop([ag.OrientedEdge(edge, True) for edge in (arc, *around)], surface=FLAT)
    around = edges(model, [((x, 0, 0), (10, 0, 0)), ((10, 0, 0), (10, 4, 0)), ((10, 4, 0), (x, 4, 0))])
    right = model.add_face_from_loop([*(ag.OrientedEdge(edge, True) for edge in around), ag.OrientedEdge(arc, False)], surface=FLAT)
    seam = lambda y: x + math.copysign(math.sqrt(radius ** 2 - (y - 2) ** 2) - radius + abs(bend), bend)                            # noqa: E731
    box_ = (8.07, 1.3, .39, 1.4) if bend > 0 else (8.01, 1.3, .02, 1.4)
    cut(model, middle, (*box_, 0.)); whole, found = divided(model, middle)
    assert {face for face, _cell in whole.cells} == {left, middle, right} and found.reason is None and len(found.parts) == 4
    for part in found.parts:
        for line in (line for side in part.sides for line in side.lines if line.line is None):
            (a, y, _), (b, _, _) = sorted(line.points); at = seam(y)
            assert line.face == (left if (a + b) / 2 < 8 else middle if (a + b) / 2 < at else right)
            assert not a + 1e-6 < 8 < b - 1e-6 and not a + 1e-6 < at < b - 1e-6


@pytest.mark.parametrize("tilt", [0., 9.5e-8])
def test_a_part_does_not_have_a_plate_that_it_never_enters(tilt):
    model = GeometryModel(); arc, = edges(model, [((8.3, 0, 0), (8.75, 2, 0), (8.3, 4, 0))]); left = outline(model, (
        (0, 0, -8 * tilt), (8, 0, 0), (8, 4, 0), (0, 4, -8 * tilt)))
    middle = model.add_face_from_loop([ag.OrientedEdge(edge, True) for edge in (arc, *edges(model, [
        ((8.3, 4, 0), (8, 4, 0)), ((8, 4, 0), (8, 0, 0)), ((8, 0, 0), (8.3, 0, 0))]))], surface=FLAT)
    right = model.add_face_from_loop([*(ag.OrientedEdge(edge, True) for edge in edges(model, [
        ((8.3, 0, 0), (10, 0, 0)), ((10, 0, 0), (10, 4, 0)), ((10, 4, 0), (8.3, 4, 0))])), ag.OrientedEdge(arc, False)], surface=FLAT)
    cut(model, middle, (8.06, 1.3, .33, 1.4, 0.), (8.47, 1.3, .18, 1.4, 0.)); _whole, found = divided(model, middle)
    web, = (part for part in found.parts if part.width == pytest.approx(.08))
    assert left and right and {face for face, _cell in web.cells} == {middle} and {face for face, _rings in web.regions} == {middle}


def test_a_seam_that_lies_on_an_open_line_names_one_of_its_plates():
    model = GeometryModel(); low, high = (outline(model, ((0, a, 0), (4, a, 0), (4, b, 0), (0, b, 0))) for a, b in ((0, .5), (.5, 2)))
    cut(model, high, (1, .5 + 1e-3, 1.5, .8, 0.)); whole, found = divided(model, low); assert len(whole.cells) == 2
    assert sorted((*sizes([part]), len({face for face, _cell in part.cells})) for part in found.parts) == [
        ((1., .8), 1), ((1.5, .8), 1), ((4., .501), 2), ((4., .699), 1)]


def test_an_open_line_along_a_seam_names_one_of_the_two_plates():
    model = GeometryModel(); left = [outline(model, ((0, a, 0), (1, a, 0), (1, b, 0), (0, b, 0))) for a, b in ((0, .5), (.5, 2))]
    right = plate(model, (1, 0, 0), (3, 0, 0), (0, 2, 0)); cut(model, right, (1.5, .5, 1, 1, 0.)); whole, found = divided(model, right)
    assert len(whole.cells) == 3 and sizes(found.parts) == [(1.5, 1.), (1.5, 1.), (4., .5), (4., .5)]
    for part in found.parts:
        for line in (line for line in part.outline if line.line is None and max(x for x, *_rest in line.points) <= 1.5):
            assert line.face == right if min(x for x, *_rest in line.points) >= 1. else line.face in left


def test_doubts_about_one_plate_hold_for_every_part():
    model = GeometryModel(); left, right = two_plates(model, 3.); cut(model, left, (1, .5, 1.5, .8, .25))
    lying = plate(model, (3.5, .2, 0), (.2, 0, 0), (0, .2, 0)); _whole, found = divided(model, right, survey_intersections)
    assert found.parts and lying
    for part in found.parts:
        assert not part.proven and [(doubt.code, doubt.face) for doubt in part.undecided] == [("refused_crossing", right)]


def test_a_survey_proves_nothing():
    model = GeometryModel(); face = field(model); cut(model, face, (1, .5, 1.5, .8, .25)); _whole, plan = divided(model, face)
    _whole, survey = divided(model, face, survey_intersections)
    assert [part.outline for part in plan.parts] == [part.outline for part in survey.parts] and not any(part.proven for part in survey.parts)


def test_a_large_plate_beside_it_does_not_make_the_places_of_a_small_one_coarser():
    model = GeometryModel(tolerance=ag.TolerancePolicy(relative_length=1e-5))       # places on the large plate: 10 mm
    small = outline(model, ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))); outline(model, ((1, 0, 0), (101, 0, 0), (101, 1, 0), (1, 1, 0)))
    cut(model, small, (.1, .3, .2, .4, 0.), (.6, .302, .2, .4, 0.)); _whole, found = divided(model, small)
    assert sorted(round(part.width, 6) for part in found.parts).count(.002) == 2    # between the edges of the two


# ---------------------------------------------------------------------- closer together than one place
def coarse(*openings, beams=(), order=1):
    """A 12 x 8 m plate, where a place is 1.44 mm wide."""
    model = GeometryModel(tolerance=ag.TolerancePolicy(relative_length=1e-5)); face = field(model, length=12., width=8., held=(None,) * 4)
    cut(model, face, *openings); made = {}
    for start, end in beams[::order]:
        made[start, end] = beam(model, (*start, 0), (*end, 0))
    whole, found = divided(model, face); assert whole.shape == "rectangle"
    return found, made


def along(part, member):
    return [line for side in part.sides for line in side.lines if line.line and member in line.line.members]


@pytest.mark.parametrize("order", [1, -1])
def test_two_members_at_one_place_are_both_on_the_side(order):
    found, made = coarse((1, 2, 4, 2, 0.), beams=(((6, 4), (9, 4)), ((6, 4.0011), (9, 4.0011))), order=order)
    beside = [part for part in found.parts if any(along(part, member) for member in made.values())]
    assert len(beside) == 2 and not any(part.inside for part in found.parts)
    assert all(len(along(part, member)) == 1 for part in beside for member in made.values())


def test_a_member_on_the_side_of_a_narrow_part_is_not_inside_it():
    found, made = coarse((1, 2, 4, 2, 0.), (1, 4.003, 4, 2, 0.), beams=(((6, 4.0011), (9, 4.0011)),)); member, = made.values()
    strip, = (part for part in found.parts if part.width == pytest.approx(.003))
    assert along(strip, member) and not any(part.inside for part in found.parts)


def test_a_little_line_beside_an_edge_leaves_no_gap_in_the_outline():
    model = GeometryModel(tolerance=ag.TolerancePolicy(relative_length=1e-5)); face = field(model, length=12., width=8., held=(None,) * 4)
    cut(model, face, (1, 2, 4, 2, 0.)); beam(model, (7, 4.0003, 0), (7, 4.0015, 0)); whole, found = divided(model, face)
    assert whole.shape == "rectangle" and found.reason is None and len(found.parts) == 4
    for part in found.parts:
        for side in part.sides:
            assert sum(math.dist(*line.points) for line in side.lines) == pytest.approx(side.length)


@pytest.mark.parametrize("top", [4., 3.9988, 4.0012])
@pytest.mark.parametrize("gap, reason", [(.0009, "line_at_opening"), (.002, None)])
def test_an_opening_far_away_does_not_decide_whether_a_member_reaches_another_one(top, gap, reason):
    found, _made = coarse((1, 2, 2, 2, 0.), (5, 2, 1, top - 2, 0.), beams=(((1.2, 4 + gap), (2.8, 4 + gap)),))
    assert found.reason == reason


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("held", [(None,) * 4, ("wall", "member", "wall", "member")])                   # divided along x, or along y
@pytest.mark.parametrize("corner, beyond", [((1, .5), -1), ((2.5, .5), 1), ((2.5, 1.3), 1), ((1, 1.3), -1)])
def test_a_member_along_the_edge_of_an_opening_can_go_on_beyond_it(way, held, corner, beyond):
    """In the direction in which the edge is extended it is on the sides of the parts; in the other one it stops at the opening."""
    at = on(way)
    for along_x in (True, False):
        model = GeometryModel(); face = field(model, at, held=held); (x, y) = corner
        end = (x + .3 * beyond, y) if along_x else (x, y + (.3 if y > 1 else -.3))
        cut(model, face, (1, .5, 1.5, .8, 0.), at=at); member = beam(model, at(x, y), at(*end)); _whole, found = divided(model, face)
        if along_x != (held[1] is None):
            assert found.reason == "line_at_opening"
            continue
        lines = [line for part in found.parts for line in along(part, member)]
        assert found.reason is None and len(found.parts) == 4 and [math.dist(*line.points) for line in lines] == pytest.approx([.3, .3])
        assert not any(part.inside for part in found.parts)


@pytest.mark.parametrize("pieces", [1, 2, 15, 40])
def test_many_little_pieces_of_a_member_leave_no_open_line(pieces):
    model = GeometryModel(); face = field(model, length=120., width=80., held=(None,) * 4)
    points = model.add_points([(x, 0, 0) for x in (0., *(40 + k * 1e-5 for k in range(pieces + 1)), 120.)])
    model.add_member([model.add_line(*pair) for pair in zip(points, points[1:])])
    cut(model, face, (20, 20, 20, 20, 0.)); _whole, found = divided(model, face)
    below = next(part for part in found.parts if part.length == pytest.approx(120.))
    side = next(side for side in below.sides if side.start[1] == side.end[1] == 0.)
    assert all(line.line for line in side.lines) and sum(math.dist(*line.points) for line in side.lines) == pytest.approx(120., abs=1.21e-5)


@pytest.mark.parametrize("start", [40., 45.])                                   # at the corner of the opening, and beyond it
@pytest.mark.parametrize("pieces", [2, 15, 40])
def test_many_little_pieces_of_a_member_on_an_extended_edge(start, pieces):
    model = GeometryModel(); face = field(model, length=120., width=80., held=(None,) * 4); cut(model, face, (20, 20, 20, 20, 0.))
    known = {tuple(model.vertex_position(number)): number for number in model.vertices}
    points = [known.get((x, 20., 0.)) or model.add_point(x, 20, 0) for x in (*(start + k * 1e-5 for k in range(pieces + 1)), 60.)]
    member = model.add_member([model.add_line(*pair) for pair in zip(points, points[1:])]); _whole, found = divided(model, face)
    beside = [part for part in found.parts if along(part, member)]
    assert len(found.parts) == 4 and len(beside) == 2 and not any(part.inside for part in found.parts)
    for part in beside:
        side = next(side for side in part.sides if any(line.line and member in line.line.members for line in side.lines))
        assert sum(math.dist(*line.points) for line in side.lines if line.line is None and min(x for x, *_rest in line.points) > 39) == pytest.approx(
            120 - 60 + start - 40, abs=3.6e-5)


@pytest.mark.parametrize("relative", [1e-12, 1e-5])                             # the first is the default
@pytest.mark.parametrize("apart", [3.1, -3.1, 5., -5., 40., -40.])
def test_beyond_three_tolerances_every_answer_is_exact(relative, apart):
    """Edges, members and seams that are close to each other, but further apart than the contract asks for."""
    def build(steps, *openings, plates=(((0, 0), (12, 0), (12, 8), (0, 8)),)):
        model = GeometryModel(tolerance=ag.TolerancePolicy(relative_length=relative)); faces = joined(model, *plates)
        members = [beam(model, (*start, 0), (*end, 0)) for start, end in steps]
        cut(model, faces[0], *openings); return *divided(model, faces[0]), faces, members

    near = max(1e-7 * 12, 10 * relative * math.hypot(12, 8)); step = apart * near; far = abs(step)
    # A member beside the extended edge of an opening is in one part and on no side.
    _whole, found, _faces, (member,) = build([((6, 4 + step), (9, 4 + step))], (1, 2, 4, 2, 0.))
    there = [part for part in found.parts if part.inside]; assert not any(along(part, member) for part in found.parts)
    assert sizes(there) == [(12., 4.) if apart > 0 else (7., 2.)]
    # One in the middle of a narrow part is inside it only, one that goes this far into it as well.
    middle, into = ((6, 4 + far), (9, 4 + far)), ((10, 3.8), (10, 4 + far))
    for steps in ([middle], [into]):
        _whole, found, _faces, (member,) = build(steps, (1, 2, 4, 2, 0.), (1, 4 + 2 * far, 4, 2, 0.))
        there = [part for part in found.parts if part.inside]; assert not any(along(part, member) for part in found.parts)
        assert sorted(part.width > 1 for part in there) == ([False] if steps == [middle] else [False, True])
    # One this long on the outline stays there, wherever the opening is.
    for x in (2., 3.):
        _whole, found, _faces, (member,) = build([((2 - far / 2, 0), (2 + far / 2, 0))], (x, 2, 4, 2, 0.))
        assert sum(math.dist(*line.points) for part in found.parts for line in along(part, member)) == pytest.approx(far, rel=1e-6)
    # A part beside a seam has nothing of the plate beyond it.
    plates = ((0, 4), (12, 4), (12, 8), (0, 8)), ((0, 0), (12, 0), (12, 4), (0, 4))
    _whole, found, (upper, lower), (member,) = build([((6, 4 - far), (9, 4 - far))], (1, 4 + far, 4, 2, 0.), plates=plates)
    beside = [part for part in found.parts if sizes([part]) == [(7., 2.)]]
    assert len(beside) == 1 and {face for face, _cell in beside[0].cells} == {upper} and not beside[0].inside and not along(beside[0], member)


def joined(model, *places):
    """Plates in one plane that share their points and edges."""
    return [outline(model, [(*place, 0) for place in ring_]) for ring_ in places]


def lying(part, place):
    """The lines of the sides of a part that pass through a place, and hold more than an end there."""
    return [line for side in part.sides for line in side.lines if len(line.points) == 2 and
            sum(math.dist(place, end) for end in line.points) - math.dist(*line.points) < 1e-9 < min(math.dist(place, end) for end in line.points)]


@pytest.mark.parametrize("swap", [False, True])
def test_an_open_line_is_on_the_plate_that_it_borders_however_large_the_next_one_is(swap):
    """The opening is 1.6 mm from the seam: more than a place on the small plate, less than one on the large plate."""
    model = GeometryModel(tolerance=ag.TolerancePolicy(relative_length=1e-5))
    rings = [((-20, 0), (0, 0), (0, 10), (-20, 10)), ((0, 0), (5, 0), (5, 10), (0, 10))]
    made = joined(model, *rings[::-1 if swap else 1]); large, small = made[::-1 if swap else 1]
    cut(model, small, (.0016, 3, 2, 4, 0.)); whole, found = divided(model, small)
    assert len(whole.cells) == 2 and len(found.parts) == 4
    for part in found.parts:
        for line in (line for side in part.sides for line in side.lines if line.line is None):
            x = [x for x, *_rest in line.points]; assert line.face == (large if max(x) <= 1e-9 else small) and not min(x) < -1e-9 < 1e-9 < max(x)


@pytest.mark.parametrize("swap", [False, True])
def test_a_member_on_a_seam_is_on_the_plate_of_each_part(swap):
    model = GeometryModel()
    rings = [((0, 0), (1, 0), (1, .5), (0, .5)), ((0, .5), (1, .5), (1, 2), (0, 2)), ((1, 0), (4, 0), (4, 2), (1, 2), (1, .5))]
    made = joined(model, *rings[::-1 if swap else 1]); low, high, right = made[::-1 if swap else 1]
    member = beam(model, (.2, .5, 0), (.8, .5, 0)); cut(model, right, (2, .5, 1, .8, 0.)); whole, found = divided(model, right)
    assert {line.face for line in whole.inside if line.members} == {low, high} and len(found.parts) == 4
    for part in found.parts:
        above = min(y for side in part.sides for _x, y, _z in (side.start, side.end)) == pytest.approx(.5)
        if lines := lying(part, (.5, .5, 0)):
            assert [(line.face, line.line.members) for line in lines] == [(high if above else low, (member,))]
            assert not part.inside                                                                  # it is on the border


def test_a_member_on_a_seam_at_a_step_is_on_both_plates_of_a_part():
    """The seam goes along the side of the opening, then up: the part above has the plate under the seam as well."""
    model = GeometryModel(); under, over = joined(
        model, ((0, 0), (4, 0), (4, 2), (3.5, 2), (3.5, .5), (0, .5)), ((0, .5), (3.5, .5), (3.5, 2), (0, 2)))
    member = beam(model, (2.7, .5, 0), (3.2, .5, 0)); cut(model, over, (1, .5 + 2e-7, 1.5, .8, 0.)); _whole, found = divided(model, over)
    there = {tuple(sizes([part])[0]): [line.face for line in lying(part, (3, .5, 0)) if line.line.members == (member,)] for part in found.parts}
    assert there == {(1., .8): [], (1.5, .8): [over, under], (4., .5): [under], (4., .7): []}
    for part in found.parts:
        assert sum(line.line is not None and line.line.members == (member,) for line in part.outline) == bool(there[tuple(sizes([part])[0])])


def test_little_members_with_little_gaps_count_together():
    model = GeometryModel(); face = field(model, length=120., width=80., held=(None,) * 4); cut(model, face, (20, 20, 20, 20, 0.))
    members = [beam(model, (45 + k * 1.1e-5, 20, 0), (45.00001 + k * 1.1e-5, 20, 0)) for k in range(12)]; _whole, found = divided(model, face)
    assert not any(part.inside for part in found.parts)
    assert all(sum(bool(along(part, member)) for part in found.parts) == 2 for member in members)


def test_a_little_gap_in_the_outline_moves_nothing():
    """The seam is lower on the one plate than on the other, by less than a place: that piece of the outline is no line of the field."""
    model = GeometryModel(tolerance=ag.TolerancePolicy(relative_length=1e-5))
    low = outline(model, ((0, 0, 0), (24, 0, 0), (24, 2.5, 0), (0, 2.5, 0))); outline(model, ((0, 2.5, 0), (24, 2.5, 0), (24, 4, 0), (0, 4, 0)))
    beam(model, (2, 2.50125, 0), (3, 2.50125, 0)); cut(model, low, (4.25, 1, 1.25, .25, 0.)); found, = round_openings(fields(model))
    assert max(y for part in found.parts for side in part.sides for _x, y, _z in (side.start, side.end)) == pytest.approx(4., abs=1e-9)


def test_the_plate_of_an_edge_belongs_to_the_part_however_little_there_is_of_it():
    """Less than the tolerance of the upper plate is under the edge of the opening, which is a line of that plate only."""
    model = GeometryModel(); low, high = joined(model, ((0, 0), (4, 0), (4, .5), (0, .5)), ((0, .5), (4, .5), (4, 2), (0, 2)))
    cut(model, high, (1, .5 + 2e-7, 1.5, .8, 0.)); _whole, found = divided(model, high)
    part, = (part for part in found.parts if sizes([part]) == [(4., .5)])
    assert {face for face, _cell in part.cells} == {low, high}
    assert {line.face for side in part.sides for line in side.lines if line.line is None} == {low}


def test_the_regions_of_a_part_are_its_plates():
    """The seam ``x = 1.1`` goes through two rounded corners of the opening, whose plate belongs to the parts under and over it."""
    turn, seam, model = math.acos(.6), 1.1, GeometryModel(); low, high = .55, 1.25

    def arc(x, y, one, two):
        return [tuple(round(value, 12) for value in (x + .25 * math.cos(angle), y + .25 * math.sin(angle))) for angle in (one, (one + two) / 2, two)]
    left = [((0, 0), (seam, 0)), ((seam, 0), (seam, low)), arc(1.25, .75, math.pi + turn, math.pi), ((1, .75), (1, 1.05)),
            arc(1.25, 1.05, math.pi, math.pi - turn), ((seam, high), (seam, 2)), ((seam, 2), (0, 2)), ((0, 2), (0, 0))]
    right = [((seam, 0), (4, 0)), ((4, 0), (4, 2)), ((4, 2), (seam, 2)), ((seam, 2), (seam, high)), arc(1.25, 1.05, math.pi - turn, math.pi / 2),
             ((1.25, 1.3), (2.25, 1.3)), arc(2.25, 1.05, math.pi / 2, 0), ((2.5, 1.05), (2.5, .75)), arc(2.25, .75, 0, -math.pi / 2),
             ((2.25, .5), (1.25, .5)), arc(1.25, .75, -math.pi / 2, turn - math.pi), ((seam, low), (seam, 0))]
    one, two = ([edge for step in steps for edge in edges(model, [[(*place, 0) for place in step]])] for steps in (left, right))
    faces = [model.add_face_from_loop([ag.OrientedEdge(edge, True) for edge in rim], surface=FLAT) for rim in (one, two)]
    _whole, found = divided(model, faces[0])
    # Of the plate in a corner, .0625 less a quarter of the disc: the part left of the seam, between the box and the arc.
    corner = .1 * .25 - (.0625 * (math.pi / 2 - math.asin(.6)) - .15 * .2) / 2
    wanted = {(1., .8): [.8, 0.], (1.5, .8): [0., 1.2], (4., .5): [.55 + corner, 1.45 + .0625 * (1 - math.pi / 4) * 2 - corner],
              (4., .7): [.77 + corner, 2.03 + .0625 * (1 - math.pi / 4) * 2 - corner]}
    for part in found.parts:
        there = [sum(flat_area(rings[0]) for owner, rings in part.regions if owner == face) for face in faces]
        assert there == pytest.approx(wanted[sizes([part])[0]], abs=2e-4)
        for owner, (ring_,) in part.regions:
            assert all((x <= seam + 1e-9) if owner == faces[0] else (x >= seam - 1e-9) for x, *_rest in ring_)


@pytest.mark.parametrize("step", [1e-4, .005, .5])
@pytest.mark.parametrize("side", [1, -1])
def test_a_little_step_of_a_long_seam_is_in_the_regions(step, side):
    """The seam runs along the extended edge of the opening for 55 m, but for a square of this size."""
    model = GeometryModel(); y = 16.
    seam = [(0, y), (40, y), (40, y + side * step), (40 + step, y + side * step), (40 + step, y), (55, y), (55, 15), (100, 15)]
    lower, upper = joined(model, [(0, 0), (100, 0), *seam[::-1]], [*seam, (100, 40), (0, 40)])
    cut(model, upper, (60, 16, 15, 8, 0.)); whole, found = divided(model, upper); assert len(whole.cells) == 2 and len(found.parts) == 4
    for part in found.parts:
        rings = dict(part.regions)
        assert sum(abs(flat_area(ring_)) for polygons in rings.values() for ring_ in polygons) == pytest.approx(part.length * part.width, abs=1e-9)
        if sizes([part]) == [(60., 8.)]:
            assert (lower in rings) == (side > 0) and (side < 0 or abs(flat_area(rings[lower][0])) == pytest.approx(step ** 2, rel=1e-6))


def test_a_plate_that_fills_an_opening():
    """Over a bare seam the plate goes on. A member along the rim is a line of the field, and what it encloses is an opening."""
    for held in (False, True):
        model = GeometryModel(); face = field(model); rim, = cut(model, face, (1, .5, 1.5, .8, 0.), members=held)
        insert = outline(model, ((1, .5, 0), (2.5, .5, 0), (2.5, 1.3, 0), (1, 1.3, 0))); found = fields(model)
        around, = (item for item in found.fields if any(owner == face for owner, _cell in item.cells))
        assert {owner for owner, _cell in around.cells} == ({face} if held else {face, insert}) and len(around.loops) == 1 + held
        assert [sizes(item.parts) for item in round_openings(found)] == ([ALONG] if held else []) and around.proven


def test_the_same_corner_as_an_arc_or_as_a_spline_or_a_bezier_curve():
    """It is .7 mm deep over a chord of 283 mm, all of it in the triangle between its ends and the corner."""
    a, b, tip_ = (1., 1.3), (1.2, 1.5), (1.099, 1.401); sharp = ((3, 1.5, 0), (3, .5, 0), (1, .5, 0))
    for weight in (None, "bezier", math.cos(2 * math.atan(.005)), 1., .9, 2.):                      # the third is the arc itself
        model = GeometryModel(); face = field(model, held=(None,) * 4)                              # the planner has no walls beside splines
        if weight is None:
            rim = edges(model, [((*a, 0), (1.0995, 1.4005, 0), (*b, 0)), ((*b, 0), sharp[0]), sharp[:2], sharp[1:], (sharp[2], (*a, 0))])
        else:
            points = [model.add_point(*place) for place in ((*a, 0), (*b, 0), *sharp)]
            middle = [tuple((2 * t + p) / 3 for t, p in zip(tip_, place)) for place in (a, b)]      # of the same curve as a cubic
            if weight == "bezier":
                bent = model.add_spline(points[0], [model.add_point(*place, 0) for place in middle], points[1])
            else:
                curve = NurbsCurve(2, (0, 0, 0, 1, 1, 1), ((*a, 0), (*tip_, 0), (*b, 0)), (1., weight, 1.))
                bent = model.add_curve(points[0], points[1], curve)
            rim = [bent, *(model.add_line(*pair) for pair in zip(points[1:], points[2:] + points[:1]))]
        opened(model, face, rim); _whole, found = divided(model, face)
        assert (found.reason, len(found.parts)) == (None, 4), weight


@pytest.mark.parametrize("third", [False, True])
@pytest.mark.parametrize("turn, start", [(0, 0), (0, 2), (1, 0), (1, 2)])
@pytest.mark.parametrize("gap, touch", [(.0003, True), (.0006, False)])
def test_two_openings_touch_or_not_whatever_else_there_is(third, turn, start, gap, touch):
    """Places are .4 mm here; the edge of the third opening is as far on the other side of the first."""
    model = GeometryModel(); at = (lambda x, y, z=0.: (4000. - x, 2000. - y, z)) if turn else (lambda x, y, z=0.: (float(x), float(y), z))
    face = field(model, at, 4000., 2000., start=start)
    openings = [(1000, 500, 1000, 400, 0.), (2000 + gap, 600, 800, 500, 0.), *([(2000 - gap, 1500, 500, 200, 0.)] if third else [])]
    cut(model, face, *openings, at=at); _whole, found = divided(model, face)
    if touch:
        assert found.reason == "openings_touch" and len(found.loops) == 2
    else:
        assert found.reason is None and len(found.parts) == (10 if third else 7)


def test_edges_that_are_equal_two_by_two_only():
    for shift in (.0003, .0001):                                                    # over .6 mm, and over .2 mm
        model = GeometryModel(); at = on("flat"); face = field(model, at, 4000., 2000.)
        cut(model, face, *((500 + 1000 * number, 700 + number * shift, 400, 500, 0.) for number in range(3)))
        _whole, found = divided(model, face)
        assert (found.reason, found.loops) == (("edges_too_close", (1, 2, 3)) if shift == .0003 else (None, ()))
        assert found.reason or [(round(length), round(width)) for length, width in sizes(found.parts)] == [
            (500, 500), (600, 500), (600, 500), (1100, 500), (4000, 700), (4000, 800)]


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("start", range(4))
def test_square_plates_count_at_a_least_angle_of_90_degrees(way, start):
    model, at = GeometryModel(), on(way); face = field(model, at, held=("wall", "member") * 2, start=start)
    cut(model, face, (1, .5, 1.5, .8, 0.), at=at)
    assert sizes(divided(model, face, least_angle=math.pi / 2)[1].parts) == ACROSS


# ---------------------------------------------------------------------- the same answer however the model is written
@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("start", range(4))
def test_the_order_of_the_corners_does_not_matter(order, start):
    model = GeometryModel(); face = field(model, start=start, order=order, held=("wall", "member") * 2); cut(model, face, (1, .5, 1.5, .8, .25))
    assert sizes(divided(model, face)[1].parts) == ACROSS


@pytest.mark.parametrize("scale, move", [(1., (1e6, -1e6, 1e6)), (1e-2, (0., 0., 0.)), (1e4, (0., 0., 0.))])
@pytest.mark.parametrize("way", ["flat", "vertical"])
def test_far_away_and_tiny_and_huge(scale, move, way):
    at = on(way, scale, move); model = GeometryModel(); face = field(model, at); cut(model, face, (1, .5, 1.5, .8, .25), at=at)
    beam(model, at(3, 1), at(3, 1, -.5)); _whole, found = divided(model, face)
    assert np.allclose(sorted((part.length / scale, part.width / scale) for part in found.parts), ALONG, rtol=0., atol=1e-8)
    part, = (part for part in found.parts if part.contacts); assert part.length == pytest.approx(1.5 * scale)


@pytest.mark.parametrize("radius, axes, move", [
    (0., ((2, 2, 1), (-2, 1, 2), (1, -2, 2)), (-72960000., 51200000., -60800000.)),
    (1., ((3, 0, 0), (0, 3, 0), (0, 0, 3)), (-4560000., 3200000., -3800000.))])     # the planner divides no plate with arcs further away
def test_far_away_where_the_corners_are_exact(radius, axes, move):
    """They are three times as far apart as the numbers say."""
    axes = np.array(axes); at = lambda x, y, z=0.: tuple((np.array((x, y, z)) @ axes + move).tolist())     # noqa: E731
    model = GeometryModel(); face = field(model, at, 16., 8.)
    cut(model, face, (4, 2, 6, 4, radius), at=at)
    touching = [([(18., 12.)], (tip_at(model, at, 14, 4),))]
    whole, found = divided(model, face)
    assert found.reason is None and sizes(found.parts) == [(12., 12.), (18., 12.), (48., 6.), (48., 6.)]
    assert [(sizes([part]), part.contacts[0].plates) for part in found.parts if part.contacts] == touching


def tip_at(model, at, x, y):
    corner = model.add_points([at(x, y), at(x + 1, y + 1, 1), at(x + 1, y + 2, 2), at(x - 1, y + 2, 1.5)])
    return model.add_face([model.add_line(corner[index - 1], corner[index]) for index in range(4)])


# ---------------------------------------------------------------------- the function
def test_the_order_of_points_with_different_tolerances_does_not_matter():
    points, wide = [(0., 0., 0.), (0., .004, 0.), (0., .0045, 0.), (0., .006, 0.)], [.001, .01, .001, .01]
    one, other = same_places(points, wide), same_places(points[::-1], wide[::-1])[::-1]
    assert one[1] == one[2] and one[0] not in one[1:] and [a == b for a in one for b in one] == [a == b for a in other for b in other]
    for points, wide in (([(.0002, 0., .0012), (0., 0., 0.), (0., .004, 0.)], [.001442, .010072, .010071]),     # with equal coordinates
                         ([(0., 0., 0.), (0., 0., 0.), (0., .004, .004)], [.001442, .010072, .010072])):
        alike = set()
        for order in permutations(range(3)):
            there = dict(zip(order, same_places([points[number] for number in order], [wide[number] for number in order])))
            alike.add(tuple(there[a] == there[b] for a, b in ((0, 1), (0, 2), (1, 2))))
        assert len(alike) == 1


def test_equal_points_are_one_place_whatever_their_tolerances_and_their_order():
    draw = np.random.default_rng(7)
    for _round in range(300):
        points = draw.integers(0, 6, (8, 3)) * (.001, .002, 0.); points = np.concatenate([points, points[:4]])
        wide = draw.choice([.001, .003, .01], len(points)); numbers, order = same_places(points, wide), draw.permutation(len(points))
        turned = dict(zip(order.tolist(), same_places(points[order], wide[order])))
        assert numbers[:4] == numbers[8:]
        assert all((numbers[a] == numbers[b]) == (turned[a] == turned[b]) for a in range(12) for b in range(a))


def test_only_plate_fields_and_an_angle():
    model = GeometryModel(); face = field(model); found = fields(model); assert round_openings(found) == () and face
    for wrong in (None, (), found.fields, model):
        with pytest.raises(GeometryError, match="need plate fields"):
            round_openings(wrong)
    for wrong in (-.1, 2., math.nan, "1", True, None):
        with pytest.raises(GeometryError, match="least angle"):
            round_openings(found, least_angle=wrong)


def test_the_result_is_read_only_and_the_model_is_untouched():
    model = GeometryModel(); face = field(model); cut(model, face, (1, .5, 1.5, .8, .25)); before = ag.to_dict(model)
    found = plate_fields(model, plan_intersections(model, operands(model), policy=POLICY)); item, = round_openings(found)
    assert ag.to_dict(model) == before and round_openings(found) == (item,)
    for thing in (item, item.parts[0], item.parts[0].sides[0], item.parts[0].outline[0]):
        assert not hasattr(thing, "__dict__")
        with pytest.raises((FrozenInstanceError, AttributeError)):
            setattr(thing, next(iter(thing.__dataclass_fields__)), None)


def test_a_contact_of_a_warped_plate_is_in_its_part():
    model = GeometryModel(); face = field(model, held=(None,) * 4); cut(model, face, (1, .5, 1.5, .8, .25)); warped = tip(model, (3.2, 1., 0))
    _whole, found = divided(model, face)
    assert [(sizes([part]), [contact.plates for contact in part.contacts]) for part in found.parts if part.contacts] == [([(1.5, .8)], [(warped,)])]


def test_neither_the_package_nor_the_fields_load_the_module():
    code = "import sys, anygeometry, anygeometry.plate_fields; assert 'anygeometry.plate_openings' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)
