"""Rectangles round the rectangular openings of plate fields (``anygeometry.plate_openings``)."""
from dataclasses import FrozenInstanceError
import math
import subprocess
import sys

import numpy as np
import pytest

import anygeometry as ag
from anygeometry import GeometryError, GeometryModel, plan_intersections, survey_intersections
from anygeometry.nurbs import NurbsCurve
from anygeometry.plate_fields import plate_fields
from anygeometry.plate_openings import _clear, _undecided, round_openings
from test_intersection_survey import POLICY, beam, operands, plate, ring
from test_plate_fields import codes, drawn, fields, opened, outline, tip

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
    return whole, item


def area(lines):
    points = np.array([point for line in lines for point in line.points[:-1]])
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
    ((3, 1.3, 0), (3.5, 1.3, 0), [(1.5, .8), (4., .7)]), ((3, 0, 0), (3, .3, 0), [(4., .5)])])          # along a line, from the outline
def test_a_line_that_ends_inside_is_in_the_parts_that_it_reaches(start, end, there):
    model = GeometryModel(); face = field(model); cut(model, face, (1, .5, 1.5, .8, .25)); member = beam(model, start, end)
    _whole, found = divided(model, face)
    assert len(found.parts) == 4 and sizes(part for part in found.parts if part.inside) == there
    assert {line.members for part in found.parts for line in part.inside} == {(member,)}


def test_a_line_that_ends_inside_can_lie_on_a_side():
    model = GeometryModel(); face = field(model); cut(model, face, (1, .5, 1.5, .8, .25)); member = beam(model, (3, 1.3, 0), (3.5, 1.3, 0))
    _whole, found = divided(model, face); wide = [part for part in found.parts if sizes([part]) in ([(1.5, .8)], [(4., .7)])]
    for part in wide:
        side = next(side for side in part.sides for line in side.lines if line.line and line.line.members)
        beyond = [line for line in side.lines if min(x for x, *_rest in line.points) > 2.4]
        assert sorted((*sorted(x for x, *_rest in line.points), line.line.members if line.line else None) for line in beyond) == [
            (2.5, 3., None), (3., 3.5, (member,)), (3.5, 4., None)]
        assert {line.points for line in beyond} <= {line.points for line in part.outline}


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
    ((1.05, 1.45), None), ((1.1, 1.4), None), ((1.12, 1.38), "other_opening"), ((.98, 1.47), "other_opening"),
    ((1.03, 1.52), "other_opening"), ((1 - 5e-7, 1.4), "other_opening")])
def test_a_short_bend_of_a_rounded_corner_counts(bend, reason):
    """The rest of the curve is a little outside the chord, and none of its usual points is on the bend."""
    model = GeometryModel(); face = field(model, held=(None,) * 4); (a, b), (c, d) = CORNER
    along = lambda part: (a + part * (c - a) - .01, b + part * (d - b) + .01, 0)                        # noqa: E731
    controls = ((a, b, 0), along(.1), along(.5005), (*bend, 0), along(.5015), along(.9), (c, d, 0))
    rim = drawn(model, controls, (0, .1, .5005, .501, .5015, .9, 1), ((3, 1.5, 0), (3, .5, 0), (1, .5, 0)))
    opened(model, face, rim); _whole, found = divided(model, face)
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
