"""Straight members that touch a flat plate where the exact clip, which has no tolerance, sees none (decision 279).

The expected answers come from ``stations``: rational arithmetic on the stored coordinates, written apart from the
product code. Model tolerance 1e-9.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from math import isqrt

import numpy as np
import pytest

from anygeometry import GeometryModel, SheetTopologyPolicy
from anygeometry.entities import OrientedEdge
from anygeometry.errors import GeometryError
from anygeometry.intersections import (IntersectionKind, apply_imprint, clip_line_to_face, plan_imprint,
                                       query_intersection)
from anygeometry.surfaces import Plane

T = 1e-9
SQUARE = [[(0, 0), (1, 0), (1, 1), (0, 1)]]
HOLED = [[(0, 0), (4, 0), (4, 4), (0, 4)], [(1, 1), (1, 3), (3, 3), (3, 1)]]
COMB = [[(0, 0), (5, 0), (5, 2), (4, 2), (4, 1), (3, 1), (3, 2), (2, 2), (2, 1), (1, 1), (1, 2), (0, 2)]]
SHAPES = {"square": SQUARE, "holed": HOLED, "comb": COMB}


# --- the independent calculation ------------------------------------------------------------------------------

def _vec(point):
    return tuple(Fraction(float(item)) for item in point)


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _root(value):
    if value <= 0:
        return Fraction(0)
    shift = max(0, 200 + value.denominator.bit_length() - value.numerator.bit_length())
    return Fraction(isqrt((value.numerator << (2 * shift)) // value.denominator), 1 << shift)


def _not_above_zero(a, b, c):
    """The s with a s^2 + 2 b s + c <= 0, a > 0."""
    if b * b < a * c:
        return None
    root = _root(b * b - a * c)
    return (-b - root) / a, (-b + root) / a


def _between(value, slope, low, high):
    if slope == 0:
        return (Fraction(-10**9), Fraction(10**9)) if low <= value <= high else None
    return tuple(sorted(((low - value) / slope, (high - value) / slope)))


def _meet(first, second):
    if first is None or second is None or max(first[0], second[0]) > min(first[1], second[1]):
        return None
    return max(first[0], second[0]), min(first[1], second[1])


def _near_side(start, vector, low, high):
    parts = [_not_above_zero(_dot(vector, vector), _dot(vector, _sub(start, end)),
                             _dot(_sub(start, end), _sub(start, end)) - Fraction(T)**2) for end in (low, high)]
    side, offset = _sub(high, low), _sub(start, low)
    size, first, slope = _dot(side, side), _dot(offset, side), _dot(vector, side)
    a, b, c = (_dot(vector, vector) - slope * slope / size, _dot(vector, offset) - first * slope / size,
               _dot(offset, offset) - first * first / size - Fraction(T)**2)
    tube = _not_above_zero(a, b, c) if a else ((Fraction(-10**9), Fraction(10**9)) if c <= 0 else None)
    parts = [item for item in (*parts, _meet(tube, _between(first, slope, 0, size))) if item is not None]
    return (min(item[0] for item in parts), max(item[1] for item in parts)) if parts else None


def _over(point, loops, normal):
    drop = max(range(3), key=lambda k: abs(normal[k]))
    i, j = [k for k in range(3) if k != drop]
    height = _dot(_sub(point, loops[0][0]), normal) / _dot(normal, normal)
    x, y = point[i] - height * normal[i], point[j] - height * normal[j]
    inside = False
    for loop in loops:
        for a, b in zip(loop, loop[1:] + loop[:1]):
            if (a[j] > y) != (b[j] > y) and x < (b[i] - a[i]) * (y - a[j]) / (b[j] - a[j]) + a[i]:
                inside = not inside
    return inside


def stations(start, end, loops):
    """The parts of the segment within T of the closed plate, as sorted parameter intervals."""
    start, end = _vec(start), _vec(end)
    vector, loops = _sub(end, start), [[_vec(point) for point in loop] for loop in loops]
    outer, normal = loops[0], (0, 0, 0)
    for a, b in zip(outer, outer[1:] + outer[:1]):
        normal = tuple(x + y for x, y in zip(normal, _cross(_sub(a, outer[0]), _sub(b, outer[0]))))
    sides = [side for loop in loops for side in zip(loop, loop[1:] + loop[:1])]
    whole = (Fraction(0), Fraction(1))
    found = [item for item in (_meet(_near_side(start, vector, *side), whole) for side in sides) if item is not None]
    size = _root(_dot(normal, normal))
    slab = _meet(_between(_dot(_sub(start, outer[0]), normal) / size, _dot(vector, normal) / size,
                          -Fraction(T), Fraction(T)), whole)
    if slab is not None:
        cuts = {*slab}
        for a, b in sides:
            across = _cross(normal, _sub(b, a))
            slope = _dot(vector, across)
            if slope:
                cut = -_dot(_sub(start, a), across) / slope
                cuts |= {cut} if slab[0] <= cut <= slab[1] else set()
        cuts = sorted(cuts)
        for low, high in [*zip(cuts, cuts[1:])] or [(cuts[0], cuts[0])]:
            if _over(tuple(p + (low + high) / 2 * v for p, v in zip(start, vector)), loops, normal):
                found.append((low, high))
    merged = []
    for low, high in sorted(found):
        if merged and low <= merged[-1][1]:
            merged[-1][1] = max(high, merged[-1][1])
        else:
            merged.append([low, high])
    return [(float(low), float(high)) for low, high in merged]


# --- models ---------------------------------------------------------------------------------------------------

def _place(name):
    """A map from the plate's own axes to space."""
    if name == "flat":
        return lambda point: tuple(map(float, point))
    turn, _r = np.linalg.qr(np.random.default_rng(11).normal(size=(3, 3)))
    origin = np.array((1.0, -2.0, 0.5)) * {"tilted": 0.0, "far": 1.0e4}[name]
    return lambda point: tuple(map(float, turn @ np.asarray(point, dtype=float) + origin))


def _plate(model, shape, place, stored=True):
    loops = [[place((x, y, 0)) for x, y in loop] for loop in shape]
    rings = []
    for loop in loops:
        corners = [model.add_point(*point) for point in loop]
        rings.append([model.add_line(corners[k], corners[(k + 1) % len(corners)]) for k in range(len(corners))])
    origin = np.array(place((0, 0, 0)))
    axes = [tuple(map(float, np.array(place(axis)) - origin)) for axis in ((1, 0, 0), (0, 1, 0))]
    face = (model.add_face(rings[0], surface=Plane(tuple(origin), *axes)) if stored else model.add_face(rings[0]))
    if len(rings) > 1:
        with model.transaction():
            model._put_entity("face", replace(model.faces[face], holes=tuple(
                tuple(OrientedEdge(edge, True) for edge in ring) for ring in rings[1:])))
    return face, loops


def _line(model, start, end):
    return model.add_line(model.add_point(*start), model.add_point(*end))


def _ask(shape, start, end, place=None, stored=True):
    """Kinds and stations of edge x face and member x sheet, in both directions, the second read backwards."""
    place = place or _place("flat")
    answers = []
    for backwards in (False, True):
        model = GeometryModel()
        face, loops = _plate(model, shape, place, stored)
        ends = [place(start), place(end)]
        edge = _line(model, *(ends[::-1] if backwards else ends))
        member = model.add_member([edge])
        sheet = model.add_sheet([face], policy=SheetTopologyPolicy(connectivity="allow_disconnected"))
        for pair in ((("edge", edge), ("face", face)), (("member", member), ("sheet", sheet))):
            result = query_intersection(model, *pair)
            spans = []
            for item in result.components:
                span = item.first_parameter_range
                low, high = (span.lower, span.upper) if span is not None else item.first_parameter * 2
                spans.append((1 - high, 1 - low) if backwards else (low, high))
            answers.append((result, sorted(spans)))
    return answers, stations(*ends, loops), float(np.linalg.norm(np.subtract(*ends)))


def _check(shape, start, end, place=None, stored=True):
    """Every answer names each place where the segment is within tolerance, and no other. Returns the kinds."""
    answers, truth, length = _ask(shape, start, end, place, stored)
    slack = 4 * T / length
    for result, spans in answers:
        assert result.classified, result.diagnostics
        assert bool(spans) == (result.kind is not IntersectionKind.DISJOINT)
        for low, high in truth:
            here = [span for span in spans if span[0] <= high + slack and span[1] >= low - slack]
            assert here, (result.kind, spans, truth)
            if (high - low) * length > 1e-2:                    # runs along: all of it, not a part
                assert min(span[0] for span in here) <= low + 1e-3 and max(span[1] for span in here) >= high - 1e-3
        for low, high in spans:
            assert any(low <= b + slack and high >= a - slack for a, b in truth), (result.kind, spans, truth)
    return [result.kind for result, _spans in answers]


# --- tests ----------------------------------------------------------------------------------------------------

DIRECTIONS = ((.3, .1, .7), (-.2, .3, .9), (.11, -.07, .5), (.9, .4, .3), (-.6, -.2, .4), (.45, .33, 1.1))


@pytest.mark.parametrize("place", ("flat", "tilted", "far"))
def test_member_through_a_point_on_a_side_is_never_clear(place):
    """The reported fault: 30 of these 60 members were certified DISJOINT."""
    for y in (.1, .2, .3, .35, .4, .55, .7, .85, .9, .95):
        for direction in DIRECTIONS[:: 1 if place == "flat" else 3]:
            point, step = np.array((1.0, y, 0.0)), np.array(direction)
            assert IntersectionKind.DISJOINT not in _check(SQUARE, point - step, point + step, _place(place))


@pytest.mark.parametrize("shape", SHAPES)
def test_corners_and_sides_of_holes_and_teeth(shape):
    for place in ("flat", "tilted"):
        for loop in SHAPES[shape]:
            for k, corner in enumerate(loop[:6]):
                step, following = np.array(DIRECTIONS[k % 6]), loop[(k + 1) % len(loop)]
                for share in (0.0, 0.37):
                    point = np.array([*(np.array(corner) * (1 - share) + np.array(following) * share), 0.0])
                    kinds = _check(SHAPES[shape], point - step, point + .6 * step, _place(place))
                    assert IntersectionKind.DISJOINT not in kinds


@pytest.mark.parametrize("beside, contact", ((-3.0, True), (-.9, True), (.5, True), (.9, True), (1.1, False), (3.0, False)))
def test_tolerance_counts_from_the_side(beside, contact):
    """``beside`` tolerances outside a side of the plate, and of its hole."""
    for shape, x in ((SQUARE, 1 + beside * T), (HOLED, 1 + beside * T)):
        for place in ("flat", "tilted", "far"):
            kinds = _check(shape, (x, 1.7 if shape is HOLED else .4, -.5), (x, 1.7 if shape is HOLED else .4, .8),
                           _place(place))
            assert (IntersectionKind.DISJOINT not in kinds) is contact


@pytest.mark.parametrize("slope", (1e-1, 1e-3, 1e-5))
def test_member_that_ends_on_the_plate_at_a_flat_angle(slope):
    """Tolerance is a distance from the plate, not a length along the member."""
    for height in (0.0, .5 * T, -.5 * T):
        for place in ("flat", "tilted", "far"):
            kinds = _check(SQUARE, (.4, .5, height), (1.7, .8, height + slope), _place(place))
            assert IntersectionKind.DISJOINT not in kinds
    assert set(_check(SQUARE, (.4, .5, 1.5 * T), (1.7, .8, slope))) == {IntersectionKind.DISJOINT}


def test_member_along_a_side():
    """Along a side the answer covers all of it, however rounding has moved the two."""
    for place in ("flat", "tilted", "far"):
        for beside in (0.0, .5 * T, -.5 * T):
            for start, end in ((-.3, 1.4), (.2, .7)):
                kinds = _check(SQUARE, (1 + beside, start, 0), (1 + beside, end, 0), _place(place))
                assert set(kinds) <= {IntersectionKind.OVERLAP_CURVE, IntersectionKind.CONTAINED}
        _check(COMB, (-1, 2 + .5 * T, 0), (6, 2 + .5 * T, 0), _place(place))
        assert set(_check(SQUARE, (1 + 3 * T, -.3, 0), (1 + 3 * T, 1.4, 0), _place(place))) == {IntersectionKind.DISJOINT}


def test_member_in_the_plane_that_passes_a_corner():
    for place in ("flat", "tilted"):
        for step in ((1, -.3), (1, -1), (.2, -1)):
            step = np.array((*step, 0.0))
            corner = np.array((1.0, 1.0, 0.0))
            assert IntersectionKind.DISJOINT not in _check(SQUARE, corner - step, corner + .7 * step, _place(place))


def test_long_member_that_is_parallel_by_angle_only():
    """2e-9 over 30 m is parallel to the clip, which then looks at the first end alone."""
    for heights in ((1.5 * T, -.5 * T), (-.5 * T, 1.5 * T)):
        answers, truth, _length = _ask(SQUARE, (-14, .5, heights[0]), (16, .5, heights[1]))
        assert truth and all(result.kind is not IntersectionKind.DISJOINT for result, _spans in answers)
    # Through the plane, too flat to name a point: refused, not clear.
    answers, truth, _length = _ask(SQUARE, (-14, .5, 1.4 * T), (16, .5, -1.4 * T))
    assert truth and not any(result.classified for result, _spans in answers)


@pytest.mark.parametrize("size, slope, crossing", ((.01, 5e-8, .015), (.01, 9e-8, -.0005), (.02, 3e-8, .03)))
def test_member_within_tolerance_from_side_to_side(size, slope, crossing):
    """The member passes through the plane beside the plate, but over the plate it is within tolerance all the way."""
    plate = [[(size * x, size * y) for x, y in SQUARE[0]]]
    start, end = ((x, .4 * size, slope * (x - crossing)) for x in (-14.0, 16.0))
    answers, truth, _length = _ask(plate, start, end)
    assert len(truth) == 1
    for result, spans in answers[1::2]:                         # the member; the edge has the curve engine's answer
        assert result.classified and result.kind is IntersectionKind.OVERLAP_CURVE
        assert spans == [pytest.approx(truth[0], abs=1e-9)]


def test_member_within_tolerance_over_two_teeth():
    comb = [[(.01 * x, .01 * y) for x, y in COMB[0]]]
    answers, truth, _length = _ask(comb, (-1, .015, 1.8e-8 * -1.055), (2, .015, 1.8e-8 * 1.945))
    assert len(truth) == 3
    for result, spans in answers[1::2]:
        assert result.classified and spans == [pytest.approx(item, abs=1e-9) for item in truth]


def test_member_that_starts_over_the_plate_and_leaves_within_tolerance():
    plate = [[(.01 * x, .01 * y) for x, y in SQUARE[0]]]
    answers, truth, _length = _ask(plate, (.002, .004, .1 * T), (1, .004, .1 * T + .998 * 3e-8))
    assert len(truth) == 1
    for result, spans in answers[1::2]:
        assert result.classified and spans == [pytest.approx(truth[0], abs=1e-7)]


def test_tooth_that_begins_where_the_member_leaves_the_tolerance():
    """Two contacts, one, or undecided where the last digit of the coordinates decides it."""
    comb = [[(.01 * x, .01 * y) for x, y in COMB[0]]]
    slope = T / .015                                            # crosses at .005, 1 tolerance off the plane at .02
    for shift, contacts in ((-1e-7, 1), (0.0, None), (1e-7, 2)):
        ends = [(x, .015, slope * (x - .005 - shift)) for x in (-1.0, 2.0)]
        for result, spans in _ask(comb, *ends)[0][1::2]:
            assert result.classified and len(spans) == contacts if contacts else result.components or not result.classified


@pytest.mark.parametrize("start", (-1.0, .022, .032))
@pytest.mark.parametrize("crossing", (.005, .025, .045))
def test_flat_crossing_of_one_tooth_does_not_hide_the_others(crossing, start):
    """One contact for each tooth in reach; the tooth that is crossed has the clip's own point."""
    comb = [[(.01 * x, .01 * y) for x, y in COMB[0]]]
    if start > crossing:
        pytest.skip("no crossing")
    ends = [(x, .015, 1.8e-8 * (x - crossing)) for x in (start, 2.0)]
    answers, truth, length = _ask(comb, *ends)
    assert len(truth) == {-1.0: 3, .022: 2, .032: 1}[start]
    for result, spans in answers[1::2]:
        assert result.classified and result.kind is IntersectionKind.CROSS and len(spans) == len(truth)
        for low, high in truth:
            assert sum(low - 4 * T / length <= span[0] <= high + 4 * T / length for span in spans) == 1
        assert any(span[0] * length + start == pytest.approx(crossing, abs=1e-8) for span in spans)


def test_stretch_along_a_side_beside_an_overlap_elsewhere():
    """Beside the notch for a quarter, then off it; at its end it meets the other side of the notch."""
    notched = [[(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)]]
    answers, truth, _length = _ask(notched, (2, 1 + .5 * T, 0), (1, 1 + 2.5 * T, 0))
    assert truth[0] == pytest.approx((0, .25), abs=1e-6)
    for result, spans in answers:
        assert result.classified and spans[0] == pytest.approx(truth[0], abs=1e-6)


def test_what_storing_the_coordinates_cannot_decide_is_refused():
    """7e6 m from the origin a coordinate is stored to 1e-9: beside the side nothing is certified."""
    model = GeometryModel()
    origin = 7.0e6
    corners = [model.add_point(origin + x, y, 0) for x, y in SQUARE[0]]
    face = model.add_plate(corners)
    step = float(np.spacing(origin + 1))
    for count, expected in ((0, True), (1, True), (2, None), (3, None), (8, False)):
        x = origin + 1 + count * step
        result = query_intersection(model, ("edge", _line(model, (x, .4, -.5), (x, .4, .8))), ("face", face))
        if expected is None:
            assert not result.classified and result.diagnostics == ("plate_contact_within_tolerance_undecided",)
        else:
            assert (result.kind is not IntersectionKind.DISJOINT) is expected and result.classified


def test_side_in_the_rounding_band_beside_a_plain_crossing():
    """The hole's side is 1.0072e-9 away, but the member crosses the material in the same stretch either way."""
    loops = [[(10000.0, -20000.0, 5000.0), (9999.821358551068, -19997.333880732054, 4997.023442377205),
              (9995.896971197393, -19996.889346662352, 4997.6571405381555),
              (9996.075612646326, -19999.555465930298, 5000.63369816095)],
             [(9998.974242799348, -19999.22233666559, 4999.414285134539),
              (9997.012049122512, -19999.000069630736, 4999.731134215013),
              (9996.922728398044, -19997.667009996763, 4998.242855403616),
              (9998.884922074882, -19997.889277031616, 4997.926006323141)]]
    ends = ((9998.35682140699, -19997.460465020205, 4997.592151769812),
            (9998.249631444736, -19998.415429094162, 4998.707978271822))
    model = GeometryModel()
    rings = []
    for loop in loops:
        corners = [model.add_point(*point) for point in loop]
        rings.append([model.add_line(corners[k], corners[(k + 1) % 4]) for k in range(4)])
    axes = ((-0.04466036223311676, 0.66652981698644, -0.744139405698661),
            (-0.9810968384190346, 0.11113351742460509, 0.1584245402373199))
    face = model.add_face(rings[0], surface=Plane(loops[0][0], *axes))
    hole = tuple(OrientedEdge(edge, True) for edge in rings[1])
    with model.transaction():
        model._put_entity("face", replace(model.faces[face], holes=(hole,)))
    for start, end in (ends, ends[::-1]):
        edge = _line(model, start, end)
        result = query_intersection(model, ("edge", edge), ("face", face))
        assert result.kind is IntersectionKind.CROSS and len(result.components) == 1


def test_side_in_the_rounding_band_where_another_plate_is_crossed():
    """Whether one plate is within tolerance (1.006e-9) cannot be decided, but the sheet is met there either way."""
    x, y, z = 10000.0, -20000.0, 5000.0
    model = GeometryModel()
    grid = {(i, j): model.add_point(x + i, y + j, z) for i in range(3) for j in (1, 2)}
    shared, faces = model.add_line(grid[1, 1], grid[1, 2]), []
    for i in (0, 1):
        sides = [model.add_line(grid[i, 1], grid[i + 1, 1]),
                 shared if i == 0 else model.add_line(grid[2, 1], grid[2, 2]),
                 model.add_line(grid[i + 1, 2], grid[i, 2]), shared if i else model.add_line(grid[0, 2], grid[0, 1])]
        faces.append(model.add_face(sides, surface=Plane((x + i, y + 1, z), (1, 0, 0), (0, 1, 0))))
    ends = ((10001.732391172296, -19999.15777153456, 5000.662352863527),
            (10000.267608830703, -19998.84222846544, 4999.337647136473))
    edge = _line(model, *ends)
    pair = ("member", model.add_member([edge])), ("sheet", model.add_sheet(faces))
    alone = query_intersection(model, ("edge", edge), ("face", faces[0]))
    assert alone.diagnostics == ("plate_contact_within_tolerance_undecided",)
    result = query_intersection(model, *pair)
    assert result.classified and len(result.components) == 1
    assert result.components[0].second_subparent.id == faces[1]


def test_quad_that_is_not_quite_flat():
    """A quad with one corner lifted by 1e-8 goes to the planar clip, on a plane fitted to it; never certified clear."""
    corners = np.array(((0, 0, 0), (1, 0, 0), (1, 1, 1e-8), (0, 1, 0)))
    for u, v in ((.3, .4), (.8, .15), (1.0, .4), (.35, 0.0)):
        weights = ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
        point = sum(weight * corner for weight, corner in zip(weights, corners))
        for slope in (1.0, 1e-2, 1e-4):
            for backwards in (False, True):
                model = GeometryModel()
                ids = [model.add_point(*map(float, corner)) for corner in corners]
                face = model.add_face([model.add_line(ids[k], ids[(k + 1) % 4]) for k in range(4)])
                ends = [tuple(map(float, point)), tuple(map(float, point + (1.1, .3, slope)))]
                member = model.add_member([_line(model, *(ends[::-1] if backwards else ends))])
                result = query_intersection(model, ("member", member), ("face", face))
                assert result.kind is not IntersectionKind.DISJOINT
    lifted = [(.4, .5, 5e-8), (1.5, .7, 1e-2)]
    assert query_intersection(model, ("member", model.add_member([_line(model, *lifted)])),
                              ("face", face)).kind is IntersectionKind.DISJOINT


def test_plate_that_takes_its_shape_from_its_edges():
    """``edge`` x ``face`` raised a GeometryError for every contact with such a plate."""
    for x in (.4, 1.0):
        kinds = _check(SQUARE, (x - .3, .3, -.7), (x + .3, .5, .7), _place("tilted"), stored=False)
        assert IntersectionKind.DISJOINT not in kinds


def test_what_the_clip_reports_is_kept():
    """A contact inside the plate, along it or clear of it comes from the clip alone, bit for bit."""
    model = GeometryModel()
    face, _loops = _plate(model, SQUARE, _place("tilted"))
    place = _place("tilted")
    for start, end in (((.2, .3, -.4), (.5, .6, .9)), ((-.5, .4, 0), (1.5, .5, 0)), ((.2, .2, 0), (.6, .7, 0))):
        start, end = np.array(place(start)), np.array(place(end))
        length = float(np.linalg.norm(end - start))
        clipped = clip_line_to_face(model, face, start, (end - start) / length)
        member = model.add_member([_line(model, tuple(start), tuple(end))])
        result = query_intersection(model, ("member", member), ("face", face))
        assert "plate_contact_within_tolerance" not in result.diagnostics
        for item, raw in zip(result.components, clipped.components, strict=True):
            if raw.first_parameter is not None:
                assert item.witnesses[0] == tuple(start + raw.first_parameter[0] / length * (end - start))
            else:
                assert item.first_parameter_range.lower == max(0.0, raw.first_parameter_range.lower) / length


def _seam(stored=True):
    model = GeometryModel()
    grid = {(x, y): model.add_point(x, y, 0) for x in range(3) for y in range(2)}
    shared = model.add_line(grid[1, 0], grid[1, 1])
    faces = []
    for x in (0, 1):
        sides = [model.add_line(grid[x, 0], grid[x + 1, 0]), shared, model.add_line(grid[x + 1, 1], grid[x, 1]), shared]
        if x == 0:
            sides[3] = model.add_line(grid[0, 1], grid[0, 0])
        else:
            sides[1] = model.add_line(grid[2, 0], grid[2, 1])
        faces.append(model.add_face(sides, **({"surface": Plane((x, 0, 0), (1, 0, 0), (0, 1, 0))} if stored else {})))
    return model, model.add_sheet(faces)


def test_member_through_a_seam_is_reported_once():
    """The clip gives the point to the plate that rounding picks; the other plate does not add it again."""
    for direction in DIRECTIONS:
        model, sheet = _seam()
        point, step = np.array((1.0, .35, 0.0)), np.array(direction)
        member = model.add_member([_line(model, tuple(point - step), tuple(point + step))])
        result = query_intersection(model, ("member", member), ("sheet", sheet))
        assert result.kind is IntersectionKind.CROSS and len(result.components) == 1
        assert "plate_contact_within_tolerance" not in result.diagnostics


@pytest.mark.parametrize("start, end", (((.4, .35, -5.4e-4 - .5 * T), (1.8, .27, 7.2e-4 - .5 * T)),
                                        ((1 + .9 * T, .3, .9 * T), (.568, 1.198, -.078)),
                                        ((.2, .3, -1e-5), (1.8, .31, 1e-5 - 1e-9))))
def test_flat_member_across_a_seam_is_one_contact(start, end):
    """It is within tolerance of both plates for much longer than a tolerance; it is attached once."""
    for ends in ((start, end), (end, start)):
        model, sheet = _seam()
        member = model.add_member([_line(model, *ends)])
        pair = ("member", member), ("sheet", sheet)
        result = query_intersection(model, *pair)
        assert result.classified and len(result.components) == 1
        apply_imprint(model, plan_imprint(model, *pair, policy="connect"), policy="connect")
        assert len(model.attachments) == 1


def test_connecting_one_pair():
    """A member through a side is attached; a contact that the planner leaves out stops with an error."""
    for y in (.1, .2, .3, .4):
        for direction in DIRECTIONS[:3]:
            model = GeometryModel()
            face, _loops = _plate(model, SQUARE, _place("flat"))
            sheet = model.add_sheet([face])
            point, step = np.array((1.0, y, 0.0)), np.array(direction)
            member = model.add_member([_line(model, tuple(point - step), tuple(point + step))])
            plan = plan_imprint(model, ("member", member), ("sheet", sheet), policy="connect")
            apply_imprint(model, plan, policy="connect")
            assert len(model.attachments) == 1
    model = GeometryModel()
    face, _loops = _plate(model, SQUARE, _place("flat"))
    sheet = model.add_sheet([face])
    member = model.add_member([_line(model, (.4, .5, .5 * T), (1.2, .6, .1))])
    plan = plan_imprint(model, ("member", member), ("sheet", sheet), policy="connect")
    with pytest.raises(GeometryError, match="does not place that contact"):
        apply_imprint(model, plan, policy="connect")


def test_applying_the_same_plan_twice_changes_nothing():
    """Also when the contacts are within tolerance only, and the attachments are checked."""
    model = GeometryModel()
    grid = {(x, y): model.add_point(x, y, 0) for x in range(3) for y in range(3)}
    lines = {}

    def line(a, b):
        key = tuple(sorted((a, b)))
        if key not in lines:
            lines[key] = model.add_line(grid[key[0]], grid[key[1]])
        return lines[key]

    faces = []
    for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        ring = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]
        faces.append(model.add_face([line(a, b) for a, b in zip(ring, ring[1:] + ring[:1])],
                                    surface=Plane((x, y, 0), (1, 0, 0), (0, 1, 0))))
    points = [model.add_point(*point) for point in ((.4, -.5 * T, .5 * T), (1.2, T, .5 * T), (1.7, .1, .5 * T))]
    member = model.add_member([model.add_line(*points[:2]), model.add_line(*points[1:])])
    plan = plan_imprint(model, ("member", member), ("sheet", model.add_sheet(faces)), policy="connect")
    assert "plate_contact_within_tolerance" in plan.result.diagnostics
    assert not apply_imprint(model, plan, policy="connect").reused
    before = model.revision, dict(model.attachments)
    assert before[1] and apply_imprint(model, plan, policy="connect").reused
    assert before == (model.revision, dict(model.attachments))


def _state(model):
    return (model.revision, model.last_change_set, dict(model._next_id), dict(model._next_structural_id),
            set(model.vertices), set(model.edges), set(model.faces), set(model.attachments), set(model.junctions))


def test_failed_connection_leaves_the_model_as_it_was():
    model, sheet = _seam(stored=False)                          # such plates are not connected by the batch planner
    member = model.add_member([_line(model, (1 + .5 * T, .3, -.5 * T), (.733, 1.259, -.0968))])
    plan = plan_imprint(model, ("member", member), ("sheet", sheet), policy="connect")
    assert "plate_contact_within_tolerance" in plan.result.diagnostics and plan.batch_plan is None
    before = _state(model)
    with pytest.raises(GeometryError):
        apply_imprint(model, plan, policy="connect")
    assert _state(model) == before


@pytest.mark.parametrize("tip, attached", (((1 + .5 * T, .3, .5 * T), True), ((1 + .5 * T, 0, .8 * T), False),
                                           ((1 - .5 * T, .3, .9 * T), False), ((.5, .3, .5 * T), True)))
def test_connecting_a_member_whose_own_joint_touches_the_plate(tip, attached):
    """The planner lists the joint of the two edges as a contact, but of no plate: that attaches nothing."""
    model = GeometryModel()
    face, _loops = _plate(model, SQUARE, _place("flat"))
    points = [model.add_point(*point) for point in ((.5, .2, .5), tip, (1.5, .3, .5))]
    member = model.add_member([model.add_line(*points[:2]), model.add_line(*points[1:])])
    pair = ("member", member), ("sheet", model.add_sheet([face]))
    assert query_intersection(model, *pair).components
    if attached:
        apply_imprint(model, plan_imprint(model, *pair, policy="connect"), policy="connect")
        assert len(model.attachments) == 1
        return
    before = _state(model)
    with pytest.raises(GeometryError, match="does not place that contact"):
        apply_imprint(model, plan_imprint(model, *pair, policy="connect"), policy="connect")
    assert _state(model) == before


@pytest.mark.parametrize("outside", (.5, 0.0, -.5))
def test_connecting_a_member_along_an_oblique_side(outside):
    """It is attached over the whole stretch, or refused; it never stays loose without a word."""
    corners = [(0, 0), (2, .5), (2.7, 1.9), (.7, 1.4)]
    along = np.subtract(corners[3], corners[2]) / np.linalg.norm(np.subtract(corners[3], corners[2]))
    away = outside * T * np.array((along[1], -along[0]))
    model = GeometryModel()
    face, _loops = _plate(model, [corners], _place("flat"))
    start, end = (np.array(corners[2]) + station * along + away for station in (.3, 2.6))
    member = model.handle("member", model.add_member([_line(model, (*start, 0), (*end, 0))]))
    sheet = model.handle("sheet", model.add_sheet([face]))
    result = query_intersection(model, member, sheet)
    assert result.classified and result.kind is IntersectionKind.OVERLAP_CURVE
    if outside > 0:
        before = _state(model)
        with pytest.raises(GeometryError, match="does not place that contact"):
            apply_imprint(model, plan_imprint(model, member, sheet, policy="connect"), policy="connect")
        assert before == _state(model)
    else:
        apply_imprint(model, plan_imprint(model, member, sheet, policy="connect"), policy="connect")
    assert len(model.attachments) == (0 if outside > 0 else 1)


def test_result_names_the_tolerance_of_a_very_large_plate():
    plate = [[(1e4 * x, 1e4 * y) for x, y in SQUARE[0]]]
    answers, _truth, _length = _ask(plate, (1e4 + 5e-9, 4e3, -1), (1e4 + 5e-9, 4e3, 1))
    for result, spans in answers:
        assert spans and result.tolerance_used >= 5e-9
    answers, _truth, _length = _ask(plate, (1e4 + 5e-8, 4e3, -1), (1e4 + 5e-8, 4e3, 1))
    assert all(result.kind is IntersectionKind.DISJOINT for result, _spans in answers)


def test_random_members_against_the_exact_calculation():
    rng = np.random.default_rng(20261224)
    for index in range(160):
        shape = list(SHAPES.values())[index % 3]
        loop = shape[rng.integers(len(shape))]
        k = rng.integers(len(loop))
        a, b = np.array(loop[k], dtype=float), np.array(loop[(k + 1) % len(loop)], dtype=float)
        side = (b - a) / np.linalg.norm(b - a)
        point = np.array((*(a + rng.choice((0.0, rng.random())) * (b - a)), 0.0))
        point += np.array((side[1], -side[0], 0.0)) * T * rng.choice((-3, -.5, 0, 0, .5, .9, 1.1, 3))
        step = rng.normal(size=3) * (1, 1, rng.choice((0.0, 1.0, 1e-3)))
        start = point if rng.random() < .3 else point - step
        _check(shape, start, point + rng.uniform(.3, 2) * step, _place(("flat", "tilted", "far")[rng.integers(3)]))
