"""Fields on one cylinder with two straight sides along the axis and ends that are cut in any way (``anygeometry.plate_fields``)."""
from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest

import anygeometry as ag
from anygeometry import survey_intersections
from anygeometry.nurbs import NurbsCurve
from anygeometry.plate_fields import _STRIP, _across, _apart, _as_spline, _heights, plate_fields
from anygeometry.rational_conic_span import RationalConicSpan
from test_curved_rectangles import FAR, HERE, HIGH, KINDS, PITCH, R, Shell, assert_none, assert_rectangle, numbers, spline
from test_intersection_survey import POLICY, operands
from test_plate_fields import codes, fields, placed

PLACE = 1e-8                                                # the tolerance of the plates here


def cut(shell, one, two, level, slope=0., turned=0., stored="ellipse", back=False):
    """An end from one angle to another on the plane ``level + slope * R * cos(angle - turned)`` above the origin; the heights of its ends."""
    height = lambda angle: level + slope * R * math.cos(angle - turned); ends = [shell.point(angle, height(angle)) for angle in (one, two)]
    u = R * shell.side + slope * R * math.cos(turned) * shell.axis; v = R * shell.over + slope * R * math.sin(turned) * shell.axis
    centre = shell.origin + level * shell.axis
    if stored == "conic":
        curve = RationalConicSpan(*(tuple(map(float, item)) for item in (centre, u, v)), (math.tan(one / 2), math.tan(two / 2)))
    else:
        curve = ag.EllipticArc(centre, u, v, one, two - one)
    if stored == "spline":
        found = _as_spline(curve, np.zeros(3)); curve = NurbsCurve(2, found.knots, [tuple(item) for item in found.controls], tuple(found.weights))
    if back:                                                # stored from its other end
        curve = {"conic": lambda: replace(curve, domain=curve.domain[::-1]), "ellipse": lambda: ag.EllipticArc(centre, u, v, two, one - two),
                 "spline": lambda: replace(curve, controls=curve.controls[::-1], weights=curve.weights[::-1])}[stored]()
    shell.edges[frozenset(ends)] = shell.model.add_curve(*ends[::-1] if back else ends, curve)
    return (one, height(one)), (two, height(two))


def strip(shell, lower, upper, **settings):
    """The only field of a plate between ends of pieces ``(from, to, level, slope, turned)``; the lower ones go up in angle, as the upper ones."""
    stored = settings.pop("stored", "ellipse"); corners = []
    for pieces in (lower, upper):
        found = [cut(shell, *piece, stored=stored) for piece in pieces]; places = [one for one, _two in found] + [found[-1][1]]
        corners += places if pieces is lower else places[::-1]
    shell.add(corners, **settings); field, = fields(shell.model).fields; return field


def assert_strip(field, shell, sides, ends, angle, near=1e-9, proven=True):
    """With the positions of the ends along the axis of the shell, from its origin."""
    assert field.shape == _STRIP and field.curved and field.proven == proven and field.axial_length is field.length is field.width is None
    assert field.radius == pytest.approx(R, rel=1e-14) and field.arc_width == field.radius * field.angle
    assert field.angle == pytest.approx(angle, abs=near) and sorted(field.side_lengths) == pytest.approx(sorted(sides), abs=near)
    point, along = map(np.array, field.axis); way = along @ shell.axis; start = (point - shell.origin) @ shell.axis
    assert abs(way) == pytest.approx(1., abs=1e-15) and np.linalg.norm(point - shell.origin - start * shell.axis) <= near
    assert min(map(min, field.ends)) == pytest.approx(-max(map(max, field.ends)), abs=near)
    found = sorted(tuple(sorted(start + way * at for at in end)) for end in field.ends)
    for (low, high), (least, most) in zip(found, sorted(ends)):
        assert least - PLACE - near <= low <= least + near and most - near <= high <= most + PLACE + near


# ---------------------------------------------------------------------- calculated by hand
SIN, COS, SIXTH = math.pi / 2, 0., math.pi / 6              # a plane at 45 degrees goes up with 6 m times the sine, or cosine, of the angle
CASES = {
    "one cut": ([(0., SIXTH, 0.)], [(0., SIXTH, 4., 1., SIN)], (4., 7.), ((0., 0.), (4., 7.)), SIXTH),
    "apart": ([(0., SIXTH, 0., -1., SIN)], [(0., SIXTH, 4., 1., SIN)], (4., 10.), ((-3., 0.), (4., 7.)), SIXTH),
    "parallel": ([(0., SIXTH, 0., 1., SIN)], [(0., SIXTH, 4., 1., SIN)], (4., 4.), ((0., 3.), (4., 7.)), SIXTH),
    "top inside": ([(-2 * SIXTH, 2 * SIXTH, 0.)], [(-2 * SIXTH, 2 * SIXTH, 1., 1., COS)], (4., 4.), ((0., 0.), (4., 7.)), 4 * SIXTH),
    "top and bottom inside": ([(-2 * SIXTH, 2 * SIXTH, 0., -1., COS)], [(-2 * SIXTH, 2 * SIXTH, 1., 1., COS)], (7., 7.), ((-6., -3.), (4., 7.)), 4 * SIXTH),
    "arc and cut": ([(0., 3 * SIXTH, 0.)], [(0., SIXTH, 4.), (SIXTH, 3 * SIXTH, 1., 1., SIN)], (4., 7.), ((0., 0.), (4., 7.)), 3 * SIXTH),
    "cut, arc and cut": ([(0., 3 * SIXTH, 0.)], [(0., SIXTH, 7., -1., SIN), (SIXTH, 2 * SIXTH, 4.), (2 * SIXTH, 3 * SIXTH, 7., -1., COS)],
                         (7., 7.), ((0., 0.), (4., 7.)), 3 * SIXTH),
    "overlapping, parallel": ([(0., SIXTH, 0., 1., SIN)], [(0., SIXTH, 1., 1., SIN)], (1., 1.), ((0., 3.), (1., 4.)), SIXTH),
}


@pytest.mark.parametrize("place", [HERE, FAR])
@pytest.mark.parametrize("stored", ["ellipse", "spline", "conic"])
@pytest.mark.parametrize("case", CASES)
def test_a_strip_has_its_sides_its_arc_and_where_its_ends_are(case, stored, place):
    lower, upper, sides, ends, angle = CASES[case]
    if stored == "conic" and min(piece[0] for piece in lower) < 0.:                 # its parameter is not below 0
        lower, upper = ([(one + 2 * SIXTH, two + 2 * SIXTH, level, *([slant[0], slant[1] + 2 * SIXTH] if slant else [])) for one, two, level, *slant in end]
                        for end in (lower, upper))
    if stored == "spline" and place is FAR:
        place = (300., -200., 100.), *FAR[1:]                # tens of kilometres away the model refuses some outlines with splines
    shell = Shell(place); assert_strip(strip(shell, lower, upper, stored=stored), shell, sides, ends, angle, near=1e-9 if place is HERE else 5e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_a_strip_may_be_on_a_cylinder_that_is_stored_in_any_way(kind):
    lower, upper, sides, ends, angle = CASES["apart"]; shell = Shell(FAR); assert_strip(strip(shell, lower, upper, kind=kind), shell, sides, ends, angle, 5e-9)


def test_the_first_end_is_the_one_that_the_axis_comes_from():
    lower, upper, *_rest = CASES["apart"]
    for kind in KINDS:
        shell = Shell(); field = strip(shell, lower, upper, kind=kind); point, along = map(np.array, field.axis); (a, b), (c, d) = field.ends
        assert a <= b < c <= d; places = [(np.array(item) - point) @ along for line in field.loops[0] for item in line.points]
        assert min(places) >= a and max(places) <= d and a == pytest.approx(min(places), abs=1e-9) and d == pytest.approx(max(places), abs=1e-9)


def test_a_strip_may_go_over_several_plates():
    shell = Shell(); stops = [0., SIXTH, 2 * SIXTH, 3 * SIXTH]
    for one, two in zip(stops, stops[1:]):
        below, above = cut(shell, one, two, 0.), cut(shell, one, two, 4., 1., SIN)
        shell.line(below[0], above[0]); shell.line(below[1], above[1]); shell.add([*below, *above[::-1]])
    field, = fields(shell.model).fields; assert len(field.cells) == 3; assert_strip(field, shell, (4., 10.), ((0., 0.), (4., 10.)), 3 * SIXTH)


def test_a_survey_gives_the_same_strip_without_proof():
    shell = Shell(); lower, upper, sides, ends, angle = CASES["one cut"]; whole = strip(shell, lower, upper); model = shell.model
    field, = plate_fields(model, survey_intersections(model, operands(model), policy=POLICY)).fields
    assert_strip(field, shell, sides, ends, angle, proven=False); assert (field.ends, field.side_lengths) == (whole.ends, whole.side_lengths)


def test_other_fields_have_none_of_the_numbers_of_a_strip():
    shell = Shell(); shell.panel(); field, = fields(shell.model).fields; assert_rectangle(field, shell); assert field.side_lengths is None is field.ends
    model = ag.GeometryModel(); model.add_plate(model.add_points([(0, 0, 0), (4, 0, 0), (4, 1, 0), (0, 1, 0)])); field, = fields(model).fields
    assert field.shape == "rectangle" and field.side_lengths is None is field.ends


# ---------------------------------------------------------------------- the whole end counts
@pytest.mark.parametrize("bump", [1e-3, 1e-6, 3e-8, .3])
def test_a_top_between_the_points_of_a_line_counts(bump):
    """A spline end that is level but for a bump in a sixteenth of it, between two of the 17 points."""
    shell = Shell(); stops = [k / 64 for k in (0, 32.4, 33, 33.6, 64)]; angles = [stop * PITCH for stop in stops]
    curve = spline(shell, angles, HIGH, turns=stops); rises = [0., 0., 0., bump, 0., bump, 0., 0., 0.]
    bent = NurbsCurve(2, curve.knots, [(*point[:2], point[2] + rise) for point, rise in zip(curve.controls, rises)], curve.weights, curve.domain)
    ends = shell.point(0., HIGH), shell.point(PITCH, HIGH); shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, bent)
    shell.panel(); field, = fields(shell.model).fields; assert field.shape == _STRIP
    top = max(bent.evaluate(np.linspace(*(bent.domain[0] + part * (bent.domain[1] - bent.domain[0]) for part in (.5, .54)), 200001))[:, 2])
    assert top > HIGH + bump / 3 and all(point[2] <= HIGH + 1e-9 for line in field.loops[0] for point in line.points)
    assert_strip(field, shell, (HIGH, HIGH), ((0., 0.), (HIGH, top)), PITCH, near=2e-9)


@pytest.mark.parametrize("seed", range(12))
def test_the_ends_hold_every_point_and_are_no_more_than_the_tolerance_too_wide(seed):
    r = np.random.default_rng(seed); place = tuple(r.uniform(-50, 50, 3)), tuple(r.normal(size=3)), tuple(r.normal(size=3)); shell = Shell(place)
    low = r.uniform(.1, 1.); high = low + r.uniform(.2, 1.9); stored = ("ellipse", "spline", "conic")[seed % 3]
    lower, upper = ([(low, high, level, r.uniform(-.8, .8), r.uniform(-3, 3))] for level in (0., 25.)); field = strip(shell, lower, upper, stored=stored)
    assert field.shape == _STRIP; point, along = map(np.array, field.axis); angles = np.linspace(low, high, 20001); found = []
    for (_one, _two, level, slope, turned), in (lower, upper):
        at = (shell.origin + (level + slope * R * np.cos(angles - turned))[:, None] * shell.axis - point) @ along; found.append((at.min(), at.max()))
    for (least, most), (a, b) in zip(sorted(found), field.ends):
        assert a <= least + 1e-12 and b >= most - 1e-12 and least - a <= 2 * PLACE and b - most <= 2 * PLACE


# ---------------------------------------------------------------------- ends that overlap along the axis
def facing(gap, turn=2 * SIXTH, size=math.sqrt(2.)):
    """The lower end has its top, and the upper one its bottom, in the middle, ``gap`` apart, and both are on a slope: 6 cos + 6 sin of the angle is
    6 sqrt(2) cos(angle - 45 degrees)."""
    return [(-turn, turn, -6., size, math.pi / 4)], [(-turn, turn, 6. + gap, size, 3 * math.pi / 4)]


@pytest.mark.parametrize("stored", ["ellipse", "spline"])
@pytest.mark.parametrize("gap", [1., .1, 1e-2])
def test_ends_that_overlap_along_the_axis_but_do_not_meet_are_given(gap, stored):
    shell, turn, size = Shell(), 2 * SIXTH, math.sqrt(2.); field = strip(shell, *facing(gap), stored=stored); half = 6 * math.sin(turn); top = 6 * size - 6
    assert_strip(field, shell, (6. + gap, 6. + gap), ((-3 - half, top), (gap - top, 3 + half + gap)), 2 * turn); assert field.ends[1][0] < field.ends[0][1]


@pytest.mark.parametrize("stored", ["ellipse", "spline"])
@pytest.mark.parametrize("gap, one", [(.5, True), (1e-3, True), (5e-8, True), (1.1e-8, True), (9e-9, False), (0., False), (-5e-8, False), (-1e-2, False), (-3., False)])
def test_ends_that_touch_or_cross_or_are_within_a_place_of_each_other_are_none(gap, one, stored, monkeypatch):
    """The model refuses most of these outlines before; so the upper end of a good one is moved down in what the shape is read from."""
    import anygeometry.plate_fields as module
    given, real = [], module._rolled; monkeypatch.setattr(module, "_rolled", lambda *args, **more: given.append(args) or real(*args, **more))
    shell = Shell(); field = strip(shell, *facing(1.), stored=stored); loop, cells, plates, surfaces, curves, size = given[0]; assert field.shape == _STRIP
    down = lambda point, much: (point[0], point[1], point[2] + much * (gap - 1.)); moved, lines = {}, []
    for line in loop:
        curve, heights = curves[line.face][line.number], [point[2] for point in line.points]
        if len(heights) == 2:
            upper = [height == max(heights) for height in heights]
        else:
            upper = [heights[8] > .5] * len(heights)         # the middles are at 0 and 1
        if len(heights) > 2 and upper[8]:
            curve = replace(curve, center=down(curve.center, 1.), reversal_of=None) if stored == "ellipse" else replace(
                curve, controls=tuple(down(item, 1.) for item in curve.controls))
        moved[line.number] = curve; lines.append(replace(line, points=tuple(down(point, much) for point, much in zip(line.points, upper))))
    found = real(tuple(lines), cells, plates, surfaces, {loop[0].face: moved}, size, square=False)
    assert bool(found) == one and (not one or found[4] == pytest.approx((6. + gap, 6. + gap), abs=1e-9))


def test_an_outline_with_ends_that_cross_is_refused_by_the_model():
    with pytest.raises(ag.GeometryError, match="self-intersects"):
        strip(Shell(), *facing(-1e-2))


def test_ends_a_little_more_than_a_place_apart_that_do_not_overlap_need_no_proof():
    turn = 2 * SIXTH
    for gap in (3e-7, 1.5e-8):
        shell = Shell(); assert strip(shell, [(-turn, turn, -6., 1., COS)], [(-turn, turn, 6. + gap, -1., COS)]).shape == _STRIP


# ---------------------------------------------------------------------- beside the curved rectangle
@pytest.mark.parametrize("tilt, square", [(0., True), (5e-8, True), (9.9e-8, True), (1.01e-7, False), (3e-7, False), (1e-5, False)])
def test_a_strip_with_almost_square_ends_has_the_numbers_of_the_rectangle(tilt, square):
    shell = Shell(); rise = tilt * R * PITCH; shell.add([(0., 0.), (PITCH, 0.), (PITCH, HIGH + rise), (0., HIGH)]); field, = fields(shell.model).fields
    if square:
        assert_rectangle(field, shell, near=1e-7); assert field.axial_length == pytest.approx(HIGH + rise / 2, abs=1e-12); return
    assert_strip(field, shell, (HIGH, HIGH + rise), ((0., 0.), (HIGH, HIGH + rise)), PITCH)
    straight = Shell(); straight.panel(); other, = fields(straight.model).fields
    assert field.arc_width == pytest.approx(other.arc_width, abs=1e-9) and sum(field.side_lengths) / 2 == pytest.approx(other.axial_length + rise / 2, abs=1e-12)
    assert np.allclose(np.cross(field.axis[1], other.axis[1]), 0., atol=1e-15) and math.dist(field.axis[0], other.axis[0]) <= rise + 1e-9


@pytest.mark.parametrize("slope", [0., .5])
@pytest.mark.parametrize("piece, doubt", [(.3, []), (.0005, ["short_line"])])
def test_a_doubt_gives_no_numbers_for_a_strip_either(piece, doubt, slope):
    """An end with a piece that is larger, or smaller, than a place of 1 mm."""
    shell = Shell(model=placed(1e-3)); stop = piece / R
    field = strip(shell, [(0., stop, 0.), (stop, PITCH, 0.)], [(0., PITCH, HIGH, slope, SIN)]); assert codes(field) == doubt
    assert_none(field) if doubt else None; assert field.shape == ("curved" if doubt else _STRIP if slope else "curved rectangle")
    assert (field.ends is not None) == bool(slope and not doubt)


def test_an_outline_that_is_not_closed_gives_no_numbers_for_a_strip_either(monkeypatch):
    import anygeometry.plate_fields as module
    shell = Shell(); lower, upper, *_rest = CASES["one cut"]; strip(shell, lower, upper); monkeypatch.setattr(module, "_loops", lambda lines: None)
    field, = fields(shell.model).fields; assert field.shape == "unknown" and codes(field) == ["open_outline"] and numbers(field) == (None,) * 4
    assert field.side_lengths is None is field.ends


# ---------------------------------------------------------------------- what is none
def assert_no_strip(field):
    assert_none(field); assert field.side_lengths is None is field.ends


@pytest.mark.parametrize("lean, one", [(0., True), (5e-8, True), (2e-7, False), (1e-5, False)])
def test_a_side_that_is_not_along_the_axis_gives_no_strip(lean, one):
    """``lean`` in radians."""
    shell = Shell(); out = lean * HIGH / R; places = [(0., 0.), (PITCH, 0.), (PITCH + out, HIGH + .3), (0., HIGH)]
    ends = shell.point(*places[1]), shell.point(*places[2]); shell.edges[frozenset(ends)] = shell.model.add_line(*ends)
    shell.add(places); field, = fields(shell.model).fields; assert field.shape == _STRIP if one else assert_no_strip(field) is None


@pytest.mark.parametrize("over, one", [(.5, True), (.0101, True), (.0099, False), (1e-3, False), (1e-6, False)])
def test_a_piece_that_is_neither_along_the_axis_nor_clearly_across_it_gives_no_strip(over, one):
    """The last piece of the upper end goes down by .1 m, and round by ``over`` of that."""
    shell = Shell(); shell.add([(0., 0.), (PITCH, 0.), (PITCH, HIGH), (PITCH - .1 * over / R, HIGH + .1), (0., HIGH + .1)])
    field, = fields(shell.model).fields; assert field.shape == _STRIP if one else assert_no_strip(field) is None


def test_an_end_that_goes_back_or_has_a_step_gives_no_strip():
    for corners in ([(0., 0.), (.3, 0.), (.3, 4.), (.2, 4.5), (.25, 5.), (0., 5.5)], [(0., 0.), (.3, 0.), (.3, 4.), (.2, 4.5), (.2, 5.), (0., 5.5)]):
        shell = Shell(); shell.add(corners); field, = fields(shell.model).fields; assert_no_strip(field)


def test_a_slanted_end_that_leaves_the_cylinder_between_its_points_gives_no_strip():
    for out, one in ((0., True), (1e-5, False)):
        shell = Shell(); turns = [0., .03125, .034375, 1.]; curve = spline(shell, [turn * PITCH for turn in turns], HIGH, ((1, out),), turns)
        tilted = NurbsCurve(2, curve.knots, [(x, y, z + .5 * y) for x, y, z in curve.controls], curve.weights, curve.domain)
        rise = .5 * R * math.sin(PITCH); ends = shell.point(0., HIGH), shell.point(PITCH, HIGH + rise)
        shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, tilted); shell.add([(0., 0.), (PITCH, 0.), (PITCH, HIGH + rise), (0., HIGH)])
        field, = fields(shell.model).fields; assert field.shape == _STRIP if one else assert_no_strip(field) is None


def test_the_line_where_two_pipes_meet_is_no_end_of_a_strip():
    """A general curve, which would need a proof of its own."""
    model = ag.GeometryModel(); a, b, c, d = model.add_points([(R * math.cos(t), R * math.sin(t), z) for t, z in ((-.3, 0.), (.3, 0.), (.3, 9.), (-.3, 9.))])
    arc = lambda one, two, z, low, high: model.add_curve(one, two, ag.EllipticArc((0, 0, z), (R, 0, 0), (0, R, 0), low, high - low))
    model.add_face([arc(a, b, 0., -.3, .3), model.add_line(b, c), arc(d, c, 9., -.3, .3), model.add_line(d, a)], surface=ag.Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), R, 12., -1., 2.))
    p, q = model.add_points([(0, 5, 5), (12, 5, 5)]); size = 5.; circle = [model.add_point(x, size * math.cos(t), 5 + size * math.sin(t)) for x in (3., 9.) for t in (-2., -1.2)]
    ring = lambda one, two, x: model.add_curve(one, two, ag.EllipticArc((x, 0, 5), (0, size, 0), (0, 0, size), -2., .8))
    model.add_face([ring(circle[0], circle[1], 3.), model.add_line(circle[1], circle[3]), ring(circle[2], circle[3], 9.), model.add_line(circle[2], circle[0])],
                   surface=ag.Cylinder((2, 0, 5), (1, 0, 0), (0, 1, 0), size, 8., -2.5, 2.))
    found = [field for field in fields(model).fields if field.radius == R]; assert len(found) == 3 and all(len(field.loops) == 1 for field in found)
    above = max(found, key=lambda field: max(line.points[0][2] for line in field.loops[0])); assert sum(side.straight for side in above.sides) == 2
    for field in found:
        assert_no_strip(field)


def test_a_strip_with_an_opening_and_a_mitred_pipe_are_none():
    shell = Shell(); field = strip(shell, [(0., .5, 0.)], [(0., .5, 4., .5, SIN)]); assert field.shape == _STRIP; corners = [(.1, 1.), (.3, 1.), (.3, 3.), (.1, 3.)]
    ag.trim_face(shell.model, field.cells[0][0], [[ag.OrientedEdge(shell.line(one, two), True) for one, two in zip(corners, corners[1:] + corners[:1])]])
    field, = fields(shell.model).fields; assert len(field.loops) == 2; assert_no_strip(field)


# ---------------------------------------------------------------------- found by the reviews
def bent(shell, stops, heights, middles=None, weights=None):
    """An end as an exact quadratic spline through heights at angles, with these heights of the control points between them."""
    knots, controls, found = [0., 0., 0.], [], []
    for k, (low, high) in enumerate(zip(stops, stops[1:])):
        half = (high - low) / 2; out = R * (1 / math.cos(half) - 1); rise = (heights[k] + heights[k + 1]) / 2 if middles is None or middles[k] is None else middles[k]
        controls += [shell.at(low, heights[k]), shell.at((low + high) / 2, rise, out)]; found += [1., math.cos(half)]; knots += [k + 1.] * (2 if k < len(stops) - 2 else 3)
    curve = NurbsCurve(2, tuple(knots), [tuple(map(float, point)) for point in [*controls, shell.at(stops[-1], heights[-1])]], (*found, 1.))
    ends = shell.point(stops[0], heights[0]), shell.point(stops[-1], heights[-1]); shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, curve)
    return (stops[0], heights[0]), (stops[-1], heights[-1])


def between(shell, below, above, **settings):
    shell.add([*below, *above[::-1]], **settings); field, = fields(shell.model).fields; return field


@pytest.mark.parametrize("dip, one", [(3.9, True), (.5, True), (8e-9, False)])
def test_the_ends_of_a_field_of_almost_a_full_turn_are_compared_across_the_cut(dip, one):
    """Review: both upper corners are 40 nanoradians back, so that the first points of the two ends are on two sides of half a turn from the middle."""
    shell = Shell(); full, back = math.tau - 6e-8, 4e-8
    below = bent(shell, [0., 1., 2., 3., 4., 5., full], [0., 0., 1., 1., 0., 0., 0.])
    above = bent(shell, [-back, .5 - back, 1., 2., 3., 4., 5., full - back], [4.] * 8, [(dip * (1 + math.cos(.25)) - 4.) / math.cos(.25)] + [None] * 6)
    field = between(shell, below, above, start=-5e-8); assert (field.shape == _STRIP) == one and (one or field.ends is None)


@pytest.mark.parametrize("pieces", [1, 40, 63, 64, 200])
def test_the_number_of_pieces_of_the_ends_says_nothing(pieces):
    """Review: parallel ends half a metre apart."""
    shell = Shell(); stops = [.5 * k / pieces for k in range(pieces + 1)]; below, above = (bent(shell, stops, [6 * at + up for at in stops]) for up in (0., .5))
    field = between(shell, below, above); assert field.shape == _STRIP and field.side_lengths == pytest.approx((.5, .5), abs=1e-9)


@pytest.mark.parametrize("z, w", [((1269.6997428573447, 1270.3273517463679, 1269.6997428573447), (.2820754868848069, .3823034616479158, 1.1700047225278716e-06)),
                                  ((2000.012345678, 2002.012345678, 2000.012345678), (1., 1., 1.00001e-6))])
def test_very_uneven_weights_cost_no_digits(z, w):
    """Review: the lowest places of this end are its corners; it was given as 3.4 tolerances lower."""
    curve = NurbsCurve(2, (0, 0, 0, 1, 1, 1), tuple(zip((6., 5.9, 6.), (0., .3, .6), z)), w); line = SimpleNamespace(face=0, number=0, points=(curve.controls[0], curve.controls[2]))
    for shown in (curve, replace(curve, domain=curve.domain[::-1])):
        low, high = _heights(line, {0: {0: shown}}, (0., 0., 1.), (0., 0., 0.), 1e-8); top = max(curve.evaluate(np.linspace(0., 1., 20001))[:, 2])
        assert z[0] - 1e-8 <= low <= z[0] and top - 1e-9 <= high


@pytest.mark.parametrize("gap, one", [(4e-3, True), (1.1e-3, True), (9e-4, False)])
def test_ends_are_apart_by_the_place_of_their_plate(gap, one):
    """Review: a place is 1 mm; the ends go away from each other, or overlap where they do not meet."""
    shell = Shell(model=ag.GeometryModel(tolerance=replace(ag.GeometryModel().tolerance, length=1e-4))); stops = [k / 20 for k in range(11)]
    below, above = bent(shell, stops, [-4.8 * math.sin(at) for at in stops]), bent(shell, stops, [gap + 4.8 * math.sin(at) for at in stops])
    field = between(shell, below, above); assert (field.shape == _STRIP) == one


@pytest.mark.parametrize("steep, one", [(None, False), (1e-4, False), (.0099, False), (.0101, True), (.1, True)])
def test_a_step_within_one_curve_is_a_step(steep, one):
    """Review: a spline with a metre along the axis in its middle, or a metre almost along it. The same in three edges was none before."""
    shell = Shell(); turn = (steep or 0.) / R; stops = [0., .25, .25 + turn, .5]; heights = [4., 4., 5., 5.]; knots, controls, weights = [0., 0., 0.], [], []
    for k, (low, high) in enumerate(zip(stops, stops[1:])):
        half = (high - low) / 2; controls += [shell.at(low, heights[k]), shell.at((low + high) / 2, (heights[k] + heights[k + 1]) / 2, R * (1 / math.cos(half) - 1))]
        weights += [1., math.cos(half)]; knots += [k + 1.] * (2 if k < 2 else 3)
    curve = NurbsCurve(2, tuple(knots), [tuple(map(float, point)) for point in [*controls, shell.at(.5, 5.)]], (*weights, 1.))
    ends = shell.point(0., 4.), shell.point(.5, 5.); shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, curve)
    shell.add([(0., 0.), (.5, 0.), (.5, 5.), (0., 4.)]); field, = fields(shell.model).fields; assert field.shape == _STRIP if one else assert_no_strip(field) is None


@pytest.mark.parametrize("turns, one", [(0, True), (3, True), (10**7, False)])
def test_an_angle_far_from_0_has_fewer_digits(turns, one):
    """Review: with a start at 1e8 radians the bound was 22 nm within the end."""
    line = ag.EllipticArc((0., 0., 20.), (6., 0., 0.), (0., 6., 6.), .3 + turns * math.tau, .32456789); ends = [tuple(map(float, line.evaluate(at))) for at in (0., 1.)]
    found = _heights(SimpleNamespace(face=0, number=0, points=ends), {0: {0: line}}, (0., 0., 1.), (0., 0., 0.), 1e-8); assert bool(found) == one
    if one:
        assert found == pytest.approx((20 + 6 * math.sin(.3), 20 + 6 * math.sin(.62456789)), abs=1e-12)


@pytest.mark.parametrize("stored", ["ellipse", "spline", "conic"])
@pytest.mark.parametrize("gap", [.009, 1e-3, 1e-5])
def test_parallel_ends_may_be_near_each_other(gap, stored):
    """Review: 9 mm between two parallel cuts at 45 degrees, 3 m wide, were not shown."""
    shell = Shell(); field = strip(shell, [(0., .5, 0., 1., SIN)], [(0., .5, gap, 1., SIN)], stored=stored)
    top = 6 * math.sin(.5); assert_strip(field, shell, (gap, gap), ((0., top), (gap, top + gap)), .5)


def with_upper(curves, low, high, bottom=0., size=1e-3, residual=None):
    """A panel with a level lower end and these curves, ``(curve, from, to)`` with the angles and heights of their ends, as its upper one."""
    tolerance = replace(placed(size).tolerance, **({} if residual is None else dict(surface_residual=residual))); shell = Shell(model=ag.GeometryModel(tolerance=tolerance))
    for curve, one, two in curves:
        ends = shell.point(*one), shell.point(*two); shell.edges[frozenset(ends)] = shell.model.add_line(*ends) if curve is None else shell.model.add_curve(*ends, curve)
    shell.add([(low, bottom), (high, bottom), curves[-1][2], *(one for _curve, one, _two in curves[::-1])]); field, = fields(shell.model).fields; return field


@pytest.mark.parametrize("rise, one", [(4e-4, True), (7.5e-4, False)])
def test_the_steep_parts_of_an_end_count_together(rise, one):
    """Review: a place is 1 mm; each of the two curves of an end has a part that is steep and rises by less, but not both together."""
    def curve(start, height):
        shell, stops = Shell(), [start, start + .125, start + .1250002, start + .25]; heights = [height, height, height + rise, height + .1]; bent(shell, stops, heights)
        return next(iter(shell.model.edges.values())).curve, (stops[0], heights[0]), (stops[-1], heights[-1])
    field = with_upper([curve(0., 4.), curve(.25, 4.1)], 0., .5); assert field.shape == (_STRIP if one else "curved")


@pytest.mark.parametrize("ratio, one", [(1.0000005, False), (1.001, True)])
def test_a_chord_leans_everywhere_and_not_only_from_end_to_end(ratio, one):
    """Review: at the ends of a chord its angle changes less than in the middle."""
    turn = .001; up = 2 * R * turn / .01 / ratio
    field = with_upper([(None, (-turn, 4.), (turn, 4. + up))], -turn, turn, residual=1e-5); assert field.shape == (_STRIP if one else "curved")


@pytest.mark.parametrize("off, one", [(0., False), (1e-6, False), (-.001, True)])
def test_the_way_round_is_that_on_the_cylinder(off, one):
    """Review: an ellipse .08 mm outside the cylinder that rises by 100 m for a metre round it, or a little less; a place is 1 mm."""
    radius = R + 8e-5; size = 100 * R * (1 + off) + (.012 if off >= 0. else 0.); line = ag.EllipticArc((0., 0., 15.), (radius, 0., 0.), (0., radius, size), -.015, .03)
    found = _across([SimpleNamespace(face=0, number=0, points=(tuple(line.evaluate(0.)), tuple(line.evaluate(1.))))], True, {0: {0: line}},
                    ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), (0., 0., 0.), R, 1e-3); assert found == one


@pytest.mark.parametrize("gap, one", [(78e-9, False), (1e-6, True)])
def test_ends_on_plates_with_axes_that_part_are_compared_at_one_angle(gap, one):
    """Review: the upper end is on a cylinder with its axis .5 micrometres beside the other one, and so nearer to the axis at an angle."""
    aside = 5e-7 * np.array((-math.sin(.8), math.cos(.8))); given = {0: {}}; lines = [[], []]; heights = [], []
    for which, stops in enumerate([[-.2, 0., .8, 1.08]] * 2):
        for low, high in zip(stops, stops[1:]):
            slope = 6. if not which or low == 0. else -24. if low < 0. else 84.; base = 0. if not which else gap
            c = aside if which else np.zeros(2); bend = R * (math.sin(.8) if low == .8 else 0.) + c[1]
            level = base + (0. if not which or low == 0. else (6 * math.sin(.8) + c[1] - slope / 6 * bend) if low == .8 else c[1] - slope / 6 * bend)
            curve = ag.EllipticArc((*c, level + (slope / 6 * c[1] if which else 0.)), (R, 0., 0.), (0., R, slope), low, high - low); number = len(given[0]); given[0][number] = curve
            lines[which].append(SimpleNamespace(face=0, number=number, points=tuple(tuple(map(float, curve.evaluate(at))) for at in (0., 1.))))
    axes = (1., 0., 0.), (0., 1., 0.), (0., 0., 1.); one_ = lines[0][0].points[0]; lower = [True, True, 1.28, one_, None, [], lines[0]]; upper = [True, False, -1.28, None, None, [], lines[1]]
    assert _apart(lower, upper, given, axes, (0., 0., 0.), 1e-8, R, 3e-8 + 1e-7 * R) == one


def test_a_gap_of_a_millimetre_between_long_smooth_ends_is_shown():
    """Review: almost all round, with cuts that rise by 30 m."""
    shell = Shell(); field = strip(shell, [(-3.05, 3.05, 0., 5., SIN)], [(-3.05, 3.05, 1e-3, 5., SIN)]); assert field.shape == _STRIP


def test_a_short_arc_with_a_small_radius_of_its_own_can_be_steep():
    """3 mm that are .8 micrometres off the cylinder, as a circle of 1 m that is tilted: 240 m up for a metre round."""
    for rise, one in ((240., False), (90., True)):
        line = ag.EllipticArc((5., 0., 0.), (1., 0., 0.), (0., 1., rise), -.0015, .003); ends = tuple(tuple(map(float, line.evaluate(at))) for at in (0., 1.))
        found = _across([SimpleNamespace(face=0, number=0, points=ends)], True, {0: {0: line}}, ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), (0., 0., 0.), R, 1e-8)
        assert found == one


@pytest.mark.parametrize("backs", [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize("stored", ["ellipse", "spline", "conic"])
def test_which_way_the_pieces_of_an_end_are_stored_says_nothing(stored, backs):
    """Review: one cut in two pieces, one of them stored from its other end."""
    shell = Shell(); below = cut(shell, 0., .5, 0.); pieces = [cut(shell, low, high, 4., 1., SIN, stored, back) for low, high, back in zip((0., .2), (.2, .5), backs)]
    shell.add([*below, pieces[1][1], pieces[1][0], pieces[0][0]]); field, = fields(shell.model).fields; top = 4 + 6 * math.sin(.5)
    assert_strip(field, shell, (4., top), ((0., 0.), (4., top)), .5)


def leaning(curve, tolerance=1e-3):
    ends = tuple(tuple(map(float, curve.evaluate(at))) for at in (0., 1.))
    return _across([SimpleNamespace(face=0, number=0, points=ends)], True, {0: {0: curve}}, ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), (0., 0., 0.), R, tolerance)


def test_what_an_ellipse_moves_away_from_the_axis_is_not_its_way_round():
    """Review: it stays within .3 mm of the cylinder, and its first 4 mm of rise are too steep."""
    size = 2.666616652418568; assert not leaning(ag.EllipticArc((6 - size, 2., 4.), (size, -2., 0.), (.04, 0., 1.), 0., .03))


def test_all_that_a_steep_part_rises_and_falls_counts():
    """Review: a narrow span goes up by .74 mm, back, and up again; its control values are .9 mm apart. A place is 1 mm."""
    turn = 1e-6; one, two = np.array((R, 0.)), R * np.array((math.cos(turn), math.sin(turn))); rises = [0., 9e-4, 0., 0., 0., 0., 9e-4, 0.]
    places = [(*map(float, one + k / 7 * (two - one)), rise) for k, rise in enumerate(rises)]
    curve = NurbsCurve(7, (0.,) * 8 + (1.,) * 8, places, (1., 24., 1., 48., 48., 1., 24., 1.)); z = curve.evaluate(np.linspace(0., 1., 100001))[:, 2]
    assert np.abs(np.diff(z)).sum() > 1e-3 > np.ptp(z) and not leaning(curve)


@pytest.mark.parametrize("knot", [False, True])
def test_the_control_points_do_not_say_which_way_an_end_goes(knot):
    """Review: two of them, of hardly any weight, are on the other side of the axis; the end goes back by .3 mm in the last 20 mm that it falls."""
    full, last = .02, .01995; one, two = (np.array((R * math.cos(at), R * math.sin(at), z)) for at, z in ((full, 4.), (last, 3.98)))
    places = [(R * math.cos(at), R * math.sin(at), 4.) for at in (0., full / 6, -math.tau / 3, math.tau / 3, 5 * full / 6, full)]; weights = [1., 1., 1e-5, 1e-5, 1., 1.]
    knots = [0.] * 6 + [1.] * 5 + [2.] * 6
    if knot:                                                # the same curve with its first span in two halves
        rows = np.array([(*(w * np.array(place)), w) for place, w in zip(places, weights)]); low, high = [rows[0]], [rows[-1]]
        while len(rows) > 1:
            rows = (rows[:-1] + rows[1:]) / 2; low.append(rows[0]); high.append(rows[-1])
        found = [*low, *high[::-1][1:]]; places, weights = [tuple(row[:3] / row[3]) for row in found], [float(row[3]) for row in found]; knots = [0.] * 6 + [.5] * 5 + knots[6:]
    places += [tuple(one + k / 5 * (two - one)) for k in range(1, 6)]; weights += [1.] * 5
    curve = NurbsCurve(5, tuple(knots), [tuple(map(float, place)) for place in places], tuple(weights))
    field = with_upper([(curve, (0., 4.), (last, 3.98))], 0., last, residual=1e-3); assert_no_strip(field)


@pytest.mark.parametrize("more, one", [(9e-4, True), (1.1e-3, False)])
def test_a_curve_may_be_steep_from_end_to_end_by_its_small_steep_part_alone(more, one):
    """Review: a metre up with just enough lean, and then .9 mm almost straight up in the same curve; a place is 1 mm."""
    def curve(stops, heights):
        shell = Shell(); bent(shell, stops, heights); return next(iter(shell.model.edges.values())).curve, (stops[0], heights[0]), (stops[-1], heights[-1])
    lean = 1 / 99.95 / R; stops, heights = [0., lean, lean + 2e-7 / R], [4., 5., 5. + more]; assert R * stops[-1] < .01 * (heights[-1] - heights[0])
    field = with_upper([curve(stops, heights), curve([stops[-1], .07, .13], [heights[-1]] * 3)], 0., .13)
    assert field.shape == (_STRIP if one else "curved")
    if one:
        assert field.arc_width == pytest.approx(.13 * R) and sorted(field.side_lengths) == pytest.approx([4., 5. + more])


@pytest.mark.parametrize("back, one", [(4e-4, True), (9.5e-4, False)])
@pytest.mark.parametrize("split", [False, True])
def test_an_end_that_goes_back_is_none_in_one_curve_or_in_two(split, back, one):
    """Review: it goes back twice, once in each of two curves; a place is 1 mm."""
    stops, heights = [0., .25, .25 - back / R, .25 - 2 * back / R, .5], [4., 5., 5. + back / 4, 5. + back / 2, 6.]

    def curve(stops, heights):
        shell = Shell(); bent(shell, stops, heights); return next(iter(shell.model.edges.values())).curve, (stops[0], heights[0]), (stops[-1], heights[-1])
    field = with_upper([curve(stops[:3], heights[:3]), curve(stops[2:], heights[2:])] if split else [curve(stops, heights)], 0., .5)
    assert field.shape == (_STRIP if one else "curved")


@pytest.mark.parametrize("slope, one", [(98., True), (99.9, True), (100.1, False)])
def test_the_slope_of_an_end_is_exact_on_a_thin_tube_too(slope, one):
    """Review: a tube of 100 mm; a place of 1 mm is a fiftieth of its radius."""
    radius = .05; curve = ag.EllipticArc((0., 0., 1.), (radius, 0., slope * radius * -math.sin(.09)), (0., radius, slope * radius * math.cos(.09)), 0., .18)
    found = _across([SimpleNamespace(face=0, number=0, points=(tuple(map(float, curve.evaluate(0.))), tuple(map(float, curve.evaluate(1.)))))], True, {0: {0: curve}},
                    ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), (0., 0., 0.), radius, 1e-3); assert found == one


def raised(curve, degree):
    """A span of a spline as the same curve of a higher degree."""
    rows = np.array([(*(w * np.array(place)), w) for place, w in zip(curve.controls, curve.weights)])
    while len(rows) <= degree:
        share = (np.arange(len(rows) + 1) / len(rows))[:, None]; rows = share * np.vstack([rows[:1], rows]) + (1 - share) * np.vstack([rows, rows[-1:]])
    return NurbsCurve(degree, (0.,) * (degree + 1) + (1.,) * (degree + 1), [tuple(map(float, row[:3] / row[3])) for row in rows], tuple(map(float, rows[:, 3])))


@pytest.mark.parametrize("degree", [2, 3, 5, 7])
@pytest.mark.parametrize("radius, half", [(200., .02), (2000., .002), (6., .7)])
def test_a_large_radius_does_not_make_the_heights_uncertain(radius, half, degree):
    """Review: 8 m of a cylinder of 200 m, a place of 1e-9 m, and an end that is highest between its corners, with a high degree."""
    top = .26 * half; ends = [(radius * math.cos(at), radius * math.sin(at), 4. + radius * (math.cos(at - top) - 1.)) for at in (-half, half)]
    slopes = [(-math.sin(at), math.cos(at), -math.sin(at - top)) for at in (-half, half)]
    middle = tuple(a + radius * math.tan(half) * b for a, b in zip(ends[0], slopes[0]))
    curve = raised(NurbsCurve(2, (0.,) * 3 + (1.,) * 3, [ends[0], middle, ends[1]], (1., math.cos(half), 1.)), degree)
    line = SimpleNamespace(face=0, number=0, points=(ends[0], ends[1])); low, high = _heights(line, {0: {0: curve}}, (0., 0., 1.), (0., 0., 2.), 1e-9)
    assert high == pytest.approx(2., abs=5e-10) and high >= 2. and low == pytest.approx(ends[0][2] - 2., abs=5e-10)


@pytest.mark.parametrize("degree", [2, 7])
def test_what_is_cut_off_a_spline_does_not_make_its_heights_uncertain(degree):
    """Review: 6.6 m of an ellipse of 2 km by 10 km, kept as a small part of a long spline; a place of 1e-9 m."""
    radius, turn = 2000., math.pi / 4; height = lambda at: -9996. + 1e4 * math.cos(at); one, two = ((radius * math.cos(at), radius * math.sin(at), height(at)) for at in (-turn, turn))
    curve = raised(NurbsCurve(2, (0.,) * 3 + (1.,) * 3, [one, (radius / math.cos(turn), 0., -9996. + 1e4 / math.cos(turn)), two], (1., math.cos(turn), 1.)), degree)
    curve = replace(curve, domain=(.499, .501)); ends = tuple(tuple(map(float, curve.evaluate(at))) for at in (0., 1.))
    low, high = _heights(SimpleNamespace(face=0, number=0, points=ends), {0: {0: curve}}, (0., 0., 1.), (0., 0., 2.), 1e-9)
    assert high == pytest.approx(2., abs=5e-10) and high >= 2. - 4e-12 and low == pytest.approx(ends[0][2] - 2., abs=5e-10)


def test_a_strip_keeps_the_digits_of_a_trimmed_spline_with_uneven_weights():
    """Review: the last weight is 8e-5; a cylinder of 2 km and a place of 1e-9 m."""
    model = ag.GeometryModel(tolerance=placed(1e-9).tolerance); radius = 2000.
    curve = NurbsCurve(3, (0.,) * 4 + (1.,) * 4, ((2000., 0., 4.), (2000.0000000000002, .2699892020720687, 4.134994601036035), (
        1999.9999271116626, .5399568003515998, 4.2699784001758), (1999.9999271000004, .539999993439, 4.2699999967195)), (1., .6666933272583333, .33338666666618066, 8e-5), (.1, 1.))
    shell = Shell(radius=radius, model=model); low, high = (tuple(map(float, curve.evaluate(at))) for at in (0., 1.))
    one, two = ((math.atan2(place[1], place[0]), place[2]) for place in (low, high)); ends = shell.point(*one), shell.point(*two)
    shell.edges[frozenset(ends)] = model.add_curve(*ends, curve); shell.add([(one[0], 0.), (two[0], 0.), two, one]); field, = fields(model).fields
    assert field.shape == _STRIP and sorted(field.side_lengths) == pytest.approx([low[2], high[2]], abs=1e-9)
