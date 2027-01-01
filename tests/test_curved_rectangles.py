"""Fields on one cylinder with two straight sides along the axis and two arcs across it (``anygeometry.plate_fields``)."""
from dataclasses import replace
from fractions import Fraction
import math

import numpy as np
import pytest

import anygeometry as ag
from anygeometry import GeometryModel, plan_intersections, survey_intersections, to_dict
from anygeometry.arrangement_geometry import LinePath, freeze_edge
from anygeometry.branch_curves import BezierQuadricCurve, BezierRuledSupport
from anygeometry.extrusions import EllipseDirectrix
from anygeometry.nurbs import NurbsCurve
from anygeometry.rational_conic_span import RationalConicSpan
from anygeometry.plate_fields import _STRIP, DIRECTION_TOLERANCE, FieldLine, PlateDivision, PlateField, _around, _spline_around, plate_fields
from test_intersection_survey import POLICY, beam, operands, plate
from test_plate_fields import codes, fields, placed

R, HIGH, PITCH = 6., 4., math.tau / 48                      # a panel of ANYfem's tripod leg section: 4 m x .7854 m
HERE = (0., 0., 0.), (0., 0., 1.), (1., 0., 0.)
FAR = (3e4, -2e4, 1e4), (2., 1., 2.), (-1., 2., 0.)          # turned, and tens of kilometres away


def frame(place):
    origin, axis, side = (np.array(item, dtype=float) for item in place)
    axis /= np.linalg.norm(axis); side -= side @ axis * axis; side /= np.linalg.norm(side)
    return origin, axis, side, np.cross(axis, side)


class Shell:
    """Plates on one cylinder, by angle and height. Points and edges are shared; a plate can be stored in several ways."""

    def __init__(self, place=HERE, radius=R, model=None):
        self.model, self.radius, self.known, self.edges = model or GeometryModel(), radius, {}, {}
        self.origin, self.axis, self.side, self.over = frame(place)

    def at(self, angle, height, more=0.):
        return self.origin + height * self.axis + (self.radius + more) * (math.cos(angle) * self.side + math.sin(angle) * self.over)

    def point(self, angle, height):
        key = round(angle, 12), round(height, 12)
        if key not in self.known:
            self.known[key] = self.model.add_point(*self.at(angle, height))
        return self.known[key]

    def line(self, one, two, stored="ellipse"):
        """Between two places: along the axis, or round it at one height or on a slanted plane."""
        ends = self.point(*one), self.point(*two)
        if frozenset(ends) not in self.edges:
            if abs(one[0] - two[0]) < 1e-9:
                edge = self.model.add_line(*ends)
            elif stored == "arc":
                edge = self.model.add_arc(ends[0], self.model.add_point(*self.at((one[0] + two[0]) / 2, one[1])), ends[1])
            else:                                           # the height goes on with the sine of the angle from the middle
                middle, half = (one[0] + two[0]) / 2, (two[0] - one[0]) / 2
                rise = (two[1] - one[1]) / 2 / math.sin(half)
                u = self.radius * (math.cos(middle) * self.side + math.sin(middle) * self.over)
                v = self.radius * (math.cos(middle) * self.over - math.sin(middle) * self.side) + rise * self.axis
                edge = self.model.add_curve(*ends, ag.EllipticArc(
                    self.origin + (one[1] + two[1]) / 2 * self.axis, u, v, -half, 2 * half))
            self.edges[frozenset(ends)] = edge
        return self.edges[frozenset(ends)]

    def surface(self, kind="cylinder", start=0., sweep=math.tau):
        """The full turn from ``start`` on, between two heights beyond every plate here, in one of the ways to store it."""
        low, high = self.origin - 1. * self.axis, self.origin + 50. * self.axis
        if kind == "cylinder":
            return ag.Cylinder(low, self.axis, self.side, self.radius, 51., start, sweep)
        if kind == "turned":                                # the axis the other way, and from another direction
            return ag.Cylinder(high, -self.axis, self.over, self.radius, 51., math.pi / 2 - start, -sweep)
        if kind == "downwards":                             # as ANYfem's example: its normals point inwards
            return ag.Cylinder(high, self.axis, self.side, self.radius, -51., start, sweep)
        if kind == "cone":
            return ag.Cone(low, self.axis, self.side, self.radius, self.radius, 51., start, sweep)
        u, v = self.radius * self.side, self.radius * self.over
        if kind == "oblique":                               # an oblique section that is extruded
            u = u + .3 * self.axis
        return ag.ExtrudedSurface(EllipseDirectrix(low, u, v, start, sweep), 51. * self.axis)

    def add(self, corners, kind="cylinder", stored="ellipse", start=None):
        """A plate with these places round it."""
        start = min(angle for angle, _height in corners) - .1 if start is None else start
        return self.model.add_face([self.line(one, two, stored) for one, two in zip(corners, corners[1:] + corners[:1])],
                                   surface=self.surface(kind, start))

    def panel(self, low=0., high=PITCH, bottom=0., top=HIGH, below=(), above=(), **settings):
        """With points on the arc at the bottom and at the top."""
        return self.add([(low, bottom), *((angle, bottom) for angle in below), (high, bottom),
                         (high, top), *((angle, top) for angle in reversed(above)), (low, top)], **settings)


def numbers(field):
    return field.axial_length, field.arc_width, field.angle, field.axis


def assert_rectangle(field, shell, angle=PITCH, height=HIGH, near=1e-9):
    assert field.shape == "curved rectangle" and field.curved and field.proven
    assert field.length is None is field.width and field.radius == pytest.approx(shell.radius, rel=1e-14)
    assert field.axial_length == pytest.approx(height, abs=near) and field.arc_width == pytest.approx(shell.radius * angle, abs=near)
    assert field.angle == pytest.approx(angle, abs=near / shell.radius) and field.arc_width == field.radius * field.angle
    point, along = map(np.array, field.axis)
    assert np.linalg.norm(along) == pytest.approx(1., abs=1e-15) and abs(along @ shell.axis) == pytest.approx(1., abs=1e-15)
    away = point - shell.origin
    assert np.linalg.norm(away - away @ shell.axis * shell.axis) <= near


def assert_none(field):
    assert field.shape == "curved" and field.curved and numbers(field) == (None,) * 4 and field.length is None is field.width


def assert_strip(field, shell, sides, upper, near=1e-9):
    """No rectangle, but certain in all but its upper end: from ``upper[0]`` to ``upper[1]`` above the lower one."""
    assert field.shape == _STRIP and field.axial_length is None and sorted(field.side_lengths) == pytest.approx(sorted(sides), abs=near)
    assert field.angle == pytest.approx(PITCH, abs=near) and field.arc_width == field.radius * field.angle
    ends = field.ends if field.ends[0][1] - field.ends[0][0] < field.ends[1][1] - field.ends[1][0] else [(-b, -a) for a, b in field.ends[::-1]]
    assert [at - ends[0][0] for end in ends for at in end] == pytest.approx([0., 0., *upper], abs=near + 2e-8)


def as_planned(same, model):
    """The fields of a model from the plan of another one with the same plates, where the planner refuses the pairs of the first.

    The surfaces and the curves of edges in a plan are what is read, so these are put into it."""
    plan = plan_intersections(same, operands(same), policy=POLICY)
    def read(path):
        """The path with the curve of its edge in ``model``, which goes the same way."""
        curve = freeze_edge(model, path.source_edge)
        if not np.allclose(curve.evaluate(0.), path.curve.evaluate(0.), atol=1e-5):
            curve = {ag.EllipticArc: lambda: replace(curve, start_angle=curve.start_angle + curve.sweep_angle, sweep_angle=-curve.sweep_angle),
                     LinePath: lambda: LinePath(curve.end, curve.start), NurbsCurve: lambda: replace(curve, domain=curve.domain[::-1])}[type(curve)]()
        assert all(np.allclose(path.curve.evaluate(at), curve.evaluate(at), atol=1e-5) for at in (0., .5, 1.))
        return replace(path, curve=curve)
    return plate_fields(model, replace(
        plan, model_id=model.model_id, revision=model.revision, source_checksum=to_dict(model)["checksum"]["value"], arrangements=tuple(
            replace(item, support=model.faces[item.face_id].surface, paths=tuple(map(read, item.paths))) for item in plan.arrangements)))


KINDS = ["cylinder", "turned", "downwards", "cone", "extruded", "oblique"]


# ---------------------------------------------------------------------- what is one
@pytest.mark.parametrize("place", [HERE, FAR])
@pytest.mark.parametrize("stored", ["ellipse", "arc"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_panel_has_its_length_along_the_axis_and_its_width_along_the_arc(kind, stored, place):
    shell = Shell(place); shell.panel(kind=kind, stored=stored)
    field, = fields(shell.model).fields
    assert_rectangle(field, shell)
    assert len(field.sides) == 4 and max(side.length for side in field.sides if not side.straight) < R * PITCH     # that of its points


def test_a_flat_field_has_none_of_the_new_numbers():
    model = GeometryModel(); plate(model, (0, 0, 0), (4, 0, 0), (0, 2, 0))
    field, = fields(model).fields
    assert (field.shape, field.length, field.width) == ("rectangle", 4., 2.) and numbers(field) == (None,) * 4
    assert [PlateField.__dataclass_fields__[name].default for name in ("axial_length", "arc_width", "angle", "axis")] == [None] * 4


@pytest.mark.parametrize("place", [HERE, FAR])
@pytest.mark.parametrize("below, above", [((.05,), ()), ((.02, .09), (.03, .04, .11)), ((.0001,), (.13,))])
def test_an_arc_in_pieces_is_one_side(below, above, place):
    shell = Shell(place); shell.panel(below=below, above=above)
    field, = fields(shell.model).fields
    assert_rectangle(field, shell)
    assert len(field.sides) == 4 + len(below) + len(above)          # as before: each curved line is a side


def spline(shell, stops, height=0., out=(), turns=None):
    """An exact arc through these angles with one quadratic span between two of them; ``out``: how far the middles of the spans leave it."""
    knots, controls, weights = [0., 0., 0.], [], []
    turns = turns or [k / (len(stops) - 1) for k in range(len(stops))]; heights = height if isinstance(height, tuple) else (height,) * len(stops)
    for k, (low, high) in enumerate(zip(stops, stops[1:])):
        half = (high - low) / 2; more = dict(out).get(k, 0.) * 2 / math.cos(half)
        middle = shell.origin + (heights[k] + heights[k + 1]) / 2 * shell.axis
        controls += [shell.at(low, heights[k]), middle + (shell.at((low + high) / 2, 0., 0.) - shell.origin) * (1 / math.cos(half) + more / shell.radius)]
        weights += [1., math.cos(half)]; knots += [turns[k + 1]] * (2 if k < len(stops) - 2 else 3)
    controls.append(shell.at(stops[-1], heights[-1])); weights.append(1.)
    return NurbsCurve(2, tuple(knots), [tuple(map(float, point)) for point in controls], tuple(weights))


def with_top(shell, curve):
    """A panel with this curve as its upper end."""
    ends = shell.point(0., HIGH), shell.point(PITCH, HIGH); shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, curve)
    shell.panel(); field, = fields(shell.model).fields; return field


@pytest.mark.parametrize("stops", [(0., PITCH), (0., .05, PITCH), (0., .001, .1, PITCH)])
@pytest.mark.parametrize("place", [HERE, FAR])
def test_an_arc_may_be_a_spline(stops, place):
    shell = Shell(place); assert_rectangle(with_top(shell, spline(shell, stops, HIGH)), shell)


@pytest.mark.parametrize("out", [2e-2, 1e-5, -1e-3])
def test_a_spline_that_leaves_the_cylinder_between_its_points_is_no_arc(out):
    """The middle one of three spans lies between two of the 17 points of a line."""
    shell = Shell(); turns = [0., .03125, .034375, 1.]; stops = [turn * PITCH for turn in turns]
    assert_none(with_top(shell, spline(shell, stops, HIGH, ((1, out),), turns)))


@pytest.mark.parametrize("past", [PITCH + .05, PITCH + 1e-3])
def test_an_arc_that_goes_too_far_and_comes_back_is_none(past):
    shell = Shell(model=placed(1e-3)); assert_none(with_top(shell, spline(shell, (0., past, PITCH), (HIGH, HIGH + 3e-4, HIGH))))


def test_a_spline_with_very_uneven_weights_is_followed_too():
    shell = Shell(); curve = spline(shell, (0., PITCH), HIGH); one, two, three = curve.weights
    uneven = NurbsCurve(2, curve.knots, curve.controls, (one, two * 30, three * 900)); assert_rectangle(with_top(shell, uneven), shell)


def test_a_spline_that_goes_past_its_end_within_its_last_piece_is_none():
    """Review: an exact arc with another parameter, which turns back between the last two of 17 points, .2 mm past the corner."""
    from numpy.polynomial import polynomial as poly
    shell = Shell(); half = PITCH / 2; way = [0., 1.97 / .97, -1 / .97]             # s(t) = t (1.97 - t) / .97
    ends = shell.at(0., 0.), shell.at(half, 0.) / math.cos(half), shell.at(PITCH, 0.); weights = 1., math.cos(half), 1.
    bases = [poly.polypow([1., -way[1], -way[2]], 2), 2 * poly.polymul(way, [1., -way[1], -way[2]]), poly.polypow(way, 2)]
    pad = lambda item: np.pad(item, (0, 6 - len(item)))
    rows = [pad(sum(w * point[axis] * np.pad(base, (0, 5 - len(base))) for w, point, base in zip(weights, ends, bases))) for axis in (0, 1)]
    over = sum(w * np.pad(base, (0, 5 - len(base))) for w, base in zip(weights, bases))
    rows += [pad(poly.polymul(over, [HIGH + 4e-8, -4e-8])[:6]), pad(over)]
    control = np.array([[sum(math.comb(k, i) / math.comb(5, i) * row[i] for i in range(k + 1)) for row in rows] for k in range(6)])
    curve = NurbsCurve(5, (0,) * 6 + (1,) * 6, [tuple((item[:3] / item[3]).tolist()) for item in control], tuple(control[:, 3].tolist()))
    assert np.allclose(curve.evaluate(1.), shell.at(PITCH, HIGH), atol=1e-12)
    start = 0., HIGH + 4e-8; ends = shell.point(*start), shell.point(PITCH, HIGH); shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, curve)
    shell.add([(0., 0.), (PITCH, 0.), (PITCH, HIGH), start]); field, = fields(shell.model).fields; assert_none(field)


@pytest.mark.parametrize("over, one", [(1.000533, False), (.9999, True)])
def test_the_highest_point_of_a_spline_counts_and_not_that_of_its_points(over, one):
    """Review: a place is 1 mm; the bow is over, or under it, at a place between two of the 17 points."""
    shell = Shell(model=placed(1e-3)); curve = spline(shell, (0., PITCH / 2, PITCH), HIGH); p = 31 / 32
    a, w = over / 1.000533 * .0010005 / p ** 2, math.cos(math.pi / 96); rises = 0., a * p / w, a * (2 * p - 1), a * (2 * p - 1) / 2, 0.
    bent = NurbsCurve(2, curve.knots, [(*point[:2], point[2] + rise) for point, rise in zip(curve.controls, rises)], curve.weights)
    assert (with_top(shell, bent).shape == "curved rectangle") == one


@pytest.mark.parametrize("piece", [.003, .02])
@pytest.mark.parametrize("off, one", [(0., True), (1e-6, False)])
def test_a_short_arc_through_three_points_far_away_is_judged_by_where_it_goes(piece, off, one):
    """Rounding moves its centre and radius by much more than itself."""
    shell = Shell(FAR); ends = shell.point(0., HIGH), shell.point(piece, HIGH); middle = shell.model.add_point(*shell.at(piece / 2, HIGH + off))
    shell.edges[frozenset(ends)] = edge = shell.model.add_arc(ends[0], middle, ends[1]); assert abs(shell.model.arc_frame(edge).radius - R) > 1e-8
    shell.panel(above=(piece,)); field, = fields(shell.model).fields
    assert_rectangle(field, shell) if one else assert_strip(field, shell, (HIGH, HIGH), (HIGH, HIGH + off))


@pytest.mark.parametrize("place", [HERE, ((3e4, 0., 0.), HERE[1], HERE[2])])
@pytest.mark.parametrize("up, one", [(1e-10, False), (1e-11, True)])
def test_a_large_coordinate_across_the_axis_says_nothing_about_heights(up, one, place):
    """Review: a piece of .25 mm of the lower end leans by 4e-7, or by 4e-8, wherever the axis is."""
    shell = Shell(place); piece = 2.5e-4 / R; shell.known[round(piece, 12), 0.] = shell.model.add_point(*shell.at(piece, up))
    shell.known[round(piece, 12), round(up, 12)] = shell.point(piece, 0.)
    shell.add([(0., 0.), (piece, up), (PITCH, 0.), (PITCH, HIGH), (0., HIGH)]); field, = fields(shell.model).fields
    assert (field.shape == "curved rectangle") == one


@pytest.mark.parametrize("far", [(0., 0., 0.), (3e6, 0., 0.), (0., 3e6, 0.)])
@pytest.mark.parametrize("which, size, one", [("up", 1.5e-8, False), ("out", 1.5e-8, False), ("up", 5e-9, True), ("out", 5e-9, True)])
def test_a_bow_is_no_smaller_far_away(which, size, one, far):
    """Review: a place is 10 nm; the middle of an end is up, or out, by 15 nm, or by 5 nm, also 3,000 km away."""
    shell = Shell((far, *HERE[1:]), model=GeometryModel(tolerance=replace(GeometryModel().tolerance, surface_residual=1e-6)))
    curve = spline(shell, (0., PITCH), HIGH); points = [list(point) for point in curve.controls]
    way = shell.axis if which == "up" else math.cos(PITCH / 2) * shell.side + math.sin(PITCH / 2) * shell.over
    weight = curve.weights[1]; points[1] = tuple((np.array(points[1]) + size * (1 + weight) / weight * way).tolist())
    field = with_top(shell, NurbsCurve(2, curve.knots, [tuple(point) for point in points], curve.weights)); assert (field.shape == "curved rectangle") == one


@pytest.mark.parametrize("far", [(0., 0., 0.), (3e4, 0., 0.), (0., 0., 3e4)])
def test_a_large_coordinate_away_from_the_axis_says_nothing_about_angles(far):
    """A piece of .25 mm of the ruling at angle 0 goes round the axis by .1 nm: 4e-7 radians."""
    shell = Shell((far, *HERE[1:])); shell.known[0., 2.5e-4] = shell.model.add_point(*(shell.at(0., 2.5e-4) + 1e-10 * shell.over))
    shell.add([(0., 0.), (PITCH, 0.), (PITCH, HIGH), (0., HIGH), (0., 2.5e-4)]); field, = fields(shell.model).fields; assert_none(field)


@pytest.mark.parametrize("low, high", [(-1., 3e5), (3e5, -1.), (-3e5, 9.)])
@pytest.mark.parametrize("up, one", [(1e-10, False), (1e-11, True)])
def test_where_a_cylinder_is_stored_from_says_nothing_about_its_lines(up, one, low, high):
    """Review: a piece of .25 mm of the lower end leans by 4e-7, or by 4e-8, on a cylinder that starts far along its axis."""
    shell = Shell(); piece = 2.5e-4 / R; shell.surface = lambda kind, start: ag.Cylinder((0., 0., low), (0., 0., 1.), (1., 0., 0.), R, high - low, start, math.tau)
    shell.known[round(piece, 12), round(up, 12)] = shell.model.add_point(*shell.at(piece, up))
    shell.add([(0., 0.), (piece, up), (PITCH, 0.), (PITCH, HIGH), (0., HIGH)]); field, = fields(shell.model).fields
    assert (field.shape == "curved rectangle") == one


@pytest.mark.parametrize("out, one", [(0., True), (5e-9, True), (2e-8, False)])
def test_an_arc_may_be_a_conic_span(out, one):
    """Review: the planner makes such arcs where a plate meets the end of a cylinder."""
    shell, wide = Shell(model=GeometryModel(tolerance=replace(GeometryModel().tolerance, surface_residual=1e-6))), math.pi / 2
    for z in (0., HIGH):
        ends = shell.point(0., z), shell.point(wide, z)
        shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, RationalConicSpan((0, 0, z), (R, 0, 0), (0, R, 0), (0, 1)))
    shell.panel(high=wide); field, = fields(shell.model).fields; assert_rectangle(field, shell, wide)
    shell = Shell(model=GeometryModel(tolerance=shell.model.tolerance)); ends = shell.point(0., HIGH), shell.point(wide, HIGH); more = 2.4 * out
    shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, RationalConicSpan((-more, -more, HIGH), (R + more, more, 0), (more, R + more, 0), (0, 1)))
    shell.panel(high=wide); field, = fields(shell.model).fields; assert (field.shape == "curved rectangle") == one


def test_the_lean_of_an_arc_is_about_the_axis_of_the_cylinder():
    """Review: a circle of 2 cm with its centre off by 8 nm turns less about the axis than about itself; the lean is 1.0000002e-7."""
    radius, turn = .02, .5; model = GeometryModel()
    arc = lambda z, rise: ag.EllipticArc((8e-9, 0., z), (radius, 0., 0.), (0., radius, rise / math.sin(turn)), 0., turn)
    low, high = arc(-4., 0.), arc(0., 9.999998164596272e-10)
    a, b, c, d = (model.add_point(*map(float, curve.evaluate(at))) for curve, at in ((low, 0.), (low, 1.), (high, 1.), (high, 0.)))
    model.add_face([model.add_curve(a, b, low), model.add_line(b, c), model.add_curve(d, c, high), model.add_line(d, a)],
                   surface=ag.Cylinder((0., 0., -5.), (0., 0., 1.), (1., 0., 0.), radius, 9., -.1, math.tau))
    field, = fields(model).fields; assert field.shape == _STRIP and field.axial_length is None


def test_a_step_away_from_the_axis_turns_by_nothing(monkeypatch):
    """A line of a few nanometres straight out has no angle to divide its lean by; rounding can say otherwise on its own plate."""
    import anygeometry.plate_fields as module
    seen, real = [], module._rolled
    monkeypatch.setattr(module, "_rolled", lambda *given: seen.append(given) or real(*given))
    monkeypatch.setattr(module, "_around", lambda line, *given: 1e-20 if math.dist(line.points[0], line.points[-1]) < 1e-8 else _around(line, *given))
    shell = Shell(); shell.panel(); fields(shell.model); (loop, *given), = seen; at = next(
        index for index, line in enumerate(loop) if len(line.points) == 2)
    x, y, z = loop[at].points[-1]; out = replace(loop[at], points=((x, y, z), (x * (1 + 1e-9), y * (1 + 1e-9), z)))
    assert real(loop, *given) and real([*loop[:at + 1], out, *loop[at + 1:]], *given) == ()


@pytest.mark.parametrize("big", [3, 1000, 10**8])
@pytest.mark.parametrize("x, y", [(0, 0), (30000, -20000)])
def test_a_conic_span_of_almost_half_a_circle_is_an_arc(x, y, big):
    """Review: its middle control point is far away, it is judged in quarter turns."""
    shell = Shell(((x, y, 0), (0, 0, 1), (1, 0, 0))); wide = 2 * math.atan(big)
    for z in (0., HIGH):
        ends = shell.point(0., z), shell.point(wide, z); u, v = np.eye(3, dtype=int)[:2] * 6
        shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, RationalConicSpan((x, y, z), u.tolist(), v.tolist(), (0, big)))
    shell.panel(high=wide); field, = fields(shell.model).fields; assert_rectangle(field, shell, wide)


@pytest.mark.parametrize("a, b", [(0, .5), (.5, 1), (.2, 9), (9, .2), (1, 7), (2, 50), (50, 2), (1e8, 0), (1e8, 1e7), (0, 10**400), (10**400, 3)])
def test_where_a_conic_span_begins_says_nothing(a, b):
    shell = Shell(FAR); shell.panel(); plate, = fields(shell.model).plates; axes = shell.side, shell.over, shell.axis
    curve = RationalConicSpan(tuple(shell.origin.tolist()), tuple((R * shell.side).tolist()), tuple((R * shell.over).tolist()), (a, b))
    for ends in ((0, 1), (1, 0)):
        line = replace(plate.lines[0], points=tuple(tuple(map(float, curve.exact_point(at))) for at in ends))
        found = _around(line, {line.face: {line.number: curve}}, tuple(tuple(axis.tolist()) for axis in axes), plate)
        turn = 2 * math.atan2(b, 1) - 2 * math.atan2(a, 1) if max(a, b) < 1e300 else (math.pi if b > a else 2 * math.atan(b) - math.pi); assert found == pytest.approx(turn if ends[1] else -turn, abs=1e-10)


@pytest.mark.parametrize("stored", ["ellipse", "conic"])
@pytest.mark.parametrize("bow, one", [(9.8, True), (10.4, False)])
def test_the_bow_of_an_arc_far_along_the_axis_is_not_rounded(stored, bow, one):
    """Review: at 2**22 m a place has steps of 9e-10 m, and the tolerance of 9.4e-9 m is between a bow of 10 and one of 11 of these."""
    unit, far = Fraction(1, 2**30), 2**22; model = GeometryModel(tolerance=replace(GeometryModel().tolerance, length=float(161 * unit / 160)))
    shell = Shell(((0, 0, far), (0, 0, 1), (1, 0, 0)), model=model); low, high = 2 * math.atan(1 / 3), 2 * math.atan(3); out = Fraction(str(bow))
    for z in (0., HIGH):
        middle, rise = far + int(z) - unit * out * 3 / 2, unit * out * 5 / 2              # so high as its ends and out above them
        curve = RationalConicSpan((0, 0, middle), (6, 0, 0), (0, 6, rise), (Fraction(1, 3), 3)) if stored == "conic" else ag.EllipticArc(
            (0., 0., float(middle)), (6., 0., 0.), (0., 6., float(rise)), low, high - low)
        ends = [model.add_point(*map(float, curve.exact_point(at) if stored == "conic" else curve.evaluate(float(at)))) for at in (0, 1)]
        for angle, end in zip((low, high), ends):
            shell.known[round(angle, 12), z] = end
        shell.edges[frozenset(ends)] = model.add_curve(*ends, curve)
    shell.panel(low, high); field, = fields(model).fields; assert (field.shape == "curved rectangle") == one


@pytest.mark.parametrize("u, v, domain", [
    ((6, 0, 10**308), (0, 6, 10**308), (0, 1)), ((6, 0, 10**308), (0, 6, 10**308), (1, 0)), ((-6, 0, 10**308), (0, 6, -10**308), (10**9, 1)),
    ((6, 0, 10**308), (0, 6, 10**308), (0, 10**9)), ((10**400, 0, 0), (0, 6, 0), (0, 1))])
def test_a_conic_span_with_places_too_large_for_a_number_is_no_arc(u, v, domain):
    """Review: its points can be numbers, but not the control point between them."""
    shell = Shell(); shell.panel(); plate, = fields(shell.model).plates; line = replace(plate.lines[0], points=((6., 0., 0.), (0., 6., 0.)))
    curve = RationalConicSpan((0, 0, 0), u, v, domain)
    assert _around(line, {line.face: {line.number: curve}}, ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), plate) is None


@pytest.mark.parametrize("scale", [1e155, 1e-200])
def test_only_the_ratios_of_the_weights_of_a_spline_count(scale):
    """Review: the squares of these are too large, or too small, for a number."""
    shell = Shell(); curve = spline(shell, (0., PITCH), HIGH)
    assert_rectangle(with_top(shell, NurbsCurve(2, curve.knots, curve.controls, tuple(scale * weight for weight in curve.weights))), shell)


@pytest.mark.parametrize("step, one", [(3e-9, False), (2e-10, True)])
def test_the_ways_back_of_a_spline_count_together(step, one):
    """Review: 32 spans back, each of them by less than a place of 1e-8 m."""
    shell = Shell(); stops = (0., *(.05 - k * step / R for k in range(33)), PITCH); turns = [0., *(.51 + k * 1e-3 for k in range(33)), 1.]
    field = with_top(shell, spline(shell, stops, HIGH, turns=turns))
    assert_rectangle(field, shell) if one else assert_none(field)


def test_a_general_line_between_two_curved_surfaces_is_no_arc():
    """Review: a cubic extrusion along x cuts the cylinder in a line that turns back by .06 mm between two of its 17 points."""
    ys = 0., .6817910992, -.0928210450, R * math.sin(PITCH); lines = tuple((0., y, HIGH + k * 1e-9 / 3) for k, y in enumerate(ys))
    curve = BezierQuadricCurve(BezierRuledSupport(lines, (1., 0., 0.)), ag.Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), R, 51.), 0., 1.)
    y = curve.evaluate(np.linspace(0., 1., 2001))[:, 1]; assert (np.maximum.accumulate(y) - y).max() > 5e-5
    shell = Shell(); assert_none(with_top(shell, curve))


def test_a_general_line_is_no_arc_either_where_it_looks_straight():
    """Review: the first .6 mm of an end, which turn back by 47 nm; a place is 10 nm."""
    ys = [y * math.sin(1e-4) / math.sin(PITCH) for y in (0., .6817910992, -.0928210450, R * math.sin(PITCH))]
    curve = BezierQuadricCurve(BezierRuledSupport(tuple((0., y, HIGH + k * 1e-12 / 3) for k, y in enumerate(ys)), (1., 0., 0.)),
                               ag.Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), R, 51.), 0., 1.)
    shell = Shell(); ends = shell.point(0., HIGH), shell.point(1e-4, HIGH); shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, curve)
    shell.panel(above=(1e-4,)); field, = fields(shell.model).fields
    assert any(len(line.points) == 2 and math.dist(*line.points) < 1e-3 for line in field.loops[0]); assert_none(field)


def coarse():
    """A place is 1 mm, but a plate may have its edges 20 mm off its surface."""
    return GeometryModel(tolerance=replace(placed(1e-3).tolerance, surface_residual=.02))


@pytest.mark.parametrize("off, one", [(9.5e-4, False), (3e-4, True)])
def test_a_centre_and_a_radius_that_are_wrong_together_count_together(off, one):
    """Review: at its ends this ellipse is on the cylinder, and in its middle it is out by 1.6 times ``off``."""
    shell, wide = Shell(model=coarse()), 2.2; low, high = -wide, wide
    curve = ag.EllipticArc((-off * math.cos(wide), 0., HIGH), (R + off, 0., 0.), (0., R, 0.), low, high - low)
    ends = shell.point(low, HIGH), shell.point(high, HIGH); shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, curve)
    shell.panel(low, high); field, = fields(shell.model).fields; assert (field.shape == "curved rectangle") == one


@pytest.mark.parametrize("off, one", [(.009999, False), (.0098, True)])
def test_a_tilt_makes_a_circle_narrower_as_seen_along_the_axis(off, one):
    """Review: a place is 1 cm; the centre is off by a little less, and the tilt takes 2 micrometres more."""
    model = GeometryModel(tolerance=replace(placed(1e-2).tolerance, surface_residual=.1)); shell = Shell(model=model)
    for z in (0., HIGH):
        u = math.sqrt(R * R - .0049 ** 2), 0., .0049; curve = ag.EllipticArc((-off, 0., z), u, (0., R, 0.), -.1, .2)
        for angle, at in ((-.1, 0.), (.1, 1.)):
            shell.known[angle, z] = model.add_point(*curve.evaluate(at))
        ends = shell.point(-.1, z), shell.point(.1, z); shell.edges[frozenset(ends)] = model.add_curve(*ends, curve)
    shell.panel(-.1, .1); field, = fields(model).fields; assert (field.shape == "curved rectangle") == one


@pytest.mark.parametrize("wide, one", [(.21, True), (.214, False)])
def test_a_cubic_arc_may_use_the_whole_tolerance(wide, one):
    """Review: the usual cubic for an arc is out by 9.3 nm at .21 radians, and by 10.4 nm at .214; a place is 10 nm."""
    model = GeometryModel(); shell = Shell(model=GeometryModel(tolerance=replace(model.tolerance, surface_residual=1e-7))); reach = 4 / 3 * math.tan(wide / 4) * R; low, high = shell.at(0., HIGH), shell.at(wide, HIGH)
    ahead = lambda angle: math.cos(angle) * shell.over - math.sin(angle) * shell.side
    curve = NurbsCurve(3, (0.,) * 4 + (1.,) * 4, [tuple(map(float, point)) for point in (low, low + reach * ahead(0.), high - reach * ahead(wide), high)])
    ends = shell.point(0., HIGH), shell.point(wide, HIGH); shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, curve)
    shell.panel(high=wide); field, = fields(shell.model).fields; assert_rectangle(field, shell, wide) if one else assert_none(field)


def test_an_ellipse_at_a_height_too_small_for_products_is_no_error():
    """Review: a spline is refused with such a coordinate; the ellipse is not made into one."""
    shell = Shell(model=GeometryModel(tolerance=ag.TolerancePolicy(length=1e-9, surface_residual=1e-6)))
    curve = ag.EllipticArc((0., 0., 1e-160), (R, 0., 0.), (0., R + 1e-7, 0.), 0., .1); ends = shell.point(0., 0.), shell.point(.1, 0.)
    shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, curve); shell.panel(high=.1); fields(shell.model)


@pytest.mark.parametrize("back, one", [(.01025, False), (.0095, True)])
def test_a_way_back_is_as_long_as_it_is_where_the_spline_is(back, one):
    """Review: a place is 1 cm, and the end is 9.8 mm nearer to the axis than the cylinder of .6 m."""
    model = GeometryModel(tolerance=replace(placed(1e-2).tolerance, surface_residual=.1)); shell = Shell(radius=.6, model=model)
    inner = Shell(radius=.5902, model=model); stops = 0., .368, .368 - back / .6, .552, .8
    for angle in (0., .8):
        for z in (0., HIGH):
            shell.known[angle, z] = model.add_point(*inner.at(angle, z))
    curve = spline(inner, stops, (HIGH, HIGH + .001, HIGH + .004, HIGH + .008, HIGH))
    for z, kind in ((0., spline(inner, (0., .8), 0.)), (HIGH, curve)):
        ends = shell.point(0., z), shell.point(.8, z); shell.edges[frozenset(ends)] = model.add_curve(*ends, kind)
    shell.panel(high=.8); field, = fields(model).fields; assert (field.shape == "curved rectangle") == one


@pytest.mark.parametrize("out, one", [(1.8e-7, False), (8e-8, True)])
def test_the_pieces_of_a_straight_side_go_one_way_also_as_seen_from_the_side(out, one):
    """Review: the middle of a ruling is moved away from the axis; the two pieces turn by 1.8e-7, or 8e-8, radians."""
    shell = Shell(model=GeometryModel(tolerance=replace(GeometryModel().tolerance, surface_residual=1e-6)))
    shell.known[round(PITCH, 12), 2.] = shell.model.add_point(*shell.at(PITCH, 2., out))
    shell.add([(0., 0.), (PITCH, 0.), (PITCH, 2.), (PITCH, HIGH), (0., HIGH)]); field, = fields(shell.model).fields
    assert (field.shape == "curved rectangle") == one


@pytest.mark.parametrize("inside, one", [(8e-4, False), (2e-4, True)])
def test_a_chord_between_ends_inside_the_cylinder_is_further_inside(inside, one):
    """Review: the middle of the chord is .7 mm nearer to the axis than its ends."""
    shell, wide = Shell(model=coarse()), .03
    for angle in (0., wide):
        for z in (0., HIGH):
            shell.known[round(angle, 12), z] = shell.model.add_point(*shell.at(angle, z, -inside))
    for z in (0., HIGH):
        ends = shell.point(0., z), shell.point(wide, z); shell.edges[frozenset(ends)] = shell.model.add_line(*ends)
    shell.panel(high=wide); field, = fields(shell.model).fields; assert (field.shape == "curved rectangle") == one


@pytest.mark.parametrize("bend, one", [(3e-7, True), (5e-7, False)])
def test_the_pieces_of_a_side_agree_two_by_two(bend, one):
    """As those of a flat side do: up and down again by 5e-8, or by 8e-8, radians."""
    shell = Shell(); shell.add([(0., 0.), (2., 0.), (2., HIGH), (1., HIGH + bend), (0., HIGH)])
    field, = fields(shell.model).fields; assert (field.shape == "curved rectangle") == one


@pytest.mark.parametrize("high, one", [(PITCH, False), (1e-3, False), (1e-4, True)])
def test_a_chord_is_an_arc_only_where_nobody_sees_the_difference(high, one):
    """Review: with a coarse surface residual a model takes the chords for its ends: 13 mm, .7 micrometres and 7 nm off the cylinder."""
    shell = Shell(model=GeometryModel(tolerance=ag.TolerancePolicy(length=1e-9, surface_residual=.02)))
    for z in (0., HIGH):
        ends = shell.point(0., z), shell.point(high, z); shell.edges[frozenset(ends)] = shell.model.add_line(*ends)
    shell.panel(high=high); field, = fields(shell.model).fields
    assert_rectangle(field, shell, high) if one else assert_none(field)


@pytest.mark.parametrize("domain", [(0., 1.), (.1, .7), (.7, .1), (.2, .3), (1., 0.)])
@pytest.mark.parametrize("stops", [(0., .5), (0., 1., 2., 3., 4.), (.3, .4, 2.5), (0., -1.2, -2.)])
def test_the_angle_of_a_spline_is_that_of_the_way_it_goes(stops, domain):
    shell = Shell(); curve = ag.nurbs.NurbsCurve(*(getattr(spline(shell, stops, 1.), name) for name in ("degree", "knots", "controls", "weights")), domain)
    many = curve.evaluate(np.linspace(0., 1., 2001)); want = np.unwrap(np.arctan2(many[:, 1], many[:, 0]))
    assert _spline_around(curve, np.eye(3), np.zeros(3), R, 1e-8, tuple(many[0])) == pytest.approx(want[-1] - want[0], abs=1e-12)


class Axis:
    """What is known of a cylinder."""
    radius, axis = R, (0., 0., 1.)

    def _radial(self, point):
        return point[0] - 1., point[1] - 2., 0.


@pytest.mark.parametrize("back", [False, True])
@pytest.mark.parametrize("sweep", [.01, 1., -2., 3.1, 3.2, -4.5, 6.28])
def test_the_angle_of_a_circle_or_an_ellipse_is_that_of_the_way_it_goes(sweep, back):
    def angle(rise=0., off=0.):
        curve = ag.EllipticArc((1. + off, 2., 3.5), (R, 0., 0.), (0., R, rise), .3, sweep)
        points = tuple(map(tuple, curve.evaluate(np.linspace(0., 1., 17)).tolist()))
        plate_ = PlateDivision(0, None, 1e-8, (), (), Axis(), ())
        return _around(FieldLine(0, 0, "joint", points[::-1] if back else points, (0, 1)), {0: [curve]}, tuple(map(tuple, np.eye(3).tolist())), plate_)
    want = -sweep if back else sweep; assert angle() == want and (angle(off=1e-6) is None or abs(sweep) < .1)
    for slanted in (angle(1e-3), angle(-1e-3)):
        assert slanted is None if abs(sweep) > 1. else slanted == pytest.approx(want, abs=1e-12)       # past its highest or lowest point


def test_a_piece_of_an_arc_that_is_as_good_as_straight_is_a_piece_of_the_arc():
    shell = Shell(); shell.panel(below=(.0300, .03005))             # .3 mm of 6 m: 2 nm from its chord
    field, = fields(shell.model).fields
    assert any(len(line.points) == 2 and abs(line.points[0][2] - line.points[1][2]) < 1e-9 for line in field.loops[0])
    assert_rectangle(field, shell)


@pytest.mark.parametrize("kinds", [("cylinder", "turned"), ("extruded", "downwards"), ("cone", "oblique"), ("turned", "cone")])
@pytest.mark.parametrize("place", [HERE, FAR])
def test_a_panel_over_several_plates_has_one_axis(kinds, place):
    """The planner refuses most pairs of plates that are stored in two ways, so the plan is that of the same plates as cylinders."""
    def built(one, two):
        shell = Shell(place)
        shell.panel(0., .05, 0., 1.5, kind=one); shell.panel(.05, PITCH, 0., 1.5, kind=two)
        shell.panel(0., .05, 1.5, HIGH, kind=two); shell.panel(.05, PITCH, 1.5, HIGH, kind=one)
        return shell
    same, shell = built("cylinder", "cylinder").model, built(*kinds); model = shell.model
    field, = as_planned(same, model).fields
    assert len(field.cells) == 4 and not field.inside
    assert_rectangle(field, shell)


@pytest.mark.parametrize("place", [HERE, FAR])
def test_stiffeners_and_girders_divide_a_plate_into_panels(place):
    """The ends of the stiffener above divide the arcs of the panels below, which one stiffener less divides."""
    shell = Shell(place); model = shell.model; stops = [k * PITCH for k in range(5)]
    shell.panel(0., stops[4], 0., HIGH, below=stops[1:4], above=stops[1:4]); shell.panel(0., stops[4], HIGH, 2 * HIGH, above=stops[1:4], below=stops[1:4])
    for k in (1, 2, 3):
        model.add_member([shell.line((stops[k], HIGH), (stops[k], 2 * HIGH))])
    model.add_member([shell.line((stops[2], 0.), (stops[2], HIGH))])
    model.add_member([ag.OrientedEdge(shell.line((one, HIGH), (two, HIGH)), forward) for one, two in zip(stops, stops[1:])
                      for forward in [model.edges[shell.line((one, HIGH), (two, HIGH))].start == shell.point(one, HIGH)]])
    found = fields(model).fields; assert len(found) == 6
    for field in found:
        assert_rectangle(field, shell, field.angle if abs(field.angle - 2 * PITCH) < 1e-9 else PITCH)
    assert sorted(round(field.angle / PITCH, 9) for field in found) == [1.] * 4 + [2.] * 2


def test_plates_across_a_pipe_and_along_its_axis_cut_curved_rectangles():
    """The lines that the planner calculates, not the edges of a model."""
    shell = Shell(); shell.panel(0., 1.2, 0., 9., stored="arc")
    for z in (2., 6.):
        plate(shell.model, (0, 0, z), (9, 0, 0), (0, 9, 0))
    plate(shell.model, (5., -1., -1.), (0, 9, 0), (0, 0, 12))       # a chord plane: two rulings of the cylinder, one on this plate
    cut = math.acos(5. / 6.); found = [field for field in fields(shell.model).fields if field.curved]
    assert len(found) == 6 and all(field.proven for field in found)
    assert sorted((round(field.axial_length, 9), round(field.angle, 9)) for field in found) == sorted(
        (length, round(angle, 9)) for length in (2., 3., 4.) for angle in (cut, 1.2 - cut))


@pytest.mark.parametrize("low, high", [(-.3, .3), (3., 3.4), (-1., 2.5), (.2, .2 + 1.5 * math.pi), (0., math.radians(359.))])
def test_a_panel_may_pass_the_seam_of_the_angle_and_half_a_turn(low, high):
    shell = Shell(); middle = [(low * (4 - k) + high * k) / 4 for k in (1, 2, 3)]
    shell.panel(low, high, below=middle, above=middle, start=low - math.radians(.4)); field, = fields(shell.model).fields
    assert_rectangle(field, shell, high - low)


@pytest.mark.parametrize("kind", KINDS)
def test_the_hollow_side_is_that_of_the_axis_whichever_way_the_surface_is_stored(kind):
    """``PlateDivision.normal`` points away from the axis. The normal of the face need not."""
    shell = Shell(FAR); face = shell.panel(kind=kind); found = fields(shell.model); field, = found.fields; division, = found.plates
    point, along = map(np.array, field.axis); at = shell.at(.07, 1.3); out = at - point; out -= out @ along * along
    assert np.dot(division.normal(at), out) == pytest.approx(R, abs=1e-9)
    _at, uv, _away = shell.model.project_to_face(face, at); stored = shell.model.face_normal(face, *uv) @ np.array(division.normal(at))
    assert stored == pytest.approx(-1. if kind in ("turned", "downwards") else 1., abs=1e-6)


def test_a_survey_gives_the_same_numbers_without_proof():
    shell = Shell(); shell.panel(); plan, = fields(shell.model).fields; seen, = fields(shell.model, survey_intersections).fields
    assert seen.shape == "curved rectangle" and numbers(seen) == numbers(plan) and not seen.proven


def test_what_ends_inside_leaves_the_panel_as_on_a_flat_plate():
    shell = Shell(); shell.panel(); beam(shell.model, shell.at(.06, 2.), shell.at(.06, 2., 1.))
    field, = fields(shell.model).fields
    assert_rectangle(field, shell); assert len(field.contacts) == 1


# ---------------------------------------------------------------------- nearly flat
@pytest.mark.parametrize("radius", [1e2, 1e4, 1e6])
def test_a_shallow_panel_is_curved_by_its_surface_and_as_wide_as_a_flat_one(radius):
    """At 1e6 m the arc is nowhere further than .1 micrometre from its chord."""
    shell = Shell(radius=radius); shell.panel(high=1. / radius); field, = fields(shell.model).fields
    assert_rectangle(field, shell, 1. / radius, near=1e-8 if radius == 1e6 else 1e-9)


def test_a_radius_that_drowns_in_the_rounding_of_the_coordinates_gives_no_numbers():
    shell = Shell(radius=3e6); shell.panel(high=1. / 3e6)
    field, = fields(shell.model).fields; assert_none(field)


# ---------------------------------------------------------------------- what is none
@pytest.mark.parametrize("tilt, one", [(0., True), (2e-8, True), (3e-7, False), (1e-3, False), (.3, False)])
def test_a_slanted_end_is_no_arc_across_the_axis(tilt, one):
    """As at the mitre of a leg. ``tilt`` in radians, beside DIRECTION_TOLERANCE."""
    assert DIRECTION_TOLERANCE == 1e-7
    shell = Shell(); shell.add([(0., 0.), (PITCH, 0.), (PITCH, HIGH + tilt * R * PITCH), (0., HIGH)]); field, = fields(shell.model).fields
    if one:
        assert_rectangle(field, shell, near=1e-7)
    else:
        rise = tilt * R * PITCH; assert_strip(field, shell, (HIGH, HIGH + rise), (HIGH, HIGH + rise))


@pytest.mark.parametrize("arc, ruling, one", [(9e-8, 0., True), (0., 9e-8, True), (4e-8, 4e-8, True), (6e-8, 6e-8, False), (6e-8, -6e-8, True)])
def test_a_corner_is_a_right_angle_between_its_two_lines(arc, ruling, one):
    """Each of them is within 1e-7 of its direction here, but that is not enough."""
    shell = Shell(); rise, lean = arc * R * PITCH, ruling * HIGH / R
    shell.edges = {}; corner = [(0., 0.), (PITCH, rise), (PITCH + lean, HIGH + rise), (lean, HIGH)]
    for a, b in ((1, 2), (3, 0)):
        ends = shell.point(*corner[a]), shell.point(*corner[b]); shell.edges[frozenset(ends)] = shell.model.add_line(*ends)
    shell.add(corner); field, = fields(shell.model).fields
    assert field.shape == ("curved rectangle" if one else _STRIP)


@pytest.mark.parametrize("out, one", [(3e-7, True), (-3e-7, True), (5e-7, False)])
def test_opposite_sides_may_lean_apart_as_on_a_flat_plate(out, one):
    """Review: both upper corners move outwards; only the two lines at a corner, and those of one side, are compared."""
    model = GeometryModel(); model.add_plate(model.add_points([(0, 0, 0), (1, 0, 0), (1 + out, HIGH, 0), (-out, HIGH, 0)]))
    field, = fields(model).fields; assert (field.shape == "rectangle") == one
    shell = Shell(); lean = out / R; corner = [(0., 0.), (PITCH, 0.), (PITCH + lean, HIGH), (-lean, HIGH)]
    for a, b in ((1, 2), (3, 0)):
        ends = shell.point(*corner[a]), shell.point(*corner[b]); shell.edges[frozenset(ends)] = shell.model.add_line(*ends)
    shell.add(corner); field, = fields(shell.model).fields; assert (field.shape == "curved rectangle") == one


@pytest.mark.parametrize("bow, one", [(3e-4, True), (3e-3, False)])
def test_a_bow_within_a_place_counts_as_little_as_on_a_flat_plate(bow, one):
    """A place is 1 mm here."""
    model = placed(1e-3); a, b, c, d = model.add_points([(0, 0, 0), (4, 0, 0), (4, 1, 0), (0, 1, 0)])
    model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_arc(c, model.add_point(2, 1 + bow, 0), d), model.add_line(d, a)],
                   surface=ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    field, = fields(model).fields; assert field.shape == ("rectangle" if one else "curved outline")
    shell = Shell(model=placed(1e-3)); assert (bowed(shell, bow).shape == "curved rectangle") == one


def bowed(shell, rise):
    """A panel whose upper end is an oblique section, level at the corners and highest in the middle."""
    corner = [(0., 0.), (PITCH, 0.), (PITCH, HIGH), (0., HIGH)]; ends = shell.point(*corner[2]), shell.point(*corner[3])
    middle = half = PITCH / 2
    u = shell.radius * (math.cos(middle) * shell.side + math.sin(middle) * shell.over) + rise / (1 - math.cos(half)) * shell.axis
    v = shell.radius * (math.cos(middle) * shell.over - math.sin(middle) * shell.side)
    shell.edges[frozenset(ends)] = shell.model.add_curve(*ends, ag.EllipticArc(
        (HIGH - rise / (1 - math.cos(half)) * math.cos(half)) * shell.axis, u, v, half, -2 * half))
    shell.add(corner); field, = fields(shell.model).fields; return field


def test_an_end_that_bows_between_level_corners_is_no_arc_across_the_axis():
    for rise in (1e-3, 1e-6):
        shell = Shell(); assert_strip(bowed(shell, rise), shell, (HIGH, HIGH), (HIGH, HIGH + rise))


@pytest.mark.parametrize("corners", [
    [(0., 0.), (.1, 0.), (.1, 2.), (.2, 2.), (.2, 4.), (0., 4.)],                               # an L
    [(0., 0.), (.1, 0.), (.1, 1.), (.2, 1.), (.2, 0.), (.3, 0.), (.3, 4.), (0., 4.)],           # a notch
    [(0., 0.), (.2, 0.), (.2, 4.)],
])
def test_other_outlines_are_none(corners):
    shell = Shell(); shell.add(corners); field, = fields(shell.model).fields; assert_none(field); assert field.radius == R


def test_a_step_in_an_arc_is_none():
    """Two arcs at heights that differ by 1 mm, with a ruling of 1 mm between them."""
    shell = Shell(); shell.add([(0., 0.), (.05, 0.), (.05, 1e-3), (PITCH, 1e-3), (PITCH, 4.), (0., 4.)])
    field, = fields(shell.model).fields; assert_none(field)


def test_a_cone_is_none():
    model = GeometryModel(); a, b, c, d = model.add_points([(2, 0, 0), (0, 2, 0), (0, 1.5, 3), (1.5, 0, 3)])
    quarter = lambda size, z: ag.EllipticArc((0, 0, z), (size, 0, 0), (0, size, 0), 0., math.pi / 2)
    model.add_face([model.add_curve(a, b, quarter(2., 0)), model.add_line(b, c), model.add_curve(d, c, quarter(1.5, 3)), model.add_line(d, a)],
                   surface=ag.Cone(*HERE, 2., 1.5, 3., 0., math.pi / 2))
    field, = fields(model).fields; assert_none(field); assert field.radius is None


@pytest.mark.parametrize("stiffener", [False, True])
def test_a_band_round_the_axis_is_none(stiffener):
    """Also with one stiffener: the field goes on from its one side round to the other."""
    shell = Shell(); quarters = [k * math.pi / 2 for k in range(5)]
    for z in (0., HIGH):                                        # the last quarter ends where the first one starts
        shell.known[round(quarters[4], 12), z] = shell.point(0., z)
    for low, high in zip(quarters, quarters[1:]):
        shell.panel(low, high)
    if stiffener:
        shell.model.add_member([shell.line((0., 0.), (0., HIGH))])
    field, = fields(shell.model).fields
    assert len(field.loops) == 2 and bool(field.inside) == stiffener and field.radius == R; assert_none(field)


def test_a_panel_with_an_opening_is_none():
    shell = Shell(); face = shell.panel(0., .5); corners = [(.1, 1.), (.3, 1.), (.3, 3.), (.1, 3.)]
    ag.trim_face(shell.model, face, [[ag.OrientedEdge(shell.line(one, two), True) for one, two in zip(corners, corners[1:] + corners[:1])]])
    field, = fields(shell.model).fields; assert len(field.loops) == 2; assert_none(field)


@pytest.mark.parametrize("piece, doubt", [(.3, []), (.0005, ["short_line"])])
def test_a_doubt_about_the_field_gives_no_numbers(piece, doubt):
    """An arc with a piece at its end that is larger, or smaller, than a place of 1 mm."""
    shell = Shell(model=placed(1e-3)); shell.panel(below=(piece / R,)); field, = fields(shell.model).fields; assert codes(field) == doubt
    if doubt:
        assert_none(field)
    else:
        assert_rectangle(field, shell)


@pytest.mark.parametrize("upper", ["ellipse", "spline"])
@pytest.mark.parametrize("tilt, one", [(0., True), (6e-8, True), (1.5e-7, False)])
def test_an_arc_is_level_on_the_axis_of_its_own_plate(tilt, one, upper):
    """Two plates of a quarter of a circle, one on the other; the upper one is tilted. Seen along the lower axis its end bows by .1 micrometre."""
    wide = math.pi / 2
    def built(tilt, upper):
        shell = Shell(); shell.panel(high=wide); slant = math.sin(tilt), 0., math.cos(tilt)
        above = Shell((HIGH * shell.axis, slant, (1., 0., 0.)), model=shell.model); common = [shell.point(angle, HIGH) for angle in (0., wide)]
        above.known = {(0., 0.): common[0], (round(wide, 12), 0.): common[1]}; above.edges[frozenset(common)] = shell.edges[frozenset(common)]
        ends = above.point(0., 2.), above.point(wide, 2.)
        if upper == "spline":
            above.edges[frozenset(ends)] = shell.model.add_curve(*ends, spline(above, (0., wide / 2, wide), 2.))
        above.line((0., 2.), (wide, 2.))
        above.panel(high=wide, top=2.); return shell.model
    found = as_planned(built(0., "ellipse"), built(tilt, upper)).fields
    assert [field.shape for field in found] == (["curved rectangle"] if one else ["curved rectangle"] * 2)
    if one:
        assert found[0].axial_length == pytest.approx(HIGH + 2., abs=1e-6) and found[0].arc_width == pytest.approx(R * wide, abs=1e-6)


@pytest.mark.parametrize("scale, one", [(1., True), (1.3, False)])
def test_the_axes_of_plates_are_compared_two_by_two(scale, one):
    """Review: every two of three axes are .5 micrometres apart, or .65, where .61 is allowed."""
    model = GeometryModel(); centre = scale * 1e-6 * np.array([(0., 0.), (.5, 0.), (.25, -math.sqrt(3) / 4)]); at = []
    way = lambda angle: np.array((math.cos(angle), math.sin(angle)))
    for one_, two in ((0, 1), (1, 2)):              # where two circles meet, near 90 and 150 degrees
        step = centre[two] - centre[one_]; half = np.linalg.norm(step) / 2; over = np.array((-step[1], step[0])) / (2 * half)
        point = (centre[one_] + centre[two]) / 2 + math.sqrt(R * R - half * half) * over
        at.append(point if point @ way(math.radians(90 + 60 * one_)) > 0. else (centre[one_] + centre[two]) - point)
    seams = [centre[0] + R * way(math.pi / 3), *at, centre[2] + R * way(math.pi)]
    low, high = ([model.add_point(*map(float, seam), z) for seam in seams] for z in (0., HIGH)); along = [model.add_line(*ends) for ends in zip(low, high)]
    for k in range(3):
        begin, end = (math.atan2(*(seams[i] - centre[k])[::-1]) for i in (k, k + 1))
        arc = lambda z, row: model.add_curve(row[k], row[k + 1], ag.EllipticArc((*map(float, centre[k]), z), (R, 0, 0), (0, R, 0), begin, end - begin))
        model.add_face([arc(0., low), along[k + 1], arc(HIGH, high), along[k]],
                       surface=ag.Cylinder((*map(float, centre[k]), -1.), (0, 0, 1), (1, 0, 0), R, 9., begin - .1, math.tau))
    found = fields(model).fields; shapes = [field.shape for field in found]
    assert shapes == ["curved rectangle"] if one else "curved" in shapes or len(shapes) > 1


@pytest.mark.parametrize("turn, one", [(0., True), (3e-8, True), (4e-8, False)])
def test_small_turns_from_plate_to_plate_do_not_add_up(turn, one):
    """Four plates, each turned a little about their common line: two by two they continue each other, but not the first and the last."""
    model = GeometryModel(); stops = [k * PITCH for k in range(5)]; centre = [np.zeros(2)]
    on = lambda k, angle: centre[k] + R * np.array((math.cos(angle), math.sin(angle)))
    seams = [on(0, 0.)]
    for k in range(4):
        seams.append(on(k, stops[k + 1] + k * turn))
        centre.append(seams[-1] - R * np.array((math.cos(stops[k + 1] + (k + 1) * turn), math.sin(stops[k + 1] + (k + 1) * turn))))
    low, high = ([model.add_point(x, y, z) for x, y in seams] for z in (0., HIGH)); along = [model.add_line(*ends) for ends in zip(low, high)]
    for k in range(4):
        arc = lambda z, row: model.add_curve(row[k], row[k + 1], ag.EllipticArc((*centre[k], z), (R, 0, 0), (0, R, 0), stops[k] + k * turn, PITCH))
        model.add_face([arc(0., low), along[k + 1], arc(HIGH, high), along[k]],
                       surface=ag.Cylinder((*centre[k], -1.), (0, 0, 1), (1, 0, 0), R, 9., stops[k] - .1, math.tau))
    field, = fields(model).fields; assert len(field.cells) == 4
    assert field.shape == ("curved rectangle" if one else "curved") and (field.arc_width is None) is not one
    if one:
        assert field.arc_width == pytest.approx(4 * R * PITCH, abs=1e-6)
