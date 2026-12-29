"""The end of a member on a curved face is a contact by the tolerance of the pair, as it is on a plate."""
import math

import numpy as np
import pytest

from anygeometry import (Cone, Cylinder, GeometryModel, IntersectionBatchPolicy, OrientedEdge, Plane, apply_intersections,
                         plan_intersections)


def _patch(model, r0, r1, shift):
    at = lambda a, z: tuple(shift + np.array(((r0 + (r1 - r0) * z) * math.cos(a), (r0 + (r1 - r0) * z) * math.sin(a), z)))
    half = math.pi / 4
    p = model.add_points([at(0, 0), at(2 * half, 0), at(2 * half, 1), at(0, 1), at(half, 0), at(half, 1)])
    frame = (tuple(shift), (0., 0., 1.), (1., 0., 0.))
    surface = Cylinder(*frame, r0, 1., 0., 2 * half) if r0 == r1 else Cone(*frame, r0, r1, 1., 0., 2 * half)
    return model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[4], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[5], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=surface)


def _model(kind, gap, distance=0., angle=.7, arc=False, through=0.):
    """A member from 3 m outside radially in to ``gap`` outside the wall (or ``through`` metres past it)."""
    model = GeometryModel()
    shift = distance * np.array((.48, .6, .64))
    out = np.array((math.cos(angle), math.sin(angle), 0.))
    if kind == "plate":
        side = np.array((-math.sin(angle), math.cos(angle), 0.))
        model.add_plate(model.add_points([tuple(shift + 2 * out + x * side + z * np.array((0., 0., 1.)))
                                          for x, z in ((-1, 0), (1, 0), (1, 1), (-1, 1))]))
        normal, wall = out, 2.
    else:
        slope = 0. if kind == "pipe" else -.5
        _patch(model, 2., 2. + slope, shift)
        wall, normal = 2. + slope / 2, np.array((out[0], out[1], -slope)) / math.hypot(1., slope)
    foot = shift + wall * out + (0., 0., .5)
    end, start = foot + (gap - through) * normal, foot + 3. * out
    if arc:
        middle = (start + end) / 2 + (0., 0., .1)
        ids = model.add_points([tuple(start), tuple(middle), tuple(end)])
        edge = model.add_arc(*ids)
    else:
        edge = model.add_line(*model.add_points([tuple(start), tuple(end)]))
    model.add_member([edge])
    return model


def _plan(model):
    return plan_intersections(model, [model.handle("face", 1), model.handle("member", 1)], policy=IntersectionBatchPolicy())


KINDS = pytest.mark.parametrize("kind", ["pipe", "cone", "plate"])


@pytest.mark.parametrize("kind", ["pipe", "cone"])
@pytest.mark.parametrize("arc", [False, True])
@pytest.mark.parametrize("gap", [0., 1e-13, -1e-13, 1e-11, 5e-10])
def test_an_end_within_the_tolerance_is_one_contact(kind, arc, gap):
    plan = _plan(_model(kind, gap, arc=arc))
    contact, = plan.contacts
    (_edge, parameter), = contact.member_parameters
    assert parameter == pytest.approx(1., abs=1e-9)


@KINDS
@pytest.mark.parametrize("arc", [False, True])
@pytest.mark.parametrize("gap", [3e-9, 1e-6])
def test_an_end_clear_of_the_tolerance_is_none(kind, arc, gap):
    assert not _plan(_model(kind, gap, arc=arc)).contacts


@pytest.mark.parametrize("kind", ["pipe", "cone"])
@pytest.mark.parametrize("arc", [False, True])
@pytest.mark.parametrize("distance", [10., 100., 300., 1000.])
def test_an_end_on_the_face_far_from_the_origin(kind, arc, distance):
    for angle in np.linspace(.2, 1.4, 7):
        assert len(_plan(_model(kind, 0., distance, angle, arc)).contacts) == 1


@KINDS
@pytest.mark.parametrize("distance", [0., 1000.])
def test_a_member_through_the_wall_has_one_contact(kind, distance):
    for through in (1e-10, 5e-10, 2e-9, 1e-3, .5):               # the end beside a crossing is not a second contact
        assert len(_plan(_model(kind, 0., distance, through=through)).contacts) == 1


@pytest.mark.parametrize("kind", ["pipe", "cone"])
def test_the_plan_can_be_applied(kind):
    model = _model(kind, 1e-11, 1000.)
    apply_intersections(model, _plan(model), policy=IntersectionBatchPolicy())
    assert len(model.members) == 1


# ---- review round 1

def _member(kind, start, end, slope=-.5):
    model = GeometryModel()
    _patch(model, 2., 2. if kind == "pipe" else 2. + slope, np.zeros(3))
    model.add_member([model.add_line(*model.add_points([tuple(start), tuple(end)]))])
    return model


def _polar(radius, angle, z):
    return np.array((radius * math.cos(angle), radius * math.sin(angle), z))


def test_a_root_outside_the_face_does_not_hide_the_end():
    """R1-7"""
    model = _member("pipe", _polar(2 + 5e-10, .6, 1e-6), _polar(2 - 5e-10, .6, -3e-6))
    assert len(_plan(model).contacts) == 1


@pytest.mark.parametrize("gap, count", [(9.5e-10, 1), (1.05e-9, 0)])
def test_the_distance_to_a_cone_is_measured_square_to_it(gap, count):
    """R1-8"""
    normal = np.array((math.cos(.5), math.sin(.5), .5)) / math.hypot(1., .5)
    end = _polar(1.75, .5, .5) + gap * normal
    assert len(_plan(_member("cone", end + normal, end)).contacts) == count


def test_an_end_is_only_dropped_when_the_whole_stretch_to_the_root_is_on_the_face():
    """R1-9: seven samples lay within the tolerance, the middle of the stretch did not."""
    depth = 1.005e-9
    half = math.sqrt(depth * (4 - depth))
    turn = np.array(((math.cos(.6), -math.sin(.6), 0.), (math.sin(.6), math.cos(.6), 0.), (0., 0., 1.)))
    model = _member("pipe", turn @ (2 - depth, -7 * half / 9, .5), turn @ (2 - depth, 1.2 * half, .5))
    assert len(_plan(model).contacts) == 2


def test_the_r4_route_is_unchanged():
    """R1-11"""
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.r4_trim_membership import experimental_trim_membership
    with experimental_angular_patch(), experimental_trim_membership():
        contacts = _plan(_model("plate", 1e-11, arc=True)).contacts
    assert not contacts


# ---- review round 2

def test_the_band_of_a_cone_has_a_lower_bound_right_beside_the_apex():
    """R2-9: on the axis the point is 2.1e-9 m from the cone."""
    from anygeometry.material_arrangement import segment_on_support
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1e-9, 1., 1.)
    assert not segment_on_support(cone, (-2e-9, 0., 0.), (1., 0., 1.), 1e-9)
    assert segment_on_support(cone, (1e-9, 0., 0.), (1., 0., 1.), 1e-9)


@pytest.mark.parametrize("gap, count", [(6e-10, 1), (1e-3, 1)])
def test_an_arc_that_runs_along_the_wall_has_one_contact(gap, count):
    """R2-10: the arc stays within 6e-10 m of the cone from its end to the crossing. An arc clear of it only crosses."""
    model = GeometryModel()
    _patch(model, 2., 1.5, np.zeros(3))
    shift = 1e-8 if gap < 1e-6 else 1e-2
    radius = 1.75 - shift * math.cos(.2) + gap
    model.add_member([model.add_arc(*model.add_points(
        [(shift + radius * math.cos(a), radius * math.sin(a), .5) for a in (.2, .75, 1.3)]))])
    assert len(_plan(model).contacts) == count


def test_a_long_arc_is_decided_by_its_distance_and_not_by_its_length():
    """R2-10: a full quarter of the wall, 4e-10 m outside it, then an arc that bulges out by 3e-9 m between two ends."""
    from anygeometry.member_arrangements import _stays_on_support
    from anygeometry.curves import EllipticArc
    pipe = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 0., math.pi / 2)
    arc = lambda x, r, a, b: EllipticArc((x, 0., .5), (r, 0., 0.), (0., r, 0.), a, b - a)
    assert _stays_on_support(arc(0., 2 + 4e-10, .1, 1.4), 0., 1., pipe, 1e-9)
    bulge = 3e-9 / (1 - math.cos(.6))
    assert not _stays_on_support(arc(bulge, 2 - bulge * math.cos(.6), -.6, .6), 0., 1., pipe, 1e-9)


def test_only_the_stretch_to_the_crossing_is_judged():
    """R3-5: the circle of this arc passes the apex of the cone, the arc itself stays at the wall."""
    model = GeometryModel()
    _patch(model, 2., 1.5, np.zeros(3))
    out = np.array((math.cos(.6), math.sin(.6), 0.))
    at = lambda a: tuple((1.75 + 5e-10 + 2 * math.sin(a)) * out + (0., 0., .5 + 2 * (1 - math.cos(a))))
    model.add_member([model.add_arc(*model.add_points([at(0.), at(-.05), at(-.1)]))])
    assert len(_plan(model).contacts) == 1


def test_the_height_on_a_tall_pipe_does_not_blur_the_distance():
    """R4-2: 50 m up a 20 mm pipe; the arc stays 5e-10 m from the wall between its end and the crossing."""
    model, height, radius = GeometryModel(), 100., .02
    at = lambda a, z: (radius * math.cos(a), radius * math.sin(a), z)
    half = math.pi / 4
    p = model.add_points([at(0, 0), at(2 * half, 0), at(2 * half, height), at(0, height), at(half, 0), at(half, height)])
    model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[4], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[5], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, height, 0., math.pi / 2))
    shift = 1e-8
    wide = radius - shift * math.cos(.2) + 5e-10
    model.add_member([model.add_arc(*model.add_points(
        [(shift + wide * math.cos(a), wide * math.sin(a), 50.) for a in (.2, .75, 1.3)]))])
    assert len(_plan(model).contacts) == 1


def test_a_member_that_starts_at_the_apex_has_one_contact():
    """R5-2: the whole stretch from the start to the crossing stays within 5e-10 m of the cone."""
    model = GeometryModel()
    p = model.add_points([(1., 0., 1.), (0., 1., 1.), (0., 0., 0.), (math.sqrt(.5), math.sqrt(.5), 1.)])
    model.add_face_from_loop([OrientedEdge(model.add_arc(p[0], p[3], p[1]), True),
                              OrientedEdge(model.add_line(p[1], p[2]), True),
                              OrientedEdge(model.add_line(p[2], p[0]), True)],
                             surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 1., 1., 0., math.pi / 2))
    end = .5 + 5e-10 - 2.5e-8
    model.add_member([model.add_line(*model.add_points([tuple(_polar(5e-10, .6, 0.)), tuple(_polar(end, .6, .5))]))])
    assert len(_plan(model).contacts) == 1


@pytest.mark.parametrize("gap", [5e-10, 9e-10, 9.999e-10])
def test_an_arc_on_a_tall_pipe_up_to_the_tolerance(gap):
    """R5-3"""
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.member_arrangements import _stays_on_support
    pipe = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), .02, 100., 0., math.pi / 2)
    wide = .02 - 1e-8 * math.cos(.2) + gap
    arc = EllipticArc((1e-8, 0., 50.), (wide, 0., 0.), (0., wide, 0.), .2, 1.1)
    assert _stays_on_support(arc, 0., .3, pipe, 1e-9)


# ---- review round 6

def _quarter_pipe(model, radius, height):
    p = model.add_points([(radius, 0., 0.), (0., radius, 0.), (0., radius, height), (radius, 0., height),
                          (*(radius * math.sqrt(.5),) * 2, 0.), (*(radius * math.sqrt(.5),) * 2, height)])
    model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[4], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[5], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, height, 0., math.pi / 2))


def test_an_arc_that_starts_at_the_tolerance_keeps_its_one_contact():
    """R6-2: it starts 0.999902e-9 m from the wall and comes closer all the way."""
    model, radius = GeometryModel(), 9.901973608444807
    _quarter_pipe(model, 10., 1.)
    model.add_member([model.add_arc(*model.add_points(
        [(.1 + radius * math.cos(a), radius * math.sin(a), .5) for a in (.2, .75, 1.3)]))])
    contact, = _plan(model).contacts
    assert contact.member_parameters[0][1] == pytest.approx(4.6e-8, abs=1e-9)


def test_curves_are_told_from_the_support_up_to_the_last_digits():
    """R6-2, for all three kinds of curve and up to the tolerance from either side, against known distances."""
    from anygeometry.arrangement_geometry import BezierPath, LinePath
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.member_arrangements import _stays_on_support
    pipe = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 0., math.pi / 2)
    for gap, near in ((.5e-9, True), (.9999e-9, True), (1.0001e-9, False), (2e-9, False)):
        for sign in (1, -1):
            r = 2. + sign * gap
            arc = EllipticArc((0., 0., .5), (r, 0., 0.), (0., r, 0.), .2, 1.1)
            assert _stays_on_support(arc, 0., 1., pipe, 1e-9) is near
            assert _stays_on_support(LinePath((.6 * r, .8 * r, .1), (.6 * r, .8 * r, .9)), 0., 1., pipe, 1e-9) is near
            rise = BezierPath(((.6 * 2, .8 * 2, .1), (.6 * (2 + 2 * sign * gap), .8 * (2 + 2 * sign * gap), .3),
                               (.6 * 2, .8 * 2, .9)))
            assert _stays_on_support(rise, 0., 1., pipe, 1e-9) is near


def test_a_member_that_ends_beside_the_apex_from_beyond():
    """R6-2: the apex is the nearest point of the cone there, and no undecided case."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.member_arrangements import _stays_on_support
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 0., 1., 0., math.pi / 2)
    assert _stays_on_support(LinePath((0., 0., 1. + 5e-10), (.6e-6, .8e-6, 1. - 1e-6)), 0., 1., cone, 1e-9)
    assert not _stays_on_support(LinePath((0., 0., 1. + 5e-10), (0., 0., .9)), 0., 1., cone, 1e-9)
    assert not _stays_on_support(LinePath((0., 0., 1. + 5e-9), (.6e-6, .8e-6, 1. - 1e-6)), 0., 1., cone, 1e-9)


def test_a_member_along_a_cone_far_away_keeps_its_line_in_the_face():
    """Found by comparison with main: the seam for steep plate traces was used for the member, and the plan refused."""
    r0, r1, height, sweep = 0.33521363720750647, 0.25141022790562984, 0.6806208277367234, 1.994075845208458
    shift = np.array((-765.4079029515407, -456.8631327169888, 453.24035573119926))
    at = lambda a, z: tuple(shift + np.array(((r0 + (r1 - r0) * z) * math.cos(a), (r0 + (r1 - r0) * z) * math.sin(a), z * height)))
    model = GeometryModel()
    p = model.add_points([at(0., 0.), at(sweep, 0.), at(sweep, 1.), at(0., 1.), at(sweep / 2, 0.), at(sweep / 2, 1.)])
    model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[4], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[5], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=Cone(tuple(shift), (0., 0., 1.), (1., 0., 0.), r0, r1, height, 0., sweep))
    model.add_member([model.add_line(*model.add_points([
        tuple(shift + (0.2459200949993883, 0.21527496471052363, 0.06806208277367234)),
        tuple(shift + (0.1954749444631777, 0.17111599974663239, 0.6125587449630511))]))])
    plan = _plan(model)
    assert not plan.contacts and len(plan.arrangements[0].paths) == 15


# ---- review round 7

def _pointed(model):
    p = model.add_points([(1., 0., 1.), (0., 1., 1.), (0., 0., 0.), (math.sqrt(.5), math.sqrt(.5), 1.)])
    model.add_face_from_loop([OrientedEdge(model.add_arc(p[0], p[3], p[1]), True),
                              OrientedEdge(model.add_line(p[1], p[2]), True),
                              OrientedEdge(model.add_line(p[2], p[0]), True)],
                             surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 1., 1., 0., math.pi / 2))


def test_an_end_just_beyond_the_apex_height_but_beside_the_wall():
    """R7-4: 1.2e-9 m from the apex, but 0.92e-9 m from the wall."""
    model = GeometryModel()
    _pointed(model)
    model.add_member([model.add_line(*model.add_points([(1.2, 1.6, .5), (7.2e-10, 9.6e-10, -1e-10)]))])
    contact, = _plan(model).contacts
    assert contact.member_parameters[0][1] == 1.


def test_an_arc_that_starts_at_the_apex_keeps_its_crossing():
    """R7-5: refused, because the lower side of the band has no radius there."""
    model = GeometryModel()
    _pointed(model)
    model.add_member([model.add_arc(*model.add_points([(.6 * r, .8 * r, z) for r, z in ((5e-10, 0.), (.15, .25), (.2, .5))]))])
    contact, = _plan(model).contacts
    assert contact.member_parameters[0][1] == pytest.approx(1.04e-8, abs=1e-9)


def test_a_curve_without_a_proof_of_its_own_leaves_the_support_where_a_point_does():
    """R7-6: a member along a cone/plane section was refused."""
    from anygeometry.member_arrangements import _stays_on_support
    from anygeometry.quadric_supports import charts_support
    chart = charts_support(Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., 0., math.pi / 2),
                           Plane((0., .3, 0.), (1., 0., 0.), (0., 0., 1.)), tolerance=1e-9).curves[0]
    z = [float(chart.evaluate(t)[2]) for t in (0., 1.)]
    beside = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2 - 3e-10, 1.6, 1., 0., math.pi / 2)
    low = 0. if z[0] < z[1] else 1.
    assert _stays_on_support(chart, low, abs(low - 3e-9), beside, 1e-9)
    assert not _stays_on_support(chart, low, 1 - low, beside, 1e-9)


# ---- review round 8

def _parameters(model):
    return sorted(parameter for contact in _plan(model).contacts for _edge, parameter in contact.member_parameters)


def test_a_spline_that_leaves_the_tip_and_comes_back_has_two_contacts():
    """R8-3: all of it lies at the height of the tip, where the radius is zero and the distance went unchecked."""
    model, near = GeometryModel(), 2. ** -41
    _pointed(model)
    q = model.add_points([(near, 0., 0.), (1., 0., 0.), (-2. - near, 0., 0.)])
    model.add_member([model.add_spline(q[0], [q[1]], q[2])])
    assert _parameters(model) == pytest.approx([0., .5], abs=1e-6)


def test_a_spline_that_passes_beyond_the_rim_has_two_contacts():
    """R8-4: it stays within 1e-9 m of the cylinder, but runs 2 mm beyond the end of the pipe in between."""
    model = GeometryModel()
    _patch(model, 2., 2., np.zeros(3))
    t = np.polynomial.Polynomial([0., 1.])
    radius, height = 2 - 1e-8 * (t - .4) ** 3 - 2e-10 * (t - .4), .2 * (t - .1) * (t - .3)

    def controls(polynomial):
        terms = [*polynomial.coef, 0., 0.][:4]
        return [sum(math.comb(i, j) / math.comb(3, j) * terms[j] for j in range(i + 1)) for i in range(4)]

    q = model.add_points([(.6 * r, .8 * r, z) for r, z in zip(controls(radius), controls(height))])
    model.add_member([model.add_spline(q[0], q[1:3], q[3])])
    assert _parameters(model) == pytest.approx([0., .4], abs=1e-2)


def test_an_arc_that_leaves_by_a_little_more_than_the_tolerance_has_two_contacts():
    """R8-6: 1e-13 m more, on a radius of 50 m; the bound of the rounding was four times too wide."""
    model = GeometryModel()
    _quarter_pipe(model, 50., 1.)
    centre, radius = np.array((30 * math.cos(.7), 30 * math.sin(.7), .5)), 20 + 1e-9 + 1e-13
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.member_arrangements import _stays_on_support
    arc = EllipticArc(tuple(centre), (radius, 0., 0.), (0., radius, 0.), .7 - 5e-6, 5.05e-4)
    pipe = model.faces[1].surface
    assert not _stays_on_support(arc, 0., 1., pipe, 1e-9)
    closer = EllipticArc(tuple(centre), (20 + 1e-9 - 1e-13, 0., 0.), (0., 20 + 1e-9 - 1e-13, 0.), .7 - 5e-6, 5e-6 + 1e-6)
    assert _stays_on_support(closer, 0., 1., pipe, 1e-9)


# ---- review round 10

def _pipe(*members):
    model = GeometryModel()
    _patch(model, 2., 2., np.zeros(3))
    for points in members:
        ids = model.add_points([tuple(map(float, point)) for point in points])
        model.add_member([model.add_line(*ids) if len(points) == 2 else model.add_arc(*ids)])
    return model


def _contacts(model):
    return [t for contact in _plan(model).contacts for _, t in contact.member_parameters]


@pytest.mark.parametrize("top", [2., 1.5, 1.])
@pytest.mark.parametrize("beyond, contact", [(9e-10, False), (7e-10, False), (4e-10, True), (0., True)])
def test_an_end_beside_an_edge_is_measured_in_one_distance(beyond, contact, top):
    """R10-2: 8e-10 m off the wall and ``beyond`` its straight edge: 1.2e-9 m from the face at the most."""
    model, slope = GeometryModel(), top - 2.
    _patch(model, 2., top, np.zeros(3))
    lean = math.hypot(1., slope)
    end = np.array((2. + slope / 2 + 8e-10 / lean, -beyond, .5 - 8e-10 * slope / lean))
    model.add_member([model.add_line(*model.add_points([tuple(end + (1., 0., 0.)), tuple(end)]))])
    assert bool(_contacts(model)) == contact


@pytest.mark.parametrize("off", [0., 2e-10, 9e-10])
def test_a_member_along_a_wall_crosses_it_nowhere(off):
    """R10-6: two contacts at the ends of a member that stays within the tolerance of the wall, and none on the wall."""
    out, side = np.array((.6, .8, 0.)), np.array((-.8, .6, 0.))
    at = lambda t, z: (2. + off / 2) * out + t * side + (0., 0., z)
    assert not _contacts(_pipe((at(-2e-5, .25), at(2e-5, .75))))


@pytest.mark.parametrize("contexts", ["angular", "trim", "both"])
def test_the_r4_contexts_keep_their_own_member_hits(contexts):
    """R10-7: one of the two contexts alone ran the search for ends, and a plan of main was refused."""
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.r4_trim_membership import experimental_trim_membership
    from contextlib import ExitStack
    with ExitStack() as stack:
        if contexts != "trim":
            stack.enter_context(experimental_angular_patch())
        if contexts != "angular":
            stack.enter_context(experimental_trim_membership())
        assert not _plan(_model("pipe", 1e-11)).contacts


@pytest.mark.parametrize("arc", [False, True])
@pytest.mark.parametrize("gap, straight", [(0., True), (1e-13, True), (1e-10, True), (9e-10, False), (2e-9, False)])
def test_ends_on_a_flat_plate_are_found_as_before(gap, straight, arc):
    """R10-8, decision 316: the search for ends is for pipes and cones. An arc has a contact only where it reaches."""
    model = GeometryModel()
    model.add_plate(model.add_points([(-2., -2., 0.), (2., -2., 0.), (2., 2., 0.), (-2., 2., 0.)]))
    ids = model.add_points([(0., 0., gap), (.2, 0., .1), (.4, 0., .4)])
    model.add_member([model.add_arc(*ids) if arc else model.add_line(ids[0], ids[2])])
    assert len(_contacts(model)) == (not gap if arc else straight)


# ---- review round 11

@pytest.mark.parametrize("aside, height, contact", [(.4e-9, .85e-9, False), (.4e-9, -.85e-9, True), (-.4e-9, .85e-9, True),
                                                    (.1e-9, .1e-9, True)])
def test_an_end_beside_an_inner_corner_of_the_face(aside, height, contact):
    """R11-1: the tolerance beside the one edge hid the distance to the other. The wall ends in an L; 1.24e-9 m at most."""
    model = GeometryModel()
    at = lambda a, z: (2. * math.cos(a), 2. * math.sin(a), z)
    p = model.add_points([at(*point) for point in ((0., 0.), (1., 0.), (1., .5), (.5, .5), (.5, 1.), (0., 1.),
                                                   (.5, 0.), (.75, .5), (.25, 1.))])
    model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[6], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[2], p[7], p[3]), True), OrientedEdge(model.add_line(p[3], p[4]), True),
        OrientedEdge(model.add_arc(p[4], p[8], p[5]), True), OrientedEdge(model.add_line(p[5], p[0]), True)],
        surface=Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 0., 1.))
    out = lambda r: (r * math.cos(.5 + aside), r * math.sin(.5 + aside), .5 + height)
    gap = .95e-9 if not contact or min(aside, height) < 0 else .2e-9
    model.add_member([model.add_line(*model.add_points([out(2. + gap), out(3.)]))])
    assert len(_contacts(model)) == contact


@pytest.mark.parametrize("dip, contacts", [(-3.3e-9, 2), (.5e-9, 0)])
def test_a_member_that_leaves_the_rim_between_its_ends(dip, contacts):
    """R11-5: a spline 3e-10 m outside the wall; its middle is 1.4e-9 m below the rim, or it stays on the face."""
    model = GeometryModel()
    _patch(model, 2., 2., np.zeros(3))
    radius, a = 2. + 3e-10, .005
    poles = [(radius * math.cos(a), -radius * math.sin(a), .5e-9), (radius * (2 - math.cos(a)), 0., dip),
             (radius * math.cos(a), radius * math.sin(a), .5e-9)]
    start, control, end = model.add_points([(.6 * x - .8 * y, .8 * x + .6 * y, z) for x, y, z in poles])
    model.add_member([model.add_spline(start, [control], end)])
    assert len(_contacts(model)) == contacts


@pytest.mark.parametrize("notch, contacts", [(.01, 2), (.0004, 2), (2e-7, 2), (1e-8, 2), (None, 0)])
def test_a_member_along_the_wall_across_a_notch_ends_on_both_sides(notch, contacts):
    """R12-4: the notch, 1 cm or less, lay between two of the 31 points that decided whether the member stays."""
    model, at = GeometryModel(), lambda a, z, r=2.: (r * math.cos(a), r * math.sin(a), z)
    corners = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    if notch:
        corners[2:2] = [(1., .503), (.3, .503), (.3, .503 + notch), (1., .503 + notch)]
    ids, edges = model.add_points([at(*corner) for corner in corners]), []
    for k, (one, other) in enumerate(zip(corners, corners[1:] + corners[:1])):
        a, b = ids[k], ids[(k + 1) % len(ids)]
        edges.append(OrientedEdge(model.add_line(a, b) if one[0] == other[0] else model.add_arc(
            a, model.add_points([at((one[0] + other[0]) / 2, one[1])])[0], b), True))
    model.add_face_from_loop(edges, surface=Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 0., 1.))
    model.add_member([model.add_line(*model.add_points([at(.5 - 1e-5, .1, 2. + 3e-10), at(.5 + 1e-5, .9, 2. + 3e-10)]))])
    assert len(_contacts(model)) == contacts


# ---- review round 16: proofs in place of samples

def test_a_spline_that_passes_the_tip_between_two_samples_leaves_the_cone():
    """It goes down a straight line of the cone, 1e-6 m past the tip and back, all between two of 257 points."""
    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.member_arrangements import _stays_on_support
    cone, turn = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 1., 1., 0., math.pi / 2), 128.5 / 256
    for past, stays in ((1e-6, False), (1e-10, True), (0., True)):
        heights = (turn ** 2 - past, turn ** 2 - turn - past, (1. - turn) ** 2 - past)
        assert _stays_on_support(BezierPath(tuple((z, 0., z) for z in heights)), 0., 1., cone, 1e-9) is stays


def test_an_arc_beyond_the_tip_of_a_flat_cone_is_off_it():
    """The wall is within 1e-5 m of the axis there, but the arc is 1e-6 m from it, and in the second case 1e-10 m."""
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.member_arrangements import _stays_on_support
    flat = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 1e4, 1., 0., math.pi / 2)
    for past, stays in ((1e-6, False), (1e-10, True)):
        arc = EllipticArc((0., 0., 1. - past), (0., 0., -1.), (1., 0., 0.), -1e-7, 2e-7)
        assert _stays_on_support(arc, 0., 1., flat, 1e-9) is stays


def test_a_spline_of_many_pieces_that_leaves_the_wall_between_two_samples():
    """No formula tells of such a curve that it stays on the wall, and 257 points did not show the bump of 5 mm."""
    from anygeometry.member_arrangements import _stays_on_support
    from anygeometry.nurbs import NurbsCurve
    controls = [(2., 0., k / 1000) for k in range(1001)]
    controls[502] = (2.01, 0., .502)
    curve = NurbsCurve(2, (0., 0., *np.linspace(0., 1., 1000), 1., 1.), np.array(controls))
    pipe = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., -.5, 1.)
    assert np.abs(np.asarray(curve.evaluate(np.linspace(0., 1., 257)))[:, 0] - 2.).max() < 1e-12
    assert np.asarray(curve.evaluate(np.linspace(0., 1., 100001)))[:, 0].max() > 2.004
    assert not _stays_on_support(curve, 0., 1., pipe, 1e-9)


def test_a_curve_that_crosses_an_edge_again_and_again_does_not_run_along_it():
    """Both ends and the middle of the piece lie on the edge, and the rest is up to 0.03 m from it."""
    from anygeometry.arrangement_geometry import BezierPath, LinePath
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.material_arrangement import _beside
    line, wave = LinePath((0., 0., 0.), (1., 0., 0.)), BezierPath(((0., 0., 0.), (1 / 3, .1, 0.), (2 / 3, -.1, 0.), (1., 0., 0.)))
    assert not _beside(line, 0., 1., wave, 4e-9) and not _beside(wave, 0., 1., line, 4e-9)
    assert _beside(line, .2, .7, LinePath((0., 1e-9, 0.), (1., 2e-9, 0.)), 4e-9)
    arc = EllipticArc((0., 0., 0.), (2., 0., 0.), (0., 2., 0.), 0., 3.)
    other = EllipticArc((0., 0., 1e-9), (0., 2., 0.), (2., 0., 0.), math.pi / 2, -2.5)      # the same way round, backwards
    assert _beside(arc, .1, .8, other, 4e-9) and not _beside(arc, .1, .8, other, .9e-9)
    assert not _beside(arc, .1, .9, other, 4e-9)                                            # past its end
    assert _beside(wave, .1, .9, BezierPath(tuple((x, y, 1e-9) for x, y, _ in wave.controls[::-1])), 4e-9)


@pytest.mark.parametrize("overshoot", [0., 1e-8, 1e-3])
@pytest.mark.parametrize("slot", [None, 2e-5, .05])
def test_a_spline_that_runs_back_and_forth_along_the_wall(overshoot, slot):
    """It stays on the face but where a slot takes it off, however narrow and wherever the curve is slow or turns."""
    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.member_arrangements import _stays_on_face
    model, at = GeometryModel(), lambda a, z: (2 * math.cos(a), 2 * math.sin(a), z)
    corners = [(0., 0.), (1.5, 0.), (1.5, 1.), (0., 1.)]
    if slot:
        corners[2:2] = [(1.5, .5), (.4, .5), (.4, .5 + slot), (1.5, .5 + slot)]
    p = model.add_points([at(*corner) for corner in corners])
    loop = []
    for k, (one, other) in enumerate(zip(corners, corners[1:] + corners[:1])):
        start, end = p[k], p[(k + 1) % len(p)]
        if one[0] == other[0]:
            loop.append(OrientedEdge(model.add_line(start, end), True))
        else:
            middle, = model.add_points([at((one[0] + other[0]) / 2, one[1])])
            loop.append(OrientedEdge(model.add_arc(start, middle, end), True))
    model.add_face_from_loop(loop, surface=Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 0., 1.5))
    heights = (.2, .2 + .7 * (1. + overshoot), .2 - .7 * overshoot, .9)
    curve = BezierPath(tuple((2.0000000003 * math.cos(1.), 2.0000000003 * math.sin(1.), z) for z in heights))
    domain = MaterialDomain.from_model(model, 1)
    assert _stays_on_face(curve, 0., 1., domain, 1e-9) is (slot is None)


def test_a_piece_there_and_back_is_as_far_as_its_box_is_long():
    """R16: such a curve is known by the box around it only. Both ends can lie at one side of it, and it goes to the other."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import _beside, _chord_bound
    from anygeometry.nurbs import NurbsCurve
    loop = NurbsCurve(1, (0., 0., .5, 1., 1.), np.array([(.5, 0., 0.), (.5, 6e-9, 0.), (.5, 0., 0.)]))
    edge = LinePath((0., 0., 0.), (1., 0., 0.))
    assert _chord_bound(loop, 0., 1.)[2] == pytest.approx(3e-9)
    assert not _beside(loop, 0., 1., edge, 4e-9)
    assert _beside(loop, 0., 1., edge, 6.1e-9)


@pytest.mark.parametrize("radius, sweep, turn, over", [(2., 6., .5, 1.1e-8), (100., 6., .01, 5.5e-7), (5., 1.5, .5, 7e-9)])
def test_an_arc_whose_partner_runs_past_the_end_of_the_edge_is_not_beside_it(radius, sweep, turn, over):
    """R17: compared at angles that run alike, the last point belongs to one ``over`` beyond the end of the edge."""
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.material_arrangement import _beside, _closest
    out, along = lambda t: np.array((math.cos(t), math.sin(t), 0.)), lambda t: np.array((-math.sin(t), math.cos(t), 0.))
    last = sweep + over / radius
    first, middle = last - turn, last - turn / 2
    one, other = 3e-10 * out(first), 3e-10 * out(last) - over * along(last)
    bow = (other - one) / (2 * math.sin(turn / 2))
    edge = EllipticArc((0., 0., 0.), (radius, 0., 0.), (0., radius, 0.), 0., sweep)
    arc = EllipticArc((one + other) / 2, np.array((radius, 0., 0.)) - bow * math.sin(middle),
                      np.array((0., radius, 0.)) + bow * math.cos(middle), first, turn)
    away = [_closest(edge, point)[1] for point in arc.evaluate(np.linspace(0., 1., 41))]
    assert max(away[0], away[-1]) < 1e-9 < 1.1e-9 < max(away)
    assert not _beside(arc, 0., 1., edge, 1e-9)
