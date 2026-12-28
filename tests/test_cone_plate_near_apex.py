"""A plate that passes (nearly) through the apex of a cone, or runs parallel to one of its rulings, is never missed.

The corners of an ordinary radial plate are rounded, so its plane misses the apex by about 1e-16. The section is then
a hyperbola with two arms that follow the rulings: it used to be dropped without a message.
"""
import math

import numpy as np
import pytest

from anygeometry import (Cone, GeometryError, GeometryModel, IntersectionBatchPolicy, OrientedEdge, Plane,
                         apply_intersections, plan_intersections)
from anygeometry import quadric_supports as qs

REFUSAL = "passes close to the apex of a cone"


def _cone(model, r0, r1, height, start=0., sweep=math.pi / 2, move=lambda p: p, turn=lambda d: d):
    at = lambda a, z: tuple(move(np.array(((r0 + (r1 - r0) * z / height) * math.cos(a),
                                           (r0 + (r1 - r0) * z / height) * math.sin(a), z))))
    p = model.add_points([at(start, 0), at(start + sweep, 0), at(start + sweep, height), at(start, height),
                          at(start + sweep / 2, 0), at(start + sweep / 2, height)])
    surface = Cone(tuple(move(np.zeros(3))), tuple(turn(np.array((0., 0., 1.)))), tuple(turn(np.array((1., 0., 0.)))),
                   r0, r1, height, start, sweep)
    return model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[4], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[5], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=surface)


def _radial(model, angle, corners, offset=0., move=lambda p: p):
    """A plate in the axis plane at ``angle``, moved ``offset`` across it; ``corners`` are ``(radius, z)``."""
    c, s = math.cos(angle), math.sin(angle)
    return model.add_plate(model.add_points(
        [tuple(move(np.array((r * c - offset * s, r * s + offset * c, z)))) for r, z in corners]))


def _plan(model):
    return plan_intersections(model, [model.handle("face", i) for i in model.faces]
                              + [model.handle("member", i) for i in model.members], policy=IntersectionBatchPolicy())


def _shared(plan, face=1):
    return [path.curve for a in plan.arrangements if a.face_id == face for path in a.paths if len(path.owners) > 1]


def _rotation(seed):
    q = np.random.default_rng(seed).normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _off_both(model, curve, cone, plate):
    points = curve.evaluate(np.linspace(0., 1., 33))
    origin, axis = np.asarray(cone.origin), np.asarray(cone.axis)
    z = (points - origin) @ axis
    rho = np.linalg.norm(points - origin - z[:, None] * axis, axis=1)
    slope = (cone.radius_end - cone.radius_start) / cone.height
    return max(np.abs(rho - cone.radius_start - slope * z).max() / math.hypot(1., slope),
               np.abs((points - plate.origin) @ np.asarray(plate.normal)).max())


# From near the axis out through the wall and past both ends. A corner exactly on the axis would hide the fault: the
# stored plane then holds the apex exactly.
ACROSS = [(.05, -.5), (4., -.5), (4., 1.5), (.05, 1.5)]


@pytest.mark.parametrize("angle", [.7, .70001, .2, 1.1, 1.3, math.pi / 4])
@pytest.mark.parametrize("r0, r1", [(2., 1.5), (1.5, 2.), (2., .2), (2., 1.99)])
def test_radial_plate_meets_the_cone_in_its_ruling(angle, r0, r1):
    model = GeometryModel()
    _cone(model, r0, r1, 1.)
    _radial(model, angle, ACROSS)
    cone, plate = (model.faces[i].surface for i in (1, 2))
    plan = _plan(model)
    curve, = _shared(plan)
    ends = sorted((tuple(curve.evaluate(t)) for t in (0., 1.)), key=lambda p: p[2])
    for end, radius, z in zip(ends, (r0, r1), (0., 1.)):
        assert np.allclose(end, (radius * math.cos(angle), radius * math.sin(angle), z), rtol=0, atol=1e-9)
    assert _off_both(model, curve, cone, plate) < 1e-9
    apply_intersections(model, plan, policy=IntersectionBatchPolicy())
    assert sum(type(face.surface) is Cone for face in model.faces.values()) == 2


@pytest.mark.parametrize("seed", range(12))
def test_radial_plate_on_a_turned_and_moved_cone(seed):
    rng, turn = np.random.default_rng(seed + 100), _rotation(seed)
    shift = rng.uniform(-20, 20, 3)
    move, direction = (lambda p: shift + turn @ p), (lambda d: turn @ d)
    model, angle = GeometryModel(), rng.uniform(.1, 1.4)
    _cone(model, 2., 1.2, 1.5, move=move, turn=direction)
    _radial(model, angle, [(.1, .3), (4., .3), (4., 1.1), (.1, 1.1)], move=move)
    cone, plate = (model.faces[i].surface for i in (1, 2))
    curve, = _shared(_plan(model))
    assert np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.))) == pytest.approx(
        .8 * math.hypot(1., .8 / 1.5), abs=1e-9)
    assert _off_both(model, curve, cone, plate) < 1e-9


@pytest.mark.parametrize("offset", [1e-15, -1e-13, 1e-11, 1e-9, -1e-8, 1e-7, 1e-6, -3e-6])
def test_a_plane_that_nearly_holds_the_apex(offset):
    model = GeometryModel()
    _cone(model, 2., 1.5, 1.)
    _radial(model, .7, ACROSS, offset)
    cone, plate = (model.faces[i].surface for i in (1, 2))
    curve, = _shared(_plan(model))
    assert np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.))) == pytest.approx(math.hypot(1, .5),
                                                                                                abs=1e-9)
    assert _off_both(model, curve, cone, plate) < 1.0001e-9


def test_a_plate_through_both_walls_meets_each_quarter():
    model = GeometryModel()
    for k in range(4):
        _cone(model, 2., 1.5, 1., start=k * math.pi / 2)
    _radial(model, .7, [(-3.7, .2), (4., .2), (4., .8), (-3.7, .8)])
    plan, length = _plan(model), .6 * math.hypot(1., .5)
    for face, count in ((1, 1), (3, 1), (5, 2)):
        lengths = [np.linalg.norm(np.subtract(c.evaluate(1.), c.evaluate(0.))) for c in _shared(plan, face)]
        assert sum(length == pytest.approx(value, abs=1e-9) for value in lengths) == count


@pytest.mark.parametrize("angle", [0., math.pi / 2])
def test_a_radial_plate_on_the_straight_edge_of_the_patch(angle):
    model = GeometryModel()
    _cone(model, 2., 1.5, 1.)
    _radial(model, angle, [(.1, 0.), (4., 0.), (4., 1.), (.1, 1.)])
    curve, = _shared(_plan(model))
    assert np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.))) == pytest.approx(math.hypot(1, .5),
                                                                                                abs=1e-9)


@pytest.mark.parametrize("angle", [.4, .7, 1.])
@pytest.mark.parametrize("depth", [.01, .1])
def test_a_plate_parallel_to_a_ruling_cuts_a_parabola(angle, depth):
    """The other silent answer of the same function: the ellipse of a plane one rounding away from a parabola."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 2.)
    out, side = (np.array((math.cos(angle), math.sin(angle), 0.)), np.array((-math.sin(angle), math.cos(angle), 0.)))
    ruling = np.array((0., 0., 2.)) - .5 * out
    normal = np.cross(side, ruling) / np.linalg.norm(ruling)
    model.add_plate(model.add_points([tuple(2 * out - depth * normal + x * side + y * ruling)
                                      for x, y in ((-3, -.2), (3, -.2), (3, 1.2), (-3, 1.2))]))
    cone, plate = (model.faces[i].surface for i in (1, 2))
    curves = _shared(_plan(model))
    assert len(curves) == 2                                      # the two arms of the parabola
    assert max(_off_both(model, curve, cone, plate) for curve in curves) < 1e-8


@pytest.mark.parametrize("seed", range(6))
def test_tangent_plates_that_end_on_the_edge_of_the_cone_are_still_accepted(seed):
    """A square-to-round transition: the faces touch along their straight edges and nowhere cross."""
    turn, shift = _rotation(seed), np.random.default_rng(seed).uniform(-9, 9, 3)
    move = lambda p: shift + turn @ p
    model = GeometryModel()
    _cone(model, 2., 1.4, 1.5, move=move, turn=lambda d: turn @ d)
    model.add_plate(model.add_points([tuple(move(np.array(p))) for p in
                                      ((0., 2., 0.), (-2., 2., 0.), (-2., 1.4, 1.5), (0., 1.4, 1.5))]))
    assert not _shared(_plan(model))


def test_an_arm_no_line_is_certified_for_is_refused_and_not_dropped():
    """A plane 3e-9 m inside a tangent plane: both arms cross the plate, and neither is certified as a line or chart."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 2.)
    angle, depth = .7, 3e-9
    out, side = (np.array((math.cos(angle), math.sin(angle), 0.)), np.array((-math.sin(angle), math.cos(angle), 0.)))
    ruling = np.array((0., 0., 2.)) - .5 * out
    normal = np.cross(side, ruling) / np.linalg.norm(ruling)
    model.add_plate(model.add_points([tuple(2 * out - depth * normal + x * side + y * ruling)
                                      for x, y in ((-1, -.2), (1, -.2), (1, 1.2), (-1, 1.2))]))
    with pytest.raises(GeometryError, match=REFUSAL):
        _plan(model)


def test_clear_offsets_keep_their_charts():
    """Far from the apex the answer is the exact hyperbola or ellipse, as before."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., 0., math.pi / 2)
    c, s = math.cos(.7), math.sin(.7)
    for offset in (1e-3, .1, -.5):
        plane = Plane((-offset * s, offset * c, 0.), (c, s, 0.), (0., 0., 1.))
        support = qs.plane_cone_support(plane, cone, tolerance=1e-9)
        assert not support.segments and len(support.curves) == 1
        assert type(support.curves[0]).__name__ == "QuadricIntersectionCurve"


def test_the_straight_line_bound_holds():
    """``_ApexSection.straight`` never accepts a chord that leaves the section by more than the tolerance."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., .4, 1., 0., math.pi / 2)
    support = qs.RuledSupport.from_surface(cone)
    accepted = refused = 0
    for exponent in np.linspace(-9., -2., 57):
        offset = 10. ** exponent
        plane = Plane((0., offset, 0.), (1., 0., 0.), (0., 0., 1.))
        plan = qs.get_plan(support, plane)
        section = qs._ApexSection(plane, plan)
        ends = [plan.first.exact_station(z) for z in (0., 1.)]
        z = np.linspace(0., 1., 401)
        x = np.sqrt((2. - 1.6 * z) ** 2 - offset ** 2)           # the section, station by station
        error = np.abs(x - (x[0] + (x[-1] - x[0]) * z)).max()
        ok = section.straight(*ends, 1e-9)
        accepted, refused = accepted + ok, refused + (not ok)
        assert not ok or error <= 1e-9 + 1e-15
        assert ok or error > 1e-13                               # and is no more careful than its worst station
    assert accepted and refused


@pytest.mark.parametrize("offset", [1e-6, 1e-4, .1, -1.2])
def test_the_chords_follow_the_whole_section(offset):
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1., 0., math.pi / 2)
    plane = Plane((0., offset, 0.), (1., 0., 0.), (0., 0., 1.))
    tolerance = 1e-6
    chords = np.array(tuple(qs.section_chords(plane, cone, tolerance)))
    z = np.linspace(0., 1., 501)
    room = (2. - z) ** 2 - offset ** 2
    for sign in (-1., 1.):
        points = np.column_stack((sign * np.sqrt(np.maximum(room, 0.)), np.full(z.shape, offset), z))[room >= 0]
        a, b = chords[:, 0], chords[:, 1]
        along = np.clip(np.einsum("pcj,cj->pc", points[:, None] - a, b - a)
                        / np.maximum(((b - a) ** 2).sum(axis=1), 1e-300), 0., 1.)
        gaps = np.linalg.norm(points[:, None] - a - along[..., None] * (b - a), axis=2).min(axis=1)
        assert gaps.max() <= tolerance


# ---- review round 1

def _support_plate(model, plane_points):
    return model.add_plate(model.add_points(plane_points))


@pytest.mark.parametrize("depth, silent", [(1e-15, True), (1.8e-9, False), (1e-7, False)])
def test_a_crossing_beside_an_edge_is_not_taken_for_the_edge(depth, silent):
    """R1-1: only edges that coincide by the tolerance touch; a plate that dips 1.8e-9 m into the cone crosses it."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 2.)
    inward = depth * math.hypot(1., .25)
    x = lambda z: 2. - inward - z / 4
    model.add_plate(model.add_points([(x(-.2), 0., -.2), (x(-.2), 1., -.2), (x(2.2), 1., 2.2), (x(2.2), 0., 2.2)]))
    if silent:
        assert not _shared(_plan(model))
        return
    try:
        assert _shared(_plan(model))
    except GeometryError as error:
        assert REFUSAL in str(error)


def test_an_arm_is_cut_at_the_seam_of_the_patch():
    """R1-2: the part of an arm that lies outside the angular range by more than the tolerance is not published."""
    plane = Plane((0., 1e-6, 0.), (1., 0., 0.), (0., 0., 1.))
    for start in (7.5e-7, -7.5e-7):
        cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1., start, math.pi / 2)
        support = qs.plane_cone_support(plane, cone, tolerance=1e-9)
        points = [p for segment in support.segments for p in segment]
        points += [curve.evaluate(t) for curve in support.curves for t in (0., 1.)]
        z = sorted(p[2] for p in points)
        assert z[-1] == pytest.approx(1., abs=1e-9)
        assert z[0] == pytest.approx(2 / 3 if start > 0 else 0., abs=2e-3)          # 1e-9 m sideways is 1e-3 m along


def test_large_periodic_angles_do_not_move_the_line():
    """R1-3: 2**22 turns; the direction of an arm is not rounded together with them."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1., 2 ** 22 * math.tau, math.pi / 2)
    plane = Plane((0., 1e-11, 0.), (1., 0., 0.), (0., 0., 1.))
    support = qs.plane_cone_support(plane, cone, tolerance=1e-9)
    assert support.segments
    assert max(abs(p[1] - 1e-11) for segment in support.segments for p in segment) < 1e-14


def test_chords_are_refused_where_the_coordinates_are_too_coarse():
    cone = Cone((1e9, 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1., 0., math.pi / 2)
    plane = Plane((1e9, 1e-4, 0.), (1., 0., 0.), (0., 0., 1.))
    with pytest.raises(GeometryError, match=REFUSAL):
        tuple(qs.section_chords(plane, cone, 2.5e-10))


def test_an_ellipse_that_leaves_the_cone_is_not_published():
    """R1-4: no rim crossing in this narrow patch, so the ends said nothing; the arc was 2.5e-4 m off the cone."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., .1761135732183564, .021530016982014788)
    plane = Plane((1.97, 0., 0.), (0., 1., 0.), (-.500000000000001, 0., 1.))
    support = qs.plane_cone_support(plane, cone, tolerance=1e-9)
    assert support.curves
    for curve in support.curves:
        points = curve.evaluate(np.linspace(0., 1., 33))
        assert np.abs(np.hypot(points[:, 0], points[:, 1]) - 2. + .5 * points[:, 2]).max() < 1e-8


@pytest.mark.parametrize("sweep", [.4, -.4])
def test_a_chart_that_holds_near_the_apex_is_kept(sweep):
    """R1-5: a tiny pointed cone with a well resolved chart keeps it."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), .001, 0., .001, 0. if sweep > 0 else .4, sweep)
    support = qs.plane_cone_support(Plane((0., 1e-10, 0.), (1., 0., 0.), (0., 0., 1.)), cone, tolerance=1e-9)
    assert not support.segments and len(support.curves) == 1


def test_the_seam_of_a_trace_stays_on_the_cone():
    """R1-10: the largest distance along the seam decides, not the value where rho^2 - r^2 is largest."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath, _steep_trace_seam
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 100., 990., 0., math.pi / 2)
    ends = [np.array((math.sqrt(r * r - 3.6e-9), 6e-5, z)) for r, z in ((1., 0.), (100., 990.))]
    trace = LinePath(*(tuple(ends[0] + t * (ends[1] - ends[0])) for t in (.65, .8)))
    point = trace.evaluate(0.)
    u, _v = cone.local_uv(point)
    seam = LinePath(tuple(cone.evaluate(u, -1)), tuple(cone.evaluate(u, 2)))
    assert _steep_trace_seam(cone, seam, point, [ArrangementPath(trace)], 1e-9) is seam


# ---- found by random comparison

def test_a_plate_tangent_along_a_ruling_shares_that_ruling():
    """Rounding puts the plane on either side of the cone; the contact is the same ruling."""
    for seed in range(8):
        turn, shift = _rotation(seed), np.random.default_rng(seed).uniform(-9, 9, 3)
        move = lambda p: shift + turn @ p
        model = GeometryModel()
        _cone(model, 2., 1.4, 1.5, start=-.8, move=move, turn=lambda d: turn @ d)
        model.add_plate(model.add_points([tuple(move(np.array(p))) for p in
                                          ((2.1, -1., -.25), (2.1, 1., -.25), (1.3, 1., 1.75), (1.3, -1., 1.75))]))
        curve, = _shared(_plan(model))
        assert np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.))) == pytest.approx(
            1.5 * math.hypot(1., .4), abs=1e-9)


def test_a_plate_that_touches_a_rim_from_outside_touches_it_in_a_point():
    """R1-6"""
    model = GeometryModel()
    _cone(model, 2., 1., 1., start=.5, sweep=2.)
    model.add_plate(model.add_points([(-1., 2., -.1), (1., 2., -.1), (1., 2., .5), (-1., 2., .5)]))
    contact, = _plan(model).face_contacts
    assert np.allclose(contact.position, (0., 2., 0.), rtol=0, atol=1e-9)


def test_a_point_is_found_on_a_steep_chart_despite_its_rounding():
    """The angle of a point 300 m from the origin is known to 1e-14; along this chart that is 1e-8 m."""
    shift, count = np.array((211.3, -300.7, 97.1)), 0
    for angle in np.linspace(.2, 1.3, 12):
        out, side = np.array((math.cos(angle), math.sin(angle), 0.)), np.array((-math.sin(angle), math.cos(angle), 0.))
        cone = Cone(tuple(shift), (0., 0., 1.), (1., 0., 0.), .13, .08, .13, 0., math.pi / 2)
        plane = Plane(tuple(shift + 1.5e-6 * side), tuple(out), (0., 0., 1.))
        support = qs.charts_support(cone, plane, tolerance=1e-9)
        for curve in support.curves:
            for t in (.21, .5, .83):
                point = curve.evaluate(t)
                for nudge in np.vstack((np.eye(3), -np.eye(3))) * 3e-14:
                    count += 1
                    assert curve.parameters_of(point + nudge, tolerance=1e-9)
    assert count > 100
