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
    # each of the two ends may be off by the tolerance
    assert np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.))) == pytest.approx(math.hypot(1, .5),
                                                                                                abs=2e-9)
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
    assert max(_off_both(model, curve, cone, plate) for curve in curves) < 1e-9
    # Each arm runs from rim to rim (or to the seam of the quarter): its ends solve the equation of the section there.
    unit = np.cross(side, ruling) / np.linalg.norm(ruling)
    for sign, curve in zip((-1., 1.), sorted(curves, key=lambda c: float(c.evaluate(.5) @ side))):
        points = curve.evaluate(np.linspace(0., 1., 65))
        order = points[:, 2].argsort()
        for z, end in ((0., points[order[0]]), (2., points[order[-1]])):
            r = 2. - z / 4
            along = (2 * (unit @ out) - depth - z * unit[2]) / (unit @ out)
            expected = along * out + sign * math.sqrt(r * r - along * along) * side + (0., 0., z)
            if min(expected[0], expected[1]) >= 0:
                assert np.linalg.norm(end - expected) < 1e-9
            else:
                assert min(end[0], end[1]) == pytest.approx(0., abs=1e-9)
        assert (np.diff(points[order, 2]) < .2).all()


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
    # and back: every point of a chord lies near the section itself, so there is no stray chord
    points = (chords[:, None, 0] + np.linspace(0., 1., 33)[None, :, None]
              * (chords[:, None, 1] - chords[:, None, 0])).reshape(-1, 3)
    top = min(1., 2. - abs(offset))                              # where the section turns round, or the rim
    fine = np.unique(np.concatenate((np.linspace(0., top, 2001), top - np.geomspace(1e-14, 1e-2, 1000))))
    x = np.sqrt(np.maximum((2. - fine) ** 2 - offset ** 2, 0.))
    arms = [np.column_stack((sign * x, np.full(x.shape, offset), fine)) for sign in (-1., 1.)]
    a, b = np.concatenate([arm[:-1] for arm in arms]), np.concatenate([arm[1:] for arm in arms])
    size = np.maximum(((b - a) ** 2).sum(axis=1), 1e-300)
    for point in points:
        along = np.clip(((point - a) * (b - a)).sum(axis=1) / size, 0., 1.)
        assert np.linalg.norm(point - a - along[:, None] * (b - a), axis=1).min() <= tolerance * 1.1   # the polygon's own error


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


# ---- review round 2

def test_a_chart_that_holds_is_kept_far_from_the_origin():
    """R2-1: the rounding of the coordinates only counts where a line is needed."""
    model, far = GeometryModel(), np.array((0., 0., 150000.))
    _cone(model, 2., 1., 1., move=lambda p: p + far)
    _radial(model, 0., ACROSS, offset=1e-4, move=lambda p: p + far)
    curve, = _shared(_plan(model))
    assert np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.))) == pytest.approx(math.sqrt(2.), abs=1e-6)


def _dipped(depth, start, sweep, low, high):
    """A plate in ``x = r(z) - depth``, nearly tangent to the cone along its ruling at y = 0."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 2., start=start, sweep=sweep)
    x = lambda z: 2. - z / 4 - depth
    model.add_plate(model.add_points([(x(-.2), low, -.2), (x(-.2), high, -.2), (x(2.2), high, 2.2), (x(2.2), low, 2.2)]))
    return model


def test_two_arms_beside_a_ruling_are_not_replaced_by_it():
    """R2-2: 3e-10 m deep the plane has two arms 3e-5 m beside the ruling. Only rounding makes it tangent."""
    with pytest.raises(GeometryError, match=REFUSAL):
        _plan(_dipped(3e-10, -.5, 1., -.4, .4))


def test_two_edges_that_coincide_by_the_tolerance_stay_edges():
    """R2-2, first half: up to the arm both faces stay within 3e-10 m of each other. That is the common edge."""
    plan = _plan(_dipped(3e-10, 0., math.pi / 2, 0., 1.))
    assert not _shared(plan) and not plan.face_contacts


@pytest.mark.parametrize("depth", [3e-9, 1e-3, .1])
def test_a_corner_that_touches_the_section_is_a_contact(depth):
    """R2-3: near a tangent plane as well as far from it."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 2.)
    x = lambda z: 2. - z / 4 - depth
    y = math.sqrt(depth * (3.5 - depth))
    model.add_plate(model.add_points([(x(1.), y, 1.), (x(.7), y + .1, .7), (x(1.3), y + .1, 1.3)]))
    contact, = _plan(model).face_contacts
    assert np.allclose(contact.position, (x(1.), y, 1.), rtol=0, atol=2e-9)


def test_a_shortened_arm_is_completed():
    """R2-4: what the curves hold of an arm is compared from end to end."""
    from types import SimpleNamespace
    from anygeometry import batch_intersections as bi
    model = GeometryModel()
    _cone(model, 2., 1., 1.)
    _radial(model, 0., ACROSS, offset=1e-6)
    seen = []
    original = bi._checked_steep_section
    try:
        bi._checked_steep_section = lambda *a, **k: seen.append(a) or original(*a, **k)
        _plan(model)
    finally:
        bi._checked_steep_section = original
    first, second, _cut, tolerance, check = seen[0][:5]
    plane, cone = sorted((first.support, second.support), key=lambda s: isinstance(s, Cone))
    chart, = [c for c in qs.charts_support(cone, plane, tolerance=1e-9).curves if c.evaluate(.5)[0] > 0]
    for pieces in ([chart.subcurve(.3, .7)], [chart.subcurve(0., .4), chart.subcurve(.6, 1.)], [],
                   [chart.subcurve(2e-8, 1 - 2e-8)], [chart.subcurve(0., 1 - 4e-8)], [chart.subcurve(4e-8, 1.)]):   # R3-9, R4-3
        whole = original(first, second, lambda: tuple(pieces), tolerance, check)
        z = sorted((float(c.evaluate(0.)[2]), float(c.evaluate(1.)[2])) for c in whole)
        assert min(map(min, z)) < 3e-9 and max(map(max, z)) > 1 - 3e-9 and len(z) == 1


def test_an_empty_ellipse_on_a_patch_that_ends_in_the_apex_is_not_believed():
    """R2-5"""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 2., 1., -2.3, .21)
    slope = 2.000000000000002
    plane = Plane((-1.362628114414886, 0., 0.), (0., 1., 0.), tuple(np.array((slope, 0., 1.)) / math.hypot(slope, 1.)))
    curve, = qs.cone_support(plane, cone, tolerance=1e-9).curves
    points = curve.evaluate(np.linspace(0., 1., 101))
    assert np.linalg.norm(points - (-.5026281144, -.6978287602, .43), axis=1).min() < 1e-2


def test_an_ellipse_is_held_to_the_tolerance_of_the_pair():
    """R2-6: its arc lay 9.8e-9 m off the cone."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., 1.3, .21)
    plane = Plane((.5095924576491739, 0., 0.), (0., 1., 0.), (-.500000005, 0., 1.))
    curve, = qs.cone_support(plane, cone, tolerance=1e-9).curves
    points = curve.evaluate(np.linspace(0., 1., 65))
    assert np.abs(np.hypot(points[:, 0], points[:, 1]) - 2. + points[:, 2] / 2).max() < 1e-9


@pytest.mark.parametrize("turn", [1., -1.])
def test_a_line_replaces_every_fragment_of_its_arm(turn):
    """R2-7: at the seam of a full turn a piece of the arm was left beside the line."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1., .99e-6, turn * 2 * math.pi)
    support = qs.plane_cone_support(Plane((0., 1e-6, 0.), (1., 0., 0.), (0., 0., 1.)), cone, tolerance=1e-9)
    ends = [segment for segment in support.segments] + [(c.evaluate(0.), c.evaluate(1.)) for c in support.curves]
    for sign in (-1., 1.):
        spans = sorted(sorted((float(p[2]), float(q[2]))) for p, q in ends if sign * (p[0] + q[0]) > 0)
        assert spans[0][0] == pytest.approx(0., abs=1e-8) and spans[-1][1] == pytest.approx(1., abs=1e-8)
        assert all(b[0] == pytest.approx(a[1], abs=1e-8) for a, b in zip(spans, spans[1:]))


def test_the_r4_route_keeps_its_own_ruling():
    """R2-8: the later check of rounded sections must not judge what that route has certified."""
    from anygeometry import batch_intersections as bi
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.r4_trim_membership import experimental_trim_membership
    model = GeometryModel()
    p = model.add_points([(10., 0., 0.), (0., 10., 0.), (0., 5., 3.), (5., 0., 3.), (6., 8., 0.), (3., 4., 3.)])
    surface = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 10., 5., 3., 0., math.pi / 2)
    model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[4], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[5], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=surface)
    model.add_plate(model.add_points([(10., 0., 0.), (10., 1., 0.), (5., 1., 3.), (5., 0., 3.)]))
    kept, original = [], bi._checked_steep_section
    try:
        bi._checked_steep_section = lambda f, s, cut, *a: kept.append((tuple(cut()), original(f, s, cut, *a))) or kept[-1][1]
        with experimental_angular_patch(), experimental_trim_membership():
            try:
                _plan(model)
            except GeometryError:
                pass                                             # its refusal of the faces afterwards is not new
    finally:
        bi._checked_steep_section = original
    assert kept and all(before == after for before, after in kept) and any(before for before, _after in kept)


def test_chords_ask_whether_to_stop_before_they_work():
    """R2-11"""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1., 0., math.pi / 2)
    asked = []
    chords = qs.section_chords(Plane((0., -1.2, 0.), (1., 0., 0.), (0., 0., 1.)), cone, 1e-6,
                               lambda: asked.append(1) or False)
    next(iter(chords))
    assert asked


def test_ordinary_pairs_leave_before_the_exact_checks(monkeypatch):
    """R2-13"""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., 0., math.pi / 2)
    plane = Plane((0., .3, 0.), (1., 0., 0.), (0., 0., 1.))
    monkeypatch.setattr(qs, "_ApexSection", None)
    assert not qs.rounded_steep_section(plane, cone, 1e-9)
    assert len(qs.cone_support(plane, cone, tolerance=1e-9).curves) == 1


# ---- review round 3

def test_a_chart_that_holds_is_kept_where_no_line_could_be_certified():
    """R3-1: half the offset of R2-1; the later check must not ask for more digits than the coordinates have."""
    model, far = GeometryModel(), np.array((0., 0., 150000.))
    _cone(model, 2., 1., 1., move=lambda p: p + far)
    _radial(model, 0., ACROSS, offset=5e-5, move=lambda p: p + far)
    curve, = _shared(_plan(model))
    assert np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.))) == pytest.approx(math.sqrt(2.), abs=1e-6)


def test_only_the_last_digits_of_the_corners_make_a_plate_tangent():
    """R3-2: 2e-14 m deep, a hundred ulp, the plane has two arms 5e-7 m apart; one line does not stand for them."""
    try:
        curves = _shared(_plan(_dipped(2e-14, -.5, 1., -.4, .4)))
    except GeometryError:
        return
    assert len(curves) == 2


def test_a_corner_contact_beside_a_chart():
    """R3-3"""
    model, depth = GeometryModel(), 1e-10
    _cone(model, 2., 1.5, 2.)
    x = lambda z: 2. - z / 4 - depth
    y = math.sqrt(depth * (3.5 - depth))
    model.add_plate(model.add_points([(x(1.), y, 1.), (x(.7), y + .1, .7), (x(1.3), y + .1, 1.3)]))
    contact, = _plan(model).face_contacts
    assert np.allclose(contact.position, (x(1.), y, 1.), rtol=0, atol=2e-9)


def test_a_notch_between_the_edge_and_the_crossing_parts_them():
    """R3-4: both faces must hold the strip from the common edge to the arm."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 2.)
    x = lambda z: 2. - z / 4 - 3e-10
    model.add_plate(model.add_points([(x(z), y, z) for y, z in (
        (-.4, -.2), (.4, -.2), (.4, 2.2), (1e-5, 2.2), (1e-5, -.1), (0., -.1), (0., 2.2), (-.4, 2.2))]))
    try:
        assert _shared(_plan(model))
    except GeometryError as error:
        assert REFUSAL in str(error)


def test_many_turns_of_the_start_angle_do_not_hide_the_section():
    """R3-6: at 2**30 turns one ulp of the angle is wider than the section."""
    for start in (0., 2 ** 30 * math.tau):
        cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 0., 1., start, .21)
        try:
            support = qs.cone_support(Plane((0., -1e-7, 0.), (1., 0., 0.), (0., 0., 1.)), cone, tolerance=1e-9)
        except GeometryError as error:
            assert str(error) == qs.NEAR_APEX_REFUSAL
        else:
            assert start == 0. or support.curves or support.segments


def test_an_ellipse_is_held_to_the_rims_at_the_tolerance_of_the_pair():
    """R3-8: it ended 7.5e-9 m from the rim."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1.1, 1., -.5, 2.)
    plane = Plane((.8, 0., 0.), (0., 1., 0.), (.10000000279703576, 0., 1.))
    curves = qs.cone_support(plane, cone, tolerance=1e-9).curves
    ends = np.array([curve.evaluate(t) for curve in curves for t in (0., 1.)])
    for z in (0., 1.):
        x, r = .8 + .10000000279703576 * z, 1. + z / 10
        assert np.linalg.norm(ends - (x, math.sqrt(r * r - x * x), z), axis=1).min() < 1e-9


def test_the_junctions_of_the_r4_route_are_unchanged():
    """R3-10"""
    from anygeometry.arrangement_geometry import LinePath, curve_junctions
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.r4_trim_membership import experimental_trim_membership
    cone = Cone((100000., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., 0., math.pi / 2)
    chart, = qs.charts_support(cone, Plane((100000., .3, 0.), (1., 0., 0.), (0., 0., 1.)), tolerance=1e-9).curves
    start = np.asarray(chart.evaluate(.5)) + (0., 8e-10, 0.)
    line = LinePath(tuple(start), tuple(start + (0., .001, .0001)))
    with experimental_angular_patch(), experimental_trim_membership():
        assert curve_junctions(chart, line, tolerance=1e-9) == ()


def test_a_parabola_with_an_end_on_its_pole_is_no_division_by_zero():
    """R3-11"""
    model = GeometryModel()
    _cone(model, 2., 1.7, 1.)
    lean = .30000000000000004
    model.add_plate(model.add_points([(1.65 - lean * z, y, z) for y, z in ((-3., -.5), (3., -.5), (3., 1.5), (-3., 1.5))]))
    curve, = _shared(_plan(model))
    assert _off_both(model, curve, model.faces[1].surface, model.faces[2].surface) < 1e-9


def test_no_chord_follows_a_cancellation():
    """R3-12"""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1., 0., math.pi / 2)
    stop = []

    def check():
        if stop:
            raise InterruptedError
        return False

    chords = qs.section_chords(Plane((0., 1e-8, 0.), (1., 0., 0.), (0., 0., 1.)), cone, 1e-6, check)
    next(chords)
    stop.append(1)
    with pytest.raises(InterruptedError):
        next(chords)


# ---- review round 4

@pytest.mark.parametrize("z0", [.31, .6, .9, 1.])
@pytest.mark.parametrize("tip", [0., 1e-6, 1e-4, 1e-2])
def test_a_corner_that_dips_into_the_section_is_seen(z0, tip):
    """R4-1: 1e-7 m from tangent a chart point is only known to 1e-8 m along the ruling; crossings went missing."""
    depth, model = 1e-7, GeometryModel()
    _cone(model, 2., 1.5, 2.)
    x = lambda z: 2. - z / 4 - depth
    y = math.sqrt(depth * (2 * (2. - z0 / 4) - depth))
    model.add_plate(model.add_points([(x(z0), y - tip, z0), (x(z0 - .1), y + .1, z0 - .1), (x(z0 + .1), y + .1, z0 + .1)]))
    if not tip:
        contact, = _plan(model).face_contacts
        assert np.allclose(contact.position, (x(z0), y, z0), rtol=0, atol=2e-9)
        return
    try:
        assert _shared(_plan(model))
    except GeometryError as error:
        assert REFUSAL in str(error)


def test_the_ellipse_stays_the_answer_where_it_holds_the_section():
    """Found by comparison with main: next to a tangent plane the arc is a better curve than the chart."""
    from anygeometry.exact_curves import EllipticArc
    frame = np.array([[0.18155260845351973, 0.9773022710635019, -0.10917381250943047],
                      [0.9748287721560417, -0.19347109152134556, -0.11080524230506036],
                      [-0.1294121916222234, -0.08630879282935403, -0.9878275542521946]])
    move = lambda p: frame @ p
    model = GeometryModel()
    _cone(model, 2., 2.4, 2., move=move, turn=move)
    model.add_plate(model.add_points([(1.7208366261883485, 1.0775464779240693, -1.4913608334086261),
                                      (1.8248362194991143, 0.910994869034283, -1.37362990019648),
                                      (1.8371402870832134, 0.910398920999956, -1.596008237314965)]))
    cone, plate = model.faces[1].surface, model.faces[2].surface
    curve, = _shared(_plan(model))
    assert type(curve) is EllipticArc
    assert _off_both(model, curve, cone, plate) < 1e-9
    length = np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.)))
    assert length == pytest.approx(4.1634e-5, abs=1e-8)


def test_a_section_followed_far_from_the_origin_stays_cheap(monkeypatch):
    """The check follows the section in long steps where no edge is near: 9000 chords took half a minute."""
    count, original = [], qs.section_chords
    model, far = GeometryModel(), np.array((60., -70., 40.))
    _cone(model, 2., .5, 2., move=lambda p: p + far)
    x = lambda z: 2. - .75 * z - 2e-4
    model.add_plate(model.add_points([tuple(far + p) for p in ((x(.8), .02, .8), (x(.6), .3, .6), (x(1.), .3, 1.))]))

    def counted(*args, **options):
        for item in original(*args, **options):
            count.append(item)
            yield item

    monkeypatch.setattr(qs, "section_chords", counted)
    _plan(model)
    assert 0 < len(count) < 200


def test_ordinary_junctions_a_kilometre_away_are_unchanged():
    """R4-4: eight roundings move this chart by less than the tolerance, so its points are placed as before."""
    from anygeometry.arrangement_geometry import LinePath, curve_junctions
    cone = Cone((1000., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., 0., math.pi / 2)
    chart, = qs.charts_support(cone, Plane((1000., .015, 0.), (1., 0., 0.), (0., 0., 1.)), tolerance=1e-9).curves
    start = np.asarray(chart.evaluate(.5)) + (8e-10, 0., 0.)
    assert curve_junctions(chart, LinePath(tuple(start), tuple(start + (0., .001, .0001))), tolerance=1e-9) == ()


@pytest.mark.parametrize("turns", [0, 2 ** 24])
@pytest.mark.parametrize("sweep", [.21, -.21])
def test_both_seams_are_reduced_alike(turns, sweep):
    """R4-5"""
    start = turns * math.tau
    wrap = lambda angle: math.atan2(math.sin(angle), math.cos(angle))
    inside = wrap(start + sweep) - math.copysign(1e-9, sweep)
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1., start, sweep)
    out, side = (math.cos(inside), math.sin(inside), 0.), np.array((-math.sin(inside), math.cos(inside), 0.))
    support = qs.cone_support(Plane(tuple(1e-14 * side), out, (0., 0., 1.)), cone, tolerance=1e-9)
    z = [float(p[2]) for segment in support.segments for p in segment]
    z += [float(curve.evaluate(t)[2]) for curve in support.curves for t in (0., 1.)]
    assert min(z) == pytest.approx(0., abs=1e-8) and max(z) == pytest.approx(1., abs=1e-8)


# ---- review round 5

def test_an_edge_that_crosses_the_section_at_a_tiny_angle_is_no_clear_edge():
    """R5-1: the crossing point of two nearly parallel lines cancels; the stretch across the edge was taken as a whole."""
    model = GeometryModel()
    _cone(model, 2., 1., 8.)
    model.add_plate(model.add_points([(0., .0003, -1.), (2.1249999339415933, .0003, -1.),
                                      (.874999993941592, .0003, 9.), (0., .0003, 9.)]))
    curve, = _shared(_plan(model))
    z = sorted(float(curve.evaluate(t)[2]) for t in (0., 1.))
    assert z[0] == pytest.approx(4.700000002, abs=1e-6) and z[1] == pytest.approx(8., abs=2e-9)


def test_a_segment_is_clear_of_an_edge_only_by_proof():
    """R5-1: lines that pass each other at a known distance, over all angles down to parallel."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.batch_intersections import _clear_of
    rng = np.random.default_rng(5)
    seen = 0
    for _ in range(400):
        angle, gap = 10. ** rng.uniform(-14, 0), 10. ** rng.uniform(-10, -2)
        turn = _rotation(int(rng.integers(1 << 30)))
        half, other = rng.uniform(.1, 5., 2)
        crossing = rng.uniform(-.9, .9)
        start, end = turn @ (-half, 0., 0.), turn @ (half, 0., 0.)
        along = np.array((math.cos(angle), math.sin(angle), 0.))
        base = np.array((crossing * half, 0., gap))
        edge = LinePath(tuple(turn @ (base - other * along)), tuple(turn @ (base + other * along)))
        # the two lines pass each other at the distance ``gap``, inside both segments
        assert not _clear_of(LinePath(tuple(start), tuple(end)), edge, gap * 1.001 + 1e-13)
        seen += _clear_of(LinePath(tuple(start), tuple(end)), edge, gap * .5)
    assert seen > 100                                            # and it does say yes


def test_the_arms_are_complete_at_the_rims_or_refused():
    """R5-4: an arm began 4.6e-9 m above the rim."""
    model = GeometryModel()
    _cone(model, 2., 1.75, 1., start=.06, sweep=.5)
    e, f = np.array((math.cos(.31), math.sin(.31), 0.)), np.array((-math.sin(.31), math.cos(.31), 0.))
    rise = np.array((0., 0., 1.)) - e / 4
    model.add_plate(model.add_points([tuple((2. - 1e-7) * e + y * f + z * rise)
                                      for y, z in ((-.4, -.1), (.4, -.1), (.4, 1.1), (-.4, 1.1))]))
    try:
        curves = _shared(_plan(model))
    except GeometryError as error:
        assert REFUSAL in str(error)
        return
    z = [float(curve.evaluate(t)[2]) for curve in curves for t in (0., 1.)]
    assert len(curves) == 2 and max(min(abs(v), abs(v - 1.)) for v in z) <= 2e-9


@pytest.mark.parametrize("height", [0., 40000.])
def test_a_patch_that_starts_after_some_turns_keeps_its_chart(height):
    """R5-5"""
    for start in (-.3, 5 * math.tau - .3):
        cone = Cone((0., 0., height), (0., 0., 1.), (1., 0., 0.), 2., 1., 1., start, .6)
        plane = Plane((0., .0003, height), (1., 0., 0.), (0., 0., 1.))
        curve, = qs.cone_support(plane, cone, tolerance=1e-9).curves
        z = sorted(float(curve.evaluate(t)[2]) - height for t in (0., 1.))
        assert z == pytest.approx([0., 1.], abs=1e-6)


def test_a_slender_cone_is_an_ordinary_cone():
    """R5-6: the far apex of a small taper says nothing about rounding at the wall."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.9999, 1., 0., math.pi / 2)
    assert not qs.rounded_steep_section(Plane((0., .3, 0.), (1., 0., 0.), (0., 0., 1.)), cone, 1e-9)
    assert qs.rounded_steep_section(Plane((0., 1e-9, 0.), (1., 0., 0.), (0., 0., 1.)), cone, 1e-9)


# ---- review round 6: the route by angle answers wherever it is proved complete

@pytest.mark.parametrize("offset", [3e-6, 1e-5, -1e-5, 1e-4])
def test_a_chart_that_reaches_both_rims_stays(offset):
    """R6-1: rounding could have moved its ends; they lie within the tolerance of the rims, so it is the answer."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 1.)
    _radial(model, .7, ACROSS, offset)
    plane, cone = sorted((model.faces[i].surface for i in (1, 2)), key=lambda s: isinstance(s, Cone))
    chart, = [c for c in qs.charts_support(cone, plane, tolerance=1e-9).curves if c.evaluate(.5)[1] > 0]
    curve, = _shared(_plan(model))
    assert type(curve) is type(chart)
    ends = [sorted(c.evaluate(t).tolist() for t in (0., 1.)) for c in (curve, chart)]
    assert np.allclose(*ends, rtol=0, atol=1e-9)


def test_a_corner_that_touches_a_parabola_keeps_its_contact():
    """R6-3: the replacement of the ellipse could not be cut there, and the plan was refused."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 2.)
    d, z0, r = 1e-11, 1.29, lambda z: 2. - z / 4
    y = math.sqrt(d * (2 * r(z0) - d))
    model.add_plate(model.add_points([(r(z0) - d, y, z0), (r(z0 - .1) - d, y + .1, z0 - .1),
                                      (r(z0 + .1) - d, y + .1, z0 + .1)]))
    contact, = _plan(model).face_contacts
    assert np.linalg.norm(np.subtract(contact.position, (r(z0) - d, y, z0))) < 1e-9


def test_no_curve_beyond_the_patch_is_published():
    """R6-5: the ends of this chart lay thousands of kilometres away."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 2.)
    x = lambda y, z: (2. - z / 4 + 3e-10 - 2e-5 * y, y, z)
    model.add_plate(model.add_points([x(0., -.1), x(.2, -.1), x(.2, 2.1), x(0., 2.1)]))
    plan = _plan(model)
    assert not _shared(plan) and len(plan.face_contacts) == 1


def test_a_plane_that_touches_the_small_rim_touches_it_in_a_point():
    """R6-6: the plane cuts an ellipse further out, and the route to it left the rim out."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 2., -.5, 1.)
    lean = np.array((-.250001, 0., 1.)) / math.hypot(.250001, 1.)
    result = qs.cone_support(Plane((1.5, 0., 2.), (0., 1., 0.), tuple(lean)), cone, tolerance=1e-9)
    assert not result.curves and np.allclose(result.points, [(1.5, 0., 2.)], rtol=0, atol=1e-9)


@pytest.mark.parametrize("cut", [4e-9, 2e-9])
def test_an_arm_short_of_its_rim_by_more_than_the_tolerance_is_completed(cut):
    """R6-8"""
    from anygeometry import batch_intersections as bi
    model = GeometryModel()
    _cone(model, 2., 1., 1.)
    _radial(model, 0., ACROSS, offset=1e-6)
    seen, original = [], bi._checked_steep_section
    try:
        bi._checked_steep_section = lambda *a, **k: seen.append(a) or original(*a, **k)
        _plan(model)
    finally:
        bi._checked_steep_section = original
    first, second, _cut, tolerance, check = seen[0][:5]
    plane, cone = sorted((first.support, second.support), key=lambda s: isinstance(s, Cone))
    chart, = [c for c in qs.charts_support(cone, plane, tolerance=1e-9).curves if c.evaluate(.5)[0] > 0]
    rows = original(first, second, lambda: (chart.subcurve(0., 1 - cut),), tolerance, check)
    z = [float(curve.evaluate(t)[2]) for curve in rows for t in (0., 1.)]
    assert (max(min(abs(v), abs(v - 1.)) for v in z)) * math.sqrt(2) <= 1.01e-9


def test_a_junction_is_recovered_only_where_the_pair_is_steep():
    """R6-9: the measure of the pair and the one of a point on its curve are the same."""
    from anygeometry.arrangement_geometry import LinePath, curve_junctions
    cone = Cone((1000., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., 0., math.pi / 2)
    plane = Plane((1000., .01, 0.), (1., 0., 0.), (0., 0., 1.))
    assert not qs.rounded_steep_section(plane, cone, 1e-9)
    chart = qs.charts_support(cone, plane, tolerance=1e-9).curves[0]
    start = np.asarray(chart.evaluate(.5)) + (8e-10, 0., 0.)
    line = LinePath(tuple(start), tuple(start + (0., .001, .0001)))
    assert curve_junctions(chart, line, tolerance=1e-9) == ()


@pytest.mark.parametrize("offset", [0., 1e-13, -1e-11, 5e-10, -5e-10])
@pytest.mark.parametrize("seam", [.4, .4 + math.pi / 2])
def test_a_radial_plate_across_the_straight_edge_of_the_patch_is_found(seam, offset):
    """Found by comparison: the line lies on the edge of the patch by the tolerance, and that excused a missing line."""
    model = GeometryModel()
    _cone(model, 4.7, 14.2, 4.25, start=.4)
    _radial(model, seam, [(0., 1.2), (28., 1.2), (28., 3.), (0., 3.)], offset)
    curve, = _shared(_plan(model))
    assert np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.))) == pytest.approx(
        1.8 * math.hypot(1., 9.5 / 4.25), abs=1e-8)


def test_a_chart_that_only_its_rounding_keeps_from_the_rim_stays_where_no_line_is_certified():
    """Found by comparison (seed 5, model 306): the chart ends a little more than 1e-9 m from the rim, and the plan was refused."""
    turn, shift, offset = _rotation(3), np.array((211.3, -300.7, 97.1)), 10 ** (-4.4 + 1.2 * 34 / 140)
    model = GeometryModel()
    _cone(model, 2.53, 7.6, 7.6, move=lambda p: shift + turn @ p, turn=lambda d: turn @ d)
    c, s = math.cos(.8), math.sin(.8)
    model.add_plate(model.add_points([tuple(shift + turn @ (r * c - offset * s, r * s + offset * c, z))
                                      for r, z in ((0., -3.8), (15., -3.8), (15., 11.4), (0., 11.4))]))
    curve, = _shared(_plan(model))
    assert type(curve).__name__ == "QuadricIntersectionCurve"
    assert np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.))) == pytest.approx(
        7.6 * math.hypot(1., 5.07 / 7.6), abs=1e-8)


# ---- review round 7

def _cone_and_plate(corners, surface=None):
    """``r = 2 - z/4`` for ``0 <= z <= 2`` on both sides of the plane ``y = 0``, and a plate."""
    model = GeometryModel()
    at = lambda a, z: ((2. - z / 4) * math.cos(a), (2. - z / 4) * math.sin(a), z)
    p = model.add_points([at(-.5, 0.), at(.5, 0.), at(.5, 2.), at(-.5, 2.), at(0., 0.), at(0., 2.)])
    model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[4], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[5], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 2., -.5, 1.))
    q = model.add_points(corners)
    if surface is None:
        model.add_plate(q)
    else:
        model.add_face_from_loop([OrientedEdge(model.add_line(q[k], q[(k + 1) % 4]), True) for k in range(4)],
                                 surface=surface)
    return model


def _across(slope):
    return tuple(np.array((slope, 0., 1.)) / math.hypot(slope, 1.))


def test_a_section_that_turns_round_on_the_rim_stays_out_of_the_cone():
    """R7-1: main publishes an arc 0.2 m above the cone, because the middle of it is the point where it touches."""
    plan = _plan(_cone_and_plate([(1.5 - .2513 * t, y, 2 + t) for y, t in ((-.4, -.2), (.4, -.2), (.4, .2), (-.4, .2))]))
    contact, = plan.face_contacts
    assert not _shared(plan) and np.allclose(contact.position, (1.5, 0., 2.), rtol=0, atol=1e-7)


def test_an_edge_of_the_plate_that_touches_the_section_touches_it_once():
    """R7-2, R7-3: the turn of the section lies on the edge; nothing was found, or the ends of the stretch within the
    tolerance as two more contacts."""
    lean = -.25 + 1e-8
    at = lambda y, z: (1.6875 + lean * (z - 1.25), y, z)
    plan = _plan(_cone_and_plate([at(-.4, 1.25), at(.4, 1.25), at(.4, 1.75), at(-.4, 1.75)],
                                 Plane((1.6875, 0., 1.25), (0., 1., 0.), _across(lean))))
    contact, = plan.face_contacts
    assert np.allclose(contact.position, (1.6875, 0., 1.25), rtol=0, atol=1e-7)
    lean = -.25 + 2 ** -20
    at = lambda y, z: (2 - z / 4 + 2 ** -20 * (z - .5), y, z)
    plan = _plan(_cone_and_plate([at(-.4, .5), at(.4, .5), at(.4, 1.75), at(-.4, 1.75)],
                                 Plane(at(0., .5), (0., 1., 0.), _across(lean))))
    contact, = plan.face_contacts
    assert np.allclose(contact.position, (1.875, 0., .5), rtol=0, atol=1e-9)


def test_a_gap_that_rounding_could_explain_is_still_a_gap():
    """R7-7: both ends of this line are 7e-6 m short of the plate's edges."""
    from anygeometry import batch_intersections as bi
    from anygeometry.arrangement_geometry import LinePath
    model = GeometryModel()
    _cone(model, 2., 1., 1.)
    _radial(model, 0., [(.05, .2), (4., .2), (4., .8), (.05, .8)], offset=1e-10)
    seen, original = [], bi._checked_steep_section
    try:
        bi._checked_steep_section = lambda *a, **k: seen.append(a) or original(*a, **k)
        curve, = _shared(_plan(model))
    finally:
        bi._checked_steep_section = original
    first, second, _cut, tolerance, check = seen[0][:5]
    z = sorted(float(curve.evaluate(t)[2]) for t in (0., 1.))
    assert z == pytest.approx([.2, .8], abs=2e-9)
    at = lambda s: (math.sqrt((2 - s) ** 2 - 1e-20), 1e-10, s)
    assert original(first, second, lambda: (LinePath(at(.200005), at(.799995)),), tolerance, check, required=False) is None
    assert original(first, second, lambda: (LinePath(at(.2), at(.8)),), tolerance, check, required=False)


def test_a_junction_on_a_short_slender_cone_is_not_recovered():
    """R7-8"""
    from anygeometry.arrangement_geometry import LinePath, curve_junctions
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.999, .01, 0., math.pi / 2)
    plane = Plane((0., .0001, 0.), (1., 0., 0.), (0., 0., 1.))
    assert not qs.rounded_steep_section(plane, cone, 1e-9)
    chart = qs.charts_support(cone, plane, tolerance=1e-9).curves[0]
    start = np.asarray(chart.evaluate(.5)) + (8e-10, 0., 0.)
    assert curve_junctions(chart, LinePath(tuple(start), tuple(start + (0., .001, .0001))), tolerance=1e-9) == ()


def _leaning(slope, height, lean, turn, low, high, left=-.4, depth=0.):
    """A cone patch and a plate that is nearly parallel to its middle ruling; the section turns round at ``turn``."""
    model = GeometryModel()
    at = lambda a, z: ((2. + slope * z) * math.cos(a), (2. + slope * z) * math.sin(a), z)
    p = model.add_points([at(-.5, 0.), at(.5, 0.), at(.5, height), at(-.5, height), at(0., 0.), at(0., height)])
    model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[4], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[5], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 2. + slope * height, height, -.5, 1.))
    x = lambda z: 2. + slope * turn + (slope + lean) * (z - turn) - depth
    model.add_plate(model.add_points([(x(z), y, z) for y, z in ((left, low), (.4, low), (.4, high), (left, high))]))
    return model


@pytest.mark.parametrize("case, contacts, curves", [
    ((.3, 1., 1.3e-8, .5, 0., .5, 0., -1.28e-11), 0, 1), ((.3, 1., 2.8e-8, 1., .7, 1.3, 0., 0.), 0, 1),
    ((.3, 1., 2.8e-8, 1., 1., 1.5, -.4, 0.), 2, 0), ((-.25, 1., .007, 1., 1., 1.5, -.4, 0.), 1, 0)])
def test_a_turning_point_beside_a_known_curve_or_contact_is_no_contact_of_its_own(case, contacts, curves):
    """Found by comparison: main's answer, to which the turn of the section was added, or which was refused."""
    plan = _plan(_leaning(*case))
    assert len(plan.face_contacts) == contacts and len(_shared(plan)) == curves


@pytest.mark.parametrize("slope, lean, left", [(-.25, 8.47e-9, 0.), (-.7, -7.32e-7, -.4)])
def test_a_section_that_only_touches_an_edge_with_its_turn_is_one_contact(slope, lean, left):
    """Found by comparison: the pieces beside the turn, on the edge by the tolerance, were asked for as a curve."""
    plan = _plan(_leaning(slope, 2., lean, 2., 2., 2.5, left))
    contact, = plan.face_contacts
    assert not _shared(plan) and np.allclose(contact.position, (2. + 2 * slope, 0., 2.), rtol=0, atol=1e-7)


@pytest.mark.parametrize("case", [(-.7, 2., -.08, .5, 0., .5, -.4, -1.28e-11), (-.7, 1., -.08, 1., .7, 1.3, -.4, -1.28e-11)])
def test_nothing_is_published_beyond_an_edge_that_the_section_only_touches(case):
    """Found by comparison: main publishes 0.3 m to 1 m of the section outside the cone (as in R7-1)."""
    plan = _plan(_leaning(*case))
    assert not _shared(plan) and len(plan.face_contacts) == 1


@pytest.mark.parametrize("corners, sides", [
    ([(1., 1e-3, 0.), (3., 1e-3, 0.), (3., 1e-3, 1.), (1., 1e-3, 1.)], 4),
    ([(1., 1e-3, 0.), (3., 1e-3, 0.), (3., 1e-3, 1.), (2., 1e-3, 1.), (2., 1e-3, 2.), (1., 1e-3, 2.)], 4)])
def test_the_outer_sides_of_a_plate_hold_all_of_it(corners, sides):
    """A stretch of the section beyond one of them is beyond the plate; an inner corner has no outer side."""
    from anygeometry import batch_intersections as bi
    model = GeometryModel()
    model.add_plate(model.add_points(corners))
    seen, original = [], bi._outer_sides
    try:
        bi._outer_sides = lambda plate: seen.append(original(plate)) or seen[-1]
        _cone(model, 2., 1., 1.)
        _plan(model)
        found = seen[0]
    finally:
        bi._outer_sides = original
    assert len(found) == sides
    assert all(max(float(side @ corner) for corner in corners) <= level <= max(float(side @ c) for c in corners) + 1e-9
               for side, level in found)
