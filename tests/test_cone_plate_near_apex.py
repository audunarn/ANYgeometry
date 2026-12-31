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


def _refine(*_stretch):
    """Settles no stretch: the chords are refined down to their own bound."""


def _line(chord):
    from anygeometry.arrangement_geometry import LinePath
    return LinePath(chord[0], chord[1])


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


@pytest.mark.parametrize("offset", [1e-15, -1e-13, 1e-11, 1e-9, -1e-8, 1e-7])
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


def test_the_straight_line_bound_holds():
    """``SteepSection.straight`` never accepts a chord that leaves the section by more than the tolerance."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., .4, 1., 0., math.pi / 2)
    accepted = refused = 0
    for exponent in np.linspace(-9., -2., 57):
        offset = 10. ** exponent
        plane = Plane((0., offset, 0.), (1., 0., 0.), (0., 0., 1.))
        section = qs.SteepSection(plane, cone, 1e-9)
        z = np.linspace(0., 1., 401)
        x = np.sqrt((2. - 1.6 * z) ** 2 - offset ** 2)           # the section, station by station
        error = np.abs(x - (x[0] + (x[-1] - x[0]) * z)).max()
        ok = section.straight(*section.ends, 1e-9)
        accepted, refused = accepted + ok, refused + (not ok)
        assert not ok or error <= 1e-9 + 1e-15
        assert ok or error > 1e-13                               # and is no more careful than its worst station
    assert accepted and refused


@pytest.mark.parametrize("offset", [1e-6, 1e-4, .1, -1.2])
def test_the_chords_follow_the_whole_section(offset):
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1., 0., math.pi / 2)
    plane = Plane((0., offset, 0.), (1., 0., 0.), (0., 0., 1.))
    tolerance = 1e-6
    chords = np.array(tuple(qs.SteepSection(plane, cone, 1e-9).chords(tolerance, None, _refine)))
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


@pytest.mark.parametrize("depth", [1e-15, 1.8e-9, 1e-7])
def test_a_crossing_beside_an_edge_is_not_taken_for_the_edge(depth):
    """R1-1, R10-1: both faces lie on the same side of their common edge line and cross beside it, 6e-8 m at 1e-15 m deep."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 2.)
    inward = depth * math.hypot(1., .25)
    x = lambda z: 2. - inward - z / 4
    model.add_plate(model.add_points([(x(-.2), 0., -.2), (x(-.2), 1., -.2), (x(2.2), 1., 2.2), (x(2.2), 0., 2.2)]))
    try:
        assert _shared(_plan(model))
    except GeometryError as error:
        assert REFUSAL in str(error)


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
    assert _steep_trace_seam(cone, seam, point, [ArrangementPath(trace, owners=(1, 2))], 1e-9) is seam


# ---- found by random comparison

def test_a_plate_tangent_along_a_ruling_shares_that_ruling():
    """Rounding puts the plane on either side of the cone; the contact is the same ruling.

    In the other seeds the ordinary route has an answer, right or wrong, or a refusal, and that stays."""
    for seed in (0, 3, 6, 9, 10, 11):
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


def test_chords_ask_whether_to_stop_before_they_work():
    """R2-11"""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1., 0., math.pi / 2)
    asked = []
    section = qs.SteepSection(Plane((0., -1.2, 0.), (1., 0., 0.), (0., 0., 1.)), cone, 1e-9)
    chords = section.chords(1e-6, lambda: asked.append(1) or False, _refine)
    next(iter(chords))
    assert asked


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
    assert len(_shared(_plan(_dipped(2e-14, -.5, 1., -.4, .4)))) == 2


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

    section = qs.SteepSection(Plane((0., 1e-4, 0.), (1., 0., 0.), (0., 0., 1.)), cone, 1e-9)
    chords = section.chords(1e-11, check, _refine)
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


def test_a_section_followed_far_from_the_origin_stays_cheap(monkeypatch):
    """The check follows the section in long steps where no edge is near: 9000 chords took half a minute."""
    count, original = [], qs.SteepSection.straight
    model, far = GeometryModel(), np.array((60., -70., 40.))
    _cone(model, 2., .5, 2., move=lambda p: p + far)
    x = lambda z: 2. - .75 * z - 5e-5
    model.add_plate(model.add_points([tuple(far + p) for p in ((x(.8), .02, .8), (x(.6), .3, .6), (x(1.), .3, 1.))]))

    monkeypatch.setattr(qs.SteepSection, "straight", lambda *args: count.append(1) or original(*args))
    plan = _plan(model)
    assert not _shared(plan) and not plan.face_contacts
    assert 0 < len(count) < 200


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


def test_an_edge_of_the_plate_that_touches_the_section_touches_it_once():
    """R7-2, R7-3: the turn of the section lies on the edge; nothing was found. One contact, or a refusal."""
    lean = -.25 + 1e-8
    at = lambda y, z: (1.6875 + lean * (z - 1.25), y, z)
    with pytest.raises(GeometryError, match=REFUSAL):
        _plan(_cone_and_plate([at(-.4, 1.25), at(.4, 1.25), at(.4, 1.75), at(-.4, 1.75)],
                              Plane((1.6875, 0., 1.25), (0., 1., 0.), _across(lean))))
    lean = -.25 + 2 ** -20
    at = lambda y, z: (2 - z / 4 + 2 ** -20 * (z - .5), y, z)
    plan = _plan(_cone_and_plate([at(-.4, .5), at(.4, .5), at(.4, 1.75), at(-.4, 1.75)],
                                 Plane(at(0., .5), (0., 1., 0.), _across(lean))))
    contact, = plan.face_contacts
    assert np.allclose(contact.position, (1.875, 0., .5), rtol=0, atol=1e-9)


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
    """Found by comparison: the pieces beside the turn, on the edge by the tolerance, are no curve."""
    try:
        plan = _plan(_leaning(slope, 2., lean, 2., 2., 2.5, left))
    except GeometryError as error:
        assert REFUSAL in str(error)
        return
    contact, = plan.face_contacts
    assert not _shared(plan) and np.allclose(contact.position, (2. + 2 * slope, 0., 2.), rtol=0, atol=1e-7)


# ---- the ordinary route goes first, and its answer stays

def _refuse(*_args):
    raise AssertionError("the ordinary route has an answer")


@pytest.mark.parametrize("inside", [0., 1e-13, 1e-10, 1e-9, 2e-9, 3e-9, 1e-8, -1e-13, -1e-10])
@pytest.mark.parametrize("top", [False, True])
def test_a_deck_at_the_end_of_a_cone_keeps_its_circle(monkeypatch, inside, top):
    from anygeometry import batch_intersections as bi
    monkeypatch.setattr(bi, "_steep_curves", _refuse)
    model = GeometryModel()
    _cone(model, 2., 1.5, 1.)
    z = 1. - inside if top else inside
    model.add_plate(model.add_points([(.05, .05, z), (3., .05, z), (3., 3., z), (.05, 3., z)]))
    arc, = _shared(_plan(model))
    assert np.allclose(np.linalg.norm(arc.evaluate(np.linspace(0., 1., 9))[:, :2], axis=1), 1.5 if top else 2., atol=1e-8)
    # all of it, between the two edges of the deck (R9-10)
    along = math.sqrt((1.5 if top else 2.) ** 2 - .05 ** 2)
    ends = sorted(tuple(arc.evaluate(t)) for t in (0., 1.))
    assert np.allclose(ends, [(.05, along, z), (along, .05, z)], rtol=0, atol=2e-8)


def test_the_steep_route_runs_only_where_nothing_was_found(monkeypatch):
    from anygeometry import batch_intersections as bi
    original = bi._steep_curves
    called = []
    monkeypatch.setattr(bi, "_steep_curves", lambda *a: called.append(1) or original(*a))
    for offset, count in ((0., 1), (1e-12, 1), (.3, 0), (1e-3, 0)):
        model = GeometryModel()
        _cone(model, 2., 1.5, 1.)
        _radial(model, .7, ACROSS, offset)
        called.clear()
        assert _shared(_plan(model)) and len(called) == count


@pytest.mark.parametrize("offset", [0., 1e-10, 1e-8, 1e-7, 1e-6, 1e-5])
def test_no_line_runs_through_a_notch(offset):
    """R8-2: 1.2 km from the origin a chart was taken from end to end of the cone, through a 6 cm notch."""
    turn, shift = _rotation(3), np.array((321.123, -704.7, 991.63))
    model = GeometryModel()
    _cone(model, 2., 1., 1., move=lambda p: shift + turn @ p, turn=lambda d: turn @ d)
    _radial(model, .7, [(.05, .1), (4., .1), (4., .31), (.8, .31), (.8, .37), (4., .37), (4., .9), (.05, .9)], offset,
            move=lambda p: shift + turn @ p)
    if offset >= 1e-6:                                           # the ordinary route draws the line through the notch, where
        with pytest.raises(GeometryError, match="unresolved bridge|too small"):       # the plate has no cell beside it
            _plan(model)
        return
    curves = _shared(_plan(model))
    z = [float((turn.T @ (np.asarray(c.evaluate(t)) - shift))[2]) for c in curves for t in (0., 1.)]
    assert sorted(z) == pytest.approx([.1, .31, .37, .9], abs=2e-9)


@pytest.mark.parametrize("fold", [0., 1e-9, .4, math.pi / 2, 2.5])
def test_a_plate_folded_from_the_straight_edge_of_a_cone_is_joined_there(fold):
    """The two faces share that edge; with ``fold`` 0 they are tangent, where main fails with a division by zero."""
    model = GeometryModel()
    _cone(model, 2., 1.4, 1.5)
    out = np.array((-math.cos(fold), math.sin(fold), 0.))
    low, high = model.faces[1].loop[1], np.array(((0., 2., 0.), (0., 1.4, 1.5)))
    a, b = model.edges[low.edge].start, model.edges[low.edge].end
    assert np.allclose(model.vertices[a].position, high[0], atol=1e-12)
    q = model.add_points([tuple(point + out) for point in high])
    lead = (high[1] - high[0]) / np.linalg.norm(high[1] - high[0])
    model.add_face_from_loop([OrientedEdge(low.edge, True), OrientedEdge(model.add_line(b, q[1]), True),
                              OrientedEdge(model.add_line(q[1], q[0]), True), OrientedEdge(model.add_line(q[0], a), True)],
                             surface=Plane(tuple(high[0]), tuple(out), tuple(lead)))
    plan = _plan(model)
    assert not _shared(plan) and not plan.face_contacts
    apply_intersections(model, plan, policy=IntersectionBatchPolicy())
    assert len(model.faces) == 2


@pytest.mark.parametrize("far", [1e3, 1e5, 4e6])
@pytest.mark.parametrize("corners", [[(2.1, 0.), (3., 0.), (3., 1.), (2.1, 1.)], [(.1, 0.), (1.2, 0.), (1.2, 1.), (.1, 1.)]])
def test_a_plate_that_is_clear_of_the_wall_is_never_refused(far, corners):
    """Also where the coordinates are too coarse to certify a crossing."""
    model = GeometryModel()
    shift = np.array((far, -far / 3, far / 7))
    _cone(model, 2., 1.5, 1., move=lambda p: shift + p)
    _radial(model, .7, corners, move=lambda p: shift + p)
    plan = _plan(model)
    assert not _shared(plan) and not plan.face_contacts


def _turned(angle):
    c, s = math.cos(angle), math.sin(angle)
    return lambda p: (p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2])


def test_a_chart_is_compared_with_the_section_in_metres():
    """R8-5: gaps of 4e-9 m passed. ``_same_stretches`` allows less than the tolerance of the pair, at an end and in between."""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., 0., math.pi / 2)
    plane = Plane((0., .01, 0.), (1., 0., 0.), (0., 0., 1.))
    section = qs.SteepSection(plane, cone, 1e-9)
    chart, = qs.charts_support(cone, plane, tolerance=1e-9).curves
    size = np.linalg.norm(np.subtract(chart.evaluate(1.), chart.evaluate(0.)))
    parts = [chord for chord in map(_line, section.chords(2.5e-10, None, _refine)) if chord.start[0] > 0]
    from anygeometry.batch_intersections import _same_stretches
    same = lambda charts, chords: _same_stretches(section, charts, chords, 1e-9)
    assert same([chart], parts)
    at = lambda metres: metres / size
    for gap, held in ((5e-10, True), (1.5e-9, False), (4e-9, False)):
        assert same([chart.subcurve(at(gap), 1.)], parts) == held
        assert same([chart.subcurve(0., .5), chart.subcurve(.5 + at(gap), 1.)], parts) == held
    assert not same([chart], parts[:len(parts) // 2])      # a chart across what a face does not hold
    assert not same([chart], parts[:3] + parts[4:])
    assert not same([], parts) and not same([chart, chart], parts)


@pytest.mark.parametrize("top, depth, side, angle", [
    (1.5, 8e-4, .006, .6), (1.5, 8e-4, .006, .8), (2.4, 1.4e-4, .03, .9), (.5, 2.6e-5, .01, .6), (1.9, 4.1e-3, .001, .7)])
def test_a_corner_through_a_parabola_is_cut_from_edge_to_edge(top, depth, side, angle):
    """Angles do not resolve this section to the tolerance, its ends in metres do: the chart was refused."""
    slope, turn = (top - 2.) / 2., _turned(angle)
    x = lambda z: 2. + slope * z - depth
    y = math.sqrt(depth * (2 * (2. + slope) - depth))
    model = GeometryModel()
    _cone(model, 2., top, 2.)
    model.add_plate(model.add_points([turn((x(z), y + rise, z)) for z, rise in (
        (1., -side), (.85, .2 - side), (1.15, .2 - side))]))
    curve, = _shared(_plan(model))
    length = np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.)))
    height = 2 * side * .15 / .2                             # of the corner where the section passes it, which is nearly straight
    assert length == pytest.approx(height * math.hypot(1., slope), rel=.2)


# ---- review round 9

@pytest.mark.parametrize("low, held", [(-.4, True), (1e-8, False)])
def test_a_plate_a_last_digit_deeper_than_tangent(low, held):
    """R9-1: its two arms are 7.9e-8 m from the ruling. A plate that ends between them holds one arm and no ruling."""
    at = lambda y, z: (2. - z / 4 - 2. ** -49, y, z)
    model = _cone_and_plate([at(low, -.2), at(.4, -.2), at(.4, 2.2), at(low, 2.2)])
    if held:
        curve, = _shared(_plan(model))
        assert np.allclose(sorted(curve.evaluate(t)[2] for t in (0., 1.)), (0., 2.), atol=1e-9)
    else:
        with pytest.raises(GeometryError, match=REFUSAL):
            _plan(model)


@pytest.mark.parametrize("beyond", [2e-10, 4e-10])
def test_a_corner_of_the_patch_crossed_in_a_tiny_angle_is_not_dropped(beyond):
    """R9-2: 6e-7 m of the section lie on the patch, but only 2e-10 rad, which the search by angle drops."""
    model, sweep = GeometryModel(), .5 + math.asin(.0025 / 2) + beyond
    _cone(model, 2., 1.5, 1., start=-.5, sweep=sweep)
    model.add_plate(model.add_points([(.05, .0025, -.5), (4., .0025, -.5), (4., .0025, 1.5), (.05, .0025, 1.5)]))
    try:
        curve, = _shared(_plan(model))
    except GeometryError as error:
        assert REFUSAL in str(error)
    else:                                                    # all of it, from the rim to the edge of the patch (R10-10)
        angle = sweep - .5
        height = 4 - 2 * .0025 / math.sin(angle)
        rim, edge = (math.sqrt(4 - .0025 ** 2), .0025, 0.), (.0025 / math.tan(angle), .0025, height)
        assert np.allclose(sorted((tuple(curve.evaluate(t)) for t in (0., 1.)), key=lambda p: p[2]), (rim, edge),
                           rtol=0, atol=2e-9)


def _cone_and_radial(angle):
    model, u = GeometryModel(), (math.cos(angle), math.sin(angle))
    _cone(model, 2., 1.5, 1.)
    model.add_plate(model.add_points([(r * u[0], r * u[1], z) for r, z in ((.05, -.5), (4., -.5), (4., 1.5), (.05, 1.5))]))
    return model


def test_without_a_list_for_contacts_the_ordinary_answer_stands(monkeypatch):
    """R9-5: the ordinary route finds a contact, but nobody asked for it: then its empty curves are the answer."""
    from anygeometry import batch_intersections as bi
    asked = []
    original = bi._pair_paths_exact
    model = GeometryModel()                                  # the plate cuts 5e-10 m beside the tip: a contact (R10-11)
    at = lambda a: (math.cos(a), math.sin(a), 1.)
    tip, start, end, middle = model.add_points([(0., 0., 0.), at(0.), at(math.pi / 2), at(math.pi / 4)])
    model.add_face_from_loop([OrientedEdge(model.add_line(tip, start), True), OrientedEdge(
        model.add_arc(start, middle, end), True), OrientedEdge(model.add_line(end, tip), True)],
        surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 1., 1., 0., math.pi / 2))
    model.add_plate(model.add_points([(x, 5e-10, z) for x, z in ((-.05, -.2), (2., -.2), (2., 1.2), (-.05, 1.2))]))
    faces = [bi.MaterialDomain.from_model(model, face) for face in model.faces]
    held = []
    ordinary = original(*faces, model, 1e-9, lambda: None, point_contacts=held)
    assert held
    monkeypatch.setattr(bi, "_steep_curves", lambda *args: asked.append(1) or ())
    without = original(*faces, model, 1e-9, lambda: None, point_contacts=None)
    assert not asked and len(ordinary) == len(without)


def test_segments_that_cross_are_never_clear():
    """R9-6: nearly parallel segments of 80 m through one point; the computed crossing was 3.6e-9 m off."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.batch_intersections import _clear_of
    u = np.array((41.672420501708984, 16.344518661499023, 69.94822406768799))
    v = np.array((35.731032371520996, 14.041890144348145, 59.865431785583496))
    assert not _clear_of(LinePath(tuple(-u / 4), tuple(3 * u / 4)), LinePath(tuple(-3 * v / 4), tuple(v / 4)), 3e-9)
    rng = np.random.default_rng(6)
    for _ in range(400):
        u = rng.uniform(-90, 90, 3)
        v = u * rng.uniform(.5, 2) + rng.normal(size=3) * 10 ** rng.uniform(-9, 1)
        s, t = rng.uniform(.05, .95, 2)
        assert not _clear_of(LinePath(tuple(-s * u), tuple((1 - s) * u)), LinePath(tuple(-t * v), tuple((1 - t) * v)), 3e-9)


@pytest.mark.parametrize("off", [0., 1e-16, -1e-16])
def test_a_plate_tangent_to_a_pointed_cone_has_its_ruling(off):
    """R9-8: the plane holds the tip, exactly, and one double ruling, which counted as no crossing."""
    side = math.sqrt(.5)
    plane = Plane((off, 0., 0.), (0., 1., 0.), (side, 0., side))
    section = qs.SteepSection(plane, Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 1., 1., -.5, 1.), 1e-9)
    line, = section.lines()
    assert np.allclose(sorted(line), [(0., 0., 0.), (1., 0., 1.)], atol=1e-9)


def test_a_line_of_no_pair_of_faces_keeps_the_ordinary_seam():
    """R9-9: a line on the wall that is no ruling, given to the arrangement directly, is cut as before."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
    model = GeometryModel()
    _cone(model, 2., 1.5, 1.)
    at = lambda a, z: ((2. - z / 2) * math.cos(a), (2. - z / 2) * math.sin(a), z)
    result = arrange_material(MaterialDomain.from_model(model, 1), [ArrangementPath(LinePath(at(.7, .25), at(.70001, .75)))],
                              tolerance=1e-9, area_tolerance=1e-12)
    assert len(result.cells) == 4


# ---- review round 10

@pytest.mark.parametrize("low", [5e-8, 3e-8, -3e-8, -.05])
@pytest.mark.parametrize("deeper", [0., 2. ** -50])
def test_an_edge_between_a_tangent_ruling_and_an_arm(low, deeper):
    """R10-1: the arm lies 5.6e-8 m from the ruling at z = 1 and the chord of its ends does not show it. No silence."""
    at = lambda y, z: (2. - z / 4 - deeper * z - (0. if deeper else 2. ** -50), y, z)
    model = _cone_and_plate([at(low, .95), at(.1, .95), at(.1, 1.05), at(low, 1.05)])
    try:
        curve, = _shared(_plan(model))
    except GeometryError as error:
        assert low > -.05 and REFUSAL in str(error)
    else:
        assert np.allclose(sorted(curve.evaluate(t)[2] for t in (0., 1.)), (.95, 1.05), rtol=0, atol=1e-9)


@pytest.mark.parametrize("shift", [5e-9, 1e-7])
def test_a_corner_that_a_nearly_parabolic_section_crosses(shift):
    """R10-3: 5.8e-9 m of a section 150 m long on a cone of 45 degrees; its share of the ellipse is below any angle."""
    model = GeometryModel()
    _cone(model, 1., 1.01, .01, start=.55 + shift, sweep=.25)
    at = lambda y, z: (math.cos(.8) - 1.006 * z, y, z)
    model.add_plate(model.add_points([at(-3., -1.), at(3., -1.), at(3., 1.), at(-3., 1.)]))
    try:
        curve, = _shared(_plan(model))
    except GeometryError as error:                           # of this route, or of the check of the material areas
        assert REFUSAL in str(error) or str(error).startswith("intersection material arrangement")
    else:
        size = math.dist(curve.evaluate(0.), curve.evaluate(1.))
        assert size == pytest.approx(1.164 * shift, rel=.02)


def test_a_chart_without_a_half_along_an_edge_is_not_complete(monkeypatch):
    """R10-4: the edge of the plate leaves the section at both ends of the missing half, and holds it in between."""
    from types import SimpleNamespace
    from anygeometry.batch_intersections import _steep_curves
    from anygeometry.material_arrangement import MaterialDomain, _clip
    model = GeometryModel()
    _cone(model, 2., 1., 1.)
    y = .0004
    f = lambda z: math.sqrt((2. - z) ** 2 - y * y)
    x = lambda z: f(0.) + 2 * z * (f(.5) - f(0.)) + 1e-10
    model.add_plate(model.add_points([(.1, y, 0.), (x(0.), y, 0.), (x(1.), y, 1.), (.1, y, 1.)]))
    faces = [MaterialDomain.from_model(model, face) for face in model.faces]
    clip = lambda domain, curve: _clip(domain, curve, 1e-9, lambda: None)
    whole = _steep_curves(*faces, clip, [], 1e-9, lambda: None)
    assert sum(abs(curve.evaluate(1.)[2] - curve.evaluate(0.)[2]) for curve in whole) == pytest.approx(1., abs=1e-6)
    chart, = qs.charts_support(faces[0].support, faces[1].support, tolerance=1e-9).curves
    low, high = 0., 1.
    up = chart.evaluate(1.)[2] > chart.evaluate(0.)[2]
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if (chart.evaluate(middle)[2] < .5) == up else (low, middle)
    half = chart.subcurve(low, 1.) if up else chart.subcurve(0., low)
    monkeypatch.setattr(qs, "charts_support", lambda *args, **kwargs: SimpleNamespace(curves=(half,)))
    with pytest.raises(GeometryError, match=REFUSAL):
        _steep_curves(*faces, clip, [], 1e-9, lambda: None)


@pytest.mark.parametrize("owners", [(), (1, 2)])
def test_only_a_plan_draws_the_seam_along_a_trace(owners):
    """R10-5: a line on the wall that is no ruling, given to the arrangement directly, is cut as before."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
    model = GeometryModel()
    _cone(model, 2., 1.5, 1.)
    at = lambda a, z: ((2. - z / 2) * math.cos(a), (2. - z / 2) * math.sin(a), z)
    trace = ArrangementPath(LinePath(at(.7, .25), at(.70001, .75)), owners=owners)
    options = dict(tolerance=1e-9, area_tolerance=1e-12)
    domain = MaterialDomain.from_model(model, 1)
    assert len(arrange_material(domain, [trace], **options).cells) == 4
    if owners:
        assert len(arrange_material(domain, [trace], **options, trace_seams=True).cells) == 2


@pytest.mark.parametrize("field, value", [("height", 0.), ("height", math.nan), ("radius_start", math.inf)])
def test_damaged_numbers_of_a_cone_are_refused_with_a_type(field, value):
    """R10-9"""
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., 0., math.pi / 2)
    object.__setattr__(cone, field, value)
    with pytest.raises(GeometryError, match=REFUSAL):
        qs.steep_section(Plane((0., 0., 0.), (1., 0., 0.), (0., 0., 1.)), cone, 1e-9)


@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("below, move", [(0., 0.), (9e-10, 0.), (0., 700.), (1e-10, 700.), (2e-9, 0.)])
def test_a_deck_on_the_end_of_a_cone_meets_its_rim(below, move, beside):
    """A deck on the rim, or below it by less than the tolerance, was missed where rounding put it below. One beside
    the cone in the same plane is clear of it."""
    model, turn = GeometryModel(), _rotation(4) if move else np.eye(3)
    place = lambda p: turn @ np.asarray(p) + move * np.array((.6, -.64, .48))
    _cone(model, 2., 1.5, 1., move=place, turn=lambda d: turn @ d)
    low = 3. if beside else .05
    model.add_plate(model.add_points([tuple(place((x, y, -below))) for x, y in ((low, .05), (5., .05), (5., 5.), (low, 5.))]))
    curves = _shared(_plan(model))
    if beside or below > 1e-9:
        assert not curves
    else:
        length = sum(float(np.linalg.norm(np.diff(curve.evaluate(np.linspace(0., 1., 400)), axis=0), axis=1).sum())
                     for curve in curves)
        assert length == pytest.approx(2. * (math.pi / 2 - 2 * math.asin(.05 / 2.)), rel=1e-5)


def _leaning_plate(model, foot, along, low, high, edge):
    """A plate through ``foot`` that starts ``edge`` beside it in y and leans in the direction ``along`` in y = 0."""
    foot, along, y = np.asarray(foot), np.asarray(along), np.array((0., 1., 0.))
    return model.add_plate(model.add_points([tuple(foot + s * along + t * y)
                                             for s, t in ((low, edge), (low, 3.), (high, 3.), (high, edge))]))


@pytest.mark.parametrize("part", [-1e4, .001, .3, .95, 1.1])
@pytest.mark.parametrize("gap", [7e-10, 0., -2e-10])
def test_a_plate_that_ends_beside_the_touching_point_of_a_rim_is_not_silent(gap, part):
    """The rim is within 1e-9 m of the leaning plate for up to 9e-5 m beside its nearest point; the plate starts there."""
    lean = .2
    beside = part * math.sqrt(4. * (1e-9 / math.cos(lean) - gap))
    if gap <= 0 and beside < 1.2 * math.sqrt(-4. * gap):
        return                                               # there it is cut, by more than a point
    model = GeometryModel()
    _cone(model, 2., 1.5, 1., start=-math.pi / 4)
    _leaning_plate(model, (2. + gap, 0., 0.), (math.sin(lean), 0., math.cos(lean)), -1., .6, beside)
    if 0 < part < 1:
        with pytest.raises(GeometryError, match=REFUSAL):
            _plan(model)
        return
    plan = _plan(model)
    assert not _shared(plan)
    assert len(plan.face_contacts) == (part < 0)


@pytest.mark.parametrize("part", [.001, .3, .8, 1.3, 100.])
@pytest.mark.parametrize("low, high", [(-1., 2.), (.3, .6)])
def test_a_tangent_plate_that_ends_beside_the_ruling_is_refused(low, high, part):
    """Its edge is within 1e-9 m of the wall up to 6e-5 m beside the ruling along which its plane is tangent."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 1., start=-math.pi / 4)
    limit = math.sqrt(2. * 1.75 * 1e-9 * math.sqrt(1.25))
    _leaning_plate(model, (2., 0., 0.), (-.5, 0., 1.), low, high, part * limit)
    if part < 1:
        with pytest.raises(GeometryError, match=REFUSAL):
            _plan(model)
    else:
        plan = _plan(model)
        assert not _shared(plan) and not plan.contacts and not plan.face_contacts


# ---- review round 11

def test_an_arm_that_the_edge_of_the_cone_separates_from_the_ruling():
    """R11-2: the straight edge of the patch runs 6.6e-8 m beside the ruling, just outside of the arm."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 1., start=-.5, sweep=.5 + 3.29e-8)
    at = lambda y, z: (2. - .5 * z - 2. ** -50, y, z)
    model.add_plate(model.add_points([at(1.2e-7, -.1), at(.5, -.1), at(.5, 1.1), at(-1.2e-7, 1.1)]))
    with pytest.raises(GeometryError, match=REFUSAL):
        _plan(model)


@pytest.mark.parametrize("part, near", [(1., True), (1.1, False), (2., False)])
def test_a_tangent_plate_with_a_slanted_edge(part, near):
    """R11-3: the edge is .98e-9 m from the cone (times ``part`` squared) in one point, and further at both ends."""
    model = GeometryModel()
    _cone(model, 2., .1, 1., start=-math.pi / 4)
    radius = lambda z: 2. - 1.9 * z
    slant = part * math.sqrt(.98e-9 * math.hypot(1., 1.9) / .84)
    model.add_plate(model.add_points([(radius(z), slant * (radius(z) + .42) + y, z)
                                      for z, y in ((.05, 0.), (.05, .4), (.95, .4), (.95, 0.))]))
    if near:
        with pytest.raises(GeometryError, match=REFUSAL):
            _plan(model)
    else:
        plan = _plan(model)
        assert not _shared(plan) and not plan.face_contacts


def test_two_touches_beside_a_notch_are_not_one():
    """R11-4: the notch takes away the nearest point of the rim and leaves a touch on either side of it."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 1., start=-math.pi / 4)
    model.add_plate(model.add_points([(2. + 7e-10 + s * math.sin(.2), y, s * math.cos(.2)) for s, y in (
        (-1., -.3), (.6, -.3), (.6, .3), (-1., .3), (-1., .2), (6e-5, 0.), (-1., -.2))]))
    with pytest.raises(GeometryError, match=REFUSAL):
        _plan(model)


@pytest.mark.parametrize("away", [2e-9, 5e-9])
def test_a_nearly_level_plate_that_is_clear_of_the_patch(away):
    """R11-6: only the missing part of the rim would come within the tolerance."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 1.)
    model.add_plate(model.add_points([(x, y, -away - 1.4e-9 * x) for x, y in ((-3., -.2), (3., -.2), (3., 3.), (-3., 3.))]))
    plan = _plan(model)
    assert not _shared(plan) and not plan.face_contacts


def test_random_plates_are_silent_only_where_they_are_apart():
    """Plates that nearly touch a cone: where the plan holds nothing, sampled points of the plate are off the patch."""
    rng = np.random.default_rng(11)
    seen = {True: 0, False: 0}
    for _ in range(60):
        r0, r1, height = rng.uniform(.5, 3.), rng.uniform(.3, 3.), rng.uniform(.5, 2.)
        slope = (r1 - r0) / height
        if abs(slope) < .05:
            continue
        model = GeometryModel()
        _cone(model, r0, r1, height, start=-.8, sweep=1.6)
        lean, scale = math.hypot(1., slope), math.sqrt(2e-9 * r0)
        deep, z0, z1 = rng.choice((0., 1e-15, 1e-10, -5e-10, -2e-9)), .1 * height, .8 * height
        out, along = np.array((1., 0., -slope)) / lean, np.array((slope, 0., 1.))
        low, high = rng.uniform(-2., 2., 2) * scale
        side = rng.choice((-1., 1.))
        corner = lambda z, y: tuple(np.array((r0, 0., 0.)) + z * along - deep * out + y * np.array((0., 1., 0.)))
        model.add_plate(model.add_points([corner(z0, low), corner(z0, low + side * .3), corner(z1, high + side * .3),
                                          corner(z1, high)]))
        z, t = np.meshgrid(np.linspace(z0, z1, 400), np.linspace(0., 4 * scale, 400))
        edge = low + (high - low) * (z - z0) / (z1 - z0)
        points = np.array((r0, 0., 0.))[:, None, None] + z * along[:, None, None] - deep * out[:, None, None]
        points[1] += edge + side * t
        gap = np.abs(np.hypot(points[0], points[1]) - (r0 + slope * points[2])).min() / lean
        try:
            plan = _plan(model)
            silent = not _shared(plan) and not plan.face_contacts
        except GeometryError:
            silent = False
        assert not (silent and gap < .99e-9), (gap, deep, low, high)
        assert silent or gap < 1.05e-9, (gap, deep, low, high)
        seen[silent] += 1
    assert min(seen.values()) > 5


def test_the_distance_to_a_finite_face_is_one_distance():
    """R10-2: against the distance in 30 digits, for points beside the wall, its edges and its corners."""
    from mpmath import mp, mpf
    from anygeometry.material_arrangement import MaterialDomain, on_face
    model = GeometryModel()
    _cone(model, 2., 1.5, 1.)
    face, rng, seen = MaterialDomain.from_model(model, 1), np.random.default_rng(2), [0, 0]
    lean = math.hypot(1., .5)
    with mp.workdps(30):
        for _ in range(400):
            out, beyond, z = rng.uniform(-1.5e-9, 1.5e-9), rng.uniform(-1.5e-9, 1.5e-9), rng.uniform(.1, .9)
            r = 2. - z / 2
            point = (r + out / lean, beyond, z + out * .5 / lean)
            # beyond the straight edge y = 0, x = 2 - z/2 the edge is nearest, else the wall
            x, y, h = map(mpf, point)
            wall = abs(mp.sqrt(x * x + y * y) - 2 + h / 2) / mp.sqrt(mpf(5) / 4)
            if y < 0:
                along = ((h) - (x - 2) / 2) / mpf('1.25')
                wall = mp.sqrt((x - 2 + along / 2) ** 2 + y * y + (h - along) ** 2)
            if abs(wall - mpf('1e-9')) < mpf('1e-14'):
                continue
            assert on_face(face, point, 1e-9) == (wall < mpf('1e-9'))
            seen[wall < mpf('1e-9')] += 1
    assert min(seen) > 50


@pytest.mark.parametrize("lower, upper, height, angle, z, off", [
    (5.3, 4.77, 11.8, 1.3, (.27, .41, .63, .65), 1e-11), (7.6, 5.7, 47.8, .9, (.18, .21, .75, .92), 1e-11)])
def test_a_notched_radial_plate_beside_the_axis_keeps_both_lines(lower, upper, height, angle, z, off):
    """The proof halves a narrow cell along the ruling at the edge of a notch; halved in angle it never came to an end."""
    model, c, s = GeometryModel(), math.cos(angle), math.sin(angle)
    _cone(model, lower, upper, height, 0., 2.8)
    inner, outer = min(lower, upper), 2 * max(lower, upper)
    edge = [(.2 * inner, z[0]), (outer, z[0]), (outer, z[1]), (.5 * inner, z[1]), (.5 * inner, z[2]), (outer, z[2]), (outer, z[3]),
            (.2 * inner, z[3])]
    model.add_plate(model.add_points([(r * c - off * s, r * s + off * c, height * part) for r, part in edge]))
    assert sum(math.dist(line.start, line.end) for line in _shared(_plan(model))) == pytest.approx(
        (z[1] - z[0] + z[3] - z[2]) * math.hypot(height, lower - upper), rel=1e-6)


@pytest.mark.parametrize("off, gap", [(1e-3, 1e-6), (1e-5, 1e-7), (1e-6, 1e-8), (1e-9, 1e-8)])
@pytest.mark.parametrize("side", [1, -1])
def test_a_plate_that_stops_just_short_of_the_wall_gets_no_line_and_no_refusal(off, gap, side):
    model, radius = GeometryModel(), lambda z: 2.2 - .4 * z
    _cone(model, 2.2, 1.4, 2., -.7, 1.5)
    model.add_plate(model.add_points([(math.sqrt(radius(z) ** 2 - off * off) + side * gap, off, z) for z in (.2, 1.8)]
                                     + [(4.4 if side > 0 else .2, off, z) for z in (1.8, .2)]))
    plan = _plan(model)
    assert not _shared(plan) and not plan.face_contacts


@pytest.mark.parametrize("seed", range(4))
def test_the_strip_near_the_plane_stays_within_its_bound(seed):
    """``SteepSection.strip`` against points of the cone within the tolerance of the plane, in cells of all sizes."""
    from anygeometry.quadric_supports import SteepSection
    rng, met = np.random.default_rng(seed), 0
    for _ in range(300):
        lower, height = rng.uniform(.3, 4.), rng.uniform(.3, 5.)
        cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), lower, lower * rng.choice([.2, .8, 1.3]), height, -.7, 1.5)
        off, tilt = 10. ** rng.uniform(-9, -.5) * lower, 10. ** rng.uniform(-9, -.3) * rng.choice([1, -1])
        plane = Plane((0., off, 0.), (0., math.cos(tilt), math.sin(tilt)), (1., 0., 0.))
        section, wide = SteepSection(plane, cone, 1e-9), 10. ** rng.uniform(-6, 0)
        s0, s1 = map(float, section.ends)
        cut = np.sort(rng.uniform(0, 1, 2)) * (10. ** rng.uniform(-4, 0))
        s0, s1 = s0 + cut[0] * (s1 - s0), s0 + cut[1] * (s1 - s0)
        middle = section.phi + (1 if s0 > 0 else -1) * section._tau((s0 + s1) / 2)
        begin = middle - rng.uniform(0, 1) * wide
        strip = section.strip(begin, begin + wide, s0, s1)
        if strip is None:
            continue
        p, u, normal = np.asarray(strip[0]), np.subtract(strip[1], strip[0]), np.asarray(plane.normal)
        for s in np.linspace(s0, s1, 23):
            for side in (1, -1):
                angle = section.phi + side * section._tau(s)
                angle += 2 * math.pi * round((begin + wide / 2 - angle) / (2 * math.pi))
                slope = abs(float(section.slope) * s * math.sqrt(float(section.a2)) / float(section.slope)
                            * math.sin(angle - section.phi))
                for part in (-.99, -.5, 0., .5, .99):
                    turn = angle + part * 1e-9 / slope if slope else angle
                    point = np.asarray(section._on_cone(turn, s))
                    if not begin <= turn <= begin + wide or abs((point - plane.origin) @ normal) > 1e-9:
                        continue
                    met += 1
                    foot = p + u * min(max(float((point - p) @ u) / float(u @ u), 0.), 1.)
                    assert np.linalg.norm(point - foot) <= strip[3] + 1e-13
    assert met > 1000


def test_the_strip_of_a_cone_that_is_nearly_a_cylinder():
    """R12-5: its stations from the apex are 2e8 m, and their rounding took the strip off the point it was made for."""
    from anygeometry.quadric_supports import SteepSection
    cone, radius = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 2. + 1e-8, 1., .1, 1.), 2. + 5e-9
    point = np.array((radius * math.cos(.4), radius * math.sin(.4), .5))
    plane = Plane(tuple(point), tuple(np.cross((0., 1., 0.), (-.8, 0., .6))), (0., 1., 0.))
    section = SteepSection(plane, cone, 1e-9)
    start, end, _, bound = section.strip(.3999, .4001, *(section.first.exact_station(z) for z in (.5 - 1e-6, .5 + 1e-6)))
    chord = np.subtract(end, start)
    part = min(max(float((point - start) @ chord) / float(chord @ chord), 0.), 1.)
    assert np.linalg.norm(point - start - part * chord) <= bound <= 1e-8


@pytest.mark.parametrize("below, deck, refusal", [(.6e-9, .7e-9, "nominal loop error exceeds the membership band"), (.1, -.001, None)])
def test_a_rim_that_was_drawn_beyond_the_end_of_its_cone_is_not_forgotten(below, deck, refusal):
    """R12-1: the proof looked at the nominal cone alone, and a deck at the drawn rim got no message.

    A rim .1 m past the end is the end of the face: the deck 1 mm inside it is joined, as on a cone stored from that rim
    (owner, decision 326; it was refused before).
    """
    model, at = GeometryModel(), lambda a, z: ((2. - z / 2) * math.cos(a), (2. - z / 2) * math.sin(a), z)
    p = model.add_points([at(0., -below), at(1., -below), at(1., 1.), at(0., 1.), at(.5, -below), at(.5, 1.)])
    model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[4], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[5], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., 0., 1.))
    model.add_plate(model.add_points([(x, y, -below - deck) for x, y in ((-1., -1.), (3., -1.), (3., 3.), (-1., 3.))]))
    if refusal is None:
        arc, = _shared(_plan(model))
        points = arc.evaluate(np.linspace(0., 1., 33))
        assert np.allclose(points[:, 2], -.099, rtol=0., atol=1e-9)
        assert np.allclose(np.hypot(points[:, 0], points[:, 1]), 2.0495, rtol=0., atol=1e-9)       # 2 - z / 2
        ends = sorted((points[0], points[-1]), key=lambda point: point[1])
        assert np.allclose(ends, ((2.0495, 0., -.099), (2.0495 * math.cos(1.), 2.0495 * math.sin(1.), -.099)), rtol=0., atol=1e-9)
        assert np.allclose(ends[1][:2], (1.10735, 1.724595), rtol=0., atol=1e-6)
        assert min(math.dist(point, at(.5, -.099)) for point in points) <= 1e-9                    # the short way round
        return
    with pytest.raises(GeometryError, match=refusal):
        _plan(model)


@pytest.mark.parametrize("above", [1e-5, 1.4e-5, 2.5e-5])
def test_a_slanted_edge_that_dips_below_the_cone_between_its_samples_is_not_forgotten(above):
    """R13: the lowest point of the elliptic edge, 2e-5 m below the nominal cone, was between the points looked at."""
    from anygeometry.exact_curves import EllipticArc
    model, lowest = GeometryModel(), -4 / 3
    edge = EllipticArc((8 / 15, 0., -4 / 15), (32 / 15, 0., -16 / 15), (0., 8 / math.sqrt(15), 0.), -.24, 1.)
    first, last = edge.evaluate(0.), edge.evaluate(1.)
    begin, end = (math.atan2(point[1], point[0]) for point in (first, last))
    p = model.add_points([first, last, *((2 * math.cos(a), 2 * math.sin(a), 0.) for a in (end, begin, (begin + end) / 2))])
    low = lowest + 2e-5
    model.add_face_from_loop([
        OrientedEdge(model.add_curve(p[0], p[1], edge), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[4], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=Cone((0., 0., low), (0., 0., 1.), (1., 0., 0.), 2. - low / 2, 2., -low, begin, end - begin))
    top = lowest + above                                     # the plate y = 0 meets the wall over 6e-6 m, or down to the edge
    model.add_plate(model.add_points([(x, 1e-16, z) for x, z in ((2.5, top - 6e-6), (2.8, top - 6e-6), (2.8, top), (2.5, top))]))
    line, = _shared(_plan(model))
    assert math.dist(line.evaluate(0.), line.evaluate(1.)) == pytest.approx(min(above, 6e-6) * math.hypot(1., .5), abs=2e-9)


@pytest.mark.parametrize("angle", [-.2, .1, .5])
def test_a_radial_plate_across_a_slanted_edge_of_the_cone_is_found(angle):
    """The gap to a curved edge was judged by boxes, and right lines that end on a slanted ellipse were refused."""
    from anygeometry.exact_curves import EllipticArc
    model = GeometryModel()
    edge = EllipticArc((8 / 15, 0., -4 / 15), (32 / 15, 0., -16 / 15), (0., 8 / math.sqrt(15), 0.), -.6, 1.4)
    first, last = edge.evaluate(0.), edge.evaluate(1.)
    begin, end = (math.atan2(point[1], point[0]) for point in (first, last))
    p = model.add_points([first, last, *((2 * math.cos(a), 2 * math.sin(a), 0.) for a in (end, begin, (begin + end) / 2))])
    model.add_face_from_loop([
        OrientedEdge(model.add_curve(p[0], p[1], edge), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[4], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=Cone((0., 0., -4 / 3), (0., 0., 1.), (1., 0., 0.), 2. + 2 / 3, 2., 4 / 3, begin, end - begin))
    _radial(model, angle, [(1.5, -1.5), (3., -1.5), (3., -.5), (1.5, -.5)])
    line, = _shared(_plan(model))
    lowest = -4 * math.cos(angle) / (4 - math.cos(angle))    # where the ruling leaves through the edge, on z = -x/2
    assert math.dist(line.evaluate(0.), line.evaluate(1.)) == pytest.approx((-.5 - lowest) * math.hypot(1., .5), abs=2e-9)


def test_the_point_of_a_thin_ellipse_nearest_to_another():
    """Both sides of a hairpin lie between two samples of it, and the nearer one was not seen."""
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.material_arrangement import _nearest_on
    rng = np.random.default_rng(1)
    for _ in range(200):
        curve = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 10 ** rng.uniform(-4, -.3), 0.), rng.uniform(0, 6), rng.uniform(1, 6.28))
        point = np.asarray(curve.evaluate(rng.uniform())) + rng.normal(size=3) * 10 ** rng.uniform(-9, -1)
        sampled = np.linalg.norm(np.asarray(curve.evaluate(np.linspace(0., 1., 5001))) - point, axis=1).min()
        assert np.linalg.norm(_nearest_on(curve, point) - point) <= sampled + 1e-14


# ---- review round 16: distances to curved edges are proved, not sampled

def _folded(overshoot, scale=1.):
    """A cubic Bezier curve with a cusp at the middle, or with a loop so tight that 65 samples do not show it."""
    from anygeometry.arrangement_geometry import BezierPath
    return BezierPath(tuple(tuple(scale * value for value in point) for point in (
        (0., 0., 0.), (1. + overshoot, 1., 0.), (-overshoot, 1., 0.), (1., 0., 0.))))


def _sampled(curve, point):
    """The distance to a curve by samples, the ones beside the fold and the nearest again finer."""
    stations = np.concatenate([np.linspace(0., 1., 4001), .5 + np.linspace(-2e-3, 2e-3, 4001)])
    for width in (5e-4, 1e-5, 2e-7, 4e-9):
        away = np.linalg.norm(np.asarray(curve.evaluate(stations)) - point, axis=1)
        stations = np.clip(np.concatenate([np.linspace(t - width, t + width, 201) for t in stations[np.argsort(away)[:3]]]), 0., 1.)
    return float(np.linalg.norm(np.asarray(curve.evaluate(stations)) - point, axis=1).min())


@pytest.mark.parametrize("overshoot", [0., 1e-9, 1e-7, 1e-5])
def test_the_nearest_point_of_a_folded_edge(overshoot):
    """R15: the nearest point of the edge was looked for between 65 samples, and a fold lies between two of them."""
    from anygeometry.material_arrangement import _nearest_on
    rng, curve = np.random.default_rng(3), _folded(overshoot)
    for _ in range(60):
        near = np.asarray(curve.evaluate(.5 + rng.normal() * 10 ** rng.uniform(-5, -1.6)))
        point = near + rng.normal(size=3) * 10 ** rng.uniform(-10, -8)
        away = _sampled(curve, point)
        assert np.linalg.norm(_nearest_on(curve, point) - point) <= away * 1.002 + 1e-14


@pytest.mark.parametrize("kind", ["fold", "bezier", "ellipse", "nurbs"])
def test_the_distance_to_an_edge_is_never_said_too_large(kind):
    """What the proofs use is a bound from below: no point of the edge is nearer, however it bends."""
    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.material_arrangement import _closest
    from anygeometry.nurbs import NurbsCurve
    rng = np.random.default_rng(5)
    for k in range(40 if kind != "nurbs" else 8):
        if kind == "fold":
            curve = _folded(rng.choice([0., 1e-9, 1e-6]), rng.uniform(.1, 3.))
        elif kind == "bezier":
            curve = BezierPath(tuple(map(tuple, rng.normal(size=(rng.integers(2, 7), 3)))))
        elif kind == "ellipse":
            curve = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 10 ** rng.uniform(-4, 0), 0.), rng.uniform(0, 6), rng.uniform(1, 6.28))
        else:
            curve = NurbsCurve(2, (0., 0., 0., .3, .6, 1., 1., 1.), rng.normal(size=(5, 3)))
        point = np.asarray(curve.evaluate(rng.uniform())) + rng.normal(size=3) * 10 ** rng.uniform(-9, 0)
        station, least = _closest(curve, point)
        away = _sampled(curve, point)
        assert least <= away + 1e-14
        assert np.linalg.norm(np.asarray(curve.evaluate(station)) - point) <= away * 1.002 + 1e-14
        assert least >= .49 * away - 1e-13


@pytest.mark.parametrize("overshoot, station, across, gap", [
    (1e-9, .5010061664252644, (.5000000048865475, .749996962889011), 8.327788836541155e-10),
    (0., .5011672265410487, (.5000000071361396, .749995912748415), 9.61884316172436e-10),
    (1e-7, .5009823961645473, (.5000000045732214, .7499971046951275), 9.89754979518924e-10),
    (1e-7, .5011438584950727, (.5000000066946303, .7499960747652229), 9.75897845449548e-10)])
@pytest.mark.parametrize("near", [False, True])
def test_a_contact_at_the_point_of_a_folded_edge_lies_on_the_plate(overshoot, station, across, gap, near):
    """R15: the rim of the cone passes beside the point of the edge, and a contact 1.36e-9 m from the plate was given.
    Now that is refused; with the plate in the plane of the ruling the edge is within the tolerance, and the contact stays."""
    from anygeometry.arrangement_geometry import BezierPath
    model = GeometryModel()
    _cone(model, 2., 1.5, 1., start=-.5, sweep=1.)
    outline = [(0., 0.), (1. + overshoot, 1.), (-overshoot, 1.), (1., 0.), (1., -1.), (0., -1.)]
    corners = [(2. if near else 2. + gap, x - across[0], y - across[1]) for x, y in outline]
    p = model.add_points(corners)
    model.add_face_from_loop([
        OrientedEdge(model.add_spline(p[0], [p[1], p[2]], p[3]), True), OrientedEdge(model.add_line(p[3], p[4]), True),
        OrientedEdge(model.add_line(p[4], p[5]), True), OrientedEdge(model.add_line(p[5], p[0]), True)])
    edge = BezierPath(tuple(corners[:4]))
    if not near:
        with pytest.raises(GeometryError, match=REFUSAL):
            _plan(model)
        return
    contact, = _plan(model).face_contacts                     # its foot on the plane is off the plate: the edge is nearest
    assert 7e-10 < _sampled(edge, np.asarray(contact.position)) <= 1e-9


@pytest.mark.parametrize("inner, outer, bulge", [
    (1.2, .6, ((.1, .8), (.1, 1.2))), (1.2, .6, ((.25, 1.6), (.25, .4))), (1.2, .6, ((.1, 1.6 + 1e-7), (.1, .4))),
    (2.5, 3., ((.1, .8), (.1, 1.2))), (2.5, 3., ((.25, 1.6), (.25, .4))), (1.4, 3., ((.1, .8), (.1, 1.2)))])
def test_a_radial_plate_with_a_spline_edge(inner, outer, bulge):
    """R16: no spline edge was ever proved clear, so every such plate was refused, also one that stops 0.2 m from the wall."""
    model = GeometryModel()
    _cone(model, 2., 1.5, 2.)
    sign = -1. if inner > 2. else 1.
    corner = lambda r, z: (r * math.cos(.7), r * math.sin(.7), z)
    p = model.add_points([corner(inner, .4), *(corner(inner + sign * r, z) for r, z in bulge), corner(inner, 1.6),
                          corner(outer, 1.6), corner(outer, .4)])
    model.add_face_from_loop([
        OrientedEdge(model.add_spline(p[0], [p[1], p[2]], p[3]), True), OrientedEdge(model.add_line(p[3], p[4]), True),
        OrientedEdge(model.add_line(p[4], p[5]), True), OrientedEdge(model.add_line(p[5], p[0]), True)])
    plan = _plan(model)
    assert not plan.face_contacts
    if (inner, outer) != (1.4, 3.):
        assert not _shared(plan)
        return
    curve, = _shared(plan)
    assert math.dist(curve.evaluate(0.), curve.evaluate(1.)) == pytest.approx(1.2 * math.hypot(1., .25), abs=2e-9)


@pytest.mark.parametrize("scale", [1., .6])
def test_a_rim_beside_a_level_deck_is_held_to_it_all_the_way(scale):
    """R15: only the middle and the ends of the arc were compared with the deck, and it lay up to 1.44e-9 m from it."""
    from anygeometry.batch_intersections import _steep_curves
    from anygeometry.material_arrangement import MaterialDomain, _clip
    half, turn, depth = 3.0692239903224747 / 2, .627475436221522, 1.3083172421950822e-09
    level, tilt, shift = -1.3159913897766536e-10 * scale, 7.853772267836202e-10 * scale, 1.5188183414441191e-10
    depth *= scale
    rim = lambda a: -(shift + level + (tilt - depth) * math.cos(a - turn))
    at = lambda a, z: ((2. - z / 4) * math.cos(a), (2. - z / 4) * math.sin(a), z)
    model = GeometryModel()
    p = model.add_points([at(-half, rim(-half)), at(half, rim(half)), at(half, 1.), at(-half, 1.), at(0., rim(0.)), at(0., 1.)])
    model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[4], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[5], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.75, 1., -half, 2 * half))
    deck = lambda x, y: -(shift + tilt * (x * math.cos(turn) + y * math.sin(turn)) / 2)
    model.add_plate(model.add_points([(x, y, deck(x, y)) for x, y in ((-3., -3.), (3., -3.), (3., 3.), (-3., 3.))]))
    faces = [MaterialDomain.from_model(model, face) for face in model.faces]
    answer = lambda: _steep_curves(*faces, lambda domain, curve: _clip(domain, curve, 1e-9, lambda: None), [], 1e-9, lambda: None)
    if scale == 1.:
        with pytest.raises(GeometryError, match=REFUSAL):
            answer()
        return
    curve, = answer()
    assert 8e-10 < max(abs(z - deck(x, y)) for x, y, z in curve.evaluate(np.linspace(0., 1., 401))) <= 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_how_far_a_rim_can_be_from_a_plane(seed):
    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.batch_intersections import _off_plane
    from anygeometry.exact_curves import EllipticArc
    rng = np.random.default_rng(seed)
    for _ in range(50):
        plane = Plane(tuple(rng.normal(size=3)), tuple(rng.normal(size=3)), tuple(rng.normal(size=3)))
        arc = EllipticArc(rng.normal(size=3), rng.normal(size=3), rng.normal(size=3), rng.uniform(-6, 6), rng.uniform(-6.28, 6.28))
        curve = BezierPath(tuple(map(tuple, rng.normal(size=(4, 3)))))
        far = [np.abs((edge.evaluate(np.linspace(0., 1., 5001)) - plane.origin) @ plane.normal).max() for edge in (arc, curve)]
        assert far[0] - 1e-12 <= _off_plane(arc, plane) <= far[0] + 1e-5
        assert far[1] - 1e-12 <= _off_plane(curve, plane)


def test_a_curve_that_goes_round_the_other_way_leaves_a_cell_open():
    """The edge passes the start, the middle and the end of the cell, but not what lies between the first two."""
    from anygeometry.batch_intersections import _runs_along
    from anygeometry.exact_curves import EllipticArc
    arc = lambda start, sweep: EllipticArc((0., 0., 0.), (2., 0., 0.), (0., 2., 0.), start, sweep)
    cell = [np.array((2 * math.cos(a), 2 * math.sin(a), 0.)) for a in (0., .7, 1.4)]
    assert not _runs_along(arc(.7, 2 * math.pi - .7), cell, 1e-4)
    assert _runs_along(arc(0., 1.4), cell, 1e-4) and _runs_along(arc(1.5, -1.6), cell, 1e-4)


def test_an_edge_of_any_kind_is_not_forgotten_between_its_samples():
    """The lowest point of a spline edge between two of its 65 samples was not seen, 0.05 m below the cone."""
    from anygeometry.nurbs import NurbsCurve
    controls, knots = [(2., 0., .1 * k / 300) for k in range(301)], np.linspace(0., 1., 300)
    controls[152] = (2., 0., -.05)
    curve = NurbsCurve(2, (0., 0., *knots, 1., 1.), np.array(controls))
    section = qs.steep_section(Plane((0., 0., 0.), (1., 0., 0.), (0., 0., 1.)),
                               Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1.5, 1., -.5, 1.), 1e-9)
    lowest = float(np.asarray(curve.evaluate(np.linspace(.45, .55, 20001)))[:, 2].min())
    below = float(section._beyond([curve])[2])
    assert lowest < -.01
    assert -lowest - 1e-12 <= below <= -lowest + 1e-3


@pytest.mark.parametrize("seed", [0, 5, 11])
def test_a_plate_far_from_the_origin_keeps_its_line(seed):
    """A band under the rounding of the coordinates proves nothing: the face was asked with a 64th of the tolerance."""
    from anygeometry.batch_intersections import _steep_curves
    from anygeometry.material_arrangement import MaterialDomain, _clip
    turn = _rotation(seed)
    shift = turn[0] * 700.
    model = GeometryModel()
    _cone(model, 3., 1., 3., sweep=1., move=lambda p: turn @ p + shift, turn=lambda d: turn @ d)
    _radial(model, .7, [(.2, .3), (6., .3), (6., 2.4), (.2, 2.4)], move=lambda p: turn @ p + shift)
    faces = [MaterialDomain.from_model(model, face) for face in model.faces]
    curve, = _steep_curves(*faces, lambda domain, curve: _clip(domain, curve, 1e-9, lambda: None), [], 1e-9, lambda: None)
    assert math.dist(curve.evaluate(0.), curve.evaluate(1.)) == pytest.approx(2.1 * math.hypot(1., 2 / 3), abs=2e-9)
