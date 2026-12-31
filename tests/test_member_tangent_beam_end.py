"""A straight member ending where it touches a cylinder tangentially.

Main's float station finder is inaccurate at a double root (two stations for one contact, or one some
1e-7 of the length off), and the exact proof refuses its answer.  The model is a beam on a vertical
column of radius 6 up to the mitre ring, and a patch of the inclined column of the same radius.

The reference roots are computed here, not by the library: the quadratic in exact rationals from the
stored binary64 data, its square root in 50 digits.
"""
from decimal import Decimal, localcontext
from fractions import Fraction
import math
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import GeometryModel, IntersectionBatchPolicy, plan_intersections
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.member_arrangements import MemberEndContact, MemberPointContact, _legacy_cylinder_roots, _support_roots
from anygeometry.r4_legacy_member_support import R4MemberSupportRefusal, end_for_contacts
from anygeometry.surfaces import Cylinder

RADIUS = 6.0
MITRE = 1.0 + RADIUS * math.tan(math.pi / 8)
TOLERANCE = 1e-9


def _case(degrees=0, shift=(0.0, 0.0, 0.0), *, end=0.0, out=0.0, mirror=False):
    """``(model, member id, line, support)``; ``end`` and ``out`` move the beam's top along and off the column."""
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    frame = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1.0))) @ np.diag((1.0, -1.0 if mirror else 1.0, 1.0))

    def move(point):
        return frame @ np.asarray(point, float) + np.asarray(shift, float)

    axis0 = np.array((-1.0, 0.0, 1.0)) / math.sqrt(2)
    radial0 = np.array((1.0, 0.0, 1.0)) / math.sqrt(2)
    axis, radial, side = frame @ axis0, frame @ radial0, frame @ np.cross(axis0, radial0)
    centre = move((0, 0, MITRE))
    model = GeometryModel()
    bottom = model.add_point(*move((0, RADIUS + out, -16.0)))
    top = model.add_point(*move((0, RADIUS + out, MITRE + end)))
    member = model.add_member([model.add_line(bottom, top)])

    # a patch of the inclined column that holds the tangent point inside it
    angles = (math.radians(75), math.radians(105))
    u, v = RADIUS * radial, RADIUS * side

    def ring(height, at):
        return centre + height * axis + math.cos(at) * u + math.sin(at) * v

    corners = [model.add_point(*ring(height, at)) for height in (-3, 5) for at in angles]
    arcs = [model.add_curve(corners[i], corners[i + 1],
                            EllipticArc(tuple(centre + height * axis), tuple(u), tuple(v), angles[0],
                                        angles[1] - angles[0]))
            for i, height in ((0, -3), (2, 5))]
    support = Cylinder(origin=centre - 7 * axis, axis=axis, radial_direction=radial, radius=RADIUS, height=30.0,
                       start_angle=-4 * math.pi / 3 if mirror else math.pi / 3, sweep_angle=math.pi)
    model.add_face([arcs[0], model.add_line(corners[1], corners[3]), arcs[1], model.add_line(corners[2], corners[0])],
                   corners=(0, 1, 2, 3), surface=support)
    line = LinePath(tuple(float(x) for x in move((0, RADIUS + out, -16.0))),
                    tuple(float(x) for x in move((0, RADIUS + out, MITRE + end))))
    return model, member, line, support


def _quadratic(line, support):
    """Exact ``c0 + c1 t + c2 t^2 = |distance to the axis|^2 - R^2`` of the stored data."""
    def exact(values):
        return [Fraction(float(x)) for x in values]

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    origin, axis = exact(support.origin), exact(support.axis)
    start = [p - o for p, o in zip(exact(line.start), origin)]
    delta = [b - a for a, b in zip(exact(line.start), exact(line.end))]
    start = [p - dot(start, axis) / dot(axis, axis) * a for p, a in zip(start, axis)]
    delta = [p - dot(delta, axis) / dot(axis, axis) * a for p, a in zip(delta, axis)]
    return (dot(start, start) - Fraction(float(support.radius)) ** 2, 2 * dot(start, delta), dot(delta, delta))


def _reference_roots(line, support):
    """The real roots in 50 digits, and the length of the line."""
    c0, c1, c2 = _quadratic(line, support)
    discriminant = c1 * c1 - 4 * c2 * c0
    length = float(np.linalg.norm(np.subtract(line.end, line.start)))
    if discriminant < 0:
        return (), length
    with localcontext() as context:
        context.prec = 50

        def decimal(value):
            return Decimal(value.numerator) / Decimal(value.denominator)

        root = decimal(discriminant).sqrt()
        values = {(-decimal(c1) + sign * root) / (2 * decimal(c2)) for sign in (-1, 1)}
    return tuple(sorted(values)), length


def _plan(model, member):
    operands = (*[model.handle("face", face) for face in model.faces], model.handle("member", member))
    return plan_intersections(model, operands, policy=IntersectionBatchPolicy(member_face_connections=True))


def _contact_parameters(plan):
    return [parameter for contact in plan.contacts for _, parameter in contact.member_parameters]


# Refused on d86d37d7: an exact double root, misses by 1e-15 m, turned, mirrored.
AT_THE_END = [dict(), dict(degrees=9), dict(degrees=51), dict(mirror=True)]


@pytest.mark.parametrize("case", AT_THE_END)
def test_the_beam_end_gets_one_contact(case):
    model, member, _, _ = _case(**case)
    assert _contact_parameters(_plan(model, member)) == [1.0]


@pytest.mark.parametrize("case", AT_THE_END)
def test_the_stations_are_the_exact_roots(case):
    _, _, line, support = _case(**case)
    stations = _support_roots(line, support, TOLERANCE, lambda: None, takes_up=lambda station, end: True)
    roots, length = _reference_roots(line, support)
    inside = [root for root in roots if -1e-9 < root < 1 + 1e-9]
    assert len(stations) == len(inside)
    for station, root in zip(stations, inside):
        assert station == float(root) or (station == 1.0 and abs(float(root) - 1) < 1e-14)
    if not inside:  # the line misses the stored column, by far less than the tolerance
        c0, c1, c2 = _quadratic(line, support)
        assert 0 < c0 - c1 * c1 / (4 * c2) < Fraction(1, 10 ** 12)


@pytest.mark.parametrize("end", [1.0])
def test_a_beam_through_the_tangent_point_gets_one_contact_there(end):
    model, member, line, support = _case(end=end)
    roots, length = _reference_roots(line, support)
    assert len(roots) == 1  # the exact double root of the axis-aligned data
    (parameter,) = _contact_parameters(_plan(model, member))
    assert abs(float(Decimal(parameter) - roots[0])) * length <= TOLERANCE
    assert abs((1 - parameter) * length - end) < 1e-6


@pytest.mark.parametrize("case, expected", [
    (dict(end=-1e-6), [1.0]), (dict(degrees=9, end=-1e-6), [1.0]),
    (dict(end=-1.0), []), (dict(out=1e-6), []), (dict(out=1e-6, end=1.0), []), (dict(degrees=9, out=1e-6), []),
])
def test_short_of_the_tangent_point_and_near_misses(case, expected):
    model, member, _, _ = _case(**case)
    assert _contact_parameters(_plan(model, member)) == expected


def _exact_distance(line, support):
    """The distance in metres, in 50 digits, from the end of the line to its farthest exact contact before it."""
    roots, _ = _reference_roots(line, support)
    square = sum((Fraction(float(b)) - Fraction(float(a))) ** 2 for a, b in zip(line.start, line.end))
    with localcontext() as context:
        context.prec = 50
        length = (Decimal(square.numerator) / Decimal(square.denominator)).sqrt()
        return max((1 - root) * length for root in roots if root <= 1)


@pytest.mark.parametrize("case, about", [
    (dict(degrees=6), 1.3e-7),  # the stored line crosses by 1e-14 m: its exact contact is 1.3e-7 m short of the end
    (dict(end=1e-6), 1e-6),  # the tangent point 1e-6 m short of an end that is itself on the column
    (dict(end=1e-4 - 1e-14), 1e-4),  # just inside the cap of 0.1 mm
])
def test_an_end_close_to_its_contact_is_accepted_and_marked(case, about):
    model, member, line, support = _case(**case)
    with pytest.raises(R4MemberSupportRefusal):  # still no exact station of its own
        _support_roots(line, support, TOLERANCE, lambda: None)
    contact, = _plan(model, member).contacts
    assert type(contact) is MemberEndContact
    assert contact.member_parameters == ((member, 1.0),) and contact.position == tuple(line.evaluate(1.0))
    exact = _exact_distance(line, support)
    assert abs(float(exact) - about) < 0.05 * about and exact < Decimal("1e-4")
    assert 0 <= Decimal(contact.stands_for_distance) - exact <= exact * Decimal("1e-15")


@pytest.mark.parametrize("case", [
    dict(degrees=9, end=1.0),  # through the tangent point, missing the stored column by 1e-15 m
    dict(end=1e-4 + 1e-14), dict(degrees=6, end=1.01e-4),  # just over the cap of 0.1 mm, the end still on the column
])
def test_a_contact_that_cannot_be_one_exact_point_stays_refused(case):
    model, member, line, support = _case(**case)
    if case["end"] < 1:
        assert Decimal("1e-4") < _exact_distance(line, support) < Decimal("1.02e-4")
        assert abs(sum(_quadratic(line, support))) < 2 * Fraction(RADIUS) * Fraction(TOLERANCE)
    with pytest.raises(R4MemberSupportRefusal):
        _plan(model, member)


@pytest.mark.parametrize("case", [
    dict(degrees=9, mirror=True),  # no exact root, and the float station is 2e-7 m short of the end
    dict(end=1e-3),  # through the tangent point, the float stations 1e-6 m from it
])
def test_neither_the_proof_nor_an_end_takes_these(case):
    model, member, _, _ = _case(**case)
    with pytest.raises(R4MemberSupportRefusal):
        _plan(model, member)


@pytest.mark.parametrize("degrees", [0, 6])
@pytest.mark.parametrize("depth, stands", [(0.99, True), (1.01, False)])
def test_an_end_stands_for_no_contact_of_a_line_deeper_than_the_tolerance(degrees, depth, stands):
    # the line enters the column 1e-6 m before its end, and would be so deep farther on
    enters = 2 * math.sqrt(RADIUS * depth * TOLERANCE)
    model, member, line, support = _case(degrees, out=-depth * TOLERANCE, end=1e-6 - enters)
    c0, c1, c2 = _quadratic(line, support)
    deepest = (c1 * c1 / (4 * c2) - c0) / (2 * Fraction(RADIUS))
    assert abs(float(deepest / Fraction(TOLERANCE)) - depth) < 1e-3
    assert abs(float(_exact_distance(line, support)) - 1e-6) < 1e-8
    assert (end_for_contacts(line, support, TOLERANCE, (), lambda: None) is not None) == stands
    # the exact proof has the crossing itself, so the rule is not asked: an ordinary contact there
    contact, = _plan(model, member).contacts
    assert type(contact) is MemberPointContact and contact.member_parameters[0][1] < 1


@pytest.mark.parametrize("case, before", [(dict(degrees=6), 6e-8), (dict(end=1e-6), 5e-7)])
def test_another_station_between_the_contact_and_the_end_stays_refused(case, before):
    model, member, line, _ = _case(**case)
    x, y, z = line.end
    model.add_plate([model.add_point(x + a, y + b, z - before) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    with pytest.raises(R4MemberSupportRefusal, match="meets the member between the two"):
        _plan(model, member)


def _line_case(start, end, height):
    """A line against the unit cylinder about the z axis."""
    support = Cylinder(origin=(0.0, 0.0, -height), axis=(0.0, 0.0, 1.0), radial_direction=(1.0, 0.0, 0.0),
                       radius=1.0, height=2 * height)
    return LinePath(start, end), support


@pytest.mark.parametrize("start, end, tolerance", [
    # two rounded roots about one tolerance apart, the whole line between them in the band
    ((-1.125, math.nextafter(1.0, 0.0), 0.0), (0.375, math.nextafter(1.0, 0.0), 0.0), 2.980232227667301e-8),
])
def test_one_contact_is_never_published_as_two_points(start, end, tolerance):
    line, support = _line_case(start, end, 3.0)
    with pytest.raises(R4MemberSupportRefusal):
        _support_roots(line, support, tolerance, lambda: None)


def test_with_an_r4_context_on_the_refusal_stands():
    from anygeometry.r4_trim_membership import experimental_trim_membership

    _, _, line, support = _case(degrees=9)
    with experimental_trim_membership(), pytest.raises(R4MemberSupportRefusal):
        _support_roots(line, support, TOLERANCE, lambda: None)


@pytest.mark.parametrize("poll", [1, 2, 3, 4, 8])
def test_a_cancellation_is_never_swallowed_by_the_replacement(poll, monkeypatch):
    import anygeometry.r4_legacy_member_support as module

    monkeypatch.setattr(module, "OFF_POLL_STRIDE", 1)
    _, _, line, support = _case(degrees=9)
    calls = []

    def check():
        calls.append(None)
        if len(calls) == poll:
            raise R4MemberSupportRefusal("caller cancelled")

    published = _legacy_cylinder_roots(line, support, TOLERANCE, lambda: None)  # the polls of the proof only
    with pytest.raises(R4MemberSupportRefusal, match="caller cancelled"):
        module.certified_cylinder_stations(line, support, TOLERANCE, published, check, replace=True,
                                           takes_up=lambda station, end: True)


def _near_the_end(top_of_face, start=(-3.0, -10.0), end=1e-5):
    """A line missing the unit cylinder by one ulp, and a face that ends ``top_of_face`` high."""
    y = math.nextafter(1.0, math.inf)
    model = GeometryModel()
    a, b = model.add_point(start[0], y, start[1]), model.add_point(end, y, 1.0)
    member = model.add_member([model.add_line(a, b)])
    support = Cylinder(origin=(0.0, 0.0, -1.0), axis=(0.0, 0.0, 1.0), radial_direction=(1.0, 0.0, 0.0), radius=1.0,
                       height=4.0, start_angle=math.pi / 3, sweep_angle=math.pi / 3)
    angles = (math.pi / 3, 2 * math.pi / 3)
    corners = [model.add_point(math.cos(at), math.sin(at), height) for height in (0.0, top_of_face) for at in angles]
    arcs = [model.add_curve(corners[i], corners[i + 1],
                            EllipticArc((0.0, 0.0, height), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), angles[0],
                                        angles[1] - angles[0]))
            for i, height in ((0, 0.0), (2, top_of_face))]
    model.add_face([arcs[0], model.add_line(corners[1], corners[3]), arcs[1], model.add_line(corners[2], corners[0])],
                   corners=(0, 1, 2, 3), surface=support)
    return model, member


def test_an_end_outside_the_face_does_not_stand_for_a_station_on_it():
    model, member = _near_the_end(0.99998)
    with pytest.raises(R4MemberSupportRefusal):
        _plan(model, member)


def test_an_end_the_face_does_not_take_cannot_stand_for_a_station_it_takes():
    # the end lies 1.25e-9 m above the face, the float station within it
    model, member = _near_the_end(0.99999999875, start=(-3.0, -1.0), end=4e-10)
    with pytest.raises(R4MemberSupportRefusal):
        _plan(model, member)


def test_a_contact_past_the_end_is_not_a_contact_of_the_member():
    # the only exact root lies 4e-15 past the end; the face takes the float station and not the end
    model = GeometryModel()
    a, b = model.add_point(-3.25, 1.0, -1.0), model.add_point(-4e-15, 1.0, 1.0)
    member = model.add_member([model.add_line(a, b)])
    top, angles = 0.99999998, (math.pi / 3, 2 * math.pi / 3)
    support = Cylinder(origin=(0.0, 0.0, -1.0), axis=(0.0, 0.0, 1.0), radial_direction=(1.0, 0.0, 0.0), radius=1.0,
                       height=4.0, start_angle=math.pi / 3, sweep_angle=math.pi / 3)
    corners = [model.add_point(math.cos(at), math.sin(at), height) for height in (0.0, top) for at in angles]
    arcs = [model.add_curve(corners[i], corners[i + 1],
                            EllipticArc((0.0, 0.0, height), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), angles[0],
                                        angles[1] - angles[0]))
            for i, height in ((0, 0.0), (2, top))]
    model.add_face([arcs[0], model.add_line(corners[1], corners[3]), arcs[1], model.add_line(corners[2], corners[0])],
                   corners=(0, 1, 2, 3), surface=support)
    with pytest.raises(R4MemberSupportRefusal):
        _plan(model, member)


def test_a_contact_is_never_moved_by_more_than_the_tolerance():
    # the float finder's station lies on the face; the exact root lies 6e-9 m above its top edge
    model = GeometryModel()
    a, b = model.add_point(-3.0, 1.0, -1.0), model.add_point(0.1, 1.0, 1.0)
    member = model.add_member([model.add_line(a, b)])
    top, angles = 0.935483865, (math.pi / 3, 2 * math.pi / 3)
    support = Cylinder(origin=(0.0, 0.0, -1.0), axis=(0.0, 0.0, 1.0), radial_direction=(1.0, 0.0, 0.0), radius=1.0,
                       height=4.0, start_angle=math.pi / 3, sweep_angle=math.pi / 3)
    corners = [model.add_point(math.cos(at), math.sin(at), height) for height in (0.0, top) for at in angles]
    arcs = [model.add_curve(corners[i], corners[i + 1],
                            EllipticArc((0.0, 0.0, height), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), angles[0],
                                        angles[1] - angles[0]))
            for i, height in ((0, 0.0), (2, top))]
    model.add_face([arcs[0], model.add_line(corners[1], corners[3]), arcs[1], model.add_line(corners[2], corners[0])],
                   corners=(0, 1, 2, 3), surface=support)
    with pytest.raises(R4MemberSupportRefusal):
        _plan(model, member)


def test_a_context_closed_during_the_float_finder_does_not_start_the_replacement():
    from anygeometry.r4_trim_membership import experimental_trim_membership

    _, _, line, support = _case(degrees=9)
    context = experimental_trim_membership()
    context.__enter__()
    open_contexts = [context]

    def check():
        if open_contexts:
            open_contexts.pop().__exit__(None, None, None)

    with pytest.raises(R4MemberSupportRefusal):
        _support_roots(line, support, TOLERANCE, check)


@pytest.mark.parametrize("origin, low", [
    (7 * 2.0 ** -60, 1e-9 + 7 * 2.0 ** -51),  # the exact contact is 7 * 2^-50 inside the start, rounded onto it
    (-2.0 ** -110, 0.0),  # the exact contact is 2^-100 before the start, its enclosure ends on it
])
def test_no_contact_is_added_at_an_end_it_is_not_exactly_at(origin, low):
    k = 1 + 5 * 2.0 ** -50
    support = Cylinder(origin=(origin, 0.0, 0.0), axis=(0.0, 0.0, 1.0), radial_direction=(1.0, 0.0, 0.0),
                       radius=5 * k, height=4.0)
    line = LinePath((3 * k, 4 * k, low), (3 * k + 2.0 ** -10, 4 * k, 1.0))
    with pytest.raises(R4MemberSupportRefusal):
        _support_roots(line, support, TOLERANCE, lambda: None)


def test_a_context_closed_during_the_narrow_path_does_not_start_the_end_rule(monkeypatch):
    import anygeometry.member_arrangements as arrangements
    from anygeometry.r4_trim_membership import experimental_trim_membership

    _, _, line, support = _case(degrees=6)
    asked = []
    monkeypatch.setattr(arrangements, "_end_hits", lambda *args: asked.append(args))
    context = experimental_trim_membership()
    context.__enter__()
    open_contexts = [context]

    def check():
        if open_contexts:
            open_contexts.pop().__exit__(None, None, None)

    with pytest.raises(R4MemberSupportRefusal):
        arrangements._face_hits(line, SimpleNamespace(support=support), TOLERANCE, check)
    assert not open_contexts and not asked
