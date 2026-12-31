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

import numpy as np
import pytest

from anygeometry import GeometryModel, IntersectionBatchPolicy, plan_intersections
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.member_arrangements import _support_roots
from anygeometry.r4_legacy_member_support import R4MemberSupportRefusal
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
AT_THE_END = [dict(), dict(degrees=9), dict(degrees=51), dict(mirror=True), dict(degrees=9, mirror=True)]


@pytest.mark.parametrize("case", AT_THE_END)
def test_the_beam_end_gets_one_contact(case):
    model, member, _, _ = _case(**case)
    assert _contact_parameters(_plan(model, member)) == [1.0]


@pytest.mark.parametrize("case", AT_THE_END)
def test_the_stations_are_the_exact_roots(case):
    _, _, line, support = _case(**case)
    stations = _support_roots(line, support, TOLERANCE, lambda: None)
    roots, length = _reference_roots(line, support)
    inside = [root for root in roots if -1e-9 < root < 1 + 1e-9]
    assert bool(stations) == bool(inside) and len(stations) <= len(inside)
    for station in stations:
        assert min(abs(float(Decimal(station) - root)) for root in inside) * length <= TOLERANCE
    if not inside:  # the line misses the stored column, by far less than the tolerance
        c0, c1, c2 = _quadratic(line, support)
        assert 0 < c0 - c1 * c1 / (4 * c2) < Fraction(1, 10 ** 12)


@pytest.mark.parametrize("end", [1e-3, 1.0])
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


@pytest.mark.parametrize("case", [
    dict(degrees=6),  # the stored line crosses by 1e-14 m: the only proved station is 1.3e-7 m short of the end
    dict(end=1e-6),  # the tangent point 1e-6 m short of an end that is itself on the column
    dict(degrees=9, end=1.0),  # through the tangent point, missing the stored column by 1e-15 m
])
def test_a_contact_that_cannot_be_one_exact_point_stays_refused(case):
    model, member, _, _ = _case(**case)
    with pytest.raises(R4MemberSupportRefusal):
        _plan(model, member)
