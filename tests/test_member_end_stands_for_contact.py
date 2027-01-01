"""The end of a straight member that stands for a contact close by, where the member only touches a cylinder.

The stored line of such a beam can dip some 1e-15 m into the cylinder, with its exact contact a little short of the end.
The reference values are computed here, not by the library: the quadratic of the stored binary64 data in exact rationals,
its roots in 50 digits.
"""
from decimal import Decimal, localcontext
from fractions import Fraction
import math

import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel, IntersectionBatchPolicy, IntersectionReuse, plan_intersections, survey_intersections
from anygeometry.arrangement_geometry import LinePath
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.member_arrangements import MemberPointContact, _support_roots, _legacy_cylinder_roots
from anygeometry.r4_legacy_member_support import R4MemberSupportRefusal
from anygeometry.surfaces import Cylinder
from anygeometry.tolerance import TolerancePolicy
from _planning_numpy_profile_contract import numpy_profile_test
from _planning_platform_contract import windows_owned_test
from test_member_tangent_beam_end import RADIUS, TOLERANCE, _case, _quadratic, _reference_roots

# With the tolerance of a model, 1e-9 m, the cap of 0.1 mm comes first here; with this one the touch itself is shorter.
FINE = 1e-10
LIMIT = 2 * math.sqrt(2 * RADIUS * FINE)
CAP = 1e-4
# The refused arm of the tripod, as stored.
ARM = ((-28.19615242270663, 36.83716857408418, -16.0), (-28.19615242270663, 36.83716857408418, 3.4852813742385704))
COLUMN = ((-25.47487373415291, 44.123775623954735, -1.4644660940672614),
          (0.3535533905932738, -0.6123724356957947, 0.7071067811865475),
          (-0.3535533905932737, 0.6123724356957945, 0.7071067811865477))


def _patched(line, support, *, at=None, width=0.25, below=3.0, above=5.0):
    """``(model, member)``: the line as a member, and a patch of the support around ``at`` (the end of the line)."""
    model = GeometryModel()
    member = model.add_member([model.add_line(model.add_point(*line.start), model.add_point(*line.end))])
    origin, axis, u = (np.asarray(v, float) for v in (support.origin, support.axis, support.radial_direction))
    v = np.cross(axis, u)
    away = np.asarray(line.end if at is None else at) - origin
    turn, middle = math.atan2(float(away @ v), float(away @ u)), float(away @ axis)
    angles = (turn - width, turn + width)

    def ring(height, angle):
        return origin + height * axis + support.radius * (math.cos(angle) * u + math.sin(angle) * v)

    heights = (middle - below, middle + above)
    corners = [model.add_point(*ring(height, angle)) for height in heights for angle in angles]
    arcs = [model.add_curve(corners[i], corners[i + 1], EllipticArc(
        tuple(origin + height * axis), tuple(support.radius * u), tuple(support.radius * v), angles[0], 2 * width))
        for i, height in zip((0, 2), heights)]
    model.add_face([arcs[0], model.add_line(corners[1], corners[3]), arcs[1], model.add_line(corners[2], corners[0])],
                   corners=(0, 1, 2, 3), surface=support)
    return model, member


def _column(centre, axis, radial, radius=RADIUS, height=28.870057685088806):
    return Cylinder(origin=centre, axis=axis, radial_direction=radial, radius=radius, height=height)


def _arm():
    line, support = LinePath(*ARM), _column(*COLUMN)
    return (*_patched(line, support), line, support)



def _arm_at_the_hub():
    """The top line of one arm of the public tripod example, ending on the top of the next arm's tube: the tube's plate
    has a corner there, and the exact contact is some 1.4e-16 m before the end, which rounds to the end. The numbers
    are as stored."""
    model = GeometryModel()
    hub = model.add_point(0.0, 0.0, 20.0)
    corner = model.add_point(-18.985281374238568, -32.88347193617228, 20.0)
    low = model.add_point(-16.22072287858742, -34.0951161612083, 19.196152422706632)
    foot = model.add_point(1.7320508075688772, -2.9999999999999996, 19.196152422706632)
    first = model.add_curve(corner, low, EllipticArc(
        (-17.742640687119284, -30.731155130529377, 14.0), (-1.242640687119285, -2.152316805642902, 6.0),
        (5.196152422706632, -2.9999999999999996, 0.0), 0.0, 0.5235987755982988))
    side = model.add_line(low, foot)
    second = model.add_curve(hub, foot, EllipticArc(
        (0.0, 0.0, 14.0), (0.0, 0.0, 6.0), (3.464101615137755, -6.0, 0.0), 0.0, 0.5235987755982988))
    top = model.add_line(corner, hub)
    tube = Cylinder(origin=(-21.24264068711928, -36.793332957020446, 14.0),
                    axis=(0.49999999999999994, 0.8660254037844387, 0.0), radial_direction=(0.0, 0.0, 1.0),
                    radius=6.0, height=49.48528137423857, start_angle=-0.2617993877991494, sweep_angle=2 * math.pi)
    model.add_face_from_loop((OrientedEdge(first, True), OrientedEdge(side, True), OrientedEdge(second, False),
                              OrientedEdge(top, False)), surface=tube)
    start = model.add_point(-18.985281374238568, 32.88347193617228, 20.0)
    member = model.add_member([model.add_line(start, hub)])
    return model, member


def test_an_arm_that_ends_on_the_corner_of_the_next_arms_plate_is_planned():
    model, member = _arm_at_the_hub()
    plan = _plan(model, member)
    assert plan.contacts


def _plan(model, *members, **options):
    operands = (*[model.handle("face", face) for face in model.faces], *[model.handle("member", item) for item in members])
    return plan_intersections(model, operands, policy=IntersectionBatchPolicy(
        member_face_connections=True, member_connections=len(members) > 1), **options)


def _farthest(line, support):
    """The distance in metres from the end of the line to its farthest exact contact (50 digits)."""
    roots, _ = _reference_roots(line, support)
    square = sum((Fraction(float(b)) - Fraction(float(a))) ** 2 for a, b in zip(line.start, line.end))
    with localcontext() as context:
        context.prec = 50
        length = (Decimal(square.numerator) / Decimal(square.denominator)).sqrt()
        return max((1 - root) * length for root in roots if root <= 1)


def _only_end(plan, line, support):
    """The one contact is the end, and says how far the exact one is."""
    contact, = plan.contacts
    assert [parameter for _, parameter in contact.member_parameters] == [1.0]
    assert contact.position == tuple(line.evaluate(1.0))
    assert [tuple(axis.split_parameters) for axis in plan.axes] == [(0.0, 1.0)]
    expected = _farthest(line, support)
    assert 0 <= Decimal(contact.stands_for_distance) - expected <= expected * Decimal("1e-15")
    return contact


def test_the_tripod_arm_ends_on_the_column():
    model, member, line, support = _arm()
    contact = _only_end(_plan(model, member), line, support)
    assert 2.6e-7 < contact.stands_for_distance < 2.8e-7
    # the exact proof still refuses the stations of this line
    with pytest.raises(R4MemberSupportRefusal):
        _support_roots(line, support, TOLERANCE, lambda: None)


@pytest.mark.parametrize("degrees, shift", [(6, (0.0, 0.0, 0.0)), (6, (100.0, -37.3, 12.1)), (135, (0.0, 0.0, 0.0)),
                                            (90, (100.0, -37.3, 12.1)), (180, (100.0, -37.3, 12.1))])
def test_turned_and_moved(degrees, shift):
    model, member, line, support = _case(degrees, shift)
    assert _only_end(_plan(model, member), line, support).stands_for_distance < 1e-6


def test_the_exact_tangent_point_a_micrometre_before_the_end():
    model, member, line, support = _case(end=1e-6)
    assert abs(_only_end(_plan(model, member), line, support).stands_for_distance - 1e-6) < 1e-14


def test_the_member_drawn_the_other_way():
    line, support = LinePath(*reversed(ARM)), _column(*COLUMN)
    model, member = _patched(line, support, at=line.start)
    contact, = _plan(model, member).contacts
    assert contact.member_parameters == ((member, 0.0),)
    assert 2.6e-7 < contact.stands_for_distance < 2.8e-7


def _past(tolerances):
    """How far the end goes past the tangent point to be so many tolerances (``FINE``) off the inclined column."""
    return math.sqrt(2 * ((RADIUS + tolerances * FINE) ** 2 - RADIUS ** 2))


def _fine_case(*args, **options):
    model, *rest = _case(*args, **options)
    model.set_document_settings(tolerance=TolerancePolicy(length=FINE))
    return model, *rest


@pytest.mark.parametrize("degrees", [0, 6])
@pytest.mark.parametrize("tolerances", [0.5, 0.99])
def test_an_end_less_than_the_tolerance_off_the_surface(degrees, tolerances):
    model, member, line, support = _fine_case(degrees, end=_past(tolerances))
    off = _quadratic(line, support)
    assert abs(sum(off) / (2 * Fraction(RADIUS)) / Fraction(FINE) - Fraction(tolerances)) < Fraction(1, 1000)
    contact = _only_end(_plan(model, member), line, support)
    assert contact.world_tolerance == FINE
    assert 3e-5 < contact.stands_for_distance < LIMIT


@pytest.mark.parametrize("tolerances", [1.01, 2.0])
def test_an_end_more_than_the_tolerance_off_the_surface(tolerances):
    # turned, the contact of the line has no proved station: refused as before
    model, member, _, _ = _fine_case(6, end=_past(tolerances))
    with pytest.raises(R4MemberSupportRefusal):
        _plan(model, member)
    # not turned, the tangent point is exact, but main's two float stations are each more than the tolerance from
    # it, so the narrow replacement does not move them there; the end is off the surface and stands for nothing
    model, member, line, support = _fine_case(end=_past(tolerances))
    root, = _reference_roots(line, support)[0]
    published = _legacy_cylinder_roots(line, support, FINE, lambda: None)
    assert len(published) == 2
    assert all(abs(Decimal(station) - root) * Decimal(math.dist(line.start, line.end)) > Decimal(FINE)
               for station in published)
    with pytest.raises(R4MemberSupportRefusal):
        _plan(model, member)


@pytest.mark.parametrize("beyond", [2e-10, 9e-10, 1e-7])
def test_a_crossing_just_before_the_end_stays_a_crossing(beyond):
    support = _column((0.0, 0.0, -10.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), height=20.0)
    line = LinePath((9.0, 0.5, 0.25), (math.sqrt(RADIUS ** 2 - 0.25) - beyond, 0.5, 0.25))
    model, member = _patched(line, support)
    contact = _plan(model, member).contacts[0]
    root = max(root for root in _reference_roots(line, support)[0] if root <= 1)
    (_, parameter), = contact.member_parameters
    assert type(contact) is MemberPointContact and parameter < 1
    assert abs(Decimal(parameter) - root) < Decimal("1e-15")


def _stands(line, support, published, tolerance=TOLERANCE):
    from anygeometry.r4_legacy_member_support import end_for_contacts
    return end_for_contacts(line, support, tolerance, published, lambda: None)


def test_a_line_through_the_wall_is_never_taken_whatever_was_published():
    support = _column((0.0, 0.0, -10.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), height=20.0)
    for beyond in (1e-13, 2e-10, 9e-10):
        line = LinePath((9.0, 0.5, 0.25), (math.sqrt(RADIUS ** 2 - 0.25) - beyond, 0.5, 0.25))
        assert _stands(line, support, ()) is None
    # flat: 1e-4 m past the wall it is 1.5 tolerances from the surface at its deepest, but that is past its end
    depth, end = 1.5 * TOLERANCE, math.sqrt(3 * RADIUS * TOLERANCE) - 1e-5
    line = LinePath((-3.0, RADIUS - depth, 0.0), (-end, RADIUS - depth, 0.0))
    c0, c1, c2 = _quadratic(line, support)
    assert abs(c0 + c1 + c2) < 2 * Fraction(RADIUS) * Fraction(TOLERANCE)       # the end itself is within the tolerance
    assert _stands(line, support, ()) is None


def test_two_contacts_in_the_stretch_become_the_end():
    model, member, line, support = _case(6, end=1e-6)
    roots, length = _reference_roots(line, support)
    assert len(roots) == 2 and roots[1] < 1 and float(roots[1] - roots[0]) * length > 1e-7
    assert _only_end(_plan(model, member), line, support).stands_for_distance > 1e-6


def _along(slope, reach, support_height=40.0):
    """A line that touches the cylinder about z at the origin's height, ``slope`` to its axis, and ends ``reach`` later."""
    support = _column((0.0, 0.0, -20.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), height=support_height)
    across, along = math.sin(slope), math.cos(slope)
    return (LinePath((-12.0 * across, RADIUS, -12.0 * along), (reach * across, RADIUS, reach * along)), support)


@pytest.mark.parametrize("slope", [0.05, 0.3, math.pi / 2])
@pytest.mark.parametrize("share, stands", [(0.99, True), (1.01, False), (3.0, False)])
def test_the_reach_from_the_end_is_limited(slope, share, stands):
    line, support = _along(slope, share * LIMIT)
    if slope == math.pi / 2:                       # square to the axis the tolerance itself ends the stretch sooner
        line, support = _along(slope, share * LIMIT / 2)
        stands = share < 1
    found = _stands(line, support, (), FINE)
    assert (found is not None) == stands
    if stands:
        assert found[0] == 1 and abs(found[2][0] - float(_farthest(line, support))) <= 1e-18


@pytest.mark.parametrize("tolerance", [1e-9, 1e-7, 1e-5])
@pytest.mark.parametrize("share, stands", [(1 - 1e-9, True), (1 + 1e-9, False)])
def test_the_reach_is_never_more_than_a_tenth_of_a_millimetre(tolerance, share, stands):
    # at a slope of 0.05 the touch inside a tolerance is far longer: 2.2 mm for 1e-9 m
    line, support = _along(0.05, share * CAP)
    assert (_farthest(line, support) < Decimal("1e-4")) == stands
    assert (_stands(line, support, (), tolerance) is not None) == stands


@pytest.mark.parametrize("units, per_metre", [("m", 1), ("mm", 1000), ("cm", 100), ("in", 1 / 0.0254), ("ft", 1 / 0.3048)])
def test_the_cap_is_in_the_units_of_the_model(units, per_metre):
    from anygeometry.r4_legacy_member_support import end_for_contacts

    for share, stands in ((0.999, True), (1.001, False)):
        line, support = _along(0.05, share * CAP)
        line = LinePath(*(tuple(per_metre * x for x in point) for point in (line.start, line.end)))
        support = _column(tuple(per_metre * x for x in support.origin), support.axis, support.radial_direction,
                          per_metre * RADIUS, per_metre * support.height)
        found = end_for_contacts(line, support, 1e-7 * per_metre, (), lambda: None, units=units)
        assert (found is not None) == stands
        assert end_for_contacts(line, support, 1e-7 * per_metre, (), lambda: None, units="yard") is None


def test_the_units_of_the_model_reach_the_rule_also_through_the_reuse_store_and_the_survey():
    def case(units):
        model, member, _, _ = _case(6, end=1.5e-4)         # over 0.1 mm in a model in metres, not in one in millimetres
        model.set_document_settings(units=units)
        return model, member

    store = IntersectionReuse()
    for units, stands in (("mm", True), ("m", False), ("yard", False), ("mm", True)):
        for options in ({}, {"reuse": store}):
            model, member = case(units)
            if stands:
                contact, = _plan(model, member, **options).contacts      # the distance itself is in metres
                assert 1.4e-7 < contact.stands_for_distance < 1.6e-7
            else:
                with pytest.raises(R4MemberSupportRefusal):
                    _plan(model, member, **options)
        found = survey_intersections(model, [*(model.handle("face", face) for face in model.faces), model.handle("member", member)],
                                     policy=IntersectionBatchPolicy(member_face_connections=True))
        assert bool(found.contacts) == stands and bool(found.refused) != stands


def test_a_stored_answer_of_no_contact_is_only_for_models_in_the_same_units():
    # a face elsewhere on the support: no contact where the end stands for it, a refusal where it does not
    def case(units):
        _, _, line, support = _case(6, end=1.5e-4)
        model, member = _patched(line, support, below=-0.05)
        model.set_document_settings(units=units)
        return model, member

    store = IntersectionReuse()
    model, member = case("mm")
    assert _plan(model, member, reuse=store).contacts == ()
    model, member = case("m")
    with pytest.raises(R4MemberSupportRefusal):
        _plan(model, member, reuse=store)


def test_a_beam_along_the_wall_for_longer_than_the_limit_is_refused():
    # touches 1e-3 m before its end and is still within the tolerance there
    base, support = _along(0.05, 1e-3)
    refused = 0
    for degrees in range(1, 12):
        c, s = math.cos(degrees), math.sin(degrees)
        turn = np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
        line = LinePath(*(tuple(map(float, turn @ np.asarray(p))) for p in (base.start, base.end)))
        constant, slope, bend = _quadratic(line, support)
        assert abs(constant + slope + bend) < 2 * Fraction(RADIUS) * Fraction(TOLERANCE)
        model, member = _patched(line, support)
        try:
            contacts = _plan(model, member).contacts
        except R4MemberSupportRefusal:
            refused += 1
        else:                                      # a turn whose stored line misses the cylinder: the end, as before
            assert all(type(contact) is MemberPointContact for contact in contacts)
    assert refused


def test_a_published_station_elsewhere_refuses():
    line, support = LinePath(*ARM), _column(*COLUMN)
    assert _stands(line, support, (0.9999999826959238,)) is not None
    assert _stands(line, support, (0.5, 0.9999999826959238)) is None
    assert _stands(line, support, (0.0, 0.9999999826959238)) is None
    assert _stands(line, support, None) is None


def test_both_ends_on_the_surface_refuse():
    support = _column((0.0, 0.0, -10.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), height=20.0)
    assert _stands(LinePath((-5e-5, RADIUS, 0.0), (5e-5, RADIUS, 0.0)), support, ()) is None


def _plate_across(model, height, x, y, half=0.5):
    points = [model.add_point(x + a * half, y + b * half, height) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return model.add_plate(points)


@pytest.mark.parametrize("short, refused", [(1.3e-7, True), (2.0e-8, True), (1e-3, False), (0.0, False)])
def test_the_station_of_another_face_between_contact_and_end_refuses(short, refused):
    model, member, line, support = _arm()
    plate = _plate_across(model, line.end[2] - short, line.end[0], line.end[1])
    if refused:
        with pytest.raises(R4MemberSupportRefusal, match=rf"face:{plate} meets the member between"):
            _plan(model, member)
        found = survey_intersections(model, [model.handle("face", face) for face in model.faces]
                                     + [model.handle("member", member)],
                                     policy=IntersectionBatchPolicy(member_face_connections=True))
        assert any("between the two" in item.reason for item in found.refused)
        assert [contact.face_id for contact in found.contacts] == [plate]
        return
    contacts = {contact.face_id: contact for contact in _plan(model, member).contacts}
    assert contacts.pop(plate).stands_for_distance == 0
    (contact,) = contacts.values()
    assert contact.stands_for_distance > 0


def test_another_member_between_contact_and_end_refuses():
    model, member, line, _ = _arm()
    x, y, z = line.end
    other = model.add_member([model.add_line(model.add_point(x - 1, y, z - 1.3e-7), model.add_point(x + 1, y, z - 1.3e-7))])
    with pytest.raises(R4MemberSupportRefusal, match="edge:.* meets the member between"):
        _plan(model, member, other)


@pytest.mark.parametrize("rims", [dict(below=1.3e-7 * math.sqrt(0.5)),            # the end is on the face, the contact not
                                  dict(below=5e-9 * math.sqrt(0.5)),              # so too, five tolerances before the end
                                  dict(above=-1.3e-7 * math.sqrt(0.5)),           # the contact is on the face, the end not
                                  dict(below=1.3e-7 * math.sqrt(0.5), above=0.0)])  # ends on an edge, but crosses another
def test_an_edge_of_the_face_between_contact_and_end_refuses(rims):
    line, support = LinePath(*ARM), _column(*COLUMN)
    model, member = _patched(line, support, **rims)
    with pytest.raises(R4MemberSupportRefusal):
        _plan(model, member)


@pytest.mark.parametrize("before", [1.1e-9, 1.3e-9, 2e-9, 3.9e-9])
def test_an_edge_crossed_more_than_the_tolerance_before_the_end_refuses(before):
    # the end is on the face; for the first two it is also within the tolerance of the rim that the member crosses
    line, support = LinePath(*ARM), _column(*COLUMN)
    model, member = _patched(line, support, below=before * math.sqrt(0.5))
    error, found = _plan_and_survey(model, member)
    assert isinstance(error, R4MemberSupportRefusal)
    assert not found.contacts and [item.operands for item in found.refused] == [(("member", member), ("face", *model.faces))]


@pytest.mark.parametrize("rim, stands", [(2.0 ** -32, False), (2.0 ** -32 + 1e-10, False), (2.0 ** -32 - 5e-10, False),
                                         (-3.0, True)])
def test_an_edge_crossed_at_a_small_angle_before_the_end_refuses(rim, stands):
    # Both exact contacts and the end are on the face within the tolerance, and the line leaves the rim by 1.6 tolerances
    # only: in the first case it crosses the rim at the second contact, 13.35 micrometres before the end.
    radius, y = 4 + 2.0 ** -42, 4 - 2.0 ** -42
    line = LinePath((-30.1, y, -30.1 / 8192), (2.0 ** -16, y, 2.0 ** -29))
    support = _column((0.0, 0.0, -10.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), radius=radius, height=20.0)
    model, member = _patched(line, support, below=line.end[2] - rim)
    plan, found = _plan_and_survey(model, member)
    if stands:
        contact, = plan.contacts
        assert contact.stands_for_distance > 1.7e-5 and found.contacts == plan.contacts
        return
    assert isinstance(plan, R4MemberSupportRefusal)
    assert not found.contacts and [item.operands for item in found.refused] == [(("member", member), ("face", *model.faces))]


@pytest.mark.parametrize("lift, clear", [(0.0, True), (0.3, True), (0.8, False)])
def test_a_line_that_passes_over_an_edge_above_the_wall_crosses_it(lift, clear):
    # the ruled wall is level here: the line runs ``lift`` tolerances above it, square to the edge
    from anygeometry.member_arrangements import _crosses_not

    support = _column((0.0, 0.0, -10.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), height=20.0)
    height = RADIUS + lift * TOLERANCE
    ring = EllipticArc((0.0, 0.0, 0.0), (RADIUS, 0.0, 0.0), (0.0, RADIUS, 0.0), -0.25, 0.5)
    over = LinePath((height, 0.0, -2e-9), (height, 0.0, 1e-9))
    assert not _crosses_not(over, ring, support, 0.0)
    # beside it: proved only where the distance along the wall is more than the height
    beside = LinePath((height, 0.0, 0.5e-9), (height, 0.0, 3e-9))
    assert _crosses_not(beside, ring, support, 0.0)
    assert _crosses_not(beside, ring, support, 0.7 * TOLERANCE) == (not clear)


def test_the_one_exception_a_member_that_ends_on_an_edge_with_its_contact_past_it():
    # As the arms of the tripod at the mitre of two columns: the face begins at the end of the member and goes on from
    # there, so none of it is between the exact contact and the end.
    line, support = LinePath(*ARM), _column(*COLUMN)
    model, member = _patched(line, support, below=0.0)
    contact = _only_end(_plan(model, member), line, support)
    assert 2.6e-7 < contact.stands_for_distance < 2.8e-7


@pytest.mark.parametrize("units, metres", [("m", 1), ("mm", 0.001), ("cm", 0.01), ("in", 0.0254), ("ft", 0.3048)])
def test_the_distance_is_in_metres_whatever_the_units_of_the_model(units, metres):
    model, member, line, support = _case(6)
    model.set_document_settings(units=units)
    contact, = _plan(model, member).contacts
    exact = _farthest(line, support)                       # in the units of the model
    assert 0 <= Decimal(contact.contact_distances[0]) - exact <= exact * Decimal("1e-15")
    exact *= Decimal(str(metres))
    assert 0 <= Decimal(contact.stands_for_distance) - exact <= exact * Decimal("1e-15")


def _two_columns(shift):
    """The arm with its patch, and a copy of that patch ``shift`` metres towards the end of the arm (the finding of
    review round 1). Their faces are not connected to each other. ``(model, member, first face, second face, the
    distances of their exact contacts from the end)``"""
    model, member, line, support = _arm()
    first, = model.faces
    moved = _column(tuple(np.asarray(support.origin) + (0.0, 0.0, shift)), support.axis, support.radial_direction)
    copy, _ = _patched(line, moved)
    corners = {vertex: model.add_point(*copy.vertex_position(vertex))
               for edge in list(copy.edges.values())[1:] for vertex in (edge.start, edge.end)}
    edges = {edge.id: model.add_curve(corners[edge.start], corners[edge.end], edge.curve) if type(edge.curve) is EllipticArc
             else model.add_line(corners[edge.start], corners[edge.end]) for edge in list(copy.edges.values())[1:]}
    face, = copy.faces.values()
    second = model.add_face([edges[use.edge] for use in face.loop], corners=(0, 1, 2, 3), surface=moved)
    return model, member, first, second, (_farthest(line, support), _farthest(line, moved))


def _plan_and_survey(model, *members, **options):
    """The plan or its refusal, and the survey, without connections between faces."""
    policy = IntersectionBatchPolicy(face_connections=False, member_face_connections=True, **options)
    operands = [*(model.handle("face", face) for face in model.faces), *(model.handle("member", item) for item in members)]
    found = survey_intersections(model, operands, policy=policy)
    try:
        return plan_intersections(model, operands, policy=policy), found
    except GeometryError as error:
        return error, found


def test_the_replaced_contact_of_another_face_between_contact_and_end_refuses():
    model, member, first, second, distances = _two_columns(1.3e-7)
    assert abs(distances[0] - Decimal("2.69e-7")) < Decimal("1e-9") and abs(distances[1] - Decimal("1.39e-7")) < Decimal("1e-9")
    error, found = _plan_and_survey(model, member)
    assert isinstance(error, R4MemberSupportRefusal)
    assert f"contact with face:{first} " in str(error) and f"face:{second} meets the member between the two" in str(error)
    assert [contact.face_id for contact in found.contacts] == [second]
    (refused,) = found.refused
    assert refused.operands == (("member", member), ("face", first)) and refused.reason == str(error)


@pytest.mark.parametrize("shift", [0.0, 3e-10])
def test_contacts_within_the_tolerance_of_each_other_are_one_and_go_to_the_end_together(shift):
    # as of two patches of one column that meet where the arm of the tripod ends
    model, member, first, second, distances = _two_columns(shift)
    assert abs(distances[0] - distances[1]) < Decimal(TOLERANCE)
    plan, found = _plan_and_survey(model, member)
    assert [(contact.face_id, contact.member_parameters) for contact in plan.contacts] == [
        (face, ((member, 1.0),)) for face in (first, second)]
    assert found.contacts == plan.contacts and not found.refused


def test_the_survey_refuses_the_end_where_another_beam_meets_it_before():
    model, member, line, _ = _arm()
    x, y, z = line.end
    other = model.add_member([model.add_line(model.add_point(x - 1, y, z - 1.3e-7), model.add_point(x + 1, y, z - 1.3e-7))])
    error, found = _plan_and_survey(model, member, other, member_connections=True)
    assert "edge:" in str(error).split("but")[1]
    assert member not in {item for contact in found.contacts for item, _ in contact.member_parameters}
    (refused,) = (item for item in found.refused if ("member", member) in item.operands)
    assert refused.reason == str(error)


def test_a_beam_that_divides_the_member_on_a_face_refuses_in_the_plan_and_in_the_survey():
    # Beams are not connected to each other here. Both lie on one plate, whose arrangement divides them where they cross.
    model, member, line, support = _arm()
    column, = model.faces
    x, y, z = line.end
    away = np.asarray(line.end) - np.asarray(support.origin)
    out = away - float(away @ np.asarray(support.axis)) * np.asarray(support.axis)
    out = np.array((out[0], out[1], 0.0)) / math.hypot(out[0], out[1])
    model.add_plate([model.add_point(x + a * out[0], y + a * out[1], z + h) for a, h in ((-2, -3), (2, -3), (2, 1), (-2, 1))])
    other = model.add_member([model.add_line(*(model.add_point(x + a * out[0], y + a * out[1], z - 1.3e-7) for a in (-1, 1)))])
    error, found = _plan_and_survey(model, member, other)
    assert isinstance(error, R4MemberSupportRefusal) and "meets the member between the two" in str(error)
    assert (member, 1.0) not in [item for contact in found.contacts for item in contact.member_parameters]
    assert [item.reason for item in found.refused if ("member", member) in item.operands] == [str(error)]
    # the other beam goes through the column: its arrangement is there, and is the one without the end that was left out
    _, alone = _plan_and_survey(model, other)
    (kept,), (same,) = ([item for item in survey.arrangements if item.face_id == column] for survey in (found, alone))
    assert repr(kept) == repr(same)


@pytest.mark.parametrize("beyond", [5e-10, -5e-10])
def test_a_plate_within_the_tolerance_of_the_exact_contact_is_at_that_contact_and_refuses(beyond):
    # on either side of it: the plate divides the member at the station of the contact, so that is not at the end
    model, member, line, support = _arm()
    plate = _plate_across(model, line.end[2] - float(_farthest(line, support)) - beyond, line.end[0], line.end[1])
    with pytest.raises(R4MemberSupportRefusal, match=rf"face:{plate} meets the member between"):
        _plan(model, member)


@pytest.mark.parametrize("short, refused", [(1.3e-7, True), (2.0e-8, True), (1e-3, False)])
def test_the_approximate_hit_of_a_warped_plate_counts_in_the_survey(short, refused):
    model, member, line, _ = _arm()
    column, = model.faces
    x, y, z = line.end
    corners = [model.add_point(x + a / 2, y + b / 2, z - short + 0.01 * a * b) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    plate = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])])
    error, found = _plan_and_survey(model, member)
    assert isinstance(error, GeometryError)                   # the plan has no warped plates
    assert [contact.face_id for contact in found.contacts] == ([plate] if refused else [column, plate])
    assert found.approximate
    reasons = [item.reason for item in found.refused if item.operands == (("member", member), ("face", column))]
    assert len(reasons) == refused and all(f"face:{plate} meets the member between the two" in item for item in reasons)


def test_a_patch_elsewhere_on_the_same_support_has_no_contact():
    line, support = LinePath(*ARM), _column(*COLUMN)
    model, member = _patched(line, support, below=-0.05)
    assert _plan(model, member).contacts == ()


def test_a_node_between_two_edges_of_the_member_is_not_its_end():
    line, support = LinePath(*ARM), _column(*COLUMN)
    model, _ = _patched(line, support)
    edge, = (edge.id for edge in model.edges.values() if tuple(model.vertex_position(edge.end)) == line.end)
    x, y, z = line.end
    member = model.add_member([edge, model.add_line(model.edges[edge].end, model.add_point(x + 1.0, y - 3.0, z))])
    with pytest.raises(R4MemberSupportRefusal, match=f"member:{member} touches face:.* from a node between"):
        _plan(model, member)


def test_the_survey_and_the_reuse_store_have_the_contact_of_the_plan():
    model, member, _, _ = _arm()
    plan = _plan(model, member)
    store = IntersectionReuse()
    for _ in range(2):
        again = _plan(model, member, reuse=store)
        assert again.contacts == plan.contacts and again.content_checksum == plan.content_checksum
    found = survey_intersections(model, plan.operands, policy=plan.policy)
    assert found.contacts == plan.contacts and not found.refused


@pytest.mark.parametrize("units, stands", [("m", True), ("yard", False)])
def test_the_steps_shared_between_processes_give_the_same_answer(units, stands):
    from anygeometry import share_intersection_steps

    model, member, _, _ = _arm()
    model.set_document_settings(units=units)
    operands = [*(model.handle("face", face) for face in model.faces), model.handle("member", member)]
    store = IntersectionReuse()
    for stage in ("crossings", "arrangements"):
        share_intersection_steps(model, operands, policy=IntersectionBatchPolicy(member_face_connections=True), reuse=store,
                                 stage=stage, share=lambda keys: keys)
    if stands:
        assert _plan(model, member, reuse=store).content_checksum == _plan(model, member).content_checksum
    else:
        with pytest.raises(R4MemberSupportRefusal):
            _plan(model, member, reuse=store)


def test_the_plan_is_applied_without_a_stub():
    from anygeometry import apply_intersections

    model, member, line, _ = _arm()
    plan = _plan(model, member)
    apply_intersections(model, plan, policy=plan.policy)
    uses = [model.member_edge_uses[use] for use in model.members[member].edge_use_ids]
    assert len(uses) == 1
    assert tuple(model.vertex_position(model.edges[uses[0].edge_id].end)) == line.end


def test_ordinary_contacts_keep_their_definition_and_the_codec_refuses_the_new_kind():
    from dataclasses import fields

    from anygeometry.member_arrangements import MemberEndContact
    from anygeometry.plan_adoption import PlanAdoptionRefused, encode_intersection_plan

    assert [item.name for item in fields(MemberPointContact)] == [
        "face_id", "position", "member_parameters", "edge_ids", "world_tolerance"]
    model, member, _, _ = _case()
    encode_intersection_plan(_plan(model, member))
    model, member, _, _ = _arm()
    plan = _plan(model, member)
    assert type(plan.contacts[0]) is MemberEndContact
    with pytest.raises(PlanAdoptionRefused, match="MemberEndContact"):
        encode_intersection_plan(plan)


def test_with_an_r4_context_on_the_refusal_stands():
    from anygeometry.r4_trim_membership import experimental_trim_membership

    line, support = LinePath(*ARM), _column(*COLUMN)
    with experimental_trim_membership():
        assert _stands(line, support, ()) is None


def test_a_cancellation_is_never_swallowed(monkeypatch):
    import anygeometry.r4_legacy_member_support as module

    monkeypatch.setattr(module, "OFF_POLL_STRIDE", 1)
    model, member, _, _ = _arm()
    policy = IntersectionBatchPolicy(member_face_connections=True)
    operands = (*[model.handle("face", face) for face in model.faces], model.handle("member", member))
    from anygeometry import member_arrangements

    polls, inside = [0], [0]
    original = member_arrangements._face_hits

    def total():
        polls[0] += 1

    domains = []
    monkeypatch.setattr(member_arrangements, "_face_hits",
                        lambda *args, **kwargs: domains.append(args) or original(*args, **kwargs))
    plan_intersections(model, operands, policy=policy)
    (curve, domain, tolerance, _check), = domains
    original(curve, domain, tolerance, total)
    assert polls[0] > 3
    for stop in range(1, polls[0] + 1):
        inside[0] = 0

        def check():
            inside[0] += 1
            if inside[0] == stop:
                raise R4MemberSupportRefusal("caller cancelled")

        with pytest.raises(R4MemberSupportRefusal, match="caller cancelled"):
            original(curve, domain, tolerance, check)


# Review of a414568f: the application of the plan never divides the member's edge between the contact and the end.

def _beside_a_plate(short=None):
    """The beam is also the side of a plate, and a beam on that plate ends on it ``short`` below its end."""
    model, member, line, _ = _case(end=1e-5)
    edge, = (model.member_edge_uses[use].edge_id for use in model.members[member].edge_use_ids)
    (x, y, low), (_, _, high) = line.start, line.end
    first, second = model.edges[edge].start, model.edges[edge].end
    above, below = model.add_point(x, y + 2, high), model.add_point(x, y + 2, low)
    plate = model.add_face([edge, model.add_line(second, above), model.add_line(above, below), model.add_line(below, first)])
    if short is None:
        return model, plate, (member,)
    other = model.add_member([model.add_line(model.add_point(x, y, high - short), model.add_point(x, y + 1, high - short))])
    return model, plate, (member, other)


@pytest.mark.parametrize("short", [5e-6, 2e-7, 1e-5])
def test_the_side_of_a_plate_divided_between_contact_and_end_refuses(short):
    model, plate, members = _beside_a_plate(short)
    error, found = _plan_and_survey(model, *members, member_connections=False)
    assert isinstance(error, R4MemberSupportRefusal) and f"face:{plate} meets the member between the two" in str(error)
    assert str(error) in [item.reason for item in found.refused]
    assert not any(contact.stands_for_distance for contact in found.contacts)


@pytest.mark.parametrize("short, pieces", [(None, 1), (1e-3, 2)])
def test_a_beam_that_is_the_side_of_a_plate_keeps_its_end(short, pieces):
    # as the arms of the tripod, which are sides of its webs
    from anygeometry import apply_intersections

    model, _, members = _beside_a_plate(short)
    plan, found = _plan_and_survey(model, *members, member_connections=False)
    assert sum(contact.stands_for_distance > 0 for contact in plan.contacts) == 1
    assert [contact for contact in found.contacts if contact.stands_for_distance] == [
        contact for contact in plan.contacts if contact.stands_for_distance]
    apply_intersections(model, plan, policy=plan.policy)
    assert len(model.members[members[0]].edge_use_ids) == pieces


def _coarse(short):
    """A long column with a tolerance of 1.06 micrometres, the beam with one of 0.195, and a plate across the beam."""
    _, _, line, support = _case(end=1e-5)
    support = _column(support.origin, support.axis, support.radial_direction, height=130.0)
    model, member = _patched(line, support, above=100.0)
    model.set_document_settings(tolerance=TolerancePolicy(relative_length=1e-8))
    if short is not None:
        _plate_across(model, line.end[2] - short, line.end[0], line.end[1])
    return model, member


@pytest.mark.parametrize("short, refused", [(5e-7, True), (2.5e-7, True), (1e-7, False), (0.0, False), (None, False)])
def test_a_station_is_the_end_only_within_the_tolerance_of_the_beam(short, refused):
    from anygeometry import apply_intersections

    model, member = _coarse(short)
    plan, found = _plan_and_survey(model, member)
    if refused:
        assert isinstance(plan, R4MemberSupportRefusal) and "meets the member between the two" in str(plan)
        assert str(plan) in [item.reason for item in found.refused]
        return
    contact, = (item for item in plan.contacts if item.stands_for_distance)
    axis, = plan.axes
    assert contact.world_tolerance > 5 * axis.world_tolerance and not found.refused
    if short:                                                  # the plate has to move to the end: refused with any beam
        return
    apply_intersections(model, plan, policy=plan.policy)
    assert len(model.members[member].edge_use_ids) == 1


def test_a_path_of_the_edge_counts_without_a_member_or_a_station_of_the_axis():
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.member_arrangements import require_clear_ends

    model, member, line, _ = _case(end=1e-5)
    plan = _plan(model, member)
    edge = plan.axes[0].edge_id
    x, y, z = line.end
    fine = TOLERANCE / 2                                       # a face with a tolerance below that of the axis
    for short, source, tolerance, refused in (
            (5e-6, edge, TOLERANCE, True), (5e-6, edge + 1000, TOLERANCE, False), (1e-3, edge, TOLERANCE, False),
            (0.0, edge, TOLERANCE, False), (0.7e-9, edge, TOLERANCE, False), (0.7e-9, edge, fine, True)):
        paths = [(7, (ArrangementPath(LinePath(line.start, (x, y, z - short)), source),), tolerance)]
        if refused:
            with pytest.raises(R4MemberSupportRefusal, match="meets the member between the two"):
                require_clear_ends(plan.axes, plan.contacts, paths, fine)
        else:
            require_clear_ends(plan.axes, plan.contacts, paths, fine)


# The units of the model are those at the start of the request, whatever a callback does to them.

def test_a_shared_step_is_calculated_in_the_units_of_its_key():
    from anygeometry import share_intersection_steps

    _, _, line, support = _case(6, end=1.5e-4)                 # over 0.1 mm in metres, not in millimetres
    model, member = _patched(line, support, below=-0.05)
    operands = [*(model.handle("face", face) for face in model.faces), model.handle("member", member)]
    store = IntersectionReuse()

    def share(keys):
        model.set_document_settings(units="mm")
        return list(keys)

    try:
        share_intersection_steps(model, operands, policy=IntersectionBatchPolicy(member_face_connections=True), reuse=store,
                                 stage="crossings", share=share)
    except GeometryError:
        pass                                                   # the model changed: also an answer
    model.set_document_settings(units="m")
    for options in ({}, {"reuse": store}):
        with pytest.raises(R4MemberSupportRefusal):
            _plan(model, member, **options)


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("call", [plan_intersections, survey_intersections])
def test_units_changed_by_any_poll_give_a_geometry_error(call, stored):
    def attempt(stop):
        model, member, _, _ = _arm()
        polls = [0]

        def poll():
            polls[0] += 1
            if polls[0] == stop:
                model.set_document_settings(units="yard")
            return False

        operands = [*(model.handle("face", face) for face in model.faces), model.handle("member", member)]
        policy = IntersectionBatchPolicy(member_face_connections=True, cancellation_check=poll)
        options = {"reuse": IntersectionReuse()} if stored else {}
        return polls, model.revision, lambda: call(model, operands, policy=policy, **options)

    polls, _, run = attempt(0)
    run()
    total, refused = polls[0], 0
    assert total > 4
    stops = sorted({1, 2, 4, 5, total, *range(7, total, max(1, total // 7))})
    for stop in stops:
        _, revision, run = attempt(stop)
        try:
            result = run()
        except GeometryError:
            refused += 1
        else:                                                  # after the last look at the model: the result is stale
            assert result.revision == revision
    assert refused > len(stops) / 2


# Candidate review round 2: the end is attached when the plan is applied, and no edit of the model is missed.

def _applied_cases():
    """``(name, accepted, model, member)`` of the end cases above; ``accepted`` is ``None`` where another test says it."""
    for name, case in {"arm": {}, "rim at the end": dict(below=0.0), "wide": dict(width=0.1, above=2.0)}.items():
        yield name, True, *_patched(LinePath(*ARM), _column(*COLUMN), **case)
    line = LinePath(*reversed(ARM))
    yield "reversed", True, *_patched(line, _column(*COLUMN), at=line.start)
    for degrees, shift in ((6, (0.0, 0.0, 0.0)), (6, (100.0, -37.3, 12.1)), (135, (0.0, 0.0, 0.0)),
                           (90, (100.0, -37.3, 12.1)), (180, (100.0, -37.3, 12.1))):
        yield f"turned {degrees} {shift}", True, *_case(degrees, shift)[:2]
    for end in (1e-6, 1e-5, 9e-5):
        for degrees in (0, 6):
            yield f"end {end} {degrees}", True, *_case(degrees, end=end)[:2]
    for degrees in (0, 6):
        for tolerances in (0.5, 0.99):
            yield f"fine {degrees} {tolerances}", True, *_fine_case(degrees, end=_past(tolerances))[:2]
    for units in ("mm", "cm", "in", "ft"):
        model, member, _, _ = _case(6)
        model.set_document_settings(units=units)
        yield units, True, model, member
    for shift in (0.0, 3e-10):
        yield f"two columns {shift}", True, *_two_columns(shift)[:2]
    for short in (None, 1e-3):
        model, _, members = _beside_a_plate(short)
        yield f"side of a plate {short}", True, model, members[0]
    yield "coarse", True, *_coarse(None)
    # the tolerance of the pair is 0.39 nm, that of the face 0.22 nm and smaller patches less: the end is 0.34 nm off the
    # surface for 9e-5 m, and in between the two where the last accepted case is
    for end in (5e-5, 6e-5, 7e-5, 7.3e-5, 8e-5, 9e-5):
        for relative in (1e-11, 2e-11, 4e-11):
            model, member, _, _ = _case(6, end=end)
            model.set_document_settings(tolerance=TolerancePolicy(length=1e-10, relative_length=relative))
            yield f"fine face {end} {relative}", None, model, member


APPLIED = [item[0] for item in _applied_cases()]


@pytest.mark.parametrize("name", APPLIED)
def test_every_accepted_end_is_attached_to_the_face_when_the_plan_is_applied(name):
    from anygeometry import apply_intersections
    from anygeometry.entities import EntityRef

    accepted, model, member = next(item[1:] for item in _applied_cases() if item[0] == name)
    error, found = _plan_and_survey(model, member)
    if isinstance(error, Exception):
        assert accepted is None and isinstance(error, R4MemberSupportRefusal)
        assert not found.contacts and str(error) in [item.reason for item in found.refused]
        return
    ends = [contact for contact in error.contacts if contact.stands_for_distance]
    assert ends and [contact for contact in found.contacts if contact.stands_for_distance] == ends
    apply_intersections(model, error, policy=error.policy)
    for contact in ends:
        ((_, parameter),) = contact.member_parameters
        uses = [model.member_edge_uses[use] for use in model.members[member].edge_use_ids]
        edge = model.edges[uses[-1 if parameter else 0].edge_id]
        tip = edge.end if parameter else edge.start
        assert math.dist(model.vertex_position(tip), contact.position) <= contact.world_tolerance
        incident = {face for item in model.edges_using_vertex(tip) for face in model.faces_using_edge(item)}
        children = {ref.id for ref in model.resolve_ref(EntityRef("face", contact.face_id))}
        assert incident & children
        assert any(item.member_id == member and item.target_id in children for item in model.attachments.values())
    assert model.junctions


@pytest.mark.parametrize("stored", [False, True])
def test_an_end_within_the_tolerance_of_the_pair_but_not_of_the_face_refuses(stored):
    model, member, _, _ = _case(6, end=9e-5)
    model.set_document_settings(tolerance=TolerancePolicy(length=1e-10, relative_length=2e-11))
    with pytest.raises(R4MemberSupportRefusal, match="would not be attached"):
        _plan(model, member, **({"reuse": IntersectionReuse()} if stored else {}))
    _, found = _plan_and_survey(model, member)
    assert not found.contacts and "would not be attached" in found.refused[0].reason
    assert not found.arrangements                              # no seam is left of the point that was taken out


def _request(call, model, members, poll, **options):
    operands = [*(model.handle("face", face) for face in model.faces), *(model.handle("member", item) for item in members)]
    policy = IntersectionBatchPolicy(member_face_connections=True, cancellation_check=poll)
    return call(model, operands, policy=policy, **options)


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("call", [plan_intersections, survey_intersections])
def test_an_edit_that_is_rolled_back_during_the_request_refuses(call, stored):
    # A second member goes on from the end, so the end is a node: only while the edit is open it is not one.
    def attempt(start, stop):
        model, member, line, _ = _arm()
        edge, = (model.member_edge_uses[use].edge_id for use in model.members[member].edge_use_ids)
        x, y, z = line.end
        chosen = model.add_member([edge, model.add_line(model.edges[edge].end, model.add_point(x + 1, y - 3, z))])
        polls, opened = [0], []

        def poll():
            polls[0] += 1
            if polls[0] == start:
                opened.append(model.transaction())
                opened[0].__enter__()
                model.remove_member(chosen)
            if polls[0] == stop and opened:
                try:
                    raise RuntimeError("rolled back")
                except RuntimeError as error:
                    opened[0].__exit__(type(error), error, error.__traceback__)
            return False

        before = model.revision
        try:
            return polls, _request(call, model, (member,), poll, **({"reuse": IntersectionReuse()} if stored else {}))
        finally:
            if opened and model._transaction_journal is not None:
                opened[0].__exit__(RuntimeError, RuntimeError(), None)
            assert model.revision == before and chosen in model.members

    def outcome(start, stop):
        try:
            return attempt(start, stop)[1]
        except GeometryError as error:
            return error

    quiet = outcome(0, 0)
    assert isinstance(quiet, R4MemberSupportRefusal) or quiet.refused and not quiet.contacts
    for start in (1, 2, *range(5, 440, 29), *range(412, 424)):
        found = outcome(start, start + 1)
        assert isinstance(found, GeometryError) or not found.contacts, start


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("call", [plan_intersections, survey_intersections])
def test_an_edge_removed_during_the_request_gives_a_geometry_error(call, stored):
    def attempt(stop):
        model, member, _, _ = _arm()
        edge, = (model.member_edge_uses[use].edge_id for use in model.members[member].edge_use_ids)
        polls = [0]

        def poll():
            polls[0] += 1
            if polls[0] == stop:
                model.remove_member(member)
                model.remove_edge(edge)
            return False

        return polls, model, lambda: _request(call, model, (member,), poll, **({"reuse": IntersectionReuse()} if stored else {}))

    polls, _, run = attempt(0)
    run()
    total = polls[0]
    refused = 0
    for stop in sorted({*range(1, 8), total - 1, total, *range(8, total, max(1, total // 12))}):
        _, model, run = attempt(stop)
        revision = model.revision
        try:
            result = run()
        except GeometryError:
            refused += 1
        else:                                                  # after the last look at the model: the result is stale
            assert result.revision == revision
    assert refused > 10


@pytest.mark.parametrize("call", [plan_intersections, survey_intersections])
def test_an_edit_rolled_back_during_a_request_without_such_an_end_changes_nothing(call):
    from test_member_tangent_beam_end import AT_THE_END

    def run(stop):
        model, member, _, _ = _case(**AT_THE_END[0])
        polls = [0]

        def poll():
            polls[0] += 1
            if polls[0] == stop:
                with pytest.raises(RuntimeError), model.transaction():
                    model.remove_member(member)
                    raise RuntimeError
            return False

        result = _request(call, model, (member,), poll)
        assert polls[0] >= stop and not any(contact.stands_for_distance for contact in result.contacts)
        return [(contact.face_id, contact.position, contact.member_parameters) for contact in result.contacts]

    assert run(1) == run(3) == run(0)


def test_the_qualified_planner_checks_the_methods_that_note_an_edit():
    from anygeometry import _planning_manifest as manifest

    edge = ("anygeometry.batch_intersections._plan_intersections", "model", "_noting_edits")
    assert edge in manifest._ROLE_MODEL_CALLER_EDGES["host"]
    assert {"_noting_edits", "_noted_edits"} <= manifest.operation_methods(GeometryModel, "host")
    manifest.verify_operation_registry("host")


PARALLEL_PLAN = """
import json, os, pathlib, sys
from anygeometry import batch_intersections as batch, _planning_host as host
from anygeometry.serialization import from_dict, to_dict
document = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
policy = batch.IntersectionBatchPolicy(member_face_connections=True)
def applied(plan):
    model = from_dict(document)
    batch.apply_intersections(model, plan, policy=policy)
    return plan.content_checksum, to_dict(model)['checksum']['value']
def plan(**control):
    model = from_dict(document)
    operands = [model.handle(kind, item) for kind, items in (('face', model.faces), ('member', model.members)) for item in items]
    return batch.plan_intersections(model, operands, policy=policy, **control)
os.environ['ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING'] = '0'
serial = plan()
expected = applied(serial)
os.environ['ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING'] = '1'
control = host.StageControl(pathlib.Path(sys.argv[1]), expected_ci=expected, observed_ci=applied, workers=2,
                            reuse_workers=sys.argv[3] == 'session')
result = plan(_parallel_control=control)
print(json.dumps([control.mode, control.decline_reason, control.ci_verified, applied(result) == expected,
                  result.contacts == serial.contacts, [type(item).__name__ for item in result.contacts]]))
"""


@windows_owned_test
@numpy_profile_test
@pytest.mark.parametrize("workers", ["per stage", "session"])
def test_the_parallel_planner_gives_the_serial_plan_for_an_end_that_stands_for_a_contact(tmp_path, workers):
    """New workers for each stage do run. Those kept for a session decline every line on a cylinder (2027-01-01, as before
    this rule): their first tasks load more modules. Then the plan is made serially, to the same result."""
    import json
    from anygeometry import to_dict
    from test_planning_special_route_modules import LOAD_ALL, fresh

    (tmp_path / "model.json").write_text(json.dumps(to_dict(_arm()[0])), encoding="utf-8")
    mode, reason, verified, *same, kinds = fresh(LOAD_ALL + PARALLEL_PLAN, tmp_path / "parallel", tmp_path / "model.json", workers)
    assert same == [True, True] and kinds == ["MemberEndContact"]
    assert (mode, reason, verified) == ("parallel", None, True) or (
        workers == "session" and mode == "serial" and "module closure/binding changed" in reason)


@windows_owned_test
@numpy_profile_test
def test_the_opt_in_parallel_planner_gives_the_serial_plan_for_an_end_that_stands_for_a_contact(monkeypatch, tmp_path):
    # its samples are checked after the plan is made, with the poll of the request
    from anygeometry.runtime_diagnostics import collect_runtime_records
    from anygeometry.serialization import from_dict, to_dict

    document, plans = to_dict(_arm()[0]), []
    for parallel in (False, True):
        model = from_dict(document)
        if parallel:
            monkeypatch.setenv("ANYGEOMETRY_PLANNING_SCRATCH_ROOT", str(tmp_path / "planning"))
            monkeypatch.setenv("ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING", "1")
        with collect_runtime_records() as records:
            plans.append(_plan(model, *model.members))
    assert [row["disposition"] for row in records["parallel_planning"]] == ["parallel"]
    assert plans[0].contacts == plans[1].contacts and plans[0].content_checksum == plans[1].content_checksum
    assert plans[1].contacts[0].stands_for_distance > 0


def test_the_note_of_edits_can_be_asked_after_its_end():
    model, member, _, _ = _arm()

    def undone():
        with pytest.raises(RuntimeError), model.transaction():
            model.remove_member(member)
            raise RuntimeError

    with model._noting_edits() as edited:
        assert not edited()
    assert not edited()
    model.add_point(1.0, 2.0, 3.0)
    assert edited()
    with model._noting_edits() as edited:
        undone()
        assert edited()
    assert edited()


@pytest.mark.parametrize("far, below", [(420.0, 1.00002e-9 / math.sqrt(1.25)), (240.0, 1.45854e-9)])
def test_rounding_of_the_checked_stretch_does_not_hide_a_crossing(far, below):
    # the rim is crossed beyond the tolerance by less than the checked chord loses when its ends are rounded: at the
    # end nearest the member's end, and at the end nearest the far contact
    y = -2.0 ** -62
    line = LinePath((-far, y, -2 * far), (4e-10, y, 8e-10))
    support = _column((0.0, -0.25, -0.5), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), radius=0.25, height=1.0)
    model, member = _patched(line, support, below=below, above=0.2)
    error, found = _plan_and_survey(model, member)
    assert isinstance(error, R4MemberSupportRefusal)
    assert not found.contacts


def test_sideways_rounding_of_the_checked_stretch_does_not_hide_a_crossing():
    y = -2.0 ** -62
    line = LinePath((-420.056, y, 559.9580000000001), (6e-10, y, -8.000000000000001e-10))
    support = _column((-0.4, -0.25, -0.3), (0.8, 0.0, 0.6), (0.6, 0.0, -0.8), radius=0.25, height=1.0)
    model, member = _patched(line, support, below=1.24e-13, above=0.2)
    error, found = _plan_and_survey(model, member)
    assert isinstance(error, R4MemberSupportRefusal)
    assert not found.contacts


def test_coordinates_too_coarse_for_the_proof_are_refused_by_type():
    z = 1100000.0
    line = LinePath((-0.1, 0.0, z), (1e-18, 0.0, z))
    support = _column((0.0, -0.25, z - 0.5), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), radius=0.25, height=1.0)
    model, member = _patched(line, support, below=0.2, above=0.2)
    error, found = _plan_and_survey(model, member)
    assert isinstance(error, GeometryError)
    assert not found.contacts


def test_an_edit_rolled_back_before_the_second_attempt_with_closed_cuts_refuses():
    # A dome under a deck is planned with closed cuts, after a first attempt that refuses.
    from closed_ring_models import deck, dome

    model, member, _, _ = _case(end=1e-6)
    dome(model, corner=(20.0, 20.0))
    deck(model, low=(19.0, 19.0), high=(25.0, 25.0))
    polls = [0]

    def poll():
        polls[0] += 1
        if polls[0] == 1:
            with pytest.raises(RuntimeError), model.transaction():
                model.remove_member(member)
                raise RuntimeError("rolled back")
        return False

    with pytest.raises(GeometryError, match="geometry changed during intersection planning"):
        _request(plan_intersections, model, [member], poll)
