"""A curve at the sides of a flat plate: what is within tolerance of the closed material in space is a contact.

The trim of a face knows no tolerance, so a curve that ends exactly on a side, or goes through the plane just beside
it, used to be a contact or certified clear as the rounding of its foot fell (owner decision 287).
"""

import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import Cylinder, GeometryModel, Plane
from anygeometry.entities import OrientedEdge
from anygeometry.errors import GeometryError
from anygeometry.intersections import IntersectionKind, apply_imprint, plan_imprint, query_intersection

TOLERANCE = 1e-8                        # the default surface residual
HALF = math.sqrt(0.5)
OUTER = ((0, 0), (2, 0), (2, 3), (1.4, 3), (1.4, 2.5), (1.2, 2.5), (1.2, 3), (0, 3))
HOLE = ((0.5, 0.5), (0.5, 0.8), (0.8, 0.8), (0.8, 0.5))
# A place on the rim, and the direction away from the material there: one step along it is one step from the nearest side.
SIDES = {
    "low side": ((0.7, 0), (0, -1)), "right side": ((2, 1.1), (1, 0)), "top side": ((0.3, 3), (0, 1)),
    "left side": ((0, 1.3), (-1, 0)), "hole": ((0.8, 0.63), (-1, 0)), "hole, low": ((0.61, 0.5), (0, 1)),
    "notch": ((1.4, 2.7), (-1, 0)), "notch, bottom": ((1.31, 2.5), (0, 1)),
}
CORNERS = {
    "corner": ((2, 0), (HALF, -HALF)), "far corner": ((0, 3), (-HALF, HALF)), "hole corner": ((0.5, 0.5), (1, 1)),
    "notch corner": ((1.2, 2.5), (1, 1)), "tooth": ((1.4, 3), (-HALF, HALF)),
}


def _plate(turn=0.0, origin=(0.0, 0.0, 0.0)):
    model = GeometryModel()
    c, s = math.cos(turn), math.sin(turn)
    rotation = np.array(((1, 0, 0), (0, c, -s), (0, s, c))) @ np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))

    def place(point):
        return model.add_point(*map(float, rotation @ np.array(point, float) + origin))

    def ring(points):
        items = [place((*point, 0)) for point in points]
        return [model.add_line(one, other) for one, other in zip(items, items[1:] + items[:1])]

    face = model.add_face(ring(OUTER), surface=Plane(tuple(origin), tuple(2 * rotation[:, 0]), tuple(3 * rotation[:, 1])))
    hole = tuple(OrientedEdge(edge, True) for edge in ring(HOLE))
    model._put_entity("face", replace(model.faces[face], holes=(hole,)))
    return model, face, place


def _ask(points, back=False, turn=0.0, origin=(0.0, 0.0, 0.0), spline=False):
    model, face, place = _plate(turn, origin)
    at = [place(point) for point in (points[::-1] if back else points)]
    edge = model.add_spline(at[0], at[1:-1], at[-1]) if spline else model.add_arc(*at)
    result = query_intersection(model, ("edge", edge), ("face", face))
    return result, sorted(1 - item.first_parameter[0] if back else item.first_parameter[0]
                          for item in result.components if item.first_parameter)


def _rising(at, heading, slope, radius=1.5, sweep=1.0):
    """An arc from ``at`` (x, y, z) that sets out in direction ``heading`` at ``slope`` radians above the plate."""

    along = np.array((math.cos(heading) * math.cos(slope), math.sin(heading) * math.cos(slope), math.sin(slope)))
    up = np.array((-math.cos(heading) * math.sin(slope), -math.sin(heading) * math.sin(slope), math.cos(slope)))
    return [tuple(np.array(at, float) + radius * (math.sin(a) * along + (1 - math.cos(a)) * up))
            for a in (0, sweep / 2, sweep)]


def _beside(where, tolerances, height=0.0):
    (x, y), (across, along) = where
    away = tolerances * TOLERANCE
    return x + away * across, y + away * along, height * TOLERANCE


@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("turn", (0.0, 0.7))
@pytest.mark.parametrize("where", (*SIDES, *CORNERS))
def test_curve_that_ends_on_the_rim_has_its_contact(where, turn, back):
    for heading in (0.0, 0.4, 2.0, 3.5, 5.0):
        for slope in (0.0, 0.3, 1.5):
            points = _rising(_beside({**SIDES, **CORNERS}[where], 0), heading, slope)
            result, at = _ask(points, back, turn)
            # A tangent end can be listed twice, as anywhere on the plate.
            assert result.classified and {round(item, 6) for item in at} == {0}, (heading, slope)
    x, y = {**SIDES, **CORNERS}[where][0]
    for low in (0.0, 0.4):                                      # a spline, tangent to the plate or not
        result, at = _ask([(x, y, 0), (x + 0.4, y + 0.3, low), (x + 0.6, y + 1.0, 1)], back, turn, spline=True)
        assert result.classified and {round(item, 6) for item in at} == {0}


@pytest.mark.parametrize("origin", ((0.0, 0.0, 0.0), (3000.0, -7000.0, 5000.0)))
@pytest.mark.parametrize("where", (*SIDES, *CORNERS))
def test_end_beside_the_rim_is_judged_by_its_distance_in_space(where, origin):
    """Steep curves going away from the plate: only the end can be within tolerance."""

    place, (across, along) = {**SIDES, **CORNERS}[where]
    for tolerances, height, touching in (
            (0.5, 0, True), (0.95, 0, True), (1.05, 0, False), (1.5, 0, False), (3, 0, False),
            (0.6, 0.75, True), (0.8, 0.8, False), (0.95, 0.5, False)):
        at = _beside((place, (across, along)), tolerances, height)
        result, found = _ask(_rising(at, math.atan2(along, across), 1.2), origin=origin)
        assert result.classified and len(found) == touching, (tolerances, height)
        assert result.kind is not IntersectionKind.DISJOINT if touching else result.kind is IntersectionKind.DISJOINT


@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("where", SIDES)
def test_flat_end_beside_a_side_reaches_the_plate_further_on(where, back):
    """The end is 5 tolerances outside, less than the merge length; the curve rises 1e-8 only after 0.17 mm."""

    place, (across, along) = SIDES[where]
    at = _beside(SIDES[where], 5)
    result, found = _ask(_rising(at, math.atan2(-along, -across), 0.0), back)
    assert result.classified and len(found) == 1 and 0 < found[0] < 2e-4
    # In the other direction it goes away from the plate.
    result, found = _ask(_rising(at, math.atan2(along, across), 0.0), back)
    assert result.kind is IntersectionKind.DISJOINT


def test_flat_end_inside_a_side_is_not_lost_to_a_sample_beyond_it():
    """The nearest sample to the plane lies past the side: the curve dips by less than the tolerance there."""

    for inside in (1e-6, 1e-5, 1e-4):
        for slope in (-1e-5, -1e-6, 0.0, 1e-6):
            result, found = _ask(_rising((2 - inside, 1.1, 0), 0.0, slope, radius=100, sweep=0.5))
            assert result.classified and found and found[0] == pytest.approx(0, abs=1e-4), (inside, slope)


@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("where", SIDES)
def test_passage_beside_a_side_is_judged_by_its_distance_in_space(where, back):
    """The curve goes through the plane beside the side, so flat that it is still near the side when it gets there."""

    (x, y), (across, along) = SIDES[where]
    for slope in (1e-3, 1e-2, 0.3):
        for tolerances, touching in ((0, True), (0.5, True), (0.9, True), (1.1, False), (3, False)):
            away = tolerances * TOLERANCE / math.sin(slope)
            t = np.array((-1.0, 0.0, 1.0)) * 0.4                # an arc through the point (away, 0) at ``slope``
            radius = 8.0
            points = [(x + across * (away + radius * math.sin(a) * math.cos(slope) - radius * (1 - math.cos(a)) * math.sin(slope)),
                       y + along * (away + radius * math.sin(a) * math.cos(slope) - radius * (1 - math.cos(a)) * math.sin(slope)),
                       radius * math.sin(a) * math.sin(slope) + radius * (1 - math.cos(a)) * math.cos(slope)) for a in t]
            result, found = _ask(points, back)
            assert result.classified
            assert any(abs(item - 0.5) < 1e-3 for item in found) == touching, (slope, tolerances)


@pytest.mark.parametrize("digits", (2, 3, 4, 5))
@pytest.mark.parametrize("where", ("low side", "right side", "top side", "left side", "hole"))
def test_rounded_bilge_arc_that_ends_on_a_side_has_its_contact(digits, where):
    (x, y), (across, along) = SIDES[where]
    for radius in (0.5, 1.5, 2.5):
        for inward in (1, -1):
            points = [tuple(round(value, digits) for value in (
                x + inward * across * radius * math.sin(a), y + inward * along * radius * math.sin(a),
                radius - radius * math.cos(a))) for a in (0, math.pi / 4, math.pi / 2)]
            for back in (False, True):
                result, found = _ask(points, back)
                assert result.classified and found[0] == pytest.approx(0, abs=0.02), (radius, inward, back)
            # The same arc 0.01 mm beside the side, on its way out, is clear of the plate.
            if inward == 1:
                moved = [(px + 1e-5 * across, py + 1e-5 * along, pz + 1e-5) for px, py, pz in points]
                assert _ask(moved)[0].kind is IntersectionKind.DISJOINT


def test_end_that_rounding_cannot_decide_is_refused():
    origin, seen = (7.0e5, -6.0e5, 9.0e5), set()
    for tolerances in np.linspace(0.7, 1.3, 13):
        at = _beside(SIDES["right side"], tolerances)
        result, _found = _ask(_rising(at, 0.0, 1.2), origin=origin)
        exact = (float(np.float64(at[0] + origin[0])) - (2 + origin[0])) / TOLERANCE
        if result.classified:
            assert (result.kind is not IntersectionKind.DISJOINT) == (exact <= 1)
        else:
            assert abs(exact - 1) < 0.5
        seen.add(result.classified)
    assert seen == {True, False}


def test_end_on_a_side_and_a_later_return_are_two_contacts():
    """The arc starts on the side of the hole and comes back through the plate past 1/256 of its length."""

    first = -math.pi / 2 - math.asin(0.3 / 2 / 2.0)
    up = math.sqrt(4 - 0.15 ** 2)
    points = [(0.8 + 0.15 + 2 * math.cos(a), 0.63, up + 2 * math.sin(a)) for a in (first, first + 1.0, first + 2.0)]
    for back in (False, True):
        result, found = _ask(points, back)
        assert result.classified and found == pytest.approx([0, 2 * math.asin(0.075) / 2.0], abs=1e-7)


@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("where", (*SIDES, *CORNERS))
def test_member_that_ends_on_the_rim_is_connected(where, back):
    model, face, place = _plate(0.7)
    points = _rising(_beside({**SIDES, **CORNERS}[where], 0), 0.4, 0.9)
    member = model.add_member([model.add_arc(*(place(point) for point in (points[::-1] if back else points)))])
    plan = plan_imprint(model, ("member", member), ("face", face), policy="connect")
    apply_imprint(model, plan, policy="connect")
    assert len(model.attachments) == 1


@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("where", (*SIDES, *CORNERS))
def test_new_contact_is_never_left_loose_without_an_error(where, back):
    """The planner decides by exact predicates: what it does not place stops the connection, and leaves no trace."""

    for tolerances in (0, 0.5, 0.9):
        for heading in (0.4, 2.0, 3.5):
            model, face, place = _plate(0.7)
            points = _rising(_beside({**SIDES, **CORNERS}[where], tolerances), heading, 0.9)
            member = model.add_member([model.add_arc(*(place(point) for point in (points[::-1] if back else points)))])
            plan = plan_imprint(model, ("member", member), ("face", face), policy="connect")
            assert len(plan.result.components) == 1
            if "plate_contact_within_tolerance" not in plan.result.diagnostics:
                continue                                        # the trim has this one itself, as before
            before = model.revision, dict(model._next_id), dict(model.edges), dict(model.vertices)
            try:
                apply_imprint(model, plan, policy="connect")
            except GeometryError as error:
                assert "does not place that contact" in str(error)
                assert (model.revision, dict(model._next_id), dict(model.edges), dict(model.vertices)) == before
                assert not model.attachments
            else:
                assert len(model.attachments) == 1


def test_contact_that_only_the_distance_shows_is_named():
    result, _found = _ask(_rising(_beside(SIDES["right side"], 0.5), 0.0, 1.0))
    assert result.diagnostics == ("plate_contact_within_tolerance",)
    result, _found = _ask(_rising((0.3, 0.3, 0), 0.0, 1.0))
    assert result.diagnostics == ()


@pytest.mark.parametrize("degrees", (30, 60, 75))
@pytest.mark.parametrize("support", ("plane", "patch"))
def test_end_beside_a_side_of_a_skew_plate_is_not_refused(degrees, support):
    """The chart ends at the side and is not at right angles to it: its nearest point is not the chart's clipped one."""

    lean = np.array((math.cos(math.radians(degrees)), math.sin(math.radians(degrees))))
    for tolerances, touching in ((0.5, True), (0.9, True), (0.99, True), (1.01, False)):
        model = GeometryModel()
        corners = [model.add_point(*point, 0) for point in ((0, 0), (2, 0), (2 + lean[0], lean[1]), tuple(lean))]
        face = model.add_face([model.add_line(one, other) for one, other in zip(corners, corners[1:] + corners[:1])],
                              surface=Plane((0, 0, 0), (2, 0, 0), (*lean, 0)) if support == "plane" else None)
        out = np.array((lean[1], -lean[0]))
        at = np.array((2, 0)) + 0.4 * lean + tolerances * TOLERANCE * out
        points = [model.add_point(*map(float, point)) for point in _rising((*at, 0), math.atan2(out[1], out[0]), 1.2)]
        result = query_intersection(model, ("edge", model.add_arc(*points)), ("face", face))
        assert result.classified and len(result.components) == touching, tolerances
        assert all(item.max_residual <= TOLERANCE for item in result.components)


def test_quick_check_beside_the_face_agrees_with_the_search(monkeypatch):
    from anygeometry import _curve_plane_contacts

    quick, search, used = _curve_plane_contacts._goes_by, _curve_plane_contacts._touch_in_material, []

    def checked(model, edge_id, start, contact, material, height, rounding, tolerance, slack):
        by = quick(model, edge_id, start, contact, material, height, rounding, tolerance, slack)
        if by:
            assert search(model, edge_id, start, contact, material, height, None, tolerance, slack) is None
        used.append(by)
        return by

    monkeypatch.setattr(_curve_plane_contacts, "_goes_by", checked)
    chance = np.random.default_rng(7)
    for _ in range(150):
        (x, y), (across, along) = SIDES[list(SIDES)[chance.integers(len(SIDES))]]
        away, slope = 10 ** chance.uniform(-8.3, -1), 10 ** chance.uniform(-4, 0.1)
        if chance.random() < 0.5:                           # just beside it, and flat: this takes the search
            away, slope = chance.uniform(1.05, 4) * TOLERANCE, 10 ** chance.uniform(-2, -0.5)
        heading = math.atan2(along, across) + chance.uniform(-1.5, 1.5)
        points = _rising((x + away * across, y + away * along, 0), heading, slope, sweep=0.8)
        if chance.random() < 0.6:                           # through the plane there
            points = [tuple(2 * np.array(points[0]) - points[1]), *points[1:]]
        _ask(points, spline=bool(chance.random() < 0.5))
    assert used.count(True) > 10 and used.count(False) > 10


@pytest.mark.parametrize("back", (False, True))
def test_new_contact_on_the_side_of_a_patch_connects(back):
    """A patch is connected by the one-pair route, which attaches at what the query found."""

    model = GeometryModel()
    corners = [model.add_point(*point) for point in ((0, 0, 0), (2, 0, 0), (3, 1, 0), (1, 1, 0))]
    face = model.add_face([model.add_line(one, other) for one, other in zip(corners, corners[1:] + corners[:1])])
    away = 0.95 * TOLERANCE * math.sqrt(0.5)
    points = [model.add_point(*point) for point in _rising((2.5 + away, 0.5 - away, 0), 0.4, 0.9)]
    edge = model.add_arc(*(points[::-1] if back else points))
    member = model.add_member([edge])
    plan = plan_imprint(model, ("member", member), ("face", face), policy="connect")
    assert len(plan.result.components) == 1
    apply_imprint(model, plan, policy="connect")
    assert [item.member_range.start for item in model.attachments.values()] == [float(back)]


def test_attachment_to_another_plate_does_not_hide_a_loose_contact():
    model, face, place = _plate()
    corners = [place((x, 1.1, z)) for x, z in ((1, -1), (3, -1), (3, 1), (1, 1))]
    upright = model.add_face([model.add_line(one, other) for one, other in zip(corners, corners[1:] + corners[:1])],
                             surface=Plane((1, 1.1, -1), (2, 0, 0), (0, 0, 2)))
    member = model.add_member([model.add_arc(*(place(point) for point in _rising(
        (2 + 0.5 * TOLERANCE, 1.1, 0), 0.4, 1)))])
    apply_imprint(model, plan_imprint(model, ("member", member), ("face", upright), policy="connect"), policy="connect")
    assert len(model.attachments) == 1
    plan = plan_imprint(model, ("member", member), ("face", face), policy="connect")
    assert len(plan.result.components) == 1
    before = model.revision, dict(model._next_id), dict(model.attachments)
    with pytest.raises(GeometryError, match="does not place that contact"):
        apply_imprint(model, plan, policy="connect")
    assert (model.revision, dict(model._next_id), dict(model.attachments)) == before


def _past(off, bend=0.0):
    """A curve that sets out ``off`` tolerances (in space) beside the hole's right side, up and towards the plate."""

    x = 0.8 - off * TOLERANCE * math.sqrt(2)
    points = [(x, 0.65, 0), (x + 0.5, 0.65 + bend, 0.5), (x + 1, 0.65, 1)]
    return points, float((Fraction(0.8) - Fraction(x)) ** 2 / 2 - Fraction(TOLERANCE) ** 2)


@pytest.mark.parametrize("bend", (0.0, 0.05))
@pytest.mark.parametrize("off", (0.999, 0.9999, 0.99999, 1.00001, 1.0001, 1.001, 1.01))
def test_distance_close_to_the_tolerance_is_decided(off, bend):
    points, excess = _past(off, bend)                           # exact: the squared distance less the squared tolerance
    for back in (False, True):
        result, found = _ask(points, back, spline=True)
        assert result.classified and len(found) == (excess <= 0)


@pytest.mark.parametrize("off", (0.999, 0.9999, 1.0001, 1.001))
def test_distance_close_to_the_tolerance_is_decided_beside_a_round_side(off):
    radius = 0.5
    model = GeometryModel()
    around = [model.add_point(radius * math.cos(a), radius * math.sin(a), 0) for a in np.arange(8) * math.pi / 4]
    side = [model.add_arc(around[k], around[k + 1], around[(k + 2) % 8]) for k in (0, 2, 4, 6)]
    face = model.add_face(side, surface=Plane((-1, -1, 0), (2, 0, 0), (0, 2, 0)))
    away, at = radius + off * TOLERANCE, 0.3
    points = [model.add_point(*point) for point in _rising((away * math.cos(at), away * math.sin(at), 0), at, 1.2)]
    result = query_intersection(model, ("edge", model.add_arc(*points)), ("face", face))
    assert result.classified and len(result.components) == (off < 1)


@pytest.mark.parametrize("sheet", (False, True))
@pytest.mark.parametrize("straight", (False, True))
def test_connect_takes_the_operands_in_either_order(straight, sheet):
    for tolerances in (0, 0.5, 0.9):
        outcomes = []
        for member_first in (True, False):
            model, face, place = _plate()
            target = ("sheet", model.add_sheet((face,))) if sheet else ("face", face)
            tolerance = 1e-9 if straight else TOLERANCE          # a straight member has the model's own
            points = _rising((2 + tolerances * tolerance, 1.1, 0), 0.4, 1)
            points = [place(point) for point in points]
            member = ("member", model.add_member([
                model.add_line(points[0], points[2]) if straight else model.add_arc(*points)]))
            plan = plan_imprint(model, *((member, target) if member_first else (target, member)), policy="connect")
            assert len(plan.result.components) == 1
            assert "plate_contact_within_tolerance" in plan.result.diagnostics or tolerances == 0
            try:
                applied = apply_imprint(model, plan, policy="connect")
                outcomes.append((len(model.attachments), len(applied.relations)))
            except GeometryError as error:
                outcomes.append(str(error))
        assert outcomes[0] == outcomes[1]
        assert outcomes[0] != (0, 0)


@pytest.mark.parametrize("sheet", (False, True))
def test_stretch_beside_the_plate_connects_in_either_order(sheet):
    for member_first in (True, False):
        model, face, place = _plate()
        target = ("sheet", model.add_sheet((face,))) if sheet else ("face", face)
        ends = [model.add_point(2 + 0.5e-9, y, 0) for y in (0.3, 1.2)]
        member = ("member", model.add_member([model.add_line(*ends)]))
        plan = plan_imprint(model, *((member, target) if member_first else (target, member)), policy="connect")
        assert "plate_contact_within_tolerance" in plan.result.diagnostics
        try:
            apply_imprint(model, plan, policy="connect")
        except GeometryError as error:
            assert "does not place that contact" in str(error) or "no applicable" in str(error)
        else:
            assert model.attachments


@pytest.mark.parametrize("length", (3, 30, 300, 3000))
@pytest.mark.parametrize("off", (0.99, 0.9999998, 1.0000002, 1.000002, 1.01))
def test_rounding_of_a_large_plate_is_allowed_for(length, off):
    """The curve leaves the side at once, so its start is what is nearest: ``off`` tolerances, as stored."""

    model = GeometryModel()
    corners = [model.add_point(x, y, 0) for x, y in ((-length, 0), (0, 0), (0, 2), (-length, 2))]
    face = model.add_face([model.add_line(one, other) for one, other in zip(corners, corners[1:] + corners[:1])],
                          surface=Plane((-length, 0, 0), (length, 0, 0), (0, 2, 0)))
    x = off * TOLERANCE
    points = [model.add_point(x - int(z), y, z) for y, z in ((1, 0), (1.1, 0.5), (1, 1))]
    result = query_intersection(model, ("edge", model.add_spline(points[0], points[1:2], points[2])), ("face", face))
    if result.classified:
        assert len(result.components) == (off < 1)
    assert result.classified or length * 1e-15 > abs(off - 1) * TOLERANCE


@pytest.mark.parametrize("rate", (0.1, 1 / 16, 0.01, 0.001, 0.0001))
@pytest.mark.parametrize("off", (0.99999, 1.00001))
def test_slow_passage_close_to_the_tolerance_is_decided(rate, off):
    """A straight run up and in over the right side at 45 degrees: nearest is the offset over the root of two."""

    x = 2 + off * TOLERANCE * math.sqrt(2)
    result, found = _ask([(x - rate * t, 1 + t, rate * t) for t in (0, 0.5, 1)], spline=True)
    excess = (Fraction(x) - 2) ** 2 / 2 - Fraction(TOLERANCE) ** 2
    assert result.classified and len(found) == (excess <= 0)


@pytest.mark.parametrize("bend", (0.0, 0.3, -0.3, 3.0))
@pytest.mark.parametrize("off", (0.99999, 1.00001))
def test_bend_along_a_side_does_not_count_towards_it(off, bend):
    """All control points are on one line seen along the side, at 45 degrees to the plate."""

    x = 2 + off * TOLERANCE * math.sqrt(2)
    points = [(x - 2 * TOLERANCE * t, y, 2 * TOLERANCE * t) for t, y in ((0, 1), (0.5, 1.5 + bend / 2), (1, 2))]
    least = min(Fraction(u) - 2 + Fraction(w) for u, _v, w in points)
    result, found = _ask(points, spline=True)
    assert result.classified and len(found) == (off < 1)
    assert off < 1 or least ** 2 > 2 * Fraction(TOLERANCE) ** 2


def _certified(result, points_away):
    """Every witness is within tolerance of the plate, and no certificate gives less than its real distance."""

    for item in result.components:
        away = points_away(item.witnesses[0])
        assert away <= TOLERANCE * (1 + 1e-6)
        for stated in (item.max_residual, item.certificate.max_residual, result.certificate.max_residual):
            assert away <= stated * (1 + 1e-6) + 1e-14 and stated <= TOLERANCE


def _off_the_hole(point):
    """Distance to the plate from beside the left side of the hole (x = 0.8), between its corners."""

    x, _y, z = map(Fraction, point)
    return math.hypot(max(Fraction(0.8) - x, 0), z)


def _off_the_right_side(point):
    x, _y, z = map(Fraction, point)
    return math.hypot(max(x - 2, 0), z)


@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("spline", (False, True))
@pytest.mark.parametrize("z", (0, 4e-9))
@pytest.mark.parametrize("x", (0.799999994, 0.799999991))
def test_certificate_gives_the_distance_to_the_plate_not_to_its_plane(x, z, spline, back):
    middle = (0.75, 0.65, 0.5) if spline else (0.76, 0.65, 0.5)
    result, found = _ask([(x, 0.65, z), middle, (0.7, 0.65, 1)], back, spline=spline)
    assert len(found) == 1
    _certified(result, _off_the_hole)
    assert result.certificate.max_residual == pytest.approx(_off_the_hole((x, 0.65, z)), rel=1e-6)


def test_touch_beside_a_side_gives_the_distance_to_the_plate():
    """It turns 3e-9 above the plane, 6e-9 off the side: a touch found by the search in the material."""

    result, found = _ask([(0.799999994, 0.62, 0.25), (0.799999994, 0.65, -0.25 + 6e-9), (0.799999994, 0.68, 0.25)],
                         spline=True)
    assert found == [pytest.approx(0.5, abs=1e-6)] and result.kind is IntersectionKind.TANGENT
    _certified(result, _off_the_hole)
    assert result.certificate.max_residual == pytest.approx(math.hypot(3e-9, 6e-9), rel=1e-3)


def test_cylinder_rule_keeps_the_allowance_for_the_evaluated_arc():
    """Its points come from the kernel, off by the rounding of the whole circle (radius 125 km)."""

    model = GeometryModel()
    points = [model.add_point(*point) for point in ((0, 1, 0), (0, 0, 1), (0, -1, 0), (10, 1, 0), (10, 0, 1), (10, -1, 0))]
    lines = [model.add_arc(*points[:3]), model.add_line(points[2], points[5]),
             model.add_arc(*points[:2:-1]), model.add_line(points[3], points[0])]
    face = model.add_face(lines, corners=[0, 1, 2, 3],
                          surface=Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), 1.0, 10.0, 0.0, math.pi))
    low = 1 + TOLERANCE - 1e-11
    arc = model.add_arc(*(model.add_point(x, 0, z) for x, z in ((4, low + 1e-6), (4.5, low), (5, low + 1e-6))))
    result = query_intersection(model, ("edge", arc), ("face", face))
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert "the curve's own rounding hides whether it comes within the tolerance" in result.diagnostics


# Arcs that the kernel draws off the circle through their points: two of these are close together, or the arc is flat.
# The distance function, the points, and whether the arc has a contact, from the stored points.
# KNOWN FAULT: these have no search at the sides, so those with a contact are certified disjoint all the same. Which arcs
# are drawn off is judged at nine places and by the radius: one slightly over the limit in between is not among them.
# Most are drawn accurately when their points are read backwards, and are answered rightly then.
OFF_CIRCLE = {
    "ends just off the side": (_off_the_right_side, [
        (12.0000000102, 1, 65.0), (2.0001000102, 1, 4.933333333333333e-05), (2.0000000102, 1, 0)], False),
    "ends on the side": (_off_the_right_side, [
        (12.0000000098, 1, 65.0), (2.0001000098, 1, 4.933333333333333e-05), (2.0000000098, 1, 0)], True),
    "passes the side, 3 km": (_off_the_right_side, [
        (302.000000009, 1, 3000), (2.000000009, 1, 0), (1.995200009, 1, -0.0014399999999999999)], True),
    "passes the side, 1 km": (_off_the_right_side, [
        (102.000000009, 1, 1000), (2.000000009, 1, 0), (1.9984000089999998, 1, -0.0031999999999999997)], True),
    "passes the side, 13 cm": (_off_the_right_side, [
        (102.000000009, 1, 1000), (2.000000009, 1, 0), (2.000000009 - 0.014, 1, -0.126)], True),
    "almost straight": (_off_the_right_side, [
        (2.00000001125, 1, 0), (1.75000251125, 1, 0.5), (1.50000001125, 1, 1)], False),
    "ends on the hole": (_off_the_hole, [
        (-99.20000000900001, 0.65, 1000), (0.7973139186075362, 0.65, 0.0018929330713888246), (0.799999991, 0.65, 0)],
        True),
    "ends on the side, steep": (_off_the_right_side, [
        (102.000000009, 1, 1000), (2.0098365933663267, 1, 0.014842940642426626), (2.000000009, 1, 0)], True),
    "ends above the plate": (_off_the_right_side, [
        (101.999999999, 1, 1000), (1.999999999 + 0.0032, 1, 0.0032 * 1.5), (1.999999999, 1, 5e-9)], True),
    "nearly flat, just off the side": (_off_the_right_side, [
        (2.00000000015, 2, 5.389998999999999e-06), (2.00000000015, 1.5, 1.604999e-06), (2.00000000015, 1, 9.999e-09)],
        False),
    "nearly flat, on the side": (_off_the_right_side, [
        (2.00000000001, 2, 5.707999999999999e-06), (2.00000000001, 1.5, 1.683e-06), (2.00000000001, 1, 8e-09)], True),
}
OFF_BACKWARDS_TOO = {"passes the side, 13 cm", "almost straight", "nearly flat, just off the side",
                     "nearly flat, on the side"}


def _drawn_off(model, edge):
    from anygeometry._curve_plane_contacts import _off_circle

    return _off_circle(model, model.edges[edge])[1]


@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("name", OFF_CIRCLE)
def test_arc_drawn_off_its_circle_keeps_the_answer_it_had(name, back):
    """KNOWN FAULT for those with a contact: ``disjoint`` is what 0.4.7 says, not what is right."""

    away, points, touches = OFF_CIRCLE[name]
    assert not touches or min(map(away, points)) < TOLERANCE    # a stored point is on the arc
    model, face, place = _plate()
    edge = model.add_arc(*(place(point) for point in (points[::-1] if back else points)))
    assert _drawn_off(model, edge) == (not back or name in OFF_BACKWARDS_TOO)
    for pair in ((("edge", edge), ("face", face)), (("face", face), ("edge", edge))):
        result = query_intersection(model, *pair)
        if _drawn_off(model, edge):
            assert result.kind is IntersectionKind.DISJOINT
            assert result.diagnostics == ("certified_curve_face_disjoint",)
        else:
            assert result.classified and len(result.components) == touches
            _certified(result, away)


@pytest.mark.parametrize("member_first", (True, False))
@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("name", [name for name, case in OFF_CIRCLE.items() if case[2]])
def test_member_on_an_arc_off_its_circle_is_never_left_loose_without_an_error(name, back, member_first):
    points = OFF_CIRCLE[name][1]
    model, face, place = _plate()
    member = model.add_member([model.add_arc(*(place(point) for point in (points[::-1] if back else points)))])
    pair = (("member", member), ("face", face))
    before = model.revision, dict(model.edges), dict(model.vertices)
    try:
        plan = plan_imprint(model, *(pair if member_first else pair[::-1]), policy="connect")
        apply_imprint(model, plan, policy="connect")
    except GeometryError:
        assert not model.attachments and before == (model.revision, dict(model.edges), dict(model.vertices))
    else:
        # Read backwards this end is no new contact: the planner drops an end above the inside of a plate, as before.
        assert model.attachments or back and name == "ends above the plate"


@pytest.mark.parametrize("bulge", (2.5e-6, 1e-5, 1e-4, 1e-3))
@pytest.mark.parametrize("off", (1.0001, 1.00623, 0.9999, 1.1, 0.9))
def test_shallow_arc_beside_a_side(off, bulge):
    """The chord sets out in and up at a slope of two, the arc on its far side.

    The start is some 1.12 * ``off`` tolerances away. Nearest is a place some 5e-9 farther on, where the chord's line
    is ``off`` tolerances away and the arc a little more.
    """

    x = 2 + off * TOLERANCE * math.sqrt(5) / 2
    points = [(x, 1, 0), (x - 0.25 + bulge, 1, 0.5), (x - 0.5, 1, 1)]
    assert Fraction(points[1][0]) > (Fraction(points[0][0]) + Fraction(points[2][0])) / 2
    for back in (False, True):
        model, _face, place = _plate()
        drawn_off = _drawn_off(model, model.add_arc(*map(place, points[::-1] if back else points)))
        assert drawn_off == (bulge < 1e-3)                      # by 1e-11 to 1e-13; at 1e-3 as little as ordinary camber
        result, found = _ask(points, back)
        if off in (1.1, 0.9):                                   # well clear of what its rounding hides
            assert result.classified
        if off > 1:
            assert 4 * (Fraction(x) - 2) ** 2 / 5 > Fraction(TOLERANCE) ** 2        # to the chord's line
            assert not found
        elif bulge <= 1e-5:                                     # so flat that it is still on the line where that is nearest
            assert result.kind is IntersectionKind.DISJOINT     # KNOWN FAULT: it has a contact, as OFF_CIRCLE
        elif not drawn_off and off == 0.9:
            assert len(found) == 1                              # 9.014e-9 away at the nearest place of the arc


# Rise 1 : n, span, slope of the chord, distance of the end from the side, place of the via point, side, turn of the plate.
CAMBER = [(20, 0.59, 0.71, 9e-9, 0.6, 1, 0.18), (22, 0.52, 0.95, 9e-9, 0.65, 1, 0.11), (30, 0.45, 0.61, 5e-9, 0.65, 1, None),
          (40, 1.74, 0.73, 9e-9, 0.4, -1, None), (50, 0.51, 0.67, 5e-9, 0.6, -1, None),
          (70, 1.1, 1.0, 5e-9, 0.6, 1, None), (90, 0.5, 0.81, 0.0, 0.4, 1, None), (200, 2.0, 1.1, 0.0, 0.4, 1, None),
          (500, 1.0, 1.1, 9e-9, 0.4, 1, None), (1000, 1.0, 1.1, 9e-9, 0.4, 1, None), (1000, 2.5, 0.5, 5e-9, 0.4, 1, None)]


@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("case", CAMBER, ids=lambda case: f"1 to {case[0]}, span {case[1]}")
def test_ordinary_camber_near_the_origin_has_its_contact(case, back):
    """It ends beside a side: drawn some 1e-14 off its circle, which is much only for coordinates this small."""

    flatness, span, slope, off, via, side, turn = case
    radius, half = span * (0.5 / flatness + flatness / 8), 2 * math.atan(2 / flatness)
    points = []
    for share in (0, via, 1):
        chord = 2 * radius * math.sin(share * half)
        along, up = chord * math.cos((1 - share) * half), side * chord * math.sin((1 - share) * half)
        points.append((2 + off + along * math.cos(slope) - up * math.sin(slope), 1,
                       along * math.sin(slope) + up * math.cos(slope)))
    assert abs(_off_the_right_side(points[0]) - off) < 1e-15
    if turn is None:
        turn, origin = 0.0, (-2.2, -0.9, 0.1) if flatness in (30, 40) else (-2.0, -1.0, 0.0)
    else:                                                       # the plate turns about the end of the arc
        c, s = math.cos(turn), math.sin(turn)
        origin = tuple(map(float, np.array(((1, 0, 0), (0, c, -s), (0, s, c))) @ np.array(
            ((c, -s, 0), (s, c, 0), (0, 0, 1))) @ np.array((-2.0, -1.0, 0.0))))
    model, face, place = _plate(turn, origin)
    edge = model.add_arc(*map(place, points[::-1] if back else points))
    assert not _drawn_off(model, edge)
    result = query_intersection(model, ("edge", edge), ("face", face))
    assert result.classified and len(result.components) == 1
    assert result.components[0].first_parameter[0] == pytest.approx(float(back), abs=1e-6)


def test_arc_drawn_farther_off_than_its_rounding_keeps_its_answer():
    """Two points 3e-5 apart: drawn some 1e-13 off its circle, far more than its radius and coordinates count on."""

    model = GeometryModel()
    corners = [model.add_point(*point) for point in ((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0))]
    face = model.add_face([model.add_line(one, other) for one, other in zip(corners, corners[1:] + corners[:1])],
                          surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    edge = model.add_arc(*(model.add_point(*point) for point in (       # passes the side 1e-8 + 2.9e-14 away
        (-0.07115844704328048, 1.7679151622947968, 0.1229362497719525),
        (-0.005232050859294596, 2.073040081861371, 0.009039105517108636),
        (-0.005236147976242746, 2.0730680894576623, 0.0090461838642819))))
    assert _drawn_off(model, edge)
    assert query_intersection(model, ("edge", edge), ("face", face)).kind is IntersectionKind.DISJOINT


def test_flat_arc_that_is_exact_only_where_it_was_looked_at_keeps_its_answer():
    """Round binary numbers: at every eighth of its range the comparison sees no deviation, in between it is off.

    There it is off by a few 1e-18, which rounding hides. Its radius is what tells.
    """

    bend, up, x = 2.0 ** -22, 2.0 ** -29, 0.5 + 9.85e-9         # beside the hole, inside the plate
    model, face, place = _plate()
    edge = model.add_arc(*map(place, ((x, 0.53125, up), (x, 0.65625, bend + up), (x, 0.78125, 4 * bend + up))))
    assert _drawn_off(model, edge)
    assert query_intersection(model, ("edge", edge), ("face", face)).kind is IntersectionKind.DISJOINT


def test_spline_at_a_plate_with_a_side_drawn_off_its_circle_keeps_its_answer():
    """It passes the straight left side; what is drawn off is the right one."""

    model = GeometryModel()
    one, two, three, four = (model.add_point(*point) for point in ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)))
    via = model.add_point(2.0000116581687095, 1.9999823182198444, 0)
    right = model.add_arc(two, via, three)
    face = model.add_face([model.add_line(one, two), right, model.add_line(three, four), model.add_line(four, one)])
    start, middle, end = (model.add_point(-9e-9, y, z) for y, z in ((0.2, 26e-9), (1.6, -14e-9), (1.8, 26e-9)))
    edge = model.add_spline(start, [middle], end)
    assert query_intersection(model, ("edge", edge), ("face", face)).kind is IntersectionKind.DISJOINT


@pytest.mark.parametrize("rise, off", ((0.1, False), (1e-3, True), (1e-5, True), (5e-6, True)))
def test_clean_crossing_of_an_arc_off_its_circle_stays(rise, off):
    """It crosses the plate far from every side, so how far it is off the circle cannot change the answer."""

    model, face, place = _plate(0.7, (20.1, -13.3, 7.7))
    middle = (1.1, 1.6)                                         # beside the hole and the notch
    edge = model.add_arc(*(place((middle[0] - 20 * rise * share ** 2, middle[1], 20 * share)) for share in (-1, 0.1, 1)))
    assert _drawn_off(model, edge) == off
    result = query_intersection(model, ("edge", edge), ("face", face))
    assert result.kind is IntersectionKind.CROSS and len(result.components) == 1


def test_flat_crossing_of_an_arc_off_its_circle_stays():
    """It goes through the plane at 1.9e-9 rad, inside the plate, drawn 2.8e-10 beside its circle in the plane."""

    slope = 2 ** -29
    points = [(1 + 10 * math.sin(a), 1 + 10 * (1 - math.cos(a)), slope * 10 * math.sin(a)) for a in (-1, 1 - 2.1e-6, 1)]
    model, face, place = _plate()
    edge = model.add_arc(*map(place, points))
    assert _drawn_off(model, edge)
    result = query_intersection(model, ("edge", edge), ("face", face))
    assert result.kind is IntersectionKind.CROSS
    assert [item.first_parameter[0] for item in result.components] == [pytest.approx(0.5, abs=1e-9)]


@pytest.mark.parametrize("x", (2.5, -40.0))
def test_arc_off_its_circle_that_grazes_the_plane_beside_the_plate_is_clear(x):
    """Whether it touches the plane cannot be told, and does not matter."""

    model, face, place = _plate()
    for height in (0.9e-8, 1e-8, 1.1e-8):
        edge = model.add_arc(*map(place, ((x, -30, height + 2e-4), (x, 1, height), (x, 40, height + 3e-4))))
        assert query_intersection(model, ("edge", edge), ("face", face)).kind is IntersectionKind.DISJOINT


def test_turn_beside_a_side_of_an_arc_off_its_circle_keeps_its_answer():
    """The second, sharper search and the margin for the size of the plate are not for it: what 0.4.7 says, exactly."""

    x = 2 + 6e-9
    points = [(x, 1 + 30 * math.sin(a), 60 * math.sin(a / 2) ** 2) for a in (-2.2, 0.3 - 1e-5, 0.3)]
    model, face, place = _plate()
    edge = model.add_arc(*map(place, points))
    assert _drawn_off(model, edge)
    result = query_intersection(model, ("edge", edge), ("face", face))
    assert result.kind is IntersectionKind.TANGENT and result.diagnostics == ("curve_touches_flat_face",)
    assert [item.first_parameter[0] for item in result.components] == [pytest.approx(0.88, abs=1e-6)]
    assert result.components[0].max_residual == pytest.approx(6.001073449617399e-09, rel=1e-9)


@pytest.mark.parametrize("share, drawn_off", ((0.5, False), (1 - 1e-5, True)))
def test_curve_that_ends_beside_a_side_that_is_drawn_off_its_circle_has_a_contact(share, drawn_off):
    """It ends 9e-9 beside the round side. Where that side is drawn off there is no search: the samples decide."""

    from anygeometry._curve_plane_contacts import _off_circle, _rounding

    model = GeometryModel()
    radius, turn = 1.09 / 0.6, 4 * math.atan(0.3)               # through (2, 0) and (2, 2), 0.3 beyond them at y = 1
    angle, centre = (share - 0.5) * turn, 2.3 - radius
    corners = [model.add_point(*point) for point in ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0))]
    via = model.add_point(centre + radius * math.cos(angle), 1 + radius * math.sin(angle), 0)
    side = model.add_arc(corners[1], via, corners[2])
    face = model.add_face([model.add_line(*corners[:2]), side, model.add_line(*corners[2:]),
                           model.add_line(corners[3], corners[0])])
    round_side = model.edges[side]
    assert (_off_circle(model, round_side)[0] > _rounding(model, round_side)) == drawn_off
    edge = model.add_arc(*(model.add_point(*point) for point in ((2.3 + 9e-9, 1, 0), (2.4, 1, 0.6), (2.9, 1, 1))))
    result = query_intersection(model, ("edge", edge), ("face", face))
    assert len(result.components) == 1 and result.diagnostics == ("plate_contact_within_tolerance",)
    assert result.kind is (IntersectionKind.CROSS if drawn_off else IntersectionKind.TOUCH_POINT)
