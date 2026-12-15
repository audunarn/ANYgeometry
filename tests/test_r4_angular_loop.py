from math import atan2, dist, pi

import numpy as np
import pytest

from anygeometry import Cylinder, GeometryModel, to_dict
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _float_material_cells, arrange_material
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from test_r4_trim_membership import _sector_with_hole


def _rectangle(support, u0, u1, v0, v1):
    def arc(v):
        return EllipticArc((0, 0, v), (1, 0, 0), (0, 1, 0), u0, u1-u0)

    a, b, c, d = (support.evaluate(u, v) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)))
    return tuple(ArrangementPath(curve) for curve in
                 (arc(v0), LinePath(b, c), arc(v1).subcurve(1, 0), LinePath(d, a)))


def test_linear_branch_lifts_on_both_unequal_radius_carriers(monkeypatch):
    from anygeometry.exact_curves import CylinderIntersectionCurve
    from anygeometry.exact_predicates import Canonical, exact
    from anygeometry.r4_angular_loop import station_uv
    from anygeometry.r4_default_ordering import StoredChart
    from anygeometry.r4_trim_membership import _curve_station

    first = Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4, -.25, .5)
    second = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), .6, 2, 0, pi)
    curve = CylinderIntersectionCurve(first, second, -.25, .5, 1)
    a, b = (StoredChart.bind(i, surface) for i, surface in enumerate((first, second), 1))

    def rounded(*args):
        pytest.fail("certified station evaluated the rounded branch")

    monkeypatch.setattr(CylinderIntersectionCurve, "evaluate", rounded)
    for source, parameter in ((curve, .5), (curve.subcurve(1, 0), .5)):
        u, v = station_uv(a, source, parameter)
        assert u.lo == u.hi == .5
        assert v.lo <= (2+exact(.6))/4 <= v.hi
        u, v = station_uv(b, source, parameter)
        assert float(u.lo) == float(u.hi) == .5
        assert v.lo == v.hi == .5
        point, velocity = _curve_station(Canonical(1), b, source, parameter)
        assert all(x.lo <= exact(y) <= x.hi for x, y in zip(point, (1, 0, .6), strict=True))
        sign = 1 if source.sweep_angle > 0 else -1
        assert all(x.lo <= exact(y) <= x.hi for x, y in zip(velocity, (0, .5*sign, 0), strict=True))

    shifted = Cylinder((0, 2**-40, 0), second.axis, second.radial_direction, .6, 2, 0, pi)
    with pytest.raises(TrimMembershipRefusal, match="identical native carrier"):
        station_uv(StoredChart.bind(3, shifted), curve, .5)


def test_oblique_double_node_uses_a_shared_point_and_one_sided_jets():
    from anygeometry.exact_curves import CylinderIntersectionCurve
    from anygeometry.exact_predicates import Canonical, exact
    from anygeometry.r4_cylinder_branch import station_jet

    first = Cylinder((0, 0, 0), (1, 0, 0), (0, 0, 1), 1, 2, -.25, .5)
    second = Cylinder((0, 0, 0), (.6, .8, 0), (0, 0, 1), 1, 2)
    engine = Canonical(1)
    other_x, other_y = map(exact, second.axis[:2])
    norm = engine.sqrt(other_x**2+other_y**2)
    for side in (-1, 1):
        for branch in (-1, 1):
            curve = CylinderIntersectionCurve(first, second, 0, side*.25, branch)
            point, tangent, _ = station_jet(engine, curve, exact(0), order=2)
            assert tuple((float(x.lo), float(x.hi)) for x in point) == ((0, 0), (0, 0), (1, 1))
            # The squared distance to the other axis at theta=0 is x^2+y^2
            # projected along its perpendicular (other_y, -other_x). Its
            # one-sided square root has angular slope +/- 1 at the node.
            candidate = engine.div(engine.sub(engine.mul(branch, norm), side*other_x), 4*other_y)
            assert tangent[0].lo <= candidate.hi and candidate.lo <= tangent[0].hi
            assert tangent[1].lo <= -side/4 <= tangent[1].hi


def test_exchanged_branch_refuses_if_radial_projection_can_change_membership(monkeypatch):
    from anygeometry.exact_curves import CylinderIntersectionCurve
    from anygeometry.exact_predicates import exact

    first = Cylinder((0, 0, 0), (1, 0, 0), (0, 0, 1), 1, 2, 0, .5)
    second = Cylinder((0, 0, 0), (.6, .8, 0), (0, 0, 1), 1, 2, -1, 2)
    curve = CylinderIntersectionCurve(first, second, 0, .5, 1)
    domain = MaterialDomain(2, second, ())
    band = exact(1e-9)

    with pytest.raises(TrimMembershipRefusal, match="projection exceeds the membership band"):
        domain.contains(curve, .5, 0)

    evaluated = []

    def boundary_decision(self, uv, tolerance, *, boundary):
        evaluated.append(tolerance)
        return tolerance < band

    monkeypatch.setattr(MaterialDomain, "contains_uv", boundary_decision)
    with pytest.raises(TrimMembershipRefusal, match="projection leaves membership unresolved"):
        domain.contains(curve, .5, band)
    assert evaluated[0] < band < evaluated[1]


def test_standalone_winding_uses_source_enclosures(monkeypatch):
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, 1)
    loop = _rectangle(support, 0, 1, 0, 1)
    domain = MaterialDomain(1, support, (loop,))
    point = support.evaluate(.4, .6)
    station = LinePath(point, point)

    def rounded(*args):
        pytest.fail("standalone membership sampled or inverted rounded coordinates")

    monkeypatch.setattr(MaterialDomain, "uv", rounded)
    monkeypatch.setattr(MaterialDomain, "_horizontal_roots_and_ends", rounded)
    # Owner decisions 13 and 26: spans and stations enclose the evaluators' published output, so
    # EllipticArc.evaluate and LinePath.evaluate may be called (no sampling or inversion is).
    assert domain.contains(station, 0, 1e-9)
    assert domain.contains_loop(loop, (.3, .4), 1e-9)
    assert not domain.contains_loop(loop, (-.02, .4), 1e-9)
    assert not domain.contains_loop(loop, (.3, 1.02), 1e-9)
    assert domain.contains_loop(loop, (0, .5), 1e-9)
    assert not domain.contains_loop(loop, (0, .5), 1e-9, boundary=False)
    assert not domain.contains_loop(loop, (.3+2*pi, .4), 1e-9)


def test_standalone_rejects_open_loop_and_axis_crossing():
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, 1)
    loop = _rectangle(support, 0, 1, 0, 1)
    opened = loop[:-1]+(ArrangementPath(LinePath((1, 0, .8), (1, 0, 0))),)
    with pytest.raises(TrimMembershipRefusal, match="angular_loop_closure"):
        MaterialDomain(1, support, (opened,)).contains_uv((.5, .5), 1e-9)
    crossing = (ArrangementPath(LinePath((1, 0, 0), (-1, 0, 0))),
                ArrangementPath(LinePath((-1, 0, 0), (1, 0, 0))))
    with pytest.raises(TrimMembershipRefusal, match="angular_loop_membership"):
        MaterialDomain(1, support, (crossing,)).contains_uv((.5, .5), 1e-9)


def test_default_arrangement_assigns_the_angular_hole_to_a_certified_owner():
    model, face = _sector_with_hole()
    domain = MaterialDomain.from_model(model, face)
    result = arrange_material(domain, (), tolerance=model.tolerance.length, area_tolerance=1e-8)
    assert len(result.cells) == 1
    assert len(result.cells[0].holes) == 1


def test_angular_hole_owner_refuses_competing_positive_cycles():
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, 1)
    outer = _rectangle(support, 0, 1, 0, 1)
    hole = tuple(ArrangementPath(path.curve.subcurve(1, 0))
                 for path in reversed(_rectangle(support, .25, .75, .25, .75)))
    domain = MaterialDomain(1, support, (outer, hole))
    # Chains name each loop's edges (the hole probe's clearance proof reads them); both
    # positive cycles run over the same four edges.
    edges = tuple((e, True) for e in range(4))
    cycles = [(edges, outer, 1.), (edges, outer, 2.), (tuple((e, True) for e in range(4, 8)), hole, -.25)]
    with pytest.raises(TrimMembershipRefusal, match="no unique certified material owner"):
        _float_material_cells(domain, cycles, 1e-9, 1e-8)


def test_default_scalar_and_batch_projection_admit_only_proved_material_feet(monkeypatch):
    model, face = _sector_with_hole()
    before = to_dict(model)
    support = model.faces[face].surface
    first = atan2(3, 4)/(pi/2)
    # The third target is in the hole and close enough to fall in the band.
    targets = [support.evaluate(.1, .5), support.evaluate(.5, .5), support.evaluate(first+2**-43, .5)]

    def sampled(*args):
        pytest.fail("angular projection fell back to sampled UV trim polygons")

    monkeypatch.setattr(GeometryModel, "face_trim_loops_uv", sampled)
    monkeypatch.setattr(GeometryModel, "_points_in_face_trim", sampled)
    projected, uv, distances = model.project_to_face_many(face, targets)
    for i, target in enumerate(targets):
        single, single_uv, single_distance = model.project_to_face(face, target)
        np.testing.assert_array_equal(single, projected[i])
        assert tuple(uv[i]) == single_uv
        assert distances[i] == single_distance
        assert distances[i] == pytest.approx(dist(projected[i], target))
    assert distances[0] < 1e-12
    assert distances[1] == pytest.approx(.5)
    assert distances[2] > 0
    assert projected[2] == pytest.approx((4., 3., 1.), abs=1e-12)
    assert to_dict(model) == before



def test_projection_refuses_when_trim_band_cannot_be_certified(monkeypatch):
    from dataclasses import replace

    model, face = _sector_with_hole()
    model.set_document_settings(tolerance=replace(model.tolerance, length=2**-55))
    before = to_dict(model)
    support = model.faces[face].surface
    u = atan2(3, 4)/(pi/2)
    target = support.evaluate(u, .5)

    def boundary_search(*args):
        pytest.fail("projection selected a boundary candidate after an uncertified trim decision")

    monkeypatch.setattr(GeometryModel, "_closest_face_boundary_point", boundary_search)
    # Decision 50, B3: 2**-55 is outside the supported input range, so the refusal is at entry.
    with pytest.raises(TrimMembershipRefusal, match="input_range: B3"):
        model.project_to_face(face, target)
    with pytest.raises(TrimMembershipRefusal, match="input_range: B3"):
        model.project_to_face_many(face, [target])
    assert to_dict(model) == before


def test_standalone_refuses_a_multiple_turn_chart():
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, 3*pi)
    loop = (ArrangementPath(LinePath((1, 0, 0), (1, 0, 1))),
            ArrangementPath(LinePath((1, 0, 1), (1, 0, 0))))
    # Decision 50, B6: a sweep beyond one turn is outside the supported input range.
    with pytest.raises(TrimMembershipRefusal, match="input_range: B6"):
        MaterialDomain(1, support, (loop,)).contains_uv((.5, .5), 1e-9)


def _pointed_sector():
    from math import cos, sin

    from anygeometry import Cone

    support = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0, 1, 1, 0, 1)
    corner = (cos(1), sin(1), 1)
    loop = (ArrangementPath(LinePath((0, 0, 0), (1, 0, 1))),
            ArrangementPath(EllipticArc((0, 0, 1), (1, 0, 0), (0, 1, 0), 0, 1)),
            ArrangementPath(LinePath(corner, (0, 0, 0))))
    return MaterialDomain(1, support, (loop,))


def test_station_exactly_at_a_collapsed_apex_is_on_the_boundary():
    # Regression (R4 class F): an exact apex station had no angular lift.
    domain = _pointed_sector()
    apex = LinePath((0, 0, 0), (0, 0, 0))
    assert domain.contains(apex, 0, 1e-9)
    assert not domain.contains(apex, 0, 1e-9, boundary=False)


def test_station_beyond_the_apex_projects_to_its_own_side():
    # Regression (R4 classes F/H): a station on the far nappe lifted to a
    # negative chart radius and was refused.
    from math import cos, sin

    domain = _pointed_sector()
    near = (-1e-17*cos(.5), -1e-17*sin(.5), -1e-17)
    far = (-.5*cos(.5), -.5*sin(.5), -.5)
    assert domain.contains(LinePath(near, near), 0, 1e-9)
    assert not domain.contains(LinePath(far, far), 0, 1e-9)


def test_station_behind_the_axis_of_a_sector_chart_is_exterior():
    # Regression (R4 class F, k6): the station sits exactly at the angular cut
    # opposite the chart centre.
    from math import cos, sin

    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.5, 1)
    a, b = (cos(-.5), sin(-.5)), (cos(.5), sin(.5))
    loop = tuple(ArrangementPath(curve) for curve in (
        EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), -.5, 1), LinePath((*b, 0), (*b, 1)),
        EllipticArc((0, 0, 1), (1, 0, 0), (0, 1, 0), .5, -1), LinePath((*a, 1), (*a, 0))))
    domain = MaterialDomain(1, support, (loop,))
    assert domain.contains(LinePath((1, 0, .5), (1, 0, .5)), 0, 1e-9)
    for behind in ((-1, 0, .5), (-1e-12, 0, .5)):
        assert not domain.contains(LinePath(behind, behind), 0, 1e-9)


def _half_cylinder(start):
    from math import tau

    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_default_ordering import StoredChart

    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 7, 16.5, start, tau)
    top = 12.041451884327381
    loop = tuple(ArrangementPath(c) for c in (
        EllipticArc((0, 0, 7), (7, 0, 0), (0, 7, 0), 0, pi), LinePath((-7, 0, 7), (-7, 0, top)),
        EllipticArc((0, 0, top), (7, 0, 0), (0, 7, 7-top), pi, -pi), LinePath((7, 0, top), (7, 0, 7))))
    return AngularLoop.bind(StoredChart.bind(1, support), loop)


@pytest.mark.parametrize("start", [0, -1, 2, 3, pi/2])
def test_full_turn_loop_is_chained_through_the_chart_seam(start):
    # Regression (R4 hub loop closure): a loop crossing or ending on the seam
    # of a full-turn chart had no lift there and was refused.
    from math import tau

    loop = _half_cylinder(start)
    for angle, z, state in ((1.0, 7.5, "Interior"), (4.0, 7.5, "Exterior"), (1.0, 13.0, "Exterior")):
        u = (angle-start)/tau
        for copy in (-1, 0, 1):
            assert loop.classify(((u % 1)+copy, z/16.5), 1e-9) == state


def test_full_turn_query_just_outside_the_band_is_decided():
    # Regression: the angular lower bound sin(x/2) >= x/pi left a zone between
    # 0.64 and 1 band widths that could be neither cleared nor put on the boundary.
    from math import tau

    loop = _half_cylinder(2)
    for offset, state in ((1.2e-9, "Exterior"), (-1.2e-9, "Interior"), (.5e-9, "Boundary")):
        angle = -offset/7
        assert loop.classify((((angle-2)/tau) % 1, 9/16.5), 1e-9) == state


def test_full_turn_loop_that_winds_around_the_chart_is_refused():
    from math import tau

    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_default_ordering import StoredChart

    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, tau)
    loop = (ArrangementPath(EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, 0), 0, pi)),
            ArrangementPath(EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, 0), pi, pi)))
    with pytest.raises(TrimMembershipRefusal, match="winds around"):
        AngularLoop.bind(StoredChart.bind(1, support), loop).classify((.25, .25), 1e-9)


def test_full_turn_copies_are_one_true_turn_apart():
    # Codex review round 4 (high): chart copies were shifted by 1 in u, but a
    # binary64 full turn repeats every 2*pi/sweep. This query is 1.000000877e-9
    # from the boundary and inside the loop.
    from fractions import Fraction

    loop = _half_cylinder(pi/2)
    assert loop.classify((0.7500000000227365, Fraction(6, 11)), 1e-9) == "Interior"


def _wide_cone_sector(scale, height, low, high, start=-.5, sweep=1):
    from math import cos, sin

    from anygeometry import Cone

    support = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0, scale*height, height, start, sweep)
    a, b = (low*cos(.25), low*sin(.25), low/scale), (high*cos(.25), high*sin(.25), high/scale)
    loop = (ArrangementPath(LinePath((low, 0, low/scale), (high, 0, high/scale))),
            ArrangementPath(EllipticArc((0, 0, high/scale), (high, 0, 0), (0, high, 0), 0, .25)),
            ArrangementPath(LinePath(b, a)))
    if low:
        loop += (ArrangementPath(EllipticArc((0, 0, low/scale), (low, 0, 0), (0, low, 0), .25, -.25)),)
    return MaterialDomain(1, support, (loop,))


def test_exact_station_behind_the_axis_beyond_the_apex_projects_to_its_own_side():
    # Codex review round 4 (high): the cut fallback skipped the far-nappe half
    # turn and put this station at (+.5, 0, -.25), within .5 of the trim.
    domain = _wide_cone_sector(2, 1, 0, 2)
    station = (-.5, 0, -.25)
    assert not domain.contains(LinePath(station, station), 0, .5)


def test_station_whose_side_of_the_apex_is_open_is_refused():
    # Codex review round 4 (high): a chart radius enclosure across zero kept the
    # unrotated angle and answered Boundary; the true projection is exterior.
    domain = _wide_cone_sector(2**112, 1, 1, 5, 0, 1)
    station = EllipticArc((-2, 0, 0), (1, 0, 0), (0, 0, -1), 0, 1)
    with pytest.raises(TrimMembershipRefusal, match="no unique angular lift"):
        domain.contains(station, 2**-111, 2.25)


def _full_turn_seam_patch():
    """Full-turn unit cylinder starting at -pi; a cycle starts on the upward ruling at (-1, 0),
    which lies on the chart seam (the _float_cycle case (a) of the default route)."""
    import math
    from anygeometry.r4_angular_loop import AngularLoop

    def patch(a0, a1, z0, z1):
        point = lambda angle, z: (math.cos(angle), math.sin(angle), z)
        def arc(z):
            return EllipticArc((0., 0., z), (math.cos(a0), math.sin(a0), 0.), (-math.sin(a0), math.cos(a0), 0.),
                               0., a1-a0)
        return [arc(z0), LinePath(point(a1, z0), point(a1, z1)), arc(z1).subcurve(1., 0.),
                LinePath(point(a0, z1), point(a0, z0))]

    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., -math.pi, math.tau)
    domain = MaterialDomain(1, support, (tuple(ArrangementPath(c) for c in patch(2.5, math.pi-1e-10, 0., 1.)),))
    chart = domain._stored_angular_chart()
    return chart, AngularLoop.bind(chart, domain.boundaries[0])


def test_left_probe_on_a_full_turn_seam_ruling_uses_the_periodic_lift():
    from anygeometry.r4_angular_loop import left_probe
    chart, outer = _full_turn_seam_patch()
    ruling = LinePath((-1., 0., .2), (-1., 0., .8))            # upward, exactly on the seam angle pi
    point = left_probe(chart, ruling, 1e-9)
    assert outer.classify(point, 1e-9) == "Interior"           # left of an upward ruling at pi: angles below pi
    downward = LinePath((-1., 0., .8), (-1., 0., .2))
    assert outer.classify(left_probe(chart, downward, 1e-9), 1e-9) == "Exterior"


def test_left_probe_keeps_the_refusal_for_a_ruling_beyond_a_full_turn_cone_apex():
    """Codex #9 on the default route: the periodic lift of a ruling extension beyond the apex
    projects to the opposite meridian; the probe stays the original station refusal."""
    import math
    from anygeometry import Cone
    from anygeometry.r4_angular_loop import left_probe
    support = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 1., 1., -math.pi, math.tau)
    domain = MaterialDomain(1, support, ())
    chart = domain._stored_angular_chart()
    with pytest.raises(TrimMembershipRefusal, match="angular_loop_station"):
        left_probe(chart, LinePath((0., 0., 0.), (-1., 0., -1.)), 1e-9)
    left = left_probe(chart, LinePath((0., 0., 0.), (-1., 0., 1.)), 1e-9)    # regular nappe: lifted
    assert all(value.lo <= value.hi for value in left)


def test_left_probe_fallback_refuses_a_step_that_turns_near_the_apex():
    """Codex r3 (medium): on a full-turn cone with its apex at v = 1, a seam ruling whose midpoint
    radius is 8 tolerances lifts periodically, but the 32-tolerance normal step turns the probe by
    about 4 radians, far onto the other side; the fallback keeps the station refusal."""
    import math
    from anygeometry import Cone
    from anygeometry.r4_angular_loop import left_probe
    support = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 0., 1., -math.pi, math.tau)
    chart = MaterialDomain(1, support, ())._stored_angular_chart()
    with pytest.raises(TrimMembershipRefusal, match="angular_loop_station"):
        left_probe(chart, LinePath((-1.6e-8, 0., 1-1.6e-8), (0., 0., 1.)), 1e-9)


def test_left_probe_fallback_keeps_the_station_refusal_when_the_step_fails():
    """Codex r3 (low): a short radial line on the seam lifts periodically but has no chart
    tangent; the probe keeps the original station refusal, not angular_cell_ownership."""
    from anygeometry.r4_angular_loop import left_probe
    chart, _ = _full_turn_seam_patch()
    with pytest.raises(TrimMembershipRefusal, match="angular_loop_station"):
        left_probe(chart, LinePath((-1-1e-10, 0., .5), (-1+1e-10, 0., .5)), 1e-9)


def test_left_probe_fallback_refuses_a_height_step_across_the_apex():
    """Codex r4 (medium): a horizontal seam chord 65*2**-33 below a v = 1 apex has no angular turn,
    but its 32-tolerance height step reaches beyond the apex (negative chart radius, the opposite
    meridian); the fallback keeps the station refusal."""
    import math
    from anygeometry import Cone
    from anygeometry.r4_angular_loop import left_probe
    k = 2.**-33
    support = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 0., 1., -math.pi, math.tau)
    chart = MaterialDomain(1, support, ())._stored_angular_chart()
    with pytest.raises(TrimMembershipRefusal, match="angular_loop_station"):
        left_probe(chart, LinePath((-63*k, 16*k, 1-65*k), (-63*k, -16*k, 1-65*k)), 8*k)


def test_walk_clearance_of_a_published_box_across_the_apex_is_measured_by_radius_and_height():
    """Fold r4 merge (test_a_cone_tip_on_a_cylinder_wall[10.0]): a ruling's published enclosure reaches just
    beyond the apex (v < 0), where the lift's angle is not the points' angle. Clearance is then measured by the
    points' actual radii and heights alone, (rho - |r|)^2 + height^2, which holds for every angle; before, every such
    box stayed undecided and the walk refused at its depth limit."""
    from fractions import Fraction

    from anygeometry.exact_predicates import Canonical
    from anygeometry.r4_angular_loop import AngularLoop

    domain = _pointed_sector()
    loop = AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0])
    engine = Canonical(1)
    small = Fraction(1, 1000)
    enclosure = engine.box(Fraction(0)), engine.box(-small, small)
    radii = engine.box(Fraction(0), small)
    far = engine.box(Fraction(1, 2)), engine.box(Fraction(1, 2))
    assert loop._clear(engine, far, enclosure, Fraction(1, 10**9), radii=radii)
    # Within the band: a query patch point 2/1000 up the cone is at most ~0.0014 from those points.
    near = engine.box(Fraction(1, 2)), engine.box(2*small)
    assert not loop._clear(engine, near, enclosure, Fraction(1, 100), radii=radii)
    assert loop._clear(engine, near, enclosure, Fraction(1, 10**4), radii=radii)
