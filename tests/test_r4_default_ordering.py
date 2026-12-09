from math import pi, tau

import pytest

from anygeometry import Cone, Cylinder, Plane
from anygeometry import material_arrangement
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.r4_angular_patch import AngularPatchRefusal
from anygeometry.r4_default_ordering import StoredChart, order_outgoing, require_plane_seam
from anygeometry.r4_trim_membership import TrimMembershipRefusal


def cylinder(sweep=tau):
    return Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, sweep)


@pytest.mark.parametrize("sign", [1, -1])
def test_full_turn_arc_keeps_separate_lifts_for_the_two_seam_ends(sign):
    domain = MaterialDomain(1, cylinder(sign*tau), ())
    arc = EllipticArc((0, 0, .25), (1, 0, 0), (0, 1, 0), 0, sign*tau)
    assert tuple(domain.uv(arc, 0)) == (0, .25)
    assert tuple(domain.uv(arc, 1)) == (1, .25)
    reversed_arc = arc.subcurve(1, 0)
    assert tuple(domain.uv(reversed_arc, 0)) == (1, .25)
    assert tuple(domain.uv(reversed_arc, 1)) == (0, .25)


def test_full_turn_arc_crossing_seam_uses_one_lift():
    domain = MaterialDomain(1, cylinder(), ())
    arc = EllipticArc((0, 0, .25), (1, 0, 0), (0, 1, 0), -.5, .75)
    first = domain.uv(arc, 0)[0]
    last = domain.uv(arc, 1)[0]
    assert first > .9
    assert last > 1
    assert last-first == pytest.approx(.75/tau)


def test_full_turn_rejects_unbound_arc_and_axis_crossing():
    domain = MaterialDomain(1, cylinder(), ())
    arc = EllipticArc((.25, 0, .25), (1, 0, 0), (0, 1, 0), 0, pi/4)
    with pytest.raises(TrimMembershipRefusal, match="circular transverse"):
        domain.uv(arc, 0)
    with pytest.raises(TrimMembershipRefusal, match="azimuth axis"):
        domain.uv(LinePath((1, 0, 0), (-1, 0, 1)), 0)


def test_periodic_cone_line_inherits_outgoing_ray_at_apex():
    support = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0, 1, 1, 0, tau)
    domain = MaterialDomain(1, support, ())
    line = LinePath((0, 0, 0), (0, 1, 1))
    assert tuple(domain.uv(line, 0)) == pytest.approx((.25, 0))
    assert tuple(domain.uv(line, 1)) == pytest.approx((.25, 1))


def test_default_cycle_order_separates_rays_below_old_angle_group():
    chart = StoredChart.bind(1, cylinder(pi/2))
    gap = 2**-52
    edges = [ArrangementPath(LinePath((1, 0, 0), (1, shift, 1))) for shift in (-gap, 0, gap)]
    outgoing = [[(None, None, i, True) for i in range(3)]]
    order_outgoing(chart, edges, outgoing, lambda: None)
    assert [item[2] for item in outgoing[0]] == [2, 1, 0]
    edges[2] = ArrangementPath(LinePath((1, 0, 0), (1, 0, .5)))
    with pytest.raises(TrimMembershipRefusal, match="tie is not separable"):
        order_outgoing(chart, edges, outgoing, lambda: None)


def test_default_cycle_walk_uses_certified_cylinder_order(monkeypatch):
    support = cylinder(pi/2)
    def ring(z):
        return EllipticArc((0, 0, z), (1, 0, 0), (0, 1, 0), 0, pi/2)

    lower, upper = ring(0), ring(1)
    boundaries = tuple(ArrangementPath(curve) for curve in (
        lower, LinePath(lower.evaluate(1), upper.evaluate(1)),
        upper.subcurve(1, 0), LinePath(upper.evaluate(0), lower.evaluate(0)),
    ))
    domain = MaterialDomain(1, support, (boundaries,))

    def rounded_order(*args):
        pytest.fail("default cylindrical cycle required a rounded tangent")

    monkeypatch.setattr(material_arrangement, "_outgoing_entries", rounded_order)
    result = arrange_material(domain, (ArrangementPath(ring(.5)),), tolerance=1e-8, area_tolerance=1e-8)
    assert len(result.cells) == 2
    assert result.area == pytest.approx(1)


def test_plane_seam_distinguishes_exact_incidence_and_unproved_close_ruling():
    support = cylinder(pi/2)
    exact_plane = Plane((0, 0, 0), (1, 0, 0), (0, 0, 1))
    separated = Plane((0, 1e-4, 0), (1, 0, 0), (0, 0, 1))
    unresolved = Plane((0, 1e-14, 0), (1, 0, 0), (0, 0, 1))
    require_plane_seam(exact_plane, support, 1e-9, (1, 2))
    require_plane_seam(separated, support, 1e-9, (1, 2))
    with pytest.raises(AngularPatchRefusal, match="uncertified_seam_ruling"):
        require_plane_seam(unresolved, support, 1e-9, (1, 2))



@pytest.mark.parametrize("sign", [1, -1])
def test_default_cone_orders_the_limiting_rays_at_an_apex(sign):
    support = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0, 1, 1, 0, sign*pi/2)
    chart = StoredChart.bind(1, support)
    rays = ((1, 0, 1), (1, sign, 1), (0, sign, 1))
    edges = [ArrangementPath(LinePath((0, 0, 0), ray)) for ray in rays]
    edges[1] = ArrangementPath(LinePath(rays[1], (0, 0, 0)))
    outgoing = [[(None, None, 0, True), (None, None, 2, True), (None, None, 1, False)]]
    order_outgoing(chart, edges, outgoing, lambda: None)
    assert [item[2] for item in outgoing[0]] == [2, 1, 0]
    edges[2] = ArrangementPath(LinePath((0, 0, 0), (2, 2*sign, 2)))
    with pytest.raises(TrimMembershipRefusal, match="azimuths cannot be separated"):
        order_outgoing(chart, edges, outgoing, lambda: None)
    edges[2] = ArrangementPath(LinePath((0, sign, 1), (0, sign, 2)))
    with pytest.raises(TrimMembershipRefusal, match="mixes regular and collapsed"):
        order_outgoing(chart, edges, outgoing, lambda: None)


def test_default_rotated_cone_membership_proves_the_band(monkeypatch):
    from anygeometry import GeometryModel
    from test_cone_material_arrangement import _facet

    model, face, domain = _facet((.3, -.5, .8), (1, 0, 0))
    tolerance = model.tolerance.length

    def rounded(*args):
        pytest.fail("admitted cone membership used the rounded chart winding")

    monkeypatch.setattr(MaterialDomain, "uv", rounded)
    monkeypatch.setattr(GeometryModel, "face_trim_loops_uv", rounded)
    assert model.face_contains_uv(face, (.5, .5))
    assert not model.face_contains_uv(face, (-.05, .5))
    assert domain.contains_loop(domain.boundaries[0], (0, .5), tolerance, boundary=True)
    assert not domain.contains_loop(domain.boundaries[0], (0, .5), tolerance, boundary=False)
    point = domain.support.evaluate(.5, .5)
    assert domain.contains(LinePath(point, point), 0, tolerance)
    with pytest.raises(TrimMembershipRefusal, match="error exceeds the membership band"):
        domain.contains_loop(domain.boundaries[0], (0, .5), 0)


def test_proved_default_cone_cycle_walk_skips_rounded_order(monkeypatch):
    from test_cone_material_arrangement import _facet, _generator, _ring

    model, _, domain = _facet((.3, -.5, .8), (1, 0, 0))

    def rounded(*args):
        pytest.fail("default conical cycle required a rounded endpoint order")

    monkeypatch.setattr(material_arrangement, "_outgoing_entries", rounded)
    result = arrange_material(domain, (_generator(domain.support, .3), _ring(domain.support, .6)),
                              tolerance=model.tolerance.length, area_tolerance=1e-8)
    assert len(result.cells) == 4
