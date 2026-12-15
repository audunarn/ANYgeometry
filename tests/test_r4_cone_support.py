"""Certified native generators from the plane-through-apex route."""
from fractions import Fraction
from math import pi

import pytest

from anygeometry import Cone, GeometryError, Plane
from anygeometry.quadric_supports import cone_support, plane_cone_support
from anygeometry.r4_angular_patch import experimental_angular_patch


@pytest.mark.parametrize("sweep_sign", [1, -1])
@pytest.mark.parametrize("height_sign", [1, -1])
@pytest.mark.parametrize("side", [-1, 0, 1])
def test_apex_plane_seam_admission_and_plane_witness(sweep_sign,height_sign,side):
    slope = sweep_sign*side*2.**-55
    tolerance = 2.**-65
    plane = Plane((0.,0.,0.), (1.,slope,0.), (0.,0.,1.))
    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,10.,height_sign*2.,0.,sweep_sign*pi/2)
    with experimental_angular_patch():
        result = plane_cone_support(plane, cone, tolerance=tolerance)
        assert result == cone_support(cone, plane, tolerance=tolerance)
        assert result == cone_support(plane, cone, tolerance=tolerance)
    assert len(result.segments) == int(side >= 0)
    assert not result.points
    for segment in result.segments:
        for x,y,z in segment:
            assert abs(Fraction(y)-Fraction(slope)*Fraction(x)) <= Fraction(tolerance)
            assert z in (0.,height_sign*2.)
            if side:
                assert y*slope > 0.
            else:
                assert y == 0.


def test_apex_plane_tangent_generator_and_apex_only_contact():
    regular = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,10.,2.,0.,pi/2)
    tangent = Plane((5.,0.,0.), (0.,1.,0.), (5.,0.,2.))
    pointed = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 0.,5.,2.,0.,pi/2)
    apex_plane = Plane((0.,0.,0.), (1.,0.,0.), (0.,1.,0.))
    with experimental_angular_patch():
        result = plane_cone_support(tangent, regular, tolerance=2.**-65)
        assert result.segments == (((5.,0.,0.), (10.,0.,2.)),)
        assert not result.points
        result = plane_cone_support(apex_plane, pointed, tolerance=2.**-65)
        assert not result.segments
        assert result.points == ((0.,0.,0.),)



def test_through_apex_route_keeps_the_equal_radius_support_refusal():
    plane = Plane((0.,0.,0.),(1.,0.,0.),(0.,0.,1.))
    cone = Cone((0.,0.,0.),(0.,0.,1.),(1.,0.,0.),5.,5.,2.,0.,pi/2)
    with experimental_angular_patch(), pytest.raises(GeometryError, match="equal radii"):
        plane_cone_support(plane, cone)



@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("height_sign", [-1, 1])
def test_axis_normal_section_keeps_the_authored_seam_interval(side, direction, height_sign):
    width = 2.**-55
    start, end = side*width, 0.
    if direction > 0:
        start, end = end, start
    plane = Plane((0.,0.,height_sign), (2.,0.,0.), (0.,-3.,0.))
    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,10.,height_sign*2.,start,end-start)
    with experimental_angular_patch():
        section = plane_cone_support(plane, cone, tolerance=2.**-65)
        assert section == cone_support(cone, plane, tolerance=2.**-65)
        assert section == cone_support(plane, cone, tolerance=2.**-65)
    arc, = section.curves
    assert (arc.start_angle,arc.sweep_angle) == (start,end-start)
    assert not section.segments and not section.points
    assert arc.evaluate([0.,1.]).tolist() == [
        [7.5,7.5*start,float(height_sign)], [7.5,7.5*end,float(height_sign)],
    ]


def test_axis_normal_section_respects_the_finite_caps():
    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,10.,2.,0.,pi/2)
    tolerance = 2.**-45
    with experimental_angular_patch():
        for station, count in ((-tolerance/2,0), (0.,1), (2.,1), (2.+tolerance/2,0)):
            plane = Plane((0.,0.,station), (1.,0.,0.), (0.,1.,0.))
            result = plane_cone_support(plane, cone, tolerance=tolerance)
            assert len(result.curves) == count
            assert not result.points and not result.segments


def test_axis_normal_section_refuses_unrepresentable_carrier():
    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,6.,3.,0.,pi/2)
    plane = Plane((0.,0.,1.), (1.,0.,0.), (0.,1.,0.))
    with experimental_angular_patch():
        assert len(plane_cone_support(plane, cone, tolerance=2.**-45).curves) == 1
        with pytest.raises(GeometryError, match="arc exceeds its positional tolerance"):
            plane_cone_support(plane, cone, tolerance=2.**-60)



@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("height_sign", [-1, 1])
def test_oblique_ellipse_preserves_both_seam_endpoints(side, direction, height_sign):
    width = 2.**-55
    start, end = side*width, 0.
    if direction > 0:
        start, end = end, start
    tilt = height_sign*width
    plane = Plane((0.,0.,height_sign), (1.,0.,0.), (0.,1.,tilt))
    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,10.,height_sign*2.,start,end-start)
    tol = 2.**-65
    with experimental_angular_patch():
        section = cone_support(cone, plane, tolerance=tol)
        assert section == cone_support(plane, cone, tolerance=tol)
    arc, = section.curves
    points = arc.evaluate([0.,0.5,1.])
    assert (points[0,1],points[-1,1]) == pytest.approx((7.5*start,7.5*end),abs=tol,rel=0.)
    assert points[0,1] != points[-1,1]
    for x,y,z in points:
        assert abs(Fraction(z)-height_sign-Fraction(tilt)*Fraction(y)) <= Fraction(tol)


def test_oblique_ellipse_splits_at_both_crossings_of_the_upper_cap():
    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,10.,2.,-1.,2.)
    plane = Plane((0.,0.,1.), (1.,0.,0.15), (0.,1.,0.))
    with experimental_angular_patch():
        result = cone_support(plane, cone, tolerance=1e-12)
    first, second = result.curves
    assert not result.points
    assert first.evaluate(1.)[2] == pytest.approx(2., abs=1e-12,rel=0.)
    assert second.evaluate(0.)[2] == pytest.approx(2., abs=1e-12,rel=0.)
    assert first.evaluate(1.)[1] < 0 < second.evaluate(0.)[1]
    assert first.evaluate(0.5)[2] < 2 and second.evaluate(0.5)[2] < 2


def test_oblique_ellipse_retains_the_isolated_lower_cap_contact():
    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,10.,2.,0.,1.)
    # Use a shallow exact slope that gives a tangent at the lower-cap seam.
    plane = Plane((0.,0.,-0.625), (8.,0.,1.), (0.,1.,0.))
    below = Plane((0.,0.,-0.625-2.**-48), (8.,0.,1.), (0.,1.,0.))
    with experimental_angular_patch():
        contact = cone_support(cone,plane,tolerance=2.**-55)
        empty = cone_support(cone,below,tolerance=2.**-55)
    assert contact.points == ((5.,0.,0.),)
    assert not contact.curves and not empty.curves and not empty.points



def test_certified_cone_section_cannot_run_from_the_dormant_context():
    from anygeometry.r4_cone_support import certified_plane_section

    with pytest.raises(GeometryError, match="require the R4 angular context"):
        certified_plane_section(None,None,0.,lambda: pytest.fail("geometry work ran in dormant context"))



@pytest.mark.parametrize("gradient", [-0.5,-0.75])
@pytest.mark.parametrize("direction", [-1,1])
@pytest.mark.parametrize("exponent", [55,64])
def test_projective_conics_keep_sub_ulp_sweeps(gradient,direction,exponent):
    from math import tau
    from anygeometry.nurbs import NurbsCurve, nurbs_from_record, nurbs_record

    sweep = direction*2.**-exponent
    intercept = 1.-7*gradient
    tolerance = abs(sweep)/1024
    assert tau+sweep == tau
    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,9.,2.,tau,sweep)
    plane = Plane((0.,0.,intercept), (1.,0.,gradient), (0.,1.,0.))
    with experimental_angular_patch():
        result = cone_support(cone,plane,tolerance=tolerance)
        assert result == cone_support(plane,cone,tolerance=tolerance)
    curve, = result.curves
    assert isinstance(curve,NurbsCurve) and curve.degree == 2 and curve.rational
    reloaded = nurbs_from_record(nurbs_record(curve))
    points = curve.evaluate([0.,0.5,1.])
    assert (points == reloaded.evaluate([0.,0.5,1.])).all()
    assert points[-1,1]-points[0,1] == pytest.approx(7*sweep,abs=tolerance,rel=0.)
    for x,y,z in points:
        assert abs(Fraction(z)-Fraction(intercept)-Fraction(gradient)*Fraction(x)) <= tolerance


def test_hyperbola_clips_to_the_finite_section_across_two_poles():
    from math import tau

    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,9.,2.,-pi,tau)
    plane = Plane((0.,0.,6.25), (1.,0.,-0.75), (0.,1.,0.))
    with experimental_angular_patch():
        result = cone_support(cone,plane,tolerance=1e-11)
    curve, = result.curves
    assert not result.points
    assert curve.evaluate(0.)[2] == pytest.approx(2.,abs=1e-11)
    assert curve.evaluate(1.)[2] == pytest.approx(2.,abs=1e-11)
    assert curve.evaluate(0.5)[2] == pytest.approx(1.,abs=1e-11)


def test_hyperbola_keeps_the_negative_denominator_section():
    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,9.,2.,3.,0.25)
    plane = Plane((0.,0.,-4.25), (1.,0.,-0.75), (0.,1.,0.))
    with experimental_angular_patch():
        result = cone_support(cone,plane,tolerance=1e-11)
    curve, = result.curves
    for x,y,z in curve.evaluate([0.,0.5,1.]):
        assert 0. < z < 2.
        assert z == pytest.approx(-4.25-0.75*x,abs=1e-11)
        assert x*x+y*y == pytest.approx((5.+2*z)**2,abs=1e-11)


def test_hyperbola_preserves_an_isolated_upper_cap_contact():
    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,9.,2.,-1.,2.)
    plane = Plane((0.,0.,8.75), (1.,0.,-0.75), (0.,1.,0.))
    with experimental_angular_patch():
        result = cone_support(cone,plane,tolerance=2.**-55)
    assert result.points == ((9.,0.,2.),)
    assert not result.curves and not result.segments



def test_projective_conic_keeps_a_control_at_the_trig_quadrant_cut():
    cone = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 5.,10.,2.5,0.,pi/2)
    plane = Plane((0.,0.,6.25), (1.,0.,-0.75), (0.,1.,0.))
    tolerance = 2.**-36
    with experimental_angular_patch():
        section = cone_support(cone,plane,tolerance=tolerance)
    curve, = section.curves
    assert len(curve.controls) == 5
    first,middle,last = curve.evaluate([0.,0.5,1.])
    assert tuple(first) == (7.,0.,1.)
    assert last[2] == pytest.approx(2.5,abs=tolerance,rel=0.)
    assert 1. < middle[2] < 2.5
    assert all(abs(z-6.25+0.75*x) <= tolerance for x,y,z in (first,middle,last))



@pytest.mark.parametrize("direction", [-1,1])
def test_extrapolated_cone_branch_does_not_obstruct_a_finite_cone_chart(direction):
    sweep = direction*2.**-48
    narrow = Cone((0,0,0),(0,0,1),(1,0,0),5,9,2,0,sweep)
    other = Cone((2,0,0),(0,0,1),(1,0,0),4,6,2,-pi/2,pi)
    with experimental_angular_patch():
        result = cone_support(narrow,other,tolerance=abs(sweep)/1024)
        assert result == cone_support(other,narrow,tolerance=abs(sweep)/1024)
    assert not result.segments and not result.points
    curve, = result.curves
    assert curve.evaluate(0.)[1] != curve.evaluate(1.)[1]



@pytest.mark.parametrize("other_kind", ["cylinder","cone"])
@pytest.mark.parametrize("direction", [-1,1])
@pytest.mark.parametrize("exponent", [55,64])
def test_parallel_cone_chart_preserves_source_sweep_near_full_turn(other_kind,direction,exponent):
    from math import tau
    from anygeometry import Cylinder

    sweep = direction*2.**-exponent
    tolerance = abs(sweep)/1024
    narrow = Cone((0,0,0),(0,0,1),(1,0,0),5,9,2,tau,sweep)
    if other_kind == "cylinder":
        other = Cylinder((3,0,0),(0,0,1),(1,0,0),4,2,-pi/2,pi)
    else:
        other = Cone((2,0,0),(0,0,1),(1,0,0),4,6,2,-pi/2,pi)
    with experimental_angular_patch():
        result = cone_support(narrow,other,tolerance=tolerance)
        assert result == cone_support(other,narrow,tolerance=tolerance)
    curve, = result.curves
    first,last = curve.evaluate([0.,1.])
    assert first[0] == last[0] == 7. and first[2] == last[2] == 1.
    assert curve.sweep_angle == sweep
    assert last[1]-first[1] == pytest.approx(7*sweep,abs=tolerance,rel=0.)



def test_unqualified_cone_chart_refuses_collapsed_limits_on_either_operand():
    from math import tau
    from anygeometry import Cylinder
    from anygeometry.quadric_supports import charts_support

    cone = Cone((0,0,0),(0,0,1),(1,0,0),5,9,2,tau,2.**-55)
    cylinder = Cylinder((3,0,0),(0,0,1),(1,0,0),4,2,-pi/2,pi)
    with experimental_angular_patch():
        for first,second in ((cone,cylinder),(cylinder,cone)):
            with pytest.raises(GeometryError,match="lacks distinct authored angular limits"):
                charts_support(first,second,tolerance=2.**-65)
