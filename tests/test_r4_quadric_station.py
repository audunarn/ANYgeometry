"""Source-bound station jets used by R4 material classification."""

from fractions import Fraction
from math import pi

import pytest

from anygeometry import Cone, Cylinder, GeometryError
from anygeometry.exact_predicates import Canonical, L_MAX, _BudgetExhausted
from anygeometry.quadric_algebra import QuadricSupport, RuledSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.quadric_supports import cone_support
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_quadric_station import quadric_station
from anygeometry.r4_trim_membership import experimental_trim_membership


def _contained(actual, boxes, slack=0):
    assert all(box.lo-slack <= Fraction(float(value)) <= box.hi+slack
               for value,box in zip(actual,boxes,strict=True))


@pytest.mark.parametrize("branch", [-1,1])
def test_quadratic_station_matches_the_selected_implicit_branch(branch):
    first = RuledSupport((0,0,0),(0,0,1),(1,0,0),1.)
    second = QuadricSupport.sphere((0.,0.,0.),2.)
    curve = QuadricIntersectionCurve(first,second,0.,0.5,branch)
    with experimental_trim_membership():
        point,velocity = quadric_station(Canonical(4),curve,0.)
    assert (point[2].lo > 0) if branch > 0 else (point[2].hi < 0)
    _contained(curve.evaluate(0.),point,Fraction(1,2**50))
    _contained(curve.derivative(0.),velocity,Fraction(1,2**50))


def test_linear_station_and_velocity_apply_the_stored_affine_transform():
    first = RuledSupport((0,0,0),(0,0,1),(1,0,0),5.)
    second = QuadricSupport("plane",(0,0,1),(0,0,1))
    curve = QuadricIntersectionCurve(first,second,0.,0.5)
    curve = curve.transformed(((1.,0.,2.,7.),(0.,-1.,0.,3.),(0.,0.,1.,-1.),(0.,0.,0.,1.)))
    with experimental_trim_membership():
        point,velocity = quadric_station(Canonical(4),curve,0.)
    _contained((14.,3.,0.),point)
    _contained((0.,-2.5,0.),velocity)


@pytest.mark.parametrize("mode,start,sweep,end,sign", [
    ("left_square",0.,0.25,0.,1.),
    ("right_square",0.25,-0.25,1.,-1.),
])
def test_exact_fold_keeps_the_limiting_parameter_tangent(mode,start,sweep,end,sign):
    first = RuledSupport((0,0,0),(0,0,1),(1,0,0),1.)
    second = QuadricSupport.sphere((1.,0.5,0.),0.5)
    curve = QuadricIntersectionCurve._make(first,second,start,sweep,1,mode)
    with experimental_trim_membership():
        point,velocity = quadric_station(Canonical(4),curve,end)
        interior,interior_velocity = quadric_station(Canonical(4),curve,0.5)
    _contained((1.,0.,0.),point)
    _contained((0.,0.,sign*0.5),velocity)
    _contained(curve.evaluate(0.5),interior,Fraction(1,2**49))
    _contained(curve.derivative(0.5),interior_velocity,Fraction(1,2**49))


def test_rounded_folds_and_poles_are_not_used_as_certified_stations():
    first = RuledSupport((0,0,0),(0,0,1),(1,0,0),1.)
    sphere = QuadricSupport.sphere((1.,0.5,0.),0.5)
    rounded = QuadricIntersectionCurve._make(first,sphere,2.**-55,0.25,1,"left_square")
    plane = QuadricSupport("plane",(0,0,0),(0,1,0))
    pole = QuadricIntersectionCurve._make(first,plane,0.,0.25,1,"linear")
    with experimental_trim_membership():
        # Owner decision 14 (2026-12-09): the anchored fold route now refuses this rounded fold
        # (typed budget refusal: its published small root c/q has q enclosing 0 at the anchor).
        # Old expectation: pytest.raises(GeometryError, match="not an exact double root").
        for level in range(L_MAX+1):
            with pytest.raises(_BudgetExhausted):
                quadric_station(Canonical(level),rounded,0.)
        with pytest.raises(_BudgetExhausted):
            quadric_station(Canonical(4),pole,0.)
    with pytest.raises(GeometryError,match="require the R4 material context"):
        quadric_station(Canonical(4),rounded,0.)


def test_material_station_uses_the_generated_cone_branch():
    from test_r4_cone_trim import frustum
    from anygeometry.r4_trim_membership import certificate_for, classify_station

    model,face = frustum()
    narrow = Cone((0,0,0),(0,0,1),(1,0,0),5,10,2,0,0.25)
    cylinder = Cylinder((3,0,0),(0,0,1),(1,0,0),4.5,2,-pi/2,pi)
    with experimental_angular_patch(),experimental_trim_membership():
        curve, = cone_support(narrow,cylinder,tolerance=2.**-40).curves
        certificate = certificate_for(model,face)
        assert classify_station(certificate,curve,0.5,2.**-40).state == "Interior"
        assert classify_station(certificate,curve,0.,2.**-40).state == "Boundary"


def test_second_order_quadratic_station_for_cylinder_and_offset_sphere():
    from anygeometry.r4_quadric_station import linear_branch_enclosure, station_from_definition

    first = RuledSupport((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.)
    # On the cylinder the equation reduces to z**2 = cos(theta).
    second = QuadricSupport("general", matrix=(1., 0., 0., 0., 1., 0., 0., 0., 1.),
                            linear=(-.5, 0., 0.), constant=-1.)
    curve = QuadricIntersectionCurve(first, second, 0., .5)

    # Owner decisions 13 and its test change (2026-12-09): the station encloses the evaluator's
    # binary64 outputs as well as the exact jet. (It used to pin that no rounded evaluation was
    # used at all, by monkeypatching evaluate/second_derivative to fail.)
    point, tangent, acceleration = station_from_definition(Canonical(1), curve, 0, second_order=True)
    _contained((1., 0., 1.), point)
    _contained((0., .5, 0.), tangent)
    _contained((-.25, 0., -.125), acceleration)
    _contained(curve.evaluate(0.), point)
    _contained(curve.derivative(0.), tangent)
    _contained(curve.second_derivative(0.), acceleration)

    lower, upper = Fraction(1, 8), Fraction(1, 4)
    engine = Canonical(1)
    enclosure = linear_branch_enclosure(engine, curve, engine.box(lower, upper))
    for parameter in (lower, upper):
        station, _ = station_from_definition(engine, curve, parameter)
        assert all(whole.lo <= part.lo <= part.hi <= whole.hi
                   for whole, part in zip(enclosure, station, strict=True))


def test_second_order_linear_station_uses_the_changing_ruling_root():
    from anygeometry.r4_quadric_station import station_from_definition

    first = RuledSupport((0, 0, 0), (0, 0, 1), (1, 0, 0), 2.)
    second = QuadricSupport("plane", (0, 0, 1), (-1, -2, 1))
    curve = QuadricIntersectionCurve(first, second, 0., .5)
    point, tangent, acceleration = station_from_definition(Canonical(1), curve, 0, second_order=True)
    _contained((2., 0., 3.), point)
    _contained((0., 1., 2.), tangent)
    _contained((-.5, 0., -.5), acceleration)
