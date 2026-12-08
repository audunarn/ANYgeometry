"""One finite support decision path for R4 member and plane events."""
from fractions import Fraction as F
import math

import pytest

from anygeometry import analytic_supports, member_arrangements
from anygeometry.arrangement_geometry import BezierPath, LinePath
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_support_events import lifted_harmonic_roots
from anygeometry.surfaces import Cylinder, Plane


def _cylinder(height=1.):
    return Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., height, 0., 1.)


def _unexpected(*_args, **_kwargs):
    pytest.fail("R4 support event was sent to the rounded trigonometric solver")


def test_closed_harmonic_endpoint_and_antipodal_root():
    zero, = lifted_harmonic_roots((0, 0, 1, 0, 0), 0, 1, lambda: None)
    assert zero.lo == zero.hi == 0
    opposite, = lifted_harmonic_roots((1, 1, 0, 0, 0), 0, 4, lambda: None)
    assert opposite.lo < opposite.hi
    assert float((opposite.lo+opposite.hi)/2) == math.pi/4


def test_members_use_exact_coefficients_and_each_finite_root(monkeypatch):
    monkeypatch.setattr(member_arrangements, "trigonometric_roots", _unexpected)
    support = _cylinder()
    line = LinePath((-2., 0., .5), (2., 0., .5))
    bezier = BezierPath(((-2., 0., .5), (0., 0., .5), (2., 0., .5)))
    on = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., 1.)
    outside = EllipticArc((.5, 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., 3.)
    with experimental_angular_patch():
        assert member_arrangements._support_roots(line, support, 1e-9, lambda: None) == (.25, .75)
        assert member_arrangements._support_roots(bezier, support, 1e-9, lambda: None) == (.25, .75)
        assert member_arrangements._support_roots(on, support, 1e-9, lambda: None) is None
        root, = member_arrangements._support_roots(outside, support, 1e-9, lambda: None)
        backwards, = member_arrangements._support_roots(outside.subcurve(1., 0.), support, 1e-9, lambda: None)
    assert root == pytest.approx(math.acos(-.25)/3, abs=1e-15)
    assert backwards == pytest.approx(1-root, abs=1e-15)


def test_plane_patch_branches_clip_before_witness_construction(monkeypatch):
    monkeypatch.setattr(analytic_supports, "trigonometric_roots", _unexpected)
    flat = Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.))
    parallel = Plane((.8, 0., 0.), (0., 1., 0.), (0., 0., 1.))
    oblique = Plane((0., 0., 0.), (1., 0., 1.), (0., 1., 0.))
    with experimental_angular_patch():
        flat_result = analytic_supports.plane_cylinder_support(flat, _cylinder())
        parallel_result = analytic_supports.plane_cylinder_support(parallel, _cylinder())
        oblique_result = analytic_supports.plane_cylinder_support(oblique, _cylinder(.8))
    cap, = flat_result.curves
    assert tuple(cap.center) == (0., 0., .5)
    assert cap.start_angle == 0. and cap.sweep_angle == 1.
    assert not flat_result.points
    (a, b), = parallel_result.segments
    assert a == pytest.approx((.8, .6, 0.), abs=1e-14)
    assert b == pytest.approx((.8, .6, 1.), abs=1e-14)
    clipped, = oblique_result.curves
    assert clipped.start_angle == pytest.approx(math.acos(.8), abs=1e-14)
    assert clipped.start_angle+clipped.sweep_angle == pytest.approx(1., abs=1e-14)
    assert abs(clipped.evaluate(0.)[2] - .8) < 1e-14
    assert not oblique_result.points


def test_plane_cylinder_root_isolation_cancellation_is_explicit():
    plane = Plane((.8, 0., 0.), (0., 1., 0.), (0., 0., 1.))
    with experimental_angular_patch(), pytest.raises(GeometryError, match="cancelled"):
        analytic_supports.plane_cylinder_support(plane, _cylinder(), cancellation_check=lambda: True)


@pytest.mark.parametrize("direction",[1,-1])
def test_plane_cylinder_native_default_sweep_preserves_generators_and_cap_intervals(direction):
    start = 0 if direction>0 else math.tau
    cylinder = Cylinder((0,0,0),(0,0,1),(1,0,0),5,1,start,direction*math.tau)
    vertical = Plane((0,0,0),(1,0,0),(0,0,1))
    oblique = Plane((0,0,0),(5,0,1),(0,1,0))
    with experimental_angular_patch():
        ruled = analytic_supports.plane_cylinder_support(vertical,cylinder)
        curved = analytic_supports.plane_cylinder_support(oblique,cylinder)
    assert not ruled.curves and not ruled.points
    endpoints = sorted(point for segment in ruled.segments for point in segment)
    expected = sorted((x,0,z) for x in (-5,5) for z in (0,1))
    for point,reference in zip(endpoints,expected,strict=True):
        assert point==pytest.approx(reference,abs=1e-10)
    assert not curved.segments and not curved.points
    ranges = sorted(sorted((arc.start_angle,arc.start_angle+arc.sweep_angle)) for arc in curved.curves)
    for bounds,reference in zip(ranges,((0,math.pi/2),(3*math.pi/2,math.tau)),strict=True):
        assert bounds==pytest.approx(reference,abs=1e-14)
    for arc in curved.curves:
        assert direction*arc.sweep_angle>0
        for x,y,z in arc.evaluate((0.,.5,1.)):
            assert x*x+y*y==pytest.approx(25)
            assert z==pytest.approx(x/5,abs=1e-12)
            assert -1e-12<=z<=1+1e-12


def test_plane_cylinder_rejects_the_next_sweep_above_the_true_period():
    cylinder = Cylinder((0,0,0),(0,0,1),(1,0,0),5,1,0,math.nextafter(math.tau,math.inf))
    plane = Plane((0,0,0),(1,0,0),(0,0,1))
    with experimental_angular_patch(), pytest.raises(GeometryError,match="unbound_full_or_multiple_turn"):
        analytic_supports.plane_cylinder_support(plane,cylinder)


def test_binary64_member_stations_preserve_each_cylinder_root():
    from anygeometry.r4_support_events import R4SupportRefusal

    cylinder = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2)
    with experimental_angular_patch():
        for start, end in ((-2**57, 2**57), (2**57, -2**57)):
            line = LinePath((start, 0, 1), (end, 0, 1))
            with pytest.raises(R4SupportRefusal, match="distinct cylinder roots"):
                member_arrangements._support_roots(line, cylinder, 0, lambda: None)
        diameter = LinePath((-1, 0, 1), (1, 0, 1))
        assert member_arrangements._support_roots(diameter, cylinder, 0, lambda: None) == (0., 1.)
        near_end = LinePath((2**57, 0, 1), (0, 0, 1))
        with pytest.raises(R4SupportRefusal, match="output endpoint"):
            member_arrangements._support_roots(near_end, cylinder, 0, lambda: None)
