from math import cos, inf, nextafter, pi, sin, sqrt, tau

import numpy as np
import pytest

from anygeometry import Cylinder, GeometryError
from anygeometry.analytic_supports import cylinder_cylinder_support
from anygeometry.r4_angular_patch import angular_patch_contains, experimental_angular_patch


def _skew(*, height=8, start=0., sweep=pi/2):
    return (Cylinder((0,0,-height/2),(0,0,1),(1,0,0),5,height,start,sweep),
            Cylinder((-10,1,0),(1,0,0),(0,1,0),3,20,-1.5,3))


@pytest.mark.parametrize(("height","start","sweep","y","seam_owner"), (
    (8,0.,pi/2,1+3*cos(1.5),1),
    (8,.5,.8,5*sin(.5),0),
    (2,0.,pi/2,1+sqrt(8),None),
))
def test_native_competing_seams_and_caps_share_the_exact_skew_fold(height,start,sweep,y,seam_owner):
    a,b = _skew(height=height,start=start,sweep=sweep)
    with experimental_angular_patch():
        result = cylinder_cylinder_support(a,b)
        assert result == cylinder_cylinder_support(b,a)
        assert len(result.curves) == 2 and not result.points
        for side,curve in zip((-1,1),result.curves,strict=True):
            first,last = curve.evaluate((0.,1.))
            assert tuple(last) == (3.,4.,0.)
            assert first == pytest.approx((sqrt(25-y*y),y,side*sqrt(9-(y-1)**2)))
            assert tuple(curve.derivative(1.)) != (0.,0.,0.)
            seams,fold = curve.endpoint_seams
            assert not fold
            assert tuple(seam.owner for seam in seams) == (() if seam_owner is None else (seam_owner,))
            for point in curve.evaluate(np.linspace(0,1,9)):
                x,yv,z = point
                assert x*x+yv*yv == pytest.approx(25)
                assert (yv-1)**2+z*z == pytest.approx(9)
                assert all(angular_patch_contains(shape,point,1e-9) for shape in (a,b))


def test_native_sources_preserve_the_fold_under_rotated_frames_and_reversed_sweep():
    # A signed permutation and an integral shift retain exact stored frames.
    shift = (4.,-2.,1.)
    def frame(p):
        return p[2],p[0],p[1]
    def world(p):
        return tuple(x+y for x,y in zip(frame(p),shift,strict=True))
    a,b = _skew()
    rotated = tuple(Cylinder(world(shape.origin),frame(shape.axis),frame(shape.radial_direction),
                             shape.radius,shape.height,shape.start_angle+shape.sweep_angle,-shape.sweep_angle)
                    for shape in (a,b))
    with experimental_angular_patch():
        reference = cylinder_cylinder_support(a,b)
        result = cylinder_cylinder_support(*rotated)
    assert len(result.curves) == len(reference.curves) == 2
    assert {tuple(curve.evaluate(1.)) for curve in result.curves} == {world((3.,4.,0.))}
    actual = np.asarray(sorted(tuple(curve.evaluate(0.)) for curve in result.curves))
    expected = np.asarray(sorted(world(curve.evaluate(0.)) for curve in reference.curves))
    assert actual == pytest.approx(expected)


def test_zero_native_seam_coalesces_with_an_algebraic_fold():
    a = Cylinder((0,0,-6),(0,0,1),(1,0,0),5,12,0,pi/2)
    b = Cylinder((-8,-.5,0),(1,0,0),(0,1,0),5,16,0,.7)
    with experimental_angular_patch():
        result = cylinder_cylinder_support(a,b)
        assert result == cylinder_cylinder_support(b,a)
    branch, = result.curves
    assert not result.points
    assert tuple(branch.evaluate(1.)) == pytest.approx((sqrt(19)/2,4.5,0.))
    assert branch.curve.branch.end.fold
    assert branch.curve.branch.end.root.lower < branch.curve.branch.end.root.upper
    seam, = branch.endpoint_seams[1]
    assert seam.owner == 1 and seam.angle == 0


def test_native_nonparallel_support_checks_cancellation_and_can_prove_separation():
    a,b = _skew()
    separated = Cylinder((-10,40,0),b.axis,b.radial_direction,b.radius,b.height,b.start_angle,b.sweep_angle)
    with experimental_angular_patch():
        result = cylinder_cylinder_support(a,separated)
        assert not (result.curves or result.points or result.segments)
        with pytest.raises(GeometryError,match="cancelled"):
            cylinder_cylinder_support(a,b,cancellation_check=lambda: True)


@pytest.mark.parametrize("direction",[1,-1])
def test_native_default_full_turn_skew_cylinders_keep_four_axially_clipped_branches(direction):
    offset = tau if direction<0 else 0
    first = Cylinder((0,0,.5),(0,0,1),(1,0,0),5,.5,pi/2+offset,direction*tau)
    second = Cylinder((-10,1,0),(1,0,0),(0,1,0),3,20,offset,direction*tau)
    expected = sorted((sign*sqrt(25-y*y),y,z) for z in (.5,1)
                      for y in (1-sqrt(9-z*z),1+sqrt(9-z*z)) for sign in (-1,1))
    with experimental_angular_patch():
        result = cylinder_cylinder_support(first,second)
        assert result==cylinder_cylinder_support(second,first)
    assert len(result.curves)==4 and not result.points
    actual = sorted(tuple(point) for curve in result.curves for point in curve.evaluate((0.,1.)))
    assert np.asarray(actual)==pytest.approx(np.asarray(expected))
    assert all(not any(curve.endpoint_seams) for curve in result.curves)


def test_native_skew_still_refuses_a_stored_sweep_above_the_exact_period():
    first,second = _skew(sweep=nextafter(tau,inf))
    with experimental_angular_patch():
        with pytest.raises(GeometryError,match="unbound_full_or_multiple_turn"):
            cylinder_cylinder_support(first,second)
