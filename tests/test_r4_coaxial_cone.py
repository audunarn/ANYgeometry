"""Exact common-axis support and angular intersection controls."""

from math import pi

import pytest

from anygeometry import Cone, Cylinder, GeometryError
from anygeometry.quadric_supports import cone_support
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_cone_support import certified_parallel_section


@pytest.mark.parametrize("side", [-2,-1,1])
@pytest.mark.parametrize("axis_sign", [-1,1])
def test_coaxial_ring_clips_both_seam_intervals(side,axis_sign):
    gap = 2.**-55
    cone = Cone((0,0,0),(0,0,1),(1,0,0),5,9,2,0,pi/2)
    cylinder = Cylinder((0,0,0 if axis_sign > 0 else 2),(0,0,axis_sign),
                        (1,0,0),7,2,axis_sign*side*gap,axis_sign*gap)
    with experimental_angular_patch():
        result = cone_support(cone,cylinder,tolerance=gap/1024)
        assert result == cone_support(cylinder,cone,tolerance=gap/1024)
    assert len(result.curves) == int(side > 0)
    assert result.points == (((7.,0.,1.),) if side == -1 else ())
    if side == 1:
        arc, = result.curves
        assert arc.evaluate([0.,1.]).tolist() == [[7.,7*gap,1.],[7.,14*gap,1.]]


def test_coaxial_ring_preserves_a_rotated_sub_ulp_interval():
    gap = 2.**-55
    cone = Cone((0,0,0),(0,0,1),(1,0,0),5,9,2,0,pi)
    cylinder = Cylinder((0,0,0),(0,0,1),(0,1,0),7,2,0,gap)
    with experimental_angular_patch():
        arc, = cone_support(cone,cylinder,tolerance=gap/1024).curves
    assert arc.evaluate([0.,1.]).tolist() == [[0.,7.,1.],[-7*gap,7.,1.]]


def test_coaxial_major_sectors_have_two_disjoint_lifts():
    cone = Cone((0,0,0),(0,0,1),(1,0,0),5,9,2,-2.5,5.)
    cylinder = Cylinder((0,0,0),(0,0,1),(1,0,0),7,2,0.5,5.)
    with experimental_angular_patch():
        first,second = cone_support(cone,cylinder,tolerance=2.**-45).curves
    assert first.start_angle == -2.5
    assert first.start_angle+first.sweep_angle == pytest.approx(5.5-2*pi,abs=2.**-45,rel=0.)
    assert (second.start_angle,second.sweep_angle) == (0.5,2.)


def test_coincident_cones_distinguish_area_and_boundary_ruling():
    cone = Cone((0,0,0),(0,0,1),(1,0,0),5,9,2,0,pi/2)
    with experimental_angular_patch():
        for start,expected in ((-0.75,"empty"),(-0.5,"ruling"),(-0.25,"area")):
            other = Cone((0,0,2),(0,0,-1),(1,0,0),9,5,2,-start,-0.5)
            section = cone_support(cone,other,tolerance=2.**-45)
            assert section == cone_support(other,cone,tolerance=2.**-45)
            assert section.coincident == (expected == "area")
            if expected == "ruling":
                assert set(section.segments[0]) == {(5.,0.,0.),(9.,0.,2.)}
            else:
                assert not section.segments and not section.curves and not section.points


def test_distinct_axes_cannot_enter_the_coaxial_shortcut():
    cone = Cone((0,0,0),(0,0,1),(1,0,0),5,9,2,0,pi/2)
    cylinder = Cylinder((2.**-55,0,0),(0,0,1),(1,0,0),7,2)
    with pytest.raises(GeometryError,match="require the R4 angular context"):
        certified_parallel_section(cone,cylinder,1e-10,lambda: None)
    with experimental_angular_patch():
        assert certified_parallel_section(cone,cylinder,1e-10,lambda: None) is None
