from fractions import Fraction
from math import inf, nextafter, sqrt, tau

import pytest

from anygeometry import Cylinder, GeometryError
from anygeometry.analytic_supports import cylinder_cylinder_support, undecidable_contact
from anygeometry.exact_predicates import Canonical, L_MAX
from anygeometry.r4_angular_patch import AngularPatchRefusal, angular_patch_contains, experimental_angular_patch
from anygeometry.r4_support_events import R4SupportRefusal


def cylinder(x, z=0, *, radius=5, height=3, axis=(0,0,1), radial=(1,0,0), start=-3., sweep=6.):
    return Cylinder((x,0,z), axis, radial, radius, height, start, sweep)


def support(first, second, tolerance=.001):
    result = cylinder_cylinder_support(first, second, tolerance=tolerance)
    assert result == cylinder_cylinder_support(second, first, tolerance=tolerance)
    return result


def test_exact_finite_generators_opposite_axes_and_offset_origin():
    a = cylinder(0)
    b = cylinder(6, z=4, height=2, axis=(0,0,-1), radial=(0,1,0))
    with experimental_angular_patch():
        result = support(a,b,0)
    assert result.segments == (((3.,-4.,2.), (3.,-4.,3.)), ((3.,4.,2.), (3.,4.,3.)))
    assert support(a,b,0) == result


def test_irrational_original_stations_before_angular_clipping():
    a = cylinder(0, radius=1, start=.5, sweep=1)
    b = cylinder(1, radius=1)
    with experimental_angular_patch():
        result = support(a,b,1e-12)
    assert len(result.segments) == 1
    p, q = result.segments[0]
    assert p == (.5, sqrt(.75), 0.) and q == (.5, sqrt(.75), 3.)


def test_irrational_station_cannot_emit_zero_tolerance_binary_witness():
    with experimental_angular_patch(), pytest.raises(R4SupportRefusal, match="rounding or positional bound"):
        support(cylinder(0, radius=1), cylinder(1, radius=1), 0)


def test_irrational_root_can_be_rejected_before_it_needs_a_binary_witness():
    with experimental_angular_patch():
        result = support(cylinder(0, radius=1, start=-.1, sweep=.2), cylinder(1, radius=1), 0)
    assert not result.segments and not result.points


def test_rounding_witness_first_would_reverse_the_seam_verdict():
    # The exact upper angle, the sum of these two stored numbers, falls
    # strictly between the binary witness's azimuth and the true pi/3 root.
    a = cylinder(0, radius=1, start=1e-16, sweep=1.0471975511965976)
    b = cylinder(1, radius=1)
    assert angular_patch_contains(a, (.5, sqrt(.75), 1.), 0)
    with experimental_angular_patch():
        assert not support(a,b,0).segments


@pytest.mark.parametrize(("second", "x"), (
    (cylinder(10, radial=(-1,0,0)), 5.),
    (cylinder(3, radius=2), 5.),
))
def test_external_and_internal_exact_tangency(second, x):
    with experimental_angular_patch():
        assert support(cylinder(0), second, 0).segments == (((x,0.,0.), (x,0.,3.)),)


def test_axial_point_and_gap_intervals():
    with experimental_angular_patch():
        assert support(cylinder(0), cylinder(6,z=3)).points == ((3.,-4.,3.), (3.,4.,3.))
        assert not support(cylinder(0), cylinder(6,z=4)).segments
        with pytest.raises(R4SupportRefusal, match="axial cylinder gap"):
            support(cylinder(0), cylinder(6,z=3.125), .125)
        with pytest.raises(R4SupportRefusal, match="positive axial overlap"):
            support(cylinder(0), cylinder(6,z=2.875), .125)


def test_concentric_and_radial_separation():
    with experimental_angular_patch():
        a = cylinder(0)
        assert support(a, cylinder(0,z=14,axis=(0,0,-1))).coincident
        for b in (cylinder(0,radius=4), cylinder(3,radius=1), cylinder(12)):
            result = support(a,b)
            assert not (result.segments or result.points or result.coincident)
        for b in (cylinder(0,radius=5.125), cylinder(.125)):
            with pytest.raises(R4SupportRefusal, match="tolerance-only"):
                support(a,b,.125)
        for b in (cylinder(10.125), cylinder(3.875,radius=1)):
            with pytest.raises(R4SupportRefusal, match="gap reaches"):
                support(a,b,.125)


def test_sweep_over_true_period_on_required_second_operand_cannot_be_hidden_by_rejection():
    a = cylinder(0,start=2.,sweep=.05)
    b = cylinder(6,sweep=nextafter(tau,inf))
    with experimental_angular_patch(), pytest.raises(AngularPatchRefusal, match="unbound_full"):
        support(a,b)


@pytest.mark.parametrize(("radius","distance","y","tolerance"),[(5,6,4.,0.),(1,1,sqrt(.75),1e-12)])
def test_default_full_sweeps_preserve_both_finite_generators(radius, distance, y, tolerance):
    a = cylinder(0,radius=radius,height=2,start=0,sweep=tau)
    b = cylinder(distance,z=1,radius=radius,height=2,start=0,sweep=-tau)
    with experimental_angular_patch():
        result = support(a,b,tolerance)
    x = distance/2
    assert result.segments==(((x,-y,1.),(x,-y,2.)),((x,y,1.),(x,y,2.)))


@pytest.mark.parametrize("rational",[True,False])
def test_default_sweep_gap_excludes_the_source_generator_before_rounding(rational):
    engine = Canonical(L_MAX)
    if rational:
        x,y = 3.,4.
        start = .9272952180016123
        angle = engine.atan2(4,3)
        a = cylinder(0,radius=5,start=start,sweep=tau)
        b = cylinder(6,radius=5,start=1.8,sweep=.8)
    else:
        x,y = .5,sqrt(.75)
        start = 1.0471975511965979
        angle = engine.div(engine.pi(),3)
        a = cylinder(0,radius=1,start=start,sweep=tau)
        b = cylinder(1,radius=1,start=1.8,sweep=.8)
    assert angle.hi<Fraction(start)
    assert Fraction(start)+Fraction(tau)<angle.lo+2*engine.pi().lo
    with experimental_angular_patch():
        assert not support(a,b,0).segments
        assert support(a,b,1e-12).segments==(((x,y,0.),(x,y,3.)),)


def test_nonparallel_double_fold_uses_native_events_and_skips_legacy_witness():
    a = cylinder(0)
    b = cylinder(0,axis=(1,0,0),radial=(0,1,0))
    with experimental_angular_patch():
        assert undecidable_contact(a,b) is None
        result = support(a,b)
        assert len(result.curves) == 2
        assert any(tuple(curve.evaluate(0)) == (0.,5.,0.) for curve in result.curves)


def test_nonparallel_nearly_axial_frame_still_requires_exact_source_axes():
    a = cylinder(0)
    b = cylinder(0,axis=(1e-200,0,1),radial=(0,1,0))
    with experimental_angular_patch():
        for operation in (cylinder_cylinder_support,undecidable_contact):
            with pytest.raises(AngularPatchRefusal,match="uncertified_stored_frame"):
                operation(a,b)


def test_cancellation_before_classifying_or_emitting():
    with experimental_angular_patch(), pytest.raises(GeometryError, match="cancelled"):
        cylinder_cylinder_support(cylinder(0), cylinder(6), cancellation_check=lambda: True)


def test_default_refuses_tolerance_only_concentric_coincidence():
    a, b = cylinder(0), cylinder(0, radius=5.125)
    with pytest.raises(R4SupportRefusal, match="tolerance-only"):
        support(a, b, .125)


def test_default_distinguishes_parallel_radial_gap_tangency_and_two_generators():
    gap = 2**-40
    a = cylinder(0, radius=1, start=-1, sweep=2)

    def second(x):
        return cylinder(x, radius=1, radial=(-1, 0, 0), start=-1, sweep=2)

    # Touching pipes, owner decision 2026-12-17: with an R4 context on a gap within the tolerance refuses; with both
    # off the pre-R4 ruling is published, unproved (r4_unproved_answer), as it lies within the tolerance of both.
    from anygeometry.r4_trim_membership import experimental_trim_membership
    for first, other in ((a, second(2+gap)), (second(2+gap), a)):
        with experimental_trim_membership():
            with pytest.raises(R4SupportRefusal, match="external cylinder gap"):
                cylinder_cylinder_support(first, other, tolerance=1e-9)
        result = cylinder_cylinder_support(first, other, tolerance=1e-9)
        assert not result.curves and not result.points and len(result.segments) == 1
    assert support(a, second(2+gap), gap/2).segments == ()
    assert support(a, second(2), 1e-9).segments == (((1., 0., 0.), (1., 0., 3.)),)
    lower, upper = support(a, second(2-gap), 1e-9).segments
    assert lower[0][1] < 0 < upper[0][1]


def test_default_parallel_gap_under_a_quarter_turn():
    gap = 2**-40
    a = cylinder(0, radius=1, radial=(0, 1, 0), start=-1, sweep=2)
    b = Cylinder((0, 2+gap, 0), (0, 0, 1), (0, -1, 0), 1, 3, -1, 2)
    # Touching pipes, owner decision 2026-12-17: refuses with an R4 context on; one unproved ruling with both off.
    from anygeometry.r4_trim_membership import experimental_trim_membership
    with experimental_trim_membership():
        with pytest.raises(R4SupportRefusal, match="external cylinder gap"):
            support(a, b, 1e-9)
    assert len(support(a, b, 1e-9).segments) == 1


@pytest.mark.parametrize("axial_sign", [1, -1])
def test_default_affine_parallel_candidate_cannot_contradict_radial_separation(axial_sign):
    gap = 2**-40
    a = cylinder(0, radius=1, radial=(3, 4, 0), start=-1, sweep=2)

    def second(x):
        return cylinder(x, z=0 if axial_sign == 1 else 3, axis=(0, 0, axial_sign),
                        radius=1, radial=(-3, -4, 0), start=-1, sweep=2)

    for first, other in ((a, second(2+gap)), (second(2+gap), a)):
        with pytest.raises(R4SupportRefusal, match="certified radial separation"):
            cylinder_cylinder_support(first, other, tolerance=1e-9)
    assert not cylinder_cylinder_support(a, second(2+gap), tolerance=gap/2).segments
    assert len(cylinder_cylinder_support(a, second(2-gap), tolerance=1e-9).segments) == 2


def test_default_distinguishes_parallel_axial_gap_contact_and_overlap():
    gap = 2**-40
    a = cylinder(0)
    with pytest.raises(R4SupportRefusal, match="axial cylinder gap"):
        support(a, cylinder(6, z=3+gap), 1e-9)
    assert support(a, cylinder(6, z=3), 1e-9).points == ((3., -4., 3.), (3., 4., 3.))
    with pytest.raises(R4SupportRefusal, match="positive axial overlap"):
        support(a, cylinder(6, z=3-gap), 1e-9)


def test_default_parallel_cancellation():
    with pytest.raises(GeometryError, match="cancelled"):
        cylinder_cylinder_support(cylinder(0), cylinder(6), cancellation_check=lambda: True)


def test_default_refuses_nonparallel_axes_even_if_cross_norm_underflows():
    a = cylinder(0)
    b = cylinder(0, axis=(1e-200, 0, 1), radial=(0, 1, 0))
    with pytest.raises(R4SupportRefusal, match="nonparallel cylinder pair"):
        support(a, b)
