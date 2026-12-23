"""R4 A3/A4: the window of a partial angular chart's azimuth is certified; values stay main's.

``Cylinder.local_uv`` / ``Cone.local_uv`` and the cone-apex azimuth of ``MaterialDomain.uv`` report
an azimuth in the window ``start + sweep/2 +- pi``. Main decided the window on the rounded angle;
a point within rounding of the cut could be reported a whole turn away. R4 certifies the window
(float filter with a stated ``atan2`` bound, exact sign test near the cut) or refuses.
"""
import math

import mpmath
import numpy as np
import pytest

from anygeometry import Cone, Cylinder
from anygeometry.surfaces import (
    ATAN2_ULPS,
    AngularWindowRefusal,
    _angle_on_sweep,
    angular_direction_on_sweep,
)


@pytest.fixture(scope="module", autouse=True)
def _precision():
    """Bits beyond the binary64 exponent range, for every test here and no other."""
    with mpmath.workprec(3000):
        yield


def _ulp(value):
    return math.ulp(abs(value)) if value else 2.0**-1074


def _arguments():
    rng = np.random.default_rng(20261209)
    values = [(0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0), (1e-300, -1.0), (-1e-300, -1.0),
              (5e-324, 1.0), (1.0, 5e-324), (1e308, 1e-308), (-1e-308, -1e308), (1.0, 1.0), (-1.0, -1.0)]
    for _ in range(4000):
        y, x = rng.standard_normal(2) * 10.0 ** rng.uniform(-30, 30, 2)
        values.append((float(y), float(x)))
    for _ in range(1000):          # near the negative x axis: the result near +-pi
        x = -float(10.0 ** rng.uniform(-3, 3))
        values.append((float(rng.choice((-1, 1)) * abs(x) * 10.0 ** rng.uniform(-17, -12)), x))
    return values


def test_platform_atan2_meets_the_stated_ulp_bound():
    worst = 0.0
    for y, x in _arguments():
        truth = mpmath.atan2(mpmath.mpf(y), mpmath.mpf(x))
        for value in (float(np.arctan2(y, x)), math.atan2(y, x)):
            error = abs(mpmath.mpf(value) - truth)
            bound = ATAN2_ULPS * _ulp(float(truth))
            assert error <= bound, (y, x, value)
            worst = max(worst, float(error / _ulp(float(truth))))
    assert worst <= ATAN2_ULPS


def _true_relative(start, sweep, x, y):
    rel = mpmath.atan2(mpmath.mpf(y), mpmath.mpf(x)) - (mpmath.mpf(start) + mpmath.mpf(sweep) / 2)
    return rel - 2 * mpmath.pi * mpmath.floor((rel + mpmath.pi) / (2 * mpmath.pi))


def _turn_certified(delta, lift, sweep):
    """``delta`` is on the exact lift's turn, or (option A) both turns of the point are outside the patch."""
    low, high = min(0, sweep), max(0, sweep)
    if abs(mpmath.mpf(delta) - lift) < mpmath.pi:
        return True
    other = lift + (2 if delta > lift else -2) * mpmath.pi
    return (abs(mpmath.mpf(delta) - other) < mpmath.pi and not low <= lift <= high
            and not low <= other <= high)


def test_the_turn_at_the_cut_is_mains_coordinate_convention():
    # Owner decision 2026-12-09 (A). This point's exact azimuth is just past the cut (-pi + 4e-16
    # from the chart centre) while main's rounded angle reports +pi. Both turns lie 3 pi/4 + 1 outside
    # the patch on opposite sides at the same distance: a symmetric tie, main's value is kept.
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.3, 2.0)
    point = (-0.26749882862458685, -0.9635581854171931, 0.5)
    assert _true_relative(0.3, 2.0, point[0], point[1]) < 0
    assert _angle_on_sweep(math.atan2(point[1], point[0]), 0.3, 2.0) - 1.0 > 0
    assert support.local_uv(point) == _main_local_uv(support, point)


def test_near_cut_points_keep_mains_value_on_a_partial_patch():
    for start, sweep in ((0.3, 1.0), (0.3, 2.0), (-1.0, 3.0), (0.3, 6.0), (2.0, -2.5), (0.0, math.pi / 2)):
        support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, start, sweep)
        cut = start + sweep / 2 + math.pi
        for k in range(-30, 31):
            for radius in (1.0, 3.7, 1e-3):
                angle = cut + k * 2e-16
                point = (radius * math.cos(angle), radius * math.sin(angle), 0.5)
                assert support.local_uv(point) == _main_local_uv(support, point)


def test_where_the_cut_meets_the_patch_the_turn_is_exact_or_refused():
    # A sweep within rounding of a full turn: the cut touches the patch ends, the turn decides
    # membership, so it is decided exactly (agreeing with mpmath) or refused.
    refused = decided = 0
    for sweep in (2 * math.pi - 4e-15, 2 * math.pi - 1e-14, 2 * math.pi - 2e-15):
        support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.3, sweep)
        cut = 0.3 + sweep / 2 + math.pi
        for k in range(-60, 61):
            angle = cut + k * 1e-16
            point = (math.cos(angle), math.sin(angle), 0.5)
            truth = _true_relative(0.3, sweep, point[0], point[1])
            try:
                u, _ = support.local_uv(point)
            except AngularWindowRefusal:
                refused += 1
                continue
            decided += 1
            assert _turn_certified(u * sweep, truth + mpmath.mpf(sweep) / 2, sweep)
    assert refused and decided
    with pytest.raises(AngularWindowRefusal, match="angular_window"):
        Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.3, 2 * math.pi - 4e-15).local_uv(
            (0.9553364891256088, 0.29552020666133066, 0.5))


def _bits(values):
    import struct

    return [struct.pack("<d", float(value)) for value in values]


def _main_local_uv(support, point):
    offset = np.array(point, dtype=float) - support.origin
    axial = float(offset @ support.axis)
    radial = offset - axial * support.axis
    angle = float(np.arctan2(radial @ support.circumferential_direction, radial @ support.radial_direction))
    return _angle_on_sweep(angle, support.start_angle, support.sweep_angle) / support.sweep_angle, axial / support.height


def _supports():
    yield Cylinder((0.1, -2, 3), (0.2, 0.3, 1), (1, 0, 0), 1.5, 2.0, 0.4, 1.7)
    yield Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, -0.5, -2.0)
    yield Cylinder((5, 5, 5), (1, 1, 0), (0, 0, 1), 0.25, -3.0)
    yield Cone((1, 2, 3), (0, 1, 0), (1, 0, 0), 2.0, 0.5, 4.0, 0.2, 2.5)
    yield Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, 0.0, math.pi)


def test_ordinary_outputs_are_bit_identical_to_main():
    rng = np.random.default_rng(7)
    for support in _supports():
        for _ in range(400):
            u, v = rng.uniform(-0.3, 1.3, 2)
            point = support.evaluate(u, v) + rng.standard_normal(3) * 1e-3
            assert _bits(support.local_uv(point)) == _bits(_main_local_uv(support, point))


def test_apex_and_axis_points_are_not_refused():
    cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, 0.0, 1.0)
    apex = cone.evaluate(0.5, 1.0)
    assert cone.local_uv(apex) == _main_local_uv(cone, apex)
    assert cone.local_uv((0.0, 0.0, 0.25)) == _main_local_uv(cone, (0.0, 0.0, 0.25))


def test_full_turn_seam_is_not_refused():
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0)
    for k in range(-20, 21):
        point = (math.cos(k * 1e-17), math.sin(k * 1e-17), 0.5)
        assert support.local_uv(point) == _main_local_uv(support, point)


def test_apex_direction_azimuth_is_main_value_or_refused_where_the_cut_meets_the_patch():
    cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, 0.3, 2.0)
    for direction in ((1.0, 0.2, -1.0), (0.3, 0.9, 1.0), (-0.5, 0.1, -0.2)):
        d = np.asarray(direction)
        angle = math.atan2(float(d @ cone.circumferential_direction), float(d @ cone.radial_direction))
        assert angular_direction_on_sweep(cone, d) == _angle_on_sweep(angle, 0.3, 2.0)
    across = np.asarray((-0.26749882862458685, -0.9635581854171931, 0.5))
    angle = math.atan2(float(across @ cone.circumferential_direction), float(across @ cone.radial_direction))
    assert angular_direction_on_sweep(cone, across) == _angle_on_sweep(angle, 0.3, 2.0)
    near_full = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, 0.3, 2 * math.pi - 4e-15)
    with pytest.raises(AngularWindowRefusal):
        angular_direction_on_sweep(near_full, np.asarray((0.9553364891256088, 0.29552020666133066, 0.5)))


def test_a_point_at_a_zero_origin_on_the_axis_is_not_a_division_by_zero():
    cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0.0, 1.0, 1.0, 0.0, 1.0)
    assert cone.local_uv((0.0, 0.0, 0.0)) == _main_local_uv(cone, (0.0, 0.0, 0.0))


# Codex review round 1 (2026-12-09): the whole class of operand-range, lift and snapshot defects.

def _exact_lift(support, point):
    """mpmath truth: the exact lift of the azimuth of the same formula on the same stored doubles."""
    mp = [mpmath.mpf(float(v)) for v in point]
    origin, axis = ([mpmath.mpf(float(v)) for v in vec] for vec in (support.origin, support.axis))
    radial_direction = [mpmath.mpf(float(v)) for v in support.radial_direction]
    circumferential = [mpmath.mpf(float(v)) for v in support.circumferential_direction]
    offset = [p - o for p, o in zip(mp, origin)]
    along = sum(o * a for o, a in zip(offset, axis))
    radial = [o - along * a for o, a in zip(offset, axis)]
    x = sum(r * d for r, d in zip(radial, radial_direction))
    y = sum(r * c for r, c in zip(radial, circumferential))
    centre = mpmath.mpf(support.start_angle) + mpmath.mpf(support.sweep_angle) / 2
    theta = mpmath.atan2(y, x) - centre
    theta -= 2 * mpmath.pi * mpmath.floor((theta + mpmath.pi) / (2 * mpmath.pi))
    return theta + mpmath.mpf(support.sweep_angle) / 2


def _certified_or_refused(support, point):
    try:
        u, _ = support.local_uv(point)
    except AngularWindowRefusal:
        return "refused"
    assert _turn_certified(u * support.sweep_angle, _exact_lift(support, point), support.sweep_angle)
    return "certified"


def test_subnormal_operands_do_not_certify_a_wrong_turn():
    tiny = math.ulp(0.0)
    support = Cylinder((0, 0, 0), (0, 0, 1), (.6, .8, 0), 1.0, 1.0, -.82 + math.pi - 3.1, 6.2)
    assert _certified_or_refused(support, (tiny, 0.0, 0.0)) in ("certified", "refused")
    assert _certified_or_refused(support, (3 * tiny, -tiny, 0.0)) in ("certified", "refused")


def test_overflowing_operands_do_not_certify_a_wrong_turn():
    support = Cylinder((0, 0, 0), (0, 0, 1), (2.5e-162, 0, 0), 1.0, 1.0, .01 + math.pi - 3.1, 6.2)
    assert _certified_or_refused(support, (1.65e308, 1e307, 0.0)) in ("certified", "refused")
    far = Cylinder((-1e308, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.3, 2.0)
    with pytest.raises(AngularWindowRefusal, match="not finite"):
        far.local_uv((1e308, 0.0, 0.0))


def test_a_reduction_that_cannot_identify_the_lift_refuses():
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 1e18, 1.0)
    with pytest.raises(AngularWindowRefusal, match="reduction"):
        support.local_uv((1.0, 0.0, 0.5))


@pytest.mark.parametrize("sweep", [2 * math.pi, -2 * math.pi, math.nextafter(2 * math.pi, 7.0), 7.0, -7.0, 13.0])
def test_a_chart_of_a_turn_or_more_reports_mains_lift(sweep):
    # Any lift inside such a chart is a coordinate of the point; patch decisions on charts of more
    # than a turn are refused by angular_patch_contains, a full turn's domain lifts along its curves.
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.0, sweep)
    for point in ((1.0, -1e-17, 0.0), (1.0, 0.1, 0.0), (-1.0, 1e-17, 0.5)):
        assert _bits(support.local_uv(point)) == _bits(_main_local_uv(support, point))


@pytest.mark.parametrize("sweep", [math.nextafter(2 * math.pi, 7.0), 7.0, -7.0])
def test_patch_decisions_on_charts_of_more_than_a_turn_are_refused(sweep):
    from anygeometry.r4_angular_patch import angular_patch_contains

    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.0, sweep)
    with pytest.raises(Exception, match="turn"):
        angular_patch_contains(support, (1.0, 0.1, 0.0), 1e-9)


def test_a_full_turn_whose_reduction_cannot_identify_the_lift_refuses():
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 1e18, 2 * math.pi)
    with pytest.raises(AngularWindowRefusal, match="reduction"):
        support.local_uv((math.cos(-3.0), math.sin(-3.0), 0.0))


def test_a_full_turn_non_finite_coordinate_refuses():
    support = Cylinder((-1e308, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.0, 2 * math.pi)
    with pytest.raises(AngularWindowRefusal, match="not finite"):
        support.local_uv((1e308, 0.0, 0.0))


def test_the_tie_holds_far_along_the_axis():
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.3, 2.0)
    point = (-0.26749882862458685, -0.9635581854171931, 1e16)
    assert support.local_uv(point) == _main_local_uv(support, point)


def test_production_apex_path_uses_only_the_direction_azimuth():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    cone = Cone((.1, .2, .3), (1, 2, 3), (1, 0, 0), 1, 0, 1, 0, 2)
    line = LinePath(cone.evaluate(.5, 1), cone.evaluate(.5, 0))
    uv = MaterialDomain(1, cone, ()).uv(line, 0.0)
    assert uv[0] == pytest.approx(.5) and uv[1] == pytest.approx(1.0)


def test_value_and_certificate_read_one_frame_snapshot():
    class Flipped(Cylinder):
        @property
        def circumferential_direction(self):
            return -super().circumferential_direction

    support = Flipped((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.0, 1.0)
    point = support.evaluate(.5, .5)
    assert support.local_uv(point) == _main_local_uv(support, point)


def test_a_tiny_radial_offset_is_decided_without_exhausting_the_enclosure():
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, -0.5, 1.0)
    assert support.local_uv((1e-100, 0.0, 1.0)) == _main_local_uv(support, (1e-100, 0.0, 1.0))


def test_signed_zero_outputs_are_main_bits():
    negative = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, -1.0, 0.0, -1.0)
    seen = set()
    for support in (negative, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.0, 1.0)):
        for point in ((1.0, 0.0, 0.0), (1.0, -0.0, -0.0), (1.0, 0.0, -0.0)):
            ours = support.local_uv(point)
            assert _bits(ours) == _bits(_main_local_uv(support, point))
            seen.update(math.copysign(1.0, value) for value in ours)
    assert seen == {-1.0, 1.0}          # a negative zero is exercised


def test_apex_coordinate_that_is_not_finite_refuses():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0, 1, math.ulp(0.0), 0, 1)
    with pytest.raises(AngularWindowRefusal, match="not finite"):
        MaterialDomain(1, cone, ()).uv(LinePath((0, 0, 1), (1, 0, 1)), 0.0)


def test_integer_direction_is_certified_like_its_float_image():
    s = math.nextafter(2 * math.pi, 0.0)
    cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, -s + 2.0**-50, s)
    for direction in (np.array([1, 0, -2**63], dtype=np.int64), np.array([1.0, 0.0, -2.0**63])):
        with pytest.raises(AngularWindowRefusal):
            angular_direction_on_sweep(cone, direction)


def test_an_undecided_enclosure_refines_instead_of_refusing():
    s = math.nextafter(2 * math.pi, 0.0)
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, -s, s)
    point = (1.0, 2.0**-130, 0.5)
    assert _bits(support.local_uv(point)) == _bits(_main_local_uv(support, point))


def test_apex_keeps_a_cone_subclass_own_local_uv():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    class Quarter(Cone):
        def local_uv(self, point):
            return super().local_uv(point)[0], .25

    cone = Quarter((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, 0.0, 2.0)
    uv = MaterialDomain(1, cone, ()).uv(LinePath(cone.evaluate(.5, 1), cone.evaluate(.5, 0)), 0.0)
    assert uv[0] == pytest.approx(.5) and uv[1] == .25


# Codex review round 3 (2026-12-09, owner decision 37): the five named items, each as a class.

def _exact_azimuth(support, xyz):
    """mpmath azimuth of the exact dots of the same stored doubles (a direction or radial offset)."""
    d = [mpmath.mpf(float(v)) for v in xyz]
    x = sum(a * mpmath.mpf(float(b)) for a, b in zip(d, support.radial_direction))
    y = sum(a * mpmath.mpf(float(b)) for a, b in zip(d, support.circumferential_direction))
    return mpmath.atan2(y, x)


def _is_a_lift(support, value, xyz, tolerance=2.0**-20):
    """``start + value`` is the exact azimuth modulo whole turns, within ``tolerance``."""
    offset = mpmath.mpf(support.start_angle) + mpmath.mpf(value) - _exact_azimuth(support, xyz)
    offset -= 2 * mpmath.pi * mpmath.floor(offset / (2 * mpmath.pi) + mpmath.mpf(1) / 2)
    return abs(offset) <= tolerance


@pytest.mark.parametrize("sweep", [2 * math.pi, 7.0, -7.0])
def test_a_full_or_multi_turn_value_must_be_a_lift_of_the_exact_ray(sweep):
    tiny = math.ulp(0.0)
    support = Cylinder((0, 0, 0), (0, 0, 1), (4, 3, 0), tiny, 1.0, 0.0, sweep)
    for point in ((tiny, 0.0, 0.5), (3 * tiny, -tiny, 0.0)):
        try:
            u, _ = support.local_uv(point)
        except AngularWindowRefusal:
            continue
        assert _is_a_lift(support, u * sweep, point)
    with pytest.raises(AngularWindowRefusal):
        support.local_uv((tiny, 0.0, 0.5))           # main: -pi/4 for the exact -0.6435 ray
    cone = Cone((0, 0, 0), (0, 0, 1), (4, 3, 0), 1.0, 0.0, 1.0, 0.0, sweep)
    with pytest.raises(AngularWindowRefusal):
        angular_direction_on_sweep(cone, np.asarray((tiny, 0.0, -1.0)))
    ordinary = Cylinder((0, 0, 0), (0, 0, 1), (4, 3, 0), 1.0, 1.0, 0.0, sweep)
    for point in ((0.8, 0.6, 0.5), (-0.3, 0.2, 0.1), (1e-3, -2e-3, 0.0)):
        assert _bits(ordinary.local_uv(point)) == _bits(_main_local_uv(ordinary, point))


def test_a_multi_turn_material_domain_does_not_report_a_wrong_ray():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    tiny = math.ulp(0.0)
    support = Cylinder((0, 0, 0), (0, 0, 1), (4, 3, 0), tiny, 1.0, 0.0, 7.0)
    with pytest.raises(AngularWindowRefusal):
        MaterialDomain(1, support, ()).uv(LinePath((tiny, 0, 0), (tiny, 0, 1)), 0.5)


@pytest.mark.parametrize("sweep", [1.0, 2 * math.pi - 4e-15, 7.0])
def test_a_direction_without_azimuth_refuses(sweep):
    cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, 2.5, sweep)
    for direction in ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -0.0, -3.0)):
        with pytest.raises(AngularWindowRefusal, match="azimuth"):
            angular_direction_on_sweep(cone, np.asarray(direction))
    # A point on the axis is still a point (every azimuth names it).
    assert _bits(cone.local_uv((0.0, 0.0, 0.5))) == _bits(_main_local_uv(cone, (0.0, 0.0, 0.5)))


def test_an_apex_reached_with_a_zero_first_derivative_refuses():
    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.material_arrangement import MaterialDomain

    cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, 2.5, 1.0)
    apex = cone.evaluate(.9, 1)
    curve = BezierPath((apex, apex, cone.evaluate(.9, .5), cone.evaluate(.9, 0)))
    with pytest.raises(AngularWindowRefusal, match="azimuth"):
        MaterialDomain(1, cone, ()).uv(curve, 0.0)


def test_strict_numpy_error_settings_give_a_typed_refusal():
    # Typed (AngularWindowRefusal) and still a FloatingPointError (main's contract,
    # tests/test_scalar_path_equivalence.py).
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.surfaces import AngularWindowFloatingPointRefusal
    from anygeometry.material_arrangement import MaterialDomain

    with np.errstate(over="raise", invalid="raise", under="raise"):
        for sweep in (2.0, 2 * math.pi, 7.0):
            far = Cylinder((-1e308, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.0, sweep)
            with pytest.raises(AngularWindowFloatingPointRefusal):
                far.local_uv((1e308, 0.0, 0.0))
        diagonal = Cone((0, 0, 0), (0, 0, 1), (1, 1, 0), 1.0, 0.0, 1.0, 0.0, 2.0)
        with pytest.raises(AngularWindowRefusal):
            angular_direction_on_sweep(diagonal, np.asarray((1.5e308, 1.5e308, 0.0)))
        cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, 0.0, 2.0)
        with pytest.raises(AngularWindowRefusal):
            MaterialDomain(1, cone, ()).uv(LinePath((1e155, 0.0, 1.0), (0.0, 0.0, 1.0)), 0.0)
        ordinary = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.3, 2.0)
        assert ordinary.local_uv((0.6, 0.8, 0.5)) == _main_local_uv(ordinary, (0.6, 0.8, 0.5))


def test_apex_keeps_a_delegating_cone_subclass_answer():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    class KeepV(Cone):
        def local_uv(self, point):
            return super().local_uv(point)[0], .25

    for kind, expected_v in ((KeepV, .25), (Cone, 1.0)):
        cone = kind((0, 0, 0), (1, 2, 3), (1, 0, 0), 1.0, 0.0, 1.0, 0.0, 5.0)
        uv = MaterialDomain(1, cone, ()).uv(LinePath(cone.evaluate(.5, 1), cone.evaluate(.5, 0)), 0.0)
        assert uv[0] == pytest.approx(.5) and uv[1] == pytest.approx(expected_v)


# Owner decision 46: R4 supports float64 chart data; anything else is refused at entry.

def _override(base, **values):
    """A ``base`` support (sweep 7, a multi-turn chart) with stored attributes replaced after validation."""
    arguments = {Cylinder: (1.0, 1.0, 0.0, 7.0), Cone: (1.0, 0.0, 1.0, 0.0, 7.0)}[base]
    support = base((0, 0, 0), (0, 0, 1), (1, 0, 0), *arguments)
    for name, value in values.items():
        object.__setattr__(support, name, value)
    return support


_FRAMES = ("origin", "axis", "radial_direction", "_circumferential")
_SCALARS = ("start_angle", "sweep_angle", "height")


def _refused_data():
    vector = (0, 1, 0)
    for name in _FRAMES:
        for dtype in (np.float16, np.float32, np.longdouble, bool, np.int64, object, ">f8"):
            yield name, np.asarray(vector, dtype=dtype)
        yield name, [False, True, False]
        yield name, np.zeros((3, 1))
        yield name, [0, 2**53 + 1, 0]
    for name in _SCALARS:
        for value in (np.float16(1), np.float32(1), np.longdouble(1), True, np.int64(1), 2**53 + 1, 10**400):
            yield name, value


@pytest.mark.parametrize("sweep", [2.0, 7.0])
def test_non_float64_chart_data_is_refused_at_entry(sweep):
    for name, value in _refused_data():
        support = _override(Cylinder, **{"sweep_angle": sweep, name: value})
        with np.errstate(all="raise"), pytest.raises(AngularWindowRefusal, match="float64") as refusal:
            support.local_uv((0.0, 1.0, 0.5))
        assert not isinstance(refusal.value, FloatingPointError), (name, value)
        if name in ("origin", "axis", "height"):
            continue                                  # not read by the direction azimuth
        with np.errstate(all="raise"), pytest.raises(AngularWindowRefusal, match="float64"):
            angular_direction_on_sweep(support, np.asarray((0.0, 1.0, 0.0)))


def test_a_non_float64_direction_is_refused():
    cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, 0.0, 2.0)
    for dtype in (np.float16, np.float32, np.longdouble, bool, np.int64):
        with pytest.raises(AngularWindowRefusal, match="float64"):
            angular_direction_on_sweep(cone, np.asarray((0, 1, 0), dtype=dtype))
    expected = angular_direction_on_sweep(cone, np.asarray((0.0, 1.0, -1.0)))
    assert angular_direction_on_sweep(cone, (0, 1.0, -1)) == expected


def test_exactly_convertible_python_data_keeps_the_float_bits():
    point = (0.6, 0.8, 0.5)
    plain = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.0, 2.0)
    mixed = _override(Cylinder, origin=(0, 0, 0), axis=[0, 0, 1.0], radial_direction=(1, 0, 0),
                      start_angle=0, sweep_angle=np.float64(2.0), height=1)
    assert _bits(mixed.local_uv(point)) == _bits(plain.local_uv(point))


def test_a_float16_apex_answer_does_not_round_the_certified_azimuth():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    class Narrow(Cone):
        def local_uv(self, point):
            return tuple(np.float16(value) for value in super().local_uv(point))

    cone = Narrow((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, 0.0, 7.0)
    line = LinePath(cone.evaluate(math.pi / 14, 1), cone.evaluate(math.pi / 14, 0))
    with pytest.raises(AngularWindowRefusal, match="float64"):
        MaterialDomain(1, cone, ()).uv(line, 0.0)


def test_a_huge_subclass_frame_does_not_leak_an_overflow_error():
    class Scaled(Cylinder):
        @property
        def circumferential_direction(self):
            return 1e110 * super().circumferential_direction

    support = Scaled((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.3, 2.0)
    point = (0.6, 0.8, 0.5)
    assert _bits(support.local_uv(point)) == _bits(_main_local_uv(support, point))


def _apex_case(end=(1.0, 1.0, 0.0), derivative=None, kind=Cone):
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    class Line(LinePath):
        def derivative(self, parameter):
            return super().derivative(parameter) if derivative is None else derivative

    cone = kind((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 1.0, 0.0, 7.0)
    return cone, MaterialDomain(1, cone, ()), Line((0.0, 0.0, 1.0), end)


class _HostileArray(np.ndarray):
    @property
    def dtype(self):
        raise TypeError("hostile")


def test_the_apex_direction_is_refused_before_any_arithmetic():
    values = (np.array([2**53 + 1, 1, -1], dtype=np.int64), np.array([True, True, False]),
              np.array([1.0, 1.0, -1.0], dtype=">f8"),
              np.array([0x7C01, 0x3C00, 0xBC00], dtype=np.uint16).view(np.float16),
              np.array([1.0, 1.0, -1.0]).view(_HostileArray))
    for value in values:
        _, domain, line = _apex_case(derivative=value)
        with np.errstate(all="raise"), pytest.raises(AngularWindowRefusal, match="float64"):
            domain.uv(line, 0.0)


def test_the_apex_accepts_an_exact_integer_derivative():
    _, domain, line = _apex_case()
    expected = domain.uv(line, 0.0)
    _, domain, line = _apex_case(derivative=np.array([1, 1, -1], dtype=np.int64))
    assert _bits(domain.uv(line, 0.0)) == _bits(expected)


def test_the_apex_test_refuses_a_non_float64_frame():
    for name in ("origin", "axis"):
        cone, domain, line = _apex_case()
        object.__setattr__(cone, name, np.array(["a", "b", "c"], dtype=object))
        with pytest.raises(AngularWindowRefusal, match="float64"):
            domain.uv(line, 0.0)


def test_the_apex_azimuth_is_divided_by_the_certified_sweep():
    class Changing(Cone):
        reads = None

        @property
        def sweep_angle(self):
            if self.reads is None:
                return self.__dict__["_sweep"]
            self.reads.append(None)
            return 7.0 if len(self.reads) <= 3 else -1.0

        @sweep_angle.setter
        def sweep_angle(self, value):
            self.__dict__["_sweep"] = value

    cone, domain, line = _apex_case(end=(math.cos(4.0), math.sin(4.0), 0.0), kind=Changing)
    object.__setattr__(cone, "reads", [])
    try:
        uv = domain.uv(line, 0.0)
    except AngularWindowRefusal:
        return
    assert uv[0] == pytest.approx(4.0 / 7.0) or uv[0] == pytest.approx((4.0 - 2 * math.pi) / -1.0)


def _tapered(start, end, kind=Cone):
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    cone = kind((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), start, end, 1.0, 0.0, 2.0)
    return cone, MaterialDomain(1, cone, ()), LinePath


def test_a_strongly_tapered_frustum_has_no_apex():
    # Main's apex screen scaled with the LARGER radius: the radius-1 end of a 2**32 : 1 frustum was taken
    # for an apex and given the direction's azimuth instead of the station's own (0.125).
    for start, end, v in ((2.0**32, 1.0, 1.0), (1.0, 2.0**32, 0.0)):
        cone, domain, LinePath = _tapered(start, end)
        point = cone.evaluate(0.125, v)
        line = LinePath(tuple(point), tuple(cone.evaluate(0.5, 0.5)))
        assert not domain.at_apex(point)
        assert _bits(domain.uv(line, 0.0)) == _bits(np.asarray(cone.local_uv(point)))
        assert domain.uv(line, 0.0)[0] == 0.125
        x, y = float(point @ cone.radial_direction), float(point @ cone.circumferential_direction)
        d = line.derivative(0.0)
        dx, dy = float(d @ cone.radial_direction), float(d @ cone.circumferential_direction)
        assert domain.tangent(line, 0.0)[0] == (x * dy - y * dx) / (x * x + y * y) / 2.0


def test_a_pointed_cone_station_inside_the_apex_screen_but_off_the_apex_is_refused():
    for start, end, v in ((1.0, 0.0, 1.0 - 2.0**-40), (0.0, 1.0, 2.0**-40)):
        cone, domain, LinePath = _tapered(start, end)
        point = cone.evaluate(0.125, v)
        line = LinePath(tuple(point), tuple(cone.evaluate(0.5, 0.5)))
        with pytest.raises(AngularWindowRefusal, match="apex"):
            domain.uv(line, 0.0)
        with pytest.raises(AngularWindowRefusal, match="apex"):
            domain.tangent(line, 0.0)
        apex = cone.evaluate(0.125, 1.0 if end == 0.0 else 0.0)
        assert domain.at_apex(apex)


def test_tangent_and_curvature_check_the_frame_and_rate_before_arithmetic():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    hostile = np.array(["a", "b", "c"], dtype=object)
    for kind in (Cylinder, Cone):
        for name in ("origin", "axis", "sweep_angle", "height"):
            support = kind((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 1.0, 1.0, 1.0, 0.0, 2.0) \
                if kind is Cone else kind((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 1.0, 1.0, 0.0, 2.0)
            line = LinePath(tuple(support.evaluate(0.1, 0.2)), tuple(support.evaluate(0.6, 0.7)))
            object.__setattr__(support, name, hostile if name not in ("sweep_angle", "height") else np.float16(2.0))
            domain = MaterialDomain(1, support, ())
            with pytest.raises(AngularWindowRefusal, match="float64"):
                domain.tangent(line, 0.3)
            with pytest.raises(AngularWindowRefusal, match="float64"):
                domain.curvature(line, 0.3, True)

    class Half(LinePath):
        def derivative(self, parameter):
            return super().derivative(parameter).astype(np.float16)

    support = Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 1.0, 1.0, 0.0, 2.0)
    line = Half(tuple(support.evaluate(0.1, 0.2)), tuple(support.evaluate(0.6, 0.7)))
    with pytest.raises(AngularWindowRefusal, match="float64"):
        MaterialDomain(1, support, ()).tangent(line, 0.3)


def test_a_regular_station_near_a_tall_cone_apex_is_refused_not_taken_for_the_apex():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    cone = Cone((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 0.0, 1.0, 2.0**37, 0.0, 2.0)
    point = cone.evaluate(0.125, 2.0**-50)
    line = LinePath(tuple(point), tuple(cone.evaluate(0.5, 0.5)))
    domain = MaterialDomain(1, cone, ())
    for method in (domain.uv, domain.tangent):
        with pytest.raises(AngularWindowRefusal, match="apex"):
            method(line, 0.0)


def test_the_stored_apex_is_the_apex_even_where_the_projection_leaves_a_radial_residual():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    cone = Cone((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, -1.0, 0.0), 1.0, 0.0, 2.0**40, 0.0, 2.0)
    apex = cone.evaluate(0.125, 1.0)
    assert _bits(apex) == _bits(cone.origin + cone.height * cone.axis)
    domain = MaterialDomain(1, cone, ())
    line = LinePath(tuple(apex), tuple(cone.evaluate(0.5, 0.5)))
    assert domain.at_apex(apex)
    assert domain.tangent(line, 0.0)[0] == 0.0
    assert domain.curvature(line, 0.0, True) is None



def test_a_resolved_section_a_few_ulps_from_a_far_apex_is_not_the_apex():
    from anygeometry.arrangement_geometry import EllipticArc
    from anygeometry.material_arrangement import MaterialDomain

    z, r = 2.0**39, 2.0**-10
    cone = Cone((0.0, 0.0, z), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 0.0, 1.0, 1.0, 0.0, 2.0)
    arc = EllipticArc((0.0, 0.0, z + r), (r, 0.0, 0.0), (0.0, r, 0.0), 0.25, 0.5)
    domain = MaterialDomain(1, cone, ())
    assert not domain.at_apex(arc.evaluate(0.25))
    assert domain.uv(arc, 0.25)[0] == pytest.approx(0.1875)
    assert domain.tangent(arc, 0.25)[0] == pytest.approx(0.25)
    assert domain.curvature(arc, 0.25, True) is not None


def _near_axis_generator(pointed):
    from anygeometry.arrangement_geometry import LinePath

    big = 2.0**30
    if pointed:
        cone = Cone((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, -1.0, 0.0), big, 0.0, 1.7 * big, 0.0, 2.0)
        e = cone.circumferential_direction
        v = 1.0 - 1e-9
        return cone, LinePath(tuple(v * cone.height * cone.axis + (1.0 - v) * big * e), tuple(big * e))
    cone = Cone((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, -1.0, 0.0), big, 1.0, big, 0.0, 2.0)
    e = cone.circumferential_direction
    return cone, LinePath(tuple(cone.height * cone.axis + e), tuple(big * e))


@pytest.mark.parametrize("pointed", [False, True])
def test_a_generator_near_a_skew_cones_axis_has_a_proved_chart_tangent_or_is_refused(pointed):
    # Decision 54 (Codex r8): the radial projection cancels near the axis; main reported an angular
    # rate of -12.9 (pointed: -4.57) and a curvature of 1.28e7 on a straight generator, where the exact
    # values for the stored doubles are 0. Either the value is within 2**-20 or the station is refused.
    from anygeometry.material_arrangement import MaterialDomain

    cone, line = _near_axis_generator(pointed)
    domain = MaterialDomain(1, cone, ())
    assert not domain.at_apex(line.evaluate(0.0))
    try:
        tangent = domain.tangent(line, 0.0)
    except AngularWindowRefusal as refusal:
        assert "precision" in str(refusal)
    else:
        assert abs(tangent[0]) <= 2.0**-20 * abs(tangent[1])
    try:
        curvature = domain.curvature(line, 0.0, True)
    except AngularWindowRefusal as refusal:
        assert "precision" in str(refusal)
    else:
        assert abs(curvature) <= 2.0**-18


def test_an_accepted_chart_tangent_and_acceleration_are_within_the_proved_accuracy():
    # Decision 54: whatever is returned off the apex is within 2**-20 of the exact values of the same
    # stored doubles (tangent: of max|t*|; acceleration: of max(max|a*|, max|t*|**2)); else refused.
    from fractions import Fraction

    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    def exact_dot(a, b):
        return sum((Fraction(p) * Fraction(q) for p, q in zip(a, b)), Fraction(0))

    rng = np.random.default_rng(54)
    accepted = refused = 0
    for _ in range(300):
        axis = rng.standard_normal(3)
        big = 2.0 ** float(rng.integers(0, 40))
        cone = Cone(tuple(rng.standard_normal(3) * big), tuple(axis), tuple(np.cross(axis, rng.standard_normal(3))),
                    big, float(rng.uniform(0.0, 2.0) * big), big, float(rng.uniform(-3, 3)), float(rng.uniform(0.5, 6.0)))
        near = 10.0 ** float(rng.uniform(-12, 0))
        start = cone.origin + rng.uniform(0.2, 0.8) * cone.height * cone.axis + near * big * rng.standard_normal(3)
        end = start + big * rng.standard_normal(3) * 10.0 ** float(rng.uniform(-6, 0))
        line = LinePath(tuple(start), tuple(end))
        domain = MaterialDomain(1, cone, ())
        try:
            tangent = domain.tangent(line, 0.0)
            curvature = domain.curvature(line, 0.0, True)
        except AngularWindowRefusal as refusal:
            assert "precision cannot be proved" in str(refusal)
            refused += 1
            continue
        accepted += 1
        offset = [Fraction(p) - Fraction(o) for p, o in zip(line.evaluate(0.0).tolist(), cone.origin.tolist())]
        rate = line.derivative(0.0).tolist()
        X, Y = exact_dot(offset, cone.radial_direction), exact_dot(offset, cone.circumferential_direction)
        DX, DY = exact_dot(rate, cone.radial_direction), exact_dot(rate, cone.circumferential_direction)
        Q = X * X + Y * Y
        truth = ((X * DY - Y * DX) / Q / Fraction(cone.sweep_angle), exact_dot(rate, cone.axis) / Fraction(cone.height))
        scale = max(abs(truth[0]), abs(truth[1]))
        assert all(abs(Fraction(float(v)) - t) <= Fraction(2.0**-20) * scale for v, t in zip(tangent, truth))
        # A straight line: the exact acceleration is (-2 (X DX + Y DY) N / Q**2 / sweep, 0).
        accel = -2 * (X * DX + Y * DY) * (X * DY - Y * DX) / (Q * Q) / Fraction(cone.sweep_angle)
        kappa = (truth[0] * 0 - truth[1] * accel)
        norm = math.hypot(float(truth[0]), float(truth[1]))
        bound = 2.0**-17 * (1.0 + float(max(abs(accel), scale * scale)) / norm**2)
        assert abs(curvature - float(kappa) / norm**3) <= bound * (1.0 + abs(float(kappa)) / norm**3)
    assert accepted > 100 and refused > 0


def test_a_non_finite_acceleration_bound_never_accepts_in_the_float_filter():
    # Codex r9: a sweep of 2**-1074 overflows both the filter's error bound and its floor*floor; inf <= inf
    # accepted an angular acceleration of -128 where the exact value is about 5.6e306 (curvature() gave 0.0).
    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.material_arrangement import MaterialDomain

    h = 2.0**-27
    cylinder = Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 1.5, 4.0, 0.0, 2.0**-1074)
    curve = BezierPath(((1 + h, 1.0, 1.0), (1 + h, 1.0, 1.5), (1.5 + 2 * h, 1.5 + h / 2, 2.5)))
    with pytest.raises(AngularWindowRefusal, match="precision cannot be proved"):
        MaterialDomain(1, cylinder, ()).curvature(curve, float.fromhex("0x1.ffffff4000001p-508"), True)


@pytest.mark.parametrize("name", ["tangent", "acceleration"])
def test_a_nan_bound_in_either_component_falls_to_the_exact_check(name):
    # The class of Codex r9: max() drops a NaN in its second argument, so a NaN axial bound left the
    # filter accepting on the angular bound alone. The returned axial value here is wrong (1.0 for 0).
    from anygeometry import material_arrangement as module

    e1, e2, axis = np.eye(3)
    zero = np.zeros(3)
    frame = (e1, zero, e2, axis, e1, e2, 1.0, 1.0)       # point (1, 0, 0), derivative (0, 1, 0)
    with pytest.raises(AngularWindowRefusal, match="precision cannot be proved"):
        if name == "tangent":
            module._certify_chart_tangent(frame, 1.0, 0.0, 0.0, 1.0, math.nan, np.array((1.0, 1.0)))
        else:
            module._certify_chart_acceleration(frame, zero, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), 1.0, math.nan,
                                               np.array((0.0, 1.0)), np.array((1.0, 0.0)))
