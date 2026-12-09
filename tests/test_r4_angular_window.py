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
    mpmath.mp.prec = 200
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
    mpmath.mp.prec = 300
    rel = mpmath.atan2(mpmath.mpf(y), mpmath.mpf(x)) - (mpmath.mpf(start) + mpmath.mpf(sweep) / 2)
    return rel - 2 * mpmath.pi * mpmath.floor((rel + mpmath.pi) / (2 * mpmath.pi))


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
            assert (u * sweep - sweep / 2 > 0) == (truth > 0)
    assert refused and decided
    with pytest.raises(AngularWindowRefusal, match="angular_window"):
        Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0, 0.3, 2 * math.pi - 4e-15).local_uv(
            (0.9553364891256088, 0.29552020666133066, 0.5))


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
            assert support.local_uv(point) == _main_local_uv(support, point)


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
