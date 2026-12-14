"""R4 final fix G27 (owner decisions 126/127, final-fix round 12; findings rev/out_11.txt 1-3): with both R4 contexts
off, main's fallback route accepts only on exact evidence about the PUBLISHED points: the clamp of a linear quadric
trace is decided by the evaluator's FLOAT discriminant (not the exact one), the evaluator's own root selection is
mirrored (a linear coefficient that is exactly zero publishes the direct root, so an ordinary trace keeps main's
answer), and a loop with a CylinderIntersectionCurve span is decided against that span's published points too."""
import math

import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve
from anygeometry.material_arrangement import _clip_intervals
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from test_r4_final_g23_exact_station_and_branch import _sector
from test_r4_final_g26_clamp_span_callback import _domain

_R = .6209859870365597


# Finding 1: the exact discriminant is positive at the start, the evaluator's float one is negative and clamps.

def test_float_clamped_start_with_a_positive_exact_discriminant_is_refused():
    first = Cylinder((0, 0, 1), (0, 0, 1), (1, 0, 0), 1, 1)
    domain = _sector((0, 0, .9999999999999), (1, 0, 0), (0, 1, 0), _R, 4*_R, .4, 3.5)
    curve = QuadricIntersectionCurve(first, domain.support, -.67, .67, 1)
    start = np.asarray(curve.evaluate(0.), dtype=float)
    assert abs(math.hypot(start[1], start[2]-.9999999999999)-_R) > 6e-8               # the published start leaves B
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(domain, curve, 1e-9, lambda: None)                  # was (011d5fa): ((0., 1.),)


# Finding 2 (regression of 011d5fa): coincident axial origins, the linear coefficient is identically zero.

def test_zero_linear_coefficient_trace_keeps_mains_answer():
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1)
    a = math.asin(.5)
    domain = _sector((0, 0, 0), (1, 0, 0), (0, 1, 0), .5, 2, .4, 3.5)
    curve = QuadricIntersectionCurve(first, domain.support, -a, a, 1)
    assert _clip_intervals(domain, curve, 1e-9, lambda: None) == ((0., 1.),)   # main; 011d5fa refused
    other = _sector((0, 0, 0), (1, 0, 0), (0, 1, 0), .5, 2, -.4, 3.5)
    kept = _clip_intervals(other, QuadricIntersectionCurve(first, other.support, -a, a, 1), 1e-9, lambda: None)
    assert len(kept) == 1 and kept[0][1] == 1.                              # main: ((0.000953..., 1.0),)


# Finding 3: a query 5e-9 from the CylinderIntersectionCurve span itself.

def _branch_domain():
    second = Cylinder((0, 0, .5), (1, 0, 0), (0, 1, 0), .5, 2, -3.5, 2.2)
    return _domain(CylinderIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1), second, .4, -.8, 1))


def test_query_near_the_branch_span_is_not_strict_interior():
    domain = _branch_domain()
    with pytest.raises(TrimMembershipRefusal):
        domain.contains_uv((.5, .999999995), 1e-8, boundary=False)         # was (011d5fa): True


def test_query_clear_of_the_branch_span_keeps_mains_answer():
    domain = _branch_domain()
    assert domain.contains_uv((.5, .999999995), 1e-8, boundary=True) is True
    assert domain.contains_uv((.5, .75), 1e-8, boundary=False) is True
    assert domain.contains_uv((.5, .25), 1e-8) is False
