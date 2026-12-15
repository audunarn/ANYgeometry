"""R4 final fix G26 (owner decisions 126/127, final-fix round 11; findings rev/out_10.txt 1-3): with both R4 contexts
off, main's fallback route accepts only on exact evidence about the exact points: a linear quadric trace's clamped
(negative-radicand) points are proved within the tolerance of the face, a loop with a CylinderIntersectionCurve
span is still decided exactly against its other spans, and a cancellation callback's own query of the arranged
domain takes the standalone route (with its agreement guard), not the arrangement's main retry."""
import math

import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve
from anygeometry import material_arrangement as ma
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import (ArrangementPath, MaterialDomain, _clip_intervals, _main_route,
                                              arrange_material)
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_angular_loop import AngularLoop
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from test_r4_final_g23_exact_station_and_branch import _sector

_A = math.asin(.5)


# Finding 1: a linear QuadricIntersectionCurve publishes clamped points (negative radicand) off its second support.

def _wide():
    big = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 100, 1)
    return big, _sector((0, 0, 64), (1, 0, 0), (0, 1, 0), 50, 200, -3.5, 2.2)


def test_clamped_start_of_a_linear_quadric_trace_is_refused():
    big, domain = _wide()
    curve = QuadricIntersectionCurve(big, domain.support, -_A-5e-11, _A, -1)
    start = np.asarray(curve.evaluate(0.), dtype=float)
    assert abs(math.hypot(start[1], start[2]-64)-50) > 4e-9                  # the clamped start leaves B
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(domain, curve, 1e-9, lambda: None)                  # was (90d82e3): ((0., 1.),)


def test_clamped_points_within_the_tolerance_keep_the_trace():
    big, domain = _wide()
    curve = QuadricIntersectionCurve(big, domain.support, -_A-5e-11, _A, -1)
    assert _clip_intervals(domain, curve, 1e-8, lambda: None) == ((0., 1.),)
    ordinary = QuadricIntersectionCurve(big, domain.support, -_A, 2*_A, -1)   # both ends at rounded transitions
    assert _clip_intervals(domain, ordinary, 1e-12, lambda: None) == _clip_intervals(
        domain, ordinary, 1e-9, lambda: None)


# Findings 2 and 3: a point 5e-9 from the lower arc, which main's ray test answers as strict interior.

_LOWER = EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, .1), -.4, .8)
_Z = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1)
_NEAR = (.5, .500000005)


def _domain(upper):
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.4, .8)
    edges = (_LOWER, LinePath(tuple(_LOWER.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(_LOWER.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    return MaterialDomain(1, support, loops, _default_partial_trim=(None, loops))


def _branch_domain():
    second = Cylinder((0, 0, .5), (1, 0, 0), (0, 1, 0), .5, 2, -3.5, 2.2)
    return _domain(CylinderIntersectionCurve(_Z, second, .4, -.8, 1))


def test_branch_span_does_not_disable_the_other_spans():
    domain = _branch_domain()
    with pytest.raises(TrimMembershipRefusal):
        domain.contains_uv(_NEAR, 1e-8, boundary=False)                    # was (90d82e3): True


def test_branch_span_loop_keeps_mains_clear_answers():
    domain = _branch_domain()
    assert domain.contains_uv(_NEAR, 1e-8, boundary=True) is True
    assert domain.contains_uv((.5, .75), 1e-8, boundary=False) is True
    assert domain.contains_uv((.5, .25), 1e-8) is False


def _arc_domain():
    return _domain(EllipticArc((0, 0, 1), (1, 0, 0), (0, 1, 0), .4, -.8))


def _callback_query(domain, uv, tolerance, boundary):
    seen = []

    def callback():
        if _main_route(domain) and not seen:
            try:
                seen.append(domain.contains_uv(uv, tolerance, boundary=boundary))
            except TrimMembershipRefusal as refusal:
                seen.append(refusal.predicate)
        return False
    arrange_material(domain, (), tolerance=tolerance, cancellation_check=callback)
    assert len(seen) == 1, seen
    return seen[0]


def test_callback_query_during_the_retry_takes_the_standalone_guard():
    domain = _arc_domain()
    assert AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0]).classify(_NEAR, 1e-8) == "Boundary"
    with pytest.raises(TrimMembershipRefusal):
        domain.contains_uv(_NEAR, 1e-8, boundary=False)
    assert type(_callback_query(domain, _NEAR, 1e-8, False)) is str         # was (90d82e3): True


def test_callback_query_keeps_the_standalone_answer():
    domain = _arc_domain()
    assert domain.contains_uv((.5, .75), 1e-8, boundary=False) is True
    assert _callback_query(domain, (.5, .75), 1e-8, False) is True
    assert ma._CONTEXTS_OFF_ROUTE.get() is None
