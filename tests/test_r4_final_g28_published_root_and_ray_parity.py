"""R4 final fix G28 (owner decisions 127/128, final-fix round 13; findings rev/out_12.txt 1-3): with both R4 contexts
off, main's fallback route accepts only on exact evidence about the PUBLISHED points: a positive float radicand of a
linear quadric trace is bounded with every cancellation of the evaluator's float root (not taken as a branch point),
a point clear of a loop with a CylinderIntersectionCurve span is classified by an exact ray parity of that loop
(main's float parity must agree), and the CylinderIntersectionCurve span enclosure charges each rounding to the
coordinates it actually reads (an inert translation keeps main's answer)."""
import math

import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _clip_intervals
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from test_r4_final_g23_exact_station_and_branch import _sector


# Finding 1: both float radicands positive, but the evaluator's cancellation moves the published points off B.

def test_positive_radicand_cancellation_is_refused():
    domain = _sector((0, 0, 0), (1, 0, 0), (0, 1, 0), 1/128, 2048, -.4, 3.5)
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1024, 1)
    curve = QuadricIntersectionCurve(first, domain.support, -7e-6, 1.4e-5, 1)
    start = np.asarray(curve.evaluate(0.), dtype=float)
    assert abs(math.hypot(start[1], start[2])-1/128) > 5e-9                       # the published start leaves B
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(domain, curve, 1e-9, lambda: None)                        # was (2ba39ae): ((0., 1.),)


def test_positive_radicand_ordinary_traces_keep_mains_answer():
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1)
    a = .9*math.asin(.5)
    for shift in (0., 37.5, 1e3):
        domain = _sector((shift-2, 0, .3), (1, 0, 0), (0, 1, 0), .5, 4, -3.1, 6.2)
        moved = Cylinder((shift, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1)
        for branch in (1, -1):
            curve = QuadricIntersectionCurve(moved if shift else first, domain.support, -a, 2*a, branch)
            assert _clip_intervals(domain, curve, 1e-9, lambda: None) == ((0., 1.),)     # main


# Finding 2: the horizontal ray through the query meets the CylinderIntersectionCurve span at its tangent end.

def _cic_domain(start, sweep, origin, radius, shift=0.):
    face = Cylinder((shift, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, start, sweep)
    other = Cylinder((shift+origin[0], origin[1], origin[2]), (1, 0, 0), (0, 1, 0), radius, 2, -3.5, 2.2)
    lower = EllipticArc((shift, 0, 0), (1, 0, 0), (0, 1, 0), start, sweep)
    upper = CylinderIntersectionCurve(face, other, start+sweep, -sweep, 1)
    edges = (lower, LinePath(tuple(lower.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(lower.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    return MaterialDomain(1, face, loops, _default_partial_trim=(None, loops))


def test_exterior_point_on_the_tangent_end_ray_is_not_interior():
    domain = _cic_domain(-.16, .16, (0, 0, .1), .2)
    with pytest.raises(TrimMembershipRefusal):
        domain.contains_uv((.1, .3), 1e-9, boundary=False)       # upper boundary z = .2393...; was (2ba39ae): True


def test_clear_points_of_a_branch_loop_keep_mains_answer():
    domain = _cic_domain(-.16, .16, (0, 0, .1), .2)
    for uv, expected in (((.1, .2), True), ((.1, .28), False), ((.5, .25), True), ((.9, .1), True)):
        for boundary in (False, True):
            assert domain.contains_uv(uv, 1e-9, boundary=boundary) is expected              # main


# Finding 3: a translation along the second axis is inert for the span's axial coefficient.

@pytest.mark.parametrize("shift", [0., 256.])
def test_inert_translation_keeps_mains_answer(shift):
    domain = _cic_domain(-.4, .8, (0, 0, .5), .5, shift)
    assert domain.contains_uv((.5, .999999997), 1e-9, boundary=False) is True    # main; 2ba39ae refused at 256
