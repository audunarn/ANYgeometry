"""R4 final fix G25 (owner decisions 126/127, final-fix round 10; findings rev/out_9.txt 1-4): with both R4 contexts
off, every accept of main's fallback route on a Cylinder face is made from exact evidence about the EXACT point the
evaluator publishes (float cancellation, snapped double-transition ends, anchored halves), and a direct chart query
returns main's ray answer only when the exact stored-chart walk (exact nearest boundary distance) agrees."""
import math

import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve
from anygeometry import material_arrangement as ma
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import _clip_intervals
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from test_r4_final_g23_exact_station_and_branch import _sector, _unit_sector

_Z = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1)
_A = math.asin(.5)


# Finding 1: an anchored QuadricIntersectionCurve trace passed the whole-trace proof by second-support identity.

def _qic_sector():
    return _sector((0, 0, .32), (1, 0, 0), (0, 1, 0), .5, 2, -3.5, 2.2)


def test_anchored_quadric_trace_off_its_second_support_is_refused():
    domain = _qic_sector()
    curve = QuadricIntersectionCurve(_Z, domain.support, -_A+5e-13, _A, -1, "left_square")
    start = np.asarray(curve.evaluate(0.), dtype=float)
    assert abs(math.hypot(start[1], start[2]-.32)-.5) > 4e-13                 # the anchored start leaves B
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(domain, curve, 1e-13, lambda: None)                   # was (d3b475a): ((0., 1.),)


def test_linear_quadric_trace_keeps_its_proof():
    domain = _qic_sector()
    curve = QuadricIntersectionCurve(_Z, domain.support, -.4, .5, -1)
    assert _clip_intervals(domain, curve, 1e-9, lambda: None) == ((0., 1.),)


# Finding 2: a published station displaced by float cancellation fabricated an isolated contact.

def test_cancelled_far_line_publishes_no_contact_off_the_segment():
    domain, contacts = _unit_sector(), []
    line = LinePath((1, 0, 2.**53), (1, 0, .5))
    assert tuple(float(v) for v in line.evaluate(1.)) == (1., 0., 0.)      # the exact end is (1, 0, .5)
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(domain, line, 1e-8, lambda: None, isolated_contacts=contacts)   # was: ((), [(1, 0, 0)])
    assert contacts == []
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(line, 1., 1e-8)                                       # was (d3b475a): True


def test_ordinary_line_station_keeps_mains_answer():
    domain = _unit_sector()
    assert domain.contains(LinePath((1, 0, 2), (1, 0, .5)), 1., 1e-8) is True
    assert domain.contains(LinePath((1, 0, 2), (1, 0, 1.5)), 1., 1e-8) is False


# Finding 3: a snapped double-transition end of a linear CylinderIntersectionCurve was certified unsnapped.

def _cic_sector():
    return _sector((-1, 0, 10), (1, 0, 0), (0, 1, 0), 1+1e-13, 2, -.4, .8)


def test_snapped_branch_end_is_not_certified_from_the_unsnapped_radical():
    domain = _cic_sector()
    curve = CylinderIntersectionCurve(_Z, domain.support, math.pi/2, .1, 1)
    end = np.asarray(curve.evaluate(0.), dtype=float)
    assert math.hypot(end[1], end[2]-10)-(1+1e-13) < -9e-14                  # the published end is off B
    assert not ma._branch_on_carrier(curve, domain.support, 1e-14)
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(curve, 0., 1e-14)                                    # was (d3b475a): True


def test_unsnapped_branch_station_keeps_mains_answer():
    domain = _sector((-1, 0, 10), (1, 0, 0), (0, 1, 0), 1, 2, -.4, .8)
    curve = CylinderIntersectionCurve(_Z, domain.support, math.pi/2-.2, .1, 1)
    assert domain.contains(curve, .5, 1e-9) is True


# Finding 4: a direct chart query 5e-9 from the lower arc (but 5e-8 along the ray) was answered strict interior.

def _wavy_sector():
    return _unit_sector(EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, .1), -.4, .8))


def test_point_near_a_boundary_off_the_ray_is_not_strict_interior():
    domain = _wavy_sector()
    with pytest.raises(TrimMembershipRefusal):
        domain.contains_uv((.5, .500000005), 1e-8, boundary=False)          # was (d3b475a): True


def test_direct_chart_queries_keep_mains_answers():
    domain = _wavy_sector()
    assert domain.contains_uv((.5, .500000005), 1e-8, boundary=True) is True
    assert domain.contains_uv((.5, .75), 1e-8, boundary=False) is True
    assert domain.contains_uv((.5, .25), 1e-8) is False
