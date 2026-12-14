"""R4 final fix G23 (owner decisions 119-124, redesign round 2; findings rev/out_8.txt 1-3): with both R4 contexts off,
main's float route on a Cylinder/Cone face keeps a trace only once the whole trace is proved on the face's surface in
EVERY entry that retains one (a standalone clipping too, whatever the route frames), returns main's answer for a query
station only when it equals the exact decision of the exact station against the exact stored boundary loops, and
proves a CylinderIntersectionCurve trace on its carrier from the exact distance of every anchored half (not from
field identity)."""
import math
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve
from anygeometry import material_arrangement as ma
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.exact_predicates import Box, Canonical, exact
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _clip, _clip_intervals
from anygeometry.r4_fold_station import fold_ranges
from anygeometry.r4_trim_membership import TrimMembershipRefusal


def _sector(origin, axis, radial, radius, height, start, sweep, lower=None):
    """A cylinder sector bounded by its own arcs (or ``lower``) and rulings, without an admitted partial-trim
    certificate (both R4 contexts off: the default route refuses and main's route is the fallback)."""
    o, a, r = (np.asarray(v, dtype=float) for v in (origin, axis, radial))
    c = np.cross(a, r)
    support = Cylinder(tuple(o), tuple(a), tuple(r), radius, height, start, sweep)
    lower = lower or EllipticArc(tuple(o), tuple(radius*r), tuple(radius*c), start, sweep)
    upper = EllipticArc(tuple(o+height*a), tuple(radius*r), tuple(radius*c), start+sweep, -sweep)
    edges = (lower, LinePath(tuple(lower.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(lower.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    return MaterialDomain(1, support, loops, _default_partial_trim=(None, loops))


def _unit_sector(lower=None):
    return _sector((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.4, .8, lower)


# Finding 1: standalone clipping (batch intersections, attachment remapping) bypassed the whole-trace proof.

def _off_face_arc():
    # out_7 finding 1: ends and midpoint on the cylinder, quarter stations 9.42e-6 outside.
    return EllipticArc((.5, 0, .5), (.5, 0, 0), (0, .7088841665643433, 0), -.2, .4)


@pytest.mark.parametrize("entry", [_clip_intervals, _clip], ids=["clip_intervals", "clip"])
def test_standalone_clipping_proves_the_whole_trace(entry):
    domain, arc = _unit_sector(), _off_face_arc()
    quarter = np.asarray(arc.evaluate(.25), dtype=float)
    assert math.hypot(quarter[0], quarter[1])-1 > 9e-6
    assert ma._CONTEXTS_OFF_ROUTE.get() is None                    # no route frame is open
    with pytest.raises(TrimMembershipRefusal):
        entry(domain, arc, 1e-8, lambda: None)                     # was (3caf5b9): ((0., 1.),)


def test_standalone_clipping_keeps_an_on_face_trace():
    arc = EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, 0), -.05, .1)
    assert _clip_intervals(_unit_sector(), arc, 1e-8, lambda: None) == ((0., 1.),)


# Finding 2: main's answer at tolerance -+ delta does not prove membership (its ray crossing rounds).

_H = .5000000000000003


def _tilted_lower_sector():
    # Lower boundary z = h + 1e-5 sin(theta): the plane section through (1, 0, h) at theta = 0.
    return _unit_sector(EllipticArc((0, 0, _H), (1, 0, 0), (0, 1, 1e-5), -.4, .8))


def test_station_exactly_on_the_boundary_is_not_answered_interior():
    domain = _tilted_lower_sector()
    query = LinePath((1, 0, -1), (1, 0, _H))
    assert float(query.evaluate(1.)[2]) != _H        # the exact endpoint (1, 0, h) is on the boundary; its float is not
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(query, 1., 1e-12, boundary=False)                 # was (3caf5b9): True


def test_same_station_from_another_start_keeps_mains_answer():
    assert _tilted_lower_sector().contains(LinePath((1, 0, 0), (1, 0, _H)), 1., 1e-12, boundary=False) is False


# Finding 3: identical second-carrier fields do not put an anchored fold chart on that carrier.

_A = math.asin(.5)


def _x_sector():
    return _sector((0, 0, 10), (1, 0, 0), (0, 1, 0), .5, 2, -.4, 3.9)


def _fold_branch(start, sweep, kind="both_sine"):
    return CylinderIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1), _x_sector().support,
                                     start, sweep, 1, kind)


def _off_b(curve, t):
    point = np.asarray(curve.evaluate(t), dtype=float)
    return math.hypot(point[1], point[2]-10)-.5


@pytest.mark.parametrize("start, sweep", [(-_A, 2*_A-5e-13), (-_A+5e-13, 2*_A-5e-13)], ids=["end_half", "start_half"])
def test_anchored_half_off_the_second_carrier_is_refused(start, sweep):
    domain, curve = _x_sector(), _fold_branch(start, sweep)
    assert max(abs(_off_b(curve, t)) for t in (.25, .75)) > 4e-13
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(domain, curve, 1e-13, lambda: None)            # was (3caf5b9): ((0., 1.),)
    with pytest.raises(TrimMembershipRefusal):
        ma._run_in_frame(domain, "main", lambda: _clip_intervals(domain, curve, 1e-13, lambda: None))


def test_fold_chart_whose_anchors_are_the_folds_keeps_its_trace():
    domain, curve = _x_sector(), _fold_branch(-_A, 2*_A)
    assert ma._branch_on_carrier(curve, domain.support, 1e-13)
    assert _clip_intervals(domain, curve, 1e-13, lambda: None) == ((0., 1.),)


def test_anchored_half_distance_is_the_anchor_normal():
    # The exact anchored station (r4_fold_station) lies |N_a| / |C| from the second axis; here N = sin(theta), |C| = 1.
    curve = _fold_branch(-_A, 2*_A-5e-13)
    engine = Canonical(1)
    end = exact(-_A)+exact(2*_A-5e-13)
    for parameter in (Fraction(3, 4), Fraction(7, 8)):
        _theta, _axial, (_x, y, z) = fold_ranges(engine, curve, Box(parameter, parameter))
        distance2 = engine.add(engine.square(y), engine.square(engine.sub(z, 10)))
        expected = math.sin(float(end))**2
        assert abs(float(distance2.lo)-expected) < 1e-15 and abs(float(distance2.hi)-expected) < 1e-15
    assert ma._branch_on_carrier(curve, _x_sector().support, 1e-12)          # 4.33e-13 is inside 1e-12
    assert not ma._branch_on_carrier(curve, _x_sector().support, 1e-13)


def test_first_carrier_and_linear_branches_keep_their_traces():
    sector = _unit_sector()
    branch = CylinderIntersectionCurve(sector.support, Cylinder((0, 0, .5), (1, 0, 0), (0, 1, 0), .5, 1), .1, .1, 1)
    assert ma._branch_on_carrier(branch, sector.support, 1e-12)
    linear = _fold_branch(-.4, .8, "linear")
    assert ma._branch_on_carrier(linear, _x_sector().support, 1e-13)
