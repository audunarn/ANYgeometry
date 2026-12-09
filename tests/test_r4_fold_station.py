"""R4 item 2: certified stations of fold-anchored branch charts.

A fold chart (``left_square``, ``right_square``, ``both_sine``) is published with the
anchored discriminant D(theta) - D(anchor): the stored float anchor is the fold by
definition. These tests pin the certified enclosures to that curve (independently
evaluated with mpmath for the cylinder pair) and show that the routes which used to
refuse fold charts now prepare the fixtures that main prepared.
"""

import math
from fractions import Fraction as F

import mpmath as mp
import numpy as np
import pytest

from anygeometry import GeometryModel
from anygeometry.exact_curves import CylinderIntersectionCurve
from anygeometry.exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted
from anygeometry.surfaces import Cylinder

mp.mp.dps = 60
_FOLD = math.asin(0.6)
_FIRST = Cylinder(origin=(0, 0, -2), axis=(0, 0, 1), radius=1.0, height=4.0, radial_direction=(1, 0, 0))
_SECOND = Cylinder(origin=(-2, 0, 0), axis=(1, 0, 0), radius=0.6, height=4.0, radial_direction=(0, 1, 0))
_CHARTS = (("right_square", 0.0, _FOLD), ("left_square", _FOLD, -_FOLD), ("both_sine", -_FOLD, 2*_FOLD),
           ("right_square", 0.3, _FOLD-0.3))
_STATIONS = (F(0), F(1, 1000), F(1, 4), F(1, 2), F(3, 4), F(999, 1000), F(1))


def _mp(value):
    return mp.mpf(value.numerator)/value.denominator if isinstance(value, F) else mp.mpf(value)


def _anchored(curve, t):
    """The published anchored branch of the orthogonal pair, evaluated independently."""
    start, sweep = mp.mpf(curve.start_angle), mp.mpf(curve.sweep_angle)
    if curve.parameterization == "right_square":
        anchor, theta = start+sweep, start+sweep-sweep*(1-t)**2
    elif curve.parameterization == "left_square":
        anchor, theta = start, start+sweep*t*t
    else:
        anchor = start if t <= mp.mpf(1)/2 else start+sweep
        theta = start+sweep*mp.sin(mp.pi*t/2)**2
    y, y_anchor = mp.sin(theta), mp.sin(anchor)
    # x^2+y^2 = 1 on the first support; y^2 + z^2 = r2^2 - (r2^2 - y_a^2) on the anchored second.
    return mp.matrix([mp.cos(theta), y, curve.branch*mp.sqrt(max(y_anchor*y_anchor-y*y, 0))])


def _jet(curve, t, order):
    from anygeometry.r4_fold_station import fold_station_jet

    for level in range(L_MAX+1):
        try:
            return fold_station_jet(Canonical(level), curve, t, order=order)
        except _BudgetExhausted:
            continue
    raise AssertionError("fold station was not enclosed at any level")


def _contains(box, value, slack):
    return _mp(box.lo)-slack <= value <= _mp(box.hi)+slack


@pytest.mark.parametrize("kind,start,sweep", _CHARTS)
@pytest.mark.parametrize("branch", (-1, 1))
def test_cylinder_fold_station_encloses_the_anchored_branch(kind, start, sweep, branch):   # FAILS-ON-OLD (no module)
    curve = CylinderIntersectionCurve(_FIRST, _SECOND, start, sweep, branch, parameterization=kind)
    # The float evaluator publishes the same branch (sign convention check, not a decision).
    assert abs(float(curve.evaluate(0.5)[2]) - float(_anchored(curve, mp.mpf(1)/2)[2])) < 1e-9
    h = mp.mpf(10)**-12
    for t in _STATIONS:
        point, velocity, acceleration = _jet(curve, t, 2)
        x = _mp(t)
        if 0 < x < 1:
            rate = (_anchored(curve, x+h)-_anchored(curve, x-h))/(2*h)
            bend = (_anchored(curve, x+h)-2*_anchored(curve, x)+_anchored(curve, x-h))/h**2
        else:
            sign = 1 if x == 0 else -1
            near, far = _anchored(curve, x+sign*h), _anchored(curve, x+2*sign*h)
            rate = sign*(-3*_anchored(curve, x)+4*near-far)/(2*h)
            bend = (_anchored(curve, x)-2*near+far)/h**2
        for i in range(3):
            assert _contains(point[i], _anchored(curve, x)[i], mp.mpf(10)**-40), (t, "point", i)
            assert _contains(velocity[i], rate[i], mp.mpf(10)**-9), (t, "velocity", i)
            assert _contains(acceleration[i], bend[i], mp.mpf(10)**-6), (t, "acceleration", i)
            assert point[i].hi-point[i].lo < 1e-12 and velocity[i].hi-velocity[i].lo < 1e-9


def test_the_fold_end_is_the_stored_anchor_not_the_raw_root():
    """At the fold end the anchored radical is exactly zero, although the raw D(anchor) is not."""
    from anygeometry.r4_fold_station import fold_station_jet

    curve = CylinderIntersectionCurve(_FIRST, _SECOND, 0.0, _FOLD, 1, parameterization="right_square")
    raw = mp.mpf(0.6)**2-mp.sin(mp.mpf(_FOLD))**2   # nonzero residual of the binary64 anchor
    assert raw != 0
    point, _ = fold_station_jet(Canonical(2), curve, F(1))
    # z = 0 exactly up to the enclosure of the anchor's sine: the anchored curve ends on the fold.
    assert point[2].lo <= 0 <= point[2].hi and point[2].hi-point[2].lo < 1e-30


def test_fold_station_refuses_outside_its_chart_and_for_linear_charts():
    from anygeometry.r4_fold_station import fold_station_jet

    curve = CylinderIntersectionCurve(_FIRST, _SECOND, 0.0, _FOLD, 1, parameterization="right_square")
    with pytest.raises(_BudgetExhausted):
        fold_station_jet(Canonical(0), curve, F(3, 2))
    linear = CylinderIntersectionCurve(_FIRST, _SECOND, 0.0, _FOLD/2, 1)
    with pytest.raises(_BudgetExhausted):
        fold_station_jet(Canonical(0), linear, F(1, 2))


def test_crossing_pipes_with_fold_branches_plan_under_r4():               # FAILS-ON-OLD (unbound station type)
    from anygeometry import IntersectionBatchPolicy, apply_intersections, plan_intersections
    from anygeometry.generators import cylinder

    model = cylinder(1., 4., origin=(0, 0, -2), circumferential_segments=4)
    model.insert_model(cylinder(0.6, 4., origin=(-2, 0, 0), axis=(1, 0, 0), radial_direction=(0, 1, 0),
                                circumferential_segments=4))
    faces = tuple(model.handle('face', f) for f in sorted(model.faces))
    policy = IntersectionBatchPolicy()
    apply_intersections(model, plan_intersections(model, faces, policy=policy), policy=policy)
    assert model.validate_topology() == ()
    kinds = {edge.curve.parameterization for edge in model.edges.values()
             if type(edge.curve) is CylinderIntersectionCurve}
    assert kinds & {"left_square", "right_square", "both_sine"}


def _fold_quadric_curves():
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from test_parabolic_quadric_supports import run_plan, spline_wall_with_a_pipe

    model, faces = spline_wall_with_a_pipe(radius=.9, y=.2)
    run_plan(model, faces)
    return [edge.curve for _, edge in sorted(model.edges.items())
            if type(edge.curve) is QuadricIntersectionCurve and edge.curve.parameterization != "linear"]


def test_quadric_fold_station_agrees_with_the_published_branch():         # FAILS-ON-OLD (exact double root)
    from anygeometry.r4_quadric_station import station_from_definition

    curves = _fold_quadric_curves()
    assert curves
    for curve in curves:
        for t in _STATIONS:
            jet = None
            for level in range(L_MAX+1):
                try:
                    jet = station_from_definition(Canonical(level), curve, t, second_order=True)
                    break
                except _BudgetExhausted:
                    continue
            assert jet is not None
            reference = (curve.evaluate(float(t)), curve.derivative(float(t)), curve.second_derivative(float(t)))
            for boxes, values in zip(jet, reference):
                values = np.asarray(values, dtype=float).reshape(-1)
                scale = 1+float(np.max(np.abs(values)))
                for box, value in zip(boxes, values):
                    # The float route rounds the same anchored definition; it is a witness, not the reference.
                    assert float(box.lo)-1e-10*scale <= value <= float(box.hi)+1e-10*scale
                    assert float(box.hi-box.lo) < 1e-8*scale
        from anygeometry.r4_quadric_station import fold_branch_enclosure

        for lo, hi in ((F(0), F(1, 8)), (F(7, 16), F(9, 16)), (F(15, 16), F(1))):
            boxes = fold_branch_enclosure(Canonical(1), curve, Box(lo, hi))
            for t in np.linspace(float(lo), float(hi), 9):
                for box, value in zip(boxes, np.asarray(curve.evaluate(t), dtype=float).reshape(-1)):
                    assert float(box.lo)-1e-12 <= value <= float(box.hi)+1e-12
