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

_FOLD = math.asin(0.6)
_FIRST = Cylinder(origin=(0, 0, -2), axis=(0, 0, 1), radius=1.0, height=4.0, radial_direction=(1, 0, 0))
_SECOND = Cylinder(origin=(-2, 0, 0), axis=(1, 0, 0), radius=0.6, height=4.0, radial_direction=(0, 1, 0))
_CHARTS = (("right_square", 0.0, _FOLD), ("left_square", _FOLD, -_FOLD), ("both_sine", -_FOLD, 2*_FOLD),
           ("right_square", 0.3, _FOLD-0.3))
_STATIONS = (F(0), F(1, 1000), F(1, 4), F(1, 2), F(3, 4), F(999, 1000), F(1))


@pytest.fixture(scope="module", autouse=True)
def _precision():
    """The bits of the independent references (some checks need 60 digits), for every test here and no other."""
    with mp.workprec(320):
        yield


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
        if kind == "both_sine" and t == F(1, 2):
            continue   # the halves' seam refuses (test_both_sine_seam_refuses...)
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


# --- Codex round 1 regressions (each FAILS on 87f42b4) --------------------------------------

def _cylinder(origin, radius, axis=(1, 0, 0), radial=(0, 1, 0)):
    return Cylinder(origin=origin, axis=axis, radius=radius, height=4.0, radial_direction=radial)


_UNIT = _cylinder((0, 0, 0), 1.0, axis=(0, 0, 1), radial=(1, 0, 0))


def _first_level(function, curve, parameter, **options):
    for level in range(L_MAX+1):
        try:
            return function(Canonical(level), curve, parameter, **options)
        except _BudgetExhausted:
            continue
    return None


@pytest.fixture
def ratio_everywhere(monkeypatch):
    """The evaluator, and the proofs that follow it, take ``c/q`` also where it is only rounding (``base_fold``)."""
    monkeypatch.setattr("anygeometry.quadric_curves.base_fold", lambda fs, anchor, run: False)
    monkeypatch.setattr("anygeometry.r4_published_span.base_fold", lambda fs, anchor, run: False)


def test_quadric_small_root_is_the_published_c_over_q(ratio_everywhere):
    """The evaluator takes the small root as c/q with the anchored radical, which is not the root of
    the anchored quadratic. Near the fold of this offset pair they differ by ~1e-7."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import fold_branch_enclosure, station_from_definition

    z0 = -1e-10
    curve = QuadricIntersectionCurve(_UNIT, _cylinder((-2, 0, z0), 0.6), 0.0, _FOLD, 1, "right_square")
    anchor, sweep, offset = _mp(F(_FOLD)), _mp(F(_FOLD)), _mp(F(z0))

    def published(t):
        # Ruling z = s on the unit cylinder: s^2 - 2 z0 s + z0^2 + sin^2 - 0.36 = 0 (a = 1, b = -2 z0 > 0).
        theta = anchor-sweep*(1-t)**2
        b, c = -2*offset, offset**2+mp.sin(theta)**2-_mp(F(0.6))**2
        radical = mp.sqrt(4*(mp.sin(anchor)**2-mp.sin(theta)**2))
        return c/(-(b+radical)/2)

    assert abs(published(_mp(F(3, 4)))-float(curve.evaluate(0.75)[2])) < 1e-12   # formula check
    gap = published(mp.mpf(1))-(offset)
    assert abs(gap) > 1e-8   # c/q is not the anchored quadratic's root here
    for t in (F(1), F(1)-F(1, 10**12), F(3, 4)):
        jet = _first_level(station_from_definition, curve, t, second_order=True)
        assert jet is not None
        assert _contains(jet[0][2], published(_mp(t)), mp.mpf(10)**-40), t
    ranges = _first_level(fold_branch_enclosure, curve, Box(F(15, 16), F(1)))
    assert ranges is not None and _contains(ranges[2], published(mp.mpf(1)), mp.mpf(10)**-40)


@pytest.mark.parametrize("z0", (-1e-13, -1e-10, -1e-7, -5.38e-6, -5.40e-6, -1e-3))
def test_quadric_small_root_station_follows_the_evaluator_beside_the_base_curve(z0):
    """|B| = 2 |z0| at the fold: the direct root up to 2**-16*sqrt(.5), ``c/q`` above. Station, jet and range follow both."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve, base_fold
    from anygeometry.r4_quadric_station import fold_branch_enclosure, station_from_definition

    curve = QuadricIntersectionCurve(_UNIT, _cylinder((-2, 0, z0), 0.6), 0.0, _FOLD, 1, "right_square")
    direct = base_fold(curve.plan().floats(), _FOLD, -_FOLD)
    assert direct == (z0 >= -5.38e-6)
    for t in (F(1), F(1)-F(1, 2**40), F(1)-F(1, 2**27), F(3, 4)):
        jet = _first_level(station_from_definition, curve, t, second_order=True)
        assert jet is not None
        published = curve.evaluate(float(t))
        assert all(box.lo-F(1, 2**50) <= F(float(v)) <= box.hi+F(1, 2**50) for box, v in zip(jet[0], published)), t
        if t == 1 and direct:       # the fold of the exact pair is at z0
            assert abs(float(published[2])-z0) < 1e-15 and jet[0][2].hi-jet[0][2].lo < F(1, 2**60)
    ranges = _first_level(fold_branch_enclosure, curve, Box(F(1)-F(1, 2**20), F(1)))
    assert ranges is not None
    for t in (1.0, 1-2.0**-40, 1-2.0**-27, 1-2.0**-24, 1-2.0**-20):
        assert all(box.lo <= F(float(v)) <= box.hi for box, v in zip(ranges, curve.evaluate(t))), t


def test_both_sine_right_end_velocity_uses_the_exact_anchor():
    """delta = 0 at the right end must stay rational: a binary64 midpoint loses the exact anchor."""
    from anygeometry.r4_fold_station import fold_station_jet

    y, r = 0.4, 0.55
    start = math.asin(y-r)
    sweep = math.asin(y+r)-start
    curve = CylinderIntersectionCurve(_UNIT, _cylinder((-2, y, 0), r), start, sweep, 1, parameterization="both_sine")
    anchor = _mp(F(start)+F(sweep))
    expected = -mp.pi/2*mp.sqrt(2*_mp(F(sweep))*(mp.sin(anchor)-mp.mpf(y))*mp.cos(anchor))
    velocity = fold_station_jet(Canonical(1), curve, F(1))[1][2]
    assert _mp(velocity.lo) <= expected <= _mp(velocity.hi)


@pytest.mark.parametrize("cls", ("cylinder", "quadric"))
def test_both_sine_seam_refuses_station_and_ranges_starting_there(cls):
    """The halves subtract different stored anchors; t = 1/2 has no certified jet or one-sided range."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_fold_station import fold_ranges, fold_station_jet
    from anygeometry.r4_quadric_station import fold_branch_enclosure, station_from_definition

    start, end = math.asin(-0.4), math.asin(0.8)
    other = _cylinder((-2, 0.2, 0), 0.6)
    if cls == "cylinder":
        curve = CylinderIntersectionCurve(_UNIT, other, start, end-start, 1, parameterization="both_sine")
        station, ranges, options = fold_station_jet, fold_ranges, {"order": 2}
    else:
        curve = QuadricIntersectionCurve(_UNIT, other, start, end-start, 1, "both_sine")
        station, ranges, options = station_from_definition, fold_branch_enclosure, {"second_order": True}
    assert _first_level(station, curve, F(1, 2), **options) is None
    assert _first_level(ranges, curve, Box(F(1, 2), F(1, 2)+F(1, 10**22))) is None
    # Negative controls: the halves on either side still enclose.
    assert _first_level(station, curve, F(1, 4), **options) is not None
    assert _first_level(ranges, curve, Box(F(1, 4), F(1, 2))) is not None
    assert _first_level(ranges, curve, Box(F(1, 2)+F(1, 10**22), F(3, 4))) is not None


def test_cylinder_chart_whose_anchor_the_evaluator_rejects_refuses():
    from anygeometry.errors import GeometryError
    from anygeometry.r4_fold_station import fold_ranges, fold_station_jet

    curve = CylinderIntersectionCurve(_UNIT, _cylinder((-2, 0, 0), 0.6), 0.3, -0.3, 1, parameterization="left_square")
    with pytest.raises(GeometryError, match="not a discriminant transition"):
        curve.evaluate(0.5)
    assert _first_level(fold_station_jet, curve, F(1, 2)) is None
    assert _first_level(fold_ranges, curve, Box(F(1, 4), F(3, 4))) is None


def test_cylinder_free_end_snapped_by_the_evaluator_refuses():
    from anygeometry.exact_curves import _node_treatment
    from anygeometry.r4_fold_station import fold_ranges, fold_station_jet

    r = 0.8000000000000002
    start = math.asin(0.2-r)
    curve = CylinderIntersectionCurve(_UNIT, _cylinder((-2, 0.2, 0), r), start, math.pi/2-start, 1,
                                      parameterization="left_square")
    assert not _node_treatment(curve) and float(curve.evaluate(1.0)[2]) == 0.0
    assert _first_level(fold_station_jet, curve, F(1), order=2) is None
    assert _first_level(fold_ranges, curve, Box(F(7, 8), F(1))) is None
    # Away from the snapped end the anchored chart still encloses.
    assert _first_level(fold_station_jet, curve, F(1, 2), order=2) is not None


def test_zero_harmonics_do_not_exhaust_a_regular_quadric_station():
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import fold_branch_enclosure, station_from_definition

    curve = QuadricIntersectionCurve(_UNIT, _cylinder((-2, 0, 0), 0.99), -math.asin(0.99), 2.4, -1,
                                     parameterization="left_square")
    assert _first_level(station_from_definition, curve, F(9, 10)) is not None
    assert _first_level(fold_branch_enclosure, curve, Box(F(9, 10), F(901, 1000))) is not None


def test_quadric_jet_refuses_where_b_changes_sign():
    """Codex round 2: at b = 0 the published root switches between c/q and q/a (they need not meet)."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import station_from_definition

    other = Cylinder(origin=(1, 0, 0), axis=(0, 0.6, 0.8), radius=0.5, height=4.0, radial_direction=(1, 0, 0))
    curve = QuadricIntersectionCurve(_UNIT, other, -1.0471975511965859, 1.861684535460597, 1, "left_square")
    assert _first_level(station_from_definition, curve, F(3, 4)) is None
    assert _first_level(station_from_definition, curve, F(3, 4), second_order=True) is None


# --- class K: linear quadric charts ending on an exact double zero of the discriminant -----

def test_linear_chart_ending_on_an_exact_node_has_one_sided_jets():
    """pipe0's curve starts at theta = 0 where Delta = Delta' = 0 exactly (FAILS on 87f42b4)."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import linear_branch_enclosure, station_from_definition

    other = _cylinder((-2, 0, 0), 1.0)          # equal radii: Delta = 4 cos^2 theta, nodes at +-pi/2
    for start, sweep, t in ((math.pi/2+2e-16, 0.5, F(0)), (math.pi/2-0.5-1e-16, 0.5, F(1))):
        for branch in (-1, 1):
            curve = QuadricIntersectionCurve(_UNIT, other, start, sweep, branch, "linear")
            jet = _first_level(station_from_definition, curve, t, second_order=True)
            assert jet is not None
            reference = (curve.evaluate(float(t)), curve.derivative(float(t)))
            for boxes, values in zip(jet, reference):
                for box, value in zip(boxes, np.asarray(values, dtype=float)):
                    assert float(box.lo)-1e-12 <= value <= float(box.hi)+1e-12
            box = Box(F(0), F(1, 8)) if t == 0 else Box(F(7, 8), F(1))
            assert _first_level(linear_branch_enclosure, curve, box) is not None


def test_node_inside_a_linear_chart_or_a_simple_fold_refuses():
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import station_from_definition

    # Node exactly at theta = 0 (Delta = Delta' = 0, Delta'' > 0) for a y-axis cylinder of radius 1/2 at x = 1/2.
    other = Cylinder(origin=(0.5, -2, 0), axis=(0, 1, 0), radius=0.5, height=4.0, radial_direction=(1, 0, 0))
    end = QuadricIntersectionCurve(_UNIT, other, 0.0, 0.5, -1, "linear")
    assert _first_level(station_from_definition, end, F(0), second_order=True) is not None   # control
    # An interior station exactly on the node has no one-sided jet.
    inside = QuadricIntersectionCurve(_UNIT, other, -2.0**-60, 0.5, -1, "linear")
    assert _first_level(station_from_definition, inside, F(1, 2**59), second_order=True) is None
    # Delta(0) = 0 but Delta'(0) != 0: a simple fold on a linear chart has no finite tangent.
    fold = QuadricIntersectionCurve(_UNIT, _cylinder((-2, 0.5, 0), 0.5), 0.0, 0.5, 1, "linear")
    assert _first_level(station_from_definition, fold, F(0)) is None


def test_a_node_strictly_inside_the_chart_is_refused_for_jets():
    """fl(pi/2) < pi/2: a chart starting there crosses the node 6e-17 later and kinks inside."""
    from anygeometry.r4_quadric_station import _require_node_at_chart_end

    engine = Canonical(3)
    half_pi = engine.div(engine.pi(), 2)
    with pytest.raises(_BudgetExhausted):
        _require_node_at_chart_end(engine, half_pi, F(math.pi/2), F(1, 2))
    _require_node_at_chart_end(engine, half_pi, F(math.pi/2)+F(1, 10**15), F(1, 2))     # node before start
    _require_node_at_chart_end(engine, half_pi, F(math.pi/2)-F(1, 2), F(1, 2))          # node after the end
    _require_node_at_chart_end(engine, engine.box(0), F(0), F(-1, 2))                   # node on the start


def test_node_beyond_a_reversed_chart_end_takes_the_proved_side():
    """Codex round 3: the side at a chart end comes from where the chart lies, not from the sweep."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import station_from_definition

    other = Cylinder(origin=(0.5, -2, 0), axis=(0, 1, 0), radius=0.5, height=4.0, radial_direction=(1, 0, 0))
    curve = QuadricIntersectionCurve(_UNIT, other, 0.0, 0.5, 1, "linear").subcurve(2.0**-81, 2.0**-82)
    start, sweep = F(curve.start_angle), F(curve.sweep_angle)
    assert start > 0 and start+sweep > 0 and sweep < 0   # node at 0 lies beyond the end
    # Exact branch +1: z = sqrt(cos theta (1 - cos theta)), dz/dt = sweep z'(start) < 0.
    theta = _mp(start)
    exact = _mp(sweep)*mp.diff(lambda x: mp.sqrt(mp.cos(x)*(1-mp.cos(x))), theta)
    assert exact < 0
    for level in range(L_MAX+1):
        try:
            velocity = station_from_definition(Canonical(level), curve, F(0))[1][2]
        except _BudgetExhausted:
            continue
        assert _contains(velocity, exact, 0) and velocity.hi <= 0, (level, velocity)


def test_regular_route_refuses_a_chart_end_just_before_an_exact_node():
    """fl(pi/2) < pi/2: the exact chart start lies 6e-17 before the node of two equal orthogonal
    cylinders, so the exact derivative there (z' = -0.5 for branch +1) has the opposite sign to the
    curve beyond the node and to the evaluator's end limit (+0.5). The default route used to certify it."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import station_from_definition

    curve = QuadricIntersectionCurve(_UNIT, _cylinder((-2, 0, 0), 1.0), math.pi/2, 0.5, 1, "linear")
    assert float(curve.derivative(0.0)[2]) > 0
    for order in (False, True):
        assert _first_level(station_from_definition, curve, F(0), second_order=order) is None
    # Control: the same chart away from the node, and a chart starting beyond it, still certify.
    assert _first_level(station_from_definition, curve, F(1, 2), second_order=True) is not None
    beyond = QuadricIntersectionCurve(_UNIT, _cylinder((-2, 0, 0), 1.0), math.nextafter(math.pi/2, 4), 0.5, 1, "linear")
    jet = _first_level(station_from_definition, beyond, F(0), second_order=True)
    assert jet is not None and jet[1][2].lo > 0


# --- Owner decisions 12 and 13 (2026-12-09): mirror the evaluator's end branch; enclose its output.

def _general(matrix, linear, constant):
    from anygeometry.quadric_algebra import QuadricSupport

    return QuadricSupport("general", matrix=matrix, linear=linear, constant=constant)


_DIAGONAL = _cylinder((0, 0, 0), 1.0, axis=(1, 1, 0), radial=(0, 0, 1))


@pytest.mark.parametrize("start,sweep,end", ((3*math.pi/4, 0.5, 0), (3*math.pi/4+0.5, -0.5, 1)))
def test_linear_end_in_the_evaluator_node_window_refuses_an_unmatched_jet(start, sweep, end):
    """Codex r4 (a): the exact node at 3 pi/4 is not a multiple of pi/2 and lies just inside the
    chart. The evaluator switches to its node jet at the end (+0.5 forward), the exact derivative
    there is the pre-node side (-0.5). The end jet must refuse; the interior still certifies."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import station_from_definition

    curve = QuadricIntersectionCurve(_UNIT, _DIAGONAL, start, sweep, 1, "linear")
    assert curve._end_jet(end) is not None
    for order in (False, True):
        assert _first_level(station_from_definition, curve, F(end), second_order=order) is None
    assert _first_level(station_from_definition, curve, F(1, 2), second_order=True) is not None


def test_linear_end_in_the_node_window_on_the_wrong_side_of_a_found_node_refuses():
    """Codex r4 (b): the node pi/2 lies beyond the whole subchart, but the evaluator's node jet at
    t=0 takes the interior (towards-node) direction and returns +z' where the curve descends."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import station_from_definition

    parent = QuadricIntersectionCurve(_UNIT, _cylinder((-2, 0, 0), 1.0), math.pi/2-0.5, 0.5, 1, "linear")
    curve = parent.subcurve(1-2**-45, 1-2**-46)
    assert float(curve.derivative(0.0)[2]) > 0
    for order in (False, True):
        assert _first_level(station_from_definition, curve, F(0), second_order=order) is None
    # The other end has the node behind it, on the side the evaluator assumes: it certifies, and
    # with the evaluator's sign (z' < 0 there).
    jet = _first_level(station_from_definition, curve, F(1), second_order=True)
    assert jet is not None and jet[1][2].hi < 0 and float(curve.derivative(1.0)[2]) < 0


def test_fold_free_end_refuses_with_a_double_zero_of_delta_in_the_chart():
    """Codex r4 (c): z^2 + y^2 + y = 0 on the unit cylinder has a double zero of Delta at -pi/2,
    just inside the right_square chart from nextafter(-pi/2, -inf) to the fold at 0."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import station_from_definition

    start = math.nextafter(-math.pi/2, -math.inf)
    curve = QuadricIntersectionCurve(_UNIT, _general((0, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0.5, 0), 0.0),
                                     start, -start, 1, "right_square")
    for order in (False, True):
        assert _first_level(station_from_definition, curve, F(0), second_order=order) is None
    # Control: the same support on a chart without the double zero certifies its free end.
    clean = QuadricIntersectionCurve(_UNIT, _general((0, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0.5, 0), 0.0),
                                     -1.0, 1.0, 1, "right_square")
    assert _first_level(station_from_definition, clean, F(0), second_order=True) is not None


@pytest.mark.parametrize("branch", (1, -1))
def test_fold_anchor_certificate_encloses_the_published_binary64_point(branch):
    """Codex r4 B2: at the exact anchor 0 the exact branch +1 is z = -eps, but binary64 rounds c to
    0 and publishes z = 0. A certificate must enclose the published output or refuse."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import station_from_definition

    eps = 2.0**-30
    support = _general((2, 0, 0, 0, 0, 0, 0, 0, 1), (-1, -0.5, eps), eps*eps)
    curve = QuadricIntersectionCurve(_UNIT, support, 0.0, 0.25, branch, "left_square")
    published = curve.evaluate(0.0)
    for order in (False, True):
        jet = _first_level(station_from_definition, curve, F(0), second_order=order)
        if jet is not None:
            assert all(box.lo <= F(float(value)) <= box.hi for box, value in zip(jet[0], published)), jet[0]


@pytest.mark.parametrize("kind,start,sweep", (("left_square", 0.0, -1.75), ("right_square", -1.75, 1.75)))
def test_fold_free_end_refuses_a_double_zero_of_the_anchored_discriminant(kind, start, sweep):
    """Codex r5: z^2 + y^2 + y - 2^-44 = 0. Raw Delta has no double zero in the chart, but the
    published radical uses Delta - Delta(anchor), which has one at -pi/2 (the curve kinks there)."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import station_from_definition

    support = _general((0, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0.5, 0), -2.0**-44)
    curve = QuadricIntersectionCurve(_UNIT, support, start, sweep, -1, kind)
    free = 1 if kind == "left_square" else 0
    for order in (False, True):
        assert _first_level(station_from_definition, curve, F(free), second_order=order) is None


@pytest.mark.parametrize("end", (0, 1))
def test_linear_end_with_an_overflowing_float_discriminant_refuses_typed(end):
    """Codex r5: 2^512 (z^2 - 1) = 0 overflows the evaluator's float discriminant; the end check
    must give the typed refusal, not a plain GeometryError."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import station_from_definition

    big = 2.0**512
    curve = QuadricIntersectionCurve(_UNIT, _general((0, 0, 0, 0, 0, 0, 0, 0, big), (0, 0, 0), -big), 0.0, 0.25, -1, "linear")
    for order in (False, True):
        assert _first_level(station_from_definition, curve, F(end), second_order=order) is None


def test_angular_loop_closure_sees_the_published_gap_at_a_rounded_fold(ratio_everywhere):
    """Codex r5 HIGH: the B2 branches meet exactly at the fold (z = -eps), but the scalar
    evaluator publishes z = 0 for branch +1 and -eps for -1, a 9.3e-10 gap. Ranges now include
    the published endpoints, so a 1e-12 band refuses the closure; a 1e-9 band still closes."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_default_ordering import StoredChart

    eps = 2.0**-30
    support = _general((2, 0, 0, 0, 0, 0, 0, 0, 1), (-1, -0.5, eps), eps*eps)
    up = QuadricIntersectionCurve(_UNIT, support, 0.0, 0.25, 1, "left_square")
    down = QuadricIntersectionCurve(_UNIT, support, 0.25, -0.25, -1, "right_square")
    assert float(up.evaluate(0.0)[2]) - float(down.evaluate(1.0)[2]) == eps
    chart = Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4, 0, 1)
    loop = tuple(ArrangementPath(c) for c in (up, LinePath(tuple(up.evaluate(1.0)), tuple(down.evaluate(0.0))), down))
    with pytest.raises(Exception, match="angular_loop_closure"):
        AngularLoop.bind(StoredChart.bind(1, chart), loop).classify((.125, .5), 1e-12)
    assert AngularLoop.bind(StoredChart.bind(1, chart), loop).classify((.125, .5), 1e-9) == "Interior"


def test_angular_loop_closes_at_a_rounded_fold_that_both_branches_publish():
    """The pair above as it is evaluated now: both branches publish the fold at z = -eps, there is no gap."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_default_ordering import StoredChart

    eps = 2.0**-30
    support = _general((2, 0, 0, 0, 0, 0, 0, 0, 1), (-1, -0.5, eps), eps*eps)
    up = QuadricIntersectionCurve(_UNIT, support, 0.0, 0.25, 1, "left_square")
    down = QuadricIntersectionCurve(_UNIT, support, 0.25, -0.25, -1, "right_square")
    assert float(up.evaluate(0.0)[2]) == float(down.evaluate(1.0)[2]) == -eps
    chart = Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4, 0, 1)
    loop = tuple(ArrangementPath(c) for c in (up, LinePath(tuple(up.evaluate(1.0)), tuple(down.evaluate(0.0))), down))
    assert AngularLoop.bind(StoredChart.bind(1, chart), loop).classify((.125, .5), 1e-12) == "Interior"


def test_station_certificate_covers_the_scalar_output_and_batch_use_needs_bit_identity():
    """Codex r5 HIGH: a transformed curve evaluated in a 64-row batch may round differently from
    the scalar call. Certificates cover the scalar output (owner decision 2026-12-09); a batch
    value is admitted at a station only when it is the scalar value bit for bit."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import require_scalar_identity, station_from_definition

    support = _general((1, 0, 0, 0, 1, 0, 0, 0, 1), (-.5, 0, 0), -1.0)     # z^2 = cos(theta) on the cylinder
    matrix = ((5, 7, 11, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    curve = QuadricIntersectionCurve(_UNIT, support, 0.0, .5, 1, "linear").transformed(matrix)
    t = .375
    point, tangent, acceleration = station_from_definition(Canonical(4), curve, F(t), second_order=True)
    for boxes, published in ((point, curve.evaluate(t)), (tangent, curve.derivative(t)),
                             (acceleration, curve.second_derivative(t))):
        assert all(box.lo <= F(float(value)) <= box.hi for box, value in zip(boxes, published))
    require_scalar_identity(curve, t, curve.evaluate(t))
    batch = curve.evaluate(np.full(64, t))[0]
    if batch.tobytes() == np.asarray(curve.evaluate(t)).tobytes():
        require_scalar_identity(curve, t, batch)         # this platform's batch kernel agrees
    else:
        with pytest.raises(_BudgetExhausted):
            require_scalar_identity(curve, t, batch)
    with pytest.raises(_BudgetExhausted):
        require_scalar_identity(curve, t, np.nextafter(curve.evaluate(t), np.inf))


def test_a_fold_with_overflowing_coefficients_is_refused_by_budget():
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import fold_branch_enclosure, station_from_definition

    support = _general((0, 0, 0, 0, 0, 0, 0, 0, 1), (0, 2.0**1022, 1), 1.0)
    curve = QuadricIntersectionCurve(_cylinder((0, 0, 0), 2.0, axis=(0, 0, 1), radial=(1, 0, 0)), support, math.pi, .25, 1,
                                     "left_square")
    assert _first_level(station_from_definition, curve, F(0)) is None
    assert _first_level(fold_branch_enclosure, curve, Box(F(0), F(0))) is None


def test_the_station_refuses_only_where_the_evaluator_can_take_either_form():
    """2**-10 rad from a fold on the base curve the evaluator goes back to c/q; the exact angle is a few ulp off its own."""
    from anygeometry.quadric_curves import BASE_SPAN, QuadricIntersectionCurve
    from anygeometry.r4_quadric_station import _small_root_forms, fold_branch_enclosure, station_from_definition

    curve = QuadricIntersectionCurve(_UNIT, _cylinder((-2, 0, 0), 0.6), 0.0, _FOLD, 1, "right_square")
    edge = 1-math.sqrt(BASE_SPAN/_FOLD)
    span = F(BASE_SPAN)
    for delta, forms in ((-span/2, (True, False)), (-span, (True, True)), (-2*span, (False, True))):
        assert _small_root_forms(curve, -1, Box(delta, delta)) == forms
    for t in (edge-1e-9, edge+1e-9):
        point = _first_level(station_from_definition, curve, F(t))[0]
        assert all(box.lo-F(1, 2**48) <= F(float(v)) <= box.hi+F(1, 2**48) for box, v in zip(point, curve.evaluate(t)))
    ranges = _first_level(fold_branch_enclosure, curve, Box(F(edge-1e-6), F(edge+1e-6)))
    for t in (edge-1e-6, edge, edge+1e-9, edge+1e-6):
        assert all(box.lo <= F(float(v)) <= box.hi for box, v in zip(ranges, curve.evaluate(t)))
