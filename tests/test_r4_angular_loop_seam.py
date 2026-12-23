"""R4 item 2: a native station in the seam sliver of a full-turn cylinder chart.

A full-turn chart stores sweep = binary64 2 pi, which is 2.4e-16 short of 2 pi. A fold or
linear branch ending on the seam can have its exact end angle in that sliver (the twelve
ordinary-pair tests of test_s1_code_round1 / test_s1_restructure did: 1.39e-16 past the
chart end). Only the exact full-turn identity admits the sliver; everything else refuses.
"""

import math
from fractions import Fraction as F
from types import SimpleNamespace

import mpmath as mp
import pytest

from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted, exact

with mp.workdps(50):
    _TWO_PI = F(mp.nstr(2*mp.pi, 45))   # within 1e-44 of 2 pi
_START = exact(-0.1308996938995747)
_EPS = F(1, 10**17)


def _chart(sweep):
    return SimpleNamespace(support=SimpleNamespace(sweep_angle=sweep), sweep=exact(sweep))


def _lift(chart, theta):
    from anygeometry.r4_angular_loop import _gap_lift

    return _gap_lift(Canonical(2), chart, _START, theta)


def test_full_turn_sliver_station_reads_on_the_nearer_seam_copy():
    for sweep in (math.tau, -math.tau):
        chart = _chart(sweep)
        low, high = sorted((_START, _START+exact(sweep)))
        # Just past the stored end/high edge: stays on that copy.
        value = _lift(chart, Box(high+_EPS, high+_EPS))
        assert high < value.lo and value.hi < high+2*_EPS
        # Just before the next turn's low edge: read one turn down, just below low.
        near = low+_TWO_PI-_EPS
        value = _lift(chart, Box(near, near))
        assert low-2*_EPS < value.lo and value.hi < low


def test_sliver_station_equally_near_both_edges_refuses():
    chart = _chart(math.tau)
    high = _START+exact(math.tau)
    middle = (high+_START+_TWO_PI)/2
    with pytest.raises(_BudgetExhausted):
        _lift(chart, Box(middle-_EPS/1000, middle+_EPS/1000))


def test_station_not_proved_inside_the_sliver_refuses():
    chart = _chart(math.tau)
    high = _START+exact(math.tau)
    with pytest.raises(_BudgetExhausted):
        _lift(chart, Box(high-_EPS, high+_EPS))          # straddles the chart end
    with pytest.raises(_BudgetExhausted):
        _lift(chart, Box(high+F(1, 10), high+F(1, 10)))   # inside the chart one turn on, not the sliver


@pytest.mark.parametrize("sweep", (4.5, -4.5, math.tau-2**-40, math.nextafter(math.tau, 0)))
def test_a_chart_that_is_not_exactly_a_full_turn_refuses_its_gap(sweep):
    """A major chart's gap is outside the face: an axis crossing there must stay a refusal."""
    chart = _chart(sweep)
    low, high = sorted((_START, _START+exact(sweep)))
    with pytest.raises(_BudgetExhausted):
        _lift(chart, Box(high+_EPS, high+_EPS))


@pytest.mark.parametrize("direction", (1, -1))
def test_native_cylinder_station_inside_an_adjacent_full_turn(direction):
    from anygeometry import Cylinder
    from anygeometry.exact_curves import CylinderIntersectionCurve
    from anygeometry.r4_angular_loop import _Span
    from anygeometry.r4_default_ordering import StoredChart

    first = Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 3., 0., direction*math.tau)
    second = Cylinder((0, 0, .5), (1, 0, 0), (0, 1, 0), 2., 2.)
    angle = direction*math.nextafter(math.tau, math.inf)
    curve = CylinderIntersectionCurve(first, second, angle, direction*.1, 1)
    span = _Span.bind(StoredChart.bind(1, first), curve)
    engine = Canonical(1)
    with pytest.raises(_BudgetExhausted):
        span.cylinder_uv(engine, engine.box(0))
    (u, _), _ = span.cylinder_uv(engine, engine.box(0), turn_lift=True)
    expected = (abs(exact(angle))-_TWO_PI)/exact(math.tau)
    assert 0 < u.lo <= expected+F(1, 10**44) and expected-F(1, 10**44) <= u.hi < F(1, 10**15)


def _station(direction, low, high):
    """``u`` of the native full-turn chart over the station box ``direction*[low, high]`` (turn lift on).

    The curve runs from ``low`` over 2**-9 rad; ``high`` is reached at an exact rational parameter."""
    from anygeometry import Cylinder
    from anygeometry.exact_curves import CylinderIntersectionCurve
    from anygeometry.r4_angular_loop import _Span
    from anygeometry.r4_default_ordering import StoredChart

    first = Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 3., 0., direction*math.tau)
    second = Cylinder((0, 0, .5), (1, 0, 0), (0, 1, 0), 2., 2.)
    base = float(low)
    curve = CylinderIntersectionCurve(first, second, direction*base, direction*2.**-9, 1)
    span = _Span.bind(StoredChart.bind(1, first), curve)
    engine = Canonical(2)
    t = Box((low-exact(base))*2**9, (high-exact(base))*2**9)
    return span.cylinder_uv(engine, t, turn_lift=True)[0][0]


_TAU = exact(math.tau)


@pytest.mark.parametrize("direction", (1, -1))
@pytest.mark.parametrize("low, high", (
    (_TAU-F(1, 1000), _TAU+F(1, 1000)),     # straddles the stored far end
    (-F(1, 1000), F(1, 1000)),              # straddles the stored start
    # One turn on, the box fits within half a turn of the chart centre but crosses the stored start:
    (_TAU+F(2, 10**16), _TAU+F(1, 1000)),
    # One turn back, likewise across the stored far end:
    (-F(1, 1000), -F(2, 10**16)),
))
def test_a_full_turn_station_box_not_wholly_inside_one_copy_refuses(direction, low, high):
    with pytest.raises(_BudgetExhausted):
        _station(direction, low, high)


@pytest.mark.parametrize("direction", (1, -1))
def test_full_turn_lift_keeps_the_sliver_on_its_seam_copy_and_reads_later_turns(direction):
    sliver = _station(direction, _TAU+F(1, 10**17), _TAU+F(1, 10**17))
    assert 1 < sliver.lo and sliver.hi < 1+F(1, 10**15)      # as _gap_lift read it before
    station = F(1, 2)+3*_TAU
    u = _station(direction, station, station)
    expected = (station-3*_TWO_PI)/_TAU
    assert abs(u.lo-expected) < F(1, 10**40) and abs(u.hi-expected) < F(1, 10**40)
