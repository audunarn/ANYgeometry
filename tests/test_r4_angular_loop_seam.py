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

mp.mp.dps = 50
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
