"""Differential regressions of the zero-band angular shortcut of ``AngularLoop._clear`` (native cylinders).

``_reference_clear`` is the body of ``_clear`` before the shortcut. Every case runs both on fresh engines and compares
the answer (or the exception), the operations charged and the engine's ``pi`` state; the shortcut cases must also skip
the formula (``_radii`` is not reached) and the limit cases must reach it.
"""
from __future__ import annotations

from fractions import Fraction as F
from math import tau
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import r4_angular_loop as M
from anygeometry.exact_predicates import Box, Canonical, _MAX_OPERATIONS, exact
from anygeometry.exact_predicates import _BudgetExhausted
from anygeometry.surfaces import Cone, Cylinder

AngularLoop = M.AngularLoop
interval = M.interval
_RADII = M._radii


def _reference_clear(self, engine, uv, enclosure, tolerance, radial_error=0, *, radii=None):
    tolerance_squared = (tolerance+radial_error)**2
    if not any(a.hi < b.lo or b.hi < a.lo for a, b in zip(uv, enclosure, strict=True)):
        return False
    chart = self.chart
    pi = None
    below, above = uv[1], enclosure[1]
    gap = (above.lo-below.hi if below.hi < above.lo
           else below.lo-above.hi if above.hi < below.lo else None)
    height = None if gap is None else chart.height
    if (gap is not None and type(chart.support) is Cylinder and type(gap) in (F, int)
            and type(height) is F and type(self.metric_error) is F
            and (radii is None or radii.lo >= 0) and exact(chart.support.radius) >= 0):
        pi = engine.pi()
        if (1-self.metric_error)*(gap*height)**2 > tolerance_squared:
            return True
    if abs(chart.sweep) >= exact(tau) and not (uv[1].hi < enclosure[1].lo or enclosure[1].hi < uv[1].lo):
        period = M._period(engine, chart)
        step = M._midpoint(period)
        ends = sorted(((enclosure[0].lo-uv[0].hi)/step, (enclosure[0].hi-uv[0].lo)/step))
        for copy in range(int(ends[0]//1)-1, int(-(-ends[1]//1))+2):
            shifted = interval._add(uv[0], interval._scale(period, copy))
            if copy and not (shifted.hi < enclosure[0].lo or enclosure[0].hi < shifted.lo):
                return False
    r0, r1 = _RADII(chart.support)
    first_radius = interval._add(engine.box(r0), interval._scale(uv[1], r1-r0))
    second_radius = interval._add(engine.box(r0), interval._scale(enclosure[1], r1-r0))
    axial = interval._scale(interval._sub(uv[1], enclosure[1]), chart.height)
    if radii is not None:
        if second_radius.lo < 0:
            if first_radius.lo < 0 <= first_radius.hi:
                near, far = 0, max(-first_radius.lo, first_radius.hi)
            else:
                near, far = min(abs(first_radius.lo), abs(first_radius.hi)), max(abs(first_radius.lo),
                                                                                  abs(first_radius.hi))
            radial = max(0, near-radii.hi, radii.lo-far)
            distance = interval._square(axial).lo+radial*radial
            return (1-self.metric_error)*distance > tolerance_squared
        second_radius = radii
    if second_radius.lo < 0:
        return False
    angle = interval._scale(interval._sub(uv[0], enclosure[0]), chart.sweep)
    if first_radius.lo < 0 <= first_radius.hi:
        radial = max(0, second_radius.lo-max(-first_radius.lo, first_radius.hi))
        distance = interval._square(axial).lo+radial*radial
        return (1-self.metric_error)*distance > tolerance_squared
    if first_radius.hi < 0:
        first_radius = Box(-first_radius.hi, -first_radius.lo)
        angle = interval._add(angle, engine.pi())
    radial = interval._sub(first_radius, second_radius)
    pi = engine.pi() if pi is None else pi
    turns = round(M._midpoint(angle)/(2*M._midpoint(pi)))
    if turns:
        angle = interval._sub(angle, interval._scale(Box(2*pi.lo, 2*pi.hi), turns))
    unwrapped = interval._square(angle)
    if unwrapped.lo > 0:
        near = min(abs(angle.lo), abs(angle.hi))
        far = max(abs(angle.lo), abs(angle.hi))
        wrapped = min(near, max(0, 2*pi.lo-far))
        half = wrapped/2
        sine = max(wrapped/pi.hi, half-half**3/6)
        angular = 4*first_radius.lo*second_radius.lo*sine**2
    else:
        angular = 0
    distance = interval._square(axial).lo+interval._square(radial).lo+angular
    return (1-self.metric_error)*distance > tolerance_squared


def _support(radius=1.0):
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 1.0)
    object.__setattr__(support, "radius", radius)    # the constructor coerces and validates; a mutated shape does not
    return support


def _loop(radius=1.0, sweep=F(1), height=F(2), error=F(1, 100), support=None):
    chart = SimpleNamespace(support=_support(radius) if support is None else support, sweep=sweep, height=height)
    return SimpleNamespace(chart=chart, metric_error=error)


def _box(lo, hi):
    return Box(F(lo), F(hi))


# Axial boxes overlap and the angular boxes are disjoint: the angle is (-3/10, -1/10) times the sweep.
_UV = (_box(0, F(1, 10)), _box(0, F(1, 2)))
_ENC = (_box(F(1, 5), F(3, 10)), _box(F(1, 4), F(3, 4)))
_SWAPPED = (_ENC[0], _UV[1]), (_UV[0], _ENC[1])


def _outcome(function, loop, uv, enclosure, tolerance, radial_error, radii, level, budget, premade, engine_type):
    engine = engine_type(level)
    if premade:
        engine.pi()
    if budget is not None:
        engine.operations = _MAX_OPERATIONS - budget
    try:
        result = function(loop, engine, uv, enclosure, tolerance, radial_error, radii=radii)
        result = (type(result), result)
    except Exception as error:  # noqa: BLE001 - the exception type and text are part of the compared outcome
        result = (type(error), str(error))
    return result, engine.operations, engine._pi


def _compare(monkeypatch, loop, uv=_UV, enclosure=_ENC, tolerance=0, radial_error=0, *, radii=None, level=0,
             budget=None, premade=False, engine_type=Canonical):
    """The shortcut's outcome, asserted equal to the reference's; the number of formula entries it made."""
    reached = []

    def spy(support):
        reached.append(support)
        return _RADII(support)

    monkeypatch.setattr(M, "_radii", spy)
    arguments = (loop, uv, enclosure, tolerance, radial_error, radii, level, budget, premade, engine_type)
    new = _outcome(AngularLoop._clear, *arguments)
    old = _outcome(_reference_clear, *arguments)
    assert new == old
    return new, len(reached)


def _pi_cost():
    engine = Canonical(0)
    engine.pi()
    return engine.operations


SHORT = "short"       # decided by the shortcut: the formula is not reached
FORMULA = "formula"   # runs the formula unchanged
EARLY = "early"       # answered before the shortcut (overlap, copy test, axial shortcut)
ANY = None            # compared only

_RADIUS_CASES = [
    pytest.param(dict(loop=dict(radius=F(1, 3))), SHORT, id="exact-fraction-radius"),
    pytest.param(dict(loop=dict(radius=0.0)), FORMULA, id="zero-radius"),
    pytest.param(dict(loop=dict(radius=-1.0)), FORMULA, id="negative-radius"),
    pytest.param(dict(loop=dict(radius=True)), ANY, id="bool-radius"),
    pytest.param(dict(loop=dict(radius=float("nan"))), ANY, id="nan-radius"),
    pytest.param(dict(loop=dict(radius="1")), ANY, id="string-radius"),
]

_CASES = [
    pytest.param({}, SHORT, id="negative-angle"),
    pytest.param(dict(uv=_SWAPPED[0], enclosure=_SWAPPED[1]), SHORT, id="positive-angle"),
    pytest.param(dict(loop=dict(sweep=F(-1))), SHORT, id="negative-sweep-positive-angle"),
    pytest.param(dict(loop=dict(sweep=F(-1)), uv=_SWAPPED[0], enclosure=_SWAPPED[1]), SHORT,
                 id="negative-sweep-negative-angle"),
    pytest.param(dict(loop=dict(sweep=F(3)), enclosure=(_box(F(1, 2), F(3, 5)), _ENC[1])), SHORT, id="wide-sweep"),
    pytest.param(dict(loop=dict(sweep=F(1, 1000))), SHORT, id="tiny-sweep"),
    pytest.param(dict(tolerance=F(1, 10), radial_error=F(-1, 10)), SHORT, id="fraction-band-cancelling"),
    pytest.param(dict(tolerance=F(0)), SHORT, id="fraction-zero-band"),
    pytest.param(dict(loop=dict(error=F(0))), SHORT, id="zero-metric-error"),
    pytest.param(dict(loop=dict(error=F(99, 100))), SHORT, id="near-one-metric-error"),
    pytest.param(dict(loop=dict(height=F(0)), uv=(_UV[0], _box(0, 1)), enclosure=(_ENC[0], _box(2, 3))), SHORT,
                 id="axial-gap-zero-height-pi-made-before"),
    pytest.param(dict(loop=dict(sweep=F(tau)), uv=(_UV[0], _box(0, F(1, 2))),
                      enclosure=(_ENC[0], _box(F(1, 4), F(3, 4)))), SHORT, id="full-turn-no-copy-in-the-box"),
    pytest.param(dict(loop=dict(sweep=F(tau)), enclosure=(_box(F(21, 20), F(11, 10)), _ENC[1])), EARLY,
                 id="full-turn-copy-in-the-box"),
    pytest.param(dict(uv=(_UV[0], _box(0, 1)), enclosure=(_ENC[0], _box(2, 3))), EARLY, id="axial-gap-shortcut"),
    pytest.param(dict(enclosure=(_UV[0], _ENC[1])), EARLY, id="boxes-overlap"),
    pytest.param(dict(tolerance=F(1, 10)), FORMULA, id="positive-band"),
    pytest.param(dict(tolerance=1), FORMULA, id="integer-band"),
    pytest.param(dict(radial_error=F(1, 10)), FORMULA, id="radial-error-band"),
    pytest.param(dict(tolerance=0.0), FORMULA, id="float-zero-band"),
    pytest.param(dict(loop=dict(error=F(1))), FORMULA, id="metric-error-one"),
    pytest.param(dict(loop=dict(error=F(2))), FORMULA, id="metric-error-above-one"),
    pytest.param(dict(loop=dict(error=0.01)), FORMULA, id="float-metric-error"),
    pytest.param(dict(loop=dict(error=0)), FORMULA, id="int-metric-error"),
    pytest.param(dict(loop=dict(sweep=F(0))), FORMULA, id="zero-sweep"),
    pytest.param(dict(loop=dict(sweep=1.0)), FORMULA, id="float-sweep"),
    pytest.param(dict(loop=dict(sweep=1)), FORMULA, id="int-sweep"),
    pytest.param(dict(loop=dict(height=2.0)), FORMULA, id="float-height"),
    pytest.param(dict(loop=dict(height=2)), FORMULA, id="int-height"),
    pytest.param(dict(enclosure=(Box(0.2, 0.3), _ENC[1])), FORMULA, id="float-bounds"),
    pytest.param(dict(enclosure=(Box(1, 2), _ENC[1])), FORMULA, id="int-bounds"),
    pytest.param(dict(uv=list(_UV)), FORMULA, id="list-boxes"),
    pytest.param(dict(radii=_box(1, 1)), FORMULA, id="radii-given"),
    pytest.param(dict(radii=_box(-1, 1)), FORMULA, id="radii-below-zero"),
    pytest.param(dict(loop=dict(support=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 2.0, 1.0))), FORMULA,
                 id="cone-support"),
    pytest.param(dict(loop=dict(sweep=F(4)), uv=(_box(F(9, 10), 1), _UV[1]), enclosure=(_box(0, 0), _ENC[1])),
                 FORMULA, id="angle-beyond-pi-wraps"),
    pytest.param(dict(loop=dict(sweep=F(4)), uv=(_box(0, F(1, 2)), _UV[1]), enclosure=(_box(F(9, 10), F(9, 10)),
                                                                                         _ENC[1])),
                 FORMULA, id="angle-negative-beyond-minus-pi"),
    pytest.param(dict(loop=dict(sweep=F(4)), uv=(_box(0, F(1, 2)), _UV[1]), enclosure=(_box(F(3, 4), F(3, 4)),
                                                                                         _ENC[1])),
                 SHORT, id="angle-negative-just-inside-minus-pi"),
    *_RADIUS_CASES,
]


@pytest.mark.parametrize("level", [0, 1])
@pytest.mark.parametrize(("case", "expected"), _CASES)
def test_shortcut_equals_original(monkeypatch, case, expected, level):
    case = dict(case)
    loop = _loop(**case.pop("loop", {}))
    outcome, reached = _compare(monkeypatch, loop, level=level, **case)
    if expected == SHORT:
        assert outcome[0] == (bool, True) and reached == 0
    elif expected == FORMULA:
        assert reached == 1
    elif expected == EARLY:
        assert reached == 0


def test_nonnative_engine_runs_the_formula(monkeypatch):
    class Counting(Canonical):
        pass

    outcome, reached = _compare(monkeypatch, _loop(), engine_type=Counting)
    assert outcome[0] == (bool, True) and reached == 1


def test_shortcut_charges_pi_once(monkeypatch):
    cost = _pi_cost()
    (result, operations, state), reached = _compare(monkeypatch, _loop())
    assert (result, operations, reached) == ((bool, True), cost, 0) and state is not None


def test_pi_budget_refusals_match_at_every_boundary(monkeypatch):
    cost = _pi_cost()
    for case in (_loop(), _loop(error=F(1)), _loop(sweep=F(-1))):
        for budget in (0, 1, cost-1, cost, cost+1):
            outcome, _ = _compare(monkeypatch, case, budget=budget)
            assert (outcome[0][0] is bool) == (budget >= cost)
            outcome, _ = _compare(monkeypatch, case, tolerance=F(1, 10), budget=budget)
            assert (outcome[0][0] is bool) == (budget >= cost)


def test_pi_already_made_charges_nothing(monkeypatch):
    for budget in (0, 1):
        (result, _operations, state), reached = _compare(monkeypatch, _loop(), budget=budget, premade=True)
        assert result == (bool, True) and reached == 0 and state is not None


def test_budget_refusal_after_the_axial_shortcut_made_pi(monkeypatch):
    # The axial shortcut calls ``pi`` first; the new shortcut must reuse it and not charge or refuse again.
    cost = _pi_cost()
    case = dict(uv=(_UV[0], _box(0, 1)), enclosure=(_ENC[0], _box(2, 3)))
    for budget in (0, cost-1, cost):
        _compare(monkeypatch, _loop(height=F(0)), budget=budget, **case)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_open_range_limits_at_pi(monkeypatch, level):
    pi = Canonical(level).pi()
    epsilon = F(1, 1 << 200)
    point = (_box(0, 0), _UV[1])

    def at(angle, sweep=F(1)):
        # the angle is uv - enclosure, so a point enclosure at ``-angle`` gives it
        enclosure = (_box(-angle, -angle), _ENC[1])
        return _compare(monkeypatch, _loop(sweep=sweep), uv=point, enclosure=enclosure, level=level)

    for sign, sweep in ((1, F(1)), (-1, F(1)), (1, F(-1)), (-1, F(-1))):
        inside, reached = at(sign*(pi.lo-epsilon), sweep)
        assert inside[0] == (bool, True) and reached == 0
        for angle in (pi.lo, pi.lo+epsilon, pi.hi, 2*pi.lo, 3*pi.lo):
            _, reached = at(sign*angle, sweep)
            assert reached == 1
    # Angle boxes (width > 0) that straddle either cut, hug zero, or wrap across several turns.
    for low, high in ((pi.lo-epsilon, pi.lo+epsilon), (-pi.lo-epsilon, -pi.lo+epsilon), (epsilon, 2*epsilon),
                      (-2*epsilon, -epsilon), (pi.lo, 2*pi.hi), (5*pi.lo, 5*pi.lo+F(1, 10))):
        _compare(monkeypatch, _loop(), uv=(_box(low, high), _UV[1]), enclosure=(_box(0, 0), _ENC[1]), level=level)


# --------------------------------------------------------------------------- engines the shortcut must not bypass
#
# The formula forms ``engine.box`` before ``engine.pi``. A native ``Canonical`` that carries an instance-level ``box``
# or ``pi`` hook, or a band or rational that is not plain, must keep the formula's refusals, calls and state.


def _fail(*_arguments):
    raise _BudgetExhausted()


def _hooked(premake, **hooks):
    """A factory of native engines: ``pi`` made first when ``premake`` (a hook of ``box`` could not form it), then the
    instance-level ``hooks`` installed."""
    def make(level):
        engine = Canonical(level)
        if premake:
            engine.pi()
        for name, hook in hooks.items():
            setattr(engine, name, hook)
        return engine
    return make


def _recording(premake, names, log):
    """As ``_hooked``, with hooks of ``names`` that delegate to the engine's own methods and record their calls in a
    list appended to ``log`` (one list per engine made)."""
    def make(level):
        engine = Canonical(level)
        if premake:
            engine.pi()
        calls = []
        log.append(calls)
        for name in names:
            def hook(*arguments, _name=name, _original=getattr(engine, name)):
                calls.append((_name, arguments))
                return _original(*arguments)
            setattr(engine, name, hook)
        return engine
    return make


_HOOK_SHAPES = [
    pytest.param({}, id="negative-angle"),
    pytest.param(dict(uv=_SWAPPED[0], enclosure=_SWAPPED[1]), id="positive-angle"),
    pytest.param(dict(loop=dict(sweep=F(-1))), id="negative-sweep"),
]


@pytest.mark.parametrize("budget", [None, 0])
@pytest.mark.parametrize("level", [0, 1])
@pytest.mark.parametrize("premake", [True, False])
@pytest.mark.parametrize("case", _HOOK_SHAPES)
def test_instance_box_refusal_matches_the_formula(monkeypatch, case, premake, level, budget):
    case = dict(case)
    loop = _loop(**case.pop("loop", {}))
    outcome, reached = _compare(monkeypatch, loop, level=level, budget=budget,
                                engine_type=_hooked(premake, box=_fail), **case)
    # The formula refuses at ``engine.box``, before it makes ``pi``: the shortcut must not answer True first.
    assert outcome[0][0] is _BudgetExhausted and reached == 1
    assert (outcome[2] is not None) == premake


@pytest.mark.parametrize("premake", [True, False])
@pytest.mark.parametrize("case", _HOOK_SHAPES)
def test_instance_pi_refusal_matches_the_formula(monkeypatch, case, premake):
    case = dict(case)
    loop = _loop(**case.pop("loop", {}))
    outcome, reached = _compare(monkeypatch, loop, engine_type=_hooked(premake, pi=_fail), **case)
    assert outcome[0][0] is _BudgetExhausted and reached == 1


@pytest.mark.parametrize("premake", [True, False])
@pytest.mark.parametrize("names", [("box",), ("pi",), ("box", "pi")])
def test_instance_hooks_see_the_formula_calls(monkeypatch, names, premake):
    log = []
    outcome, reached = _compare(monkeypatch, _loop(), engine_type=_recording(premake, names, log))
    new, old = log                  # the shortcut's engine is made first, the reference's second
    assert new == old and outcome[0] == (bool, True) and reached == 1
    if premake and names == ("box",):
        assert [name for name, _ in new] == ["box", "box"]      # the formula's two radius boxes, before ``pi``


def test_other_instance_state_keeps_the_shortcut(monkeypatch):
    def make(level):
        engine = Canonical(level)
        engine.note = "not a hook of the formula"
        return engine

    outcome, reached = _compare(monkeypatch, _loop(), engine_type=make)
    assert outcome[0] == (bool, True) and reached == 0


class _Band:
    """A malformed band: it stands for its own sum and square, orders as the largest value, and logs every call."""

    def __init__(self):
        self.log = []

    def __add__(self, other):
        return self

    def __pow__(self, power, modulo=None):
        return self

    def __eq__(self, other):
        self.log.append("eq")
        return True

    __hash__ = None

    def __lt__(self, other):
        self.log.append("order")
        return True

    __gt__ = __le__ = __ge__ = __lt__


def test_malformed_band_is_not_compared_for_equality(monkeypatch):
    band = _Band()
    outcome, reached = _compare(monkeypatch, _loop(), tolerance=band)
    assert "eq" not in band.log and "order" in band.log
    assert outcome[0] == (bool, True) and reached == 1


def _numpy_fraction(numerator, denominator):
    """A ``Fraction`` (exactly that type) whose numerator and denominator are numpy integers."""
    value = object.__new__(F)
    value._numerator, value._denominator = np.int64(numerator), np.int64(denominator)
    return value


_NUMPY_CASES = [
    pytest.param(dict(loop=dict(sweep=_numpy_fraction(1, 1))), id="sweep"),
    pytest.param(dict(loop=dict(height=_numpy_fraction(2, 1))), id="height"),
    pytest.param(dict(loop=dict(error=_numpy_fraction(1, 100))), id="metric-error"),
    pytest.param(dict(uv=(Box(_numpy_fraction(0, 1), F(1, 10)), _UV[1])), id="angular-low"),
    pytest.param(dict(enclosure=(Box(F(1, 5), _numpy_fraction(3, 10)), _ENC[1])), id="angular-high"),
    pytest.param(dict(enclosure=(_ENC[0], Box(_numpy_fraction(1, 4), F(3, 4)))), id="axial-low"),
]


@pytest.mark.parametrize("case", _NUMPY_CASES)
def test_numpy_valued_rationals_run_the_formula(monkeypatch, case):
    case = dict(case)
    loop = _loop(**case.pop("loop", {}))
    with np.errstate(all="ignore"):
        _, reached = _compare(monkeypatch, loop, **case)
    assert reached == 1


def test_numpy_valued_overflow_matches_the_formula(monkeypatch):
    # The value is 1, but its products overflow int64: only the formula's own arithmetic may decide this call.
    with np.errstate(all="ignore"):
        _compare(monkeypatch, _loop(sweep=_numpy_fraction(1 << 62, 1 << 62)))
