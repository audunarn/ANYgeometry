"""``_plane_band_proved``: a ruled branch within the band of a plane, proved once over its whole chart.

The oracle is the exact value of the plane's equation at sampled rulings, with a 200-bit rational bracket of the root.
A proof may be refused where the band holds (the walk then decides), never given where a point is outside."""
from __future__ import annotations

import random
from fractions import Fraction as F
from math import isqrt
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import r4_legacy_member_support as walk
from anygeometry.arrangement_geometry import plane_roots
from anygeometry.branch_curves import BezierQuadricCurve
from anygeometry.plane_ruled import PlaneRuledSupport
from anygeometry.quadric_algebra import QuadricSupport

ZERO = (F(0),)*3
UNIT = tuple(tuple(F(int(i == j)) for j in range(3)) for i in range(3))


def _data(second_form, power=((0, 0, 0), (0, 1, 0)), direction=(1, 0, 0), start=F(-1, 2), sweep=F(1), branch=1):
    data = object.__new__(walk._Branch)
    data.curve = SimpleNamespace(parameterization="linear")
    data.angular, data.origin, data.transform = False, ZERO, None
    data.power = [tuple(map(F, vector)) for vector in power]
    data.direction = tuple(map(F, direction))
    data.start, data.sweep, data.branch, data.second_form = F(start), F(sweep), branch, second_form
    data.linear2 = walk._pzero(data.abc_polynomials(second_form)[0])
    return data


def _sphere(center=ZERO, radius_squared=F(1)):
    return UNIT, tuple(-c for c in center), sum(c*c for c in center)-radius_squared


def _plane(normal, offset):
    return (ZERO,)*3, tuple(F(n)/2 for n in normal), -F(offset)


def _proved(data, form, limit):
    a, b, c = data.abc_polynomials(form)
    assert walk._pzero(a) and len(b) == 1
    return walk._plane_band_proved(data, b[0], c, F(limit))


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _values(data, form, count=33):
    """Brackets of the plane's equation at sampled rulings of the chart, or None where a ruling is not real."""
    found = []
    m, l, constant = data.second_form
    for k in range(count):
        u = data.start+data.sweep*F(k, count-1)
        p, d = [sum(v[i]*u**n for n, v in enumerate(data.power)) for i in range(3)], data.direction
        md = [_dot(row, d) for row in m]
        a, half, c = _dot(md, d), _dot(md, p)+_dot(l, d), _dot([_dot(row, p) for row in m], p)+2*_dot(l, p)+constant
        radicand = half*half-a*c
        if radicand < 0:
            return None
        root = isqrt((radicand.numerator << 400)//radicand.denominator)
        for r in (F(root, 1 << 200), F(root+1, 1 << 200)):
            s = (-half+data.branch*r)/a
            found.append(2*_dot(form[1], [x+s*y for x, y in zip(p, d)])+form[2])
    return found


# ------------------------------------------------------------------------------------------------ one branch by hand

@pytest.mark.parametrize("branch", (1, -1))
@pytest.mark.parametrize("start,sweep", ((F(-1, 2), F(1)), (F(1, 2), F(-1))))
def test_the_highest_ruling_inside_the_chart_counts(branch, start, sweep):
    """The branch x = +-sqrt(1 - u^2) is farthest from x = +-9/10 at u = 0 (by 1/10), not at the ends (0.034)."""
    data = _data(_sphere(), start=start, sweep=sweep, branch=branch)
    form = _plane((1, 0, 0), F(9*branch, 10))
    assert _proved(data, form, F(101, 1000)**2)
    assert not _proved(data, form, F(99, 1000)**2)
    assert not _proved(data, form, F(1, 20)**2)


def test_the_lower_end_counts():
    """The same branch against x = 1 is farthest at the chart's ends (0.134)."""
    data, form = _data(_sphere()), _plane((1, 0, 0), 1)
    assert _proved(data, form, F(135, 1000)**2)
    assert not _proved(data, form, F(133, 1000)**2)


def test_each_end_of_a_one_sided_chart_counts():
    for start, sweep in ((F(0), F(1, 2)), (F(1, 2), F(-1, 2))):
        data = _data(_sphere(), start=start, sweep=sweep)
        assert _proved(data, _plane((1, 0, 0), 1), F(135, 1000)**2)
        assert not _proved(data, _plane((1, 0, 0), 1), F(133, 1000)**2)
        assert _proved(data, _plane((0, 1, 0), 0), F(1, 4))            # y = u: 1/2 at the far end, exactly
        assert not _proved(data, _plane((0, 1, 0), 0), F(1, 4)-F(1, 10**30))


def test_the_highest_ruling_need_not_be_the_middle_one():
    """x = sqrt(1 - (u - 1/8)^2) is farthest from x = 9/10 at u = 1/8 (1/10), and only 0.027 at the
    ends of the chart [-1/4, 1/2]."""
    form = _plane((1, 0, 0), F(9, 10))
    for start in (F(-1, 4), F(1, 16)):         # with and without the mirror image u = -1/8 on the chart
        data = _data(_sphere((F(0), F(1, 8), F(0))), start=start, sweep=F(1, 2)-start)
        assert _proved(data, form, F(1001, 10000)**2)
        assert not _proved(data, form, F(999, 10000)**2)


def test_the_sign_of_the_second_support_only_names_the_sheet():
    """The same sphere with its equation negated: the other sign of the root is the same branch."""
    m, l, c = _sphere()
    negated = tuple(tuple(-v for v in row) for row in m), tuple(-v for v in l), -c
    form = _plane((1, 0, 0), F(933, 1000))
    assert _proved(_data(negated, branch=-1), form, F(7, 100)**2)
    assert not _proved(_data(negated), form, F(7, 100)**2)


def test_the_other_sheet_is_another_branch():
    form = _plane((1, 0, 0), F(933, 1000))
    assert _proved(_data(_sphere()), form, F(7, 100)**2)
    assert not _proved(_data(_sphere(), branch=-1), form, F(7, 100)**2)


def test_the_plane_of_the_rulings_needs_no_root():
    data = _data(_sphere())
    assert _proved(data, _plane((0, 0, 1), 0), 0)
    assert _proved(data, _plane((0, 0, 1), F(1, 1000)), F(1, 10**6))
    assert not _proved(data, _plane((0, 0, 1), F(1, 1000)), F(1, 10**6)-F(1, 10**30))


def test_a_ruling_that_is_not_real_is_left_to_the_walk():
    form = _plane((0, 0, 1), 0)                                        # the plane holds every ruling
    assert not _proved(_data(_sphere(), start=F(1, 2), sweep=F(3, 5)), form, 1)      # beyond the fold at u = 1
    assert not _proved(_data(_sphere(), start=F(-3, 2), sweep=F(1)), form, 1)
    assert _proved(_data(_sphere(), start=F(0), sweep=F(1)), form, 1)                # up to the fold: a double root
    # Real at both ends and not between them: x^2 - y^2 = -1/100 has no point with |y| < 1/10.
    saddle = ((F(1), F(0), F(0)), (F(0), F(-1), F(0)), ZERO), ZERO, F(1, 100)
    assert not _proved(_data(saddle), form, 1)


def test_a_branch_without_a_square_term_is_left_to_the_walk():
    form = ((F(0), F(1, 2), F(0)), (F(1, 2), F(0), F(0)), ZERO), ZERO, F(-1)         # x*y = 1: one point per ruling
    data = _data(form, start=F(1), sweep=F(1))
    assert data.linear2 and not _proved(data, _plane((0, 0, 1), 0), 1)


def test_a_curved_directrix_is_left_to_the_walk():
    data = _data(_sphere(), power=((0, 0, 0), (0, 1, 0), (0, 0, 1)))
    a, b, c = data.abc_polynomials(_plane((0, 0, 1), 0))
    assert not walk._plane_band_proved(data, b[0], c, F(100))
    a, b, c = data.abc_polynomials(_plane((1, 0, 0), 0))
    assert not walk._plane_band_proved(data, b[0], [c[0]], F(100))     # the plane does not see it, the sphere does
    assert walk._plane_band_proved(_data(_sphere()), F(0), [F(1), F(1), F(0)], F(9, 4))
    assert not walk._plane_band_proved(_data(_sphere()), F(0), [F(1), F(1), F(9)], F(9, 4))


# ------------------------------------------------------------------------------------------------ random branches

def _random_case(rng):
    number = lambda scale=1: F(rng.randint(-64, 64), 64)*scale
    direction = (F(1), number(), number())
    power = ((number(), number(), number()), (number(F(1, 4)), F(1), number()))
    kind = rng.choice(("sphere", "cylinder", "cone", "general"))
    center = (number(F(1, 4)),)*3
    if kind == "sphere":
        second = _sphere(center, F(rng.randint(2, 9)))
    else:
        rows = [[F(int(i == j)) for j in range(3)] for i in range(3)]
        axis = rng.randrange(3)
        rows[axis][axis] = {"cylinder": F(0), "cone": F(-1, 4), "general": number()}[kind]
        if kind == "general":
            i, j = rng.sample(range(3), 2)
            rows[i][j] = rows[j][i] = number(F(1, 2))
        second = tuple(map(tuple, rows)), center, -F(rng.randint(2, 9))
    start = F(rng.randint(0, 48), 64)
    sweep = rng.choice((1, -1))*F(rng.randint(1, 16), 64)
    if rng.random() < .3:            # a short chart: nearly straight
        sweep /= 1 << 12
    return _data(second, power, direction, start, sweep, rng.choice((1, -1)))


def test_random_branches_are_proved_only_within_the_band():
    """No proof where a sampled point is outside the band; and a proof wherever the band is a little wider than the sum
    of the ranges of the two parts, so the test does not pass by never proving."""
    rng, proved, refused, sharp = random.Random(20261224), 0, 0, 0
    for _ in range(400):
        data = _random_case(rng)
        if data.linear2:
            continue
        normal = [F(rng.randint(-8, 8), 8) for _ in range(3)]
        if not any(normal):
            continue
        values = _values(data, _plane(normal, 0))
        if values is None:
            assert not _proved(data, _plane(normal, 0), 10**12)        # a sampled ruling is not real
            continue
        form = _plane(normal, (min(values)+max(values))/2+F(rng.randint(-2, 2), 16)*(max(values)-min(values)))
        worst = max(map(abs, _values(data, form)))
        for part in (F(1, 2), F(99, 100), 1-F(1, 10**12)):
            assert not _proved(data, form, (part*worst)**2) or not worst
        for part in (F(1001, 1000), F(2), F(8)):
            result = _proved(data, form, (part*worst)**2)
            proved, refused = proved+result, refused+(not result)
        sharp += _proved(data, form, (F(1001, 1000)*worst)**2)
    assert proved > 400 and refused > 25 and sharp > 25


def test_a_proof_never_contradicts_the_walk(monkeypatch):
    """Where the new proof answers, the walk alone proves the band too: none of these reaches its limits."""
    rng, answered, quick = random.Random(7), 0, walk._plane_band_proved
    other = SimpleNamespace(kind="plane", axis=(1., 0., 0.))
    monkeypatch.setattr(walk, "_plane_band_proved", lambda *_: False)
    while answered < 40:
        data = _random_case(rng)
        if data.linear2 or (values := _values(data, _plane((1, 0, 0), 0))) is None:
            continue
        form = _plane((1, 0, 0), (min(values)+max(values))/2)
        tolerance = max(map(abs, _values(data, form)))*rng.choice((F(21, 20), F(3, 2), F(19, 20)))
        a, b, c = data.abc_polynomials(form)
        if quick(data, b[0], c, tolerance**2):
            answered += 1
            assert walk._prove_branch_band(data, other, form, tolerance, lambda: None) is None


# ------------------------------------------------------------------------------------------------ in the proof

def test_the_proof_answers_after_one_poll(monkeypatch):
    """The walk is not entered, and the caller can still cancel."""
    monkeypatch.setattr(walk, "_BandQuotient", None)
    other, polls = SimpleNamespace(kind="plane", axis=(1., 0., 0.)), []
    form = _plane((1, 0, 0), F(933, 1000))
    assert walk._prove_branch_band(_data(_sphere()), other, form, F(7, 100), lambda: polls.append(1)) is None
    assert len(polls) == 1

    class Cancelled(Exception):
        pass

    def cancel():
        raise Cancelled
    with pytest.raises(Cancelled):
        walk._prove_branch_band(_data(_sphere()), other, form, F(7, 100), cancel)


@pytest.mark.parametrize("mode", ("left_square", "right_square", "both_sine"))
def test_a_fold_chart_is_not_read_as_a_linear_one(monkeypatch, mode):
    monkeypatch.setattr(walk, "_plane_band_proved", lambda *_: pytest.fail("asked"))
    data = _data(_sphere())
    data.curve = SimpleNamespace(parameterization=mode)
    walk._prove_branch_band(data, SimpleNamespace(kind="plane", axis=(0., 0., 1.)), _plane((0, 0, 1), 0), F(1, 100),
                            lambda: None)


def test_the_outside_of_the_band_is_still_refused():
    other = SimpleNamespace(kind="plane", axis=(1., 0., 0.))
    with pytest.raises(walk.R4MemberSupportRefusal, match="outside the residual tolerance band"):
        walk._prove_branch_band(_data(_sphere(), start=F(-1, 4), sweep=F(1, 2)), other, _plane((1, 0, 0), F(4, 5)),
                                F(7, 100), lambda: None)


def _straight_cut():
    """A flat plate parallel to the axis of a cylinder cuts it in a straight line: as curves of the planner."""
    turn = np.deg2rad(37.)
    axis, side = np.array((-np.sin(turn), 0., np.cos(turn))), np.array((np.cos(turn), 0., np.sin(turn)))
    middle = np.array((50.9, 0., -1.46))
    first = PlaneRuledSupport(tuple(middle+1.7*side), tuple(9.*axis), tuple(.2*side+np.array((0., 1., 0.))), 0., 1.)
    second = QuadricSupport("cylinder", tuple(middle), tuple(axis), 6.)
    return BezierQuadricCurve(first, second, .1, .7, 1), axis


def test_the_root_is_bounded_from_above_too():
    """The points lie at ``x = sqrt(3)/2``, a little beyond the plane at the lower bound of that root."""
    unit_cylinder = ((F(1), F(0), F(0)), (F(0), F(1), F(0)), ZERO), ZERO, F(-1)
    data = _data(unit_cylinder, power=((0, F(1, 2), 0), (0, 0, 1)), start=0)
    plane = _plane((1, 0, 0), walk._sqrt_below(F(3, 4)))
    assert not _proved(data, plane, 0)
    assert _proved(data, plane, F(1, 1 << 60))


def test_a_straight_cut_of_a_plate_lies_in_any_plane_through_it(monkeypatch):
    """Through the public root search: the planner's repeated question, with rounded planes about the straight cut."""
    curve, axis = _straight_cut()
    monkeypatch.setattr(walk, "_BandQuotient", None)                   # the walk would fail
    start = np.asarray(curve.evaluate(0.))
    for angle in np.linspace(0., np.pi, 7)[:-1]:
        across = np.cos(angle)*np.array((0., 1., 0.))+np.sin(angle)*np.cross(axis, (0., 1., 0.))
        assert plane_roots(curve, across, float(across @ start), tolerance=1e-9) is None


def test_a_parallel_plane_beside_a_straight_cut_has_no_root():
    curve, axis = _straight_cut()
    across = np.cross(axis, (0., 1., 0.))
    offset = float(across @ np.asarray(curve.evaluate(0.)))
    assert plane_roots(curve, across, offset+1e-6, tolerance=1e-9) == ()
