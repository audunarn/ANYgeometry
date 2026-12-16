"""Certified stations of square/sine cylinder branch charts anchored at a fold.

A fold chart ``CylinderIntersectionCurve`` (``left_square``, ``right_square``,
``both_sine``) is published by its evaluator as the *anchored* branch: the
discriminant is ``D(theta) - D(anchor)``, so the stored float anchor angle is
the fold by definition, whatever the arithmetic residual ``D(anchor)`` of the
binary64 angle is. This module encloses that exact curve, not the raw branch
through the support (which differs near the fold by about sqrt(residual)).

With ``N(theta) = n0 + nc cos(theta) + ns sin(theta)`` and the linear route's
binding ``axial = centre(theta) + branch sqrt(factor) sqrt(reach - N^2)``, the
anchored radical is ``sqrt(N_a^2 - N^2)``. Writing ``theta = a + delta`` and
``delta = side*sweep*f(t)^2``::

    N_a^2 - N^2 = f^2 * G,  G = -side*sweep*P(delta)*(N_a + N),
    P(delta) = (N(a+delta) - N(a))/delta = sinc(delta/2)(-nc sin m + ns cos m),
    m = a + delta/2,

so the radical is ``f sqrt(G)`` and its parameter rate is
``(dtheta/dt / f) * (-N N') / sqrt(G)`` with ``dtheta/dt / f = 2 side sweep f'``.
Both are regular at the anchor (f = 0). Every value is an interval enclosure of
the exact expression; an undecided sign of ``G`` raises ``_BudgetExhausted``.
"""

from fractions import Fraction

from .exact_predicates import Box, _BudgetExhausted, exact
from .quadric_curves import IDENTITY
from .r4_cylinder_branch import _trig, _trig_jet, definition
from .r4_oblique_cone_section import section_sincos

FOLD_PARAMETERIZATIONS = ("left_square", "right_square", "both_sine")
_SERIES_LIMIT = Fraction(1, 1024)


class _LinearView:
    """The stored supports with the linear-chart flag, for the shared binding only."""

    __slots__ = ("first", "second", "transform", "parameterization")

    def __init__(self, curve):
        self.first, self.second, self.transform = curve.first, curve.second, curve.transform
        self.parameterization = "linear"


def _sinc(engine, x):
    """Enclose sin(x)/x for an exact rational x."""
    if not x:
        return engine.box(1)
    if abs(x) <= _SERIES_LIMIT:
        # Alternating series with decreasing terms: 1 - x^2/6 <= sinc <= 1 - x^2/6 + x^4/120.
        square = x*x
        return Box(1-square/6, 1-square/6+square*square/120)
    sine, _ = section_sincos(engine, engine.box(x))
    return engine.div(sine, engine.box(x))


def _chart(engine, curve, parameter, start, sweep):
    """Return (anchor, side, delta, f, f') with exact or enclosed values."""
    kind = curve.parameterization
    if kind == "left_square":
        return start, 1, sweep*parameter*parameter, engine.box(parameter), engine.box(1), engine.box(0)
    if kind == "right_square":
        rest = 1-parameter
        return start+sweep, -1, -sweep*rest*rest, engine.box(rest), engine.box(-1), engine.box(0)
    # both_sine: f = sin(pi t/2) from the start anchor up to t = 1/2, cos(pi t/2) after it.
    if parameter in (0, 1):
        anchor, side = (start, 1) if parameter == 0 else (start+sweep, -1)
        rate = engine.div(engine.pi(), 2)
        # f = sin(pi t/2) has f'' = 0 at t = 0; f = cos(pi t/2) has f'' = 0 at t = 1.
        return anchor, side, Fraction(0), engine.box(0), rate if side == 1 else engine.neg(rate), engine.box(0)
    if parameter == Fraction(1, 2):
        # The halves subtract different stored anchors: the published curve may jump here.
        raise _BudgetExhausted()
    half_pi = engine.div(engine.pi(), 2)
    sine, cosine = section_sincos(engine, engine.mul(parameter, half_pi))
    quarter = engine.square(half_pi)
    if parameter < Fraction(1, 2):
        return start, 1, None, sine, engine.mul(half_pi, cosine), engine.neg(engine.mul(quarter, sine))
    return (start+sweep, -1, None, cosine, engine.neg(engine.mul(half_pi, sine)),
            engine.neg(engine.mul(quarter, cosine)))


def _published(curve, low, high):
    """Refuse charts whose float evaluator rejects its anchors or snaps the free end in [low, high].

    The evaluator checks each stored anchor against its arithmetic envelope and replaces a free
    end that passes its double-transition test by -b/(2a). Neither is the anchored expression
    enclosed here, so such charts (or parameter sets touching the snapped end) refuse.
    """
    import numpy as np

    from .errors import GeometryError

    try:
        root = curve._root(np.array([0.0, 1.0]))[5]
    except GeometryError:
        raise _BudgetExhausted() from None
    free = {"left_square": 1, "right_square": 0}.get(curve.parameterization)
    if free is not None and low <= free <= high and root[free] == 0.0:
        raise _BudgetExhausted()


def fold_station_jet(engine, curve, parameter, *, order=1):
    """Point and parameter-derivative enclosures (order 1 or 2) of an anchored fold chart."""
    from .exact_curves import _node_treatment

    if curve.parameterization not in FOLD_PARAMETERIZATIONS or curve.transform != IDENTITY:
        raise _BudgetExhausted()
    if _node_treatment(curve):
        # A double node changes the published expression; it has no binding here.
        raise _BudgetExhausted()
    parameter = exact(parameter)
    if not 0 <= parameter <= 1:
        raise _BudgetExhausted()
    _published(curve, parameter, parameter)
    bound = definition(_LinearView(curve))
    (origin, u, v, axis), center, normal, _reach, factor = bound
    n0, nc, ns = normal
    start, sweep = map(exact, (curve.start_angle, curve.sweep_angle))
    anchor, side, delta, f, slope, bend = _chart(engine, curve, parameter, start, sweep)
    if delta is None:
        # Transcendental chart: delta = side*sweep*f^2 is only enclosed.
        delta_box = engine.mul(side*sweep, engine.square(f))
        theta = engine.add(engine.box(anchor), delta_box)
        half = engine.div(delta_box, 2)
        sinc = sinc_box(engine, half)
        middle = engine.add(engine.box(anchor), half)
    else:
        theta = engine.box(anchor+delta)
        sinc = _sinc(engine, delta/2)
        middle = engine.box(anchor+delta/2)
    sine, cosine = section_sincos(engine, theta)
    sine_a, cosine_a = section_sincos(engine, engine.box(anchor))
    sine_m, cosine_m = section_sincos(engine, middle)
    n = _trig_jet(engine, normal, sine, cosine, 1)
    n_anchor = engine.add(n0, engine.add(engine.mul(nc, cosine_a), engine.mul(ns, sine_a)))
    p = engine.mul(sinc, engine.add(engine.mul(-nc, sine_m), engine.mul(ns, cosine_m)))
    g = engine.mul(-side*sweep, engine.mul(p, engine.add(n_anchor, n[0])))
    if g.lo <= 0:
        raise _BudgetExhausted()
    root = engine.sqrt(g)
    radical = engine.mul(f, root)
    # dtheta/dt = 2 side sweep f f'; divide the f out of the chain rule exactly.
    reduced_rate = engine.mul(2*side*sweep, slope)
    theta_rate = engine.mul(f, reduced_rate)
    radical_rate = engine.div(engine.mul(reduced_rate, engine.neg(engine.mul(n[0], n[1]))), root)
    scale = engine.mul(curve.branch, engine.sqrt(factor))
    shift = _trig_jet(engine, center, sine, cosine, 1)
    axial = engine.add(shift[0], engine.mul(scale, radical))
    axial_rate = engine.add(engine.mul(theta_rate, shift[1]), engine.mul(scale, radical_rate))
    if order == 1:
        point, velocity = [], []
        for o, x, y, a in zip(origin, u, v, axis, strict=True):
            value, rate = _trig_jet(engine, (o, x, y), sine, cosine, 1)
            point.append(engine.add(value, engine.mul(a, axial)))
            velocity.append(engine.add(engine.mul(theta_rate, rate), engine.mul(a, axial_rate)))
        return tuple(point), tuple(velocity)
    if order != 2:
        raise _BudgetExhausted()
    sigma = side*sweep
    # theta'' = 2 sigma (f'^2 + f f'').
    theta_bend = engine.mul(2*sigma, engine.add(engine.square(slope), engine.mul(f, bend)))
    n = _trig_jet(engine, normal, sine, cosine, 2)
    curvature = engine.add(engine.square(n[1]), engine.mul(n[0], n[2]))   # (N^2)''/2 at theta
    # From r^2 = N_a^2 - N^2 with r = f sqrt(G): the f-regular form, whose one
    # O(f^2) cancellation is the Lagrange remainder h(a)-h(theta)+delta h'(theta)
    # = delta^2/2 h''(xi), h = N^2, xi between the anchor and theta.
    hull = Box(min(engine.box(anchor).lo, theta.lo), max(engine.box(anchor).hi, theta.hi))
    sine_h, cosine_h = _trig(engine, hull)
    n_hull = _trig_jet(engine, normal, sine_h, cosine_h, 2)
    h_second = engine.mul(2, engine.add(engine.square(n_hull[1]), engine.mul(n_hull[0], n_hull[2])))
    product = engine.mul(n[0], n[1])
    slope2 = engine.square(slope)
    regular = engine.div(engine.add(engine.add(
        engine.mul(-4*sigma*sigma, engine.mul(curvature, engine.mul(f, slope2))),
        engine.mul(-2*sigma, engine.mul(product, bend))),
        engine.neg(engine.div(engine.mul(sigma**3, engine.mul(product, engine.mul(slope2, engine.mul(f, h_second)))), g))),
        root)
    radical_bend = regular
    if radical.lo > 0:
        direct = engine.div(engine.sub(engine.sub(
            engine.neg(engine.mul(curvature, engine.square(theta_rate))),
            engine.mul(product, theta_bend)), engine.square(radical_rate)), radical)
        radical_bend = Box(max(regular.lo, direct.lo), min(regular.hi, direct.hi))
        if radical_bend.lo > radical_bend.hi:
            raise _BudgetExhausted()
    shift_second = _trig_jet(engine, center, sine, cosine, 2)[2]
    axial_bend = engine.add(engine.add(engine.mul(engine.square(theta_rate), shift_second),
                                       engine.mul(theta_bend, shift[1])), engine.mul(scale, radical_bend))
    point, velocity, acceleration = [], [], []
    for o, x, y, a in zip(origin, u, v, axis, strict=True):
        value, rate, second = _trig_jet(engine, (o, x, y), sine, cosine, 2)
        point.append(engine.add(value, engine.mul(a, axial)))
        velocity.append(engine.add(engine.mul(theta_rate, rate), engine.mul(a, axial_rate)))
        acceleration.append(engine.add(engine.add(engine.mul(engine.square(theta_rate), second),
                                                  engine.mul(theta_bend, rate)), engine.mul(a, axial_bend)))
    return tuple(point), tuple(velocity), tuple(acceleration)


def sinc_box(engine, x):
    """Enclose sin(x)/x over an enclosure ``x`` (a Box or an exact rational)."""
    if not isinstance(x, Box):
        return _sinc(engine, exact(x))
    if x.lo == x.hi:
        return _sinc(engine, x.lo)
    bound = max(abs(x.lo), abs(x.hi))
    if bound <= _SERIES_LIMIT:
        low = Fraction(0) if x.lo <= 0 <= x.hi else min(abs(x.lo), abs(x.hi))
        return Box(1-bound*bound/6, 1-low*low/6+bound**4/120)
    # sin(x)/x is even and strictly decreasing in |x| on [0, pi] (3 < pi).
    low = Fraction(0) if x.lo <= 0 <= x.hi else min(abs(x.lo), abs(x.hi))
    if bound > 3:
        # |sin x| <= 1 and sin(x)/x > -0.2173 everywhere; crude, but an enclosure.
        floor = Fraction(-22, 100)
        if not low:
            return Box(floor, Fraction(1))
        return Box(max(floor, -1/low), min(Fraction(1), 1/low))
    small, large = _sinc(engine, bound), _sinc(engine, low) if low else engine.box(1)
    return Box(small.lo, large.hi)


def _widened(engine, theta):
    """sin/cos over a Box by the Lipschitz bound about its midpoint."""
    middle, radius = (theta.lo+theta.hi)/2, (theta.hi-theta.lo)/2
    sine, cosine = section_sincos(engine, engine.box(middle))
    return (Box(max(-1, sine.lo-radius), min(1, sine.hi+radius)),
            Box(max(-1, cosine.lo-radius), min(1, cosine.hi+radius)))


def _fold_factor_range(engine, curve, parameter, meeting=False):
    """(anchor, side*sweep, f) of a fold chart over an exact parameter Box."""
    start, sweep = map(exact, (curve.start_angle, curve.sweep_angle))
    kind = curve.parameterization
    if kind == "left_square":
        return start, sweep, parameter
    if kind == "right_square":
        return start+sweep, -sweep, Box(1-parameter.hi, 1-parameter.lo)
    # The evaluator uses the start anchor for t <= 1/2 and the end anchor after it; a set
    # holding 1/2 and a larger parameter mixes the halves, which need not meet.
    # ``meeting``: a box that starts at 1/2 is read on the end anchor. The exact curve is the same point from
    # both anchors there up to the stored anchors' rounding; the caller (``r4_angular_loop._cylinder_fold``) hulls the
    # start-anchor point at 1/2 as well. The evaluator's published output has its own bound.
    if (parameter.lo < Fraction(1, 2) if meeting else parameter.lo <= Fraction(1, 2)) and Fraction(1, 2) < parameter.hi:
        raise _BudgetExhausted()
    left = parameter.hi <= Fraction(1, 2)
    half_pi = engine.div(engine.pi(), 2)
    phase = Box(engine.mul(parameter.lo, half_pi).lo, engine.mul(parameter.hi, half_pi).hi)
    sine, cosine = _widened(engine, phase)
    value = sine if left else cosine
    f = Box(max(Fraction(0), value.lo), value.hi)
    return (start, sweep, f) if left else (start+sweep, -sweep, f)


def fold_ranges(engine, curve, parameter, meeting=False):
    """Enclose (theta, axial, world point) of an anchored fold chart over a parameter Box."""
    from .exact_curves import _node_treatment

    if curve.parameterization not in FOLD_PARAMETERIZATIONS or curve.transform != IDENTITY or _node_treatment(curve):
        raise _BudgetExhausted()
    parameter = Box(exact(parameter.lo), exact(parameter.hi))
    if not 0 <= parameter.lo <= parameter.hi <= 1:
        raise _BudgetExhausted()
    _published(curve, parameter.lo, parameter.hi)
    (origin, u, v, axis), center, normal, _reach, factor = definition(_LinearView(curve))
    n0, nc, ns = normal
    anchor, sigma, f = _fold_factor_range(engine, curve, parameter, meeting)
    delta = engine.mul(sigma, engine.square(f))
    theta = engine.add(engine.box(anchor), delta)
    half = engine.div(delta, 2)
    sine, cosine = _widened(engine, theta)
    sine_a, cosine_a = section_sincos(engine, engine.box(anchor))
    sine_m, cosine_m = _widened(engine, engine.add(engine.box(anchor), half))
    n = engine.add(n0, engine.add(engine.mul(nc, cosine), engine.mul(ns, sine)))
    n_anchor = engine.add(n0, engine.add(engine.mul(nc, cosine_a), engine.mul(ns, sine_a)))
    p = engine.mul(sinc_box(engine, half), engine.add(engine.mul(-nc, sine_m), engine.mul(ns, cosine_m)))
    g = engine.mul(-sigma, engine.mul(p, engine.add(n_anchor, n)))
    if g.lo <= 0:
        raise _BudgetExhausted()
    radical = engine.mul(f, engine.sqrt(g))
    shift = _trig_jet(engine, center, sine, cosine, 0)[0]
    axial = engine.add(shift, engine.mul(engine.mul(curve.branch, engine.sqrt(factor)), radical))
    point = tuple(engine.add(_trig_jet(engine, (o, x, y), sine, cosine, 0)[0], engine.mul(a, axial))
                  for o, x, y, a in zip(origin, u, v, axis, strict=True))
    return theta, axial, point
