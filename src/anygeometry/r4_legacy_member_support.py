"""Certify main's published member/cylinder support answers (R4 item E2).

The default member route keeps main's floating-point answers bit-identical and
proves them here against the exact stored data (binary64 curve and cylinder
values read as rationals); where the proof fails the answer becomes a typed
refusal instead of a different number.

Contract of the two answers of ``member_arrangements._support_roots`` on a
cylinder:

* ``None`` ("the curve lies on the support within the tolerance") is a
  whole-curve certificate: the exact radial distance of every curve point lies
  in the length band ``[R - tol, R + tol]``.  This is the band as a length,
  not main's symmetric band of the squared distance, which admitted radial
  errors above ``tol`` on the inner side.
* A tuple of stations is in order-preserving one-to-one correspondence with
  the exact distinct roots of the radial equation: every root certainly inside
  ``[0, 1]`` is published, every published station ``p`` matches one root
  ``rho`` with ``|C(p)_published - C(rho)| <= tol + ROUNDING_ULPS*u*scale``,
  where ``C(p)_published`` is the float evaluation of the curve at ``p`` (the
  world point the member route publishes) and ``scale`` is the larger of the
  radius and the largest coordinate magnitude of the exact contact point
  ``C(rho)`` (a rounding bound of the contact itself, not of the curve's
  extent).  Roots just outside ``[0, 1]`` may be published (main's clamp to
  the end) or omitted.

No float midpoint of a root bracket is published: the published stations are
main's floats, only checked here.
"""

from fractions import Fraction
from math import comb

from .analytic_roots import isolate_real_roots
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact_vector
from .r4_support_events import (R4SupportRefusal, _harmonic_coefficients, _power_coefficients, bezier_power,
                                _radial_data, _radial_point)

UNIT_ROUNDOFF = Fraction(1, 2**53)
ROUNDING_ULPS = 64
ROOT_WIDTH = Fraction(1, 2**90)
BAND_DEPTH = 12


class R4MemberSupportRefusal(R4SupportRefusal):
    """Main's member/cylinder support answer could not be proved."""


def _refuse(reason):
    raise R4MemberSupportRefusal(f"member support: {reason}")


def _poll(check):
    check()
    return False


def _l1(vector):
    return sum(abs(value) for value in vector)


def _band(support, tolerance):
    radius = Fraction(support.radius)
    tol = Fraction(tolerance)
    if tol < 0:
        _refuse("negative tolerance")
    upper = tol*(2*radius+tol)
    lower = None if tol >= radius else tol*tol-2*radius*tol
    return lower, upper


def _outside(value, lower, upper):
    return (upper is not None and value > upper) or (lower is not None and value < lower)


# -- polynomial curves (lines and Bezier paths) ---------------------------------

def _bernstein(coefficients):
    degree = len(coefficients)-1
    return tuple(sum(coefficients[k]*Fraction(comb(i, k), comb(degree, k)) for k in range(i+1))
                 for i in range(degree+1))


def _prove_polynomial_band(coefficients, lower, upper, check):
    if not any(coefficients):
        return
    pending = [(0, _bernstein(coefficients))]
    while pending:
        depth, values = pending.pop()
        check()
        if (upper is None or max(values) <= upper) and (lower is None or min(values) >= lower):
            continue
        if _outside(values[0], lower, upper) or _outside(values[-1], lower, upper):
            _refuse("the curve leaves the tolerance band of the support, not on support within tolerance")
        if depth == BAND_DEPTH:
            _refuse("the whole-curve support band is not decided")
        levels = [values]
        while len(levels[-1]) > 1:
            levels.append(tuple((x+y)/2 for x, y in zip(levels[-1], levels[-1][1:])))
        pending.append((depth+1, tuple(row[-1] for row in reversed(levels))))
        pending.append((depth+1, tuple(row[0] for row in levels)))


def _de_casteljau(controls, parameter):
    work = list(controls)
    while len(work) > 1:
        work = [tuple((1-parameter)*a+parameter*b for a, b in zip(p, q, strict=True))
                for p, q in zip(work, work[1:])]
    return work[0]


def _polynomial_roots(coefficients, check):
    if not any(coefficients):
        _refuse("the curve lies exactly on the support but finite stations were published")
    return tuple(Box(root.lower, root.upper) for root in isolate_real_roots(
        coefficients, interval=(-1, 2), tolerance=ROOT_WIDTH,
        cancellation_check=lambda: _poll(check)))


# -- elliptic arcs ----------------------------------------------------------------

def _harmonic_value(engine, coefficients, angle):
    c0, c1, s1, c2, s2 = coefficients
    sine, cosine = engine.sincos(angle)
    sine2, cosine2 = engine.sincos(2*angle)
    return engine.add(c0, engine.add(
        engine.add(engine.mul(c1, cosine), engine.mul(s1, sine)),
        engine.add(engine.mul(c2, cosine2), engine.mul(s2, sine2))))


def _prove_harmonic_band(coefficients, start, end, lower, upper, check):
    if not any(coefficients):
        return
    total = sum(map(abs, coefficients))
    if total <= upper and (lower is None or -total >= lower):
        return
    c0, c1, s1, c2, s2 = coefficients
    derivative = abs(c1)+abs(s1)+2*(abs(c2)+abs(s2))
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            for count in (16, 32, 64, 128):
                step = (end-start)/count
                high, low = None, None
                for i in range(count+1):
                    check()
                    value = _harmonic_value(engine, coefficients, start+i*step)
                    if value.lo > upper or (lower is not None and value.hi < lower):
                        _refuse("the arc leaves the tolerance band of the support, not on support within tolerance")
                    high = value.hi if high is None else max(high, value.hi)
                    low = value.lo if low is None else min(low, value.lo)
                slack = derivative*step/2
                if high+slack <= upper and (lower is None or low-slack >= lower):
                    return
        except _BudgetExhausted:
            continue
    _refuse("the whole-arc support band is not decided")


def _arc_roots(coefficients, start, sweep, check):
    from .r4_support_events import lifted_harmonic_roots

    if not any(coefficients):
        _refuse("the arc lies exactly on the support but finite stations were published")
    extension = Fraction(1, 8)
    boxes = lifted_harmonic_roots(coefficients, start-extension*sweep, sweep*(1+2*extension), check)
    scale = 1+2*extension
    return tuple(Box(box.lo*scale-extension, box.hi*scale-extension) for box in boxes)


def _arc_point_boxes(center, u, v, angle):
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            sine, cosine = engine.sincos(angle)
            return tuple(engine.add(c, engine.add(engine.mul(a, cosine), engine.mul(b, sine)))
                         for c, a, b in zip(center, u, v, strict=True))
        except _BudgetExhausted:
            continue
    _refuse("an arc point has no enclosure")


# -- correspondence ---------------------------------------------------------------

def _match(published, roots, tolerance, speed, distance, magnitude, check):
    """Order-preserving one-to-one correspondence of main's stations and exact roots."""
    published = tuple(published)
    if any(b < a for a, b in zip(published, published[1:])):
        _refuse("published stations are not ordered")
    index = 0
    for station in published:
        check()
        if not 0 <= station <= 1:
            _refuse("published station lies outside the curve")
        exact_station = Fraction(station)
        evaluation = distance(station)
        while True:
            if index == len(roots):
                _refuse("a published station has no exact root")
            root = roots[index]
            gap = max(abs(exact_station-root.lo), abs(exact_station-root.hi))
            bound = tolerance+ROUNDING_ULPS*UNIT_ROUNDOFF*magnitude(root)
            if evaluation+speed*gap <= bound:
                index += 1
                break
            if root.lo >= 0 and root.hi <= 1:
                _refuse("an exact root inside the curve is not published within the bound")
            index += 1
    for root in roots[index:]:
        if root.lo >= 0 and root.hi <= 1:
            _refuse("an exact root inside the curve is not published")


# -- general harmonics (for the quadric band of an arc) ------------------------------

def _harmonic_product(first, second):
    """Product of trigonometric polynomials {k: (cos coefficient, sin coefficient)}."""
    result = {}

    def add(k, a, b):
        if k < 0:
            k, b = -k, -b
        old = result.get(k, (Fraction(0), Fraction(0)))
        result[k] = (old[0]+a, old[1]+(0 if k == 0 else b))
    for j, (a1, b1) in first.items():
        for k, (a2, b2) in second.items():
            add(j-k, (a1*a2+b1*b2)/2, (b1*a2-a1*b2)/2)
            add(j+k, (a1*a2-b1*b2)/2, (a1*b2+b1*a2)/2)
    return result


def _harmonic_sum(*terms):
    result = {}
    for factor, term in terms:
        for k, (a, b) in term.items():
            old = result.get(k, (Fraction(0), Fraction(0)))
            result[k] = (old[0]+factor*a, old[1]+factor*b)
    return result


def _prove_nonnegative_harmonic(harmonic, start, end, check):
    """Prove sum a_k cos(k x)+b_k sin(k x) >= 0 on [start, end] by enclosures and a Lipschitz bound."""
    if not any(a or b for a, b in harmonic.values()):
        return
    derivative = sum(k*(abs(a)+abs(b)) for k, (a, b) in harmonic.items())
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            for count in (16, 32, 64, 128):
                step = (end-start)/count
                low = None
                for i in range(count+1):
                    check()
                    angle = start+i*step
                    value = Box(Fraction(0), Fraction(0))
                    for k, (a, b) in harmonic.items():
                        if k == 0:
                            value = engine.add(value, a)
                            continue
                        sine, cosine = engine.sincos(k*angle)
                        value = engine.add(value, engine.add(engine.mul(a, cosine), engine.mul(b, sine)))
                    if value.hi < 0:
                        _refuse("the arc leaves the tolerance band of the support, not on support within tolerance")
                    low = value.lo if low is None else min(low, value.lo)
                if low-derivative*step/2 >= 0:
                    return
        except _BudgetExhausted:
            continue
    _refuse("the whole-arc support band is not decided")


def _polynomial_product(p, q):
    result = [Fraction(0)]*(len(p)+len(q)-1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            result[i+j] += a*b
    return result


def _polynomial_sum(length, *terms):
    result = [Fraction(0)]*length
    for factor, term in terms:
        for i, value in enumerate(term):
            result[i] += factor*value
    return result


def certify_quadric_support(curve, quadric, tolerance, published, coefficients, origin, check):
    """Prove main's ``curve_quadric_roots`` answer for a line, Bezier path or elliptic arc.

    ``coefficients`` is main's exact support equation of the curve (power basis
    in t, or the harmonic tuple (c0, c1, s1, c2, s2) of an arc), ``origin`` the
    float point main expanded the quadric about. ``None`` is proved as main's
    first-order band ``|Q(C)| <= tol*|grad Q(C)|`` at every curve point (main
    tested nine samples); stations as in ``certify_cylinder_support``.
    """
    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import EllipticArc

    check()
    tol = Fraction(tolerance)
    if tol < 0:
        _refuse("negative tolerance")
    matrix, linear, _constant = quadric.exact_relative(origin)
    if isinstance(curve, EllipticArc):
        start, sweep = Fraction(curve.start_angle), Fraction(curve.sweep_angle)
        if sweep == 0:
            _refuse("zero arc sweep")
        center, u, v = (exact_vector(curve.center), exact_vector(curve.u_vector),
                        exact_vector(curve.v_vector))
        if published is None:
            o = exact_vector(origin)
            offset = [{0: (c-q, Fraction(0)), 1: (a, b)} for c, q, a, b in zip(center, o, u, v)]
            c0, c1, s1, c2, s2 = coefficients
            value = {0: (c0, Fraction(0)), 1: (c1, s1), 2: (c2, s2)}
            gradient = [_harmonic_sum((1, {0: (linear[i], Fraction(0))}),
                                      *((matrix[i][j], offset[j]) for j in range(3))) for i in range(3)]
            band = _harmonic_sum((4*tol*tol, _harmonic_sum(*((1, _harmonic_product(g, g)) for g in gradient))),
                                 (-1, _harmonic_product(value, value)))
            _prove_nonnegative_harmonic(band, *sorted((start, start+sweep)), check)
            return None
        _certify_arc_roots(curve, tuple(coefficients), center, u, v, start, sweep, tol, published, check,
                           Fraction(0))
        return published
    if isinstance(curve, (LinePath, BezierPath)):
        points = (curve.start, curve.end) if isinstance(curve, LinePath) else curve.controls
        controls = tuple(exact_vector(point) for point in points)
        if published is None:
            o = exact_vector(origin)
            power = bezier_power(tuple(tuple(x-q for x, q in zip(point, o)) for point in controls))
            coordinates = [[power[k][i] for k in range(len(power))] for i in range(3)]
            gradient = [_polynomial_sum(len(power), (1, [linear[i]]),
                                        *((matrix[i][j], coordinates[j]) for j in range(3))) for i in range(3)]
            value = list(coefficients)
            length = 2*len(value)-1
            band = _polynomial_sum(length,
                                   *((4*tol*tol, _polynomial_product(g, g)) for g in gradient),
                                   (-1, _polynomial_product(value, value)))
            _prove_polynomial_band(band, Fraction(0), None, check)
            return None
        _certify_polynomial_roots(controls, tuple(coefficients), tol, curve, published, check)
        return published
    _refuse("the member curve type has no certified quadric support proof")


def _certify_arc_roots(curve, coefficients, center, u, v, start, sweep, tol, published, check, radius):
    roots = _arc_roots(coefficients, start, sweep, check)
    speed = abs(sweep)*(_l1(u)+_l1(v))

    def distance(station):
        position = exact_vector(tuple(float(value) for value in curve.evaluate(station)))
        boxes = _arc_point_boxes(center, u, v, start+sweep*Fraction(station))
        return sum(max(abs(value-box.lo), abs(value-box.hi)) for value, box in zip(position, boxes))

    def magnitude(root):
        boxes = _arc_point_boxes(center, u, v, start+sweep*root.lo)
        return max(radius, *(max(abs(box.lo), abs(box.hi)) for box in boxes))
    _match(published, roots, tol, speed, distance, magnitude, check)


def _certify_polynomial_roots(controls, coefficients, tol, curve, published, check, radius=Fraction(0)):
    roots = _polynomial_roots(coefficients, check)
    degree = len(controls)-1
    speed = degree*max(_l1(tuple(b-a for a, b in zip(p, q, strict=True)))
                       for p, q in zip(controls, controls[1:]))

    def magnitude(root):
        return max(radius, *map(abs, _de_casteljau(controls, root.lo)))

    def distance(station):
        position = exact_vector(tuple(float(value) for value in curve.evaluate(station)))
        exact_point = _de_casteljau(controls, Fraction(station))
        return _l1(tuple(a-b for a, b in zip(position, exact_point, strict=True)))
    _match(published, roots, tol, speed, distance, magnitude, check)


def certify_cylinder_support(curve, support, tolerance, published, check, *, certify_roots=True):
    """Return main's ``published`` answer unchanged once it is proved; refuse otherwise.

    ``certify_roots=False`` is for callers that only read whether the answer
    is the whole-curve certificate ``None``: a tuple is then returned
    unchecked, because those callers reject it as they did on main.
    """
    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import EllipticArc

    if published is not None and not certify_roots:
        return published
    check()
    origin, axis, norm, radius = _radial_data(support)
    lower, upper = _band(support, tolerance)
    if isinstance(curve, EllipticArc):
        coefficients = _harmonic_coefficients(curve, origin, axis, norm, radius)
        start, sweep = Fraction(curve.start_angle), Fraction(curve.sweep_angle)
        if sweep == 0:
            _refuse("zero arc sweep")
        if published is None:
            _prove_harmonic_band(coefficients, *sorted((start, start+sweep)), lower, upper, check)
            return None
        center, u, v = (exact_vector(curve.center), exact_vector(curve.u_vector),
                        exact_vector(curve.v_vector))
        _certify_arc_roots(curve, coefficients, center, u, v, start, sweep, Fraction(tolerance),
                           published, check, radius)
        return published
    if isinstance(curve, (LinePath, BezierPath)):
        points = (curve.start, curve.end) if isinstance(curve, LinePath) else curve.controls
        controls = tuple(exact_vector(point) for point in points)
        radial = tuple(_radial_point(point, origin, axis, norm) for point in points)
        coefficients = _power_coefficients(radial, radius)
        if published is None:
            _prove_polynomial_band(coefficients, lower, upper, check)
            return None
        _certify_polynomial_roots(controls, coefficients, Fraction(tolerance), curve, published, check,
                                  radius)
        return published
    _refuse("the member curve type has no certified cylinder support proof")
