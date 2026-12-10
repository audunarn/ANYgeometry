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
* A tuple of strictly increasing stations is in order-preserving one-to-one
  correspondence with runs of consecutive exact distinct roots of the support
  equation, covering every root not certainly outside ``[0, 1]`` (a run of
  several roots is a contact cluster that main rounded into one station, such
  as a line passing 1e-16 from a cone apex; the bound below then holds for every
  curve point from the run's first to its last root, so no excursion is
  hidden); a root whose enclosure reaches below 0 (above 1) may only be matched
  by the station 0 (1), which is main's clamp to the end.  Each published station ``p`` and its root
  ``rho`` satisfy ``|C(p)_published - C(rho)|_1 <= tol + ROUNDING_ULPS*u*scale``,
  holds for every root of the station's run, where ``C(p)_published`` is the float evaluation of the curve at ``p`` (the
  world point the member route publishes) and ``scale`` is the larger of the
  cylinder radius (0 on other quadrics) and a lower bound of the largest
  coordinate magnitude of the exact contact ``C(rho)`` (a rounding bound of the
  contact itself, not of the curve's extent).

Publication approximation of the quadric route (``curve_quadric_roots``): there
``None`` is proved against main's first-order band ``|Q(C)| <= tol*|grad Q(C)|``,
not the length band.  For a cylinder-kind support (radius ``r``, radial distance
``rho``, ``Q = rho^2 - r^2``) that band is exactly ``sqrt(r^2+tol^2) - tol <= rho
<= sqrt(r^2+tol^2) + tol``: its inner edge is inside ``[r-tol, r+tol]``, its outer
edge is beyond it by ``sqrt(r^2+tol^2) - r < tol^2/(2r)``, which is at most
``tol/16`` inside the supported input range ``r >= 8*tol`` (owner decisions 70 and
75).  Outside that range the excess is not bounded by ``tol/16``.  This statement is about cylinder-kind
supports only.

Any failure inside a proof (overflow, an unseparated root, a budget) is the
typed refusal; a cancellation raised by the caller's ``check`` passes through
unchanged.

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


def _polynomial_roots(coefficients, check):
    if not any(coefficients):
        _refuse("the curve lies exactly on the support but finite stations were published")
    boxes = _separated(Box(root.lower, root.upper) for root in isolate_real_roots(
        coefficients, interval=(-1, 2), tolerance=ROOT_WIDTH,
        cancellation_check=lambda: _poll(check)))

    def sign(parameter):
        value = _value(coefficients, parameter)
        return (value > 0)-(value < 0)
    return _split_at_ends(boxes, sign)


def _value(coefficients, parameter):
    total = Fraction(0)
    for coefficient in reversed(coefficients):
        total = total*parameter+coefficient
    return total


def _split_at_ends(boxes, sign):
    """Decide on which side of the curve end 0 or 1 a straddling root box lies.

    ``sign(t)`` is the exactly decided sign of the support equation at ``t``, or
    None when undecided; an undecided box stays straddling (matched only by the
    clamp station). Each box holds exactly one distinct root.
    """
    result = []
    for box in boxes:
        for end in (0, 1):
            if box.lo < end < box.hi:
                at_end = sign(Fraction(end))
                if at_end == 0:
                    box = Box(Fraction(end), Fraction(end))
                elif at_end is not None:
                    low, high = sign(box.lo), sign(box.hi)
                    if low is not None and low != 0 and low != at_end:
                        box = Box(box.lo, Fraction(end))
                    elif high is not None and high != 0 and high != at_end:
                        box = Box(Fraction(end), box.hi)
        result.append(box)
    return tuple(result)


def _separated(boxes):
    boxes = tuple(sorted(boxes, key=lambda box: (box.lo, box.hi)))
    if any(not a.hi < b.lo for a, b in zip(boxes, boxes[1:])):
        _refuse("exact root enclosures are not separated")
    return boxes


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
    # Fail-closed limit: roots are sought only 1/8 of the sweep beyond each end. On a very short
    # arc (sweep far below tol/speed) a contact that main clamps onto an end can lie further out,
    # so its station has no root to match and the answer is a typed refusal.
    extension = Fraction(1, 8)
    boxes = lifted_harmonic_roots(coefficients, start-extension*sweep, sweep*(1+2*extension), check)
    scale = 1+2*extension
    boxes = _separated(Box(box.lo*scale-extension, box.hi*scale-extension) for box in boxes)

    def sign(parameter):
        for level in range(L_MAX+1):
            try:
                value = _harmonic_value(Canonical(level), coefficients, start+sweep*parameter)
            except _BudgetExhausted:
                continue
            if value.lo > 0 or value.hi < 0:
                return 1 if value.lo > 0 else -1
        return None
    return _split_at_ends(boxes, sign)


def _arc_point_boxes(center, u, v, angle, hi=None):
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            sine, cosine = engine.sincos(engine.box(angle, hi))
            return tuple(engine.add(c, engine.add(engine.mul(a, cosine), engine.mul(b, sine)))
                         for c, a, b in zip(center, u, v, strict=True))
        except _BudgetExhausted:
            continue
    _refuse("an arc point has no enclosure")


# -- correspondence ---------------------------------------------------------------

def _match(published, roots, tolerance, radius, residual, check):
    """Order-preserving one-to-one correspondence of main's stations and exact roots.

    ``residual(station, root)`` returns an upper bound of the L1 distance from the
    published world point at ``station`` to the exact contact, and a lower bound
    of the contact's largest coordinate magnitude.
    """
    published = tuple(published)
    if any(not 0 <= station <= 1 for station in published):
        _refuse("published station lies outside the curve")
    if any(not a < b for a, b in zip(published, published[1:])):
        _refuse("published stations are not strictly increasing")

    def optional(root):
        return root.hi < 0 or root.lo > 1

    cache = {}

    def within(station, box):
        try:
            distance, magnitude = residual(station, box)
        except R4MemberSupportRefusal:
            return False  # no enclosure for this pairing: another pairing may still prove the answer
        return distance <= tolerance+ROUNDING_ULPS*UNIT_ROUNDOFF*max(radius, magnitude)

    def fits(i, j):
        if (i, j) not in cache:
            check()
            station, root = published[i], roots[j]
            # a root that may lie beyond an end is only matched by main's clamp station
            if (root.lo < 0 and station != 0) or (root.hi > 1 and station != 1):
                cache[i, j] = False
            else:
                cache[i, j] = within(station, root)
        return cache[i, j]

    def run_fits(i, j, k):
        # the whole curve between the first and last root of a run stays within the bound
        if k == j:
            return True
        check()
        return within(published[i], Box(roots[j].lo, roots[k].hi))

    reachable = {(len(published), len(roots))}
    for j in range(len(roots)-1, -1, -1):
        if optional(roots[j]) and (len(published), j+1) in reachable:
            reachable.add((len(published), j))
    for i in range(len(published)-1, -1, -1):
        for j in range(len(roots)-1, -1, -1):
            if (i, j+1) in reachable and optional(roots[j]):
                reachable.add((i, j))
                continue
            # one station may stand for a run of consecutive roots: every curve point from
            # the first to the last root of the run lies within the station's bound
            k = j
            while k < len(roots) and fits(i, k):
                if (i+1, k+1) in reachable and run_fits(i, j, k):
                    reachable.add((i, j))
                    break
                k += 1
    if (0, 0) not in reachable:
        _refuse("published stations do not correspond to the exact roots within the bound")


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
    constant = harmonic.get(0, (Fraction(0), Fraction(0)))[0]
    if constant >= sum(abs(a)+abs(b) for k, (a, b) in harmonic.items() if k):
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


def certify_quadric_support(curve, quadric, tolerance, published, coefficients, origin, check, *, authored=None):
    return _proved(lambda guarded: _certify_quadric(curve, quadric, tolerance, published, coefficients,
                                                    origin, guarded, authored), check)


def authored_cone_relative(quadric, authored, frame_origin):
    """Exact ``(M, l, c)`` about ``frame_origin`` of the authored cone (R4 decision 40).

    ``authored`` is ``(radius_start, radius_end, height)``: the slope is the
    exact ``(r1 - r0)/h`` of the stored doubles, not main's rounded
    ``fl((r1 - r0)/h)``. Origin and axis are the stored ones, the axis read
    as unit exactly as main's cone form reads it (``Q(w) = w.w - (1 + k^2)
    (a.w)^2 - 2 r0 k a.w - r0^2``).
    """
    r0, r1, height = (Fraction(value) for value in authored)
    if height == 0:
        _refuse("a cone needs a nonzero height")      # a signed height is valid: slope (r1-r0)/h
    k = (r1-r0)/height
    a = exact_vector(quadric.axis)
    d = tuple(Fraction(f)-Fraction(o) for f, o in zip(frame_origin, quadric.origin, strict=True))
    m = tuple(tuple(Fraction(int(i == j))-(1+k*k)*a[i]*a[j] for j in range(3)) for i in range(3))
    l_own = tuple(-r0*k*c for c in a)
    md = tuple(sum(m[i][j]*d[j] for j in range(3)) for i in range(3))
    linear = tuple(md[i]+l_own[i] for i in range(3))
    constant = sum(d[i]*md[i] for i in range(3))+2*sum(l_own[i]*d[i] for i in range(3))-r0*r0
    return m, linear, constant


def _certify_quadric(curve, quadric, tolerance, published, coefficients, origin, check, authored=None):
    """Prove main's ``curve_quadric_roots`` answer for a line, Bezier path or elliptic arc.

    ``coefficients`` is main's exact support equation of the curve (power basis
    in t, or the harmonic tuple (c0, c1, s1, c2, s2) of an arc), ``origin`` the
    float point main expanded the quadric about. ``None`` is proved as main's
    first-order band ``|Q(C)| <= tol*|grad Q(C)|`` at every curve point (main
    tested nine samples); stations as in ``certify_cylinder_support``.
    On a cylinder-kind support this is a publication approximation: the radial
    distance may exceed ``r + tol`` by less than ``tol^2/(2r)`` (at most
    ``tol/16`` for ``r >= 8*tol``); see the module header.
    With ``authored`` cone data the proof is against the authored cone, not
    the rounded ``quadric`` main computed with (R4 decision 40).
    """
    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import EllipticArc

    check()
    tol = Fraction(tolerance)
    if tol < 0:
        _refuse("negative tolerance")
    if authored is not None:
        from .quadric_events import exact_curve_equation

        def exact_relative(frame_origin):
            return authored_cone_relative(quadric, authored, frame_origin)
        coefficients, origin = exact_curve_equation(curve, exact_relative)
        matrix, linear, _constant = exact_relative(origin)
    else:
        matrix, linear, _constant = quadric.exact_relative(origin)
    if any(matrix[i][j] != matrix[j][i] for i in range(3) for j in range(i)):
        _refuse("a quadric with a nonsymmetric matrix has no certified expansion")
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
    # Owner decision 79 part 2 (stated, not fixed): the first-order band below is not a
    # length band.  On a cone it can accept a line up to 1.0165*tol off (measured).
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

    def residual(station, root):
        position = exact_vector(tuple(float(value) for value in curve.evaluate(station)))
        low, high = sorted((start+sweep*root.lo, start+sweep*root.hi))
        boxes = _arc_point_boxes(center, u, v, low, high)
        distance = sum(max(abs(value-box.lo), abs(value-box.hi)) for value, box in zip(position, boxes))
        magnitude = max(min(abs(box.lo), abs(box.hi)) if box.lo > 0 or box.hi < 0 else 0 for box in boxes)
        return distance, magnitude
    _match(published, roots, tol, radius, residual, check)


def _certify_polynomial_roots(controls, coefficients, tol, curve, published, check, radius=Fraction(0)):
    roots = _polynomial_roots(coefficients, check)
    power = bezier_power(controls)

    def point(parameter):
        total = (Fraction(0),)*3
        for vector in reversed(power):
            total = tuple(t*parameter+a for t, a in zip(total, vector, strict=True))
        return total

    def residual(station, root):
        position = exact_vector(tuple(float(value) for value in curve.evaluate(station)))
        reach = max(abs(root.lo), abs(root.hi))
        speed = sum(k*_l1(vector)*reach**(k-1) for k, vector in enumerate(power) if k)
        slack = speed*(root.hi-root.lo)
        contact = point(root.lo)
        distance = _l1(tuple(a-b for a, b in zip(position, contact, strict=True)))+slack
        return distance, max(Fraction(0), max(map(abs, contact))-slack)
    _match(published, roots, tol, radius, residual, check)


class _CheckRaised(Exception):
    def __init__(self, error):
        super().__init__()
        self.error = error


def _proved(body, check):
    """Run a proof; caller cancellations pass through, every other failure is the typed refusal."""
    def guarded():
        try:
            check()
        except BaseException as error:
            raise _CheckRaised(error) from None
    try:
        return body(guarded)
    except _CheckRaised as raised:
        error = raised.error
        context = error.__context__
        try:
            raise error
        finally:
            error.__context__ = context
    except R4MemberSupportRefusal:
        raise
    except Exception as error:
        raise R4MemberSupportRefusal(
            f"member support: proof failed ({type(error).__name__}: {error})") from error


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
    return _proved(lambda guarded: _certify_cylinder(curve, support, tolerance, published, guarded), check)


def _certify_cylinder(curve, support, tolerance, published, check):
    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import EllipticArc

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
