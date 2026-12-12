"""Canonical plane/cylinder events for the bounded R4 experiment."""

from fractions import Fraction
from math import isfinite, ulp

from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact_cross, exact_dot, exact_vector
from .r4_angular_patch import patch_frame_coordinates, require_single_turn
from .r4_support_events import R4SupportRefusal, finite_exact, lifted_harmonic_roots, require_representable_arc


def _mid(box):
    return (box.lo+box.hi)/2


def _error(value, box):
    exact = Fraction(value)
    return max(abs(exact-box.lo), abs(exact-box.hi))


def _float(value):
    try:
        return float(value)
    except OverflowError:                   # decision 102: an unrepresentable output is a typed refusal
        return float("inf")


def _rounded(point, tolerance):
    result = tuple(_float(_mid(value)) for value in point)
    if not all(isfinite(value) for value in result):
        raise R4SupportRefusal("nonfinite plane/cylinder output")
    if sum(_error(value, box) for value, box in zip(result, point, strict=True)) > tolerance:
        raise R4SupportRefusal("plane/cylinder witness output exceeds its positional tolerance")
    return result


def _angle(engine, start, sweep, parameter):
    return engine.add(start, engine.mul(sweep, parameter))


def _point(engine, data, angle):
    try:
        sine, cosine = engine.sincos(angle)
    except _BudgetExhausted:
        # Decision 102: every caller evaluates at the finest level, so an undecided quadrant is final here
        # (e.g. a root exactly at an odd multiple of pi/4, where no level separates the two quadrants).
        raise R4SupportRefusal("plane/cylinder event point is undecided at the finest level") from None
    center, u, v = data
    return tuple(engine.add(o, engine.add(engine.mul(x, cosine), engine.mul(y, sine)))
                 for o, x, y in zip(center, u, v, strict=True))


def _rounded_arc(data, first, last, tolerance):
    data = tuple(tuple(value if isinstance(value,Box) else Box(value,value) for value in vector)
                 for vector in data)
    center, u, v = data
    fc, fu, fv = (tuple(_float(_mid(x)) for x in vector) for vector in (center, u, v))
    start = _float(_mid(first))
    sweep = _float(_mid(last)-_mid(first))
    if not all(isfinite(value) for value in (*fc, *fu, *fv, start, sweep)) or sweep == 0:
        raise R4SupportRefusal("rounded output would collapse the angular event interval")
    require_representable_arc(fc, fu, fv)
    # The published arc evaluates its end angle as the double start+sweep (EllipticArc.evaluate at 1); bind that
    # value, not the exact sum (Codex r4: start 2**56, sweep 2 collapsed both endpoints onto one point).
    if not isfinite(start+sweep):
        raise R4SupportRefusal("rounded output would collapse the angular event interval")
    rounded_end = Fraction(start+sweep)
    angular_error = max(_error(start, first), _error(rounded_end, last))
    coefficient_error = sum(
        _error(rounded,value)
        for coords, rounded_coords in zip(data, (fc, fu, fv), strict=True)
        for value, rounded in zip(coords, rounded_coords, strict=True)
    )
    # For any fixed native parameter, the distance to a curve with exact
    # endpoints is bounded by the coefficient errors plus the endpoint angle
    # errors propagated through the sine/cosine 1-Lipschitz bounds.
    curve_speed = sum(max(abs(value.lo),abs(value.hi)) for value in (*u, *v))
    # Decision 104 (Codex r1, r2): evaluate() forms start+fl(sweep*t) in binary64. The product rounds by at most
    # ulp(|sweep|)/2 and t's own spacing moves it by at most |sweep|*2**-53 <= ulp(|sweep|)/2; the sum lies on a
    # grid of spacing at most ulp(max |angle|). Every exact angle of the interval is within that sum of the
    # published point set. Refusal only: the published record is unchanged.
    grid = Fraction(ulp(max(abs(start), abs(start+sweep))))/2+Fraction(ulp(abs(sweep)))
    if coefficient_error+curve_speed*(angular_error+grid) > tolerance:
        raise R4SupportRefusal("rounded section arc exceeds its positional tolerance")
    return EllipticArc(fc, fu, fv, start, sweep)


def _events(start, sweep, coefficients, limit, check):
    c0, c1, c2, slope = coefficients
    if not any((c0+slope*limit, c1, c2)):
        # The entire curve lies in this cap. No isolated cap events.
        return ()
    return lifted_harmonic_roots((c0+slope*limit, c1, c2, 0, 0), start, sweep, check)


def _height_inside(coefficients, interval, start, sweep, lower, upper):
    c0, c1, c2, slope = coefficients
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            sine, cosine = engine.sincos(_angle(engine, start, sweep, interval))
            z = engine.div(engine.neg(engine.add(c0, engine.add(engine.mul(c1, cosine), engine.mul(c2, sine)))), slope)
        except _BudgetExhausted:
            continue
        if z.lo >= lower and z.hi <= upper:
            return True
        if z.hi < lower or z.lo > upper:
            return False
    raise R4SupportRefusal("plane/cylinder event interval does not certify axial containment")


def plane_cylinder_geometry(plane, cylinder, tolerance, check):
    """Classify exact source events before constructing bounded output records."""
    o = exact_vector(cylinder.origin)
    patch_frame_coordinates(cylinder, o)
    axis = exact_vector(cylinder.axis)
    r = finite_exact(cylinder.radius, "cylinder radius")
    u, v = (
        tuple(r*value for value in exact_vector(vector))
        for vector in (cylinder.radial_direction, cylinder.circumferential_direction)
    )
    n = exact_cross(exact_vector(plane.u_vector), exact_vector(plane.v_vector))
    if not any(n):
        raise R4SupportRefusal("plane normal is zero")
    relative = tuple(a-b for a, b in zip(o, exact_vector(plane.origin), strict=True))
    c0, c1, c2, slope = (exact_dot(n, vector) for vector in (relative, u, v, axis))
    start = finite_exact(cylinder.start_angle, "cylinder start angle")
    sweep = finite_exact(cylinder.sweep_angle, "cylinder sweep angle")
    require_single_turn(sweep,())
    lower, upper = sorted((Fraction(0), finite_exact(cylinder.height, "cylinder height")))
    tolerance = finite_exact(tolerance, "plane/cylinder tolerance")
    check()
    final = Canonical(L_MAX)
    if slope and not (c1 or c2):
        height = -c0/slope
        if not lower <= height <= upper:
            return (), (), ()
        center = tuple(p+height*a for p,a in zip(o,axis,strict=True))
        curve = _rounded_arc((center,u,v),final.box(start),final.box(start+sweep),tolerance)
        return (curve,), (), ()

    if not slope:
        roots = lifted_harmonic_roots((c0, c1, c2, 0, 0), start, sweep, check)
        segments = []
        for root in roots:
            angle = _angle(final, start, sweep, root)
            points = tuple(
                _rounded(_point(final, (tuple(p+h*a for p, a in zip(o, axis, strict=True)), u, v),
                                angle), tolerance)
                for h in (Fraction(0), Fraction(cylinder.height))
            )
            if points[0] == points[1] or points in segments:
                raise R4SupportRefusal("separate plane/cylinder ruling records would collapse")
            segments.append(points)
        return (), tuple(segments), ()

    coeffs = c0, c1, c2, slope
    zero, one = Box(Fraction(0), Fraction(0)), Box(Fraction(1), Fraction(1))
    tagged = {zero: False, one: False}
    for limit in (lower, upper):
        for root in _events(start, sweep, coeffs, limit, check):
            if root in tagged and root.lo != root.hi:
                raise R4SupportRefusal("distinct cap roots share one unresolved enclosure")
            tagged[root] = True
    ordered = sorted(tagged, key=lambda value: value.lo)
    if any(a.hi >= b.lo for a, b in zip(ordered, ordered[1:])):
        raise R4SupportRefusal("plane/cylinder events overlap without exact identity")
    data = tuple(
        tuple(x-coefficient*a/slope for x, a in zip(vector, axis, strict=True))
        for vector, coefficient in zip((o, u, v), (c0, c1, c2), strict=True)
    )
    assigned = set()
    curves = []
    for first, last in zip(ordered, ordered[1:]):
        check()
        middle = (first.hi+last.lo)/2
        if _height_inside(coeffs, Box(middle, middle), start, sweep, lower, upper):
            curves.append(_rounded_arc(data, _angle(final, start, sweep, first),
                                       _angle(final, start, sweep, last), tolerance))
            assigned.update((first, last))
    points = tuple(
        _rounded(_point(final, data, _angle(final, start, sweep, root)), tolerance)
        for root in ordered
        if root not in assigned and (tagged[root] or _height_inside(coeffs, root, start, sweep, lower, upper))
    )
    return tuple(curves), (), points
