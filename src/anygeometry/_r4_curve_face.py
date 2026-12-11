"""Certified finite curve roots for the experimental curved-face trim route."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, isqrt, nextafter

from .analytic_roots import _derivative, isolate_real_roots
from .errors import GeometryError
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact_cross, exact_dot, exact_vector
from .surfaces import Cone


LINE_CYLINDER_TRIM_ALGORITHM = "r4_certified_line_cylinder_trim"
BEZIER_CYLINDER_TRIM_ALGORITHM = "r4_certified_bezier_cylinder_trim"
CONIC_CYLINDER_TRIM_ALGORITHM = "r4_certified_rational_conic_cylinder_trim"
ARC_CYLINDER_TRIM_ALGORITHM = "r4_certified_authored_arc_cylinder_trim"
NURBS_CYLINDER_TRIM_ALGORITHM = "r4_certified_nurbs_cylinder_trim"
ELLIPTIC_CYLINDER_TRIM_ALGORITHM = "r4_certified_elliptic_cylinder_trim"
GRAPH_CYLINDER_TRIM_ALGORITHM = "r4_certified_retained_graph_cylinder_trim"
CYLINDER_CURVE_TRIM_ALGORITHMS = (
    LINE_CYLINDER_TRIM_ALGORITHM, BEZIER_CYLINDER_TRIM_ALGORITHM, CONIC_CYLINDER_TRIM_ALGORITHM,
    ARC_CYLINDER_TRIM_ALGORITHM, NURBS_CYLINDER_TRIM_ALGORITHM, ELLIPTIC_CYLINDER_TRIM_ALGORITHM,
    GRAPH_CYLINDER_TRIM_ALGORITHM,
)
CONE_CURVE_TRIM_ALGORITHMS = tuple(
    value.replace("_cylinder_trim", "_cone_trim") for value in CYLINDER_CURVE_TRIM_ALGORITHMS
)


@dataclass(frozen=True, slots=True)
class CurveSupportRoot:
    parameter: Box
    point: tuple[Box, Box, Box]
    tangent: bool


class CurveFaceRootRefusal(GeometryError):
    """A curve/support result could not be completed without guessing."""


class CoincidentCurveSupport(CurveFaceRootRefusal):
    """The exact implicit polynomial vanishes on the entire finite curve."""


def support_curve_polynomial(numerator, weights, support):
    """Clear the positive curve denominator from the finite carrier equation."""
    from .r4_support_events import _radial

    origin, axis = exact_vector(support.origin), exact_vector(support.axis)
    norm_squared = exact_dot(axis, axis)
    if norm_squared == 0:
        raise CurveFaceRootRefusal("support axis is zero")
    if isinstance(support, Cone):
        if norm_squared != 1:
            raise CurveFaceRootRefusal("cone axis is not exactly unit")
        radius = Fraction(support.radius_start)
        slope = (Fraction(support.radius_end) - radius) / Fraction(support.height)
    else:
        radius, slope = Fraction(support.radius), Fraction(0)

    offsets = tuple(tuple(p-w*o for p, o in zip(row, origin, strict=True))
                    for row, w in zip(numerator, weights, strict=True))
    radial = tuple(_radial(row, axis, norm_squared) for row in offsets)
    radii = tuple(radius*w + slope*exact_dot(row, axis)
                  for row, w in zip(offsets, weights, strict=True))
    coefficients = [Fraction(0)] * (2*len(radial)-1)
    for i, first in enumerate(radial):
        for j, second in enumerate(radial):
            coefficients[i+j] += exact_dot(first, second) - radii[i]*radii[j]
    return tuple(coefficients)


def _exact_square_root(value):
    numerator = isqrt(value.numerator)
    denominator = isqrt(value.denominator)
    if numerator**2 == value.numerator and denominator**2 == value.denominator:
        return Fraction(numerator, denominator)
    return None


def _closed_unit_roots(a, b, c):
    if a == 0:
        if b:
            root = -c/b
            return ((Box(root, root),) if 0 <= root <= 1 else ()), False
        if c == 0:
            raise CoincidentCurveSupport("coincident ruling needs a certified parameter interval")
        return (), False
    if a < 0:
        a, b, c = -a, -b, -c
    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return (), False
    exact = _exact_square_root(discriminant)
    if exact is not None:
        roots = sorted({(-b-exact)/(2*a), (-b+exact)/(2*a)})
        return tuple(Box(t, t) for t in roots if 0 <= t <= 1), discriminant == 0

    for level in range(L_MAX + 1):
        bound = Canonical(level).sqrt(discriminant)
        candidates = (
            Box((-b-bound.hi)/(2*a), (-b-bound.lo)/(2*a)),
            Box((-b+bound.lo)/(2*a), (-b+bound.hi)/(2*a)),
        )
        admitted = tuple(box for box in candidates if box.hi >= 0 and box.lo <= 1)
        if any(box.lo < 0 or box.hi > 1 for box in admitted):
            continue
        if len(admitted) == 2 and admitted[0].hi >= admitted[1].lo:
            continue
        # Refining to the last level also bounds the approximate witness and
        # keeps the same enclosure across callers with different tolerances.
        if level == L_MAX:
            return admitted, False
    raise CurveFaceRootRefusal("root intervals do not separate the finite line or each other")


def ruled_line_roots(start, end, support):
    """Isolate the cylinder or cone carrier roots on a finite straight edge."""
    start, end = exact_vector(start), exact_vector(end)
    direction = tuple(last - first for first, last in zip(start, end, strict=True))
    if not any(direction):
        raise CurveFaceRootRefusal("zero-length line")
    c, b, a = support_curve_polynomial((start, direction), (Fraction(1), Fraction(0)), support)
    parameters, tangent = _closed_unit_roots(a, b, c)
    roots = []
    for parameter in parameters:
        point = tuple(
            Box(min(p + d*parameter.lo, p + d*parameter.hi),
                max(p + d*parameter.lo, p + d*parameter.hi))
            for p, d in zip(start, direction, strict=True)
        )
        roots.append(CurveSupportRoot(parameter, point, tangent))
    return tuple(roots)


cylinder_line_roots = ruled_line_roots


def ruled_bezier_roots(controls, support, spend, *, coefficients=None):
    """Isolate every root of the exact radial polynomial before trim classification."""
    from .r4_support_events import bezier_power

    if not 2 <= len(controls) <= 4:
        raise CurveFaceRootRefusal("ruled face query requires a Bezier of degree at most three")
    controls = tuple(map(exact_vector, controls))
    if coefficients is None:
        weights = (Fraction(1),) + (Fraction(0),)*(len(controls)-1)
        coefficients = support_curve_polynomial(bezier_power(controls), weights, support)
    engine = Canonical(L_MAX)

    def point_bounds(parameter):
        hull = tuple(tuple(map(engine.box, point)) for point in controls)
        while len(hull) > 1:
            hull = tuple(tuple(engine.add(a, engine.mul(parameter, engine.sub(b, a)))
                               for a, b in zip(p, q, strict=True))
                         for p, q in zip(hull, hull[1:]))
        return hull[0]

    return _finite_roots(coefficients, point_bounds, spend, "Bezier")


def ruled_conic_roots(curve, support, spend):
    """Clear the positive stereographic denominator before isolating the finite roots."""
    start, end = curve.domain
    step = end-start
    coefficients = _rational_support_polynomial(
        curve.center, curve.radial, curve.tangent, support,
        *_conic_polynomials(start,step),
    )
    engine = Canonical(L_MAX)

    def point_bounds(parameter):
        if parameter.lo == parameter.hi:
            return tuple(map(engine.box, curve.exact_point(parameter.lo)))
        low, high = sorted((start+step*parameter.lo, start+step*parameter.hi))
        station = Box(low, high)
        squared = engine.square(station)
        denominator = engine.add(1, squared)
        cosine = engine.div(engine.sub(1, squared), denominator)
        sine = engine.div(engine.mul(2, station), denominator)
        return tuple(engine.add(c, engine.add(engine.mul(cosine, r), engine.mul(sine, v)))
                     for c, r, v in zip(curve.center, curve.radial, curve.tangent, strict=True))

    return _finite_roots(coefficients, point_bounds, spend, "rational conic")


def _conic_polynomials(start, step):
    # In edge parameter u, the stereographic station is start+step*u.
    # For each power of u retain the coefficients of 1+s², 1-s², and 2s.
    weights = (1+start*start, 2*start*step, step*step)
    return weights, (2-weights[0], -weights[1], -weights[2]), (2*start, 2*step, 0)


def _rational_support_polynomial(center, radial, tangent, support, weights, cos_num, sin_num):
    numerator = tuple(
        tuple(w*c + v*r + h*t for c, r, t in zip(center, radial, tangent, strict=True))
        for w, v, h in zip(weights, cos_num, sin_num, strict=True)
    )
    return support_curve_polynomial(numerator, weights, support)


def _semicircle_phase(engine, scale, parameter):
    if parameter.hi == 0:
        return engine.box(0)
    if parameter.lo == 1:
        return engine.pi()
    # q is s/(1+s) for stereographic coordinate s, so use the reciprocal
    # atan near the antipode to keep a denominator bounded away from zero.
    opposite = engine.sub(1, parameter)
    scaled = engine.mul(scale, parameter)
    if parameter.lo > Fraction(1, 2):
        return engine.sub(engine.pi(), engine.mul(2, engine.atan(engine.div(opposite, scaled))))
    return engine.mul(2, engine.atan(engine.div(scaled, opposite)))


def _semicircle_roots(center, radial, tangent, normal_sq, limit, support, spend):
    coefficients = _rational_support_polynomial(
        center, radial, tangent, support,*_semicircle_polynomials(normal_sq,limit),
    )
    engine = Canonical(L_MAX)

    def point_bounds(parameter):
        chart = Box(limit*parameter.lo, limit*parameter.hi)
        cosine_base = engine.square(engine.sub(1, chart))
        sine_base = engine.mul(normal_sq, engine.square(chart))
        denominator = engine.add(cosine_base, sine_base)
        cosine = engine.div(engine.sub(cosine_base, sine_base), denominator)
        sine = engine.div(engine.mul(2, engine.mul(chart, engine.sub(1, chart))), denominator)
        return tuple(engine.add(c, engine.add(engine.mul(cosine, r), engine.mul(sine, v)))
                     for c, r, v in zip(center, radial, tangent, strict=True))

    return _finite_roots(coefficients, point_bounds, spend, "authored arc")


def _semicircle_polynomials(normal_sq, limit):
    # The chart reaches the opposite radial at q=1 with a positive
    # denominator (1-q)^2+|normal|^2*q^2. Its local domain is q=limit*u.
    squared = limit*limit
    return (1,-2*limit,(1+normal_sq)*squared), (1,-2*limit,(1-normal_sq)*squared), (0,2*limit,-2*squared)


def _arc_charts(circle, end):
    if circle is None:
        raise CurveFaceRootRefusal("an authored arc requires an exact circumcircle")
    center, radial, radius_sq, normal, normal_sq = circle
    tangent = exact_cross(normal, radial)
    end_radial = tuple(x-c for x, c in zip(exact_vector(end), center, strict=True))
    side = exact_dot(tangent, end_radial)
    projection = exact_dot(radial, end_radial)
    major = side < 0
    if side == 0:
        if projection != -radius_sq:
            raise CurveFaceRootRefusal("arc endpoints do not define a nonzero angular span")
        limit = Fraction(1)
    else:
        # For the second chart both radial and tangent are reversed.
        signed_projection = -projection if major else projection
        denominator = normal_sq*(radius_sq+signed_projection)
        limit = abs(side)/(denominator+abs(side))
    charts = ((radial, tangent, limit),)
    if major:
        charts = ((radial, tangent, Fraction(1)),
                  (tuple(-x for x in radial), tuple(-x for x in tangent), limit))
    return charts


def _arc_sweep(engine, scale, charts):
    phase = _semicircle_phase(engine,scale,engine.box(charts[-1][2]))
    return engine.add(engine.pi(),phase) if len(charts)==2 else phase


def ruled_arc_roots(circle, end, support, spend):
    """Find the finite roots of the exact authored arc, with angular edge parameters."""
    from .r4_support_events import _distinct_output_stations

    charts = _arc_charts(circle,end)
    center,_,radius_sq,_,normal_sq = circle
    engine = Canonical(L_MAX)
    try:
        scale = engine.sqrt(normal_sq)
        sweep = _arc_sweep(engine,scale,charts)
        length = engine.mul(engine.sqrt(radius_sq), sweep)
        roots = []
        for index, (ray, direction, last) in enumerate(charts):
            for root in _semicircle_roots(center, ray, direction, normal_sq, last, support, spend):
                if root.parameter.hi == 0:
                    if index:
                        # Both charts denote the same exact antipodal station.
                        continue
                    parameter = engine.box(0)
                elif index == len(charts)-1 and root.parameter.lo == 1:
                    parameter = engine.box(1)
                else:
                    chart = Box(last*root.parameter.lo, last*root.parameter.hi)
                    phase = _semicircle_phase(engine, scale, chart)
                    if index:
                        phase = engine.add(engine.pi(), phase)
                    parameter = engine.div(phase, sweep)
                roots.append(CurveSupportRoot(parameter, root.point, root.tangent))
    except _BudgetExhausted as error:
        raise CurveFaceRootRefusal("arc root position or angular parameter could not be enclosed") from error
    if any(first.parameter.hi >= second.parameter.lo for first, second in zip(roots, roots[1:])):
        raise CurveFaceRootRefusal("adjacent arc root parameters do not separate")
    _distinct_output_stations((root.parameter.lo, root.parameter.hi) for root in roots)
    return tuple(roots), length


def _finite_roots(coefficients, point_bounds, spend, family, *, output_parameters=True):
    from .r4_support_events import _distinct_output_stations, _value

    if not any(coefficients):
        raise CoincidentCurveSupport(f"coincident {family} needs a certified parameter interval")
    intervals = tuple((root.lower, root.upper) for root in isolate_real_roots(
        coefficients, interval=(0, 1), tolerance=Fraction(1, 2**100), cancellation_check=spend,
    ))
    if output_parameters:
        _distinct_output_stations(intervals)

    # The exact sign in each open cell distinguishes a tangency from a crossing,
    # including a stationary crossing whose first derivative vanishes.
    cells = zip((0, *(hi for _, hi in intervals)), (*(lo for lo, _ in intervals), 1), strict=True)
    signs = tuple(_value(coefficients, (a+b)/2) > 0 if a < b else None for a, b in cells)
    if any(sign is None for sign in signs[1:-1]):
        raise CurveFaceRootRefusal(f"adjacent {family} roots do not separate")

    roots = []
    for index, (lo, hi) in enumerate(intervals):
        spend()
        parameter = Box(lo, hi)
        tangent = signs[index] == signs[index+1]
        if lo == hi and (lo == 0 or lo == 1):
            # A chart endpoint may be an interior arc station. Its polynomial
            # multiplicity still distinguishes a crossing from a tangency.
            derivative, multiplicity = coefficients, 0
            while _value(derivative, lo) == 0:
                derivative = _derivative(derivative)
                multiplicity += 1
            tangent = multiplicity % 2 == 0
        roots.append(CurveSupportRoot(parameter, point_bounds(parameter), tangent))
    return tuple(roots)


def bezier_endpoint_window(controls, tolerance, extent):
    """Bound the endpoint window of a polynomial or positive-weight rational Bezier."""
    return curve_endpoint_window(bezier_length_bounds(controls), tolerance, extent)


def bezier_length_bounds(controls):
    controls = tuple(map(exact_vector, controls))
    engine = Canonical(L_MAX)

    def distance(first, second):
        return engine.sqrt(sum((b-a)**2 for a, b in zip(first, second, strict=True)))

    chord = distance(controls[0], controls[-1]).lo
    polygon = sum(distance(a, b).hi for a, b in zip(controls, controls[1:]))

    return Box(chord, polygon)


def curve_endpoint_window(curve_length, tolerance, extent):
    if curve_length.lo <= 0:
        raise CurveFaceRootRefusal("curve endpoint tolerance has no positive length bound")
    length = Fraction(tolerance.effective_length(extent))
    floor = Fraction(tolerance.parameter)
    return Box(max(floor, length/curve_length.hi), max(floor, length/curve_length.lo))


def root_endpoint(parameter, tolerance):
    """Prove the existing endpoint window test for a root enclosure."""
    window = tolerance if isinstance(tolerance, Box) else Box(Fraction(tolerance), Fraction(tolerance))
    if parameter.hi <= window.lo or parameter.lo >= 1-window.lo:
        return True
    if parameter.lo > window.hi and parameter.hi < 1-window.hi:
        return False
    raise CurveFaceRootRefusal("root enclosure crosses the endpoint window")


def _float_or_inf(value):
    try:
        return float(value)
    except OverflowError:                   # decision 102: beyond the binary range; the caller refuses typed
        return float("inf") if value > 0 else float("-inf")


def world_witness(enclosure, tolerance):
    """Round a certified world box and bound the resulting positional error."""
    point = tuple(_float_or_inf((component.lo + component.hi)/2) for component in enclosure)
    if not all(isfinite(value) for value in point):
        raise CurveFaceRootRefusal("curve root witness is not finite")
    error = sum(
        max(abs(Fraction(x) - component.lo), abs(Fraction(x) - component.hi))
        for x, component in zip(point, enclosure, strict=True)
    )
    output_error = _float_or_inf(error)
    if isfinite(output_error) and Fraction(output_error) < error:
        output_error = nextafter(output_error, float("inf"))
    if not isfinite(output_error) or output_error > tolerance:
        raise CurveFaceRootRefusal("curve root output rounding is wider than the length tolerance")
    return point, output_error


def root_witness(root, tolerance):
    point, output_error = world_witness(root.point, tolerance)
    parameter = float((root.parameter.lo + root.parameter.hi)/2)
    return parameter, point, output_error
