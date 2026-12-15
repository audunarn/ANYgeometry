"""Certified stored-curve cylinder incidence and finite support roots."""

from fractions import Fraction
from math import ceil, comb, floor

from .analytic_roots import isolate_real_roots
from .errors import GeometryError
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact_dot, exact_vector
from .r4_trim_membership import trim_membership_enabled


class R4SupportRefusal(GeometryError):
    """Support incidence or a finite event could not be certified."""


def _radial(vector, axis, norm_squared):
    axial = exact_dot(vector, axis)/norm_squared
    return tuple(value-axial*basis for value, basis in zip(vector, axis, strict=True))


def _radial_data(support):
    axis = exact_vector(support.axis)
    norm_squared = exact_dot(axis, axis)
    if norm_squared == 0:
        raise R4SupportRefusal("zero cylinder axis")
    return exact_vector(support.origin), axis, norm_squared, Fraction(support.radius)


def _radial_point(point, origin, axis, norm_squared):
    return _radial(tuple(x-o for x, o in zip(exact_vector(point), origin, strict=True)), axis, norm_squared)


def bezier_power(controls):
    degree = len(controls)-1
    return tuple(
        tuple(
            comb(degree, k)*sum((-1)**(k-j)*comb(k, j)*controls[j][i] for j in range(k+1))
            for i in range(3)
        )
        for k in range(degree+1)
    )


def _power_coefficients(controls, radius):
    power = bezier_power(controls)
    coefficients = [Fraction(0)]*(2*len(power)-1)
    coefficients[0] = -radius**2
    for i, a in enumerate(power):
        for j, b in enumerate(power):
            coefficients[i+j] += exact_dot(a, b)
    return tuple(coefficients)


def _harmonic_coefficients(curve, origin, axis, norm_squared, radius):
    offset = _radial_point(curve.center, origin, axis, norm_squared)
    cosine = _radial(exact_vector(curve.u_vector), axis, norm_squared)
    sine = _radial(exact_vector(curve.v_vector), axis, norm_squared)
    c2 = exact_dot(cosine, cosine)
    s2 = exact_dot(sine, sine)
    return (
        exact_dot(offset, offset)+(c2+s2)/2-radius**2,
        2*exact_dot(offset, cosine),
        2*exact_dot(offset, sine),
        (c2-s2)/2,
        exact_dot(cosine, sine),
    )


def _check_callback(check):
    check()
    return False


def _value(coefficients, parameter):
    total = Fraction(0)
    for coefficient in reversed(coefficients):
        total = total*parameter+coefficient
    return total


def _distinct_output_stations(intervals):
    """Keep finite roots distinct when crossing the binary64 station interface."""
    stations = []
    for lo, hi in intervals:
        parameter = float((lo+hi)/2)
        if stations and parameter <= stations[-1]:
            raise R4SupportRefusal("distinct cylinder roots share an output station")
        if (parameter == 0 and hi != 0) or (parameter == 1 and lo != 1):
            raise R4SupportRefusal("cannot certify a cylinder root at the output endpoint")
        stations.append(parameter)
    return tuple(stations)


def finite_exact(value, what):
    """Decision 102: the exact value of a caller-supplied finite number; inf, NaN or a value beyond the binary range
    refuses typed (Fraction raised OverflowError/ValueError, float() of a huge int OverflowError)."""
    try:
        result = Fraction(value)
        float(result)
    except (OverflowError, ValueError, TypeError):
        raise R4SupportRefusal(f"{what} must be finite") from None
    return result


ADMITTED_MAGNITUDE = 2**128        # owner decision 104: as material_arrangement._MAGNITUDE_RANGE
ADMITTED_ANGLE = 2**20


def _admitted(value, limit):
    from numbers import Real

    if not isinstance(value, Real) or isinstance(value, bool):    # no strings ("1e-12"), bools or None
        return False
    try:
        return abs(Fraction(value)) <= limit
    except (OverflowError, ValueError, TypeError):
        return False


def _admission_fields(surface):
    from .surfaces import Cone, Cylinder, Plane

    if isinstance(surface, Plane):                      # subclasses too (Codex r2)
        return ("origin", "u_vector", "v_vector"), (), ()
    if isinstance(surface, Cylinder):
        return ("origin", "axis", "radial_direction"), ("radius", "height"), ("start_angle", "sweep_angle")
    if isinstance(surface, Cone):
        return (("origin", "axis", "radial_direction"), ("radius_start", "radius_end", "height"),
                ("start_angle", "sweep_angle"))
    return (), (), ()


def admit_r4_inputs(surfaces=(), tolerance=None, *, what="R4 support", with_tolerance=True):
    """Owner decision 104: the one admission check of the R4 public entry points.

    Active only while an R4 context (angular patch or trim membership) is on; otherwise a no-op, so contexts-off
    results are unchanged. Every coordinate, length and radius of a Plane, Cylinder or Cone support must be finite with
    magnitude <= 2**128, every native angle finite with magnitude <= 2**20, and the tolerance (unless
    ``with_tolerance=False``, for entries that take none) a finite real number (not a bool, string or None) with
    0 <= tolerance <= 2**128.
    Comparisons are exact (a 10**400 int is refused, not rounded). Anything else is a typed
    ``R4SupportRefusal`` before any decision site runs.
    """
    from .r4_angular_patch import angular_patch_enabled

    if not (angular_patch_enabled() or trim_membership_enabled()):
        return
    for surface in surfaces:
        vectors, lengths, angles = _admission_fields(surface)
        for name in vectors:
            try:
                values = tuple(getattr(surface, name))
            except TypeError:
                values = (None,)
            if not all(_admitted(value, ADMITTED_MAGNITUDE) for value in values):
                raise R4SupportRefusal(f"R4 input admission: {what} {name} must be finite with magnitude <= 2**128")
        for name in lengths:
            if not _admitted(getattr(surface, name), ADMITTED_MAGNITUDE):
                raise R4SupportRefusal(f"R4 input admission: {what} {name} must be finite with magnitude <= 2**128")
        for name in angles:
            if not _admitted(getattr(surface, name), ADMITTED_ANGLE):
                raise R4SupportRefusal(f"R4 input admission: {what} {name} must be finite with magnitude <= 2**20")
    # Zero stays admitted: the exact routes decide it (or refuse it typed) as before; ten ordinary R4 tests use it.
    if with_tolerance and not (_admitted(tolerance, ADMITTED_MAGNITUDE) and Fraction(tolerance) >= 0):
        raise R4SupportRefusal(f"R4 input admission: {what} tolerance must be finite and nonnegative with "
                               "magnitude <= 2**128")


def require_representable_arc(center, u_vector, v_vector):
    """Decision 102: per coordinate s = |c|+|x|+|y| bounds |c + x cos + y sin|. An EllipticArc's evaluate() stays below
    s, derivative() below |sweep|(|x|+|y|) <= tau*s and bounds() below s(1+16eps) plus one ulp, so 8s finite keeps
    all three finite. Refuses typed otherwise (Codex r3/r4: radius float_info.max gave infinite bounds)."""
    from math import isfinite

    if not all(isfinite(8.0*(abs(c)+abs(x)+abs(y))) for c, x, y in zip(center, u_vector, v_vector, strict=True)):
        raise R4SupportRefusal("nonfinite plane/cylinder output")


def _exact_tolerance(tolerance):
    """The exact band tolerance; decision 102: a nonfinite tolerance refuses typed (Fraction raised Overflow/ValueError)."""
    try:
        return Fraction(tolerance)
    except (OverflowError, ValueError):
        raise R4SupportRefusal("support band tolerance must be finite") from None


def _outside_band_polynomial(controls, support, tolerance, check):
    """Return the radial polynomial, or None for a certified in-band curve."""
    check()
    origin, axis, norm, radius = _radial_data(support)
    radial = tuple(_radial_point(point, origin, axis, norm) for point in controls)
    if len(radial) > 4:
        raise R4SupportRefusal("member support polynomial degree exceeds the admitted cubic")
    coefficients = _power_coefficients(radial, radius)
    threshold = _exact_tolerance(tolerance)*(2*radius+_exact_tolerance(tolerance))
    if sum(map(abs, coefficients)) <= threshold:
        return None

    # The global polynomial absolute-sum bound may be loose because of
    # coefficient cancellation. In Bernstein form the convex hull is local.
    degree = len(coefficients)-1
    initial = tuple(sum(coefficients[k]*Fraction(comb(i, k), comb(degree, k))
                        for k in range(i+1)) for i in range(degree+1))
    pending = [(0, initial)]
    outside = any(abs(_value(coefficients, Fraction(i, 16))) > threshold for i in range(17))
    unresolved = False
    while pending and not outside:
        depth, values = pending.pop()
        check()
        if max(abs(value) for value in values) <= threshold:
            continue
        if abs(values[0]) > threshold or abs(values[-1]) > threshold:
            outside = True
            break
        if depth == 8:
            unresolved = True
            continue
        levels = [values]
        while len(levels[-1]) > 1:
            levels.append(tuple((x+y)/2 for x, y in zip(levels[-1], levels[-1][1:])))
        pending.append((depth+1, tuple(row[-1] for row in reversed(levels))))
        pending.append((depth+1, tuple(row[0] for row in levels)))
    if not outside:
        if unresolved:
            raise R4SupportRefusal("polynomial support range straddles the implicit tolerance")
        return None
    return coefficients


def polynomial_support_roots(controls, support, tolerance, check):
    """Decide the implicit support band before returning a finite root set."""
    admit_r4_inputs((support,), tolerance, what="member support")          # decision 104
    coefficients = _outside_band_polynomial(controls, support, tolerance, check)
    if coefficients is None:
        return None
    return _distinct_output_stations(
        (root.lower, root.upper)
        for root in isolate_real_roots(coefficients, interval=(0, 1),
                                       tolerance=Fraction(1, 2**100),
                                       cancellation_check=lambda: _check_callback(check))
    )


def line_member_face_hits(curve, domain, tolerance, check, *, include_root=False):
    """Classify source line roots on finite material before creating output stations."""
    admit_r4_inputs((domain.support,), tolerance, what="member face")     # decision 104 (Codex r2)
    from ._r4_curve_face import cylinder_line_roots

    if _outside_band_polynomial((curve.start, curve.end), domain.support, tolerance, check) is None:
        return None
    roots = cylinder_line_roots(curve.start, curve.end, domain.support)
    return _classify_member_face_roots(roots, domain, tolerance, check, include_root=include_root)


def bezier_member_face_hits(curve, domain, tolerance, check):
    """Keep the exact Bezier support equation through the material decision."""
    admit_r4_inputs((domain.support,), tolerance, what="member face")     # decision 104 (Codex r2)
    from ._r4_curve_face import ruled_bezier_roots

    coefficients = _outside_band_polynomial(curve.controls, domain.support, tolerance, check)
    if coefficients is None:
        return None
    roots = ruled_bezier_roots(curve.controls, domain.support, lambda: _check_callback(check),
                              coefficients=coefficients)
    return _classify_member_face_roots(roots, domain, tolerance, check, include_root=True)



def arc_member_face_hits(curve, domain, tolerance, check, *, arc_vertices=None):
    roots = arc_member_roots(curve, domain.support, tolerance, check, arc_vertices=arc_vertices)
    if roots is None:
        return None
    return _classify_member_face_roots(roots, domain, tolerance, check, include_root=True)


def _classify_member_face_roots(roots, domain, tolerance, check, *, include_root):
    from ._r4_curve_face import world_witness
    from .r4_trim_membership import classify_point

    if not roots:
        return ()
    certificate = domain._r4_trim_certificate()
    if certificate is None:
        raise R4SupportRefusal("member/cylinder roots require a certified material trim")
    states = []
    for root in roots:
        check()
        states.append(classify_point(certificate, root.point, tolerance).state)
    stations = _distinct_output_stations((r.parameter.lo, r.parameter.hi) for r in roots)
    return tuple((station, world_witness(root.point, tolerance)[0]) + ((root, state) if include_root else ())
                 for root, station, state in zip(roots, stations, states, strict=True)
                 if state in ("Interior", "Boundary"))


def _harmonic_band(coefficients, start, end, threshold, check):
    if sum(map(abs, coefficients)) <= threshold:
        return True
    c0, c1, s1, c2, s2 = coefficients
    derivative = abs(c1)+abs(s1)+2*(abs(c2)+abs(s2))
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            for count in (16, 32, 64):
                step = (end-start)/count
                upper = Fraction(0)
                for i in range(count+1):
                    check()
                    angle = start+i*step
                    sine, cosine = engine.sincos(angle)
                    sine2, cosine2 = engine.sincos(2*angle)
                    value = engine.add(c0, engine.add(
                        engine.add(engine.mul(c1, cosine), engine.mul(s1, sine)),
                        engine.add(engine.mul(c2, cosine2), engine.mul(s2, sine2)),
                    ))
                    if value.lo > threshold or value.hi < -threshold:
                        return False
                    upper = max(upper, abs(value.lo), abs(value.hi))
                if upper+derivative*step/2 <= threshold:
                    return True
        except _BudgetExhausted:
            continue
    raise R4SupportRefusal("arc support enclosure straddles the implicit tolerance")


def lifted_harmonic_roots(coefficients, start, sweep, check):
    """Enclose every distinct finite angular event of a second harmonic."""
    start, sweep = Fraction(start), Fraction(sweep)
    if not sweep:
        raise R4SupportRefusal("zero angular span")
    c0, c1, s1, c2, s2 = coefficients
    polynomial = (c0+c1+c2, 2*s1+4*s2, 2*c0-6*c2, 2*s1-4*s2, c0-c1+c2)
    if not any(polynomial):
        raise R4SupportRefusal("coincident harmonic constraint has no finite root set")
    roots = isolate_real_roots(polynomial, tolerance=Fraction(1, 2**112),
                               cancellation_check=lambda: _check_callback(check))
    lower, upper = sorted((start, start+sweep))
    for level in range(L_MAX+1):
        check()
        engine = Canonical(level)
        try:
            pi = engine.pi()
            tau = engine.mul(pi, 2)
            principal = [
                Box(Fraction(0), Fraction(0)) if root.lower == root.upper == 0 else
                engine.mul(engine.atan(Box(root.lower, root.upper)), 2)
                for root in roots
            ]
            if polynomial[-1] == 0:
                principal.append(pi)
            finite = []
            undecidable = False
            for angle in principal:
                turns_low = floor(engine.div(engine.sub(lower, angle), tau).lo)
                turns_high = ceil(engine.div(engine.sub(upper, angle), tau).hi)
                if turns_high-turns_low > 8:
                    raise R4SupportRefusal("angular event lift exceeds the finite turn budget")
                for turn in range(turns_low, turns_high+1):
                    check()
                    event = engine.add(angle, engine.mul(turn, tau))
                    if event.hi < lower or event.lo > upper:
                        continue
                    if event.lo < lower or event.hi > upper:
                        undecidable = True
                        continue
                    a, b = sorted(((event.lo-start)/sweep, (event.hi-start)/sweep))
                    finite.append(Box(a, b))
            finite.sort(key=lambda interval: interval.lo)
            if not undecidable and all(a.hi < b.lo for a, b in zip(finite, finite[1:])):
                return tuple(finite)
        except _BudgetExhausted:
            continue
    raise R4SupportRefusal("angular root lifts or finite endpoints do not separate")


def arc_support_roots(curve, support, tolerance, check):
    admit_r4_inputs((support,), tolerance, what="member support")          # decision 104
    check()
    origin, axis, norm, radius = _radial_data(support)
    coefficients = _harmonic_coefficients(curve, origin, axis, norm, radius)
    start, sweep = Fraction(curve.start_angle), Fraction(curve.sweep_angle)
    lower, upper = sorted((start, start+sweep))
    threshold = _exact_tolerance(tolerance)*(2*radius+_exact_tolerance(tolerance))
    if _harmonic_band(coefficients, lower, upper, threshold, check):
        return None
    return _distinct_output_stations((root.lo, root.hi)
                 for root in lifted_harmonic_roots(coefficients, start, sweep, check))



def _violates_polynomial_band(coefficients, check, *, interval=(0, 1)):
    """Determine whether a polynomial is negative on the enclosed interval."""
    low, high = interval
    if _value(coefficients, low) < 0 or _value(coefficients, high) < 0:
        return True
    if not any(coefficients):
        return False
    roots = tuple(isolate_real_roots(
        coefficients, interval=interval, tolerance=Fraction(1, 2**100),
        cancellation_check=lambda: _check_callback(check),
    ))
    # Signs are constant between distinct roots, and zero at every root.
    for left, right in zip((low, *(root.upper for root in roots)),
                           (*(root.lower for root in roots), high), strict=True):
        check()
        if left > right:
            raise R4SupportRefusal("arc support band roots do not separate")
        if left < right and _value(coefficients, (Fraction(left)+Fraction(right))/2) < 0:
            return True
        if left == right:
            # A shared enclosure endpoint lies in the gap unless it is itself
            # a root; then each gap next to it takes the exact one-sided sign
            # there, so a negative run between it and the next root is seen.
            value = _value(coefficients, left)
            if value < 0 or value == 0 and _negative_beside_root(coefficients, Fraction(left), low, high):
                return True
    return False


def _negative_beside_root(coefficients, root, low, high):
    """Whether the polynomial is negative just left or right of its exact root inside [low, high]."""
    derivative, order = tuple(coefficients), 0
    while True:
        derivative, order = tuple(i*derivative[i] for i in range(1, len(derivative))), order+1
        if not derivative:
            return False  # Unreachable for a nonzero polynomial.
        value = _value(derivative, root)
        if value:
            break
    # Near the root p(root+h) has the sign of value*h**order.
    right = value < 0
    left = (value < 0) == (order % 2 == 0)
    return root < high and right or root > low and left


def _authored_arc_is_in_band(circle, end, support, threshold, check):
    from ._r4_curve_face import _arc_charts, _rational_support_polynomial, _semicircle_polynomials

    center, _, _, _, normal_sq = circle
    for radial, tangent, limit in _arc_charts(circle, end):
        check()
        weights, cosine, sine = _semicircle_polynomials(normal_sq, limit)
        residual = _rational_support_polynomial(center, radial, tangent, support, weights, cosine, sine)
        # The positive chart denominator D leaves the band inequalities
        # equivalent to threshold*D**2 + P >= 0 and threshold*D**2 - P >= 0.
        bound = [Fraction(0)] * len(residual)
        for i, left in enumerate(weights):
            for j, right in enumerate(weights):
                bound[i+j] += threshold*left*right
        if any(_violates_polynomial_band(
                tuple(limit + sign*value for limit, value in zip(bound, residual, strict=True)), check)
               for sign in (-1, 1)):
            return False
    return True


def arc_member_roots(curve, support, tolerance, check, *, arc_vertices=None):
    """Preserve the carrier's finite root enclosures after the support-band decision."""
    from .surfaces import Cone

    if not trim_membership_enabled():
        raise GeometryError("arc member roots require active R4 trim membership")
    admit_r4_inputs((support,), tolerance, what="member support")              # decision 104
    check()
    if type(support) is Cone:
        return _cone_arc_member_roots(curve, support, tolerance, check, arc_vertices)
    origin, axis, norm, radius = _radial_data(support)
    threshold = _exact_tolerance(tolerance)*(2*radius+_exact_tolerance(tolerance))
    if arc_vertices is None:
        from .r4_elliptic_curve import elliptic_carrier_roots

        coefficients = _harmonic_coefficients(curve, origin, axis, norm, radius)
        start = Fraction(curve.start_angle)
        end = start + Fraction(curve.sweep_angle)
        if _harmonic_band(coefficients, *sorted((start, end)), threshold, check):
            return None
        return elliptic_carrier_roots(curve, support, lambda: _check_callback(check))

    from ._r4_curve_face import ruled_arc_roots
    from .curved_intersections import _exact_circumcircle

    circle = _exact_circumcircle(arc_vertices)
    if circle is None:
        raise R4SupportRefusal("authored member arc has no exact supporting circle")
    end = arc_vertices[-1]
    if _authored_arc_is_in_band(circle, end, support, threshold, check):
        return None
    roots, _length = ruled_arc_roots(circle, end, support, lambda: _check_callback(check))
    return roots



def _cone_band_polynomial(numerator, weights, support, tolerance):
    from ._r4_curve_face import support_curve_polynomial
    from .quadric_events import _polynomial_mul

    residual = support_curve_polynomial(numerator, weights, support)
    slope = (Fraction(support.radius_end) - Fraction(support.radius_start))/Fraction(support.height)
    axis = exact_vector(support.axis)
    origin_station = exact_dot(exact_vector(support.origin), axis)
    radii = tuple(Fraction(support.radius_start)*w + slope*(exact_dot(coef, axis)-w*origin_station)
                  for coef,w in zip(numerator, weights, strict=True))
    # In homogeneous coordinates F = P / D**2 and the gradient norm
    # squared is 4*(P + (1 + slope**2)*R**2) / D**2. A positive D gives
    # the same support band when we clear the common factor D**4.
    radius_squared = _polynomial_mul(radii, radii)
    gradient = tuple(4*(value + (1+slope*slope)*radius)
                     for value,radius in zip(residual, radius_squared, strict=True))
    gradient = _polynomial_mul(_polynomial_mul(weights, weights), gradient)
    squared = _polynomial_mul(residual, residual)
    scale = _exact_tolerance(tolerance)**2
    band = tuple(scale*bound-value for bound,value in zip(gradient,squared,strict=True))
    return residual, band


def _cone_arc_member_roots(curve, support, tolerance, check, arc_vertices):
    from ._r4_curve_face import _arc_charts, _semicircle_polynomials, ruled_arc_roots
    from .curved_intersections import _exact_circumcircle
    from .r4_coincident_curve import _rational_chart
    from .r4_elliptic_curve import _slabs, elliptic_carrier_roots

    if arc_vertices is not None:
        circle = _exact_circumcircle(arc_vertices)
        if circle is None:
            raise R4SupportRefusal("authored member arc has no exact supporting circle")
        center, _, _, _, normal_sq = circle
        end = arc_vertices[-1]
        for radial, tangent, limit in _arc_charts(circle, end):
            check()
            chart = _rational_chart(center, radial, tangent, *_semicircle_polynomials(normal_sq, limit))
            _, band = _cone_band_polynomial(chart.numerator, chart.denominator, support, tolerance)
            if _violates_polynomial_band(band, check):
                roots, _length = ruled_arc_roots(circle, end, support, lambda: _check_callback(check))
                return roots
        return None

    start = Fraction(curve.start_angle)
    end = start + Fraction(curve.sweep_angle)
    engine = Canonical(L_MAX)
    uncertain = False
    try:
        for slab, _, _, _ in _slabs(engine, curve, *sorted((start, end))):
            check()
            chart = slab.chart
            _, band = _cone_band_polynomial(chart.numerator, chart.denominator, support, tolerance)
            outer = (slab.first.lo, slab.last.hi)
            if not _violates_polynomial_band(band, check, interval=outer):
                continue
            inner = (slab.first.hi, slab.last.lo)
            if outer == inner or _violates_polynomial_band(band, check, interval=inner):
                return elliptic_carrier_roots(curve, support, lambda: _check_callback(check))
            uncertain = True
    except _BudgetExhausted as error:
        raise R4SupportRefusal("elliptic cone member span could not be enclosed") from error
    if uncertain:
        raise R4SupportRefusal("elliptic cone support band straddles a native endpoint")
    return None


def cone_polynomial_member_face_hits(curve, domain, tolerance, check):
    """Classify finite line or Bezier contacts on an authored cone."""
    admit_r4_inputs((domain.support,), tolerance, what="member face")         # decision 104 (Codex r2)
    from ._r4_curve_face import ruled_bezier_roots, ruled_line_roots
    from .arrangement_geometry import LinePath

    if not trim_membership_enabled():
        raise GeometryError("cone member roots require active R4 trim membership")
    certificate = domain._r4_trim_certificate()
    support = certificate.support
    line = type(curve) is LinePath
    controls = (curve.start, curve.end) if line else curve.controls
    power = bezier_power(tuple(map(exact_vector, controls)))
    weights = (Fraction(1),) + (Fraction(0),)*(len(power)-1)
    residual, band = _cone_band_polynomial(power, weights, support, tolerance)
    check()
    if not _violates_polynomial_band(band, check):
        return None
    roots = (ruled_line_roots(*controls, support) if line else
             ruled_bezier_roots(controls, support, lambda: _check_callback(check), coefficients=residual))
    return _classify_member_face_roots(roots, domain, tolerance, check, include_root=True)
