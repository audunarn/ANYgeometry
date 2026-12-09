"""Certified enclosures for linear cylinder-cylinder branch charts."""

from .exact_predicates import Box, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .quadric_curves import IDENTITY
from .r4_oblique_cone_section import section_sincos


def definition(curve):
    """Bind the stored chart to the axis-line distance equation of the other cylinder.

    If C = A cross B and N = (P(theta) - O2) dot C, then the axial
    displacement from closest approach is sqrt(B dot B) * sqrt(r2^2 * C dot C - N^2)
    / (C dot C). Using the axis line avoids assuming its stored length is exactly one.
    """
    if curve.parameterization != "linear" or curve.transform != IDENTITY:
        raise _BudgetExhausted()
    first, second = curve.first, curve.second
    origin, other_origin = exact_vector(first.origin), exact_vector(second.origin)
    axis, other_axis = exact_vector(first.axis), exact_vector(second.axis)
    radial = exact_vector(first.radial_direction)
    transverse = exact_cross(axis, radial)
    cross = exact_cross(axis, other_axis)
    cross2, other2 = exact_dot(cross, cross), exact_dot(other_axis, other_axis)
    if not cross2:
        raise _BudgetExhausted()
    r = exact(first.radius)
    u, v = tuple(tuple(r*x for x in vec) for vec in (radial, transverse))
    offset = tuple(x-y for x, y in zip(origin, other_origin, strict=True))
    vectors = offset, u, v
    center = tuple(-exact_dot(exact_cross(vec, other_axis), cross)/cross2 for vec in vectors)
    normal = tuple(exact_dot(vec, cross) for vec in vectors)
    return (origin, u, v, axis), center, normal, exact(second.radius)**2*cross2, other2/cross2**2


def _trig(engine, theta):
    middle = (theta.lo+theta.hi)/2
    radius = (theta.hi-theta.lo)/2
    return tuple(Box(max(-1, value.lo-radius), min(1, value.hi+radius))
                 for value in section_sincos(engine, engine.box(middle)))


def _sinusoid(engine, coefficients, sine, cosine):
    constant, c, s = coefficients
    return engine.add(constant, engine.add(engine.mul(c, cosine), engine.mul(s, sine)))


def _trig_jet(engine, coefficients, sine, cosine, order):
    value = _sinusoid(engine, coefficients, sine, cosine)
    if order == 0:
        return (value,)
    constant, c, s = coefficients
    rate = _sinusoid(engine, (0, s, -c), sine, cosine)
    return (value, rate, engine.sub(constant, value))[:order+1]


def _radical(engine, normal, reach, sine, cosine, order, side):
    n0, nc, ns = normal
    if n0 == 0 and nc*nc+ns*ns == reach:
        # At both exact double nodes, avoid subtracting two nearly equal squares.
        q = _trig_jet(engine, (0, -ns, nc), sine, cosine, order)
        x = q[0]
        if order == 0:
            return (Box(0 if x.lo <= 0 <= x.hi else min(abs(x.lo), abs(x.hi)),
                        max(abs(x.lo), abs(x.hi))),)
        sign = 1 if x.lo > 0 else -1 if x.hi < 0 else 0
        if not sign and side and x.lo == x.hi == 0:
            slope = engine.mul(side, q[1])
            sign = 1 if slope.lo > 0 else -1 if slope.hi < 0 else 0
        if not sign:
            raise _BudgetExhausted()
        return tuple(engine.mul(sign, value) for value in q)
    n = _trig_jet(engine, normal, sine, cosine, order)
    margin = engine.sub(reach, engine.square(n[0]))
    if margin.lo <= 0:
        raise _BudgetExhausted()
    root = engine.sqrt(margin)
    if order == 0:
        return (root,)
    rate = engine.div(engine.neg(engine.mul(n[0], n[1])), root)
    if order == 1:
        return root, rate
    second = engine.neg(engine.add(engine.square(n[1]), engine.mul(n[0], n[2])))
    return root, rate, engine.div(engine.sub(second, engine.square(rate)), root)


def _axial(engine, bound, sine, cosine, branch, order, side=0):
    _, center, normal, reach, factor = bound
    scale = engine.mul(branch, engine.sqrt(factor))
    shift = _trig_jet(engine, center, sine, cosine, order)
    radical = _radical(engine, normal, reach, sine, cosine, order, side)
    return tuple(engine.add(a, engine.mul(scale, b)) for a, b in zip(shift, radical, strict=True))


def axial_range(engine, bound, branch, theta):
    return _axial(engine, bound, *_trig(engine, theta), branch, 0)[0]


def world_range(engine, bound, branch, theta):
    sine, cosine = _trig(engine, theta)
    z, = _axial(engine, bound, sine, cosine, branch, 0)
    origin, u, v, axis = bound[0]
    return tuple(engine.add(_sinusoid(engine, (o, x, y), sine, cosine), engine.mul(a, z))
                 for o, x, y, a in zip(origin, u, v, axis, strict=True))


def station_jet(engine, curve, parameter, *, order=1):
    bound = definition(curve)
    origin, u, v, axis = bound[0]
    start, sweep = map(exact, (curve.start_angle, curve.sweep_angle))
    sine, cosine = section_sincos(engine, engine.box(start+sweep*parameter))
    # Derivatives of |q| at an exact double endpoint are one-sided.
    side = (sweep > 0)-(sweep < 0)
    side = side if parameter == 0 else -side if parameter == 1 else 0
    axial = _axial(engine, bound, sine, cosine, curve.branch, order, side)
    coordinates = tuple(_trig_jet(engine, (o, x, y), sine, cosine, order)
                        for o, x, y in zip(origin, u, v, strict=True))
    return tuple(tuple(engine.mul(sweep**degree, engine.add(values[degree], engine.mul(a, axial[degree])))
                       for values, a in zip(coordinates, axis, strict=True)) for degree in range(order+1))
