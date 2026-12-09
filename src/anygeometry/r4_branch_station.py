"""Exact enclosures of the stored polynomial ruled/quadric branch."""

from .analytic_roots import _derivative, _value
from .branch_algebra import _exact_taylor
from .errors import GeometryError
from .exact_predicates import Box, _BudgetExhausted, exact, exact_vector
from .r4_oblique_cone_section import section_sincos
from .r4_trim_membership import _linear


def _evaluate(engine, coefficients, value):
    if value.lo != value.hi:
        center = (value.lo+value.hi)/2
        coefficients = _exact_taylor(coefficients, center)
        value = engine.box(value.lo-center, value.hi-center)
    result = engine.box(0)
    for coefficient in reversed(coefficients):
        result = engine.add(coefficient, engine.mul(result, value))
    return result


def _compose(engine, coefficients, value, rates, order):
    result = [_evaluate(engine, coefficients, value)]
    if order:
        first = _evaluate(engine, _derivative(coefficients), value)
        result.append(engine.mul(first, rates[0]))
        if order == 2:
            second = _evaluate(engine, _derivative(_derivative(coefficients)), value)
            result.append(engine.add(engine.mul(second, engine.square(rates[0])), engine.mul(first, rates[1])))
    return tuple(result)


def _chart(engine, curve, parameter, fold_side=None):
    start, sweep = exact(curve.start), exact(curve.sweep)
    mode = curve.parameterization
    zero = engine.box(0)
    if mode == "linear":
        return engine.add(start, engine.mul(sweep, parameter)), (engine.box(sweep), zero), None
    if mode == "left_square":
        easing, velocity, acceleration, anchor, extent = parameter, engine.box(1), zero, start, sweep
    elif mode == "right_square":
        easing, velocity, acceleration, anchor, extent = engine.sub(1, parameter), engine.box(-1), zero, start+sweep, -sweep
    else:
        def trig(value):
            if value == 0:
                return engine.box(0), engine.box(1)
            if value == 1:
                return engine.box(1), engine.box(0)
            return section_sincos(engine, engine.mul(value/2, engine.pi()))

        first, last = trig(parameter.lo), trig(parameter.hi)
        sine, cosine = Box(first[0].lo, last[0].hi), Box(last[1].lo, first[1].hi)
        omega = engine.div(engine.pi(), 2)
        left = parameter.hi <= .5 if fold_side is None else fold_side == 0
        if left:
            easing, velocity, anchor, extent = sine, engine.mul(omega, cosine), start, sweep
        else:
            easing, velocity, anchor, extent = cosine, engine.neg(engine.mul(omega, sine)), start+sweep, -sweep
        acceleration = engine.neg(engine.mul(engine.square(omega), easing))
    mapped = engine.add(anchor, engine.mul(extent, engine.square(easing)))
    rates = (engine.mul(2*extent, engine.mul(easing, velocity)),
             engine.mul(2*extent, engine.add(engine.square(velocity), engine.mul(easing, acceleration))))
    return mapped, rates, (easing, velocity, acceleration, anchor, extent)


def _sqrt_jet(engine, data, order):
    value = data[0]
    if not order:
        if value.hi < 0:
            raise _BudgetExhausted()
        return (engine.sqrt(value),)
    if value.lo <= 0:
        raise _BudgetExhausted()
    root = engine.sqrt(value)
    denominator = engine.mul(2, root)
    rate = engine.div(data[1], denominator)
    if order == 1:
        return root, rate
    return root, rate, engine.div(engine.sub(data[2], engine.mul(2, engine.square(rate))), denominator)


def _ruling_jet(engine, curve, plan, value, rates, fold, order):
    b, c = (_compose(engine, factors, value, rates, order) for factors in (plan.B, plan.C))
    if plan.linear:
        if curve.branch != 1:
            raise GeometryError("linear polynomial sections have one branch")
        root = engine.div(engine.neg(c[0]), b[0])
        if not order:
            return (root,)
        speed = engine.div(engine.neg(engine.add(c[1], engine.mul(b[1], root))), b[0])
        if order == 1:
            return root, speed
        second = engine.add(c[2], engine.add(engine.mul(b[2], root), engine.mul(2, engine.mul(b[1], speed))))
        return root, speed, engine.div(engine.neg(second), b[0])

    if fold is None:
        radical = _sqrt_jet(engine, _compose(engine, plan.disc, value, rates, order), order)
    else:
        easing, velocity, acceleration, anchor, extent = fold
        # The stored fold evaluates sqrt(D(t) - D(anchor)). Divide out the
        # anchored factor first, including at t=anchor, to keep its finite jet.
        coefficients = tuple(extent*x for x in _exact_taylor(plan.disc, anchor)[1:])
        h = _compose(engine, coefficients, engine.sub(value, anchor), rates, order)
        square_root = _sqrt_jet(engine, h, order)
        radical = [engine.mul(easing, square_root[0])]
        if order:
            radical.append(engine.add(engine.mul(velocity, square_root[0]), engine.mul(easing, square_root[1])))
        if order == 2:
            radical.append(engine.add(engine.mul(acceleration, square_root[0]),
                                      engine.add(engine.mul(2, engine.mul(velocity, square_root[1])),
                                                 engine.mul(easing, square_root[2]))))
    return tuple(engine.div(engine.sub(engine.mul(curve.branch, a), denominator), 2*plan.A[0])
                 for a, denominator in zip(radical, b, strict=True))


def branch_jet(engine, curve, parameter, *, order=2, fold_side=None):
    """Enclose the point, and optionally derivatives, of the selected stored branch."""
    parameter = engine.box(parameter)
    if not 0 <= parameter.lo <= parameter.hi <= 1:
        raise GeometryError("polynomial branch station lies outside its finite curve")
    plan = curve.plan()
    if fold_side is not None:
        if (curve.parameterization != "both_sine" or fold_side not in (0, 1)
                or not fold_side/2 <= parameter.lo <= parameter.hi <= (fold_side+1)/2):
            raise GeometryError("fold side does not cover the requested station")
    elif curve.parameterization == "both_sine" and parameter.lo <= .5 < parameter.hi:
        start, sweep = exact(curve.start), exact(curve.sweep)
        if _value(plan.disc, start) != _value(plan.disc, start+sweep):
            # Different corrections can leave a jump at the chart join.
            raise _BudgetExhausted()
        if parameter.lo < .5:
            start_span = branch_jet(engine, curve, Box(parameter.lo, exact(.5)), order=order)
            end_span = branch_jet(engine, curve, Box(exact(.5), parameter.hi), order=order)
            return tuple(tuple(Box(min(a.lo, b.lo), max(a.hi, b.hi)) for a, b in zip(left, right, strict=True))
                         for left, right in zip(start_span, end_span, strict=True))
    first = curve.first
    value, rates, fold = _chart(engine, curve, parameter, fold_side)
    if value.lo < 0 or value.hi > 1:
        raise _BudgetExhausted()
    origin = exact_vector(first.origin)
    direction = exact_vector(first.direction)
    control = first.exact_power()
    s = _ruling_jet(engine, curve, plan, value, rates, fold, order)
    components = tuple(_compose(engine, coefficients, value, rates, order)
                       for coefficients in zip(*control, strict=True))
    rows = tuple(exact_vector(row) for row in curve.transform[:3])
    result = []
    for derivative, root in enumerate(s):
        coords = tuple(engine.add(base if derivative == 0 else 0,
                                  engine.add(data[derivative], engine.mul(root, axis)))
                       for base, data, axis in zip(origin, components, direction, strict=True))
        result.append(tuple(engine.add(row[3] if derivative == 0 else 0, _linear(coords, row[:3]))
                            for row in rows))
    return tuple(result)
