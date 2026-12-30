"""Enclosed stations and tangent vectors of stored quadric branch charts."""

from fractions import Fraction

from .errors import GeometryError
from .exact_predicates import Box, _BudgetExhausted, exact, exact_vector
from .quadric_algebra import build_hp
from .r4_oblique_cone_section import section_sincos
from .r4_trim_membership import trim_membership_enabled


def _dot(engine, first, second):
    result = engine.box(0)
    for a,b in zip(first,second,strict=True):
        result = engine.add(result,engine.mul(a,b))
    return result


def _add(engine, first, second, scale=1):
    return tuple(engine.add(a,engine.mul(scale,b)) for a,b in zip(first,second,strict=True))


def _coefficients(engine, rows, quadric, theta):
    sine,cosine = section_sincos(engine,theta)
    return _ruling_coefficients(engine,rows,quadric,sine,cosine)


def _ruling_coefficients(engine, rows, quadric, sine, cosine):
    def evaluate(vectors):
        base,u,v = vectors
        value = tuple(engine.add(a,engine.add(engine.mul(b,cosine),engine.mul(c,sine)))
                      for a,b,c in zip(base,u,v,strict=True))
        rate = tuple(engine.sub(engine.mul(c,cosine),engine.mul(b,sine))
                     for b,c in zip(u,v,strict=True))
        return value,rate

    p,dp = evaluate(rows[0])
    d,dd = evaluate(rows[1])
    matrix,linear,constant = quadric
    md = tuple(_dot(engine,row,d) for row in matrix)
    mp = tuple(_dot(engine,row,p) for row in matrix)
    normal = _add(engine,mp,linear)
    a = _dot(engine,d,md)
    b = engine.mul(2,_dot(engine,d,normal))
    c = engine.add(constant,engine.add(_dot(engine,p,mp),engine.mul(2,_dot(engine,p,linear))))
    da = engine.mul(2,_dot(engine,dd,md))
    db = engine.mul(2,engine.add(_dot(engine,dp,md),_dot(engine,dd,normal)))
    dc = engine.mul(2,_dot(engine,dp,normal))
    return p,d,dp,dd,(a,b,c),(da,db,dc)


def _discriminant(engine, a,b,c):
    return engine.sub(engine.square(b),engine.mul(4,engine.mul(a,c)))


def _fold(engine, rows, quadric, theta):
    _p,_d,_dp,_dd,(a,b,c),(da,db,dc) = _coefficients(engine,rows,quadric,theta)
    discriminant = _discriminant(engine,a,b,c)
    if discriminant.lo > 0 or discriminant.hi < 0:
        raise GeometryError("quadric chart fold anchor is not an exact double root")
    if discriminant.lo != 0 or discriminant.hi != 0 or a.lo <= 0 <= a.hi:
        raise _BudgetExhausted()
    rate = engine.sub(engine.mul(2,engine.mul(b,db)),
                      engine.mul(4,engine.add(engine.mul(da,c),engine.mul(a,dc))))
    return rate


def _chart(engine, curve, parameter, start, sweep):
    if curve.parameterization == "linear":
        return engine.box(start+sweep*parameter),engine.box(sweep),()
    if curve.parameterization == "left_square":
        return engine.box(start+sweep*parameter**2),engine.box(2*sweep*parameter),((start,1,0),)
    if curve.parameterization == "right_square":
        end = start+sweep
        return engine.box(end-sweep*(1-parameter)**2),engine.box(2*sweep*(1-parameter)),((end,-1,1),)
    if curve.parameterization == "both_sine":
        anchors = ((start,1,0),(start+sweep,-1,1))
        if parameter in (0,1):
            return engine.box(start+sweep*parameter),engine.box(0),anchors
        pi = engine.pi()
        sine,cosine = section_sincos(engine,engine.mul(parameter/2,pi))
        phase = engine.add(start,engine.mul(sweep,engine.square(sine)))
        rate = engine.mul(sweep,engine.mul(pi,engine.mul(sine,cosine)))
        return phase,rate,anchors
    raise GeometryError("unsupported certified quadric chart parameterization")


def _regular_root(engine, curve, a,b,c):
    if a.lo <= 0 <= a.hi and build_hp(curve.first,curve.second)[0].is_zero():
        if curve.branch != 1:
            raise GeometryError("linear quadric sections have one branch")
        return engine.div(engine.neg(c),b),b
    discriminant = _discriminant(engine,a,b,c)
    if discriminant.lo <= 0:
        raise _BudgetExhausted()
    radical = engine.mul(curve.branch,engine.sqrt(discriminant))
    if a.lo <= 0 <= a.hi:
        root = engine.div(engine.mul(-2,c),engine.add(b,radical))
    else:
        root = engine.div(engine.sub(radical,b),engine.mul(2,a))
    return root,radical


def quadric_station(engine, curve, parameter):
    """Return enclosures of the stored branch's point and parameter derivative."""
    if not trim_membership_enabled():
        raise GeometryError("certified quadric stations require the R4 material context")
    return station_from_definition(engine,curve,parameter)


def _definition(curve):
    first,second = curve.first,curve.second
    origin = exact_vector(first.origin)
    rows = first.exact_rows()[:2]
    quadric = second.exact_relative(origin)
    if any(quadric[0][i][j] != quadric[0][j][i] for i in range(3) for j in range(i)):
        raise GeometryError("stored quadric form is not symmetric")
    if curve.plan().second.exact_relative(origin) != quadric:
        raise GeometryError("legacy alignment changes the stored quadric support")
    return origin, rows, quadric


def _transform(engine, curve, point, *, translate):
    rows = tuple(exact_vector(row) for row in curve.transform[:3])
    return tuple(engine.add(row[3] if translate else 0, _dot(engine, row[:3], point)) for row in rows)


def linear_branch_enclosure(engine, curve, parameter):
    if curve.parameterization != "linear" or not 0 <= parameter.lo <= parameter.hi <= 1:
        raise _BudgetExhausted()
    parameter = Box(exact(parameter.lo), exact(parameter.hi))
    origin, rows, quadric = _definition(curve)
    start, sweep = map(exact, (curve.start_angle, curve.sweep_angle))
    middle = start+sweep*(parameter.lo+parameter.hi)/2
    radius = abs(sweep)*(parameter.hi-parameter.lo)/2
    sine, cosine = (Box(max(-1, value.lo-radius), min(1, value.hi+radius))
                    for value in section_sincos(engine, middle))
    p, d, _, _, abc, _ = _ruling_coefficients(engine, rows, quadric, sine, cosine)
    if _discriminant(engine, *abc).lo <= 0 and not build_hp(curve.first, curve.second)[0].is_zero():
        theta = Box(min(start+sweep*parameter.lo, start+sweep*parameter.hi),
                    max(start+sweep*parameter.lo, start+sweep*parameter.hi))
        node = _node_anchor(engine, rows, quadric, theta)
        if node is not None:
            anchor, height, (_a, _b, _c, delta_poly) = node
            # Points only: r = |delta| sqrt(A) is continuous through the node, so no end check.
            radical = _node_radical(engine, theta, anchor, height, delta_poly, None, 0)[0]
            a, b, _c = abc
            if a.lo <= 0 <= a.hi:
                raise _BudgetExhausted()
            root = engine.div(engine.add(engine.neg(b), engine.mul(curve.branch, radical)), engine.mul(2, a))
            point = _transform(engine, curve, _add(engine, origin, _add(engine, p, d, root)), translate=True)
            return _published_range(engine, curve, parameter, point)
    root, _ = _regular_root(engine, curve, *abc)
    point = _transform(engine, curve, _add(engine, origin, _add(engine, p, d, root)), translate=True)
    return _published_range(engine, curve, parameter, point)


# --- Anchored fold charts -------------------------------------------------
# A fold chart is published with the anchored discriminant
# Delta(theta) - Delta(anchor): the stored float anchor is the fold by
# definition (``QuadricIntersectionCurve._radical`` and ``Plan.difference``).
# The exact curve is the root of a s^2 + b s + c_a = 0 with
# c_a = c + Delta(anchor)/(4a), i.e. s = (-b + branch r)/(2a), r = f sqrt(G),
# G = side*sweep*H(delta), H(delta) = (Delta(anchor+delta) - Delta(anchor))/delta.
# Trigonometric polynomials are exact Fraction coefficient maps
# {k: (cos k theta coefficient, sin k theta coefficient)}.

def _tp_harmonic(base, u, v):
    return {0: (base, 0), 1: (u, v)}


def _tp_add(*items):
    total = {}
    for item in items:
        for k, (c, s) in item.items():
            c0, s0 = total.get(k, (0, 0))
            total[k] = (c0+c, s0+s)
    return total


def _tp_scale(item, factor):
    return {k: (factor*c, factor*s) for k, (c, s) in item.items()}


def _tp_mul(first, second):
    total = {}

    def put(k, c, s):
        if k < 0:
            k, s = -k, -s
        c0, s0 = total.get(k, (0, 0))
        total[k] = (c0+c, s0+s)

    for i, (ci, si) in first.items():
        for j, (cj, sj) in second.items():
            # cos i cos j, sin i sin j, cos i sin j and sin i cos j by product-to-sum.
            put(i-j, (ci*cj+si*sj)/2, (si*cj-ci*sj)/2)
            put(i+j, (ci*cj-si*sj)/2, (si*cj+ci*sj)/2)
    return {k: (c, s if k else 0) for k, (c, s) in total.items()}


def _tp_derivative(item):
    return {k: (k*s, -k*c) for k, (c, s) in item.items() if k}


def _tp_vector_dot(first, second):
    return _tp_add(*(_tp_mul(a, b) for a, b in zip(first, second, strict=True)))


def _fold_polynomials(rows, quadric):
    """Exact a, b, c and Delta = b^2 - 4ac of the stored ruling/quadric pair."""
    (pb, pu, pv), (db, du, dv) = (tuple(tuple(map(exact, vector)) for vector in row) for row in rows)
    p = tuple(_tp_harmonic(*column) for column in zip(pb, pu, pv, strict=True))
    d = tuple(_tp_harmonic(*column) for column in zip(db, du, dv, strict=True))
    matrix, linear, constant = quadric
    matrix = tuple(tuple(map(exact, row)) for row in matrix)
    linear, constant = tuple(map(exact, linear)), exact(constant)
    md = tuple(_tp_add(*(_tp_scale(x, m) for m, x in zip(row, d, strict=True))) for row in matrix)
    mp = tuple(_tp_add(*(_tp_scale(x, m) for m, x in zip(row, p, strict=True))) for row in matrix)
    normal = tuple(_tp_add(x, {0: (l, 0)}) for x, l in zip(mp, linear, strict=True))
    a = _tp_vector_dot(d, md)
    b = _tp_scale(_tp_vector_dot(d, normal), 2)
    lin = _tp_add(*(_tp_scale(x, l) for x, l in zip(p, linear, strict=True)))
    c = _tp_add({0: (constant, 0)}, _tp_vector_dot(p, mp), _tp_scale(lin, 2))
    delta = _tp_add(_tp_mul(b, b), _tp_scale(_tp_mul(a, c), -4))
    return a, b, c, delta


def _tp_evaluate(engine, item, harmonics):
    value = engine.box(item.get(0, (0, 0))[0])
    for k, (c, s) in item.items():
        if k:
            sine, cosine = harmonics[k]
            value = engine.add(value, engine.add(engine.mul(c, cosine), engine.mul(s, sine)))
    return value


def _harmonics(engine, theta, degree):
    return {k: section_sincos(engine, engine.mul(k, theta)) for k in range(1, degree+1)}


def _difference_quotient(engine, delta_poly, anchor, delta):
    """H(delta) = (Delta(anchor+delta) - Delta(anchor))/delta by difference identities."""
    from .r4_fold_station import sinc_box

    total = engine.box(0)
    for k, (c, s) in delta_poly.items():
        if not k or (c == 0 and s == 0):
            continue
        half = engine.mul(Fraction(k, 2), delta)
        sine, cosine = section_sincos(engine, engine.add(engine.box(k*anchor), half))
        term = engine.add(engine.mul(-c, sine), engine.mul(s, cosine))
        total = engine.add(total, engine.mul(k, engine.mul(sinc_box(engine, half), term)))
    return total


def _fold_chart(engine, curve, parameter, start, sweep):
    """(anchor, side, delta, f, f', f'') of a fold chart; delta is exact or a Box."""
    kind = curve.parameterization
    if kind == "left_square":
        return start, 1, engine.box(sweep*parameter*parameter), engine.box(parameter), engine.box(1), engine.box(0)
    if kind == "right_square":
        rest = 1-parameter
        return start+sweep, -1, engine.box(-sweep*rest*rest), engine.box(rest), engine.box(-1), engine.box(0)
    if kind != "both_sine":
        raise GeometryError("unsupported certified quadric chart parameterization")
    half_pi = engine.div(engine.pi(), 2)
    if parameter in (0, 1):
        side = 1 if parameter == 0 else -1
        return (start if side == 1 else start+sweep, side, engine.box(0), engine.box(0),
                engine.mul(side, half_pi), engine.box(0))
    if parameter == Fraction(1, 2):
        # The halves subtract different stored anchors: the published curve may jump here.
        raise _BudgetExhausted()
    sine, cosine = section_sincos(engine, engine.mul(parameter, half_pi))
    quarter = engine.square(half_pi)
    if parameter < Fraction(1, 2):
        f, slope, bend, side, anchor = sine, engine.mul(half_pi, cosine), engine.neg(engine.mul(quarter, sine)), 1, start
    else:
        f, slope, bend, side, anchor = (cosine, engine.neg(engine.mul(half_pi, sine)),
                                        engine.neg(engine.mul(quarter, cosine)), -1, start+sweep)
    return anchor, side, engine.mul(side*sweep, engine.square(f)), f, slope, bend


def _published_sign(b_poly, b, *, strict=False):
    """sign(b) as the evaluator takes it (b >= 0 is +1), proved from an enclosure, or refuse.

    ``strict`` (for jets): the sign must hold on a neighbourhood, so b = 0 is refused unless
    b vanishes identically; where b changes sign the published root switches between c/q and
    q/a, which need not meet.
    """
    if all(c == 0 and s == 0 for c, s in b_poly.values()):
        return 1
    if b.lo > 0 or (b.lo >= 0 and not strict):
        return 1
    if b.hi < 0:
        return -1
    raise _BudgetExhausted()


def _exact_fold_anchor(delta_poly, anchor):
    """True when Delta(anchor) = 0 exactly; decided only at anchor 0, where every harmonic is exact.

    Then c/q equals the anchored quadratic's root (c_a = c), so both published branches are the
    single continuous root (-b + branch r)/(2a), whatever the sign of b, and q may vanish.
    """
    return anchor == 0 and sum(c for c, _s in delta_poly.values()) == 0


def _small_root_forms(curve, a, q):
    """``(direct, ratio)``: which forms of the small root the evaluator of a fold chart can publish for ``a``, ``q`` in Boxes.

    It takes ``(-b + branch r)/(2a)`` instead of ``c/q`` where its binary64 ``|q|`` is at most ``fold_residue`` of its
    binary64 ``a``. The margin covers the rounding of both, a few ulp of the size of the coefficients.
    """
    import math

    from .quadric_curves import fold_residue

    fs = curve.plan().floats()
    if not (math.isfinite(fs.size) and math.isfinite(fs.reach)):
        raise _BudgetExhausted()
    low, high = (exact(fold_residue(fs, float(f(abs(a.lo), abs(a.hi))))) for f in (min, max))
    margin = exact(fs.size)/2**45
    return min(abs(q.lo), abs(q.hi)) <= high+margin, max(abs(q.lo), abs(q.hi)) > low-margin


def _published_root(engine, curve, sign, a, b, c, radical):
    """The evaluator's root as ``(sign, q, small, root)``: q = -(b + sign r)/2, then q/a (large) or c/q (small).

    ``small`` is True when the branch selects c/q. With an anchored radical c/q is not the
    root of a s^2 + b s + c, so it is enclosed as published, not as (-b + branch r)/(2a).
    Where the evaluator takes the latter (:func:`_small_root_forms`) it is q/a of the other sign.
    A q that may vanish is refused. Where either form can be published ``small`` is ``None`` and the root holds both.
    """
    q = engine.neg(engine.div(engine.add(b, engine.mul(sign, radical)), 2))
    if curve.branch != sign:
        return sign, q, False, engine.div(q, a)
    if q.lo <= 0 <= q.hi:
        raise _BudgetExhausted()
    direct, ratio = _small_root_forms(curve, a, q)
    if not direct:
        return sign, q, True, engine.div(c, q)
    other = engine.neg(engine.div(engine.add(b, engine.mul(-sign, radical)), 2))
    root = engine.div(other, a)
    if ratio:
        quotient = engine.div(c, q)
        return sign, q, None, Box(min(root.lo, quotient.lo), max(root.hi, quotient.hi))
    return -sign, other, False, root


def _fold_station(engine, curve, parameter, origin, rows, quadric, second_order):
    a_poly, b_poly, c_poly, delta_poly = _fold_polynomials(rows, quadric)
    start, sweep = map(exact, (curve.start_angle, curve.sweep_angle))
    anchor, side, delta, f, slope, bend = _fold_chart(engine, curve, parameter, start, sweep)
    free = {"left_square": 1, "right_square": 0}.get(curve.parameterization)
    if parameter == free:
        # Owner decision 12: a kink of the published radical inside the chart (a double zero of
        # Delta) would make the free-end jet the wrong side's; prove there is none, or refuse.
        # Both the raw Delta and the published anchored Delta - Delta(anchor) are checked.
        low, high = min(start, start+sweep), max(start, start+sweep)
        _no_double_zero(engine, delta_poly, low, high)
        level = _tp_evaluate(engine, delta_poly, _harmonics(engine, engine.box(anchor), max(delta_poly)))
        _no_double_zero(engine, delta_poly, low, high, offset=level)
    sigma = side*sweep
    theta = engine.add(engine.box(anchor), delta)
    degree = max(delta_poly)
    harmonics = _harmonics(engine, theta, degree)
    a, b = (_tp_evaluate(engine, poly, harmonics) for poly in (a_poly, b_poly))
    if a.lo <= 0 <= a.hi:
        raise _BudgetExhausted()
    da, db, ddelta = (_tp_evaluate(engine, _tp_derivative(poly), harmonics) for poly in (a_poly, b_poly, delta_poly))
    g = engine.mul(sigma, _difference_quotient(engine, delta_poly, anchor, delta))
    if g.lo <= 0:
        raise _BudgetExhausted()
    root_g = engine.sqrt(g)
    radical = engine.mul(f, root_g)
    theta_rate = engine.mul(2*sigma, engine.mul(f, slope))
    # r' = Delta_theta theta'/(2r) with the f of theta' and r cancelled exactly.
    radical_rate = engine.div(engine.mul(sigma, engine.mul(ddelta, slope)), root_g)
    c = _tp_evaluate(engine, c_poly, harmonics)
    if _exact_fold_anchor(delta_poly, anchor):
        sign, small = -curve.branch, False
        q = engine.neg(engine.div(engine.add(b, engine.mul(sign, radical)), 2))
        root = engine.div(q, a)
    else:
        sign = _published_sign(b_poly, b, strict=True)
        sign, q, small, root = _published_root(engine, curve, sign, a, b, c, radical)
        if small is None:           # one jet cannot follow both forms; a finer level separates them
            raise _BudgetExhausted()
    dc = _tp_evaluate(engine, _tp_derivative(c_poly), harmonics)
    a_rate, b_rate, c_rate = (engine.mul(x, theta_rate) for x in (da, db, dc))
    q_rate = engine.neg(engine.div(engine.add(b_rate, engine.mul(sign, radical_rate)), 2))
    # s q = c (small) or a s = q (large), differentiated.
    root_rate = (engine.div(engine.sub(c_rate, engine.mul(root, q_rate)), q) if small
                 else engine.div(engine.sub(q_rate, engine.mul(root, a_rate)), a))
    sine, cosine = harmonics[1]
    p, d, dp, dd, _abc, _dabc = _ruling_coefficients(engine, rows, quadric, sine, cosine)
    tangent = _add(engine, dp, dd, root)
    velocity = tuple(engine.add(engine.mul(theta_rate, t), engine.mul(root_rate, x)) for t, x in zip(tangent, d, strict=True))
    relative = _add(engine, p, d, root)
    point = _add(engine, origin, relative)
    jet = (_transform(engine, curve, point, translate=True), _transform(engine, curve, velocity, translate=False))
    if not second_order:
        return jet
    theta_bend = engine.mul(2*sigma, engine.add(engine.square(slope), engine.mul(f, bend)))
    dda, ddb, ddc, dddelta = (_tp_evaluate(engine, _tp_derivative(_tp_derivative(poly)), harmonics)
                              for poly in (a_poly, b_poly, c_poly, delta_poly))
    # Lagrange remainder of Delta between the anchor and theta (xi in their hull).
    hull = Box(min(exact(anchor), theta.lo), max(exact(anchor), theta.hi))
    middle, radius = (hull.lo+hull.hi)/2, (hull.hi-hull.lo)/2
    widened = {}
    for k in range(1, degree+1):
        s_k, c_k = section_sincos(engine, engine.box(k*middle))
        widened[k] = (Box(max(-1, s_k.lo-k*radius), min(1, s_k.hi+k*radius)),
                      Box(max(-1, c_k.lo-k*radius), min(1, c_k.hi+k*radius)))
    remainder = _tp_evaluate(engine, _tp_derivative(_tp_derivative(delta_poly)), widened)
    slope2 = engine.square(slope)
    regular = engine.div(engine.add(engine.add(
        engine.mul(2*sigma*sigma, engine.mul(f, engine.mul(slope2, dddelta))),
        engine.mul(sigma, engine.mul(ddelta, bend))),
        engine.neg(engine.div(engine.mul(sigma**3, engine.mul(slope2, engine.mul(f, engine.mul(ddelta, remainder)))),
                              engine.mul(2, g)))), root_g)
    radical_bend = regular
    if radical.lo > 0:
        direct = engine.div(engine.sub(engine.add(
            engine.mul(Fraction(1, 2), engine.mul(dddelta, engine.square(theta_rate))),
            engine.mul(Fraction(1, 2), engine.mul(ddelta, theta_bend))), engine.square(radical_rate)), radical)
        radical_bend = Box(max(regular.lo, direct.lo), min(regular.hi, direct.hi))
        if radical_bend.lo > radical_bend.hi:
            raise _BudgetExhausted()
    a_bend = engine.add(engine.mul(dda, engine.square(theta_rate)), engine.mul(da, theta_bend))
    b_bend = engine.add(engine.mul(ddb, engine.square(theta_rate)), engine.mul(db, theta_bend))
    c_bend = engine.add(engine.mul(ddc, engine.square(theta_rate)), engine.mul(dc, theta_bend))
    q_bend = engine.neg(engine.div(engine.add(b_bend, engine.mul(sign, radical_bend)), 2))
    if small:
        root_bend = engine.div(engine.sub(engine.sub(c_bend, engine.mul(2, engine.mul(root_rate, q_rate))),
                                          engine.mul(root, q_bend)), q)
    else:
        root_bend = engine.div(engine.sub(engine.sub(q_bend, engine.mul(2, engine.mul(root_rate, a_rate))),
                                          engine.mul(root, a_bend)), a)
    p2 = _add(engine, rows[0][0], p, -1)
    d2 = _add(engine, rows[1][0], d, -1)
    curvature = _add(engine, p2, d2, root)
    acceleration = tuple(
        engine.add(engine.add(engine.add(engine.mul(engine.square(theta_rate), q), engine.mul(theta_bend, t)),
                              engine.mul(engine.mul(2, engine.mul(root_rate, theta_rate)), y)),
                   engine.mul(root_bend, x))
        for q, t, y, x in zip(curvature, tangent, dd, d, strict=True))
    return (*jet, _transform(engine, curve, acceleration, translate=False))


_QUARTER = ((Fraction(0), Fraction(1)), (Fraction(1), Fraction(0)), (Fraction(0), Fraction(-1)),
            (Fraction(-1), Fraction(0)))


def _node_anchor(engine, rows, quadric, theta):
    """An exact double zero of Delta at the multiple of pi/2 nearest ``theta``, or ``None``.

    sin/cos(m k pi/2) are exact, so Delta and its first two derivatives there are exact
    rationals. The nearest multiple is only a candidate: it is used when Delta = Delta' = 0
    hold exactly and Delta'' > 0, an identity of the stored definition, not a closeness test.
    """
    import math

    polys = _fold_polynomials(rows, quadric)
    delta_poly = polys[3]
    k = round(float((theta.lo+theta.hi)/2)/(math.pi/2))
    harmonics = {m: tuple(engine.box(x) for x in _QUARTER[(m*k) % 4]) for m in range(1, max(delta_poly)+1)}
    values = []
    poly = delta_poly
    for _ in range(3):
        value = _tp_evaluate(engine, poly, harmonics)
        if value.lo != value.hi:
            return None
        values.append(value.lo)
        poly = _tp_derivative(poly)
    if values[0] or values[1] or values[2] <= 0:
        return None
    anchor = engine.box(0) if k == 0 else engine.mul(k, engine.div(engine.pi(), 2))
    return anchor, values[2]/2, polys


def _require_node_at_chart_end(engine, anchor, start, sweep):
    """Refuse unless the exact node is proved not inside the open chart.

    A float chart end can fall just before the exact node (fl(pi/2) < pi/2): the published
    sqrt(max(Delta, 0)) then kinks inside the chart, and a jet at the end would have the
    wrong side. Only a node at or beyond each end, proved, is admitted. Returns the proved
    side of the chart, sgn(theta - anchor) on it (the one-sided direction at the node).
    """
    first = engine.sub(engine.box(start), anchor)
    last = engine.sub(engine.box(start+sweep), anchor)
    if first.lo >= 0 and last.lo >= 0 and max(first.hi, last.hi) > 0:
        return 1
    if first.hi <= 0 and last.hi <= 0 and min(first.lo, last.lo) < 0:
        return -1
    raise _BudgetExhausted()


def _node_radical(engine, theta, anchor, height, delta_poly, side, order):
    """Enclose r = sqrt(Delta) and its theta-derivatives near an exact double zero.

    With delta = theta - anchor, h = Delta''(anchor)/2 and T the third derivative of Delta
    over the hull of anchor and theta (Taylor with Lagrange remainders):
    Delta = delta^2 A, Delta' = delta B, Delta'' = C with A = h + delta T/6,
    B = 2h + delta T/2, C = 2h + delta T. Then r = |delta| sqrt(A), r' = sgn(delta) B/(2 sqrt A),
    r'' = (A C - B^2/2)/(2 |delta| A^(3/2)) with
    A C - B^2/2 = delta h (c + 2a - 2b) + delta^2 (a c - b^2/2), a, b, c in T/6, T/2, T, so
    after cancelling delta/|delta|: r'' = sgn(delta) [h (c + 2a - 2b) + delta (a c - b^2/2)]/(2 A^(3/2)).
    ``side`` is sgn(delta) on the chart, proved by ``_require_node_at_chart_end``.
    """
    delta = engine.sub(theta, anchor)
    if (side == 1 and delta.hi < 0) or (side == -1 and delta.lo > 0):
        raise _BudgetExhausted()
    hull = Box(min(anchor.lo, theta.lo), max(anchor.hi, theta.hi))
    third = _tp_evaluate(engine, _tp_derivative(_tp_derivative(_tp_derivative(delta_poly))),
                         _widened_harmonics(engine, hull, max(delta_poly)))
    a, b, c = engine.div(third, 6), engine.div(third, 2), third
    area = engine.add(engine.box(height), engine.mul(delta, a))
    if area.lo <= 0:
        raise _BudgetExhausted()
    size = Box(Fraction(0) if delta.lo <= 0 <= delta.hi else min(abs(delta.lo), abs(delta.hi)),
               max(abs(delta.lo), abs(delta.hi)))
    root_area = engine.sqrt(area)
    result = [engine.mul(size, root_area)]
    if order >= 1:
        slope = engine.add(engine.box(2*height), engine.mul(delta, b))
        result.append(engine.mul(side, engine.div(slope, engine.mul(2, root_area))))
    if order >= 2:
        first = engine.mul(height, engine.sub(engine.add(c, engine.mul(2, a)), engine.mul(2, b)))
        second = engine.sub(engine.mul(a, c), engine.div(engine.square(b), 2))
        numerator = engine.add(first, engine.mul(delta, second))
        result.append(engine.mul(side, engine.div(numerator, engine.mul(2, engine.mul(area, root_area)))))
    return result


def _double_contact_station(engine, curve, parameter, origin, rows, quadric, start, sweep, second_order,
                            require_side=None):
    """Linear-chart station near an exact double zero of the discriminant, or ``None``.

    Used only where the regular route cannot prove Delta > 0. The linear chart publishes
    r = sqrt(max(Delta, 0)) and the root s = (-b + branch r)/(2a); jets follow from
    2 a s + b = branch r. At a chart end on the zero the one-sided derivatives are taken
    from the chart's interior side.
    """
    if build_hp(curve.first, curve.second)[0].is_zero():
        return None
    theta = engine.box(start+sweep*parameter)
    node = _node_anchor(engine, rows, quadric, theta)
    if node is None:
        return None
    anchor, height, (a_poly, b_poly, _c_poly, delta_poly) = node
    side = _require_node_at_chart_end(engine, anchor, start, sweep)
    if require_side is not None and side != require_side:
        raise _BudgetExhausted()
    radical = _node_radical(engine, theta, anchor, height, delta_poly, side, 2 if second_order else 1)
    harmonics = _harmonics(engine, theta, max(max(delta_poly), max(a_poly), max(b_poly), 1))
    a, b = (_tp_evaluate(engine, poly, harmonics) for poly in (a_poly, b_poly))
    if a.lo <= 0 <= a.hi:
        raise _BudgetExhausted()
    da, db = (_tp_evaluate(engine, _tp_derivative(poly), harmonics) for poly in (a_poly, b_poly))
    two_a = engine.mul(2, a)
    root = engine.div(engine.add(engine.neg(b), engine.mul(curve.branch, radical[0])), two_a)
    root_rate = engine.div(engine.sub(engine.sub(engine.mul(curve.branch, radical[1]), db),
                                      engine.mul(2, engine.mul(da, root))), two_a)
    sine, cosine = harmonics[1]
    p, d, dp, dd, _abc, _dabc = _ruling_coefficients(engine, rows, quadric, sine, cosine)
    tangent = _add(engine, _add(engine, dp, dd, root), d, root_rate)
    velocity = tuple(engine.mul(sweep, value) for value in tangent)
    point = _add(engine, origin, _add(engine, p, d, root))
    jet = (_transform(engine, curve, point, translate=True), _transform(engine, curve, velocity, translate=False))
    if not second_order:
        return jet
    dda, ddb = (_tp_evaluate(engine, _tp_derivative(_tp_derivative(poly)), harmonics) for poly in (a_poly, b_poly))
    root_bend = engine.div(engine.sub(engine.sub(engine.sub(engine.mul(curve.branch, radical[2]), ddb),
                                                 engine.mul(2, engine.mul(dda, root))),
                                      engine.mul(4, engine.mul(da, root_rate))), two_a)
    p2 = _add(engine, rows[0][0], p, -1)
    d2 = _add(engine, rows[1][0], d, -1)
    second = _add(engine, _add(engine, _add(engine, p2, d2, root), dd, engine.mul(2, root_rate)), d, root_bend)
    acceleration = tuple(engine.mul(sweep*sweep, value) for value in second)
    return (*jet, _transform(engine, curve, acceleration, translate=False))


def station_from_definition(engine, curve, parameter, *, second_order=False):
    """Point, parameter derivative (and second derivative) enclosures at ``parameter``.

    Owner decision 13 (2026-12-09, narrowed the same day): a certificate encloses the scalar
    evaluator's binary64 output as well as the exact curve. At a binary64 parameter each
    component is the hull of the exact enclosure and the evaluator's scalar-argument outputs
    there (``evaluate(t)``, ``derivative(t)``, ``second_derivative(t)``); where they differ,
    consumers see the difference and decide or refuse on it. Batch (array) evaluation is not
    covered: a consumer that uses a batch output at a certified station must show it
    bit-identical to the scalar one with ``require_scalar_identity``. A parameter that is not a
    binary64 number has no published output, so its certificate is the exact one.
    """
    parameter = exact(parameter)
    if not 0 <= parameter <= 1:
        raise GeometryError("quadric station lies outside its finite curve")
    jet = _exact_station(engine, curve, parameter, second_order)
    if exact(float(parameter)) != parameter:
        return jet
    return _published_hull(curve, float(parameter), jet)


def _published_hull(curve, parameter, jet):
    import math

    import numpy as np

    try:
        with np.errstate(all="ignore"):
            outputs = [(curve.evaluate(parameter),), (curve.derivative(parameter),)]
            if len(jet) == 3:
                outputs.append((curve.second_derivative(parameter),))
    except (ArithmeticError, ValueError, GeometryError):
        raise _BudgetExhausted() from None          # the evaluator publishes nothing here
    result = []
    for boxes, published in zip(jet, outputs):
        hulled = []
        for index, box in enumerate(boxes):
            lo, hi = box.lo, box.hi
            for vector in published:
                value = float(vector[index])
                if not math.isfinite(value):
                    raise _BudgetExhausted()
                value = exact(value)
                lo, hi = min(lo, value), max(hi, value)
            hulled.append(box if (lo, hi) == (box.lo, box.hi) else Box(lo, hi))
        result.append(tuple(hulled))
    return tuple(result)



def require_scalar_identity(curve, parameter, batch_point):
    """Refuse unless a batch-evaluated point at a certified station is the scalar output bit for bit.

    Certificates cover ``curve.evaluate(t)`` on its scalar path only (owner decision
    2026-12-09); array evaluation may round differently (affine products, numpy kernels).
    The station must be a binary64 parameter in [0, 1] (elsewhere the certificate is exact
    only and no published point belongs to it) and both points finite; an evaluator failure
    is a typed refusal.
    """
    import math

    import numpy as np

    try:
        value = exact(parameter)
    except (TypeError, ValueError, ArithmeticError, GeometryError):
        raise _BudgetExhausted() from None
    if not 0 <= value <= 1 or exact(float(value)) != value:
        raise _BudgetExhausted()
    # A binary64 parameter is evaluated as given (a -0.0 stays -0.0); others are exact values.
    tau = float(parameter) if type(parameter) in (float, np.float64) else float(value)
    # The witness must already be binary64 element by element: it is never converted.
    # Only a float64 array or a list/tuple of binary64 scalars qualifies: buffers such as
    # array('f') or a memoryview iterate as Python floats but hold another format (Codex r9).
    if type(batch_point) is np.ndarray:
        if batch_point.dtype != np.float64:
            raise _BudgetExhausted()
    elif type(batch_point) not in (list, tuple) or not all(type(v) in (float, np.float64) for v in batch_point):
        raise _BudgetExhausted()
    try:
        with np.errstate(all="ignore"):
            scalar = np.asarray(curve.evaluate(tau), dtype=float)
            batch = np.asarray(batch_point, dtype=np.float64)
    except (ArithmeticError, ValueError, TypeError, GeometryError):
        raise _BudgetExhausted() from None
    if scalar.shape != batch.shape or not all(math.isfinite(v) for v in scalar.ravel()):
        raise _BudgetExhausted()
    if scalar.tobytes() != batch.tobytes():
        raise _BudgetExhausted()


def _published_range(engine, curve, parameter, enclosure):
    """Extend a range enclosure over ``parameter`` (a Box) by every scalar published point
    ``curve.evaluate(t)`` at a binary64 ``t`` inside it (owner decisions 13 and 19), so pruning,
    closure and clearance decisions hold for the published curve as well as the exact one.

    The bound comes from the platform model stated in ``r4_published_span`` (binary64
    round-to-nearest, correctly rounded sqrt, libm sin/cos within ``LIBM_ULPS`` ulp).
    """
    from .r4_published_span import published_range

    published = published_range(engine, curve, parameter)
    if published is None:
        return enclosure
    return tuple(box if (min(box.lo, out.lo), max(box.hi, out.hi)) == (box.lo, box.hi)
                 else Box(min(box.lo, out.lo), max(box.hi, out.hi))
                 for box, out in zip(enclosure, published, strict=True))

def _exact_station(engine, curve, parameter, second_order):
    if curve.parameterization != "linear" and not build_hp(curve.first, curve.second)[0].is_zero():
        origin, rows, quadric = _definition(curve)
        return _fold_station(engine, curve, parameter, origin, rows, quadric, second_order)
    if second_order and curve.parameterization != "linear":
        raise _BudgetExhausted()
    origin, rows, quadric = _definition(curve)
    start,sweep = map(exact,(curve.start_angle,curve.sweep_angle))
    theta,rate,anchors = _chart(engine,curve,parameter,start,sweep)
    end_speed = None
    for anchor,side,end in anchors:
        derivative = _fold(engine,rows,quadric,engine.box(anchor))
        growth = engine.mul(side*sweep,derivative)
        if growth.lo <= 0:
            raise _BudgetExhausted()
        if parameter == end:
            easing = engine.div(engine.pi(),2) if curve.parameterization == "both_sine" else engine.box(1)
            end_speed = engine.mul(curve.branch*side,engine.mul(easing,engine.sqrt(growth)))

    p,d,dp,dd,(a,b,c),(da,db,dc) = _coefficients(engine,rows,quadric,theta)
    if (curve.parameterization == "linear" and parameter in (0, 1)
            and not build_hp(curve.first, curve.second)[0].is_zero()):
        # Owner decision 12 (A): mirror the evaluator's end branch. Its node jet applies the
        # double-contact limit from the interior side; only an exact node proved at or behind
        # this end on that side has it as its true one-sided derivative.
        if not _evaluator_regular_end(engine, curve, int(parameter)):
            interior = (1 if sweep > 0 else -1)*(1 if parameter == 0 else -1)
            contact = _double_contact_station(engine, curve, parameter, origin, rows, quadric, start, sweep,
                                              second_order, require_side=interior)
            if contact is None:
                raise _BudgetExhausted()
            return contact
    elif curve.parameterization == "linear" and _discriminant(engine,a,b,c).lo <= 0:
        contact = _double_contact_station(engine, curve, parameter, origin, rows, quadric, start, sweep, second_order)
        if contact is not None:
            return contact
    if end_speed is not None:
        root = engine.div(engine.neg(b),engine.mul(2,a))
        velocity = tuple(engine.div(engine.mul(end_speed,value),engine.mul(2,a)) for value in d)
    else:
        root,denominator = _regular_root(engine,curve,a,b,c)
        numerator = engine.add(engine.add(engine.mul(da,engine.square(root)),engine.mul(db,root)),dc)
        root_rate = engine.div(engine.neg(numerator),denominator)
        tangent = _add(engine, _add(engine, dp, dd, root), d, root_rate)
        velocity = tuple(engine.mul(rate, value) for value in tangent)

    relative = _add(engine, p, d, root)
    point = _add(engine, origin, relative)
    jet = (_transform(engine, curve, point, translate=True), _transform(engine, curve, velocity, translate=False))
    if not second_order:
        return jet
    # For F(P(theta)+s(theta)D(theta)) = 0, differentiate a second
    # time and solve the linear equation in s''. P and D are harmonics.
    p2 = _add(engine, rows[0][0], p, -1)
    d2 = _add(engine, rows[1][0], d, -1)
    base_second = _add(engine, _add(engine, p2, d2, root), dd, engine.mul(2, root_rate))
    matrix, linear, _ = quadric
    normal = _add(engine, tuple(_dot(engine, row, relative) for row in matrix), linear)
    scaled_tangent = tuple(_dot(engine, row, tangent) for row in matrix)
    residual = engine.add(_dot(engine, tangent, scaled_tangent), _dot(engine, base_second, normal))
    root_second = engine.div(engine.mul(-2, residual), denominator)
    acceleration = tuple(engine.mul(sweep*sweep, v) for v in _add(engine, base_second, d, root_second))
    return (*jet, _transform(engine, curve, acceleration, translate=False))


def _evaluator_regular_end(engine, curve, end):
    """True when the evaluator's linear-chart end jet is the regular one, proved; False in its node window.

    ``QuadricIntersectionCurve._end_jet`` switches to the node jet when
    sqrt(max(Delta, 0)) < 1e-7 sqrt(scale) at the binary64 end angle, with its own float
    discriminant and scale. Its branch is read from that code itself; a regular end is
    certified only when the same discriminant (its float coefficients, exact sin/cos of the
    binary64 end angle) is proved above 1e-14 scale. Nothing here is a tolerance on the curve.
    """
    try:
        published = curve._end_jet(end)
    except (ArithmeticError, ValueError, GeometryError):
        raise _BudgetExhausted() from None      # the evaluator publishes no jet here
    if published is not None:
        return False
    import math

    fs = curve.plan().floats()
    if not all(math.isfinite(value) for value in (*fs.disc[0], fs.scale)):
        raise _BudgetExhausted()                # the evaluator's float discriminant overflowed
    angle = exact(float(curve.start_angle if end == 0 else curve.start_angle + curve.sweep_angle))
    coefficients = tuple(map(exact, fs.disc[0]))
    value = engine.box(coefficients[0])
    for k in range(1, 5):
        sine, cosine = section_sincos(engine, engine.box(k*angle))
        value = engine.add(value, engine.add(engine.mul(coefficients[2*k-1], cosine),
                                             engine.mul(coefficients[2*k], sine)))
    if value.lo <= exact(1e-7)**2*exact(fs.scale):
        raise _BudgetExhausted()
    return True


def _no_double_zero(engine, delta_poly, lo, hi, *, offset=0, boxes=512):
    """Prove Delta - offset and Delta' have no common zero on [lo, hi] (exact ends), or refuse.

    ``offset`` is exact or a Box. Every piece must exclude 0 from Delta - offset or from Delta'
    over sin/cos enclosures widened by their Lipschitz bound; pieces that do neither are
    halved, up to ``boxes`` evaluations.
    """
    slope = _tp_derivative(delta_poly)
    if not slope:
        raise _BudgetExhausted()
    degree = max(delta_poly)
    pending = [(lo, hi)]
    while pending:
        boxes -= 1
        if boxes < 0:
            raise _BudgetExhausted()
        low, high = pending.pop()
        harmonics = _widened_harmonics(engine, Box(low, high), degree)
        value = engine.sub(_tp_evaluate(engine, delta_poly, harmonics), offset)
        rate = _tp_evaluate(engine, slope, harmonics)
        if value.lo > 0 or value.hi < 0 or rate.lo > 0 or rate.hi < 0:
            continue
        middle = (low+high)/2
        pending += [(low, middle), (middle, high)]


def _widened_harmonics(engine, theta, degree):
    """sin/cos(k theta) over a Box theta by the Lipschitz bound about its midpoint."""
    middle, radius = (theta.lo+theta.hi)/2, (theta.hi-theta.lo)/2
    result = {}
    for k in range(1, degree+1):
        sine, cosine = section_sincos(engine, engine.box(k*middle))
        result[k] = (Box(max(-1, sine.lo-k*radius), min(1, sine.hi+k*radius)),
                     Box(max(-1, cosine.lo-k*radius), min(1, cosine.hi+k*radius)))
    return result


def fold_branch_enclosure(engine, curve, parameter):
    """Enclose the anchored fold chart's points over a parameter Box inside [0, 1]."""
    if curve.parameterization == "linear" or not 0 <= parameter.lo <= parameter.hi <= 1:
        raise _BudgetExhausted()
    if build_hp(curve.first, curve.second)[0].is_zero():
        raise _BudgetExhausted()
    parameter = Box(exact(parameter.lo), exact(parameter.hi))
    origin, rows, quadric = _definition(curve)
    a_poly, b_poly, c_poly, delta_poly = _fold_polynomials(rows, quadric)
    start, sweep = map(exact, (curve.start_angle, curve.sweep_angle))
    kind = curve.parameterization
    if kind == "left_square":
        anchor, side, f = start, 1, parameter
    elif kind == "right_square":
        anchor, side, f = start+sweep, -1, Box(1-parameter.hi, 1-parameter.lo)
    elif parameter.hi <= Fraction(1, 2) or parameter.lo > Fraction(1, 2):
        left = parameter.hi <= Fraction(1, 2)
        quarter = engine.div(engine.pi(), 2)
        phase = Box(engine.mul(parameter.lo, quarter).lo, engine.mul(parameter.hi, quarter).hi)
        sine, cosine = _widened_harmonics(engine, phase, 1)[1]
        anchor, side = (start, 1) if left else (start+sweep, -1)
        f = Box(max(0, (sine if left else cosine).lo), (sine if left else cosine).hi)
    else:
        raise _BudgetExhausted()
    sigma = side*sweep
    delta = engine.mul(sigma, engine.square(f))
    theta = engine.add(engine.box(anchor), delta)
    degree = max(delta_poly)
    harmonics = _widened_harmonics(engine, theta, degree)
    a, b = (_tp_evaluate(engine, poly, harmonics) for poly in (a_poly, b_poly))
    if a.lo <= 0 <= a.hi:
        raise _BudgetExhausted()
    total = engine.box(0)
    from .r4_fold_station import sinc_box
    for k, (c, s) in delta_poly.items():
        if not k or (c == 0 and s == 0):
            continue
        half = engine.mul(Fraction(k, 2), delta)
        sine, cosine = _widened_harmonics(engine, engine.add(engine.box(k*anchor), half), 1)[1]
        term = engine.add(engine.mul(-c, sine), engine.mul(s, cosine))
        total = engine.add(total, engine.mul(k, engine.mul(sinc_box(engine, half), term)))
    g = engine.mul(sigma, total)
    if g.lo <= 0:
        raise _BudgetExhausted()
    radical = engine.mul(f, engine.sqrt(g))
    c = _tp_evaluate(engine, c_poly, harmonics)
    if _exact_fold_anchor(delta_poly, anchor):
        root = engine.div(engine.add(engine.neg(b), engine.mul(curve.branch, radical)), engine.mul(2, a))
    else:
        root = _published_root(engine, curve, _published_sign(b_poly, b), a, b, c, radical)[-1]
    sine, cosine = harmonics[1]
    p, d, _, _, _, _ = _ruling_coefficients(engine, rows, quadric, sine, cosine)
    point = _transform(engine, curve, _add(engine, origin, _add(engine, p, d, root)), translate=True)
    return _published_range(engine, curve, parameter, point)
