"""Enclosed stations and tangent vectors of stored quadric branch charts."""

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
    origin, rows, quadric = _definition(curve)
    start, sweep = map(exact, (curve.start_angle, curve.sweep_angle))
    middle = start+sweep*(parameter.lo+parameter.hi)/2
    radius = abs(sweep)*(parameter.hi-parameter.lo)/2
    sine, cosine = (Box(max(-1, value.lo-radius), min(1, value.hi+radius))
                    for value in section_sincos(engine, middle))
    p, d, _, _, abc, _ = _ruling_coefficients(engine, rows, quadric, sine, cosine)
    root, _ = _regular_root(engine, curve, *abc)
    return _transform(engine, curve, _add(engine, origin, _add(engine, p, d, root)), translate=True)


def station_from_definition(engine, curve, parameter, *, second_order=False):
    parameter = exact(parameter)
    if not 0 <= parameter <= 1:
        raise GeometryError("quadric station lies outside its finite curve")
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
