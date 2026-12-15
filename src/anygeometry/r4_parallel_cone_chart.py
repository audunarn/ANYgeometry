"""Whole-interval branch certificates for distinct parallel cone axes."""

from math import floor

from .analytic_supports import SupportIntersection
from .definition_binding import definition_checksum
from .exact_predicates import Box, Canonical, DegenerateWithinBound, L_MAX, _BudgetExhausted
from .exact_predicates import exact, exact_cross, exact_dot, exact_vector
from .quadric_algebra import QuadricSupport, RuledSupport
from .quadric_curves import QuadricIntersectionCurve
from .r4_angular_patch import AngularPatchRefusal, _certified_axes, _enclosed_angular_contains, require_single_turn
from .r4_coaxial_cone_section import _profile, _rotated
from .r4_oblique_cone_section import section_sincos
from .r4_support_events import R4SupportRefusal


def _max_abs(box):
    return max(abs(box.lo),abs(box.hi))


def _projection(engine, x, y, cosine, sine):
    return engine.add(engine.mul(x,cosine),engine.mul(y,sine))


def _axial_roots(engine, profile, direction, theta):
    radius,slope,other_radius,other_slope,distance2 = profile
    sine,cosine = section_sincos(engine,theta)
    projected = _projection(engine,*direction,cosine,sine)
    a = slope*slope-other_slope*other_slope
    b = engine.sub(2*(radius*slope-other_radius*other_slope),engine.mul(2*slope,projected))
    c = engine.sub(radius*radius-other_radius*other_radius+distance2,engine.mul(2*radius,projected))
    if not a:
        if b.lo <= 0 <= b.hi:
            raise _BudgetExhausted()
        derivative = min(abs(b.lo),abs(b.hi))
        return ((1,engine.div(engine.neg(c),b),derivative),)
    discriminant = engine.sub(engine.mul(b,b),engine.mul(4*a,c))
    if discriminant.hi < 0:
        return ()
    if discriminant.lo <= 0:
        raise _BudgetExhausted()
    radical = engine.sqrt(discriminant)
    return tuple((sign,engine.div(engine.add(engine.neg(b),engine.mul(sign,radical)),2*a),radical.lo)
                 for sign in (-1,1))


def _local_phase(engine, start, sweep):
    quarter_turn = engine.div(engine.pi(),2)
    lift = engine.div(start+sweep/2,quarter_turn)
    quarter = floor((lift.lo+lift.hi+1)/2)
    local = engine.sub(start,engine.mul(quarter,quarter_turn))
    rounded = float((local.lo+local.hi)/2)
    error = max(abs(exact(rounded)-local.lo),abs(exact(rounded)-local.hi))
    angle = Box(local.lo+min(0,sweep),local.hi+max(0,sweep))
    return quarter,local,rounded,error,Box(angle.lo-error,angle.hi+error)


def _output_agrees(curve, profile, direction, local, sweep, origin, frame, branch, tolerance, check):
    engine = Canonical(L_MAX)
    radial,transverse,axis = frame
    radius,slope = profile[:2]
    output = curve.evaluate([0.,0.5,1.])
    if tuple(output[0]) == tuple(output[-1]):
        return False
    for parameter,point in zip((0.,0.5,1.),output,strict=True):
        check()
        angle = engine.add(local,sweep*exact(parameter))
        roots = {side:station for side,station,_ in _axial_roots(engine,profile,direction,angle)}
        height = roots[branch]
        sine,cosine = section_sincos(engine,angle)
        r = engine.add(radius,engine.mul(slope,height))
        world = tuple(engine.add(engine.add(o,engine.mul(ax,height)),
                                 engine.mul(r,_projection(engine,u,v,cosine,sine)))
                      for o,ax,u,v in zip(origin,axis,radial,transverse,strict=True))
        residual = sum(_max_abs(engine.sub(value,coordinate))
                       for value,coordinate in zip(world,exact_vector(point),strict=True))
        if residual > tolerance:
            return False
    return True


def parallel_chart(first, second, tolerance, check):
    """Prove every branch over one source interval, or defer event subdivision."""
    first,second = sorted((first,second),key=lambda s:(abs(exact(s.sweep_angle)),definition_checksum(s)))
    start,sweep = map(exact,(first.start_angle,first.sweep_angle))
    # Wider charts need event subdivision before this enclosure is useful.
    if abs(sweep) > 1 or any(exact_cross(exact_vector(first.axis),exact_vector(second.axis))):
        return None
    check()
    entities = (definition_checksum(first),definition_checksum(second))
    try:
        return _certified_interval(first,second,start,sweep,exact(tolerance),entities,check)
    except (_BudgetExhausted,DegenerateWithinBound,AngularPatchRefusal):
        return None


def _certified_interval(first, second, start, sweep, tolerance, entities, check):
    if tolerance < 0:
        raise R4SupportRefusal("negative cone chart tolerance")
    frame = _certified_axes(first,entities)
    other = _certified_axes(second,entities)
    other_start,other_sweep = map(exact,(second.start_angle,second.sweep_angle))
    require_single_turn(sweep,entities)
    require_single_turn(other_sweep,entities)
    engine = Canonical(L_MAX)
    quarter,local,rounded,rounding,theta = _local_phase(engine,start,sweep)
    radial,transverse = _rotated(*frame[:2],quarter)
    axis = frame[2]
    origin,other_origin = exact_vector(first.origin),exact_vector(second.origin)
    offset = tuple(b-a for a,b in zip(origin,other_origin,strict=True))
    along = exact_dot(axis,offset)
    direction = exact_dot(offset,radial),exact_dot(offset,transverse)
    distance2 = sum(value*value for value in direction)
    if not distance2:
        return None
    orientation = exact_dot(axis,other[2])
    r,k,height = _profile(first)
    other_radius,other_slope,other_height = _profile(second)
    s,l = other_radius-orientation*other_slope*along, orientation*other_slope
    profile = r,k,s,l,distance2
    ruled = RuledSupport.from_surface(first)
    quadric = QuadricSupport.from_surface(second)
    if exact(ruled.slope) != k or exact(quadric.slope) != other_slope:
        return None
    chart = RuledSupport(ruled.origin,ruled.axis,tuple(map(float,radial)),ruled.radius,ruled.slope)
    second_limits = sorted((along,along+orientation*other_height))
    low = max(min(0,height),second_limits[0])
    high = min(max(0,height),second_limits[1])
    if low > high:
        return SupportIntersection()
    products = tuple((exact_dot(radial,basis),exact_dot(transverse,basis),exact_dot(offset,basis))
                     for basis in other[:2])
    curves = []
    for branch,station,separation in _axial_roots(engine,profile,direction,theta):
        check()
        if station.hi < low or station.lo > high:
            continue
        if station.lo < low or station.hi > high:
            return None
        radius = engine.add(r,engine.mul(k,station))
        if radius.lo <= 0 or engine.add(s,engine.mul(l,station)).lo <= 0:
            return None

        def second_ray(proof):
            sine,cosine = section_sincos(proof,theta)
            return tuple(proof.sub(proof.mul(radius,_projection(proof,x,y,cosine,sine)),d)
                         for x,y,d in products)

        if not _enclosed_angular_contains(other_start,other_sweep,0,second_ray,entities):
            continue
        # Implicit differentiation gives |dz/dtheta| <= |2 r h'| / |dF/dz|.
        axial_speed = 2*radius.hi*sum(map(abs,direction))/separation
        basis_norm = sum(map(abs,(*radial,*transverse)))
        position_speed = axial_speed*(sum(map(abs,axis))+abs(k)*basis_norm)+radius.hi*basis_norm
        if rounding*position_speed > tolerance:
            return None
        curve = QuadricIntersectionCurve._make(chart,quadric,rounded,float(sweep),branch,"linear")
        if not _output_agrees(curve,profile,direction,local,sweep,origin,(radial,transverse,axis),
                              branch,tolerance,check):
            return None
        curves.append(curve)
    return SupportIntersection(curves=tuple(curves))
