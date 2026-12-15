"""Finite angular overlap on an exact common cone/cylinder axis."""

from math import ceil, floor

from ._r4_curve_face import world_witness
from .analytic_supports import SupportIntersection
from .definition_binding import definition_checksum
from .exact_predicates import Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .r4_angular_patch import certified_support_patch_frame, require_single_turn
from .r4_oblique_cone_section import section_sincos
from .r4_plane_cylinder import _rounded_arc
from .r4_support_events import R4SupportRefusal
from .surfaces import Cone


def _profile(surface):
    height = exact(surface.height)
    if not isinstance(surface,Cone):
        return exact(surface.radius),0,height
    first,last = map(exact,(surface.radius_start,surface.radius_end))
    if first == last:
        raise R4SupportRefusal("a cone with equal radii is a Cylinder")
    return first,(last-first)/height,height


def _angle_box(engine, angle):
    quarter,offset = angle
    return engine.add(offset,engine.mul(quarter,engine.div(engine.pi(),2))) if quarter else engine.box(offset)


def _compare(engine, left, right):
    quarter,offset = left[0]-right[0],left[1]-right[1]
    if not quarter:
        return (offset > 0)-(offset < 0)
    difference = _angle_box(engine,(quarter,offset))
    if difference.hi < 0:
        return -1
    if difference.lo > 0:
        return 1
    raise R4SupportRefusal("coaxial angular endpoints do not separate")


def _angular_overlap(first, second, phase, sign, entities, check):
    a,sweep = map(exact,(first.start_angle,first.sweep_angle))
    b,other_sweep = map(exact,(second.start_angle,second.sweep_angle))
    for width in (sweep,other_sweep):
        require_single_turn(width,entities)
    alo,ahi = ((0,value) for value in sorted((a,a+sweep)))
    blo,bhi = ((phase,value) for value in sorted((sign*b,sign*(b+other_sweep))))
    engine = Canonical(L_MAX)
    period = engine.mul(2,engine.pi())
    first_turn = ceil(engine.div(_angle_box(engine,(alo[0]-bhi[0],alo[1]-bhi[1])),period).lo)
    last_turn = floor(engine.div(_angle_box(engine,(ahi[0]-blo[0],ahi[1]-blo[1])),period).hi)
    if last_turn-first_turn > 4:
        raise R4SupportRefusal("coaxial support lift exceeds the finite turn budget")
    result = []
    for turn in range(first_turn,last_turn+1):
        check()
        lo,hi = (blo[0]+4*turn,blo[1]),(bhi[0]+4*turn,bhi[1])
        lo = alo if _compare(engine,alo,lo) >= 0 else lo
        hi = ahi if _compare(engine,ahi,hi) <= 0 else hi
        if _compare(engine,lo,hi) <= 0:
            result.append((lo,hi))
    return result


def _rotated(u, v, quarter):
    def neg(vector):
        return tuple(-value for value in vector)
    return ((u,v),(v,neg(u)),(neg(u),neg(v)),(neg(v),u))[quarter%4]


def _world(origin, frame, height, radius, angle, tolerance):
    engine = Canonical(L_MAX)
    u,v = _rotated(*frame[:2],angle[0])
    sine,cosine = section_sincos(engine,engine.box(angle[1]))
    point = tuple(engine.add(o+height*a,engine.mul(radius,engine.add(engine.mul(x,cosine),engine.mul(y,sine))))
                  for o,a,x,y in zip(origin,frame[2],u,v,strict=True))
    return world_witness(point,tolerance)[0]


def _ring_arc(origin, frame, height, radius, start, end, tolerance):
    engine = Canonical(L_MAX)
    u,v = _rotated(*frame[:2],start[0])
    center = tuple(o+height*a for o,a in zip(origin,frame[2],strict=True))
    u,v = (tuple(radius*value for value in axes) for axes in (u,v))
    end_angle = _angle_box(engine,(end[0]-start[0],end[1]))
    try:
        arc = _rounded_arc((center,u,v),engine.box(start[1]),end_angle,tolerance)
        endpoints = tuple(map(tuple,arc.evaluate([0.,1.])))
        if endpoints[0] != endpoints[1]:
            return arc,endpoints
    except R4SupportRefusal:
        pass

    # Store a small local phase if the global chart cannot emit it distinctly.
    sine,cosine = section_sincos(engine,engine.box(start[1]))
    first = tuple(engine.add(engine.mul(x,cosine),engine.mul(y,sine)) for x,y in zip(u,v,strict=True))
    tangent = tuple(engine.sub(engine.mul(y,cosine),engine.mul(x,sine)) for x,y in zip(u,v,strict=True))
    phase = _angle_box(engine,(end[0]-start[0],end[1]-start[1]))
    arc = _rounded_arc((center,first,tangent),engine.box(0),phase,tolerance)
    endpoints = tuple(map(tuple,arc.evaluate([0.,1.])))
    if endpoints[0] == endpoints[1]:
        raise R4SupportRefusal("coaxial arc endpoints collapse at the output boundary")
    return arc,endpoints


def coaxial_section(first, second, tolerance, check):
    """Intersect finite exactly coaxial patches, or return None for distinct axes."""
    check()
    origin,other_origin = exact_vector(first.origin),exact_vector(second.origin)
    axis,other_axis = exact_vector(first.axis),exact_vector(second.axis)
    offset = tuple(b-a for a,b in zip(origin,other_origin,strict=True))
    if any(exact_cross(axis,other_axis)) or any(exact_cross(axis,offset)):
        return None

    entities = (definition_checksum(first),definition_checksum(second))
    if isinstance(second,Cone) and entities[0] > entities[1]:
        first,second = second,first
        entities = entities[::-1]
        origin,axis = other_origin,other_axis
        offset = tuple(-value for value in offset)
    frame, inverse = certified_support_patch_frame(first, entities=entities)
    other, _ = certified_support_patch_frame(second, entities=entities)
    sign = 1 if other[2] == axis else -1
    phases = []
    if other[2] == tuple(sign*a for a in axis):
        for quarter in range(4):
            radial, transverse = _rotated(*frame[:2], quarter)
            if other[:2] == (radial, tuple(sign*v for v in transverse)):
                phases.append(quarter)
    if len(phases) != 1:
        raise R4SupportRefusal("coaxial support patches lack an exact common affine frame")
    phase, = phases
    along = exact_dot(inverse[2],offset)
    r1,k1,h1 = _profile(first)
    r2,k2,h2 = _profile(second)
    a,b = sorted((0,h1))
    c,d = sorted((along,along+sign*h2))
    low,high = max(a,c),min(b,d)
    if low > high:
        return SupportIntersection()
    slope = k1-sign*k2
    constant = r1-r2+sign*k2*along
    if slope:
        height = -constant/slope
        if not low <= height <= high:
            return SupportIntersection()
        low = high = height
    elif constant:
        return SupportIntersection()

    tolerance = exact(tolerance)
    if tolerance < 0:
        raise R4SupportRefusal("negative coaxial support tolerance")
    radii = (r1+k1*low,r1+k1*high)
    try:
        if low == high and not radii[0]:
            point = _world(origin,frame,low,0,(0,0),tolerance)
            return SupportIntersection(points=(point,))
        overlap = _angular_overlap(first,second,phase,sign,entities,check)
        if low < high and any(a != b for a,b in overlap):
            return SupportIntersection(coincident=True)
        arcs,points,segments,owned = [],[],[],set()
        if not overlap and not all(radii):
            height = low if not radii[0] else high
            point = _world(origin,frame,height,0,(0,0),tolerance)
            return SupportIntersection(points=(point,))
        for start,end in overlap:
            check()
            if start != end:
                if first.sweep_angle < 0:
                    start,end = end,start
                arc,vertices = _ring_arc(origin,frame,low,radii[0],start,end,tolerance)
                arcs.append(arc)
            elif low == high:
                point = _world(origin,frame,low,radii[0],start,tolerance)
                vertices = (point,)
                points.append(point)
            else:
                vertices = tuple(_world(origin,frame,z,r,start,tolerance)
                                 for z,r in zip((low,high),radii,strict=True))
                if vertices[0] == vertices[-1]:
                    raise R4SupportRefusal("coaxial ruling endpoints collapse at the output boundary")
                segments.append(vertices)
            # Several rulings may share the same exact apex.
            distinct = tuple(v for v,r in zip(vertices,radii) if r) if segments else vertices
            if owned.intersection(distinct):
                raise R4SupportRefusal("separate coaxial events share an output point")
            owned.update(distinct)
    except _BudgetExhausted as error:
        raise R4SupportRefusal("coaxial cone section exceeds its enclosure budget") from error
    return SupportIntersection(curves=tuple(arcs),segments=tuple(segments),points=tuple(points))
