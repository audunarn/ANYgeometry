"""Certified point and station membership for a cone cell cut by one graph."""

from fractions import Fraction

from .errors import GeometryError
from .exact_predicates import Box, L_MAX, _BudgetExhausted, exact_dot, exact_vector
from .r4_cone_interior import replay_cone_graph_child
from .r4_cone_trim import _segment_distance_squared
from .r4_quadric_station import _coefficients, _regular_root, _ruling_coefficients
from .r4_trim_membership import (
    ConeGraphTrim, Membership, TrimMembershipRefusal, _linear, _local_point, _midpoint, _sqrt,
    trim_membership_enabled,
)


def certificate_if_applicable(model, face):
    if not trim_membership_enabled():
        return None
    try:
        source = replay_cone_graph_child(model,face)
    except GeometryError as error:
        raise TrimMembershipRefusal(face.id,"cone_graph_source",str(error)) from error
    if source is None:
        return None
    cone = source.cone
    ports = tuple(_local_point(cone,port.bounds(L_MAX)) for port in source.graph.ports)
    return ConeGraphTrim(face.id,face.surface,cone.origin,cone.frame,cone.sides,cone.heights,
                         cone.caps,cone.rulings,graph=source.graph,ports=ports,
                         cap_index=int(face.id != source.low_face))


def _squared_distance(engine, query, point):
    result = engine.box(0)
    for coordinate, interval in zip(query,point,strict=True):
        result = engine.add(result,engine.square(engine.sub(interval,coordinate)))
    return result


def _cap_and_rulings(engine, trim, query):
    x,y,z = query
    cap = trim.cap_index
    height,radius = trim.caps[cap]
    first,last = trim.sides
    corners = tuple(ruling[cap] for ruling in trim.rulings)
    if first.x*y-first.y*x >= 0 and x*last.y-y*last.x >= 0:
        radial = _sqrt(engine,x*x+y*y)
        cap_distance = engine.add(engine.square(engine.sub(radial,radius)),(z-height)**2)
    else:
        cap_distance = engine.box(min(sum((q-p)**2 for q,p in zip(query,corner,strict=True))
                                       for corner in corners))
    distances = [cap_distance]
    for corner, port in zip(corners,trim.ports,strict=True):
        # A linear segment moves by no more than the displacement of its
        # uncertain endpoint. Transfer that enclosure to its point distance.
        middle = tuple(map(_midpoint,port))
        error = sum(value.width for value in port)/2
        distance = _sqrt(engine,_segment_distance_squared(query,corner,middle))
        distances.append(Box(max(0,distance.lo-error)**2,(distance.hi+error)**2))
    return Box(min(item.lo for item in distances),min(item.hi for item in distances))


def _root_and_point(engine, trim, coefficients):
    p,d,_dp,_dd,(a,b,c),_ = coefficients
    root,_ = _regular_root(engine,trim.graph.path.curve,a,b,c)
    offset = tuple(engine.add(x,engine.mul(root,y)) for x,y in zip(p,d,strict=True))
    return root,tuple(_linear(offset,basis) for basis in trim.frame)


def _bearing(engine, trim, xy):
    x,y = xy
    carrier = trim.graph.path.curve.first
    rho = engine.sqrt(engine.add(engine.square(x),engine.square(y)))
    phases = tuple(engine.div(_linear((x,y),tuple(exact_dot(axis,exact_vector(direction))
                              for axis in trim.frame[:2])),rho)
                   for direction in (carrier.circumferential_direction,carrier.radial_direction))
    return _ruling_coefficients(engine,trim.graph.rows,trim.graph.quadric,*phases)


def _angle_interval(trim, begin, end):
    first,last = trim.graph.phases
    return Box(first.lo+begin*(last.lo-first.lo),first.hi+end*(last.hi-first.hi))


def _graph_distance(engine, trim, query, distances, boundary_limit, separation_limit):
    """Refine the original graph until it is close or separated from the query."""
    upper = distances.hi
    for port in trim.ports:
        upper = min(upper,_squared_distance(engine,query,port).hi)
    first,last = trim.sides
    x,y,_ = query
    if first.x*y-first.y*x >= 0 and x*last.y-y*last.x >= 0:
        try:
            _,point = _root_and_point(engine,trim,_bearing(engine,trim,(engine.box(x),engine.box(y))))
            upper = min(upper,_squared_distance(engine,query,point).hi)
        except _BudgetExhausted:
            pass
    if boundary_limit is not None and upper <= boundary_limit:
        return Box(0,upper)

    lower = distances.lo
    pending = [(Fraction(0),Fraction(1),0)]
    graph = trim.graph
    unresolved = False
    for _ in range(192):
        if not pending:
            return None if unresolved else Box(lower,upper)
        begin,end,depth = pending.pop()
        try:
            theta = _angle_interval(trim,begin,end)
            _,point = _root_and_point(engine,trim,_coefficients(engine,graph.rows,graph.quadric,theta))
            distance = _squared_distance(engine,query,point)
            if distance.lo > separation_limit:
                lower = min(lower,distance.lo)
                continue
            upper = min(upper,distance.hi)
            if boundary_limit is not None and upper <= boundary_limit:
                return Box(0,upper)
        except _BudgetExhausted:
            pass
        if depth >= 56:
            unresolved = True
            continue
        middle = (begin+end)/2
        pending.extend(((middle,end,depth+1),(begin,middle,depth+1)))
    return None


def _height_at_bearing(engine, trim, xy):
    graph = trim.graph
    _,_,_,_,(a,b,c),_ = _bearing(engine,trim,xy)
    root,_ = _regular_root(engine,graph.path.curve,a,b,c)
    return engine.sub(root,graph.reach)


def contains_parent_projection(engine, trim, local):
    """Check the graph inequality after projection onto the full source sector."""
    if not trim_membership_enabled():
        raise GeometryError("cone graph projection requires active R4 trim membership")
    x,y,z = local
    divide = _height_at_bearing(engine,trim,(x,y))
    if trim.cap_index == 0:
        if z.hi <= divide.lo:
            return True
        if z.lo > divide.hi:
            return False
    else:
        if z.lo >= divide.hi:
            return True
        if z.hi < divide.lo:
            return False
    raise _BudgetExhausted()


def _side(engine, trim, local):
    x,y,z = local
    low,high = trim.heights
    start,end = trim.sides
    first = _linear((x,y),(-start.y,start.x))
    last = _linear((x,y),(end.y,-end.x))
    if z.hi < low or z.lo > high or first.hi < 0 or last.hi < 0:
        return "Exterior"
    if first.lo < 0 or last.lo < 0:
        return None
    in_wedge = first.lo > 0 and last.lo > 0
    divide = _height_at_bearing(engine,trim,(x,y))
    if trim.cap_index == 0:
        if z.lo > divide.hi:
            return "Exterior"
        if in_wedge and low < z.lo and z.hi < divide.lo:
            return "Interior"
    else:
        if z.hi < divide.lo:
            return "Exterior"
        if in_wedge and divide.hi < z.lo and z.hi < high:
            return "Interior"
    return None


def decide(engine, trim, local, tolerance):
    if not trim_membership_enabled():
        raise GeometryError("cone graph classification requires active R4 trim membership")
    x,y,_ = local
    if x.lo <= 0 <= x.hi and y.lo <= 0 <= y.hi:
        return None
    query = tuple(map(_midpoint,local))
    error = trim.boundary_error+sum(value.width for value in local)/2
    boundary_limit = (tolerance-error)**2 if tolerance >= error else None
    separation_limit = (tolerance+error)**2
    distances = _cap_and_rulings(engine,trim,query)
    if boundary_limit is not None and distances.hi <= boundary_limit:
        return Membership("Boundary",Box(0,distances.hi),error,engine.level)
    distances = _graph_distance(engine,trim,query,distances,boundary_limit,separation_limit)
    if distances is None:
        return None
    if boundary_limit is not None and distances.hi <= boundary_limit:
        return Membership("Boundary",distances,error,engine.level)
    if distances.lo <= separation_limit:
        return None
    state = _side(engine,trim,local)
    return None if state is None else Membership(state,distances,error,engine.level)
