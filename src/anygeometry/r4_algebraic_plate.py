"""Shared root certificates for a transverse plate side and cylinder section."""

from fractions import Fraction

from .algebraic_trim_span import AlgebraicTrimSpan, ONE, ZERO, TrimStation, carrier_world
from .analytic_roots import _integer_row
from .curves import Straight
from .definition_binding import definition_checksum
from .entities import EntityRef
from .errors import GeometryError
from .exact_predicates import Box, Canonical, _BudgetExhausted, exact_cross, exact_dot, exact_vector
from .line_ranges import LineRange
from .r4_algebraic_ports import AlgebraicCut
from .r4_nonparallel_cylinders import _isolations
from .r4_support_events import R4SupportRefusal
from .rational_conic_span import RationalConicSpan
from .surfaces import Cylinder, Plane


def _difference(a,b):
    return tuple(x-y for x,y in zip(a,b,strict=True))


def _station(poly, bounds, check):
    lo,hi = bounds
    poly = _positive_polynomial(poly)
    if len(poly)!=3 or not 0<lo<hi<1 or len(_isolations(poly,(lo,hi),check))!=1:
        raise R4SupportRefusal("plate port does not isolate one finite algebraic root")
    return TrimStation(poly,lo,hi)


def _positive_polynomial(poly):
    poly = _integer_row(poly)
    return tuple(-x for x in poly) if poly and poly[-1]<0 else poly


def algebraic_plate_span(carrier, event, axis, center, radius, check):
    """Use the line root and its exact fractional-linear conic image."""
    indices = [i for i,endpoint in enumerate(event.endpoints) if endpoint.kind=="authored_plate_side"]
    if len(indices)!=1 or event.endpoints[1-indices[0]].kind!="authored_ruling":
        raise R4SupportRefusal("algebraic plate arc needs one plate port and one authored ruling")
    plate_index, = indices
    plate = event.endpoints[plate_index]
    source = plate.plate_station
    start,end = (carrier.exact_point(t) for t in (0,1))
    direction = _difference(end,start)
    offset = _difference(start,center)
    if ({start,end}!={source.start,source.end} or exact_dot(offset,axis) or exact_dot(direction,axis)):
        raise R4SupportRefusal("algebraic plate port left its original straight side or section plane")
    lo,hi = source.parameter.lo,source.parameter.hi
    if start!=source.start:
        lo,hi = 1-hi,1-lo
    sweep = event.source.source_angles[1]-event.source.source_angles[0]
    ruling = event.endpoints[1-plate_index].authored_vertex
    return _section_from_line(carrier,source.edge,(lo,hi),ruling,plate_index,axis,center,radius,sweep,
                              event.decision_tolerance,check)


def _section_from_line(carrier, side, bounds, ruling, plate_index, axis, center, radius, sweep,
                       tolerance, check):
    start,end = (carrier.exact_point(t) for t in (0,1))
    direction,offset = _difference(end,start),_difference(start,center)
    lo,hi = bounds
    a,b,c = exact_dot(direction,direction),2*exact_dot(offset,direction),exact_dot(offset,offset)-radius**2
    station = _station((c,b,a),(lo,hi),check)

    radial = _difference(ruling,center)
    sense = 1 if (sweep>0)==(plate_index==1) else -1
    tangent = tuple(sense*x for x in exact_cross(axis,radial))
    if exact_dot(radial,axis) or exact_dot(radial,radial)!=radius**2:
        raise R4SupportRefusal("algebraic plate arc lacks an exact transverse ruling endpoint")
    n0,n1 = exact_dot(tangent,offset),exact_dot(tangent,direction)
    d0,d1 = radius**2+exact_dot(radial,offset),exact_dot(radial,direction)
    if n1*d0==n0*d1 or min(d0+d1*t for t in (lo,hi))<=0:
        raise R4SupportRefusal("algebraic plate port has no regular minor conic chart")
    u,v = sorted((n0+n1*t)/(d0+d1*t) for t in (lo,hi))
    extent = Fraction(v//1+1)
    # For the normalized conic parameter s, t=N(s)/D(s).
    p,q = n0,-extent*d0
    r,s = -n1,extent*d1
    poly = (a*p*p+b*p*r+c*r*r,
            2*a*p*q+b*(p*s+q*r)+2*c*r*s,
            a*q*q+b*q*s+c*s*s)
    arc_station = _station(poly,(u/extent,v/extent),check)
    conic = RationalConicSpan(center,radial,tangent,(0,extent))
    terminals = (ZERO,arc_station) if plate_index==1 else (arc_station,ZERO)
    return AlgebraicCut(side,carrier,station),AlgebraicTrimSpan(conic,terminals,tolerance)


def _verify_plate_perimeter(points, center, normal, curve, port_index):
    """Prove the conic is strictly inside the convex plate up to its one root."""
    if len(set(points))!=len(points) or len(points)<3 or any(
            exact_dot(normal,_difference(point,center)) for point in points):
        raise GeometryError("algebraic plate perimeter is not one exact planar loop")
    conic = curve.carrier
    root = curve.stations[port_index]
    for index,(a,b) in enumerate(zip(points,(*points[1:],points[0]),strict=True)):
        n = exact_cross(normal,_difference(b,a))
        signs = {exact_dot(n,_difference(p,a))>0 for p in points if p not in (a,b)}
        if len(signs)!=1 or any(exact_dot(n,_difference(p,a))==0 for p in points if p not in (a,b)):
            raise GeometryError("algebraic plate perimeter is not strictly convex")
        if False in signs:
            n = tuple(-value for value in n)
        offset = exact_dot(n,_difference(center,a))
        radial,tangent = exact_dot(n,conic.radial),exact_dot(n,conic.tangent)
        extent = conic.domain[1]
        c,b,a = offset+radial,2*extent*tangent,extent**2*(offset-radial)
        if index==0:
            # The first perimeter side is the coalesced source line. Its
            # gate has this same root and remains positive before it.
            if (c<=0 or _positive_polynomial((c,b,a))!=root.polynomial
                    or len(_isolations(root.polynomial,(0,root.upper),lambda: None))!=1):
                raise GeometryError("algebraic section does not terminate at its first plate-side root")
        else:
            candidates = [0,root.upper]
            if a>0 and 0 < (minimum := -b/(2*a)) < root.upper:
                candidates.append(minimum)
            if any((a*t+b)*t+c<=0 for t in candidates):
                raise GeometryError("algebraic section leaves its finite plate perimeter")


def verify_algebraic_plate_joint(model, edge, proof, port_index):
    """Recover the original perimeter and replay both exact carriers."""
    from .interior_edges import _authored_angle, _cylinder, _plane, _source, _station
    from .r4_trim_membership import _linear

    anchor = proof.endpoint_stations[port_index].plate_side
    vertex = (edge.start,edge.end)[port_index]
    plate = model.faces[proof.plane_face_id]
    cylinder = model.faces[proof.cylinder_face_id]
    if (type(plate.surface) is not Plane or _plane(plate.surface)!=proof.plane
            or type(cylinder.surface) is not Cylinder or _cylinder(cylinder.surface)!=proof.cylinder
            or plate.holes):
        raise GeometryError("algebraic plate joint lost its original finite owners")
    children = {ref.id for ref in model.resolve_ref(EntityRef("edge",anchor.edge_id))}
    loop = plate.loop
    indices = [i for i,use in enumerate(loop) if use.edge in children]
    if len(children)!=2 or len(indices)!=2:
        raise GeometryError("algebraic plate side needs its two original descendants")
    first = next((i for i in indices if (i+1)%len(loop) in indices),None)
    if first is None:
        raise GeometryError("algebraic plate descendants are not consecutive")
    ordered = loop[first:]+loop[:first]
    before,after = ordered[:2]
    spans = tuple(model.edges[use.edge].curve if use.forward else model.edges[use.edge].curve.subcurve(1,0)
                  for use in (before,after) if type(model.edges[use.edge].curve) is AlgebraicTrimSpan)
    if (len(spans)!=2 or type(spans[0].carrier) is not LineRange or spans[0].carrier!=spans[1].carrier
            or model.oriented_end_vertex(before)!=vertex or model.oriented_start_vertex(after)!=vertex):
        raise GeometryError("algebraic plate descendants lost their common vertex or carrier")
    carrier = spans[0].carrier
    ordered_stations = tuple(span.stations if span.domain==(0,1) else span.stations[::-1] for span in spans)
    (start,root),(other,end) = ordered_stations
    if (start not in (ZERO,ONE) or end not in (ZERO,ONE) or start==end or root!=other
            or any(set(span.domain)!={0,1} or span.tolerance!=proof.tolerance for span in spans)
            or definition_checksum((carrier,root))!=anchor.station_binding):
        raise GeometryError("algebraic plate descendants do not tile the bound source station")
    p,q = (carrier.exact_point(t) for t in (start.lower,end.lower))
    if (p!=exact_vector(model.vertex_position(model.oriented_start_vertex(before)))
            or q!=exact_vector(model.vertex_position(model.oriented_end_vertex(after)))):
        raise GeometryError("algebraic plate side endpoints changed")
    perimeter = [p]
    for use in ordered[2:]:
        if type(model.edges[use.edge].curve) is not Straight:
            raise GeometryError("algebraic plate joint has a competing perimeter carrier")
        perimeter.append(exact_vector(model.vertex_position(model.oriented_start_vertex(use))))
    center,axis,radial,tangent,radius,start,sweep,normal = _source(proof)
    ruling = proof.endpoint_stations[1-port_index]
    cut,curve = _section_from_line(carrier,anchor.edge_id,(root.lower,root.upper),ruling.authored_point,
                                   port_index,axis,center,radius,sweep,proof.tolerance,lambda: None)
    if cut.station!=root or curve!=edge.curve:
        raise GeometryError("algebraic plate section cannot reproduce its exact shared root")
    _verify_plate_perimeter(perimeter,center,normal,curve,port_index)
    engine = Canonical(proof.level)
    try:
        world = carrier_world(engine,carrier,Box(root.lower,root.upper))
        offset = tuple(Box(box.lo-p,box.hi-p) for p,box in zip(center,world,strict=True))
        angle = _authored_angle(engine,_linear(offset,radial),_linear(offset,tangent),start,sweep)
        ruling_angle,ruling_world = _station(engine,ruling,center,axis,radial,tangent,radius,start,sweep)
    except _BudgetExhausted as error:
        raise GeometryError("algebraic plate stations could not be replayed within the canonical budget") from error
    angles = (angle,ruling_angle) if port_index==0 else (ruling_angle,angle)
    a,b = angles if sweep>0 else angles[::-1]
    low,high = sorted((start,start+sweep))
    if not low<=a.lo<=a.hi<b.lo<=b.hi<=high:
        raise GeometryError("algebraic plate stations left the source cylinder interval")
    return (world,ruling_world) if port_index==0 else (ruling_world,world)
