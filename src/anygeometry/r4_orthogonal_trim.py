"""Reconstruct a material trim from its saved finite axial and circular boundary."""

from fractions import Fraction
from itertools import combinations

from . import r4_trim_membership as trim
from .curves import Arc, Straight
from .cylinder_angular_lifts import exact_ray
from .errors import GeometryError
from .exact_predicates import Box, Canonical, exact, exact_cross, exact_dot, exact_vector
from .line_ranges import LineRange
from .rational_conic_span import RationalConicSpan
from .r4_orthogonal_cuts import ordered_rays
from .r4_support_events import R4SupportRefusal
from .r4_trim_membership import trim_membership_enabled


def certificate_for_loops(model, face_id, support):
    if not trim_membership_enabled():
        return None
    face = model.faces[face_id]
    if len(face.loop)<6 or any(type(model.edges[use.edge].curve) not in (Arc,Straight,RationalConicSpan,LineRange)
                              for loop in (face.loop,*face.holes) for use in loop):
        return None
    origin = exact_vector(support.origin)
    axis,radial = exact_vector(support.axis),exact_vector(support.radial_direction)
    if exact_dot(axis,axis)!=1 or exact_dot(radial,radial)!=1 or exact_dot(axis,radial)!=0:
        return None
    frame = (radial,exact_cross(axis,radial),axis)
    radius = exact(support.radius)
    engine = Canonical(0)
    from .curved_intersections import _exact_circumcircle

    loops,errors = [],[]
    for loop in (face.loop,*face.holes):
        starts = tuple(model.oriented_start_vertex(use) for use in loop)
        ends = tuple(model.oriented_end_vertex(use) for use in loop)
        if len(starts)!=len(set(starts)) or ends!=starts[1:]+starts[:1]:
            raise trim.TrimMembershipRefusal(face_id,"orthogonal_closure","stored loop lacks a simple vertex chain")
        segments = []
        for use,start,end in zip(loop,starts,ends,strict=True):
            curve = model.edges[use.edge].curve
            vertices = (start,curve.via_vertex,end) if type(curve) is Arc else (start,end)
            world = tuple(model.vertex_position(vertex) for vertex in vertices)
            local = tuple(trim._coordinates(point,origin,frame) for point in world)
            x,y,a = local[0]
            u,v,b = local[-1]
            if not (x or y) or not (u or v):
                return None
            first,last = exact_ray(x,y),exact_ray(u,v)
            if type(curve) in (Straight,LineRange):
                if (x,y)!=(u,v) or a==b:
                    return None
                if type(curve) is LineRange:
                    orientation = (0,1) if use.forward else (1,0)
                    if tuple(curve.exact_point(t) for t in orientation)!=tuple(map(exact_vector,world)):
                        return None
                errors.append(trim._radial_error(engine,x*x+y*y,radius))
            elif type(curve) is RationalConicSpan:
                orientation = (0,1) if use.forward else (1,0)
                if tuple(curve.exact_point(t) for t in orientation)!=tuple(map(exact_vector,world)):
                    return None
                center = trim._coordinates(curve.center,origin,frame)
                radial_axis,tangent_axis = curve.radial,curve.tangent
                if (a!=b or first==last or center!=(0,0,a)
                        or exact_dot(radial_axis,axis) or exact_dot(tangent_axis,axis)
                        or exact_dot(radial_axis,tangent_axis) or exact_dot(radial_axis,radial_axis)!=radius**2
                        or exact_dot(tangent_axis,tangent_axis)!=radius**2):
                    return None
                # A finite nonnegative half-angle interval is injective and
                # spans less than pi. Its exact midpoint binds the traversed side.
                midpoint = trim._coordinates(curve.exact_point(Fraction(1,2)),origin,frame)
                trim._positive_sector((local[0],midpoint,local[-1]),face_id)
                errors.append(0)
            else:
                if a!=b or local[1][2]!=a or first==last:
                    return None
                circle = _exact_circumcircle(world)
                if circle is None:
                    return None
                center,_,radius_squared,_,_ = circle
                cx,cy,_ = trim._coordinates(center,origin,frame)
                radial_squared = cx*cx+cy*cy
                if radial_squared>=radius_squared:
                    return None
                trim._positive_sector(local,face_id)
                errors.append(trim._radial_error(engine,radius_squared,radius)+trim._sqrt(engine,radial_squared).hi)
            segments.append(((first,a),(last,b)))
        loops.append(tuple(segments))

    rays = ordered_rays(ray for loop in loops for edge in loop for ray,_ in edge)
    if len(rays)<2 or any(trim._det(a,b)<=0 for a,b in combinations(rays,2)):
        raise trim.TrimMembershipRefusal(face_id,"orthogonal_lift","boundary rays have no common strict minor lift")
    rank = {ray:index for index,ray in enumerate(rays)}
    projected = tuple(tuple(((rank[a],z),(rank[b],h)) for (a,z),(b,h) in loop) for loop in loops)
    heights = [height for edge in loops[0] for _,height in edge]
    low,high = min(heights),max(heights)
    if len(projected)==1 and all(
        (x==u and x in (0,len(rays)-1)) or (a==b and a in (low,high))
        for (x,a),(u,b) in projected[0]
    ):
        # A subdivided rectangle keeps the existing coalesced carrier proof.
        return None
    _check_embedding(face_id,projected)
    trim.record_trim_coverage("admitted:authored_orthogonal_cylinder")
    return trim.OrthogonalCylinderTrim(face_id,support,origin,frame,(rays[0],rays[-1]),
                                      (low,high),radius,max(errors),projected_loops=tuple(loops))


def _check_embedding(face_id, loops):
    indexed = [(i,j,segment) for i,loop in enumerate(loops) for j,segment in enumerate(loop)]
    for (i,j,a),(k,l,b) in combinations(indexed,2):
        bounds = tuple((max(min(*first),min(*second)),min(max(*first),max(*second)))
                       for first,second in zip(zip(*a,strict=True),zip(*b,strict=True),strict=True))
        if any(low>high for low,high in bounds):
            continue
        adjacent = i==k and (l-j in (1,len(loops[i])-1))
        point = tuple(low for low,_ in bounds)
        if not (adjacent and point in a and point in b and all(low==high for low,high in bounds)):
            raise trim.TrimMembershipRefusal(face_id,"orthogonal_closure","projected boundaries cross or touch")
    # Disjoint loops cannot change containment along a boundary. Half-open
    # crossings also handle a test vertex that shares another loop's height.
    def contains(loop, point):
        u,z = point
        return sum(x==y and x>u and min(a,b)<=z<max(a,b) for (x,a),(y,b) in loop)%2==1
    for i,hole in enumerate(loops[1:],1):
        point = hole[0][0]
        if not contains(loops[0],point) or any(contains(other,point) for j,other in enumerate(loops[1:],1) if j!=i):
            raise trim.TrimMembershipRefusal(face_id,"orthogonal_closure","projected hole is outside or nested")


def projection_candidates(certificate, ray, height):
    if not trim_membership_enabled():
        raise GeometryError("orthogonal cylinder projection requires active R4 trim membership")
    candidates, crossings = [],0
    start,end = certificate.sides
    in_wedge = trim._det(start,ray)>=0 and trim._det(ray,end)>=0
    for loop in certificate.projected_loops:
        for (a,low),(b,high) in loop:
            if a==b:
                low,high = sorted((low,high))
                if a==ray and low<=height<=high:
                    return ((ray,height),)
                if in_wedge and low<=height<high and trim._det(ray,a)>0:
                    crossings += 1
                candidates.append((a,max(low,min(high,height))))
            else:
                first,last = (a,b) if trim._det(a,b)>0 else (b,a)
                if trim._det(first,ray)>=0 and trim._det(ray,last)>=0:
                    if height==low:
                        return ((ray,height),)
                    candidates.append((ray,low))
                else:
                    candidates.extend(((first,low),(last,low)))
    return ((ray,height),) if crossings%2 else tuple(dict.fromkeys(candidates))


def point_relation(certificate, ray, height):
    """Exact projected material relation in the established minor chart."""
    start,end = certificate.sides
    if trim._det(start,ray)<0 or trim._det(ray,end)<0:
        return "Exterior"
    crossings = 0
    for loop in certificate.projected_loops:
        for (a,low),(b,high) in loop:
            if a==b:
                low,high = sorted((low,high))
                if a==ray and low<=height<=high:
                    return "Boundary"
                if low<=height<high and trim._det(ray,a)>0:
                    crossings += 1
            elif low==height and trim._det(a,ray)*trim._det(ray,b)>=0:
                return "Boundary"
    return "Interior" if crossings%2 else "Exterior"


def generator_sections(certificate, ray):
    """Closed axial components on a constant exact ray of a notched trim."""
    start,end = certificate.sides
    if trim._det(start,ray)<0 or trim._det(ray,end)<0:
        return ()
    knots = set()
    for loop in certificate.projected_loops:
        for (a,low),(b,high) in loop:
            if a==b:
                if a==ray:
                    knots.update((low,high))
            elif trim._det(a,ray)*trim._det(ray,b)>=0:
                knots.add(low)
    heights = sorted(knots)
    intervals = []
    for low,high in zip(heights,heights[1:]):
        if point_relation(certificate,ray,(low+high)/2)=="Exterior":
            continue
        if intervals and intervals[-1][1]==low:
            intervals[-1] = intervals[-1][0],high
        else:
            intervals.append((low,high))
    isolated = ((height,height) for height in heights
                if not any(low<=height<=high for low,high in intervals))
    return tuple(sorted((*intervals,*isolated)))


def section_rays(certificate, height, tolerance):
    """Intersect the open interior-height section with every stored ruling."""
    if not trim_membership_enabled():
        raise GeometryError("orthogonal cylinder sections require active R4 trim membership")
    clearance = tolerance+certificate.boundary_error
    crossings = []
    for loop in certificate.projected_loops:
        for (a,lo),(b,hi) in loop:
            if a!=b:
                if abs(height-lo)<=clearance:
                    raise R4SupportRefusal("later cap meets a retained horizontal boundary's axial clearance band")
            elif min(lo,hi)<height<max(lo,hi):
                crossings.append(a)
    rays = ordered_rays(crossings)
    if len(rays)!=len(crossings) or len(rays)%2:
        raise R4SupportRefusal("retained cylinder section lacks distinct paired ruling crossings")
    return tuple(zip(rays[::2],rays[1::2],strict=True))


def _projected_distance(engine, certificate, x, y, z):
    ends = {}
    distances = []
    for loop in certificate.projected_loops:
        for (a,low),(b,high) in loop:
            for ray in (a,b):
                if ray not in ends:
                    ends[ray] = trim._endpoint_squared(engine,x,y,certificate.radius,ray)
            if a==b:
                separation = max(min(low,high)-z,z-max(low,high),0)
                radial = ends[a]
            else:
                separation = z-low
                first,last = (a,b) if trim._det(a,b)>0 else (b,a)
                if first.x*y-first.y*x>=0 and x*last.y-y*last.x>=0:
                    radial = engine.square(engine.sub(trim._sqrt(engine,x*x+y*y),certificate.radius))
                else:
                    radial = Box(min(ends[a].lo,ends[b].lo),min(ends[a].hi,ends[b].hi))
            distances.append(Box(radial.lo+separation**2,radial.hi+separation**2))
    return Box(min(b.lo for b in distances),min(b.hi for b in distances))


def decide(engine, certificate, local, tolerance):
    if not trim_membership_enabled():
        raise GeometryError("orthogonal cylinder classification requires active R4 trim membership")
    x,y,z = local
    if x.lo<=0<=x.hi and y.lo<=0<=y.hi:
        return None
    squared = _projected_distance(engine,certificate,*map(trim._midpoint,local))
    error = certificate.boundary_error+sum(point.width for point in local)/2
    if tolerance>=error and squared.hi<=(tolerance-error)**2:
        return trim.Membership("Boundary",squared,error,engine.level)
    if squared.lo<=(tolerance+error)**2:
        return None
    start,end = certificate.sides
    first = trim._linear((x,y),(-start.y,start.x))
    last = trim._linear((x,y),(end.y,-end.x))
    low,high = certificate.heights
    if first.hi<0 or last.hi<0 or z.hi<low or z.lo>high:
        return trim.Membership("Exterior",squared,error,engine.level)
    if first.lo<=0 or last.lo<=0:
        return None
    crossings = 0
    for loop in certificate.projected_loops:
        for (ray,a),(other,b) in loop:
            if ray!=other:
                continue
            low,high = sorted((a,b))
            if z.hi<low or z.lo>=high:
                continue
            right = trim._linear((x,y),(ray.y,-ray.x))
            if right.hi<0:
                continue
            if right.lo<=0 or z.lo<low or z.hi>=high:
                return None
            crossings += 1
    return trim.Membership("Interior" if crossings%2 else "Exterior",squared,error,engine.level)
