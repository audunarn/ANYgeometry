"""Source-bound minor cylinder trims between two continuous cap chains."""

from fractions import Fraction
from functools import cmp_to_key
from math import dist, isfinite
from dataclasses import dataclass

import numpy as np

from .analytic_roots import _derivative, isolate_real_roots
from .curves import Arc, Straight
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .cylinder_angular_lifts import exact_ray
from .r4_trim_membership import (CylinderTrim, Membership, TrimMembershipRefusal, _coordinates,
                                 _det, _linear, _midpoint, _positive_sector, _sqrt,
                                 record_trim_coverage, trim_membership_enabled)
from .rational_conic_span import RationalConicSpan


@dataclass(frozen=True, slots=True, kw_only=True)
class ObliqueCylinderTrim(CylinderTrim):
    """A minor sector bounded by exact rulings and two piecewise affine cap chains."""

    cap_sources: tuple
    cells: tuple
    rulings: tuple
    orientation: int


@dataclass(frozen=True, slots=True)
class CapPiece:
    edge: int
    curve: object
    sides: tuple
    vertices: tuple
    plane: tuple


@dataclass(frozen=True, slots=True)
class CapCell:
    sides: tuple
    radial: tuple
    lower: CapPiece
    upper: CapPiece


def _require(condition, face_id, reason):
    if not condition:
        raise TrimMembershipRefusal(face_id,"oblique_source",reason)


def _minor_contains(sides, ray):
    return _det(sides[0],ray) >= 0 and _det(ray,sides[1]) >= 0


def _minor_interior(sides, ray):
    return _det(sides[0],ray)>0 and _det(ray,sides[1])>0


def _height_range(engine, plane, radial, sides, radius):
    offset,mx,my = plane
    values = [engine.box(offset+mx*x+my*y) for x,y in radial]
    if mx or my:
        norm = _sqrt(engine,mx*mx+my*my)
        for sign in (-1,1):
            if _minor_interior(sides,exact_ray(sign*mx,sign*my)):
                values.append(engine.add(offset,engine.mul(sign*radius,norm)))
    return Box(min(value.lo for value in values),max(value.hi for value in values))


def _ellipse_endpoint_error(engine, curve, u, v, points, radius):
    """Bound Hausdorff error against the same ellipse restricted to the vertex rays."""
    start = exact(curve.start_angle)
    angles = start,start+exact(curve.sweep_angle)
    errors = []
    for (x,y,_),angle in zip(points,angles,strict=True):
        cosine = (x*u[0]+y*u[1])/radius**2
        sine = (x*v[0]+y*v[1])/radius**2
        si,co = engine.sincos(angle)
        forward = engine.add(engine.mul(cosine,co),engine.mul(sine,si))
        lateral = engine.sub(engine.mul(sine,co),engine.mul(cosine,si))
        if forward.lo<=0:
            raise _BudgetExhausted()
        delta = engine.atan2(lateral,forward)
        errors.append(max(abs(delta.lo),abs(delta.hi)))
    # Both signed sweeps are minor and the endpoint angular corrections are
    # in (-pi/2, pi/2). Linear interpolation supplies the correspondence.
    return max(errors)*sum(abs(x) for x in (*u,*v))


def _cap(engine, model, face_id, edge, origin, frame, radius):
    curve = edge.curve
    points = tuple(_coordinates(model.vertex_position(index),origin,frame) for index in (edge.start,edge.end))
    _require(all(x*x+y*y==radius**2 for x,y,_ in points),face_id,
             "cap vertices do not lie exactly on the cylinder")
    a,b = (exact_ray(x,y) for x,y,_ in points)
    determinant = _det(a,b)
    _require(bool(determinant),face_id,"cap endpoints do not bind a strict minor wedge")
    sides = (a,b) if determinant>0 else (b,a)
    if type(curve) is Arc:
        from .curved_intersections import _exact_circumcircle

        world = tuple(model.vertex_position(i) for i in (edge.start,curve.via_vertex,edge.end))
        via = _coordinates(world[1],origin,frame)
        circle = _exact_circumcircle(world)
        _require(points[0][2]==via[2]==points[1][2] and circle is not None,
                 face_id,"authored circular cap is not horizontal")
        center = _coordinates(circle[0],origin,frame)
        _require(center[:2]==(0,0) and circle[2]==radius**2 and _positive_sector(
            (points[0],via,points[1]),face_id)==sides,face_id,"authored cap differs from the cylinder minor wedge")
        return sides,(center[2],0,0),points,0

    ellipse = type(curve) is EllipticArc
    axes = (curve.u_vector,curve.v_vector) if ellipse else (curve.radial,curve.tangent)
    u,v = (tuple(exact_dot(axis,basis) for basis in frame) for axis in axes)
    center = _coordinates(curve.center,origin,frame)
    r2 = radius**2
    _require(center[:2]==(0,0) and exact_dot(u[:2],u[:2])==exact_dot(v[:2],v[:2])==r2
             and exact_dot(u[:2],v[:2])==0,face_id,"cap has no exact circular projection on the cylinder")
    mx,my = ((cu*u[2]+cv*v[2])/r2 for cu,cv in zip(u[:2],v[:2],strict=True))
    plane = center[2],mx,my
    _require(all(z==center[2]+mx*x+my*y for x,y,z in points),face_id,"cap vertices differ from their exact plane")
    orientation = u[0]*v[1]-u[1]*v[0]
    if ellipse:
        sweep = exact(curve.sweep_angle)
        _require(abs(sweep)<engine.pi().lo and sweep*orientation*determinant>0,
                 face_id,"elliptic cap sweep differs from the authored minor wedge")
        error = _ellipse_endpoint_error(engine,curve,u,v,points,radius)
    else:
        first,last = curve.domain
        _require(1+first*last>0 and (last-first)*orientation*determinant>0,
                 face_id,"conic cap sweep differs from the authored minor wedge")
        _require(tuple(_coordinates(curve.exact_point(t),origin,frame) for t in (0,1))==points,
                 face_id,"conic cap endpoints differ from their exact vertices")
        error = 0
    return sides,plane,points,error


def _tile_cap(face_id, pieces):
    successors = {piece.sides[0]:piece for piece in pieces}
    incoming = {piece.sides[1] for piece in pieces}
    heads,tails = set(successors)-incoming,incoming-set(successors)
    _require(len(successors)==len(incoming)==len(pieces) and len(heads)==len(tails)==1,
             face_id,"oblique cap pieces do not form one angular chain")
    first,last = next(iter(heads)),next(iter(tails))
    _require(_det(first,last)>0,face_id,"oblique cap pieces do not form a minor wedge")
    ordered = []
    current = first
    for _ in pieces:
        _require(current in successors,face_id,"oblique cap pieces leave a gap")
        piece = successors[current]
        next_ray = piece.sides[1]
        _require(_det(first,next_ray)>0 and _det(next_ray,last)>=0,
                 face_id,"oblique cap piece leaves its source wedge")
        if ordered:
            _require(_cap_corner(ordered[-1],current)==_cap_corner(piece,current),face_id,
                     "oblique cap pieces do not share their source vertex")
        ordered.append(piece)
        current = next_ray
    _require(current==last,face_id,"oblique cap pieces do not reach their last ray")
    return (first,last),tuple(ordered)


def _cap_corner(piece, ray):
    return next((vertex,point) for vertex,point in piece.vertices if exact_ray(*point[:2])==ray)


def _cap_cells(engine, face_id, sides, first, second, radius):
    radial = {exact_ray(*point[:2]):point[:2] for chain in (first,second)
              for piece in chain for _,point in piece.vertices}
    # Every ray is in the same certified minor wedge, where determinant order is transitive.
    rays = sorted(radial,key=cmp_to_key(lambda a,b: -_det(a,b)))
    cells = []
    left_index = right_index = 0
    for a,b in zip(rays,rays[1:]):
        if a==first[left_index].sides[1]:
            left_index += 1
        if a==second[right_index].sides[1]:
            right_index += 1
        cells.append(CapCell((a,b),(radial[a],radial[b]),first[left_index],second[right_index]))

    leading = cells[0]
    separation = _height_range(engine,_cap_gap(leading),leading.radial,leading.sides,radius)
    swapped = separation.hi<=0 and separation.lo<0
    if swapped:
        cells = [CapCell(cell.sides,cell.radial,cell.upper,cell.lower) for cell in cells]
    for cell in cells:
        axial,mx,my = _cap_gap(cell)
        separation = _height_range(engine,(axial,mx,my),cell.radial,cell.sides,radius)
        _require(separation.lo>=0 and separation.hi>0,face_id,"cap profiles cross or coincide inside the wedge")
        _require(all(ray in sides or axial+mx*x+my*y>0
                     for ray,(x,y) in zip(cell.sides,cell.radial,strict=True)),face_id,
                 "cap profiles meet at an interior join")
        if (mx or my) and _minor_interior(cell.sides,exact_ray(-mx,-my)):
            _require(axial>0 and axial**2>radius**2*(mx*mx+my*my),face_id,
                     "cap profiles touch inside the wedge")
    return tuple(cells),swapped


def certificate_for_loop(model, face_id, support, loop):
    if not trim_membership_enabled():
        return None
    edges = tuple(model.edges[use.edge] for use in loop)
    caps = tuple(edge for edge in edges if type(edge.curve) is not Straight)
    if any(type(edge.curve) not in (Arc,EllipticArc,RationalConicSpan) for edge in caps):
        return None
    axis = exact_vector(support.axis)
    # Keep the existing horizontal-cap readers responsible for their domains.
    vectors = tuple(vector for edge in caps for vector in
                    ((edge.curve.u_vector,edge.curve.v_vector) if type(edge.curve) is EllipticArc else
                     (edge.curve.radial,edge.curve.tangent) if type(edge.curve) is RationalConicSpan else ()))
    if not any(exact_dot(axis,exact_vector(vector)) for vector in vectors):
        return None
    origin,radial = exact_vector(support.origin),exact_vector(support.radial_direction)
    _require(exact_dot(axis,axis)==exact_dot(radial,radial)==1 and exact_dot(axis,radial)==0,
             face_id,"oblique cap needs an exact cylinder frame")
    frame = radial,exact_cross(axis,radial),axis
    radius = exact(support.radius)
    _require(all(model.oriented_end_vertex(a)==model.oriented_start_vertex(b)
                 for a,b in zip(loop,(*loop[1:],loop[0]),strict=True)),face_id,"oblique source loop is open")
    rulings = {}
    for edge in edges:
        if type(edge.curve) is not Straight:
            continue
        (x,y,lo),(u,v,hi) = tuple(_coordinates(model.vertex_position(i),origin,frame) for i in (edge.start,edge.end))
        _require((x,y)==(u,v) and x*x+y*y==radius**2 and lo!=hi,
                 face_id,"oblique cap lacks an exact finite ruling")
        rulings.setdefault(exact_ray(x,y),[]).append(tuple(sorted((lo,hi))))
    engine = Canonical(L_MAX)
    try:
        groups = {True:[],False:[]}
        error = 0
        for use,edge in zip(loop,edges,strict=True):
            if type(edge.curve) is Straight:
                continue
            sides,plane,points,bound = _cap(engine,model,face_id,edge,origin,frame,radius)
            vertices = tuple(zip((edge.start,edge.end),points,strict=True))
            start = points[0 if use.forward else 1]
            groups[exact_ray(*start[:2])==sides[0]].append(CapPiece(edge.id,edge.curve,sides,vertices,plane))
            error = max(error,bound)
        sides,low = _tile_cap(face_id,groups[True])
        upper_sides,high = _tile_cap(face_id,groups[False])
        _require(sides==upper_sides and set(rulings)<=set(sides),face_id,"cap and ruling rays differ")
        cells,swapped = _cap_cells(engine,face_id,sides,low,high,radius)
        if swapped:
            low,high = high,low
        lines = []
        for ray,lower_piece,upper_piece in zip(sides,(low[0],low[-1]),(high[0],high[-1]),strict=True):
            lower_vertex,(x,y,bottom) = _cap_corner(lower_piece,ray)
            upper_vertex,(_,_,top) = _cap_corner(upper_piece,ray)
            pieces = sorted(rulings.get(ray,()))
            if bottom==top:
                _require(not pieces and lower_vertex==upper_vertex,face_id,"cap contact lacks one shared vertex")
            else:
                _require(bool(pieces) and pieces[0][0]==bottom and pieces[-1][1]==top
                         and all(a[1]==b[0] for a,b in zip(pieces,pieces[1:])),
                         face_id,"ruling partitions do not join the two cap profiles")
            lines.append((x,y,bottom,top))
        _require(error<=exact(model.tolerance.effective_surface_residual()),face_id,"oblique cap endpoint lift exceeds the surface residual")
        lower = min(_height_range(engine,cell.lower.plane,cell.radial,cell.sides,radius).lo for cell in cells)
        upper = max(_height_range(engine,cell.upper.plane,cell.radial,cell.sides,radius).hi for cell in cells)
    except _BudgetExhausted as exc:
        raise TrimMembershipRefusal(face_id,"oblique_source","cap endpoint lift is unresolved") from exc
    record_trim_coverage("admitted:oblique_cylinder_sector")
    lower_use = next(use for use in loop if use.edge==low[0].edge)
    _,(x,y,_) = low[0].vertices[0 if lower_use.forward else 1]
    increasing = exact_ray(x,y)==sides[0]
    positive_chart = exact(support.sweep_angle)*exact(support.height)>0
    return ObliqueCylinderTrim(face_id,support,origin,frame,sides,(lower,upper),radius,error,
                              cap_sources=(low,high),cells=cells,rulings=tuple(lines),
                              orientation=1 if increasing==positive_chart else -1)


def _projected_xy(engine, radius, x, y):
    radius_at_point = _sqrt(engine,engine.add(engine.square(x),engine.square(y)))
    return engine.div(engine.mul(radius,x),radius_at_point),engine.div(engine.mul(radius,y),radius_at_point)


def _height(engine, plane, x, y):
    return engine.add(plane[0],_linear((x,y),plane[1:]))


def _height_limits(engine, cert, x, y):
    possible = tuple(cell for cell in cert.cells
                     if _linear((x,y),(-cell.sides[0].y,cell.sides[0].x)).hi>=0
                     and _linear((x,y),(cell.sides[1].y,-cell.sides[1].x)).hi>=0)
    if not possible:
        raise _BudgetExhausted()
    px,py = _projected_xy(engine,cert.radius,x,y)
    low = tuple(_height(engine,cell.lower.plane,px,py) for cell in possible)
    high = tuple(_height(engine,cell.upper.plane,px,py) for cell in possible)
    return Box(min(v.lo for v in low),max(v.hi for v in low)),Box(min(v.lo for v in high),max(v.hi for v in high))


def _boundary_distance(engine, cert, x, y, z):
    ruling = min((x-a)**2+(y-b)**2+(z-min(max(z,lo),hi))**2 for a,b,lo,hi in cert.rulings)
    ray = exact_ray(x,y)
    if _minor_contains(cert.sides,ray):
        px,py = _projected_xy(engine,cert.radius,engine.box(x),engine.box(y))
        same_ray = engine.square(engine.sub(_sqrt(engine,x*x+y*y),cert.radius))
    lows,highs = [ruling],[ruling]
    for chain in cert.cap_sources:
        for piece in chain:
            offset,mx,my = piece.plane
            plane_distance = (z-offset-mx*x-my*y)**2/(1+mx*mx+my*my)
            if _minor_contains(piece.sides,ray):
                lows.append(max(plane_distance,same_ray.lo))
                at_ray = engine.add(same_ray,engine.square(engine.sub(z,_height(engine,piece.plane,px,py))))
                highs.append(at_ray.hi)
            else:
                corners = tuple(((x-a)**2+(y-b)**2,c) for _,(a,b,c) in piece.vertices)
                lows.append(max(plane_distance,min(d for d,_ in corners)))
                highs.append(min(d+(z-c)**2 for d,c in corners))
    return Box(min(lows),min(highs))


def _cap_candidates(cert, piece, target):
    from ._r4_curve_face import _semicircle_polynomials
    from .r4_coincident_curve import _rational_chart
    from .r4_nonparallel_cylinders import _mul

    (x,y,_),(a,b,_) = (_cap_corner(piece,ray)[1] for ray in piece.sides)
    determinant = x*b-y*a
    limit = determinant/(cert.radius**2+x*a+y*b+determinant)
    offset,mx,my = piece.plane
    chart = _rational_chart((0,0,offset),(x,y,mx*x+my*y),(-y,x,my*x-mx*y),
                            *_semicircle_polynomials(Fraction(1),limit))
    base = chart.denominator
    derivative = _derivative(base)
    stationary = [Fraction(0)]*6
    for row,coord in zip(zip(*chart.numerator,strict=True),target,strict=True):
        residual = tuple(a-coord*b for a,b in zip(row,base,strict=True))
        # ``_derivative`` drops vanishing leading coefficients, so the two
        # products can differ in length: subtract them as polynomials.
        first,second = _mul(_derivative(residual),base),_mul(residual,derivative)
        size = max(len(first),len(second))
        velocity = tuple(a-b for a,b in zip(first+(0,)*(size-len(first)),
                                           second+(0,)*(size-len(second)),strict=True))
        for i,value in enumerate(_mul(residual,velocity)):
            stationary[i] += value
    if any(stationary):
        for root in isolate_real_roots(stationary,interval=(0,1),tolerance=Fraction(1,2**112)):
            if root.lower==root.upper and root.lower in (0,1):
                continue  # Exact cap vertices are included separately.
            yield chart.point(Box(root.lower,root.upper))


def _boundary_candidates(engine, cert, target):
    points = [tuple(engine.box(c) for c in (a,b,min(max(target[2],lo),hi))) for a,b,lo,hi in cert.rulings]
    for chain in cert.cap_sources:
        for piece in chain:
            points.extend(tuple(map(engine.box,point)) for _,point in piece.vertices)
            points.extend(_cap_candidates(cert,piece,target))
    return tuple(dict.fromkeys(points))


def _distance_squared(engine, point, target):
    result = engine.box(0)
    for a,b in zip(point,target,strict=True):
        result = engine.add(result,engine.square(engine.sub(a,b)))
    return result


def decide(engine, certificate, local, tolerance):
    if not trim_membership_enabled():
        raise GeometryError("oblique cylinder trim requires active R4 membership")
    x,y,z = local
    if x.lo<=0<=x.hi and y.lo<=0<=y.hi:
        return None
    midpoint = tuple(map(_midpoint,local))
    distance = _boundary_distance(engine,certificate,*midpoint)
    error = certificate.boundary_error+sum(box.width for box in local)/2
    if distance.lo<=(tolerance+error)**2 and (tolerance<error or distance.hi>(tolerance-error)**2):
        candidates = tuple(_distance_squared(engine,point,midpoint)
                           for point in _boundary_candidates(engine,certificate,midpoint))
        distance = Box(min(value.lo for value in candidates),min(value.hi for value in candidates))
    if tolerance>=error and distance.hi<=(tolerance-error)**2:
        return Membership("Boundary",distance,error,engine.level)
    if distance.lo<=(tolerance+error)**2:
        return None
    a,b = certificate.sides
    left,right = _linear((x,y),(-a.y,a.x)),_linear((x,y),(b.y,-b.x))
    if left.hi<0 or right.hi<0:
        return Membership("Exterior",distance,error,engine.level)
    low,high = _height_limits(engine,certificate,x,y)
    if z.hi<low.lo or high.hi<z.lo:
        return Membership("Exterior",distance,error,engine.level)
    if left.lo>0 and right.lo>0 and low.hi<z.lo and z.hi<high.lo:
        return Membership("Interior",distance,error,engine.level)
    return None


def project(cert, point, tolerance, *, incidence=False):
    """Certify the nearest point on the projected trim within its source bound."""
    if not trim_membership_enabled():
        raise GeometryError("oblique cylinder projection requires active R4 membership")
    from .r4_cone_trim import require_native_extent, _rounded_rows, projection_within_tolerance
    from .r4_cylinder_projection import chart_coordinates

    target = _coordinates(point,cert.origin,cert.frame)
    x,y,z = target
    if not (x or y) or (not incidence and cert.boundary_error>tolerance):
        raise TrimMembershipRefusal(cert.face_id,"oblique_projection","azimuth or cap output tolerance is unresolved")
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            bx,by = engine.box(x),engine.box(y)
            limits = _height_limits(engine,cert,bx,by) if _minor_contains(cert.sides,exact_ray(x,y)) else None
            if limits is not None and limits[0].hi<=z<=limits[1].lo:
                px,py = _projected_xy(engine,cert.radius,bx,by)
                nearest = px,py,engine.box(z)
            else:
                candidates = tuple(_boundary_candidates(engine,cert,target))
                distances = tuple(engine.sqrt(_distance_squared(engine,row,target)) for row in candidates)
                best = min(range(len(candidates)),key=lambda i: distances[i].hi)
                if any(bound.lo<=distances[best].hi+2*cert.boundary_error
                       for i,bound in enumerate(distances) if i!=best):
                    continue
                nearest = candidates[best]
            if incidence and not projection_within_tolerance(
                engine, target, nearest, tolerance, cert.boundary_error
            ):
                return None
            require_native_extent(engine,cert,nearest,tolerance)
            world = tuple(engine.add(origin,_linear(nearest,basis))
                          for origin,basis in zip(cert.origin,zip(*cert.frame),strict=True))
            projected = np.asarray(_rounded_rows(world))
            uv = chart_coordinates(engine,cert.support,*nearest)
            distance = dist(projected,point)
            if not isfinite(distance):
                raise _BudgetExhausted()
            return projected,uv,distance
        except _BudgetExhausted:
            continue
    raise TrimMembershipRefusal(cert.face_id,"oblique_projection","closest station or chart lift remains unresolved")


def _cap_gap(cell):
    return tuple(hi-lo for lo,hi in zip(cell.lower.plane,cell.upper.plane,strict=True))


def _authored_chart_area(engine, cert):
    """Enclose the exact integral of the piecewise axial gap."""
    integral = engine.box(0)
    for cell in cert.cells:
        a,b = cell.sides
        (x0,y0),(x1,y1) = cell.radial
        axial,mx,my = _cap_gap(cell)
        angle = engine.atan2(_det(a,b),exact_dot((a.x,a.y),(b.x,b.y)))
        integral = engine.add(integral,engine.add(engine.mul(axial,angle),mx*(y1-y0)+my*(x0-x1)))
    scale = abs(exact(cert.support.sweep_angle)*exact(cert.support.height))
    return engine.div(integral,scale)


def _cap_clearance(engine, certificate, angles, rank, tolerance, sweep, height):
    low,high = certificate.cap_sources
    overlaps = {(cell.lower.edge,cell.upper.edge):cell for cell in certificate.cells}
    for first in low:
        for second in high:
            if {vertex for vertex,_ in first.vertices}&{vertex for vertex,_ in second.vertices}:
                # The source proof admits a common vertex only at the end of
                # the loop's two adjacent cap chains.
                continue
            a,b = first.sides
            c,d = second.sides
            if max(angles[c].lo-angles[b].hi,angles[a].lo-angles[d].hi)>tolerance:
                continue
            slope = max(sum(map(abs,piece.plane[1:])) for piece in (first,second))
            # At nearby angular stations, a vertical gap can contract by at
            # most the maximum chart slope times their angular separation.
            required = tolerance*(height+certificate.radius*sweep*slope)
            overlap = overlaps.get((first.edge,second.edge))
            if overlap is not None:
                gap = _height_range(engine,_cap_gap(overlap),overlap.radial,overlap.sides,certificate.radius).lo
            else:
                ends = (b,c) if rank[b]<=rank[c] else (a,d)
                gap = abs(_cap_corner(second,ends[1])[1][2]-_cap_corner(first,ends[0])[1][2])
            if gap<=required:
                return False
    return True


def validate_model_chart(model, certificate, policy):
    """Prove the model's chart area and clearance from the authored cap chains."""
    if not trim_membership_enabled():
        raise GeometryError("oblique model validation requires active R4 membership")
    height,sweep = abs(exact(certificate.support.height)),abs(exact(certificate.support.sweep_angle))
    tolerance = exact(policy.parameter)
    face_id = certificate.face_id
    for use in model.faces[face_id].loop:
        edge = model.edges[use.edge]
        if type(edge.curve) is Straight:
            a,b = (exact_vector(model.vertex_position(v)) for v in (edge.start,edge.end))
            axial = abs(exact_dot(tuple(y-x for x,y in zip(a,b,strict=True)),certificate.frame[2]))
            if axial<=height*tolerance:
                raise TrimMembershipRefusal(face_id,"oblique_clearance","authored ruling is below the chart tolerance")
    absolute = max(exact(policy.area),exact(policy.length)**2)
    relative = max(exact(policy.relative_area),exact(policy.relative_length)**2)
    depth = (certificate.heights[1]-certificate.heights[0])/height
    anchor = certificate.sides[0]
    rays = (anchor,*(cell.sides[1] for cell in certificate.cells))
    rank = {ray:index for index,ray in enumerate(rays)}
    pieces = tuple(piece for chain in certificate.cap_sources for piece in chain)
    failure = "oblique_area"
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            angles = {ray:engine.div(engine.atan2(_det(anchor,ray),exact_dot((anchor.x,anchor.y),(ray.x,ray.y))),
                                     sweep) for ray in rays}
            extent = angles[rays[-1]].hi
            threshold = max(absolute,relative*(depth**2+extent**2))
            area = _authored_chart_area(engine,certificate)
            if area.lo<=threshold:
                continue
            failure = "oblique_clearance"
            if any(angles[piece.sides[1]].lo-angles[piece.sides[0]].hi<=tolerance for piece in pieces):
                continue
            if _cap_clearance(engine,certificate,angles,rank,tolerance,sweep,height):
                return
        except _BudgetExhausted:
            continue
    raise TrimMembershipRefusal(face_id,failure,"authored oblique loop does not clear the model chart tolerance")


def arrange_authored_cell(domain, traces, points, tolerance, area_tolerance, check):
    if not trim_membership_enabled():
        raise GeometryError("oblique cylinder arrangement requires active R4 membership")
    from .material_arrangement import ArrangementCell, MaterialArrangement
    from .r4_coincident_curve import _native_extent

    check()
    cert = domain._r4_trim_certificate()
    if traces or points:
        from .r4_oblique_cuts import arrange_oblique_cut
        return arrange_oblique_cut(domain,traces,points,tolerance,area_tolerance,check).arrangement
    _native_extent(cert,exact(tolerance))
    for level in range(L_MAX+1):
        check()
        engine = Canonical(level)
        area = _authored_chart_area(engine,cert)
        output = float(_midpoint(area))
        if area.lo>exact(tolerance)**2 and max(abs(exact(output)-a) for a in (area.lo,area.hi))<=exact(area_tolerance):
            paths = domain.boundaries[0]
            forward = cert.orientation>0
            order = range(len(paths)) if forward else reversed(range(len(paths)))
            cell = ArrangementCell(tuple((i,forward) for i in order),())
            return MaterialArrangement(domain.face_id,paths,(cell,),output,tolerance,area_tolerance,
                                       cert.support,cert.orientation)
    raise TrimMembershipRefusal(cert.face_id,"cycle_cover","oblique cylinder area remains unresolved")
