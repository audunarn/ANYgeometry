"""Prove rectangular cylindrical trim from authored horizontal cap pieces."""
from fractions import Fraction

from .curves import Arc, Straight
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .line_ranges import LineRange
from .nurbs import NurbsCurve
from .rational_conic_span import RationalConicSpan
from . import r4_trim_membership as trim
from .r4_trim_membership import trim_membership_enabled


def certificate_for_arc_rectangle(model, face_id, support, loop):
    """Distinguish a partitioned rectangle from other authored orthogonal loops."""
    if not trim_membership_enabled():
        raise GeometryError("partitioned Arc cap binding requires active R4 trim membership")
    origin = exact_vector(support.origin)
    radial,axis = exact_vector(support.radial_direction),exact_vector(support.axis)
    frame = radial,exact_cross(axis,radial),axis
    heights,rays = set(),set()
    for use in loop:
        edge = model.edges[use.edge]
        a,b = (trim._coordinates(model.vertex_position(v),origin,frame) for v in (edge.start,edge.end))
        if type(edge.curve) is Arc and a[2]==b[2]:
            heights.add(a[2])
        elif type(edge.curve) in (Straight,LineRange) and a[:2]==b[:2] and a[2]!=b[2] and any(a[:2]):
            rays.add(trim.exact_ray(*a[:2]))
        else:
            return None
    if len(heights)!=2 or len(rays)!=2:
        return None
    return certificate(model,face_id,support,loop)


def certificate(model, face_id, support, loop):
    if not trim_membership_enabled():
        raise GeometryError("partitioned cap binding requires active R4 trim membership")
    from .curved_intersections import _exact_circumcircle

    def refuse(reason):
        raise trim.TrimMembershipRefusal(face_id, "partitioned_cap", reason)

    origin = exact_vector(support.origin)
    radial, axis = exact_vector(support.radial_direction), exact_vector(support.axis)
    frame = radial, exact_cross(axis, radial), axis
    if (exact_dot(radial, radial) != 1 or exact_dot(axis, axis) != 1 or exact_dot(axis, radial)
            or frame[1] != exact_vector(support.circumferential_direction)):
        refuse("stored cylinder frame is not exactly orthonormal")
    radius = exact(support.radius)
    rulings, caps = [], {}
    boundary_error = Fraction(0)
    engine = Canonical(0)
    for use, following in zip(loop, (*loop[1:], loop[0]), strict=True):
        if model.oriented_end_vertex(use) != model.oriented_start_vertex(following):
            refuse("authored vertices do not close")
        edge = model.edges[use.edge]
        points = tuple(model.vertex_position(vertex) for vertex in (edge.start, edge.end))
        a,b = (trim._coordinates(p, origin, frame) for p in points)
        if not any(a[:2]) or not any(b[:2]):
            refuse("an authored endpoint lies on the cylinder axis")
        first, last = (trim.exact_ray(*endpoint[:2]) for endpoint in (a,b))
        curve = edge.curve
        if type(curve) in (Straight,LineRange):
            trim._check_retained_ruling(curve,points,face_id)
            if a[:2] != b[:2] or a[2] == b[2]:
                refuse("straight edge does not lie along a finite ruling")
            rulings.append((first, tuple(sorted((a[2], b[2])))))
            boundary_error = max(boundary_error,trim._radial_error(engine,a[0]**2+a[1]**2,radius))
            continue
        if a[2] != b[2]:
            refuse("a cap does not have constant height")
        det = trim._det(first, last)
        if not det:
            refuse("a cap piece does not span a strict minor sector")
        expected = (first, last) if det > 0 else (last, first)
        if type(curve) is Arc:
            via = model.vertex_position(curve.via_vertex)
            circle = _exact_circumcircle((points[0], via, points[1]))
            middle = trim._coordinates(via, origin, frame)
            if circle is None or middle[2]!=a[2] or not any(middle[:2]):
                refuse("authored cap piece lacks a horizontal circle and projected via ray")
            x,y,z = trim._coordinates(circle[0],origin,frame)
            center_squared = x*x+y*y
            if z!=a[2] or center_squared>=circle[2] or trim._positive_sector((a,middle,b),face_id)!=expected:
                refuse("authored cap piece does not prove a radial projection on its minor branch")
            error = trim._radial_error(engine,circle[2],radius)+trim._sqrt(engine,center_squared).hi
            boundary_error = max(boundary_error,error)
        elif type(curve) is RationalConicSpan:
            center = trim._coordinates(curve.center, origin, frame)
            u, v = (tuple(exact_dot(vector, basis) for basis in frame)
                    for vector in (curve.radial, curve.tangent))
            slope = u[0]*v[1]-u[1]*v[0]
            if (center != (0, 0, a[2]) or u[2] or v[2] or exact_dot(u, v)
                    or exact_dot(u, u) != radius**2 or exact_dot(v, v) != radius**2
                    or slope*(curve.domain[1]-curve.domain[0])*det <= 0
                    or tuple(curve.exact_point(t) for t in (0,1)) != tuple(map(exact_vector, points))):
                refuse("rational cap piece does not prove its authored circle, branch and endpoints")
        elif type(curve) is EllipticArc:
            from .r4_oblique_trim import _ellipse_endpoint_error

            center = trim._coordinates(curve.center, origin, frame)
            u, v = (tuple(exact_dot(vector, basis) for basis in frame)
                    for vector in (curve.u_vector, curve.v_vector))
            orientation = u[0]*v[1]-u[1]*v[0]
            sweep = exact(curve.sweep_angle)
            cap_engine = Canonical(L_MAX)
            if (center[:2] != (0, 0) or exact_dot(u[:2], v[:2])
                    or exact_dot(u[:2], u[:2]) != radius**2 or exact_dot(v[:2], v[:2]) != radius**2):
                refuse("elliptic cap has no exact circular projection on the cylinder")
            if (center[2] != a[2] or u[2] or v[2] or abs(sweep) >= cap_engine.pi().lo
                    or sweep*orientation*det <= 0):
                refuse("elliptic cap piece does not prove its horizontal cylinder branch")
            try:
                # The exact circle is supplied by the carrier. The stored
                # vertices supply its port rays, including rounded endpoints.
                error = _ellipse_endpoint_error(cap_engine, curve, u, v, (a, b), radius)
            except _BudgetExhausted as error:
                raise trim.TrimMembershipRefusal(face_id,"partitioned_cap","elliptic cap endpoint lift is unresolved") from error
            if error>exact(model.tolerance.effective_surface_residual()):
                refuse("elliptic cap endpoint lift exceeds the surface residual")
            boundary_error = max(boundary_error,error)
        elif type(curve) is NurbsCurve:
            _prove_nurbs_cap(curve,origin,frame,radius,a,b,expected,det,refuse)
        else:
            refuse("unsupported cap carrier")
        caps.setdefault(a[2], []).append(expected)

    by_ray = {}
    for ray, heights in rulings:
        by_ray.setdefault(ray,[]).append(heights)
    if len(by_ray) != 2:
        refuse("expected two finite rulings")
    spans = []
    for ray, pieces in by_ray.items():
        pieces.sort()
        if any(a[1] != b[0] for a,b in zip(pieces,pieces[1:])):
            refuse("ruling partitions do not cover one finite interval")
        spans.append((ray,(pieces[0][0],pieces[-1][1])))
    (first, heights), (last, other_heights) = spans
    if heights != other_heights or set(caps) != set(heights) or not trim._det(first, last):
        refuse("caps and rulings disagree on the finite rectangle")
    if trim._det(first, last) < 0:
        first, last = last, first
    for pieces in caps.values():
        successors = dict(pieces)
        if len(successors) != len(pieces):
            refuse("cap partitions branch at one source ray")
        current = first
        for _ in pieces:
            if current not in successors or current == last:
                refuse("cap partitions leave a gap or duplicate a span")
            following = successors[current]
            if trim._det(first, following) <= 0 or trim._det(following, last) < 0:
                refuse("cap partition leaves the source wedge")
            current = following
        if current != last:
            refuse("cap partitions do not reach the second ruling")
    trim.record_trim_coverage("admitted:partitioned_cylinder_cap")
    return trim.CylinderTrim(face_id, support, origin, frame, (first, last), heights, radius, boundary_error)


def _positive_span(polynomial, *, allow_stationary=False):
    """Prove strict sign in each open root interval and check endpoint signs."""
    from .analytic_roots import IsolatedRoot, _value, isolate_real_roots

    if not any(polynomial) or any(_value(polynomial,t)<0 for t in (0,1)):
        return False
    roots = tuple(root for root in isolate_real_roots(polynomial, interval=(0,1), tolerance=Fraction(1,2**128))
                  if not (root.lower==root.upper and root.lower in (0,1)))
    if roots and not allow_stationary:
        return False
    boundaries = (IsolatedRoot(Fraction(0),Fraction(0)),*roots,IsolatedRoot(Fraction(1),Fraction(1)))
    return all(left.upper<right.lower and _value(polynomial,(left.upper+right.lower)/2)>0
               for left,right in zip(boundaries,boundaries[1:]))


def _prove_nurbs_cap(curve, origin, frame, radius, first, last, sides, det, refuse):
    """Prove the whole horizontal span from its exact homogeneous control net."""
    from .analytic_roots import _derivative
    from .exact_levels import _bernstein_to_power, _extraction
    from .r4_nonparallel_cylinders import _add, _mul, _scale

    forward = curve.domain[1]>curve.domain[0]
    spans = _extraction(curve)
    if not spans:
        refuse("NURBS cap has no finite authored span")
    left,right = sides
    previous = first
    for span in spans if forward else reversed(spans):
        controls = span.points if forward else span.points[::-1]
        local = []
        for x,y,z,w in controls:
            offset = tuple(coord-w*o for coord,o in zip((x,y,z),origin,strict=True))
            local.append((*tuple(exact_dot(offset,basis) for basis in frame),w))
        if any(w<=0 or z!=first[2]*w for _,_,z,w in local):
            refuse("NURBS cap does not stay on its exact horizontal plane with positive weights")
        start,end = (tuple(x/p[-1] for x in p[:3]) for p in (local[0],local[-1]))
        if start!=previous:
            refuse("NURBS cap spans do not join the exact authored endpoints")
        previous = end
        x,y,_,w = (tuple(_bernstein_to_power(list(row))) for row in zip(*local,strict=True))
        squared = _add(_mul(x,x),_mul(y,y))
        if any(_add(squared,_scale(_mul(w,w),-radius**2))):
            refuse("NURBS cap does not prove an exact circular cylinder carrier")
        angular = _add(_mul(x,_derivative(y)),_scale(_mul(y,_derivative(x)),-1))
        gates = (_add(_scale(x,-left.y),_scale(y,left.x)),
                 _add(_scale(x,right.y),_scale(y,-right.x)))
        if (not all(_positive_span(gate) for gate in gates)
                or not _positive_span(_scale(angular,1 if det>0 else -1),allow_stationary=True)):
            refuse("NURBS cap does not traverse its authored minor wedge once in the stored direction")
    if previous!=last:
        refuse("NURBS cap does not reach its last exact authored endpoint")
