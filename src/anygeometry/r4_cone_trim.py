"""Certified membership and closest points for authored finite conical sectors."""
from fractions import Fraction
from math import dist, isfinite, tau

import numpy as np

from .curves import Arc, Straight
from .surfaces import Cone
from .cylinder_angular_lifts import exact_ray
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from . import r4_trim_membership as trim
from .r4_angular_patch import _ray_cross, require_trim_decision_frame, same_native_cylinder_chart


def certificate_for(model, face_id):
    face = model.faces[face_id]
    s = face.surface
    require_trim_decision_frame(s, face_id)

    def refuse(reason):
        raise trim.TrimMembershipRefusal(face_id, "cone_source", reason)

    if type(s) is not Cone:
        refuse("unbound cone subtype")
    trim.require_supported_input(model, face_id)
    if trim.trim_membership_enabled() and model.interior_edges:
        from .r4_cone_graph_trim import certificate_if_applicable
        child = certificate_if_applicable(model,face)
        if child is not None:
            return child
    if face.parameterization is not None and face.parameterization is not s:
        refuse("separate parameterization lacks a certified chart binding")
    if len(face.loop) != 4 or face.holes or min(s.radius_start, s.radius_end) <= 0 or abs(s.sweep_angle) >= tau:
        refuse("requires a regular partial frustum with one four-edge loop")
    axis, radial = exact_vector(s.axis), exact_vector(s.radial_direction)
    if exact_dot(axis, axis) != 1 or exact_dot(radial, radial) != 1 or exact_dot(axis, radial):
        refuse("support frame is not exactly orthonormal")
    transverse = exact_cross(axis, radial)
    if transverse != exact_vector(s.circumferential_direction):
        refuse("stored transverse basis differs from the exact cross product")
    frame = radial, transverse, axis
    origin = exact_vector(s.origin)
    r0, r1, height = map(exact, (s.radius_start, s.radius_end, s.height))
    slope = (r1-r0)/height
    caps, rulings, cap_ids, ruling_ids = [], [], set(), set()
    uses = face.loop
    starts = [model.oriented_start_vertex(use) for use in uses]
    if len(set(starts)) != 4 or any(model.oriented_end_vertex(use) != starts[(i+1)%4] for i,use in enumerate(uses)):
        refuse("source edges do not share four distinct corner vertices")
    for use in uses:
        edge = model.edges[use.edge]
        ids = (edge.start, edge.end)
        if type(edge.curve) is Arc:
            ids = (edge.start, edge.curve.via_vertex, edge.end)
        elif type(edge.curve) is not Straight:
            refuse("unsupported source boundary curve")
        pts = tuple(trim._coordinates(model.vertex_position(i), origin, frame) for i in ids)
        for x,y,z in pts:
            radius = r0 + slope*z
            if not 0 <= z/height <= 1 or radius <= 0 or x*x+y*y != radius*radius:
                refuse("source boundary point is not exactly on the finite frustum")
        if len(pts) == 3:
            z = pts[0][2]
            if any(p[2] != z for p in pts):
                refuse("cap is not horizontal")
            # Three distinct rays on one exact circle determine that same authored circle.
            sector = trim._positive_sector(pts, face_id)
            caps.append((z, r0+slope*z, sector))
            cap_ids.update((edge.start,edge.end))
        else:
            a,b = sorted(pts,key=lambda p:p[2])
            if a[2] == b[2] or exact_ray(*a[:2]) != exact_ray(*b[:2]):
                refuse("straight source edge is not a finite generatrix")
            rulings.append((a,b))
            ruling_ids.update(ids)
    if len(caps) != 2 or len(rulings) != 2 or cap_ids != set(starts) or ruling_ids != cap_ids:
        refuse("expected two finite caps joined by their source rulings")
    caps.sort(key=lambda c:c[0])
    sides = caps[0][2]
    heights = tuple(c[0] for c in caps)
    if (heights[0] == heights[1] or caps[1][2] != sides
            or any((a[2],b[2]) != heights for a,b in rulings)
            or {exact_ray(*a[:2]) for a,b in rulings} != set(sides)):
        refuse("caps and rulings do not bound a common minor sector")
    trim.record_trim_coverage("admitted:authored_cone_sector")
    return trim.ConeTrim(face_id,s,origin,frame,sides,heights,tuple((z,r) for z,r,_ in caps),tuple(rulings))


def _segment_distance_squared(q, a, b):
    v = tuple(y-x for x,y in zip(a,b))
    w = tuple(y-x for x,y in zip(a,q))
    t = max(0,min(1,exact_dot(v,w)/exact_dot(v,v)))
    return sum((x-t*y)**2 for x,y in zip(w,v))


def distance_squared(engine, cert, x, y, z):
    q = (x,y,z)
    bounds = [engine.box(_segment_distance_squared(q,a,b)) for a,b in cert.rulings]
    left,right = cert.sides
    if left.x*y-left.y*x >= 0 and x*right.y-y*right.x >= 0:
        rho = trim._sqrt(engine,x*x+y*y)
        for h,r in cert.caps:
            bounds.append(engine.add(engine.square(engine.sub(rho,r)),(z-h)**2))
    # Outside the minor wedge each cap minimum is at a ruling endpoint, already covered.
    return Box(min(b.lo for b in bounds),min(b.hi for b in bounds))


def _sector_refusal(cert, predicate, reason):
    prefix = ("rational_child" if isinstance(cert, trim.RationalChildTrim)
              else "cylinder" if isinstance(cert, trim.CylinderTrim) else "cone")
    return trim.TrimMembershipRefusal(cert.face_id, prefix+"_"+predicate, reason)


def require_native_extent(engine, cert, local, tolerance):
    """Enclose the same angular and axial margins as native patch admission."""
    x, y, z = local
    s = cert.support
    sweep, start, height = map(exact, (s.sweep_angle, s.start_angle, s.height))
    r0, r1 = ((cert.radius, cert.radius) if isinstance(cert, trim.CylinderTrim)
              else (exact(s.radius_start), exact(s.radius_end)))
    rmax = max(r0, r1)
    angular_slack = abs(sweep)*tolerance/max(rmax*abs(sweep), tolerance)
    axial_slack = abs(height)*tolerance/max(abs(height), tolerance)
    radius = engine.add(r0, engine.mul(z, (r1-r0)/height))
    if radius.hi <= 0:
        raise _sector_refusal(cert, "native_extent", "query reaches a nonpositive radius")
    if radius.lo <= 0:
        raise _BudgetExhausted()
    low, high = sorted((0, height))
    lower, upper = sorted((start, start+sweep))
    lower -= angular_slack
    upper += angular_slack
    width = upper - lower
    pi = engine.pi()
    if width >= 2*pi.hi:
        margin = engine.box(1)
    else:
        if width > 2*pi.lo or pi.lo <= width <= pi.hi:
            raise _BudgetExhausted()
        combine = min if width < pi.lo else max
        left = _ray_cross(engine, lower, x, y)
        right = engine.neg(_ray_cross(engine, upper, x, y))
        margin = Box(combine(left.lo,right.lo), combine(left.hi,right.hi))
    if margin.hi < 0 or z.hi < low-axial_slack or z.lo > high+axial_slack:
        raise _sector_refusal(cert, "native_extent",
                                         "authored material and finite support disagree")
    if margin.lo < 0 or z.lo < low-axial_slack or z.hi > high+axial_slack:
        raise _BudgetExhausted()


def classify_chart(cert, uv, tolerance):
    support = cert.support
    u, v = map(exact, uv)
    sweep = exact(support.sweep_angle)
    angle = exact(support.start_angle) + u*sweep
    z = v*exact(support.height)
    r0, r1 = ((cert.radius, cert.radius) if isinstance(cert, trim.CylinderTrim)
              else (exact(support.radius_start), exact(support.radius_end)))
    radius = r0 + v*(r1-r0)
    if radius <= 0:
        raise _sector_refusal(cert, "chart_lift", "query reaches a nonpositive radius")

    def construct(engine):
        sine, cosine = engine.sincos(angle) if angle else (engine.box(0), engine.box(1))
        return engine.mul(radius, cosine), engine.mul(radius, sine), engine.box(z)

    result = trim._classify(cert, construct, tolerance, "chart", check_native=True)
    if (isinstance(cert, (trim.ConeTrim, trim.RationalChildTrim)) and result.state != "Exterior"
            and not _in_native_winding(u, max(r0, r1)*abs(sweep), tolerance)):
        raise _sector_refusal(cert, "native_extent", "chart coordinate uses a different winding")
    return result


def _in_native_winding(u, swept_length, tolerance):
    allowance = exact(tolerance)
    scale = max(swept_length, allowance)
    return -allowance <= u*scale <= scale+allowance


def native_chart_contains(cert, uv, tolerance):
    """Test a named native coordinate without folding another revolution onto the face."""
    u, v = map(exact, uv)
    if isinstance(cert, trim.CylinderTrim) and type(cert) is not trim.RationalChildTrim:
        swept_length = cert.radius*abs(exact(cert.support.sweep_angle))
        if not _in_native_winding(u, swept_length, tolerance):
            return False
    return classify_chart(cert, (u, v), tolerance).state != "Exterior"


def _rounded_rows(rows):
    if any(float(value.lo) != float(value.hi) for value in rows):
        raise _BudgetExhausted()
    return tuple(float(value.lo) for value in rows)


def station_uv(cert, curve, parameter):
    """Report the source station in the admitted chart without inversions on rounded world points."""
    from .r4_cylinder_projection import chart_coordinates

    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            point, _ = trim._curve_station(engine, cert, curve, parameter)
            local = trim._local_point(cert, point)
            return np.asarray(chart_coordinates(engine, cert.support, *local))
        except _BudgetExhausted:
            continue
    raise _sector_refusal(cert, "chart_lift", "station chart output is unresolved")


def projection_within_tolerance(engine, target, closest, tolerance, source_error):
    squared = engine.box(0)
    for coordinate, value in zip(target, closest, strict=True):
        squared = engine.add(squared, engine.square(engine.sub(value, coordinate)))
    if tolerance >= source_error and squared.hi <= (tolerance - source_error)**2:
        return True
    if squared.lo > (tolerance + source_error)**2:
        return False
    raise _BudgetExhausted()


def project(cert, point, tolerance=0, *, incidence=False):
    """Maximize the radial dot first, then minimize a convex quadratic in height."""
    if trim.oblique_trim_bound(cert):
        from .r4_oblique_trim import project as project_oblique
        return project_oblique(cert,point,exact(tolerance),incidence=incidence)
    if isinstance(cert, trim.CylinderTrim):
        from .r4_cylinder_projection import project_cylinder
        return project_cylinder(cert, point, exact(tolerance), incidence=incidence)
    from .r4_cylinder_projection import chart_coordinates

    tolerance = exact(tolerance)
    x, y, z = trim._coordinates(point, cert.origin, cert.frame)
    if x == 0 and y == 0:
        raise _sector_refusal(cert, "projection", "axis has multiple nearest azimuths")
    graph_cell = isinstance(cert,trim.ConeGraphTrim)
    if graph_cell:
        from .r4_cone_graph_projection import project_boundary
    left, right = cert.sides
    target_ray_inside = left.x*y-left.y*x >= 0 and x*right.y-y*right.x >= 0
    low, lower_radius = cert.caps[0]
    high, upper_radius = cert.caps[1]
    slope = (upper_radius-lower_radius)/(high-low)
    direction = None
    if not target_ray_inside:
        sides = [(a[0]/lower_radius, a[1]/lower_radius) for a, _ in cert.rulings]
        dots = [x*i+y*j for i, j in sides]
        if dots[0] == dots[1]:
            if graph_cell:
                return project_boundary(cert,point,(x,y,z),tolerance,incidence=incidence)
            raise _sector_refusal(cert, "projection", "two distinct rulings minimize distance")
        direction = sides[0 if dots[0] > dots[1] else 1]

    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            if direction is None:
                radial_dot = trim._sqrt(engine, x*x+y*y)
                if radial_dot.lo <= 0:
                    continue
                unit = engine.div(x, radial_dot), engine.div(y, radial_dot)
                selected_ray = engine.box(x), engine.box(y)
            else:
                radial_dot = engine.box(x*direction[0]+y*direction[1])
                unit = selected_ray = tuple(engine.box(v) for v in direction)
            numerator = engine.add(z-low, engine.mul(slope, engine.sub(radial_dot, lower_radius)))
            height = engine.add(low, engine.div(numerator, 1+slope*slope))
            height = Box(max(low, min(high, height.lo)), max(low, min(high, height.hi)))
            radius = engine.add(lower_radius, engine.mul(slope, engine.sub(height, low)))
            local = engine.mul(radius, unit[0]), engine.mul(radius, unit[1]), height
            if graph_cell:
                from .r4_cone_graph_trim import contains_parent_projection
                if not contains_parent_projection(engine,cert,local):
                    return project_boundary(cert,point,(x,y,z),tolerance,incidence=incidence)
            if incidence and not projection_within_tolerance(
                engine, (x, y, z), local, tolerance, cert.boundary_error
            ):
                return None
            require_native_extent(engine, cert, (*selected_ray, height), Fraction(0))
            world = tuple(engine.add(origin, trim._linear(local, basis))
                          for origin, basis in zip(cert.origin, zip(*cert.frame)))
            projected = np.asarray(_rounded_rows(world))
            uv = chart_coordinates(engine, cert.support, *selected_ray, height)
            distance = dist(projected, point)
            if not isfinite(distance):
                raise _sector_refusal(cert, "projection",
                                                 "closest-point distance exceeds binary64 output range")
            return projected, uv, distance
        except _BudgetExhausted:
            continue
    raise _sector_refusal(cert, "projection", "nearest point or chart output is unresolved")


def model_certificate(model, face_id, evaluable):
    from .surfaces import Cylinder
    surface = model.faces[face_id].surface
    if type(surface) is Cylinder:
        certificate = trim.certificate_for(model, face_id, material_holes=True)
        if certificate is None:
            raise trim.TrimMembershipRefusal(face_id, "cylinder_source", "missing authored cylinder trim certificate")
        if surface is not evaluable and not same_native_cylinder_chart(surface, evaluable):
            raise _sector_refusal(certificate, "chart_lift", "evaluable and authored cylinder differ")
        return certificate
    if surface is not evaluable:
        raise trim.TrimMembershipRefusal(face_id,"cone_source","evaluable and authored cone differ")
    return certificate_for(model, face_id)
