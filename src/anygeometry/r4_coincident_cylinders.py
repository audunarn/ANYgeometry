"""Experimental intersection of two finite, authored, minor cylinder sectors."""
from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from typing import Literal

from .arrangement_geometry import LinePath, freeze_edge
from .curves import Arc, Straight
from .errors import GeometryError
from .surfaces import Cylinder, Plane
from .cylinder_angular_lifts import exact_ray
from .line_ranges import LineRange
from .exact_predicates import Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .rational_conic_span import RationalConicSpan
from .r4_trim_membership import (CylinderTrim, OrthogonalCylinderTrim, TrimMembershipRefusal, _coordinates,
                                 certificate_for, oblique_trim_bound, record_trim_coverage, trim_membership_enabled)


@dataclass(frozen=True, slots=True)
class CoincidentBoundaryContact:
    face_ids: tuple[int, int]
    kind: Literal["edge", "vertex"]
    source_id: int
    world_tolerance: float

    def incident(self, model):
        """Check the exact source incidence after all other plan edits."""
        if self.kind == "edge":
            return self.source_id in model.edges and all(
                face in model.faces and any(use.edge == self.source_id
                    for loop in (model.faces[face].loop,*model.faces[face].holes) for use in loop)
                for face in self.face_ids
            )
        return self.source_id in model.vertices and all(
            face in model.faces and any(model.oriented_start_vertex(use) == self.source_id
                                        for loop in (model.faces[face].loop,*model.faces[face].holes) for use in loop)
            for face in self.face_ids
        )


def exact_coincident_supports(first, second):
    axis, other = exact_vector(first.axis), exact_vector(second.axis)
    displacement = tuple(b-a for a, b in zip(exact_vector(first.origin), exact_vector(second.origin), strict=True))
    return (first.radius == second.radius and not any(exact_cross(axis, other))
            and not any(exact_cross(axis, displacement)))


def _det(a, b):
    return a.x*b.y-a.y*b.x


def _contains(sides, ray):
    # A source certificate admits only strictly minor counterclockwise sectors.
    return _det(sides[0], ray) >= 0 and _det(ray, sides[1]) >= 0


def _chord_exceeds(a, b, radius, tolerance):
    # cos(delta) < 1 - tol²/(2R²), using the strictly increasing signed
    # square so obtuse angles and tolerances above the diameter work too.
    dot = a.x*b.x+a.y*b.y
    norms = (a.x*a.x+a.y*a.y)*(b.x*b.x+b.y*b.y)
    limit = 1-tolerance*tolerance/(2*radius*radius)
    return dot*abs(dot) < limit*abs(limit)*norms


def _in_frame(first, second):
    def ray_in_first(ray):
        world = tuple(ray.x*x+ray.y*y for x, y in zip(*second.frame[:2], strict=True))
        return exact_ray(exact_dot(world, first.frame[0]), exact_dot(world, first.frame[1]))
    axis = first.frame[2]
    orientation = exact_dot(axis, second.frame[2])
    if orientation not in (-1, 1):
        raise TrimMembershipRefusal(first.face_id, "coincident_rectangle", "axes lack exact common orientation")
    z0 = exact_dot(tuple(b-a for a, b in zip(first.origin, second.origin, strict=True)), axis)
    sides = tuple(map(ray_in_first, second.sides))
    return (sides if orientation == 1 else sides[::-1],
            sorted(z0+orientation*z for z in second.heights))


def _bound_certificate(domain, model, bind_missing=False):
    prior = domain._r4_trim_certificate()
    if domain.face_id not in model.faces:                    # decision 102: a domain of another model has no binding
        raise TrimMembershipRefusal(domain.face_id, "coincident_rectangle", "missing live authored rectangle binding")
    if domain.support is not model.faces[domain.face_id].surface:
        from ._covering_patch import owner_of
        model = owner_of(model, domain)
    face = model.faces[domain.face_id]
    if prior is None and bind_missing:
        # Default-route domains are built without the experimental contexts and carry no binding; the source
        # face is re-read here and every identity check below still applies to it.
        prior = certificate_for(model, domain.face_id)
    if (prior is None or isinstance(prior,OrthogonalCylinderTrim) or oblique_trim_bound(prior)
            or domain.support is not face.surface or len(domain.boundaries) != 1
            or tuple(p.source_edge for p in domain.boundaries[0]) != tuple(p.edge for p in face.loop)):
        raise TrimMembershipRefusal(domain.face_id, "coincident_rectangle", "missing live authored rectangle binding")
    if prior != certificate_for(model, domain.face_id):
        raise TrimMembershipRefusal(domain.face_id, "coincident_rectangle", "authored rectangle changed")
    return prior


def _shared_boundary_covers(model, a, b, shared, low, high, sheets):
    first, second = a.face_id, b.face_id
    first_edges = {use.edge for use in model.faces[first].loop}
    spans = []
    kinds = (Straight, LineRange) if len(shared) == 1 else (Arc, RationalConicSpan)
    rays = tuple(shared)
    if len(rays) == 2 and _det(*rays) < 0:
        rays = rays[::-1]
    for use in model.faces[second].loop:
        edge = model.edges[use.edge]
        if use.edge not in first_edges or type(edge.curve) not in kinds:
            continue
        directions = {sheet: [] for sheet in sheets}
        for key in model.coedges_using_edge(use.edge):
            coedge = model.coedges[key]
            owner = model.face_uses[coedge.face_use_id]
            if owner.sheet_id in sheets:
                directions[owner.sheet_id].append((owner.face_id, int(owner.orientation)*int(coedge.orientation)))
        if all(len(rows) == 2 and {face for face, _ in rows} == {first, second}
               and rows[0][1] == -rows[1][1] for rows in directions.values()):
            endpoints = tuple(_coordinates(model.vertex_position(vertex), a.origin, a.frame)
                              for vertex in (edge.start, edge.end))
            side = tuple(exact_ray(x, y) for x,y,_ in endpoints)
            heights = tuple(sorted(point[2] for point in endpoints))
            if len(rays) == 1:
                if side == (rays[0], rays[0]) and low <= heights[0] < heights[1] <= high:
                    spans.append(heights)
            elif heights == (low, low) and all(_contains(rays, ray) for ray in side):
                spans.append(side if _det(*side) > 0 else side[::-1])
    start, end = (low, high) if len(rays) == 1 else rays
    successors = dict(spans)
    if len(successors) != len(spans):
        return False
    for _ in spans:
        if start == end or start not in successors:
            return False
        start = successors[start]
    return start == end


def _has_connected_sheet_corner(model, faces, vertex, sheets, check):
    """Prove the vertex link is a single fan on each common Sheet."""
    for sheet in sorted(sheets):
        neighbors, counts = {}, {}
        for edge in model.edges_using_vertex(vertex):
            check()
            rows = []
            for key in model.coedges_using_edge(edge):
                coedge = model.coedges[key]
                use = model.face_uses[coedge.face_use_id]
                if use.sheet_id == sheet:
                    rows.append((use.id, int(use.orientation) * int(coedge.orientation)))
                    counts[use.id] = counts.get(use.id, 0) + 1
                    neighbors.setdefault(use.id, set())
            if len(rows) > 2:
                return False
            if len(rows) == 2:
                (a, forward), (b, backward) = rows
                if a == b or forward == backward or b in neighbors[a]:
                    return False
                neighbors[a].add(b)
                neighbors[b].add(a)
        incident_faces = {model.face_uses[use].face_id for use in neighbors}
        if (not set(faces) <= incident_faces or len(incident_faces) != len(neighbors)
                or any(count != 2 for count in counts.values())):
            return False
        pending = [min(neighbors)]
        visited = set()
        while pending:
            check()
            use = pending.pop()
            if use not in visited:
                visited.add(use)
                pending.extend(neighbors[use] - visited)
        if visited != neighbors.keys():
            return False
    return True


def _ruling_endpoints(first, ray, low, high):
    # For a zero-error source ruling the cylinder radial displacement is
    # rational. Emit only when both endpoints are exact in the record's doubles.
    norm2 = ray.x*ray.x+ray.y*ray.y
    root = isqrt(norm2.numerator)
    if root*root != norm2.numerator or norm2.denominator != 1:
        raise TrimMembershipRefusal(first.face_id, "coincident_ruling", "radial displacement lacks rational construction")
    u, v, axis = first.frame
    points = []
    for height in (low, high):
        point = tuple(o+height*z+first.radius*(ray.x*x+ray.y*y)/root
                      for o, x, y, z in zip(first.origin, u, v, axis, strict=True))
        try:
            binary = tuple(map(float, point))
            represented = exact_vector(binary)
        except (OverflowError, ValueError):
            represented = None
        if represented != point:
            raise TrimMembershipRefusal(first.face_id, "coincident_ruling", "endpoints exceed exact binary representation")
        points.append(binary)
    return tuple(points)


def _ruling(first, ray, low, high):
    return LinePath(*sorted(_ruling_endpoints(first, ray, low, high)))


def _rectangle_extent(a, b, tol, refuse):
    representation_error = a.boundary_error+b.boundary_error
    if tol < 0:
        refuse("negative pair tolerance")
    sides, heights = _in_frame(a, b)
    low, high = max(a.heights[0], heights[0]), min(a.heights[1], heights[1])
    shared = {r for r in (*a.sides, *sides) if _contains(a.sides, r) and _contains(sides, r)}
    record_trim_coverage("admitted:coincident_rectangle_pair")
    if high < low-tol:
        return None
    if not shared:
        # Disjoint closed minor intervals attain their nearest ray pair
        # at endpoints. A chord beyond tol proves arc distance beyond tol.
        if all(_chord_exceeds(x, y, a.radius, tol+representation_error)
               for x in a.sides for y in sides):
            return None
        refuse("angular separation intersects the pair tolerance")
    if high < low:
        refuse("axial separation intersects the pair tolerance")
    if len(shared) == 2:
        if not _chord_exceeds(*shared, a.radius, tol+representation_error):
            refuse("angular overlap reaches a tolerance boundary")
        if 0 < high-low <= tol:
            refuse("positive axial overlap reaches a tolerance boundary")
    elif high != low and high-low <= tol:
        refuse("ruling overlap reaches a tolerance boundary")
    return shared,low,high,sides,heights


def certified_rectangle_paths(first_domain, second_domain, model, tolerance, *,
                              check, source_contacts=False, point_contacts=None, bind_missing=False,
                              disjoint=None):
    """Emit only common verdicts of the projected and exact authored boundaries. ``disjoint`` (a list) receives
    True only when the empty answer is the exact proof that the rectangles do not meet (not a suppressed seam)."""
    from .intersections import _sheet_ids_for_face
    domains = sorted((first_domain, second_domain), key=lambda domain: domain.face_id)
    if any(isinstance(domain._r4_trim_certificate(),OrthogonalCylinderTrim) for domain in domains):
        from .r4_retained_caps import retained_cylinder_adjacency
        return retained_cylinder_adjacency(model,domains,tolerance)
    a, b = (_bound_certificate(domain, model, bind_missing) for domain in domains)
    def refuse(reason):
        raise TrimMembershipRefusal(a.face_id, "coincident_rectangle", f"faces {a.face_id}, {b.face_id}: {reason}")
    if not exact_coincident_supports(a.support, b.support):
        refuse("support coincidence is tolerance-only")
    tol = exact(tolerance)
    extent = _rectangle_extent(a,b,tol,refuse)
    if extent is None:
        if disjoint is not None:
            disjoint.append(True)
        return ()
    shared,low,high,_,_ = extent
    if len(shared)==2 and high>low:
        refuse("positive-area overlap requires an explicit ownership policy")
    representation_error = a.boundary_error+b.boundary_error
    common_sheets = set(_sheet_ids_for_face(model, a.face_id)) & set(_sheet_ids_for_face(model, b.face_id))
    faces = (a.face_id, b.face_id)
    if len(shared) == 1 and high == low:
        vertices = [{model.oriented_start_vertex(use) for use in model.faces[face].loop} for face in faces]
        ray = next(iter(shared))
        matches = []
        for vertex in sorted(vertices[0] & vertices[1]):
            x, y, z = _coordinates(model.vertex_position(vertex), a.origin, a.frame)
            if (z == low and (x or y) and exact_ray(x, y) == ray
                    and (common_sheets or x*x+y*y == a.radius*a.radius)):
                matches.append(vertex)
        if len(matches) != 1:
            refuse("isolated contact lacks one exact shared source vertex")
        if common_sheets:
            # The finite rectangles meet at their common authored corner.
            # Only a connected sheet link makes this existing topology.
            if not _has_connected_sheet_corner(model, faces, matches[0], common_sheets, check):
                refuse("same-sheet isolated contact lacks a connected authored corner")
            return ()
        if source_contacts:
            return (CoincidentBoundaryContact(faces, "vertex", matches[0], float(tol)),)
        if point_contacts is not None:
            point_contacts.append(tuple(map(float, model.vertex_position(matches[0]))))
        return ()
    if common_sheets:
        if _shared_boundary_covers(model, a, b, shared, low, high, common_sheets):
            # Shared authored topology identifies this seam in either trim
            # representation. Suppression creates no new geometric record.
            return ()
        refuse("same-sheet adjacency lacks a shared oppositely traversed source edge")
    if representation_error:
        refuse("projected bounds alone do not settle authored contact")
    if len(shared) == 1:
        ray = next(iter(shared))
        if source_contacts:
            from .r4_ruling_contact_split import plan_split as plan_ruling_split
            return (plan_ruling_split(model, a, b, ray, low, high, tol, check),)
        return (_ruling(a, ray, low, high),)
    first_edges, second_edges = ({use.edge for use in model.faces[face].loop} for face in faces)
    matching = []
    for edge_id in first_edges & second_edges:
        edge = model.edges[edge_id]
        if type(edge.curve) not in (Arc, RationalConicSpan):
            continue
        endpoints = tuple(_coordinates(model.vertex_position(vertex), a.origin, a.frame)
                          for vertex in (edge.start, edge.end))
        if all(z == low for _, _, z in endpoints) and {exact_ray(x, y) for x, y, _ in endpoints} == shared:
            matching.append(edge_id)
    if len(matching) == 1:
        if source_contacts:
            return (CoincidentBoundaryContact(faces, "edge", matching[0], float(tol)),)
        return (freeze_edge(model, matching[0]),)
    if matching:
        refuse("shared overlap has multiple authored cap edges")
    from .r4_cap_contact_split import plan_split
    split = plan_split(model, a, b, low, shared, tol)
    return (split if source_contacts else split.shared.curve,)


def query_coincident_rectangles(model, first, second, policy):
    """Report the intersection of two source-bound coincident cylinder rectangles."""
    if not trim_membership_enabled():
        raise GeometryError("coincident rectangle queries require active R4 trim membership")
    from .attachment_stations import certified_angular_attachment_station
    from .batch_intersections import _face_arrangement_tolerance
    from .curved_intersections import _certificate, _result
    from .material_arrangement import MaterialDomain
    from .predicates import IntersectionComponent, IntersectionDimension, IntersectionKind, IntersectionQuality
    from .predicates import ParameterLoop, ParameterRegion
    from .r4_angular_patch import require_single_turn

    handles = tuple(sorted((first,second)))
    faces = tuple(model.faces[handle.id] for handle in handles)
    if (any(face.holes for face in faces)
            or not exact_coincident_supports(faces[0].surface,faces[1].surface)):
        return None
    tolerance = model.tolerance.length
    algorithm = "r4_certified_coincident_rectangles"
    examined = 0

    def check():
        nonlocal examined
        examined += 1
        if examined>policy.max_boxes_per_pair:
            raise GeometryError("coincident rectangle query exceeds its predicate budget")

    def refuse(reason):
        raise TrimMembershipRefusal(handles[0].id,"coincident_rectangle",reason)

    def lift(points, *, angular=False):
        charts,residual = {},0.
        for handle,cert in zip(handles,(a,b),strict=True):
            require_single_turn(exact(cert.support.sweep_angle),(handle.id,))
            rows = []
            for point in points:
                check()
                uv,error = certified_angular_attachment_station(model,handle.id,point,tolerance)
                rows.append(uv)
                residual = max(residual,error)
            if angular:
                positive = exact_dot(a.frame[2],cert.frame[2])*exact(cert.support.sweep_angle)>0
                u0,u1 = rows[0][0],rows[1][0]
                if u0==u1 or (u1>u0)!=positive:
                    refuse("overlap does not have a single bound native angular lift")
            if len(points)==4 and rows[0][1]==rows[3][1]:
                refuse("overlap axial extent collapses in the native chart")
            charts[handle.id] = tuple(rows)
        return charts,residual

    try:
        check()
        domains = tuple(MaterialDomain.from_model(model,handle.id) for handle in handles)
        if any(type(domain._r4_trim_certificate()) is not CylinderTrim for domain in domains):
            return None
        a,b = (_bound_certificate(domain,model) for domain in domains)
        tolerance = max(_face_arrangement_tolerance(model,domain) for domain in domains)
        extent = _rectangle_extent(a,b,exact(tolerance),refuse)
        if extent is None:
            return _result(first,second,IntersectionKind.DISJOINT,tolerance=tolerance,
                           algorithm=algorithm,boxes=examined,separation=tolerance)
        shared,low,high,sides,heights = extent
        area = len(shared)==2 and low<high
        if area:
            if a.boundary_error or b.boundary_error:
                refuse("projected bounds alone do not settle authored area overlap")
            start,end = shared
            if _det(start,end)<0:
                start,end = end,start
            p0,p3 = _ruling_endpoints(a,start,low,high)
            p1,p2 = _ruling_endpoints(a,end,low,high)
            points = (p0,p1,p2,p3)
            charts,residual = lift(points,angular=True)
            covers_a = shared==set(a.sides) and (low,high)==a.heights
            covers_b = shared==set(sides) and (low,high)==tuple(heights)
            if covers_a and covers_b:
                kind = IntersectionKind.COINCIDENT
            elif covers_a or covers_b:
                kind = IntersectionKind.CONTAINED
            else:
                kind = IntersectionKind.OVERLAP_REGION
            dimension = IntersectionDimension.REGION
            parameters = dict(boundary_paths=(points,),
                first_region=ParameterRegion(ParameterLoop(charts[first.id])),
                second_region=ParameterRegion(ParameterLoop(charts[second.id])))
        else:
            if {use.edge for use in faces[0].loop} & {use.edge for use in faces[1].loop}:
                return None  # The existing shared topology is the authoritative contact.
            isolated = []
            paths = certified_rectangle_paths(*domains,model,tolerance,check=check,point_contacts=isolated)
            if paths:
                curve, = paths
                points = (curve.start,curve.end) if type(curve) is LinePath else tuple(
                    tuple(map(float,curve.exact_point(t))) for t in (0,1))
                if type(curve) is not LinePath and tuple(map(exact_vector,points)) != tuple(
                        curve.exact_point(t) for t in (0,1)):
                    refuse("cap endpoints exceed exact binary representation")
                charts,residual = lift(points,angular=len(shared)==2)
                kind,dimension = IntersectionKind.OVERLAP_CURVE,IntersectionDimension.CURVE
                parameters = dict(analytic_curve=curve,first_parameter_path=charts[first.id],
                                  second_parameter_path=charts[second.id])
            elif isolated:
                points = tuple(isolated)
                charts,residual = lift(points)
                kind,dimension = IntersectionKind.TOUCH_POINT,IntersectionDimension.POINT
                parameters = dict(first_parameter=charts[first.id][0],second_parameter=charts[second.id][0])
            else:
                return None
        certificate = _certificate(algorithm,tolerance,residual=residual,boxes=examined)
        component = IntersectionComponent(points,IntersectionQuality.EXACT,max_residual=residual,
            certificate=certificate,first_subparent=first,second_subparent=second,**parameters)
        return _result(first,second,kind,(component,),tolerance=tolerance,algorithm=algorithm,
                       boxes=examined,dimension=dimension)
    except (GeometryError,ValueError,OverflowError) as error:
        return _result(first,second,IntersectionKind.UNCLASSIFIED,tolerance=tolerance,
                       algorithm=algorithm,diagnostics=(str(error),),boxes=examined)


def validate_contacts(model, plan, check):
    """Rebind the contact to the selected live faces before editing either owner."""
    import numpy as np

    from .batch_intersections import _domain_bounds
    from .material_arrangement import MaterialDomain
    from .r4_cap_contact_split import CoincidentCapSplit
    from .r4_ruling_contact_split import is_ruling_split
    from .r4_tangent_embedded import is_embedded_tangent, is_parallel_crossing

    selected = {handle.id for handle in plan.operands if handle.kind == "face"}
    for handle in plan.operands:
        if handle.kind == "sheet":
            selected.update(model.face_uses[use].face_id for use in model.sheets[handle.id].face_use_ids)
    seen = set()
    replaced_sources = set()
    for contact in plan.coincident_contacts:
        check()
        split = type(contact) is CoincidentCapSplit or is_ruling_split(contact)
        embedded = is_embedded_tangent(contact)
        if ((type(contact) is not CoincidentBoundaryContact and not split and not embedded) or len(contact.face_ids) != 2
                or not set(contact.face_ids) <= selected or contact.face_ids[0] >= contact.face_ids[1]
                or contact.face_ids in seen or not contact.incident(model)):
            raise TrimMembershipRefusal(0, "coincident_rectangle", "invalid source contact binding")
        seen.add(contact.face_ids)
        first, second = (MaterialDomain.from_model(model, face) for face in contact.face_ids)
        first_bounds, second_bounds = _domain_bounds(first), _domain_bounds(second)
        length = max(float(np.linalg.norm(hi-lo)) for lo, hi in (first_bounds, second_bounds))
        tolerance = model.tolerance.effective_length(length)
        kinds = {type(first.support),type(second.support)}
        if kinds == {Cylinder,Plane} or kinds == {Cylinder} and not exact_coincident_supports(first.support,second.support):
            from .r4_cylinder_tangent_point import tangent_contact
            expected = (tangent_contact(model,contact.face_ids,tolerance,check,include_spans=True),)
        else:
            expected = certified_rectangle_paths(first, second, model, tolerance,
                                                 check=check, source_contacts=True)
        if expected != (contact,):
            raise TrimMembershipRefusal(contact.face_ids[0], "coincident_rectangle", "source contact changed")
        if split or embedded:
            sources = (set(contact.source_edges) if embedded
                       else {replacement.source_edge for replacement in contact.replacements})
            if is_parallel_crossing(contact):
                sources.difference_update(contact.retained_edges)
            if sources & replaced_sources:
                raise TrimMembershipRefusal(contact.face_ids[0], "coincident_rectangle",
                                            "one source edge participates in multiple unresolved splits")
            replaced_sources.update(sources)


def source_vertex_attachment_station(model, face_id, point, tolerance):
    """Lift and verify the adopted exact vertex in the owner's bound chart."""
    if not trim_membership_enabled():
        raise GeometryError("coincident vertex attachments require active R4 trim membership")
    from .attachment_stations import _certified_angular_target_residual, _has_native_angular_chart
    from .r4_cone_trim import require_native_extent
    from .r4_cylinder_projection import _chart_coordinates

    face = model.faces[face_id]
    cert = certificate_for(model, face_id)
    if cert is None or cert.support is not face.surface or not _has_native_angular_chart(face):
        raise TrimMembershipRefusal(face_id, "coincident_rectangle", "point has no bound native chart")
    x, y, z = _coordinates(point, cert.origin, cert.frame)
    ray = exact_ray(x, y)
    for level in range(L_MAX + 1):
        engine = Canonical(level)
        try:
            require_native_extent(engine, cert, tuple(engine.box(value) for value in (x, y, z)), exact(tolerance))
            uv = _chart_coordinates(engine, cert.support, ray, z)
        except _BudgetExhausted:
            continue
        return uv, _certified_angular_target_residual(model, face_id, point, uv, tolerance)
    raise TrimMembershipRefusal(face_id, "coincident_rectangle", "source point chart lift is unresolved")
