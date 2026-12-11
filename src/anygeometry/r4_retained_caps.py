"""Recognize fully materialized transverse cap incidence on retained faces."""

from dataclasses import replace

from .curves import Arc
from .cylinder_angular_lifts import exact_ray
from .errors import GeometryError
from .exact_predicates import exact, exact_dot
from .r4_trim_membership import (CylinderTrim, OrthogonalCylinderTrim, TrimMembershipRefusal,
                                 _coordinates, certificate_for, trim_membership_enabled)
from .rational_conic_span import RationalConicSpan
from .surfaces import Cylinder, Plane


def _axial_boundary(model, face, basis, height):
    """Return complete cap edges on one extreme plane, including their exact ray spans."""
    from .r4_coincident_cylinders import _det

    spans, level_vertices, cap_vertices = {},set(),set()
    for loop in (face.loop,*face.holes):
        for use in loop:
            edge = model.edges[use.edge]
            start,end = edge.start,edge.end
            first,last = (_coordinates(model.vertex_position(v),basis.origin,basis.frame) for v in (start,end))
            if first[2]==height:
                level_vertices.add(start)
            if last[2]==height:
                level_vertices.add(end)
            if first[2]!=height or last[2]!=height:
                continue
            if type(edge.curve) not in (Arc,RationalConicSpan):
                raise TrimMembershipRefusal(face.id,"retained_cap","extreme section contains an unbound curve")
            rays = (exact_ray(*first[:2]),exact_ray(*last[:2]))
            det = _det(*rays)
            if not det or use.edge in spans:
                raise TrimMembershipRefusal(face.id,"retained_cap","extreme section has ambiguous cap spans")
            spans[use.edge] = rays if det>0 else rays[::-1]
            cap_vertices.update((start,end))
    if level_vertices!=cap_vertices:
        raise TrimMembershipRefusal(face.id,"retained_cap","extreme section has an uncovered boundary vertex")
    return spans


def retained_cylinder_adjacency(model, domains, tolerance):
    """Recognize a shared axial boundary without using an orthogonal trim's bounding rectangle."""
    if not trim_membership_enabled():
        raise GeometryError("retained cylinder adjacency requires active R4 trim membership")
    from .intersections import _sheet_ids_for_face
    from .r4_coincident_cylinders import (_chord_exceeds, _contains, _in_frame,
                                          _shared_boundary_covers, exact_coincident_supports)

    first,second = domains
    a,b = (domain._r4_trim_certificate() for domain in domains)
    def refuse(reason):
        raise TrimMembershipRefusal(first.face_id,"retained_cap",reason)

    for domain,trim in zip(domains,(a,b),strict=True):
        if domain.face_id not in model.faces:                # decision 102: a domain of another model has no binding
            refuse("missing live cylinder boundary certificate")
        face = model.faces[domain.face_id]
        if (type(trim) not in (CylinderTrim,OrthogonalCylinderTrim) or domain.support is not face.surface
                or trim!=certificate_for(model,face.id,material_holes=True)):
            refuse("missing live cylinder boundary certificate")
    if not exact_coincident_supports(a.support,b.support):
        refuse("retained cylinder support coincidence is tolerance-only")
    b_sides,b_heights = _in_frame(a,b)
    low,high = max(a.heights[0],b_heights[0]),min(a.heights[1],b_heights[1])
    tol = exact(tolerance)
    if high<low-tol:
        return ()
    common_sheets = set(_sheet_ids_for_face(model,a.face_id)) & set(_sheet_ids_for_face(model,b.face_id))
    if high!=low:
        if high>low and common_sheets and _retained_ruling_adjacency(model,a,b,b_sides,common_sheets,tol):
            return ()
        refuse("retained coincident cylinders need a common axial boundary")
    faces = tuple(model.faces[domain.face_id] for domain in domains)
    first_spans,second_spans = (_axial_boundary(model,face,a,low) for face in faces)
    touching,covered = set(),set()
    for first_id,first_span in first_spans.items():
        for second_id,second_span in second_spans.items():
            shared = {ray for ray in (*first_span,*second_span)
                      if _contains(first_span,ray) and _contains(second_span,ray)}
            if not shared:
                if all(_chord_exceeds(x,y,a.radius,tol+a.boundary_error+b.boundary_error)
                       for x in first_span for y in second_span):
                    continue
                refuse("retained axial boundaries approach within their angular tolerance")
            if len(shared)==1:
                touching.update(shared)
                continue
            if (shared!=set(first_span) or shared!=set(second_span) or first_id!=second_id or not common_sheets
                    or not _shared_boundary_covers(model,a,b,shared,low,low,common_sheets)):
                refuse("axial overlap lacks a shared oppositely traversed source cap")
            covered.update(shared)
    if touching-covered:
        refuse("retained axial boundaries have an unbound isolated contact")
    return ()


def _retained_ruling_adjacency(model, a, b, sides, sheets, tolerance):
    """Prove complete opposite axial boundary uses between same-sheet children."""
    from .exact_predicates import exact_vector
    from .planar_exact import ExactLine
    from .r4_coincident_cylinders import _chord_exceeds, _contains, _shared_boundary_covers
    from .r4_cylinder_tangent_point import _cylinder_generator_intervals, _intersect_generator
    from .r4_trim_membership import _coordinates, exact_ray

    common = {ray for ray in (*a.sides,*sides) if _contains(a.sides,ray) and _contains(sides,ray)}
    clearance = tolerance + a.boundary_error + b.boundary_error
    if not common:
        return all(_chord_exceeds(x,y,a.radius,clearance) for x in a.sides for y in sides)
    if len(common)!=1 or any(sector.boundary_error for trim in (a,b) for sector in (trim,*trim.holes)):
        return False
    ray, = common
    face = model.faces[a.face_id]
    for use in face.loop:
        station = exact_vector(model.vertex_position(model.oriented_start_vertex(use)))
        x,y,height = _coordinates(station,a.origin,a.frame)
        if (x or y) and exact_ray(x,y)==ray and x*x+y*y==a.radius**2:
            line = ExactLine(station,a.frame[2])
            sections,isolated = _intersect_generator(*(_cylinder_generator_intervals(trim,line) for trim in (a,b)))
            return bool(sections) and not isolated and all(
                _shared_boundary_covers(model,a,b,{ray},height+low,height+high,sheets) for low,high in sections)
    return False


def existing_retained_cap_pairs(model, domains, check):
    """Verify that a selected plane Sheet already joins every cap at the cylinder's extreme height."""
    if not trim_membership_enabled():
        raise GeometryError("retained cap reuse requires active R4 trim membership")
    from .intersections import _sheet_ids_for_face
    from .joint_edges import query_joint_edge
    from .r4_generated_event import axis_normal_source

    planes = {fid:domain for fid,domain in domains.items() if type(domain.support) is Plane}
    plane_sheets = {fid:_sheet_ids_for_face(model,fid) for fid in planes}
    result = {}
    for cylinder,domain in domains.items():
        check()
        if type(domain.support) is not Cylinder:
            continue
        certificate = domain._r4_trim_certificate()
        if type(certificate) not in (CylinderTrim,OrthogonalCylinderTrim):
            continue
        owners = _sheet_ids_for_face(model,cylinder)
        if len(owners)!=1:
            continue
        face = model.faces[cylinder]
        adjacent = {plane for loop in (face.loop,*face.holes) for use in loop
                    for plane in model.faces_using_edge(use.edge) if plane in planes}
        groups = set()
        for plane in adjacent:
            check()
            sheets = plane_sheets[plane]
            if len(sheets)!=1 or sheets==owners:
                continue
            source = axis_normal_source(planes[plane].support,domain.support)
            if source is not None and source.height in certificate.heights:
                groups.add((sheets,source.height))
        for sheets,height in sorted(groups):
            check()
            members = set()
            for plane in planes:
                if plane_sheets[plane]!=sheets:
                    continue
                source = axis_normal_source(planes[plane].support,domain.support)
                if source is not None and source.height==height:
                    members.add(plane)
            caps = _axial_boundary(model,face,certificate,height)
            if not caps or any(not (members & set(model.faces_using_edge(edge))) for edge in caps):
                continue
            owned = set((*owners,*sheets))
            for edge in caps:
                check()
                joint = query_joint_edge(model,edge)
                if not joint.declared or not owned <= {sheet.id for sheet in joint.sheets}:
                    break
            else:
                # Every selected member of this Sheet lies in the same exact
                # plane, and its entire possible cylinder contact is already
                # carried by these declared edges of the Sheet.
                edges = tuple(sorted(caps))
                for plane in members:
                    result[tuple(sorted((plane,cylinder)))] = edges
    return result


def retained_plane_overlay(model, first, second, owners, same_sheet):
    """Keep R3 station bindings while testing the coplanar material overlap."""
    if not trim_membership_enabled():
        raise GeometryError("retained plane overlay requires active R4 trim membership")
    from .joint_edges import query_joint_edge

    traces = tuple(replace(path,source_edge=None,owners=owners,decomposition=False)
                   for loop in second.boundaries for path in loop)
    reused = set()
    if same_sheet:
        first_edges = {path.source_edge for loop in first.boundaries for path in loop}
        second_edges = {path.source_edge for loop in second.boundaries for path in loop}
        reused = {edge for edge in (first_edges & second_edges)-{None} if query_joint_edge(model,edge).declared}
    return traces,reused
