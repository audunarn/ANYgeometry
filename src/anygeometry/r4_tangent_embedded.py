"""Durable straight incidence for finite tangent generators."""
from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, replace
from fractions import Fraction

from .definition_binding import definition_checksum
from .errors import GeometryError
from .exact_predicates import Outcome, exact, exact_dot, exact_squared_distance, exact_vector
from .line_ranges import LineRange
from .planar_exact import ExactPlane, point_in_region
from .r4_cylinder_tangent_point import CylinderTangentPointContact
from .r4_trim_membership import (
    TrimMembershipRefusal, _coordinates, _det, exact_ray, experimental_trim_membership, trim_membership_enabled,
)
from .surfaces import Cylinder, Plane


@dataclass(frozen=True, slots=True)
class TangentGeneratorProvenance:
    face_ids: tuple[int,int]
    tolerance: Fraction
    endpoint_keys: tuple[str,str]


@dataclass(frozen=True, slots=True)
class _GeneratorSpan:
    points: tuple[tuple,tuple]
    interior: tuple[int,...]
    boundary: tuple[tuple[int,int],...]


@dataclass(frozen=True, slots=True)
class EmbeddedTangentContact:
    face_ids: tuple[int,int]
    spans: tuple[_GeneratorSpan,...]
    stations: tuple[CylinderTangentPointContact,...]
    isolated: tuple[tuple[CylinderTangentPointContact,tuple[int,...]],...]
    retained_edges: tuple[int | None,...]
    source_vertices: tuple[int,...]
    source_edges: tuple[int,...]
    world_tolerance: float

    def incident(self,model):
        return all(face in model.faces for face in self.face_ids) and all(edge in model.edges for edge in self.source_edges)


@dataclass(frozen=True, slots=True)
class ParallelCrossingContact(EmbeddedTangentContact):
    dividers: tuple[tuple[int,tuple[tuple[tuple,tuple],...]],...]


def is_embedded_tangent(value):
    if not trim_membership_enabled():
        return False
    return type(value) in (EmbeddedTangentContact,ParallelCrossingContact)


def is_parallel_crossing(value):
    if not trim_membership_enabled():
        return False
    return type(value) is ParallelCrossingContact


def _line_parameter(line, point):
    vector = tuple(x-y for x,y in zip(point,line.anchor,strict=True))
    return exact_dot(vector,line.direction)/line.squared_speed()


def _inside_cylinder(trim, point):
    x,y,height = _coordinates(point,trim.origin,trim.frame)
    ray = exact_ray(x,y)
    from .r4_trim_membership import OrthogonalCylinderTrim
    if type(trim) is OrthogonalCylinderTrim:
        from .r4_orthogonal_trim import point_relation
        return point_relation(trim,ray,height)=="Interior"
    def sides(sector):
        return _det(sector.sides[0],ray),_det(ray,sector.sides[1])
    return (trim.heights[0]<height<trim.heights[1] and min(sides(trim))>0
            and not any(hole.heights[0]<=height<=hole.heights[1] and min(sides(hole))>=0
                        for hole in trim.holes))


def describe_tangent(model, faces, overlap, check):
    from .r4_cylinder_tangent_point import _plate_region, _uses, require_exact_generator_trims
    from .r4_ruling_contact_split import _line_sources

    trims,line,intervals,_ = overlap
    require_exact_generator_trims(trims)
    cylinder_trims = {face:trim for face,trim in zip(faces,trims,strict=True) if trim is not None}
    plane_id = next((face for face in faces if face not in cylinder_trims),None)
    if plane_id is not None:
        face = model.faces[plane_id]
        plate = ExactPlane.from_plane(face.surface)
        region = _plate_region(model,face,plate,check)
        if region is None:
            raise TrimMembershipRefusal(plane_id,"tangent_span","embedded span requires exact whole-source coverage")

    def interior(face,point):
        if face==plane_id:
            return point_in_region(plate.uv(point),region) is Outcome.ABOVE
        return _inside_cylinder(cylinder_trims[face],point)

    knots = set()
    for face in faces:
        for use in _uses(model.faces[face]):
            check()
            point = exact_vector(model.vertex_position(model.oriented_start_vertex(use)))
            parameter = _line_parameter(line,point)
            if line.at(parameter)==point:
                knots.add(parameter)
    spans = []
    for low,high in intervals:
        cuts = (low,*sorted(t for t in knots if low<t<high),high)
        for a,b in zip(cuts,cuts[1:]):
            check()
            inside,boundary = [],[]
            midpoint = line.at((a+b)/2)
            for face in faces:
                if interior(face,midpoint):
                    inside.append(face)
                    continue
                source = _line_sources(model,model.faces[face],line,((a,b),),check)
                if source is None or len(source)!=1:
                    raise TrimMembershipRefusal(face,"tangent_span","atomic boundary interval lacks its authored straight edge")
                boundary.append((face,source[0][0]))
            spans.append(_GeneratorSpan((line.at(a),line.at(b)),tuple(inside),tuple(boundary)))
    return tuple(spans),interior


def _face_pair(model,faces):
    if (type(faces) is not tuple or len(faces)!=2
            or any(type(face) is not int or face not in model.faces for face in faces)
            or faces[0]>=faces[1]):
        raise GeometryError("tangent generator needs two distinct live source faces")
    sources = tuple(model.faces[face] for face in faces)
    if {type(face.surface) for face in sources} not in ({Cylinder}, {Cylinder,Plane}):
        raise GeometryError("tangent generator needs two cylinders or a plane and cylinder")
    return sources


def _keys(points):
    return tuple(definition_checksum(point) for point in points)


def plan_embedded_tangent(model, faces, overlap, tolerance, check, *, reuse_declared=False):
    if not trim_membership_enabled():
        raise GeometryError("embedded tangent planning requires active R4 trim membership")
    from .r4_cylinder_tangent_point import _record_point, _require_editable_port
    from .joint_edges import query_joint_edge

    spans,inside = describe_tangent(model,faces,overlap,check)
    trims,line,_,points = overlap
    boundary_edges = {edge for span in spans for _,edge in span.boundary}
    records = {frozenset(record.vertex_points): record for record in model.interior_edges.values()
               if type(record.provenance) is TangentGeneratorProvenance and record.provenance.face_ids==faces}
    stations = {}
    isolated = []

    def add_station(point):
        owners = tuple(face for face in faces if inside(face,point))
        if point not in stations:
            contact = _record_point(model,faces,trims,point,tolerance,check,interiors=owners)
            if contact is None:
                raise TrimMembershipRefusal(faces[0],"tangent_span","endpoint has no complete authored port or interior witness")
            stations[point] = contact
        return stations[point],owners

    retained = []
    for span in spans:
        a,b = span.points
        if exact_dot(tuple(y-x for x,y in zip(a,b,strict=True)),line.direction)<=exact(tolerance):
            raise TrimMembershipRefusal(faces[0],"tangent_span","atomic segment reaches the pair tolerance")
        existing = records.get(frozenset(span.points))
        candidates = []
        for face,edge_id in span.boundary:
            edge = model.edges[edge_id]
            ports = tuple(exact_vector(model.vertex_position(v)) for v in (edge.start,edge.end))
            if set(ports)==set(span.points):
                candidates.append(edge_id)
            owners = set(model.faces_using_edge(edge_id))
            if existing is None and owners!=set(faces):
                if not (reuse_declared and edge_id in candidates and set(faces)<=owners
                        and query_joint_edge(model,edge_id).declared):
                    _require_editable_port(model,model.faces[face],edge)
        retained.append(existing.edge_id if existing is not None else min(candidates,default=None))
        for point in span.points:
            add_station(point)
    for parameter in points:
        isolated.append(add_station(line.at(parameter)))
    source_edges = tuple(sorted(boundary_edges | {port.edge for station in stations.values()
                                                  for port in station.ports if port is not None}))
    source_vertices = {vertex for station in stations.values() for vertex in station.vertices if vertex is not None}
    source_vertices.update(vertex for edge in source_edges for vertex in (model.edges[edge].start,model.edges[edge].end))
    source_vertices.update(vertex for edge in retained if edge is not None for vertex in (model.edges[edge].start,model.edges[edge].end))
    return EmbeddedTangentContact(faces,spans,tuple(stations.values()),tuple(isolated),tuple(retained),
                                  tuple(sorted(source_vertices)),source_edges,tolerance)


def apply_embedded_tangent(model, contact, check, edge_preimage_draft, merge_vertex):
    if not trim_membership_enabled():
        raise GeometryError("embedded tangent application requires active R4 trim membership")
    from .r4_cap_contact_split import CapPiece, _apply_boundary_splits
    from .r4_cylinder_tangent_point import live_tangent_vertices
    from .r4_ruling_contact_split import RulingReplacement

    if not contact.incident(model):
        raise GeometryError("embedded tangent source changed during application")
    aliases = defaultdict(set)
    for edge_id in contact.retained_edges:
        if edge_id is not None:
            edge = model.edges[edge_id]
            for vertex in (edge.start,edge.end):
                aliases[tuple(model.vertex_position(vertex))].add(vertex)
    station_ids,cuts = {},defaultdict(dict)
    for station in contact.stations:
        check()
        candidates = sorted(aliases[station.position] | set(live_tangent_vertices(model,station)))
        if candidates:
            vertex = candidates[0]
            for duplicate in candidates[1:]:
                merge_vertex(duplicate,vertex)
        else:
            vertex = model.add_point(*station.position)
        station_ids[exact_vector(station.position)] = vertex
        for face,port in zip(station.face_ids,station.ports,strict=True):
            if port is not None:
                cuts[face,port.edge][vertex] = port.curves
    installed, segments, shared = {}, {}, []
    for span,retained in zip(contact.spans,contact.retained_edges,strict=True):
        check()
        ports = tuple(station_ids[point] for point in span.points)
        piece = CapPiece(*ports,LineRange(*span.points))
        if retained is None:
            retained = model.add_curve(piece.start,piece.end,piece.curve)
        edge = model.edges[retained]
        if {edge.start,edge.end}!=set(ports):
            raise GeometryError("embedded tangent edge lost its directed endpoints")
        installed[piece] = retained,edge.start==ports[0]
        segments[frozenset(ports)] = piece
        shared.append(retained)
        for face,source in span.boundary:
            if source!=retained:
                cuts.setdefault((face,source),{})

    replacements = []
    retained_ids = set(shared)
    for (face,source),vertices in cuts.items():
        check()
        if source in retained_ids:
            raise GeometryError("one tangent source is both retained and scheduled to split")
        edge = model.edges[source]
        if vertices:
            left,right = next(iter(vertices.values()))
            curve = replace(left,domain=(left.domain[0],right.domain[1]))
        else:
            curve = LineRange(tuple(model.vertex_position(edge.start)),tuple(model.vertex_position(edge.end)))
        lower,upper = curve.domain
        stations = [(0,edge.start),(1,edge.end)]
        for vertex,(prefix,suffix) in vertices.items():
            parameter = (prefix.domain[1]-lower)/(upper-lower)
            if (prefix!=curve.subcurve(0,parameter) or suffix!=curve.subcurve(parameter,1)
                    or curve.exact_point(parameter)!=exact_vector(model.vertex_position(vertex))):
                raise GeometryError("embedded tangent source partition changed")
            stations.append((parameter,vertex))
        stations.sort()
        parts = []
        for (start,a),(end,b) in zip(stations,stations[1:]):
            if start>=end or exact_squared_distance(model.vertex_position(a),model.vertex_position(b))<=exact(contact.world_tolerance)**2:
                raise GeometryError("embedded tangent replacement reaches the pair tolerance")
            piece = CapPiece(a,b,curve.subcurve(start,end))
            shared_piece = segments.get(frozenset((a,b)))
            if shared_piece is not None:
                edge_id,_ = installed[shared_piece]
                installed[piece] = edge_id,model.edges[edge_id].start==a
            parts.append(piece)
        parts = tuple(parts)
        replacements.append(RulingReplacement(face,source,True,parts))
    _apply_boundary_splits(model,replacements,check,edge_preimage_draft,installed)

    if type(contact) is ParallelCrossingContact:
        from .r4_parallel_crossing import apply_parallel_dividers, bind_parallel_points

        physical = {ports:installed[piece][0] for ports,piece in segments.items()}
        apply_parallel_dividers(model,contact,station_ids,physical,shared,check)
        return tuple(shared),bind_parallel_points(model,contact,station_ids,check)

    for span,edge_id in zip(contact.spans,shared,strict=True):
        check()
        if span.interior:
            edge = model.edges[edge_id]
            points = tuple(exact_vector(model.vertex_position(vertex)) for vertex in (edge.start,edge.end))
            proof = TangentGeneratorProvenance(contact.face_ids,exact(contact.world_tolerance),_keys(points))
            prior = model.interior_edges.get(edge_id)
            if prior is None:
                model.add_interior_edge(edge_id,span.interior,proof)
            elif prior.face_ids!=span.interior or prior.provenance.face_ids!=contact.face_ids:
                raise GeometryError("retained tangent edge has different source owners")
        if set(model.faces_using_edge(edge_id)) | set(model.faces_using_interior_edge(edge_id)) != set(contact.face_ids):
            raise GeometryError("embedded tangent installation lost a source owner")
    points = tuple((station,station_ids[exact_vector(station.position)],owners) for station,owners in contact.isolated)
    return tuple(shared),points


def _bound_description(model, faces):
    from .r4_cylinder_tangent_point import _cylinder_tangent_overlap, _plane_tangent_overlap

    sources = _face_pair(model,faces)
    clip = (_cylinder_tangent_overlap if all(type(face.surface) is Cylinder for face in sources)
            else _plane_tangent_overlap)
    with (nullcontext() if trim_membership_enabled() else experimental_trim_membership()):
        overlap = clip(model,faces,lambda: None)
        if overlap is None:
            raise GeometryError("stored tangent generator has no exact live source")
        spans,_ = describe_tangent(model,faces,overlap,lambda: None)
    return spans


def bind_tangent_edge(model, edge, owners, points, proof):
    from .curves import Straight
    from .interior_edges import InteriorEdge, _face_boundary_checksum

    spans = _bound_description(model,proof.face_ids)
    extents = []
    for face in _face_pair(model,proof.face_ids):
        surface = face.surface
        if type(surface) is Cylinder:
            extents.append(4*exact(surface.radius)+abs(exact(surface.height)))
        else:
            corners = (exact_vector(model.vertex_position(model.oriented_start_vertex(use))) for use in face.loop)
            extents.append(sum(max(column)-min(column) for column in zip(*corners)))
    extent = max(extents)
    bound = max(exact(model.tolerance.length),exact(model.tolerance.relative_length)*extent)
    matches = [span for span in spans if points in (span.points,span.points[::-1])]
    if (len(matches)!=1 or not owners or matches[0].interior!=owners or proof.endpoint_keys!=_keys(points)
            or not 0<proof.tolerance<=bound or type(edge.curve) not in (Straight,LineRange)
            or sum((a-b)**2 for a,b in zip(*points,strict=True))<=proof.tolerance**2):
        raise GeometryError("invalid interior tangent span source or endpoints")
    if type(edge.curve) is LineRange and tuple(edge.curve.exact_point(i) for i in (0,1))!=points:
        raise GeometryError("interior tangent curve has different endpoints")
    if {face for face,identifier in matches[0].boundary if identifier==edge.id}!=set(proof.face_ids)-set(owners):
        raise GeometryError("interior tangent curve has different boundary incidence")
    if set(model.faces_using_edge(edge.id))!=set(proof.face_ids)-set(owners):
        raise GeometryError("interior tangent curve has an extra or missing boundary owner")
    sources = tuple(_face_boundary_checksum(model,model.faces[face]) for face in proof.face_ids)
    binding = tuple(definition_checksum((owner,sources)) for owner in owners)
    return InteriorEdge(edge.id,owners,(edge.start,edge.end),points,binding,definition_checksum(edge.curve),proof)


def validate_tangent_group(model, faces, records):
    expected = {frozenset(span.points) for span in _bound_description(model,faces) if span.interior}
    actual = {frozenset(record.vertex_points) for record in records}
    if len(actual)!=len(records) or actual!=expected:
        raise GeometryError("interior tangent edges do not cover the certified source intervals")
