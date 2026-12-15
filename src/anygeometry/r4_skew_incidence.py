"""Plan and bind source-exact interior incidence for skew-cylinder branches."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import dist

from .analytic_roots import _value
from .algebraic_trim_span import AlgebraicTrimSpan, TrimStation
from .curves import Straight
from .definition_binding import definition_checksum
from .exact_predicates import Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .r4_interior_batch import RulingStation
from .r4_algebraic_ports import AlgebraicCut, binding_for_port, match_station, split_carrier
from .line_ranges import LineRange
from .r4_nonparallel_cylinders import _native_coverage, _support_gap, trace_intersection
from .r4_support_events import R4SupportRefusal
from .retained_cylinder_branch import RetainedCylinderBranch
from .surfaces import Cylinder


@dataclass(frozen=True, slots=True)
class SkewEdgeProvenance:
    face_ids: tuple[int, int]
    tolerance: Fraction
    endpoint_keys: tuple[str, str]


@dataclass(frozen=True, slots=True)
class Port:
    key: str
    point: tuple
    vertex_id: int | None
    rulings: tuple[RulingStation | AlgebraicCut, ...]


@dataclass(frozen=True, slots=True)
class SkewContact:
    faces: tuple[int, int]
    tolerance: Fraction
    curves: tuple[RetainedCylinderBranch, ...]
    isolated: tuple
    ports: tuple[Port, ...]
    existing: tuple[int, ...]


def _key(station):
    return definition_checksum(station.identity)


def provenance(faces, tolerance, curve):
    return SkewEdgeProvenance(faces,tolerance,tuple(_key(s) for s in (curve.branch.start,curve.branch.end)))


def _trim(model, face_id):
    from .interior_edges import _coalesced_trim

    face = model.faces[face_id]
    if (type(face.surface) is not Cylinder or face.holes
            or face.parameterization is not None and face.parameterization is not face.surface):
        raise R4SupportRefusal("skew contact requires a bound native cylinder owner")
    trim = _coalesced_trim(model,face)
    if trim is None or trim.boundary_error:
        raise R4SupportRefusal("skew contact requires an exact finite authored cylinder rectangle")
    return trim


def _geometry(model, faces, tolerance, check, *, allow_points=False):
    first,second = (_trim(model,face) for face in faces)
    for trim in (first,second):
        _native_coverage(trim,tolerance)
    if _support_gap(first,second,tolerance):
        return ((),()) if allow_points else ()
    branches, isolated = trace_intersection(first,second,float(tolerance),check)
    if isolated and (branches or not allow_points):
        raise R4SupportRefusal("skew contact needs finite branch incidence or proved support separation")
    if not branches and not isolated:
        raise R4SupportRefusal("empty skew contact lacks proved support separation")
    for branch in branches:
        check()
        chart = branch.start.chart
        middle = (branch.start.root.upper+branch.end.root.lower)/2
        def sign_at(poly):
            value = _value(poly,middle)
            return (value>0)-(value<0)
        if any(gate.sign(sign_at,branch.start.branch,sign_at(chart.discriminant)) <= 0 for gate in chart.gates):
            raise R4SupportRefusal("skew branch runs along an authored trim and needs a boundary representation")
    curves = tuple(RetainedCylinderBranch.from_source(item) for item in branches)
    return (curves,isolated) if allow_points else curves


def _boundary_vertices(model, face_id):
    return {model.oriented_start_vertex(use) for use in model.faces[face_id].loop}


def _source_ruling(model, owner, point):
    candidates = []
    for use in model.faces[owner].loop:
        edge = model.edges[use.edge]
        if type(edge.curve) is not Straight:
            continue
        a,b = (exact_vector(model.vertex_position(v)) for v in (edge.start,edge.end))
        direction = tuple(y-x for x,y in zip(a,b,strict=True))
        offset = tuple(y-x for x,y in zip(a,point,strict=True))
        if not any(direction) or any(exact_cross(direction,offset)):
            continue
        parameter = exact_dot(direction,offset)/exact_dot(direction,direction)
        if 0 < parameter < 1:
            candidates.append(RulingStation(edge.id,parameter,point,a,b))
    if len(candidates) != 1 or set(model.faces_using_edge(candidates[0].edge_id)) != {owner}:
        raise R4SupportRefusal("skew boundary port needs one exact, singly owned straight ruling")
    return candidates[0]


def _known_point(model, faces, point):
    from .structural import AttachmentEvidence, AttachmentKind

    by_face = tuple({attachment.source_id for identifier in model._target_attachments.get(("face",face),())
                     for attachment in (model.attachments[identifier],)
                     if attachment.kind is AttachmentKind.VERTEX_ON_FACE and attachment.source_kind == "vertex"
                     and attachment.evidence is AttachmentEvidence.EXACT
                     and exact_vector(model.vertex_position(attachment.source_id)) == point} for face in faces)
    candidates = by_face[0] & by_face[1]
    if len(candidates)>1:
        raise R4SupportRefusal("isolated skew point has competing persisted vertex attachments")
    return next(iter(candidates),None)


def _ports(model, faces, curves, isolated, tolerance, check):
    ports, coordinates = {}, {}
    trims = tuple(_trim(model,face) for face in faces)
    inputs = tuple((station,False) for curve in curves for station in (curve.branch.start,curve.branch.end))
    for station,standalone in (*inputs,*((station,True) for station in isolated)):
        key = _key(station)
        if key in ports:
            continue
        check()
        output,_ = station.point(float(tolerance))
        if coordinates.setdefault(output,key) != key:
            raise R4SupportRefusal("distinct skew port identities collapse to the same finite vertex")
        existing, rulings = set(), []
        exact_point = station.rational_point()
        if standalone:
            if exact_point != exact_vector(output):
                raise R4SupportRefusal("isolated skew point needs an exact persisted vertex station")
            prior = _known_point(model,faces,exact_point)
            if prior is not None:
                existing.add(prior)
        for i,gate in station.boundary_gates(check):
            owner = faces[i]
            visible = {vertex for vertex in _boundary_vertices(model,owner)
                       if exact_vector(model.vertex_position(vertex)) == exact_point}
            if visible:
                existing.update(visible)
            elif gate >= 2 and exact_point == exact_vector(output):
                rulings.append(_source_ruling(model,owner,exact_point))
            else:
                rulings.append(binding_for_port(model,trims[i],trims[1-i],gate,station,check))
        if len(existing)>1:
            raise R4SupportRefusal("skew port has distinct authored vertex IDs")
        ports[key] = Port(key,output,next(iter(existing),None),tuple(rulings))
    return tuple(ports[key] for key in sorted(ports))


def make_contact(model, faces, tolerance, check):
    from .r4_support_events import admit_r4_inputs
    admit_r4_inputs(tuple(model.faces[face].surface for face in faces if face in model.faces), tolerance,
                    what="skew contact")                                    # decision 104
    faces = tuple(sorted(faces))
    tolerance = exact(tolerance)
    records = tuple(record for record in model.interior_edges.values()
                    if type(record.provenance) is SkewEdgeProvenance and record.face_ids == faces)
    if records:
        tolerances = {record.provenance.tolerance for record in records}
        if len(tolerances) != 1:
            raise R4SupportRefusal("persisted skew graph has inconsistent owner tolerances")
        tolerance = next(iter(tolerances))
    curves,isolated = _geometry(model,faces,tolerance,check,allow_points=True)
    persisted = {record.curve_binding:record.edge_id for record in records}
    if persisted:
        expected = {definition_checksum(curve) for curve in curves}
        if expected != persisted.keys():
            raise R4SupportRefusal("persisted skew graph does not match both live owners")
        return SkewContact(faces,tolerance,curves,(),(),tuple(persisted[definition_checksum(curve)] for curve in curves))
    return SkewContact(faces,tolerance,curves,isolated,_ports(model,faces,curves,isolated,tolerance,check),())


def validate_contacts(model, plan, check):
    import numpy as np
    from .batch_intersections import _domain_bounds
    from .material_arrangement import MaterialDomain

    selected = {handle.id for handle in plan.operands if handle.kind == "face"}
    for handle in plan.operands:
        if handle.kind == "sheet":
            selected.update(model.face_uses[use].face_id for use in model.sheets[handle.id].face_use_ids)
    used = set()
    for contact in plan.skew_contacts:
        check()
        if type(contact) is not SkewContact or not set(contact.faces) <= selected or used.intersection(contact.faces):
            raise R4SupportRefusal("skew plan contains unselected or competing owner graphs")
        used.update(contact.faces)
        bounds = tuple(_domain_bounds(MaterialDomain.from_model(model,face)) for face in contact.faces)
        tolerance = min(model.tolerance.effective_length(float(np.linalg.norm(hi-lo))) for lo,hi in bounds)
        if contact != make_contact(model,contact.faces,tolerance,check):
            raise R4SupportRefusal("skew plan source events changed before application")


def _owner_digest(model, face_id):
    from .interior_edges import _face_boundary_checksum

    return _face_boundary_checksum(model,model.faces[face_id])


def bind_skew_edge(model, edge, owners, points, proof):
    from .interior_edges import InteriorEdge

    if (owners != proof.face_ids or len(owners) != 2 or type(proof.tolerance) is not Fraction
            or proof.tolerance <= 0 or type(edge.curve) is not RetainedCylinderBranch):
        raise R4SupportRefusal("skew interior edge has invalid source ownership")
    # Original edges may have conservative bound overreach. The cylinder
    # radius and finite axial height bound any qualified source tolerance.
    for face_id in owners:
        support = model.faces[face_id].surface
        if type(support) is not Cylinder:
            raise R4SupportRefusal("skew interior edge lost its cylinder owner")
        bound = 4*exact(support.radius)+abs(exact(support.height))
        if proof.tolerance > max(exact(model.tolerance.length),exact(model.tolerance.relative_length)*bound):
            raise R4SupportRefusal("skew source tolerance exceeds its finite owner allowance")
    curves = _geometry(model,owners,proof.tolerance,lambda: None)
    if edge.curve not in curves or provenance(owners,proof.tolerance,edge.curve) != proof:
        raise R4SupportRefusal("skew curve or root identities do not match both live owner trims")
    vertices = edge.start,edge.end
    stations = edge.curve.branch.start,edge.curve.branch.end
    trims = tuple(_trim(model,owner) for owner in owners)
    for vertex,point,station in zip(vertices,points,stations,strict=True):
        world,_ = station.point(float(proof.tolerance))
        if exact_vector(world) != point:
            raise R4SupportRefusal("skew endpoint proxy no longer binds its isolated source event")
        boundary = set(station.boundary_owners(lambda: None))
        for i,face_id in enumerate(owners):
            if (vertex in _boundary_vertices(model,face_id)) != (i in boundary):
                raise R4SupportRefusal("skew endpoint has the wrong finite owner boundary incidence")
            if i not in boundary:
                continue
            retained = tuple((source.curve,0 if source.start==vertex else 1)
                             for use in model.faces[face_id].loop for source in (model.edges[use.edge],)
                             if vertex in (source.start,source.end) and type(source.curve) is AlgebraicTrimSpan)
            if retained:
                for curve,end in retained:
                    if match_station(curve.carrier,station,trims[1-i],lambda: None) != curve.stations[end]:
                        raise R4SupportRefusal("skew boundary endpoint carries a different algebraic source root")
            elif station.rational_point() != point:
                raise R4SupportRefusal("skew boundary endpoint has no exact authored station")
    return InteriorEdge(edge.id,owners,vertices,points,tuple(_owner_digest(model,f) for f in owners),
                        definition_checksum(edge.curve),proof)


def validate_complete_graph(model, faces, records):
    tolerances = {record.provenance.tolerance for record in records}
    if len(tolerances) != 1:
        raise R4SupportRefusal("skew branch graph has inconsistent owner tolerances")
    expected = _geometry(model,faces,next(iter(tolerances)),lambda: None)
    actual = tuple(model.edges[record.edge_id].curve for record in records)
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise R4SupportRefusal("skew interior branch graph lacks complete source coverage")


def apply_contact(model, contact, check, edge_preimage_draft=None, *, intent):
    """Install one shared graph. Ruling ports use exact source parameters."""
    from .edge_attachment_remapping import split_edge_attachments
    from .intersections import _merge_vertex

    if contact.existing:
        return contact.existing
    ports = {port.key: port.vertex_id for port in contact.ports}
    cuts = {}
    for port in contact.ports:
        for source in port.rulings:
            cuts.setdefault(source.edge_id,[]).append((source,port.key))
    retained = {}
    for edge,items in sorted(cuts.items()):
        if any(type(source) is AlgebraicCut for source,_ in items):
            retained[edge] = items
            continue
        current = edge
        for station,key in sorted(items,key=lambda item: item[0].parameter):
            check()
            parameter = station.descendant_parameter(model,current)
            vertex,(_,current) = split_edge_attachments(model,current,float(parameter),check,ruling_station=station)
            if ports[key] is None:
                ports[key] = vertex
            elif ports[key] != vertex:
                _merge_vertex(model,vertex,ports[key])
    for port in contact.ports:
        check()
        if ports[port.key] is None:
            ports[port.key] = model.add_point(*port.point)
    for edge,items in sorted(retained.items()):
        check()
        carrier = next(source.carrier for source,_ in items if type(source) is AlgebraicCut)
        stations = [(source if type(source) is AlgebraicCut else
                     AlgebraicCut(edge,LineRange(source.start_world,source.end_world),
                                  TrimStation.rational(source.parameter)),ports[key]) for source,key in items]
        ordered = sorted(stations,key=lambda item:item[0].station.lower)
        cuts_and_vertices = tuple(zip(*ordered,strict=True))
        split_carrier(model,edge,*cuts_and_vertices,contact.tolerance,edge_preimage_draft)
    result = []
    for curve in contact.curves:
        check()
        proof = provenance(contact.faces,contact.tolerance,curve)
        edge = model.add_curve(*(ports[key] for key in proof.endpoint_keys),curve)
        model.add_interior_edge(edge,contact.faces,proof)
        result.append(edge)
    for station in contact.isolated:
        check()
        _attach_point(model,contact,ports[_key(station)],intent)
    return tuple(result)


def _attach_point(model, contact, vertex, intent):
    from .r4_trim_membership import _coordinates
    from .r4_cylinder_projection import chart_coordinates
    from .structural import AttachmentEvidence, AttachmentKind, AttachmentTargetKind, ParameterRange

    point = model.vertex_position(vertex)
    for owner in contact.faces:
        trim = _trim(model,owner)
        local = _coordinates(point,trim.origin,trim.frame)
        for level in range(L_MAX+1):
            try:
                uv = chart_coordinates(Canonical(level),trim.support,*local)
                break
            except _BudgetExhausted:
                continue
        else:
            raise R4SupportRefusal("isolated skew point has no certified owner coordinates")
        residual = dist(trim.support.evaluate(*uv),point)
        if residual > contact.tolerance:
            raise R4SupportRefusal("isolated skew point lift exceeds its owner tolerance")
        model.ensure_attachment(None,AttachmentKind.VERTEX_ON_FACE,AttachmentTargetKind.FACE,owner,
            ParameterRange(0.,0.),tuple(ParameterRange(value,value) for value in uv),
            source_kind="vertex",source_id=vertex,connection_intent=intent,
            evidence=AttachmentEvidence.EXACT,max_residual=residual,tolerance_used=float(contact.tolerance),
            provenance={"contract":"ANYGEOMETRY_ANALYTIC_FACE_POINT_JOINT_V1"})
