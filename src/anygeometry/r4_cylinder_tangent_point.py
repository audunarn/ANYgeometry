"""Source-bound point contacts on finite cylinder boundaries."""

from dataclasses import dataclass

from .batch_intersections import FacePointContact
from .curves import Arc, Straight
from .errors import GeometryError
from .exact_predicates import exact, exact_cross, exact_dot, exact_squared_distance, exact_vector
from .line_ranges import LineRange
from .planar_exact import ExactLine, ExactPlane, clip_line_to_region, region_is_simple
from .r4_trim_membership import (
    CylinderTrim, OrthogonalCylinderTrim, TrimMembershipRefusal, _coordinates, _det, certificate_for, classify_point,
    exact_ray, oblique_trim_bound, trim_membership_enabled,
)
from .rational_conic_span import RationalConicSpan
from .surfaces import Cylinder, Plane


@dataclass(frozen=True, slots=True)
class TangentEdgePort:
    edge: int
    curves: tuple[RationalConicSpan | LineRange, RationalConicSpan | LineRange]


@dataclass(frozen=True, slots=True)
class CylinderTangentPointContact(FacePointContact):
    vertices: tuple[int | None, int | None]
    ports: tuple[TangentEdgePort | None, TangentEdgePort | None] = (None, None)


def _uses(face):
    return (use for loop in (face.loop, *face.holes) for use in loop)


def _position_on_edge(point, a, b):
    direction = tuple(y-x for x,y in zip(a,b,strict=True))
    squared = exact_dot(direction,direction)
    if not squared:
        return None
    offset = tuple(p-x for p,x in zip(point,a,strict=True))
    parameter = exact_dot(direction,offset)/squared
    if 0 < parameter < 1 and tuple(x+parameter*d for x,d in zip(a,direction,strict=True)) == point:
        return parameter
    return None


def _require_editable_port(model, face, edge):
    if (set(model.faces_using_edge(edge.id)) != {face.id} or model.members_using_edge(edge.id)
            or model._source_attachments.get(("edge", edge.id))
            or model._target_attachments.get(("edge", edge.id))
            or model._orientation_members.get(("edge", edge.id))):
        raise TrimMembershipRefusal(face.id, "tangent_point", "bound source edge requires an explicit use or attachment remap")


def _straight_port(model, face, point, tolerance, *, editable):
    for use in _uses(face):
        edge = model.edges[use.edge]
        if type(edge.curve) not in (Straight, LineRange):
            continue
        a,b = (exact_vector(model.vertex_position(vertex)) for vertex in (edge.start,edge.end))
        parameter = _position_on_edge(point,a,b)
        if parameter is None:
            continue
        if editable:
            _require_editable_port(model,face,edge)
        source = edge.curve if type(edge.curve) is LineRange else LineRange(a,b)
        if (source.exact_point(0),source.exact_point(1)) != (a,b):
            raise TrimMembershipRefusal(face.id,"tangent_point","straight carrier disagrees with its source vertices")
        if editable and min(exact_squared_distance(point,corner) for corner in (a,b)) <= exact(tolerance)**2:
            raise TrimMembershipRefusal(face.id,"tangent_point","edge remainder reaches the pair tolerance")
        return TangentEdgePort(edge.id,(source.subcurve(0,parameter),source.subcurve(parameter,1)))
    return None


def _cap_port(model, face, trim, point, tolerance, *, editable):
    from .curved_intersections import _exact_circumcircle
    from .r4_coincident_cylinders import _chord_exceeds

    x, y, height = _coordinates(point, trim.origin, trim.frame)
    ray = exact_ray(x, y)
    axis = trim.frame[2]
    center = tuple(value + height * direction for value, direction in zip(trim.origin, axis, strict=True))
    for use in _uses(face):
        edge = model.edges[use.edge]
        source = edge.curve
        if type(source) not in (Arc, RationalConicSpan):
            continue
        a, b = (exact_vector(model.vertex_position(v)) for v in (edge.start, edge.end))
        start, end = (exact_ray(*_coordinates(p, trim.origin, trim.frame)[:2]) for p in (a, b))
        direction = 1 if _det(start, end) > 0 else -1
        if direction * _det(start, ray) <= 0 or direction * _det(ray, end) <= 0:
            continue
        if type(source) is Arc:
            via = model.vertex_position(source.via_vertex)
            circle = _exact_circumcircle((a, via, b))
            if circle is None or circle[0] != center or circle[2] != trim.radius ** 2:
                continue
            radial, target = (tuple(p - c for p, c in zip(station, center, strict=True))
                              for station in (a, b))
            tangent = tuple(direction * v for v in exact_cross(axis, radial))
            limit = exact_dot(tangent, target) / (trim.radius ** 2 + exact_dot(radial, target))
            source = RationalConicSpan(center, radial, tangent, (0, limit))
        if source.center != center or (source.exact_point(0), source.exact_point(1)) != (a, b):
            continue
        parameter = source._projected_parameter(point)
        if parameter is None or not 0 < parameter < 1 or source.exact_point(parameter) != point:
            continue
        if editable:
            _require_editable_port(model,face,edge)
            if not all(_chord_exceeds(first, last, trim.radius, tolerance)
                       for first, last in ((start, ray), (ray, end))):
                raise TrimMembershipRefusal(face.id, "tangent_cap", "cap remainder reaches the pair tolerance")

        return TangentEdgePort(edge.id, (source.subcurve(0, parameter), source.subcurve(parameter, 1)))
    return None


def _record_point(model, face_ids, trims, point, tolerance, check, *, interiors=(), editable=True):
    position = tuple(map(float,point))
    vertices,ports = [],[]
    for face_id,trim in zip(face_ids,trims,strict=True):
        check()
        face = model.faces[face_id]
        if trim is not None and face_id not in interiors and classify_point(trim,point,tolerance).state != "Boundary":
            return None
        stations = (model.oriented_start_vertex(use) for use in _uses(face))
        matching = {v for v in stations if exact_vector(model.vertex_position(v)) == point}
        if len(matching)>1:
            return None
        port = None
        if not matching:
            if trim is not None:
                port = _cap_port(model,face,trim,point,tolerance,editable=editable)
            if port is None:
                port = _straight_port(model,face,point,tolerance,editable=editable)
            if port is None and face_id not in interiors:
                return None
        vertices.append(next(iter(matching),None))
        ports.append(port)
    if exact_vector(position) != point:
        raise TrimMembershipRefusal(face_ids[0],"tangent_point","exact contact point is not representable")
    return CylinderTangentPointContact(face_ids,position,tolerance,tuple(vertices),tuple(ports))


def _plate_region(model, face, plate, check):
    loops = []
    for loop in (face.loop,*face.holes):
        points = []
        for use in loop:
            check()
            edge = model.edges[use.edge]
            if type(edge.curve) not in (Straight,LineRange):
                return None
            a,b = (exact_vector(model.vertex_position(v)) for v in (edge.start,edge.end))
            if type(edge.curve) is LineRange and (edge.curve.exact_point(0),edge.curve.exact_point(1)) != (a,b):
                return None
            start = a if use.forward else b
            if exact_dot(plate.normal,start) != plate.offset():
                return None
            points.append(plate.uv(start))
        loops.append(tuple(points))
    if not region_is_simple(loops):
        return None
    return tuple(loops)


def _plate_line_clip(model, face, plate, generator, check):
    loops = _plate_region(model,face,plate,check)
    if loops is None:
        return None
    return clip_line_to_region(plate.uv(generator.anchor),plate.uv_direction(generator.direction),loops)


def axial_material_sections(trim, ray):
    """Return the closed material intervals on an authored chart ray."""
    if type(trim) is OrthogonalCylinderTrim:
        from .r4_orthogonal_trim import generator_sections
        return generator_sections(trim,ray)

    def side_tests(sector):
        return _det(sector.sides[0],ray),_det(ray,sector.sides[1])

    if min(side_tests(trim)) < 0:
        return ()
    spans = [trim.heights]
    for hole in trim.holes:
        if min(side_tests(hole)) > 0:
            low,high = hole.heights
            spans = [(a,b) for left,right in spans for a,b in
                     ((left,min(right,low)),(max(left,high),right)) if a<=b]
    return tuple(spans)


def _cylinder_generator_intervals(trim, generator):
    x,y,height = _coordinates(generator.anchor,trim.origin,trim.frame)
    direction = exact_dot(generator.direction,trim.frame[2])
    return tuple(sorted(tuple(sorted((value-height)/direction for value in interval))
                        for interval in axial_material_sections(trim,exact_ray(x,y))))


def _intersect_generator(spans, intervals, isolated=()):
    contacts,positive = set(),[]
    for low,high in spans:
        contacts.update(t for t in isolated if low<=t<=high)
        for start,end in intervals:
            first,last = max(low,start),min(high,end)
            if first < last:
                positive.append((first,last))
            if first == last:
                contacts.add(first)
    merged = []
    for start,end in sorted(positive):
        if merged and start<=merged[-1][1]:
            merged[-1] = merged[-1][0],max(end,merged[-1][1])
        else:
            merged.append((start,end))
    points = tuple(t for t in sorted(contacts) if not any(a<=t<=b for a,b in merged))
    return tuple(merged),points


def require_exact_generator_trims(trims):
    for trim in trims:
        if trim is not None and any(sector.boundary_error for sector in (trim,*trim.holes)):
            raise TrimMembershipRefusal(trim.face_id, "tangent_span_source",
                                        "finite generator requires exact outer and hole source boundaries")


def _plane_tangent_overlap(model, face_ids, check):
    a,b = face_ids
    plane_id,cylinder_id = (a,b) if type(model.faces[a].surface) is Plane else (b,a)
    plane_face = model.faces[plane_id]
    cylinder = model.faces[cylinder_id].surface
    plate = ExactPlane.from_plane(plane_face.surface)
    origin,axis = exact_vector(cylinder.origin),exact_vector(cylinder.axis)
    norm = exact_dot(plate.normal,plate.normal)
    distance = exact_dot(plate.normal,origin)-plate.offset()
    if (exact_dot(axis,axis)!=1 or exact_dot(plate.normal,axis)
            or distance**2 != exact(cylinder.radius)**2*norm):
        return None
    trim = certificate_for(model,cylinder_id,material_holes=True)
    if type(trim) is not CylinderTrim or oblique_trim_bound(trim):
        return None
    anchor = tuple(o-distance*n/norm for o,n in zip(origin,plate.normal,strict=True))
    generator = ExactLine(anchor,axis)
    spans = _cylinder_generator_intervals(trim,generator)
    if not spans:
        return None
    clipped = _plate_line_clip(model,plane_face,plate,generator,check)
    if clipped is None:
        return None
    intervals,points = _intersect_generator(spans,*clipped)
    return tuple(trim if face==cylinder_id else None for face in face_ids),generator,intervals,points


def tangent_contact(model, face_ids, tolerance, check, *, include_spans=False):
    """Bind the finite tangent generator or singleton to the live authored sources."""
    if not trim_membership_enabled():
        raise GeometryError("cylinder tangent contacts require active R4 trim membership")

    a,b = (model.faces[face_id].surface for face_id in face_ids)
    from .r4_support_events import admit_r4_inputs
    admit_r4_inputs((a,b),tolerance,what="tangent contact")                 # decision 104
    two_cylinders = type(a) is type(b) is Cylinder
    if two_cylinders:
        overlap = _cylinder_tangent_overlap(model,face_ids,check)
        if overlap is None and include_spans:
            from .r4_parallel_crossing import plan_parallel_crossing

            return plan_parallel_crossing(model,face_ids,tolerance,check)
    elif {type(a),type(b)} == {Plane,Cylinder}:
        overlap = _plane_tangent_overlap(model,face_ids,check)
    else:
        return None
    if overlap is None:
        return None
    trims,generator,intervals,contacts = overlap
    if intervals and not include_spans:
        return None
    if intervals and two_cylinders:
        require_exact_generator_trims(trims)
    if intervals and not contacts:
        from .r4_ruling_contact_split import plan_tangent_boundary_split
        boundary = plan_tangent_boundary_split(model,face_ids,generator,intervals,exact(tolerance),check)
        if boundary is not None:
            return boundary
    if not intervals and len(contacts)==1:
        parameter, = contacts
        point = generator.at(parameter)
        if two_cylinders:
            return _bind_cylinder_singleton(model,face_ids,trims,point,tolerance,check)
        tangent = _record_point(model,face_ids,trims,point,tolerance,check)
        if tangent is not None:
            return tangent
    if include_spans and (intervals or contacts):
        from .r4_tangent_embedded import plan_embedded_tangent
        return plan_embedded_tangent(model,face_ids,overlap,tolerance,check)
    return None


def _cylinder_tangent_overlap(model, face_ids, check):
    a,b = (model.faces[face_id].surface for face_id in face_ids)
    axis,other = exact_vector(a.axis),exact_vector(b.axis)
    dot = exact_dot(axis,other)
    if exact_dot(axis,axis)!=1 or exact_dot(other,other)!=1 or abs(dot)!=1:
        return None
    origin = exact_vector(a.origin)
    displacement = tuple(x-y for x,y in zip(exact_vector(b.origin),origin,strict=True))
    axial = exact_dot(displacement,axis)
    radial = tuple(value-axial*component for value,component in zip(displacement,axis,strict=True))
    squared = exact_dot(radial,radial)
    r,s = exact(a.radius),exact(b.radius)
    if not squared or squared not in ((r+s)**2,(r-s)**2):
        return None
    check()

    left,right = (certificate_for(model,face_id,material_holes=True) for face_id in face_ids)
    if any(type(trim) is not CylinderTrim or oblique_trim_bound(trim) for trim in (left, right)):
        return None
    low,high = sorted(axial+dot*value for value in right.heights)
    begin,end = max(low,left.heights[0]),min(high,left.heights[1])
    if begin>end:
        return None

    scale = (squared+r*r-s*s)/(2*squared)
    line = ExactLine(tuple(o+scale*p for o,p in zip(origin,radial,strict=True)),axis)
    if begin==end and not left.holes and not right.holes:
        # A cap singleton retains the common closed-boundary check, including
        # the typed refusal for a port within tolerance that is not exact.
        return (left,right),line,(),(begin,)
    clips = tuple(_cylinder_generator_intervals(trim,line) for trim in (left,right))
    intervals,points = _intersect_generator(*clips)
    return (left,right),line,intervals,points


def _bind_cylinder_singleton(model, face_ids, trims, point, tolerance, check, *, editable=True):
    contact = _record_point(model,face_ids,trims,point,tolerance,check,editable=editable)
    if contact is None and all(classify_point(trim,point,tolerance).state == "Boundary" for trim in trims):
        raise TrimMembershipRefusal(face_ids[0], "tangent_point_source",
                                    "the exact support point lacks a unique exact authored station on both owners")
    return contact


def validate_tangent_points(model, plan, contacts, check):
    """Rebuild each stored point from the original selected supports and boundary stations."""
    from .batch_intersections import _face_arrangement_tolerance
    from .material_arrangement import MaterialDomain

    selected = {handle.id for handle in plan.operands if handle.kind=="face"}
    for handle in plan.operands:
        if handle.kind=="sheet":
            selected.update(model.face_uses[use].face_id for use in model.sheets[handle.id].face_use_ids)
    seen, cap_edges = set(), set()
    for contact in contacts:
        check()
        pair = contact.face_ids
        if len(pair)!=2 or pair[0]>=pair[1] or not set(pair)<=selected or pair in seen:
            raise GeometryError("invalid cylinder tangent point owners")
        seen.add(pair)
        tolerance = max(_face_arrangement_tolerance(model,MaterialDomain.from_model(model,face_id))
                        for face_id in pair)
        if tangent_contact(model, pair, tolerance, check) != contact:
            raise GeometryError("cylinder tangent point source changed")
        for cap in contact.ports:
            if cap is not None:
                if cap.edge in cap_edges:
                    raise GeometryError("tangent point has competing edge split stations")
                cap_edges.add(cap.edge)


def live_tangent_vertices(model, contact):
    """Resolve only the equal source occurrences that are still on their owners."""
    from .entities import EntityRef

    vertices = []
    for face_id,source in zip(contact.face_ids,contact.vertices,strict=True):
        if source is None:
            continue
        targets = model.resolve_ref(EntityRef("vertex",source))
        face = model.faces.get(face_id)
        if len(targets)!=1 or face is None:
            raise GeometryError("cylinder tangent point lost its source owners")
        target, = targets
        if (not any(model.oriented_start_vertex(use)==target.id for use in _uses(face))
                or tuple(model.vertex_position(target.id))!=contact.position):
            raise GeometryError("cylinder tangent point lost its exact corner incidence")
        vertices.append(target.id)
    return tuple(vertices)


def protected_vertices(model, contacts):
    """Keep exact point ports and retained cap endpoints out of approximate welds."""
    result = {v for contact in contacts for v in contact.vertices if v is not None}
    for contact in contacts:
        for cap in contact.ports:
            if cap is not None:
                edge = model.edges[cap.edge]
                result.update((edge.start, edge.end))
    return result


def split_tangent_ports(model, contact, station, check, edge_preimage_draft):
    """Replace each bound edge by two exact pieces in its original direction."""
    from .entities import EntityRef
    from .edge_subcurve_preimages import _drop_edge_subcurve_records
    from .r4_cap_contact_split import _replace_boundary_occurrences

    for owner, cap in zip(contact.face_ids, contact.ports, strict=True):
        if cap is None:
            continue
        check()
        face, edge = model.faces[owner], model.edges[cap.edge]
        if (type(edge.curve) not in (Arc, RationalConicSpan, Straight, LineRange)
                or set(model.faces_using_edge(edge.id)) != {owner}
                or not any(use.edge == edge.id for use in _uses(face))):
            raise GeometryError("cylinder tangent cap lost its bound source edge")
        ports = edge.start, station, edge.end
        a, b, c = (exact_vector(model.vertex_position(v)) for v in ports)
        left, right = cap.curves
        if ((left.exact_point(0), left.exact_point(1), right.exact_point(0), right.exact_point(1))
                != (a, b, b, c)):
            raise GeometryError("cylinder tangent cap lost its exact endpoint incidence")
        children = tuple(model.add_curve(a, b, curve)
                         for a, b, curve in zip(ports[:-1], ports[1:], cap.curves, strict=True))
        loop_id,index = next((number,i) for number,loop in enumerate((face.loop,*face.holes))
                             for i,use in enumerate(loop) if use.edge==edge.id)
        replacement = model._replace_edge_in_loop(face,edge.id,*children)
        loop = (replacement.loop,*replacement.holes)[loop_id]
        _replace_boundary_occurrences(model,replacement,edge.id,index,
                                      loop[index:index+len(children)],check,loop_id=loop_id)
        model._delete_entity("edge", edge.id)
        model.record_replacement(EntityRef("edge", edge.id), tuple(EntityRef("edge", e) for e in children))
        if type(edge.curve) is Arc:
            model._retire_unreferenced_owned_control(edge.curve.via_vertex)
        if edge_preimage_draft is not None:
            _drop_edge_subcurve_records(edge_preimage_draft, (edge.id, *children))


def query_cylinder_tangent(model, first, second, policy):
    """Report a finite common generator or singleton with authored source proof."""
    if not trim_membership_enabled():
        raise GeometryError("cylinder tangent queries require active R4 trim membership")
    return _query_tangent(model,first,second,policy,two_cylinders=True)


def query_plane_tangent(model, first, second, policy):
    """Report the finite tangent generator using the same exact clip as planning."""
    if not trim_membership_enabled():
        raise GeometryError("cylinder tangent queries require active R4 trim membership")
    return _query_tangent(model,first,second,policy,two_cylinders=False)


def _query_tangent(model, first, second, policy, *, two_cylinders):
    from .arrangement_geometry import LinePath
    from .attachment_stations import certified_tangent_attachment_station
    from .batch_intersections import _face_arrangement_tolerance
    from .curved_intersections import _certificate, _result
    from .material_arrangement import MaterialDomain
    from .predicates import IntersectionComponent, IntersectionDimension, IntersectionKind, IntersectionQuality

    examined = 0
    tolerance = model.tolerance.length
    face_ids = tuple(sorted((first.id,second.id)))
    algorithm = "r4_certified_cylinder_tangent_point" if two_cylinders else "r4_certified_plane_cylinder_tangent"
    clip = _cylinder_tangent_overlap if two_cylinders else _plane_tangent_overlap

    def check():
        nonlocal examined
        examined += 1
        if examined > policy.max_boxes_per_pair:
            raise GeometryError("tangent query exceeds its predicate budget")

    def component(points, curve):
        lifted = []
        residual = 0.
        for handle in (first,second):
            stations = []
            for point in points:
                check()
                uv,error = certified_tangent_attachment_station(model,handle.id,point,tolerance)
                stations.append(uv)
                residual = max(residual,error)
            lifted.append(tuple(stations))
        certificate = _certificate(algorithm,tolerance,residual=residual,boxes=examined)
        if curve is None:
            parameters = {"first_parameter":lifted[0][0],"second_parameter":lifted[1][0]}
        else:
            parameters = {"first_parameter_path":lifted[0],"second_parameter_path":lifted[1],
                          "analytic_curve":curve}
        return IntersectionComponent(points,IntersectionQuality.EXACT,max_residual=residual,
                                     certificate=certificate,first_subparent=first,second_subparent=second,
                                     **parameters)

    def witness(parameter):
        point = line.at(parameter)
        if two_cylinders:
            owners = tuple(face for face in face_ids if interior(face,point))
            station = _record_point(model,face_ids,trims,point,tolerance,check,interiors=owners,editable=False)
            if station is None:
                raise TrimMembershipRefusal(face_ids[0], "tangent_span_source", "interval endpoint has no exact authored station")
            return station.position
        position = tuple(map(float,point))
        if exact_vector(position) != point:
            raise GeometryError("tangent query endpoint is not exactly representable")
        return position

    try:
        clipped = clip(model,face_ids,check)
        if clipped is None:
            return None
        trims,line,intervals,isolated = clipped
        if not intervals and not isolated:
            return None
        singleton = two_cylinders and not intervals and len(isolated)==1
        if two_cylinders and not singleton:
            algorithm = "r4_certified_cylinder_tangent_span"
        if not singleton:
            require_exact_generator_trims(trims)
        if len(intervals)+len(isolated) > policy.max_components:
            raise GeometryError("tangent query exceeds its component budget")
        tolerances = tuple(_face_arrangement_tolerance(model,MaterialDomain.from_model(model,face_id))
                           for face_id in face_ids)
        tolerance = max(tolerances) if two_cylinders else min(tolerances)
        records = []
        if singleton:
            station = _bind_cylinder_singleton(model,face_ids,trims,line.at(isolated[0]),tolerance,check,editable=False)
            if station is None:
                return None
            records.append(component((station.position,),None))
        else:
            if two_cylinders:
                from .r4_tangent_embedded import describe_tangent
                _,interior = describe_tangent(model,face_ids,clipped,check)
            for low,high in intervals:
                points = witness(low),witness(high)
                records.append(component(points,LinePath(*points)))
            for station in isolated:
                records.append(component((witness(station),),None))
    except (GeometryError, ValueError, OverflowError) as error:
        return _result(first,second,IntersectionKind.UNCLASSIFIED,tolerance=tolerance,algorithm=algorithm,
                       diagnostics=(str(error),),boxes=examined)
    return _result(first,second,IntersectionKind.TANGENT if intervals else IntersectionKind.TOUCH_POINT,
                   records,tolerance=tolerance,algorithm=algorithm,
                   dimension=IntersectionDimension.CURVE if intervals else IntersectionDimension.POINT,
                   boxes=examined)
