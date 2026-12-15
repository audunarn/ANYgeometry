"""Source-bound straight intersections and separation proofs for parallel cylinders."""

from dataclasses import dataclass, replace
from fractions import Fraction
from math import isqrt

from .errors import GeometryError
from .exact_predicates import exact, exact_cross, exact_dot, exact_squared_distance, exact_vector
from .planar_exact import ExactLine
from .r4_parallel_cylinders import parallel_axial_gap, parallel_radial_gap
from .r4_trim_membership import (
    CylinderTrim, OrthogonalCylinderTrim, TrimMembershipRefusal, certificate_for, trim_membership_enabled,
)


@dataclass(frozen=True, slots=True)
class _ParallelSeparation:
    lower_bound: Fraction
    diagnostic: str


def _source_intervals(model, faces, check, *, pair_tolerance, for_query=False, axial_ends_only=False):
    from .r4_cylinder_tangent_point import (
        _cylinder_generator_intervals, _intersect_generator, require_exact_generator_trims,
    )

    first,second = (model.faces[face].surface for face in faces)
    axis,other = exact_vector(first.axis),exact_vector(second.axis)
    sense = exact_dot(axis,other)
    if abs(sense)!=1 or exact_dot(axis,axis)!=1 or exact_dot(other,other)!=1:
        return None
    origin = exact_vector(first.origin)
    displacement = tuple(b-a for a,b in zip(origin,exact_vector(second.origin),strict=True))
    axial = exact_dot(displacement,axis)
    radial = tuple(d-axial*a for d,a in zip(displacement,axis,strict=True))
    distance_squared = exact_dot(radial,radial)
    r,s = exact(first.radius),exact(second.radius)
    inner_squared,outer_squared = (r-s)**2,(r+s)**2
    transverse = inner_squared < distance_squared < outer_squared
    if axial_ends_only:
        if not transverse:
            return None
        native_heights = tuple(sorted((0, exact(surface.height))) for surface in (first, second))
        left_low, left_high = native_heights[0]
        right_low, right_high = sorted(axial + sense*h for h in native_heights[1])
        if min(left_high, right_high) > max(left_low, right_low):
            return None
        from .r4_angular_patch import certified_support_patch_frame
        frames = (certified_support_patch_frame(surface) for surface in (first, second))
        if any(frame != inverse for frame, inverse in frames):
            return None
    if for_query and (distance_squared < inner_squared or distance_squared > outer_squared):
        check()
        tolerance = exact(pair_tolerance())
        gap = parallel_radial_gap(distance_squared,r,s,tolerance)
        diagnostic = ("parallel_cylinder_external_radial_separation" if gap.external
                      else "parallel_cylinder_nested_radial_separation")
        return _ParallelSeparation(gap.lower_bound(tolerance),diagnostic)
    tangent = distance_squared > 0 and distance_squared in (inner_squared,outer_squared)
    if not transverse and not (for_query and tangent):
        return None
    check()
    trims = tuple(certificate_for(model,face,material_holes=True) for face in faces)
    if any(type(trim) not in (CylinderTrim,OrthogonalCylinderTrim) for trim in trims):
        return None
    if axial_ends_only:
        for trim, (native_low, native_high) in zip(trims, native_heights, strict=True):
            if trim.heights[0] < native_low or trim.heights[1] > native_high:
                raise TrimMembershipRefusal(
                    trim.face_id, "parallel_crossing_source",
                    "authored axial bounds leave finite cylinder support",
                )
    left,right = trims
    low,high = sorted(axial+sense*t for t in right.heights)
    low,high = max(left.heights[0],low),min(left.heights[1],high)
    if not transverse and high >= low:
        return None
    if high < low:
        # These trim proofs bind exact axial extrema even for rounded radial edges.
        gap = parallel_axial_gap(low,high,exact(pair_tolerance()))
        return _ParallelSeparation(gap,"parallel_cylinder_axial_separation") if for_query else ()
    require_exact_generator_trims(trims)

    along = (distance_squared+r*r-s*s)/(2*distance_squared)
    offset_squared = r*r/distance_squared-along*along
    numerator,denominator = map(isqrt,(offset_squared.numerator,offset_squared.denominator))
    irrational = numerator**2!=offset_squared.numerator or denominator**2!=offset_squared.denominator
    if irrational:
        from .r4_radical_crossing import RadicalGenerator, radical_material_intervals
        tolerance = exact(pair_tolerance())
    else:
        offset = Fraction(numerator,denominator)
    anchor = tuple(o+along*u for o,u in zip(origin,radial,strict=True))
    normal = exact_cross(axis,radial)
    records = []
    for sign in (-1,1):
        check()
        if irrational:
            line = RadicalGenerator(anchor,axis,tuple(sign*v for v in normal),offset_squared)
            clips = tuple(radical_material_intervals(line,trim,tolerance,check) for trim in trims)
        else:
            line = ExactLine(tuple(o+sign*offset*v for o,v in zip(anchor,normal,strict=True)),axis)
            clips = tuple(_cylinder_generator_intervals(trim,line) for trim in trims)
        intervals,isolated = _intersect_generator(*clips)
        if intervals or isolated:
            records.append((trims,line,intervals,isolated))
    if records and irrational and not for_query:
        raise TrimMembershipRefusal(faces[0],"parallel_crossing_source","transverse generator lacks exact rational stations")
    return tuple(records)


def plan_parallel_crossing(model, faces, tolerance, check):
    if not trim_membership_enabled():
        raise GeometryError("parallel crossing requires active R4 trim membership")
    from .r4_cylinder_tangent_point import _cylinder_generator_intervals, _record_point
    from .r4_tangent_embedded import ParallelCrossingContact, plan_embedded_tangent

    records = _source_intervals(model,faces,check,pair_tolerance=lambda: tolerance)
    if not records:
        return records
    parts,dividers,extension_stations = [],[],[]
    for overlap in records:
        trims,line,_,_ = overlap
        part = plan_embedded_tangent(model,faces,overlap,tolerance,check,reuse_declared=True)
        parts.append(part)
        for face,trim in zip(faces,trims,strict=True):
            sections = tuple(span for span in part.spans if face in span.interior)
            if not sections:
                continue
            intervals_on_face = tuple((low,high) for low,high in _cylinder_generator_intervals(trim,line) if low<high)
            if not intervals_on_face:
                raise TrimMembershipRefusal(face,"parallel_crossing_source","divider lacks an occupied material interval")
            stations = {point for span in sections for point in span.points}
            stations.update(exact_vector(station.position) for station,_ in part.isolated)
            ends = {line.at(value) for interval in intervals_on_face for value in interval}
            for point in sorted(ends):
                if point not in stations:
                    station = _record_point(model,(face,),(trim,),point,tolerance,check)
                    if station is None:
                        raise TrimMembershipRefusal(face,"parallel_crossing_source","divider complement lacks an exact cap port")
                    extension_stations.append(station)
                stations.add(point)
            def parameter(point):
                return exact_dot(tuple(p-o for p,o in zip(point,line.anchor,strict=True)),line.direction)

            points = tuple(sorted(stations,key=parameter))
            pieces = tuple((a,b) for a,b in zip(points,points[1:])
                           if any(low<=(parameter(a)+parameter(b))/2<=high for low,high in intervals_on_face))
            if any(exact_squared_distance(a,b)<=exact(tolerance)**2 for a,b in pieces):
                raise TrimMembershipRefusal(face,"parallel_crossing_source","divider piece reaches the pair tolerance")
            dividers.append((face,pieces))

    stations = tuple(station for part in parts for station in part.stations)+tuple(extension_stations)
    source_edges = {edge for part in parts for edge in part.source_edges}
    source_edges.update(port.edge for station in extension_stations for port in station.ports if port is not None)
    source_vertices = {vertex for station in stations for vertex in station.vertices if vertex is not None}
    source_vertices.update(vertex for edge in source_edges for vertex in (model.edges[edge].start,model.edges[edge].end))
    isolated = tuple(point for part in parts for point in part.isolated)
    return ParallelCrossingContact(faces,tuple(span for part in parts for span in part.spans),stations,isolated,
        tuple(edge for part in parts for edge in part.retained_edges),tuple(sorted(source_vertices)),
        tuple(sorted(source_edges)),tolerance,tuple(dividers))


def query_parallel_crossing(model, first, second, policy, *, axial_ends_only=False):
    if not axial_ends_only and not trim_membership_enabled():
        raise GeometryError("parallel crossing requires active R4 trim membership")
    from .arrangement_geometry import LinePath
    from .attachment_stations import certified_angular_attachment_station
    from .batch_intersections import _face_arrangement_tolerance
    from .curved_intersections import _certificate, _result
    from .material_arrangement import MaterialDomain
    from .nurbs import _float_down
    from .predicates import IntersectionComponent, IntersectionDimension, IntersectionKind, IntersectionQuality
    from .r4_cylinder_tangent_point import _record_point
    from .r4_radical_crossing import QUERY_ALGORITHM, RadicalGenerator, radical_report
    from .r4_tangent_embedded import describe_tangent

    faces = tuple(sorted((first.id,second.id)))
    tolerance = model.tolerance.length
    pair_tolerance = None
    examined = 0
    algorithm = "r4_certified_parallel_crossing"

    def check():
        nonlocal examined
        examined += 1
        if examined>policy.max_boxes_per_pair:
            raise GeometryError("parallel crossing exceeds its predicate budget")

    def read_tolerance():
        nonlocal pair_tolerance,tolerance
        if pair_tolerance is None:
            pair_tolerance = max(_face_arrangement_tolerance(model,MaterialDomain.from_model(model,face)) for face in faces)
        tolerance = pair_tolerance
        return tolerance

    components = []
    try:
        records = _source_intervals(
            model, faces, check, pair_tolerance=read_tolerance, for_query=True,
            axial_ends_only=axial_ends_only,
        )
        if records is None:
            return None
        if isinstance(records,_ParallelSeparation):
            return _result(first,second,IntersectionKind.DISJOINT,tolerance=tolerance,algorithm=algorithm,
                           diagnostics=(records.diagnostic,),boxes=examined,
                           separation=_float_down(records.lower_bound))
        if records:
            read_tolerance()
        for overlap in records:
            trims,line,intervals,isolated = overlap
            radical = type(line) is RadicalGenerator
            if radical:
                algorithm = QUERY_ALGORITHM
            else:
                _,inside = describe_tangent(model,faces,overlap,check)
            for bounds in (*intervals,*((value,) for value in isolated)):
                if len(components)>=policy.max_components:
                    raise GeometryError("parallel crossing exceeds its component budget")
                if radical:
                    points,charts,residual,enclosure = radical_report(model,line,trims,bounds,tolerance,check)
                    quality = IntersectionQuality.VERIFIED_APPROXIMATE
                else:
                    points,charts = [],{face:[] for face in faces}
                    residual,enclosure = 0.,0.
                    quality = IntersectionQuality.EXACT
                    for parameter in bounds:
                        point = line.at(parameter)
                        owners = tuple(face for face in faces if inside(face,point))
                        port = _record_point(model,faces,trims,point,tolerance,check,interiors=owners,editable=False)
                        if port is None:
                            raise TrimMembershipRefusal(faces[0],"parallel_crossing_source","generator endpoint has no exact source port")
                        for face in faces:
                            check()
                            uv,error = certified_angular_attachment_station(model,face,port.position,tolerance)
                            charts[face].append(uv)
                            residual = max(residual,error)
                        points.append(port.position)
                if len(points)==2:
                    parameters = dict(first_parameter_path=tuple(charts[first.id]),
                                      second_parameter_path=tuple(charts[second.id]),
                                      analytic_curve=None if radical else LinePath(*points))
                else:
                    parameters = dict(first_parameter=charts[first.id][0],second_parameter=charts[second.id][0])
                components.append(IntersectionComponent(tuple(points),quality,max_residual=residual,
                    certificate=_certificate(algorithm,tolerance,residual=residual,enclosure=enclosure,boxes=examined),
                    first_subparent=first,second_subparent=second,**parameters))
    except (GeometryError,ValueError,OverflowError) as error:
        return _result(first,second,IntersectionKind.UNCLASSIFIED,tolerance=tolerance,algorithm=algorithm,
                       diagnostics=(str(error),),boxes=examined)
    if not components:
        return _result(first,second,IntersectionKind.DISJOINT,tolerance=tolerance,algorithm=algorithm,boxes=examined)
    curve = any(len(component.witnesses)>1 for component in components)
    return _result(first,second,IntersectionKind.CROSS if curve else IntersectionKind.TOUCH_POINT,components,
                   tolerance=tolerance,algorithm=algorithm,boxes=examined,
                   dimension=IntersectionDimension.CURVE if curve else IntersectionDimension.POINT)


def _fragment_divider(model, face, pieces, tolerance, check):
    from .attachment_remapping import capture_face_attachments, remap_face_attachments
    from .entities import EntityRef, OrientedEdge
    from .operations import _split_loop
    from .r4_face_divider import certified_divider

    trim = certificate_for(model,face.id,material_holes=True)
    contiguous = all(end==start for (_,end,_),(start,_,_) in zip(pieces,pieces[1:]))
    if contiguous and type(trim) is CylinderTrim:
        chains = _split_loop(face,pieces[0][0],pieces[-1][1],model)
        curve,*holes = certified_divider(model,face,pieces[0][0],pieces[-1][1],chains,tolerance)
        if curve is not None:
            raise GeometryError("parallel cylinder divider is not a ruling")
        forward = tuple(OrientedEdge(edge,model.edges[edge].start==start) for start,_,edge in pieces)
        reverse = tuple(OrientedEdge(use.edge,not use.forward) for use in reversed(forward))
        cells = tuple((tuple(boundary)+divider,child_holes)
                      for boundary,divider,child_holes in zip(chains,(reverse,forward),holes,strict=True))
    else:
        from .r4_orthogonal_cuts import partition_generator
        cells = partition_generator(model,face,trim,pieces,check)
    occurrences = {}
    for use_id in model._face_structural_uses.get(face.id,()):
        use = model.face_uses[use_id]
        for coedge_id in use.coedge_ids:
            coedge = model.coedges[coedge_id]
            occurrences[use.sheet_id,coedge.edge_id] = coedge
    snapshots = capture_face_attachments(model,face.id,check)
    model._delete_entity("face",face.id)
    children = []
    for outer,child_holes in cells:
        check()
        child = model.add_face_from_loop(outer,surface=face.surface)
        model._put_entity("face",replace(model.faces[child],holes=child_holes,
                          metadata=face.metadata,parameterization=face.parameterization))
        bound = certificate_for(model,child,material_holes=True)
        if type(bound) not in (CylinderTrim,OrthogonalCylinderTrim):
            raise GeometryError("parallel cylinder child lacks its authored trim proof")
        children.append(child)
    remap_face_attachments(model,face,children,snapshots,check)
    model.record_replacement(face.ref,tuple(EntityRef("face",child) for child in children))
    for child in children:
        for use_id in model._face_structural_uses.get(child,()):
            use = model.face_uses[use_id]
            for coedge_id in use.coedge_ids:
                check()
                coedge = model.coedges[coedge_id]
                source = occurrences.get((use.sheet_id,coedge.edge_id))
                if source is not None and source.id!=coedge.id:
                    model._put_structural("coedge",replace(coedge,metadata=source.metadata))
                    model._record_structural_replacement(("coedge",source.id),(("coedge",coedge.id),))


def apply_parallel_dividers(model, contact, station_ids, physical, shared, check):
    """Split each transverse owner with one ordered chain of joint and seam pieces."""
    if not trim_membership_enabled():
        raise GeometryError("parallel crossing application requires active R4 trim membership")
    from .entities import EntityRef
    from .joint_edges import query_joint_edge
    from .line_ranges import LineRange

    for owner,spans in contact.dividers:
        check()
        limit_vertices = {station_ids[spans[0][0]],station_ids[spans[-1][1]]}
        candidates = []
        for ref in model.resolve_ref(EntityRef("face",owner)):
            face = model.faces[ref.id]
            boundary = {model.oriented_start_vertex(use) for use in face.loop}
            if limit_vertices <= boundary:
                candidates.append(face)
        if len(candidates)!=1:
            raise GeometryError("parallel cylinder divider lost its unique source child")
        pieces = []
        for start,end in spans:
            check()
            a,b = station_ids[start],station_ids[end]
            edge = physical.get(frozenset((a,b)))
            if edge is None:
                edge = model.add_curve(a,b,LineRange(start,end))
                model.tag(EntityRef("edge",edge),"intersection_decomposition_seam")
            pieces.append((a,b,edge))
        _fragment_divider(model,candidates[0],tuple(pieces),contact.world_tolerance,check)

    descendants = {owner:{ref.id for ref in model.resolve_ref(EntityRef("face",owner))} for owner in contact.face_ids}
    for span,edge,retained in zip(contact.spans,shared,contact.retained_edges,strict=True):
        check()
        incidence = set(model.faces_using_edge(edge))
        existing_joint = not span.interior and retained==edge and query_joint_edge(model,edge).declared
        if (not existing_joint and not incidence <= set.union(*descendants.values()) or
            any(len(incidence & children)!=(2 if owner in span.interior else 1)
                for owner,children in descendants.items())):
            raise GeometryError("parallel cylinder joint lost its boundary incidence")


def bind_parallel_points(model, contact, station_ids, check):
    """Resolve exact point incidence on the live transverse child topology."""
    from .entities import EntityRef
    from .r4_tangent_embedded import _inside_cylinder

    points = []
    for station,interior in contact.isolated:
        check()
        point = exact_vector(station.position)
        vertex = station_ids[point]
        if exact_vector(model.vertex_position(vertex))!=point:
            raise GeometryError("parallel cylinder point lost its exact vertex station")
        boundary = {face for edge in model.edges_using_vertex(vertex) for face in model.faces_using_edge(edge)}
        additional = set()
        for owner in station.face_ids:
            descendants = {ref.id for ref in model.resolve_ref(EntityRef("face",owner))}
            if descendants & boundary:
                continue
            matches = []
            if owner in interior:
                for face in sorted(descendants):
                    check()
                    trim = certificate_for(model,face,material_holes=True)
                    if type(trim) in (CylinderTrim,OrthogonalCylinderTrim) and _inside_cylinder(trim,point):
                        matches.append(face)
            if len(matches)!=1:
                raise GeometryError("parallel cylinder point lost its unique live source incidence")
            additional.add(matches[0])
        points.append((station,vertex,tuple(sorted(additional))))
    return tuple(points)
