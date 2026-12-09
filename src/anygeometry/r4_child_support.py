"""Exact chart ownership for full-width transverse strips on authored cylinders."""
from dataclasses import dataclass
from fractions import Fraction as F

from .errors import GeometryError
from .exact_predicates import Canonical,L_MAX,_BudgetExhausted
from .r4_cylinder_ordering import (_add,_chart_center,_scale,_sub,
                                   _trace_pieces,_world_for_local,bind_ordering,strip_corners)
from .r4_periodic_chart import full_turn_sector,ray_angles,require_extent
from .r4_trim_membership import OrthogonalCylinderTrim,TrimMembershipRefusal,certificate_for,trim_membership_enabled
from .surfaces import Cylinder


@dataclass(frozen=True,slots=True)
class StripSource:
    ordering: object
    corners: dict
    levels: tuple
    cap_curves: dict
    angular_bounds: object
    path_endpoints: tuple=()
    hole_ranges: tuple=()


@dataclass(frozen=True,slots=True)
class NotchedSource:
    path_endpoints: tuple


@dataclass(frozen=True,slots=True)
class ExactSection:
    key: tuple
    curve: object
    splits: tuple
    vertices: tuple=()
    authored_via: tuple | None = None


@dataclass(frozen=True,slots=True)
class ObliqueSource(NotchedSource):
    section: ExactSection


def section_key(event):
    return event.face_id,event.plane_face_id,frozenset(end.station_key for end in event.endpoints)


def whole_cap_path(path,curve):
    return (not path.owners and not path.member_ids and not path.decomposition and path.event is None
            and path.curve in (curve,curve.subcurve(1,0)))


def require_whole_cap_occurrences(arrangements,caps,check):
    for arrangement in arrangements:
        for path in arrangement.paths:
            curve = caps.get(path.source_edge)
            if curve is not None:
                check()
                if not whole_cap_path(path,curve):
                    raise TrimMembershipRefusal(arrangement.face_id,"child_support",
                                                "an authored strip cap has a competing boundary split")


def intact_strip_caps(model,arrangements,check):
    """Identify whole authored cap occurrences in source-certified strip plans."""
    if not trim_membership_enabled():
        raise GeometryError("intact strip caps require active R4 trim membership")
    from .exact_curves import EllipticArc
    from .nurbs import NurbsCurve
    from .r4_generated_event import CapTraceEvent
    from .r4_trim_membership import CylinderTrim
    from .rational_conic_span import RationalConicSpan

    caps = {}
    for arrangement in arrangements:
        fid = arrangement.face_id
        face = model.faces[fid]
        if type(face.surface) is not Cylinder or not any(type(path.event) is CapTraceEvent
                                                         for path in arrangement.paths):
            continue
        original = {use.edge:model.edges[use.edge].curve for use in face.loop
                    if type(model.edges[use.edge].curve) in (EllipticArc,NurbsCurve,RationalConicSpan)}
        if not original:
            continue
        check()
        trim = certificate_for(model,fid,material_holes=True)
        if type(trim) is not CylinderTrim:
            continue
        if any(set(path.event.rays)!=set(trim.sides) for path in arrangement.paths if type(path.event) is CapTraceEvent):
            continue
        caps.update(original)
    require_whole_cap_occurrences(arrangements,caps,check)
    return caps


@dataclass(frozen=True,slots=True)
class AngularBounds:
    stored_parameters: tuple
    parameter_boxes: tuple
    maximum_snap: F


def _angular_move(ordering,tolerance,check):
    """Enclose each authored ray on the parent lift and certify its snap or cut."""
    sides=ordering.trim.sides if ordering.sweep>0 else ordering.trim.sides[::-1]
    periodic=full_turn_sector(ordering.trim)
    if periodic:
        require_extent(ordering.trim,tolerance)
        start=F(ordering.trim.support.start_angle)
    for level in range(L_MAX+1):
        check()
        engine=Canonical(level)
        try:
            if periodic:
                angles=ray_angles(engine,ordering.trim,sides)
                boxes=tuple(engine.div(engine.sub(angle,start),ordering.sweep) for angle in angles)
                if boxes[0].hi<boxes[1].lo and all(float(u.lo)==float(u.hi) for u in boxes):
                    return AngularBounds(tuple(float(u.lo) for u in boxes),boxes,F(0))
                continue
            sine,cosine=_chart_center(engine,ordering)
            stored,boxes,moves=[],[],[]
            for parent_end,ray in enumerate(sides):
                forward=_add(_scale(cosine,ray.x),_scale(sine,ray.y))
                lateral=_sub(_scale(cosine,ray.y),_scale(sine,ray.x))
                if forward.lo<=0:
                    raise _BudgetExhausted()
                delta=engine.atan2(lateral,forward)
                u=_add(engine.box(F(1,2)),_scale(delta,1/ordering.sweep))
                scale=abs(ordering.sweep)*ordering.trim.radius
                lower=max(F(0),u.lo-parent_end,parent_end-u.hi)*scale
                upper=max(abs(u.lo-parent_end),abs(u.hi-parent_end))*scale
                if upper<=tolerance:
                    stored.append(float(parent_end))
                    moves.append(upper)
                elif lower>tolerance and 0<u.lo<=u.hi<1 and float(u.lo)==float(u.hi):
                    stored.append(float(u.lo))
                else:
                    raise _BudgetExhausted()
                boxes.append(u)
            if boxes[0].hi<boxes[1].lo:
                return AngularBounds(tuple(stored),tuple(boxes),max(moves,default=F(0)))
        except _BudgetExhausted:
            continue
    ordering.refuse("child_support","authored angular cut or physical endpoint snap cannot be certified")


def prepare_strips(model,plan,check):
    """Rebuild native strip keys against untouched, authenticated source operands."""
    from .definition_binding import definition_checksum
    from .curves import Arc
    from .exact_curves import EllipticArc
    from .material_arrangement import ArrangementPath,MaterialDomain
    from .nurbs import NurbsCurve
    from .r4_generated_event import CapTraceEvent, validate_event
    from .r4_trim_membership import oblique_trim_bound
    from .rational_conic_span import RationalConicSpan
    by_face={}
    for contact in plan.interior_contacts:
        if contact.cylinder_boundary:
            sources=by_face.setdefault(contact.event.face_id,{})
            if contact.event.plane_face_id in sources:
                raise TrimMembershipRefusal(contact.event.face_id,"child_support","duplicate source cap")
            sources[contact.event.plane_face_id]=contact.event
    cylinder_events = {}
    for arrangement in plan.arrangements:
        if type(model.faces[arrangement.face_id].surface) is Cylinder:
            for path in arrangement.paths:
                if type(path.event) is CapTraceEvent:
                    event=path.event
                    cylinder_events[section_key(event)]=event
    results={}
    for arrangement in plan.arrangements:
        traces=[p for p in arrangement.paths if type(p.event) is CapTraceEvent]
        bound=by_face.get(arrangement.face_id,{})
        if not bound and not traces:
            continue
        fid=arrangement.face_id
        def refuse(reason):
            raise TrimMembershipRefusal(fid,"child_support",reason)
        if type(model.faces[fid].surface) is not Cylinder:
            if bound or any(p.event.plane_face_id!=fid for p in traces):
                refuse("cap event has a different plane owner")
            for path in traces:
                event=path.event
                peer=cylinder_events.get(section_key(event))
                if (peer is None or event.source!=peer.source
                        or event.endpoints not in (peer.endpoints,peer.endpoints[::-1])):
                    refuse("plane cap path lacks its planned cylinder occurrence")
                if definition_checksum(path.curve)!=event.curve_digest:
                    refuse("plane cap path differs from its certified curve")
                trim=certificate_for(model,event.face_id,material_holes=True)
                validate_event(event,trim,event.curve,arrangement.world_tolerance,check)
            continue
        if any(p.event.face_id!=fid for p in traces):
            refuse("cap event has a different cylinder owner")
        trim=certificate_for(model,fid,material_holes=True)
        if trim is None:
            refuse("missing authored cylinder trim")
        if oblique_trim_bound(trim):
            if bound:
                refuse("oblique cylinder requires complete plane and cylinder boundary occurrences")
            results[fid]=_prepare_oblique(model,arrangement,traces,check)
            continue
        if isinstance(trim,OrthogonalCylinderTrim) or (trim.holes and any(set(p.event.rays)!=set(trim.sides) for p in traces)):
            if bound:
                refuse("notched cylinder requires complete plane and cylinder boundary occurrences")
            results[fid]=_prepare_notch(model,arrangement,traces,check)
            continue
        tagged={p.event.plane_face_id:p.event for p in traces}
        if len(tagged)!=len(traces):
            refuse("duplicate cylinder cap occurrence")
        if bound and tagged!=bound:
            refuse("arrangement cap tags differ from the authenticated source contacts")
        if not bound:
            # A standalone cap also has to bind its plane operand to the original
            # model, before its source geometry is validated by _trace_pieces.
            for p in traces:
                if (p.event.plane_face_id not in model.faces or
                        definition_checksum(MaterialDomain.from_model(model,p.event.plane_face_id).support)
                        !=definition_checksum(p.event.source.plane)):
                    refuse("cap event has a different plane source")
        if trim.support.height<=0:
            refuse("strip rebasing requires a positive axial chart height")
        ordering=bind_ordering(model,fid,trim)
        # Native occurrence IDs, stored primitive definitions and authored via
        # vertices are the source here. Re-freezing a native arc would make
        # an independently rounded set of coefficients without new evidence.
        boundaries=tuple(ArrangementPath(model.edges[use.edge].curve,source_edge=use.edge)
                         for use in model.faces[fid].loop)
        pieces,levels=_trace_pieces(ordering,boundaries,traces,F(arrangement.world_tolerance),check)
        strip_path_count=len(pieces)
        if trim.holes:
            domain=MaterialDomain.from_model(model,fid)
            pieces=tuple(pieces)+tuple((path,native)
                for loop,sources in zip(domain.boundaries[1:],ordering.hole_native,strict=True)
                for path,native in zip(loop,sources,strict=True))
        if len(pieces)!=len(arrangement.paths):
            refuse("strip contains additional split or decomposition paths")
        corners={}
        cap_curves={}
        path_endpoints=[]
        for index,((expected,native),actual) in enumerate(zip(pieces,arrangement.paths,strict=True)):
            check()
            # The path occurrence and its native keys determine correspondence.
            # A frozen evaluation is a coordinate witness. Its repeated
            # reconstruction is not an identity test and can round differently.
            expected_type=EllipticArc if type(expected.curve) is Arc else type(expected.curve)
            if expected.source_edge!=actual.source_edge or type(actual.curve) is not expected_type:
                refuse("strip path differs from its source occurrence")
            if index>=strip_path_count and (actual.event is not None or actual.owners or actual.member_ids
                                             or actual.decomposition
                                             or definition_checksum(actual.curve)!=definition_checksum(expected.curve)):
                refuse("strip hole path differs from its untouched source occurrence")
            if expected.source_edge is None and (actual.event is None or actual.curve!=actual.event.curve):
                refuse("generated cap has no bound event curve")
            from .arrangement_geometry import LinePath
            if type(actual.curve) is LinePath:
                for output,point in zip((actual.curve.start,actual.curve.end),native.endpoints,strict=True):
                    world=_world_for_local(ordering,point)
                    residual=sum(abs(F(coord)-value) for coord,value in zip(output,world,strict=True))
                    if residual>F(arrangement.world_tolerance):
                        refuse("rounded ruling path escapes its source endpoint enclosure")
            (x0,y0,z0),(x1,y1,z1)=native.endpoints
            if z0==z1 and index<strip_path_count:
                cap_key = z0,frozenset(ray for ray,_ in native.keys())
                if cap_key in cap_curves:
                    refuse("duplicate cap piece on the same certified rays and level")
                via=None
                if expected.source_edge is not None:
                    native_curve=model.edges[expected.source_edge].curve
                    if type(native_curve) is Arc:
                        v=native_curve.via_vertex
                        via=(v,tuple(map(F,model.vertex_position(v))))
                    elif type(native_curve) in (EllipticArc,NurbsCurve,RationalConicSpan):
                        if not whole_cap_path(actual,native_curve):
                            refuse("original strip cap is not its whole authored curve")
                    else:
                        refuse("original strip cap lacks an authenticated carrier")
                cap_curves[cap_key]=(expected.source_edge,expected.curve,via)
            path_endpoints.append(tuple(_world_for_local(ordering,p) for p in native.endpoints))
            for point,key in zip(native.endpoints,native.keys(),strict=True):
                world=_world_for_local(ordering,point)
                if corners.setdefault(world,key)!=key:
                    refuse("multiple source stations share a world point")
        hole_ranges=tuple((tuple(sorted(use.edge for use in loop)),hole.heights)
                          for loop,hole in zip(model.faces[fid].holes,trim.holes,strict=True))
        results[fid]=StripSource(ordering,corners,levels,cap_curves,
                  _angular_move(ordering,F(arrangement.world_tolerance),check),tuple(path_endpoints),hole_ranges)
    return results


def retained_strip_caps(strips,arrangements,check):
    if not trim_membership_enabled():
        return {}
    caps = {edge:curve for strip in strips.values() if isinstance(strip,StripSource)
            for edge,curve,via in strip.cap_curves.values() if edge is not None and via is None}
    require_whole_cap_occurrences(arrangements,caps,check)
    return caps


def retained_strip_rulings(model, arrangements, strips):
    if not trim_membership_enabled():
        return {}
    from .line_ranges import LineRange

    return {path.source_edge:model.edges[path.source_edge].curve
            for arrangement in arrangements if isinstance(strips.get(arrangement.face_id),StripSource)
            for path in arrangement.paths if path.source_edge is not None
            and type(model.edges[path.source_edge].curve) is LineRange}


def retained_ruling_edge(model, original, descendants, endpoints):
    if not trim_membership_enabled():
        raise GeometryError("retained ruling edge selection requires active R4 trim membership")
    from .entities import OrientedEdge
    from .line_ranges import LineRange

    candidates = []
    for edge_id in descendants:
        edge = model.edges[edge_id]
        curve = edge.curve
        if type(curve) is not LineRange or (curve.a,curve.b)!=(original.a,original.b):
            continue
        points = tuple(curve.exact_point(t) for t in (0,1))
        if endpoints in (points,points[::-1]):
            candidates.append(OrientedEdge(edge_id,endpoints==points))
    if len(candidates)!=1:
        raise GeometryError("strip ruling needs one exact descendant of its authored line range")
    return candidates[0]


def retained_strip_sections(model,arrangements,strips,caps,check,*,rulings=()):
    """Materialize sections with the exact retained cap and ruling stations."""
    if not trim_membership_enabled():
        raise GeometryError("retained strip sections require active R4 trim membership")
    from .material_arrangement import MaterialDomain
    from .r4_generated_event import CapTraceEvent
    from .r4_interior_batch import _stations
    from .r4_oblique_cuts import exact_section_curve

    sections = {}
    for arrangement in arrangements:
        fid = arrangement.face_id
        strip = strips.get(fid)
        if not isinstance(strip,StripSource):
            continue
        retained_caps = any(edge in caps for edge,_,_ in strip.cap_curves.values())
        if not retained_caps and not any(path.source_edge in rulings for path in arrangement.paths):
            continue
        domain = MaterialDomain.from_model(model,fid)
        for path in arrangement.paths:
            event = path.event
            if type(event) is not CapTraceEvent:
                continue
            check()
            stations = _stations(model,domain,event,check,material_holes=True,include_existing=True)
            if any(station is None or any(F(float(v))!=v for v in station.world) for station in stations):
                strip.ordering.refuse("child_support","retained cap section needs representable authored ruling stations")
            key = section_key(event)
            if key in sections:
                strip.ordering.refuse("child_support","retained cap section has duplicate source occurrences")
            curve = exact_section_curve(strip.ordering.trim,event,event.source_vertices)
            splits,vertices = [],[]
            for station in stations:
                if station.parameter in (0,1):
                    edge = model.edges[station.edge_id]
                    vertex = edge.start if station.parameter==0 else edge.end
                    vertices.append((station.world,vertex))
                else:
                    splits.append((station.edge_id,station.parameter,station.world,station))
            via = None if retained_caps else _exact_arc_via(strip,event.height)
            sections[key] = ExactSection(key,curve,tuple(splits),tuple(vertices),via)
    return sections


def _exact_arc_via(strip, height):
    """Lift a strictly interior exact authored cap point to the section plane."""
    from .r4_trim_membership import _coordinates

    trim = strip.ordering.trim
    first,last = trim.sides
    for _,_,authored in strip.cap_curves.values():
        if authored is None:
            continue
        x,y,_ = _coordinates(authored[1],trim.origin,trim.frame)
        if (x*x+y*y!=trim.radius**2 or first.x*y-first.y*x<=0
                or x*last.y-y*last.x<=0):
            continue
        point = _world_for_local(strip.ordering,(x,y,height))
        if all(F(float(value))==value for value in point):
            return point
    return None


def _prepare_oblique(model, arrangement, traces, check):
    from .batch_intersections import _face_arrangement_tolerance
    from .definition_binding import definition_checksum
    from .material_arrangement import MaterialDomain
    from .r4_generated_event import axis_normal_source, clip_axis_normal_cap_sections
    from .r4_oblique_cuts import arrange_oblique_cut
    from .r4_interior_batch import RulingStation

    fid = arrangement.face_id
    domain = MaterialDomain.from_model(model,fid)
    tolerance = _face_arrangement_tolerance(model,domain)
    if arrangement.world_tolerance!=tolerance or len(traces)!=1:
        raise TrimMembershipRefusal(fid,"child_support","oblique cut differs from its live cylinder tolerance or section count")
    trace, = traces
    event = trace.event
    if event.plane_face_id not in model.faces:
        raise TrimMembershipRefusal(fid,"child_support","oblique cut has no live plane owner")
    plane = MaterialDomain.from_model(model,event.plane_face_id)
    source = axis_normal_source(plane.support,domain.support)
    shared = min(tolerance,_face_arrangement_tolerance(model,plane))
    sections = clip_axis_normal_cap_sections(plane,domain,source,shared,check)
    if len(sections)!=1 or event!=sections[0][1]:
        raise TrimMembershipRefusal(fid,"child_support","oblique cut differs from the live source section")
    cut = arrange_oblique_cut(domain,(trace,),(),tolerance,arrangement.native_area_tolerance,check)
    rebuilt = cut.arrangement
    if (definition_checksum(rebuilt.paths)!=definition_checksum(arrangement.paths)
            or rebuilt.cells!=arrangement.cells or rebuilt.orientation!=arrangement.orientation
            or rebuilt.area!=arrangement.area
            or definition_checksum(rebuilt.support)!=definition_checksum(arrangement.support)):
        raise TrimMembershipRefusal(fid,"child_support","oblique arrangement differs from its exact source loop")
    splits = []
    for edge_id,parameter,world in cut.splits:
        record = model.edges[edge_id]
        ruling = None
        if parameter is None:
            a,b = (tuple(map(F,model.vertex_position(v))) for v in (record.start,record.end))
            axis = next(i for i in range(3) if a[i]!=b[i])
            parameter = (world[axis]-a[axis])/(b[axis]-a[axis])
            ruling = RulingStation(edge_id,parameter,world,a,b)
            ruling.descendant_parameter(model,edge_id)
        splits.append((edge_id,parameter,world,ruling))
    section = ExactSection(section_key(event),cut.section,tuple(splits))
    return ObliqueSource(cut.path_endpoints,section)


def _prepare_notch(model, arrangement, traces, check):
    from .batch_intersections import _face_arrangement_tolerance
    from .definition_binding import definition_checksum
    from .material_arrangement import MaterialDomain
    from .r4_generated_event import axis_normal_source, clip_axis_normal_cap_sections
    from .r4_orthogonal_cuts import arrange_cuts

    fid=arrangement.face_id
    domain=MaterialDomain.from_model(model,fid)
    ordering=domain._r4_cylinder_ordering(material_holes=True)
    cylinder_tolerance=_face_arrangement_tolerance(model,domain)
    if arrangement.world_tolerance!=cylinder_tolerance:
        ordering.refuse("child_support","notched arrangement tolerance differs from its live cylinder")
    groups={}
    for path in traces:
        groups.setdefault(path.event.plane_face_id,[]).append(path.event)
    for plane_id,events in groups.items():
        check()
        if plane_id not in model.faces:
            ordering.refuse("child_support","notched cap has no live plane owner")
        plane=MaterialDomain.from_model(model,plane_id)
        source=axis_normal_source(plane.support,domain.support)
        tolerance=min(cylinder_tolerance,_face_arrangement_tolerance(model,plane))
        expected=clip_axis_normal_cap_sections(plane,domain,source,tolerance,check)
        if len(events)!=len(expected) or set(events)!={event for _,event in expected}:
            ordering.refuse("child_support","notched cap differs from the live source section set")
    rebuilt,endpoints=arrange_cuts(domain,ordering,tuple(path for loop in domain.boundaries for path in loop),
                                   traces,arrangement.world_tolerance,arrangement.native_area_tolerance,check)
    if (definition_checksum(rebuilt.paths)!=definition_checksum(arrangement.paths)
            or rebuilt.cells!=arrangement.cells or rebuilt.orientation!=arrangement.orientation
            or rebuilt.area!=arrangement.area
            or definition_checksum(rebuilt.support)!=definition_checksum(arrangement.support)):
        ordering.refuse("child_support","notched arrangement differs from the authenticated source graph")
    if any(F(float(value))!=value for pair in endpoints for point in pair for value in point):
        ordering.refuse("child_support","notched cap requires representable exact port coordinates")
    return NotchedSource(endpoints)


def rebase_strip(model,face,outer,holes,tolerance,source,*,exact_caps=()):
    ordering=source.ordering
    if face.surface!=ordering.trim.support:
        ordering.refuse("child_support","mapped loop has a different original cylinder")
    try:
        keys=[source.corners[tuple(map(F,model.vertex_position(model.oriented_start_vertex(use))))]
              for use in outer]
    except KeyError:
        ordering.refuse("child_support","materialized vertex has no exact source corner")
    corners = strip_corners(ordering,keys)
    heights = sorted({keys[i][1] for i in corners})
    sides=ordering.trim.sides if ordering.sweep>0 else ordering.trim.sides[::-1]
    if tuple(heights) not in zip(source.levels,source.levels[1:]):
        ordering.refuse("child_support","mapped strip does not close on consecutive source levels")
    lo,hi=heights
    expected_holes=sorted(edges for edges,(bottom,top) in source.hole_ranges if lo<bottom<top<hi)
    actual_holes=sorted(tuple(sorted(use.edge for use in loop)) for loop in holes)
    if actual_holes!=expected_holes:
        ordering.refuse("child_support","mapped strip does not retain the original holes in its axial interval")
    from .curves import Arc,Straight
    from .exact_curves import EllipticArc
    from .line_ranges import LineRange
    from .r4_trim_membership import _check_retained_ruling,_coordinates,_positive_sector
    for use,(ray,z),(next_ray,h) in zip(outer,keys,(*keys[1:],keys[0]),strict=True):
        edge=model.edges[use.edge]
        if z!=h:
            if type(edge.curve) not in (Straight,LineRange):
                ordering.refuse("child_support","mapped ruling is not straight")
            _check_retained_ruling(edge.curve,tuple(model.vertex_position(v) for v in (edge.start,edge.end)),face.id)
            continue
        carrier = source.cap_curves.get((z,frozenset((ray,next_ray))))
        if carrier is None:
            ordering.refuse("child_support","mapped cap piece lacks its exact authored interval")
        source_edge,curve,via=carrier
        if source_edge is not None:
            if via is None:
                if edge.id!=source_edge or edge.curve!=curve:
                    ordering.refuse("child_support","mapped cap did not retain its original edge and carrier")
                continue
            if edge.id==source_edge and type(edge.curve) is Arc:
                v=edge.curve.via_vertex
                if via!=(v,tuple(map(F,model.vertex_position(v)))):
                    ordering.refuse("child_support","stored via differs from the authored cap")
                continue
        if type(edge.curve) is EllipticArc and edge.curve==curve:
            continue
        if source_edge is None and edge.curve in exact_caps:
            continue
        if type(edge.curve) is Arc:
            # A standalone transverse trace may be materialized as a three-
            # point arc. Qualify the stored arc against the source cylinder.
            from .curved_intersections import _exact_circumcircle
            from .r4_trim_membership import _radial_error,_sqrt
            points=[model.vertex_position(v) for v in (edge.start,edge.curve.via_vertex,edge.end)]
            local=[_coordinates(p,ordering.trim.origin,ordering.trim.frame) for p in points]
            circle=_exact_circumcircle(points)
            if (circle is not None and all(p[2]==z for p in local)
                    and _positive_sector(local,face.id)==ordering.trim.sides):
                cx,cy,_=_coordinates(circle[0],ordering.trim.origin,ordering.trim.frame)
                engine=Canonical(0)
                error=_sqrt(engine,cx*cx+cy*cy).hi+_radial_error(engine,circle[2],ordering.trim.radius)
                if error<=F(tolerance):
                    continue
        ordering.refuse("child_support","mapped cap is not the source-qualified angular span")
    parent=face.surface
    height=ordering.height
    tol=F(tolerance)
    native_tolerance=tol/min(ordering.trim.radius*abs(ordering.sweep),height)
    angular=source.angular_bounds
    left,right=angular.parameter_boxes
    if right.lo-left.hi<=native_tolerance or (hi-lo)/height<=native_tolerance:
        ordering.refuse("child_support","strip chart bounds are not separated")
    moves=(abs(lo),abs(hi-height))
    axial_move=max((d for d in moves if d<=tol),default=F(0))
    if angular.maximum_snap+axial_move>tol:
        ordering.refuse("child_support","joint angular and axial corner snap exceeds the length tolerance")
    # Inputs to this arithmetic are determined above. Preserve the existing
    # coordinate evaluation order and check the resulting origin and extent.
    v0=0. if moves[0]<=tol else float(lo/height)
    v1=1. if moves[1]<=tol else float(hi/height)
    origin=parent.origin if v0==0. else parent.origin+v0*parent.height*parent.axis
    extent=(v1-v0)*parent.height
    target_lo=F(0) if moves[0]<=tol else lo
    target_hi=height if moves[1]<=tol else hi
    target_origin=tuple(o+target_lo*a for o,a in zip(map(F,parent.origin),map(F,parent.axis),strict=True))
    error=sum(abs(F(value)-expected) for value,expected in zip(origin,target_origin,strict=True))
    if error+abs(F(extent)-(target_hi-target_lo))>tol:
        ordering.refuse("child_support","stored strip coordinates exceed the output tolerance")
    start=keys.index((sides[0],lo))
    u0,u1=angular.stored_parameters
    start_angle=parent.start_angle if u0==0. else parent.start_angle+u0*parent.sweep_angle
    sweep=(u1-u0)*parent.sweep_angle
    angular_error=F(0)
    for emitted,u in zip((F(start_angle),F(start_angle)+F(sweep)),angular.parameter_boxes,strict=True):
        physical=_scale(u,ordering.sweep)
        relative=emitted-F(parent.start_angle)
        angular_error=max(angular_error,
            max(abs(relative-physical.lo),abs(relative-physical.hi))*ordering.trim.radius)
    if angular_error+axial_move+error+abs(F(extent)-(target_hi-target_lo))>tol:
        ordering.refuse("child_support","stored angular and axial corner displacements exceed tolerance")
    support=Cylinder(origin,parent.axis,parent.radial_direction,parent.radius,extent,start_angle,sweep)
    rotated_corners = tuple(sorted((i-start)%len(outer) for i in corners))
    return outer[start:]+outer[:start],support,None,rotated_corners
