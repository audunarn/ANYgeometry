"""Source replay for a cone boundary graph embedded in a cylindrical face."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from types import SimpleNamespace

from ._r4_curve_face import CurveFaceRootRefusal, CurveSupportRoot
from .curves import Arc, Straight
from .cylinder_angular_lifts import exact_ray
from .definition_binding import definition_checksum
from .errors import GeometryError
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_vector
from .quadric_algebra import QuadricSupport
from .quadric_curves import QuadricIntersectionCurve
from .r4_angular_patch import _certified_axes
from .r4_cone_cell_ordering import _cover, _trace
from .r4_support_events import R4SupportRefusal
from .r4_cone_trim import require_native_extent
from .r4_quadric_station import _coefficients, _regular_root, station_from_definition
from .r4_trim_membership import (ConeTrim, CylinderTrim, TrimMembershipRefusal, _coordinates, _det, _local_point,
                                 _positive_sector, _ray_dot, certificate_for, require_supported_input, trim_membership_enabled)
from .surfaces import Cone, Cylinder


def _cap(model, face, cap, origin, frame):
    edge = model.edges[cap]
    if type(edge.curve) is not Arc:
        raise GeometryError("cone interior proof needs an authored circular cap")
    ids = edge.start,edge.curve.via_vertex,edge.end
    points = tuple(_coordinates(model.vertex_position(i),origin,frame) for i in ids)
    height = points[0][2]
    surface = face.surface
    radius = exact(surface.radius_start)+height*(exact(surface.radius_end)-exact(surface.radius_start))/exact(surface.height)
    if (not 0 <= height/exact(surface.height) <= 1 or radius <= 0 or
            any((z != height or x*x+y*y != radius*radius) for x,y,z in points)):
        raise GeometryError("cone interior proof cap is off its finite circular carrier")
    rays = _positive_sector(points,face.id)
    endpoints = {exact_ray(*point[:2]):(vid,point) for vid,point in zip((ids[0],ids[2]),(points[0],points[2]),strict=True)}
    if set(endpoints) != set(rays):
        raise GeometryError("cone interior proof cap endpoints do not identify its authored sides")
    return height,radius,rays,endpoints


def _child(model, face, edge, cap):
    if type(face.surface) is not Cone or face.holes or len(face.loop) != 4 or face.parameterization is not None:
        raise GeometryError("interior graph requires two regular cone cells")
    graph, = (use for use in face.loop if use.edge == edge.id)
    cap_use, = (use for use in face.loop if use.edge == cap)
    anchors = model.edges[cap_use.edge]
    rulings = tuple(model.edges[use.edge] for use in face.loop if use.edge not in (edge.id,cap))
    if len(rulings) != 2 or any(type(part.curve) is not Straight for part in rulings):
        raise GeometryError("cone cells must use two source ruling pieces")
    stations = {}
    for part in rulings:
        pair = {part.start,part.end}
        port, = pair.intersection((edge.start,edge.end))
        corner, = pair.intersection((anchors.start,anchors.end))
        if port in stations:
            raise GeometryError("cone ruling pieces share one graph endpoint")
        stations[port] = corner
    return graph.forward,stations


def _clearance(curve, source, cone, cylinder, tolerance, low, high, depth, check):
    check()
    engine = Canonical(L_MAX)
    try:
        p,d,_dp,_dd,(a,b,c),_ = _coefficients(engine,source.rows,source.quadric,Box(low,high))
        root,_ = _regular_root(engine,curve,a,b,c)
        point = tuple(engine.add(o,engine.add(x,engine.mul(root,y)))
                      for o,x,y in zip(cone.origin,p,d,strict=True))
        x,y,z = _local_point(cylinder,point)
        require_native_extent(engine,cylinder,(x,y,z),F(0))
        first,last = cylinder.sides
        left = engine.div(engine.sub(engine.mul(first.x,y),engine.mul(first.y,x)),
                          engine.sqrt(first.x*first.x+first.y*first.y))
        right = engine.div(engine.sub(engine.mul(last.y,x),engine.mul(last.x,y)),
                           engine.sqrt(last.x*last.x+last.y*last.y))
        if min(left.lo,right.lo,z.lo-cylinder.heights[0],cylinder.heights[1]-z.hi) > tolerance:
            return True
    except (_BudgetExhausted,GeometryError):
        pass
    if depth >= 7:
        return False
    middle = (low+high)/2
    return (_clearance(curve,source,cone,cylinder,tolerance,low,middle,depth+1,check) and
            _clearance(curve,source,cone,cylinder,tolerance,middle,high,depth+1,check))


def _require_cell_clearance(graph, cone, tolerance, policy, check):
    """Bound both cell measures by rectangles wholly contained in the cells."""
    from .r4_coincident_curve import _native_extent

    _native_extent(cone, tolerance)
    height = abs(exact(cone.support.height))
    axial_span = (cone.heights[1]-cone.heights[0])/height
    first, last = cone.sides
    engine = Canonical(L_MAX)
    angular = engine.div(engine.atan2(_det(first,last),_ray_dot(first,last)),
                         abs(exact(cone.support.sweep_angle)))
    separation = exact(policy.parameter)
    if angular.lo <= separation:
        raise R4SupportRefusal("paired cone cells lack the required angular chart clearance")
    relative = max(exact(policy.relative_area),exact(policy.relative_length)**2)
    area = max(exact(policy.area),exact(policy.length)**2,
               relative*(angular.hi**2+axial_span**2))
    inset = height*max(separation,area/angular.lo)
    low, high = cone.heights
    if not low+inset < high-inset or not _cover((graph,),low+inset,high-inset,F(0),F(1),0,check):
        raise R4SupportRefusal("paired cone cells lack the required axial clearance or chart area")


def _require_cylinder_clearance(graph, cone, cylinder, tolerance, check):
    curve = graph.path.curve
    start, sweep = map(exact,(curve.start_angle,curve.sweep_angle))
    lower, upper = graph.phases
    if not _clearance(curve,graph,cone,cylinder,tolerance,min(lower.lo,start,start+sweep),
                      max(upper.hi,start,start+sweep),0,check):
        raise R4SupportRefusal("cone graph lacks strict cylinder interior clearance")


@dataclass(frozen=True, slots=True)
class ConeInteriorContact:
    cone: int
    cylinder: int
    curve: QuadricIntersectionCurve
    tolerance: F


def extract_cone_interior_contacts(model, domains, traces, points, check):
    """Retain the cone cut while certifying why it leaves the cylinder undivided."""
    if not trim_membership_enabled():
        raise GeometryError("cone interior extraction requires active R4 trim membership")
    from .batch_intersections import _face_arrangement_tolerance

    contacts = []
    for cone_id, domain in domains.items():
        paths = traces[cone_id]
        if type(domain.support) is not Cone or len(paths) != 1 or points[cone_id]:
            continue
        path, = paths
        if (type(path.curve) is not QuadricIntersectionCurve or len(path.owners) != 2
                or cone_id not in path.owners):
            continue
        cylinder_id, = (owner for owner in path.owners if owner != cone_id)
        cylinder_domain = domains[cylinder_id]
        if (type(cylinder_domain.support) is not Cylinder or points[cylinder_id]
                or len(traces[cylinder_id]) != 1 or traces[cylinder_id][0] is not path
                or path.curve.second != QuadricSupport.from_surface(cylinder_domain.support)):
            continue
        cone, cylinder = domain._r4_trim_certificate(), cylinder_domain._r4_trim_certificate()
        if type(cone) is not ConeTrim or type(cylinder) is not CylinderTrim or cylinder.holes:
            continue
        ordering = domain._r4_binding[2]
        if ordering is None:
            raise R4SupportRefusal("paired cone graph lacks its original ruling order")
        rulings = tuple(next(edge for edge in ordering.native
                             if edge.endpoints[0][2] != edge.endpoints[1][2]
                             and edge.keys()[0][0] == ray) for ray in cone.sides)
        tolerance = exact(min(_face_arrangement_tolerance(model, owner)
                              for owner in (domain,cylinder_domain)))
        residual = min(tolerance,exact(model.tolerance.effective_surface_residual()))
        try:
            graph = _trace(domain,cone,path,rulings,residual,check)
            _require_cell_clearance(graph,cone,tolerance,model.tolerance,check)
            _require_cylinder_clearance(graph,cone,cylinder,tolerance,check)
        except (_BudgetExhausted, CurveFaceRootRefusal, R4SupportRefusal, TrimMembershipRefusal):
            # The original traces still belong to both arrangements.
            continue
        traces[cylinder_id].clear()
        contacts.append(ConeInteriorContact(cone_id,cylinder_id,path.curve,tolerance))
    return tuple(contacts)


def apply_cone_interior_contact(model, contact, children, check):
    """Bind the single common boundary edge to the surviving cylinder."""
    cone_faces = tuple(sorted(children))
    if len(cone_faces) != 2:
        raise R4SupportRefusal("a paired cone graph must produce two cells")
    lower, upper = (model.faces[face] for face in cone_faces)
    shared = {use.edge for use in lower.loop} & {use.edge for use in upper.loop}
    if len(shared) != 1:
        raise R4SupportRefusal("paired cone cells must share exactly one graph edge")
    edge_id, = shared
    curve = model.edges[edge_id].curve
    if curve not in (contact.curve,contact.curve.subcurve(1.,0.)):
        raise R4SupportRefusal("paired cone cells lost the planned graph definition")
    cap_edges = []
    for face in (lower,upper):
        caps = tuple(use.edge for use in face.loop if type(model.edges[use.edge].curve) is Arc)
        if len(caps) != 1:
            raise R4SupportRefusal("paired cone cell must retain one source cap")
        cap_edges.extend(caps)
    proof = cone_interior_provenance(model,edge_id,contact.cylinder,cone_faces,
                                     tuple(cap_edges),contact.tolerance,check)
    model.add_interior_edge(edge_id,(contact.cylinder,),proof)
    return edge_id


@dataclass(frozen=True, slots=True)
class _ConeGraphSource:
    cone: ConeTrim
    cylinder: CylinderTrim
    graph: object
    low_face: int
    keys: tuple


def _rebind_saved_graph(model, edge, record, *, tolerance=None, check=lambda:None):
    if (edge.id != record.edge_id or edge.start == edge.end or
            any(edge.id not in model.interior_edges_for_face(owner) for owner in record.face_ids)):
        raise GeometryError("cone graph incidence or endpoint IDs changed")
    points = tuple(exact_vector(model.vertex_position(v)) for v in (edge.start,edge.end))
    rebound, source = _bind_cone_graph(model,edge,record.face_ids,points,record.provenance,
                                       tolerance=tolerance,check=check)
    if rebound != record:
        raise GeometryError("cone graph boundary or source ownership changed")
    return source


def replay_cone_graph_child(model, face):
    """Reconstruct a child boundary from the verified root and cap identities."""
    from .interior_edges import ConeGraphProvenance

    for use in face.loop:
        record = model.interior_edges.get(use.edge)
        if record is None or type(record.provenance) is not ConeGraphProvenance:
            continue
        if face.id not in record.provenance.cone_faces:
            raise GeometryError("cone graph boundary refers to a different pair of source cells")
        return _rebind_saved_graph(model,model.edges[use.edge],record)
    return None


def saved_graph_interval(model, edge, face_id, tolerance, check):
    """Return the complete directed edge interval for a verified live owner."""
    if not trim_membership_enabled():
        raise GeometryError("cone graph interval queries require active R4 trim membership")
    from .interior_edges import ConeGraphProvenance

    record = model.interior_edges.get(edge.id)
    if record is None or type(record.provenance) is not ConeGraphProvenance:
        return None
    if face_id not in (*record.face_ids,*record.provenance.cone_faces):
        return None
    source = _rebind_saved_graph(model,edge,record,tolerance=tolerance,check=check)
    trim = (source.cylinder if face_id in record.face_ids else
            replace(source.cone,face_id=face_id,support=model.faces[face_id].surface))
    ports = source.graph.ports if edge.curve.sweep_angle>0 else source.graph.ports[::-1]
    interval = []
    for t,(port,vertex) in enumerate(zip(ports,record.vertex_points,strict=True)):
        check()
        station,_ = station_from_definition(Canonical(L_MAX),edge.curve,t)
        evaluation = exact_vector(edge.curve.evaluate(float(t)))
        # The authored root, defined station and stored witnesses have one
        # bounded occurrence. Retain their uncertainty in the public result.
        world = tuple(Box(min(a.lo,b.lo,p,q),max(a.hi,b.hi,p,q)) for a,b,p,q in
                      zip(port.bounds(L_MAX),station,vertex,evaluation,strict=True))
        interval.append(CurveSupportRoot(Box(F(t),F(t)),world,False))
    return trim,(tuple(interval),)


def validate_cone_graph_child(model, face):
    """Rebind the durable partition when validating an irregular cone child."""
    try:
        source = replay_cone_graph_child(model,face)
    except GeometryError as error:
        return [str(error)]
    return [] if source is not None else None


def _replay(model, edge, owner, cone_faces, cap_edges, tolerance, check):
    if (type(tolerance) is not F or tolerance <= 0 or type(cone_faces) is not tuple
            or len(cone_faces) != 2 or any(type(i) is not int or i < 1 for i in cone_faces)
            or cone_faces[0] >= cone_faces[1] or owner in cone_faces
            or type(cap_edges) is not tuple or len(cap_edges) != 2
            or any(type(i) is not int or i < 1 for i in cap_edges) or cap_edges[0] == cap_edges[1]):
        raise GeometryError("cone interior tolerance or owner IDs are invalid")
    if tuple(sorted(model.faces_using_edge(edge.id))) != cone_faces:
        raise GeometryError("cone interior graph lacks its two distinct boundary cells")
    children = tuple(model.faces[i] for i in cone_faces)
    face = model.faces[owner]
    cylinder = certificate_for(model,owner)
    if type(face.surface) is not Cylinder or type(cylinder) is not CylinderTrim or cylinder.holes:
        raise GeometryError("cone interior graph requires an authored cylinder owner")
    extent = 4*exact(face.surface.radius)+abs(exact(face.surface.height))
    limit = max(exact(model.tolerance.length),exact(model.tolerance.relative_length)*extent)
    if (tolerance > limit or type(edge.curve) is not QuadricIntersectionCurve
            or edge.curve.second != QuadricSupport.from_surface(face.surface)):
        raise GeometryError("cone interior graph differs from its cylinder or tolerance source")
    if any(v in (model.edges[u.edge].start,model.edges[u.edge].end)
           for v in (edge.start,edge.end) for u in face.loop):
        raise GeometryError("cone interior graph endpoint is incident on the cylinder boundary")

    first,second = children
    if (type(first.surface) is not Cone or type(second.surface) is not Cone
            or definition_checksum(first.surface) != definition_checksum(second.surface)):
        raise GeometryError("cone graph cells have different source supports")
    for child in cone_faces:
        require_supported_input(model,child)
    frame = _certified_axes(first.surface,(first.id,second.id))
    origin = exact_vector(first.surface.origin)
    former = tuple(_cap(model,child,cap,origin,frame) for child,cap in zip(children,cap_edges,strict=True))
    order = sorted(range(2),key=lambda i:former[i][0])
    lo,hi = (former[i] for i in order)
    if lo[0] >= hi[0] or lo[2] != hi[2]:
        raise GeometryError("cone cells lack common finite original ruling rays")
    cone = ConeTrim(first.id,first.surface,origin,frame,lo[2],(lo[0],hi[0]),
                    ((lo[0],lo[1]),(hi[0],hi[1])),
                    tuple((lo[3][ray][1],hi[3][ray][1]) for ray in lo[2]))
    from .material_arrangement import ArrangementPath
    path = ArrangementPath(edge.curve,owners=(first.id,owner))
    rulings = tuple(SimpleNamespace(endpoints=pair) for pair in cone.rulings)
    residual = min(tolerance,exact(model.tolerance.effective_surface_residual()))
    source = _trace(SimpleNamespace(face_id=first.id),cone,path,rulings,residual,check)
    _require_cell_clearance(source,cone,tolerance,model.tolerance,check)
    _require_cylinder_clearance(source,cone,cylinder,tolerance,check)
    sweep = exact(edge.curve.sweep_angle)

    uses = tuple(_child(model,child,edge,cap) for child,cap in zip(children,cap_edges,strict=True))
    if uses[0][0] == uses[1][0]:
        raise GeometryError("cone cells do not share opposite graph incidence")
    ports = (edge.start,edge.end) if sweep > 0 else (edge.end,edge.start)
    for side,(port,station) in enumerate(zip(ports,source.ports,strict=True)):
        output = exact_vector(model.vertex_position(port))
        world = station.bounds(L_MAX)
        error = sum(max(abs(x-box.lo),abs(x-box.hi)) for x,box in zip(output,world,strict=True))
        if error > residual:
            raise GeometryError("interior graph vertex differs from its source ruling root")
        ray = cone.sides[side]
        if any(uses[i][1].get(port) != former[i][3][ray][0] for i in range(2)):
            raise GeometryError("cone cell boundary connects to the wrong source ruling")
    keys = tuple(definition_checksum((edge.curve.first,edge.curve.second,edge.curve.branch,ray))
                 for ray in (cone.sides if sweep > 0 else cone.sides[::-1]))
    return _ConeGraphSource(cone,cylinder,source,cone_faces[order[0]],keys)


def cone_interior_provenance(model, edge_id, owner, cone_faces, cap_edges, tolerance, check):
    from .interior_edges import ConeGraphProvenance

    edge = model.edges[edge_id]
    tolerance = exact(tolerance)
    source = _replay(model,edge,owner,cone_faces,cap_edges,tolerance,check)
    return ConeGraphProvenance(cone_faces,cap_edges,tolerance,source.keys)


def bind_cone_graph(model, edge, owners, points, proof):
    record, _ = _bind_cone_graph(model,edge,owners,points,proof)
    return record


def _bind_cone_graph(model, edge, owners, points, proof, *, tolerance=None, check=lambda:None):
    from .interior_edges import InteriorEdge, _face_boundary_checksum

    if len(owners) != 1:
        raise GeometryError("a cone graph needs one interior cylinder owner")
    owner, = owners
    try:
        limit = proof.tolerance if tolerance is None else min(proof.tolerance,exact(tolerance))
        source = _replay(model,edge,owner,proof.cone_faces,proof.cap_edges,limit,check)
    except CurveFaceRootRefusal:
        raise
    except (KeyError,ValueError,_BudgetExhausted) as error:
        if isinstance(error,TrimMembershipRefusal) and error.predicate == "input_range":
            raise
        raise GeometryError("cone interior graph source topology or root enclosure changed") from error
    if source.keys != proof.endpoint_keys:
        raise GeometryError("cone interior graph endpoint root identities changed")
    binding = definition_checksum(tuple(_face_boundary_checksum(model,model.faces[i])
                                        for i in (*owners,*proof.cone_faces)))
    record = InteriorEdge(edge.id,owners,(edge.start,edge.end),points,(binding,),
                          definition_checksum(edge.curve),proof)
    return record,source
