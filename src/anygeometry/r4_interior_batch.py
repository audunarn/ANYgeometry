"""Source-bound batch incidence for finite, axis-normal cap edges."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from .errors import GeometryError
from .r4_generated_event import CapTraceEvent, validate_event
from .r4_support_events import R4SupportRefusal
from .r4_trim_membership import trim_membership_enabled


@dataclass(frozen=True, slots=True)
class RulingStation:
    edge_id: int
    parameter: Fraction
    world: tuple
    start_world: tuple
    end_world: tuple

    def descendant_parameter(self, model, edge_id):
        """Rebind this exact source station to the current straight child."""
        from .curves import Straight
        from .line_ranges import LineRange
        edge = model.edges[edge_id]
        if type(edge.curve) not in (Straight,LineRange):
            raise R4SupportRefusal("an authored cap station requires a straight descendant")
        if not 0 < self.parameter < 1 or any(
                a + self.parameter*(b-a) != p
                for a,b,p in zip(self.start_world,self.end_world,self.world,strict=True)):
            raise R4SupportRefusal("a split station disagrees with its source ruling")
        start, end = (tuple(map(Fraction, model.vertex_position(v))) for v in (edge.start, edge.end))
        if type(edge.curve) is LineRange and tuple(edge.curve.exact_point(t) for t in (0,1))!=(start,end):
            raise R4SupportRefusal("retained ruling has different exact carrier and vertex endpoints")
        axis = next((i for i in range(3) if start[i] != end[i]), None)
        if axis is None:
            raise R4SupportRefusal("the descendant ruling has zero length")
        t = (self.world[axis] - start[axis]) / (end[axis] - start[axis])
        if not 0 < t < 1 or any(a + t*(b-a) != p for a,b,p in zip(start,end,self.world,strict=True)):
            raise R4SupportRefusal("the source cap station is outside its descendant ruling")
        return t


@dataclass(frozen=True, slots=True)
class InteriorContact:
    event: CapTraceEvent
    stations: tuple
    cylinder_boundary: bool
    plate_stations: tuple = ()

    @property
    def partitions_plate(self):
        return bool(self.plate_stations) and all(station is not None for station in self.plate_stations)


def _stations(model, domain, event, check, *, material_holes=False, include_existing=False, partial=False):
    ordering = domain._r4_cylinder_ordering(material_holes=material_holes)
    if ordering is None:
        raise R4SupportRefusal("interior contact needs the original finite cylinder ordering")
    if not partial:
        validate_event(event, ordering.trim, event.curve, event.decision_tolerance, check)
    from .r4_cylinder_ordering import _world_for_local
    by_ray = {}
    existing = {}
    for occurrence, source in zip(model.faces[event.face_id].loop, ordering.native, strict=True):
        a, b = source.endpoints
        if a[2]==b[2]:
            continue
        t = (event.height-a[2])/(b[2]-a[2])
        if not (0<t<1 or (include_existing and t in (0,1))):
            continue
        world = _world_for_local(ordering, (*a[:2], event.height))
        edge = model.edges[occurrence.edge]
        start, end = (tuple(map(Fraction, model.vertex_position(vertex))) for vertex in (edge.start,edge.end))
        parameter = t if occurrence.forward else 1-t
        if tuple(x+parameter*(y-x) for x,y in zip(start,end,strict=True)) != world:
            raise R4SupportRefusal("authored cap station differs from its source ruling interpolation")
        ray = source.keys()[0][0]
        station = RulingStation(occurrence.edge,parameter,world,start,end)
        if t in (0,1):
            vertex = edge.start if parameter==0 else edge.end
            if (ray in by_ray and ray not in existing) or existing.setdefault(ray,vertex)!=vertex:
                raise R4SupportRefusal("coincident authored ruling ports use different stored vertices")
            by_ray.setdefault(ray,station)
        elif ray in by_ray:
            raise R4SupportRefusal("multiple authored ruling segments contain the section station")
        else:
            by_ray[ray] = station
    stations = tuple(by_ray.get(end.ray) for end in event.endpoints)
    for station, end in zip(stations, event.endpoints, strict=True):
        if end.kind == 'authored_ruling' and (station is None or end.authored_vertex != station.world
                or not (0<station.parameter<1 or (include_existing and end.ray in existing))):
            raise R4SupportRefusal("interior endpoint differs from its original finite ruling station")
    return stations


def _partial_contacts(model, plate, cylinder, events, check):
    if not trim_membership_enabled():
        raise GeometryError("partial plate joint preparation requires active R4 trim membership")
    from .batch_intersections import _face_arrangement_tolerance
    from .r4_generated_event import axis_normal_source, clip_axis_normal_cap_sections
    from .r4_partial_plate_cap import PartialPlateCapTrace
    from .r4_trim_membership import CylinderTrim

    trim = cylinder._r4_trim_certificate()
    if type(trim) is not CylinderTrim or trim.holes:
        raise R4SupportRefusal("partial plate joint needs an unperforated rectangular cylinder trim")
    source = axis_normal_source(plate.support, cylinder.support)
    tolerance = min(_face_arrangement_tolerance(model, owner) for owner in (plate, cylinder))
    sections = clip_axis_normal_cap_sections(plate, cylinder, source, tolerance, check, allow_partial=True)
    if not sections or len(sections)!=len(events) or any(
            type(replayed) is not PartialPlateCapTrace or replayed!=event or curve!=event.curve
            for (curve,replayed),event in zip(sections,events,strict=True)):
        raise R4SupportRefusal("complete partial plate section changed on its finite owners")
    contacts = tuple(_partial_contact(model,plate,cylinder,trim,event,check) for event in events)
    if len(contacts)>1:
        points = tuple(point for event in events for point in event.source_vertices)
        if (any(item.partitions_plate for item,_ in contacts) or any(point is None for point in points)
                or len(set(points))!=len(points)):
            raise R4SupportRefusal("multiple partial plate arcs require distinct open cuts on both owners")
    return contacts


def _partial_contact(model, plate, cylinder, trim, event, check):
    from .curves import Straight
    from .r4_oblique_cuts import exact_section_curve
    from .r4_partial_plate_cap import PlateCapEndpoint

    check()
    kinds = {endpoint.kind for endpoint in event.endpoints}
    if kinds not in ({"authored_plate_side"}, {"authored_plate_side", "authored_ruling"}):
        raise R4SupportRefusal("partial plate joint needs two authored boundary stations")
    points = event.source_vertices
    if any(point is not None and any(Fraction(float(value))!=value for value in point) for point in points):
        raise R4SupportRefusal("partial plate joint needs representable rational endpoint witnesses")
    if None in points and (points.count(None)!=1 or kinds!={"authored_plate_side","authored_ruling"}):
        raise R4SupportRefusal("algebraic partial plate joint needs one authored ruling and one plate port")
    stations = _stations(model, cylinder, event, check, partial=True)
    plate_stations = []
    exact_curve = None
    for endpoint in event.endpoints:
        if type(endpoint) is not PlateCapEndpoint:
            plate_stations.append(None)
            continue
        bound = endpoint.plate_station
        edge = model.edges.get(bound.edge)
        if (edge is None or type(edge.curve) is not Straight
                or sum(use.edge == bound.edge for use in model.faces[plate.face_id].loop) != 1):
            raise R4SupportRefusal("partial plate endpoint lacks its original straight plate side")
        start, end = (tuple(map(Fraction, model.vertex_position(vertex))) for vertex in (edge.start, edge.end))
        if endpoint.authored_vertex is None:
            from .line_ranges import LineRange
            from .r4_algebraic_plate import algebraic_plate_span

            center = tuple(a+event.height*b for a,b in zip(trim.origin,trim.frame[2],strict=True))
            cut,exact_curve = algebraic_plate_span(LineRange(start,end),event,trim.frame[2],center,trim.radius,check)
            plate_stations.append(cut)
            continue
        parameter = bound.parameter.lo
        if bound.parameter.hi != parameter or {start, end} != {bound.start, bound.end}:
            raise R4SupportRefusal("partial plate endpoint differs from its source side")
        if start != bound.start:
            parameter = 1 - parameter
        point = tuple(a + parameter*(b-a) for a, b in zip(start, end, strict=True))
        if not 0 < parameter < 1 or point != endpoint.authored_vertex:
            raise R4SupportRefusal("partial plate endpoint does not replay on its source side")
        plate_stations.append(RulingStation(bound.edge, parameter, point, start, end))
    if exact_curve is None:
        exact_curve = exact_section_curve(trim,event,points)
    item = InteriorContact(event, stations, False, tuple(plate_stations))
    if item.partitions_plate:
        _plate_partition_midpoint(item)
    return item, exact_curve


def _plate_partition_midpoint(item):
    first, last = item.plate_stations
    if first.edge_id != last.edge_id:
        return None
    # A chord and an arc enclose a cell, but the model needs three boundary
    # uses. Subdivide the existing straight chord without splitting the joint.
    parameter = (first.parameter + last.parameter)/2
    start, end = first.start_world, first.end_world
    world = tuple(a + parameter*(b-a) for a, b in zip(start, end, strict=True))
    if any(Fraction(float(value)) != value for value in world):
        raise R4SupportRefusal("same-side plate cell needs an exact representable chord midpoint")
    return RulingStation(first.edge_id, parameter, world, start, end)


def _apply_algebraic_plate_port(model, station, curve, end, tolerance, edge_preimage_draft):
    if not trim_membership_enabled():
        raise GeometryError("algebraic plate port application requires active R4 trim membership")
    from .r4_algebraic_ports import split_carrier

    vertex = model.add_point(*curve.evaluate(end))
    split_carrier(model,station.edge_id,(station,),(vertex,),tolerance,edge_preimage_draft)
    return vertex


def _extract_partial_contacts(model, plate, domains, traces, points, check):
    from .r4_partial_plate_cap import PartialPlateCapTrace

    paths = traces[plate]
    for path in paths:
        event = path.event
        if type(event) is not PartialPlateCapTrace or event.plane_face_id != plate:
            continue
        cylinder = event.face_id
        if (paths != traces[cylinder] or points[plate] or points[cylinder]
                or any(type(item.event) is not PartialPlateCapTrace or
                       (item.event.face_id,item.event.plane_face_id)!=(cylinder,plate) for item in paths)):
            raise R4SupportRefusal("partial plate section has other contacts requiring certified cell remapping")
        items = _partial_contacts(model,domains[plate],domains[cylinder],tuple(item.event for item in paths),check)
        traces[plate] = []
        traces[cylinder] = []
        return tuple(item for item,_ in items)
    return ()


def _check_open_components(contacts, domains, check):
    """The entire disk lies inside the plate. Only acyclic internal chains leave it unpartitioned."""
    # Distinct circles can cross between endpoint nodes. A strictly separated
    # pair cannot contribute an unrecorded crossing or a closed plate cell.
    circles = defaultdict(list)
    for item in contacts:
        event = item.event
        trim = domains[event.face_id]._r4_trim_certificate()
        center = tuple(o+event.height*a for o, a in zip(trim.origin,trim.frame[2],strict=True))
        circles[center,trim.radius].append((item,trim))
    for (a,r), (b,s) in combinations(circles,2):
        check()
        squared = sum((x-y)**2 for x,y in zip(a,b,strict=True))
        if (r-s)**2 <= squared <= (r+s)**2:
            raise R4SupportRefusal("mixed plate contains intersecting distinct cap carriers")
    # Clip proofs place each actual span inside its authored minor sector;
    # at a side a native endpoint is strictly inside unless the producer
    # recorded the exact tie as an authored ruling. Hence two adjacent
    # sectors can touch only when both authored stations survive clipping.
    from .r4_coincident_cylinders import _contains, _in_frame
    from .exact_predicates import exact_dot
    for entries in circles.values():
        for (first,a), (second,b) in combinations(entries,2):
            check()
            sides, _ = _in_frame(a,b)
            common = {ray for ray in (*a.sides,*sides) if _contains(a.sides,ray) and _contains(sides,ray)}
            if not common:
                continue
            if len(common) != 1:
                raise R4SupportRefusal("mixed cap spans have overlapping authored angular sectors")
            ray, = common
            if ray not in a.sides or ray not in sides:
                raise R4SupportRefusal("mixed cap sectors lack a common bounding ray")
            other_index = sides.index(ray) if exact_dot(a.frame[2],b.frame[2]) > 0 else 1-sides.index(ray)
            other_ray = b.sides[other_index]
            def joined(item, side):
                return next((station for end,station in zip(item.event.endpoints,item.stations,strict=True)
                             if end.ray == side),None)
            left, right = joined(first,ray), joined(second,other_ray)
            if left is not None and right is not None and left != right:
                raise R4SupportRefusal("touching cap intervals have distinct authored ruling identities")
    parent = {}
    def root(key):
        while key in parent:
            key = parent[key]
        return key
    for item in contacts:
        keys = [station if station is not None else end.station_key
                for station, end in zip(item.stations, item.event.endpoints, strict=True)]
        first, second = map(root, keys)
        if first == second:
            raise R4SupportRefusal("mixed plate contains a closed cap cycle requiring a separate cell")
        parent[first] = second


def extract_interior_contacts(model, domains, traces, points, check):
    if not trim_membership_enabled():
        raise GeometryError("interior contact extraction requires active R4 trim membership")
    contacts = []
    for plate, paths in traces.items():
        partial = _extract_partial_contacts(model, plate, domains, traces, points, check)
        if partial:
            contacts.extend(partial)
            continue
        if not any(isinstance(p.event, CapTraceEvent) and p.event.plane_face_id == plate
                   and any(e.kind == "native" for e in p.event.endpoints) for p in paths):
            continue
        group = []
        if points[plate] or any(type(p.event) is not CapTraceEvent or p.event.plane_face_id != plate for p in paths):
            raise R4SupportRefusal("mixed plate has an additional trace or point requiring certified cell remapping")
        for path in paths:
            check()
            event = path.event
            stations = _stations(model, domains[event.face_id], event, check)
            boundary = all(s is not None for s in stations)
            item = InteriorContact(event, stations, boundary)
            group.append(item)
        _check_open_components(group, domains, check)
        for item, path in zip(group, paths, strict=True):
            if not item.cylinder_boundary:
                traces[item.event.face_id].remove(path)
            contacts.append(item)
        traces[plate] = []
    return tuple(contacts)


def prepare_interior_application(model, contacts, arrangements, check):
    if not trim_membership_enabled():
        raise GeometryError("interior contact application requires active R4 trim membership")
    return InteriorApplication(model,contacts,arrangements,check)


class InteriorApplication:
    def __init__(self, model, contacts, arrangements, check):
        from .interior_edges import cap_edge_provenance, section_group_digest
        from .material_arrangement import MaterialDomain
        self.contacts = contacts
        self.proofs = {}
        self.by_ruling = defaultdict(dict)
        self.halfedge_stations = {}
        self.vertices = {}
        self.edges = {}
        self.boundaries = {}
        self.partial = {}
        arranged_faces = {arrangement.face_id for arrangement in arrangements}
        arranged_edges = {path.source_edge for arrangement in arrangements for path in arrangement.paths}
        owner_pairs = defaultdict(set)
        partial_groups = defaultdict(list)
        for item in contacts:
            pair = item.event.face_id,item.event.plane_face_id
            binding = (*pair,bool(item.plate_stations))
            for owner in pair:
                owner_pairs[owner].add(binding)
            if item.plate_stations:
                partial_groups[pair].append(item)
        for pair, group in partial_groups.items():
            check()
            if arranged_faces.intersection(pair) or any(len(owner_pairs[owner])!=1 for owner in pair):
                raise R4SupportRefusal("partial plate joint has competing owner incidence")
            cylinder,plate = (MaterialDomain.from_model(model,owner) for owner in pair)
            events = tuple(item.event for item in group)
            replayed = _partial_contacts(model,plate,cylinder,events,check)
            digest = section_group_digest(event.source_vertices for event in events) if len(events)>1 else None
            for item,(expected,curve) in zip(group,replayed,strict=True):
                if type(item) is not InteriorContact or item!=expected:
                    raise R4SupportRefusal("partial plate joint bindings changed")
                stations = tuple(a or b for a,b in zip(item.stations,item.plate_stations,strict=True))
                if any(station.edge_id in arranged_edges for station in stations):
                    raise R4SupportRefusal("partial plate joint has competing boundary stations")
                proof = cap_edge_provenance(item.event,cylinder.support,item.stations,item.plate_stations,
                                            section_group=digest)
                self.partial[(*pair,item.event.curve_digest)] = curve,proof
                for station in stations:
                    if type(station) is RulingStation:
                        self._bind_station(station)
                if item.partitions_plate:
                    midpoint = _plate_partition_midpoint(item)
                    if midpoint is not None:
                        self._bind_station(midpoint)
        for item in contacts:
            check()
            if item.plate_stations:
                continue
            event = item.event
            domain = MaterialDomain.from_model(model, event.face_id)
            if (type(item) is not InteriorContact or item.cylinder_boundary != all(s is not None for s in item.stations)
                    or _stations(model, domain, event, check) != item.stations):
                raise R4SupportRefusal("interior contact ruling bindings changed")
            # The qualified domain may infer a planar support for ordinary authored plates.
            from .definition_binding import definition_checksum
            if definition_checksum(MaterialDomain.from_model(model,event.plane_face_id).support) != event.plane_digest:
                raise R4SupportRefusal("interior contact source plane changed")
            self.proofs[event.face_id,event.plane_face_id] = cap_edge_provenance(event,domain.support,item.stations)
            if item.cylinder_boundary:
                self.boundaries[event.face_id,event.plane_face_id] = item
            for station in item.stations:
                if station is not None:
                    self._bind_station(station)

        # Cell incidence is the authority for which endpoint a rounded ruling
        # piece shares with an authored transverse cap. Inverting its XYZ can
        # return a neighbouring binary parameter even for the identical node.
        for arrangement in arrangements:
            for cell in arrangement.cells:
                for loop in (cell.outer, *cell.holes):
                    for left, right in zip(loop, (*loop[1:],loop[0]), strict=True):
                        for cap, line, cap_end, line_end in (
                            (left,right,int(left[1]),int(not right[1])),
                            (right,left,int(not right[1]),int(left[1])),
                        ):
                            path = arrangement.paths[cap[0]]
                            event = path.event
                            if type(event) is not CapTraceEvent:
                                continue
                            item = self.boundaries.get((event.face_id,event.plane_face_id))
                            if item is None:
                                continue
                            station = item.stations[cap_end]
                            if station is None or arrangement.paths[line[0]].source_edge != station.edge_id:
                                raise R4SupportRefusal("generated cap does not meet its bound original ruling in the cell")
                            address = arrangement.face_id, line[0], line_end
                            if self.halfedge_stations.setdefault(address,station) != station:
                                raise R4SupportRefusal("ruling endpoint has distinct generated cap station identities")

    def _bind_station(self, station):
        bindings = self.by_ruling[station.edge_id]
        if bindings.setdefault(float(station.parameter), station) != station:
            raise R4SupportRefusal("distinct authored stations have the same binary ruling parameter")

    def parameter(self, face, path, end):
        station = self.halfedge_stations.get((face,path,end))
        return None if station is None else float(station.parameter)

    def add_curve(self, model, item, edge_preimage_draft=None):
        from ._r4_curve_face import world_witness
        event = item.event
        key = event.face_id, event.plane_face_id
        if item.plate_stations:
            curve,_ = self.partial[(*key,event.curve_digest)]
            stations = tuple(a or b for a, b in zip(item.stations, item.plate_stations, strict=True))
            ends = []
            for index,station in enumerate(stations):
                if type(station) is RulingStation:
                    if station not in self.vertices:
                        raise R4SupportRefusal("partial plate joint is missing an authored boundary vertex")
                    ends.append(self.vertices[station])
                else:
                    ends.append(_apply_algebraic_plate_port(model,station,curve,index,event.decision_tolerance,
                                                           edge_preimage_draft))
            return model.add_curve(*ends,curve)
        ends = []
        for station, endpoint in zip(item.stations, event.endpoints, strict=True):
            if station is None:
                point, _ = world_witness(endpoint.world, float(event.decision_tolerance))
                ends.append(model.add_point(*point))
            elif station in self.vertices:
                ends.append(self.vertices[station])
            else:
                raise R4SupportRefusal("authored interior station is missing from its surviving ruling")
        edge = model.add_curve(*ends, event.curve)
        self.edges[event.face_id,event.plane_face_id] = edge
        return edge

    def boundary_edge(self, model, path):
        event = path.event
        if event is None:
            return None
        key = event.face_id, event.plane_face_id
        item = self.boundaries.get(key)
        if item is None:
            return None
        if event != item.event:
            raise R4SupportRefusal("mixed cap boundary has an unbound orientation or subdivision")
        return self.edges.get(key) or self.add_curve(model,item)

    def finish(self, model, check, edge_preimage_draft=None):
        result = set()
        for item in self.contacts:
            check()
            event = item.event
            key = event.face_id,event.plane_face_id
            if item.plate_stations:
                edge = self.add_curve(model,item,edge_preimage_draft)
                _,proof = self.partial[(*key,event.curve_digest)]
                owners = (event.face_id,)
                if item.partitions_plate:
                    _apply_plate_partition(model,item,edge,check)
                else:
                    owners = tuple(sorted(key))
                model.add_interior_edge(edge,owners,proof)
                result.add(edge)
                continue
            owners = [event.plane_face_id]
            if event.plane_face_id not in model.faces:
                raise R4SupportRefusal("mixed plate requires certified child-face incidence")
            if item.cylinder_boundary:
                edge = self.edges.get(key)
                if edge is None or len(model.faces_using_edge(edge)) != 2:
                    raise R4SupportRefusal("complete mixed cap lacks its two incident cylinder cells")
            else:
                if event.face_id not in model.faces:
                    raise R4SupportRefusal("partial cylinder requires certified child-face incidence")
                owners.append(event.face_id)
                edge = self.add_curve(model,item)
            model.add_interior_edge(edge,tuple(sorted(owners)),self.proofs[key])
            result.add(edge)
        return result


def _apply_plate_partition(model, item, edge_id, check):
    if not trim_membership_enabled():
        raise GeometryError("partial plate partition requires active R4 trim membership")
    from dataclasses import replace

    from .attachment_remapping import capture_face_attachments, remap_face_attachments
    from .entities import EntityRef, OrientedEdge
    from .surfaces import Plane

    face = model.faces[item.event.plane_face_id]
    edge = model.edges[edge_id]
    starts = {model.oriented_start_vertex(use): index for index, use in enumerate(face.loop)}
    if (len(starts) != len(face.loop) or not {edge.start, edge.end} <= starts.keys() or face.holes):
        raise R4SupportRefusal("partial plate partition lost its exact perimeter stations")
    a, b = starts[edge.start], starts[edge.end]
    first = face.loop[a:b] if a < b else face.loop[a:] + face.loop[:b]
    second = face.loop[b:a] if b < a else face.loop[b:] + face.loop[:a]
    if min(len(first), len(second)) < 2:
        raise R4SupportRefusal("partial plate partition has an incomplete perimeter chain")
    surface = item.event.source.plane
    if type(surface) is not Plane:
        raise R4SupportRefusal("partial plate partition lost its exact plane")
    snapshots = capture_face_attachments(model,face.id,check)
    model._delete_entity("face",face.id)
    children = []
    for chain, forward in ((first,False),(second,True)):
        check()
        child = model.add_face_from_loop((*chain,OrientedEdge(edge_id,forward)),surface=surface)
        model._put_entity("face",replace(model.faces[child],metadata=face.metadata))
        children.append(child)
    remap_face_attachments(model,face,children,snapshots,check)
    model.record_replacement(face.ref,tuple(EntityRef("face",child) for child in children))


def _check_descendant_boundary(model, face_id, edge_id, proof):
    """The cylinder's height is linear. Its only loop extent on the plane must be this cap."""
    from .curves import Arc, Straight
    from .exact_curves import EllipticArc
    from .exact_predicates import exact_cross, exact_dot, exact_vector
    from .interior_edges import _source
    from .surfaces import Cylinder
    center, axis, _, _, radius, _, _, _ = _source(proof)
    face = model.faces[face_id]
    support = face.surface
    def height(point):
        return exact_dot(axis,tuple(x-y for x,y in zip(exact_vector(point),center,strict=True)))
    if (type(support) is not Cylinder or face.holes or support.radius != radius
            or any(exact_cross(axis,exact_vector(support.axis)))
            or any(exact_cross(axis,tuple(x-y for x,y in zip(exact_vector(support.origin),center,strict=True))))):
        raise R4SupportRefusal("stored cap child no longer has the original cylinder carrier")
    signs = set()
    for use in face.loop:
        edge = model.edges[use.edge]
        a,b = (height(model.vertex_position(v)) for v in (edge.start,edge.end))
        if use.edge == edge_id:
            if a or b:
                raise R4SupportRefusal("stored cap child ruling endpoints do not lie on the source plane")
            continue
        if type(edge.curve) is Arc:
            if a != b or a != height(model.vertex_position(edge.curve.via_vertex)):
                raise R4SupportRefusal("stored cap child has an unqualified curved boundary")
        elif type(edge.curve) is EllipticArc:
            if (a != b or a != height(edge.curve.center) or exact_dot(axis,exact_vector(edge.curve.u_vector))
                    or exact_dot(axis,exact_vector(edge.curve.v_vector))):
                raise R4SupportRefusal("stored cap child has an unqualified analytic boundary")
        elif type(edge.curve) is not Straight:
            raise R4SupportRefusal("stored cap child has an unqualified ruling")
        if not a and not b:
            raise R4SupportRefusal("stored cap child has another coplanar edge")
        signs.update(v > 0 for v in (a,b) if v)
    if len(signs) != 1:
        raise R4SupportRefusal("stored cap child has material on both sides of its boundary edge")


def existing_cap_pairs(model, domains, check):
    """Verified finite contacts of surviving source owners, including split boundary uses."""
    from .entities import EntityRef
    from .interior_edges import (CapEdgeProvenance, ConeGraphProvenance, bind_interior_edge,
                                 validate_cap_section_group)
    result = defaultdict(list)
    for edge, record in model.interior_edges.items():
        check()
        proof = record.provenance
        if type(proof) is ConeGraphProvenance:
            owners = set(record.face_ids + proof.cone_faces) & domains.keys()
            if len(owners) >= 2:
                if record != bind_interior_edge(model,edge,record.face_ids,proof):
                    raise R4SupportRefusal("stored cone graph changed before batch planning")
                for key in combinations(sorted(owners),2):
                    result[key].append(edge)
            continue
        if type(proof) is not CapEdgeProvenance:
            continue
        plate = proof.plane_face_id
        if all(station.plate_side is not None for station in proof.endpoint_stations):
            cylinder = proof.cylinder_face_id
            plates = set(model.faces_using_edge(edge)) & domains.keys()
            pairs = set(combinations(sorted(plates),2))
            if cylinder in domains:
                pairs.update(tuple(sorted((child,cylinder))) for child in plates)
            if not pairs:
                continue
            if record != bind_interior_edge(model,edge,record.face_ids,proof):
                raise R4SupportRefusal("stored partitioned plate contact changed before batch planning")
            for key in pairs:
                result[key].append(edge)
            continue
        if plate not in domains or plate not in record.face_ids:
            continue
        if record != bind_interior_edge(model,edge,record.face_ids,proof):
            raise R4SupportRefusal("stored interior contact changed before batch planning")
        if proof.cylinder_face_id in record.face_ids:
            cylinders = (proof.cylinder_face_id,)
        else:
            current = {ref.id for ref in model.resolve_ref(EntityRef("face",proof.cylinder_face_id))}
            cylinders = set(model.faces_using_edge(edge)) & current
        for cylinder in cylinders:
            if cylinder not in domains:
                continue
            if cylinder not in record.face_ids:
                _check_descendant_boundary(model,cylinder,edge,proof)
            key = tuple(sorted((plate,cylinder)))
            result[key].append(edge)
    for edges in result.values():
        records = [model.interior_edges[edge] for edge in edges]
        if all(type(record.provenance) is CapEdgeProvenance for record in records) and any(
                record.provenance.section_group is not None for record in records):
            validate_cap_section_group(records)
        elif len(edges)>1:
            raise R4SupportRefusal("stored plane/cylinder pair has multiple ungrouped finite cap bindings")
    return {pair:tuple(sorted(edges)) for pair,edges in result.items()}


def validate_reuse(model, plan, check):
    """Bind each reused edge to a proved pair among the selected current operands."""
    faces = {h.id for h in plan.operands if h.kind == "face"}
    for h in plan.operands:
        if h.kind == "sheet":
            faces.update(model.face_uses[i].face_id for i in model.sheets[h.id].face_use_ids)
    domains = {face: None for face in faces}
    groups = existing_cap_pairs(model,domains,check)
    allowed = {edge for edges in groups.values() for edge in edges}
    ids = plan.existing_cap_edges
    reuse = set(ids)
    if any(reuse.intersection(edges) and not reuse.issuperset(edges) for edges in groups.values()):
        raise R4SupportRefusal("stored partial plate section must be reused as a complete group")
    if not set(ids)<=allowed:
        from .material_arrangement import MaterialDomain
        from .r4_retained_caps import existing_retained_cap_pairs
        live = {face:MaterialDomain.from_model(model,face) for face in faces}
        allowed.update(edge for edges in existing_retained_cap_pairs(model,live,check).values() for edge in edges)
    if tuple(sorted(set(ids))) != ids or not set(ids) <= allowed:
        raise R4SupportRefusal("stored cap reuse is not bound to the selected finite face operands")
