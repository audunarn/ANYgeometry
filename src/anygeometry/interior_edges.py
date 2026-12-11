"""Durable exact source stations for finite analytic edges embedded in faces."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import combinations
from math import isfinite
from types import SimpleNamespace

from ._planning_document_scope import require_serial_interior_documents
from .curves import Arc, Spline, Straight
from .definition_binding import definition_checksum
from .entities import Edge, EntityRef, OrientedEdge
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .rational_conic_span import RationalConicSpan
from .surfaces import Cylinder, Plane


@dataclass(frozen=True, slots=True)
class RulingAnchor:
    edge_id: int
    parameter: F
    start: tuple[F, F, F]
    end: tuple[F, F, F]


@dataclass(frozen=True, slots=True)
class AlgebraicPlateAnchor:
    edge_id: int
    station_binding: str


@dataclass(frozen=True, slots=True)
class CapStation:
    native_parameter: F | None
    ray: tuple[F, F] | None
    authored_point: tuple[F, F, F] | None
    ruling: RulingAnchor | None
    plate_side: RulingAnchor | AlgebraicPlateAnchor | None = None


@dataclass(frozen=True, slots=True)
class CapEdgeProvenance:
    cylinder_face_id: int
    plane_face_id: int
    cylinder: tuple
    plane: tuple
    tolerance: F
    level: int
    endpoint_stations: tuple[CapStation, CapStation]
    section_group: str | None = None


@dataclass(frozen=True, slots=True)
class ConeGraphProvenance:
    cone_faces: tuple[int, int]
    cap_edges: tuple[int, int]
    tolerance: F
    endpoint_keys: tuple[str, str]


@dataclass(frozen=True, slots=True)
class InteriorEdge:
    edge_id: int
    face_ids: tuple[int, ...]
    vertex_ids: tuple[int, int]
    vertex_points: tuple
    owner_bindings: tuple[str, ...]
    curve_binding: str
    provenance: object

    @property
    def endpoint_stations(self):
        proof = self.provenance
        return proof.endpoint_stations if type(proof) is CapEdgeProvenance else proof.endpoint_keys

    @property
    def endpoint_station_keys(self):
        if type(self.provenance) is ConeGraphProvenance:
            return tuple(("cone_graph", self.face_ids, key) for key in self.endpoint_stations)
        if type(self.provenance) is not CapEdgeProvenance:
            from .r4_tangent_embedded import TangentGeneratorProvenance
            if type(self.provenance) is TangentGeneratorProvenance:
                return tuple(("tangent_generator",self.provenance.face_ids,key) for key in self.endpoint_stations)
            return tuple(("skew", self.face_ids, key) for key in self.endpoint_stations)
        return tuple(station_key(self.provenance, station) for station in self.endpoint_stations)


def station_key(proof, station):
    if type(station.plate_side) is AlgebraicPlateAnchor:
        return "algebraic_plate_side", station.plate_side.edge_id, station.plate_side.station_binding
    if station.plate_side is not None:
        return "plate_side", station.plate_side.edge_id, station.plate_side.parameter
    if station.ray is None:
        return ("native", proof.cylinder_face_id, proof.plane_face_id, proof.cylinder, proof.plane,
                station.native_parameter)
    return "authored", station.ruling.edge_id, station.ruling.parameter


def _cylinder(surface):
    return (*(tuple(map(float, getattr(surface, name))) for name in ("origin", "axis", "radial_direction")),
            *(float(getattr(surface, name)) for name in ("radius", "height", "start_angle", "sweep_angle")))


def _plane(surface):
    return tuple(tuple(map(float, getattr(surface, name))) for name in ("origin", "u_vector", "v_vector"))


def section_group_digest(endpoints):
    return definition_checksum(tuple(sorted(endpoints)))


def cap_edge_provenance(event, support, ruling_stations, plate_stations=(None,None), *, section_group=None):
    """Detach a qualified source event before topology or the source face changes."""
    if type(support) is not Cylinder or event.cylinder_digest != definition_checksum(support):
        raise GeometryError("interior cap provenance belongs to a different source cylinder")
    stations = []
    for endpoint,ruling,plate_side in zip(event.endpoints,ruling_stations,plate_stations,strict=True):
        if plate_side is not None:
            if ruling is not None or endpoint.kind!="authored_plate_side":
                raise GeometryError("interior cap endpoint lacks its certified plate-side identity")
            if endpoint.authored_vertex is None:
                from .r4_algebraic_ports import AlgebraicCut
                if type(plate_side) is not AlgebraicCut:
                    raise GeometryError("interior cap endpoint lacks its isolated algebraic plate station")
                anchor = AlgebraicPlateAnchor(plate_side.edge_id,definition_checksum((plate_side.carrier,plate_side.station)))
            else:
                if plate_side.world!=endpoint.authored_vertex:
                    raise GeometryError("interior cap endpoint lacks its certified plate-side identity")
                anchor = RulingAnchor(plate_side.edge_id,plate_side.parameter,plate_side.start_world,plate_side.end_world)
            stations.append(CapStation(None,None,endpoint.authored_vertex,None,anchor))
            continue
        if endpoint.ray is None:
            if ruling is not None:
                raise GeometryError("native cap endpoint cannot acquire a ruling identity")
            stations.append(CapStation(endpoint.native_parameter, None, None, None))
        else:
            if ruling is None or ruling.world != endpoint.authored_vertex:
                raise GeometryError("authored cap endpoint lacks its certified source ruling identity")
            anchor = RulingAnchor(ruling.edge_id, ruling.parameter, ruling.start_world, ruling.end_world)
            stations.append(CapStation(endpoint.native_parameter, (endpoint.ray.x, endpoint.ray.y),
                                       endpoint.authored_vertex, anchor))
    return CapEdgeProvenance(event.face_id, event.plane_face_id, _cylinder(support), _plane(event.source.plane),
                             event.decision_tolerance, event.level, tuple(stations), section_group)


def _id(value):
    if type(value) is not int or value < 1:
        raise GeometryError("interior edge IDs must be positive integers")
    return value


def _vector(value, length, type_):
    if type(value) is not tuple or len(value) != length or any(type(x) is not type_ for x in value):
        raise GeometryError("interior edge source vector is not canonical")
    if type_ is float and not all(isfinite(x) for x in value):
        raise GeometryError("interior edge source vector is non-finite")
    return value


def _difference(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def _distance_bound(point, world):
    return sum(max(abs(p-box.lo), abs(p-box.hi)) for p, box in zip(point, world, strict=True))


def _source(proof):
    if (type(proof) is not CapEdgeProvenance or type(proof.tolerance) is not F or proof.tolerance <= 0
            or type(proof.level) is not int or not 0 <= proof.level <= L_MAX):
        raise GeometryError("interior edge needs exact bounded cap provenance")
    if _id(proof.cylinder_face_id) == _id(proof.plane_face_id):
        raise GeometryError("interior cap source operands must be distinct")
    if type(proof.cylinder) is not tuple or len(proof.cylinder) != 7 or type(proof.plane) is not tuple or len(proof.plane) != 3:
        raise GeometryError("interior edge lacks detached analytic supports")
    origin, axis, radial = (exact_vector(_vector(v, 3, float)) for v in proof.cylinder[:3])
    radius, height, start, sweep = exact_vector(_vector(proof.cylinder[3:], 4, float))
    plane_origin, u, v = (exact_vector(_vector(p, 3, float)) for p in proof.plane)
    if (exact_dot(axis, axis) != 1 or exact_dot(radial, radial) != 1 or exact_dot(axis, radial)
            or radius <= 0 or not height or not 0 < abs(sweep) <= 3):
        raise GeometryError("interior cap source cylinder has no admitted finite exact frame")
    normal = exact_cross(u, v)
    axial = exact_dot(normal, axis)
    if not axial or any(exact_cross(axis, normal)):
        raise GeometryError("interior cap plane is not axis-normal")
    level = exact_dot(normal, _difference(plane_origin, origin))/axial
    if not min(0, height) <= level <= max(0, height):
        raise GeometryError("interior cap lies outside its finite axial source")
    tangent = exact_cross(axis, radial)
    center = tuple(a + level*b for a, b in zip(origin, axis, strict=True))
    return center, axis, radial, tangent, radius, start, sweep, normal


def _trig(engine, phase):
    return (engine.box(0), engine.box(1)) if not phase else engine.sincos(phase)


def _authored_angle(engine,x,y,start,sweep):
    reference = start+sweep/2
    sine,cosine = _trig(engine,reference)
    forward = engine.add(engine.mul(x,cosine),engine.mul(y,sine))
    if forward.lo<=0:
        raise _BudgetExhausted()
    lateral = engine.sub(engine.mul(y,cosine),engine.mul(x,sine))
    return engine.add(reference,engine.atan2(lateral,forward))


def _plate_station(engine,station,center,axis,radial,tangent,radius,start,sweep):
    anchor = station.plate_side
    if (station.native_parameter is not None or station.ray is not None or station.ruling is not None
            or type(anchor) is not RulingAnchor or type(anchor.parameter) is not F or not 0<anchor.parameter<1):
        raise GeometryError("interior cap needs one finite authored plate-side parameter")
    _id(anchor.edge_id)
    a,b = _vector(anchor.start,3,F),_vector(anchor.end,3,F)
    point = _vector(station.authored_point,3,F)
    direction = _difference(b,a)
    if (not any(direction) or exact_dot(direction,axis)
            or point!=tuple(o+anchor.parameter*d for o,d in zip(a,direction,strict=True))):
        raise GeometryError("interior plate endpoint does not replay from its original side")
    offset = _difference(point,center)
    x,y = exact_dot(offset,radial),exact_dot(offset,tangent)
    if exact_dot(offset,axis) or x*x+y*y!=radius**2:
        raise GeometryError("interior plate endpoint is not on its exact source circle")
    if exact_dot(direction,offset)==0:
        raise GeometryError("interior plate endpoint needs a transverse source side")
    angle = _authored_angle(engine,x/radius,y/radius,start,sweep)
    return angle,tuple(engine.box(v) for v in point)


def _station(engine, station, center, axis, radial, tangent, radius, start, sweep):
    if type(station) is not CapStation:
        raise GeometryError("interior edge requires typed endpoint stations")
    if station.plate_side is not None:
        return _plate_station(engine,station,center,axis,radial,tangent,radius,start,sweep)
    parameter = station.native_parameter
    if parameter is not None and (type(parameter) is not F or parameter not in (0, 1)):
        raise GeometryError("interior edge has an invalid native endpoint parameter")
    if station.ray is None:
        if parameter is None or station.authored_point is not None or station.ruling is not None:
            raise GeometryError("native interior endpoint lacks an unambiguous finite station")
        angle = start + sweep*parameter
        sine, cosine = _trig(engine, angle)
        angle = engine.box(angle)
    else:
        x, y = _vector(station.ray, 2, F)
        authored = _vector(station.authored_point, 3, F)
        anchor = station.ruling
        if type(anchor) is not RulingAnchor or type(anchor.parameter) is not F or not 0 <= anchor.parameter <= 1:
            raise GeometryError("authored cap endpoint lacks a bounded original ruling parameter")
        _id(anchor.edge_id)
        a,b = _vector(anchor.start, 3, F), _vector(anchor.end, 3, F)
        direction = _difference(b,a)
        if not any(direction) or any(exact_cross(direction,axis)) or authored != tuple(
            p + anchor.parameter*d for p,d in zip(a,direction,strict=True)
        ):
            raise GeometryError("authored cap endpoint does not replay from its original ruling")
        displacement = _difference(authored, center)
        ax, ay = exact_dot(displacement, radial), exact_dot(displacement, tangent)
        if (not (x or y) or not (ax or ay) or exact_dot(displacement, axis)
                or ax*y-ay*x or ax*x+ay*y <= 0):
            raise GeometryError("interior edge authored ruling station differs from its source ray")
        scale = max(abs(x), abs(y))
        x, y = x/scale, y/scale
        norm = engine.sqrt(x*x+y*y)
        cosine, sine = engine.div(x, norm), engine.div(y, norm)
        if parameter is not None:
            endpoint = start+sweep*parameter
            # A rational ray can equal the direction of a rational radian angle
            # exactly here only at zero. Other proved source stations use lifts.
            if endpoint != 0 or x <= 0 or y:
                raise GeometryError("authored ray cannot prove its supplied native endpoint tie")
            angle = engine.box(0)
        else:
            angle = _authored_angle(engine,x,y,start,sweep)
    world = tuple(engine.add(o, engine.add(engine.mul(radius*a, cosine), engine.mul(radius*b, sine)))
                  for o, a, b in zip(center, radial, tangent, strict=True))
    return angle, world


def _verify_curve(proof, curve, points):
    center, axis, radial, tangent, radius, start, sweep, _ = _source(proof)
    if type(proof.endpoint_stations) is not tuple or len(proof.endpoint_stations)!=2 or any(
            type(station) is not CapStation for station in proof.endpoint_stations):
        raise GeometryError("interior edge requires two typed finite stations")
    if any(station.plate_side is not None for station in proof.endpoint_stations):
        return _verify_partial_curve(proof,curve,points,center,axis,radial,tangent,radius,start,sweep)
    if type(curve) is not EllipticArc:
        raise GeometryError("interior edge requires one finite analytic arc and two stations")
    lower, upper = sorted((start,start+sweep))
    expected = (center, tuple(radius*x for x in radial), tuple(radius*x for x in tangent))
    coefficient_error = sum(abs(a-b) for v, w in zip(expected, (curve.center, curve.u_vector, curve.v_vector), strict=True)
                            for a, b in zip(v, exact_vector(w), strict=True))
    speed = sum(abs(x) for vector in expected[1:] for x in vector)
    first = exact(curve.start_angle)
    last = first + exact(curve.sweep_angle)
    for level in range(proof.level, L_MAX + 1):
        engine = Canonical(level)
        try:
            endpoints = tuple(_station(engine, station, center, axis, radial, tangent, radius, start, sweep)
                              for station in proof.endpoint_stations)
        except _BudgetExhausted:
            continue
        angles, worlds = zip(*endpoints, strict=True)
        a,b = angles if first < last else angles[::-1]
        if lower <= a.lo <= a.hi < b.lo <= b.hi <= upper:
            phase_error = max(max(abs(t-angle.lo), abs(t-angle.hi)) for t, angle in zip((first,last), angles, strict=True))
            allowance = proof.tolerance
            if (coefficient_error + speed*phase_error <= allowance
                    and all(_distance_bound(point, world) <= allowance
                            for point, world in zip(points, worlds, strict=True))
                    and all(station.authored_point is None or _distance_bound(station.authored_point, world) <= allowance
                            for station, world in zip(proof.endpoint_stations, worlds, strict=True))):
                return worlds
    raise GeometryError("interior edge analytic curve or vertex cannot replay its finite source station")


def _verify_partial_curve(proof,curve,points,center,axis,radial,tangent,radius,start,sweep):
    stations = proof.endpoint_stations
    if (type(curve) is not RationalConicSpan
            or any((station.plate_side is None)==(station.ruling is None) for station in stations)):
        raise GeometryError("partial interior cap requires one exact arc with two authenticated boundary ports")
    if (curve.center!=center or exact_dot(curve.radial,axis) or exact_dot(curve.tangent,axis)
            or exact_dot(curve.radial,curve.tangent) or exact_dot(curve.radial,curve.radial)!=radius**2
            or exact_dot(curve.tangent,curve.tangent)!=radius**2
            or tuple(curve.exact_point(t) for t in (0,1))!=points
            or tuple(station.authored_point for station in stations)!=points):
        raise GeometryError("partial interior cap carrier or stored endpoints differ from their exact source")
    direction = exact_dot(exact_cross(curve.radial,curve.tangent),axis)*(curve.domain[1]-curve.domain[0])
    if direction*sweep<=0:
        raise GeometryError("partial interior cap does not follow its finite cylinder orientation")
    low,high = sorted((start,start+sweep))
    for level in range(proof.level,L_MAX+1):
        engine = Canonical(level)
        try:
            ends = tuple(_station(engine,s,center,axis,radial,tangent,radius,start,sweep) for s in stations)
        except _BudgetExhausted:
            continue
        angles,worlds = zip(*ends,strict=True)
        a,b = angles if direction>0 else angles[::-1]
        if low<=a.lo<=a.hi<b.lo<=b.hi<=high and all(
                point in box for point,row in zip(points,worlds,strict=True) for point,box in zip(point,row,strict=True)):
            return worlds
    raise GeometryError("partial interior cap stations cannot replay on the finite cylinder")


def _contains_disk(model, face, center, normal, radius):
    if len(face.loop) < 3 or face.holes or any(type(model.edges[use.edge].curve) is not Straight for use in face.loop):
        raise GeometryError("interior cap needs one exact convex straight planar owner")
    points = tuple(exact_vector(model.vertex_position(model.oriented_start_vertex(use))) for use in face.loop)
    if any(exact_dot(normal, _difference(p, center)) for p in points):
        raise GeometryError("interior cap owner boundary does not lie on its exact source plane")
    for index, (a, b) in enumerate(zip(points, (*points[1:], points[0]), strict=True)):
        perpendicular = exact_cross(normal, _difference(b, a))
        sides = [exact_dot(perpendicular, _difference(p, a)) for k, p in enumerate(points)
                 if k not in (index, (index+1) % len(points))]
        direction = 1 if sides and all(s > 0 for s in sides) else -1 if sides and all(s < 0 for s in sides) else 0
        clearance = direction*exact_dot(perpendicular, _difference(center, a))
        if clearance <= 0 or clearance**2 <= radius**2*exact_dot(perpendicular, perpendicular):
            raise GeometryError("interior cap disk is not contained by its owning planar material")


def _contains_partial_plate(model, loop, curve, center, normal, stations):
    """Prove strict half-space membership except at the bound plate ports."""
    if len(loop)<3 or any(type(model.edges[use.edge].curve) is not Straight for use in loop):
        raise GeometryError("partial interior cap requires one convex straight planar owner")
    vertices = tuple(exact_vector(model.vertex_position(model.oriented_start_vertex(use))) for use in loop)
    if any(exact_dot(normal,_difference(p,center)) for p in vertices):
        raise GeometryError("partial interior cap owner boundary leaves its exact plane")
    lo,hi = sorted(curve.domain)
    for a,b in zip(vertices,(*vertices[1:],vertices[0]),strict=True):
        perpendicular = exact_cross(normal,_difference(b,a))
        sides = {exact_dot(perpendicular,_difference(p,a))>0 for p in vertices
                 if exact_dot(perpendicular,_difference(p,a))}
        if len(sides)!=1:
            raise GeometryError("partial interior cap plate does not have convex oriented sides")
        sense = 1 if True in sides else -1
        inward = tuple(sense*v for v in perpendicular)
        for station in stations:
            value = exact_dot(inward,_difference(station.authored_point,a))
            anchor = station.plate_side
            if value<0 or (value==0 and (anchor is None or any(
                    exact_dot(inward,_difference(point,a)) for point in (anchor.start,anchor.end)))):
                raise GeometryError("partial interior cap meets an unauthenticated plate side")
        offset = exact_dot(inward,_difference(center,a))
        radial,tangent = exact_dot(inward,curve.radial),exact_dot(inward,curve.tangent)
        quadratic,linear,constant = offset-radial,2*tangent,offset+radial
        if not any((quadratic,linear,constant)):
            raise GeometryError("partial interior cap follows a plate side")
        if quadratic>0:
            extremum = -linear/(2*quadratic)
            if lo<extremum<hi and (quadratic*extremum+linear)*extremum+constant<=0:
                raise GeometryError("partial interior cap touches or crosses another plate station")


def _coalesced_trim(model, face):
    """Present exact unions of split straight rulings to the original D1 proof."""
    from .algebraic_trim_span import AlgebraicTrimSpan
    from .r4_algebraic_ports import coalesce_loop
    from .r4_trim_membership import certificate_for, require_supported_input
    if type(face.surface) is Cylinder:
        require_supported_input(model, face.id, face)
    if any(type(model.edges[use.edge].curve) is AlgebraicTrimSpan for use in face.loop):
        if face.holes:
            return None             # the coalesced view holds the outer edges only
        view = coalesce_loop(model,face)
        if view is None:
            return None
        return _coalesced_trim(*view)
    if len(face.loop) == 4:
        return certificate_for(model, face.id)
    if face.holes or not face.loop:
        return None
    edges = {use.edge: model.edges[use.edge] for use in face.loop}
    caps = [index for index, use in enumerate(face.loop)
            if type(edges[use.edge].curve) in (Arc, RationalConicSpan)]
    if len(caps) != 2 or any(type(edge.curve) not in (Arc, Straight, RationalConicSpan) for edge in edges.values()):
        return None

    def vertex(use, end):
        edge = edges[use.edge]
        return edge.end if use.forward == end else edge.start

    if any(vertex(a, True) != vertex(b, False) for a,b in zip(face.loop, (*face.loop[1:],face.loop[0]), strict=True)):
        return None
    origin, axis = exact_vector(face.surface.origin), exact_vector(face.surface.axis)
    if exact_dot(axis, axis) != 1:
        return None

    ordered = face.loop[caps[0]:]+face.loop[:caps[0]]
    other = caps[1]-caps[0]
    simplified = []
    for cap, uses in ((ordered[0], ordered[1:other]), (ordered[other], ordered[other+1:])):
        if not uses:
            return None
        stations = (vertex(uses[0], False), *(vertex(use, True) for use in uses))
        offsets = tuple(_difference(exact_vector(model.vertex_position(i)), origin) for i in stations)
        heights = tuple(exact_dot(offset, axis) for offset in offsets)
        radial = tuple(tuple(x-z*a for x,a in zip(offset,axis,strict=True)) for offset,z in zip(offsets,heights,strict=True))
        direction = 1 if heights[-1] > heights[0] else -1
        if any(p != radial[0] for p in radial) or any(direction*(b-a) <= 0 for a,b in zip(heights,heights[1:])):
            return None
        # The finite union is literally this authored line, because its shared
        # vertex IDs close and each ordered piece has the same transverse point.
        index = max(edges)+1
        edges[index] = Edge(index, stations[0], stations[-1], Straight())
        simplified.extend((cap, OrientedEdge(index, True)))
    view = SimpleNamespace(faces={face.id: replace(face, loop=tuple(simplified))}, edges=edges,
                           tolerance=model.tolerance, vertex_position=model.vertex_position,
                           oriented_start_vertex=lambda use: vertex(use, False),
                           oriented_end_vertex=lambda use: vertex(use, True))
    return certificate_for(view, face.id)


def _contains_cylinder(model, face, proof, worlds, center, axis, radius):
    partial = any(station.plate_side is not None for station in proof.endpoint_stations)
    if partial:
        from .r4_trim_membership import CylinderTrim, certificate_for, experimental_trim_membership

        with experimental_trim_membership():
            trim = certificate_for(model,face.id,material_holes=True)
        if type(trim) is not CylinderTrim or trim.holes:
            raise GeometryError("partial interior cap requires a certified cylinder rectangle without holes")
    else:
        trim = _coalesced_trim(model,face)
    if trim is None or trim.radius != radius or any(exact_cross(axis, trim.frame[2])):
        raise GeometryError("interior edge owner has no certified cylinder material patch")
    radial, tangent, axial = trim.frame
    relative = _difference(center, trim.origin)
    if exact_dot(relative, radial) or exact_dot(relative, tangent):
        raise GeometryError("interior edge source and owner axes are distinct")
    height = exact_dot(relative, axial)
    if not trim.heights[0] < height < trim.heights[1]:
        raise GeometryError("interior edge is not strictly between its owner's finite caps")
    first, last = trim.sides
    for station, world in zip(proof.endpoint_stations, worlds, strict=True):
        if station.authored_point is not None:
            point = _difference(station.authored_point, trim.origin)
            x,y = exact_dot(point, radial), exact_dot(point, tangent)
            sides = first.x*y-first.y*x,last.y*x-last.x*y
            if min(sides)>=0 and (not partial or (min(sides)>0)==(station.plate_side is not None)):
                continue
        else:
            offset = tuple(Box(box.lo-o, box.hi-o) for box,o in zip(world, trim.origin, strict=True))

            def lower(u,v):
                direction = tuple(u*a+v*b for a,b in zip(radial,tangent,strict=True))
                return sum(min(x.lo*k,x.hi*k) for x,k in zip(offset,direction,strict=True))

            if lower(-first.y, first.x) > 0 and lower(last.y, -last.x) > 0:
                continue
        raise GeometryError("interior cap endpoint cannot be placed in its owning cylinder material")


def _owner_binding(model, face_id, edge_id, proof, worlds):
    face = model.faces.get(face_id)
    if face is None:
        raise GeometryError("interior edge references a missing face")
    if any(use.edge not in model.edges for loop in (face.loop,*face.holes) for use in loop):
        raise GeometryError("interior edge owner has a missing material boundary")
    if any(use.edge == edge_id for loop in (face.loop,*face.holes) for use in loop):
        raise GeometryError("an edge cannot be both boundary and interior on one face")
    support = face.surface
    partial = any(station.plate_side is not None for station in proof.endpoint_stations)
    center, axis, _, _, radius, _, _, normal = _source(proof)
    if type(support) is Cylinder:
        source = proof.cylinder_face_id
        _contains_cylinder(model, face, proof, worlds, center, axis, radius)
        if partial and any(station.ruling is not None for station in proof.endpoint_stations):
            _check_boundary_port(model,face,edge_id,proof,plate=False)
    elif type(support) is Plane:
        source = proof.plane_face_id
        origin,u,v = (exact_vector(point) for point in _plane(support))
        n = exact_cross(u,v)
        if not any(n) or any(exact_cross(n,normal)) or exact_dot(n,_difference(center,origin)):
            raise GeometryError("interior edge owner does not carry its certified plane")
        if partial:
            if face.holes:
                raise GeometryError("partial interior cap needs a plate without holes")
            _check_boundary_port(model,face,edge_id,proof,plate=True)
            if not any(type(station.plate_side) is AlgebraicPlateAnchor for station in proof.endpoint_stations):
                _contains_partial_plate(model,face.loop,model.edges[edge_id].curve,center,n,proof.endpoint_stations)
        else:
            _contains_disk(model, face, center, n, radius)
    else:
        raise GeometryError("interior edge owner support is outside cap provenance")
    if face.ref not in model.resolve_ref(EntityRef("face", source)):
        raise GeometryError("interior edge owner is unrelated to its certified source face")
    return _face_boundary_checksum(model,face)


def _check_boundary_port(model,face,edge_id,proof,*,plate):
    edge = model.edges[edge_id]
    for vertex,station in zip((edge.start,edge.end),proof.endpoint_stations,strict=True):
        anchor = station.plate_side if plate else station.ruling
        if anchor is None:
            continue
        _require_split_port(model,face.loop,vertex,anchor)
        return
    raise GeometryError("partial interior cap has no authenticated port on its owner")


def _require_split_port(model, loop, vertex, anchor):
    descendants = {ref.id for ref in model.resolve_ref(EntityRef("edge",anchor.edge_id))}
    incident = {use.edge for use in loop if use.edge in descendants
                and vertex in (model.edges[use.edge].start,model.edges[use.edge].end)}
    if len(incident)!=2:
        raise GeometryError("partial interior cap port must reuse the owning boundary split vertex")


def _partitioned_plate_binding(model, edge, proof):
    """Recover the original plate perimeter and its two opposite section uses."""
    children = sorted(ref.id for ref in model.resolve_ref(EntityRef("face",proof.plane_face_id)))
    if len(children)!=2 or set(children)!=set(model.faces_using_edge(edge.id)):
        raise GeometryError("partial plate section needs both incident plate children")
    center, _, _, _, _, _, _, normal = _source(proof)
    perimeter, section_senses, bindings = {}, set(), []
    for child in children:
        face = model.faces[child]
        if face.holes or type(face.surface) is not Plane or _plane(face.surface)!=proof.plane:
            raise GeometryError("partial plate child lost its original support")
        section = [use for use in face.loop if use.edge==edge.id]
        if len(section)!=1:
            raise GeometryError("partial plate child needs one shared section use")
        section_senses.add(section[0].forward)
        for use in face.loop:
            if use.edge==edge.id:
                continue
            vertex = model.oriented_start_vertex(use)
            if vertex in perimeter:
                raise GeometryError("partial plate perimeter has competing boundary uses")
            perimeter[vertex] = use
        bindings.append((child,_face_boundary_checksum(model,face)))
    if len(section_senses)!=2 or not perimeter:
        raise GeometryError("partial plate children need opposite shared section uses")
    first = min(perimeter)
    vertex = first
    loop = []
    while vertex in perimeter:
        use = perimeter.pop(vertex)
        loop.append(use)
        vertex = model.oriented_end_vertex(use)
    if perimeter or vertex!=first:
        raise GeometryError("partial plate children do not recover a single closed perimeter")
    for vertex,station in zip((edge.start,edge.end),proof.endpoint_stations,strict=True):
        _require_split_port(model,loop,vertex,station.plate_side)
    _contains_partial_plate(model,loop,edge.curve,center,normal,proof.endpoint_stations)
    return tuple(bindings)


def _face_boundary_checksum(model,face):
    edges = tuple(model.edges[use.edge] for loop in (face.loop,*face.holes) for use in loop)
    vertex_ids = {i for edge in edges for i in (edge.start,edge.end)}
    for edge in edges:
        if type(edge.curve) is Arc:
            vertex_ids.add(edge.curve.via_vertex)
        elif type(edge.curve) is Spline:
            vertex_ids.update(edge.curve.control_vertices)
    return definition_checksum((face.surface,face.loop,face.holes,edges,
                                tuple(model.vertices[id_] for id_ in sorted(vertex_ids))))


def _ruling_lineage(model, anchor):
    from .line_ranges import LineRange

    start, end = anchor.start, anchor.end
    direction = _difference(end, start)
    squared = exact_dot(direction, direction)
    visits = model.resolve_ref(EntityRef("edge", anchor.edge_id))
    intervals = []
    for ref in visits:
        edge = model.edges.get(ref.id)
        if edge is None or type(edge.curve) not in (Straight,LineRange):
            raise GeometryError("authored interior endpoint has no live straight ruling lineage")
        a,b = (exact_vector(model.vertex_position(i)) for i in (edge.start,edge.end))
        if type(edge.curve) is LineRange and tuple(edge.curve.exact_point(t) for t in (0,1))!=(a,b):
            raise GeometryError("interior retained ruling lineage differs from its exact carrier")
        if ref.id == anchor.edge_id and (a,b) != (start,end):
            raise GeometryError("authored interior endpoint stored ruling binding changed")
        offsets = tuple(_difference(p,start) for p in (a,b))
        if any(exact_cross(p,direction) != (0,0,0) for p in offsets):
            raise GeometryError("interior ruling descendant left its exact authored line")
        low,high = sorted(exact_dot(p,direction)/squared for p in offsets)
        if not 0 <= low < high <= 1:
            raise GeometryError("interior ruling descendant left its original finite interval")
        intervals.append((low,high))
    intervals.sort()
    if (not intervals or intervals[0][0] != 0 or intervals[-1][1] != 1
            or any(a[1] != b[0] for a,b in zip(intervals,intervals[1:]))):
        raise GeometryError("interior ruling descendants do not tile the original finite line")


def bind_interior_edge(model, edge_id, face_ids, proof):
    require_serial_interior_documents()
    edge_id = _id(edge_id)
    owners = tuple(face_ids)
    if not owners or len(set(owners)) != len(owners):
        raise GeometryError("interior edge needs distinct owning faces")
    owners = tuple(sorted(map(_id, owners)))
    edge = model.edges.get(edge_id)
    if edge is None or edge.start == edge.end or edge.start not in model.vertices or edge.end not in model.vertices:
        raise GeometryError("interior edge needs two distinct live endpoint IDs")
    vertices = edge.start, edge.end
    points = tuple(exact_vector(model.vertex_position(i)) for i in vertices)
    if type(proof) is ConeGraphProvenance:
        from .r4_cone_interior import bind_cone_graph

        return bind_cone_graph(model,edge,owners,points,proof)
    if type(proof) is not CapEdgeProvenance:
        from .r4_tangent_embedded import TangentGeneratorProvenance, bind_tangent_edge
        if type(proof) is TangentGeneratorProvenance:
            return bind_tangent_edge(model,edge,owners,points,proof)
        from .r4_skew_incidence import SkewEdgeProvenance, bind_skew_edge
        if type(proof) is SkewEdgeProvenance:
            return bind_skew_edge(model,edge,owners,points,proof)
        raise GeometryError("unrecognized interior edge provenance")
    if (type(proof.endpoint_stations) is not tuple or len(proof.endpoint_stations)!=2
            or any(type(station) is not CapStation for station in proof.endpoint_stations)):
        raise GeometryError("interior edge requires two typed finite stations")
    plate_ports = sum(station.plate_side is not None for station in proof.endpoint_stations)
    algebraic = tuple(i for i,station in enumerate(proof.endpoint_stations)
                      if type(station.plate_side) is AlgebraicPlateAnchor)
    if proof.section_group is not None:
        _digest(proof.section_group)
        if plate_ports!=1:
            raise GeometryError("grouped partial cap needs one boundary port on each owner")
    if plate_ports==1:
        if len(owners)!=2 or {type(model.faces[owner].surface) for owner in owners if owner in model.faces}!={Cylinder,Plane}:
            raise GeometryError("partial interior cap needs both its cylinder and plate owners")
    elif plate_ports==2 and owners!=(proof.cylinder_face_id,):
        raise GeometryError("partitioned plate section needs its original interior cylinder owner")
    if algebraic:
        from .r4_algebraic_plate import verify_algebraic_plate_joint

        if (len(algebraic)!=1 or plate_ports!=1 or proof.section_group is not None
                or owners!=tuple(sorted((proof.cylinder_face_id,proof.plane_face_id)))):
            raise GeometryError("algebraic plate joint needs its one original ruling and plate port")
        port, = algebraic
        station,ruling = proof.endpoint_stations[port],proof.endpoint_stations[1-port]
        _id(station.plate_side.edge_id)
        _digest(station.plate_side.station_binding)
        if (any(value is not None for value in
                (station.native_parameter,station.ray,station.authored_point,station.ruling))
                or ruling.ruling is None or ruling.authored_point!=points[1-port]):
            raise GeometryError("algebraic plate joint has inconsistent finite endpoint stations")
        worlds = verify_algebraic_plate_joint(model,edge,proof,port)
        if (any(value not in box for value,box in zip(points[1-port],worlds[1-port],strict=True))
                or exact_vector(edge.curve.evaluate(port))!=points[port]):
            raise GeometryError("algebraic plate joint lost its certified endpoint witnesses")
    else:
        worlds = _verify_curve(proof,edge.curve,points)
    radius, height = exact_vector(proof.cylinder[3:5])
    # The cap event uses at most the owning cylinder's effective length.
    # Its diameter in each transverse axis and axial extent bound that reach.
    extent_bound = 4*radius+abs(height)
    if proof.tolerance > max(exact(model.tolerance.length), exact(model.tolerance.relative_length)*extent_bound):
        raise GeometryError("interior edge source tolerance exceeds the model's finite cylinder allowance")
    for station in proof.endpoint_stations:
        for anchor in (station.ruling,station.plate_side):
            if type(anchor) is RulingAnchor:
                _ruling_lineage(model,anchor)
    bindings = tuple(_owner_binding(model, owner, edge_id, proof, worlds) for owner in owners)
    if plate_ports==2:
        bindings = (definition_checksum((bindings[0],_partitioned_plate_binding(model,edge,proof))),)
    return InteriorEdge(edge_id, owners, vertices, points, bindings, definition_checksum(edge.curve), proof)


def validate_cap_section_group(records):
    first = records[0].provenance
    if (len(records)<2 or section_group_digest(record.vertex_points for record in records)!=first.section_group
            or any((record.provenance.cylinder,record.provenance.plane,record.provenance.section_group)
                   !=(first.cylinder,first.plane,first.section_group) for record in records)):
        raise GeometryError("partial plate section group is incomplete or has inconsistent sources")
    center,axis,_,_,_,_,sweep,_ = _source(first)
    spans = [tuple(_difference(point,center) for point in record.vertex_points) for record in records]
    # Each replayed arc follows the same sweep of a strict minor cylinder
    # sector. The oriented determinant orders all rays within this sector.
    for (start,end),(other_start,other_end) in combinations(spans,2):
        if (sweep*exact_dot(axis,exact_cross(end,other_start))<=0
                and sweep*exact_dot(axis,exact_cross(other_end,start))<=0):
            raise GeometryError("partial plate section group has overlapping or touching arcs")


def validate_interior_edges(model):
    """Reproduce exact source stations and detect broken incidence or rebound topology."""
    require_serial_interior_documents()
    expected, stations_by_vertex, vertices_by_station = {}, {}, {}
    from .r4_tangent_embedded import TangentGeneratorProvenance, validate_tangent_group

    skew_graphs, cap_groups, tangent_groups, cone_owners = {}, {}, {}, set()
    for key, record in model.interior_edges.items():
        if type(record) is not InteriorEdge or type(key) is not int or record.edge_id != key:
            raise GeometryError("interior edge lookup identity is corrupt")
        if record != bind_interior_edge(model, key, record.face_ids, record.provenance):
            raise GeometryError(f"interior edge {key} endpoint, curve or owner binding changed")
        proof = record.provenance
        if type(proof) is ConeGraphProvenance:
            cone_owners.update(record.face_ids)
        elif type(proof) is TangentGeneratorProvenance:
            tangent_groups.setdefault(proof.face_ids,[]).append(record)
        elif type(proof) is not CapEdgeProvenance:
            skew_graphs.setdefault(record.face_ids,[]).append(record)
        elif proof.section_group is not None:
            cap_groups.setdefault((proof.cylinder_face_id,proof.plane_face_id),[]).append(record)
        for face_id in record.face_ids:
            expected.setdefault(face_id, set()).add(key)
        for vertex, station in zip(record.vertex_ids, record.endpoint_station_keys, strict=True):
            if stations_by_vertex.setdefault(vertex, station) != station:
                raise GeometryError("one interior vertex is bound to distinct exact source stations")
            if vertices_by_station.setdefault(station, vertex) != vertex:
                raise GeometryError("one exact interior source station has multiple vertex IDs")
            if station[0] == "native" and any(
                vertex in (model.edges[edge].start, model.edges[edge].end) and model.faces_using_edge(edge)
                for edge in model.edges_using_vertex(vertex)
            ):
                raise GeometryError("a native interior endpoint reuses an authored boundary vertex ID")
    if any(len(expected[owner]) != 1 for owner in cone_owners):
        raise GeometryError("multiple interior traces require a common cylinder incidence certificate")
    if model._interior_face_edges != expected:
        raise GeometryError("interior edge reverse incidence is corrupt")
    for records in cap_groups.values():
        validate_cap_section_group(records)
    for faces,records in tangent_groups.items():
        validate_tangent_group(model,faces,records)
    if skew_graphs:
        from .r4_skew_incidence import validate_complete_graph
        for owners, records in skew_graphs.items():
            validate_complete_graph(model,owners,records)


def interior_edge_document(record):
    require_serial_interior_documents()
    def vectors(values):
        return [list(vector) for vector in values]

    def anchor_document(anchor):
        if type(anchor) is AlgebraicPlateAnchor:
            return {"edge_id": anchor.edge_id, "station_binding": anchor.station_binding}
        return {
            "edge_id": anchor.edge_id, "parameter": str(anchor.parameter),
            "start": [str(x) for x in anchor.start], "end": [str(x) for x in anchor.end],
        }

    proof = record.provenance
    if type(proof) is ConeGraphProvenance:
        return {
            "edge_id": record.edge_id, "face_ids": list(record.face_ids), "vertex_ids": list(record.vertex_ids),
            "vertex_points": [[str(x) for x in point] for point in record.vertex_points],
            "owner_bindings": list(record.owner_bindings), "curve_binding": record.curve_binding,
            "provenance": {"type": "cone_cylinder_graph", "cone_faces": list(proof.cone_faces),
                           "cap_edges": list(proof.cap_edges), "tolerance": str(proof.tolerance),
                           "endpoint_keys": list(proof.endpoint_keys)},
        }
    if type(proof) is not CapEdgeProvenance:
        from .r4_tangent_embedded import TangentGeneratorProvenance

        kind = {"type":"tangent_generator"} if type(proof) is TangentGeneratorProvenance else {"kind":"skew_cylinder"}
        return {
            "edge_id": record.edge_id, "face_ids": list(record.face_ids), "vertex_ids": list(record.vertex_ids),
            "vertex_points": [[str(x) for x in point] for point in record.vertex_points],
            "owner_bindings": list(record.owner_bindings), "curve_binding": record.curve_binding,
            "provenance": {**kind, "face_ids": list(proof.face_ids),
                           "tolerance": str(proof.tolerance), "endpoint_keys": list(proof.endpoint_keys)},
        }
    return {
        "edge_id": record.edge_id,
        "face_ids": list(record.face_ids),
        "vertex_ids": list(record.vertex_ids),
        "vertex_points": [[str(x) for x in point] for point in record.vertex_points],
        "owner_bindings": list(record.owner_bindings),
        "curve_binding": record.curve_binding,
        "provenance": {
            "cylinder_face_id": proof.cylinder_face_id,
            "plane_face_id": proof.plane_face_id,
            "cylinder": [*vectors(proof.cylinder[:3]), *proof.cylinder[3:]],
            "plane": vectors(proof.plane),
            "tolerance": str(proof.tolerance),
            "level": proof.level,
            **({"section_group": proof.section_group} if proof.section_group is not None else {}),
            "endpoints": [{
                "native_parameter": None if endpoint.native_parameter is None else str(endpoint.native_parameter),
                "ray": None if endpoint.ray is None else [str(x) for x in endpoint.ray],
                "authored_point": None if endpoint.authored_point is None else [str(x) for x in endpoint.authored_point],
                "ruling": None if endpoint.ruling is None else anchor_document(endpoint.ruling),
                **({"plate_side": anchor_document(endpoint.plate_side)} if endpoint.plate_side is not None else {}),
            } for endpoint in proof.endpoint_stations],
        },
    }


def _fields(raw, names):
    if type(raw) is not dict or set(raw) != set(names.split()):
        raise GeometryError("interior edge document has missing or unknown fields")
    return raw


def _list(raw, length=None):
    if type(raw) is not list or (length is not None and len(raw) != length):
        raise GeometryError("interior edge document has invalid dimensions")
    return raw


def _rational(raw):
    if type(raw) is not str:
        raise GeometryError("interior edge rational must be a canonical string")
    try:
        value = F(raw)
    except (ValueError, ZeroDivisionError) as error:
        raise GeometryError("interior edge rational is invalid") from error
    if str(value) != raw:
        raise GeometryError("interior edge rational is not canonical")
    return value


def _digest(raw):
    if type(raw) is not str or len(raw) != 64 or any(c not in "0123456789abcdef" for c in raw):
        raise GeometryError("interior edge binding is not a canonical digest")
    return raw


def _decode_interior_edge(raw):
    def decode_anchor(raw_anchor):
        _fields(raw_anchor, "edge_id parameter start end")
        return RulingAnchor(_id(raw_anchor["edge_id"]), _rational(raw_anchor["parameter"]),
                            tuple(map(_rational, _list(raw_anchor["start"], 3))),
                            tuple(map(_rational, _list(raw_anchor["end"], 3))))

    def decode_plate_side(raw_anchor):
        if type(raw_anchor) is dict and "station_binding" in raw_anchor:
            _fields(raw_anchor, "edge_id station_binding")
            return AlgebraicPlateAnchor(_id(raw_anchor["edge_id"]),_digest(raw_anchor["station_binding"]))
        return decode_anchor(raw_anchor)

    _fields(raw, "edge_id face_ids vertex_ids vertex_points owner_bindings curve_binding provenance")
    if type(raw["provenance"]) is dict and raw["provenance"].get("type") == "cone_cylinder_graph":
        source = _fields(raw["provenance"],"type cone_faces cap_edges tolerance endpoint_keys")
        owners = tuple(map(_id,_list(raw["face_ids"],1)))
        faces = tuple(map(_id,_list(source["cone_faces"],2)))
        if faces[0] >= faces[1] or owners[0] in faces:
            raise GeometryError("cone graph owners must be distinct and cone child IDs sorted")
        proof = ConeGraphProvenance(faces,tuple(map(_id,_list(source["cap_edges"],2))),
                                    _rational(source["tolerance"]),
                                    tuple(map(_digest,_list(source["endpoint_keys"],2))))
        return InteriorEdge(_id(raw["edge_id"]),owners,tuple(map(_id,_list(raw["vertex_ids"],2))),
                            tuple(tuple(map(_rational,_list(point,3))) for point in _list(raw["vertex_points"],2)),
                            tuple(map(_digest,_list(raw["owner_bindings"],1))),_digest(raw["curve_binding"]),proof)
    if type(raw["provenance"]) is dict and raw["provenance"].get("type") == "tangent_generator":
        from .r4_tangent_embedded import TangentGeneratorProvenance
        source = _fields(raw["provenance"],"type face_ids tolerance endpoint_keys")
        owners = tuple(map(_id,_list(raw["face_ids"])))
        if not owners or len(owners)>2 or owners!=tuple(sorted(set(owners))):
            raise GeometryError("interior tangent owners must be distinct and sorted")
        proof = TangentGeneratorProvenance(tuple(map(_id,_list(source["face_ids"],2))),
                                           _rational(source["tolerance"]),
                                           tuple(map(_digest,_list(source["endpoint_keys"],2))))
        return InteriorEdge(_id(raw["edge_id"]),owners,tuple(map(_id,_list(raw["vertex_ids"],2))),
                            tuple(tuple(map(_rational,_list(p,3))) for p in _list(raw["vertex_points"],2)),
                            tuple(map(_digest,_list(raw["owner_bindings"],len(owners)))),_digest(raw["curve_binding"]),proof)
    if isinstance(raw["provenance"],dict) and raw["provenance"].get("kind") == "skew_cylinder":
        from .r4_skew_incidence import SkewEdgeProvenance
        source = _fields(raw["provenance"],"kind face_ids tolerance endpoint_keys")
        owners = tuple(map(_id,_list(raw["face_ids"],2)))
        proof = SkewEdgeProvenance(tuple(map(_id,_list(source["face_ids"],2))),
                                   _rational(source["tolerance"]),
                                   tuple(map(_digest,_list(source["endpoint_keys"],2))))
        if owners != proof.face_ids or owners[0] >= owners[1]:
            raise GeometryError("skew interior owners must be distinct, sorted and source-bound")
        return InteriorEdge(_id(raw["edge_id"]),owners,tuple(map(_id,_list(raw["vertex_ids"],2))),
                            tuple(tuple(map(_rational,_list(point,3))) for point in _list(raw["vertex_points"],2)),
                            tuple(map(_digest,_list(raw["owner_bindings"],2))),_digest(raw["curve_binding"]),proof)
    fields = "cylinder_face_id plane_face_id cylinder plane tolerance level endpoints"
    payload = raw["provenance"]
    has_group = type(payload) is dict and "section_group" in payload
    _fields(payload, fields + " section_group" if has_group else fields)
    cylinder = _list(payload["cylinder"], 7)
    source = (*(tuple(_list(v, 3)) for v in cylinder[:3]), *cylinder[3:])
    plane = tuple(tuple(_list(v, 3)) for v in _list(payload["plane"], 3))
    endpoints = []
    for station in _list(payload["endpoints"], 2):
        fields = "native_parameter ray authored_point ruling"
        has_plate_side = type(station) is dict and "plate_side" in station
        _fields(station, fields + " plate_side" if has_plate_side else fields)
        native, ray, point = station["native_parameter"], station["ray"], station["authored_point"]
        raw_anchor = station["ruling"]
        endpoints.append(CapStation(None if native is None else _rational(native),
                                    None if ray is None else tuple(map(_rational, _list(ray, 2))),
                                    None if point is None else tuple(map(_rational, _list(point, 3))),
                                    None if raw_anchor is None else decode_anchor(raw_anchor),
                                    decode_plate_side(station["plate_side"]) if has_plate_side else None))
    proof = CapEdgeProvenance(_id(payload["cylinder_face_id"]), _id(payload["plane_face_id"]), source, plane,
                             _rational(payload["tolerance"]), payload["level"], tuple(endpoints),
                             _digest(payload["section_group"]) if has_group else None)
    owners = tuple(map(_id, _list(raw["face_ids"])))
    if not owners or tuple(sorted(set(owners))) != owners:
        raise GeometryError("interior edge owners must be unique and sorted")
    return InteriorEdge(_id(raw["edge_id"]), owners, tuple(map(_id, _list(raw["vertex_ids"], 2))),
                        tuple(tuple(map(_rational, _list(p, 3))) for p in _list(raw["vertex_points"], 2)),
                        tuple(map(_digest, _list(raw["owner_bindings"], len(owners)))),
                        _digest(raw["curve_binding"]), proof)


def decode_interior_edges(model, raw):
    require_serial_interior_documents()
    records = tuple(_decode_interior_edge(item) for item in _list(raw))
    identifiers = tuple(record.edge_id for record in records)
    if not records or tuple(sorted(set(identifiers))) != identifiers:
        raise GeometryError("interior edge records must be nonempty and strictly ordered")
    model._interior_edges.update((record.edge_id, record) for record in records)
    model._rebuild_interior_incidence()
