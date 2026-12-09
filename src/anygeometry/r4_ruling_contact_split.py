"""Exact shared straight partitions for finite coincident cylinder rulings."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass

from .curves import Straight
from .errors import GeometryError
from .exact_predicates import exact_dot, exact_vector
from .line_ranges import LineRange
from .r4_coincident_cylinders import CoincidentBoundaryContact
from .r4_trim_membership import TrimMembershipRefusal, _coordinates, exact_ray, trim_membership_enabled


@dataclass(frozen=True, slots=True)
class RulingPiece:
    start: int
    end: int
    curve: LineRange


@dataclass(frozen=True, slots=True)
class RulingReplacement:
    face_id: int
    source_edge: int
    increasing: bool
    pieces: tuple[RulingPiece, ...]


@dataclass(frozen=True, slots=True)
class CoincidentRulingSplit:
    face_ids: tuple[int, int]
    shared: tuple[RulingPiece, ...]
    replacements: tuple[RulingReplacement, ...]
    world_tolerance: float
    source_vertices: tuple[int, ...]
    aliases: tuple[tuple[int, int], ...]
    retained: tuple[tuple[int, bool] | None, ...]

    def incident(self, model):
        return all(
            replacement.face_id in model.faces
            and any(use.edge == replacement.source_edge for loop in (model.faces[replacement.face_id].loop,*model.faces[replacement.face_id].holes) for use in loop)
            for replacement in self.replacements
        ) and all(
            entry is None or (entry[0] in model.edges and
                              set(model.faces_using_edge(entry[0])).issubset(self.face_ids))
            for entry in self.retained
        )


def is_ruling_split(value):
    if not trim_membership_enabled():
        return False
    return type(value) is CoincidentRulingSplit


def _sources(model, face_id, frame, ray, low, high, check):
    sources = []
    for use in model.faces[face_id].loop:
        check()
        edge = model.edges[use.edge]
        if type(edge.curve) not in (Straight, LineRange):
            continue
        vertices = (edge.start, edge.end)
        world = tuple(exact_vector(model.vertex_position(v)) for v in vertices)
        ports = tuple(_coordinates(point, frame.origin, frame.frame) for point in world)
        if not all(
            (x or y) and x*x + y*y == frame.radius**2 and exact_ray(x, y) == ray
            for x, y, _ in ports
        ):
            continue
        s, t = (port[2] for port in ports)
        if max(min(s, t), low) >= min(max(s, t), high):
            continue
        if type(edge.curve) is LineRange and tuple(edge.curve.exact_point(i) for i in (0, 1)) != world:
            raise TrimMembershipRefusal(face_id, "coincident_ruling", "retained edge differs from its source ports")
        sources.append((edge.id, tuple(sorted(zip((s, t), vertices, strict=True))), s < t))
    if not _covers(sources,low,high):
        raise TrimMembershipRefusal(face_id,"coincident_ruling","source rulings do not cover the overlap exactly")
    return sources


def _covers(sources, low, high):
    previous = low
    for _,((start,_),(end,_)),_ in sorted(sources,key=lambda source: source[1]):
        if max(start,low)!=previous:
            return False
        previous = min(end,high)
    return previous==high


def _line_sources(model, face, line, intervals, check):
    result = []
    for loop in (face.loop,*face.holes):
        for use in loop:
            check()
            edge = model.edges[use.edge]
            if type(edge.curve) not in (Straight,LineRange):
                continue
            ids = edge.start,edge.end
            points = tuple(exact_vector(model.vertex_position(vertex)) for vertex in ids)
            parameters = tuple(exact_dot(tuple(p-a for p,a in zip(point,line.anchor,strict=True)),line.direction)
                               /line.squared_speed() for point in points)
            if parameters[0]==parameters[1] or tuple(line.at(value) for value in parameters)!=points:
                continue
            ports = tuple(sorted(zip(parameters,ids,strict=True)))
            low,high = (row[0] for row in ports)
            if not any(max(low,begin)<min(high,end) for begin,end in intervals):
                continue
            if type(edge.curve) is LineRange and tuple(edge.curve.exact_point(i) for i in (0,1))!=points:
                raise TrimMembershipRefusal(face.id,"coincident_ruling","retained edge differs from its source ports")
            result.append((edge.id,ports,parameters[0]<parameters[1]))
    for low,high in intervals:
        if not _covers([row for row in result if max(row[1][0][0],low)<min(row[1][1][0],high)],low,high):
            return None
    return result


def _require_editable(model, edge, face):
    if (set(model.faces_using_edge(edge)) != {face} or model.members_using_edge(edge)
            or model._source_attachments.get(("edge", edge))
            or model._target_attachments.get(("edge", edge))
            or model._orientation_members.get(("edge", edge))):
        raise TrimMembershipRefusal(face, "coincident_ruling", "source ruling requires an explicit use or attachment remap")


def plan_split(model, first, second, ray, low, high, tolerance, check):
    """Bind the exact overlap and both source complements in increasing axial order."""
    if not trim_membership_enabled():
        raise GeometryError("coincident ruling partitions require active R4 trim membership")
    faces = first.face_id,second.face_id
    sources = tuple(_sources(model,face,first,ray,low,high,check) for face in faces)
    return _plan_boundary_partitions(model,faces,sources,((low,high),),tolerance,check)


def plan_tangent_boundary_split(model, face_ids, generator, intervals, tolerance, check):
    """Publish positive tangent spans only when both owners prove boundary coverage."""
    if not trim_membership_enabled():
        raise GeometryError("tangent ruling partitions require active R4 trim membership")
    sources = tuple(_line_sources(model,model.faces[face_id],generator,intervals,check) for face_id in face_ids)
    if any(source is None for source in sources):
        return None
    return _plan_boundary_partitions(model,face_ids,sources,intervals,tolerance,check)


def _plan_boundary_partitions(model, faces, sources, intervals, tolerance, check):
    groups = defaultdict(set)
    owners = defaultdict(set)
    spans = defaultdict(dict)
    source_rows = []
    for face,source in zip(faces,sources,strict=True):
        for edge,ports,increasing in source:
            (start, a), (end, b) = ports
            groups[start].add(a)
            groups[end].add(b)
            owners[edge].add(face)
            spans[start, end][edge] = increasing
            source_rows.append((face, edge, start, end, increasing))
    if any(boundary not in groups for interval in intervals for boundary in interval):
        raise TrimMembershipRefusal(faces[0],"coincident_ruling","overlap ends lack authored vertices")
    vertices = {height: min(ids) for height, ids in groups.items()}
    aliases = tuple(sorted((v, vertices[height]) for height, ids in groups.items()
                           for v in ids if v != vertices[height]))
    if any(exact_vector(model.vertex_position(a)) != exact_vector(model.vertex_position(b)) for a, b in aliases):
        raise TrimMembershipRefusal(faces[0], "coincident_ruling", "equal axial ports have unequal source positions")

    def piece(start, end):
        a, b = vertices[start], vertices[end]
        curve = LineRange(tuple(model.vertex_position(a)), tuple(model.vertex_position(b)))
        return RulingPiece(a, b, curve)

    sorted_heights = sorted(groups)
    cuts = [sorted_heights[bisect_left(sorted_heights,low):bisect_right(sorted_heights,high)]
            for low,high in intervals]
    breaks = [height for source in cuts for height in source]
    shared, retained = {}, {}
    for start,end in (pair for source in cuts for pair in zip(source,source[1:])):
        check()
        complete = spans[start, end]
        edge = min(complete, key=lambda edge: (-len(owners[edge]), edge), default=None)
        already_shared = edge is not None and owners[edge] == set(faces)
        if not already_shared and end-start <= tolerance:
            raise TrimMembershipRefusal(faces[0], "coincident_ruling", "elementary overlap reaches the pair tolerance")
        if edge is not None:
            if already_shared:
                if set(model.faces_using_edge(edge)) != set(faces):
                    raise TrimMembershipRefusal(faces[0], "coincident_ruling", "shared source ruling has another owner")
            else:
                _require_editable(model, edge, next(iter(owners[edge])))
            retained[start, end] = edge, complete[edge]
        else:
            retained[start, end] = None
        shared[start, end] = piece(start, end)

    retained_ids = {row[0] for row in retained.values() if row is not None}
    replacements = []
    for face, edge, start, end, increasing in source_rows:
        check()
        if edge in retained_ids:
            continue
        _require_editable(model, edge, face)
        stations = (start, *breaks[bisect_right(breaks, start):bisect_left(breaks, end)], end)
        parts = []
        for a, b in zip(stations, stations[1:]):
            if b-a <= tolerance:
                raise TrimMembershipRefusal(face, "coincident_ruling", "ruling remainder reaches the pair tolerance")
            parts.append(shared[a, b] if (a,b) in shared else piece(a,b))
        replacements.append(RulingReplacement(face, edge, increasing, tuple(parts)))
    if len(shared) == 1 and not replacements and not aliases:
        edge, _ = next(iter(retained.values()))
        return CoincidentBoundaryContact(faces, "edge", edge, float(tolerance))
    return CoincidentRulingSplit(
        faces, tuple(shared.values()), tuple(replacements), float(tolerance),
        tuple(sorted({v for ids in groups.values() for v in ids})), aliases, tuple(retained.values()),
    )


def apply_ruling_split(model, contact, check, edge_preimage_draft):
    """Publish the shared ruling chain while retaining existing source intervals."""
    if not trim_membership_enabled():
        raise GeometryError("coincident ruling partitions require active R4 trim membership")
    from .r4_cap_contact_split import _apply_boundary_splits

    installed = {piece: entry for piece, entry in zip(contact.shared, contact.retained, strict=True)
                 if entry is not None}
    _apply_boundary_splits(model, contact.replacements, check, edge_preimage_draft, installed)
    shared = tuple(installed[piece][0] for piece in contact.shared)
    if any(set(model.faces_using_edge(edge)) != set(contact.face_ids) for edge in shared):
        raise TrimMembershipRefusal(contact.face_ids[0], "coincident_ruling", "shared ruling installation lost an owner")
    return shared
