"""Source-bound shared cap partitions for coincident cylinder owners."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .curves import Arc
from .entities import EntityRef, OrientedEdge
from .errors import GeometryError
from .exact_predicates import exact_cross, exact_dot, exact_vector
from .rational_conic_span import RationalConicSpan
from .r4_trim_membership import TrimMembershipRefusal, _coordinates, _det, exact_ray, trim_membership_enabled


@dataclass(frozen=True, slots=True)
class CapPiece:
    start: int
    end: int
    curve: RationalConicSpan


@dataclass(frozen=True, slots=True)
class CapReplacement:
    face_id: int
    source_edge: int
    increasing: bool
    pieces: tuple[CapPiece, ...]


@dataclass(frozen=True, slots=True)
class CoincidentCapSplit:
    face_ids: tuple[int, int]
    shared: CapPiece
    replacements: tuple[CapReplacement, CapReplacement]
    world_tolerance: float

    def incident(self, model):
        return all(
            replacement.face_id in model.faces and any(
                use.edge == replacement.source_edge for use in model.faces[replacement.face_id].loop
            ) for replacement in self.replacements
        )


def _contains(sides, ray):
    return _det(sides[0], ray) >= 0 and _det(ray, sides[1]) >= 0


def _source_cap(model, face, frame, height, shared):
    choices = []
    for use in model.faces[face].loop:
        edge = model.edges[use.edge]
        if type(edge.curve) is not Arc:
            continue
        vertices = (edge.start, edge.end)
        points = tuple(_coordinates(model.vertex_position(v), frame.origin, frame.frame) for v in vertices)
        if any(z != height for _,_,z in points):
            continue
        rays = tuple(exact_ray(x, y) for x,y,_ in points)
        increasing = _det(*rays) > 0
        sides = rays if increasing else rays[::-1]
        if all(_contains(sides, ray) for ray in shared):
            choices.append((edge, sides, vertices if increasing else vertices[::-1], increasing))
    if len(choices) != 1:
        raise TrimMembershipRefusal(face, "coincident_cap_split", "shared interval needs one bound source cap")
    return choices[0]


def _piece(model, cylinder, height, start, end):
    axis = cylinder.frame[2]
    center = tuple(o+height*z for o,z in zip(cylinder.origin, axis, strict=True))
    positions = tuple(exact_vector(model.vertex_position(vertex)) for vertex in (start,end))
    u, q = (tuple(p-c for p,c in zip(row, center, strict=True)) for row in positions)
    v = exact_cross(axis, u)
    denominator = cylinder.radius**2+exact_dot(u,q)
    if denominator <= 0 or exact_dot(v,q) <= 0:
        raise TrimMembershipRefusal(cylinder.face_id, "coincident_cap_split", "invalid minor cap interval")
    curve = RationalConicSpan(center, u, v, (0, exact_dot(v,q)/denominator))
    if tuple(curve.exact_point(t) for t in (0,1)) != positions:
        raise TrimMembershipRefusal(cylinder.face_id, "coincident_cap_split", "cap ports disagree with their carrier")
    return CapPiece(start, end, curve)


def plan_split(model, first, second, height, shared_rays, tolerance):
    """Bind the entire positive cap overlap, including both owners' remainders."""
    from .r4_coincident_cylinders import _chord_exceeds

    rays = tuple(shared_rays)
    if _det(*rays) < 0:
        rays = rays[::-1]
    faces = (first.face_id, second.face_id)
    sources = tuple(_source_cap(model, face, first, height, rays) for face in faces)
    vertices = {}
    for face, (edge, sides, ports, _increasing) in zip(faces, sources, strict=True):
        if (set(model.faces_using_edge(edge.id)) != {face} or model.members_using_edge(edge.id)
                or model._source_attachments.get(("edge", edge.id))
                or model._target_attachments.get(("edge", edge.id))):
            raise TrimMembershipRefusal(face, "coincident_cap_split", "source cap needs an explicit incident-owner or attachment remap")
        for ray, vertex in zip(sides, ports, strict=True):
            if vertices.setdefault(ray, vertex) != vertex:
                raise TrimMembershipRefusal(face, "coincident_cap_split", "one cap port has distinct authored vertex identities")
    shared = _piece(model, first, height, *(vertices[ray] for ray in rays))
    replacements = []
    for face, (edge, sides, _, increasing) in zip(faces, sources, strict=True):
        breaks = tuple(dict.fromkeys((sides[0], *rays, sides[1])))
        pieces = []
        for low, high in zip(breaks, breaks[1:]):
            if not _chord_exceeds(low, high, first.radius, tolerance):
                raise TrimMembershipRefusal(face, "coincident_cap_split", "cap remainder reaches the pair tolerance")
            if (low, high) == rays:
                pieces.append(shared)
            else:
                pieces.append(_piece(model, first, height, vertices[low], vertices[high]))
        replacements.append(CapReplacement(face, edge.id, increasing, tuple(pieces)))
    return CoincidentCapSplit(faces, shared, tuple(replacements), float(tolerance))


def _replace_boundary_occurrences(model, face, old_edge, index, children, check, *, loop_id=0):
    """Transfer original per-face-use data onto the exact replacement edge uses."""
    if not trim_membership_enabled():
        raise GeometryError("coincident boundary occurrence remapping requires active R4 trim membership")
    previous = tuple(model.coedges[key] for key in model.coedges_using_edge(old_edge))
    model._put_entity("face", face)
    expected = tuple(item.edge for item in children)
    for original in previous:
        check()
        face_use = model.face_uses[original.face_use_id]
        descendants = face_use.loops[loop_id][index:index+len(expected)]
        if tuple(model.coedges[key].edge_id for key in descendants) != expected:
            raise GeometryError("coincident boundary occurrence order changed during remapping")
        for key in descendants:
            model._put_structural("coedge", replace(model.coedges[key], metadata=original.metadata))
        old = ("coedge", original.id)
        keys = tuple(("coedge", key) for key in descendants)
        model._record_structural_replacement(old, keys)


def _apply_boundary_splits(model, replacements, check, edge_preimage_draft, installed):
    """Install each directed source partition using a shared piece inventory."""
    retained = {edge for edge, _ in installed.values()}
    for replacement in replacements:
        check()
        old = model.edges[replacement.source_edge]
        if old.id in retained:
            continue
        children = []
        for piece in replacement.pieces:
            check()
            if piece not in installed:
                installed[piece] = model.add_curve(piece.start, piece.end, piece.curve), True
            children.append(installed[piece])
        parent_forward = tuple(OrientedEdge(edge, forward == replacement.increasing)
                               for edge, forward in (children if replacement.increasing else children[::-1]))
        face = model.faces[replacement.face_id]
        loops = (face.loop,*face.holes)
        loop_id,index = next((number,i) for number,loop in enumerate(loops)
                             for i,use in enumerate(loop) if use.edge==old.id)
        original = loops[loop_id]
        children_at_use = parent_forward if original[index].forward else tuple(
            OrientedEdge(use.edge, not use.forward) for use in parent_forward[::-1])
        updated = original[:index]+children_at_use+original[index+1:]
        if loop_id==0:
            corners = tuple(corner+(len(children)-1 if corner > index else 0) for corner in face.corners)
            changed = replace(face,loop=updated,corners=corners)
        else:
            changed = replace(face,holes=face.holes[:loop_id-1]+(updated,)+face.holes[loop_id:])
        _replace_boundary_occurrences(model,changed,old.id,index,children_at_use,check,loop_id=loop_id)
        model._delete_entity("edge", old.id)
        model.record_replacement(EntityRef("edge", old.id),
                                 tuple(EntityRef("edge", use.edge) for use in parent_forward))
        if type(old.curve) is Arc:
            model._retire_unreferenced_owned_control(old.curve.via_vertex)
        if edge_preimage_draft is not None:
            from .edge_subcurve_preimages import _drop_edge_subcurve_records
            new_children = tuple(edge for edge, _ in children if edge not in retained)
            _drop_edge_subcurve_records(edge_preimage_draft, (old.id, *new_children))


def apply_split(model, contact, check, edge_preimage_draft):
    """Publish one exact shared cap edge in the enclosing model transaction."""
    installed = {}
    _apply_boundary_splits(model, contact.replacements, check, edge_preimage_draft, installed)
    shared_edge, _ = installed[contact.shared]
    if set(model.faces_using_edge(shared_edge)) != set(contact.face_ids):
        raise TrimMembershipRefusal(contact.face_ids[0], "coincident_cap_split", "shared boundary installation lost an owner")
    return shared_edge
