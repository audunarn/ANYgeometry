"""Openings that cross an edge of a flat plate (owner, 2026-12-30).

:func:`cut_over_edge` cuts the part of closed outlines that lies on the plate. ``sketch_cut.apply_sketch_cut`` calls it only
when an outline does not lie wholly inside; an outline inside is a hole and never comes here.

* **Pieces.** The planner's arrangement (``arrange_material``) of the plate and the outlines gives the cells. A cell is in an
  outline or not: that is asked at the middle of each of its edges that is not on an outline, and all must agree. Where one
  cell is left, the plate keeps its number; several cells replace it and take over its properties through lineage.
* **Edges.** An edge of the plate, or of a hole in it, is split where an outline crosses it. A plate and a member on that edge
  stay, and get the points. A part of the edge in the opening is tagged ``cut_opening_edge``, also where another plate still uses it. The
  outlines are not changed: a whole line of an outline is used as it is, a cut-off part of one becomes a line of its own.
* **Sheets.** A sheet hangs together, so each part of one that the opening cuts loose becomes a sheet of its own in the same
  Part, with the same name and rules. A declared joint of sheets stays on the parts of its edge where two sheets are left.
* **Refused by name.** Curves other than lines and circular arcs; an outline that cuts nothing or leaves nothing; plate that
  hangs together in a single point; outlines that meet or hold each other.
* **Checked after it.** The pieces and the part cut away together have the area of the plate; every piece passes the test for
  loops that ``sketch_cut`` makes of a hole (``_require_clear_loops``); no piece is turned over.

:func:`require_holes_on_plate` is the test of ``trim_face`` and ``punch_hole``: a finished hole may not reach over the
outline of a flat plate.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .arrangement_geometry import LinePath, curve_junctions, freeze_edge, point_parameters
from .curves import Arc, Straight
from .entities import EntityRef, OrientedEdge
from .errors import GeometryError
from .material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from .planar_area import planar_loop_area
from .structural import AttachmentTargetKind, ConnectivityPolicy, JunctionKind
from .surfaces import Plane

#: Tag of a part of an edge of a cut plate that lies in the opening. Another plate may still use it.
LOOSE_EDGE_TAG = "cut_opening_edge"


def oriented_path(model, use):
    curve = freeze_edge(model, use.edge)
    return ArrangementPath(curve if use.forward else curve.subcurve(1., 0.), use.edge)


def _lines_and_arcs(model, loops):
    return all(isinstance(model.edges[use.edge].curve, (Straight, Arc)) for loop in loops for use in loop)


def _on(curve, point, tolerance):
    return bool(point_parameters(curve, point, tolerance=tolerance))


def _distance(curve, point):
    """From a point to a straight line or a circular arc in its plane."""
    ends = [float(np.linalg.norm(np.subtract(point, curve.evaluate(t)))) for t in (0., 1.)]
    if isinstance(curve, LinePath):
        start, along = np.asarray(curve.evaluate(0.)), np.subtract(curve.evaluate(1.), curve.evaluate(0.))
        t = float(np.dot(np.subtract(point, start), along)/np.dot(along, along))
        return min(ends) if not 0. < t < 1. else float(np.linalg.norm(np.subtract(point, start+t*along)))
    outward, radius = np.subtract(point, curve.center), float(np.linalg.norm(np.subtract(curve.evaluate(0.), curve.center)))
    far = float(np.linalg.norm(outward))
    if far == 0.:
        return radius
    nearest = np.asarray(curve.center)+outward*(radius/far)
    return min(*ends, abs(far-radius)) if _on(curve, nearest, 1e-9*radius) else min(ends)


def _same_line(first, second, tolerance):
    """Two curves with a part in common lie on one line or one circle."""
    if isinstance(first, LinePath) or isinstance(second, LinePath):
        return isinstance(first, LinePath) and isinstance(second, LinePath)
    return float(np.linalg.norm(np.subtract(first.center, second.center))) <= 1e3*tolerance


def _loop_area(support, loop, tolerance):
    scale = float(np.linalg.norm(np.cross(support.u_vector, support.v_vector)))
    return planar_loop_area(support, loop, tolerance)*scale


def _face_area(domain, tolerance):
    outer, *holes = (abs(_loop_area(domain.support, loop, tolerance)) for loop in domain.boundaries)
    return outer-sum(holes)


class _Cells:
    """The cells of a plate and its outlines, and which outline each of them lies in."""

    def __init__(self, model, face_id, outlines, plane, tolerance):
        from .sketch_cut import _clear_paths
        self.domain = MaterialDomain.from_model(model, face_id)
        self.tolerance = tolerance
        self.rings = tuple(tuple(oriented_path(model, use) for use in outline) for outline in outlines)
        self.plane = plane
        self.outlines = MaterialDomain(0, Plane(plane.origin, plane.x_axis, plane.y_axis), self.rings)
        _clear_paths(self.rings, model.tolerance.length)
        for i, ring in enumerate(self.rings):
            if any(self._in_ring(j, ring[0].curve.evaluate(0.)) for j in range(len(self.rings)) if j != i):
                raise GeometryError("an opening lies in another opening of the same cut")
        try:
            self.arrangement = arrange_material(self.domain, [
                ArrangementPath(freeze_edge(model, use.edge), use.edge) for outline in outlines for use in outline],
                tolerance=tolerance)
        except GeometryError as error:
            raise GeometryError(f"the plate can't be divided along the opening: {error}") from error
        self.paths = self.arrangement.paths
        self._refuse_touching()
        self.kept, self.cut = [], {}
        for cell in self.arrangement.cells:
            owner = self._owner(cell)
            if owner is None:
                self.kept.append(cell)
            else:
                self.cut.setdefault(owner, []).append(cell)
        missing = set(range(len(self.rings)))-set(self.cut)
        if missing:
            raise GeometryError("the opening does not cut any of the plate" if len(self.rings) == 1 else
                                f"opening {min(missing)+1} of the cut does not cut any of the plate")
        if not self.kept:
            raise GeometryError("the opening covers the whole plate")

    def _refuse_touching(self):
        """A round line that touches an edge is together with it for a length of about the root of the tolerance."""
        plate = [path.curve for loop in self.domain.boundaries for path in loop]
        drawn = [path.curve for ring in self.rings for path in ring]
        for path in self.paths:
            middle = path.curve.evaluate(.5)
            on = [[curve for curve in curves if _on(curve, middle, self.tolerance)] for curves in (plate, drawn)]
            if any(not _same_line(a, b, self.tolerance) for a in on[0] for b in on[1]):
                raise GeometryError("the opening touches an edge of the plate in a point, or runs out along it")

    def _in_ring(self, index, point):
        return self.outlines.contains_loop(self.rings[index], self.plane.local(point), self.tolerance, boundary=False)

    def _owner(self, cell):
        """The outline that holds the cell, or None."""
        owners, touched = set(), set()
        for index, _forward in (*cell.outer, *(item for hole in cell.holes for item in hole)):
            middle = self.paths[index].curve.evaluate(.5)
            on = {i for i, ring in enumerate(self.rings) if any(_on(path.curve, middle, self.tolerance) for path in ring)}
            touched |= on
            if not on:
                inside = [i for i in range(len(self.rings)) if self._in_ring(i, middle)]
                owners.add(inside[0] if inside else None)
        if not owners and len(touched) == 1:
            # Every edge lies on one outline, so the cell is all that this outline holds.
            index, = touched
            extent = sum(float(np.linalg.norm(np.subtract(*path.curve.bounds()))) for path in self.rings[index])
            whole = abs(_loop_area(self.outlines.support, self.rings[index], self.tolerance))
            if abs(self.area(cell)-whole) <= 4*self.tolerance*extent:
                return index
        if len(owners) != 1:
            raise GeometryError("a piece of the plate is not decided to be in or outside the opening")
        return owners.pop()

    def area(self, cell):
        def curve(index, forward):
            stored = self.paths[index].curve
            return ArrangementPath(stored if forward else stored.subcurve(1., 0.))
        outer, *holes = (abs(_loop_area(self.domain.support, [curve(*item) for item in loop], self.tolerance))
                         for loop in (cell.outer, *cell.holes))
        return outer-sum(holes)


def _split(model, edge_id, points, tolerance):
    """Split an edge at points on it; the parts in the direction of the edge."""
    from .edge_attachment_remapping import split_edge_attachments
    original = freeze_edge(model, edge_id)
    ends = original.evaluate(0.), original.evaluate(1.)
    stations = []
    for parameter in sorted({t for point in points for t in point_parameters(original, point, tolerance=tolerance)}):
        point = original.evaluate(parameter)
        known = (*ends, *stations[-1:])
        if min(float(np.linalg.norm(point-other)) for other in known) > tolerance:
            stations.append(point)
    parts, current = [], edge_id
    for point in stations:
        parameter = point_parameters(freeze_edge(model, current), point, tolerance=tolerance)
        if len(parameter) != 1:
            raise GeometryError("the opening crosses an edge of the plate at a place that is not unique")
        _vertex, (left, current) = split_edge_attachments(model, current, parameter[0])
        parts.append(left)
    return (*parts, current)


class _Publisher:
    """The edges of the kept cells in the model."""

    def __init__(self, model, cells, plate_edges, outlines, tolerance):
        self.model, self.cells, self.tolerance = model, cells, tolerance
        stations = {edge: [] for edge in plate_edges}
        for path in cells.paths:
            if path.source_edge in stations:
                stations[path.source_edge].extend((path.curve.evaluate(0.), path.curve.evaluate(1.)))
        self.plate = tuple(part for edge, points in stations.items() for part in _split(model, edge, points, tolerance))
        self.sketch = tuple(use.edge for outline in outlines for use in outline)
        self.made = {}
        self.vertices = [tuple(dict.fromkeys(vertex for edge in edges for vertex in
                                            (model.edges[edge].start, model.edges[edge].end)))
                         for edges in (self.plate, self.sketch)]

    def _vertex(self, point):
        for known in self.vertices:                                 # the plate's own first
            distance, vertex = min((float(np.linalg.norm(self.model.vertex_position(item)-point)), item) for item in known)
            if distance <= self.tolerance:
                return vertex
        raise GeometryError("the opening ends at a place without a vertex")

    def edge(self, index, forward):
        model, curve = self.model, self.cells.paths[index].curve
        ends = self._vertex(curve.evaluate(0.)), self._vertex(curve.evaluate(1.))
        if ends[0] == ends[1]:
            raise GeometryError("a part of the opening is shorter than the length tolerance")
        found = self.made.get(index)
        if found is None:
            middle = curve.evaluate(.5)
            found = next((edge for edge in (*self.plate, *self.sketch)
                          if {model.edges[edge].start, model.edges[edge].end} == set(ends)
                          and _on(freeze_edge(model, edge), middle, self.tolerance)), None)
            if found is None and isinstance(curve, LinePath):
                found = model.add_line(*ends)
            elif found is None:
                via = model.add_point(*middle)
                model.mark_construction_vertices((via,))
                found = model.add_arc(ends[0], via, ends[1])
            self.made[index] = found
        return OrientedEdge(found, model.edges[found].start == ends[0 if forward else 1])

    def loops(self, cell):
        made = []
        for loop in (cell.outer, *cell.holes):
            uses = tuple(self.edge(*item) for item in loop)
            if self.cells.arrangement.orientation < 0:
                uses = tuple(OrientedEdge(use.edge, not use.forward) for use in reversed(uses))
            made.append(uses)
        return made

    def three_edges(self, loop):
        """A face loop has three edges or more: split a line of the opening, never one that another plate can use."""
        from .sketch_cut import _with_three_edges
        if len(loop) != 2:
            return loop
        return _with_three_edges(self.model, loop, tuple(use for use in loop if use.edge not in self.plate))


def _place(cells, uses, cell):
    """Where a piece first meets the outline of the plate: the order of the pieces."""
    found = []
    for index, _forward in cell.outer:
        path = cells.paths[index]
        if path.source_edge in uses:
            loop, position, path_of = uses[path.source_edge]
            at = [t for end in (0., 1.) for t in point_parameters(path_of, path.curve.evaluate(end), tolerance=cells.tolerance)]
            found.append((loop, position, min(at, default=0.)))
    return min(found, default=(len(uses), 0, 0.))


def lines_beside(curves, lines, tolerance):
    """``{name: place}``: the lines of an opening that the edges of a piece lie on, and where on the line that begins."""
    found = {}
    for curve in curves:
        middle = curve.evaluate(.5)
        for name, line in lines.items():
            if _on(line, middle, tolerance):
                at = [t for end in (0., 1.) for t in point_parameters(line, curve.evaluate(end), tolerance=tolerance)]
                found[name] = min(found.get(name, 1.), *at, *point_parameters(line, middle, tolerance=tolerance))
    return found


def cut_over_edge(model, face_id, outlines, plane, _require_clear_loops, mark=None):
    """Cut closed outlines that meet an edge of the plate, in the caller's transaction.

    The pieces that are left, for each the lines of the outlines beside it (``lines_beside``, by edge), and the plate's own
    outline beside them (``PlateSides``, by the number of the piece).  ``mark``: the tag of this cut for the parts of the plate's
    edges in its openings, beside the common one.
    """
    from ._cut_lineage import PlateSides, outline_part
    from .attachment_remapping import capture_face_attachments, remap_face_attachments
    from .batch_intersections import _child_support, _face_arrangement_tolerance
    face = model.faces[face_id]
    stored = (face.loop, *face.holes)
    if not _lines_and_arcs(model, (*stored, *outlines)):
        raise GeometryError("an opening that meets an edge of the plate is cut for lines and circular arcs only")
    if model.interior_edges_for_face(face_id):
        raise GeometryError("the opening meets an edge of a plate with lines of a connection inside")
    tolerance = _face_arrangement_tolerance(model, MaterialDomain.from_model(model, face_id))
    cells = _Cells(model, face_id, outlines, plane, tolerance)
    plate_corners = [[tuple(map(float, model.vertex_position(model.oriented_start_vertex(use)))) for use in loop] for loop in stored]
    whole = _face_area(cells.domain, tolerance)
    left = whole-sum(cells.area(cell) for items in cells.cut.values() for cell in items)
    uses = {use.edge: (number, position, oriented_path(model, use).curve)
            for number, loop in enumerate(stored) for position, use in enumerate(loop)}
    cells.kept.sort(key=lambda cell: _place(cells, uses, cell))
    lines = {use.edge: freeze_edge(model, use.edge) for outline in outlines for use in outline}
    attachments = capture_face_attachments(model, face_id, lambda: None)
    publisher = _Publisher(model, cells, tuple(uses), outlines, tolerance)
    face = model.faces[face_id]                                     # its edges are split now
    pieces = [publisher.loops(cell) for cell in cells.kept]
    starts = [model.oriented_start_vertex(use) for piece in pieces for loop in piece for use in loop]
    if len(set(starts)) != len(starts):
        raise GeometryError("the opening leaves plate that hangs together in a point, or touches an edge in a point")
    definition = replace(face, surface=cells.arrangement.support, parameterization=None)
    drafts = []
    for outer, *holes in pieces:
        outer, holes = publisher.three_edges(outer), tuple(publisher.three_edges(hole) for hole in holes)
        if {use.edge for use in outer} == {use.edge for use in face.loop}:
            drafts.append(replace(face, holes=holes))               # only holes changed: the outline stays as it is
            continue
        outer, support, parameterization, corners = _child_support(model, definition, outer, holes, tolerance)
        drafts.append(replace(definition, loop=outer, holes=holes, surface=support, parameterization=parameterization,
                              corners=corners if corners is not None and len(corners) == 4 else ()))
    if len(drafts) == 1:
        model._put_entity("face", drafts[0])
        children = (face_id,)
    else:
        model._delete_entity("face", face_id)
        children = []
        for draft in drafts:
            child = model.add_face_from_loop(draft.loop, draft.corners or None, surface=draft.surface)
            model._put_entity("face", replace(draft, id=child))
            children.append(child)
    if attachments:
        remap_face_attachments(model, face, children, attachments, lambda: None)
    if len(children) > 1:
        model.record_replacement(EntityRef("face", face_id), tuple(EntityRef("face", child) for child in children))
    renew_sheets(model, children)
    left_beside = {use.edge for child in children for loop in (model.faces[child].loop, *model.faces[child].holes) for use in loop}
    for edge in publisher.plate:
        if edge in left_beside:
            continue
        model.tag(EntityRef("edge", edge), LOOSE_EDGE_TAG, mark or LOOSE_EDGE_TAG+":direct")
        if not model.faces_using_edge(edge):
            held = [item.id for item in model.attachments.values()
                    if item.target_kind is AttachmentTargetKind.EDGE and item.target_id == edge]
            if held and not model.members_using_edge(edge):
                raise GeometryError(f"attachment {held[0]} is on the part of the plate's edge that the opening takes away")
    _check(model, children, cells, left, plane, tolerance, _require_clear_loops)

    def beside(loops):
        return lines_beside([cells.paths[index].curve for loop in loops for index, _forward in loop], lines, tolerance)
    # Its own outline tells a piece apart; the openings within it may be moved to another piece.
    sides = tuple(beside([cell.outer]) or beside(cell.holes) for cell in cells.kept)
    of_plate = [{cells.paths[index].source_edge for loop in (cell.outer, *cell.holes) for index, _forward in loop} & set(uses)
                for cell in cells.kept]

    def outline(loop):
        parts = [(outline_part(cells.paths[index].curve), forward) for index, forward in loop]
        return [part if forward else part[::-1] for part, forward in parts]
    return tuple(children), sides, PlateSides(
        plate_corners, {i: {uses[edge][:2] for edge in edges} for i, edges in enumerate(of_plate)},
        {i: [outline(loop) for loop in (cell.outer, *cell.holes)] for i, cell in enumerate(cells.kept)}, {}, cells.domain.support)


def _parts_of_sheet(model, sheet):
    """The face uses of a sheet in groups that hang together over an edge, the largest first."""
    users = {}
    for use in sheet.face_use_ids:
        face = model.faces[model.face_uses[use].face_id]
        for item in (item for loop in (face.loop, *face.holes) for item in loop):
            users.setdefault(item.edge, set()).add(use)
    left, groups = set(sheet.face_use_ids), []
    while left:
        group, new = set(), {min(left)}
        while new:
            group |= new
            new = {other for uses in users.values() if uses & new for other in uses}-group
        groups.append(tuple(sorted(group)))
        left -= group
    return sorted(groups, key=lambda group: (-len(group), group)), users


def renew_sheets(model, children):
    """Give each loose part of a cut sheet its own sheet, and put the joints of the cut sheets right."""
    owners = sorted({model.face_uses[use].sheet_id for child in children for use in model._face_structural_uses.get(child, ())})
    for owner in owners:
        sheet = model.sheets[owner]
        groups, users = _parts_of_sheet(model, sheet)
        if sheet.policy.connectivity is not ConnectivityPolicy.REQUIRE_CONNECTED:
            groups = [sheet.face_use_ids]
        parts = {owner}
        for number, group in enumerate(groups):
            made = owner if not number else model._allocate_structural("sheet")
            parts.add(made)
            declared = tuple(edge for edge in sheet.declared_non_manifold_edges if len(users.get(edge, set()) & set(group)) > 2)
            if made != owner:
                for use in group:
                    model._put_structural("face_use", replace(model.face_uses[use], sheet_id=made))
                part = model.parts[sheet.part_id]
                model._put_structural("part", replace(part, sheet_ids=(*part.sheet_ids, made)))
            record = replace(sheet, id=made, face_use_ids=group, declared_non_manifold_edges=declared)
            if record != model.sheets.get(made):
                model._put_structural("sheet", record)
        _renew_references(model, owner, parts)


def _renew_references(model, owner, parts):
    divided = len(parts) > 1
    if divided and model._target_attachments.get(("sheet", owner)):
        raise GeometryError(f"the opening divides sheet {owner}, which has an attachment to the sheet as a whole")
    for identifier in sorted(model._sheet_attachments.get(owner, ())) if divided else ():
        item = model.attachments[identifier]
        faces = ((item.target_id,) if item.target_kind is AttachmentTargetKind.FACE else
                 model.faces_using_edge(item.target_id) if item.target_kind is AttachmentTargetKind.EDGE else ())
        sheets = {model.face_uses[use].sheet_id for face in faces for use in model._face_structural_uses.get(face, ())}
        if owner in sheets:
            continue
        if len(sheets) != 1:
            raise GeometryError(f"the opening divides sheet {owner}, and attachment {identifier} is not decided to be on a part")
        model._put_structural("attachment", replace(item, sheet_id=sheets.pop()))
    for identifier in sorted(model._sheet_junctions.get(owner, ())):
        _renew_joint(model, identifier, owner, parts)


def _renew_joint(model, identifier, owner, parts):
    """A joint of sheets holds on each edge the sheets that still use it; edges with the same sheets stay in one joint."""
    joint = model.junctions[identifier]
    if joint.kind is not JunctionKind.SHEET_JOINT:
        if len(parts) > 1:
            raise GeometryError(f"the opening divides sheet {owner}, which is in connection {identifier}")
        return
    attachments = [model.attachments[item] for item in joint.attachment_ids]
    kept = {}
    for item in attachments:
        source = item.source_id
        if source == owner:
            now = parts & set(model.sheets_using_edge(item.target_id))
            if len(now) > 1:
                raise GeometryError(f"the opening divides sheet {owner}, and its joint {identifier} is not decided to be on a part")
            source = next(iter(now), None)
        if source is not None:
            kept.setdefault(item.target_id, []).append(replace(item, source_id=source, sheet_id=(
                source if item.sheet_id == owner else item.sheet_id)))
    groups = {}
    for edge, items in kept.items():
        sheets = tuple(sorted({item.source_id for item in items}))
        if len(sheets) > 1:
            groups.setdefault(sheets, []).extend(items)
    if list(groups) == [joint.sheet_ids] and len(groups[joint.sheet_ids]) == len(attachments):
        return
    stay = {item.id for items in groups.values() for item in items}
    model._delete_structural("junction", identifier)
    for item in attachments:
        if item.id not in stay:
            model._delete_structural("attachment", item.id)
    for number, (sheets, items) in enumerate(sorted(groups.items(), key=lambda group: (group[0] != joint.sheet_ids, group[0]))):
        for item in items:
            if model.attachments[item.id] != item:
                model._put_structural("attachment", item)
        model._put_structural("junction", replace(joint, id=identifier if not number else model._allocate_structural("junction"),
                                                  sheet_ids=sheets, attachment_ids=tuple(item.id for item in items)))


def _check(model, children, cells, left, plane, tolerance, _require_clear_loops):
    area, length = 0., 0.
    for child in children:
        made = MaterialDomain.from_model(model, child)
        if not float(made.support.normal @ plane.normal) > 0.:
            raise GeometryError("a piece of the cut plate is turned over")
        face = model.faces[child]
        try:
            _require_clear_loops(model, (face.loop, *face.holes), plane)
        except GeometryError as error:
            raise GeometryError("the opening touches an edge of the plate in a point, or leaves a strip thinner than the "
                                f"tolerance: {error}") from error
        area += _face_area(made, tolerance)
        length += sum(float(np.linalg.norm(np.subtract(*path.curve.bounds()))) for loop in made.boundaries for path in loop)
    if abs(area-left) > 8*tolerance*length:
        raise GeometryError("the pieces of the cut plate do not have the area that is left")


def require_holes_on_plate(model, face, holes):
    """Refuse a hole that reaches over the outline of a flat plate by more than the length tolerance.

    Every edge of the hole is taken apart where it meets the outline. A part whose middle is on the plate is on it wholly; along
    any other part the farthest point out, sought from 33 points down to rounding, may lie within the tolerance of its outline.
    Only flat faces with lines and circular arcs are decided here; for others the sampled test of ``validate_topology`` stays the only one.
    """
    if not _lines_and_arcs(model, (face.loop, *holes)):
        return
    try:
        domain = MaterialDomain.from_model(model, face.id)
    except GeometryError:
        return
    if type(domain.support) is not Plane:
        return
    tolerance = model.tolerance.length
    outline = domain.boundaries[0]

    def within(point):
        return domain.contains_loop(outline, domain.support.local_uv(point), tolerance, boundary=False)

    def distance_out(point):
        return 0. if within(point) else min(_distance(path.curve, point) for path in outline)

    def refuse_outside(number, use, point):
        if distance_out(point) > tolerance:
            raise GeometryError(
                f"hole {number} is not strictly inside face {face.id}: its edge {use.edge} crosses the edge of the face or is outside it")

    for number, hole in enumerate(holes):
        for use in hole:
            curve = freeze_edge(model, use.edge)
            stations = sorted({0., 1., *(float(t) for path in outline
                                         for t, _s in curve_junctions(curve, path.curve, tolerance=tolerance))})
            for point in map(curve.evaluate, stations):
                refuse_outside(number, use, point)
            for a, b in zip(stations, stations[1:]):
                if within(curve.evaluate((a+b)/2)):                 # nothing meets the outline between a and b
                    continue
                # Along the outline, or over it: a round line goes farthest out somewhere between, at a corner not in the middle.
                out = [distance_out(curve.evaluate(a+(b-a)*step/32)) for step in range(33)]
                tops = sorted((step for step in range(33) if out[step] >= max(out[max(step-1, 0):step+2])), key=lambda step: -out[step])
                for step in tops[:3]:                               # one top between the neighbours of each
                    refuse_outside(number, use, curve.evaluate(a+(b-a)*step/32))
                    low, high = (a+(b-a)*near/32 for near in (max(step-1, 0), min(step+1, 32)))
                    for _ in range(80):
                        third = (high-low)/3
                        first, second = low+third, high-third
                        low, high = (first, high) if (distance_out(curve.evaluate(first)) < distance_out(curve.evaluate(second))
                                                      ) else (low, second)
                    refuse_outside(number, use, curve.evaluate((low+high)/2))
