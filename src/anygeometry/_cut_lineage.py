"""What the pieces and edges of an edited sketch cut lead to, when the cut crosses an edge of the plate.

A replay of the feature history cuts the plate again. The number of pieces, and of parts of a plate edge, can then differ, so
the roles that ``features`` compares one to one do not apply. The rules here are:

* a piece keeps its number (``face/1``) when it is the only one that has a part of the plate's own outline in common with the old
  piece of that number, and most of it.  A piece that an edit divides leads to all its parts, which get new numbers.  A new
  piece that holds parts of several old ones joins them, and is made only if they are alike;
* that a piece gets a little plate from the one beside it, where the line of the opening between them has moved, is neither:
  both still lie beside their line, and the part is at most half of what each has kept;
* the one piece of a plate leads to all new ones; all lead to the one piece that is left, if they are alike;
* where no part of the outline is in common, as when a strip moves by more than its width or the plate itself has moved, the
  lines of the opening beside a piece tell which it is.  A piece that is known in neither way gets a new number, and a number
  that is gone leads to the pieces that hold a part of what it named, if any;
* a part of a plate edge leads to the part in its place when the edge has the same parts as before, else to the parts that
  it overlaps, and the points between the old parts lead nowhere;
* an edge of the plate on a line of the opening leads to the edges of the plate on that line now;
* sheets and members of the plate go along: a member on a divided edge takes all the new parts of it;
* what the replaced run recorded for a plate or edge of the baseline is not history any more: the new run records its own.

Openings inside the plate never come here.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np

from .arrangement_geometry import curve_junctions, freeze_edge, point_parameters
from .entities import EntityRef
from .errors import GeometryError
from .material_arrangement import MaterialDomain
from .structural import MemberEdgeUse, Orientation, ParameterRange

CUT = "geometry.sketch.cut"
PIECES = "pieces"


@dataclass(frozen=True)
class PlateSides:
    """The corners of the plate, and what of its own outline is beside each piece (see ``_known``)."""

    corners: list
    edges: dict
    outline: dict


def _known(record):
    """What a cut that has divided its plate remembers in its parameters, for later edits and for a saved file.

    ``lines``: for each piece, by its output key, the lines of the opening beside it and where on the line that begins.
    ``outline``: the parts of the plate's own outline beside each piece, each by its start, middle and end.
    ``edges``: the edges of the plate beside each piece, as places in the loops of the plate, which have their corners at ``plate``.
    ``renamed``: for each key that is not in use any more, the keys of the pieces that hold a part of what it named.
    """
    known = record.parameters.get(PIECES) or {}
    return ({key: {(owner, name): at for owner, name, at in lines} for key, lines in known.get("lines", {}).items()},
            {key: list(names) for key, names in known.get("renamed", {}).items()},
            PlateSides(known.get("plate", []), {key: {tuple(place) for place in places} for key, places in known.get("edges", {}).items()},
                       known.get("outline", {})))


def _remember(record, lines, renamed, plate):
    record.parameters[PIECES] = {
        "lines": {key: [[owner, name, float(at)] for (owner, name), at in sorted(beside.items(), key=repr)]
                  for key, beside in sorted(lines.items())},
        "plate": [[list(corner) for corner in loop] for loop in plate.corners],
        "edges": {key: [list(place) for place in sorted(places)] for key, places in sorted(plate.edges.items())},
        "outline": {key: [[list(point) for point in part] for part in parts] for key, parts in sorted(plate.outline.items())},
        "renamed": {key: list(names) for key, names in sorted(renamed.items())}}


def cut_as_before(geometry, face_id, wire_edges, record):
    """The outputs of the cut feature ``record``; its pieces keep the keys that they had before an edit."""
    from .sketch_cut import _cut_and_name
    names = [(ref.feature_id, ref.output_key) if hasattr(ref, "feature_id") else (None, ref.id) for ref in record.inputs["profile"]]
    lines, renamed, plate = _known(record)
    outputs, sides, plate, divided = _cut_and_name(geometry, face_id, wire_edges, {
        key: {names.index(line): at for line, at in beside.items() if line in names} for key, beside in lines.items()}, renamed, plate)
    if len(outputs) > 1 or PIECES in record.parameters:
        _remember(record, {key: {names[i]: at for i, at in beside.items()} for key, beside in sides.items()}, renamed | divided, plate)
    return outputs


def _drawn_lines(record, model, features):
    """``{name: edge}`` of the outline of a cut, or of the whole sketch that it is from."""
    lines = {}
    for sketch in dict.fromkeys(ref.feature_id for ref in record.inputs["profile"] if hasattr(ref, "feature_id")):
        for key, ref in features.get(sketch).outputs.items():
            made = model.resolve_ref(ref) if ref.kind == "edge" else ()
            if len(made) == 1:
                lines[sketch, key] = made[0].id
    lines.update({(None, ref.id): ref.id for ref in record.inputs["profile"]
                  if not hasattr(ref, "feature_id") and ref.id in model.edges})
    return lines


def _notch_edges(record, model, features):
    """``{name: edges}``: the edges of the plate on each line of the outline, and those that a later opening took the plate from."""
    from ._opening_over_edge import LOOSE_EDGE_TAG
    around = {use.edge for ref in record.outputs.values() for item in model.resolve_ref(ref) if item.id in model.faces
              for loop in (model.faces[item.id].loop, *model.faces[item.id].holes) for use in loop}
    around |= {ref.id for ref, tags in model.tags.items() if LOOSE_EDGE_TAG in tags and ref.id in model.edges}
    middles = {edge: freeze_edge(model, edge).evaluate(.5) for edge in sorted(around)}
    made = {}
    for name, line in _drawn_lines(record, model, features).items():
        curve = freeze_edge(model, line)
        on = [(at[0], edge) for edge, middle in middles.items()
              if (at := point_parameters(curve, middle, tolerance=4*model.tolerance.length))]
        made[name] = [EntityRef("edge", edge) for _at, edge in sorted(on)]
    return made


def _common_length(first, second, tolerance):
    """The length that two parts of an outline, each given by its start, middle and end, have in common."""
    (a, m, b), (c, n, d) = (np.asarray(part, dtype=float) for part in (first, second))

    def circle(p, q, r):
        u, v = q-p, r-p
        across = np.cross(u, v)
        square = float(across @ across)
        if np.sqrt(square) <= tolerance*float(np.linalg.norm(v)):
            return None
        centre = p+(np.cross(across, u)*float(v @ v)+np.cross(v, across)*float(u @ u))/(2*square)
        return centre, across/np.sqrt(square), float(np.linalg.norm(p-centre))
    one, two = circle(a, m, b), circle(c, n, d)
    if (one is None) != (two is None):
        return 0.
    near = 100*tolerance
    if one is None:
        length = float(np.linalg.norm(b-a))
        along = (b-a)/length
        if any(float(np.linalg.norm(p-a-along*float((p-a) @ along))) > near for p in (c, d)):
            return 0.
        low, high = sorted((float((c-a) @ along), float((d-a) @ along)))
        return max(0., min(high, length)-max(low, 0.))
    (centre, axis, radius), (other, other_axis, other_radius) = one, two
    if (float(np.linalg.norm(centre-other)) > near or abs(radius-other_radius) > near
            or float(np.linalg.norm(np.cross(axis, other_axis)))*radius > near):
        return 0.
    across, up = (a-centre)/radius, np.cross(axis, (a-centre)/radius)

    def turn(p):
        return float(np.arctan2((p-centre) @ up, (p-centre) @ across)) % (2*np.pi)
    end = turn(b)
    start, stop = (turn(c), turn(d)) if float(axis @ other_axis) > 0 else (turn(d), turn(c))
    spans = [(start, stop)] if start < stop else [(start, 2*np.pi), (0., stop)]
    return radius*sum(max(0., min(high, end)-max(low, 0.)) for low, high in spans)


def _beside_the_same_plate(now, before, tolerance):
    """A test whether a new and an old piece, with no part of the outline in common, are beside the same edges of the plate."""
    same = [len(loop) for loop in now.corners] == [len(loop) for loop in before.corners]
    unchanged = same and all(max(abs(a-b) for a, b in zip(p, q)) <= tolerance
                             for new, old in zip(now.corners, before.corners) for p, q in zip(new, old))

    def at(loops, places):
        return [loops[loop][(place+step) % len(loops[loop])] for loop, place in places for step in (0, 1)]

    def test(i, key):
        places, others = now.edges[i], before.edges.get(key, set())
        if same and places & others or not places and not others:
            return True
        return not unchanged and any(max(abs(a-b) for a, b in zip(p, q)) <= tolerance
                                     for p in at(now.corners, places) for q in at(before.corners, others))
    return test


def name_pieces(sides, plate, previous, renamed, before, tolerance):
    """``(keys, leads)``: the output keys of the pieces of a cut, and for each old key that is gone the keys of what holds its plate.

    ``sides`` and ``plate`` know the new pieces by their number, ``previous`` and ``before`` the old ones by their key.
    A key is not used again for another piece, so what named an old piece that is gone finds none and is refused.
    """
    if len(sides) == 1:
        return ["face"], {}
    olds = {key: lines for key, lines in previous.items() if key != "face"}                # that is the whole plate
    new = {i: lines for i, lines in enumerate(sides)}
    common = {(i, key): sum(_common_length(p, q, tolerance) for p in plate.outline[i] for q in before.outline.get(key, ()))
              for i in new for key in olds}
    common = {pair: length for pair, length in common.items() if length > 100*tolerance}
    parent = {}
    for (i, key), length in sorted(common.items(), key=lambda item: (item[1], item[0][1])):
        parent[i] = key                                             # the longest is the last

    def moved_with_its_line(i, key):
        """The new piece has some plate of the old piece ``key`` because the line between two pieces has moved a little."""
        mine = parent[i]
        rest = [j for j in new if parent.get(j) == key and set(new[j]) & set(olds[key])]
        return bool(rest) and bool(set(new[i]) & set(olds[mine])) and 2*common[i, key] <= min(
            common[i, mine], max(common[j, key] for j in rest))
    held = {pair for pair in common if parent[pair[0]] == pair[1] or not moved_with_its_line(*pair)}

    def ranked(items):
        return sorted(items, key=lambda key: min(items[key].items(), default=(1 << 30, 0.)))
    order, old_order, beside = ranked(new), ranked(olds), _beside_the_same_plate(plate, before, tolerance)
    left, open_keys = [i for i in new if i not in parent], [key for key in olds if not any(pair[1] == key for pair in common)]
    pairs = sorted((-len(set(new[i]) & set(olds[key])), abs(order.index(i)-old_order.index(key)), order.index(i), i, key)
                   for i in left for key in open_keys if set(new[i]) & set(olds[key]) and beside(i, key))
    for shared, _apart, _rank, i, key in pairs:
        if i in parent or any(pair[1] == key for pair in held):
            continue
        if len(new) != len(olds) and any(other[0] == shared and (other[3] == i) != (other[4] == key) for other in pairs):
            continue
        parent[i] = key
        held.add((i, key))
    used = {int(key.partition("/")[2]) for key in (*olds, *renamed) if key != "face"}
    free = (number for number in range(len(new)+len(used)+max(used, default=0)+1) if number not in used)
    holders = {key: [i for i in new if (i, key) in held] for key in olds}
    names = [parent[i] if i in parent and holders[parent[i]] == [i] else f"face/{next(free)}" for i in new]
    return names, {key: [names[i] for i in mine] for key, mine in holders.items() if mine and key not in names}


def renamed_pieces(record, key):
    """The outputs that a key of a cut, not in use now, stands for: ``face`` is the whole plate, so all its pieces; a piece that
    became one with others stands for what holds it.  A piece that is gone stands for nothing.
    """
    if record.kind != CUT:
        return ()
    names = record.outputs if key == "face" else _known(record)[1].get(key, ())
    return tuple(record.outputs[name] for name in sorted(names, key=lambda name: (len(name), name)) if name in record.outputs)


def _inside(record, model):
    """Every outline of the cut is a hole of its own.

    Asked of the lines of the whole sketch: an edit has already given the record the names of the lines it will have.
    """
    if set(record.outputs) != {"face"}:
        return not record.outputs
    drawn = [ref for ref in record.inputs["profile"] if not hasattr(ref, "feature_id")]
    for sketch in {ref.feature_id for ref in record.inputs["profile"] if hasattr(ref, "feature_id")}:
        drawn.extend(ref for ref in model.features.get(sketch).outputs.values() if ref.kind == "edge")
    lines = {ref.id for item in drawn for ref in model.resolve_ref(item)}
    faces = [model.faces[ref.id] for ref in model.resolve_ref(record.outputs["face"])]
    if any(use.edge in lines for face in faces for use in face.loop):
        return False
    own = [hole for face in faces for hole in ({use.edge for use in loop} for loop in face.holes) if hole & lines]
    # an outline of two lines has one of them in two parts, which are not the sketch's
    return len(own) >= len(record.parameters.get("wire_sizes", ())) and all(
        hole <= lines or len(hole) == 3 and len(hole & lines) == 1 for hole in own)


def crosses(records, model):
    return any(record.kind == CUT and not _inside(record, model) for record in records)


def _along(model, refs):
    """The parts of one edge in its direction."""
    by_start = {model.edges[ref.id].start: ref for ref in refs}
    ends = {model.edges[ref.id].end for ref in refs}
    first = [start for start in by_start if start not in ends]
    if len(by_start) != len(refs) or len(first) != 1:
        return tuple(refs)
    made, at = [], first[0]
    while at in by_start and len(made) < len(refs):
        made.append(by_start[at])
        at = model.edges[made[-1].id].end
    return tuple(made) if len(made) == len(refs) else tuple(refs)


def _overlap(old, old_model, new, new_model):
    first, second = freeze_edge(old_model, old.id), freeze_edge(new_model, new.id)
    tolerance = new_model.tolerance.length

    def reaches_in(curve, other):
        return any(min(abs(other.evaluate(s)-other.evaluate(end)).max() for end in (0., 1.)) > tolerance
                   for t in (0., .5, 1.) for s in point_parameters(other, curve.evaluate(t), tolerance=tolerance))
    return reaches_in(first, second) or reaches_in(second, first)


def _edge_parts(olds, old_model, news, new_model):
    if ([bool(old_model.faces_using_edge(ref.id)) for ref in olds] == [bool(new_model.faces_using_edge(ref.id)) for ref in news]):
        for old, new in zip(olds, news):
            yield old, (new,)
            first, second = old_model.edges[old.id], new_model.edges[new.id]
            for vertex, made in ((first.start, second.start), (first.end, second.end)):
                yield EntityRef("vertex", vertex), (EntityRef("vertex", made),)
        return
    for old in olds:
        yield old, tuple(new for new in news if _overlap(old, old_model, new, new_model))
    there = {vertex for new in news for vertex in (new_model.edges[new.id].start, new_model.edges[new.id].end)}
    for old in olds[:-1]:                                           # old crossing points without a counterpart
        if old_model.edges[old.id].end not in there:
            yield EntityRef("vertex", old_model.edges[old.id].end), ()


def cut_lineage(records, replayed, geometry, working, baseline=()):
    """``(leads, superseded, divided)`` of a replay from ``geometry`` to ``working``; empty without a cut over an edge.

    ``divided`` holds the old and the new parts, in order, of each plate edge that a cut divides.
    ``baseline`` holds the references that a full replay started from; an incremental replay has none.
    """
    history, new_history = geometry.replacement_history(), working.replacement_history()
    superseded = {ref for ref in baseline if ref in history and (
        ref not in new_history and working.resolve_ref(ref) == (ref,) or ref in new_history and new_history[ref] != history[ref])}
    if not superseded and not crosses(records, geometry) and not crosses(replayed.values(), _Replayed(working, replayed)):
        return {}, superseded, ()
    leads, divided = {}, []
    before = {record.feature_id: record for record in records}
    for record in replayed.values():
        gone = [ref for refs in record.inputs.values() for ref in refs
                if isinstance(ref, EntityRef) and geometry.resolve_ref(ref) and not working.resolve_ref(ref)]
        if gone and record.state == "blocked" and before.get(record.feature_id) and before[record.feature_id].outputs:
            raise GeometryError(f"feature {record.feature_id} names {gone[0]} by its number, and the edited cut makes it again; "
                                "bind the feature to the output of the cut")
        for ref in (ref for refs in record.inputs.values() for ref in refs if hasattr(ref, "feature_id")):
            source = replayed[ref.feature_id]
            if source.kind == CUT and source.outputs and ref.output_key not in source.outputs and not record.suppressed:
                raise GeometryError(f"feature {record.feature_id} is on a piece of the plate that the edited cut "
                                    f"{ref.feature_id} does not leave any more")

    def lead(old, made):
        if old in new_history:                                      # the replay itself divided it, and wrote it down
            made = new_history[old] if baseline else working.resolve_ref(old)
        if old not in made:
            leads[old] = tuple(made)
    roots = [(geometry.resolve_ref(ref), working.resolve_ref(ref)) for ref in sorted(superseded, key=lambda r: (r.kind, r.id))]
    for record in records:
        if record.kind != CUT:
            for key, ref in record.outputs.items():
                new = replayed[record.feature_id].outputs.get(key)
                roots.append((geometry.resolve_ref(ref), () if new is None else working.resolve_ref(new)))
    for olds, news in roots:
        kinds = {ref.kind for ref in (*olds, *news)}
        if olds == news or not news or len(olds) == len(news) == 1:
            continue
        if kinds == {"edge"}:
            olds, news = _along(geometry, olds), _along(working, news)
            divided.append((olds, news))
            for old, made in _edge_parts(olds, geometry, news, working):
                lead(old, made)
        elif kinds == {"face"}:
            for old in olds:
                lead(old, news)
    for olds, news in roots:                                        # a plate beside the cut whose edges got other parts
        if len(olds) == len(news) == 1 and olds != news and olds[0].kind == news[0].kind == "face":
            loops = [[len(loop) for loop in (face.loop, *face.holes)]
                     for face in (geometry.faces[olds[0].id], working.faces[news[0].id])]
            if loops[0] != loops[1]:
                lead(olds[0], news)
    for record in records:
        if record.kind != CUT:
            continue
        new = replayed[record.feature_id]
        joined, names, divided_now = {}, {}, _known(new)[1]
        for key, ref in record.outputs.items():
            olds = geometry.resolve_ref(ref)
            names[key] = ([key] if key in new.outputs else list(new.outputs) if key == "face" else
                          divided_now[key] if key in divided_now else
                          [name for name, value in new.outputs.items() if _covering(geometry, olds, working, value)])
            if len(olds) != 1:                                      # a later feature took this piece apart
                continue
            made = tuple(dict.fromkeys(item for name in names[key] for item in working.resolve_ref(new.outputs[name])))
            leads.pop(olds[0], None)
            lead(olds[0], made)
            for ref in made:
                joined.setdefault(ref, []).append(olds[0])
        for pieces in joined.values():
            _require_alike(geometry, pieces)
        if new.outputs:
            lines, renamed, plate = _known(new)
            renamed = {key: sorted({now for name in stands for now in names.get(name, ())})
                       for key, stands in renamed.items() if key not in record.outputs}
            renamed |= {key: sorted(now) for key, now in names.items() if key != "face" and key not in new.outputs}
            if renamed:
                _remember(new, lines, renamed, plate)
        if not baseline and new.outputs == record.outputs:          # nothing was made again
            continue
        after = _notch_edges(new, working, replayed)
        for name, olds in _notch_edges(record, geometry, before).items():
            news = [ref for ref in after.get(name, []) if ref.id not in geometry.edges]    # the old ones are still there
            for i, old in enumerate(olds):
                if old not in leads and old not in news:
                    lead(old, (news[i],) if len(news) == len(olds) else news)
    return leads, superseded, divided


def _covering(old_model, olds, new_model, output):
    """Whether the new piece ``output`` holds a part of the old faces ``olds``.

    What two faces have in common is bounded by parts of their outlines.  So beside the middle of a part of an outline, between two
    places where it meets the other outline, there is a point that is in both faces.
    """
    tolerance = new_model.tolerance.length

    def region(model, face):
        domain = MaterialDomain.from_model(model, face)
        outer, *holes = domain.boundaries

        def holds(point):
            at = domain.support.local_uv(point)
            return (domain.contains_loop(outer, at, tolerance, boundary=False)
                    and not any(domain.contains_loop(hole, at, tolerance, boundary=True) for hole in holes))
        return holds, [path.curve for loop in domain.boundaries for path in loop], np.asarray(domain.support.normal)

    def common(first, second):
        for holds, curves, normal, others in ((*first, second[1]), (*second, first[1])):
            for curve in curves:
                at = sorted({0., 1., *(float(t) for other in others for t, _s in curve_junctions(curve, other, tolerance=tolerance))})
                for a, b in zip(at, at[1:]):
                    middle, along = curve.evaluate((a+b)/2), np.subtract(curve.evaluate(b), curve.evaluate(a))
                    length = float(np.linalg.norm(along))
                    if length > 100*tolerance:
                        step = np.cross(normal, along)*(10*tolerance/length)
                        if any(first[0](point) and second[0](point) for point in (middle+step, middle-step)):
                            return True
        return False
    return any(common(region(old_model, old.id), region(new_model, new.id))
               for new in new_model.resolve_ref(output) for old in olds)


def current_inputs(records, inputs):
    """``inputs`` with the key that a piece of a cut has now, where one names it by a key that is not in use any more."""
    cuts = {record.feature_id: record for record in records if record.kind == CUT}

    def current(ref):
        cut = cuts.get(getattr(ref, "feature_id", None))
        if cut is None or not cut.outputs or ref.kind != "face" or ref.output_key in cut.outputs:
            return ref
        names = [name for name, output in cut.outputs.items() if output in renamed_pieces(cut, ref.output_key)]
        return replace(ref, output_key=names[0]) if len(names) == 1 else ref
    return {port: tuple(map(current, references)) for port, references in inputs.items()}


def _require_alike(model, pieces):
    """Pieces that become one plate again may not be on unlike sheets or have unlike properties: it can have those of one only.

    Groups and tags are names, and go over to the plate as they do in any replacement.
    """
    def about(ref):
        uses = [model.face_uses[use] for use in model._face_structural_uses.get(ref.id, ())]
        return {
            "on different sheets": sorted(repr([use.orientation, use.metadata, *(
                (field.name, getattr(model.sheets[use.sheet_id], field.name)) for field in fields(model.sheets[use.sheet_id])
                if field.name not in ("id", "face_use_ids", "declared_non_manifold_edges"))]) for use in uses),
            "with different metadata": model.faces[ref.id].metadata}
    known = {}
    for piece in pieces:
        for what, value in about(piece).items():
            if known.setdefault(what, (piece, value))[1] != value:
                raise GeometryError(f"the edited opening joins parts of the plate that are {what}: {known[what][0]} and {piece}")


def move_owners(geometry, working, leads, divided):
    """Give the new pieces and edge parts in ``working``, which still holds the old ones, to the sheets and members.

    The new pieces take the metadata of the old ones as well, which are alike where they are joined.
    """
    from ._opening_over_edge import renew_sheets
    from .edge_attachment_remapping import _capture_member_ranges, _remap_member_ranges
    for olds, news in divided:
        old_ids = [ref.id for ref in olds]
        if not all(edge in working.edges for edge in old_ids):       # the cut divided this very edge, and its members with it
            continue
        members = sorted({member for edge in old_ids for member in working.members_using_edge(edge)})
        if not members:
            continue
        snapshots = _capture_member_ranges(working, members, lambda: None)
        for identifier in members:
            _divide_member(working, working.members[identifier], old_ids, [ref.id for ref in news])
        _remap_member_ranges(working, snapshots, {}, working.tolerance.length, lambda: None)
    children = []
    for old in sorted((ref for ref in leads if ref.kind == "face"), key=lambda ref: ref.id):
        if old.id in working.faces and working.faces[old.id].metadata:
            for ref in leads[old]:
                if not working.faces[ref.id].metadata:
                    working.set_face_metadata(ref.id, dict(working.faces[old.id].metadata))
        if working._face_structural_uses.get(old.id):
            made = [ref.id for ref in leads[old] if not working._face_structural_uses.get(ref.id)]
            working._replace_structural_face_ownership(old.id, made)
            children.extend(made)
    renew_sheets(working, children)


def drop_loose_tags(model, records):
    """The mark of an edge part in an opening is gone when a plate with openings uses the part that is in its place now."""
    from ._opening_over_edge import LOOSE_EDGE_TAG
    pieces = {ref.id for record in records if record.kind == CUT
              for output in record.outputs.values() for ref in model.resolve_ref(output)}
    for ref in [ref for ref, tags in model.tags.items() if LOOSE_EDGE_TAG in tags]:
        if ref.kind == "edge" and pieces.intersection(model.faces_using_edge(ref.id)):
            model.untag(ref, LOOSE_EDGE_TAG)


def _divide_member(model, member, olds, news):
    uses = [model.member_edge_uses[use] for use in member.edge_use_ids]
    mine = [i for i, use in enumerate(uses) if use.edge_id in olds]
    first, last = mine[0], mine[-1]
    forward = uses[first].orientation is Orientation.FORWARD
    if ([use.edge_id for use in uses[first:last+1]] != (olds if forward else olds[::-1])
            or len({(use.orientation, use.metadata) for use in uses[first:last+1]}) != 1):
        raise GeometryError(f"member {member.id} is on a part of a plate edge only, and the edited opening changes the parts")
    parts = news if forward else news[::-1]
    lengths = [model.edge_length(edge) for edge in parts]
    start, end = uses[first].parent_range.start, uses[last].parent_range.end
    at = [start, *(start+(end-start)*sum(lengths[:i])/sum(lengths) for i in range(1, len(parts))), end]
    made = [MemberEdgeUse(model._allocate_structural("member_edge_use"), member.id, edge, ParameterRange(a, b),
                          uses[first].orientation, uses[first].metadata) for edge, a, b in zip(parts, at, at[1:])]
    model._put_structural("member", replace(member, edge_use_ids=(
        *(use.id for use in uses[:first]), *(use.id for use in made), *(use.id for use in uses[last+1:]))))
    for use in made:
        model._put_structural("member_edge_use", use)
    for use in uses[first:last+1]:
        model._delete_structural("member_edge_use", use.id)


class _Replayed:
    """A model whose feature records are still the ones of a running replay."""

    def __init__(self, model, records):
        self.faces, self.resolve_ref, self.features = model.faces, model.resolve_ref, records
