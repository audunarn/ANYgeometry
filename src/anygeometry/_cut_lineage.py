"""What the pieces and edges of an edited sketch cut lead to, when the cut crosses an edge of the plate.

A replay of the feature history cuts the plate again. The number of pieces, and of parts of a plate edge, can then differ, so
the roles that ``features`` compares one to one do not apply. The rules here are:

* a piece leads to the piece with its number (``face/1`` to ``face/1``), and it keeps the number as long as it lies beside the
  same lines of the opening; the one piece of a plate leads to all new ones; all lead to the one piece that is left, if they
  are alike. A piece whose number is gone leads to the pieces that hold a part of it, if any;
* a part of a plate edge leads to the part in its place when the edge has the same parts as before, else to the parts that
  it overlaps, and the points between the old parts lead nowhere;
* an edge that the cut made on a line of the opening leads to the edges on that line now;
* sheets and members of the plate go along: a member on a divided edge takes all the new parts of it;
* what the replaced run recorded for a plate or edge of the baseline is not history any more: the new run records its own.

Openings inside the plate never come here.
"""
from __future__ import annotations

from dataclasses import fields, replace
from weakref import WeakKeyDictionary

from .arrangement_geometry import freeze_edge, point_parameters
from .entities import EntityRef
from .errors import GeometryError
from .material_arrangement import MaterialDomain
from .structural import MemberEdgeUse, Orientation, ParameterRange

CUT = "geometry.sketch.cut"


def piece_sides(record, model):
    """``{key: {line: place}}`` of the pieces that a cut has left: the lines of the opening beside each, by their output keys."""
    if record.kind != CUT or len(record.outputs) < 2:
        return {}
    from ._opening_over_edge import lines_beside
    lines = {name: freeze_edge(model, edge) for name, edge in _drawn_lines(record, model, model.features).items()}
    return {key: lines_beside([freeze_edge(model, use.edge) for item in model.resolve_ref(ref) if item.id in model.faces
                               for loop in (model.faces[item.id].loop, *model.faces[item.id].holes) for use in loop],
                              lines, 4*model.tolerance.length)
            for key, ref in record.outputs.items()}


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
    """``{name: edges}``: the edges that the cut made on each line of its outline, also those that a later opening took the
    plate from.  A whole line of the sketch is an output of the sketch and is not here."""
    from ._opening_over_edge import LOOSE_EDGE_TAG
    lines = _drawn_lines(record, model, features)
    around = {use.edge for ref in record.outputs.values() for item in model.resolve_ref(ref) if item.id in model.faces
              for loop in (model.faces[item.id].loop, *model.faces[item.id].holes) for use in loop}
    around |= {ref.id for ref, tags in model.tags.items() if LOOSE_EDGE_TAG in tags and ref.id in model.edges}
    middles = {edge: freeze_edge(model, edge).evaluate(.5) for edge in sorted(around-set(lines.values()))}
    made = {}
    for name, line in lines.items():
        curve = freeze_edge(model, line)
        on = [(at[0], edge) for edge, middle in middles.items()
              if (at := point_parameters(curve, middle, tolerance=4*model.tolerance.length))]
        made[name] = [EntityRef("edge", edge) for _at, edge in sorted(on)]
    return made


_PIECES_BEFORE = WeakKeyDictionary()


def remember_pieces(working, geometry, records):
    """Let the replay in ``working`` name the pieces of each cut as they are named in ``geometry``."""
    _PIECES_BEFORE[working] = {record.feature_id: piece_sides(record, geometry) for record in records if len(record.outputs) > 1}


def pieces_before(working, record):
    return _PIECES_BEFORE.get(working, {}).get(record.feature_id, {})


def by_place(sides, record):
    """The sides from ``piece_sides`` with each line named by its place in the profile that the cut has now."""
    place = {(ref.feature_id, ref.output_key) if hasattr(ref, "feature_id") else (None, ref.id): i
             for i, ref in enumerate(record.inputs["profile"])}
    return {key: {place[line]: at for line, at in lines.items() if line in place} for key, lines in sides.items()}


def name_pieces(sides, previous):
    """The output keys of the pieces of a cut.

    A piece is known by the lines of the opening beside it, which stay when the opening moves: a new piece takes the name of the
    old one that has most lines in common with it.  Otherwise the pieces are counted along the plate's outline.  When there are more or
    fewer pieces than before and the lines do not tell which is which, a piece gets a number that was not used, so what named an
    old piece finds none and is refused rather than moved to another piece.
    """
    if len(sides) == 1:
        return ["face"]

    def ranked(items):
        return sorted(items, key=lambda key: min(items[key].items(), default=(1 << 30, 0.)))
    new = {index: lines for index, lines in enumerate(sides)}
    order, before = ranked(new), ranked(previous)
    if len(before) < 2:
        return [f"face/{index}" for index in new]
    pairs = sorted((-len(set(new[i]) & set(previous[key])), abs(order.index(i)-before.index(key)), order.index(i), i, key)
                   for i in new for key in before if set(new[i]) & set(previous[key]))
    names = {}
    for shared, _apart, _rank, i, key in pairs:
        if i in names or key in names.values():
            continue
        if len(new) != len(before) and any(
                other[0] == shared and (other[3] == i) != (other[4] == key) for other in pairs):
            continue
        names[i] = key
    used = {int(key.partition("/")[2]) for key in previous}
    free = (number for number in range(len(new)+len(previous)+max(used)+1) if number not in used)
    return [names[i] if i in names else f"face/{next(free)}" for i in new]


def renamed_pieces(record, key):
    """The outputs that an output of a cut had before its last edit now goes by: the plate is ``face``, or ``face/0``, ``face/1``, ...

    What names the plate acts on all its pieces, and what names a piece acts on the plate once the pieces are one again, as
    the lineage says.  A piece that is gone while others are left has no other name.
    """
    if record.kind != CUT:
        return ()
    if key == "face":
        return tuple(record.outputs[name] for name in sorted(record.outputs, key=lambda name: (len(name), name)))
    return (record.outputs["face"],) if key.startswith("face/") and set(record.outputs) == {"face"} else ()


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
        joined = {}
        for key, ref in record.outputs.items():
            olds = geometry.resolve_ref(ref)
            if len(olds) != 1:                                      # a later feature took this piece apart
                continue
            if key in new.outputs:
                made = working.resolve_ref(new.outputs[key])
            elif key == "face" or set(new.outputs) == {"face"}:
                made = tuple(dict.fromkeys(item for value in new.outputs.values() for item in working.resolve_ref(value)))
            else:
                made = _covering(geometry, olds[0], working, new.outputs.values())
            leads.pop(olds[0], None)
            lead(olds[0], made)
            for ref in made:
                joined.setdefault(ref, []).append(olds[0])
        for pieces in joined.values():
            _require_alike(geometry, pieces)
        if not baseline and new.outputs == record.outputs:          # nothing was made again
            continue
        after = _notch_edges(new, working, replayed)
        for name, olds in _notch_edges(record, geometry, before).items():
            news = [ref for ref in after.get(name, []) if ref.id not in geometry.edges]    # the old ones are still there
            for i, old in enumerate(olds):
                if old not in leads and old not in news:
                    lead(old, (news[i],) if len(news) == len(olds) else news)
    return leads, superseded, divided


def _covering(old_model, old, new_model, outputs):
    """The new pieces that hold a part of an old one whose number is gone: it became one with them."""
    curves = [freeze_edge(old_model, use.edge) for loop in (old_model.faces[old.id].loop, *old_model.faces[old.id].holes)
              for use in loop]
    made = []
    for new in dict.fromkeys(ref for output in outputs for ref in new_model.resolve_ref(output)):
        domain, tolerance = MaterialDomain.from_model(new_model, new.id), new_model.tolerance.length
        outer, *holes = domain.boundaries

        def holds(point):
            at = domain.support.local_uv(point)
            return (domain.contains_loop(outer, at, tolerance, boundary=True)
                    and not any(domain.contains_loop(hole, at, tolerance, boundary=False) for hole in holes))
        if any(holds(curve.evaluate(.5)) for curve in curves):
            made.append(new)
    return tuple(made)


def _require_alike(model, pieces):
    """Pieces that become one plate again may not be on unlike sheets or have unlike properties: it can have those of one only.

    Groups and tags are names, and go over to the plate as they do in any replacement.
    """
    def about(ref):
        sheets = [model.sheets[model.face_uses[use].sheet_id] for use in model._face_structural_uses.get(ref.id, ())]
        return {
            "on different sheets": sorted(repr([(field.name, getattr(sheet, field.name)) for field in fields(sheet) if field.name not in (
                "id", "face_use_ids", "declared_non_manifold_edges")]) for sheet in sheets),
            "with different metadata": model.faces[ref.id].metadata}
    known = {}
    for piece in pieces:
        for what, value in about(piece).items():
            if value and known.setdefault(what, (piece, value))[1] != value:
                raise GeometryError(f"the edited opening joins parts of the plate that are {what}: {known[what][0]} and {piece}")


def move_owners(geometry, working, leads, divided):
    """Give the new pieces and edge parts in ``working``, which still holds the old ones, to the sheets and members."""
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
        if working._face_structural_uses.get(old.id):
            made = [ref.id for ref in leads[old] if not working._face_structural_uses.get(ref.id)]
            working._replace_structural_face_ownership(old.id, made)
            children.extend(made)
    renew_sheets(working, children)


def drop_loose_tags(model):
    """The mark of an edge part in an opening is gone when a plate uses the part that is in its place now."""
    from ._opening_over_edge import LOOSE_EDGE_TAG
    for ref in [ref for ref, tags in model.tags.items() if LOOSE_EDGE_TAG in tags]:
        if ref.kind == "edge" and model.faces_using_edge(ref.id):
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
