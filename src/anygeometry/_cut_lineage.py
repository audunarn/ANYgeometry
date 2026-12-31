"""What the pieces and edges of an edited sketch cut lead to, when the cut crosses an edge of the plate.

A replay of the feature history cuts the plate again. The number of pieces, and of parts of a plate edge, can then differ, so
the roles that ``features`` compares one to one do not apply. The rules here are:

* names follow the plate: what counts is the area that an old and a new piece have in common.  A piece keeps its number
  (``face/1``) when it holds the plate of the old piece of that number, and no other does.  A piece that an edit divides leads
  to all its parts, which get new numbers.  A new piece that holds plate of several old ones joins them, and is made only if
  they are alike;
* that a piece gets a little plate from the one on the other side of an opening, because this opening has moved, is neither:
  both still lie beside the opening, the area is at most half of what each of them has kept, and the piece has plate of no
  third one;
* the one piece of a plate leads to all new ones; all lead to the one piece that is left, if they are alike;
* where nothing is in common, as when a narrow strip moves by more than its width or the plate itself has moved, the lines of
  the opening beside a piece tell which it is.  A piece that is known in neither way gets a new number, and a number that is
  gone leads to the pieces that hold a part of what it named, if any;
* the parts of a line, which is an edge of the plate or a side of an opening, lead to parts of that line only where it is certain
  which: ``_runs`` has the rule.  Elsewhere each leads to all parts of the line, and the edit is refused when a tag, group or
  member is on some of them only (``refuse_uncertain``).  A part of two lines that say different things leads nowhere;
* sheets and members of the plate go along: a member on all parts of a line takes all the new parts of it;
* what the replaced run recorded for a plate or edge of the baseline is not history any more: the new run records its own.

Openings inside the plate never come here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from hashlib import sha256
from itertools import islice, product

import numpy as np

from .arrangement_geometry import LinePath, curve_junctions, freeze_edge, point_parameters
from .curves import DegenerateArcError, arc_frame
from .entities import EntityRef
from .errors import GeometryError
from .exact_curves import EllipticArc
from .material_arrangement import ArrangementPath, MaterialDomain
from .structural import MemberEdgeUse, Orientation, ParameterRange
from .surfaces import Plane

CUT = "geometry.sketch.cut"
PIECES = "pieces"
MADE_OF = "made_of"
DELETED = "deleted"
SHAPE = "shape"
MARK = "mark"


@dataclass(frozen=True)
class PlateSides:
    """The corners of the plate, and for each piece the edges of the plate beside it, its outline and the openings beside it."""

    corners: list
    edges: dict
    outlines: dict
    openings: dict
    support: object = None


def _outline(record):
    def names(port):
        return [[ref.feature_id, ref.output_key] if hasattr(ref, "feature_id") else [None, ref.id] for ref in record.inputs.get(port, ())]
    return {"lines": names("profile"), "target": names("target"),
            "sizes": [int(size) for size in record.parameters.get("wire_sizes", ())]}


def remember_outline(record, made_of=None):
    """Around an edit of a cut: until it is made again it remembers the outline and the plate that it was made with, if it gets others."""
    if record.kind != CUT or not record.outputs or MADE_OF in record.parameters:
        return None
    outline = _outline(record)
    if made_of is not None and made_of != outline:
        record.parameters[MADE_OF] = made_of
    return outline


def _made_of(record):
    """``(lines, sizes)`` of the outline that the plate has from this cut."""
    known = record.parameters.get(MADE_OF) or _outline(record)
    return [tuple(line) for line in known["lines"]], known["sizes"]


def refuse_another_plate(records, geometry):
    """Refuse that a cut that is there already gets another plate: what is on the first plate would go along to the other one."""
    by_id = {record.feature_id: record for record in records}

    def there(names):
        found = set()
        for owner, key in names:
            if owner is None:
                found.update(geometry.resolve_ref(EntityRef("face", key)))
            elif owner in by_id:
                output = by_id[owner].outputs.get(key)
                for ref in (output,) if output else renamed_pieces(by_id[owner], key) if by_id[owner].kind == CUT else ():
                    found.update(geometry.resolve_ref(ref))
        return found
    for record in records:
        if record.kind == CUT and record.outputs and MADE_OF in record.parameters:
            old = there(record.parameters[MADE_OF]["target"])
            if old and not old & there(_outline(record)["target"]):
                raise GeometryError(f"cut {record.feature_id} cannot be moved to another plate; delete it, and cut the other plate")


def _shape(record, model):
    """A checksum of the plates that a cut has now, with their edges and points, without names and properties."""
    from .features import _closure_edge, _closure_face, _closure_vertex
    faces = sorted({item.id for ref in record.outputs.values() for item in model.resolve_ref(ref)})
    edges = sorted({use.edge for face in faces for loop in (model.faces[face].loop, *model.faces[face].holes) for use in loop})
    points = sorted({point for edge in edges for point in _points_of(model, edge)})
    payload = [[_closure_face(model.faces[face]) | {"metadata": None} for face in faces],
               [_closure_edge(model.edges[edge]) for edge in edges], [_closure_vertex(model.vertices[point]) for point in points]]
    return sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _points_of(model, edge):
    """The ends of an edge and the points that shape it."""
    curve = model.edges[edge].curve
    return {model.edges[edge].start, model.edges[edge].end, *getattr(curve, "control_vertices", ()),
            *((curve.via_vertex,) if hasattr(curve, "via_vertex") else ())}


def keep_shapes(records, geometry, replayed, working, made):
    """After a replay each cut over an edge remembers the shape of its plates, if it was made in this replay (``made``), or if
    nothing had changed them before without a feature."""
    old, features = {record.feature_id: record for record in records}, {record.feature_id: record for record in replayed}
    for record in replayed:
        if record.kind != CUT:
            continue
        if not record.outputs or not crosses((record,), _Replayed(working, features)):
            record.parameters.pop(SHAPE, None)
        elif record.feature_id in made or _shape(old[record.feature_id], geometry) == old[record.feature_id].parameters.get(SHAPE):
            record.parameters[SHAPE] = _shape(record, working)


def refuse_changed_plates(records, geometry, made):
    """Refuse to make cuts (``made``) again on plates that were changed without a feature: the replay does not know that change."""
    def faces(record):
        return {item.id for ref in record.outputs.values() for item in geometry.resolve_ref(ref)}
    cuts = [record for record in records if record.kind == CUT and record.outputs]
    again = {face for record in cuts if record.feature_id in made for face in faces(record)}
    for record in cuts:
        if SHAPE in record.parameters and (record.feature_id in made or again & faces(record)) and (
                _shape(record, geometry) != record.parameters[SHAPE]):
            raise GeometryError(f"the plate of cut {record.feature_id} was changed without a feature (a point was moved, a hole was made or an edge was "
                                "divided), and the edit would undo that; take the change back before the edit")


def remember_deleted(records, removed):
    """What deleted features have made stays in the model until the next replay, which must not take it for something made by hand."""
    refs = [[ref.kind, ref.id] for record in records if record.feature_id in removed for ref in record.outputs.values()]
    holder = next((record for record in records if record.feature_id not in removed and SHAPE in record.parameters), None)
    if refs and holder is not None:
        holder.parameters[DELETED] = holder.parameters.get(DELETED, [])+refs


def forget_deleted(records):
    """Take the references of ``remember_deleted`` out of the records."""
    return [EntityRef(kind, int(identifier)) for record in records if record.kind == CUT
            for kind, identifier in record.parameters.pop(DELETED, ())]


def _known(record):
    """What a cut that has divided its plate remembers in its parameters, for later edits and for a saved file.

    ``lines``: for each piece, by its output key, the lines of the opening beside it and where on the line that begins.
    ``outlines``: the outline of each piece and of its holes; a line by its ends, an arc by its start, middle and end.
    ``openings``: the openings of the cut beside each piece, by their number in ``wires``, which has the name of each opening in
    the sketch, if it has one, and of its lines.
    ``edges``: the edges of the plate beside each piece, as places in the loops of the plate, which have their corners at ``plate``.
    ``renamed``: for each key that is not in use any more, the keys of the pieces that hold a part of what it named.
    """
    known = record.parameters.get(PIECES) or {}
    return ({key: {(owner, name): at for owner, name, at in lines} for key, lines in known.get("lines", {}).items()},
            {key: list(names) for key, names in known.get("renamed", {}).items()},
            PlateSides(known.get("plate", []), {key: {tuple(place) for place in places} for key, places in known.get("edges", {}).items()},
                       known.get("outlines", {}), {key: set(names) for key, names in known.get("openings", {}).items()}))


def _remember(record, lines, renamed, plate, wires):
    record.parameters[PIECES] = {
        "lines": {key: [[owner, name, float(at)] for (owner, name), at in sorted(beside.items(), key=repr)]
                  for key, beside in sorted(lines.items())},
        "plate": [[list(corner) for corner in loop] for loop in plate.corners],
        "edges": {key: [list(place) for place in sorted(places)] for key, places in sorted(plate.edges.items())},
        "outlines": {key: [[[list(point) for point in part] for part in loop] for loop in loops]
                     for key, loops in sorted(plate.outlines.items())},
        "openings": {key: sorted(numbers) for key, numbers in sorted(plate.openings.items())},
        "wires": [[name, [list(line) for line in lines]] for name, lines in wires],
        "renamed": {key: list(names) for key, names in sorted(renamed.items())}}


def cut_as_before(geometry, face_id, wire_edges, record):
    """The outputs of the cut feature ``record``; its pieces keep the keys that they had before an edit."""
    record.parameters.pop(MADE_OF, None)
    from .sketch_cut import _cut_and_name
    names = [(ref.feature_id, ref.output_key) if hasattr(ref, "feature_id") else (None, ref.id) for ref in record.inputs["profile"]]
    wires = [(None, lines) for lines in _openings_of(record)]        # ``name_openings`` gives them their names
    lines, renamed, plate = _known(record)
    now = _openings_now(record.parameters.get(PIECES, {}).get("wires", ()), wires)
    plate = replace(plate, openings={key: {new for old in numbers for new in now[old]} for key, numbers in plate.openings.items()})
    outputs, sides, plate, divided = _cut_and_name(geometry, face_id, wire_edges, {
        key: {names.index(line): at for line, at in beside.items() if line in names} for key, beside in lines.items()},
        renamed, plate, _mark_of(record, geometry))
    if len(outputs) > 1 or PIECES in record.parameters:
        _remember(record, {key: {names[i]: at for i, at in beside.items()} for key, beside in sides.items()}, renamed | divided,
                  plate, wires)
    return outputs


def _openings_now(olds, news):
    """For each old opening the numbers of the new ones that have a line of it."""
    return [{i for i, (_name, new) in enumerate(news) if {tuple(line) for line in lines} & set(new)} for _name, lines in olds]


def _openings_of(record):
    """The names of the lines of each opening of a cut."""
    names = iter([(ref.feature_id, ref.output_key) if hasattr(ref, "feature_id") else (None, ref.id) for ref in record.inputs["profile"]])
    return [list(islice(names, int(size))) for size in record.parameters.get("wire_sizes", ())]


def _names_in_sketch(record, features):
    """For each opening of a cut its name in the sketch, with the sketch, or None."""
    from .sketch_entities import sketch_wire_edge_keys, upgrade_sketch
    from .sketch import SketchDefinition
    known = {}
    for sketch in {owner for lines in _openings_of(record) for owner, _key in lines if owner is not None}:
        if features[sketch].kind == "geometry.sketch.plane":
            try:
                definition = SketchDefinition.from_parameters(features[sketch].parameters)
                known |= {frozenset((sketch, key) for key in sketch_wire_edge_keys(definition, (wire.id,))[0]): [sketch, wire.id]
                          for wire in upgrade_sketch(definition).wires if wire.closed}
            except (GeometryError, LookupError, TypeError, ValueError, AttributeError):  # the sketch is refused, by its own name
                continue
    return [known.get(frozenset(lines)) for lines in _openings_of(record)]


def know_openings_again(records):
    """Before a replay: an opening that has its name in the sketch still is the same one, whatever lines it is drawn with now."""
    features = {record.feature_id: record for record in records}
    for record in records:
        if record.kind == CUT and record.parameters.get(PIECES, {}).get("wires"):
            now = {tuple(name): lines for name, lines in zip(_names_in_sketch(record, features), _openings_of(record)) if name}
            record.parameters[PIECES]["wires"] = [
                [name, [list(line) for line in now.get(tuple(name or ()), lines)]] for name, lines in record.parameters[PIECES]["wires"]]


def _name_openings(features):
    """After a replay: what ``know_openings_again`` needs at the next one."""
    for record in features.values():
        if record.kind == CUT and record.outputs and record.parameters.get(PIECES, {}).get("wires"):
            record.parameters[PIECES]["wires"] = [
                [name, lines] for name, (_old, lines) in zip(_names_in_sketch(record, features), record.parameters[PIECES]["wires"])]


def _mark_of(record, model):
    """The tag that says which edge parts are in an opening of this cut.  The model can have a mark with its number already, from a
    cut whose history is gone; then the cut remembers another one."""
    from ._opening_over_edge import LOOSE_EDGE_TAG
    used = {tag for tags in model.tags.values() for tag in tags}
    mark, more = _own_mark(record), 0
    while mark in used:
        more += 1
        record.parameters[MARK] = mark = f"{LOOSE_EDGE_TAG}:{record.feature_id}.{more}"
    return mark


def _own_mark(record):
    from ._opening_over_edge import LOOSE_EDGE_TAG
    return record.parameters.get(MARK) or f"{LOOSE_EDGE_TAG}:{record.feature_id}"


def take_marks_away(model, records):
    """Before these cuts are made again: an edge part is in an opening as long as the mark of another cut says so."""
    from ._opening_over_edge import LOOSE_EDGE_TAG
    marks = {_own_mark(record) for record in records if record.kind == CUT and record.outputs}
    for ref, tags in list(model.tags.items()):
        if own := marks.intersection(tags):
            others = any(tag.startswith(LOOSE_EDGE_TAG+":") for tag in tags-own)
            model.untag(ref, *own, *(() if others else (LOOSE_EDGE_TAG,)))


def _drawn_lines(record, model, features):
    """``{name: edges}`` of the outline of a cut, or of the whole sketch that it is from.  Other openings can have divided a line."""
    lines, outline = {}, _made_of(record)[0]
    for sketch in dict.fromkeys(sketch for sketch, _key in outline if sketch is not None):
        for key, ref in features.get(sketch).outputs.items():
            if made := model.resolve_ref(ref) if ref.kind == "edge" else ():
                lines[sketch, key] = [part.id for part in _along(model, made)]
    lines.update({(None, key): [key] for sketch, key in outline if sketch is None and key in model.edges})
    return lines


def _sides(record, model, features):
    """``{name: line}``: the edges of the plate on each side of the openings of a cut, and those that a later opening took the plate
    from.  A line of the sketch that is not in the outline of the cut is no side, also when it lies there.
    """
    around = {use.edge for ref in record.outputs.values() for item in model.resolve_ref(ref) if item.id in model.faces
              for loop in (model.faces[item.id].loop, *model.faces[item.id].holes) for use in loop}
    marks = {_own_mark(cut) for cut in _cuts_on_the_plate(record, model, features)}
    around |= {ref.id for ref, tags in model.tags.items() if marks & set(tags) and ref.id in model.edges}
    points = {edge: [freeze_edge(model, edge).evaluate(t) for t in (.5, .25, .75)] for edge in sorted(around)}
    made, names = {}, set(_made_of(record)[0])
    for name, line in _drawn_lines(record, model, features).items():
        if name not in names:                                       # of the outline
            continue
        curves, on = [freeze_edge(model, part) for part in line], []

        def place(point):
            return next(((i, t) for i, curve in enumerate(curves)
                         for t in point_parameters(curve, point, tolerance=4*model.tolerance.length)), None)
        for edge, at in points.items():
            if (middle := place(at[0])) and all(places := [place(point) for point in at[1:]]):
                on.append((middle, edge, places[0] < places[1]))    # it lies along the line, and does not only cross it
        ends = [np.asarray(curve.evaluate(t), dtype=float) for curve, t in ((curves[0], 0.), (curves[-1], 1.))]
        made[name] = _Line(model, [(EntityRef("edge", edge), ahead) for _at, edge, ahead in sorted(on)], ends[1]-ends[0])
    return made


def _cuts_on_the_plate(record, model, features):
    """This cut and the later ones that cut what it has left, or what another feature has made of that."""
    def faces(refs):
        made = [features[ref.feature_id].outputs.get(ref.output_key) if hasattr(ref, "feature_id") else ref for ref in refs]
        return {item for ref in made if ref is not None and ref.kind == "face" for item in model.resolve_ref(ref)}
    chain, left = {record.feature_id: record}, faces(record.outputs.values())
    later = list(features.values())
    for other in later[later.index(record)+1:]:
        inputs = [ref for refs in other.inputs.values() for ref in refs]
        if any(getattr(ref, "feature_id", None) in chain for ref in inputs) or left & faces(inputs):
            chain[other.feature_id] = other
            left |= faces(other.outputs.values())
    return [cut for cut in chain.values() if cut.kind == CUT]


def outline_part(curve):
    """What is remembered of a line or a circular arc of an outline: two or three points on it."""
    return [tuple(map(float, curve.evaluate(t))) for t in ((0., 1.) if isinstance(curve, LinePath) else (0., .5, 1.))]


def _domain(outlines, support, tolerance):
    """The piece with these remembered outlines, or None where it is not in the plane of the plate any more."""
    def curve(part):
        if len(part) == 3:
            try:
                frame = arc_frame(*part)
            except DegenerateArcError:                              # too flat to be told from a line
                return LinePath(tuple(part[0]), tuple(part[2]))
            return EllipticArc(frame.center, frame.radius*frame.e1, frame.radius*frame.e2, 0., frame.sweep)
        return LinePath(*map(tuple, part))
    origin, normal = np.asarray(support.origin), np.asarray(support.normal)
    if any(abs(float((np.asarray(point)-origin) @ normal)) > 100*tolerance for loop in outlines for part in loop for point in part):
        return None
    return MaterialDomain(0, support, tuple(tuple(ArrangementPath(curve(part)) for part in loop) for loop in outlines))


def _common_area(first, second, tolerance):
    """The area that two plates in one plane have in common; 0. only if they have nothing in common.

    It is bounded by parts of their outlines.  Between two places where one outline meets the other, a part bounds it when the
    points beside it are in both plates on one side and not on the other.  That is asked away from the middle, where a round
    line often touches; and a place where they only touch may be found from one of the two lines only, so both are asked.
    """
    if first is None or second is None:
        return 0.
    boxes = [np.array([path.curve.bounds() for loop in domain.boundaries for path in loop]) for domain in (first, second)]
    lower, upper = np.maximum(*(box[:, 0].min(axis=0) for box in boxes)), np.minimum(*(box[:, 1].max(axis=0) for box in boxes))
    if np.any(lower > upper+100*tolerance):
        return 0.
    normal = np.asarray(first.support.normal, dtype=float)

    def holds(domain, point):
        outer, *holes = domain.boundaries
        at = domain.support.local_uv(point)
        return (domain.contains_loop(outer, at, tolerance, boundary=False)
                and not any(domain.contains_loop(hole, at, tolerance, boundary=True) for hole in holes))
    curves = [[path.curve for loop in domain.boundaries for path in loop] for domain in (first, second)]
    meet = {}
    for own in (0, 1):
        for i, curve in enumerate(curves[own]):
            for k, line in enumerate(curves[1-own]):
                for here, there in curve_junctions(curve, line, tolerance=tolerance):
                    meet.setdefault((own, i), set()).add(float(here))
                    meet.setdefault((1-own, k), set()).add(float(there))
    parts, origin = [], None
    for own, (one, other) in enumerate(((first, second), (second, first))):
        for i, curve in enumerate(curves[own]):
            at = sorted({0., 1., *meet.get((own, i), ())})
            inward = None                                           # the side of the line that the plate is on: 1. is left
            for a, b in sorted(zip(at, at[1:]), key=lambda part: part[0]-part[1]):       # told best beside the longest part
                start, middle, end = (np.asarray(curve.evaluate(t), dtype=float) for t in (a, (a+b)/2, b))
                length = max(float(np.linalg.norm(end-start)), float(np.linalg.norm(end-middle)))
                if length <= 100*tolerance:
                    continue
                t = a+.382*(b-a)
                beside, tangent = curve.evaluate(t), np.subtract(curve.evaluate(t+1e-6*(b-a)), curve.evaluate(t-1e-6*(b-a)))
                step = np.cross(normal, tangent)*(10*tolerance/float(np.linalg.norm(tangent)))
                if inward is None:
                    inward = 1. if holds(one, beside+step) else -1.
                if not holds(other, beside+inward*step):
                    continue
                if own and not holds(other, beside-inward*step):    # on both outlines: taken with the first
                    continue
                origin = start if origin is None else origin
                parts.append(inward*_swept_area(start-origin, middle-origin, end-origin, normal))
    return max(sum(parts), tolerance**2) if parts else 0.


def _area(domain):
    """The area of a plate: of its outline without its holes."""
    normal, sizes = np.asarray(domain.support.normal, dtype=float), []
    for loop in domain.boundaries:
        points = [[np.asarray(path.curve.evaluate(t), dtype=float) for t in (0., .5, 1.)] for path in loop]
        sizes.append(abs(sum(_swept_area(*(point-points[0][0] for point in part), normal) for part in points)))
    return sizes[0]-sum(sizes[1:])


def _swept_area(start, middle, end, normal):
    """The signed area between the origin and a line or a circular arc."""
    chord = end-start
    width, height = float(np.linalg.norm(chord))/2, float(np.linalg.norm(middle-(start+end)/2))
    area = float(np.cross(start, end) @ normal)/2
    if height > 1e-12*max(width, height):
        half = 2*np.arctan2(height, width)                          # of the angle of the arc
        radius = (width*width+height*height)/(2*height)
        side = np.sign(float(np.cross(middle-start, end-middle) @ normal))
        area += side*radius*radius*(half-np.sin(half)*np.cos(half))
    return float(area)


def _beside_the_same_plate(now, before, tolerance):
    """A test whether a new and an old piece, with nothing in common, are beside the same edges of the plate."""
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
    now = {i: _domain(outlines, plate.support, tolerance) for i, outlines in plate.outlines.items()}
    then = {key: _domain(before.outlines[key], plate.support, tolerance) for key in olds if key in before.outlines}
    common = {(i, key): _common_area(now[i], then[key], tolerance) for i in new for key in then}
    # a strip as narrow as the rounding of a line that has not moved is nothing
    common = {(i, key): area for (i, key), area in common.items() if area > 100*tolerance*np.sqrt(_area(now[i]))}
    parent = {}
    for (i, key), _size in sorted(common.items(), key=lambda item: (item[1], item[0][1])):
        parent[i] = key                                             # the largest is the last

    def moved_with_its_opening(i, key):
        """The new piece has some plate of the old piece ``key`` because the opening between two pieces has moved a little."""
        mine = parent[i]
        between = plate.openings[i] & before.openings.get(mine, set()) & before.openings.get(key, set())
        rest = [j for j in new if parent.get(j) == key and between & plate.openings[j]]
        return (bool(rest) and {pair[1] for pair in common if pair[0] == i} == {mine, key}
                and 2*common[i, key] <= min(common[i, mine], max(common[j, key] for j in rest)))
    held = {pair for pair in common if parent[pair[0]] == pair[1] or not moved_with_its_opening(*pair)}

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

    Asked of the lines of the whole sketch: an edit has already given the sketch the lines that it will have.
    """
    outline, sizes = _made_of(record)
    if set(record.outputs) != {"face"}:
        return not record.outputs
    drawn = [EntityRef("edge", key) for sketch, key in outline if sketch is None]
    for sketch in {sketch for sketch, _key in outline if sketch is not None}:
        drawn.extend(ref for ref in model.features.get(sketch).outputs.values() if ref.kind == "edge")
    lines = {ref.id for item in drawn for ref in model.resolve_ref(item)}
    faces = [model.faces[ref.id] for ref in model.resolve_ref(record.outputs["face"])]
    if any(use.edge in lines for face in faces for use in face.loop):
        return False
    own = [hole for face in faces for hole in ({use.edge for use in loop} for loop in face.holes) if hole & lines]
    # an outline of two lines has one of them in two parts, which are not the sketch's
    return len(own) >= len(sizes) and all(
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


class _Line:
    """The parts of one line, in its order, each with whether it runs along the line; ``way`` is from the start of the line to its
    end as it is drawn, or None where that is not known.
    """

    def __init__(self, model, parts, way):
        self.model, self.parts, self.way = model, list(parts), way
        self.refs = [ref for ref, _ahead in self.parts]
        self.points = [_points_on(model, ref)[::1 if ahead else -1] for ref, ahead in self.parts]
        edges = [(model.edges[ref.id], ahead) for ref, ahead in self.parts]
        self.vertices = [(edge.start, edge.end) if ahead else (edge.end, edge.start) for edge, ahead in edges]

    @classmethod
    def of_edge(cls, model, refs):
        """The parts that one edge has been divided into."""
        left = {ref: (model.edges[ref.id].start, model.edges[ref.id].end) for ref in refs}
        starts = [start for start, _end in left.values()]
        ends = [end for _start, end in left.values()]
        first = [start for start in starts if start not in ends]
        directed = len(first) == 1 and len(set(starts)) == len(starts)
        at = first[0] if directed else next((v for v in starts+ends if (starts+ends).count(v) == 1), starts[0])
        parts = []
        while left:
            ref = next((ref for ref, pair in left.items() if at in pair), None)
            if ref is None:                                         # no chain: its order is not known
                return cls(model, [(ref, True) for ref in refs], None)
            start, end = left.pop(ref)
            parts.append((ref, start == at))
            at = end if start == at else start
        line = cls(model, parts, None)
        if directed and all(ahead for _ref, ahead in parts):
            line.way = line.points[-1][-1]-line.points[0][0]
        return line

    def turned(self):
        return _Line(self.model, [(ref, not ahead) for ref, ahead in self.parts[::-1]], None if self.way is None else -self.way)


def _points_on(model, ref):
    return model.sample_edge(ref.id, [0., .25, .5, .75, 1.])


class _Openings:
    """Which cuts have a side on an edge or at a point, or have taken the plate from an edge, and which edges of the plate end or
    are divided at a point; ``plate`` has the parts of each of these by a name."""

    def __init__(self, model, records, sides, plate):
        self.model = model
        self.of_mark = {_own_mark(record): record.feature_id for record in records if record.kind == CUT}
        self.edges, self.points = {}, {}
        for cut, lines in sides.items():
            for line in lines.values():
                for ref, ends in zip(line.refs, line.vertices):
                    self.edges.setdefault(ref, set()).add(cut)
                    for vertex in ends:
                        self.points.setdefault(vertex, set()).add(cut)
        for name, refs in plate.items():
            for ref in refs:
                for vertex in (model.edges[ref.id].start, model.edges[ref.id].end):
                    self.points.setdefault(vertex, set()).add(name)

    def row(self, line, own):
        """``(parts, breaks)`` of a line, each with its cuts, without ``own``, which is the line itself or the cut that it is a side of."""
        from ._opening_over_edge import LOOSE_EDGE_TAG
        parts, breaks = [], []
        for ref in line.refs:
            marks = {self.of_mark.get(tag, tag) for tag in self.model.tags.get(ref, ()) if tag.startswith(LOOSE_EDGE_TAG+":")}
            parts.append((bool(self.model.faces_using_edge(ref.id)), (marks | self.edges.get(ref, set()))-{own}))
        for (_start, end), (start, _end) in zip(line.vertices, line.vertices[1:]):
            breaks.append((end == start, (self.points.get(end, set()) | self.points.get(start, set()))-{own}))
        return parts, breaks


def _drawn_alike(first, second):
    """Both lines are drawn in the same direction, or in one that is turned by less than a right angle."""
    return first.way is not None and second.way is not None and float(first.way @ second.way) > 0


def _same_row(first, second, before, after, own, tolerance):
    """The two lines have the same parts in the same order, in openings of the same cuts, and each cut is at one place only."""
    if len(first.refs) != len(second.refs) or not _drawn_alike(first, second):
        return False
    parts, breaks = row = before.row(first, own)
    if row != after.row(second, own):
        return False
    for i, (_joined, cuts) in enumerate(breaks):                    # nothing tells what divides it here: it is where it was
        if not cuts and max(np.abs(first.points[i][-1]-second.points[i][-1]).max(),
                            np.abs(first.points[i+1][0]-second.points[i+1][0]).max()) > tolerance:
            return False
    for cut in set().union(*(cuts for _beside, cuts in parts), *(cuts for _joined, cuts in breaks)):
        on = [i for i, (_beside, cuts) in enumerate(parts) if cut in cuts]
        at = [i for i, (_joined, cuts) in enumerate(breaks) if cut in cuts]
        if len(on) > 1 or (any(i not in (on[0]-1, on[0]) for i in at) if on else len(at) > 1):
            return False
    return True


class _Followed:
    """An old line and the same line now, and what the parts of the old one lead to.

    * one old part is all of the line, and leads to all of it;
    * the parts lead one to one when there are the same ones, in openings of the same cuts (``_same_row``);
    * what lies between two places where the line began, ended or was divided, and still does, has not moved.  One part there leads to
      all that is there now, unless some of it was in an opening and is in the opening of another cut.  Several do too, and what is on
      them has to be on all of them;
    * every other part is uncertain.  It leads to all parts of the line, and what is on it has to be on all parts of the old one.

    ``runs`` has the old and new parts that belong together, by their numbers from and to, without the uncertain ones.
    """

    def __init__(self, first, second, before, after, own, tolerance):
        same = second.parts and _same_row(first, second, before, after, own, tolerance)
        if second.parts and not _drawn_alike(first, second) and float(
                (first.points[-1][-1]-first.points[0][0]) @ (second.points[-1][-1]-second.points[0][0])) < 0:
            second = second.turned()
        self.first, self.second, count, now = first, second, len(first.parts), len(second.parts)
        if not now:
            self.runs = []
        elif count == 1:
            self.runs = [(0, 1, 0, now)]
        elif same:
            self.runs = [(i, i+1, i, i+1) for i in range(count)]
        else:
            self.runs = [run for run in self._in_place(tolerance) if not self._other_opening(run, before, after, own)]
        in_place = {j for _i, _i_end, j, j_end in self.runs for j in range(j, j_end)}
        if len(in_place) < now and sum(i_end-i for i, i_end, *_rest in self.runs) == count:
            self.runs = []                                          # the line has more now than what it was
        sure = {i for i, i_end, *_rest in self.runs for i in range(i, i_end)}
        self.uncertain = [ref for i, ref in enumerate(first.refs) if i not in sure]
        self.elsewhere = set()                                      # old parts that another line decides about
        self.before, self.after, self.tolerance = before, after, tolerance

    def _other_opening(self, run, before, after, own):
        """Some of it was in an opening, and is in the opening of another cut now."""
        i, i_end, j, j_end = run
        then, now = before.row(self.first, own)[0], after.row(self.second, own)[0]

        def over(a, x, b, y):
            curve = freeze_edge(b.model, b.refs[y].id)
            return any(point_parameters(curve, point, tolerance=4*b.model.tolerance.length) for point in a.points[x][1:-1])
        return any(then[x][1] and now[y][1] and not then[x][1] & now[y][1] and (
            over(self.first, x, self.second, y) or over(self.second, y, self.first, x)) for x in range(i, i_end) for y in range(j, j_end))

    def _in_place(self, tolerance):
        def near(a, b):
            return np.abs(a-b).max() <= tolerance
        first, second = self.first.points, self.second.points

        def length(line, a, b):
            return sum(line.model.edge_length(ref.id) for ref in line.refs[a:b])

        def lies_on(line, a, b, other, c, d):
            curves = [freeze_edge(other.model, ref.id) for ref in other.refs[c:d]]
            return all(any(point_parameters(curve, point, tolerance=4*tolerance) for curve in curves)
                       for points in line.points[a:b] for point in points)
        made, i = [], 0
        for i_end in range(1, len(first)+1):
            start = next((j for j, points in enumerate(second) if near(first[i][0], points[0])), None)
            end = next((j for j, points in enumerate(second) if near(first[i_end-1][-1], points[-1])), None)
            if start is not None and end is not None and start <= end:
                parts = (*zip(first[i:i_end], first[i+1:i_end]), *zip(second[start:end+1], second[start+1:end+1]))
                # nothing between them is cut away, and it is the same line still, in the same place
                if (all(near(a[-1], b[0]) for a, b in parts)
                        and abs(length(self.first, i, i_end)-length(self.second, start, end+1)) <= 100*tolerance
                        and lies_on(self.first, i, i_end, self.second, start, end+1)):
                    made.append((i, i_end, start, end+1))
                    i = i_end
                    continue
            if i_end < len(first) and any(near(first[i_end][0], points[0]) for points in second):
                i = i_end                                           # what comes next begins where a part begins now
        return made

    def groups(self):
        """The old parts that belong together: what is on one of them has to be on all."""
        return [set(self.first.refs[i:i_end]) for i, i_end, *_rest in self.runs if i_end-i > 1]

    def leads(self):
        """``[(old, news)]`` for all parts of the old line."""
        return [(ref, tuple(self.second.refs[j:j_end])) for i, i_end, j, j_end in self.runs for ref in self.first.refs[i:i_end]] + [
            (ref, tuple(self.second.refs)) for ref in self.uncertain]

    def points(self):
        """``[(old, new)]`` for the points at the ends of the runs, and None for those between their parts.  A point of an uncertain part
        leads to one at the same place, if that is an end of the line too or in openings of the same cuts, else to None."""
        old, new, made = self.first.vertices, self.second.vertices, []
        for i, i_end, j, j_end in self.runs:
            pairs = [(old[i][0], new[j][0]), (old[i_end-1][1], new[j_end-1][1])]
            made += [*pairs, *((vertex, None) for vertex in sorted(
                {vertex for pair in old[i:i_end] for vertex in pair}-{vertex for vertex, _new in pairs}))]
        sure, there = {vertex for vertex, _new in made}, [
            (vertex, at[side], (i, side) in ((0, 0), (len(new)-1, -1)))
            for i, (ends, at) in enumerate(zip(new, self.second.points)) for side, vertex in zip((0, -1), ends)]
        for i, (ref, ends, at) in enumerate(zip(self.first.refs, old, self.first.points)):
            for side, vertex in zip((0, -1), ends) if ref in self.uncertain else ():
                if vertex not in sure:
                    last = (i, side) in ((0, 0), (len(old)-1, -1))
                    made.append((vertex, next((now for now, place, last_now in there if np.abs(place-at[side]).max() <= self.tolerance and (
                        last and last_now or self.before.points.get(vertex) == self.after.points.get(now))), None)))
        return made

    def turned(self):
        """The old parts that lead to one part that runs the other way along the line."""
        return {self.first.refs[i] for i, i_end, j, j_end in self.runs if (i_end-i, j_end-j) == (1, 1)
                and self.first.parts[i][1] != self.second.parts[j][1]}

    def parts_for(self, edges):
        """What a member that is on these old parts of the line, and on nothing else of it, is on now; None where that is not certain."""
        if len(edges) == len(self.first.parts):
            return self.second.parts
        made = []
        for i, i_end, j, j_end in self.runs:
            on = [ref.id in edges for ref in self.first.refs[i:i_end]]
            if any(on):
                if not all(on):
                    return None
                made += self.second.parts[j:j_end]
        return None if edges.intersection(ref.id for ref in self.uncertain) else made


class _Lines:
    """What the parts of the old lines lead to; a part can be on several lines, which have to say the same."""

    def __init__(self, before, after, tolerance):
        self.before, self.after, self.tolerance, self.lines = before, after, tolerance, []

    def add(self, first, second, own=None):
        self.lines.append(_Followed(first, second, self.before, self.after, own, self.tolerance))

    def nowhere(self):
        """The old parts that lead nowhere: it is not certain where, or their line is not there any more."""
        said = {}
        for line in self.lines:
            for old, news in line.leads():
                said.setdefault(old, set()).add(frozenset(news))
        lost, more = set(), {old for old, answers in said.items() if len(answers) > 1 or not all(answers)}
        together = [(group, group) for line in self.lines for group in line.groups()]
        together += [(set(line.first.refs), set(line.uncertain)) for line in self.lines if line.uncertain]
        while more:                                                 # and those that belong together with one of them
            lost |= more
            more = {old for group, olds in together if group & lost for old in olds}-lost
        return lost

    def points(self):
        """``{old: new}`` for the points of the old lines, and None where the lines of a point do not say the same."""
        made = {}
        for line in self.lines:
            for old, new in line.points():
                made.setdefault(old, set()).add(new)
        return {old: next(iter(news)) if len(news) == 1 else None for old, news in made.items()}


def cut_lineage(records, replayed, geometry, working, baseline=(), only_cuts=True):
    """``(leads, superseded, lines, points)`` of a replay from ``geometry`` to ``working``; empty without a cut over an edge.

    ``lines`` holds what the parts of the edges of the plate and the sides of the openings lead to, and ``points`` what their points do.
    ``baseline`` holds the references that a full replay started from; an incremental replay has none.  With ``only_cuts`` no other
    feature divides plates or edges.
    """
    _name_openings(replayed)
    history, new_history = geometry.replacement_history(), working.replacement_history()
    exact = {ref for record in records for ref in record.outputs.values()} | _divided_by_features(geometry, records)
    cut_faces = {item for record in records if record.kind == CUT for ref in record.outputs.values() for item in geometry.resolve_ref(ref)}

    def edges_of_cuts(model, records, inside=False):
        """The edges of the plates that have a cut over an edge, or with ``inside`` any cut."""
        crossing = [record for record in records if record.kind == CUT and record.outputs and (inside or crosses((record,), model))]
        faces = {item.id for record in crossing for ref in record.outputs.values() for item in model.resolve_ref(ref)}
        return {EntityRef("edge", use.edge) for face in faces for loop in (model.faces[face].loop, *model.faces[face].holes) for use in loop}
    cut_edges = edges_of_cuts(geometry, records)

    def in_cut(ref, model=geometry, edges=cut_edges):
        return ref in edges or any(map(_is_mark, model.tags.get(ref, ())))

    def by_cut(ref):
        """Whether a cut has replaced this, and nobody by hand."""
        made = geometry.resolve_ref(ref)
        return not only_cuts or bool(made) and all(item in exact if item.kind == "face" else in_cut(item) for item in made)
    superseded = {ref for ref in baseline if ref in history and (
        ref not in new_history and working.resolve_ref(ref) == (ref,) or ref in new_history and new_history[ref] != history[ref]) and by_cut(ref)}
    if not superseded and not crosses(records, geometry) and not crosses(replayed.values(), _Replayed(working, replayed)):
        return {}, superseded, (), {}
    refuse_another_plate(records, geometry)
    leads = {}
    before = {record.feature_id: record for record in records}
    for record in replayed.values():
        gone = [ref for refs in record.inputs.values() for ref in refs
                if isinstance(ref, EntityRef) and geometry.resolve_ref(ref) and not working.resolve_ref(ref)]
        if gone and record.state == "blocked" and before.get(record.feature_id) and before[record.feature_id].outputs:
            raise GeometryError(f"feature {record.feature_id} names {gone[0]} by its number, and the edited cut makes it again; "
                                "bind the feature to the output of the cut")
        for ref in (ref for refs in record.inputs.values() for ref in refs if hasattr(ref, "feature_id")):
            source = replayed[ref.feature_id]
            if (record.state == "blocked" and source.state == "ok" and ref.output_key not in source.outputs and source.kind != CUT
                    and before.get(record.feature_id) and before[record.feature_id].state == "ok"):
                raise GeometryError(f"feature {record.feature_id} is made from {ref.output_key} of feature {ref.feature_id}, which the edit "
                                    "makes again with other parts; take the feature away before the edit, and make it again after it")
            if source.kind == CUT and source.outputs and ref.output_key not in source.outputs and not record.suppressed:
                raise GeometryError(f"feature {record.feature_id} is on a piece of the plate that the edited cut "
                                    f"{ref.feature_id} does not leave any more")

    def lead(old, made):
        if old in new_history:                                      # the replay itself divided it, and wrote it down
            made = new_history[old] if baseline else working.resolve_ref(old)
        if old not in made:
            leads[old] = tuple(made)

    roots = [(geometry.resolve_ref(ref), working.resolve_ref(ref)) for ref in sorted(superseded, key=lambda r: (r.kind, r.id))]
    sketches = {sketch for record in records if record.kind == CUT for sketch, _key in _made_of(record)[0]}
    drawn = []                                                      # the lines of the sketches, which can be sides themselves
    for record in records:
        if record.kind != CUT:
            for key, ref in record.outputs.items():
                new = replayed[record.feature_id].outputs.get(key)
                (drawn if record.feature_id in sketches and ref.kind == "edge" else roots).append(
                    (geometry.resolve_ref(ref), () if new is None else working.resolve_ref(new)))
    for olds, news in roots:
        kinds = {ref.kind for ref in (*olds, *news)}
        if olds == news or not news or len(olds) == len(news) == 1:
            continue
        if kinds == {"face"}:
            if only_cuts and len(olds) > 1 and not exact.issuperset(olds):
                raise GeometryError(f"plate {next(ref.id for ref in olds if ref not in exact)} was divided without a feature, "
                                    "and the edit would undo that; take the change back before the edit")
            for old in olds:
                lead(old, news)
    copied = {item for record in records if is_copy(record) for ref in record.outputs.values() for item in geometry.resolve_ref(ref)}
    beside, cut_now = [], {item for record in replayed.values() if record.kind == CUT
                           for ref in record.outputs.values() for item in working.resolve_ref(ref)}
    for olds, news in roots:                                        # a plate beside the cut whose edges got other parts
        if len(olds) == len(news) == 1 and olds != news and olds[0].kind == news[0].kind == "face":
            loops = [[len(loop) for loop in (face.loop, *face.holes)]
                     for face in (geometry.faces[olds[0].id], working.faces[news[0].id])]
            if loops[0] != loops[1]:
                lead(olds[0], news)
                if olds[0] not in cut_faces and news[0] not in cut_now and olds[0] not in copied:
                    beside.append((olds[0], news[0]))
    sides = []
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
                if only_cuts and not exact.issuperset(olds):
                    raise GeometryError(f"the plate of cut {record.feature_id} was divided without a feature, "
                                        "and the edit would undo that; take the change back before the edit")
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
                _remember(new, lines, renamed, plate, new.parameters[PIECES].get("wires", ()))
        if not baseline and new.outputs == record.outputs:          # nothing was made again
            continue
        sides.append((record, new))
    old_sides, new_sides, edge_roots = {}, {}, [pair for pair in roots if {ref.kind for ref in (*pair[0], *pair[1])} == {"edge"}]
    for record, new in sides:
        old_sides[record.feature_id] = _sides(record, geometry, before)
        new_sides[record.feature_id] = _sides(new, working, replayed)
    lines = _Lines(*(_Openings(model, cuts, made, {("edge", i): pair[which] for i, pair in enumerate(edge_roots)}) for which, model, cuts, made in (
        (0, geometry, records, old_sides), (1, working, replayed.values(), new_sides))), working.tolerance.length)
    edges, bound = set(), set()                                     # of the plate; points that the features themselves name
    still = set()                                                   # points of lines that have the same parts as before
    for olds, news in (*roots, *drawn):
        if len(olds) == len(news) == 1:
            bound.update((geometry.edges[olds[0].id].start, geometry.edges[olds[0].id].end) if olds[0].kind == "edge" else
                         (olds[0].id,) if olds[0].kind == "vertex" else ())
    on_sides = {ref for made in old_sides.values() for line in made.values() for ref in line.refs}
    for i, (olds, news) in enumerate(edge_roots):
        if only_cuts and len(olds) > 1 and olds != news and (by_hand := [ref.id for ref in olds if ref not in exact and not in_cut(ref)]):
            raise GeometryError(f"edge {by_hand[0]} was divided without a feature, and the edit would undo that; take the change back before the edit")
        if news:
            edges.update(olds, news)
            if olds != news or on_sides.intersection(olds):
                lines.add(_Line.of_edge(geometry, olds), _Line.of_edge(working, news), ("edge", i))
            else:
                still.update(vertex for ref in olds for vertex in (geometry.edges[ref.id].start, geometry.edges[ref.id].end))
    plain = {line.first.refs[0] for line in lines.lines if len(line.first.refs) == len(line.second.refs) == 1}
    for record, new in sides:
        for name, line in old_sides[record.feature_id].items():
            # The old parts are still in the model: a side that is its own line of the sketch can have been there before.
            line = _without(line, edges, _own_mark(record))
            made = new_sides[record.feature_id].get(name)
            made = _without(made, edges, _own_mark(new)) if made else _Line(working, (), None)
            if line.parts and line.refs != made.refs:
                plain.difference_update(line.refs)
                lines.add(line, made, record.feature_id)
            else:
                still.update(vertex for ends in line.vertices for vertex in ends)
    known = {ref for line in lines.lines for ref in line.first.refs}
    known_now = {ref for line in lines.lines for ref in line.second.refs}
    known |= {ref for ref in new_history if ref.kind == "edge"}
    known_now |= {ref for ref in superseded if ref.kind == "edge"}
    if beside:
        known |= _divided_by_features(geometry, records)
        known_now |= _divided_by_features(working, replayed.values())
    around = [edges_of_cuts(geometry, records, True), edges_of_cuts(working, replayed.values(), True)] if beside else ()
    for old, new in beside if only_cuts else ():                    # only the lines have got other parts
        rest = [sorted(sum(not (ref in on or in_cut(ref, model, its)) for ref in (EntityRef("edge", use.edge) for use in loop))
                       for loop in (face.loop, *face.holes))
                for face, on, model, its in ((geometry.faces[old.id], known, geometry, around[0]),
                                             (working.faces[new.id], known_now, working, around[1]))]
        if rest[0] != rest[1]:
            raise GeometryError(f"plate {old.id} was changed without a feature (a hole was made or an edge was divided), and the edit would "
                                "undo that; take the change back before the edit")
    known = {ref for line in lines.lines for ref in line.first.refs}
    loose = _Lines(lines.before, lines.after, lines.tolerance)      # what is on a side follows the plate, and not the drawing
    for olds, news in drawn:
        if olds != news and news and not len(olds) == len(news) == 1 and not known.issuperset(olds):
            loose.add(_Line.of_edge(geometry, olds), _Line.of_edge(working, news))
    for line in loose.lines:
        line.elsewhere = known
    points, stay = {}, staying(replayed, working, bool(baseline))
    for found in (lines, loose):
        lost = found.nowhere()
        for line in found.lines:
            for old, news in line.leads():
                if old not in leads and old not in plain and old not in line.elsewhere:
                    lead(old, () if old in lost else news)
        for old, new in found.points().items():
            if found is lines:
                points[EntityRef("vertex", old)] = None if new is None or old in still and new != old else EntityRef("vertex", new)
            old = EntityRef("vertex", old)
            if old.id not in bound and old.id not in still and old not in leads and old not in stay:
                lead(old, () if new is None else (EntityRef("vertex", new),))
    return leads, superseded, (*lines.lines, *loose.lines), points


def staying(replayed, working, full):
    """The points that are in use after the replay, by what the features have made or name; a full replay starts without old ones."""
    from .features import _entity_closure_refs
    if full:
        return {EntityRef("vertex", vertex) for vertex in working.vertices}
    refs = [ref for record in replayed.values() for ref in record.outputs.values()]
    refs += [ref for record in replayed.values() for named in record.inputs.values() for ref in named if isinstance(ref, EntityRef)]
    return {ref for ref in _entity_closure_refs(refs, working) if ref.kind == "vertex"}


def _by_hand(what, identifier):
    return GeometryError(f"{what} {identifier} was changed without a feature (a point was moved, a hole was made or the plate was turned), and the "
                         "edit would undo that; take the change back before the edit")


def refuse_changed(records, geometry, working, replayed, copies, deleted=()):
    """Refuse a replay that changes plates and points which the edited features have nothing to do with: they were changed by hand.

    ``copies`` holds the outputs that ``copied_as`` has found.  The plates that are cut are not compared here: a cut over an edge knows their shape (``refuse_changed_plates``).
    """
    if not crosses(records, geometry) and not crosses(replayed.values(), _Replayed(working, replayed)):
        return
    from .features import _entity_closure_refs
    edited = {record.feature_id for record in records if record.state != "ok"}
    cut = {item for record in records if record.kind == CUT for ref in record.outputs.values() for item in geometry.resolve_ref(ref)}
    named = {}                                                      # by a feature that is edited, or after one

    def parts(ref, model, features):
        if hasattr(ref, "feature_id"):
            ref = features[ref.feature_id].outputs.get(ref.output_key)
        return () if ref is None else model.resolve_ref(ref)
    features = {record.feature_id: record for record in records}
    touched = {(model is geometry, item.id) for model, made in ((geometry, _divide(records)), (working, _divide(replayed.values()))) for record in made
               if record.kind != CUT and record.feature_id in edited for ref in record.outputs.values() for item in model.resolve_ref(ref)
               if item.kind == "face"}
    touched |= {(old, ref.id) for ref in deleted if ref.kind == "face" for old in (True, False)}
    undone = _entity_closure_refs([ref for ref in deleted if geometry.resolve_ref(ref) == (ref,)], geometry)

    def turned(old, new):
        """Whether a plate shows its other side, and no feature that is new, edited or deleted has done it."""
        return not {(True, old), (False, new)} & touched and _turned(geometry, old, working, new)
    for record in records:
        new = replayed[record.feature_id]
        if is_copy(record) and record.state == new.state == "ok":
            for key, ref in record.outputs.items():
                now = new.outputs.get(key) or copies.get((record.feature_id, key))
                source = int(key.rsplit("/", 1)[-1]) if ref.kind == "face" else None
                if now is None or source not in geometry.faces or ref.id not in geometry.faces or now.id not in working.faces:
                    continue
                name = next(name for name, value in new.outputs.items() if value == now)
                source_now = working.resolve_ref(EntityRef("face", int(name.rsplit("/", 1)[-1])))
                if {(True, source), (True, ref.id), (False, now.id), *((False, item.id) for item in source_now)} & touched:
                    continue
                if len(source_now) == 1 and not _turned(geometry, source, working, source_now[0].id) and _turned(
                        geometry, source, geometry, ref.id) != _turned(working, source_now[0].id, working, now.id):
                    raise _by_hand("plate", ref.id)
            if not _copy_as_made(geometry, record, records[records.index(record)+1:]):
                raise GeometryError(f"what feature {record.feature_id} has copied was changed without a feature (a point was moved, a hole was made or an "
                                    "edge was divided), and the edit would undo that; take the change back before the edit")
    # What is made from the parts of a divided edge changes with them; the roles of its edges tell whether it has got a hole.
    divided = {record.feature_id for record in records if record.kind not in (CUT, "geometry.face", "geometry.plate") and any(
        len(parts(ref, model, its)) > 1 for refs in record.inputs.values() for ref in refs if ref.kind == "edge"
        for model, its in ((geometry, features), (working, replayed)))}
    for record in records:
        if record.feature_id not in edited and any(ref.feature_id in edited if hasattr(ref, "feature_id") else ref in named
                                                   for refs in record.inputs.values() for ref in refs):
            edited.add(record.feature_id)
        if record.feature_id in edited:
            named |= dict.fromkeys(item for ref in record.outputs.values() for item in (ref, *geometry.resolve_ref(ref)))
    tolerance = working.tolerance.length

    def places(model, face):
        face = model.faces[face]
        return [np.array([model.vertex_position(vertex) for vertex in sorted({
            vertex for use in loop for vertex in _points_of(model, use.edge)})]) for loop in (face.loop, *face.holes)]

    def on(model, face, points):
        curves = [freeze_edge(model, use.edge) for loop in (model.faces[face].loop, *model.faces[face].holes) for use in loop]
        return all(any(point_parameters(curve, point, tolerance=4*tolerance) for curve in curves) for point in points)

    def alike(old, new):
        first, second = places(geometry, old), places(working, new)
        return len(first) == len(second) and not turned(old, new) and all(on(model, face, [point for use in (
            use for loop in (other.faces[its].loop, *other.faces[its].holes) for use in loop) for point in other.sample_edge(use.edge, [0., .5, 1.])])
            for model, face, other, its in ((working, new, geometry, old), (geometry, old, working, new)))
    made = {ref for record in records for ref in record.outputs.values() if ref.kind == "edge"}
    made |= {item for ref in made for item in geometry.resolve_ref(ref)}
    for record in records:                                          # a hole beside an opening that was inside the plate
        new = replayed[record.feature_id]
        if record.kind != CUT or SHAPE in record.parameters or new.outputs == record.outputs or not new.outputs:
            continue
        sides = None
        for face in {item.id for ref in record.outputs.values() for item in geometry.resolve_ref(ref)}:
            for hole in geometry.faces[face].holes:
                refs = {EntityRef("edge", use.edge) for use in hole}
                if refs & made:
                    continue
                if sides is None:
                    sides = {ref for cut in records if cut.kind == CUT for line in _sides(cut, geometry, features).values() for ref in line.refs}
                points = [point for ref in refs for point in geometry.sample_edge(ref.id, [0., .5, 1.])]
                if not refs & sides and not any(on(working, item.id, points) for ref in new.outputs.values() for item in working.resolve_ref(ref)):
                    raise GeometryError(f"the plate of cut {record.feature_id} was changed without a feature (a hole was made), and the edit would "
                                        "undo that; take the change back before the edit")
    for record in records:
        if record.feature_id in edited or record.kind == CUT:
            continue
        for key, ref in record.outputs.items() if record.feature_id in divided else ():
            now = replayed[record.feature_id].outputs.get(key)
            if ref.kind == "face" and now is not None and ref.id in geometry.faces and now.id in working.faces and turned(ref.id, now.id):
                raise _by_hand("plate", ref.id)
        for key, ref in record.outputs.items() if record.feature_id not in divided else ():
            now = replayed[record.feature_id].outputs.get(key) or copies.get((record.feature_id, key))
            olds, news = geometry.resolve_ref(ref), () if now is None else working.resolve_ref(now)
            if len(olds) != 1 or len(news) != 1 or olds == news or olds[0] in cut or olds[0] in undone:
                continue
            old, new = olds[0].id, news[0].id
            if ref.kind == "vertex" and (record.feature_id, key) not in copies and np.abs(np.asarray(geometry.vertex_position(old))-working.vertex_position(new)).max() > tolerance or (
                    ref.kind == "face" and not alike(old, new)):
                raise _by_hand("point" if ref.kind == "vertex" else "plate", old)


def refuse_vanished(geometry, working, records, replayed):
    """Refuse a replay after which something is on nothing any more, where the feature that made its edge, point or plate is still there."""
    from .features import _entity_closure_refs
    here = {record.feature_id for record in records if record.state == "ok" and replayed[record.feature_id].state == "ok" and record.kind != CUT}
    refs = _entity_closure_refs([ref for record in records if record.feature_id in here for ref in record.outputs.values()], geometry)
    cut = {item for record in records if record.kind == CUT for ref in record.outputs.values() for item in geometry.resolve_ref(ref)}
    refs -= cut
    gone = {ref for ref in refs if not working.resolve_ref(ref)}
    for what, on in sorted(_things(geometry).items()):
        for ref in sorted(on & gone, key=lambda ref: (ref.kind, ref.id)):
            raise GeometryError(f"it is not certain what {what} is on after the edit: {'point' if ref.kind == 'vertex' else 'plate' if ref.kind == 'face' else 'edge'} "
                                f"{ref.id} is made again with another name; take it away before the edit")
    for ref in sorted((ref for ref in refs if ref.kind == "face"), key=lambda ref: ref.id):
        about = _about(geometry, ref)
        for what, value in about.items():
            if value and (ref in gone or any(_about(working, new)[what] != value for new in working.resolve_ref(ref))):
                raise GeometryError(f"the edit makes plate {ref.id} again, and its {what} would not be as {'they are' if what == 'sheets' else 'it is'} now; "
                                    "take it away before the edit, and give it again after it")


def move_ties(geometry, working, transitions, retired):
    """Tie to the new edge what is tied to an edge that is made again in the same place, and give a plate that is made again its metadata."""
    for old in sorted((ref for ref in retired if ref.kind == "edge" and ref.id in working.edges), key=lambda ref: ref.id) if working.attachments else ():
        made = transitions.get(old, ())
        if len(made) != 1 or made[0].kind != "edge":
            continue
        first, second = (freeze_edge(model, edge) for model, edge in ((geometry, old.id), (working, made[0].id)))
        if type(first) is type(second) and np.array_equal(geometry.sample_edge(old.id, _PLACES), working.sample_edge(made[0].id, _PLACES)):
            for tie in tuple(working.attachments.values()):
                if tie.id in geometry.attachments and str(getattr(tie.target_kind, "value", tie.target_kind)) == "edge" and tie.target_id == old.id:
                    working._put_structural("attachment", replace(tie, target_id=made[0].id))
    for old in sorted((ref for ref in retired if ref.kind == "face" and ref.id in geometry.faces), key=lambda ref: ref.id):
        made = transitions.get(old, ())
        if len(made) == 1 and geometry.faces[old.id].metadata and not working.faces[made[0].id].metadata:
            working.set_face_metadata(made[0].id, dict(geometry.faces[old.id].metadata))


_PLACES = (0., .25, .5, .75, 1.)


def redivided(records, replayed, geometry, working, leads):
    """The features that make something of each part of an edge that has got other parts, and those that come after them.

    Such a feature numbers what it makes, and a number can be another part now: its old outputs lead nowhere.
    """
    if not leads:
        return set()
    features, made = {record.feature_id: record for record in records}, set()

    def parts(ref, model, its):
        if hasattr(ref, "feature_id"):
            ref = its[ref.feature_id].outputs.get(ref.output_key)
        return () if ref is None else model.resolve_ref(ref)
    for record in records:
        if record.kind == CUT:
            continue
        for ref in (ref for refs in record.inputs.values() for ref in refs):
            if getattr(ref, "feature_id", None) in made:
                made.add(record.feature_id)
            elif ref.kind == "edge" and record.kind not in ("geometry.face", "geometry.plate", "geometry.copy", "geometry.mirror") and (
                    not record.kind.startswith("geometry.pattern")):
                olds, news = parts(ref, geometry, features), parts(ref, working, replayed)
                if max(len(olds), len(news)) > 1 and [leads.get(old, (old,)) for old in olds] != [(new,) for new in news]:
                    made.add(record.feature_id)
    return made


def other_loops(geometry, old, working, new):
    """Whether the edges of a plate have got other parts."""
    return old.kind == new.kind == "face" and [len(loop) for loop in (geometry.faces[old.id].loop, *geometry.faces[old.id].holes)] != [
        len(loop) for loop in (working.faces[new.id].loop, *working.faces[new.id].holes)]


def copied_as(key, outputs, transitions):
    """The output of a copy that ``key`` stands for now: such a key ends with the kind and number of what was copied."""
    parts = key.rsplit("/", 2)
    if len(parts) < 2 or parts[-2] not in ("vertex", "edge", "face") or not parts[-1].isdigit():
        return None
    made = transitions.get(EntityRef(parts[-2], int(parts[-1])), ())
    if sum(other == made for other in transitions.values()) > 1:    # it is only a part of what is there now
        return None
    return outputs.get("/".join((*parts[:-1], str(made[0].id)))) if len(made) == 1 else None


def _without(line, edges, mark):
    """A side of an opening without what lies in an edge of the plate where this opening has taken the plate away: that part belongs
    to the edge."""
    return _Line(line.model, [(ref, ahead) for ref, ahead in line.parts
                              if not (ref in edges and mark in line.model.tags.get(ref, ()))], line.way)


def is_copy(record):
    """Whether a feature copies plates and lines; the names of its outputs end with the kind and number of what is copied."""
    return record.kind in ("geometry.copy", "geometry.mirror") or record.kind.startswith("geometry.pattern.")


def _divide(records):
    """The features that change plates or edges that are there."""
    from .features import FeatureHistory
    return [record for record in records if record.outputs and not FeatureHistory._incremental_additive(record.kind)]


def _divided_by_features(model, records):
    """The edges around what features other than cuts have divided or changed."""
    from .features import _entity_closure_refs
    return {ref for ref in _entity_closure_refs([
        ref for record in _divide(records) if record.kind != CUT for ref in record.outputs.values()], model) if ref.kind == "edge"}


def follow_copies(record, replayed, records, geometry, working):
    """The inputs of a feature, where one that names an output of a copy by a name that the copy does not give any more names the same edge,
    point or plate by its name now: an edge or point in the very same place, or the only plate."""
    before = {}

    def one(ref):
        source = replayed.get(getattr(ref, "feature_id", None))
        if source is None or not is_copy(source) or source.state != "ok" or ref.output_key in source.outputs:
            return ref
        if not before:
            before.update((item.feature_id, item) for item in records)
        its = before[ref.feature_id].outputs
        olds = geometry.resolve_ref(its[ref.output_key]) if ref.output_key in its else ()
        if len(olds) != 1:
            return ref
        way = ref.output_key.rsplit("/", 1)[0]+"/"                  # of the same copy in a pattern
        keys = [key for key in source.outputs if key.startswith(way) and key[len(way):].isdigit()]
        if ref.kind == "face":
            return replace(ref, output_key=keys[0]) if len(keys) == 1 == sum(
                key.startswith(way) and key[len(way):].isdigit() for key in its) else ref

        def place(model, item):
            return model.sample_edge(item.id, _PLACES) if ref.kind == "edge" else np.asarray(model.vertex_position(item.id))
        old, found = place(geometry, olds[0]), []
        for key in keys:
            news = working.resolve_ref(source.outputs[key])
            if len(news) == 1 and np.abs(place(working, news[0])-old).max() <= working.tolerance.length:
                found.append(key)
        return replace(ref, output_key=found[0]) if len(found) == 1 else ref
    return {port: tuple(map(one, refs)) for port, refs in record.inputs.items()}


def _ways(record):
    """Where a feature puts its copies: for the first part of the names of the outputs, the transformation."""
    from .transforms import AffineTransform, coerce_affine_transform
    values, kind = record.parameters, record.kind
    if kind == "geometry.copy":
        return {"": coerce_affine_transform(values.get("matrix"), default_identity=True)}
    if kind == "geometry.mirror":
        return {"": AffineTransform.reflection(values.get("plane_point", (0., 0., 0.)), values.get("plane_normal", (1., 0., 0.)))}
    if kind == "geometry.pattern.transforms":
        made = [coerce_affine_transform(item) for item in values["matrices"]]
    elif kind == "geometry.pattern.circular":
        made = [AffineTransform.rotation(values.get("axis_point", (0., 0., 0.)), values.get("axis_direction", (0., 0., 1.)),
                                         float(values["angle_step"])*step) for step in range(1, int(values["count"])+1)]
    else:
        several = kind == "geometry.pattern.rectangular"
        ways = np.asarray(values["directions"] if several else [values["direction"]], dtype=float)
        ways = ways/np.linalg.norm(ways, axis=1)[:, None]*np.asarray(values["spacings"] if several else [values["spacing"]], dtype=float)[:, None]
        counts = values["counts"] if several else [values["count"]]
        made = [AffineTransform.translation(np.asarray(steps) @ ways) for steps in product(*(range(int(count)+1) for count in counts)) if any(steps)]
    return {f"instance/{index}/": way for index, way in enumerate(made)}


def _copy_as_made(geometry, record, later):
    """Whether the plates of a copy are still what the copy made of their sources, apart from what ``later`` features have made of them."""
    from .features import _entity_closure_refs
    ways, later = _ways(record), _divide(later)
    changed = _entity_closure_refs([ref for other in later if other.kind != CUT for ref in other.outputs.values()], geometry)
    for key, ref in record.outputs.items():
        *way, kind, number = key.rsplit("/", 2)
        if kind not in ("vertex", "edge", "face"):
            continue
        source = EntityRef(kind, int(number))
        if geometry.resolve_ref(ref) != (ref,) or geometry.resolve_ref(source) != (source,) or {ref, source} & changed:
            continue
        if kind == "vertex":
            made = ways["/".join((*way, ""))].apply_points([geometry.vertex_position(source.id)])[0]
            if np.abs(made-geometry.vertex_position(ref.id)).max() > 100*geometry.tolerance.length:
                return False
        elif kind == "face" and not later and other_loops(geometry, source, geometry, ref):
            return False
    return True


def _turned(geometry, old, working, new):
    """Whether a plate shows its other side."""
    try:
        return float(np.dot(geometry.face_normal(old, .5, .5), working.face_normal(new, .5, .5))) < 0
    except (GeometryError, ValueError):
        return False


def _is_mark(tag):
    from ._opening_over_edge import LOOSE_EDGE_TAG
    return tag == LOOSE_EDGE_TAG or tag.startswith(LOOSE_EDGE_TAG+":")


def refuse_uncertain(geometry, leads, lines):
    """Refuse an edit where something is on an edge part and it is not certain what that part leads to."""
    things = _things(geometry)
    lost = {old for old, made in leads.items() if old.kind == "edge" and not made}
    for what, refs in things.items():
        if gone := sorted(ref.id for ref in refs & lost):
            raise GeometryError(f"it is not certain what {what} is on after the edit: edge {gone[0]} is not there any more, or can be "
                                "one of several; take it away before the edit")
        for line in lines:
            for some, group in (*((group, group) for group in line.groups()), (set(line.uncertain), set(line.first.refs))):
                if refs & some-line.elsewhere and not refs >= group:
                    raise GeometryError(f"it is not certain what {what} is on after the edit: it is on a part of a plate edge only, "
                                        "and the edited opening changes the parts; take it away, or give it to all of them, before the edit")


def _things(model):
    """``{name: references}`` of the tags, groups and members of a model."""
    things = {}
    for ref, tags in model.tags.items():
        for tag in tags:
            if not _is_mark(tag):
                things.setdefault(f"tag {tag!r}", set()).add(ref)
    return things | {f"group {name!r}": set(refs) for name, refs in model.groups.items()} | {
        f"member {member.id}": {EntityRef("edge", model.member_edge_uses[use].edge_id) for use in member.edge_use_ids}
        for member in model.members.values()}


def _made_no_more(geometry, replayed, records, deleted):
    """What deleted features have made, and features that are suppressed or blocked now."""
    from .features import _entity_closure_refs
    gone = [ref for record in records if replayed[record.feature_id].state != "ok" for ref in record.outputs.values()]
    left = [ref for record in records if replayed[record.feature_id].state == "ok" for ref in record.outputs.values()]
    return _entity_closure_refs((*gone, *deleted), geometry)-_entity_closure_refs(left, geometry)


def _added_later(geometry, records, baseline, only_cuts, deleted):
    """The plates, edges and points that neither were in the first state nor come from the features; with ``only_cuts``, where no
    other feature changes a plate, also the edges of holes that no feature has made."""
    first = {EntityRef(kind, int(item["id"])) for kind, name in (("vertex", "vertices"), ("edge", "edges"), ("face", "faces"))
             for item in baseline.get(name, ())}
    known = first | {item for record in records for ref in record.outputs.values() for item in geometry.resolve_ref(ref)}
    known |= {item for ref in deleted for item in geometry.resolve_ref(ref)}
    known |= {ref for ref, tags in geometry.tags.items() if any(map(_is_mark, tags))}
    known |= {item for ref in first for item in geometry.resolve_ref(ref)}
    around = {EntityRef("edge", use.edge) for ref in known if ref.kind == "face" and ref.id in geometry.faces
              for loop in (geometry.faces[ref.id].loop, *geometry.faces[ref.id].holes) for use in loop}
    if only_cuts and not around <= known:
        features = {record.feature_id: record for record in records}
        drawn = [freeze_edge(geometry, edge) for edge in sorted({
            edge for record in records if record.kind == CUT and record.outputs
            for line in _drawn_lines(record, geometry, features).values() for edge in line})]
        around = {ref for ref in around if ref in known or any(all(
            point_parameters(curve, point, tolerance=4*geometry.tolerance.length) for point in geometry.sample_edge(ref.id, [.25, .5, .75]))
            for curve in drawn)}
    known |= around
    known |= {EntityRef("vertex", vertex) for ref in known if ref.kind == "edge" and ref.id in geometry.edges
              for vertex in (geometry.edges[ref.id].start, geometry.edges[ref.id].end)}
    known |= {EntityRef("vertex", vertex) for vertex in geometry.vertices           # the points that shape an arc
              if any(EntityRef("edge", edge) in known for edge in (
                  *geometry.control_edges_using_vertex(vertex), *geometry.retired_controls.get(vertex, ())))}
    return [ref for kind, store in (("face", geometry.faces), ("edge", geometry.edges), ("vertex", geometry.vertices))
            for ref in (EntityRef(kind, identifier) for identifier in sorted(store)) if ref not in known]


def refuse_not_as_it_was(geometry, working, records, replayed, baseline, only_cuts, deleted=()):
    """Refuse a full replay of a cut over an edge that loses something, or puts a tag, group or member on more or on less than it was on.

    A full replay starts from the first state of the plate, and knows only what was given to it there.  An opening that lies inside
    the plate before and after has always been made again without what was given later.
    """
    if not crosses(records, geometry) and not crosses(replayed.values(), _Replayed(working, replayed)):
        return
    def refuse(what):
        raise GeometryError(f"the edit makes the plate again from its first state, and {what} would not be as it is now; "
                            "take it away before the edit, and give it again after it")
    for kind, name in (("edge", "edges"), ("face", "faces")):
        for ref in (EntityRef(kind, int(item["id"])) for item in baseline.get(name, ())):
            if not geometry.resolve_ref(ref) and working.resolve_ref(ref):
                raise GeometryError(f"{'plate' if kind == 'face' else kind} {ref.id} was taken away without a feature, and the edit would bring it back")
    for item in baseline.get("vertices", ()) if only_cuts else ():
        vertex = int(item["id"])
        if vertex in geometry.vertices and vertex in working.vertices and np.abs(
                np.asarray(geometry.vertex_position(vertex))-working.vertex_position(vertex)).max() > working.tolerance.length:
            refuse(f"point {vertex}, which was moved later,")
    for item in baseline.get("faces", ()) if only_cuts else ():
        face = int(item["id"])
        if face in geometry.faces and face in working.faces and EntityRef("face", face) not in deleted and _turned(geometry, face, working, face):
            refuse(f"plate {face}, which was turned later,")
    for ref in _added_later(geometry, records, baseline, only_cuts, deleted):
        if not working.resolve_ref(ref):
            refuse(f"{'point' if ref.kind == 'vertex' else 'plate' if ref.kind == 'face' else ref.kind} {ref.id}, which was added later,")
    def way(model, member):
        """The points that a beam goes from and to, and the direction of each of its edges."""
        uses = [model.member_edge_uses[use] for use in member.edge_use_ids]
        first, last = ((edge.start, edge.end)[(use.orientation is Orientation.FORWARD) == end]
                       for use, end in ((uses[0], False), (uses[-1], True)) for edge in (model.edges[use.edge_id],))
        return (first, last, {use.metadata for use in uses}), {use.edge_id: use.orientation for use in uses}
    for identifier, member in sorted(geometry.members.items()):
        if identifier in working.members:
            (ends, edges), (ends_now, edges_now) = way(geometry, member), way(working, working.members[identifier])
            if ends != ends_now or any(edges_now.get(edge, turn) is not turn for edge, turn in edges.items()):
                refuse(f"member {identifier}")
    for kind, name, own in (("part", "parts", {"sheet_ids", "member_ids", "attachment_ids", "junction_ids"}), ("member", "members", {"edge_use_ids"}), ("attachment", "attachments", {"target_id", "sheet_id", "target_parameters", "member_range"}),
                            ("junction", "junctions", None)):
        for identifier, item in sorted(getattr(geometry, name).items()):
            other = getattr(working, name).get(identifier)
            if other is None or own is not None and any(
                    getattr(item, field.name) != getattr(other, field.name) for field in fields(item) if field.name not in own):
                refuse(f"{kind} {identifier}")
    for face in sorted(geometry.faces):
        for ref in working.resolve_ref(EntityRef("face", face)):
            for what, value in _about(geometry, EntityRef("face", face)).items():
                if value != _about(working, ref)[what]:
                    refuse(f"the {what} of plate {face}")
    cut = {item for record in records if record.kind == CUT for ref in record.outputs.values() for item in geometry.resolve_ref(ref)}
    cut |= _made_no_more(geometry, replayed, records, deleted)
    for face in sorted(geometry.faces):                             # only a piece of a cut plate can be cut away with what is on it
        ref = EntityRef("face", face)
        if ref not in cut and not working.resolve_ref(ref) and (about := [what for what, value in _about(geometry, ref).items() if value]):
            refuse(f"the {about[0]} of plate {face}")
    now = _things(working)
    for what, refs in sorted(_things(geometry).items()):
        leads = {ref: working.resolve_ref(ref) for ref in refs}
        if (any(not made and not (ref.kind == "face" and ref in cut) for ref, made in leads.items())
                or {ref for made in leads.values() for ref in made} != now.get(what, set())):
            refuse(what)


def refuse_lost(geometry, working, records, lines, points):
    """Refuse an edit that takes an edge or point with a tag, group or member away from the cut plates and their openings.

    It can still be there as a line or corner of the sketch, which is no part of a plate any more.  A point that is on several lines
    needs the same answer from all of them, also where the sketch says where its corner is now.
    """
    def beside(model, ref):
        edges = (ref.id,) if ref.kind == "edge" else (
            *model.edges_using_vertex(ref.id), *model.control_edges_using_vertex(ref.id), *model.retired_controls.get(ref.id, ()))
        return any(model.faces_using_edge(edge) or any(map(_is_mark, model.tags.get(EntityRef("edge", edge), ()))) for edge in edges)
    around = {ref.id for line in lines for ref in line.first.refs}
    marks = {_own_mark(record) for record in records if record.kind == CUT}
    around |= {ref.id for ref, tags in geometry.tags.items() if ref.kind == "edge" and marks.intersection(tags)}
    for record in records:
        for face in (item.id for ref in record.outputs.values() for item in geometry.resolve_ref(ref)) if record.kind == CUT else ():
            around |= {use.edge for loop in (geometry.faces[face].loop, *geometry.faces[face].holes) for use in loop}
    refs = {EntityRef("edge", edge) for edge in around} | {
        EntityRef("vertex", vertex) for edge in around for vertex in _points_of(geometry, edge)}
    for what, on in sorted(_things(geometry).items()):
        for ref in sorted(on & refs, key=lambda ref: (ref.kind, ref.id)):
            made = working.resolve_ref(ref)
            sure = ref not in points or points[ref] is not None and working.resolve_ref(points[ref]) == made
            if beside(geometry, ref) and not (made and sure and all(beside(working, new) for new in made)):
                raise GeometryError(f"it is not certain what {what} is on after the edit: {'point' if ref.kind == 'vertex' else ref.kind} "
                                    f"{ref.id} is not there any more, or can be one of several; take it away before the edit")


def _covering(old_model, olds, new_model, output):
    """Whether the new piece ``output`` holds a part of the old faces ``olds``."""
    tolerance = new_model.tolerance.length
    return any(_common_area(MaterialDomain.from_model(old_model, old.id), MaterialDomain.from_model(new_model, new.id), tolerance)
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


def _about(model, ref):
    """The sheets, without their numbers, and the metadata of a plate."""
    uses = [model.face_uses[use] for use in model._face_structural_uses.get(ref.id, ())]
    return {
        "sheets": sorted(repr([use.orientation, use.metadata, *(
            (field.name, getattr(model.sheets[use.sheet_id], field.name)) for field in fields(model.sheets[use.sheet_id])
            if field.name not in ("id", "face_use_ids", "declared_non_manifold_edges"))]) for use in uses),
        "metadata": model.faces[ref.id].metadata}


def _require_alike(model, pieces):
    """Pieces that become one plate again may not be on unlike sheets or have unlike properties: it can have those of one only.

    Groups and tags are names, and go over to the plate as they do in any replacement.
    """
    known = {}
    for piece in pieces:
        for what, value in _about(model, piece).items():
            if known.setdefault(what, (piece, value))[1] != value:
                raise GeometryError(f"the edited opening joins parts of the plate that are {'on' if what == 'sheets' else 'with'} different {what}: {known[what][0]} and {piece}")


def move_owners(geometry, working, leads, lines):
    """Give the new pieces and edge parts in ``working``, which still holds the old ones, to the sheets and members.

    The new pieces take the metadata of the old ones as well, which are alike where they are joined.
    """
    from ._opening_over_edge import renew_sheets
    from .edge_attachment_remapping import _capture_member_ranges, _remap_member_ranges
    divided = [line for line in lines if len(line.first.parts) > 1 or len(line.second.parts) > 1]
    members = sorted({member for line in divided for ref in line.first.refs if ref.id in working.edges
                      for member in working.members_using_edge(ref.id)})
    snapshots = _capture_member_ranges(working, members, lambda: None) if members else {}
    for identifier in members:
        left = list(divided)
        while left:                                                 # an edge can be on two lines: first the one that has most of the member
            on = {working.member_edge_uses[use].edge_id for use in working.members[identifier].edge_use_ids}
            line = max(left, key=lambda line: sum(ref.id in on for ref in line.first.refs))
            if not any(ref.id in on for ref in line.first.refs):
                break
            left.remove(line)
            _divide_member(working, working.members[identifier], line)
    if members:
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


def _divide_member(model, member, line):
    """Put a member that is on parts of an old line on the parts that these lead to."""
    uses = [model.member_edge_uses[use] for use in member.edge_use_ids]
    along = {ref.id: ahead for ref, ahead in line.first.parts}
    mine = [i for i, use in enumerate(uses) if use.edge_id in along]
    first, last = mine[0], mine[-1]
    on = [use.edge_id for use in uses[first:last+1]]
    ways = {(use.orientation is Orientation.FORWARD) == along.get(use.edge_id) for use in uses[first:last+1]}
    forward, news = ways == {True}, line.parts_for(set(on))
    if (len(mine) != len(on) or on != [edge for edge in along if edge in on][::1 if forward else -1] or not news
            or len(ways) != 1 or len({use.metadata for use in uses[first:last+1]}) != 1):
        raise GeometryError(f"member {member.id} is on a part of a plate edge only, and the edited opening changes the parts")
    parts = news if forward else news[::-1]
    lengths = [model.edge_length(ref.id) for ref, _ahead in parts]
    start, end = uses[first].parent_range.start, uses[last].parent_range.end
    at = [start, *(start+(end-start)*sum(lengths[:i])/sum(lengths) for i in range(1, len(parts))), end]
    made = [MemberEdgeUse(model._allocate_structural("member_edge_use"), member.id, ref.id, ParameterRange(a, b),
                          Orientation.FORWARD if ahead == forward else Orientation.REVERSED, uses[first].metadata)
            for (ref, ahead), a, b in zip(parts, at, at[1:])]
    model._put_structural("member", replace(member, edge_use_ids=(
        *(use.id for use in uses[:first]), *(use.id for use in made), *(use.id for use in uses[last+1:]))))
    for use in made:
        model._put_structural("member_edge_use", use)
    for use in uses[first:last+1]:
        model._delete_structural("member_edge_use", use.id)


class _Replayed:
    """A model whose feature records are still the ones of a running replay."""

    def __init__(self, model, records):
        self.faces, self.edges, self.resolve_ref, self.features = model.faces, model.edges, model.resolve_ref, records
