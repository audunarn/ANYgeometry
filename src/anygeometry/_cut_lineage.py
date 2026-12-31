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
* a part of a plate edge that is where it was leads to itself.  Between two of those, the parts lead one to one when there
  are the same parts as before, in openings of the same cuts, else to the parts that they overlap (those at the ends also to
  what lies past them, and each to all when nothing overlaps), and the points between the old parts lead nowhere;
* the edges of the plate on a line of the opening lead to those on that line now, in the same way;
* sheets and members of the plate go along: a member on a divided edge takes all the new parts of it;
* what the replaced run recorded for a plate or edge of the baseline is not history any more: the new run records its own.

Openings inside the plate never come here.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from itertools import islice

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
MARK = "mark"


@dataclass(frozen=True)
class PlateSides:
    """The corners of the plate, and for each piece the edges of the plate beside it, its outline and the openings beside it."""

    corners: list
    edges: dict
    outlines: dict
    openings: dict
    support: object = None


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
    lines = {}
    for sketch in dict.fromkeys(ref.feature_id for ref in record.inputs["profile"] if hasattr(ref, "feature_id")):
        for key, ref in features.get(sketch).outputs.items():
            if made := model.resolve_ref(ref) if ref.kind == "edge" else ():
                lines[sketch, key] = [part.id for part in _along(model, made)]
    lines.update({(None, ref.id): [ref.id] for ref in record.inputs["profile"]
                  if not hasattr(ref, "feature_id") and ref.id in model.edges})
    return lines


def _outline_edges(record, model):
    """The edges of what the cut has left of the plate."""
    return {use.edge for ref in record.outputs.values() for item in model.resolve_ref(ref) if item.id in model.faces
            for loop in (model.faces[item.id].loop, *model.faces[item.id].holes) for use in loop}


def _notch_edges(record, model, features):
    """``{name: edges}``: the edges of the plate on each line of the outline, and those that a later opening took the plate from."""
    around = _outline_edges(record, model)
    marks = {_own_mark(cut) for cut in _cuts_on_the_plate(record, model, features)}
    around |= {ref.id for ref, tags in model.tags.items() if marks & set(tags) and ref.id in model.edges}
    points = {edge: [freeze_edge(model, edge).evaluate(t) for t in (.5, .25, .75)] for edge in sorted(around)}
    made = {}
    profile = {(ref.feature_id, ref.output_key) if hasattr(ref, "feature_id") else (None, ref.id) for ref in record.inputs["profile"]}
    # Another line of the sketch can lie on an edge too: those of the opening come first.
    for name, line in sorted(_drawn_lines(record, model, features).items(), key=lambda item: item[0] not in profile):
        curves = [freeze_edge(model, part) for part in line]
        on = []
        for edge, at in points.items():
            places = ([(i, t) for i, curve in enumerate(curves) for t in point_parameters(curve, point, tolerance=4*model.tolerance.length)]
                      for point in at)
            if (middle := next(places)) and all(places):            # it lies along the line, and does not only cross it
                on.append((middle[0], edge))
        made[name] = [EntityRef("edge", edge) for _at, edge in sorted(on)]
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


def _unmoved(olds, old_model, news, new_model):
    """``{i: j}``: the old parts that are still where they were, by their numbers in the two lists."""
    there, made = [_points_on(new_model, ref) for ref in news], {}
    for i, old in enumerate(olds):
        at = _points_on(old_model, old)
        for j, new in enumerate(there):
            if _turned(at, new, new_model.tolerance.length) is not None:
                made[i] = j
    return made


def _points_on(model, ref):
    return model.sample_edge(ref.id, [0., .25, .5, .75, 1.])


def _turned(first, second, tolerance):
    """Whether an edge in the same place as before runs the other way now, or None where the place is another one."""
    return next((way < 0 for way in (1, -1) if np.abs(first-second[::way]).max() <= tolerance), None)


def turned_edges(geometry, working, leads):
    """The edges that lead to one in the same place that runs the other way, so that a member on them keeps its own direction."""
    return {old for old, made in leads.items() if old.kind == "edge" and len(made) == 1 and old.id in geometry.edges
            and _turned(_points_on(geometry, old), _points_on(working, made[0]), working.tolerance.length)}


def _parts_in_place(olds, old_model, news, new_model):
    """The old and new parts of one line, both in its order, as pairs of lists that belong together.

    A part that has not moved belongs to itself, whatever its number in the row is.  What lies between two of those is compared part by
    part where it is divided alike (the same parts in openings of the same cuts), and belongs together as a whole where it is not.
    """
    from ._opening_over_edge import LOOSE_EDGE_TAG

    def kinds(model, refs):
        return [(bool(model.faces_using_edge(ref.id)), {tag for tag in model.tags.get(ref, ()) if tag.startswith(LOOSE_EDGE_TAG)})
                for ref in refs]
    same = _unmoved(olds, old_model, news, new_model)
    if list(same.values()) != sorted(same.values()):                # the line is drawn the other way now
        news = news[::-1]
        same = {i: len(news)-1-j for i, j in same.items()}
    made, i, j = [], 0, 0
    for i_next, j_next in (*sorted(same.items()), (len(olds), len(news))):
        first, second = list(olds[i:i_next]), list(news[j:j_next])
        if kinds(old_model, first) == kinds(new_model, second):
            made.extend(([old], [new]) for old, new in zip(first, second))
        else:
            made.append((first, second))
        if i_next < len(olds):
            made.append(([olds[i_next]], [news[j_next]]))
        i, j = i_next+1, j_next+1
    return made


def _reached(first, old_model, second, new_model):
    """For each old part the new ones that it leads to: those that it overlaps, and at the ends those past the old line's end.

    So no new part is left out.  Where the line has moved and nothing overlaps, each leads to all.
    """
    made = [[_overlap(old, old_model, new, new_model) for new in second] for old in first]
    met = [any(row[j] for row in made) for j in range(len(second))]
    if first and any(met):
        for j in range(len(second)):
            if not any(met[:j+1]):
                made[0][j] = True
            elif not any(met[j:]):
                made[-1][j] = True
    return [(old, tuple(new for new, yes in zip(second, row) if yes) if any(met) else tuple(second)) for old, row in zip(first, made)]


def _edge_parts(olds, old_model, news, new_model):
    pairs = []
    there = {vertex for new in news for vertex in (new_model.edges[new.id].start, new_model.edges[new.id].end)}
    for first, second in _parts_in_place(olds, old_model, news, new_model):
        if len(first) == len(second) == 1:
            pairs.append((first[0], second[0]))
            continue
        yield from _reached(first, old_model, second, new_model)
        for old in first[:-1]:                                      # old crossing points without a counterpart
            if old_model.edges[old.id].end not in there:
                yield EntityRef("vertex", old_model.edges[old.id].end), ()
    for old, new in pairs:
        yield old, (new,)
        ends = [old_model.edges[old.id].start, old_model.edges[old.id].end]
        others = [new_model.edges[new.id].start, new_model.edges[new.id].end]
        for vertex, made in zip(ends, others):
            yield EntityRef("vertex", vertex), (EntityRef("vertex", made),)


def cut_lineage(records, replayed, geometry, working, baseline=()):
    """``(leads, superseded, divided)`` of a replay from ``geometry`` to ``working``; empty without a cut over an edge.

    ``divided`` holds the old and the new parts, in order, of each plate edge that a cut divides.
    ``baseline`` holds the references that a full replay started from; an incremental replay has none.
    """
    _name_openings(replayed)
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

    def lead_edges(olds, news):
        olds, news = _along(geometry, olds), _along(working, news)
        divided.append((olds, news))
        for old, made in _edge_parts(olds, geometry, news, working):
            if old not in leads:
                lead(old, made)
    roots = [(geometry.resolve_ref(ref), working.resolve_ref(ref)) for ref in sorted(superseded, key=lambda r: (r.kind, r.id))]
    sketches = {ref.feature_id for record in records if record.kind == CUT for ref in record.inputs["profile"] if hasattr(ref, "feature_id")}
    drawn = []                                                      # the lines of the sketches, which can be walls themselves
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
        if kinds == {"edge"}:
            lead_edges(olds, news)
        elif kinds == {"face"}:
            for old in olds:
                lead(old, news)
    for olds, news in roots:                                        # a plate beside the cut whose edges got other parts
        if len(olds) == len(news) == 1 and olds != news and olds[0].kind == news[0].kind == "face":
            loops = [[len(loop) for loop in (face.loop, *face.holes)]
                     for face in (geometry.faces[olds[0].id], working.faces[news[0].id])]
            if loops[0] != loops[1]:
                lead(olds[0], news)
    lines_of_openings = []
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
                _remember(new, lines, renamed, plate, new.parameters[PIECES].get("wires", ()))
        if not baseline and new.outputs == record.outputs:          # nothing was made again
            continue
        after, outline = _notch_edges(new, working, replayed), _outline_edges(new, working)
        for name, olds in _notch_edges(record, geometry, before).items():
            # The old parts are still in the model.  A line of the sketch that is a whole wall now is one that was there before.
            news = [ref for ref in after.get(name, []) if ref.id not in geometry.edges or ref.id in outline]
            olds = [old for old in olds if old not in leads and old not in news]
            lines_of_openings.append((olds, news, _unmoved(olds, geometry, news, working)))
    # Two openings can share an edge.  It stays with the one that is still there, when the other moves away.
    stay = {olds[i]: news[j] for olds, news, same in lines_of_openings for i, j in same.items()}
    for old, new in stay.items():
        lead(old, (new,))
        if any(old in olds and new not in news for olds, news, _same in lines_of_openings):
            divided.append(((old,), (new,)))
    for olds, news, _same in lines_of_openings:
        parts = _parts_in_place(olds, geometry, news, working)
        if olds and news and any(len(first) != 1 or len(second) != 1 for first, second in parts):
            divided.append((_along(geometry, olds), _along(working, news)))         # a member has to be on all of them
        for first, second in parts:
            for old, made in _reached(first, geometry, second, working):
                if old not in stay:
                    lead(old, made)
    for olds, news in drawn:                                        # what is on a wall follows the plate, and not the drawing
        if olds != news and news and not len(olds) == len(news) == 1:
            lead_edges(olds, news)
    return leads, superseded, divided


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
        tolerance = working.tolerance.length
        there = [(ref.id, _points_on(working, ref)) for ref in news]
        unchanged = {old.id: (new, turned) for old in olds for new, points in there
                     if (turned := _turned(_points_on(geometry, old), points, tolerance)) is not None}
        for identifier in members:
            mine = [working.member_edge_uses[use].edge_id for use in working.members[identifier].edge_use_ids]
            parts = [old for old in old_ids if old in mine]
            if all(old in unchanged for old in parts):              # also a member on some of the parts only
                for old in parts:
                    new, turned = unchanged[old]
                    _divide_member(working, working.members[identifier], [old], [new], turned)
            else:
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


def _divide_member(model, member, olds, news, turned=False):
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
    way = uses[first].orientation if not turned else Orientation.REVERSED if forward else Orientation.FORWARD
    made = [MemberEdgeUse(model._allocate_structural("member_edge_use"), member.id, edge, ParameterRange(a, b), way, uses[first].metadata) for edge, a, b in zip(parts, at, at[1:])]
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
