"""The part of a common curve that lies inside both surfaces, near their edges.

A proof box that is cut at the edges can never hold a curve that ends on two
edges: the end lies on the wall of the box. Here the box may reach past the
edges. The pieces are exact polynomials, defined there too, and what they do
outside the surfaces only serves the proof. ``prove`` shows that the box holds
one graph over the free coordinate and then finds where that graph enters and
leaves the surfaces. Each coordinate is strictly monotone along the graph, so
the part inside is one interval. An end is the edge entered last, or two edges
that are proved to be met in the same exact point; overlapping boxes never
prove that.

The box is still cut at knot lines, where other polynomials begin. An end may
also lie on one knot line, in the free coordinate. What happens across the line
decides whether the curve ends there: the cells of the next span must find that
point alone, a ``contact``. ``_continuation`` matches the two.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ._certificate import certify_prepared
from ._intervals import Interval
from ._section_points import UNIT, cofactors, contract, meets_both

SINGLE_POINT = "the surfaces touch in a single point where edges meet"
SINGLE_POINT_OPEN = ("the surfaces meet in a single point, and which edges and knot lines pass through it "
                     "is not decided")
UNORDERED = ("the curve ends where two edges or knot lines meet or almost meet, and which one ends it "
             "is not decided")
ON_KNOT_LINE = ("an edge meets a knot line in a point of both surfaces, and whether a curve ends there "
                "is not decided")
_FINE = Fraction(1, 1 << 70)            # two edges closer than this are not ordered
_CONTACT = Fraction(1, 1 << 60)         # box of a point that is compared with a curve in the next span
_NARROWEST = Fraction(1, 1 << 30)       # least padding of the free interval: a cell may be a mere point
_TRIES = 16                             # undecided proofs in one query before the proof is tried less often
_STEEPEST = 1 << 100                    # another coordinate is a better choice for the free one


# A plain tuple class: the parallel planner refuses the hidden state of ``typing.NamedTuple`` (see ``exact_curves``).
class Face(tuple):
    """``x_coordinate >= at`` (side 0) or ``<= at`` (side 1): an edge of a surface or a knot line."""
    __slots__ = ()

    def __new__(cls, coordinate, side, at):
        return tuple.__new__(cls, (coordinate, side, at))

    def __getnewargs__(self):
        return tuple(self)

    @property
    def coordinate(self):
        return self[0]

    @property
    def side(self):
        return self[1]

    @property
    def at(self):
        return self[2]


@dataclass(frozen=True, slots=True)
class CornerProof:
    """``graph``: every zero of the cell lies on one curve in ``region``, and ``ends`` bound its part inside.

    An end is None where the curve goes on, else ``(faces, box of the point)``.
    ``empty``: the cell has no common point. ``refused``: decided, for ``reason``.
    ``contact``: the cell has one common point, ``ends[0]``, on an edge and on one knot line.
    ``undecided``: nothing is proved here.
    """
    kind: str
    reason: str = ""
    free: int = -1
    region: tuple = ()
    ends: tuple = (None, None)


UNDECIDED = CornerProof("undecided")
EMPTY = CornerProof("empty")


def _refused(reason):
    return CornerProof("refused", reason)


def _position(box, face):
    """1: strictly inside the face, -1: strictly outside, 0: not decided."""
    low, high = box[face.coordinate]
    if face.side:
        low, high = -high, -low
        at = -face.at
    else:
        at = face.at
    return 1 if low > at else -1 if high < at else 0


def _width(box):
    return max(high-low for low, high in box)


def _exactly_on(box, faces):
    at = {face.coordinate: face.at for face in faces}
    return tuple((at[k],)*2 if k in at else x for k, x in enumerate(box))


def _proof_box(pair, cell, clips, edges, free):
    """Wide enough for the curve over the padded free interval; past edges, never past knot lines."""
    tangent = cofactors(pair, tuple(((low+high)/2,)*2 for low, high in cell))
    if not tangent[free].lo:
        return None
    low, high = cell[free]
    tube = max(b-a for a, b in cell)
    pad = max((high-low)/4, _NARROWEST)
    phi = (max(clips[free][0], low-pad), min(clips[free][1], high+pad))
    region = []
    for k, (low, high) in enumerate(cell):
        if k == free:
            region.append(phi)
            continue
        slope = abs(tangent[k].lo/tangent[free].lo)
        if slope > _STEEPEST:
            return None
        slope = Fraction(float(slope))          # a proposal: short numbers are enough
        reach = slope*(phi[1]-phi[0])*Fraction(3, 2)+max(high-low, tube/4)/2
        region.append((low-reach if (k, 0) in edges else max(clips[k][0], low-reach),
                       high+reach if (k, 1) in edges else min(clips[k][1], high+reach)))
    return tuple(region)


def _narrow(pair, coordinate, at, box, decided, mode, tick):
    """The one zero of ``box`` on a section, in a box just small enough for ``decided``. None: it is lost."""
    for _ in range(8):
        tick()
        narrowed = contract(pair, coordinate, Interval(at), box, 1, mode)
        if narrowed is None or narrowed == box or decided(narrowed):
            return narrowed
        box = narrowed
    return box


def _sharpen(pair, coordinate, at, box, decided, tick):
    """Narrow the box of one point with exact fractions until ``decided`` or finer than any order we claim."""
    for _ in range(12):
        if decided(box) or _width(box) < _FINE:
            break
        tick()
        narrowed = contract(pair, coordinate, Interval(at), box, 1, "exact")
        if narrowed is None or narrowed == box:
            break
        box = narrowed
    return box


def _outermost(pair, tube, crossings, tick):
    """The faces that end the curve on one side, with the box of that point, or a proof that decides nothing.

    ``crossings`` are ``(face, box, tied)``: the one point of the curve on the
    face. Tied points are already proved to be the same.
    """
    best = [crossings[0]]
    for new in crossings[1:]:
        face, box, tied = new
        last, last_box, last_tied = best[0]
        if tied and last_tied:
            best.append(new)
            continue

        def order(a, b):                        # 1: the new face is met further out, -1: further in
            x, y = _position(a, face), _position(b, last)
            return 1 if x == 1 or y == -1 else -1 if x == -1 or y == 1 else 0
        found = order(last_box, box)
        same = not found and meets_both(pair, tube, last_box, (last.coordinate, last.at), (face.coordinate, face.at))
        if not found and not same:
            last_box = _sharpen(pair, last.coordinate, last.at, last_box, lambda b: order(b, box), tick)
            box = _sharpen(pair, face.coordinate, face.at, box, lambda b: order(last_box, b), tick)
            found = order(last_box, box)
            same = not found and meets_both(pair, tube, last_box, (last.coordinate, last.at),
                                            (face.coordinate, face.at))
        if same:
            best.append((face, box, tied))
        elif not found:
            return _refused(UNORDERED) if max(_width(last_box), _width(box)) < _FINE else UNDECIDED
        elif found < 0:
            best = [(face, box, tied)]
    faces = tuple(face for face, _, _ in best)
    return faces, _exactly_on(best[0][1], faces)


def _single_point(pair, tube, faces, box, clips, physical, tick):
    """The curve has only one point inside these faces. Every other bound is compared with the point too."""
    faces, box = list(faces), _exactly_on(box, faces)
    known = faces[0]
    for k, (low, high) in enumerate(clips):
        if any(face.coordinate == k for face in faces):
            continue
        sides = (Face(k, 0, low), Face(k, 1, high))
        for step in range(2):
            if step:
                box = _sharpen(pair, known.coordinate, known.at, box,
                               lambda b: all(_position(b, face) for face in sides), tick)
            places = [_position(box, face) for face in sides]
            if -1 in places:
                return EMPTY
            met = next((face for face, place in zip(sides, places) if not place and meets_both(
                pair, tube, box, (known.coordinate, known.at), (k, face.at))), None)
            if met is not None:
                faces.append(met)
                box = _exactly_on(box, (met,))
            if met is not None or places == [1, 1]:
                break
        else:
            return _refused(SINGLE_POINT_OPEN)
    lines = sum(face[:2] not in physical for face in faces)
    if lines != 1:
        return _refused(ON_KNOT_LINE if lines else SINGLE_POINT)
    box = _sharpen(pair, known.coordinate, known.at, box, lambda b: _width(b) < _CONTACT, tick)
    return CornerProof("contact", ends=((tuple(faces), _exactly_on(box, faces)),))


def prove(pair, cell, clips, edges, free, *, mode="filtered", tick=lambda: None):
    """Decide the common points of one cell, all in one knot span per axis.

    ``clips`` bound the parameters that are inside the span and both surfaces.
    ``edges`` are the bounds that are edges of a surface; the others are knot
    lines. All coordinates are local to the span.
    """
    physical = {face[:2] for face in edges}
    region = _proof_box(pair, cell, clips, physical, free)
    if region is None:
        return UNDECIDED
    tick()
    phi = Interval(*region[free])
    if not certify_prepared(pair, UNIT, free, [Interval(*region[k]) for k in range(4) if k != free], phi,
                            interval_mode=mode).certified:
        return UNDECIDED
    # One graph over phi. ``tube`` holds all of it.
    tube = contract(pair, free, phi, region, 2, mode)
    if tube is None:
        return UNDECIDED
    crossed = [face for face in edges if face.coordinate != free and _position(tube, face) != 1]
    if any(_position(tube, face) == -1 for face in crossed):
        return EMPTY
    tangent = cofactors(pair, tube)
    motion = [tangent[face.coordinate]*tangent[free] for face in crossed]
    if not all(m.excludes_zero() for m in motion):
        return UNDECIDED                        # no strict direction through a face
    cuts = tuple(Face(free, side, phi_end) if phi_end == clips[free][side] else None
                 for side, phi_end in enumerate(region[free]))
    ends = [_narrow(pair, free, at, tube, lambda box: all(_position(box, face) for face in crossed), mode, tick)
            for at in region[free]]
    if None in ends:
        return UNDECIDED

    def on_cut(side, face):
        """The curve meets ``face`` exactly where the free interval is cut."""
        return cuts[side] is not None and meets_both(pair, tube, ends[side], (free, region[free][side]),
                                                     (face.coordinate, face.at))

    crossings, verdict = ([], []), None
    for face, m in zip(crossed, motion):
        enters = (m.lo > 0) == (face.side == 0)
        start, finish = (0, 1) if enters else (1, 0)
        tied = {}
        for side in (finish, start):
            if _position(ends[side], face):
                continue
            tied[side] = on_cut(side, face)
            if not tied[side]:
                ends[side] = _sharpen(pair, free, region[free][side], ends[side],
                                      lambda box: _position(box, face), tick)
                tied[side] = not _position(ends[side], face) and on_cut(side, face)
            if not tied[side] and not _position(ends[side], face):
                fine = cuts[side] is not None and _width(ends[side]) < _FINE
                verdict = verdict or (_refused(UNORDERED) if fine else UNDECIDED)
        if _position(ends[finish], face) == -1:
            return EMPTY                        # also when another face is not decided
        if verdict is not None:
            continue
        if tied.get(finish):                    # it reaches this face only where it is cut
            verdict = _single_point(pair, tube, (cuts[finish], face), ends[finish], clips, physical, tick)
            if verdict is EMPTY:
                return EMPTY
        elif tied.get(start):
            crossings[start].append((face, ends[start], True))
        elif _position(ends[start], face) == -1:
            others = [other for other in (*crossed, *filter(None, cuts)) if other is not face]
            box = _narrow(pair, face.coordinate, face.at, tube,
                          lambda box: all(_position(box, other) for other in others), mode, tick)
            if box is None:
                return UNDECIDED
            crossings[start].append((face, box, False))
    if verdict is not None:
        return verdict
    made = []
    for side in (0, 1):
        cut = cuts[side]
        if cut is not None and (crossings[side] or cut[:2] in physical):
            crossings[side].append((cut, ends[side], True))
        if not crossings[side]:
            made.append(None)                   # inside all edges: the curve goes on
            continue
        end = _outermost(pair, tube, crossings[side], tick)
        if isinstance(end, CornerProof):
            return end
        made.append(end)
    if made[0] is not None and made[1] is not None:
        (first, a), (second, b) = made

        def apart(p, q):
            return 1 if p[free][1] < q[free][0] else -1 if p[free][0] > q[free][1] else 0
        if not apart(a, b):
            if meets_both(pair, tube, a, first[0][::2], second[0][::2]):
                return _single_point(pair, tube, first+second, a, clips, physical, tick)
            a = _sharpen(pair, first[0].coordinate, first[0].at, a, lambda box: apart(box, b), tick)
            b = _sharpen(pair, second[0].coordinate, second[0].at, b, lambda box: apart(a, box), tick)
            if not apart(a, b):
                return _refused(UNORDERED) if max(_width(a), _width(b)) < _FINE else UNDECIDED
        if apart(a, b) < 0:
            return EMPTY
    # With one end only, that end lies before the other end of the free interval: the curve is strictly inside there.
    # Only the wall of the free interval can be a knot line here, so an end lies on one at most.
    return CornerProof("graph", "", free, region, tuple(made))


class Corners:
    """When one query uses this proof.

    Pairs that need no corner proof are answered exactly as without it: the
    proof is tried on a cell that touches faces in two coordinates, and is
    used from the moment it finds an end on two faces. No box that is cut at
    the edges can hold that point, so the query could only refuse without it.
    Where many proofs decide nothing, a point that nothing can prove is near:
    then only every fourth cell is tried, with one free coordinate, and the
    cells that cannot be split.

    A point on a knot line lies on the wall of every box in which that line's
    coordinate is not free. So this coordinate is tried first where an edge may
    meet a knot line, and counts only when it finds such a point: the pairs in
    which there is one could only be refused without this proof.
    """

    def __init__(self, first, second, mode, tick):
        self.surfaces, self.mode, self.tick = (first, second), mode, tick
        self.active = False
        self.past_knot_line = False     # such a point was found; before these ends were accepted the search stopped there
        self.settled = {}               # spans: cells without such an end, or whose edges are closer than _FINE
        self.undecided = self.passed = 0
        self.beside, self.vain = {}, 0  # spans: cells without a point on a knot line; tries that decided nothing

    def edges(self, spans, clips):
        """The bounds of a span that are edges of a surface."""
        made = []
        for k, clip in enumerate(clips):
            surface, axis = self.surfaces[k//2], k % 2
            low, high = surface.spans[axis][spans[k//2][axis]]
            made += [Face(k, side, at) for side, at in enumerate(clip)
                     if low+at*(high-low) == surface.ranges[axis][side]]
        return made

    def at_cell(self, pair, spans, cell, clips, order, last):
        """The proof for a cell that the engine's own test left open, or None. ``last``: it cannot be split."""
        touched = [Face(k, side, at) for k, clip in enumerate(clips) for side, at in enumerate(clip)
                   if cell[k][side] == at]
        if not last and len({face.coordinate for face in touched}) < 2:
            return None
        edges = self.edges(spans, clips)
        tried = {}
        for free in self.knot_lines(pair, spans, cell, touched, edges, last):
            tried[free] = proof = prove(pair, cell, clips, edges, free, mode=self.mode, tick=self.tick)
            if self.on_knot_line(proof, edges):
                self.active = self.past_knot_line = True
                return proof
            if proof.kind == "undecided":
                self.vain += 1
            else:
                self.beside.setdefault(spans, []).append(tuple(cell))
        if not self.active:
            if not last and (self.inside(cell, self.settled.get(spans, ()))
                             or not self.may_end(pair, cell, touched, edges)):
                return None
            order = order if last else order[:1]
        if not last and self.undecided >= _TRIES:
            self.passed += 1
            if self.passed % 4:
                return None
            order = order[:1]
        for free in order:
            proof = tried.get(free) or prove(pair, cell, clips, edges, free, mode=self.mode, tick=self.tick)
            if proof.kind == "undecided":
                self.undecided += 1
                continue
            if self.active or last or self.certain(proof):
                self.active = True
                self.past_knot_line |= self.on_knot_line(proof, edges)
                return proof
            self.settled.setdefault(spans, []).append(tuple(cell))
        return None

    @staticmethod
    def on_knot_line(proof, edges):
        """The cell has a point in common that lies on an edge and on a knot line."""
        return proof.kind == "contact" or proof.kind == "graph" and any(
            face not in edges for end in proof.ends if end is not None for face in end[0])

    @staticmethod
    def inside(cell, known):
        return any(all(a <= low and high <= b for (low, high), (a, b) in zip(cell, box)) for box in known)

    def knot_lines(self, pair, spans, cell, touched, edges, last):
        """The coordinates of the touched knot lines on which an edge may end a curve in this cell."""
        lines = [face for face in touched if face not in edges]
        if not lines or self.inside(cell, self.beside.get(spans, ())) or not last and self.vain >= _TRIES:
            return ()
        ends = [face for face in touched if face in edges]
        return tuple(sorted({line.coordinate for line in lines if self.may_end(pair, cell, [line, *ends], ends)}))

    @staticmethod
    def may_end(pair, cell, touched, edges):
        """The surfaces can meet on two of the touched faces of the cell, at least one of them an edge."""
        for i, one in enumerate(touched):
            for other in touched[:i]:
                if one.coordinate == other.coordinate or one not in edges and other not in edges:
                    continue
                a, b = pair.enclose_values(_exactly_on(cell, (one, other)))
                if not (a[3].lo > 0 and b[3].lo > 0
                        and any((a[k]*b[3]-b[k]*a[3]).excludes_zero() for k in range(3))):
                    return True
        return False

    @staticmethod
    def certain(proof):
        """A common point on two faces is proved: without this proof the query can only refuse."""
        if proof.kind == "graph":
            return any(end is not None and len(end[0]) > 1 for end in proof.ends)
        return proof.kind == "contact" or proof.kind == "refused" and proof.reason != UNORDERED
