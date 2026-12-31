"""A flat plate through the bulge of a NURBS face: closed cuts in a call that holds other parts too.

A deck can go through a dome without touching an edge of it. The cut is then a closed ring inside both faces. The routes
of :func:`~anygeometry.plan_intersections` cut such a ring only for the two faces alone. This module starts where they
refuse. It asks its own question from the beginning, and main's refusal is no evidence for anything:

1. **Every pair of a flat plate and a NURBS face** of the call is proved to be a *ring* pair or *apart*
   (:func:`find_rings`); otherwise main's refusal stands.
2. The general planner plans everything else. It passes over exactly those pairs.
3. **Each ring is put into the one piece that holds it**, on the plate and on the NURBS face (:meth:`RingPlan.insert`).
4. Apply makes every edge of a ring once, with vertices of its own, and hands it to both faces. The edges of the NURBS face
   are passed on by their number. Then the finished candidate is compared with the plan (:class:`_Application`).

How the questions are decided:

*Clear* (:func:`_clear`). Both curves are held by outward boxes, which are halved until each pair is farther apart than the
limit: in metres, the larger of the effective length and the effective surface residual of the two whole faces. A plate's
edge may lie off its plane by the model's tolerance, so it is taken both where it is stored and where it is when moved
square onto the plane.

The curves must also be disjoint in the chart in which "inside" is asked. That follows, so it is not looked at again:
two curves on a NURBS surface with a common chart point have a common point in metres. And a ring is nearer to the plate's
plane than a quarter of the limit (asked in :class:`Ring`), an edge moved onto the plane is on it, and another ring of the
plate is as near: two such points with the same place in the plane would be less than the limit apart. Only the straight
pieces that close a loop on the NURBS face have no place in metres; they are looked at in the chart.

*Inside, and which way round* (:func:`_turns`). A piece of a closed curve in a convex box that does not hold the point can be
moved to the straight line between two points of that box without passing the point. With one common point for each two
neighbouring boxes, the curve has the same winding number round the point as the polygon of these points, and that is
counted in exact numbers. The ring is a simple curve (``certify_projected_chart``: seen from one direction the surface
covers each point once), so the number is 0 outside, and +1 or -1 inside, which is its direction. The straight pieces
between the true ends of two edges belong to a boundary.

A point "in the middle" of a ring is used for its direction only. What lies inside what is asked for a point *on* a curve,
in both directions, after the curves are proved clear of each other.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction
from types import SimpleNamespace
from weakref import ref

import numpy as np

from .arrangement_geometry import LinePath, freeze_edge
from .batch_intersections import IntersectionPlan
from .curves import Straight
from .entities import EntityRef, OrientedEdge
from .errors import GeometryError
from .face_check_memory import caller_says, checking_faces_once
from .material_arrangement import ArrangementCell, ArrangementPath, MaterialArrangement
from .nurbs import _IDENTITY, CurveOnSurface, NurbsSurface, _float_down, _float_up
from .nurbs_section_faces import _Chart, _is_segment_pcurve, _piece_rect
from .planar_exact import ExactPlane
from .plane_nurbs import charge_box, charge_split
from .section_audit import _charging
from .structural import AttachmentKind, AttachmentTargetKind, Orientation, ParameterRange
from .support_curves import PlaneNurbsCurve
from .surfaces import CoonsSurface, Plane

#: Pairs of boxes looked at for one question of two curves; then the question counts as not decided.
PAIR_LIMIT = 200_000
#: Halvings of boxes for one such question. A gap of 1 mm beside a cut of some metres needs some hundred.
SPLIT_LIMIT = 4000
#: Boxes of one curve for one winding number, and the grid on which a point inside a ring is looked for.
TURN_LIMIT = 20_000
GRID = 7
_EPS = 2.0 ** -52

NEAR_SHELL_EDGE = "a closed cut comes too near an edge of the curved face"
NEAR_PLATE_EDGE = "a plate ends inside the curved face"
NEAR_RING = "two closed cuts come too near each other"
CROSSED = "another cut or a helper line crosses the closed cut"
DIRECTION = "the direction of a closed cut is not certified"
TOUCHES = "the plate comes too near the top of the curved face"
KEPT_EDGE = "an edge of the curved face would be divided"


class RingRefused(GeometryError):
    """A closed cut that is not made in this call. ``definite``: a reason to add to the refusal of the planner's own route."""

    definite = False


class _Definite(RingRefused):
    definite = True


class _Undecided(RingRefused):
    pass


# ------------------------------------------------------------------------------------------------ boxes of curves


class _Piece:
    """A stretch of a curve with an outward box, in two or three coordinates."""

    __slots__ = ("box", "lo", "hi", "low", "high", "size", "_halves")

    def __init__(self, box, lo, hi):
        self.box, self.lo, self.hi, self._halves = box, lo, hi, None
        self.low, self.high = box(lo, hi)
        self.size = max(b - a for a, b in zip(self.low, self.high))

    def halves(self):
        if self._halves is None:
            middle = (self.lo + self.hi) / 2
            if not self.lo < middle < self.hi:
                raise _Undecided("a box of a closed cut cannot be made smaller")
            charge_split()
            self._halves = _Piece(self.box, self.lo, middle), _Piece(self.box, middle, self.hi)
        return self._halves


def _outward(ranges):
    return tuple(_float_down(low) for low, _ in ranges), tuple(_float_up(high) for _, high in ranges)


def _segment_box(first, last):
    """Outward boxes of the straight line between two points given in exact numbers."""
    a, b = tuple(map(float, first)), tuple(map(float, last))
    slack = tuple(16 * _EPS * max(abs(x), abs(y)) + 1e-300 for x, y in zip(a, b))

    def box(lo, hi):
        ends = [[x + t * (y - x) for x, y in zip(a, b)] for t in (lo, hi)]
        return (tuple(min(x, y) - s for x, y, s in zip(*ends, slack)), tuple(max(x, y) + s for x, y, s in zip(*ends, slack)))
    return box


def _world_box(curve):
    """Outward boxes in metres of an edge on a NURBS surface or of a section curve."""
    from ._canonical_plate_joint import _certified_world_bounds, _fine_world_bounds
    normal = ()
    if type(curve) is PlaneNurbsCurve:                      # |m . x - d| <= reach for every point of the curve
        m, d, _square, _limit, reach = curve._plane_slab()
        normal, offset, reach = tuple(map(float, m)), float(d), float(reach) * (1 + 1e-15)
        steep = max(map(abs, normal))

    def box(lo, hi):
        low, high = (_certified_world_bounds if hi - lo > 2.0 ** -8 else _fine_world_bounds)(curve, lo, hi)
        low, high = list(map(float, low)), list(map(float, high))
        for k, slope in enumerate(normal):
            if abs(slope) < .1 * steep:
                continue
            rows = [sorted((factor * a, factor * b)) for j, (factor, a, b) in enumerate(zip(normal, low, high)) if j != k]
            slack = reach + 32 * _EPS * (abs(offset) + sum(max(abs(a), abs(b)) for a, b in rows) + abs(slope) * max(
                abs(low[k]), abs(high[k])))
            ends = sorted(((offset - sum(b for _, b in rows) - slack) / slope, (offset - sum(a for a, _ in rows) + slack) / slope))
            tight = max(low[k], ends[0]), min(high[k], ends[1])
            if tight[0] <= tight[1]:
                low[k], high[k] = tight
        return tuple(low), tuple(high)
    return box


def _projected(frame, world):
    """The boxes of ``world`` in the coordinates of a plane, after a move square onto it."""
    def box(lo, hi):
        low, high = world(lo, hi)
        corners = [frame.uv(tuple((low, high)[i >> k & 1][k] for k in range(3))) for i in range(8)]
        return _outward([(min(c[k] for c in corners), max(c[k] for c in corners)) for k in (0, 1)])
    return box


def _gap2(first, second):
    """A lower bound of the squared distance of two boxes (rounded down)."""
    total = 0.
    for a, b, c, d in zip(first.low, first.high, second.low, second.high):
        gap = max(a - d, c - b, 0.)
        total += gap * gap
    return total * (1 - 1e-14)


def _clear(first, second, limit, check):
    """Whether two sets of pieces are proved farther apart than ``limit``; at 0 it is enough that they do not meet."""
    rest, pending = ((one, two) for one in first for two in second), []
    left, halvings, bound = PAIR_LIMIT, SPLIT_LIMIT, limit * limit * (1 + 1e-14)
    while True:
        if not pending:
            following = next(rest, None)
            if following is None:
                return True
            pending.append(following)
        check()
        left -= 1
        if left < 0:
            return False
        one, two = pending.pop()
        if _gap2(one, two) > bound:
            continue
        halvings -= (one if one.size >= two.size else two)._halves is None
        if halvings < 0:
            return False
        try:
            if one.size >= two.size:
                pending.extend((half, two) for half in one.halves())
            else:
                pending.extend((one, half) for half in two.halves())
        except _Undecided:
            return False


# ------------------------------------------------------------------------------------------------ closed loops


class _Item:
    """One edge of a loop in a chart: its pieces between fixed parameters, and a box for each of its true ends.

    A straight line is given by its two end points (``line``) and stands for itself in the polygon."""

    def __init__(self, box, cuts, ends, line=None, forward=True, middle=None):
        self.box, self.ends, self.line, self.forward, self.middle = box, ends, line, forward, middle
        self.pieces = [_Piece(box, lo, hi) for lo, hi in zip(cuts, cuts[1:])]


def _line_item(first, last):
    box = _segment_box(first, last)
    middle = tuple((Fraction(a) + Fraction(b)) / 2 for a, b in zip(first, last))
    exact = tuple(map(Fraction, first)), tuple(map(Fraction, last))
    return _Item(box, (0., 1.), tuple((p, p) for p in exact), exact, middle=(middle, middle))


def _common(first, second):
    """A point of both boxes. They hold one common point of the curve, so there is one."""
    low = [max(Fraction(a), Fraction(b)) for a, b in zip(first[0], second[0])]
    high = [min(Fraction(a), Fraction(b)) for a, b in zip(first[1], second[1])]
    if any(a > b for a, b in zip(low, high)):
        raise _Undecided("the boxes of a closed cut do not join")
    return tuple((a + b) / 2 for a, b in zip(low, high))


def _apart_boxes(low, high, place):
    return any(b < c or d < a for a, b, c, d in zip(low, high, *place))


def _segment_misses(first, last, place):
    """Whether a straight line in exact numbers does not meet a box."""
    (x0, y0), (x1, y1) = place
    if any(max(a, b) < c or min(a, b) > d for a, b, c, d in zip(first, last, *place)):
        return True
    values = [(last[0] - first[0]) * (y - first[1]) - (last[1] - first[1]) * (x - first[0]) for x in (x0, x1) for y in (y0, y1)]
    return min(values) > 0 or max(values) < 0


def _winding(polygon, point):
    """The winding number of a closed polygon round a point that is not on it, in exact numbers."""
    turns, (x, y) = 0, point
    for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1]):
        if (ay <= y) != (by <= y):
            side = (bx - ax) * (y - ay) - (x - ax) * (by - ay)
            if by > ay and side > 0:
                turns += 1
            elif by < ay and side < 0:
                turns -= 1
    return turns


def _turns(loop, place, check):
    """How often a closed loop goes round every point of the box ``place``; ``None`` when that is not decided.

    ``loop``: items in order; one item with ``closed`` ends is a whole ring. See the module's text for the proof."""
    place = tuple(tuple(map(Fraction, side)) for side in place)
    left, polygon, ends = TURN_LIMIT, [], []
    for item in loop:
        if item.line is not None:
            check()
            left -= 1
            if left < 0 or not _segment_misses(*item.line, place):
                return None
            polygon.extend(item.line)
            ends.append(item.ends)
            continue
        boxes, pending = [], list(reversed(item.pieces))
        while pending:
            check()
            left -= 1
            if left < 0:
                return None
            piece = pending.pop()
            if _apart_boxes(piece.low, piece.high, place):
                boxes.append((piece.low, piece.high))
                continue
            try:
                pending.extend(reversed(piece.halves()))
            except _Undecided:
                return None
        joints = [_common(a, b) for a, b in zip(boxes, boxes[1:])]
        if item.ends is None:                               # a whole ring: its last box joins its first
            points = [_common(boxes[-1], boxes[0]), *joints]
        else:
            points = [_common(item.ends[0], boxes[0]), *joints, _common(boxes[-1], item.ends[1])]
        polygon.extend(points if item.forward else points[::-1])
        ends.append(None if item.ends is None else item.ends if item.forward else item.ends[::-1])
    if ends != [None]:
        for (_, last), (first, _) in zip(ends, ends[1:] + ends[:1]):
            low = tuple(min(Fraction(a), Fraction(b)) for a, b in zip(last[0], first[0]))
            high = tuple(max(Fraction(a), Fraction(b)) for a, b in zip(last[1], first[1]))
            if low != high and not _apart_boxes(low, high, place):
                corner = [last[0], first[0]] if last[0] == last[1] and first[0] == first[1] else None
                if corner is None or not _segment_misses(*corner, place):
                    return None
    return _winding(polygon, tuple((a + b) / 2 for a, b in zip(*place)))


def _closing(loop):
    """The straight pieces between the true ends of consecutive items, where these are not one point."""
    found = []
    ends = [item.ends if item.forward else item.ends[::-1] for item in loop]
    for (_, last), (first, _) in zip(ends, ends[1:] + ends[:1]):
        if last != first or last[0] != last[1]:
            low = tuple(_float_down(min(Fraction(a), Fraction(b))) for a, b in zip(last[0], first[0]))
            high = tuple(_float_up(max(Fraction(a), Fraction(b))) for a, b in zip(last[1], first[1]))
            if last[0] == last[1] and first[0] == first[1]:
                found.append(_Piece(_segment_box(last[0], first[0]), 0., 1.))
            else:
                found.append(_Piece(lambda _lo, _hi, box=(low, high): box, 0., 1.))
    return found


# ------------------------------------------------------------------------------------------------ boundaries of faces


class _Boundary:
    """The loops of a face, or of a piece of one, for the questions about a ring.

    ``loops``: one list of items per loop, in the chart where "inside" is asked; ``world``: sets of pieces in metres, and
    ``closing``: pieces in the chart, all of which a ring has to be clear of."""

    def __init__(self, loops, world, closing=()):
        self.loops, self.world, self.closing = loops, world, closing


def _plate_boundary(frame, loops):
    """``loops``: per loop the straight edges as pairs of stored points, in order."""
    items, stored, moved = [], [], []
    for loop in loops:
        flat = []
        for ends in loop:
            uv = [frame.uv(point) for point in ends]
            flat.append(_line_item(*uv))
            stored.append(_Piece(_segment_box(*ends), 0., 1.))
            moved.append(_Piece(_segment_box(*(frame.world(*point) for point in uv)), 0., 1.))
        items.append(flat)
        for (_, last), (first, _) in zip(loop, loop[1:] + loop[:1]):
            if tuple(last) != tuple(first):
                stored.append(_Piece(_segment_box(last, first), 0., 1.))
                moved.append(_Piece(_segment_box(*(frame.world(*frame.uv(point)) for point in (last, first))), 0., 1.))
    return _Boundary(items, (stored, moved))


def _shell_boundary(model, face, surface):
    chart, loops, world = _Chart(surface), [], []
    for loop in (face.loop, *face.holes):
        items = []
        for use in loop:
            curve = model.edges[use.edge].curve
            if type(curve) is CurveOnSurface and curve.support == surface and _is_segment_pcurve(curve) and curve.transform == _IDENTITY:
                item = _line_item(*(curve.pcurve.exact_point(t) for t in ((0, 1) if use.forward else (1, 0))))
            elif type(curve) is PlaneNurbsCurve and curve.surface == surface:
                cuts = (0., *curve.breakpoints(), 1.)

                def box(lo, hi, curve=curve):
                    return _outward(_piece_rect(curve, chart, lo, hi))
                ends = tuple(tuple(zip(*chart.rect(*curve.chart_enclosure(t)))) for t in (0., 1.))
                item = _Item(box, cuts, ends, forward=use.forward, middle=tuple(zip(*chart.rect(*curve.chart_enclosure(.5)))))
            else:
                raise _Undecided("the curved face has an edge of a kind that a closed cut is not compared with")
            items.append(item)
            world.append(_Piece(_world_box(curve), 0., 1.))
        loops.append(items)
    return _Boundary(loops, (world,), [piece for loop in loops for piece in _closing(loop)])


def _holds(boundary, ring, side, check):
    """Whether a face whose boundary is proved clear of a ring holds the ring, and which of its holes lie inside the ring.

    Returns ``None`` when the ring is outside the face, else ``(the sense of the outer loop, the holes inside the ring)``."""
    place, whole = ring.place[side], ring.items[side]

    def ask(loop, at):
        turns = _turns(loop, at, check)
        if turns is None or abs(turns) > 1:
            raise _Undecided("what a closed cut lies inside of is not certified")
        return turns
    sense, inner = ask(boundary.loops[0], place), []
    if ask([whole], boundary.loops[0][0].middle) and sense:
        raise _Undecided("a closed cut and an outline would each hold the other")
    if not sense:
        return None
    for number, loop in enumerate(boundary.loops[1:]):
        around, within = ask(loop, place), ask([whole], loop[0].middle)
        if around and within:
            raise _Undecided("a closed cut and an opening would each hold the other")
        if around:
            return None
        if within:
            inner.append(number)
    return sense, tuple(inner)


def _clear_of(boundary, ring, side, limit, check):
    """Rows 2, 3 and 5: the ring is farther than ``limit`` from every edge, and so disjoint from it in the chart."""
    return all(_clear(ring.world, pieces, limit, check) for pieces in boundary.world) and _clear(
        ring.items[side].pieces, boundary.closing, 0., check)


def _rings_clear(first, second, check):
    """Row 4. The planes of two plates can say it at once: parallel, and farther apart than the limit."""
    limit = max(first.limit, second.limit)
    (m, d, square, _limit, reach), (n, e, _square, _limit2, reach2) = first.curve._plane_slab(), second.curve._plane_slab()
    if all(m[i] * n[j] == m[j] * n[i] for i, j in ((0, 1), (1, 2), (2, 0))):
        k = next(k for k in range(3) if m[k])
        scale = n[k] / m[k]                                 # the second plane: m . x = e / scale
        gap = abs(d - e / scale) - reach - abs(reach2 / scale)
        if gap > 0 and gap * gap > Fraction(limit) ** 2 * square:
            return True
    return _clear(first.world, second.world, limit, check)


# ------------------------------------------------------------------------------------------------ rings

PLATE, SHELL = 0, 1


class Ring:
    """One closed branch of the section of a plate's plane and a NURBS surface, divided at its own break points."""

    def __init__(self, plate, shell, curve, frame, limit, check):
        self.plate, self.shell, self.curve, self.limit = plate, shell, curve, limit
        breaks = tuple(sorted({0., *map(float, curve.breakpoints()), 1.}))
        _m, _d, square, _limit, slab = curve._plane_slab()
        if slab * slab * 16 > Fraction(limit) ** 2 * square:
            raise _Undecided("the calculation of a closed cut is not finer than the tolerance")
        world, chart = _world_box(curve), _Chart(curve.surface)
        self.world = [_Piece(world, lo, hi) for lo, hi in zip(breaks, breaks[1:])]
        self.items = (_Item(_projected(frame, world), breaks, None),
                      _Item(lambda lo, hi: _outward(_piece_rect(curve, chart, lo, hi)), breaks, None))
        self.place = (_projected(frame, world)(0., 0.), self.items[SHELL].box(0., 0.))
        # Row 4: a break point within the limit of its neighbour, or of the start, is left out: the curve stays the same.
        start, kept = np.asarray(curve.evaluate(0.)), [0.]
        last = start
        for t in breaks[1:-1]:
            point = np.asarray(curve.evaluate(t))
            if min(np.linalg.norm(point - last), np.linalg.norm(point - start)) > 2 * limit:
                kept.append(t)
                last = point
        if len(kept) < 3:
            raise _Undecided("a closed cut is too small for the tolerances of its faces")
        self.cuts = (*kept, 1.)
        self.pieces = tuple(curve.subcurve(lo, hi) for lo, hi in zip(self.cuts, self.cuts[1:]))
        # Not a proof: the length of such a piece does not converge, so the joint would be refused later, after the work.
        for piece in self.pieces:
            first, middle, last = np.linalg.norm(piece.derivative(np.array([0., .5, 1.])), axis=-1)
            if not max(first, last) < 1e6 * middle:
                raise _Definite("a piece of a closed cut turns a whole quarter, and its length does not converge")
        self.sense = tuple(self._sense(side, check) for side in (PLATE, SHELL))
        self._require_height(frame, limit, check)

    def _inside_points(self, side, check):
        """Points proved inside the ring, with its sense there; the middle of its box first."""
        pieces = self.items[side].pieces
        low = [min(piece.low[k] for piece in pieces) for k in (0, 1)]
        high = [max(piece.high[k] for piece in pieces) for k in (0, 1)]
        steps = sorted(((i, j) for i in range(1, GRID + 1) for j in range(1, GRID + 1)),
                       key=lambda at: (abs(2 * at[0] - GRID - 1) + abs(2 * at[1] - GRID - 1), at))
        for step in steps:
            point = tuple(a + (b - a) * k / (GRID + 1) for a, b, k in zip(low, high, step))
            turns = _turns([self.items[side]], (point, point), check)
            if turns in (1, -1):
                yield turns, point

    def _sense(self, side, check):
        """Row 5b."""
        for turns, _point in self._inside_points(side, check):
            return turns
        raise _Undecided(DIRECTION)

    def require_area(self, frame, check):
        """The model's own check asks for the certified area of the ring in the plane, in up to eight halvings of its pieces.
        It is asked here, in up to five, so that a cut for which it fails is refused before the work and not after."""
        from .plane_section_plate import loop_area
        count, ends = len(self.pieces), [piece.evaluate(0.) for piece in self.pieces]
        try:
            loop_area(SimpleNamespace(
                edges={k: SimpleNamespace(curve=piece, start=k, end=(k + 1) % count) for k, piece in enumerate(self.pieces)},
                vertex_position=ends.__getitem__), [OrientedEdge(k, True) for k in range(count)], frame, check, levels=5)
        except GeometryError as error:
            if str(error) != "bounded plate curved cycle orientation is not certified":
                raise
            raise _Definite("the area inside a closed cut is not certified, which every stored piece needs") from None

    def _require_height(self, frame, limit, check):
        """The part of the surface inside the ring leaves the plate's plane by more than the limit somewhere."""
        normal = np.array([float(x) for x in frame.normal])
        normal /= np.linalg.norm(normal)
        origin = np.array([float(x) for x in frame.origin])
        for _turns_there, point in self._inside_points(SHELL, check):
            if abs(float(normal @ (np.asarray(self.curve.surface.evaluate(*point)) - origin))) > 2 * limit:
                return
        raise _Definite(TOUCHES)

    def whole(self, side, forward):
        """The ring as a loop of a piece, in the direction in which the piece has it."""
        item = self.items[side]
        return _Item(item.box, (*(piece.lo for piece in item.pieces), 1.), None, forward=forward, middle=self.place[side])

    @property
    def key(self):
        return self.plate, self.shell, self.curve.path


# ------------------------------------------------------------------------------------------------ step 1


class Question:
    """The one account of a call: what main's try used is counted on, and the caller's callback is asked as main asks it."""

    def __init__(self, model, policy, note):
        self.model, self.policy, self.note = model, policy, note
        self.examined, self.pairs = note.counts()
        note.counts = lambda: (self.examined, self.pairs)
        self.records = ()

    def watch(self, faces):
        """What this route reads: after a question to the caller it must be the same objects. The checksum of the whole
        model is compared at the start and by the general planner."""
        model = self.model
        edges = {use.edge for face in faces for loop in (model.faces[face].loop, *model.faces[face].holes) for use in loop}
        ends = {end for edge in edges for end in (model.edges[edge].start, model.edges[edge].end)}
        self.records = tuple((store, key, store[key]) for store, keys in (
            (model.faces, faces), (model.edges, edges), (model.vertices, ends)) for key in keys)
        self.state = model.revision, model.tolerance

    def check(self):
        self.examined += 1
        policy = self.policy
        if policy.cancellation_check is not None:
            if caller_says(lambda: self.note.truth(self.note.ask(policy.cancellation_check))):
                raise GeometryError("intersection planning cancelled")
            if not self.note.open:
                raise GeometryError("the policy changed during intersection planning")
            if self.records and (self.model.revision != self.state[0] or self.model.tolerance is not self.state[1]
                                 or any(store.get(key) is not value for store, key, value in self.records)):
                self.note.open = False
                raise GeometryError("geometry changed during intersection planning")
        if policy.max_predicates is not None and self.examined > policy.max_predicates:
            raise GeometryError("intersection planning predicate budget exhausted")

    def pair(self):
        self.check()
        self.pairs += 1
        if self.policy.max_candidate_pairs is not None and self.pairs > self.policy.max_candidate_pairs:
            raise GeometryError(
                f"intersection planning exceeds maximum_candidate_pairs={self.policy.max_candidate_pairs}")


def _operand_faces(model, handles):
    faces, members = set(), set()
    for handle in handles:
        if handle.kind == "face":
            faces.add(handle.id)
        elif handle.kind == "sheet":
            faces.update(model.face_uses[use].face_id for use in model.sheets[handle.id].face_use_ids)
        elif handle.kind == "member":
            members.add(handle.id)
    return sorted(faces), sorted(members)


def _straight_loops(model, face):
    """The edges of a plate as pairs of stored points, or a refusal for an edge of another kind."""
    loops = []
    for loop in (face.loop, *face.holes):
        ends = []
        for use in loop:
            curve = freeze_edge(model, use.edge)
            if type(curve) is not LinePath:
                raise _Undecided("a plate with a closed cut has straight edges only")
            ends.append((curve.start, curve.end) if use.forward else (curve.end, curve.start))
        loops.append(ends)
    return loops


class _Reach:
    """Where whole faces and beams can be, and the limit that counts for two of them."""

    def __init__(self, model):
        self.model, self._bodies = model, {}

    def limit(self, *extents):
        extent = max((value for value in extents if math.isfinite(value)), default=0.)
        return max(self.model.tolerance.effective_length(extent), self.model.tolerance.effective_surface_residual(extent))

    def face(self, face_id):
        """The body of a face, the box of all of it, and the size of that box."""
        if face_id not in self._bodies:
            from ._whole_face_reach import flat_body, model_loops, nurbs_body
            face = self.model.faces[face_id]
            loops = model_loops(self.model, face)
            if type(face.surface) is Plane:
                boxes = [curve.bounds() for loop in loops for curve, _forward in loop]
                extent = float(np.linalg.norm(np.max([b for _, b in boxes], axis=0) - np.min([a for a, _ in boxes], axis=0)))
                # The outline can lie off the stated plane, and the material then lies outside the hull of its edges.
                body = flat_body(face.surface, loops, self._off(face))
            else:
                body = nurbs_body(face.surface, loops)
            low, high = body.box
            self._bodies[face_id] = body, low, high, float(np.linalg.norm(high - low))
        return self._bodies[face_id]

    def _off(self, face):
        """The farthest that the outline is from the stated plane, per coordinate (rounded up). A bent edge counts with the
        corners of its box, which is more: such a plate is then only proved apart from what is far away."""
        frame, most = ExactPlane.from_plane(face.surface), Fraction(0)
        for loop in (face.loop, *face.holes):
            for use in loop:
                curve = freeze_edge(self.model, use.edge)
                if type(curve) is LinePath:
                    points = curve.start, curve.end
                else:
                    low, high = curve.bounds()
                    points = [tuple((low, high)[i >> k & 1][k] for k in range(3)) for i in range(8)]
                for point in points:
                    moved = frame.world(*frame.uv(tuple(map(float, point))))
                    most = max(most, *(abs(Fraction(float(x)) - y) for x, y in zip(point, moved)))
        return _float_up(most)

    def faces_apart(self, first, second, poll):
        from ._whole_face_reach import apart
        (one, low, high, size), (two, low2, high2, size2) = self.face(first), self.face(second)
        limit = self.limit(size, size2)
        if np.any(high < low2 - limit) or np.any(high2 < low - limit):
            return True
        return apart(one, two, limit, poll)

    def edge_apart(self, edge_id, face_id, poll):
        """Row 7 for a beam: its edge is farther from the whole NURBS face than the limit."""
        from ._whole_face_reach import apart, edge_body
        curve = freeze_edge(self.model, edge_id)
        low, high = curve.bounds()
        body, _low, _high, size = self.face(face_id)
        return apart(body, edge_body(curve), self.limit(size, float(np.linalg.norm(high - low))), poll)


def _on_sheet(model, face_id):
    """The attachments to a sheet of this face whose station is on the face, as ``(attachment, its point or None)``. They name
    their face. No point: it cannot be carried, also when the name is that of a face which has become this one since. An
    attachment of a face that was cut into several before keeps the old name, as main leaves it: it is not one of this face."""
    found = []
    for sheet in sorted({model.face_uses[use].sheet_id for use in model._face_structural_uses.get(face_id, ())}):
        for item in (model.attachments[identifier] for identifier in sorted(model._target_attachments.get(("sheet", sheet), ()))):
            names, point = item.metadata.get("face_sequence", ()), None
            known = isinstance(names, (tuple, list)) and names and all(type(name) is int for name in names)
            now = {ref.id for name in names for ref in model.resolve_ref(EntityRef("face", name))} if known else {face_id}
            if face_id not in now or face_id not in names and len(now) > 1:
                continue
            if known and tuple(names) == (face_id,) and len(item.target_parameters) == 2 and all(
                    value.start == value.end for value in item.target_parameters):
                point = tuple(map(float, model.face_point(face_id, *(value.start for value in item.target_parameters))))
            found.append((item, point))
    return found


def _require_carried_shell(model, face_id):
    """4.3: what is fastened to the NURBS face is not moved to its pieces."""
    from .joint_edges import query_joint_edge
    from .plane_split import _qualify_sheet_ownership
    face = model.faces[face_id]
    _qualify_sheet_ownership(model, face_id)
    if model._target_attachments.get(("face", face_id)) or model._source_attachments.get(("face", face_id)) or _on_sheet(model, face_id):
        raise _Definite(f"attachments on the curved face:{face_id} are not carried to the pieces of a closed cut")
    if model.interior_edges_for_face(face_id):
        raise _Definite(f"interior edges of the curved face:{face_id} are not carried to the pieces of a closed cut")
    if face.parameterization is not None and face.parameterization != face.surface:
        raise _Definite(f"the curved face:{face_id} has a parameterization of its own, which a closed cut does not carry")
    for loop in (face.loop, *face.holes):
        for use in loop:
            if model._edge_member_uses.get(use.edge):
                raise _Definite(f"a beam on an edge of the curved face:{face_id} is not carried by a closed cut")
            if query_joint_edge(model, use.edge).declared:
                raise _Definite(f"a declared joint on an edge of the curved face:{face_id} is not carried by a closed cut")


def _require_carried_plate(model, face_id):
    """Sheets as for a flat plate today; points are carried by :meth:`_Application.locate`; attachments along a line are not."""
    owners = [model.face_uses[use] for use in sorted(model._face_structural_uses.get(face_id, ()))]
    shared = all(owner.metadata.get("anygeometry.shared_region") is True for owner in owners) and len(
        {owner.sheet_id for owner in owners}) == len(owners)
    if len(owners) > 1 and not shared:
        raise _Definite(f"the plate face:{face_id} of a closed cut has multiple structural owners")
    _own_coordinates(model, face_id)
    if model.interior_edges_for_face(face_id):
        raise _Definite(f"interior edges of the plate face:{face_id} are not carried to the pieces of a closed cut")
    for identifier in sorted(model._target_attachments.get(("face", face_id), ())):
        if any(value.start != value.end for value in model.attachments[identifier].target_parameters):
            raise _Definite(f"an attachment along a line on the plate face:{face_id} is not carried by a closed cut")
    for _item, point in _on_sheet(model, face_id):
        if point is None:
            raise _Definite(f"an attachment to the sheet of the plate face:{face_id} is not one point, which a closed cut does not carry")
    for identifier in sorted(model._source_attachments.get(("face", face_id), ())):
        if model.attachments[identifier].target_kind is not AttachmentTargetKind.VERTEX:
            raise _Definite(f"an attachment along a line on the plate face:{face_id} is not carried by a closed cut")


def find_rings(model, handles, question):
    """Step 1: every pair of a flat plate and a NURBS face, proved to be a ring pair or apart.

    Returns a :class:`RingPlan`, or ``None`` when no pair has a ring. Raises when a pair is not decided."""
    from .nurbs_metric import certify_projected_chart
    from .nurbs_sweep_chart import has_sweep_chart
    from .plane_nurbs import plane_nurbs_section
    check = question.check
    faces, _members = _operand_faces(model, handles)
    plates = [face for face in faces if type(model.faces[face].surface) is Plane]
    shells = [face for face in faces if isinstance(model.faces[face].surface, NurbsSurface)]
    reach, passed, rings, senses = _Reach(model), set(), [], {}
    boundaries, frames, edges = {}, {}, {}
    question.watch({*plates, *shells})

    def boundary(face_id):
        if face_id not in boundaries:
            face = model.faces[face_id]
            if type(face.surface) is Plane:
                frames[face_id] = ExactPlane.from_plane(face.surface)
                boundaries[face_id] = _plate_boundary(frames[face_id], _straight_loops(model, face))
            else:
                if type(face.surface) is not NurbsSurface or has_sweep_chart(face):
                    raise _Undecided("the curved face has no chart of its own")
                boundaries[face_id] = _shell_boundary(model, face, face.surface)
        return boundaries[face_id]

    def edges_of(face_id):
        if face_id not in edges:
            face = model.faces[face_id]
            edges[face_id] = {use.edge for loop in (face.loop, *face.holes) for use in loop}
        return edges[face_id]
    for shell in shells:
        embedded = False
        for plate in plates:
            question.pair()
            if edges_of(plate) & edges_of(shell):
                raise _Undecided("a plate shares an edge with the curved face")
            if any(not np.all(np.isfinite(side)) for face in (plate, shell) for side in reach.face(face)[1:3]):
                raise _Undecided("a face has no finite box")
            size = max(reach.face(plate)[3], reach.face(shell)[3])
            limit = reach.limit(size)
            low, high = (np.asarray(reach.face(plate)[k]) for k in (1, 2))
            low2, high2 = (np.asarray(reach.face(shell)[k]) for k in (1, 2))
            pair = frozenset((plate, shell))
            if np.any(high < low2 - limit) or np.any(high2 < low - limit):
                passed.add(pair)
                continue
            plane = model.faces[plate].surface
            section = plane_nurbs_section(plane, model.faces[shell].surface)
            if section.coincident:
                raise _Undecided("the plate and the curved face lie in one plane")
            inside = []
            if section.paths and all(path.closed for path in section.paths):
                if not embedded:
                    certify_projected_chart(model.faces[shell].surface)
                    embedded = True
                on_plate, on_shell = boundary(plate), boundary(shell)
                for path in range(len(section.paths)):
                    ring = Ring(plate, shell, PlaneNurbsCurve.from_plane(plane, model.faces[shell].surface, path),
                                frames[plate], limit, check)
                    if not _clear_of(on_shell, ring, SHELL, limit, check):
                        raise _Definite(NEAR_SHELL_EDGE)
                    if not _clear_of(on_plate, ring, PLATE, limit, check):
                        raise _Definite(NEAR_PLATE_EDGE)
                    held = [_holds(face, ring, side, check) for side, face in ((PLATE, on_plate), (SHELL, on_shell))]
                    if None not in held:
                        ring.require_area(frames[plate], check)
                        inside.append(ring)
                        senses.update({plate: held[PLATE][0], shell: held[SHELL][0]})
            if inside:
                rings.extend(inside)
            elif not reach.faces_apart(plate, shell, check):
                raise _Undecided("a plate and a curved face are not proved apart")
            passed.add(pair)
    if not rings:
        return None
    for number, first in enumerate(rings):                  # row 4
        for second in rings[number + 1:]:
            if (first.plate == second.plate or first.shell == second.shell) and not _rings_clear(first, second, check):
                raise _Definite(NEAR_RING)
    for shell in sorted({ring.shell for ring in rings}):
        if any(edges_of(other) & edges_of(shell) for other in faces if other != shell):
            raise _Undecided("the curved face shares an edge with another face of the call")
        _require_carried_shell(model, shell)
    for plate in sorted({ring.plate for ring in rings}):
        _require_carried_plate(model, plate)
    return RingCuts(model, tuple(rings), frozenset(passed), reach, frames, senses)


# ------------------------------------------------------------------------------------------------ the plan


@dataclass(frozen=True, slots=True)
class ClosedCut:
    """What a plan shows of a closed cut: the faces, the curve and where it is divided. Apply reads nothing of it."""
    plate: int
    shell: int
    curve: PlaneNurbsCurve
    parameters: tuple[float, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class RingPlan(IntersectionPlan):
    """A plan with closed cuts. Only the plan that the planner gave out can be applied, no copy of it."""
    closed_cuts: tuple[ClosedCut, ...] = field(default=(), repr=False, metadata={"definition": False})


#: id(plan) -> (weak reference to it, (its model, its signature, its :class:`RingCuts`)), as for the bounded plans. Code that reaches
#: into this module, or that rewrites the frozen plan while it is applied, is trusted here as it is for every plan.
_PLANS = {}


def _signed(plan):
    from .bounded_nurbs import _signature
    if type(plan) is not RingPlan or type(plan.closed_cuts) is not tuple or any(type(cut) is not ClosedCut for cut in plan.closed_cuts):
        return None
    return _signature(plan), [(cut.plate, cut.shell, id(cut.curve), id(cut.parameters)) + (
        (cut.curve.plane_record, id(cut.curve.surface), cut.curve.path, cut.curve.domain) if type(cut.curve) is PlaneNurbsCurve else ()) for cut in plan.closed_cuts]


def _issue(model, plan, cuts):
    """Enters the plan in the register: it, and no copy of it, can be applied to this model."""
    cuts._reach, key = None, id(plan)
    _PLANS[key] = ref(plan, lambda _weak: _PLANS.pop(key, None)), (ref(model), _signed(plan), cuts)
    return plan


def _apply_plan(model, plan, policy, run):
    """``run(application)``, for exactly the plan that was given out; each face is checked once meanwhile."""
    found = _PLANS.get(id(plan))
    if found is None or found[0]() is not plan or found[1][0]() is not model or found[1][1] != _signed(plan):
        raise GeometryError("a plan with closed cuts was copied, changed or belongs to another model")
    if model._transaction_journal is not None:
        raise GeometryError("a plan with closed cuts is applied only through the committed owner path")
    cuts = found[1][2]
    faces = [model.handle("face", face) for face in sorted(cuts.faces) if face in model.faces]
    with checking_faces_once(model, faces, policy):
        return run(_Application(cuts, plan))


class RingCuts:
    """The rings of one call: what the general planner passes over, where each ring goes, and what apply has to find."""

    plan_type = RingPlan

    def __init__(self, model, rings, passed, reach, frames, senses):
        self.rings, self.passed, self._reach, self._frames, self.senses = rings, passed, reach, frames, senses
        self.source = self.work = None
        self.faces = {face for ring in rings for face in (ring.plate, ring.shell)}
        self.bases, self.numbers = {}, {}
        # From every plate as it is now, for its pieces; apply divides its edges first, which changes the rounding of coordinates
        # that are read from them: the coordinates, the joints of its sheet, and where all joints on it are.
        plates = sorted({ring.plate for ring in rings})
        self.charts = {plate: _own_coordinates(model, plate) for plate in plates}
        self.sheets = {plate: tuple((item.id, point) for item, point in _on_sheet(model, plate)) for plate in plates}
        self.places = {identifier: point for found in self.sheets.values() for identifier, point in found}
        for plate in plates:
            for item in (model.attachments[identifier] for identifier in model._target_attachments.get(("face", plate), ())):
                self.places[item.id] = tuple(map(float, model.face_point(plate, *(value.start for value in item.target_parameters))))
        #: What every such joint fastens, where that is, and the tolerance it states. One that keeps two things apart fastens nothing.
        self.sources = {identifier: (None if item.kind is AttachmentKind.INTENTIONALLY_DISCONNECTED else _source_point(model, item),
                                     item.tolerance_used)
                        for identifier, item in ((identifier, model.attachments[identifier]) for identifier in self.places)}
        for identifier, (source, stated) in sorted(self.sources.items()):
            # One that is not as good as it says before the call, as after a change of the coordinates of its plate, has no right piece.
            place = self.places[identifier]
            if source is None and model.attachments[identifier].kind is not AttachmentKind.INTENTIONALLY_DISCONNECTED:
                raise _Definite(f"attachment:{identifier} fastens more than one point, which a closed cut does not carry")
            if source is not None and not math.dist(source, place) <= (stated or 28 * _EPS * _size(place)) + 4 * _EPS * _size(place):
                raise _Definite(f"attachment:{identifier} is further from what it fastens than its tolerance")
        for plate in plates:                    # coordinates of its own can lie beside a plate; then its joints are not on its pieces
            plane, limit = model.faces[plate].surface, min(ring.limit for ring in rings if ring.plate == plate)
            normal = np.cross(plane.u_vector, plane.v_vector)
            normal = normal / np.linalg.norm(normal)
            for identifier in (*(item for item, point in self.sheets[plate] if point is not None),
                               *(item for item in model._target_attachments.get(("face", plate), ()) if item in self.places)):
                if not abs(float(normal @ np.subtract(self.places[identifier], plane.origin))) <= limit:
                    raise _Definite(f"attachment:{identifier} is not in the plane of the plate face:{plate}")

    # what the general planner asks ------------------------------------------------------------------------

    def passes(self, first, second):
        return frozenset((first, second)) in self.passed

    def beam_apart(self, edge_id, face_id, check):
        """Row 7: a beam that is not clear of a NURBS face by boxes alone. Without the proof it is left to today's refusal."""
        with _charging(self.work):
            return self._reach.edge_apart(edge_id, face_id, check)

    @staticmethod
    def asked(model, note):
        """After every question to the caller: a change ends the call at once, also one that would be taken back later."""
        if not note.open:
            raise GeometryError("the policy changed during intersection planning")
        if model.revision != note.revision or model._transaction_journal is not None:
            note.open = False
            raise GeometryError("geometry changed during intersection planning")

    def shown(self):
        return tuple(ClosedCut(ring.plate, ring.shell, replace(ring.curve), ring.cuts) for ring in self.rings)

    def start(self, model, arrangements, domains, tolerances):
        """Step 3: a face that only a ring cuts starts as one piece: all its own loops, with their own directions."""
        known = {arrangement.face_id for arrangement in arrangements}
        added = []
        for face_id in sorted(self.faces - known):
            if type(model.faces[face_id].surface) is Plane:
                added.append(self._whole(model, face_id, domains[face_id].support, tolerances))
        return (*arrangements, *added)

    def _whole(self, model, face_id, support, tolerances):
        face, paths, loops = model.faces[face_id], [], []
        for loop in (face.loop, *face.holes):
            loops.append(tuple((len(paths) + k, use.forward) for k, use in enumerate(loop)))
            paths.extend(ArrangementPath(freeze_edge(model, use.edge), use.edge) for use in loop)
        length, area = tolerances(face_id)
        return MaterialArrangement(face_id, tuple(paths), (ArrangementCell(loops[0], tuple(loops[1:])),), 0., length, area, support)

    def insert(self, model, arrangements, tolerances, check):
        """Step 4: each ring goes into the one piece that holds it, on the plate and on the NURBS face alike."""
        known = {arrangement.face_id for arrangement in arrangements}
        whole = [self._whole(model, face, model.faces[face].surface, tolerances) for face in sorted(self.faces - known)]
        if any(type(item.support) is Plane for item in whole) or any(
                type(item.support) is not Plane for item in arrangements if item.face_id in self.faces):
            raise GeometryError("a face with a closed cut has another arrangement than was proved")
        with _charging(self.work):
            return tuple(self._with_rings(model, item, check) if item.face_id in self.faces else item
                         for item in (*arrangements, *whole))

    def _cell_boundary(self, face_id, paths, cell):
        """The boundary of a piece of a plate before any ring is put in."""
        loops = []
        for loop in (cell.outer, *cell.holes):
            ends = []
            for index, forward in loop:
                curve = paths[index].curve
                if type(curve) is not LinePath:
                    raise RingRefused("a plate with a closed cut has straight edges only")
                ends.append((curve.start, curve.end) if forward else (curve.end, curve.start))
            loops.append(ends)
        return _plate_boundary(self._frames[face_id], loops)

    def _oriented(self, face_id, paths, cell):
        """A piece of a plate with every opening the other way round than its outline, and its boundary. A flat plate may have
        been drawn with both the same way round; the check of a plate with a curved edge does not take that."""
        boundary = self._cell_boundary(face_id, paths, cell)
        areas = [sum(a[0] * b[1] - a[1] * b[0] for a, b in (item.line for item in loop)) for loop in boundary.loops]
        if not all(areas):
            raise RingRefused("the direction of an outline beside a closed cut is not certified")
        holes = tuple(hole if (area > 0) != (areas[0] > 0) else tuple((index, not forward) for index, forward in reversed(hole))
                      for hole, area in zip(cell.holes, areas[1:]))
        if holes == cell.holes:
            return cell, boundary
        cell = replace(cell, holes=holes)
        return cell, self._cell_boundary(face_id, paths, cell)

    def _with_rings(self, model, arrangement, check):
        face_id = arrangement.face_id
        side = PLATE if type(arrangement.support) is Plane else SHELL
        mine = [ring for ring in self.rings if (ring.plate, ring.shell)[side] == face_id]
        self.bases[face_id] = arrangement
        paths, cells = list(arrangement.paths), []
        for cell in arrangement.cells:
            if side == SHELL:
                cells.append((cell, _shell_boundary(model, model.faces[face_id], arrangement.support)))
            else:
                cells.append(self._oriented(face_id, arrangement.paths, cell))
        for ring in mine:
            # A corner of a piece becomes a stored vertex, up to the tolerance of the face away, or a vertex merged with it.
            limit = ring.limit + 4 * arrangement.world_tolerance if side == PLATE else ring.limit
            if not all(_clear_of(boundary, ring, side, limit, check) for _cell, boundary in cells):
                raise RingRefused(CROSSED if side == PLATE else NEAR_SHELL_EDGE)
        # Rings of one face are clear of each other (step 1), so their order does not matter.
        senses = {}
        for ring in mine:
            holders = [(number, found) for number, (cell, boundary) in enumerate(cells)
                       if (found := _holds(boundary, ring, side, check)) is not None]
            if len(holders) != 1:
                raise RingRefused("the piece that holds a closed cut is not certified")
            number, (sense, inner) = holders[0]
            cell, boundary = cells[number]
            at = len(paths)
            for k, curve in enumerate(ring.pieces):
                self.numbers[face_id, at + k] = ring, k
                paths.append(ArrangementPath(curve, owners=(ring.plate, ring.shell)))
            along = tuple((at + k, True) for k in range(len(ring.pieces)))
            against = tuple((index, False) for index, _ in reversed(along))
            outward, inward = (along, against) if ring.sense[side] == sense else (against, along)
            if sense != senses.setdefault(face_id, sense):
                raise RingRefused("the pieces of a face with closed cuts do not run the same way round")
            stay = [k for k in range(len(cell.holes)) if k not in inner]
            cells[number] = replace(cell, holes=(*(cell.holes[k] for k in stay), inward)), _Holder(
                [boundary.loops[0], *(boundary.loops[1 + k] for k in stay), [ring.whole(side, inward is along)]])
            cells.append((ArrangementCell(outward, tuple(cell.holes[k] for k in inner)), _Holder(
                [[ring.whole(side, outward is along)], *(boundary.loops[1 + k] for k in inner)])))
        return replace(arrangement, paths=tuple(paths), cells=tuple(cell for cell, _ in cells), certified=False)


class _Holder:
    """The loops of a piece beside a ring. Every ring is proved clear of all of them before the first one is put in."""

    def __init__(self, loops):
        self.loops = loops


# ------------------------------------------------------------------------------------------------ apply


def _own_coordinates(model, face_id):
    """The parameterization of a plate for its pieces. One that is read from the four sides of the face itself (a
    ``CoonsSurface`` without boundaries) ends with the face: the pieces get the plane with the same coordinates, or it is refused."""
    face = model.faces[face_id]
    own = face.parameterization
    if not isinstance(own, CoonsSurface) or own.has_boundaries:
        return own
    if len(face.loop) == len(face.corners) == 4 and all(type(model.edges[use.edge].curve) is Straight for use in face.loop):
        first, along, far, up = (np.asarray(model.face_point(face_id, u, v)) for u, v in ((0., 0.), (1., 0.), (1., 1.), (0., 1.)))
        # In exact numbers; each of the four corners can be off by half a rounding of its own coordinates, and no more.
        if all(abs(Fraction(a) + Fraction(c) - Fraction(b) - Fraction(d)) <= 2 * Fraction(math.ulp(max(map(abs, (a, b, c, d)))))
               for a, b, c, d in zip(*(map(float, corner) for corner in (first, along, far, up)))):
            return Plane(tuple(first), tuple(along - first), tuple(up - first))
    raise _Definite(f"the plate face:{face_id} has the coordinates of its four sides, which its pieces do not have")


def _size(*points):
    return 1. + max(abs(float(x)) for point in points for x in point)


def _square_distance(point, first, last):
    """From a point to a straight edge, in exact numbers."""
    point, first, last = (tuple(map(Fraction, map(float, value))) for value in (point, first, last))
    along = [b - a for a, b in zip(first, last)]
    at = sum(d * (x - a) for d, x, a in zip(along, point, first)) / sum(d * d for d in along)
    at = min(Fraction(1), max(Fraction(0), at))
    return sum((a + at * d - x) ** 2 for a, d, x in zip(first, along, point))


def _source_point(model, item):
    """The point that a joint fastens, when it is one: a vertex, or a place on a beam."""
    if item.source_kind == "vertex":
        return model.vertex_position(item.source_id)
    if item.member_id is not None and item.member_range.start == item.member_range.end:
        at = item.member_range.start
        for use in (model.member_edge_uses[identifier] for identifier in model.members[item.member_id].edge_use_ids):
            if use.parent_range.start <= at <= use.parent_range.end:
                local = min(1., max(0., (at - use.parent_range.start) / use.parent_range.length))
                return model.sample_edge(use.edge_id, np.array((1. - local if use.orientation is Orientation.REVERSED else local,)))[0]
    return None


class _Application:
    """One application of a plan with rings to a copy of the model."""

    def __init__(self, cuts, plan):
        self.cuts, self.plan = cuts, plan
        self.edges, self.kept, self.before, self.made = {}, {}, {}, {}
        self.joints = {}                    # an attachment that a piece of a plate has: the one of before that it comes from
        self.arrangements = {item.face_id: item for item in plan.arrangements if item.face_id in cuts.faces}

    def prepare(self, model):
        """The edges of every ring, once, with vertices of their own; and how the edges of the NURBS faces are now."""
        for ring in self.cuts.rings:
            vertices = [model.add_point(*map(float, ring.curve.evaluate(t))) for t in ring.cuts[:-1]]
            for k, curve in enumerate(ring.pieces):
                self.edges[ring.key, k] = model.add_curve(vertices[k], vertices[(k + 1) % len(vertices)], curve)
        for shell in {ring.shell for ring in self.cuts.rings}:
            for path in self.arrangements[shell].paths:
                if path.source_edge is not None:
                    self.kept[path.source_edge] = shell
                    self.before[path.source_edge] = self._state(model, path.source_edge)

    @staticmethod
    def _state(model, edge_id):
        edge = model.edges[edge_id]
        return (edge.start, edge.end, edge.curve, *(tuple(map(float, model.vertex_position(v))) for v in (edge.start, edge.end)),
                tuple(sorted(model.faces_using_edge(edge_id))))

    def has(self, face_id):
        return face_id in self.arrangements

    def coordinates(self, face_id):
        """The coordinates that a piece of a plate with the plate's own plane takes over."""
        return self.cuts.charts.get(face_id)

    def is_shell(self, face_id):
        return any(ring.shell == face_id for ring in self.cuts.rings)

    def keeps(self, edge_id, face_id):
        """An edge of a NURBS face with a ring is passed on as it is: nothing divides it."""
        return self.is_shell(face_id)

    def edge(self, path, face_id, index):
        """The stored edge of a path that this route owns, else ``None``: the general code finds or makes it."""
        found = self.cuts.numbers.get((face_id, index))
        if found is not None:
            ring, k = found
            return OrientedEdge(self.edges[ring.key, k], True)
        if path.source_edge is not None and self.kept.get(path.source_edge) == face_id:
            return OrientedEdge(path.source_edge, True)
        return None

    def base(self, arrangement):
        """The arrangement as the general planner made it: main's check of its stored cells is made without the rings."""
        return self.cuts.bases.get(arrangement.face_id, arrangement)

    def record(self, model, face_id, loops, children, check):
        """The pieces of a face are stored. The points of its sheet that were on it go to the piece that holds them."""
        self.made[face_id] = tuple(loops), tuple(children)
        for identifier, point in self.cuts.sheets.get(face_id, ()):
            if point is None:
                raise GeometryError(f"an attachment to the sheet of face:{face_id} is not carried by a closed cut")
            item = model.attachments[identifier]
            child = self.locate(model, face_id, children, item, point, check)[0]
            model._put_structural("attachment", replace(item, **self.station(model, child, item, point)))
            self.carried(identifier, (identifier,))

    def carried(self, identifier, identifiers):
        """The joint is now these, one for each piece that holds its point."""
        self.joints.update(dict.fromkeys(identifiers, identifier))

    def locate(self, model, face_id, children, item, point, check):
        """The pieces of a cut plate that hold a stored point: decided in exact numbers, with nothing moved and no tolerance.

        The straight edges of the pieces join without gaps, and the rings are proved clear of the point. So the point is
        exactly on an edge, and every piece with that edge has it; or it lies in one piece by the winding numbers; or it is
        outside the plate, where rounding put a point of its outline: then the nearest pieces have it."""
        if type(model.faces[children[0]].surface) is not Plane:
            raise GeometryError("a point on a curved face with a closed cut is not carried")
        point = self.cuts.places.get(item.id, tuple(map(float, point)))
        frame = self.cuts._frames[face_id]                  # the rings are in the frame of the whole plate; a piece can have another
        at = frame.uv(point)
        rings = [ring for ring in self.cuts.rings if ring.plate == face_id]
        limit = min(ring.limit for ring in rings)
        found, outline = [], {}
        for child in children:
            check()
            holds, on_edge, face = True, False, model.faces[child]
            for number, loop in enumerate((face.loop, *face.holes)):
                ring = next((ring for ring in rings if loop[0].edge in (self.edges[ring.key, k] for k in range(len(ring.pieces)))), None)
                if ring is not None:
                    turns = _turns([ring.items[PLATE]], (at, at), check)
                    if turns is None or not _clear([_Piece(_segment_box(point, point), 0., 1.)], ring.world, ring.limit, check):
                        raise GeometryError(f"the piece of face:{face_id} that holds an attachment is not certified")
                else:
                    ends = [[model.vertex_position(v) for v in (model.oriented_start_vertex(use), model.oriented_end_vertex(use))]
                            for use in loop]
                    outline.setdefault(child, []).extend(ends)
                    lines = [tuple(map(frame.uv, pair)) for pair in ends]
                    if not all(_segment_misses(*line, (at, at)) for line in lines):
                        on_edge = True
                        continue
                    turns = _winding([first for first, _last in lines], at)
                holds = holds and bool(turns) is (number == 0)
            if holds or on_edge:
                found.append(child)
        if not found and outline:
            away = {child: min(_square_distance(point, *pair) for pair in ends) for child, ends in outline.items()}
            if min(away.values()) <= Fraction(limit) ** 2:
                found = [child for child in away if away[child] == min(away.values())]
        if not found:
            raise GeometryError(f"the piece of face:{face_id} that holds an attachment is not certified")
        return found

    def station(self, model, child, item, point):
        """What changes in an attachment that a piece takes over: the coordinates of the same point on the piece. Those of
        before stay when the piece has them. Where rounding moves the point, the residual is measured anew, from the source
        to the new place; more than the tolerance of the joint: nothing is applied. A joint that states none (0) gets its residual as its tolerance."""
        point = self.cuts.places.get(item.id, point)

        def moved(uv):
            return float(np.linalg.norm(np.subtract(model.face_point(child, *uv), point)))
        uv = tuple(value.start for value in item.target_parameters)
        by, face = moved(uv), model.faces[child]
        if by:
            try:
                uv = min(uv, tuple(map(float, model.face_local_uv(child, point))), key=moved)
            except GeometryError:                                                                   # coordinates without an inverse
                pass
            by = moved(uv)
        changes = dict(target_parameters=tuple(ParameterRange(value, value) for value in uv))
        if item.target_kind is AttachmentTargetKind.SHEET or tuple(item.metadata.get("face_sequence", ())) == (item.target_id,):
            changes["metadata"] = {**item.metadata, "face_sequence": [child]}
        if by:
            chart = face.surface if face.parameterization is None else face.parameterization
            size = _size(point) + (_size(chart.origin, chart.u_vector, chart.v_vector) if type(chart) is Plane else 0.)
            slack = 4 * _EPS * size                                 # for the rounding of the measuring itself
            residual = item.max_residual + by + slack
            source = self.cuts.sources[item.id][0]                  # a merge of vertices since is measured at the end
            if source is not None:
                residual = max(item.max_residual, float(np.linalg.norm(np.subtract(model.face_point(child, *uv), source))) + slack)
            if by > 32 * _EPS * size or item.tolerance_used and residual > item.tolerance_used:
                raise GeometryError(f"an attachment does not keep its place on the piece face:{child} of a closed cut")
            changes.update(max_residual=residual, tolerance_used=item.tolerance_used or residual)
        return changes

    def verify(self, model, check):
        """Rows 5 and 8 to 10 on the finished copy. Anything else than what was planned: nothing is applied."""
        from .joint_edges import query_joint_edge
        for face_id, arrangement in self.arrangements.items():                                                  # row 10
            loops, children = self.made.get(face_id, ((), ()))
            if len(children) != len(arrangement.cells) or len(loops) != len(children) or {
                    item.id for item in model.resolve_ref(EntityRef("face", face_id))} != set(children):
                raise GeometryError(f"face:{face_id} did not become the pieces of the plan")
            for planned, child in zip(loops, children):
                check()
                face = model.faces[child]
                stored = (face.loop, *face.holes)
                if Counter(self._names(model, loop) for loop in (planned[0], *planned[1])) != Counter(self._names(model, loop) for loop in stored):
                    raise GeometryError(f"a piece of face:{face_id} does not have the edges of the plan")
                for number, loop in enumerate(stored):
                    turns = self._ring_turns(loop, SHELL if type(face.surface) is not Plane else PLATE)
                    if turns is not None and turns != self.cuts.senses[face_id] * (-1 if number else 1):
                        raise GeometryError(f"a closed cut runs the wrong way round a piece of face:{face_id}")
        for edge_id, state in self.before.items():                                                              # row 8
            check()
            shell = self.kept[edge_id]
            after = self._state(model, edge_id) if edge_id in model.edges else None
            pieces = set(self.made[shell][1])
            if (after is None or after[:-1] != state[:-1] or {face for face in after[-1] if face not in pieces}
                    != {face for face in state[-1] if face != shell} or len(pieces.intersection(after[-1])) != 1):
                raise GeometryError(KEPT_EDGE)
        for ring in self.cuts.rings:                                                                            # row 9
            pieces = {side: set(self.made[face][1]) for side, face in ((PLATE, ring.plate), (SHELL, ring.shell))}
            for k, curve in enumerate(ring.pieces):
                check()
                edge_id = self.edges[ring.key, k]
                edge = model.edges.get(edge_id)
                if edge is None or edge.curve != curve:
                    raise GeometryError("an edge of a closed cut is not the one of the plan")
                beside = [other for other in model.edges_using_vertex(edge.start)
                          if {model.edges[other].start, model.edges[other].end} == {edge.start, edge.end}]
                uses = [(side, use.forward) for side, children in pieces.items() for child in children
                        for loop in (model.faces[child].loop, *model.faces[child].holes) for use in loop if use.edge == edge_id]
                if beside != [edge_id] or sorted(uses) != [(PLATE, False), (PLATE, True), (SHELL, False), (SHELL, True)] or len(
                        model.faces_using_edge(edge_id)) != 4:
                    raise GeometryError("a closed cut did not become common edges of its four pieces")
                if not query_joint_edge(model, edge_id).declared:
                    raise GeometryError("an edge of a closed cut is not a declared joint")
            self._require_clear(model, ring, pieces[PLATE], check)
        self._measure_joints(model, check)

    def _measure_joints(self, model, check):
        """The joints on the plates, after every merge of vertices: a merge can move what a joint fastens. Then its residual is
        the distance as it is now, and more than its tolerance (for a joint that states none: than rounding) is refused."""
        plates = {child: ring.plate for ring in self.cuts.rings for child in self.made[ring.plate][1]}
        for identifier, root in sorted(self.joints.items()):
            item = model.attachments.get(identifier)
            if item is None:
                raise GeometryError(f"attachment:{identifier} on a plate with a closed cut is lost")
            face_id = item.target_id if item.target_kind is AttachmentTargetKind.FACE else item.metadata["face_sequence"][0]
            if face_id not in plates:
                raise GeometryError(f"attachment:{identifier} is not on a piece of a plate with a closed cut")
            check()
            # A merge can also have moved an edge of the piece, over the point. No further than the tolerance of the faces, else refused.
            self.locate(model, plates[face_id], [face_id], item, self.cuts.places[root], check)
            (before, stated), now = self.cuts.sources[root], _source_point(model, item)
            if before is None or now is not None and tuple(map(float, now)) == tuple(map(float, before)):
                continue
            if now is None:
                raise GeometryError(f"an attachment on the piece face:{face_id} of a closed cut has lost its source")
            station = model.face_point(face_id, *(value.start for value in item.target_parameters))
            residual = float(np.linalg.norm(np.subtract(station, now))) + 4 * _EPS * _size(before)
            if residual > (stated or 32 * _EPS * _size(before)):
                raise GeometryError(f"an attachment on the piece face:{face_id} of a closed cut is moved off it by another contact of the call")
            model._put_structural("attachment", replace(item, max_residual=residual, tolerance_used=stated or residual))

    def _ring_turns(self, loop, side):
        """Which way round a loop runs that is a whole ring; ``None`` for another loop."""
        for ring in self.cuts.rings:
            edges = [self.edges[ring.key, k] for k in range(len(ring.pieces))]
            if loop[0].edge in edges:
                if sorted(use.edge for use in loop) != sorted(edges) or len({use.forward for use in loop}) != 1:
                    raise GeometryError("a loop has only a part of a closed cut")
                return ring.sense[side] * (1 if loop[0].forward else -1)
        return None

    @staticmethod
    def _names(model, loop):
        """The edges of a loop, whatever edge has taken the place of one of them since."""
        return frozenset(item.id for use in loop for item in (
            (EntityRef("edge", use.edge),) if use.edge in model.edges else model.resolve_ref(EntityRef("edge", use.edge))))

    def _require_clear(self, model, ring, children, check):
        """Row 5 again, for the edges of the plate as they are stored after every merge of vertices."""
        own = {self.edges[item.key, k] for item in self.cuts.rings for k in range(len(item.pieces))}
        loops = [[tuple(tuple(map(float, model.vertex_position(v))) for v in (
            model.oriented_start_vertex(use), model.oriented_end_vertex(use))) for use in loop]
            for child in sorted(children) for loop in (model.faces[child].loop, *model.faces[child].holes)
            if not own.intersection(use.edge for use in loop)]
        if loops and not _clear_of(_plate_boundary(self.cuts._frames[ring.plate], loops), ring, PLATE, ring.limit, check):
            raise GeometryError(CROSSED)


# ------------------------------------------------------------------------------------------------ the second try


def plan_after_refusal(model, handles, policy, note, refusal, plan_rest):
    """The plan with closed cuts, or ``None`` where ``refusal`` stands as it is.

    ``plan_rest(cuts)`` is the general planner, which passes over the pairs of ``cuts``. An exception is the answer of the
    call: a reason of this route with the one of ``refusal``, or what ended the call during this route."""
    from .plane_nurbs import CURRENT_WORK
    from .predicates import DEFAULT_INTERSECTION_QUALIFICATION_POLICY as LIMITS
    from .section_audit import Work
    from .translational_imprint import _checksum
    if not _may_start(model, policy, note):
        return None
    source = _checksum(model)
    if note.source is not None and note.source != source:
        return None
    faces, _members = _operand_faces(model, handles)
    pairs = sum(type(model.faces[face].surface) is Plane for face in faces) * sum(
        isinstance(model.faces[face].surface, NurbsSurface) for face in faces)
    work = Work(LIMITS.max_boxes_per_pair * pairs, LIMITS.max_subdivision_depth)
    work.max_newton_iterations = LIMITS.max_newton_iterations
    if note.work is not None:
        work.boxes, work.subdivisions = note.work.boxes, note.work.subdivisions
    note.work = work
    with checking_faces_once(model, [model.handle("face", face) for face in faces], policy):
        question = Question(model, policy, note)
        token = CURRENT_WORK.set(work)
        try:
            cuts = find_rings(model, handles, question)
        except GeometryError as reason:
            if not note.open:
                raise
            if note.spent():
                raise GeometryError(f"{reason}; without closed cuts: {refusal}") from reason
            if type(reason) is not _Definite:
                return None
            raise GeometryError(f"{refusal} ({reason})") from refusal
        finally:
            CURRENT_WORK.reset(token)
        if cuts is None:
            return None
        cuts.source, cuts.work = source, work
        try:
            plan = plan_rest(cuts)
            cuts.asked(model, note)
            if not note.same_policy():
                raise GeometryError("the policy changed during intersection planning")
            return _issue(model, plan, cuts)
        except GeometryError as reason:
            if not note.open:
                raise
            raise GeometryError(f"{reason}; without closed cuts: {refusal}") from reason


def _may_start(model, policy, note):
    from .cancellation import is_cancellation_signal
    if not note.open or not note.same_policy() or note.spent() or model.revision != note.revision or (
            model._transaction_journal is not None):
        return False
    return not (is_cancellation_signal(policy.cancellation_check) and policy.cancellation_check.cancelled)
