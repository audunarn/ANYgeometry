"""NURBS faces trimmed by surface intersection curves together with straight chart segments.

A face with such trims (``is_curve_trimmed_face``) is checked in the chart [0, 1] x [0, 1] of its surface. Every
decision is made on rational numbers, from certified boxes; what is not decided is refused.

- A *segment* is an exact straight chart edge on the face's surface. A *curve* is a ``NurbsSurfaceIntersectionCurve``
  seen from that surface.
- A *piece* is a part [a, b] of a curve inside one of its proven segments. ``rect`` holds all its chart points C(t) and
  ``rate`` all its derivatives C'(t). Each half of a piece is enclosed anew.
- ``tau`` is the chart tolerance of plane-section faces: the length tolerance divided by sqrt(2) sigma_max.

**The main fact (M).** For s < t in one piece, C(t) - C(s) = (t - s) d with d in ``rate``, because that box is convex. So if
m.d > 0 at its corners, m.C rises along the piece, by at least (t - s) times the smallest m.d. The same holds over a run of
consecutive pieces with one common m. Directions m are guesses made with float64 numbers; every use is checked exactly.

**The closed path.** Two edges need not end in exactly the same chart point: the end of a curve is an algebraic number, the
end of a segment is a stored one. The loop therefore means its edges and a straight *connector* over each gap. The gap is at
most ``tau``. A connector lies within ``tau`` of its joint, so it cannot meet an edge that does not end there.

Accepted is a face for which all of this is shown:

1. consecutive edges join in the chart (between two segments exactly), no vertex is used twice, a loop has at least three edges;
2. the stored vertices are where the edges end, with the tolerance of ``add_curve`` but compared exactly;
3. a curve does not meet itself (``_require_simple``);
4. a joint is more than 4 ``tau`` from every edge that does not end there (``_has_room``);
5. two edges without a common vertex are more than ``tau`` apart, and two edges with one meet only within ``tau`` of it
   (``_curve_and_segment``, ``_two_curves``, ``_two_segments``);
6. the sign of each loop's area is certain (``_loop_direction``);
7. holes turn the other way than the outer loop, lie inside it, and not inside each other (``_winding``).

Few functions of the kernel read such a face correctly: this check, containment, the face's box, and what concerns only its
edges, vertices and owners. All others refuse it with ``require_not_curve_trimmed``, or report it as undecided;
``tests/test_nurbs_curve_face_callers.py`` holds the list and fails for a public function that is in neither group.
"""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np

from .errors import GeometryError
from .intersection_chart import IntersectionChartContactUndecided
from .nurbs import _IDENTITY, CurveOnSurface, NurbsSurface
from .nurbs_intersection_curve import NurbsSurfaceIntersectionCurve, _operation_check, intersection_curve_operation
from .nurbs_section_faces import (_chart_tolerance, _corners, _is_segment_pcurve, _pair, _rect_gap2, _rect_point_gap2,
                                  _rect_spread2, _segment_distance2, _segments_meet)
from .nurbs_surface_intersection._intervals import exact_parameter, float_down, float_up, sqrt_up

MAX_FACE_PIECES = 512           # all pieces of one face
MAX_PAIR_PIECES = 96            # new pieces for one question: a pair of edges, a joint and an edge, one area
MAX_JOINT_HALVINGS = 24
_FILTER = 1.0 + 2.0**-50        # a float64 difference above tau times this is above tau exactly


class CurveTrimmedFaceUnavailable(GeometryError):
    """The question is not available yet for a face trimmed by surface intersection curves."""


class _Refused(GeometryError):
    """Something about the trims of a face is not shown."""


class _WorkLimit(_Refused):
    pass


# ------------------------------------------------------------------ which faces are meant


def _is_chart_segment(curve, surface) -> bool:
    return (isinstance(curve, CurveOnSurface) and _is_segment_pcurve(curve) and curve.transform == _IDENTITY
            and curve.support == surface)


def _is_closed_scalar_loop(curves) -> bool:
    if not curves or not all(isinstance(curve, NurbsSurfaceIntersectionCurve) for curve in curves):
        return False
    owner = curves[0].owner
    segments = owner.segments
    return (bool(owner.closed) and isinstance(segments, tuple) and bool(segments)
            and all(isinstance(segment, tuple) and segment[:1] == ('scalar',) for segment in segments)
            and all(curve.owner == owner for curve in curves[1:]))


def _segment_ends(pcurve):
    knots = pcurve.knots
    if pcurve.domain == (knots[0], knots[-1]):
        return pcurve.controls                                       # the same numbers, without the arithmetic
    return pcurve.exact_point(0), pcurve.exact_point(1)


def _is_full_square(loop, curves, surface) -> bool:
    """Whether the loop is the boundary of the whole chart square, run through once in any number of straight edges."""
    if not all(_is_chart_segment(curve, surface) for curve in curves):
        return False
    ends = []
    for use, curve in zip(loop, curves):
        pair = _segment_ends(curve.pcurve)
        ends.append(pair if use.forward else pair[::-1])
    if any(tuple(a[1]) != tuple(b[0]) for a, b in zip(ends, ends[1:]+ends[:1])):
        return False
    signs = set()
    for (u0, v0), (u1, v1) in ends:
        # both ends lie on one side of the square: is the square on the left?
        if v0 == v1 and v0 in (0, 1):
            left = (u1 > u0) == (v0 == 0) if u0 != u1 else None
        elif u0 == u1 and u0 in (0, 1):
            left = (v1 > v0) == (u0 == 1) if v0 != v1 else None
        else:
            return False
        signs.add(left)
    # always the same way along the sides: so many rounds as there are edges that start in one corner
    return len(signs) == 1 and None not in signs and sum(tuple(start) == (0, 0) for start, _end in ends) == 1


def is_curve_trimmed_face(model, face) -> bool:
    """Whether ``face`` is a NURBS face with surface intersection curves that this module checks.

    Two forms are not: one closed curve of the scalar route alone, and the full chart square with one such curve as its
    only hole. They keep the check and the answers they had. The structure decides, not whether the face is valid: also a loop
    of parts of such a curve that leaves out a piece of it keeps its refusal.
    """
    if not isinstance(face.surface, NurbsSurface):
        return False
    loops = (face.loop, *face.holes)
    curves = [[model.edges[use.edge].curve for use in loop] for loop in loops]
    if not any(isinstance(curve, NurbsSurfaceIntersectionCurve) for loop in curves for curve in loop):
        return False
    if len(loops) == 1:
        return not _is_closed_scalar_loop(curves[0])
    if len(loops) == 2 and _is_closed_scalar_loop(curves[1]):
        return not _is_full_square(loops[0], curves[0], face.surface)
    return True


def require_not_curve_trimmed(model, face, what: str) -> None:
    """The one refusal of everything that is not known to read the trims of such a face correctly."""
    if is_curve_trimmed_face(model, face):
        raise CurveTrimmedFaceUnavailable(
            f'face {face.id}: {what} is not available yet for a face trimmed by surface intersection curves')


def box_is_clear(bounds, matrix, low, high, reach: float) -> bool:
    """Whether certified bounds, widened by ``reach`` and seen through an affine 4 x 4 ``matrix``, are clear of ``low``..``high``.

    The margin is a millionth of the largest coordinate or size that goes in, before and after the matrix, far above all
    rounding here and in the caller's frames. An entry of ``low`` or ``high`` may be infinite. False means undecided, also when the
    matrix or a number is not usable.
    """
    matrix = np.asarray(np.eye(4) if matrix is None else matrix, dtype=float)
    if not np.array_equal(matrix[3], (0., 0., 0., 1.)):
        return False
    turn, shift = matrix[:3, :3], matrix[:3, 3]
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    with np.errstate(over='ignore', invalid='ignore'):
        lower, upper = np.asarray(bounds[:3], dtype=float)-reach, np.asarray(bounds[3:], dtype=float)+reach
        middle, half = turn@((lower+upper)/2)+shift, abs(turn)@((upper-lower)/2)
        furthest = np.maximum(abs(lower), abs(upper))
        asked = np.concatenate((low, high, high-low))
        sizes = np.concatenate((furthest, upper-lower, abs(turn)@furthest, abs(middle)+half, 2*half, abs(shift),
                                abs(asked[np.isfinite(asked)])))
        margin = 1e-6*np.max(sizes)
        return bool(np.any(middle-half > high+margin) or np.any(middle+half < low-margin))


# ------------------------------------------------------------------ exact arithmetic in the chart


def _outward(low, high):
    pair = float_down(Fraction(low)), float_up(Fraction(high))
    if not all(map(math.isfinite, pair)):
        raise _Refused('a chart bound leaves the float64 range')
    return pair


def _dot(m, p):
    return m[0]*p[0]+m[1]*p[1]


def _least(m, box):
    """The smallest m.p over a box."""
    return m[0]*box[0][m[0] < 0]+m[1]*box[1][m[1] < 0]


def _most(m, box):
    return m[0]*box[0][m[0] >= 0]+m[1]*box[1][m[1] >= 0]


def _negative(box):
    return tuple((-high, -low) for low, high in box)


def _point_box(p):
    return (p[0], p[0]), (p[1], p[1])


def _common_part(first, second):
    """The part common to two boxes that both hold one true point."""
    box = tuple((max(a[0], b[0]), min(a[1], b[1])) for a, b in zip(first, second))
    if any(low > high for low, high in box):
        raise _Refused('two chart boxes of one point do not meet')
    return box


def _hull(first, second):
    return tuple((min(a[0], b[0]), max(a[1], b[1])) for a, b in zip(first, second))


def _center(box):
    return (box[0][0]+box[0][1])/2, (box[1][0]+box[1][1])/2


def _size2(box):
    return sum((high-low)**2 for low, high in box)


def _reach_up(box):
    """At least the largest length of a vector in the box."""
    return sqrt_up(sum(max(abs(low), abs(high))**2 for low, high in box))


def _rect_segment_clear(rect, p, q, distance2) -> bool:
    """Whether a rectangle and the segment p-q are certainly more than the distance apart (exact, both ways)."""
    if any(rect[0][0] <= x[0] <= rect[0][1] and rect[1][0] <= x[1] <= rect[1][1] for x in (p, q)):
        return False
    a, b, c, d = _corners(rect)
    sides = (a, b), (b, d), (d, c), (c, a)
    if any(_segments_meet(p, q, *side) for side in sides):
        return False
    return (min(_segment_distance2(x, p, q) for x in (a, b, c, d)) > distance2
            and min(_segment_distance2(x, *side) for x in (p, q) for side in sides) > distance2)


class _Work:
    """The pieces made for one face."""

    def __init__(self):
        self.made = 0
        self.allowed = MAX_FACE_PIECES

    def question(self, whole_face=False):
        """A new question may make so many more pieces. The operation can be cancelled here."""
        _operation_check()
        self.allowed = MAX_FACE_PIECES if whole_face else min(MAX_FACE_PIECES, self.made+MAX_PAIR_PIECES)

    def spend(self):
        if self.made >= self.allowed:
            raise _WorkLimit('not decided within the work limit')
        self.made += 1


class _Piece:
    __slots__ = ('start', 'end', 'box', 'rect', 'rate')

    def __init__(self, start, end, box, rate):
        self.start, self.end, self.box = start, end, box
        self.rect = tuple(tuple(map(Fraction, row)) for row in box)
        self.rate = tuple(tuple(map(Fraction, row)) for row in rate)


class _Segment:
    is_curve = False

    def __init__(self, curve):
        self.p, self.q = (tuple(map(Fraction, curve.pcurve.exact_point(end))) for end in (0, 1))
        self.ends = _point_box(self.p), _point_box(self.q)
        self.along = self.q[0]-self.p[0], self.q[1]-self.p[1]
        self.normal = -self.along[1], self.along[0]
        self.length2 = _dot(self.along, self.along)
        if self.length2 == 0:
            raise _Refused('a chart segment has no length')
        self.length_up = sqrt_up(self.length2)
        self.box = tuple(_outward(min(a, b), max(a, b)) for a, b in zip(self.p, self.q))


class _Curve:
    """The chart image of one edge as a list of pieces between its stations."""
    is_curve = True

    def __init__(self, curve, surface, work):
        self.view = curve.for_support(surface)
        self.shape = self.view._shape()
        self.work = work
        self.known = {}
        stations = self.shape.breakpoints
        if work.made+len(stations)-1 > MAX_FACE_PIECES:
            raise _WorkLimit('not decided within the work limit')
        self.pieces = [self.piece(a, b) for a, b in zip(stations, stations[1:])]
        self.ends = tuple(tuple(tuple(map(Fraction, row)) for row in self._part(end, end)[0])
                          for end in (Fraction(0), Fraction(1)))

    def _part(self, start, end):
        charts, rates = self.shape._chart_part(start, end)
        support = self.view.chart_support
        return (tuple(_outward(*row) for row in charts[support]),
                tuple(_outward(row.lo, row.hi) for row in rates[support]))

    def piece(self, start, end):
        key = start, end
        made = self.known.get(key)
        if made is None:
            self.work.spend()
            made = self.known[key] = _Piece(start, end, *self._part(start, end))
        return made

    def halves(self, piece):
        middle = (piece.start+piece.end)/2
        return self.piece(piece.start, middle), self.piece(middle, piece.end)

    def end_piece(self, end):
        return self.pieces[-1 if end else 0]


def _boxes_clear(first, second, tau_up) -> bool:
    """Float64 filter: the boxes are certainly more than tau apart along an axis."""
    (a0, a1), (b0, b1) = first
    (c0, c1), (d0, d1) = second
    return c0-a1 > tau_up or a0-c1 > tau_up or d0-b1 > tau_up or b0-d1 > tau_up


class _Tolerance:
    def __init__(self, tau):
        if not (math.isfinite(tau) and tau > 0):
            raise _Refused('the chart tolerance of the surface is not known')
        self.tau = tau
        self.tau2 = tau*tau
        self.up = float_up(tau)*_FILTER
        self.speck2 = self.tau2/256         # a rectangle of size tau/16

    def pieces_apart(self, first, second) -> bool:
        return _boxes_clear(first.box, second.box, self.up) or _rect_gap2(first.rect, second.rect) > self.tau2


# ------------------------------------------------------------------ directions


def _unit(p):
    """A float64 direction, as fractions; (0, 0) when there is none."""
    x, y = float(p[0]), float(p[1])
    size = math.hypot(x, y)
    if not (math.isfinite(size) and size > 0):
        return Fraction(0), Fraction(0)
    return Fraction(x/size), Fraction(y/size)


def _common_direction(rates) -> bool:
    """Whether a direction m with m.d > 0 for all vectors in all these boxes is found. The mean direction is tried."""
    units = [_unit(corner) for rate in rates for corner in _corners(rate)]
    m = _unit((sum(float(x) for x, y in units), sum(float(y) for x, y in units)))
    return m != (0, 0) and all(_least(m, rate) > 0 for rate in rates)


def _separating_directions(away, others):
    """Directions m with m.d > 0 on the box ``away`` and m.d <= 0 for the vectors ``others``: checked exactly.

    The best ones are perpendicular to an extreme vector of either side, or in between.
    """
    near = _corners(away)
    normals = [[(-y, x) for x, y in side]+[(y, -x) for x, y in side] for side in (near, others)]
    units = [[_unit(m) for m in side] for side in normals]
    middle = _unit((sum(float(_unit(p)[0]) for p in near), sum(float(_unit(p)[1]) for p in near)))
    proposals = [middle, *normals[1], *normals[0],
                 *((a[0]+b[0], a[1]+b[1]) for a in units[0] for b in units[1])]
    return [m for m in dict.fromkeys(proposals)
            if _least(m, away) > 0 and all(_dot(m, p) <= 0 for p in others)]


def _joint_is_settled(own_end, other_end, m, away, tau) -> bool:
    """Whether a curve that leaves a joint with the rates ``away`` meets the other edge only within tau of the joint.

    The other edge and the connector stay where m.x <= m.C(end) + |m| gap, and the curve rises by at least the smallest m.d
    per unit of its parameter. So a contact comes at the latest at |m| gap / rate, and the way there is at most that times
    the largest derivative.
    """
    gap = sqrt_up(_rect_spread2(own_end, other_end))
    return gap+sqrt_up(_dot(m, m))*gap/_least(m, away)*_reach_up(away) <= tau


def _away(piece, end):
    """The rates of an end piece, turned to point away from that end."""
    return _negative(piece.rate) if end else piece.rate


# ------------------------------------------------------------------ the proof, edge by edge


def _require_simple(curve, tolerance):
    """The chart image of a curve does not meet itself. It can, although the curve in space does not.

    By (M) a run of pieces with a common direction does not meet itself. All other pairs must be more than tau apart. A
    curve that ends where it starts is refused by this as well.
    """
    curve.work.question(whole_face=True)
    pieces = curve.pieces
    while True:                                     # each piece, and each two neighbours, with a common direction
        wide = {i for i, piece in enumerate(pieces) if not _common_direction((piece.rate,))}
        if not wide:
            wide = {j for i in range(len(pieces)-1)
                    if not _common_direction((pieces[i].rate, pieces[i+1].rate)) for j in (i, i+1)}
        if not wide:
            break
        pieces = [part for i, piece in enumerate(pieces) for part in (curve.halves(piece) if i in wide else (piece,))]
    curve.pieces = pieces
    if _common_direction([piece.rate for piece in pieces]):
        return
    last = 0
    for i, piece in enumerate(pieces):
        last = max(last, i)
        while last+1 < len(pieces) and _common_direction([p.rate for p in pieces[i:last+2]]):
            last += 1
        for other in pieces[last+1:]:
            _require_apart(curve, curve, [(piece, other)], (), tolerance)


def _require_apart(first, second, todo, settled, tolerance):
    """The pairs of pieces are more than tau apart, except those that lie in the settled end pieces of one joint."""
    while todo:
        a, b = todo.pop()
        if any(x.start <= a.start and a.end <= x.end and y.start <= b.start and b.end <= y.end for x, y in settled):
            continue
        if tolerance.pieces_apart(a, b):
            continue
        size_a, size_b = _size2(a.rect), _size2(b.rect)
        if max(size_a, size_b) < tolerance.speck2:
            raise _Refused('contact at tolerance scale')
        if size_a >= size_b:
            todo.extend((half, b) for half in first.halves(a))
        else:
            todo.extend((a, half) for half in second.halves(b))


def _two_curves(first, second, joints, tolerance):
    """``joints``: pairs (end of the first, end of the second), 0 or 1 each, where the two curves share a vertex."""
    settled = []
    for end_a, end_b in joints:
        a, b = first.end_piece(end_a), second.end_piece(end_b)
        for left in range(MAX_JOINT_HALVINGS, -1, -1):
            away_a, away_b = _away(a, end_a), _away(b, end_b)
            if any(_least(tuple(-x for x in m), away_b) > 0
                   and _joint_is_settled(first.ends[end_a], second.ends[end_b], m, away_a, tolerance.tau)
                   and _joint_is_settled(second.ends[end_b], first.ends[end_a], tuple(-x for x in m), away_b, tolerance.tau)
                   for m in _separating_directions(away_a, _corners(away_b))):
                break
            if not left:
                raise _Refused('the direction at a joint is not separated')
            a, b = first.halves(a)[-1 if end_a else 0], second.halves(b)[-1 if end_b else 0]
        settled.append((a, b))
    _require_apart(first, second, [(a, b) for a in first.pieces for b in second.pieces], settled, tolerance)


def _curve_and_segment(curve, segment, joints, tolerance):
    """``joints``: pairs (end of the curve, end of the segment), 0 or 1 each, where the two share a vertex."""
    low, high = Fraction(0), Fraction(1)            # what is left of the curve after its settled end pieces
    for end, segment_end in joints:
        piece = curve.end_piece(end)
        along = segment.along if segment_end == 0 else tuple(-x for x in segment.along)
        for left in range(MAX_JOINT_HALVINGS, -1, -1):
            away = _away(piece, end)
            if any(_joint_is_settled(curve.ends[end], segment.ends[segment_end], m, away, tolerance.tau)
                   for m in _separating_directions(away, [along])):
                break
            if not left:
                raise _Refused('the direction at a joint is not separated')
            piece = curve.halves(piece)[-1 if end else 0]
        if end:
            high = min(high, piece.start)
        else:
            low = max(low, piece.end)
    normal, along = segment.normal, segment.along
    line, start = _dot(normal, segment.p), _dot(along, segment.p)
    margin = tolerance.tau*segment.length_up

    def side(box):
        """The side of the segment's line on which the box certainly lies, more than tau away."""
        return (_least(normal, box) > line+margin)-(_most(normal, box) < line-margin)

    stations = {Fraction(0): curve.ends[0], Fraction(1): curve.ends[1]}
    for a, b in zip(curve.pieces, curve.pieces[1:]):
        stations[a.end] = _common_part(a.rect, b.rect)
    todo = list(curve.pieces)
    while todo:
        piece = todo.pop()
        if piece.end <= low or piece.start >= high or _boxes_clear(piece.box, segment.box, tolerance.up):
            continue
        rect = piece.rect
        if side(rect) or _rect_segment_clear(rect, segment.p, segment.q, tolerance.tau2):
            continue
        at_start, at_end = side(stations[piece.start]), side(stations[piece.end])
        if at_start and at_start == at_end and (_least(normal, piece.rate) > 0 or _most(normal, piece.rate) < 0):
            continue                                # by (M) all of it is on that side
        if at_start*at_end < 0 and _least(along, rect) > start and _most(along, rect) < start+segment.length2:
            raise _Refused('they cross')
        if _size2(rect) < tolerance.speck2:
            raise _Refused('contact at tolerance scale')
        a, b = curve.halves(piece)
        stations[a.end] = _common_part(a.rect, b.rect)
        todo.extend((b, a))


def _two_segments(first, second, joints, tolerance):
    """Segments that do not meet are nearest to each other at an end of one; ``_has_room`` has kept that more than tau away."""
    a, b = first.item, second.item
    if not joints and _boxes_clear(a.box, b.box, tolerance.up):
        return
    if not _pair(None, first.edge, second.edge, None, None, joints, tolerance.tau, bool(joints)):
        raise _Refused('they meet')


def _has_room(box, item, tolerance):
    """The joint in ``box`` is more than 4 tau from an edge that does not end there."""
    distance2, up, outer = 16*tolerance.tau2, 4*tolerance.up, tuple(_outward(*row) for row in box)
    if not item.is_curve:
        return _boxes_clear(item.box, outer, up) or _rect_segment_clear(box, item.p, item.q, distance2)
    todo = list(item.pieces)
    while todo:
        piece = todo.pop()
        if _boxes_clear(piece.box, outer, up) or _rect_gap2(piece.rect, box) > distance2:
            continue
        if _size2(piece.rect) < tolerance.tau2:
            return False
        todo.extend(item.halves(piece))
    return True


# ------------------------------------------------------------------ loops


class _Use:
    """One oriented edge of a loop."""

    def __init__(self, loop, edge, forward, item):
        self.loop, self.edge, self.forward, self.item = loop, edge, forward, item

    def oriented(self, values):
        return values if self.forward else values[::-1]


def _sliver(piece):
    """At least the area between a piece and its chord, whatever its sign: h^2/4 (|Dx| w(Dy) + |Dy| w(Dx)).

    That area is 1/2 the integral over t in [0, h] of t (M x C'), where M is the mean of C' over [0, t]. Both lie in the
    box, and M x C' = M x (C' - M).
    """
    (x0, x1), (y0, y1) = piece.rate
    return (piece.end-piece.start)**2/4*(max(abs(x0), abs(x1))*(y1-y0)+max(abs(y0), abs(y1))*(x1-x0))


def _path_area(uses, pieces):
    """Bounds of the signed area of the closed path: the polygon through its joints and stations, and the slivers."""
    corners, sliver = [], Fraction(0)
    for i, use in enumerate(uses):
        item, stations = use.item, list(use.item.ends)
        if item.is_curve:
            stations[1:1] = [_common_part(a.rect, b.rect) for a, b in zip(pieces[i], pieces[i][1:])]
            sliver += sum(map(_sliver, pieces[i]))
        corners.extend(use.oriented(stations))
    x, y = corners[0][0][0], corners[0][1][0]                       # any fixed point will do as origin
    corners = [((a-x, b-x), (c-y, d-y)) for (a, b), (c, d) in corners]
    low = high = Fraction(0)
    for (px, py), (qx, qy) in zip(corners, corners[1:]+corners[:1]):
        first = [a*b for a in px for b in qy]
        second = [a*b for a in qx for b in py]
        low += min(first)-max(second)
        high += max(first)-min(second)
    return low/2-sliver, high/2+sliver


def _loop_direction(uses, work, tolerance):
    """1 or -1 when the closed path certainly runs round its inside that way.

    Contacts within tau of a joint can cut off tiny loops there. What is cut off at one joint is at most 3 tau long in all,
    so its area is below tau^2 however it winds. An area above that for all joints together has the sign of the rest, which
    is one simple loop.
    """
    work.question()
    pieces = {i: list(use.item.pieces) for i, use in enumerate(uses) if use.item.is_curve}
    least = len(uses)*tolerance.tau2
    while True:
        low, high = _path_area(uses, pieces)
        if low > least or high < -least:
            return 1 if low > 0 else -1
        widest = max(((_sliver(piece), i, k) for i, row in pieces.items() for k, piece in enumerate(row)), default=None)
        if widest is None or widest[0] == 0:
            raise _Refused('not certified')
        _, i, k = widest
        try:
            pieces[i][k:k+1] = uses[i].item.halves(pieces[i][k])
        except _WorkLimit as error:
            raise _Refused('not certified') from error


def _winding(uses, point, tolerance):
    """How often the closed path runs round a point that is more than tau from all of it; else that is undecided.

    A piece and its chord lie in one rectangle that does not hold the point, so the chord can take its place. A connector is
    moved by less than tau/2 to the middles of the end boxes, which cannot pass the point either.
    """
    near = 'the point is not certified farther from every trim than the chart tolerance'
    corners = []
    for use, following in zip(uses, uses[1:]+uses[:1]):
        _operation_check()
        item = use.item
        connector = _hull(use.oriented(item.ends)[1], following.oriented(following.item.ends)[0])
        if _rect_point_gap2(connector, point) <= tolerance.tau2:
            raise IntersectionChartContactUndecided(near)
        if not item.is_curve:
            if _segment_distance2(point, item.p, item.q) <= tolerance.tau2:
                raise IntersectionChartContactUndecided(near)
            corners.extend(use.oriented([item.p, item.q]))
            continue
        item.work.question()
        todo, clear = list(item.pieces), []
        while todo:
            piece = todo.pop()
            if _rect_point_gap2(piece.rect, point) > tolerance.tau2:
                clear.append(piece)
                continue
            if _size2(piece.rect) < tolerance.speck2 or _rect_spread2(piece.rect, _point_box(point)) <= tolerance.tau2:
                raise IntersectionChartContactUndecided(near)
            todo.extend(item.halves(piece))
        clear.sort(key=lambda piece: piece.start)
        boxes = [_common_part(item.ends[0], clear[0].rect), *(_common_part(a.rect, b.rect) for a, b in zip(clear, clear[1:])),
                 _common_part(item.ends[1], clear[-1].rect)]
        corners.extend(use.oriented([_center(box) for box in boxes]))
    winding = 0
    for a, b in zip(corners, corners[1:]+corners[:1]):
        turn = (b[0]-a[0])*(point[1]-a[1])-(b[1]-a[1])*(point[0]-a[0])
        if a[1] <= point[1] < b[1] and turn > 0:
            winding += 1
        elif b[1] <= point[1] < a[1] and turn < 0:
            winding -= 1
    return winding


# ------------------------------------------------------------------ the face


def _require_plain_structure(model, face, loops):
    if face.parameterization is not None:
        raise _Refused('a face trimmed by surface intersection curves takes no separate parameterization')
    for index, loop in enumerate(loops):
        for use in loop:
            curve = model.edges[use.edge].curve
            if not isinstance(curve, NurbsSurfaceIntersectionCurve) and not _is_chart_segment(curve, face.surface):
                raise _Refused(f'edge {use.edge}: only straight chart edges on its own surface may trim a face next to '
                               'surface intersection curves')
        for use in loop:
            edge = model.edges[use.edge]
            if edge.start not in model.vertices or edge.end not in model.vertices:
                raise _Refused(f'edge {use.edge} has no stored vertex at an end')
        if len(loop) < 3:
            raise _Refused(f'loop {index} needs at least three edges')
        if any(model.oriented_end_vertex(a) != model.oriented_start_vertex(b) for a, b in zip(loop, loop[1:]+loop[:1])):
            raise _Refused(f'loop {index} is not closed')
    starts = [model.oriented_start_vertex(use) for loop in loops for use in loop]
    if len(set(starts)) != len(starts):
        raise _Refused('the loops pass a vertex more than once')
    return starts


def _face_tolerance(model, surface, starts):
    import numpy as np
    positions = np.asarray([model.vertices[vertex].position for vertex in starts], dtype=float)
    extent = float(np.linalg.norm(np.ptp(positions, axis=0))) or 1.0
    return _Tolerance(_chart_tolerance(surface, model.tolerance.effective_length(extent)))


def _prepare_loops(model, face, loops, work, tolerance):
    """The oriented edges of each loop with their chart data, which join in the chart."""
    made = []
    for index, loop in enumerate(loops):
        uses = []
        for use in loop:
            _operation_check()
            edge = model.edges[use.edge]
            try:
                item = (_Curve(edge.curve, face.surface, work)
                        if isinstance(edge.curve, NurbsSurfaceIntersectionCurve) else _Segment(edge.curve))
            except GeometryError as error:
                raise _Refused(f'edge {use.edge}: {error}') from error
            except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError) as error:
                raise _Refused(f'edge {use.edge}: its stored curve cannot be read ({error})') from error
            if any(16*_size2(box) > tolerance.tau2 for box in item.ends):
                raise _Refused(f'edge {use.edge}: an end is not known to a quarter of the chart tolerance')
            uses.append(_Use(index, edge, use.forward, item))
        for one, following in zip(uses, uses[1:]+uses[:1]):
            end, start = one.oriented(one.item.ends)[1], following.oriented(following.item.ends)[0]
            exact = not one.item.is_curve and not following.item.is_curve
            if end != start if exact else _rect_spread2(end, start) > tolerance.tau2:
                raise _Refused(f'loop {index} is not continuous in the chart at edge {following.edge.id}')
        made.append(uses)
    return made


def _require_vertices(model, use):
    """The stored vertices are where the edge ends, with the tolerance of ``add_curve``. Only the scale is rounded."""
    curve = use.edge.curve
    vertices = [model.vertices[vertex].position for vertex in (use.edge.start, use.edge.end)]
    if use.item.is_curve:
        import numpy as np
        boxes, scales = [], []
        for end, vertex in enumerate(vertices):
            low, high = use.item.view.end_box(end)
            boxes.append(tuple(zip(low, high)))
            scales.append(max(float(np.linalg.norm(high-low))+float(np.linalg.norm(vertex)), 1.0))
    else:
        points = curve.exact_point(0), curve.exact_point(1)
        boxes = [tuple((x, x) for x in point) for point in points]
        scales = [math.sqrt(float(sum((b-a)**2 for a, b in zip(*points))))]*2
    for which, vertex, box, scale in zip((use.edge.start, use.edge.end), vertices, boxes, scales):
        limit = Fraction(model.tolerance.effective_curve_fit_residual(scale))
        gap2 = sum(max(abs(Fraction(float(v))-Fraction(low)), abs(Fraction(float(v))-Fraction(high)))**2
                   for v, (low, high) in zip(vertex, box))
        if gap2 > limit*limit:
            raise _Refused(f'the end of edge {use.edge.id} does not match vertex {which}')


def _require_pair(first, second, work, tolerance):
    ends = [(use.edge.start, use.edge.end) for use in (first, second)]
    joints = [(i, j) for i, a in enumerate(ends[0]) for j, b in enumerate(ends[1]) if a == b]
    work.question()
    try:
        if not first.item.is_curve and not second.item.is_curve:
            _two_segments(first, second, joints, tolerance)
        elif first.item.is_curve and second.item.is_curve:
            _two_curves(first.item, second.item, joints, tolerance)
        elif first.item.is_curve:
            _curve_and_segment(first.item, second.item, joints, tolerance)
        else:
            _curve_and_segment(second.item, first.item, [(j, i) for i, j in joints], tolerance)
    except _WorkLimit as error:
        raise _Refused(f'edges {first.edge.id} and {second.edge.id} are not certified apart within the work limit') from error
    except _Refused as error:
        raise _Refused(f'edges {first.edge.id} and {second.edge.id} are not certified apart ({error})') from error


def _require_valid(model, face):
    loops = (tuple(face.loop), *map(tuple, face.holes))
    starts = _require_plain_structure(model, face, loops)
    tolerance = _face_tolerance(model, face.surface, starts)
    work = _Work()
    made = _prepare_loops(model, face, loops, work, tolerance)
    uses = [use for loop in made for use in loop]
    for use in uses:
        _require_vertices(model, use)
    for use in uses:
        if use.item.is_curve:
            try:
                _require_simple(use.item, tolerance)
            except _Refused as error:
                raise _Refused(f'edge {use.edge.id} is not certified simple ({error})') from error
    joints = {}
    for use in uses:
        for vertex, box in zip((use.edge.start, use.edge.end), use.item.ends):
            joints[vertex] = _hull(joints.get(vertex, box), box)
    for use in uses:
        for vertex, box in joints.items():
            if vertex in (use.edge.start, use.edge.end):
                continue
            work.question()
            try:
                clear = _has_room(box, use.item, tolerance)
            except _WorkLimit as error:
                raise _Refused(f'vertex {vertex} and edge {use.edge.id} are not certified apart within the work limit') from error
            if not clear:
                raise _Refused(f'vertex {vertex} is not certified clear of edge {use.edge.id}')
    for i, first in enumerate(uses):
        for second in uses[i+1:]:
            _require_pair(first, second, work, tolerance)
    directions = []
    for index, loop in enumerate(made):
        try:
            directions.append(_loop_direction(loop, work, tolerance))
        except _Refused as error:
            raise _Refused(f'the direction of loop {index} is not certified') from error
    for index in range(1, len(made)):
        if directions[index] == directions[0]:
            raise _Refused(f'hole {index} turns the same way as the outer loop')
        point = _center(joints[starts[sum(map(len, loops[:index]))]])
        for other, loop in enumerate(made):
            if other == index:
                continue
            try:
                winding = _winding(loop, point, tolerance)
            except GeometryError as error:
                raise _Refused(f'it is not decided whether hole {index} lies inside loop {other} ({error})') from error
            if winding != (directions[0] if other == 0 else 0):
                raise _Refused(f'hole {index} is not inside the outer loop' if other == 0 else
                               f'holes {index} and {other} overlap')
    _operation_check()


def validate_curve_trimmed_face(model, face_id: int) -> list[str]:
    """Validation messages of a face for which ``is_curve_trimmed_face`` holds (empty: valid)."""
    try:
        with intersection_curve_operation():
            _require_valid(model, model.faces[face_id])
    except (GeometryError, ArithmeticError) as error:
        return [f'face {face_id}: {error}']
    return []


def _chart_point(uv):
    """The two coordinates as exact numbers, or None when one is not finite.

    Asked for is a tuple, a list or a NumPy array of two numbers: int, float, fraction, NumPy integer or NumPy floating
    number. Nothing is rounded, and everything else is refused.
    """
    import numpy as np
    if not isinstance(uv, (tuple, list, np.ndarray)) or isinstance(uv, np.ndarray) and uv.ndim != 1 or len(uv) != 2:
        raise GeometryError('local coordinates must contain u and v')
    point, finite = [], True
    try:
        if isinstance(uv, np.ndarray) and uv.dtype.kind not in 'iufO':
            raise TypeError('an array of other things')
        for value in uv:
            if isinstance(value, (float, np.floating)):
                if np.isfinite(value):
                    point.append(Fraction(*map(int, value.as_integer_ratio())))
                else:
                    finite = False
            elif isinstance(value, (int, Fraction, np.integer)) and not isinstance(value, np.timedelta64):
                point.append(exact_parameter(value))
            else:
                raise TypeError('no number')
    except (ArithmeticError, TypeError, ValueError) as error:
        raise GeometryError('local coordinates must contain u and v as numbers') from error
    return tuple(point) if finite else None


def curve_trimmed_face_contains(model, face_id: int, uv) -> bool:
    """Whether the chart point (u, v) lies inside the face. Within the chart tolerance of a trim it is refused.

    The face was shown to be valid when it was accepted, so the region does not depend on a later change of the document's
    tolerance. How close to a trim is refused does, and so does whether the edges still join: if not, every point is refused.
    """
    point = _chart_point(uv)
    if point is None:
        return False
    face = model.faces[face_id]
    try:
        with intersection_curve_operation():
            if model._transaction_journal is not None:          # not yet checked: a face of an open transaction
                _require_valid(model, face)
            loops = (tuple(face.loop), *map(tuple, face.holes))
            starts = _require_plain_structure(model, face, loops)
            tolerance = _face_tolerance(model, face.surface, starts)
            outer, *holes = (_winding(loop, point, tolerance)
                             for loop in _prepare_loops(model, face, loops, _Work(), tolerance))
            _operation_check()
    except ArithmeticError as error:
        raise GeometryError(f'face {face_id}: {error}') from error
    if abs(outer) > 1 or any(abs(winding) > 1 for winding in holes):
        raise GeometryError(f'face {face_id}: its trims do not bound one region')
    return outer != 0 and not any(holes)
