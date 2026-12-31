"""Strict-audit certificates for pieces of one support: two faces, or an edge and a face, on one plane or one NURBS surface.

The contract is that of ``section_audit``, without its exception for a section in the plane of a plate. Two faces: points closer than the tolerance lie within ``JOINT_BALL``
tolerances of a shared vertex or edge. An edge and a face: such points of the edge lie in its certified departure from a shared
vertex, within ``JOINT_BALL`` tolerances; after it the edge is farther than the tolerance from the whole face.

The proof, for pieces ``F`` and ``G`` of a support ``S`` (chart map; a plane is its own chart). Lengths are in tolerances.

``g`` bounds the distance of the stored vertices from the ends of the edges, and of straight edges from the plane (``_Support.gap``;
refused above 1/2). The boundary of a face is its edges and, between the ends of consecutive ones, straight closures in the chart.
A closure joins two points ``2 g`` apart, so each of its points is within ``STRETCH g`` of an end of an edge. ``near`` is ``STRETCH + 4 g``
(``1 + 4 g`` on a plane), ``ball`` is ``JOINT_BALL - near``, and ``4 g`` pays for one closure on each face (``2 STRETCH g``), or on a plane
also for the two heights (``2 g``).

1. *Near in space is near along the support* (``_near_is_local``; NURBS supports only). Any two chart points whose images are
   within ``LOCAL_REACH`` span a chart rectangle on which ``|DS(x) d - D d| <= EPS |D d|`` for one matrix ``D`` and all
   ``d``. The image of the chart segment between them is then at most ``STRETCH = (1 + EPS)/(1 - EPS)`` times as long as their
   distance in space, and along it the distance in space from its start grows. Below, this is asked of two kinds of pairs only: a
   chart point of the one piece and one of the other (``p`` and ``q``; the end ``E`` of an edge and a boundary point of ``U``, whose
   chart point is in both pieces), and the two ends of a closure. So when the whole rectangle of the pieces fails, as with a knuckle of the support
   away from the other piece, it is enough to certify the pairs between the two chart boxes, and the closures (``closures_local``).
2. *Edges.* Every edge of ``F`` that is not an edge of ``G`` is farther than ``near`` from every edge of ``G``, except in departures from
   shared vertices: both leave along a separating direction, strictly monotone, within ``ball`` (``_apart``, the rule of
   ``section_audit._joint_curves``). One point of the edge is certified outside ``G``, and a closure is within ``STRETCH g`` of
   an edge's end, so the edge is outside ``G`` but for the departures. The same with ``F`` and ``G`` exchanged.
3. *Sides.* At each shared edge the two faces lie on opposite sides (signed chart areas of their loops with the closures).

*An edge and a face.* Here the lengths in 2 are ``1 + STRETCH g`` for ``near`` and ``JOINT_BALL`` for ``ball``. Let ``p`` on the edge and
``q`` in the face be closer than the tolerance. All boundary edges at a shared vertex ``X`` take the same direction ``w`` (``_direction``). Heights are ``w . (P - X)/|w|``; ``o`` bounds the heights of the edges' ends at
``X``. ``_departs`` has ``|w|`` in all of them: ``offsets`` is ``o |w|``, and ``limit`` at least ``(o + near) |w|``. In a departure the edge rises from
``-o`` or above and the boundary falls from ``o`` or below.

- ``p`` is outside the face. The path from ``p`` to ``q`` first meets the boundary at ``c``, by 1 less than 1 from ``p``. ``c`` or, on a closure, the
  edge's end beside it is within ``near`` of ``p``, so by 2 both are in a departure, and the height of ``c`` is at most ``o + STRETCH g``. ``c`` is no
  farther from ``q`` than ``p`` is, by 1, so the height of ``q`` is less than ``o + STRETCH g + 1``.
- ``p`` is in the face. By 2 the edge is outside but for its departures, so ``p`` is in one. The departure rises strictly and the edge is
  outside after it, so above ``p`` it leaves the face at some ``c`` on the boundary: ``p`` is not higher than ``c``, and the height of ``q`` is again less than ``o + STRETCH g + 1``.

So ``p`` is in the departure, within ``ball`` of ``X``, and the height of ``q``, and as ``c`` lies between them also that of ``p``, is at most
``o + 1 + STRETCH g``; ``p`` is not below ``-o``, so ``q`` not below ``-(o + 1)``. ``section_audit`` puts the planes that end the two
stretches at ``E``, the offsets and one tolerance; here they are farther out by ``STRETCH g``, which pays for a closure. So contacts lie before
these planes. The contract also wants the stretches before them to lie in the joint ball, however far apart the edges are
there: a flat departure is refused. ``_ends_in_ball`` certifies that for the edge and for each boundary edge at ``X``. (The rules of
``section_audit`` for an edge and a face, ``_joint_plane`` and ``_joint_line_patch``, bound the stretch of the edge alone. As there, ``p`` is within
``JOINT_BALL`` of ``X``, and ``q`` within the tolerance of ``p``.)

*Two faces.* For a boundary point ``c`` let ``c'`` be ``c`` itself, or on a closure the end of an edge within ``STRETCH g`` of it. Let ``U``
be the interior of the common part of ``F`` and ``G``. No point of a shared edge away from its ends is on the boundary of ``U`` by 3, so by 2
that boundary is in the departures and closures at the shared vertices: within ``ball + 2 g`` of the vertex. Take the chart segments to
those points from the end ``E`` of an edge at the vertex, ``g`` from it. By 1 they stay within ``ball + 3 g`` of ``E``, so this compact star stays
within ``ball + 4 g`` of the vertex. The stars of different vertices are disjoint (the vertices are more than ``2 JOINT_BALL`` apart), so
the plane without them is connected, and ``U``, being bounded, lies in them, and so does its closure.
Now let ``p`` in ``F`` and ``q`` in ``G`` be closer than the tolerance, and follow the path between them, at most ``STRETCH`` long.

- It meets the common part in the closure of ``U``: ``p`` and ``q`` are within ``STRETCH + ball + 4 g = JOINT_BALL`` of a shared vertex.
- It meets the common part elsewhere, at ``c``: on both boundaries, as each face is the closure of its interior. Or it does not meet
  the common part, leaves ``F`` at ``c`` and enters ``G`` at ``d``. Write ``d = c`` in the first case. ``c'`` and ``d'`` are at most
  ``STRETCH + 2 STRETCH g <= near`` apart, and ``p`` and ``q`` at most ``STRETCH + STRETCH g <= near`` from either. If one of them is on a
  shared edge, that is the joint. Otherwise both are in a departure by 2, and ``p`` and ``q`` within ``ball + near = JOINT_BALL`` of the vertex.

Everything is refused (``False``) that is not certified. Work is charged as in ``section_audit``; results kept for later pairs of
one audit (``Work.memory``) are charged again, so the verdict does not depend on the order of the pairs.
"""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np

from ._audit_memory import remembered
from .errors import GeometryError
from .plane_nurbs import PlaneNurbsNotCertified
from .support_curves import PlaneNurbsCurve
from .section_audit import (JOINT_BALL, _box_gap2, _curve_of, _definitely_close, _dot, _ex, _norm_up, _offsets, _Piece, _Section,
                            _within)

EPS = Fraction(1, 8)
STRETCH = (1 + EPS) / (1 - EPS)
LOCAL_REACH = 16
GAPS = tuple(Fraction(1, 2 ** k) for k in range(6, 0, -1))      # steps for the largest gap at a joint, in tolerances
_MAX_LEVEL = 10                        # the smallest chart cell of ``_near_is_local`` is 2**-10 of the chart


# ------------------------------------------------------------------ 1. near in space is near along the support


def _restrict(net, low, high):
    """The Bezier net (axis 0) on ``[low, high]`` within ``[0, 1]``."""
    def split(points, t, keep_left):
        kept = [points[0] if keep_left else points[-1]]
        while len(points) > 1:
            points = (1 - t) * points[:-1] + t * points[1:]
            kept.append(points[0] if keep_left else points[-1])
        return np.array(kept if keep_left else kept[::-1])
    if high < 1:
        net = split(net, high, True)
    if low > 0:
        net = split(net, low / high, False)
    return net


class _Cells:
    """Outward rounded hulls and derivative hulls of a NURBS surface over chart cells.

    The Bezier nets are exact, taken about a fixed centre and rounded once. The de Casteljau steps are convex combinations, at
    parameters with a few roundings of the chart over the width of the patch; so all computed control values are within
    ``self.error`` of the exact ones (64 roundings of the largest value per step, over the narrowest patch). Patches are
    widened to doubles, so no part of a cell is missed."""

    def __init__(self, surface):
        from .branch_predicates import _patches
        zero = Fraction(0)
        weights = _patches(surface, (zero,) * 3, Fraction(-1))
        self.centre = [Fraction(float(v)) for v in np.mean(np.asarray(surface.controls, dtype=float).reshape(-1, 3), axis=0)]
        axes = [_patches(surface, tuple(Fraction(int(i == k)) for i in range(3)), self.centre[k]) for k in range(3)]
        scale = max(value for part in weights for row in part.coefficients for value in row)        # exact: the weights end at 1
        if scale <= 0:
            raise PlaneNurbsNotCertified('a weight is not positive')
        self.patches = []
        ranges = [tuple(Fraction(v) for v in r) for r in (surface.u_range, surface.v_range)]
        for parts in zip(*axes, weights):
            spans = []
            for axis, own in enumerate((parts[0].u_range, parts[0].v_range)):
                a, b = ranges[axis]
                low, high = ((Fraction(value) - a) / (b - a) for value in own)
                span = [float(low), float(high)]
                if Fraction(span[0]) > low:
                    span[0] = math.nextafter(span[0], -math.inf)
                if Fraction(span[1]) < high:
                    span[1] = math.nextafter(span[1], math.inf)
                spans.append(tuple(span))
            net = np.array([[[float(value / scale) for value in row] for row in part.coefficients] for part in parts]).transpose(1, 2, 0)
            self.patches.append((spans, net))
        steps = max(net.shape[0] + net.shape[1] for _spans, net in self.patches)
        largest = max(float(np.max(np.abs(net))) for _spans, net in self.patches)
        narrowest = min(b - a for spans, _net in self.patches for a, b in spans)
        self.error = 64 * steps * np.finfo(float).eps * largest / narrowest
        self._hulls, self._local = {}, {}

    def nets(self, box):
        for (us, vs), net in self.patches:
            u0, u1 = max(us[0], box[0][0]), min(us[1], box[0][1])
            v0, v1 = max(vs[0], box[1][0]), min(vs[1], box[1][1])
            if u0 < u1 and v0 < v1:
                width, height = us[1] - us[0], vs[1] - vs[0]
                part = _restrict(net, (u0 - us[0]) / width, (u1 - us[0]) / width)
                part = _restrict(part.swapaxes(0, 1), (v0 - vs[0]) / height, (v1 - vs[0]) / height).swapaxes(0, 1)
                yield part, u1 - u0, v1 - v0

    def hull(self, box):
        """``(lower, upper)`` of the surface over the cell, about the centre; ``None``: a weight is not certified positive."""
        if box not in self._hulls:
            lows, highs = [], []
            for net, _width, _height in self.nets(box):
                weight = net[..., 3]
                if float(weight.min()) <= 4 * self.error:
                    self._hulls[box] = None
                    return None
                points = net[..., :3] / net[..., 3:]
                # (x + e)/(w + e'), |e|, |e'| <= error, w >= 4 error: off by at most 2 error (1 + |x/w|)/w
                slack = 2 * self.error * (1 + float(np.max(np.abs(points)))) / float(weight.min())
                lows.append(points.min(axis=(0, 1)) - slack)
                highs.append(points.max(axis=(0, 1)) + slack)
            self._hulls[box] = np.min(lows, axis=0), np.max(highs, axis=0)
        return self._hulls[box]

    def lengths(self, box):
        """About how long the cell is in each chart direction."""
        found = [0., 0.]
        for net, _width, _height in self.nets(box):
            points = net[..., :3] / net[..., 3:]
            for axis in (0, 1):
                steps = np.linalg.norm(np.diff(points, axis=axis), axis=-1).sum(axis=axis)
                found[axis] = max(found[axis], float(np.max(steps)))
        return found

    def farther(self, first, second, distance) -> bool:
        one, two = self.hull(first), self.hull(second)
        if one is None or two is None:
            return False
        gap = np.maximum(0., np.maximum(one[0] - two[1], two[0] - one[1]))
        return float(np.linalg.norm(gap)) * (1 - 1e-12) > distance

    def local(self, box) -> bool:
        """Whether ``|DS(x) d - D d| <= EPS |D d|`` over the cell for one matrix ``D`` and every direction ``d``.

        With ``D = [a b]``, columns of ``DS`` within ``r_a |a|`` and ``r_b |b|`` of ``a`` and ``b``, and ``c`` the cosine between
        them: ``|(DS - D) d|**2 <= (r_a**2 + r_b**2) m`` and ``|D d|**2 >= (1 - |c|) m`` for ``m = (d_u |a|)**2 + (d_v |b|)**2``."""
        if box not in self._local:
            self._local[box] = self._is_local(box)
        return self._local[box]

    def _is_local(self, box) -> bool:
        columns = self.columns(box)
        if columns is None:
            return False
        centres, ratios = [centre / length for centre, length, _spread in columns], 0.
        for _centre, length, spread in columns:
            ratios += (spread / length) ** 2
        cosine = abs(float(centres[0] @ centres[1])) + 1e-12
        return ratios * (1 + 1e-9) <= float(EPS) ** 2 * (1 - cosine)

    def columns(self, box):
        """For each chart direction the middle ``m`` of the derivative's values over the cell, ``|m|`` and a bound of their distance
        from ``m``; ``None``: not certified, or ``m`` is zero."""
        hull = self.hull(box)
        if hull is None:
            return None
        about = (hull[0] + hull[1]) / 2
        radius = float(np.linalg.norm(hull[1] - hull[0])) / 2 * (1 + 1e-12)
        columns = [], []
        for net, width, height in self.nets(box):
            weight = net[..., 3]
            low, high = float(weight.min()) - self.error, float(weight.max()) + self.error
            # S_u = (A_u - S w_u)/w = ((A - about w)_u - (S - about) w_u)/w
            moved = net[..., :3] - about * net[..., 3:]
            error = self.error * (2 + 2 * float(np.max(np.abs(about))))
            for axis, size in ((0, width), (1, height)):
                degree = net.shape[axis] - 1
                difference = np.moveaxis(np.diff(moved, axis=axis), axis, 0).reshape(-1, 3) * degree / size
                turn = float(np.max(np.abs(np.diff(weight, axis=axis)))) * degree / size + 2 * self.error * degree / size
                middle = (1 / low + 1 / high) / 2
                norms = float(np.max(np.linalg.norm(difference, axis=1)))
                slack = (norms * (1 / low - 1 / high) / 2 + radius * turn / low + 4 * error * degree / size / low
                         + 1e-12 * norms / low)
                columns[axis].append((difference * middle, slack))
        made = []
        for parts in columns:
            values = np.concatenate([part[0] for part in parts])
            centre = (values.min(axis=0) + values.max(axis=0)) / 2
            length = float(np.linalg.norm(centre))
            spread = max(float(np.max(np.linalg.norm(value - centre, axis=1))) + slack for value, slack in parts)
            if not length > 0 or not math.isfinite(spread):
                return None
            made.append((centre, length, spread))
        return made


def widened(box):
    """The chart rectangle with some width in both directions: the derivatives of a cell need it."""
    return tuple((max(0., low - 2. ** -20), min(1., high + 2. ** -20)) for low, high in box)


def _quarters(box):
    (a, b), (c, d) = box
    u, v = (a + b) / 2, (c + d) / 2
    return ((a, u), (c, v)), ((a, u), (v, d)), ((u, b), (c, v)), ((u, b), (v, d))


def _cells(surface, work):
    """The cells of a surface, one entry per surface, by value; and its number."""
    known = work.memory.setdefault('cells', [])
    index = next((i for i, (own, _made) in enumerate(known) if own is surface or own == surface), None)
    if index is None:
        index = len(known)
        known.append((surface, _Cells(surface)))
    return known[index][1], index


def _near_is_local(surface, region, distance, work, other=None) -> bool:
    """Whether any two points of the chart rectangle ``region`` with images within ``distance`` span a local cell; ``other``: any
    point of ``region`` and any of this rectangle."""
    if not all(low < high for low, high in (surface.u_range, surface.v_range)):
        return False
    cells, index = _cells(surface, work)

    def compute(own):
        pending = [(region, region if other is None else other, 0)]
        while pending:
            first, second, level = pending.pop()
            if not own.take():
                return False
            if cells.farther(first, second, distance):
                continue
            span = tuple((min(a[0], b[0]), max(a[1], b[1])) for a, b in zip(first, second))
            if cells.local(span):
                continue
            if level >= min(_MAX_LEVEL, own.max_depth):
                return False
            own.subdivisions += 1
            if first == second:
                parts = _quarters(first)
                pending += [(parts[i], parts[j], level + 1) for i in range(4) for j in range(i, 4)]
            else:
                pending += [(a, b, level + 1) for a in _quarters(first) for b in _quarters(second)]
        return True
    return remembered(work, ('local', index, region, distance) + (() if other is None else (other,)), compute)


# ------------------------------------------------------------------ 2. edges


def _curve(model, edge_id, work):
    key = 'curve', edge_id
    if key not in work.memory:
        from ._shared_curve_audit import curve_of
        work.memory[key] = curve_of(model, edge_id, work.memory)
    return work.memory[key]


def _sections(*curves):
    """The section curves whose arcs a remembered result needs."""
    return [curve.curve for curve in curves if isinstance(curve, _Section)]


def _box(curve, a, b, work):
    def compute(_own):
        if a == b and a in (0., 1.) and isinstance(curve, _Section):    # the certified end, tighter than the box of a piece there
            return tuple(_ex(corner) for corner in curve.curve.end_box(int(a)))
        return curve.box(a, b)
    return remembered(work, ('box', curve.edge_id, a, b), compute, _sections(curve))


def _departure(curve, a, b, at_start, x, w, limit, side, slope, radius2, work, factors=(1.015625, 1.125, 1.5), short=True) -> bool:
    """Whether ``curve[a, b]``, certified monotone along ``w``, passes ``limit`` within the ball (or, if ``short``, ends within it)."""
    near, far = (a, b) if at_start else (b, a)
    guess = float(limit) / slope
    for factor in factors:
        step = guess * factor
        end = near + step if at_start else near - step
        if step >= abs(far - near):
            end = far
        if not work.take():
            return False
        low, high = _offsets(_box(curve, end, end, work), w, x)
        if short and end == far or ((low > limit) if side > 0 else (high < -limit)):
            return work.take() and _within(_box(curve, min(near, end), max(near, end), work), x, radius2)
    return False


def _departs(first, pa, second, pb, vertex, near, ball, work, w=None) -> bool:
    """Both pieces leave the shared vertex on opposite sides of a direction ``w`` (default: between their tangents), strictly
    monotone; the stretches where they may be within ``near`` of each other lie within ``ball`` of the vertex
    (``section_audit._joint_curves`` with these two lengths). ``first`` leaves against ``w``."""
    x = _ex(first.model.vertices[vertex].position)
    pieces = []
    for curve, (a, b) in ((first, pa), (second, pb)):
        at_start = curve.end_param(vertex) == a
        tangent = curve.tangent(a if at_start else b)
        norm = float(np.linalg.norm(tangent))
        if not norm or not math.isfinite(norm):
            return False
        pieces.append((curve, a, b, at_start, (tangent if at_start else -tangent) / norm, norm))
    w = pieces[1][4] - pieces[0][4] if w is None else np.asarray(w)
    if not np.all(np.isfinite(w)) or float(np.linalg.norm(w)) <= 1e-12:
        return False
    exact, offsets = _ex(w), Fraction(0)
    for (curve, a, b, at_start, _away, _norm), wanted in zip(pieces, (-1, 1)):
        sign = curve.monotone(a, b, exact)
        if sign is None or (sign if at_start else -sign) != wanted:
            return False
        end = a if at_start else b
        low, high = _offsets(_box(curve, end, end, work), exact, x)
        offsets += max(abs(low), abs(high))
    limit = offsets + near * _norm_up(w)
    for (curve, a, b, at_start, away, norm), side in zip(pieces, (-1, 1)):
        slope = side * float(away @ w) * norm
        if not slope > 0 or not _departure(curve, a, b, at_start, x, exact, limit, side, slope, ball * ball, work):
            return False
    return True


def _ends_in_ball(leaving, others, vertex, w, reach, ball, work) -> bool:
    """The contract's stretches of an edge and of the boundary edges at their vertex: along ``w`` the one and against it the others, each
    strictly monotone until it passes the plane at the offsets and ``reach``, within ``ball`` of the vertex (or the whole edge is)."""
    x, exact = _ex(leaving.model.vertices[vertex].position), _ex(w)
    offsets = []
    for curve in (leaving, *others):
        end = curve.end_param(vertex)
        low, high = _offsets(_box(curve, end, end, work), exact, x)
        offsets.append(max(abs(low), abs(high)))
    limit = offsets[0] + max(offsets[1:]) + reach * _norm_up(w)
    for curve in (leaving, *others):
        side = 1 if curve is leaving else -1
        at_start = curve.end_param(vertex) == 0.
        tangent = curve.tangent(0. if at_start else 1.)
        slope = side * float((tangent if at_start else -tangent) @ np.asarray(w))
        if not slope > 0:
            return False
        for level in range(min(40, work.max_depth) + 1):                # the longest certified monotone piece at the vertex
            a, b = (0., .5 ** level) if at_start else (1. - .5 ** level, 1.)
            sign = curve.monotone(a, b, exact)
            if sign is not None and (sign if at_start else -sign) == side:
                break
            if not work.take():
                return False
            work.subdivisions += 1
        else:
            return False
        if not _departure(curve, a, b, at_start, x, exact, limit, side, slope, ball * ball, work, (1.0009765625, 1.015625, 1.125), not level):
            return False
    return True


def _apart(model, first_id, second_id, near, ball, work, directions=()) -> bool:
    """The edges are farther than ``near`` from each other but in certified departures from shared vertices within ``ball``.
    ``directions``: ``(vertex, w)``, where the second edge must leave along ``w`` and the first against it."""
    if not directions:
        first_id, second_id = sorted((first_id, second_id))
    return remembered(work, ('apart', first_id, second_id, near, ball, directions),
                      lambda own: _are_apart(model, first_id, second_id, near, ball, own, dict(directions)),
                      _sections(_curve(model, first_id, work), _curve(model, second_id, work)))


def _are_apart(model, first_id, second_id, near, ball, work, directions) -> bool:
    first, second = _curve(model, first_id, work), _curve(model, second_id, work)
    if first is None or second is None:
        return False
    if isinstance(first, _Section) and isinstance(second, _Section):
        one, two = first.curve, second.curve
        if (one.plane_record, one.surface, one.path) == (two.plane_record, two.surface, two.path):
            (a, b), (c, d) = sorted(one.domain), sorted(two.domain)
            if min(b, d) > max(a, c):
                return False                                            # overlapping pieces of one path
    shared = sorted({first.start, first.end} & {second.start, second.end})
    joints = {}

    def joint(pa, pb, vertex):
        if (pa, pb, vertex) not in joints:
            joints[pa, pb, vertex] = _departs(first, pa, second, pb, vertex, near, ball, work, directions.get(vertex))
        return joints[pa, pb, vertex]

    pending = [((0., 1.), (0., 1.), 0)]
    while pending:
        pa, pb, level = pending.pop()
        touching = [v for v in shared if first.end_param(v) in pa and second.end_param(v) in pb]
        if touching:
            if len(touching) == 1 and joint(pa, pb, touching[0]):
                continue
        else:
            if not work.take():
                return False
            if _box_gap2(_box(first, *pa, work), _box(second, *pb, work)) > near * near:
                continue
            # near a shared vertex: the certificate over the whole spans from the vertex through these pieces
            spans = []
            for vertex in shared:
                span = [(0., piece[1]) if curve.end_param(vertex) == 0. else (piece[0], 1.)
                        for curve, piece in ((first, pa), (second, pb))]
                spans.append((*span, vertex))
            if any(joint(*span) for span in spans):
                continue
            if _definitely_close(first.point(.5 * sum(pa)), second.point(.5 * sum(pb)), float(near)):
                return False
        if level >= work.max_depth:
            return False
        work.subdivisions += 1
        for a in ((pa[0], .5 * sum(pa)), (.5 * sum(pa), pa[1])):
            for b in ((pb[0], .5 * sum(pb)), (.5 * sum(pb), pb[1])):
                pending.append((a, b, level + 1))
    return True


def _direction(curve, vertex, others):
    """A direction along which ``curve`` leaves the vertex and all the ``others`` leave it backwards, with the largest smallest
    slope that one or two of the tangents give; ``None``: no such direction, as in a corner of 180 degrees or more."""
    units = []
    for item in (curve, *others):
        parameter = item.end_param(vertex)
        tangent = item.tangent(parameter)
        norm = float(np.linalg.norm(tangent))
        if not norm or not math.isfinite(norm):
            return None
        units.append(tangent / norm if (parameter == 0.) == (item is curve) else -tangent / norm)
    best, slope = None, 1e-6
    for i, a in enumerate(units):
        for b in units[i:]:
            norm = float(np.linalg.norm(a + b))
            if norm > 1e-6 and min(float(unit @ (a + b)) for unit in units) > slope * norm:
                best, slope = a + b, min(float(unit @ (a + b)) for unit in units) / norm
    return None if best is None else tuple(map(float, best))


# ------------------------------------------------------------------ the support and its faces


def _uses(face):
    for index, loop in enumerate((face.loop,) + tuple(face.holes)):
        for item in loop:
            yield index, item


class _Support:
    """What the certificates ask of a support: distances, point in a face, sides of a loop."""

    def __init__(self, model, face, tolerance, work, *others):
        from .surfaces import Plane
        if work.memory is None:
            work.memory = {}
        self.model, self.surface, self.work = model, face.surface, work
        self.flat = isinstance(face.surface, Plane)
        self.tolerance = Fraction(float(tolerance))
        self.edges = {item.edge for own in (face, *(o for o in others if not isinstance(o, int))) for _i, item in _uses(own)}
        self.edges.update(other for other in others if isinstance(other, int))
        gap = self.gap()
        self.valid = gap is not None
        if self.valid:
            self.near = ((1 if self.flat else STRETCH) + 4 * gap) * self.tolerance
            self.ball = JOINT_BALL * self.tolerance - self.near
            self.reach = (1 + STRETCH * gap) * self.tolerance

    def gap(self):
        """The step of ``GAPS`` that bounds, for all edges at hand, the distance of their ends from the stored vertices and of straight
        edges from the plane; ``None``: larger, or an edge that does not lie on the support."""
        from .section_faces import _cross, _exact, _same_plane
        steps = [0]
        if self.flat:
            n = _cross(_exact(self.surface.u_vector), _exact(self.surface.v_vector))
            origin, norm2 = _exact(self.surface.origin), _dot(n, n)
        for edge_id in sorted(self.edges):
            curve = _curve(self.model, edge_id, self.work)
            kind = type(curve).__name__
            if self.flat:
                fits = kind == '_Line' or kind == '_Section' and _same_plane(self.surface, curve.curve)
            else:
                fits = kind == '_Section' and curve.curve.surface == self.surface or (
                    kind == '_ChartSegment' and curve.surface == self.surface) or (
                    kind == 'SharedCurve' and curve.support(self.surface) is not None)
            if not fits:
                return None
            steps.append(remembered(self.work, ('gap', edge_id, self.tolerance), lambda own, curve=curve: next((
                k for k, step in enumerate(GAPS) if all(
                    _within(_box(curve, parameter, parameter, own), _ex(self.model.vertices[vertex].position),
                            (step * self.tolerance) ** 2) for parameter, vertex in ((0., curve.start), (1., curve.end)))), None),
                _sections(curve)))
            if self.flat and kind == '_Line':
                heights = [_dot(n, [x - y for x, y in zip(point, origin)]) ** 2 for point in (curve.a, curve.b)]
                steps.append(next((k for k, step in enumerate(GAPS)
                                   if max(heights) <= (step * self.tolerance) ** 2 * norm2), None))
        return None if None in steps else GAPS[max(steps)]

    def outside(self, curve, parameter, face) -> bool:
        """Whether the edge's point, known to be farther than ``near`` from the face's boundary, is outside the face. On a plane this is
        asked of the point's projection, and too near the boundary there is no answer: ``False``."""
        loops = (face.loop,) + tuple(face.holes)
        if self.flat:
            from .section_faces import _Frame, _inside
            frame = _Frame(self.surface, self.model.vertices[self.model.oriented_start_vertex(face.loop[0])].position)
            point = curve.point(parameter)
            answers = (_inside(self.model, loop, point, frame, float(self.tolerance)) for loop in loops)
        else:
            from .nurbs_section_faces import _Chart, _chart_tolerance, _inside
            chart = _Chart(self.surface)
            limit = _chart_tolerance(self.surface, float(self.tolerance))
            if isinstance(curve, _Section):
                rect = chart.rect(*curve.curve.chart_enclosure(parameter))
                if sum((high - low) ** 2 for low, high in rect) > limit * limit:
                    return False
                point = tuple((low + high) / 2 for low, high in rect)
            elif type(curve).__name__ == 'SharedCurve':
                rect = curve.charts(parameter, parameter, curve.support(self.surface))
                if sum((high - low) ** 2 for low, high in rect) > limit * limit:
                    return False
                point = tuple(Fraction(low + high) / 2 for low, high in rect)
            else:
                point = tuple(curve.chart(parameter))
            if self.shared(face):
                from .nurbs_curve_faces import _winding
                from ._shared_curve_audit import face_loops
                made, tolerance = face_loops(self.model, face, self.work.memory)
                try:
                    answers = iter([_winding(loop, point, tolerance) != 0 for loop in made])
                except GeometryError:                                   # too near the boundary
                    return False
            else:
                answers = (_inside(self.model, loop, point, chart, limit) for loop in loops)
        if next(answers) is False:
            return True
        return any(answer is True for answer in answers)

    def shared(self, face) -> bool:
        """Whether curves between two NURBS surfaces trim the face; then its chart is read as in ``nurbs_curve_faces``."""
        return any(type(_curve(self.model, item.edge, self.work)).__name__ == 'SharedCurve' for _index, item in _uses(face))

    def edge_outside(self, edge_id, face, one_direction=False) -> bool:
        """Step 2 for one edge that is no edge of the face; ``one_direction``: the same at a vertex for all edges of the face."""
        curve = _curve(self.model, edge_id, self.work)
        near, ball = (self.reach, JOINT_BALL * self.tolerance) if one_direction else (self.near, self.ball)
        edges = sorted({item.edge for _index, item in _uses(face)})
        ends = {edge: {self.model.edges[edge].start, self.model.edges[edge].end} for edge in edges}
        directions = {}
        if one_direction:
            for vertex in {curve.start, curve.end}:
                there = [_curve(self.model, edge, self.work) for edge in edges if vertex in ends[edge]]
                directions[vertex] = _direction(curve, vertex, there) if there else None
                if there and (directions[vertex] is None or not _ends_in_ball(
                        curve, there, vertex, directions[vertex], near, ball, self.work)):
                    return False
        for edge in edges:
            own = tuple((vertex, directions[vertex]) for vertex in sorted(ends[edge] & set(directions)))
            if not _apart(self.model, *((edge, edge_id) if own else (edge_id, edge)), near, ball, self.work, own):
                return False
        vertices = {self.model.oriented_start_vertex(item) for _index, item in _uses(face)}
        middle = _box(curve, .5, .5, self.work)
        for vertex in {curve.start, curve.end} & vertices:              # the point must lie after the departures
            position = _ex(self.model.vertices[vertex].position)
            if _box_gap2(middle, (position, position)) <= ball * ball:
                return False
        return self.outside(curve, .5, face)

    def beside(self, curve, piece, box, face) -> bool:
        """Whether every point of ``curve[piece]``, in ``box``, is farther than the tolerance from the plate ``face``.

        Let ``p`` in the box and ``q`` in the face be closer, and ``c`` the middle point of the piece. Then ``c`` is at most ``r = size + 1`` from
        ``q`` and from its projection ``c'`` on the plane. ``c'`` is outside the face, so the segment from ``q`` to it, within ``r`` of ``c``, meets
        the boundary. But all edges are farther than ``2 size + 2 near`` from the box, and closures farther than that less ``2 g``."""
        reach = 2 * (_norm_up([high - low for low, high in zip(*box)]) + self.near)
        pending = [(_curve(self.model, item.edge, self.work), 0., 1.) for _index, item in _uses(face)]
        while pending:
            other, a, b = pending.pop()
            if not self.work.take():
                return False
            there = _box(other, a, b, self.work)
            if _box_gap2(box, there) > reach * reach:
                continue
            if 4 * max(high - low for low, high in zip(*there)) <= reach:
                return False
            self.work.subdivisions += 1
            pending += [(other, a, .5 * (a + b)), (other, .5 * (a + b), b)]
        return self.outside(curve, .5 * sum(piece), face)

    def loop_signs(self, face) -> list | None:
        """Per loop: 1 when the face lies to the left of the loop in the chart, -1 to the right."""
        signs = []
        if self.shared(face):
            from .nurbs_curve_faces import _loop_direction, _Work
            from ._shared_curve_audit import face_loops
            made, tolerance = face_loops(self.model, face, self.work.memory)
            try:
                return [_loop_direction(loop, _Work(), tolerance) * (-1 if index else 1) for index, loop in enumerate(made)]
            except GeometryError:
                return None
        for index, loop in enumerate((face.loop,) + tuple(face.holes)):
            try:
                sign = next((1 if low > 0 else -1 for low, high in self.areas(loop) if low > 0 or high < 0), None)
            except GeometryError:                                       # not certified, or an end beside the plane
                return None
            if sign is None:
                return None
            signs.append(sign * (-1 if index else 1))
        return signs

    def areas(self, loop):
        """Ever narrower bounds of the loop's area in the chart, with the straight closures between its edges."""
        from .face_moments import _closing_area
        from .plane_nurbs import charge_split, depth_limit
        curves = [self.model.edges[item.edge].curve for item in loop]
        sections = [curve for curve in curves if isinstance(curve, PlaneNurbsCurve)]

        def split(pieces):
            for _ in range(pieces):
                charge_split()
        if not self.flat:
            from .nurbs_section_faces import _center, _Chart, _ends, chart_loop_area
            chart = _Chart(self.surface)
            ends = [_ends(self.model, item, chart) for item in loop]
            about = _center(ends[0][0])
            low, high = _closing_area([[tuple((a - c, b - c) for (a, b), c in zip(rect, about)) for rect in pair] for pair in ends])
            arcs, done = sum(len({0., 1., *curve.breakpoints()}) - 1 for curve in sections), 1
            for level in sorted({depth_limit(level) for level in (3, 5, 7)}):
                split(arcs * (2 ** level - done))
                done = 2 ** level
                value, bound = chart_loop_area(self.model, loop, self.surface, level)
                yield Fraction(value) - Fraction(bound) + low, Fraction(value) + Fraction(bound) + high
            return
        from .plane_section_plate import _line_endpoints, _project_interval, loop_area
        from .planar_exact import ExactPlane
        from .surfaces import Plane
        about = self.model.vertices[self.model.oriented_start_vertex(loop[0])].position
        frame = ExactPlane.from_plane(Plane(about, self.surface.u_vector, self.surface.v_vector))
        ends = []
        for item, curve in zip(loop, curves):
            if isinstance(curve, PlaneNurbsCurve):
                ends.append([_project_interval(frame, tuple(zip(*map(_ex, curve.end_box(end)))))
                             for end in ((0, 1) if item.forward else (1, 0))])
            else:
                ends.append([tuple((x, x) for x in point) for point in _line_endpoints(self.model, item, frame)])
        low, high = _closing_area(ends)
        if sections:
            area = loop_area(self.model, loop, frame, lambda: None)     # ever narrower until its own sign is certain
        else:
            area = [sum(p[0][0] * q[1][0] - p[1][0] * q[0][0] for p, q in ends) / 2] * 2
        yield area[0] + low, area[1] + high

    def opposite(self, first, second, shared) -> bool:
        """Step 3."""
        sides = []
        for face in (first, second):
            signs = remembered(self.work, ('signs', face.id, first.id if self.flat else None),      # in the first face's plane
                               lambda _own, face=face: self.loop_signs(face),
                               _sections(*(_curve(self.model, item.edge, self.work) for _index, item in _uses(face))))
            if signs is None:
                return False
            sides.append({item.edge: signs[index] * (1 if item.forward else -1) for index, item in _uses(face)})
        return all(sides[0][edge] == -sides[1][edge] for edge in shared)

    def is_local(self, *faces, curve=None) -> bool:
        """Step 1: over the whole chart, or else over the rectangle of the pieces at hand (faces, and a curve on the support)."""
        if self.flat:
            return True
        from .section_audit import _face_chart_box
        reach = float(LOCAL_REACH * self.tolerance) * (1 + 1e-12)
        if _near_is_local(self.surface, ((0., 1.), (0., 1.)), reach, self.work):
            return True
        boxes = [_face_chart_box(self.model, face) for face in faces]
        if curve is not None:
            if isinstance(curve, _Section):
                low, high = curve.curve.chart_bounds()
                boxes.append(tuple((max(0., float(a)), min(1., float(b))) for a, b in zip(low, high)))
            elif type(curve).__name__ == 'SharedCurve':
                boxes.append(curve.charts(0., 1., curve.support(self.surface)))
            else:
                boxes.append(curve.chart_box(0., 1.))
        region = tuple((min(box[k][0] for box in boxes), max(box[k][1] for box in boxes)) for k in range(2))
        if _near_is_local(self.surface, region, reach, self.work):
            return True
        return (len(boxes) == 2 and _near_is_local(self.surface, widened(boxes[0]), reach, self.work, widened(boxes[1]))
                and all(self.closures_local(face) for face in faces))

    def closures_local(self, face) -> bool:
        """Step 1 for the ends of consecutive edges of a face. The proof uses step 1 between a point of the one piece and a point of the
        other, and between these ends, for the closures. So a knuckle of the support away from the other piece does no harm."""
        from .nurbs_section_faces import _Chart, _ends
        from ._shared_curve_audit import face_loops
        chart, cells = _Chart(self.surface), _cells(self.surface, self.work)[0]
        if self.shared(face):
            loops = [[use.oriented(use.item.ends) for use in loop] for loop in face_loops(self.model, face, self.work.memory)[0]]
        else:
            loops = [[_ends(self.model, item, chart) for item in loop] for loop in (face.loop,) + tuple(face.holes)]
        for ends in loops:
            for (_start, end), (start, _end) in zip(ends, ends[1:] + ends[:1]):
                if end == start and all(low == high for low, high in end):
                    continue                                            # no closure
                if not self.work.take():
                    return False
                if not cells.local(widened([(float(min(a[0], b[0])), float(max(a[1], b[1]))) for a, b in zip(end, start)])):
                    return False
        return True


def _same_support(first, second) -> bool:
    from .nurbs import NurbsSurface
    from .section_faces import _cross, _exact
    from .surfaces import Plane
    if isinstance(first, NurbsSurface) and isinstance(second, NurbsSurface):
        return first == second
    if not isinstance(first, Plane) or not isinstance(second, Plane):
        return False
    n = _cross(_exact(first.u_vector), _exact(first.v_vector))
    if any(_cross(n, _cross(_exact(second.u_vector), _exact(second.v_vector)))):
        return False
    return _dot(n, [a - b for a, b in zip(_exact(first.origin), _exact(second.origin))]) == 0


def faces_clean(model, first, second, tolerance, work) -> bool:
    """Two faces on one support (the caller charges the predicates to ``work``)."""
    if not _same_support(first.surface, second.surface):
        return False
    support = _Support(model, first, tolerance, work, second)
    if not support.valid or not support.is_local(first, second):
        return False
    edges = [{item.edge for _index, item in _uses(face)} for face in (first, second)]
    vertices = [{model.oriented_start_vertex(item) for _index, item in _uses(face)} for face in (first, second)]
    common = [_ex(model.vertices[v].position) for v in sorted(vertices[0] & vertices[1])]
    apart2 = (2 * JOINT_BALL * support.tolerance) ** 2
    if any(sum((a - b) ** 2 for a, b in zip(p, q)) <= apart2 for i, p in enumerate(common) for q in common[:i]):
        return False
    shared = edges[0] & edges[1]
    # both loops are measured in the first face's plane or chart, so their signs compare
    if shared and not support.opposite(first, second, shared):
        return False
    return (all(support.edge_outside(edge, second) for edge in sorted(edges[0] - shared))
            and all(support.edge_outside(edge, first) for edge in sorted(edges[1] - shared)))


def edge_face_clean(model, edge_id, face, tolerance, work) -> bool:
    """An edge lying on a face's support, and no edge of the face, against the face."""
    support = _Support(model, face, tolerance, work, edge_id)
    return (support.valid and support.is_local(face, curve=_curve(model, edge_id, work))
            and support.edge_outside(edge_id, face, one_direction=True))


def edge_beside_plate(model, curve, face, shared, tolerance, angular, work) -> bool:
    """A curve against a plate whose plane it meets beyond the plate: each part is clear of the plane or of the plate."""
    from .section_audit import _curve_plane_clean
    support = _Support(model, face, tolerance, work)
    return support.valid and _curve_plane_clean(curve, face.surface, shared, tolerance, angular, work,
                                                lambda piece, box: support.beside(curve, piece, box, face))


def flat_joint(model, edge_id, other) -> tuple | None:
    """``(vertex, degrees)`` of the flattest departure below 16 degrees of an edge from ``other``, an ``('edge', id)`` or ``('face', id)``: the
    contract refuses those below 2 asin(1/8), 14.4 degrees, and a little above it. For the report only (floats)."""
    edges = {other[1]} if other[0] == 'edge' else {item.edge for _index, item in _uses(model.faces[other[1]])}
    curve, best = _curve_of(model, edge_id), None
    for each in sorted(edges - {edge_id}):
        side = _curve_of(model, each)
        for vertex in () if curve is None or side is None else sorted({curve.start, curve.end} & {side.start, side.end}):
            rays = []
            for item in (curve, side):
                parameter = item.end_param(vertex)
                try:
                    tangent = np.asarray(item.tangent(parameter), dtype=float) * (1 if parameter == 0. else -1)
                except (GeometryError, ArithmeticError):
                    return None
                rays.append(tangent / (float(np.linalg.norm(tangent)) or 1.))
            degrees = math.degrees(2 * math.asin(min(1., float(np.linalg.norm(rays[0] - rays[1])) / 2)))
            if degrees < 16 and (best is None or degrees < best[1]):
                best = vertex, degrees
    return best


def _box_reach2(first, second) -> Fraction:
    """The square of the largest distance between points of two boxes."""
    return sum(max(b - c, d - a) ** 2 for a, b, c, d in zip(*first, *second))


def section_outside(model, piece, face, clearance, radius, vertices, joints, tolerance, work) -> bool:
    """Whether every point of ``piece``, a section in the plane of the face, is outside the face and farther than ``clearance``
    tolerances from its edges but the ``joints`` (edge ids), or within ``radius`` tolerances of one of the ``vertices`` or joints.

    The piece is cut until each part is within ``radius`` of a vertex or of a point of a joint, or clear of the boundary: farther
    than ``clearance`` from other edges and than ``near`` from joints. One point of each run of clear parts is outside the
    face, and the run does not meet the boundary. The path is simple in the chart only: in space it may cross itself, so edges
    of the face on the same path count like all others."""
    support = _Support(model, face, tolerance, work)
    if not support.flat or not support.valid:
        return False
    clear = clearance * support.tolerance + support.near - support.tolerance
    others = [(_curve(model, edge, work), support.near if edge in joints else clear, edge in joints) for edge in sorted(support.edges)]
    curve, radius2 = _Piece(model, piece, -1, -2), (radius * support.tolerance) ** 2
    centres = [_ex(model.vertices[vertex].position) for vertex in sorted(vertices)]
    pending, runs = [((0., 1.), [(other, (0., 1.)) for other in others], 0)], []
    while pending:                                                      # in the order of the parameter
        part, near, level = pending.pop()
        if not work.take():
            return False
        box = curve.box(*part)
        if any(_within(box, centre, radius2) for centre in centres):
            continue
        close, joined = [], False
        for other, span in near:
            if not work.take():
                return False
            there = _box(other[0], *span, work)
            if _box_gap2(box, there) <= other[1] ** 2:
                close.append((other, span))
                joined = joined or other[2] and _box_reach2(box, there) <= radius2
        if joined:
            continue
        if not close:
            if runs and runs[-1][1] == part[0]:
                runs[-1][1] = part[1]
            else:
                runs.append(list(part))
            continue
        middle = .5 * sum(part)
        point = curve.point(middle)
        beyond = all(float(np.linalg.norm(point - np.asarray([float(x) for x in centre]))) > float(radius * support.tolerance) * 1.001
                     for centre in centres)
        if level >= min(40, work.max_depth) or beyond and any(
                not other[2] and _definitely_close(point, other[0].point(.5 * sum(span)), float(clear)) for other, span in close):
            return False
        work.subdivisions += 1
        halves = []
        for other, span in close:                                       # pieces far smaller than the clearance decide nothing more
            size = max(high - low for low, high in zip(*_box(other[0], *span, work)))
            halves += [(other, span)] if 16 * size < other[1] else [
                (other, (span[0], .5 * sum(span))), (other, (.5 * sum(span), span[1]))]
        pending += [((middle, part[1]), halves, level + 1), ((part[0], middle), halves, level + 1)]
    return all(support.outside(curve, .5 * sum(run), face) for run in runs)


def section_beyond(model, piece, face, tolerance, work) -> bool:
    """Whether every point of ``piece``, a section on the face's NURBS surface, is farther than ``JOINT_BALL`` tolerances from the
    face. It is farther than the path along the support for that distance from every boundary edge, and one point is outside."""
    support = _Support(model, face, tolerance, work)
    curve = _Piece(model, piece, -1, -2)
    if support.flat or not support.valid or piece.surface != face.surface:
        return False
    reach = support.near + (JOINT_BALL - 1) * STRETCH * support.tolerance
    pending = [((0., 1.), _curve(model, edge, work), (0., 1.), 0) for edge in sorted(support.edges)]
    while pending:
        own, other, span, level = pending.pop()
        if not work.take():
            return False
        if _box_gap2(curve.box(*own), _box(other, *span, work)) > reach * reach:
            continue
        if level >= min(16, work.max_depth) or _definitely_close(       # pieces of 2**-16: not worth going on
                curve.point(.5 * sum(own)), other.point(.5 * sum(span)), float(reach)):
            return False
        work.subdivisions += 1
        pending += [(a, other, b, level + 1) for a in ((own[0], .5 * sum(own)), (.5 * sum(own), own[1]))
                    for b in ((span[0], .5 * sum(span)), (.5 * sum(span), span[1]))]
    return support.is_local(face, curve=curve) and support.outside(curve, .5, face)
