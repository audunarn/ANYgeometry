"""Strict-audit certificates for faces trimmed by a curve between two NURBS surfaces (``NurbsSurfaceIntersectionCurve``).

The contract is that of ``section_audit``, unchanged. A stored curve of the general route proves itself
(``nurbs_surface_intersection._saved_curve``): in the box of each of its segments, one box in the charts of both surfaces, the
surfaces meet in ONE graph over the segment's free coordinate, and between the segment's stations that graph is the curve.
``SharedCurve`` reads its boxes and directions from there, for the rules of ``section_audit`` for two edges and those of
``_same_support_audit`` for pieces of one surface. Curves of the scalar route have no such boxes: refused.

*Two surfaces that share a curve* (``_surfaces_meet``). Lengths are in tolerances. Let ``p`` on ``S1`` and ``q`` on ``S2`` be less
than 1 apart. Pairs of chart cells are halved until the hulls of each are farther than 1 apart, or both of these hold.

1. *A common point of the surfaces is near* (``_common_point``). Widen the cells by a margin and cut them at the edges of the charts:
   ``K = K1 x K2``, convex. For each surface ``|DS(x) d - D d| <= e |D d|`` over its cell for one matrix ``D`` and every ``d``, so by
   the mean value along chart segments, also across knot lines, ``h = S1 - S2`` changes from ``x`` to ``x + d`` by ``D1 d1 - D2 d2`` and
   an error of at most ``e (|D1 d1| + |D2 d2|)``. The planes of ``D1`` and ``D2`` are not parallel. So every ``y`` is ``L1 y - L2 y`` with
   ``Li y`` in the plane of ``Di``, and adding ``s |y| T`` to both, ``T`` along both planes, changes nothing. At each edge of a chart
   that a cell touches, ``s`` is large enough that no such step leaves the chart. Where ``h`` is not zero, the step for ``y = -t h`` with
   small ``t`` lowers ``|h|`` at the rate ``c = 1 - e (|L1| + |L2| + 2 s) > 0`` at least, over a way ``|Di di|`` of at most
   ``max|Li| + s``. By Ekeland's principle on the compact ``K`` there is a point with ``h = 0`` within ``r = (max|Li| + s)/c`` of ``(p, q)``,
   measured by ``max |Di di|``: a point where ``|h| + k |.|`` is least, with any ``k`` below ``c/(max|Li| + s)``, has ``h = 0``, as a step
   would lower the sum (the code takes ``c`` smaller by 1e-6). The margin is longer than ``r`` in both charts, so the way does not end at it. In space the point is within ``(1 + e) r`` of both.
2. *It is on the shared curves* (``_Joint.holds``). ``K`` is covered by boxes in which every common point within both charts is on a
   shared curve. They are the segments' boxes between their stations and somewhat past them (``Proof._over``), and own boxes around
   stations where these leave gaps (``Proof._station_boxes``).

So ``p`` and ``q`` are within ``(1 + e) r <= JOINT_BALL`` of a shared curve. The whole of each curve must be shared edges of the two faces,
so that is the contract for two faces. No trim is asked: surfaces that meet anywhere else in the rectangles are refused, also when
that is outside the faces.

*An edge on the one surface and a face on the other.* A point of the edge closer than 1 to the face is within the largest ``(1 + e) r``
of a shared curve, an edge of the face. The edge is farther than that from it (``_same_support_audit._apart``) but in departures from
shared vertices: the edge and the curve leave along a separating direction, strictly monotone, within ``JOINT_BALL``.

Everything is refused that is not certified. Work is charged as in ``_same_support_audit``. The boxes along a curve are made once in an
audit, whole, also for a pair with little budget left: their number depends on the curve's segments only. Each pair that uses them is
charged for them.
"""
from __future__ import annotations

from fractions import Fraction
import itertools
import math

import numpy as np

from .errors import GeometryError
from .nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
from .plane_nurbs import CURRENT_WORK, PlaneNurbsNotCertified
from .section_audit import _Curve, JOINT_BALL

_STEPS = 6                              # contractions of one part of a curve, at most
_ROOM = Fraction(1, 1 << 7)             # the certified boxes should hold so much of the charts around a station
_END_SIZES = 3, 5, 7, 9, 11, 13         # sizes, 2**-n of a polynomial piece, that are tried there
_SHORT, _FINE = 3., 1 / 32              # a distance from the curve, and an error of the flat cells, that need no improvement
_NESTED = 29, 18, 9, 3                  # parts of a segment at its stations, 2**-n of it, from which shorter ones are found


def _charge(boxes=500):
    """A proof in a box of the curve, also for what the audit remembers: the cost depends on the pair alone. It takes the time of
    some hundred of the boxes that are counted elsewhere."""
    work = CURRENT_WORK.get()
    if work is not None:
        work.boxes += boxes - 1
        if not work.take():
            raise PlaneNurbsNotCertified('the work of this pair is used up')


def is_shared(curve) -> bool:
    """Whether the audit knows the curve: stored with boxes that hold one graph each (the general route)."""
    return (isinstance(curve, NurbsSurfaceIntersectionCurve) and not curve.owner.closed
            and all(type(segment) is tuple and segment[:1] == ('generic',) for segment in curve.owner.segments))


def _fraction(value, bounds):
    low, high = (Fraction(bound) for bound in bounds)
    return (value - low) / (high - low)


def _outward(low, high):
    """The interval in the chart, as doubles."""
    from .nurbs_surface_intersection._intervals import float_down, float_up
    return max(0., float_down(low)), min(1., float_up(high))


class Proof:
    """What the audit reads from one proved owner: the boxes of its segments and its stations, for all edges on it."""

    def __init__(self, curve):
        from types import SimpleNamespace
        from .nurbs_surface_intersection._saved_curve import _Chain
        from .nurbs_surface_intersection._source import Limits
        curve._shape()                                                  # proves the owner, once in one operation
        self.owner = curve.owner
        chain = _Chain(curve.owner, Limits.read(SimpleNamespace(**dict(curve.qualification_values))), lambda: None)
        self.graphs, self.count = chain.graphs, chain.n
        self.regions = [witness.region for witness in chain.witnesses]  # in fractions of the knot spans
        self.free = [witness.free_coordinate for witness in chain.witnesses]
        self.forward = [segment[3] for segment in chain.segments]
        self.surfaces = tuple(source.rebuild() for source in (curve.owner.first_source, curve.owner.second_source))
        self.ranges = tuple(bounds for surface in self.surfaces for bounds in (surface.u_range, surface.v_range))
        self.nets = tuple(surface.exact_net() for surface in self.surfaces)
        self.stations = [self._station(chain, j) for j in range(self.count + 1)]
        self._tubes = {}

    def place(self):
        """A key from the geometry alone, to take curves in an order that does not depend on their numbers in the model."""
        surface = self.surfaces[0]
        return (surface.degree_u, surface.degree_v, surface.knots_u, surface.knots_v, surface.controls, surface.weights or (),
                self.stations[0])

    def _station(self, chain, j):
        """The station in knot coordinates, narrowed."""
        from .nurbs_surface_intersection._intervals import Interval
        from .nurbs_surface_intersection._section_points import contract
        coordinate, at, native, name = chain.keys[j]
        i = j - 1 + name
        box = chain.local(i, native)
        if any(high - low > Fraction(1, 1 << 44) for low, high in box):
            box = contract(self.graphs.pair(i), coordinate, Interval(box[coordinate][0]), box, 6)
            if box is None:
                raise GeometryError('a station of the curve is lost')
        return tuple((a + low * (b - a), a + high * (b - a)) for (low, high), (a, b) in zip(box, self.graphs.knots[i]))

    def free_interval(self, i, a, b):
        """The free coordinate, as a fraction of the segment's span, over the part ``[a, b]`` of segment ``i``."""
        k, (k0, k1) = self.free[i], self.graphs.knots[i][self.free[i]]
        first, last = self.stations[i][k], self.stations[i + 1][k]
        values = [p + t * (q - p) for t in (a, b) for p, q in zip(first, last)]
        low, high = ((value - k0) / (k1 - k0) for value in (min(values), max(values)))
        return max(low, self.regions[i][k][0]), min(high, self.regions[i][k][1])

    def tube(self, i, low, high):
        """A box, in fractions of the knot spans, that holds the graph of segment ``i`` for free coordinates in ``[low, high]``."""
        _charge()
        return self._tube(i, low, high)

    def _tube(self, i, low, high):
        from .nurbs_surface_intersection._intervals import Interval
        from .nurbs_surface_intersection._section_points import contract
        key = i, low, high
        if key not in self._tubes:
            made, free = self._around(i, low, high), self.free[i]
            size = max(b - a for k, (a, b) in enumerate(made) if k != free)
            for _ in range(_STEPS):
                made = contract(self.graphs.pair(i), free, Interval(low, high), made, 1)
                if made is None:
                    raise GeometryError('a part of the curve is lost')
                last, size = size, max(b - a for k, (a, b) in enumerate(made) if k != free)
                if 2 * size > last or size < Fraction(1, 1 << 46):
                    break
            self._tubes[key] = made
        return self._tubes[key]

    def _around(self, i, low, high):
        """A box that holds the part of the graph: at a station that of the next longer part there, one of a fixed row, else all."""
        free, (k0, k1) = self.free[i], self.graphs.knots[i][self.free[i]]
        ends = [tuple((value - k0) / (k1 - k0) for value in self.stations[j][free]) for j in (i, i + 1)]
        ends.sort()
        length = ends[1][1] - ends[0][0]
        for power in _NESTED:
            step = length / (1 << power)
            for part in ((ends[0][0], ends[0][0] + step), (ends[1][1] - step, ends[1][1])):
                if part[0] <= low and high <= part[1] and part != (low, high):
                    return self._tube(i, *part)
        return self.regions[i]

    def _over(self, i, j):
        """How far segment ``i``'s box is certified past its station ``j``, as a value of its free coordinate: up to there every common
        point of the surfaces in the box and in both charts is still on the curve.

        At a joint the graph's arc past the station lies in the next segment's box. There it is a part of that segment's one graph; it
        starts at their common station, goes on as the curve does (``_Chain.continues``) and ends before the next station. At an end of
        the curve, where it meets an edge of a chart, the graph's coordinate there is strictly monotone and leaves the chart; so it
        does at a knot line, for this segment's part of the surfaces."""
        from .nurbs_surface_intersection._section_points import cofactors
        free, knots = self.free[i], self.graphs.knots
        up = (j > i) == (self.forward[i] > 0)
        k0, k1 = knots[i][free]
        near, far = ((value - k0) / (k1 - k0) for value in self.stations[j][free])
        stop, limit = (near, self.regions[i][free][1]) if up else (far, self.regions[i][free][0])
        other = i + 1 if j > i else i - 1
        following = other if 0 <= other < self.count and knots[other] == knots[i] else None
        for part in (1, 2, 4, 8, 16, 32):
            end = stop + (limit - stop) / part
            if end <= far if up else end >= near:
                break
            tube = self.tube(i, *sorted((stop, end)))
            rates = cofactors(self.graphs.pair(i), tube)
            if not rates[free].excludes_zero():
                continue
            tube = list(tube)
            for k, ((low, high), (a, b)) in enumerate(zip(self.stations[j], knots[i])):
                if k != free and rates[k].excludes_zero():              # monotone: the arc does not pass the station's value
                    if ((rates[k].lo > 0) == (rates[free].lo > 0)) == up:
                        tube[k] = max(tube[k][0], (low - a) / (b - a)), tube[k][1]
                    else:
                        tube[k] = tube[k][0], min(tube[k][1], (high - a) / (b - a))
            if following is not None:
                axis, box = self.free[other], self.regions[other]
                last = self.stations[j + 1 if j > i else j - 1][axis]
                l0, l1 = knots[other][axis]
                ahead = (j > i) == (self.forward[other] > 0)
                passed = (last[0] - l0) / (l1 - l0) >= tube[axis][1] if ahead else (last[1] - l0) / (l1 - l0) <= tube[axis][0]
                if passed and all(c <= a and b <= d for (a, b), (c, d) in zip(tube, box)):
                    return end
                continue
            for k, ((low, high), span, bounds) in enumerate(zip(self.stations[j], knots[i], self.ranges)):
                if k == free or low != high or not rates[k].excludes_zero():
                    continue
                rising = ((rates[k].lo > 0) == (rates[free].lo > 0)) == up
                if rising and low in (span[1], bounds[1]) or not rising and low in (span[0], bounds[0]):
                    return end
        return stop

    def valid(self):
        """For each segment a box in fractions of the two charts (``None``: open) where every common point of the surfaces is on the curve."""
        if 'valid' not in self._tubes:
            from .section_audit import Work, _charging
            own = Work(1 << 62)
            with _charging(own):                                        # all of it, whatever is left for the pair at hand
                self._tubes['valid'] = self._valid(), own
        boxes, own = self._tubes['valid']
        _charge(own.boxes // 5)                                         # these proofs are quicker: few steps in boxes that are there
        return boxes

    def _valid(self):
        boxes = []
        for i in range(self.count):
            free, box = self.free[i], list(self.regions[i])
            box[free] = tuple(sorted((self._over(i, i), self._over(i, i + 1))))
            made = []
            for (low, high), (a, b), (start, end) in zip(box, self.graphs.knots[i], self.ranges):
                low, high = a + low * (b - a), a + high * (b - a)
                made.append((None if low <= start else _fraction(low, (start, end)),
                             None if high >= end else _fraction(high, (start, end))))
            boxes.append(tuple(made))
        for j in range(self.count + 1):
            around = tuple((max(Fraction(0), low - _ROOM), min(Fraction(1), high + _ROOM))
                           for low, high in self._in_charts(self.stations[j]))
            if not covered(around, boxes):
                boxes += self._station_boxes(j)
        return boxes

    def _in_charts(self, box):
        return tuple((_fraction(low, bounds), _fraction(high, bounds)) for (low, high), bounds in zip(box, self.ranges))

    def _station_boxes(self, j):
        """Boxes at a station, for each of the surfaces' polynomial pieces that touch it, with the claim of ``valid``.

        In a box around the station the two pieces meet in one graph. The certificate has the other three coordinates strictly inside
        the box for every value of the free one, so the graph leaves the box at the two ends of the free interval only. A way along it
        from the station is the curve, where the curve has a segment in that piece. The curve then stays the graph up to the end of the
        box: no other end of the curve is in the box, and it does not leave the piece. For the box passes a knot line only if the box of
        the station touches it, and then that coordinate is strictly monotone. Every other way leaves a chart, or the piece, at the station: a coordinate
        that is at an edge there is strictly monotone."""
        from .nurbs_surface_intersection._certificate import _Pair, certify_prepared
        from .nurbs_surface_intersection._intervals import Interval
        from .nurbs_surface_intersection._section_points import cofactors
        graphs, station = self.graphs, self.stations[j]
        ends = [self._in_charts(self.stations[end]) for end in (0, self.count) if end != j]
        lines = (*graphs.first.spans, *graphs.second.spans)
        if any((line[0][0], line[-1][1]) != tuple(map(Fraction, bounds)) for line, bounds in zip(lines, self.ranges)):
            return []                                                   # an edge of a chart inside a polynomial piece
        beside = {way: (i, tuple(line.index(knots) for line, knots in zip(lines, graphs.knots[i])))
                  for way, i in ((1, j), (-1, j - 1)) if 0 <= i < self.count}
        choices = [[k for k, (a, b) in enumerate(line) if a <= low and high <= b] for line, (low, high) in zip(lines, station)]
        made = []
        for spans in itertools.product(*choices):
            knots = [line[k] for line, k in zip(lines, spans)]
            pair = _Pair.from_pieces(graphs.first.piece(*spans[:2]), graphs.second.piece(*spans[2:]))
            place = [((low - a) / (b - a), (high - a) / (b - a)) for (low, high), (a, b) in zip(station, knots)]
            # the graph is the least steep over the coordinate that changes the fastest there
            speeds = cofactors(pair, tuple(place))
            free = max(range(4), key=lambda k: abs(float(speeds[k].lo + speeds[k].hi)))
            if not speeds[free].excludes_zero():
                continue
            ways = [1, -1]                                              # of the free coordinate, that are not the curve
            for way, (i, own) in beside.items():
                old = speeds[self.free[i]]
                along = way * self.forward[i] * (1 if (old.lo > 0) == (speeds[free].lo > 0) else -1)
                if spans == own and old.excludes_zero() and along in ways:
                    ways.remove(along)
            for power in _END_SIZES:
                size = Fraction(1, 1 << power)
                box = [(low - size / 2, high + size / 2) if k == free else (low - size, high + size) for k, (low, high) in enumerate(place)]
                if any((low < 0 and a > bounds[0] and at[0] > 0) or (high > 1 and b < bounds[1] and at[1] < 1)
                       for (low, high), at, (a, b), bounds in zip(box, place, knots, self.ranges)):
                    continue                                            # the box passes a knot line that is not at the station
                there = self._in_charts([(a + low * (b - a), a + high * (b - a)) for (low, high), (a, b) in zip(box, knots)])
                if any(all(low <= y and x <= high for (low, high), (x, y) in zip(there, end)) for end in ends):
                    continue                                            # it meets the box of an end of the curve
                _charge()
                view = pair.anchored(tuple(box))
                if not certify_prepared(view, knots, free, [Interval(*box[k]) for k in range(4) if k != free],
                                        Interval(*box[free])).certified:
                    continue
                rates = cofactors(view, tuple(box))
                if not rates[free].excludes_zero():
                    continue

                def leaves(way):
                    # along the graph with the free coordinate rising (1) or falling (-1)
                    return any(rates[k].excludes_zero() and at[0] == at[1] and at[0] == (
                        1 if ((rates[k].lo > 0) == (rates[free].lo > 0)) == (way > 0) else 0) for k, at in enumerate(place))
                if any(at[0] <= 0 <= at[1] or at[0] <= 1 <= at[1] for k, at in enumerate(place) if not rates[k].excludes_zero()):
                    continue                                            # the curve might come back to an edge of the piece
                if all(map(leaves, ways)):
                    made.append(tuple((max(low, x) if max(low, x) > 0 else None, min(high, y) if min(high, y) < 1 else None)
                                      for (low, high), (x, y) in zip(there, self._in_charts(knots))))
                    break
        return made

    def charts(self, i, box):
        """The box in fractions of the two charts, clipped to them, as doubles: the curve does not leave them."""
        made = []
        for (low, high), (a, b), bounds in zip(box, self.graphs.knots[i], self.ranges):
            ends = sorted(_fraction(a + x * (b - a), bounds) for x in (low, high))
            made.append(_outward(*ends))
        return tuple(made)

    def direction(self, i, box):
        """The curve's direction over the box in fractions of the two charts, per unit of the segment's parameter: four intervals."""
        from .nurbs_surface_intersection._section_points import cofactors
        key = i, box
        if key not in self._tubes:
            free, knots = self.free[i], self.graphs.knots[i]
            rates = cofactors(self.graphs.pair(i), box)
            if not rates[free].excludes_zero():
                raise GeometryError('the direction of the curve is not certified')
            first, last = self.stations[i][free], self.stations[i + 1][free]
            along = sorted((last[0] - first[1], last[1] - first[0]))    # one sign: the stations are in order
            made = []
            for k, (rate, (a, b), (low, high)) in enumerate(zip(rates, knots, self.ranges)):
                scale = Fraction(b - a) / (Fraction(high) - Fraction(low)) / (knots[free][1] - knots[free][0])
                values = [scale * x / y * z for x in (rate.lo, rate.hi) for y in (rates[free].lo, rates[free].hi) for z in along]
                made.append((min(values), max(values)))
            self._tubes[key] = tuple(made)
        return self._tubes[key]


def _rates_along(surface, chart_box, w):
    """Ranges of ``W**2 (w . S_u)`` and ``W**2 (w . S_v)`` over the chart rectangle, per unit of the chart; ``W`` is the weight."""
    from .branch_predicates import _derivative_ranges, _multiply, _patches, _range, _rect, _subtract
    zero = Fraction(0)
    values = _patches(surface, tuple(Fraction(value) for value in w), zero)
    weights = _patches(surface, (zero,) * 3, Fraction(-1))
    ranges = [tuple(Fraction(v) for v in bounds) for bounds in (surface.u_range, surface.v_range)]
    spans = [sorted(low + Fraction(c) * (high - low) for c in part) for part, (low, high) in zip(chart_box, ranges)]
    found = [], []
    for value, weight in zip(values, weights):
        own = [(max(span[0], patch[0]), min(span[1], patch[1])) for span, patch in zip(spans, (value.u_range, value.v_range))]
        if any(low > high for low, high in own):
            continue
        # a rectangle without width gives no derivative: take a little more of the patch
        for axis, patch in enumerate((value.u_range, value.v_range)):
            low, high = own[axis]
            least = (patch[1] - patch[0]) / (1 << 30)
            if high - low < least:
                own[axis] = (max(patch[0], low - least), min(patch[1], high + least))
        parts = [_rect(each.coefficients, each.u_range, each.v_range, *own) for each in (value, weight)]
        slopes = [_derivative_ranges(part, own[0][1] - own[0][0], own[1][1] - own[1][0]) for part in parts]
        for axis in (0, 1):
            total = _subtract(_multiply(slopes[0][axis], _range(parts[1])), _multiply(_range(parts[0]), slopes[1][axis]))
            scale = ranges[axis][1] - ranges[axis][0]
            found[axis].append(tuple(sorted(scale * x for x in total)))
    return [(min(low for low, _ in rows), max(high for _, high in rows)) for rows in found]


class SharedCurve(_Curve):
    """An edge on a proved owner, with the questions that the audit asks of a curve. Its parameter runs evenly over the owner's segments,
    and in each evenly over the free coordinate between the stations; only the audit uses it."""

    def __init__(self, model, edge_id, proof):
        super().__init__(model, edge_id)
        self.proof = proof
        self.ends = tuple(Fraction(value) * proof.count for value in self.curve.domain)

    def parts(self, a, b):
        """``(segment, box)`` for the pieces of ``[a, b]``."""
        first, last = self.ends
        low, high = sorted(first + Fraction(t) * (last - first) for t in (a, b))
        for i in range(self.proof.count):
            start, end = max(low, Fraction(i)), min(high, Fraction(i + 1))
            if start < end or start == end and (low == high):
                yield i, self.proof.tube(i, *self.proof.free_interval(i, start - i, end - i))

    def charts(self, a, b, support):
        """The chart rectangle of ``[a, b]`` on the first (0) or second (1) surface."""
        boxes = [self.proof.charts(i, box)[2 * support:2 * support + 2] for i, box in self.parts(a, b)]
        return tuple((min(box[k][0] for box in boxes), max(box[k][1] for box in boxes)) for k in (0, 1))

    def support(self, surface):
        return next((k for k, own in enumerate(self.proof.surfaces) if own is surface or own == surface), None)

    def box(self, a, b):
        from ._audit_memory import patch_box
        lows, highs = [], []
        for i, box in self.parts(a, b):
            charts = self.proof.charts(i, box)
            one, two = (patch_box(surface, charts[2 * k:2 * k + 2], self.proof.nets[k])
                        for k, surface in enumerate(self.proof.surfaces))
            lows.append([max(p, q) for p, q in zip(one[0], two[0])])    # the curve is on both surfaces
            highs.append([min(p, q) for p, q in zip(one[1], two[1])])
        return [min(values) for values in zip(*lows)], [max(values) for values in zip(*highs)]

    def monotone(self, a, b, w):
        from .branch_predicates import _multiply
        turn, sign = 1 if self.ends[0] < self.ends[1] else -1, None
        for i, box in self.parts(a, b):
            charts, rates = self.proof.charts(i, box), self.proof.direction(i, box)
            here = None
            for k, surface in enumerate(self.proof.surfaces):
                along = _rates_along(surface, charts[2 * k:2 * k + 2], w)
                terms = [_multiply(rate, value) for rate, value in zip(rates[2 * k:2 * k + 2], along)]
                low, high = (sum(term[side] for term in terms) for side in (0, 1))
                if low > 0 or high < 0:
                    here = turn if low > 0 else -turn
                    break
            if here is None or sign is not None and here != sign:
                return None
            sign = here
        return sign

    def length(self) -> float:
        """A bound of the curve's length from above: the greatest speed on the first surface, segment by segment."""
        surface = self.proof.surfaces[0]
        least = min(point[3] for row in self.proof.nets[0] for point in row) ** 2
        total = 0.
        for i in range(self.proof.count):
            low, high = sorted(self.ends)
            low, high = max(low, Fraction(i)), min(high, Fraction(i + 1))
            if low >= high:
                continue
            box = self.proof.tube(i, *self.proof.free_interval(i, low - i, high - i))
            charts, rates = self.proof.charts(i, box), self.proof.direction(i, box)
            speeds = []
            for axis in range(3):
                along = _rates_along(surface, charts[:2], [int(axis == k) for k in range(3)])
                speeds.append(float(sum(max(map(abs, rate)) * max(map(abs, value)) for rate, value in zip(rates, along)) / least))
            total += float(high - low) * math.hypot(*speeds)
        return total * (1 + 1e-12)

    def stretch(self, a, b, at_start, x, w, limit, side):
        """``section_audit._stretch_box``: the cut is looked for from the direction at the joint, as each box is slow."""
        from .section_audit import _offsets
        joint, far = (a, b) if at_start else (b, a)
        rate = abs(float(np.dot(self.tangent(joint), [float(value) for value in w])))
        step = 1.01 * float(limit) / rate if rate > 0. else math.inf
        for _ in range(4):
            if not step < abs(far - joint):
                return self.box(a, b)
            end = joint + step if at_start else joint - step
            low, high = _offsets(self.box(end, end), w, x)
            if (low > limit) if side > 0 else (high < -limit):
                return self.box(min(joint, end), max(joint, end))
            step *= 2.
        return self.box(a, b)

    def _middle(self, t):
        i, box = next(iter(self.parts(t, t)))
        return i, box, [(low + high) / 2 for low, high in self.proof.charts(i, box)[:2]]

    def point(self, t):
        return np.asarray([float(v) for v in self.proof.surfaces[0].exact_point(*map(Fraction, self._middle(t)[2]))])

    def tangent(self, t):
        i, box, uv = self._middle(t)
        rates = [float(low + high) / 2 for low, high in self.proof.direction(i, box)[:2]]
        s_u, s_v = self.proof.surfaces[0].derivatives_many(np.asarray([uv]))
        return (s_u[0] * rates[0] + s_v[0] * rates[1]) * float(self.ends[1] - self.ends[0])


def curve_bounds(model, edge_id, memory):
    """The lowest and highest corner of a box that holds the curve between two NURBS surfaces."""
    curve = shared_curve(model, edge_id, memory)
    return model.edges[edge_id].curve.bounds() if curve is None else curve.box(0., 1.)


def face_bounds(model, face, work):
    """The box of the patch over the trims' chart rectangle; ``None`` when a trim is not one the audit knows."""
    from ._audit_memory import patch_box
    from .section_audit import _charging, _face_chart_box
    known = work.memory.setdefault('face bounds', {})
    if face.id not in known:
        box = None
        if known_faces(model, face):
            with _charging(work):
                box = patch_box(face.surface, _face_chart_box(model, face), face.surface.exact_net())
        known[face.id] = box                                            # not when the work ran out
    return known[face.id]


def vertex_edge(model, vertex_id, edge_id, tolerance, length, work):
    """``True`` when the vertex is certainly farther from the whole curve than the audit's tolerance for the pair."""
    from .section_audit import _charging, _definitely_close
    point, edge = model.vertex_position(vertex_id), model.edges[edge_id]
    if any(_definitely_close(point, model.vertex_position(end), tolerance.effective_length(length)) for end in (edge.start, edge.end)):
        return None
    try:
        with _charging(work):
            curve = shared_curve(model, edge_id, work.memory)
            pending = [] if curve is None else [(0., 1.)]
            if not pending:
                return None
            while pending:
                a, b = pending.pop()
                lower, upper = curve.box(a, b)
                gap, reach = (math.hypot(*(max(f(float(x), float(low), float(high))) for x, low, high in zip(point, lower, upper)))
                              for f in (lambda x, low, high: (low - x, x - high, 0.), lambda x, low, high: (x - low, high - x)))
                if gap * (1 - 1e-12) > tolerance.effective_length(max(length, reach)):
                    continue
                middle = (a + b) / 2
                if b - a < 2. ** -40 or reach < tolerance.effective_length(length):
                    return None
                pending += [(a, middle), (middle, b)]
            return True
    except (PlaneNurbsNotCertified, GeometryError):
        return None


def known_faces(model, *faces) -> bool:
    """Whether every edge on the faces that lies on two NURBS surfaces is one the audit knows, on a face that main checks in its chart."""
    from .nurbs_intersection_faces import has_intersection_edges, is_curve_trimmed_face
    return all(not has_intersection_edges(model, face) or is_curve_trimmed_face(model, face) and all(
        is_shared(curve) for loop in (face.loop,) + tuple(face.holes) for item in loop
        for curve in (model.edges[item.edge].curve,) if isinstance(curve, NurbsSurfaceIntersectionCurve)) for face in faces)


def curve_of(model, edge_id, memory):
    """``section_audit._curve_of``, and the shared curves. Only rules that name this function meet them."""
    from .section_audit import _curve_of
    return _curve_of(model, edge_id) or shared_curve(model, edge_id, memory)


def ends_coincide(first, second, tolerance) -> bool:
    """Whether two edges have different vertices at one place: refused at once, as the boxes at such an end are slow and hardly ever
    decide. Only for pairs that were never decided before: with a shared curve, or of segments on two surfaces."""
    from .section_audit import _definitely_close
    return any(p != q and _definitely_close(first.model.vertices[p].position, second.model.vertices[q].position, tolerance)
               for p in (first.start, first.end) for q in (second.start, second.end))


def face_loops(model, face, memory):
    """The loops of a face with shared curves in its chart, and their tolerance, as its own check prepares them."""
    from .nurbs_curve_faces import _face_tolerance, _prepare_loops, _require_plain_structure, _Work
    known = memory.setdefault('loops', {})
    if face.id not in known:
        loops = (tuple(face.loop), *map(tuple, face.holes))
        tolerance = _face_tolerance(model, face.surface, _require_plain_structure(model, face, loops))
        known[face.id] = _prepare_loops(model, face, loops, _Work(), tolerance), tolerance
    return known[face.id]


def shared_curve(model, edge_id, memory) -> SharedCurve | None:
    """The edge as a ``SharedCurve``, one proof for each owner; ``memory``: that of the audit, or ``None``."""
    curve = model.edges[edge_id].curve
    if not is_shared(curve):
        return None
    memory = {} if memory is None else memory
    known = memory.setdefault('shared', {})
    if edge_id not in known:
        key = curve.owner, curve.tolerance_values, curve.qualification_values
        proofs = memory.setdefault('proofs', [])
        proof = next((made for own, made in proofs if own == key), None)
        if proof is None:
            proof = Proof(curve)
            proofs.append((key, proof))
        known[edge_id] = SharedCurve(model, edge_id, proof)
    return known[edge_id]


# ------------------------------------------------------------------ two surfaces that share a curve


def covered(box, boxes, depth=6) -> bool:
    """Whether closed boxes (``None``: open) together cover a box, by cutting off what one of them holds up to one coordinate."""
    near = [own for own in boxes if all((low is None or low <= b) and (high is None or a <= high) for (a, b), (low, high) in zip(box, own))]
    for own in near:
        beyond = [(k, side) for k, ((a, b), (low, high)) in enumerate(zip(box, own))
                  for side in ((0,) if low is not None and a < low else ()) + ((1,) if high is not None and b > high else ())]
        if not beyond:
            return True
        if depth and len(beyond) == 1:
            (k, side), = beyond
            a, b = box[k]
            rest = (own[k][1], b) if side else (a, own[k][0])
            if rest != (a, b) and covered((*box[:k], rest, *box[k + 1:]), near, depth - 1):
                return True
    return False


class _Joint:
    """The boxes in which every common point of the two surfaces is a point of the shared curves, for one or more proofs. The
    coordinates are those of the first proof's surfaces, in fractions of their charts."""

    def __init__(self, proofs):
        self.surfaces, self.boxes = proofs[0].surfaces, []
        for proof in proofs:
            same = proof is proofs[0] or proof.surfaces[0] == self.surfaces[0]
            for box in proof.valid():
                self.boxes.append(box if same else box[2:] + box[:2])

    def holds(self, box) -> bool:
        """Whether every common point of the surfaces in the box, within both charts, is certainly on the shared curves."""
        return covered(box, self.boxes)


def _common_point(one, two, touched, margin):
    """How far from two points closer than one tolerance a true common point of the surfaces is, at most, in tolerances, and whether
    the surfaces are nearly flat on the cells; ``None``: not certified. The rule is in the module's text.

    ``one``, ``two``: the columns of ``_Cells.columns`` on the two cells; ``touched``: ``(coordinate, 1 or -1)`` for the ends of
    the cells at an edge of a chart, with the direction inwards; ``margin``: tolerances for each unit of the cells' margin."""
    frames, errors = [], []
    for columns in (one, two):
        matrix = np.array([column[0] for column in columns]).T
        cosine = abs(float(matrix[:, 0] @ matrix[:, 1])) / (columns[0][1] * columns[1][1]) + 1e-12
        if cosine >= 1.:
            return None
        errors.append(math.sqrt(sum((spread / length) ** 2 for _middle, length, spread in columns) / (1 - cosine)))
        frames.append(matrix)
    error = max(errors) * (1 + 1e-9) + 1e-9
    if error >= .5:
        return None
    normals = [np.cross(matrix[:, 0], matrix[:, 1]) for matrix in frames]
    normals = [normal / np.linalg.norm(normal) for normal in normals]
    along = np.cross(*normals)
    sine = float(np.linalg.norm(along))
    if not sine > 1e-3:
        return None
    along /= sine
    across = [np.cross(along, normal) for normal in normals]
    half = np.outer(along, along) / 2
    # y = first @ y - second @ y, each part in the plane of its surface
    first = half + np.outer(across[0], normals[1]) / float(across[0] @ normals[1])
    second = -half - np.outer(across[1], normals[0]) / float(across[1] @ normals[0])
    if float(np.max(np.abs(first - second - np.eye(3)))) > 1e-10:
        return None
    steps = [float(np.linalg.norm(step, 2)) for step in (first, second)]
    inverses = [np.linalg.pinv(matrix) for matrix in frames]
    if any(float(np.max(np.abs(inverse @ matrix - np.eye(2)))) > 1e-9 for inverse, matrix in zip(inverses, frames)):
        return None
    needs = []
    for coordinate, inwards in touched:
        row = inverses[coordinate // 2][coordinate % 2] * inwards
        needs.append((float(row @ along), float(np.linalg.norm(row @ (first, second)[coordinate // 2])), float(np.linalg.norm(row))))
    shift = 0.
    if needs:
        sign = next((sign for sign in (1, -1) if all(sign * rise > 1e-3 * size for rise, _against, size in needs)), None)
        if sign is None:
            return None
        shift = max((against + 1e-9 * size) / (sign * rise) for rise, against, size in needs) * (1 + 1e-9)
    gain = 1 - error * (sum(steps) + 2 * shift) - 1e-6
    if not gain > 0:
        return None
    way = (max(steps) + shift) / gain * (1 + 1e-9)
    if any(float(np.linalg.norm(row)) * way * (1 + 1e-9) >= margin for inverse in inverses for row in inverse):
        return None                                                     # the way might leave the margin of a cell
    return (1 + error) * way, error <= _FINE


def _surfaces_meet(joint, regions, tolerance, cells, work):
    """The largest distance, in tolerances, of two points of the surfaces closer than the tolerance from the shared curves, over the
    chart rectangles ``regions``; ``None``: not certified to be at most ``JOINT_BALL``."""
    centre = np.array([float(a - b) for a, b in zip(cells[0].centre, cells[1].centre)])
    sizes = [hull and float(np.linalg.norm(hull[1] - hull[0])) for hull in (own.hull(((0., 1.), (0., 1.))) for own in cells)]
    if not all(sizes):
        return None
    slack = 1e-15 * (float(np.linalg.norm(centre)) + sum(sizes))
    margin = 2. ** max(-20, math.ceil(math.log2(32 * tolerance / min(sizes))))
    if margin > 2. ** -6:
        return None
    known, worst = ({}, {}), 0.

    def columns(k, box):
        if box not in known[k]:
            known[k][box] = cells[k].columns(box)
        return known[k][box]
    pending = [(*regions, 0)]
    while pending:
        first, second, level = pending.pop()
        if not work.take():
            return None
        one, two = cells[0].hull(first), cells[1].hull(second)
        if one is None or two is None:
            return None
        gap = np.maximum(0., np.maximum(one[0] + centre - two[1], two[0] - one[1] - centre))
        if float(np.linalg.norm(gap)) * (1 - 1e-12) - slack > tolerance:
            continue
        wide = [tuple((max(0., low - margin), min(1., high + margin)) for low, high in box) for box in (first, second)]
        whole = (*wide[0], *wide[1])
        if joint.holds(whole):
            parts = columns(0, wide[0]), columns(1, wide[1])
            if None not in parts:
                touched = [(k, side) for k, box in enumerate(whole) for side, end in ((1, 0.), (-1, 1.)) if end in box]
                distance, fine = _common_point(*parts, touched, margin / tolerance) or (math.inf, True)
                if distance <= JOINT_BALL and (fine or distance <= _SHORT):     # smaller cells may give a better bound
                    worst = max(worst, distance)
                    continue
        lengths = [size for own, box in zip(cells, (first, second)) for size in own.lengths(box)]
        axis = max(range(4), key=lengths.__getitem__)
        if level >= 4 * work.max_depth or lengths[axis] < tolerance / 16:
            return None
        work.subdivisions += 1
        low, high = (*first, *second)[axis]
        middle = (low + high) / 2
        for part in ((low, middle), (middle, high)):
            box = [*first, *second]
            box[axis] = part
            pending.append((tuple(box[:2]), tuple(box[2:]), level + 1))
    return worst


def _joint_curves(model, face, surface, work, edges=None):
    """The shared curves between a face's surface and another one among the face's edges, or among those of them that are in ``edges``,
    when they are the whole of their owners. In an order of their geometry: where the loop starts and the numbers do not matter."""
    found, spans = [], {}
    for loop in (face.loop,) + tuple(face.holes):
        for item in loop:
            curve = None if edges is not None and item.edge not in edges else shared_curve(model, item.edge, work.memory)
            if curve is None:
                continue
            mine = curve.support(face.surface)
            if mine is None or curve.proof.surfaces[1 - mine] != surface:
                continue
            found.append((item.edge, curve))
            spans.setdefault(id(curve.proof), []).append(tuple(sorted(curve.ends)))
    for _edge, curve in found:
        reach = Fraction(0)
        for low, high in sorted(spans[id(curve.proof)]):
            if low > reach:
                return []
            reach = max(reach, high)
        if reach < curve.proof.count:
            return []                                                   # a part of the curve is no such edge
    return sorted(found, key=lambda item: (item[1].proof.place(), sorted(item[1].ends)))


def _near_the_joint(curves, face, box, tolerance, work):
    """``_surfaces_meet`` for the face's surface and the other one of the curves, of which the chart rectangle ``box`` is asked."""
    from ._audit_memory import remembered
    from ._same_support_audit import _cells, widened
    from .section_audit import _face_chart_box
    proofs = []
    for _edge, curve in curves:                                         # not in the order in which they were remembered
        if curve.proof not in proofs:
            proofs.append(curve.proof)
    order = [made for _key, made in work.memory['proofs']]
    surfaces, numbers = proofs[0].surfaces, tuple(map(order.index, proofs))
    made = [_cells(surface, work)[0] for surface in surfaces]
    whole = ((0., 1.), (0., 1.))
    own = widened(box), widened(_face_chart_box(curves[0][1].model, face))
    if surfaces[0] == face.surface:
        own = own[::-1]
    for regions in dict.fromkeys(((whole, whole), own)):
        worst = remembered(work, ('surfaces', numbers, regions, float(tolerance)),
                           lambda known, regions=regions: _surfaces_meet(_Joint(proofs), regions, float(tolerance), made, known))
        if worst is not None:
            return worst
    return None


def faces_clean(model, first, second, tolerance, work) -> bool:
    """Two faces on two surfaces: points closer than the tolerance are within ``JOINT_BALL`` tolerances of a shared curve. Curves that
    are edges of one of the faces only are no joint: there the surfaces must be apart as anywhere else."""
    from .section_audit import _face_chart_box
    if not known_faces(model, first, second):
        return False
    if work.memory is None:
        work.memory = {}
    edges = [{item.edge for loop in (face.loop,) + tuple(face.holes) for item in loop} for face in (first, second)]
    curves = _joint_curves(model, second, first.surface, work, edges[0] & edges[1])
    if not curves:
        return False
    return _near_the_joint(curves, second, _face_chart_box(model, first), tolerance, work) is not None


def edge_face_clean(model, edge_id, face, tolerance, work) -> bool:
    """An edge, and no edge of the face, against a face with shared curves among its edges.

    On the face's own surface the rule is that of ``_same_support_audit``. On the other surface of the shared curves, a point of the
    edge closer than the tolerance to the face is within ``worst`` tolerances of one of these curves. Farther than that the edge is
    from them, but in its certified departures from shared vertices, within ``JOINT_BALL`` tolerances."""
    from . import _same_support_audit as pieces
    if not known_faces(model, face):
        return False
    if work.memory is None:
        work.memory = {}
    curve = curve_of(model, edge_id, work.memory)
    if curve is None:
        return False
    if (curve.support(face.surface) is not None if isinstance(curve, SharedCurve)
            else getattr(curve, 'surface', None) == face.surface):
        return pieces.edge_face_clean(model, edge_id, face, tolerance, work)
    surface = getattr(curve, 'surface', None)
    if surface is None or type(curve).__name__ != '_ChartSegment':
        return False
    curves = _joint_curves(model, face, surface, work)
    if not curves:
        return False
    worst = _near_the_joint(curves, face, curve.chart_box(0., 1.), tolerance, work)
    if worst is None:
        return False
    unit = Fraction(float(tolerance))
    near = Fraction(worst) * unit
    return all(pieces._apart(model, edge_id, other, near, JOINT_BALL * unit, work) for other, _curve in curves)
