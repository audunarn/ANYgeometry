"""A saved general-route curve proves itself from its own data.

The stored segments are read as claims about the two surfaces, not as a record
of what an engine did: in this box the surfaces meet in ONE graph over this
coordinate, and this box holds the station. ``prove`` checks the claims and
that the segments make one complete curve, from edge to edge or closed. No
query runs, so a changed subdivision does not make a saved curve unreadable.

It does NOT prove that the surfaces have no other common curve. The returned
record therefore carries no certified status and no complete cover. An
operation that needs every common curve runs the query.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ._atlas import _Surface, _free_order
from ._certificate import _Pair, certify_prepared
from ._continuation import Graphs
from ._intervals import Interval
from ._records import CoverWitness, GenericArc, SectionRoot
from ._section_points import cofactors, contract, meets_both
from ._source import (NurbsSurfaceIntersectionIntegrityError as Integrity,
                      NurbsSurfaceIntersectionRefused as Refused, WorkCounters)

MAX_BITS = 4096
MESSAGE = ("this saved intersection curve cannot be proved from its own data ({}); "
           "compute the intersection again")
_SPLITS = 6             # halvings of one segment box along its free coordinate
_HALVINGS = 10          # halvings of a piece that may touch an edge


class _Unproved(Exception):
    """One claim does not hold or is not decided. Never leaves this module."""


def _need(condition, reason):
    if not condition:
        raise _Unproved(reason)


@dataclass(frozen=True, slots=True)
class _Witnesses:
    witnesses: tuple


@dataclass(frozen=True, slots=True)
class _Component:
    closed: bool
    root_ids: tuple
    arcs: tuple


@dataclass(frozen=True, slots=True)
class ProvedCurve:
    """One proved curve in the shape that the evaluation code reads. Not a query result."""
    first_source: object
    second_source: object
    atlas: object
    roots: tuple
    components: tuple
    algorithm: str = "generic-atlas"
    status: object = None               # no statement about other curves
    cover_complete: bool = False
    structural: object = None


# ---- reading ---------------------------------------------------------------------------------------------------


def _number(value):
    _need(type(value) in (int, Fraction), "a value is not a fraction")
    value = Fraction(value)
    _need(value.numerator.bit_length() <= MAX_BITS and value.denominator.bit_length() <= MAX_BITS,
          "a fraction is longer than 4096 bits")
    return value


def _pairs(value):
    _need(type(value) is tuple and len(value) == 4 and all(type(x) is tuple and len(x) == 2 for x in value),
          "a box does not have four intervals")
    made = tuple((_number(low), _number(high)) for low, high in value)
    _need(all(low <= high for low, high in made), "an interval is reversed")
    return made


def _station(value, length):
    _need(type(value) is tuple and len(value) == length and value[0] == "graph-section",
          "a station is malformed")
    _need(type(value[1]) is int and 0 <= value[1] < 4, "a station has no coordinate")
    coordinate, at, native = value[1], _number(value[2]), _pairs(value[3])
    _need(native[coordinate] == (at, at), "a station's box differs from its value")
    if length == 5:
        _need(type(value[4]) is int and value[4] in (0, 1), "a station does not name its segment")
    return (coordinate, at, native)+value[4:]


def _segments(segments, length=5):
    made = []
    for segment in segments:
        _need(type(segment) is tuple and len(segment) == 6 and segment[0] == "generic", "a segment is malformed")
        _, knots, region, free, direction, ends = segment
        knots, region = _pairs(knots), _pairs(region)
        _need(all(low < high for low, high in knots), "a knot span is empty")
        _need(type(free) is int and 0 <= free < 4, "a segment has no free coordinate")
        _need(region[free][0] < region[free][1], "a segment's free interval is empty")
        _need(type(direction) is int and direction in (1, -1), "a segment has no direction")
        _need(type(ends) is tuple and len(ends) == 2, "a segment does not have two ends")
        made.append((knots, region, free, direction, tuple(_station(end, length) for end in ends)))
    return made


def _keys(segments, closed):
    """The stations in order; neighbouring segments must state the same one."""
    n = len(segments)
    for i in range(1, n):
        _need(segments[i-1][-1][1] == segments[i][-1][0], f"segments {i-1} and {i} do not share a station")
    if closed:
        _need(segments[-1][-1][1] == segments[0][-1][0], "it does not return to its first station")
        return [segment[-1][0] for segment in segments]
    return [segment[-1][0] for segment in segments]+[segments[-1][-1][1]]


def _local(box, knots):
    return tuple(((a-low)/(high-low), (b-low)/(high-low)) for (a, b), (low, high) in zip(box, knots))


def _within(inner, outer):
    return all(c <= a and b <= d for (a, b), (c, d) in zip(inner, outer))


def name_station_segments(segments, closed):
    """v1 segments with the segment that defines each station added, which v1 does not say.

    The exact station is the same for either choice. A published point may
    differ in its last digit.
    """
    try:
        read = _segments(segments, 4)
        n, names = len(read), []
        for j, (coordinate, _, native) in enumerate(_keys(read, closed)):
            holders = [side for side in (0, 1) if (closed or 0 <= j-1+side < n)
                       and _within(_local(native, read[(j-1+side) % n][0]), read[(j-1+side) % n][1])]
            _need(holders, f"station {j} is outside its segments")
            names.append(next((side for side in holders if read[(j-1+side) % n][2] == coordinate), holders[0]))
    except _Unproved as error:
        raise Integrity(MESSAGE.format(error)) from None
    if closed:
        names.append(names[0])
    return tuple(segment[:5]+(tuple(end+(names[i+side],) for side, end in enumerate(segment[5])),)
                 for i, segment in enumerate(segments))


# ---- the proof -------------------------------------------------------------------------------------------------


class _Chain:
    def __init__(self, curve, limits, tick):
        # Counted before any work: the same limit as a query's result has.
        _need(type(curve.segments) is tuple and len(curve.segments) <= limits.max_trace_segments,
              "it has too many segments")
        _need(type(curve.closed) is bool, "it does not say whether it is closed")
        self.limits, self.tick = limits, tick
        self.segments, self.closed = _segments(curve.segments), curve.closed
        self.n = len(self.segments)
        self.keys = _keys(self.segments, self.closed)
        _need(curve.branch_anchor == curve.segments[0][5][0], "its anchor is not its first station")
        stats = WorkCounters()
        self.surfaces = tuple(_Surface(s, stats) for s in (curve.first_source, curve.second_source))
        self.domain = self.surfaces[0].ranges+self.surfaces[1].ranges
        self.lines = tuple(self.surfaces[j].spans[k] for j in range(2) for k in range(2))
        witnesses = []
        for i, (knots, region, free, _, _) in enumerate(self.segments):
            index = tuple(next((m for m, span in enumerate(line) if span == own), None)
                          for line, own in zip(self.lines, knots))
            _need(None not in index, f"segment {i} does not name knot spans of the surfaces")
            witnesses.append(CoverWitness((index[:2], index[2:]), region, free, region))
        self.graphs = Graphs(*self.surfaces, witnesses, limits, stats, tick)
        self.witnesses = witnesses
        self.stored, self.roots = [], []

    def local(self, i, native):
        return _local(native, self.graphs.knots[i])

    def around(self, j):
        """The segments before and after station ``j``."""
        return tuple(i % self.n for i in (j-1, j) if self.closed or 0 <= i < self.n)

    def index(self, j):
        return j % self.n if self.closed else j

    def station(self, j):
        return self.graphs.native(self.roots[self.index(j)])

    def refine(self, j):
        j = self.index(j)
        self.roots[j] = self.graphs.refine(self.roots[j])

    # 1. In its box, the intersection is one graph over the free coordinate.
    def one_graph(self, i):
        witness, knots = self.witnesses[i], self.graphs.knots[i]
        free, native = witness.free_coordinate, self.graphs.native_regions[i]
        for k, ((low, high), (k0, k1), (d0, d1)) in enumerate(zip(native, knots, self.domain)):
            _need(k != free or d0 <= low and high <= d1, f"segment {i} leaves a surface along its free coordinate")
            # Past the surface's own edge a knot line does not matter, also when that edge is inside the span.
            _need((low >= k0 or k0 <= d0) and (high <= k1 or d1 <= k1), f"the box of segment {i} passes a knot line")
        unknown = [Interval(*witness.region[k]) for k in range(4) if k != free]
        # Two halves meet in one section, which holds one zero: together they are one graph too.
        pending = [(*witness.region[free], 0)]
        while pending:
            low, high, depth = pending.pop()
            self.graphs.charge()
            if certify_prepared(self.graphs.pair(i), knots, free, unknown, Interval(low, high),
                                interval_mode=self.limits.interval_mode).certified:
                continue
            _need(depth < _SPLITS, f"segment {i} is not proved to be one curve in its box")
            middle = (low+high)/2
            pending += [(low, middle, depth+1), (middle, high, depth+1)]

    # 2. A station is exactly one point of the curve, and it lies in the stored box.
    def one_point(self, j):
        coordinate, at, native, name = self.keys[j]
        i = (j-1+name) % self.n if self.closed else j-1+name
        _need(0 <= i < self.n, f"station {j} names no segment")
        box, pair = self.local(i, native), self.graphs.pair(i)
        _need(_within(box, self.witnesses[i].region), f"station {j} is outside its segment")
        rest = [k for k in range(4) if k != coordinate]
        section = Interval(box[coordinate][0])
        start = box
        for attempt, power in enumerate((20, 30, 44, 20, 30, 44)):
            if attempt == 3:                    # a wide box may be too wide to prove: every zero in it is in this one
                self.graphs.charge()
                start = contract(pair, coordinate, section, box, 4, self.limits.interval_mode)
                _need(start is not None, f"station {j} is lost")
            self.graphs.charge()
            wide = tuple((a, b) if k == coordinate else (a-(b-a)-Fraction(1, 1 << power), b+(b-a)+Fraction(1, 1 << power))
                         for k, (a, b) in enumerate(start))
            proof = certify_prepared(pair, self.graphs.knots[i], coordinate, [Interval(*wide[k]) for k in rest],
                                     section, interval_mode=self.limits.interval_mode)
            if proof.certified:
                break
        else:
            raise _Unproved(f"station {j} is not proved to be one point")
        images = iter(proof.unknown_enclosure)
        tight = tuple(box[k] if k == coordinate else (lambda x: (x.lo, x.hi))(next(images)) for k in range(4))
        exact = [k for k in rest if box[k][0] == box[k][1]]
        mode = self.limits.interval_mode
        for step in range(12):
            if all(k in exact or _within((tight[k],), (box[k],)) for k in rest):
                break
            if step == 8:
                mode = "exact"                  # the stored box may be as narrow as the filter can resolve
            self.graphs.charge()
            tight = contract(pair, coordinate, section, tight, 1, mode)
            _need(tight is not None, f"station {j} is lost")
        for k in rest:
            if k in exact:                      # an exact value is a claim of its own
                _need(tight[k][0] <= box[k][0] <= tight[k][1] and (tight[k][0] == tight[k][1] or meets_both(
                      pair, wide, tight, (coordinate, section.lo), (k, box[k][0]))),
                      f"an exact coordinate of station {j} is not proved")
            else:
                _need(_within((tight[k],), (box[k],)), f"station {j} is not in its box")
        tight = tuple(box[k] if k in exact else x for k, x in enumerate(tight))
        self.stored.append(SectionRoot(i, coordinate, section.lo, box))
        self.roots.append(SectionRoot(i, coordinate, section.lo, tight))

    def on_graph(self, j, i):
        root = self.roots[self.index(j)]
        box = self.local(i, self.graphs.native(root))
        if not _within(box, self.witnesses[i].region):
            return False
        # A zero in the closed box is on the box's one graph. Across a knot line the two pieces must share the edge.
        return self.witnesses[root.witness].spans == self.witnesses[i].spans or self.graphs.seam_incidence(root, i)

    # 3. Both stations are on the segment, in the stated order.
    def in_order(self, i):
        free, direction = self.segments[i][2:4]
        for _ in range(self.limits.max_newton_iterations):
            first, last = (self.station(j)[free] for j in (i, i+1))
            apart = first[1] < last[0] or last[1] < first[0]
            if apart and self.on_graph(i, i) and self.on_graph(i+1, i):
                break
            self.refine(i)
            self.refine(i+1)
        else:
            _need(apart, f"the stations of segment {i} are not in order")
            raise _Unproved(f"segment {i} does not contain its stations")
        _need(first[1] < last[0] if direction > 0 else last[1] < first[0], f"the stations of segment {i} are not in order")

    # 4. Joints are strictly inside both surfaces, and so is the curve between the stations.
    def joint_inside(self, j):
        for _ in range(8):
            if self.strictly_inside(self.station(j)):
                return
            self.refine(j)
        raise _Unproved(f"joint {j} is not strictly inside both surfaces")

    def strictly_inside(self, native, but=()):
        return all(k in but or low < a and b < high for k, ((a, b), (low, high)) in enumerate(zip(native, self.domain)))

    def stays_inside(self, i):
        witness, knots, pair = self.witnesses[i], self.graphs.knots[i], self.graphs.pair(i)
        free = witness.free_coordinate
        edges = []
        for k, ((low, high), (d0, d1), (k0, k1)) in enumerate(zip(self.graphs.native_regions[i], self.domain, knots)):
            if low < d0:
                edges.append((k, 1, (d0-k0)/(k1-k0)))
            if high > d1:
                edges.append((k, -1, (d1-k0)/(k1-k0)))
        if not edges:
            return

        def beyond(box, edge, strict):          # the box is on the inner side of the edge
            k, side, at = edge
            low, high = box[k]
            return (low > at or not strict and low == at) if side > 0 else (high < at or not strict and high == at)
        ends = sorted((self.local(i, self.station(j)) for j in (i, i+1)), key=lambda box: box[free])
        for edge in edges:
            _need(all(box[edge[0]] == (edge[2],)*2 or beyond(box, edge, True) for box in ends),
                  f"a station of segment {i} is not inside both surfaces")
        pending = [(ends[0][free][0], ends[1][free][1], 0)]
        while pending:
            low, high, depth = pending.pop()
            self.graphs.charge()
            tube = contract(pair, free, Interval(low, high), witness.region, 3, self.limits.interval_mode)
            _need(tube is not None, f"segment {i} is lost")
            left = [edge for edge in edges if not beyond(tube, edge, False)]
            if left:
                tangent = cofactors(pair, tube)
                # Strictly monotone between two ends that are inside stays inside.
                left = [e for e in left if not (tangent[free].excludes_zero() and tangent[e[0]].excludes_zero())]
            if not left:
                continue
            middle = (low+high)/2
            point = contract(pair, free, Interval(middle), witness.region, 6, self.limits.interval_mode)
            _need(depth < _HALVINGS and point is not None and all(beyond(point, edge, True) for edge in edges),
                  f"segment {i} leaves a surface")
            pending += [(low, middle, depth+1), (middle, high, depth+1)]

    # 5. One direction through every joint.
    def continues(self, j):
        before, after = self.around(j)
        tangent = cofactors(self.graphs.pair(after), self.local(after, self.station(j)))
        product = tangent[self.segments[before][2]]*tangent[self.segments[after][2]]
        same = self.segments[before][3] == self.segments[after][3]
        _need(product.excludes_zero() and (product.lo > 0) == same, f"the direction changes at joint {j}")

    # 6. An open curve ends on edges and cannot go on there.
    def ends(self, j):
        i, = self.around(j)
        spans = sum(self.witnesses[i].spans, ())
        knots, pair, inward = self.graphs.knots[i], self.graphs.pair(i), self.segments[i][3]*(1 if j == 0 else -1)
        name = "start" if j == 0 else "end"
        for _ in range(8):
            native = self.station(j)
            if all(a == b or low < a and b < high for (a, b), (low, high) in zip(native, knots)):
                break
            self.refine(j)
        root = self.roots[self.index(j)]
        exact = {}                              # coordinates proved to lie on an edge or a knot line
        for k, ((a, b), (low, high)) in enumerate(zip(native, knots)):
            for at in {low, high, *self.domain[k]}:
                if a <= at <= b:
                    exact[k] = at
                    _need(a == b or self.shares(i, root, k, at), f"its {name} is not separated from an edge or a knot line")
        edges = {k: at for k, at in exact.items() if at in self.domain[k]}
        _need(edges and self.strictly_inside(native, edges), f"its {name} is not on an edge of a surface")
        place = tuple((exact[k],)*2 if k in exact else x for k, x in enumerate(native))
        self.roots[self.index(j)] = SectionRoot(i, root.free_coordinate, root.value, self.local(i, place))
        tangent, free = cofactors(pair, self.local(i, place)), self.segments[i][2]
        for k, at in edges.items():
            into = (tangent[k]*tangent[free]).scale(inward)
            _need(into.lo > 0 if at == self.domain[k][0] else into.hi < 0, f"it does not leave the surfaces at its {name}")
        # Only the free coordinate can be on a knot line: the others are strictly inside the segment's box.
        for k in (k for k in exact if k not in edges):
            _need(self.only_point_across(i, spans, k, place, edges),
                  f"its {name} is on a knot line and the curve may go on across it")

    def shares(self, i, root, k, at):
        """The station's exact point also has ``x_k = at``."""
        low, high = self.graphs.knots[i][k]
        fixed, at = root.free_coordinate, (at-low)/(high-low)
        wide = tuple((a, b) if m == fixed else (a-(b-a)-Fraction(1, 1 << 30), b+(b-a)+Fraction(1, 1 << 30))
                     for m, (a, b) in enumerate(root.region))
        return (certify_prepared(self.graphs.pair(i), self.graphs.knots[i], fixed,
                                 [Interval(*wide[m]) for m in range(4) if m != fixed], Interval(root.value),
                                 interval_mode=self.limits.interval_mode).certified
                and meets_both(self.graphs.pair(i), wide, root.region, (fixed, root.value), (k, at)))

    def only_point_across(self, i, spans, k, place, edges):
        """In the span across the knot line, the surfaces meet near ``place`` in this one point.

        There they meet in one curve through the point. Along it, the knot
        coordinate and the coordinate of an edge are strictly monotone. If the
        curve enters the span where it leaves the surface, only the point is
        left.
        """
        other = list(spans)
        above = place[k][0] == self.lines[k][spans[k]][1]
        other[k] += 1 if above else -1
        if not 0 <= other[k] < len(self.lines[k]):
            return False
        if not self.same_edge(k, spans, other, above):
            return False                        # a gap: no NurbsSurface has one, but the argument needs it
        knots = tuple(line[m] for line, m in zip(self.lines, other))
        at = _local(place, knots)
        pair = _Pair.from_pieces(self.surfaces[0].piece(*other[:2]), self.surfaces[1].piece(*other[2:]))
        cell = tuple((a-Fraction(1, 256), b+Fraction(1, 256)) for a, b in at)
        for free in _free_order(pair, cell, self.limits.interval_mode):
            for power in (8, 12, 16, 20):
                self.graphs.charge()
                box = self.graph_box(pair, at, free, Fraction(1, 1 << power))
                if box is None:
                    break
                view = pair.anchored(box)
                if not certify_prepared(view, knots, free, [Interval(*box[m]) for m in range(4) if m != free],
                                        Interval(*box[free]), interval_mode=self.limits.interval_mode).certified:
                    continue
                tangent = cofactors(view, contract(view, free, Interval(*box[free]), box, 2,
                                                   self.limits.interval_mode) or box)
                across = tangent[k].scale(1 if above else -1)           # positive: into the span
                for m, edge in edges.items():
                    inside = tangent[m].scale(1 if edge == self.domain[m][0] else -1)
                    if (across*inside).hi < 0:
                        return True
        return False

    def same_edge(self, k, spans, other, above):
        """Both pieces have the same homogeneous boundary on the knot line."""
        surface, axis, offset = self.surfaces[k // 2], k % 2, k // 2*2
        old, new = (surface.piece(*s[offset:offset+2])[0] for s in (spans, other))

        def edge(grid, last):
            m = -1 if last else 0
            return grid[m] if axis == 0 else tuple(row[m] for row in grid)
        return edge(old, above) == edge(new, not above)

    @staticmethod
    def graph_box(pair, at, free, half):
        """A box around the point, wide enough for the curve over ``at_free`` plus and minus ``half``."""
        tangent = cofactors(pair, tuple(((a+b)/2,)*2 for a, b in at))
        if not tangent[free].lo:
            return None
        return tuple((a-half, b+half) if k == free else
                     (a-reach, b+reach) for k, (a, b) in enumerate(at)
                     for reach in (abs(tangent[k].lo/tangent[free].lo)*half*2+half/2,))

    # 7. A closed curve passes its first station once.
    def goes_round_once(self):
        for i in range(1, self.n-1):
            free = self.segments[i][2]
            for _ in range(self.limits.max_newton_iterations):
                start, box = self.station(0), self.graphs.native_regions[i]
                low, high = sorted(self.station(j)[free] for j in (i, i+1))
                if (any(b < c or d < a for (a, b), (c, d) in zip(start, box))
                        or start[free][1] < low[0] or high[1] < start[free][0]):
                    break
                self.refine(0)
            else:
                raise _Unproved(f"it passes its first station again in segment {i}")

    def prove(self):
        for i in range(self.n):
            self.one_graph(i)
        for j in range(len(self.keys)):
            self.one_point(j)
        joints = range(self.n) if self.closed else range(1, self.n)
        for i in range(self.n):
            self.in_order(i)
        for j in joints:
            self.joint_inside(j)
        if not self.closed:
            self.ends(0)
            self.ends(self.n)
        for i in range(self.n):
            self.stays_inside(i)
        for j in joints:
            self.continues(j)
        if self.closed:
            self.goes_round_once()


def prove(curve, limits, tick):
    """The proved curve in the engine's record shape, or a typed refusal."""
    raised = []

    def checked():
        try:
            tick()
        except BaseException as error:
            raised[:] = (error,)
            raise
    try:
        chain = _Chain(curve, limits, checked)
        chain.prove()
    except _Unproved as error:
        raise Integrity(MESSAGE.format(error)) from None
    except (Refused, Integrity, ZeroDivisionError, OverflowError) as error:
        if raised and raised[0] is error:
            raise                               # the caller's own check, not the proof
        if isinstance(error, (Refused, Integrity)):
            raise type(error)(MESSAGE.format(error)) from error
        raise Integrity(MESSAGE.format("a box is outside the range of the arithmetic")) from error
    ids = tuple(chain.index(j) for j in range(chain.n+1))
    # The stored boxes, not the narrowed ones: evaluation then gives the points it gave before saving.
    arcs = tuple(GenericArc(i, ids[i], ids[i+1], segment[3], (), (), (), ())
                 for i, segment in enumerate(chain.segments))
    return ProvedCurve(curve.first_source, curve.second_source, _Witnesses(tuple(chain.witnesses)),
                       tuple(chain.stored), (_Component(chain.closed, ids, arcs),))
