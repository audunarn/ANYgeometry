"""Kept boundary boxes of one trimmed full-turn cylinder face: a quick, proved "inside" for repeated points.

``AngularLoop.classify`` walks the whole trim in exact arithmetic for every query. A ``LoopCover`` keeps boxes in the chart
that hold the whole trim (exact curves, their published output and the connectors), padded in exact arithmetic beyond the
band the walk uses and rounded outward to binary64. A query inside is then answered by comparisons of stored floats, with
no rounding at query time; one on an edge by floats that choose a point of the edge and an exact test there (last section).

The boxes. Stations are the walk's certified lifts (``_span_ends`` and ``_Span.uv``). Between two stations

- of a straight edge (a ruling up to rounding: chart-local ``x``, ``y``, ``z`` linear, not through the axis) the angle is monotone and turns by less
  than ``pi``, and the height is linear: both stay in the hull of the stations;
- of an elliptic arc a function lies within ``max |f''| h^2/8`` of its chord, ``h`` the parameter step. With ``s`` the sweep,
  ``A = |u_xy|+|v_xy|`` and ``rho`` the least radius, ``|z''| <= s^2 (|u_z|+|v_z|)`` and, from
  ``theta'' = p x p''/rho^2 - 2 (p x p')(p . p')/rho^4``, ``|theta''| <= s^2 (A/rho + 2 A^2/rho^2)``.

Two neighbouring lifts are on one branch of the angle: the true turn and the difference of the lifts are both below ``pi``,
and they can differ by whole turns only. The published output (and the reversed copy's, whose angles differ by rounding)
lies within a proved distance ``d`` of the exact curve, which moves the angle by at most ``2 d/rho``.

Proof that a served "inside" is the walk's Interior. Let ``b`` be at least the tolerance plus every ray extra and pair of
end errors the walk uses, ``e`` the metric error, ``R`` the radius and ``H`` the height; every radius is at least ``R/4``. A
query outside a padded box in every chart copy is, from every boundary point in the box,

- axially apart by more than ``b/(1-e)``, so ``(1-e) axial^2 > b^2``; or
- apart by a wrapped angle ``w > b pi/(R (1-e))``, so with ``sin(w/2) >= w/pi`` on ``[0, pi]`` the distance
  ``4 R rho sin(w/2)^2 >= (R w/pi)^2`` obeys the same inequality.

So the query is off the walk's band everywhere: its verdict is Interior or Exterior. The boundary and the polygon here run
through one chain of convex boxes that do not hold the query, so they wind equally about it. The chord of a box left of the
query, or apart in height, does not meet the rightward ray; the chord of a box right of it does exactly when its two heights
lie on different sides. Exactly one chart copy must hold the query; anything else is left to the walk.

Where the walk gives up. The proof above is about the geometry, not about the walk's work: the walk refuses when it has not
decided within ``_VISITS`` visits. A served "inside" is then still the true answer. **Accepted difference** (owner decision
2026-12-23): such a query may be answered here although the walk refuses it, and whether it is depends on earlier queries of the
face (the first Interior must come from a walk). Every other answer and refusal is the walk's. Two limits keep this rare:

- An arc is served only as a plane cut of the cylinder: seen along the axis it is the circle of radius ``R`` about it, up to
  ``_ROUND`` (stored numbers are rounded). The walk's box of ``rho^2`` over any piece then stays within ``5 _ROUND`` of ``R^2``.
  For a general ellipse it can reach 0, and the walk halves pieces that are far from the query as well.
- ``_arc_visits`` bounds the walk's visits of each arc, and no cover is formed when they come to more than ``_VISITS``.

Straight edges are not bounded: a ruling takes one visit when it is parallel to a world axis, else about 2 to 4 times its length
over ``R`` (the walk's box of its published points holds the axis until a piece is about as short as ``R``).

The bound of an arc. A visit halves a node when its box is not clear of the query. Over a node of half-width ``h`` (in the arc's
angle) the walk's box of ``z`` reaches at most ``h (|u_z|+|v_z|)`` from the node's middle, and that of ``x, y`` at most ``h A``,
which is an angle of at most ``1.05 h A/rho`` while ``h A <= rho/2``.

- The query is apart from every arc point by the pads, in height or in angle, and the pads exceed the band by ``2**-20`` of the
  chart. So a node is clear once both reaches are below half of that: no node with ``h <= h*`` is halved.
- A node that is not clear holds the query's angle to within ``D = 1.05 h A/rho`` plus the band's angle and the widenings. The
  angle runs with at least ``least`` per unit of the arc's angle (``theta' = p x p'/rho^2``) and the middles of a level are
  ``2 h`` apart, so at most ``D/(h least)+1`` nodes of a level are not clear, for each chart copy of the query within reach.

An arc is visited at most ``1+2 n`` times, ``n`` the sum of these counts over the levels above ``h*``; there are fewer than 54
of them, the depth at which the walk gives up.

Points on an edge (``on_edge``). ``project_to_face`` asks only whether its foot is Interior; a foot on the trim or outside it
goes to the edge search. "Not Interior" is proved here for a query within half the tolerance of the trim, in two ways.
``D(t)`` is the distance between the query's patch point and the exact point of the span at ``t``; ``shell`` bounds what the
walk's own measure of it can differ by (the radial part and the published output of the span, twice, the metric error, and
rounding here and there), and is at most ``tolerance/64``.

- An end of a span with ``D <= tolerance/2``. The walk tests all span ends before anything else and answers Boundary.
- One span holds the query in its boxes, in one chart copy, and no connector or other span does; and ``D(t) <= tolerance/2`` at
  a binary64 ``t``. All other spans and connectors are cleared by the walk as for a query inside (above). On this span the points
  with ``D <= tolerance+shell`` form an interval ``I`` around ``t``. A ruling is straight. Two such points ``a``, ``b`` of an arc
  are at most ``4 tolerance/R`` apart in angle (``R >= 128 tolerance``, and the sweep is at most 6, so not the other way
  round). Per unit of angle ``|c''| <= K = |u|+|v|`` and ``|c'|^2 > 8 tolerance K`` (``_span_edge`` asks for
  ``(u x v)_z^2 > 16 tolerance K R^2``, and ``(u x v)_z`` is ``R^2`` up to rounding). So the arc between them is within
  ``K (4 tolerance/R)^2/8 < tolerance/8`` of their chord, which lies in the ball about the query: ``D < 2 tolerance``, hence
  ``(D^2)''/2 >= |c'|^2 - D |c''| > 0``, and the convex ``D^2`` is between them at most its larger end value.
  The walk bisects the span. A node that holds ``t`` is never clear, so it descends through the midpoints ``m`` of these nodes.
  ``D(m) <= tolerance-shell``: it answers Boundary. ``D(m) >= tolerance+shell``: ``m`` is clear and outside ``I``, so the half
  without ``t`` is too: no station of it is in the band or undecided. Anything between: the walk may refuse, so the query is
  left to it, as it is when 50 midpoints do not reach the band. So the walk answers Boundary, or gives up at its limit of
  depth or of ``_VISITS`` visits (the accepted difference above: the proved answer is then "not Interior"). The walk's clear
  test bounds a sine from below, which takes about ``D^5/(1920 R^4)`` off its distance: at the edge of the band, where
  ``D <= tolerance+shell``, and with ``R >= 128 tolerance`` that is less than a fifth of the ``size/2**45`` in ``shell``.

Stations of a curve (``StationCover``). The planner asks about a box of the chart (the exact and the published lift of a station)
and an ``error``: the verdict must hold for every point within ``error`` of it, so the walk's band is wider by ``error``. With
``error <= _PAD/1024`` of the radius and of the height the rounding up of the pads (``_PAD``) holds it many times over. All three
answers are served, once one walk on the loop has given an answer that the boxes give too:

- The query's box meets no row in any chart copy. All its points are then off the band and in one component of the complement of
  the chain, so the count at one of them is the count at all: one copy holds it, Interior; none does, Exterior (the copies left
  out do not reach ``0 <= u <= 1``, where the query must lie); more, the walk is asked. The polygon counted has the rounded
  heights as its corners: two neighbouring rows share a corner and its one rounded height, and both hold it (the pads), so
  it is a closed polygon in the rows, and a query level with a corner meets both or neither of the two crossings there.
- A span has an exact point within ``tolerance/2`` of a point of the box, and ``error`` and the box's size add at most
  ``tolerance/4``: the whole query is within ``tolerance`` of the trim, Boundary.

They are proved from the geometry, not from the walk's course, so they may be given where the walk refuses (owner decision 280).
"""
from __future__ import annotations

import math
import struct
import threading
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import tau

import numpy as np

from . import backend as _backend
from .arrangement_geometry import LinePath
from .curves import Straight
from .entities import Edge, Face, OrientedEdge
from .exact_curves import EllipticArc
from .exact_predicates import Canonical, _BudgetExhausted, exact
from . import exact_predicates as _predicates, r4_angular_loop as _loop
from .r4_angular_loop import interval
from .r4_angular_loop import AngularLoop, _coarse, _hull, _midpoint, _period, _rho_terms, _setup_idle, _setup_native
from .r4_trim_membership import TrimMembershipRefusal
from .reference.cover import check_rows
from .surfaces import Cylinder

#: Smallest pad in both chart directions, and largest metric error served.
_PAD = Fraction(1, 1 << 20)
#: An arc is cut (by halves, at most ``_PIECES`` pieces) until a piece moves less than this part of the loop's smaller
#: extent in one chart direction.
_THIN = Fraction(1, 32)
_PIECES = 8
#: How far an arc's radius squared, and its slope, may be off those of a plane cut, relative to ``R^2``.
_ROUND = Fraction(1, 1 << 20)
#: The walk's visit limit (the literal of ``AngularLoop._classify``).
_VISITS = 4096
#: The work limits at import: under other limits a walk may refuse, so nothing is served. (The walk's own visit limit is a
#: literal; ``_CLEARANCE_VISITS`` is the clearance walk's, watched with it.)
_LIMITS = _predicates._MAX_OPERATIONS, _loop._RENEW_OPERATIONS, _loop._CLEARANCE_VISITS
#: Chart numbers of a station from this size on are left to the walk (they may not be binary64 numbers at all).
_FAR = 1 << 20
#: Warm point batches from this many points are counted by the compiled kernel (provisional, not tuned).
_NATIVE_POINTS = 16
_VECTORS = ("origin", "axis", "radial_direction", "circumferential_direction")
_SCALARS = ("radius", "height", "start_angle", "sweep_angle")


@dataclass(frozen=True, slots=True)
class LoopCover:
    """Per chart copy, the rows ``(u low, u high, v low, v high, v at start, v at end)`` of the closed chain; per row, the
    span it belongs to (-1: a connector); the ``SpanEdge`` of every span (None: its points are left to the walk).
    ``proved``: a walk has answered Interior.

    ``packed``: the rows of every copy as immutable bytes of binary64 numbers for the compiled ``cover_count`` kernel, made
    at the first use on the compiled backend (None: not yet; False: the rows are not all binary64 numbers of equal length, and
    stay with the Python scan). It is no part of the value: not an argument, not compared, and made again for a replaced cover."""
    copies: tuple
    owners: tuple
    edges: tuple
    tolerance: float
    proved: bool
    packed: object = field(default=None, init=False, repr=False, compare=False)

    def _rows(self):
        """The rows as a read-only ``(copies, rows, 6)`` view of ``packed`` for the kernel, or None (Python scan)."""
        packed = self.packed
        if packed is None:
            packed = _pack(self.copies)
            object.__setattr__(self, "packed", packed)
        if packed is False:
            return None
        rows = np.frombuffer(packed, dtype=np.float64).reshape(len(self.copies), -1, 6)
        return rows if rows.flags.aligned else None

    def inside(self, u, v):
        """Whether the walk's verdict is proved Interior; False: not decided here (ask the walk)."""
        holding = 0
        for rows in self.copies:
            odd = False
            for left, right, low, high, first, last in rows:
                if v < low or v > high:
                    continue
                if u < left:
                    odd ^= (first > v) != (last > v)
                elif not u > right:
                    return False
            holding += odd
        return holding == 1

    def count(self, low_u, high_u, low_v, high_v):
        """How many chart copies hold the box of queries, or None when it meets a row."""
        box = low_u, high_u, low_v, high_v
        # The compiled kernel compares the same binary64 numbers; any other number (a Fraction, an int) is compared here.
        if _backend._CORE is not None and all(type(bound) is float or type(bound) is np.float64 for bound in box):
            rows = self._rows()
            if rows is not None:
                out = np.empty(1)
                _backend._native_cover_count(rows, np.array((box,), dtype=np.float64), out)
                code = _checked(out, len(self.copies))[0]
                return None if code < 0 else int(code)
        holding = 0
        for rows in self.copies:
            odd = False
            for left, right, low, high, first, last in rows:
                if high_v < low or low_v > high:
                    continue
                if high_u < left:
                    odd ^= (first > low_v) != (last > low_v)
                elif not low_u > right:
                    return None
            holding += odd
        return holding

    def touches(self, u, v):
        """Whether an exact point of the trim is proved within half the tolerance of the query."""
        for owner in {owner for rows in self.copies for row, owner in zip(rows, self.owners)
                      if owner >= 0 and row[0] <= u <= row[1] and row[2] <= v <= row[3]}:
            edge = self.edges[owner]
            if edge is not None:
                point = edge.local(u, v)
                t = edge.nearest(point)
                if edge.distance(point, t) <= self.tolerance/2 and edge.within(u, v, t):
                    return True
        return False

    def on_edge(self, u, v):
        """Whether the walk's verdict is proved not to be Interior, by a point of the trim within half the tolerance;
        False: not decided here."""
        held = {(copy, owner) for copy, rows in enumerate(self.copies) for row, owner in zip(rows, self.owners)
                if row[0] <= u <= row[1] and row[2] <= v <= row[3]}
        for _copy, owner in held:
            edge = None if owner < 0 else self.edges[owner]
            if edge is None:
                continue
            point = edge.local(u, v)
            t = edge.nearest(point)
            if edge.distance(point, t) > self.tolerance/2:
                continue
            for end in (0., 1.):
                if edge.distance(point, end) <= self.tolerance/2 and edge.within(u, v, end):
                    return True
            if len(held) == 1 and edge.descends(point, t) and edge.within(u, v, t):
                return True
        return False


def _pack(copies):
    """The rows of ``copies`` as bytes of binary64 numbers (every chart copy the same rows' count, each row six floats,
    ordered bounds, finite heights), or False when they are not: nothing is rounded or reordered on the way."""
    # A frozen dataclass alone would not protect the snapshot from edits to a nested list.
    if type(copies) is not tuple or not copies or any(type(rows) is not tuple for rows in copies):
        return False
    per = len(copies[0])
    if not per or any(len(rows) != per for rows in copies):
        return False
    for rows in copies:
        for row in rows:
            if type(row) is not tuple or len(row) != 6 or any(type(number) is not float for number in row):
                return False
    packed = np.array(copies, dtype=np.float64).tobytes()
    try:
        check_rows(np.frombuffer(packed, dtype=np.float64).reshape(len(copies), per, 6))
    except ValueError:
        return False
    return packed


def _checked(out, copies):
    """``out`` of the kernel when every code is -1 or a whole number of copies, else ``ValueError`` (as for ``walk_classify``)."""
    if not np.all((out == -1.) | ((out >= 0.) & (out <= copies) & (out == np.floor(out)))):
        raise ValueError("cover_count: invalid code")
    return out


@dataclass(frozen=True, slots=True)
class SpanEdge:
    """One span as its exact curve in chart-local coordinates, for ``LoopCover.on_edge``: ``coefficients`` (start and end of a
    ruling; centre, two vectors, start angle and sweep of an arc), the same as floats in ``near``, the exact chart it is read in,
    ``turn = (start angle, sweep, radius, height)`` of the chart as floats, the ``tolerance`` and the ``shell``."""
    coefficients: tuple
    near: tuple
    chart: object
    turn: tuple
    metric: Fraction
    tolerance: float
    shell: float

    def local(self, u, v):
        start, sweep, radius, height = self.turn
        angle = start+u*sweep
        return radius*math.cos(angle), radius*math.sin(angle), v*height

    def nearest(self, point):
        """A parameter in [0, 1] near the closest point (a guess: only ``distance`` and ``within`` decide)."""
        if len(self.near) == 2:
            first, last = self.near
            step = [b-a for a, b in zip(first, last)]
            t = sum((p-a)*d for p, a, d in zip(point, first, step))/sum(d*d for d in step)
        else:
            center, first, second, start, sweep = self.near
            # The angle about the axis fixes the arc's angle: the arc is a plane cut of the cylinder.
            x, y = point[0]-center[0], point[1]-center[1]
            cross = first[0]*second[1]-first[1]*second[0]
            angle = math.atan2((first[0]*y-first[1]*x)/cross, (x*second[1]-y*second[0])/cross)
            t = (angle-start)/sweep
            whole = math.tau/abs(sweep)
            t -= whole*round((t-.5)/whole)
        return min(1., max(0., t))

    def distance(self, point, t):
        if len(self.near) == 2:
            made = [a+t*(b-a) for a, b in zip(*self.near)]
        else:
            center, first, second, start, sweep = self.near
            angle = start+t*sweep
            c, s = math.cos(angle), math.sin(angle)
            made = [m+c*a+s*b for m, a, b in zip(center, first, second)]
        return math.dist(point, made)

    def descends(self, point, t):
        """Whether the walk's bisection towards ``t`` meets a midpoint certainly in the band, and before it only
        midpoints certainly clear of it."""
        low, high = 0., 1.
        for _ in range(50):
            middle = (low+high)/2
            distance = self.distance(point, middle)
            if distance <= self.tolerance-self.shell:
                return True
            if not distance >= self.tolerance+self.shell:
                return False
            if t < middle:
                high = middle
            else:
                low = middle
        return False

    def within(self, u, v, t):
        """Whether the exact point at ``t`` is within half the tolerance of the query's patch point, in exact arithmetic."""
        engine = Canonical(1)
        try:
            target = _loop._local_patch(engine, self.chart, (engine.box(u), engine.box(v)))
            t = exact(t)
            if len(self.coefficients) == 2:
                made = tuple(engine.box(a+t*(b-a)) for a, b in zip(*self.coefficients))
            else:
                center, first, second, start, sweep = self.coefficients
                sine, cosine = _loop._trig(engine, engine.box(start+t*sweep))
                made = tuple(interval._add(engine.box(m), interval._add(interval._scale(cosine, a), interval._scale(sine, b)))
                             for m, a, b in zip(center, first, second))
            return (1+self.metric)*_loop._squared(engine, target, made).hi <= (exact(self.tolerance)/2)**2
        except _BudgetExhausted:
            return False


@dataclass(frozen=True, slots=True)
class LoopParts:
    """What a walk leaves for the cover: ``pieces`` per span and connector ``(start box, end box, cuts, extra pad in u, in
    v, the exact span to cut or None)``, the ``pads``, the chart ``period`` and the ``support`` the spans read: the parts are
    used only while it is the face's own surface (whose bits are in the content key)."""
    pieces: tuple
    pads: tuple
    period: object
    support: object
    edges: tuple
    tolerance: float
    proved: bool


def face_content(model, face):
    """The bits everything a served face's walk reads, or None when the face is not served.

    Served: an exact full-turn ``Cylinder`` of binary64 fields, one loop of ``Straight`` and ``EllipticArc`` edges
    (no reversal provenance), no hole. Every vertex of the edges is included (the supported range reads them)."""
    surface = face.surface
    if (type(face) is not Face or type(surface) is not Cylinder or face.holes
            or (face.parameterization is not None and face.parameterization is not surface)):
        return None
    scalars = [getattr(surface, name) for name in _SCALARS]
    if any(type(value) is not float and type(value) is not np.float64 for value in scalars):
        return None
    if abs(scalars[3]) != tau or type(model.tolerance.length) is not float:
        return None
    parts = [struct.pack("<5d", *scalars, model.tolerance.length)]
    for name in _VECTORS:
        row = getattr(surface, name)
        if type(row) is not np.ndarray or row.dtype != np.float64 or row.shape != (3,):
            return None
        parts.append(row.tobytes())
    edges, vertices = model._edges, model._vertices
    for use in face.loop:
        if type(use) is not OrientedEdge:
            return None
        edge = edges[use.edge]
        curve = edge.curve
        if type(edge) is not Edge:
            return None
        if type(curve) is EllipticArc:
            if curve.reversal_of is not None:
                return None
            fields = (*curve.center, *curve.u_vector, *curve.v_vector, curve.start_angle, curve.sweep_angle)
            if len(fields) != 11 or any(type(value) is not float for value in fields):
                return None
            parts.append(struct.pack("<11d", *fields))
        elif type(curve) is Straight:
            parts.append(b"line")
        else:
            return None
        parts.append(b"+" if use.forward else b"-")
        for vertex in (edge.start, edge.end):
            row = vertices[vertex].position
            if type(row) is not np.ndarray or row.dtype != np.float64 or row.shape != (3,):
                return None
            parts.append(row.tobytes())
    return tuple(parts)


def walks_plainly(model):
    """Whether a point query on ``model`` takes the default walk and nothing would notice that a kept answer replaced it:
    no open transaction, running change hook, active recorder, R4/R3 context or opt-in (``_default_r4_ambient``), other
    closure distance, replaced helper of the walk (``_setup_native``), changed work limit or subclassed model."""
    from .model import GeometryModel, _default_r4_ambient
    return (type(model) is GeometryModel and model._transaction_journal is None and not model._notifying_hooks
            and _default_r4_ambient() and _loop._CLOSURE.get() is None and _setup_idle() and _setup_native()
            and (_predicates._MAX_OPERATIONS, _loop._RENEW_OPERATIONS, _loop._CLEARANCE_VISITS) == _LIMITS)


class CoverUse:
    """The kept cover of one face for one projection call. ``state``: None (no walk has answered yet), ``LoopParts`` (one
    has: the cover is formed from them at the next query), a ``LoopCover``, or False (none can be formed). A state serves
    points on an edge after any answer, points inside only when it is ``proved`` (a walk has answered Interior).

    A state is kept under the face's content bits, never under its id or a revision alone, and only when the content
    reads the same after the work it describes. It is immutable, so concurrent readers can only repeat work."""
    __slots__ = ("model", "face", "key", "content", "state")

    def __init__(self, model, face, face_id, content):
        self.model, self.face, self.key, self.content = model, face, ("cover", face_id), content
        held = model._material_domain_cache.get(self.key)
        state = held[1] if held is not None and held[0] == content else None
        self.state = None if type(state) is LoopParts and state.support is not face.surface else state

    @classmethod
    def of(cls, model, face_id):
        """The use of the committed face ``face_id``, or None when its queries go to the walk (``walks_plainly``)."""
        if not walks_plainly(model):
            return None
        face = model._faces.get(face_id)
        content = None if face is None else face_content(model, face)
        return None if content is None else cls(model, face, int(face_id), content)

    def inside(self, u, v):
        """Whether the kept boxes prove the point inside; False: not decided."""
        if type(self.state) is LoopParts:
            self._keep(loop_cover(self.state) or False)
        return type(self.state) is LoopCover and self.state.proved and self.state.inside(u, v)

    def all_inside(self, uv):
        """Whether the kept boxes prove every point of ``uv`` (an ``(n, 2)`` array) inside: ``inside`` of each, in order.

        A warm batch (a proved ``LoopCover`` already formed, at least ``_NATIVE_POINTS`` points, compiled backend) is counted
        by the ``cover_count`` kernel: all inside exactly when every point is held by one chart copy and meets no row.
        Anything else, a cold ``LoopParts`` included, takes the point by point route of ``inside``, whose side effects it keeps."""
        state = self.state
        if (_backend._CORE is not None and type(state) is LoopCover and state.proved and type(uv) is np.ndarray
                and uv.dtype == np.float64 and uv.ndim == 2 and uv.shape[1] == 2 and len(uv) >= _NATIVE_POINTS
                and uv.flags.c_contiguous and uv.flags.aligned):
            rows = state._rows()
            if rows is not None:
                out = np.empty(len(uv))
                _backend._native_cover_count(rows, uv, out)
                return bool(np.all(_checked(out, len(state.copies)) == 1.))
        return all(self.inside(float(u), float(v)) for u, v in uv)

    def on_edge(self, u, v):
        """Whether the point is proved not inside, on an edge; False: not decided. Asked after ``inside``."""
        return type(self.state) is LoopCover and self.state.on_edge(u, v)

    def walked(self, inside, domain, tolerance):
        """Keep what a completed walk on ``domain`` leaves, and that one has answered Interior."""
        if self.state is None:
            self._keep(loop_parts(domain, tolerance, inside) or False)
        elif inside and self.state and not self.state.proved:
            self._keep(replace(self.state, proved=True))

    def _keep(self, state):
        self.state = state
        model = self.model
        if (model._transaction_journal is None and model._faces.get(self.key[1]) is self.face
                and face_content(model, self.face) == self.content):
            model._material_domain_cache[self.key] = self.content, state


def _contexts_idle(domain):
    """Whether a station question on ``domain`` is a plain one: no R4/R3 context, opt-in, decision trace, predicate count or
    closure distance, unchanged helpers and work limits, no route but the default one of ``domain`` itself, and not asked from
    inside an exact series of this thread.

    Unlike ``CoverUse`` it serves while the planner collects: runtime counters only observe the operations done, a walk
    makes no runtime record, and the list of ``_MAIN_ANSWERS`` names answers of main's route, which this is not.

    The store of open series is looked up by name when asked, as in ``_setup_idle``: the planner admits no function to its
    worker processes whose definition holds a registered store."""
    from . import material_arrangement as ma
    from .model import _default_r4_ambient
    frame = ma._CONTEXTS_OFF_ROUTE.get()
    if frame is not None and (type(frame) is not ma._RouteFrame or frame.route != "r4" or frame.domain is not domain):
        return False
    route, answers = ma._CONTEXTS_OFF_ROUTE.set(None), ma._MAIN_ANSWERS.set(None)
    try:
        plain = _default_r4_ambient()
    finally:
        ma._MAIN_ANSWERS.reset(answers)
        ma._CONTEXTS_OFF_ROUTE.reset(route)
    return (plain and _loop._CLOSURE.get() is None and _loop._STATION_ERROR.get() is None and not _predicates._TRACE.get()
            and not getattr(_predicates, "_FUNCTION_RECORDS").get(threading.get_ident()) and _setup_native()
            and (_predicates._MAX_OPERATIONS, _loop._RENEW_OPERATIONS, _loop._CLEARANCE_VISITS) == _LIMITS)


@dataclass(frozen=True, slots=True)
class StationCover:
    """The kept boxes of a one-loop full-turn cylinder ``domain`` for one station question (module docstring, last section).

    They are kept with the bound loop (``AngularLoop._memo``), which compares the stored bits of the loop and the chart at
    every bind and drops them when any has changed. What is kept: the first walk's ``(box, reach, answer)``, then at the next
    question ``(cover, confirmed)``, or False (no cover can be formed)."""
    domain: object
    bound: object
    tolerance: float

    @classmethod
    def of(cls, domain, tolerance):
        support = domain.support
        if (type(support) is not Cylinder or len(domain.boundaries) != 1 or abs(support.sweep_angle) != tau
                or getattr(domain, "_r4_binding", None) is not None or not _contexts_idle(domain)):
            return None
        length = float(tolerance)
        if length != tolerance:
            return None
        for path in domain.boundaries[0]:
            if type(path.curve) is not EllipticArc and type(path.curve) is not LinePath:
                return None
        try:
            bound = AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0])
        except (_BudgetExhausted, TrimMembershipRefusal):
            return None
        return cls(domain, bound, length) if bound._memo["snapshot"][1] is not None else None

    def _keep(self, state):
        self.bound._memo["stations", self.tolerance] = state

    def answer(self, uv, published, error, boundary):
        """The proved answer for every point of both boxes within ``error``; None: not decided here (ask the walk)."""
        kept, query = self.bound._memo.get(("stations", self.tolerance)), _query(uv, published)
        if not kept or query is None:
            return None
        if type(kept[0]) is not LoopCover:
            parts = loop_parts(self.domain, self.tolerance, False)
            cover = None if parts is None else loop_cover(parts)
            if cover is None:
                self._keep(False)
                return None
            kept = self._confirm(cover, *kept)
        cover, confirmed = kept or (None, False)
        return self._decide(cover, query, error, boundary) if confirmed else None

    def walked(self, uv, published, error, boundary, answer):
        """A walk has given ``answer``."""
        kept, query = self.bound._memo.get(("stations", self.tolerance)), _query(uv, published)
        if query is None:
            return
        if kept is None:
            self._keep((query, (error, boundary), answer))
        elif kept and type(kept[0]) is LoopCover and not kept[1]:
            self._confirm(kept[0], query, (error, boundary), answer)

    def _confirm(self, cover, query, asked, answer):
        made = self._decide(cover, query, *asked)
        state = False if made is not None and made != answer else (cover, made is not None)
        self._keep(state)
        return state

    def _decide(self, cover, query, error, boundary):
        support, (low_u, high_u, low_v, high_v) = self.domain.support, query
        radius, height = exact(support.radius), abs(exact(support.height))
        if not 0 <= low_u <= high_u <= 1 or error*1024 > _PAD*min(radius, height):
            return None
        held = cover.count(low_u, high_u, low_v, high_v)
        if held is not None:
            return bool(held) if held < 2 else None
        reach = error+(exact(high_u)-exact(low_u))*7*radius+(exact(high_v)-exact(low_v))*height      # a turn is less than 7
        if 4*reach > exact(self.tolerance) or not cover.touches(low_u, low_v):
            return None
        return True if boundary else boundary       # as ``MaterialDomain.contains_uv`` answers


def _query(uv, published):
    """The binary64 box ``(u low, u high, v low, v high)`` around the two lifts of a station, or None far off the chart."""
    u, v = uv if published is None or published is uv else _hull(uv, published)
    if not -_FAR < u.lo <= u.hi < _FAR or not -_FAR < v.lo <= v.hi < _FAR:
        return None
    return _outward(u.lo, False), _outward(u.hi, True), _outward(v.lo, False), _outward(v.hi, True)


def _outward(value, up):
    """``value`` as a binary64 number not below (``up``) or not above it."""
    made = float(value)
    if up:
        return made if Fraction(made) >= value else math.nextafter(made, math.inf)
    return made if Fraction(made) <= value else math.nextafter(made, -math.inf)


def loop_parts(domain, tolerance, proved):
    """The ``LoopParts`` of the one loop of a full-turn cylinder ``domain`` that a walk has just answered on (its ends,
    chart copies and closure are formed: this only collects them), or None when no cover can be formed."""
    try:
        bound = AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0])
        return _loop_parts(bound, tolerance, proved)
    except (_BudgetExhausted, TrimMembershipRefusal):
        return None


def _loop_parts(bound, length, proved):
    chart, error, tolerance = bound.chart, bound.metric_error, exact(length)
    if type(chart.support) is not Cylinder or abs(chart.sweep) != exact(tau) or error >= _PAD or tolerance < 0:
        return None
    radius, height, sweep = exact(chart.support.radius), abs(chart.height), abs(chart.sweep)
    if radius <= 0 or not height:
        return None
    engine = Canonical(1)
    # The loop is closed at the tolerance, as every walk requires first.
    bound._check_closure(engine, tolerance)
    spans = bound._chain(engine)
    count = len(spans)
    connectors = [bound._connector(engine, spans, position) for position in range(count)]
    stations = [item[k] for item in connectors for k in (1, 2)]
    extent = [max(box[k].hi for box in stations)-min(box[k].lo for box in stations) for k in (0, 1)]
    thin = _THIN*min(extent[0]*sweep*radius, extent[1]*height)
    band = tolerance+2*max(item[k] for item in connectors for k in (3, 4))+max(span._ray_extra(engine) for span in spans)
    if band < 0:
        return None
    # A little more than the proof needs, so its inequalities are strict.
    pads = (_above(band*engine.pi().hi/(radius*(1-error)*sweep)*Fraction(17, 16)+_PAD),
            _above(band/(height*(1-error))*Fraction(17, 16)+_PAD))
    # The spans' chart without the loops bound on it: the parts hold nothing of the walked domain alive.
    bare = replace(chart)
    pieces, edges, visits = [], [], 0
    turned = band*engine.pi().hi/(radius*(1-error))         # the band as an angle
    for position, span in enumerate(spans):
        start, stop = (tuple(map(_coarse, box)) for box in (connectors[position-1][2], connectors[position][1]))
        bounds = _arc_bounds(span, engine, radius) if span.kind == "ellipse" else _line_bounds(span, engine, radius)
        if bounds is None:
            return None
        turn, bend, rise, more_u, more_v = bounds
        visits += 1 if not bend else _arc_visits(span, radius, height, turned+more_u, _VISITS)
        if visits > _VISITS:
            return None
        cuts = 1
        while cuts < _PIECES and (min(turn*radius, rise)/cuts > thin or turn/cuts >= 3):
            cuts *= 2
        if turn/cuts >= 3:
            return None
        if bend:
            # ``rise`` bounds the height's change and, times the sweep, its second derivative.
            more_u += bend/(8*cuts**2)
            more_v += rise*abs(span.coefficients[4])/(8*cuts**2)
        pieces.append((start, stop, cuts, _above(more_u/sweep), _above(more_v/height),
                       None if cuts == 1 else replace(span, chart=bare, source=None, widths=None, alias_span=None)))
        pieces.append((stop, tuple(map(_coarse, connectors[position][2])), 1, Fraction(0), Fraction(0), None))
        edges.append(_span_edge(span, engine, bare, radius, height, error, length))
    return LoopParts(tuple(pieces), pads, tuple(map(_coarse, (_period(engine, chart),)))[0], chart.support, tuple(edges),
                     length, proved)


def _span_edge(span, engine, chart, radius, height, metric, length):
    """The ``SpanEdge`` of a served span, or None when its points are left to the walk (module docstring). It holds the
    exact span and the chart it is read in, whose content the key of the kept cover covers."""
    tolerance, widths = exact(length), span.published_widths(engine)
    if 128*tolerance > radius or span.kind == "ellipse" and abs(span.coefficients[4]) > 6:
        return None
    published = sum(widths)
    if span.kind == "ellipse":
        center, u, v, _start, sweep = span.coefficients
        terms, _ = _rho_terms(center, u, v)
        spread = sum(map(abs, terms[1:]))
        off = max(abs(terms[0]+spread-radius*radius), abs(terms[0]-spread-radius*radius))
        reach = sum(map(abs, (*u, *v)))
        size = sum(map(abs, center))+reach
        # |c'| is at least rho times the angle's rate, both per unit of the arc's angle.
        cross = abs(u[0]*v[1]-u[1]*v[0])-(abs(center[0])+abs(center[1]))*(abs(u[0])+abs(u[1])+abs(v[0])+abs(v[1]))
        if cross <= 0 or cross*cross <= 16*tolerance*reach*radius*radius:
            return None
        copy = span.alias_span
        if copy is not None:                        # its slip from the authored arc (``_arc_bounds``)
            begin, turned = copy.coefficients[3:]
            slip = max(abs(begin-(_start+sweep)), abs(begin+turned-_start))
            published = max(published, sum(copy.published_widths(engine))+slip*reach)
    else:
        first, last = span.coefficients
        squares = [point[0]*point[0]+point[1]*point[1] for point in (first, last)]
        # rho^2 is convex on a straight edge: its least value is at most the squared drift below an end.
        drift = (last[0]-first[0])**2+(last[1]-first[1])**2
        off = max(abs(max(squares)-radius*radius), abs(min(squares)-drift-radius*radius))
        size = sum(map(abs, (*first, *last)))
    size += radius+height
    shell = 4*(off/radius+published)*(1+metric)+4*metric*(tolerance+size)+size/(1 << 45)
    if 64*shell > tolerance:
        return None
    support = chart.support
    return SpanEdge(span.coefficients, tuple(tuple(map(float, item)) if type(item) is tuple else float(item)
                                             for item in span.coefficients), chart,
                    (float(support.start_angle), float(chart.sweep), float(radius), float(chart.height)), metric, length,
                    _outward(shell, True))


def _arc_visits(span, radius, height, near, limit):
    """At most this many visits of the walk halve or clear the elliptic ``span`` for a served query (module docstring);
    more than ``limit`` when no such bound is found. ``near``: the band and the widenings, as an angle."""
    center, u, v, _start, sweep = span.coefficients
    terms, _ = _rho_terms(center, u, v)
    spread = sum(map(abs, terms[1:]))
    low, high = terms[0]-spread, terms[0]+spread
    reach, axial = abs(u[0])+abs(u[1])+abs(v[0])+abs(v[1]), abs(u[2])+abs(v[2])
    cross, off = abs(u[0]*v[1]-u[1]*v[0]), (abs(center[0])+abs(center[1]))*reach
    if low <= 0 or cross <= off:
        return limit+1
    least, most = (cross-off)/high, (cross+off)/low         # of the angle's rate in the arc's angle
    pull = reach*(low+radius*radius)/(2*low*radius)         # A/rho, as rho >= 2 low R/(low+R^2)
    half = abs(sweep)/2
    # The least node that may stay unclear: half of 2**-20 of the height, and of a full turn (more than 6).
    enough = min(height*_PAD/2/axial if axial else half, 3*_PAD/(pull*Fraction(21, 20)))
    count, nodes, node = 1, 1, half
    while node > enough:
        unclear = nodes
        if node*pull <= Fraction(1, 2):
            hold = node*pull*Fraction(21, 20)+near
            copies = (2*half*most+2*hold)//6+1
            unclear = min(nodes, copies*(hold/(node*least)+1))
        count += 2*math.ceil(unclear)
        if count > limit or nodes >= 1 << 53:
            return limit+1
        nodes, node = 2*nodes, node/2
    return count


def _above(value):
    """``value`` rounded up to the grid of ``_coarse``."""
    return Fraction(math.ceil(value*(1 << 64)), 1 << 64)


def loop_cover(parts):
    """The ``LoopCover`` of ``parts``, or None when it cannot be formed."""
    try:
        return _loop_cover(parts)
    except (_BudgetExhausted, TrimMembershipRefusal):
        return None


def _loop_cover(parts):
    rows, owners, (pad_u, pad_v), period = [], [], parts.pads, parts.period
    for place, (start, stop, cuts, more_u, more_v, span) in enumerate(parts.pieces):
        more_u, more_v, left = more_u+pad_u, more_v+pad_v, start
        for index in range(1, cuts+1):
            if index == cuts:
                right = stop
            else:
                engine = Canonical(1)
                right = tuple(map(_coarse, span.uv(engine, engine.box(Fraction(index, cuts)))))
            box = _hull(left, right)
            if box[0].hi-box[0].lo >= Fraction(1, 2)*(1-_PAD):
                return None                     # half a turn: the branch of the angle is not proved
            rows.append((box[0].lo-more_u, box[0].hi+more_u, box[1].lo-more_v, box[1].hi+more_v,
                         float(_midpoint(left[1])), float(_midpoint(right[1]))))
            owners.append(-1 if place % 2 else place//2)
            left = right
    low, high = min(row[0] for row in rows), max(row[1] for row in rows)
    copies = []
    for copy in range(-3, 4):
        shift = sorted((period.lo*copy, period.hi*copy))
        if high+shift[1] < 0 or low+shift[0] > 1:
            continue
        if abs(copy) == 3:
            return None
        copies.append(tuple((_outward(left+shift[0], False), _outward(right+shift[1], True), _outward(bottom, False),
                             _outward(top, True), first, last) for left, right, bottom, top, first, last in rows))
    return LoopCover(tuple(copies), tuple(owners), parts.edges, parts.tolerance, parts.proved)


def _line_bounds(span, engine, radius):
    """``(0, 0, 0, angle, height)`` of a straight span: the widening by its published output (one piece, no bend)."""
    if span.kind != "polynomial" or len(span.coefficients) != 2 or span.alias_span is not None or span.reverse:
        return None
    first, last = span.coefficients
    a, d = first[:2], (last[0]-first[0], last[1]-first[1])
    ad, dd = a[0]*d[0]+a[1]*d[1], d[0]*d[0]+d[1]*d[1]
    # The least of |a + t d|^2 on [0, 1].
    t = 0 if not dd else min(1, max(0, -ad/dd))
    least = a[0]*a[0]+a[1]*a[1]+2*t*ad+t*t*dd
    if least < radius*radius/4 or abs(d[0])+abs(d[1]) > radius*_PAD/2:
        return None                                 # through the axis, or not a ruling: many visits of the walk
    widths = span.published_widths(engine)
    if widths[0]+widths[1] > radius/8:
        return None
    return 0, 0, 0, 4*(widths[0]+widths[1])/radius, widths[2]


def _arc_bounds(span, engine, radius):
    """``(turn, bend, rise, angle, height)`` of an elliptic span over its parameter range: bounds of the angle's change
    and second derivative, of the height's change, and the widening by the published output and the reversed copy."""
    center, u, v, start, sweep = span.coefficients
    terms, slope = _rho_terms(center, u, v)
    if abs(terms[0]-radius*radius)+slope > _ROUND*radius*radius:
        return None                                 # not a plane cut of the cylinder (module docstring)
    reach, axial, s = abs(u[0])+abs(u[1])+abs(v[0])+abs(v[1]), abs(u[2])+abs(v[2]), abs(sweep)
    ratio = 2*reach/radius                          # every radius is at least radius/2
    widths = span.published_widths(engine)
    planar, high = widths[0]+widths[1], widths[2]
    copy = span.alias_span
    if copy is not None:
        if copy.kind != "ellipse" or copy.coefficients[:3] != (center, u, v) or not span.reverse:
            return None
        begin, turned = copy.coefficients[3:]
        # Both read the ellipse at an angle linear in the parameter, so their largest difference is at an end.
        slip = max(abs(begin-(start+sweep)), abs(begin+turned-start))
        widths = copy.published_widths(engine)
        planar, high = max(planar, widths[0]+widths[1]+slip*reach), max(high, widths[2]+slip*axial)
    if planar > radius/8:
        return None
    return s*ratio, s*s*(ratio+2*ratio*ratio), s*axial, 4*planar/radius, high
