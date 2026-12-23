"""Kept boundary boxes of one trimmed full-turn cylinder face: a quick, proved "inside" for repeated points.

``AngularLoop.classify`` walks the whole trim in exact arithmetic for every query. A ``LoopCover`` keeps boxes in the chart
that hold the whole trim (exact curves, their published output and the connectors), padded in exact arithmetic beyond the
band the walk uses and rounded outward to binary64. A query is then answered by comparisons of stored floats, with no
rounding at query time.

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
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, replace
from fractions import Fraction
from math import tau

import numpy as np

from .curves import Straight
from .entities import Edge, Face, OrientedEdge
from .exact_curves import EllipticArc
from .exact_predicates import Canonical, _BudgetExhausted, exact
from . import exact_predicates as _predicates, r4_angular_loop as _loop
from .r4_angular_loop import AngularLoop, _coarse, _hull, _midpoint, _period, _rho_terms, _setup_idle, _setup_native
from .r4_trim_membership import TrimMembershipRefusal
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
_VECTORS = ("origin", "axis", "radial_direction", "circumferential_direction")
_SCALARS = ("radius", "height", "start_angle", "sweep_angle")


@dataclass(frozen=True, slots=True)
class LoopCover:
    """Per chart copy, the rows ``(u low, u high, v low, v high, v at start, v at end)`` of the closed chain."""
    copies: tuple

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


@dataclass(frozen=True, slots=True)
class LoopParts:
    """What a walk leaves for the cover: ``pieces`` per span and connector ``(start box, end box, cuts, extra pad in u, in
    v, the exact span to cut or None)``, the ``pads``, the chart ``period`` and the ``support`` the spans read: the parts are
    used only while it is the face's own surface (whose bits are in the content key)."""
    pieces: tuple
    pads: tuple
    period: object
    support: object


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


class CoverUse:
    """The kept cover of one face for one projection call. ``state``: None (no walk has answered Interior yet),
    ``LoopParts`` (one has: the cover is formed from them at the next query), a ``LoopCover``, or False (none can be
    formed).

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
        """The use of the committed face ``face_id``, or None when its queries go to the walk: an open transaction, a
        running change hook, an active recorder, any R4/R3 context or opt-in (``_default_r4_ambient``), another closure
        distance, a replaced helper of the walk (``_setup_native``: a kept answer would hide it), changed work limits or a subclassed model."""
        from .model import GeometryModel, _default_r4_ambient
        if (type(model) is not GeometryModel or model._transaction_journal is not None or model._notifying_hooks
                or not _default_r4_ambient() or _loop._CLOSURE.get() is not None or not _setup_idle() or not _setup_native()
                or (_predicates._MAX_OPERATIONS, _loop._RENEW_OPERATIONS, _loop._CLEARANCE_VISITS) != _LIMITS):
            return None
        face = model._faces.get(face_id)
        content = None if face is None else face_content(model, face)
        return None if content is None else cls(model, face, int(face_id), content)

    def inside(self, u, v):
        """Whether the kept boxes prove the point inside; False: not decided."""
        if type(self.state) is LoopParts:
            self._keep(loop_cover(self.state) or False)
        return type(self.state) is LoopCover and self.state.inside(u, v)

    def walked(self, inside, domain, tolerance):
        """Keep what a completed walk on ``domain`` leaves, after the first Interior."""
        if inside and self.state is None:
            self._keep(loop_parts(domain, tolerance) or False)

    def _keep(self, state):
        self.state = state
        model = self.model
        if (model._transaction_journal is None and model._faces.get(self.key[1]) is self.face
                and face_content(model, self.face) == self.content):
            model._material_domain_cache[self.key] = self.content, state


def _outward(value, up):
    """``value`` as a binary64 number not below (``up``) or not above it."""
    made = float(value)
    if up:
        return made if Fraction(made) >= value else math.nextafter(made, math.inf)
    return made if Fraction(made) <= value else math.nextafter(made, -math.inf)


def loop_parts(domain, tolerance):
    """The ``LoopParts`` of the one loop of a full-turn cylinder ``domain`` that a walk has just answered on (its ends,
    chart copies and closure are formed: this only collects them), or None when no cover can be formed."""
    try:
        bound = AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0])
        return _loop_parts(bound, exact(tolerance))
    except (_BudgetExhausted, TrimMembershipRefusal):
        return None


def _loop_parts(bound, tolerance):
    chart, error = bound.chart, bound.metric_error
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
    pieces, visits = [], 0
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
    return LoopParts(tuple(pieces), pads, tuple(map(_coarse, (_period(engine, chart),)))[0], chart.support)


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
    rows, (pad_u, pad_v), period = [], parts.pads, parts.period
    for start, stop, cuts, more_u, more_v, span in parts.pieces:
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
    return LoopCover(tuple(copies))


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
