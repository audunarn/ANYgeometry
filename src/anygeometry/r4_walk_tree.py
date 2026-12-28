"""Kept boundary pieces of one trimmed cylinder or cone face: the answers of the exact walk, by comparisons of floats.

``AngularLoop._classify`` halves every boundary span until each piece is clear of the query. The pieces are the same dyadic
ones for every query, and so are their enclosures (``_Span.uv_rho``). A ``WalkTree`` keeps those a query needed, with bounds
in binary64, and halves further when a later query needs it. It answers only what the walk is proved to answer, and only
Interior or Exterior: a query near the trim, a refusal and every doubt are left to the walk. Unlike ``r4_loop_cover`` it
has no accepted difference.

The pieces. The box of a piece holds the walk's own box of it: the enclosure of the span over the piece, hulled with those
of its two end stations. It is widened so that a query outside the widened box, with ``b`` the tolerance plus the largest
radial error or ray extra of the piece and its stations, ``e`` the metric error and ``H`` the height, is

- apart in height by more than ``b/(|H| sqrt(1-e))``, so ``(1-e) axial^2 > b^2``; every branch of ``AngularLoop._clear`` that
  is reached (a cylinder; a cone, where the radii of the piece are given or its patch radii are positive) adds only terms
  that are not negative; or
- apart in angle, in every chart copy, by more than ``w = b pi/(2 sqrt(r s (1-e)))``: ``r`` is the least radius of the support
  over the heights of the widened box (else the query is apart in height), ``s`` the least of the piece's own radii and of the
  support's over the box. With ``sin(x/2) >= x/pi`` on ``[0, pi]`` the angular term ``4 r s sin(w/2)^2`` exceeds ``b^2/(1-e)``.

A piece for which neither can be shown has no bounds: it is clear of nothing and is halved.

Proof that the walk answers the same. Let every piece reached here be clear of the query. A piece the walk halves is not
clear by its own test, so it is halved here as well: the walk visits no other pieces, at most ``_VISITS`` of them (its limit is
4096) and none below ``_DEPTH`` (its limit is 54). Every station it forms has been formed here without a refusal, with its patch
point, and lies in the boxes of two neighbouring clear pieces, whose ``b`` holds its errors: it is clear, and beyond the band
from its patch point as well, so it is not on the boundary. The same holds for the ends of the spans; the connectors are
tested here as the walk tests them. The closure of a loop does not depend on the query and is certified before its first
answer (``AngularLoop.require_closed``). The sine and cosine of the query's own angle always exist (``section_sincos`` halves an
angle on a quadrant cut). Each enclosure takes at most an eighth of the operations of an engine, and the walk takes a new one
when half are used. So the walk neither refuses nor answers Boundary.

It counts the crossings of the ray from the query with the polygon through the middles of its stations. That polygon and
the one of the pieces here run, piece by piece, through convex boxes that hold the exact curve between two stations and not
the query. Both can be moved onto the curve without meeting the query, so they wind equally about it. A piece whose box is
apart in height, or left of the query, does not meet the ray; one right of it does exactly when its two end heights lie on
different sides. The heights are rounded once per station and lie in both boxes beside it.

Chart copies. On a full turn the query is counted in every copy the loop can reach, and exactly one may hold it, as in the
walk. On a partial turn only the chart itself is counted; a piece that comes near ``0 <= u <= 1`` from another copy gets no
bounds in angle, and the sector is less than a full turn by a margin, so no query lies at the cut opposite its centre.
"""
from __future__ import annotations

import math
from dataclasses import fields, replace
from fractions import Fraction
from operator import is_

import numpy as np

from . import r4_angular_loop as _loop
from .curves import Arc, Straight
from .entities import Edge, EntityRef, Face, OrientedEdge, Vertex
from .exact_curves import CylinderIntersectionCurve, EllipticArc, _CylinderSupport
from .exact_predicates import Canonical, _BudgetExhausted, exact
from .quadric_algebra import QuadricSupport, RuledSupport
from .quadric_curves import QuadricIntersectionCurve
from .r4_angular_loop import AngularLoop, AuthoredAngularLoops
from .r4_loop_cover import walks_plainly
from .surfaces import Cone, Cylinder
from .tolerance import TolerancePolicy

#: Pieces halved at most this often, pieces visited for one query, kept for one face and for all faces of a model.
_DEPTH, _VISITS, _PIECES, _TOTAL = 16, 1024, 2048, 1 << 15
#: Added to every widening: far above the rounding of the bounds (chart numbers below ``_FAR``) and of ``pi``.
_SLACK = 2.0**-38
#: Relative widening: far above ``1/(1-_METRIC)`` and the rounding of the pads.
_GROWN = 1.001
_FAR = 64.
_METRIC = Fraction(1, 1 << 20)
#: The chart copies counted on a full turn.
_COPIES = (0, -2, -1, 1, 2)
_NONE = -math.inf, math.inf


def _names(cls):
    """The stored fields of a class but those that are read on their own."""
    return tuple(item.name for item in fields(cls) if item.name not in ("first", "second", "reversal_of"))


# Plain names in tuples: the parallel planner admits no other stored state of a module.
_ELLIPSE, _CROSSING, _CROSSED = _names(EllipticArc), _names(CylinderIntersectionCurve), _names(_CylinderSupport)
_QUADRIC, _RULED, _CONIC = _names(QuadricIntersectionCurve), _names(RuledSupport), _names(QuadricSupport)
_CYLINDER = "radius", "height", "start_angle", "sweep_angle"
_CONE = "radius_start", "radius_end", "height", "start_angle", "sweep_angle"
_POLICY = _names(TolerancePolicy)


def _read(holder, names):
    return [type(holder), *[getattr(holder, name) for name in names]]


def _stored(curve):
    """Every stored number of a curve, with the classes that hold them; None: its faces are not served."""
    kind = type(curve)
    if kind is Straight:
        return [kind]
    if kind is Arc:
        # The range check reads the name of spline controls on any curve: an ``Arc`` with another attribute is not served.
        return [kind, curve.via_vertex] if type(curve.via_vertex) is int and len(vars(curve)) == 1 else None
    if kind is EllipticArc:
        found = _read(curve, _ELLIPSE)
    elif kind is CylinderIntersectionCurve:
        found = _read(curve, _CROSSING)+_read(curve.first, _CROSSED)+_read(curve.second, _CROSSED)
    elif kind is QuadricIntersectionCurve:
        return _read(curve, _QUADRIC)+_read(curve.first, _RULED)+_read(curve.second, _CONIC)
    else:
        return None
    if curve.reversal_of is None:
        return found
    authored = _stored(curve.reversal_of) if type(curve.reversal_of) is kind else None
    return None if authored is None else found+authored


def _frozen(value):
    """Whether the value cannot change in place: a plain number, text, class or None, or a plain tuple of such."""
    return (type(value) in (float, int, str, bool, bytes, type(None), np.float64) or type(value) is type
            or type(value) is tuple and all(map(_frozen, value)))


def _row(array):
    """The bits of a stored vector of three binary64 numbers, or None."""
    return array.tobytes() if type(array) is np.ndarray and array.dtype == np.float64 and array.shape == (3,) else None


def _circle(model, edge):
    """The bits of the arc's circle that the model keeps, which the domain reads and whose arrays are public, or None: the
    model has none yet. Only read: a circle resolved here would let ``_material_domain`` keep a domain a call earlier."""
    kept = model._arc_cache.get(edge.id)
    if kept is None:
        return None
    frame = kept[1]
    found = kept[0], _row(frame.center), _row(frame.e1), _row(frame.e2), float.hex(frame.radius), float.hex(frame.sweep)
    if None in found or type(found[0]) is not int:
        raise TypeError("a circle that is not a stamp, three vectors and two numbers")
    return found


def content(model, face):
    """``(objects, values, circles, cut)`` that a served face's domain and walk read, or None when the face is not served or its
    data cannot be read or are not of the types a model stores (the walk's own route meets that and reports it).

    ``objects`` are immutable (``_frozen``, shown when a tree is kept) and compared by identity, ``values`` by value: ids (of
    type ``int``), directions (``bool``), tags (``str``) and the bits of every array. ``circles``: per arc, see ``_circle``.
    ``cut``: whether an edge is neither an arc nor straight."""
    try:
        return _content(model, face)
    except Exception:
        return None


def _content(model, face):
    surface, policy = face.surface, model._tolerance
    scalars = _CYLINDER if type(surface) is Cylinder else _CONE if type(surface) is Cone else None
    if (scalars is None or type(face) is not Face or type(policy) is not TolerancePolicy
            or (face.parameterization is not None and face.parameterization is not surface)
            or len(vars(surface)) != len(scalars)+4):
        return None
    objects = [*_read(policy, _POLICY), *_read(surface, scalars)]
    values = [_row(surface.origin), _row(surface.axis), _row(surface.radial_direction),
              _row(surface.circumferential_direction)]                  # stored as well
    edges, vertices, tags, circles, cut = model._edges, model._vertices, model._tags, [], False

    def point(vertex):
        """The id of a vertex and the bits of its position; None in it: not of the stored types."""
        record = vertices[vertex]
        known = type(vertex) is int and type(record) is Vertex and type(record.id) is int and record.id == vertex
        return (vertex, _row(record.position)) if known else (None,)
    for loop in (face.loop, *face.holes):
        values.append(len(loop))
        for use in loop:
            edge = edges[use.edge]
            curve = edge.curve
            stored = _stored(curve)
            if (stored is None or type(use) is not OrientedEdge or type(use.edge) is not int or type(use.forward) is not bool
                    or type(edge) is not Edge or type(edge.id) is not int or edge.id != use.edge):
                return None
            objects += stored
            values += (use.edge, use.forward, *point(edge.start), *point(edge.end))
            if type(curve) is Arc:
                values += point(curve.via_vertex)
                circles.append(_circle(model, edge))
            elif type(curve) is not Straight:
                cut = True
            held = tags.get(EntityRef("edge", use.edge))
            if held:
                if any(type(tag) is not str for tag in held):
                    return None
                values.append(tuple(sorted(held)))
    return None if None in values else (objects, values, circles, cut)


def _same(first, second):
    return (first is not None and second is not None and len(first[0]) == len(second[0])
            and all(map(is_, first[0], second[0])) and first[1:] == second[1:])


def _resolved(first, second):
    """Whether the contents are the same but for circles that ``first`` had not: the build in between resolves them from the
    vertices, which are the same."""
    return (first is not None and second is not None and len(first[2]) == len(second[2])
            and _same((*first[:2], [old and new for old, new in zip(first[2], second[2])], first[3]), second))


class _Station:
    """An end of a piece: its chart box rounded outward, its largest error, its least radius and its one rounded height."""
    __slots__ = ("box", "error", "radius", "height")

    def __init__(self, box, error, radius, height):
        self.box, self.error, self.radius, self.height = box, error, radius, height


class _Piece:
    """A piece of a span (``span`` None: a connector, never halved) with its widened bounds, in u per chart copy.
    ``halves``: None while it has not been halved, False when it cannot be."""
    __slots__ = ("span", "lower", "upper", "depth", "first", "last", "low", "high", "sides", "halves")

    def __init__(self, span, lower, upper, depth, first, last, bounds):
        self.span, self.lower, self.upper, self.depth = span, lower, upper, depth
        self.first, self.last, self.halves = first, last, None
        self.low, self.high, self.sides = bounds


def _down(value):
    return math.nextafter(float(value), -math.inf)


def _up(value):
    return math.nextafter(float(value), math.inf)


def _least(radius):
    """The least radius of the points in a box of radii, rounded down but not below 0 (None: they lie on the support)."""
    return math.inf if radius is None else max(0., _down(radius.lo)) if radius.lo >= 0 else -1.


def _hulled(*boxes):
    lefts, rights, lows, highs = zip(*boxes)
    return min(lefts), max(rights), min(lows), max(highs)


class WalkTree:
    """The kept pieces of the loops of one face (module docstring). ``loops``: per loop that a query has
    reached its whole spans and connectors, or False when its queries are left to the walk. ``halved``: the halves of a piece, by the
    piece. Only added to, each by one step that no other thread can divide: a race repeats work, and the first one stays."""
    __slots__ = ("support", "bounds", "loops", "tolerance", "copies", "halved", "whole")

    def __init__(self, support, bounds, tolerance):
        self.support, self.bounds, self.tolerance = support, bounds, tolerance
        self.copies = _COPIES if abs(bounds[0].chart.sweep) >= exact(math.tau) else _COPIES[:1]
        self.loops, self.halved, self.whole = {}, {}, 2*sum(len(bound.spans) for bound in bounds)

    @property
    def count(self):
        """The pieces kept, the whole spans and connectors of every loop included from the start."""
        return self.whole+2*len(self.halved)

    @classmethod
    def of(cls, domain, surface, tolerance):
        """The tree of the domain that has just answered, still without pieces, or None when its loops are not walked by
        ``AngularLoop.classify`` in the default route."""
        from .material_arrangement import MaterialDomain
        if type(domain) is not MaterialDomain or domain.support is not surface or domain._r4_binding is not None:
            return None
        partial = domain._default_partial_trim
        if partial is None:
            chart = domain._stored_angular_chart()
            bounds = [AngularLoop.bind(chart, loop) for loop in domain.boundaries]
        elif type(partial[0]) is AuthoredAngularLoops and partial[1] is domain.boundaries is partial[0].boundaries:
            bounds, chart = partial[0].classifiers, partial[0].chart
        else:
            return None
        # Below 6.28 the query is never at the cut opposite the centre of a sector.
        if (not 0 < tolerance < 1 or chart.support is not surface or not chart.height
                or not (abs(chart.sweep) < Fraction(628, 100) or abs(chart.sweep) >= exact(math.tau))
                or 2*sum(len(bound.spans) for bound in bounds) > _PIECES
                or any(bound.metric_error > _METRIC for bound in bounds)):
            return None
        # Copies without the enclosures and bindings of the walk: they hold the support and the curves, no domain.
        chart = replace(chart)

        def bare(span):
            other = span.alias_span
            return replace(span, chart=chart, alias_span=None if other is None else replace(other, chart=chart))
        return cls(surface, tuple(AngularLoop(chart, tuple(map(bare, bound.spans)), bound.metric_error)
                                  for bound in bounds), tolerance)

    def holds(self, u, v):
        """The walk's answer to "certainly inside the material", or None when it is not proved here."""
        if not (0. <= u <= 1. and 0. <= v <= 1.):
            return None
        for index in range(len(self.bounds)):
            inside = self._inside(index, u, v)
            if inside is None:
                return None
            if inside == bool(index):               # outside the outer loop, or inside a hole
                return False
        return True

    def _inside(self, index, u, v):
        roots = self.loops.get(index)
        if roots is None:
            roots = self.loops.setdefault(index, self._roots(self.bounds[index]))
        if not roots:
            return None
        todo, odd, visits = list(roots), [False]*len(self.copies), 0
        while todo:
            piece = todo.pop()
            visits += 1
            if visits > _VISITS:
                return None
            if v < piece.low or v > piece.high:
                continue
            if any(left <= u <= right for left, right in piece.sides):
                halves = piece.halves
                if halves is None:
                    halves = self._halved(piece)
                    if halves is None:
                        return None
                    if halves:
                        halves = self.halved.setdefault(piece, halves)
                    piece.halves = halves
                if not halves:
                    return None
                todo += halves
            elif (piece.first.height > v) != (piece.last.height > v):
                for copy, (left, _right) in enumerate(piece.sides):
                    odd[copy] ^= u < left
        holding = sum(odd)
        return None if holding > 1 else holding == 1

    def _roots(self, bound):
        """The whole spans and the connectors of a loop, or False. Its closure is certified here."""
        try:
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                bound.require_closed(self.tolerance)
                spans = bound._chain(Canonical(1))
                ends = [[self._station(span, Fraction(end)) for end in (0, 1)] for span in spans]
                pieces = [self._piece(span, Fraction(0), Fraction(1), 0, *pair) for span, pair in zip(spans, ends)]
                for (_, last), (first, _) in zip(ends, ends[1:]+ends[:1]):
                    bounds = self._bounds(_hulled(first.box, last.box), self.tolerance+first.error+last.error, None)
                    pieces.append(_Piece(None, None, None, 0, last, first, bounds or self._unbounded()))
        except Exception:                           # the walk meets the same and reports it itself
            return False
        return tuple(pieces)

    def _halved(self, piece):
        """The two halves of a piece; None: there are too many pieces now; False: it cannot be halved."""
        if piece.span is None or piece.depth >= _DEPTH:
            return False
        if self.count+2 > _PIECES:
            return None
        middle = (piece.lower+piece.upper)/2
        try:
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                station = self._station(piece.span, middle)
                halves = (self._piece(piece.span, piece.lower, middle, piece.depth+1, piece.first, station),
                          self._piece(piece.span, middle, piece.upper, piece.depth+1, station, piece.last))
        except Exception:                           # a station the walk refuses at, or an error it reports itself
            return False
        return halves

    def _station(self, span, parameter):
        """The station the walk forms at ``parameter``; it refuses where the walk does, its patch point included."""
        engine = Canonical(1)
        uv, error, radius, extra = span.uv_rho(engine, engine.box(parameter))
        _loop._local_patch(engine, span.chart, uv)
        self._spent(engine, span)
        u, v = uv
        return _Station((_down(u.lo), _up(u.hi), _down(v.lo), _up(v.hi)), _up(max(0, error, extra)),
                        _least(radius), float((v.lo+v.hi)/2))

    def _piece(self, span, lower, upper, depth, first, last):
        engine, bounds = Canonical(1), None
        try:
            (u, v), _, radius, extra = span.uv_rho(engine, engine.box(lower, upper), radial=False)
            box = _hulled((_down(u.lo), _up(u.hi), _down(v.lo), _up(v.hi)), first.box, last.box)
            bounds = self._bounds(box, self.tolerance+max(_up(extra), first.error, last.error),
                                  min(first.radius, last.radius, _least(radius)))
        except _BudgetExhausted:
            pass                                    # the walk halves such a piece
        self._spent(engine, span)
        return _Piece(span, lower, upper, depth, first, last, bounds or self._unbounded())

    @staticmethod
    def _spent(engine, span):
        """Refuse an enclosure that could bring the walk's engine to its limit; drop what the span remembers."""
        if engine.operations > _loop._RENEW_OPERATIONS//4:
            raise _BudgetExhausted()
        span._memo.clear()
        if span.alias_span is not None:
            span.alias_span._memo.clear()

    def _unbounded(self):
        return (*_NONE, (_NONE,)*len(self.copies))

    def _bounds(self, box, band, least):
        """``(low, high, sides)`` of a chart box, widened; None: clear of nothing. ``least`` is the least radius of its
        points (infinite, or None for a connector: they are taken on the support)."""
        chart, support = self.bounds[0].chart, self.support
        left, right, low, high = box
        if not (max(map(abs, box)) < _FAR and 0 < band < math.inf):
            return None
        radii = (support.radius,)*2 if type(support) is Cylinder else (support.radius_start, support.radius_end)
        radii = tuple(map(float, radii))
        tiny = max(map(abs, radii))*1e-9

        def radius(*heights):
            """The least radius of the support over the heights, rounded down; not positive near a tip."""
            return min(radii[0]+height*(radii[1]-radii[0]) for height in heights)-tiny
        patch = radius(low, high)
        given = least is not None and least < math.inf
        if least < 0 if given else patch <= 0:
            return None                             # ``_clear`` may answer False there, at any distance
        height, sweep = abs(float(chart.height)), abs(float(chart.sweep))
        pad = _GROWN*band/height+_SLACK
        low, high = low-pad, high+pad
        own = min(least, patch) if given else patch
        near = radius(max(0., low), min(1., high)) if low <= 1. and high >= 0. else patch
        if own <= 0 or near <= 0:
            return low, high, (_NONE,)*len(self.copies)
        pad = _GROWN*band*math.pi/(2*math.sqrt(own*near))/sweep+_SLACK
        left, right, period = left-pad, right+pad, math.tau/sweep
        reach = len(self.copies)//2+1               # the nearest copy that is not counted stays away from 0 <= u <= 1
        if not (left > 1-reach*period+_SLACK and right < reach*period-_SLACK):
            return low, high, (_NONE,)*len(self.copies)
        return low, high, tuple((left+copy*period, right+copy*period) for copy in self.copies)


class TreeUse:
    """The kept tree of one face for one projection call. ``tree``: None (no walk has answered yet), a ``WalkTree``, or
    False (the face is not walked by ``AngularLoop.classify``; kept so that it is not looked at again).

    Kept in the model's own cache, which every transaction, rollback and clone clears, under the face's content, and only when
    that reads the same after the walk. No lock: two threads can only repeat work.

    ``domain``: what ``_material_domain`` has given for this call, asked before the tree when the model may keep the domain (a
    face of arcs and straight edges). It then answers from the domain it has kept, by a key of its own, so the tree must be the
    one of that very domain; and whether it keeps one depends on the calls before, so it is asked in every call."""
    __slots__ = ("model", "face", "key", "content", "tree", "domain")

    def __init__(self, model, face, key, found, tree, domain):
        self.model, self.face, self.key, self.content, self.tree, self.domain = model, face, key, found, tree, domain

    @classmethod
    def of(cls, model, face_id):
        """The use of the committed face, or None when its queries go to the walk (``walks_plainly``; also while the caller
        has NumPy report underflow, which a walk may meet). Raises what ``_material_domain`` raises."""
        key = "tree", int(face_id)
        face, held = model._faces.get(face_id), model._material_domain_cache.get(key)
        if (face is None or held is not None and held[1] is False and held[2] is face or not walks_plainly(model)
                or np.geterr()["under"] != "ignore"):
            return None
        found = content(model, face)
        if found is None:
            return None
        domain = None
        if not found[3]:
            domain = model._material_domain(face_id)
            before, found = found, content(model, face)
            if not _resolved(before, found):
                return cls(model, face, key, None, None, domain)
        tree = held[1] if held is not None and held[2] is face and held[3] is domain and _same(held[0], found) else None
        return cls(model, face, key, found, None if tree and tree.support is not face.surface else tree, domain)

    def known(self, uv, cover=None):
        """Per query of ``uv`` the walk's answer to "certainly inside the material", or None (ask the walk).

        ``cover``: the ``CoverUse`` of the same call. The walk that starts it is not replaced; its caller tells it every
        answer "inside" from here as one of the walk, so its boxes answer from the same query on."""
        tree = self.tree
        if not tree or cover is not None and cover.state is None:
            return [None]*len(uv)
        count, answers = tree.count, [tree.holds(u, v) for u, v in uv.tolist()]
        if tree.count != count:
            self._limit(tree)
        return answers

    def walked(self, domain):
        """Keep the tree of the domain on which a walk has just answered."""
        if self.tree is not None or self.content is None:
            return
        model, tolerance = self.model, self.model._tolerance.length
        try:
            tree = WalkTree.of(domain, self.face.surface, tolerance) if type(tolerance) is float else None
        except Exception:                           # a loop that is not bound: its answers come from another route
            tree = None
        found = content(model, self.face)
        if (_resolved(self.content, found) and _frozen(tuple(map(tuple, found[:3]))) and model._transaction_journal is None
                and model._faces.get(self.key[1]) is self.face):
            self.content, self.tree = found, tree or False
            model._material_domain_cache[self.key] = found if tree else None, self.tree, self.face, self.domain
            if tree:
                self._limit(tree)

    def _limit(self, tree):
        """Drop the oldest trees of the model while all of them hold more than ``_TOTAL`` pieces."""
        cache = self.model._material_domain_cache
        held = [(key, entry[1]) for key, entry in cache.copy().items()
                if type(key) is tuple and key[0] == "tree" and entry[1] and entry[1] is not tree]
        total = tree.count+sum(other.count for _, other in held)
        for key, other in held:
            if total <= _TOTAL:
                break
            cache.pop(key, None)
            total -= other.count
