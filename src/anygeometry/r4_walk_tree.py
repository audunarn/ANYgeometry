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
angle on a quadrant cut). So the walk neither refuses nor answers Boundary.

The operations of an engine: the walk takes a new one, at every step, when half its limit is used. A step is one span of the seam
lift, one connector of the closure, the two ends of a span or one visit: fewer than eight enclosures of spans and a fixed few
patch points and squared distances of some hundred operations each. An enclosure formed here, with the patch point of a
station, took at most a 32nd of the limit (``_spent``; the largest one met is a 100th), so a step stays within the other half.

It counts the crossings of the ray from the query with the polygon through the middles of its stations. That polygon and
the one of the pieces here run, piece by piece, through convex boxes that hold the exact curve between two stations and not
the query. Both can be moved onto the curve without meeting the query, so they wind equally about it. A piece whose box is
apart in height, or left of the query, does not meet the ray; one right of it does exactly when its two end heights lie on
different sides. The heights are rounded once per station and lie in both boxes beside it. Where the two halves of a
``both_sine`` curve do not meet exactly (their stored anchors differ by rounding), the box of the piece that starts at 1/2 or
runs across it holds both ends (``_cylinder_fold``), and so the segment between them: the curve above is meant with it.

Chart copies. On a full turn the query is counted in every copy the loop can reach, and exactly one may hold it, as in the
walk. On a partial turn only the chart itself is counted; a piece that comes near ``0 <= u <= 1`` from another copy gets no
bounds in angle, and the sector is less than a full turn by a margin, so no query lies at the cut opposite its centre.
"""
from __future__ import annotations

import gc
import math
import struct
import threading
from dataclasses import replace
from fractions import Fraction
from operator import is_
from types import MappingProxyType

import numpy as np

from . import r4_angular_loop as _loop
from .curves import Arc, ArcFrame, Straight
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
#: Fewest queries of a batch that the compiled kernel classifies.
_NATIVE_BATCH = 16
#: The visits per loop that the compiled kernel allows (``native/include/walk.hpp``), which ``_VISITS`` must equal for it to be used.
_KERNEL_VISITS = 1024
#: Added to every widening: far above the rounding of the bounds (chart numbers below ``_FAR``) and of ``pi``.
_SLACK = 2.0**-38
#: Relative widening: far above ``1/(1-_METRIC)`` and the rounding of the pads.
_GROWN = 1.001
_FAR = 64.
_METRIC = Fraction(1, 1 << 20)
#: The chart copies counted on a full turn.
_COPIES = (0, -2, -1, 1, 2)
_NONE = -math.inf, math.inf


# The key. ``(attribute, kind)`` of every stored value that the domain and the walk of a served face read, by holder. A
# value is taken as it is stored: never converted, compared by a method of its own, iterated or entered before its type is
# known. Plain tuples: the parallel planner admits no other stored state of a module.
_POLICY = tuple((name, "number") for name in (
    "length", "merge_length", "coincidence", "healing", "angular", "parameter", "area", "surface_residual",
    "curve_fit_residual", "aabb_padding", "relative_length", "relative_area"))
_CYLINDER = ("radius", "number"), ("height", "number"), ("start_angle", "number"), ("sweep_angle", "number")
_CONE = ("radius_start", "number"), ("radius_end", "number"), *_CYLINDER[1:]
_AXES = ("origin", "numbers"), ("axis", "numbers"), ("radial_direction", "numbers")
_RANGE = ("start_angle", "number"), ("sweep_angle", "number")
_ELLIPSE = ("center", "numbers"), ("u_vector", "numbers"), ("v_vector", "numbers"), *_RANGE
_CROSSING = *_RANGE, ("branch", "whole"), ("parameterization", "text"), ("transform", "rows")
_QUADRIC = _CROSSING
_CROSSED = *_AXES, *_CYLINDER
_RULED = *_AXES, ("radius", "number"), ("slope", "number")
_CONIC = (("kind", "text"), *_AXES[:2], ("radius", "number"), ("slope", "number"), ("matrix", "rows"), ("linear", "numbers"),
          ("constant", "number"), ("u_vector", "numbers"), ("v_vector", "numbers"))
#: Stored vectors of a support, its second direction of the chart included.
_VECTORS = "origin", "axis", "radial_direction", "_circumferential"
#: Longest stored tuple of numbers or of rows, and how often a curve may be the reverse of another.
_LONGEST, _REVERSALS = 4, 4


class _NotStored(Exception):
    """Something read is not of the type a model stores: the face goes to the walk's own route."""


def _exact(value, kind):
    """The value, when its type is exactly ``kind`` (no subclass)."""
    if type(value) is not kind:
        raise _NotStored
    return value


def _row(array):
    """The bits of a stored vector of three binary64 numbers."""
    if type(array) is not np.ndarray or array.dtype != np.float64 or array.shape != (3,):
        raise _NotStored
    return array.tobytes()


def _is_number(value):
    return (type(value) is float or type(value) is np.float64) and math.isfinite(value)


def _is_numbers(value):
    return type(value) is tuple and len(value) <= _LONGEST and all(map(_is_number, value))


def _is_stored(value, kind):
    """Whether the value cannot change in place and is what a model stores under ``kind``. Enters nothing but exact tuples of
    at most ``_LONGEST`` members, two deep."""
    if kind == "number":
        return _is_number(value)
    if kind == "numbers":
        return _is_numbers(value)
    if kind == "rows":
        return type(value) is tuple and len(value) <= _LONGEST and all(map(_is_numbers, value))
    return type(value) is (int if kind == "whole" else str)


class _Content:
    """What a served face's domain and walk read. ``objects``: records, containers and values, compared by identity, so that
    values that only compare equal (1, 1.0 and True; 0.0 and -0.0) are never taken for one another; ``kinds``: of each, None
    where the type was checked at reading. ``bits``: arrays, tags (``str``). ``circles``: per arc, see ``_circle``. ``cut``:
    whether an edge is neither an arc nor straight."""
    __slots__ = ("objects", "kinds", "bits", "circles", "cut")

    def __init__(self):
        self.objects, self.kinds, self.bits, self.circles, self.cut = [], [], [], [], False

    def take(self, *checked):
        self.objects += checked
        self.kinds += [None]*len(checked)

    def read(self, holder, names):
        self.take(holder, type(holder))
        for name, kind in names:
            self.objects.append(getattr(holder, name))
            self.kinds.append(kind)

    def curve(self, curve):
        """Every stored value of a curve and of the curves it reads backwards."""
        kind = type(curve)
        if kind is Straight:
            return self.take(curve)
        if kind is Arc:
            # The range check reads the name of spline controls on any curve: no other attribute may be there.
            if len(vars(curve)) != 1:
                raise _NotStored
            return self.take(curve, _exact(curve.via_vertex, int))
        self.cut = True
        if kind is QuadricIntersectionCurve:
            self.read(curve, _QUADRIC)
            self.read(_exact(curve.first, RuledSupport), _RULED)
            return self.read(_exact(curve.second, QuadricSupport), _CONIC)
        if kind is not EllipticArc and kind is not CylinderIntersectionCurve:
            raise _NotStored
        for _ in range(_REVERSALS):
            if kind is EllipticArc:
                self.read(curve, _ELLIPSE)
            else:
                self.read(curve, _CROSSING)
                self.read(_exact(curve.first, _CylinderSupport), _CROSSED)
                self.read(_exact(curve.second, _CylinderSupport), _CROSSED)
            curve = curve.reversal_of
            if curve is None:
                return None
            _exact(curve, kind)
        raise _NotStored

    def immutable(self):
        """Whether nothing in it can change in place and every number is finite. Asked before a tree is kept under it;
        what is identical to a content that passed needs no second look."""
        return (all(kind is None or _is_stored(value, kind) for value, kind in zip(self.objects, self.kinds))
                and all(math.isfinite(number) for part in (self.bits, *(found or () for found in self.circles))
                        for bits in part if type(bits) is bytes for number in struct.unpack("<%dd" % (len(bits)//8), bits)))


def _shown(view, store):
    """The public view of a store of the model. The walk's own route reads records through the view (a plain attribute) and, for
    its own keys, from the store: served only while the view shows that very store."""
    if type(view) is not MappingProxyType or gc.get_referents(view)[0] is not _exact(store, dict):
        raise _NotStored
    return view


def _circle(kept):
    """The bits of the circle that the model keeps for an arc, which the domain reads and whose arrays are public, or None: the
    model has none yet. Only read: a circle resolved here would let ``_material_domain`` keep a domain a call earlier."""
    if kept is None:
        return None
    if len(_exact(kept, tuple)) != 2:
        raise _NotStored
    frame = _exact(kept[1], ArcFrame)
    if type(frame.radius) is not float or type(frame.sweep) is not float:
        raise _NotStored
    return (_exact(kept[0], int), struct.pack("<2d", frame.radius, frame.sweep), _row(frame.center), _row(frame.e1),
            _row(frame.e2), _row(frame.normal))


def content(model, face):
    """The ``_Content`` that a served face's domain and walk read, or None when the face is not served or something read is not
    of exactly the type a model stores (the walk's own route meets that and reports it). Reads only; never raises."""
    try:
        return _content(model, face)
    except Exception:
        return None


def _content(model, face):
    surface = _exact(face, Face).surface
    scalars = _CYLINDER if type(surface) is Cylinder else _CONE if type(surface) is Cone else None
    if scalars is None:
        return None
    if (face.parameterization is not None and face.parameterization is not surface
            or len(vars(surface)) != len(scalars)+len(_VECTORS)):
        raise _NotStored
    edges, vertices = _shown(model.edges, model._edges), _shown(model.vertices, model._vertices)
    tags, arcs = _exact(model._tags, dict), _exact(model._arc_cache, dict)
    found = _Content()
    found.read(_exact(model.tolerance, TolerancePolicy), _POLICY)
    found.read(surface, scalars)
    found.bits += [_row(getattr(surface, name)) for name in _VECTORS]

    def point(vertex):
        record = _exact(vertices[_exact(vertex, int)], Vertex)
        if _exact(record.id, int) != vertex:
            raise _NotStored
        found.take(vertex, record)
        found.bits.append(_row(record.position))
    loops = _exact(face.loop, tuple), *_exact(face.holes, tuple)
    found.take(face, face.parameterization, face.holes)
    for loop in loops:
        found.take(_exact(loop, tuple))
        for use in loop:
            edge = _exact(edges[_exact(_exact(use, OrientedEdge).edge, int)], Edge)
            if _exact(edge.id, int) != use.edge:
                raise _NotStored
            found.take(use, use.edge, _exact(use.forward, bool), edge)
            found.curve(edge.curve)
            point(edge.start)
            point(edge.end)
            if type(edge.curve) is Arc:
                point(edge.curve.via_vertex)
                found.circles.append(_circle(arcs.get(edge.id)))
            reference = EntityRef("edge", use.edge)
            held = _exact(tags[reference], set) if reference in tags else ()
            found.bits.append(tuple(sorted(_exact(tag, str) for tag in held)))
    return found


def _same(first, second):
    return (first is not None and second is not None and len(first.objects) == len(second.objects)
            and all(map(is_, first.objects, second.objects)) and first.bits == second.bits
            and first.circles == second.circles)


def _resolved(first, second):
    """Whether the contents are the same but for circles that ``first`` had not: the build in between resolves them from the
    vertices, which are the same."""
    return (first is not None and second is not None and len(first.objects) == len(second.objects)
            and all(map(is_, first.objects, second.objects)) and first.bits == second.bits
            and len(first.circles) == len(second.circles)
            and all(old is None or old == new for old, new in zip(first.circles, second.circles)))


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
    piece. Only added to, each by one step that no other thread can divide: a race repeats work, and the first one stays.
    ``adding`` keeps two threads from passing the limit of a face together."""
    __slots__ = ("support", "bounds", "loops", "tolerance", "copies", "halved", "whole", "adding")

    def __init__(self, support, bounds, tolerance):
        self.support, self.bounds, self.tolerance = support, bounds, tolerance
        self.copies = _COPIES if abs(bounds[0].chart.sweep) >= exact(math.tau) else _COPIES[:1]
        self.loops, self.halved, self.whole = {}, {}, 2*sum(len(bound.spans) for bound in bounds)
        self.adding = threading.Lock()              # held for the count and the one step that adds, never while computing

    @property
    def count(self):
        """The pieces kept, the whole spans and connectors of every loop included from the start."""
        return self.whole+2*len(self.halved)

    @staticmethod
    def fits(domain, surface):
        """Whether ``of`` can form a tree of the domain, by its kind alone (a plain sector between arcs has none)."""
        from .material_arrangement import MaterialDomain
        if type(domain) is not MaterialDomain or domain.support is not surface or domain._r4_binding is not None:
            return False
        partial = domain._default_partial_trim
        return partial is None or (type(partial[0]) is AuthoredAngularLoops
                                   and partial[1] is domain.boundaries is partial[0].boundaries)

    @classmethod
    def of(cls, domain, surface, tolerance):
        """The tree of the domain that has just answered, still without pieces, or None when its loops are not walked by
        ``AngularLoop.classify`` in the default route."""
        if not cls.fits(domain, surface):
            return None
        partial = domain._default_partial_trim
        if partial is None:
            chart = domain._stored_angular_chart()
            bounds = [AngularLoop.bind(chart, loop) for loop in domain.boundaries]
        else:
            bounds, chart = partial[0].classifiers, partial[0].chart
        # Below 6.28 the query is never at the cut opposite the centre of a sector.
        if (not 0 < tolerance < 1 or chart.support is not surface or not chart.height
                or not (abs(chart.sweep) < Fraction(628, 100) or abs(chart.sweep) >= exact(math.tau))
                or 2*sum(len(bound.spans) for bound in bounds) > _PIECES
                or 2*max(len(bound.spans) for bound in bounds) > _VISITS        # no query could visit them all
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

    def snapshot(self):
        """``(loops, pieces)``: the kept pieces as the raw arguments of ``backend.walk_classify`` (layout in
        ``reference.walk``), or None while a loop has not been reached by a query. A loop the walk does not answer for
        (``False``) has no rows. Reads only: halves added meanwhile by another thread are either seen whole or not at all."""
        offsets, rows, ends = [0.], [], []
        for index in range(len(self.bounds)):
            roots = self.loops.get(index)
            if roots is None:
                return None
            todo = list(roots) if roots else []
            while todo:                                 # preorder in the order ``_inside`` pops its stack
                piece = todo.pop()
                if type(piece) is int:                  # the end of the subtree of that row
                    ends[piece] = len(rows)
                    continue
                todo.append(len(rows))
                rows.append([0., piece.low, piece.high, piece.first.height, piece.last.height,
                             *(bound for side in piece.sides for bound in side)])
                ends.append(0)
                halves = piece.halves
                if halves:
                    todo += halves
            offsets.append(float(len(rows)))
        pieces = np.array(rows, dtype=np.float64).reshape(len(rows), 5+2*len(self.copies))
        pieces[:, 0] = ends
        return np.array(offsets, dtype=np.float64), pieces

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
                    halves = self._parted(piece)
                    if halves is None:
                        return None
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

    def _parted(self, piece):
        """The two halves of a piece, kept; None: there are too many pieces now; False: it cannot be halved."""
        if piece.span is None or piece.depth >= _DEPTH:
            piece.halves = False
        elif self.count+2 > _PIECES:
            return None
        else:
            halves = self._halved(piece)
            with self.adding:
                if halves:
                    kept = self.halved.get(piece)       # another thread has been faster
                    if kept is None and self.count+2 > _PIECES:
                        return None
                    halves = self.halved.setdefault(piece, halves)
                piece.halves = halves
        return piece.halves

    def _halved(self, piece):
        """The two halves of a piece, or False when it cannot be halved."""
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
        if engine.operations > _loop._RENEW_OPERATIONS//16:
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
    False (the face is not walked by ``AngularLoop.classify``; noted with the tolerance, so that it is not looked at again).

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
        from .model import GeometryModel
        if type(model) is not GeometryModel:            # before anything of it is read
            return None
        key = "tree", int(face_id)
        held = model._material_domain_cache.get(key)
        # Then what costs nothing: a face noted as not walked this way goes to the walk's own route, whatever else holds.
        if (held is not None and held[1] is False and held[0] is model.tolerance
                and type(model._faces) is dict and held[2] is model._faces.get(face_id)
                or not walks_plainly(model) or np.geterr()["under"] != "ignore"):
            return None
        try:
            face = _shown(model.faces, model._faces).get(face_id)
        except Exception:
            return None
        found = content(model, face)
        if found is None:
            return None
        domain = None
        if not found.cut:
            domain = model._material_domain(face_id)
            if not WalkTree.fits(domain, face.surface):
                model._material_domain_cache[key] = model.tolerance, False, face, None
                return cls(model, face, key, None, None, domain)
            before, found = found, content(model, face)
            if not _resolved(before, found):
                return cls(model, face, key, None, None, domain)
        tree = held[1] if held is not None and held[1] and held[2] is face and held[3] is domain and _same(held[0], found) else None
        return cls(model, face, key, found, None if tree and tree.support is not face.surface else tree, domain)

    def known(self, uv, cover=None):
        """Per query of ``uv`` the walk's answer to "certainly inside the material", or None (ask the walk).

        ``cover``: the ``CoverUse`` of the same call. The walk that starts it is not replaced; its caller tells it every
        answer "inside" from here as one of the walk, so its boxes answer from the same query on."""
        tree = self.tree
        if not tree or cover is not None and cover.state is None:
            return [None]*len(uv)
        count = tree.count
        answers = self._classified(tree, uv)
        if answers is None:
            answers = [tree.holds(u, v) for u, v in uv.tolist()]
        if tree.count != count:
            self._limit(tree)
        return answers

    @staticmethod
    def _classified(tree, uv):
        """Classify a warm batch, or return None to use the ordinary Python walk.

        Definite answers use only existing pieces. Refinement for earlier unresolved points
        cannot change a decision made from those pieces. Replay deferrals in input order.
        """
        from . import backend
        # A different visit limit can change which queries are decided.
        if backend._CORE is None or len(uv) < _NATIVE_BATCH or _VISITS != _KERNEL_VISITS:
            return None
        snapshot = tree.snapshot()
        if snapshot is None:
            return None
        points = np.require(uv, dtype=np.float64, requirements=["C", "A"])
        codes = np.full(len(points), np.nan)  # an unwritten answer must fail validation
        backend._native_walk_classify(snapshot[0], snapshot[1], points, codes)
        unresolved = codes == -1.
        if not np.all(unresolved | (codes == 0.) | (codes == 1.)):      # NaN included
            raise ValueError("walk_classify returned a code other than -1, 0 and 1")
        answers = (codes == 1.).tolist()
        for row in np.flatnonzero(unresolved).tolist():                 # only these become Python floats
            u, v = points[row].tolist()
            answers[row] = tree.holds(u, v)
        return answers

    def walked(self, domain):
        """Keep the tree of the domain on which a walk has just answered."""
        if self.tree is not None or self.content is None:
            return
        model, tolerance = self.model, self.model.tolerance.length
        try:
            tree = WalkTree.of(domain, self.face.surface, tolerance) if type(tolerance) is float else None
        except Exception:                           # a loop that is not bound: its answers come from another route
            tree = None
        found = content(model, self.face)
        if (_resolved(self.content, found) and found.immutable() and model._transaction_journal is None
                and model._faces.get(self.key[1]) is self.face):
            self.content, self.tree = found, tree or False
            model._material_domain_cache[self.key] = ((found, tree, self.face, self.domain) if tree else
                                                      (model.tolerance, False, self.face, None))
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
