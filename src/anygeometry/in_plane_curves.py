"""Plane faces trimmed by curves of NURBS surfaces that lie in the plane (bow probe, response 3).

A bulkhead at the aft edge of a bow patch, or the centreline plane through its stem and keel, is a plane face
bounded by ``CurveOnSurface`` edges. Such a face was accepted from 17 samples per edge; here its
boundary is decided in exact rational arithmetic on the stored binary64 data (no approximate trims). Validation asks for
both: the sampled check follows this one and still refuses what it did (samples closer than the length tolerance, such as
the arms of a narrow fold, which the cone test of (4) does not see; decision 246).

1. Every ``CurveOnSurface`` edge becomes exact rational Bezier pieces: the pcurve's spans, cut at the
   support's knot lines, composed with the support by exact interpolation (``curve_pieces``). Exact, not the
   float ``evaluate``. Where a pcurve that is not a straight chart segment crosses a knot line at a parameter that is not
   found exactly, the pieces on both sides are exact up to a tiny enclosure of the crossing, in which the curve must stay
   within ``2**-50`` of its size of one point (``JOIN``); they are joined there.
2. A piece lies *exactly* in the plane when every homogeneous control does (Bernstein polynomials are
   independent: also necessary), or *within* the surface residual when, after halving where needed, every control is (convex
   hull, positive weights). Anything else refuses. Pieces within the residual are projected onto the plane.
3. The closed boundary: every vertex is projected onto the plane, and a curve's end control is moved to its
   vertex's projection. Within a loop this moves no point of the curve by more than the end's distance from the
   vertex, which may be at most the length tolerance. What is certified is this boundary (in the plane: distances to the
   stored curves are measured after their projection), in such a way that the stored
   curves can meet only near a vertex (4), or inside an enclosure of (1).
4. That boundary is certified as in ``_planar_spline_embedding``: pieces monotone in one coordinate, neighbours
   separated by a cone at their joint, all other pairs apart by more than the length tolerance plus twice the largest
   end movement (or only apart, when the boundary between them is shorter than that), holes nested by exact parity. Where
   ends moved, neighbours are also certified with their ends as stored: they, and the parts of one curve,
   may meet only near a vertex: within the length tolerance plus twice the largest end movement. With positive
   weights the projected control points of a rational piece bound it exactly as a polynomial's do (convex hull and
   variation diminution), so the same tests hold; only the halving is homogeneous.
5. Each loop's direction and non-zero area, from the exact chord polygon and exact bounds of the rest.

``face_moments`` integrates the same closed boundary, and only when every piece is exactly in the plane and no
vertex or curve end is moved by more than rounding (``_closed_to_rounding``). Anything undecided refuses.
Faces that also have arcs, splines or world NURBS curves are outside this module (``curves.has_certified_boundary``): they are sampled
as before and have no moments.
"""
from __future__ import annotations

from fractions import Fraction as Q
import math
import threading

import numpy as np

from ._budget_provenance import denial_mark, note_entry
from ._planar_spline_embedding import _Budget, _cone_separated, _split
from .curves import Straight
from .errors import GeometryError
from .plane_nurbs import charge_split, depth_limit

MAX_COMPOSED_DEGREE = 64        # e.g. a cubic pcurve across a (10, 10) patch
MAX_NET = 1 << 17               # controls of one support reconstructed exactly
MAX_FACE_CONTROLS = 1 << 19     # controls read in exact arithmetic for one face, all edges together
PRIMES = (2 ** 521 - 1, 2 ** 1279 - 1)     # a common root is looked for modulo the first (the second: a longer fraction), and checked
WEIGHT_HALVINGS = 48
WEIGHT_RATIO = 16               # between the control weights of one piece, so that its control points stay near it
BOXES = 1 << 16                 # as the planar spline certificate
MAX_MOMENT_PIECES = 4096
MAX_CROSSINGS = 1024            # knot lines within the box of one part of a curved pcurve
# A crossing of a knot line that is not found exactly is enclosed, and the two sides are joined at one end of the enclosure.
# What is promised is the join: every polynomial the curve may follow there stays within ``JOIN`` of the curve's size of the
# joint, below the rounding of the coordinates (2**-49 is allowed at a vertex). The width follows from it: these parameter
# widths are tried in turn (the first serves unless the curve runs 2**30 times its size per unit parameter), else it refuses.
JOIN = Q(1, 2 ** 50)
CROSSINGS = tuple(Q(1, 2 ** k) for k in (80, 160, 320, 640))


# ------------------------------------------------------------------ exact pieces of a curve on a surface


def _bezier_spans(degree, knots, points, low, high):
    """Exact Bezier nets of the homogeneous B-spline over ``[low, high]``, per non-empty knot span."""
    from .nurbs import _exact_refine
    cuts = sorted({low, high} | {k for k in knots if low < k < high})
    for a, b in zip(cuts, cuts[1:]):
        _knots, refined, active = _exact_refine(degree, list(knots), list(points), a, b)
        yield tuple(refined[i] for i in active)


def curve_pieces(curve, spend=lambda controls: None) -> tuple:
    """Exact homogeneous Bezier nets ``(w x, w y, w z, w)`` of the edge curve, in parameter order.

    ``spend(controls)`` is called before the support's net is read exactly."""
    from .exact_levels import _bernstein_to_power, _roots_in_unit, _value
    from .face_moments import _exact_power_on_unit
    from .nurbs import _exact_basis, _exact_span
    support, pcurve = curve.support, curve.pcurve
    size = len(support.controls) * len(support.controls[0])
    if size > MAX_NET:
        raise GeometryError(f"a support with {size} controls is above the exact limit of {MAX_NET}")
    spend(size + len(pcurve.controls))
    net = support.exact_net()
    axes = []
    for degree, knots, count, bounds in ((support.degree_u, support.knots_u, len(net), support.u_range),
                                         (support.degree_v, support.knots_v, len(net[0]), support.v_range)):
        axes.append((degree, [Q(k) for k in knots], count, Q(bounds[0]), Q(bounds[1])))
    matrix = [[Q(float(x)) for x in row] for row in curve.transform]
    weights = pcurve.weights if pcurve.weights is not None else (1.0,) * len(pcurve.controls)
    controls = []
    for (a, b), w in zip(pcurve.controls, weights):           # homogeneous, already in the support's knot coordinates
        w = Q(w)
        mapped = [r0 + Q(x) * (r1 - r0) for x, (_p, _k, _n, r0, r1) in zip((a, b), axes)]
        controls.append((mapped[0] * w, mapped[1] * w, w))

    def on_support(u, v, spans=(None, None)):
        """The homogeneous support point; ``spans``: with the polynomial of that knot rectangle, also outside it."""
        parts = []
        for value, span, (degree, knots, count, _r0, _r1) in zip((u, v), spans, axes):
            if span is None:
                span = _exact_span(degree, knots, count, value)
            parts.append((span - degree, _exact_basis(degree, knots, span, value)))
        (i0, bu), (j0, bv) = parts
        total = [Q(0)] * 4
        for i, x in enumerate(bu):
            if x:
                for j, y in enumerate(bv):
                    if y:
                        c = x * y
                        total = [t + c * h for t, h in zip(total, net[i0 + i][j0 + j])]
        return total

    def parts_of(net, width):
        """A curved chart piece as ``(part, spans)``, each part on one side of every knot line of the support.

        Cut at every crossing of a knot line (touching one is no crossing). A crossing that is not found exactly is
        enclosed in a parameter interval of that width: the parts end at it on both sides."""
        crossings, lines = [], 0
        for k, (degree, knots, count, _r0, _r1) in enumerate(axes):
            values = [h[k] / h[2] for h in net]
            inside = sorted({knot for knot in knots if min(values) < knot < max(values)})
            lines += len(inside)
            if lines > MAX_CROSSINGS:
                raise GeometryError("a curved pcurve passes too many knot lines of its support")
            for knot in inside:
                power = _bernstein_to_power([h[k] - knot * h[2] for h in net])
                for low_end, high_end, factor in _roots_in_unit(power):
                    if low_end == high_end:
                        if 0 < low_end < 1:
                            crossings.append((low_end, high_end))
                    elif (_value(power, low_end) > 0) != (_value(power, high_end) > 0):
                        root = _rational_root(factor, low_end, high_end)
                        crossings.append(_enclosed_root(factor, low_end, high_end, width) if root is None else (root, root))
        merged = []
        for low_end, high_end in sorted(crossings):
            if merged and low_end <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(high_end, merged[-1][1])
            else:
                merged.append((low_end, high_end))
        parts, start = [], Q(0)
        for low_end, high_end in merged + [(Q(1), Q(1))]:
            part, chosen = _restrict(net, start, low_end), []
            points = [_casteljau(part, Q(j, 97)) for j in range(1, 97, 5)]
            for k, (degree, knots, count, _r0, _r1) in enumerate(axes):
                values = [x[k] / x[2] for x in points]           # any point off the knot lines tells the side
                chosen.append(_exact_span(degree, knots, count, next((x for x in values if x not in knots), values[0])))
            parts.append((part, tuple(chosen), start, low_end))
            start = high_end
        return parts

    def composed(part, degree, power, a=Q(0), b=Q(1), spans=(None, None)):
        """The transformed homogeneous net of the chart piece ``part`` over ``[a, b]`` on the support."""
        samples = []
        for k in range(degree + 1):
            x, y, w = _casteljau(part, a + Q(k, degree) * (b - a))
            samples.append([value * w ** power for value in on_support(x / w, y / w, spans)])
        net4 = list(zip(*(_exact_power_on_unit([s[k] for s in samples]) for k in range(4))))
        return tuple(tuple(sum(row[c] * h[c] for c in range(4)) for row in matrix[:3]) + (h[3],) for h in net4)

    def joined(before, after, crossing, degree, power):
        """``after`` started at the end of ``before``, or None; ``crossing``: the chart piece between them, of which
        every polynomial that it may use must stay within ``JOIN`` of the two pieces' size of that point."""
        touched = []
        for k, (p, knots, count, _r0, _r1) in enumerate(axes):
            values = [h[k] / h[2] for h in crossing]
            touched.append([i for i in range(p, count) if knots[i] < knots[i + 1]
                            and knots[i] <= max(values) and min(values) <= knots[i + 1]])
        joint = _affine(before[-1:])[0]
        points = _affine((before[0], before[-1], after[0], after[-1]))          # on the curve: positive weights
        size2 = sum((max(p[k] for p in points) - min(p[k] for p in points)) ** 2 for k in range(3))
        for i in touched[0]:
            for j in touched[1]:
                net = composed(crossing, degree, power, spans=(i, j))
                if any(h[3] <= 0 for h in net) or any(_distance2(p, joint) > JOIN ** 2 * size2 for p in _affine(net)):
                    return None
        w = after[0][3]
        return (tuple(x * w for x in joint) + (w,),) + after[1:]

    pieces = []
    low, high = (Q(x) for x in pcurve.domain)
    if low == high:
        raise GeometryError("an edge curve is a single chart point")
    spans_of_edge = list(_bezier_spans(pcurve.degree, [Q(k) for k in pcurve.knots], controls, min(low, high), max(low, high)))
    if low > high:                                              # the edge runs against its pcurve's parameter
        spans_of_edge = [net[::-1] for net in reversed(spans_of_edge)]
    for span in spans_of_edge:
        chart = [(x / w, y / w) for x, y, w in span]
        varies = [any(p[k] != chart[0][k] for p in chart) for k in (0, 1)]
        if not any(varies):
            raise GeometryError("an edge curve is a single chart point")
        d = len(span) - 1
        # a straight chart segment run at constant speed, also when its degree was elevated
        straight = all(w == span[0][2] for _x, _y, w in span) and all(
            p[k] == chart[0][k] + Q(i, d) * (chart[-1][k] - chart[0][k]) for i, p in enumerate(chart) for k in (0, 1))
        cuts = {Q(0), Q(1)}
        if straight:
            span, d = (span[0], span[-1]), 1
            for k, (_degree, knots, _count, _r0, _r1) in enumerate(axes):
                first, last = chart[0][k], chart[-1][k]
                cuts.update((knot - first) / (last - first) for knot in knots
                            if min(first, last) < knot < max(first, last))
        degree = d * sum(axes[k][0] for k in (0, 1) if varies[k])
        if degree > MAX_COMPOSED_DEGREE:
            raise GeometryError(f"an edge curve of degree {degree} is above the exact limit of {MAX_COMPOSED_DEGREE}")
        power = degree // d
        order = sorted(cuts)
        if straight:
            pieces.extend(composed(span, degree, power, a, b) for a, b in zip(order, order[1:]))
            continue
        for width in CROSSINGS:
            parts = parts_of(span, width)
            nets = [composed(part, degree, power, spans=spans) for part, spans, _start, _end in parts]
            for k in range(1, len(parts)):
                if nets[k - 1] is not None and parts[k - 1][3] < parts[k][2]:
                    nets[k] = joined(nets[k - 1], nets[k], _restrict(span, parts[k - 1][3], parts[k][2]), degree, power)
            if None not in nets:
                break
        else:
            raise GeometryError("a curved pcurve is not certified where it crosses a knot line of its support")
        pieces.extend(nets)
    return tuple(part for net in pieces for part in _positive(net))


def _positive(net) -> tuple:
    """``net`` halved until its control weights are positive and within ``WEIGHT_RATIO`` of each other: those of a positive
    weight function converge to its values, and the control points to the curve."""
    pending, done = [(net, 0)], []
    while pending:
        net, depth = pending.pop()
        weights = [h[-1] for h in net]
        if min(weights) > 0 and (max(weights) <= WEIGHT_RATIO * min(weights) or depth >= WEIGHT_HALVINGS):
            done.append(net)
        elif depth >= WEIGHT_HALVINGS:
            raise GeometryError("a composed weight is not positive")
        else:
            left, right = _halves(net)
            pending.extend(((right, depth + 1), (left, depth + 1)))
    return tuple(done)


def _casteljau(net, t):
    rows = list(net)
    while len(rows) > 1:
        rows = [tuple((1 - t) * x + t * y for x, y in zip(p, q)) for p, q in zip(rows, rows[1:])]
    return rows[0]


def _rational_root(factor, low, high):
    """The one root of the square-free ``factor`` in ``[low, high]`` when it is rational (denominator up to ``2**30``, or any for
    a linear factor), else None."""
    from .exact_levels import _value
    root = -factor[0] / factor[1] if len(factor) == 2 else ((low + high) / 2).limit_denominator(1 << 30)
    return root if low <= root <= high and _value(factor, root) == 0 else None


def _enclosed_root(factor, low, high, width):
    """The root of ``factor`` isolated in ``(low, high)``, enclosed to ``width`` strictly inside ``(0, 1)``."""
    from .exact_levels import _value
    rising = _value(factor, high) > 0
    for _step in range(1000):
        if high - low <= width and 0 < low and high < 1:
            return low, high
        middle = (low + high) / 2
        value = _value(factor, middle)
        if value == 0:
            return middle, middle
        if (value > 0) == rising:
            high = middle
        else:
            low = middle
    raise GeometryError("a curved pcurve crosses a knot line of its support too close to its end")


def _restrict(net, a, b):
    """The homogeneous net over ``[a, b]``."""
    if a > 0:
        net = _cut(net, a)[1]
        b = (b - a) / (1 - a)
    return _cut(net, b)[0] if b < 1 else net


def _cut(net, t):
    rows, left, right = list(net), [net[0]], [net[-1]]
    while len(rows) > 1:
        rows = [tuple((1 - t) * x + t * y for x, y in zip(p, q)) for p, q in zip(rows, rows[1:])]
        left.append(rows[0])
        right.append(rows[-1])
    return tuple(left), tuple(reversed(right))


def _affine(net):
    """The projected control points (positive weights)."""
    return tuple(tuple(x / h[-1] for x in h[:-1]) for h in net)


# ------------------------------------------------------------------ the closed boundary


def _length_true_axes(n) -> tuple:
    """``(first, second, slack)``: two rational vectors with ``first x second`` along ``n``; a length in the plane, as its two products
    with them show it, is right up to the factor ``slack`` either way."""
    largest = max(map(abs, n))
    a = [float(x / largest) for x in n]
    small = min(range(3), key=lambda k: abs(a[k]))
    if sum(x == 0 for x in a) == 2:                              # a coordinate plane: exact
        k = max(range(3), key=lambda i: abs(a[i]))
        axes = [[Q(i == (k + step) % 3) for i in range(3)] for step in ((1, 2) if a[k] > 0 else (2, 1))]
        return axes[0], axes[1], Q(1)
    unit = np.array(a) / np.linalg.norm(a)
    first = np.eye(3)[small] - unit[small] * unit
    first = first / np.linalg.norm(first)
    second = np.cross(unit, first)                               # both off by a few 2**-53 in length, angle and tilt
    return [Q(float(x)) for x in first], [Q(float(x)) for x in second], 1 + Q(1, 2 ** 45)


class Boundary:
    """The certified closed boundary of a plane face: per loop its pieces, homogeneous 3D nets in loop
    direction (``loops``), the loops' directions about the plane's normal (``signs``, +1 anticlockwise), whether every
    stored piece is exactly in the plane (``exact``), the largest movement of a vertex or curve end squared (``moved2``), the
    squared face extent (``extent2``) and the largest squared coordinate (``reach2``)."""
    __slots__ = ("loops", "signs", "exact", "moved2", "extent2", "reach2")


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _distance2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def certified_boundary(model, face) -> Boundary:
    """The face's closed boundary, certified (module text); refuses with a ``GeometryError``."""
    from .nurbs_intersection_faces import require_not_curve_trimmed
    require_not_curve_trimmed(model, face, 'the boundary of a plane face')
    try:
        return _certified_boundary(model, face)
    except OverflowError:
        raise GeometryError("the squared size of the boundary is above the binary64 range") from None


def _certified_boundary(model, face) -> Boundary:
    from .nurbs import CurveOnSurface, _sqrt_up
    plane = face.surface
    u, v, origin = ([Q(float(x)) for x in vector] for vector in (plane.u_vector, plane.v_vector, plane.origin))
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    nn = _dot(n, n)
    if nn == 0:
        raise GeometryError("the plane's vectors are parallel")
    offset = _dot(n, origin)

    def project(point):
        height = (_dot(n, point) - offset) / nn
        return tuple(x - height * c for x, c in zip(point, n))

    uses = [[(item, model.edges[item.edge]) for item in loop] for loop in (face.loop,) + tuple(face.holes)]
    left = [MAX_FACE_CONTROLS]

    def spend(controls):
        left[0] -= controls
        if left[0] < 0:
            raise GeometryError("not certified: the exact work limit of one face is reached")
    vertices, stored, unmoved = {}, {}, {}
    for loop in uses:
        if len(loop) < 2:
            raise GeometryError("a loop needs at least two edges")
        for item, edge in loop:
            if not isinstance(edge.curve, (Straight, CurveOnSurface)):
                raise GeometryError(f"edge {item.edge}: only straight edges may trim a plane face together with "
                                    "curves of NURBS surfaces")
            for vertex in (edge.start, edge.end):
                vertices[vertex] = tuple(Q(float(x)) for x in model.vertices[vertex].position)
            if isinstance(edge.curve, CurveOnSurface) and item.edge not in stored:
                try:
                    stored[item.edge] = curve_pieces(edge.curve, spend)
                except GeometryError as error:
                    raise GeometryError(f"edge {item.edge}: {error}") from None
    cloud = list(vertices.values()) + [p for nets in stored.values() for net in nets for p in _affine(net)]
    result = Boundary()
    result.extent2 = sum((max(p[k] for p in cloud) - min(p[k] for p in cloud)) ** 2 for k in range(3))
    result.reach2 = max(x * x for p in cloud for x in p)
    extent = float(result.extent2) ** .5
    residual2 = Q(float(model.tolerance.effective_surface_residual(extent))) ** 2
    length = Q(float(model.tolerance.effective_length(extent)))

    joints = {key: project(point) for key, point in vertices.items()}
    result.moved2 = max(_distance2(joints[key], point) for key, point in vertices.items())
    if result.moved2 > residual2:
        raise GeometryError("a vertex is farther from the plane than the surface residual")
    # in-plane coordinates by two rational axes: exact, and true to length up to ``slack``
    first, second, slack = _length_true_axes(n)

    def flat(net):
        return tuple((_dot(first, h), _dot(second, h), h[3]) for h in net)
    result.exact, gap2, planar2 = True, Q(0), Q(0)               # end movements in space, and in the plane
    for edge_id, nets in stored.items():
        for net in nets:
            heights = [_dot(n, h[:3]) - offset * h[3] for h in net]
            if any(heights):
                result.exact = False
                if not _within([(x, h[3]) for x, h in zip(heights, net)], residual2 * nn):
                    raise GeometryError(f"edge {edge_id}: the curve is not certified in the plane")
        edge = model.edges[edge_id]
        ends = (nets[0][0], edge.start), (nets[-1][-1], edge.end)
        for h, vertex in ends:
            end = tuple(x / h[3] for x in h[:3])
            distance = _distance2(end, vertices[vertex])
            if distance > length * length:
                raise GeometryError(f"edge {edge_id}: the curve ends farther than the length tolerance from its vertex")
            gap2 = max(gap2, distance)
            planar2 = max(planar2, _distance2(project(end), joints[vertex]))
        closed = [[tuple(x * h[3] for x in project(tuple(x / h[3] for x in h[:3]))) + (h[3],) for h in net]
                  for net in nets]
        closed = [list(part) for net in closed for part in _cut_at_pauses(net, flat)]        # before an end is moved
        unmoved[edge_id] = tuple(map(tuple, closed))
        for net, index, vertex in ((closed[0], 0, edge.start), (closed[-1], -1, edge.end)):
            w = net[index][3]
            net[index] = tuple(x * w for x in joints[vertex]) + (w,)
        stored[edge_id] = tuple(map(tuple, closed))
    result.moved2 = max(result.moved2, gap2)

    def in_loops(curves):
        """Per loop the nets in loop direction."""
        loops = []
        for loop in uses:
            nets = []
            for item, edge in loop:
                pieces = curves.get(item.edge) or ((joints[edge.start] + (Q(1),), joints[edge.end] + (Q(1),)),)
                nets.extend(pieces if item.forward else tuple(net[::-1] for net in reversed(pieces)))
            loops.append(tuple(nets))
        return tuple(loops)
    result.loops = in_loops(stored)

    moved = 2 * Q(_sqrt_up(planar2))
    clearance = length + moved
    areas = []                                                  # each loop's own scale: a small hole is no speck
    for loop in result.loops:
        points = [p for net in loop for p in _affine(net)]
        size = float(sum((max(p[i] for p in points) - min(p[i] for p in points)) ** 2 for i in range(3))) ** .5
        areas.append((Q(float(model.tolerance.effective_area(size))) * slack ** 2) ** 2)
    corners = [{(_dot(first, joints[vertex]), _dot(second, joints[vertex])) for _item, edge in loop for vertex in (edge.start, edge.end)}
               for loop in uses]
    closed, own = (tuple(tuple(map(flat, loop)) for loop in loops) for loops in (result.loops, in_loops(unmoved)))
    result.signs = _certify(closed, own, (clearance * slack) ** 2, areas, corners, (clearance / slack) ** 2)
    return result


# ------------------------------------------------------------------ the embedding certificate (homogeneous 2D nets)


def _gap2(a, b):
    """Squared distance of the two nets' control boxes (0: they touch)."""
    total = Q(0)
    for k in (0, 1):
        gap = max(min(p[k] for p in a) - max(p[k] for p in b), min(p[k] for p in b) - max(p[k] for p in a))
        if gap > 0:
            total += gap * gap
    return total


def _monotone_in_one_coordinate(points) -> bool:
    """Weakly monotone, not constant: by variation diminution (positive weights) the curve then takes each value once."""
    for k in (0, 1):
        steps = [q[k] - p[k] for p, q in zip(points, points[1:])]
        if any(steps) and (all(s >= 0 for s in steps) or all(s <= 0 for s in steps)):
            return True
    return False


def _halves(net):
    charge_split()
    return _split(net)


def _both_halves(piece):
    """The halves of ``(closed net, stored net)``; the two are the same object where nothing moved."""
    closed = _halves(piece[0])
    return tuple(zip(closed, closed if piece[1] is piece[0] else _halves(piece[1])))


def _both_parts(piece, at):
    """As ``_both_halves``, cut at ``at``."""
    closed = _cut(piece[0], at)
    return tuple(zip(closed, closed if piece[1] is piece[0] else _cut(piece[1], at)))


def _product(a, b) -> list:
    """Bernstein coefficients of a product."""
    from math import comb
    m, n = len(a) - 1, len(b) - 1
    return [sum(Q(comb(m, i) * comb(n, k - i), comb(m + n, k)) * a[i] * b[k - i] for i in range(max(0, k - n), min(m, k) + 1))
            for k in range(m + n + 1)]


def _mod_gcd(a, b, prime) -> list:
    """Greatest common divisor modulo ``prime`` (ascending coefficients, monic)."""
    def trimmed(p):
        while p and p[-1] == 0:
            p.pop()
        return p
    a, b = trimmed(list(a)), trimmed(list(b))
    while b:
        a, b = b, trimmed(_mod_divide(a, b, prime)[1])
    return [x * pow(a[-1], -1, prime) % prime for x in a] if a else a


def _mod_divide(a, b, prime) -> tuple:
    remainder, quotient, inverse = list(a), [0] * max(len(a) - len(b) + 1, 0), pow(b[-1], -1, prime)
    for k in range(len(quotient) - 1, -1, -1):
        factor = quotient[k] = remainder[k + len(b) - 1] * inverse % prime
        for i, x in enumerate(b):
            remainder[k + i] = (remainder[k + i] - factor * x) % prime
    return quotient, remainder[:len(b) - 1]


def _mod_roots(poly, prime) -> list:
    """The different roots modulo ``prime`` of a polynomial with only different roots (ascending coefficients)."""
    def times(a, b):
        product = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for k, y in enumerate(b):
                product[i + k] += x * y
        return _mod_divide(product, poly, prime)[1]

    def power(base, exponent):
        result = [1]
        for bit in bin(exponent)[2:]:
            result = times(result, result)
            if bit == "1":
                result = times(result, base)
        return result

    def minus(a, b):
        return [((a[k] if k < len(a) else 0) - (b[k] if k < len(b) else 0)) % prime for k in range(max(len(a), len(b)))]

    if len(poly) < 2:
        return []
    if len(poly) == 2:
        return [-poly[0] * pow(poly[1], -1, prime) % prime]
    poly = _mod_gcd(poly, minus(power([0, 1], prime), [0, 1]), prime)               # the part with roots modulo the prime
    if len(poly) <= 2:
        return _mod_roots(poly, prime)
    for shift in range(64):                                                  # each shift separates two roots half the time
        part = _mod_gcd(poly, minus(power([shift, 1], (prime - 1) // 2), [1]), prime)
        if 1 < len(part) < len(poly):
            return _mod_roots(part, prime) + _mod_roots(_mod_divide(poly, part, prime)[0], prime)
    return []


def _small_fraction(residue: int, prime: int):
    """The fraction with the smallest terms equal to ``residue`` modulo ``prime``."""
    a, b, x, y = prime, residue, 0, 1
    while b * b * 2 > prime:
        a, b, x, y = b, a % b, y, x - a // b * y
    return Q(b, y)


def _common_root(p, q):
    """A rational parameter inside ``(0, 1)`` where both polynomials (Bernstein coefficients) vanish, or None.

    Halving never meets a third; this does. Nearly always there is none, which a constant common divisor modulo a large prime
    shows at once; otherwise its roots modulo the prime are read as fractions. What is returned has been checked exactly."""
    from .exact_levels import _bernstein_to_power, _value
    p, q = _bernstein_to_power(list(p)), _bernstein_to_power(list(q))
    for prime in PRIMES:
        common = _mod_gcd(_residues(p, prime), _residues(q, prime), prime)
        if len(common) < 2:
            return None
        repeated = _mod_gcd(common, [k * x % prime for k, x in enumerate(common)][1:], prime)
        found = (_small_fraction(x, prime) for x in _mod_roots(_mod_divide(common, repeated, prime)[0], prime))
        found = [root for root in found if 0 < root < 1 and _value(p, root) == 0 == _value(q, root)]
        if found:
            return min(found)
    return None


def _residues(poly, prime) -> list:
    """The polynomial, scaled to whole coefficients without a common factor, modulo ``prime``."""
    shared = math.lcm(*(x.denominator for x in poly))
    whole = [x.numerator * (shared // x.denominator) for x in poly]
    factor = math.gcd(*whole) or 1
    return [x // factor % prime for x in whole]


def _derivative(bernstein) -> list:
    return [b - a for a, b in zip(bernstein, bernstein[1:])] or [Q(0)]


def _pause(net):
    """A parameter inside ``(0, 1)`` where the homogeneous 2D net stops, or a coordinate pauses without turning, or None."""
    weights = [h[2] for h in net]
    rates = []
    for k in (0, 1):
        values = [h[k] for h in net]
        rates.append([a - b for a, b in zip(_product(_derivative(values), weights), _product(values, _derivative(weights)))])
    for p, q in ((rates[0], rates[1]), *((rate, _derivative(rate)) for rate in rates if any(rate))):
        root = _common_root(p, q)
        if root is not None:
            return root
    return None


def _cut_at_pauses(net, flat) -> list:
    """The net's parts between its pauses: moving an end of a part leaves the rates at its other end, so a cusp, as they were."""
    parts, pending = [], [tuple(net)]
    while pending:
        net = pending.pop()
        planar = flat(net)
        at = None if _monotone_in_one_coordinate(_affine(planar)) else _pause(planar)
        if at is None:
            parts.append(net)
        else:
            pending.extend(reversed(_cut(net, at)))
    return parts


def _within(net, limit2) -> bool:
    """Whether ``|x / w|`` stays within the square root of ``limit2`` along the homogeneous ``(x, w)`` net."""
    pending = [(net, 0)]
    while pending:
        net, depth = pending.pop()
        outside = [x * x > limit2 * w * w for x, w in net]
        if not any(outside):
            continue
        if outside[0] or outside[-1]:                            # the ends are on the curve
            return False
        if depth >= 48:
            return False
        at = None
        if depth == 0:                                           # where it touches the limit, if it does
            heights, weights = ([h[k] for h in net] for k in (0, 1))
            room = [limit2 * a - b for a, b in zip(_product(weights, weights), _product(heights, heights))]
            at = _common_root(room, _derivative(room))
        if at is None:
            pending.extend((half, depth + 1) for half in _halves(net))
        else:
            pending.extend((part, 0) for part in _cut(net, at))
    return True


def _at_a_corner(points, corners, ball2) -> bool:
    """Whether the net lies within the ball about one of the corners."""
    return any(all(_distance2(p, corner) <= ball2 for p in points) for corner in corners)


def _monotone(piece, corners, ball2, limit, budget):
    """Parts monotone in a coordinate, so free of self-meetings, both closed and as stored (or, as stored, at a corner)."""
    def simple(net):
        points = _affine(net)
        return _monotone_in_one_coordinate(points) or _at_a_corner(points, corners, ball2)
    pending, pieces = [(piece, 0)], []
    while pending:
        current, depth = pending.pop()
        budget.spend()
        if _monotone_in_one_coordinate(_affine(current[0])) and (current[1] is current[0] or simple(current[1])):
            pieces.append(current)
            continue
        if depth >= limit:
            raise GeometryError("not certified: a boundary curve may stop or turn back")
        at = None
        if depth == 0:                                           # a cusp or a pause, which halving may not meet; cut there first,
            at = _pause(current[0])                              # so that a cusp's branches are neighbours until they are apart
            if at is None and current[1] is not current[0]:
                at = _pause(current[1])
        left, right = _both_halves(current) if at is None else _both_parts(current, at)
        depth = depth + 1 if at is None else 0                   # there may be another
        pending.extend(((right, depth), (left, depth)))
    return pieces


def _separated_at(a, b, joint) -> bool:
    """``a`` and ``b`` (exact affine nets, one end of each at ``joint``) meet nowhere else: they lie in opposite open cones,
    or on the two sides of a line through the joint that one of them touches only there (a tangent corner)."""
    if _cone_separated(a, b, joint):
        return True
    va, vb = ([(x - joint[0], y - joint[1]) for x, y in net] for net in (a, b))
    for dx, dy in set(va + vb) - {(0, 0)}:
        sa, sb = ([dx * y - dy * x for x, y in vectors] for vectors in (va, vb))
        if min(sa) < 0:
            sa, sb = [-s for s in sa], [-s for s in sb]
        # all on one side, and off the line at the far end: a Bernstein sum that is zero at the joint only
        if min(sa) >= 0 >= max(sb) and any(s[0] != 0 or s[-1] != 0 for s in (sa, sb)):
            return True
    return False


def _apart(a, b, joint, needed2, limit, budget):
    """``a`` and ``b`` keep more than the needed distance everywhere, or meet only at ``joint`` when it is given."""
    pending = [(a, b, joint, 0)]
    while pending:
        a, b, joint, depth = pending.pop()
        budget.spend()
        pa, pb = _affine(a), _affine(b)
        if _gap2(pa, pb) > needed2 or joint is not None and _separated_at(pa, pb, joint):
            continue
        if depth >= limit:
            raise GeometryError("not certified simple: the boundary meets itself or comes too close")
        for x in _halves(a):
            for y in _halves(b):
                shares = joint is not None and joint in (_affine(x)[0], _affine(x)[-1]) \
                    and joint in (_affine(y)[0], _affine(y)[-1])
                pending.append((x, y, joint if shares else None, depth + 1))


def _meet_only_near(a, b, joint, corners, ball2, limit, budget):
    """``a`` and ``b`` (stored, ends not moved) are apart except at ``joint``, their common end if they have one, and within
    ``ball2`` (a squared distance) of a corner."""
    pending = [(a, b, 0)]
    while pending:
        a, b, depth = pending.pop()
        budget.spend()
        pa, pb = _affine(a), _affine(b)
        if _gap2(pa, pb) > 0 or any(_at_a_corner(net, corners, ball2) for net in (pa, pb)):
            continue
        if joint is not None and joint in (pa[0], pa[-1]) and joint in (pb[0], pb[-1]) and _separated_at(pa, pb, joint):
            continue
        if depth >= limit:
            raise GeometryError("not certified simple: stored curves meet away from the vertices")
        pending.extend((x, y, depth + 1) for x in _halves(a) for y in _halves(b))


def _crossings(net, point, limit, budget):
    """Parity contribution of ``net`` to the ray to the right of ``point`` (half-open rule)."""
    px, py = point
    pending, count = [(net, 0)], 0
    while pending:
        current, depth = pending.pop()
        budget.spend()
        points = _affine(current)
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        if max(ys) < py or min(ys) > py or max(xs) < px or min(ys) == max(ys):
            continue
        if min(xs) > px:
            count += (ys[0] > py) != (ys[-1] > py)
            continue
        if depth >= limit:
            raise GeometryError("not certified: a hole's position in the outer loop")
        pending.extend((piece, depth + 1) for piece in _halves(current))
    return count


def _direction(pieces, area2, limit, budget):
    """+1 or -1: the loop's direction. The region between a piece and its chord lies in the box of its
    controls along the chord, so its area is at most that box's."""
    for _level in range(limit + 1):
        twice, bound = Q(0), Q(0)
        for net in pieces:
            budget.spend()
            points = _affine(net)
            (x0, y0), (x1, y1) = points[0], points[-1]
            twice += x0 * y1 - x1 * y0
            cx, cy = x1 - x0, y1 - y0
            along = [(x - x0) * cx + (y - y0) * cy for x, y in points]
            across = [(y - y0) * cx - (x - x0) * cy for x, y in points]
            bound += 2 * (max(along) - min(along)) * (max(across) - min(across)) / (cx * cx + cy * cy)
        rest = abs(twice) - bound
        if rest > 0 and rest * rest > 4 * area2:
            return 1 if twice > 0 else -1
        if bound == 0:
            break
        pieces = [half for net in pieces for half in _halves(net)]
    raise GeometryError("a loop has zero or uncertified area")


def _close_pairs(nets, clearance2):
    """``close(i)``: the later pieces whose control boxes are not certainly farther than the clearance from piece ``i``'s.
    In floats with outward rounding: a pair left out keeps every distance asked for (none is above the clearance)."""
    low, high = np.empty((len(nets), 2)), np.empty((len(nets), 2))
    for k, net in enumerate(nets):
        points = _affine(net)
        for axis in (0, 1):
            values = [p[axis] for p in points]
            low[k, axis] = np.nextafter(float(min(values)), -np.inf)
            high[k, axis] = np.nextafter(float(max(values)), np.inf)
    limit = float(clearance2) * (1. + 1e-9)

    def close(i):
        gap = np.maximum(np.maximum(low[i] - high[i + 1:], low[i + 1:] - high[i]), 0.)
        return (i + 1 + np.flatnonzero(~(np.sum(gap * gap, axis=1) * (1. - 1e-9) > limit))).tolist()
    return close


def _certify(loops, stored, clearance2, areas2, corners, ball2):
    """The loops' directions, once they are simple and nested; ``stored``: the same nets before their ends were moved, which
    may meet within ``ball2`` of one of the loop's ``corners``."""
    limit = depth_limit(48)
    budget = _Budget(BOXES)
    sequences = []
    originals = []
    for loop, unmoved, own_corners in zip(loops, stored, corners):
        sequence = [piece for net, own in zip(loop, unmoved)
                    for piece in _monotone((net, net if own == net else own), own_corners, ball2, limit, budget)]
        while len(sequence) < 3:                                 # so that two pieces share at most one joint
            sequence = [half for piece in sequence for half in _both_halves(piece)]
        sequences.append([closed for closed, _own in sequence])
        originals.append([own for _closed, own in sequence])

    def short_after(sequence, k):
        """Pieces from ``k`` on that stay, together, within the clearance: how many."""
        points, count = [], 0
        while count < len(sequence):
            points.extend(_affine(sequence[(k + count) % len(sequence)]))
            if sum((max(p[i] for p in points) - min(p[i] for p in points)) ** 2 for i in (0, 1)) > clearance2:
                break
            count += 1
        return count
    short = [[short_after(sequence, k) for k in range(len(sequence))] for sequence in sequences]
    pieces = [(index, k, net) for index, sequence in enumerate(sequences) for k, net in enumerate(sequence)]
    close = _close_pairs([net for _index, _k, net in pieces], clearance2)
    for i, (la, ka, a) in enumerate(pieces):
        for lb, kb, b in (pieces[j] for j in close(i)):
            joint, needed2, original, shared = None, clearance2, (originals[la][ka], originals[lb][kb]), None
            if la == lb:
                size = len(sequences[la])
                if short[la][(ka + 1) % size] >= kb - ka - 1 or short[la][(kb + 1) % size] >= ka - kb - 1 + size:
                    needed2 = Q(0)                             # only a very short piece of boundary lies between them
                if kb == ka + 1:
                    joint, shared = _affine(a)[-1], (-1, 0)
                elif ka == 0 and kb == len(sequences[la]) - 1:
                    joint, shared = _affine(a)[0], (0, -1)
            _apart(a, b, joint, needed2 if joint is None else Q(0), limit, budget)
            if (joint is not None or not needed2) and (original[0] is not a or original[1] is not b):
                ends = [_affine(net)[end] for net, end in zip(original, shared)] if shared else (None, 0)
                _meet_only_near(*original, ends[0] if ends[0] == ends[1] else None, corners[la], ball2, limit, budget)
    for hole in range(1, len(sequences)):
        point = _affine(sequences[hole][0])[0]
        for other in range(len(sequences)):
            if other != hole and sum(_crossings(net, point, limit, budget) for net in sequences[other]) % 2 != (other == 0):
                raise GeometryError(f"hole {hole} is not strictly inside the outer loop" if other == 0
                                    else f"holes {hole} and {other} overlap")
    return tuple(_direction(sequence, area2, limit, budget) for sequence, area2 in zip(sequences, areas2))


def chart_box(model, face, plane):
    """The exact box ``((low, high), (low, high))``, along the vectors of ``plane`` from its origin, that contains the face:
    its vertices, the control points of its in-plane curves (to ``JOIN`` of their size, where one crosses a knot line of its
    support) and the squares about the circles of its arcs. None with other curves."""
    from .curves import Arc, arc_frame
    from .nurbs import CurveOnSurface
    points = []
    for loop in (face.loop,) + tuple(face.holes):
        for item in loop:
            edge = model.edges[item.edge]
            points.extend(model.vertices[key].position for key in (edge.start, edge.end))
            if isinstance(edge.curve, CurveOnSurface):
                points.extend(point for net in curve_pieces(edge.curve) for point in _affine(net))
            elif isinstance(edge.curve, Arc):
                start, via, end = (model.vertices[key].position for key in (edge.start, edge.curve.via_vertex, edge.end))
                arc = arc_frame(start, via, end)
                points.extend(arc.center + arc.radius * (a * arc.e1 + b * arc.e2) for a in (-1., 1.) for b in (-1., 1.))
            elif not isinstance(edge.curve, Straight):
                return None
    origin, *axes = ([Q(float(x)) for x in vector] for vector in (plane.origin, plane.u_vector, plane.v_vector))
    offsets = [[Q(x) - o for x, o in zip(point, origin)] for point in points]
    return tuple((min(values), max(values)) for values in ([_dot(axis, offset) for offset in offsets] for axis in axes))


def validate_in_plane_face(model, face_id: int) -> list[str]:
    """Validation messages of a plane face trimmed by lines and in-plane curves of NURBS surfaces (empty: valid)."""
    from .nurbs_intersection_faces import require_not_curve_trimmed
    require_not_curve_trimmed(model, model.faces[face_id], 'the boundary of a plane face')
    mark = denial_mark()
    try:
        certified_boundary(model, model.faces[face_id])
    except GeometryError as error:
        note_entry(mark)
        return [f"face {face_id}: {error}"]
    return []


# ------------------------------------------------------------------ moments


def _closed_to_rounding(boundary) -> bool:
    """Ends moved by at most ``2**-40`` of the face extent, and by at most ``2**-49`` of its coordinates (eight units in
    the last place at most: the neighbouring faces keep their own data, so more would open the shell)."""
    moved2, extent2 = boundary.moved2, boundary.extent2
    return moved2 * 2 ** 80 <= extent2 and moved2 * 2 ** 98 <= max(extent2, boundary.reach2)


_CERTIFIED: dict = {}         # everything the answer depends on -> (the keyed objects, boundary)
_CERTIFIED_LOCK = threading.Lock()


def _cached_boundary(model, face) -> Boundary:
    """``certified_boundary``, cached under the face's geometry itself (a stability sweep evaluates many waterplanes of one
    shell): a model's revision does not change inside a transaction or on its rollback."""
    loops = (face.loop,) + tuple(face.holes)
    edges = [model.edges[item.edge] for loop in loops for item in loop]
    held = [edge.curve for edge in edges]
    plane = face.surface
    key = (tuple(np.concatenate((plane.origin, plane.u_vector, plane.v_vector)).tolist()), tuple(map(id, held)),
           tuple(tuple((item.edge, item.forward) for item in loop) for loop in loops),
           tuple((edge.start, edge.end, *model.vertices[edge.start].position.tolist(),
                  *model.vertices[edge.end].position.tolist()) for edge in edges), model.tolerance)
    with _CERTIFIED_LOCK:
        entry = _CERTIFIED.pop(key, None)
        if entry is not None:
            _CERTIFIED[key] = entry                               # now the most recently used
            return entry[1]
    entry = (held, certified_boundary(model, face))              # held: the ids stay theirs while cached
    with _CERTIFIED_LOCK:
        while len(_CERTIFIED) >= 4096 and key not in _CERTIFIED:
            del _CERTIFIED[next(iter(_CERTIFIED))]               # the least recently used
        _CERTIFIED[key] = entry
    return entry[1]


def moment_boundary(model, face) -> Boundary:
    """The boundary ``face_moments`` integrates: exactly in the plane and closed to rounding level."""
    from .nurbs_intersection_faces import require_not_curve_trimmed
    require_not_curve_trimmed(model, face, 'the boundary of a plane face')
    try:
        boundary = _cached_boundary(model, face)
    except GeometryError as error:
        raise GeometryError(f"face {face.id}: {error}") from None
    if not boundary.exact:
        raise GeometryError(f"face {face.id}: an edge curve lies in the plane only within the surface residual; "
                            "moments need it exactly in the plane")
    if not _closed_to_rounding(boundary):
        raise GeometryError(f"face {face.id}: a vertex off the plane or off its curve's end; moments need the boundary "
                            "closed to rounding level")
    return boundary


def loops_with_outer(model, face) -> tuple:
    """Per hole: whether it is stored in the same direction as the outer loop (``face_moments.winding_with_outer``)."""
    from .nurbs_intersection_faces import require_not_curve_trimmed
    require_not_curve_trimmed(model, face, 'the boundary of a plane face')
    try:
        signs = _cached_boundary(model, face).signs
    except GeometryError as error:
        raise GeometryError(f"face {face.id}: {error}") from None
    return tuple(sign == signs[0] for sign in signs[1:])


def _local_axes(model, face) -> tuple:
    """``(origin, chord, across)``, exact and in the face's plane: a vertex, the longest chord of an edge from there and the
    direction to its left about the plane's normal, the two directions scaled to a largest component of one."""
    plane = face.surface
    u, v, origin = ([Q(float(x)) for x in vector] for vector in (plane.u_vector, plane.v_vector, plane.origin))
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    nn = _dot(n, n)
    if nn == 0:
        raise GeometryError(f"face {face.id}: the plane's vectors are parallel")
    chords = []
    for loop in (face.loop,) + tuple(face.holes):
        for item in loop:
            edge = model.edges[item.edge]
            start, end = ([Q(float(x)) for x in model.vertices[k].position] for k in (edge.start, edge.end))
            height = _dot(n, [b - a for a, b in zip(start, end)]) / nn
            chords.append((start, [b - a - height * c for a, b, c in zip(start, end, n)]))
    start, chord = max(chords, key=lambda item: _dot(item[1], item[1]))
    if not any(chord):
        raise GeometryError(f"face {face.id}: every edge returns to its start")
    height = (_dot(n, start) - _dot(n, origin)) / nn
    across = (n[1] * chord[2] - n[2] * chord[1], n[2] * chord[0] - n[0] * chord[2], n[0] * chord[1] - n[1] * chord[0])
    return (tuple(a - height * c for a, c in zip(start, n)),) + tuple(
        tuple(x / max(map(abs, vector)) for x in vector) for vector in (chord, across))


def _length(vector) -> float:
    return float(np.linalg.norm([float(x) for x in vector]))


def local_plane(model, face):
    """The face's plane with orthonormal vectors about a vertex, the first along the longest chord of an edge: from the exact
    plane, so that a distorted or far stored frame does no harm."""
    from .nurbs_intersection_faces import require_not_curve_trimmed
    require_not_curve_trimmed(model, face, 'the boundary of a plane face')
    from .surfaces import Plane
    origin, chord, across = _local_axes(model, face)
    try:
        return Plane(np.array([float(x) for x in origin]), *(np.array([float(x) for x in vector]) / _length(vector)
                                                             for vector in (chord, across)))
    except OverflowError:
        raise GeometryError(f"face {face.id}: its plane is out of the binary64 range") from None


def moment_chart(model, face, frame):
    """The chart of ``face_moments`` on ``local_plane``, its depths below the clip plane from the exact data of both planes, and
    ``local(uv)`` the frame's coordinates without a detour through world coordinates."""
    from .face_moments import _PlaneChart
    plane = local_plane(model, face)
    try:
        base = np.array([float(Q(float(a)) - Q(float(b))) for a, b in zip(plane.origin, np.ravel(frame.origin))]) @ frame.axes.T
    except OverflowError:
        raise GeometryError(f"face {face.id}: its distance from the frame's origin is out of the binary64 range") from None
    chart = _PlaneChart(plane, frame)
    axes = np.stack((chart.u, chart.v)) @ frame.axes.T
    origin, chord, across = _local_axes(model, face)
    normal, offset = frame.exact_plane()
    largest = max(map(abs, normal))
    normal, offset = tuple(x / largest for x in normal), offset / largest
    size = _length(normal)
    try:
        chart.depth = tuple(float(x / Q(y)) for x, y in ((_dot(normal, origin) - offset, size),
                                                         (_dot(normal, chord), size * _length(chord)),
                                                         (_dot(normal, across), size * _length(across))))
    except OverflowError:
        raise GeometryError(f"face {face.id}: its depth below the frame's plane is out of the binary64 range") from None
    base[2], axes[:, 2] = chart.depth[0], chart.depth[1:]
    chart.local = lambda uv: base + uv @ axes
    return chart


def clip_side(boundary, frame) -> str:
    """Where the face lies about the frame's plane ``zeta = 0``: ``"above"``, ``"below"`` or ``"across"``, from the exact
    depths of its boundary's control points. A face in that plane counts as above: it bounds nothing below."""
    normal, offset = frame.exact_plane()
    depths = [_dot(normal, h[:3]) - offset * h[3] for loop in boundary.loops for net in loop for h in net]
    return "above" if min(depths) >= 0 else "below" if max(depths) <= 0 else "across"


def moment_pieces(boundary, chart, frame) -> list:
    """Per loop its boundary pieces for ``face_moments``: ``(function, cuts, events, hull)``; ``hull``: chart points
    whose box contains the piece.

    Each exact piece is halved until the quadrature must converge at both orders (``_converges``); otherwise extreme
    weights, or a skew parameter, put nearly all of a piece's length next to one end. Two different roots
    that round to one double span at most ``degree * 2**-52`` of the piece's size and need no cut."""
    from .face_moments import _exact_offset, _exact_unit_roots
    result, left_over = [], MAX_MOMENT_PIECES
    for loop in boundary.loops:
        pieces, pending = [], list(reversed(loop))
        while pending:
            net = pending.pop()
            if _converges(net, boundary.extent2):
                pieces.append(net)
                continue
            left, right = _split(net)
            pending.extend((right, left))
            left_over -= 1
            if left_over < 0:
                raise GeometryError("a boundary curve's degree and weights need too many pieces for moments")
        result.append([_moment_piece(net, chart, frame, _exact_offset, _exact_unit_roots) for net in pieces])
    return result


def _converges(net, extent2) -> bool:
    """Whether Gauss rules of 24 and 48 points agree to rounding on the moments of this piece.

    The integrand is a product of at most four coordinates or their rates, so a polynomial piece of degree ``D`` with
    ``4 D <= 47`` is integrated exactly. Otherwise bound the piece on the ellipse with foci 0 and 1 whose half axes add up to 1
    (the rule converges like ``2**-2n`` there): ``|z| + |1 - z| = 5/4``, so a Bernstein sum is at most ``(5/4)**D`` times its largest
    coefficient. The weight's variation times that must stay below half the weight, and the piece's size times it below the face extent.
    The same is asked of the Taylor sum about the start, with ``|z| <= 9/8``: far smaller for a smooth piece of high degree."""
    degree = len(net) - 1
    weights = [h[3] for h in net]
    low, high = min(weights), max(weights)
    if low == high and 4 * degree <= 47:
        return True
    growth = Q(5, 4) ** degree
    points = _affine(net)
    if 2 * (high - low) * growth <= low and all(
            (max(p[k] for p in points) - min(p[k] for p in points)) ** 2 * growth ** 2 <= extent2 for k in range(3)):
        return True

    def variation(values):
        """A bound of ``|f(z) - f(0)|`` on the ellipse."""
        total, factor = Q(0), Q(1)
        for k in range(1, degree + 1):
            values = [b - a for a, b in zip(values, values[1:])]
            factor *= Q(9 * (degree - k + 1), 8 * k)
            total += factor * abs(values[0])
        return total
    # |w(z)| >= w(0) / 2, so the point stays within 2 |N(z)| / w(0) of the start, N the homogeneous difference
    return 2 * variation(weights) <= weights[0] and all(
        (2 * variation([h[k] - points[0][k] * h[3] for h in net])) ** 2 <= extent2 * weights[0] ** 2 for k in range(3))


def _moment_piece(net, chart, frame, exact_offset, unit_roots):
    """The controls are taken relative to the chart's origin exactly, so a face far from the world's origin loses nothing."""
    from math import comb
    p = len(net) - 1
    scale = max(h[3] for h in net)
    origin = [Q(float(x)) for x in chart.origin]
    controls = np.array([[float((x - o * h[3]) / scale) for x, o in zip(h, origin)] + [float(h[3] / scale)] for h in net])
    hull = (controls[:, :3] / controls[:, 3:]) @ chart.inverse.T

    def bernstein(degree, t):
        return np.stack([comb(degree, i) * t ** i * (1. - t) ** (degree - i) for i in range(degree + 1)], axis=1)

    def function(t):
        t = np.asarray(t, dtype=float)
        values = bernstein(p, t) @ controls
        rates = p * (bernstein(p - 1, t) @ np.diff(controls, axis=0))
        local = values[:, :3] / values[:, 3:]
        chart_rates = (rates[:, :3] - local * rates[:, 3:]) / values[:, 3:]
        return local @ chart.inverse.T, chart_rates @ chart.inverse.T, local + chart.origin

    def events(query):
        if query is None:
            normal, offset = frame.exact_plane()
        else:
            k, level = query
            normal = chart.inverse[k]
            offset = exact_offset(normal, chart.origin) + Q(float(level))
        exact = [Q(float(x)) for x in normal]
        roots = unit_roots([_dot(exact, h[:3]) - offset * h[3] for h in net])
        return [x for x in map(float, roots) if 0.0 < x < 1.0]
    return function, [0.0, 1.0], events, hull
