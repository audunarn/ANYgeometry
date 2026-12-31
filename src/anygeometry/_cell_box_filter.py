"""Which boxes of a cell proof are accepted or split, decided for many boxes at once in floating point.

The proof of one fan (``curvilinear_reference_maps._certify_fan_subtriangle``) gives every box an exact bound and
compares it with the permitted error. Here the same bound is calculated for a whole level of boxes, as a double and a
radius that covers every rounding made on the way, so the exact bound lies within the radius. Where the comparison has
one answer for all numbers within it, the exact calculation of that box is not needed. Everything else, the largest
accepted bound included, is still calculated exactly by the proof, which also keeps its order, charges and refusals.

A number is a pair ``(value, radius)`` of arrays whose last axis runs over the boxes. With ``U = 2**-53`` a rounded
sum, product or quotient ``v`` differs from the exact one by at most ``U*|v|``, and a product or quotient by ``TINY``
more when it underflows. ``GROW`` covers the roundings of the radius itself, whose terms are all nonnegative. Minimum,
maximum and absolute value do not enlarge a radius. Overflow gives infinity or NaN, for which every comparison below
fails: undecided. An interval is a number with a leading axis of length two, the exact lower and upper end; its
operations are those of the exact proof, end by end.
"""
from fractions import Fraction as Q
from heapq import heappop, heappush
from inspect import getattr_static
from math import gcd, isfinite, ulp
from operator import is_
import numpy as np

U, TINY, GROW = 2.**-53, 2.**-1000, 1+2.**-49
UNDECIDED, ACCEPT, SPLIT = 0, 1, 2


def numbers(values):
    """Rational numbers, or intervals of them, one per row, for all boxes: the radius reaches both ends."""
    v, e = [], []
    for value in values:
        low, high = value if type(value) is tuple else (value, value)
        v.append(float((low+high)/2))
        e.append(float(max(high-Q(v[-1]), Q(v[-1])-low))*GROW+TINY)
    return np.array(v)[:, None], np.array(e)[:, None]


def add(a, b):
    v = a[0]+b[0]
    return v, (a[1]+b[1]+abs(v)*U)*GROW


def sub(a, b):
    v = a[0]-b[0]
    return v, (a[1]+b[1]+abs(v)*U)*GROW


def mul(a, b):
    v = a[0]*b[0]
    return v, (abs(a[0])*b[1]+(abs(b[0])+b[1])*a[1]+abs(v)*U+TINY)*GROW


def div(a, b):
    """For a positive ``b``; where its radius reaches zero, the radius of the result is infinite."""
    v, room = a[0]/b[0], b[0]-b[1]
    return v, np.where(room > 0, (a[1]+abs(v)*b[1]+TINY)/room+abs(v)*U+TINY, np.inf)*GROW


def ends(a):
    """The interval from the least to the largest of the numbers along the first axis."""
    radius = a[1].max(axis=0)
    return np.stack((a[0].min(axis=0), a[0].max(axis=0))), np.stack((radius, radius))


def isub(a, b):
    return sub(a, (b[0][::-1], b[1][::-1]))


def imul(a, b):
    v, e = mul((a[0][:, None], a[1][:, None]), (b[0][None], b[1][None]))
    return ends((v.reshape(4, *v.shape[2:]), e.reshape(4, *e.shape[2:])))


def iscale(a, value):
    return ends(mul(a, value))


def total(a):
    """The sum of three rows."""
    v, e = a
    return add(add((v[0], e[0]), (v[1], e[1])), (v[2], e[2]))


def norm(a):
    """``_norm_upper`` of three rows of nonnegative numbers: the smaller of the sum and of
    ``(isqrt(ceil(x*2**128))+1)/2**64``, which lies above ``sqrt(x)`` by ``2**-63`` at most."""
    (v, e), plain = total(mul(a, a)), total(a)
    root = np.sqrt(v)
    spread = np.where(v > 0, np.minimum(e/np.where(v > 0, root, 1.), np.sqrt(e)), np.sqrt(e))
    return np.minimum(plain[0], root), np.maximum(plain[1], (spread+root*2*U+2.**-63)*GROW)


def largest(a):
    """The larger absolute value of an interval."""
    return abs(a[0]).max(axis=0), a[1].max(axis=0)


def _rows(a, rows):
    """Some rows of an interval."""
    return a[0][:, rows], a[1][:, rows]


_CORNERS = ((-1, -1), (1, -1), (1, 1), (-1, 1))


class _QuadMaps:
    """The chart map (two rows) and the element (three rows) of a quad on the fan of one of its sides.

    Chart corners are intervals (almost always points). Every end of an exact interval calculated from them is the same
    expression of some of their ends, so the radius of a coefficient that reaches both of its ends covers it."""

    def __init__(self, uv, xyz, side):
        rows = [*zip(*uv), *(tuple((Q(x), Q(x)) for x in row) for row in zip(*xyz))]
        self.c0, self.cx, self.cy, self.cxy = (numbers([tuple(sum(
            pair[end] if sign > 0 else -pair[1-end] for sign, pair in zip(signs, row))/4 for end in (0, 1)) for row in rows])
            for signs in ((1, 1, 1, 1), (-1, 1, 1, -1), (-1, -1, 1, 1), (1, -1, 1, -1)))
        self.low, self.high = (numbers(choose(pair[end] for pair in row) for row in rows[:2]) for end, choose in enumerate((min, max)))
        self.first, self.last = np.array(_CORNERS[side])[:, None], np.array(_CORNERS[(side+1) % 4])[:, None]

    def boxes(self, s, t):
        # s and t are multiples of 2**-13 in [0, 1]; these sums and products of them are exact doubles
        rest = np.stack((1-s[1], 1-s[0]))
        edge = self.first+(self.last-self.first)*t[:, None]
        edge = np.sort(edge, axis=0)
        plain = lambda v: (v, np.zeros_like(v))
        reference = plain(imul(plain(rest[:, None]), plain(edge))[0])
        x, y = _rows(reference, slice(0, 1)), _rows(reference, slice(1, 2))
        product = plain(imul(x, y)[0])
        chart, space = slice(0, 2), slice(2, 5)
        part = lambda a, rows: (a[0][rows], a[1][rows])
        value = add(add(part(self.c0, chart), iscale(x, part(self.cx, chart))),
                    add(iscale(y, part(self.cy, chart)), iscale(product, part(self.cxy, chart))))
        box = (np.stack((np.maximum(value[0][0], self.low[0]), np.minimum(value[0][1], self.high[0]))),
               np.stack((np.maximum(value[1][0], self.low[1]), np.maximum(value[1][1], self.high[1]))))
        fx, fy = add(self.cx, iscale(y, self.cxy)), add(self.cy, iscale(x, self.cxy))
        back = -edge[::-1]
        by_s = add(imul(fx, plain(back[:, :1])), imul(fy, plain(back[:, 1:])))
        rate = (self.last-self.first).astype(float)
        by_t = add(iscale(_rows(fx, chart), plain(rate[:1])), iscale(_rows(fy, chart), plain(rate[1:])))
        along = [plain(np.sort(rest[:, None]*rate[k], axis=0)) for k in (0, 1)]
        element_t = add(imul(_rows(fx, space), along[0]), imul(_rows(fy, space), along[1]))
        return box, _rows(by_s, chart), by_t, _rows(by_s, space), element_t

    def points(self, s, t):
        reference = (1-s)*(self.first+(self.last-self.first)*t)
        zero = np.zeros_like(reference[:1])
        x, y = (reference[:1], zero), (reference[1:], zero)
        value = add(add(self.c0, mul(x, self.cx)), add(mul(y, self.cy), mul((x[0]*y[0], zero), self.cxy)))
        return (value[0][:2], value[1][:2]), (value[0][2:], value[1][2:])


class _TriangleMaps:
    """The same for a triangle: a ruled chart map from a straight side to the opposite corner."""

    def __init__(self, side, centre, xyz_side, centre_xyz):
        rows = [*zip(*side, centre), *(((a, a), (b, b), c) for a, b, c in zip(*xyz_side, centre_xyz))]
        self.start, self.step, self.centre = (numbers(row) for row in zip(*((a, (b[0]-a[1], b[1]-a[0]), c) for a, b, c in rows)))

    def boxes(self, s, t):
        plain = lambda v: (v[:, None], np.zeros_like(v[:, None]))
        rest = plain(np.stack((1-s[1], 1-s[0])))
        side = add(self.start, iscale(plain(t), self.step))
        by_s = isub(tuple(np.stack((x, x)) for x in self.centre), side)
        q, centre = _rows(side, slice(0, 2)), (self.centre[0][:2], self.centre[1][:2])
        value = add(imul(rest, q), iscale(plain(s), centre))
        box = (np.stack((np.maximum(value[0][0], np.minimum(q[0][0], centre[0])), np.minimum(value[0][1], np.maximum(q[0][1], centre[0])))),
               np.maximum(value[1], np.maximum(q[1], centre[1])))
        step = tuple(np.broadcast_to(x[:2], (2, 2, s.shape[1])) for x in self.step)
        return box, _rows(by_s, slice(0, 2)), step, _rows(by_s, slice(2, 5)), iscale(rest, (self.step[0][2:], self.step[1][2:]))

    def points(self, s, t):
        zero = np.zeros_like(s)
        value = add(mul((1-s, zero), add(self.start, mul((t, zero), self.step))), mul((s, zero), self.centre))
        return (value[0][:2], value[1][:2]), (value[0][2:], value[1][2:])


class _Piece:
    """One Bezier piece of the surface: derivative bounds over the part of a box in it, and points."""

    def __init__(self, surface, chart, components, index, alone):
        piece = components[3][index]
        ranges = piece.u_range, piece.v_range
        lengths = [r[1]-r[0] for r in ranges]
        self.alone, self.degrees = alone, (surface.degree_u, surface.degree_v)
        self.start = numbers((c[0]-r[0])/length for c, r, length in zip(chart, ranges, lengths))
        self.rate = numbers((c[1]-c[0])/length for c, length in zip(chart, lengths))
        self.factor = numbers(p*(c[1]-c[0])/length for p, c, length in zip(self.degrees, chart, lengths))
        self.grid = np.array([[[float(x) for x in line] for line in component[index].coefficients] for component in components])
        # The exact proof encloses a point in a box: outward to doubles (one unit), four units in the last place of the chart
        # range each way, and 16 (p+q+2) units of the largest control around the hull (surface_capabilities, _knot_interval).
        self.margin = 16*(sum(self.degrees)+2)*2.**-52*max(abs(x) for row in surface.controls for p in row for x in p)*GROW
        self.slack = np.array([float((abs(c[1]-c[0])/2**52+4*Q(ulp(max(map(abs, c)))))/length)*GROW+TINY
                               for c, length in zip(chart, lengths)])[:, None]
        self.first, self.last = (np.array([[r[k] == sorted(c)[k]] for c, r in zip(chart, ranges)]) for k in (0, 1))

    def _weights(self, degree, low, high, middle):
        """Rows of weights that take Bernstein coefficients over the piece to those over ``[low, high]``, and to the point."""
        order = [[0]*(degree-k)+[1]*k for k in range(degree+1)]+[[2]*degree]
        v, e = (np.stack(x) for x in zip(low, high, middle))
        v, e = v[order], e[order]                                        # (row, step, box)
        one = (np.ones_like(v[:, 0]), np.zeros_like(v[:, 0]))
        weights = one[0][:, None], one[1][:, None]
        for k in range(degree):
            x = v[:, k], e[:, k]
            x, rest = (x[0][:, None], x[1][:, None]), sub(one, x)
            stay, move = mul((rest[0][:, None], rest[1][:, None]), weights), mul(x, weights)
            pad = np.zeros_like(stay[0][:, :1])
            weights = add([np.concatenate((y, pad), axis=1) for y in stay], [np.concatenate((pad, y), axis=1) for y in move])
        return weights

    def bounds(self, box, point):
        """``derivative_intervals`` over the part of the chart boxes in this piece, for both chart axes an interval of
        three rows; which boxes have such a part, and which may; the enclosures of the chart points as numbers whose
        radius covers both ends, infinite where the point may lie outside or next to a knot."""
        place = ends(add(self.start, mul(box, self.rate)))               # a falling chart range swaps the ends
        value, radius = add(self.start, mul(point, self.rate))
        radius = (radius+self.slack)*GROW
        near = (~self.first & (value-radius <= 0) | ~self.last & (value+radius >= 1)).any(axis=0)
        inside = maybe = True
        if not self.alone:
            (low, high), (below, above) = place
            maybe = ((high+above > 0) & (low-below < 1)).all(axis=0)     # else the box and the piece share no area
            place = np.clip(place[0], 0., 1.), place[1]
            low, high = place[0]
            inside = maybe & (high-low > (below+above)*GROW).all(axis=0)
        row = lambda a, *index: (a[0][index], a[1][index])
        along_u, along_v = (self._weights(degree, row(place, 0, k), row(place, 1, k), (value[k], radius[k]))
                            for k, degree in enumerate(self.degrees))
        size, p, q = abs(self.grid), *self.degrees
        lines = np.einsum('iab,caj->cijb', along_u[0], self.grid)
        spread = np.einsum('iab,caj->cijb', along_u[1]+abs(along_u[0])*((p+4)*U), size)*GROW+TINY*8
        reach = np.einsum('iab,caj->cijb', abs(along_u[0])+along_u[1], size)*GROW
        v = np.einsum('jab,ciab->cijb', along_v[0], lines)
        e = (np.einsum('jab,ciab->cijb', abs(along_v[0])+along_v[1], spread)
             + np.einsum('jab,ciab->cijb', along_v[1]+abs(along_v[0])*((q+4)*U), reach))*GROW**4+TINY*8

        def span(a):                                                     # (2 ends, component, box)
            return ends(tuple(x.reshape(4, -1, x.shape[-1]).swapaxes(0, 1) for x in a))
        inner = tuple(x[:, :-1, :-1] for x in (v, e))
        values = span(inner)
        w = row(values, slice(None), slice(3, 4))
        square = mul(w, w)
        width = sub(row(place, 1), row(place, 0))
        rates = []
        for axis, (after, before) in enumerate((((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                                                ((slice(None), slice(None), slice(1, None)), (slice(None), slice(None), slice(None, -1))))):
            steps = span(sub(row(inner, *after), row(inner, *before)))
            rise = isub(imul(row(steps, slice(None), slice(0, 3)), w), imul(row(values, slice(None), slice(0, 3)), row(steps, slice(None), slice(3, 4))))
            # the least end over the larger square if it is positive, else over the smaller: the least of both quotients
            quotient = ends(tuple(x.reshape(4, 3, -1) for x in div(tuple(x[:, None] for x in rise), tuple(x[None] for x in square))))
            factor = div(row(self.factor, slice(axis, axis+1)), row(width, slice(axis, axis+1)))
            rates.append(iscale(quotient, factor))
        x = div((v[:3, -1, -1], e[:3, -1, -1]), (v[3:, -1, -1], e[3:, -1, -1]))
        found = x[0], np.where(near, np.inf, (x[1]+self.margin+(abs(x[0])+self.margin)*2.**-49+TINY)*GROW**2)
        return rates, inside, maybe, found


class BoxFilter:
    """Verdicts for the boxes of one fan: a level of the tree at a time, from any box on."""

    def __init__(self, maps, pieces, orientation, surface_error):
        self.maps, self.pieces, self.orientation, self.looked = maps, pieces, orientation, 0
        near = float(surface_error)
        self.low, self.high = near-abs(near)*4*U-TINY, near+abs(near)*4*U+TINY

    def _surface(self, box, point):
        """The rates over the boxes and the points, from all pieces: least and largest over the parts of a box."""
        if len(self.pieces) == 1:
            rates, _inside, _maybe, found = self.pieces[0].bounds(box, point)
            return rates, found
        n = point[0].shape[1]
        unsure = np.zeros(n, bool)
        value, radius = np.full((2, 2, 3, n), np.inf), np.zeros((2, 2, 3, n))
        value[:, 1] = -np.inf
        found = np.zeros((3, n)), np.full((3, n), np.inf)
        for piece in self.pieces:
            rates, inside, maybe, points = piece.bounds(box, point)
            unsure |= maybe & ~inside
            for axis, (v, e) in enumerate(rates):
                value[axis, 0] = np.where(inside, np.minimum(value[axis, 0], v[0]), value[axis, 0])
                value[axis, 1] = np.where(inside, np.maximum(value[axis, 1], v[1]), value[axis, 1])
                radius[axis] = np.where(inside, np.maximum(radius[axis], e), radius[axis])
            better = points[1] < found[1]
            found = np.where(better, points[0], found[0]), np.where(better, points[1], found[1])
        unsure |= ~np.isfinite(value).all(axis=(0, 1, 2))
        value, radius = np.where(unsure, 0., value), np.where(unsure, np.inf, radius)
        return [(value[axis], radius[axis]) for axis in (0, 1)], found

    def _level(self, s, t):
        box, chart_s, chart_t, element_s, element_t = self.maps.boxes(s, t)
        column = lambda a, k: (a[0][:, k], a[1][:, k])
        wedge = isub(imul(column(chart_t, 0), column(chart_s, 1)), imul(column(chart_t, 1), column(chart_s, 0)))
        low, radius = (wedge[0][0], wedge[1][0]) if self.orientation > 0 else (-wedge[0][1], wedge[1][1])
        positive, never = low-radius > 0, low+radius <= 0
        middle_s, middle_t = (s[0]+s[1])/2, (t[0]+t[1])/2
        chart, element = self.maps.points(middle_s, middle_t)
        rates, found = self._surface(box, chart)
        rest = np.stack((1-s[1], 1-s[0]))[:, None]
        chart_t = imul((rest, np.zeros_like(rest)), chart_t)
        gap = sub(found, element)
        bound = norm((abs(gap[0]), gap[1]))
        for by, literal, (a, b) in ((chart_s, element_s, s), (chart_t, element_t, t)):
            world = add(imul(rates[0], _rows(by, slice(0, 1))), imul(rates[1], _rows(by, slice(1, 2))))
            bound = add(bound, mul(norm(largest(isub(world, literal))), ((b-a)/2, 0.)))
        value, radius = bound
        upper, lower = (value+radius)*GROW, value-radius-abs(value)*2*U
        return np.where(positive & (upper <= self.low), ACCEPT, np.where(never | positive & (lower > self.high), SPLIT, UNDECIDED)), upper

    def look(self, s, t, depth, limit=12, ahead=float('inf')):
        """The node ``(level, index)`` of this box. ``level`` has the verdicts, the upper bounds, the place of each halved
        box and the level of the halves; the first halves come first there, in the order of the halved boxes. Undecided
        boxes of a cell over several pieces are halved as well: they mostly lie across a knot and are mostly split. No
        level is begun below the depth ``limit``, nor one that takes this filter over ``ahead`` boxes in all."""
        root = level = [None]*4
        s, t = (np.array([[float(x)] for x in pair]) for pair in (s, t))
        while True:
            self.looked += s.shape[1]
            with np.errstate(all='ignore'):
                verdicts, upper = self._level(s, t)
            split = np.flatnonzero(verdicts == SPLIT if len(self.pieces) == 1 else verdicts != ACCEPT)
            place = np.full(len(verdicts), -1)
            place[split] = np.arange(len(split))
            level[:3] = verdicts.tolist(), upper.tolist(), place.tolist()
            if depth >= limit or not len(split) or self.looked+2*len(split) > ahead:
                return root, 0
            depth += 1
            s, t = s[:, split], t[:, split]
            along = s[1]-s[0] >= t[1]-t[0]                                # the proof halves the longer side
            halves = []
            for part in (0, 1):
                a, b = s.copy(), t.copy()
                a[1-part] = np.where(along, (s[0]+s[1])/2, s[1-part])
                b[1-part] = np.where(along, t[1-part], (t[0]+t[1])/2)
                halves.append((a, b))
            s, t = (np.concatenate(x, axis=1) for x in zip(*halves))
            level[3] = [None]*4
            level = level[3]


def quiet():
    """Whether NumPy now lets a rounding margin of the exact bound underflow; where not, that bound is an error."""
    return np.geterr()['under'] == 'ignore'


def halves(node):
    """The nodes of the two halves of a box, or None where the filter did not go on."""
    if node is None or node[0][3] is None or node[0][2][node[1]] < 0:
        return None, None
    level, place = node[0][3], node[0][2][node[1]]
    return (level, place), (level, place+len(level[0])//2)


def ahead_depth():
    """How deep to look ahead: the depth limit of the proof if it can be read without running anything, else None. The
    proof asks for its limit itself, where it needs it."""
    from .plane_nurbs import CURRENT_WORK
    work = CURRENT_WORK.get()
    if type(type(work)) is not type:                                     # a class of its own kind could answer itself
        return None
    limit = 12 if work is None else getattr_static(work, 'max_depth', None)
    return min(12, limit) if type(limit) is int else None


class Accepted:
    """The largest exact bound of the accepted boxes. Only a box whose upper bound lies above the largest exact bound so
    far can still raise it, so few exact bounds are calculated: one where more than ``WAITING`` boxes could, and the
    rest at the end. ``exact(s, t)`` has no effect but its result."""
    WAITING = 64

    def __init__(self, exact):
        self.exact, self.largest, self.count, self.waiting = exact, Q(0), 0, []

    def found(self, bound):
        self.largest = max(self.largest, bound)

    def add(self, upper, s, t):
        if Q(upper) > self.largest:
            self.count += 1
            heappush(self.waiting, (-upper, self.count, s, t))
            if len(self.waiting) > self.WAITING:
                self._next()

    def _next(self):
        _upper, _count, s, t = heappop(self.waiting)
        with np.errstate(under='ignore'):                                # as when this box was looked at
            self.found(self.exact(s, t))
        self.waiting = [row for row in self.waiting if Q(-row[0]) > self.largest]    
        self.waiting.sort()                                              # a sorted list is a heap

    def result(self):
        while self.waiting:
            self._next()
        return self.largest


def _regular(surface):
    """Whether the exact bound of a box inside the chart cannot refuse on this surface, and has the original algebra.

    Canonical literals and positive weights make every hull point a convex combination of the controls, and controls
    far below the largest double leave room for the rounding margin. NumPy must not raise where a margin underflows,
    and a remembered net must be the net of the surface.
    """
    from . import _source_box_hull as hull, surface_capabilities as caps
    literals = (hull._known_parts(surface) or hull._remember_parts(surface)) if hull._context(surface) else None
    return (literals is not None and all(abs(x) <= 1e300 for row in surface.controls for p in row for x in p) and quiet()
            and hull._is_net_of(caps._nurbs_net(surface), literals))


def _fraction(x):
    try:
        return type(x) is Q and type(x._numerator) is type(x._denominator) is int and x._denominator > 0 and gcd(x._numerator, x._denominator) == 1
    except AttributeError:                                               # a part was deleted
        return False


def _number(x):
    return _fraction(x) or type(x) is int or type(x) is float and isfinite(x)


def _rows_of(values, count, size, kind):
    """Whether this is an exact tuple of ``count`` exact tuples of ``size`` values of this kind."""
    return type(values) is tuple and len(values) == count and all(
        type(row) is tuple and len(row) == size and all(map(kind, row)) for row in values)


def _pair(x):
    return type(x) is tuple and len(x) == 2 and all(map(_fraction, x)) and 0 <= x[0] <= x[1] <= 1


_EXTRACTED = {}                                  # id of a control net -> surface fields and its own Bezier pieces


def _parts(piece):
    values = [*piece.u_range, *piece.v_range, *(x for row in piece.coefficients for x in row)]
    return (list(map(len, piece.coefficients)), [x._numerator for x in values], [x._denominator for x in values]) if all(
        type(x) is Q for x in values) else None


def _same_pieces(a, b, which):
    return all(len(x) == len(y) and all(_parts(x[k]) == _parts(y[k]) is not None for k in which) for x, y in zip(a, b))


def _bezier_pieces(surface):
    """The Bezier pieces the exact proof uses for a surface with canonical literals, and a function telling whether some
    of them are the pieces of the surface of now, or None. The proof keeps them by the hash of a surface, so after an
    edit in place they can be those of another one; here they are compared with an extraction of the very objects the
    surface holds. The proof has asked for its pieces before: nothing new is remembered for it here."""
    from . import _source_box_hull as hull
    from .nurbs_metric import _homogeneous
    fields, extract = hull._own_fields(surface), getattr(_homogeneous, '__wrapped__', None)
    if fields is None or extract is None:
        return None
    held = _EXTRACTED.get(id(fields[2]))
    if held is None or not all(map(is_, held[0], fields)):
        if len(_EXTRACTED) >= 16:
            _EXTRACTED.clear()
        held = _EXTRACTED[id(fields[2])] = fields, extract(surface)
    components = _homogeneous(surface)
    return components, lambda which: _same_pieces(components, held[1], which)


def box_filter(support, boundary, centre_uv, xyz_side, centre_xyz, orientation, surface_error, quad_uv, quad_xyz, quad_side):
    """The filter for one fan, or None: only a straight side and corners inside the chart, on a regular surface with
    ordinary numbers, by exact type. The exact bound of a box charges nothing, calls nothing of the caller's and cannot
    fail there. Whatever is not so, or would refuse here, is left to the proof, which may refuse earlier or not at all.
    To be called after the proof has calculated a bound in this fan: then the net and the pieces it keeps are there."""
    from .errors import GeometryError
    from .regular_source_reference import SourceNode, SourceSide
    if (type(boundary) is not SourceSide or boundary.curve is not None or type(orientation) is not int or orientation not in (1, -1)
            or type(boundary.start) is not SourceNode or type(boundary.end) is not SourceNode or not _number(surface_error)):
        return None
    side = boundary.start.box, boundary.end.box
    if not (_rows_of(side, 2, 2, _pair) and _rows_of((centre_uv,), 1, 2, _fraction) and all(0 <= x <= 1 for x in centre_uv)
            and _rows_of(xyz_side, 2, 3, _fraction) and _rows_of((centre_xyz,), 1, 3, _fraction)):
        return None
    if quad_uv is None:
        if quad_xyz is not None:
            return None
        corners = *side, tuple((x, x) for x in centre_uv)
    else:
        if (type(quad_side) is not int or not 0 <= quad_side < 4 or not _rows_of(quad_uv, 4, 2, _pair)
                or not _rows_of(quad_xyz, 4, 3, _number) or side != (quad_uv[quad_side], quad_uv[(quad_side+1) % 4])):
            return None
        corners = quad_uv
    if not _regular(support):
        return None
    try:
        chart = [tuple(map(Q, r)) for r in (support.u_range, support.v_range)]
        spans = [sorted(a+t*(b-a) for t in (min(x for x, _ in row), max(x for _, x in row))) for (a, b), row in zip(chart, zip(*corners))]
        over = 1
        for knots, (low, high) in zip((support.knots_u, support.knots_v), spans):
            over *= 1+len({k for k in knots if low < k < high})
        found = _bezier_pieces(support) if over <= 9 else None     # a cell over many pieces: the exact way
        if found is None:
            return None
        components, unchanged = found
        touched = [k for k, piece in enumerate(components[3])
                   if all(r[0] < span[1] and span[0] < r[1] for r, span in zip((piece.u_range, piece.v_range), spans))]
        if not 1 <= len(touched) <= 9 or not unchanged(touched):
            return None
        pieces = [_Piece(support, chart, components, k, len(touched) == 1) for k in touched]
        maps = (_TriangleMaps(side, centre_uv, xyz_side, centre_xyz) if quad_uv is None else _QuadMaps(corners, quad_xyz, quad_side))
        return BoxFilter(maps, pieces, orientation, surface_error)
    except (OverflowError, GeometryError, AttributeError):               # too large a number, too many pieces, an edited one
        return None
