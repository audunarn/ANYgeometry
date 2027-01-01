"""Exact planes, convex bodies and flat facets, for :mod:`anygeometry.joined_plates`.

Every plane is ``n . x = d`` with a normal ``n`` of whole numbers. The side of a plate of thickness ``t`` is half a
thickness from its middle plane, so its ``d`` holds ``t / 2 * sqrt(n . n)``. A corner is where three planes meet, and
is linear in the three ``d``. So every coordinate is a *number*
``c0 + c1 * sqrt(k1) + c2 * sqrt(k2) + ...`` with fractions ``c`` and the same few ``k`` in the whole joint. The
``k`` are chosen so that no ratio of two of them, and none of them, is the square of a fraction. Then the roots are linearly independent over
the fractions: two numbers are equal only if all their ``c`` are equal, and a number that is not zero shows its sign when the roots
are worked out far enough. Which side of a plane a point is on, and whether two points are the same, is
therefore decided exactly, also for slanted plates. Only areas and volumes, which are products, are given as bounds.
"""
from __future__ import annotations

from fractions import Fraction
from functools import cmp_to_key
from math import gcd, inf, isqrt, lcm, nextafter

__all__ = ["Bodies", "Numbers", "cross", "dot", "primitive"]

BITS = 320                         # of the roots and of the sums behind areas and volumes
ONE = 1 << BITS


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def primitive(vector):
    """The shortest vector of whole numbers in the direction of a vector of fractions (not zero)."""
    values = [Fraction(v) for v in vector]
    scale = lcm(*(v.denominator for v in values))
    whole = [int(v * scale) for v in values]
    shared = gcd(*whole)
    return tuple(v // shared for v in whole)


def _square_root(value):
    """The root of a positive fraction if it is a fraction, else None."""
    top, bottom = isqrt(value.numerator), isqrt(value.denominator)
    return Fraction(top, bottom) if top * top == value.numerator and bottom * bottom == value.denominator else None


class Numbers:
    """The numbers of one joint. ``sizes`` are the squared lengths (whole numbers) of all normals whose length is needed."""

    def __init__(self, sizes):
        self.roots = [1]           # the k of each place in a number; the first place is the plain fraction
        for size in sorted(set(sizes)):
            if all(_square_root(Fraction(size, k)) is None for k in self.roots):
                self.roots.append(size)
        self.width = len(self.roots)
        self.low = [ONE] + [isqrt(k << 2 * BITS) for k in self.roots[1:]]
        self.zero = (Fraction(0),) * self.width

    def plain(self, value):
        return (Fraction(value),) + self.zero[1:]

    def root(self, size, factor=1):
        """``factor * sqrt(size)``."""
        for place, k in enumerate(self.roots):
            ratio = _square_root(Fraction(size, k))
            if ratio is not None:
                return tuple(ratio * factor if i == place else Fraction(0) for i in range(self.width))
        raise ValueError("the root of a size that was not announced")

    def sign(self, number):
        first = number[0].numerator
        if self.width == 1 or not any(number[1:]):
            return (first > 0) - (first < 0)
        try:
            plain = [float(c) for c in number]
            approximate = [c * float(k) ** 0.5 for c, k in zip(plain, self.roots)]
            total, size = sum(approximate), sum(map(abs, approximate))
            safe = all(abs(p) > 1e-250 for p, c in zip(plain, number) if c)
        except OverflowError:
            safe = False
        if safe and abs(total) > 1e-12 * size:
            return 1 if total > 0 else -1
        # Not zero, because its places are not all zero: some number of bits shows the sign.
        scale = lcm(*(c.denominator for c in number))
        whole = [int(c * scale) for c in number]
        bits = 128
        while True:
            low = high = whole[0] << bits
            for c, k in zip(whole[1:], self.roots[1:]):
                if c:
                    below = isqrt(k << 2 * bits)
                    low += c * (below if c > 0 else below + 1)
                    high += c * (below + 1 if c > 0 else below)
            if low > 0:
                return 1
            if high < 0:
                return -1
            bits *= 2

    def interval(self, number):
        """Whole numbers ``low <= number * ONE <= high``."""
        low = high = Fraction(number[0] * ONE)
        for c, below in zip(number[1:], self.low[1:]):
            if c:
                low += c * (below if c > 0 else below + 1)
                high += c * (below + 1 if c > 0 else below)
        return low.numerator // low.denominator, -(-high.numerator // high.denominator)

    def nearest(self, number):
        """The float next to the number (the sign of a zero is plus)."""
        if not any(number[1:]):
            return float(number[0]) + 0.0
        bits = BITS
        while True:                                                   # ends: the number is not a fraction, so not halfway
            low = high = number[0]
            for c, k in zip(number[1:], self.roots[1:]):
                if c:
                    below = isqrt(k << 2 * bits)
                    low += c * Fraction(below if c > 0 else below + 1, 1 << bits)
                    high += c * Fraction(below + 1 if c > 0 else below, 1 << bits)
            try:
                if float(low) == float(high):
                    return float(low) + 0.0
            except OverflowError:                                     # a bound beyond the floats: closer, unless the number is too
                if bits > 1 << 16:
                    raise
            bits *= 2


def times(a, b):
    products = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return min(products) >> BITS, -(-max(products) >> BITS)


def plus(a, b):
    return a[0] + b[0], a[1] + b[1]


def scaled(a, factor):
    """An interval times a fraction."""
    ends = (a[0] * factor, a[1] * factor)
    low, high = min(ends), max(ends)
    return low.numerator // low.denominator, -(-high.numerator // high.denominator)


def float_bounds(interval):
    """The floats around an interval."""
    low, high = Fraction(interval[0], ONE), Fraction(interval[1], ONE)
    below, above = float(low), float(high)
    return (below if Fraction(below) <= low else nextafter(below, -inf),
            above if Fraction(above) >= high else nextafter(above, inf))


class Bodies:
    """Planes, points and convex bodies.

    A *half space* is ``(plane, side)``: the points with ``side * (n . x - d) <= 0``, so ``side * n`` points out of it.
    A *body* is a dict from each half space that bounds it to its corners there, counter-clockwise seen from outside.
    A *facet* is a flat convex piece on a half space: ``(corner, half space)`` in the same order, where the half space
    bounds the facet along the edge from that corner to the next.
    """

    def __init__(self, numbers):
        self.numbers = numbers
        self.normals, self.offsets, self.points = [], [], []
        self._planes, self._points, self._sides = {}, {}, {}

    # -- planes and points
    def half_space(self, normal, offset):
        """The half space ``normal . x <= offset`` (any fractions, offset a number)."""
        whole = primitive(normal)
        side = 1 if next(v for v in whole if v) > 0 else -1
        place = next(i for i, v in enumerate(whole) if v)
        factor = Fraction(whole[place] * side) / Fraction(normal[place])
        key = tuple(v * side for v in whole), tuple(c * factor for c in offset)
        plane = self._planes.get(key)
        if plane is None:
            plane = self._planes[key] = len(self.normals)
            self.normals.append(key[0])
            self.offsets.append(key[1])
        return plane, side

    def outward(self, half_space):
        return tuple(v * half_space[1] for v in self.normals[half_space[0]])

    def along(self, vector, point):
        """``vector . point``, a number."""
        x, y, z = self.points[point]
        a, b, c = vector
        return tuple(a * p + b * q + c * r for p, q, r in zip(x, y, z))

    def side(self, plane, point):
        """-1, 0 or 1: where the point is, seen along the plane's own normal."""
        key = plane, point
        got = self._sides.get(key)
        if got is None:
            value = self.along(self.normals[plane], point)
            got = self._sides[key] = self.numbers.sign(tuple(v - d for v, d in zip(value, self.offsets[plane])))
        return got

    def point(self, coordinates):
        index = self._points.get(coordinates)
        if index is None:
            index = self._points[coordinates] = len(self.points)
            self.points.append(coordinates)
        return index

    def meet(self, p, q, r):
        """The point where three planes meet."""
        a, b, c = self.normals[p], self.normals[q], self.normals[r]
        bc, ca, ab = cross(b, c), cross(c, a), cross(a, b)
        size = dot(a, bc)
        if not size:
            raise ArithmeticError("planes without a common point")
        rows = list(zip(self.offsets[p], self.offsets[q], self.offsets[r]))
        return self.point(tuple(tuple((u * bc[i] + v * ca[i] + w * ab[i]) / size for u, v, w in rows) for i in range(3)))

    def compare(self, vector, a, b):
        """-1, 0 or 1: whether point ``a`` is before, level with or after point ``b`` along a vector."""
        return self.numbers.sign(tuple(p - q for p, q in zip(self.along(vector, a), self.along(vector, b))))

    # -- convex bodies
    def block(self, low, high):
        """The body between two corners (fractions)."""
        plain = self.numbers.plain
        sides = [[self.half_space(tuple(-int(i == k) for i in range(3)), plain(-low[k])),
                  self.half_space(tuple(int(i == k) for i in range(3)), plain(high[k]))] for k in range(3)]
        corner = {(i, j, k): self.meet(sides[0][i][0], sides[1][j][0], sides[2][k][0])
                  for i in (0, 1) for j in (0, 1) for k in (0, 1)}
        ring = ((0, 0), (1, 0), (1, 1), (0, 1))
        body = {}
        for axis in range(3):
            for end in (0, 1):
                loop = []
                for u, v in ring if end else ring[::-1]:
                    place = [0, 0, 0]
                    place[axis], place[(axis + 1) % 3], place[(axis + 2) % 3] = end, u, v
                    loop.append(corner[tuple(place)])
                body[sides[axis][end]] = loop
        return body

    def cut(self, body, half_space):
        """The part of a body in a half space, or None when that has no volume."""
        plane, side = half_space
        at = {v: side * self.side(plane, v) for loop in body.values() for v in loop}
        if max(at.values()) <= 0:
            return body
        if min(at.values()) >= 0:
            return None
        owner = {(a, b): face for face, loop in body.items() for a, b in _steps(loop)}
        out, ends = {}, set()
        for face, loop in body.items():
            kept = []
            for a, b in _steps(loop):
                if at[a] <= 0:
                    kept.append(a)
                if at[a] * at[b] < 0:
                    kept.append(self.meet(face[0], owner[b, a][0], plane))
            if len(kept) >= 3:
                out[face] = kept
                ends.update(_steps(kept))
        after = {b: a for a, b in ends if (b, a) not in ends}
        start = min(after)
        cap = [start]
        while after[cap[-1]] != start:
            cap.append(after[cap[-1]])
        out[half_space] = cap
        return out

    def common(self, body, half_spaces):
        for half_space in half_spaces:
            if body is not None:
                body = self.cut(body, half_space)
        return body

    def without(self, body, other):
        """A body minus another one, as convex bodies that do not overlap."""
        if self.common(body, other) is None:
            return [body]
        out = []
        for plane, side in sorted(other):
            outside = self.cut(body, (plane, -side))
            if outside is not None:
                out.append(outside)
            body = self.cut(body, (plane, side))
        return out

    def volume(self, body):
        return self.enclosed(((face, [loop]) for face, loop in body.items()))

    # -- flat facets
    def facets(self, body):
        owner = {(a, b): face for face, loop in body.items() for a, b in _steps(loop)}
        return [(face, [(a, owner[b, a]) for a, b in _steps(loop)]) for face, loop in body.items()]

    def cut_facet(self, on, facet, half_space):
        """The part of a facet on plane ``on`` in a half space, or None when that has no area."""
        plane, side = half_space
        at = [side * self.side(plane, v) for v, _edge in facet]
        if max(at) <= 0:
            return facet
        if min(at) >= 0:
            return None
        out = []
        for i, (corner, edge) in enumerate(facet):
            here, there = at[i], at[(i + 1) % len(at)]
            if here < 0:
                out.append((corner, edge))
                if there > 0:
                    out.append((self.meet(on, edge[0], plane), half_space))
            elif here == 0:
                out.append((corner, half_space if there > 0 else edge))
            elif there < 0:
                out.append((self.meet(on, edge[0], plane), edge))
        return out

    def facet_without(self, on, facet, other):
        """A facet minus another one on the same plane, as facets; None when they have no area in common."""
        rest = facet
        for _corner, edge in other:
            rest = self.cut_facet(on, rest, edge)
            if rest is None:
                return None
        out, rest = [], facet
        for _corner, (plane, side) in other:
            outside = self.cut_facet(on, rest, (plane, -side))
            if outside is not None:
                out.append(outside)
            rest = self.cut_facet(on, rest, (plane, side))
        return out

    def turned_area(self, normal, loops):
        """Interval of ``normal . (sum of a x b over the steps of the loops)``: twice the area times the length of the normal."""
        total = (0, 0)
        boxes = {}
        for loop in loops:
            for v in loop:
                if v not in boxes:
                    boxes[v] = [self.numbers.interval(c) for c in self.points[v]]
            for a, b in _steps(loop):
                p, q = boxes[a], boxes[b]
                for i in range(3):
                    if normal[i]:
                        j, k = (i + 1) % 3, (i + 2) % 3
                        one, two = times(p[j], q[k]), times(p[k], q[j])
                        total = plus(total, scaled((one[0] - two[1], one[1] - two[0]), Fraction(normal[i])))
        return total

    def area(self, half_space, loops):
        """Interval of the area of a flat piece with its loops in the order of the class."""
        normal = self.outward(half_space)
        size = dot(normal, normal)
        root = isqrt(size << 2 * BITS)
        # twice the area times |n|, times |n| / n.n / 2
        return scaled(times(self.turned_area(normal, loops), (root, root + 1)), Fraction(1, 2 * size))

    def enclosed(self, pieces):
        """Interval of the volume inside closed flat pieces ``(half space, loops)``."""
        total = (0, 0)
        for (plane, side), loops in pieces:
            normal = self.normals[plane]
            turned = self.turned_area(normal, loops)
            total = plus(total, scaled(times(turned, self.numbers.interval(self.offsets[plane])),
                                       Fraction(1, 6 * dot(normal, normal))))
        return total

    # -- outlines of sets of facets
    def between(self, candidates, on, edge, a, b):
        """The candidates strictly between ``a`` and ``b`` on the line of two planes, in order from ``a``, and the direction."""
        direction = primitive(cross(self.normals[on], self.normals[edge]))
        if self.compare(direction, a, b) > 0:
            direction = tuple(-v for v in direction)
        inside = [v for v in candidates if v != a and v != b and not self.side(on, v) and not self.side(edge, v)
                  and self.compare(direction, a, v) < 0 < self.compare(direction, b, v)]
        inside.sort(key=cmp_to_key(lambda p, q: self.compare(direction, p, q)))
        return inside, direction

    def outlines(self, half_space, facets):
        """The connected regions that facets on one half space form: per region a list of loops of ``(corner, edge plane,
        direction)``, the region on the left of each loop seen from outside."""
        on = half_space[0]
        corners = sorted({v for facet in facets for v, _edge in facet})
        steps, leader = {}, list(range(len(facets)))

        def find(i):
            while leader[i] != i:
                i = leader[i]
            return i

        for index, facet in enumerate(facets):
            for i, (a, edge) in enumerate(facet):
                b = facet[(i + 1) % len(facet)][0]
                inside, direction = self.between(corners, on, edge[0], a, b)
                for p, q in zip([a, *inside], [*inside, b]):
                    other = steps.pop((q, p), None)
                    if other is not None:
                        leader[find(index)] = find(other[2])
                    elif (p, q) in steps:
                        raise ArithmeticError("facets that overlap")
                    else:
                        steps[p, q] = edge[0], direction, index
        regions = {}
        for (p, q), (edge, direction, index) in sorted(steps.items()):
            regions.setdefault(find(index), {}).setdefault(p, []).append((q, edge, direction))
        normal = self.outward(half_space)
        return [self._loops(leaving, normal) for _index, leaving in sorted(regions.items())]

    def _loops(self, leaving, normal):
        loops = []
        while leaving:
            start = min(leaving)
            loop, at, came = [], start, None
            while True:
                ways = leaving[at]
                way = ways[0] if came is None or len(ways) == 1 else _sharpest_left(ways, came, normal)
                ways.remove(way)
                if not ways:
                    del leaving[at]
                loop.append((at, way[1], way[2]))
                at, came = way[0], way[2]
                if at == start and (at not in leaving or self._closes(loop, leaving[at], came, normal)):
                    break
            loops.append(loop)
        return loops

    def _closes(self, loop, ways, came, normal):
        """At a start with more loops through it: whether this loop's own first step is the next one from here."""
        first = (None, loop[0][1], loop[0][2])
        return _sharpest_left([*ways, first], came, normal) is first


def _steps(loop):
    return zip(loop, [*loop[1:], loop[0]])


def _sharpest_left(ways, came, normal):
    """The way whose direction is the first one met when turning clockwise from straight back."""
    back = tuple(-v for v in came)

    def turn(direction):
        """Half (0: up to straight on, turning clockwise from back; 1: beyond) of a direction."""
        across = dot(cross(direction, back), normal)
        return 0 if across > 0 or (across == 0 and dot(direction, back) < 0) else 1

    def order(one, two):
        p, q = turn(one[2]), turn(two[2])
        if p != q:
            return p - q
        across = dot(cross(one[2], two[2]), normal)
        return 1 if across > 0 else -1 if across < 0 else 0

    return sorted(ways, key=cmp_to_key(order))[0]
