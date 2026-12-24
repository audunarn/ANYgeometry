"""Exact statements about single points of ``F = 0`` on a fixed coordinate section.

All coordinates are local to one knot span per axis. The two pieces are exact
polynomials, so a box may reach past the span; what lies there has no geometric
meaning and only serves the proof.
"""
from __future__ import annotations

from fractions import Fraction
import math

from ._bernstein import subbox
from ._certificate import certify_prepared
from ._continuation import _det, _snap
from ._intervals import Interval

UNIT = ((Fraction(0), Fraction(1)),)*4


def cofactors(pair, region):
    """Signed minors of the Jacobian over ``region``: a tangent of the zero set."""
    _, jacobian = pair.value_and_jacobian(pair.enclose(region))
    return tuple(_det([[row[j] for j in range(4) if j != k] for row in jacobian]).scale(-1 if k % 2 else 1)
                 for k in range(4))


def contract(pair, free, phi, region, steps, mode="filtered"):
    """Enclosure of every zero in ``region`` with ``x_free`` in ``phi``. None: there is no zero."""
    region = list(region)
    region[free] = (phi.lo, phi.hi)
    columns = [k for k in range(4) if k != free]
    for _ in range(steps):
        image = certify_prepared(pair, UNIT, free, [Interval(*region[k]) for k in columns], phi,
                                 for_root_filter=True, interval_mode=mode).unknown_enclosure
        if not image:
            break
        narrowed = list(region)
        for k, x in zip(columns, image):
            x = _snap(x)
            low, high = max(region[k][0], x.lo), min(region[k][1], x.hi)
            if low > high:
                return None
            narrowed[k] = (low, high)
        if narrowed == region:
            break
        region = narrowed
    return tuple(region)


def _simplest(low, high):
    """The fraction with the smallest denominator in ``[low, high]``."""
    p, q, last_p, last_q = 1, 0, 0, 1            # the continued fraction so far
    while True:
        whole = math.floor(low)
        term = whole if whole == low else whole+1 if whole+1 <= high else None
        n = whole if term is None else term
        p, q, last_p, last_q = n*p+last_p, n*q+last_q, p, q
        if term is not None:
            return Fraction(p, q)
        low, high = 1/(high-whole), 1/(low-whole)


def _dyadic(low, high):
    """The fraction with the smallest power of two below the line in ``[low, high]``."""
    if low == high:
        return low
    power = 0
    while True:
        n = math.ceil(low*(1 << power))
        if Fraction(n, 1 << power) <= high:
            return Fraction(n, 1 << power)
        power += 1


def _exact_solution(pair, box, fixed):
    """A rational point of the box is an exact zero with the fixed coordinates."""
    for pick in (_simplest, _dyadic):
        point = [fixed[k] if k in fixed else pick(*box[k]) for k in range(4)]
        value, _ = pair.value_and_jacobian(pair.enclose([(x, x) for x in point]))
        if all(x.lo == x.hi == 0 for x in value):
            return True
    return False


def _common_plane(points):
    """Exact ``(n, -d)`` with ``n.P = d w`` for homogeneous points that span one plane, else None."""
    rows, pivots, rank = [list(p) for p in points], [], 0
    for column in range(4):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][column]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        divisor = rows[rank][column]
        rows[rank] = [x/divisor for x in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][column]:
                factor = rows[i][column]
                rows[i] = [x-factor*y for x, y in zip(rows[i], rows[rank])]
        pivots.append(column)
        rank += 1
    if rank != 3:
        return None
    free = next(c for c in range(4) if c not in pivots)
    plane = [Fraction(0)]*4
    plane[free] = Fraction(1)
    for i, column in enumerate(pivots):
        plane[column] = -rows[i][free]
    return plane if any(plane[:3]) else None


def _coplanar_solution(pair, box, fixed):
    """The two fixed coordinate curves lie in one plane and cross in the box.

    Two equations then remain for the two other coordinates, and a strict
    Newton inclusion proves one solution of all three.
    """
    grids = tuple(subbox(grid, *(x for k in axes for x in ((fixed[k],)*2 if k in fixed else UNIT[k])))
                  for grid, axes in ((pair.a, (0, 1)), (pair.b, (2, 3))))
    plane = _common_plane([p for grid in grids for row in grid for p in row])
    if plane is None:
        return False
    normal_axis = max(range(3), key=lambda k: abs(plane[k]))
    kept = [k for k in range(3) if k != normal_axis]         # equations that complete the plane's one
    unknown = [k for k in range(4) if k not in fixed]
    middle = {k: (box[k][0]+box[k][1])/2 for k in unknown}
    value, at_middle = pair.value_and_jacobian(pair.enclose(
        [(fixed[k],)*2 if k in fixed else (middle[k],)*2 for k in range(4)]))
    _, over_box = pair.value_and_jacobian(pair.enclose(
        [(fixed[k],)*2 if k in fixed else box[k] for k in range(4)]))
    (a, b), (c, d) = ([at_middle[row][k].mid for k in unknown] for row in kept)
    determinant = a*d-b*c
    if not determinant:
        return False
    try:                                                     # any fixed inverse is valid; a short one is fast
        inverse = tuple(tuple(Fraction(float(x/determinant)) for x in row) for row in ((d, -b), (-c, a)))
    except OverflowError:
        return False
    for i, k in enumerate(unknown):
        image = Interval(middle[k])-sum((value[row].scale(inverse[i][j]) for j, row in enumerate(kept)), Interval(0))
        for n, other in enumerate(unknown):
            slope = sum((over_box[row][other].scale(inverse[i][j]) for j, row in enumerate(kept)), Interval(0))
            image = image+(Interval(int(i == n))-slope)*(Interval(*box[other])-Interval(middle[other]))
        if not image.strictly_inside(Interval(*box[k])):
            return False
    return True


def meets_both(pair, wide, tight, first, second):
    """Prove that the one zero in ``wide`` with ``first`` also has ``second``.

    ``first`` and ``second`` are ``(coordinate, value)``. The caller has proved
    that ``wide`` holds exactly one zero on ``first`` and that it lies in
    ``tight``. Any zero found here on both values is therefore that point.
    """
    if first[0] == second[0]:
        return False
    fixed = dict((first, second))
    if not wide[second[0]][0] <= second[1] <= wide[second[0]][1]:
        return False
    return _exact_solution(pair, tight, fixed) or _coplanar_solution(pair, wide, fixed)
