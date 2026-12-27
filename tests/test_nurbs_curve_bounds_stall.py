"""A segment whose bounds stalled although it is proved: a weighted cubic patch cut by a slanted flat sheet.

The contraction of a point stopped at a quarter of the chart in the world coordinates, and the slope was refused there. About the
local origin the segment was proved with, it goes down to rounding.
"""
from fractions import Fraction as Q

import numpy as np
import pytest

from anygeometry.nurbs import NurbsSurface
from anygeometry.nurbs_intersection_curve import NurbsSurfaceIntersectionCurve, intersection_curve_operation
from test_nurbs_pair_publication import owner

HEIGHTS = ((-.25, -.16, .18, .05, -.24), (.46, .49, .3, .64, .27), (.93, 1.01, .96, 1.05, 1.14),
           (1.77, 1.37, 1.59, 1.62, 1.38), (1.7, 2.28, 1.88, 1.89, 2.24))
WEIGHTS = ((1.11, 1.03, 1.24, .72, 1.19), (.96, .76, 1.16, 1.35, .85), (1.14, .91, 1.22, 1.21, .85),
           (1.28, 1.16, 1.18, 1.27, 1.), (1.23, 1.31, .77, 1.29, .98))
KNOTS = (0., 0., 0., 0., .5, 1., 1., 1., 1.)
PATCH = NurbsSurface(3, 3, KNOTS, KNOTS, tuple(tuple((float(i), float(j), z) for j, z in enumerate(row))
                                               for i, row in enumerate(HEIGHTS)), WEIGHTS)
SHEET = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (((-1., -1., .94), (-1., 5., .73)), ((5., -1., .94), (5., 5., .73))))
STALLED = 7


def basis(degree, i, x):
    """Cox-de Boor in fractions, inside the knot range."""
    knots = tuple(map(Q, KNOTS))
    if degree == 0:
        return Q(knots[i] <= x < knots[i+1])
    left, right = knots[i+degree]-knots[i], knots[i+degree+1]-knots[i+1]
    return ((x-knots[i])/left*basis(degree-1, i, x) if left else 0)+(
        (knots[i+degree+1]-x)/right*basis(degree-1, i+1, x) if right else 0)


def above(u, v):
    """The patch's height over the sheet, times its positive weight."""
    slope = (Q(.73)-Q(.94))/6
    return sum(basis(3, i, u)*basis(3, j, v)*Q(WEIGHTS[i][j])*(Q(HEIGHTS[i][j])-Q(.94)-slope*(j+1))
               for i in range(5) for j in range(5))


def test_the_slope_is_known_on_every_segment():
    curve = NurbsSurfaceIntersectionCurve(owner(PATCH, SHEET)).for_support(PATCH)
    count, step = len(curve.owner.segments), Q(1, 2**20)
    with intersection_curve_operation():
        for k in range(count):
            t = (k+Q(1, 2))/count
            charts, rates = curve._shape()._chart_part(t, t)
            assert all(high-low < 1e-9 for chart in charts for low, high in chart)
            u, v = (Q(low+high)/2 for low, high in charts[0])
            assert abs(above(u, v)) < Q(1, 10**9)
            across = [(above(u+step, v)-above(u-step, v))/2/step, (above(u, v+step)-above(u, v-step))/2/step]
            slope = curve.chart_derivative([float(t)])[0]
            assert np.linalg.norm(slope) > .1
            assert float(sum(a*Q(float(s)) for a, s in zip(across, slope))) == pytest.approx(0, abs=1e-7)
            chord = (curve.chart([float(t)+1e-5])-curve.chart([float(t)-1e-5]))[0]/2e-5
            assert slope == pytest.approx(chord, abs=1e-6)
    assert STALLED < count


def test_a_part_of_the_segment_that_stalled():
    curve = NurbsSurfaceIntersectionCurve(owner(PATCH, SHEET)).for_support(PATCH)
    count = len(curve.owner.segments)
    with intersection_curve_operation():
        widths = []
        for parts in (4, 16, 64):
            low, high = (STALLED+Q(1, 4))/count, (STALLED+Q(1, 4)+Q(1, parts))/count
            charts, _rates = curve._shape()._chart_part(low, high)
            widths.append(max(float(b-a) for a, b in charts[0]))
            for t in np.linspace(float(low), float(high), 9)[1:-1]:
                assert all(a-1e-12 <= x <= b+1e-12 for x, (a, b) in zip(curve.chart([t])[0], charts[0]))
    assert widths[1] < .5*widths[0] and widths[2] < .5*widths[1]


def slope_of_basis(i, x):
    knots = tuple(map(Q, KNOTS))
    left, right = knots[i+3]-knots[i], knots[i+4]-knots[i+1]
    return (3/left*basis(2, i, x) if left else 0)-(3/right*basis(2, i+1, x) if right else 0)


def truth(u, near):
    """The curve where the patch's first coordinate is ``u``, from the definitions alone, in fractions.

    ``v`` is bracketed by a change of sign. Returned are the points of the two charts, and per unit of ``u`` the derivatives of
    both charts and of the world curve, all to about 1e-39.
    """
    low, high = near-Q(1, 10**6), near+Q(1, 10**6)
    sign = above(u, low) > 0
    assert (above(u, high) > 0) is not sign                                 # a root of the exact equation lies between
    while high-low > Q(1, 10**40):
        middle = Q(round((low+high)*2**149), 2**150)
        low, high = (middle, high) if (above(u, middle) > 0) is sign else (low, middle)
    v = (low+high)/2
    values, slopes = ([[of(i, x) for i in range(5)] for x in (u, v)] for of in (lambda i, x: basis(3, i, x), slope_of_basis))
    net = [(i, j, Q(WEIGHTS[i][j]), (i, j, Q(HEIGHTS[i][j]), 1)) for i in range(5) for j in range(5)]
    point, along_u, along_v = ([sum(first[i]*second[j]*w*c[axis] for i, j, w, c in net) for axis in range(4)] for first, second in (
        values, (slopes[0], values[1]), (values[0], slopes[1])))
    x, y, _z = world = [part/point[3] for part in point[:3]]
    along_u, along_v = ([(d[axis]-world[axis]*d[3])/point[3] for axis in range(3)] for d in (along_u, along_v))
    lean = (Q(.73)-Q(.94))/6                                                # the sheet: z = .94 + lean (y + 1)
    rate = -(along_u[2]-lean*along_u[1])/(along_v[2]-lean*along_v[1])
    speed = [a+rate*b for a, b in zip(along_u, along_v)]
    return ((u, v), ((x+1)/6, (y+1)/6)), ((1, rate), (speed[0]/6, speed[1]/6), speed)


def test_the_bounds_of_that_segment_hold_the_true_curve():
    """Boxes and derivatives of both charts and of the world curve against the roots of the exact equation."""
    curve = NurbsSurfaceIntersectionCurve(owner(PATCH, SHEET)).for_support(PATCH)
    count = len(curve.owner.segments)
    stations = curve.owner.segments[STALLED][5]                             # both are sections u = constant of the patch
    assert [station[1] for station in stations] == [0, 0]
    first, last = (station[2] for station in stations)                      # between them u runs evenly
    with intersection_curve_operation():
        shape = curve._shape()
        for low, high in [(Q(j, 8), Q(j, 8)) for j in range(1, 8)]+[(Q(1, 4), Q(1, 2)), (Q(1, 2), Q(17, 32)), (Q(5, 8), Q(641, 1024))]:
            charts, rates = shape._chart_part((STALLED+low)/count, (STALLED+high)/count)
            for place in {low, (low+high)/2, high}:
                station = (STALLED+place)/count
                points, speeds = truth(first+place*(last-first), sum(shape._chart_part(station, station)[0][0][1])/2)
                for box, point in zip(charts, points):
                    assert all(a <= x <= b for x, (a, b) in zip(point, box))
                for given in (rates, shape._rates(station)):
                    for row, exact in zip(given, speeds):
                        assert all(x.lo <= (last-first)*count*y <= x.hi for x, y in zip(row, exact))
