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
