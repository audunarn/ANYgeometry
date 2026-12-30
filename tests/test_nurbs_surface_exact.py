"""Independent rational checks of the public batched NURBS surface methods."""

from bisect import bisect_left, bisect_right
from fractions import Fraction as F
from math import comb
from sys import float_info

import numpy as np
import pytest

from anygeometry.nurbs import NurbsSurface


def _de_boor(values, knots, degree, t, upper):
    """Interpolate a scalar and differentiate each blend twice in exact arithmetic."""
    k = bisect_left(knots, t) - 1 if t == upper else bisect_right(knots, t) - 1
    row = [(F(x), F(0), F(0)) for x in values[k-degree:k+1]]
    for level in range(1, degree+1):
        for j in range(degree, level-1, -1):
            i = k - degree + j
            width = knots[i+degree-level+1] - knots[i]
            a = (t-knots[i]) / width
            lo, hi = row[j-1], row[j]
            row[j] = tuple((1-a)*lo[d] + a*hi[d] + (d*(hi[d-1]-lo[d-1])/width if d else 0)
                           for d in range(3))
    return row[-1]


_ORDERS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))


def _exact(surface, uv):
    # All fixture coordinates and affine parameter maps are exactly representable.
    u0, u1 = map(F, surface.u_range)
    v0, v1 = map(F, surface.v_range)
    u = u0 + (u1-u0)*F(uv[0])
    v = v0 + (v1-v0)*F(uv[1])
    ku, kv = tuple(map(F, surface.knots_u)), tuple(map(F, surface.knots_v))
    weights = surface.weights or [[1]*len(surface.controls[0])]*len(surface.controls)
    homogeneous = {}
    for axis in range(4):
        rows = []
        for row, ws in zip(surface.controls, weights):
            values = [F(w)*(F(point[axis]) if axis < 3 else 1) for point, w in zip(row, ws)]
            rows.append(_de_boor(values, kv, surface.degree_v, v, max(v0, v1)))
        for b in range(3):
            values = _de_boor([r[b] for r in rows], ku, surface.degree_u, u, max(u0, u1))
            for a in range(3-b):
                homogeneous[a, b, axis] = values[a]*(u1-u0)**a*(v1-v0)**b
    # Solve the differentiated product W*S = A in order of increasing total degree.
    answer = {}
    for a, b in _ORDERS:
        for axis in range(3):
            remainder = sum(comb(a, i)*comb(b, j)*homogeneous[i, j, 3]*answer[a-i, b-j, axis]
                            for i in range(a+1) for j in range(b+1) if i+j)
            answer[a, b, axis] = (homogeneous[a, b, axis]-remainder)/homogeneous[0, 0, 3]
    return answer


def _factor(degree, chart, knots):
    shortest = min(F(y)-F(x) for x, y in zip(knots, knots[1:]) if x < y)
    return degree * abs(F(chart[1])-F(chart[0])) / shortest


@pytest.mark.parametrize("p,q,weighted,chart_u,chart_v,scale", [
    (1, 2, False, (0., 1.), (0., 1.), 1.),
    (3, 2, True, (.5, 0.), (.25, .5), 2.**-400),
    (2, 3, True, (0., .5), (1., 0.), 2.**400),
    (7, 1, True, (1., 0.), (0., 1.), 1.),
])
def test_tensor_product_matches_exact_de_boor(p, q, weighted, chart_u, chart_v, scale):
    def knots(d):
        return (0.,)*(d+1) + (.5,)*d + (1.,)*(d+1)
    controls = [[(scale*(i-j), scale*(i*j-2), scale*((i+2*j) % 5)) for j in range(2*q+1)]
                for i in range(2*p+1)]
    weights = [[1+(3*i+j) % 4 for j in range(2*q+1)] for i in range(2*p+1)] if weighted else None
    s = NurbsSurface(p, q, knots(p), knots(q), controls, weights, chart_u, chart_v)
    uv = np.array([[0., 0.], [1., 1.], [.5, .5], [.125, .75], [.625, .375], [1., 0.], [0., 1.]])
    result = (s.evaluate_many(uv), *s.derivatives_many(uv), *s.second_derivatives_many(uv))
    c = F(float(np.max(np.abs(controls))))
    ratio = F(int(np.max(weights)), int(np.min(weights))) if weighted else 1
    fu, fv = _factor(p, chart_u, s.knots_u), _factor(q, chart_v, s.knots_v)
    for index, point in enumerate(uv):
        expected = _exact(s, point)
        for (a, b), values in zip(_ORDERS, result, strict=True):
            bound = 1000*F(float_info.epsilon)*c*ratio**(a+b+1)*fu**a*fv**b
            for axis, value in enumerate(values[index]):
                assert abs(F(value)-expected[a, b, axis]) <= bound, (index, a, b, axis)
