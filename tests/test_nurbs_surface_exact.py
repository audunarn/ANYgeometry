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


@pytest.mark.parametrize("width_u,width_v,reverse_u,reverse_v", [
    (2.**-550, 2.**-550, False, False),  # both squares and the mixed product round to zero
    (2.**-550, 2.**-550, True, False),
    (2.**-640, 2.**-455, False, True),   # only one square underflows
    ((1 + 2.**-18)*2.**-530, 2.**-530, True, True),  # rounded, nonzero subnormal products
])
def test_narrow_chart_preserves_representable_values(width_u, width_v, reverse_u, reverse_v):
    # In knot coordinates this patch is c * (u**2, u*v, v**2).
    c = 2.**500
    knots = (0., 0., 0., 1., 1., 1.)
    net = [[(c*(i == 2), c*i*j/4, c*(j == 2)) for j in range(3)] for i in range(3)]
    chart_u = (width_u, 0.) if reverse_u else (0., width_u)
    chart_v = (width_v, 0.) if reverse_v else (0., width_v)
    surface = NurbsSurface(2, 2, knots, knots, net, u_range=chart_u, v_range=chart_v)
    uv = np.array([[float(not reverse_u), float(not reverse_v)], [.5, .25], [0., 0.], [1., 1.]])
    exact = [_exact(surface, point) for point in uv]
    for samples in (uv[:1], uv):
        result = (surface.evaluate_many(samples), *surface.derivatives_many(samples),
                  *surface.second_derivatives_many(samples))
        for (a, b), values in zip(_ORDERS, result, strict=True):
            expected = np.array([[float(row[a, b, axis]) for axis in range(3)] for row in exact[:len(samples)]])
            # A conventional absolute tolerance would accept zero for every component.
            np.testing.assert_allclose(values, expected, rtol=16*float_info.epsilon, atol=0)


def test_narrow_chart_near_upper_knot_preserves_small_left_weight():
    # The two distances to the upper knots are representable even when
    # subtracting the rounded right-hand blend coefficient from one gives zero.
    c, h = 2.**500, 2.**-550
    knots = (-1., -1., 0., 0.)
    net = [[(c*(i == 0), c*(j == 0), c*(i == j == 0)) for j in range(2)] for i in range(2)]
    surface = NurbsSurface(1, 1, knots, knots, net, u_range=(-h, 0.), v_range=(-h, 0.))
    uv = np.array([[0., 0.], [.5, .5]])
    expected = [[c*h, c*h, c*h*h], [c*h/2, c*h/2, c*h*h/4]]
    np.testing.assert_array_equal(surface.evaluate_many(uv), expected)
    np.testing.assert_array_equal(surface.evaluate(0., 0.), expected[0])


def test_small_tensor_product_in_first_derivative_on_full_chart():
    # x = c*u**2*v. Both basis factors of S_u are normal but their product
    # vanishes if it is formed before either factor meets the large control.
    c, u, v = 2.**500, 2.**-400, 2.**-700
    net = [[(c*(i == 2 and j == 1), 0., 0.) for j in range(2)] for i in range(3)]
    surface = NurbsSurface(2, 1, (0., 0., 0., 1., 1., 1.), (0., 0., 1., 1.), net)
    uv = np.array([[u, v], [.5, .5]])
    for samples in (uv[:1], uv):
        du, dv = surface.derivatives_many(samples)
        assert du[0, 0] == 2*c*u*v
        assert dv[0, 0] == c*u*u
        assert surface.evaluate_many(samples)[0, 0] == c*u*u*v
