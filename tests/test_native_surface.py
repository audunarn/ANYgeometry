"""The ``bspline_surface_evaluate`` kernel: the Python reference and the compiled kernel agree with analytic values and with
each other within the development bound, refuse malformed input before writing, and ``NurbsSurface.evaluate_many``,
``derivatives_many`` and ``second_derivatives_many`` reach the kernel for batches of at least two samples.

The compiled kernel is compared only where ``anygeometry._core`` provides it.

Development bound for the component ``(a, b)`` (``a`` derivatives in u, ``b`` in v) at the mapped binary64 parameters:
``1000 * eps * C * R**(1 + a + b) * (p * |u1 - u0| / h_u)**a * (q * |v1 - v0| / h_v)**b`` with ``C`` the largest absolute control,
``R`` the weight ratio and ``h`` the shortest positive knot span of each direction.
"""
import math

import numpy as np
import pytest

from anygeometry import backend, nurbs, reference
from anygeometry.errors import GeometryError
from anygeometry.nurbs import NurbsSurface

CORE = backend._CORE
_COMPILED = getattr(CORE, "bspline_surface_evaluate", None)
KERNELS = [pytest.param(reference.bspline_surface_evaluate, id="reference"),
           pytest.param(_COMPILED, id="compiled",
                        marks=pytest.mark.skipif(_COMPILED is None, reason="no compiled bspline_surface_evaluate"))]
needs_core = pytest.mark.skipif(_COMPILED is None, reason="no compiled bspline_surface_evaluate")
EPS = np.finfo(float).eps
COMPONENTS = {0: ((0, 0),), 1: ((1, 0), (0, 1)), 2: ((2, 0), (1, 1), (0, 2))}


def raw(surface, t, order=0):
    """Raw kernel arguments (without ``out``) for chart points ``t`` of a ``NurbsSurface``."""
    t = np.asarray(t, dtype=float).reshape(-1, 2)
    u, v = nurbs._map(t[:, 0], *surface.u_range), nurbs._map(t[:, 1], *surface.v_range)
    weights = np.empty(0) if surface.weights is None else nurbs._scaled_weights(np.asarray(surface.weights))
    return (surface.degree_u, surface.degree_v, np.array(surface.knots_u), np.array(surface.knots_v),
            np.array(surface.controls), weights, np.column_stack((u, v)), np.array([*surface.u_range, *surface.v_range]), order)


def run(kernel, args, fill=7.0):
    out = np.full((len(args[6]), args[8] + 1, 3), fill)
    kernel(*args, out)
    return out


def bound(surface, a, b):
    controls = np.abs(np.asarray(surface.controls))
    weights = np.ones(1) if surface.weights is None else np.asarray(surface.weights)
    ratio = weights.max() / weights.min()
    h_u = min(d for d in np.diff(surface.knots_u) if d > 0)
    h_v = min(d for d in np.diff(surface.knots_v) if d > 0)
    du, dv = abs(surface.u_range[1] - surface.u_range[0]), abs(surface.v_range[1] - surface.v_range[0])
    return (1000 * EPS * controls.max() * ratio ** (1 + a + b) * (surface.degree_u * du / h_u) ** a
            * (surface.degree_v * dv / h_v) ** b)


def check_within_bound(surface, order, got, expected):
    for index, (a, b) in enumerate(COMPONENTS[order]):
        assert np.max(np.abs(got[:, index, :] - expected[:, index, :])) <= bound(surface, a, b), (order, a, b)


def bilinear():
    controls = (((0.0, 0.0, 0.0), (0.0, 1.0, 1.0)), ((1.0, 0.0, 1.0), (1.0, 1.0, 0.0)))
    return NurbsSurface(1, 1, (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), controls)


def rich(reverse=True):
    """Degrees (3, 2), a double and a single interior knot in u, rational, the chart reversed in u."""
    rng = np.random.default_rng(11)
    controls = rng.uniform(-3.0, 3.0, size=(7, 4, 3)).tolist()
    weights = rng.uniform(0.5, 2.0, size=(7, 4)).tolist()
    return NurbsSurface(3, 2, (0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.75, 1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0),
                        tuple(tuple(map(tuple, row)) for row in controls), tuple(map(tuple, weights)),
                        (0.75, 0.25) if reverse else None, (0.0, 1.0))


CHART = np.array([(0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.5, 0.5), (0.3, 0.9), (0.9, 0.2), (0.25, 0.75)])


def bilinear_expected(uv):
    u, v = uv[:, 0], uv[:, 1]
    p00, p01, p10, p11 = (np.array(c) for c in ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)))
    point = ((1 - u)[:, None] * ((1 - v)[:, None] * p00 + v[:, None] * p01)
             + u[:, None] * ((1 - v)[:, None] * p10 + v[:, None] * p11))
    s_u = (1 - v)[:, None] * (p10 - p00) + v[:, None] * (p11 - p01)
    s_v = (1 - u)[:, None] * (p01 - p00) + u[:, None] * (p11 - p10)
    return point, s_u, s_v, np.broadcast_to(p00 - p01 - p10 + p11, point.shape)


@pytest.mark.parametrize("kernel", KERNELS)
def test_bilinear_patch_matches_analytic_values_for_all_orders(kernel):
    surface, uv = bilinear(), CHART
    point, s_u, s_v, s_uv = bilinear_expected(uv)
    zero = np.zeros_like(point)
    for order, expected in ((0, (point,)), (1, (s_u, s_v)), (2, (zero, s_uv, zero))):
        got = run(kernel, raw(surface, uv, order))
        assert got.shape == (len(uv), order + 1, 3)
        for index, values in enumerate(expected):
            assert np.max(np.abs(got[:, index, :] - values)) <= 8 * EPS


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("order", [0, 1, 2])
def test_rich_surface_agrees_with_the_reference_within_the_bound(kernel, order):
    for reverse in (True, False):
        surface = rich(reverse)
        args = raw(surface, CHART, order)
        check_within_bound(surface, order, run(kernel, args), run(reference.bspline_surface_evaluate, args))


def double_knot_surface(u_range):
    """Degree 2 in u with a double knot at 0.5 (a kink: slope 4 on the left, 0 on the right), degree 1 in v."""
    x, z = (0.0, 0.25, 0.5, 0.75, 1.0), (0.0, 0.0, 1.0, 1.0, 1.0)
    controls = tuple(((x[i], 0.0, z[i]), (x[i], 1.0, z[i])) for i in range(5))
    return NurbsSurface(2, 1, (0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), controls, None, u_range, None)


@pytest.mark.parametrize("kernel", KERNELS)
def test_chart_end_on_a_double_knot_uses_the_inward_span_even_when_reversed(kernel):
    # (u_range, chart t, expected (x, z) slope in the chart, expected z second derivative)
    cases = (((0.0, 0.5), 1.0, (0.5, 2.0), 2.0),     # upper end on the knot: left span, slope 4 * 0.5
             ((0.5, 1.0), 0.0, (0.5, 0.0), 0.0),     # lower end on the knot: right span, slope 0
             ((0.5, 0.0), 0.0, (-0.5, -2.0), 2.0),   # reversed: the larger end is the chart's t = 0
             ((1.0, 0.5), 1.0, (-0.5, 0.0), 0.0))
    for u_range, t, (slope_x, slope_z), second_z in cases:
        surface = double_knot_surface(u_range)
        uv = np.array([(t, 0.25), (t, 0.75)])
        first = run(kernel, raw(surface, uv, 1))
        second = run(kernel, raw(surface, uv, 2))
        point = run(kernel, raw(surface, uv, 0))
        assert np.allclose(point[:, 0, 0], 0.5, atol=1e-15) and np.allclose(point[:, 0, 2], 1.0, atol=1e-15)
        assert np.allclose(first[:, 0, :], [[slope_x, 0.0, slope_z]] * 2, atol=1e-14)
        assert np.allclose(first[:, 1, :], [[0.0, 1.0, 0.0]] * 2, atol=1e-14)
        assert np.allclose(second[:, 0, :], [[0.0, 0.0, second_z]] * 2, atol=1e-13)
        assert np.allclose(second[:, 1:, :], 0.0, atol=1e-13)


def test_order_zero_takes_the_right_hand_span_at_a_chart_end():
    # At u = 0.5 both spans give the same point (C0), so the value does not depend on the rule; the slope does.
    surface = double_knot_surface((0.0, 0.5))
    args = raw(surface, np.array([(1.0, 0.5), (0.0, 0.5)]))
    got = run(reference.bspline_surface_evaluate, args)
    assert np.allclose(got[:, 0, :], [[0.5, 0.5, 1.0], [0.0, 0.5, 0.0]], atol=1e-15)


def circle_surface():
    half = 0.5 ** 0.5
    controls = tuple(((x, y, 0.0), (x, y, 1.0)) for x, y in ((1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    weights = ((1.0, 1.0), (half, half), (1.0, 1.0))
    return NurbsSurface(2, 1, (0.0, 0.0, 0.0, 1.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), controls, weights)


def test_rational_quarter_cylinder_through_the_public_batch_path():
    surface = circle_surface()
    t = np.linspace(0.0, 1.0, 9)
    uv = np.column_stack((t, t[::-1]))
    points = surface.evaluate_many(uv)
    assert np.max(np.abs(np.hypot(points[:, 0], points[:, 1]) - 1.0)) <= 8 * EPS
    assert np.max(np.abs(points[:, 2] - uv[:, 1])) <= 8 * EPS
    s_u, s_v = surface.derivatives_many(uv)
    assert np.max(np.abs(np.sum(points[:, :2] * s_u[:, :2], axis=1))) <= 1e-14        # tangent is normal to the radius
    assert np.max(np.abs(s_v - [0.0, 0.0, 1.0])) <= 1e-14
    assert np.max(np.abs(s_u[:, 2])) <= 1e-14
    s_uu, s_uv, s_vv = surface.second_derivatives_many(uv)
    assert np.max(np.abs(s_uv)) <= 1e-13 and np.max(np.abs(s_vv)) <= 1e-13 and np.max(np.abs(s_uu[:, 2])) <= 1e-13
    # |S_uu| of a circle of radius 1 traversed at speed |S_u|: the normal component is |S_u|**2.
    speed = np.hypot(s_u[:, 0], s_u[:, 1])
    assert np.max(np.abs(-np.sum(points[:, :2] * s_uu[:, :2], axis=1) - speed ** 2)) <= 1e-12


def test_public_methods_agree_between_a_batch_and_single_samples():
    surface = rich()
    batch = surface.evaluate_many(CHART)
    first = surface.derivatives_many(CHART)
    second = surface.second_derivatives_many(CHART)
    for index, row in enumerate(CHART):
        one = row[None, :]
        assert np.max(np.abs(surface.evaluate_many(one)[0] - batch[index])) <= bound(surface, 0, 0)
        assert np.max(np.abs(surface.evaluate(*row) - batch[index])) <= bound(surface, 0, 0)
        for (a, b), got, expected in zip(COMPONENTS[1], surface.derivatives_many(one), first):
            assert np.max(np.abs(got[0] - expected[index])) <= bound(surface, a, b)
        for (a, b), got, expected in zip(COMPONENTS[2], surface.second_derivatives_many(one), second):
            assert np.max(np.abs(got[0] - expected[index])) <= bound(surface, a, b)
    assert batch.flags.c_contiguous and all(item.flags.c_contiguous for item in (*first, *second))
    assert surface.evaluate_many(CHART.reshape(2, 4, 2)).shape == (2, 4, 3)
    assert surface.evaluate_many(np.empty((0, 2))).shape == (0, 3)
    assert surface.derivatives_many(np.empty((0, 2)))[0].shape == (0, 3)


def test_public_methods_reach_the_kernel_only_for_batches(monkeypatch):
    calls = []
    original = backend._native_bspline_surface_evaluate

    def spy(*arguments):
        calls.append(arguments[-1].shape)
        original(*arguments)

    monkeypatch.setattr(backend, "_native_bspline_surface_evaluate", spy)
    surface = bilinear()
    surface.evaluate_many(CHART[:1])
    surface.derivatives_many(CHART[:1])
    surface.second_derivatives_many(CHART[:1])
    surface.evaluate_many(np.empty((0, 2)))
    assert calls == []
    surface.evaluate_many(CHART[:2])
    surface.derivatives_many(CHART)
    surface.second_derivatives_many(CHART[:3])
    expected = [(2, 1, 3), (len(CHART), 2, 3), (3, 3, 3)] if CORE is not None else []
    assert calls == expected


@needs_core
def test_a_rebound_kernel_is_refused_at_dispatch(monkeypatch):
    monkeypatch.setattr(backend, "_SURFACE_KERNEL", reference.bspline_surface_evaluate)
    with pytest.raises(RuntimeError, match="binding changed"):
        bilinear().evaluate_many(CHART)
    bilinear().evaluate_many(CHART[:1])         # a single sample never uses the kernel


def test_an_extension_without_the_kernel_is_refused_not_replaced():
    with pytest.raises(ImportError, match="bspline_surface_evaluate"):
        backend._stale_bspline_surface_evaluate()
    if CORE is None:
        assert backend.bspline_surface_evaluate is reference.bspline_surface_evaluate


def test_a_constant_net_has_exactly_zero_derivatives():
    point = (1.5, -2.0, 3.0)
    controls = tuple(tuple(point for _ in range(4)) for _ in range(5))
    weights = tuple(tuple(1.0 + 0.125 * (i + 2 * j) for j in range(4)) for i in range(5))
    surface = NurbsSurface(2, 3, (0.0, 0.0, 0.0, 0.4, 0.8, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
                           controls, weights, (0.9, 0.1))
    for uv in (CHART, CHART[:1]):
        for item in (*surface.derivatives_many(uv), *surface.second_derivatives_many(uv)):
            assert not np.any(item)


def test_translation_and_weight_scaling_do_not_change_derivatives():
    rng = np.random.default_rng(5)
    controls = np.round(rng.uniform(-4.0, 4.0, size=(5, 4, 3)) * 8.0) / 8.0
    controls[controls == 0.0] = 0.125
    weights = rng.uniform(1.0, 3.0, size=(5, 4))
    knots_u, knots_v = (0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)

    def make(shift, factor):
        return NurbsSurface(2, 3, knots_u, knots_v,
                            tuple(tuple(map(tuple, row)) for row in (controls + shift).tolist()),
                            tuple(map(tuple, (weights * factor).tolist())), (0.8, 0.2))

    base = make(0.0, 1.0)
    for other in (make(1024.0, 1.0), make(0.0, 8.0), make(1024.0, 0.25)):
        for uv in (CHART, CHART[:1]):
            for first, second in zip((*base.derivatives_many(uv), *base.second_derivatives_many(uv)),
                                     (*other.derivatives_many(uv), *other.second_derivatives_many(uv))):
                assert np.array_equal(first, second)


def test_public_validation_still_raises_geometry_error():
    surface = bilinear()
    for bad in (np.array([[0.5, np.nan], [0.1, 0.2]]), np.array([[0.5, 1.5], [0.1, 0.2]]), np.zeros((3, 3))):
        with pytest.raises(GeometryError):
            surface.evaluate_many(bad)
        with pytest.raises(GeometryError):
            surface.derivatives_many(bad)
        with pytest.raises(GeometryError):
            surface.second_derivatives_many(bad)
    with pytest.raises(GeometryError):
        NurbsSurface(1, 1, (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), bilinear().controls, ((1.0, 0.0), (1.0, 1.0)))


def test_a_refused_non_finite_result_is_a_geometry_error(monkeypatch):
    def refuse(*_arguments):
        raise ValueError("bspline_surface_evaluate: result is not representable in float64")

    monkeypatch.setattr(backend, "bspline_surface", refuse)
    surface = bilinear()
    for call, what in ((surface.evaluate_many, "evaluation"), (surface.derivatives_many, "derivative"),
                       (surface.second_derivatives_many, "second derivative")):
        with pytest.raises(GeometryError, match=f"NURBS surface {what} is not representable"):
            call(CHART)


def test_the_surface_does_not_change_its_inputs():
    surface, uv = rich(), CHART.copy()
    before = (uv.tobytes(), repr(surface), surface.support_key())
    surface.evaluate_many(uv)
    surface.derivatives_many(uv)
    surface.second_derivatives_many(uv)
    assert (uv.tobytes(), repr(surface), surface.support_key()) == before


# ------------------------------------------------------------------------------------------- raw refusals


def base_args(order=1):
    controls = np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 1.0]], [[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]])
    return [1, 1, np.array([0.0, 0.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0, 1.0]), controls, np.empty(0),
            np.array([[0.25, 0.5], [1.0, 0.0], [0.0, 1.0]]), np.array([0.0, 1.0, 0.0, 1.0]), order]


def mutated(index, value, order=1):
    args = base_args(order)
    args[index] = value
    return args


REFUSED = {
    "degree_u 0": mutated(0, 0),
    "degree_v 16": mutated(1, 16),
    "order 3": mutated(8, 3),
    "negative order": mutated(8, -1),
    "knots_u length": mutated(2, np.array([0.0, 0.0, 1.0, 1.0, 1.0])),
    "knots_u unclamped": mutated(2, np.array([0.0, 0.5, 1.0, 1.0])),
    "knots_v decreasing": mutated(3, np.array([0.0, 0.0, 1.0, 0.5])),
    "knots_v nan": mutated(3, np.array([0.0, 0.0, np.nan, 1.0])),
    "controls dimension": mutated(4, np.zeros((2, 2, 2))),
    "controls rank": mutated(4, np.zeros((2, 6))),
    "weights shape": mutated(5, np.ones((3, 2))),
    "weights zero": mutated(5, np.array([[1.0, 0.0], [1.0, 1.0]])),
    "weights nan": mutated(5, np.array([[1.0, np.nan], [1.0, 1.0]])),
    "uv width": mutated(6, np.zeros((3, 3))),
    "uv outside": mutated(6, np.array([[0.25, 0.5], [1.5, 0.0], [0.0, 1.0]])),
    "uv nan": mutated(6, np.array([[0.25, np.nan], [1.0, 0.0], [0.0, 1.0]])),
    "ranges size": mutated(7, np.array([0.0, 1.0, 0.0])),
    "ranges outside": mutated(7, np.array([0.0, 2.0, 0.0, 1.0])),
    "ranges nan": mutated(7, np.array([0.0, np.nan, 0.0, 1.0])),
    "ranges 2x2": mutated(7, np.array([[0.0, 1.0], [0.0, 1.0]])),
    "ranges equal u": mutated(7, np.array([0.5, 0.5, 0.0, 1.0])),
    "ranges equal v": mutated(7, np.array([0.0, 1.0, 1.0, 1.0])),
    "uv outside the chart range": mutated(7, np.array([0.0, 0.5, 0.0, 1.0])),
    "uv outside a reversed chart range": mutated(7, np.array([0.5, 0.0, 1.0, 0.0])),
    "weights (2, 0)": mutated(5, np.empty((2, 0))),
    "weights (0, 2)": mutated(5, np.empty((0, 2))),
    "weights (1, 0)": mutated(5, np.empty((1, 0))),
    "degree_u float": mutated(0, 1.0),
    "degree_v float": mutated(1, 7.0),
    "order float": mutated(8, 1.0),
    "controls nan": mutated(4, np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, np.nan]], [[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]])),
    "controls inf outside every active span": [1, 1, np.array([0.0, 0.0, 0.5, 1.0, 1.0]), np.array([0.0, 0.0, 1.0, 1.0]),
                                               np.array([[[0.0] * 3] * 2, [[0.0] * 3] * 2, [[np.inf, 0.0, 0.0]] * 2]),
                                               np.empty(0), np.array([[0.1, 0.5], [0.2, 0.5]]),
                                               np.array([0.0, 0.25, 0.0, 1.0]), 1],
    "uv dtype": mutated(6,np.array([[0.25, 0.5], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)),
    "interior multiplicity": [1, 1, np.array([0.0, 0.0, 0.5, 0.5, 1.0, 1.0]), np.array([0.0, 0.0, 1.0, 1.0]),
                              np.zeros((4, 2, 3)), np.empty(0), np.array([[0.25, 0.5]] * 2), np.array([0.0, 1.0, 0.0, 1.0]), 1],
    "too few controls": [2, 1, np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0, 1.0]),
                         np.zeros((2, 2, 3)), np.empty(0), np.array([[0.25, 0.5]] * 2), np.array([0.0, 1.0, 0.0, 1.0]), 1],
}


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("name", sorted(REFUSED))
def test_malformed_input_is_refused_before_anything_is_written(kernel, name):
    args = REFUSED[name]
    out = np.full((len(args[6]) if np.ndim(args[6]) == 2 else 3, 2, 3), 7.0)
    with pytest.raises((ValueError, TypeError)):
        kernel(*args, out)
    assert np.all(out == 7.0)


@pytest.mark.parametrize("kernel", KERNELS)
def test_output_shape_mismatches_are_refused(kernel):
    for shape in ((3, 3, 3), (2, 2, 3), (3, 2, 2), (6, 3), (3, 2, 3, 1)):
        out = np.full(shape, 7.0)
        with pytest.raises(ValueError):
            kernel(*base_args(1), out)
        assert np.all(out == 7.0)


@pytest.mark.parametrize("kernel", KERNELS)
def test_output_must_be_writable_and_must_not_overlap_an_input(kernel):
    args = base_args(1)
    out = np.full((3, 2, 3), 7.0)
    with pytest.raises((ValueError, BufferError)):
        kernel(*args, memoryview(out).toreadonly())
    assert np.all(out == 7.0)
    with pytest.raises((ValueError, TypeError)):
        kernel(*args, np.full((3, 2, 3), 7, dtype=np.int64))
    for position in (2, 3, 4, 6, 7):                           # any input aliased by the output
        shared = np.full(64, 7.0)
        args = base_args(1)
        args[position] = shared[:np.asarray(args[position]).size].reshape(np.asarray(args[position]).shape)
        args[position][...] = base_args(1)[position]
        before = shared.copy()
        view = shared[:18].reshape(3, 2, 3)
        with pytest.raises(ValueError, match="overlap"):
            kernel(*args, view)
        assert np.array_equal(shared, before)
    weights = np.full(64, 1.0)                                  # weights alias, rational
    args = base_args(1)
    args[5] = weights[:4].reshape(2, 2)
    with pytest.raises(ValueError, match="overlap"):
        kernel(*args, weights[:18].reshape(3, 2, 3))
    assert np.all(weights == 1.0)


@pytest.mark.parametrize("kernel", KERNELS)
def test_a_result_that_is_not_finite_is_refused_without_writing(kernel):
    args = base_args(1)
    args[4] = np.array([[[1e308, 0.0, 0.0], [0.0, 0.0, 0.0]], [[-1e308, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    out = np.full((3, 2, 3), 7.0)
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="not representable"):
        kernel(*args, out)
    assert np.all(out == 7.0)


@pytest.mark.parametrize("kernel", KERNELS)
def test_borrowed_read_only_buffers_work_and_stay_unchanged(kernel):
    args = base_args(2)
    for value in args[2:8]:
        value.flags.writeable = False
    before = [value.tobytes() for value in args[2:8]]
    out = np.full((3, 3, 3), 7.0)
    kernel(*[memoryview(value) if isinstance(value, np.ndarray) else value for value in args], memoryview(out))
    assert [value.tobytes() for value in args[2:8]] == before
    expected = run(reference.bspline_surface_evaluate, base_args(2))
    assert np.max(np.abs(out - expected)) <= 1e-14


@pytest.mark.parametrize("kernel", KERNELS)
def test_empty_batches_are_valid(kernel):
    args = base_args(1)
    args[6] = np.empty((0, 2))
    out = np.empty((0, 2, 3))
    kernel(*args, out)
    assert out.shape == (0, 2, 3)


@pytest.mark.parametrize("kernel", KERNELS)
def test_a_derivative_of_plus_minus_2_pow_500_controls_can_reach_2_pow_501_and_stays_finite(kernel):
    big = 2.0 ** 500
    controls = np.array([[[-big, 0.0, 0.0], [big, 0.0, 0.0]]] * 2)       # constant in u, -big -> +big in v
    args = base_args(1)
    args[4] = controls
    out = run(kernel, args)
    assert np.all(np.isfinite(out))
    assert np.allclose(out[:, 1, 0], 2.0 ** 501, rtol=8 * EPS, atol=0.0)
    assert np.max(np.abs(out[:, 0, :])) <= 8 * EPS * 2.0 ** 501
    assert np.all(out[:, 1, 1:] == 0.0)


# ------------------------------------------------------------------------------------- very narrow charts, large controls

NARROW = 2.0 ** -550


def narrow_surface_args(order, reverse=False):
    """Degree (2, 2) Bernstein surface 2**500 * (u**2, u*v, v**2) on the chart [0, 2**-550] of both axes (or reversed)."""
    big = 2.0 ** 500
    controls = np.array([[[big * (i == 2), big * i * j / 4.0, big * (j == 2)] for j in range(3)] for i in range(3)])
    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    ends = (NARROW, 0.0) if reverse else (0.0, NARROW)
    ranges = np.array([*ends, *ends])
    values = (0.0, 0.25 * NARROW, 0.5 * NARROW, NARROW)
    uv = np.array([(a, b) for a in values for b in values])
    return [2, 2, knots, knots.copy(), controls, np.empty(0), uv, ranges, order], uv


def narrow_expected(uv, ranges, order):
    """Exact rational values, rounded once to binary64 (``Fraction`` converts without intermediate underflow)."""
    from fractions import Fraction
    big = Fraction(2 ** 500)
    scale_u, scale_v = Fraction(ranges[1]) - Fraction(ranges[0]), Fraction(ranges[3]) - Fraction(ranges[2])
    rows = []
    for u, v in (map(Fraction, row) for row in uv):
        if order == 0:
            parts = [(u * u, u * v, v * v)]
        elif order == 1:
            parts = [(2 * u * scale_u, v * scale_u, 0), (0, u * scale_v, 2 * v * scale_v)]
        else:
            parts = [(2 * scale_u * scale_u, 0, 0), (0, scale_u * scale_v, 0), (0, 0, 2 * scale_v * scale_v)]
        rows.append([[float(big * Fraction(x)) for x in part] for part in parts])
    return np.array(rows)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("order", [0, 1, 2])
def test_representable_results_survive_basis_and_scale_underflow(kernel, order, reverse):
    args, uv = narrow_surface_args(order, reverse)
    got = run(kernel, args)
    expected = narrow_expected(uv, args[7], order)
    for index in range(order + 1):
        row = np.abs(expected[:, index, :]).max()
        assert row > 0.0                                      # the case is meaningful: the exact values are representable
        assert np.max(np.abs(got[:, index, :] - expected[:, index, :])) <= 1024 * EPS * row, (order, index)
        nonzero = expected[:, index, :] != 0.0
        assert np.all(got[:, index, :][nonzero] != 0.0)       # none of them is flushed to zero


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("order", [0, 1, 2])
def test_narrow_chart_batch_equals_single_samples_exactly(kernel, order):
    args, uv = narrow_surface_args(order)
    batch = run(kernel, args)
    for index in range(len(uv)):
        single = list(args)
        single[6] = uv[index: index + 1].copy()
        assert run(kernel, single).tobytes() == batch[index: index + 1].tobytes()


@needs_core
@pytest.mark.parametrize("order", [0, 1, 2])
def test_narrow_chart_compiled_kernel_agrees_with_the_reference(order):
    args, _ = narrow_surface_args(order)
    got, expected = run(_COMPILED, args), run(reference.bspline_surface_evaluate, args)
    for index in range(order + 1):
        assert np.max(np.abs(got[:, index, :] - expected[:, index, :])) <= 1024 * EPS * np.abs(expected[:, index, :]).max()


def test_scaled_product_keeps_the_ordinary_expression_bitwise():
    from anygeometry.reference import surface
    for value, a, b in ((3.1, 0.3, 0.7), (-2.5e100, 1e-30, -4.0), (1.0e-5, 12.5, 12.5), (7.0, 2.0 ** -500, 2.0 ** -500)):
        assert surface._scaled2(value, a, b) == value * (a * b)
    assert surface._scaled2(2.0 ** 501, -NARROW, NARROW) == -(2.0 ** -599)       # subnormal scale product, signs kept


def test_the_wrapper_refuses_bad_degrees_and_orders_before_allocating(monkeypatch):
    def forbidden(*_arguments, **_keywords):
        raise AssertionError("output allocated before the degrees and order were checked")

    args = base_args(1)
    weights = None
    monkeypatch.setattr(backend.np, "empty", forbidden)
    for index, value, error in ((8, 10 ** 9, ValueError), (8, -1, ValueError), (8, 1.0, TypeError), (0, 7.0, TypeError),
                                (1, 16, ValueError), (0, 0, ValueError), (1, 2.0 ** 40, TypeError)):
        arguments = list(args)
        arguments[index] = value
        with pytest.raises(error):
            backend.bspline_surface(*arguments[:5], weights, *arguments[6:])


def test_the_reference_takes_integer_degrees_only():
    for index in (0, 1, 8):
        out = np.full((3, 2, 3), 7.0)
        args = base_args(1)
        args[index] = 1.0
        with pytest.raises(TypeError):
            reference.bspline_surface_evaluate(*args, out)
        assert np.all(out == 7.0)


def _stale_extension(monkeypatch):
    """The public dispatch of an installed extension that predates the surface kernel."""
    old_core = object()
    monkeypatch.setattr(backend, "_CORE", old_core)
    monkeypatch.setattr(backend, "_RUNTIME_TRUSTED_CORE", old_core)
    monkeypatch.setattr(backend, "bspline_surface_evaluate", backend._stale_bspline_surface_evaluate)
    monkeypatch.setattr(backend, "_SURFACE_KERNEL", backend._stale_bspline_surface_evaluate)


def test_a_stale_extension_is_refused_through_the_public_methods(monkeypatch):
    _stale_extension(monkeypatch)
    surface = bilinear()
    for call in (surface.evaluate_many, surface.derivatives_many, surface.second_derivatives_many):
        with pytest.raises(ImportError, match="bspline_surface_evaluate"):
            call(CHART)
    with pytest.raises(ImportError, match="bspline_surface_evaluate"):
        backend.bspline_surface(*base_args(1)[:5], None, *base_args(1)[6:])
    surface.evaluate_many(CHART[:1])             # a single sample uses the reference, not the extension


@needs_core
def test_a_rebound_export_or_module_member_is_refused_through_the_public_methods(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(backend, "bspline_surface_evaluate", reference.bspline_surface_evaluate)
        with pytest.raises(RuntimeError, match="binding changed"):
            bilinear().evaluate_many(CHART)
    with monkeypatch.context() as patch:
        patch.setattr(backend._CORE, "bspline_surface_evaluate", reference.bspline_surface_evaluate)
        with pytest.raises(RuntimeError, match="binding changed"):
            bilinear().derivatives_many(CHART)
    bilinear().evaluate_many(CHART)              # restored


@needs_core
@pytest.mark.parametrize("order", [0, 1, 2])
def test_wrapper_matches_the_reference_within_the_bound(order):
    surface = rich()
    args = raw(surface, CHART, order)
    got = backend.bspline_surface(*args[:5], args[5] if args[5].size else None, *args[6:])
    check_within_bound(surface, order, got, run(reference.bspline_surface_evaluate, args))
    assert math.isfinite(float(got.sum()))
