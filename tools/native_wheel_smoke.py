"""Smoke-test an installed ANYgeometry and its kernel backend outside the source tree.

    python tools/native_wheel_smoke.py --require-native   # the compiled core must be in use
    python tools/native_wheel_smoke.py --expect-python    # the pure-Python references must be in use

Exits non-zero when ANYgeometry is imported from a source checkout, when the
backend differs from the expectation, or when a kernel disagrees with its
reference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--require-native", action="store_true")
    group.add_argument("--expect-python", action="store_true")
    planning = parser.add_mutually_exclusive_group()
    planning.add_argument("--require-planning-native", action="store_true")
    planning.add_argument("--expect-no-planning-native", action="store_true")
    inspector = parser.add_mutually_exclusive_group()
    inspector.add_argument('--require-runtime-inspector', action='store_true')
    inspector.add_argument('--expect-no-runtime-inspector', action='store_true')
    args = parser.parse_args()

    import numpy as np

    import anygeometry
    from anygeometry import backend, reference

    location = Path(anygeometry.__file__).resolve()
    if "site-packages" not in location.parts and "dist-packages" not in location.parts:
        sys.exit(f"anygeometry imported from {location}, not from an installed distribution")
    info = anygeometry.backend_info()
    print(json.dumps({"python": sys.version.split()[0], "anygeometry": anygeometry.__version__, **info}))
    expected = "native" if args.require_native else "python"
    if info["backend"] != expected:
        sys.exit(f"backend is {info['backend']} ({info['reason']}), expected {expected}")
    if args.require_planning_native:
        from anygeometry._planning_native import identity
        print(json.dumps({"planning_resource_helper": identity()}))
    if args.expect_no_planning_native:
        import importlib.util
        if importlib.util.find_spec("anygeometry._planning_native_core") is not None:
            sys.exit("unexpected planning resource helper in helper-OFF distribution")
    if args.require_runtime_inspector:
        from anygeometry._planning_codec_registry import identity, snapshot
        value = snapshot()
        if not value.matches():
            sys.exit('passive runtime inspection changed during smoke')
        print(json.dumps({'runtime_inspector': identity()}))
    if args.expect_no_runtime_inspector:
        import importlib.util
        if importlib.util.find_spec('anygeometry._planning_runtime_inspector') is not None:
            sys.exit('unexpected runtime inspector in inspector-OFF distribution')

    rng = np.random.default_rng(7)
    frame, uv = rng.standard_normal(9), rng.uniform(-1.0, 2.0, size=(257, 2))
    expected_points, points = np.empty((257, 3)), np.empty((257, 3))
    reference.plane_evaluate(frame, uv, expected_points)
    backend.plane_evaluate(frame, uv, points)
    if not np.array_equal(points, expected_points):
        sys.exit("plane_evaluate disagrees with its reference")

    # A rational quadratic full circle: radius exact to rounding, kernel = reference.
    half = 0.5 ** 0.5
    knots = np.array([0, 0, 0, .25, .25, .5, .5, .75, .75, 1, 1, 1.])
    controls = np.array([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0.]])
    weights = np.array([1, half, 1, half, 1, half, 1, half, 1.])
    t = np.linspace(0.0, 1.0, 1001)
    values = backend.bspline_curve(2, knots, controls, weights, t, 2)
    if np.max(np.abs(np.linalg.norm(values[:, 0], axis=1) - 1.0)) > 4 * np.finfo(float).eps:
        sys.exit("bspline_curve circle radius error exceeds 4 eps")
    expected_values = np.empty_like(values)
    scaled = np.ldexp(weights, -np.frexp(weights.max())[1])
    reference.bspline_evaluate(2, knots, controls, scaled, t, 2, expected_values)
    if np.max(np.abs(values - expected_values)) > 1e-13:
        sys.exit("bspline_evaluate disagrees with its reference")

    # walk_classify: one outer loop (a piece crossing v = .5 left of u = .3 .. .4) and a hole of one flat piece; -1 is unknown.
    loops = np.array([0.0, 1.0, 2.0])
    pieces = np.array([[1, 0, 1, .2, .8, .3, .4], [2, 0, 1, .1, .1, .9, .95]], dtype=np.float64)
    queries = np.array([(.2, .5), (.5, .5), (.35, .5), (.2, 1.5), (np.nan, .5)])
    expected_classes, classes = np.full(5, 7.0), np.full(5, 7.0)
    reference.walk_classify(loops, pieces, queries, expected_classes)
    backend.walk_classify(loops, pieces, queries, classes)
    if expected_classes.tolist() != [1.0, 0.0, -1.0, -1.0, -1.0] or classes.tobytes() != expected_classes.tobytes():
        sys.exit("walk_classify disagrees with its reference")
    refused = np.full(5, 7.0)
    try:
        backend.walk_classify(np.array([0.0, 3.0]), pieces, queries, refused)
    except ValueError:
        pass
    else:
        sys.exit("walk_classify accepted offsets beyond its pieces")
    if refused.tolist() != [7.0] * 5:
        sys.exit("walk_classify wrote before refusing")

    # cover_count: a rectangle of rows (u low, u high, v low, v high, v at start, v at end), two chart copies, boxes and points.
    square = [[.2, .2, .1, .9, .1, .9], [.2, .6, .9, .9, .9, .9], [.6, .6, .1, .9, .9, .1], [.2, .6, .1, .1, .1, .1]]
    rows = np.array([square, [[left + .1, right + .1, *rest] for left, right, *rest in square]], dtype=np.float64)
    boxes = np.array([(.4, .5, .3, .4), (.21, .29, .3, .4), (.1, .15, .3, .4), (.25, .35, .3, .4), (.4, .3, .3, .4),
                      (np.nan, .4, .3, .4)])
    expected_counts, counts = np.full(6, 7.0), np.full(6, 7.0)
    reference.cover_count(rows, boxes, expected_counts)
    backend.cover_count(rows, boxes, counts)
    if expected_counts.tolist() != [2.0, 1.0, 0.0, -1.0, -1.0, -1.0] or counts.tobytes() != expected_counts.tobytes():
        sys.exit("cover_count disagrees with its reference")
    points = np.array([(.25, .35), (.45, .35), (.2, .3)])
    expected_counts, counts = np.full(3, 7.0), np.full(3, 7.0)
    reference.cover_count(rows, points, expected_counts)
    backend.cover_count(rows, points, counts)
    if expected_counts.tolist() != [1.0, 2.0, -1.0] or counts.tobytes() != expected_counts.tobytes():
        sys.exit("cover_count disagrees with its reference on points")
    refused, bent = np.full(6, 7.0), rows.copy()
    bent[0, 0, 0] = np.nan
    try:
        backend.cover_count(bent, boxes, refused)
    except ValueError:
        pass
    else:
        sys.exit("cover_count accepted a row that is not an ordered number")
    if refused.tolist() != [7.0] * 6:
        sys.exit("cover_count wrote before refusing")

    # bspline_surface_evaluate: a rational quarter cylinder (degrees 2 and 1), every order, selected backend = reference.
    surface_knots_u, surface_knots_v = np.array([0, 0, 0, 1, 1, 1.]), np.array([0, 0, 1, 1.])
    surface_controls = np.array([[[x, y, z] for z in (0.0, 1.0)] for x, y in ((1.0, 0.0), (1.0, 1.0), (0.0, 1.0))])
    surface_weights = np.array([[1.0, 1.0], [half, half], [1.0, 1.0]])
    scaled_surface_weights = np.ldexp(surface_weights, -np.frexp(surface_weights.max())[1])
    chart = np.column_stack((np.linspace(0.0, 1.0, 9), np.linspace(1.0, 0.0, 9)))
    surface_ranges = np.array([0.0, 1.0, 0.0, 1.0])
    for order in (0, 1, 2):
        expected_surface = np.empty((9, order + 1, 3))
        reference.bspline_surface_evaluate(2, 1, surface_knots_u, surface_knots_v, surface_controls, scaled_surface_weights,
                                           chart, surface_ranges, order, expected_surface)
        surface_values = backend.bspline_surface(2, 1, surface_knots_u, surface_knots_v, surface_controls,
                                                 scaled_surface_weights, chart, surface_ranges, order)
        if not np.allclose(surface_values, expected_surface, rtol=0, atol=1e-13):
            sys.exit(f"bspline_surface_evaluate disagrees with its reference at order {order}")
        if order == 0 and np.max(np.abs(np.hypot(surface_values[:, 0, 0], surface_values[:, 0, 1]) - 1.0)) > 8 * np.finfo(float).eps:
            sys.exit("bspline_surface_evaluate quarter cylinder radius error exceeds 8 eps")
    untouched = np.full((9, 2, 3), 7.0)
    try:
        backend.bspline_surface_evaluate(2, 1, surface_knots_u, surface_knots_v, surface_controls, scaled_surface_weights,
                                         chart + 2.0, surface_ranges, 1, untouched)
    except ValueError:
        pass
    else:
        sys.exit("bspline_surface_evaluate accepted parameters outside the knot domain")
    if untouched.tolist() != np.full((9, 2, 3), 7.0).tolist():
        sys.exit("bspline_surface_evaluate wrote before refusing")
    from anygeometry.nurbs import NurbsSurface
    curved = NurbsSurface(2, 1, tuple(surface_knots_u), tuple(surface_knots_v),
                          tuple(tuple(map(tuple, row)) for row in surface_controls.tolist()),
                          tuple(map(tuple, surface_weights.tolist())))
    if not np.allclose(np.hypot(*curved.evaluate_many(chart)[:, :2].T), 1.0, rtol=0, atol=8 * np.finfo(float).eps):
        sys.exit("NurbsSurface.evaluate_many quarter cylinder radius error exceeds 8 eps")

    model = anygeometry.GeometryModel()
    model.add_plate(model.add_points(((0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0))))
    model.validate_topology()
    print("ok")


if __name__ == "__main__":
    main()
