"""``face_normal`` just before the upper end of ``u`` or ``v`` (owner decision 270).

The forward step ends at 1, so just before 1 it shrank to rounding noise. From 1 - 1e-8 on, the exact derivatives are
taken, or the full backward step where a face has none (NURBS). Everything else is as before.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import GeometryModel
from anygeometry.errors import GeometryError
from anygeometry.model import OrientedEdge
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, cylinder_to_nurbs
from anygeometry.operations import punch_hole
from anygeometry.surfaces import Cone, Cylinder, Plane, RuledSurface

STEP = 1.0e-6
BAND = 1.0 - 1.0e-8
INSIDE = (1.0 - 1.2e-16, 1.0 - 1.0e-15, 1.0 - 1.0e-13, 1.0 - 1.0e-11, 1.0 - 1.0e-9, 1.0 - 5.0e-9, np.nextafter(BAND, 2.0))


def forward_normal(model, face, u, v):
    """The formula used outside the band, and before the change everywhere."""

    point = model.face_point(face, u, v)
    du = model.face_point(face, min(1.0, u + STEP), v) - point
    dv = model.face_point(face, u, min(1.0, v + STEP)) - point
    if np.linalg.norm(du) <= 0.0:
        du = point - model.face_point(face, max(0.0, u - STEP), v)
    if np.linalg.norm(dv) <= 0.0:
        dv = point - model.face_point(face, u, max(0.0, v - STEP))
    normal = np.cross(du, dv)
    length = float(np.linalg.norm(normal))
    return normal / length if length > 0.0 else None


def degrees(a, b):
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), float(a @ b)))


FRAME = np.linalg.qr(np.array([[2.0, 1.0, 0.3], [-0.4, 1.5, 1.0], [0.2, -0.7, 1.8]]))[0]
E1, E2 = FRAME[0], FRAME[1]
AXIS = np.cross(E1, E2)
ORIGIN = np.array([13.7, -8.2, 21.4])


def turned(radius, angle, height):
    return ORIGIN + radius * (math.cos(angle) * E1 + math.sin(angle) * E2) + height * AXIS


def round_face(kind):
    """A quarter-like patch of a cylinder or cone, on its own surface or (``coons``) on its four edges only."""

    low, high = (2.0, 1.2) if "cone" in kind else (2.0, 2.0)
    start, sweep, height = 0.3, 1.4, 3.0
    model = GeometryModel()

    def corner(radius, t, z):
        return model.add_point(*turned(radius, start + t * sweep, z))

    a, b, c, d = corner(low, 0, 0), corner(low, 1, 0), corner(high, 1, height), corner(high, 0, height)
    edges = [model.add_arc(a, corner(low, 0.5, 0), b), model.add_line(b, c),
             model.add_arc(d, corner(high, 0.5, height), c), model.add_line(d, a)]
    surface = {"cylinder": lambda: Cylinder(ORIGIN, AXIS, E1, low, height, start, sweep),
               "cone": lambda: Cone(ORIGIN, AXIS, E1, low, high, height, start, sweep),
               "coons": lambda: None, "coons cone": lambda: None}[kind]()
    return model, model.add_face(edges, corners=(0, 1, 2, 3), surface=surface)


def nurbs_face(kind):
    """The same cylinder patch as a NURBS surface, whole or trimmed to a triangle of its chart."""

    surface = cylinder_to_nurbs(Cylinder(ORIGIN, AXIS, E1, 2.0, 3.0, 0.3, 1.4))
    chart = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] if kind == "nurbs" else [(0.1, 0.1), (1.0, 0.3), (0.4, 1.0)]
    model = GeometryModel()
    curves = [CurveOnSurface(surface, NurbsCurve(1, (0.0, 0.0, 1.0, 1.0), (a, b))) for a, b in zip(chart, chart[1:] + chart[:1])]
    points = [model.add_point(*map(float, curve.exact_point(0))) for curve in curves]
    edges = [model.add_curve(points[i], points[(i + 1) % len(points)], curve) for i, curve in enumerate(curves)]
    return model, model.add_face(edges, surface=surface)


def flat_face(kind):
    model = GeometryModel()
    corners = [ORIGIN + x * E1 + y * E2 for x, y in ((0, 0), (2, 0), (2.5, 3), (0.5, 3))]
    points = [model.add_point(*p) for p in corners]
    edges = [model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]
    surface = {"plane": lambda: Plane(corners[0], corners[1] - corners[0], corners[3] - corners[0]),
               "ruled": lambda: RuledSurface(np.array(corners[:2]), np.array([corners[3], corners[2]])),
               "patch": lambda: None, "patch with hole": lambda: None}[kind]()
    face = model.add_face(edges, corners=(0, 1, 2, 3), surface=surface)
    if kind == "patch with hole":
        face = punch_hole(model, face, ORIGIN + 1.3 * E1 + 1.5 * E2, 0.4)[0]
    return model, face


NURBS = ("nurbs", "trimmed nurbs")
ROUND = ("cylinder", "cone", "coons", *NURBS)
FLAT = ("plane", "ruled", "patch", "patch with hole")


def made(kind):
    return nurbs_face(kind) if kind in NURBS else round_face(kind) if kind in ROUND else flat_face(kind)


@pytest.mark.parametrize("kind", ROUND + FLAT)
def test_normal_just_before_the_upper_end_is_the_true_normal(kind):
    model, face = made(kind)

    def true_normal(u, v):
        if kind in FLAT:
            return AXIS
        offset = np.asarray(model.face_point(face, u, v)) - ORIGIN
        radial = offset - (offset @ AXIS) * AXIS
        radial /= np.linalg.norm(radial)
        return (3.0 * radial + 0.8 * AXIS) / math.hypot(3.0, 0.8) if kind == "cone" else radial

    side = 1.0 if model.face_normal(face, 0.5, 0.5) @ true_normal(0.5, 0.5) > 0.0 else -1.0
    worst = 0.0
    for near in INSIDE:
        for t in (0.0, 0.13, 0.5, 0.77, 1.0):
            for uv in ((near, t), (t, near), (near, near)):
                worst = max(worst, degrees(side * model.face_normal(face, *uv), true_normal(*uv)))
    # On a NURBS surface the backward step leaves its ordinary chord error, about 5e-5 degrees on this radius.
    assert worst < (2.0e-4 if kind in NURBS else 2.0e-8)


def test_points_on_the_edges_of_random_panels_get_the_true_normal():
    """Edge points projected onto the panel come back a rounding error below 1."""

    random = np.random.default_rng(7)
    below, worst = 0, 0.0
    for _ in range(12):
        radius, sweep, length = random.uniform(1, 6), random.uniform(0.4, 1.5), random.uniform(1, 6)
        turn = np.linalg.qr(random.normal(size=(3, 3)))[0]
        centre = np.round(random.uniform(-20, 20, 3), 1)
        model = GeometryModel()

        def corner(angle, z):
            return model.add_point(*(centre + turn @ np.array([radius * math.cos(angle), radius * math.sin(angle), z])))

        a, b, c, d = corner(0, 0), corner(sweep, 0), corner(sweep, length), corner(0, length)
        edges = [model.add_arc(a, corner(sweep / 2, 0), b), model.add_line(b, c),
                 model.add_arc(c, corner(sweep / 2, length), d), model.add_line(d, a)]
        face = model.add_face(edges)
        side = None
        for edge in edges:
            for t in np.linspace(0, 1, 11):
                point = np.asarray(model.evaluate_edge_many(edge, [float(t)])).reshape(3)
                _, uv, _ = model.project_to_face(face, point)
                below += any(BAND < value < 1.0 for value in uv)
                offset = turn.T @ (np.asarray(model.face_point(face, *uv)) - centre)
                true = turn @ np.array([offset[0], offset[1], 0.0]) / math.hypot(offset[0], offset[1])
                if side is None:
                    side = 1.0 if model.face_normal(face, 0.5, 0.5) @ (turn @ [math.cos(sweep / 2), math.sin(sweep / 2), 0]) > 0 else -1.0
                worst = max(worst, degrees(side * model.face_normal(face, *uv), true))
    assert below > 50
    # Points with u or v exactly 1 keep the ordinary chord error of the full backward step.
    assert worst < 2.0e-4


def fillet_plate(shift=0, mirrored=False, radius=0.3, offset=0.0):
    """A flat plate with a straight edge running tangentially into a concave arc at a parameter corner.

    ``shift`` puts that point at each of the four parameter corners; ``mirrored`` turns the loop the other way.
    """

    model = GeometryModel()
    angle = math.radians(40)

    def point(x, y):
        return model.add_point((-x if mirrored else x) + offset, y + offset, 0.0)

    def on_arc(a):
        return point(radius * math.sin(a), radius * (1 - math.cos(a)))

    corner, left, low, right = point(0, 0), point(-1, 0), point(-1, -1), on_arc(angle)
    edges = [model.add_line(low, right), model.add_arc(right, on_arc(angle / 2), corner), model.add_line(corner, left),
             model.add_line(left, low)]
    loop = [OrientedEdge(edge, True) for edge in edges[shift:] + edges[:shift]]
    face = model.add_face_from_loop(loop, (0, 1, 2, 3))
    at = next((u, v) for u in (0.0, 1.0) for v in (0.0, 1.0)
              if np.allclose(model.face_point(face, u, v), (offset, offset, 0.0)))
    return model, face, at


@pytest.mark.parametrize("offset", (0.0, 10.0))
@pytest.mark.parametrize("radius", (0.1, 0.3))
@pytest.mark.parametrize("mirrored", (False, True))
def test_normal_is_not_turned_over_at_a_fillet_corner(mirrored, radius, offset):
    """The two parameter directions are parallel there, so a full step's chord error can exceed the area element.
    A full backward step in the band turns the normal over at many of these points."""

    seen = set()
    random = np.random.default_rng(11)
    for shift in range(4):
        model, face, (cu, cv) = fillet_plate(shift, mirrored, radius, offset)
        seen.add((cu, cv))
        for index in range(120):
            near, along = 10.0 ** random.uniform(-13, -8), 10.0 ** random.uniform(-13, -5)
            if (cu, cv) == (0.0, 0.0):
                continue  # not at an upper end
            if cu == 0.0 or (cv == 1.0 and index % 2):
                near, along = along, near
            uv = near if cu == 0.0 else 1.0 - near, along if cv == 0.0 else 1.0 - along
            assert np.array_equal(model.face_normal(face, *uv), [0.0, 0.0, -1.0 if mirrored else 1.0]), uv
    assert len(seen) == 4


def test_joint_of_a_folded_face_keeps_the_normal_of_the_forward_side():
    model = GeometryModel()
    a, b, c, d, e, f = (model.add_point(*p) for p in ((0, 0, 0), (1, 0, 0), (2, 0, 0.5), (2, 3, 0.5), (1, 3, 0), (0, 3, 0)))
    loop = [model.add_line(p, q) for p, q in ((a, b), (b, c), (c, d), (d, e), (e, f), (f, a))]
    across_v = model.add_face(loop, corners=(0, 2, 3, 5))
    joint = 1.0 / (1.0 + math.hypot(1.0, 0.5))
    after = np.array([-0.5, 0.0, 1.0]) / math.hypot(1.0, 0.5)
    for u in (np.nextafter(joint, 0.0), joint, np.nextafter(joint, 1.0)):
        for v in (0.5, 1.0 - 1e-7, *INSIDE, 1.0):
            assert np.allclose(model.face_normal(across_v, u, v), after, atol=1e-9), (u, v)


def test_backward_step_where_the_exact_normal_is_degenerate_or_missing(monkeypatch):
    model, face = flat_face("patch")
    uv = (0.4, 1.0 - 1e-12)

    def refuse(self, *_arguments):
        raise GeometryError("degenerate normal")

    monkeypatch.setattr(GeometryModel, "face_derivatives_many", refuse)
    assert degrees(model.face_normal(face, *uv), AXIS) < 1e-5


def test_exact_derivative_that_is_only_rounding_is_not_used():
    """Next to a corner where a side stops with zero speed, the derivative along it is lost in the coordinates."""

    model = GeometryModel()
    origin = np.array([13.7, -8.2, 21.4])
    a, b, c, d = (model.add_point(*(origin + p)) for p in ((0, 0, 0), (3, 0, 0.4), (3, 2, 0), (0, 2, 0)))
    controls = tuple(tuple(map(float, origin + p)) for p in ((0, 0, 0), (1, 0.2, 0.3), (3, 0, 0.4), (3, 0, 0.4)))
    stopping = model.add_curve(a, b, NurbsCurve(3, (0.0,) * 4 + (1.0,) * 4, controls))
    face = model.add_face([stopping, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)], corners=(0, 1, 2, 3))
    # At the end the side's direction is its last control leg, and the other side goes from (3, 0, 0.4) to (3, 2, 0).
    expected = np.cross((2.0, -0.2, 0.1), (0.0, 2.0, -0.4))
    expected /= np.linalg.norm(expected)
    # The full backward step sees a chord of about 6e-12 along this side, so its own rounding is about 0.03 degrees.
    for u in (1.0, *(1.0 - k * 2.0 ** -53 for k in range(1, 100))):
        assert degrees(model.face_normal(face, u, 0.0), expected) < 0.2, u


def test_small_exact_derivative_above_the_rounding_is_used():
    """1e-10 from such a corner in both directions the two parts of the derivative are of one size. A full backward
    step sees only the first."""

    model = GeometryModel()
    origin = np.array([13.7, -8.2, 21.4])
    a, b, c, d = (model.add_point(*(origin + p)) for p in ((0, 0, 0), (3, 0, 0.4), (3, 2, 0), (0, 2, 0)))
    controls = tuple(tuple(map(float, origin + p)) for p in ((0, 0, 0), (1, 1.5, 0.3), (3, 0, 0.4), (3, 0, 0.4)))
    stopping = model.add_curve(a, b, NurbsCurve(3, (0.0,) * 4 + (1.0,) * 4, controls))
    face = model.add_face([stopping, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)], corners=(0, 1, 2, 3))
    # The side's derivative 1e-10 before its end is 6e-10 times the last leg; the opposite side adds 1e-10 times (3, 0, 0).
    expected = np.cross(6.0 * np.array([2.0, -1.5, 0.1]) + np.array([3.0, 0.0, 0.0]), (0.0, 2.0, -0.4))
    expected /= np.linalg.norm(expected)
    assert degrees(model.face_normal(face, 1.0 - 1e-10, 1e-10), expected) < 0.01


def test_tip_of_a_cone_is_refused_not_nan():
    model, face = flat_face("plane")
    old = model.faces[face]
    with model.transaction():
        model._put_entity("face", replace(old, surface=Cone(ORIGIN, AXIS, E1, 2.0, 0.0, 3.0, 0.3, 1.4)))
        with pytest.raises(GeometryError, match="degenerate normal"):
            model.face_normal(face, 1.0 - 1e-9, 1.0)
        model._put_entity("face", old)


def test_outside_the_unit_square_the_exact_route_is_not_taken():
    """Beyond its ends a side stays at its end point, so the exact derivative is not the shape there."""

    model, face = round_face("coons cone")
    uv = (1.0 - 1e-9, 1.5)
    point = model.face_point(face, *uv)
    du = point - model.face_point(face, uv[0] - STEP, uv[1])
    dv = model.face_point(face, uv[0], 1.0) - point
    expected = np.cross(du, dv)
    assert np.array_equal(model.face_normal(face, *uv), expected / float(np.linalg.norm(expected)))


@pytest.mark.parametrize("name", ("face_point", "_topology_face_point"))
def test_a_models_own_evaluator_is_not_bypassed(name):
    Bent = type("Bent", (GeometryModel,), {name: lambda self, face_id, u, v: np.array([u, v, 0.5 * v])})
    model = Bent()
    points = [model.add_point(*p) for p in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))]
    face = model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)])
    expected = np.array([0.0, -0.5, 1.0]) / math.hypot(1.0, 0.5)
    for v in (0.5, *INSIDE, 1.0):
        assert np.allclose(model.face_normal(face, 0.4, v), expected, atol=1e-7), v


def test_a_surface_type_with_its_own_evaluation_is_not_bypassed():
    class Bent(Plane):
        def evaluate(self, u, v):
            return np.array([u, v, 0.5 * v])

    model, face = flat_face("plane")
    old = model.faces[face]
    with model.transaction():
        model._put_entity("face", replace(old, surface=Bent(old.surface.origin, old.surface.u_vector, old.surface.v_vector)))
        for v in INSIDE:
            assert np.allclose(model.face_normal(face, 0.4, v), np.array([0.0, -0.5, 1.0]) / math.hypot(1.0, 0.5), atol=1e-7), v
        model._put_entity("face", old)


@pytest.mark.parametrize("kind", ROUND + FLAT + ("fillet",))
def test_normals_outside_the_band_are_unchanged_bit_for_bit(kind):
    model, face = fillet_plate(1)[:2] if kind == "fillet" else made(kind)
    random = np.random.default_rng(1)
    values = [0.0, 1.0, 0.5, BAND, np.nextafter(BAND, 0.0), 1 - 2e-8, 1 - 1e-7, 1 - 1e-6, 1 - 2e-6,
              *(1 - 10.0 ** random.uniform(-8, -6, 6)), *random.uniform(0, 1, 6)]
    for u in values:
        for v in values:
            before = forward_normal(model, face, u, v)
            if before is None:
                with pytest.raises(GeometryError, match="degenerate normal"):
                    model.face_normal(face, u, v)
            else:
                assert model.face_normal(face, u, v).tobytes() == before.tobytes(), (u, v)
