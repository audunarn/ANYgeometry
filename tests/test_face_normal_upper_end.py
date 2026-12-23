"""``face_normal`` just before the upper end of ``u`` or ``v`` (owner decision 269).

The forward step ends at 1, so just before 1 it shrank to rounding noise. From 1 - 1e-8 on, the full backward step of
the end itself is taken. The band must not be wider: see the fillet corner below.
"""

import math

import numpy as np
import pytest

from anygeometry import GeometryModel
from anygeometry.errors import GeometryError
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

    low, high = (2.0, 1.2) if kind == "cone" else (2.0, 2.0)
    start, sweep, height = 0.3, 1.4, 3.0
    model = GeometryModel()

    def corner(radius, t, z):
        return model.add_point(*turned(radius, start + t * sweep, z))

    a, b, c, d = corner(low, 0, 0), corner(low, 1, 0), corner(high, 1, height), corner(high, 0, height)
    edges = [model.add_arc(a, corner(low, 0.5, 0), b), model.add_line(b, c),
             model.add_arc(d, corner(high, 0.5, height), c), model.add_line(d, a)]
    surface = {"cylinder": lambda: Cylinder(ORIGIN, AXIS, E1, low, height, start, sweep),
               "cone": lambda: Cone(ORIGIN, AXIS, E1, low, high, height, start, sweep),
               "coons": lambda: None}[kind]()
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
    # The step's ordinary chord error on these radii is about 5e-5 degrees.
    assert worst < 2.0e-4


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
    assert worst < 2.0e-4


def fillet_plate():
    """A flat plate whose corner (1, 1) is a straight edge running tangentially into a concave arc of 0.3 m."""

    model = GeometryModel()
    radius, angle = 0.3, math.radians(40)

    def on_arc(a):
        return model.add_point(radius * math.sin(a), radius * (1 - math.cos(a)), 0.0)

    corner, left, low, right = (model.add_point(0, 0, 0), model.add_point(-1, 0, 0), model.add_point(-1, -1, 0),
                                on_arc(angle))
    face = model.add_face([model.add_line(low, right), model.add_arc(right, on_arc(angle / 2), corner),
                           model.add_line(corner, left), model.add_line(left, low)])
    assert np.allclose(model.face_point(face, 1.0, 1.0), 0.0)
    return model, face


def test_band_is_not_wide_enough_to_turn_the_normal_at_a_fillet_corner():
    """The two parameter directions are parallel at this corner, so a full step's chord error there can exceed the
    area element and turn the normal over. With the band from 1 - 1e-6 on, some of these points fail."""

    model, face = fillet_plate()
    for u, v in ((1 - 1e-7, 1.0), (1.0, 1 - 1e-7), (1.0, 1 - 3e-7), (1.0, 1 - 9e-7), (1 - 5e-8, 1 - 5e-8),
                 (1 - 7e-8, 1 - 7e-8), (1 - 9e-7, 1 - 9e-7)):
        assert np.array_equal(model.face_normal(face, u, v), [0.0, 0.0, 1.0]), (u, v)


@pytest.mark.parametrize("kind", ROUND + FLAT + ("fillet",))
def test_normals_outside_the_band_are_unchanged_bit_for_bit(kind):
    model, face = fillet_plate() if kind == "fillet" else made(kind)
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
