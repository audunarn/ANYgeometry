"""``closest_point_normals`` gives the bits of ``project_to_face`` and ``face_normal`` for one position, or no answer."""

import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import Cylinder, GeometryError, GeometryModel, OrientedEdge, Plane, closest_point_normals

try:
    from tests.test_r4_loop_cover import panel, tilted_tower
except ImportError:
    from test_r4_loop_cover import panel, tilted_tower

pytestmark = pytest.mark.skipif(not hasattr(np, "vecdot"), reason="NumPy 1: every position is left to the single calls")


def plate(scale=1.0, tilt=0.4, hole=True):
    """A tilted plate with a round hole; the hole's arcs are sampled by chords in the trim."""
    a, b, c = math.cos(tilt), math.sin(tilt), 0.3
    x = np.array((a, b * math.cos(c), b * math.sin(c)))
    y = np.cross((0.2, -0.3, 0.9), x)
    y /= np.linalg.norm(y)
    origin = np.array((3.1, -7.7, 11.3)) * scale
    model = GeometryModel()

    def ring(points):
        return model.add_points([tuple(origin + scale * (u * x + v * y)) for u, v in points])
    outer = ring(((0, 0), (5, 0), (5, 3), (0, 3)))
    edges = [model.add_line(first, second) for first, second in zip(outer, outer[1:] + outer[:1])]
    holes = ()
    if hole:
        around = ring([(2 + math.cos(t), 1.5 + math.sin(t)) for t in np.arange(8) * math.pi / 4])
        holes = (tuple(OrientedEdge(model.add_arc(around[i], around[i + 1], around[(i + 2) % 8]), True)
                       for i in range(0, 8, 2)),)
    face = model.add_face(edges, surface=Plane(origin, 5 * scale * x, 3 * scale * y))
    with model.transaction():
        model._put_entity("face", replace(model.faces[face], holes=holes))
    rng = np.random.default_rng(3)
    at = rng.uniform((-0.5, -0.5, -0.2), (5.5, 3.5, 0.2), (400, 3))
    points = origin + scale * (at[:, :1] * x + at[:, 1:2] * y + at[:, 2:] * np.cross(x, y))
    return model, face, points


def tube(angle=0.0, **options):
    model, face, world = panel(**options)
    # ``start`` of the panel turns the radial direction; ``angle`` is the start angle that the chart itself stores.
    surface = replace(model.faces[face].surface, start_angle=angle)
    model._faces[face] = replace(model.faces[face], surface=surface)
    rng = np.random.default_rng(5)
    at = rng.uniform((0.1, 0.2, 0.9), (1.6, 1.8, 1.1), (400, 3))
    return model, face, np.array([world(*row) for row in at])


def single(model, face, point):
    return model.face_normal(face, *model.project_to_face(face, point)[1])


def check(model, face, points):
    """Every known normal against the single calls; the number of known ones."""
    revision = model.revision
    normals, known = closest_point_normals(model, face, points)
    assert model.revision == revision and normals.shape == points.shape and known.shape == (len(points),)
    for index in np.flatnonzero(known):
        assert normals[index].tobytes() == single(model, face, points[index]).tobytes()
    assert not normals[~known].any()
    return int(known.sum())


@pytest.mark.parametrize("scale", (1e-3, 1.0, 250.0))
@pytest.mark.parametrize("hole", (False, True))
def test_plate_normals_are_those_of_the_single_calls(scale, hole):
    model, face, points = plate(scale, hole=hole)
    found = check(model, face, points)
    assert found > (150 if hole else 200)
    _, known = closest_point_normals(model, face, points)
    loops = model.face_trim_loops_uv(face)
    for point, answered in zip(points, known):
        # Answered exactly where the single call needs no search at the boundary.
        raw = np.array(model.faces[face].surface.local_uv(point))
        inside = bool(np.all((raw >= 0) & (raw <= 1)) and model._points_in_face_trim(raw[None], loops)[0])
        assert answered == inside


@pytest.mark.parametrize("options", (
    {}, {"tilt": 0.7, "origin": (12.3, -4.5, 6.7)}, {"start": 0.9}, {"sweep": -math.tau}, {"radius": 40.0},
    {"pieces": (3, 2), "tilt": 1.1}, {"angle": 0.4}, {"angle": -2.5, "sweep": -math.tau}))
def test_trimmed_cylinder_normals_are_those_of_the_single_calls(options):
    model, face, points = tube(**options)
    assert check(model, face, points) > 100         # nothing was asked before: the function makes the boxes itself


def test_blocks_and_order_do_not_matter():
    for model, face, points in (plate(), tube(tilt=0.7)):
        whole, known = closest_point_normals(model, face, points)
        order = np.random.default_rng(1).permutation(len(points))
        mixed, also = closest_point_normals(model, face, points[order])
        assert mixed.tobytes() == whole[order].tobytes() and np.array_equal(also, known[order])
        for index in range(0, len(points), 40):
            one, sure = closest_point_normals(model, face, points[index:index + 1])
            assert one.tobytes() == whole[index:index + 1].tobytes() and sure[0] == known[index]


def test_near_the_end_of_the_chart_is_left_to_the_single_call():
    model, face, _ = plate(hole=False)
    surface = model.faces[face].surface
    near = np.array([surface.evaluate(u, 0.5) for u in (0.5, 1 - 5e-9, 1 - 5e-7)])
    _, known = closest_point_normals(model, face, near)
    assert known.tolist() == [True, False, True]
    assert check(model, face, near) == 2


def test_positions_that_are_not_finite_are_left_to_the_single_call():
    model, face, points = plate()
    whole, known = closest_point_normals(model, face, points)
    index = int(np.flatnonzero(known)[3])
    points[index, 1] = np.nan
    made, sure = closest_point_normals(model, face, points)
    known[index], whole[index] = False, 0.0
    assert np.array_equal(sure, known) and made.tobytes() == whole.tobytes()
    assert closest_point_normals(model, face, np.full((2, 3), np.inf))[1].tolist() == [False, False]
    assert closest_point_normals(model, face, np.empty((0, 3)))[1].shape == (0,)
    with pytest.raises(GeometryError):
        closest_point_normals(model, face, points[0])


def test_other_faces_and_models_are_left_to_the_single_calls(monkeypatch):
    part = GeometryModel()
    start, via, end = part.add_points(((1., 0., 0.), (math.sqrt(.5), math.sqrt(.5), 0.), (0., 1., 0.)))
    quarter, = part.extrude((part.add_arc(start, via, end),), (0., 0., 3.))
    assert type(part.faces[quarter].surface) is Cylinder
    assert not closest_point_normals(part, quarter, [(.7, .7, 1.), (.9, .1, 2.)])[1].any()

    model, face, points = plate()
    def refuse(self, face_id):
        raise GeometryError("restricted")
    model.__class__ = type("Own", (GeometryModel,), {"_require_face": refuse})
    assert not closest_point_normals(model, face, points)[1].any()
    model.__class__ = GeometryModel
    assert closest_point_normals(model, face, points)[1].any()
    monkeypatch.delattr(np, "vecdot")
    assert not closest_point_normals(model, face, points)[1].any()


def test_reported_operations_are_left_to_the_single_calls():
    model, face, points = tube(tilt=0.7)
    assert closest_point_normals(model, face, points)[1].any()
    points[0] = 1.7e308 * np.sign(model.faces[face].surface.radial_direction)       # its products overflow
    with np.errstate(all="ignore"):
        assert not closest_point_normals(model, face, points)[1].any()


@pytest.mark.parametrize("kind", ("plate", "tube"))
@pytest.mark.parametrize("over", ("ignore", "warn", "raise"))
def test_a_position_whose_distance_overflows_is_left_to_the_single_call(kind, over):
    if kind == "plate":
        model = GeometryModel()
        face = model.add_plate(model.add_points(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))))
        model.set_face_surface(face, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
        inside = np.array([(.5, .5, 1e200), (.5, .5, 1.0)])
        assert closest_point_normals(model, face, inside[1:])[1].all()
    else:
        model, face, points = tube()                # no boxes yet: the far position would be asked first
        inside = np.array([(1e200, 1e200, 1.0), (math.cos(1), math.sin(1), 1.0)])
    with np.errstate(over=over), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not closest_point_normals(model, face, inside)[1][0]


def test_input_is_read_as_by_the_single_call():
    for model, face, points in (plate(), tube()):
        whole, known = closest_point_normals(model, face, points)
        for name in (np.int64(face), np.array(face)):
            made, sure = closest_point_normals(model, name, points)
            assert made.tobytes() == whole.tobytes() and np.array_equal(sure, known)
        with pytest.raises(GeometryError):
            closest_point_normals(model, 999, points)
        assert not closest_point_normals(model, face, points + 0j)[1].any()     # the single call warns


def test_an_explicit_chart_decides_the_normal():
    model, face, points = plate(hole=False)
    surface = model.faces[face].surface
    model.set_face_parameterization(face, Plane(surface.origin, surface.v_vector, surface.u_vector))
    assert check(model, face, points) > 200
    index = int(np.flatnonzero(closest_point_normals(model, face, points)[1])[0])
    normal = closest_point_normals(model, face, points)[0][index]
    assert np.dot(normal, np.cross(surface.u_vector, surface.v_vector)) < 0


@pytest.mark.parametrize("asked", (0, 1, 50))
def test_a_cylinder_whose_first_positions_have_no_foot_inside(asked):
    model, face, points = tube()
    outside = np.array([(-1.0, 0.0, 1.0)] * 9)
    for point in np.concatenate((outside, points))[:asked]:
        model.project_to_face(face, point)
    _, known = closest_point_normals(model, face, np.concatenate((outside, points)))
    assert not known[:9].any() and known.sum() > 100
    assert not closest_point_normals(tube()[0], face, outside)[1].any()


@pytest.mark.parametrize("options, count", (
    ({}, 60), ({"tilt": 1.2, "height": 2700.0, "levels": (810.0, 1890.0), "slopes": (0.0, 0.0)}, 9)))
def test_a_fresh_cylinder_answers_as_the_single_calls_in_order(options, count):
    def fresh():
        model, face, world = panel(**options)
        low, high = options.get("levels", (0.5, 1.5))
        at = np.random.default_rng(8).uniform((0.1, 0.8 * low, 0.9), (1.6, 1.1 * high, 1.1), (count, 3))
        return model, face, np.array([world(*row) for row in at])
    model, face, points = fresh()
    normals, known = closest_point_normals(model, face, points)
    other, same, points = fresh()
    for index, point in enumerate(points):
        try:
            expected = single(other, same, point).tobytes()
        except GeometryError:
            expected = None
        assert not known[index] or normals[index].tobytes() == expected
    assert known.sum() > count // 5


def test_unusual_arrays_are_left_to_the_single_calls():
    model = GeometryModel()
    face = model.add_plate(model.add_points(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))))
    model.set_face_surface(face, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    assert not closest_point_normals(model, face, np.asmatrix([[0.5, 0.5, 1.0]]))[1].any()
    signaling = np.array([[0x7f800001, 0x3f000000, 0x3f800000], [0x3f000000, 0x3f000000, 0x3f800000]],
                         dtype=np.uint32).view(np.float32)
    with np.errstate(invalid="raise"):
        assert closest_point_normals(model, face, signaling)[1].tolist() == [False, True]
        mixed = [signaling[0], np.array([0.5, 0.5, 1.0])]
        assert closest_point_normals(model, face, mixed)[1].tolist() == [False, True]
    with np.errstate(invalid="warn"), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert closest_point_normals(model, face, mixed)[1].tolist() == [False, True]


def test_reported_underflow_leaves_all_to_the_single_calls():
    for model, face, points in (plate(), tube()):
        for setting in ("warn", "raise", "print", "call", "log"):
            with np.errstate(under=setting):
                assert not closest_point_normals(model, face, points)[1].any()


@pytest.mark.parametrize("angle", (0.0, 0.25, -0.25))
def test_on_the_axis_the_first_direction_of_the_chart_is_taken(angle):
    model, face, world = panel(first=-.7, last=.7)
    model._faces[face] = replace(model.faces[face], surface=replace(model.faces[face].surface, start_angle=angle))
    points = np.array([world(0.1, 1.0, 0.5), (0.0, 0.0, 1.0), (0.0, 0.0, 1.2)])
    normals, known = closest_point_normals(model, face, points)
    assert known.all() and check(model, face, points) == 3


def test_a_position_that_a_cold_walk_refuses_is_not_answered_before_a_later_one():
    # The refusal of test_where_the_walk_gives_up_on_a_long_tilted_cylinder_the_true_answer_is_given.
    model, face, world, height = tilted_tower()
    refused, easy = world(0.206902380227652 * math.tau, 0.31 * height), world(1.4, 0.5 * height)
    assert not closest_point_normals(model, face, np.array([refused, easy]))[1][0]
    with pytest.raises(GeometryError, match="could not be certified"):
        single(model, face, refused)
    expected = single(model, face, easy).tobytes()
    assert closest_point_normals(model, face, np.array([easy]))[0][0].tobytes() == expected


def test_a_stored_cylinder_with_a_chart_of_its_own_is_left_to_the_single_calls():
    model = GeometryModel()
    start, via, end = model.add_points(((1, 0, 0), (math.sqrt(0.5), math.sqrt(0.5), 0), (0, 1, 0)))
    face, = model.extrude((model.add_arc(start, via, end),), (0, 0, 1))
    assert type(model.faces[face].surface) is Cylinder
    model._faces[face] = replace(model.faces[face], parameterization=Plane((1, 0, 0), (-1, 1, 0), (0, 0, 1)))
    from anygeometry import r4_trim_membership
    points = np.array([[0.5, 0.5, 0.5]])
    assert not closest_point_normals(model, face, points)[1].any()
    with r4_trim_membership.experimental_trim_membership():
        assert not closest_point_normals(model, face, points)[1].any()
        with pytest.raises(GeometryError):
            model.project_to_face(face, points[0])


def test_kept_boxes_hide_no_overflow_and_no_context():
    from anygeometry.r4_angular_patch import experimental_angular_patch
    model, face, world = panel()
    near, far = np.array([world(0.9, 1.0)]), np.array([[1e200, 1e200, 1.0]])
    assert closest_point_normals(model, face, near)[1].all()
    with np.errstate(over="raise"):
        assert not closest_point_normals(model, face, far)[1].any()
        with pytest.raises(FloatingPointError):
            model.project_to_face(face, far[0])
    model, face, world = panel(tilt=0.7)
    points = np.array([world(0.9, 1.0)])
    assert closest_point_normals(model, face, points)[1].all()
    with experimental_angular_patch():
        assert not closest_point_normals(model, face, points)[1].any()
        with pytest.raises(GeometryError):
            model.project_to_face(face, points[0])


def test_the_sign_of_a_zero_is_kept():
    model = GeometryModel()
    face = model.add_plate(model.add_points(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))))
    model.set_face_surface(face, Plane((1, 1, 0), (0, -1, 0), (-1, 0, 0)))
    points = np.array([[0.5, 0.5, 1.0]])
    normals, known = closest_point_normals(model, face, points)
    assert known.all() and np.signbit(normals[normals == 0.0]).any()
    assert normals[0].tobytes() == single(model, face, points[0]).tobytes()
