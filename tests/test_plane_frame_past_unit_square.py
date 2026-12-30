"""A flat face that goes on past the unit square of its stored ``Plane`` answers over its whole material.

A ``Plane`` is ``origin + u*u_vector + v*v_vector`` without an end. ``add_plate`` stores the parallelogram of three
corners, ANYfileIO unit axes (SAT) or the first corners of the outline (GeniE), so the frame need not reach round the face.
"""
import math

import numpy as np
import pytest

from anygeometry import GeometryModel
from anygeometry.closest_normals import closest_point_normals
from anygeometry.errors import GeometryError
from anygeometry.operations import closest_point, punch_hole, split_face_between
from anygeometry.surfaces import Cylinder, Plane

RECTANGLE = ((0., 0.), (4., 0.), (4., 3.), (0., 3.))
FRAMES = {
    "unit axes": ((0., 0.), (1., 0.), (0., 1.)),
    "unit axes far off": ((100., 50.), (0., 1.), (-1., 0.)),
    "first corners, a diagonal": ((0., 0.), (4., 0.), (4., 3.)),
    "half of the face": ((0., 0.), (2., 0.), (0., 3.)),
}
TURN = np.linalg.qr(np.array(((1., 2., 2.), (0., 1., -1.), (3., 1., 0.))))[0]


def place(point, turn=np.eye(3), shift=(0., 0., 0.)):
    return turn @ np.array((*point, 0.) if len(point) == 2 else point, float) + np.array(shift)


def face_of(outline, frame=None, turn=np.eye(3), shift=(0., 0., 0.)):
    model = GeometryModel()
    points = [model.add_point(*place(p, turn, shift)) for p in outline]
    if frame is None:
        return model, model.add_plate(points)
    origin, u, v = frame
    lines = [model.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])]
    return model, model.add_face(lines, surface=Plane(place(origin, turn, shift), place(u, turn), place(v, turn)))


def check(model, face, point, foot, distance):
    """All the ways to ask for the nearest point give it, with coordinates that name it."""
    for made, uv, away in (model.project_to_face(face, point),
                           tuple(part[0] for part in model.project_to_face_many(face, [point]))):
        assert np.allclose(made, foot, rtol=0., atol=1e-9)
        assert away == pytest.approx(distance, abs=1e-9)
        assert np.allclose(model.face_point(face, *uv), foot, rtol=0., atol=1e-9)
    assert closest_point(model, point, [model.faces[face].ref])[2] == pytest.approx(distance, abs=1e-9)
    normals, known = closest_point_normals(model, face, np.array([point]))
    if known[0]:
        assert np.array_equal(normals[0], model.face_normal(face, *model.project_to_face(face, point)[1]))


@pytest.mark.parametrize("name", FRAMES)
@pytest.mark.parametrize("turn, shift", ((np.eye(3), (0., 0., 0.)), (TURN, (12., -7., 3.))))
def test_nearest_point_in_the_whole_rectangle(name, turn, shift):
    model, face = face_of(RECTANGLE, FRAMES[name], turn, shift)
    for x, y, z in ((2., 1.5, 0.), (.5, .5, 0.), (3.9, 2.9, .5), (.1, 2.5, -1.), (3.5, .2, 0.)):
        check(model, face, place((x, y, z), turn, shift), place((x, y), turn, shift), abs(z))
    for point, foot in (((6., 1.5, 0.), (4., 1.5)), ((-1., -1., 0.), (0., 0.)), ((2., 5., 1.), (2., 3.))):
        check(model, face, place(point, turn, shift), place(foot, turn, shift), math.dist(point, (*foot, 0.)))


@pytest.mark.parametrize("outline, inside, outside", (
    (((0., 0.), (2., 0.), (4., 3.), (0., 3.)), (3., 2.5), (3.5, .5)),
    (((0., 0.), (1., 0.), (4., 4.), (0., 1.)), (2.5, 2.6), (.5, 3.)),
))
def test_plate_whose_corners_are_no_parallelogram(outline, inside, outside):
    model, face = face_of(outline)
    check(model, face, place(inside), place(inside), 0.)
    uv = model.face_support_local_uv(face, place(inside))
    assert max(uv) > 1. and model.face_contains_uv(face, uv)
    assert not model.face_contains_uv(face, model.face_support_local_uv(face, place(outside)))
    assert model.project_to_face(face, place(outside))[2] > .1


@pytest.mark.parametrize("name", FRAMES)
def test_trim_loops_are_the_outline(name):
    model, face = face_of(RECTANGLE, FRAMES[name])
    loop, = model.face_trim_loops_uv(face)
    assert np.allclose(model.evaluate_face_many(face, loop)[:, :2], RECTANGLE, rtol=0., atol=1e-12)


@pytest.mark.parametrize("name", FRAMES)
def test_hole_is_punched_and_follows_its_piece(name):
    model, face = face_of(RECTANGLE, FRAMES[name])
    punch_hole(model, face, (1., 2., 0.), .3)
    assert model.project_to_face(face, (1., 2.01, 0.))[2] == pytest.approx(.29)
    assert model.project_to_face(face, (3., 1., 0.))[2] == 0.
    corners = [model.oriented_start_vertex(use) for use in model.faces[face].loop]
    _edge, pieces = split_face_between(model, face, corners[0], corners[2])
    holes = {bool(model.faces[piece].holes): piece for piece in pieces}
    assert model.project_to_face(holes[True], (.5, 2.5, 0.))[2] == pytest.approx(0., abs=1e-12)
    assert model.project_to_face(holes[False], (3., 1., 0.))[2] == pytest.approx(0., abs=1e-12)


def test_hole_past_the_outline_is_still_refused():
    model, face = face_of(RECTANGLE, FRAMES["unit axes"])
    with pytest.raises(GeometryError, match="does not lie on the face"):
        punch_hole(model, face, (5., 2., 0.), .3)
    with pytest.raises(GeometryError, match="does not fit"):
        punch_hole(model, face, (3.9, 2., 0.), .3)


def test_local_coordinates_stay_in_the_unit_square():
    """``face_local_uv`` is bounded (owner, 2026-12-05): the refusal of clipped stations rests on it."""
    model, face = face_of(RECTANGLE, FRAMES["unit axes"])
    assert model.face_local_uv(face, (2., 1.5, 0.)) == (1., 1.)
    assert model.face_local_uv_many(face, [(2., 1.5, 0.)]).tolist() == [[1., 1.]]


def test_rounding_past_the_square_is_no_reach():
    """A frame that reaches round the face up to rounding gives the coordinates of its sides as before."""
    for shift in ((0., 0., 0.), (1e3, -2e3, 5e2), (1e6, 1e6, 1e6)):
        model, face = face_of(RECTANGLE, None, TURN, shift)
        loop, = model.face_trim_loops_uv(face)
        assert loop.min() >= 0. and loop.max() <= 1.


def test_nearest_points_of_random_outlines():
    """Against the triangles of the same convex outline."""
    rng = np.random.default_rng(20261230)

    def nearest(point, corners):
        best = math.inf
        inside = True
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            along = np.clip((point[:2] - a) @ (b - a) / ((b - a) @ (b - a)), 0., 1.)
            best = min(best, math.hypot(*(a + along * (b - a) - point[:2]), point[2]))
            inside &= (b - a)[0] * (point[:2] - a)[1] - (b - a)[1] * (point[:2] - a)[0] >= 0.
        return abs(point[2]) if inside else best
    for _ in range(60):
        angles = np.sort(rng.uniform(0., 2. * math.pi, rng.integers(3, 8)))
        if np.diff(np.append(angles, angles[0] + 2. * math.pi)).min() < .1:
            continue
        corners = np.column_stack((3. * np.cos(angles), 2. * np.sin(angles)))
        first, second = rng.normal(size=2), rng.normal(size=2)
        if abs(first[0] * second[1] - first[1] * second[0]) < .1:
            continue
        shift = rng.normal(size=3) * 10.
        model, face = face_of(corners, (rng.normal(size=2) * 3., first, second), TURN, shift)
        points = rng.uniform((-4., -3., -1.), (4., 3., 1.), (8, 3))
        _made, _uv, away = model.project_to_face_many(face, [place(p, TURN, shift) for p in points])
        assert np.allclose(away, [nearest(p, corners) for p in points], rtol=0., atol=1e-9)


@pytest.mark.parametrize("surface", ["Plane", "Cylinder"])
def test_normal_keeps_its_side_past_the_unit_square(surface):
    """``project_to_face`` can return such coordinates; the step of the difference must not turn back there."""
    if surface == "Plane":
        model, face = face_of(RECTANGLE, FRAMES["unit axes"])
        places = [(u, v) for u in (-2., -1e-9, .5, 1., 1. + 1e-9, 3.) for v in (-1., .5, 2.)]
    else:
        model = GeometryModel()
        lines = [model.add_point(math.cos(a), math.sin(a), z) for a, z in ((0., 0.), (1., 0.), (1., 1.), (0., 1.))]
        wall = Cylinder(np.zeros(3), np.array((0., 0., 1.)), np.array((1., 0., 0.)), 1., 1., 0., 1.)
        edges = [model.add_arc(lines[0], model.add_point(math.cos(.5), math.sin(.5), 0.), lines[1]),
                 model.add_line(lines[1], lines[2]),
                 model.add_arc(lines[2], model.add_point(math.cos(.5), math.sin(.5), 1.), lines[3]),
                 model.add_line(lines[3], lines[0])]
        face = model.add_face(edges, surface=wall)
        places = [(u, v) for u in (-.5, .5, 1.5) for v in (-1., .5, 2.)]
    for u, v in places:
        along, across = (rows[0] for rows in model.face_derivatives_many(face, [(u, v)]))
        exact = np.cross(along, across)
        np.testing.assert_allclose(model.face_normal(face, u, v), exact / np.linalg.norm(exact), rtol=0., atol=1e-3)


@pytest.mark.parametrize("size", [1., 1e4, 1e8])
def test_the_edge_of_a_large_frame_is_where_the_edge_is(size):
    """Code review, round 3: next to an edge the distance in the model decides, not a band in the units of the chart."""
    model = GeometryModel()
    corners = model.add_points([(0., 0., 0.), (2 * size, 0., 0.), (2 * size, size, 0.), (0., size, 0.)])
    face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])],
                          surface=Plane((0., 0., 0.), (size, 0., 0.), (0., size, 0.)))
    gap = .005 * min(size, 1.)
    for x, distance in ((2 * size + gap, gap), (2 * size - gap, 0.), (2 * size, 0.), (-gap, gap), (gap, 0.)):
        place = (x, .5 * size, 0.)
        exact = abs(x - min(max(x, 0.), 2 * size))
        assert distance == pytest.approx(exact, abs=1e-7)
        for made in (model.project_to_face(face, place)[2], model.project_to_face_many(face, [place])[2][0]):
            assert made == pytest.approx(exact, abs=1e-12 + 4e-16 * size)
        assert model.face_contains_uv(face, (x / size, .5)) == (exact == 0.)


def test_normals_of_a_face_past_the_square_are_left_to_the_single_calls():
    """Code review, round 4: the band of the chart admitted a foot that the single call moves to the edge."""
    model, frame = GeometryModel(), Plane((0., 0., 0.), (2., 3., 4.), (3., 1., 2.))
    corners = [model.add_point(*map(float, frame.evaluate(*uv))) for uv in ((0., 0.), (2., 0.), (0., .75))]
    face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])], surface=frame)
    _normals, known = closest_point_normals(model, face, [frame.evaluate(.4, .6 + 2e-11), frame.evaluate(.4, .3)])
    assert not known.any()


def test_a_long_axis_does_not_hide_what_the_other_one_shows():
    """Code review, round 5: the rounding of 1e10 along one axis was allowed along the other."""
    answers = []
    for reach in (1., 2.):
        model = GeometryModel()
        corners = model.add_points([(0., 0., 0.), (1.000001, 0., 0.), (1.000001, 1e10, 0.), (0., 1e10, 0.)])
        face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])],
                              surface=Plane((0., 0., 0.), (reach, 0., 0.), (0., 1e10, 0.)))
        place = (1.0000005, 5e9, 0.)
        _foot, uv, distance = model.project_to_face(face, place)
        assert model.face_contains_uv(face, (1.0000005 / reach, .5))
        assert np.linalg.norm(model.face_point(face, *uv) - place) <= 2e-6
        answers.append((distance, model.project_to_face_many(face, [place])[2][0], closest_point(model, place, [model.faces[face].ref])[2]))
    assert np.max(np.abs(answers)) <= 2e-6
    outside = model.project_to_face(face, (1.000002, 5e9, 0.))[2]
    assert outside == pytest.approx(1e-6, abs=1e-12)


def test_an_overhang_that_the_coordinates_resolve_is_kept_far_from_the_origin():
    """Code review, round 6: eight steps of the coordinates at 1e10, of which none is lost in the difference."""
    origin, step = 1e10, float(np.spacing(1e10))
    model = GeometryModel()
    corners = model.add_points([(origin, 0., 0.), (origin + 1. + 8 * step, 0., 0.), (origin + 1. + 8 * step, 1., 0.), (origin, 1., 0.)])
    face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])],
                          surface=Plane((origin, 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    place = (origin + 1. + 4 * step, .5, 0.)
    assert model.face_contains_uv(face, (1. + 4 * step, .5))
    assert model.project_to_face(face, place)[2] == model.project_to_face_many(face, [place])[2][0] == 0.
    assert closest_point(model, place, [model.faces[face].ref])[2] == 0.


@pytest.mark.parametrize("size", [1., 1e6])
def test_one_axis_says_nothing_about_an_overhang_along_the_other(size):
    """Code review, round 9: 3.2e-9 m past the second axis, at the end of the first one."""
    half = math.sqrt(.5)
    answers = []
    for reach in (1., 2.):
        plane = Plane((0., 0., 0.), (size, size, 0.), (-half * reach, half * reach, 0.))
        model = GeometryModel()
        corners = [model.add_point(*map(float, plane.evaluate(u, v / reach))) for u, v in ((0., 0.), (1., 0.), (1., 1. + 3.2e-9), (0., 1.))]
        face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])], surface=plane)
        answers.append(model.face_contains_uv(face, (.85, (1. + 2e-9) / reach)))
    assert answers == [True, True]


MEMBERS = {
    "through": ((2., 1.5, -1.), (2., 1.5, 1.)), "oblique": ((1.7, 1.2, -1.), (3.1, 2.4, 1.)), "ends on it": ((3., 2., 0.), (3., 2., 1.)),
    "within the unit square": ((.25, .5, -1.), (.25, .5, 1.)), "in the plate": ((1.5, 1.5, 0.), (3.5, 1.5, 0.)),
    "past the edge of it": ((.5, 1.5, 0.), (5., 1.5, 0.)), "at a corner": ((4., 3., -1.), (4., 3., 1.)),
}


@pytest.mark.parametrize("target", ("face", "sheet"))
@pytest.mark.parametrize("line", MEMBERS)
@pytest.mark.parametrize("frame", FRAMES)
def test_member_contacts_have_the_coordinates_of_their_points(frame, line, target):
    """Code review, round 10: they were those of the nearest point of the unit square."""
    from anygeometry.intersections import query_intersection
    origin, across, up = FRAMES[frame]
    model = GeometryModel()
    corners = model.add_points([place(point, TURN) for point in RECTANGLE])
    face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])],
                          surface=Plane(place(origin, TURN), TURN @ np.array((*across, 0.)), TURN @ np.array((*up, 0.))))
    sheet = model.add_sheet((face,))
    edge = model.add_line(*(model.add_point(*(TURN @ np.array(point))) for point in MEMBERS[line]))
    member = model.add_member((edge,))
    other = model.handle(target, face if target == "face" else sheet)
    made = query_intersection(model, model.handle("member", member), other)
    alone = query_intersection(model, model.handle("edge", edge), model.handle("face", face))
    assert made.kind is alone.kind and len(made.components) == len(alone.components) == 1
    (found,), (expected,) = made.components, alone.components
    assert np.allclose(found.second_parameter_path, expected.second_parameter_path, rtol=0., atol=1e-12)
    for uv, witness in zip(found.second_parameter_path, found.witnesses, strict=True):
        assert np.allclose(model.faces[face].surface.evaluate(*uv), witness, rtol=0., atol=1e-12)


def test_the_station_of_a_member_past_the_unit_square_is_refused_by_its_own_error():
    """A record holds 0..1: the coordinates past it must not reach it as a plain range error, nor clipped without a word."""
    from anygeometry import AttachmentStationMismatch, ConnectionIntent, apply_imprint, plan_imprint
    for start, end, stored in (((2., 1.5, -1.), (2., 1.5, 1.), (1., 1.)), ((.5, .5, 0.), (3., .5, 0.), (1., .5))):
        model = GeometryModel()
        corners = model.add_points([(*point, 0.) for point in RECTANGLE])
        face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])],
                              surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
        member = model.add_member((model.add_line(model.add_point(*start), model.add_point(*end)),))
        plan = plan_imprint(model, model.handle("member", member), model.handle("face", face), policy=ConnectionIntent.CONTACT_ONLY)
        with pytest.raises(AttachmentStationMismatch) as caught:
            apply_imprint(model, plan, policy=ConnectionIntent.CONTACT_ONLY)
        assert caught.value.stored_point == pytest.approx((*stored, 0.)) and not model.attachments


def round_plate(rim, frame):
    """A plate of two straight edges through (.35, .5) and a curve that passes x = 1 between its sampled points."""
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.model import OrientedEdge
    start, sweep = -math.pi / 2 + math.pi / 32, math.pi
    curve = EllipticArc((.501, .5, 0.), (.5, 0., 0.), (0., .5, 0.), start, sweep)
    model = GeometryModel()
    first, last = (model.add_point(*point) for point in (((.3, .0145085, 0.), (.49, .9145085, 0.)) if rim == "spline"
                                                         else curve.evaluate(np.array((0., 1.))).tolist()))
    corner = model.add_point(.35, .5, 0.)
    if rim == "arc":
        edge = model.add_arc(first, model.add_point(*map(float, curve.evaluate(np.array((.3,)))[0])), last)
    elif rim == "spline":
        edge = model.add_spline(first, [model.add_point(1.599507, .4645085, 0.)], last)
    else:
        edge = model.add_curve(first, last, curve)
    face = model.add_face_from_loop([OrientedEdge(edge, True), OrientedEdge(model.add_line(last, corner), True),
                                     OrientedEdge(model.add_line(corner, first), True)],
                                    surface=Plane((0., 0., 0.), (frame, 0., 0.), (0., frame, 0.)))
    return model, face


@pytest.mark.parametrize("frame", (1., 2.))
@pytest.mark.parametrize("rim", ("arc", "ellipse", "spline"))
@pytest.mark.parametrize("line", (((1.0005, .5, -1.), (1.0005, .5, 1.)), ((.9, .5, 0.), (1.01, .5, 0.))))
def test_member_coordinates_do_not_rest_on_the_sampled_outline(line, rim, frame):
    """Code review, round 11: the rim reaches x = 1.001, and no sampled point of it lies past 1."""
    from anygeometry.intersections import query_intersection
    model, face = round_plate(rim, frame)
    assert frame * max(loop[:, 0].max() for loop in model.face_trim_loops_uv(face)) < 1.
    member = model.add_member((model.add_line(*(model.add_point(*point) for point in line)),))
    found = query_intersection(model, model.handle("member", member), model.handle("face", face))
    component, = found.components
    assert max(witness[0] for witness in component.witnesses) == pytest.approx(1.0005 if line[0][2] else 1.001, abs=1e-8 if rim != "spline" else 1e-6)
    for uv, witness in zip(component.second_parameter_path, component.witnesses, strict=True):
        assert np.allclose(model.faces[face].surface.evaluate(*uv), witness, rtol=0., atol=1e-8)


@pytest.mark.parametrize("sheet", (False, True), ids=("face", "sheet"))
@pytest.mark.parametrize("along", (False, True), ids=("point", "interval"))
@pytest.mark.parametrize("origin, second, witness", (
    ((1e6, 1e6, 0.), (1., .0009999999297974596, 0.), (1000001.0000000007, 1000000.001, 0.)),
    ((0., 0., 0.), (0., 1., 0.), (1.000000000875, 1.000000000875, 0.)),
), ids=("small angle", "two sides"))
def test_member_coordinates_name_the_contact_in_space(origin, second, witness, along, sheet):
    """Code review, round 12: each coordinate lies within the tolerance of its side, and the pair names a point farther off."""
    from anygeometry.intersections import query_intersection
    model = GeometryModel()
    corners = [model.add_point(origin[0] + x, origin[1] + y, 0.) for x, y in ((0., 0.), (4., 0.), (4., 3.), (0., 3.))]
    surface = Plane(origin, (1., 0., 0.), second)
    face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])], surface=surface)
    end = (witness[0] + .25, witness[1] + .25, 0.) if along else (*witness[:2], 1.)
    start = witness if along else (*witness[:2], -1.)
    member = model.add_member((model.add_line(model.add_point(*start), model.add_point(*end)),))
    target = model.handle("sheet", model.add_sheet((face,))) if sheet else model.handle("face", face)
    component, = query_intersection(model, model.handle("member", member), target).components
    assert min(np.linalg.norm(np.subtract(point, witness)) for point in component.witnesses) <= 1e-9
    for uv, point in zip(component.second_parameter_path, component.witnesses, strict=True):
        assert np.linalg.norm(surface.evaluate(*uv) - point) <= 1e-9


@pytest.mark.parametrize("turn", (1e-3, .4, math.pi / 2, math.pi - 1e-3))
def test_a_plate_that_fits_its_axes_keeps_its_answers_also_with_axes_at_a_small_angle(turn):
    """By rounding alone the coordinates of its sides lie well past 0..1; in space they do not."""
    from anygeometry.model import _goes_past_square
    seen = 0
    for seed in range(40):
        random = np.random.default_rng(seed)
        frame = np.linalg.qr(random.normal(size=(3, 3)))[0]
        origin = frame @ np.array((*random.uniform(-1e6, 1e6, 2), 0.))
        first, second = 30. * frame[:, 0], 2. * (math.cos(turn) * frame[:, 0] + math.sin(turn) * frame[:, 1])
        surface = Plane(origin, first, second)
        corners = [origin, origin + first, origin + first + .5 * second, origin + first + second, origin + second]
        model = GeometryModel()
        points = [model.add_point(*map(float, corner)) for corner in corners]
        face = model.add_face([model.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])], surface=surface)
        loop, = model.face_trim_loops_uv(face)
        assert np.array_equal(loop, [model.face_local_uv(face, corner) for corner in corners])
        for corner in corners:
            seen += surface.local_uv(corner) != model.face_local_uv(face, corner)
            assert model._face_trim_local_uv(face, corner) == model.face_local_uv(face, corner)
        farther = np.array([*corners[:2], corners[2] + 1e-7 * frame[:, 1], corners[3] + 1e-7 * frame[:, 1]])
        assert not _goes_past_square(surface, np.array(corners), 1e-9) and _goes_past_square(surface, farther, 1e-9)
    assert seen > 20


def test_large_numbers_along_a_plate_do_not_hide_that_it_goes_past_its_square_across():
    """Code review, round 13: the last step at x = 9e6 is 1.9e-9; that at y = 1 is 2e-16."""
    from anygeometry.intersections import query_intersection
    model = GeometryModel()
    corners = [model.add_point(9e6 + x, y, 0.) for x, y in ((0., 0.), (1., 0.), (1., 1.0000000017), (0., 1.0000000017))]
    surface = Plane((9e6, 0., 0.), (1., 0., 0.), (0., 1., 0.))
    face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])], surface=surface)
    point = np.array((9000000.5, 1.0000000014, 0.))
    assert model.face_contains_uv(face, surface.local_uv(point))
    projected, _uv, distance = model.project_to_face(face, point)
    assert np.array_equal(projected, point) and distance == 0.
    assert closest_point(model, point, [model.faces[face].ref])[2] == 0.
    for start, end in (((*point[:2], -1.), (*point[:2], 1.)), ((*point[:2], 0.), (point[0], .5, 0.))):
        member = model.add_member((model.add_line(model.add_point(*start), model.add_point(*end)),))
        component, = query_intersection(model, model.handle("member", member), model.handle("face", face)).components
        for uv, witness in zip(component.second_parameter_path, component.witnesses, strict=True):
            assert np.linalg.norm(surface.evaluate(*uv) - witness) <= 1e-10


def fitting_round_plate(kind):
    """A plate within its square: a curve that turns back at u = .6 or .9, of an ellipse or controls that reach past u = 1."""
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.model import OrientedEdge
    surface = Plane((0., 1e6, 0.), (1., 0., 0.), (1., .001, 0.))
    model = GeometryModel()
    place = lambda u, v: tuple(map(float, surface.evaluate(u, v)))
    if kind == "ellipse":
        first, last = (model.add_point(*place(.9, v)) for v in (.25, .75))
        across, along = .3 * surface.u_vector, .25 * surface.v_vector
        curve = model.add_curve(first, last, EllipticArc(place(.9, .5), tuple(across), tuple(along), -math.pi / 2, -math.pi))
    else:
        first, last = (model.add_point(*place(.5, v)) for v in (.25, .75))
        curve = model.add_spline(first, [model.add_point(*place(1.3, .5))], last)       # reaches u = .9
    corners = [model.add_point(*place(0., v)) for v in (.75, .25)]
    loop = [OrientedEdge(curve, True), OrientedEdge(model.add_line(last, corners[0]), True),
            OrientedEdge(model.add_line(*corners), True), OrientedEdge(model.add_line(corners[1], first), True)]
    return model, model.add_face_from_loop(loop, surface=surface), surface


@pytest.mark.parametrize("kind", ("ellipse", "spline"))
def test_a_curved_plate_within_its_square_keeps_the_coordinates_within_it(kind):
    """Code review, round 13: the rest of the ellipse, or a control of the spline, reaches past the square; the rim does not."""
    from anygeometry.intersections import query_intersection
    model, face, surface = fitting_round_plate(kind)
    moved = 0
    for v in np.linspace(.27, .73, 24):
        x, y, _z = map(float, surface.evaluate(0., v))
        uv = model._face_trim_local_uv(face, (x, y, 0.))
        moved += surface.local_uv((x, y, 0.)) != uv
        assert uv == model.face_local_uv(face, (x, y, 0.)) and 0. <= uv[0] <= 1.
        member = model.add_member((model.add_line(model.add_point(x, y, -1.), model.add_point(x, y, 1.)),))
        component, = query_intersection(model, model.handle("member", member), model.handle("face", face)).components
        assert component.second_parameter_path == (model.face_local_uv(face, component.witnesses[0]),)
    assert moved


@pytest.mark.parametrize("over", (.9e-9, 5e-10))
def test_a_corner_past_two_sides_is_judged_by_its_distance_in_space(over):
    """Code review, round 14: .9e-9 past each of two sides is 1.27e-9 from the corner of the square; 5e-10 is .7e-9."""
    from anygeometry.intersections import query_intersection
    model = GeometryModel()
    end = 1. + over
    corners = [model.add_point(x, y, 0.) for x, y in ((0., 0.), (end, 0.), (end, end), (0., end))]
    surface = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])], surface=surface)
    corner = np.array((end, end, 0.))
    kept = corner[:2] if over > 7.1e-10 else np.ones(2)
    assert np.max(model.face_trim_loops_uv(face)[0]) == kept[0]
    for found, uv, distance in (model.project_to_face(face, corner), [row[0] for row in model.project_to_face_many(face, [corner])]):
        assert distance <= 1e-9 and np.linalg.norm(surface.evaluate(*uv) - corner) <= 1e-9
    assert model.face_contains_uv(face, kept)
    for start in ((end, end, -1.), (.5, .5, 0.)):
        member = model.add_member((model.add_line(model.add_point(*start), model.add_point(end, end, 1. + start[2])),)) \
            if start[2] else model.add_member((model.add_line(model.add_point(*start), corners[2]),))
        component, = query_intersection(model, model.handle("member", member), model.handle("face", face)).components
        for uv, witness in zip(component.second_parameter_path, component.witnesses, strict=True):
            assert np.linalg.norm(surface.evaluate(*uv) - witness) <= 1e-9


def test_axes_at_a_small_angle_name_the_point_exactly_or_refuse():
    """Code review, round 15: one pair names (320, 832); none names a place between the steps of coordinates of 1e8."""
    from anygeometry.intersections import query_intersection
    model = GeometryModel()
    surface = Plane((0., 0., 0.), (1., 0., 0.), (1., 2.**-17, 0.))
    corners = [model.add_point(x, y, 0.) for x, y in ((0., 0.), (1024., 0.), (1024., 1024.), (0., 1024.))]
    face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])], surface=surface)

    def through(*point):
        ends = [model.add_point(*point, z) for z in (-1., 1.)]
        member = model.add_member((model.add_line(*ends),))
        return lambda: query_intersection(model, model.handle("member", member), model.handle("face", face))
    component, = through(320., 832.)().components
    assert component.second_parameter_path == ((-109051584., 109051904.),)
    np.testing.assert_array_equal(surface.evaluate(*component.second_parameter_path[0]), component.witnesses[0])
    for target in ((320., 832., .5), (320., 2000., 0.)):
        for point, uv, _distance in (model.project_to_face(face, target), [row[0] for row in model.project_to_face_many(face, [target])]):
            assert np.linalg.norm(surface.evaluate(*uv) - point) <= 1e-9
            assert np.linalg.norm(point - (320., min(target[1], 1024.), 0.)) <= 1e-9
    refused = through(320.1234567891, 832.3)
    with pytest.raises(GeometryError, match="nearly parallel"):
        refused()
    for ask in (model.project_to_face, lambda *a: model.project_to_face_many(a[0], [a[1]])):
        with pytest.raises(GeometryError, match="nearly parallel"):
            ask(face, (320.1234567891, 832.3, 1.))
