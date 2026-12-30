"""A cylinder or cone face that goes on past the stored height or sweep is decided over its whole material.

The patch of a ``Cylinder`` or ``Cone`` is where its coordinates run from 0 to 1; the face is what its outline encloses,
and ``validate_topology`` accepts an outline past the patch (SAT import stores every cylinder with the height 1).
The planner, the queries and the projections stopped at the patch: a plate crossing the wall past it was missed.
"""
import math
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import GeometryModel, query_intersection
from anygeometry._covering_patch import _Outline, covering
from anygeometry.arrangement_geometry import freeze_edge
from anygeometry.batch_intersections import IntersectionBatchPolicy, apply_intersections, plan_intersections
from anygeometry.closest_normals import closest_point_normals
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.face_measures import face_area_centroid
from anygeometry.intersection_survey import survey_intersections
from anygeometry.intersections import plan_imprint
from anygeometry.nurbs import NurbsCurve
from anygeometry.operations import closest_point
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from anygeometry.serialization import from_dict, to_dict
from anygeometry.strict_audit import strict_audit
from anygeometry.structural import ConnectionIntent
from anygeometry.surfaces import Cone, Cylinder
from anygeometry.volume_cut import BoxVolume, plan_volume_cut

FIRST, LAST, TAU = -.6, 1., 2. * math.pi
CONNECT = IntersectionBatchPolicy(ConnectionIntent.CONNECT)


class Frame:
    def __init__(self, turned):
        turn = np.linalg.qr(np.array(((1., 2., 2.), (0., 1., -1.), (3., 1., 0.))))[0]
        turn[:, 2] *= np.sign(np.linalg.det(turn))
        self.turn = turn if turned else np.eye(3)
        self.shift = np.array((3.7, -11.3, 25.1)) if turned else np.zeros(3)

    def place(self, point):
        return self.turn @ np.array(point, float) + self.shift

    def along(self, vector):
        return self.turn @ np.array(vector, float)

    def surface(self, surface):
        return replace(surface, origin=self.place(surface.origin), axis=self.along(surface.axis),
                       radial_direction=self.along(surface.radial_direction))


UPRIGHT, TURNED = Frame(False), Frame(True)


def radius(cone, z):
    return 2. - .25 * z if cone else 2.


def stored(cone, bottom, top, first=FIRST, sweep=LAST - FIRST):
    axis, radial = (0., 0., 1.), (1., 0., 0.)
    if cone:
        return Cone((0., 0., bottom), axis, radial, radius(True, bottom), radius(True, top), top - bottom, first, sweep)
    return Cylinder((0., 0., bottom), axis, radial, 2., top - bottom, first, sweep)


def described_from_the_top(surface):
    """The same patch with a negative height."""
    changes = {"origin": np.array(surface.origin) + surface.height * np.array(surface.axis), "height": -surface.height}
    if type(surface) is Cone:
        changes.update(radius_start=surface.radius_end, radius_end=surface.radius_start)
    return replace(surface, **changes)


# name: cone, the patch that ends with the outline, the stored patch, the heights of the outline
WALLS = {
    "cylinder, full turn, above": (False, stored(False, 0., 3., -math.pi, TAU), stored(False, 0., 1., -math.pi, TAU), 0., 3.),
    "cylinder, above": (False, stored(False, 0., 3.), stored(False, 0., 1.), 0., 3.),
    "cylinder, above and below": (False, stored(False, -1., 3.), stored(False, 0., 1.), -1., 3.),
    "cylinder, sweep": (False, stored(False, 0., 3.), stored(False, 0., 3., FIRST, .8), 0., 3.),
    "cone, full turn, above": (True, stored(True, 0., 3., -math.pi, TAU), stored(True, 0., 1., -math.pi, TAU), 0., 3.),
    "cone, above": (True, stored(True, 0., 3.), stored(True, 0., 1.), 0., 3.),
    "cone, sweep": (True, stored(True, 0., 3.), stored(True, 0., 3., FIRST, .8), 0., 3.),
}


def add_wall(model, frame, surface, cone, bottom, top, first=FIRST, last=LAST):
    def at(angle, z):
        return radius(cone, z) * math.cos(angle), radius(cone, z) * math.sin(angle), z
    corners = [model.add_point(*frame.place(at(*c))) for c in ((first, bottom), (last, bottom), (last, top), (first, top))]

    def arc(start, end, z, angle, sweep):
        r = radius(cone, z)
        vectors = frame.place((0., 0., z)), frame.along((r, 0., 0.)), frame.along((0., r, 0.))
        return model.add_curve(start, end, EllipticArc(*(tuple(map(float, v)) for v in vectors), angle, sweep))
    return model.add_face([arc(corners[0], corners[1], bottom, first, last - first), model.add_line(corners[1], corners[2]),
                           arc(corners[2], corners[3], top, last, first - last), model.add_line(corners[3], corners[0])],
                          surface=frame.surface(surface))


def add_plate(model, frame, *points):
    return model.add_plate([model.add_point(*frame.place(p)) for p in points])


def short_wall(name, frame=UPRIGHT):
    cone, _fitted, short, bottom, top = WALLS[name]
    model = GeometryModel()
    return model, add_wall(model, frame, short, cone, bottom, top)


def on_wall(cone, angle, z, out=0.):
    r = radius(cone, z) + out
    return np.array((r * math.cos(angle), r * math.sin(angle), z))


def level(model, frame, z):
    return add_plate(model, frame, (0., -3., z), (3., -3., z), (3., 3., z), (0., 3., z))


def cut(model, *faces):
    plan = plan_intersections(model, tuple(model.handle("face", face) for face in faces), policy=CONNECT)
    before = set(model.edges)
    apply_intersections(model, plan, policy=CONNECT)
    model.validate_topology()
    return [edge for edge in model.edges if edge not in before]


def shape(model):
    return (len(model.faces), len(model.edges), len(model.vertices),
            pytest.approx(sum(model.edge_length(edge) for edge in model.edges), abs=1e-6))


@pytest.mark.parametrize("frame", [UPRIGHT, TURNED], ids=["upright", "turned"])
@pytest.mark.parametrize("name", WALLS)
def test_level_plate_past_the_patch_is_joined(name, frame):
    """The arc at z = 2, 1.6 rad of it, is a new edge of both; missed or cut short before."""
    cone = WALLS[name][0]
    model, wall = short_wall(name, frame)
    plate = level(model, frame, 2.)
    result = query_intersection(model, model.handle("face", wall), model.handle("face", plate))
    other = query_intersection(model, model.handle("face", plate), model.handle("face", wall))
    assert result.kind.name == other.kind.name == "CROSS"
    for component in result.components:
        for point, uv in zip(component.witnesses, component.first_parameter_path, strict=True):
            np.testing.assert_allclose(model.face_support_point(wall, *uv), point, rtol=0., atol=1e-6)
    surface = model.faces[wall].surface
    cut(model, wall, plate)
    joined = [edge for edge in model.edges if len({model.faces[f].surface.__class__ for f in model.faces_using_edge(edge)}) == 2]
    assert sum(map(model.edge_length, joined)) == pytest.approx(1.6 * radius(cone, 2.), abs=1e-6)
    ends = np.array([model.vertex_position(v) for e in joined for v in (model.edges[e].start, model.edges[e].end)])
    for angle in (FIRST, LAST):
        assert np.linalg.norm(ends - frame.place(on_wall(cone, angle, 2.)), axis=1).min() < 1e-6
    assert surface.height == WALLS[name][2].height                  # the question did not change the face


PARTNERS = {
    "oblique": lambda m, f: [add_plate(m, f, (0., -3., 1.), (3., -3., 2.2), (3., 3., 2.2), (0., 3., 1.))],
    "radial, past the patch": lambda m, f: [add_plate(m, f, (.5, .3, 1.5), (3., .3, 1.5), (3., .3, 2.5), (.5, .3, 2.5))],
    "ends inside the wall": lambda m, f: [add_plate(m, f, (1., -.5, 2.), (3., -.5, 2.), (3., .5, 2.), (1., .5, 2.))],
    "two plates": lambda m, f: [level(m, f, 2.), add_plate(m, f, (.5, .3, 1.5), (3., .3, 1.5), (3., .3, 2.5), (.5, .3, 2.5))],
    "a level plate at the top": lambda m, f: [level(m, f, 3.)],
}


@pytest.mark.parametrize("partner", PARTNERS)
@pytest.mark.parametrize("name", WALLS)
def test_same_joint_as_the_wall_with_a_fitted_patch(name, partner):
    cone, fitted, short, bottom, top = WALLS[name]
    frame = UPRIGHT if partner == "a level plate at the top" else TURNED
    made = []
    if name == "cone, full turn, above" and partner in ("radial, past the patch", "two plates"):
        # The wall with the fitted patch is refused as well: its section by the upright plate has no certified lift.
        for surface in (fitted, short):
            model = GeometryModel()
            faces = [add_wall(model, frame, surface, cone, bottom, top), *PARTNERS[partner](model, frame)]
            with pytest.raises(GeometryError, match="seam_lift"):
                cut(model, *faces)
        return
    for surface in (fitted, short, described_from_the_top(short)):
        model = GeometryModel()
        faces = [add_wall(model, frame, surface, cone, bottom, top), *PARTNERS[partner](model, frame)]
        cut(model, *faces)
        made.append(shape(model))
    assert made[1] == made[0] and made[2] == made[0]


@pytest.mark.parametrize("name", WALLS)
def test_nearest_points_and_their_coordinates(name):
    cone = WALLS[name][0]
    model, wall = short_wall(name, TURNED)
    points, feet, distances = [], [], []
    slope = math.hypot(1., .25) if cone else 1.
    for angle in (-.5, .2, .9):
        for z in (.5, 1.9, 2.7):
            for out in (0., .1):
                normal = np.array((math.cos(angle), math.sin(angle), .25 if cone else 0.)) / slope
                foot = on_wall(cone, angle, z)
                points.append(TURNED.place(foot + out * normal))
                feet.append(TURNED.place(foot))
                distances.append(out)
    made, uv, away = model.project_to_face_many(wall, points)
    np.testing.assert_allclose(made, feet, rtol=0., atol=1e-7)
    np.testing.assert_allclose(away, distances, rtol=0., atol=1e-7)
    np.testing.assert_allclose([model.face_point(wall, *row) for row in uv], feet, rtol=0., atol=1e-7)
    assert all(model.face_contains_uv(wall, row) for row in uv)
    one, row, distance = model.project_to_face(wall, points[-1])
    np.testing.assert_allclose((*one, distance), (*feet[-1], distances[-1]), rtol=0., atol=1e-7)
    np.testing.assert_allclose(model.face_point(wall, *row), feet[-1], rtol=0., atol=1e-7)
    assert closest_point(model, points[-1], [model.faces[wall].ref])[2] == pytest.approx(distances[-1], abs=1e-7)
    assert not model.face_contains_uv(wall, model.face_support_local_uv(wall, TURNED.place(on_wall(cone, .2, 3.4))))
    beyond = TURNED.place(on_wall(cone, .2, 3.4))
    assert model.project_to_face(wall, beyond)[2] == pytest.approx(.4 * slope, abs=1e-6)
    normals, known = closest_point_normals(model, wall, np.array(points))
    for normal, sure, row in zip(normals, known, uv):
        if sure:
            np.testing.assert_allclose(normal, model.face_normal(wall, *row), rtol=0., atol=1e-4)
    outline, = model.face_trim_loops_uv(wall)
    heights = [TURNED.turn[:, 2] @ (model.face_point(wall, *row) - TURNED.shift) for row in outline]
    assert (min(heights), max(heights)) == pytest.approx(WALLS[name][3:], abs=1e-7)


def test_local_coordinates_stay_bounded():
    """``face_local_uv`` answers within 0..1 (owner, 2026-12-05)."""
    model, wall = short_wall("cylinder, above")
    assert model.face_local_uv(wall, on_wall(False, .2, 2.))[1] == 1.


@pytest.mark.parametrize("name", ["cylinder, above", "cone, above", "cylinder, full turn, above"])
def test_member_and_edge_past_the_patch(name):
    cone = WALLS[name][0]
    model, wall = short_wall(name)
    foot = on_wall(cone, 0., 2.)
    edge = model.add_line(model.add_point(0., 0., 2.), model.add_point(4., 0., 2.))
    for handles in ((model.handle("edge", edge), model.handle("face", wall)), (model.handle("face", wall), model.handle("edge", edge))):
        component, = query_intersection(model, *handles).components
        np.testing.assert_allclose(component.witnesses[0], foot, rtol=0., atol=1e-7)
    member = model.add_member([edge])
    operands = model.handle("face", wall), model.handle("member", member)
    apply_intersections(model, plan_intersections(model, operands, policy=CONNECT), policy=CONNECT)
    records = [item for item in model.attachments.values() if len(item.target_parameters) == 2]
    assert records
    for item in records:
        at = [parameter.start for parameter in item.target_parameters]
        np.testing.assert_allclose(model.face_point(item.target_id, *at), foot, rtol=0., atol=1e-6)


def refused(reason, ask):
    with pytest.raises(TrimMembershipRefusal, match=reason) as caught:
        ask()
    assert caught.value.predicate == "outline_past_patch"


def test_refused_without_a_patch_that_holds_the_outline():
    model, wall = short_wall("cone, above")
    face = model.faces[wall]
    refused("past the tip", lambda: covering(model, replace(face, surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1.))))


def test_refused_with_another_chart_that_ends():
    """Nothing is decided on two charts of which one ends inside the face; the model stays as it is."""
    model, wall = short_wall("cylinder, above")
    with model.transaction():
        model._put_entity("face", replace(model.faces[wall], parameterization=stored(False, 0., 2.)))
    plate = level(model, UPRIGHT, .5)
    handles = model.handle("face", wall), model.handle("face", plate)
    before = to_dict(model)
    refused("another chart", lambda: plan_intersections(model, handles, policy=CONNECT))
    answer = query_intersection(model, *handles)
    assert not answer.classified and "another chart" in answer.diagnostics[1]
    refused("another chart", lambda: model.project_to_face(wall, (2., 0., .5)))
    assert to_dict(model) == before


@pytest.fixture(scope="module")
def pipe_cut():
    """Faces of a wall that a level pipe of radius 0.4 goes through at z = 2: outlines of intersection curves."""
    model = GeometryModel()
    wall = add_wall(model, UPRIGHT, stored(False, 0., 3.), False, 0., 3.)
    halves = []
    for start in (0., math.pi):
        def at(angle, x):
            return x, .2 + .4 * math.cos(angle), 2. + .4 * math.sin(angle)
        corners = [model.add_point(*at(*c)) for c in ((start, .5), (start + math.pi, .5), (start + math.pi, 3.5), (start, 3.5))]

        def arc(a, b, x, angle, sweep):
            return model.add_curve(a, b, EllipticArc((x, .2, 2.), (0., .4, 0.), (0., 0., .4), angle, sweep))
        halves.append(model.add_face(
            [arc(corners[0], corners[1], .5, start, math.pi), model.add_line(corners[1], corners[2]),
             arc(corners[2], corners[3], 3.5, start + math.pi, -math.pi), model.add_line(corners[3], corners[0])],
            surface=Cylinder((.5, .2, 2.), (1., 0., 0.), (0., 1., 0.), .4, 3., start, math.pi)))
    cut(model, wall, *halves)
    return model


def test_reach_of_curves_that_turn_between_their_stations(pipe_cut):
    """The piece inside the pipe reaches from z = 1.6 to 2.4, at points of its edges that are no ends of them."""
    piece = next(face for face in pipe_cut.faces.values() if type(face.surface) is Cylinder
                 and face.surface.radius == 2. and not face.holes and face_area_centroid(pipe_cut, face.id)[0] < 1.)
    inner = [freeze_edge(pipe_cut, use.edge) for use in piece.loop]
    assert not any(type(curve) is EllipticArc for curve in inner)
    found = covering(pipe_cut, replace(piece, surface=stored(False, 0., 1.)))
    ends = sorted((found.base, found.base + found.surface.height))
    tolerance = pipe_cut.tolerance.effective_length(1.)
    assert 1.6 - tolerance <= ends[0] <= 1.6 + 1e-12 and 2.4 - 1e-12 <= ends[1] <= 2.4 + tolerance
    # Seen along the axis the pipe is 0.8 wide: azimuths from asin(-0.1) to asin(0.3).
    found = covering(pipe_cut, replace(piece, surface=stored(False, 0., 3., 0., .1)))
    turns = found.surface.start_angle, found.surface.start_angle + found.surface.sweep_angle
    assert turns == pytest.approx((math.asin(-.1), math.asin(.3)), abs=tolerance)
    assert turns[0] <= math.asin(-.1) + 1e-12 and turns[1] >= math.asin(.3) - 1e-12


def test_ordinary_faces_stay_on_their_own_surface(pipe_cut):
    for face in pipe_cut.faces.values():
        assert covering(pipe_cut, face) is None
    for cone, fitted, _short, bottom, top in WALLS.values():
        for frame in (UPRIGHT, TURNED):
            for surface in (fitted, described_from_the_top(fitted)):
                model = GeometryModel()
                wall = add_wall(model, frame, surface, cone, bottom, top)
                assert covering(model, model.faces[wall]) is None and model._past_patch(wall) is None


def test_coordinates_of_the_covering_patch_name_the_same_points():
    rng = np.random.default_rng(3)
    for cone, _fitted, short, bottom, top in WALLS.values():
        for surface in (short, described_from_the_top(short), replace(short, start_angle=LAST, sweep_angle=-short.sweep_angle)):
            model = GeometryModel()
            wall = add_wall(model, TURNED, surface, cone, bottom, top)
            if surface.sweep_angle < 0. and abs(surface.sweep_angle) < 1.:
                assert covering(model, model.faces[wall]) is not None
            found = covering(model, model.faces[wall])
            uv = rng.uniform(0., 1., (20, 2))
            back = found.to_stored(uv)
            for a, b in zip(uv, back):
                np.testing.assert_allclose(found.surface.evaluate(*a), found.stored.evaluate(*b), rtol=0., atol=1e-12)
            np.testing.assert_allclose(found.to_cover(back), uv, rtol=0., atol=1e-12)


def test_threads_plan_the_same(monkeypatch):
    from anygeometry._planning_threads import THREADS_ENVIRONMENT
    plans = []
    for threads in (None, "4"):
        model = GeometryModel(model_id="12345678-1234-4234-8234-123456789abc")
        faces = add_wall(model, UPRIGHT, WALLS["cylinder, above"][2], False, 0., 3.), level(model, UPRIGHT, 2.)
        if threads:
            monkeypatch.setenv(THREADS_ENVIRONMENT, threads)
        plans.append(plan_intersections(model, tuple(model.handle("face", face) for face in faces), policy=CONNECT))
    assert plans[0].content_checksum == plans[1].content_checksum


def test_kept_answer_follows_the_document():
    model, wall = short_wall("cylinder, above")
    assert model._past_patch(wall) is model._past_patch(wall)
    assert model.project_to_face(wall, on_wall(False, .2, 2.))[2] == pytest.approx(0., abs=1e-9)
    clone = model.clone()
    assert clone._past_patch(wall)[1].surface.height == 3.


def quadrilateral(model, surface, *points):
    corners = [model.add_point(*p) for p in points]
    return model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])], surface=surface)


def test_short_chord_across_the_part_that_the_sweep_leaves_out():
    """Both ends of the chord are within the sweep, the chord is not."""
    model = GeometryModel()
    wall = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., TAU - 1e-5)
    points = [(math.cos(a), math.sin(a), z) for a, z in ((-2e-5, 0.), (1e-5, 0.), (1e-5, 1.), (-2e-5, 1.))]
    found = covering(model, model.faces[quadrilateral(model, wall, *points)])
    assert found.surface.sweep_angle == pytest.approx(3e-5, abs=1e-9)
    assert math.sin(found.surface.start_angle) == pytest.approx(-2e-5, abs=1e-9)


def test_a_turn_between_the_stations_is_not_lost():
    """A full circle run through in 0.4 % of the parameters of its curve."""
    r = math.sqrt(.5)
    model = GeometryModel()
    corners = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0))
    points = [(1., 0., 0.), (1., 0., 0.), *((float(x), float(y), 0.) for x, y in corners), (1., 0., 0.), (1., 0., 0.)]
    knots = (0., 0., 0., .3, .3, .301, .301, .302, .302, .303, .303, .304, .304, 1., 1., 1.)
    circle = NurbsCurve(2, knots, points, (1., 1., *([1., r] * 4), 1., 1., 1.))
    outline = object.__new__(_Outline)
    outline.surface, outline.face_id = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., 1.), 1
    outline.frame, outline.rounding, outline.tolerance = np.eye(3), 1e-15, 1e-9
    _stations, lifted, _radius = outline.lift(circle)
    assert lifted[-1] - lifted[0] == pytest.approx(TAU, abs=1e-9)


def test_face_of_one_rim_holds_the_tip_of_its_cone():
    """The box of the search index has the tip, though neither the rim nor the stored patch reaches it."""
    model = GeometryModel()
    cone = Cone((0., 0., 1.), (0., 0., 1.), (1., 0., 0.), 1., 3., 2.)               # the tip is the origin
    vertices = [model.add_point(2. * math.cos(a), 2. * math.sin(a), 2.) for a in (0., 2., 4.)]
    rim = [model.add_curve(a, b, EllipticArc((0., 0., 2.), (2., 0., 0.), (0., 2., 0.), start, sweep)) for a, b, start, sweep in
           zip(vertices, vertices[1:] + vertices[:1], (0., 2., 4.), (2., 2., TAU - 4.))]
    face = model.add_face(rim, surface=cone)
    assert model.conservative_face_bounds(face)[2] <= 0.
    found = covering(model, model.faces[face])
    assert found.surface.evaluate(0., 0.) == pytest.approx((0., 0., 0.), abs=1e-12)


def test_input_that_is_refused_as_stored_stays_refused():
    """A start angle past 64 is no supported input, though the patch round the outline would be."""
    model = GeometryModel()
    wall = add_wall(model, UPRIGHT, Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 64.25, .5), False, 0., 3., 63.75, 64.75)
    handles = model.handle("face", wall), model.handle("face", level(model, UPRIGHT, 2.))
    assert not query_intersection(model, *handles).classified
    with pytest.raises(GeometryError, match="input_range"):
        plan_intersections(model, handles, policy=CONNECT)


def test_a_result_for_the_stored_patch_alone_is_not_used():
    """The answer of an earlier release: no contact."""
    model, wall = short_wall("cylinder, above")
    handles = model.handle("face", wall), model.handle("face", level(model, UPRIGHT, 2.))
    right = query_intersection(model, *handles)
    far, other = GeometryModel(model_id=model.model_id), []
    for surface, z in ((stored(False, 0., 1.), None), (None, 2.)):
        other.append(add_wall(far, UPRIGHT, surface, False, 0., 1.) if z is None else level(far, UPRIGHT, z))
    wrong = replace(right, kind=(none := query_intersection(far, far.handle("face", other[0]), far.handle("face", other[1]))).kind,
                    dimension=none.dimension, components=(), certificate=none.certificate)
    assert plan_imprint(model, right, policy=ConnectionIntent.CONNECT).operation.name == "FACE_IMPRINT"
    with pytest.raises(GeometryError, match="past its stored patch"):
        plan_imprint(model, wrong, policy=ConnectionIntent.CONNECT)


def test_refused_wall_is_reported_by_the_survey():
    model, wall = short_wall("cylinder, above")
    with model.transaction():
        model._put_entity("face", replace(model.faces[wall], parameterization=stored(False, 0., 2.)))
    plate = level(model, UPRIGHT, .5)
    survey = survey_intersections(model, (model.handle("face", wall), model.handle("face", plate)), policy=CONNECT)
    assert any("outline_past_patch" in item.reason and ("face", wall) in item.operands for item in survey.refused)
    assert from_dict(to_dict(model)).faces.keys() == model.faces.keys()                 # it can still be saved and read


def test_audit_compares_the_bands_of_the_outlines():
    """Two walls on one cylinder that lie on each other from z = 2 to 3, past both stored patches."""
    codes = []
    for heights in ((3., 2.), (1., .5)):
        model = GeometryModel()
        add_wall(model, UPRIGHT, stored(False, 0., heights[0]), False, 0., 3.)
        add_wall(model, UPRIGHT, stored(False, 2., 2. + heights[1]), False, 2., 4.)
        codes.append(sorted(str(item.code) for item in strict_audit(model).issues))
    assert codes[0] == codes[1] and codes[0]


@pytest.mark.parametrize("box, reaches", [(((1.7, -.2, 1.5), (2.3, .2, 2.5)), True), (((2.4, -.2, 1.5), (2.9, .2, 2.5)), False)])
def test_volume_that_reaches_the_wall_away_from_its_edges(box, reaches):
    answers = []
    for name_or_fit in (0, 1):
        cone, fitted, short, bottom, top = WALLS["cylinder, above"]
        model = GeometryModel()
        add_wall(model, UPRIGHT, (fitted, short)[name_or_fit], cone, bottom, top)
        try:
            plan = plan_volume_cut(model, BoxVolume(*box))
            answers.append(plan.operand_faces)
        except GeometryError as error:
            answers.append(str(error))
    assert answers[0] == answers[1]
    assert ("VOLUME_EMPTY" not in str(answers[1])) is reaches
