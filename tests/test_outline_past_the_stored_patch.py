"""A cylinder or cone face that goes on past the stored height or sweep is decided over its whole material.

The patch of a ``Cylinder`` or ``Cone`` is where its coordinates run from 0 to 1; the face is what its outline encloses,
and ``validate_topology`` accepts an outline past the patch (SAT import stores every cylinder with the height 1).
The planner, the queries and the projections stopped at the patch: a plate crossing the wall past it was missed.
"""
import itertools
import math
from contextlib import nullcontext
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import GeometryModel, query_intersection
from anygeometry._covering_patch import _Outline, covering
from anygeometry.arrangement_geometry import freeze_edge
from anygeometry.batch_intersections import IntersectionBatchPolicy, apply_intersections, plan_intersections
from anygeometry.closest_normals import closest_point_normals
from anygeometry.entities import OrientedEdge
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc
from anygeometry.face_measures import face_area_centroid
from anygeometry.intersection_survey import survey_intersections
from anygeometry.intersections import IntersectionKind, plan_imprint
from anygeometry.nurbs import NurbsCurve
from anygeometry.operations import closest_point
from anygeometry.r4_trim_membership import TrimMembershipRefusal, experimental_trim_membership
from anygeometry.runtime_diagnostics import collect_runtime_diagnostics
from anygeometry.serialization import from_dict, to_dict
from anygeometry.strict_audit import strict_audit
from anygeometry.structural import ConnectionIntent
from anygeometry.surfaces import Cone, Cylinder, Plane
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


def assert_same_joint(first, second):
    """As many of everything, and every corner and every edge, by its middle, at the same place."""
    def places(model):
        middles = [freeze_edge(model, edge).evaluate(np.array((.5,)))[0] for edge in model.edges]
        return np.array([model.vertex_position(vertex) for vertex in model.vertices]), np.array(middles)
    assert [len(first.faces), len(first.edges), len(first.vertices)] == [len(second.faces), len(second.edges), len(second.vertices)]
    for a, b in zip(places(first), places(second), strict=True):
        away = np.linalg.norm(a[:, None] - b[None], axis=2)
        assert max(away.min(axis=0).max(), away.min(axis=1).max()) < 1e-6
    assert [area for _centre, area in measures(first)] == pytest.approx([area for _centre, area in measures(second)], abs=1e-6)


def measures(model):
    found = [face_area_centroid(model, face) for face in model.faces]
    return sorted(((tuple(np.asarray(row[1]).tolist()), float(row[0])) for row in found), key=lambda row: row[1])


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
        made.append(model)
    assert_same_joint(made[0], made[1])
    assert_same_joint(made[0], made[2])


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


@pytest.mark.parametrize("contexts", list(itertools.product((False, True), repeat=2)))
def test_a_query_of_a_wall_that_no_patch_holds_is_unclassified(contexts):
    """Code review, round 16: with both candidate contexts the refusal left the query as an exception."""
    from anygeometry.r4_angular_patch import experimental_angular_patch
    chart, wall = short_wall("cylinder, above")
    with chart.transaction():
        chart._put_entity("face", replace(chart.faces[wall], parameterization=stored(False, 0., 2.)))
    tip, cone = short_wall("cone, above")
    plates = level(chart, UPRIGHT, .5), level(tip, UPRIGHT, .5)
    # An outline of which the patch ends past its tip: put in place without the check of the transaction.
    tip._faces[cone] = replace(tip.faces[cone], surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 1.))
    for model, face, plate, reason in ((chart, wall, plates[0], "another chart"), (tip, cone, plates[1], "past the tip")):
        pair = model.handle("face", face), model.handle("face", plate)
        with experimental_angular_patch() if contexts[0] else nullcontext(), \
                experimental_trim_membership() if contexts[1] else nullcontext():
            for handles in (pair, pair[::-1]):
                answer = query_intersection(model, *handles)
                assert not answer.classified and answer.diagnostics[0] == "r4_support_precondition"
                assert reason in answer.diagnostics[1]


@pytest.mark.parametrize("degree", (2, 3, 5, 9))
def test_the_normal_of_a_spline_extrusion_is_held_over_a_piece(degree):
    """Code review, round 17: the bound of ``_Course`` with several control rows, against exact arithmetic."""
    from fractions import Fraction
    from anygeometry._covering_patch import _Course
    from anygeometry.branch_algebra import BezierRuledSupport
    from anygeometry.quadric_algebra import QuadricSupport
    numbers = np.random.default_rng(degree)
    # What the bound reads of such a curve, on a chart that is the parameter of the directrix itself.
    curve = type("BezierQuadricCurve", (), {"transform": np.eye(4), "_chart": lambda self, tau: (tau,)})()
    curve.second = QuadricSupport.from_surface(stored(False, 0., 1.))
    for size, far in ((1., 0.), (1., 1e7), (1e4, 1e7), (1e-3, 10.)):
        controls = far * numbers.normal(size=3) + size * numbers.normal(size=(degree + 1, 3))
        ruling = numbers.normal(size=3)
        curve.first = BezierRuledSupport(tuple(map(tuple, controls)), tuple(ruling))
        course = _Course(curve, np.eye(3), np.zeros(3))
        exact = [[Fraction(float(value)) for value in row] for row in controls]
        by, bz, bx = (Fraction(float(ruling[k])) for k in (1, 2, 0))
        for _ in range(12):
            first = float(numbers.uniform(0., 1.)) if numbers.random() < .7 else 0.
            last = min(1., first + 10. ** float(numbers.uniform(-9., 0.)))
            middle, spare = course._extrusion(last, first) if numbers.random() < .5 else course._extrusion(first, last)
            for part in np.linspace(0., 1., 7):
                t = min(max(Fraction(first) + Fraction(float(part)) * (Fraction(last) - Fraction(first)), Fraction(0)), Fraction(1))
                x, y, z = (degree * sum(math.comb(degree - 1, k) * (1 - t) ** (degree - 1 - k) * t ** k * (exact[k + 1][axis] - exact[k][axis])
                                        for k in range(degree)) for axis in range(3))
                normal = by * z - bz * y, bz * x - bx * z, bx * y - by * x
                assert all(abs(value - Fraction(float(held))) <= Fraction(float(width))
                           for value, held, width in zip(normal, middle, spare))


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


def public_answers(model, wall, other):
    """The bytes of what is asked of an ordinary wall and its joint."""
    points = [model.vertex_position(vertex) + (.1, -.05, .2) for vertex in list(model.vertices)[:4]]
    made = [part.tobytes() for part in map(np.asarray, model.project_to_face_many(wall, points))]
    made += [np.asarray(loop).tobytes() for loop in model.face_trim_loops_uv(wall)]
    made += [np.asarray(model.conservative_face_bounds(wall)).tobytes(), model.face_contains_uv(wall, (.3, .7))]
    handles = model.handle("face", wall), model.handle("face", other)
    result = query_intersection(model, *handles)
    made += [result.kind, [(item.witnesses, item.first_parameter_path, item.second_parameter_path) for item in result.components]]
    plan = plan_intersections(model, handles, policy=CONNECT)
    apply_intersections(model, plan, policy=CONNECT)
    return repr([made, plan.content_checksum, to_dict(model)])


@pytest.mark.parametrize("name", WALLS)
def test_ordinary_walls_answer_as_without_the_covering_surface(name, monkeypatch):
    """Bit for bit: with everything of ``_covering_patch`` switched off, a wall within its patch gives the same."""
    from anygeometry import _covering_patch
    answers = []
    for off in (False, True):
        if off:
            monkeypatch.setattr(GeometryModel, "_past_patch", lambda self, face, keep=False: None)
            for used in ("covering", "covering_view"):
                monkeypatch.setattr(_covering_patch, used, lambda *args, **kept: None)
        cone, fitted, _short, bottom, top = WALLS[name]
        model = GeometryModel(model_id="12345678-1234-4234-8234-123456789abc")
        answers.append(public_answers(model, add_wall(model, TURNED, fitted, cone, bottom, top), level(model, TURNED, 2.)))
    assert answers[0] == answers[1]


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
    """With threads that are shown to have run; the worker processes are in test_planning_outline_past_patch_process.py."""
    from anygeometry._planning_threads import THREADS_ENVIRONMENT
    plans, ran = [], []
    for threads in (None, "4"):
        model = GeometryModel(model_id="12345678-1234-4234-8234-123456789abc")
        faces = add_wall(model, UPRIGHT, WALLS["cylinder, above"][2], False, 0., 3.), level(model, UPRIGHT, 2.)
        if threads:
            monkeypatch.setenv(THREADS_ENVIRONMENT, threads)
        with collect_runtime_diagnostics() as counters:
            plans.append(plan_intersections(model, tuple(model.handle("face", face) for face in faces), policy=CONNECT))
        ran.append([key for key in counters if key.startswith("intersection_thread_") and key.endswith("_stage_time_ns")])
    assert plans[0].content_checksum == plans[1].content_checksum
    assert ran[1] and not ran[0]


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
    outline.frame, outline.tolerance, outline._made = np.eye(3), 1e-9, {}
    _stations, lifted, _reach = outline.lift(circle)
    assert lifted[-1] - lifted[0] == pytest.approx(TAU, abs=1e-9)


def rim(model, surface, height):
    """A face whose only edges go once round the axis at one height."""
    r = surface.radius_start + (surface.radius_end - surface.radius_start) * (height - surface.origin[2]) / surface.height
    vertices = [model.add_point(r * math.cos(a), r * math.sin(a), height) for a in (0., 2., 4.)]
    return model.add_face([model.add_curve(a, b, EllipticArc((0., 0., height), (r, 0., 0.), (0., r, 0.), start, sweep)) for a, b, start, sweep in
                           zip(vertices, vertices[1:] + vertices[:1], (0., 2., 4.), (2., 2., TAU - 4.))], surface=surface)


@pytest.mark.parametrize("sweep", [TAU, 1.])
def test_a_single_rim(sweep):
    """The face goes from a rim to an end of the stored patch: as before within the patch, refused past it."""
    model = GeometryModel()
    cone = Cone((0., 0., 1.), (0., 0., 1.), (1., 0., 0.), 1., 3., 2., 0., sweep)
    for height in (1., 2., 3.):
        if sweep == TAU:
            assert covering(model, model.faces[rim(model, cone, height)]) is None
    for height in (.5, 3.5):
        face = rim(model, cone, height)
        refused("go round the axis once|round the axis, on a partial sweep", lambda: covering(model, model.faces[face]))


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
    for vertex in list(model.vertices)[4:]:                         # the plate goes up: as many contacts, elsewhere
        model.move_point(vertex, *(model.vertex_position(vertex) + (0., 0., .25)))
    with pytest.raises(GeometryError, match="past its stored patch"):
        plan_imprint(model, right, policy=ConnectionIntent.CONNECT)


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
    """Not a fault before: the reach of a volume cut already followed the outline. It has to stay so."""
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


def test_a_chart_of_its_own_decides_as_it_did():
    """The nearest point of a face with another chart is that of the chart, whatever patch its surface stores."""
    answers = []
    for surface in WALLS["cylinder, above"][1:3]:
        model = GeometryModel()
        wall = add_wall(model, UPRIGHT, surface, False, 0., 3.)
        with model.transaction():
            chord = np.array(on_wall(False, LAST, 0.)) - on_wall(False, FIRST, 0.)
            model.set_face_parameterization(wall, Plane(on_wall(False, FIRST, 0.), chord, (0., 0., 3.)))
        answers.append([np.asarray(part).tolist() for part in model.project_to_face_many(wall, [on_wall(False, .2, .5), on_wall(False, .2, 2.)])])
    assert answers[0] == answers[1]


def test_coordinates_that_cannot_name_the_points_are_refused():
    """Stored patch 1e-8 high, outline to 1: ``evaluate`` at v = 1e8 loses 2e-6 of the radius of 1000."""
    model = GeometryModel()
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1000., 1000. + 1e-12, 1e-8, 0., .5)
    slope = (cone.radius_end - cone.radius_start) / cone.height
    corners = [model.add_point((1000. + slope * z) * math.cos(a), (1000. + slope * z) * math.sin(a), z)
               for a, z in ((0., 0.), (.5, 0.), (.5, 1.), (0., 1.))]

    def arc(a, b, z, first, sweep):
        r = 1000. + slope * z
        return model.add_curve(a, b, EllipticArc((0., 0., z), (r, 0., 0.), (0., r, 0.), first, sweep))
    wall = model.add_face([arc(*corners[:2], 0., 0., .5), model.add_line(*corners[1:3]), arc(*corners[2:], 1., .5, -.5),
                           model.add_line(corners[3], corners[0])], surface=cone)
    refused("too small", lambda: model.project_to_face(wall, (1000., 100., .5)))


def test_rim_past_the_patch_far_from_the_origin():
    """18e-9 past the stored height at 1000 km: 18 tolerances, and more than the stored coordinates are rounded."""
    model = GeometryModel()
    top = 1. + 18e-9
    corners = [model.add_point(1e6 + 2. * math.cos(a), 2. * math.sin(a), z) for a, z in ((0., 0.), (1., 0.), (1., top), (0., top))]

    def arc(a, b, z, first, sweep):
        return model.add_curve(a, b, EllipticArc((1e6, 0., z), (2., 0., 0.), (0., 2., 0.), first, sweep))
    for stored_height, past in ((1., True), (top, False)):
        wall = model.add_face([arc(*corners[:2], 0., 0., 1.), model.add_line(*corners[1:3]), arc(*corners[2:], top, 1., -1.),
                               model.add_line(corners[3], corners[0])],
                              surface=Cylinder((1e6, 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., stored_height, 0., 1.))
        if past:
            refused("too large", lambda: model.project_to_face(wall, (1e6 + 2., 0., 1. + 9e-9)))
        else:
            assert model._past_patch(wall) is None


def test_azimuth_of_a_branch_seen_from_a_nearly_parallel_axis():
    """The axes meet at the origin; 2e4 m from there they lie further apart than the radii, and the azimuth turns back."""
    first, second = (Cylinder((0., 0., 0.), axis, (1., 0., 0.), r, 1.) for axis, r in (((0., 0., 1.), 1e-8), ((1e-12, 0., 1.), 1.1e-8)))
    branch = CylinderIntersectionCurve(first, second, math.pi / 2 - .8, 1.3, -1)
    outline = object.__new__(_Outline)
    outline.surface, outline.face_id = second, 1
    outline.frame = np.array((second.radial_direction, second.circumferential_direction, second.axis))
    outline.tolerance, outline.spread = 1e-9, lambda curve: np.full(3, 1e-24)
    stations, lifted, reach = outline.lift(branch)
    greatest, least = max(far for far, _near in reach), min(near for _far, near in reach)
    points = outline.local(branch.evaluate(np.linspace(0., 1., 2001)))
    turns = np.unwrap(np.arctan2(points[:, 1], points[:, 0]))
    bound, seen = outline.greatest((branch, stations, lifted, greatest, least), 1., -math.inf)
    assert turns.max() - max(turns[0], turns[-1]) > .1
    assert turns.max() <= bound <= turns.max() + 1e-9 / least and seen <= bound


def test_candidate_trim_decisions_refuse_past_the_patch():
    """They have refusals of their own there, which stay; the planner and the queries do not take the patch for the face."""
    model, wall = short_wall("cylinder, above")
    handles = model.handle("face", wall), model.handle("face", level(model, UPRIGHT, 2.))
    query_intersection(model, *handles)
    with experimental_trim_membership():
        for ask in (lambda: model.project_to_face(wall, on_wall(False, .2, 2.)), lambda: model.face_contains_uv(wall, (.5, 2.))):
            with pytest.raises(TrimMembershipRefusal, match="native_extent"):
                ask()
        assert not query_intersection(model, *handles).classified
        with pytest.raises(GeometryError, match="outline_past_patch"):
            plan_intersections(model, handles, policy=CONNECT)
        assert model.face_trim_loops_uv(wall)[0][:, 1].max() == pytest.approx(3.)


def test_input_check_is_made_again_in_a_stricter_context():
    """The kept answer is that of the default context: with candidate trim decisions a start angle of 1e-22 is refused."""
    model = GeometryModel()
    wall = add_wall(model, UPRIGHT, stored(False, 0., 1., 0., 1.), False, 0., 3., 1e-22, 1.)
    for warm in (False, True):
        if warm:
            assert model.project_to_face(wall, on_wall(False, .2, 2.))[2] == pytest.approx(0., abs=1e-9)
        with experimental_trim_membership():
            try:
                answer = model.face_trim_loops_uv(wall)[0][:, 1].max()
            except GeometryError as error:
                answer = str(error)
        cold = answer if not warm else cold
    assert answer == cold


@pytest.mark.parametrize("second", [(1.0, 1.7), (1.3, 1.9)], ids=["side by side", "apart"])
def test_two_walls_on_one_cylinder_past_their_patches(second):
    answers = []
    for tall in (3., 1.):
        model = GeometryModel()
        walls = [add_wall(model, UPRIGHT, stored(False, 0., tall, a, b - a), False, 0., 3., a, b) for a, b in ((-.6, 1.), second)]
        try:
            cut(model, *walls)
            answers.append(model)
        except GeometryError as error:
            answers.append(str(error))
    assert type(answers[0]) is type(answers[1])
    if isinstance(answers[0], str):
        assert answers[0] == answers[1]
    else:
        assert_same_joint(*answers)


@pytest.mark.parametrize("name", ["cylinder, full turn, above", "cylinder, above", "cone, above"])
def test_points_within_the_stored_patch_are_decided_on_it(monkeypatch, name):
    """Only a foot at or past an end of the stored patch is looked for on the covering surface."""
    model, wall = short_wall(name)
    cone = WALLS[name][0]
    within, past = on_wall(cone, .2, .5, .1), on_wall(cone, .2, 2., .1)
    assert model._material_domain(wall).support is model.faces[wall].surface
    (one, uv, distance), other = model.project_to_face(wall, within), model.project_to_face(wall, past)
    assert model.face_contains_uv(wall, uv) and 0. < uv[1] < 1. < other[1][1]
    made = model.project_to_face_many(wall, [past, within])
    assert made[0][1].tobytes() == one.tobytes() and tuple(made[1][1]) == uv and made[2][1] == distance
    assert made[0][0].tobytes() == other[0].tobytes() and tuple(made[1][0]) == other[1]
    with monkeypatch.context() as patch:
        patch.setattr(type(model), "_past_patch", lambda self, face_id, keep=False: None)       # as before this module
        before = model.project_to_face(wall, within)
    assert before[0].tobytes() == one.tobytes() and before[1:] == (uv, distance)


# ---------------------------------------------------------------- code review, round 2
def test_a_small_rim_is_not_taken_for_the_tip():
    """Point 2: the rounding of large radii is no reason to move a rim by more than the tolerance."""
    slope = (4e6 - 1.006e-6) / 4e6
    at = lambda a, z: ((1.006e-6 + slope * z) * math.cos(a), (1.006e-6 + slope * z) * math.sin(a), z)
    low, high, sweep = -1e-6, .25, 2.5
    model = GeometryModel()
    a, b, c, d = (model.add_point(*at(*x)) for x in ((0., low), (sweep, low), (sweep, high), (0., high)))

    def arc(z):
        r = 1.006e-6 + slope * z
        return EllipticArc((0., 0., z), (r, 0., 0.), (0., r, 0.), 0., sweep)
    face = model.add_face_from_loop([
        OrientedEdge(model.add_curve(a, b, arc(low)), True), OrientedEdge(model.add_line(b, c), True),
        OrientedEdge(model.add_curve(d, c, arc(high)), False), OrientedEdge(model.add_line(a, d), False)],
        surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1.006e-6, 4e6, 4e6, 0., sweep))
    try:
        made = covering(model, model.faces[face])
    except GeometryError as error:
        assert "outline_past_patch" in str(error)
        return
    assert made.surface.radius_start == pytest.approx(1.006e-6 + slope * low, abs=2.5e-10)


def test_an_answer_made_during_an_edit_that_is_rolled_back_is_not_kept(monkeypatch):
    """Point 3, and round 7: the revision is the same again after the rollback; no answer is given, and none is kept."""
    from anygeometry import _covering_patch
    model, wall = short_wall("cylinder, above")
    original = _covering_patch.covered_model

    def meanwhile(*args, **keywords):
        made = original(*args, **keywords)
        with pytest.raises(RuntimeError):
            with model.transaction():
                raise RuntimeError("rolled back")
        return made
    monkeypatch.setattr(_covering_patch, "covered_model", meanwhile)
    with pytest.raises(GeometryError, match="changed while"):
        model._past_patch(wall)
    assert not any(isinstance(key, tuple) and key[0] in ("past", "building") for key in model._material_domain_cache)
    monkeypatch.undo()
    kept = model._past_patch(wall)
    assert model._past_patch(wall) is kept


def test_trim_loops_past_the_patch_are_decided_in_the_context_of_the_call():
    """Point 4: an answer kept in the default context, or made in another one, does not pass its gate."""
    from anygeometry import r4_trim_membership as trims
    model, wall = short_wall("cylinder, above")
    first = model.face_trim_loops_uv(wall)
    assert not any(key[0] == wall for key in model._trim_loops_cache)
    assert [loop.tobytes() for loop in first] == [loop.tobytes() for loop in model.face_trim_loops_uv(wall)]
    model._material_domain_cache.clear()
    with experimental_trim_membership():
        model.face_trim_loops_uv(wall)
        assert ("past", wall) not in model._material_domain_cache
    token = trims._persisting.set(True)
    try:
        assert model._past_patch(wall) is not None and ("past", wall) not in model._material_domain_cache
    finally:
        trims._persisting.reset(token)


@pytest.mark.parametrize("name", ["cylinder, full turn, above", "cylinder, above", "cone, above"])
def test_the_direct_classifiers_see_the_whole_face(name):
    """Point 7: the exported classifier said that the faces do not meet."""
    from anygeometry.curved_intersections import qualified_curve_face, qualified_face_face
    model, wall = short_wall(name)
    cone = WALLS[name][0]
    plate = level(model, UPRIGHT, 2.)
    wall_handle, plate_handle = model.handle("face", wall), model.handle("face", plate)
    assert query_intersection(model, wall_handle, plate_handle).kind is IntersectionKind.CROSS
    for pair in ((wall_handle, plate_handle), (plate_handle, wall_handle)):
        found = qualified_face_face(model, *pair)
        assert found.kind is IntersectionKind.CROSS or not found.classified
    a, b = (model.add_point(*on_wall(cone, .2, 2., out)) for out in (-.3, .3))
    edge = model.handle("edge", model.add_line(a, b))
    found = qualified_curve_face(model, edge, wall_handle)
    assert found.kind is not IntersectionKind.DISJOINT


def test_a_rim_just_past_the_allowance_is_past():
    """Point 8: the greatest value seen lay within the allowance, the bound did not."""
    model = GeometryModel()
    rim = NurbsCurve(2, (0., 0., 0., 1., 1., 1.),
                     ((1., 0., .8696343104463364), (1., 1., 1.1696343104463365), (0., 1., .8896343104463365)), (1., math.sqrt(.5), 1.))
    greatest = max(float(point[2]) for point in rim.evaluate(np.linspace(0., 1., 200001)))
    assert 1.01e-9 < greatest - 1. <= 1.021e-9                       # truly past the allowance of 1e-9
    a, b = model.add_point(1., 0., 0.), model.add_point(0., 1., 0.)
    c, d = (model.add_point(*map(float, rim.evaluate(np.array((t,)))[0])) for t in (0., 1.))
    face = model.add_face_from_loop([
        OrientedEdge(model.add_curve(a, b, EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., math.pi / 2)), True),
        OrientedEdge(model.add_line(b, d), True), OrientedEdge(model.add_curve(c, d, rim), False),
        OrientedEdge(model.add_line(a, c), False)],
        surface=Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., math.pi / 2))
    made = covering(model, model.faces[face])
    assert made is not None and made.surface.height >= greatest


# ---------------------------------------------------------------- code review, round 3
def quarter(origin, side=None, rim=None, sweep=math.pi / 2, height=1.):
    """A quarter of a unit cylinder at ``origin`` with a given last side or upper rim."""
    x, y, z = origin
    model = GeometryModel()
    ends = [(1., 0., 0.), (0., 1., 0.), (0., 1., 1.), (1., 0., 1.)]
    if rim is not None:
        ends[3], ends[2] = (tuple(rim.evaluate(np.array((t,)))[0] - origin) for t in (0., 1.))
    if side is not None:
        ends[1], ends[2] = (tuple(side.evaluate(np.array((t,)))[0] - origin) for t in (0., 1.))
    a, b, c, d = (model.add_point(x + p, y + q, z + r) for p, q, r in ends)
    turn = [math.atan2(ends[k][1], ends[k][0]) for k in (1, 2)]

    def arc(level, sweep):
        return EllipticArc((x, y, z + level), (1., 0., 0.), (0., 1., 0.), 0., sweep)
    face = model.add_face_from_loop([
        OrientedEdge(model.add_curve(a, b, arc(0., turn[0])), True),
        OrientedEdge(model.add_line(b, c) if side is None else model.add_curve(b, c, side), True),
        OrientedEdge(model.add_curve(d, c, arc(1., turn[1]) if rim is None else rim), False),
        OrientedEdge(model.add_line(a, d), False)],
        surface=Cylinder(origin, (0., 0., 1.), (1., 0., 0.), 1., height, 0., sweep))
    return model, face


def test_a_bound_past_the_allowance_is_not_dropped_far_from_the_origin():
    """Point 3: at 20 km the bound was past the allowance, and the face was taken for an ordinary one."""
    def rim(x, up):
        return NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((x + 1., 0., .8696343104663364 + up), (x + 1., 1., 1.1696343104663365 + up),
                                                        (x, 1., .8896343104663365 + up)), (1., math.sqrt(.5), 1.))
    for x, up in ((0., 0.), (2e4, 0.), (2e5, 1e-9), (2e5, 5e-9), (1e6, 1e-8)):         # 1.03e-9 and ``up`` past the end
        model, face = quarter((x, 0., 0.), rim=rim(x, up))
        try:
            made = covering(model, model.faces[face])
        except GeometryError as error:
            assert "outline_past_patch" in str(error)
        else:
            assert made is not None and made.surface.height > 1.
    model, face = quarter((2e5, 0., 0.))
    assert covering(model, model.faces[face]) is None               # an ordinary face stays one there


def test_trim_loops_made_during_an_edit_that_is_rolled_back_are_not_kept(monkeypatch):
    """Point 2: they are those of the provisional patch."""
    model = GeometryModel()
    wall = add_wall(model, UPRIGHT, stored(False, 0., 3., -.6, 1.6), False, 0., 3.)
    fitted = model.face_trim_loops_uv(wall)
    model._trim_loops_cache.clear()
    original, face = GeometryModel._compute_face_trim_loops_uv, model.faces[wall]

    def meanwhile(self, face_id, record, count):
        if self is not model:
            return original(self, face_id, record, count)
        with pytest.raises(RuntimeError):
            with self.transaction():
                self._set_entity_unjournalled("face", wall, replace(face, surface=stored(False, 0., 1., -.6, 1.6)))
                made = original(self, face_id, self.faces[wall], count)
                self._set_entity_unjournalled("face", wall, face)
                raise RuntimeError("rolled back")
        return made
    monkeypatch.setattr(GeometryModel, "_compute_face_trim_loops_uv", meanwhile)
    assert model.face_trim_loops_uv(wall)[0][:, 1].max() > 2.9
    monkeypatch.undo()
    assert not model._trim_loops_cache
    assert [loop.tobytes() for loop in model.face_trim_loops_uv(wall)] == [loop.tobytes() for loop in fitted]


def test_normals_leave_a_refused_face_to_the_single_calls():
    """Point 4: nothing is known, and nothing is raised."""
    model = GeometryModel()
    wall = add_wall(model, UPRIGHT, stored(False, 0., 1e-10, -.6, 1.6), False, 0., 3.)
    _normals, known = closest_point_normals(model, wall, [on_wall(False, .2, 1.5)])
    assert not known.any()


def test_an_operand_without_an_answer_is_unsupported_as_for_the_fitted_wall():
    """Point 5: the copy with the covering surface does not hold a vertex."""
    kinds = []
    for tall in (1., 3.):
        model = GeometryModel()
        wall = add_wall(model, UPRIGHT, stored(False, 0., tall, -.6, 1.6), False, 0., 3.)
        vertex = model.handle("vertex", model.add_point(8., 0., 0.))
        kinds += [query_intersection(model, *pair).kind for pair in ((model.handle("face", wall), vertex), (vertex, model.handle("face", wall)))]
    assert kinds == [IntersectionKind.UNSUPPORTED] * 4


def test_a_cover_made_with_the_range_lifted_is_not_kept():
    """Round 2, point 4, in the direction from a replay to the default context (B5: the start angle)."""
    from anygeometry import r4_trim_membership as trims
    model = GeometryModel()
    turns = 10 * TAU
    wall = add_wall(model, UPRIGHT, stored(False, 0., 1., turns + 1.5, .8), False, 0., 3., 1.5, 2.3)
    place = on_wall(False, 1.9, 2.)
    with pytest.raises(TrimMembershipRefusal, match="B5"):
        model.project_to_face(wall, place)
    token = trims._persisting.set(trims._RANGE_LIFTED)
    try:
        model.project_to_face(wall, place)
    finally:
        trims._persisting.reset(token)
    with pytest.raises(TrimMembershipRefusal, match="B5"):
        model.project_to_face(wall, place)


def test_normals_past_either_end_are_left_to_the_single_calls():
    """A foot clipped to an end of the patch lies inside the boxes of a face that goes on there."""
    for low, high in ((0., 3.), (-2., 1.), (-2., 3.)):
        model = GeometryModel()
        wall = add_wall(model, UPRIGHT, stored(False, 0., 1., 0., TAU), False, low, high, .2, 1.8)
        points = [on_wall(False, 1., z, .1) for z in (low + .3, .5, high - .3)]
        for _ in range(3):                      # the boxes are formed by earlier calls
            normals, known = closest_point_normals(model, wall, points)
            for index in np.flatnonzero(known):
                foot, uv, _distance = model.project_to_face(wall, points[index])
                assert 0. < uv[1] < 1.
                assert normals[index].tobytes() == np.asarray(model.face_normal(wall, *uv)).tobytes()


# ---------------------------------------------------------------- code review, round 4
def test_trim_loops_are_not_kept_under_a_revision_they_were_not_made_at(monkeypatch):
    """Point 3: an edit that is committed after the loops were made and before they are kept."""
    model = GeometryModel()
    points = [on_wall(False, a, z) for a, z in ((-.6, 0.), (1., 0.), (1., 1.), (1., 3.), (-.6, 3.))]
    a, b, middle, c, d = (model.add_point(*point) for point in points)

    def arc(z):
        return EllipticArc((0., 0., z), (2., 0., 0.), (0., 2., 0.), -.6, 1.6)
    wall = model.add_face_from_loop([
        OrientedEdge(model.add_curve(a, b, arc(0.)), True), OrientedEdge(model.add_line(b, middle), True),
        OrientedEdge(model.add_line(middle, c), True), OrientedEdge(model.add_curve(d, c, arc(3.)), False),
        OrientedEdge(model.add_line(d, a), True)], surface=stored(False, 0., 3., -.6, 1.6))
    record = model.faces[wall]
    original, moved = GeometryModel._past_patch, []

    def meanwhile(self, face_id, keep=False):
        found = original(self, face_id, keep)
        calls.append(face_id)
        if self is model and len(calls) == 2 and not moved:
            moved.append(1)
            model.move_point(middle, *points[2][:2], 1.5)
        return found
    calls = []
    monkeypatch.setattr(GeometryModel, "_past_patch", meanwhile)
    model.face_trim_loops_uv(wall)
    assert moved and model.faces[wall] is record
    monkeypatch.undo()
    assert np.any(np.isclose(model.face_trim_loops_uv(wall)[0][:, 1], .5, atol=1e-12))


@pytest.mark.parametrize("tall", [1e-10, 1., 3.])
def test_a_pair_without_an_answer_is_unsupported_on_any_patch(tall):
    """Point 5."""
    model = GeometryModel()
    walls = [add_wall(model, UPRIGHT, stored(False, 0., tall, a, .8), False, 0., 3., a, a + .8) for a in (-.6, 1.)]
    sheets = [model.handle("sheet", model.add_sheet([wall])) for wall in walls]
    edge = model.handle("edge", model.add_line(model.add_point(8., 0., 0.), model.add_point(9., 0., 0.)))
    for pair in ((sheets[0], edge), (sheets[0], model.handle("face", walls[1])), tuple(sheets)):
        for one, other in (pair, pair[::-1]):
            assert query_intersection(model, one, other).kind is IntersectionKind.UNSUPPORTED


# ---------------------------------------------------------------- code review, round 5
def test_a_loose_radius_does_not_widen_what_is_allowed_of_the_sweep():
    """Point 1: the box of the curve reached nearly to the axis, and a turn 1e-6 past the start was taken for its rounding."""
    turns, heights = (.1, -1e-6, math.pi / 2 - 1e-11), (0., .5, 1.)
    at = lambda a, z, r=1.: (r * math.cos(a), r * math.sin(a), z)
    controls, weights = [at(turns[0], 0.)], [1.]
    for a, b, low, high in zip(turns, turns[1:], heights, heights[1:]):
        half = .5 * abs(b - a)
        controls += [at(.5 * (a + b), .5 * (low + high), 1. / math.cos(half)), at(b, high)]
        weights += [math.cos(half), 1.]
    side = NurbsCurve(2, (0., 0., 0., .5, .5, 1., 1., 1.), tuple(controls), tuple(weights))
    model = GeometryModel()
    a, d = (model.add_point(*map(float, side.evaluate(np.array((t,)))[0])) for t in (0., 1.))
    b, c = model.add_point(*at(1.7, 0.)), model.add_point(*at(1.7, 1.))

    def arc(z, first, last):
        return EllipticArc((0., 0., z), (1., 0., 0.), (0., 1., 0.), first, last - first)
    face = model.add_face_from_loop([
        OrientedEdge(model.add_curve(a, b, arc(0., turns[0], 1.7)), True), OrientedEdge(model.add_line(b, c), True),
        OrientedEdge(model.add_curve(d, c, arc(1., turns[2], 1.7)), False), OrientedEdge(model.add_curve(a, d, side), False)],
        surface=Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., 1.7))
    made = covering(model, model.faces[face])
    assert made is not None and made.first <= -1e-6
    assert min(loop[:, 0].min() for loop in model.face_trim_loops_uv(face)) == pytest.approx(-1e-6 / 1.7, abs=1e-12)


@pytest.mark.parametrize("rolled_back", [True, False])
def test_a_query_that_an_edit_runs_into_gives_no_answer(monkeypatch, rolled_back):
    """Point 3: the copy with the covering surface was made of another state than the one that the answer names."""
    from anygeometry import _covering_patch
    model, wall = short_wall("cylinder, above")
    plate = level(model, UPRIGHT, 2.)
    pair = model.handle("face", wall), model.handle("face", plate)
    original = _covering_patch.covered_query

    def meanwhile(*args):
        made = original(*args)
        try:
            with model.transaction():
                for vertex in {model.oriented_start_vertex(use) for use in model.faces[plate].loop}:
                    x, y, _z = model.vertex_position(vertex)
                    model.move_point(vertex, x, y, 2.25)
                if rolled_back:
                    raise KeyError("rolled back")
        except KeyError:
            pass
        return made
    monkeypatch.setattr(_covering_patch, "covered_query", meanwhile)
    with pytest.raises(GeometryError, match="changed while"):
        query_intersection(model, *pair)
    monkeypatch.undo()
    assert not any(type(key) is tuple and key[0] == "building" for key in model._material_domain_cache)
    height = query_intersection(model, *pair).components[0].witnesses[0][2]
    assert height == pytest.approx(2. if rolled_back else 2.25)
    with model.transaction():
        assert query_intersection(model, *pair).kind is IntersectionKind.CROSS      # within one's own edit as before


def test_an_ordinary_face_with_a_spline_edge_is_checked_once(monkeypatch):
    """Point 4."""
    from anygeometry import _covering_patch
    rim = NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((1., 0., 1.), (1., 1., 1.), (0., 1., 1.)), (1., math.sqrt(.5), 1.))
    model, face = quarter((0., 0., 0.), rim=rim)
    calls, original = [], _covering_patch.covering
    monkeypatch.setattr(_covering_patch, "covering", lambda *args: calls.append(1) or original(*args))
    line = model.handle("edge", model.add_line(model.add_point(8., 0., 0.), model.add_point(9., 0., 0.)))
    kinds = [query_intersection(model, model.handle("face", face), line).kind for _ in range(4)]
    assert kinds == [IntersectionKind.DISJOINT] * 4 and len(calls) == 1


# ---------------------------------------------------------------- code review, round 6
def _ruled(turns, start=1e-8, sweep=1., spline=True):
    """A cone from the radius ``start`` to 1 over the height 1, whose first side goes through the turns at 0, .5, .75 and 1."""
    model, heights = GeometryModel(), (0., .5, .75, 1.)
    radius = lambda z: start + (1. - start) * z
    at = lambda a, z: (radius(z) * math.cos(a), radius(z) * math.sin(a), z)
    if len(set(turns)) == 1:
        side = NurbsCurve(1, (0., 0., 1., 1.), (at(turns[0], 0.), at(turns[0], 1.))) if spline else None
    else:
        # Of each span the direction is a quarter arc or less of a rational quadratic, times a radius that is linear along it.
        controls, weights = [], []
        for a, b, low, high in zip(turns, turns[1:], heights, heights[1:]):
            half = .5 * (b - a)
            circle = [np.array((math.cos(a), math.sin(a), 1.)), math.cos(half) * np.array((math.cos(a + half) / math.cos(half), math.sin(a + half) / math.cos(half), 1.)),
                      np.array((math.cos(b), math.sin(b), 1.))]
            line = [(radius(low), low), (radius(high), high)]
            parts = [np.zeros(4) for _ in range(4)]
            for i, (x, y, w) in enumerate(circle):
                for j, (r, z) in enumerate(line):
                    parts[i + j] += math.comb(2, i) * math.comb(1, j) / math.comb(3, i + j) * np.array((x * r, y * r, w * z, w))
            controls += [tuple(map(float, part[:3] / part[3])) for part in parts[bool(controls):]]
            weights += [float(part[3]) for part in parts[bool(weights):]]
        side = NurbsCurve(3, (0., 0., 0., 0., .5, .5, .5, .75, .75, .75, 1., 1., 1., 1.), tuple(controls), tuple(weights))
    a, d = (model.add_point(*at(turns[k], z)) for k, z in ((0, 0.), (-1, 1.)))
    b, c = model.add_point(*at(sweep, 0.)), model.add_point(*at(sweep, 1.))

    def rim(z, first):
        r = radius(z)
        return EllipticArc((0., 0., z), (r, 0., 0.), (0., r, 0.), first, sweep - first)
    face = model.add_face_from_loop([
        OrientedEdge(model.add_curve(a, b, rim(0., turns[0])), True), OrientedEdge(model.add_line(b, c), True),
        OrientedEdge(model.add_curve(d, c, rim(1., turns[-1])), False),
        OrientedEdge(model.add_line(a, d) if side is None else model.add_curve(a, d, side), False)],
        surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), start, 1., 1., 0., sweep))
    return model, face


def test_the_narrow_end_of_a_cone_does_not_widen_what_is_allowed_at_its_wide_end():
    """Point 1: 4e-8 rad past the start at the radius .75."""
    model, face = _ruled((.3, .1, -4e-8, .1))
    made = covering(model, model.faces[face])
    assert made is not None and made.first <= -4e-8
    assert min(loop[:, 0].min() for loop in model.face_trim_loops_uv(face, curve_samples=25)) == pytest.approx(-4e-8, abs=1e-10)


@pytest.mark.parametrize("spline", [False, True])
@pytest.mark.parametrize("past", [0., 4e-8])
def test_a_generator_of_a_cone_from_a_narrow_end(spline, past):
    """Points 1 and 4: ordinary at 0, also as a spline; past the start by 3e-8 m at the wide end it is not."""
    model, face = _ruled((-past,) * 4, spline=spline)
    made = covering(model, model.faces[face])
    assert (made is None) == (past == 0.)
    assert len(model.face_trim_loops_uv(face)[0]) == (34 if not spline else 49)


@pytest.mark.parametrize("when", ["admission", "copy"])
@pytest.mark.parametrize("inside", [False, True])
def test_an_edit_during_a_query_is_noticed_everywhere(monkeypatch, when, inside):
    """Point 3: also in an open transaction, and while it is asked whether the wall goes past its patch."""
    from anygeometry import _covering_patch
    model, wall = short_wall("cylinder, above")
    plate = level(model, UPRIGHT, 2.)
    pair = model.handle("face", wall), model.handle("face", plate)
    vertex = model.oriented_start_vertex(model.faces[plate].loop[0])
    place, name = model.vertex_position(vertex).copy(), {"admission": "covered_model", "copy": "covered_query"}[when]
    original = getattr(_covering_patch, name)

    def meanwhile(*args):
        made = original(*args)
        model.move_point(vertex, *place[:2], place[2] + .01)
        model.move_point(vertex, *place)
        return made
    monkeypatch.setattr(_covering_patch, name, meanwhile)

    def ask():
        with pytest.raises(GeometryError, match="changed while"):
            query_intersection(model, *pair)
    if inside:
        with model.transaction():
            model.add_point(9., 9., 9.)
            ask()
    else:
        ask()
    monkeypatch.undo()
    assert query_intersection(model, *pair).kind is IntersectionKind.CROSS


def test_the_material_of_an_ordinary_face_with_a_spline_edge_is_checked_once(monkeypatch):
    """Point 5."""
    from anygeometry import _covering_patch
    from anygeometry.material_arrangement import MaterialDomain
    model, face = quarter((0., 0., 0.), rim=NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((1., 0., 1.), (1., 1., 1.), (0., 1., 1.)), (1., math.sqrt(.5), 1.)))
    calls, original = [], _covering_patch.covering
    monkeypatch.setattr(_covering_patch, "covering", lambda *args: calls.append(1) or original(*args))
    for _ in range(3):
        MaterialDomain.from_model(model, face)
    assert len(calls) == 1


def test_the_controls_of_a_spline_show_an_ordinary_face():
    """Points 4 and 5: without bounding the curve, and no more than they show."""
    from anygeometry._covering_patch import _keeps_within
    for up, ordinary in ((0., True), (1e-6, False)):
        rim = NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((1., 0., 1.), (1., 1., 1. + up), (0., 1., 1.)), (1., math.sqrt(.5), 1.))
        model, face = quarter((0., 0., 0.), rim=rim)
        assert _keeps_within(model, model.faces[face]) is ordinary
        assert (covering(model, model.faces[face]) is None) is ordinary


# ---------------------------------------------------------------- code review, round 7
@pytest.mark.parametrize("way", ["height", "sweep"])
def test_that_a_wall_stands_far_away_does_not_hide_what_its_coordinates_show(way):
    """Point 1: the large coordinate lies across the one that is decided."""
    x, z = (2e6, 0.) if way == "height" else (0., 2e6)
    up, turn = (2.6e-9, 0.) if way == "height" else (0., 2.6e-9)
    model = GeometryModel()
    points = [(x + math.cos(a), math.sin(a), z + h) for a, h in ((0., 0.), (1. + turn, 0.), (1. + turn, 1. + up), (0., 1. + up))]
    a, b, c, d = (model.add_point(*point) for point in points)

    def rim(height):
        return EllipticArc((x, 0., z + height), (1., 0., 0.), (0., 1., 0.), 0., 1. + turn)
    wall = model.add_face_from_loop([
        OrientedEdge(model.add_curve(a, b, rim(0.)), True), OrientedEdge(model.add_line(b, c), True),
        OrientedEdge(model.add_curve(d, c, rim(1. + up)), False), OrientedEdge(model.add_line(a, d), False)],
        surface=Cylinder((x, 0., z), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., 1.))
    try:
        made = covering(model, model.faces[wall])
    except TrimMembershipRefusal as error:
        assert "outline_past_patch" in str(error)
    else:
        assert made is not None
    model, face = quarter((x, 0., z))
    assert covering(model, model.faces[face]) is None


@pytest.mark.parametrize("ask", [lambda model, wall: model.project_to_face(wall, (0., 0., 2.)),
                                 lambda model, wall: model.face_trim_loops_uv(wall),
                                 lambda model, wall: model.face_contains_uv(wall, (.5, 4.))])
def test_an_edit_during_a_direct_question_is_noticed_in_an_open_transaction(monkeypatch, ask):
    """Point 3: the copy with the covering surface was made of the wall before the edit."""
    from anygeometry import _covering_patch
    model, wall = short_wall("cylinder, above")
    original, face = _covering_patch.covered_model, model.faces[wall]

    def meanwhile(*args):
        made = original(*args)
        model.set_face_surface(wall, replace(face.surface, height=.5 * face.surface.height))
        return made
    with pytest.raises(KeyError):
        with model.transaction():
            model.add_point(9., 9., 9.)
            monkeypatch.setattr(_covering_patch, "covered_model", meanwhile)
            with pytest.raises(GeometryError, match="changed while"):
                ask(model, wall)
            monkeypatch.undo()
            ask(model, wall)
            raise KeyError("rolled back")
    ask(model, wall)


def test_a_part_of_a_spline_is_judged_by_the_controls_of_that_part():
    """Point 5: the generator is the second half of a longer line."""
    height = 1e6
    model = GeometryModel()
    side = NurbsCurve(1, (0., 0., 1., 1.), ((2e-8 - 1., 0., height - 1.), (1., 0., height + 1.)), None, (.5, 1.))
    ends = [tuple(map(float, side.evaluate(np.array((t,)))[0])) for t in (0., 1.)]
    a, d = (model.add_point(*point) for point in ends)
    b, c = (model.add_point(r * math.cos(1.), r * math.sin(1.), z) for r, _y, z in ends)

    def rim(r, z):
        return EllipticArc((0., 0., z), (r, 0., 0.), (0., r, 0.), 0., 1.)
    face = model.add_face_from_loop([
        OrientedEdge(model.add_curve(a, b, rim(ends[0][0], height)), True), OrientedEdge(model.add_line(b, c), True),
        OrientedEdge(model.add_curve(d, c, rim(1., height + 1.)), False), OrientedEdge(model.add_curve(a, d, side), False)],
        surface=Cone((0., 0., height), (0., 0., 1.), (1., 0., 0.), 1e-8, 1., 1., 0., 1.))
    assert covering(model, model.faces[face]) is None
    assert len(model.face_trim_loops_uv(face)[0]) == 49


# ---------------------------------------------------------------- code review, round 8
@pytest.mark.parametrize("place", [(0., 0., 0.), (2e6, 0., 0.), (0., 2e6, 0.), (2e6, 2e6, 0.), (2e6, -2e6, 2e6), (5e5, 5e5, 5e5)])
@pytest.mark.parametrize("over", [0., 3.05e-9])
def test_a_sweep_overrun_that_the_coordinates_show_far_away(place, over):
    """Point 1: allowed are the tolerance and the last step of the coordinates (2.3e-10 at 2e6), however many are large."""
    x, y, z = place
    model = GeometryModel()
    a, b, c, d = (model.add_point(x + math.cos(t), y + math.sin(t), z + h) for t, h in ((0., 0.), (1. + over, 0.), (1. + over, 1.), (0., 1.)))

    def rim(height):
        return EllipticArc((x, y, z + height), (1., 0., 0.), (0., 1., 0.), 0., 1. + over)
    wall = model.add_face_from_loop([
        OrientedEdge(model.add_curve(a, b, rim(0.)), True), OrientedEdge(model.add_line(b, c), True),
        OrientedEdge(model.add_curve(d, c, rim(1.)), False), OrientedEdge(model.add_line(a, d), False)],
        surface=Cylinder(place, (0., 0., 1.), (1., 0., 0.), 1., 1., 0., 1.))
    try:
        found = covering(model, model.faces[wall]) is not None
    except TrimMembershipRefusal as error:
        found = "outline_past_patch" in str(error)
    assert found is (over > 0.)


@pytest.mark.parametrize("name, ask", [("project_to_face_many", lambda model, wall: model.project_to_face(wall, (0., 0., 2.))),
                                       ("face_trim_loops_uv", lambda model, wall: model.face_trim_loops_uv(wall)),
                                       ("face_contains_uv", lambda model, wall: model.face_contains_uv(wall, (.5, 2.))),
                                       ("face_local_uv", lambda model, wall: model._face_trim_local_uv(wall, (2., 0., 2.)))])
@pytest.mark.parametrize("inside", [False, True])
def test_an_edit_while_the_copy_answers_is_noticed(monkeypatch, name, ask, inside):
    """Point 3: the coordinates of the answer would be those of the wall before the edit."""
    model, wall = short_wall("cylinder, above")
    original, face = getattr(GeometryModel, name), model.faces[wall]

    def meanwhile(self, *args, **keywords):
        if self is not model:
            model.set_face_surface(wall, replace(face.surface, height=.5 * face.surface.height))
        return original(self, *args, **keywords)

    def interrupted():
        monkeypatch.setattr(GeometryModel, name, meanwhile)
        with pytest.raises(GeometryError, match="changed while"):
            ask(model, wall)
        monkeypatch.undo()
        ask(model, wall)
    if inside:
        with model.transaction():
            model.add_point(9., 9., 9.)
            interrupted()
    else:
        interrupted()


# ---------------------------------------------------------------- code review, round 9
def framed(surface, up=0., turn=0., bottom=0., relative=None):
    """A wall between two rims and two generators on ``surface``, drawn ``up`` higher and ``turn`` rad further than it is stored."""
    model = GeometryModel() if relative is None else GeometryModel(tolerance=replace(GeometryModel().tolerance, relative_length=relative))
    r, across, along = surface.radius, surface.circumferential_direction, surface.axis
    sweep = surface.sweep_angle + turn

    def place(angle, z):
        return tuple(map(float, surface.origin + z * along + r * (math.cos(angle) * surface.radial_direction + math.sin(angle) * across)))

    def rim(z):
        return EllipticArc(tuple(map(float, surface.origin + z * along)), tuple(map(float, r * surface.radial_direction)), tuple(map(float, r * across)), 0., sweep)
    top = surface.height + up
    a, b, c, d = (model.add_point(*place(*row)) for row in ((0., bottom), (sweep, bottom), (sweep, top), (0., top)))
    return model, model.add_face_from_loop([
        OrientedEdge(model.add_curve(a, b, rim(bottom)), True), OrientedEdge(model.add_line(b, c), True),
        OrientedEdge(model.add_curve(d, c, rim(top)), False), OrientedEdge(model.add_line(a, d), False)], surface=surface)


def told(model, face):
    """Whether the wall is taken past its stored patch, or refused for it."""
    try:
        return covering(model, model.faces[face]) is not None
    except TrimMembershipRefusal as error:
        return "outline_past_patch" in str(error)


@pytest.mark.parametrize("up, turn", [(0., 0.), (5e-7, 0.), (0., 5e-7), (3e-9, 0.), (0., 3e-9)])
def test_a_tall_wall_allows_no_more_than_a_low_one(up, turn):
    """Point 3: at a height of 1000 km the tolerance grew to 1e-6 m with it."""
    model, face = framed(Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1e6, 0., 1.), up, turn)
    assert told(model, face) is bool(up or turn)


@pytest.mark.parametrize("turn", [0., 2.7e-9])
def test_the_far_end_of_a_wall_says_nothing_about_the_near_one(turn):
    """Point 4: the last step of the far corners was allowed at the near ones."""
    model, face = framed(Cylinder((0., 0., 0.), (1., 0., 1.), (1., 0., -1.), 1., 1e6, 0., 1.), 0., turn, relative=1e-16)
    assert told(model, face) is bool(turn)


@pytest.mark.parametrize("name, ask", [("_project_past_patch", lambda model, wall: model.project_to_face(wall, (0., 0., 2.))),
                                       ("many", lambda model, wall: model.project_to_face_many(wall, [(0., 0., 2.)])),
                                       ("contains", lambda model, wall: model.face_contains_uv(wall, (.5, 2.))),
                                       ("place", lambda model, wall: model._face_trim_local_uv(wall, (2., 0., 2.))),
                                       ("loops", lambda model, wall: model.face_trim_loops_uv(wall))])
def test_an_edit_between_the_copy_and_its_answer_is_noticed(monkeypatch, name, ask):
    """Point 2: the guard began after the copy was looked up."""
    model, wall = short_wall("cylinder, above")
    original, face = GeometryModel._past_patch, model.faces[wall]

    def meanwhile(self, *args, **keywords):
        found = original(self, *args, **keywords)
        if self is model:
            model.set_face_surface(wall, replace(face.surface, height=.5 * face.surface.height))
        return found
    with model.transaction():
        model.add_point(9., 9., 9.)
        monkeypatch.setattr(GeometryModel, "_past_patch", meanwhile)
        with pytest.raises(GeometryError, match="changed while"):
            ask(model, wall)
        monkeypatch.undo()
        ask(model, wall)


def test_every_edge_is_bounded_once_one_is_past_the_patch():
    """The lower rim goes past the stored patch, and the upper one is a spline whose peak lies between the sampled stations."""
    rim = NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((1., 0., .9), (1., 1., 1.37), (0., 1., 1.02)), (1., math.sqrt(.5), 1.))
    model, face = quarter((0., 0., 0.), rim=rim)
    peak = float(np.max(rim.evaluate(np.linspace(0., 1., 200001))[:, 2]))
    for base, height in ((.5, .3), (.5, 1.5), (-1., 2.)):
        surface = replace(model.faces[face].surface, origin=np.array((0., 0., base)), height=height)
        made = covering(model, replace(model.faces[face], surface=surface))
        assert made.surface.origin[2] <= 0. and made.surface.origin[2] + made.surface.height >= peak


def far_cone(origin, radii, height):
    """A cone with spline rims, tilted."""
    turned = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    cone = Cone(origin, turned[2], turned[0], *radii, height, 0., 1.2)
    model, half = GeometryModel(), .6

    def rim(v):
        r, centre = cone.radius_start + v * (cone.radius_end - cone.radius_start), cone.origin + v * cone.height * cone.axis
        return NurbsCurve(2, (0., 0., 0., 1., 1., 1.), tuple(tuple(map(float, centre + r * k * (
            math.cos(t) * cone.radial_direction + math.sin(t) * cone.circumferential_direction)))
            for t, k in ((0., 1.), (half, 1. / math.cos(half)), (2 * half, 1.))), (1., math.cos(half), 1.))
    a, b, c, d = (model.add_point(*map(float, cone.evaluate(u, v))) for u, v in ((0., 0.), (1., 0.), (1., 1.), (0., 1.)))
    face = model.add_face_from_loop([
        OrientedEdge(model.add_curve(a, b, rim(0.)), True), OrientedEdge(model.add_line(b, c), True),
        OrientedEdge(model.add_curve(d, c, rim(1.)), False), OrientedEdge(model.add_line(a, d), False)], surface=cone)
    return model, model.faces[face]


@pytest.mark.parametrize("origin, radii, height", [
    ((1236416., 891427., -1147491.), (7., 32.), .8), ((1926531., 86177., 1812522.), (43., 69.), 1.4),
    ((567061., -1948424., 567023.), (37., 53.), .7), ((520102., 2835608., -2946322.), (32., 63.), 1.3),
    ((-976610., 1084206., 30715.), (1., 50.), 1.)])
def test_an_ordinary_cone_with_spline_rims_far_away_is_not_refused(origin, radii, height):
    """The controls of the rims end with the patch to their last step, which is more than the tolerance along the slope."""
    assert covering(*far_cone(origin, radii, height)) is None


@pytest.mark.parametrize("height", (.5, 1.5, 9.))
@pytest.mark.parametrize("many", (True, False))
def test_an_edit_between_the_first_feet_and_the_copy_is_noticed(monkeypatch, many, height):
    """Code review, round 10: one foot was on the chart from before the edit, and the other on the one after it."""
    model, wall = short_wall("cylinder, above")
    original, surface = GeometryModel._builtin_projection_uv_many, model.faces[wall].surface
    points = [surface.evaluate(.5, .75), surface.evaluate(.5, 1.2)]
    before = model.project_to_face_many(wall, points)
    assert np.allclose(before[2], 0., atol=1e-12)

    def meanwhile(self, *args):
        found = original(self, *args)
        if self is model:
            monkeypatch.undo()
            model.set_face_surface(wall, replace(surface, height=height * surface.height))
        return found
    monkeypatch.setattr(GeometryModel, "_builtin_projection_uv_many", meanwhile)
    with pytest.raises(GeometryError, match="changed while"):
        model.project_to_face_many(wall, points) if many else model.project_to_face(wall, points[1])
    after = model.project_to_face_many(wall, points)
    assert np.allclose(after[2], 0., atol=1e-12)
    assert np.allclose(after[1][:, 1] * height, before[1][:, 1], rtol=0., atol=1e-12)


@pytest.mark.parametrize("ask", (
    lambda model, wall, points: model.project_to_face_many(wall, points),
    lambda model, wall, points: model.project_to_face(wall, points[1]),
    lambda model, wall, points: model._face_trim_local_uv(wall, points[1])), ids=("many", "one", "place"))
def test_an_edit_after_feet_that_all_lie_within_the_patch_is_noticed(monkeypatch, ask):
    """Code review, round 11: no foot asked for the copy, and all were on the chart from before the edit."""
    model, wall = short_wall("cylinder, above")
    surface = model.faces[wall].surface
    points = [surface.evaluate(.5, .25), surface.evaluate(.5, .75)]
    ask(model, wall, points)

    def edited(original):
        def meanwhile(self, *args):
            found = original(self, *args)
            if self is model:
                monkeypatch.undo()
                model.set_face_surface(wall, replace(surface, height=.5 * surface.height))
            return found
        return meanwhile
    for name in ("_builtin_projection_uv_many", "face_local_uv"):
        monkeypatch.setattr(GeometryModel, name, edited(getattr(GeometryModel, name)))
    with pytest.raises(GeometryError, match="changed while"):
        ask(model, wall, points)
    ask(model, wall, points)


@pytest.mark.parametrize("ask", (
    lambda model, wall, points: model.project_to_face_many(wall, points)[1],
    lambda model, wall, points: np.array([model.project_to_face(wall, points[0])[1]])), ids=("many", "one"))
def test_an_edit_that_keeps_an_ordinary_wall_ordinary_leaves_its_answer(monkeypatch, ask):
    """Such a wall answers as it did: on the surface it had when it was asked."""
    model, _short = short_wall("cylinder, above")
    points = model.add_points([(1., 0., 0.), (0., 1., 0.), (0., 1., 1.), (1., 0., 1.)])
    wall = model.add_face_from_loop([
        OrientedEdge(model.add_curve(points[0], points[1], EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., math.pi / 2)), True),
        OrientedEdge(model.add_line(points[1], points[2]), True),
        OrientedEdge(model.add_curve(points[3], points[2], EllipticArc((0., 0., 1.), (1., 0., 0.), (0., 1., 0.), 0., math.pi / 2)), False),
        OrientedEdge(model.add_line(points[0], points[3]), False)],
        surface=Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., math.pi / 2))
    surface = model.faces[wall].surface
    asked = [surface.evaluate(.5, .25)]
    before, original = ask(model, wall, asked), GeometryModel._builtin_projection_uv_many

    def edited(self, *args):
        found = original(self, *args)
        monkeypatch.undo()
        model.set_face_surface(wall, replace(surface, height=2., origin=(0., 0., -.5)))
        return found
    monkeypatch.setattr(GeometryModel, "_builtin_projection_uv_many", edited)
    assert np.array_equal(ask(model, wall, asked), before)
    assert model.faces[wall].surface is not surface


def narrow_wall(cone, low, high):
    """``(model, wall, patch, moved)``: a wall between two heights on a patch from 0 to 1, and how to move it."""
    slope = .25 if cone else 0.

    def patch(base, height):
        if cone:
            return Cone((0., 0., base), (0., 0., 1.), (1., 0., 0.), 2. + slope * base, 2. + slope * (base + height), height, 0., 1.5)
        return Cylinder((0., 0., base), (0., 0., 1.), (1., 0., 0.), 2., height, 0., 1.5)

    def rim(z):
        radius = 2. + slope * z
        return EllipticArc((0., 0., z), (radius, 0., 0.), (0., radius, 0.), 0., 1.5)
    model = GeometryModel()
    ends = [[model.add_point(*map(float, point)) for point in rim(z).evaluate(np.array((0., 1.)))] for z in (low, high)]
    wall = model.add_face_from_loop([
        OrientedEdge(model.add_curve(*ends[0], rim(low)), True), OrientedEdge(model.add_line(ends[0][1], ends[1][1]), True),
        OrientedEdge(model.add_curve(*ends[1], rim(high)), False), OrientedEdge(model.add_line(ends[0][0], ends[1][0]), False)],
        surface=patch(0., 1.))

    def moved(low, high, height=None):
        with model.transaction():
            for use, z in ((model.faces[wall].loop[0], low), (model.faces[wall].loop[2], high)):
                edge = model.edges[use.edge]
                for vertex, point in zip((edge.start, edge.end), rim(z).evaluate(np.array((0., 1.)))):
                    model._put_entity("vertex", replace(model.vertices[vertex], position=point))
                model._put_entity("edge", replace(edge, curve=rim(z)))
            if height is not None:
                model.set_face_surface(wall, patch(0., height))
    return model, wall, patch, moved


MANY_OR_ONE = pytest.mark.parametrize("ask", (
    lambda model, wall, points: model.project_to_face_many(wall, points),
    lambda model, wall, points: model.project_to_face(wall, points[0])), ids=("many", "one"))


@MANY_OR_ONE
@pytest.mark.parametrize("when", ("_builtin_projection_uv_many", "_outline_records", "_require_ordinary_trims"))
@pytest.mark.parametrize("cone", (False, True), ids=("cylinder", "cone"))
def test_an_edit_of_the_outline_and_the_patch_together_is_noticed(monkeypatch, cone, when, ask):
    """Code review, rounds 12 and 13: the outline went past the patch before the edit, and the one after it does not."""
    model, wall, patch, moved = narrow_wall(cone, 2., 3.)
    asked = [patch(0., 1.).evaluate(.5, .25), patch(0., 2.).evaluate(.5, .6)]
    ask(model, wall, asked)
    original = getattr(GeometryModel, when)

    def edited(self, *args):
        first = original(self, *args) if when != "_outline_records" else None
        monkeypatch.undo()
        moved(0., 1., 2.)
        assert covering(model, model.faces[wall]) is None
        return first if when != "_outline_records" else original(self, *args)
    monkeypatch.setattr(GeometryModel, when, edited)
    try:
        rows = ask(model, wall, asked)
    except GeometryError as error:
        if "changed while" not in str(error):           # a refusal of the state after the edit, which stands
            with pytest.raises(TrimMembershipRefusal, match=str(error)[-40:]):
                ask(model, wall, asked)
            assert when == "_outline_records"
    else:                                               # nothing had been read: all of it is of the state after the edit
        stable = ask(model, wall, asked)
        assert all(np.array_equal(a, b) for a, b in zip(rows, stable)) and when == "_outline_records"


@pytest.mark.parametrize("cone", (False, True), ids=("cylinder", "cone"))
def test_an_edit_of_the_outline_alone_between_two_points_is_noticed(monkeypatch, cone):
    """Code review, round 13: the chart is the same, one point was decided on the outline before the edit and one on that after it."""
    model, wall, patch, moved = narrow_wall(cone, .5, 3.)
    asked = [patch(0., 1.).evaluate(.5, .75), patch(0., 1.).evaluate(.5, .25)]
    original = GeometryModel._closest_face_boundary_point

    def edited(self, *args):
        if self is model:
            monkeypatch.undo()
            moved(2., 4.)
        return original(self, *args)
    monkeypatch.setattr(GeometryModel, "_closest_face_boundary_point", edited)
    with pytest.raises(GeometryError, match="changed while"):
        model.project_to_face_many(wall, asked)
    model.project_to_face_many(wall, asked)


@MANY_OR_ONE
def test_an_edit_after_the_certificate_of_a_projection_is_noticed(monkeypatch, ask):
    """Code review, round 14: the route of ``experimental_trim_membership``."""
    from anygeometry import r4_cone_trim
    model, wall, patch, moved = narrow_wall(False, 0., 1.)
    asked = [patch(0., 1.).evaluate(.5, .75), patch(0., 1.).evaluate(.5, .6)]
    original, made = r4_cone_trim.model_certificate, []

    def edited(*args):
        made.append(original(*args))
        monkeypatch.undo()
        moved(2., 4.)
        return made[0]
    with experimental_trim_membership():
        ask(model, wall, asked)
        monkeypatch.setattr(r4_cone_trim, "model_certificate", edited)
        with pytest.raises(GeometryError, match="changed while"):
            ask(model, wall, asked)
    assert made[0] is not None


@MANY_OR_ONE
def test_a_certificate_of_an_outline_that_is_rolled_back_is_not_used(monkeypatch, ask):
    """Code review, round 15: the outline is at z = 2 to 4 before and after, and at 0 to 1 as the certificate is made."""
    from anygeometry import r4_cone_trim
    model, wall, patch, moved = narrow_wall(False, 2., 4.)
    original, made = r4_cone_trim.model_certificate, []

    def edited(*args):
        monkeypatch.undo()
        with pytest.raises(ZeroDivisionError), model.transaction():
            moved(0., 1.)
            made.append(original(*args))
            raise ZeroDivisionError
        return made[0]
    with experimental_trim_membership():
        monkeypatch.setattr(r4_cone_trim, "model_certificate", edited)
        with pytest.raises(GeometryError, match="changed while"):
            ask(model, wall, [patch(0., 1.).evaluate(.5, .75), patch(0., 1.).evaluate(.5, .6)])
    assert made[0] is not None


def test_both_candidate_contexts_answer_only_where_the_cut_end_is_named():
    """A contact cut at the end of the stored patch says so (``native``); one that was missed is refused, as is its plan."""
    from anygeometry.r4_angular_patch import experimental_angular_patch
    model, wall = short_wall("cylinder, sweep")
    crossing = level(model, UPRIGHT, 2.)
    beyond = add_plate(model, UPRIGHT, (0., .95, 2.5), (3., .95, 2.5), (3., 3., 2.5), (0., 3., 2.5))
    tall, high = short_wall("cylinder, above")
    above = level(tall, UPRIGHT, 2.)
    with experimental_angular_patch(), experimental_trim_membership():
        component, = query_intersection(model, model.handle("face", wall), model.handle("face", crossing)).components
        assert [end.kind for end in component.cap_event.endpoints] == ["native", "native"]
        for owner, *pair in ((model, wall, beyond), (tall, high, above)):
            handles = tuple(owner.handle("face", face) for face in pair)
            answer = query_intersection(owner, *handles)
            assert not answer.classified and "outline_past_patch" in answer.diagnostics[1]
            with pytest.raises(GeometryError, match="outline_past_patch"):
                plan_intersections(owner, handles, policy=CONNECT)
    assert query_intersection(model, model.handle("face", wall), model.handle("face", beyond)).kind.name == "CROSS"


class ShutCache(GeometryModel):
    """A subclass that does not let its cache be read while it is shut."""
    shut = False

    def __getattribute__(self, name):
        if name == "_material_domain_cache" and ShutCache.shut:
            raise AttributeError(name)
        return super().__getattribute__(name)


@pytest.mark.parametrize("cone", (False, True), ids=("cylinder", "cone"))
@pytest.mark.parametrize("high", (1., 3.), ids=("ordinary", "past"))
def test_within_a_transaction_no_question_reads_the_cache_of_a_subclass(high, cone):
    """Code review, round 14: main reads it in none of these for a wall within its patch."""
    model, wall, patch, _moved = narrow_wall(cone, 0., high)
    places = [patch(0., 1.).evaluate(.5, .5), patch(0., high).evaluate(.5, 1.) + (0., 0., .2), patch(0., 1.).evaluate(.9, .1) * (1.3, 1.3, 1.)]
    questions = (lambda: model.project_to_face_many(wall, places), lambda: [model.project_to_face(wall, place) for place in places],
                 lambda: [model.face_contains_uv(wall, (.5, v)) for v in (.2, 1.)], lambda: [model.face_local_uv(wall, place) for place in places],
                 lambda: [model._face_trim_local_uv(wall, place) for place in places[:2]],
                 lambda: [loop.tolist() for loop in model.face_trim_loops_uv(wall)])
    expected = [repr(question()) for question in questions]
    model.__class__ = ShutCache
    with model.transaction():
        ShutCache.shut = True
        try:
            assert [repr(question()) for question in questions] == expected
        finally:
            ShutCache.shut = False


def test_an_overrun_at_the_fold_of_a_rim_is_seen():
    """The rim of a tilted pipe in a wall of a cubic ends in folds at the end of the stored sweep, and there the enclosure of
    the curve is 6e-9 m wide however short the piece: the ordinary face is one, and an overrun is found from the tolerance on."""
    from test_branch_models import SCENARIOS, run
    from anygeometry._covering_patch import covering
    build, _expected = SCENARIOS["a tilted pipe"]
    model, faces = build()
    run(model, faces)
    folded, missed = set(), set()
    for face in list(model.faces.values()):
        surface = face.surface
        if type(surface) is not Cylinder:
            continue
        assert covering(model, face) is None
        if not any(type(model.edges[use.edge].curve).__name__ == "BezierQuadricCurve" for use in face.loop):
            continue
        for shorter in (1e-3, 1e-6, 1e-8, 3e-9):
            turn = shorter / surface.radius
            for start in (0., turn):                    # the last or the first end of the sweep is moved
                short = replace(surface, start_angle=surface.start_angle + start, sweep_angle=surface.sweep_angle - turn)
                found = covering(model, replace(face, surface=short))
                if found is None:                       # the outline does not reach that end
                    missed.add((face.id, bool(start)))
                    continue
                made, end = found.surface, 0. if start else 1.
                assert made.start_angle + end * made.sweep_angle == pytest.approx(
                    surface.start_angle + end * surface.sweep_angle, abs=2e-9)
                folded.add((face.id, bool(start), shorter))
    assert len(folded) >= 32 and not missed & {row[:2] for row in folded}


def test_a_needle_of_a_rational_rim_is_not_taken_for_a_fold():
    """Code review, round 16: 9.9 mm above the patch on a piece of 3e-8 of the parameter, between sampled places."""
    low = .25 + 2.**-14 + 2.**-25
    high = low + 2.**-25
    angles = (0., .4, .8, math.pi / 2)
    controls, weights = [(1., 0., 1.)], [1.]
    for index, (a, b) in enumerate(zip(angles, angles[1:])):
        c = math.cos((b - a) / 2)
        controls += [(math.cos((a + b) / 2) / c, math.sin((a + b) / 2) / c, 1.02 if index == 1 else 1.), (math.cos(b), math.sin(b), 1.)]
        weights += [c, 1.]
    rim = NurbsCurve(2, (0., 0., 0., low, low, high, high, 1., 1., 1.), tuple(controls), tuple(weights))
    assert rim.evaluate(np.array((.5 * (low + high),)))[0, 2] > 1.0098
    model, face = quarter((0., 0., 0.), rim=rim, height=1.)
    assert covering(model, model.faces[face]).surface.height > 1.0098
    model, face = quarter((0., 0., 0.), rim=rim, height=1.02)
    assert covering(model, model.faces[face]) is None


@MANY_OR_ONE
@pytest.mark.parametrize("undone", (False, True), ids=("kept", "undone"))
def test_an_edit_within_a_transaction_of_a_subclass_is_noticed(monkeypatch, ask, undone):
    """Code review, round 16: its cache may be shut there, so the journal counts the edits."""
    from anygeometry import r4_cone_trim
    model, wall, patch, moved = narrow_wall(False, *((2., 4.) if undone else (0., 1.)))
    model.__class__ = ShutCache
    original, made = r4_cone_trim.model_certificate, []

    def edited(*args):
        monkeypatch.undo()
        if not undone:
            made.append(original(*args))
            moved(2., 4.)
            return made[0]
        moved(0., 1.)
        made.append(original(*args))
        moved(2., 4.)
        return made[0]
    with model.transaction(), experimental_trim_membership():
        monkeypatch.setattr(r4_cone_trim, "model_certificate", edited)
        with pytest.raises(GeometryError, match="changed while"):
            ask(model, wall, [patch(0., 1.).evaluate(.5, .75), patch(0., 1.).evaluate(.5, .6)])
    assert made[0] is not None
