"""A curved face can reach past its edges: contacts there are proved absent or refused, never left out without a word."""
import math

import numpy as np
import pytest

from anygeometry import (ConnectionIntent, GeometryModel, IntersectionBatchPolicy, apply_intersections, plan_intersections,
                         survey_intersections)
from anygeometry._whole_face_reach import WORK_LIMIT, apart, coons_extent, curves_body, nurbs_body
from anygeometry.arrangement_geometry import LinePath, freeze_edge
from anygeometry.component_partition import _certified_face_bound
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.strict_audit import strict_audit
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, Plane
from anygeometry.volume_cut import BoxVolume, VolumeCutError, plan_volume_cut

POLICY = IntersectionBatchPolicy(ConnectionIntent.CONNECT)
INTERIOR = "a crossing in the interior of a curved face is not supported"


def knots(degree, count):
    return (0.,) * (degree + 1) + tuple(i / (count - degree) for i in range(1, count - degree)) + (1.,) * (degree + 1)


def shell(size=4., height=1.6, up=0., degree=4, count=5, corner=(0., 0.), weights=None):
    """A patch whose edges are the square at ``z = up``; its inner controls lie ``height`` higher."""
    at = [sum(knots(degree, count)[i + 1:i + degree + 1]) / degree for i in range(count)]
    inner = range(1, count - 1)
    return NurbsSurface(degree, degree, knots(degree, count), knots(degree, count), tuple(tuple(
        (corner[0] + size * at[i], corner[1] + size * at[j], up + (height if i in inner and j in inner else 0.))
        for j in range(count)) for i in range(count)), weights)


def patch(model, surface, low=(0., 0.), high=(1., 1.)):
    chart = [low, (high[0], low[1]), high, (low[0], high[1])]
    corner = model.add_points([tuple(map(float, surface.evaluate(*place))) for place in chart])
    return model.add_face([model.add_curve(corner[i], corner[(i + 1) % 4], CurveOnSurface(
        surface, NurbsCurve(1, (0., 0., 1., 1.), (chart[i], chart[(i + 1) % 4])))) for i in range(4)], surface=surface)


def plate(model, *corners):
    return model.add_plate(model.add_points(corners))


def beam(model, *ends):
    return model.add_member([model.add_line(*model.add_points(ends))])


def ring(model, radius, z):
    corner = model.add_points([(radius, 0, z), (0, radius, z), (-radius, 0, z), (0, -radius, z)])
    return [model.add_curve(corner[i], corner[(i + 1) % 4], EllipticArc((0, 0, z), (radius, 0, 0), (0, radius, 0),
                                                                        i * math.pi / 2, math.pi / 2)) for i in range(4)]


def operands(model):
    return [model.handle("face", i) for i in sorted(model.faces)] + [model.handle("member", i) for i in sorted(model.members)]


def far_beam(model):
    return beam(model, (20, 0, 0), (24, 0, 0))


TOP = float(shell().evaluate(.5, .5)[2])


def upright(model, z):
    return plate(model, (1.5, 2, z), (2.5, 2, z), (2.5, 2, z + 2), (1.5, 2, z + 2))


def deck(model, z):
    return plate(model, (-1, -1, z), (5, -1, z), (5, 5, z), (-1, 5, z))


def warped(model, z):
    corner = model.add_points([(1.5, 2, z), (2.5, 2, z), (2.5, 2, z + 2), (1.5, 2.6, z + 2)])
    return model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)], surface=CoonsSurface())


CROSSING = {
    "upright plate": lambda model: upright(model, TOP / 2),
    "deck": lambda model: deck(model, TOP / 2),
    "part of the same shell": lambda model: patch(model, shell(), (.4, .4), (.6, .6)),
    "other shell": lambda model: patch(model, shell(height=-1.6, up=1.5)),
}
NEAR = {
    "upright plate": lambda model, gap: upright(model, TOP + gap),
    "deck": lambda model, gap: deck(model, TOP + gap),
    "other shell": lambda model, gap: patch(model, shell(size=2., height=0., up=TOP + gap, corner=(1., 1.))),
}


@pytest.mark.parametrize("other", CROSSING)
@pytest.mark.parametrize("turned", [False, True])
def test_a_crossing_inside_a_curved_shell_is_refused_by_name(other, turned):
    model = GeometryModel()
    makes = [lambda model: patch(model, shell()), CROSSING[other]]
    first, second = sorted(make(model) for make in (makes[::-1] if turned else makes))
    far_beam(model)
    with pytest.raises(GeometryError, match=INTERIOR + " together with other operands") as refused:
        plan_intersections(model, operands(model), policy=POLICY)
    assert f"face:{first}" in str(refused.value) and f"face:{second}" in str(refused.value)
    assert (("face", first), ("face", second)) in {
        item.operands for item in survey_intersections(model, operands(model), policy=POLICY).refused}


def test_a_warped_plate_through_a_shell_is_refused():
    model = GeometryModel()
    faces = patch(model, shell()), warped(model, TOP / 2)
    with pytest.raises(GeometryError, match=INTERIOR + " for this pair"):
        plan_intersections(model, [model.handle("face", face) for face in faces], policy=POLICY)


@pytest.mark.parametrize("other, gap", [("upright plate", 1e-6), ("deck", 1e-6), ("other shell", 1e-6)])
def test_a_near_neighbour_of_a_shell_is_still_planned(other, gap):
    model = GeometryModel()
    patch(model, shell())
    NEAR[other](model, gap)
    far_beam(model)
    plan = plan_intersections(model, operands(model), policy=POLICY)
    apply_intersections(model, plan, policy=POLICY)
    assert len(model.faces) == 2


def test_a_plate_that_touches_the_top_is_refused():
    model = GeometryModel()
    patch(model, shell())
    deck(model, TOP)
    far_beam(model)
    with pytest.raises(GeometryError, match=INTERIOR):
        plan_intersections(model, operands(model), policy=POLICY)


def test_face_connections_switched_off_ask_no_question():
    model = GeometryModel()
    patch(model, shell())
    deck(model, TOP / 2)
    far_beam(model)
    policy = IntersectionBatchPolicy(ConnectionIntent.CONNECT, face_connections=False)
    assert plan_intersections(model, operands(model), policy=policy).arrangements == ()


def cap(model, height=2.):
    return model.add_face(ring(model, 1., 0.), surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., height))


@pytest.mark.parametrize("height", [2., -2.])
def test_a_plate_through_a_cone_above_its_rim_is_refused(height):
    model = GeometryModel()
    cone = cap(model, height)
    other = plate(model, (-2, -2, height / 2), (2, -2, height / 2), (2, 2, height / 2), (-2, 2, height / 2))
    with pytest.raises(GeometryError, match=INTERIOR) as refused:
        plan_intersections(model, operands(model), policy=POLICY)
    assert f"face:{cone}" in str(refused.value) and f"face:{other}" in str(refused.value)


def test_a_beam_through_a_cone_above_its_rim_is_refused():
    model = GeometryModel()
    cone = cap(model)
    member = beam(model, (-2, 0, 1), (2, 0, 1))
    with pytest.raises(GeometryError, match=INTERIOR) as refused:
        plan_intersections(model, operands(model), policy=POLICY)
    assert f"face:{cone}" in str(refused.value)
    assert (("member", member), ("face", cone)) in {
        item.operands for item in survey_intersections(model, operands(model), policy=POLICY).refused}


@pytest.mark.parametrize("neighbour", ["plate", "beam"])
def test_a_neighbour_of_a_cone_inside_its_box_is_still_planned(neighbour):
    model = GeometryModel()
    cap(model)
    if neighbour == "plate":
        plate(model, (.9, .9, 1.), (.9, .9, 1.9), (.6, .9, 1.9), (.6, .9, 1.))
    else:
        beam(model, (.9, .9, 1.), (.6, .9, 1.9))
    assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()


def frustum(model, radius_end, low=.5, high=1.5):
    """A cone band between two rings, cut open along one line; the surface goes on to ``radius_end``."""
    radius = lambda z: 1. + (radius_end - 1.) * z / 2.
    a, b = ring(model, radius(low), low), ring(model, radius(high), high)
    seam = model.add_line(model.edges[a[0]].start, model.edges[b[0]].start)
    return a, b, seam, Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., radius_end, 2.)


@pytest.mark.parametrize("radius_end", [0., .4])
def test_a_cone_band_below_the_apex_keeps_the_box_of_its_edges(radius_end):
    from anygeometry._whole_face_reach import cone_apex_inside
    model = GeometryModel()
    a, b, _seam, cone = frustum(model, radius_end)
    rings = [[(freeze_edge(model, edge), True) for edge in edges] for edges in (a, b)]
    assert cone_apex_inside(cone, rings, 0.) is None                                    # two rings go round the axis
    if radius_end == 0.:
        assert np.allclose(cone_apex_inside(cone, rings[:1], 0.), (0, 0, 2))             # one ring: the cap above it
    sector = [[(EllipticArc((0, 0, 1), (.5, 0, 0), (0, .5, 0), 0., 3.), True), (LinePath((-.4949962, .0705600, 1), (.5, 0, 1)), True)]]
    assert cone_apex_inside(cone, sector, 0.) is None                                   # beside the axis


def test_the_partition_box_of_a_cone_holds_its_apex():
    model = GeometryModel()
    cone = cap(model)
    box = _certified_face_bound(model, cone, {use.edge for use in model.faces[cone].loop})
    assert box[2] <= 0. and box[5] >= 2.


@pytest.mark.parametrize("height, clear", [(1., False), (5., True)])
def test_the_strict_audit_sees_a_crossing_above_the_rim_of_a_cone(height, clear):
    model = GeometryModel()
    corner = model.add_points([(1., 0, 0), (0, 1., 0), (-1., 0, 0), (0, -1., 0)])
    middle = model.add_points([(a * .5 ** .5, b * .5 ** .5, 0) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    model.add_face([model.add_arc(corner[i], middle[i], corner[(i + 1) % 4]) for i in range(4)],
                   surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., 2.))
    plate(model, (-2, -2, height), (2, -2, height), (2, 2, height), (-2, 2, height))
    assert strict_audit(model).clean is clear


# ---------------------------------------------------------------------- the box of a submodel
def sheet(model, corner=(0., 0.), size=1.):
    return patch(model, shell(size=size, height=2., degree=2, count=3, corner=corner))


def test_a_box_around_the_top_of_a_curved_plate_is_refused():
    model = GeometryModel()
    face = sheet(model)
    plate(model, (.3, .3, .45), (.7, .3, .45), (.7, .7, .45), (.3, .7, .45))
    with pytest.raises(VolumeCutError, match=f"interior of face {face}, a NurbsSurface") as refused:
        plan_volume_cut(model, BoxVolume((.4, .4, .4), (.6, .6, .6)))
    assert refused.value.code == "VOLUME_SURFACE_UNSUPPORTED"


@pytest.mark.parametrize("turn", [0., .4])
@pytest.mark.parametrize("gap, kept", [(1e-6, True), (-1e-6, False)])
def test_a_box_near_the_top_of_a_curved_plate(turn, gap, kept):
    model = GeometryModel()
    sheet(model)                                                                         # its top is at z = 0.5
    flat = plate(model, (.3, .3, .55), (.7, .3, .55), (.7, .7, .55), (.3, .7, .55))
    c, s = math.cos(turn), math.sin(turn)
    volume = BoxVolume((-.1, -.1, 0.), (.1, .1, .1), ((c, -s, 0, .5), (s, c, 0, .5), (0, 0, 1, .5 + gap), (0, 0, 0, 1)))
    if kept:
        assert plan_volume_cut(model, volume).operand_faces == (flat,)
    else:
        with pytest.raises(VolumeCutError):
            plan_volume_cut(model, volume)


def coons(model, bulge):
    """A topology-backed patch between four curves over the unit square; ``bulge``: the height of each side's middle."""
    corner = model.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    middle = [(.5, 0), (1, .5), (.5, 1), (0, .5)]
    return model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) if not bulge[i] else model.add_arc(
        corner[i], model.add_point(*middle[i], bulge[i]), corner[(i + 1) % 4]) for i in range(4)], surface=CoonsSurface())


@pytest.mark.parametrize("bulge", [(.2, .2, .2, .2), (.2, 0, .2, 0), (.3, .1, 0, .2), (.2, -.2, .2, -.2)])
def test_the_box_of_a_patch_between_four_curves_holds_it(bulge):
    model = GeometryModel()
    face = coons(model, bulge)
    turned = BoxVolume((0, 0, 0), (1, 1, 1), ((.6, -.8, 0, 0), (.8, .6, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
    low, high = coons_extent(model, model.faces[face], turned.local)
    at = np.linspace(0., 1., 21)
    points = turned.local(np.array([model.face_support_point(face, u, v) for u in at for v in at]))
    assert np.all(points >= low) and np.all(points <= high)
    assert np.all(points.min(axis=0) - low < .25) and np.all(high - points.max(axis=0) < .25)


def test_a_box_above_a_patch_between_four_curves():
    model = GeometryModel()
    face = coons(model, (.2, .2, .2, .2))                                                # its middle is at z = 0.4
    top = float(model.face_support_point(face, .5, .5)[2])
    assert top > .39
    flat = plate(model, (.3, .3, .45), (.7, .3, .45), (.7, .7, .45), (.3, .7, .45))
    with pytest.raises(VolumeCutError, match=f"interior of face {face}"):
        plan_volume_cut(model, BoxVolume((.4, .4, .3), (.6, .6, .5)))
    assert plan_volume_cut(model, BoxVolume((.4, .4, .41), (.6, .6, .5))).operand_faces == (flat,)


def test_a_box_beside_a_pipe_shaped_patch_is_kept():
    model = GeometryModel()
    coons(model, (.2, 0, .2, 0))                                                         # straight one way
    flat = plate(model, (1.2, 1.2, 0), (2, 1.2, 0), (2, 2, 0), (1.2, 2, 0))
    assert plan_volume_cut(model, BoxVolume((1.1, 1.1, -.1), (2.1, 2.1, .1))).operand_faces == (flat,)


def test_a_box_around_the_apex_of_a_cone_is_refused():
    model = GeometryModel()
    cone = cap(model)
    plate(model, (-.5, -.5, 1.9), (.5, -.5, 1.9), (.5, .5, 1.9), (-.5, .5, 1.9))
    with pytest.raises(VolumeCutError, match=f"interior of face {cone}, a Cone"):
        plan_volume_cut(model, BoxVolume((-.1, -.1, 1.8), (.1, .1, 2.1)))


def test_a_leaning_cone_is_seen_in_the_frame_of_the_box():
    """Its rim leans, so that the world box of the rim holds the apex; the box of the submodel stands along the axis."""
    c = s = .5 ** .5
    model = GeometryModel()
    turn = np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)))                                  # its third column: the axis
    corner = model.add_points([tuple(map(float, turn @ p)) for p in ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0))])
    cone = model.add_face([model.add_curve(corner[i], corner[(i + 1) % 4], EllipticArc(
        (0, 0, 0), tuple(turn[:, 0]), tuple(turn[:, 1]), i * math.pi / 2, math.pi / 2)) for i in range(4)],
        surface=Cone((0, 0, 0), turn[:, 2], turn[:, 0], 1., 0., .5))
    matrix = tuple((*map(float, row), 0.) for row in turn) + ((0., 0., 0., 1.),)
    ends = [tuple(map(float, turn @ p)) for p in ((-.1, -.1, .45), (.1, -.1, .45), (.1, .1, .45), (-.1, .1, .45))]
    plate(model, *ends)
    with pytest.raises(VolumeCutError, match=f"interior of face {cone}, a Cone"):
        plan_volume_cut(model, BoxVolume((-.05, -.05, .4), (.05, .05, .6), matrix))


# ---------------------------------------------------------------------- the proof itself
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("size", [4., 12.])
def test_the_cells_of_a_shell_hold_its_points(size, weighted):
    weights = tuple(tuple(1. + .4 * ((i * j) % 3) for j in range(8)) for i in range(8)) if weighted else None
    surface = shell(size=size, degree=3, count=8, weights=weights)
    low, high = np.array((.13, .22)), np.array((.71, .9))
    body = nurbs_body(surface, [[(CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (tuple(low), tuple(high)))), True)]])
    points = surface.evaluate_many(low + (high - low) * np.random.default_rng(3).random((2000, 2)))
    cells = np.arange(len(body.points))
    for _ in range(4):
        first = body.halves(cells)
        cells = np.concatenate((first, first + 1))
        boxes = body.points[cells].min(axis=1) - body.error, body.points[cells].max(axis=1) + body.error
        assert np.all(np.any(np.all((points[:, None] >= boxes[0]) & (points[:, None] <= boxes[1]), axis=2), axis=1))
    assert body.error < 1e-10


def test_no_proof_for_things_that_meet():
    """Random plates through a random point of a shell are never proved apart, whatever the asked distance."""
    rng, surface = np.random.default_rng(7), shell(degree=3, count=7)
    edges = [[(CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (a, b))), True)
              for a, b in (((0., 0.), (1., 0.)), ((1., 0.), (1., 1.)), ((1., 1.), (0., 1.)), ((0., 1.), (0., 0.)))]]
    for _ in range(60):
        at = surface.evaluate(*rng.random(2))
        u, v = rng.normal(size=(2, 3)) * 10. ** rng.uniform(-3, 1)
        corner = [at - rng.random() * u - rng.random() * v]
        corner += [corner[0] + u, corner[0] + u + v, corner[0] + v]
        lines = [LinePath(tuple(corner[i]), tuple(corner[(i + 1) % 4])) for i in range(4)]
        assert not apart(nurbs_body(surface, edges), curves_body(lines, Plane(corner[0], u, v)), 0.)


def test_the_work_is_limited():
    model = GeometryModel()
    face = patch(model, shell())
    loops = [[(freeze_edge(model, use.edge), True) for use in model.faces[face].loop]]
    body, polls = nurbs_body(shell(), loops), []
    assert not apart(body, nurbs_body(shell(), loops), 0., lambda: polls.append(1))
    assert len(body.points) <= 4 * WORK_LIMIT and polls


def test_ordinary_faces_are_not_looked_at(monkeypatch):
    from anygeometry import _whole_face_reach as reach
    model = GeometryModel()
    deck(model, 0.)
    upright(model, -1.)
    model.extrude(ring(model, .5, 5.), (0, 0, 1))
    far_beam(model)
    monkeypatch.setattr(reach, "apart", lambda *_given: pytest.fail("a proof for faces that their edges enclose"))
    monkeypatch.setattr(reach, "curves_body", lambda *_given: pytest.fail("a hull for faces that their edges enclose"))
    assert {type(face.surface) for face in model.faces.values()} & {Cylinder, Plane, type(None)}
    assert plan_intersections(model, operands(model), policy=POLICY).arrangements
