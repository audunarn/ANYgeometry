"""A curved face can reach past its edges: contacts there are proved absent or refused, never left out without a word."""
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import (ConnectionIntent, GeometryModel, IntersectionBatchPolicy, OrientedEdge, apply_intersections,
                         plan_intersections, survey_intersections)
from anygeometry._whole_face_reach import (WORK_LIMIT, Body, _run, _turned, apart, clear, coons_body, coons_extent, curves_body,
                                           edges_body, face_body, flat_body, model_loops, nurbs_body)
from anygeometry.arrangement_geometry import BezierPath, LinePath, freeze_edge
from anygeometry.component_partition import _certified_face_bound
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.extrusions import BezierDirectrix, EllipseDirectrix
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.strict_audit import strict_audit
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, ExtrudedSurface, Plane, RuledSurface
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
    if other == "deck":
        # its cut closes in the bulge: it is made since the closed cuts (test_closed_rings_20261231.py); the survey is as before
        assert [len(item.cells) for item in plan_intersections(model, operands(model), policy=POLICY).arrangements] == [2, 2]
    else:
        with pytest.raises(GeometryError, match=INTERIOR + " together with other operands") as refused:
            plan_intersections(model, operands(model), policy=POLICY)
        assert f"face:{first}" in str(refused.value) and f"face:{second}" in str(refused.value)
    survey, flat = survey_intersections(model, operands(model), policy=POLICY), other in ("upright plate", "deck")
    # the lines with a flat plate are shown, for display only; the other pairs are refused
    assert [item.operands for item in (survey.approximate if flat else survey.refused)] == [(("face", first), ("face", second))]
    assert len(survey.undecided) == 1 and bool(survey.loose) is flat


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
    from anygeometry._whole_face_reach import beyond_edges
    model = GeometryModel()
    a, b, _seam, cone = frustum(model, radius_end)
    rings = [[(freeze_edge(model, edge), True) for edge in edges] for edges in (a, b)]
    assert beyond_edges(cone, rings, 0.) is None                                    # two rings go round the axis
    if radius_end == 0.:
        assert np.allclose(beyond_edges(cone, rings[:1], 0.)[1], (0, 0, 2))              # one ring: the cap above it
    sector = [[(EllipticArc((0, 0, 1), (.5, 0, 0), (0, .5, 0), 0., 3.), True), (LinePath((-.4949962, .0705600, 1), (.5, 0, 1)), True)]]
    assert beyond_edges(cone, sector, 0.) is None                                   # beside the axis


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


def test_a_box_far_from_its_own_origin_is_not_moved():
    """The largest error of a rotation that is let in moves the corners of this box by 0.4 m, but not its members."""
    model = GeometryModel()
    face = sheet(model)
    plate(model, (.45, .45, .49), (.55, .45, .49), (.55, .55, .49), (.45, .55, .49))
    volume = BoxVolume((.4, .4, 1e12 + .87), (.6, .6, 1e12 + .93),
                       ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1 + 4e-13, -1e12), (0, 0, 0, 1)))
    assert volume.classify((.5, .5, .5), 1e-6) != "outside"
    with pytest.raises(VolumeCutError, match=f"interior of face {face}"):
        plan_volume_cut(model, volume)


def test_the_box_of_a_patch_whose_sides_do_not_quite_meet_holds_it():
    at = np.linspace(0., 100., 3)
    up = np.array((0., 1., 0.))
    side = lambda x, y, z: np.stack(np.broadcast_arrays(x, y, z), axis=1)
    surface = CoonsSurface(bottom=side(at, 0., up), top=side(at, 100., up), left=side(0., at, up + 8e-9),
                           right=side(100., at, up + 8e-9))
    model = GeometryModel()
    edge = model.add_points([(0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 0)])
    face = model.add_face([model.add_line(edge[i], edge[(i + 1) % 4]) for i in range(4)])
    from types import SimpleNamespace
    stored = SimpleNamespace(surface=surface, corners=model.faces[face].corners)
    low, high = coons_extent(model, stored, lambda points: points)
    centre = surface.evaluate(.5, .5)
    assert centre[2] > 2. + 7e-9 and np.all(low <= centre) and np.all(centre <= high)


def test_a_box_above_a_patch_with_nurbs_sides_is_kept():
    model = GeometryModel()
    profile = [NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((x, 0., 0.), (x, .5, 1.), (x, 1., 0.))) for x in (0., 5.)]
    a, b, c, d = model.add_points(((0., 0., 0.), (0., 1., 0.), (5., 1., 0.), (5., 0., 0.)))
    model.add_face([model.add_curve(a, b, profile[0]), model.add_line(b, c), model.add_curve(d, c, profile[1]),
                    model.add_line(d, a)], surface=CoonsSurface())
    flat = plate(model, (2.2, .45, 1.3), (2.8, .45, 1.3), (2.8, .55, 1.3), (2.2, .55, 1.3))
    assert plan_volume_cut(model, BoxVolume((2, .4, 1.2), (3, .6, 1.4))).operand_faces == (flat,)


def cone_band(model, at=0.):
    """A quarter of a cone between a half and a quarter of its height; the apex, at height 2, is not part of it."""
    arcs = [EllipticArc((at, 0, z), (r, 0, 0), (0, r, 0), 0., math.pi / 2) for z, r in ((1., .5), (1.5, .25))]
    corner = model.add_points([(at + .5, 0, 1), (at, .5, 1), (at, .25, 1.5), (at + .25, 0, 1.5)])
    return model.add_face([model.add_curve(corner[0], corner[1], arcs[0]), model.add_line(corner[1], corner[2]),
                           model.add_curve(corner[3], corner[2], arcs[1]), model.add_line(corner[3], corner[0])],
                          surface=Cone((at, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., 2.))


@pytest.mark.parametrize("at", [0., 1e6])
def test_a_box_around_the_missing_apex_of_a_cone_band_is_kept(at):
    model = GeometryModel()
    cone_band(model, at)
    flat = plate(model, (at - .05, -.05, 2), (at + .05, -.05, 2), (at + .05, .05, 2), (at - .05, .05, 2))
    assert plan_volume_cut(model, BoxVolume((at - .1, -.1, 1.9), (at + .1, .1, 2.1))).operand_faces == (flat,)


def test_a_shell_at_the_apex_of_a_leaning_cone_is_refused():
    """The box of the rim holds the apex, so the planner asks for no proof of the cone alone; the hull of the rim does not."""
    model = GeometryModel()
    axis, across, round_ = (.6, 0, .8), (.8, 0, -.6), (0, 1, 0)
    rim = [EllipticArc((0, 0, 0), across, tuple(np.cross(axis, across)), i * math.pi / 2, math.pi / 2) for i in range(4)]
    corner = model.add_points([tuple(map(float, arc.evaluate(0.))) for arc in rim])
    cone = model.add_face([model.add_curve(corner[i], corner[(i + 1) % 4], rim[i]) for i in range(4)],
                          surface=Cone((0, 0, 0), axis, across, 1., 0., .625))
    grid = [[(1.375 if (i, j) != (1, 1) else 1.375 - 4., -.5 + .5 * i, 0. + .5 * j) for j in range(3)] for i in range(3)]
    face = patch(model, NurbsSurface(2, 2, knots(2, 3), knots(2, 3), tuple(map(tuple, grid))))
    far_beam(model)
    with pytest.raises(GeometryError, match=INTERIOR) as refused:
        plan_intersections(model, operands(model), policy=POLICY)
    assert f"face:{cone}" in str(refused.value) and f"face:{face}" in str(refused.value)


def rational_ring(model, part=False):
    """The unit circle as four rational quarters; ``part``: each is the first half of a curve that goes there and back."""
    points, w = [(1., 0., 0.), (0., 1., 0.), (-1., 0., 0.), (0., -1., 0.)], .5 ** .5
    corner, edges = model.add_points(points), []
    for i in range(4):
        a, b = np.array(points[i]), np.array(points[(i + 1) % 4])
        controls, weights = [tuple(p) for p in (a, a + b, b, a + b, a)], (1., w, 1., w, 1.)
        edges.append(model.add_curve(corner[i], corner[(i + 1) % 4], NurbsCurve(
            2, (0., 0., 0., .5, .5, 1., 1., 1.), tuple(controls), weights, (0., .5)) if part else NurbsCurve(
            2, (0., 0., 0., 1., 1., 1.), tuple(controls[:3]), weights[:3])))
    return edges


@pytest.mark.parametrize("part", [False, True])
def test_a_plate_through_a_cone_with_a_rational_rim_is_refused(part):
    model = GeometryModel()
    face = model.add_face(rational_ring(model, part), surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., 2.))
    deck(model, 1.)
    with pytest.raises(GeometryError, match=INTERIOR):
        plan_intersections(model, operands(model), policy=POLICY)
    box = _certified_face_bound(model, face, {use.edge for use in model.faces[face].loop})
    assert box[5] >= 2.


def test_a_box_at_the_apex_of_a_small_cone_far_away_is_refused():
    model = GeometryModel()
    at, r = 2. ** 40, 2. ** -10
    corner = model.add_points([(at, r, 0), (at, 0, r), (at, -r, 0), (at, 0, -r)])
    model.add_face([model.add_curve(corner[i], corner[(i + 1) % 4], EllipticArc((at, 0, 0), (0, r, 0), (0, 0, r),
                                                                             i * math.pi / 2, math.pi / 2)) for i in range(4)],
                   surface=Cone((at, 0, 0), (1, 0, 0), (0, 1, 0), r, 0., 2 * r))
    end, h = at + 2 * r, 2. ** -12
    plate(model, (end, -h / 2, -h / 2), (end, h / 2, -h / 2), (end, h / 2, h / 2), (end, -h / 2, h / 2))
    with pytest.raises(VolumeCutError, match="a Cone"):
        plan_volume_cut(model, BoxVolume((end - h, -h, -h), (end + h, h, h)))


def test_the_hull_of_an_arc_counts_what_cancels_in_it():
    arc = EllipticArc((-1e16, 0, 1), (1e16, 0, 0), (0, 1e8, 0), 0., 1e-8)
    assert curves_body([arc]).error > .125                       # its middle is at x = -0.125; all corners round to x = 0


def test_a_box_at_the_ridge_of_a_ruled_roof_is_refused():
    model = GeometryModel()
    points, a, b = [(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)], (.25, .5, 2.), (.75, .5, 2.)
    corner = model.add_points(points)
    face = model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)],
                          surface=RuledSurface(np.array(points + points[:1]), np.array([a, b, b, a, a])))
    plate(model, (.45, .4, 1.95), (.55, .4, 1.95), (.55, .6, 1.95), (.45, .6, 1.95))
    with pytest.raises(VolumeCutError, match=f"interior of face {face}, a RuledSurface"):
        plan_volume_cut(model, BoxVolume((.4, .4, 1.9), (.6, .6, 2.1)))


def test_a_box_at_the_side_of_a_ruled_pipe_with_one_rim_is_refused():
    model = GeometryModel()
    points = [(0., 0., 0.), (4., 0., 0.), (4., 4., 0.), (0., 4., 0.)]
    corner, rail = model.add_points(points), np.array(points + points[:1])
    face = model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)],
                          surface=RuledSurface(rail, rail + (0, 0, 2.)))
    plate(model, (1.9, -.1, 1), (2.1, -.1, 1), (2.1, .1, 1), (1.9, .1, 1))
    with pytest.raises(VolumeCutError, match=f"interior of face {face}, a RuledSurface"):
        plan_volume_cut(model, BoxVolume((1.8, -.2, .8), (2.2, .2, 1.2)))


def test_the_apex_of_a_cone_is_exact():
    from anygeometry._whole_face_reach import beyond_edges
    cone = Cone((0, 0, -9855665.75405096), (0, 0, 1), (1, 0, 0), 463630.5572984652, 183412.3714305048, 5956761.767847107)
    r = .04704203348
    rim = [(EllipticArc((0, 0, -1), (r, 0, 0), (0, r, 0), i * math.pi / 2, math.pi / 2), True) for i in range(4)]
    assert beyond_edges(cone, [rim], 0.)[1][2] == pytest.approx(2.3120554376e-9, rel=1e-6)


def test_the_cut_allows_for_a_rim_off_its_cone():
    """The rim may lie off the cone by the surface tolerance; a box that starts nearer than that to it is refused."""
    from anygeometry.tolerance import TolerancePolicy
    model = GeometryModel(tolerance=TolerancePolicy(length=1e-8, surface_residual=1e-6))
    r = .9999992
    cone = model.add_face(ring(model, r, 0.), surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., 2.))
    out, down = (np.array(way) / (4 + r * r) ** .5 for way in ((2., 0, r), (r, 0, -2.)))
    turn = np.stack((out, np.cross(down, out), down), axis=1)
    matrix = (*((*map(float, turn[i]), float((.75, 0, .5)[i])) for i in range(3)), (0., 0., 0., 1.))
    ends = [tuple(map(float, np.array((.75, 0, .5)) + .01 * out + a * turn[:, 1] + b * down))
            for a, b in ((-.001, -.001), (.001, -.001), (.001, .001), (-.001, .001))]
    plate(model, *ends)
    with pytest.raises(VolumeCutError, match=f"interior of face {cone}, a Cone"):
        plan_volume_cut(model, BoxVolume((-1e-7, -.002, -.002), (.02, .002, .002), matrix))


def test_a_box_at_a_ruled_surface_that_meets_itself_is_refused():
    model = GeometryModel()
    rim = np.array([(.125, 0, 1), (0, .125, 1), (-.125, 0, 1), (0, -.125, 1), (.125, 0, 1)])
    along = np.arange(5)[:, None] / 16
    corner = model.add_points([tuple(map(float, point)) for point in rim[:4]])
    face = model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)],
                          surface=RuledSurface((-1 + along) * rim, (2 + along) * rim))
    at = model.faces[face].surface.evaluate(3 / 8, 11 / 32)
    assert at[2] < .3
    x, y, z = map(float, at)
    plate(model, (x - .01, y - .01, z), (x + .01, y - .01, z), (x + .01, y + .01, z), (x - .01, y + .01, z))
    with pytest.raises(VolumeCutError, match=f"interior of face {face}, a RuledSurface"):
        plan_volume_cut(model, BoxVolume((x - .02, y - .02, z - .02), (x + .02, y + .02, z + .02)))


@pytest.mark.parametrize("lift", [0., -1., .3])
def test_a_box_beside_the_trim_of_an_open_ruled_surface_is_kept(lift):
    """A curtain along three sides of a square (its lines are parallel), one of two heights, and a slightly twisted panel."""
    model = GeometryModel()
    if lift > 0:
        rail = np.array([(0., 0., 0.), (1., 0., 0.), (2., .2, 0.), (3., .5, 0.)])
        surface, box = RuledSurface(rail, rail * (1, .5, 1) + (0, lift, 1.)), ((2.7, -1, -1), (3.2, 1, 1.5))
    else:
        rail = np.array([(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)])
        surface, box = RuledSurface(rail, rail + np.outer((1., 1., 1. - lift / 10, 1. - lift / 10), (0, 0, 1.))), ((0, .9, -.1), (1.1, 1.1, 1.1))
    corner = model.add_points([tuple(map(float, surface.evaluate(u, v))) for u, v in ((.05, 0.), (.3, 0.), (.3, 1.), (.05, 1.))])
    model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)], surface=surface)
    low, high = map(np.array, box)
    middle = (low + high) / 2
    flat = plate(model, *(tuple(map(float, middle + (a, 0, b))) for a, b in ((-.05, -.05), (.05, -.05), (.05, .05), (-.05, .05))))
    assert plan_volume_cut(model, BoxVolume(*box)).operand_faces == (flat,)


def test_the_apex_past_the_stored_height_of_a_cone_counts():
    model = GeometryModel()
    cone = model.add_face(ring(model, 1., 0.), surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., .5, 1.))
    box = _certified_face_bound(model, cone, {use.edge for use in model.faces[cone].loop})
    assert box[5] >= 2.
    plate(model, (-.1, -.1, 1.9), (.1, -.1, 1.9), (.1, .1, 1.9), (-.1, .1, 1.9))
    with pytest.raises(VolumeCutError, match=f"interior of face {cone}, a Cone"):
        plan_volume_cut(model, BoxVolume((-.2, -.2, 1.8), (.2, .2, 2.1)))


@pytest.mark.parametrize("at", [0., 20.])
def test_a_cone_band_with_a_reversed_arc_is_planned_anywhere(at):
    model = GeometryModel()
    arcs = [EllipticArc((at, 0, z), (r, 0, 0), (0, r, 0), 0., math.pi / 2) for z, r in ((1., .5), (1.5, .25))]
    back = EllipticArc((at, 0, 1.5), (.25, 0, 0), (0, .25, 0), math.pi / 2, -math.pi / 2, reversal_of=arcs[1])
    corner = model.add_points([(at + .5, 0, 1), (at, .5, 1), (at, .25, 1.5), (at + .25, 0, 1.5)])
    model.add_face([model.add_curve(corner[0], corner[1], arcs[0]), model.add_line(corner[1], corner[2]),
                    model.add_curve(corner[2], corner[3], back), model.add_line(corner[3], corner[0])],
                   surface=Cone((at, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., 2.))
    plate(model, (at + 5, 0, 0), (at + 6, 0, 0), (at + 6, 1, 0), (at + 5, 1, 0))
    beam(model, (at + 20, 0, 0), (at + 24, 0, 0))
    assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()


def test_a_box_beyond_the_trim_of_an_open_ruled_surface_is_kept():
    model = GeometryModel()
    surface = RuledSurface(np.array([(0., 0., 0.), (1., 0., 0.)]), np.array([(0., 1., 0.), (1e-7, 1., 0.)]))
    corner = model.add_points([tuple(map(float, surface.evaluate(u, v))) for u, v in ((.1, .2), (.9, .2), (.9, .4), (.1, .4))])
    model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)], surface=surface)
    flat = plate(model, (-.1, .95, 0), (.1, .95, 0), (.1, 1.05, 0), (-.1, 1.05, 0))
    assert plan_volume_cut(model, BoxVolume((-.2, .9, -.1), (.2, 1.1, .1))).operand_faces == (flat,)


def test_shells_of_many_pieces_are_proved_apart():
    loops = lambda surface: [[(CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), ends)), True) for ends in (
        ((0., 0.), (1., 0.)), ((1., 0.), (1., 1.)), ((1., 1.), (0., 1.)), ((0., 1.), (0., 0.)))]]
    canopy = lambda up: NurbsSurface(2, 2, knots(2, 60), knots(2, 60), tuple(tuple(
        (4 * i / 59, 4 * j / 59, up + 2 * i * (59 - i) * j * (59 - j) / 29.5 ** 4) for j in range(60)) for i in range(60)))
    small = shell(size=.1, degree=2, count=60, height=0., up=.5, corner=(.45, .45))
    for surfaces in ((shell(size=1., degree=2, count=60, height=1.), small),
                     (canopy(0.), canopy(.06))):
        bodies = [nurbs_body(surface, loops(surface)) for surface in surfaces]
        assert apart(*bodies, 0.) and apart(*bodies[::-1], 0.)


def test_a_shell_does_not_keep_the_pieces_of_all_its_neighbours():
    surface = shell(degree=2, count=3)
    body = nurbs_body(surface, [[(CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), ends)), True) for ends in (
        ((0., 0.), (1., 0.)), ((1., 0.), (1., 1.)), ((1., 1.), (0., 1.)), ((0., 1.), (0., 0.)))]])
    begin = body.error
    for u in np.linspace(.05, .95, 24):
        for v in np.linspace(.05, .95, 24):
            x, y, z = surface.evaluate(u, v)
            assert apart(body, Body([[(x + a, y + b, z + 2e-3) for a in (0, 1e-3) for b in (0, 1e-3)]]), 0.)
    assert len(body.points) < 3 * 4096 and body.error < 100 * begin


def test_a_box_at_the_tip_of_a_ruled_surface_is_refused():
    model = GeometryModel()
    points = [(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)]
    corner = model.add_points(points)
    face = model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)],
                          surface=RuledSurface(np.array(points + points[:1]), np.array([(.25, .25, 2.)] * 5)))
    plate(model, (.2, .2, 1.9), (.3, .2, 1.9), (.3, .3, 1.9), (.2, .3, 1.9))
    with pytest.raises(VolumeCutError, match=f"interior of face {face}, a RuledSurface"):
        plan_volume_cut(model, BoxVolume((.1, .1, 1.8), (.4, .4, 2.1)))


def test_the_turn_of_a_cone_band_does_not_depend_on_its_station():
    from anygeometry._whole_face_reach import beyond_edges
    at, r = 2. ** 40, 2. ** -9
    arcs = [EllipticArc((at + x, 0, 0), (0, q, 0), (0, 0, q), 0., math.pi / 2) for x, q in ((0., r), (1 / 16, r / 2))]
    loop = [(arcs[0], True), (LinePath((at, 0, r), (at + 1 / 16, 0, r / 2)), True), (arcs[1], False),
            (LinePath((at + 1 / 16, r / 2, 0), (at, r, 0)), True)]
    assert beyond_edges(Cone((at, 0, 0), (1, 0, 0), (0, 1, 0), r, 0., 1 / 8), [loop], 0., boxed=False) is None


@pytest.mark.parametrize("at", [0., 1e7])
def test_a_box_near_a_shell_far_from_the_origin_is_kept(at):
    model = GeometryModel()
    patch(model, shell(size=1., height=2., degree=2, count=3, corner=(at, 0.)))
    flat = plate(model, (at + .3, .3, .65), (at + .7, .3, .65), (at + .7, .7, .65), (at + .3, .7, .65))
    assert plan_volume_cut(model, BoxVolume((at + .2, .2, .6), (at + .8, .8, .7))).operand_faces == (flat,)


def test_earlier_proofs_take_nothing_from_later_ones():
    loops = lambda surface: [[(CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), ends)), True) for ends in (
        ((0., 0.), (1., 0.)), ((1., 0.), (1., 1.)), ((1., 1.), (0., 1.)), ((0., 1.), (0., 0.)))]]
    first, second = (nurbs_body(surface, loops(surface)) for surface in (
        shell(degree=2, count=38, height=0.), shell(degree=2, count=38, height=0., up=.5)))
    assert apart(first, second, 0.)
    first.halves(np.arange(len(first.points)))
    second.halves(np.arange(len(second.points)))
    assert apart(first, second, 0.)


@pytest.mark.parametrize("rational", [False, True])
def test_a_plate_inside_a_hollow_cone_is_still_planned(rational):
    model = GeometryModel()
    if rational:
        model.add_face(rational_ring(model), surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., 2.))
    else:
        cap(model)
    plate(model, (-.3, -.3, 1.), (.3, -.3, 1.), (.3, .3, 1.), (-.3, .3, 1.))          # the cone has radius 0.5 there
    far_beam(model)
    assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()


# ---------------------------------------------------------------------- the proof itself
def test_the_error_of_a_shell_counts_the_controls_that_are_cut_off():
    """Large controls cancel in the piece that is looked at; their rounding does not."""
    high, side = (1e13, -3e13, 9e13), (256., 0., 0., 0., 0., 0., 256.)
    surface = NurbsSurface(2, 2, knots(2, 3), (0., 0., 0., .25, .25, .75, .75, 1., 1., 1.), tuple(tuple(
        (5000. * i, j / 6, high[i] + side[j]) for j in range(7)) for i in range(3)), u_range=(.25 - 2. ** -20, .25 + 2. ** -20))
    ends = ((0., 0.), (1., 0.)), ((1., 0.), (1., 1.)), ((1., 1.), (0., 1.)), ((0., 1.), (0., 0.))
    body = nurbs_body(surface, [[(CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), pair)), True) for pair in ends]])
    assert body.error > 1e-3
    from fractions import Fraction
    u = Fraction(1, 4)
    assert sum(w * Fraction(z) for w, z in zip(((1 - u) ** 2, 2 * u * (1 - u), u ** 2), high)) == 0    # the true height
    cell = body.points.reshape(-1, 3)
    assert cell[:, 2].min() - body.error <= 0. <= cell[:, 2].max() + body.error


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


# ---------------------------------------------------------------------- a rim that goes round without its partner
def ellipse(sweep=math.tau):
    return ExtrudedSurface(EllipseDirectrix((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., sweep), (0, 0, 2.))


ROUND = {
    "cylinder": (lambda: Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2.), 0.),
    "extruded ellipse": (ellipse, 0.),
    "extruded half ellipse": (lambda: ellipse(math.pi), 0.),
    "cone between its rim and its base": (lambda: Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., .5, 2.), 2.),
}


def one_rim(model, name, arc=None):
    make, z = ROUND[name]
    return model.add_face(ring(model, .5 if z else 1., z) if arc is None else arc, surface=make())


def wall(model):
    """A small plate through the wall half way up, clear of the rim."""
    return plate(model, (.5, 0, .9), (1.2, 0, .9), (1.2, 0, 1.1), (.5, 0, 1.1))


@pytest.mark.parametrize("name", ROUND)
@pytest.mark.parametrize("other", ["plate", "beam", "shell"])
def test_the_wall_above_a_single_rim_is_not_missed(name, other):
    model = GeometryModel()
    face = one_rim(model, name)
    second = ("face", {"plate": wall, "beam": lambda model: beam(model, (.2, .1, 1), (3, .1, 1.1)),
                       "shell": lambda model: patch(model, shell(size=1., height=.4, up=1., corner=(.5, -.5)))}[other](model))
    if other == "beam":
        second = "member", second[1]
    with pytest.raises(GeometryError, match=INTERIOR):
        plan_intersections(model, operands(model), policy=POLICY)
    listed = {frozenset(item.operands) for item in survey_intersections(model, operands(model), policy=POLICY).refused}
    assert frozenset((("face", face), second)) in listed


@pytest.mark.parametrize("name", ROUND)
def test_a_neighbour_clear_of_the_wall_above_a_single_rim_is_planned(name):
    model = GeometryModel()
    one_rim(model, name)
    plate(model, (1.01, 0, .5), (2, 0, .5), (2, 0, 1.5), (1.01, 0, 1.5))
    far_beam(model)
    assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
    assert survey_intersections(model, operands(model), policy=POLICY).refused == ()


def test_a_plate_that_misses_a_single_rim_but_meets_its_box_is_refused():
    """The kernel calls every place on such an extruded face outside, so the caller's own pair finds nothing."""
    model = GeometryModel()
    one_rim(model, "extruded ellipse")
    plate(model, (.5, -.1, 1.), (3, -.1, -.25), (3, .1, -.25), (.5, .1, 1.))
    with pytest.raises(GeometryError, match=INTERIOR):
        plan_intersections(model, operands(model), policy=POLICY)
    assert survey_intersections(model, operands(model), policy=POLICY).refused


def test_a_closed_spline_profile_with_a_single_rim_is_held_whole():
    model = GeometryModel()
    controls = ((0., 0., 0.), (3., -1., 0.), (3., 4., 0.), (-3., 4., 0.), (-3., -1., 0.), (1e-9, 0., 0.))
    profile = BezierDirectrix(controls)
    path = [BezierPath(controls).subcurve(i / 4, (i + 1) / 4).controls for i in range(4)]
    corner = model.add_points([tuple(map(float, part[0])) for part in path])
    model.add_face([model.add_spline(corner[i], model.add_points([tuple(map(float, point)) for point in part[1:-1]]),
                                     corner[(i + 1) % 4]) for i, part in enumerate(path)],
                   surface=ExtrudedSurface(profile, (0, 0, 2.)))
    x, y, _z = map(float, profile.point(.3))
    plate(model, (x - .1, y, .9), (x + .1, y, .9), (x + .1, y, 1.1), (x - .1, y, 1.1))
    far_beam(model)
    with pytest.raises(GeometryError, match=INTERIOR):
        plan_intersections(model, operands(model), policy=POLICY)


@pytest.mark.parametrize("name", ROUND)
def test_a_box_at_the_wall_above_a_single_rim_is_refused(name):
    model = GeometryModel()
    face = one_rim(model, name)
    x = .75 if "cone" in name else 1.
    plate(model, (x - .05, -.05, 1), (x + .05, -.05, 1), (x + .05, .05, 1), (x - .05, .05, 1))
    with pytest.raises(VolumeCutError, match=f"interior of face {face}, a "):
        plan_volume_cut(model, BoxVolume((x - .1, -.1, .9), (x + .1, .1, 1.1)))


def arcs(model, r, z):
    """The audit does not know the exact ellipses of ``ring``."""
    corner = model.add_points([(r, 0, z), (0, r, z), (-r, 0, z), (0, -r, z)])
    middle = model.add_points([(a * r * .5 ** .5, b * r * .5 ** .5, z) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    return [model.add_arc(corner[i], middle[i], corner[(i + 1) % 4]) for i in range(4)]


@pytest.mark.parametrize("name", ["cylinder", "cone between its rim and its base"])
def test_the_partition_sees_the_wall_above_a_single_rim(name):
    model = GeometryModel()
    face = one_rim(model, name, arcs(model, *((.5, 2.) if "cone" in name else (1., 0.))))
    box = _certified_face_bound(model, face, {use.edge for use in model.faces[face].loop})
    assert box[2] <= 0. and box[5] >= 2.


@pytest.mark.parametrize("name", [*ROUND, "cap"])
@pytest.mark.parametrize("other, clear", [
    (wall, False), (lambda model: beam(model, (.2, .1, 1), (3, .1, 1.1)), False),
    (lambda model: beam(model, (.5, 0, 1.2), (3, 0, -.25)), False),
    (lambda model: plate(model, (1.01, 0, .5), (2, 0, .5), (2, 0, 1.5), (1.01, 0, 1.5)), True),
    (lambda model: beam(model, (1.01, 0, .5), (1.01, .1, 1.5)), True)])
def test_the_strict_audit_sees_the_wall_above_a_single_rim(name, other, clear):
    model = GeometryModel()
    if name == "cap":
        model.add_face(arcs(model, 1., 0.), surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., 2.))
    else:
        one_rim(model, name, arcs(model, *((.5, 2.) if "cone" in name else (1., 0.))))
    other(model)
    assert strict_audit(model).clean is clear


@pytest.mark.parametrize("name", ROUND)
def test_a_beam_whose_box_meets_that_of_a_tilted_single_rim_is_refused(name):
    model = GeometryModel()
    surface = ROUND[name][0]()
    if "cone" in name:
        one_rim(model, name)
        beam(model, (.5, .1, 2.), (.75, .3, .5))
    else:                                               # the rim is lowest where the beam lies on the wall
        axes = (0, 0, .4), (1, 0, -5 / 13), (0, 1, 0)
        rim = [EllipticArc(*axes, i * math.pi / 2, math.pi / 2) for i in range(4)]
        corner = model.add_points([tuple(map(float, arc.evaluate(0.))) for arc in rim])
        model.add_face([model.add_curve(corner[i], corner[(i + 1) % 4], arc) for i, arc in enumerate(rim)], surface=surface)
        beam(model, (12 / 13, 5 / 13, .30), (12 / 13, 5 / 13, .95))
    with pytest.raises(GeometryError):
        plan_intersections(model, operands(model), policy=POLICY)
    assert survey_intersections(model, operands(model), policy=POLICY).refused


def test_the_base_of_a_very_long_cone_is_not_dropped():
    from anygeometry._whole_face_reach import beyond_edges
    height = 2e14
    rim = [EllipticArc((0, 0, height), (.5, 0, 0), (0, .5, 0), i * math.pi / 2, math.pi / 2) for i in range(4)]
    ends, _tip = beyond_edges(Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., .5, height), [[(arc, True) for arc in rim]], 1e-9)
    assert min(end.bounds()[0][2] for end in ends) <= 0.


@pytest.mark.parametrize("name", ["cylinder", "extruded ellipse", "extruded half ellipse"])
@pytest.mark.parametrize("low, high", [(0., 2.), (.5, 1.5), (-1., 5.)])
def test_the_edges_of_an_ordinary_pipe_enclose_it(name, low, high):
    """In four panels, with a seam, or between two rims, whatever the sense of the rims; one rim alone does not."""
    from anygeometry._whole_face_reach import beyond_edges
    model, surface = GeometryModel(), ROUND[name][0]()
    a, b = ([freeze_edge(model, edge) for edge in ring(model, 1., z)] for z in (low, high))
    up = [LinePath(tuple(one.evaluate(0.)), tuple(two.evaluate(0.))) for one, two in zip(a, b)]
    panels = [[(a[i], True), (up[(i + 1) % 4], True), (b[i], False), (up[i], False)] for i in range(4)]
    half = [*((curve, True) for curve in a[:2]), (up[2], True), *((curve, False) for curve in b[1::-1]), (up[0], False)]
    seam = [*((curve, True) for curve in a), (up[0], True), *((curve, False) for curve in b[::-1]), (up[0], False)]
    rims = [[(curve, True) for curve in rim] for rim in (a, b)]
    for loops in (*([panel] for panel in panels), [half], [seam], [seam, panels[0]], rims,
                  [rims[0], [(curve, False) for curve in b[::-1]]]):
        assert beyond_edges(surface, loops, 1e-9, boxed=False) is None
    assert beyond_edges(surface, rims[:1], 1e-9) is not None


@pytest.mark.parametrize("gap, height, at", [(1e-9, 2., 0.), (0., 2e-6, 1e9), (0., 1e-5, 2. ** 34)])
def test_a_ruled_pipe_with_a_seam_or_far_away_is_judged_whole(gap, height, at):
    model = GeometryModel()
    points = [(at, 0., 0.), (at + 4., 0., 0.), (at + 4., 4., 0.), (at, 4., 0.)]
    corner, rail = model.add_points(points), np.array([*points, (at, gap, 0.)])
    face = model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)],
                          surface=RuledSurface(rail, rail + (0, 0, height)))
    middle = height / 2
    plate(model, (at + 1.9, -.1, middle), (at + 2.1, -.1, middle), (at + 2.1, .1, middle), (at + 1.9, .1, middle))
    with pytest.raises(VolumeCutError, match=f"interior of face {face}, a RuledSurface"):
        plan_volume_cut(model, BoxVolume((at + 1.8, -.2, .6 * middle), (at + 2.2, .2, 1.4 * middle)))


@pytest.mark.parametrize("tapered", [False, True])
def test_a_box_beside_a_panel_on_one_side_of_a_ruled_pipe_is_kept(tapered):
    model = GeometryModel()
    rail = np.array([(0., 0., 0.), (4., 0., 0.), (4., 4., 0.), (0., 4., 0.), (0., 0., 0.)])
    corner = model.add_points([(1, 0, 0), (3, 0, 0), (3, 0, 1), (1, 0, 1)])
    model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)],
                   surface=RuledSurface(rail, rail + np.outer((4, 4, 5, 5, 4) if tapered else (4,) * 5, (0, 0, 1.))))
    flat = plate(model, (1.9, -.1, 2), (2.1, -.1, 2), (2.1, .1, 2), (1.9, .1, 2))
    assert plan_volume_cut(model, BoxVolume((1.8, -.2, 1.8), (2.2, .2, 2.2))).operand_faces == (flat,)


CHANNEL = [(0., 0., 0.), (8., 0., 0.), (8., 8., 0.), (7., 8., 0.), (7., 1., 0.), (1., 1., 0.), (1., 8., 0.), (0., 8., 0.),
           (0., 0., 0.)]


@pytest.mark.parametrize("start", range(3, 7))          # the model does not build the face from the other starts
def test_a_panel_on_one_side_of_a_channel_section_is_held_by_its_edges(start):
    model = GeometryModel()
    rail = np.array(CHANNEL[start:-1] + CHANNEL[:start + 1])
    corner = model.add_points([(2, 0, 0), (6, 0, 0), (6, 0, 1), (2, 0, 1)])
    model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)],
                   surface=RuledSurface(rail, rail + (0, 0, 4.)))
    flat = plate(model, (3.9, -.1, 2), (4.1, -.1, 2), (4.1, .1, 2), (3.9, .1, 2))
    assert strict_audit(model).clean
    assert plan_volume_cut(model, BoxVolume((3.8, -.2, 1.8), (4.2, .2, 2.2))).operand_faces == (flat,)


def straight(*points):
    """A closed loop of straight edges."""
    return [(LinePath(tuple(map(float, a)), tuple(map(float, b))), True) for a, b in zip(points, points[1:] + points[:1])]


@pytest.mark.parametrize("start", range(8))
def test_what_encloses_a_face_on_a_channel_section_does_not_depend_on_its_start(start):
    from anygeometry._whole_face_reach import beyond_edges, ruled_body
    rail = np.array(CHANNEL[start:-1] + CHANNEL[:start + 1])
    surface = RuledSurface(rail, rail + (0, 0, 4.))
    rim = lambda z: straight(*((x, y, z) for x, y, _z in CHANNEL[:-1]))
    panel = straight((2, 0, 0), (6, 0, 0), (6, 0, 1), (2, 0, 1))
    outer = straight((0, 0, 0), (8, 0, 0), (8, 8, 0), (8, 8, 1), (8, 0, 1), (0, 0, 1), (0, 8, 1), (0, 8, 0))
    for loops, whole in (([panel], False), ([outer], False), ([rim(0.), rim(1.)], False), ([rim(1.)], True)):
        assert (beyond_edges(surface, loops, 1e-9, boxed=False) is not None) is whole
        assert (ruled_body(surface, loops, 1e-9) is not None) is whole


@pytest.mark.parametrize("at", [0., 2. ** 34])
@pytest.mark.parametrize("across", [0, 2])
def test_a_very_low_ruled_wall_with_a_single_rim_is_not_taken_for_flat(at, across):
    from anygeometry._whole_face_reach import ruled_body
    step, rail = 2. ** -18, np.roll(np.array([(0., 0., 0.), (4., 0., 0.), (4., 4., 0.), (0., 4., 0.), (0., 0., 0.)]), across, axis=1)
    line = np.roll((0., 0., step), across)
    rail = rail + at * (line > 0)
    surface = RuledSurface(rail, rail + 4 * line)
    body = ruled_body(surface, [straight(*(rail + 2 * line)[:-1].tolist())], 1e-9)
    assert body is not None and np.all(body.box[1] - body.box[0] >= np.max(rail, axis=0) - np.min(rail, axis=0) + 4 * line)
    assert ruled_body(surface, [straight(*(rail + k * line)[:-1].tolist()) for k in (1, 3)], 1e-9) is None


def test_a_shell_that_hangs_into_a_wall_with_a_single_rim_is_seen_by_all():
    model = GeometryModel()
    wall_face = one_rim(model, "cylinder", arcs(model, 1., 0.))
    hanging = patch(model, shell(size=1., height=-2., up=3., corner=(.5, -.5)))
    assert float(shell(size=1., height=-2., up=3., corner=(.5, -.5)).evaluate(.5, .5)[2]) < 2.
    with pytest.raises(GeometryError):
        plan_intersections(model, operands(model), policy=POLICY)
    (found,) = survey_intersections(model, operands(model), policy=POLICY).refused
    assert set(found.operands) == {("face", wall_face), ("face", hanging)}
    assert not strict_audit(model).clean
    assert not clear(model, (("face", wall_face), ("face", hanging)), 1e-9)


@pytest.mark.parametrize("at", [0., 2. ** 34])
@pytest.mark.parametrize("split", [(), (0,), (1,), (2,), (3,), (0, 2), (1, 3)])
def test_a_box_just_above_a_warped_plate_with_straight_sides_is_kept(at, split):
    """Such a plate lies in the hull of its corners: no enclosure with a margin of its own, also far from the origin.
    Between two opposite sides of one line each it does so when the other two consist of several."""
    model = GeometryModel()
    places = [(at, 0, 0), (at + 2, 0, 0), (at + 2, 2, 1), (at, 2, 0)]
    corner, sides, starts = model.add_points(places), [], []
    for i in range(4):
        middle = model.add_points([tuple(np.mean((places[i], places[(i + 1) % 4]), axis=0))]) if i in split else []
        run = [corner[i], *middle, corner[(i + 1) % 4]]
        starts.append(len(sides))
        sides += [model.add_line(a, b) for a, b in zip(run, run[1:])]
    model.add_face(sides, corners=starts, surface=CoonsSurface())
    flat = plate(model, (at + .5, .5, 1.5), (at + 1.5, .5, 1.5), (at + 1.5, 1.5, 1.5), (at + .5, 1.5, 1.5))
    volume = BoxVolume((at + .25, .25, 1.00005), (at + 1.75, 1.75, 2.))
    assert plan_volume_cut(model, volume).operand_faces == (flat,)


def test_a_face_trimmed_by_intersection_curves_beside_a_wall_with_one_rim_is_undecided_not_an_error():
    from test_nurbs_curve_face_callers import Case
    from anygeometry._whole_face_reach import model_loops
    case = Case(True)
    model, _values = case.arguments()
    with pytest.raises(GeometryError, match="not available yet"):
        model_loops(model, model.faces[case.face])
    model.add_face(arcs(model, 1., .05), surface=ROUND["cylinder"][0]())
    assert not strict_audit(model).clean
    with pytest.raises(GeometryError):
        plan_intersections(model, operands(model), policy=POLICY)
    assert any(("face", case.face) in item.operands for item in survey_intersections(model, operands(model), policy=POLICY).refused)
    with pytest.raises(VolumeCutError, match="intersection curves"):
        plan_volume_cut(model, BoxVolume((-9., -9., -9.), (9., 9., 9.)))


# ---------------------------------------------------------------------- the budget of the caller
def test_a_pair_whose_edge_boxes_meet_is_charged_once():
    model = GeometryModel()
    cap(model)
    plate(model, (1.1, .5, -.1), (.5, 1.1, -.1), (.5, 1.1, 1.1), (1.1, .5, 1.1))
    for limit in ({"max_candidate_pairs": 1}, {"max_predicates": 4}):
        policy = IntersectionBatchPolicy(ConnectionIntent.CONNECT, **limit)
        assert plan_intersections(model, operands(model), policy=policy).arrangements == ()
    # 4 is what main itself needs for this pair (its plate and cone route counts one step)
    with pytest.raises(GeometryError, match="predicate budget exhausted"):
        plan_intersections(model, operands(model),
                           policy=IntersectionBatchPolicy(ConnectionIntent.CONNECT, max_predicates=3))


@pytest.mark.parametrize("curved", ["cone", "shell"])
def test_a_distant_pair_is_charged_once(curved):
    model = GeometryModel()
    cap(model) if curved == "cone" else patch(model, shell())
    plate(model, (10, 0, 0), (11, 0, 0), (11, 1, 0), (10, 1, 0))
    if curved == "shell":                               # with a plate alone it takes another route
        far_beam(model)
    policy = IntersectionBatchPolicy(ConnectionIntent.CONNECT, max_predicates=1 if curved == "cone" else 3)
    assert plan_intersections(model, operands(model), policy=policy).arrangements == ()


def test_a_proof_is_charged():
    model = GeometryModel()
    cap(model)
    plate(model, (.9, .9, 1.), (.9, .9, 1.9), (.6, .9, 1.9), (.6, .9, 1.))
    plan = lambda count: plan_intersections(model, operands(model), policy=IntersectionBatchPolicy(
        ConnectionIntent.CONNECT, max_predicates=count))
    with pytest.raises(GeometryError, match="budget"):
        plan(1)
    assert plan(2).arrangements == ()


# ---------------------------------------------------------------------- together with neighbouring faces on one surface
def test_strips_with_a_narrow_one_between_them_are_planned_and_every_pair_is_charged_once():
    """The first and the last are 0.4 mm apart; that they do not overlap is proved on their surface, not again in space."""
    from test_neighbour_nurbs_faces_with_members import applied, strips
    for bend in (lambda x, y: 0., lambda x, y: .3 * (x * (4 - x) + y * (4 - y))):
        model = strips(bend, .5, .5001).model
        far_beam(model)
        assert applied(model, IntersectionBatchPolicy(max_candidate_pairs=3)).reused


@pytest.mark.parametrize("first", ["rim", "other"])
@pytest.mark.parametrize("other", [warped, lambda model, z: patch(model, shell(size=1., height=0., up=z, corner=(.5, -.5)))])
def test_the_survey_names_a_pair_once(first, other):
    """Also when a step before found it, in the order of its own."""
    model = GeometryModel()
    makes = [lambda: one_rim(model, "cylinder"), lambda: other(model, 0.) if other is not warped else model.add_face(
        [model.add_line(a, b) for a, b in (lambda c: zip(c, c[1:] + c[:1]))(model.add_points(
            [(.5, 0, -.5), (1.5, 0, -.5), (1.5, 0, 1), (.5, .3, 1)]))], surface=CoonsSurface())]
    pair = {make() for make in (makes if first == "rim" else makes[::-1])}
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert [set(item.operands) for item in survey.undecided] == [{("face", face) for face in pair}]


def test_only_the_steps_of_a_plan_are_listed_for_a_share():
    from anygeometry import IntersectionReuse, share_intersection_steps
    from anygeometry import _whole_face_reach as reach
    model = GeometryModel()
    one_rim(model, "cylinder")
    wall(model)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(reach, "unproved_contacts", lambda *_given, **_named: pytest.fail("no step of a plan"))
        share_intersection_steps(model, operands(model), policy=POLICY, reuse=IntersectionReuse(), stage="crossings",
                                 share=lambda costs: list(costs))


# ---------------------------------------------------------------------- neighbours that do not touch, however they are turned
def tip_of_cone(model, z=0.):
    """The part of a cone (radius 1 at z = 0, apex at z = 2) from a rim at ``z`` to the apex."""
    return model.add_face(arcs(model, 1. - z / 2., z), surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., 2.))


@pytest.mark.parametrize("gap", [.02, .001])
@pytest.mark.parametrize("half", [.01, .3])
def test_a_flat_plate_beside_a_cone_is_kept_by_all(gap, half):
    model = GeometryModel()
    face, x = tip_of_cone(model), .5 + gap
    other = plate(model, (x, -half, 1), (1.5, -half, 1), (1.5, half, 1), (x, half, 1))
    far_beam(model)
    assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
    assert survey_intersections(model, operands(model), policy=POLICY).refused == ()
    assert strict_audit(model).clean
    assert plan_volume_cut(model, BoxVolume((x, -half - .1, .9999), (1.6, half + .1, 2.))).operand_faces == (other,)


def test_a_cone_from_its_rim_to_its_apex_is_not_held_below_the_rim():
    """The rim is the whole border of that part; the rest of the stored cone would need an edge at its end."""
    model = GeometryModel()
    tip_of_cone(model, 1.)
    below = plate(model, (.7, -.1, .5), (.8, -.1, .5), (.8, .1, .5), (.7, .1, .5))
    beam(model, (.5, 0, .3), (3, 0, .3))
    assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
    assert survey_intersections(model, operands(model), policy=POLICY).refused == ()
    assert plan_volume_cut(model, BoxVolume((.65, -.2, .4), (.85, .2, .6))).operand_faces == (below,)
    assert strict_audit(model).clean
    plate(model, (.2, -.1, 1.5), (.3, -.1, 1.5), (.3, .1, 1.5), (.2, .1, 1.5))
    with pytest.raises(GeometryError, match=INTERIOR):
        plan_intersections(model, operands(model), policy=POLICY)
    assert not strict_audit(model).clean


@pytest.mark.parametrize("support", [Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., 2.), Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2.),
                                     shell()])
def test_a_neighbour_outside_is_proved_apart_however_it_is_turned(support):
    """A plate without a known plane, 1 mm outside a supporting plane of the face."""
    from anygeometry._whole_face_reach import bulging_body
    rng = np.random.default_rng(11)
    loop = [(EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), i * math.pi / 2, math.pi / 2), True) for i in range(4)]
    if isinstance(support, NurbsSurface):
        body = nurbs_body(support, [[(CurveOnSurface(support, NurbsCurve(1, (0., 0., 1., 1.), ends)), True)]
                                    for ends in (((0., 0.), (1., 1.)),)])
        place = np.linspace(0., 1., 81)
        hull = np.array([support.evaluate(u, v) for u in place for v in place])
    else:
        body = bulging_body(support, [loop], 1e-9)
        hull = body.points.reshape(-1, 3)
    for _ in range(30):
        way, side = (item / np.linalg.norm(item) for item in rng.normal(size=(2, 3)))
        across, side = np.cross(way, side), side - (side @ way) * way
        start = hull[np.argmax(hull @ way)] + .001 * way
        size, lean = 10 ** rng.uniform(-1, 1), rng.uniform(0, 2)
        corners = [start + size * (a * across + b * (side + lean * way)) for a, b in ((-.5, 0), (.5, 0), (.5, 1), (-.5, 1))]
        assert apart(body, Body([corners]), 1e-6)


def test_two_cones_side_by_side_are_proved_apart():
    """Of many pieces each: one plane between the two is looked for before the pieces are counted."""
    from anygeometry._whole_face_reach import bulging_body
    first, second = (bulging_body(Cone((x, 0, z), (0, 0, way), (1, 0, 0), 1., 0., 2.), [
        [(EllipticArc((x, 0, z), (1, 0, 0), (0, 1, 0), i * math.pi / 2, math.pi / 2), True) for i in range(4)]], 1e-9)
        for x, z, way in ((0., 0., 1.), (1.01, 2., -1.)))
    assert apart(first, second, 1e-6)
    assert not apart(first, Body(second.points - (.02, 0, 0), second.error), 1e-6)


# ---------------------------------------------------------------------- edges that bend, common corners, extreme numbers
CLOSED = ((0., 0., 0.), (3., -1., 0.), (3., 4., 0.), (-3., 4., 0.), (-3., -1., 0.), (0., 0., 0.))   # y to 2.1875, controls to 4


def spline_wall(model):
    """A wall 2 m high on one closed spline, held by its lower rim alone."""
    parts = [BezierPath(CLOSED).subcurve(i / 4, (i + 1) / 4).controls for i in range(4)]
    ends = model.add_points([part[0] for part in parts])
    return model.add_face([model.add_spline(ends[i], model.add_points(part[1:-1]), ends[(i + 1) % 4])
                           for i, part in enumerate(parts)], surface=ExtrudedSurface(BezierDirectrix(CLOSED), (0, 0, 2.)))


@pytest.mark.parametrize("gap", [.3125, .02])
def test_a_plate_beside_a_wall_on_a_spline_is_kept_by_all(gap):
    model, y = GeometryModel(), 2.1875 + gap
    spline_wall(model)
    other = plate(model, (-1, y, .5), (1, y, .5), (1, y, 1.5), (-1, y, 1.5))
    far_beam(model)
    assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
    assert survey_intersections(model, operands(model), policy=POLICY).refused == ()
    assert strict_audit(model).clean
    assert plan_volume_cut(model, BoxVolume((-1.1, y - gap / 2, .4), (1.1, y + .1, 1.6))).operand_faces == (other,)


def test_a_plate_through_a_wall_on_a_spline_is_still_refused():
    model = GeometryModel()
    spline_wall(model)
    plate(model, (-1, 2.18, .5), (1, 2.18, .5), (1, 3., 1.5), (-1, 3., 1.5))
    with pytest.raises(GeometryError, match=INTERIOR):
        plan_intersections(model, operands(model), policy=POLICY)


@pytest.mark.parametrize("kind", ["spline", "nurbs"])
@pytest.mark.parametrize("low, kept", [(.15, True), (-.15, False)])
def test_a_plate_with_a_bent_edge_over_a_shell_counts_with_the_edge_not_its_controls(kind, low, kept):
    """The lowest point of the edge lies ``low`` over the shell, its controls 0.35 m lower."""
    model = GeometryModel()
    support = shell()
    patch(model, support)
    x, y, top = (float(value) for value in support.evaluate(.5, .5))
    z = top + low
    a, b, c, d = model.add_points([(x - .5, y, z + 1.05), (x + .5, y, z + 1.05), (x + .5, y, z + 3), (x - .5, y, z + 3)])
    inner = [(x - .25, y, z - .35), (x + .25, y, z - .35)]
    edge = model.add_spline(a, model.add_points(inner), b) if kind == "spline" else model.add_curve(a, b, NurbsCurve(
        3, (0.,) * 4 + (1.,) * 4, ((x - .5, y, z + 1.05), *inner, (x + .5, y, z + 1.05))))
    model.add_face([edge, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)],
                   surface=Plane((x, y, z), (1, 0, 0), (0, 0, 1)))
    far_beam(model)
    if kept:
        assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
    else:
        with pytest.raises(GeometryError, match=INTERIOR):
            plan_intersections(model, operands(model), policy=POLICY)


def ellipse_wall(model):
    """An extruded circle with its lower rim alone, and the corner of the rim at (1, 0, 0)."""
    edges = arcs(model, 1., 0.)
    face = model.add_face(edges, surface=ExtrudedSurface(
        EllipseDirectrix((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., math.tau), (0, 0, 2.)))
    return face, corner_at(model, face, (1, 0, 0))


def corner_at(model, face, place):
    return next(vertex for use in model.faces[face].loop for vertex in (model.edges[use.edge].start, model.edges[use.edge].end)
                if np.allclose(model.vertex_position(vertex), place))


@pytest.mark.parametrize("end, clean", [((2, 0, 1.5), True), ((1.02, 0, 1.5), True), ((-.5, 0, 1.), True), ((-3., 0, 1.), False)])
def test_a_beam_from_a_corner_of_a_rim_meets_the_wall_there_only(end, clean):
    model = GeometryModel()
    _face, corner = ellipse_wall(model)
    model.add_member([model.add_line(corner, *model.add_points([end]))])
    assert strict_audit(model).clean == clean


@pytest.mark.parametrize("wall", ["ellipse", "cone"])
@pytest.mark.parametrize("x, kept", [(2., True), (0., False)])
def test_a_plate_from_a_corner_of_a_rim_is_planned_when_it_leaves_the_wall(wall, x, kept):
    model = GeometryModel()
    corner = ellipse_wall(model)[1] if wall == "ellipse" else corner_at(model, tip_of_cone(model), (1, 0, 0))
    b, c = model.add_points([(x, -.5, 1), (x, .5, 1)])
    way = np.array((x - 1, 0, 1)) / math.hypot(x - 1, 1)
    model.add_face([model.add_line(corner, b), model.add_line(b, c), model.add_line(c, corner)],
                   surface=Plane((1, 0, 0), tuple(way), (0, 1, 0)))
    if kept:
        assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
    else:
        with pytest.raises(GeometryError):
            plan_intersections(model, operands(model), policy=POLICY)


def test_no_proof_at_the_ends_of_the_number_range():
    """Hulls that meet are never proved apart, nor does the search fail: what vanishes or overflows in a product decides
    nothing."""
    small = 2. ** -359
    one = np.array([(2., -4., 2.), (-4., 4., -2.), (0., -3., -3.)]) * small
    two = np.array([(-3., 1., -5.), (1., -1., 5.)]) * small
    normal = np.cross(one[1] - one[0], one[2] - one[0])
    for distance in (0., 1e-9):
        assert not apart(Body([one], across=normal[None]), Body([two]), distance)
        assert not apart(Body([one], directions=(normal,)), Body([two]), distance)
    big = 1e308
    corners = np.array([(.9, -.8, 0.), (-.8, .9, 0.)]) * big, np.array([(.05, .05, -.1), (.05, .05, .1)]) * big
    for ways in (dict(across=np.array([(2., 2., 0.)])), dict(directions=((2., 2., 0.),))):
        assert not apart(Body([corners[0]], **ways), Body([corners[1]]), 1e-9)
        assert not apart(Body([corners[1]]), Body([corners[0]], **ways), 1e-9)
    diagonal = np.array([(-1., -1., 0.), (1., 1., 0.), (1., 1., 0.)]) * big
    assert not apart(Body([diagonal]), Body([diagonal * (1, -1, 1)]), 1e-9)


def side_shell(model, x, y, z):
    """A shell of 1 m from the corner ``(x, y)`` on, that rises 0.2 m above ``z``."""
    return patch(model, shell(size=1., height=.4, up=z, corner=(x, y)))


@pytest.mark.parametrize("make, x, y, z", [
    (lambda model: one_rim(model, "cylinder", arcs(model, 1., 0.)), .75, .72, .8),
    (tip_of_cone, .52, -.5, 1.),
    (lambda model: one_rim(model, "cone between its rim and its base", arcs(model, .5, 2.)), .9, -.5, .5)])
def test_the_audit_keeps_a_shell_that_only_the_larger_box_makes_a_neighbour(make, x, y, z):
    """No routine compares a cone or a pipe with a NURBS edge or face; the proof that they are apart comes first."""
    model = GeometryModel()
    make(model)
    side_shell(model, x, y, z)
    assert strict_audit(model).clean


@pytest.mark.parametrize("make, x, y, z", [
    (lambda model: one_rim(model, "cylinder", arcs(model, 1., 0.)), .6, .5, .8), (tip_of_cone, .4, -.5, 1.)])
def test_the_audit_still_sees_a_shell_through_a_wall(make, x, y, z):
    model = GeometryModel()
    make(model)
    side_shell(model, x, y, z)
    assert not strict_audit(model).clean


@pytest.mark.parametrize("cut", ["section", "side of a shell"])
@pytest.mark.parametrize("low, kept", [(.002, True), (-.05, False)])
def test_a_deck_cut_to_a_hull_counts_with_its_edge_not_with_boxes(cut, low, kept):
    """A leaning deck over a dome, with one edge on a curved hull: boxes round parts of that edge stand out of the deck."""
    from anygeometry.support_curves import PlaneNurbsCurve
    (c, s), (e, f) = ((math.cos(angle), math.sin(angle)) for angle in (.12, .1))
    turn = np.array([(c, 0, s), (0, 1, 0), (-s, 0, c)]) @ np.array([(1, 0, 0), (0, e, -f), (0, f, e)])
    at = lambda *point: tuple(map(float, turn @ point))
    dome = shell(height=4.)
    z = float(dome.evaluate(.5, .5)[2]) + low
    leaning = NurbsSurface(4, 4, knots(4, 5), knots(4, 5), tuple(tuple(at(*point) for point in row) for row in dome.controls))
    line = [(1., 3.), (1.5, 3.6), (2.5, 3.6), (3., 3.)]
    lift = (-.7, .9) if cut == "section" else (0., .9)
    hull = NurbsSurface(3, 1, knots(3, 4), knots(1, 2), tuple(tuple(at(x, y, z + up) for up in lift) for x, y in line))
    deck = Plane(at(0, 0, z), at(1, 0, 0), at(0, 1, 0))
    if cut == "section":
        edge = PlaneNurbsCurve.from_plane(deck, hull, 0)
        if np.linalg.norm(edge.evaluate(0.) - at(1, 3, z)) > 1.:
            edge = edge.subcurve(1., 0.)
    else:
        edge = CurveOnSurface(hull, NurbsCurve(1, (0., 0., 1., 1.), ((0., 0.), (1., 0.))))
    model = GeometryModel()
    patch(model, leaning)
    a, b = model.add_points([tuple(map(float, edge.evaluate(end))) for end in (0., 1.)])
    c, d = model.add_points([at(3, 1, z), at(1, 1, z)])
    model.add_face([model.add_curve(a, b, edge), model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)], surface=deck)
    far_beam(model)
    if kept:
        assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
    else:
        with pytest.raises(GeometryError, match=INTERIOR):
            plan_intersections(model, operands(model), policy=POLICY)


# Flat plates count with their material, not with the hull of their outline.

def notched(shape, low, high, z, wide=1.):
    """Outlines of a level plate that goes round the square from ``low`` to ``high`` (both in x and y)."""
    a, b, out, off = low, high, low - wide, high + wide
    return {
        "L": [[(out, out), (off, out), (off, a), (a, a), (a, off), (out, off)]],
        "U": [[(out, out), (off, out), (off, off), (b, off), (b, a), (a, a), (a, off), (out, off)]],
        "comb": [[(out, out), (off + 2 * wide, out), (off + 2 * wide, off), (off + wide, off), (off + wide, a), (off, a), (off, off),
                  (b, off), (b, a), (a, a), (a, off), (out, off)]],
        "opening": [[(out, out), (off, out), (off, off), (out, off)], [(a, a), (b, a), (b, b), (a, b)]],
        "round opening": [[(out, out), (off, out), (off, off), (out, off)], ((a + b) / 2, (b - a) / 2)],
    }[shape]


def level_plate(model, outlines, z):
    loops = []
    for outline in outlines:
        if isinstance(outline, tuple):
            middle, radius = outline
            place = lambda angle: (middle + radius * math.cos(angle), middle + radius * math.sin(angle), z)
            ends = model.add_points([place(.3 + i * math.tau / 3) for i in range(3)])
            between = model.add_points([place(.3 + (i + .5) * math.tau / 3) for i in range(3)])
            loops.append(tuple(OrientedEdge(model.add_arc(ends[i], between[i], ends[(i + 1) % 3]), True) for i in range(3)))
        else:
            corner = model.add_points([(x, y, z) for x, y in outline])
            loops.append(tuple(OrientedEdge(model.add_line(corner[i - 1], corner[i]), True) for i in range(len(corner))))
    face = model.add_face_from_loop(loops[0], surface=Plane((0, 0, z), (1, 0, 0), (0, 1, 0)))
    if loops[1:]:
        with model.transaction():
            model._put_entity("face", replace(model.faces[face], holes=tuple(loops[1:])))
    return face


PIPE = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2.)
BODIES = {"dome": (lambda model: patch(model, shell()), 0., 4., .5), "pipe": (lambda model: rim_at(model, (.1, 1.7, 3.3, 4.9), PIPE), -1., 1., 1.),
          "cone": (lambda model: tip_of_cone(model), -1., 1., .01), "ellipse": (lambda model: ellipse_wall(model), -1., 1., 1.)}


@pytest.mark.parametrize("shape", ["L", "U", "comb", "opening", "round opening"])
@pytest.mark.parametrize("kind", list(BODIES))
def test_a_plate_that_goes_round_a_curved_face_is_planned(kind, shape):
    make, low, high, z = BODIES[kind]
    for gap in (.25, .01):
        model = GeometryModel()
        make(model)
        reach = (high - low) / 2 * (math.sqrt(2) - 1) if kind == "dome" and shape == "round opening" else 0.
        level_plate(model, notched(shape, low - gap - reach, high + gap + reach, z), z)
        far_beam(model)
        assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
        if kind != "dome":
            assert survey_intersections(model, operands(model), policy=POLICY).refused == ()
            assert strict_audit(model).clean


@pytest.mark.parametrize("shape", ["L", "U", "comb", "opening", "round opening"])
@pytest.mark.parametrize("kind", list(BODIES))
def test_a_plate_whose_material_reaches_into_a_curved_face_is_refused(kind, shape):
    """The same plates with a notch or opening that is too small on every side, the outline still clear of the edges."""
    make, low, high, z = BODIES[kind]
    model, inner = GeometryModel(), .6 if kind == "dome" else .1
    make(model)
    level_plate(model, notched(shape, low + inner, high - inner, z), z)
    far_beam(model)
    with pytest.raises(GeometryError):
        plan_intersections(model, operands(model), policy=POLICY)
    if kind != "dome":
        assert not strict_audit(model).clean


@pytest.mark.parametrize("off, kept", [(0., True), (.6, False)])
def test_domes_through_many_openings_of_one_deck(off, kept):
    """Each dome counts with the openings near it; one that stands ``off`` its opening goes through the plate."""
    model, places = GeometryModel(), [(2. * i, 2. * j) for i in range(4) for j in range(4)]
    outlines = [[(-1., -1.), (7.5, -1.), (7.5, 7.5), (-1., 7.5)]]
    for number, (x, y) in enumerate(places):
        a, b, c, d = x - .05, x + .55, y - .05, y + .55
        outlines.append([(a, c), (b, c), (b, d), (a, d)] if number % 3 else [(a, c), (b, c), (b, d), ((a + b) / 2, d), (a, d)])
    level_plate(model, outlines, .1)
    for x, y in places[::5]:
        patch(model, shell(.5, .4, corner=(x + (off if (x, y) == (4., 4.) else 0.), y)))
    far_beam(model)
    if kept:
        assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
    else:
        # the cut closes in the bulge: since the closed cuts it is made, beside the 16 openings and the three other domes
        plan = plan_intersections(model, operands(model), policy=POLICY)
        assert {item.face_id: [len(cell.holes) for cell in item.cells] for item in plan.arrangements} == {1: [17, 0], 4: [1, 0]}
        apply_intersections(model, plan, policy=POLICY)
        assert len(model.faces) == 7 and model.validate_topology() == ()


def lines(points, forward=True):
    points = [tuple(map(float, point)) for point in points]
    around = [(LinePath(a, b), True) for a, b in zip(points, points[1:] + points[:1])]
    return around if forward else [(LinePath(line.end, line.start), False) for line, _ in around]


def held(body, places):
    """Which of the places (n, 2) lie in a cell, by the convex position of the corners seen from above."""
    found = np.zeros(len(places), dtype=bool)
    for cell in body.points[:, :, :2]:
        off = cell[None] - places[:, None]
        angle = np.sort(np.arctan2(off[..., 1], off[..., 0]), axis=1)
        gap = np.diff(np.concatenate((angle, angle[:, :1] + math.tau), axis=1), axis=1).max(axis=1)
        found |= (gap <= math.pi + 1e-7) | (np.abs(off).max(axis=2).min(axis=1) < 1e-9)
    return found


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("forward", [True, False])
def test_the_cells_of_a_plate_hold_its_material(seed, forward):
    """Outlines with random notches, an opening, and a notch or tongue as thin as rounding allows."""
    rng = np.random.default_rng(seed)
    angle = np.linspace(0, math.tau, 24, endpoint=False) + rng.uniform(0, .2, 24)
    outline = np.column_stack((np.cos(angle), np.sin(angle), 0 * angle)) * rng.uniform(1.2, 3., 24)[:, None]
    opening = np.column_stack((np.cos(angle), np.sin(angle), 0 * angle))[::3] * rng.uniform(.3, 1., 8)[:, None]
    thin = 10. ** -rng.integers(6, 16)
    outline = np.insert(outline, 1, outline[0] * 1.5 + (0, thin, 0), axis=0)                    # a tongue
    body = flat_body(Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)), [lines(outline, forward), lines(opening)]).parts()
    assert len(body.points) > 1
    places = rng.uniform(-3, 3, size=(600, 2))

    def inside(loop):
        a, b = loop[:, :2], np.roll(loop[:, :2], -1, axis=0)
        above = (a[:, 1] > places[:, 1:]) != (b[:, 1] > places[:, 1:])
        with np.errstate(all="ignore"):
            at = a[:, 0] + (places[:, 1:] - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
        return np.sum(above & (places[:, :1] < at), axis=1) % 2 == 1
    material = inside(outline) & ~inside(opening)
    assert np.array_equal(held(body, places), material)
    assert held(body, (outline[:2, :2].mean(axis=0) + outline[1, :2])[None] / 2).all()          # in the tongue


def test_the_material_of_a_plate_is_not_guessed():
    """A loop that crosses itself, or does not close: the hull stays."""
    support = Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))
    for loop in (lines([(0, 0, 0), (2, 2, 0), (2, 0, 0), (0, 2, 0), (-1, 1, 0)]), lines([(0, 0, 0), (2, 0, 0), (1, 1, 0), (2, 2, 0), (0, 2, 0)])[:-1]):
        body = flat_body(support, [loop])
        assert body.parts() is body


# A neighbour that starts at a corner of a single rim, wherever that corner lies.

def rim_at(model, angles, support, radius=1.):
    place = lambda angle: (radius * math.cos(angle), radius * math.sin(angle), 0.)
    corner = model.add_points([place(angle) for angle in angles])
    after = [*angles[1:], angles[0] + math.tau]
    edges = [model.add_arc(corner[i], model.add_points([place((angles[i] + after[i]) / 2)])[0], corner[(i + 1) % len(angles)])
             for i in range(len(angles))]
    return model.add_face(edges, surface=support), corner


@pytest.mark.parametrize("support", [
    ExtrudedSurface(EllipseDirectrix((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., math.tau), (0, 0, 2.)),
    PIPE, Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., .5, 2.)], ids=["ellipse", "pipe", "band"])
@pytest.mark.parametrize("angles", [(math.pi / 256, 2., 4.), (.1, 1.7, 3.3, 4.9), (.7, 1.1, 1.3, 3.9, 5.)])
def test_a_beam_from_any_corner_of_a_rim_is_clear_of_the_wall(support, angles):
    for i, angle in enumerate(angles):
        for reach, clean in ((2., True), (-2., False)):
            model = GeometryModel()
            _face, corner = rim_at(model, angles, support)
            model.add_member([model.add_line(corner[i], *model.add_points([(reach * math.cos(angle), reach * math.sin(angle), 1.)]))])
            assert clear(model, (("edge", max(model.edges)), ("face", 1)), 1e-8) == clean
            if clean and isinstance(support, ExtrudedSurface):          # no other routine compares the others there
                assert strict_audit(model).clean


@pytest.mark.parametrize("kind", ["pipe", "ellipse", "cone"])
@pytest.mark.parametrize("radius, kept", [(1.01, True), (.98, False)])
def test_a_bent_beam_round_a_wall_counts_with_its_pieces(kind, radius, kept):
    """An arch of 240 degrees: its hull holds the wall. The smaller one stands with one leg in it."""
    make, _low, _high, z = BODIES[kind]
    model, shift = GeometryModel(), 0. if kept else .1
    make(model)
    place = lambda angle: (shift + radius * math.cos(angle), radius * math.sin(angle), z)
    model.add_member([model.add_arc(*model.add_points([place(0.), place(math.tau / 3), place(2 * math.tau / 3)]))])
    assert clear(model, (("face", 1), ("edge", max(model.edges))), 1e-8) == kept
    if kept and kind != "pipe":
        assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()


@pytest.mark.parametrize("at", [.21, .5])
def test_a_beam_from_any_corner_of_a_spline_rim_is_clear_of_the_wall(at):
    model, path = GeometryModel(), BezierPath(CLOSED)
    marks = (0., at, .8, 1.)
    parts = [path.subcurve(a, b).controls for a, b in zip(marks, marks[1:])]
    ends = model.add_points([part[0] for part in parts])
    model.add_face([model.add_spline(ends[i], model.add_points(part[1:-1]), ends[(i + 1) % 3]) for i, part in enumerate(parts)],
                   surface=ExtrudedSurface(BezierDirectrix(CLOSED), (0, 0, 2.)))
    along = path.evaluate(at + 1e-4) - path.evaluate(at - 1e-4)
    out = np.array((along[1], -along[0], 0.)) / np.linalg.norm(along)
    model.add_member([model.add_line(ends[1], *model.add_points([tuple(path.evaluate(at) + out + (0, 0, 1.))]))])
    assert strict_audit(model).clean


# What the strict audit takes for the whole of a face.

@pytest.mark.parametrize("inset", [0., 8e-9])
def test_the_audit_allows_for_a_rim_off_its_cone(inset):
    model = GeometryModel()
    rim_at(model, [i * math.pi / 2 for i in range(4)], Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 0., 2.), 1. - inset)
    beam(model, (.9375 - 5e-10, 0, .125), (1.9375, 0, .125))
    assert not strict_audit(model).clean


@pytest.mark.parametrize("up, clean", [(0., False), (.4, True)])
def test_the_audit_holds_a_patch_between_four_curves_by_more_than_its_edges(up, clean):
    """The middle of the patch lies at z = .4, twice as high as the highest edge; the wall starts at ``.35 + up``."""
    model = GeometryModel()
    corner = model.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    middle = model.add_points([(.5, 0, .2), (1, .5, .2), (.5, 1, .2), (0, .5, .2)])
    model.add_face([model.add_arc(corner[i], middle[i], corner[(i + 1) % 4]) for i in range(4)], surface=CoonsSurface())
    ends = model.add_points([(-.5 + math.cos(i * math.pi / 2), .5 + math.sin(i * math.pi / 2), .6 + up) for i in range(4)])
    between = model.add_points([(-.5 + math.cos((i + .5) * math.pi / 2), .5 + math.sin((i + .5) * math.pi / 2), .6 + up) for i in range(4)])
    model.add_face([model.add_arc(ends[i], between[i], ends[(i + 1) % 4]) for i in range(4)],
                   surface=Cylinder((-.5, .5, .35 + up), (0, 0, 1), (1, 0, 0), 1., .25))
    assert strict_audit(model).clean == clean


@pytest.mark.parametrize("around", [False, True])
@pytest.mark.parametrize("back", [(), (0,), (1,), (2,), (3,), (4,), (5,), (6,), (7,), (0, 3, 4), (1, 2, 5, 7)])
def test_a_notch_counts_whichever_way_its_edges_are_stored(back, around):
    outline = [(0, 0), (6, 0), (6, 6), (4, 6), (4, 2), (2, 2), (2, 6), (0, 6)]
    outline = [(1.2 * (x - 3), 1.2 * (y - 4)) for x, y in (outline[::-1] if around else outline)]
    model = GeometryModel()
    rim_at(model, (.1, 1.7, 3.3, 4.9), PIPE)
    corner = model.add_points([(x, y, 1.) for x, y in outline])
    uses = []
    for i in range(8):
        a, b = corner[i], corner[(i + 1) % 8]
        uses.append(OrientedEdge(model.add_line(b, a), False) if i in back else OrientedEdge(model.add_line(a, b), True))
    notch = model.add_face_from_loop(tuple(uses), surface=Plane((0, 0, 1.), (1, 0, 0), (0, 1, 0)))
    assert clear(model, (("face", min(model.faces)), ("face", notch)), 1e-8)                 # what the audit asks
    far_beam(model)
    assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()


def bent_patch(model, place=lambda *point: point, rise=.2, ways=(True, True, True, True)):
    """A unit square between four arcs that rise ``rise``: its middle is twice as high."""
    corner = model.add_points([place(*point) for point in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))])
    middle = model.add_points([place(*point) for point in ((.5, 0, rise), (1, .5, rise), (.5, 1, rise), (0, .5, rise))])
    arcs = [model.add_arc(corner[i], middle[i], corner[(i + 1) % 4]) if way else model.add_arc(corner[(i + 1) % 4], middle[i], corner[i])
            for i, way in enumerate(ways)]
    return model.add_face(arcs, surface=CoonsSurface())


@pytest.mark.parametrize("ways", [(True,) * 4, (False, True, True, False)])
@pytest.mark.parametrize("x, z, apart_", [(1.12, .2, True), (1.09, .2, False), (.5, .41, True), (.5, .39, False)])
def test_a_patch_between_four_curves_beside_a_wall(x, z, apart_, ways):
    """A wall of radius .1 from ``z`` up to its rim: beside the patch, or over its middle at .4."""
    model = GeometryModel()
    face = bent_patch(model, ways=ways)
    ring_ = [(x + .1 * math.cos(i * math.pi / 4), .5 + .1 * math.sin(i * math.pi / 4), z + .5) for i in range(8)]
    at = model.add_points(ring_)
    wall = model.add_face([model.add_arc(at[i], at[i + 1], at[(i + 2) % 8]) for i in (0, 2, 4, 6)],
                          surface=Cylinder((x, .5, z), (0, 0, 1), (1, 0, 0), .1, .5))
    assert clear(model, (("face", face), ("face", wall)), 1e-8) is apart_
    if apart_ and x > 1:
        assert strict_audit(model).clean


@pytest.mark.parametrize("sampled", [False, True])
def test_the_cells_of_a_patch_between_four_curves_hold_it(sampled):
    rng = np.random.default_rng(5)
    model = GeometryModel()
    if sampled:
        side = lambda a, b, count: np.linspace(a, b, count) + np.sin(math.pi * np.linspace(0., 1., count))[:, None] * (.1, -.05, .3)
        surface = CoonsSurface(side((0, 0, 0), (1, 0, 0), 7), side((1, 0, 0), (1, 1, .2), 50), side((0, 1, 0), (1, 1, .2), 3),
                               side((0, 0, 0), (0, 1, 0), 2))
        face, point = replace(model.faces[bent_patch(model)], surface=surface), surface.evaluate
    else:
        corner = model.add_points([(0, 0, 0), (1, 0, 0), (1, 1, .3), (0, 1, 0), (.3, 0, 0)])
        middle = model.add_points([(.6, .1, .3), (.9, .4, .4), (1.2, .8, -.2), (.5, 1.1, .2)])
        edges = [model.add_line(corner[4], corner[0]), model.add_arc(corner[4], middle[0], corner[1]),
                 model.add_spline(corner[1], middle[1:3], corner[2]), model.add_arc(corner[3], middle[3], corner[2]),
                 model.add_line(corner[3], corner[0])]
        number = model.add_face(edges, surface=CoonsSurface())
        face, point = model.faces[number], lambda u, v: model.face_point(number, u, v)
    body = coons_body(model, face)
    assert body.error < .01
    marks = [np.linspace(0., 1., 33)] * 2
    if not sampled:
        bottom, right, top, left = face.sides()
        marks = [np.unique(np.concatenate((_run(model, one)[1], _run(model, _turned(other))[1], np.linspace(0., 1., 33))))
                 for one, other in ((bottom, top), (right, left))]
    cells = body.points.reshape(len(marks[0]) - 1, len(marks[1]) - 1, 2, 2, 3)
    for u, v in rng.random((60, 2)):
        i, j = (int(np.searchsorted(mark, at)) - 1 for mark, at in zip(marks, (u, v)))
        a, b = ((at - mark[k]) / (mark[k + 1] - mark[k]) for mark, at, k in zip(marks, (u, v), (i, j)))
        near = np.einsum("i,j,ijk->k", (1 - a, a), (1 - b, b), cells[i, j])
        assert np.all(np.abs(np.asarray(point(float(u), float(v))) - near) <= body.error)


def test_a_patch_without_a_stored_surface_counts_as_the_patch_between_its_sides():
    model = GeometryModel()
    face = bent_patch(model)
    flat = plate(model, (.3, .3, .5), (.7, .3, .5), (.7, .7, .5), (.3, .7, .5))
    model.set_face_surface(face, None)
    assert model.face_point(face, .5, .5)[2] == pytest.approx(.4)
    with pytest.raises(VolumeCutError, match=f"interior of face {face}"):
        plan_volume_cut(model, BoxVolume((.45, .45, .35), (.55, .55, .55)))
    assert plan_volume_cut(model, BoxVolume((.4, .4, .42), (.6, .6, .55))).operand_faces == (flat,)
    at = model.add_points([(.5 + .1 * math.cos(i * math.pi / 4), .5 + .1 * math.sin(i * math.pi / 4), .9) for i in range(8)])
    for low, kept in ((.41, True), (.39, False)):
        wall = model.add_face([model.add_arc(at[i], at[i + 1], at[(i + 2) % 8]) for i in (0, 2, 4, 6)],
                              surface=Cylinder((.5, .5, low), (0, 0, 1), (1, 0, 0), .1, .5))
        assert clear(model, (("face", face), ("face", wall)), 1e-8) is kept


# ---- neighbours that curve round a face held as a whole, or have an opening round it: they count with their material


def hoop(theta, radius):
    return np.stack((radius * np.cos(theta), radius * np.sin(theta)), axis=-1)


def spline_hoop(start, sweep, radius):
    """The controls of one Bezier curve that goes round at ``radius`` at least."""
    at = np.linspace(0., 1., 60)
    net = np.stack([math.comb(6, i) * at ** i * (1 - at) ** (6 - i) for i in range(7)], axis=1)
    controls = np.linalg.lstsq(net, hoop(start + at * sweep, 1.), rcond=None)[0]
    return radius * controls / np.min(np.linalg.norm(net @ controls, axis=1))


def round_panel(model, kind, radius, start, sweep, low, high, *, opening=None, top=None, place=lambda point: point):
    """A panel round the z axis from ``radius`` at ``low`` to ``top`` at ``high``. ``opening``: ``(s0, s1, t0, t1)`` of its chart.
    ``place``: a rigid map of the panel."""
    top = top or radius
    place_ = lambda point: tuple(map(float, place(np.asarray(point, dtype=float))))
    way = lambda *point: tuple(np.subtract(place_(point), place_((0, 0, 0))))
    turn = lambda s: start + s * sweep
    flat = spline_hoop(start, sweep, 1.) if kind in ("spline", "nurbs") else None
    size = lambda t: radius + t * (top - radius)
    if kind == "nurbs":
        surface = NurbsSurface(6, 2, (0.,) * 7 + (1.,) * 7, (0.,) * 3 + (1.,) * 3, tuple(tuple(
            place_((*(size(t) * point), low + t * (high - low))) for t in (0., .5, 1.)) for point in flat))
        at = lambda s, t: tuple(map(float, surface.evaluate(s, t)))
    elif kind == "spline":
        curve = lambda t: BezierPath(tuple(place_((*(radius * point), low + t * (high - low))) for point in flat))
        surface = ExtrudedSurface(BezierDirectrix(curve(0.).controls), way(0, 0, high - low))
        at = lambda s, t: tuple(map(float, curve(t).evaluate(s)))
    else:
        at = lambda s, t: place_((*hoop(turn(s), size(t)), low + t * (high - low)))
        first = way(*hoop(start - .2, 1.), 0)                       # its seam is beside the panel
        surface = {"cylinder": lambda: Cylinder(place_((0, 0, low)), way(0, 0, 1), first, radius, high - low),
                   "cone": lambda: Cone(place_((0, 0, low)), way(0, 0, 1), first, radius, top, high - low),
                   "ellipse": lambda: ExtrudedSurface(EllipseDirectrix(place_((0, 0, low)), way(radius, 0, 0), way(0, radius, 0), start - .2, sweep + .4),
                                                      way(0, 0, high - low))}[kind]()

    def side(a, b, corners):
        if kind == "nurbs":
            return model.add_curve(*corners, CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (a, b))))
        if a[0] == b[0]:
            return model.add_line(*corners)
        if kind == "spline":
            inner = curve(a[1]).subcurve(a[0], b[0]).controls[1:-1]
            return model.add_spline(corners[0], model.add_points([tuple(map(float, point)) for point in inner]), corners[1])
        if kind == "ellipse":
            return model.add_curve(*corners, EllipticArc(place_((0, 0, low + a[1] * (high - low))), way(radius, 0, 0), way(0, radius, 0),
                                                         turn(a[0]), (b[0] - a[0]) * sweep))
        return model.add_arc(corners[0], *model.add_points([at((a[0] + b[0]) / 2, a[1])]), corners[1])

    def loop(s0, s1, t0, t1):
        chart = [(s0, t0), (s1, t0), (s1, t1), (s0, t1)]
        corner = model.add_points([at(*point) for point in chart])
        return tuple(OrientedEdge(side(chart[i], chart[(i + 1) % 4], (corner[i], corner[(i + 1) % 4])), True) for i in range(4))
    face = model.add_face_from_loop(list(loop(0., 1., 0., 1.)), surface=surface)
    if opening:
        with model.transaction():
            model._put_entity("face", replace(model.faces[face], holes=(loop(*opening),)))
    return face, at


def lone_wall(model, radius=1., height=4., place=lambda point: point):
    """A pipe wall with one rim, at the bottom."""
    place_ = lambda *point: tuple(map(float, place(np.array(point, dtype=float))))
    way = lambda *point: tuple(np.subtract(place_(*point), place_(0, 0, 0)))
    corner, middle = ([place_(*hoop((i + off) * math.pi / 2, radius), 0) for i in range(4)] for off in (0., .5))
    corner, middle = model.add_points(corner), model.add_points(middle)
    return model.add_face([model.add_arc(corner[i], middle[i], corner[(i + 1) % 4]) for i in range(4)],
                          surface=Cylinder(place_(0, 0, 0), way(0, 0, 1), way(1, 0, 0), radius, height))


def cut_or_refused(model):
    try:
        return bool(plan_intersections(model, operands(model), policy=POLICY).arrangements)
    except GeometryError:
        return True


def turned_away(point):
    """Turned freely and 1 km from the origin."""
    a, b = .7, 1.9
    first = np.array(((math.cos(a), -math.sin(a), 0), (math.sin(a), math.cos(a), 0), (0, 0, 1.)))
    return np.array(((1., 0, 0), (0, math.cos(b), -math.sin(b)), (0, math.sin(b), math.cos(b)))) @ first @ point + (600., -700., 300.)


PANELS = ["cylinder", "cone", "ellipse", "spline", "nurbs"]


def test_a_quarter_panel_round_a_wall_with_a_single_rim_is_kept_by_all():
    """Review round 15: .5 m clear, but the hull of the panel reaches into the wall."""
    model = GeometryModel()
    wall_, (panel, _at) = lone_wall(model, 2.), round_panel(model, "cylinder", 2.5, .3, math.pi / 2, 1., 3.)
    assert clear(model, (("face", wall_), ("face", panel)), 1e-8)
    assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
    assert survey_intersections(model, operands(model), policy=POLICY).refused == ()
    assert strict_audit(model).clean


@pytest.mark.parametrize("surface", [CoonsSurface, lambda: CoonsSurface(*(np.array(side, dtype=float) for side in (
    ((-3, -3, 2), (3, -3, 2)), ((3, -3, 2), (3, 3, 2)), ((-3, 3, 2), (3, 3, 2)), ((-3, -3, 2), (-3, 3, 2))))), lambda: None])
@pytest.mark.parametrize("half, kept", [(1.5, True), (1.001, True), (.999, False)])
def test_the_opening_of_a_flat_patch_is_open_to_the_audit(surface, half, kept):
    """Review round 15: the deck is stored as a patch between its sides, not as a plane."""
    model = GeometryModel()
    wall_ = lone_wall(model)
    square = lambda size: [model.add_line(corner[i], corner[(i + 1) % 4]) for corner in [
        model.add_points([(-size, -size, 2), (size, -size, 2), (size, size, 2), (-size, size, 2)])] for i in range(4)]
    face = model.add_face(square(3.))
    hole = tuple(OrientedEdge(edge, True) for edge in square(half))
    with model.transaction():
        model._put_entity("face", replace(model.faces[face], surface=surface(), holes=(hole,)))
    assert clear(model, (("face", wall_), ("face", face)), 1e-8) is kept
    assert strict_audit(model).clean is kept


def from_the_axis(at, place):
    """How far the places of a panel are from the axis of the wall, by samples."""
    foot, tip = place(np.zeros(3)), place(np.array((0., 0, 1)))
    share = np.linspace(0., 1., 41)
    return np.array([np.linalg.norm(np.cross(np.subtract(at(s, t), foot), tip - foot)) for s in share for t in share])


@pytest.mark.parametrize("place", [lambda point: point, turned_away], ids=["here", "far and turned"])
@pytest.mark.parametrize("sweep", [math.pi / 2, math.pi, 3.9], ids=["quarter", "half", "most"])
@pytest.mark.parametrize("kind", PANELS)
def test_a_panel_round_a_wall_with_a_single_rim_counts_with_its_material(kind, sweep, place):
    top = {"cone": 1.4, "nurbs": 1.2}.get(kind)
    for radius, aside in ((1.002, 0.), (1.5, 0.), (1.2, .3)):                  # the last one is moved into the wall
        model, middle = GeometryModel(), .3 + sweep / 2
        moved = lambda point: place(point - aside * np.array((math.cos(middle), math.sin(middle), 0.)))
        wall_ = lone_wall(model, place=place)
        panel, at = round_panel(model, kind, radius, .3, sweep, 1., 3., top=top and radius * top, place=moved)
        far = from_the_axis(at, place)
        pair = ("face", wall_), ("face", panel)
        if aside:
            assert far.min() < .95 and far.max() > 1.005
            assert not clear(model, pair, 1e-8)
            assert cut_or_refused(model)
        else:
            assert far.min() > 1.0015
            assert clear(model, pair, 1e-8)
            assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()


@pytest.mark.parametrize("place", [lambda point: point, turned_away], ids=["here", "far and turned"])
@pytest.mark.parametrize("kind", PANELS)
def test_the_opening_of_a_curved_panel_is_open(kind, place):
    """A wall with one rim goes through an opening of a panel that stands across it."""
    across = lambda point: place(np.array((point[2], point[1], point[0] + (-1. if kind == "cone" else 0.))))   # its axis along x
    top = {"cone": 3.4, "nurbs": 3.1}.get(kind)
    for half, kept in ((.22, True), (.12, False)):                              # of the opening, in the chart of the panel
        model = GeometryModel()
        wall_ = lone_wall(model, .4, 6., place)
        panel, _at = round_panel(model, kind, 3., -1., 2., -1.5, 1.5, opening=(.5 - half, .5 + half, .5 - half, .5 + half),
                                 top=top, place=across)
        assert clear(model, (("face", wall_), ("face", panel)), 1e-8) is kept
        if not kept:
            assert cut_or_refused(model)
        elif kind != "cone" or place is not turned_away:                        # that one is refused for its rim, with or without a proof
            assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()


@pytest.mark.parametrize("low, kept", [(1.2, True), (1.05, False)])
def test_a_warped_plate_beside_a_wall_with_a_single_rim_counts_with_its_surface(low, kept):
    """The hull of its corners reaches into the wall, its surface does not."""
    model = GeometryModel()
    lone_wall(model)
    corner = model.add_points([(low + 1, -2, 1), (low - 1, 2, 1), (low + 1, 2, 3), (low - 1, -2, 3)])
    model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)], surface=CoonsSurface())
    share = np.linspace(0., 1., 201)
    s, t = np.meshgrid(share, share)
    x = low + (1 - s) * (1 - t) - s * (1 - t) + s * t - (1 - s) * t
    assert bool(np.hypot(x, -2 + 4 * (s + t - 2 * s * t)).min() > 1.) is kept
    if kept:
        assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
    else:
        assert cut_or_refused(model)


@pytest.mark.parametrize("radii, kept", [((1.5, 1.5), True), ((1.9, 1.3), True), ((1.1, .8), False)])
def test_a_ruled_half_shell_round_a_wall_with_a_single_rim_is_clear_in_the_audit(radii, kept):
    model = GeometryModel()
    lone_wall(model)
    rails = [np.column_stack((hoop(np.linspace(0., 3., 33), radius), np.full(33, z))) for radius, z in zip(radii, (1., 3.))]
    ends = [model.add_points([tuple(map(float, rail[i])) for i in (0, 16, 32)]) for rail in rails]
    model.add_face([model.add_arc(*ends[0]), model.add_line(ends[0][2], ends[1][2]), model.add_arc(*ends[1][::-1]),
                    model.add_line(ends[1][0], ends[0][0])], surface=RuledSurface(*rails))
    assert strict_audit(model).clean is kept


def test_what_stands_inside_a_wall_with_a_single_rim_is_apart_from_it():
    for name, put, kept in (("plate", lambda model: plate(model, (-.5, 0, 1), (.5, 0, 1), (.5, 0, 2), (-.5, 0, 2)), True),
                            ("beam", lambda model: beam(model, (0, 0, 1), (.5, .5, 3)), True),
                            ("dome", lambda model: patch(model, shell(1., .8, 1., corner=(-.5, -.5))), True),
                            ("deck below", lambda model: plate(model, (-3, -3, -.01), (3, -3, -.01), (3, 3, -.01), (-3, 3, -.01)), True),
                            ("plate through it", lambda model: plate(model, (-.5, 0, 1), (1.5, 0, 1), (1.5, 0, 2), (-.5, 0, 2)), False),
                            ("beam through it", lambda model: beam(model, (0, 0, 1), (.9, .9, 3)), False)):
        model = GeometryModel()
        lone_wall(model)
        put(model)
        if kept:
            assert plan_intersections(model, operands(model), policy=POLICY).arrangements == (), name
        else:
            assert cut_or_refused(model), name


@pytest.mark.parametrize("kind", PANELS)
def test_the_cells_of_a_curved_panel_hold_its_material_and_no_more(kind):
    """With an opening: every place of the material is in a cell, no place well inside the opening is."""
    model = GeometryModel()
    panel, at = round_panel(model, kind, 2., .4, 2.6, 1., 3., opening=(.3, .6, .25, .7), top={"cone": 1., "nurbs": 1.5}.get(kind),
                            place=lambda point: turned_away(point) - (600., -700., 300.))
    face = model.faces[panel]
    body = edges_body(face.surface, model_loops(model, face), 1e-8)
    rng = np.random.default_rng(3)
    s, t = rng.random((2, 400))
    hole = (s > .3) & (s < .6) & (t > .25) & (t < .7)
    deep = (s > .34) & (s < .56) & (t > .29) & (t < .66)
    material, opening = (np.array([at(*place) for place in np.stack((s, t), axis=1)[chosen]]) for chosen in (~hole, deep))
    for cells in (body.parts(), body.parts().finer()):
        assert not any(apart(Body([[place]]), cells, 0.) for place in material[:4 if kind == "nurbs" else 25])
        assert all(apart(Body([[place]]), cells, 1e-3) for place in opening[:10])


# ---- review round 16: what is narrow, uneven or stored backwards still counts


def trimmed_panel(model, surface, loops, back=False):
    """A face on a NURBS surface between straight lines of its chart."""
    made = []
    for loop in loops:
        corner = model.add_points([tuple(map(float, surface.evaluate(*place))) for place in loop])
        uses = []
        for i in range(len(loop)):
            a, b = (i, (i + 1) % len(loop))[::-1 if back else 1]
            uses.append(OrientedEdge(model.add_curve(corner[a], corner[b], CurveOnSurface(
                surface, NurbsCurve(1, (0., 0., 1., 1.), (loop[a], loop[b])))), not back))
        made.append(tuple(uses))
    face = model.add_face_from_loop(made[0], surface=surface)
    with model.transaction():
        model._put_entity("face", replace(model.faces[face], holes=tuple(made[1:])))
    return face


UNIT = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]


def pillar(model, center, radius, height=4.):
    return lone_wall(model, radius, height, lambda point: np.asarray(point) + (*center, 0.))


@pytest.mark.parametrize("flat", [2e-7, 1e-5, 1e-3])
def test_a_panel_on_a_very_flat_ellipse_still_meets_a_wall(flat):
    """What the corners cannot tell apart left one strip of a whole turn, the hull of which is none."""
    model = GeometryModel()
    wall_ = pillar(model, (.85, 0.), .075)
    at = lambda angle, z: (math.cos(angle), flat * math.sin(angle), z)
    arc = lambda z, start, sweep: EllipticArc((0, 0, z), (1, 0, 0), (0, flat, 0), start, sweep)
    corner = model.add_points([at(-.8, 1.), at(.8, 1.), at(.8, 3.), at(-.8, 3.)])
    panel = model.add_face([model.add_curve(corner[0], corner[1], arc(1., -.8, 1.6)), model.add_line(corner[1], corner[2]),
                            model.add_curve(corner[2], corner[3], arc(3., .8, -1.6)), model.add_line(corner[3], corner[0])],
                           surface=ExtrudedSurface(EllipseDirectrix((0, 0, 1.), (1, 0, 0), (0, flat, 0), -.8, 1.6), (0, 0, 2.)))
    assert np.hypot(*np.subtract(at(.0, 2.), (.85, 0., 0.))[:2]) > .1 and np.hypot(*np.subtract(at(.55, 2.), (.85, 0., 0.))[:2]) < .01
    assert not clear(model, (("face", wall_), ("face", panel)), 1e-8)
    far_beam(model)
    assert cut_or_refused(model)
    assert survey_intersections(model, operands(model), policy=POLICY).refused


@pytest.mark.parametrize("back", [False, True])
@pytest.mark.parametrize("knot, start", [(1e-8, 5e-13), (1e-11, 1e-13), (1e-5, 4e-10)])
def test_a_narrow_strip_of_a_shell_beside_its_opening_still_meets_a_wall(knot, start, back):
    """Next to nothing in the chart, a tenth of a millimetre and more in space."""
    surface = NurbsSurface(2, 2, (0.,) * 3 + (1.,) * 3, (0.,) * 3 + (knot,) + (1.,) * 3, tuple(tuple(
        (x, y, z) for x in (0., 1.5, 2., 3.)) for y, z in ((-2., 2.), (0., 4.), (2., 2.))))
    assert surface.evaluate(.5, start)[0] > 1e-4
    middle = [np.hypot(*surface.evaluate(u, start / 2)[:2]) for u in (.5, .35)]
    assert middle[0] < .1 and middle[1] > .5
    model = GeometryModel()
    wall_ = lone_wall(model, .4)
    panel = trimmed_panel(model, surface, [UNIT, [(.25, start), (.75, start), (.75, .5), (.25, .5)]], back)
    assert not clear(model, (("face", wall_), ("face", panel)), 1e-8)
    far_beam(model)
    assert cut_or_refused(model)


def flat_patch(model, corners, shares, z=2.):
    """A flat patch that runs through its straight sides (bottom, right, top, left) unevenly: half way at these shares of them."""
    corners = [np.array((*corner, z), dtype=float) for corner in corners]
    side = lambda a, b, share: np.array([corners[a], corners[a] + share * (corners[b] - corners[a]), corners[b]])
    corner = model.add_points([tuple(map(float, point)) for point in corners])
    return model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)], surface=CoonsSurface(
        bottom=side(0, 1, shares[0]), right=side(1, 2, shares[1]), top=side(3, 2, shares[2]), left=side(0, 3, shares[3])))


@pytest.mark.parametrize("shares, center, kept", [((.95, .5, .95, .9), (2.81, 1.42), False), ((.5, .5, .5, .5), (2.81, 1.42), True),
                                                  ((.95, .5, .95, .9), (3.2, 1.42), True)])
def test_a_flat_patch_that_goes_beyond_its_straight_sides_is_seen_by_the_audit(shares, center, kept):
    model = GeometryModel()
    wall_ = pillar(model, center, .03)
    face = flat_patch(model, [(0, 0), (2, 2), (3, 1), (2, 0)], shares)
    near = min(np.hypot(*(model.face_point(face, u, v)[:2] - center)) for u in np.linspace(0., 1., 41) for v in np.linspace(0., 1., 41))
    assert bool(near < .03) is not kept
    assert clear(model, (("face", wall_), ("face", face)), 1e-8) is kept
    assert strict_audit(model).clean is kept


@pytest.mark.parametrize("shares, low, kept", [((.95, .5, .95, .9), 2.12, False), ((.95, .5, .95, .9), 2.2, True), ((.5, .5, .5, .5), 2.001, True)])
def test_a_volume_cut_sees_a_flat_patch_beyond_its_straight_sides(shares, low, kept):
    model = GeometryModel()
    face = flat_patch(model, [(0, 0), (2, 0), (2, 1), (1, 1)], shares)
    inside = plate(model, (2.3, 0, 1.5), (2.4, 0, 1.5), (2.4, .5, 1.5), (2.3, .5, 1.5))
    reach = max(model.face_point(face, u, v)[0] for u in np.linspace(0., 1., 41) for v in np.linspace(0., 1., 41))
    assert bool(reach < low) is kept
    box = BoxVolume((low, -1., 1.), (3., 2., 3.))
    if kept:
        assert plan_volume_cut(model, box).operand_faces == (inside,)
    else:
        with pytest.raises(VolumeCutError, match=f"interior of face {face}"):
            plan_volume_cut(model, box)


@pytest.mark.parametrize("bent", [False, True])
def test_a_flat_patch_with_sides_of_several_edges_is_its_outline_only_when_they_are_straight(bent):
    """Else it counts as the patch between its sides: nothing says then that the outline holds it."""
    model = GeometryModel()
    ring_ = [(0, 0), (1.5, -.6 if bent else 0.), (2.4, 0), (2.6, .7) if bent else (2.2, .5), (2, 1), (0, 1)]
    corner = model.add_points([(x, y, 2.) for x, y in ring_])
    face = model.add_face_from_loop([OrientedEdge(model.add_line(corner[i], corner[(i + 1) % 6]), True) for i in range(6)], (0, 2, 4, 5),
                                    surface=CoonsSurface())
    places = np.array([model.face_point(face, u, v)[:2] for u in np.linspace(0., 1., 61) for v in np.linspace(0., 1., 61)])
    body, _whole = face_body(model, face, 1e-8)
    assert (len(body.points) == 1) is not bent
    assert not outside(body, [np.array((*place, 2.)) for place in places[::7]], 0.)


def stored_again(model, face, back, first=0):
    """The same face with the edges of the numbers ``back`` stored the other way, and its loops begun ``first`` edges later."""
    loops, number = [], 0
    for loop in (model.faces[face].loop, *model.faces[face].holes):
        uses = []
        for use in loop:
            if number in back:
                edge, curve = model.edges[use.edge], freeze_edge(model, use.edge)
                if isinstance(curve, LinePath):
                    use = OrientedEdge(model.add_line(edge.end, edge.start), not use.forward)
                elif isinstance(curve, BezierPath):
                    inner = model.add_points([tuple(map(float, point)) for point in curve.controls[-2:0:-1]])
                    use = OrientedEdge(model.add_spline(edge.end, inner, edge.start), not use.forward)
                else:
                    use = OrientedEdge(model.add_curve(edge.end, edge.start, backwards(curve)), not use.forward)
            uses.append(use)
            number += 1
        loops.append((*uses[first:], *uses[:first]))
    corners = tuple(sorted((corner - first) % len(loops[0]) for corner in model.faces[face].corners)) or None
    made = model.add_face_from_loop(loops[0], corners, surface=model.faces[face].surface)
    if loops[1:]:
        with model.transaction():
            model._put_entity("face", replace(model.faces[made], holes=tuple(loops[1:])))
    return made


def neighbour(model, kind, half):
    """A wall with one rim and a neighbour that has an opening round it, ``half`` as wide as its chart to each side."""
    square = [(.5 - half, .5 - half), (.5 + half, .5 - half), (.5 + half, .5 + half), (.5 - half, .5 + half)]
    if kind in PANELS:
        across = lambda point: np.array((point[2], point[1], point[0] + (-1. if kind == "cone" else 0.)))
        return lone_wall(model, .4, 6.), round_panel(model, kind, 3., -1., 2., -1.5, 1.5, opening=(.5 - half, .5 + half, .5 - half, .5 + half),
                                                     top={"cone": 3.4, "nurbs": 3.1}.get(kind), place=across)[0]
    if kind == "diamond":
        flat = spline_hoop(-1., 2., 3.)
        surface = NurbsSurface(6, 2, (0.,) * 7 + (1.,) * 7, (0.,) * 3 + (1.,) * 3, tuple(tuple(
            (float(3 * t - 1.5), float(point[1]), float(point[0])) for t in (0., .5, 1.)) for point in flat))
        return lone_wall(model, .4, 6.), trimmed_panel(model, surface, [UNIT, [
            (.5 - 2 * half, .5), (.5, .5 - 2 * half), (.5 + 2 * half, .5), (.5, .5 + 2 * half)]])
    lines_ = lambda chart: [model.add_line(corner[i], corner[(i + 1) % 4]) for corner in [model.add_points(
        [(3. * (s - .5), 3. * (t - .5), 2.) for s, t in chart])] for i in range(4)]
    face = model.add_face(lines_(UNIT), surface={"plane": Plane((0, 0, 2.), (1, 0, 0), (0, 1, 0)), "flat patch": CoonsSurface()}[kind])
    with model.transaction():
        model._put_entity("face", replace(model.faces[face], holes=(tuple(OrientedEdge(edge, True) for edge in lines_(square)),)))
    return lone_wall(model, .4, 6.), face


@pytest.mark.parametrize("half, kept", [(.22, True), (.12, False)])
@pytest.mark.parametrize("kind", [*PANELS, "diamond", "plane", "flat patch"])
def test_an_opening_counts_whichever_way_its_edges_are_stored(kind, half, kept):
    model = GeometryModel()
    wall_, face = neighbour(model, kind, half)
    ways = [((), 0), ((), 1), ((), 2), ((), 3), *(((i,), i % 4) for i in range(8)), (range(8), 0), ((0, 2, 5, 6), 3)]
    for back, first in ways:
        assert clear(model, (("face", wall_), ("face", stored_again(model, face, back, first))), 1e-8) is kept, (back, first)
    if kept:
        found = stored_again(model, face, range(8), 1)
        assert plan_intersections(model, [model.handle("face", item) for item in (wall_, found)], policy=POLICY).arrangements == ()


@pytest.mark.parametrize("kind", ["warped", "bent patch", "ruled", "one rim"])
def test_a_neighbour_without_openings_counts_whichever_way_its_edges_are_stored(kind):
    for aside, kept in ((1.2, True), (.95, False)):
        model = GeometryModel()
        if kind == "warped":
            corner = model.add_points([(aside + 1, -2, 1), (aside - 1, 2, 1), (aside + 1, 2, 3), (aside - 1, -2, 3)])
            face = model.add_face([model.add_line(corner[i], corner[(i + 1) % 4]) for i in range(4)], surface=CoonsSurface())
        elif kind == "bent patch":
            face = bent_patch(model, lambda x, y, z: (aside + .4 - z, y - .5, x + 1.))
        elif kind == "ruled":
            rails = [np.column_stack((hoop(np.linspace(0., 3., 33), radius), np.full(33, z))) for radius, z in zip((1.9, 1.3 if kept else .8), (1., 3.))]
            ends = [model.add_points([tuple(map(float, rail[i])) for i in (0, 16, 32)]) for rail in rails]
            face = model.add_face([model.add_arc(*ends[0]), model.add_line(ends[0][2], ends[1][2]), model.add_arc(*ends[1][::-1]),
                                   model.add_line(ends[1][0], ends[0][0])], surface=RuledSurface(*rails))
        else:
            face = lone_wall(model, .5, 4., lambda point: np.asarray(point) + (aside + .5, 0., 0.))
        wall_ = lone_wall(model)
        for back, first in [((), 0), ((), 1), ((), 2), ((), 3), ((0,), 0), ((1,), 1), ((2,), 2), ((3,), 3), (range(4), 0), ((0, 1), 2)]:
            made = stored_again(model, face, back, first)
            assert clear(model, (("face", wall_), ("face", made)), 1e-8) is kept, (aside, back, first)


# ---- review round 17: a profile can close in a part of it, whatever part the surface is stored with


LOOPED = ((9., -18., 0.), (-7., 26., 0.), (-7., -26., 0.), (9., 18., 0.))        # the same place at 1/4 and 3/4, goes on at both ends


def looped_wall(model, stored=(.25, .75), low=0., heights=(0., 1.), gap=0.):
    """A wall round the closed part of ``LOOPED`` with one rim, its bottom. ``gap``: how far the two ends of that part are from each
    other; the rim closes in the middle between them."""
    controls = np.array(LOOPED)
    controls[3, 1] += 64 / 26 * gap                                              # moves the place at 3/4 by 27/64 of it, at 1/4 by 1/64
    path, up = BezierPath(tuple(map(tuple, controls))), np.array((0., 0., low))
    parts = [np.array(path.subcurve(a, a + .125).controls) + up for a in (.25, .375, .5, .625)]
    middle = (parts[0][0] + parts[3][-1]) / 2
    corner = model.add_points([tuple(map(float, point)) for point in (middle, *(part[0] for part in parts[1:]))])
    return model.add_face([model.add_spline(corner[i], model.add_points([tuple(map(float, point)) for point in part[1:-1]]), corner[
        (i + 1) % 4]) for i, part in enumerate(parts)], surface=ExtrudedSurface(BezierDirectrix(path.controls), (0., 0., 2.), stored, heights))


def noticed(model, first, second, box):
    """Whether a pair is seen by the planner, the survey, the strict audit and (the first face) by the volume cut."""
    found = []
    try:
        found.append(bool(plan_intersections(model, operands(model), policy=POLICY).arrangements))
    except GeometryError as error:
        found.append(INTERIOR in str(error))
    found.append({("face", first), ("face", second)} in [set(item.operands) for item in survey_intersections(
        model, operands(model), policy=POLICY).refused])
    found.append(not strict_audit(model).clean)
    try:
        found.append(first in plan_volume_cut(model, box).operand_faces)
    except VolumeCutError as error:
        found.append(error.code == "VOLUME_SURFACE_UNSUPPORTED")
    return found


@pytest.mark.parametrize("stored, low, heights", [
    ((.25, .75), 0., (0., 1.)), ((.75, .25), 0., (1., 0.)), ((0., 1.), 0., (0., 1.)), ((.2, .8), 0., (0., 1.)), ((.4, .6), 0., (0., 1.)),
    ((.25, .75), 4., (0., 1.))], ids=["that part", "turned round", "all", "more", "less than the face", "below the rim"])
def test_a_wall_on_the_closed_part_of_a_profile_is_seen_by_all(stored, low, heights):
    """Finding 1. Not the ends of the whole spline decide, nor those of the stored part: the face can lie anywhere on the profile."""
    model = GeometryModel()
    wall_, z = looped_wall(model, stored, low, heights), 1. + .5 * low
    through = plate(model, (-3.2, -.3, z - .3), (-2.8, -.3, z - .3), (-2.8, .3, z + .3), (-3.2, .3, z + .3))
    far_beam(model)
    assert noticed(model, wall_, through, BoxVolume((-3.1, -.1, z - .1), (-2.9, .1, z + .1))) == [True] * 4


def test_a_profile_closes_when_one_edge_can_be_at_both_of_its_ends():
    """The model takes an edge that is 1e-8 m off the surface: the rim closes where the profile is 1.5e-8 m short of it."""
    model = GeometryModel()
    wall_ = looped_wall(model, gap=1.5e-8)
    through = plate(model, (-3.2, -.3, .7), (-2.8, -.3, .7), (-2.8, .3, 1.3), (-3.2, .3, 1.3))
    far_beam(model)
    assert noticed(model, wall_, through, BoxVolume((-3.1, -.1, .9), (-2.9, .1, 1.1))) == [True] * 4


@pytest.mark.parametrize("corners, center", [
    (((-1.8, -.3, .8), (-1.2, -.3, .8), (-1.2, .3, 1.2), (-1.8, .3, 1.2)), (-1.5, 0., 1.)),                   # inside the wall
    (((-3.6, -.3, .8), (-3.05, -.3, .8), (-3.05, .3, 1.2), (-3.6, .3, 1.2)), (-3.3, 0., 1.)),                 # beside it
    (((1., -1.5, .8), (3., -1.5, .8), (3., 1.5, 1.2), (1., 1.5, 1.2)), (2., 0., 1.))],                      # across the ends of the profile
    ids=["inside", "beside", "across the rest of the profile"])
@pytest.mark.parametrize("stored", [(.25, .75), (0., 1.)])
def test_the_rest_of_the_profile_is_no_wall(stored, corners, center):
    model = GeometryModel()
    looped_wall(model, stored)
    other = plate(model, *corners)
    far_beam(model)
    assert plan_intersections(model, operands(model), policy=POLICY).arrangements == ()
    assert survey_intersections(model, operands(model), policy=POLICY).refused == ()
    assert strict_audit(model).clean
    box = BoxVolume(tuple(np.subtract(center, .05)), tuple(np.add(center, .05)))
    assert plan_volume_cut(model, box).operand_faces == (other,)


@pytest.mark.parametrize("stored", [(.25, .75), (0., 1.), (.4, .6)])
def test_a_wall_with_two_rims_on_the_closed_part_of_a_profile_is_enclosed(stored):
    from anygeometry._whole_face_reach import beyond_edges
    surface = ExtrudedSurface(BezierDirectrix(LOOPED), (0., 0., 2.), stored)
    path = BezierPath(LOOPED)
    ring_ = lambda z, a=.25, b=.75: [(BezierPath(tuple((x, y, z) for x, y, _z in path.subcurve(a + i * (b - a) / 4, a + (i + 1) * (
        b - a) / 4).controls)), True) for i in range(4)]
    low, high = ring_(0., .1, .6), ring_(1., .1, .6)
    side = lambda one, other: (LinePath(tuple(map(float, one)), tuple(map(float, other))), True)
    panel = [*low, side(low[-1][0].evaluate(1.), high[-1][0].evaluate(1.)), *[(curve, False) for curve, _f in reversed(high)],
             side(high[0][0].evaluate(0.), low[0][0].evaluate(0.))]
    assert beyond_edges(surface, [ring_(0.)], 1e-9, boxed=False) is not None
    assert beyond_edges(surface, [ring_(0.), ring_(1.)], 1e-9, boxed=False) is None
    assert beyond_edges(surface, [panel], 1e-9, boxed=False) is None


@pytest.mark.parametrize("turned", [False, True])
def test_a_sampled_wall_on_the_closed_part_of_its_rail_counts_as_a_whole(turned):
    """The same for a ruled surface with parallel lines, which the strict audit and the volume cut hold with this body."""
    from anygeometry._whole_face_reach import ruled_body
    rail = np.array(((2., -2, 0), (0, 0, 0), (-1, 1, 0), (-3, 1, 0), (-3, -1, 0), (-1, -1, 0), (0, 0, 0), (2, 2, 0)))[::-1 if turned else 1]
    surface = RuledSurface(rail, rail + (0, 0, 2.))
    rim = lambda z: straight(*((x, y, z) for x, y, _z in rail[1:-2]))
    panel = straight((-1, 1, 0), (-3, 1, 0), (-3, 1, 1), (-1, 1, 1))
    assert ruled_body(surface, [rim(0.)], 1e-9) is not None
    assert ruled_body(surface, [rim(0.), rim(1.)], 1e-9) is None and ruled_body(surface, [panel], 1e-9) is None


def test_what_a_profile_closes_is_found_wherever_it_is():
    """Against the crossings of a fine polygon, for random profiles; and every closed part has a place that it goes round."""
    from anygeometry._whole_face_reach import _closed_support
    rng, seen = np.random.default_rng(4), [0, 0]
    for number in range(60):
        controls = rng.normal(size=(int(rng.integers(3, 7)), 2)) * (1., (1., .1)[number % 2])
        path = BezierPath(tuple((float(x), float(y), 0.) for x, y in controls))
        points = path.evaluate(np.linspace(0., 1., 401))[:, :2]
        start, step = points[:-1], np.diff(points, axis=0)
        one, two = np.triu_indices(400, 2)
        cross = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        met = (cross(step[one], start[two] - start[one]) * cross(step[one], start[two] + step[two] - start[one]) < 0) & (
            cross(step[two], start[one] - start[two]) * cross(step[two], start[one] + step[one] - start[two]) < 0)
        found = _closed_support(ExtrudedSurface(BezierDirectrix(path.controls), (0., .2, 1.), (.3, .4)), 1e-9)
        assert (found is not None) == bool(np.any(met)), number
        seen[bool(np.any(met))] += 1
        if found is not None:
            assert found[4] == pytest.approx((one[met].min() / 400, two[met].max() / 400), abs=.01), number
    assert min(seen) > 10


# ---- an independent look: a place that the model counts to a face lies in the body that a proof uses for it


def off_the_hull(place, corners, exact=False):
    """How far a place is from a mean of some corners: of the one that is nearest, the sum over the coordinates (the simplex method,
    in floating point, infinite when that does not settle, or in fractions)."""
    kind, tiny = (object, 0) if exact else (float, 1e-13)
    number = np.vectorize(Fraction, otypes=[object]) if exact else np.asarray
    first, count = int(np.argmin(np.sum(np.abs(corners - place), axis=1))), len(corners)
    net, wanted = number(corners.astype(float)) - number(corners[first].astype(float)), number(place.astype(float)) - number(corners[first].astype(float))
    size = 1 if exact else float(np.max(np.abs(net))) or 1.
    net = np.concatenate((np.concatenate((net / size, np.eye(3, dtype=int), -np.eye(3, dtype=int))).T, [[1] * count + [0] * 6]))
    net, wanted, cost, one = (number(item) for item in (net, np.append(wanted / size, 1), np.array([0] * count + [1] * 6), np.eye(4, dtype=int)))
    basis = [first, *(count + k + 3 * int(wanted[k] < 0) for k in range(3))]
    for turn in range(4000 if exact else 200):
        try:
            rows = np.concatenate((net[:, basis], one if exact else np.linalg.inv(net[:, basis])), axis=1)
        except np.linalg.LinAlgError:
            return math.inf
        for k in range(4 if exact else 0):                                      # Gauss and Jordan
            pivot = k + int(np.argmax(np.abs(rows[k:, k])))
            rows[[k, pivot]] = rows[[pivot, k]]
            rows[k] = rows[k] / rows[k, k]
            for other in range(4):
                if other != k:
                    rows[other] = rows[other] - rows[other, k] * rows[k]
        share = rows[:, 4:] @ wanted
        gain = (cost[basis] @ rows[:, 4:]) @ net - cost
        new = int(np.argmax(gain)) if turn < 150 else int(np.argmax(gain > tiny))                  # Bland's rule ends
        if not gain[new] > tiny:
            break
        step = rows[:, 4:] @ net[:, new]
        out = min(((max(share[k], 0) / step[k], basis[k], k) for k in range(4) if step[k] > 1e4 * tiny), default=None)
        if out is None:
            return math.inf
        basis[out[2]] = new
    else:
        assert not exact
        return math.inf
    own = [(basis[k], share[k]) for k in range(4) if basis[k] < count and share[k] > 0]
    total = sum(part for _corner, part in own)
    mean = sum((part / total * net[:3, corner] for corner, part in own), np.zeros(3, dtype=kind)) - wanted[:3]
    return float(np.sum(np.abs(mean))) * size


def outside(body, places, room):
    """The places that lie in no cell of a body, with how far they are off (summed over the coordinates) and its error."""
    low, high = body.points.min(axis=1), body.points.max(axis=1)
    reach, found = body.error * (1 + 1e-6) + room, []
    for place in places:
        near = np.flatnonzero(np.all((low - reach <= place) & (high + reach >= place), axis=1))
        if not any(off_the_hull(place, body.points[cell]) <= reach for cell in near):
            off = [off_the_hull(place, body.points[cell], True) for cell in near]
            least = min(off, default=math.inf)
            # The error of a body is one per coordinate: the cell may be moved to every corner of a cube.
            cube = reach * np.stack(np.meshgrid(*[(-1., 1.)] * 3), axis=-1).reshape(-1, 1, 3)
            if not any(some <= reach or some <= 3 * reach and not off_the_hull(place, (body.points[cell] + cube).reshape(-1, 3), True)
                       for some, cell in zip(off, near)):
                found.append((tuple(place), least, reach))
    return found


def in_loops(loops, s, t):
    """Whether places of a chart lie in the first of some polygons (``None``: everywhere) and in no other."""
    def one(loop):
        inside = np.zeros(s.shape, dtype=bool)
        for (a, c), (b, d) in zip(loop, [*loop[1:], loop[0]]):
            if c != d:
                inside ^= ((c <= t) != (d <= t)) & (s < a + (t - c) / (d - c) * (b - a))
        return inside
    kept = np.ones(s.shape, dtype=bool) if loops[0] is None else one(loops[0])
    for loop in loops[1:]:
        kept &= ~one(loop)
    return kept


MATERIAL = ["cylinder", "cone", "ellipse", "spline", "nurbs", "plane", "ruled", "flat patch", "warped", "bent patch",
            "cylinder wall", "cone wall", "ellipse wall", "spline wall", "cone with its point", "spline part", "spline part wall", "nurbs part"]

SEEDS = {"ellipse": (0, 2, 15, 18), "nurbs": (0, 101, 146), "flat patch": (0, 93, 97), "ruled": (0, 1, 2, 3)}  # with those that found something


class Sheet:
    """A random face of one kind: a surface ``at(s, t)`` over the unit square and loops there, with narrow strips of 1e-7 to 1e-3 m
    between its outline and its openings, each edge stored either way, each loop begun anywhere."""

    def __init__(self, kind, seed):
        self.rng = rng = np.random.default_rng((29, seed, MATERIAL.index(kind)))
        self.kind, self.whole, self.part = kind, kind.endswith("wall") or kind == "cone with its point", " part" in kind
        self.family = {"cone with its point": "cone"}.get(kind, kind.split()[0])
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        turn = turn * np.linalg.det(turn) if seed % 3 else np.eye(3)
        moved = rng.normal(size=3) * (0. if seed % 3 == 0 else 600. if seed % 3 == 1 else 1.)
        if self.part and seed % 3 == 1:
            moved *= 1000. / np.linalg.norm(moved)
        self.place = lambda point: np.asarray(point, dtype=float) @ turn.T + moved
        self.way = lambda point: np.asarray(point, dtype=float) @ turn.T
        self.size, self.high = 10 ** rng.uniform(-.7, 1.), 10 ** rng.uniform(-.7, 1.)
        self.start, self.sweep = rng.uniform(0., 6.), math.tau if self.whole else rng.uniform(.3, 5.5)
        self.model, self.surface, self.less = GeometryModel(), None, False
        self.stations = [np.linspace(0., 1., 5).tolist() if self.family in ("cylinder", "cone", "ellipse") else [], []]
        getattr(self, "_" + self.family)()

    def _round(self, first, second, u, v):
        """Rings of the sizes ``first`` to ``second`` along ``u`` and ``v``."""
        u, v, up = self.way(u), self.way(v), self.way((0., 0., self.high))
        size = lambda t: first + t * (second - first)
        middle = lambda t: self.place((0., 0., 0.)) + t * up
        self.at = lambda s, t: middle(t) + size(t) * (math.cos(self.start + s * self.sweep) * u + math.sin(self.start + s * self.sweep) * v)
        self.along = lambda s0, s1, t: EllipticArc(tuple(middle(t)), tuple(size(t) * u), tuple(size(t) * v), self.start + s0 * self.sweep,
                                                   (s1 - s0) * self.sweep)
        return u, v, up

    def _cylinder(self):
        _u, _v, up = self._round(self.size, self.size, (1., 0, 0), (0, 1., 0))
        self.surface = Cylinder(self.place((0., 0, 0)), up, self.seam(), self.size, self.high)

    def _cone(self):
        other = 0. if self.kind == "cone with its point" else self.size * self.rng.uniform(.05, 3.)
        _u, _v, up = self._round(self.size, other, (1., 0, 0), (0, 1., 0))
        self.surface = Cone(self.place((0., 0, 0)), up, self.seam(), self.size, other, self.high)

    def seam(self):
        """Beside the face: no loop of a panel goes over it."""
        angle = self.start - (math.tau - self.sweep) / 2
        return self.way((math.cos(angle), math.sin(angle), 0.))

    def _ellipse(self):
        flat = 10 ** self.rng.uniform(*((-7., -5.5) if self.rng.random() < .4 else (-6., 0.)))
        if flat < .1 and not self.whole:                                         # the model takes no loop that nearly meets itself
            self.start, self.sweep = self.rng.uniform(-1., -.3), self.rng.uniform(.6, 1.6)
        u, v, up = self._round(1., 1., (self.size, 0, 0), (0, self.size * flat, 0))
        self.surface = ExtrudedSurface(EllipseDirectrix(tuple(self.place((0., 0, 0))), tuple(u), tuple(v), self.start, self.sweep), tuple(up))

    def _spline(self):
        if self.part:
            return self._spline_part()
        count = int(self.rng.integers(4, 8))
        if self.whole:
            angle = np.linspace(0., math.tau, count + 1)
            flat = self.size * self.rng.uniform(.7, 1.5, (count + 1, 1)) * np.stack((np.cos(angle), np.sin(angle)), axis=1)
            flat[-1] = flat[0]
        else:
            flat = self.size * np.stack((np.linspace(0., 2., count), self.rng.uniform(-1., 1., count)), axis=1)
        rise = flat @ self.rng.uniform(-.7, .7, 2)
        up = self.way((0., 0, self.high))
        controls = self.place(np.column_stack((flat, rise)))
        self.surface = ExtrudedSurface(BezierDirectrix(tuple(map(tuple, controls.tolist()))), tuple(up))
        curve = lambda t: BezierPath(tuple(map(tuple, (controls + t * up).tolist())))
        self.at = lambda s, t: np.asarray(curve(t).evaluate(float(s)))
        self.along = lambda s0, s1, t: curve(t).subcurve(s0, s1)

    def _spline_part(self):
        """A part of a profile, for a wall one that closes while the profile goes on at both ends; the surface is stored with that
        part, with more, with less, or the other way round. Some parts go through their own middle."""
        rng, count = self.rng, int(self.rng.integers(4, 7))
        if self.whole:
            angle = np.linspace(0., math.tau, count + 1)
            flat = rng.uniform(.7, 1.5, (count + 1, 1)) * np.stack((np.cos(angle), np.sin(angle)), axis=1)
            flat[-1] = flat[0]
            before, after = rng.uniform(.02, .25, 2) * (rng.random(2) < .8)
            if rng.random() < .3:                                                # the third control is moved until it does
                share = [math.comb(count, i) * .5 ** count - 1 / (count + 1) for i in range(count + 1)]
                flat[2] -= np.array(share) @ flat / share[2]
        else:
            flat = np.stack((np.linspace(0., 2., count + 1), rng.uniform(-1., 1., count + 1)), axis=1)
            before, after = -rng.uniform(0., .45, 2) * (rng.random(2) < .8)
        ends, steps = (-before, 1. + after), []
        for last in range(count + 1):                                            # the profile from the one end to the other
            rows = self.size * flat
            for step in range(count):
                rows = rows[:-1] + ends[step < last] * (rows[1:] - rows[:-1])
            steps.append(rows[0])
        low, high = (0., 1.) if not self.whole else (before / (1. + before + after), (1. + before) / (1. + before + after))
        if not self.whole:                                                       # the profile is all of it, the face a part
            steps, low, high = self.size * flat, -before, 1. + after
        flat, rise = np.array(steps), np.array(steps) @ rng.uniform(-.7, .7, 2)
        up, controls = self.way((0., 0, self.high)), self.place(np.column_stack((flat, rise)))
        a, b = rng.uniform(0., low) if low else 0., rng.uniform(high, 1.) if high < 1. else 1.
        stored = [(low, high), (0., 1.), (a, b), (low + .3 * (high - low), low + .6 * (high - low))][int(rng.integers(0, 4))]
        self.less = min(stored) > low or max(stored) < high
        self.surface = ExtrudedSurface(BezierDirectrix(tuple(map(tuple, controls.tolist()))), tuple(up), stored[::int(rng.choice((1, -1)))],
                                       (0., 1.)[::int(rng.choice((1, -1)))])
        curve = lambda t: BezierPath(tuple(map(tuple, (controls + t * up).tolist())))
        self.at = lambda s, t: np.asarray(curve(t).evaluate(float(low + s * (high - low))))
        self.along = lambda s0, s1, t: curve(t).subcurve(low + s0 * (high - low), low + s1 * (high - low))

    def _nurbs(self):
        def knots(degree):
            inner = sorted(10 ** self.rng.uniform(-12., -.1, int(self.rng.integers(0, 3))))
            return (0.,) * (degree + 1) + tuple(map(float, inner)) + (1.,) * (degree + 1)
        degrees = self.rng.integers(1, 4, 2).tolist()
        degrees = [2, degrees[1]] if max(degrees) == 1 else degrees
        rows = [knots(degree) for degree in degrees]
        count = [len(row) - degree - 1 for row, degree in zip(rows, degrees)]
        x, y = np.meshgrid(*(np.linspace(0., self.size, n) for n in count), indexing="ij")
        net = self.place(np.stack((x, y, self.rng.uniform(-.4, .4, x.shape) * self.size), axis=-1))
        weights = None if self.rng.random() < .5 else tuple(map(tuple, self.rng.uniform(.3, 3., x.shape).tolist()))
        stored = [tuple(self.rng.random(2).tolist()) for _ in range(2)] if self.part else ()
        self.surface = NurbsSurface(*degrees, *rows, tuple(tuple(map(tuple, row)) for row in net.tolist()), weights, *stored)
        self.at = lambda s, t: np.asarray(self.surface.evaluate(float(s), float(t)))

    def _plane(self):
        o, u, v = self.rng.normal(size=(3, 3)) * self.size
        self.surface = Plane(tuple(self.place(o)), tuple(self.way(u)), tuple(self.way(v)))
        self.at = lambda s, t: self.place(o + s * u + t * v)

    def _ruled(self):
        n = int(self.rng.integers(2, 7))
        x = np.linspace(0., self.size, n)
        rails = [self.place(np.stack((x, np.full(n, y), self.rng.uniform(-.2, .2, n) * self.size), axis=1)) for y in (0., self.high)]
        self.surface, self.stations = RuledSurface(*rails), [np.linspace(0., 1., n).tolist(), []]
        self.at = lambda s, t: np.asarray(self.surface.evaluate(float(s), float(t)))

    def _quad(self, rise=0.):
        corners = np.array(((0., 0.), (1., 0.), (1., 1.), (0., 1.))) + self.rng.uniform(-.3, .3, (4, 2))
        if not rise and self.rng.random() < .7:                                  # a quadrangle far from a square, turned outwards
            angle = np.cumsum(self.rng.uniform(.3, 2.5, 4))
            corners = np.stack((np.cos(angle / angle[-1] * 5.8), np.sin(angle / angle[-1] * 5.8)), axis=1) * (1., self.rng.uniform(.2, 1.))
        return self.place(self.size * np.column_stack((corners, self.rng.uniform(-rise, rise, 4) if rise else np.full(4, .3))))

    def _flat(self):
        a, b, c, d = self._quad()
        def side(p, q):
            share = np.linspace(0., 1., int(self.rng.integers(2, 6)))
            if self.rng.random() < .7:
                share[1:-1] = np.sort(self.rng.random(len(share) - 2)) ** 10 ** self.rng.uniform(-1.5, 1.5)
            return p + share[:, None] * (q - p)
        self.corners = a, b, c, d
        self.surface = CoonsSurface(bottom=side(a, b), right=side(b, c), top=side(d, c), left=side(a, d))
        self.at = lambda s, t: self.surface.evaluate(float(s), float(t))
        self.stations = [sorted({float(mark) for side in pair for mark in np.linspace(0., 1., len(side))}) for pair in (
            (self.surface.bottom, self.surface.top), (self.surface.left, self.surface.right))]

    def _warped(self):
        self.corners, self.surface = self._quad(.5), CoonsSurface()

    _bent = _warped

    def edge(self, p, q):
        """The edge of the model from ``p`` to ``q`` of the chart; a line where nothing else is needed."""
        if self.family == "nurbs":
            return CurveOnSurface(self.surface, NurbsCurve(1, (0., 0., 1., 1.), (p, q)))
        if self.family in ("plane", "ruled", "flat", "warped") or p[0] == q[0]:
            return None
        return self.along(p[0], q[0], p[1])

    def width(self, p, axis, sign, wanted):
        """How far along an axis of the chart a place is ``wanted`` away."""
        low, high, here = 0., 1. if sign < 0 else 1., self.at(*p)
        room = (p[axis] if sign < 0 else 1. - p[axis])
        for _ in range(60):
            half = (low + high) / 2 if low else high * 1e-3 if high > 1e-15 else high / 2
            there = list(p)
            there[axis] += sign * half * room
            low, high = (low, half) if np.linalg.norm(self.at(*there) - here) > wanted else (half, high)
        return high * room

    def loops(self):
        rng, narrow = self.rng, 10 ** self.rng.uniform(-7., -3.)
        box = lambda a, b, c, d: [(a, c), (b, c), (b, d), (a, d)]
        if self.family in ("warped", "bent"):
            return [box(0., 1., 0., 1.)]
        a, b = np.sort(rng.uniform(.15, .85, 2)).tolist()
        c, d = np.sort(rng.uniform(.15, .85, 2)).tolist()
        b, d = max(b, a + .05), max(d, c + .05)
        if self.whole:
            half = rng.uniform(0., .5) if self.kind != "cone with its point" else 0.
            c, d = half + (.9 - half) * c, half + (.9 - half) * d
            openings = [box(a / 2, b / 2, c, d)]
            if rng.random() < .5:
                openings.append(box(b / 2 + self.width((b / 2, c), 0, 1, narrow), .9, c, d))
            self.rim = half
            return [None, *(openings if rng.random() < .8 else [])]
        shape = int(rng.integers(0, 6))
        if shape == 0:
            made = [box(0., 1., 0., 1.)]
        elif shape == 1:                                                         # a notch
            made = [[(0., 0.), (1., 0.), (1., 1.), (b, 1.), (b, c), (a, c), (a, 1.), (0., 1.)]]
        elif shape == 2:                                                         # a strip beside an opening
            if rng.random() < .5:
                a = self.width((0., .5), 0, 1, narrow)
            else:
                c = self.width((.5, 0.), 1, 1, narrow)
            made = [box(0., 1., 0., 1.), box(a, b, c, d)]
        elif shape == 3:                                                         # a strip between two openings
            made = [box(0., 1., 0., 1.), box(a, b, c, d), box(b + self.width((b, c), 0, 1, narrow), .95, .1, d)]
        elif shape == 4:                                                         # nothing but a strip, or a tongue
            made = [box(a, a + self.width((a, c), 0, 1, narrow), c, d)] if rng.random() < .5 else [
                [(0., 0.), (1., 0.), (1., c), (a + self.width((a, c), 0, 1, narrow), c), (a + self.width((a, c), 0, 1, narrow), 1.), (a, 1.), (a, c), (0., c)]]
        else:
            made = [box(0., 1., 0., 1.), box(a, b, c, d)]
        if self.family in ("nurbs", "plane") and len(made) > 1 and rng.random() < .3:
            made[1] = [(a, .5), (.5, .1), (.9, .5), (.5, .9)]
            del made[2:]
        return made

    def put(self):
        model, rng = self.model, self.rng
        self.made = self.loops()
        if self.family in ("flat", "warped", "bent"):
            corner = model.add_points([tuple(map(float, point)) for point in self.corners])
            curve = lambda i, a, b: None
            if self.family == "bent":
                inner = [((self.corners[i] + self.corners[(i + 1) % 4]) / 2 + rng.normal(size=3) * .2 * self.size) for i in range(4)]
                curve = lambda i, a, b: BezierPath((tuple(a), tuple(map(float, inner[i])), tuple(b)))
            uses = []
            for i in range(4):
                a, b = i, (i + 1) % 4
                uses.append(self.oriented(corner[a], corner[b], curve(i, model.vertex_position(corner[a]), model.vertex_position(corner[b]))))
            loops = [uses, *(self.ring(loop) for loop in self.made[1:])]
            face = model.add_face_from_loop(uses, (0, 1, 2, 3), surface=self.surface)
        elif self.whole:
            marks = np.linspace(0., 1., 5).tolist()
            loops = [self.ring([(s, self.rim) for s in marks[:-1]], closed=True), *(self.ring(loop) for loop in self.made[1:])]
            face = model.add_face_from_loop(loops[0], surface=self.surface)
        else:
            loops = [self.ring(loop) for loop in self.made]
            face = model.add_face_from_loop(loops[0], surface=self.surface)
        made = replace(model.faces[face], holes=tuple(map(tuple, loops[1:])))
        if loops[1:] and self.whole:                                             # what the model does not take, but can have stored
            model._entity_store("face")[face] = made
        elif loops[1:]:
            with model.transaction():
                model._put_entity("face", made)
        self.face = face
        if self.family in ("warped", "bent"):
            self.at = lambda s, t: model.face_point(face, float(s), float(t))
        return face

    def oriented(self, a, b, curve):
        """An edge from one vertex to another, stored either way."""
        model = self.model
        if self.rng.random() < .5:
            return OrientedEdge(model.add_line(a, b) if curve is None else self.kept(a, b, curve), True)
        return OrientedEdge(model.add_line(b, a) if curve is None else self.kept(b, a, backwards(curve)), False)

    def kept(self, a, b, curve):
        if isinstance(curve, BezierPath):
            inner = self.model.add_points([tuple(map(float, point)) for point in curve.controls[1:-1]])
            return self.model.add_spline(a, inner, b)
        return self.model.add_curve(a, b, curve)

    def ring(self, loop, closed=False):
        if not closed:                                                           # sampled lines bend at their stations; short arcs
            loop = [place for p, q in zip(loop, [*loop[1:], loop[0]]) for place in (p, *(
                tuple(p[k] if p[k] == q[k] else mark for k in (0, 1)) for axis in (0, 1) if p[1 - axis] == q[1 - axis]
                for mark in sorted((mark for mark in self.stations[axis] if min(p[axis], q[axis]) + 1e-9 < mark < max(p[axis], q[axis]) - 1e-9),
                                   reverse=q[axis] < p[axis])))]
        first = int(self.rng.integers(len(loop)))
        loop = [*loop[first:], *loop[:first]]
        corner = self.model.add_points([tuple(map(float, self.at(*place))) for place in loop])
        ends = [*loop[1:], loop[0]]
        if closed:
            ends = [(q[0] + 1. if q[0] < p[0] else q[0], q[1]) for p, q in zip(loop, ends)]
        uses = [self.oriented(corner[i], corner[(i + 1) % len(loop)], self.edge(p, q)) for i, (p, q) in enumerate(zip(loop, ends))]
        return uses if self.rng.random() < .5 else [OrientedEdge(use.edge, not use.forward) for use in reversed(uses)]

    def places(self, count):
        """Places of the material, many of them in its narrow strips and close to its edges; found without the code of the proofs."""
        rng, taken = self.rng, []
        for axis in (0, 1):
            corners = np.unique([0., 1., *self.stations[axis], *(place[axis] for loop in self.made if loop for place in loop)])
            middle = (corners[1:] + corners[:-1]) / 2
            beside = np.concatenate([corners + sign * 10 ** rng.uniform(-12., -2., len(corners)) for sign in (1, -1)])
            pool = [middle, beside, rng.random(len(corners) + 4)]
            taken.append(np.clip(np.array([rng.choice(pool[i]) for i in rng.integers(0, 3, 4 * count)]), 0., 1.))
        s, t = taken
        kept = in_loops([None if self.whole else self.made[0], *self.made[1:]], s, t)
        found = [self.at(*place) for place in zip(s[kept], t[kept])][:count]
        model, asked = self.model, 0
        for place in zip(s[:count // 8], t[:count // 8]):                        # and what the model itself says
            if self.whole or self.less:                                          # it takes places outside the stored range for its ends
                break
            try:
                own = model.face_local_uv(self.face, self.at(*place))
                if model.face_contains_uv(self.face, own):
                    found.append(model.face_point(self.face, *own))
                asked += 1
            except GeometryError:
                pass
        self.asked = asked
        return np.array(found).reshape(-1, 3)


def backwards(curve):
    if isinstance(curve, EllipticArc):
        return replace(curve, start_angle=curve.start_angle + curve.sweep_angle, sweep_angle=-curve.sweep_angle)
    if isinstance(curve, BezierPath):
        return BezierPath(curve.controls[::-1])
    return CurveOnSurface(curve.support, replace(curve.pcurve, controls=curve.pcurve.controls[::-1]))


def bodies_of(sheet, places):
    """Every body that a proof can use for a face: its hull and its material, coarse and fine, also as asked for beside a place."""
    body, _whole = face_body(sheet.model, sheet.face, 1e-8)
    yield "hull", body
    yield "finer hull", body.finer()
    for name, other in (("material", None), ("material beside a place", Body([[places[0]]], 1e-3))):
        part = body.parts(other)
        yield name, part
        yield "finer " + name, part.finer()


@pytest.mark.parametrize("kind", MATERIAL)
def test_what_the_model_counts_to_a_face_lies_in_every_body_a_proof_uses_for_it(kind):
    """Review round 16 found material that no cell held: in a strip of a whole turn, in a gap between two lines of a chart, beyond
    the outline of a flat patch. The places come from the surface and the trim, and from the model, not from the code of the proofs."""
    seen = 0
    for seed in SEEDS.get(kind, (0, 1, 2)):
        sheet = Sheet(kind, seed)
        try:
            sheet.put()
        except GeometryError:                                                    # a strip that the model does not take
            continue
        places = sheet.places(24)
        for name, body in bodies_of(sheet, places):
            assert body.usable and not outside(body, places, 1.01e-9), (seed, name)
        seen += len(places)
    assert seen > 30
