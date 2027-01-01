"""A deck that goes through a dome without touching its edges is cut also when other parts are in the call.

Until 2026-12-31 only the two faces alone were cut; with anything else in the call the planner refused. The tables were
written by hand, before the code: every piece with its corners in order, its openings and the face it comes from."""
import math
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import (AttachmentEvidence, AttachmentKind, AttachmentTargetKind, ConnectionIntent, GeometryModel, OrientedEdge,
                         ParameterRange, apply_intersections, plan_intersections)
from anygeometry.entities import EntityRef
from anygeometry.errors import GeometryError
from anygeometry.joint_edges import query_joint_edge
from anygeometry.serialization import from_dict, to_dict
from anygeometry.surfaces import Plane

from closed_ring_models import (POLICY, area, beam, circle, cut, deck, dome, far_beam, is_ring, loop, operands, opening, outline,
                                paraboloid, patch, pieces, pipe, plate, segment, sense, shell, surface, users, with_hole)

EDGE = ((0., 0., 0.), (4., 0., 0.), (4., 4., 0.), (0., 4., 0.))                 # the outline of the dome


def flat(z, low=(-1., -1.), high=(5., 5.)):
    (a, b), (c, d) = low, high
    return (a, b, z), (c, b, z), (c, d, z), (a, d, z)


def upright(x, y0, y1, z0, z1):
    return (x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)


def ring(z, sense=1):
    return "ring", z, sense


def row(name, outer, *holes):
    return name, outer, frozenset(holes)


DOME = [row("dome", EDGE, ring(.6, -1)), row("dome", ring(.6))]
DECK = [row("deck", flat(.6), ring(.6, -1)), row("deck", ring(.6))]
RIM = ("deck", "deck", "dome", "dome")


def nothing(model):
    return {}


def beam_far(model):
    far_beam(model)
    return {}


def plate_far(model):
    return dict(far=plate(model, *flat(9., (20., 0.), (24., 4.))))


def bulkhead_beside(model):
    return dict(wall=plate(model, *upright(4.5, -2., 6., -1., 3.)))


def stiffener(model):
    beam(model, (-1, 4.6, .6), (5, 4.6, .6))
    return {}


def bulkhead_on_deck(model):
    return dict(wall=plate(model, *upright(4.6, -1., 5., .6, 1.6)))


def second_deck(model):
    return dict(upper=deck(model, .9))


def second_dome(model):
    return dict(other=dome(model, corner=(0., 0.), height=1.6, up=-6.), low=deck(model, -5.4))


def pipe_elsewhere(model):
    return {f"pipe{i}": face for i, face in enumerate(pipe(model, .5, 2., 20., 0., 0.))}


#: addition -> (what it makes, the pieces, how many edges have which users beside the 12 of the ring in the deck at 0.6)
CASES = {
    "beam": (beam_far, [*DOME, *DECK], {}),
    "far plate": (plate_far, [*DOME, *DECK, row("far", flat(9., (20., 0.), (24., 4.)))], {}),
    "bulkhead beside": (bulkhead_beside, [
        *DOME, row("deck", flat(.6, high=(4.5, 5.)), ring(.6, -1)), DECK[1], row("deck", flat(.6, low=(4.5, -1.))),
        *(row("wall", upright(4.5, *y, *z)) for y in ((-2., -1.), (-1., 5.), (5., 6.)) for z in ((-1., .6), (.6, 3.)))],
        {("deck", "deck", "wall", "wall"): 1}),
    "stiffener": (stiffener, [
        *DOME, row("deck", flat(.6, high=(5., 4.6)), ring(.6, -1)), DECK[1], row("deck", flat(.6, low=(-1., 4.6)))],
        {("deck", "deck"): 1}),
    "bulkhead on the deck": (bulkhead_on_deck, [
        *DOME, row("deck", flat(.6, high=(4.6, 5.)), ring(.6, -1)), DECK[1], row("deck", flat(.6, low=(4.6, -1.))),
        row("wall", upright(4.6, -1., 5., .6, 1.6))], {("deck", "deck", "wall"): 1}),
    "second deck": (second_deck, [
        DOME[0], row("dome", ring(.6), ring(.9, -1)), row("dome", ring(.9)), *DECK,
        row("upper", flat(.9), ring(.9, -1)), row("upper", ring(.9))], {("dome", "dome", "upper", "upper"): 12}),
    "second dome": (second_dome, [
        *DOME, *DECK, row("other", tuple((x, y, -6.) for x, y, _ in EDGE), ring(-5.4, -1)), row("other", ring(-5.4)),
        row("low", flat(-5.4), ring(-5.4, -1)), row("low", ring(-5.4))], {("low", "low", "other", "other"): 12}),
    # the four seams of a pipe are joints of its panels, as in any call
    "pipe elsewhere": (pipe_elsewhere, None, {pair: 1 for pair in (
        ("pipe0", "pipe1"), ("pipe1", "pipe2"), ("pipe2", "pipe3"), ("pipe0", "pipe3"))}),
}


@pytest.mark.parametrize("other", CASES)
def test_a_deck_cuts_a_dome_beside_other_parts(other):
    model = GeometryModel()
    faces = dict(dome=dome(model), deck=deck(model))
    extra, expected, more = CASES[other]
    faces.update(extra(model))
    kept = {use.edge: model.edges[use.edge] for use in model.faces[faces["dome"]].loop}
    _plan, done = cut(model)
    if expected is None:
        assert [item for item in pieces(model, faces) if item[0] in ("dome", "deck")] == sorted([*DOME, *DECK], key=repr)
        assert len(model.faces) == 8
    else:
        assert pieces(model, faces) == sorted(expected, key=repr)
    joints = users(model, faces, [handle.id for handle in done.joint_edges])
    assert {key: list(joints.values()).count(key) for key in set(joints.values())} == {RIM: 12, **more}
    # the edges of the dome are the same ones, and every joint is a declared one
    assert all(model.edges[edge] == stored for edge, stored in kept.items())
    assert all(query_joint_edge(model, edge).declared for edge, who in joints.items() if who != ("deck", "deck"))
    assert model.validate_topology() == () and not model._validate_structural()
    again = from_dict(to_dict(model))
    assert pieces(again, {name: face for name, face in faces.items() if face in again.faces}) == [
        item for item in pieces(model, faces) if faces[item[0]] in model.faces]
    assert to_dict(again)["checksum"] == to_dict(model)["checksum"]


@pytest.mark.parametrize("slope", [0., .15])
def test_it_is_the_cut_of_the_two_alone(slope):
    """The same pieces, ring edges, joints and areas as main makes for the dome and the deck without anything else."""
    models = []
    for more in (False, True):
        model = GeometryModel()
        faces = dict(dome=dome(model), deck=deck(model, slope=slope))
        for face in faces.values():
            model.add_sheet((face,), name=f"sheet {face}")
        if more:
            far_beam(model)
        _plan, done = cut(model)
        names = {item.id: name for name, face in faces.items() for item in model.resolve_ref(EntityRef("face", face))}
        curves = {repr((model.edges[h.id].curve.plane_record, model.edges[h.id].curve.path, model.edges[h.id].curve.domain)): h.id
                  for h in done.joint_edges}
        models.append((sorted((name, area(model, face), len(model.faces[face].loop), len(model.faces[face].holes))
                              for face, name in names.items()), sorted(curves), sorted(users(model, faces, curves.values()).values()),
                       len(model.junctions), len(model.sheets), len(model.attachments)))
    assert models[0] == models[1]


@pytest.mark.parametrize("order", [(2, 1, 0), (1, 2, 0)])
def test_the_order_of_the_operands_does_not_matter(order):
    first = GeometryModel()
    dome(first), deck(first), far_beam(first)
    second = first.clone(preserve_identity=True)
    cut(first)
    values = operands(second)
    cut(second, [values[i] for i in order])
    assert to_dict(first) == to_dict(second)


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("where", ["deck beside", "deck inside", "dome beside", "dome inside"])
def test_openings_go_to_the_piece_that_holds_them(where, turned):
    """``turned``: the opening is drawn the same way round as the outline, which is allowed."""
    model = GeometryModel()
    support = shell()
    faces = dict(dome=patch(model, support), deck=deck(model))
    far_beam(model)
    face, place = where.split()
    if face == "deck":
        hole = flat(.6, (4.4, 4.4), (4.8, 4.8)) if place == "beside" else flat(.6, (1.8, 1.8), (2.2, 2.2))
        opening(model, faces["deck"], *hole)
    else:
        low, high = (.02, .06) if place == "beside" else (.45, .55)
        chart = (low, low), (high, low), (high, high), (low, high)
        with_hole(model, faces["dome"], loop(model, support, chart))
        hole = tuple(tuple(round(float(x), 6) for x in support.evaluate(*point)) for point in chart)
    if turned:
        stored = model.faces[faces[face]]
        with model.transaction():
            model._put_entity("face", replace(stored, holes=tuple(
                tuple(OrientedEdge(use.edge, not use.forward) for use in reversed(loop_)) for loop_ in stored.holes)))
        assert model.validate_topology() == ()
    # a piece of the deck has its opening the other way round than its outline; the dome's pieces keep what was drawn
    hole = (hole[0], *hole[:0:-1]) if face == "deck" or not turned else hole
    expected = [*DOME, *DECK]
    number = dict(dome=0, deck=2)[face] + (place == "inside")
    name, outer, holes = expected[number]
    expected[number] = name, outer, holes | {hole}
    cut(model)
    assert pieces(model, faces) == sorted(expected, key=repr)


# ------------------------------------------------------------------------------------------------ areas against formulas

TURN = np.array([[math.cos(.3), -math.sin(.3), 0.], [math.sin(.3), math.cos(.3), 0.], [0., 0., 1.]]) @ np.array(
    [[1., 0., 0.], [0., math.cos(.4), -math.sin(.4)], [0., math.sin(.4), math.cos(.4)]])


@pytest.mark.parametrize("top, z, slope", [(2., 1.1, 0.), (2., 1.3, .15), (1., .6, 0.)])
def test_the_areas_of_a_paraboloid_are_exact(top, z, slope):
    """Seen from above every cut of z = top - k r**2 with a plane is a circle. At 0.6 m main refuses the two alone."""
    model = GeometryModel()
    support, k = paraboloid(top)
    faces = dict(dome=patch(model, support), deck=deck(model, z, slope=slope))
    far_beam(model)
    cut(model)
    tilt = slope / 3                                                             # z = z0 + tilt x: a circle round (-tilt/2k, 0)
    radius = math.sqrt((top - z) / k + (tilt / 2 / k) ** 2)
    disc = math.pi * radius ** 2 * math.hypot(1., tilt)
    found = {(name, outer[0] == "ring"): area(model, face) for name in faces for face, outer in (
        (item.id, outline(model, model.faces[item.id].loop)) for item in model.resolve_ref(
            EntityRef("face", faces[name])))}
    assert found["deck", True] == pytest.approx(disc, rel=1e-9)
    assert found["deck", False] == pytest.approx(36 * math.hypot(1., tilt) - disc, rel=1e-9)
    if not slope:
        cap = math.pi / (6 * k ** 2) * ((1 + 4 * k ** 2 * radius ** 2) ** 1.5 - 1)
        assert found["dome", True] == pytest.approx(cap, rel=1e-9)


def test_an_uneven_dome_in_any_position():
    """Turned about two axes and moved by 20 m: the areas are those of the upright model."""
    found = []
    for turn in (None, (TURN, np.array([20., 3., -5.]))):
        model = GeometryModel()
        support = shell(uneven=.1, turn=turn)
        patch(model, support)
        place = (lambda point: point) if turn is None else (lambda point: tuple(map(float, turn[0] @ np.asarray(point) + turn[1])))
        plate(model, *map(place, flat(.6)))
        beam(model, place((22., 0., 0.)), place((26., 0., 0.)))
        cut(model)
        assert model.validate_topology() == ()
        found.append(sorted(area(model, face) for face in model.faces))
    assert found[0] == pytest.approx(found[1], rel=1e-9)


# ------------------------------------------------------------------------------------------------ what the faces carry

@pytest.mark.parametrize("bulkhead", [None, -.5, 4.5])
def test_what_the_faces_carry_goes_to_their_pieces(bulkhead):
    """Sheets, metadata, tags and groups go to every piece; a pillar's foot on the deck stays on the piece it stands on."""
    model = GeometryModel()
    faces = dict(dome=dome(model), deck=deck(model))
    # Review 2: with a bulkhead on the left the first piece of the deck is a rectangle with a plane of its own
    far_beam(model) if bulkhead is None else plate(model, *upright(bulkhead, -2., 6., -1., 3.))
    chart = model.faces[faces["deck"]].surface
    for spot in ((2., 2., .6), (4.8, 4.8, .6)):                                  # inside the ring, and beside it
        u, v = (spot[0] + 1.) / 6., (spot[1] + 1.) / 6.
        assert np.linalg.norm(np.asarray(chart.evaluate(u, v)) - spot) < 1e-12
        model.ensure_attachment(
            None, AttachmentKind.VERTEX_ON_FACE, AttachmentTargetKind.FACE, faces["deck"], ParameterRange(0., 0.),
            (ParameterRange(u, u), ParameterRange(v, v)), source_kind="vertex", source_id=model.add_point(*spot),
            connection_intent=ConnectionIntent.CONNECT, evidence=AttachmentEvidence.EXACT, max_residual=0., tolerance_used=1e-8)
    before = {item.source_id: item for item in model.attachments.values() if item.target_id == faces["deck"]}
    assert len(before) == 2
    for name, face in faces.items():
        model.set_face_metadata(face, {"thickness": .012, "name": name})
        model.tag(EntityRef("face", face), name)
        model.add_to_group("all", [EntityRef("face", face)])
        model.add_sheet((face,), name=name)
    cut(model)
    children = {name: [item.id for item in model.resolve_ref(EntityRef("face", face))] for name, face in faces.items()}
    for name, items in children.items():
        assert len(items) == 2 + (name == "deck" and bulkhead is not None)
        for item in items:
            assert model.faces[item].metadata.to_dict() == {"thickness": .012, "name": name}
            assert model.tags_for(EntityRef("face", item)) == (name,)
    assert sorted(item.id for item in model.group("all")) == sorted(children["dome"] + children["deck"])
    after = {item.source_id: item for item in model.attachments.values() if item.target_id in children["deck"]}
    assert set(after) == set(before)
    disc = next(item for item in children["deck"] if is_ring(model, model.faces[item].loop))
    where = {round(float(model.vertex_position(source)[0]), 6): item for source, item in after.items()}
    assert where[2.].target_id == disc and where[4.8].target_id != disc
    for source, item in after.items():
        x = [model.vertex_position(model.oriented_start_vertex(use))[0] for use in model.faces[item.target_id].loop]
        assert min(x) < model.vertex_position(source)[0] < max(x)
        spot = model.faces[item.target_id].surface.evaluate(*(part.start for part in item.target_parameters))
        assert np.linalg.norm(np.asarray(spot) - model.vertex_position(source)) < 1e-9
    assert model.validate_topology() == () and not model._validate_structural()


@pytest.mark.parametrize("bulkhead", [None, -.5])
def test_a_beam_end_on_the_sheet_of_the_deck_goes_to_the_piece_that_holds_it(bulkhead):
    """Review 3: a joint of an earlier call is stored for the sheet and names the face it is on; it kept the face that is gone,
    with coordinates that are 0.75 m away on the piece."""
    from anygeometry import apply_imprint, plan_imprint
    model = GeometryModel()
    dome(model)
    points = model.add_points([(-1., -1., .6), (5., -1., .6), (5., 5., .6), (-1., 5., .6)])
    floor = model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)],
                           surface=Plane((-2., -2., .6), (8., 0., 0.), (0., 8., 0.)))
    sheet = model.add_sheet((floor,))
    if bulkhead is not None:
        plate(model, *upright(bulkhead, -2., 6., -1., 3.))
    feet = [(-1., 5., .6), (5., 2., .6)]
    for foot in feet:
        pillar = beam(model, foot, (*foot[:2], .9))
        apply_imprint(model, plan_imprint(model, ("member", pillar), ("sheet", sheet), policy=ConnectionIntent.CONNECT),
                      policy=ConnectionIntent.CONNECT)
    centre = ParameterRange(.5, .5)                                             # (2, 2, .6), inside the ring
    model.ensure_attachment(beam(model, (2., 2., .6), (2., 2., .9)), AttachmentKind.MEMBER_ENDPOINT_ON_SHEET,
                            AttachmentTargetKind.SHEET, sheet, ParameterRange(0., 0.), (centre, centre), sheet_id=sheet,
                            connection_intent=ConnectionIntent.CONNECT, evidence=AttachmentEvidence.EXACT, max_residual=0.,
                            tolerance_used=1e-8, metadata={"face_sequence": [floor], "note": "kept"})
    feet.append((2., 2., .6))
    before = sorted(item.id for item in model.attachments.values() if item.target_kind is AttachmentTargetKind.SHEET)
    assert len(before) == 3 and all(tuple(model.attachments[item].metadata["face_sequence"]) == (floor,) for item in before)
    cut(model, [model.handle("face", face) for face in sorted(model.faces)])
    children = {item.id for item in model.resolve_ref(EntityRef("face", floor))}
    disc = next(face for face in children if is_ring(model, model.faces[face].loop))
    for foot, identifier in zip(feet, before):
        item = model.attachments[identifier]
        face, = item.metadata["face_sequence"]
        assert face in children and (face == disc) == (foot == feet[2]) and item.target_id == sheet
        assert np.linalg.norm(np.subtract(model.face_point(face, *(part.start for part in item.target_parameters)), foot)) < 1e-9
        x = [model.vertex_position(model.oriented_start_vertex(use))[0] for use in model.faces[face].loop]
        assert min(x) <= foot[0] <= max(x)
    assert item.metadata["note"] == "kept"
    assert model.validate_topology() == () and not model._validate_structural()
    assert to_dict(from_dict(to_dict(model))) == to_dict(model)


def test_a_point_on_a_deck_with_coordinates_of_its_own_is_carried():
    """Review 3: the piece keeps the coordinates of the deck, here with the two directions exchanged; the point was refused."""
    model = GeometryModel()
    dome(model)
    floor = deck(model)
    far_beam(model)
    model.set_face_parameterization(floor, Plane((-1., -1., .6), (0., 6., 0.), (6., 0., 0.)))
    for spot in ((4.8, 1., .6), (2., 2.5, .6), (5., 2., .6), (-1., -1., .6)):
        model.ensure_attachment(
            None, AttachmentKind.VERTEX_ON_FACE, AttachmentTargetKind.FACE, floor, ParameterRange(0., 0.),
            tuple(ParameterRange(value, value) for value in model.face_local_uv(floor, spot)), source_kind="vertex",
            source_id=model.add_point(*spot), connection_intent=ConnectionIntent.CONNECT, evidence=AttachmentEvidence.EXACT,
            max_residual=0., tolerance_used=1e-8)
    cut(model)
    stored = [item for item in model.attachments.values() if item.target_kind is AttachmentTargetKind.FACE]
    assert len({item.target_id for item in stored}) == 2
    for item in stored:
        spot = model.face_point(item.target_id, *(part.start for part in item.target_parameters))
        assert np.linalg.norm(np.subtract(spot, model.vertex_position(item.source_id))) < 1e-9


@pytest.mark.parametrize("target", ["sheet", "face"])
@pytest.mark.parametrize("beside, above, away", [(5e-9, 0., 0.), (8e-10, 8e-10, 0.), (1.8e-9, 0., 300000.),
                                                 (5e-10, 9e-10, 300000.)])
def test_a_foot_just_beside_a_bulkhead_stays_on_its_side(target, beside, above, away):
    """Review 4: 5 nm to the right of the bulkhead, with a joint that is good to 1 nm; it went to the left piece. Review 5: so
    did 0.8 nm, which with the 0.8 nm above the deck is more than 1 nm, and 1.8 nm where the coordinates are large; review 6: so
    did 0.5 nm there."""
    from anygeometry import apply_imprint, plan_imprint
    model = GeometryModel()
    dome(model, corner=(0., away))
    floor = deck(model, low=(-1., away - 1.), high=(5., away + 5.))
    sheet = model.add_sheet((floor,))
    plate(model, *upright(-.5, away - 2., away + 6., -1., 3.))
    foot = (-.5 + beside, away + 2., .6 + above)
    pillar = beam(model, foot, (*foot[:2], .9))
    only = ConnectionIntent.CONTACT_ONLY
    apply_imprint(model, plan_imprint(model, ("member", pillar), (target, sheet if target == "sheet" else floor), policy=only), policy=only)
    old, = [item for item in model.attachments.values() if item.member_id == pillar]
    junctions = {item.id: item.attachment_ids for item in model.junctions.values()}
    cut(model, [model.handle("face", face) for face in sorted(model.faces)])
    new, = [item for item in model.attachments.values() if item.member_id == pillar]
    assert new.id == old.id and all(model.junctions[item].attachment_ids == ids for item, ids in junctions.items())
    face, = new.metadata["face_sequence"]
    assert new.target_id == (sheet if target == "sheet" else face)
    assert np.linalg.norm(np.subtract(model.face_point(face, *(part.start for part in new.target_parameters)), foot)) <= 1e-9
    assert max(model.vertex_position(model.oriented_start_vertex(use))[0] for use in model.faces[face].loop) == 5.


def test_the_piece_inside_the_ring_keeps_the_coordinates_of_the_deck():
    """Review 4: it lost them, and with them the only ones that cover it here."""
    model = GeometryModel()
    dome(model)
    points = model.add_points(flat(.6))
    floor = model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)],
                           surface=Plane((0., 0., .6), (1., 0., 0.), (0., 1., 0.)))
    chart = Plane((-1., -1., .6), (6., 0., 0.), (0., 6., 0.))
    model.set_face_parameterization(floor, chart)
    far_beam(model)
    middle = ParameterRange(.5, .5)
    model.ensure_attachment(
        None, AttachmentKind.VERTEX_ON_FACE, AttachmentTargetKind.FACE, floor, ParameterRange(0., 0.), (middle, middle),
        source_kind="vertex", source_id=model.add_point(2., 2., .6), connection_intent=ConnectionIntent.CONNECT,
        evidence=AttachmentEvidence.EXACT, max_residual=0., tolerance_used=1e-8)
    cut(model)
    children = [item.id for item in model.resolve_ref(EntityRef("face", floor))]
    assert len(children) == 2 and all(model.face_point(face, u, v) == pytest.approx(chart.evaluate(u, v), abs=1e-15)
                                      for face in children for u, v in ((.5, .5), (.75, .25)))
    item, = [item for item in model.attachments.values() if item.target_kind is AttachmentTargetKind.FACE]
    assert item.target_parameters == (middle, middle) and is_ring(model, model.faces[item.target_id].loop)


def fasten(model, floor, u, v, tolerance=1e-8):
    """A vertex of its own, exactly on the deck at these coordinates."""
    return model.ensure_attachment(
        None, AttachmentKind.VERTEX_ON_FACE, AttachmentTargetKind.FACE, floor, ParameterRange(0., 0.),
        (ParameterRange(u, u), ParameterRange(v, v)), source_kind="vertex", source_id=model.add_point(*model.face_point(floor, u, v)),
        connection_intent=ConnectionIntent.CONNECT, evidence=AttachmentEvidence.EXACT, max_residual=0., tolerance_used=tolerance)


def fastened(model, floor):
    """The joints on the pieces of the deck; each is as good as it says and within its tolerance."""
    pieces = {item.id for item in model.resolve_ref(EntityRef("face", floor))}
    found = [item for item in model.attachments.values() if item.target_kind is AttachmentTargetKind.FACE]
    for item in found:
        spot = model.face_point(item.target_id, *(part.start for part in item.target_parameters))
        assert item.target_id in pieces and item.max_residual <= item.tolerance_used
        assert np.linalg.norm(np.subtract(spot, model.vertex_position(item.source_id))) <= item.max_residual
    return found


@pytest.mark.parametrize("away", [0., 300000.])
def test_a_joint_without_a_tolerance_keeps_its_place(away):
    """Review 6: 0.47 nm beside the bulkhead; with large coordinates it went to both sides."""
    model = GeometryModel()
    dome(model, corner=(0., away))
    points = model.add_points([(-1., away - 1., .5), (7., away - 1., .5), (7., away + 7., .5), (-1., away + 7., .5)])
    floor = model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)],
                           surface=Plane((-1., away - 1., .5), (8., 0., 0.), (0., 8., 0.)))
    plate(model, *upright(-.5, away - 2., away + 8., -1., 3.))
    u = (.5 + 2. ** -31) / 8.
    fasten(model, floor, u, .25, tolerance=0.)
    assert model.face_point(floor, u, .25)[0] == -.5 + 2. ** -31
    cut(model)
    item, = fastened(model, floor)
    assert max(model.vertex_position(model.oriented_start_vertex(use))[0] for use in model.faces[item.target_id].loop) == 7.


@pytest.mark.parametrize("u, v", [(.88, .88), (.37, .91), (1., .3), (.1, 1.), (0., 0.)])
def test_a_joint_on_a_large_deck_keeps_its_coordinates(u, v):
    """Review 6: coordinates calculated anew differed by rounding, more than was allowed, and the cut was refused."""
    model = GeometryModel()
    dome(model)
    floor = deck(model, low=(-40., -40.))
    far_beam(model)
    fasten(model, floor, u, v)
    cut(model)
    item, = fastened(model, floor)
    assert tuple(part.start for part in item.target_parameters) == (u, v) and item.max_residual == 0.


@pytest.mark.parametrize("small, bulkhead", [(False, False), (True, False), (True, True)])
def test_coordinates_read_from_the_four_sides_of_the_deck_end_with_it(small, bulkhead):
    """Review 5: the pieces took over the mark for them, but they have no four sides, and no point of them could be asked.
    Review 6: the plane of the deck need not cover it, so the pieces get the same coordinates as a plane. Review 8: with a
    bulkhead the deck has more than four edges when they are read."""
    from anygeometry.surfaces import CoonsSurface
    model = GeometryModel()
    dome(model)
    points = model.add_points(flat(.6))
    floor = model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)],
                           surface=Plane((0., 0., .6), (1., 0., 0.), (0., 1., 0.)) if small else
                           Plane((-1., -1., .6), (6., 0., 0.), (0., 6., 0.)))
    plate(model, *upright(-.5, -2., 6., -1., 3.)) if bulkhead else far_beam(model)
    model.set_face_parameterization(floor, CoonsSurface())
    middle = ParameterRange(.5, .5)
    model.ensure_attachment(
        None, AttachmentKind.VERTEX_ON_FACE, AttachmentTargetKind.FACE, floor, ParameterRange(0., 0.), (middle, middle),
        source_kind="vertex", source_id=model.add_point(2., 2., .6), connection_intent=ConnectionIntent.CONNECT,
        evidence=AttachmentEvidence.EXACT, max_residual=0., tolerance_used=1e-8)
    cut(model)
    item, = [item for item in model.attachments.values() if item.target_kind is AttachmentTargetKind.FACE]
    assert is_ring(model, model.faces[item.target_id].loop)
    pieces = [item.id for item in model.resolve_ref(EntityRef("face", floor))]
    assert len(pieces) == 2 + bulkhead
    for face in pieces:
        if len(model.faces[face].loop) == 4 and not is_ring(model, model.faces[face].loop):
            continue                                                                # the strip beside the bulkhead: a rectangle of its own
        assert model.face_point(face, *model.face_local_uv(face, (2., 2.5, .6))) == pytest.approx((2., 2.5, .6), abs=1e-14)
    assert model.face_point(item.target_id, *(part.start for part in item.target_parameters)) == pytest.approx((2., 2., .6), abs=1e-14)


@pytest.mark.parametrize("target", ["sheet", "face", "through"])
def test_a_joint_is_measured_anew_when_rounding_moves_it(target):
    """Review 7: the joint of this foot, 0.9 nm above the deck, is stored with residual 0. Beside a slightly skew bulkhead and
    with large coordinates it was moved by another 0.5 nm, together more than its 1 nm. Now it is refused, or as good as it says.
    Review 8: the same for a beam of two edges, whose middle is 0.9 nm along the second one."""
    from anygeometry import apply_imprint, plan_imprint
    model = GeometryModel()
    dome(model, corner=(0., 300000.))
    floor = deck(model, low=(-1., 299999.), high=(5., 300005.))
    sheet = model.add_sheet((floor,))
    ends = (-.5, 299998.), (-.499999999, 300006.)
    plate(model, (*ends[0], -1.), (*ends[1], -1.), (*ends[1], 3.), (*ends[0], 3.))
    foot = (-.4999999994, 300004., .6000000009)
    if target == "through":
        line = model.add_points([(*foot[:2], z) for z in (-9.3999999991, .6, 10.6000000009)])
        pillar = model.add_member([model.add_line(line[0], line[1]), model.add_line(line[1], line[2])])
        spot = [ParameterRange(value, value) for value in ((foot[0] + 1.) / 6., 5. / 6.)]
        model.ensure_attachment(pillar, AttachmentKind.MEMBER_THROUGH_FACE, AttachmentTargetKind.FACE, floor, ParameterRange(.5, .5),
                                tuple(spot), connection_intent=ConnectionIntent.CONTACT_ONLY, max_residual=.901e-9, tolerance_used=1e-9,
                                evidence=AttachmentEvidence.VERIFIED_APPROXIMATE, metadata={"face_sequence": [floor]})
    else:
        pillar = beam(model, foot, (*foot[:2], .9))
        only = ConnectionIntent.CONTACT_ONLY
        apply_imprint(model, plan_imprint(model, ("member", pillar), (target, sheet if target == "sheet" else floor), policy=only),
                      policy=only)
    before = to_dict(model)
    plan = plan_intersections(model, [model.handle("face", face) for face in sorted(model.faces)], policy=POLICY)
    try:
        apply_intersections(model, plan, policy=POLICY)
    except GeometryError as error:
        assert "does not keep its place" in str(error) and to_dict(model) == before
        return
    for item in (item for item in model.attachments.values() if item.member_id == pillar):
        face, = item.metadata["face_sequence"]
        spot = model.face_point(face, *(part.start for part in item.target_parameters))
        assert np.linalg.norm(np.subtract(spot, foot)) <= item.tolerance_used


@pytest.mark.parametrize("stated, first, fits", [(1e-9, -.62499999875, False), (1e-9, -.6249999999, True), (0., -.6249999999, False),
                                                 (0., -.625, True)])
@pytest.mark.parametrize("target", ["sheet", "face"])
def test_a_joint_is_measured_after_the_last_merge(target, stated, first, fits):
    """Review 10: the end of one beam is fastened to the deck, 0.75 nm off, and the end of another is merged with it, which moves
    it to 1.25 nm. The joint kept its 0.75 nm and its tolerance of 1 nm."""
    model = GeometryModel()
    dome(model)
    floor = deck(model)
    sheet = model.add_sheet((floor,))
    beam(model, (first, -.625, .6), (-1.625, -.625, -.4))
    foot = -.62499999925 if stated else -.625
    pillar = beam(model, (foot, -.625, .6), (foot, -.625, -.4))
    spot = (ParameterRange(.0625, .0625),) * 2
    shared = dict(connection_intent=ConnectionIntent.CONNECT, max_residual=.751e-9 if stated else 0., tolerance_used=stated,
                  evidence=AttachmentEvidence.VERIFIED_APPROXIMATE if stated else AttachmentEvidence.EXACT)
    if target == "face":
        end = model.edges[model.member_edge_uses[model.members[pillar].edge_use_ids[0]].edge_id].start
        item = model.ensure_attachment(None, AttachmentKind.VERTEX_ON_FACE, AttachmentTargetKind.FACE, floor, ParameterRange(0., 0.), spot,
                                       source_kind="vertex", source_id=end, **shared)
    else:
        item = model.ensure_attachment(pillar, AttachmentKind.MEMBER_ENDPOINT_ON_SHEET, AttachmentTargetKind.SHEET, sheet,
                                       ParameterRange(0., 0.), spot, sheet_id=sheet, metadata={"face_sequence": [floor]}, **shared)
    identifier = getattr(item, "id", item)
    before = to_dict(model)
    plan = plan_intersections(model, operands(model), policy=POLICY)
    if not fits:
        with pytest.raises(GeometryError, match="is moved off it by another contact of the call"):
            apply_intersections(model, plan, policy=POLICY)
        assert to_dict(model) == before
        return
    apply_intersections(model, plan, policy=POLICY)
    item = next(item for item in model.attachments.values() if identifier == item.id or ("attachment", identifier) in item.lineage)
    face = item.target_id if target == "face" else item.metadata["face_sequence"][0]
    source = model.vertex_position(item.source_id) if target == "face" else model.sample_edge(
        model.member_edge_uses[model.members[pillar].edge_use_ids[0]].edge_id, np.array((0.,)))[0]
    away = np.linalg.norm(np.subtract(model.face_point(face, *(part.start for part in item.target_parameters)), source))
    assert away <= item.max_residual + 1e-15 and item.max_residual <= item.tolerance_used
    assert not model.validate_topology() and not model._validate_structural()


def _start(model, member):
    return model.edges[model.member_edge_uses[model.members[member].edge_use_ids[0]].edge_id].start


def _fastened(model, face, spot, vertex, residual, tolerance, **other):
    item = model.ensure_attachment(None, AttachmentKind.VERTEX_ON_FACE, AttachmentTargetKind.FACE, face, ParameterRange(0., 0.),
                                   tuple(ParameterRange(value, value) for value in spot), source_kind="vertex", source_id=vertex,
                                   connection_intent=ConnectionIntent.CONNECT, max_residual=residual, tolerance_used=tolerance,
                                   evidence=AttachmentEvidence.VERIFIED_APPROXIMATE if tolerance else AttachmentEvidence.EXACT, **other)
    return getattr(item, "id", item)


def _all_joints_are_as_good_as_they_say(model):
    found = [item for item in model.attachments.values() if item.kind is AttachmentKind.VERTEX_ON_FACE]
    for item in found:
        station = model.face_point(item.target_id, *(part.start for part in item.target_parameters))
        assert np.linalg.norm(np.subtract(station, model.vertex_position(item.source_id))) <= item.max_residual <= item.tolerance_used
    return len(found)


def test_every_copy_of_a_joint_is_measured_with_its_own_source():
    """Review 11: a joint on the bulkhead line has a copy on each side. The copy took an older joint of its lineage for the one it
    comes from, found the end where that one was, and kept 0.751 nm where it is 0.95 nm."""
    model = GeometryModel()
    dome(model)
    floor = deck(model)
    plate(model, *upright(-.625, -2., 6., -1., 3.))
    first = beam(model, (-.625, -.62499999905, .6), (-1.625, -.625, -.4))
    second = beam(model, (-.625, -.62499999925, .6), (-.625, -.62499999925, -.4))
    older = _fastened(model, floor, (.0625, .0625), _start(model, first), .951e-9, 1e-9)
    _fastened(model, floor, (.0625, .0625), _start(model, second), .751e-9, 1e-9, lineage=(("attachment", older),))
    cut(model, operands(model))
    assert _all_joints_are_as_good_as_they_say(model) == 4


def test_a_joint_without_a_tolerance_does_not_take_a_merge_for_rounding():
    """Review 11: the merge came before the joint was given its piece, and rounding moved its place there: 0.5 nm became its tolerance."""
    from anygeometry.surfaces import CoonsSurface
    model = GeometryModel()
    dome(model)
    floor = deck(model, high=(6.4, 5.))
    model.set_face_parameterization(floor, CoonsSurface())
    x, y, z = map(float, model.face_point(floor, .0625, .4))
    beam(model, (x, y + 5e-10, z), (-.8, -1., z))
    _fastened(model, floor, (.0625, .4), _start(model, beam(model, (x, y, z), (-.8, 5., z))), 0., 0.)
    before = to_dict(model)
    plan = plan_intersections(model, operands(model), policy=POLICY)
    with pytest.raises(GeometryError, match="is moved off it by another contact of the call"):
        apply_intersections(model, plan, policy=POLICY)
    assert to_dict(model) == before


def test_a_deck_that_is_told_to_stay_apart_from_a_point_is_cut():
    """Review 12: that record has the deck as its source, not a joint on it, and ended the call with a KeyError."""
    model = GeometryModel()
    dome(model)
    floor = deck(model)
    far_beam(model)
    model.ensure_attachment(None, AttachmentKind.INTENTIONALLY_DISCONNECTED, AttachmentTargetKind.VERTEX, model.add_point(-.625, -.625, .6),
                            ParameterRange(0., 1.), (), source_kind="face", source_id=floor, connection_intent=ConnectionIntent.KEEP_DISCONNECTED)
    cut(model, operands(model))
    assert not model.validate_topology() and not model._validate_structural()


def _beside_a_bulkhead_that_a_merge_moves():
    model = GeometryModel()
    dome(model)
    beam(model, (-.6249999995, -.625, .6), (-1.625, -.625, -.4))
    floor = deck(model)
    plate(model, *upright(-.625, -2., 6., -1., 3.))
    beam(model, (-.625, -.625, .6), (-.625, -.625, -.4))
    joint = fasten(model, floor, .0625 + 2 ** -36, .03125, tolerance=0.)
    return model, getattr(joint, "id", joint)


def test_a_joint_beside_an_edge_that_a_merge_moves_is_within_the_tolerance_of_its_piece():
    """Review 12, a known limit: a merge moves the bulkhead line by 0.25 nm at the joint, over it; the joint stays on the piece it was
    in. Asked exactly, a merge that only rounds would refuse every joint on a bulkhead."""
    model, joint = _beside_a_bulkhead_that_a_merge_moves()
    cut(model, operands(model))
    item = model.attachments[joint]
    x = model.face_point(item.target_id, *(part.start for part in item.target_parameters))[0]
    assert min(point[0] for point in outline(model, model.faces[item.target_id].loop)) - 1e-9 < x


def test_a_joint_on_a_wrong_piece_is_refused(monkeypatch):
    from anygeometry import closed_section_cuts as cuts
    real = cuts._Application.locate
    monkeypatch.setattr(cuts._Application, "locate", lambda self, model, face, children, *rest: (
        real(self, model, face, children, *rest) if len(children) == 1 else
        [next(child for child in children if child not in real(self, model, face, children, *rest))]))
    model = GeometryModel()
    dome(model)
    floor = deck(model)
    model.set_face_parameterization(floor, Plane((-1., -1., .6), (6., 0., 0.), (0., 6., 0.)))
    plate(model, (-.5, -2., -1.), (-.4, 6., -1.), (-.4, 6., 3.), (-.5, -2., 3.))                    # slanted: no piece is a rectangle of its own
    fasten(model, floor, .9, .9)
    before = to_dict(model)
    plan = plan_intersections(model, operands(model), policy=POLICY)
    with pytest.raises(GeometryError, match="that holds an attachment is not certified"):
        apply_intersections(model, plan, policy=POLICY)
    assert to_dict(model) == before


@pytest.mark.parametrize("off", [0., 1e-3])
@pytest.mark.parametrize("target", ["sheet", "face"])
def test_a_joint_beside_the_plane_of_the_deck_is_refused_in_time(target, off):
    """Review 13: the coordinates of the deck lie 1 mm above it, and so does a joint made with them."""
    from anygeometry import apply_imprint, plan_imprint
    model = GeometryModel()
    dome(model)
    floor = deck(model)
    sheet = model.add_sheet((floor,))
    model.set_face_parameterization(floor, Plane((-1., -1., .6 + off), (6., 0., 0.), (0., 6., 0.)))
    if target == "face":
        fasten(model, floor, .9, .9)
    else:
        only = ConnectionIntent.CONTACT_ONLY
        apply_imprint(model, plan_imprint(model, ("member", beam(model, (-.7, 2., .6), (-.7, 2., .9))), ("sheet", sheet), policy=only), policy=only)
    far = far_beam(model)
    parts = [*(model.handle("face", face) for face in sorted(model.faces)), model.handle("member", far)]
    before = to_dict(model)
    if off:
        with pytest.raises(GeometryError, match="is not in the plane of the plate face:" if target == "face" else "is further from what it fastens"):
            plan_intersections(model, parts, policy=POLICY)
        assert to_dict(model) == before
    else:
        cut(model, parts)


@pytest.mark.parametrize("wide, stated", [(8., 1e-9), (8., 0.), (6.0000001, 1e-9), (6., 0.)])
def test_a_joint_that_is_not_on_its_place_before_the_call_is_refused_in_time(wide, stated):
    """Review 14: the deck got other coordinates after the joint was made, so the joint names a place inside the ring, half a metre from
    its point outside. It went to the piece inside."""
    model = GeometryModel()
    patch(model, paraboloid()[0])
    floor = deck(model, z=1.5)
    fasten(model, floor, .25, .5, tolerance=stated)
    model.set_face_parameterization(floor, Plane((-1., -1., 1.5), (wide, 0., 0.), (0., 6., 0.)))
    far_beam(model)
    before = to_dict(model)
    if wide == 6.:
        cut(model, operands(model))
        return
    with pytest.raises(GeometryError, match="is further from what it fastens than its tolerance"):
        plan_intersections(model, operands(model), policy=POLICY)
    assert to_dict(model) == before


@pytest.mark.parametrize("target", ["sheet", "face"])
def test_a_beam_that_lies_on_the_deck_is_not_carried_as_a_point(target):
    """Review 15: the coordinates of the deck end at x = 1, so the whole beam beside them has one place in them, inside the ring."""
    from anygeometry import apply_imprint, plan_imprint
    model = GeometryModel()
    patch(model, paraboloid()[0])
    floor = deck(model, z=1.5)
    sheet = model.add_sheet((floor,))
    model.set_face_parameterization(floor, Plane((1., -1., 1.5), (4., 0., 0.), (0., 6., 0.)))
    only = ConnectionIntent.CONTACT_ONLY
    parts = ("member", beam(model, (.1, 2., 1.5), (.5, 2., 1.5))), (target, sheet if target == "sheet" else floor)
    apply_imprint(model, plan_imprint(model, *parts, policy=only), policy=only)
    plate(model, *upright(-.5, -2., 6., 0., 3.))
    before = to_dict(model)
    with pytest.raises(GeometryError, match="fastens more than one point, which a closed cut does not carry"):
        plan_intersections(model, [model.handle("face", face) for face in sorted(model.faces)], policy=POLICY)
    assert to_dict(model) == before


def test_a_point_that_is_kept_apart_from_the_deck_need_not_be_on_it():
    model = GeometryModel()
    dome(model)
    floor = deck(model)
    far_beam(model)
    record = model.ensure_attachment(
        None, AttachmentKind.INTENTIONALLY_DISCONNECTED, AttachmentTargetKind.FACE, floor, ParameterRange(0., 0.),
        (ParameterRange(.9, .9),) * 2, source_kind="vertex", source_id=model.add_point(4.4, 4.4, .8),
        connection_intent=ConnectionIntent.KEEP_DISCONNECTED)
    cut(model, operands(model))
    item = model.attachments[getattr(record, "id", record)]
    assert item.max_residual == item.tolerance_used == 0. and item.target_id in model.faces


def test_a_joint_on_an_edge_that_names_a_joint_of_the_deck_is_left_alone():
    """Review 11: it was taken for one of the deck and ended the call with a KeyError."""
    model = GeometryModel()
    dome(model)
    floor = deck(model)
    pillar = beam(model, (-.625, -.625, .6), (-.625, -.625, 2.))
    first = _fastened(model, floor, (.0625, .0625), _start(model, pillar), 0., 0.)
    edge = model.member_edge_uses[model.members[pillar].edge_use_ids[0]].edge_id
    model.ensure_attachment(None, AttachmentKind.VERTEX_ON_EDGE, AttachmentTargetKind.EDGE, edge, ParameterRange(0., 0.),
                            (ParameterRange(0., 0.),), source_kind="vertex", source_id=_start(model, pillar), max_residual=0., tolerance_used=0.,
                            connection_intent=ConnectionIntent.CONNECT, evidence=AttachmentEvidence.EXACT, lineage=(("attachment", first),))
    cut(model, operands(model))
    assert _all_joints_are_as_good_as_they_say(model) == 4                                              # the foot divides the deck in four there
    assert not model.validate_topology() and not model._validate_structural()


@pytest.mark.parametrize("target", ["sheet", "face"])
def test_a_joint_is_measured_from_the_undivided_deck(target):
    """Review 9: coordinates of four sides are rounded another way once the bulkhead has divided a side. The joint was compared
    with that, not with where it was, and its residual was stored too small, by 2e-15 m."""
    from anygeometry.surfaces import CoonsSurface
    model = GeometryModel()
    dome(model)
    floor = deck(model, high=(6.4, 5.))
    sheet = model.add_sheet((floor,))
    plate(model, *upright(-.5, -2., 6., -1., 3.))
    model.set_face_parameterization(floor, CoonsSurface())
    spot = tuple(ParameterRange(value, value) for value in (.6, .4))
    where = tuple(map(float, model.face_point(floor, .6, .4)))
    if target == "face":
        item = fasten(model, floor, .6, .4, tolerance=0.)
    else:
        item = model.ensure_attachment(beam(model, where, (*where[:2], 2.)), AttachmentKind.MEMBER_ENDPOINT_ON_SHEET,
                                       AttachmentTargetKind.SHEET, sheet, ParameterRange(0., 0.), spot, sheet_id=sheet,
                                       connection_intent=ConnectionIntent.CONNECT, evidence=AttachmentEvidence.EXACT, max_residual=0.,
                                       tolerance_used=0., metadata={"face_sequence": [floor]})
    identifier = getattr(item, "id", item)
    cut(model, [model.handle("face", face) for face in sorted(model.faces)])
    item = model.attachments[identifier]
    face = item.target_id if target == "face" else item.metadata["face_sequence"][0]
    away = np.linalg.norm(np.subtract(model.face_point(face, *(part.start for part in item.target_parameters)), where))
    assert away <= item.max_residual <= item.tolerance_used <= 1e-13


def test_a_point_outside_the_deck_by_rounding_goes_to_the_nearest_piece_only():
    """Review 7: it went to the piece beyond the bulkhead too, 0.47 nm away."""
    model = GeometryModel()
    dome(model, corner=(300000., 0.))
    floor = deck(model, low=(299999., -4.), high=(300005., 4.8))
    plate(model, (299999.5, -5., -1.), (299999.5, 6., -1.), (299999.5, 6., 3.), (299999.5, -5., 3.))
    fasten(model, floor, (.5 + 2. ** -31) / 6., 1., tolerance=0.)
    cut(model)
    item, = fastened(model, floor)
    assert max(model.vertex_position(model.oriented_start_vertex(use))[0] for use in model.faces[item.target_id].loop) == 300005.


def test_coordinates_without_an_inverse_are_kept():
    """Review 7: the pieces keep the coordinates of the deck, and those of the joint are not calculated anew."""
    from anygeometry.nurbs import NurbsSurface
    model = GeometryModel()
    dome(model)
    floor = deck(model)
    far_beam(model)
    model.set_face_parameterization(floor, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (
        ((-1., -1., .6), (-1., 5., .6)), ((5., -1., .6), (5., 5., .6)))))
    fasten(model, floor, .5, .5)
    cut(model)
    item, = fastened(model, floor)
    assert tuple(part.start for part in item.target_parameters) == (.5, .5) and is_ring(model, model.faces[item.target_id].loop)


@pytest.mark.parametrize("corners, four", [
    ([(-1., -1.), (5., -1.), (6., 5.), (-1., 5.)], (0, 1, 2, 3)),
    ([(-1., 1999999.), (5., 1999999.), (4.9999999875, 2000005.), (-1., 2000005.)], (0, 1, 2, 3)),                       # review 8
    ([(-1., -1.), (2., -2.), (5., -1.), (5., 5.), (-1., 5.)], (0, 2, 3, 4))])
def test_coordinates_of_four_sides_that_are_no_plane_are_refused_in_time(corners, four):
    """Review 7: no plane has the same coordinates; they were lost or changed by a metre."""
    from anygeometry.surfaces import CoonsSurface
    model = GeometryModel()
    dome(model, corner=(0., corners[0][1] + 1.))
    points = model.add_points([(*corner, .6) for corner in corners])
    lines = [model.add_line(points[i], points[(i + 1) % len(points)]) for i in range(len(points))]
    floor = model.add_face_from_loop([OrientedEdge(line, True) for line in lines], four, surface=Plane((*corners[0], .6), (6., 0., 0.), (0., 6., 0.)))
    far_beam(model)
    model.set_face_parameterization(floor, CoonsSurface())
    before = to_dict(model)
    with pytest.raises(GeometryError, match="has the coordinates of its four sides"):
        plan_intersections(model, operands(model), policy=POLICY)
    assert to_dict(model) == before


def test_an_even_dome_turned_about_two_axes_stays_refused_and_quickly():
    """Main refuses it alone too, after a long search; the design accepts that. It is said while planning, not after the work."""
    model = GeometryModel()
    turn = TURN, np.array([20., 3., -5.])
    patch(model, shell(turn=turn))
    place = [tuple(map(float, TURN @ np.asarray(point) + turn[1])) for point in flat(.6)]
    plate(model, *place)
    beam(model, place[0], tuple(np.asarray(place[0]) + (0., 0., -3.)))
    before = to_dict(model)
    with pytest.raises(GeometryError):
        plan_intersections(model, operands(model), policy=POLICY)
    assert to_dict(model) == before


def test_a_cut_model_can_be_planned_again():
    """The pieces are joined at the cut, so a second call finds nothing to cut, or says why it does not answer."""
    model = GeometryModel()
    dome(model), deck(model), far_beam(model)
    cut(model)
    before = to_dict(model)
    try:
        plan = plan_intersections(model, operands(model), policy=POLICY)
    except GeometryError:
        assert to_dict(model) == before
    else:
        faces = len(model.faces)
        apply_intersections(model, plan, policy=POLICY)
        assert len(model.faces) == faces and model.validate_topology() == ()


@pytest.mark.parametrize("ends", [((7., 2., .6), (5., 2., .6)), ((7., 7., .6), (5., 5., .6)), ((-.5, -.5, .6), (-.2, -.5, .6))],
                         ids=["side", "corner", "side of an opening"])
def test_a_beam_in_the_plane_of_the_deck_that_ends_on_its_side_is_attached_as_without_the_dome(ends):
    """Main 4e0342eb attaches such a beam (owner decision 339): beside a dome to the piece that has the side."""
    found = []
    for makes in ((), (dome,)):
        model = GeometryModel()
        floor = deck(model)
        opening(model, floor, (-.8, -.8, .6), (-.2, -.8, .6), (-.2, -.2, .6), (-.8, -.2, .6))
        for make in makes:
            make(model)
        member = beam(model, *ends)
        cut(model)
        item, = (row for row in model.attachments.values() if row.member_id == member)
        assert item.target_kind is AttachmentTargetKind.FACE
        children = {piece.id for piece in model.resolve_ref(EntityRef("face", floor))}
        assert item.target_id in children and len(children) == 1 + len(makes)
        assert not is_ring(model, model.faces[item.target_id].loop)
        spot = model.face_point(item.target_id, *(part.start for part in item.target_parameters))
        assert np.linalg.norm(np.subtract(spot, ends[1])) < 1e-9
        assert model.validate_topology() == () and not model._validate_structural()
        found.append((item.kind, item.member_range, item.evidence))
    assert found[0] == found[1]
