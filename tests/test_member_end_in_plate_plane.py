"""A straight member in the plane of a flat plate that starts or ends exactly on its side or corner is attached there.

It has no crossing with the plate and no stretch on it, and was left loose without a message (owner decision 339)."""
from dataclasses import replace
import math

import numpy as np
import pytest

from anygeometry import (AttachmentStationMismatch, GeometryError, GeometryModel, IntersectionBatchPolicy, IntersectionReuse, apply_intersections,
                         plan_intersections, survey_intersections)
from anygeometry.entities import EntityRef, OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.intersections import apply_imprint, plan_imprint
from anygeometry.nurbs import NurbsSurface
from anygeometry.surfaces import CoonsSurface, Cylinder, Plane

POLICY = IntersectionBatchPolicy()
DECK = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)]
NEXT = [(10, 0, 0), (20, 0, 0), (20, 10, 0), (10, 10, 0)]       # shares x = 10 with the deck
APART = [(14, 0, 0), (20, 0, 0), (20, 10, 0), (14, 10, 0)]      # in the same plane, 4 m on
WALL = [(10, 0, 0), (10, 10, 0), (10, 10, 5), (10, 0, 5)]       # upright on x = 10


def turn(seed):
    if not seed:
        return lambda point: tuple(map(float, point))
    rng = np.random.default_rng(seed)
    axes, origin = np.linalg.qr(rng.normal(size=(3, 3)))[0], rng.uniform(-30, 30, 3)
    return lambda point: tuple(map(float, axes @ np.asarray(point, float) + origin))


def build(plates, members, *, seed=0, shared=False, stored=True, hole=None):
    """The model, its faces and members; ``members`` are lists of points. A shared point is the plate's own corner."""
    model, place, points, lines = GeometryModel(), turn(seed), {}, {}

    def line(a, b):
        ends = tuple(points.get(p) or points.setdefault(p, model.add_point(*place(p))) for p in (a, b))
        key = tuple(sorted(ends))
        if key not in lines:
            lines[key] = model.add_line(*ends)
        return lines[key]

    faces = []
    for corners in plates:
        origin, u, v = (np.array(place(corners[k])) for k in (0, 1, 3))
        faces.append(model.add_face([line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])],
                                    surface=Plane(tuple(origin), tuple(u - origin), tuple(v - origin)) if stored else None))
    if hole:
        edges = [OrientedEdge(line(a, b), True) for a, b in zip(hole, hole[1:] + hole[:1])]
        model._put_entity("face", replace(model.faces[faces[0]], holes=(tuple(edges),)))
    own = dict(points) if shared else {}
    ids = []
    for path in members:
        ends = [own.get(p) or own.setdefault(p, model.add_point(*place(p))) for p in path]
        ids.append(model.add_member([model.add_line(a, b) for a, b in zip(ends, ends[1:])]))
    return model, faces, ids, place


def operands(model):
    return [*(EntityRef("face", key) for key in sorted(model.faces)), *(EntityRef("member", key) for key in sorted(model.members))]


def connect(model):
    return apply_intersections(model, plan_intersections(model, operands(model), policy=POLICY), policy=POLICY)


def outline(model, face):
    return {vertex for loop in (model.faces[face].loop, *model.faces[face].holes) for side in loop
            for vertex in (model.edges[side.edge].start, model.edges[side.edge].end)}


def ends_on(model, member, face, point):
    """The attachments of a member to a face at one point, after a check that its end is a vertex of the face there."""
    found = [item for item in model.attachments.values() if item.source_id == member and item.source_kind == "member"
             and item.target_kind.value == "face" and item.target_id == face and item.member_range.length == 0
             and math.dist(model.sample_edge(model.member_edge_uses[model.members[member].edge_use_ids[0]].edge_id,
                                             np.array([item.member_range.start]))[0], point) <= 1e-9]
    uses = [model.member_edge_uses[use].edge_id for use in model.members[member].edge_use_ids]
    at = {vertex for edge in uses for vertex in (model.edges[edge].start, model.edges[edge].end)
          if math.dist(model.vertex_position(vertex), point) <= 1e-9}
    assert not found or len(at) == 1 and at <= outline(model, face)
    return found


ENDS = {
    "middle of a side, outwards": ((10, 5, 0), (15, 5, 0)),
    "middle of a side, skew": ((10, 5, 0), (14, 8, 0)),
    "corner, outwards": ((10, 10, 0), (15, 10, 0)),
    "corner, diagonal": ((10, 10, 0), (13, 14, 0)),
    "corner, on in the line of the side": ((10, 10, 0), (10, 15, 0)),
}


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("backwards", [False, True])
@pytest.mark.parametrize("ends", ENDS.values(), ids=ENDS)
def test_end_on_a_side_or_corner_is_attached(ends, backwards, shared, seed):
    for route in ("batch", "pair"):
        model, (face,), (member,), place = build([DECK], [ends[::-1] if backwards else ends], seed=seed, shared=shared)
        if route == "batch":
            connect(model)
        else:
            refs = EntityRef("member", member), EntityRef("face", face)
            apply_imprint(model, plan_imprint(model, *refs, policy="connect"), policy="connect")
        found = ends_on(model, member, face, place(ends[0]))
        assert len(found) == len(model.attachments) == 1, route
        assert found[0].member_range.start == float(backwards)
        assert len(model.faces) == 1


@pytest.mark.parametrize("seed", [0, 3])
def test_member_between_two_plates_and_across_an_opening(seed):
    model, faces, (member,), place = build([DECK, APART], [((10, 5, 0), (14, 5, 0))], seed=seed)
    connect(model)
    for face, point in zip(faces, ((10, 5, 0), (14, 5, 0))):
        assert len(ends_on(model, member, face, place(point))) == 1
    hole = [(3, 3, 0), (3, 7, 0), (7, 7, 0), (7, 3, 0)]
    model, (face,), (member,), place = build([DECK], [((3, 5, 0), (7, 5, 0))], seed=seed, hole=hole)
    connect(model)
    assert [len(ends_on(model, member, face, place(point))) for point in ((3, 5, 0), (7, 5, 0))] == [1, 1]


def test_every_plate_that_shares_the_side():
    model, faces, (member,), place = build([DECK, WALL], [((10, 5, 0), (15, 5, 0))])
    connect(model)
    assert [len(ends_on(model, member, face, (10, 5, 0))) for face in faces] == [1, 1]       # the wall had its one on main
    model, faces, (member,), place = build([DECK, NEXT], [((10, 10, 0), (10, 15, 0))])
    connect(model)
    assert [len(ends_on(model, member, face, (10, 10, 0))) for face in faces] == [1, 1]


@pytest.mark.parametrize("member", [((2, 5, 0), (10, 5, 0)), ((2, 2, 0), (10, 10, 0)), ((10, 2, 0), (10, 10, 0))])
def test_a_run_up_to_the_place_is_the_connection(member):
    """The member runs on the deck (or its side) up to a side or corner of the next plate: no second attachment."""
    model, _faces, _members, _place = build([DECK, NEXT], [member])
    connect(model)
    kinds = [item.kind.value for item in model.attachments.values() if item.source_kind == "member"]
    assert kinds and set(kinds) == {"member_on_face_boundary"}
    before = len(model.attachments), len(model.junctions), len(model.vertices), len(model.edges)
    connect(model)
    assert before == (len(model.attachments), len(model.junctions), len(model.vertices), len(model.edges))


def test_a_member_that_runs_on_past_the_side():
    """Two edges of one member: on the deck up to its side, and on in its plane."""
    model, _faces, _members, _place = build([DECK], [((2, 5, 0), (10, 5, 0), (15, 5, 0))])
    connect(model)
    assert {item.kind.value for item in model.attachments.values()} == {"member_on_face_boundary"}


@pytest.mark.parametrize("ends", [((10, 5, 0), (15, 5, 0)), ((10, 10, 0), (15, 10, 0))])
def test_two_members_stay_attached_to_each_other_where_a_third_lies_in_the_plane(ends):
    """A column and a brace of one point: attached to the plate and to each other, also with the member in line."""
    others = [(ends[0], (10, 5, 4)), (ends[0], (12, 7, 4))]
    found = []
    for members in (others, [*others, ends]):
        model, _faces, _members, _place = build([DECK], members)
        connect(model)
        found.append({(item.kind.value, item.source_id, item.target_kind.value, item.target_id, item.member_range.start)
                      for item in model.attachments.values()})
        assert {tuple(joint.member_ids) for joint in model.junctions.values()} == {tuple(range(1, len(members) + 1))}
    assert ("member_endpoint_on_member", 1, "member", 2, 0.) in found[0]
    assert found[1] - found[0] == {("member_through_face", 3, "face", 1, 0.)} and found[0] <= found[1]


@pytest.mark.parametrize("gap", [5e-9, 1e-6, 1e-3])
def test_an_end_beside_the_plate_is_not_moved(gap):
    ends = (10 + gap, 5, 0), (15, 5, 0)
    model, _faces, _members, _place = build([DECK], [ends])
    before = {key: tuple(model.vertex_position(key)) for key in model.vertices}
    connect(model)
    assert not model.attachments and before == {key: tuple(model.vertex_position(key)) for key in model.vertices}


@pytest.mark.parametrize("ends", [((10, 5, 0), (15, 5, 0)), ((10, 10, 0), (15, 10, 0))])
def test_attachments_that_stand_already_stay_right(ends):
    """The end is on a wall already; the deck is connected later and splits its side there or gives its corner point."""
    model, (deck,), (member,), _place = build([DECK], [ends])
    wall = model.add_face([model.add_line(a, b) for a, b in (lambda p: zip(p, p[1:] + p[:1]))(
        [model.add_point(*point) for point in ((10, 2, -4), (10, 10, -4), (10, 10, 4), (10, 2, 4))])],
        surface=Plane((10., 2., -4.), (0., 8., 0.), (0., 0., 8.)))
    refs = EntityRef("member", member), EntityRef("face", wall)
    apply_intersections(model, plan_intersections(model, refs, policy=POLICY), policy=POLICY)
    (first,) = model.attachments.values()
    refs = EntityRef("member", member), EntityRef("face", deck)
    apply_intersections(model, plan_intersections(model, refs, policy=POLICY), policy=POLICY)
    assert model.attachments[first.id] == first
    assert ends_on(model, member, first.target_id, ends[0]) == [first] and len(ends_on(model, member, deck, ends[0])) == 1


def test_no_end_is_moved_farther_than_the_model_length():
    """A deck of 6 km has a pair tolerance of 8e-9; an end 3e-9 off its corner keeps its place and its attachment."""
    deck = [(-6000, 0, 0), (10, 0, 0), (10, 10, 0), (-6000, 10, 0)]
    model, _faces, (member,), _place = build([deck], [((10 + 3e-9, 10, 0), (15, 10, 0))])
    before = {key: tuple(model.vertex_position(key)) for key in model.vertices}
    connect(model)
    assert not model.attachments and before == {key: tuple(model.vertex_position(key)) for key in model.vertices}


@pytest.mark.parametrize("plates, member", [([DECK], ((10, 5, 0), (15, 5, 0))), ([DECK, NEXT], ((10, 10, 0), (10, 15, 0))),
                                            ([DECK, NEXT], ((2, 5, 0), (10, 5, 0))), ([DECK, APART], ((10, 5, 0), (14, 5, 0)))])
def test_survey_and_stored_steps_say_the_same(plates, member):
    model = build(plates, [member])[0]
    plan, store = plan_intersections(model, operands(model), policy=POLICY), IntersectionReuse()
    assert survey_intersections(model, operands(model), policy=POLICY).contacts == plan.contacts
    for _ in range(2):
        assert plan_intersections(model, operands(model), policy=POLICY, reuse=store) == plan


def test_the_opt_in_source_stations_keep_their_answer():
    from anygeometry.r3_source_stations import experimental_source_station_identity
    model, _faces, _members, _place = build([DECK], [[(10, 5, 0), (15, 5, 0)]])
    with experimental_source_station_identity():
        plan = plan_intersections(model, operands(model), policy=POLICY)
        apply_intersections(model, plan, policy=POLICY)
    assert not model.attachments


@pytest.mark.parametrize("deck_first", [True, False])
def test_in_a_folded_sheet_the_member_keeps_the_plate_that_it_meets_at_an_angle(deck_first):
    """One attachment for a sheet: to the wall, as without the contact at the deck, in whose plane the member lies."""
    wall = [WALL[k] for k in (0, 3, 2, 1)]                     # the other way along the shared side
    model, faces, (member,), _place = build([DECK, wall] if deck_first else [wall, DECK], [[(10, 5, 0), (15, 5, 0)]])
    wall = faces[1 if deck_first else 0]
    model.add_sheet(faces)
    connect(model)
    item, = [item for item in model.attachments.values() if item.source_kind == "member"]
    assert item.source_id == member and item.target_id == wall


def test_a_run_along_a_plate_that_meets_the_other_at_its_corner_is_the_connection():
    model, faces, _members, _place = build([DECK], [])
    ring = model.add_points([(10, 10, 0), (10, 20, 0), (10, 20, 5), (10, 10, 5)])
    model.add_face([model.add_line(a, b) for a, b in zip(ring, ring[1:] + ring[:1])], surface=Plane((10, 10, 0), (0, 10, 0), (0, 0, 5)))
    model.add_member([model.add_line(*model.add_points([(10, 15, 0), (10, 10, 0)]))])
    connect(model)
    found = [item for item in model.attachments.values() if item.source_kind == "member"]
    assert found and not [item for item in found if item.target_id == faces[0]]


def test_a_member_with_a_point_on_the_corner_has_one_contact_there():
    model, (deck,), (member,), _place = build([DECK], [[(8, 12, 0), (10, 10, 0), (12, 8, 0)]])
    plan = plan_intersections(model, operands(model), policy=POLICY)
    contact, = [item for item in plan.contacts if item.face_id is not None]
    assert contact.face_id == deck and contact.member_parameters == ((member, .5),)
    assert [item.face_id for item in survey_intersections(model, operands(model), policy=POLICY).contacts] == [deck]
    connect(model)
    item, = model.attachments.values()
    assert (item.source_id, item.target_id, item.member_range.start) == (member, deck, .5)


def test_a_bent_member_has_one_contact_where_both_its_edges_meet_the_side():
    model, (deck,), (member,), _place = build([DECK], [[(10, 5, 5), (10, 5, 0), (15, 5, 0)]])
    plan = plan_intersections(model, operands(model), policy=POLICY)
    contact, = [item for item in plan.contacts if item.face_id is not None]
    assert contact.face_id == deck and contact.member_parameters == ((member, .5),)
    assert [item.face_id for item in survey_intersections(model, operands(model), policy=POLICY).contacts] == [deck]
    connect(model)
    assert len(model.attachments) == 1


def plate_without_parameters(kind):
    """Plates whose side through (6, 2, 0) has no parameters: past the axes that ``add_plate`` takes from three corners,
    and a triangle drawn from its lines."""
    model = GeometryModel()
    if kind == "tapered":
        return model, model.add_plate(model.add_points([(0, 0, 0), (4, 0, 0), (8, 4, 0), (0, 4, 0)]))
    a, b, c = model.add_points([(4, 0, 0), (8, 4, 0), (0, 4, 0)])
    return model, model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_line(c, a)])


@pytest.mark.parametrize("kind", ["tapered", "triangle"])
@pytest.mark.parametrize("sheet", [False, True])
def test_where_no_parameters_can_be_stored_the_common_point_is_the_joint(kind, sheet):
    model, deck = plate_without_parameters(kind)
    if sheet:
        model.add_sheet([deck])
    member = model.add_member([model.add_line(*model.add_points([(6, 2, 0), (10, 2, 0)]))])
    connect(model)
    start = model.edges[model.member_edge_uses[model.members[member].edge_use_ids[0]].edge_id].start
    assert start in outline(model, deck) and model.vertex_position(start) == pytest.approx((6, 2, 0), abs=1e-9)
    assert not model.attachments and not model.junctions
    connect(model)                                                                          # and again: nothing more
    assert not model.attachments and start in outline(model, deck)


@pytest.mark.parametrize("kind, error", [("tapered", AttachmentStationMismatch), ("triangle", GeometryError)])
def test_a_column_at_such_a_place_is_refused_as_before(kind, error):
    model, _deck = plate_without_parameters(kind)
    model.add_member([model.add_line(*model.add_points([(6, 2, 0), (6, 2, 3)]))])
    with pytest.raises(error):
        connect(model)


def test_two_members_and_two_plates_that_are_not_joined():
    """Each member is in the plane of one plate; the place of the first contact is merged by a later one."""
    model, faces, _members, _place = build([DECK], [])
    members = [model.add_member([model.add_line(*model.add_points([(0, 0, 0), end]))]) for end in ((0, 0, -5), (0, -5, 0))]
    ring = model.add_points([(0, 0, 0), (10, 0, 0), (10, 0, 10), (0, 0, 10)])
    faces.append(model.add_face([model.add_line(a, b) for a, b in zip(ring, ring[1:] + ring[:1])], surface=Plane((0, 0, 0), (10, 0, 0), (0, 0, 10))))
    policy = replace(POLICY, face_connections=False, member_connections=False)
    apply_intersections(model, plan_intersections(model, operands(model), policy=policy), policy=policy)
    assert {(item.source_id, item.target_id) for item in model.attachments.values() if item.target_kind.value == "face"} == {
        (member, face) for member in members for face in faces}


@pytest.mark.parametrize("turned", [False, True])
def test_in_a_sheet_each_member_keeps_the_plate_that_it_meets(turned):
    """Deck and wall are stitched from (5, 0, 0) on and have points of their own at the origin, as the two members have."""
    model = GeometryModel()
    a, b, far, near = model.add_points([(5, 0, 0), (10, 0, 0), (0, 0, 0), (0, 0, 0)])
    common = model.add_line(a, b)

    def plate(origin, corners, axis):
        ring = [b, *model.add_points(corners), origin, a]
        return model.add_face([common, *(model.add_line(p, q) for p, q in zip(ring, ring[1:]))], surface=Plane((0, 0, 0), (10, 0, 0), axis))
    deck = plate(far, [(10, 10, 0), (0, 10, 0)], (0, 10, 0))
    wall = plate(near, [(10, 0, 10), (0, 0, 10)], (0, 0, 10))
    ends = [(0, 0, -5), (0, -5, 0)]                                               # the first meets the deck, the other the wall
    members = [model.add_member([model.add_line(*model.add_points([(0, 0, 0), end]))]) for end in (ends[::-1] if turned else ends)]
    model.add_sheet([deck, wall], orientations=[1, -1])
    policy = replace(POLICY, face_connections=False, member_connections=False)
    apply_intersections(model, plan_intersections(model, operands(model), policy=policy), policy=policy)
    found = {(item.source_id, item.target_id) for item in model.attachments.values() if item.target_kind.value == "face"}
    assert found == set(zip(members[::-1] if turned else members, (deck, wall)))


def fold(joined, axis=((0, 0, 0), (10, 0, 0))):
    """A deck in z = 0 and a wall in y = 0 along the x axis, with or without a common side; ``axis`` is of the wall's plane."""
    model = GeometryModel()
    a, b = model.add_points([(0, 0, 0), (10, 0, 0)])
    common, faces = model.add_line(a, b), []
    for corners, surface in (([(10, 10, 0), (0, 10, 0)], Plane((0, 0, 0), (10, 0, 0), (0, 10, 0))),
                             ([(10, 0, 10), (0, 0, 10)], Plane(axis[0], axis[1], (0, 0, 10)))):
        if faces and not joined:
            a, b = model.add_points([(0, 0, 0), (10, 0, 0)])
            common = model.add_line(a, b)
        ring = [b, *model.add_points(corners), a]
        faces.append(model.add_face([common, *(model.add_line(p, q) for p, q in zip(ring, ring[1:]))], surface=surface))
    return model, faces


def only_to_faces(model, ends):
    members = [model.add_member([model.add_line(*model.add_points([(0, 0, 0), end]))]) for end in ends]
    policy = replace(POLICY, face_connections=False, member_connections=False)
    apply_intersections(model, plan_intersections(model, operands(model), policy=policy), policy=policy)
    return members


@pytest.mark.parametrize("axis", [((0, 0, 0), (10, 0, 0)), ((1, 0, 0), (1, 0, 0))])
def test_members_on_a_fold_in_one_sheet_keep_their_records(axis):
    """Both are attached to the deck, as they were; the stored axes of the wall need not reach the place."""
    model, (deck, wall) = fold(True, axis)
    model.add_sheet([deck, wall], orientations=[1, -1])
    members = only_to_faces(model, [(0, 0, -5), (0, -5, 0)])
    assert {(item.source_id, item.target_id) for item in model.attachments.values()
            if item.kind.value == "member_through_face"} == {(member, deck) for member in members}


def test_members_attached_to_each_other_stay_so_where_plates_get_a_common_point():
    model, faces = fold(False)
    members = only_to_faces(model, [(0, 0, -5), (5, 0, -5), (0, -5, 0)])
    pairs = {(item.source_id, item.target_id) for item in model.attachments.values() if item.target_kind.value == "member"}
    assert pairs == {(members[0], members[1])}
    assert {(item.source_id, item.target_id) for item in model.attachments.values() if item.target_kind.value == "face"} == {
        (member, face) for member in members for face in faces}


@pytest.mark.parametrize("split", [False, True])
def test_connecting_a_fold_of_one_sheet_again_loses_nothing(split):
    """Deck and wall in one sheet that share only half of the fold; also with a third member that comes later.

    The two members share a point after the first time, so main's joint adds a record; a third time adds none."""
    model = GeometryModel()
    a, b, c, d = model.add_points([(0, 0, 0), (5, 0, 0), (10, 0, 0), (0, 0, 0)])
    e, f, g, h = model.add_points([(10, 10, 0), (0, 10, 0), (10, 0, 10), (0, 0, 10)])
    shared = model.add_line(b, c)
    deck = model.add_face([model.add_line(a, b), shared, model.add_line(c, e), model.add_line(e, f), model.add_line(f, a)])
    wall = model.add_face([model.add_line(d, b), shared, model.add_line(c, g), model.add_line(g, h), model.add_line(h, d)])
    model.add_sheet([deck, wall], orientations=[1, -1])
    for end in ((0, 0, -5), (0, -5, 0)):
        model.add_member([model.add_line(model.add_point(0, 0, 0), model.add_point(*end))])
    policy = replace(POLICY, face_connections=False, member_connections=False)

    def connect():
        apply_intersections(model, plan_intersections(model, operands(model), policy=policy), policy=policy)
        return dict(model.attachments), dict(model.junctions)

    def holds(before, after):
        return all(old.items() <= new.items() for old, new in zip(before, after))

    first = connect()
    again = connect()
    assert first[0] and holds(first, again) and len(again[0]) <= len(first[0]) + 2 and connect() == again
    if split:
        new = model.add_member([model.add_line(model.add_point(0, 0, 0), model.add_point(5, 0, -5))])
        second = connect()
        assert holds(again, second) and holds(second, last := connect()) and connect() == last
        assert new in {item.member_id for item in second[0].values()}            # its joint is made as on main, with who is there


def test_a_brace_connected_to_the_wall_first_is_attached_to_the_deck_as_without_it():
    """The deck is the plate that the joint attaches to; an earlier record to the wall of the same sheet is not that."""
    model, brace = GeometryModel(), None
    a, b, c, d, e, f = model.add_points([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (10, 0, 10), (0, 0, 10)])
    fold = model.add_line(a, b)
    deck = model.add_face([fold, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)])
    wall = model.add_face([fold, model.add_line(b, e), model.add_line(e, f), model.add_line(f, a)])
    model.add_sheet([deck, wall], orientations=[1, -1])
    brace = model.add_member([model.add_line(model.add_point(5, 0, 0), model.add_point(5, 0, -5))])
    for faces in ((wall,), (deck, wall)):
        handles = [model.handle("face", face) for face in faces] + [model.handle("member", brace)]
        apply_intersections(model, plan_intersections(model, handles, policy=POLICY), policy=POLICY)
    assert deck in {face for item in model.attachments.values() for face in item.metadata.get("face_sequence", ())}


@pytest.mark.parametrize("sheet", [False, True])
@pytest.mark.parametrize("single_first", [True, False])
def test_an_attachment_from_a_single_connect_is_not_made_twice(single_first, sheet):
    """``apply_imprint`` and the batch route describe the same attachment in other words."""
    model = GeometryModel()
    face = model.add_face(model.add_polyline(model.add_points([(0, 0, 0), (10, 0, 0), (10, 4.25, 0), (10, 10, 0), (0, 10, 0)]), close=True))
    if sheet:
        model.add_sheet([face])
    start = next(number for number in model.vertices if tuple(model.vertex_position(number)) == (10, 4.25, 0))
    member = model.add_member([model.add_line(start, model.add_point(14, 4.25, 0))])

    def single():
        apply_imprint(model, plan_imprint(model, model.handle("member", member), model.handle("face", face), policy="connect"), policy="connect")

    for connect_once in (single, lambda: connect(model), lambda: connect(model)) if single_first else (lambda: connect(model), single, lambda: connect(model)):
        connect_once()
        assert len(model.attachments) == 1
    assert len(model.junctions) == 1


@pytest.mark.parametrize("as_sheet", [False, True])
@pytest.mark.parametrize("deck_first", [False, True])
@pytest.mark.parametrize("round_wall", [False, True])
def test_a_member_turned_into_the_plane_keeps_its_record_to_the_sheet(round_wall, deck_first, as_sheet):
    """It was attached to the fold of deck and wall while it ran out of one of their planes."""
    model = GeometryModel()
    a, b, c, d = model.add_points([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)])
    e, f = model.add_points([(10, 0, 5), (0, 0, 5)])
    fold = model.add_arc(a, model.add_point(5, 5, 0), b) if round_wall else model.add_line(a, b)
    top = model.add_arc(e, model.add_point(5, 5, 5), f) if round_wall else model.add_line(e, f)

    def deck():
        return model.add_face([fold, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)], surface=Plane((0, 0, 0), (10, 0, 0), (0, 10, 0)))

    def wall():
        return model.add_face([model.add_line(a, f), top, model.add_line(e, b), fold], surface=(
            Cylinder((5, 0, 0), (0, 0, 1), (1, 0, 0), 5.0, 5.0) if round_wall else Plane((0, 0, 0), (0, 0, 5), (10, 0, 0))))

    sheet = model.add_sheet([deck(), wall()] if deck_first else [wall(), deck()])
    end = model.add_point(14, 0 if round_wall else 4, 3 if round_wall else 0)
    member = model.add_member([model.add_line(b, end)])
    handles = [("member", member), *([("sheet", sheet)] if as_sheet else [("face", face) for face in model.faces])]
    connect_these(model, *handles)
    before = len(model.attachments), len(model.junctions)
    model.move_point(end, 14, 0, 0)
    for _ in range(2):
        connect_these(model, *handles)
        # Through a round wall the turned member runs square, so that it gets main's own joint there, with a record of that face.
        assert before == (1, 1) and (len(model.attachments), len(model.junctions)) == ((2, 2) if round_wall and deck_first else (1, 1))


@pytest.mark.parametrize("as_sheet", [False, True])
@pytest.mark.parametrize("points", [[(13, 2.25), (10, 4.25), (15, 6.25)], [(10, 4.25), (15, 6.25)]])
def test_a_brace_with_a_bend_on_the_side_keeps_its_record(points, as_sheet):
    """It was attached while its tips were off the plane; the station of a bend is inside the member."""
    model = GeometryModel()
    face = model.add_face(model.add_polyline(model.add_points([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)]), close=True))
    sheet = model.add_sheet([face])
    heights = [0 if x == 10 else 2 * (-1) ** number for number, (x, _y) in enumerate(points)]
    made = model.add_points([(x, y, z) for (x, y), z in zip(points, heights)])
    member = model.add_member([model.add_line(a, b) for a, b in zip(made, made[1:])])
    handles = [("sheet", sheet) if as_sheet else ("face", face), ("member", member)]
    connect_these(model, *handles)
    assert (len(model.attachments), len(model.junctions)) == (1, 1)
    for vertex, (x, y) in zip(made, points):
        model.move_point(vertex, x, y, 0)
    for _ in range(2):
        connect_these(model, *handles)
        assert (len(model.attachments), len(model.junctions)) == (1, 1)


def test_a_record_that_no_longer_fits_the_plate_is_made_again():
    """A post on a plate's side, then the plate is made longer and a beam in its plane is added at the same place."""
    model = GeometryModel()
    ring = model.add_points([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)])
    model.add_face(model.add_polyline(ring, close=True))
    post = model.add_member([model.add_line(model.add_point(10, 5, 0), model.add_point(10, 5, -5))])
    policy = replace(POLICY, face_connections=False, member_connections=False)
    apply_intersections(model, plan_intersections(model, operands(model), policy=policy), policy=policy)
    for vertex, x in ((ring[2], 10), (ring[3], 0)):
        model.move_point(vertex, x, 20, 0)
    model.add_member([model.add_line(model.add_point(10, 5, 0), model.add_point(15, 5, 0))])
    apply_intersections(model, plan_intersections(model, operands(model), policy=policy), policy=policy)
    joint = max(model.junctions.values(), key=lambda item: item.id)
    records = [model.attachments[key] for key in joint.attachment_ids]
    assert len(records) == 2 and post in {item.member_id for item in records}
    for item in records:
        assert math.dist(model.face_point(item.target_id, *(value.start for value in item.target_parameters)), (10, 5, 0)) < 1e-9


def test_the_place_beside_a_relief_slot_is_found():
    """A plate from its lines with a slot 0.1 m from its corner; a member lands on the strip beside it."""
    model = GeometryModel()
    corners = [(0, 0), (10, 0), (10, 10), (.3, 10), (.3, .25), (.1, .25), (.1, 10), (0, 10)]
    face = model.add_face(model.add_polyline(model.add_points([(x, y, 0) for x, y in corners]), close=True))
    member = model.add_member([model.add_line(model.add_point(.05, 10, 0), model.add_point(.05, 11, 0))])
    apply_intersections(model, plan_intersections(model, operands(model), policy=POLICY), policy=POLICY)
    record, = model.attachments.values()
    assert record.member_id == member and len(model.faces) == 1
    uv = [item.start for item in record.target_parameters]
    assert math.dist(model.face_point(record.target_id, *uv), (.05, 10, 0)) < 1e-12


def test_connecting_a_fold_again_loses_nothing():
    """The members share a point then, so there is one more junction; no more records, and a third time adds nothing."""
    model, _faces = fold(False)
    only_to_faces(model, [(0, 0, -5), (5, 0, -5), (0, -5, 0)])
    policy = replace(POLICY, face_connections=False, member_connections=False)
    states = [(dict(model.attachments), dict(model.junctions))]
    for _ in range(2):
        apply_intersections(model, plan_intersections(model, operands(model), policy=policy), policy=policy)
        states.append((dict(model.attachments), dict(model.junctions)))
    assert states[1] == states[2] and states[1][0] == states[0][0] and states[0][1].items() <= states[1][1].items()


def test_connecting_again_makes_no_junction_that_is_part_of_another():
    """Two members with a point each are joined to each other and the plate; their common point later gives no smaller junction."""
    model, face, _sheet = deck_in_a_sheet()
    members = [model.add_member([model.add_line(model.add_point(10, 5, 0), model.add_point(*end))]) for end in ((15, 5, 0), (15, 8, 0))]
    everything = [("face", face), *(("member", member) for member in members)]
    connect_these(model, *everything)
    before = dict(model.attachments), dict(model.junctions)
    connect_these(model, *everything)
    assert (dict(model.attachments), dict(model.junctions)) == before
    parts = [(set(item.member_uses), set(item.attachment_ids)) for item in model.junctions.values()]
    assert not [1 for k, a in enumerate(parts) for n, b in enumerate(parts) if k != n and a[0] <= b[0] and a[1] <= b[1]]


def connect_these(model, *handles):
    apply_intersections(model, plan_intersections(model, [model.handle(*item) for item in handles], policy=POLICY), policy=POLICY)
    return {(item.source_id, item.kind.value, item.target_id) for item in model.attachments.values() if item.source_kind == "member"}


def deck_in_a_sheet():
    model = GeometryModel()
    face = model.add_face(model.add_polyline(model.add_points([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)]), close=True))
    return model, face, model.add_sheet([face])


def test_a_plate_connected_before_its_sheet_does_not_stand_for_it():
    model, face, sheet = deck_in_a_sheet()
    post = model.add_member([model.add_line(model.add_point(10, 5, 0), model.add_point(10, 5, -5))])
    connect_these(model, ("face", face), ("member", post))
    first = model.member_edge_uses[model.members[post].edge_use_ids[0]]
    beam = model.add_member([model.add_line(model.edges[first.edge_id].start, model.add_point(15, 5, 0))])
    records = connect_these(model, ("sheet", sheet), ("member", post), ("member", beam))
    assert {(post, "member_through_face", face), (post, "member_endpoint_on_sheet", sheet), (beam, "member_endpoint_on_sheet", sheet)} <= records


def test_a_fold_connected_one_plate_at_a_time_gets_the_joint_of_both():
    model, (deck, wall) = fold(True)
    model.add_sheet([deck, wall], orientations=[1, -1])
    down, out = (model.add_member([model.add_line(model.add_point(0, 0, 0), model.add_point(*end))]) for end in ((0, 0, -5), (0, -5, 0)))
    connect_these(model, ("face", deck), ("member", down))
    connect_these(model, ("face", wall), ("member", out))
    everything = [("face", deck), ("face", wall), ("member", down), ("member", out)]
    records = connect_these(model, *everything)
    assert {(out, "member_through_face", deck), (down, "member_endpoint_on_member", out)} <= records
    assert connect_these(model, *everything) == records


def test_members_connected_one_at_a_time_get_a_common_junction():
    model, _face, sheet = deck_in_a_sheet()
    members = []
    for end in ((10, 5, -5), (15, 5, 0)):
        members.append(model.add_member([model.add_line(model.add_point(10, 5, 0), model.add_point(*end))]))
        connect_these(model, ("sheet", sheet), ("member", members[-1]))
    everything = [("sheet", sheet), *(("member", member) for member in members)]
    records = connect_these(model, *everything)
    assert set(members) in [{use.member_id for use in item.member_uses} for item in model.junctions.values()]
    count = len(model.junctions)
    assert connect_these(model, *everything) == records and len(model.junctions) == count


@pytest.mark.parametrize("seed", [0, 3])
@pytest.mark.parametrize("kind", ["straight", "end twice", "long handle", "bowed"])
def test_a_straight_member_that_is_stored_as_a_spline_is_attached(kind, seed):
    """Its control points are on the line; a bowed one is not straight, and still out of scope."""
    place, model = turn(seed), GeometryModel()
    face = model.add_face(model.add_polyline(model.add_points([place(p) for p in ((0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0))]), close=True))
    end = (13, 8, 0) if kind == "end twice" else (15, 5, 0)
    a, b = (model.add_point(*place(p)) for p in ((10, 5, 0), end))
    between = {"straight": [(12, 5, 0)], "end twice": [end], "long handle": [(15.1, 5, 0), (13.6, 5, 0)], "bowed": [(12, 6, 0)]}[kind]
    member = model.add_member([model.add_spline(a, [model.add_point(*place(p)) for p in between], b)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    connect(model)
    found = [(item.source_id, item.target_id) for item in model.attachments.values() if item.kind.value == "member_through_face"]
    assert found == ([] if kind == "bowed" else [(member, face)]) and len(survey.contacts) == len(found)


@pytest.mark.parametrize("seed", [0, 3])
@pytest.mark.parametrize("y", [5, 0, 7.3])
def test_a_flat_plate_with_a_nurbs_chart_gets_its_record(y, seed):
    """That chart gives points for parameters, but no parameters for a point."""
    place, model = turn(seed), GeometryModel()
    corners = [place(p) for p in ((0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0))]
    face = model.add_plate(model.add_points(corners))
    knots = (0, 0, 1, 1)
    rows = tuple(tuple(tuple(map(float, corners[k])) for k in row) for row in ((0, 3), (1, 2)))
    model._put_entity("face", replace(model.faces[face], parameterization=NurbsSurface(1, 1, knots, knots, rows)))
    member = model.add_member([model.add_line(model.add_point(*place((10, y, 0))), model.add_point(*place((15, y, 0))))])
    connect(model)
    item, = [item for item in model.attachments.values() if item.kind.value == "member_through_face"]
    assert (item.source_id, item.target_id) == (member, face)
    assert np.linalg.norm(model.face_point(face, *(span.start for span in item.target_parameters)) - place((10, y, 0))) <= 1e-9


@pytest.mark.parametrize("gap", [2e-9, 5e-9, 9e-9])
def test_a_brace_just_clear_of_a_corner_is_no_contact(gap):
    """The corner is within the parameter tolerance of a long side, but not within the length tolerance of the model."""
    model, _faces, _members, _place = build([DECK], [[(10 + gap, 10, 0), (8, 15, 0)]])
    plan = plan_intersections(model, operands(model), policy=POLICY)
    assert not plan.contacts and not survey_intersections(model, operands(model), policy=POLICY).contacts


def test_the_station_on_an_opening_of_a_notched_plate_names_the_place():
    ring = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (7, 10, 0), (7, 6, 0), (3, 6, 0), (3, 10, 0), (0, 10, 0)]
    model, (deck,), (member,), _place = build([ring], [[(7.15, 8, 0), (8, 8, 0)]], stored=False,
                                              hole=[(7.15, 7.5, 0), (9, 7.5, 0), (9, 8.5, 0), (7.15, 8.5, 0)])
    connect(model)
    item, = model.attachments.values()
    assert (item.source_id, item.target_id) == (member, deck)
    assert model.face_point(deck, *(span.start for span in item.target_parameters)) == pytest.approx((7.15, 8, 0), abs=1e-9)


@pytest.mark.parametrize("seed", [0, 3])
@pytest.mark.parametrize("start, end", [((7, 8, 0), (6, 8, 0)), ((3, 7, 0), (4, 7, 0)), ((7, 6, 0), (6, 9, 0)),
                                        ((4, 6, 0), (4, 9, 0)), ((3, 10, 0), (5, 12, 0))])
def test_the_station_in_a_notch_names_the_place(start, end, seed):
    """Without a stored plane the face parameters come from an iteration, which ended 1.46 m from (7, 8, 0)."""
    place, model = turn(seed), GeometryModel()
    corners = [(0, 0), (10, 0), (10, 10), (7, 10), (7, 6), (3, 6), (3, 10), (0, 10)]
    ring = model.add_points([place((*p, 0)) for p in corners])
    deck = model.add_face([model.add_line(a, b) for a, b in zip(ring, ring[1:] + ring[:1])])
    member = model.add_member([model.add_line(*model.add_points([place(start), place(end)]))])
    connect(model)
    item, = [item for item in model.attachments.values() if item.kind.value == "member_through_face"]
    assert (item.source_id, item.target_id) == (member, deck)
    station = model.face_point(deck, *(span.start for span in item.target_parameters))
    assert np.linalg.norm(station - place(start)) <= 1e-9


def test_a_notched_plate_with_its_sides_stored_as_a_coons_chart():
    """The nearest-point search of that chart ends 1.46 m away."""
    model = GeometryModel()
    corners = [(0, 0), (10, 0), (10, 10), (7, 10), (7, 6), (3, 6), (3, 10), (0, 10)]
    ring = model.add_points([(*p, 0) for p in corners])
    deck = model.add_face([model.add_line(a, b) for a, b in zip(ring, ring[1:] + ring[:1])])

    def along(side):                                                                 # a point for each metre: the lengths are whole
        points = [model.vertex_position(model.oriented_start_vertex(side[0]))]
        for use in side:
            end = np.asarray(model.vertex_position(model.oriented_end_vertex(use)))
            points += list(np.linspace(points[-1], end, round(np.linalg.norm(end - points[-1])) + 1)[1:])
        return np.array(points)

    bottom, right, top, left = map(along, model.faces[deck].sides())
    chart = CoonsSurface(bottom, right, top[::-1], left[::-1])
    model._put_entity("face", replace(model.faces[deck], parameterization=chart))
    member = model.add_member([model.add_line(*model.add_points([(7, 8, 0), (6, 8, 0)]))])
    assert model.validate_topology() == ()
    connect(model)
    item, = [item for item in model.attachments.values() if item.kind.value == "member_through_face"]
    assert item.source_id == member
    assert np.linalg.norm(model.face_point(deck, *(span.start for span in item.target_parameters)) - (7, 8, 0)) <= 1e-9


def test_no_member_near_a_side_is_ruled_out_early():
    """Random straight members in the plane of random plates, many with an end on a side or a few tolerances off it."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.member_arrangements import touching_ends, with_an_end_near_a_side
    random, touched, laid = np.random.default_rng(5), 0, []
    for seed in range(12):
        place, model = turn(seed), GeometryModel()
        corners = [(8 * math.cos(t), 6 * math.sin(t)) for t in np.sort(random.uniform(0, math.tau, 5))]
        face = model.add_face(model.add_polyline(model.add_points([place((*p, 0)) for p in corners]), close=True))
        middle, rim = np.mean(corners, axis=0), lambda t, r=.2: middle + (r * math.cos(t), r * math.sin(t))
        ring = model.add_points([place((*rim(k * math.pi / 2), 0)) for k in range(4)])
        support = Plane(place((0, 0, 0)), *(np.subtract(place(way), place((0, 0, 0))) for way in ((1, 0, 0), (0, 1, 0))))
        model._put_entity("face", replace(model.faces[face], surface=support, holes=(tuple(OrientedEdge(model.add_arc(
            ring[k], model.add_point(*place((*rim((k + .5) * math.pi / 2), 0))), ring[(k + 1) % 4]), True) for k in range(4)),)))
        domain = model._material_domain(face)
        for number in range(20):                                                            # on the rim of the opening
            start = rim(random.uniform(0, 7), .2 + random.choice([0, 5e-10, 3e-9, 1e-6]))
            laid.append((number, LinePath(*(tuple(map(float, place((*p, 0)))) for p in (start, start + random.normal(size=2)))), face + 100 * seed, domain, (), 1e-9))
        for number in range(60):
            k, share = random.integers(5), random.choice([0, 1, random.uniform()])
            on = (1 - share) * np.array(corners[k]) + share * np.array(corners[(k + 1) % 5])
            off = random.normal(size=2)
            start = on + off / np.linalg.norm(off) * random.choice([0, 1e-12, 5e-10, 3e-9, 1e-6, 1])
            end = start + random.normal(size=2) * 5
            ends = [tuple(map(float, place((*p, 0)))) for p in ((start, end) if number % 2 else (end, start))]
            laid.append((number, LinePath(*ends), face + 100 * seed, domain, (), 1e-9))
        support = Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))                                    # beside a cover: arcs, then a spline
        ring = model.add_points([(3 * math.cos(k * math.pi / 2) + 50, 2 * math.sin(k * math.pi / 2), 0) for k in range(4)])
        cover = model.add_face([model.add_curve(ring[k], ring[(k + 1) % 4], EllipticArc((50., 0., 0.), (3., 0., 0.), (0., 2., 0.), k * math.pi / 2, math.pi / 2))
                                if k else model.add_spline(ring[0], [model.add_point(53, 1.1, 0), model.add_point(51.7, 2, 0)], ring[1]) for k in range(4)], surface=support)
        domain = model._material_domain(cover)
        for number in range(80):
            t = random.uniform(0, 1)
            on = (np.array((math.cos(a := (1 + 3 * t) * math.pi / 2) * 3 + 50, math.sin(a) * 2)) if number % 2 else
                  np.array([[53, 0], [53, 1.1], [51.7, 2], [50, 2]]).T @ [(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3])
            way = random.normal(size=2)
            start = on + way / np.linalg.norm(way) * random.choice([0, 5e-10, 3e-9, 1e-6, .3])
            laid.append((number, LinePath(*(tuple(map(float, (*p, 0))) for p in (start, start + way * 3))), cover + 100 * seed, domain, (), 1e-9))
    near = {id(item) for item in with_an_end_near_a_side(laid)}
    for item in laid:
        found = touching_ends(item[1], item[3], (), 1e-9)
        touched += len(found)
        assert id(item) in near or not found
    assert touched > 500 and len(near) < .85 * len(laid)


def test_a_bent_member_on_an_inclined_plate_has_one_contact():
    """Its two edges give the parameter of the bend with another last digit."""
    model, (deck,), _members, _place = build([[(0, 1, 3), (10, 1, 13), (10, 11, 23), (0, 11, 13)]],
                                             [[(10, 6, 23), (10, 6, 18), (15, 6, 23)]])
    plan = plan_intersections(model, operands(model), policy=POLICY)
    assert [item.face_id for item in plan.contacts if item.face_id is not None] == [deck]
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert [item.face_id for item in survey.contacts] == [deck]


def test_a_stiffener_in_pieces_is_not_compared_with_itself_all_over(monkeypatch):
    """24 panels and an axis with an edge in each: every piece ends on the sides of its neighbours."""
    from anygeometry import member_arrangements
    count, calls = 24, []
    panels = [[(2 * k, 0, 0), (2 * k + 2, 0, 0), (2 * k + 2, 3, 0), (2 * k, 3, 0)] for k in range(count)]
    model, _faces, _members, _place = build(panels, [[(2 * k, 1, 0) for k in range(count + 1)]])
    ask = member_arrangements.point_parameters

    def counted(*given, **more):
        calls.append(1)
        return ask(*given, **more)
    monkeypatch.setattr(member_arrangements, "point_parameters", counted)
    plan = plan_intersections(model, operands(model), policy=POLICY)
    assert not [item for item in plan.contacts if item.face_id is not None]
    assert len(calls) < 60 * count

@pytest.mark.parametrize("at", [("start",), ("end",), ("start", "end")])
def test_a_plate_corner_at_a_beam_that_only_touches_a_column(at):
    """The arm of the tripod: its end stands for its contact with the column. A plate that its line only touches with a
    corner, at the other end or at that one, is attached too, in the plan and in the survey."""
    from anygeometry import survey_intersections
    from anygeometry.member_arrangements import MemberEndContact
    from test_member_end_stands_for_contact import _arm

    model, member, line, _support = _arm()
    column, = model.faces
    way = np.subtract(line.end, line.start) / np.linalg.norm(np.subtract(line.end, line.start))
    side = np.cross(way, (1.0, 0.0, 0.0)) / np.linalg.norm(np.cross(way, (1.0, 0.0, 0.0)))
    plates = {}
    for name in at:
        corner, out = np.asarray(getattr(line, name)), -way if name == "start" else way
        plates[model.add_plate([model.add_point(*(corner + place)) for place in (
            0.0 * out, out + side / 2, out + 2 * side, side)])] = 0.0 if name == "start" else 1.0
    policy = IntersectionBatchPolicy(member_face_connections=True, member_connections=False)
    operands = [*(model.handle("face", face) for face in model.faces), model.handle("member", member)]
    plan, survey = (ask(model, operands, policy=policy) for ask in (plan_intersections, survey_intersections))
    expected = {(column, 1.0, True), *((plate, value, False) for plate, value in plates.items())}
    for contacts in (plan.contacts, survey.contacts):
        assert len(contacts) == len(expected)
        assert {(item.face_id, item.member_parameters[0][1], type(item) is MemberEndContact) for item in contacts} == expected
    apply_intersections(model, plan, policy=policy)
    assert sum(item.member_id == member for item in model.attachments.values()) == len(expected)
    assert len(model.members[member].edge_use_ids) == 1


def beside_a_column(other, *, off, gap, first=True):
    """A beam square to an upright column of radius 1 m, its end ``off`` metres outside it, and a plate corner or the end
    of another beam ``gap`` metres farther out. Returns the model, the column, the beam and the other item."""
    model, reach = GeometryModel(), 0.4

    def extra():
        y = 1.0 + off + gap
        points = {"corner": [(0, y, 0), (0, y + 1, 0.5), (0, y + 1, 1), (0, y, 1)], "beam": [(0, y, 0), (0, 3, 3)]}[other]
        ids = [model.add_point(*map(float, point)) for point in points]
        return (model.add_member([model.add_line(*ids)]) if other == "beam" else
                model.add_face([model.add_line(ids[i], ids[(i + 1) % 4]) for i in range(4)], corners=(0, 1, 2, 3)))

    item = extra() if first else None
    start = math.pi / 2 - reach
    corners = [model.add_point(math.cos(a), math.sin(a), z) for z in (-2.0, 2.0) for a in (start, start + 2 * reach)]
    arcs = [model.add_curve(corners[i], corners[i + 1], EllipticArc((0.0, 0.0, z), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), start, 2 * reach))
            for i, z in ((0, -2.0), (2, 2.0))]
    column = model.add_face(
        [arcs[0], model.add_line(corners[1], corners[3]), arcs[1], model.add_line(corners[2], corners[0])], corners=(0, 1, 2, 3),
        surface=Cylinder(origin=(0.0, 0.0, -2.0), axis=(0.0, 0.0, 1.0), radial_direction=(1.0, 0.0, 0.0), radius=1.0, height=4.0))
    beam = model.add_member([model.add_line(model.add_point(0.0, 1.0 + off, 0.0), model.add_point(0.0, 5.0, 0.0))])
    return model, column, beam, extra() if item is None else item


def end_off_the_column(model, beam):
    edge = model.edges[model.member_edge_uses[model.members[beam].edge_use_ids[0]].edge_id]
    return min(math.hypot(*model.vertex_position(vertex)[:2]) for vertex in (edge.start, edge.end)) - 1.0


BOTH = IntersectionBatchPolicy(member_face_connections=True, member_connections=True)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("off, gap, joined", [(0.625e-9, 0.5e-9, False), (0.625e-9, 0.25e-9, True), (0.0, 0.5e-9, True),
                                              (0.5e-9, -0.9e-9, True), (0.625e-9, 0.0, True)])
def test_a_corner_does_not_take_a_beam_end_off_its_column(first, off, gap, joined):
    """Each step is within the tolerance, the sum of the first is not: that beam keeps its column and not the corner."""
    model, column, beam, plate = beside_a_column("corner", off=off, gap=gap, first=first)
    operands = [*(model.handle("face", face) for face in model.faces), model.handle("member", beam)]
    plan, survey = (ask(model, operands, policy=BOTH) for ask in (plan_intersections, survey_intersections))
    expected = {column, plate} if joined else {column}
    assert {contact.face_id for contact in plan.contacts} == {contact.face_id for contact in survey.contacts} == expected
    apply_intersections(model, plan, policy=BOTH)
    assert sum(item.member_id == beam for item in model.attachments.values()) == len(expected)
    assert abs(end_off_the_column(model, beam)) <= 1.001e-9


def test_a_corner_does_not_take_a_beam_end_off_a_plate_that_it_runs_on():
    """The beam runs over the floor, 0.7 nm above it, and the corner of a wall in the plane of the beam is 1.2 nm above it."""
    model = GeometryModel()
    wall, floor = (model.add_plate([model.add_point(*point) for point in points]) for points in (
        [(0.0, 0.0, 1.2e-9), (-1.0, 0.0, 0.5), (-1.0, 0.0, 1.0), (0.0, 0.0, 1.0)], [(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)]))
    beam = model.add_member([model.add_line(model.add_point(0.0, 0.0, 0.7e-9), model.add_point(1.0, 0.0, 0.7e-9))])
    plan = plan_intersections(model, [*(model.handle("face", face) for face in (wall, floor)), model.handle("member", beam)], policy=BOTH)
    assert not [contact for contact in plan.contacts if contact.face_id == wall]
    apply_intersections(model, plan, policy=BOTH)
    floors = {ref.id for ref in model.resolve_ref(EntityRef("face", floor))}
    assert any(floors & set(model.faces_using_edge(model.member_edge_uses[use].edge_id)) for use in model.members[beam].edge_use_ids)
    assert all(abs(model.vertex_position(vertex)[2]) <= 1e-9 for use in model.members[beam].edge_use_ids
               for edge in (model.edges[model.member_edge_uses[use].edge_id],) for vertex in (edge.start, edge.end))


def test_a_joined_beam_does_not_take_a_beam_end_off_its_column():
    """This stopped with ``no vertex N`` before, and is refused by name."""
    model, column, beam, _other = beside_a_column("beam", off=0.625e-9, gap=0.5e-9)
    operands = [model.handle("face", column), *(model.handle("member", member) for member in model.members)]
    plan, before = plan_intersections(model, operands, policy=BOTH), model.revision
    with pytest.raises(GeometryError, match=f"off face:{column}"):
        apply_intersections(model, plan, policy=BOTH)
    assert model.revision == before and abs(end_off_the_column(model, beam) - 0.625e-9) < 1e-15
    model, _column, beam, _other = beside_a_column("beam", off=0.625e-9, gap=0.25e-9)
    apply_intersections(model, plan_intersections(model, [*(model.handle("face", face) for face in model.faces), *(
        model.handle("member", member) for member in model.members)], policy=BOTH), policy=BOTH)
    assert end_off_the_column(model, beam) <= 1.001e-9


def test_a_corner_does_not_take_a_beam_end_off_a_column_of_an_earlier_step():
    """The column is connected first, and is no operand when the plate is."""
    model, column, beam, plate = beside_a_column("corner", off=0.625e-9, gap=0.5e-9)
    apply_intersections(model, plan_intersections(
        model, [model.handle("face", column), model.handle("member", beam)], policy=BOTH), policy=BOTH)
    plan = plan_intersections(model, [model.handle("face", plate), model.handle("member", beam)], policy=BOTH)
    assert not plan.contacts
    apply_intersections(model, plan, policy=BOTH)
    assert abs(end_off_the_column(model, beam) - 0.625e-9) < 1e-15


def plate_off_its_own_plane():
    """It, a plate that is not, and a beam from a corner of one to a corner of the other. The model, its operands, and these."""
    model = GeometryModel()
    bent, flat = (model.add_face([model.add_line(ids[i], ids[(i + 1) % 4]) for i in range(4)], corners=(0, 1, 2, 3), surface=surface)
                  for ids, surface in (([model.add_point(*map(float, point)) for point in points], surface) for points, surface in (
                      ([(0, 0, 0), (1, 0, 0), (1, 1, 8e-9), (0, 1, 0)], Plane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))),
                      ([(3, 0, 0), (4, 0, 0), (4, 1, 0), (3, 1, 0)], Plane((3.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))))))
    beam = model.add_member([model.add_line(model.add_point(1.0, 0.0, 0.0), model.add_point(3.0, 0.0, 0.0))])
    operands = [*(model.handle("face", face) for face in (bent, flat)), model.handle("member", beam)]
    return model, operands, beam, bent, flat


@pytest.mark.parametrize("parallel", [False, True])
def test_a_plate_off_its_own_plane_keeps_the_answer_without_the_joint(parallel, monkeypatch, tmp_path):
    """A plate read from a file with nine digits has corners some nanometres off its stored plane. Nothing was asked of it
    before; a beam that only touches its corner must not refuse the model. The other plate of the model keeps its joint."""
    if parallel:
        monkeypatch.setenv("ANYGEOMETRY_PLANNING_SCRATCH_ROOT", str(tmp_path / "planning"))
        monkeypatch.setenv("ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING", "1")
    model, operands, beam, bent, flat = plate_off_its_own_plane()
    if parallel:
        from anygeometry.runtime_diagnostics import collect_runtime_records

        with collect_runtime_records() as records:
            plan_intersections(model, operands, policy=POLICY)
        record, = records["parallel_planning"]              # a worker had the plate and declined; the host planned it again
        assert record["disposition"] == "serial" and "off its support" in record["reason"]
    for reuse in ({}, {"reuse": IntersectionReuse()}) if not parallel else ({},):
        plan, survey = plan_intersections(model, operands, policy=POLICY, **reuse), survey_intersections(model, operands, policy=POLICY, **reuse)
        for answer in (plan, survey):
            assert [(contact.face_id, contact.member_parameters) for contact in answer.contacts] == [(flat, ((beam, 1.0),))]
        assert not survey.refused
    apply_intersections(model, plan, policy=POLICY)
    assert [item.target_id for item in model.attachments.values() if item.member_id == beam] == [flat]


def test_a_cancellation_is_not_taken_for_a_plate_that_cannot_be_laid_out(monkeypatch):
    """Every poll in turn says stop once: before, while and after the first plate is refused and left without the beam."""
    from anygeometry import batch_intersections, member_arrangements

    def asked(check):
        model, operands, *_rest = plate_off_its_own_plane()
        return plan_intersections(model, operands, policy=replace(POLICY, cancellation_check=check))

    polls, again, laid_out, real = [], [], [], member_arrangements.without_touching
    monkeypatch.setattr(member_arrangements, "without_touching", lambda *args: again.append(len(polls)) or real(*args))
    arrange = batch_intersections.arrange_material

    def polled(*args, **options):
        """It can refuse before its first poll, as for this plate, or after it."""
        laid_out.append(len(polls))
        options["cancellation_check"]()
        return arrange(*args, **options)

    monkeypatch.setattr(batch_intersections, "arrange_material", polled)
    asked(lambda: bool(polls.append(1)))
    assert len(again) == 1 and laid_out[0] < again[0] < len(polls)      # polled in the refused layout, and later
    for stop in range(len(polls)):
        count = iter(range(len(polls) * 2))
        with pytest.raises(GeometryError, match="cancelled"):
            asked(lambda: next(count) == stop)


def test_beams_joined_to_each_other_and_to_a_corner_near_them():
    """The ends of two beams and a corner have points of their own, less than a nanometre apart. The corner moves the joint of the
    beams; their contact is at the joint then, at the very ends of both, and the beams have their record."""
    model, nano = GeometryModel(), 1e-9
    plate = model.add_plate([model.add_point(*point) for point in ((0, 0, 0), (1, 0, 0), (1, 2, 0), (0, 2, 0))])
    beams = [model.add_member([model.add_line(model.add_point(*place), model.add_point(*far))]) for place, far in (
        ((1 + 0.88 * nano, 2 + 0.77 * nano, -0.26 * nano), (1, 3.3, 0)), ((1 + 0.71 * nano, 2 + 0.16 * nano, 0.08 * nano), (2.3, 2, 0)))]
    operands = [model.handle("face", plate), *(model.handle("member", beam) for beam in beams)]
    apply_intersections(model, plan_intersections(model, operands, policy=BOTH), policy=BOTH)
    ranges = {(item.member_id, item.target_kind.value, item.member_range.start) for item in model.attachments.values() if item.member_id}
    assert {(beams[1], "face", 0.0)} <= ranges and any(kind == "member" and start == 0.0 for _beam, kind, start in ranges)
    junction, = model.junctions.values()
    assert {(use.member_id, use.member_range.start) for use in junction.member_uses} == {(beam, 0.0) for beam in beams}


def test_a_corner_near_a_beam_on_an_extruded_wall_is_answered():
    """Whether the end stays on a wall without a plane, cylinder or cone is not checked; it must not stop the plan."""
    from anygeometry.extrusions import BezierDirectrix
    from anygeometry.surfaces import ExtrudedSurface

    model = GeometryModel()
    plate = model.add_plate([model.add_point(*point) for point in (
        (1.0, 0.5 + 0.75e-9 + 0.5e-9, 0.7), (1.0, 1.5, 0.2), (1.0, 1.5, 0.4), (1.0, 0.9, 0.6))])
    controls = ((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (2.0, 0.0, 0.0))
    corners = [model.add_point(*point) for point in ((0, 0, 0), (2, 0, 0), (2, 0, 2), (0, 0, 2))]
    low, high = (model.add_spline(corners[a], [model.add_point(1.0, 1.0, z)], corners[b]) for a, b, z in ((0, 1, 0.0), (3, 2, 2.0)))
    wall = model.add_face([low, model.add_line(corners[1], corners[2]), high, model.add_line(corners[3], corners[0])],
                          corners=(0, 1, 2, 3), surface=ExtrudedSurface(BezierDirectrix(controls), (0.0, 0.0, 2.0)))
    beam = model.add_member([model.add_line(model.add_point(1.0, 0.5 + 0.75e-9, 0.7), model.add_point(1.0, 0.5 + 0.75e-9, 1.3))])
    operands = [*(model.handle("face", face) for face in (plate, wall)), model.handle("member", beam)]
    for ask in (plan_intersections, survey_intersections):
        assert plate in {contact.face_id for contact in ask(model, operands, policy=POLICY).contacts}
