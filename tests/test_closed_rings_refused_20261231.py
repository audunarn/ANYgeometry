"""Closed cuts: what lies near a cut, what is refused by name, and what the caller's own code may do meanwhile."""
import math
from collections import Counter
from dataclasses import fields, replace

import numpy as np
import pytest

from anygeometry import (CancellationSignal, ConnectionIntent, GeometryModel, IntersectionBatchPolicy, IntersectionReuse,
                         apply_intersections, bounded_nurbs, plan_intersections)
from anygeometry.batch_intersections import IntersectionPlan
from anygeometry.closed_section_cuts import RingPlan
from anygeometry.errors import GeometryError
from anygeometry.nurbs import NurbsSurface
from anygeometry.serialization import to_dict
from anygeometry.surfaces import Plane

from closed_ring_models import (POLICY, beam, cut, deck, dome, far_beam, knots, opening, operands, paraboloid, patch, pieces, pipe,
                                places, plate, shell, surface)

RADIUS = math.sqrt(3.6)                                     # of the cut at 1.1 m, round (2, 2)
SIDE = 2 + RADIUS
LIMIT = 1e-8                                                # the tolerance that counts for whole faces of this size


def round_dome(model):
    return patch(model, paraboloid(2.)[0])


def low_deck(model, **options):
    return deck(model, 1.1, **options)


def build(*makes):
    model = GeometryModel()
    for make in makes:
        make(model)
    return model


def planned(*makes, policy=POLICY):
    model = build(*makes)
    return plan_intersections(model, operands(model), policy=policy)


def refused(*makes, policy=POLICY):
    model = build(*makes)
    before = to_dict(model)
    with pytest.raises(GeometryError) as error:
        plan_intersections(model, operands(model), policy=policy)
    assert to_dict(model) == before
    return str(error.value)


def cells(plan):
    return [len(item.cells) for item in plan.arrangements]


@pytest.fixture
def today(monkeypatch):
    """What the routes of today say: without the note there is no second question."""
    def ask(function):
        with monkeypatch.context() as patched:
            patched.setattr(bounded_nurbs, "call_note", lambda *_args: None)
            return function()
    return ask


# ---------------------------------------------------------------------------------------------- near a cut

def edge_at(gap):
    return round_dome, lambda model: low_deck(model, high=(SIDE + gap, 5.)), far_beam


def stiffener_at(gap):
    return round_dome, low_deck, lambda model: beam(model, (SIDE + gap, -1, 1.1), (SIDE + gap, 5, 1.1))


def opening_at(gap):
    return round_dome, lambda model: opening(model, low_deck(model), (SIDE + gap, 1.9, 1.1), (SIDE + .5, 1.9, 1.1),
                                             (SIDE + .5, 2.1, 1.1), (SIDE + gap, 2.1, 1.1)), far_beam


def deck_at(gap):
    return round_dome, low_deck, lambda model: deck(model, 1.1 + gap), far_beam


def deck_above(gap):
    return round_dome, low_deck, lambda model: deck(model, 2. + gap), far_beam


@pytest.mark.parametrize("near, count, reason", [
    (edge_at, [2, 2], "a plate ends inside the curved face"), (stiffener_at, [3, 2], ""), (opening_at, [2, 2], "a plate ends"),
    (deck_at, [2, 2, 3], "two closed cuts come too near each other"), (deck_above, [2, 2], "")])
def test_a_gap_of_a_millimetre_is_cut_and_half_a_tolerance_is_refused(near, count, reason):
    assert cells(planned(*near(1e-3))) == count
    for gap in (LIMIT / 2, 0., 1e-9 / 2):
        assert reason in refused(*near(gap))


def test_two_decks_a_millimetre_apart_take_no_long_search():
    """Such cuts run beside each other all the way: the planes of the two decks say it at once, also when they slope."""
    made = planned(round_dome, lambda model: deck(model, 1.3, slope=.15), lambda model: deck(model, 1.301, slope=.15), far_beam)
    assert cells(made) == [2, 2, 3]


def off_plane(z, plane, low=(-1., -1.), high=(5., 5.)):
    """A plate whose outline lies at ``z`` and whose stated plane at ``plane``: valid within the tolerance of the model."""
    def make(model):
        (x0, y0), (x1, y1) = low, high
        points = model.add_points([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
        return model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)],
                              surface=Plane((x0, y0, plane), (x1 - x0, 0, 0), (0, y1 - y0, 0)))
    return make


def test_the_material_of_a_plate_can_lie_off_its_outline():
    """The outline is 1.4 tolerances above the top of the dome, the stated plane half a tolerance."""
    assert build(off_plane(2 + 1.4 * LIMIT, 2 + .5 * LIMIT)).validate_topology() == ()
    refused(round_dome, low_deck, off_plane(2 + 1.4 * LIMIT, 2 + .5 * LIMIT), far_beam)


@pytest.mark.parametrize("gap", [.5, -.1])
def test_the_shadow_of_an_edge_counts_too(gap):
    """The edge is farther than the tolerance from the cut, but moved onto the plane it comes near it, or crosses it."""
    off = .95
    assert math.hypot(off, gap) > 1. or gap < 0
    if gap < 0:
        off = .998
    make = off_plane(1.1 + off * LIMIT, 1.1, high=(SIDE + gap * LIMIT, 5.))
    assert build(make).validate_topology() == ()
    assert "a plate ends inside the curved face" in refused(round_dome, make, far_beam)


def test_a_flat_nurbs_face_in_the_plane_of_the_deck_is_refused():
    def tile(model):
        return patch(model, surface(lambda i, j: 0., 2, 3, 2., (6., 1.), 1.1))
    refused(round_dome, lambda model: low_deck(model, high=(9., 5.)), tile, far_beam)


def test_a_folded_surface_is_refused():
    def folded(model):
        support = shell()
        controls = [list(row) for row in support.controls]
        for j in range(1, 4):                               # the middle rows change places: the surface goes back over itself
            controls[1][j], controls[3][j] = controls[3][j], controls[1][j]
        return patch(model, replace(support, controls=tuple(map(tuple, controls))))
    refused(folded, deck, far_beam)


@pytest.mark.parametrize("makes, reason", [
    ((round_dome, lambda model: low_deck(model, high=(2., 5.)), far_beam), "a plate ends inside the curved face"),
    ((round_dome, lambda model: deck(model, .5), far_beam), ""),                                  # an open cut
    ((round_dome, low_deck, lambda model: beam(model, (2, 2, 0), (2, 2, 3))), "curve contacts"),   # a pillar through the dome
    ((round_dome, low_deck, lambda model: beam(model, (-1, 2, 1.1), (5, 2, 1.1))), "curve contacts"),
    ((round_dome, low_deck, lambda model: pipe(model, .2, 2., 4.6, 4.6, 0.)), ""),                 # a pipe through the deck
    ((round_dome, lambda model: opening(model, deck(model, 0.), (-.1, -.1, 0), (4.1, -.1, 0), (4.1, 4.1, 0), (-.1, 4.1, 0)),
      far_beam), ""),
    ((round_dome, low_deck, lambda model: plate(model, (2, -1, 0), (2, 5, 0), (2, 5, 3), (2, -1, 3))), ""),  # crosses the cut
])
def test_what_stays_refused(makes, reason, today):
    message = refused(*makes)
    first = today(lambda: refused(*makes))
    assert first in message and reason in message


def test_calls_without_a_closed_cut_keep_the_words_of_today(today):
    for makes in ((round_dome, lambda model: deck(model, .5), far_beam), (round_dome, lambda model: deck(model, 2.), far_beam)):
        assert refused(*makes) == today(lambda: refused(*makes))
    # and one that is planned is planned by the routes of today
    assert type(planned(round_dome, lambda model: deck(model, 5.), far_beam)) is IntersectionPlan


def test_a_wall_on_an_edge_of_the_dome(today):
    """In the call: refused as today. Outside the call: it keeps the edge."""
    def wall(model):
        edge = model.faces[min(model.faces)].loop[0].edge
        ends = model.edges[edge].start, model.edges[edge].end
        x = [tuple(model.vertex_position(end)) for end in ends]
        low = model.add_points([(p[0], p[1], -2.) for p in x])
        return model.add_face([edge, model.add_line(ends[1], low[1]), model.add_line(low[1], low[0]),
                               model.add_line(low[0], ends[0])], surface=Plane(tuple(x[0]), (4., 0, 0), (0, 0, -1.)))
    assert refused(dome, wall, deck, far_beam) == today(lambda: refused(dome, wall, deck, far_beam))
    model = build(dome, wall, deck, far_beam)
    first = model.faces[1].loop
    stored = {use.edge: (model.edges[use.edge], sorted(model.faces_using_edge(use.edge))) for use in first}
    cut(model, [value for value in operands(model) if (value.kind, value.id) != ("face", 2)])
    outer = next(face for face in model.faces.values() if face.surface == shell() and len(face.holes) == 1)
    assert outer.loop == first
    for edge, (value, who) in stored.items():
        assert model.edges[edge] == value
        assert sorted(model.faces_using_edge(edge)) == sorted({outer.id if face == 1 else face for face in who})


def test_a_second_hump_beside_the_deck_is_not_looked_at():
    """A known limit (design, choice 10): with one cut proved, main does not ask whether the two faces nearly touch at another
    place, here half a tolerance under the deck. Closed cuts give the same answer as main for the two alone."""
    def two(model):
        return patch(model, humps(1.6, .8))
    support = humps(1.6, .8)
    top = max(float(support.evaluate(u, .5)[2]) for u in np.linspace(.6, .9, 30001))
    made = planned(two, lambda model: deck(model, top + LIMIT / 2, high=(9., 5.)), far_beam)
    assert cells(made) == [2, 2]


def humps(first, second):
    """8 m by 4 m, with a hump on the left and one on the right."""
    rows = {1: first, 2: first, 6: second, 7: second}
    at, across = places(2, 9), places(4, 5)
    return NurbsSurface(2, 4, knots(2, 9), knots(4, 5), tuple(tuple(
        (8. * at[i], 4. * across[j], rows.get(i, 0.) if 0 < j < 4 else 0.) for j in range(5)) for i in range(9)))


@pytest.mark.parametrize("z, count", [(.8, 2), (.3, 3)])
def test_a_surface_with_two_humps(z, count):
    made = planned(lambda model: patch(model, humps(1.6, .8)), lambda model: deck(model, z, high=(9., 5.)), far_beam)
    assert cells(made) == [count, count]


def bowl(count, degree, height):
    """8 m by 8 m; ``height(r)`` with r from the middle, 5 half way along the edges, where it is 0."""
    middle = (count - 1) / 2

    def place(i, j):
        r = 5 * math.hypot(i - middle, j - middle) / middle
        return height(r) if r < 4.9 and 0 < i < count - 1 and 0 < j < count - 1 else 0.
    return surface(place, degree, count, 8.)


def shapes(items):
    """How many cells have which outer loop (a ring or not) and how many openings."""
    return Counter(items)


def test_three_cuts_inside_each_other():
    """A rim round a dip with a peak in it: from outside to inside three rings; the pieces are ring plates and one disc."""
    support = bowl(11, 3, lambda r: 1. + 3. * math.cos(r * math.pi / 2.2) * (1. - r / 6.))
    plan = planned(lambda model: patch(model, support), lambda model: deck(model, .9, high=(9., 9.)), far_beam)
    for item in plan.arrangements:
        assert shapes((len(cell.outer) == 4, len(cell.holes)) for cell in item.cells) == {(True, 1): 1, (False, 1): 2, (False, 0): 1}


def test_a_piece_that_turns_a_whole_quarter_is_refused_by_name():
    """A limit of the section curve: such a piece has no finite speed at its end. Main alone refuses it too, much later."""
    support = bowl(7, 2, lambda r: 3. if 1. < r < 4. else -2.)
    assert "turns a whole quarter" in refused(lambda model: patch(model, support),
                                              lambda model: deck(model, .9, high=(9., 9.)), far_beam)


def test_a_crater():
    """Two rings inside each other: a ring plate and a disc of the deck, a rim and a floor of the crater."""
    model = GeometryModel()
    faces = dict(dome=patch(model, bowl(11, 2, lambda r: 3. if 1. < r < 4. else -2.)), deck=deck(model, .9, high=(9., 9.)))
    far_beam(model)
    cut(model)
    assert model.validate_topology() == ()
    assert shapes((name, outer[0] == "ring", len(holes)) for name, outer, holes in pieces(model, faces)) == {
        (name, *item): 1 for name in faces for item in ((False, 1), (True, 1), (True, 0))}


# ---------------------------------------------------------------------------------------------- the switches of the policy

def policy(**changes):
    return replace(POLICY, **changes)


@pytest.mark.parametrize("changes", [
    dict(intent=ConnectionIntent.IMPRINT), dict(planning_mode="topology_certified"), dict(seam_policy="ring_split")])
def test_other_ways_of_planning_keep_the_answer_of_today(changes, today):
    makes = round_dome, low_deck, far_beam
    assert refused(*makes, policy=policy(**changes)) == today(lambda: refused(*makes, policy=policy(**changes)))


def test_without_face_connections_nothing_is_cut(monkeypatch):
    monkeypatch.setattr(bounded_nurbs, "CallNote", None)
    assert planned(round_dome, low_deck, far_beam, policy=policy(face_connections=False)).arrangements == ()


@pytest.mark.parametrize("switch", ["member_connections", "member_face_connections"])
def test_the_switches_for_members_work_as_for_flat_plates(switch):
    makes = round_dome, low_deck, lambda model: beam(model, (SIDE + .3, -1, 1.1), (SIDE + .3, 5, 1.1))
    assert cells(planned(*makes, policy=policy(**{switch: False}))) == [2 if switch == "member_face_connections" else 3, 2]


@pytest.mark.parametrize("name, value", [("ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING", "1"), ("ANYGEOMETRY_PLANNING_THREADS", "2")])
def test_the_parallel_planners_keep_the_answer_of_today(name, value, monkeypatch, today):
    monkeypatch.setenv(name, value)
    makes = round_dome, low_deck, far_beam
    assert refused(*makes) == today(lambda: refused(*makes))


# ---------------------------------------------------------------------------------------------- code of the caller

ALONE = dome, deck
WITH_BEAM = dome, deck, far_beam
WITH_BRACKET = dome, lambda model: deck(model, high=(2., 5.))           # the bounded route refuses this one


class Caller:
    """A callback that counts its questions and does ``act(self, number)``."""

    def __init__(self, act=lambda caller, number: False):
        self.act, self.count, self.policy = act, 0, None

    def __call__(self):
        self.count += 1
        return self.act(self, self.count)


def asked(makes, act, reuse=None):
    caller = Caller(act)
    caller.policy = policy(cancellation_check=caller)
    model = build(*makes)
    caller.model = model
    before = to_dict(model)
    try:
        result = plan_intersections(model, operands(model), policy=caller.policy, reuse=reuse)
    except GeometryError as error:
        result = error
    assert to_dict(model) == before
    return caller, result


def told(error):
    chain = []
    while error is not None:
        chain.append((type(error).__name__, str(error)))
        error = error.__cause__
    return chain


@pytest.fixture
def entered(monkeypatch):
    from anygeometry import closed_section_cuts
    calls, first = [], closed_section_cuts.find_rings
    monkeypatch.setattr(closed_section_cuts, "find_rings", lambda *args: (calls.append(1), first(*args))[1])
    return calls


def raises_at(number):
    def act(caller, count):
        if count == number:
            raise GeometryError("mine")
    return act


def stops_at(number):
    return lambda caller, count: count == number


def changes_policy_at(number):
    def act(caller, count):
        if count == number:
            object.__setattr__(caller.policy, "max_predicates", 10 ** 9)
    return act


def replaces_itself_at(number):
    """Another callback in its own place, which sets a limit later on (the case of round 11 of the design)."""
    def act(caller, count):
        if count == number:
            other = Caller(changes_policy_at(1))
            other.policy = caller.policy
            object.__setattr__(caller.policy, "cancellation_check", other)
    return act


@pytest.mark.parametrize("act", [raises_at(1), raises_at(4), stops_at(1), stops_at(4), changes_policy_at(1), changes_policy_at(4),
                                 replaces_itself_at(2)])
@pytest.mark.parametrize("makes", [WITH_BEAM, WITH_BRACKET])
@pytest.mark.parametrize("store", [False, True])
def test_the_code_of_the_caller_ends_the_call_as_today(act, makes, store, today, entered):
    if store and makes is WITH_BRACKET:
        pytest.skip("the bounded route has no store")
    _caller, new = asked(makes, act, IntersectionReuse() if store else None)
    assert not entered
    _caller, old = today(lambda: asked(makes, act, IntersectionReuse() if store else None))
    assert told(new) == told(old) and isinstance(new, GeometryError)


def test_a_callback_that_goes_on_does_not_shut_the_door(entered):
    caller, plan = asked(WITH_BEAM, lambda caller, count: False)
    assert type(plan) is RingPlan and entered and caller.count > 20


def test_what_the_caller_raises_in_the_second_try_comes_out(entered):
    class Mine(GeometryError):
        pass
    mine = Mine("mine")

    def act(caller, number):
        if entered:
            raise mine
    _caller, error = asked(WITH_BEAM, act)
    assert error is mine

    def stop(caller, number):
        return bool(entered) and len(entered) == 2
    _caller, error = asked(WITH_BEAM, stop)
    assert told(error)[0] == ("GeometryError", "intersection planning cancelled")


def test_a_change_that_is_taken_back_ends_the_second_try(entered):
    """Review 1: a pillar exactly through the cut. With the switch for members off for a while it was passed over."""
    x = 2 + math.sqrt(2.)                                   # on the cut at 1.5 m
    makes = round_dome, lambda model: deck(model, 1.5), lambda model: beam(model, (x, 2., 1.), (x, 2., 2.))
    refused(*makes)
    free = asked(makes, lambda caller, count: False)[0].count
    seen = []
    for first in range(0, free, max(1, free // 12)):
        def act(caller, count, first=first):
            if entered:
                seen.append(count)
            object.__setattr__(caller.policy, "member_face_connections", not first < count <= first + 14)
        _caller, result = asked(makes, act)
        assert isinstance(result, GeometryError)
    assert seen


def test_an_operand_that_is_exchanged_for_a_while_is_read_as_it_was_given(entered):
    """Review 2: the pillar through the cut stood in the list of operands, and the far beam was planned in its place."""
    x = 2 + math.sqrt(2.)
    model = build(round_dome, lambda model: deck(model, 1.5), lambda model: beam(model, (x, 2., 1.), (x, 2., 2.)), far_beam)
    pillar = model.handle("member", 1)
    values = [model.handle("face", 1), model.handle("face", 2), pillar]
    for first in (2, 15, 40, 80):
        caller = Caller(lambda caller, count: count in (first, 230) and object.__setattr__(pillar, "id", 2 if count == first else 1))
        try:
            with pytest.raises(GeometryError):
                plan_intersections(model, values, policy=policy(cancellation_check=caller))
        finally:
            object.__setattr__(pillar, "id", 1)


def test_a_transaction_that_is_opened_by_the_callback_ends_the_second_try(entered):
    held = []

    def act(caller, count):
        if entered and not held:
            held.append(caller.model.transaction())
            held[0].__enter__()
    caller = Caller(act)
    chosen = policy(cancellation_check=caller)
    model = caller.model = build(*WITH_BEAM)
    before = to_dict(model)
    with pytest.raises(GeometryError, match="changed during intersection planning"):
        plan_intersections(model, operands(model), policy=chosen)
    assert entered and held
    stop = ValueError("stop")
    held[0].__exit__(ValueError, stop, None)
    assert to_dict(model) == before


class Kind(str):
    """A kind of the caller's own class, which counts how often it is compared."""
    asked = 0
    __hash__ = str.__hash__

    def __eq__(self, other):
        Kind.asked += 1
        return str.__eq__(self, other)


def test_a_kind_of_the_callers_own_class_is_compared_as_often_as_today(today):
    from anygeometry.identity import EntityHandle
    model, counts = build(*ALONE), []
    for run in (lambda function: function(), today):
        Kind.asked = 0
        plan = run(lambda: plan_intersections(
            model, [EntityHandle(model.model_id, Kind("face"), face) for face in (1, 2)], policy=POLICY))
        counts.append((Kind.asked, plan.content_checksum))
    assert counts[0] == counts[1] and counts[0][0]


def test_a_class_of_the_callers_own_is_not_compared(today):
    """Review 2: ``type(x) in (...)`` asks the class of the class."""
    from anygeometry.identity import EntityHandle

    class Meta(type):
        __hash__ = type.__hash__

        def __eq__(self, other):
            raise RuntimeError("compared")

    class Handle(EntityHandle, metaclass=Meta):
        pass

    class Number(int, metaclass=Meta):
        pass

    class Word(str, metaclass=Meta):
        pass
    model = build(*ALONE)
    for first in (Handle(model.model_id, "face", 1), ("face", Number(1)), (Word("face"), 1)):
        try:
            old = today(lambda: plan_intersections(model, [first, ("face", 2)], policy=POLICY).content_checksum)
        except (GeometryError, RuntimeError) as error:
            old = str(error)
        try:
            new = plan_intersections(model, [first, ("face", 2)], policy=POLICY).content_checksum
        except (GeometryError, RuntimeError) as error:
            new = str(error)
        assert new == old


@pytest.mark.parametrize("which", ["class", "integer"])
def test_the_model_number_of_a_handle_is_read_as_often_as_before(today, which):
    """Review 3: a copy of a handle reads its model number once more, which can be an object of the caller's own class."""
    from uuid import UUID

    from anygeometry.identity import EntityHandle
    reads = [0]

    class Number(UUID):
        def __getattribute__(self, key):
            reads[0] += key == "int"
            return super().__getattribute__(key)
    class Whole(int):
        __hash__ = int.__hash__

        def __eq__(self, other):
            reads[0] += type(other) is int and other == 0
            return super().__eq__(other)
    model = build(*ALONE)
    number = {"class": lambda: Number(str(model.model_id)), "integer": lambda: UUID(int=Whole(model.model_id.int))}[which]()
    handle = EntityHandle(number, "face", 1)

    def count():
        reads[0] = 0
        return plan_intersections(model, [handle, 2], policy=POLICY).content_checksum, reads[0]
    assert count() == today(count)


@pytest.mark.parametrize("which", ["deck", "dome"])
def test_a_beam_fastened_along_the_sheet_of_a_cut_face_is_refused(which):
    """Review 3: the joint along the deck stayed one piece across both sides of the ring."""
    from anygeometry import apply_imprint, plan_imprint
    model = build(lambda model: patch(model, paraboloid(2.)[0]), lambda model: deck(model, 1.5), far_beam)
    for face in (1, 2):
        model.add_sheet((face,))
    if which == "deck":
        rail = beam(model, (.1, 2., 1.5), (3.9, 2., 1.5))
        apply_imprint(model, plan_imprint(model, ("member", rail), ("sheet", 2), policy=ConnectionIntent.CONTACT_ONLY),
                      policy=ConnectionIntent.CONTACT_ONLY)
    else:
        from anygeometry.structural import AttachmentEvidence, AttachmentKind, AttachmentTargetKind, ParameterRange
        rail = beam(model, (2., 2., 2.), (2., 2., 3.))
        half = ParameterRange(.5, .5)
        model.ensure_attachment(rail, AttachmentKind.MEMBER_ENDPOINT_ON_SHEET, AttachmentTargetKind.SHEET, 1, ParameterRange(0., 0.),
                                (half, half), sheet_id=1, connection_intent=ConnectionIntent.CONNECT,
                                evidence=AttachmentEvidence.EXACT, max_residual=0., tolerance_used=1e-8)
    before = to_dict(model)
    with pytest.raises(GeometryError, match="is not one point|attachments on the curved face"):
        plan_intersections(model, [("face", 1), ("face", 2), ("member", 1)], policy=POLICY)
    assert to_dict(model) == before


def test_the_limit_of_pairs_of_the_bounded_route_ends_the_call(today, entered):
    makes = dome, deck, lambda model: deck(model, 3.)
    few = policy(max_candidate_pairs=2)
    assert refused(*makes, policy=few) == today(lambda: refused(*makes, policy=few)) and not entered


def test_the_work_of_the_insertion_is_on_the_account(monkeypatch):
    """Every box of a curve is charged, also those made after the first step."""
    from anygeometry import closed_section_cuts
    from anygeometry.plane_nurbs import CURRENT_WORK
    seen, first = [], closed_section_cuts._clear_of
    monkeypatch.setattr(closed_section_cuts, "_clear_of", lambda *args: (seen.append(CURRENT_WORK.get()), first(*args))[1])
    planned(*WITH_BEAM)
    assert len(seen) >= 4 and seen[0] is not None and all(work is seen[0] for work in seen)
    cells = closed_section_cuts.RingCuts._cell_boundary

    def spend(self, *args):
        CURRENT_WORK.get().boxes = 10 ** 9
        return cells(self, *args)
    monkeypatch.setattr(closed_section_cuts.RingCuts, "_cell_boundary", spend)
    assert "budget exhausted" in refused(*WITH_BEAM)


def test_an_invalid_request_or_policy_keeps_the_answer_of_today(today, entered):
    model = build(*ALONE)
    odd = [*operands(model), model.handle("edge", 1)]
    for signal in (None, lambda: True):
        rows = []
        for run in (lambda function: function(), today):
            with pytest.raises(GeometryError) as error:
                run(lambda: plan_intersections(model, odd, policy=policy(cancellation_check=signal)))
            rows.append(str(error.value))
        assert rows[0] == rows[1]
    for name, value in (("member_face_connections", 0), ("member_connections", 1), ("max_predicates", 10. ** 9),
                        ("cancellation_check", 42)):
        broken = policy()
        broken.__setstate__([value if item.name == name else getattr(broken, item.name) for item in fields(broken)])
        assert refused(*WITH_BEAM, policy=broken) == today(lambda: refused(*WITH_BEAM, policy=broken))
    assert not entered


def test_the_limits_of_a_question_hold(monkeypatch):
    from anygeometry import closed_section_cuts as cuts
    monkeypatch.setattr(cuts, "PAIR_LIMIT", 50)
    low, high = ([cuts._Piece(cuts._segment_box((0., y), (1., y)), 0., 1.) for _ in range(7)] for y in (0., 5.))
    asked = []
    assert cuts._clear(low, high, 1., lambda: asked.append(1)) and len(asked) == 49
    asked.clear()
    assert not cuts._clear(low * 100, high, 1., lambda: asked.append(1)) and len(asked) == 51
    corners = (0, 0), (4, 0), (4, 4), (0, 4)
    square, inside = [cuts._line_item(corners[k], corners[(k + 1) % 4]) for k in range(4)], ((1., 1.), (1., 1.))
    monkeypatch.setattr(cuts, "TURN_LIMIT", 3)
    assert cuts._turns(square, inside, lambda: None) is None
    monkeypatch.setattr(cuts, "TURN_LIMIT", 4)
    assert cuts._turns(square, inside, lambda: None) == 1


def test_a_call_inside_the_callback_has_an_account_of_its_own(entered):
    def act(caller, count):
        if count == 1:
            inner = build(round_dome, lambda model: deck(model, .5), far_beam)
            with pytest.raises(GeometryError):
                plan_intersections(inner, operands(inner), policy=POLICY)
    _caller, plan = asked(WITH_BEAM, act)
    assert type(plan) is RingPlan


def test_a_successful_call_of_today_is_asked_the_same_questions(today):
    """Dome and deck alone: the truth of the answers is asked as often, and the plan and its stored policy are the same."""
    class Answer:
        truths = 0

        def __bool__(self):
            Answer.truths += 1
            return False
    rows, model = [], build(*ALONE)
    for run in (lambda function: function(), today):
        for more in ({}, dict(planning_mode="exact", seam_policy="baseline")):
            Answer.truths = 0
            caller = Caller(lambda _caller, _count: Answer())
            chosen = policy(cancellation_check=caller, **more)
            plan = run(lambda: plan_intersections(model, operands(model), policy=chosen))
            rows.append((caller.count, Answer.truths, plan.policy is chosen, plan.content_checksum, type(plan)))
    assert rows[:2] == rows[2:] and rows[0][0] > 5


def test_a_set_signal_and_a_used_up_limit_end_the_call(today, entered):
    signal = CancellationSignal()
    signal.cancel()
    for changes in (dict(cancellation_check=signal), dict(max_predicates=1)):
        assert refused(*WITH_BEAM, policy=policy(**changes)) == today(lambda: refused(*WITH_BEAM, policy=policy(**changes)))
    assert not entered
    # the two tries have one account: with a limit between main's use and that of both, the second one ends the call
    counts = [asked(WITH_BEAM, lambda caller, count: False)[0].count]
    counts.append(today(lambda: asked(WITH_BEAM, lambda caller, count: False))[0].count)
    limit = counts[1] + (counts[0] - counts[1]) // 2
    assert "budget exhausted" in refused(*WITH_BEAM, policy=policy(max_predicates=limit))
    assert type(planned(*WITH_BEAM, policy=policy(max_predicates=2 * counts[0]))) is RingPlan


class Derived(IntersectionBatchPolicy):
    reads = 0

    def __getattribute__(self, name):
        if name == "max_predicates":
            type(self).reads += 1
        return super().__getattribute__(name)


def test_policies_and_operands_of_the_callers_own_classes(today, entered):
    model = build(*WITH_BEAM)
    counts = []
    for run in (lambda function: function(), today):
        Derived.reads = 0
        with pytest.raises(GeometryError):
            run(lambda: plan_intersections(model, operands(model), policy=Derived(ConnectionIntent.CONNECT)))
        counts.append(Derived.reads)

    class Number(int):
        pass

    class Pair(tuple):
        pass
    for odd in (Pair(("face", 1)), ("face", Number(1))):
        with pytest.raises(GeometryError):
            plan_intersections(model, [odd, ("face", 2), ("member", 1)], policy=POLICY)
    assert counts[0] == counts[1] and not entered
    assert type(plan_intersections(model, [("face", 1), ("face", 2), ("member", 1)], policy=POLICY)) is RingPlan


def test_an_interim_callback_that_raises_ends_the_call(today, entered):
    for act in (lambda _data: (_ for _ in ()).throw(GeometryError("mine")), lambda _data: (_ for _ in ()).throw(ValueError("mine"))):
        rows = []
        for run in (lambda function: function(), today):
            store = IntersectionReuse()
            seen = []

            def interim(data):
                seen.append(len(data))
                act(data)
            store.send_interim(interim, 0.)
            model = build(*WITH_BEAM, lambda model: plate(model, (22, -1, -1), (24, -1, -1), (24, -1, 1), (22, -1, 1)),
                          lambda model: plate(model, (21, -2, .5), (25, -2, .5), (25, 2, .5), (21, 2, .5)))
            with np.errstate():
                with pytest.raises((GeometryError, ValueError)) as error:
                    run(lambda: plan_intersections(model, operands(model), policy=POLICY, reuse=store))
            rows.append((told(error.value), len(seen)))
        assert rows[0] == rows[1] and rows[0][1]
    assert not entered


def test_the_steps_of_the_first_try_are_reused():
    def used(report):
        return sum(getattr(report, kind).reused for kind in ("face_pair", "axis_face", "axis_axis", "arrangement"))
    store, rows = IntersectionReuse(), []
    model = build(*WITH_BEAM, lambda model: plate(model, (22, -1, -1), (24, -1, -1), (24, -1, 1), (22, -1, 1)),
                  lambda model: plate(model, (21, -2, .5), (25, -2, .5), (25, 2, .5), (21, 2, .5)))
    for _ in range(2):
        plan = plan_intersections(model, operands(model), policy=POLICY, reuse=store)
        assert type(plan) is RingPlan
        rows.append((plan.content_checksum, store.report))
    first, second = (report for _, report in rows)
    assert rows[0][0] == rows[1][0]
    assert used(second) > used(first)


# ---------------------------------------------------------------------------------------------- plans and damaged copies

def test_only_the_plan_that_was_given_out_is_applied():
    model = build(*WITH_BEAM)
    plan = plan_intersections(model, operands(model), policy=POLICY)
    before = to_dict(model)
    plain = IntersectionPlan(**{item.name: getattr(plan, item.name) for item in fields(IntersectionPlan)})
    twin = model.clone(preserve_identity=True)
    for value, target in ((replace(plan), model), (plain, model), (plan, twin), (replace(plan, closed_cuts=None), model)):
        with pytest.raises(GeometryError):
            apply_intersections(target, value, policy=POLICY)
    with pytest.raises(GeometryError, match="committed owner path"):
        with model.transaction():
            apply_intersections(model, plan, policy=POLICY)
    with pytest.raises(GeometryError, match="policy"):
        apply_intersections(model, plan, policy=policy(member_connections=False))
    signal = CancellationSignal()
    signal.cancel()
    stopped = plan_intersections(model, operands(model), policy=POLICY)
    with pytest.raises(GeometryError):
        apply_intersections(model, stopped, policy=policy(cancellation_check=signal))
    assert to_dict(model) == before
    model.add_point(9., 9., 9.)
    with pytest.raises(GeometryError, match="stale"):
        apply_intersections(model, plan, policy=POLICY)


def test_what_a_plan_shows_of_its_cuts_decides_nothing():
    """Review 1: apply read geometry that the plan showed, and a copy could enter itself as the plan."""
    model = build(*WITH_BEAM)
    plan = plan_intersections(model, operands(model), policy=POLICY)
    before = to_dict(model)
    shown, = plan.closed_cuts
    assert (shown.plate, shown.shell, len(shown.parameters)) == (2, 1, 13) and not hasattr(shown, "issue")
    with pytest.raises(AttributeError):
        shown.plate = 7
    kept = plan.closed_cuts
    for changed in ((), (shown, shown), (replace(shown, plate=1, shell=2),)):
        object.__setattr__(plan, "closed_cuts", changed)
        with pytest.raises(GeometryError, match="was copied, changed"):
            apply_intersections(model, plan, policy=POLICY)
    object.__setattr__(plan, "closed_cuts", kept)
    object.__setattr__(shown, "plate", 99)
    with pytest.raises(GeometryError, match="was copied, changed"):
        apply_intersections(model, plan, policy=POLICY)
    object.__setattr__(shown, "plate", 2)
    for name, other in (("domain", (0., 1. - 1e-10)), ("surface", paraboloid(2.25)[0])):
        own = getattr(shown.curve, name)
        object.__setattr__(shown.curve, name, other)
        with pytest.raises(GeometryError, match="was copied, changed"):
            apply_intersections(model, plan, policy=POLICY)
        object.__setattr__(shown.curve, name, own)
    assert to_dict(model) == before


def _apply_damaged(monkeypatch, damage):
    """Damages the finished copy just before the last look at it. Nothing may be applied."""
    from anygeometry import closed_section_cuts
    model = build(*WITH_BEAM)
    plan = plan_intersections(model, operands(model), policy=POLICY)
    before, last = to_dict(model), closed_section_cuts._Application.verify

    def verify(self, candidate, check):
        damage(self, candidate)
        return last(self, candidate, check)
    monkeypatch.setattr(closed_section_cuts._Application, "verify", verify)
    with pytest.raises(GeometryError) as error:
        apply_intersections(model, plan, policy=POLICY)
    assert to_dict(model) == before
    return str(error.value)


def split_dome_edge(application, model):
    model.split_edge(min(application.kept), .5)


def replace_dome_edge(application, model):
    edge = min(application.kept)
    face = next(face for face in model.faces_using_edge(edge))
    stored = model.faces[face]
    other = model.add_curve(model.edges[edge].start, model.edges[edge].end, model.edges[edge].curve)
    model._put_entity("face", replace(stored, loop=tuple(replace(use, edge=other) if use.edge == edge else use for use in stored.loop)))


def double_ring_edge(application, model):
    edge = model.edges[min(application.edges.values())]
    model.add_curve(edge.start, edge.end, edge.curve)


def lose_a_piece(application, model):
    model._delete_entity("face", application.made[min(application.made)][1][1])


def turn_a_hole(application, model):
    from anygeometry import OrientedEdge
    face = next(model.faces[child] for _, children in application.made.values() for child in children if model.faces[child].holes)
    hole = tuple(OrientedEdge(use.edge, not use.forward) for use in reversed(face.holes[0]))
    model._put_entity("face", replace(face, holes=(hole,)))


def undeclare(application, model):
    for junction in list(model.junctions):
        model._delete_structural("junction", junction)


@pytest.mark.parametrize("damage, reason", [
    (split_dome_edge, "an edge of the curved face would be divided"), (replace_dome_edge, ""), (double_ring_edge, "common edges"),
    (lose_a_piece, ""), (turn_a_hole, "wrong way round"), (undeclare, "")])
def test_a_damaged_copy_is_not_applied(monkeypatch, damage, reason):
    assert reason in _apply_damaged(monkeypatch, damage)
