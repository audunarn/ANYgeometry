"""What can be found in a model whose plan is refused (``survey_intersections``)."""
import contextvars
from dataclasses import replace
import random
import warnings

import numpy as np
import pytest

import anygeometry as ag
from anygeometry import GeometryModel, IntersectionBatchPolicy, IntersectionReuse, plan_intersections, survey_intersections

POLICY = IntersectionBatchPolicy()
HALF = .5 ** .5


def plate(model, origin, u, v):
    o, u, v = (np.array(item, dtype=float) for item in (origin, u, v))
    return model.add_plate(model.add_points([tuple(map(float, p)) for p in (o, o + u, o + u + v, o + v)]))


def beam(model, *ends):
    return model.add_member([model.add_line(*model.add_points(ends))])


def ring(model, radius, z):
    corner = model.add_points([(radius, 0, z), (0, radius, z), (-radius, 0, z), (0, -radius, z)])
    middle = model.add_points([(radius * HALF * a, radius * HALF * b, z) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    return [model.add_arc(corner[i], middle[i], corner[(i + 1) % 4]) for i in range(4)]


def operands(model):
    return [model.handle("face", i) for i in sorted(model.faces)] + [model.handle("member", i) for i in sorted(model.members)]


def deck_and_wall():
    model = GeometryModel()
    deck = plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0))
    wall = plate(model, (-1, 0, -1), (2, 0, 0), (0, 0, 2))
    return model, deck, wall


def box():
    model, _deck, _wall = deck_and_wall()
    plate(model, (1, -2, 0), (0, 4, 0), (0, 0, 1))           # stands on the deck
    model.extrude(ring(model, .5, -1), (0, 0, 2))
    beam(model, (-2, -2, 0), (2, -2, 0))
    beam(model, (2, 2, -1), (2, 2.5, 1))
    beam(model, (-2, -2.5, 0), (-2, 2.5, 0))
    return model


def named(survey):
    """The operands of the pairs that are refused or approximate."""
    assert survey.undecided == (*survey.refused, *survey.approximate)
    return [item.operands for item in survey.undecided]


def lines(arrangements, face):
    return [path for item in arrangements if item.face_id == face for path in item.paths]


def crossings(arrangements, face):
    """The drawn lines of one face, without its outline and helper cuts, as end points."""
    return sorted(tuple(sorted(tuple(np.round(path.curve.evaluate(t), 9) + 0.) for t in (0., 1.)))
                  for path in lines(arrangements, face) if path.source_edge is None and not path.decomposition)


def test_a_model_with_a_plan_gives_the_lines_of_the_plan():
    model = box()
    plan, survey = (run(model, operands(model), policy=POLICY) for run in (plan_intersections, survey_intersections))
    assert survey.refused == () and survey.loose == ()
    assert survey.arrangements == plan.arrangements and survey.face_contacts == plan.face_contacts
    assert survey.contacts == tuple(contact for contact in plan.contacts if contact.face_id is not None)
    assert len(survey.arrangements) > 5 and survey.contacts and survey.revision == plan.revision


@pytest.mark.parametrize("seed", range(3))
def test_random_models_agree_with_their_plan(seed):
    rng, planned = random.Random(seed), 0
    for _ in range(6):
        model = GeometryModel()
        for _ in range(5):
            plate(model, [rng.uniform(-1, 1) for _ in range(3)], [rng.uniform(.5, 2), rng.uniform(-1, 1), 0],
                  [0, rng.uniform(-1, 1), rng.uniform(.5, 2)])
            beam(model, *[[rng.uniform(-1, 2) for _ in range(3)] for _ in range(2)])
        survey = survey_intersections(model, operands(model), policy=POLICY)
        try:
            plan = plan_intersections(model, operands(model), policy=POLICY)
        except ag.GeometryError:
            assert survey.refused
            continue
        planned += 1
        assert not survey.refused and survey.arrangements == plan.arrangements
    assert planned


def test_overlapping_plates_hide_no_other_crossing():
    model, deck, wall = deck_and_wall()
    expected = crossings(plan_intersections(model, operands(model), policy=POLICY).arrangements, deck)
    lying = plate(model, (2, 2, 0), (.5, 0, 0), (0, .5, 0))
    with pytest.raises(ag.GeometryError, match="overlap"):
        plan_intersections(model, operands(model), policy=POLICY)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    refusal, = survey.refused
    assert refusal.operands == (("face", deck), ("face", lying)) and "overlap" in refusal.reason
    assert expected and crossings(survey.arrangements, deck) == expected and lines(survey.arrangements, wall)


def test_a_surface_without_a_predicate_is_named_alone():
    model, deck, _wall = deck_and_wall()
    expected = crossings(plan_intersections(model, operands(model), policy=POLICY).arrangements, deck)
    turned = model.revolve([model.add_line(*model.add_points([(2, 0, -1), (1.5, 0, 1)]))], (0, 0, 0), (0, 0, 1), 1.)
    with pytest.raises(ag.GeometryError, match="support"):
        plan_intersections(model, operands(model), policy=POLICY)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert {item.operands for item in survey.refused} == {(("face", face),) for face in turned}
    assert crossings(survey.arrangements, deck) == expected


def test_a_beam_that_is_refused_at_one_plate_is_shown_at_the_others(monkeypatch):
    from anygeometry import member_arrangements
    model, deck, wall = deck_and_wall()
    good, bad = beam(model, (-2, -2, -1), (-2, -2, 1)), beam(model, (.5, -.5, -1), (.5, .5, 1.5))
    whole = survey_intersections(model, operands(model), policy=POLICY)
    assert {(c.face_id, c.member_parameters[0][0]) for c in whole.contacts} == {(deck, good), (deck, bad), (wall, bad)}
    edge = next(use.edge_id for use in model.member_edge_uses.values() if use.member_id == bad)
    axis, step = member_arrangements.freeze_edge(model, edge), member_arrangements._face_hits

    def hits(curve, domain, *rest, **more):
        if curve == axis and domain.face_id == wall:
            raise ag.GeometryError("not decided")
        return step(curve, domain, *rest, **more)
    monkeypatch.setattr(member_arrangements, "_face_hits", hits)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert [(item.operands, item.reason) for item in survey.refused] == [((("member", bad), ("face", wall)), "not decided")]
    assert {(c.face_id, c.member_parameters[0][0]) for c in survey.contacts} == {(deck, good), (deck, bad)}


def test_a_refused_arrangement_leaves_its_lines(monkeypatch):
    from anygeometry import material_arrangement
    model, deck, wall = deck_and_wall()
    upright = plate(model, (-1, 2, 0), (2, 0, 0), (0, 0, 1))         # its lower edge lies on the deck
    arrange = material_arrangement.arrange_material

    def refusing(domain, *rest, **more):
        if domain.face_id in (deck, upright):
            raise ag.GeometryError("no cells")
        return arrange(domain, *rest, **more)
    monkeypatch.setattr(material_arrangement, "arrange_material", refusing)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert {item.operands for item in survey.refused} == {(("face", deck),), (("face", upright),)}
    loose = dict(survey.loose)
    assert sorted(path.owners for path in loose[deck]) == [(deck, wall), (deck, upright)]
    assert loose[upright] == ()                                      # its own edge is outline there
    assert [item.face_id for item in survey.arrangements] == [wall]


def warped(model):
    return model.add_face([model.add_line(a, b) for a, b in zip(*(lambda p: (p, p[1:] + p[:1]))(
        model.add_points([(-1, -1, 4.), (1, -1, 5.), (1, 1, 4.), (-1, 1, 5.)])))])


def test_warped_plates_are_refused_only_where_something_meets_them():
    model, deck, _wall = deck_and_wall()
    post = beam(model, (2, 2, -1), (2, 2, 1))
    first = warped(model)
    with pytest.raises(ag.GeometryError, match="Coons"):
        plan_intersections(model, operands(model), policy=POLICY)        # any beam and any warped plate, wherever
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and [contact.face_id for contact in survey.contacts] == [deck]
    second, near = warped(model), beam(model, (0, 0, 3), (0, 0, 6))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert {item.operands for item in survey.refused} == {(("face", first), ("face", second))}
    assert {item.operands for item in survey.approximate} == {(("member", near), ("face", first)), (("member", near), ("face", second))}
    assert {contact.face_id for contact in survey.contacts} == {deck, first, second} and post and near


def test_the_steps_of_the_refused_plan_are_used_and_the_next_plan_uses_those_of_the_survey():
    model, _deck, _wall = deck_and_wall()
    lying = plate(model, (2, 2, 0), (.5, 0, 0), (0, .5, 0))
    plate(model, (0, -2, -1), (0, 1, 0), (0, 0, 2))
    store = IntersectionReuse()
    with pytest.raises(ag.GeometryError):
        plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    done = store.report.face_pair.stored
    survey_intersections(model, operands(model), policy=POLICY, reuse=store)
    report = store.report
    assert done and report.declined is None and report.face_pair.reused == done and report.arrangement.stored == 3
    survey = survey_intersections(model, operands(model), policy=POLICY, reuse=store)
    assert store.report.arrangement.calculated == 0 and store.report.face_pair.calculated == 1
    assert survey == survey_intersections(model, operands(model), policy=POLICY)
    plan_intersections(model, [item for item in operands(model) if item.id != lying], policy=POLICY, reuse=store)
    assert store.report.face_pair.calculated == 0 and store.report.arrangement.calculated == 0


def test_a_survey_can_be_cancelled_and_changes_nothing():
    model = box()
    before = ag.to_dict(model)
    polls = iter(range(10 ** 9))
    stopping = IntersectionBatchPolicy(cancellation_check=lambda: next(polls) > 20)
    with pytest.raises(ag.GeometryError, match="cancelled"):
        survey_intersections(model, operands(model), policy=stopping)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert ag.to_dict(model) == before
    with pytest.raises((ag.GeometryError, TypeError, AttributeError)):
        ag.apply_intersections(model, survey)
    assert ag.to_dict(model) == before


def test_other_routes_are_refused(monkeypatch):
    model, _deck, _wall = deck_and_wall()
    for policy in (IntersectionBatchPolicy(max_predicates=5), IntersectionBatchPolicy(max_candidate_pairs=5),
                   IntersectionBatchPolicy(planning_mode="topology_certified")):
        with pytest.raises(ag.GeometryError, match="survey"):
            survey_intersections(model, operands(model), policy=policy)
    with pytest.raises(ag.GeometryError, match="IntersectionReuse"):
        survey_intersections(model, operands(model), policy=POLICY, reuse=object())


def test_the_steps_of_a_calculation_that_is_stopped_are_sent_on_the_way():
    model = box()
    whole = IntersectionReuse()
    plan = plan_intersections(model, operands(model), policy=POLICY, reuse=whole)
    store, saved = IntersectionReuse(), []

    def save(data):
        saved.append(data)
        if len(store) >= len(whole) // 2:
            raise KeyboardInterrupt
    store.send_interim(save, 0)
    with pytest.raises(KeyboardInterrupt):
        plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    kept = IntersectionReuse.from_bytes(saved[-1])
    assert len(saved) == len(kept) == len(whole) // 2
    again = plan_intersections(model, operands(model), policy=POLICY, reuse=kept)
    counts = [getattr(kept.report, kind) for kind in ("face_pair", "axis_face", "axis_axis", "arrangement")]
    assert sum(count.reused for count in counts) >= len(whole) // 2 and again == plan


def test_interim_steps_are_sent_by_the_clock_and_only_new_ones(monkeypatch):
    from anygeometry import intersection_reuse
    now = [100.]
    monkeypatch.setattr(intersection_reuse.time, "monotonic", lambda: now[0])
    model, sent = box(), []
    store = IntersectionReuse()
    store.send_interim(lambda data: sent.append(data) or now.__setitem__(0, now[0] + 1), 3.)
    plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    assert not sent                                                  # three seconds have not passed
    now[0] += 3
    plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    assert not sent                                                  # no new step
    plate(model, (0, -2.5, -1), (0, 1, 0), (0, 0, 2))
    plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    assert len(sent) == 1 and len(IntersectionReuse.from_bytes(sent[0])) < len(store)
    now[0] += 5
    store.send_interim(None)
    plate(model, (.2, -2.5, -1), (0, 1, 0), (0, 0, 2))
    plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    assert len(sent) == 1
    for wrong in ((5, 1.), (print, -1.), (print, float("nan"))):
        with pytest.raises(ag.GeometryError):
            store.send_interim(*wrong)


@pytest.mark.parametrize("run", [plan_intersections, survey_intersections])
def test_an_interim_callback_keeps_its_context_variables_to_itself(run):
    model, store, count, seen = box(), IntersectionReuse(), contextvars.ContextVar("count", default=0), []
    expected, before = run(model, operands(model), policy=POLICY), np.geterr()

    def callback(_data):
        np.seterr(invalid="ignore", divide="raise")
        count.set(count.get() + 1)
        seen.append(count.get())
    store.send_interim(callback, 0)
    assert run(model, operands(model), policy=POLICY, reuse=store) == expected and store.report.declined is None
    assert seen == list(range(1, len(store) + 1)) and count.get() == 0 and np.geterr() == before


@pytest.mark.parametrize("run", [plan_intersections, survey_intersections])
def test_an_interim_callback_that_changes_a_planning_setting_ends_the_call(monkeypatch, run):
    model, store = box(), IntersectionReuse()
    store.send_interim(lambda data: change_a_switch(monkeypatch), 0)
    with pytest.raises(ag.GeometryError, match="interim callback changed a planning setting"):
        run(model, operands(model), policy=POLICY, reuse=store)
    assert "callback" in store.report.declined and len(store) == 1


# --- callbacks that fail, change settings or edit the model -------------------------------------------------

def change_a_switch(monkeypatch):
    """A process-wide setting that the steps read."""
    from anygeometry import material_arrangement
    monkeypatch.setattr(material_arrangement, "_SEAM_RETRY_ENABLED", not material_arrangement._SEAM_RETRY_ENABLED)


@pytest.mark.parametrize("run", [plan_intersections, survey_intersections])
def test_an_interim_callback_that_fails_ends_the_call_and_reuse(monkeypatch, run):
    model, store = box(), IntersectionReuse()

    def callback(_data):
        change_a_switch(monkeypatch)
        raise ValueError("from the callback")
    store.send_interim(callback, 0)
    with pytest.raises(ValueError, match="from the callback"):
        run(model, operands(model), policy=POLICY, reuse=store)
    assert "callback" in store.report.declined and len(store) == 1          # nothing was stored after it


@pytest.mark.parametrize("reuse", [False, True])
def test_a_failing_cancellation_callback_is_no_refusal_of_a_pair(reuse):
    model, calls = box(), []

    def callback():
        calls.append(1)
        if len(calls) == 25:
            raise ValueError("from the callback")
    with pytest.raises(ValueError, match="from the callback"):
        survey_intersections(model, operands(model), policy=IntersectionBatchPolicy(cancellation_check=callback),
                             reuse=IntersectionReuse() if reuse else None)
    assert len(calls) == 25


def test_a_model_edited_by_a_callback_inside_a_transaction_has_no_survey():
    model, _deck, wall = deck_and_wall()
    corner = next(i for i in model.vertices if tuple(model.vertex_position(i)) == (1., 0., 1.))
    store = IntersectionReuse()

    def edit(_data):
        store.send_interim(None)
        model.move_point(corner, 2., 0., 1.)
    store.send_interim(edit, 0)
    with pytest.raises(ag.GeometryError, match="geometry changed"), model.transaction():
        survey_intersections(model, operands(model), policy=POLICY, reuse=store)


def test_surfaces_of_another_route_hide_nothing_else():
    from test_bounded_nurbs import fixture
    model, bowl, level = fixture()
    wall = plate(model, (-1.5, 1.5, 0), (3, 0, 0), (0, 0, 1))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert all(("face", bowl) in item.operands for item in survey.refused)
    assert crossings(survey.arrangements, wall) and [path.owners for path in dict(survey.loose)[bowl]] == [(bowl, level)]


def test_beams_on_one_line_share_their_contact_where_another_face_refuses_them():
    from test_bounded_nurbs import fixture
    model, bowl, level = fixture()
    line = model.add_line(*model.add_points(((0, 0, -1), (0, 0, 3))))
    members = [model.add_member([line]) for _ in range(2)]
    chosen = [model.handle("face", level)] + [model.handle("member", i) for i in members]
    plan = plan_intersections(model, chosen, policy=POLICY)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    at_plate = [contact for contact in survey.contacts if contact.face_id == level]
    assert at_plate == [contact for contact in plan.contacts if contact.face_id is not None] and len(at_plate) == 1
    assert {(("member", i), ("face", bowl)) for i in members} <= {item.operands for item in survey.refused}


def test_the_candidates_are_padded_as_in_the_plan():
    class Between(ag.TolerancePolicy):
        def effective_length(self, extent):
            return 1e-5 if 2 < extent < 4 else 1e-9
    model = GeometryModel(tolerance=Between())
    plate(model, (0, 0, 0), (1, 0, 0), (0, 1, 0))
    plate(model, (1 + 1e-6, 0, -1), (0, 1, 0), (0, 0, 2))
    plate(model, (50, 50, 50), (5, 0, 0), (0, 5, 0))
    plan, survey = (run(model, operands(model), policy=POLICY) for run in (plan_intersections, survey_intersections))
    assert survey.arrangements == plan.arrangements


def test_an_interim_callback_may_replace_itself_and_return_anything():
    model, calls = box(), []
    store = IntersectionReuse()

    def first(_data):
        calls.append("first")
        store.send_interim(lambda _data: calls.append("second"), 3600.)
        return np.array([0, 1])
    store.send_interim(first, 0)
    plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    assert calls == ["first"]


def test_no_interim_steps_without_a_stored_step():
    model, calls = box(), []
    store = IntersectionReuse(max_bytes=0)
    store.send_interim(calls.append, 0)
    plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    assert calls == []


def sagging(model, up=0.):
    """A patch with a straight outline at z = 1 and its middle at z = -1, or ``up`` higher."""
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
    knots, at = (0., 0., 0., 1., 1., 1.), (-1., 0., 1.)
    surface = NurbsSurface(2, 2, knots, knots, tuple(tuple((x, y, up + (-7. if x == y == 0. else 1.)) for y in at) for x in at))
    chart = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    corners = model.add_points([surface.evaluate(*place) for place in chart])
    return model.add_face([model.add_curve(corners[i - 1], corners[i], CurveOnSurface(
        surface, NurbsCurve(1, (0., 0., 1., 1.), (chart[i - 1], chart[i])))) for i in (1, 2, 3, 0)], surface=surface)


@pytest.mark.parametrize("other", ["plate", "patch", "pipe"])
def test_a_patch_that_bulges_past_its_outline_is_named(other):
    model = GeometryModel()
    patch = sagging(model)
    if other == "patch":
        second = sagging(model, -.6)
    elif other == "plate":
        second = plate(model, (-.9, -.125, 0), (1.8, 0, 0), (0, .25, 0))
    else:
        second = model.extrude(ring(model, .3, -.5), (0, 0, .7))[0]
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert (("face", patch), ("face", second)) in named(survey)


def test_a_refused_axis_hides_no_contact_of_another_one_of_the_same_beam():
    from anygeometry.nurbs import NurbsCurve
    model = GeometryModel()
    pipe = model.extrude(ring(model, .5, -1), (0, 0, 2))
    start, end, last = model.add_points(((.8, .3, 0), (.2, .3, 0), (.9, .3, .4)))
    shared = model.add_line(start, end)
    bent = model.add_curve(end, last, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((.2, .3, 0), (.5, .3, .4), (.9, .3, .4))))
    one, both = model.add_member([shared]), model.add_member([shared, bent])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    found, = survey.contacts
    assert found.position == pytest.approx((.4, .3, 0)) and {member for member, _ in found.member_parameters} == {one, both}
    assert survey.refused and {item.operands[0] for item in survey.refused} == {("member", both)}
    assert {item.operands[1][1] for item in survey.refused} <= set(pipe)


def test_operands_are_read_before_the_settings_of_the_call():
    model, before = box(), np.geterr()
    store = IntersectionReuse()

    def handles():
        np.seterr(divide="raise")
        yield from operands(model)
    try:
        survey_intersections(model, handles(), policy=POLICY, reuse=store)
    finally:
        np.seterr(**before)
    assert len(store)
    plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    assert store.report.face_pair.reused == 0                         # those steps belong to the other setting


@pytest.mark.parametrize("when", ["before", "after"])
def test_an_interim_callback_can_be_taken_away_by_another_thread(monkeypatch, when):
    from anygeometry import intersection_reuse
    model, store, sent = box(), IntersectionReuse(), []
    send, poll = intersection_reuse._Session._send_interim, intersection_reuse._Session.poll

    def raced_send(session, *given):
        if when == "before":
            store.send_interim(None)
        return send(session, *given)

    def raced_poll(session, callback):
        try:
            return poll(session, callback)
        finally:
            store.send_interim(None)
    monkeypatch.setattr(intersection_reuse._Session, "_send_interim", raced_send)
    if when == "after":
        monkeypatch.setattr(intersection_reuse._Session, "poll", raced_poll)
    store.send_interim(sent.append, 0)
    plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    assert len(sent) == 1 and store._interim is None


@pytest.mark.parametrize("opened", range(1, 8))
def test_a_callback_that_edits_and_rolls_back_hides_nothing(opened):
    model, _deck, _wall = deck_and_wall()
    beam(model, (.5, -.5, -1), (.5, .5, 1.5))
    whole = survey_intersections(model, operands(model), policy=POLICY)
    corners, open_transaction, polls = [i for i in model.vertices if model.vertex_position(i)[1] == 0.], [], []

    def callback():
        polls.append(1)
        if len(polls) == opened:
            open_transaction.append(model.transaction())
            open_transaction[0].__enter__()
            for corner in corners:
                x, _, z = model.vertex_position(corner)
                model.move_point(corner, x, 4., z)
        elif len(polls) == opened + 1:
            error = RuntimeError("roll back")
            open_transaction[0].__exit__(RuntimeError, error, None)
        return False
    survey = survey_intersections(model, operands(model), policy=IntersectionBatchPolicy(cancellation_check=callback))
    assert len(polls) > opened and (survey.arrangements, survey.contacts, survey.refused) == (
        whole.arrangements, whole.contacts, whole.refused)


def test_operands_are_read_before_the_seam_policy(monkeypatch):
    from test_intersection_reuse import _heave_plate
    monkeypatch.setenv("ANYGEOMETRY_SEAM_POLICY", "baseline")
    model = _heave_plate()

    def handles():
        monkeypatch.setenv("ANYGEOMETRY_SEAM_POLICY", "ring_split")
        yield from operands(model)
    survey = survey_intersections(model, handles(), policy=POLICY)
    assert survey.arrangements == plan_intersections(model, operands(model), policy=POLICY).arrangements


@pytest.mark.parametrize("run", [plan_intersections, survey_intersections])
def test_the_error_of_an_interim_callback_reaches_the_caller_as_it_is(run):
    model, store, error = box(), IntersectionReuse(), ag.GeometryError("not a refusal")

    def callback(_data):
        raise error
    store.send_interim(callback, 0)
    with pytest.raises(ag.GeometryError) as caught:
        run(model, operands(model), policy=POLICY, reuse=store)
    assert caught.value is error


def test_the_survey_and_the_plan_know_each_others_steps():
    model, kinds = box(), ("face_pair", "axis_face", "arrangement")
    for first, second in ((plan_intersections, survey_intersections), (survey_intersections, plan_intersections)):
        store = IntersectionReuse()
        first(model, operands(model), policy=POLICY, reuse=store)
        second(model, operands(model), policy=POLICY, reuse=store)
        counts = [getattr(store.report, kind) for kind in kinds]
        assert all(count.reused and not count.calculated for count in counts)


def test_a_cancellation_answer_without_a_truth_value_is_the_callers_error():
    class Undecided:
        def __bool__(self):
            raise ValueError("neither")
    model, answers = box(), [False] * 24 + [Undecided()]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)               # the store is not used then
        with pytest.raises(ValueError, match="neither"):
            survey_intersections(model, operands(model),
                                 policy=IntersectionBatchPolicy(cancellation_check=lambda: answers.pop(0)))
    assert not answers


def test_an_operand_deleted_while_the_operands_are_read_is_refused():
    model, deck, wall = deck_and_wall()

    def handles():
        yield model.handle("face", wall)
        model.remove_face(wall)
        yield model.handle("face", deck)
    with pytest.raises(ag.GeometryError):
        survey_intersections(model, handles(), policy=POLICY)


def test_a_beam_just_beside_a_patch_is_refused_as_in_the_plan():
    model = GeometryModel()
    patch = sagging(model)
    near, far = beam(model, (1 + 5e-9, 0, 0), (1 + 5e-9, 0, 2)), beam(model, (3, 0, 0), (3, 0, 2))
    policy = IntersectionBatchPolicy(face_connections=False)
    with pytest.raises(ag.GeometryError, match="not certified"):
        plan_intersections(model, operands(model), policy=policy)
    survey = survey_intersections(model, operands(model), policy=policy)
    assert [item.operands for item in survey.refused] == [(("member", near), ("face", patch))] and far


def test_an_interim_interval_may_be_any_finite_number():
    from decimal import Decimal
    from fractions import Fraction
    model, store, sent = box(), IntersectionReuse(), []
    for seconds in (Decimal("0"), Fraction(0), 0):
        store.send_interim(sent.append, seconds)
    plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    assert len(sent) == len(store)


# --- warped plates and NURBS faces with flat plates and beams (survey_crossings) ----------------------------

def four_points(model, points):
    corners = model.add_points([tuple(map(float, point)) for point in points])
    return model.add_face([model.add_line(corners[i], corners[(i + 1) % 4]) for i in range(4)])


def bilinear(ring, u, v):
    u, v = np.asarray(u)[..., None], np.asarray(v)[..., None]
    return (1 - u) * (1 - v) * ring[0] + u * (1 - v) * ring[1] + u * v * ring[2] + (1 - u) * v * ring[3]


def off_warped(ring, points):
    """The distances of points from a warped plate: Newton steps from the nearest point of a grid."""
    u, v = (part.ravel() for part in np.meshgrid(*[np.linspace(0, 1, 21)] * 2, indexing="ij"))
    nearest = np.argmin(np.sum((points[:, None] - bilinear(ring, u, v)[None]) ** 2, axis=2), axis=1)
    u, v = u[nearest], v[nearest]
    for _ in range(40):
        rest = points - bilinear(ring, u, v)
        du = bilinear(ring, 1. + 0 * u, v) - bilinear(ring, 0 * u, v)
        dv = bilinear(ring, u, 1. + 0 * v) - bilinear(ring, u, 0 * v)
        a, b, c, p, q = (np.sum(x * y, axis=1) for x, y in ((du, du), (du, dv), (dv, dv), (du, rest), (dv, rest)))
        u, v = np.clip(u + (c * p - b * q) / (a * c - b * b), -.1, 1.1), np.clip(v + (a * q - b * p) / (a * c - b * b), -.1, 1.1)
    return np.linalg.norm(points - bilinear(ring, np.clip(u, 0, 1), np.clip(v, 0, 1)), axis=1)


def loose_curves(survey, *faces):
    return [path.curve for _, paths in survey.loose for path in paths if set(path.owners) == set(faces)]


def random_ring(rng, warp):
    ring = np.array([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], float) + rng.uniform(-.3, .3, (4, 3)) * (1, 1, 0)
    ring[:, 2] = warp * rng.uniform(.2, 1, 4) * (1, -1, 1, -1)
    return ring @ np.linalg.qr(rng.normal(size=(3, 3)))[0] + rng.uniform(-5, 5, 3)


@pytest.mark.parametrize("holed", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_a_warped_plate_crosses_a_flat_one_where_dense_sampling_says(seed, holed):
    from dataclasses import replace
    rng, drawn = np.random.default_rng(seed), 0
    hole = np.array([(.3, .3), (.6, .3), (.7, .7), (.3, .6)])
    for number in range(25):
        warp = 1e-7 if number % 5 == 0 else 10. ** rng.uniform(-6, .3)
        ring = random_ring(rng, warp)
        a, b = rng.normal(size=(2, 3))
        if number % 3 == 0:                          # near the plane of the warped plate: hyperbolas
            normal = np.cross(ring[2] - ring[0], ring[3] - ring[1])
            normal = normal / np.linalg.norm(normal) + .3 * warp * rng.normal(size=3)
            a = a - a @ normal / (normal @ normal) * normal
            b = np.cross(normal, a)
        origin = bilinear(ring, *rng.uniform(size=2)) - rng.uniform() * a - rng.uniform() * b
        model = GeometryModel()
        first, second = four_points(model, ring), plate(model, origin, a, b)
        if holed:
            corners = model.add_points([tuple(map(float, origin + x * a + y * b)) for x, y in hole])
            model._put_entity("face", replace(model.faces[second], holes=(tuple(
                ag.OrientedEdge(edge, True) for edge in model.add_polyline(corners, close=True)),)))

        def inside(points, slack):
            x, y = np.linalg.lstsq(np.stack((a, b), axis=1), (points - origin).T, rcond=None)[0]
            edges = [((q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])) for p, q in zip(hole, np.roll(hole, -1, axis=0))]
            return (np.minimum(x, y) > -slack) & (np.maximum(x, y) < 1 + slack) & (not holed or np.min(edges, axis=0) < slack)
        survey = survey_intersections(model, operands(model), policy=POLICY)
        assert not survey.arrangements and all(len(item.operands) == 2 for item in survey.refused)
        curves, normal = loose_curves(survey, first, second), np.cross(a, b) / np.linalg.norm(np.cross(a, b))
        points = np.concatenate([np.empty((0, 3)), *(curve.evaluate(np.linspace(0., 1., 101)) for curve in curves)])
        if curves:                                   # nothing extra: on both plates, whether refused or not
            assert np.max(np.abs((points - origin) @ normal)) < 1e-13 and np.max(off_warped(ring, points)) < 1e-13
            assert np.all(inside(points, 1e-7))
        assert named(survey) or not curves
        if survey.refused:                           # both are flat within 1e-6 of their size
            assert warp < 2e-5 and not curves and survey.refused[0].reason == "they almost lie in one plane"
            continue
        drawn += bool(curves)
        grid = np.linspace(0, 1, 201)                # where the plane cuts the lines of a grid
        world = bilinear(ring, *np.meshgrid(grid, grid, indexing="ij"))
        for low, high in ((world[:-1], world[1:]), (world[:, :-1], world[:, 1:])):
            p, q = (low - origin) @ normal, (high - origin) @ normal
            cut = (p > 0) != (q > 0)
            places = low[cut] + (p[cut] / (p[cut] - q[cut]))[:, None] * (high - low)[cut]
            for place in places[inside(places, -1e-6)]:
                assert len(points) and np.min(np.linalg.norm(points - place, axis=1)) < .03
    assert drawn >= 10


def test_a_plate_through_the_saddle_of_a_warped_one_gives_two_lines_and_beside_it_two_branches():
    for up, kind in ((0., "LinePath"), (1e-6, "NurbsCurve"), (-.01, "NurbsCurve")):
        model = GeometryModel()
        deck, first = plate(model, (-3, -3, 4.5 + up), (6, 0, 0), (0, 6, 0)), warped(model)
        survey = survey_intersections(model, operands(model), policy=POLICY)
        curves = loose_curves(survey, deck, first)
        assert survey.refused == () and {type(curve).__name__ for curve in curves} == {kind}
        points = np.concatenate([curve.evaluate(np.linspace(0., 1., 65)) for curve in curves])
        assert np.max(np.abs(points[:, 0] * points[:, 1] + 2 * up)) < 1e-12       # z = 4.5 - x y / 2 on this plate
        ends = {tuple(np.round(curve.evaluate(t), 9)[:2] + 0.) for curve in curves for t in (0., 1.)}
        assert {(x, y) for x, y in ends if max(abs(x), abs(y)) == 1} == {
            tuple(np.round(end, 9) + 0.) for end in ((-2 * up, 1), (2 * up, -1), (1, -2 * up), (-1, 2 * up))}


@pytest.mark.parametrize("shift", [0., 1e-15, 5e-10, -5e-10, 9e-10, -9e-10, 1e-7])
def test_a_warped_plate_that_only_touches_is_named(shift):
    ring = [(-1, 0, -1), (1, 0, -1), (1, .5, 1), (-1, 0, 1)]                      # it cuts z = 0 in y = (1 + x) / 8
    for name, build in {
            "corner of the plate": lambda m: (four_points(m, ring), plate(m, (0, .125 + shift, 0), (-1, 2, 0), (1, 2, 0))),
            "edge of the plate": lambda m: (four_points(m, ring), plate(m, (-1, shift, 0), (2, .25, 0), (-.25, 2, 0))),
            "corner of the warped one": lambda m: (four_points(m, [(-1, -1, shift), (1, -1, .3), (1, 1, -.25), (-1, 1, .4)]),
                                                   plate(m, (-3, -3, 0), (6, 0, 0), (0, 6, 0))),
            "one plane": lambda m: (four_points(m, [(-1, -1, 1e-7), (1, -1, -1e-7), (1, 1, 1e-7), (-1, 1, -1e-7)]),
                                    plate(m, (-3, -3, shift), (6, 0, 0), (0, 6, 0)))}.items():
        model = GeometryModel()
        pair = build(model)
        survey = survey_intersections(model, operands(model), policy=POLICY)
        assert named(survey) == [tuple(("face", face) for face in pair)] and bool(survey.refused) == (name == "one plane"), name


def test_a_round_plate_and_a_round_hole_end_the_line_of_a_warped_plate():
    from dataclasses import replace
    ring_points = [(-1, 0, -1), (1, 0, -1), (1, .5, 1), (-1, 0, 1)]
    along = lambda radius: np.sort(np.roots((65, 2, 1 - 64 * radius ** 2)))      # x where y = (1 + x) / 8 meets a circle
    model = GeometryModel()
    disc = model.add_face(ring(model, .8, 0.), surface=ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    first = four_points(model, ring_points)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    curve, = loose_curves(survey, disc, first)
    assert survey.refused == () and sorted(curve.evaluate(t)[0] for t in (0., 1.)) == pytest.approx(along(.8), abs=1e-12)
    model = GeometryModel()
    deck, first = plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0)), four_points(model, ring_points)
    model._put_entity("face", replace(model.faces[deck], holes=(tuple(ag.OrientedEdge(e, True) for e in ring(model, .4, 0.)),)))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    ends = sorted(curve.evaluate(t)[0] for curve in loose_curves(survey, deck, first) for t in (0., 1.))
    assert survey.refused == () and ends == pytest.approx([-1, *along(.4), 1], abs=1e-12)


def test_the_plan_of_the_other_plates_is_not_changed_by_a_warped_plate():
    model, deck, wall = deck_and_wall()
    alone = plan_intersections(model, operands(model), policy=POLICY)
    first = four_points(model, [(1.5, -1, -1), (2.5, -1, -1), (2.5, 1, 1), (1.5, 1, .5)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.arrangements == alone.arrangements and survey.refused == () and wall
    assert [face for face, _ in survey.loose] == [first] and loose_curves(survey, deck, first)
    with pytest.raises(ag.GeometryError, match="Coons"):
        plan_intersections(model, operands(model), policy=POLICY)


def test_plates_and_beams_that_are_joined_to_a_warped_plate_are_no_refusal():
    model = GeometryModel()
    a, b, c, d, e, f = model.add_points([(0, 0, 0), (1, 0, 0), (1, 1, .2), (0, 1, -.2), (1, -1, 0), (0, -1, 0)])
    shared = model.add_line(a, b)
    first = model.add_face([shared, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)])
    second = model.add_face([shared, model.add_line(b, e), model.add_line(e, f), model.add_line(f, a)])  # its plane cuts the first
    g, h = model.add_points([(3, 1, .2), (3, 2, .2)])
    model.add_plate([c, g, h])                                                                   # only the corner c
    model.add_member([shared])
    after = model.add_member([model.add_line(b, model.add_point(2, 0, 0))])                      # goes on from an edge
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and survey.loose == ()
    assert {contact.position for contact in survey.contacts if contact.face_id == first} == {(1., 0., 0.)}
    assert {(("face", first), ("face", second)), (("member", after), ("face", first))} >= set(named(survey))


@pytest.mark.parametrize("seed", range(3))
def test_a_beam_meets_a_warped_plate_where_dense_sampling_says(seed):
    rng, found = np.random.default_rng(seed), set()
    grid = np.linspace(0, 1, 101)
    for number in range(60):
        warp = 1e-7 if number % 5 == 0 else 10. ** rng.uniform(-6, .5)
        ring = random_ring(rng, warp)
        if number % 2:                               # nearly along the plate: up to two contacts
            start, end = (bilinear(ring, *rng.uniform(-.2, 1.2, 2)) + .05 * warp * rng.normal(size=3) for _ in range(2))
        else:
            middle, along = bilinear(ring, *rng.uniform(-.1, 1.1, 2)), rng.normal(size=3)
            start, end = middle - rng.uniform(-.1, 1) * along, middle + rng.uniform(-.1, 1) * along
        model = GeometryModel()
        face, member = four_points(model, ring), beam(model, *(tuple(map(float, point)) for point in (start, end)))
        survey = survey_intersections(model, operands(model), policy=POLICY)
        assert survey.arrangements == survey.loose == ()
        assert named(survey) in ([], [(("member", member), ("face", face))])
        world, along, places = bilinear(ring, *np.meshgrid(grid, grid, indexing="ij")), end - start, []
        for q, r in ((world[1:, :-1], world[1:, 1:]), (world[1:, 1:], world[:-1, 1:])):          # two triangles a cell
            one, two, away = q - world[:-1, :-1], r - world[:-1, :-1], start - world[:-1, :-1]
            scale = np.sum(one * np.cross(along, two), axis=2)
            u, v = np.sum(away * np.cross(along, two), axis=2) / scale, np.cross(away, one) @ along / scale
            t = np.sum(two * np.cross(away, one), axis=2) / scale
            places += t[(u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t >= 0) & (t <= 1)].tolist()
        places = [t for i, t in enumerate(sorted(places)) if i == 0 or t - sorted(places)[i - 1] > 1e-4]
        hits = sorted(contact.member_parameters[0][1] for contact in survey.contacts)
        if survey.refused:                       # one beam that is 1e-9 beside the plate over a long way, and does not go through it
            assert (seed, number) == (1, 5) and not places and not hits, (seed, number)
            continue
        # near a grazing point the triangles can miss two contacts; those shown are checked below
        assert named(survey) or not places
        assert all(np.min(np.abs(np.subtract(hits, place))) < .03 / np.linalg.norm(along) for place in places)
        if hits:
            points = np.array([contact.position for contact in survey.contacts])
            assert np.max(off_warped(ring, points)) < (1e-13 if len(hits) == len(places) else 2e-9)
            assert np.max(np.linalg.norm(np.cross(points - start, along), axis=1)) < 1e-13 * np.linalg.norm(along) * 10
        found |= {len(hits)}
    assert found >= {0, 1, 2}


def test_a_beam_that_grazes_a_warped_plate_is_named_and_one_that_ends_on_it_is_a_contact():
    ring_points = [(-1, -1, -1), (1, -1, 1), (1, 1, -1), (-1, 1, 1)]                               # z = -x y
    for up, along, contacts, refused in (
            (0., (1, 1, 0), 1, 0), (5e-10, (1, 1, 0), 1, 0), (-1e-12, (1, 1, 0), 1, 0),              # z = 0 touches at the centre
            (1e-6, (1, 1, 0), 0, 0), (-1e-2, (1, 1, 0), 2, 0), (0., (1, 0, 0), 0, 1)):               # the last is a line of it
        model = GeometryModel()
        first, axis = four_points(model, ring_points), .9 * np.array(along, dtype=float)
        member = beam(model, *(tuple(map(float, sign * axis + (0, 0, up))) for sign in (-1, 1)))
        survey = survey_intersections(model, operands(model), policy=POLICY)
        assert [len(survey.contacts), len(survey.refused)] == [contacts, refused], (up, along)
        assert named(survey) == [(("member", member), ("face", first))]
        assert contacts != 1 or np.linalg.norm(survey.contacts[0].position) < 1e-4
    for gap, contacts in ((0., 1), (9e-10, 1), (1e-7, 0)):
        model = GeometryModel()
        four_points(model, ring_points)
        beam(model, (.5, .5, -.25 + gap), (.5, .5, 2.))
        survey = survey_intersections(model, operands(model), policy=POLICY)
        assert survey.refused == () and len(survey.contacts) == contacts and len(survey.approximate) == 1


def test_a_patch_and_a_plate_in_a_model_with_beams_and_a_pipe_show_their_line():
    model = GeometryModel()
    patch, deck = sagging(model), plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0))
    model.extrude(ring(model, .2, 5), (0, 0, 1))
    post = beam(model, (2, 2, -1), (2, 2, 1))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and [contact.face_id for contact in survey.contacts] == [deck] and post
    assert not any(patch in path.owners for item in survey.arrangements for path in item.paths)
    (face, (path,)), = survey.loose
    points = path.curve.evaluate(np.linspace(0., 1., 201))
    x, y = points[:, 0], points[:, 1]
    assert face == patch and set(path.owners) == {patch, deck} and np.max(np.abs(points[:, 2])) < 1e-9
    assert np.max(np.abs((1 - x * x) * (1 - y * y) - .5)) < 1e-9                   # z = 1 - 2 (1 - x^2) (1 - y^2)
    assert np.all(np.diff(np.unwrap(np.arctan2(y, x))) != 0) and abs(np.ptp(np.unwrap(np.arctan2(y, x))) - 2 * np.pi) < 1e-9


@pytest.mark.parametrize("level, named", [(1., True), (1 + 1e-10, True), (1 - 1e-10, True), (-1., True), (-1 - 1e-10, True),
                                          (1 + 1e-6, True), (1 + 1e-4, False), (-1 - 1e-4, True), (-7 - 1e-4, False)])
def test_a_plate_that_touches_or_almost_touches_a_patch_is_named(level, named):
    model = GeometryModel()
    patch, deck = sagging(model), plate(model, (-3, -3, level), (6, 0, 0), (0, 6, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert [item.operands for item in (*survey.refused, *survey.approximate)] == [(("face", patch), ("face", deck))] * named
    assert survey.loose == ()                        # the lowest control point is at z = -7


def test_a_small_plate_inside_a_bowl_has_no_line_but_is_named():
    model = GeometryModel()
    patch, small = sagging(model), plate(model, (-.1, -.1, 0), (.2, 0, 0), (0, .2, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and survey.loose == () and named(survey) == [(("face", patch), ("face", small))]


def test_a_face_that_is_a_part_of_its_patch_shows_its_line():
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve
    model = GeometryModel()
    whole = sagging(model)
    surface, chart = model.faces[whole].surface, [(.1, .1), (.9, .1), (.9, .9), (.1, .9)]
    model.remove_face(whole)
    corners = model.add_points([surface.evaluate(*place) for place in chart])
    part = model.add_face([model.add_curve(corners[i - 1], corners[i], CurveOnSurface(
        surface, NurbsCurve(1, (0., 0., 1., 1.), (chart[i - 1], chart[i])))) for i in (1, 2, 3, 0)], surface=surface)
    deck = plate(model, (-3, -3, -.5), (6, 0, 0), (0, 6, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and named(survey) == [(("face", part), ("face", deck))]
    assert len(loose_curves(survey, part, deck)) == 1


def test_a_patch_is_calculated_after_a_poll_and_for_the_model_of_the_call(monkeypatch):
    from anygeometry import survey_crossings
    model, calculate, polls = GeometryModel(), survey_crossings.nurbs_face_lines, []
    deck = plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0))
    corners = [model.edges[use.edge].start for use in model.faces[deck].loop]
    sagging(model)

    def edited(domains, *rest):
        polls.append("lines")
        for corner in corners:                       # an edit now is not seen here, and ends the survey
            x, y, _ = model.vertex_position(corner)
            model.move_point(corner, x, y, 5.)
        curves, failure = calculate(domains, *rest)
        assert failure is None and curves and all(np.max(np.abs(curve.evaluate(np.linspace(0, 1, 9))[:, 2])) < 1e-12 for curve in curves)
        return curves, failure
    monkeypatch.setattr(survey_crossings, "nurbs_face_lines", edited)
    with pytest.raises(ag.GeometryError, match="geometry changed"):
        survey_intersections(model, operands(model), policy=IntersectionBatchPolicy(cancellation_check=lambda: polls.append("poll")))
    before = polls.index("lines")
    assert polls.count("lines") == 1 and before > 1
    for corner in corners:
        model.move_point(corner, *model.vertex_position(corner)[:2], 0.)
    polls.clear()
    with pytest.raises(ag.GeometryError, match="cancelled"):
        survey_intersections(model, operands(model), policy=IntersectionBatchPolicy(
            cancellation_check=lambda: polls.append("poll") or len(polls) == before))
    assert "lines" not in polls


@pytest.mark.parametrize("stage", ["crossings", "arrangements"])
def test_listing_the_steps_of_a_plan_calculates_no_crossing_of_the_survey_alone(monkeypatch, stage):
    from anygeometry import share_intersection_steps, survey_crossings
    model, asked, store = GeometryModel(), [], IntersectionReuse()
    sagging(model)
    warped(model)
    four_points(model, [(0, 0, 0), (1, 0, 1), (1, 1, .5), (0, 1, 1)])             # it stands on the next one
    plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0))
    plate(model, (-3, -3, 4.4), (6, 0, 0), (0, 6, 0))
    plate(model, (2, -3, -1), (0, 6, 0), (0, 0, 2))
    beam(model, (.5, .5, 3), (.5, .5, 6))
    names = ("nurbs_face_lines", "warped_plate_lines", "warped_plate_hits", "certainly_apart", "only_joined")
    for name in names:
        monkeypatch.setattr(survey_crossings, name, lambda *_, name=name, function=getattr(survey_crossings, name):
                            asked.append(name) or function(*_))
    keys = []
    for step in ("crossings", stage):
        share_intersection_steps(model, operands(model), policy=POLICY, reuse=store, stage=step,
                                 share=lambda costs: keys.append(len(costs)) or tuple(costs))
    assert keys[0] and not asked
    survey_intersections(model, operands(model), policy=POLICY)
    assert set(asked) == set(names)


@pytest.mark.parametrize("size, radius", [(1e5, 1e-4), (1e4, 1e-4), (1e3, 1e-3), (1e4, 1e-1), (1., 1e-3)])
@pytest.mark.parametrize("hole", [False, True])
def test_a_small_circle_ends_a_long_line_or_the_pair_is_named(size, radius, hole):
    from dataclasses import replace
    model, height = GeometryModel(), .6 * radius                                  # the line y = height, x = +- .8 radius
    first = four_points(model, [(-size, -size + height, -size), (size, -size / 2 + height, -size),
                                (size, size / 2 + height, size), (-size, size + height, size)])
    if hole:
        other = plate(model, (-2 * size, -2 * size, 0), (4 * size, 0, 0), (0, 4 * size, 0))
        model._put_entity("face", replace(model.faces[other], holes=(tuple(ag.OrientedEdge(e, True) for e in ring(model, radius, 0.)),)))
    else:
        other = model.add_face(ring(model, radius, 0.), surface=ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and named(survey) == [(("face", first), ("face", other))]
    ends = sorted(curve.evaluate(t)[0] for curve in loose_curves(survey, first, other) for t in (0., 1.))
    want = [-size, -.8 * radius, .8 * radius, size] if hole else [-.8 * radius, .8 * radius]
    assert ends == pytest.approx(want, abs=1e-9 * max(1., size / 1e3))


@pytest.mark.parametrize("weight", [1e308, 1e-300, 5e-324])
def test_the_common_size_of_the_weights_of_a_patch_changes_nothing(weight):
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve
    from dataclasses import replace
    source = GeometryModel()
    surface = replace(source.faces[sagging(source)].surface, weights=((weight,) * 3,) * 3)
    model, chart = GeometryModel(), [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    corners = model.add_points([surface.evaluate(*place) for place in chart])
    patch = model.add_face([model.add_curve(corners[i - 1], corners[i], CurveOnSurface(
        surface, NurbsCurve(1, (0., 0., 1., 1.), (chart[i - 1], chart[i])))) for i in (1, 2, 3, 0)], surface=surface)
    deck = plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and len(loose_curves(survey, patch, deck)) == 1


@pytest.mark.parametrize("wrong", [np.nan, np.inf, -np.inf, 1e308])
def test_numbers_that_are_not_finite_never_mean_apart(wrong):
    from anygeometry.survey_crossings import certainly_apart, pair_margin, boxes_apart
    plane, box = ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)), (np.zeros(3), np.array((1., 1., 0.)))
    points = np.array([(0., 0., 5.), (1., 0., 5.), (1., 1., 6.), (0., 1., 5.)])
    around = lambda points: (points.min(axis=0), points.max(axis=0))
    assert certainly_apart(points, plane, around(points), box, 1e-9)
    assert not certainly_apart(points - (0, 0, 5 + 1e-7), plane, around(points - (0, 0, 5 + 1e-7)), box, 1e-9)
    for axis in range(3):
        bad = points.copy()
        bad[2, axis] = wrong
        assert not certainly_apart(bad, plane, around(bad), box, 1e-9) or wrong == 1e308 and axis < 2
        assert not boxes_apart(around(bad), box, pair_margin(around(bad), box, 1e-9))


@pytest.mark.parametrize("up", [4e-10, -4e-10, 1e-14, -1e-12])
def test_two_branches_that_pass_close_to_the_saddle_are_not_drawn_as_two_lines(up):
    model = GeometryModel()
    deck, first = plate(model, (-3, -3, 4.5 + up), (6, 0, 0), (0, 6, 0)), warped(model)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    curves, up = loose_curves(survey, deck, first), 4.5 + up - 4.5                # the stored height
    near = min(np.min(np.linalg.norm(curve.evaluate(np.linspace(0., 1., 2001))[:, :2], axis=1)) for curve in curves)
    assert survey.refused == () and near == pytest.approx(2 * abs(up) ** .5, rel=1e-3)     # the vertices of x y = -2 up


@pytest.mark.parametrize("size, slope, height", [
    (1e-4, 5e-6, 8e-10), (1., 1e-5, 8e-10), (1., 1e-5, 1e-10), (1e-2, 1e-7, 1e-9), (1., 1e-3, 8e-10), (1., 1e-2, 9e-10),
    (1., 1e-3, 1e-7), (1e-2, 1e-4, 5e-9)])
def test_a_crossing_close_to_the_end_of_a_beam_is_no_contact_at_that_end(size, slope, height):
    model = GeometryModel()
    face = four_points(model, [(0, 0, 0), (size, 0, 0), (size, size, size), (0, size, 0)])
    line = beam(model, (slope, 0, height), (slope, size, height - slope))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    # on the plate z = x y / size, on the beam z = height - slope y / size: they meet at y = size height / (2 slope)
    contact, = survey.contacts
    assert contact.position == pytest.approx((slope, size * height / (2 * slope), height / 2), abs=1e-12)
    assert survey.refused == () and named(survey) == [(("member", line), ("face", face))]


def test_a_shallow_crossing_beside_the_edge_of_a_warped_plate_is_a_contact_in_its_place():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.survey_crossings import warped_plate_hits
    corners = [(413.34916764873014, 592.2270077214762, -101.79326654509435), (-531.0706488995223, 253.6897431959791, -465.28574925084325),
               (-430.4967096467732, -673.7915407214405, 140.1342413969221), (615.6393132860467, -227.27373330893505, 500.38674448752795)]
    axis = LinePath((579.5825242581469, -80.93032502945104, 392.89181421119656),
                    (450.17703033703276, -124.85797597064214, 341.67647509581286))
    (_, position), = warped_plate_hits(corners, axis, 2e-3, 2.7479365684166176e-09)                # the true place, with 60 digits:
    assert np.linalg.norm(np.subtract(position, (579.5203018497529, -80.95144688567085, 392.86718819533036))) < 1e-9


def test_patches_and_plates_are_calculated_only_when_they_are_near_and_after_a_poll(monkeypatch):
    from anygeometry import survey_crossings
    model, events, calculate = GeometryModel(), [], survey_crossings.nurbs_face_lines
    sagging(model)
    plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0))
    for level in range(20):
        plate(model, (-3, -3, 10. + level), (6, 0, 0), (0, 6, 0))
    monkeypatch.setattr(survey_crossings, "nurbs_face_lines", lambda *given: events.append("lines") or calculate(*given))

    def survey(stop):
        events.clear()
        return survey_intersections(model, operands(model), policy=IntersectionBatchPolicy(
            cancellation_check=lambda: events.append("poll") or stop))
    with pytest.raises(ag.GeometryError, match="cancelled"):
        survey(True)
    assert events == ["poll"]
    assert survey(False).refused == () and events.count("lines") == 1 and events[0] == "poll"


@pytest.mark.parametrize("flat, named", [
    (((-1, -1, 0), (2, 0, 0), (0, 2, 0)), True), (((0, -1, 0), (2, 0, 0), (0, 2, 0)), True),
    (((.1, -1, 0), (2, 0, 0), (0, 2, 0)), True), (((-1, -1, -1e-6), (2, 0, 0), (0, 2, 0)), True),
    (((-1, -1, -1e-4), (2, 0, 0), (0, 2, 0)), False), (((-3, -3, 0), (2, 0, 0), (0, 2, 0)), False)])
def test_a_corner_of_a_warped_plate_that_stands_on_a_flat_one_is_named(flat, named):
    model = GeometryModel()
    first = four_points(model, [(0, 0, 0), (1, 0, 1), (1, 1, .5), (0, 1, 1)])
    other = plate(model, *flat)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert [item.operands for item in survey.approximate] == ([(("face", first), ("face", other))] if named else [])
    assert survey.refused == () and not survey.loose


def test_a_warped_plate_that_has_its_corner_or_edge_in_common_with_a_flat_one_is_not_named():
    for shared in (1, 2):
        model = GeometryModel()
        points = model.add_points([(0., 0., 0.), (1., 0., 0. if shared == 2 else 1.), (1., 1., .5), (0., 1., 1.)])
        lines = [model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]
        model.add_face(lines)
        a, b, c = model.add_points([(1., 0., 0.), (1., -1., 0.), (0., -1., 0.)])
        ends = (points[0], points[1] if shared == 2 else a, b, c)
        edges = [lines[0] if shared == 2 and i == 0 else model.add_line(ends[i], ends[(i + 1) % 4]) for i in range(4)]
        model.add_face(edges)
        assert named(survey_intersections(model, operands(model), policy=POLICY)) == []


# --- the examples of two reviews ------------------------------------------------------------------------------

def three_arcs(model, radius=1.):
    """A circle of one half and two quarters: a line can cross the half twice."""
    at = lambda *degrees: model.add_points([(radius * np.cos(np.radians(d)), radius * np.sin(np.radians(d)), 0.) for d in degrees])
    ends, middles = at(0, 180, 270), at(90, 225, 315)
    return [model.add_arc(ends[i], middles[i], ends[(i + 1) % 3]) for i in range(3)]


def in_plane(model, edges, hole=False):
    """A face in z = 0 with these edges, or a plate [-3, 3]^2 with a hole."""
    if not hole:
        return model.add_face(edges, surface=ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    face = plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0))
    model._put_entity("face", replace(model.faces[face], holes=(tuple(ag.OrientedEdge(edge, True) for edge in edges),)))
    return face


def patch_face(model, surface, chart=((0., 0.), (1., 0.), (1., 1.), (0., 1.)), curved=None):
    """A face of ``surface`` with straight sides between places in its parameters, but for ``curved``: number -> curve."""
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve
    corners, count = model.add_points([tuple(map(float, surface.evaluate(*place))) for place in chart]), len(chart)
    sides = [NurbsCurve(1, (0., 0., 1., 1.), (chart[i], chart[(i + 1) % count])) for i in range(count)]
    return model.add_face([model.add_curve(corners[i], corners[(i + 1) % count], CurveOnSurface(
        surface, (curved or {}).get(i, sides[i]))) for i in range(count)], surface=surface)


def ends_of(survey, axis, *faces):
    return sorted(float(curve.evaluate(t)[axis]) for curve in loose_curves(survey, *faces) for t in (0., 1.))


@pytest.mark.parametrize("hole", [False, True])
def test_a_line_that_crosses_one_arc_twice_ends_there(hole):
    model = GeometryModel()
    first = four_points(model, [(-2, 0, -1), (2, .25, -1), (2, .75, 1), (-2, 1, 1)])               # it cuts z = 0 in y = .5
    other = in_plane(model, three_arcs(model), hole)
    survey, x = survey_intersections(model, operands(model), policy=POLICY), .75 ** .5
    assert survey.refused == () and named(survey) == [(("face", first), ("face", other))]
    assert ends_of(survey, 0, first, other) == pytest.approx([-2, -x, x, 2] if hole else [-x, x], abs=1e-12)


@pytest.mark.parametrize("weight", [None, 1., 1e308])
@pytest.mark.parametrize("outline", ["circle", "triangle"])
def test_a_line_at_the_height_of_a_corner_of_the_outline_is_inside(outline, weight):
    from anygeometry.nurbs import NurbsSurface
    model, y = GeometryModel(), 0. if outline == "circle" else .1
    points = [(-.5, y - .25, -1.), (.5, y - .125, -1.), (.5, y + .125, 1.), (-.5, y + .25, 1.)]      # it cuts z = 0 in this y
    if weight is None:
        first = four_points(model, points)
    else:
        first = patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), ((points[0], points[3]), (points[1], points[2])),
                                               ((weight,) * 2,) * 2))
    if outline == "circle":
        edges = ring(model, 1., 0.)                                                                # sin(2 pi) is not 0 there
    else:
        corners = model.add_points([(-1., -1., 0.), (1., .1, 0.), (-1., 1., 0.)])
        edges = [model.add_line(corners[i], corners[(i + 1) % 3]) for i in range(3)]
    other = in_plane(model, edges)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and ends_of(survey, 0, first, other) == pytest.approx([-.5, .5], abs=1e-12)


@pytest.mark.parametrize("origin, width", [(-90000., 2e-6), (-1., 1e-8)])
def test_a_patch_with_very_uneven_weights_is_not_taken_for_apart(origin, width):
    from anygeometry.nurbs import NurbsSurface
    model = GeometryModel()
    patch = patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (
        ((500., 0., -1.), (500., 0., 1.)), ((0., 0., -1.), (0., 0., 1.))), ((1., 1.), (1.1e-6, 1.1e-6))))
    corners = model.add_points([(-1., -1., 0.), (width, -1., 0.), (width, 1., 0.), (-1., 1., 0.)])
    flat = model.add_face([model.add_line(corners[i], corners[(i + 1) % 4]) for i in range(4)],
                          surface=ag.Plane((origin, 0, 0), (1, 0, 0), (0, 1, 0)))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert named(survey) == [(("face", patch), ("face", flat))]
    ends = ends_of(survey, 0, patch, flat)               # one step of the last digit of the parameter is 5e-8 here
    assert survey.refused == () and (ends == pytest.approx([0., width], abs=1e-7) or not ends)


def test_a_shared_corner_hides_no_other_contact():
    model = GeometryModel()
    corner = model.add_point(0., 0., 0.)
    rings = [[corner, *model.add_points(points)] for points in (
        [(1., 0., 1.), (1., 1., 0.), (0., 1., 1.)], [(2., 0., 0.), (2., 2., 0.), (0., 2., 0.)])]          # they touch at (1, 1, 0) too
    pair = [model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]) for points in rings]
    assert named(survey_intersections(model, operands(model), policy=POLICY)) == [tuple(("face", face) for face in pair)]


def test_a_corner_that_is_almost_on_the_plate_hides_no_line_beside_it():
    model = GeometryModel()
    first = four_points(model, [(0, 0, -8e-10), (1, 0, 2e-9), (1, 1, 1), (0, 1, 2e-9)])
    other = plate(model, (1e-5, 1e-5, 0), (.1, 0, 0), (0, .1, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and named(survey) == [(("face", first), ("face", other))]
    points = np.concatenate([curve.evaluate(np.linspace(0., 1., 401)) for curve in loose_curves(survey, first, other)])
    assert np.min(np.linalg.norm(points[:, :2] - 2.82814715e-5, axis=1)) < 1e-7


def test_no_line_is_shown_where_a_saddle_comes_close_but_does_not_meet_the_plate():
    model = GeometryModel()
    first = four_points(model, [(0, 0, 1e-24), (1, 0, -.5), (1, 1, .5), (0, 1, 1e-24)])
    other = plate(model, (-.25, .625, 0), (.5, 0, 0), (0, .25, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and named(survey) == [(("face", first), ("face", other))]


def test_the_end_of_a_line_that_meets_a_side_at_a_small_angle_is_in_its_place():
    model, b, s = GeometryModel(), 90000, .001
    first = four_points(model, [(-2, b - 2 * s - 1, -1), (2, b + 2 * s - .5, -1), (2, b + 2 * s + .5, 1), (-2, b - 2 * s + 1, 1)])
    corners = model.add_points([(-3., b, 0.), (3., b, 0.), (3., b + 2., 0.), (-3., b + 2., 0.)])
    other = model.add_face([model.add_line(corners[i], corners[(i + 1) % 4]) for i in range(4)],
                           surface=ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and ends_of(survey, 0, first, other) == pytest.approx([0., 2.], abs=1e-7)


def test_a_beam_across_a_long_narrow_plate_is_a_contact():
    model = GeometryModel()
    face, line = four_points(model, [(0, 0, 0), (500, 0, 0), (500, 1, .1), (0, 1, 0)]), beam(model, (250, .5, -.975), (250, .5, 1.025))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    contact, = survey.contacts
    assert contact.position == pytest.approx((250, .5, .025), abs=1e-12) and contact.member_parameters[0][1] == pytest.approx(.5)
    assert survey.refused == () and named(survey) == [(("member", line), ("face", face))]


@pytest.mark.parametrize("round_side", [False, True])
def test_a_plate_that_stands_with_a_side_on_a_patch_or_a_warped_plate_shows_that_side(round_side):
    from anygeometry.nurbs import NurbsSurface
    model = GeometryModel()
    if round_side:                                       # a quarter of a cylinder, and a quarter of a disc across it
        arc = ((1., 0.), (1., 1.), (0., 1.))
        first = patch_face(model, NurbsSurface(2, 1, (0., 0., 0., 1., 1., 1.), (0., 0., 1., 1.), tuple(
            ((x, y, -1.), (x, y, 1.)) for x, y in arc), ((1., 1.), (HALF, HALF), (1., 1.))))
        o, a, b, middle = model.add_points([(0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (HALF, HALF, 0.)])
        other = in_plane(model, [model.add_line(o, a), model.add_arc(a, middle, b), model.add_line(b, o)])
        want = np.pi / 2
    else:
        first, other = four_points(model, [(-2, 0, -1), (2, .25, -1), (2, .75, 1), (-2, 1, 1)]), plate(model, (-1, .5, 0), (2, 0, 0), (0, 2, 0))
        want = 2.
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and named(survey) == [(("face", first), ("face", other))]
    length = sum(np.sum(np.linalg.norm(np.diff(curve.evaluate(np.linspace(0., 1., 101)), axis=0), axis=1)) for curve in loose_curves(survey, first, other))
    assert length == pytest.approx(want, rel=1e-4)


@pytest.mark.parametrize("y", [.5, .5 + 1e-10, .5 - 1e-10, .5 - 1e-7, .5 + 1e-7])
def test_a_line_along_a_side_that_goes_on_as_a_tangent_arc_ends_with_the_side(y):
    model = GeometryModel()
    first = four_points(model, [(-2, y - .5, -1), (2, y - .25, -1), (2, y + .25, 1), (-2, y + .5, 1)])
    a, b, c, d, right, left = model.add_points([(-1., -.5, 0.), (1., -.5, 0.), (1., .5, 0.), (-1., .5, 0.), (1.5, 0., 0.), (-1.5, 0., 0.)])
    slot = in_plane(model, [model.add_line(a, b), model.add_arc(b, right, c), model.add_line(c, d), model.add_arc(d, left, a)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and named(survey) == [(("face", first), ("face", slot))]
    if y > .5 + 1e-8:
        assert survey.loose == ()
    else:                                                # the arc is within the tolerance of the line for a little longer
        assert ends_of(survey, 0, first, slot) == pytest.approx([-1, 1], abs=5e-4)


def test_a_line_within_the_tolerance_of_a_side_of_a_tiny_plate_is_shown():
    model, k, y = GeometryModel(), 2.5e-4, -9e-10
    first = four_points(model, [(-2 * k, y - k / 2, -k), (2 * k, y - k / 4, -k), (2 * k, y + k / 4, k), (-2 * k, y + k / 2, k)])
    other = plate(model, (-k, 0, 0), (2 * k, 0, 0), (0, 2 * k, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and ends_of(survey, 0, first, other) == pytest.approx([-k, k], abs=1e-12)


def test_a_line_that_fails_its_check_is_dropped_and_its_pair_refused(monkeypatch):
    from anygeometry import survey_crossings
    model = GeometryModel()
    first, deck = four_points(model, [(-2, 0, -1), (2, .25, -1), (2, .75, 1), (-2, 1, 1)]), plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0))
    monkeypatch.setattr(survey_crossings, "_exact_heights", lambda ring, _plane: [-1, -1, 1, 2])     # wrong: the line is elsewhere
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and survey.approximate == ()
    assert [item.operands for item in survey.refused] == [(("face", first), ("face", deck))]


# --- the examples of a third review ----------------------------------------------------------------------------

@pytest.mark.parametrize("first", range(5))
def test_a_plate_whose_frame_is_almost_a_line_hides_no_crossing(first):
    model, a, b = GeometryModel(), np.array([1., 1 + 1 / 128, 1 + 1 / 128]), np.array([0., 1., -1.])
    at = lambda x, y, z=0.: tuple(map(float, a * x + b * y + [z, 0., 0.]))
    corners = model.add_points([at(0, 0), at(1, 0), at(1, 1), at(-1, 1), at(-1, 2 ** -47)])
    corners = corners[first:] + corners[:first]
    flat = model.add_face([model.add_line(corners[i], corners[(i + 1) % 5]) for i in range(5)])
    warp = four_points(model, [at(.5, .25, -.001), at(.75, .25, -.001), at(.75, .75, .001), at(.5, .75, .002)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert named(survey) == [(("face", warp), ("face", flat))] and survey.refused == ()
    points = np.concatenate([curve.evaluate(np.linspace(0, 1, 9)) for curve in loose_curves(survey, warp, flat)])
    normal = np.cross(a, b) / np.linalg.norm(np.cross(a, b))
    assert np.max(np.abs(points @ normal)) < 1e-12
    x = points @ (a - (a @ b) / (b @ b) * b) / (a @ a - (a @ b) ** 2 / (b @ b))
    assert min(x) == pytest.approx(.5, abs=2e-3) and max(x) == pytest.approx(.75, abs=2e-3)


@pytest.mark.parametrize("shared", [False, True])
def test_only_the_control_point_that_is_a_shared_corner_is_left_out(shared):
    from anygeometry.nurbs import NurbsSurface
    model = GeometryModel()
    first = patch_face(model, NurbsSurface(2, 1, (0., 0., 0., 1., 1., 1.), (0., 0., 1., 1.), tuple(
        ((x, 0., z), (x, .01, z + .01)) for x, z in ((0., 0.), (0., -9e-10), (.01, 6e-8)))))
    corner = next(vertex for vertex in model.vertices if tuple(model.vertex_position(vertex)) == (0., 0., 0.))
    ends = ([corner] if shared else model.add_points([(0., 0., 0.)])) + model.add_points([(.01, 0., 0.), (.01, .01, 0.), (0., .01, 0.)])
    other = model.add_face([model.add_line(ends[i], ends[(i + 1) % 4]) for i in range(4)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert named(survey) == [(("face", first), ("face", other))] and survey.refused == ()
    assert ends_of(survey, 0, first, other) == pytest.approx([0, 8.48336318e-6], abs=1e-9)


@pytest.mark.parametrize("shared", [1, 2])
@pytest.mark.parametrize("dip", [0., -5e-10])
@pytest.mark.parametrize("far", [0., 65536.])
def test_a_patch_that_has_a_corner_or_a_side_in_common_with_a_plate_is_named_only_if_it_dips(shared, dip, far):
    from anygeometry.nurbs import NurbsSurface
    model = GeometryModel()
    patch_face(model, NurbsSurface(2, 1, (0., 0., 0., 1., 1., 1.), (0., 0., 1., 1.), tuple(
        ((far + x, 0., z), (far + x, 1., 1.)) for x, z in ((0., 0.), (.5, dip if shared == 2 else 1.), (1., 0. if shared == 2 else 1.)))))
    corners = [next(vertex for vertex in model.vertices if tuple(model.vertex_position(vertex)) == (far + x, 0., 0.)) for x in range(shared)]
    more = model.add_points([(far + 1., 0., 0.), (far + 1., -1., 0.), (far, -1., 0.)][shared - 1:])
    ends, side = corners + more, [edge for edge, item in model.edges.items() if {item.start, item.end} == set(corners)]
    model.add_face([side[0] if side and i == 0 else model.add_line(ends[i], ends[(i + 1) % 4]) for i in range(4)],
                   surface=ag.Plane((far, 0, 0), (1, 0, 0), (0, 1, 0)))
    assert len(named(survey_intersections(model, operands(model), policy=POLICY))) == (dip != 0 and shared == 2)


@pytest.mark.parametrize("inner", [(.5002, .5006, .501), (.25, .5, .75), (.01, .0101, .9)])
@pytest.mark.parametrize("degree", [1, 2])
def test_a_notch_in_the_trim_of_a_patch_is_no_part_of_the_line_whatever_its_knots(inner, degree):
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (((0., 0., -.5), (0., 0., .5)), ((1., 0., -.5), (1., 0., .5))))
    controls = ((1., 1.), (.7, 1.), (.5, .2), (.3, 1.), (0., 1.))
    knots = (0., 0., *inner, 1., 1.)
    if degree == 2:                                      # the same corners with straight sides of degree 2
        controls = tuple(tuple((np.array(one) + two) / 2) for pair in zip(controls, controls[1:]) for one, two in (
            (pair[0], np.array(pair[0])), pair)) + (controls[-1],)
        knots = (0., 0., 0., *(knot for knot in inner for _ in range(2)), 1., 1., 1.)
    model = GeometryModel()
    first = patch_face(model, surface, curved={2: NurbsCurve(degree, knots, controls)})
    other = plate(model, (-.1, -.5, 0), (1.2, 0, 0), (0, 1, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and named(survey) == [(("face", first), ("face", other))]
    assert ends_of(survey, 0, first, other) == pytest.approx([0, .425, .575, 1], abs=1e-8)


@pytest.mark.parametrize("v", [(1., -.5, 0.), (.99, .52, 0.)])
def test_an_ellipse_with_axes_that_are_not_square_ends_a_line_where_it_is(v):
    model, u, v = GeometryModel(), np.array((1., .5, 0.)), np.array(v)
    ellipse = ag.EllipticArc((0., 0., 0.), tuple(u), tuple(v), 0., np.pi / 2)
    corners = model.add_points([tuple(map(float, point)) for point in (u, v, -u, -v)])
    quarters = [replace(ellipse, start_angle=i * np.pi / 2) for i in range(4)]
    face = in_plane(model, [model.add_curve(corners[i], corners[(i + 1) % 4], quarters[i]) for i in range(4)])
    angles = np.linspace(0, 2 * np.pi, 400001)
    x, y = (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)[:, :2].T
    top = 1.2 * y[np.argmax(x)] / x.max()
    place = np.flatnonzero((x[:-1] < 1.2) != (x[1:] < 1.2))
    low, high = sorted(y[k] + (1.2 - x[k]) * (y[k + 1] - y[k]) / (x[k + 1] - x[k]) for k in place)
    first = four_points(model, [(1., top, -1.), (1.1, high + .5, -1.), (1.3, high + .5, 1.), (1.4, top, 1.)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and named(survey) == [(("face", first), ("face", face))]
    assert ends_of(survey, 1, first, face) == pytest.approx([top, high], abs=1e-8)


def test_a_far_patch_or_warped_plate_adds_no_candidates_between_flat_plates(monkeypatch):
    from anygeometry import intersection_candidates, survey_crossings
    found, sweep = [], intersection_candidates.swept_face_pairs
    monkeypatch.setattr(intersection_candidates, "swept_face_pairs",
                        lambda *given, **named: found.append(sweep(*given, **named)) or found[-1])
    tried = []
    monkeypatch.setattr(survey_crossings, "certainly_apart", lambda *given: tried.append(given) or True)
    model = GeometryModel()
    for level in range(15):
        plate(model, (0, 0, level * 1e-4), (1, 0, 0), (0, 1, 0))
    sagging(model, 1000.)
    four_points(model, [(0, 0, 2000), (1, 0, 2001), (1, 1, 2000), (0, 1, 2001)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert found and not any(found) and not tried and named(survey) == []


@pytest.mark.parametrize("kind", ["section", "warped"])
def test_a_calculation_of_a_pair_asks_for_cancellation_on_the_way(monkeypatch, kind):
    from anygeometry import plane_nurbs, survey_crossings
    model, started, polls = GeometryModel(), [], []
    if kind == "section":
        sagging(model)
        plate(model, (-3, -3, -.5), (6, 0, 0), (0, 6, 0))
        module, name = plane_nurbs, "plane_nurbs_section"
    else:
        four_points(model, [(-1, -1, -1), (1, -1, 1), (1, 1, -1), (-1, 1, 1.1)])
        plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0))
        module, name = survey_crossings, "_level_arcs"
    calculate = getattr(module, name)
    monkeypatch.setattr(module, name, lambda *given: started.append(1) or calculate(*given))

    def callback():
        polls.append(bool(started))
        assert np.geterr() == before                     # the settings of the calculation are not those of the caller
        return stop and bool(started)
    before, stop = np.geterr(), False
    policy = IntersectionBatchPolicy(cancellation_check=callback)
    assert survey_intersections(model, operands(model), policy=policy).loose
    assert sum(polls) > 5
    stop = True
    started.clear()
    polls.clear()
    with pytest.raises(ag.GeometryError, match="cancelled"):
        survey_intersections(model, operands(model), policy=policy)
    assert sum(polls) == 1


@pytest.mark.parametrize("far, size", [(1e155, 1.), (1e200, 1.), (1e300, 1.), (1e20, 1e20), (1e60, 1e60)])
def test_very_large_numbers_concern_only_their_own_pair(far, size):
    model = GeometryModel()
    first = sagging(model)
    warp = four_points(model, [(-1, -1, -1), (1, -1, 1), (1, 1, -1), (-1, 1, 1.1)])
    other = plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0))
    if size == 1.:
        model.add_face([model.add_line(*pair) for ring in [model.add_points([(far, 0, 0), (far, 1, 0), (far, 1, 1), (far, 0, 1)])]
                        for pair in zip(ring, ring[1:] + ring[:1])], surface=ag.Plane((far, 0, 0), (0, 1, 0), (0, 0, 1)))
    else:
        huge = plate(model, (0, 0, 0), (0, far, 0), (0, 0, far))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert loose_curves(survey, first, other) and loose_curves(survey, warp, other)
    if size != 1.:                                       # it crosses the others: alone or in pairs, but named
        assert ("face", huge) in {item for operands in named(survey) for item in operands}


def test_a_whole_side_of_a_warped_plate_on_a_flat_one_is_in_the_arrangement_of_that_one():
    model = GeometryModel()
    first, deck = four_points(model, [(0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, .3)]), plate(model, (-3, -3, 0), (6, 0, 0), (0, 6, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == survey.refused == () and named(survey) == [(("face", first), ("face", deck))]
    assert any({tuple(np.round(path.curve.evaluate(t), 9)) for t in (0., 1.)} == {(0, 0, 0), (1, 0, 0)} for path in lines(survey.arrangements, deck))


def test_the_new_fields_are_the_last_ones_and_empty_without_such_faces():
    """In the order in which they were added, each with a default: a survey can still be made without them."""
    model = box()
    survey = survey_intersections(model, operands(model), policy=POLICY)
    names, added = tuple(type(survey).__dataclass_fields__), ("approximate", "approximate_lines", "approximate_contacts")
    assert names[-3:] == added and [getattr(survey, name) for name in added] == [(), (), ()]
    before = type(survey)(*(getattr(survey, name) for name in names[:-3]))
    assert before == survey


# --- the examples of a fourth review ---------------------------------------------------------------------------

@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("far", [0., 65536.])
def test_a_shared_vertex_beside_the_corner_of_a_patch_hides_no_line(far, shared):
    from anygeometry.nurbs import NurbsSurface
    model, d, b = GeometryModel(), 2. ** -31, 2. ** -15
    first = patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(
        tuple((far + u, v, u + b / 2 * v - d) for v in (0., 1.)) for u in (0., 1.))), ((d, 0.), (1., 0.), (1., 1.), (0., 1.), (0., b / 2)))
    corner = min(model.vertices) if shared else model.add_point(far + d, 0., 0.)
    assert tuple(model.vertex_position(corner)) == (far + d, 0., 0.)
    ends = [corner, *model.add_points([(far + 1, 1., 0.), (far - 1, 1., 0.), (far - 1, 0., 0.)])]
    other = model.add_face([model.add_line(ends[i], ends[(i + 1) % 4]) for i in range(4)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and named(survey) == [(("face", first), ("face", other))]
    assert ends_of(survey, 1, first, other) == pytest.approx([0, b], abs=1e-9)


def notched_patch(model, last):
    """A vertical patch whose last knots are ``last`` apart, for the upper tenth of it, with a notch in its trim."""
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1 - last, 1., 1.), tuple(
        ((x, 0., -1.), (x, 0., -.1), (x, 0., .1)) for x in (0., 1.)))
    return patch_face(model, surface, curved={2: NurbsCurve(1, (0., 0., .25, .5, .75, 1., 1.), (
        (1., 1.), (.5, 1.), (.25, 1 - .75 * last), (.1, 1.), (0., 1.)))}), plate(model, (-.1, -.5, 0), (1.2, 0, 0), (0, 1, 0))


@pytest.mark.parametrize("last", [.1, 1e-3, 1e-6, 1e-9])
def test_a_notch_between_two_close_knots_of_a_patch_is_no_part_of_the_line(last):
    model = GeometryModel()
    pair = notched_patch(model, last)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and ends_of(survey, 0, *pair) == pytest.approx([0, .2, 1 / 3, 1], abs=1e-6)


def test_a_line_that_leaves_the_trim_by_a_distance_in_space_is_not_shown(monkeypatch):
    from anygeometry import survey_crossings
    model = GeometryModel()
    first, other = notched_patch(model, 1e-6)
    monkeypatch.setattr(survey_crossings, "_sampled_cuts", lambda *given: np.zeros(0))             # wrong: the notch is not seen
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and [item.operands for item in survey.refused] == [(("face", first), ("face", other))]


@pytest.mark.parametrize("kind", ["patch", "warped"])
def test_far_faces_are_not_compared_one_by_one(monkeypatch, kind):
    from anygeometry import survey_crossings
    compared, apart = [], survey_crossings.boxes_apart
    monkeypatch.setattr(survey_crossings, "boxes_apart", lambda *given: compared.append(np.size(apart(*given))) or apart(*given))
    model = GeometryModel()
    for level in range(0, 80, 10):
        plate(model, (0, 0, level), (1, 0, 0), (0, 1, 0))
        if kind == "patch":
            sagging(model, 1000. + level)
        else:
            four_points(model, [(0, 0, 1000 + level), (1, 0, 1001 + level), (1, 1, 1000 + level), (0, 1, 1001 + level)])
    assert named(survey_intersections(model, operands(model), policy=POLICY)) == [] and compared == []


def test_a_curved_side_that_reaches_over_a_knot_between_its_samples_ends_the_line():
    """The numbers of a review: the side dips under the knot for 1/25 of its length, where the patch is 7200 times as steep."""
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., .6001, 1., 1.),
                           tuple(((x, 0., -.6), (x, 0., .00005), (x, 0., .00006)) for x in (0., 1.)))
    model = GeometryModel()
    first = patch_face(model, surface, chart=((0., 0.), (1., 0.), (1., .8704), (0., .8304)),
                       curved={2: NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((1., .8704), (.5, .3504), (0., .8304)))})
    other = plate(model, (-.1, -.5, 0), (1.06, 0, 0), (0, 1, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    # the side rises by .028 where it cuts the line: 3e-5 along the line are less than 1e-6 between the two
    assert survey.refused == () and ends_of(survey, 0, first, other) == pytest.approx([0, .47292923, .48707077, .96], abs=3e-5)


def test_a_large_plate_far_away_adds_no_candidates(monkeypatch):
    from anygeometry import intersection_candidates
    model = GeometryModel()
    for j in range(8):
        plate(model, (0, 0, .0001 * j), (.01, 0, 0), (0, .01, 0))
        z = .0001 * j + .00005
        four_points(model, [(0, 0, z), (.01, 0, z), (.01, .01, z + .00001), (0, .01, z)])
    plate(model, (0, 0, 2000), (1000, 0, 0), (0, 1000, 0))
    found, sweep = [], intersection_candidates.swept_face_pairs
    monkeypatch.setattr(intersection_candidates, "swept_face_pairs", lambda *given, **named: found.append(sweep(*given, **named)) or found[-1])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.undecided == () and sum(map(len, found)) == 0


def test_a_curved_side_through_a_steep_strip_between_shallow_ones_ends_the_line():
    """The numbers of a review: the plate is over the part of the patch that the side cuts off."""
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., .5012, .502, 1., 1.), tuple(
        ((x, 0., -10.001), (x, 0., -10.), (x, 0., 10.), (x, 0., 10.001)) for x in (0., 100.)))
    model = GeometryModel()
    first = patch_face(model, surface, chart=((0., 0.), (1., 0.), (1., .9), (0., .9)),
                       curved={2: NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((1., .9), (.5, .1), (0., .9)))})
    plate(model, (47.6, -1, 0), (4.8, 0, 0), (0, 2, 0))
    assert survey_intersections(model, operands(model), policy=POLICY).loose == ()
    other = plate(model, (40, -3, 0), (20, 0, 0), (0, 1.5, 0)), plate(model, (40, -1, 0), (20, 0, 0), (0, 2, 0))
    survey = survey_intersections(model, [model.handle("face", face) for face in (first, other[1])], policy=POLICY)
    assert survey.refused == () and ends_of(survey, 0, first, other[1]) == pytest.approx([40, 46.8377223, 53.1622777, 60], abs=1e-3)


def test_a_face_of_another_size_does_not_change_the_tolerance_of_a_near_pair():
    class Between(ag.TolerancePolicy):
        def effective_length(self, extent=0.):
            return 1e-5 if 2 < extent < 4 else 1e-9
    model = GeometryModel(tolerance=Between())
    deck, x = plate(model, (0, 0, 0), (1, 0, 0), (0, 1, 0)), 1.000009
    side = four_points(model, [(x, 0, -1), (x, 1, -1), (x + .1, 1, 1), (x, 0, 1)])
    expected = [(("face", side), ("face", deck))]
    assert named(survey_intersections(model, operands(model), policy=POLICY)) == expected
    plate(model, (50, 50, 50), (5, 0, 0), (0, 5, 0))
    assert named(survey_intersections(model, operands(model), policy=POLICY)) == expected


def test_a_warped_plate_adds_no_candidates_between_flat_plates_that_are_near(monkeypatch):
    from anygeometry import intersection_candidates
    model = GeometryModel()
    for j in range(24):
        plate(model, (0, 0, 3e-6 * j), (500, 0, 0), (0, 1, 0))
    four_points(model, [(0, 0, 10), (1, 0, 11), (1, 1, 10), (0, 1, 11)])
    found, sweep = [], intersection_candidates.swept_face_pairs
    monkeypatch.setattr(intersection_candidates, "swept_face_pairs", lambda *given, **named: found.append(sweep(*given, **named)) or found[-1])
    assert survey_intersections(model, operands(model), policy=POLICY).undecided == () and sum(map(len, found)) == 0


@pytest.mark.parametrize("seed", range(4))
def test_the_sweep_with_chosen_faces_gives_their_pairs_of_the_whole_one(seed):
    from anygeometry.intersection_candidates import swept_face_pairs
    rng = np.random.default_rng(seed)
    low = rng.uniform(0, 10, (60, 3))
    boxes = {int(key): (a, a + b) for key, a, b in zip(rng.permutation(60), low, rng.uniform(0, 4, (60, 3)))}
    only = set(map(int, rng.choice(60, 9, replace=False)))
    whole = swept_face_pairs(boxes, .1)
    assert len(whole) > 50 and swept_face_pairs(boxes, .1, only=only) == tuple(pair for pair in whole if only & set(pair))


@pytest.mark.parametrize("turned", [False, True])
def test_a_curved_side_is_the_same_on_a_patch_with_a_turned_parameter(turned):
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    rows = (.4, .3, -.1, -.6) if turned else (-.6, -.1, .3, .4)
    knots = (0., 0., .1, .5, 1., 1.) if turned else (0., 0., .5, .9, 1., 1.)
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), knots, tuple(tuple((x, 0., z) for z in rows) for x in (0., 1.)),
                           v_range=(1., 0.) if turned else (0., 1.))
    model = GeometryModel()
    patch_face(model, surface, chart=((0., 0.), (1., 0.), (1., .8), (0., .8)),
               curved={2: NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((1., .8), (.5, .2), (0., .8)))})
    plate(model, (.4, -.1, 0), (.2, 0, 0), (0, .2, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and survey.refused == () and len(survey.approximate) == 1


def test_a_curved_side_of_degree_five_is_not_taken_for_its_chord():
    """The numbers of a review: the side is on its chord at three places between its ends."""
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    knots = (0., 0., 1., 1.)
    surface = NurbsSurface(1, 1, knots, knots, tuple(((x, 0., -.48), (x, 0., .52)) for x in (0., 1.)))
    model = GeometryModel()
    patch_face(model, surface, chart=((0., 0.), (1., 0.), (1., .5), (0., .5)), curved={2: NurbsCurve(
        5, (0.,) * 6 + (1.,) * 6, ((1., .5), (.8, .68), (.6, .14), (.4, .91), (.2, .22), (0., .5)))})
    plate(model, (.1, -.1, 0), (.1, 0, 0), (0, .2, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and survey.refused == () and len(survey.approximate) == 1


@pytest.mark.parametrize("seed", range(6))
def test_the_bezier_parts_of_a_side_are_the_exact_ones(seed):
    from anygeometry.exact_levels import _extraction
    from anygeometry.nurbs import NurbsCurve
    from anygeometry.survey_crossings import _bezier_parts
    rng = np.random.default_rng(seed)
    degree = seed % 5 + 1
    inner = np.sort(np.repeat(rng.uniform(0, 1, 4), rng.integers(1, degree + 1, 4)))
    knots, count = (*(0.,) * (degree + 1), *map(float, inner), *(1.,) * (degree + 1)), degree + 1 + len(inner)
    domain = [(0., 1.), (.83, .11)][seed % 2]
    curve = NurbsCurve(degree, knots, tuple(map(tuple, rng.uniform(0, 1, (count, 2)).tolist())),
                       tuple(rng.uniform(.1, 10, count).tolist()) if seed % 3 else None, domain)
    exact = np.array([[tuple(map(float, point)) for point in span.points] for span in _extraction(curve)])
    parts = _bezier_parts(curve)                         # the weights are scaled by a power of two
    if curve.weights is not None:
        exact = exact * 2. ** -np.frexp(max(curve.weights))[1]
    assert parts.shape == exact.shape and np.allclose(parts, exact if domain[0] < domain[1] else exact[::-1, ::-1], rtol=1e-13, atol=1e-13)


def test_a_curved_side_on_a_patch_of_high_degree_is_not_taken_for_its_chord():
    """The numbers of a review: the side is a parabola, but in space it is near its chord wherever four samples of it are."""
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    a = (2 + 2 ** .5) / 16
    b = 2 * a - 1

    def row(i, f):
        h = .0003 - .04 * (.25 - i / 4 + i * (i - 1) / 12)
        return (*((i / 4, 0., h - f - 1e-6 - (5 - j) / 5) for j in range(5)),
                *((i / 4, 0., h - f * (j == 0) - 1e-6 * (1 - j / 5)) for j in range(6)))
    surface = NurbsSurface(4, 5, (0.,) * 5 + (1.,) * 5, (0.,) * 6 + (.5,) * 5 + (1.,) * 6, tuple(
        row(i, f) for i, f in enumerate((1., b / (2 * a), (b * b + 2 * a * a) / (6 * a * a), b / (2 * a), 1.))))
    model = GeometryModel()
    patch_face(model, surface, curved={2: NurbsCurve(2, (0.,) * 3 + (1.,) * 3, ((1., 1.), (.5, .51), (0., 1.)))})
    plate(model, (.45, -.1, 0), (.1, 0, 0), (0, .2, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and survey.refused == () and len(survey.approximate) == 1


def under_a_deck(model, side, knots=(0., 0., 1., 1.), heights=(-.9, .1)):
    """A vertical patch with one curved side, and a flat plate over the middle of that side."""
    from anygeometry.nurbs import NurbsSurface
    patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), knots, tuple(tuple((x, 0., z) for z in heights) for x in (0., 1.))), curved={2: side})
    plate(model, (.4, -.1, 0), (.2, 0, 0), (0, .2, 0))
    return survey_intersections(model, operands(model), policy=POLICY)


@pytest.mark.parametrize("weight", [5e-324, 1e-310, 1e-200, 1., 1e200, 1e308])
def test_the_scale_of_the_weights_of_a_side_does_not_matter(weight):
    from anygeometry.nurbs import NurbsCurve
    survey = under_a_deck(GeometryModel(), NurbsCurve(2, (0.,) * 3 + (1.,) * 3, ((1., 1.), (.5, .6), (0., 1.)), (weight,) * 3))
    assert survey.loose == () and survey.refused == () and len(survey.approximate) == 1


@pytest.mark.parametrize("weight", [1., 1.5, 1.1, 3.])
@pytest.mark.parametrize("power", [30, 38, 42, 45])
def test_a_side_on_a_strip_as_narrow_as_the_rounding_is_no_line_that_is_not_there(weight, power, any_spread):
    """In the middle the side is 2 mm under the deck, but a rounding of its parameter can lift it above."""
    from anygeometry.nurbs import NurbsCurve
    v, d = .8, 2. ** -power
    side = NurbsCurve(1, (0., 0., .25, .75, 1., 1.), ((1., 1.), (.75, v), (.25, v), (0., 1.)), (1., weight, weight, 1.))
    survey = under_a_deck(GeometryModel(), side, (0., 0., v - d, v + d, 1., 1.), tuple(z - 2 ** -9 for z in (-1., -.5, .5, 1.)))
    assert survey.loose == () and len(survey.undecided) == 1


def test_a_knot_of_a_side_close_to_its_end_and_uneven_weights_invent_no_line():
    """The numbers of a review: exactly, the side is 2 to 1 mm under the deck there."""
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    side = NurbsCurve(2, (0.,) * 3 + (.18, .18, 1. - 139 * 2 ** -53) + (1.,) * 3,
                      ((1., 1.), (.98, .98), (.95, .95), (.9, .9), (.4, .4), (0., .4)), (1e6,) * 4 + (1., 1.))
    v, d = .4000000023731018, 5e-9
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., v - d, v + d, 1., 1.), tuple(
        tuple((x, 0., z) for z in (-1., -.5, .5, 1.)) for x in (0., 1.)))
    model = GeometryModel()
    patch_face(model, surface, chart=((0., 0.), (1., 0.), (1., 1.), (0., .4)), curved={2: side})
    plate(model, (.3001, -.1, 0), (.0004, 0, 0), (0, .2, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and len(survey.undecided) == 1


@pytest.mark.parametrize("places", [(1., .75, .25, 0.), (1., .75, .5, .25, 0.), (1., .75, .6, .55, .5, .45, .4, .25, 0.)])
def test_a_knot_more_in_a_side_changes_nothing(places):
    from anygeometry.nurbs import NurbsCurve
    side = NurbsCurve(1, (0., *(1 - x for x in places), 1.), tuple((x, .8 if 0 < x < 1 else 1.) for x in places))
    survey = under_a_deck(GeometryModel(), side, (0., 0., .8 - 1e-9, .8 + 1e-9, 1., 1.), (-.9, -.4, .6, 1.1))
    assert survey.refused == () and len(survey.loose) == 1
    assert sorted(float(survey.loose[0][1][0].curve.evaluate(t)[0]) for t in (0., 1.)) == pytest.approx([.4, .6], abs=1e-9)


@pytest.mark.parametrize("number", [0, 3, 200, 5000])
@pytest.mark.parametrize("turned", [False, True])
def test_the_corners_at_knots_are_as_exact_as_a_single_one(number, turned):
    """Errors that add up over thousands of knots made a line that is not there, in a review."""
    from fractions import Fraction
    from types import SimpleNamespace
    from anygeometry.survey_crossings import _Lengths
    rng = np.random.default_rng(number)
    breaks = [np.unique(np.concatenate(((0.,), rng.uniform(0, 1, size), (1.,)))) for size in (number, number // 3)]
    lengths = SimpleNamespace(scales=[(b, b) for b in breaks])
    corners = np.array([[0., .3], [.4, .9], [.4, .2], [1., .2 + 1e-9]])[::-1 if turned else 1]
    seen = []

    class Kept(SimpleNamespace):
        def __call__(self, points):
            seen.append(points)
            return points
    _Lengths.bent(Kept(**vars(lengths)), corners)
    points, wanted = seen[0], []
    for start, end in zip(corners, corners[1:]):
        (a, b), (c, d) = map(Fraction, start.tolist()), map(Fraction, end.tolist())
        shares = {(Fraction(k) - s) / (e - s) for (s, e), row in zip(((a, c), (b, d)), breaks) if s != e for k in row.tolist()}
        wanted += [(a, b), *((a + t * (c - a), b + t * (d - b)) for t in sorted(shares) if 0 < t < 1)]
    wanted.append(tuple(map(Fraction, corners[-1].tolist())))
    assert len(points) == len(wanted)
    assert max(abs(Fraction(x) - y) for p, q in zip(points.tolist(), wanted) for x, y in zip(p, q)) <= Fraction(4, 2 ** 53)


def test_a_line_past_the_tip_of_a_slender_ellipse_is_not_shown():
    """The numbers of a review: the plate ends at x = 1."""
    model = GeometryModel(tolerance=ag.TolerancePolicy(length=2.5e-5))
    u, v = np.array((1., 0., 0.)), np.array((0., .0005, 0.))
    ellipse = ag.EllipticArc((0., 0., 0.), tuple(u), tuple(v), 0., np.pi / 2)
    corners = model.add_points([tuple(p) for p in (u, v, -u, -v)])
    in_plane(model, [model.add_curve(corners[i], corners[(i + 1) % 4], replace(ellipse, start_angle=i * np.pi / 2)) for i in range(4)])
    four_points(model, [(.9955, -.00298, -.01), (.9965, -.00198, -.01), (1.0065, .00202, .01), (1.0055, .00302, .01)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and len(survey.undecided) == 1


@pytest.mark.parametrize("ratio", [1., .5, 1e-2, 1e-4, 5e-4])
@pytest.mark.parametrize("angles", [(0., 1.5), (.3, .31), (1.5, 1.65), (-.2, 3.), (1.57, 1.571)])
@pytest.mark.parametrize("sense", [1, -1])
def test_only_what_is_near_an_arc_counts_as_on_it(ratio, angles, sense):
    from anygeometry.survey_crossings import _Arc, _Outline
    rng, turn = np.random.default_rng(int(1e6 * ratio)), np.array([[.8, -.6], [.6, .8]])
    axes = turn @ np.diag([1., ratio])
    place = lambda t: np.stack((np.cos(t), np.sin(t)), axis=-1) @ axes.T
    start, end = place(np.array(angles if sense > 0 else angles[::-1]))
    outline = _Outline([(0, start, end, _Arc.of(np.zeros(2), axes, sense, *angles)), (0, end, start, None)], 1e-5)
    around = place(rng.uniform(angles[0] - .3, angles[1] + .3, 300)) + rng.normal(0, 1, (300, 2)) * 10 ** rng.uniform(-6, -1, (300, 1))
    tips = np.array([[1. + d, 0.] for d in (1e-6, 1e-4, 1e-3, 1e-2)] + [[-1. - d, 0.] for d in (1e-6, 1e-4, 1e-3)]) @ turn.T
    chord = end + np.multiply.outer([1e-6, 1e-4, 1e-3, 1e-2], (end - start) / np.linalg.norm(end - start))
    points = np.concatenate((around, tips, chord))
    side = end - start
    beyond = (side[0] * (points - start)[:, 1] - side[1] * (points - start)[:, 0]) * -sense > 0
    inside = beyond & (np.linalg.norm(points @ np.linalg.inv(axes).T, axis=1) < 1)
    away = np.array([min(_from_arc(p, place, angles), _segment(p, start, end)) for p in points])
    held = outline.holds(points)
    assert not np.any(held & ~inside & (away > 1.6e-5)) and np.all(held[inside]) and np.all(held[away < 5e-6])


def _from_arc(point, place, angles, parts=64):
    """The nearest of samples, ever closer around the best one of each part of the arc."""
    low, high = np.linspace(*angles, parts + 1)[:-1], np.linspace(*angles, parts + 1)[1:]
    for _ in range(12):
        at = np.linspace(low, high, 17)
        best = np.take_along_axis(at, np.argmin(np.linalg.norm(place(at) - point, axis=-1), axis=0)[None], axis=0)[0]
        step = (high - low) / 16
        low, high = np.maximum(best - step, low), np.minimum(best + step, high)
    return float(np.min(np.linalg.norm(place(best) - point, axis=-1)))


def _segment(point, start, end):
    along = end - start
    return float(np.linalg.norm(point - start - np.clip((point - start) @ along / (along @ along), 0, 1) * along))


@pytest.mark.parametrize("base", [0., 2. ** 20, 2. ** 40, -2. ** 40])
def test_knots_far_from_zero_do_not_hide_a_curved_side(base, any_spread):
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (base, base, base + 1, base + 1), tuple(
        tuple((x, 0., z) for z in (-.5, .5)) for x in (0., 1.)))
    model = GeometryModel()
    patch_face(model, surface, chart=((0., 0.), (1., 0.), (1., .5), (0., .5)),
               curved={2: NurbsCurve(2, (0.,) * 3 + (1.,) * 3, ((1., .5), (.5, .5 - 8e-5), (0., .5)))})
    plate(model, (.4, -.1, 0), (.2, 0, 0), (0, .2, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and len(survey.undecided) == 1


@pytest.mark.parametrize("far", [0., 6e3, 6e6])
def test_a_line_past_the_end_of_a_shallow_arc_is_not_shown(far):
    """The numbers of a review: the plate ends at x = .005, and far from the origin the ends of the arc are rounded."""
    model, radius = GeometryModel(), 400.
    arc = ag.EllipticArc((0., far - radius, 0.), (0., radius, 0.), (radius, 0., 0.), -.005 / radius, .01 / radius)
    first, last = arc.evaluate(np.array([0., 1.]))
    corners = model.add_points([tuple(first), tuple(last), (.005, far - .01, 0.), (-.005, far - .01, 0.)])
    in_plane(model, [model.add_curve(corners[0], corners[1], arc)] + [model.add_line(corners[k], corners[(k + 1) % 4]) for k in (1, 2, 3)])
    y = first[1]
    four_points(model, [(.005015, y, -.000005), (.006015, y, .000995), (.005015, y + .00002, .001995), (.004015, y, .000995)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and len(survey.undecided) == 1


@pytest.mark.parametrize("warped", [False, True])
@pytest.mark.parametrize("size, away, low, residual", [(.0005, 9e-9, 4.5e-9, None), (.01, 5e-6, -.001, 1e-5)])
def test_a_plate_whose_plane_is_not_quite_that_of_its_outline_is_named(size, away, low, residual, warped):
    """The numbers of a review: the crossing is with the stated plane, which the outline does not reach."""
    model = GeometryModel() if residual is None else GeometryModel(tolerance=ag.TolerancePolicy(surface_residual=residual))
    corners = model.add_points([(x * size, y * size, 0.) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    model.add_face([model.add_line(corners[k], corners[(k + 1) % 4]) for k in range(4)],
                   surface=ag.Plane((0., 0., away), (1., 0., 0.), (0., 1., 0.)))
    half, high = size / 2, size / 2 if low > 0 else .001
    if warped:
        four_points(model, [(-half, 0, low), (half, size / 100, low), (half, 0, high), (-half, 0, high)])
    else:
        from anygeometry.nurbs import NurbsSurface
        patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(
            tuple((x, 0., z) for z in (low, high)) for x in (-half, half))))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and len(survey.refused) == 1


def test_a_point_inside_the_tip_of_a_slender_ellipse_is_near_it():
    from anygeometry.survey_crossings import _Arc, _Outline
    side = (0, np.array([1., 0.]), np.array([0., .0005]), _Arc.of(np.zeros(2), np.diag([1., .0005]), 1., 0., np.pi / 2))
    assert _Outline._near_arc(np.array([[.9999, 0.]]), side, 2.5e-5)[1].all()


@pytest.mark.parametrize("beyond, turned", [(3e-6, 0), (3e-6, 1), (-1e-6, 0)])
def test_the_line_of_the_chord_of_a_shallow_arc_is_no_part_of_the_plate(beyond, turned):
    """The numbers of a review: on that line, rounding puts points on either side of the chord."""
    from anygeometry.survey_crossings import _Arc, _Outline
    model, radius, width = GeometryModel(), 3913., .0005
    arc = ag.EllipticArc((0., -radius, 0.), (0., radius, 0.), (radius, 0., 0.), -width / radius, 2 * width / radius)
    first, last = arc.evaluate(np.array([0., 1.]))
    corners = model.add_points([tuple(first), tuple(last), (.000475, -.01, 0.), (-.000475, -.01, 0.)])
    in_plane(model, [model.add_curve(corners[0], corners[1], arc)] + [model.add_line(corners[k], corners[(k + 1) % 4]) for k in (1, 2, 3)])
    y, x = last[1], width + beyond
    ring = [(x, y, -.000001), (x + .001, y, .000999), (x, y + 4e-8, .001999), (x - .001, y, .000999)]
    four_points(model, ring[turned:] + ring[:turned])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert len(survey.undecided) == 1 and (survey.loose == () if beyond > 0 else len(loose_curves(survey, 1, 2)) <= 1)
    for sense in (1, -1):
        turn = np.array([[np.cos(.3), -np.sin(.3)], [np.sin(.3), np.cos(.3)]]) @ np.array([[0., 1.], [1., 0.]]) * radius
        angles = np.array([-width, width][::sense]) / radius
        places = np.stack((np.cos(angles), np.sin(angles)), axis=1) @ turn.T
        outline = _Outline([(0, *places, _Arc.of(np.zeros(2), turn, -sense, *angles)), (0, *places[::-1], None)], 1e-9)
        along = (places[1] - places[0]) / np.linalg.norm(places[1] - places[0])
        outside = np.concatenate([end + way * np.geomspace(1e-7, 1, 200)[:, None] * along for end, way in zip(places, (-1, 1))])
        assert not outline.holds(outside).any()


@pytest.mark.parametrize("axis", [0, 1])
def test_the_part_of_an_arc_that_is_farthest_from_the_stated_plane_counts(axis):
    """The numbers of a review: between nine points of the arc the outline is 0.37 um farther from the plane."""
    from anygeometry.nurbs import NurbsSurface
    turn = lambda x, y, z: (x, y, z) if axis == 0 else (-y, x, z)
    model = GeometryModel(tolerance=ag.TolerancePolicy(surface_residual=1e-5))
    first, sweep = np.radians(-126), np.radians(288)
    arc = ag.EllipticArc((0., 0., 0.), turn(.005, 0., 0.), turn(0., .005, 0.), first, sweep)
    corners = model.add_points([tuple(arc.evaluate(0.)), tuple(arc.evaluate(1.)), turn(-.0047, 0., 0.)])
    model.add_face([model.add_curve(corners[0], corners[1], arc), model.add_line(corners[1], corners[2]),
                    model.add_line(corners[2], corners[0])], surface=ag.Plane((0., 0., 0.), turn(1., 0., .0015), turn(0., 1., 0.)))
    patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(
        tuple(turn(x, 0., z) for z in (7.22e-6, .001)) for x in (.00485, .00495))))
    assert model.validate_topology() == ()
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and len(survey.undecided) == 1


@pytest.mark.parametrize("sides", ["straight", "arcs", "spline", "cut"])
def test_the_outline_of_a_plate_is_no_farther_from_a_plane_than_its_bound(sides):
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.nurbs import NurbsSurface
    from anygeometry.support_curves import PlaneNurbsCurve
    from anygeometry.survey_crossings import plane_offset
    rng = np.random.default_rng(3)
    model = GeometryModel()
    if sides == "arcs":
        face = in_plane(model, three_arcs(model))
    elif sides == "spline":
        corners, middle = model.add_points([(0., 0., 0.), (1., 0., 0.), (1., 1., 0.)]), model.add_points([(.6, .9, 0.), (.2, .3, 0.)])
        face = in_plane(model, [model.add_line(corners[0], corners[1]), model.add_line(corners[1], corners[2]),
                                model.add_spline(corners[2], middle, corners[0])])
    else:
        face = plate(model, (0, 0, 0), (1, 0, 0), (.3, 1, 0))
    domain = MaterialDomain.from_model(model, face)
    if sides == "cut":                           # a side that is the section with a NURBS face
        surface = NurbsSurface(2, 1, (0.,) * 3 + (1.,) * 3, (0., 0., 1., 1.), tuple(
            tuple((x, y, z) for z in (-1., 1.)) for x, y in ((0., 0.), (.5, 1.), (1., 0.))))
        curve = PlaneNurbsCurve(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), surface, 0)
        path = domain.boundaries[0][0]
        domain = replace(domain, boundaries=((replace(path, curve=curve), replace(path, curve=LinePath((1., 0., 0.), (0., 0., 0.)))),))
    points = np.concatenate([path.curve.evaluate(np.linspace(0, 1, 2001)) for loop in domain.boundaries for path in loop])
    for _ in range(20):
        plane = ag.Plane(tuple(rng.normal(0, 1, 3)), tuple(rng.normal(0, 1, 3)), tuple(rng.normal(0, 1, 3)))
        most = np.max(np.abs((points - plane.origin) @ plane.normal))
        assert most <= plane_offset(replace(domain, support=plane)) * (1 + 1e-12) <= (3 if sides == "spline" else 1.6 if sides == "cut" else 1.0001) * most


def coons_plate(model, points, support):
    """A plate with straight sides between ``points`` and a stated surface with the corners ``support``."""
    corners = model.add_points([tuple(map(float, point)) for point in points])
    a, b, c, d = np.asarray(support, dtype=float)
    return model.add_face([model.add_line(corners[i], corners[(i + 1) % 4]) for i in range(4)],
                          surface=ag.CoonsSurface([a, b], [b, c], [d, c], [a, d]))


@pytest.mark.parametrize("turned", range(8))
@pytest.mark.parametrize("other", ["beam", "round beam", "plate", "patch"])
@pytest.mark.parametrize("warp", [.0002, 0.])
def test_a_plate_with_another_stated_surface_than_its_outline_is_named(warp, other, turned):
    """The numbers of a review: only the stated surface reaches the other part."""
    from anygeometry.nurbs import NurbsSurface
    model = GeometryModel()
    points = np.array([(0., 0., 0.), (.001, 0., 0.), (.001, .001, warp), (0., .001, 0.)])
    support = np.roll(points[::-1] if turned > 3 else points, turned % 4, axis=0) - (9e-9, 0., 0.)
    face, x = coons_plate(model, points, support), -4.5e-9
    if other == "beam":
        ends = model.add_points([(x, .0005, -.0001), (x, .0005, .0001)])
        model.add_member([model.add_line(*ends)])
    elif other == "round beam":                  # it bends away from the outline
        ends = model.add_points([(x - .0001, .0005, -.0001), (x, .0005, 0.), (x - .0001, .0005, .0001)])
        model.add_member([model.add_arc(*ends)])
    elif other == "plate":
        plate(model, (x, .0002, -.0001), (0, .0005, 0), (0, 0, .0002))
    else:
        patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(
            tuple((x, y, z) for z in (-.0001, .0001)) for y in (.0002, .0007))))
    assert model.validate_topology() == ()
    survey = survey_intersections(model, operands(model), policy=POLICY)
    if warp == 0 and other != "patch":           # two flat parts: as in the plan
        assert survey.approximate == ()
    elif warp and other == "patch":
        assert len(survey.refused) == 1          # no calculation for the two
    else:
        assert survey.loose == () and len(survey.refused) == 1 and any(item == ("face", face) for item in survey.refused[0].operands)


@pytest.mark.parametrize("up, shown", [(5e-6, False), (0., True)])
def test_a_flat_plate_with_a_stated_surface_beside_its_outline_shows_no_line_out_of_place(up, shown):
    from anygeometry.nurbs import NurbsSurface
    model = GeometryModel(tolerance=ag.TolerancePolicy(surface_residual=1e-5))
    points = np.array([(-.01, -.01, 0.), (.01, -.01, 0.), (.01, .01, 0.), (-.01, .01, 0.)])
    face = coons_plate(model, points, points + (0., 0., up))
    other = patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(
        tuple((x, 0., z) for z in (-.001, .001)) for x in (-.005, .005))))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert len(loose_curves(survey, face, other)) == shown and len(survey.refused) == (not shown) and len(survey.approximate) == shown


def upright_patch(model, x, low, high):
    from anygeometry.nurbs import NurbsSurface
    return patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(
        tuple((x, y, z) for z in (-.001, .001)) for y in (low, high))))


@pytest.mark.parametrize("side", range(4))
def test_a_flat_plate_with_a_stated_side_that_slid_along_the_next_ones_is_not_calculated(side):
    """The numbers of a review: the corners of the stated surface are on the outline, and one side of it is not."""
    model = GeometryModel(tolerance=ag.TolerancePolicy(surface_residual=1e-5))
    turn = np.linalg.matrix_power(np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]), side)
    corners = np.array([(0., 0., 0.), (.01, 0., 0.), (.01, .01, 0.), (0., .01, 0.)])
    slid = corners.copy(); slid[[0, 3], 0] += 5e-6
    face = coons_plate(model, corners @ turn.T, slid @ turn.T)
    from anygeometry.nurbs import NurbsSurface
    other = patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(
        tuple(tuple((turn @ (1e-6, y, z)).tolist()) for z in (-.001, .001)) for y in (.002, .008))))
    assert model.validate_topology() == ()
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and [item.operands for item in survey.refused] == [(("face", face), ("face", other))]


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("size, warp, down, residual", [(.001, .0002, 9e-9, None), (.01, .002, 5e-6, 1e-5)])
def test_a_beam_along_the_edge_of_a_plate_with_another_stated_surface_is_named(size, warp, down, residual, own):
    """The numbers of a review: the stated surface crosses the beam between its ends, whoever has the edge."""
    model = GeometryModel() if residual is None else GeometryModel(tolerance=ag.TolerancePolicy(surface_residual=residual))
    points = np.array([(0., 0., 0.), (size, 0., 0.), (size, size, warp), (0., size, -warp)])
    face = coons_plate(model, points, points - (0., down, 0.))
    member = model.add_member([model.faces[face].loop[0].edge if own else model.add_line(*model.add_points([(0., 0., 0.), (size, 0., 0.)]))])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.contacts == () and [set(item.operands) for item in survey.refused] == [{("member", member), ("face", face)}]


@pytest.mark.parametrize("flat_at", [-5e-6, 0.])
def test_a_side_of_a_plate_with_another_stated_surface_is_not_drawn_on_the_plate_below(flat_at):
    """The numbers of a review: the side of the outline lies on the plate, and that of the stated surface does not."""
    model = GeometryModel(tolerance=ag.TolerancePolicy(surface_residual=1e-5))
    points = np.array([(0., 0., 0.), (.01, 0., 0.), (.01, .01, .003), (0., .01, .001)])
    face = coons_plate(model, points, points + (0., 0., 8e-6))
    corners = model.add_points([(x, y, flat_at) for x, y in ((-.001, -.001), (.011, -.001), (.011, .011), (-.001, .011))])
    other = model.add_face([model.add_line(corners[k], corners[(k + 1) % 4]) for k in range(4)],
                           surface=ag.Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and survey.arrangements == () and [set(item.operands) for item in survey.refused] == [{("face", face), ("face", other)}]


@pytest.mark.parametrize("change", ["none", "more points", "from another corner", "backwards", "a bit off", "a corner cut", "a side in the middle", "uneven points",
                                    "corners in another order", "bent out and back"])
def test_the_stated_sides_of_a_flat_plate_are_its_outline_or_not(change):
    """However they are divided; a side that leaves the outline between two points of it counts too."""
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.survey_crossings import coons_box, sides_offset, stated_elsewhere
    model, far = GeometryModel(tolerance=ag.TolerancePolicy(surface_residual=1e-5)), np.array([1e3, -2e3, 5e2])
    turn = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
    place = lambda x, y, z=0.: turn @ (x, y, z) + far
    a, b, c, d = (place(*at) for at in ((0., 0.), (2., 0.), (2.5, 1.), (.1, 1.2)))
    line = lambda p, q, n=2: np.linspace(p, q, n)
    sides = {"none": (line(a, b), line(b, c), line(d, c), line(a, d)),
             "more points": (line(a, b, 7), line(b, c, 3), line(d, c, 12), line(a, d)),
             "from another corner": (line(c, d), line(d, a), line(b, a), line(c, b)),
             "backwards": (line(a, d), line(d, c), line(b, c), line(a, b)),
             "a bit off": (line(a, b), line(b, c), line(d, c), line(a, d)),
             "a corner cut": (line(a, b), line(b, c), np.array([d, (d + c) / 2, c]), line(a, d)),
             "a side in the middle": (line(a, (a + b) / 2), np.array([(a + b) / 2, b, c]), line(d, c), line(a, d)),
             "uneven points": (np.array([a, a + .1 * (b - a), b]), line(b, c), line(d, c), line(a, d)),
             "corners in another order": (line(a, c), line(c, b), line(d, b), line(a, d)),
             "bent out and back": (np.array([a, (a + b) / 2, (a + 3 * b) / 4, (a + b) / 2, b]), line(b, c), line(d, c), line(a, d))}[change]
    if change == "a bit off":
        sides = tuple(side + turn @ (0., 0., 1e-6) for side in sides)
    if change == "a corner cut":
        sides[2][1] += turn @ (0., -1e-6, 0.)
    corners = model.add_points([tuple(map(float, point)) for point in (a, b, c, d)])
    surface, edges = ag.CoonsSurface(*sides), [model.add_line(corners[k], corners[(k + 1) % 4]) for k in range(4)]
    same = change in ("none", "more points", "from another corner", "backwards")       # the others can fold out of the outline
    unlike = change in ("corners in another order", "bent out and back")          # the model has its own opinion of these
    face = model.add_face(edges) if unlike else model.add_face(edges, surface=surface)
    off = sides_offset(MaterialDomain.from_model(model, face), surface)
    assert stated_elsewhere(np.array([a, b, c, d]), off, 1e-8) == (not same) and (off <= 1e-10) == same
    if same or not unlike:
        low, high = coons_box(surface)
        points = np.array([surface.evaluate(u, v) for u in np.linspace(0, 1, 41) for v in np.linspace(0, 1, 41)])
        assert np.all(points >= low - 1e-12 * 3e3) and np.all(points <= high + 1e-12 * 3e3)
    if unlike:
        return
    from anygeometry.nurbs import NurbsSurface
    other = patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(
        tuple(tuple(map(float, place(x, y, z))) for z in (-.3, .3)) for x, y in ((.5, .3), (1.5, .6)))))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert len(loose_curves(survey, face, other)) == same and len(survey.approximate) == same and len(survey.refused) == (not same)


@pytest.mark.parametrize("warp", [10., 0.])
@pytest.mark.parametrize("slid", [0., 3e-9])
def test_the_corners_of_all_four_stated_sides_count(warp, slid):
    """The numbers of a review: the sides of a Coons surface need not meet exactly, and the surface follows each of them."""
    from anygeometry.survey_crossings import coons_box
    model = GeometryModel()
    points = np.array([(0., 0., 0.), (50., 0., 0.), (50., 50., warp), (0., 50., -warp)])
    (a, b, c, d), down = points + (slid, 0., 0.), np.array((0., 6e-9, 0.))
    surface = ag.CoonsSurface([a, b], [b - down, c], [d, c], [a - down, d])
    corners = model.add_points([tuple(point) for point in points.tolist()])
    face = model.add_face([model.add_line(corners[k], corners[(k + 1) % 4]) for k in range(4)], surface=surface)
    low, high = coons_box(surface)
    values = np.array([surface.evaluate(u, v) for u in np.linspace(0, 1, 21) for v in (0., 1e-10, .3, 1.)])
    assert np.all(values >= low - 1e-13) and np.all(values <= high + 1e-13) and low[1] <= -5e-9
    if warp:
        other = ("member", model.add_member([model.faces[face].loop[0].edge]))
    else:
        other = ("face", upright_patch(model, 20., .1, .4))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and [set(item.operands) for item in survey.refused] == [{("face", face), other}]


@pytest.mark.parametrize("shape", ["uneven points", "an arrow"])
def test_a_flat_stated_surface_that_folds_out_of_its_outline_is_named(shape):
    """The numbers of a review: the sides are those of the outline, and the surface between them is not inside it."""
    model = GeometryModel()
    a, b, c, d = np.array([(0., 0., 0.), (1., 0., 0.), (3., 1., 0.), (0., 1., 0.)] if shape == "uneven points" else
                          [(0., 0., 0.), (1., -.5, 0.), (.2, .3, 0.), (.2, 2., 0.)])
    surface = ag.CoonsSurface([a, .1 * b, b], [b, b + .1 * (c - b), c], [d, d + .1 * (c - d), c], [a, d]) if shape == "uneven points" else (
        ag.CoonsSurface([a, b], [b, c], [d, c], [a, d]))
    corners = model.add_points([tuple(point.tolist()) for point in (a, b, c, d)])
    face = model.add_face([model.add_line(corners[k], corners[(k + 1) % 4]) for k in range(4)], surface=surface)
    other = upright_patch(model, *((-.112, .1, .4) if shape == "uneven points" else (.3, .3, .5)))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and [set(item.operands) for item in survey.refused] == [{("face", face), ("face", other)}]


@pytest.mark.parametrize("high", [(2.2e-5, 1.8e-5), (.044, .036)])
@pytest.mark.parametrize("down", [8e-9, 8e-11])
def test_far_from_the_origin_a_stated_surface_beside_a_shared_edge_is_named(high, down):
    """The numbers of a review: the rounding of the coordinates is larger there than the tolerance, and at a shallow angle a small distance
    from the shared edge makes a crossing far from it."""
    model = GeometryModel()
    points = np.array([(10000., 0., 0.), (10001., 0., 0.), (10001., 1., high[0]), (10000., 1., high[1])])
    face = coons_plate(model, points, points - (0., 0., down))
    first, last = (model.edges[model.faces[face].loop[0].edge].start, model.edges[model.faces[face].loop[0].edge].end)
    more = model.add_points([(10001., 1., 0.), (10000., 1., 0.)])
    other = in_plane(model, [model.faces[face].loop[0].edge, model.add_line(last, more[0]), model.add_line(more[0], more[1]),
                             model.add_line(more[1], first)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    crossing = down / min(high)                                         # how far from the edge, as a part of the plate
    assert crossing < 1e-9 or [set(item.operands) for item in survey.undecided] == [{("face", face), ("face", other)}]


@pytest.mark.parametrize("example", ["points far away", "less far", "an origin far away", "the same with one near", "almost parallel vectors"])
def test_rounding_hides_no_crossing_beside_a_shared_edge(example):
    """The numbers of two reviews: the calculated distance is zero, or is lost in a subtraction, and the crossing is nanometres from the edge."""
    model = GeometryModel()
    if example in ("points far away", "less far"):
        far, size, wide = (3e6, 400., 7.5) if example == "points far away" else (1e5, 10., 2 ** -8)
        a, b = np.array([far, 0., 0.]), np.array([far + (.1 if far > 1e6 else .3), 0., size])
        e, g = b + (0., size, 0.), a + (0., size, 0.)
        c, d = e + (2 * wide, 0., 0.), g + (wide, 0., 0.)
        surface, plane = ag.CoonsSurface(np.linspace(a, b, 3), [b, c], [d, c], [a, d]), ag.Plane(tuple(a), tuple(b - a), tuple(g - a))
    else:
        w, q, t = 1.3046875, 2. ** -41, 2. ** -13
        a, b = np.array([0., -q, 0.]), np.array([0., -q, 1.])
        e, g = b + (w, -w, 0.), a + (w, -w, 0.)
        c, d = e + (0., 3 * t, 0.), g + (0., t, 0.)
        surface = ag.CoonsSurface([a, b], [b, c], [d, c], [a, d])
        plane = {"an origin far away": ag.Plane((-8192., 8192., 0.), (0., 0., 2.), (16384., -16384., 0.)),
                 "the same with one near": ag.Plane((-1., 1., 0.), (0., 0., 2.), (16384., -16384., 0.)),
                 "almost parallel vectors": ag.Plane((0., 0., 0.), (1., -1., 4096.), (1., -1., 4096. + 2 ** -9))}[example]
    va, vb, vc, vd, ve, vg = model.add_points([tuple(map(float, point)) for point in (a, b, c, d, e, g)])
    shared = model.add_line(va, vb)
    face = model.add_face([shared, model.add_line(vb, vc), model.add_line(vc, vd), model.add_line(vd, va)], surface=surface)
    other = model.add_face([shared, model.add_line(vb, ve), model.add_line(ve, vg), model.add_line(vg, va)], surface=plane)
    assert model.validate_topology() == ()
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert [set(item.operands) for item in survey.undecided] == [{("face", face), ("face", other)}]


@pytest.mark.parametrize("origin", [0., 16384.])
@pytest.mark.parametrize("q", [2. ** -39, 2. ** -41])
def test_the_origin_of_a_stated_plane_changes_no_line(origin, q):
    """The numbers of a review: the line is a hyperbola through the points with (x - .5) (z - .5) = q / s, and very sensitive to q. The
    larger q is more than rounding; with the smaller the line belongs to the plane that the model states, not to that of the outline."""
    model, s = GeometryModel(), 2. ** -16
    first = four_points(model, [(x, -x - q + s * (x - .5) * (z - .5), z) for x, z in ((0., 0.), (1., 0.), (1., 1.), (0., 1.))])
    corners = model.add_points([(0., -q, 0.), (0., -q, 1.), (1., -1. - q, 1.), (1., -1. - q, 0.)])
    other = model.add_face([model.add_line(corners[i], corners[(i + 1) % 4]) for i in range(4)],
                           surface=ag.Plane((-origin, origin, 0.), (0., 0., 1.), (2 * origin or 1., -2 * origin or -1., 0.)))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    if q == 2. ** -39:
        assert survey.loose == () and [set(item.operands) for item in survey.refused] == [{("face", first), ("face", other)}]
        return
    assert survey.refused == () and named(survey) == [(("face", first), ("face", other))]
    points = np.concatenate([curve.evaluate(np.linspace(0., 1., 401)) for curve in loose_curves(survey, first, other)])
    assert np.min(np.linalg.norm(points[:, ::2] - .5 - (q / s) ** .5, axis=1)) < 2e-3         # the samples are that far apart
    assert np.max(np.abs((points[:, 0] - .5) * (points[:, 2] - .5) - q / s)) < 1e-9


def saddle_and_plate(model, warp, move=0., far=0., arc=False, warped_surface=None, **stated):
    """A plate of size 1 that is ``warp`` / 4 from a flat one at its corners and ``move`` farther, in the planes z = 0 and x + y = 0."""
    ring = [(x, y) for x, y in ((0., 0.), (1., 0.), (1., 1.), (0., 1.))]
    if far:
        at = [(far + x, -far - x + move + warp * (x - .5) * (z - .5), z) for x, z in ring]
        flat = [(far + x, -far - x, z) for x, z in ((0., 0.), (0., 1.), (1., 1.), (1., 0.))]
    else:
        at, flat = [(64 + x, y, move + warp * (x - .5) * (y - .5)) for x, y in ring], [(64 + x, y, 0.) for x, y in ring]
    v = model.add_points(at)
    first = model.add_face([model.add_line(v[i], v[(i + 1) % 4]) for i in range(4)], surface=warped_surface and warped_surface(np.array(at)))
    v = model.add_points(flat)
    sides = [model.add_line(v[i], v[(i + 1) % 4]) for i in range(4) if i != 1 or not arc]
    if arc:
        sides.insert(1, model.add_arc(v[1], model.add_point(far + .5, -far - .5, 1.5), v[2]))
    return first, model.add_face(sides, **stated)


def lifted(q):
    def surface(ring):
        a, b, c, d = np.asarray(ring) + (0., 0., q)
        return ag.CoonsSurface([a, b], [b, c], [d, c], [a, d])
    return surface


@pytest.mark.parametrize("example", ["arc", "straight", "stated flat", "stated warped", "patch"])
def test_a_pair_so_nearly_parallel_that_rounding_moves_the_line_is_refused(example):
    """The numbers of a review: the line that was drawn was .0004 to .0007 from the crossing of the surfaces."""
    from anygeometry.nurbs import NurbsSurface
    model, plane = GeometryModel(), lambda q: ag.Plane((0., q, 0.), (0., 0., 2.), (32768., -32768., 0.))
    if example == "arc":
        first, other = saddle_and_plate(model, 2. ** -16, 38 * 2. ** -38, 16385., True, surface=plane(1.416e-10))
    elif example == "straight":
        first, other = saddle_and_plate(model, 2. ** -16, 0., 16384., surface=plane(3 * 2. ** -41))
    elif example == "stated flat":
        ring = [(64., 0., 0.), (65., 0., 0.), (65., 1., 0.), (64., 1., 0.)]
        first, other = saddle_and_plate(model, 2. ** -17, surface=lifted(2. ** -40)(ring))
    elif example == "stated warped":
        first, other = saddle_and_plate(model, 2. ** -17, warped_surface=lifted(-2. ** -40))
    else:                                        # the saddle is between two of the nine points
        far, s, at = 16384., 2. ** -16, .3
        first = patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(
            tuple((far + x, -far - x + s * (x - at) * (z - at), z) for z in (0., 1.)) for x in (0., 1.))))
        v = model.add_points([(far + x, -far - x, z) for x, z in ((-.5, -.5), (-.5, 1.5), (1.5, 1.5), (1.5, -.5))])
        other = model.add_face([model.add_line(v[i], v[(i + 1) % 4]) for i in range(4)], surface=plane(0.))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and [set(item.operands) for item in survey.refused] == [{("face", first), ("face", other)}]


def test_a_line_at_a_knot_is_refused_if_one_side_of_it_is_almost_parallel():
    """The numbers of a review: steep on one side of the knot, and on the other the crossing is .5 mm away."""
    from anygeometry.nurbs import NurbsSurface
    model, far, d = GeometryModel(), 5000., 1e-11
    first = patch_face(model, NurbsSurface(1, 1, (0., 0., .5, 1., 1.), (0., 0., 1., 1.), tuple(
        tuple((far + x, y, z) for y in (0., 1.)) for x, z in ((0., -.25 + d), (.5, d), (1., d + 5e-8)))))
    ring = [(far, 0., 0.), (far + 1., 0., 0.), (far + 1., 1., 0.), (far, 1., 0.)]
    v = model.add_points(ring)
    other = model.add_face([model.add_line(v[i], v[(i + 1) % 4]) for i in range(4)], surface=lifted(6e-11)(ring))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and [set(item.operands) for item in survey.refused] == [{("face", first), ("face", other)}]


@pytest.mark.parametrize("example", ["fold", "end", "end of a patch"])
def test_a_line_that_rounding_removes_or_makes_shorter_is_refused(example):
    """The numbers of a review: a fold that does not reach the plate had two lines .4 m from the crossing; and a line at 3 degrees to
    the plate began 1.2 mm too early, at a side that it meets at a very small angle."""
    from anygeometry.nurbs import NurbsSurface
    model, far, linear = GeometryModel(), 5000., (0., 0., 1., 1.)
    if example == "fold":
        first = patch_face(model, NurbsSurface(1, 1, (0., 0., .5, .75, 1., 1.), linear, tuple(
            tuple((far + x, y, z) for y in (0., 1.)) for x, z in ((0., -.25), (.5, 1e-11), (.75, -.25), (1., .25)))))
        ring = [(far, 0., 0.), (far + 1., 0., 0.), (far + 1., 1., 0.), (far, 1., 0.)]
    else:
        point = lambda x, y: (far + x, y, 5e-8 * (x - .2) - .05 * (1 + x) * y)
        ring = [(far + x, y, 0.) for x, y in ((-.1, -.1), (1.1, -.1), (1.1, 1.1), (-.1, 1.1))]
        first = four_points(model, [point(0., 0.), point(1., 0.), point(1., 1.), point(0., 1.)]) if example == "end" else patch_face(
            model, NurbsSurface(1, 1, linear, linear, ((point(0., 0.), point(0., 1.)), (point(1., 0.), point(1., 1.)))))
    v = model.add_points(ring)
    other = model.add_face([model.add_line(v[i], v[(i + 1) % 4]) for i in range(4)], surface=lifted(6e-11)(ring))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and [set(item.operands) for item in survey.refused] == [{("face", first), ("face", other)}]


@pytest.mark.parametrize("example", ["warped aside", "flat aside", "patch", "notch"])
def test_a_line_that_moves_with_a_side_of_the_flat_plate_is_refused(example):
    """The numbers of a review: a stated surface that is beside the outline in the plane of the other moved the end of a line by
    1.2 mm and more; and a line below a notch, .6 m wide, was drawn although the stated surfaces cross above its edge."""
    from anygeometry.nurbs import NurbsSurface
    model, far, q = GeometryModel(), 7000. if example == "notch" else 5000., 6e-11
    if example == "notch":
        ring = np.array([(far + x, y, .02 * (y - .5 + 2e-9) * (1 + .1 * x)) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))])
        first = coons_plate(model, ring, ring - (0, 0, 9e-11))
        v = model.add_points([(far + x, y, 0.) for x, y in ((-.1, 0.), (1.1, 0.), (1.1, 1.), (.8, 1.), (.8, .5), (.2, .5), (.2, 1.), (-.1, 1.))])
        other = model.add_face([model.add_line(v[i], v[(i + 1) % 8]) for i in range(8)])
    else:
        ring = np.array([(far + x, 5e-8 * (x - .2) + .1 * (x - .5) * z, z) for x, z in ((0, -.5), (1, -.5), (1, .5), (0, .5))])
        flat = np.array([(far + x, y, 0.) for x, y in ((-.1, 0.), (1.1, 0.), (1.1, 1.), (-.1, 1.))])
        if example == "patch":
            a, b, c, d = (tuple(point) for point in ring.tolist())
            first = patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), ((a, d), (b, c))))
        else:
            first = coons_plate(model, ring, ring - (0, q, 0)) if example == "warped aside" else four_points(model, ring.tolist())
        other = four_points(model, flat.tolist()) if example == "warped aside" else coons_plate(model, flat, flat + (0, q, 0))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and [set(item.operands) for item in survey.refused] == [{("face", first), ("face", other)}]


@pytest.mark.parametrize("numbers, edges, over", [
    ((.021, .009, .018, .024), (.74, .94), 3e-4), ((-.019, .019, .004, .022), (.22, .42), 2e-4), ((.022, .019, -.051, -.053), (.65, .85), 5e-7),
    ((-.03, -.043, .044, -.025), (.5, .7), 1e-7)])
def test_the_cuts_of_a_curve_of_points_are_all_found_and_exact(numbers, edges, over):
    """A curve was drawn over a notch that it is above for up to 3 % of its length: a piece without a cut could be 1 % off its
    parabola. Where a cut was found, it was exact to the slack only across the curve: .37 mm at a small angle."""
    from anygeometry.survey_crossings import _Outline, _sampled_cuts
    wave = lambda at: sum(k * np.sin((i + 1) * np.pi * at + i) for i, k in enumerate(numbers))
    at = np.linspace(*edges, 200001)
    top = float(np.max(wave(at)))
    height = lambda at: wave(at) - top + over
    (low, high), above = edges, height(at) > 0
    corners = np.array([(-1, -1), (2, -1), (2, 1), (high, 1), (high, 0), (low, 0), (low, 1), (-1, 1)], dtype=float)
    outline = _Outline([(0, one, two, None) for one, two in zip(corners, np.roll(corners, -1, axis=0))], 1e-9)
    straight = lambda at: np.zeros((1, len(at)))                                     # so all depends on the samples
    cuts = _sampled_cuts(lambda at: ((np.stack((at, height(at)), axis=1), outline),), straight, 2, 1e-6, 0., lambda: None)
    wanted = at[np.flatnonzero(above[1:] != above[:-1])].tolist() + [edge for edge, there in zip(edges, above[[0, -1]]) if there]
    assert len(wanted) >= 2 and all(np.min(np.abs(cuts - place), initial=1.) < 5e-6 for place in wanted)


@pytest.mark.parametrize("steep, slopes", [(1e-4, (.3002, .0002, .7002)), (.1, (.3, 2e-7, .7)), (.1, (-.3, 2e-7, -.7)), (.1, (.3, 2e-7, 2e-7))])
@pytest.mark.parametrize("turned", [False, True])
def test_a_line_that_moves_only_at_a_knot_is_refused(steep, slopes, turned):
    """The numbers of two reviews: at a knot, between the points that were looked at, the slope was 100 times less, and the line moves by
    3 mm; and it was missed there still, because the patch is steep on both sides of the knot."""
    from anygeometry.nurbs import NurbsSurface
    model, far = GeometryModel(), 5000.
    net = tuple(tuple((far + x, y, steep * (y - .5) * b) for y in (0., 1.)) for x, b in zip((0., .3, 1.), slopes))
    knots = ((0., 0., .3, 1., 1.), (0., 0., 1., 1.))
    if turned:
        net, knots = tuple(zip(*net)), knots[::-1]
    first = patch_face(model, NurbsSurface(1, 1, *knots, net))
    flat = np.array([(far + x, y, 0.) for x, y in ((.1, .1), (.9, .1), (.9, .9), (.1, .9))])
    other = coons_plate(model, flat, flat + (0., 0., 6e-11))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and [set(item.operands) for item in survey.refused] == [{("face", first), ("face", other)}]


@pytest.mark.parametrize("wide, deep, drawn", [(.001, 2e-7, 0), (.48, 2e-7, 0), (.48, 1e-2, 2)])
def test_the_chords_of_a_curved_side_of_a_patch_make_no_line(wide, deep, drawn):
    """The numbers of a review: a flat plate just below the curved side of a patch had a line of 2 mm, where one of the chords of that side
    is below it; and a wider one had a line over a gap of 2.8 mm. Where it is clearly above the side, the two lines are drawn."""
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    model, c = GeometryModel(), .5 + 1 / 512
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(tuple((u, 0., v) for v in (0., 1.)) for u in (0., 1.)))
    low, high = .5 - .1 * c * c, .5 - .1 * (1 - c) ** 2
    edge = NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., low), (.5, low + .1 * c), (1., high)))
    first = patch_face(model, surface, ((0., low), (1., high), (1., .9), (0., .9)), {0: edge})
    other = four_points(model, [(x, y, .5 - deep) for x, y in ((c - wide, -.1), (c + wide, -.1), (c + wide, .1), (c - wide, .1))])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert [set(item.operands) for item in survey.refused] == ([] if drawn else [{("face", first), ("face", other)}])
    lines = [curve.evaluate(np.array((0., 1.))) for curve in loose_curves(survey, first, other)]
    gap = (deep / .1) ** .5
    assert len(lines) == drawn and all(min(abs(abs(end[0] - c) - gap) for end in line) < 1.4e-4 for line in lines)


@pytest.mark.parametrize("weights", [None, (1., 120., 14400.), (14400., 120., 1.), (1., 1e-2, 1e-4)])
@pytest.mark.parametrize("wide", [.001, .004])
def test_the_weights_of_a_curved_side_hide_no_distance_from_its_chords(weights, wide):
    """The numbers of a review: with these weights the parabola is the same, but its samples are all near one end, and the flat plate below
    it had a line of 2 mm, and one over a gap of 3.2 mm."""
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    model, ends = GeometryModel(), (0., 0., 1., 1.)
    surface = NurbsSurface(1, 1, ends, ends, tuple(tuple((u, 0., v) for v in (0., 1.)) for u in (0., 1.)))
    edge = NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., 0.), (.005, 2e-6), (.01, 0.)), weights=weights)
    first = patch_face(model, surface, ((0., 0.), (.01, 0.), (1., 0.), (1., .9), (0., .9)), {0: edge})
    other = four_points(model, [(x, y, 9e-7) for x, y in ((.005 - wide, -.1), (.005 + wide, -.1), (.005 + wide, .1), (.005 - wide, .1))])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and [set(item.operands) for item in survey.refused] == [{("face", first), ("face", other)}]


def test_the_height_of_a_round_side_is_not_too_small_where_large_ones_cancel():
    """The numbers of a review: 1.00002e-12 beside the stated plane was calculated as 9.9998e-13, and 1e-12 is allowed."""
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.survey_crossings import plane_offset
    model, far, deep, low = GeometryModel(), 300000., .72, 1.00002e-12
    arc = ag.EllipticArc((0., -far, -deep), (0., far, deep), (far, 0., 0.), -.5 / far, 1. / far)
    v = model.add_points([tuple(arc.evaluate(0.)), tuple(arc.evaluate(1.)), (.5, -1., -low), (-.5, -1., -low)])
    lines = [model.add_curve(v[0], v[1], arc), *(model.add_line(v[i], v[(i + 1) % 4]) for i in (1, 2, 3))]
    face = model.add_face(lines, surface=ag.Plane((0., 0., -low), (1., 0., 0.), (0., 1., 0.)))
    assert plane_offset(MaterialDomain.from_model(model, face)) > 1.00002e-12


@pytest.mark.parametrize("ring, start, end", [
    ([(0., 0., -.34), (2., 0., -.15), (1.5, 3.3, -.16), (0., 2., .34)], (.65, .243333333, -.231666667), (.516666667, 2.19, .128333333)),
    ([(51.7, 27.5, 38.14), (53.1, 27.5, 38.27), (53., 30., 38.27), (51.7, 29., 38.83)],
     (52.175, 27.04166666667, 38.06833333333), (52.125, 29.79166666667, 38.75833333333)),
    ([(0., 0., 0.), (2.1, 0., 0.), (1.2, 3.2, .27), (0., 3.9, 0.)], (.85, -1.83333333333, -.045), (.4, 3.66666666667, .09))])
def test_a_beam_along_a_line_of_a_warped_plate_with_rounded_ends_has_no_contact_anywhere(ring, start, end):
    """The ends of the beam are typed with 9 to 11 decimals, so it is not exactly on the line. It had one or two contacts, metres from
    where the exact numbers cross."""
    model = GeometryModel()
    face, member = four_points(model, ring), beam(model, start, end)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.contacts == () and [set(item.operands) for item in survey.refused] == [{("member", member), ("face", face)}]


def test_a_beam_that_almost_touches_a_warped_plate_never_crosses_it_three_times():
    """The two crossings are 2 mm apart on a beam of 1.9 km, and the place where it almost touches was added between them."""
    ring = [(-131.79377900612297, -40.24534237736117, -96.27822703072273),
            (-864.18052691577, -267.629430659666, -701.315163591469),
            (-714.5205579234204, -229.50647173775394, -590.0709410461885),
            (2.035094969888003, -6.511127162480218, -0.10720190859860068)]
    model = GeometryModel()
    four_points(model, ring), beam(model, (-1887.0869543859872, -527.1181579152887, -1459.499292874389),
                                   (-368.54165452829363, -140.1724558109219, -331.3665764711648))
    assert len(survey_intersections(model, operands(model), policy=POLICY).contacts) in (1, 2)


@pytest.mark.parametrize("gap, contacts", [(0., 1), (5e-10, 1), (1e-8, 0), (1e-7, 0), (2e-6, 0)])
@pytest.mark.parametrize("tilt", [0., 1e-9, 1e-3])
def test_a_beam_that_goes_on_from_an_edge_of_a_warped_plate_touches_it_only_within_the_tolerance(gap, contacts, tilt):
    """The beam starts beside the end of a line of the plate and goes on in its direction. It had a contact up to 3e-6 beside the plate:
    parallel to a line, or to the plate, only its distance from the plane there was looked at."""
    ring = [(0., 0., 0.), (2., 0., .3), (2., 1., -.2), (0., 1., .4)]
    one, two = (np.array(bilinear(np.array(ring), u, .375)) for u in (0., 1.))
    along = (two - one) / np.linalg.norm(two - one)
    normal = np.cross(two - one, bilinear(np.array(ring), 1., 1.) - np.array(bilinear(np.array(ring), 1., 0.)))
    for aside in (normal / np.linalg.norm(normal), along):
        model, start = GeometryModel(), two + gap * aside
        four_points(model, ring), beam(model, tuple(start.tolist()), tuple((start + 1.5 * along + tilt * normal).tolist()))
        survey = survey_intersections(model, operands(model), policy=POLICY)
        assert len(survey.contacts) == contacts
        assert survey.refused == () or gap == 2e-6                   # almost on the end of the line: it may be refused, not drawn


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("slopes, places, side", [((.883, .582, .019), (.34, .93, .91), .9101), ((.523, .392, .091, .02), (.29, .17, .72, .62), .6239)])
def test_a_line_that_leaves_the_flat_plate_just_before_its_end_is_cut(slopes, places, side, turned):
    """The line ends on the edge of the patch, and is outside the flat plate just before: it was drawn up to 9 mm outside, because a cut at
    the last end of a curve was lost. Turned around, that end is the first, and it was right."""
    from anygeometry.nurbs import NurbsSurface
    model, degree = GeometryModel(), len(slopes) - 1
    x = lambda i: 1 - i / degree if turned else i / degree
    net = tuple(((x(i), 0., -b * v), (x(i), 1., b * (1 - v))) for i, (b, v) in enumerate(zip(slopes, places)))
    ends = lambda degree: (0.,) * (degree + 1) + (1.,) * (degree + 1)
    first = patch_face(model, NurbsSurface(degree, 1, ends(degree), ends(1), net))
    other = four_points(model, [(-.5, -.5, 0.), (1.5, -.5, 0.), (1.5, side, 0.), (-.5, side, 0.)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    lines = loose_curves(survey, first, other)
    assert survey.refused == () and len(lines) == 2
    assert all(np.max(line.evaluate(np.linspace(0., 1., 201))[:, 1]) < side + 1e-9 for line in lines)


def test_the_points_of_an_outline_are_compared_near_the_plate():
    """The numbers of a review: 7.1107e-11 beside the stated surface, and 7.1074e-11 allowed; the rounding at 5 km took 3e-13 away."""
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.survey_crossings import sides_offset
    far = 5000.; r = np.spacing(far)
    a = np.array([far, far, 0.]); b = a + (1., .375, 0.); c, d = b + (0., 1., 0.), a + (0., 1., 0.)
    model = GeometryModel()
    v = model.add_points([tuple(point.tolist()) for point in (a, (a + b) / 2 + (4 * r, -82 * r, 0.), b, c, d)])
    surface = ag.CoonsSurface([a, b], [b, c], [d, c], [a, d])
    face = model.add_face([model.add_line(v[i], v[(i + 1) % 5]) for i in range(5)], surface=surface)
    assert sides_offset(MaterialDomain.from_model(model, face), surface) >= 7.11074e-11
    a, b, c, d = np.array([(-1., -1., 0.), (1., -1., 0.), (1., 1., 0.), (-1., 1., 0.)])           # 65 units, rounded to the 64 allowed
    model, surface = GeometryModel(), ag.CoonsSurface([a, b], [b, c], [d, c], [a, d])
    v = model.add_points([tuple(point.tolist()) for point in (a, b, np.array((1. + 65 * np.spacing(1.), 0., 0.)), c, d)])
    face = model.add_face([model.add_line(v[i], v[(i + 1) % 5]) for i in range(5)], surface=surface)
    assert sides_offset(MaterialDomain.from_model(model, face), surface) > 2 ** -46


@pytest.mark.parametrize("patch", [False, True])
def test_a_line_that_leaves_at_a_small_angle_or_at_a_corner_is_drawn(patch):
    """The quick look at its ends leaves a doubt, and the calculation with the plate moved to both sides takes it away."""
    from anygeometry import survey_crossings
    from anygeometry.nurbs import NurbsSurface
    for low, high in ((-.01, .02), (0., .01), (.01, 0.)):  # where it is at two sides of the flat plate: it ends at the third, or a corner
        model = GeometryModel()
        corners = [(x, y, y - low - (high - low) * x + .1 * x * y) for x, y in ((0., 0.), (1., 0.), (1., 1.), (0., 1.))]
        a, b, c, d = corners
        first = patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), ((a, d), (b, c)))) if patch else (
            four_points(model, corners))
        other = plate(model, (0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
        tried, steady = [], survey_crossings._is_steady
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(survey_crossings, "_is_steady", lambda *given: tried.append(steady(*given)) or tried[-1])
            survey = survey_intersections(model, operands(model), policy=POLICY)
        assert survey.refused == () and len(loose_curves(survey, first, other)) >= 1 and len(tried) in (2, 8, 12) and all(tried), (low, high, tried)


def test_a_line_beside_a_side_or_a_fold_of_a_patch_is_drawn():
    """There the surface ends on one side of the line, or goes on with another slope. (Exactly on it the section is refused.)"""
    from anygeometry.nurbs import NurbsSurface
    for heights in ((-.25, -1e-6, .1), (-.25, 1e-6, .1), (-1e-7, .25, .5), (-.5, -.2, 1e-7)):
        for far in (0., 1000.):
            model = GeometryModel()
            first = patch_face(model, NurbsSurface(1, 1, (0., 0., .5, 1., 1.), (0., 0., 1., 1.), tuple(
                tuple((far + x, y, z) for y in (0., 1.)) for x, z in zip((0., .5, 1.), heights))))
            other = plate(model, (far - .5, -.5, 0.), (2., 0., 0.), (0., 2., 0.))
            survey = survey_intersections(model, operands(model), policy=POLICY)
            assert survey.refused == () and len(loose_curves(survey, first, other)) == 1, (heights, far)


def test_a_side_that_the_plan_has_is_in_the_survey_whatever_the_slope():
    """It is within the tolerance of the plate, although the surfaces cross .5 mm beside it: the survey has the lines of the plan."""
    model, far = GeometryModel(), 5000.
    four_points(model, [(far + x, y, y * (1e-8 + 1e-7 * x)) for x, y in ((0., 0.), (1., 0.), (1., 1.), (0., 1.))])
    ring = [(far + x, y, 0.) for x, y in ((-.1, -.1), (1.1, -.1), (1.1, 1.1), (-.1, 1.1))]
    v = model.add_points(ring)
    model.add_face([model.add_line(v[i], v[(i + 1) % 4]) for i in range(4)], surface=lifted(6e-11)(ring))
    plan, survey = (find(model, operands(model), policy=POLICY) for find in (plan_intersections, survey_intersections))
    assert [item.cells for item in survey.arrangements] == [item.cells for item in plan.arrangements] and survey.loose == ()


@pytest.mark.parametrize("height, places", [(1.5e-9, [-1, 1]), (1e-4, [-1, 1]), (0., [0]), (-5e-10, [0]), (-1e-5, [])])
def test_a_beam_over_the_middle_of_a_saddle_has_the_contacts_that_there_are(height, places):
    """The numbers of a review: a third contact was between two of them."""
    model = GeometryModel()
    four_points(model, [(x, y, .001 * x * y) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    beam(model, (-.9, -.9, height), (.9, .9, height))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and [item.position[0] for item in survey.contacts] == pytest.approx(
        [place * abs(height / .001) ** .5 for place in places], abs=1e-6)


def test_a_stated_plane_beside_a_plate_with_a_round_side_is_measured_exactly():
    model = GeometryModel()
    saddle_and_plate(model, .25, .01, 16385., True, surface=ag.Plane((0., 1.416e-10, 0.), (0., 0., 2.), (32768., -32768., 0.)))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.loose == () and len(survey.refused) == 1


def test_an_extreme_of_a_round_side_is_measured_from_the_exact_plane():
    """The numbers of a review: 1.0009e-10 and 1e-10 allowed, but .99e-10 from the rounded plane."""
    from anygeometry.arrangement_geometry import EllipticArc, LinePath
    from anygeometry.survey_crossings import _ExactPlane, _farthest
    from types import SimpleNamespace as Some
    far = 16385.
    plane = ag.Plane((0., 1.27e-10, 0.), (0., 0., 2.), (32768., -32768., 0.))
    arc = EllipticArc((far, -far, 0.), (1., -1., 0.), (0., -2. ** -36, 1.), 0., np.pi)
    corners = [(far + 1, -far - 1, 0.), (far, -far, -1.), (far - 1, -far + 1, 0.)]
    domain = Some(boundaries=[[Some(curve=curve) for curve in (arc, LinePath(corners[2], corners[1]), LinePath(corners[1], corners[0]))]])
    assert 1.0008e-10 < _farthest(domain, _ExactPlane.of(plane)) < 1.001e-10


def test_an_ordinary_saddle_through_its_middle_is_drawn():
    """Its two lines cross where the slope is zero: that is no reason to refuse it, near the origin or a kilometre away. (The section of
    a patch is refused at such a point: it is 1 mm beside it.)"""
    from anygeometry.nurbs import NurbsSurface
    for warp in (.02, .5):
        for far in (0., 1000.):
            for patch in (False, True):
                model = GeometryModel()
                at = [[(far + x, far + y, far + warp * (x - .5) * (y - .5)) for y in (0., 1.)] for x in (0., 1.)]
                first = patch_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(map(tuple, at)))) if patch else (
                    four_points(model, [at[0][0], at[1][0], at[1][1], at[0][1]]))
                other = plate(model, (far - .5, far - .5, far + .001 * patch), (2., 0., 0.), (0., 2., 0.))
                survey = survey_intersections(model, operands(model), policy=POLICY)
                assert survey.refused == () and len(loose_curves(survey, first, other)) >= 2, (warp, far, patch)


def test_a_beam_that_almost_lies_in_a_warped_plate_is_refused():
    model, q, s = GeometryModel(), 2. ** -41, 2. ** -16
    first = four_points(model, [(4096. + x, y, s * (x - .5) * (y - .5)) for x, y in ((0., 0.), (1., 0.), (1., 1.), (0., 1.))])
    line = beam(model, (4095.5, .5 + 2. ** -20, q), (4097.5, .5 + 2. ** -20, q))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.contacts == () and [set(item.operands) for item in survey.refused] == [{("face", first), ("member", line)}]


def test_a_trim_that_the_vectors_of_its_plane_make_uncertain_is_named():
    """The numbers of a review: the model takes a place 3 mm beside the outline for inside, and a warped plate is there."""
    far, wide = 2. ** 44, 2. ** -10
    for q in (2. ** -38, 0.):
        model = GeometryModel()
        first = four_points(model, [((i - 2) * wide, y, z) for i, y, z in ((1, .88, -.01), (-1, .92, -.01), (1, .92, .01), (-1, .88, .01))])
        v = model.add_points([(.001 + x, y, 0.) for x, y in ((0., .05), (1., .05), (1., .95), (0., .95))])
        other = model.add_face([model.add_line(v[i], v[(i + 1) % 4]) for i in range(4)],
                               surface=ag.Plane((0., 0., q), (far, 0., 0.), (-far, 1., 0.)))
        survey = survey_intersections(model, operands(model), policy=POLICY)
        assert [set(item.operands) for item in survey.undecided] == [{("face", first), ("face", other)}]


def test_both_halves_of_the_argument_for_a_shared_edge_have_one_plane():
    """The numbers of a review: the vectors of the plane are almost parallel, and its rounded normal is another one."""
    a, e, k, far, x = 1 + 2. ** -26, 2. ** -36, 2. ** -17, 2. ** 18, .5 + 2. ** -10
    points = np.array([(0., 0., 0.), (a, -1., 0.), (a - (1.5 - .5 * x) * k, -1., 1.), (-(1. - .5 * x) * k, 0., 1.), (a, -1., e * far),
                       (0., 0., e * far)])
    model = GeometryModel(); v = model.add_points([tuple(point) for point in points.tolist()]); shared = model.add_line(v[0], v[1])
    A, B, C, D, *_ = points
    model.add_face([shared, model.add_line(v[1], v[2]), model.add_line(v[2], v[3]), model.add_line(v[3], v[0])],
                   surface=ag.CoonsSurface([A, B], [B, C], [D, C], [A, D]))
    model.add_face([shared, model.add_line(v[1], v[4]), model.add_line(v[4], v[5]), model.add_line(v[5], v[0])],
                   surface=ag.Plane(tuple(A), tuple(far * B), (far * (-1 - 2. ** -27), far * (1 - 2. ** -27), far * e)))
    assert model.validate_topology() == ()
    assert [len(item.operands) for item in survey_intersections(model, operands(model), policy=POLICY).undecided] == [2]


def test_no_part_of_a_stated_surface_is_out_of_its_box():
    """The numbers of a review: the gap at a corner is rounded twice; and a value is rounded where the surface is evaluated."""
    from fractions import Fraction
    from anygeometry.survey_crossings import coons_box
    h = 1e-10
    a, b, c, d = np.array([(h, 0., 0.), (h, 1., 0.), (h, 1., 1.), (h, 0., 1.)])
    assert Fraction(float(coons_box(ag.CoonsSurface([a, b], [b, c], [d, c], [(-1e-12, 0., 0.), d]))[0][0])) <= Fraction(-1e-12)
    a, b, c, d = np.array([(1., 0., 0.), (1., 1., 0.), (1., 1., 1.), (1., 0., 1.)])
    assert coons_box(ag.CoonsSurface([a, b], [b, c], [d, c], [a, d]))[0][0] <= 1 - 2. ** -52


def test_a_stated_surface_with_huge_numbers_is_somewhere_else_and_no_overflow():
    """A model refuses them already."""
    from anygeometry.survey_crossings import coons_box, stated_elsewhere, warped_offset
    a, b, c, d = np.array([(1., 1., 1.), (-1., 1., 1.), (-1., -1., 1.), (1., -1., 1.)]) * 1.7e308
    surface = object.__new__(ag.CoonsSurface)
    for name, side in (("bottom", (a, -a, b)), ("right", (b, c)), ("top", (d, c)), ("left", (a, d))):
        object.__setattr__(surface, name, np.array(side))
    off = warped_offset(np.array([a, b, c, d]), surface)
    assert stated_elsewhere(np.array([a, b, c, d]), off, 1e300, True)
    low, high = coons_box(surface)
    assert not np.any(low > -1.7e308) and not np.any(high < 1.7e308)


def test_an_ordinary_warped_plate_beside_a_flat_one_needs_no_name():
    """The allowance for rounding names nothing on a model of ordinary size and place."""
    for far, warp in ((0., .02), (150., .05), (1000., .5)):
        for sides in (False, True):
            model = GeometryModel()
            points = np.array([(0., 0., 0.), (5., 0., 0.), (5., 4., warp), (0., 4., 2 * warp)]) + far
            face = coons_plate(model, points, points) if sides else four_points(model, [tuple(q) for q in points.tolist()])
            face = 1 if face is None else face
            edge = model.faces[face].loop[0].edge; first, last = model.edges[edge].start, model.edges[edge].end
            more = model.add_points([tuple((np.array(at) + far).tolist()) for at in ((5., -4., 0.), (0., -4., 0.))])
            model.add_face([edge, model.add_line(last, more[0]), model.add_line(more[0], more[1]), model.add_line(more[1], first)],
                           surface=ag.Plane((far, far, far), (1., 0., 0.), (0., 1., 0.)))
            assert survey_intersections(model, operands(model), policy=POLICY).undecided == ()


def test_the_box_of_a_stated_surface_allows_for_rounding():
    """The numbers of a review: the point in the middle is a quarter of the last digit out of the samples."""
    from anygeometry.survey_crossings import coons_box
    far = 6e6; r = float(np.spacing(far))
    a, b, c, d = np.array([(far - r, 0., 0.), (far, 800., 0.), (far, 800., 800.), (far, 0., 800.)])
    assert coons_box(ag.CoonsSurface(np.linspace(a, b, 3), [b, c], [d, c], np.linspace(a, d, 3)))[1][0] > far


def test_two_warped_plates_of_which_one_has_another_stated_surface_have_the_same_margin():
    model = GeometryModel()
    points = np.array([(0., 0., 0.), (1., 0., 0.), (1., 1., .2), (0., 1., 0.)])
    coons_plate(model, points, points + (0., 0., 5e-9)); four_points(model, [tuple(q) for q in (points + (1 + 1e-7, 0., 0.)).tolist()])
    assert len(survey_intersections(model, operands(model), policy=POLICY).refused) == 1


def test_a_plate_with_another_stated_surface_far_away_is_not_named():
    model = GeometryModel(tolerance=ag.TolerancePolicy(surface_residual=1e-5))
    points, up = np.array([(0., 0., 0.), (1., 0., 0.), (1., 1., .2), (0., 1., 0.)]), (0., 0., 5e-6)
    coons_plate(model, points, points + up); coons_plate(model, points * (1, 1, 0) + (3., 0., 0.), points * (1, 1, 0) + (3., 0., 5e-6))
    plate(model, (0, 0, 2.), (1., 0, 0), (0, 1., 0)); upright_patch(model, 5., 0., 1.)
    ends = model.add_points([(.5, .5, 1.), (.5, .5, 1.5)]); model.add_member([model.add_line(*ends)])
    assert survey_intersections(model, operands(model), policy=POLICY).undecided == ()


def test_a_warped_plate_with_stated_sides_that_are_its_own_is_calculated_as_without():
    ring = np.array([(0., 0., 0.), (1., 0., .1), (1., 1., -.1), (0., 1., .2)])
    found = []
    for stated in (False, True):
        model = GeometryModel()
        coons_plate(model, ring, ring) if stated else four_points(model, ring)
        plate(model, (.2, .2, .05), (.5, 0, 0), (0, .5, 0))
        ends = model.add_points([(.4, .4, -1.), (.4, .4, 1.)])
        model.add_member([model.add_line(*ends)])
        survey = survey_intersections(model, operands(model), policy=POLICY)
        found.append(([curve.evaluate(.3).tolist() for curve in loose_curves(survey, 1, 2)], [c.position for c in survey.contacts],
                      len(survey.approximate), survey.refused))
    assert found[0] == found[1] and found[0][0] and found[0][1]


def test_a_point_that_is_nearer_to_another_side_of_a_slender_ellipse_can_still_be_near_an_arc():
    from anygeometry.survey_crossings import _Arc, _Outline
    side = (0, np.array([1., 0.]), np.array([0., .0005]), _Arc.of(np.zeros(2), np.diag([1., .0005]), 1., 0., np.pi / 2))
    assert _Outline._near_arc(np.array([[.99999, -1e-7]]), side, 3e-6)[1].all()


def off_a_flat_plate(points, height, outside):
    """How far places are from a level plate: up, and beside it as ``outside`` tells."""
    return float(np.max(np.hypot(points[:, 2] - height, outside(points))))


def test_a_line_goes_on_where_an_edge_curves_away_by_less_than_can_be_seen():
    """The rule for lines is their distance from both parts. An edge that rises 0.3 micrometres above the plate leaves 7 mm without
    a contact; the line goes on there, that close to both, and the pair is named (from a review)."""
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    model, knots = GeometryModel(), (0., 0., 1., 1.)
    surface = NurbsSurface(1, 1, (0., 0., .8, 1., 1.), knots, tuple(tuple((u, 0., v * (.02 if u < 1 else 1.)) for v in (0., 1.))
                                                                    for u in (0., .8, 1.)))
    edge = NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((.095, .01), (.1, .01006), (.105, .01)))
    first = patch_face(model, surface, ((0., 0.), (.08, 0.), (.095, .01), (.105, .01), (.12, 0.), (1., 0.), (1., .9), (0., .9)), {2: edge})
    height = .0002003
    other = four_points(model, [(x, y, height) for x, y in ((.035, -.1), (.165, -.1), (.165, .1), (.035, .1))])
    assert model.validate_topology() == ()
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert (("face", first), ("face", other)) in [item.operands for item in survey.undecided]
    side = surface.evaluate_many(np.array(edge.evaluate(np.linspace(0, 1, 2001)))[:, :2])
    for curve in loose_curves(survey, first, other):
        points = np.array(curve.evaluate(np.linspace(0, 1, 401)))
        assert off_a_flat_plate(points, height, lambda p: np.maximum(np.maximum(.035 - p[:, 0], p[:, 0] - .165), 0)) < 1e-9
        # the patch stands on y = 0; over its curved edge the nearest place of it is on that edge
        above = np.array([np.min(np.linalg.norm(side - p, axis=1)) for p in points if .095 < p[0] < .105])
        assert np.max(np.abs(points[:, 1])) < 1e-9 and np.max(above) < 1e-6


@pytest.mark.parametrize("offset", [0., 6e-11, -6e-11])
def test_a_stated_plane_beside_its_outline_moves_a_line_only_where_both_plates_are(offset):
    """The two plates are within 0.1 micrometres of each other everywhere: 6e-11 of height move their crossing by 0.6 mm."""
    from anygeometry.nurbs import NurbsSurface
    model, knots, slope = GeometryModel(), (0., 0., 1., 1.), 1e-7
    first = patch_face(model, NurbsSurface(1, 1, knots, knots, tuple(tuple((5000. + x, y, slope * (y - .5)) for y in (0., 1.)) for x in (0., 1.))))
    vertices = model.add_points([(5000. + x, y, 0.) for x, y in ((.1, .1), (.9, .1), (.9, .9), (.1, .9))])
    other = model.add_face([model.add_line(vertices[i], vertices[(i + 1) % 4]) for i in range(4)],
                           surface=ag.Plane((5000., 0., offset), (1., 0., 0.), (0., 1., 0.)))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert (("face", first), ("face", other)) in [item.operands for item in survey.undecided]
    for curve in loose_curves(survey, first, other):
        points = np.array(curve.evaluate(np.linspace(0, 1, 401)))
        assert np.all((points[:, 0] >= 5000.1 - 1e-9) & (points[:, 0] <= 5000.9 + 1e-9) & (points[:, 1] >= .1) & (points[:, 1] <= .9))
        assert np.max(np.abs(points[:, 2])) < 1e-9 and np.max(np.abs(points[:, 2] - slope * (points[:, 1] - .5))) < 1e-9


@pytest.mark.parametrize("low, high", [(6e-6, 17e-6), (6e-6, 90e-6), (-.03, .03), (-.03, 2e-3)])
def test_a_line_crosses_only_a_slot_that_is_too_narrow_to_be_seen(low, high):
    """A slot of 11 or 84 micrometres in a plate of 0.8 m may be crossed, one of centimetres never."""
    model = GeometryModel()
    ring = np.array([(5000. + x, y, (y - .5) * (3.2e-6 + 1e-7 * x)) for x, y in ((0., 0.), (1., 0.), (1., 1.), (0., 1.))])
    stated = ring.copy()
    stated[[1, 2], 2] -= 6e-11
    first = coons_plate(model, ring, stated)
    vertices = model.add_points([(5000. + x, y, 0.) for x, y in ((.1, .1), (.9, .1), (.9, .5 + low), (.4, .5 + low), (.4, .5 + high),
                                                                 (.9, .5 + high), (.9, .9), (.1, .9))])
    other = model.add_face([model.add_line(vertices[i], vertices[(i + 1) % 8]) for i in range(8)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert (("face", first), ("face", other)) in [item.operands for item in survey.undecided]

    def in_the_slot(points):
        x, y = points[:, 0] - 5000.4, points[:, 1] - .5
        return np.maximum(np.minimum(np.minimum(y - low, high - y), x), 0)
    found = loose_curves(survey, first, other)
    for curve in found:
        points = np.array(curve.evaluate(np.linspace(0, 1, 401)))
        assert off_a_flat_plate(points, 0., in_the_slot) < 1e-4
        assert np.max(np.abs(points[:, 2] - (points[:, 1] - .5) * (3.2e-6 + 1e-7 * (points[:, 0] - 5000.)))) < 1e-9
    if high - low > 1e-3:
        assert found and max(curve.evaluate(t)[0] for curve in found for t in (0., 1.)) <= 5000.4 + 1e-4


@pytest.mark.parametrize("part", [1e-1, 1e-2, 5e-4])
def test_a_small_face_of_a_large_patch_is_drawn_as_exactly_as_a_large_one(part):
    """The distance that a line may be off is a part of the size of the face, not of the patch it is cut out of."""
    from anygeometry.nurbs import NurbsCurve, NurbsSurface
    model, knots = GeometryModel(), (0., 0., 1., 1.)
    patch = NurbsSurface(1, 1, knots, knots, tuple(tuple((x, y, .5 * (x - .43)) for y in (0., 1.)) for x in (0., 1.)))
    low, high = (.43 - .37 * part, .5 - part / 2), (.43 + .63 * part, .5 + part / 2)
    sides = {0: NurbsCurve(2, (0., 0., 0., 1., 1., 1.), (low, (.43, low[1] - .4 * part), (high[0], low[1]))),
             2: NurbsCurve(2, (0., 0., 0., 1., 1., 1.), (high, (.43 + .1 * part, high[1] + .7 * part), (low[0], high[1])))}
    first = patch_face(model, patch, (low, (high[0], low[1]), high, (low[0], high[1])), sides)
    other = four_points(model, [(x, y, 0.) for x, y in ((-1., -1.), (2., -1.), (2., 2.), (-1., 2.))])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and named(survey) == [(("face", first), ("face", other))]
    (curve,) = loose_curves(survey, first, other)
    found, ends = sorted(np.array(curve.evaluate(np.array((0., 1.))))[:, 1]), []
    for side in sides.values():                  # where the side is at x = .43, by halving
        start, end = (0., 1.) if side.evaluate(0.)[0] < .43 else (1., 0.)
        for _ in range(60):
            middle = (start + end) / 2
            start, end = (middle, end) if side.evaluate(middle)[0] < .43 else (start, middle)
        ends.append(side.evaluate(start)[1])
    assert found == pytest.approx(sorted(ends), abs=2e-6 * part + 2e-9)


def valley(degree, knots, heights):
    """A patch over x = 0..2 and y = 0..1 whose crossing with z = 0 has a dip that is much narrower than its length."""
    from anygeometry.nurbs import NurbsSurface
    last = len(heights) - 1
    return NurbsSurface(degree, 1, knots, (0., 0., 1., 1.), tuple(((2. * i / last, 0., low), (2. * i / last, 1., high))
                                                               for i, (low, high) in enumerate(heights)))


VALLEYS = [(2, (0., 0., 0., .5, .5, 1., 1., 1.), [(-.075, .425), (-.012, .088), (-.00004, .00036), (-.0016, .0184), (-.11, .89)]),
           (2, (0., 0., 0., 1., 1., 1.), [(-.00004, .00036), (-.0016, .0184), (-.11, .89)])]


@pytest.mark.parametrize("degree, knots, heights", VALLEYS)
@pytest.mark.parametrize("of_the_patch", [False, True])
@pytest.mark.parametrize("edge", [.097, .0925, .11, .05])
def test_a_line_does_not_leave_a_plate_between_the_places_where_it_is_looked_at(degree, knots, heights, of_the_patch, edge):
    """The dip is 8 mm deep and a hundredth of the line long: the samples, and the nine places of the last check, all missed it (from
    a review). The side is that of the flat plate, or one of the patch."""
    model, surface = GeometryModel(), valley(degree, knots, heights)
    first = patch_face(model, surface, ((0., edge), (1., edge), (1., 1.), (0., 1.))) if of_the_patch else patch_face(model, surface)
    other = plate(model, (-.2, -.5 if of_the_patch else edge, 0.), (2.4, 0., 0.), (0., 2., 0.))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert (("face", first), ("face", other)) in [item.operands for item in survey.undecided]
    x = np.linspace(0, 1, 5001)
    low, high = (np.asarray(surface.evaluate_many(np.stack((x, np.full(len(x), v)), axis=1)))[:, 2] for v in (0., 1.))
    y = -low / (high - low)                      # the patch is straight in y
    drawn = []
    for curve in loose_curves(survey, first, other):
        points = np.array(curve.evaluate(np.linspace(0, 1, 401)))
        assert np.min(points[:, 1]) > edge - 2e-4 and np.max(np.abs(points[:, 2])) < 1e-9
        drawn.append((np.min(points[:, 0]), np.max(points[:, 0])))
    if not survey.refused:
        inside = 2 * x[(y > edge + 1e-3) & (x > 1e-3) & (x < 1 - 1e-3)]          # nothing is left out either
        assert all(any(start - 1e-4 <= place <= end + 1e-4 for start, end in drawn) for place in inside[::5])


@pytest.mark.parametrize("ends", [(0., 1.), (.1, .9), (.9, .1), (1., 0.)])
def test_a_patch_with_a_part_of_its_parameters_is_as_good_as_a_whole_one(ends):
    from anygeometry.nurbs import NurbsSurface
    model, knots = GeometryModel(), (0., 0., 1., 1.)
    first = patch_face(model, NurbsSurface(1, 1, knots, knots, (((0., 0., -.5), (0., 0., .5)), ((1., 0., -.5), (1., 0., .5))), u_range=ends))
    other = plate(model, (-.1, -.1, 0.), (1.2, 0., 0.), (0., .2, 0.))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.refused == () and named(survey) == [(("face", first), ("face", other))]
    (curve,) = loose_curves(survey, first, other)
    assert sorted(curve.evaluate(np.array((0., 1.)))[:, 0]) == pytest.approx(sorted(ends), abs=1e-9)


def test_the_bound_for_the_bend_of_a_section_is_never_less_than_its_bend():
    """Also with uneven weights and knots, far from the origin, and for a part of the parameters; and it is not much more."""
    from anygeometry.nurbs import NurbsSurface
    from anygeometry.support_curves import PlaneNurbsCurve
    from anygeometry.survey_crossings import _Bends
    rng, ratios = np.random.default_rng(5), []
    for number in range(40):
        p, q, far = int(rng.integers(1, 5)), int(rng.integers(1, 4)), 1000. * (number % 3 == 0)
        knots = [(0.,) * (d + 1) + tuple(sorted(rng.uniform(.1, .9, number % 2).tolist())) + (1.,) * (d + 1) for d in (p, q)]
        x, y = np.meshgrid(*(np.linspace(0, 1, len(k) - d - 1) for k, d in zip(knots, (p, q))), indexing="ij")
        turn, weights = rng.uniform(0, 7), 10 ** rng.uniform(-1, 1, x.shape)
        z = .6 * (np.cos(turn) * (x - .5) + np.sin(turn) * (y - .5)) + .05 * rng.uniform(-1, 1, x.shape)
        surface = NurbsSurface(p, q, *knots, tuple(tuple(map(tuple, row)) for row in np.stack((x + far, y, z), axis=-1).tolist()),
                               weights=tuple(map(tuple, weights.tolist())) if number % 4 else None, u_range=((0., 1.), (.9, .2))[number % 5 == 0])
        curve = PlaneNurbsCurve.from_plane(ag.Plane((far, 0., 0.), (1., 0., 0.), (0., 1., 0.)), surface)
        arcs, wide = len(curve._arcs()), .5 ** int(rng.integers(1, 7))
        first = (int(rng.integers(arcs)) + wide * int(rng.integers(round(1 / wide)))) / arcs
        at, fine = np.linspace(first, first + wide / arcs, 5)[None], np.linspace(first, first + wide / arcs, 65)
        lengths = lambda chart: np.asarray(chart) * (3., 5.)
        bounds, chart = _Bends(lengths, surface).of(curve, at, curve.chart(at[0])[None])[:, 0], curve.chart(fine)
        for bound, places in zip(bounds, (surface.evaluate_many(chart), lengths(chart))):
            corners = places[::16]
            chords = np.concatenate([a + np.linspace(0, 1, 16, endpoint=False)[:, None] * (b - a) for a, b in zip(corners, corners[1:])])
            true = np.max(np.linalg.norm(places[:-1] - chords, axis=1))
            assert true <= bound * (1 + 1e-6) + 1e-12 * max(1., far)
            ratios.append(bound / max(true, 1e-9))
    assert np.median(ratios) < 10


@pytest.mark.parametrize("of_the_patch", [False, True])
@pytest.mark.parametrize("turned", [False, True])
def test_a_line_that_goes_flat_through_a_side_leaves_the_plate(of_the_patch, turned):
    """Around each crossing it is on the side, within the tolerance, for longer than a sampled piece, and changes sides there. It was drawn on,
    up to 4 mm outside (from a review)."""
    from anygeometry.nurbs import NurbsSurface
    knots, line = (0.,) * 4 + tuple(i / 5 for i in range(1, 5) for _ in range(3)) + (1.,) * 4, (0., 0., 1., 1.)
    net = tuple(((i / 15, -.5, -.5 - y), (i / 15, .5, .5 - y)) for i, y in enumerate([.256, -.064, .016, -.004, .016, -.064, .256] + [.256] * 9))
    chart = ((0., .5), (1., .5), (1., 1.), (0., 1.)) if of_the_patch else ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    surface = NurbsSurface(1, 3, line, knots, tuple(zip(*net))) if turned else NurbsSurface(3, 1, knots, line, net)
    model = GeometryModel()
    first = patch_face(model, surface, tuple(place[::-1] for place in chart[::-1]) if turned else chart)
    other = plate(model, (-.1, -.2 if of_the_patch else 0., 0.), (1.2, 0., 0.), (0., .9, 0.))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert named(survey) == [(("face", first), ("face", other))]
    drawn = [np.array(curve.evaluate(np.linspace(0, 1, 401))) for curve in loose_curves(survey, first, other)]
    assert all(np.min(points[:, 1]) > -2e-6 for points in drawn)
    if not survey.refused:                       # the crossings are at .16 and .24, where the line is on the side for a while
        assert sorted(end for points in drawn for end in (points[0, 0], points[-1, 0])) == pytest.approx([0, .16, .24, 1], abs=2e-3)


def test_a_section_in_a_sliver_of_the_parameters_is_not_drawn_beyond_a_side():
    """The section takes 3e-14 of one parameter: the bound for its bend was a hundredth of what it had to be (from a review)."""
    from anygeometry.nurbs import NurbsSurface
    tiny = 2. ** -44
    net = tuple(tuple((j / 5, h + i / 2, (0., .5, .25)[i] - tiny * (1 + j / 5))
                      for j, h in enumerate((0., .005859375, -.037109375, .14453125, -.42578125, 1.025390625))) for i in range(3))
    model = GeometryModel()
    first = patch_face(model, NurbsSurface(2, 5, (0.,) * 3 + (1.,) * 3, (0.,) * 6 + (1.,) * 6, net))
    other = plate(model, (-.1, -.00005, 0.), (1.2, 0., 0.), (0., 1.3, 0.))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert named(survey) == [(("face", first), ("face", other))]
    for curve in loose_curves(survey, first, other):
        assert np.min(curve.evaluate(np.linspace(0, 1, 401))[:, 1]) > -.00005 - 1e-4


def test_a_chain_of_places_that_goes_through_a_side_does_not_pass_it():
    from anygeometry.survey_crossings import _Outline
    corners = np.array([(.4, -1), (.6, -1), (.6, 1), (.4, 1)])
    outline = _Outline([(0, one, two, None) for one, two in zip(corners, np.roll(corners, -1, axis=0))], 1e-9)
    points = np.stack((np.arange(5.), np.zeros(5)), axis=1)
    assert not outline.passes(points, .1) and outline.passes(points + (.7, 0), .05) and outline.passes(points + (0, 1.2), .1)


@pytest.mark.parametrize("seed", range(4))
def test_flat_crossings_touches_and_stretches_along_a_side_are_cut_right(seed):
    """Curves y = a (x - r1)^k1 (x - r2)^k2 .., also a hair above or below, along a side of a plate with or without a notch, turned. Between two
    cuts a curve is inside or outside as a whole, but for much less than the eye sees."""
    from anygeometry.survey_crossings import _Outline, _sampled_cuts
    rng, near = np.random.default_rng(seed), 1.5e-4
    for _ in range(60):
        roots = rng.uniform(.05, .95, int(rng.integers(1, 4)))
        height = np.poly1d(10 ** rng.uniform(-1, 1.5) * rng.choice([-1, 1]) * np.poly(np.repeat(roots, rng.choice([1, 2, 3, 3, 4, 5], len(roots)))))
        height = height + rng.choice([0., 0., 1e-10, -1e-10, 3e-9, -3e-9, 1e-6, -1e-6])
        low, high = sorted(rng.uniform(.1, .9, 2))
        depth, angle = rng.uniform(.01, .4) * rng.choice([-1, 0, 1]), rng.uniform(0, 6.3) * rng.integers(2)
        turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        corners = np.array([(-.2, 0), (low, 0), (low, depth), (high, depth), (high, 0), (1.2, 0), (1.2, 2), (-.2, 2)])
        corners = corners if depth else corners[[0, 5, 6, 7]]
        outline = _Outline([(0, one, two, None) for one, two in zip(corners @ turn, np.roll(corners, -1, axis=0) @ turn)], 1e-9)
        curve = lambda at: np.stack((at, height(at)), axis=-1) @ turn

        def bends(at):
            inner = at[:, :1] + (at[:, 4:] - at[:, :1]) * np.linspace(0, 1, 17)
            return (1.2 * np.max(np.abs(np.polyder(height, 2)(inner)), axis=1) * ((at[:, 4] - at[:, 0]) / 4) ** 2 / 8,)
        cuts = _sampled_cuts(lambda at: ((curve(at), outline),), bends, 2 * int(rng.integers(1, 4)), near / 100, near / 4, lambda: None)
        cuts = np.unique(np.concatenate(((0., 1.), cuts)))
        held = outline.holds(curve((cuts[1:] + cuts[:-1]) / 2))
        at = np.linspace(0, 1, 3001)
        shown = held[np.clip(np.searchsorted(cuts, at, "right") - 1, 0, len(held) - 1)]
        floor = np.where((at > low) & (at < high), depth, 0.)
        beside = np.minimum(np.abs(at - low), np.abs(at - high))              # of the sides of the notch
        off = np.minimum(np.minimum(np.abs(height(at) - floor), np.abs(height(at) - 2)), np.where(depth, beside, 1.))
        assert not np.any((shown != ((height(at) >= floor) & (height(at) <= 2))) & (off > near))


@pytest.mark.parametrize("middle", [.5, .4375, .3])
def test_a_part_outside_that_touches_a_side_in_its_middle_is_not_inside(middle):
    """y = 30 (x - m)^2 ((x - m)^2 - h^2): outside between m - h and m + h, and on the side at m. One place decided for the whole part."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.survey_crossings import _Outline, _split
    corners = np.array([(-1, 0), (2, 0), (2, 9), (-1, 9)], dtype=float)
    outline = _Outline([(0, one, two, None) for one, two in zip(corners, np.roll(corners, -1, axis=0))], 1e-9)
    height = lambda at: 30 * (at - middle) ** 2 * ((at - middle) ** 2 - .04)
    line = LinePath((0., 0., 0.), (1., 0., 0.))
    parts = _split(line, np.array([middle - .2, middle + .2]), lambda at: outline.sees(np.stack((at, height(at)), axis=1)), 1e-9)
    assert [part.evaluate(np.array((0., 1.)))[:, 0].tolist() for part, *_ in parts] == [
        pytest.approx(ends) for ends in ((0, middle - .2), (middle + .2, 1))]


@pytest.mark.parametrize("gap", [5e-10, 1e-10, 9e-10, 0., 2e-9, 1e-6, -1e-10])
@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("of_the_patch", [False, True])
def test_a_corrugated_face_whose_crests_touch_a_side_is_not_drawn_outside(gap, smooth, of_the_patch):
    """Each place that decided was on a crest, within the tolerance of the side, and the line went 4 mm outside between them (from a review)."""
    from anygeometry.nurbs import NurbsSurface
    waves = [0., 0., -.002, -.004, -.004, -.004, -.002, 0.] * 8 + [0.] if smooth else [0., -.008] * 8 + [0.]
    spans, line = (len(waves) - 1) // 2, (0., 0., 1., 1.)
    knots = (0.,) * 3 + tuple(i / spans for i in range(1, spans) for _ in range(2)) + (1.,) * 3
    model, last = GeometryModel(), len(waves) - 1
    if of_the_patch:
        net = tuple(((i / last, -.5, -.5 - y), (i / last, .5, .5 - y)) for i, y in enumerate(waves))
        edge = .5 + gap
        first = patch_face(model, NurbsSurface(2, 1, knots, line, net), ((0., edge), (1., edge), (1., 1.), (0., 1.)))
        other = plate(model, (-.1, -.1, 0.), (1.2, 0., 0.), (0., 1., 0.))
    else:
        net = tuple(((i / last, y, -.5), (i / last, y, .5)) for i, y in enumerate(waves))
        first = patch_face(model, NurbsSurface(2, 1, knots, line, net))
        other = plate(model, (-.1, gap, 0.), (1.2, 0., 0.), (0., 1. - gap, 0.))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert named(survey) == [(("face", first), ("face", other))]
    curves = loose_curves(survey, first, other)
    for curve in curves:
        assert np.min(curve.evaluate(np.linspace(0, 1, 961 // len(curves)))[:, 1]) > -1.5e-4


@pytest.mark.parametrize("crests", [1, 3, 7])
@pytest.mark.parametrize("gap", [5e-10, 0., -5e-10])
def test_the_line_of_a_warped_plate_does_not_cross_a_scalloped_notch(crests, gap):
    """The crests of its round sides touch the line where it was looked at (from a review)."""
    model = GeometryModel()
    first = four_points(model, [(0, -.1, -.5), (1, .1, -.5), (1, -.1, .5), (0, .1, .5)])
    count, low, step = crests + 1, .0125, .1 / (crests + 1)
    depth = -.004 - gap
    corners = [(low, depth, 0.)] + [(low + (i + .5) * step, depth, 0.) for i in range(count)] + [
        (low + .1, depth, 0.), (low + .1, .1, 0.), (1.1, .1, 0.), (1.1, -.5, 0.), (-.1, -.5, 0.), (-.1, .1, 0.), (low, .1, 0.)]
    points = model.add_points(corners)
    tops = model.add_points([(low + i * step, -gap, 0.) for i in range(1, count)])
    other = in_plane(model, [model.add_arc(points[i], tops[i - 1], points[i + 1]) if 1 <= i < count
                             else model.add_line(points[i], points[(i + 1) % len(points)]) for i in range(len(points))])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert named(survey) == [(("face", first), ("face", other))]
    for curve in loose_curves(survey, first, other):
        x = curve.evaluate(np.linspace(0, 1, 4001))[:, 0]
        inside = x[(x > low + 2e-4) & (x < low + .1 - 2e-4)]
        beside = np.min(np.abs(inside[:, None] - (low + step * np.arange(count + 1))), axis=1)
        assert not np.any(beside > .3 * step)


@pytest.mark.parametrize("spans", [100, 101, 400])
def test_a_face_with_many_knots_has_its_line(spans):
    from anygeometry.nurbs import NurbsSurface
    model = GeometryModel()
    net = tuple(((i / spans, .3, -.5), (i / spans, .4, .5)) for i in range(spans + 1))
    first = patch_face(model, NurbsSurface(1, 1, (0.,) + tuple(i / spans for i in range(spans + 1)) + (1.,), (0., 0., 1., 1.), net))
    other = plate(model, (-.1, 0., 0.), (1.2, 0., 0.), (0., 1., 0.))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert not survey.refused
    ends = np.array([curve.evaluate(np.array((0., 1.)))[:, 0] for curve in loose_curves(survey, first, other)])
    assert (ends.min(), ends.max()) == (pytest.approx(0, abs=1e-9), pytest.approx(1))


def test_the_bound_for_the_bend_of_a_section_counts_what_cancels():
    """The height is (u - 1/2)^2 + b (v - 1/2) with b = 2^-52: the control points of a part of it are small, not their rounding (from a review)."""
    from anygeometry.nurbs import NurbsSurface
    from anygeometry.support_curves import PlaneNurbsCurve
    from anygeometry.survey_crossings import _Bends
    slope, ends = 2. ** -52, (0., 0., 1., 1.)
    net = tuple(tuple((i / 2, v, z + slope * (v - .5)) for v in (0., 1.)) for i, z in enumerate((.25, -.25, .25)))
    surface = NurbsSurface(2, 1, (0.,) * 3 + (1.,) * 3, ends, net)
    curve = PlaneNurbsCurve.from_plane(ag.Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), surface)
    at = np.linspace(.5, .625, 5)[None]
    places = curve.chart(np.linspace(.5, .53125, 33))
    space = surface.evaluate_many(places)
    away = np.max(np.linalg.norm(space - np.linspace(space[0], space[-1], 33), axis=1))
    assert _Bends(np.asarray, surface).of(curve, at, curve.chart(at[0])[None])[0, 0] >= away


@pytest.mark.parametrize("hole", [False, True])
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("backwards", [False, True])
def test_what_is_shown_is_proved_to_be_near_the_plate_from_end_to_end(hole, mirrored, backwards):
    """A curve that winds around a round side, at the radius 1 + high sin(k t): shown if it goes out by less than the room, not if by more."""
    import math
    from anygeometry.survey_crossings import _Arc, _Outline, _stays
    room, frame = 1e-3, np.diag([1., -1. if mirrored else 1.])
    turns = .3 + np.linspace(0, math.tau, 5)[::-1 if backwards else 1]
    place = lambda angle: frame @ (math.cos(angle), math.sin(angle))
    sense = -1. if mirrored != backwards else 1.
    corners = np.array([(-3, -3), (3, -3), (3, 3), (-3, 3)], dtype=float)
    around = [(0, one, two, None) for one, two in zip(corners, np.roll(corners, -1, axis=0))] if hole else []
    outline = _Outline(around + [(int(hole), place(one), place(two), _Arc.of(np.zeros(2), frame, sense, one, two))
                                 for one, two in zip(turns, turns[1:])], 1e-9)
    for waves in (1, 5, 9):
        for high, shown in ((0., True), (.7, True), (-.7, True), (1.3, False), (-1.3, False), (40., False)):
            high = high * room
            radius = lambda at: 1 + high * np.sin(math.pi * waves * at)
            places = lambda at: ((radius(at)[:, None] * np.stack((np.cos(3 * at), np.sin(3 * at)), axis=1), outline),)
            bend = abs(high) * ((math.pi * waves) ** 2 + 6 * math.pi * waves) + 9 * (1 + abs(high))
            bends = lambda at: (bend * ((at[:, 4] - at[:, 0]) / 4) ** 2 / 8,)
            inward = waves == 1 and (high > 0) == hole               # one wave to the inside of the plate
            assert _stays(places, bends, 2, 0., 1., (room,), lambda: None) == (shown or inward)


@pytest.fixture
def any_spread(monkeypatch):
    """Without the limit for the sizes in a patch: what it refuses is calculated right as far as we know."""
    monkeypatch.setattr("anygeometry.survey_crossings.SPREAD", np.inf)


@pytest.mark.parametrize("start", [0., 1000., 2. ** 45, -2. ** 45])
@pytest.mark.parametrize("turned", [False, True])
def test_the_knots_of_a_face_can_be_far_from_zero(start, turned, any_spread):
    """The place in a box of the parameters was lost in the size of the knots: the line went on 1.8e-4 of the size outside (from a review)."""
    from anygeometry.nurbs import NurbsSurface
    model, knots, line = GeometryModel(), (0.,) * 8 + (1.,) * 8, (start, start, start + 1, start + 1)
    net = tuple(((i / 7, 0., -1 / 512), (i / 7, 64., 511 / 512 + y / 1024)) for i, y in enumerate((0, 45, -190, 444, -654, 525, 0, 0)))
    chart = ((0., 0.), (1., 0.), (1., 1 / 128), (0., 1 / 128))
    first = patch_face(model, NurbsSurface(1, 7, line, knots, tuple(zip(*net))) if turned else NurbsSurface(7, 1, knots, line, net),
                       tuple(place[::-1] for place in chart[::-1]) if turned else chart)
    other = plate(model, (-.1, 0., 0.), (1.2, 0., 0.), (0., .12502, 0.))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    curves = loose_curves(survey, first, other)
    assert len(curves) == 3 and not survey.refused
    assert max(np.max(curve.evaluate(np.linspace(0, 1, 201))[:, 1]) for curve in curves) < .12502 + 1.2e-4


def test_a_long_proof_needs_little_memory():
    import tracemalloc
    from anygeometry.survey_crossings import _Outline
    angles = np.linspace(0, 2 * np.pi, 2001)
    points = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    outline = _Outline([(0, one, two, None) for one, two in zip(points, points[1:])], 1e-9)
    pieces = np.stack((np.linspace(-.9, .9, 1000)[:, None] + np.linspace(0, .001, 5), np.zeros((1000, 5))), axis=2)
    tracemalloc.start()
    stays = outline.stays(pieces, np.full(1000, 1e-9), 1e-4)
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.all(stays == 1) and most < 1e8


@pytest.mark.parametrize("far", [-1., -1e7, -1e12])
@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("last", [False, True])
def test_a_huge_part_of_a_patch_outside_its_face_hides_nothing(far, turned, last, any_spread):
    """The lengths of the parameters were summed up over it: beside 1e13, the distance of a line from the trim was lost (from a review)."""
    from anygeometry.nurbs import NurbsSurface
    model, knots, line = GeometryModel(), (0., 0., .5, 1., 1.), (0., 0., 1., 1.)
    rows, light = [((x, 0., 0.), (x, 0., 1.)) for x in (far, 0., 1.)], [(2e-6, 2e-6), (1., 1.), (1., 1.)]
    low, high = (.625, 1.) if not last else (0., .375)
    if last:
        rows, light = rows[::-1], light[::-1]
    net, weights = tuple(rows), tuple(light)
    chart = ((low, 0.), (high, 0.), (high, 1.), (low, 1.))
    first = patch_face(model, NurbsSurface(1, 1, line, knots, tuple(zip(*net)), weights=tuple(zip(*weights))) if turned else NurbsSurface(
        1, 1, knots, line, net, weights=weights), tuple(place[::-1] for place in chart[::-1]) if turned else chart)
    beside = plate(model, (.249525, -1., .25), (0., 2., 0.), (.00025, 0., .5))
    across = plate(model, (.24, -1., .3), (0., 2., 0.), (.5, 0., .1))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert not loose_curves(survey, first, beside)
    curves = loose_curves(survey, first, across)
    assert all(curve.evaluate(np.linspace(0, 1, 9))[:, 0].min() > .25 - 1.3e-4 for curve in curves)
    assert curves or (("face", first), ("face", across)) in [item.operands for item in survey.refused]


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("backwards", [False, True])
def test_a_span_beside_a_huge_one_keeps_its_length(turned, backwards, any_spread):
    """The face is in the last two of three spans; the middle one had no length left beside the first (from a review)."""
    from anygeometry.nurbs import NurbsSurface
    model, knots, line = GeometryModel(), (0., 0., .25, .75, 1., 1.), (0., 0., 1., 1.)
    net = tuple(((x, 0., 0.), (x, 0., .01)) for x in (-1e5, 0., 1e-5, 5e-5))
    weights = ((2e-6, 2e-6), (1., 1.), (1., 1.), (1., 1.))
    chart = ((.65, 0.), (1., 0.), (1., 1.), (.65, 1.))
    if backwards:
        net, weights, chart = net[::-1], weights[::-1], tuple((1 - u, v) for u, v in chart[::-1])
        knots = tuple(1 - at for at in knots[::-1])
    first = patch_face(model, NurbsSurface(1, 1, line, knots, tuple(zip(*net)), weights=tuple(zip(*weights))) if turned else NurbsSurface(
        1, 1, knots, line, net, weights=weights), tuple(place[::-1] for place in chart[::-1]) if turned else chart)
    beside, across = (plate(model, (x, -.01, .0025), (0., .02, 0.), (0., 0., .005)) for x in (1e-6, 2e-5))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert not survey.refused and not loose_curves(survey, first, beside)
    curve, = loose_curves(survey, first, across)
    assert sorted(curve.evaluate(np.array((0., 1.)))[:, 2]) == pytest.approx([.0025, .0075])


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("backwards", [False, True])
def test_a_span_that_goes_on_far_outside_the_used_parameters_hides_no_side(turned, backwards, any_spread):
    """Near the end of a span of 2e12, a place between its knots was the difference of two large numbers, on the wrong side (from a review)."""
    from anygeometry.nurbs import NurbsSurface
    model, knots, line = GeometryModel(), (-2.35e12, -2.35e12, .25, 1., 1.), (0., 0., 1., 1.)
    net, weights = tuple(((x, 0., 0.), (x, 0., .1)) for x in (-1e6, 0., .1)), ((1., 1.), (2e-6, 2e-6), (2e-6, 2e-6))
    chart, used = ((.25, 0.), (1., 0.), (1., 1.), (.25, 1.)), (0., 1.)
    if backwards:
        net, weights, chart = net[::-1], weights[::-1], tuple((1 - u, v) for u, v in chart[::-1])
        knots = tuple(1 - at for at in knots[::-1])
    surface = NurbsSurface(1, 1, line, knots, tuple(zip(*net)), weights=tuple(zip(*weights)), v_range=used) if turned else NurbsSurface(
        1, 1, knots, line, net, weights=weights, u_range=used)
    first = patch_face(model, surface, tuple(place[::-1] for place in chart[::-1]) if turned else chart)
    beside, across = (plate(model, (x, -.5, .025), (0., 1., 0.), (0., 0., .05)) for x in (-4e-5, .04))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert not loose_curves(survey, first, beside)
    curve, = loose_curves(survey, first, across)
    assert sorted(curve.evaluate(np.array((0., 1.)))[:, 2]) == pytest.approx([.025, .075])


@pytest.mark.parametrize("knots, far, light, shown", [
    ((0., 0., .5, 1., 1.), 0., 1., True), ((0., 0., .5, 1., 1.), -1e5, 1e-3, True), ((1e6, 1e6, 1e6 + .5, 1e6 + 1, 1e6 + 1), 0., 1., True),
    ((0., 0., .5, 1., 1.), -1e7, 2e-6, False), ((0., 0., .5, 1., 1.), -1e12, 1., False),
    ((2. ** 40, 2. ** 40, 2. ** 40 + .5, 2. ** 40 + 1, 2. ** 40 + 1), 0., 1., False), ((-2e12, -2e12, .5, 1., 1.), 0., 1., False)])
@pytest.mark.parametrize("turned", [False, True])
def test_a_patch_with_sizes_that_differ_too_much_is_named(knots, far, light, shown, turned):
    """More than 1e10 leaves too few digits, wherever they are needed: each of the faults of this kind had more than 1e12 (from four reviews)."""
    from anygeometry.nurbs import NurbsSurface
    model, line = GeometryModel(), (0., 0., 1., 1.)
    net, weights = tuple(((x, 0., 0.), (x, 0., 1.)) for x in (far - 1, 0., 1.)), ((light, light), (1., 1.), (1., 1.))
    ends = max(knots[0], 0.), knots[-1]
    low = (knots[2] - ends[0]) / (ends[1] - ends[0])
    chart = tuple((low + (1 - low) * u, v) for u, v in ((.125, 0.), (1., 0.), (1., 1.), (.125, 1.)))
    first = patch_face(model, NurbsSurface(1, 1, line, knots, tuple(zip(*net)), weights=tuple(zip(*weights)), v_range=ends) if turned else NurbsSurface(
        1, 1, knots, line, net, weights=weights, u_range=ends), tuple(place[::-1] for place in chart[::-1]) if turned else chart)
    other = plate(model, (.5, -1., .2), (0., 2., 0.), (.1, 0., .5))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert [item.reason for item in survey.refused] == ([] if shown else ["sizes in the NURBS face differ too much to be calculated"])
    assert len(loose_curves(survey, first, other)) == shown and named(survey) == [(("face", first), ("face", other))]


@pytest.mark.parametrize("stated", [False, True])
@pytest.mark.parametrize("kind", ["patch", "warped"])
@pytest.mark.parametrize("thin", [-30, -36])
def test_a_plate_as_thin_as_a_needle_is_not_taken_for_apart(stated, kind, thin):
    """The plane by three of its points had a normal without digits, and a face through it was on one side of that one (from a review)."""
    from anygeometry.nurbs import NurbsSurface
    model, along, up = GeometryModel(), np.array([1024., 1024., 1024. + 1 / 128]), np.array([0., 1024., 0.])
    corners = model.add_points([tuple(point.tolist()) for point in (0 * along, along, along + up * 2. ** thin)])
    needle = model.add_face([model.add_line(corners[k], corners[(k + 1) % 3]) for k in range(3)],
                            surface=ag.Plane(0 * along, along, up) if stated else None)
    middle, knots = .75 * along + .375 * 2. ** thin * up, (0., 0., 1., 1.)
    place = lambda i, j, bend=0.: tuple((middle + i * along / 1024 + np.array([bend, -bend, j / 1024])).tolist())
    if kind == "patch":
        other = patch_face(model, NurbsSurface(1, 1, knots, knots, tuple((place(i, -1), place(i, 1)) for i in (-1, 1))))
    else:
        points = model.add_points([place(-1, -1), place(1, -1), place(1, 1, .01), place(-1, 1)])
        other = model.add_face([model.add_line(points[k], points[(k + 1) % 4]) for k in range(4)])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert loose_curves(survey, needle, other) or named(survey)


def marked(survey):
    """The owners of the lines, and the faces of the contacts, that the survey calls approximate; and the same of the others."""
    loose = {(face, place): path for face, paths in survey.loose for place, path in enumerate(paths)}
    assert len(dict(survey.loose)) == len(survey.loose) and set(survey.approximate_lines) <= set(loose)
    assert set(survey.approximate_contacts) <= set(range(len(survey.contacts)))
    for marks in (survey.approximate_lines, survey.approximate_contacts):
        assert len(set(marks)) == len(marks)
    lines = [[(face, path.owners) for (face, place), path in loose.items() if ((face, place) in survey.approximate_lines) == near]
             for near in (True, False)]
    return *lines, *[[contact.face_id for place, contact in enumerate(survey.contacts)
                      if (place in survey.approximate_contacts) == near] for near in (True, False)]


def deck_wall_and_warped():
    """A deck and a wall across it, a warped plate across the deck away from the wall, a post through the deck,
    and one from the side of the wall through the warped plate."""
    model, deck, wall = deck_and_wall()
    ring = model.add_points([(1.5, -1, -1), (1.5, 1, -1), (1.9, 1, 1), (1.5, -1, 1)])
    bent = model.add_face([model.add_line(a, b) for a, b in zip(ring, ring[1:] + ring[:1])])
    beam(model, (-1.5, -1.5, -1), (-1.5, -1.5, 1))
    beam(model, (1., 0, .5), (2.2, 0, .5))
    return model, deck, wall, bent


def test_the_survey_marks_its_approximate_lines_and_contacts_and_no_others():
    model, deck, wall, bent = deck_wall_and_warped()
    survey = survey_intersections(model, operands(model), policy=POLICY)
    near, exact, at_near, at_exact = marked(survey)
    assert near == [(bent, (bent, deck))] and not exact and at_near == [bent] and at_exact == [deck, wall] and not survey.refused


def test_nothing_is_marked_in_a_model_with_a_plan():
    model, _deck, _wall = deck_and_wall()
    beam(model, (-1.5, -1.5, -1), (-1.5, -1.5, 1))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert survey.contacts and survey.approximate_lines == survey.approximate_contacts == ()


@pytest.mark.parametrize("kind", ["line", "contact"])
def test_what_is_found_of_a_pair_that_is_given_up_halfway_is_marked(monkeypatch, kind):
    """Its names are in ``refused`` alone then."""
    from anygeometry import survey_crossings
    model, deck, wall, bent = deck_wall_and_warped()
    lines, hits = survey_crossings.warped_plate_lines, survey_crossings.warped_plate_hits

    def some_hits(*given):
        yield from hits(*given)
        raise ag.GeometryError("given up")
    if kind == "line":
        monkeypatch.setattr(survey_crossings, "warped_plate_lines", lambda *given: (lines(*given)[0], ag.GeometryError("given up")))
    else:
        monkeypatch.setattr(survey_crossings, "warped_plate_hits", some_hits)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    refusal, = survey.refused
    assert refusal.reason == "given up" and refusal.operands not in {item.operands for item in survey.approximate}
    near, exact, at_near, at_exact = marked(survey)
    assert near == [(bent, (bent, deck))] and not exact and at_near == [bent] and at_exact == [deck, wall]


def test_a_contact_that_fails_leaves_no_mark(monkeypatch):
    """The next one is exact then, in the place that the failed one would have had."""
    from anygeometry import member_arrangements
    model = GeometryModel()
    ring = model.add_points([(-1, -1, .5), (1, -1, -.5), (1, 1, .5), (-1, 1, -.5)])               # z = x y / 2
    saddle = model.add_face([model.add_line(a, b) for a, b in zip(ring, ring[1:] + ring[:1])])
    beam(model, (-.9, -.9, .1), (.9, .9, .1))                                                     # it meets the saddle twice
    deck = plate(model, (5, 5, 0), (1, 0, 0), (0, 1, 0))
    beam(model, (5, 5, -1), (5, 5, 1))
    whole = survey_intersections(model, operands(model), policy=POLICY)
    assert [contact.face_id for contact in whole.contacts] == [saddle, saddle, deck] and whole.approximate_contacts == (0, 1)
    parameters, calls = member_arrangements._member_parameters, []

    def failing(*given):
        calls.append(given)
        if len(calls) == 2:
            raise ag.GeometryError("not this one")
        return parameters(*given)
    monkeypatch.setattr(member_arrangements, "_member_parameters", failing)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert [contact.face_id for contact in survey.contacts] == [saddle, deck] and survey.approximate_contacts == (0,)
    assert [item.reason for item in survey.refused] == ["not this one"]


def test_an_exact_line_without_an_arrangement_is_not_marked_whatever_is_refused(monkeypatch):
    """Also behind the names of its own pair, which can be refused for another place."""
    from anygeometry import _whole_face_reach, material_arrangement
    model, deck, wall, bent = deck_wall_and_warped()
    arrange = material_arrangement.arrange_material

    def refusing(domain, *rest, **more):
        if domain.face_id == deck:
            raise ag.GeometryError("no cells")
        return arrange(domain, *rest, **more)
    monkeypatch.setattr(material_arrangement, "arrange_material", refusing)
    monkeypatch.setattr(_whole_face_reach, "unproved_contacts", lambda *_, **__: [(("face", deck), ("face", wall))])
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert {item.operands for item in survey.refused} == {(("face", deck), ("face", wall)), (("face", deck),)}
    near, exact, at_near, at_exact = marked(survey)
    assert near == [(bent, (bent, deck))] and exact == [(deck, (deck, wall))] and at_near == [bent] and at_exact == [deck, wall]


def test_the_marks_come_after_the_exact_lines_of_the_same_face(monkeypatch):
    """A NURBS face with an exact line of its own, given here, that a deck crosses; it gets no arrangement."""
    from anygeometry import intersection_survey, material_arrangement
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.nurbs import NurbsSurface
    model = GeometryModel()
    surface = NurbsSurface(1, 2, (0., 0., 1., 1.), (0., 0., 0., 1., 1., 1.), (
        ((0., 0., -1.), (.3, 0., 0.), (0., 0., 1.)), ((0., 2., -1.), (.3, 2., 0.), (0., 2., 1.))))
    face, deck = patch_face(model, surface), plate(model, (0, 1, 0), (2, 0, 0), (0, 2, 0))
    exact = material_arrangement.ArrangementPath(LinePath((.1, .5, -.5), (.1, 1.5, -.5)), owners=(face, 77))
    arrange, contacts = material_arrangement.arrange_material, intersection_survey._member_contacts

    def refusing(domain, *rest, **more):
        if domain.face_id == face:
            raise ag.GeometryError("no cells")
        return arrange(domain, *rest, **more)

    def with_a_line(*given):
        given[9][face].append(exact)                                 # ``traces``
        return contacts(*given)
    monkeypatch.setattr(material_arrangement, "arrange_material", refusing)
    monkeypatch.setattr(intersection_survey, "_member_contacts", with_a_line)
    monkeypatch.setattr(intersection_survey, "_on_boundary", lambda *_: False)
    survey = survey_intersections(model, operands(model), policy=POLICY)
    paths = dict(survey.loose)[face]
    assert paths[0] is exact and [set(path.owners) for path in paths[1:]] == [{face, deck}]
    assert survey.approximate_lines == ((face, 1),)
