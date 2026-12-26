"""What can be found in a model whose plan is refused (``survey_intersections``)."""
import contextvars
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
    assert {item.operands for item in survey.refused} == {
        (("face", first), ("face", second)), (("member", near), ("face", first)), (("member", near), ("face", second))}
    assert post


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


def test_surfaces_of_another_route_are_named_and_hide_nothing_else():
    from test_bounded_nurbs import fixture
    model, bowl, level = fixture()
    wall = plate(model, (-1.5, 1.5, 0), (3, 0, 0), (0, 0, 1))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    assert {item.operands for item in survey.refused} >= {(("face", bowl), ("face", level))}
    assert all(("face", bowl) in item.operands for item in survey.refused)
    assert crossings(survey.arrangements, wall)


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
    assert (("face", patch), ("face", second)) in {item.operands for item in survey.refused}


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
        np.seterr(divide="ignore")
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
