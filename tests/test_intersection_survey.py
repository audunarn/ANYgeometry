"""What can be found in a model whose plan is refused (``survey_intersections``)."""
import random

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


def test_an_interim_callback_that_changes_a_planning_setting_ends_reuse():
    model, store = box(), IntersectionReuse()
    expected = plan_intersections(model, operands(model), policy=POLICY)
    before = np.geterr()
    store.send_interim(lambda data: np.seterr(invalid="ignore", divide="raise"), 0)
    try:
        plan = plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    finally:
        np.seterr(**before)
    assert "callback" in store.report.declined and plan == expected and len(store) == 1


# --- callbacks that fail, change settings or edit the model -------------------------------------------------

def settings_changed_and_failed(store):
    def callback(*_):
        store.send_interim(None)
        np.seterr(divide="raise" if np.geterr()["divide"] != "raise" else "warn")
        raise ValueError("from the callback")
    return callback


@pytest.mark.parametrize("run", [plan_intersections, survey_intersections])
def test_an_interim_callback_that_fails_ends_the_call_and_reuse(run):
    model, store, before = box(), IntersectionReuse(), np.geterr()
    store.send_interim(settings_changed_and_failed(store), 0)
    try:
        with pytest.raises(ValueError, match="from the callback"):
            run(model, operands(model), policy=POLICY, reuse=store)
    finally:
        np.seterr(**before)
    assert "callback" in (store.report.declined or "") and len(store) == 1          # nothing was stored after it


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
