"""Steps of an intersection plan that several processes calculate (``share_intersection_steps``)."""
import itertools

import numpy as np
import pytest

import anygeometry as ag
from anygeometry import (GeometryModel, IntersectionBatchPolicy, IntersectionReuse, plan_intersections,
                         share_intersection_steps, survey_intersections)
from anygeometry.intersection_reuse import IntersectionReuseRefused
from anygeometry.plan_adoption import encode_intersection_plan

from test_intersection_reuse import _cone_and_web, _CURVED, _forget_plans, _outcome, _two_webs
from test_intersection_survey import POLICY, beam, box, deck_and_wall, operands, plate, sagging, warped

STAGES = ("crossings", "arrangements")


def shared(model, count, order=None, policy=POLICY, start=b""):
    """The store after ``count`` processes calculated their shares and gave them to each other."""
    given = IntersectionReuse() if not start else IntersectionReuse.from_bytes(start)
    stores = [IntersectionReuse.from_bytes(given.to_bytes()) for _ in range(count)]
    listed = []
    for stage in STAGES:
        for number, store in enumerate(stores):
            def share(costs):
                keys = list(costs)
                listed.append((stage, keys))
                mine = keys[number::count]
                return mine if order is None else order(mine)
            share_intersection_steps(model, operands(model), policy=policy, reuse=store, stage=stage, share=share)
        packets = [store.take_new() for store in stores]
        for (one, store), (two, packet) in itertools.product(enumerate(stores), enumerate(packets)):
            if one != two and packet is not None:
                store.merge(packet)
    for stage in STAGES:                            # every process lists the same steps
        assert len({tuple(keys) for name, keys in listed if name == stage}) == 1
    return stores[0]


def entries(store):
    return dict(store._entries)


@pytest.mark.parametrize("order", [None, lambda keys: keys[::-1]])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_the_plan_and_its_steps_are_those_of_one_process(count, order):
    model, alone = box(), IntersectionReuse()
    plan = plan_intersections(model, operands(model), policy=POLICY, reuse=alone)
    store = shared(model, count, order)
    axes = {key for key, (kind, _packet) in entries(alone).items() if kind == "axis_axis"}
    assert entries(store) == {key: entry for key, entry in entries(alone).items() if key not in axes}    # before the plan
    after = plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    assert after == plan and encode_intersection_plan(after, job_id="t") == encode_intersection_plan(plan, job_id="t")
    report = store.report
    assert report.arrangement.calculated == 0 and report.axis_face.calculated == 0 and report.arrangement.reused > 3
    assert report.face_pair.calculated == alone.report.face_pair.calculated - alone.report.face_pair.stored
    assert entries(store) == entries(alone)


@pytest.mark.parametrize("make", [deck_and_wall, lambda: (GeometryModel(),)])
def test_small_and_empty_models(make):
    model = make()[0]
    plan = plan_intersections(model, operands(model), policy=POLICY)
    assert plan_intersections(model, operands(model), policy=POLICY, reuse=shared(model, 2)) == plan


def test_only_missing_steps_are_shared_after_an_edit():
    model, store = box(), IntersectionReuse()
    plan_intersections(model, operands(model), policy=POLICY, reuse=store)
    data, seen = store.to_bytes(), []
    plate(model, (-2.5, -1, -.5), (0, .5, 0), (0, 0, 1))
    after = shared(model, 2, lambda keys: seen.extend(keys) or keys, start=data)
    assert 0 < len(seen) < 20 and not set(seen) & set(entries(store))
    assert plan_intersections(model, operands(model), policy=POLICY, reuse=after) == plan_intersections(
        model, operands(model), policy=POLICY)


@pytest.mark.parametrize("name", ["cone_pipe", "cones", "walls"])
def test_the_plan_of_curved_parts_is_that_of_one_process(name):
    model, _loose = _CURVED[name]()
    _forget_plans()
    alone = IntersectionReuse()
    plan = _outcome(model, store=alone, policy=POLICY)
    assert not isinstance(plan[0], type) and plan == _outcome(model, policy=POLICY)
    _forget_plans()
    store = shared(model, 2)
    assert entries(store) == entries(alone)
    assert _outcome(model, store=store, policy=POLICY) == plan
    assert store.report.arrangement.calculated == 0 and store.report.arrangement.reused > 2


@pytest.mark.parametrize("build", [lambda: _cone_and_web(0.), _two_webs], ids=["web", "two webs"])
def test_steps_do_not_depend_on_the_equal_supports_that_a_process_met(build):
    """Found in review: webs on one plane, equal but for signs of zero, whose steps two processes calculate in other
    orders and one of them after an equal model with the other signs."""
    model, other, alone = build(), _cone_and_web(-0.), IntersectionReuse()
    _forget_plans()
    plan = _outcome(model, store=alone, policy=POLICY)
    assert not isinstance(plan[0], type) and plan == _outcome(model, policy=POLICY)
    stores = IntersectionReuse(), IntersectionReuse()
    for stage in STAGES:
        packets = []
        for number, store in enumerate(stores):
            _forget_plans()                         # as in a process of its own
            if number == 0:
                _outcome(other, policy=POLICY)
            share_intersection_steps(model, operands(model), policy=POLICY, reuse=store, stage=stage,
                                     share=lambda costs: list(costs)[number::2][::-1])
            packets.append(store.take_new())
        assert packets[0] is not None
        for store, packet in zip(stores, packets[::-1]):
            if packet is not None:
                store.merge(packet)
    for store in stores:
        assert entries(store) == entries(alone)
        _forget_plans()
        assert _outcome(model, store=store, policy=POLICY) == plan
        assert store.report.arrangement.calculated == 0


def test_a_refused_model_is_refused_as_always_and_its_survey_is_the_same():
    for change in (lambda model: plate(model, (2, 2, 0), (.5, 0, 0), (0, .5, 0)), sagging, warped):
        model = box()
        change(model)
        expected = survey_intersections(model, operands(model), policy=POLICY)
        with pytest.raises(ag.GeometryError) as alone:
            plan_intersections(model, operands(model), policy=POLICY)
        store = shared(model, 2)
        with pytest.raises(ag.GeometryError) as after:
            plan_intersections(model, operands(model), policy=POLICY, reuse=store)
        assert str(after.value) == str(alone.value) and type(after.value) is type(alone.value)
        assert survey_intersections(model, operands(model), policy=POLICY, reuse=store) == expected


def test_steps_are_taken_one_by_one_and_unknown_keys_do_nothing():
    model, store, seen = box(), IntersectionReuse(), []

    def share(costs):
        assert all(type(key) is bytes and cost > 0 for key, cost in costs.items())
        yield b"another process listed this"
        for key in list(costs)[:3]:
            assert key not in entries(store)
            yield key
            seen.append(key in entries(store))                  # calculated before the next one is asked for
        yield key                                               # once more
    share_intersection_steps(model, operands(model), policy=POLICY, reuse=store, stage="crossings", share=share)
    assert seen == [True] * 3 and len(store) == 3


def test_the_store_is_free_between_two_steps():
    model, other, store, given = box(), IntersectionReuse(), IntersectionReuse(), []
    plan = plan_intersections(model, operands(model), policy=POLICY, reuse=other)

    def share(costs):
        keys = list(costs)
        yield keys[0]
        given.append(store.take_new())
        assert len(IntersectionReuse.from_bytes(given[0])) == 1
        store.merge(other.to_bytes())
        assert set(keys) <= set(entries(store))
        yield keys[1]                                           # known by now
        assert store.take_new() is None
        with pytest.raises(IntersectionReuseRefused):
            store.merge(b"damaged")
    share_intersection_steps(model, operands(model), policy=POLICY, reuse=store, stage="crossings", share=share)
    assert given and entries(store) == entries(other) and not store._lock.locked()
    assert plan_intersections(model, operands(model), policy=POLICY, reuse=store) == plan


def test_new_steps_are_given_out_once_and_merged_ones_never():
    model, one, two = box(), IntersectionReuse(), IntersectionReuse()
    assert one.take_new() is None
    plan_intersections(model, operands(model), policy=POLICY, reuse=one)
    packet = one.take_new()
    assert packet == one.to_bytes() and one.take_new() is None
    two.merge(packet)
    two.merge(packet)
    assert entries(two) == entries(one) and two.size_bytes == one.size_bytes and two.take_new() is None
    assert IntersectionReuse.from_bytes(packet).take_new() is None
    one.clear()
    assert one.take_new() is None


def test_damaged_steps_are_refused_and_add_nothing():
    model, one, two = box(), IntersectionReuse(), IntersectionReuse()
    plan_intersections(model, operands(model), policy=POLICY, reuse=one)
    packet = one.take_new()
    for data in (packet[:-1], b"", None, packet[:200] + bytes([packet[200] ^ 1]) + packet[201:]):
        with pytest.raises(IntersectionReuseRefused):
            two.merge(data)
    assert not len(two)


def test_a_small_store_keeps_its_limit():
    model, one = box(), IntersectionReuse()
    plan_intersections(model, operands(model), policy=POLICY, reuse=one)
    small = IntersectionReuse(max_bytes=one.size_bytes // 3)
    small.merge(one.take_new())
    assert 0 < len(small) < len(one) and small.size_bytes <= small.max_bytes
    small = IntersectionReuse(max_bytes=one.size_bytes // 3)
    plan = plan_intersections(model, operands(model), policy=POLICY, reuse=small)
    kept = IntersectionReuse.from_bytes(small.take_new())       # not those that were dropped again
    assert entries(kept) == entries(small)
    assert plan == plan_intersections(model, operands(model), policy=POLICY)


def test_a_model_that_cannot_use_a_store_has_no_steps_to_share():
    model = box()
    before = np.geterr()
    try:
        np.seterr(over="print")
        store = IntersectionReuse()
        share_intersection_steps(model, operands(model), policy=POLICY, reuse=store, stage="crossings",
                                 share=lambda costs: pytest.fail("nothing to share"))
        assert "NumPy" in store.report.declined and not len(store)
    finally:
        np.seterr(**before)


def test_errors_of_the_callback_and_cancellation_end_the_call():
    model, store = box(), IntersectionReuse()

    def failing(costs):
        yield next(iter(costs))
        raise LookupError("the other process is gone")
    with pytest.raises(LookupError, match="is gone"):
        share_intersection_steps(model, operands(model), policy=POLICY, reuse=store, stage="crossings", share=failing)
    assert len(store) == 1
    with pytest.raises(ZeroDivisionError):
        share_intersection_steps(model, operands(model), policy=POLICY, reuse=store, stage="crossings", share=lambda costs: 1 / 0)
    asked = []
    stop = IntersectionBatchPolicy(cancellation_check=lambda: bool(asked))
    with pytest.raises(ag.GeometryError, match="cancelled"):
        share_intersection_steps(model, operands(model), policy=stop, reuse=store, stage="crossings",
                                 share=lambda costs: asked.append(1) or list(costs))
    assert len(store) == 1
    share_intersection_steps(model, operands(model), policy=POLICY, reuse=store, stage="crossings", share=list)    # usable
    assert len(store) > 5


def test_cancellation_is_asked_for_every_key():
    model, store, taken = box(), IntersectionReuse(), []

    def share(_costs):
        for number in range(50):
            taken.append(number)
            yield b"unknown"
    policy = IntersectionBatchPolicy(cancellation_check=lambda: len(taken) == 3)
    with pytest.raises(ag.GeometryError, match="cancelled"):
        share_intersection_steps(model, operands(model), policy=policy, reuse=store, stage="crossings", share=share)
    assert len(taken) == 3 and not store._lock.locked()

    taken.clear()

    def last(_costs):
        yield b"unknown"
        taken.extend(range(3))                                  # cancelled just before its end
    with pytest.raises(ag.GeometryError, match="cancelled"):
        share_intersection_steps(model, operands(model), policy=policy, reuse=store, stage="crossings", share=last)

    def broken():
        if taken[3:]:
            raise LookupError("no answer")
        return False
    with pytest.raises(LookupError, match="no answer"):
        share_intersection_steps(model, operands(model), policy=IntersectionBatchPolicy(cancellation_check=broken),
                                 reuse=store, stage="crossings", share=share)


@pytest.mark.parametrize("end", ["setting", "error", "cancel"])
def test_a_generator_can_use_the_store_in_its_cleanup(end):
    model, store, closed, stop = box(), IntersectionReuse(), [], []

    def share(costs):
        keys = list(costs)
        try:
            yield keys[0]
            if end == "setting":
                np.seterr(divide="ignore")
            elif end == "cancel":
                stop.append(1)
            else:
                raise LookupError("gone")
            yield keys[1]
        finally:
            closed.append(store.take_new())
    before = np.geterr()
    policy = IntersectionBatchPolicy(cancellation_check=lambda: bool(stop))
    try:
        share_intersection_steps(model, operands(model), policy=policy, reuse=store, stage="crossings", share=share)
    except (ag.GeometryError, LookupError) as error:
        assert end != "setting" and type(error) is (LookupError if end == "error" else ag.GeometryError)
    finally:
        np.seterr(**before)
    assert closed and closed[0] and not store._lock.locked()


def test_an_iterator_of_another_kind_is_left_alone():
    class Keys:
        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

        def close(self):
            raise LookupError("not asked for")
    store = IntersectionReuse()
    model = box()
    share_intersection_steps(model, operands(model), policy=POLICY, reuse=store, stage="crossings", share=lambda _costs: Keys())
    assert not len(store)


def test_a_step_that_was_dropped_is_no_new_one_when_it_comes_back():
    model, one = box(), IntersectionReuse()
    plan_intersections(model, operands(model), policy=POLICY, reuse=one)
    small = IntersectionReuse(max_bytes=one.size_bytes // 3)
    plan_intersections(model, operands(model), policy=POLICY, reuse=small)
    assert set(small._new) == set(entries(small)) and len(small) < len(one)
    small.merge(one.to_bytes())
    data = small.take_new()
    given = set() if data is None else set(entries(IntersectionReuse.from_bytes(data)))
    back = set(entries(small)) - given
    assert back and set(small._new) == set()


def test_a_callback_that_changes_a_planning_setting_ends_the_sharing():
    model, store = box(), IntersectionReuse()

    def changing(costs):
        keys = list(costs)
        yield keys[0]
        np.seterr(divide="ignore")
        yield keys[1]
    before = np.geterr()
    try:
        share_intersection_steps(model, operands(model), policy=POLICY, reuse=store, stage="crossings", share=changing)
    finally:
        np.seterr(**before)
    assert len(store) <= 1


def test_what_has_no_steps_to_share_is_refused():
    model, _deck, _wall = deck_and_wall()
    call = dict(policy=POLICY, reuse=IntersectionReuse(), stage="crossings", share=list)
    for wrong in ({"reuse": None}, {"stage": "all"}, {"share": None},
                  {"policy": IntersectionBatchPolicy(max_candidate_pairs=5)}):
        with pytest.raises(ag.GeometryError):
            share_intersection_steps(model, operands(model), **{**call, **wrong})
    with pytest.raises(ag.GeometryError):
        share_intersection_steps(model, [("edge", 1)], **call)


def test_beams_only_have_nothing_to_share():
    model = GeometryModel()
    beam(model, (0, 0, 0), (2, 0, 0))
    beam(model, (1, -1, 0), (1, 1, 0))
    plan = plan_intersections(model, operands(model), policy=POLICY)
    store = shared(model, 2)
    assert not len(store) and plan_intersections(model, operands(model), policy=POLICY, reuse=store) == plan
