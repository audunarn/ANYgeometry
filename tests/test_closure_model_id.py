"""A named working model: equal documents in two processes, so a plan can be handed over."""
import json
import os
import subprocess
import sys
from uuid import UUID, uuid4

import pytest

from anygeometry import (ConnectionIntent, GeometryError, GeometryModel, IntersectionBatchPolicy, apply_intersections,
                         extract_model_closure, from_dict, has_current_intersection_preparation, plan_intersections, to_dict)
from anygeometry.plan_adoption import PlanAdoptionRefused, adopt_intersection_plan, encode_intersection_plan

NAME = UUID("6f1d2c3b-4a59-4e68-8f70-112233445566")


def crossing():
    model = GeometryModel()
    for points in (((0, 0, 0), (5, 0, 0), (5, 5, 0), (0, 5, 0)), ((0, 2.5, -2.5), (5, 2.5, -2.5), (5, 2.5, 2.5), (0, 2.5, 2.5))):
        model.add_plate(model.add_points(points))
    edge = model.add_line(*model.add_points(((1, 1, 0), (4, 1, 0))))
    model.add_member((edge,))
    return model


def crossing_moved(source):
    """The same source with one plate corner somewhere else: equal ids, operands and revision."""
    model = GeometryModel(model_id=source.model_id)
    for points in (((0, 0, 0), (5, 0, 0), (5, 5, 0), (0, 5, 0)), ((0, 2.4, -2.5), (5, 2.4, -2.5), (5, 2.4, 2.5), (0, 2.4, 2.5))):
        model.add_plate(model.add_points(points))
    model.add_member((model.add_line(*model.add_points(((1, 1, 0), (4, 1, 0)))),))
    return model


def handles(model):
    return [model.handle(kind, i) for kind, store in (("face", model.faces), ("member", model.members)) for i in sorted(store)]


def checksum(model):
    return to_dict(model)["checksum"]["value"]


@pytest.mark.parametrize("name", [NAME, str(NAME)])
def test_named_extractions_are_the_same_document_also_from_a_reloaded_source(name):
    source = crossing(); before = to_dict(source)
    first = extract_model_closure(source, handles(source), model_id=name)
    copy = from_dict(before)
    second = copy.extract_model_closure(handles(copy), model_id=name)
    assert first.working_model.model_id == second.working_model.model_id == NAME
    assert checksum(first.working_model) == checksum(second.working_model)
    assert all(handle.model_id == NAME for handle in first.source_to_work.values())
    assert to_dict(source) == before


def test_named_extractions_agree_between_processes_with_different_hash_seeds():
    source = crossing(); document = json.dumps(to_dict(source))
    script = ("import json, sys; from anygeometry import extract_model_closure, from_dict, to_dict\n"
              "m = from_dict(json.load(sys.stdin)); h = [m.handle(k, i) for k, s in (('face', m.faces), ('member', m.members))"
              " for i in sorted(s)]\n"
              "print(to_dict(extract_model_closure(m, h, model_id=sys.argv[1]).working_model)['checksum']['value'])")
    found = {subprocess.run([sys.executable, "-c", script, str(NAME)], input=document, text=True, capture_output=True, check=True,
                            env={**os.environ, "PYTHONHASHSEED": seed,
                                 "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}).stdout.strip() for seed in ("1", "2")}
    assert found == {checksum(extract_model_closure(source, handles(source), model_id=NAME).working_model)}


def test_without_a_name_every_extraction_is_its_own_document():
    source = crossing()
    ids = {extract_model_closure(source, handles(source)).working_model.model_id for _ in range(2)}
    assert len(ids) == 2 and source.model_id not in ids


@pytest.mark.parametrize("name", ["not a uuid", 7, UUID(int=0)])
def test_an_invalid_name_is_refused(name):
    source = crossing()
    with pytest.raises(GeometryError, match="model_id"):
        extract_model_closure(source, handles(source), model_id=name)


def test_the_source_name_is_refused():
    source = crossing()
    with pytest.raises(GeometryError, match="source model's own"):
        extract_model_closure(source, handles(source), model_id=str(source.model_id))
    with pytest.raises(GeometryError, match="source model's own"):
        extract_model_closure(source, handles(source), model_id=source.model_id)


def handover(source, target, target_name):
    policy = IntersectionBatchPolicy(ConnectionIntent.CONNECT)
    made = extract_model_closure(source, handles(source), model_id=NAME).working_model
    plan = plan_intersections(made, handles(made), policy=policy)
    packet = encode_intersection_plan(plan, job_id="job")
    own = extract_model_closure(target, handles(target), model_id=target_name).working_model
    adopted = adopt_intersection_plan(own, packet, policy=policy, operands=handles(own), job_id="job",
                                      expected_source_checksum=plan.source_checksum)
    apply_intersections(own, adopted, policy=policy)
    return own


def test_a_plan_made_on_one_named_extraction_is_adopted_on_the_other():
    source = crossing()
    own = handover(source, from_dict(to_dict(source)), NAME)
    assert has_current_intersection_preparation(own)
    policy = IntersectionBatchPolicy(ConnectionIntent.CONNECT)
    plain = extract_model_closure(source, handles(source), model_id=NAME).working_model
    apply_intersections(plain, plan_intersections(plain, handles(plain), policy=policy), policy=policy)
    assert checksum(own) == checksum(plain)


def test_another_name_or_a_changed_source_is_refused():
    source = crossing()
    with pytest.raises(PlanAdoptionRefused) as refusal:
        handover(source, source, uuid4())
    assert refusal.value.reason in ("operands", "model")
    changed = from_dict(to_dict(source))
    changed.add_line(*changed.add_points(((1, 2, 0), (4, 2, 0))))
    changed.add_member((max(changed.edges),))
    with pytest.raises(PlanAdoptionRefused) as refusal:
        handover(source, changed, NAME)
    assert refusal.value.reason in ("operands", "source", "revision")
    moved = crossing_moved(source)
    with pytest.raises(PlanAdoptionRefused) as refusal:
        handover(source, moved, NAME)
    assert refusal.value.reason == "source"
