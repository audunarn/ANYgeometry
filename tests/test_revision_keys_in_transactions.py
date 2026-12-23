"""Nothing keyed by the model revision is made or used while a transaction is open (owner decision 234).

The revision changes at the commit only: it is the same before, inside and after a transaction that is
rolled back, so it does not tell provisional geometry from committed geometry.
"""
from __future__ import annotations

import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel
from anygeometry.automation import AutomationError, Command, CommandBatch, apply_plan, plan_commands
from anygeometry.cleaner import apply_repair, propose_repair, review_geometry, validate_repair_plan
from anygeometry.hydrostatics import float_at, hydrostatics
from anygeometry.operations import transform

from test_face_moments import box

MIRROR = np.diag([1., -1., 1., 1.])           # turns every face loop inside out: the shell's sign changes
STRETCH = np.diag([3., 1., 1., 1.])


class Abort(Exception):
    pass


def volume(model, faces):
    return hydrostatics(model, faces, (0., 0., .5))["volume"]


# ------------------------------------------------------------------ the shell cache of hydrostatics


@pytest.mark.parametrize("cached_before", [True, False])
@pytest.mark.parametrize("matrix, inside", [(MIRROR, .5), (STRETCH, 1.5)])
def test_hydrostatics_inside_a_transaction_and_after_its_rollback(matrix, inside, cached_before):
    model, faces, _place = box((1., 1., 1.))
    revision = model.revision
    if cached_before:
        assert volume(model, faces) == pytest.approx(.5, rel=1e-12)
    with pytest.raises(Abort):
        with model.transaction():
            transform(model, matrix)
            assert model.revision == revision
            assert volume(model, faces) == pytest.approx(inside, rel=1e-12)
            raise Abort
    assert model.revision == revision
    assert volume(model, faces) == pytest.approx(.5, rel=1e-12)
    assert float_at(model, faces, .25)["volume"] == pytest.approx(.25, rel=1e-9)


def test_hydrostatics_after_two_edits_in_one_transaction_and_its_commit():
    model, faces, _place = box((1., 1., 1.))
    with model.transaction():
        assert volume(model, faces) == pytest.approx(.5, rel=1e-12)
        transform(model, MIRROR)
        assert volume(model, faces) == pytest.approx(.5, rel=1e-12)
        with model.transaction():                                     # nested: joins the outer one
            transform(model, STRETCH)
            assert volume(model, faces) == pytest.approx(1.5, rel=1e-12)
        assert volume(model, faces) == pytest.approx(1.5, rel=1e-12)
    assert volume(model, faces) == pytest.approx(1.5, rel=1e-12)


def test_hydrostatics_after_an_edit_that_the_model_refuses():
    model, faces, _place = box((1., 1., 1.))
    with pytest.raises(GeometryError):
        with model.transaction():
            transform(model, MIRROR)
            volume(model, faces)
            model.move_point(next(iter(model.vertices)), 5., 5., 5.)  # leaves a face without a plane
    assert volume(model, faces) == pytest.approx(.5, rel=1e-12)


def test_the_shell_cache_still_serves_repeated_calls(monkeypatch):
    from anygeometry import hydrostatics as module
    model, faces, _place = box((1., 1., 1.))
    calls = []
    original = module.shell_moments

    def counting(model, faces, frame, fields, *args, **kwargs):
        if fields is module.volume_fields:                            # the whole, unclipped shell
            calls.append(1)
        return original(model, faces, frame, fields, *args, **kwargs)
    monkeypatch.setattr(module, "shell_moments", counting)
    first = [hydrostatics(model, faces, (0., 0., z)) for z in (.2, .5, .8)]
    assert len(calls) == 1
    with pytest.raises(Abort):
        with model.transaction():
            transform(model, MIRROR)
            volume(model, faces)
            raise Abort
    assert len(calls) == 2                                            # the provisional shell
    again = [hydrostatics(model, faces, (0., 0., z)) for z in (.2, .5, .8)]
    assert len(calls) == 2                                            # the committed entry is still right
    assert [r["volume"] for r in again] == [r["volume"] for r in first]


# ------------------------------------------------------------------ plans: cleaner


def line(x):
    model = GeometryModel()
    a, b = model.add_point(0, 0), model.add_point(x, 0)
    model.add_line(a, b)
    return model, b


def snap(model, vertex):
    return propose_repair(model, review_geometry(model), snap_vertices=[vertex], grid_size=1.,
                          max_displacement=.01)


def test_the_cleaner_makes_no_plan_from_provisional_geometry():
    # on the old code the plan was applied after the rollback and moved the point by 0.6, limit 0.01
    model, vertex = line(1.4)
    with pytest.raises(Abort):
        with model.transaction():
            model.move_point(vertex, 1.995, 0)
            report = review_geometry(model)                           # information: still allowed
            with pytest.raises(GeometryError, match="open transaction"):
                snap(model, vertex)
            raise Abort
    with pytest.raises(GeometryError, match="stale"):                 # and no authority afterwards
        propose_repair(model, report, snap_vertices=[vertex], grid_size=1., max_displacement=.01)
    assert tuple(model.vertices[vertex].position) == (1.4, 0., 0.)


def test_the_cleaner_applies_no_plan_to_provisional_geometry():
    model, vertex = line(1.005)
    report, plan = review_geometry(model), snap(model, vertex)
    with model.transaction():
        model.move_point(vertex, 1.4, 0)
        for call in (lambda: apply_repair(model, plan), lambda: validate_repair_plan(model, plan),
                     lambda: propose_repair(model, report)):
            with pytest.raises(GeometryError, match="open transaction"):
                call()
    assert tuple(model.vertices[vertex].position) == (1.4, 0., 0.)


def test_a_cleaner_plan_survives_a_rolled_back_edit():
    model, vertex = line(1.005)
    plan = snap(model, vertex)
    with pytest.raises(Abort):
        with model.transaction():
            model.move_point(vertex, 1.4, 0)
            raise Abort
    apply_repair(model, plan)
    assert tuple(model.vertices[vertex].position) == (1., 0., 0.)


# ------------------------------------------------------------------ plans: automation


def edges():
    model = GeometryModel()
    made = [model.add_line(model.add_point(0, i, 0), model.add_point(length, i, 0))
            for i, length in enumerate((1., 2., 3.))]
    return model, made


def delete_short_edges(model):
    short = {"all": [{"kind": "edge"},
                     {"length": {"max": {"value": 1.5, "unit": "m", "frame": "model_local"}}}]}
    return CommandBatch(1, "short", model.model_id, model.revision, (Command("gone", "delete", {
        "targets": {"where": short, "expected_cardinality": [1, 3]}}),))


def swap_lengths(model, made):
    model.move_point(model.edges[made[0]].end, 3., 0, 0)
    model.move_point(model.edges[made[2]].end, 1., 2, 0)


def test_automation_makes_no_plan_from_provisional_geometry():
    # on the old code the plan named edge 3, and deleted that 3 m edge after the rollback
    model, made = edges()
    with pytest.raises(Abort):
        with model.transaction():
            swap_lengths(model, made)
            with pytest.raises(AutomationError) as refused:
                plan_commands(model, delete_short_edges(model))
            assert refused.value.code == "STALE_REVISION"
            raise Abort
    apply_plan(model, plan_commands(model, delete_short_edges(model)))
    assert sorted(model.edges) == made[1:]


@pytest.mark.parametrize("edit", [True, False])
def test_automation_applies_no_plan_inside_a_transaction(edit):
    # on the old code the edges were deleted first and an INTERNAL_ERROR was raised afterwards
    model, made = edges()
    plan = plan_commands(model, delete_short_edges(model))
    with model.transaction():
        if edit:
            swap_lengths(model, made)
        with pytest.raises(AutomationError) as refused:
            apply_plan(model, plan)
        assert refused.value.code == "STALE_PLAN"
        assert sorted(model.edges) == made
    assert sorted(model.edges) == made
    if not edit:
        apply_plan(model, plan)
        assert sorted(model.edges) == made[1:]
