"""An interrupt (Ctrl-C) around the end of a commit leaves the model in one of two whole states.

Either the edit is undone completely, or it stays and every hook has heard of it (decision 242).
The tests raise at every source line of the commit and of the call of the hooks in turn.
"""

import linecache
import sys

import pytest

from anygeometry import GeometryModel, apply_intersections
from anygeometry.batch_intersections import intersection_planning_record
from test_interrupted_change_hook import MODES, Stop, new_epoch, plan_and_policy


def raise_at(line_number, names, call):
    """Run ``call`` and raise Stop at the n-th executed line of the named functions; False if it ends first.

    Two kinds of line are left out: a bare ``try:`` and the assignment that clears the flag in a ``finally``.
    Python takes interrupts after calls, at the start of functions and at the end of loop rounds, so none can
    come there.
    """
    seen = [0]

    def local(frame, event, _arg):
        source = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
        if event == "line" and source not in ("try:", "model._notifying_hooks = False"):
            seen[0] += 1
            if seen[0] == line_number:
                sys.settrace(None)
                raise Stop
        return local

    def trace(frame, _event, _arg):
        inside = frame.f_code.co_name in names and "anygeometry" in frame.f_code.co_filename
        return local if inside else None

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        call()
    except Stop:
        return True
    finally:
        sys.settrace(previous)
    return False


def interrupted_at_every_line(names, case):
    number, outcomes = 1, []
    while True:
        call, check = case()
        if not raise_at(number, names, call):
            return outcomes
        outcomes.append(check())
        number += 1


def found(model, x0, x1):
    return bool(model.spatial_candidates((x0, -1, -1), (x1, 2, 1), kinds=("vertex",)))


def plate():
    model = GeometryModel()
    corners = model.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    model.add_plate(corners)
    assert not found(model, 5, 9)
    seen = []
    model.add_change_hook(lambda change: seen.append(change))
    model.add_change_hook(lambda change: seen.append(change))
    return model, corners[2], seen


def state(model, corner):
    return (model.revision, float(model.vertices[corner].position[0]), model.last_change_set,
            model.last_structural_validation_diagnostics,
            found(model, 5, 9))


def edits_go_on(model, corner):
    revision = model.revision
    model.move_point(corner, 3, 1)
    assert model.revision == revision + 1 == model.last_change_set.revision_after
    assert not found(model, 5, 9)
    assert found(model, 2.9, 3.1)


def test_a_transaction_interrupted_at_any_line_of_its_commit():
    def case():
        model, corner, seen = plate()
        before = state(model, corner)

        def check():
            after = state(model, corner)
            if after[0] == before[0]:
                assert after == before and seen == []
            else:
                assert after[0] == before[0] + 1 and after[1] == 6. and after[4]
                assert seen and all(change is model.last_change_set for change in seen)
            told = len(seen)
            edits_go_on(model, corner)
            assert len(seen) == told + 2
            return after[0] - before[0], told

        return (lambda: model.move_point(corner, 6, 1)), check

    outcomes = interrupted_at_every_line(("_commit_transaction", "announce_change", "observing_change"), case)
    assert {kept for kept, _told in outcomes} == {0, 1}
    assert all(told in (1, 2) for kept, told in outcomes if kept)


@pytest.mark.parametrize("edit", [
    lambda model, other: model.set_document_settings(units="mm"),
    lambda model, other: model.features.append("geometry.note"),
    lambda model, other: model.restore_topology(other.topology_snapshot()),
], ids=["settings", "features", "topology"])
def test_other_edits_interrupted_while_the_hooks_are_called(edit):
    def case():
        model, corner, seen = plate()
        other = model.clone()
        other.move_point(corner, 6, 1)
        revision = model.revision

        def check():
            assert model.revision == revision + 1
            assert seen and all(change is model.last_change_set for change in seen)
            edits_go_on(model, corner)
            return len(seen)

        return (lambda: edit(model, other)), check

    assert interrupted_at_every_line(("announce_change", "observing_change"), case)


@MODES
def test_an_epoch_application_interrupted_around_its_hooks(mode):
    def case():
        epoch, seen = new_epoch(), []
        plan, policy = plan_and_policy(epoch, mode)
        epoch.add_change_hook(seen.append)
        revision = epoch.revision

        def check():
            kept = epoch.revision != revision
            assert len(epoch.faces) == (7 if kept else 5)
            assert seen == ([epoch.last_change_set] if kept else [])
            epoch.add_point(50, 50, 50)
            return kept

        return (lambda: apply_intersections(epoch, plan, policy=policy)), check

    names = ("_publish_topology", "announce_change", "observing_change")
    assert set(interrupted_at_every_line(names, case)) == {False, True}


@MODES
def test_an_ordinary_application_interrupted_around_its_hooks(mode):
    def case():
        model, seen = GeometryModel(), []
        model.add_plate(model.add_points([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)]))
        model.add_plate(model.add_points([(1, 0, -1), (1, 2, -1), (1, 2, 1), (1, 0, 1)]))
        plan, policy = plan_and_policy(model, mode)
        model.add_change_hook(seen.append)
        revision = model.revision

        def check():
            kept = model.revision != revision
            assert seen == ([model.last_change_set] if kept else [])
            if mode != "exact":             # the document records the route of a publication that stays
                assert len(intersection_planning_record(model)) == kept
            model.add_point(50, 50, 50)
            return kept

        return (lambda: apply_intersections(model, plan, policy=policy)), check

    names = ("_publish_topology", "announce_change", "observing_change")
    assert True in interrupted_at_every_line(names, case)
