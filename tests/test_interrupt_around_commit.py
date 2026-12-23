"""An interrupt (Ctrl-C) around the end of a commit leaves the model in one of two whole states.

Either the edit is undone completely, or it stays and every hook has heard of it (decision 242).
The tests raise at each place in the commit and in the call of the hooks, one after the other.
"""

import contextlib
import dis
import sys

import pytest

from anygeometry import GeometryModel, apply_intersections, batch_intersections
from anygeometry.batch_intersections import intersection_planning_record
from anygeometry.features import FeatureHistory
from anygeometry.r4_trim_membership import _persisting, observing_change
from anygeometry.transactions import _Announcement
from test_interrupted_change_hook import MODES, Stop, new_epoch, plan_and_policy

# ``send`` does not use the context manager any more; its places are here so that a return to it is tested.
SEND = (_Announcement.send, _Announcement.finish, observing_change.__wrapped__,
        contextlib._GeneratorContextManager.__enter__, contextlib._GeneratorContextManager.__exit__)


def own_code(function):
    """The code of a function and of the function ``install`` inside it."""
    code = function.__code__
    return [code, *(item for item in code.co_consts if getattr(item, "co_name", "") == "install")]


def raise_at(number, functions, call):
    """Run ``call`` and raise Stop at the n-th place of the functions; False when there are fewer.

    The places are the start of a function, the end of a loop round and the return of a call. They stand for
    the places where Python delivers an interrupt; those inside other functions are not covered. The return
    of a hook is left out: a hook written in Python returns without one. A context manager counts only in
    ``send``. Stop must reach the caller, except when Python was discarding a generator: it reports that.
    """
    seen, last = [0], {}
    events, tool = sys.monitoring.events, 4
    codes = [code for function in functions for code in own_code(function)]

    def place(code):
        frame = sys._getframe(2)
        if code.co_name in ("__enter__", "__exit__") and frame.f_back.f_code is not _Announcement.send.__code__:
            return
        seen[0] += 1
        if seen[0] == number:
            raise Stop

    def start(code, _offset):
        place(code)

    def instruction(code, offset):
        frame = sys._getframe(1)
        now, before = dis.opname[code.co_code[offset]], last.get(frame, "")
        last[frame] = now
        after_hook = getattr(frame.f_locals.get("self"), "inside", False)
        if now == "JUMP_BACKWARD" or before.startswith("CALL") and not after_hook:
            place(code)

    escaped, reported, report = False, [], sys.unraisablehook
    sys.unraisablehook = lambda problem: reported.append(problem.exc_type)
    sys.monitoring.use_tool_id(tool, "interrupts")
    try:
        sys.monitoring.register_callback(tool, events.PY_START, start)
        sys.monitoring.register_callback(tool, events.INSTRUCTION, instruction)
        for code in codes:
            sys.monitoring.set_local_events(tool, code, events.PY_START | events.INSTRUCTION)
        call()
    except Stop:
        escaped = True
    finally:
        for code in codes:
            sys.monitoring.set_local_events(tool, code, 0)
        sys.monitoring.free_tool_id(tool)
        sys.unraisablehook = report
    assert escaped + (reported == [Stop]) == (seen[0] >= number)
    return seen[0] >= number


def interrupted_everywhere(functions, case):
    """The outcomes of ``check`` after an interrupt at each place in turn."""
    number, outcomes = 1, []
    while True:
        call, check = case()
        if not raise_at(number, functions, call):
            return outcomes
        outcomes.append(check())
        assert _persisting.get() is None        # the scope of a publication has ended for this thread
        number += 1


def found(model, x0, x1):
    return bool(model.spatial_candidates((x0, -1, -1), (x1, 2, 1), kinds=("vertex",)))


def plate():
    model = GeometryModel()
    corners = model.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    model.add_plate(corners)
    model.add_member([model.add_line(*model.add_points([(20, 20, 20), (21, 20, 20)]))])
    assert model.last_structural_validation_diagnostics.visited_keys        # those of the next edit differ
    assert not found(model, 5, 9)
    seen = []
    for name in "ab":
        model.add_change_hook(lambda change, name=name: seen.append((name, change)))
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


def test_a_transaction_interrupted_anywhere_in_its_commit():
    def case():
        model, corner, seen = plate()
        before = state(model, corner)

        def check():
            after = state(model, corner)
            if after[0] == before[0]:
                assert after == before and seen == []
            else:
                assert after[0] == before[0] + 1 and after[1] == 6. and after[4]
                assert after[3] != before[3]
                assert seen == [(name, model.last_change_set) for name in "ab"]
            seen.clear()
            edits_go_on(model, corner)
            assert seen == [(name, model.last_change_set) for name in "ab"]
            return after[0] - before[0]

        return (lambda: model.move_point(corner, 6, 1)), check

    assert set(interrupted_everywhere((GeometryModel._commit_transaction, _Announcement.__init__, *SEND), case)) == {0, 1}


def name_of(edit):
    return next(name for name in edit.__code__.co_names if name in EDITS)


EDITS = ("set_document_settings", "append", "restore_topology", "restore_design")


@pytest.mark.parametrize("edit", [
    lambda model, other: model.set_document_settings(units="mm"),
    lambda model, other: model.features.append("geometry.note"),
    lambda model, other: model.restore_topology(other.topology_snapshot()),
    lambda model, other: model.restore_design(other.design_snapshot()),
], ids=["settings", "features", "topology", "design"])
def test_other_edits_interrupted_before_and_around_their_hooks(edit):
    def case():
        model, corner, seen = plate()
        other = model.clone() if name_of(edit).startswith("restore") else None
        if other is not None:
            other.move_point(corner, 6, 1)
            other.features.append("geometry.note")
        revision = model.revision

        def check():
            kept = model.revision != revision
            assert seen == ([(name, model.last_change_set) for name in "ab"] if kept else [])
            if other is not None:
                assert found(model, 5, 9) == kept
                assert not model.strict_audit().issues
            assert len(model.features.records) == (kept and name_of(edit) in ("append", "restore_design"))
            edits_go_on(model, corner)
            return kept

        return (lambda: edit(model, other)), check

    assert set(interrupted_everywhere(
        (*SEND, _Announcement.__init__, GeometryModel.restore_design, GeometryModel.restore_topology,
         GeometryModel._feature_history_did_change, FeatureHistory._apply_mutation, GeometryModel._rebuild_incidence,
         GeometryModel._rebuild_structural_incidence, FeatureHistory._restore_unchecked), case)) == {False, True}


@pytest.mark.parametrize("owned", [True, False])
@pytest.mark.parametrize("edit", [
    lambda history: history.append("geometry.note"),
    lambda history: history.remove(1, cascade=True),
    lambda history: history.update(2, parameters={"a": 2}),
    lambda history: history.set_suppressed(1),
    lambda history: history.restore(FeatureHistory().snapshot()),
], ids=["append", "remove", "update", "suppress", "restore"])
def test_a_feature_edit_is_undone_or_kept_as_a_whole(edit, owned):
    def prepared_history():
        model = GeometryModel()
        history = model.features if owned else FeatureHistory()
        history.append("geometry.note", parameters={"a": 1})
        history.append("geometry.note", dependencies=(1,))
        return model, history

    done = prepared_history()[1]
    edit(done)

    def case():
        model, history = prepared_history()
        before, revision, seen = history.snapshot(), model.revision, []
        model.add_change_hook(lambda change: seen.append(change))

        def check():
            kept = history.snapshot() != before
            assert history.snapshot() == (done.snapshot() if kept else before)
            assert model.revision == revision + (kept and owned)
            assert seen == ([model.last_change_set] if kept and owned else [])
            history.append("geometry.note")
            return kept

        return (lambda: edit(history)), check

    outcomes = set(interrupted_everywhere(
        (*SEND, _Announcement.__init__, GeometryModel._feature_history_did_change,
         FeatureHistory._apply_mutation, FeatureHistory._restore_unchecked), case))
    assert outcomes == ({False, True} if owned else {False})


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

    functions = (batch_intersections._publish_topology, _Announcement.__init__, *SEND)
    assert set(interrupted_everywhere(functions, case)) == {False, True}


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

    functions = (batch_intersections._publish_topology, _Announcement.__init__, *SEND)
    assert True in interrupted_everywhere(functions, case)
