"""An exception raised by a change hook does not undo the published edit (decision 235 (coordinator)).

A hook runs after the commit: the revision it sees is public. Rolling the edit back after an
interrupt gave the same revision number to other geometry.
"""

import pytest

import anygeometry.edge_subcurve_preimages as edge_owner
import anygeometry.preparation_epochs as preparation_epochs
from anygeometry import (GeometryError, GeometryModel, apply_intersections, clone_prepared_geometry,
                         has_current_intersection_preparation, plan_intersections,
                         query_prepared_edge_subcurve_preimages)
from anygeometry.batch_intersections import (IntersectionBatchPolicy, TopologyCertifiedChangeSet,
                                             TopologyCertifiedPlan)
from anygeometry.prepared_face_preimages import query_prepared_face_preimages
from anygeometry.serialization import to_dict
from test_native_attachment_reference_scope import _axis_fixture, _cut


class Stop(BaseException):
    pass


def line():
    model = GeometryModel()
    a, b = model.add_points([(0, 0, 0), (1, 0, 0)])
    return model, a, b, model.add_line(a, b)


def x_of(model, vertex):
    return float(model.vertices[vertex].position[0])


def interrupted_move(model, vertex, error, x=3., *, before=(), after=()):
    def interrupt(_change):
        raise error("stop")

    for hook in (*before, interrupt, *after):
        model.add_change_hook(hook)
    try:
        with pytest.raises(error, match="stop"):
            with model.transaction():
                model.move_point(vertex, x, 0)
    finally:
        for hook in (*before, interrupt, *after):
            model.remove_change_hook(hook)


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, Stop])
def test_an_interrupted_hook_keeps_the_published_edit(error):
    model, _a, b, edge = line()
    revision, seen = model.revision, []
    interrupted_move(model, b, error, before=[
        lambda change: seen.append((model.revision, change, x_of(model, b)))])
    assert seen == [(revision + 1, model.last_change_set, 3.)]
    assert (model.revision, x_of(model, b), model.edge_length(edge)) == (revision + 1, 3., 3.)
    model.move_point(b, 5, 0)           # the model is usable, and the next edit has its own revision
    assert (model.revision, x_of(model, b)) == (revision + 2, 5.)


def test_revisions_seen_by_hooks_are_never_reused():
    model, _a, b, _edge = line()
    seen = []

    def note(change):
        seen.append((change.revision_after, x_of(model, b)))

    for step in range(3):
        interrupted_move(model, b, KeyboardInterrupt, 2. + step, before=[note])
        model.add_change_hook(note)
        model.move_point(b, 10. + step, 0)
        model.remove_change_hook(note)
    assert [x for _revision, x in seen] == [2., 10., 3., 11., 4., 12.]
    assert len({revision for revision, _x in seen}) == 6


def test_the_spatial_index_follows_an_interrupted_hook():
    model, a, b, edge = line()
    assert model.spatial_candidates((-1, -1, -1), (2, 1, 1), kinds=("edge",))

    def interrupt(_change):
        raise KeyboardInterrupt

    model.add_change_hook(interrupt)
    with pytest.raises(KeyboardInterrupt):
        with model.transaction():
            model.move_point(a, 10, 0)
            model.move_point(b, 11, 0)
    model.remove_change_hook(interrupt)
    assert model.edge_length(edge) == 1.
    assert not model.spatial_candidates((-1, -1, -1), (2, 1, 1), kinds=("edge",))
    assert model.spatial_candidates((9, -1, -1), (12, 1, 1), kinds=("edge",))
    assert not model.strict_audit().issues


def test_an_interrupt_inside_the_transaction_still_rolls_back():
    model, _a, b, _edge = line()
    revision, seen = model.revision, []
    model.add_change_hook(seen.append)
    with pytest.raises(KeyboardInterrupt):
        with model.transaction():
            model.move_point(b, 3, 0)
            raise KeyboardInterrupt
    assert (model.revision, x_of(model, b), seen) == (revision, 1., [])


def test_a_refused_commit_still_rolls_back():
    model, _a, b, _edge = line()
    revision, seen = model.revision, []
    model.add_change_hook(seen.append)
    with pytest.raises(GeometryError):
        model.move_point(b, 0, 0)           # the edge would have no length
    assert (model.revision, x_of(model, b), seen) == (revision, 1., [])


def test_an_interrupt_during_validation_still_rolls_back(monkeypatch):
    model, _a, b, _edge = line()
    revision, seen = model.revision, []
    model.add_change_hook(seen.append)

    def interrupt(_journal):
        raise KeyboardInterrupt

    monkeypatch.setattr(model, "_validate_incremental", interrupt)
    with pytest.raises(KeyboardInterrupt):
        model.move_point(b, 3, 0)
    assert (model.revision, x_of(model, b), seen) == (revision, 1., [])


def test_an_ordinary_hook_exception_is_ignored_as_before():
    model, _a, b, _edge = line()
    revision, seen = model.revision, []

    def fail(_change):
        raise RuntimeError("consumer")

    model.add_change_hook(fail)
    model.add_change_hook(lambda change: seen.append(change.revision_after))
    model.move_point(b, 3, 0)
    assert (model.revision, x_of(model, b), seen) == (revision + 1, 3., [revision + 1])


def test_hooks_after_the_interrupted_one_are_not_called_as_before():
    model, _a, b, _edge = line()
    later = []
    interrupted_move(model, b, KeyboardInterrupt, after=[later.append])
    assert later == []
    model.add_change_hook(later.append)
    model.move_point(b, 4, 0)
    assert len(later) == 1


MODES = pytest.mark.parametrize("mode", ["exact", "topology_certified"])


def new_epoch(source=None):
    if source is None:
        source, *_ = _axis_fixture(cuts=(1.,))
    epoch = clone_prepared_geometry(source, new_preparation_epoch=True)
    _cut(epoch, 3.)
    return epoch


def plan_and_policy(model, mode="exact"):
    policy = IntersectionBatchPolicy(planning_mode=mode)
    plan = plan_intersections(model, tuple(model.faces), policy=policy)
    assert isinstance(plan, TopologyCertifiedPlan) == (mode == "topology_certified")
    return plan, policy


def prepared(model):
    """What an epoch answers about its preparation; model and vertex identities differ per fixture."""
    binding = query_prepared_face_preimages(model)
    assert binding.revision == model.revision
    query_prepared_edge_subcurve_preimages(model)
    return (binding.revision, binding.face_descendants, binding.attachment_source_ids,
            binding.epoch_derived_attachment_ids)


def assert_refused(model, reason="requires a complete current preparation"):
    for query in (query_prepared_face_preimages, query_prepared_edge_subcurve_preimages):
        with pytest.raises(GeometryError, match=reason):
            query(model)


@MODES
def test_an_interrupted_hook_leaves_the_epoch_prepared(mode):
    # on the old code the epoch went back to 5 faces, and the next edit got the revision of the 7 faces
    reference = new_epoch()
    plan, policy = plan_and_policy(reference, mode)
    apply_intersections(reference, plan, policy=policy)

    epoch, seen = new_epoch(), []
    plan, policy = plan_and_policy(epoch, mode)

    def interrupt(change):
        assert_refused(epoch, "requires a committed model")         # as in every hook
        assert has_current_intersection_preparation(epoch)
        assert apply_intersections(epoch, plan, policy=policy).reused
        clone = clone_prepared_geometry(epoch)
        with pytest.raises(GeometryError, match="unavailable"):
            query_prepared_edge_subcurve_preimages(clone)
        seen.append((change, to_dict(epoch), query_prepared_face_preimages(clone).face_descendants))
        raise KeyboardInterrupt

    epoch.add_change_hook(interrupt)
    with pytest.raises(KeyboardInterrupt):
        apply_intersections(epoch, plan, policy=policy)
    epoch.remove_change_hook(interrupt)
    assert seen == [(epoch.last_change_set, to_dict(epoch), prepared(epoch)[1])]
    assert isinstance(epoch.last_change_set, TopologyCertifiedChangeSet) == (mode == "topology_certified")
    assert len(epoch.faces) == 7 and prepared(epoch) == prepared(reference)
    assert apply_intersections(epoch, plan, policy=policy).reused          # the ordinary repeated call
    revision = epoch.revision
    epoch.add_point(50, 50, 50)
    assert epoch.revision == revision + 1
    following = clone_prepared_geometry(epoch, new_preparation_epoch=True)
    _cut(following, 2.)
    plan, policy = plan_and_policy(following, mode)
    apply_intersections(following, plan, policy=policy)
    assert prepared(following)[0] == following.revision


@MODES
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_no_hook_sees_an_epoch_application_that_fails(monkeypatch, mode, error):
    # on the old code the hook saw the new revision before the failing step restored the old one
    epoch, seen = new_epoch(), []
    before, (plan, policy) = to_dict(epoch), plan_and_policy(epoch, mode)

    def hook(change):
        seen.append(change)

    epoch.add_change_hook(hook)
    actual = edge_owner._publish_edge_subcurve_preimages

    def fail(model, *args):
        if model is epoch:
            raise error("last step")
        return actual(model, *args)

    monkeypatch.setattr(edge_owner, "_publish_edge_subcurve_preimages", fail)
    with pytest.raises(error, match="last step"):
        apply_intersections(epoch, plan, policy=policy)
    assert to_dict(epoch) == before and seen == []
    assert_refused(epoch)
    monkeypatch.setattr(edge_owner, "_publish_edge_subcurve_preimages", actual)
    apply_intersections(epoch, plan, policy=policy)             # the hook and the permit are still there
    assert seen == [epoch.last_change_set] and prepared(epoch)


@MODES
def test_epoch_hooks_run_once_in_order_and_cannot_edit(mode):
    epoch, calls = new_epoch(), []
    plan, policy = plan_and_policy(epoch, mode)

    def first(change):
        calls.append(("first", change))
        raise RuntimeError("consumer")

    def second(change):
        with pytest.raises(GeometryError, match="read-only observers"):
            epoch.add_point(9, 9, 9)
        calls.append(("second", change))

    epoch.add_change_hook(first)
    epoch.add_change_hook(second)
    result = apply_intersections(epoch, plan, policy=policy)
    assert calls == [("first", result.change_set), ("second", result.change_set)]
    epoch.add_point(9, 9, 9)
    assert len(calls) == 4


@MODES
def test_a_hook_that_changes_the_document_leaves_the_epoch_unprepared(mode):
    # on the old code the application failed after the hook had seen the revision, which was then reused
    epoch, seen = new_epoch(), []
    plan, policy = plan_and_policy(epoch, mode)

    def reserve(_change):
        seen.append(epoch.revision)
        epoch.reserve_id_state(dict.fromkeys(("vertex", "edge", "face"), 1000))

    epoch.add_change_hook(reserve)
    apply_intersections(epoch, plan, policy=policy)
    epoch.remove_change_hook(reserve)
    assert seen == [epoch.revision] and len(epoch.faces) == 7
    assert not has_current_intersection_preparation(epoch)
    assert_refused(epoch, "stale|complete current preparation")
    prepare = clone_prepared_geometry(epoch, new_preparation_epoch=True)
    plan, policy = plan_and_policy(prepare, mode)
    apply_intersections(prepare, plan, policy=policy)
    assert prepared(prepare)


@pytest.mark.parametrize("ordinary", [True, False])
def test_a_subscription_changed_by_an_interrupted_hook_stays(ordinary):
    # the same for a transaction and an epoch application; the old code restored the epoch's hook list
    model, later = (line()[0] if ordinary else new_epoch()), []

    def interrupt(_change):
        model.remove_change_hook(interrupt)
        model.add_change_hook(later.append)
        raise Stop          # a KeyboardInterrupt from a hook that is still there would end the test run

    model.add_change_hook(interrupt)
    with pytest.raises(Stop):
        if ordinary:
            model.add_point(5, 5, 5)
        else:
            plan, policy = plan_and_policy(model)
            apply_intersections(model, plan, policy=policy)
    model.add_point(6, 6, 6)
    assert later == [model.last_change_set]


@MODES
@pytest.mark.parametrize("error", [None, RuntimeError, Stop])
def test_what_an_epoch_hook_did_to_the_replacement_log_stays(mode, error):
    # the old code did the same, except that an interrupt put the epoch and its log back
    epoch = new_epoch()
    plan, policy = plan_and_policy(epoch, mode)
    assert epoch.replacement_log()

    def clear(_change):
        epoch.begin_replacement_log()
        if error is not None:
            raise error

    epoch.add_change_hook(clear)
    if error is Stop:
        with pytest.raises(Stop):
            apply_intersections(epoch, plan, policy=policy)
    else:
        apply_intersections(epoch, plan, policy=policy)
    assert epoch.replacement_log() == [] and len(epoch.faces) == 7
    assert has_current_intersection_preparation(epoch)


def whole_state(model):
    """The contents of every plain container of the model, records by their repr."""
    return {name: repr(value) for name, value in vars(model).items()
            if type(value) in (dict, list, set) and name != "_change_hooks"}


@MODES
@pytest.mark.parametrize("error", [RuntimeError, Stop])
def test_a_method_hook_survives_a_failed_epoch_application(monkeypatch, mode, error):
    # the old code put a deep copy of the listener into the hook list
    class Listener:
        def __init__(self):
            self.seen = []

        def hear(self, change):
            self.seen.append(change)

    actual = edge_owner._publish_edge_subcurve_preimages

    def fail(model, *args):
        if model is epoch:
            raise error("late step")
        return actual(model, *args)

    epoch, listener, order = new_epoch(), Listener(), []
    plan, policy = plan_and_policy(epoch, mode)
    epoch.add_change_hook(listener.hear)
    epoch.add_change_hook(order.append)
    hooks, called = epoch._change_hooks, list(epoch._change_hooks)
    stores = [value for value in vars(epoch).values() if type(value) is dict]
    records, contents = [dict(store) for store in stores], whole_state(epoch)
    with monkeypatch.context() as patch:
        patch.setattr(edge_owner, "_publish_edge_subcurve_preimages", fail)
        with pytest.raises(error, match="late step"):
            apply_intersections(epoch, plan, policy=policy)
    assert whole_state(epoch) == contents
    for store, before in zip(stores, records):
        assert store.keys() == before.keys() and all(store[key] is before[key] for key in before)
    with pytest.raises(ValueError, match="read-only"):
        next(iter(epoch.vertices.values())).position[0] = 9.
    assert epoch._change_hooks is hooks and len(hooks) == 2
    assert all(now is before for now, before in zip(hooks, called))
    assert listener.seen == order == []
    epoch.add_point(50, 50, 50)
    assert listener.seen == order == [epoch.last_change_set]
    epoch.remove_change_hook(listener.hear)
    epoch.add_point(60, 60, 60)
    assert len(listener.seen) == 1 and len(order) == 2


@MODES
def test_an_interrupt_after_the_last_step_gives_the_permit_back(monkeypatch, mode):
    consume = preparation_epochs._consume_epoch

    def interrupted(model):
        consume(model)
        raise Stop

    epoch = new_epoch()
    before, (plan, policy) = to_dict(epoch), plan_and_policy(epoch, mode)
    with monkeypatch.context() as patch:
        patch.setattr(preparation_epochs, "_consume_epoch", interrupted)
        with pytest.raises(Stop):
            apply_intersections(epoch, plan, policy=policy)
    assert to_dict(epoch) == before
    apply_intersections(epoch, plan, policy=policy)
    assert prepared(epoch)                  # the old code had lost the permit, and with it the preimages


def test_an_ordinary_application_keeps_its_hook_order():
    # not an epoch: the hooks run before the receipts, as on the old code
    model = GeometryModel()
    model.add_plate(model.add_points([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)]))
    model.add_plate(model.add_points([(1, 0, -1), (1, 2, -1), (1, 2, 1), (1, 0, 1)]))
    plan, policy = plan_and_policy(model)
    seen = []

    def hook(_change):
        assert_refused(model, "requires a committed model")
        assert_refused(clone_prepared_geometry(model))                  # no receipts yet
        assert not has_current_intersection_preparation(model)
        seen.append((model.revision, len(model.faces)))

    model.add_change_hook(hook)
    apply_intersections(model, plan, policy=policy)
    assert seen == [(model.revision, 4)]
    assert query_prepared_face_preimages(model).revision == model.revision
