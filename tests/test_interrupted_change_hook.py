"""An exception raised by a change hook does not undo the published edit (decision 235 (coordinator)).

A hook runs after the commit: the revision it sees is public. Rolling the edit back after an
interrupt gave the same revision number to other geometry.
"""

import pytest

from anygeometry import (GeometryError, GeometryModel, apply_intersections, clone_prepared_geometry,
                         plan_intersections, query_prepared_edge_subcurve_preimages)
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


def interrupted_epoch():
    """A preparation epoch whose application was interrupted by a hook: source, epoch, plan, seen."""
    source, *_ = _axis_fixture(cuts=(1.,))
    epoch = clone_prepared_geometry(source, new_preparation_epoch=True)
    _cut(epoch, 3.)
    return source, epoch, *interrupted_apply(epoch)


def interrupted_apply(model):
    plan, seen = plan_intersections(model, tuple(model.faces), policy="connect"), []

    def interrupt(_change):
        seen.append((model.revision, to_dict(model)))
        raise KeyboardInterrupt

    model.add_change_hook(interrupt)
    with pytest.raises(KeyboardInterrupt):
        apply_intersections(model, plan, policy="connect")
    model.remove_change_hook(interrupt)
    return plan, seen


def assert_unprepared(model, plan):
    for query in (query_prepared_face_preimages, query_prepared_edge_subcurve_preimages):
        with pytest.raises(GeometryError, match="requires a complete current preparation"):
            query(model)
    with pytest.raises(GeometryError, match="stale"):
        apply_intersections(model, plan, policy="connect")


def prepare(model):
    apply_intersections(model, plan_intersections(model, tuple(model.faces), policy="connect"), policy="connect")
    binding = query_prepared_face_preimages(model)
    assert binding.revision == model.revision
    assert {face for _, made in binding.face_descendants for face in made} == set(model.faces)
    return binding


def test_an_interrupted_epoch_application_stays_published_and_unprepared():
    # on the old code the epoch went back to 5 faces, and the next edit got the revision of the 7 faces
    _source, epoch, plan, seen = interrupted_epoch()
    [(revision, document)] = seen
    assert (epoch.revision, to_dict(epoch)) == (revision, document) and len(epoch.faces) == 7
    assert_unprepared(epoch, plan)
    epoch.add_point(50, 50, 50)
    assert epoch.revision == revision + 1


def test_a_new_plan_prepares_the_interrupted_epoch():
    _source, epoch, _plan, [(revision, _document)] = interrupted_epoch()
    faces = tuple(epoch.faces)
    binding = prepare(epoch)
    # the published geometry is the source now: the split made by the interrupted call is not traced
    assert epoch.revision == revision and binding.authored_face_ids == faces
    assert all(key == source for key, source in binding.attachment_source_ids)
    following = clone_prepared_geometry(epoch, new_preparation_epoch=True)
    _cut(following, 2.)
    plan, [(revision, document)] = interrupted_apply(following)
    assert (following.revision, to_dict(following)) == (revision, document)
    assert_unprepared(following, plan)
    prepare(following)


def test_a_new_epoch_of_the_untouched_source_keeps_the_full_tracing():
    source, _epoch, _plan, _seen = interrupted_epoch()
    epochs = []
    for origin in (source, _axis_fixture(cuts=(1.,))[0]):
        epoch = clone_prepared_geometry(origin, new_preparation_epoch=True)
        _cut(epoch, 3.)
        epochs.append(prepare(epoch))
    again, never_interrupted = epochs
    assert any(key != origin for key, origin in again.attachment_source_ids)
    for name in ("attachment_source_ids", "epoch_derived_attachment_ids", "face_descendants", "revision"):
        assert getattr(again, name) == getattr(never_interrupted, name)


def test_an_ordinary_hook_exception_leaves_an_epoch_application_as_before():
    made = []
    for fails in (False, True):
        source, *_ = _axis_fixture(cuts=(1.,))
        epoch = clone_prepared_geometry(source, new_preparation_epoch=True)
        _cut(epoch, 3.)

        def fail(_change):
            raise RuntimeError("consumer")

        if fails:
            epoch.add_change_hook(fail)
        binding = prepare(epoch)
        made.append((epoch.revision, binding.face_descendants, binding.attachment_source_ids))
    assert made[0] == made[1]


def test_an_interrupted_ordinary_application_is_unprepared_too():
    model = GeometryModel()
    model.add_plate(model.add_points([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)]))
    model.add_plate(model.add_points([(1, 0, -1), (1, 2, -1), (1, 2, 1), (1, 0, 1)]))
    plan, [(revision, document)] = interrupted_apply(model)
    assert (model.revision, to_dict(model)) == (revision, document) and len(model.faces) == 4
    assert_unprepared(model, plan)
    # an ordinary model goes on through a new preparation epoch, as on the old code
    apply_intersections(model, plan_intersections(model, tuple(model.faces), policy="connect"), policy="connect")
    with pytest.raises(GeometryError, match="unavailable"):
        query_prepared_face_preimages(model)
    prepare(clone_prepared_geometry(model, new_preparation_epoch=True))
