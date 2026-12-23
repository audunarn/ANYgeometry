"""An exception raised by a change hook does not undo the published edit (decision 235 (coordinator)).

A hook runs after the commit: the revision it sees is public. Rolling the edit back after an
interrupt gave the same revision number to other geometry.
"""

import pytest

from anygeometry import GeometryModel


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


def test_a_refused_commit_still_rolls_back(monkeypatch):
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
