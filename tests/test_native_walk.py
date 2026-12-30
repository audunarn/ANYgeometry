"""The ``walk_classify`` kernel: the Python reference and the compiled kernel agree, refuse the same malformed input before
writing, and the batches of ``TreeUse.known`` that it classifies give the bits of the exact walk.

The compiled kernel is compared only where ``anygeometry._core`` is installed.
"""
import math

import numpy as np
import pytest

from anygeometry import GeometryError, backend, reference
from anygeometry import r4_walk_tree as wt
from anygeometry.reference import walk as reference_walk

try:
    from tests import test_r4_walk_tree as wk
except ImportError:
    import test_r4_walk_tree as wk

INF = math.inf
CORE = backend._CORE
KERNELS = [pytest.param(reference.walk_classify, id="reference"),
           pytest.param(getattr(CORE, "walk_classify", None), id="compiled",
                        marks=pytest.mark.skipif(getattr(CORE, "walk_classify", None) is None, reason="no compiled walk_classify"))]
needs_core = pytest.mark.skipif(getattr(CORE, "walk_classify", None) is None, reason="no compiled walk_classify")


def run(kernel, loops, pieces, uv):
    out = np.full(len(uv), 7.)
    pieces = np.array(pieces, float)
    kernel(np.array(loops, float), pieces if pieces.size else np.empty((0, 7)), np.array(uv, float).reshape(-1, 2), out)
    return out.tolist()


# one piece that crosses v = .5 between heights .2 and .8, with the chart interval .3 <= u <= .4
CROSSING = [1, 0, 1, .2, .8, .3, .4]
FLAT = [1, 0, 1, .1, .1, .9, .95]
# the same two as the second row of a snapshot: the end of a subtree is absolute, so the second leaf ends at 2
SECOND_CROSSING, SECOND_FLAT = [2, *CROSSING[1:]], [2, *FLAT[1:]]
QUERIES = [(.2, .5), (.5, .5), (.35, .5), (.2, 1.5), (math.nan, .5), (.3, .5), (.4, .5), (.2, 0.), (.2, math.nan)]


@pytest.mark.parametrize("kernel", KERNELS)
def test_walk_classify_borrows_buffers_without_copying(kernel):
    inputs = (np.array([0., 1.]), np.array([CROSSING]))
    points = np.array([[.2, .5], [.5, .5], [.35, .5]])
    args = [memoryview(a).toreadonly() for a in (*inputs, points)]
    result = np.full(3, 7.)
    kernel(*args, memoryview(result))
    assert result.tolist() == [1., 0., -1.]
    with pytest.raises((ValueError, BufferError)):
        kernel(*args, memoryview(result).toreadonly())
    before = points.tobytes()
    with pytest.raises(ValueError):
        kernel(*args, memoryview(points.ravel()[:3]))
    assert points.tobytes() == before


@pytest.mark.parametrize("kernel", KERNELS)
def test_one_loop_inclusive_bounds_and_unknowns(kernel):
    assert run(kernel, [0, 1], [CROSSING], QUERIES) == [1., 0., -1., -1., -1., -1., -1., 0., -1.]


@pytest.mark.parametrize("kernel", KERNELS)
def test_a_hole_is_asked_only_inside_the_outer_loop(kernel):
    assert run(kernel, [0, 1, 2], [CROSSING, SECOND_FLAT], [(.2, .5), (.5, .5)]) == [1., 0.]
    assert run(kernel, [0, 1, 2], [CROSSING, SECOND_CROSSING], [(.2, .5), (.5, .5)]) == [0., 0.]
    # a loop without rows is not answered for: unknown, but only when the earlier loops did not decide
    assert run(kernel, [0, 1, 1], [CROSSING], [(.2, .5), (.5, .5)]) == [-1., 0.]
    assert run(kernel, [0, 0], np.empty((0, 7)), [(.2, .5)]) == [-1.]


@pytest.mark.parametrize("kernel", KERNELS)
def test_five_chart_copies_count_once_and_two_are_unknown(kernel):
    none = [-INF, -INF] * 4
    assert run(kernel, [0, 1], [CROSSING + none], QUERIES) == [1., 0., -1., -1., -1., -1., -1., 0., -1.]
    assert run(kernel, [0, 1], [CROSSING + [.3, .4] * 4], [(.2, .5), (.5, .5)]) == [-1., 0.]
    unbounded = [1, -INF, INF, .2, .8, -INF, INF] + [-INF, INF] * 4          # an unbounded piece is always touched
    assert run(kernel, [0, 1], [unbounded], [(.2, .5)]) == [-1.]


@pytest.mark.parametrize("kernel", KERNELS)
def test_children_are_entered_in_preorder_and_skipped_with_their_piece(kernel):
    # parent touches u = .35; its halves: the first one crosses and lies right of it, the second one is clear of v = .5
    parent, first, second = [3, 0, 1, .2, .8, .3, .4], [2, 0, 1, .2, .8, .5, .6], [3, 0, .4, .2, .8, .5, .6]
    assert run(kernel, [0, 3], [parent, first, second], [(.35, .5), (.2, .5), (.7, .5)]) == [1., 1., 0.]
    # children of a piece that v misses are never entered, whatever they hold
    assert run(kernel, [0, 3], [[3, .6, 1, .2, .8, .3, .4], first, second], [(.35, .5)]) == [0.]


@pytest.mark.parametrize("kernel", KERNELS)
def test_visits_per_loop_are_limited(kernel):
    assert reference_walk.VISITS == wt._VISITS
    def flat(first, last):
        return [[index + 1, 0, 1, .1, .1, .9, .95] for index in range(first, last)]
    for count, expected in ((wt._VISITS, 0.), (wt._VISITS + 1, -1.)):
        assert run(kernel, [0, count], flat(0, count), [(.2, .5)]) == [expected]
    # the limit is per loop: a crossing piece and as many flat ones as the limit allows, then a hole of as many again
    rows = [CROSSING, *flat(1, wt._VISITS), *flat(wt._VISITS, 2*wt._VISITS)]
    assert run(kernel, [0, wt._VISITS, 2*wt._VISITS], rows, [(.2, .5)]) == [1.]


def _malformed():
    ok = np.array([CROSSING])
    two = np.array([[2, 0, 1, .2, .8, .3, .4], [2, 0, 1, .2, .8, .3, .4]])
    def piece(column, value):
        changed = ok.copy()
        changed[0, column] = value
        return [0, 1], changed
    cases = {
        "width": ([0, 1], np.zeros((1, 6))), "width of 9": ([0, 1], np.zeros((1, 9))),
        "one offset": ([0], ok), "offsets not from 0": ([1, 1], ok), "offsets short": ([0, 0], ok),
        "offsets long": ([0, 2], ok), "offsets fractional": ([0, .5], ok), "offsets nan": ([0, math.nan], ok),
        "offsets decreasing": ([0, 2, 1], two), "offsets inf": ([0, INF], ok),
        "end is the piece": piece(0, 0), "end beyond": piece(0, 2), "end fractional": piece(0, .5), "end nan": piece(0, math.nan),
        "end negative": piece(0, -1), "end huge": piece(0, 1e300),
        "low nan": piece(1, math.nan), "low above high": piece(1, 2.), "high nan": piece(2, math.nan),
        "height inf": piece(3, INF), "height nan": piece(4, math.nan),
        "side nan": piece(5, math.nan), "side reversed": piece(5, .5), "side right nan": piece(6, math.nan),
        # inside one loop: the child (row 1) of a parent that ends at 2 ends at 3
        "child crosses its parent in the loop": (
            [0, 3], np.array([[2, 0, 1, .2, .8, .3, .4], [3, 0, 1, .2, .8, .3, .4], [3, 0, 1, .2, .8, .3, .4]])),
        # beyond the loop: the parent and its child end at 3, loop 0 ends at 2
        "subtree runs beyond its loop": (
            [0, 2, 3], np.array([[3, 0, 1, .2, .8, .3, .4], [3, 0, 1, .2, .8, .3, .4], [3, 0, 1, .2, .8, .3, .4]])),
        "nesting leaves its parent": ([0, 1, 2], np.array([[2, 0, 1, .2, .8, .3, .4], [3, 0, 1, .2, .8, .3, .4]])),
        "child ends past the loop": ([0, 1, 2], np.array([[1, 0, 1, .2, .8, .3, .4], [3, 0, 1, .2, .8, .3, .4]])),
    }
    return [pytest.param(*case, id=name) for name, case in cases.items()]


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("loops, pieces", _malformed())
def test_malformed_snapshots_are_refused_before_anything_is_written(kernel, loops, pieces):
    out = np.full(2, 7.)
    with pytest.raises(ValueError):
        kernel(np.array(loops, float), np.array(pieces, float), np.array([[.2, .5], [.5, .5]]), out)
    assert out.tolist() == [7., 7.]


@pytest.mark.parametrize("kernel", KERNELS)
def test_malformed_buffers_are_refused(kernel):
    loops, pieces, uv = np.array([0., 1.]), np.array([CROSSING], float), np.array([[.2, .5], [.5, .5]])
    for out in (np.full(1, 7.), np.full(3, 7.), np.full((2, 1), 7.), np.full(2, 7.)[::1][:0]):
        with pytest.raises(ValueError):
            kernel(loops, pieces, uv, out)
        assert np.all(out == 7.)
    bad = np.full(2, 7.)
    with pytest.raises(ValueError):
        kernel(loops, pieces, np.array([.2, .5, .5, .5]), bad)
    with pytest.raises(ValueError):
        kernel(loops, pieces, np.zeros((2, 3)), bad)
    with pytest.raises(ValueError):
        kernel(np.zeros((1, 2)), pieces, uv, bad)
    with pytest.raises(ValueError):
        kernel(loops, pieces[0], uv, bad)
    with pytest.raises((TypeError, ValueError, BufferError)):
        kernel(loops, pieces.astype(np.float32), uv, bad)
    with pytest.raises((TypeError, ValueError, BufferError)):
        kernel(loops, pieces, np.asfortranarray(np.zeros((4, 2)))[:2], bad)
    with pytest.raises((TypeError, ValueError, BufferError)):
        locked = np.full(2, 7.)
        locked.flags.writeable = False
        kernel(loops, pieces, uv, locked)
    assert bad.tolist() == [7., 7.]


@pytest.mark.parametrize("kernel", KERNELS)
def test_an_output_that_overlaps_an_input_is_refused(kernel):
    shared = np.zeros(8)
    shared[:4] = (.2, .5, .5, .5)
    uv, out = shared[:4].reshape(2, 2), shared[2:4]
    with pytest.raises(ValueError):
        kernel(np.array([0., 1.]), np.array([CROSSING], float), uv, out)
    assert shared[:4].tolist() == [.2, .5, .5, .5]
    block = np.zeros(10)
    block[:2] = 0, 1
    block[2:9] = CROSSING
    with pytest.raises(ValueError):
        kernel(block[:2], block[2:9].reshape(1, 7), np.array([[.2, .5], [.5, .5]]), block[8:10])


@needs_core
def test_compiled_and_reference_agree_on_random_trees():
    random = np.random.default_rng(4)
    for copies in (1, 5):
        for _ in range(40):
            rows, loops = [], [0]
            for _loop in range(int(random.integers(1, 4))):
                # a random binary tree per root, in preorder
                def grow(depth):
                    at = len(rows)
                    low = float(random.uniform(0, .6))
                    rows.append([0, low, low + float(random.uniform(.2, .5)), *random.uniform(0, 1, 2),
                                 *(v for _ in range(copies) for v in sorted(random.uniform(-.2, 1.2, 2)))])
                    if depth < 3 and random.random() < .5:
                        grow(depth + 1)
                        grow(depth + 1)
                    rows[at][0] = len(rows)
                for _root in range(int(random.integers(1, 5))):
                    grow(0)
                loops.append(len(rows))
            pieces = np.array(rows, float)
            uv = random.uniform(-.05, 1.05, (200, 2))
            first, second = np.full(200, 7.), np.full(200, 7.)
            reference.walk_classify(np.array(loops, float), pieces, uv, first)
            CORE.walk_classify(np.array(loops, float), pieces, uv, second)
            assert first.tobytes() == second.tobytes()
            assert {-1., 0., 1.} >= set(first.tolist())


# ---------------------------------------------------------------- the tree and the projection


def _batch(model, face, world, random):
    """36 points, more than ``_NATIVE_BATCH``."""
    return np.array([world(.9, 1.), world(.4, .5+.2*math.cos(.4)), world(.8, .65), world(.5, 1.), world(.85, .7),
                     world(2., 1.), *wk.scatter(model, face, random, 30)])


def _bits(found):
    return [(p.tobytes(), uv.tobytes(), float(d).hex()) for p, uv, d in zip(*found)]


def _pieces(tree):
    return [part.tobytes() for part in tree.snapshot()]


@pytest.fixture
def dispatched(monkeypatch):
    """The sizes of the batches that ``TreeUse.known`` gives to the kernel."""
    calls, real = [], backend._native_walk_classify
    monkeypatch.setattr(backend, "_native_walk_classify", lambda *arguments: (calls.append(len(arguments[2])), real(*arguments))[1])
    return calls


@needs_core
@pytest.mark.parametrize("kind", ["sector", "panel", "sector with hole", "panel with hole"])
def test_projection_of_a_warm_batch_is_the_exact_walk(monkeypatch, dispatched, kind):
    model, face, world = wk.panel() if kind.startswith("panel") else wk.sector()
    if kind.endswith("hole"):
        wk.with_hole(model, face)
    points = _batch(model, face, world, np.random.default_rng(5))
    assert len(points) >= wt._NATIVE_BATCH
    wk.quick_edges(monkeypatch)
    expected = wk.walked(monkeypatch, model, face, points)
    for _ in range(4):                      # cold, tree without loops, then warm: the kernel classifies from the third
        warm = len(dispatched)
        assert _bits(model.project_to_face_many(face, points)) == expected
    assert len(dispatched) > warm and dispatched[-1] == len(points)


@needs_core
def test_cut_cone_matches_uncached_projection_at_the_batch_limit(monkeypatch, dispatched):
    # The cone and plate from test_r4_walk_tree, without constructing the other two assemblies.
    doc = wk._cut(wk.cone(1.2, 0., 3., origin=(0, 0, -1.5), circumferential_segments=4),
                  [(-2.8, -3, .6), (2.8, -3, -1.4), (2.8, 3, -1.4), (-2.8, 3, .6)])
    model = wk.from_dict(doc)
    face = wk.cut_faces(model, 1)[0]
    surface = model.faces[face].surface
    assert type(surface) is wk.Cone
    # Pick the interior side of the cut so no nearest-edge substitute is needed.
    domain = model._material_domain(face)
    points = [surface.evaluate(u, v) for v in (.2, .8) for u in (.2, .5, .8)
              if domain.contains_uv(np.array([u, v]), model.tolerance.length, boundary=False)]
    assert points
    expected = wk.walked(monkeypatch, model, face, points)
    for _ in range(2):
        model.project_to_face_many(face, points)
    batch = [points[i % len(points)] for i in range(wt._NATIVE_BATCH)]
    assert _bits(model.project_to_face_many(face, batch)) == [expected[i % len(points)] for i in range(len(batch))]
    assert dispatched == [len(batch)]


@needs_core
def test_deferred_answers_refine_the_tree_like_holds_in_order(monkeypatch):
    model, face, world = wk.sector()
    wk.quick_edges(monkeypatch)
    for _ in range(3):                      # the one hold that a single point keeps
        model.project_to_face(face, world(.9, 1.))
    made = wk.tree_of(model, face)
    assert type(made) is wt.WalkTree
    points = _batch(model, face, world, np.random.default_rng(9))
    uv = np.array(wk.feet(model, face, points))
    first = wk.feet(model, face, [world(.9, 1.)])[0]

    def warmed():
        tree = wt.WalkTree(made.support, made.bounds, made.tolerance)
        assert tree.holds(*first) is not None
        return tree
    kernel_tree, plain_tree = warmed(), warmed()
    assert _pieces(kernel_tree) == _pieces(plain_tree)
    start = kernel_tree.count
    codes = np.full(len(uv), 7.)
    backend.walk_classify(*kernel_tree.snapshot(), uv, codes)
    assert -1. in codes and {0., 1.} & set(codes.tolist())      # some are deferred and some are not
    answers = wt.TreeUse._classified(kernel_tree, uv)
    assert answers == [plain_tree.holds(u, v) for u, v in uv.tolist()]
    assert kernel_tree.count == plain_tree.count and kernel_tree.count > start      # the deferred ones kept pieces
    assert _pieces(kernel_tree) == _pieces(plain_tree)


@needs_core
def test_a_rolled_back_transaction_leaves_the_answers_of_the_walk(monkeypatch, dispatched):
    model, face, world = wk.sector()
    points = _batch(model, face, world, np.random.default_rng(9))
    wk.quick_edges(monkeypatch)
    expected = wk.walked(monkeypatch, model, face, points)
    for _ in range(3):
        assert _bits(model.project_to_face_many(face, points)) == expected
    before = wk.tree_of(model, face)
    assert type(before) is wt.WalkTree
    with pytest.raises(RuntimeError, match="roll back"):
        with model.transaction():
            model.add_point(9., 9., 9.)
            assert wt.TreeUse.of(model, face) is None
            raise RuntimeError("roll back")
    assert wk.tree_of(model, face) is None
    for _ in range(4):                      # the trees are built again, then the kernel classifies from the third
        assert _bits(model.project_to_face_many(face, points)) == expected
    after = wk.tree_of(model, face)
    assert type(after) is wt.WalkTree and after is not before
    assert dispatched and dispatched[-1] == len(points)


def test_a_cold_tree_has_no_snapshot_and_a_hole_loop_not_reached_keeps_it_cold(monkeypatch):
    model, face, world = wk.panel()
    wk.with_hole(model, face)
    wk.quick_edges(monkeypatch)
    model.project_to_face_many(face, np.array([world(.5, .5)]))
    model.project_to_face_many(face, np.array([world(.5, .5)]))
    tree = wk.tree_of(model, face)
    fresh = wt.WalkTree(tree.support, tree.bounds, tree.tolerance)
    assert fresh.snapshot() is None
    assert fresh.holds(*wk.feet(model, face, [world(2., 1.)])[0]) is False and 1 not in fresh.loops
    assert fresh.snapshot() is None
    fresh.holds(*wk.feet(model, face, [world(.5, 1.)])[0])
    pieces = fresh.snapshot()
    assert pieces is not None
    assert pieces[0][0] == 0 and pieces[0][-1] == len(pieces[1]) and pieces[1].shape[1] == 5+2*len(fresh.copies)


def _warm_tree_and_uv():
    model, face, world = wk.sector()
    tree = wt.WalkTree.of(model._material_domain(face), model.faces[face].surface, model.tolerance.length)
    points = [world(a, 1.) for a in np.linspace(.5, 1., 36)]
    uv = np.array(wk.feet(model, face, points))
    assert tree.holds(*uv[0].tolist()) is True
    return tree, uv


def test_the_python_backend_a_small_batch_and_a_cold_tree_keep_the_route_of_holds(monkeypatch):
    tree, uv = _warm_tree_and_uv()
    with monkeypatch.context() as patch:
        patch.setattr(backend, "_CORE", None)
        assert wt.TreeUse._classified(tree, uv) is None                 # pure Python
    with monkeypatch.context() as patch:
        patch.setattr(backend, "_CORE", object())
        patch.setattr(backend, "_native_walk_classify", lambda *arguments: pytest.fail("kernel called"))
        assert wt.TreeUse._classified(tree, uv[:3]) is None             # below the batch size: also the singleton
        assert wt.TreeUse._classified(tree, uv[:wt._NATIVE_BATCH-1]) is None
        cold = wt.WalkTree(tree.support, tree.bounds, tree.tolerance)
        assert wt.TreeUse._classified(cold, uv) is None                 # nothing kept yet
        patch.setattr(wt, "_VISITS", wt._VISITS // 2)                   # the kernel limits visits to its own 1024
        assert wt.TreeUse._classified(tree, uv) is None


def _fake_kernel(patch, codes, calls=None):
    """A kernel that answers ``codes`` in a backend that has a compiled core."""
    def kernel(loops, pieces, uv, out):
        if calls is not None:
            calls.append(len(uv))
        out[:] = codes
    patch.setattr(backend, "_CORE", object())
    patch.setattr(backend, "_native_walk_classify", kernel)


def test_unresolved_holds_are_asked_in_order_and_their_errors_propagate(monkeypatch):
    tree, uv = _warm_tree_and_uv()
    uv = uv[:20]
    codes = [1., -1., 0., -1.] * 5
    asked = []

    def holds(self, u, v):
        asked.append((u, v))
        return None if len(asked) == 2 else True
    with monkeypatch.context() as patch:
        _fake_kernel(patch, codes)
        patch.setattr(wt.WalkTree, "holds", holds)
        answers = wt.TreeUse._classified(tree, uv)
        assert asked == [tuple(row) for row, code in zip(uv.tolist(), codes) if code == -1.]
        assert answers == [{1.: True, 0.: False}.get(code, True if index != 3 else None) for index, code in enumerate(codes)]
        asked.clear()

        def refuse(self, u, v):
            asked.append((u, v))
            if len(asked) == 2:
                raise GeometryError("the walk refuses")
            return True
        patch.setattr(wt.WalkTree, "holds", refuse)
        with pytest.raises(GeometryError, match="the walk refuses"):
            wt.TreeUse._classified(tree, uv)
        assert len(asked) == 2              # the third unresolved row was never asked


@pytest.mark.parametrize("bad", [2., -2., .5, math.nan, INF, -INF])
def test_an_invalid_code_raises_before_any_hold_is_asked(monkeypatch, bad):
    tree, uv = _warm_tree_and_uv()
    uv = uv[:20]
    codes = [-1., 1., 0., -1.] * 5
    codes[7] = bad
    with monkeypatch.context() as patch:
        _fake_kernel(patch, codes)
        patch.setattr(wt.WalkTree, "holds", lambda self, u, v: pytest.fail("holds asked"))
        with pytest.raises(ValueError, match="walk_classify"):
            wt.TreeUse._classified(tree, uv)


def test_a_stale_extension_is_refused_when_the_kernel_is_used(monkeypatch):
    with pytest.raises(ImportError, match="rebuild"):
        backend._stale_walk_classify(None, None, None, None)
    tree, uv = _warm_tree_and_uv()
    with monkeypatch.context() as patch:
        patch.setattr(backend, "_CORE", object())
        patch.setattr(backend, "_native_walk_classify", backend._stale_walk_classify)
        with pytest.raises(ImportError, match="rebuild"):
            wt.TreeUse._classified(tree, uv)


@needs_core
@pytest.mark.parametrize("target", ["export", "extension"])
def test_changed_classifier_cannot_report_a_false_positive(monkeypatch, target):
    tree, uv = _warm_tree_and_uv()
    owner = backend if target == "export" else CORE
    monkeypatch.setattr(owner, "walk_classify", lambda loops, pieces, points, out: out.fill(1.))
    with pytest.raises(RuntimeError, match="binding changed"):
        wt.TreeUse._classified(tree, uv)


def test_backend_keeps_the_reference_namespace_and_rejects_a_replaced_kernel(monkeypatch):
    from anygeometry._planning_manifest import reference_namespace
    from anygeometry._planning_qualification import QualificationDecline

    assert reference_namespace() is reference.bspline
    assert backend._RUNTIME_PYTHON_GLOBALS is vars(reference.bspline)
    with monkeypatch.context() as patch:
        patch.setattr(backend, "_RUNTIME_PYTHON_GLOBALS", None)
        with pytest.raises(QualificationDecline):
            reference_namespace()
    with monkeypatch.context() as patch:
        patch.setattr(backend, "bspline_evaluate", lambda *args: None)
        with pytest.raises(QualificationDecline):
            reference_namespace()
    if CORE is not None:
        with monkeypatch.context() as patch:
            patch.setattr(CORE, "bspline_evaluate", lambda *args: None)
            patch.setattr(backend, "bspline_evaluate", CORE.bspline_evaluate)
            with pytest.raises(QualificationDecline):
                reference_namespace()
