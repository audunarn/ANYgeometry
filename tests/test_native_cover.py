"""The ``cover_count`` kernel: the Python reference and the compiled kernel agree with ``LoopCover.count`` and an exact oracle,
refuse malformed input before writing, and the warm paths that use it (a batch of projected points, the stations of an
intersection curve) give the answers of the exact walk.

The compiled kernel is compared only where ``anygeometry._core`` is installed.
"""
import dataclasses
import math
import random
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import backend, reference
from anygeometry import r4_loop_cover as lc

try:
    from tests import test_r4_station_cover as sc
except ImportError:
    import test_r4_station_cover as sc

base = sc.base
CORE = backend._CORE
_COMPILED = getattr(CORE, "cover_count", None)
KERNELS = [pytest.param(reference.cover_count, id="reference"),
           pytest.param(_COMPILED, id="compiled",
                        marks=pytest.mark.skipif(_COMPILED is None, reason="no compiled cover_count"))]
needs_core = pytest.mark.skipif(_COMPILED is None, reason="no compiled cover_count")

UP, DOWN = math.inf, -math.inf
# The rectangle of test_r4_station_cover.test_counting_copies: rows (u low, u high, v low, v high, v at start, v at end).
SQUARE = ((.2, .2, .1, .9, .1, .9), (.2, .6, .9, .9, .9, .9), (.6, .6, .1, .9, .9, .1), (.2, .6, .1, .1, .1, .1))
SHIFTED = tuple((left+.1, right+.1, *rest) for left, right, *rest in SQUARE)


def run(kernel, copies, queries, width=4):
    out = np.full(len(queries), 7.)
    rows = np.array(copies, float).reshape(len(copies), -1, 6)
    kernel(rows, np.array(queries, float).reshape(-1, width), out)
    return out.tolist()


def above(value):
    return math.nextafter(value, UP)


def below(value):
    return math.nextafter(value, DOWN)


def oracle(copies, box):
    """The scan of ``LoopCover.count`` in exact rationals: -1 for a box that meets a row."""
    low_u, high_u, low_v, high_v = map(Fraction, box)
    if not (low_u <= high_u and low_v <= high_v):
        return -1
    holding = 0
    for rows in copies:
        odd = False
        for left, right, low, high, first, last in (tuple(map(Fraction, row)) for row in rows):
            if high_v < low or low_v > high:
                continue
            if high_u < left:
                odd ^= (first > low_v) != (last > low_v)
            elif low_u <= right:
                return -1
        holding += odd
    return holding


@pytest.mark.parametrize("kernel", KERNELS)
def test_cover_count_borrows_buffers_without_copying(kernel):
    inputs = (np.array([SQUARE]),)
    points = np.array([[.2, .5], [.5, .5], [.35, .5]])
    args = [memoryview(a).toreadonly() for a in (*inputs, points)]
    result = np.full(3, 7.)
    kernel(*args, memoryview(result))
    assert result.tolist() == [-1., 1., 1.]
    with pytest.raises((ValueError, BufferError)):
        kernel(*args, memoryview(result).toreadonly())
    before = points.tobytes()
    with pytest.raises(ValueError):
        kernel(*args, memoryview(points.ravel()[:3]))
    assert points.tobytes() == before


@pytest.mark.parametrize("kernel", KERNELS)
def test_closed_boundaries_and_the_next_binary64_number(kernel):
    boxes = [(.3, .4, .3, .4), (.0, .1, .3, .4), (.7, .8, .3, .4),
             (.2, .2, .3, .3), (below(.2), below(.2), .3, .3), (above(.2), above(.2), .3, .3),    # the left edge of the rows
             (.6, .6, .3, .3), (above(.6), above(.6), .3, .3), (below(.6), below(.6), .3, .3),    # the right edge
             (.4, .4, .9, .9), (.4, .4, above(.9), above(.9)), (.4, .4, below(.9), below(.9)),    # the top
             (.4, .4, .1, .1), (.4, .4, below(.1), below(.1)), (.4, .4, above(.1), above(.1)),
             (.3, .4, .85, .95), (.3, .4, above(.9), 1.), (.1, .3, .3, .4), (0., 1., 0., 1.)]
    assert run(kernel, [SQUARE], boxes) == [oracle([SQUARE], box) for box in boxes]
    assert run(kernel, [SQUARE], boxes) == [1, 0, 0, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, -1, -1]
    # a point is a box of no area
    points = [(box[0], box[2]) for box in boxes]
    assert run(kernel, [SQUARE], points, width=2) == [oracle([SQUARE], (u, u, v, v)) for u, v in points]


@pytest.mark.parametrize("kernel", KERNELS)
def test_overlapping_copies_count_and_a_touch_in_any_copy_is_unresolved(kernel):
    boxes = [(.4, .5, .3, .4), (.21, .29, .3, .4), (.65, .69, .3, .4), (.1, .15, .3, .4), (.25, .35, .3, .4)]
    assert run(kernel, [SQUARE, SHIFTED], boxes) == [2, 1, 1, 0, -1]
    assert run(kernel, [SQUARE, SHIFTED], [(.25, .35)], width=2) == [1]
    assert run(kernel, [SHIFTED, SQUARE], boxes) == [2, 1, 1, 0, -1]
    assert run(kernel, [SQUARE, SQUARE, SHIFTED], [(.4, .5, .3, .4)]) == [3]


@pytest.mark.parametrize("kernel", KERNELS)
def test_unordered_and_unknown_queries_are_unresolved_not_errors(kernel):
    nan = math.nan
    boxes = [(.4, .3, .3, .4), (.3, .4, .4, .3), (nan, .4, .3, .4), (.3, nan, .3, .4), (.3, .4, nan, .4), (.3, .4, .3, nan),
             (DOWN, DOWN, .3, .4), (UP, UP, .3, .4), (.3, .4, UP, UP), (DOWN, UP, DOWN, UP)]
    assert run(kernel, [SQUARE], boxes) == [-1, -1, -1, -1, -1, -1, 0, 0, 0, -1]
    assert run(kernel, [SQUARE], [(nan, .3), (.3, nan), (UP, .3), (.3, DOWN)], width=2) == [-1, -1, 0, 0]


@pytest.mark.parametrize("kernel", KERNELS)
def test_empty_cases(kernel):
    assert run(kernel, [SQUARE], []) == []
    for rows in (np.empty((0, 0, 6)), np.empty((0, 4, 6)), np.empty((1, 0, 6)), np.empty((3, 0, 6))):
        out = np.full(2, 7.)
        kernel(rows, np.array([(.3, .4, .3, .4), (.3, .4, .5, .5)]), out)
        assert out.tolist() == [0., 0.]
    out = np.full(0, 7.)
    kernel(np.array([SQUARE], float), np.empty((0, 2)), out)


@pytest.mark.parametrize("kernel", KERNELS)
def test_a_random_sample_matches_the_exact_oracle(kernel):
    rng = random.Random(3)
    edges = sorted({.0, .1, .2, .3, .6, .7, .9, 1., *(f(x) for x in (.2, .6, .9, .1, .3) for f in (above, below))})
    copies = [SQUARE, SHIFTED]
    boxes = []
    for _ in range(400):
        (a, b), (c, d) = sorted(rng.sample(edges, 2)), sorted(rng.sample(edges, 2))
        boxes.append((a, b, c, d))
    assert run(kernel, copies, boxes) == [oracle(copies, box) for box in boxes]
    points = [(rng.choice(edges), rng.choice(edges)) for _ in range(200)]
    assert run(kernel, copies, points, width=2) == [oracle(copies, (u, u, v, v)) for u, v in points]


def _malformed():
    def changed(copy, column, value):
        rows = np.array([SQUARE], float)
        rows[0, copy, column] = value
        return rows
    cases = {
        "columns": np.zeros((1, 4, 5)), "columns 7": np.zeros((1, 4, 7)), "two axes": np.zeros((4, 6)), "four axes": np.zeros((1, 1, 4, 6)),
        "u low nan": changed(0, 0, math.nan), "u high nan": changed(0, 1, math.nan), "v low nan": changed(1, 2, math.nan),
        "v high nan": changed(1, 3, math.nan), "u reversed": changed(0, 0, .5), "v reversed": changed(1, 2, 2.),
        "start inf": changed(2, 4, UP), "end nan": changed(2, 5, math.nan), "end -inf": changed(3, 5, DOWN),
    }
    return [pytest.param(rows, id=name) for name, rows in cases.items()]


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("rows", _malformed())
def test_malformed_rows_are_refused_before_anything_is_written(kernel, rows):
    out = np.full(2, 7.)
    with pytest.raises(ValueError):
        kernel(rows, np.array([(.3, .4, .3, .4), (.0, .1, .3, .4)]), out)
    assert out.tolist() == [7., 7.]


@pytest.mark.parametrize("kernel", KERNELS)
def test_malformed_buffers_are_refused(kernel):
    rows, queries = np.array([SQUARE], float), np.array([(.3, .4, .3, .4), (.0, .1, .3, .4)])
    for out in (np.full(1, 7.), np.full(3, 7.), np.full((2, 1), 7.), np.full(2, 7.)[:0]):
        with pytest.raises(ValueError):
            kernel(rows, queries, out)
        assert np.all(out == 7.)
    bad = np.full(2, 7.)
    for width in (1, 3, 5):
        with pytest.raises(ValueError):
            kernel(rows, np.zeros((2, width)), bad)
    with pytest.raises(ValueError):
        kernel(rows, queries[0], bad)
    with pytest.raises((TypeError, ValueError, BufferError)):
        kernel(rows.astype(np.float32), queries, bad)
    with pytest.raises((TypeError, ValueError, BufferError)):
        kernel(rows, queries.astype(np.float32), bad)
    with pytest.raises((TypeError, ValueError, BufferError)):
        kernel(rows, np.asfortranarray(np.zeros((4, 4)))[:2], bad)
    with pytest.raises((TypeError, ValueError, BufferError)):
        kernel(np.zeros((1, 8, 6))[:, ::2], queries, bad)
    with pytest.raises((TypeError, ValueError, BufferError)):
        locked = np.full(2, 7.)
        locked.flags.writeable = False
        kernel(rows, queries, locked)
    # not aligned to a double
    raw = bytearray(8*24+1)
    shifted = np.frombuffer(raw, dtype=np.float64, count=24, offset=1).reshape(1, 4, 6)
    assert not shifted.flags.aligned
    with pytest.raises((TypeError, ValueError, BufferError)):
        kernel(shifted, queries, bad)
    out_raw = bytearray(8*2+1)
    with pytest.raises((TypeError, ValueError, BufferError)):
        kernel(rows, queries, np.frombuffer(out_raw, dtype=np.float64, count=2, offset=1))
    assert bad.tolist() == [7., 7.] and set(out_raw) == {0}


@pytest.mark.parametrize("kernel", KERNELS)
def test_an_output_that_overlaps_an_input_is_refused(kernel):
    shared = np.zeros(8)
    shared[:4] = (.3, .4, .3, .4)
    with pytest.raises(ValueError):
        kernel(np.array([SQUARE], float), shared[:4].reshape(1, 4), shared[3:4])
    assert shared[:4].tolist() == [.3, .4, .3, .4]
    block = np.zeros(24 + 8)
    block[:24] = np.array([SQUARE], float).reshape(-1)
    block[24:] = 7.
    with pytest.raises(ValueError):
        kernel(block[:24].reshape(1, 4, 6), np.array([(.3, .4, .3, .4)]), block[23:24])
    assert block[23] == .1 and np.all(block[24:] == 7.)


@needs_core
def test_compiled_and_reference_agree_bit_for_bit_on_random_rows():
    rng = np.random.default_rng(6)
    for copies in (1, 2, 5):
        per = 12
        left = np.sort(rng.uniform(-.2, 1.2, (copies, per, 2)), axis=2)
        low = np.sort(rng.uniform(0, 1, (copies, per, 2)), axis=2)
        rows = np.concatenate([left, low, rng.uniform(0, 1, (copies, per, 2))], axis=2)
        for queries in (np.sort(rng.uniform(-.1, 1.1, (150, 2, 2)), axis=2).reshape(150, 4),
                        rng.uniform(-.1, 1.1, (150, 2))):
            first, second = np.full(150, 7.), np.full(150, 7.)
            reference.cover_count(rows, np.ascontiguousarray(queries), first)
            _COMPILED(rows, np.ascontiguousarray(queries), second)
            assert first.tobytes() == second.tobytes()


# ------------------------------------------------------------------------------------------------ LoopCover and its pack


@needs_core
def test_count_of_a_cover_is_the_python_scan_and_packs_its_rows_once(monkeypatch):
    domain, world = sc._domain(base.SHAPES["two and two arcs"])
    cover = dataclasses.replace(sc._warm(domain, world))          # the same boxes, not yet packed
    assert cover.packed is None
    rng = random.Random(1)
    rows = [row for copy in cover.copies for row in copy]
    levels = sorted({value for row in rows for value in row[2:]})
    boxes = [(*sorted(rng.uniform(-.1, 1.1) for _ in range(2)),
              *sorted(rng.choice(levels)+rng.choice((0., 1e-9, -1e-9)) for _ in range(2))) for _ in range(300)]
    boxes += [(row[0], row[0], row[2], row[2]) for row in rows[:20]] + [(row[1], row[1], row[3], row[3]) for row in rows[:20]]
    boxes += [(k/40, k/40, .5, .5) for k in range(41)]
    with monkeypatch.context() as patch:
        calls, real = [], backend._native_cover_count
        patch.setattr(backend, "_native_cover_count", lambda *arguments: (calls.append(1), real(*arguments))[1])
        native = [cover.count(*box) for box in boxes]
        assert len(calls) == len(boxes) and type(cover.packed) is bytes
        packed = cover.packed
        cover.count(*boxes[0])
        assert cover.packed is packed                         # packed once
    with monkeypatch.context() as patch:
        patch.setattr(backend, "_CORE", None)
        patch.setattr(backend, "_native_cover_count", lambda *arguments: pytest.fail("kernel called"))
        assert native == [cover.count(*box) for box in boxes]
    assert {None, 0, 1} <= set(native)
    expected = (oracle(cover.copies, box) for box in boxes)
    assert native == [None if count < 0 else count for count in expected]


@needs_core
def test_the_pack_is_no_part_of_the_value_and_is_fresh_after_a_replacement():
    cover = lc.LoopCover((SQUARE, SHIFTED), (0, 1, 2, 3), (None,)*4, 1e-9, True)
    plain = lc.LoopCover((SQUARE, SHIFTED), (0, 1, 2, 3), (None,)*4, 1e-9, True)
    assert cover.count(.4, .5, .3, .4) == 2 and type(cover.packed) is bytes and plain.packed is None
    assert cover == plain and hash(cover) == hash(plain) and "packed" not in repr(cover)
    assert dataclasses.replace(cover, proved=False).packed is None
    one = dataclasses.replace(cover, copies=(SQUARE,))
    assert one.packed is None and one.count(.4, .5, .3, .4) == 1 and len(one.packed) == len(cover.packed)//2
    with pytest.raises(TypeError, match="packed"):
        dataclasses.replace(cover, packed=b"")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cover.proved = False


@needs_core
def test_mutable_containers_cannot_leave_a_stale_snapshot(monkeypatch):
    monkeypatch.setattr(backend, "_native_cover_count", lambda *args: pytest.fail("mutable rows packed"))
    for copies in ([SQUARE], (list(SQUARE),)):
        cover = dataclasses.replace(_one(), copies=copies)
        assert cover.count(.21, .29, .3, .4) == 1
        if isinstance(copies, list):
            copies[0] = SHIFTED
        else:
            copies[0][:] = SHIFTED
        assert cover.count(.21, .29, .3, .4) == 0


@needs_core
def test_numbers_that_are_not_binary64_are_compared_exactly_in_python(monkeypatch):
    third = Fraction(1, 3)
    exact = lc.LoopCover((((third, third, Fraction(1, 10), Fraction(9, 10), Fraction(1, 10), Fraction(9, 10)),
                           (third, Fraction(3, 5), Fraction(9, 10), Fraction(9, 10), Fraction(9, 10), Fraction(9, 10)),
                           (Fraction(3, 5), Fraction(3, 5), Fraction(1, 10), Fraction(9, 10), Fraction(9, 10), Fraction(1, 10)),
                           (third, Fraction(3, 5), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10))),),
                         (0, 1, 2, 3), (None,)*4, 1e-9, True)
    monkeypatch.setattr(backend, "_native_cover_count", lambda *arguments: pytest.fail("kernel called"))
    assert exact.count(.4, .5, .3, .4) == 1 and exact.packed is False
    assert exact.count(.3333333333333333, .3333333333333333, .3, .3) == 0           # a float just below one third
    assert exact.count(.33333333333333337, .5, .3, .3) == 1                         # and just above
    assert exact.count(third, third, .3, .3) is None                                # an exact one third touches
    ints = lc.LoopCover((SQUARE,), (0, 1, 2, 3), (None,)*4, 1e-9, True)
    assert ints.count(Fraction(3, 10), Fraction(2, 5), 0.3, 0.4) == 1 and ints.count(0, 1, 0, 1) is None
    for rows in (((.2, .2, .1, .9, .1, math.nan),), ((.5, .2, .1, .9, .1, .9),), [list(SQUARE[0])], ((.2, .2, .1, .9, 1, 1),)):
        odd = lc.LoopCover((rows,), (0,), (None,), 1e-9, True)
        odd.count(.3, .4, .3, .4)
        assert odd.packed is False


# ---------------------------------------------------------------------------------------------- the warm paths


@pytest.fixture
def dispatched(monkeypatch):
    """The sizes of the query batches that the cover gives to the kernel, and the codes it wrote."""
    calls, real = [], backend._native_cover_count

    def record(rows, queries, out):
        real(rows, queries, out)
        calls.append((len(queries), out.tolist()))
    monkeypatch.setattr(backend, "_native_cover_count", record)
    return calls


def _warm_use(shape=None):
    model, face, world = base.panel(**(shape or {}))
    base.warm(model, face, world(.9, 1.))
    use = lc.CoverUse.of(model, face)
    assert type(use.state) is lc.LoopCover and use.state.proved
    return model, face, world, use


def _chart_points(angles, level=.5):
    """Chart points of the default panel (chart start 0, a turn, height 2): the level is a part of the height."""
    return np.array([(angle/math.tau, level) for angle in angles])


@needs_core
def test_a_warm_batch_is_counted_by_the_kernel_and_only_all_inside_is_true(dispatched):
    _, _, _, use = _warm_use()
    inside = _chart_points(np.linspace(.5, 1.2, 20))
    assert use.all_inside(inside) is True and [size for size, _ in dispatched] == [20]
    assert set(dispatched[0][1]) == {1.}
    for bad in ((2.5/math.tau, .5), (.3/math.tau, .5), (.3/math.tau+4e-7, .5), (1.8, 2.), (math.nan, .5)):
        batch = inside.copy()
        batch[7] = bad
        assert use.all_inside(batch) is False
        assert dispatched[-1][1][7] in (-1., 0.)
    assert dispatched[-1][1].count(1.) == 19
    # exactly what the point by point route says, for every point
    flags = [use.inside(float(u), float(v)) for u, v in batch]
    assert flags == [code == 1. for code in dispatched[-1][1]]


@needs_core
def test_a_small_batch_a_cold_cover_and_an_empty_batch_keep_the_python_route(monkeypatch, dispatched):
    _, _, _, use = _warm_use()
    inside = _chart_points(np.linspace(.5, 1.2, 20))
    assert use.all_inside(inside[:lc._NATIVE_POINTS-1]) is True and use.all_inside(inside[:3]) is True and dispatched == []
    assert use.all_inside(inside[:0]) is True and dispatched == []
    # not a C-contiguous binary64 array: the point by point route
    assert use.all_inside(inside[::-1][:16]) is True and use.all_inside(inside.astype(np.float32)) is True
    assert use.all_inside(inside.tolist()) is True and dispatched == []
    # a cold cover: the walk's parts are formed into boxes by the first point, as before
    model, face, world = base.panel()
    model.project_to_face(face, world(.9, 1.))
    cold = lc.CoverUse.of(model, face)
    assert type(cold.state) is lc.LoopParts
    assert cold.all_inside(inside[:0]) is True and type(cold.state) is lc.LoopParts
    assert cold.all_inside(inside) is True and type(cold.state) is lc.LoopCover and dispatched == []
    assert cold.all_inside(inside) is True and len(dispatched) == 1
    # not proved: nothing is served
    unproved = lc.CoverUse.of(*base.panel()[:2])
    unproved.state = dataclasses.replace(use.state, proved=False)
    assert unproved.all_inside(inside) is False and len(dispatched) == 1
    # the Python backend
    with monkeypatch.context() as patch:
        patch.setattr(backend, "_CORE", None)
        patch.setattr(backend, "_native_cover_count", lambda *arguments: pytest.fail("kernel called"))
        assert use.all_inside(inside) is True


@pytest.mark.parametrize("mixed", [False, True])
def test_the_projection_of_a_warm_batch_is_the_exact_walk(monkeypatch, dispatched, mixed):
    model, face, world = base.panel()
    base.warm(model, face, world(.9, 1.))
    points = [world(angle, 1.) for angle in np.linspace(.5, 1.2, 20)]
    if mixed:
        points[3] = world(.3, 1.)     # touches the left edge
        points[11] = world(2.5, 1.)   # outside the panel
    expected = base.walked(monkeypatch, model, face, points)
    found = model.project_to_face_many(face, np.array(points))
    assert [(p.tobytes(), uv.tobytes(), float(d).hex()) for p, uv, d in zip(*found)] == expected
    if CORE is None:
        assert not dispatched
    else:
        codes = [1.] * len(points)
        if mixed:
            codes[3], codes[11] = -1., 0.
        assert dispatched == [(len(points), codes)]


@needs_core
def test_stations_of_a_curve_are_counted_by_the_kernel_with_a_confirmation_and_a_fallback(monkeypatch, dispatched):
    domain, world = sc._domain({})
    sc._warm(domain, world)                                  # the first walk, then the confirmation by the boxes
    assert dispatched and all(size == 1 for size, _ in dispatched)
    dispatched.clear()
    with base.counting() as walks:
        for point, answer in ((world(.7, .95), True), (world(2.5, 1.), False), (world(.3, 1.), True)):
            assert sc._ask(domain, sc._through(point)) is answer
    assert walks == [] and len(dispatched) >= 3
    assert {code for _, codes in dispatched for code in codes} >= {-1., 0., 1.}
    # in the pads of the left edge: the kernel does not decide, the walk does
    dispatched.clear()
    with base.counting() as walks:
        assert sc._ask(domain, sc._through(world(.3+4e-7, 1.))) is True
    assert walks and -1. in [code for _, codes in dispatched for code in codes]
    # the same answers as the Python scan, and, where the walk answers, as the walk with the boxes set aside
    for angle in (.35, .9, 1.3, 2.5, -1.):
        for boundary in (True, False):
            curve = sc._through(world(angle, 1.))
            found = sc._ask(domain, curve, boundary=boundary)
            with monkeypatch.context() as patch:
                patch.setattr(backend, "_CORE", None)
                assert sc._ask(domain, curve, boundary=boundary) == found
            reference_answer = sc._walked(monkeypatch, domain, curve, boundary=boundary)
            if type(reference_answer) is bool:
                assert found is reference_answer


# ----------------------------------------------------------------------------------------------- dispatch checks


def _one():
    return lc.LoopCover((SQUARE,), (0, 1, 2, 3), (None,)*4, 1e-9, True)


def test_a_stale_extension_is_refused_when_the_kernel_is_used(monkeypatch):
    with pytest.raises(ImportError, match="rebuild"):
        backend._stale_cover_count(None, None, None)
    cover = _one()
    with monkeypatch.context() as patch:
        old_extension = object()
        patch.setattr(backend, "_CORE", old_extension)
        patch.setattr(backend, "_RUNTIME_TRUSTED_CORE", old_extension)
        patch.setattr(backend, "cover_count", backend._stale_cover_count)
        patch.setattr(backend, "_COVER_KERNEL", backend._stale_cover_count)
        with pytest.raises(ImportError, match="rebuild"):
            cover.count(.3, .4, .3, .4)
        with pytest.raises(ImportError, match="rebuild"):
            lc.CoverUse.all_inside(type("Use", (), {"state": cover, "inside": None})(), np.full((20, 2), .35))


@needs_core
@pytest.mark.parametrize("target", ["export", "extension"])
def test_a_changed_cover_kernel_cannot_report_a_count(monkeypatch, target):
    owner = backend if target == "export" else CORE
    monkeypatch.setattr(owner, "cover_count", lambda rows, queries, out: out.fill(1.))
    with pytest.raises(RuntimeError, match="binding changed"):
        _one().count(.3, .4, .3, .4)
    with pytest.raises(RuntimeError, match="binding changed"):
        backend._native_cover_count(np.array([SQUARE], float), np.full((1, 4), .35), np.empty(1))


@pytest.mark.parametrize("bad", [2., -2., .5, math.nan, UP, DOWN])
def test_an_invalid_code_raises_before_it_is_used(monkeypatch, bad):
    def kernel(rows, queries, out):
        out[:] = bad
    with monkeypatch.context() as patch:
        patch.setattr(backend, "_CORE", object())
        patch.setattr(backend, "_native_cover_count", kernel)
        with pytest.raises(ValueError, match="cover_count"):
            _one().count(.3, .4, .3, .4)


def test_the_python_backend_never_calls_the_kernel(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(backend, "_CORE", None)
        patch.setattr(backend, "_native_cover_count", lambda *arguments: pytest.fail("kernel called"))
        cover = _one()
        assert cover.count(.3, .4, .3, .4) == 1 and cover.count(.1, .3, .3, .4) is None and cover.packed is None
