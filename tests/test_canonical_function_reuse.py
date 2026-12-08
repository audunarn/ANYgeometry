"""Exact reuse of canonical sin/cos and atan enclosures keeps intervals, accounting and engine state."""
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor

import pytest
import anygeometry.exact_predicates as ep


class Legacy(ep.Canonical):
    """A subclass is never admitted to reuse: it runs the original series (the oracle)."""


def _clear():
    with ep._PI_CACHE_LOCK:
        ep._PI_CACHE.clear()
        getattr(ep, '_MEMO_PI_CACHE', {}).clear()
        getattr(ep, '_FUNCTION_CACHE', {}).clear()


@pytest.fixture(autouse=True)
def clear_constants():
    _clear()
    yield
    _clear()


CASES = [('sincos', Fraction(1, 3)), ('sincos', Fraction(5, 2)), ('sincos', Fraction(-9, 4)),
         ('sincos', 0.7853981633974483), ('atan', Fraction(1, 7)), ('atan', Fraction(3)),
         ('atan', Fraction(-7, 2)), ('atan', -0.25)]


def _state(engine):
    return engine.operations, engine._pi


def _call(engine, name, argument):
    return getattr(engine, name)(argument)


@pytest.mark.parametrize('level', [0, 2, ep.L_MAX])
@pytest.mark.parametrize('name, argument', CASES)
def test_warm_reuse_matches_the_original_series(level, name, argument, monkeypatch):
    oracle = Legacy(level)
    expected = _call(oracle, name, argument)
    cold, warm = ep.Canonical(level), ep.Canonical(level)
    assert _call(cold, name, argument) == expected
    assert _state(cold) == _state(oracle)
    series = []
    attribute = f"_NATIVE_{name.upper()}"
    original = getattr(ep, attribute)
    monkeypatch.setattr(ep, attribute, lambda engine, x: series.append(x) or original(engine, x))
    result = _call(warm, name, argument)
    assert result == expected and _state(warm) == _state(oracle)
    assert series == []                                           # the reuse path is active: no series ran
    assert result is not _call(ep.Canonical(level), name, argument)  # each hit returns fresh objects


@pytest.mark.parametrize('name, argument', CASES)
def test_preset_pi_state_is_part_of_the_reuse(name, argument):
    for first_with_pi in (False, True):
        _clear()
        order = (True, False) if first_with_pi else (False, True)
        for with_pi in order:
            oracle, engine = Legacy(1), ep.Canonical(1)
            if with_pi:
                oracle.pi(); engine.pi()
            assert _call(engine, name, argument) == _call(oracle, name, argument)
            assert _state(engine) == _state(oracle)
        warm, oracle = ep.Canonical(1), Legacy(1)
        assert _call(warm, name, argument) == _call(oracle, name, argument)
        assert _state(warm) == _state(oracle)


def _budget_points(name, argument):
    """Remaining budgets around every phase of the call: before, inside and after its pi."""
    probe = Legacy(0)
    _call(probe, name, argument)
    total = probe.operations
    points = {0, 1, 2, max(0, total-1), total, total+1}
    pi_probe = Legacy(0)
    pi_probe.pi()
    pi_charges = pi_probe.operations
    for offset in range(0, total+1, max(1, total // 12)):
        points.add(offset)
    points.update(range(max(0, pi_charges-2), min(total, pi_charges+3)))
    return sorted(points)


@pytest.mark.parametrize('name, argument', CASES)
def test_warm_reuse_exhausts_at_the_same_operation_with_the_same_state(name, argument):
    _call(ep.Canonical(0), name, argument)               # warm the shared entry
    for remaining in _budget_points(name, argument):
        actual, oracle = ep.Canonical(0), Legacy(0)
        for engine in (actual, oracle):
            engine.operations = ep._MAX_OPERATIONS - remaining
        outcomes = []
        for engine in (actual, oracle):
            try:
                outcomes.append(_call(engine, name, argument))
            except ep._BudgetExhausted:
                outcomes.append('exhausted')
        assert outcomes[0] == outcomes[1], remaining
        assert _state(actual) == _state(oracle), remaining


def test_undecided_quadrant_is_not_cached():
    wide = ep.Box(Fraction(3, 4), Fraction(4, 5))              # straddles pi/4 (quadrant boundary)
    for _ in range(2):
        actual, oracle = ep.Canonical(0), Legacy(0)
        for engine in (actual, oracle):
            with pytest.raises(ep._BudgetExhausted):
                engine.sincos(wide)
        assert _state(actual) == _state(oracle)
    assert not any(key[1] == 'sincos' and key[2] == wide.lo for key in ep._FUNCTION_CACHE)


def test_instance_hook_subclass_and_class_replacement_decline(monkeypatch):
    ep.Canonical(0).sincos(Fraction(1, 3))
    hooked, oracle = ep.Canonical(0), Legacy(0)
    for engine in (hooked, oracle):
        engine._atan_series = lambda x, e=engine: e.box(0)
    assert hooked.atan(Fraction(3)) == oracle.atan(Fraction(3))
    assert _state(hooked) == _state(oracle)
    monkeypatch.setattr(ep.Canonical, '_atan_series', lambda self, x: self.box(0))
    actual, oracle = ep.Canonical(0), Legacy(0)
    assert actual.atan(Fraction(1, 7)) == oracle.atan(Fraction(1, 7)) == ep.Box(Fraction(0), Fraction(0))
    assert _state(actual) == _state(oracle)


def test_changed_instance_precision_is_not_misidentified():
    ep.Canonical(0).sincos(Fraction(1, 3))
    actual, oracle = ep.Canonical(0), Legacy(0)
    for engine in (actual, oracle):
        engine.bits += 1
        engine.grid *= 2
    assert actual.sincos(Fraction(1, 3)) == oracle.sincos(Fraction(1, 3))
    assert _state(actual) == _state(oracle)


def test_planar_arc_memo_engine_reuses_with_legacy_accounting():
    from anygeometry import planar_arcs as pa
    ep.Canonical(2).sincos(Fraction(5, 2))
    expression = pa.Num(f=lambda engine: engine.sincos(Fraction(5, 2))[0]) + pa.Num(Fraction(1, 3))
    actual, oracle = ep.Canonical(2), Legacy(2)
    result = expression.box(actual)
    expected = oracle.add(oracle.sincos(Fraction(5, 2))[0], oracle.box(Fraction(1, 3)))
    assert result == expected and _state(actual) == _state(oracle)


def test_parallel_reuse_keeps_exact_results_and_accounting():
    expected = {}
    for level in range(ep.L_MAX+1):
        for name, argument in CASES:
            oracle = Legacy(level)
            expected[level, name, argument] = (_call(oracle, name, argument), _state(oracle))

    def compute(item):
        level, name, argument = item
        engine = ep.Canonical(level)
        return _call(engine, name, argument), _state(engine)
    items = list(expected)*3
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(compute, items))
    assert results == [expected[item] for item in items]


# ---- review round 1: nothing of the caller runs, and nothing foreign is recorded, before the original route


def test_other_thread_work_on_the_same_engine_never_enters_an_entry(monkeypatch):
    # The foreign charges land while the record is certainly open. A free-running noise thread either
    # spent the whole operation budget before the call (a spurious failure) or missed the record.
    import threading
    begin, shared, foreign = ep._begin_record, ep.Canonical(ep.L_MAX), []

    def charge():
        for _ in range(1000):
            shared._charge()
        foreign.append(shared.operations)

    def begin_then_foreign_charges(engine):
        record = begin(engine)
        if engine is shared and not foreign:
            worker = threading.Thread(target=charge)
            worker.start()
            worker.join()
        return record
    monkeypatch.setattr(ep, '_begin_record', begin_then_foreign_charges)
    shared.atan(Fraction(9, 10))
    assert foreign and ep._FUNCTION_CACHE
    fresh, oracle = ep.Canonical(ep.L_MAX), Legacy(ep.L_MAX)
    assert fresh.atan(Fraction(9, 10)) == oracle.atan(Fraction(9, 10))
    assert _state(fresh) == _state(oracle)


class _Sneaky(int):
    def __new__(cls, value, engine):
        made = super().__new__(cls, value)
        made.engine = engine
        return made

    def __int__(self):
        self.engine.pi = lambda e=self.engine: e.box(2)
        return int.__int__(self)

    def __index__(self):
        return self.__int__()


def test_argument_conversion_runs_on_the_original_route():
    ep.Canonical(0).sincos(1)
    engine, oracle = ep.Canonical(0), Legacy(0)
    results = []
    for target in (engine, oracle):
        try:
            results.append(target.sincos(_Sneaky(1, target)))
        except Exception as error:                   # the same outcome either way, whatever it is
            results.append((type(error), str(error)))
    assert results[0] == results[1]
    assert engine.operations == oracle.operations


def test_instance_attribute_named_like_the_helper_takes_the_original_route():
    for name, argument in (('atan', 0), ('sincos', Fraction(1, 3))):
        engine = ep.Canonical(0)
        setattr(engine, '_' + name + '_uncached', None)
        oracle = Legacy(0)
        assert getattr(engine, name)(argument) == getattr(oracle, name)(argument)
        assert engine.operations == oracle.operations


def test_fraction_with_unhashable_parts_takes_the_original_route():
    class UnhashableInt(int):
        __hash__ = None

    class Third(float):
        def as_integer_ratio(self):
            return UnhashableInt(1), 3
    value = Fraction(Third(1 / 3))
    ep.Canonical(0).sincos(Fraction(1, 3))
    engine, oracle = ep.Canonical(0), Legacy(0)
    assert engine.sincos(value) == oracle.sincos(value)
    assert _state(engine) == _state(oracle)


def _base_pi(self):
    """3f1db90's ``pi`` body, verbatim, as the accounting oracle for engines that decline reuse."""
    if self._pi is None:
        key = ep._pi_cache_key(self)
        with ep._PI_CACHE_LOCK:
            cached = ep._PI_CACHE.get(key) if key is not None else None
        if cached is not None:
            enclosure, charges = cached
            for _ in range(charges):
                self._charge()
            self._pi = enclosure
            return self._pi
        before = self.operations
        self._pi = self.sub(self.mul(16, self._atan_series(self.box(Fraction(1, 5)))),
                            self.mul(4, self._atan_series(self.box(Fraction(1, 239)))))
        if key is not None and key == ep._pi_cache_key(self):
            with ep._PI_CACHE_LOCK:
                if key not in ep._PI_CACHE and len(ep._PI_CACHE) >= 8:
                    del ep._PI_CACHE[next(iter(ep._PI_CACHE))]
                ep._PI_CACHE[key] = (self._pi, self.operations-before)
    return self._pi


def test_pi_reads_operations_as_the_original_on_a_declining_subclass():
    class Counting(ep.Canonical):
        @property
        def operations(self):
            self.reads += 1
            return self.backing

        @operations.setter
        def operations(self, value):
            self.backing = value

        def __init__(self, level):
            self.reads = 0
            super().__init__(level)
    actual, oracle = Counting(0), Counting(0)
    actual.pi()
    _base_pi(oracle)
    assert (actual.reads, actual.backing, actual._pi) == (oracle.reads, oracle.backing, oracle._pi)


# ---- review round 2: concurrent use of one engine, and caller-made state containers


def _with_fast_switching(body):
    import sys
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        body()
    finally:
        sys.setswitchinterval(previous)


def test_pi_made_by_another_thread_never_enters_a_function_entry():
    import threading
    argument = ep.Box(Fraction(-1), Fraction(2))

    def body():
        for trial in range(8):
            _clear()
            ep.Canonical(ep.L_MAX).pi()                       # warm pi only
            shared, start = ep.Canonical(ep.L_MAX), threading.Barrier(2)

            def other():
                start.wait()
                shared.pi()
            worker = threading.Thread(target=other)
            worker.start()
            start.wait()
            shared.atan(argument)
            worker.join()
            fresh, oracle = ep.Canonical(ep.L_MAX), Legacy(ep.L_MAX)
            assert fresh.atan(argument) == oracle.atan(argument)
            assert _state(fresh) == _state(oracle), trial
    _with_fast_switching(body)


# Concurrent use of ONE engine is outside the owner contract C1 (2026-12-01): the pi entry keeps the original
# ``operations - before`` accounting, as on 3f1db90. The function-series tests above stay: a series counts
# its own charges per thread and stores no entry when the engine's pi changed under it.


def test_subclass_attribute_named_like_the_helper_takes_the_original_route():
    class Custom(ep.Canonical):
        _atan_uncached = None
        _sincos_uncached = None
    for name, argument in (('atan', 0), ('sincos', Fraction(1, 3))):
        engine, oracle = Custom(0), Legacy(0)
        assert getattr(engine, name)(argument) == getattr(oracle, name)(argument)
        assert engine.operations == oracle.operations


def test_caller_made_instance_dict_runs_no_caller_code_in_the_gate():
    class Guarded(dict):
        def keys(self):
            raise RuntimeError('keys called')

        def __iter__(self):
            raise RuntimeError('iter called')

    class Loud(str):
        armed = False

        def __eq__(self, other):
            if Loud.armed:
                raise RuntimeError('eq called')
            return str.__eq__(self, other)

        __hash__ = str.__hash__
    engine, oracle = ep.Canonical(0), Legacy(0)
    object.__setattr__(engine, '__dict__', Guarded(vars(engine)))
    assert engine.atan(0) == oracle.atan(0) and engine.operations == oracle.operations
    engine, oracle = ep.Canonical(0), Legacy(0)
    setattr(engine, Loud('_num_memo'), {})
    Loud.armed = True
    try:
        assert engine.atan(Fraction(1, 7)) == oracle.atan(Fraction(1, 7))
        assert engine.operations == oracle.operations
    finally:
        Loud.armed = False


# ---- C2 hardening: entries hold int parts only; hits return fresh objects


def test_mutating_a_returned_enclosure_does_not_reach_a_later_hit():
    first = ep.Canonical(0).atan(Fraction(1, 7))
    expected = Legacy(0).atan(Fraction(1, 7))
    object.__setattr__(first, 'lo', Fraction(5))       # a caller rebinding a field of its own copy
    assert ep.Canonical(0).atan(Fraction(1, 7)) == expected


def test_entries_keep_no_argument_or_result_objects():
    argument = Fraction(1, 3)
    result = ep.Canonical(0).sincos(argument)
    for key, value in ep._FUNCTION_CACHE.items():
        for item in (key, value):
            stack = [item]
            while stack:
                current = stack.pop()
                assert current is not argument and current is not result
                assert type(current) in (tuple, int, str, bool, type(None)), type(current)
                if type(current) is tuple:
                    stack.extend(current)


# ---- review round 4 (in contract, single thread)


def _outcome(engine, call):
    try:
        return ('ok', call())
    except Exception as error:
        return (type(error), str(error))


@pytest.mark.parametrize('start', [0, ep._MAX_OPERATIONS])
def test_unset_box_argument_keeps_the_original_exception_order(start):
    actual, oracle = ep.Canonical(0), Legacy(0)
    for engine in (actual, oracle):
        engine.operations = start
    results = [_outcome(e, lambda e=e: e.sincos(ep.Box.__new__(ep.Box))) for e in (actual, oracle)]
    assert results[0] == results[1]
    assert _state(actual) == _state(oracle)


def test_unset_pi_state_keeps_the_original_route():
    actual, oracle = ep.Canonical(0), Legacy(0)
    for engine in (actual, oracle):
        engine._pi = ep.Box.__new__(ep.Box)
    results = [_outcome(e, lambda e=e: e.atan(0)) for e in (actual, oracle)]
    assert results[0] == results[1] and actual.operations == oracle.operations


def test_caller_dict_keeps_the_original_pi_gate_call():
    class CallerState(dict):
        def keys(self):
            raise RuntimeError('caller keys')
    engine = ep.Canonical(0)
    object.__setattr__(engine, '__dict__', CallerState(vars(engine)))
    with pytest.raises(RuntimeError, match='caller keys'):
        engine.sincos(0)                       # 3f1db90: sincos -> pi -> gate -> keys(), before any charge
    assert dict.__getitem__(vars(engine), 'operations') == 0
    assert dict.__getitem__(vars(engine), '_pi') is None


def test_memo_engines_never_observe_the_shared_pi_object():
    reference = ep.Canonical(0).pi()

    def quantity(engine):
        engine._num_memo, engine._num_alive = {}, []
        return engine.box(int(engine.pi() is reference))
    assert ep.certified_compare('memo identity', quantity, Fraction(1, 2)) is ep.Outcome.BELOW


def test_huge_arguments_are_not_retained():
    for offset in range(1, 4):
        engine, oracle = ep.Canonical(0), Legacy(0)
        value = (1 << 20000) + offset
        assert engine.atan(value) == oracle.atan(value) and _state(engine) == _state(oracle)
    for key, value in ep._FUNCTION_CACHE.items():
        stack = [key, value]
        while stack:
            item = stack.pop()
            if type(item) is tuple:
                stack.extend(item)
            elif type(item) is int:
                assert item.bit_length() <= 1100


# ---- review round 5: caller-made instance dicts with callbacks in the pi gate (the original pi cache)


def _caller_dict_engine(on_keys):
    class CallerState(dict):
        def keys(self):
            if dict.__getitem__(self, '_pi') is not None:
                on_keys(self)
            return super().keys()
    engine = ep.Canonical(0)
    object.__setattr__(engine, '__dict__', CallerState(vars(engine)))
    return engine


def test_function_hit_never_uses_a_series_recorded_with_another_pi():
    def poison(state):
        ep.Canonical(0).atan(2)                         # records atan(2) with the genuine pi
        dict.__setitem__(state, '_pi', ep.Box(Fraction(3), Fraction(3)))
    _caller_dict_engine(poison).pi()                    # the original pi cache now holds 3 (as on 3f1db90)
    first = ep.Canonical(0)
    result = first.atan(2)
    ep._FUNCTION_CACHE.clear()
    uncached = ep.Canonical(0)
    assert result == uncached.atan(2)                   # the original series reads pi = 3 too
    assert _state(first) == _state(uncached)


def test_memo_engines_leave_the_original_pi_cache_cold():
    memo = ep.Canonical(0)
    memo._num_memo, memo._num_alive = {}, []
    memo.pi()

    def refuse(state):
        raise RuntimeError('post-series check')
    with pytest.raises(RuntimeError, match='post-series check'):
        _caller_dict_engine(refuse).pi()                # 3f1db90: computes pi, then the gate callback raises


def test_pi_entry_charges_are_the_original_operations_difference():
    def add_seven(state):
        if not getattr(add_seven, 'done', False):
            add_seven.done = True
            dict.__setitem__(state, 'operations', dict.__getitem__(state, 'operations') + 7)
    first = _caller_dict_engine(add_seven)
    first.pi()
    total = dict.__getitem__(vars(first), 'operations')
    fresh = ep.Canonical(0)
    fresh.operations = ep._MAX_OPERATIONS - (total - 1)
    with pytest.raises(ep._BudgetExhausted):
        fresh.pi()                                      # 3f1db90 stored operations - before (includes the 7)
    assert fresh._pi is None


def test_reuse_state_is_registered_planning_state_and_empty_at_rest():
    """RS-1 module state must be dict roots the planning walker accepts, and no series record may outlive a call."""
    from anygeometry import _planning_ledger as ledger
    for name in ("_FUNCTION_CACHE", "_MEMO_PI_CACHE", "_FUNCTION_RECORDS"):
        assert name in ledger._NUMERICAL_ROOTS
        assert type(getattr(ep, name)) is dict
    ep.Canonical(2).atan(ep.Box(Fraction(1, 3), Fraction(1, 3)))
    assert ep._FUNCTION_RECORDS == {}
    with pytest.raises(ep._BudgetExhausted):
        eng = ep.Canonical(2)
        eng.operations = ep._MAX_OPERATIONS
        eng.atan(ep.Box(Fraction(1, 5), Fraction(1, 5)))
    assert ep._FUNCTION_RECORDS == {}


def _scalar_globals():
    return {k: v for k, v in vars(ep).items() if type(v) in (int, float, str, bool, type(None))}


def test_open_series_changes_no_scalar_module_global(monkeypatch):
    """The planning manifest binds scalar module globals: an open series (any thread) must not change one."""
    before = _scalar_globals()
    seen = []
    native = ep._NATIVE_ATAN

    def probe(engine, x):
        seen.append(_scalar_globals())
        assert ep._FUNCTION_RECORDS            # the fast-path hint is the record dict itself
        return native(engine, x)

    monkeypatch.setattr(ep, "_NATIVE_ATAN", probe)
    ep._FUNCTION_CACHE.clear()
    ep.Canonical(2).atan(ep.Box(Fraction(1, 7), Fraction(1, 7)))
    assert seen and seen[0] == before == _scalar_globals()
    assert ep._FUNCTION_RECORDS == {}


def test_reuse_state_names_have_no_other_binding():
    """The walker registers roots by NAME only; the RS-1 names must be bound in exact_predicates alone."""
    import pathlib, re
    root = pathlib.Path(ep.__file__).parent
    pattern = re.compile(r"^\s*(_FUNCTION_CACHE|_MEMO_PI_CACHE|_FUNCTION_RECORDS)\b(?=\s*(:[^=]*)?=)", re.M)
    for path in root.glob("*.py"):
        if path.name != "exact_predicates.py":
            assert not pattern.search(path.read_text(encoding="utf8")), path.name


@pytest.mark.parametrize("trigger", range(1, 330))
def test_profile_callback_series_between_record_steps_is_harmless(trigger):
    """A profile callback that runs another series on this thread at any call return inside a series."""
    import sys
    ep._FUNCTION_CACHE.clear()
    expected = Legacy(2).atan(ep.Box(Fraction(1, 7), Fraction(1, 7)))
    ep._FUNCTION_CACHE.clear()
    state = {"n": 0, "busy": False, "on": False}

    def hook(frame, event, arg):
        if (event != "c_return" or state["busy"] or not state["on"]
                or getattr(arg, "__name__", "") not in ("setdefault", "get", "append", "pop", "__delitem__")):
            return
        state["n"] += 1
        if state["n"] == trigger:
            state["busy"] = True
            try:
                ep.Canonical(2).atan(ep.Box(Fraction(1, 5), Fraction(1, 5)))
            finally:
                state["busy"] = False

    engine = ep.Canonical(2)
    sys.setprofile(hook)
    state["on"] = True
    try:
        got = engine.atan(ep.Box(Fraction(1, 7), Fraction(1, 7)))
    finally:
        state["on"] = False
        sys.setprofile(None)
    assert (got.lo, got.hi) == (expected.lo, expected.hi)
    assert ep._FUNCTION_RECORDS == {}


def test_exact_predicates_adds_no_declined_planning_store():
    """A mutable module global the ledger does not know is declined, and parallel planning then runs serially."""
    from anygeometry import _planning_ledger as ledger
    rows = ledger.loaded_geometry_ledger(modules=(ep,)).rows
    assert f"{ep.__name__}._FUNCTION_CACHE" in rows
    assert sorted(path for path, row in rows.items() if row["action"] == "decline") == []
