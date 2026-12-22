"""The height decision of a witnessed midpoint of a default native walk (``_StationHeight``) against the old statements.

At a witnessed midpoint ``AngularLoop._classify`` asks ``_on_boundary`` and ``_clear``. On a native exact full-turn
cylinder a strict gap between the v intervals of the query and the station, with
``(1 - e) (gap * height)^2 > (outer + used)^2``, makes the first False and the second True, and the only engine work they
skip is ``_trig`` of the station's angle: ``6 + 3 j`` operations (``exact_predicates._sincos_charges``), replayed through
``_replay_charges`` only when all of them fit the limit.  Every other station, every doubt and every hook leaves the two
original statements to run, with the original values, charges and refusals.
"""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import pytest

from anygeometry import exact_predicates as ep
from anygeometry import r4_angular_loop as al
from anygeometry.exact_predicates import Box, Canonical, exact

try:
    from tests import test_r4_cylinder_line as cl
except ImportError:                      # ``tests`` is not a package: its directory is on the path
    import test_r4_cylinder_line as cl

native_classes = cl.native_classes     # the autouse fixture of the shared fixtures

MAX = ep._MAX_OPERATIONS
TOLERANCES = [(Fraction(1, 100), Fraction(1, 100)), (Fraction(1, 100), Fraction(3, 100))]


def fresh(operations=0):
    """A native level-1 engine with ``pi`` made and ``operations`` charged."""
    engine = Canonical(1)
    engine.pi()
    engine.operations = operations
    return engine


def make_plan(tolerance=Fraction(1, 100), outer=None, index=0):
    chart = cl.make_chart(index)
    loop = cl.quad_loop(chart)
    engine = fresh()
    uv = tuple(engine.box(v) for v in cl.query(chart))
    plan = al._height_plan(loop, engine, uv, tolerance, tolerance if outer is None else outer)
    return chart, loop, uv, plan


def old(loop, engine, uv, station, error, rho, extra, tolerance, outer):
    """The two original statements as ``_classify`` runs them for a witnessed station: ``(on boundary, clear,
    operations)``, or ``("refused", operations)``."""
    target = al._local_patch(Canonical(1), loop.chart, uv)
    try:
        bound = loop._on_boundary(engine, uv, target, station, tolerance, error)
        clear = loop._clear(engine, uv, station, outer, error if rho is None else extra, radii=rho)
        return bound, clear, engine.operations
    except al._BudgetExhausted:
        return "refused", engine.operations


def angle(chart, u):
    return exact(chart.support.start_angle)+chart.sweep*u


def ambiguous_u(chart, pi):
    """The u whose station angle is pi/4 (of the enclosure): its quadrant is not unique at the grid."""
    return ((pi.lo+pi.hi)/8-exact(chart.support.start_angle))/chart.sweep


def cases(chart, pi):
    zero = -exact(chart.support.start_angle)/chart.sweep                  # theta == 0: no operation at all
    us = [zero, Fraction(1, 4), Fraction(1, 3), Fraction(7, 10), Fraction(-1, 7), ambiguous_u(chart, pi)]
    vs = [Box(f, f) for f in (Fraction(1, 5)+Fraction(1, 50), Fraction(1, 5)+Fraction(1, 500), Fraction(3, 4),
                              Fraction(1, 5), Fraction(-1, 3))]
    vs += [Box(Fraction(3, 4), Fraction(3, 4)+Fraction(1, 1000)), Box(Fraction(1, 10), Fraction(3, 10))]
    stations = [(Box(u, u), v) for u in us for v in vs]
    unit = Box(Fraction(1), Fraction(1))
    bands = [(0, None, 0), (Fraction(1, 1000), None, 0), (Fraction(1, 1000), unit, Fraction(1, 1000)),
             (Fraction(1, 1000), Box(0, Fraction(1)), 0), (Fraction(1, 1000), Box(Fraction(-1, 10), Fraction(1)), 0),
             (Fraction(1, 50), None, 0), (Fraction(-1, 1000), None, 0), (Fraction(1, 1000), unit, Fraction(-1, 1000))]
    return stations, bands, us


@pytest.mark.parametrize("tolerance, outer", TOLERANCES)
def test_closed_decisions_equal_the_old_statements_and_declined_ones_charge_nothing(tolerance, outer):
    chart, loop, uv, plan = make_plan(tolerance, outer)
    assert plan is not None
    stations, bands, us = cases(chart, fresh()._pi)
    closed, declined, deltas = 0, 0, set()
    for station in stations:
        for error, rho, extra in bands:
            a, b = fresh(), fresh()
            guard = [plan, None]
            found = plan.far(guard, a, station, error, rho, extra)
            if not found:
                declined += 1
                assert a.operations == 0                       # a declined station charges nothing
                continue
            closed += 1
            assert station[0].lo != us[-1], "an ambiguous quadrant is never decided here"
            assert old(loop, b, uv, station, error, rho, extra, tolerance, outer) == (False, True, a.operations)
            assert a._pi == b._pi
            deltas.add(a.operations)
    assert closed and declined
    assert 0 in deltas and any(delta > 0 for delta in deltas)
    assert all((delta-6) % 3 == 0 for delta in deltas if delta)


def test_a_declined_station_runs_the_old_statements_with_the_old_values():
    chart, loop, uv, plan = make_plan()
    for v in (Fraction(1, 5), Fraction(1, 5)+Fraction(1, 500), Fraction(1, 5)+Fraction(1, 300)):
        station = (Box(Fraction(1, 3), Fraction(1, 3)), Box(v, v))
        a = fresh()
        assert not plan.far([plan, None], a, station, 0, None, 0) and a.operations == fresh().operations


def test_the_inequality_is_strict_and_the_gap_is_signed():
    chart, loop, uv, plan = make_plan()
    assert plan.factor == 1                     # a unit aligned frame: no metric error
    band = Fraction(1, 100)/plan.height         # (gap * height)^2 == band^2 exactly
    u = Box(Fraction(1, 4), Fraction(1, 4))
    for side in (1, -1):
        edge = plan.high+band if side == 1 else plan.low-band
        assert not plan.far([plan, None], fresh(), (u, Box(edge, edge)), 0, None, 0)
        beyond = edge+side*Fraction(1, 10**6)
        assert plan.far([plan, None], fresh(), (u, Box(beyond, beyond)), 0, None, 0)
        inside = edge-side*Fraction(1, 10**6)           # a box reaching toward the query is not beyond it
        assert not plan.far([plan, None], fresh(), (u, Box(*sorted((inside, edge+side)))), 0, None, 0)
    unit = Box(Fraction(1), Fraction(1))                # the ray extra widens the band: (outer + used)
    edge = plan.high+band+Fraction(1, 10**6)
    assert plan.far([plan, None], fresh(), (u, Box(edge, edge)), 0, unit, 0)
    assert not plan.far([plan, None], fresh(), (u, Box(edge, edge)), 0, unit, Fraction(1, 100))


def test_the_reduction_and_the_stop_are_the_terminal_pass_of_the_series():
    engine = fresh()
    pi = engine._pi
    xs = [Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3), Fraction(-3), Fraction(10**6, 7), Fraction(2**31),
          Fraction(2**33), Fraction(-2**40), Fraction(1, 10**30), (pi.lo+pi.hi)/8, 3*(pi.lo+pi.hi)/8, -(pi.lo+pi.hi)/8,
          (pi.lo+pi.hi)/2, Fraction(5, 7)]
    boxes = [Box(x, x) for x in xs] + [Box(Fraction(1, 3), Fraction(1, 3)+Fraction(1, 10**20)), Box(Fraction(-2), Fraction(2))]
    seen = set()
    for box in boxes:
        e = fresh()
        cost = ep._sincos_charges(e, box, e._pi)
        before = e.operations                                 # the decision above charged nothing
        assert before == 0
        if cost is None:
            if ep._sincos_reduction(e, box, e._pi) is None:
                assert ep._sincos_on_grid(e, box, e._pi) is None and e.operations == before
            continue
        found = ep._sincos_on_grid(e, box, e._pi)
        assert found is not None and e.operations-before == cost, box
        if box.lo == box.hi:
            other = fresh()
            other.sincos(box.lo)                              # the public route (cache or not) charges the same
            assert other.operations-before == cost, box
        seen.add(cost)
    assert len(seen) > 1 and all((cost-6) % 3 == 0 and cost >= 21 for cost in seen)
    ambiguous = (pi.lo+pi.hi)/8
    assert ep._sincos_charges(engine, Box(ambiguous, ambiguous), pi) is None
    assert ep._sincos_reduction(engine, Box(ambiguous, ambiguous), pi) is None
    assert ep._sincos_stop(engine.bits, 0, 0) == 5


def test_the_cap_is_taken_at_the_last_fitting_operation_and_never_charges_when_it_does_not_fit():
    chart, loop, uv, plan = make_plan()
    station = (Box(Fraction(1, 3), Fraction(1, 3)), Box(Fraction(3, 4), Fraction(3, 4)))
    e = fresh()
    middle = angle(chart, Fraction(1, 3))
    cost = ep._sincos_charges(e, Box(middle, middle), e._pi)
    assert cost is not None and cost > 0
    a, b = fresh(MAX-cost), fresh(MAX-cost)
    assert plan.far([plan, None], a, station, 0, None, 0) and a.operations == MAX
    assert old(loop, b, uv, station, 0, None, 0, Fraction(1, 100), Fraction(1, 100)) == (False, True, MAX)
    a, b = fresh(MAX-cost+1), fresh(MAX-cost+1)
    assert not plan.far([plan, None], a, station, 0, None, 0) and a.operations == MAX-cost+1
    assert old(loop, b, uv, station, 0, None, 0, Fraction(1, 100), Fraction(1, 100))[0] == "refused"
    # theta == 0 charges nothing, so the cap never matters to it
    start = exact(chart.support.start_angle)
    flat = (Box(-start/chart.sweep, -start/chart.sweep), station[1])
    a = fresh(MAX)
    assert plan.far([plan, None], a, flat, 0, None, 0) and a.operations == MAX


def test_an_ambiguous_quadrant_and_an_unmade_pi_are_left_to_the_old_statements():
    chart, loop, uv, plan = make_plan()
    e = fresh()
    u = ambiguous_u(chart, e._pi)
    station = (Box(u, u), Box(Fraction(3, 4), Fraction(3, 4)))
    assert ep._sincos_charges(e, Box(angle(chart, u), angle(chart, u)), e._pi) is None
    before = e.operations
    assert not plan.far([plan, None], e, station, 0, None, 0) and e.operations == before
    unmade = Canonical(1)                                      # a renewed engine: the old statements make ``pi``
    assert not plan.far([plan, None], unmade, (Box(Fraction(1, 3), Fraction(1, 3)), station[1]), 0, None, 0)
    assert unmade.operations == 0 and unmade._pi is None


def test_the_plan_is_taken_only_for_a_native_full_turn_cylinder_with_plain_inputs():
    chart, loop, uv, plan = make_plan()
    engine = fresh()
    assert plan.height == chart.height and plan.sweep == chart.sweep and (plan.low, plan.high) == (uv[1].lo, uv[1].hi)
    tolerance = Fraction(1, 100)
    assert al._height_plan(loop, engine, uv, tolerance, tolerance) is not None
    assert al._height_plan(loop, engine, uv, tolerance, tolerance/2) is None             # outer below the band
    assert al._height_plan(loop, engine, uv, -tolerance, tolerance) is None
    assert al._height_plan(loop, engine, uv, 0.01, tolerance) is None                    # not a plain number
    assert al._height_plan(loop, engine, (uv[0], Box(0.2, 0.2)), tolerance, tolerance) is None
    assert al._height_plan(loop, engine, uv[:1], tolerance, tolerance) is None
    assert al._height_plan(loop, object(), uv, tolerance, tolerance) is None
    subclass = type("Loop", (al.AngularLoop,), {})(chart, (), al._metric_error(chart.support))
    assert al._height_plan(subclass, engine, uv, tolerance, tolerance) is None
    hooked = fresh()
    hooked.box = lambda *a, _original=hooked.box: _original(*a)
    assert al._height_plan(loop, hooked, uv, tolerance, tolerance) is None
    # a hooked engine met later is declined at the station, nothing charged
    station = (Box(Fraction(1, 3), Fraction(1, 3)), Box(Fraction(3, 4), Fraction(3, 4)))
    assert not plan.far([plan, None], hooked, station, 0, None, 0) and hooked.operations == 0
    assert plan.far([plan, None], engine, station, 0, None, 0)


def test_a_replaced_dependency_declines_the_plan_and_runs_the_original(monkeypatch):
    chart, loop, uv, plan = make_plan()
    engine = fresh()
    names = [(ep, "_sincos_on_grid"), (ep, "_sincos_helpers_native"), (ep, "_sincos_reduction"),
             (ep, "_sincos_stop"), (ep, "_sincos_charges"), (ep, "_sincos_series_on_grid"), (ep, "_box_parts"),
             (al, "_squared"), (al, "_trig"), (al, "_local_patch"), (al, "section_sincos"), (al, "_replay_charges"),
             (al, "_engine_state"), (al, "_plain_number"), (al, "_native_chart"), (al._partial, "_squared"),
             (al._partial, "_sum_box"), (al.interval, "_sub"), (al.interval, "_square"), (al.interval, "_scale"),
             (al.AngularLoop, "_on_boundary"), (al.AngularLoop, "_clear"), (al.AngularLoop, "_patch"),
             (al.AngularLoop, "_cylinder_patch"), (al._Span, "witnessed"), (al, "_plain_fractions"),
             (al, "_native_arithmetic"), (ep, "_native_values")]
    for owner, name in names:
        with monkeypatch.context() as patch:
            original = getattr(owner, name)
            patch.setattr(owner, name, lambda *a, _original=original, **k: _original(*a, **k))
            assert al._height_plan(loop, engine, uv, Fraction(1, 100), Fraction(1, 100)) is None, name
        assert al._height_plan(loop, engine, uv, Fraction(1, 100), Fraction(1, 100)) is not None, name


def test_the_gate_runs_no_replaced_helper(monkeypatch):
    """The identity of every helper is shown before any is called: a replaced one is never run by the gate, at admission
    or at a decision."""
    chart, loop, uv, plan = make_plan()
    station = (Box(Fraction(1, 3), Fraction(1, 3)), Box(Fraction(3, 4), Fraction(3, 4)))
    ran = []
    names = [(ep, "_sincos_helpers_native"), (ep, "_native_values"), (al, "_native_arithmetic"), (al, "_plain_number"),
             (al, "_plain_fractions"), (al, "_replay_charges"), (al, "_engine_state"), (ep, "_sincos_charges"),
             (al._Span, "witnessed")]
    engines = [fresh() for _ in range(2*len(names))]          # made before any replacement (``pi`` runs engine helpers)
    for owner, name in names:
        with monkeypatch.context() as patch:
            original = getattr(owner, name)
            patch.setattr(owner, name, lambda *a, _original=original, _name=name, **k: (ran.append(_name),
                                                                                       _original(*a, **k))[1])
            assert al._height_plan(loop, engines.pop(), uv, Fraction(1, 100), Fraction(1, 100)) is None, name
            engine = engines.pop()
            assert not plan.far([plan, None], engine, station, 0, None, 0) and engine.operations == 0, name
        assert plan.far([plan, None], fresh(), station, 0, None, 0), name
    assert ran == []


def test_a_dependency_replaced_after_the_plan_declines_the_decision(monkeypatch):
    """The plan is shown native once per walk, but a name that changes after it (``witnessed``, called by the walk before
    every decision, may do it) is compared at every decision: nothing is charged and the two statements run."""
    chart, loop, uv, plan = make_plan()
    station = (Box(Fraction(1, 3), Fraction(1, 3)), Box(Fraction(3, 4), Fraction(3, 4)))
    engine = fresh()
    guard = [plan, None]
    assert plan.far(guard, engine, station, 0, None, 0) and engine.operations > 0         # shown native, then decided
    names = [(al._Span, "witnessed"), (al, "_replay_charges"), (al, "_plain_number"), (al, "_squared"), (al, "_trig"),
             (al, "_local_patch"), (al, "_native_arithmetic"), (ep, "_sincos_charges"), (ep, "_native_values"),
             (al.AngularLoop, "_clear"), (al.AngularLoop, "_on_boundary"), (al.AngularLoop, "_patch"),
             (Box, "__eq__")]
    for owner, name in names:
        with monkeypatch.context() as patch:
            original = getattr(owner, name)
            patch.setattr(owner, name, lambda *a, _original=original, **k: _original(*a, **k))
            before = engine.operations
            assert not plan.far(guard, engine, station, 0, None, 0) and engine.operations == before, name
        before = engine.operations
        assert plan.far(guard, engine, station, 0, None, 0) and engine.operations > before, name


def test_an_engine_changed_after_it_was_shown_is_shown_again(monkeypatch):
    chart, loop, uv, plan = make_plan()
    station = (Box(Fraction(1, 3), Fraction(1, 3)), Box(Fraction(3, 4), Fraction(3, 4)))
    engine = fresh()
    guard = [plan, None]
    assert plan.far(guard, engine, station, 0, None, 0)
    engine.sincos = lambda *a: None                           # a hook added since: its instance dictionary grew
    before = engine.operations
    assert not plan.far(guard, engine, station, 0, None, 0) and engine.operations == before
    assert guard[1] is None
    assert not plan.far(guard, engine, station, 0, None, 0) and engine.operations == before     # shown again: declined
    other = fresh()
    assert plan.far(guard, other, station, 0, None, 0) and guard[1][0] is other


class OtherBox(Box):
    """A ``Box`` whose type is not exactly ``Box`` (a caller's class: its comparison could run caller code)."""


def test_malformed_unordered_and_nonplain_boxes_are_declined(monkeypatch):
    chart, loop, uv, plan = make_plan()
    tolerance = Fraction(1, 100)
    unit, half = Fraction(1), Fraction(1, 2)
    # the query: u as well as v, exactly ``Box``, plain and ordered
    assert al._height_plan(loop, fresh(), (Box(half, half), uv[1]), tolerance, tolerance) is not None
    for bad in (Box(0.5, 0.5), Box(unit, half), OtherBox(half, half), (half, half), None):
        assert al._height_plan(loop, fresh(), (bad, uv[1]), tolerance, tolerance) is None, bad
    for bad in (Box(unit, half), OtherBox(uv[1].lo, uv[1].hi), Box(0.2, 0.2)):
        assert al._height_plan(loop, fresh(), (uv[0], bad), tolerance, tolerance) is None, bad
    assert al._height_plan(loop, fresh(), (uv[0], uv[1], uv[1]), tolerance, tolerance) is None
    # the station: both boxes, nothing is charged for a declined one
    third, far = Fraction(1, 3), Box(Fraction(3, 4), Fraction(3, 4))
    assert plan.far([plan, None], fresh(), (Box(third, third), far), 0, None, 0)
    bad = [(Box(third, third), Box(Fraction(4, 5), Fraction(3, 4))), (Box(Fraction(1, 2), third), far),
           (OtherBox(third, third), far), (Box(third, third), OtherBox(far.lo, far.hi)), (Box(0.25, 0.25), far),
           (Box(third, third), Box(0.75, 0.75)), (Box(third, third),), (Box(third, third), far, far),
           [Box(third, third), far], (third, far), (Box(third, third), None)]
    for station in bad:
        engine = fresh()
        assert not plan.far([plan, None], engine, station, 0, None, 0) and engine.operations == 0, station


def spy(monkeypatch):
    """Every ``_StationHeight.far`` call from here on as ``(answer, operations charged)``; every ``_height_plan`` call."""
    calls, plans = [], []
    far, make = al._StationHeight.far, al._height_plan

    def counted(self, guard, engine, *args):
        before = engine.operations
        found = far(self, guard, engine, *args)
        calls.append((found, engine.operations-before))
        return found

    def planned(*args):
        plans.append(args)
        return make(*args)
    monkeypatch.setattr(al._StationHeight, "far", counted)
    monkeypatch.setattr(al, "_height_plan", planned)
    return calls, plans


@pytest.mark.parametrize("index", range(3))
def test_an_actual_default_walk_declines_where_the_radial_error_exceeds_the_band_and_equals_the_old_route(monkeypatch,
                                                                                                          index):
    """The shared query and chord: the first v gap times the height is 0.025, and the radial error 0.0789... exceeds the
    band 0.01, so both midpoints decline (``far`` is False, nothing charged) and the walk is the old statements."""
    chart = cl.make_chart(index)
    cl.walk(cl.quad_loop(chart))                         # the process-wide engine caches are warm for both runs
    calls, plans = spy(monkeypatch)
    fast_loop = cl.quad_loop(chart)
    fast = cl.walk(fast_loop)
    assert len(plans) == 1                               # formed once per walk, at the first witnessed station
    assert not any(found for found, _ in calls), "no station of this walk is beyond the band by height"
    assert all(delta == 0 for found, delta in calls)
    with monkeypatch.context() as patch:
        patch.setattr(al._StationHeight, "far", lambda self, *args: False)
        off_loop = cl.quad_loop(chart)
        original = cl.walk(off_loop)
    assert fast == original                              # verdict or refusal, operations, every span's memo in order
    assert len(fast_loop._memo.get("patch", {})) == len(off_loop._memo.get("patch", {}))


# A query that a default walk provably decides by height. Its u is the one of the shared query, its v is ``z / height``
# and the band is 2/25: the first midpoint's gap 0.115 (in chart units times the height) exceeds the tolerance 0.08, which
# is at least the radial error 0.078939... of the chord, so ``(1 - e) (gap * height)^2 > (outer + used)^2`` holds there.
HEIGHT_TOLERANCE = Fraction(2, 25)
# z, verdict, operations of the whole walk, patches of the activated walk, patches of the disabled one, ``far`` calls
HEIGHT_CASES = [(Fraction(13, 50), "Exterior", 3276, 8, 9, None), (Fraction(49, 100), "Boundary", 3368, 10, 11, 3)]


def height_query(monkeypatch, z):
    monkeypatch.setattr(cl, "query", lambda c: (Fraction((1.-float(c.support.start_angle))/float(c.sweep)),
                                                z/c.height))


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("z, verdict, operations, patches, colder, attempts", HEIGHT_CASES)
def test_a_provable_default_walk_activates_and_equals_the_old_route(monkeypatch, index, z, verdict, operations, patches,
                                                                     colder, attempts):
    height_query(monkeypatch, z)
    chart = cl.make_chart(index)
    cl.walk(cl.quad_loop(chart), tolerance=HEIGHT_TOLERANCE)       # the process-wide engine caches are warm for both runs
    calls, plans = spy(monkeypatch)
    fast_loop = cl.quad_loop(chart)
    fast = cl.walk(fast_loop, tolerance=HEIGHT_TOLERANCE)
    assert len(plans) == 1                                         # one plan, formed at the first witnessed station
    assert sum(found for found, _ in calls) == 1, calls            # one activation
    if attempts is not None:
        assert len(calls) == attempts, calls
    assert all(delta == 0 or (delta-6) % 3 == 0 for found, delta in calls if found)
    assert all(delta == 0 for found, delta in calls if not found)
    with monkeypatch.context() as patch:
        patch.setattr(al._StationHeight, "far", lambda self, *args: False)
        off_loop = cl.quad_loop(chart)
        original = cl.walk(off_loop, tolerance=HEIGHT_TOLERANCE)
    assert fast == original                  # verdict, operations and every span's memo, in order, in full
    assert fast[0] == verdict and fast[1] == operations
    assert len(fast_loop._memo.get("patch", {})) == patches
    assert len(off_loop._memo.get("patch", {})) == colder


@pytest.mark.parametrize("tolerance", [Fraction(1, 1000), Fraction(1, 100), Fraction(1, 20), Fraction(1, 2)])
def test_walks_of_other_bands_equal_the_old_route(monkeypatch, tolerance):
    chart = cl.make_chart(0)
    cl.walk(cl.quad_loop(chart), tolerance=tolerance)
    fast = cl.walk(cl.quad_loop(chart), tolerance=tolerance)
    with monkeypatch.context() as patch:
        patch.setattr(al._StationHeight, "far", lambda self, *args: False)
        assert cl.walk(cl.quad_loop(chart), tolerance=tolerance) == fast


def test_a_polled_and_a_projected_walk_have_no_plan(monkeypatch):
    # The provable query: the same walk, unpolled and not projected, does decide a station by height (last two lines)
    height_query(monkeypatch, HEIGHT_CASES[0][0])
    chart = cl.make_chart(0)
    calls, plans = spy(monkeypatch)
    cl.walk(cl.quad_loop(chart), check=lambda: None, tolerance=HEIGHT_TOLERANCE)
    cl.walk(cl.quad_loop(chart), projected=True, tolerance=HEIGHT_TOLERANCE)
    assert calls == [] and plans == []
    cl.walk(cl.quad_loop(chart), tolerance=HEIGHT_TOLERANCE)
    assert len(plans) == 1 and any(found for found, _ in calls)


@pytest.mark.parametrize("index", range(3))
def test_a_hooked_walk_runs_every_old_statement(monkeypatch, index):
    # The input is one that activates when nothing is hooked (the provable query of the tests above)
    height_query(monkeypatch, HEIGHT_CASES[0][0])
    chart = cl.make_chart(index)
    cl.walk(cl.quad_loop(chart), tolerance=HEIGHT_TOLERANCE)
    calls, plans = spy(monkeypatch)
    plain = cl.walk(cl.quad_loop(chart), tolerance=HEIGHT_TOLERANCE)
    assert sum(found for found, _ in calls) == 1 and len(plans) == 1       # unhooked, a station is decided by height
    calls.clear()
    seen = []
    clear, bound = al.AngularLoop._clear, al.AngularLoop._on_boundary
    monkeypatch.setattr(al.AngularLoop, "_clear", lambda self, *a, **k: (seen.append("clear"), clear(self, *a, **k))[1])
    monkeypatch.setattr(al.AngularLoop, "_on_boundary", lambda self, *a, **k: (seen.append("bound"), bound(self, *a, **k))[1])
    hooked = cl.walk(cl.quad_loop(chart), tolerance=HEIGHT_TOLERANCE)
    count = len(seen)
    assert count and calls == []                         # the plan was declined: no station decided by height
    assert hooked == plain                               # and the answer, operations and memos are the unhooked ones
    seen.clear()
    with monkeypatch.context() as patch:
        patch.setattr(al._StationHeight, "far", lambda self, *args: False)
        assert cl.walk(cl.quad_loop(chart), tolerance=HEIGHT_TOLERANCE) == hooked
    assert len(seen) == count


def test_concurrent_default_walks_are_the_serial_walk():
    chart = cl.make_chart(0)
    expected = cl.walk(cl.quad_loop(chart))
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda _: cl.walk(cl.quad_loop(chart)), range(8)))
    assert all(item == expected for item in found)
