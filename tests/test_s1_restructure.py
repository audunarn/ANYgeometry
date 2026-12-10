"""S1 restructure (Codex code round 3, CODEX-CODE3.md): regression tests written before the fix.

The witness now runs only where main itself refuses: ordinary pairs execute main's code with main's call counts,
exception types and order, and the only new code on their path is a handler around main's own refusal.

1. A transient gate error with the REAL route declining before its shadow is main's exception, raised once.
2. An instance ``pair`` override with main's seven-argument signature works as at main.
3. A ``list`` subclass caller list (``extend`` dropping, or mutating then raising) refuses with the list unchanged.
4. Ordinary pairs call the gate exactly as often as at main 601baa9 (counts measured there), with and without a
   route, for ``corner_witness`` False and True.
5. Only main's own gate refusal is witnessed: a refusal-shaped exception from anywhere else propagates unchanged.
6. With the real route consulted first (it declines, or it certifies and its shadow refuses), a witnessed pair
   returns only through the checked return: the route never emits for it.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from anygeometry import batch_intersections as bi
from anygeometry.batch_intersections import UNDECIDABLE_CONTACT
from anygeometry.errors import GeometryError

from test_fold_contact_corner_witness import _fixture
from test_s1_corner_witness import MARKER, _relabelled, real_route
from test_s1_round3_findings import _stored_corner_end


def _hex(point):
    return tuple(float(x).hex() for x in point)


def _call(first, second, tolerance, contacts, route=None, witness=True, check=lambda: None):
    return bi._pair_paths(first, second, None, tolerance, check, point_contacts=contacts,
                          face_tolerances=(tolerance, tolerance), route=route, corner_witness=witness)


def _ordinary():
    first, second, tolerance = _fixture()
    return first, replace(second, support=replace(second.support, radius=5.5)), tolerance


# ------------------------------------------------------------------------------------------- 1. transient gate error


@pytest.mark.parametrize("pair", ["ordinary", "witnessed fixture"])
def test_a_transient_gate_error_with_a_real_route_declining_before_the_shadow_is_mains(monkeypatch, pair):
    first, second, tolerance = _ordinary() if pair == "ordinary" else _fixture()
    real = bi.undecidable_contact
    for witness in (False, True):
        calls = {"n": 0}

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise GeometryError("transient gate failure")
            return real(*args, **kwargs)
        monkeypatch.setattr(bi, "undecidable_contact", flaky)
        route = real_route(False)
        with pytest.raises(GeometryError, match="transient gate failure"):
            _call(first, second, tolerance, [], route, witness)
        assert calls["n"] == 1 and route.log == {"certify": 1, "emit": 0}


# ------------------------------------------------------------------------------------------- 2. instance override


@pytest.mark.parametrize("pair", ["ordinary", "witnessed fixture"])
def test_an_instance_pair_override_with_mains_signature(pair):
    first, second, tolerance = _ordinary() if pair == "ordinary" else _fixture()
    outcomes = []
    for witness in (False, True):
        route = real_route(False)
        seen = []

        def override(first_, second_, model, tolerance_, check, point_contacts, face_tolerances):
            seen.append(1)
            return None
        route.pair = override
        contacts = []
        try:
            result = ("ok", _call(first, second, tolerance, contacts, route, witness), [_hex(p) for p in contacts])
        except GeometryError as error:
            result = ("raise", type(error).__name__, str(error))
        outcomes.append(result)
        assert seen == [1]
    if pair == "ordinary":
        assert outcomes[0] == outcomes[1]
    else:
        assert outcomes[0] == ("raise", "GeometryError", UNDECIDABLE_CONTACT)
        assert outcomes[1] == ("ok", (), [_hex(_stored_corner_end())])


# ------------------------------------------------------------------------------------------- 3. caller list type


class _Dropping(list):
    def extend(self, values):
        pass


class _MutateThenRaise(list):
    def extend(self, values):
        list.extend(self, values)
        raise RuntimeError("extend failed after mutating")


class _Appending(list):
    def append(self, value):
        pass


@pytest.mark.parametrize("kind", [_Dropping, _MutateThenRaise, _Appending])
def test_a_list_subclass_caller_list_refuses_unchanged(kind):
    first, second, tolerance = _fixture()
    contacts = kind()
    with pytest.raises(GeometryError) as error:
        _call(first, second, tolerance, contacts)
    assert type(error.value) is bi._WitnessRefusal and str(error.value) == UNDECIDABLE_CONTACT
    assert list.__len__(contacts) == 0


def test_the_checked_return_refuses_a_list_subclass_unchanged():
    first, second, tolerance = _fixture()
    plan = bi._corner_witness_plan(first, second, tolerance)
    contacts = _Dropping()
    with pytest.raises(GeometryError) as error:
        bi._checked_return((), [], plan, contacts, tolerance)
    assert type(error.value) is bi._WitnessRefusal and list.__len__(contacts) == 0


# ------------------------------------------------------------------------------------------- 4. gate call counts

#: Measured at main 601baa9 (``probe``-free driver, the same pairs and route doubles): undecidable_contact,
#: _stored_edge_through, _requires_witness; then the number of traces and of point contacts.
MAIN_COUNTS = {
    ("ordinary", "none"): ([1, 0, 0], 0, 0), ("ordinary", "declines"): ([1, 0, 0], 0, 0),
    ("ordinary", "certifies"): ([1, 0, 0], 0, 0),
    ("all edges stored", "none"): ([1, 2, 6], 0, 1), ("all edges stored", "declines"): ([1, 2, 6], 0, 1),
    ("all edges stored", "certifies"): ([1, 2, 6], 0, 0),
}
_NAMES = ("undecidable_contact", "_stored_edge_through", "_requires_witness")


@pytest.mark.parametrize("witness", [False, True])
@pytest.mark.parametrize("kind", ["none", "declines", "certifies"])
@pytest.mark.parametrize("pair", ["ordinary", "all edges stored"])
def test_ordinary_pairs_call_the_gate_as_often_as_main(monkeypatch, pair, kind, witness):
    first, second, tolerance = _fixture()
    second = (replace(second, support=replace(second.support, radius=5.5)) if pair == "ordinary"
              else _relabelled(second, 283, 259))
    counts = {}
    for name in _NAMES:
        real = getattr(bi, name)

        def counted(*args, _real=real, _name=name, **kwargs):
            counts[_name] = counts.get(_name, 0) + 1
            return _real(*args, **kwargs)
        monkeypatch.setattr(bi, name, counted)
    contacts = []
    out = _call(first, second, tolerance, contacts, None if kind == "none" else real_route(kind == "certifies"),
                witness)
    assert ([counts.get(name, 0) for name in _NAMES], len(out), len(contacts)) == MAIN_COUNTS[(pair, kind)]


# ------------------------------------------------------------------------------------------- 5. provenance


def check_only_mains_own_gate_refusal_is_witnessed():
    """A refusal-shaped exception (``GeometryError(UNDECIDABLE_CONTACT)``) raised by the caller's ``check`` inside
    the route, before main's gate, propagates unchanged (the same object) on the witness-eligible fixture pair."""
    first, second, tolerance = _fixture()
    for a, b in ((first, second), (second, first)):
        stop, calls = GeometryError(UNDECIDABLE_CONTACT), {"n": 0}

        def check():
            calls["n"] += 1
            if calls["n"] == 1:                     # once: a later check would not hide a wrongful witness
                raise stop
        contacts = []
        with pytest.raises(GeometryError) as error:
            _call(a, b, tolerance, contacts, real_route(True), check=check)
        assert error.value is stop and contacts == [] and calls["n"] == 1


def test_only_mains_own_gate_refusal_is_witnessed():
    check_only_mains_own_gate_refusal_is_witnessed()


def test_a_refusal_from_a_foreign_shadow_is_mains_refusal():
    """A route double that runs main's exact stage itself (not the real route's code): its refusal is not the one
    S1 witnesses, so main's refusal propagates as main's plain ``GeometryError``."""
    first, second, tolerance = _fixture()

    class Foreign:
        def pair(self, first_, second_, model, tolerance_, check, point_contacts, face_tolerances):
            bi._pair_paths_exact(first_, second_, model, tolerance_, check, face_tolerances=face_tolerances,
                                 _shadow={})
            return None
    with pytest.raises(GeometryError) as error:
        _call(first, second, tolerance, [], Foreign())
    assert type(error.value) is GeometryError and str(error.value) == UNDECIDABLE_CONTACT


# ------------------------------------------------------------------------------------------- 6. real route first


def check_a_witnessed_pair_returns_only_through_the_checked_return():
    """The real route is consulted first, as at main; it declines, or certifies and its shadow runs main's gate,
    which refuses. The route never emits (its emission would be ``MARKER``); the result is the checked return."""
    first, second, tolerance = _fixture()
    for a, b in ((first, second), (second, first)):
        for certify in (False, True):
            route = real_route(certify, MARKER)
            contacts = []
            assert _call(a, b, tolerance, contacts, route) == ()
            assert [_hex(p) for p in contacts] == [_hex(_stored_corner_end())]
            assert route.log == {"certify": 1, "emit": 0}


def test_a_witnessed_pair_returns_only_through_the_checked_return():
    check_a_witnessed_pair_returns_only_through_the_checked_return()


def test_the_route_signature_is_mains():
    import inspect
    parameters = inspect.signature(bi._TopologyRoute.pair).parameters
    assert list(parameters)[:8] == [
        "self", "first", "second", "model", "tolerance", "check", "point_contacts", "face_tolerances"]
    # R4 adds one keyword-only switch, off unless the experimental R4 contexts are active: main's positional
    # signature is unchanged and ordinary calls omit the keyword (owner decision 2026-12-09).
    assert list(parameters)[8:] == ["cap_events"]
    assert parameters["cap_events"].kind is inspect.Parameter.KEYWORD_ONLY and parameters["cap_events"].default is False
    assert not hasattr(bi, "_GateOutcome") and not hasattr(bi, "_ROUTE_PAIR")


# ------------------------------------------------------------------------------------------- 7. code round 4


@pytest.mark.parametrize("args", [(np.array(["cancel", "deadline"]),), (np.array([1, 2]),), ("a", "b"), ()])
def test_a_foreign_refusal_is_not_compared_before_its_provenance(args):
    """A caller's ``check`` may raise a ``GeometryError`` whose args do not support ``==``: it propagates unchanged."""
    first, second, tolerance = _fixture()
    stop, calls = GeometryError(*args), {"n": 0}

    def check():
        calls["n"] += 1
        if calls["n"] == 1:
            raise stop
    with pytest.raises(GeometryError) as error:
        _call(first, second, tolerance, [], real_route(True), check=check)
    assert error.value is stop


@pytest.mark.parametrize("certify", [False, True])
def test_the_routed_path_runs_the_checked_return(certify):
    """A point already held inside a FAR ball: only the checked return refuses it, on both routed paths."""
    first, second, tolerance = _fixture()
    plan = bi._corner_witness_plan(first, second, tolerance)
    held = next(ball.point for ball in plan.balls if ball.kind == "FAR")
    contacts = [held]
    with pytest.raises(bi._WitnessRefusal):
        _call(first, second, tolerance, contacts, real_route(certify, MARKER))
    assert contacts == [held]
