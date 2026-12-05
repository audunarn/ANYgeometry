"""S1, Codex code review round 1 (CODEX-CODE1.md): regression tests written before the fix.

1. K3 on the FINAL caller list: any other point inside any ball (CORNER or FAR), pre-existing or added, refuses.
2. No exception falls back to main's path or a route once the pair is a witness candidate; ordinary pairs keep
   main's exception (type, text, order) and main's gate call counts.
3. Every undecided or internal exception in the classification and the checked return is the typed refusal.
4. The emitted point is the stored triple bit for bit (signed zero); compared with float.hex.
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from anygeometry import _corner_contact_certificate as cc
from anygeometry import batch_intersections as bi
from anygeometry.analytic_supports import undecidable_contact
from anygeometry.arrangement_geometry import LinePath
from anygeometry.batch_intersections import UNDECIDABLE_CONTACT, _Ball, _CornerPlan
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from fractions import Fraction as Q

from test_fold_contact_corner_witness import _P, _R, _TOL, _fixture
from test_s1_corner_witness import _SentinelRoute, _line_face, _relabelled, _standard_pair, real_route
from test_s1_round3_findings import _stored_corner_end


def _hex(point):
    return tuple(float(x).hex() for x in point)


def _witnessed(first, second, tolerance, contacts=None, route=None):
    return bi._pair_paths(first, second, None, tolerance, lambda: None, point_contacts=contacts,
                          face_tolerances=(tolerance, tolerance), route=route, corner_witness=True)


def _typed_refusal(call):
    with pytest.raises(GeometryError) as error:
        call()
    assert type(error.value) is bi._WitnessRefusal and str(error.value) == UNDECIDABLE_CONTACT
    return error.value


# ------------------------------------------------------------------------------------------- finding 1


@pytest.mark.parametrize("held", ["2t from C", "centre of a FAR ball", "C twice"])
def test_k3_is_checked_on_the_final_caller_list(held):
    first, second, tolerance = _fixture()
    corner = _stored_corner_end()
    plan = bi._corner_witness_plan(first, second, tolerance)
    if held == "2t from C":
        points = [tuple(float(x) for x in np.asarray(corner)+np.array([2*tolerance, 0., 0.]))]
    elif held == "centre of a FAR ball":
        points = [next(ball.point for ball in plan.balls if ball.kind == "FAR")]
    else:
        points = [corner, corner]
    contacts = list(points)
    _typed_refusal(lambda: _witnessed(first, second, tolerance, contacts))
    assert contacts == points


# ------------------------------------------------------------------------------------------- finding 2


def test_an_internal_error_in_the_classification_is_the_typed_refusal_and_never_the_route(monkeypatch):
    first, second, tolerance = _fixture()

    def broken(*args, **kwargs):
        raise RuntimeError("internal error inside the certificate")
    monkeypatch.setattr(cc, "corner_witness", broken)
    # Restructure: the real route is consulted once, as at main, before main's refusal; never again afterwards.
    for certify in (False, True):
        route = real_route(certify, _SentinelRoute.MARKER)
        _typed_refusal(lambda: _witnessed(first, second, tolerance, [], route))
        assert route.log == {"certify": 1, "emit": 0}


def _flaky(monkeypatch, failures):
    real, calls = bi.undecidable_contact, {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= failures:
            raise GeometryError("transient gate failure")
        return real(*args, **kwargs)
    monkeypatch.setattr(bi, "undecidable_contact", flaky)
    return calls


@pytest.mark.parametrize("pair", ["ordinary", "witnessed fixture"])
def test_a_gate_exception_is_mains_exception(monkeypatch, pair):
    """``undecidable_contact`` raises once, then succeeds: main propagates the first exception, and so must S1."""
    first, second, tolerance = _fixture()
    if pair == "ordinary":
        second = replace(second, support=replace(second.support, radius=5.5))
    for witness in (False, True):
        calls = _flaky(monkeypatch, 1)
        with pytest.raises(GeometryError, match="transient gate failure"):
            bi._pair_paths(first, second, None, tolerance, lambda: None, point_contacts=[],
                           face_tolerances=(tolerance, tolerance), corner_witness=witness)
        assert calls["n"] == 1


class _ShadowThenExact:
    """A route double shaped like the T2b route on an uncertified-after-shadow pair: it runs main's exact stage
    as a shadow (stopping before clipping), then declines, so ``_pair_paths`` runs the exact path too."""

    def pair(self, first, second, model, tolerance, check, point_contacts, face_tolerances):
        bi._pair_paths_exact(first, second, model, tolerance, check, face_tolerances=face_tolerances, _shadow={})
        return None


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("pair", ["ordinary", "all edges stored"])
def test_ordinary_pairs_keep_mains_gate_call_counts(monkeypatch, routed, pair):
    first, second, tolerance = _fixture()
    if pair == "ordinary":
        second = replace(second, support=replace(second.support, radius=5.5))
    else:
        second = _relabelled(second, 283, 259)
    counts = {}
    for name in ("undecidable_contact", "_stored_edge_through", "_requires_witness"):
        real = getattr(bi, name)

        def counted(*args, _real=real, _name=name, **kwargs):
            counts[_name] = counts.get(_name, 0) + 1
            return _real(*args, **kwargs)
        monkeypatch.setattr(bi, name, counted)
    outcomes = []
    for witness in (False, True):
        counts.clear()
        contacts = []
        result = bi._pair_paths(first, second, None, tolerance, lambda: None, point_contacts=contacts,
                                face_tolerances=(tolerance, tolerance),
                                route=_ShadowThenExact() if routed else None, corner_witness=witness)
        outcomes.append((dict(counts), [_hex(p) for p in contacts], len(result)))
    assert outcomes[0] == outcomes[1]


# ------------------------------------------------------------------------------------------- finding 3


def test_an_undecidable_trigonometric_quadrant_in_the_checked_return_is_the_typed_refusal():
    arc = EllipticArc((1.5, 0., 0.), (1., 0., 0.), (0., 1., 0.), 2.**100, 1.)
    plan = _CornerPlan(None, (_Ball((0., 0., 0.), 1., "CORNER", (0., 0., 0.), Q(0)),))
    _typed_refusal(lambda: bi._checked_return((arc,), [], plan, [], 1e-9))


def test_an_internal_error_in_the_checked_return_is_the_typed_refusal(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("internal error inside the return check")
    monkeypatch.setattr(bi, "_curve_clear_of_ball", broken)
    plan = _CornerPlan(None, (_Ball((0., 0., 0.), 1., "CORNER", (0., 0., 0.), Q(0)),))
    _typed_refusal(lambda: bi._checked_return((LinePath((5., 0., 0.), (6., 0., 0.)),), [], plan, [], 1e-9))


# ------------------------------------------------------------------------------------------- finding 4


def test_the_emitted_point_keeps_a_stored_signed_zero():
    a, b = _standard_pair()
    loop = list(a.boundaries[0])
    loop[-1] = replace(loop[-1], curve=LinePath(loop[-1].curve.start, (6., -0., 0.)))
    a = replace(a, boundaries=(tuple(loop),))
    witness, reason = cc.corner_witness(a, b, _P, _R, _TOL)
    assert reason is None
    assert _hex(witness.corner) == _hex((6., -0., 0.))
