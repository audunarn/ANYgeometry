"""S1, Codex code review round 2 (CODEX-CODE2.md): regression tests written before the fix.

1. Main's gate outcome must not leak into a nested or copied-context ``_pair_paths`` call: every other call
   computes its own gate, exactly as main.
2. One outer guard over the whole witnessed path: every exception except ``GeometryError`` and the caller's own
   cancellation (raised by ``check``) becomes the typed refusal; injected ``LinAlgError`` at each stage.
3. Every ball's centre, radius and kind are derived independently of the implementation (FAR included).
"""
from __future__ import annotations

import contextvars
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import _corner_contact_certificate as cc
from anygeometry import batch_intersections as bi
from anygeometry import material_arrangement as ma
from anygeometry.analytic_supports import _REACH_MARGIN, undecidable_contact
from anygeometry.batch_intersections import UNDECIDABLE_CONTACT
from anygeometry.errors import GeometryError

from test_fold_contact_corner_witness import _fixture
from test_s1_round3_findings import _stored_corner_end


def _hex(point):
    return tuple(float(x).hex() for x in point)


def _outcome(call):
    try:
        result = call()
    except Exception as error:      # noqa: BLE001 - compared
        return ("raise", type(error).__name__, str(error))
    return ("ok", len(result))


# ------------------------------------------------------------------------------------------- finding 1


class _NestedRoute:
    """Arms a gate failure, then makes a default query on the same domains (nested), and declines."""

    def __init__(self, monkeypatch, later=False):
        self.monkeypatch, self.later, self.nested, self.context = monkeypatch, later, None, None

    def pair(self, first, second, model, tolerance, check, point_contacts, face_tolerances):
        def nested():
            with pytest.MonkeyPatch.context() as patch:
                def armed(*args, **kwargs):
                    raise GeometryError("armed gate failure")
                patch.setattr(bi, "undecidable_contact", armed)
                return _outcome(lambda: bi._pair_paths(first, second, model, tolerance, check, point_contacts=[],
                                                       face_tolerances=face_tolerances))
        if self.later:
            self.context = contextvars.copy_context()
            self.nested = nested
        else:
            self.nested = nested()
        return None


@pytest.mark.parametrize("later", [False, True], ids=["nested", "copied context after return"])
def test_a_nested_or_copied_context_query_computes_its_own_gate(monkeypatch, later):
    first, second, tolerance = _fixture()
    ordinary = replace(second, support=replace(second.support, radius=5.5))
    seen = []
    for witness in (False, True):
        route = _NestedRoute(monkeypatch, later)
        bi._pair_paths(first, ordinary, None, tolerance, lambda: None, point_contacts=[],
                       face_tolerances=(tolerance, tolerance), route=route, corner_witness=witness)
        seen.append(route.context.run(route.nested) if later else route.nested)
    assert seen[0] == ("raise", "GeometryError", "armed gate failure")
    assert seen[1] == seen[0]


def test_no_module_context_variable_carries_gate_state():
    assert not any(isinstance(value, contextvars.ContextVar) for value in vars(bi).values())


# ------------------------------------------------------------------------------------------- finding 2


def _raise_linalg(*args, **kwargs):
    raise np.linalg.LinAlgError("injected LinAlgError")


class _Failing(list):
    def extend(self, values):
        raise np.linalg.LinAlgError("injected LinAlgError")


@pytest.mark.parametrize("stage", ["classification", "far test", "clip", "candidate filter", "return check",
                                   "list update"])
def test_an_injected_linalg_error_at_any_witnessed_stage_is_the_typed_refusal(monkeypatch, stage):
    first, second, tolerance = _fixture()
    contacts = []
    if stage == "classification":
        monkeypatch.setattr(cc, "corner_witness", _raise_linalg)
    elif stage == "far test":
        monkeypatch.setattr(cc, "far_behind_half_cylinder", _raise_linalg)
    elif stage == "clip":
        monkeypatch.setattr(bi, "_clip_intervals", _raise_linalg)
    elif stage == "candidate filter":
        # Only after the classification: main's own gate also calls ``contains`` (an error there is main's).
        armed, real_classify, real_contains = {"on": False}, bi._classify_witness, ma.MaterialDomain.contains

        def classify(*args, **kwargs):
            plan = real_classify(*args, **kwargs)
            armed["on"] = True
            return plan

        def contains(self, *args, **kwargs):
            if armed["on"]:
                _raise_linalg()
            return real_contains(self, *args, **kwargs)
        monkeypatch.setattr(bi, "_classify_witness", classify)
        monkeypatch.setattr(ma.MaterialDomain, "contains", contains)
    elif stage == "return check":
        monkeypatch.setattr(bi, "_within_ball", _raise_linalg)
    else:
        contacts = _Failing()
    with pytest.raises(GeometryError) as error:
        bi._pair_paths(first, second, None, tolerance, lambda: None, point_contacts=contacts,
                       face_tolerances=(tolerance, tolerance), corner_witness=True)
    assert type(error.value) is bi._WitnessRefusal and str(error.value) == UNDECIDABLE_CONTACT
    assert list(contacts) == []


class _Stop(Exception):
    """The caller's own cancellation (not a GeometryError)."""


def test_the_callers_cancellation_propagates_unchanged_from_the_witnessed_clip():
    first, second, tolerance = _fixture()
    calls = {"n": 0}

    def check():
        calls["n"] += 1
        if calls["n"] == 3:
            raise _Stop("caller cancelled")
    with pytest.raises(_Stop, match="caller cancelled"):
        bi._pair_paths(first, second, None, tolerance, check, point_contacts=[],
                       face_tolerances=(tolerance, tolerance), corner_witness=True)


# ------------------------------------------------------------------------------------------- finding 3


def expected_balls(first, second, tolerance):
    """Independent derivation: one ball per contact point of ``undecidable_contact`` (centre = its stored doubles,
    radius = max(_REACH_MARGIN * reach, t)); CORNER where the point is within 1e-9 of the stored corner (face 104,
    edge 283), FAR otherwise."""
    contact = undecidable_contact(first.support, second.support, tolerance=tolerance)
    corner = np.asarray(_stored_corner_end())
    out = []
    for point, reach in zip(contact.points, contact.reaches):
        kind = "CORNER" if np.linalg.norm(np.asarray(point)-corner) < 1e-9 else "FAR"
        out.append((_hex(point), float(max(_REACH_MARGIN*reach, tolerance)).hex(), kind,
                    _hex(_stored_corner_end()) if kind == "CORNER" else None))
    return sorted(out)


def check_plan_balls_match_the_independent_derivation():
    first, second, tolerance = _fixture()
    for a, b in ((first, second), (second, first)):
        plan = bi._corner_witness_plan(a, b, tolerance)
        got = sorted((_hex(ball.point), float(ball.radius).hex(), ball.kind,
                      None if ball.corner is None else _hex(ball.corner)) for ball in plan.balls)
        assert got == expected_balls(a, b, tolerance)
        assert sum(kind == "FAR" for _p, _r, kind, _c in got) == 2


def test_plan_balls_match_the_independent_derivation():
    check_plan_balls_match_the_independent_derivation()


def check_a_curve_inside_a_far_ball_of_the_real_plan_refuses():
    """A segment through 0.75 R of a FAR ball of the real plan (radius derived independently) refuses."""
    from anygeometry.arrangement_geometry import LinePath
    first, second, tolerance = _fixture()
    plan = bi._corner_witness_plan(first, second, tolerance)
    point, radius_hex, kind, _c = next(item for item in expected_balls(first, second, tolerance)
                                       if item[2] == "FAR")
    centre = np.array([float.fromhex(x) for x in point])
    radius = float.fromhex(radius_hex)
    near = centre+np.array([.75*radius, 0., 0.])
    curve = LinePath(tuple(near-[0., 1e-6, 0.]), tuple(near+[0., 1e-6, 0.]))
    with pytest.raises(GeometryError) as error:
        bi._checked_return((curve,), [], plan, [], tolerance)
    assert type(error.value) is bi._WitnessRefusal


def test_a_curve_inside_a_far_ball_of_the_real_plan_refuses():
    check_a_curve_inside_a_far_ball_of_the_real_plan_refuses()
