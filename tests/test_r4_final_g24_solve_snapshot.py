"""R4 exact-rational redesign round 2 (owner decisions 119-124): GPT-6.3 Astra round-8 finding 5.

``curve_quadric_roots`` snapshots the R4 context state once per solve (Codex round 7).  On 3caf5b9 that snapshot
was a bare value in a ContextVar, so

* a context copied during a solve (``copy_context`` inside the caller's cancellation callback) kept the solve's
  contexts-off snapshot after the solve had returned: an angular-patch query run in the copy later returned the
  contexts-off answer ``None`` where the same enabled query outside the copy refuses;
* a query the callback itself made (reentrant) read the outer solve's snapshot instead of the live state.

The snapshot is now a per-solve object marked finished on exit (a finished snapshot is ignored), and the caller's
callbacks run without it.  Each test below fails on 3caf5b9.
"""

from contextvars import copy_context

import pytest

from anygeometry.arrangement_geometry import BezierPath
from anygeometry.quadric_algebra import QuadricSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.quadric_events import curve_quadric_roots
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_legacy_member_support import (R4MemberSupportRefusal, live_r4_contexts, r4_contexts,
                                                  solve_contexts)
from anygeometry.surfaces import Cylinder, Plane

UNIT = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2)
Z0 = Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))
HALF = Plane((0, 0, .5), (1, 0, 0), (0, 1, 0))
BEZIER = BezierPath(((-2, -.5, 0), (0, 2, .5), (2, -.5, 1)))


def _enabled_query():
    """The out_7 cylinder-cut arc against the unit sphere with the angular patch on: refused (contexts off: None)."""
    arc = QuadricIntersectionCurve(UNIT, Z0, 0, .1)
    with experimental_angular_patch():
        try:
            return curve_quadric_roots(arc, QuadricSupport.sphere((0, 0, 0), 1), tolerance=1e-12)
        except R4MemberSupportRefusal:
            return "refused"


def _off_solve(callback, tolerance):
    # a distinct tolerance per test: a remembered answer would skip the solve and its callback
    return curve_quadric_roots(BEZIER, HALF, tolerance=tolerance, cancellation_check=callback)


def test_a_context_copied_during_a_solve_does_not_keep_its_snapshot():
    copies = []

    def callback():
        if not copies:
            copies.append(copy_context())
        return False

    answer = _off_solve(callback, 1e-9)
    assert answer == (0.5000000000000002,)       # contexts off: main's answer, unchanged
    assert copies
    assert _enabled_query() == "refused"
    assert copies[0].run(_enabled_query) == "refused"    # 3caf5b9: None (the finished OFF snapshot)


def test_a_query_inside_the_cancellation_callback_reads_the_live_state():
    inner = []

    def callback():
        if not inner:
            inner.append(_enabled_query())
        return False

    assert _off_solve(callback, 2e-9) == (0.5000000000000002,)
    assert inner == ["refused"]                  # 3caf5b9: None (the outer solve's OFF snapshot)


def test_a_finished_snapshot_is_ignored_in_a_copied_context():
    with solve_contexts((False, False)):
        copied = copy_context()

    def enabled():
        with experimental_angular_patch():
            return tuple(r4_contexts()), tuple(live_r4_contexts())
    seen, live = copied.run(enabled)
    assert live[0]
    assert seen == live                          # 3caf5b9: (False, False), the finished snapshot


def test_an_active_snapshot_still_serves_its_whole_solve():
    # control (passes on both): inside a running solve the snapshot wins over a later live change
    with solve_contexts((False, False)):
        with experimental_angular_patch():
            assert tuple(r4_contexts()) == (False, False)
            assert live_r4_contexts()[0]
