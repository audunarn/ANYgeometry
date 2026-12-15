"""R4 final fix G11 (owner decision 115, Codex round-2 findings on a199ab4): the contexts-off main-route fallback of
G9 stays inside its scope. A query whose own carrier is not the face's support keeps its refusal; the retry flag
does not leak into a callback that enables a context or queries another domain; an explicit predicate budget
survives the arrangement retry."""
import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve
from anygeometry import material_arrangement
from anygeometry.arrangement_geometry import LinePath
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.r4_trim_membership import TrimMembershipRefusal, experimental_trim_membership
from test_r4_final_g9_contexts_off_main_route import _tip_domain


def _sector_domain():
    """A unit cylinder sector (angles [0, .8], heights [0, 1]) without an authored binding or partial certificate."""
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, .8)
    corners = [tuple(support.evaluate(u, v)) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
    boundary = tuple(ArrangementPath(LinePath(corners[i], corners[(i+1) % 4])) for i in range(4))
    return MaterialDomain(1, support, (boundary,))


def _off_carrier_query():
    """A cylinder-intersection branch on a radius-2 cylinder: its point at .5 projects inside the sector chart but
    lies one unit off the face."""
    carrier = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 2, 1, .3, .1)
    other = Cylinder((-3, 0, .5), (1, 0, 0), (0, 1, 0), .8, 6)
    return CylinderIntersectionCurve(carrier, other, .3, .1, 1)


def test_off_carrier_query_keeps_its_refusal_with_contexts_off():
    domain, query = _sector_domain(), _off_carrier_query()
    point = query.evaluate(.5)
    assert abs(np.hypot(point[0], point[1]) - 2) < 1e-12
    u, v = domain.support.local_uv(point)
    assert 0 < u < 1 and 0 < v < 1          # the projection lands inside the face
    with pytest.raises(TrimMembershipRefusal, match="identical native carrier"):
        domain.contains(query, .5, 1e-8)
    assert material_arrangement._CONTEXTS_OFF_ROUTE.get() is None


def test_on_carrier_query_still_takes_main_route_on_unbound_loop_span():
    domain, boundary = _tip_domain()
    lower = boundary[1].curve
    # The loop's CylinderIntersectionCurve spans have no published-output bound; the query branch lies on the face.
    assert domain.contains(lower, .5, 1e-9) is True
    assert domain.contains(lower, .5, 1e-9, boundary=False) is False


def test_retry_flag_does_not_leak_into_a_context_on_callback_query():
    tip, _boundary = _tip_domain()
    other = _sector_domain()
    with experimental_trim_membership():
        with pytest.raises(TrimMembershipRefusal, match="cylinder_source"):
            other.contains_uv(np.asarray((.5, .5)), 1e-9)
    outcomes = []

    def callback():
        if material_arrangement._CONTEXTS_OFF_ROUTE.get() not in (None, "r4") and not outcomes:   # the main retry
            with experimental_trim_membership():
                try:
                    outcomes.append(other.contains_uv(np.asarray((.5, .5)), 1e-9))
                except TrimMembershipRefusal as refusal:
                    outcomes.append(refusal.predicate)
            with experimental_trim_membership():
                try:
                    outcomes.append(tip.contains_uv(np.asarray((.5, .5)), 1e-9))
                except TrimMembershipRefusal as refusal:
                    outcomes.append(refusal.predicate)
    arranged = arrange_material(tip, (), tolerance=1e-9, area_tolerance=1e-9, cancellation_check=callback)
    assert len(arranged.cells) == 1
    assert len(outcomes) == 2 and all(type(item) is str for item in outcomes), outcomes


def test_retry_with_explicit_predicate_budget_builds_a_fresh_policy():
    domain, _boundary = _tip_domain()
    expected = arrange_material(domain, (), tolerance=1e-9, area_tolerance=1e-9)
    budgeted = arrange_material(domain, (), tolerance=1e-9, area_tolerance=1e-9, max_predicates=1_000_000)
    assert len(budgeted.cells) == len(expected.cells) == 1
    assert budgeted.area == expected.area
