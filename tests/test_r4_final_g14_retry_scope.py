"""R4 final fix G14 (owner decision 116, Codex round-3 findings on 3d9de73): the contexts-off main-route retry of
material_arrangement keeps the query-carrier check (also inside the retry and for an affine branch image), bounds
the predicate budget across both attempts, reads one-shot ``points`` once, and is scoped to the retried domain."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve, GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.arrangement_geometry import LinePath
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _main_route, arrange_material
from anygeometry.r4_trim_membership import TrimMembershipRefusal

_IDENTITY = tuple(tuple(row) for row in np.eye(4))
_SCALE_XY = ((2., 0., 0., 0.), (0., 2., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))


def _sector():
    """A unit cylinder sector (angles [0, .8], heights [0, 1]) bounded by its own arcs and rulings, without an
    admitted partial-trim certificate (both R4 contexts off)."""
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, .8)
    lower = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0, .8)
    upper = EllipticArc((0, 0, 1), (1, 0, 0), (0, 1, 0), .8, -.8)
    edges = (lower, LinePath(tuple(lower.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(lower.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    return MaterialDomain(1, support, loops, _default_partial_trim=(None, loops))


def _branch(domain, *, radius=None, transform=_SCALE_XY):
    branch = CylinderIntersectionCurve(domain.support, Cylinder((0, 0, .5), (1, 0, 0), (0, 1, 0), .5, 1),
                                       .35, .1, 1, transform=transform)
    if radius is not None:
        branch = replace(branch, first=replace(branch.first, radius=radius))
    return branch


def test_retry_keeps_the_query_carrier_check_for_an_off_face_trace():
    domain = _sector()
    trace = _branch(domain, radius=1.1, transform=_IDENTITY)
    assert abs(np.hypot(*trace.evaluate(.5)[:2]) - 1.1) < 1e-12
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(trace, .5, 1e-8)
    seen = []

    def callback():
        if _main_route(domain) and not seen:
            try:
                seen.append(domain.contains(trace, .5, 1e-8))
            except TrimMembershipRefusal as refusal:
                seen.append(refusal.predicate)
        return False
    arrange_material(domain, (), tolerance=1e-8, cancellation_check=callback)
    assert len(seen) == 1 and type(seen[0]) is str, seen         # the retry refuses as the first path does
    with pytest.raises(GeometryError):
        arrange_material(domain, (ArrangementPath(trace),), tolerance=1e-8)     # was: 3 cells keeping the trace


def test_carrier_check_sees_the_affine_transform():
    domain = _sector()
    branch = _branch(domain)
    point = branch.evaluate(.5)
    assert abs(np.hypot(point[0], point[1]) - 2) < 1e-12           # radius 2: one unit off the face
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(branch, .5, 1e-8)                           # was: True


def test_on_face_branch_still_takes_the_main_route():
    domain = _sector()
    branch = _branch(domain, transform=_IDENTITY)
    assert abs(np.hypot(*branch.evaluate(.5)[:2]) - 1) < 1e-12
    assert domain.contains(branch, .5, 1e-8) is True


def test_retry_does_not_renew_the_predicate_budget():
    domain = _sector()
    count = [0]

    def check():
        count[0] += 1
        return False
    arrange_material(domain, (), tolerance=1e-8, cancellation_check=check)
    unbudgeted = count[0]
    count[0] = 0
    with pytest.raises(GeometryError, match="predicate budget exhausted"):
        arrange_material(domain, (), tolerance=1e-8, cancellation_check=check, max_predicates=26)
    assert count[0] <= 27                                            # was: 52 checks, then success
    count[0] = 0
    arranged = arrange_material(domain, (), tolerance=1e-8, cancellation_check=check, max_predicates=unbudgeted)
    assert len(arranged.cells) == 1 and count[0] == unbudgeted


def test_retry_reads_one_shot_points_once():
    domain = _sector()
    point = SimpleNamespace(position=tuple(domain.support.evaluate(.5, .5)))
    listed = arrange_material(domain, (), tolerance=1e-8, points=(point,), max_predicates=10000)
    streamed = arrange_material(domain, (), tolerance=1e-8, points=iter((point,)), max_predicates=10000)
    assert (len(streamed.cells), len(streamed.paths)) == (len(listed.cells), len(listed.paths)) == (2, 8)


def test_retry_does_not_suppress_the_fallback_on_another_domain():
    domain, other = _sector(), replace(_sector(), face_id=2)
    assert other.contains_uv((.5, .5), 1e-8) is True
    seen = []

    def callback():
        if _main_route(domain) and not seen:
            try:
                seen.append(other.contains_uv((.5, .5), 1e-8))
            except TrimMembershipRefusal as refusal:
                seen.append(refusal.predicate)
        return False
    assert len(arrange_material(domain, (), tolerance=1e-8, cancellation_check=callback).cells) == 1
    assert seen == [True]                                            # was: partial_trim_source
