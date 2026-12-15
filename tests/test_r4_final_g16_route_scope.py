"""R4 final fix G16 (owner decision 116, Codex round-4 findings on 53fd5fd): the contexts-off query-carrier check of
material_arrangement does not let a far world origin widen the requested tolerance, and the main-route retry marker
is per domain and per call (a nested arrangement keeps the outer domain's retry; a callback scheduled during an
arrangement and run after it sees no stale attempt)."""
import asyncio
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve
from anygeometry.exact_curves import EllipticArc
from anygeometry.arrangement_geometry import LinePath
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _main_route, arrange_material
from anygeometry.r4_trim_membership import TrimMembershipRefusal


def _sector(shift=0., face_id=1):
    """A unit cylinder sector (angles [0, .8], heights [0, 1]) bounded by its own arcs and rulings, moved by ``shift``
    in x, without an admitted partial-trim certificate (both R4 contexts off)."""
    support = Cylinder((shift, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, .8)
    lower = EllipticArc((shift, 0, 0), (1, 0, 0), (0, 1, 0), 0, .8)
    upper = EllipticArc((shift, 0, 1), (1, 0, 0), (0, 1, 0), .8, -.8)
    edges = (lower, LinePath(tuple(lower.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(lower.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    return MaterialDomain(face_id, support, loops, _default_partial_trim=(None, loops))


def _branch(domain, shift=0.):
    return CylinderIntersectionCurve(domain.support, Cylinder((shift, 0, .5), (1, 0, 0), (0, 1, 0), .5, 1),
                                     .35, .1, 1)


def test_far_origin_does_not_widen_the_carrier_tolerance():
    shift = 2.**40
    domain = _sector(shift)
    branch = _branch(domain, shift)
    point = np.asarray(branch.evaluate(.5), dtype=float)
    # The float station cannot be placed on the face's cylinder within 1e-8 at this origin (ulp(2**40) = 2.4e-4).
    assert abs(float(np.hypot(point[0]-shift, point[1]))-1) > 1e-6
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(branch, .5, 1e-8)                        # was: True (64 eps |2**40| allowance)
    near = _sector()
    assert near.contains(_branch(near), .5, 1e-8) is True        # at the origin the main route still answers


def test_nested_arrangement_keeps_the_outer_retry():
    outer, inner = _sector(), _sector(face_id=2)
    assert outer.contains_uv((.5, .5), 1e-8) is True
    seen = []

    def inner_callback():
        if _main_route(inner) and not seen:
            try:
                seen.append(outer.contains_uv((.5, .5), 1e-8))
            except TrimMembershipRefusal as refusal:
                seen.append(refusal.predicate)
        return False
    nested = []

    def outer_callback():
        if _main_route(outer) and not nested:
            nested.append(len(arrange_material(inner, (), tolerance=1e-8, cancellation_check=inner_callback).cells))
            nested.append(_main_route(outer))                    # the outer retry is restored after the inner call
        return False
    assert len(arrange_material(outer, (), tolerance=1e-8, cancellation_check=outer_callback).cells) == 1
    assert nested == [1, True]
    assert seen == [True]                                        # was: partial_trim_source


def test_scheduled_callback_does_not_outlive_the_arrangement():
    domain = _sector()
    assert domain.contains_uv((.5, .5), 1e-8) is True
    seen = []

    async def main():
        loop = asyncio.get_running_loop()
        scheduled = []

        def query():
            try:
                seen.append(domain.contains_uv((.5, .5), 1e-8))
            except TrimMembershipRefusal as refusal:
                seen.append(refusal.predicate)

        def callback():
            if not scheduled:
                scheduled.append(loop.call_soon(query))          # captures the attempt's context
            return False
        assert len(arrange_material(domain, (), tolerance=1e-8, cancellation_check=callback).cells) == 1
        await asyncio.sleep(0)
    asyncio.run(main())
    assert seen == [True]                                        # was: partial_trim_source
    assert not _main_route(domain)
