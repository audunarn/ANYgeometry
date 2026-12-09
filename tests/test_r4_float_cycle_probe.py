"""R4 default route, inventory ``_float_cycle``: the left probe is an exact station box, not a rounded float point."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from anygeometry.material_arrangement import _float_cycle
from test_r4_rectangular_cylinder import _rectangle


def _cycle(domain):
    loop = domain.boundaries[0]
    edges = {index: SimpleNamespace(curve=path.curve) for index, path in enumerate(loop)}
    return edges, [(index, True) for index in range(len(loop))]


@pytest.mark.parametrize("start", [0., .3, 5.9])
@pytest.mark.parametrize("tolerance", [1e-9, 1e-12])
def test_ordinary_tolerances_keep_the_material_verdict(start, tolerance):
    domain = _rectangle(start, 1., 2., 3.)
    edges, chain = _cycle(domain)
    assert _float_cycle(domain, edges, chain, tolerance, 1e-12) is not None


def test_the_cycle_decision_reads_no_float_chart_midpoint_tangent_or_probe(monkeypatch):
    """The ownership of a cycle is decided from the exact station box of its left probe: the float midpoint,
    tangent and probe point of the chart (rounded outputs) are not consulted on a stored-chart cylinder."""
    from anygeometry.material_arrangement import MaterialDomain

    def forbidden(*_args, **_kwargs):
        raise AssertionError("float chart quantity used as a decision")

    domain = _rectangle(.3, 1., 2., 3.)
    edges, chain = _cycle(domain)
    for name in ("uv", "tangent", "left_probe", "contains_loop"):
        monkeypatch.setattr(MaterialDomain, name, forbidden)
    monkeypatch.setattr(MaterialDomain, "area_loop", lambda self, loop, tolerance: 1.)
    assert _float_cycle(domain, edges, chain, 1e-9, 1e-12) is not None


def test_a_hole_that_contains_the_probe_is_not_material():
    from anygeometry.material_arrangement import MaterialDomain
    domain = _rectangle(.3, 1., 2., 3.)
    outer = domain.boundaries[0]
    edges, chain = _cycle(domain)
    holed = MaterialDomain(7, domain.support, (outer, outer))
    assert _float_cycle(holed, edges, chain, 1e-9, 1e-12) is None


def _seam_cycle(start, sweep):
    import math as _m
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.surfaces import Cylinder
    from test_r4_child_support_stations import _patch
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., start, sweep)
    outer = _patch(support, 2.5, _m.pi-1e-10, 0., 1.)
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain
    domain = MaterialDomain(1, support, (tuple(ArrangementPath(curve) for curve in outer),))
    curves = _patch(support, 2.8, _m.pi, .2, .8)
    curves[1] = LinePath((-1., 0., .2), (-1., 0., .8))        # the ruling on the seam at angle pi
    edges = {index: SimpleNamespace(curve=curve) for index, curve in enumerate(curves)}
    return domain, edges, [(index, True) for index in (1, 2, 3, 0)]


def test_a_full_turn_cycle_starting_on_the_seam_ruling_is_decided():
    """Seam2's lift: the midpoint of a ruling on the seam has no unique centred lift; the full-turn probe uses
    the curve-aware lift (refused with ``angular_loop_station`` before)."""
    domain, edges, chain = _seam_cycle(-math.pi, math.tau)
    assert _float_cycle(domain, edges, chain, 1e-9, 1e-10) is not None


def test_the_periodic_lift_is_only_a_fallback_when_the_centred_lift_is_not_unique(monkeypatch):
    """Codex #8: the centred lift is kept wherever it answers (it knows the apex side and its refusals); the
    curve-aware periodic lift is used only after it refused, on a stored full turn and line / arc curves."""
    from anygeometry import r4_angular_loop, r4_default_ordering as ordering
    calls = []
    real = ordering.periodic_coordinates
    monkeypatch.setattr(ordering, "periodic_coordinates", lambda *args: calls.append(args) or real(*args))
    for sweep in (1., math.tau):
        domain = _rectangle(.3, sweep, 2., 3.)
        chart = domain._stored_angular_chart()
        r4_angular_loop.left_probe(chart, domain.boundaries[0][1].curve, 1e-9)       # an off-seam ruling
    assert calls == []
    domain, edges, chain = _seam_cycle(-math.pi, math.tau)
    assert _float_cycle(domain, edges, chain, 1e-9, 1e-10) is not None
    assert calls                                               # the seam ruling needed the fallback
