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

