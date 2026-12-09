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



@pytest.mark.parametrize("band", [(.02, .04), (1., 1.2), (.0165, .024)])
def test_the_left_probe_step_is_proved_clear_of_every_arrangement_edge(band):
    """Owner decision 15 on the default route (probe session, open item 1): a hole 20..40 tolerances above the
    bottom edge of a cylinder rectangle (tolerance 1e-3). The unchecked 32-tolerance probe of the outer cycle landed
    inside the hole: the outer face was not material and the hole had no owner (typed refusal). The step is now
    proved clear of every arrangement edge (16 tolerances here): one cell owning the hole, as for a hole far away.
    Band (.0165, .024), Codex task-4 round 1: the cleared 16-tolerance probe lies .0005 below the hole, in its
    tolerance band (Boundary); that is not decisive, so the 8-tolerance step decides."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material

    z0, z1 = band
    domain = _rectangle(.3, 1., 2., 3.)
    a, b = .7, .9

    def at(angle, z):
        return 2.*math.cos(angle), 2.*math.sin(angle), z

    def arc(z):
        return EllipticArc((0., 0., z), (2., 0., 0.), (0., 2., 0.), a, b-a)

    hole = (ArrangementPath(LinePath(at(a, z0), at(a, z1))), ArrangementPath(arc(z1)),
            ArrangementPath(LinePath(at(b, z1), at(b, z0))), ArrangementPath(arc(z0).subcurve(1., 0.)))
    holed = MaterialDomain(7, domain.support, (domain.boundaries[0], hole))
    arranged = arrange_material(holed, (), tolerance=1e-3, area_tolerance=1e-8)
    assert [len(cell.holes) for cell in arranged.cells] == [1]


def test_the_probe_clearance_polls_cancellation(monkeypatch):
    """Codex task-4 round 1: the clearance walk of the certified left probe ran without the arrangement's
    cancellation and predicate check; cancellation made pending at the first clearance piece was never polled."""
    from anygeometry import r4_angular_loop
    from anygeometry.material_arrangement import arrange_material
    from anygeometry.errors import GeometryError

    pending = [False]
    original = r4_angular_loop._piece_clear

    def piece_clear(*args):
        pending[0] = True
        return original(*args)
    monkeypatch.setattr(r4_angular_loop, "_piece_clear", piece_clear)
    with pytest.raises(GeometryError, match="cancelled"):
        arrange_material(_rectangle(.3, 1., 2., 3.), (), tolerance=1e-3, area_tolerance=1e-8,
                         cancellation_check=lambda: pending[0])
