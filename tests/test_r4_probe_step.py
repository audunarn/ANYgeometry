"""R4 owner decision 15 (2026-12-09): the face-ownership probe must not cross another boundary.

The hole-ownership probe of ``_float_material_cells`` steps 32 tolerances to the left of the
hole's first curve. When the owning cell is thinner than that step, the probe lands in the
neighbouring cell and the hole is given to the wrong owner without a refusal (Codex seam2 r5).
The step is now kept only when it is proved, exactly, to cross no other boundary of the
arrangement; otherwise it is shortened, and a cell too thin for any step refuses (typed).
"""
import math

import pytest

from anygeometry import Cylinder
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _float_material_cells
from anygeometry.r4_trim_membership import TrimMembershipRefusal

TOL = 1e-7


def _rect(centre, x, y, lo, hi, cw=False, unit=TOL, radius=1.):
    """Chart rectangle between angles centre+x*unit and centre+y*unit, heights lo..hi."""
    a, b = centre+x*unit, centre+y*unit

    def point(t, z):
        return (-radius, 0., z) if t == math.pi else (radius*math.cos(t), radius*math.sin(t), z)

    def arc(z):
        return EllipticArc((0, 0, z), (radius*math.cos(a), radius*math.sin(a), 0),
                           (-radius*math.sin(a), radius*math.cos(a), 0), 0, b-a)

    edges = [arc(lo), LinePath(point(b, lo), point(b, hi)), arc(hi).subcurve(1, 0), LinePath(point(a, hi), point(a, lo))]
    if cw:
        edges = [edge.subcurve(1, 0) for edge in reversed(edges)]
    return tuple(ArrangementPath(edge) for edge in edges)


def _owners(support, centre, left_from, split, right_to, hole=(0, 8)):
    """Two sibling cells split at ``split`` and a clockwise hole inside the right one.

    Returns the number of holes given to [left, right] by ``_float_material_cells``.
    """
    left = _rect(centre, left_from, split, .1, .9)
    right = _rect(centre, split, right_to, .1, .9)
    inner = _rect(centre, *hole, .25, .75, cw=True)
    domain = MaterialDomain(1, support, (_rect(centre, left_from, right_to, .1, .9), inner))
    cycles = [(((0, True), (1, True), (2, True), (3, True)), left, (split-left_from)*TOL*.8/math.tau),
              (((4, True), (5, True), (6, True), (1, False)), right, (right_to-split)*TOL*.8/math.tau),
              (((7, True), (8, True), (9, True), (10, True)), inner, -(hole[1]-hole[0])*TOL*.5/math.tau)]
    cells, *_ = _float_material_cells(domain, cycles, TOL, 1e-13)
    return [len(cell.holes) for cell in cells]


FULL = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -math.pi, math.tau)
SECTOR = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.1, .2)


def test_full_turn_hole_in_a_thin_cell_keeps_its_owner():
    """Codex seam2 r5 repro: the owning (right) cell extends 12 tolerances left of the hole,
    so the 32-tolerance probe lands in the left cell. Main and 30a81ef give the hole to the
    left cell; the hole belongs to the right cell."""
    assert _owners(FULL, math.pi, -46, -12, 20) == [0, 1]


def test_sector_hole_in_a_thin_cell_keeps_its_owner():
    """The same defect on the centred (non-periodic) probe of a sector chart."""
    assert _owners(SECTOR, .05, -46, -12, 20) == [0, 1]


def test_ordinary_cell_keeps_the_full_step_owner():
    """A cell far wider than the step: unchanged ownership."""
    assert _owners(SECTOR, .05, -400, -100, 200) == [0, 1]
    assert _owners(FULL, math.pi, -400, -100, 20) == [0, 1]


def test_cell_thinner_than_any_step_refuses():
    """The owning cell extends a quarter tolerance left of the hole: no certified step exists."""
    with pytest.raises(TrimMembershipRefusal, match="angular_cell_ownership"):
        _owners(SECTOR, .05, -46, -.25, 20)


def _split_side(loop, side, gap):
    """Replace ruling ``side`` of a rectangle loop by two rulings leaving a height gap at 1/2."""
    paths = list(loop)
    ruling = paths[side].curve
    (x0, y0, z0), (x1, y1, z1) = ruling.start, ruling.end
    lower, upper = (.5-gap, .5+gap) if z0 < z1 else (.5+gap, .5-gap)
    paths[side:side+1] = [ArrangementPath(LinePath((x0, y0, z0), (x0, y0, lower))),
                          ArrangementPath(LinePath((x1, y1, upper), (x1, y1, z1)))]
    return tuple(paths)


def test_probe_through_a_connector_gap_keeps_its_owner():
    """Codex probe r1 (high): the divider is two traces whose consecutive ends leave a gap of
    a quarter tolerance at the probe height; the winding closes the gap as boundary (a
    connector). A probe through the gap clears both traces but crosses the connector."""
    centre, gap = .05, TOL/8
    left = _split_side(_rect(centre, -46, -12, .1, .9), 1, gap)
    right = _split_side(_rect(centre, -12, 20, .1, .9), 3, gap)
    inner = _rect(centre, 0, 8, .25, .75, cw=True)
    domain = MaterialDomain(1, SECTOR, (_rect(centre, -46, 20, .1, .9), inner))
    cycles = [(((0, True), (1, True), (11, True), (2, True), (3, True)), left, 34*TOL*.8/math.tau),
              (((4, True), (5, True), (6, True), (11, False), (1, False)), right, 32*TOL*.8/math.tau),
              (((7, True), (8, True), (9, True), (10, True)), inner, -8*TOL*.5/math.tau)]
    cells, *_ = _float_material_cells(domain, cycles, TOL, 1e-13)
    assert [len(cell.holes) for cell in cells] == [0, 1]


def test_each_boundary_piece_has_its_own_walk_budget(monkeypatch):
    """Codex probe r1 (medium): many well-separated holes must not exhaust one shared budget
    (the budget is lowered so that the pieces' first visits alone exceed it)."""
    from anygeometry import r4_angular_loop
    monkeypatch.setattr(r4_angular_loop, "_CLEARANCE_VISITS", 16)
    centre, count = .05, 12
    holes = [_rect(centre, -5500+1000*k, -5500+1000*k+8, .25, .75, cw=True) for k in range(count)]
    outer = _rect(centre, -6000, 7000, .1, .9)
    domain = MaterialDomain(1, SECTOR, (outer, *holes))
    cycles = [(tuple((e, True) for e in range(4)), outer, 1.)]
    cycles += [(tuple((4+4*k+e, True) for e in range(4)), hole, -1e-9) for k, hole in enumerate(holes)]
    cells, *_ = _float_material_cells(domain, cycles, TOL, 1e-13)
    assert [len(cell.holes) for cell in cells] == [count]


def test_clear_probe_in_the_boundary_band_tries_a_shorter_step():
    """Codex probe r2 (medium): the divider 16.5 tolerances from the station: 32 crosses it,
    16 clears it but lands in the classifier's boundary band, 8 decides the owner."""
    assert _owners(SECTOR, .05, -46, -16.5, 20) == [0, 1]


def test_probe_that_cannot_be_constructed_tries_a_shorter_step():
    """Codex probe r2 (medium): a full-turn cylinder of radius 16 tolerances; the hole starts
    with a seam ruling (periodic lift). The 32-tolerance step turns 2 radians and fails the
    quarter-turn guard; the 16-tolerance step decides the owner."""
    radius = 16*TOL
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), radius, 1, -math.pi, math.tau)
    rect = lambda x, y, lo, hi, cw=False: _rect(math.pi, x, y, lo, hi, cw, unit=1., radius=radius)
    left, right, inner = rect(-2.5, -1.4, .1, .9), rect(-1.4, .5, .1, .9), rect(0, .3, .25, .75, cw=True)
    domain = MaterialDomain(1, support, (rect(-2.5, .5, .1, .9), inner))
    cycles = [(((0, True), (1, True), (2, True), (3, True)), left, 1.1*radius*.8/math.tau),
              (((4, True), (5, True), (6, True), (1, False)), right, 1.9*radius*.8/math.tau),
              (((7, True), (8, True), (9, True), (10, True)), inner, -.3*radius*.5/math.tau)]
    cells, *_ = _float_material_cells(domain, cycles, TOL, 1e-13)
    assert [len(cell.holes) for cell in cells] == [0, 1]


def test_hole_starting_with_a_folded_branch_keeps_the_full_step():
    """Codex probe r2 (high): the station of a both_sine branch lies on the connector between
    its two fold sides; that connector is part of the source edge, so it is exempt."""
    from anygeometry.branch_algebra import BezierRuledSupport
    from anygeometry.branch_curves import BezierQuadricCurve
    z = .25
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.2, math.pi+.4)
    first = BezierRuledSupport(((-1., 0., z), (0., 0., z+.125), (1., 0., z)), (0., 1., 0.))
    branch = BezierQuadricCurve(first, support, 0., 1., parameterization="both_sine")
    outer = _rect(0., -.15/TOL, (math.pi+.15)/TOL, .1, .9)
    hole = tuple(ArrangementPath(edge) for edge in
                 (branch, LinePath((1., 0., z), (1., 0., .75)),
                  EllipticArc((0., 0., .75), (1., 0., 0.), (0., 1., 0.), 0., math.pi), LinePath((-1., 0., .75), (-1., 0., z))))
    domain = MaterialDomain(1, support, (outer, hole))
    cycles = [(tuple((i, True) for i in range(4)), outer, 1.), (tuple((i, True) for i in range(4, 8)), hole, -.1)]
    cells, *_ = _float_material_cells(domain, cycles, TOL, 1e-13)
    assert [len(cell.holes) for cell in cells] == [1]


def test_a_long_hole_loop_does_not_exhaust_the_connector_budget():
    """Codex probe r3 (medium): a hole whose top arc is split into many pieces; every
    connector must be constructed on its own budget, not one engine shared by the loop."""
    centre, count = .05, 1500
    hole = list(_rect(centre, -500, 500, .25, .75, cw=True))
    top = next(k for k, path in enumerate(hole) if type(path.curve) is EllipticArc and path.curve.center[2] == .75)
    arc = hole[top].curve
    hole[top:top+1] = [ArrangementPath(arc.subcurve(k/count, (k+1)/count)) for k in range(count)]
    outer = _rect(centre, -1000, 1000, .1, .9)
    domain = MaterialDomain(1, SECTOR, (outer, tuple(hole)))
    cycles = [(tuple((e, True) for e in range(4)), outer, 1.),
              (tuple((4+e, True) for e in range(len(hole))), tuple(hole), -1e-9)]
    cells, *_ = _float_material_cells(domain, cycles, TOL, 1e-13)
    assert [len(cell.holes) for cell in cells] == [1]


def test_only_the_internal_fold_connector_belongs_to_the_branch():
    """Codex probe r3 (low): on a single-edge both_sine loop the closing connector (end to
    start) is a vertex, not the station's fold connector, and stays checked."""
    from anygeometry.branch_algebra import BezierRuledSupport
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.r4_angular_loop import _Span, _loop_pieces
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.2, math.pi+.4)
    first = BezierRuledSupport(((-1., 0., .25), (0., 0., .375), (1., 0., .25)), (0., 1., 0.))
    branch = BezierQuadricCurve(first, support, 0., 1., parameterization="both_sine")
    chart = MaterialDomain(1, support, ())._stored_angular_chart()
    pieces = _loop_pieces(chart, (4,), (ArrangementPath(branch),))
    assert [(edge, isinstance(piece, _Span)) for edge, piece in pieces] == [(4, True), (4, True), (4, False), (None, False)]


def test_a_classifier_refusal_keeps_its_reason_when_no_step_decides():
    """Codex probe r4 (medium, pre-existing on 30a81ef: a loop-wide classifier budget). When the
    caller's classification refuses at every cleared step, that first refusal is raised, as the
    unchanged 32-tolerance probe raised it on 30a81ef, not a generic ownership refusal."""
    from anygeometry.r4_angular_loop import certified_left_probe, probe_boundaries
    outer, hole = _rect(.05, -400, 200, .1, .9), _rect(.05, 0, 8, .25, .75, cw=True)
    chart = MaterialDomain(1, SECTOR, (outer, hole))._stored_angular_chart()
    bounds = probe_boundaries(chart, [((0, 1, 2, 3), outer), ((4, 5, 6, 7), hole)])
    calls = []

    def refuse(point):
        calls.append(point)
        chart.refuse("angular_loop_membership", f"classifier refusal {len(calls)}")

    with pytest.raises(TrimMembershipRefusal, match="classifier refusal 1$"):
        certified_left_probe(chart, hole[0].curve, bounds, 4, TOL, refuse)
    assert len(calls) == 5                                   # every step was cleared and tried


def test_the_boundary_prepass_calls_the_check():
    """Codex probe r5 (medium): cancellation requested on entry stops the boundary prepass
    at its first piece, before any span of a long loop is evaluated."""
    class Cancelled(Exception):
        pass

    def cancelled():
        raise Cancelled

    hole = _rect(.05, 0, 8, .25, .75, cw=True)
    outer = _rect(.05, -400, 200, .1, .9)
    domain = MaterialDomain(1, SECTOR, (outer, hole))
    cycles = [(tuple((e, True) for e in range(4)), outer, 1.), (tuple((4+e, True) for e in range(4)), hole, -1e-9)]
    with pytest.raises(Cancelled) as raised:
        _float_material_cells(domain, cycles, TOL, 1e-13, check=cancelled)
    assert "_loop_pieces" in {frame.name for frame in raised.traceback}
