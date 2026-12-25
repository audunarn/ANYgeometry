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


@pytest.mark.parametrize("kept_boxes", (False, True))
def test_the_probe_clearance_polls_cancellation(monkeypatch, kept_boxes):
    """Codex task-4 round 1: the clearance walk of the certified left probe ran without the arrangement's
    cancellation and predicate check; cancellation made pending at the first clearance piece was never polled. ``kept_boxes``: pending at the first
    box that tells a piece apart without a walk (``_FarPieces``), else at the first walk, with no piece told so."""
    from anygeometry import material_arrangement, r4_angular_loop
    from anygeometry.material_arrangement import arrange_material
    from anygeometry.errors import GeometryError

    monkeypatch.setattr(material_arrangement, "_SIGN_AREA", math.inf)      # an uncut loop is probed too
    pending = [False]
    original = r4_angular_loop._piece_clear

    def piece_clear(*args):
        pending[0] = True
        return original(*args)
    monkeypatch.setattr(r4_angular_loop, "_piece_clear", piece_clear)
    if kept_boxes:
        form = r4_angular_loop._FarPieces._box

        def box(*args):
            pending[0] = True
            return form(*args)
        monkeypatch.setattr(r4_angular_loop._FarPieces, "_box", box)
    else:
        monkeypatch.setattr(r4_angular_loop._FarPieces, "at", lambda self, segment: None)
    with pytest.raises(GeometryError, match="cancelled"):
        arrange_material(_rectangle(.3, 1., 2., 3.), (), tolerance=1e-3, area_tolerance=1e-8,
                         cancellation_check=lambda: pending[0])


class _Cancelled(Exception):
    pass


def _cuts(count):
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.material_arrangement import ArrangementPath

    domain = _rectangle(.3, math.pi/2, 2., 3.)
    u = (2*math.cos(.3), 2*math.sin(.3), 0.)
    v = (-2*math.sin(.3), 2*math.cos(.3), 0.)
    return domain, [ArrangementPath(EllipticArc((0., 0., 3.*k/(count+1)), u, v, 0., math.pi/2))
                    for k in range(1, count+1)]


def test_the_clearance_work_per_cell_is_bounded(monkeypatch):
    """Codex task-4 round 1, finding 3: every probe step was walked against every clearance piece of the
    arrangement (15 cuts of a quarter cylinder: 3298 piece walks, 0.37 s -> 3.05 s). Pieces whose exact v range is
    disjoint from the step's are clear (positive axial distance) and are not walked: about 11 walks per cell."""
    from anygeometry import r4_angular_loop
    from anygeometry.material_arrangement import arrange_material

    walks = [0]
    original = r4_angular_loop._piece_clear

    def piece_clear(*args):
        walks[0] += 1
        return original(*args)
    monkeypatch.setattr(r4_angular_loop, "_piece_clear", piece_clear)
    domain, traces = _cuts(15)
    arranged = arrange_material(domain, traces, tolerance=1e-3, area_tolerance=1e-8)
    assert len(arranged.cells) == 16
    assert walks[0] <= 12*16


def _subdivided_top(pieces):
    from anygeometry.material_arrangement import ArrangementPath

    domain = _rectangle(.3, 1., 2., 3.)
    bottom, up, top, down = domain.boundaries[0]
    loop = (bottom, up, *(ArrangementPath(top.curve.subcurve(k/pieces, (k+1)/pieces)) for k in range(pieces)), down)
    return domain, loop


def test_a_finely_subdivided_cycle_edge_keeps_the_material_verdict():
    """Codex task-4 round 1, finding 3: the cycle's top arc in 1500 pieces (same geometry and area). The own-side
    classifier shared one arithmetic engine over 1503 spans and refused after 28 s; 9d8f2e8 decided material in
    0.8 s. Far runs of spans are one chord each (exact winding), so the verdict is material again."""
    domain, loop = _subdivided_top(1500)
    edges = {index: SimpleNamespace(curve=path.curve) for index, path in enumerate(loop)}
    chain = [(index, True) for index in range(len(loop))]
    assert _float_cycle(domain, edges, chain, 1e-3, 1e-8) is not None


@pytest.mark.parametrize("pieces", [2, 40])
def test_far_runs_classify_as_the_span_walk(pieces):
    """The far-run chord gives the span walk's verdict wherever the walk decides (Interior, Exterior, Boundary)."""
    from anygeometry.r4_angular_loop import AngularLoop

    domain, loop = _subdivided_top(pieces)
    chart = domain._stored_angular_chart()
    own = AngularLoop.bind(chart, loop)
    tolerance = 1e-3
    compared = 0
    for u in (-.2, 0., 1e-4, .3, .5, .9999, 1., 1.3):
        for v in (-.1, 0., 2e-4, .01, .5, .99, .9997, 1., 1.2):
            try:
                walked = own.classify((u, v), tolerance)
            except Exception as refusal:
                walked = type(refusal).__name__
            assert own.classify((u, v), tolerance, far_runs=True) == walked or walked == "TrimMembershipRefusal"
            compared += walked != "TrimMembershipRefusal"
    assert compared > 60


def test_the_axial_index_returns_every_piece_meeting_the_range(monkeypatch):
    """The query structure, on synthetic ranges: fixed boxes have none of their own (owner decision 47)."""
    from fractions import Fraction
    import random

    from anygeometry import r4_angular_loop
    from anygeometry.exact_predicates import Box
    from anygeometry.r4_angular_loop import _AxialIndex

    monkeypatch.setattr(r4_angular_loop, "_index_range",
                        lambda piece, profile: None if piece is None else (piece[1].lo, piece[1].hi))
    generator = random.Random(5)
    for size in (0, 1, 2, 7, 50):
        pieces = []
        for _ in range(size):
            if generator.random() < .1:
                pieces.append(None)
                continue
            low = Fraction(generator.randint(-50, 50), 10)
            pieces.append((Box(Fraction(0), Fraction(1)), Box(low, low+Fraction(generator.randint(0, 30), 10))))
        index = _AxialIndex(pieces)
        for _ in range(40):
            low = Fraction(generator.randint(-60, 60), 10)
            high = low+Fraction(generator.randint(0, 20), 10)
            expected = [position for position, piece in enumerate(pieces)
                        if piece is None or (piece[1].lo <= high and piece[1].hi >= low)]
            assert index.query(low, high) == expected


def test_the_final_side_predicate_polls_cancellation(monkeypatch):
    """Codex task-4 round 2: cancellation made pending in the classifier's last side predicate was not polled;
    the arrangement returned a cell. Asked at every side predicate of the arrangement, the last included (their
    number depends on how many loops are asked)."""
    from anygeometry import exact_predicates, material_arrangement
    from anygeometry.errors import GeometryError
    from anygeometry.material_arrangement import arrange_material

    monkeypatch.setattr(material_arrangement, "_SIGN_AREA", math.inf)      # an uncut loop is probed too
    calls, last, original = [0], [math.inf], exact_predicates.point_in_polygon

    def point_in_polygon(*args):
        calls[0] += 1
        return original(*args)
    monkeypatch.setattr(exact_predicates, "point_in_polygon", point_in_polygon)

    def arrange():
        calls[0] = 0
        return arrange_material(_rectangle(.3, 1., 2., 3.), (), tolerance=1e-3, area_tolerance=1e-8,
                                cancellation_check=lambda: calls[0] >= last[0])
    assert arrange().cells
    count = calls[0]
    assert count >= 2                                       # each direction of the loop
    for last[0] in range(1, count+1):
        with pytest.raises(GeometryError, match="cancelled"):
            arrange()
        assert calls[0] == last[0]


def test_the_classifier_polls_before_its_end_checks():
    """Codex task-4 round 2: seam lift, end enclosures and connector checks ran before the first poll; a query on
    a loop end returned Boundary without polling."""
    from anygeometry.exact_predicates import Canonical
    from anygeometry.r4_angular_loop import AngularLoop, _midpoint

    domain = _rectangle(.3, 1., 2., 3.)
    loop = AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0])
    engine = Canonical(1)
    corner = tuple(_midpoint(box) for box in loop.spans[0].uv(engine, engine.box(0)))

    def cancelled():
        raise _Cancelled()
    assert loop.classify(corner, 1e-3) == "Boundary"
    with pytest.raises(_Cancelled):
        loop.classify(corner, 1e-3, check=cancelled)


def test_the_probe_setup_polls_per_step_and_per_piece():
    """Codex task-4 round 2: an unbounded piece returned before polling, and the spans of edges in no walked cycle
    were bound without a poll."""
    from anygeometry import r4_angular_loop
    from anygeometry.material_arrangement import _ArrangementProbeBounds

    domain = _rectangle(.3, 1., 2., 3.)
    chart = domain._stored_angular_chart()

    def cancelled():
        raise _Cancelled()
    with pytest.raises(_Cancelled):
        r4_angular_loop.certified_left_probe(chart, domain.boundaries[0][0].curve, [(None, None)], 0, 1e-3,
                                             lambda point: True, check=cancelled)
    from anygeometry.arrangement_geometry import LinePath

    loop = domain.boundaries[0]
    ruling = SimpleNamespace(curve=LinePath((2.*math.cos(.8), 2.*math.sin(.8), 0.),
                                            (2.*math.cos(.8), 2.*math.sin(.8), 3.)))
    edges = [SimpleNamespace(curve=path.curve) for path in loop]+[ruling]
    polls = [0]

    def count():
        polls[0] += 1
    pieces = _ArrangementProbeBounds(domain, edges, [[(index, True) for index in range(4)]], count)()
    assert len(pieces) == 9
    assert polls[0] >= len(pieces)


@pytest.mark.parametrize("pieces", [2, 4])
def test_a_far_run_through_the_chart_cut_is_not_a_chord(pieces):
    """Own review of the far-run chord: a run is a continuous chart path only if its lift never meets the cut.
    The top arc taken the long way round (through the cut opposite the chart centre) in pieces: the span walk
    refuses, and the chord decided Interior. Spans are joined into a far run only when certainly ahead of the axis
    along the chart centre's direction, so the run is walked and refuses too."""
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    domain = _rectangle(.3, 1., 2., 3.)
    bottom, up, _, down = domain.boundaries[0]
    u = (2*math.cos(1.3), 2*math.sin(1.3), 0.)
    v = (-2*math.sin(1.3), 2*math.cos(1.3), 0.)
    around = EllipticArc((0., 0., 3.), u, v, 0., 2*math.pi-1.)
    loop = (bottom, up, *(ArrangementPath(around.subcurve(k/pieces, (k+1)/pieces)) for k in range(pieces)), down)
    own = AngularLoop.bind(domain._stored_angular_chart(), loop)
    for query in ((.5, .01), (.5, .5)):
        with pytest.raises(TrimMembershipRefusal):
            own.classify(query, 1e-3)
        with pytest.raises(TrimMembershipRefusal):
            own.classify(query, 1e-3, far_runs=True)


def _kept(domain, loop):
    edges = [SimpleNamespace(curve=path.curve) for path in loop]
    chain = tuple((index, True) for index in range(len(edges)))
    try:
        return _float_cycle(domain, edges, chain, 1e-3, 1e-8) is not None
    except Exception as refusal:
        return type(refusal).__name__


def _both(loop, chart, query):
    from anygeometry.r4_angular_loop import AngularLoop

    angular = AngularLoop.bind(chart, loop)
    verdicts = []
    for far in (False, True):
        try:
            verdicts.append(angular.classify(query, 1e-3, far_runs=far))
        except Exception as refusal:
            verdicts.append(type(refusal).__name__)
    return verdicts


def test_a_far_run_does_not_skip_an_open_joint():
    """Codex focused review of 785ac75, finding 2: the top arc in two subranges with a .0015 gap between them (both
    ends near one arrangement vertex). The span walk refuses the closure; the far-run chord skipped it and the
    open cycle was kept. A run now continues only across a joint whose closure is certified exactly."""
    from anygeometry.material_arrangement import ArrangementPath

    domain = _rectangle(0., 1., 1., 1.)
    bottom, up, top, down = domain.boundaries[0]
    loop = (bottom, up, ArrangementPath(top.curve.subcurve(0., .49925)), ArrangementPath(top.curve.subcurve(.50075, 1.)),
            down)
    assert _both(loop, domain._stored_angular_chart(), (.5, .1)) == ["TrimMembershipRefusal"]*2
    assert _kept(domain, loop) is not True


def test_connectors_through_the_chart_cut_are_walked():
    """Codex focused review of 785ac75, finding 1: a unit-cylinder cycle (chart [-.5, .5]) whose distant top goes
    round through the cut at z = .8 and back at z = 1. Two connectors there cannot be formed (an unbounded piece,
    never cleared); the axial index dropped them by their spans' v range and the far run decided Interior, so the
    cycle was kept. A connector has a range only between spans certainly away from the cut."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.material_arrangement import ArrangementPath

    domain = _rectangle(-.5, 1., 1., 3.)

    def line(angle, z0, z1):
        return ArrangementPath(LinePath((math.cos(angle), math.sin(angle), z0), (math.cos(angle), math.sin(angle), z1)))

    def arc(z, start, sweep):
        return ArrangementPath(EllipticArc((0., 0., z), (-1., 0., 0.), (0., -1., 0.), start, sweep))
    loop = (domain.boundaries[0][0], line(.5, 0, .8), arc(.8, .5-math.pi, math.pi-.5), arc(.8, 0, .1),
            line(math.pi+.1, .8, 1), arc(1, .1, -.1), arc(1, 0, -math.pi-.5), line(-.5, 1, 0))
    assert _both(loop, domain._stored_angular_chart(), (.5, .01)) == ["TrimMembershipRefusal"]*2
    assert _kept(domain, loop) is not True


def test_a_cone_cycle_past_its_apex_is_not_a_far_run():
    """Codex focused review of 785ac75, finding 1 (cone): a cycle running past the apex to z = 1.2. The span walk
    refuses; the far-run chord decided Interior and the cycle was kept. Far runs are taken on cylinders only."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain
    from anygeometry.surfaces import Cone

    def point(angle, z):
        return (1-z)*math.cos(angle), (1-z)*math.sin(angle), z

    def line(angle, low, high):
        return ArrangementPath(LinePath(point(angle, low), point(angle, high)))

    def arc(z, start, sweep):
        return ArrangementPath(EllipticArc((0, 0, z), (1-z, 0, 0), (0, 1-z, 0), start, sweep))
    bottom = arc(0, 0, 1)
    domain = MaterialDomain(7, Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 0, 1, 0, 1),
                            ((bottom, line(1, 0, .8), arc(.8, 1, -1), line(0, .8, 0)),))
    loop = (bottom, line(1, 0, .5), line(1, .5, 1), line(1, 1, 1.2), arc(1.2, 1, -1), line(0, 1.2, 1), line(0, 1, .5),
            line(0, .5, 0))
    assert _both(loop, domain._stored_angular_chart(), (.5, .1)) == ["TrimMembershipRefusal"]*2
    assert _kept(domain, loop) is not True


def test_a_full_turn_connector_is_always_walked():
    """Codex re-review of 61c50d6, finding 1: on a full-turn chart (radius 5) the connector from (3, -4, 2) to
    (3, 4, 2) cannot be formed (its chart copy is not resolved), but the axial index dropped it by its spans'
    v range. Full-turn connectors have no axial range: they are walked and never cleared, as before the index.
    Owner decision 38: a full-turn chart is outside the shortcut envelope."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.r4_angular_loop import _chart_envelope, _Connector, _index_range, _Span, _span_profile
    from anygeometry.r4_default_ordering import StoredChart
    from anygeometry.surfaces import Cylinder

    chart = StoredChart.bind(7, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 5, 3, -math.pi, math.tau))
    first = _Span.bind(chart, LinePath((3, -4, 1), (3, -4, 2)))
    second = _Span.bind(chart, LinePath((3, 4, 2), (3, 4, 1)))
    assert _chart_envelope(chart) is None
    assert _index_range(_Connector(chart, first, second), lambda span: _span_profile(span, None)) is None


def test_a_lift_ahead_only_at_a_tiny_scale_is_not_shortcut():
    """Codex re-review of 61c50d6, finding 3: two ellipse spans 2**-140 from the axis (cylinder origin (-e, 0, 0)).
    Their along-centre bound was positive (about 6e-43) but the lift of their joint could not be formed: the span
    walk refuses, the far run and the axial index shortcut it. A bound counts only from a sixteenth of the radius."""
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.r4_angular_loop import _ahead, _chart_envelope, _Connector, _index_range, _Span, _span_profile
    from anygeometry.r4_default_ordering import StoredChart
    from anygeometry.surfaces import Cylinder

    e = 2.**-140
    chart = StoredChart.bind(7, Cylinder((-e, 0, 0), (0, 0, 1), (1, 0, 0), 1, 3, -.5, 1))
    first, second = (_Span.bind(chart, EllipticArc((-1, 0, 1), (1, 0, 0), (0, 1, 0), start, sweep))
                     for start, sweep in ((0, e/8), (e/8, -e/8)))
    envelope = _chart_envelope(chart)
    assert _ahead(first, envelope) is None
    assert _index_range(_Connector(chart, first, second), lambda span: _span_profile(span, envelope)) is None


def _unit_chart():
    from anygeometry.r4_default_ordering import StoredChart
    from anygeometry.surfaces import Cylinder

    return StoredChart.bind(7, Cylinder((-1, 0, 0), (0, 0, 1), (1, 0, 0), 1, 3, -.5, 1))


def _cancelling_top(amplitude, sweep, gap=0., height=2.):
    """A unit-cylinder cycle whose top is two ellipse spans out and back over [0, sweep] (centre (-amplitude, 0, z),
    axes (amplitude, 0, 0) and (0, 1, 0)): large cancelling coefficients for a large amplitude; ``gap`` opens the
    joint between them."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.exact_curves import EllipticArc

    ellipse = ((-amplitude, 0, height), (amplitude, 0, 0), (0, 1, 0))
    return (LinePath((0, 0, .25), (0, -.4, .25)), LinePath((0, -.4, .25), (0, -.4, height)),
            LinePath((0, -.4, height), (0, 0, height)), EllipticArc(*ellipse, 0, sweep),
            EllipticArc(*ellipse, sweep+gap, -sweep-gap), LinePath((0, 0, height), (0, 0, .25)))


def _outcome(call):
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    try:
        return call()
    except TrimMembershipRefusal as refusal:
        return f"refused: {refusal}"


def _probe_both(chart, curves, source, tolerance):
    """``certified_left_probe`` with the axial index and with every piece walked (the clearance walk alone)."""
    from anygeometry import r4_angular_loop as angular
    from anygeometry.material_arrangement import ArrangementPath

    loop = tuple(ArrangementPath(curve) for curve in curves)
    pieces = angular.probe_boundaries(chart, [(tuple(range(len(curves))), loop)])
    walked = angular.ProbePieces(pieces)
    walked.__dict__["_axial_index"] = angular._AxialIndex([None]*len(walked))
    return [_outcome(lambda: angular.certified_left_probe(chart, curves[source], boundaries, source, tolerance,
                                                          lambda _: "accepted"))
            for boundaries in (pieces, walked)]


def test_an_unformable_connector_is_not_indexed_out():
    """Codex review of 138261e (HIGH, a): two ellipse spans with cancelling coefficients (amplitude 2**120, sweep
    2**-124) are ahead of the axis by 15/16 (above the radius/16 floor) but the connector between them cannot be
    formed. The axial index gave it a range and skipped it, so the probe was accepted; the clearance walk refuses.
    A piece is indexed out only with the boxes the walk would clear (owner decision 35)."""
    from anygeometry import r4_angular_loop as angular

    chart = _unit_chart()
    curves = _cancelling_top(2.**120, 2.**-124)
    indexed, walked = _probe_both(chart, curves, 5, .001)
    assert walked.startswith("refused") and indexed == walked
    envelope = angular._chart_envelope(chart)
    assert envelope is not None
    assert all(angular._span_profile(angular._Span.bind(chart, curve), envelope) is None for curve in curves[3:5])


def test_a_far_run_needs_its_inner_end_lifts():
    """Codex review of 138261e (HIGH, b): the same two spans were one far run; its inner end lifts were never formed
    and the classifier returned Interior where the span walk refuses. A run's spans need walk profiles."""
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.r4_angular_loop import AngularLoop

    classifier = AngularLoop.bind(_unit_chart(), tuple(ArrangementPath(curve)
                                                       for curve in _cancelling_top(2.**120, 2.**-124)))
    verdicts = [_outcome(lambda: classifier.classify((.3, .3), .001, far_runs=far)) for far in (False, True)]
    assert verdicts[0].startswith("refused") and verdicts[1] == verdicts[0]


def test_a_far_run_needs_the_walk_closure_check():
    """Owner decision 35, the "kept, reported" joint rule of 138261e (a joint with exact closure within the band
    joined a far run even where the walk's interval closure check refuses) is removed: a far-run joint must also
    pass the walk's check (``_joint_closes``). Pin only: no cycle was found where 138261e reached that rule (the
    ahead prefilter rejected every wide-enclosure joint tried); a 1e-30 band is below the lift enclosures."""
    from anygeometry.r4_angular_loop import AngularLoop

    domain, loop = _subdivided_top(2)

    own = AngularLoop.bind(domain._stored_angular_chart(), loop)
    verdicts = [_outcome(lambda: own.classify((.5, .1), 1e-30, far_runs=far)) for far in (False, True)]
    assert verdicts[1] == verdicts[0]


@pytest.mark.parametrize("amplitude", [1., 2.**40, 2.**80, 2.**120])
@pytest.mark.parametrize("sweep", [2.**-4, 2.**-30, 2.**-64, 2.**-124])
@pytest.mark.parametrize("gap", [0., 2.**-70])
def test_the_shortcuts_decide_as_the_full_walks_on_adversarial_cycles(amplitude, sweep, gap):
    """Owner decision 35: the axial index and the far runs skip only what the full walks certify. Differential on
    cycles with cancelling ellipse coefficients, tiny sweeps and open joints: the indexed probe equals the probe
    with every piece walked, and the far-run classifier equals the span walk, refusal for refusal."""
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.r4_angular_loop import AngularLoop

    chart = _unit_chart()
    curves = _cancelling_top(amplitude, sweep, gap)
    for source in (0, 1, 5):
        for tolerance in (1e-3, 1e-9):
            indexed, walked = _probe_both(chart, curves, source, tolerance)
            assert indexed == walked, (source, tolerance)
    classifier = AngularLoop.bind(chart, tuple(ArrangementPath(curve) for curve in curves))
    for query in ((.3, .3), (.5, .1), (.5, .5), (.9, .7), (0., .3)):
        for tolerance in (1e-3, 1e-9, 1e-30):
            verdicts = [_outcome(lambda: classifier.classify(query, tolerance, far_runs=far)) for far in (False, True)]
            assert verdicts[1] == verdicts[0], (query, tolerance)


@pytest.mark.parametrize("pieces", [2, 7])
def test_the_shortcuts_decide_as_the_full_walks_on_subdivided_cycles(pieces):
    """Owner decision 35, ordinary geometry: the subdivided top arc, every source edge, bands down to 1e-30."""
    from anygeometry.r4_angular_loop import AngularLoop

    domain, loop = _subdivided_top(pieces)
    chart = domain._stored_angular_chart()
    curves = tuple(path.curve for path in loop)
    for source in range(len(curves)):
        for tolerance in (1e-3, 1e-12):
            indexed, walked = _probe_both(chart, curves, source, tolerance)
            assert indexed == walked, (source, tolerance)
    own = AngularLoop.bind(chart, loop)
    for query in ((.5, .1), (.5, .5), (.2, .9), (1.2, .5)):
        for tolerance in (1e-3, 1e-12, 1e-30):
            verdicts = [_outcome(lambda: own.classify(query, tolerance, far_runs=far)) for far in (False, True)]
            assert verdicts[1] == verdicts[0], (query, tolerance)


def test_the_axial_index_polls_cancellation_per_piece():
    """Owner decision 35, cancellation: the axial index forms lifts of every piece once, so it polls per piece."""
    from anygeometry import r4_angular_loop as angular

    domain, loop = _subdivided_top(4)
    polls = [0]

    def count():
        polls[0] += 1
    pieces = angular.probe_boundaries(domain._stored_angular_chart(), [(tuple(range(len(loop))), loop)], check=count)
    before = polls[0]
    assert pieces.axial_index is not None
    assert polls[0]-before >= len(pieces)


def test_the_arrangement_probe_index_polls_cancellation_per_piece():
    """Codex review of db401d3: pieces bound by the arrangement (a ProbePieces without a check) were profiled by
    the axial index before the first poll. The probe hands its check to the index."""
    from anygeometry import r4_angular_loop as angular

    domain, loop = _subdivided_top(4)
    chart = domain._stored_angular_chart()
    pieces = angular.ProbePieces(angular.probe_boundaries(chart, [(tuple(range(len(loop))), loop)]))
    polls = [0]

    def cancelled():
        polls[0] += 1
        if polls[0] > 1:
            raise _Cancelled()
    with pytest.raises(_Cancelled):
        angular.certified_left_probe(chart, loop[0].curve, pieces, 0, 1e-3, lambda _: True, check=cancelled)
    assert "_axial_index" not in pieces.__dict__


def _centred_chart():
    from anygeometry.r4_default_ordering import StoredChart
    from anygeometry.surfaces import Cylinder

    return StoredChart.bind(7, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 3, -.5, 1))


def _loop_verdicts(chart, curves, queries, tolerances):
    """Far-run classifier against the span walk, refusal for refusal."""
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.r4_angular_loop import AngularLoop

    classifier = AngularLoop.bind(chart, tuple(ArrangementPath(curve) for curve in curves))
    for query in queries:
        for tolerance in tolerances:
            verdicts = [_outcome(lambda: classifier.classify(query, tolerance, far_runs=far)) for far in (False, True)]
            assert verdicts[1] == verdicts[0], (query, tolerance)


@pytest.mark.parametrize("start", [0., 2.**20, 2.**20+1., 2.**104, 2.**104+2.**60])
def test_the_shortcuts_decide_as_the_full_walks_across_the_start_angle_envelope(start):
    """Owner decision 38: the shortcuts are taken only for a chart start angle of at most 2**20 (envelope A2, A6:
    the projection of a lift, used by the boundary and closure checks, never fails there). Near 2**104 the start
    angle's sine and cosine are wide or not formed and a run start's projection may fail alone; outside the envelope
    every piece is walked. Differential on both sides of the bound, the cycle's top arc in 7 pieces."""
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.r4_angular_loop import AngularLoop, _chart_envelope, certified_left_probe
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    domain = _rectangle(start, 1., 2., 3.)
    bottom, up, top, down = domain.boundaries[0]
    curves = (bottom.curve, up.curve, *(top.curve.subcurve(k/7, (k+1)/7) for k in range(7)), down.curve)
    chart = domain._stored_angular_chart()
    assert (_chart_envelope(chart) is not None) == (abs(start) <= 2.**20)
    if abs(start) > 64.:
        # Decision 50, B5: outside the supported input range the loop and the probe refuse at entry.
        with pytest.raises(TrimMembershipRefusal, match="input_range: B5"):
            AngularLoop.bind(chart, tuple(ArrangementPath(curve) for curve in curves))
        with pytest.raises(TrimMembershipRefusal, match="input_range: B5"):
            certified_left_probe(chart, curves[0], [], 0, 1e-3, lambda _: "accepted")
        return
    _loop_verdicts(chart, curves, ((.5, .1), (.5, .5), (.2, .9), (1.2, .5), (.5, 1.)), (1e-3, 1e-12, 1e-30))
    for source in (0, 1, 3):
        indexed, walked = _probe_both(chart, curves, source, 1e-3)
        assert indexed == walked, source


@pytest.mark.parametrize("amplitude", [2., 2.**20, 2.**52, 2.**60])
@pytest.mark.parametrize("sweep", [2.**-10, 2.**-40])
def test_the_shortcuts_decide_as_the_full_walks_across_the_magnitude_envelope(amplitude, sweep):
    """Owner decision 38: an ellipse span is shortcut only while its along-centre bound exceeds the width of the
    walk's boxes (envelope A4), which grows with its coefficients (cancelling amplitudes) and parameter range. The
    small amplitudes are inside, the large ones outside; differential either way."""
    from anygeometry import r4_angular_loop as angular

    chart = _unit_chart()
    curves = _cancelling_top(amplitude, sweep)
    envelope = angular._chart_envelope(chart)
    profiled = {angular._span_profile(angular._Span.bind(chart, curve), envelope) is not None for curve in curves[3:5]}
    if amplitude == 2.:
        assert profiled == {True}
    if amplitude >= 2.**52:
        assert profiled == {False}
    _loop_verdicts(chart, curves, ((.3, .3), (.5, .1), (.5, .5), (.9, .7)), (1e-3, 1e-9, 1e-30))
    for source in (0, 1, 5):
        indexed, walked = _probe_both(chart, curves, source, 1e-3)
        assert indexed == walked, source


def test_a_bezier_cap_is_shortcut_only_where_its_walk_tree_is_formed():
    """Owner decision 38, polynomial spans (envelope A4): the walk's own chart-local boxes are formed for the index
    tree, a node counted only where its lift is proved formed. A quadratic cap whose interval box over [0, 1] is not
    ahead of the axis is still profiled (deeper nodes are) but is not a far-run span; differential either way."""
    from anygeometry import r4_angular_loop as angular
    from anygeometry.arrangement_geometry import BezierPath, LinePath

    chart = _centred_chart()
    near, far = (math.cos(-.4), math.sin(-.4)), (math.cos(.4), math.sin(.4))
    curves = (LinePath((near[0], near[1], .25), (near[0], near[1], 2.)),
              BezierPath(((near[0], near[1], 2.), (3., 0., 2.2), (far[0], far[1], 2.))),
              LinePath((far[0], far[1], 2.), (far[0], far[1], .25)), LinePath((far[0], far[1], .25), (near[0], near[1], .25)))
    envelope = angular._chart_envelope(chart)
    profile = angular._span_profile(angular._Span.bind(chart, curves[1]), envelope)
    assert profile is not None and not profile.single
    _loop_verdicts(chart, curves, ((.5, .1), (.5, .5), (.2, .4)), (1e-3, 1e-12))
    for source in range(4):
        indexed, walked = _probe_both(chart, curves, source, 1e-3)
        assert indexed == walked, source


def test_a_far_run_counts_the_walk_visits():
    """Owner decision 38 (envelope A8): a far span costs the walk one visit and the walk refuses past 4096 visits.
    A cycle whose top is 4100 chords: the shortcut skipped the visits and decided; it now counts them and refuses
    as the walk does. 1500 chords stay decided."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    def chords(pieces):
        points = [(math.cos(-.4+.8*k/pieces), math.sin(-.4+.8*k/pieces), 2.) for k in range(pieces+1)]
        top = [LinePath(a, b) for a, b in zip(points, points[1:])]
        return (LinePath((points[0][0], points[0][1], .25), points[0]), *top,
                LinePath(points[-1], (points[-1][0], points[-1][1], .25)),
                LinePath((points[-1][0], points[-1][1], .25), (points[0][0], points[0][1], .25)))
    chart = _centred_chart()
    tops = []
    for pieces in (1500, 4100):
        classifier = AngularLoop.bind(chart, tuple(ArrangementPath(curve) for curve in chords(pieces)))
        tops.append(classifier)
    assert tops[0].classify((.5, .1), 1e-3, far_runs=True) in ("Interior", "Exterior")
    with pytest.raises(TrimMembershipRefusal):
        tops[1].classify((.5, .1), 1e-3, far_runs=True)


def test_the_envelope_width_bounds_hold():
    """Owner decision 38, envelope A2 and A3 (platform check of the stated bounds, with a wide margin): level-1
    sine and cosine enclosures at exact arguments up to 2**22 (also next to odd multiples of pi/4, where the
    quadrant is ambiguous) are formed with width at most 2**-70 (bound used: 2**-60); arctangent widths are at most
    twice the input width plus 2**-100 (bound used: 8 times plus 2**-96)."""
    import random
    from fractions import Fraction

    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.r4_oblique_cone_section import section_sincos

    generator = random.Random(38)
    for _ in range(300):
        engine = Canonical(1)
        angle = generator.choice([generator.uniform(-4, 4), generator.uniform(-2.**22, 2.**22),
                                  (2*generator.randint(-2**20, 2**20)+1)*math.pi/4])
        sine, cosine = section_sincos(engine, Fraction(angle))
        assert max(sine.hi-sine.lo, cosine.hi-cosine.lo) <= Fraction(1, 2**70)
        assert sine.lo <= math.sin(angle)+1e-9 and math.sin(angle)-1e-9 <= sine.hi
        low = Fraction(generator.uniform(-60, 60))
        width = generator.choice([Fraction(0), Fraction(1, 2**100), Fraction(1, 2**70), Fraction(1, 2**30)])
        result = engine.atan(Box(low, low+width))
        assert result.hi-result.lo <= 2*width+Fraction(1, 2**100)


def test_a_fixed_box_past_the_cone_apex_is_not_indexed_out():
    """Owner decision 47: the axial index skipped a fixed box by its v range without the walk's radius check. On a
    cone, a box past the apex (negative radius) is never cleared by the walk, so the walk refuses the probe; the
    index accepted it. Fixed boxes have no index range."""
    from fractions import Fraction

    from anygeometry import r4_angular_loop as angular
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.exact_predicates import Box
    from anygeometry.r4_default_ordering import StoredChart
    from anygeometry.surfaces import Cone

    chart = StoredChart.bind(7, Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 0, 1, 0, 1))
    box = (Box(Fraction(0), Fraction(1)), Box(Fraction(11, 10), Fraction(6, 5)))
    curve = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0, 1)

    def probe(boundaries):
        return _outcome(lambda: angular.certified_left_probe(chart, curve, boundaries, 0, 1e-3,
                                                             lambda _: "accepted"))
    assert probe([]) == "accepted"
    assert probe([(None, box)]).startswith("refused")



def _chord_top(pieces):
    """A cycle on ``_centred_chart`` whose top (z = 2) is ``pieces`` chords of the unit circle: off-support spans
    (radial error) between published float points."""
    from anygeometry.arrangement_geometry import LinePath

    points = [(math.cos(-.4+.8*k/pieces), math.sin(-.4+.8*k/pieces), 2.) for k in range(pieces+1)]
    return (LinePath((points[0][0], points[0][1], .25), points[0]), *(LinePath(a, b) for a, b in zip(points, points[1:])),
            LinePath(points[-1], (points[-1][0], points[-1][1], .25)),
            LinePath((points[-1][0], points[-1][1], .25), (points[0][0], points[0][1], .25)))


@pytest.mark.parametrize("station_error", [0., 2e-4, 5e-4])
def test_far_runs_decide_as_the_walk_under_radial_and_station_error(monkeypatch, station_error):
    """Merge of the fold branch (owner decisions 26, 35, 38): the walk clears with the band widened by the station
    error (``_STATION_ERROR``), the ray extra and the radial errors of the connector ends, and decides Boundary
    within the band narrowed by them. A far run built on the plain tolerance joined spans 1.2 tolerances below the
    top that the walk cannot clear at a station error of 2 or 5 tenths of a tolerance (it refuses), and decided.
    The far runs now read the walk's own first visits and the widened band: refusal for refusal, verdict for
    verdict, and the runs still engage."""
    from fractions import Fraction

    from anygeometry import r4_angular_loop as angular
    from anygeometry.material_arrangement import ArrangementPath

    chart = _centred_chart()
    classifier = angular.AngularLoop.bind(chart, tuple(ArrangementPath(curve) for curve in _chord_top(40)))
    runs = [0]
    original = angular.AngularLoop._far_runs

    def far_runs(self, *args, **kwargs):
        groups = original(self, *args, **kwargs)
        runs[0] += sum(len(group) > 1 for group in groups)
        return groups
    monkeypatch.setattr(angular.AngularLoop, "_far_runs", far_runs)
    tolerance = 1e-3
    top = 2/3
    decided = refused = 0
    token = angular._STATION_ERROR.set(Fraction(station_error))
    try:
        for u in (.02, .3, .5, .51, .9):
            for gap in (0., .4, .9, 1.2, 1.4, 1.6, 2.5, 40.):
                for sign in (-1, 1):
                    query = (u, top+sign*gap*tolerance/3)
                    verdicts = [_outcome(lambda: classifier.classify(query, tolerance, far_runs=far))
                                for far in (False, True)]
                    assert verdicts[1] == verdicts[0], (query, station_error)
                    refused += verdicts[0].startswith("refused")
                    decided += not verdicts[0].startswith("refused")
    finally:
        angular._STATION_ERROR.reset(token)
    assert runs[0] > 0 and decided > 30
    if station_error:
        assert refused > 0


def test_a_far_run_forms_no_inner_end_lift(monkeypatch):
    """Owner decision 59: the far runs are a lift-free shortcut. Away from the query, the 1500 pieces of the cycle's
    top arc join one run whose inner ends are neither lifted nor enclosed (the merged fold formed all 3000 end lifts
    and 1500 first visits, 10 s); its inner closures are proved by the error-aware bound (envelope A8, A9). The
    verdict is the span walk's."""
    from anygeometry import r4_angular_loop
    from anygeometry.r4_angular_loop import AngularLoop

    domain, loop = _subdivided_top(1500)
    chart = domain._stored_angular_chart()
    lifts = [0]
    original = r4_angular_loop._lift

    def counted(*args):
        lifts[0] += 1
        return original(*args)
    monkeypatch.setattr(r4_angular_loop, "_lift", counted)
    own = AngularLoop.bind(chart, loop)
    verdict = own.classify((.5, .1), 1e-3, far_runs=True)
    assert lifts[0] <= 64, lifts[0]
    whole, whole_loop = _subdivided_top(2)
    assert verdict == AngularLoop.bind(whole._stored_angular_chart(), whole_loop).classify((.5, .1), 1e-3) == "Interior"


@pytest.mark.parametrize("pieces, query, verdict, warm", [(2, (.5, .1), "Interior", False),
                                                         (40, (.5, .1), "Interior", False),
                                                         (40, (1., 1.), "Boundary", False),
                                                         (40, (0., 0.), "Boundary", True)])
def test_far_run_discovery_polls_no_more_than_the_walk(pieces, query, verdict, warm):
    """Codex r1 and r2 on the lift-free far runs (MEDIUM): the discovery polled per span (then per 16 records),
    so a cold two-piece loop needed 27 polls where the span walk needs 22 (40 pieces at (1, 1): 91 against 89;
    warm at (0, 0): 3 against 2). The discovery is not polled: never more polls than the walk."""
    from anygeometry.r4_angular_loop import AngularLoop

    counts = []
    for far_runs in (False, True):
        domain, loop = _subdivided_top(pieces)
        own = AngularLoop._bind(domain._stored_angular_chart(), loop)
        if warm:
            own.classify(query, 1e-3)
        polls = [0]

        def check():
            polls[0] += 1
        assert own.classify(query, 1e-3, check=check, far_runs=far_runs) == verdict
        counts.append(polls[0])
    assert counts[1] <= counts[0], counts
