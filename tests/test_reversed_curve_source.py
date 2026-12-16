"""A reversed curve names its authored curve (design section 13, owner question 10, option B).

``subcurve(1., 0.)`` of an EllipticArc or CylinderIntersectionCurve is a re-rounded copy: its start angle is
``fl(start + sweep)`` and its far end ``fl(fl(start + sweep) - sweep)``, which can differ from the authored start. The
copy keeps evaluating exactly as on main; its field ``reversal_of`` names the curve it reads backwards. The three reader
families of Codex gap1 round 5 (F1 main's float parity and cylinder admission, F2 clipping and junctions, F3 the area
quadrature) decide on the authored curve; each is a regression here, in both orientations.
"""
import math
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import Cylinder, GeometryModel, OrientedEdge
from anygeometry.arrangement_geometry import LinePath, curve_junctions, point_parameters
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc

from test_partial_loop_certification import _query_trim_face, _tilted_slot

S, W, T = 2.**-53, 1., 2.**-30


def _arc():
    return EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), S, W)


def _face(reverse):
    """The Codex r5 face: rim arc with start 2**-53 and sweep 1 (its reversed copy starts at fl(s + w) = 1)."""
    main = Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 3., -.125, 2.)
    bottom = _arc()
    top = EllipticArc((0, 0, 1), (1, 0, 0), (0, 1, 0), 1., -(1-S))
    m = GeometryModel()
    p, q, v, x = m.add_points([tuple(c.evaluate(t)) for c in (bottom, top) for t in (0, 1)])
    edges = (m.add_curve(p, q, bottom), m.add_line(q, v), m.add_curve(v, x, top), m.add_line(x, p))
    loop = tuple(OrientedEdge(i, not reverse) for i in (edges[::-1] if reverse else edges))
    return m, m.add_face_from_loop(loop, surface=main), bottom


def _domain(reverse):
    from anygeometry.material_arrangement import MaterialDomain

    m, face, bottom = _face(reverse)
    domain = MaterialDomain.from_model(m, face)
    rim = next(p for p in domain.boundaries[0]
               if type(p.curve) is EllipticArc and abs(p.curve.evaluate(.5)[2]) < .5)
    return domain, rim, bottom


def _outcome(call):
    try:
        return call()
    except Exception as error:                     # the typed refusal is the outcome compared
        return type(error).__name__, getattr(error, "predicate", None)


def _unlinked(curve):
    return replace(curve, reversal_of=None)


def authored_reading(curve):
    from anygeometry.exact_curves import authored_reading as read

    return read(curve)


def test_reversed_arc_names_the_authored_arc_and_evaluates_as_main():
    arc = _arc()
    copy = arc.subcurve(1., 0.)
    assert copy.reversal_of is arc and authored_reading(copy) == (arc, True)
    # Main's stored angles and evaluation, bit for bit.
    assert (copy.start_angle, copy.sweep_angle) == (1., -1.)
    ts = np.linspace(0., 1., 101)
    assert np.array_equal(copy.evaluate(ts), _unlinked(copy).evaluate(ts))
    assert np.array_equal(copy.derivative(ts), _unlinked(copy).derivative(ts))
    assert copy != _unlinked(copy)                                # provenance takes part in equality
    double = copy.subcurve(1., 0.)
    assert authored_reading(double) == (arc, False)               # the double reversal reads the arc forwards
    assert (double.start_angle, double.sweep_angle) == (0., 1.)    # main's re-re-rounded copy


def test_reversed_arc_pieces_name_the_authored_pieces():
    arc = _arc()
    piece = arc.subcurve(1., 0.).subcurve(.5, 1.)                 # the authored [0, 1/2], backwards
    assert authored_reading(piece) == (arc.subcurve(0., .5), True)
    forward = arc.subcurve(1., 0.).subcurve(1., .5)               # the authored [0, 1/2], forwards
    assert authored_reading(forward) == (arc.subcurve(0., .5), False)
    backward = arc.subcurve(.75, .25)                             # a backward piece of a forward arc
    assert authored_reading(backward) == (arc.subcurve(.25, .75), True)


def test_reversed_cylinder_intersection_names_the_authored_branch():
    _main, bottom, top, _rim, _middle = _tilted_slot()
    for curve in (bottom, top):
        copy = curve.subcurve(1., 0.)
        assert copy.reversal_of is curve
        ts = np.linspace(0., 1., 2001)
        assert np.array_equal(copy.evaluate(ts), _unlinked(copy).evaluate(ts))      # main's evaluation
        lo, hi = copy.bounds()
        assert np.array_equal(lo, _unlinked(copy).bounds()[0]) and np.array_equal(hi, _unlinked(copy).bounds()[1])
        assert authored_reading(copy.subcurve(1., 0.)) == (curve, False)


def test_contradictory_reversal_metadata_is_refused():
    """Codex revcurve r1 M1: a curve must traverse its ``reversal_of`` backwards."""
    arc = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 2., 2.)
    with pytest.raises(GeometryError):
        replace(arc, reversal_of=arc)
    with pytest.raises(GeometryError):
        replace(arc.subcurve(1., 0.), start_angle=3.)
    with pytest.raises(GeometryError):
        replace(arc.subcurve(1., 0.), reversal_of=EllipticArc((0, 0, 0), (2, 0, 0), (0, 1, 0), 2., 2.))


def test_a_piece_whose_reflection_rounds_onto_an_end_has_no_provenance():
    """Codex revcurve r1 H3: ``fl(1 - 2**-55)`` is 1, so the source piece would keep a sine end the stored piece does
    not have; the piece stays main's copy, read on its stored geometry."""
    bottom = _tilted_slot()[1]
    piece = bottom.subcurve(1., 0.).subcurve(2**-55, 1.)
    assert piece.reversal_of is None and piece.parameterization == "right_square"


def test_reversed_arc_document_is_unchanged():
    """Limit (owner question 11): the schema has no reversal record, so a reversed arc is written with its stored
    angles, the document main writes; it reads back as the unlinked copy."""
    from anygeometry.serialization import from_dict, to_dict

    arc = _arc()
    copy = arc.subcurve(1., 0.)
    models = []
    for curve in (copy, _unlinked(copy)):
        m = GeometryModel()
        p, q = m.add_points([tuple(arc.evaluate(1.)), tuple(arc.evaluate(0.))])
        models.append((m, m.add_curve(p, q, curve)))
    documents = [to_dict(m)["edges"] for m, _edge in models]
    assert documents[0] == documents[1]
    back = from_dict(to_dict(models[0][0])).edges[models[0][1]].curve
    assert back.reversal_of is None and (back.start_angle, back.sweep_angle) == (1., -1.)


@pytest.mark.parametrize("reverse", [False, True])
def test_main_float_parity_reads_the_authored_arc(reverse):
    """F1 (Codex r5 High): main's ray parity, forced, answered Boundary for the reversed copy outside the authored
    sector (its end is 2**-53 from the authored start)."""
    from anygeometry.material_arrangement import _run_in_frame

    domain, _rim, _bottom = _domain(reverse)
    probe = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), -T+S/2, 1e-3)
    uv = domain.uv(probe, 0.)
    loop = domain.boundaries[0]
    assert _run_in_frame(domain, "main", lambda: domain.contains_loop(loop, uv, T)) is False


@pytest.mark.parametrize("reverse", [False, True])
def test_cylinder_admission_reads_the_authored_arc(reverse):
    """F1: the seam-free admission reads a reversed arc's stations on the authored arc (exact parameters 1, 1/2, 0)
    and its direction reversed: the same verdict in both orientations."""
    from anygeometry.material_arrangement import _cylinder_loop_admitted
    from anygeometry.r4_angular_loop import station_uv
    from anygeometry.r4_default_ordering import StoredChart

    domain, rim, bottom = _domain(reverse)
    calls = []
    import anygeometry.r4_angular_loop as loops
    original = loops.station_uv

    def spy(chart, curve, parameter):
        calls.append((curve, parameter))
        return original(chart, curve, parameter)
    loops.station_uv = spy
    try:
        verdicts = _outcome(lambda: _cylinder_loop_admitted(domain.support, domain.boundaries[0], 1.))
    finally:
        loops.station_uv = original
    assert not any(curve is rim.curve for curve, _t in calls) or not reverse
    assert any(curve is bottom for curve, _t in calls)
    assert verdicts == _outcome(lambda: _cylinder_loop_admitted(_domain(not reverse)[0].support,
                                                                 _domain(not reverse)[0].boundaries[0], 1.))


@pytest.mark.parametrize("offset", [-T+S/2, -T+2*S])
def test_junctions_on_a_reversed_arc_read_the_authored_arc(offset):
    """F2 (Codex r5 Medium): a trace has a junction with the reversed copy exactly when it has one with the authored
    arc, at the arc's parameter read backwards (main's own parameter where both agree)."""
    trace = LinePath((math.cos(offset), math.sin(offset), -.5), (math.cos(offset), math.sin(offset), .5))
    _domain_, rim, bottom = _domain(True)
    authored = curve_junctions(trace, bottom, tolerance=T)
    for found, swap in ((curve_junctions(trace, rim.curve, tolerance=T), False),
                        (curve_junctions(rim.curve, trace, tolerance=T), True)):
        assert len(found) == len(authored)
        for pair, (a, b) in zip(found, authored):
            mine, theirs = (pair[::-1] if swap else pair)
            assert np.linalg.norm(trace.evaluate(float(mine)) - trace.evaluate(float(a))) <= T
            assert np.linalg.norm(rim.curve.evaluate(float(theirs)) - bottom.evaluate(float(b))) <= T


@pytest.mark.parametrize("offset", [-T+S/2, -T+2*S])
def test_clipping_a_trace_agrees_in_both_orientations(offset):
    """F2: original-boundary clipping on main's route gives one outcome whichever way the loop runs."""
    from anygeometry.material_arrangement import _clip_intervals, _run_in_frame

    trace = LinePath((math.cos(offset), math.sin(offset), -.5), (math.cos(offset), math.sin(offset), .5))
    outcomes = []
    for reverse in (False, True):
        domain, _rim, _bottom = _domain(reverse)
        outcomes.append(_outcome(lambda: _run_in_frame(
            domain, "main", lambda: _clip_intervals(domain, trace, T, lambda: False))))
    assert outcomes[0] == outcomes[1]


def test_point_on_a_reversed_arc_is_decided_on_the_authored_arc():
    """F2 (incidence, seam admission): a point outside the authored arc's tolerance band but inside the copy's is
    not on the reversed copy."""
    _domain_, rim, bottom = _domain(True)
    point = (math.cos(-T+S/2), math.sin(-T+S/2), 0.)
    assert point_parameters(bottom, point, tolerance=T) == ()
    assert point_parameters(rim.curve, point, tolerance=T) == ()


def test_reflected_contact_that_misses_refuses():
    """Codex revcurve r1 H4: the authored contact at 2**-55 reflects to the copy's end 1.0, which evaluates 7.45e-9
    from the contact; the predicate refuses instead of returning a junction 75 tolerances away."""
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 5.)
    second = Cylinder((0, 1, 0), (1, 0, 0), (0, 1, 0), 1., 5.)
    c = CylinderIntersectionCurve(first, second, 0., 1., 1)
    r = c.subcurve(1., 0.)
    q = c.evaluate(2**-55)
    line = LinePath(tuple(q), tuple(q + [1., 0., 0.]))
    for call in (lambda: curve_junctions(r, line, tolerance=1e-10),
                 lambda: point_parameters(r, q, tolerance=1e-10)):
        try:
            found = call()
        except GeometryError:
            continue
        for item in found:                         # any answer must identify the contact
            t = item[0] if isinstance(item, tuple) else item
            assert np.linalg.norm(r.evaluate(float(t)) - q) <= 1e-10


def test_area_of_a_reversed_branch_loop_is_the_negated_area():
    """F3 (Codex r5 Medium): the area quadrature reads the authored branches; the tilted slot read backwards has
    exactly the negated area (the copies were 6.9e-18 apart)."""
    from anygeometry.material_arrangement import MaterialDomain

    main, bottom, top, _rim, _middle = _tilted_slot()
    areas = []
    for reverse in (False, True):
        query = _query_trim_face(main, bottom, top, reverse)
        domain = MaterialDomain.from_model(query.model, query.face_id)
        areas.append(domain.area_loop(domain.boundaries[0], 1e-12))
    assert areas[1] == -areas[0]


def test_stage_value_codec_carries_the_reversal_source():
    """The planning stage codecs carry ``reversal_of``: a worker decides on the authored curve, as serial does."""
    from anygeometry._planning_values import decode_value, encode_value

    _main, bottom, _top, _rim, _middle = _tilted_slot()
    for curve in (_arc(), bottom):
        copy = curve.subcurve(1., 0.)
        for codec in (None, "v2"):
            back = decode_value(encode_value(copy, codec=codec), codec=codec)
            assert back == copy and back.reversal_of == curve
            assert np.array_equal(back.evaluate(1.), copy.evaluate(1.))
