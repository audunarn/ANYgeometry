"""A reversed curve holds its authored curve (design section 13, owner question 10).

``subcurve(1., 0.)`` of an EllipticArc or CylinderIntersectionCurve used to be a re-rounded copy: its start angle is
``fl(start + sweep)`` and its far end ``fl(fl(start + sweep) - sweep)``, which can differ from the authored start. A
reversed curve now carries the forward curve it reads backwards (``reversal_of``), so every reader sees the authored
geometry. Findings F1-F3 of Codex gap1 round 5 are regressions here, in both orientations.
"""
import math

import numpy as np
import pytest

from anygeometry import Cylinder, GeometryModel, OrientedEdge
from anygeometry.arrangement_geometry import LinePath, curve_junctions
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


def test_reversed_arc_holds_the_authored_arc():
    arc = _arc()
    copy = arc.subcurve(1., 0.)
    assert copy.reversal_of is arc
    assert np.array_equal(copy.evaluate(1.), arc.evaluate(0.))
    assert np.array_equal(copy.evaluate(0.), arc.evaluate(1.))
    assert np.array_equal(copy.derivative(.25), -arc.derivative(.75))
    assert copy.subcurve(1., 0.) is arc                       # the double reversal is the authored arc
    # The stored angles keep the earlier copy's values, so a reader of the angles sees what it saw before.
    assert (copy.start_angle, copy.sweep_angle) == (1., -1.)
    assert copy != EllipticArc(arc.center, arc.u_vector, arc.v_vector, 1., -1.)


def test_reversed_arc_piece_reads_the_authored_piece():
    arc = _arc()
    piece = arc.subcurve(1., 0.).subcurve(.5, 1.)               # the authored [0, 1/2], backwards
    assert piece.reversal_of == arc.subcurve(0., .5)
    assert np.array_equal(piece.evaluate(1.), arc.evaluate(0.))
    forward = arc.subcurve(1., 0.).subcurve(1., .5)              # the authored [0, 1/2], forwards
    assert forward.reversal_of is None and forward == arc.subcurve(0., .5)


def test_reversed_cylinder_intersection_holds_the_authored_branch():
    _main, bottom, top, _rim, _middle = _tilted_slot()
    for curve in (bottom, top):
        copy = curve.subcurve(1., 0.)
        assert copy.reversal_of is curve
        ts = np.linspace(0., 1., 2001)
        assert np.array_equal(copy.evaluate(ts), curve.evaluate(1.-ts))   # the copy re-anchored (2e-13 apart)
        assert copy.subcurve(1., 0.) is curve
        lo, hi = copy.bounds()
        assert np.array_equal(lo, curve.bounds()[0]) and np.array_equal(hi, curve.bounds()[1])


def test_reversed_arc_document_is_unchanged():
    """Limit (owner question 11): the schema has no reversal record, so a reversed arc is written with its stored
    angles, the document main writes; it reads back as the unlinked copy."""
    from anygeometry.serialization import from_dict, to_dict

    arc = _arc()
    copy = arc.subcurve(1., 0.)
    models = []
    for curve in (copy, EllipticArc(arc.center, arc.u_vector, arc.v_vector, copy.start_angle, copy.sweep_angle)):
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


@pytest.mark.parametrize("offset", [-T+S/2, -T+2*S])
def test_junctions_on_a_reversed_arc_read_the_authored_arc(offset):
    """F2 (Codex r5 Medium): the junctions of a trace with the reversed copy are those of the authored arc, with
    the arc's parameter read backwards."""
    trace = LinePath((math.cos(offset), math.sin(offset), -.5), (math.cos(offset), math.sin(offset), .5))
    _domain_, rim, bottom = _domain(True)
    authored = [(float(a), 1.-float(b)) for a, b in curve_junctions(trace, bottom, tolerance=T)]
    assert [(float(a), float(b)) for a, b in curve_junctions(trace, rim.curve, tolerance=T)] == authored
    assert [(float(b), float(a)) for a, b in curve_junctions(rim.curve, trace, tolerance=T)] == authored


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
    """The planning stage codec (v2) carries ``reversal_of``: a worker evaluates the authored curve, as serial does."""
    from anygeometry._planning_values import decode_value, encode_value

    _main, bottom, _top, _rim, _middle = _tilted_slot()
    for curve in (_arc(), bottom):
        copy = curve.subcurve(1., 0.)
        for codec in (None, "v2"):
            back = decode_value(encode_value(copy, codec=codec), codec=codec)
            assert back == copy and back.reversal_of == curve
            assert np.array_equal(back.evaluate(1.), curve.evaluate(0.))
