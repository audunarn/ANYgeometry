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


# --- Codex review of option B, round 1 (gpt-6.3-astra, on 67d0369) ----------------------------------------------


def _answers_or_refuses(call, holds):
    """A reflected contact is returned only when it satisfies the predicate on the returned parameters; otherwise
    the predicate refuses (GeometryError)."""
    try:
        found = call()
    except GeometryError:
        return
    assert all(holds(item) for item in found)


def _wide_arc():
    return EllipticArc((0, 0, 0), (1e7, 0, 0), (0, 1e7, 1), 0., 3.)


def test_reflected_plane_root_is_checked_in_world_distance():
    """B r1 H1: the reflected root of a backward view missed the authored contact by 1.16e-9 in the plane while its
    normal component passed a 1e-10 band."""
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading

    arc = _wide_arc()
    view = reading(arc.subcurve(1., 0.))
    level = math.sin(.125)
    contact = arc.evaluate(1/24)
    _answers_or_refuses(lambda: plane_roots(view, (0, 0, 1), level, tolerance=1e-10),
                        lambda t: np.linalg.norm(view.evaluate(float(t)) - contact) <= 1e-10)


@pytest.mark.parametrize("reverse", [False, True])
def test_forced_parity_keeps_the_boundary_of_a_wide_reversed_arc(reverse):
    """B r1 H1 through the membership route: the reversed orientation answered Outside where main and the forward
    orientation answer Boundary; it must answer Boundary or refuse."""
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _run_in_frame

    main = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1e7, 2., 0., 3.)
    bottom = _wide_arc()
    top = EllipticArc((0, 0, 1.5), (1e7, 0, 0), (0, 1e7, 0), 3., -3.)
    ends = [tuple(c.evaluate(t)) for c in (bottom, top) for t in (0., 1.)]
    curves = (bottom, LinePath(ends[1], ends[2]), top, LinePath(ends[3], ends[0]))
    if reverse:                                     # from_model's reversal: exact lines, arcs read backwards
        curves = tuple(LinePath(c.end, c.start) if type(c) is LinePath else c.subcurve(1., 0.) for c in curves[::-1])
    domain = MaterialDomain(0, main, (tuple(ArrangementPath(c) for c in curves),))
    uv = np.asarray((1/24, math.sin(.125)/2))
    answer = _outcome(lambda: _run_in_frame(domain, "main", lambda: domain.contains_loop(
        domain.boundaries[0], uv, 1e-10, boundary=True)))
    inside = _outcome(lambda: _run_in_frame(domain, "main", lambda: domain.contains_loop(
        domain.boundaries[0], uv, 1e-10, boundary=False)))
    assert answer is True or (isinstance(answer, tuple) and answer[0] in ("GeometryError", "TrimMembershipRefusal"))
    assert inside is not True                     # never Interior: the query lies on the boundary


def _branch_pair():
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 5.)
    second = Cylinder((0, 1, 0), (1, 0, 0), (0, 1, 0), 1., 5.)
    return first, second


def test_reflected_contacts_satisfy_the_tolerance_on_the_returned_parameters():
    """B r1 H2: the authored contact (9e-9 away) reflected onto the copy's end returned a junction whose points are
    1.6e-8 apart at tolerance 1e-8."""
    first, second = _branch_pair()
    arc = CylinderIntersectionCurve(first, second, 2**-55, 1., 1)
    r = arc.subcurve(1., 0.)
    q = arc.evaluate(0.) + [0, 0, 9e-9]
    line = LinePath(tuple(q), tuple(q + [1, 0, 0]))
    _answers_or_refuses(lambda: point_parameters(r, q, tolerance=1e-8),
                        lambda t: np.linalg.norm(r.evaluate(float(t)) - q) <= 1e-8)
    _answers_or_refuses(lambda: curve_junctions(r, line, tolerance=1e-8),
                        lambda pair: np.linalg.norm(r.evaluate(float(pair[0])) - line.evaluate(float(pair[1]))) <= 1e-8)


def test_a_linear_piece_with_an_inexact_reflection_has_no_provenance():
    """B r1 M1: ``fl(1 - 2**-55)`` is 1 on a linear branch too; the piece is main's copy and keeps its own start."""
    first, second = _branch_pair()
    c = CylinderIntersectionCurve(first, second, 1., -1., 1)
    p = c.subcurve(1., 0.).subcurve(2**-55, 1.)
    assert p.reversal_of is None
    assert 0. in point_parameters(p, p.evaluate(0.), tolerance=1e-10)


@pytest.mark.parametrize("reverse", [False, True])
def test_a_reversed_model_curve_keeps_its_r3_source_identity(monkeypatch, reverse):
    """B r1 M2: a model edge whose curve is itself a double reversal; with R3 source stations the reversed path's
    parameter source (the model curve) reads the same authored arc."""
    import test_reversed_curve_source as fixture
    from anygeometry.r3_source_stations import experimental_source_station_identity

    original = fixture._arc
    monkeypatch.setattr(fixture, "_arc", lambda: original().subcurve(1., 0.).subcurve(1., 0.))
    with experimental_source_station_identity():
        domain, _rim, _bottom = fixture._domain(reverse)
        assert domain.contains_loop(domain.boundaries[0], np.array([.25, .5]), 1e-8) is True


def test_a_subclass_arc_reverses():
    """B r1 L1: the carrier of an EllipticArc subclass is the ellipse's."""
    class DerivedArc(EllipticArc):
        pass

    copy = DerivedArc((0, 0, 0), (1, 0, 0), (0, 1, 0)).subcurve(1., 0.)
    assert type(copy) is DerivedArc and copy.reversal_of is not None


def test_repeated_reversal_keeps_a_short_chain():
    """B r1 L2: 1100 reversals exhausted the recursion limit; the chain is normalized onto the authored arc."""
    from anygeometry.r4_published_span import stored_geometry

    arc = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.)
    curve = arc
    for _ in range(1100):
        curve = curve.subcurve(1., 0.)
    depth, link = 0, curve
    while link.reversal_of is not None:
        depth, link = depth + 1, link.reversal_of
    assert depth <= 2
    hash(curve), curve.transformed(np.eye(4)), curve.subcurve(.25, .5), stored_geometry(curve)


# --- Codex review of option B, round 2 (gpt-6.3-astra, on 28e0d7d) ----------------------------------------------


def test_main_answer_on_a_reversed_arc_is_kept_only_within_the_tolerance():
    """B r2 H1: main's incidence and junction on the copy lay 1.5e-10 from the query at tolerance 1e-10 (its end is
    2**-54 of the authored start away); the authored answer holds, so the reversed answer must hold or refuse."""
    arc = EllipticArc((0, 0, 0), (1e6, 0, 0), (0, 1e6, 0), -2**-54, 1.)
    r = arc.subcurve(1., 0.)
    q = np.array([1e6, -1.5e-10, 0.])
    line = LinePath(tuple(q), tuple(q + [0, 0, 1]))
    _answers_or_refuses(lambda: point_parameters(r, q, tolerance=1e-10),
                        lambda t: np.linalg.norm(r.evaluate(float(t)) - q) <= 1e-10)
    _answers_or_refuses(lambda: curve_junctions(r, line, tolerance=1e-10),
                        lambda pair: np.linalg.norm(r.evaluate(float(pair[0])) - line.evaluate(float(pair[1]))) <= 1e-10)


def test_two_reversed_curves_meet_at_their_authored_contact():
    """B r2 H2: both reversed copies moved together to a junction 5.55 tolerances from the authored contact."""
    a = EllipticArc((-1e7, 0, 0), (1e7, 0, 0), (0, 1e7, 0), 2**-54, 1.)
    b = EllipticArc((0, 0, -1e7), (0, 0, 1e7), (0, 1e7, 0), 2**-54, 1.)
    (t, u), = curve_junctions(a, b, tolerance=1e-10)
    contact = a.evaluate(t)
    c, d = a.subcurve(1., 0.), b.subcurve(1., 0.)
    _answers_or_refuses(lambda: curve_junctions(c, d, tolerance=1e-10),
                        lambda pair: max(np.linalg.norm(c.evaluate(float(pair[0])) - contact),
                                         np.linalg.norm(d.evaluate(float(pair[1])) - contact)) <= 1e-10)


def test_reflected_plane_root_lies_on_the_plane():
    """B r2 M1: a reflected root within the world band of the authored root had a plane residual of 1.16e-10 at
    tolerance 1e-10."""
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading

    arc = EllipticArc((0, 0, 0), (1e6, 0, 0), (0, 1e6, 0), 0., 1.)
    view = reading(arc.subcurve(1., 0.))
    level = 1e6*math.sin(.271)
    _answers_or_refuses(lambda: plane_roots(view, (0, 1, 0), level, tolerance=1e-10),
                        lambda t: abs(view.evaluate(float(t))[1] - level) <= 1e-10)


def test_reflected_plane_root_of_a_tiny_normal():
    """B r2 L1: the norm of a finite nonzero normal underflowed to zero (ZeroDivisionError)."""
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading

    arc = EllipticArc((0, 0, 0), (1e6, 0, 0), (0, 1e6, 0), 0., 1.)
    view = reading(arc.subcurve(1., 0.))
    assert plane_roots(view, (0, 1e-170, 0), 0., tolerance=1e-180) == (1.0,)

# --- Codex review of option B, round 3 (gpt-6.3-astra, on 1c6774f) ----------------------------------------------
# Every contract check is an exact rational comparison of the evaluated binary64 values (design section 13).


def _exact(values):
    from fractions import Fraction
    return [Fraction(float(v)) for v in np.asarray(values).reshape(-1)]


def _exact_near(p, q, tolerance):
    from fractions import Fraction
    return sum((a-b)**2 for a, b in zip(_exact(p), _exact(q))) <= Fraction(float(tolerance))**2


def _exact_residual(normal, point, offset):
    from fractions import Fraction
    return abs(sum(n*x for n, x in zip(_exact(normal), _exact(point))) - Fraction(float(offset)))


def test_reflected_plane_root_far_from_the_origin_lies_on_the_plane():
    """B r3 M1: translated by 1e7, the dot product rounded away a reflected residual of 1.16e-10 at tolerance 1e-10."""
    from fractions import Fraction
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading

    arc = EllipticArc((1e7, -200883, 0), (0, 0, 1), (0, 1e6, 0), 0., 1.)
    view = reading(arc.subcurve(1., 0.))
    _answers_or_refuses(lambda: plane_roots(view, (1, 1, 0), 1e7, tolerance=1e-10),
                        lambda t: _exact_residual((1, 1, 0), view.evaluate(float(t)), 1e7) <= Fraction(1e-10))


def test_reflected_plane_root_with_a_float32_offset_lies_on_the_plane():
    """B r3 M2: a float32 offset rounded the residual check to float32 precision."""
    from fractions import Fraction
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading

    arc = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1e6, 0), 0., 1.)
    view = reading(arc.subcurve(1., 0.))
    level = np.float32(200883)
    _answers_or_refuses(lambda: plane_roots(view, (0, 1, 0), level, tolerance=1e-10),
                        lambda t: _exact_residual((0, 1, 0), view.evaluate(float(t)), level) <= Fraction(1e-10))


def test_reflected_plane_root_stays_within_the_exact_world_band():
    """B r3 L1: two divisions rounded the world band up; the reflected root lay 3.5406337878074377e-10 scaled from
    the authored root at tolerance 3.540633787807437e-10."""
    from fractions import Fraction
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading

    arc = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1e6, 0), 0., 1.)
    view = reading(arc.subcurve(1., 0.))
    normal, tolerance = (0, 1, 6), 3.540633787807437e-10
    t, = plane_roots(arc, normal, 200883., tolerance=tolerance)
    contact = _exact(arc.evaluate(t))

    def holds(u):
        d = [a-b for a, b in zip(_exact(view.evaluate(float(u))), contact)]
        return sum(x*x for x in d)*sum(Fraction(n)**2 for n in normal) <= Fraction(tolerance)**2
    _answers_or_refuses(lambda: plane_roots(view, normal, 200883., tolerance=tolerance), holds)


def test_contacts_far_below_the_float_range_of_a_norm_are_decided_exactly():
    """B r3 L2: the distance 1e-170 underflowed to zero when squared, admitting it at tolerance 1e-180."""
    arc = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 1e-170, 1.)
    r = arc.subcurve(1., 0.)
    q = (1., 1e-170, 0.)
    line = LinePath(q, (1., 1e-170, 1.))
    _answers_or_refuses(lambda: point_parameters(r, q, tolerance=1e-180),
                        lambda t: _exact_near(r.evaluate(float(t)), q, 1e-180))
    _answers_or_refuses(lambda: curve_junctions(r, line, tolerance=1e-180),
                        lambda pair: _exact_near(r.evaluate(float(pair[0])), line.evaluate(float(pair[1])), 1e-180))


def test_a_float32_tolerance_is_compared_exactly():
    """B r3 L3: comparing with a float32 tolerance rounded a distance of 1.00000002e-10 down to it."""
    arc = EllipticArc((0, 0, 0), (1e6, 0, 0), (0, 1e6, 0), -2**-54, 1.)
    r = arc.subcurve(1., 0.)
    q = (1e6, -1.00000002e-10, 0.)
    tolerance = np.float32(1e-10)
    _answers_or_refuses(lambda: point_parameters(r, q, tolerance=tolerance),
                        lambda t: _exact_near(r.evaluate(float(t)), q, tolerance))

# --- Codex review of option B, round 4 (gpt-6.3-astra, on 9a1f7a3); owner decision 2026-12-16: contract A ----------
# The contract checks compare exactly on the same binary64-rounded inputs main computes with; a non-finite tolerance
# on a reversed curve refuses (GeometryError).


def _r4_curves():
    from anygeometry.exact_curves import reading
    r = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.)
    return r, reading(r)


def test_a_fraction_tolerance_with_numpy_parts_is_rounded_to_binary64():
    """B r4 M3: a Fraction tolerance with NumPy int64 parts overflowed in the exact check and admitted a contact."""
    from fractions import Fraction
    r, _view = _r4_curves()
    q = (1. + 2**-32, 0., 2**-60)
    tolerance = Fraction(1, np.int64(2**32))
    line = LinePath(q, (q[0], 0., 1.))
    _answers_or_refuses(lambda: point_parameters(r, q, tolerance=tolerance),
                        lambda t: _exact_near(r.evaluate(float(t)), q, tolerance))
    _answers_or_refuses(lambda: curve_junctions(r, line, tolerance=tolerance),
                        lambda pair: _exact_near(r.evaluate(float(pair[0])), line.evaluate(float(pair[1])), tolerance))


@pytest.mark.parametrize("tolerance", [np.nan, np.inf, -np.inf])
def test_a_non_finite_tolerance_on_a_reversed_curve_refuses(tolerance):
    """B r4 L: a non-finite tolerance raised ValueError or OverflowError, or plane_roots returned None."""
    from anygeometry.arrangement_geometry import plane_roots
    r, view = _r4_curves()
    with pytest.raises(GeometryError):
        point_parameters(r, (1, 0, 0), tolerance=tolerance)
    with pytest.raises(GeometryError):
        point_parameters(view, (1, 0, 0), tolerance=tolerance)
    with pytest.raises(GeometryError):
        curve_junctions(r, LinePath((1., 0., 0.), (1., 0., 1.)), tolerance=tolerance)
    with pytest.raises(GeometryError):
        plane_roots(view, (0, 1, 0), 0, tolerance=tolerance)


def test_a_malformed_point_on_a_reversed_curve_refuses():
    """B r4 L: a point that is not three coordinates raised a zip ValueError."""
    c = EllipticArc((-1, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.)
    with pytest.raises(GeometryError):
        point_parameters(c, [0])


def test_contract_inputs_are_the_binary64_values_main_computes_with():
    """B r4 M1, M2 under contract A: an int offset or a Fraction query is decided on its binary64 value, as main
    decides the authored curve; the reversed answer is the authored answer read backwards."""
    from fractions import Fraction
    from anygeometry.arrangement_geometry import plane_roots
    r, view = _r4_curves()
    N = 2**53
    authored = plane_roots(view.source, (N, 0, 0), float(N+1))
    assert plane_roots(view, (N, 0, 0), N+1) == tuple(1-t for t in reversed(authored))
    assert plane_roots(view, (np.int64(N), 0, 0), np.int64(N)) == tuple(1-t for t in reversed(authored))
    q = (Fraction(1) + Fraction(1, 2**55), 0, 0)
    assert point_parameters(r, q, tolerance=1e-18) == point_parameters(r, np.asarray(q, dtype=float), tolerance=1e-18)

# --- Codex re-check of contract A, round 5 (gpt-6.3-astra, on 15e7b82) ---------------------------------------------


def _r5_view():
    from anygeometry.exact_curves import reading
    a = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 5.)
    b = Cylinder((0, 1, 0), (1, 0, 0), (0, 1, 0), 1., 5.)
    return reading(CylinderIntersectionCurve(a, b, 0., 1., 1).subcurve(1., 0.))


def test_a_reflected_plane_search_runs_on_the_binary64_plane():
    """B r5 M: the authored search ran on the raw operands; an unsigned offset overflowed (no root) and a float16
    normal underflowed (false coincidence)."""
    from anygeometry.arrangement_geometry import plane_roots
    view = _r5_view()
    assert plane_roots(view, (0, 2, 0), np.uint64(1)) == plane_roots(view, (0, 2, 0), 1.0)
    normal = np.array([0, 2**-24, 0], dtype=np.float16)
    assert plane_roots(view, normal, 0.) == plane_roots(view, normal.astype(float), 0.)


@pytest.mark.parametrize("point", [(np.nan, 0, 0), (np.inf, 0, 0), [[1, 0, 0]], "abc"])
def test_a_non_finite_or_malformed_point_on_a_reversed_curve_refuses(point):
    """B r5 L: a non-finite query point raised ValueError."""
    from anygeometry.exact_curves import reading
    r, view = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.), None
    view = reading(r)
    for curve in (r, view):
        with pytest.raises(GeometryError):
            point_parameters(curve, point)


@pytest.mark.parametrize("normal, offset", [([[0, 1, 0]], 0.), ([[0], [1], [0]], 0.), ((np.nan, 1, 0), 0.),
                                            ((0, 1, 0), np.inf), ((0, 1, 0), "x")])
def test_a_malformed_plane_on_a_reversed_view_refuses(normal, offset):
    """B r5 L: a (1, 3) or (3, 1) normal passed the flattened length check and raised TypeError."""
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading
    view = reading(EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.))
    with pytest.raises(GeometryError):
        plane_roots(view, normal, offset)

# --- Codex re-check, round 6 (gpt-6.3-astra, on 8b6d035): one input gate for every reversed-curve input ----------


_NOT_REAL = [complex(1, np.nan), np.complex128(1), "abc", None, [1, 2], float("nan"), 10**400]


@pytest.mark.parametrize("bad", _NOT_REAL, ids=repr)
def test_every_reversed_curve_input_is_a_finite_real(bad):
    """B r6: a complex normal lost its imaginary part (NaN) and answered; a text tolerance raised ValueError. The
    tolerance, plane offset, plane normal and query point of a reversed curve are finite reals or refuse."""
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading
    r = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.)
    view = reading(r)
    line = LinePath((1., 0., 0.), (1., 0., 1.))
    calls = [lambda: plane_roots(view, (0, 1, 0), 0., tolerance=bad),
             lambda: plane_roots(view, (0, 1, 0), bad),
             lambda: plane_roots(view, (bad, 1, 0), 0.),
             lambda: point_parameters(r, (1, 0, 0), tolerance=bad),
             lambda: point_parameters(view, (1, 0, 0), tolerance=bad),
             lambda: point_parameters(r, (bad, 0, 0)),
             lambda: point_parameters(view, (bad, 0, 0)),
             lambda: curve_junctions(r, line, tolerance=bad)]
    for call in calls:
        with pytest.raises(GeometryError):
            call()


def test_real_inputs_of_every_kind_are_accepted_on_a_reversed_curve():
    """Contract A: bool, int, Fraction and NumPy reals are rounded once to binary64 and answered as floats."""
    from fractions import Fraction
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading
    r = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.)
    view = reading(r)
    expected = plane_roots(view, (0., 1., 0.), 0.5)
    assert plane_roots(view, (False, True, np.int8(0)), Fraction(1, 2)) == expected
    assert plane_roots(view, np.array([0, 1, 0], dtype=np.float32), np.float16(.5)) == expected
    assert point_parameters(r, (Fraction(1), 0, np.int64(0))) == point_parameters(r, (1., 0., 0.))

# --- Codex re-check, round 7 (on 71be8e7); owner decision 141: a strict allowlist for reversed-curve inputs -------


def _r7_calls(bad):
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading
    r = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.)
    view = reading(r)
    line = LinePath((1., 0., 0.), (1., 0., 1.))
    return [lambda: plane_roots(view, (0, 1, 0), 0., tolerance=bad),
            lambda: plane_roots(view, (0, 1, 0), bad),
            lambda: point_parameters(r, (1, 0, 0), tolerance=bad),
            lambda: point_parameters(view, (1, 0, 0), tolerance=bad),
            lambda: curve_junctions(r, line, tolerance=bad)]


@pytest.mark.parametrize("bad", [np.ma.array(1., mask=True), np.ma.array(1e-10), np.timedelta64(1, 'D'),
                                 np.timedelta64('NaT'), np.datetime64('2026-12-16')], ids=repr)
def test_a_scalar_outside_the_allowlist_refuses_on_a_reversed_curve(bad):
    """B r7 M1, M2 (decision 141): a masked array answered from its hidden value; a timedelta (or NaT) passed as a
    number."""
    for call in _r7_calls(bad):
        with pytest.raises(GeometryError):
            call()


@pytest.mark.parametrize("bad", [np.ma.array([1., 0., 0.]), np.array([1, 0, 0], dtype='m8[D]'),
                                 np.array([1., 0., 0.], dtype=object), (np.timedelta64(1, 'D'), 0., 0.)], ids=repr)
def test_a_point_outside_the_allowlist_refuses_on_a_reversed_curve(bad):
    """Decision 141: a query point or plane normal is a plain ndarray of a real dtype or a tuple/list of allowed
    numbers; anything else refuses."""
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading
    r = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.)
    for call in (lambda: point_parameters(r, bad), lambda: point_parameters(reading(r), bad),
                 lambda: plane_roots(reading(r), bad, 0.)):
        with pytest.raises(GeometryError):
            call()


@pytest.mark.parametrize("point", [(1., 0., 0.), [1, 0, 0], (np.float64(1), np.float64(0), 0),
                                   np.array([1., 0., 0.]), [np.float64(1.), 0., 0.]], ids=repr)
@pytest.mark.parametrize("tolerance", [1e-10, 0, np.float64(1e-10)], ids=repr)
def test_what_the_mesher_passes_stays_accepted_on_a_reversed_curve(point, tolerance):
    """Decision 141: Python float and int, NumPy float64 scalars and arrays, and tuples/lists of them are accepted
    and answered as the binary64 values."""
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading
    r = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.)
    view = reading(r)
    reference, plain = (1., 0., 0.), float(tolerance)
    same = lambda call, expected: _outcome(call) == _outcome(expected)    # an answer or the same refusal
    assert same(lambda: point_parameters(r, point, tolerance=tolerance),
                lambda: point_parameters(r, reference, tolerance=plain))
    assert same(lambda: point_parameters(view, point, tolerance=tolerance),
                lambda: point_parameters(view, reference, tolerance=plain))
    normal = np.array([0., 1., 0.]) if isinstance(point, np.ndarray) else type(point)((point[1], point[0], point[2]))
    assert same(lambda: plane_roots(view, normal, np.float64(.5), tolerance=tolerance),
                lambda: plane_roots(view, (0., 1., 0.), .5, tolerance=plain))
    line = LinePath((1., 0., 0.), (1., 0., 1.))
    assert same(lambda: curve_junctions(r, line, tolerance=tolerance),
                lambda: curve_junctions(r, line, tolerance=plain))

# --- Codex re-check, round 8 (on d95464b): the allowlist compares exact types by identity --------------------------


class _Float64Subclass(np.float64):
    pass


class _ClaimsFloat(type):
    def __eq__(cls, other):
        return other is float or type.__eq__(cls, other)

    __hash__ = type.__hash__


class _PretendFloat(float, metaclass=_ClaimsFloat):
    pass


def _foreign_numbers():
    import weakref
    held = _Float64Subclass(.5)
    array_subclass = type("_ArraySubclass", (np.ndarray,), {})
    return held, [weakref.proxy(held), held, _PretendFloat(.5), np.array(.5).view(array_subclass)]


def test_a_foreign_number_refuses_on_a_reversed_curve():
    """B r8 M: a weakref proxy of a float64 subclass passed isinstance(np.generic) and answered; a metaclass claiming
    equality with float passed ``type(x) in (...)``. Only the exact allowed types pass."""
    from anygeometry.arrangement_geometry import plane_roots
    from anygeometry.exact_curves import reading
    held, foreign = _foreign_numbers()
    r = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.)
    view = reading(r)
    for bad in foreign:
        for call in (lambda: plane_roots(view, (0, 1, 0), bad), lambda: plane_roots(view, (0, bad, 0), 0.),
                     lambda: point_parameters(r, (bad, 0, 0)), lambda: point_parameters(view, (1, 0, 0), tolerance=bad),
                     lambda: curve_junctions(r, LinePath((1., 0., 0.), (1., 0., 1.)), tolerance=bad)):
            with pytest.raises(GeometryError):
                call()
    del held


def test_junctions_on_a_backward_view_use_the_same_input_gate():
    """B r8 L: curve_junctions on a reader-local backward view took the ordinary branch and raised a raw NumPy error
    for a NaT tolerance."""
    from anygeometry.exact_curves import reading
    view = reading(EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.))
    line = LinePath((1., 0., 0.), (1., 0., 1.))
    for call in (lambda: curve_junctions(view, line, tolerance=np.timedelta64('NaT')),
                 lambda: curve_junctions(line, view, tolerance=np.timedelta64('NaT'))):
        with pytest.raises(GeometryError):
            call()


@pytest.mark.parametrize("point", [(1., 0., 0.), [1, 0, 0], (np.float64(1), np.float64(0), 0),
                                   np.array([1., 0., 0.]), [np.float64(1.), 0., 0.]], ids=repr)
@pytest.mark.parametrize("tolerance", [1e-10, np.float64(1e-10), 0], ids=repr)
def test_the_mesher_inputs_get_answers_on_a_reversed_curve(point, tolerance):
    """B r8 L: the mesher-input test also passed when every input refused; these calls must answer (no refusal)."""
    from anygeometry.exact_curves import reading
    r = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.)
    view = reading(r)
    line = LinePath((1., 0., 0.), (1., 0., 1.))
    assert point_parameters(r, point, tolerance=tolerance) == (1.0,)        # the authored start, read backwards
    assert point_parameters(view, point, tolerance=tolerance) == (1.0,)
    assert curve_junctions(r, line, tolerance=tolerance) == ((1.0, 0.0),)

# --- Codex re-check, round 9 (on cd289d9): every public predicate gates a reversed curve's inputs ------------------


def _r9_bad():
    import weakref
    held = _Float64Subclass(.5)
    return held, [weakref.proxy(held), np.ma.array([0., 1., 0.]), np.timedelta64('NaT'), _PretendFloat(.5)]


def test_plane_roots_on_a_reversed_copy_gates_its_inputs():
    """B r9 M: plane_roots on a reversed copy (not a backward view) skipped the gate: a proxy offset and a masked
    normal answered, a NaT offset raised a raw UFuncTypeError."""
    from anygeometry.arrangement_geometry import plane_roots
    r = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.)
    held, bad = _r9_bad()
    for value in bad:
        for call in (lambda: plane_roots(r, (0, 1, 0), value), lambda: plane_roots(r, value, 0.),
                     lambda: plane_roots(r, (0, 1, 0), 0., tolerance=value)):
            with pytest.raises(GeometryError):
                call()
    assert plane_roots(r, (0, 1, 0), .5) == plane_roots(r, (0., 1., 0.), np.float64(.5))
    del held


def test_the_junction_helpers_gate_a_reversed_curve():
    """B r9 L: line_curve_junctions called directly with a reversed curve raised a raw NumPy error for a NaT
    tolerance; every public junction helper gates it."""
    from anygeometry.arrangement_geometry import (ellipse_curve_junctions, ellipse_on_branch_supports,
                                                  line_curve_junctions)
    from anygeometry.exact_curves import reading
    r = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.).subcurve(1., 0.)
    line = LinePath((1., 0., 0.), (1., 0., 1.))
    nat = np.timedelta64('NaT')
    for call in (lambda: line_curve_junctions(line, reading(r), tolerance=nat),
                 lambda: line_curve_junctions(line, r, tolerance=nat),
                 lambda: ellipse_curve_junctions(r, line, tolerance=nat),
                 lambda: ellipse_on_branch_supports(r, r, nat)):
        with pytest.raises(GeometryError):
            call()

# --- Codex re-check, round 10 (on 31c1a2d): a reversed copy's gate validates and main runs on the caller's values --


def _main_plane_roots(curve, normal, offset, tolerance):
    """Main's plane_roots on the same copy, with the provenance removed (option B: the copy computes as on main)."""
    from dataclasses import replace as _replace
    from anygeometry.arrangement_geometry import plane_roots
    return _outcome(lambda: plane_roots(_replace(curve, reversal_of=None), normal, offset, tolerance=tolerance))


_UNIT = ((0, 0, 0), (1, 0, 0), (0, 1, 0))


@pytest.mark.parametrize("frame, normal, offset, tolerance", [
    (((0, 0, 0), (.1, .1, 3), (0, 1, -1)), np.full(3, .1)[::-1], .32000000000000006, 1e-12),   # B r10 M
    (((0, 0, 2**53 + 4), (1, 0, 0), (0, 1, 0)), (0, 0, 1), 0, 2**53 + 3),                      # B r10 L
    (_UNIT, [0., 1., 0.], np.float64(.5), np.float64(1e-12)),
    (_UNIT, np.array([0, 1, 0]), 1, 0)], ids=["strided", "huge-int-tolerance", "float64", "int-array"])
def test_plane_roots_on_a_reversed_copy_computes_as_main(frame, normal, offset, tolerance):
    """B r10: the gate converted a strided float64 normal (main's dot product then rounded differently and lost a
    root) and rounded an int tolerance; main now runs on the caller's own values."""
    from anygeometry.arrangement_geometry import plane_roots
    r = EllipticArc(*frame, 0., 1.).subcurve(1., 0.)
    assert r.reversal_of is not None
    assert _outcome(lambda: plane_roots(r, normal, offset, tolerance=tolerance)) == \
        _main_plane_roots(r, normal, offset, tolerance)


def test_a_backward_view_subclass_passes_the_gate():
    """B r10 L: an exact-type check let a BackwardReading subclass skip the gate (raw UFuncTypeError for NaT)."""
    from anygeometry.arrangement_geometry import line_curve_junctions
    from anygeometry.exact_curves import BackwardReading

    class _View(BackwardReading):
        pass

    view = _View(EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0., 1.))
    with pytest.raises(GeometryError):
        line_curve_junctions(LinePath((1., 0., 0.), (1., 0., 1.)), view, tolerance=np.timedelta64('NaT'))
