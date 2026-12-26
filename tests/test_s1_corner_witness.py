"""S1 acceptance (R4 design rev. 3, section 4, with the round-3 fixes): corner witness with one checked return.

Fixture ``data/tripod_strip_corner_pair.json`` (faces 79 and 104). Expected values were fixed before the
implementation: 0 curves; with a list exactly one contact, bit-equal to the stored end of face 104's incoming
corner line (source edge 283); a plan of 4 points: 2 CORNER (radii 5.100e-3 and, by BLAS kernel, 5.669e-3 or 5.560e-3; same corner), 2 FAR.
Coordinates are compared bit for bit (``float.hex``).
"""
from __future__ import annotations

import ast
from dataclasses import replace
from fractions import Fraction as Q
import math
import pathlib

import numpy as np
import pytest

from anygeometry import _corner_contact_certificate as cc
from anygeometry import batch_intersections as bi
from anygeometry.analytic_supports import _REACH_MARGIN, undecidable_contact
from anygeometry.arrangement_geometry import LinePath
from anygeometry.batch_intersections import UNDECIDABLE_CONTACT, UNSUPPORTED_CONTACT, _Ball, _CornerPlan
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain

from test_fold_contact_corner_witness import (_CYLINDER, _P, _R, _TOL, _convex_face, _fixture, _ray)
from test_s1_round3_findings import _stored_corner_end

SRC = pathlib.Path(bi.__file__).resolve().parent


def _hex(point):
    return tuple(float(x).hex() for x in point)


def _witnessed(first, second, tolerance, contacts=None, route=None):
    """Through the module attribute, so that the seeded defects of test 5(b) are the code under test."""
    return bi._pair_paths(first, second, None, tolerance, lambda: None, point_contacts=contacts,
                          face_tolerances=(tolerance, tolerance), route=route, corner_witness=True)


class _SentinelRoute:
    """A route that answers every pair without running main's gate (an ordinary pair takes its answer, as main)."""
    MARKER = (LinePath((1e9, 1e9, 1e9), (1e9+1., 1e9, 1e9)),)

    def __init__(self):
        self.calls = 0

    def pair(self, *args):
        self.calls += 1
        return self.MARKER


MARKER = _SentinelRoute.MARKER


def real_route(certify, marker=()):
    """An instance of the real ``_TopologyRoute`` (its own ``pair``), with the certificate replaced on the instance
    (restructure, Codex code round 3): it declines before the shadow (``certify`` False), or certifies, so the
    shadow runs main's gate. ``_emit`` is counted and returns ``marker``."""
    from types import SimpleNamespace
    route = object.__new__(bi._TopologyRoute)
    route.log = {"certify": 0, "emit": 0}

    def certify_(first, second, check):
        route.log["certify"] += 1
        check()
        return SimpleNamespace(evidence={}) if certify else None

    def emit(verdict, first, second, tolerance, point_contacts):
        route.log["emit"] += 1
        return marker
    route._certify, route._emit = certify_, emit
    return route


def _refuses(call):
    with pytest.raises(GeometryError) as error:
        call()
    assert str(error.value) == UNDECIDABLE_CONTACT
    return error.value


# --------------------------------------------------------------------------------- 1. end to end, 8 combinations


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("routed", [None, "declines", "certifies"])
@pytest.mark.parametrize("with_list", [False, True])
def test_end_to_end_combinations(order, routed, with_list):
    """Restructure: the route is the real T2b route (declining before its shadow, or certifying so that its shadow
    runs main's gate), consulted once as at main and never emitting for the witnessed pair."""
    first, second, tolerance = _fixture()
    a, b = (first, second) if order == 0 else (second, first)
    route = None if routed is None else real_route(routed == "certifies", MARKER)
    contacts = [] if with_list else None
    assert _witnessed(a, b, tolerance, contacts, route) == ()
    if with_list:
        assert [_hex(point) for point in contacts] == [_hex(_stored_corner_end())]
    if routed:
        assert route.log == {"certify": 1, "emit": 0}


def test_the_plan_has_two_corner_and_two_far_balls():
    first, second, tolerance = _fixture()
    plan = bi._corner_witness_plan(first, second, tolerance)
    # A ball's radius is main's float reach of its contact point. It is exactly main's number, but one of the two
    # depends on the BLAS kernel (5.669e-3, or 5.560e-3 with OPENBLAS_CORETYPE=Haswell/Nehalem/Sandybridge/Zen).
    contact = undecidable_contact(first.support, second.support, tolerance=tolerance)
    assert [(tuple(float(x) for x in ball.point), float(ball.radius).hex()) for ball in plan.balls] == [
        (tuple(float(x) for x in point), float(max(_REACH_MARGIN*reach, tolerance)).hex())
        for point, reach in zip(contact.points, contact.reaches)]
    small, large = sorted(ball.radius for ball in plan.balls if ball.kind == "CORNER")
    assert round(small, 6) == 5.100e-3
    assert 5.5e-3 < large < 5.7e-3
    assert sum(ball.kind == "FAR" for ball in plan.balls) == 2
    assert {_hex(ball.corner) for ball in plan.balls if ball.kind == "CORNER"} == {_hex(_stored_corner_end())}
    for ball in plan.balls:
        if ball.kind == "CORNER":
            assert ball.error < Q(1, 10**13)            # |C - P| about 1e-14


# --------------------------------------------------------------------------------- 2. refusal codes


def _relabelled(domain, old, new):
    loops = tuple(tuple(replace(path, source_edge=new) if path.source_edge == old else path for path in loop)
                  for loop in domain.boundaries)
    return replace(domain, boundaries=loops)


def test_all_edges_stored_and_a_missing_support_is_unsupported_contact():
    """Face 104's corner line relabelled as face 79's edge 259 (a stored shared edge through every required point),
    and face 104's radius 7 ULPs smaller (admitted, no mitre support): main's UNSUPPORTED_CONTACT, unchanged."""
    first, second, tolerance = _fixture()
    second = _relabelled(second, 283, 259)
    second = replace(second, support=replace(second.support, radius=6.-7*np.spacing(6.)))
    contact = undecidable_contact(first.support, second.support, tolerance=tolerance)
    assert contact.admitted and contact.support is None
    for a, b in ((first, second), (second, first)):
        for call in (lambda: bi._pair_paths_exact(a, b, None, tolerance, lambda: None, point_contacts=[],
                                                  face_tolerances=(tolerance, tolerance)),
                     lambda: _witnessed(a, b, tolerance, [])):
            with pytest.raises(GeometryError) as error:
                call()
            assert str(error.value) == UNSUPPORTED_CONTACT


def test_a_stored_shared_edge_at_the_corner_keeps_mains_path():
    """The same relabelling with the mitre support present: main accepts (stored edge); S1 takes main's path."""
    first, second, tolerance = _fixture()
    second = _relabelled(second, 283, 259)
    for a, b in ((first, second), (second, first)):
        main_contacts, s1_contacts = [], []
        main = bi._pair_paths_exact(a, b, None, tolerance, lambda: None, point_contacts=main_contacts,
                                    face_tolerances=(tolerance, tolerance))
        assert bi._corner_witness_plan(a, b, tolerance) is None       # no witness: main's path
        assert _witnessed(a, b, tolerance, s1_contacts) == main
        assert [_hex(p) for p in s1_contacts] == [_hex(p) for p in main_contacts]


# --------------------------------------------------------------------------------- 3. constructed refusals


def check_mixed_pair_refuses():
    """A stored edge through one required point (fs[0]) and none through the other: mixed, refused."""
    first, second, tolerance = _fixture()
    marked = tuple(float(x) for x in undecidable_contact(first.support, second.support,
                                                         tolerance=tolerance).points[0])
    real = bi._stored_edge_through

    def one_edge(a, b, point, tol):
        return tuple(float(x) for x in point) == marked or real(a, b, point, tol)
    patch = pytest.MonkeyPatch()
    patch.setattr(bi, "_stored_edge_through", one_edge)
    try:
        for a, b in ((first, second), (second, first)):
            required = bi._required_contact_points(a, b, undecidable_contact(a.support, b.support,
                                                                             tolerance=tolerance), tolerance)
            flags = [bi._stored_edge_through(a, b, p, tolerance) for p, _r in required]
            assert any(flags) and not all(flags)
            _refuses(lambda: _witnessed(a, b, tolerance, []))
    finally:
        patch.undo()


def test_a_mixed_pair_refuses():
    check_mixed_pair_refuses()


def _with_contact(monkeypatch, change):
    real = undecidable_contact

    def patched(*args, **kwargs):
        contact = real(*args, **kwargs)
        return None if contact is None else change(contact)
    monkeypatch.setattr(bi, "undecidable_contact", patched)


def _hole(centre, size, down, along):
    triangle = [centre+size*down, centre+size*along, centre-size*(down+along)]
    return tuple(ArrangementPath(LinePath(tuple(a), tuple(b))) for a, b in zip(triangle, triangle[1:]+triangle[:1]))


def test_coincident_centres_refuse_when_the_larger_ball_fails(monkeypatch):
    """Both corner points at one centre with radii 5.1e-3 and 2e-2; a hole in face 79 at 1e-2 (between the radii,
    7e-3 below the corner: outside the smaller ball's ray band). The smaller ball is a CORNER, the larger is not
    (and is not FAR): the pair refuses."""
    first, second, tolerance = _fixture()
    centre = tuple(float(x) for x in undecidable_contact(first.support, second.support,
                                                         tolerance=tolerance).points[0])
    down, along = np.array([0., 0., -1.]), np.array([-.5, .8660254037844386, 0.])
    holed = replace(first, boundaries=first.boundaries+(
        _hole(np.asarray(centre)+1e-2*(down+along)/math.sqrt(2.), 1e-4, down, along),))
    small, large = 5.1e-3, 2e-2
    assert cc.corner_witness(holed, second, centre, small, tolerance)[0] is not None
    assert cc.corner_witness(holed, second, centre, large, tolerance)[0] is None

    def two_radii(contact):
        far = [k for k, p in enumerate(contact.points) if np.linalg.norm(np.asarray(p)-centre) > 1.]
        points = (centre, centre)+tuple(contact.points[k] for k in far)
        reaches = (small/_REACH_MARGIN, large/_REACH_MARGIN)+tuple(contact.reaches[k] for k in far)
        return replace(contact, points=points, reaches=reaches)
    _with_contact(monkeypatch, two_radii)
    for a, b in ((holed, second), (second, holed)):
        error = _refuses(lambda: _witnessed(a, b, tolerance, []))
        at_centre = [radius for point, radius, _reason in error.reasons if point == centre]
        assert at_centre == [large]


def _neither_point(first, second, tolerance):
    """A point R/2 behind face 79's half-cylinder plane (on the axis side), not FAR for either face."""
    contact = undecidable_contact(first.support, second.support, tolerance=tolerance)
    corner = np.asarray(contact.points[0])
    support = first.support
    radial = corner-support.origin
    radial = radial-float(radial @ support.axis)*support.axis
    radius = 5.1e-3
    point = tuple(float(x) for x in corner-radial-.5*radius*radial/np.linalg.norm(radial))
    for domain in (first, second):
        assert not cc.far_behind_half_cylinder(domain.support, tuple(corner), point, radius)
    return point, radius


def check_neither_corner_nor_far_refuses():
    first, second, tolerance = _fixture()
    point, radius = _neither_point(first, second, tolerance)
    real = undecidable_contact

    def moved(*args, **kwargs):
        contact = real(*args, **kwargs)
        far = next(k for k, p in enumerate(contact.points) if np.linalg.norm(np.asarray(p)-contact.points[0]) > 1.)
        points, reaches = list(contact.points), list(contact.reaches)
        points[far], reaches[far] = np.asarray(point), radius/_REACH_MARGIN
        return replace(contact, points=tuple(points), reaches=tuple(reaches))
    patch = pytest.MonkeyPatch()
    patch.setattr(bi, "undecidable_contact", moved)
    try:
        for a, b in ((first, second), (second, first)):
            _refuses(lambda: _witnessed(a, b, tolerance, []))
    finally:
        patch.undo()


def test_a_contact_point_neither_corner_nor_far_refuses():
    check_neither_corner_nor_far_refuses()


def _synthetic_witness(a, b, point=_P, radius=_R):
    return cc.corner_witness(a, b, point, radius, _TOL)


def _line_face(face_id, phi_out, up, extra=None, length=.05):
    """A convex corner at P: the outgoing arc of ``_ray(phi_out)`` and an incoming generator LINE ending at P
    (along +z, planar angle 0, if ``up``; along -z, planar angle pi, otherwise), closed by a chord far from P."""
    out, x_out = _ray(phi_out, True)
    x_in = (6., 0., length if up else -length)
    middle = [ArrangementPath(LinePath(x_out, x_in))] if extra is None else extra(x_out, x_in)
    loop = (ArrangementPath(out), *middle, ArrangementPath(LinePath(x_in, _P)))
    return MaterialDomain(face_id, _CYLINDER, (loop,))


def _standard_pair(extra_b=None):
    """Wedges [-100, 0] (face 1) and [100, 180] degrees (face 2), both with a corner line."""
    return (_line_face(1, math.radians(-100), True), _line_face(2, math.radians(100), False, extra_b))


def test_a_synthetic_corner_with_a_line_end_is_witnessed():
    a, b = _standard_pair()
    witness, reason = _synthetic_witness(a, b)
    assert reason is None and witness.corner == _P and witness.corner_error == 0
    assert witness.source == (1, 0, 2, "end")
    assert _synthetic_witness(b, a)[0] == witness


def test_the_near_axis_junction_of_round_one_refuses():
    """R1-1: a stored gap with ends (e, -e, -e) and (e, e, e), e = t / 128, near the axis at the corner's height."""
    e = _TOL/128

    def detour(x_out, x_in):
        return [ArrangementPath(LinePath(x_out, (e, -e, -e))), ArrangementPath(LinePath((e, e, e), x_in))]
    a, b = _standard_pair(detour)
    witness, reason = _synthetic_witness(a, b)
    assert witness is None and reason in ("a stored junction lies on a ray level of the ball",
                                          "a boundary vertex or gap other than the certified corner lies in the ball")


def test_an_out_and_back_spur_into_the_ball_refuses():
    spur_tip = (math.sqrt(36.-(.5*_R)**2), -.5*_R, -.1*_R)          # about 0.5 R from P, inside the ball

    def spur(x_out, x_in):
        return [ArrangementPath(LinePath(x_out, spur_tip)), ArrangementPath(LinePath(spur_tip, x_out)),
                ArrangementPath(LinePath(x_out, x_in))]
    a, b = _standard_pair(spur)
    assert _synthetic_witness(*_standard_pair())[0] is not None          # control: no spur
    witness, reason = _synthetic_witness(a, b)
    assert witness is None and reason == "a boundary vertex or gap other than the certified corner lies in the ball"


def test_corner_ends_one_and_a_half_tolerances_apart_refuse():
    """The two faces' corner ends 0.75 t either side of P along the axis (1.5 t apart). The certificate's own C1
    bound (delta0 <= t forces every corner end within t / 512 of P) refuses before addition 2 is reached."""
    def shifted(domain, dz):
        loop = list(domain.boundaries[0])
        loop[-1] = replace(loop[-1], curve=LinePath(loop[-1].curve.start, (6., 0., dz)))
        loop[0] = replace(loop[0], curve=replace(loop[0].curve, center=(0., 0., dz)))
        return replace(domain, boundaries=(tuple(loop),))
    a, b = _standard_pair()
    a, b = shifted(a, .75*_TOL), shifted(b, -.75*_TOL)
    witness, reason = _synthetic_witness(a, b)
    assert witness is None and reason is not None


def test_the_radius_sum_above_four_tolerances_refuses():
    """Gap 0.1 rad (above the gate): the certificate passes, delta_t is about t / sin(gap) > 4 t: no witness."""
    a = _convex_face(1, math.radians(-100), math.radians(-20))
    b = _line_face(2, math.radians(-20)+.1, True)                      # wedge [-14.3, 0] degrees
    certificate = cc.corner_contact_certificate(a, b, _P, _R, _TOL)
    assert certificate is not None and certificate.tolerance_meet_radius > 4*Q(_TOL)
    witness, reason = _synthetic_witness(a, b)
    assert witness is None and reason == "the emitted corner and the tolerance meeting radius exceed 4 t"


def test_a_corner_moved_three_tolerances_from_the_contact_refuses():
    a, b = _standard_pair()
    witness, reason = _synthetic_witness(a, b, point=(6., 0., 3*_TOL))
    assert witness is None and reason is not None


def test_the_meeting_radius_above_r_over_16_refuses():
    a, b = _standard_pair()
    certificate = cc.corner_contact_certificate(a, b, _P, 1.5e-8, _TOL)
    assert certificate is not None and certificate.tolerance_meet_radius > Q(1.5e-8)/16
    witness, reason = _synthetic_witness(a, b, radius=1.5e-8)
    assert witness is None and reason == "the tolerance meeting radius exceeds R / 16"


def check_two_arc_corner_refuses():
    """Both corner paths are arcs on both faces (``_convex_face``): certified corner, but no stored line end."""
    a = _convex_face(1, math.radians(-100), math.radians(-20))
    b = _convex_face(2, math.radians(40), math.radians(120))
    assert cc.corner_contact_certificate(a, b, _P, _R, _TOL) is not None
    witness, reason = cc.corner_witness(a, b, _P, _R, _TOL)
    assert witness is None and reason == "no stored line end at the corner"


def test_a_corner_of_two_arcs_on_both_faces_refuses():
    check_two_arc_corner_refuses()


# --------------------------------------------------------------------------------- 4. _checked_return, hand-derived


_ORIGIN_BALL = _Ball((0., 0., 0.), 1., "CORNER", (0., 0., 0.), Q(0))


def _plan(*balls):
    return _CornerPlan(None, balls or (_ORIGIN_BALL,))


def _line_at(d):
    return LinePath((-1., d, 0.), (1., d, 0.))


def test_a_line_just_outside_the_ball_is_kept():
    curve = _line_at(1.+2.**-40)                     # distance R (1 + 2^-40), exactly
    assert bi._checked_return((curve,), [], _plan(), None, 1e-9) == (curve,)


@pytest.mark.parametrize("curve", [_line_at(1.), _line_at(.5), LinePath((-.1, 0., 0.), (.1, 0., 0.)),
                                   LinePath((-2., 0., 0.), (2., 0., 0.))],
                         ids=["at R (closed ball)", "crossing", "inside", "through"])
def test_a_line_meeting_the_closed_ball_refuses(curve):
    _refuses(lambda: bi._checked_return((curve,), [], _plan(), [], 1e-9))


def test_an_arc_tangent_from_outside_within_the_enclosure_width_refuses():
    """A unit circle centred at (2 + 2^-45, 0, 0): its nearest point is 2^-45 outside the ball, below what the
    interval subdivision separates: refused (fail closed)."""
    arc = EllipticArc((2.+2.**-45, 0., 0.), (-1., 0., 0.), (0., 1., 0.), -.5, 1.)
    _refuses(lambda: bi._checked_return((arc,), [], _plan(), [], 1e-9))


def test_an_arc_clear_of_the_ball_is_kept_and_an_exhausted_budget_refuses():
    arc = EllipticArc((3., 0., 0.), (-1., 0., 0.), (0., 1., 0.), -math.pi/2, math.pi)   # nearest distance 2
    assert bi._curve_clear_of_ball(arc, _ORIGIN_BALL)
    assert not bi._curve_clear_of_ball(arc, _ORIGIN_BALL, budget=1)


def check_a_curve_meeting_only_a_far_ball_refuses():
    far = _Ball((10., 0., 0.), 1., "FAR")
    curve = LinePath((10., -2., 0.), (10., 2., 0.))
    _refuses(lambda: bi._checked_return((curve,), [], _plan(_ORIGIN_BALL, far), [], 1e-9))


def test_a_curve_meeting_only_a_far_ball_refuses():
    check_a_curve_meeting_only_a_far_ball_refuses()


def check_a_curve_in_the_second_ball_refuses():
    second = _Ball((10., 0., 0.), 1., "CORNER", (10., 0., 0.), Q(0))
    curve = LinePath((10., -2., 0.), (10., 2., 0.))
    _refuses(lambda: bi._checked_return((curve,), [], _plan(_ORIGIN_BALL, second), [], 1e-9))


def test_a_curve_in_the_second_ball_refuses():
    check_a_curve_in_the_second_ball_refuses()


def check_a_curve_in_a_ball_refuses_without_a_list():
    _refuses(lambda: bi._checked_return((_line_at(.5),), [], _plan(), None, 1e-9))


def test_a_curve_in_a_ball_refuses_without_a_list():
    check_a_curve_in_a_ball_refuses_without_a_list()


def test_a_candidate_on_the_ball_boundary_is_dropped_and_c_added():
    contacts = []
    assert bi._checked_return((), [(1., 0., 0.), (0., 0., 1.)], _plan(), contacts, 1e-9) == ()
    assert contacts == [(0., 0., 0.)]


def test_a_candidate_outside_every_ball_is_forwarded_once():
    contacts = [(5., 0., 0.)]
    bi._checked_return((), [(5., 0., 0.), (3., 0., 0.), (3., 0., 0.)], _plan(), contacts, 1e-9)
    assert contacts == [(5., 0., 0.), (3., 0., 0.), (0., 0., 0.)]


def test_a_list_already_holding_c_is_not_duplicated():
    contacts = [(0., 0., 0.)]
    bi._checked_return((), [], _plan(), contacts, 1e-9)
    assert contacts == [(0., 0., 0.)]


def test_a_corner_inside_a_far_ball_refuses():
    far = _Ball((0., 0., .5), 1., "FAR")
    contacts = []
    _refuses(lambda: bi._checked_return((), [], _plan(_ORIGIN_BALL, far), contacts, 1e-9))
    assert contacts == []


def test_an_unsupported_curve_type_refuses():
    class Other:
        pass
    _refuses(lambda: bi._checked_return((Other(),), [], _plan(), [], 1e-9))


# --------------------------------------------------------------------------------- 5. routing evidence


def check_the_route_never_answers_a_witnessed_pair():
    """Restructure (replaces "the route is never consulted"): the real route is consulted once, as at main; its
    shadow (or the exact stage, when it declines) raises main's refusal before it could emit, and the witnessed
    pair's answer is the checked return, never the route's."""
    first, second, tolerance = _fixture()
    for a, b in ((first, second), (second, first)):
        for certify in (False, True):
            route = real_route(certify, MARKER)
            contacts = []
            traces = _witnessed(a, b, tolerance, contacts, route)
            assert route.log == {"certify": 1, "emit": 0} and traces == () and MARKER[0] not in traces


def test_the_route_never_answers_a_witnessed_pair_and_does_an_ordinary_pair():
    check_the_route_never_answers_a_witnessed_pair()
    first, second, tolerance = _fixture()
    for a, b in ((first, second), (second, first)):
        # A route that answers without main's gate: main takes its answer, there is no refusal, nothing to witness.
        route = _SentinelRoute()
        assert _witnessed(a, b, tolerance, [], route) == MARKER and route.calls == 1
    ordinary = replace(second, support=replace(second.support, radius=5.5))       # no mitre, no K6 contact
    assert undecidable_contact(first.support, ordinary.support, tolerance=tolerance) is None
    route = _SentinelRoute()
    assert _witnessed(first, ordinary, tolerance, [], route) == _SentinelRoute.MARKER
    assert route.calls == 1


def test_the_public_query_fallback_keeps_mains_refusal():
    """``material_pair.py:56`` calls ``_pair_paths(a, b, model, tolerance, lambda: None, point_contacts=points)``."""
    first, second, tolerance = _fixture()
    for a, b in ((first, second), (second, first)):
        _refuses(lambda: bi._pair_paths(a, b, None, tolerance, lambda: None, point_contacts=[]))


def test_only_the_planner_sites_and_the_survey_pass_corner_witness():
    """Same technique as ``_planning_manifest.py:386`` (AST scan of ``_pair_paths`` calls), over every module.

    ``survey_intersections`` repeats the step of ``_prepare_intersections`` and shares its reuse store, so it has to pass
    the same arguments: without the witness its outcome would depend on what the store already holds."""
    found, others = [], []

    class Calls(ast.NodeVisitor):
        def __init__(self, name):
            self.name, self.stack = name, []

        def visit_FunctionDef(self, node):
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()
        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node):
            if type(node.func) in (ast.Name, ast.Attribute) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "_pair_paths":
                where = (self.name, self.stack[-1] if self.stack else "<module>")
                keywords = [kw for kw in node.keywords if kw.arg in ("corner_witness", None)]
                if keywords:
                    assert len(keywords) == 1 and type(keywords[0].value) is ast.Constant \
                        and keywords[0].value.value is True, where
                    found.append(where)
                else:
                    others.append(where)
            self.generic_visit(node)
    for path in sorted(SRC.rglob("*.py")):
        Calls(path.relative_to(SRC).as_posix()).visit(ast.parse(path.read_text(encoding="utf-8")))
    assert sorted(found) == [("_planning_stages.py", "stage_task"), ("batch_intersections.py", "_prepare_intersections"),
                             ("batch_intersections.py", "serial_pair"), ("intersection_survey.py", "step")]
    assert sorted(others) == [("_planning_canaries.py", "face_canary"), ("_planning_canaries.py", "pair_canary"),
                              ("_planning_tasks.py", "model_task"), ("material_pair.py", "query_exact_pair")], others


# --------------------------------------------------------------------------------- 6. decision independence, output safety


def test_the_decision_and_the_return_make_no_float_membership_call(monkeypatch):
    first, second, tolerance = _fixture()
    counts = {"contains": 0, "contains_loop": 0, "uv": 0}
    active = {"on": False}
    for name in counts:
        original = getattr(MaterialDomain, name)

        def spy(self, *args, _name=name, _original=original, **kwargs):
            if active["on"]:
                counts[_name] += 1
            return _original(self, *args, **kwargs)
        monkeypatch.setattr(MaterialDomain, name, spy)
    for target in ("_classify_witness", "_checked_return"):
        original = getattr(bi, target)

        def watched(*args, _original=original, **kwargs):
            active["on"] = True
            try:
                return _original(*args, **kwargs)
            finally:
                active["on"] = False
        monkeypatch.setattr(bi, target, watched)
    contacts = []
    assert _witnessed(first, second, tolerance, contacts) == ()
    assert len(contacts) == 1
    assert counts == {"contains": 0, "contains_loop": 0, "uv": 0}


def test_inverted_float_membership_inside_the_balls_is_identical_or_refused(monkeypatch):
    """Output safety (not independence): every float ``contains`` answer for a point inside a ball is inverted."""
    first, second, tolerance = _fixture()
    plan = bi._corner_witness_plan(first, second, tolerance)
    centres = [(np.asarray(ball.point), ball.radius) for ball in plan.balls]
    reference = []
    expected = _witnessed(first, second, tolerance, reference)
    original = MaterialDomain.contains
    inverted = {"n": 0}

    def flipped(self, curve, parameter, tolerance_, **kwargs):
        answer = original(self, curve, parameter, tolerance_, **kwargs)
        point = np.asarray(curve.evaluate(parameter), dtype=float)
        if any(np.linalg.norm(point-centre) <= radius for centre, radius in centres):
            inverted["n"] += 1
            return not answer
        return answer
    monkeypatch.setattr(MaterialDomain, "contains", flipped)
    for a, b in ((first, second), (second, first)):
        contacts = []
        try:
            result = _witnessed(a, b, tolerance, contacts)
        except GeometryError as error:
            assert str(error) == UNDECIDABLE_CONTACT
            continue
        assert result == expected and [_hex(p) for p in contacts] == [_hex(p) for p in reference]
    assert inverted["n"] > 0
