"""S1 acceptance 5(b): every seeded defect executes (a counter inside the mutated branch) and turns a test red.

Seven defects of the R4 design (section 4, 5b) and the three round-3 defects (the revision-3 text taken
literally: FAR with |a|^4, order-dependent classification, tolerance dedupe of the corner). Each is installed with
``MonkeyPatch`` for the duration of its killers only.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction as Q

import numpy as np
import pytest

from anygeometry import _corner_contact_certificate as cc
from anygeometry import batch_intersections as bi

import test_s1_corner_witness as acceptance
import test_s1_round3_findings as findings
import test_s1_code_round2 as code_round2
import test_s1_restructure as restructure


def _install(patch, counter, name):
    real_pair_paths, real_classify, real_return = bi._pair_paths, bi._classify_witness, bi._checked_return
    real_witness = cc._witness

    def hit():
        counter["n"] += 1

    if name == "witness a refusal main's gate did not raise":
        real_provenance = bi._mains_contact_refusal

        def mutant(error):
            if real_provenance(error):
                return True
            if isinstance(error, bi.GeometryError) and str(error) == bi.UNDECIDABLE_CONTACT:
                hit()
                return True
            return False
        patch.setattr(bi, "_mains_contact_refusal", mutant)
    elif name == "consult the route outside main's refusal for a witnessed pair":
        def mutant(first, second, model, tolerance, check, *, point_contacts=None, face_tolerances=None,
                   route=None, corner_witness=False):
            if route is not None and corner_witness and isinstance(
                    bi._corner_witness_plan(first, second, tolerance), bi._CornerPlan):
                hit()
                traces = route.pair(first, second, model, tolerance, check, point_contacts, face_tolerances)
                if traces is not None:
                    return traces
            return real_pair_paths(first, second, model, tolerance, check, point_contacts=point_contacts,
                                   face_tolerances=face_tolerances, route=route, corner_witness=corner_witness)
        patch.setattr(bi, "_pair_paths", mutant)
    elif name == "classify only float-required points":
        def mutant(first, second, contact, edges, tolerance):
            required = bi._required_contact_points(first, second, contact, tolerance)
            keep = [k for k, point in enumerate(contact.points)
                    if any(point is other for other, _reach in required)]
            if len(keep) < len(contact.points):
                hit()
            contact = replace(contact, points=tuple(contact.points[k] for k in keep),
                              reaches=tuple(contact.reaches[k] for k in keep))
            return real_classify(first, second, contact, edges, tolerance)
        patch.setattr(bi, "_classify_witness", mutant)
    elif name in ("check only CORNER balls", "check only the first ball"):
        def mutant(curves, private, plan, point_contacts, tolerance):
            balls = (tuple(ball for ball in plan.balls if ball.kind == "CORNER") if name == "check only CORNER balls"
                     else plan.balls[:1])
            if len(balls) < len(plan.balls):
                hit()
            return real_return(curves, private, replace(plan, balls=balls), point_contacts, tolerance)
        patch.setattr(bi, "_checked_return", mutant)
    elif name == "skip I1 when no list is passed":
        def mutant(curves, private, plan, point_contacts, tolerance):
            if point_contacts is None:
                hit()
                return curves
            return real_return(curves, private, plan, point_contacts, tolerance)
        patch.setattr(bi, "_checked_return", mutant)
    elif name == "emit evaluate(1.) of an arc":
        def mutant(first, second, point, radius, tolerance, separation):
            try:
                return real_witness(first, second, point, radius, tolerance, separation)
            except cc._Refuse as error:
                if str(error) != "no stored line end at the corner":
                    raise
                hit()
                _ar, _P, _R, _t, _ts, domains, faces, certificate = cc._prove(first, second, point, radius,
                                                                              tolerance, separation)
                j, k_in, _k_out = faces[0].corner
                corner = tuple(float(x) for x in domains[0].boundaries[j][k_in].curve.evaluate(1.))
                return cc.CornerWitness(certificate, corner, Q(0), (domains[0].face_id, j, k_in, "evaluate"))
        patch.setattr(cc, "_witness", mutant)
    elif name == "accept a mixed pair":
        def mutant(first, second, contact, edges, tolerance):
            if any(edges):
                hit()
            return real_classify(first, second, contact, [False]*len(edges), tolerance)
        patch.setattr(bi, "_classify_witness", mutant)
    elif name == "round 3: FAR with |a|^4":
        def mutant(cylinder, corner_point, point, radius):
            hit()
            support = cc._Support(cylinder)
            n0 = support.proj(tuple(p - o for p, o in zip(cc._qv(corner_point), support.o)))
            w = support.proj(tuple(p - o for p, o in zip(cc._qv(point), support.o)))
            d = sum(x*y for x, y in zip(w, n0))
            R = cc._q(radius)
            return d < 0 and d*d > R*R*sum(x*x for x in n0)*support.a2*support.a2
        patch.setattr(cc, "far_behind_half_cylinder", mutant)
    elif name == "round 3: classify in the given order":
        def mutant(first, second, contact, edges, tolerance):
            if not contact.admitted or contact.support is None or any(edges):
                raise bi._WitnessRefusal()
            balls, corners = [], []
            for point, reach in zip(contact.points, contact.reaches):
                point = tuple(float(x) for x in point)
                radius = float(max(bi_reach_margin()*reach, tolerance))
                witness, _reason = cc.corner_witness(first, second, point, radius, tolerance, tolerance)
                if witness is not None:
                    corners.append(point)
                    balls.append(bi._Ball(point, radius, "CORNER", witness.corner, witness.corner_error))
                    continue
                if len(corners) < 2:
                    hit()                                 # a FAR test before every CORNER is known
                if any(cc.far_behind_half_cylinder(domain.support, c, point, radius)
                       for domain in (first, second) for c in corners):
                    balls.append(bi._Ball(point, radius, "FAR"))
                else:
                    raise bi._WitnessRefusal()
            return bi._CornerPlan(contact.support, tuple(balls))
        patch.setattr(bi, "_classify_witness", mutant)
    elif name == "round 3: tolerance dedupe suppresses the corner":
        def mutant(curves, private, plan, point_contacts, tolerance):
            if point_contacts is not None:
                for ball in plan.balls:
                    if ball.kind == "CORNER" and any(
                            0 < np.linalg.norm(np.asarray(old)-np.asarray(ball.corner)) <= tolerance
                            for old in point_contacts):
                        hit()
                        return curves                   # main's dedupe: C is "already there"
            return real_return(curves, private, plan, point_contacts, tolerance)
        patch.setattr(bi, "_checked_return", mutant)
    elif name == "code round 2: halve the FAR radius stored in the plan":
        def mutant(first, second, contact, edges, tolerance):
            plan = real_classify(first, second, contact, edges, tolerance)
            balls = tuple(replace(ball, radius=ball.radius/2) if ball.kind == "FAR" else ball for ball in plan.balls)
            if balls != plan.balls:
                hit()
            return replace(plan, balls=balls)
        patch.setattr(bi, "_classify_witness", mutant)
    else:
        raise AssertionError(name)


def bi_reach_margin():
    from anygeometry.analytic_supports import _REACH_MARGIN
    return _REACH_MARGIN


def _permutation_killer(permutation):
    def run():
        patch = pytest.MonkeyPatch()
        try:
            findings.test_the_classification_does_not_depend_on_operand_or_point_order(patch, permutation)
        finally:
            patch.undo()
    return run


_KILLERS = {
    "witness a refusal main's gate did not raise": [restructure.check_only_mains_own_gate_refusal_is_witnessed],
    "consult the route outside main's refusal for a witnessed pair": [
        acceptance.check_the_route_never_answers_a_witnessed_pair],
    "classify only float-required points": [acceptance.check_neither_corner_nor_far_refuses],
    "check only CORNER balls": [acceptance.check_a_curve_meeting_only_a_far_ball_refuses],
    "check only the first ball": [acceptance.check_a_curve_in_the_second_ball_refuses],
    "skip I1 when no list is passed": [acceptance.check_a_curve_in_a_ball_refuses_without_a_list],
    "emit evaluate(1.) of an arc": [acceptance.check_two_arc_corner_refuses],
    "accept a mixed pair": [acceptance.check_mixed_pair_refuses],
    "round 3: FAR with |a|^4": [lambda: findings.test_far_uses_the_actual_projection_with_a_short_stored_axis(
        1-Q(1, 2**43), False)],
    "round 3: classify in the given order": [_permutation_killer((1, 2, 0, 3))],
    "code round 2: halve the FAR radius stored in the plan": [
        code_round2.check_plan_balls_match_the_independent_derivation,
        code_round2.check_a_curve_inside_a_far_ball_of_the_real_plan_refuses],
    "round 3: tolerance dedupe suppresses the corner": [
        lambda: findings.test_a_caller_point_within_tolerance_of_the_corner_refuses(0.5)],
}


@pytest.mark.parametrize("name", list(_KILLERS))
def test_the_seeded_defect_executes_and_is_killed(name):
    killers = _KILLERS[name]
    for killer in killers:                       # the killers pass on the real code
        killer()
    counter = {"n": 0}
    red = 0
    with pytest.MonkeyPatch.context() as patch:
        _install(patch, counter, name)
        for killer in killers:
            try:
                killer()
            except (Exception, pytest.fail.Exception):        # a failing or erroring test is red
                red += 1
    assert counter["n"] > 0, "the mutated branch never executed"
    assert red > 0, "no test turned red"
