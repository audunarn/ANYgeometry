"""R4 E6 slice 3b: correspondence certificate of the legacy nonparallel cylinder records (default route).

``analytic_supports.cylinder_cylinder_support`` proves its nonparallel records against the exact round verdict of
slice 3a (``certify_nonparallel_pair``) or refuses with a typed refusal. Ordinary pairs keep their records unchanged.
"""
import dataclasses
import math
from fractions import Fraction
from types import SimpleNamespace

import pytest

from anygeometry.analytic_supports import _certified_nodes, cylinder_cylinder_support
from anygeometry.r4_legacy_nonparallel_cylinders import (NonparallelCylinderCertificateRefusal,
                                                         certify_nonparallel_pair, exact_nonparallel_verdict)
from anygeometry.surfaces import Cylinder

HALF_PI = 1.5707963267948966


def _main():
    return Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1., 6., 0., HALF_PI)


def _quarter_branch(start):
    return Cylinder((-1.2, 0., -2.), (0., 0., 1.), (1., 0., 0.), .45, 4., start, HALF_PI)


def _legacy_records(first, second, records, events, transition, *rest):
    """Stand-in for ``certified_support``: the legacy records as built, unproved."""
    return records(events, transition)


def _certify(first, second, curves, points=(), tolerance=1e-9):
    result = SimpleNamespace(curves=tuple(curves), points=tuple(points))
    certify_nonparallel_pair(first, second, result, tolerance, lambda: None, nodes=_certified_nodes(first, second))


def _refusal(first, second, curves, points=(), tolerance=1e-9):
    with pytest.raises(NonparallelCylinderCertificateRefusal) as caught:
        _certify(first, second, curves, points, tolerance)
    return caught.value.reason


def test_fold_and_second_window_end_one_ulp_apart_are_one_published_cut():
    # The fold of the 0.45 branch lies on its second-window end at pi/2; the stored end fl(pi/2) is 6e-17 short of
    # it, so the exact verdict has two events 1e-16 apart with nothing material between them on the curve's branch.
    first, second = _main(), _quarter_branch(0.)
    result = cylinder_cylinder_support(first, second, tolerance=1e-9)
    assert [(c.branch, c.parameterization) for c in result.curves] == [(1, "left_square")]
    kinds = [sorted(set().union(*event.tags.values())) for event in exact_nonparallel_verdict(first, second).events]
    assert kinds == [["window1_start"], ["fold"], ["window2_end"], ["window1_end"]]


def test_a_material_sliver_wholly_within_reach_may_be_omitted():
    # Owner decision 48. Second window [fl(pi/2), fl(pi)]: both branches are material on the 1e-16 rad sliver between
    # the stored start and the fold; main publishes branch -1 only (audited_model's pair). The omitted sliver's
    # extent is below tolerance / 2, so the record is certified; at a tolerance below its extent it refuses.
    result = cylinder_cylinder_support(_main(), _quarter_branch(HALF_PI), tolerance=1e-9)
    assert [(c.branch, c.parameterization) for c in result.curves] == [(-1, "left_square")]
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="material_not_covered"):
        cylinder_cylinder_support(_main(), _quarter_branch(HALF_PI), tolerance=1e-30)


def test_an_omitted_piece_beyond_reach_still_refuses():
    # The 4.6e-17 rad sliver at a first-window start (quadric charts pair): within reach at 1e-10, not at 1e-30.
    first = Cylinder((0., 0., -1.5), (0., 0., 1.), (1., 0., 0.), 1., 3., 0., .7853981633974483)
    second = Cylinder((0., 0., 0.), (0.9848077530122081, 0., 0.17364817766693036), (0., 1., 0.), .75, 3.,
                      HALF_PI, .7853981633974483)
    verdict = exact_nonparallel_verdict(first, second)
    assert [m[1] for m in verdict.material] == [True, False]
    _certify(first, second, (), tolerance=1e-10)
    assert _refusal(first, second, (), tolerance=1e-30) == "material_not_covered"


def test_a_second_window_end_on_the_first_window_end_is_one_exact_event():
    # Mitre pair (t2b cc_cross): the second window's stored ends -+0.3 meet the first window's ends +-0.3 exactly
    # (reflected frames); 3a used to refine the two events for ever (3e-39 apart at the last level).
    from anygeometry.r4_legacy_nonparallel_cylinders import _same_over_root
    first, second = _mitre()
    kinds = [sorted(set().union(*event.tags.values())) for event in exact_nonparallel_verdict(first, second).events]
    assert kinds[0] == ["window1_start", "window2_end"] and kinds[-1] == ["window1_end", "window2_start"]
    assert _same_over_root(Fraction(2), Fraction(4), Fraction(1), Fraction(1))
    assert not _same_over_root(Fraction(2), Fraction(4), Fraction(-1), Fraction(1))
    # A second window rotated by one ulp no longer meets the first window's end: refined apart.
    shifted = dataclasses.replace(second, start_angle=math.nextafter(second.start_angle, 0.))
    kinds = [sorted(set().union(*event.tags.values())) for event in exact_nonparallel_verdict(first, shifted).events]
    assert ["window1_start", "window2_end"] not in kinds


def _mitre(beta=0.35, half=0.3):
    t, n = math.tan(beta), (-math.sin(beta), 0., math.cos(beta))
    reflect = lambda p: tuple(p[i]-2*sum(p[j]*n[j] for j in range(3))*n[i] for i in range(3))
    first = Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 1+t, -half, 2*half)
    second = Cylinder(reflect((0., 0., -1.)), tuple(-2*n[i]*n[2]+(i == 2) for i in range(3)),
                      tuple((i == 0)-2*n[i]*n[0] for i in range(3)), 1., 1+t, -half, 2*half)
    return first, second


def test_a_span_over_a_cap_overshoot_within_reach_is_accepted(monkeypatch):
    # Owner decision 51: main publishes the mitre (t2b cc_cross) across a 3.05e-8 rad gap at angle 0 where the exact
    # curve rises 4.3e-17 above the first cap 1 + tan(beta); accepted (records unchanged) while the overshoot is
    # within tolerance / 2, refused below it (checked on the piece itself: below 2^-50 the record's ends no longer
    # match the exact events, which refuses first).
    from anygeometry import r4_legacy_nonparallel_cylinders as module
    first, second = _mitre()
    result = cylinder_cylinder_support(first, second, tolerance=1e-9)
    assert result.curves
    _certify(first, second, result.curves, result.points, tolerance=1e-9)
    prepared = module._prepared(first, second, lambda: None)
    assert [m[1] for m in prepared.verdict.material] == [True, False, True]
    reach = lambda tolerance: (Fraction(tolerance)/2)**2
    assert module._overshoot_within_reach(prepared, 1, 1, reach(2.**-53))          # overshoot 4.3e-17 <= 5.6e-17
    assert not module._overshoot_within_reach(prepared, 1, 1, reach(2.**-55))      # 1.4e-17
    assert not module._overshoot_within_reach(prepared, -1, 1, reach(1e-9))        # branch absent on the piece
    monkeypatch.setattr(module, "certified_support", _legacy_records)
    legacy = cylinder_cylinder_support(first, second, tolerance=1e-9)
    assert [(c.start_angle, c.sweep_angle, c.branch) for c in legacy.curves] == \
        [(c.start_angle, c.sweep_angle, c.branch) for c in result.curves]


def test_an_isolated_cap_contact_main_never_publishes_refuses():
    # Codex 3: the unit z cylinder from z = 2 touches the radius-2 x cylinder at (1, 0, 2) on its lower cap only.
    first = Cylinder((0., 0., 2.), (0., 0., 1.), (1., 0., 0.), 1., 3., -.5, 1.)
    second = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 2., 6., -.5, 1.)
    assert exact_nonparallel_verdict(first, second).isolated
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="isolated_correspondence"):
        cylinder_cylinder_support(first, second, tolerance=1e-9)


def _tee():
    first = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 6.)
    second = Cylinder((0., -3., 0.), (0., 1., 0.), (0., 0., 1.), .5, 6.)
    return first, second, cylinder_cylinder_support(first, second).curves


def test_ordinary_tee_records_are_certified_unchanged():
    first, second, curves = _tee()
    assert [(c.branch, c.parameterization) for c in curves] == [(-1, "both_sine"), (1, "both_sine")]*2
    _certify(first, second, curves, tolerance=1e-10)


def test_a_missing_curve_refuses():
    first, second, curves = _tee()
    assert _refusal(first, second, curves[1:], tolerance=1e-10) == "material_not_covered"


def test_a_duplicated_curve_refuses():
    first, second, curves = _tee()
    assert _refusal(first, second, (*curves, curves[0]), tolerance=1e-10) == "curves_overlap"


def test_a_shortened_curve_refuses():
    first, second, curves = _tee()
    curve = curves[0]
    short = dataclasses.replace(curve, start_angle=curve.start_angle+1e-3, sweep_angle=curve.sweep_angle-1e-3,
                                parameterization="right_square")
    assert _refusal(first, second, (short, *curves[1:]), tolerance=1e-10) == "material_not_covered"


def test_a_spurious_point_refuses():
    first, second, curves = _tee()
    assert _refusal(first, second, curves, [(0., 0., 1.)], tolerance=1e-10) == "isolated_correspondence"


def test_a_square_anchor_at_a_node_refuses(monkeypatch):
    # Beyond the node admission range (start 2e8 pi) main gives no node treatment and anchors square charts at the
    # exact double fold; the gated pair refuses (node identity). Without that check it still refuses: its float
    # angles (ulp 1.2e-7 rad) put the published node end beyond the reach of the exact node.
    import anygeometry.r4_legacy_nonparallel_cylinders as module
    first = Cylinder((-4., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 8., 628318530.6179585, .5)
    second = Cylinder((0., -4., 0.), (0., 1., 0.), (0., 0., 1.), 1., 8.)
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="node_identity"):
        cylinder_cylinder_support(first, second)
    monkeypatch.setattr(module, "certified_support", _legacy_records)
    curves = cylinder_cylinder_support(first, second).curves
    assert {c.parameterization for c in curves} == {"right_square", "left_square", "linear"}
    result = SimpleNamespace(curves=curves, points=())
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="cut_not_inside_a_piece"):
        certify_nonparallel_pair(first, second, result, 1e-10, lambda: None)
    # Within reach (a tolerance above the angle ulps) the node end matches and its square anchors refuse.
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="anchor_not_at_simple_fold"):
        certify_nonparallel_pair(first, second, result, 1e-5, lambda: None)


def test_a_curve_on_the_wrong_branch_refuses():
    first, second = _main(), _quarter_branch(0.)
    (curve,) = cylinder_cylinder_support(first, second, tolerance=1e-9).curves
    other = dataclasses.replace(curve, branch=-curve.branch)
    with pytest.raises(NonparallelCylinderCertificateRefusal):
        _certify(first, second, [other])


def test_legacy_node_treatment_must_match_exact_double_folds():
    first, second, curves = _tee()
    result = SimpleNamespace(curves=curves, points=())
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="node_identity"):
        certify_nonparallel_pair(first, second, result, 1e-10, lambda: None, nodes={1: object()})


def test_equal_radius_tee_folds_are_exact_nodes():
    main = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 6.)
    branch = Cylinder((0., -3., 0.), (0., 1., 0.), (0., 0., 1.), 1., 6.)
    verdict = exact_nonparallel_verdict(main, branch)
    assert verdict.double_folds == 2
    assert [event.node for event in verdict.events if "fold" in event.kinds()] == [True, True]
    result = cylinder_cylinder_support(main, branch, tolerance=1e-10)
    assert len(result.curves) >= 4


def test_a_cluster_over_a_material_piece_beyond_the_a6_resolution_refuses():
    # Decision 42 gap guard (owner decision 97): one published end within reach of two exact features refuses unless
    # each material run between them is an A6 run. The fold (1.10403099) and the second-window start 2.5e-7 rad later
    # bound a piece material on both branches; main's record (tolerance 1e-9) is certified up to 2^-12, and from 2^-10
    # each square arc's end at the fold also reaches the window start across that piece, far above 16 ulp(L).
    first = _main()
    second = Cylinder((-1.2, 0., -2.), (0., 0., 1.), (1., 0., 0.), .45, 4., HALF_PI-1e-3, HALF_PI)
    curves = cylinder_cylinder_support(first, second, tolerance=1e-9).curves
    assert [(c.branch, c.parameterization) for c in curves] == [(-1, "left_square"), (1, "left_square"),
                                                                 (-1, "linear")]
    assert [m[1] for m in exact_nonparallel_verdict(first, second).material] == [False, True, False, False]
    _certify(first, second, curves, tolerance=2.**-12)
    with pytest.raises(NonparallelCylinderCertificateRefusal, match=r"features_not_separated \(events \[1, 2\]\)"):
        _certify(first, second, curves, tolerance=2.**-10)


def test_a_cluster_over_an_empty_piece_beyond_reach_refuses():
    # Codex 3b r1 (high), owner decision 88 input: one published end matched both cap crossings (+-0.0038 rad, 4.8e-4
    # apart in space) of an empty piece on which the curve rises about 0.25 above the cap. Contract A (slice 3, owner
    # decision 97): a cluster's empty pieces are A4's (the end's overshoot), no longer the gap guard's; at this pair's
    # extent (2^26) the A5 stated bound refuses at 2^-8 (the record reaches it with curves) before A3 + A4 is computed.
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2.**-4, (2+2.**-4)*2.**19-.25, -.25, .5)
    second = Cylinder((0., 0., 0.), (2.**-19, 0., 1.), (0., 1., 0.), 2., 2.**26)
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="a5_stated_bound"):
        cylinder_cylinder_support(first, second, tolerance=2.**-8)


def test_the_earlier_cluster_input_refuses_its_chart_merge():
    # Owner decision 88: the earlier input of the test above merged chart events 5.6e-4 rad apart; that merge is now
    # refused first (decision 79).
    from anygeometry.analytic_supports import EventMergeRefusal
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 3*2**20-.25, -.01, .02)
    second = Cylinder((0., 0., 0.), (2.**-20, 0., 1.), (0., 1., 0.), 2., 2.**23)
    with pytest.raises(EventMergeRefusal):
        cylinder_cylinder_support(first, second, tolerance=2.**-8)


def _closed_pair(start=.2, sweep=math.tau):
    return (Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 6., start, sweep),
            Cylinder((0., -3., 0.), (0., 1., 0.), (0., 0., 1.), 2., 6.))


def test_a_tiny_arc_at_the_start_of_a_closed_turn_is_not_a_full_turn():
    # Codex 3b r1 (high): both ends of a 1e-12 rad arc match the stored start; the far end is the start after the
    # turn only half a turn or more past it.
    from anygeometry.exact_curves import CylinderIntersectionCurve
    first, second = _closed_pair()
    curves = [CylinderIntersectionCurve(first, second, .2, 1e-12, branch, "linear") for branch in (1, -1)]
    assert _refusal(first, second, curves, tolerance=1e-10) == "curve_order"


def test_a_bridge_is_accepted_only_over_a_rounding_gap(monkeypatch):
    # Owner decision 93 ("rounding gaps only"): a span over an empty piece is accepted only when an exact enclosure of
    # the overshoot of each patch is at most the A6 resolution min(tolerance / 2, 16 ulp(L)); its cost is A3 plus
    # that overshoot. The mitre's gap (3.05e-8 rad) is one (enclosure 2.5e-15 <= 16 ulp(1.365) = 3.6e-15); with the
    # first cap lowered by 1e-14 the overshoot enclosure is 6.3e-13: within tolerance / 2 (decision 51 accepted it),
    # far above rounding, so the legacy record refuses.
    from anygeometry import r4_legacy_nonparallel_cylinders as module
    first, second = _mitre()
    resolution = lambda f, s, tolerance: min(Fraction(tolerance)/2, 16*module._ulp(module._largest(f, s)))**2
    prepared = module._prepared(first, second, lambda: None)
    bound = module._overshoot_bound(prepared, 1, 1, resolution(first, second, 1e-9))
    assert bound is not None and 0 < bound <= Fraction(4, 10**15)**2
    lowered = dataclasses.replace(first, height=first.height-1e-14)
    prepared = module._prepared(lowered, second, lambda: None)
    assert [m[1] for m in prepared.verdict.material] == [True, False, True]
    assert module._overshoot_within_reach(prepared, 1, 1, (Fraction(1e-9)/2)**2)
    assert module._overshoot_bound(prepared, 1, 1, resolution(lowered, second, 1e-9)) is None
    monkeypatch.setattr(module, "certified_support", _legacy_records)
    legacy = cylinder_cylinder_support(lowered, second, tolerance=1e-9)
    assert len(legacy.curves) == 4
    assert _refusal(lowered, second, legacy.curves, legacy.points, tolerance=1e-9) == "curve_on_empty_piece"


def test_an_ulp_seam_must_also_be_within_reach_in_space():
    # Codex 3b r1 (medium): a 22-ulp gap at angle 1.5 passes the angular seam bound but is 2.4e-15 from the curves at
    # tolerance 2^-48 (reach 1.8e-15). Contract A (owner decisions 74, 82; slice 3 rewrite): the gap is covered in
    # space by A4 of the two curves inside the one budget; at 2^-48 the A5 stated bound already refuses every record
    # of this pair, exact seam included; where A5 holds (2^-40) the 2.4e-15 gap is far inside tolerance / 4 and
    # certifies; a gap past the angular seam (25 ulps at 1.5 > 16 ulp(1.5)) still refuses as a seam.
    from anygeometry.exact_curves import CylinderIntersectionCurve
    first, second = _closed_pair(1., 1.)

    def arcs(gap):
        return [CylinderIntersectionCurve(first, second, a, b-a, branch, "linear")
                for branch in (1, -1) for a, b in ((1., 1.5), (1.5+gap, 2.))]
    assert _refusal(first, second, arcs(22*2.**-52), tolerance=2.**-48) == "a5_stated_bound"
    assert _refusal(first, second, arcs(0.), tolerance=2.**-48) == "a5_stated_bound"
    _certify(first, second, arcs(0.), tolerance=2.**-40)
    _certify(first, second, arcs(22*2.**-52), tolerance=2.**-40)
    assert _refusal(first, second, arcs(25*2.**-52), tolerance=2.**-40) == "seam"


def test_repeated_certification_of_a_cached_pair_stays_typed():
    # Codex 3b r1 (medium): a cached engine's budget ran out after ~1280 calls (untyped _BudgetExhausted).
    for _ in range(1500):
        cylinder_cylinder_support(_main(), _quarter_branch(HALF_PI), tolerance=1e-9)


def _single_match_pair():
    a = 7*2.**-13
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 3*2**16-1/128, -10*a, 18*a)
    second = Cylinder((0., 0., 0.), (2.**-16, 0., 1.), (0., 1., 0.), 2., 2.**19, 0., math.pi/2-a/2)
    return first, second


def test_a_single_match_far_from_the_end_angle_refuses():
    # Codex 3b r2 (high): the published end at angle ~-a lies within reach in 3D of the second-window event at ~+a only;
    # between them the curve rises 0.0078 above the cap (reach 0.00195). Owner decision 88: the legacy chart puts that
    # end on two of its own plane events 7.8e-11 rad apart, a merge now refused first (decision 79), so the record it
    # published before (one branch-1 curve from that end) is given to the certificate directly. Contract A (slice 3,
    # owner decision 97): the end-angle check (end_angle_not_at_event) is removed; the end's angle against its facing
    # event is A4's (shortfall and overshoot in space, added to A3), so no input reaches the old guard and the record
    # refuses on the one budget, its bound at least the 0.0078 rise; the curve from 7*2^-13 (6.5e-11 rad before the
    # event, within reach) certifies.
    from anygeometry.exact_curves import CylinderIntersectionCurve
    first, second = _single_match_pair()
    curve = CylinderIntersectionCurve(first, second, -0.0008544922654893497, 0.007690429765489349, 1)
    with pytest.raises(NonparallelCylinderCertificateRefusal) as caught:
        _certify(first, second, [curve], tolerance=2.**-8)
    assert caught.value.reason == "a3_a4_budget"
    assert float(str(caught.value).rsplit(": ", 1)[1].rstrip(")")) >= 0.0078
    a = 7*2.**-13
    _certify(first, second, [CylinderIntersectionCurve(first, second, a, 0.0068359375-a, 1)], tolerance=2.**-8)


def test_the_single_match_input_refuses_its_chart_merge():
    from anygeometry.analytic_supports import EventMergeRefusal
    with pytest.raises(EventMergeRefusal):
        cylinder_cylinder_support(*_single_match_pair(), tolerance=2.**-8)


def _linear(first, second, a, b, branch=1):
    from anygeometry.exact_curves import CylinderIntersectionCurve
    return CylinderIntersectionCurve(first, second, a, b-a, branch, "linear")


def test_an_end_inward_of_its_matched_event_must_be_within_reach():
    # Codex 3b r3 (high): an arc from a to 8a matched the event at -a and was read as covering [-a, 8a]; the omitted
    # exact point at angle 0 is at least 0.0359 from the record (reach 0.00195). Contract A (owner decisions 74, 82;
    # slice 3 rewrite): the inward shortfall is A4's, added to A3, so the record refuses on the one budget (the
    # reported bound is at least the 0.0359 omission); the arc from the event itself certifies.
    a = 7*2.**-13
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 3*2**16+1, -a, 9*a)
    second = Cylinder((0., 0., 0.), (2.**-16, 0., 1.), (0., 1., 0.), 2., 2.**19)
    with pytest.raises(NonparallelCylinderCertificateRefusal) as caught:
        _certify(first, second, [_linear(first, second, a, 8*a)], tolerance=2.**-8)
    assert caught.value.reason == "a3_a4_budget"
    assert float(str(caught.value).rsplit(": ", 1)[1].rstrip(")")) >= 0.0359
    _certify(first, second, [_linear(first, second, -a, 8*a)], tolerance=2.**-8)


def test_a_bridged_empty_piece_must_lie_between_material_pieces_of_the_curve():
    # Codex 3b r3 (high): decision 51 at a span's end compounded with the end allowance (start 0.00198 below the cap,
    # reach 0.00195), and with no material at all it published curves for an exactly empty intersection.
    second = Cylinder((0., -1., 0.), (0., 1., 0.), (0., 0., 1.), 2., 3.)
    first = Cylinder((1.92756, 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 1., 1., .125)
    with pytest.raises(NonparallelCylinderCertificateRefusal):
        _certify(first, second, [_linear(first, second, 1-2.**-12, 1.125)], tolerance=2.**-8)
    first = Cylinder((0., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 2-2.**-10, 1.55, .02)
    verdict = exact_nonparallel_verdict(first, second)
    assert not any(m[b] for m in verdict.material for b in (1, -1)) and not verdict.isolated
    with pytest.raises(NonparallelCylinderCertificateRefusal):
        cylinder_cylinder_support(first, second, tolerance=2.**-8)


def _codex_r4_high():
    h = 2-2.**-10
    phi, alpha = math.atan2(5, 12), math.asin(math.sqrt(4-h*h))
    lo, hi = phi-alpha-.0015, phi+.125
    first = Cylinder((0., 0., 0.), (1., 0., 0.), (0., 12., -5.), 1., h, lo, hi-lo)
    second = Cylinder((0., -2., 0.), (0., 1., 0.), (0., 0., 1.), 2., 5.)
    return first, second, _linear(first, second, phi-alpha+.0015, hi)


def test_an_inward_end_and_an_omission_do_not_add_up():
    # Codex 3b r4 (high), owner decision 53: the exact point at the window start is at least 0.002994 from the record
    # (reach 2^-9 = 0.00195); each uncovered stretch must lie within reach of the published curve's own points.
    first, second, curve = _codex_r4_high()
    with pytest.raises(NonparallelCylinderCertificateRefusal):
        _certify(first, second, [curve], tolerance=2.**-8)


def _codex_r4_medium():
    from anygeometry.exact_curves import CylinderIntersectionCurve
    s, u = 2.**-25, math.asin(1/8)-2.**-48
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2.**26, -.25, .5)
    second = Cylinder((0., 0., 0.), (s, 0., 1.), (0., 1., 0.), 1/8, 2.**26)
    return first, second, [CylinderIntersectionCurve(first, second, -u, 2*u, b, "both_sine") for b in (1, -1)]


def test_square_anchors_inward_of_their_folds_must_cover_the_material_in_space():
    # Codex 3b r4 (medium), owner decision 53: rebasing at the inward anchors leaves the exact point at angle 0 at least
    # 1.18e-7 from either arc (reach 2^-25 = 2.98e-8).
    first, second, curves = _codex_r4_medium()
    with pytest.raises(NonparallelCylinderCertificateRefusal):
        _certify(first, second, curves, tolerance=2.**-24)
