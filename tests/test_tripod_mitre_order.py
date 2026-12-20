"""Equal-radius 45 degree mitres of the ANYfem tripod example (floating_tripod, faces 1, 51 and 101 of arm 1).

Since R4 E6 slice 3b (bdeec1d) the nonparallel cylinder certificate refused the arm-1 transition/crossbeam mitre
(faces 51/101) in the batch's order with ``node_identity (legacy 0, exact 2)`` and certified it in the other order:
the legacy node model reads the first cylinder's stored frame, which is not exactly orthonormal for the inclined
transition skin, while the exact round model (axes meet exactly, equal radii) has two double folds. The pair data are
the stored doubles of the tripod faces (``float.hex``), built here, not read from a capture.
"""
import math

import numpy as np
import pytest

from anygeometry.analytic_supports import cylinder_cylinder_support
from anygeometry.surfaces import Cylinder

_START, _TURN = float.fromhex("-0x1.0c152382d7365p-4"), float.fromhex("0x1.921fb54442d18p+2")
_R = 6.0


def _cylinder(origin, axis, radial, height):
    h = float.fromhex
    return Cylinder(tuple(map(h, origin)), tuple(map(h, axis)), tuple(map(h, radial)), _R, h(height), _START, _TURN)


def _column():          # face 1, arm 1 column skin
    return _cylinder(("0x1.7000000000000p+5", "0x0.0p+0", "-0x1.7000000000000p+4"), ("0x0.0p+0", "0x0.0p+0", "0x1p+0"),
                     ("0x1p+0", "0x0.0p+0", "0x0.0p+0"), "0x1.0be1db337db36p+5")


def _transition():      # face 51, arm 1 inclined transition skin: axis and frame not exactly unit / orthonormal
    return _cylinder(("0x1.979915335ea8ap+5", "0x0.0p+0", "-0x1.76e73ffc1ea7cp+0"),
                     ("-0x1.6a09e667f3bcep-1", "0x0.0p+0", "0x1.6a09e667f3bccp-1"),
                     ("0x1.6a09e667f3bccp-1", "0x0.0p+0", "0x1.6a09e667f3bcep-1"), "0x1.cdebc19b71703p+4")


def _crossbeam():       # face 101, arm 1 horizontal crossbeam skin
    return _cylinder(("0x1.53e1db337db36p+5", "0x0.0p+0", "0x1.c000000000000p+3"), ("-0x1p+0", "0x0.0p+0", "0x0.0p+0"),
                     ("0x0.0p+0", "-0x0.0p+0", "0x1p+0"), "0x1.8be1db337db36p+5")


def _sampled(curves, samples=200):
    ts = np.linspace(0., 1., samples+1)
    return [(curve, ts, np.asarray(curve.evaluate(ts), dtype=float)) for curve in curves]


def _distance(sampled, point):
    """Distance from ``point`` to the nearest of the sampled curves (nearest sample, then golden-section refinement on
    t on the two nearest curves)."""
    ranked = sorted(sampled, key=lambda item: float(np.min(np.linalg.norm(item[2]-point, axis=1))))
    return min(_refined(curve, ts, values, point) for curve, ts, values in ranked[:2])


def _refined(curve, ts, values, point):
    samples = len(ts)-1
    i = int(np.argmin(np.linalg.norm(values-point, axis=1)))
    a, b = ts[max(i-1, 0)], ts[min(i+1, samples)]
    f = lambda t: float(np.linalg.norm(curve.evaluate(float(t))-point))
    g = (math.sqrt(5.)-1.)/2.
    for _ in range(80):
        c, d = b-g*(b-a), a+g*(b-a)
        a, b = (a, d) if f(c) < f(d) else (c, b)
    return min(f(.5*(a+b)), f(ts[max(i-1, 0)]), f(ts[min(i+1, samples)]))


def _arm2_column():     # face 152, arm 2 column skin
    return _cylinder(("-0x1.6ffffffffffffp+4", "0x1.3eb2856ff771bp+5", "-0x1.7000000000000p+4"),
                     ("0x0.0p+0", "0x0.0p+0", "0x1p+0"), ("-0x1.fffffffffffffp-2", "0x1.bb67ae8584cabp-1", "0x0.0p+0"),
                     "0x1.0be1db337db36p+5")


def _arm2_transition():     # face 202: rotated axis, misses the column / crossbeam axes by O(ulp)
    return _cylinder(("-0x1.979915335ea89p+4", "0x1.60fd7e13076bbp+5", "-0x1.76e73ffc1ea7cp+0"),
                     ("0x1.6a09e667f3bcdp-2", "-0x1.3988e14092130p-1", "0x1.6a09e667f3bccp-1"),
                     ("-0x1.6a09e667f3bcbp-2", "0x1.3988e1409212ep-1", "0x1.6a09e667f3bcep-1"), "0x1.cdebc19b71703p+4")


def _arm2_crossbeam():      # face 252
    return _cylinder(("-0x1.53e1db337db35p+4", "0x1.2658bef309ef3p+5", "0x1.c000000000000p+3"),
                     ("0x1.fffffffffffffp-2", "-0x1.bb67ae8584cabp-1", "0x0.0p+0"), ("0x0.0p+0", "0x0.0p+0", "0x1p+0"),
                     "0x1.8be1db337db36p+5")


def _arm3_transition():     # face 353: its axis meets arm 2's transition axis exactly; the windows do not meet
    return _cylinder(("-0x1.979915335ea89p+4", "-0x1.60fd7e13076bbp+5", "-0x1.76e73ffc1ea7cp+0"),
                     ("0x1.6a09e667f3bcdp-2", "0x1.3988e14092130p-1", "0x1.6a09e667f3bccp-1"),
                     ("-0x1.6a09e667f3bcbp-2", "-0x1.3988e1409212ep-1", "0x1.6a09e667f3bcep-1"), "0x1.cdebc19b71703p+4")


def _outcome(first, second):
    try:
        return cylinder_cylinder_support(first, second, tolerance=1e-9)
    except Exception as error:      # the verdict compared across orders, refusal type included
        return type(error).__name__


@pytest.mark.parametrize("pair", [(_transition, _crossbeam), (_column, _transition)],
                         ids=["faces_51_101", "faces_1_51"])
def test_an_equal_radius_mitre_gets_one_verdict_in_both_orders(pair):
    first, second = (make() for make in pair)
    forward, backward = _outcome(first, second), _outcome(second, first)
    assert not isinstance(forward, str) and not isinstance(backward, str), (forward, backward)
    assert len(forward.curves) == len(backward.curves) == 14 and not forward.points and not backward.points
    # The two curve sets are the same set in space: every sample of one order is within the tolerance of the other.
    for one, other in ((forward, backward), (backward, forward)):
        sampled = _sampled(other.curves)
        for curve in one.curves:
            for t in np.linspace(0., 1., 9):
                assert _distance(sampled, curve.evaluate(float(t))) <= 1e-9


def _residual(cylinder, point):
    axis = cylinder.axis/np.linalg.norm(cylinder.axis)
    offset = point-cylinder.origin
    return abs(float(np.linalg.norm(offset-(offset @ axis)*axis))-cylinder.radius)


@pytest.mark.parametrize("pair", [(_arm2_column, _arm2_transition), (_arm2_transition, _arm2_crossbeam)],
                         ids=["faces_152_202", "faces_202_252"])
def test_a_near_miss_mitre_publishes_the_k6_ellipses_in_both_orders(pair):
    # Owner decision 187 (B1): the axes miss by about 2e-15, the round model has no double fold, the certificate
    # refuses the legacy record (it crosses the gap where the exact branch is absent), and K6 admits the pair with
    # its mitre support: the same two certified ellipses in both orders, on both cylinders.
    first, second = (make() for make in pair)
    forward, backward = (cylinder_cylinder_support(x, y, tolerance=1e-9) for x, y in ((first, second), (second, first)))
    assert len(forward.curves) == len(backward.curves) == 2 and not forward.points and not backward.points
    for one, other in zip(forward.curves, backward.curves, strict=True):
        assert type(one).__name__ == "EllipticArc" and one == other
        for t in np.linspace(0., 1., 64):
            point = one.evaluate(float(t))
            assert max(_residual(first, point), _residual(second, point)) <= 1e-12


def test_a_double_fold_pair_whose_windows_do_not_meet_is_empty_in_both_orders():
    # Owner decision 187 (C1): the axes meet exactly (two double folds of the round model) and both stored frames are
    # inexact, so the legacy model has no node in either order; the record is empty and proved empty.
    first, second = _arm2_transition(), _arm3_transition()
    for x, y in ((first, second), (second, first)):
        result = cylinder_cylinder_support(x, y, tolerance=1e-9)
        assert not result.curves and not result.points


def test_a_double_fold_pair_with_curves_and_no_node_treatment_stays_refused():
    # Must stay refused (owner decision 187 condition): Codex high 3's unnormalised frames hide the two double folds
    # from the legacy model in both orders and the record is not empty. The swap (A1) finds no proved order, C1 does
    # not apply (curves are published) and K6 offers no mitre (B1). Without the node check the record still fails
    # (curve_crosses_fold): a fix that publishes it, or drops the check, changes this refusal.
    from anygeometry.r4_legacy_nonparallel_cylinders import NonparallelCylinderCertificateRefusal
    first = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 1., 0.), 1., 4.)
    second = Cylinder((-2., 0., 0.), (1., 0., 0.), (0., 1., 1.), 1., 4.)
    for x, y in ((first, second), (second, first)):
        with pytest.raises(NonparallelCylinderCertificateRefusal) as caught:
            cylinder_cylinder_support(x, y, tolerance=1e-10)
        assert caught.value.reason == "node_identity"


def test_node_identity_is_still_required_of_a_record_that_publishes_something():
    # C1 is scoped to empty records: the same mismatch with a published point refuses.
    from types import SimpleNamespace
    from anygeometry.r4_legacy_nonparallel_cylinders import (NonparallelCylinderCertificateRefusal,
                                                             certify_nonparallel_pair)
    first, second = _arm2_transition(), _arm3_transition()
    certify_nonparallel_pair(first, second, SimpleNamespace(curves=(), points=()), 1e-9, lambda: None, nodes={})
    with pytest.raises(NonparallelCylinderCertificateRefusal) as caught:
        certify_nonparallel_pair(first, second, SimpleNamespace(curves=(), points=((0., 0., 0.),)), 1e-9,
                                 lambda: None, nodes={})
    assert caught.value.reason == "node_identity"


def test_the_swapped_retry_publishes_only_a_record_the_certificate_proves():
    # Codex r1 HIGH 2: the swapped order of this pair refuses descending_full_turn and main's own fallback
    # (r4_unproved_answer, f239304) answers it with the unproved record; the retry of the node_identity order must not
    # publish that record: the original refusal stands.
    from anygeometry.r4_legacy_nonparallel_cylinders import NonparallelCylinderCertificateRefusal
    first = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 1., 0.), 1., 4.)
    second = Cylinder((-2., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 4., 0., -2*math.pi)
    with pytest.raises(NonparallelCylinderCertificateRefusal) as caught:
        cylinder_cylinder_support(first, second, tolerance=1e-10)
    assert caught.value.reason == "node_identity"


def test_a_failing_cancellation_result_in_the_swapped_retry_is_the_callers(monkeypatch):
    # Codex r1 MEDIUM: a callback result whose truth value raises, first returned inside the swapped retry, is the
    # caller's failure: it propagates, never replaced by the original node_identity refusal.
    from anygeometry import analytic_supports

    class Poisoned:
        def __bool__(self):
            raise KeyError("caller")
    seen, poisoned = [], []
    rescue = analytic_supports._certified_rescue

    def entered(*args):
        poisoned.append(True)                   # from here on every check result is poisoned
        return rescue(*args)
    monkeypatch.setattr(analytic_supports, "_certified_rescue", entered)

    def check():
        seen.append(1)
        return Poisoned() if poisoned else False
    with pytest.raises(KeyError, match="caller"):
        cylinder_cylinder_support(_transition(), _crossbeam(), tolerance=1e-9, cancellation_check=check)
    assert poisoned


def test_with_an_opt_in_on_every_certificate_refusal_stands():
    # Codex r1 MEDIUM: with an R4 context on, the default route behaves as on main (``opt_in_on``): no rescue.
    from anygeometry.r4_legacy_nonparallel_cylinders import NonparallelCylinderCertificateRefusal
    from anygeometry.r4_trim_membership import experimental_trim_membership
    with experimental_trim_membership():
        for first, second in ((_arm2_column(), _arm2_transition()), (_transition(), _crossbeam())):
            with pytest.raises(NonparallelCylinderCertificateRefusal):
                cylinder_cylinder_support(first, second, tolerance=1e-9)


def test_a_k6_failure_keeps_the_certificate_refusal(monkeypatch):
    # Codex r1 MEDIUM: an arithmetic failure inside K6 (seen at tolerance 1e-310) must not replace the typed refusal.
    from anygeometry import analytic_supports
    from anygeometry.r4_legacy_nonparallel_cylinders import NonparallelCylinderCertificateRefusal

    def failing(*args, **kwargs):
        raise ZeroDivisionError("reach denominator underflow")
    monkeypatch.setattr(analytic_supports, "undecidable_contact", failing)
    with pytest.raises(NonparallelCylinderCertificateRefusal) as caught:
        cylinder_cylinder_support(_arm2_column(), _arm2_transition(), tolerance=1e-9)
    assert caught.value.reason == "curve_on_empty_piece"
