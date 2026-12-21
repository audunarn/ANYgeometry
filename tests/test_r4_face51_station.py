"""Tripod face 51: one exact contact published twice by main's legacy branch roots (face51-station).

The plane-ruled branch on the arm-1 transition skin (cylinder of radius 6, inclined axis) meets the
crossbeam skin (cylinder of radius 6 about -x) at its chart end u = 1: a simple root (Newton slope about
-15.75). The resultant has two roots in the chart window: t = 0.69165..., a no-contact root (its point on
this branch is 14 from the other cylinder; certify_branch_support counts it as a ghost), and the end root.
Main's ``_polish_root`` carries the ghost seed tau = 0.93548... four Newton steps towards the end root and
stops one step short, at 0.9999999995431175 (implicit distance 6.0e-10 <= tolerance 1e-9, 9.2e-9 from the
contact). It is 4.6e-10 from the end root's own station 0.9999999999999998, beyond main's 64 eps dedupe,
so main publishes two stations for one contact and decision 67 refuses that (the wide bound serves one
station per contact; a contact published twice keeps 4 * tolerance).
"""
from fractions import Fraction

import pytest

from anygeometry.branch_curves import BezierQuadricCurve, QuadricSupport
from anygeometry.exact_predicates import Box
from anygeometry.plane_ruled import PlaneRuledSupport
from anygeometry.r4_legacy_member_support import R4MemberSupportRefusal, _match_branch

H = float.fromhex
TOLERANCE = 1e-9


def _face51_branch():
    first = PlaneRuledSupport(
        base=(H("0x1.69bc181a36e2fp+5"), H("0x1.7cb6fee314e74p+2"), H("0x1.9497f27a3b778p+1")),
        directrix_vector=(H("-0x1.41ca63ca4cae0p+3"), 0.0, H("0x1.41ca63ca4cadep+3")),
        ruling=(H("0x1.40c7fac1d2c00p-5"), H("-0x1.30926582771f0p-2"), H("0x1.09be6b23fe600p-6")),
        t0=H("-0x1.1b8c243c42b69p-1"), length=H("0x1.139cfadeb80eap+1"))
    skin = QuadricSupport(kind="cylinder", origin=(H("0x1.979915335ea8ap+5"), 0.0, H("-0x1.76e73ffc1ea7cp+0")),
                          axis=(H("-0x1.6a09e667f3bcep-1"), 0.0, H("0x1.6a09e667f3bccp-1")), radius=6.0)
    curve = BezierQuadricCurve(first=first, second=skin, start=H("0x1.075e9eb49ca21p-2"),
                               sweep=H("0x1.db90a588f72e9p-2"), branch=-1, parameterization="linear")
    crossbeam = QuadricSupport(kind="cylinder", origin=(H("0x1.53e1db337db36p+5"), 0.0, 14.0),
                               axis=(-1.0, 0.0, 0.0), radius=6.0)
    return curve, crossbeam


def test_legacy_publishes_the_end_contact_twice_from_a_ghost_seed():
    """The mechanism, pinned on main's float answer (not a contract)."""
    curve, crossbeam = _face51_branch()
    assert curve._legacy_roots_on(crossbeam, tolerance=TOLERANCE) == (0.9999999995431175, 0.9999999999999998)


def test_face51_end_contact_is_published_once():
    """Regression: on main (ad8583b) this is the typed refusal 'published stations do not correspond'."""
    curve, crossbeam = _face51_branch()
    stations = curve.roots_on(crossbeam, tolerance=TOLERANCE)
    assert len(stations) == 1
    assert stations[0] >= 0.9999999999999998


def test_face51_publishes_main_station_at_the_contact():
    """Decision 192: the ghost-polished station is dropped, main's own station at the contact is kept."""
    curve, crossbeam = _face51_branch()
    assert curve.roots_on(crossbeam, tolerance=TOLERANCE) == (0.9999999999999998,)


# -- decision 192 at the match rule: what the retry must keep refusing --------------------------------------------
# Synthetic stations on a chart of unit speed: the residual of a station against a root is its distance to the
# root's centre; nearest() compares against every root (a ghost included, as the real ``nearest`` does).

T = 2.**-30                                     # tolerance (exact binary)
C = 0.5


def _match(stations, centres, *, ghosts=(), grazing=True, fold_end=False):
    roots = tuple(Box(Fraction(c), Fraction(c)) for c in centres)
    ghost_ids = frozenset(id(roots[i]) for i in ghosts)

    def distance(station, box):
        return abs(Fraction(station)-box.lo)

    def residual(station, box):
        return (distance(station, box),)

    def nearest(station, box):
        return all(distance(station, box) < distance(station, other) for other in roots if other is not box)
    return _match_branch(stations, roots, T, residual, lambda: None, ghosts=ghost_ids,
                         fold_end=lambda s: fold_end, grazing=lambda s: grazing, nearest=nearest,
                         isolated=_isolated(roots, distance))


def _isolated(roots, distance, hidden=()):
    """Decision 195 in synthetic form: every common point other than the held ones (the scanned roots and the
    ``hidden`` ones the chart scan never sees) lies beyond 16 tol of the station."""
    def isolated(station, held):
        others = [root for root in roots if root not in held]
        return (all(distance(station, root) > 16*Fraction(T) for root in others)
                and all(abs(Fraction(station)-Fraction(c)) > 16*Fraction(T) for c in hidden))
    return isolated


@pytest.mark.parametrize("hidden,refused", [(C+12*T, True), (C+30*T, False)])
def test_retry_needs_every_unscanned_common_point_proved_out_of_reach(hidden, refused):
    # decision 195: a common point outside the chart scan (main may seed from it through its float windows)
    # within 16 tol of the dropped station keeps the refusal; one beyond 16 tol does not
    roots = (Box(Fraction(C), Fraction(C)),)

    def distance(station, box):
        return abs(Fraction(station)-box.lo)

    def call():
        return _match_branch((C, C+9*T), roots, T, lambda s, b: (distance(s, b),), lambda: None,
                             fold_end=lambda s: False, grazing=lambda s: True, nearest=lambda s, b: True,
                             isolated=_isolated(roots, distance, hidden=(hidden,)))
    if refused:
        with pytest.raises(R4MemberSupportRefusal):
            call()
    else:
        assert call() == (C,)


@pytest.mark.parametrize("stray_first", [True, False])
def test_retry_drops_a_grazing_duplicate_of_one_contact(stray_first):
    stations = (C-9*T, C) if stray_first else (C, C+9*T)
    assert _match(stations, (C,)) == (C,)


def test_retry_serves_a_contact_a_rounding_beyond_the_chart_end():
    # face 51: the exact contact is at tau = 1 + 1.6e-17, the stations at 1 - 9 tol and 1 - 2 ulp
    beyond = Fraction(1)+Fraction(1, 2**56)
    assert _match((1-9*T, 1-2**-52), (beyond,)) == (1-2**-52,)


def test_corresponding_stations_are_returned_unchanged():
    stations = (C, C+3*T)                       # two genuine close contacts, each with its own station
    assert _match(stations, (C, C+3*T)) is stations
    stations = (C, C+T)                         # decision 49: one contact published twice within 4x keeps both
    assert _match(stations, (C,)) is stations


def test_retry_keeps_refusing_two_genuine_contacts_with_one_station_each_needed():
    # the second station is a 9x grazing station of the first contact (nearest to it), but the second genuine
    # contact 20x away then has no station: a naive merge would lose it
    with pytest.raises(R4MemberSupportRefusal):
        _match((C, C+9*T), (C, C+20*T))


def test_retry_keeps_refusing_a_stray_beyond_the_wide_bound():
    with pytest.raises(R4MemberSupportRefusal):
        _match((C-20*T, C), (C,))


def test_retry_keeps_refusing_a_stray_nearer_another_common_point():
    # the stray is 9x from the contact but 7x from a ghost common point: it is not proved to stand for the contact
    with pytest.raises(R4MemberSupportRefusal):
        _match((C, C+9*T), (C, C+16*T), ghosts=(1,))


def test_retry_keeps_refusing_a_station_far_from_every_contact():
    with pytest.raises(R4MemberSupportRefusal):
        _match((C, C+.25), (C,))


def test_retry_needs_a_decision_67_station():
    # neither grazing nor fold-end: the 9x stray keeps the refusal
    with pytest.raises(R4MemberSupportRefusal):
        _match((C, C+9*T), (C,), grazing=False)


def test_retry_keeps_refusing_when_no_drop_leaves_an_answer():
    # two strays either side of one contact, both 9x: no single drop leaves a corresponding answer
    with pytest.raises(R4MemberSupportRefusal):
        _match((C-9*T, C, C+9*T), (C,))


def test_retry_keeps_refusing_when_two_answers_remain():
    # Codex r1 LOW: dropping either end station leaves a corresponding answer; two answers, so no choice is made
    with pytest.raises(R4MemberSupportRefusal):
        _match((C-9*T, C+3*T, C+15*T), (C, C+6*T))


def test_retry_keeps_the_dropped_station_contact_on_the_kept_station():
    # Codex r2 MEDIUM: contacts at C and C+6T, stations C-12T, C-8T, C+3T.  Dropping C-8T is justified by C+3T
    # (3 tol from C); the reduced answer must not publish C through the farther 12 tol station C-12T instead.
    with pytest.raises(R4MemberSupportRefusal):
        _match((C-12*T, C-8*T, C+3*T), (C, C+6*T))


def _short_chart(T, h, A=4207500., k=5.):
    """Codex r3/r4: a parabolic branch against a plane on a plane-ruled chart of t-length ``h`` (units of T)."""
    first = PlaneRuledSupport(base=(-16*T, 0., 0.), directrix_vector=(1., 0., 0.), ruling=(0., 1., 0.), t0=0.,
                              length=16*T/h)
    second = QuadricSupport("general", matrix=(-A/T, 0., 0., 0., 0., 0., 0., 0., 0.),
                            linear=(-(A*13/8-k)/2, .5, 0.), constant=(A*21/8-k)*T)
    plane = QuadricSupport("plane", origin=(T, 0., 0.), axis=(k, 1., 100.))
    return BezierQuadricCurve(first, second, h, h, branch=1, parameterization="linear"), plane


def test_retry_needs_main_seed_window_inside_the_exact_scan():
    # Codex r4 HIGH (decision 194): on a chart of t-length 2**-38 main seeds stations from resultant roots within
    # 1e-12 in t, far beyond the exact scan (an eighth of the chart): a station seeded by a contact the
    # certifier never sees must not be dropped
    T = 2.**-10
    curve, plane = _short_chart(T, 2.**-38)
    assert curve._legacy_roots_on(plane, tolerance=T) == (0.0625, 0.0625000445778575)
    with pytest.raises(R4MemberSupportRefusal):
        curve.roots_on(plane, tolerance=T)


def _short_chart_span(T, h, span):
    """Codex r5: the r4 parabola and plane on a ruled chart of width ``span`` tol and t-length ``h``."""
    bezier, plane = _short_chart(T, h)
    first = PlaneRuledSupport(base=(-span*T, 0., 0.), directrix_vector=(1., 0., 0.), ruling=(0., 1., 0.), t0=0.,
                              length=span*T/h)
    return BezierQuadricCurve(first, bezier.second, h, h, branch=1, parameterization="linear"), plane


def test_retry_needs_a_proof_not_a_window_bezier():
    # Codex r5 HIGH (decision 195): sweep one binary64 step above 8e-12 passes decision 194's window guard,
    # but main's float witness 7.0002e-12 admits a seed whose exact root 6.9998e-12 lies outside the exact scan
    import math
    T, h = 2.**-10, math.nextafter(8e-12, math.inf)
    curve, plane = _short_chart_span(T, h, 20.995)
    assert curve._legacy_roots_on(plane, tolerance=T) == (0.04763038818766454, 0.04763042215983478)
    with pytest.raises(R4MemberSupportRefusal):
        curve.roots_on(plane, tolerance=T)


def test_retry_needs_a_proof_not_a_window_angular():
    # Codex r5 HIGH (decision 195): circle_angles lifts an exterior angle below -1e-12 to -9.99e-13 and main
    # clips it to station 0, a contact the exact scan never sees
    import math
    from anygeometry.quadric_algebra import RuledSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    h = math.nextafter(8e-12, math.inf)
    circle = QuadricIntersectionCurve(RuledSupport((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1.),
                                      QuadricSupport("plane", origin=(0., 0., 0.), axis=(0., 0., 1.)), 0., h)
    e, i = 1.00000001e-12, 9e-13
    other = QuadricSupport("general", matrix=(0., 0., 0., 0., 1., 0., 0., 0., 0.), linear=(0., (e-i)/2, 5e-12),
                           constant=-e*i)
    assert circle._legacy_roots_on(other, tolerance=1e-13) == (0.0, 0.11246559239452834)
    with pytest.raises(R4MemberSupportRefusal):
        circle.roots_on(other, tolerance=1e-13)


def test_documented_limit_decision_196_a_station_main_seeded_from_an_optional_contact_may_be_dropped():
    """DOCUMENTED LIMIT (owner decision 196, Codex r6), pinned as the intended behaviour, not a defect.

    Main's clip (angular) or Newton polish (Bezier) carries a station seeded by a contact beyond the chart end
    more than 16 tol away from it, to within 16 tol of an inner contact that another station publishes within
    4 tol.  The retry drops it: the answer satisfies the unchanged correspondence rule (a contact beyond the
    chart end is optional for every answer), and the dropped station is proved a duplicate of the held contact
    and farther than 16 tol from every other exact common point.  "No contact loses its publication" is the
    geometric contract; the contact main's float seed came from (provenance) is not tracked.  Main refuses
    both inputs."""
    from anygeometry.quadric_algebra import RuledSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    T = 2.**-10
    curve, plane = _short_chart(T, 2.**-38, k=8.)
    assert curve._legacy_roots_on(plane, tolerance=T) == (0.0625, 0.06250004457785736)
    assert curve.roots_on(plane, tolerance=T) == (0.0625,)
    circle = QuadricIntersectionCurve(RuledSupport((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1.),
                                      QuadricSupport("plane", origin=(0., 0., 0.), axis=(0., 0., 1.)), 0., 8e-12)
    e, i = 1.00000001e-12, 3e-13
    other = QuadricSupport("general", matrix=(0., 0., 0., 0., 1., 0., 0., 0., 0.), linear=(0., (e-i)/2, 5e-12),
                           constant=-e*i)
    assert circle._legacy_roots_on(other, tolerance=5e-14) == (0.0, 0.037414515929867775)
    assert circle.roots_on(other, tolerance=5e-14) == (0.037414515929867775,)


def _table_match(stations, centres, table, span):
    """``_match_branch`` with distances (in tol) given per (station index, root index); ``span`` for a run box."""
    roots = tuple(Box(Fraction(c), Fraction(c)) for c in centres)

    def distance(station, box):
        s = stations.index(station)
        for r, root in enumerate(roots):
            if root is box:
                return Fraction(table[s, r])*Fraction(T)
        return Fraction(span)*Fraction(T)

    def nearest(station, box):
        return all(distance(station, box) < distance(station, other) for other in roots if other is not box)
    return _match_branch(stations, roots, T, lambda s, b: (distance(s, b),), lambda: None,
                         fold_end=lambda s: False, grazing=lambda s: True, nearest=nearest,
                         isolated=_isolated(roots, distance))


def test_retry_keeps_the_dropped_station_contact_published():
    # Codex r1 HIGH (its certify_branch_support repro, in table form): contacts at tau = -T (beyond the chart
    # start) and 0; station 0 lies on the inner contact and 1.25 tol from the outer one, station 1/64 is a 9.06 tol
    # grazing station nearest the outer one; the span is 5 tol.  Dropping 1/64 for the outer contact must not let
    # station 0 serve only the inner contact while the outer one is skipped as beyond the chart.
    stations = (0., 2.**-6)
    table = {(0, 0): Fraction(5, 4), (0, 1): 0, (1, 0): Fraction(145, 16), (1, 1): 20}
    with pytest.raises(R4MemberSupportRefusal):
        _table_match(stations, (-T, 0.), table, span=5)
    # control: with the run inside the branch bound, station 0 stands for both contacts and 1/64 is dropped
    assert _table_match(stations, (-T, 0.), table, span=3) == (0.,)


def test_retry_keeps_every_contact_of_the_dropped_station_published():
    # Codex r3 HIGH (its roots_on repro, in table form): the dropped station is 10.8 tol from an inner contact and
    # 10.9 tol from a contact just beyond the chart start; the kept station is on the inner contact but 21.75 tol
    # from the outer one.  Dropping must not lose the outer contact: the kept station does not hold it.
    stations = (2.**-5, 2.**-5+2.**-40)
    table = {(0, 0): Fraction(87, 4), (0, 1): 0, (1, 0): Fraction(109, 10), (1, 1): Fraction(108, 10)}
    with pytest.raises(R4MemberSupportRefusal):
        _table_match(stations, (-T, 2.**-5), table, span=30)
    # control: an outer contact beyond the wide bound of the dropped station is not its contact
    table[1, 0] = 17
    assert _table_match(stations, (-T, 2.**-5), table, span=30) == (2.**-5,)
